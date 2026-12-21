"""External Ray RDT Ingress/Egress boundary adapters and collective sync proxy."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import functools
import logging
from typing import Any, cast

import ray

from fluxway.common.runtime.transport import (
    DEFAULT_RAY_RDT_BACKEND,
    DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S,
    validate_rdt_backend_name,
)
from fluxway.common.tensor.protocol import is_transport_tensor
from fluxway.common.tensor.transport_tensor import TransportTensor
from fluxway.rpc.primitives import (
    await_future_pinned,
    capture_cuda_events,
    is_gpu_payload,
    synchronize_sender_events_sync,
)
from fluxway.rpc.transports.ray.rdt.codec import (
    ProducerRetentionGuard,
    VALID_RDT_ORIGIN_FRAMEWORKS,
    decode_rdt_tensor,
    to_rdt_torch_tensor,
)
from fluxway.rpc.transports.ray.rdt.config import (
    NIXL_FETCH_EXECUTOR,
    get_rdt_backend_capabilities,
    import_rdt_util,
    validate_one_sided_rdt_backend,
)
from fluxway.rpc.transports.ray.resolver import ExclusiveThreadExecutor

logger = logging.getLogger(__name__)


def _pair_target_buffers(
    ref_list: list[ray.ObjectRef],
    single: bool,
    target_buffers: Any | None,
) -> list[tuple[ray.ObjectRef, list[Any]]] | None:
    if target_buffers is None:
        return None
    if single:
        dst_list = (
            list(target_buffers)
            if isinstance(target_buffers, (list, tuple))
            else [target_buffers]
        )
        return [(ref_list[0], dst_list)]
    if not isinstance(target_buffers, (list, tuple)):
        raise TypeError(
            "target_buffers must be a sequence matching refs when fetching multiple ObjectRefs."
        )
    buf_list = list(target_buffers)
    if len(buf_list) != len(ref_list):
        raise ValueError(
            f"target_buffers count ({len(buf_list)}) must match refs count ({len(ref_list)})."
        )
    return [
        (ref, list(dst) if isinstance(dst, (list, tuple)) else [dst])
        for ref, dst in zip(ref_list, buf_list, strict=True)
    ]


class RdtIngressAdapter:
    """Ingests external Ray RDT ObjectRefs into local memory / Fluxway TransportTensors."""

    __slots__ = ("_target_device", "_target_framework", "_rdt_backend")

    def __init__(
        self,
        *,
        target_device: str | None = None,
        target_framework: str | None = None,
        rdt_backend: str | None = None,
    ) -> None:
        if (
            target_framework is not None
            and target_framework not in VALID_RDT_ORIGIN_FRAMEWORKS
        ):
            raise ValueError(
                f"target_framework must be 'torch', 'jax', 'numpy', or None; got {target_framework!r}."
            )
        self._target_device = target_device
        self._target_framework = target_framework
        self._rdt_backend = (
            None if rdt_backend is None else validate_rdt_backend_name(rdt_backend)
        )

    def _get_fetch_executor(self) -> ExclusiveThreadExecutor | None:
        if self._rdt_backend is None:
            return NIXL_FETCH_EXECUTOR
        return get_rdt_backend_capabilities(self._rdt_backend).fetch_executor

    def _parse_fetch_inputs(
        self,
        refs: ray.ObjectRef | Sequence[ray.ObjectRef],
        target_buffers: Any | None,
    ) -> tuple[
        bool,
        list[ray.ObjectRef],
        list[tuple[ray.ObjectRef, list[Any]]] | None,
    ]:
        single = isinstance(refs, ray.ObjectRef)
        ref_list = [refs] if single else list(refs)
        if not ref_list:
            raise ValueError("RdtIngressAdapter.fetch requires at least one ObjectRef.")
        if not all(isinstance(r, ray.ObjectRef) for r in ref_list):
            raise TypeError(
                "RdtIngressAdapter.fetch requires ray.ObjectRef inputs; for top-level "
                "Ray-dereferenced tensors use RdtIngressAdapter.adopt()."
            )
        bindings = _pair_target_buffers(ref_list, single, target_buffers)
        return single, ref_list, bindings

    def _apply_targets_and_get(
        self,
        ref_list: list[ray.ObjectRef],
        bindings: list[tuple[ray.ObjectRef, list[Any]]] | None,
    ) -> list[Any]:
        if bindings is not None:
            from ray.experimental.rdt import set_target_for_ref

            for ref, dst_list in bindings:
                set_target_for_ref(ref, dst_list)
        elif self._target_device is not None:
            from ray.experimental.rdt import set_target_device_for_ref

            for ref in ref_list:
                set_target_device_for_ref(ref, self._target_device)
        return ray.get(ref_list)

    def _convert_fetched(
        self,
        fetched: list[Any],
        *,
        single: bool,
        wrap_transport_tensor: bool,
        source_step: int | None,
    ) -> Any:
        converted = [
            self._convert_item(item, wrap_transport_tensor, source_step)
            for item in fetched
        ]
        return converted[0] if single else converted

    def fetch_sync(
        self,
        refs: ray.ObjectRef | Sequence[ray.ObjectRef],
        *,
        target_buffers: Any | None = None,
        wrap_transport_tensor: bool = False,
        source_step: int | None = None,
    ) -> Any:
        single, ref_list, bindings = self._parse_fetch_inputs(refs, target_buffers)
        executor = self._get_fetch_executor()
        try:
            if executor is not None:
                fetched = executor.run_sync(
                    lambda: self._apply_targets_and_get(ref_list, bindings)
                )
            else:
                fetched = self._apply_targets_and_get(ref_list, bindings)
        finally:
            ref_list.clear()
        return self._convert_fetched(
            fetched,
            single=single,
            wrap_transport_tensor=wrap_transport_tensor,
            source_step=source_step,
        )

    def _convert_item(
        self,
        item: Any,
        wrap_transport_tensor: bool,
        source_step: int | None,
    ) -> Any:
        if isinstance(item, (list, tuple)):
            converted = [
                self._convert_item(sub, wrap_transport_tensor, source_step)
                for sub in item
            ]
            return tuple(converted) if isinstance(item, tuple) else converted
        adapted = (
            item
            if self._target_framework is None
            else decode_rdt_tensor(item, self._target_framework, placed=False)
        )
        if wrap_transport_tensor:
            return TransportTensor(
                adapted,
                global_shape=tuple(int(d) for d in adapted.shape),
                source_step=source_step,
            )
        return adapted

    def adopt(
        self,
        tensor_or_list: Any,
        *,
        wrap_transport_tensor: bool = False,
        source_step: int | None = None,
    ) -> Any:
        """Adopt a top-level Ray-dereferenced RDT tensor (or list) into target framework / TransportTensor."""
        return self._convert_item(tensor_or_list, wrap_transport_tensor, source_step)

    async def fetch(
        self,
        refs: ray.ObjectRef | Sequence[ray.ObjectRef],
        *,
        target_buffers: Any | None = None,
        wrap_transport_tensor: bool = False,
        source_step: int | None = None,
    ) -> Any:
        single, ref_list, bindings = self._parse_fetch_inputs(refs, target_buffers)
        executor = self._get_fetch_executor()
        try:
            if executor is not None:
                fetched = await executor.run_async(
                    lambda: self._apply_targets_and_get(ref_list, bindings),
                    pinned=target_buffers,
                    owner="RdtIngressAdapter",
                    method_name="fetch",
                )
            else:
                coro = asyncio.to_thread(
                    self._apply_targets_and_get, ref_list, bindings
                )
                if target_buffers is not None:
                    fetched = await await_future_pinned(
                        coro,
                        pinned=target_buffers,
                        owner="RdtIngressAdapter",
                        method_name="fetch",
                    )
                else:
                    fetched = await coro
        finally:
            ref_list.clear()
        return self._convert_fetched(
            fetched,
            single=single,
            wrap_transport_tensor=wrap_transport_tensor,
            source_step=source_step,
        )


@dataclass(slots=True)
class RdtExportHandle:
    """Tracks an exported RDT ObjectRef and its bound Fluxway ConsumerLease(s)."""

    object_ref: ray.ObjectRef | None
    _exported_tensors: tuple[Any, ...]
    _leases: tuple[Any, ...]
    _retention_guard: ProducerRetentionGuard
    _released: bool = False

    async def __aenter__(self) -> RdtExportHandle:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        await self.finalize()

    async def finalize(self) -> None:
        if self._released:
            return
        self.object_ref = None
        freed_ok = False
        try:
            await self._retention_guard.confirm_rdt_tensors_freed(
                self._exported_tensors
            )
            freed_ok = True
        finally:
            self._released = True
            self._exported_tensors = ()
            leases, self._leases = self._leases, ()
            if freed_ok:
                first_exc: BaseException | None = None
                for lease in leases:
                    try:
                        lease.release()
                    except BaseException as exc:
                        if first_exc is None:
                            first_exc = exc
                if first_exc is not None:
                    raise first_exc
            elif leases:
                logger.warning(
                    "RdtExportHandle.finalize did not confirm RDT tensor release; "
                    "quarantining %d consumer lease(s) to prevent use-after-free.",
                    len(leases),
                )


class RdtEgressAdapter:
    """Exports Fluxway TransportTensors / device tensors as Ray RDT ObjectRefs."""

    __slots__ = (
        "_backend",
        "_retention_guard",
    )

    def __init__(
        self,
        *,
        rdt_backend: str = DEFAULT_RAY_RDT_BACKEND,
        wait_freed_timeout_s: float = DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S,
        strict_wait_freed: bool = True,
    ) -> None:
        self._backend = validate_one_sided_rdt_backend(rdt_backend)
        self._retention_guard = ProducerRetentionGuard(
            wait_freed_timeout_s=wait_freed_timeout_s,
            strict_wait_freed=strict_wait_freed,
        )

    async def export(
        self,
        payloads: Any | Sequence[Any],
    ) -> RdtExportHandle:
        if not ray.is_initialized():
            raise RuntimeError(
                "RdtEgressAdapter.export requires Ray to be initialized."
            )
        single = not isinstance(payloads, (list, tuple))
        items = [payloads] if single else list(payloads)
        if not items:
            raise ValueError("RdtEgressAdapter.export requires at least one payload.")

        leases: list[Any] = []
        raw_values: list[Any] = []
        try:
            for item in items:
                if is_transport_tensor(item):
                    if getattr(item, "is_ragged", False):
                        raise ValueError(
                            "RdtEgressAdapter.export does not support ragged TransportTensor payloads."
                        )
                    lease = item.acquire_consumer_lease()
                    leases.append(lease)
                    raw_values.append(item.flat_values)
                else:
                    raw_values.append(item)

            gpu_items = tuple(v for v in raw_values if is_gpu_payload(v))
            events = capture_cuda_events(gpu_items) if gpu_items else ()
            loop = asyncio.get_running_loop()
            obj_ref, torch_tensors = await await_future_pinned(
                loop.run_in_executor(
                    None,
                    self._convert_sync_and_put,
                    raw_values,
                    single,
                    events,
                ),
                pinned=raw_values,
                owner="RdtEgressAdapter",
                method_name="export",
            )
        except BaseException:
            for lease in leases:
                try:
                    lease.release()
                except Exception:
                    logger.warning(
                        "Failed to release ConsumerLease during RdtEgressAdapter.export rollback.",
                        exc_info=True,
                    )
            raise

        return RdtExportHandle(
            object_ref=obj_ref,
            _exported_tensors=tuple(torch_tensors),
            _leases=tuple(leases),
            _retention_guard=self._retention_guard,
        )

    def _convert_sync_and_put(
        self,
        raw_values: list[Any],
        single: bool,
        events: tuple[tuple[int, Any], ...],
    ) -> tuple[ray.ObjectRef, list[Any]]:
        if events:
            synchronize_sender_events_sync(
                events,
                on_stream=get_rdt_backend_capabilities(self._backend).bind_cuda_stream,
            )
        torch_tensors = [to_rdt_torch_tensor(value)[0] for value in raw_values]
        put_value: Any = torch_tensors[0] if single else torch_tensors
        return ray.put(put_value, _tensor_transport=self._backend), torch_tensors


class _SyncRdtProxyActorBase:
    def __init__(self) -> None:
        self._staged: dict[str, Any] = {}

    def stage_from_ref(self, key: str, tensor_or_list: Any) -> int:
        if key in self._staged:
            raise ValueError(f"Duplicate staged RDT key={key!r}.")
        self._staged[key] = tensor_or_list
        return len(tensor_or_list) if isinstance(tensor_or_list, (list, tuple)) else 1

    def staged_keys(self) -> list[str]:
        return list(self._staged.keys())


@functools.lru_cache(maxsize=16)
def _build_sync_rdt_proxy_class(normalized: str) -> Any:
    class _SyncRdtProxyActor(_SyncRdtProxyActorBase):
        @ray.method(tensor_transport=normalized)
        def emit_staged(self, key: str) -> Any:
            if key not in self._staged:
                raise KeyError(f"No staged RDT payload for key={key!r}.")
            return self._staged.pop(key)

    _SyncRdtProxyActor.__name__ = f"SyncRdtProxyActor_{normalized}"
    return cast(Any, ray).remote(max_concurrency=1)(_SyncRdtProxyActor)


def create_sync_rdt_proxy_class(tensor_transport: str) -> Any:
    """Create a synchronous Ray actor class decorated with @ray.method(tensor_transport=...)."""
    if not isinstance(tensor_transport, str) or not tensor_transport.strip():
        raise ValueError(
            f"tensor_transport must be a non-empty str, got {tensor_transport!r}."
        )
    rdt_util = import_rdt_util()
    normalized = rdt_util.normalize_and_validate_tensor_transport(
        tensor_transport.strip()
    )
    return _build_sync_rdt_proxy_class(normalized)


__all__ = [
    "RdtEgressAdapter",
    "RdtExportHandle",
    "RdtIngressAdapter",
    "create_sync_rdt_proxy_class",
]
