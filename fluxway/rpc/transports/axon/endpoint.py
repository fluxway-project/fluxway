"""Worker-owned AxonServerEndpoint with off-loop startup and concurrent per-peer handshakes."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
from typing import Any

from fluxway.common.runtime.async_utils import consume_task_exception
from fluxway.common.tensor.dlpack import resolve_visible_cuda_device_index
from fluxway.rpc.contracts import (
    DataPlaneServerEndpoint,
    DeferredPayloadHandle,
    PayloadDeviceClass,
    PeerEndpointDescriptor,
    TransportFrameEnvelope,
    WorkerTransportContext,
)
from fluxway.rpc.transports.axon.codec import (
    FLUXWAY_AXON_CONTROL_FN_ID,
    FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID,
    decode_batch_from_axon_raw,
)
from fluxway.rpc.transports.axon.config import AxonTransportConfig
from fluxway.rpc.transports.axon.memory_policy import AxonDirectPlacementMemoryPolicy
from fluxway.rpc.transports.axon.peer_handle import AxonNativePeerHandle
from fluxway.rpc.transports.axon.runtime import (
    _ensure_cuda_context_for_axon,
    _resolve_axon_module,
    _resolve_from_dlpack_fn,
)

logger = logging.getLogger(__name__)


class AxonServerEndpoint(DataPlaneServerEndpoint):
    """Worker-owned AxonRuntime hosting both UCX server ingress and shared client pool."""

    __slots__ = (
        "_worker_ctx",
        "_config",
        "_axon_module_override",
        "_axon_mod",
        "_runtime",
        "_worker_name",
        "_local_address",
        "_connected_peers",
        "_in_flight_connects",
        "_started",
    )

    def __init__(
        self,
        worker_ctx: WorkerTransportContext,
        config: AxonTransportConfig,
        *,
        axon_module: Any | None = None,
    ) -> None:
        self._worker_ctx = worker_ctx
        self._config = config
        self._axon_module_override = axon_module
        self._axon_mod: Any | None = None
        self._runtime: Any | None = None
        self._worker_name = f"fluxway_{worker_ctx.spmd_id}_{worker_ctx.rank}"
        self._local_address: bytes | None = None
        self._connected_peers: dict[str, AxonNativePeerHandle] = {}
        self._in_flight_connects: dict[str, asyncio.Task[AxonNativePeerHandle]] = {}
        self._started = False

    @property
    def runtime(self) -> Any:
        if self._runtime is None:
            raise RuntimeError("AxonServerEndpoint is not started.")
        return self._runtime

    def _init_runtime_blocking(self) -> tuple[Any, Any, Callable[[Any], Any]]:
        axon_mod = _resolve_axon_module(self._axon_module_override)
        device_class = self._worker_ctx.payload_device_class
        if device_class is PayloadDeviceClass.CUDA:
            cuda_idx = resolve_visible_cuda_device_index(self._worker_ctx.local_rank)
            _ensure_cuda_context_for_axon(
                cuda_idx, backend_name=self._worker_ctx.backend_name
            )
            axon_device = axon_mod.cuda(cuda_idx)
        else:
            axon_device = axon_mod.cpu()

        from_dlpack_fn = _resolve_from_dlpack_fn(
            self._worker_ctx.backend_name, device_class
        )

        runtime_kwargs: dict[str, Any] = {
            "device": axon_device,
            "timeout": self._config.timeout_ms,
        }
        if self._config.thread_pool_size is not None:
            runtime_kwargs["thread_pool_size"] = self._config.thread_pool_size

        runtime = axon_mod.AxonRuntime(self._worker_name, **runtime_kwargs)
        runtime.start()
        return axon_mod, runtime, from_dlpack_fn

    async def start(
        self,
        *,
        on_raw_frames: Callable[
            [tuple[TransportFrameEnvelope, ...]], Awaitable[tuple[int, ...]]
        ],
        on_control: Callable[[str, int, list[str], list[Any]], Awaitable[Any]],
    ) -> None:
        if self._started:
            return
        axon_mod, runtime, from_dlpack_fn = await asyncio.to_thread(
            self._init_runtime_blocking
        )
        self._axon_mod = axon_mod

        try:
            self._runtime = runtime
            if self._config.memory_policy_factory is not None:
                memory_policy = self._config.memory_policy_factory(self._worker_ctx)
            elif self._worker_ctx.placement_provider is not None:
                memory_policy = AxonDirectPlacementMemoryPolicy(self._worker_ctx)
            else:
                memory_policy = None
            retention_strategy = self._config.retention_strategy

            async def _handle_transport_frames(
                meta_i32: Any,
                table_lengths_i32: Any,
                all_i32: Any,
                all_i64: Any,
                host_meta_desc_i64: Any,
                host_meta_bytes_u8: Any,
                bulk_payload: Any = None,
            ) -> tuple[int, ...]:
                if bulk_payload is None:
                    bulk_tensors: tuple[Any, ...] = ()
                elif isinstance(bulk_payload, (list, tuple)):
                    bulk_tensors = tuple(bulk_payload)
                else:
                    bulk_tensors = (bulk_payload,)
                if retention_strategy is not None:
                    bulk_tensors = retention_strategy.wrap_received_bulk(bulk_tensors)
                try:
                    _, envelopes = decode_batch_from_axon_raw(
                        meta_i32,
                        table_lengths_i32,
                        all_i32,
                        all_i64,
                        host_meta_desc_i64,
                        host_meta_bytes_u8,
                        bulk_tensors,
                    )
                    return await on_raw_frames(envelopes)
                except BaseException:
                    for item in bulk_tensors:
                        if isinstance(item, DeferredPayloadHandle):
                            try:
                                item.release()
                            except Exception:
                                logger.warning(
                                    "Failed to release DeferredPayloadHandle on ingress error.",
                                    exc_info=True,
                                )
                    raise

            async def _handle_control(
                op_name: str,
                step: int,
                names: list[str],
                values: list[Any],
                _sender_spmd_code: int,
            ) -> Any:
                return await on_control(op_name, step, names, values)

            param_type = axon_mod.ParamType
            payload_type = axon_mod.PayloadType
            register_kwargs: dict[str, Any] = {
                "function_id": FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID,
                "function_name": "fluxway_receive_transport_frames",
                "param_types": [
                    param_type.VECTOR_INT32,
                    param_type.VECTOR_INT32,
                    param_type.VECTOR_INT32,
                    param_type.VECTOR_INT64,
                    param_type.VECTOR_INT64,
                    param_type.VECTOR_UINT8,
                ],
                "return_types": [param_type.VECTOR_INT64],
                "input_payload_type": payload_type.UCX_BUFFER_VEC,
                "return_payload_type": payload_type.NO_PAYLOAD,
                "callable": _handle_transport_frames,
                "from_dlpack_fn": from_dlpack_fn,
            }
            if memory_policy is not None:
                register_kwargs["memory_policy"] = memory_policy
            runtime.register_function_raw(**register_kwargs)

            runtime.register_function(
                _handle_control,
                FLUXWAY_AXON_CONTROL_FN_ID,
                function_name="fluxway_receive_control",
            )

            self._local_address = bytes(runtime.get_local_address())
            self._started = True
        except BaseException:
            self._runtime = None
            self._local_address = None
            self._started = False
            try:
                await asyncio.to_thread(runtime.stop)
            except Exception:
                logger.warning(
                    "Failed to stop AxonRuntime after startup failure.",
                    exc_info=True,
                )
            raise

    def export_descriptor(self, *, control_handle: Any) -> PeerEndpointDescriptor:
        if not self._started or self._local_address is None:
            raise RuntimeError(
                "AxonServerEndpoint must be started before export_descriptor()."
            )
        return PeerEndpointDescriptor(
            transport_type="axon",
            spmd_id=self._worker_ctx.spmd_id,
            rank=self._worker_ctx.rank,
            control_handle=control_handle,
            payload_device_class=self._worker_ctx.payload_device_class,
            endpoint_meta={
                "worker_name": self._worker_name,
                "ucp_address": self._local_address,
            },
        )

    @staticmethod
    def _validate_existing_handle(
        existing: AxonNativePeerHandle,
        peer_name: str,
        allow_heterogeneous_host_metadata: bool,
    ) -> AxonNativePeerHandle:
        if (
            existing.supports_heterogeneous_host_metadata
            != allow_heterogeneous_host_metadata
        ):
            raise ValueError(
                f"Conflicting allow_heterogeneous_host_metadata for peer {peer_name!r}: "
                f"existing={existing.supports_heterogeneous_host_metadata}, "
                f"requested={allow_heterogeneous_host_metadata}."
            )
        return existing

    async def connect_peer_handle(
        self,
        peer: PeerEndpointDescriptor,
        *,
        allow_heterogeneous_host_metadata: bool = True,
    ) -> AxonNativePeerHandle:
        if not self._started or self._runtime is None or self._axon_mod is None:
            raise RuntimeError(
                "AxonServerEndpoint must be started before connecting peers."
            )
        peer_name = peer.endpoint_meta.get("worker_name")
        ucp_address = peer.endpoint_meta.get("ucp_address")
        if not isinstance(peer_name, str) or not peer_name:
            raise ValueError(
                f"Axon PeerEndpointDescriptor for {peer.spmd_id}:{peer.rank} lacks worker_name."
            )
        if not isinstance(ucp_address, (bytes, bytearray)) or not ucp_address:
            raise ValueError(
                f"Axon PeerEndpointDescriptor for {peer.spmd_id}:{peer.rank} lacks ucp_address."
            )

        existing = self._connected_peers.get(peer_name)
        if existing is not None:
            return self._validate_existing_handle(
                existing, peer_name, allow_heterogeneous_host_metadata
            )

        in_flight = self._in_flight_connects.get(peer_name)
        if in_flight is None:
            runtime = self._runtime
            axon_mod = self._axon_mod

            async def _do_connect() -> AxonNativePeerHandle:
                try:
                    await runtime.connect_endpoint_async(ucp_address, peer_name)
                    handle = AxonNativePeerHandle(
                        axon_mod=axon_mod,
                        runtime=runtime,
                        peer_worker_name=peer_name,
                        payload_device_class=peer.payload_device_class,
                        allow_heterogeneous_host_metadata=allow_heterogeneous_host_metadata,
                    )
                    self._connected_peers[peer_name] = handle
                    return handle
                finally:
                    self._in_flight_connects.pop(peer_name, None)

            in_flight = asyncio.create_task(_do_connect())
            in_flight.add_done_callback(consume_task_exception)
            self._in_flight_connects[peer_name] = in_flight

        handle = await asyncio.shield(in_flight)
        return self._validate_existing_handle(
            handle, peer_name, allow_heterogeneous_host_metadata
        )

    async def stop(self) -> None:
        self._connected_peers.clear()
        pending = list(self._in_flight_connects.values())
        self._in_flight_connects.clear()
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        runtime = self._runtime
        self._runtime = None
        self._local_address = None
        self._started = False
        if runtime is not None:
            await asyncio.to_thread(runtime.stop)


__all__ = ["AxonServerEndpoint"]
