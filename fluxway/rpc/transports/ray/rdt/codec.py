"""Ray Direct Transport (RDT) tensor conversion, batch codec, target-buffer placement, and retention."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import threading
import time
from typing import Any

import numpy as np
import ray

from fluxway.common.runtime.transport import (
    DEFAULT_RAY_RDT_BACKEND,
    DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S,
    validate_non_negative_int,
    validate_positive_timeout_s,
    validate_rdt_backend_name,
)
from fluxway.common.tensor.backend import ensure_cpu_serializable
from fluxway.common.tensor.dlpack import (
    is_jax_array,
    is_torch_tensor,
    numpy_to_torch_cpu_zerocopy,
    prepare_torch_for_dlpack,
    torch_cpu_tensor_to_numpy_zerocopy,
)
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.rpc.contracts import (
    ReservedTargetSlice,
    TargetBufferReservationProvider,
    TransportFrameEnvelope,
    TransportMetricsObserver,
    validated_transport_header,
)
from fluxway.rpc.primitives import (
    await_future_pinned,
    is_gpu_payload,
    is_payload_contiguous,
    known_payload_nbytes,
    synchronize_sender_events_sync,
)
from fluxway.rpc.transports.ray.rdt.config import (
    RayRdtConfig,
    get_rdt_backend_capabilities,
    validate_one_sided_rdt_backend,
)
from fluxway.rpc.transports.ray.resolver import (
    ExclusiveThreadExecutor,
    ExternalSegmentDecoderEntry,
    PreparedTargetBuffers,
)

VALID_RDT_ORIGIN_FRAMEWORKS: tuple[str, ...] = ("torch", "jax", "numpy")


def to_rdt_torch_tensor(payload: Any) -> tuple[Any, str, str, tuple[int, ...]]:
    """Zero-copy conversion of Torch / JAX / CuPy / contiguous CPU NumPy payload to torch.Tensor."""
    import torch

    if is_torch_tensor(payload):
        if not payload.is_contiguous():
            raise ValueError(
                "RayRdtDataPlane requires contiguous torch.Tensor payloads; "
                "silent copy fallback is forbidden."
            )
        dtype_name = DTypeRegistry.resolve(payload.dtype).name
        return payload, "torch", dtype_name, tuple(int(d) for d in payload.shape)

    if is_jax_array(payload):
        tensor = torch.from_dlpack(payload)
        if not tensor.is_contiguous():
            raise ValueError("RayRdtDataPlane requires contiguous jax.Array payloads.")
        dtype_name = DTypeRegistry.resolve(payload.dtype).name
        return tensor, "jax", dtype_name, tuple(int(d) for d in payload.shape)

    if isinstance(payload, np.ndarray):
        if not payload.flags.c_contiguous:
            raise ValueError(
                "RayRdtDataPlane requires C-contiguous np.ndarray payloads."
            )
        spec = DTypeRegistry.resolve(payload.dtype)
        tensor = numpy_to_torch_cpu_zerocopy(payload, torch)
        return tensor, "numpy", spec.name, tuple(int(d) for d in payload.shape)

    if hasattr(payload, "__dlpack__"):
        if not is_payload_contiguous(payload, transport_name="Ray RDT"):
            raise ValueError("RayRdtDataPlane requires contiguous DLPack payloads.")
        tensor = torch.from_dlpack(payload)
        dtype_name = DTypeRegistry.resolve(tensor.dtype).name
        return tensor, "torch", dtype_name, tuple(tensor.shape)

    raise TypeError(
        f"RayRdtDataPlane cannot transfer payload of type {type(payload).__name__}."
    )


def decode_rdt_tensor(
    raw_tensor: Any,
    origin_framework: str,
    *,
    placed: bool = False,
) -> Any:
    """Restore an RDT-received torch.Tensor into its origin framework (zero-copy, extended dtypes)."""
    if origin_framework == "torch":
        return raw_tensor
    if origin_framework == "jax":
        import jax.dlpack

        prepared = prepare_torch_for_dlpack(
            raw_tensor, operation="Ray RDT JAX DLPack restore"
        )
        return jax.dlpack.from_dlpack(prepared)
    if origin_framework == "numpy":
        if is_torch_tensor(raw_tensor):
            if getattr(raw_tensor, "is_cuda", False):
                if placed:
                    return raw_tensor
                raise ValueError(
                    "RayRdtDataPlane received a CUDA torch.Tensor for a 'numpy' payload; "
                    "silent D2H copy fallback is forbidden."
                )
            return torch_cpu_tensor_to_numpy_zerocopy(raw_tensor)
        if is_gpu_payload(raw_tensor):
            if placed:
                return raw_tensor
            raise ValueError(
                "RayRdtDataPlane received a GPU payload for a 'numpy' payload; "
                "silent D2H copy fallback is forbidden."
            )
        return np.asarray(raw_tensor)
    raise ValueError(
        f"Unsupported RDT origin_framework={origin_framework!r}; expected one of "
        f"{VALID_RDT_ORIGIN_FRAMEWORKS}."
    )


# Dedicated bounded executor for blocking ray.experimental.rdt.wait_tensor_freed
# calls so slow receivers can never starve the event loop's default thread pool.
_RETENTION_EXECUTOR_LOCK = threading.Lock()
_RETENTION_EXECUTOR: ThreadPoolExecutor | None = None


def _get_retention_executor() -> ThreadPoolExecutor:
    global _RETENTION_EXECUTOR
    executor = _RETENTION_EXECUTOR
    if executor is not None:
        return executor
    with _RETENTION_EXECUTOR_LOCK:
        if _RETENTION_EXECUTOR is None:
            _RETENTION_EXECUTOR = ThreadPoolExecutor(
                max_workers=8,
                thread_name_prefix="fluxway-rdt-retention",
            )
        return _RETENTION_EXECUTOR


class ProducerRetentionGuard:
    """Confirm producer-side RDT tensor release before dropping strong references."""

    __slots__ = ("_wait_freed_timeout_s", "_strict_wait_freed")

    def __init__(
        self,
        *,
        strict_wait_freed: bool = True,
        wait_freed_timeout_s: float = DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S,
    ) -> None:
        self._wait_freed_timeout_s = validate_positive_timeout_s(
            wait_freed_timeout_s,
            field_name="wait_freed_timeout_s",
        )
        self._strict_wait_freed = strict_wait_freed

    async def confirm_rdt_tensors_freed(self, tensors: tuple[Any, ...]) -> None:
        """Await ``ray.experimental.rdt.wait_tensor_freed`` on a dedicated executor."""
        if not tensors or not self._strict_wait_freed:
            return
        from ray.experimental.rdt import wait_tensor_freed

        deadline = time.monotonic() + self._wait_freed_timeout_s
        loop = asyncio.get_running_loop()
        executor = _get_retention_executor()

        def _wait_all() -> None:
            for tensor in tensors:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "Timed out waiting for RDT producer tensor release "
                        f"after {self._wait_freed_timeout_s:.1f}s."
                    )
                wait_tensor_freed(tensor, timeout=remaining)

        await await_future_pinned(
            loop.run_in_executor(executor, _wait_all),
            pinned=tensors,
            owner="ProducerRetentionGuard",
            method_name="confirm_rdt_tensors_freed",
        )


@dataclass(frozen=True, slots=True)
class RayRdtSegmentSlice:
    """Slice pointer into a single batched RDT ObjectRef shared across frames.

    Packing all qualifying tensors in a coalesced batch into ONE ray.put() call
    minimizes GCS metadata lookups and NIXL/CUDA-IPC handshakes while preserving
    exact per-frame payload_segments slots and zero-copy framework restoration.
    """

    object_ref: ray.ObjectRef
    tensor_index: int
    origin_framework: str
    dtype_name: str
    shape: tuple[int, ...]
    target_device: str | None = None
    batch_size: int = 1
    supports_direct_target_buffers: bool = False
    rdt_backend: str = DEFAULT_RAY_RDT_BACKEND

    def __post_init__(self) -> None:
        if self.object_ref is None:
            raise ValueError("RayRdtSegmentSlice.object_ref must not be None.")
        validate_non_negative_int(
            self.tensor_index, field_name="RayRdtSegmentSlice.tensor_index"
        )
        if self.origin_framework not in VALID_RDT_ORIGIN_FRAMEWORKS:
            raise ValueError(
                f"Unsupported RayRdtSegmentSlice.origin_framework={self.origin_framework!r}."
            )
        if not isinstance(self.dtype_name, str) or not self.dtype_name:
            raise ValueError(
                f"RayRdtSegmentSlice.dtype_name must be a non-empty str, got {self.dtype_name!r}."
            )
        DTypeRegistry.resolve(self.dtype_name)
        if not isinstance(self.shape, tuple) or any(
            type(dim) is not int or dim < 0 for dim in self.shape
        ):
            raise ValueError(
                f"RayRdtSegmentSlice.shape must be a tuple of non-negative ints, got {self.shape!r}."
            )
        if type(self.batch_size) is not int or self.batch_size <= self.tensor_index:
            raise ValueError(
                f"RayRdtSegmentSlice.batch_size={self.batch_size!r} must be an int "
                f"strictly greater than tensor_index={self.tensor_index}."
            )
        if type(self.supports_direct_target_buffers) is not bool:
            raise TypeError(
                "RayRdtSegmentSlice.supports_direct_target_buffers must be bool."
            )
        normalized_backend = validate_rdt_backend_name(self.rdt_backend).upper()
        object.__setattr__(self, "rdt_backend", normalized_backend)

    @classmethod
    def external_segment_decoder(cls) -> ExternalSegmentDecoderEntry:
        return _RDT_DECODER_ENTRY


def _set_rdt_target_for_ref(ref: Any, target_buffers: list[Any]) -> None:
    from ray.experimental.rdt import set_target_for_ref

    set_target_for_ref(ref, target_buffers)


def _pre_get_rdt_slice(ref: Any, seg: RayRdtSegmentSlice) -> None:
    if seg.target_device is not None:
        from ray.experimental.rdt import set_target_device_for_ref

        set_target_device_for_ref(ref, seg.target_device)


def _prepare_rdt_target_buffers(
    ref: Any,
    slice_bindings: list[tuple[RayRdtSegmentSlice, Any, int, int]],
    placement_provider: TargetBufferReservationProvider,
) -> PreparedTargetBuffers | None:
    """Reserve direct-write NIXL target buffers before ray.get() and return pin anchor.

    Only invoked for backends that natively support ``set_target_for_ref`` (e.g. NIXL);
    ``CUDA_IPC`` sets ``supports_direct_target_buffers=False`` and never enters this path.
    """
    if not slice_bindings or not any(
        seg.supports_direct_target_buffers for seg, _, _, _ in slice_bindings
    ):
        return None

    batch_size = slice_bindings[0][0].batch_size
    by_tensor_index: dict[int, tuple[RayRdtSegmentSlice, Any, int, int]] = {}
    for seg, frame_header, frame_idx, seg_arg_index in slice_bindings:
        if seg.batch_size != batch_size:
            raise ValueError(
                f"Mismatched RayRdtSegmentSlice.batch_size for shared ObjectRef: "
                f"expected {batch_size}, got {seg.batch_size}."
            )
        if not seg.supports_direct_target_buffers:
            return None
        by_tensor_index[seg.tensor_index] = (
            seg,
            frame_header,
            frame_idx,
            seg_arg_index,
        )

    if len(by_tensor_index) != batch_size:
        return None

    reservations_by_frame: dict[int, dict[int, ReservedTargetSlice]] = {}
    target_list: list[Any] = [None] * batch_size
    pinned_owners: list[Any] = []
    placed_frame_segments: set[tuple[int, int]] = set()
    reserved_count = 0
    inferred_device: Any = None

    try:
        for tensor_idx in range(batch_size):
            seg, frame_header, frame_idx, seg_arg_index = by_tensor_index[tensor_idx]
            frame_res = reservations_by_frame.get(frame_idx)
            if frame_res is None:
                frame_res = placement_provider.reserve_for_frame(
                    frame_header, prefer_torch_tensor=True
                )
                reservations_by_frame[frame_idx] = frame_res
            reserved = frame_res.get(seg_arg_index)
            if reserved is None:
                continue
            buf = reserved.buffer
            if not (
                is_torch_tensor(buf)
                and buf.is_contiguous()
                and tuple(int(d) for d in buf.shape) == seg.shape
                and DTypeRegistry.resolve(buf.dtype).name == seg.dtype_name
            ):
                raise ValueError(
                    "Ray RDT direct-placement target buffer mismatch: "
                    f"expected contiguous torch.Tensor shape={seg.shape} dtype={seg.dtype_name!r}, "
                    f"got {type(buf).__name__} shape={getattr(buf, 'shape', None)} "
                    f"dtype={getattr(buf, 'dtype', None)}."
                )
            target_list[tensor_idx] = buf
            pinned_owners.append(reserved.storage_owner)
            placed_frame_segments.add((frame_idx, seg_arg_index))
            reserved_count += 1
            if inferred_device is None:
                inferred_device = buf.device

        if reserved_count == 0:
            for frame_res in reservations_by_frame.values():
                if frame_res:
                    placement_provider.release_reservations(frame_res)
            return None

        if reserved_count < batch_size:
            import torch

            for tensor_idx in range(batch_size):
                if target_list[tensor_idx] is not None:
                    continue
                seg, _, _, _ = by_tensor_index[tensor_idx]
                torch_dtype = DTypeRegistry.to_torch_dtype(seg.dtype_name, torch)
                if seg.target_device is not None:
                    device: Any = seg.target_device
                elif seg.origin_framework == "numpy":
                    device = "cpu"
                else:
                    device = inferred_device if inferred_device is not None else "cpu"
                target_list[tensor_idx] = torch.empty(
                    seg.shape, dtype=torch_dtype, device=device
                )

        _set_rdt_target_for_ref(ref, target_list)
        return PreparedTargetBuffers(
            pinned=(target_list, tuple(pinned_owners)),
            placed_frame_segments=frozenset(placed_frame_segments),
            reservations=tuple(res for res in reservations_by_frame.values() if res),
        )
    except BaseException:
        for frame_res in reservations_by_frame.values():
            if frame_res:
                placement_provider.release_reservations(frame_res)
        raise


def _extract_batch_slice(seg: RayRdtSegmentSlice, raw_batch: Any) -> Any:
    return (
        raw_batch[seg.tensor_index]
        if isinstance(raw_batch, (list, tuple))
        else raw_batch
    )


def _decode_rdt_placed_slice(seg: RayRdtSegmentSlice, raw_batch: Any) -> Any:
    """Zero-copy decode for slices already written into a pre-reserved target slice."""
    tensor = _extract_batch_slice(seg, raw_batch)
    if seg.origin_framework == "jax" and is_torch_tensor(tensor):
        if tensor.is_cuda:
            return tensor
        return decode_rdt_tensor(tensor, "numpy", placed=True)
    return decode_rdt_tensor(tensor, seg.origin_framework, placed=True)


def _decode_rdt_slice(seg: RayRdtSegmentSlice, raw_batch: Any) -> Any:
    return decode_rdt_tensor(
        _extract_batch_slice(seg, raw_batch), seg.origin_framework, placed=False
    )


def _select_rdt_fetch_executor(
    seg: RayRdtSegmentSlice,
) -> ExclusiveThreadExecutor | None:
    return get_rdt_backend_capabilities(seg.rdt_backend).fetch_executor


_RDT_DECODER_ENTRY = ExternalSegmentDecoderEntry(
    extract_ref=lambda seg: seg.object_ref,
    decode=_decode_rdt_slice,
    pre_get=_pre_get_rdt_slice,
    prepare_target_buffers=_prepare_rdt_target_buffers,
    decode_placed=_decode_rdt_placed_slice,
    fetch_executor=_select_rdt_fetch_executor,
)


@dataclass(slots=True)
class _RdtBatchRetentionToken:
    """Mutable retention token so release_ref() clears batch_ref in place across call frames."""

    batch_ref: Any
    batch_tensors: tuple[Any, ...]

    def release_ref(self) -> tuple[Any, ...]:
        self.batch_ref = None
        tensors = self.batch_tensors
        self.batch_tensors = ()
        return tensors


class RayRdtCodec:
    """Batch-level SegmentOffloadCodec packing all eligible tensors into ONE RDT ray.put()."""

    __slots__ = (
        "_backend",
        "_min_bytes",
        "_target_device",
        "_retention_guard",
        "_metrics_observer",
    )

    def __init__(self, config: RayRdtConfig) -> None:
        self._backend = validate_one_sided_rdt_backend(config.rdt_backend)
        self._min_bytes = config.min_bytes
        self._target_device = config.target_device
        self._retention_guard = ProducerRetentionGuard(
            wait_freed_timeout_s=config.wait_freed_timeout_s,
            strict_wait_freed=config.strict_wait_freed,
        )
        self._metrics_observer: TransportMetricsObserver | None = None

    def set_metrics_observer(self, observer: TransportMetricsObserver | None) -> None:
        self._metrics_observer = observer

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def min_bytes(self) -> int:
        return self._min_bytes

    def _should_offload_segment(self, seg: Any) -> tuple[bool, bool]:
        gpu = is_gpu_payload(seg)
        if gpu:
            return True, True
        nbytes = known_payload_nbytes(seg)
        return (nbytes is not None and nbytes >= self._min_bytes), False

    def needs_thread_offload(
        self, frames: tuple[TransportFrameEnvelope, ...]
    ) -> tuple[bool, bool]:
        has_gpu = False
        has_offloadable = False
        for frame in frames:
            for seg in frame.payload_segments:
                if isinstance(seg, RayRdtSegmentSlice):
                    continue
                offload, gpu = self._should_offload_segment(seg)
                if gpu:
                    has_gpu = True
                if offload:
                    has_offloadable = True
        return has_offloadable, has_gpu

    def encode_batch(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        sender_events: tuple[tuple[int, Any], ...],
    ) -> tuple[tuple[TransportFrameEnvelope, ...], Any]:
        if not ray.is_initialized():
            raise RuntimeError(
                "RayRdtDataPlane requires Ray to be initialized; silent fallback is forbidden."
            )

        caps = get_rdt_backend_capabilities(self._backend)
        if sender_events:
            synchronize_sender_events_sync(
                sender_events,
                on_stream=caps.bind_cuda_stream,
            )

        # Single pass across ALL frames: pack qualifying bulk tensors into 1 batched ray.put.
        batch_tensors: list[Any] = []
        frame_entries: list[list[tuple[bool, Any]]] = []
        for frame in frames:
            validated_transport_header(frame.header)
            entries: list[tuple[bool, Any]] = []
            for seg in frame.payload_segments:
                if isinstance(seg, RayRdtSegmentSlice):
                    entries.append((False, seg))
                    continue
                should_rdt, _ = self._should_offload_segment(seg)
                if should_rdt:
                    tensor, origin_fw, dtype_name, shape = to_rdt_torch_tensor(seg)
                    tensor_idx = len(batch_tensors)
                    batch_tensors.append(tensor)
                    entries.append((True, (tensor_idx, origin_fw, dtype_name, shape)))
                else:
                    entries.append((False, ensure_cpu_serializable(seg)))
            frame_entries.append(entries)

        if not batch_tensors:
            observer = self._metrics_observer
            if observer is not None:
                observer.record_rdt_transfer(direct=False)
            wire_frames = tuple(
                TransportFrameEnvelope(
                    header=frame.header,
                    payload_segments=tuple(item for _, item in entries),
                )
                for frame, entries in zip(frames, frame_entries, strict=True)
            )
            return wire_frames, None

        # ONE batched ray.put for the entire coalesced batch -> 1 ObjectRef!
        batch_ref = ray.put(batch_tensors, _tensor_transport=self._backend)
        batch_size = len(batch_tensors)
        supports_direct_target_buffers = caps.supports_direct_target_buffers
        target_device = self._target_device
        wire_frames = tuple(
            TransportFrameEnvelope(
                header=frame.header,
                payload_segments=tuple(
                    RayRdtSegmentSlice(
                        object_ref=batch_ref,
                        tensor_index=payload[0],
                        origin_framework=payload[1],
                        dtype_name=payload[2],
                        shape=payload[3],
                        target_device=target_device,
                        batch_size=batch_size,
                        supports_direct_target_buffers=supports_direct_target_buffers,
                        rdt_backend=self._backend,
                    )
                    if is_rdt
                    else payload
                    for is_rdt, payload in entries
                ),
            )
            for frame, entries in zip(frames, frame_entries, strict=True)
        )
        return wire_frames, _RdtBatchRetentionToken(
            batch_ref=batch_ref,
            batch_tensors=tuple(batch_tensors),
        )

    async def after_delivery(self, retention_token: Any) -> None:
        if retention_token is None:
            return
        # Clear sender-side ObjectRef in place across all stack frames before waiting.
        batch_tensors = retention_token.release_ref()
        observer = self._metrics_observer
        if observer is not None:
            t0_ns = time.perf_counter_ns()
            await self._retention_guard.confirm_rdt_tensors_freed(batch_tensors)
            wait_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
            observer.record_rdt_transfer(direct=True, wait_freed_ms=wait_ms)
            return
        await self._retention_guard.confirm_rdt_tensors_freed(batch_tensors)


__all__ = [
    "ProducerRetentionGuard",
    "RayRdtCodec",
    "RayRdtSegmentSlice",
    "VALID_RDT_ORIGIN_FRAMEWORKS",
    "decode_rdt_tensor",
    "to_rdt_torch_tensor",
]
