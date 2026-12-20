"""Layer-1 zero-overhead shared primitives (DRY across Axon, Ray Plasma, Ray RDT, and Bridge)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from inspect import isawaitable
import logging
from math import prod
from typing import Any, ClassVar, Protocol

import numpy as np

from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.tensor.cuda_lease import record_cuda_stream_event, torch_cuda_stream
from fluxway.common.tensor.dlpack import (
    _get_cupy_module,
    is_cupy_array,
    is_gpu_payload,
    is_jax_array,
    is_torch_tensor,
)
from fluxway.rpc.contracts import (
    PayloadDeviceClass,
    TransportFrameEnvelope,
    validated_transport_header,
)

logger = logging.getLogger(__name__)


def sanitize_wire_frames(
    frames: tuple[TransportFrameEnvelope, ...],
    *,
    owner: str,
) -> tuple[TransportFrameEnvelope, ...]:
    """Validate frame headers and strip local producer_events before wire delivery."""
    if not frames:
        raise ValueError(f"{owner} requires at least one TransportFrameEnvelope.")
    has_local_events = False
    for frame in frames:
        validated_transport_header(frame.header)
        if frame.producer_events:
            has_local_events = True
    if not has_local_events:
        return frames
    return tuple(
        TransportFrameEnvelope(
            header=frame.header,
            payload_segments=frame.payload_segments,
        )
        for frame in frames
    )


def known_payload_nbytes(payload: Any) -> int | None:
    if isinstance(payload, np.ndarray):
        return payload.nbytes
    if is_torch_tensor(payload):
        return int(payload.numel() * payload.element_size())
    nbytes = getattr(payload, "nbytes", None)
    if isinstance(nbytes, int) and not isinstance(nbytes, bool) and nbytes >= 0:
        return nbytes
    return None


def is_payload_contiguous(payload: Any, *, transport_name: str = "Axon CUDA") -> bool:
    contiguous_fn = getattr(payload, "is_contiguous", None)
    if callable(contiguous_fn):
        return bool(contiguous_fn())
    flags = getattr(payload, "flags", None)
    c_contiguous = getattr(flags, "c_contiguous", None)
    if isinstance(c_contiguous, bool):
        return c_contiguous
    cai = getattr(payload, "__cuda_array_interface__", None)
    if isinstance(cai, dict):
        strides = cai.get("strides")
        if strides is None:
            return True
        shape = cai.get("shape")
        typestr = cai.get("typestr")
        if shape is not None and typestr is not None:
            if len(strides) != len(shape):
                return False
            if any(int(dim) == 0 for dim in shape):
                return True
            itemsize = np.dtype(typestr).itemsize
            expected = itemsize
            for dim, actual_stride in zip(
                reversed(shape), reversed(strides), strict=True
            ):
                dim_int = int(dim)
                if dim_int > 1:
                    if int(actual_stride) != expected:
                        return False
                    expected *= dim_int
            return True
    if is_jax_array(payload) or callable(getattr(payload, "block_until_ready", None)):
        return True
    raise TypeError(
        f"Cannot verify contiguity of {transport_name} payload {type(payload).__name__}; "
        "expected is_contiguous(), flags.c_contiguous, __cuda_array_interface__, or jax.Array."
    )


def estimate_payload_bytes_and_gpu(
    frames: tuple[TransportFrameEnvelope, ...],
    *,
    external_segment_types: tuple[type, ...] = (),
) -> tuple[int, bool]:
    total_bytes = 0
    has_gpu = False
    for frame in frames:
        for payload in frame.payload_segments:
            if external_segment_types and isinstance(payload, external_segment_types):
                continue
            nbytes = known_payload_nbytes(payload)
            if nbytes is not None:
                total_bytes += nbytes
            if not has_gpu and is_gpu_payload(payload):
                has_gpu = True
    return total_bytes, has_gpu


def capture_cuda_events(payloads: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    return capture_payload_metadata(payloads, measure_bytes=False)[0]


def capture_payload_metadata(
    payloads: tuple[Any, ...], *, measure_bytes: bool
) -> tuple[tuple[tuple[int, Any], ...], int]:
    """Record producer fences once per CUDA device on the thread that built payloads.

    Supports PyTorch CUDA tensors (CUDA stream events), JAX GPU arrays (including
    JaxViewWrapper), and CuPy GPU arrays.
    """
    streams: dict[int, Any] = {}
    extra_fences: list[tuple[int, Any]] = []
    cupy_devices: set[int] = set()
    size = 0
    for payload in payloads:
        if measure_bytes:
            size += prod(payload.shape) * DTypeRegistry.resolve(payload.dtype).itemsize
        if isinstance(payload, np.ndarray):
            continue
        stream = torch_cuda_stream(payload)
        if stream is not None:
            dev_id = int(payload.__dlpack_device__()[1])
            if dev_id not in streams:
                streams[dev_id] = stream
            continue
        if is_torch_tensor(payload):
            continue
        raw_jax = getattr(payload, "arr", payload)
        if (
            is_jax_array(payload)
            or callable(getattr(raw_jax, "block_until_ready", None))
        ) and is_gpu_payload(payload):
            device_id = int(payload.__dlpack_device__()[1])
            extra_fences.append((device_id, _JaxReadyEvent(raw_jax)))
            continue
        if is_cupy_array(payload):
            dev = getattr(payload, "device", None)
            dev_id = int(getattr(dev, "id", 0)) if dev is not None else 0
            cupy_devices.add(dev_id)
    events: list[tuple[int, Any]] = [
        (device, record_cuda_stream_event(stream)) for device, stream in streams.items()
    ]
    if cupy_devices:
        cupy = _get_cupy_module()
        if cupy is None:
            raise RuntimeError("CuPy CUDA event capture requires CuPy.")
        for dev_id in sorted(cupy_devices):
            with cupy.cuda.Device(dev_id):
                ev = cupy.cuda.Event()
                ev.record()
            events.append((dev_id, _CuPyReadyEvent(ev)))
    events.extend(extra_fences)
    return tuple(events), size


class _CuPyReadyEvent:
    """Event adapter for CuPy asynchronous device arrays."""

    requires_host_sync: ClassVar[bool] = True
    __slots__ = ("_event",)

    def __init__(self, event: Any) -> None:
        self._event = event

    def synchronize(self) -> None:
        self._event.synchronize()

    def query(self) -> bool:
        return bool(self._event.done)


class _JaxReadyEvent:
    """Minimal event adapter for JAX asynchronous device arrays."""

    requires_host_sync: ClassVar[bool] = True
    __slots__ = ("_array",)

    def __init__(self, array: Any) -> None:
        self._array = array

    def synchronize(self) -> None:
        block_fn = getattr(self._array, "block_until_ready", None)
        if callable(block_fn):
            block_fn()

    def query(self) -> bool:
        is_ready = getattr(self._array, "is_ready", None)
        return bool(is_ready()) if callable(is_ready) else False


def synchronize_device_events(events: list[Any]) -> None:
    for event in events:
        event.synchronize()


def synchronize_sender_events_sync(
    sender_events: tuple[tuple[int, Any], ...],
    *,
    on_stream: Callable[[Any], None] | None = None,
) -> None:
    """Shared synchronous sender-event fence for Ray Plasma, Ray RDT, and RDT bridge."""
    if not sender_events:
        return
    torch_mod = None
    for device, event in sender_events:
        if getattr(event, "requires_host_sync", False):
            event.synchronize()
            continue
        if torch_mod is None:
            import torch as torch_mod
        stream = torch_mod.cuda.current_stream(device)
        stream.wait_event(event)
        if on_stream is not None:
            on_stream(stream)


class DeviceFenceProvider(Protocol):
    """Connect-time bound strategy to fence GPU producer writes before DMA/RDMA read."""

    async def fence_frames(
        self, frames: tuple[TransportFrameEnvelope, ...]
    ) -> None: ...


class CudaDeviceFenceProvider:
    """Connect-time specialized GPU fence provider for PyTorch CUDA Events and JAX arrays.

    Resolves handle stream/event hooks ONCE at connect time (zero per-call getattr).
    """

    __slots__ = ("_wait_cuda_event", "_get_cuda_stream", "_static_cuda_stream")

    def __init__(self, handle: Any | None = None) -> None:
        wait = getattr(handle, "wait_cuda_event", None) if handle is not None else None
        get_stream = (
            getattr(handle, "get_cuda_stream", None) if handle is not None else None
        )
        static_stream = (
            getattr(handle, "cuda_stream", None) if handle is not None else None
        )
        self._wait_cuda_event = wait if callable(wait) else None
        self._get_cuda_stream = get_stream if callable(get_stream) else None
        self._static_cuda_stream = static_stream

    async def fence_frames(self, frames: tuple[TransportFrameEnvelope, ...]) -> None:
        wait_fn = self._wait_cuda_event
        get_stream = self._get_cuda_stream
        static_stream = self._static_cuda_stream
        pending_host_sync: list[Any] = []
        all_events: list[tuple[int, Any]] = []
        uncaptured_payloads: list[Any] = []
        for frame in frames:
            if frame.producer_events:
                all_events.extend(frame.producer_events)
            else:
                uncaptured_payloads.extend(frame.payload_segments)
        if uncaptured_payloads:
            all_events.extend(capture_cuda_events(tuple(uncaptured_payloads)))

        for device, event in all_events:
            if getattr(event, "requires_host_sync", False):
                if not event.query():
                    pending_host_sync.append(event)
                continue
            if wait_fn is not None:
                wait_fn(event)
                continue
            stream = get_stream(device) if get_stream is not None else static_stream
            if stream is not None:
                stream.wait_event(event)
            else:
                query_fn = getattr(event, "query", None)
                if not (callable(query_fn) and query_fn()):
                    pending_host_sync.append(event)

        if pending_host_sync:
            await asyncio.to_thread(synchronize_device_events, pending_host_sync)


def resolve_device_fence_provider(
    device_class: PayloadDeviceClass,
    handle: Any | None = None,
) -> DeviceFenceProvider | None:
    if device_class is PayloadDeviceClass.CUDA:
        return CudaDeviceFenceProvider(handle)
    return None


async def await_required(result: Any, owner: str, method_name: str) -> Any:
    if not isawaitable(result):
        raise TypeError(f"{owner} {method_name} must return an awaitable.")
    return await result


async def await_future_pinned(
    awaitable: Any,
    *,
    pinned: Any,
    owner: str,
    method_name: str,
    poll_fn: Callable[[], Any] | None = None,
) -> Any:
    """Await a DMA/RPC operation while preserving Zero-Yield and cancellation-safe pinning.

    1. AxonFuture fast path: invokes lock-free wake-queue poll and returns immediately
       when complete (0 Task allocation, 0 event-loop yield).
    2. Native asyncio.Future slow path: shields the underlying Future directly (no
       asyncio.create_task overhead) and keeps *pinned* referenced until settlement.
    3. Generic coroutine path (e.g. Python async handles): wraps once in Task + shield
       so a submitted DMA read cannot drop *pinned* on caller cancellation.
    """
    if not isawaitable(awaitable):
        raise TypeError(f"{owner} {method_name} must return an awaitable.")

    inner_future: asyncio.Future[Any] | None = None
    get_inner = getattr(awaitable, "get_asyncio_future", None)
    if callable(get_inner):
        if poll_fn is not None:
            poll_fn()
        candidate = get_inner()
        if isinstance(candidate, asyncio.Future):
            inner_future = candidate
    elif isinstance(awaitable, asyncio.Future):
        if poll_fn is not None:
            poll_fn()
        inner_future = awaitable

    fut: asyncio.Future[Any]
    if inner_future is not None:
        if inner_future.done():
            return inner_future.result()
        fut = inner_future
    else:
        fut = asyncio.ensure_future(awaitable)

    try:
        return await asyncio.shield(fut)
    except asyncio.CancelledError:
        while not fut.done():
            try:
                await asyncio.wait((fut,))
            except asyncio.CancelledError:
                continue
        if not fut.cancelled():
            exc = fut.exception()
            if exc is not None:
                logger.warning(
                    "%s %s failed after caller cancellation: %r",
                    owner,
                    method_name,
                    exc,
                )
        del pinned
        raise


def _is_deferred_payload_handle(seg: Any) -> bool:
    seg_type = type(seg)
    if seg_type is np.ndarray or is_torch_tensor(seg):
        return False
    return callable(getattr(seg, "materialize", None)) and callable(
        getattr(seg, "release", None)
    )


def materialize_deferred_segments(
    segments: tuple[Any, ...],
) -> tuple[Any, ...]:
    """Zero-cost fast check materializing DeferredPayloadHandle entries if present."""
    for seg in segments:
        if _is_deferred_payload_handle(seg):
            return tuple(
                s.materialize() if _is_deferred_payload_handle(s) else s
                for s in segments
            )
    return segments


__all__ = [
    "CudaDeviceFenceProvider",
    "DeviceFenceProvider",
    "await_future_pinned",
    "await_required",
    "capture_cuda_events",
    "estimate_payload_bytes_and_gpu",
    "is_gpu_payload",
    "is_jax_array",
    "is_payload_contiguous",
    "known_payload_nbytes",
    "materialize_deferred_segments",
    "resolve_device_fence_provider",
    "sanitize_wire_frames",
    "synchronize_device_events",
    "synchronize_sender_events_sync",
]
