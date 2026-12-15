"""
Fluxway Data Plane RPC Protocol.
Used for high-performance peer-to-peer data transmission (Tensors).
Control plane operations (scheduling, heartbeats) still use native Ray.
"""

from abc import ABC, abstractmethod
import asyncio
from contextlib import nullcontext
from dataclasses import dataclass
from enum import StrEnum
from inspect import isawaitable
import logging
import math
from typing import Any, ClassVar

import numpy as np
import ray

from fluxway.common.runtime.transport import (
    DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
    validate_ray_object_store_threshold_bytes,
)
from fluxway.common.tensor.backend import (
    ensure_cpu_serializable,
    prepare_cpu_view_for_object_store,
)
from fluxway.common.tensor.cuda_lease import record_cuda_stream_event, torch_cuda_stream
from fluxway.common.tensor.dlpack import (
    decode_ndarray_bytes,
    encode_ndarray_bytes,
    is_torch_tensor,
)
from fluxway.common.tensor.dtype import (
    DLDeviceType,
    DTypeRegistry,
    is_gpu_device_type,
)
from fluxway.common.tensor.protocol import (
    DLPackTensor,
    dlpack_device,
)
from fluxway.transport.manifest import TransportFrameHeader

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RayObjectRefSegment:
    """Zero-copy Ray Plasma Object Store reference for a large payload segment.

    Arrays are stored in Plasma as 1-D C-contiguous ``uint8`` byte buffers so
    that all 23 FluxWay dtypes (including ``ml_dtypes`` such as ``bfloat16`` and
    ``float8_*``) round-trip without pickle copies and reconstruct in O(1) via
    ``.view(dtype).reshape(shape)`` on the receiver.
    """

    object_ref: ray.ObjectRef
    dtype_name: str
    shape: tuple[int, ...]
    nbytes: int

    def __post_init__(self) -> None:
        if self.object_ref is None:
            raise ValueError("RayObjectRefSegment.object_ref must not be None.")
        if not isinstance(self.dtype_name, str) or not self.dtype_name:
            raise ValueError(
                f"RayObjectRefSegment.dtype_name must be a non-empty str, got {self.dtype_name!r}."
            )
        spec = DTypeRegistry.resolve(self.dtype_name)
        if not isinstance(self.shape, tuple) or any(
            type(dim) is not int or dim < 0 for dim in self.shape
        ):
            raise ValueError(
                f"RayObjectRefSegment.shape must be a tuple of non-negative ints, got {self.shape!r}."
            )
        expected_nbytes = math.prod(self.shape) * spec.itemsize
        if type(self.nbytes) is not int or self.nbytes != expected_nbytes:
            raise ValueError(
                f"RayObjectRefSegment.nbytes={self.nbytes!r} does not match "
                f"shape={self.shape} and dtype={self.dtype_name!r} (expected {expected_nbytes})."
            )


@dataclass(frozen=True, slots=True)
class TransportFrameEnvelope:
    header: TransportFrameHeader
    payload_segments: tuple[DLPackTensor | RayObjectRefSegment, ...]
    # Local fences never cross the wire.
    producer_events: tuple[tuple[int, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class ReceiverIngressCompletion:
    """Carrier proof that receiver ingress completed for one frame batch."""

    result: Any
    receiver_accepted: bool = True
    producer_retention_released: bool = True

    def __post_init__(self) -> None:
        if type(self.receiver_accepted) is not bool:
            raise TypeError("receiver_accepted must be bool.")
        if type(self.producer_retention_released) is not bool:
            raise TypeError("producer_retention_released must be bool.")


class PayloadDeviceClass(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


class AxonCompletionMode(StrEnum):
    RECEIVER_SUCCESS = "receiver_success"
    SEND_ENQUEUED = "send_enqueued"


def _coerce_payload_device_class(value: PayloadDeviceClass | str) -> PayloadDeviceClass:
    if isinstance(value, PayloadDeviceClass):
        return value
    try:
        return PayloadDeviceClass(value)
    except ValueError as exc:
        raise ValueError(f"Unsupported payload device class {value!r}.") from exc


def _coerce_axon_completion_mode(value: AxonCompletionMode | str) -> AxonCompletionMode:
    if isinstance(value, AxonCompletionMode):
        return value
    try:
        return AxonCompletionMode(value)
    except ValueError as exc:
        raise ValueError(f"Unsupported Axon completion mode {value!r}.") from exc


def payload_device_class(payload_iov: Any) -> PayloadDeviceClass:
    device_type, _ = dlpack_device(payload_iov, name="Axon payload iov")
    if device_type == int(DLDeviceType.CPU):
        return PayloadDeviceClass.CPU
    if device_type == int(DLDeviceType.CUDA):
        return PayloadDeviceClass.CUDA
    raise TypeError(
        f"Unsupported DLPack device type {device_type} for Axon payload iov."
    )


def validate_payload_iov_device_class(
    payload_iovs: tuple[Any, ...],
    *,
    expected_device_class: PayloadDeviceClass | str | None = None,
) -> PayloadDeviceClass | None:
    expected = (
        None
        if expected_device_class is None
        else _coerce_payload_device_class(expected_device_class)
    )
    actual: PayloadDeviceClass | None = None
    for index, payload_iov in enumerate(payload_iovs):
        current = payload_device_class(payload_iov)
        if actual is None:
            actual = current
        elif current is not actual:
            raise ValueError(
                "Axon payload iovs must share one device class; "
                f"payload 0 is {actual.value}, payload {index} is {current.value}."
            )

    if expected is not None and actual is not None and actual is not expected:
        raise ValueError(
            "Axon payload iov source device class does not match destination "
            f"device class: source={actual.value} destination={expected.value}."
        )
    return expected if actual is None else actual


def _validate_sender_spmd_code(sender_spmd_code: int) -> int:
    if type(sender_spmd_code) is not int or sender_spmd_code < 0:
        raise ValueError(
            f"sender_spmd_code must be a non-negative int, got {sender_spmd_code!r}."
        )
    return sender_spmd_code


def _validated_transport_header(header: TransportFrameHeader) -> TransportFrameHeader:
    if not isinstance(header, TransportFrameHeader):
        raise TypeError(
            f"header must be TransportFrameHeader, got {type(header).__name__}."
        )
    header.validate()
    return header


async def _await_required(result: Any, owner: str, method_name: str) -> Any:
    if not isawaitable(result):
        raise TypeError(f"{owner} {method_name} must return an awaitable.")
    return await result


async def _await_ray_object_ref(ref: Any) -> Any:
    if not isinstance(ref, ray.ObjectRef):
        raise TypeError(
            f"Ray ObjectRef wait requires ObjectRef, got {type(ref).__name__}."
        )

    try:
        return await ref
    except asyncio.CancelledError:
        ray.cancel(ref, force=False)
        raise


def put_array_to_object_store(arr: np.ndarray[Any, Any]) -> RayObjectRefSegment:
    """Put a C-contiguous NumPy array into the Ray Plasma Object Store as raw bytes."""
    byte_view, dtype_name, shape, nbytes = encode_ndarray_bytes(arr)
    object_ref = ray.put(byte_view)
    return RayObjectRefSegment(
        object_ref=object_ref,
        dtype_name=dtype_name,
        shape=shape,
        nbytes=nbytes,
    )


def _reconstruct_object_store_segment(
    seg: RayObjectRefSegment,
    raw_buf: np.ndarray[Any, Any],
) -> np.ndarray[Any, Any]:
    """Reconstruct a zero-copy readonly ndarray from a Plasma ``uint8`` buffer."""
    return decode_ndarray_bytes(
        raw_buf,
        seg.dtype_name,
        seg.shape,
        expected_nbytes=seg.nbytes,
    )


def resolve_ray_object_ref_segments_sync(
    frames: tuple[TransportFrameEnvelope, ...],
) -> tuple[TransportFrameEnvelope, ...]:
    """Batch-resolve any ``RayObjectRefSegment`` entries in *frames* synchronously."""
    refs: list[ray.ObjectRef] = []
    for frame in frames:
        for seg in frame.payload_segments:
            if isinstance(seg, RayObjectRefSegment):
                refs.append(seg.object_ref)
    if not refs:
        return frames
    raw_buffers = ray.get(refs)
    cursor = 0
    resolved_frames: list[TransportFrameEnvelope] = []
    for frame in frames:
        new_segments: list[DLPackTensor] = []
        changed = False
        for seg in frame.payload_segments:
            if isinstance(seg, RayObjectRefSegment):
                new_segments.append(
                    _reconstruct_object_store_segment(seg, raw_buffers[cursor])
                )
                cursor += 1
                changed = True
            else:
                new_segments.append(seg)
        resolved_frames.append(
            TransportFrameEnvelope(
                header=frame.header,
                payload_segments=tuple(new_segments),
                producer_events=frame.producer_events,
            )
            if changed
            else frame
        )
    return tuple(resolved_frames)


async def resolve_ray_object_ref_segments(
    frames: tuple[TransportFrameEnvelope, ...],
) -> tuple[TransportFrameEnvelope, ...]:
    """Batch-resolve any ``RayObjectRefSegment`` entries off the event loop."""
    has_ref = any(
        isinstance(seg, RayObjectRefSegment)
        for frame in frames
        for seg in frame.payload_segments
    )
    if not has_ref:
        return frames
    return await asyncio.to_thread(resolve_ray_object_ref_segments_sync, frames)


def _known_payload_nbytes(payload: Any) -> int | None:
    if isinstance(payload, np.ndarray):
        return payload.nbytes
    if is_torch_tensor(payload):
        return int(payload.numel() * payload.element_size())
    nbytes = getattr(payload, "nbytes", None)
    if isinstance(nbytes, int) and not isinstance(nbytes, bool) and nbytes >= 0:
        return nbytes
    return None


def _is_gpu_payload(payload: Any) -> bool:
    if is_torch_tensor(payload):
        return bool(getattr(payload, "is_cuda", False))
    dlpack_device_fn = getattr(payload, "__dlpack_device__", None)
    if callable(dlpack_device_fn):
        dev_type, _ = dlpack_device_fn()
        return is_gpu_device_type(int(dev_type))
    return hasattr(payload, "__cuda_array_interface__")


def _estimate_payload_bytes_and_gpu(
    frames: tuple[TransportFrameEnvelope, ...],
) -> tuple[int, bool]:
    total_bytes = 0
    has_gpu = False
    for frame in frames:
        for payload in frame.payload_segments:
            if isinstance(payload, RayObjectRefSegment):
                continue
            known_nbytes = _known_payload_nbytes(payload)
            if known_nbytes is not None:
                total_bytes += known_nbytes
            if not has_gpu and _is_gpu_payload(payload):
                has_gpu = True
    return total_bytes, has_gpu


def capture_cuda_events(payloads: tuple[Any, ...]) -> tuple[tuple[int, Any], ...]:
    """Record once per device on the thread that built the payloads."""
    streams = {}
    for payload in payloads:
        stream = torch_cuda_stream(payload)
        if stream is not None:
            streams[payload.__dlpack_device__()[1]] = stream
    return tuple(
        (device, record_cuda_stream_event(stream)) for device, stream in streams.items()
    )


def _is_cuda_payload_contiguous(payload: Any) -> bool:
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
            itemsize = np.dtype(typestr).itemsize
            expected = []
            stride = itemsize
            for dim in reversed(shape):
                expected.append(stride)
                stride *= max(int(dim), 1)
            expected.reverse()
            return tuple(strides) == tuple(expected)
    raise TypeError(
        f"Cannot verify contiguity of Axon CUDA payload {type(payload).__name__}; "
        "expected is_contiguous(), flags.c_contiguous, or __cuda_array_interface__."
    )


def _synchronize_cuda_events(events: list[Any]) -> None:
    for event in events:
        event.synchronize()


async def _prepare_cuda_payloads_for_axon(
    frames: tuple[TransportFrameEnvelope, ...],
    handle: Any,
) -> None:
    for frame in frames:
        for payload in frame.payload_segments:
            if not _is_cuda_payload_contiguous(payload):
                raise ValueError("Axon CUDA transport requires contiguous payloads.")
    wait = getattr(handle, "wait_cuda_event", None)
    get_stream = getattr(handle, "get_cuda_stream", None)
    pending = []
    for frame in frames:
        for device, event in frame.producer_events or capture_cuda_events(
            frame.payload_segments
        ):
            if callable(wait):
                wait(event)
                continue
            stream = (
                get_stream(device)
                if callable(get_stream)
                else getattr(handle, "cuda_stream", None)
            )
            if stream is not None:
                stream.wait_event(event)
            else:
                pending.append(event)
    if pending:
        await asyncio.to_thread(_synchronize_cuda_events, pending)


class DataPlaneCallable(ABC):
    """
    Abstract base class providing a decoupled interface for data transmission.
    Allows replacing Ray's .remote() with other RPC libraries without changing worker logic.
    """

    @classmethod
    def from_config(
        cls,
        handle: Any,
        sender_spmd_code: int,
        *,
        object_store_threshold_bytes: int | None = None,
    ) -> "DataPlaneCallable":
        del object_store_threshold_bytes
        return cls(handle, sender_spmd_code=sender_spmd_code)

    @abstractmethod
    def __init__(self, handle: Any, sender_spmd_code: int):
        pass

    @abstractmethod
    async def receive_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> ReceiverIngressCompletion:
        """Send a batch and return the carrier's receiver-ingress proof."""
        pass

    @abstractmethod
    async def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        """
        Data Plane: Method for state data transmission.
        """
        pass


class RayActorDataPlane(DataPlaneCallable):
    """
    Ray-specific implementation of DataPlaneCallable.

    Arrays whose byte size meets or exceeds ``object_store_threshold_bytes`` are
    placed in the Ray Plasma Object Store as ``RayObjectRefSegment`` entries so
    colocated receivers map them zero-copy without inline RPC pickle overhead.
    """

    @classmethod
    def from_config(
        cls,
        handle: Any,
        sender_spmd_code: int,
        *,
        object_store_threshold_bytes: int | None = None,
    ) -> "RayActorDataPlane":
        if object_store_threshold_bytes is None:
            return cls(handle, sender_spmd_code=sender_spmd_code)
        return cls(
            handle,
            sender_spmd_code=sender_spmd_code,
            object_store_threshold_bytes=object_store_threshold_bytes,
        )

    def __init__(
        self,
        handle: Any,
        sender_spmd_code: int,
        *,
        object_store_threshold_bytes: int = DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
    ):
        self._handle = handle
        self._sender_spmd_code = _validate_sender_spmd_code(sender_spmd_code)
        self._object_store_threshold_bytes = validate_ray_object_store_threshold_bytes(
            object_store_threshold_bytes
        )

    @property
    def object_store_threshold_bytes(self) -> int:
        return self._object_store_threshold_bytes

    def _serialize_segment(
        self,
        payload: Any,
        *,
        use_object_store: bool,
    ) -> Any:
        if isinstance(payload, RayObjectRefSegment):
            return payload
        if use_object_store:
            known_nbytes = _known_payload_nbytes(payload)
            if (
                known_nbytes is not None
                and known_nbytes < self._object_store_threshold_bytes
            ):
                return ensure_cpu_serializable(payload)
            cpu_view = prepare_cpu_view_for_object_store(payload)
            if (
                isinstance(cpu_view, np.ndarray)
                and cpu_view.nbytes >= self._object_store_threshold_bytes
            ):
                return put_array_to_object_store(cpu_view)
            return ensure_cpu_serializable(cpu_view)
        return ensure_cpu_serializable(payload)

    async def receive_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> ReceiverIngressCompletion:
        return await self.receive_transport_frames_profiled(
            frames, profiler_recorder=None
        )

    async def receive_transport_frames_profiled(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        profiler_recorder: Any | None,
    ) -> ReceiverIngressCompletion:
        if not frames:
            raise ValueError("receive_transport_frames requires at least one frame.")
        payload_count = sum(len(frame.payload_segments) for frame in frames)
        use_object_store = (
            self._object_store_threshold_bytes > 0 and ray.is_initialized()
        )
        est_bytes, has_gpu = _estimate_payload_bytes_and_gpu(frames)
        # Keep large inline copies off the event loop even when Plasma is disabled
        # or configured with a threshold larger than the default 1 MiB.
        offload_threshold = (
            min(
                self._object_store_threshold_bytes,
                DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
            )
            if self._object_store_threshold_bytes > 0
            else DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES
        )
        offload_to_thread = has_gpu or est_bytes >= offload_threshold

        events = (
            tuple(
                pair
                for frame in frames
                for pair in (
                    frame.producer_events or capture_cuda_events(frame.payload_segments)
                )
            )
            if has_gpu
            else ()
        )

        def serialize_frames() -> tuple[TransportFrameEnvelope, ...]:
            if events:
                import torch

                for device, event in events:
                    torch.cuda.current_stream(device).wait_event(event)
            return tuple(
                TransportFrameEnvelope(
                    header=_validated_transport_header(frame.header),
                    payload_segments=tuple(
                        self._serialize_segment(
                            payload, use_object_store=use_object_store
                        )
                        for payload in frame.payload_segments
                    ),
                )
                for frame in frames
            )

        with (
            profiler_recorder.data_plane_ray_payload_serialize(
                frame_count=len(frames), payload_count=payload_count
            )
            if profiler_recorder is not None
            else nullcontext()
        ):
            if offload_to_thread:
                ser_task = asyncio.create_task(asyncio.to_thread(serialize_frames))
                try:
                    cpu_frames = await asyncio.shield(ser_task)
                except asyncio.CancelledError:
                    while not ser_task.done():
                        try:
                            await asyncio.wait((ser_task,))
                        except asyncio.CancelledError:
                            continue
                    if not ser_task.cancelled():
                        exc = ser_task.exception()
                        if exc is not None:
                            logger.debug(
                                "Ray payload serialization failed after cancellation: %r",
                                exc,
                            )
                    raise
            else:
                cpu_frames = serialize_frames()
        with (
            profiler_recorder.data_plane_ray_rpc_submit(frame_count=len(frames))
            if profiler_recorder is not None
            else nullcontext()
        ):
            ref = self._handle.receive_transport_frames.remote(cpu_frames)
        async with (
            profiler_recorder.data_plane_ray_rpc_wait(frame_count=len(frames))
            if profiler_recorder is not None
            else nullcontext()
        ):
            return ReceiverIngressCompletion(await _await_ray_object_ref(ref))

    async def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        ref = self._handle.receive_control.remote(op_name, step, names, values)
        return await _await_ray_object_ref(ref)

    def __repr__(self):
        return f"RayActorDataPlane(handle={self._handle})"


class LocalWorkerDataPlane(DataPlaneCallable):
    def __init__(self, handle: Any, sender_spmd_code: int):
        self._handle = handle
        self._sender_spmd_code = _validate_sender_spmd_code(sender_spmd_code)
        if getattr(handle, "receive_transport_frames", None) is None:
            raise TypeError(
                "LocalWorkerDataPlane handle must expose receive_transport_frames."
            )
        if getattr(handle, "receive_control", None) is None:
            raise TypeError("LocalWorkerDataPlane handle must expose receive_control.")

    async def receive_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> ReceiverIngressCompletion:
        if not frames:
            raise ValueError("receive_transport_frames requires at least one frame.")
        validated_frames = tuple(
            TransportFrameEnvelope(
                header=_validated_transport_header(frame.header),
                payload_segments=tuple(frame.payload_segments),
            )
            for frame in frames
        )
        return ReceiverIngressCompletion(
            await _await_required(
                self._handle.receive_transport_frames(validated_frames),
                "LocalWorkerDataPlane",
                "receive_transport_frames",
            )
        )

    async def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        return await _await_required(
            self._handle.receive_control(op_name, step, names, values),
            "LocalWorkerDataPlane",
            "receive_control",
        )

    def __repr__(self):
        return f"LocalWorkerDataPlane(handle={self._handle})"


class AxonDataPlane(DataPlaneCallable):
    def __init__(self, handle: Any, sender_spmd_code: int):
        self._handle = handle
        self._sender_spmd_code = _validate_sender_spmd_code(sender_spmd_code)
        destination_device_class = getattr(handle, "payload_device_class", None)
        if destination_device_class is None:
            raise TypeError(
                "AxonDataPlane handle must expose payload_device_class for "
                "source/destination iov device validation."
            )
        self._payload_device_class = _coerce_payload_device_class(
            destination_device_class
        )
        completion_mode = getattr(handle, "completion_mode", None)
        if completion_mode is None:
            raise TypeError(
                "AxonDataPlane handle must expose completion_mode="
                "'receiver_success' for Local Deposit Boundary semantics."
            )
        self._completion_mode = _coerce_axon_completion_mode(completion_mode)
        if self._completion_mode is not AxonCompletionMode.RECEIVER_SUCCESS:
            raise ValueError(
                "AxonDataPlane requires completion_mode='receiver_success'; "
                f"got {self._completion_mode.value!r}. send_enqueued hides receiver "
                "deposit/assemble failures from the current step."
            )

    async def receive_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> ReceiverIngressCompletion:
        if not frames:
            raise ValueError("receive_transport_frames requires at least one frame.")
        validated_frames = tuple(
            TransportFrameEnvelope(
                header=_validated_transport_header(frame.header),
                payload_segments=tuple(frame.payload_segments),
            )
            for frame in frames
        )
        payload_class = validate_payload_iov_device_class(
            tuple(
                payload
                for frame in validated_frames
                for payload in frame.payload_segments
            ),
            expected_device_class=self._payload_device_class,
        )
        invoke = getattr(self._handle, "invoke_transport_frames", None)
        if invoke is None:
            raise TypeError("AxonDataPlane handle must expose invoke_transport_frames.")
        assert payload_class is not None, (
            "payload_class must not be None when expected_device_class is provided"
        )
        if payload_class is PayloadDeviceClass.CUDA:
            await _prepare_cuda_payloads_for_axon(frames, self._handle)
        delivery = _await_required(
            invoke(validated_frames, payload_class.value, self._sender_spmd_code),
            "Axon handle",
            "invoke_transport_frames",
        )
        if payload_class is not PayloadDeviceClass.CUDA:
            return ReceiverIngressCompletion(await delivery)
        # A submitted DMA read cannot be cancelled by dropping its Python waiter.
        # Keep validated_frames alive until the receiver settles, even on timeout.
        transfer = asyncio.create_task(delivery)
        try:
            return ReceiverIngressCompletion(await asyncio.shield(transfer))
        except asyncio.CancelledError:
            while not transfer.done():
                try:
                    await asyncio.wait((transfer,))
                except asyncio.CancelledError:
                    continue
            if not transfer.cancelled():
                exc = transfer.exception()
                if exc is not None:
                    logger.warning(
                        "Axon CUDA transfer failed after caller cancellation: %r",
                        exc,
                    )
            raise

    async def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        invoke = getattr(self._handle, "invoke_control", None)
        if invoke is None:
            raise TypeError("AxonDataPlane handle must expose invoke_control.")
        return await _await_required(
            invoke(op_name, step, names, values, self._sender_spmd_code),
            "Axon handle",
            "invoke_control",
        )

    def __repr__(self):
        return (
            "AxonDataPlane("
            f"handle={self._handle}, payload_device_class={self._payload_device_class.value}, "
            f"completion_mode={self._completion_mode.value})"
        )


class DataPlaneRegistry:
    """Registry for data plane implementations."""

    _registry: ClassVar[dict[str, type[DataPlaneCallable]]] = {}

    @classmethod
    def register(cls, name: str, impl_cls: type[DataPlaneCallable]) -> None:
        cls._registry[name] = impl_cls

    @classmethod
    def create(
        cls,
        transport_type: str,
        handle: Any,
        sender_spmd_code: int,
        *,
        object_store_threshold_bytes: int | None = None,
    ) -> DataPlaneCallable:
        impl_cls = cls._registry.get(transport_type)
        if impl_cls is None:
            raise ValueError(f"Unknown transport_type: {transport_type}")
        return impl_cls.from_config(
            handle,
            sender_spmd_code=sender_spmd_code,
            object_store_threshold_bytes=object_store_threshold_bytes,
        )


# Register default Ray implementation
DataPlaneRegistry.register("ray", RayActorDataPlane)
DataPlaneRegistry.register("axon", AxonDataPlane)
