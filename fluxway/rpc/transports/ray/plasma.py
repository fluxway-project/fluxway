"""Ray Actor RPC + Plasma Object Store data-plane transport."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields as dataclass_fields
import math
from typing import Any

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
from fluxway.common.tensor.dlpack import (
    decode_ndarray_bytes,
    encode_ndarray_bytes,
)
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.rpc.contracts import (
    DataPlaneServerEndpoint,
    DataPlaneTransportPlugin,
    PeerEndpointDescriptor,
    TargetBufferReservationProvider,
    TransportConfig,
    TransportFrameEnvelope,
    TransportMetricsObserver,
    WorkerTransportContext,
    extract_transport_options,
    validated_transport_header,
)
from fluxway.rpc.primitives import (
    estimate_payload_bytes_and_gpu,
    known_payload_nbytes,
    synchronize_sender_events_sync,
)
from fluxway.rpc.transports.ray.base import RayRpcDataPlane, RayRpcServerEndpoint
from fluxway.rpc.transports.ray.resolver import (
    DEFAULT_EXTERNAL_SEGMENT_RESOLVER,
    ExternalSegmentDecoderEntry,
)


@dataclass(frozen=True, slots=True)
class RayPlasmaConfig(TransportConfig):
    transport_type: str = "ray"
    object_store_threshold_bytes: int = DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES

    def __post_init__(self) -> None:
        validate_ray_object_store_threshold_bytes(self.object_store_threshold_bytes)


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

    @classmethod
    def external_segment_decoder(cls) -> ExternalSegmentDecoderEntry:
        return _PLASMA_DECODER_ENTRY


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


_PLASMA_DECODER_ENTRY = ExternalSegmentDecoderEntry(
    extract_ref=lambda seg: seg.object_ref,
    decode=_reconstruct_object_store_segment,
    native_await=True,
)


async def resolve_ray_object_ref_segments(
    frames: tuple[TransportFrameEnvelope, ...],
    *,
    placement_provider: TargetBufferReservationProvider | None = None,
) -> tuple[TransportFrameEnvelope, ...]:
    """Await Plasma references and resolve registered external segments."""
    return await DEFAULT_EXTERNAL_SEGMENT_RESOLVER.resolve(
        frames, placement_provider=placement_provider
    )


class RayPlasmaCodec:
    """SegmentOffloadCodec spilling large CPU arrays to Ray Plasma as uint8 buffers."""

    __slots__ = ("_threshold_bytes", "_offload_threshold", "_metrics_observer")

    def __init__(
        self,
        *,
        object_store_threshold_bytes: int = DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
    ) -> None:
        self._threshold_bytes = validate_ray_object_store_threshold_bytes(
            object_store_threshold_bytes
        )
        self._offload_threshold = (
            min(self._threshold_bytes, DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES)
            if self._threshold_bytes > 0
            else DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES
        )
        self._metrics_observer: TransportMetricsObserver | None = None

    def set_metrics_observer(self, observer: TransportMetricsObserver | None) -> None:
        self._metrics_observer = observer

    @property
    def object_store_threshold_bytes(self) -> int:
        return self._threshold_bytes

    def needs_thread_offload(
        self, frames: tuple[TransportFrameEnvelope, ...]
    ) -> tuple[bool, bool]:
        est_bytes, has_gpu = estimate_payload_bytes_and_gpu(
            frames,
            external_segment_types=(RayObjectRefSegment,),
        )
        return has_gpu or est_bytes >= self._offload_threshold, has_gpu

    def serialize_segment(
        self,
        payload: Any,
        *,
        use_object_store: bool,
    ) -> Any:
        if isinstance(payload, RayObjectRefSegment):
            return payload
        if use_object_store:
            known_nbytes = known_payload_nbytes(payload)
            if known_nbytes is not None and known_nbytes < self._threshold_bytes:
                return ensure_cpu_serializable(payload)
            cpu_view = prepare_cpu_view_for_object_store(payload)
            if (
                isinstance(cpu_view, np.ndarray)
                and cpu_view.nbytes >= self._threshold_bytes
            ):
                return put_array_to_object_store(cpu_view)
            return ensure_cpu_serializable(cpu_view)
        return ensure_cpu_serializable(payload)

    def encode_batch(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        sender_events: tuple[tuple[int, Any], ...],
    ) -> tuple[tuple[TransportFrameEnvelope, ...], Any]:
        if sender_events:
            synchronize_sender_events_sync(sender_events)
        use_object_store = self._threshold_bytes > 0 and ray.is_initialized()
        wire_frames = tuple(
            TransportFrameEnvelope(
                header=validated_transport_header(frame.header),
                payload_segments=tuple(
                    self.serialize_segment(payload, use_object_store=use_object_store)
                    for payload in frame.payload_segments
                ),
            )
            for frame in frames
        )
        observer = self._metrics_observer
        if observer is not None:
            offload_bytes = 0
            inline_bytes = 0
            for wf in wire_frames:
                for seg in wf.payload_segments:
                    if isinstance(seg, RayObjectRefSegment):
                        offload_bytes += seg.nbytes
                    else:
                        inline_bytes += known_payload_nbytes(seg) or 0
            if offload_bytes > 0 or inline_bytes > 0:
                observer.record_plasma_transfer(
                    offload_bytes=offload_bytes, inline_bytes=inline_bytes
                )
        return wire_frames, None

    async def after_delivery(self, retention_token: Any) -> None:
        del retention_token


class RayPlasmaDataPlane(RayRpcDataPlane):
    """Ray-specific DataPlaneSender with Plasma Object Store zero-copy spill."""

    __slots__ = ("_plasma_codec",)
    preserve_host_payloads = True

    @classmethod
    def from_config(
        cls,
        handle: Any,
        sender_spmd_index: int,
        *,
        object_store_threshold_bytes: int | None = None,
        transport_config: TransportConfig | None = None,
    ) -> RayPlasmaDataPlane:
        if transport_config is not None:
            if not isinstance(transport_config, RayPlasmaConfig):
                raise TypeError(
                    f"RayPlasmaDataPlane.from_config requires RayPlasmaConfig, "
                    f"got {type(transport_config).__name__}."
                )
            return cls(
                handle,
                sender_spmd_index=sender_spmd_index,
                object_store_threshold_bytes=transport_config.object_store_threshold_bytes,
            )
        if object_store_threshold_bytes is None:
            return cls(handle, sender_spmd_index=sender_spmd_index)
        return cls(
            handle,
            sender_spmd_index=sender_spmd_index,
            object_store_threshold_bytes=object_store_threshold_bytes,
        )

    def __init__(
        self,
        handle: Any,
        sender_spmd_index: int,
        *,
        object_store_threshold_bytes: int = DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
    ) -> None:
        self._plasma_codec = RayPlasmaCodec(
            object_store_threshold_bytes=object_store_threshold_bytes
        )
        super().__init__(
            handle, sender_spmd_index=sender_spmd_index, codec=self._plasma_codec
        )

    @property
    def object_store_threshold_bytes(self) -> int:
        return self._plasma_codec.object_store_threshold_bytes

    def _serialize_segment(
        self,
        payload: Any,
        *,
        use_object_store: bool,
    ) -> Any:
        return self._plasma_codec.serialize_segment(
            payload, use_object_store=use_object_store
        )

    def __repr__(self) -> str:
        return f"RayPlasmaDataPlane(handle={self._handle})"


class RayPlasmaTransportPlugin(DataPlaneTransportPlugin):
    name = "ray"
    _ALLOWED_KEYS = frozenset(
        f.name for f in dataclass_fields(RayPlasmaConfig) if f.name != "transport_type"
    )

    def build_config(
        self,
        *,
        sender_options: Mapping[str, Any] | None = None,
        receiver_options: Mapping[str, Any] | None = None,
        legacy_object_store_threshold_bytes: int | None = None,
    ) -> RayPlasmaConfig:
        opts = extract_transport_options(
            sender_options,
            receiver_options,
            allowed_keys=self._ALLOWED_KEYS,
            transport_name="ray",
        )
        threshold = opts.get(
            "object_store_threshold_bytes", legacy_object_store_threshold_bytes
        )
        if threshold is None:
            return RayPlasmaConfig()
        return RayPlasmaConfig(object_store_threshold_bytes=threshold)

    def create_server_endpoint(
        self,
        worker_ctx: WorkerTransportContext,
        config: TransportConfig,
    ) -> RayRpcServerEndpoint:
        del config
        return RayRpcServerEndpoint("ray", worker_ctx)

    async def connect_peer(
        self,
        local_endpoint: DataPlaneServerEndpoint | None,
        peer: PeerEndpointDescriptor,
        *,
        sender_spmd_index: int,
        config: TransportConfig,
    ) -> RayPlasmaDataPlane:
        del local_endpoint
        if not isinstance(config, RayPlasmaConfig):
            raise TypeError(
                f"RayPlasmaTransportPlugin requires RayPlasmaConfig, got {type(config).__name__}."
            )
        return RayPlasmaDataPlane(
            peer.control_handle,
            sender_spmd_index=sender_spmd_index,
            object_store_threshold_bytes=config.object_store_threshold_bytes,
        )


__all__ = [
    "RayPlasmaDataPlane",
    "RayObjectRefSegment",
    "RayPlasmaCodec",
    "RayPlasmaConfig",
    "RayPlasmaTransportPlugin",
    "put_array_to_object_store",
    "resolve_ray_object_ref_segments",
]
