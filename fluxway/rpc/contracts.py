"""Layer-0 stable data-plane contracts and immutable descriptors (closed for modification)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from fluxway.common.runtime.transport import validate_non_negative_int
from fluxway.common.tensor.dlpack import normalize_device_str
from fluxway.common.tensor.dtype import DLDeviceType
from fluxway.common.tensor.protocol import dlpack_device
from fluxway.transport.frame import TransportFrameHeader


class PayloadDeviceClass(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


def coerce_str_enum[E: StrEnum](value: E | str, enum_cls: type[E], label: str) -> E:
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(value)
    except ValueError as exc:
        raise ValueError(f"Unsupported {label} {value!r}.") from exc


def coerce_payload_device_class(value: PayloadDeviceClass | str) -> PayloadDeviceClass:
    return coerce_str_enum(value, PayloadDeviceClass, "payload device class")


def validated_transport_header(header: TransportFrameHeader) -> TransportFrameHeader:
    if not isinstance(header, TransportFrameHeader):
        raise TypeError(
            f"header must be TransportFrameHeader, got {type(header).__name__}."
        )
    header.validate()
    return header


def payload_device_class(payload_segment: Any) -> PayloadDeviceClass:
    device_type, _ = dlpack_device(payload_segment, name="Payload segment")
    if device_type == int(DLDeviceType.CPU):
        return PayloadDeviceClass.CPU
    if device_type == int(DLDeviceType.CUDA):
        return PayloadDeviceClass.CUDA
    raise TypeError(f"Unsupported DLPack device type {device_type} for Payload iov.")


def validate_payload_segments_device_class(
    payload_segments: tuple[Any, ...],
    *,
    expected_device_class: PayloadDeviceClass | str | None = None,
) -> PayloadDeviceClass | None:
    expected = (
        None
        if expected_device_class is None
        else coerce_payload_device_class(expected_device_class)
    )
    actual: PayloadDeviceClass | None = None
    for index, payload_segment in enumerate(payload_segments):
        current = payload_device_class(payload_segment)
        if actual is None:
            actual = current
        elif current is not actual:
            raise ValueError(
                "Payload segments must share one device class; "
                f"payload 0 is {actual.value}, payload {index} is {current.value}."
            )

    if expected is not None and actual is not None and actual is not expected:
        raise ValueError(
            "Payload segment source device class does not match destination "
            f"device class: source={actual.value} destination={expected.value}."
        )
    return expected if actual is None else actual


@runtime_checkable
class DeferredPayloadHandle(Protocol):
    """Zero-cost OCP anchor for C++ deferred-materialization backing stores (e.g. Axon std::hive)."""

    def materialize(self) -> Any: ...

    def release(self) -> None: ...


@dataclass(frozen=True, slots=True)
class TransportFrameEnvelope:
    header: TransportFrameHeader
    payload_segments: tuple[Any, ...]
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


@dataclass(frozen=True, slots=True)
class TransportConfig:
    """Immutable base configuration for a data-plane transport link."""

    transport_type: str


def extract_transport_options(
    sender_options: Mapping[str, Any] | None,
    receiver_options: Mapping[str, Any] | None,
    *,
    allowed_keys: frozenset[str],
    transport_name: str,
) -> dict[str, Any]:
    """Merge receiver/sender transport options and fail fast on any unknown key."""
    merged: dict[str, Any] = {}
    if receiver_options:
        merged.update(receiver_options)
    if sender_options:
        merged.update(sender_options)
    unknown = sorted(k for k in merged if k not in allowed_keys)
    if unknown:
        raise ValueError(
            f"Unknown transport_options for transport {transport_name!r}: {unknown}. "
            f"Allowed keys: {sorted(allowed_keys)}."
        )
    return merged


@dataclass(frozen=True, slots=True)
class PeerEndpointDescriptor:
    """Serializable peer endpoint metadata exchanged via the control plane."""

    transport_type: str
    spmd_id: str
    rank: int
    control_handle: Any
    payload_device_class: PayloadDeviceClass = PayloadDeviceClass.CPU
    endpoint_meta: Mapping[str, Any] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        if not isinstance(self.transport_type, str) or not self.transport_type:
            raise ValueError("PeerEndpointDescriptor.transport_type must be non-empty.")
        if not isinstance(self.spmd_id, str) or not self.spmd_id:
            raise ValueError("PeerEndpointDescriptor.spmd_id must be non-empty.")
        validate_non_negative_int(self.rank, field_name="PeerEndpointDescriptor.rank")
        coerced = coerce_payload_device_class(self.payload_device_class)
        object.__setattr__(self, "payload_device_class", coerced)
        if not isinstance(self.endpoint_meta, MappingProxyType):
            object.__setattr__(
                self, "endpoint_meta", MappingProxyType(dict(self.endpoint_meta))
            )

    def __getstate__(self) -> dict[str, Any]:
        return {
            "transport_type": self.transport_type,
            "spmd_id": self.spmd_id,
            "rank": self.rank,
            "control_handle": self.control_handle,
            "payload_device_class": self.payload_device_class.value,
            "endpoint_meta": dict(self.endpoint_meta),
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        object.__setattr__(self, "transport_type", state["transport_type"])
        object.__setattr__(self, "spmd_id", state["spmd_id"])
        object.__setattr__(self, "rank", state["rank"])
        object.__setattr__(self, "control_handle", state["control_handle"])
        object.__setattr__(
            self,
            "payload_device_class",
            coerce_payload_device_class(state["payload_device_class"]),
        )
        object.__setattr__(
            self,
            "endpoint_meta",
            MappingProxyType(dict(state["endpoint_meta"])),
        )


@dataclass(frozen=True, slots=True)
class ReservedTargetSlice:
    """Pre-receive writable slice view into a final consumer tensor buffer.

    ``storage_owner`` retains a strong reference to the backing parent tensor
    or sink so transports that hold only weakrefs to target buffers (such as
    Ray RDT NIXL ``set_target_for_ref``) cannot observe premature deallocation.
    """

    payload_segment_index: int
    buffer: Any
    storage_owner: Any
    transfer_code: int
    step: int
    sender_rank: int


@runtime_checkable
class TargetBufferReservationProvider(Protocol):
    """Receiver-side OCP hook reserving direct-write slices from frame headers."""

    def reserve_for_frame(
        self,
        header: TransportFrameHeader,
        *,
        prefer_torch_tensor: bool = False,
    ) -> dict[int, ReservedTargetSlice]: ...

    def release_reservations(
        self,
        reservations: Mapping[int, ReservedTargetSlice],
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class WorkerTransportContext:
    """Worker-local context supplied when materializing a DataPlaneServerEndpoint."""

    spmd_id: str
    rank: int
    local_rank: int
    tensor_device: str
    control_handle: Any = None
    backend_name: str = "hybrid"
    placement_provider: TargetBufferReservationProvider | None = None

    @property
    def payload_device_class(self) -> PayloadDeviceClass:
        normalized = normalize_device_str(self.tensor_device)
        return (
            PayloadDeviceClass.CUDA
            if normalized.startswith("cuda")
            else PayloadDeviceClass.CPU
        )


class HybridLogicalClockBridge(Protocol):
    """Protocol satisfied by profiler HLC clock adapters."""

    def receive_carrier(self, carrier: Any, result: Any) -> Any: ...


class TransportMetricsObserver(Protocol):
    """Layer-0 optional observer for DETAILED transport metrics (zero monitoring imports)."""

    def record_rdt_transfer(
        self, *, direct: bool, wait_freed_ms: float = 0.0
    ) -> None: ...

    def record_plasma_transfer(
        self, *, offload_bytes: int, inline_bytes: int
    ) -> None: ...

    def record_axon_fence(self, fence_ms: float) -> None: ...


@dataclass(frozen=True, slots=True)
class TransportTelemetryAdapter:
    """Connect-time telemetry adapter replacing isinstance dispatch in profiler wrappers."""

    clock_mode: str = "ray"
    receive_frames_profiled: (
        Callable[
            [tuple[TransportFrameEnvelope, ...], Any],
            Awaitable[ReceiverIngressCompletion],
        ]
        | None
    ) = None
    clock_bridge_factory: Callable[[], HybridLogicalClockBridge] | None = None


class DataPlaneSender(ABC):
    """Decoupled sender-side data-plane interface (open for extension, closed for modification)."""

    preserve_host_payloads: bool = False

    @classmethod
    def from_config(
        cls,
        handle: Any,
        sender_spmd_index: int,
        *,
        object_store_threshold_bytes: int | None = None,
        transport_config: TransportConfig | None = None,
    ) -> DataPlaneSender:
        del handle, sender_spmd_index, object_store_threshold_bytes, transport_config
        raise NotImplementedError(
            f"{cls.__name__} must implement from_config() for DataPlaneRegistry.create()."
        )

    @abstractmethod
    def receive_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> Awaitable[ReceiverIngressCompletion]:
        """Send a batch and return an awaitable resolving to ReceiverIngressCompletion."""
        pass

    @abstractmethod
    def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Awaitable[Any]:
        """Send control-plane state arguments to the target peer."""
        pass

    def telemetry_adapter(self) -> TransportTelemetryAdapter:
        """Return connect-time telemetry hooks without runtime isinstance branching."""
        return TransportTelemetryAdapter(clock_mode="ray", receive_frames_profiled=None)

    def set_metrics_observer(self, observer: TransportMetricsObserver | None) -> None:
        """Attach an optional Layer-0 transport metrics observer (DETAILED mode only)."""
        del observer
        return None

    async def close(self) -> None:
        """Release any sender-side resources bound to this link."""
        return None


class DataPlaneServerEndpoint(ABC):
    """Symmetric receiver-side transport endpoint owned by an SPMDWorker."""

    @abstractmethod
    async def start(
        self,
        *,
        on_raw_frames: Callable[
            [tuple[TransportFrameEnvelope, ...]], Awaitable[tuple[int, ...]]
        ],
        on_control: Callable[[str, int, list[str], list[Any]], Awaitable[Any]],
    ) -> None:
        pass

    @abstractmethod
    def export_descriptor(self, *, control_handle: Any) -> PeerEndpointDescriptor:
        pass

    @abstractmethod
    async def stop(self) -> None:
        pass


class DataPlaneTransportPlugin(ABC):
    """Unified OCP plugin contract for two-phase endpoint exchange and worker-local connect."""

    name: str
    requires_local_endpoint_for_connect: bool = False

    @abstractmethod
    def build_config(
        self,
        *,
        sender_options: Mapping[str, Any] | None = None,
        receiver_options: Mapping[str, Any] | None = None,
        legacy_object_store_threshold_bytes: int | None = None,
    ) -> TransportConfig:
        pass

    @abstractmethod
    def create_server_endpoint(
        self,
        worker_ctx: WorkerTransportContext,
        config: TransportConfig,
    ) -> DataPlaneServerEndpoint:
        pass

    @abstractmethod
    async def connect_peer(
        self,
        local_endpoint: DataPlaneServerEndpoint | None,
        peer: PeerEndpointDescriptor,
        *,
        sender_spmd_index: int,
        config: TransportConfig,
    ) -> DataPlaneSender:
        pass


__all__ = [
    "DataPlaneSender",
    "DataPlaneServerEndpoint",
    "DataPlaneTransportPlugin",
    "DeferredPayloadHandle",
    "HybridLogicalClockBridge",
    "PayloadDeviceClass",
    "PeerEndpointDescriptor",
    "ReceiverIngressCompletion",
    "ReservedTargetSlice",
    "TargetBufferReservationProvider",
    "TransportConfig",
    "TransportFrameEnvelope",
    "TransportMetricsObserver",
    "TransportTelemetryAdapter",
    "WorkerTransportContext",
    "coerce_payload_device_class",
    "coerce_str_enum",
    "extract_transport_options",
    "payload_device_class",
    "validate_payload_segments_device_class",
    "validated_transport_header",
]
