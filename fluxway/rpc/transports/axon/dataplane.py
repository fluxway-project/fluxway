"""AxonDataPlane sender callable and AxonTransportPlugin registration."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import fields as dataclass_fields
import time
from typing import Any

from fluxway.common.runtime.transport import validate_non_negative_int
from fluxway.rpc.contracts import (
    DataPlaneSender,
    DataPlaneServerEndpoint,
    DataPlaneTransportPlugin,
    PayloadDeviceClass,
    PeerEndpointDescriptor,
    ReceiverIngressCompletion,
    TransportConfig,
    TransportFrameEnvelope,
    TransportMetricsObserver,
    TransportTelemetryAdapter,
    WorkerTransportContext,
    coerce_payload_device_class,
    extract_transport_options,
    validate_payload_segments_device_class,
)
from fluxway.rpc.primitives import (
    await_future_pinned,
    await_required,
    is_payload_contiguous,
    resolve_device_fence_provider,
    sanitize_wire_frames,
)
from fluxway.rpc.transports.axon.codec import (
    PackedHeterogeneousBatch,
    pack_heterogeneous_batch,
)
from fluxway.rpc.transports.axon.config import (
    AxonCompletionMode,
    AxonTransportConfig,
    coerce_axon_completion_mode,
)
from fluxway.rpc.transports.axon.endpoint import AxonServerEndpoint
from fluxway.rpc.transports.axon.peer_handle import AxonNativePeerHandle


class AxonDataPlane(DataPlaneSender):
    """Axon-first high-performance DataPlaneSender with connect-time specialization."""

    __slots__ = (
        "_handle",
        "_sender_spmd_code",
        "_payload_device_class",
        "_payload_device_class_str",
        "_is_cuda",
        "_completion_mode",
        "_supports_heterogeneous",
        "_fence_provider",
        "_poll_wake_queue",
        "_telemetry_adapter",
        "_invoke_transport_frames",
        "_invoke_control",
        "preserve_host_payloads",
    )

    @classmethod
    def from_config(
        cls,
        handle: Any,
        sender_spmd_index: int,
        *,
        object_store_threshold_bytes: int | None = None,
        transport_config: TransportConfig | None = None,
    ) -> AxonDataPlane:
        del object_store_threshold_bytes
        if transport_config is not None and not isinstance(
            transport_config, AxonTransportConfig
        ):
            raise TypeError(
                f"AxonDataPlane.from_config requires AxonTransportConfig, "
                f"got {type(transport_config).__name__}."
            )
        return cls(handle, sender_spmd_index=sender_spmd_index)

    def __init__(self, handle: Any, sender_spmd_index: int):
        self._handle = handle
        self._sender_spmd_code = validate_non_negative_int(
            sender_spmd_index, field_name="sender_spmd_index"
        )
        destination_device_class = getattr(handle, "payload_device_class", None)
        if destination_device_class is None:
            raise TypeError(
                "AxonDataPlane handle must expose payload_device_class for "
                "source/destination iov device validation."
            )
        self._payload_device_class = coerce_payload_device_class(
            destination_device_class
        )
        self._payload_device_class_str = self._payload_device_class.value
        self._is_cuda = self._payload_device_class is PayloadDeviceClass.CUDA
        self.preserve_host_payloads = not self._is_cuda
        completion_mode = getattr(handle, "completion_mode", None)
        if completion_mode is None:
            raise TypeError(
                "AxonDataPlane handle must expose completion_mode="
                "'receiver_success' for Local Deposit Boundary semantics."
            )
        self._completion_mode = coerce_axon_completion_mode(completion_mode)
        if self._completion_mode is not AxonCompletionMode.RECEIVER_SUCCESS:
            raise ValueError(
                "AxonDataPlane requires completion_mode='receiver_success'; "
                f"got {self._completion_mode.value!r}. send_enqueued hides receiver "
                "deposit/assemble failures from the current step."
            )
        self._supports_heterogeneous = bool(
            getattr(handle, "supports_heterogeneous_host_metadata", False)
        )
        self._fence_provider = resolve_device_fence_provider(
            self._payload_device_class, handle
        )
        poll_fn = getattr(handle, "poll_wake_queue", None)
        self._poll_wake_queue = poll_fn if callable(poll_fn) else None
        self._telemetry_adapter = TransportTelemetryAdapter(
            clock_mode="axon",
            receive_frames_profiled=None,
        )
        self._metrics_observer: TransportMetricsObserver | None = None
        if isinstance(handle, AxonNativePeerHandle):
            self._invoke_transport_frames: Callable[..., Any] | None = (
                handle.invoke_transport_frames
            )
            self._invoke_control: Callable[..., Any] | None = handle.invoke_control
        else:
            self._invoke_transport_frames = None
            self._invoke_control = None

    def telemetry_adapter(self) -> TransportTelemetryAdapter:
        return self._telemetry_adapter

    def set_metrics_observer(self, observer: TransportMetricsObserver | None) -> None:
        self._metrics_observer = observer

    async def receive_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> ReceiverIngressCompletion:
        wire_frames = sanitize_wire_frames(frames, owner="AxonDataPlane")
        packed: PackedHeterogeneousBatch | None = None
        if self._supports_heterogeneous:
            packed = pack_heterogeneous_batch(
                wire_frames,
                expected_device_class=self._payload_device_class,
                allow_host_metadata_with_cuda=True,
                transport_name="Axon",
            )
        else:
            all_payloads = tuple(
                payload for frame in wire_frames for payload in frame.payload_segments
            )
            validate_payload_segments_device_class(
                all_payloads,
                expected_device_class=self._payload_device_class,
            )
            if self._is_cuda:
                for payload in all_payloads:
                    if not is_payload_contiguous(payload, transport_name="Axon CUDA"):
                        raise ValueError(
                            "Axon CUDA transport requires contiguous payloads."
                        )

        invoke = self._invoke_transport_frames or getattr(
            self._handle, "invoke_transport_frames", None
        )
        if invoke is None:
            raise TypeError("AxonDataPlane handle must expose invoke_transport_frames.")
        if self._is_cuda and self._fence_provider is not None:
            observer = self._metrics_observer
            if observer is not None:
                t0_ns = time.perf_counter_ns()
                await self._fence_provider.fence_frames(frames)
                observer.record_axon_fence(
                    (time.perf_counter_ns() - t0_ns) / 1_000_000.0
                )
            else:
                await self._fence_provider.fence_frames(frames)
        if packed is not None:
            pending = invoke(
                wire_frames,
                self._payload_device_class_str,
                self._sender_spmd_code,
                packed=packed,
            )
        else:
            pending = invoke(
                wire_frames,
                self._payload_device_class_str,
                self._sender_spmd_code,
            )
        result = await await_future_pinned(
            pending,
            pinned=wire_frames,
            owner="Axon handle",
            method_name="invoke_transport_frames",
            poll_fn=self._poll_wake_queue,
        )
        return ReceiverIngressCompletion(result)

    async def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        invoke = self._invoke_control or getattr(self._handle, "invoke_control", None)
        if invoke is None:
            raise TypeError("AxonDataPlane handle must expose invoke_control.")
        return await await_required(
            invoke(op_name, step, names, values, self._sender_spmd_code),
            "Axon handle",
            "invoke_control",
        )

    def __repr__(self) -> str:
        return (
            "AxonDataPlane("
            f"handle={self._handle}, payload_device_class={self._payload_device_class.value}, "
            f"completion_mode={self._completion_mode.value})"
        )


class AxonTransportPlugin(DataPlaneTransportPlugin):
    name = "axon"
    requires_local_endpoint_for_connect = True
    _ALLOWED_KEYS = frozenset(
        f.name
        for f in dataclass_fields(AxonTransportConfig)
        if f.name != "transport_type"
    )

    def __init__(self, *, axon_module: Any | None = None) -> None:
        self._axon_module = axon_module

    def build_config(
        self,
        *,
        sender_options: Mapping[str, Any] | None = None,
        receiver_options: Mapping[str, Any] | None = None,
        legacy_object_store_threshold_bytes: int | None = None,
    ) -> AxonTransportConfig:
        del legacy_object_store_threshold_bytes
        kwargs = extract_transport_options(
            sender_options,
            receiver_options,
            allowed_keys=self._ALLOWED_KEYS,
            transport_name="axon",
        )
        return AxonTransportConfig(**kwargs)

    def create_server_endpoint(
        self,
        worker_ctx: WorkerTransportContext,
        config: TransportConfig,
    ) -> AxonServerEndpoint:
        if not isinstance(config, AxonTransportConfig):
            raise TypeError(
                f"AxonTransportPlugin requires AxonTransportConfig, got {type(config).__name__}."
            )
        return AxonServerEndpoint(
            worker_ctx,
            config,
            axon_module=self._axon_module,
        )

    async def connect_peer(
        self,
        local_endpoint: DataPlaneServerEndpoint | None,
        peer: PeerEndpointDescriptor,
        *,
        sender_spmd_index: int,
        config: TransportConfig,
    ) -> AxonDataPlane:
        if not isinstance(config, AxonTransportConfig):
            raise TypeError(
                f"AxonTransportPlugin requires AxonTransportConfig, got {type(config).__name__}."
            )
        if isinstance(local_endpoint, AxonServerEndpoint):
            peer_handle = await local_endpoint.connect_peer_handle(
                peer,
                allow_heterogeneous_host_metadata=config.allow_heterogeneous_host_metadata,
            )
            return AxonDataPlane(peer_handle, sender_spmd_index=sender_spmd_index)
        raise TypeError(
            "AxonTransportPlugin.connect_peer requires a started local AxonServerEndpoint "
            f"(worker-local materialization), got {type(local_endpoint).__name__}."
        )


__all__ = [
    "AxonDataPlane",
    "AxonTransportPlugin",
]
