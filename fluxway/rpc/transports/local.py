"""Same-process zero-copy local worker data-plane transport."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, fields as dataclass_fields
from typing import Any

from fluxway.common.runtime.transport import validate_non_negative_int
from fluxway.rpc.contracts import (
    DataPlaneSender,
    DataPlaneServerEndpoint,
    DataPlaneTransportPlugin,
    PeerEndpointDescriptor,
    ReceiverIngressCompletion,
    TransportConfig,
    TransportFrameEnvelope,
    WorkerTransportContext,
    extract_transport_options,
)
from fluxway.rpc.primitives import await_required, sanitize_wire_frames


@dataclass(frozen=True, slots=True)
class LocalTransportConfig(TransportConfig):
    transport_type: str = "local"


class LocalWorkerServerEndpoint(DataPlaneServerEndpoint):
    __slots__ = ("_worker_ctx",)

    def __init__(self, worker_ctx: WorkerTransportContext) -> None:
        self._worker_ctx = worker_ctx

    async def start(
        self,
        *,
        on_raw_frames: Callable[
            [tuple[TransportFrameEnvelope, ...]], Awaitable[tuple[int, ...]]
        ],
        on_control: Callable[[str, int, list[str], list[Any]], Awaitable[Any]],
    ) -> None:
        del on_raw_frames, on_control

    def export_descriptor(self, *, control_handle: Any) -> PeerEndpointDescriptor:
        return PeerEndpointDescriptor(
            transport_type="local",
            spmd_id=self._worker_ctx.spmd_id,
            rank=self._worker_ctx.rank,
            control_handle=control_handle,
            payload_device_class=self._worker_ctx.payload_device_class,
        )

    async def stop(self) -> None:
        return None


class LocalWorkerDataPlane(DataPlaneSender):
    preserve_host_payloads = True

    __slots__ = (
        "_handle",
        "_sender_spmd_code",
        "_receive_frames_fn",
        "_receive_control_fn",
    )

    @classmethod
    def from_config(
        cls,
        handle: Any,
        sender_spmd_index: int,
        *,
        object_store_threshold_bytes: int | None = None,
        transport_config: TransportConfig | None = None,
    ) -> LocalWorkerDataPlane:
        del object_store_threshold_bytes
        if transport_config is not None and not isinstance(
            transport_config, LocalTransportConfig
        ):
            raise TypeError(
                f"LocalWorkerDataPlane.from_config requires LocalTransportConfig, "
                f"got {type(transport_config).__name__}."
            )
        return cls(handle, sender_spmd_index=sender_spmd_index)

    def __init__(self, handle: Any, sender_spmd_index: int):
        self._handle = handle
        self._sender_spmd_code = validate_non_negative_int(
            sender_spmd_index, field_name="sender_spmd_index"
        )
        if getattr(handle, "receive_transport_frames", None) is None:
            raise TypeError(
                "LocalWorkerDataPlane handle must expose receive_transport_frames."
            )
        if getattr(handle, "receive_control", None) is None:
            raise TypeError("LocalWorkerDataPlane handle must expose receive_control.")
        # Bind fast raw ingress path once when available to bypass external segment scan.
        raw_fn = getattr(handle, "_receive_raw_transport_frames", None)
        self._receive_frames_fn = (
            raw_fn if callable(raw_fn) else handle.receive_transport_frames
        )
        self._receive_control_fn = handle.receive_control

    async def receive_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> ReceiverIngressCompletion:
        wire_frames = sanitize_wire_frames(frames, owner="LocalWorkerDataPlane")
        result = await await_required(
            self._receive_frames_fn(wire_frames),
            "LocalWorkerDataPlane",
            "receive_transport_frames",
        )
        return ReceiverIngressCompletion(result)

    async def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        return await await_required(
            self._receive_control_fn(op_name, step, names, values),
            "LocalWorkerDataPlane",
            "receive_control",
        )

    def __repr__(self) -> str:
        return f"LocalWorkerDataPlane(handle={self._handle})"


class LocalTransportPlugin(DataPlaneTransportPlugin):
    name = "local"
    _ALLOWED_KEYS = frozenset(
        f.name
        for f in dataclass_fields(LocalTransportConfig)
        if f.name != "transport_type"
    )

    def build_config(
        self,
        *,
        sender_options: Mapping[str, Any] | None = None,
        receiver_options: Mapping[str, Any] | None = None,
        legacy_object_store_threshold_bytes: int | None = None,
    ) -> LocalTransportConfig:
        del legacy_object_store_threshold_bytes
        extract_transport_options(
            sender_options,
            receiver_options,
            allowed_keys=self._ALLOWED_KEYS,
            transport_name="local",
        )
        return LocalTransportConfig()

    def create_server_endpoint(
        self,
        worker_ctx: WorkerTransportContext,
        config: TransportConfig,
    ) -> LocalWorkerServerEndpoint:
        del config
        return LocalWorkerServerEndpoint(worker_ctx)

    async def connect_peer(
        self,
        local_endpoint: DataPlaneServerEndpoint | None,
        peer: PeerEndpointDescriptor,
        *,
        sender_spmd_index: int,
        config: TransportConfig,
    ) -> LocalWorkerDataPlane:
        del local_endpoint, config
        return LocalWorkerDataPlane(
            peer.control_handle,
            sender_spmd_index=sender_spmd_index,
        )


__all__ = [
    "LocalTransportConfig",
    "LocalTransportPlugin",
    "LocalWorkerDataPlane",
    "LocalWorkerServerEndpoint",
]
