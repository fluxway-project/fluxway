"""Fluxway layered OCP data-plane RPC package (single public facade)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from fluxway.rpc.contracts import (
    DataPlaneSender,
    DataPlaneServerEndpoint,
    DataPlaneTransportPlugin,
    DeferredPayloadHandle,
    HybridLogicalClockBridge,
    PayloadDeviceClass,
    PeerEndpointDescriptor,
    ReceiverIngressCompletion,
    ReservedTargetSlice,
    TargetBufferReservationProvider,
    TransportConfig,
    TransportFrameEnvelope,
    TransportTelemetryAdapter,
    WorkerTransportContext,
)
from fluxway.rpc.registry import DataPlaneRegistry
from fluxway.rpc.transports import register_builtin_transports

if TYPE_CHECKING:
    from fluxway.rpc.transports.axon import (
        AxonCompletionMode,
        AxonDataPlane,
        AxonNativePeerHandle,
        AxonServerEndpoint,
        AxonTransportConfig,
        AxonTransportPlugin,
        AxonBulkRetentionStrategy,
    )
    from fluxway.rpc.transports.local import (
        LocalTransportConfig,
        LocalTransportPlugin,
        LocalWorkerDataPlane,
        LocalWorkerServerEndpoint,
    )
    from fluxway.rpc.transports.ray import (
        DEFAULT_EXTERNAL_SEGMENT_RESOLVER,
        ExclusiveThreadExecutor,
        ExternalSegmentDecoderEntry,
        FetchExecutorSelector,
        PreparedTargetBuffers,
        RayPlasmaDataPlane,
        RayObjectRefSegment,
        RayPlasmaCodec,
        RayPlasmaConfig,
        RayPlasmaTransportPlugin,
        RayRpcDataPlane,
        RayRpcServerEndpoint,
        SegmentOffloadCodec,
        UnifiedExternalSegmentResolver,
        put_array_to_object_store,
        resolve_ray_object_ref_segments,
    )
    from fluxway.rpc.transports.ray.rdt.config import RayRdtConfig

register_builtin_transports()

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AxonCompletionMode": ("fluxway.rpc.transports.axon.config", "AxonCompletionMode"),
    "AxonDataPlane": ("fluxway.rpc.transports.axon.dataplane", "AxonDataPlane"),
    "AxonNativePeerHandle": (
        "fluxway.rpc.transports.axon.peer_handle",
        "AxonNativePeerHandle",
    ),
    "AxonServerEndpoint": (
        "fluxway.rpc.transports.axon.endpoint",
        "AxonServerEndpoint",
    ),
    "AxonTransportConfig": (
        "fluxway.rpc.transports.axon.config",
        "AxonTransportConfig",
    ),
    "AxonTransportPlugin": (
        "fluxway.rpc.transports.axon.dataplane",
        "AxonTransportPlugin",
    ),
    "AxonBulkRetentionStrategy": (
        "fluxway.rpc.transports.axon.config",
        "AxonBulkRetentionStrategy",
    ),
    "LocalTransportConfig": ("fluxway.rpc.transports.local", "LocalTransportConfig"),
    "LocalTransportPlugin": ("fluxway.rpc.transports.local", "LocalTransportPlugin"),
    "LocalWorkerDataPlane": ("fluxway.rpc.transports.local", "LocalWorkerDataPlane"),
    "LocalWorkerServerEndpoint": (
        "fluxway.rpc.transports.local",
        "LocalWorkerServerEndpoint",
    ),
    "DEFAULT_EXTERNAL_SEGMENT_RESOLVER": (
        "fluxway.rpc.transports.ray.resolver",
        "DEFAULT_EXTERNAL_SEGMENT_RESOLVER",
    ),
    "ExclusiveThreadExecutor": (
        "fluxway.rpc.transports.ray.resolver",
        "ExclusiveThreadExecutor",
    ),
    "ExternalSegmentDecoderEntry": (
        "fluxway.rpc.transports.ray.resolver",
        "ExternalSegmentDecoderEntry",
    ),
    "FetchExecutorSelector": (
        "fluxway.rpc.transports.ray.resolver",
        "FetchExecutorSelector",
    ),
    "PreparedTargetBuffers": (
        "fluxway.rpc.transports.ray.resolver",
        "PreparedTargetBuffers",
    ),
    "UnifiedExternalSegmentResolver": (
        "fluxway.rpc.transports.ray.resolver",
        "UnifiedExternalSegmentResolver",
    ),
    "RayRpcDataPlane": ("fluxway.rpc.transports.ray.base", "RayRpcDataPlane"),
    "RayRpcServerEndpoint": ("fluxway.rpc.transports.ray.base", "RayRpcServerEndpoint"),
    "SegmentOffloadCodec": ("fluxway.rpc.transports.ray.base", "SegmentOffloadCodec"),
    "RayPlasmaDataPlane": ("fluxway.rpc.transports.ray.plasma", "RayPlasmaDataPlane"),
    "RayObjectRefSegment": (
        "fluxway.rpc.transports.ray.plasma",
        "RayObjectRefSegment",
    ),
    "RayPlasmaCodec": ("fluxway.rpc.transports.ray.plasma", "RayPlasmaCodec"),
    "RayPlasmaConfig": ("fluxway.rpc.transports.ray.plasma", "RayPlasmaConfig"),
    "RayPlasmaTransportPlugin": (
        "fluxway.rpc.transports.ray.plasma",
        "RayPlasmaTransportPlugin",
    ),
    "put_array_to_object_store": (
        "fluxway.rpc.transports.ray.plasma",
        "put_array_to_object_store",
    ),
    "resolve_ray_object_ref_segments": (
        "fluxway.rpc.transports.ray.plasma",
        "resolve_ray_object_ref_segments",
    ),
    "RayRdtConfig": ("fluxway.rpc.transports.ray.rdt.config", "RayRdtConfig"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr = spec
    value = getattr(importlib.import_module(module_path), attr)
    globals()[name] = value
    return value


__all__ = [
    "AxonCompletionMode",
    "AxonDataPlane",
    "AxonNativePeerHandle",
    "AxonServerEndpoint",
    "AxonTransportConfig",
    "AxonTransportPlugin",
    "DEFAULT_EXTERNAL_SEGMENT_RESOLVER",
    "DataPlaneSender",
    "DataPlaneRegistry",
    "DataPlaneServerEndpoint",
    "DataPlaneTransportPlugin",
    "DeferredPayloadHandle",
    "ExclusiveThreadExecutor",
    "ExternalSegmentDecoderEntry",
    "FetchExecutorSelector",
    "HybridLogicalClockBridge",
    "LocalTransportConfig",
    "LocalTransportPlugin",
    "LocalWorkerDataPlane",
    "LocalWorkerServerEndpoint",
    "PayloadDeviceClass",
    "PeerEndpointDescriptor",
    "PreparedTargetBuffers",
    "RayPlasmaDataPlane",
    "RayObjectRefSegment",
    "RayPlasmaCodec",
    "RayPlasmaConfig",
    "RayPlasmaTransportPlugin",
    "RayRdtConfig",
    "RayRpcDataPlane",
    "RayRpcServerEndpoint",
    "ReceiverIngressCompletion",
    "ReservedTargetSlice",
    "AxonBulkRetentionStrategy",
    "SegmentOffloadCodec",
    "TargetBufferReservationProvider",
    "TransportConfig",
    "TransportFrameEnvelope",
    "TransportTelemetryAdapter",
    "UnifiedExternalSegmentResolver",
    "WorkerTransportContext",
    "put_array_to_object_store",
    "resolve_ray_object_ref_segments",
]
