"""Built-in data-plane transport plugins registered declaratively with zero import side effects."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from fluxway.rpc.registry import DataPlaneRegistry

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
        _await_ray_object_ref,
        put_array_to_object_store,
        resolve_ray_object_ref_segments,
    )

_BUILTIN_TRANSPORTS: tuple[tuple[str, str, str, str], ...] = (
    (
        "local",
        "fluxway.rpc.transports.local",
        "LocalTransportPlugin",
        "LocalWorkerDataPlane",
    ),
    (
        "axon",
        "fluxway.rpc.transports.axon.dataplane",
        "AxonTransportPlugin",
        "AxonDataPlane",
    ),
    (
        "ray",
        "fluxway.rpc.transports.ray.plasma",
        "RayPlasmaTransportPlugin",
        "RayPlasmaDataPlane",
    ),
    (
        "ray_rdt",
        "fluxway.rpc.transports.ray.rdt.dataplane",
        "RayRdtTransportPlugin",
        "RayRdtDataPlane",
    ),
)


def register_builtin_transports() -> None:
    """Declaratively register all built-in transports without importing backend modules."""
    for name, module_path, plugin_attr, callable_attr in _BUILTIN_TRANSPORTS:
        DataPlaneRegistry.register_lazy_plugin(
            name,
            module_path,
            plugin_attr=plugin_attr,
            callable_attr=callable_attr,
        )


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
    "_await_ray_object_ref": (
        "fluxway.rpc.transports.ray.base",
        "_await_ray_object_ref",
    ),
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
    "ExclusiveThreadExecutor",
    "ExternalSegmentDecoderEntry",
    "FetchExecutorSelector",
    "LocalTransportConfig",
    "LocalTransportPlugin",
    "LocalWorkerDataPlane",
    "LocalWorkerServerEndpoint",
    "PreparedTargetBuffers",
    "RayPlasmaDataPlane",
    "RayObjectRefSegment",
    "RayPlasmaCodec",
    "RayPlasmaConfig",
    "RayPlasmaTransportPlugin",
    "RayRpcDataPlane",
    "RayRpcServerEndpoint",
    "AxonBulkRetentionStrategy",
    "SegmentOffloadCodec",
    "UnifiedExternalSegmentResolver",
    "_await_ray_object_ref",
    "put_array_to_object_store",
    "register_builtin_transports",
    "resolve_ray_object_ref_segments",
]
