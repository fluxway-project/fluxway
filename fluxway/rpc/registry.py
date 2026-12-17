"""Pure OCP DataPlaneRegistry with declarative zero-side-effect lazy plugin loading."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import importlib
import threading
from typing import Any, ClassVar

from fluxway.rpc.contracts import (
    DataPlaneCallable,
    DataPlaneServerEndpoint,
    DataPlaneTransportPlugin,
    PeerEndpointDescriptor,
    TransportConfig,
    WorkerTransportContext,
)

_DATA_PLANE_REGISTRY_LOCK = threading.RLock()


@dataclass(frozen=True, slots=True)
class _LazyTransportEntry:
    module_path: str
    plugin_attr: str | None = None
    callable_attr: str | None = None


class DataPlaneRegistry:
    """Unified OCP registry supporting TransportPlugins, declarative lazy plugins, and create()."""

    _registry: ClassVar[dict[str, type[DataPlaneCallable]]] = {}
    _plugins: ClassVar[dict[str, DataPlaneTransportPlugin]] = {}
    _lazy_loaders: ClassVar[dict[str, _LazyTransportEntry]] = {}

    @classmethod
    def register(cls, name: str, impl_cls: type[DataPlaneCallable]) -> None:
        with _DATA_PLANE_REGISTRY_LOCK:
            cls._registry[name] = impl_cls

    @classmethod
    def register_plugin(cls, plugin: DataPlaneTransportPlugin) -> None:
        with _DATA_PLANE_REGISTRY_LOCK:
            cls._plugins[plugin.name] = plugin

    @classmethod
    def register_lazy_plugin(
        cls,
        name: str,
        module_path: str,
        *,
        plugin_attr: str | None = None,
        callable_attr: str | None = None,
    ) -> None:
        """Register a transport module imported on first request (zero load tax when unused).

        When *plugin_attr* / *callable_attr* are provided, the target module remains
        completely pure (zero import-time global registration side effects).
        """
        with _DATA_PLANE_REGISTRY_LOCK:
            cls._lazy_loaders[name] = _LazyTransportEntry(
                module_path=module_path,
                plugin_attr=plugin_attr,
                callable_attr=callable_attr,
            )

    @classmethod
    def _ensure_loaded(cls, transport_type: str, *, for_plugin: bool = True) -> None:
        if for_plugin and transport_type in cls._plugins:
            return
        if not for_plugin and transport_type in cls._registry:
            return
        with _DATA_PLANE_REGISTRY_LOCK:
            if for_plugin and transport_type in cls._plugins:
                return
            if not for_plugin and transport_type in cls._registry:
                return
            entry = cls._lazy_loaders.get(transport_type)
        if entry is None:
            return
        mod = importlib.import_module(entry.module_path)
        with _DATA_PLANE_REGISTRY_LOCK:
            if entry.plugin_attr is not None and transport_type not in cls._plugins:
                plugin_obj = getattr(mod, entry.plugin_attr)
                plugin = (
                    plugin_obj
                    if isinstance(plugin_obj, DataPlaneTransportPlugin)
                    else plugin_obj()
                )
                cls._plugins[plugin.name] = plugin
            if entry.callable_attr is not None and transport_type not in cls._registry:
                cls._registry[transport_type] = getattr(mod, entry.callable_attr)

    @classmethod
    def get_plugin(cls, transport_type: str) -> DataPlaneTransportPlugin:
        cls._ensure_loaded(transport_type, for_plugin=True)
        plugin = cls._plugins.get(transport_type)
        if plugin is None:
            raise ValueError(f"Unknown transport_type plugin: {transport_type!r}")
        return plugin

    @classmethod
    def has_plugin(cls, transport_type: str) -> bool:
        return transport_type in cls._plugins or transport_type in cls._lazy_loaders

    @classmethod
    def build_link_config(
        cls,
        transport_type: str,
        *,
        sender_options: Mapping[str, Any] | None = None,
        receiver_options: Mapping[str, Any] | None = None,
        legacy_object_store_threshold_bytes: int | None = None,
    ) -> TransportConfig:
        plugin = cls.get_plugin(transport_type)
        return plugin.build_config(
            sender_options=sender_options,
            receiver_options=receiver_options,
            legacy_object_store_threshold_bytes=legacy_object_store_threshold_bytes,
        )

    @classmethod
    def create_server_endpoint(
        cls,
        transport_type: str,
        worker_ctx: WorkerTransportContext,
        config: TransportConfig | None = None,
    ) -> DataPlaneServerEndpoint:
        plugin = cls.get_plugin(transport_type)
        effective_config = config if config is not None else plugin.build_config()
        return plugin.create_server_endpoint(worker_ctx, effective_config)

    @classmethod
    async def connect_peer(
        cls,
        local_endpoint: DataPlaneServerEndpoint | None,
        peer: PeerEndpointDescriptor,
        *,
        sender_spmd_code: int,
        config: TransportConfig | None = None,
    ) -> DataPlaneCallable:
        plugin = cls.get_plugin(peer.transport_type)
        effective_config = config if config is not None else plugin.build_config()
        return await plugin.connect_peer(
            local_endpoint,
            peer,
            sender_spmd_code=sender_spmd_code,
            config=effective_config,
        )

    @classmethod
    def create(
        cls,
        transport_type: str,
        handle: Any,
        sender_spmd_code: int,
        *,
        object_store_threshold_bytes: int | None = None,
        transport_config: TransportConfig | None = None,
    ) -> DataPlaneCallable:
        cls._ensure_loaded(transport_type, for_plugin=False)
        impl_cls = cls._registry.get(transport_type)
        if impl_cls is None:
            raise ValueError(f"Unknown transport_type: {transport_type}")
        return impl_cls.from_config(
            handle,
            sender_spmd_code=sender_spmd_code,
            object_store_threshold_bytes=object_store_threshold_bytes,
            transport_config=transport_config,
        )


__all__ = [
    "DataPlaneRegistry",
]
