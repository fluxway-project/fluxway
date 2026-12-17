"""Layer 1 lazy OCP plugin registry for MetricSinks, EventSinks, and BatchExporters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import importlib
from typing import TYPE_CHECKING, Any, Literal

from fluxway.monitoring.contracts import (
    BatchExporterPlugin,
    BatchExporterSpec,
    BatchTelemetryExporter,
    EventSink,
    EventSinkPlugin,
    ExporterConfig,
    MetricSink,
    MetricSinkPlugin,
)
from fluxway.monitoring.schema import (
    ExportScope,
    MonitorConfigError,
    require_non_empty_str,
)

if TYPE_CHECKING:
    from fluxway.monitoring.config import MonitorConfig

SinkKind = Literal["metric", "event", "batch"]


@dataclass(frozen=True, slots=True)
class _LazyPluginEntry:
    module_path: str
    plugin_attr: str
    default_scope: ExportScope = ExportScope.ALL_ACTORS


class MonitorSinkRegistry:
    """Declarative lazy OCP registry with strictly segregated plugin contracts."""

    __slots__ = (
        "_metric_plugins",
        "_metric_lazy",
        "_event_plugins",
        "_event_lazy",
        "_batch_plugins",
        "_batch_lazy",
    )

    def __init__(self) -> None:
        self._metric_plugins: dict[str, MetricSinkPlugin] = {}
        self._metric_lazy: dict[str, _LazyPluginEntry] = {}
        self._event_plugins: dict[str, EventSinkPlugin] = {}
        self._event_lazy: dict[str, _LazyPluginEntry] = {}
        self._batch_plugins: dict[str, BatchExporterPlugin[Any]] = {}
        self._batch_lazy: dict[str, _LazyPluginEntry] = {}

    def register_metric_plugin(self, plugin: MetricSinkPlugin) -> None:
        name = require_non_empty_str(plugin.name, "MetricSinkPlugin.name")
        self._metric_plugins[name] = plugin
        self._metric_lazy.pop(name, None)

    def register_lazy_metric_plugin(
        self, name: str, module_path: str, *, plugin_attr: str
    ) -> None:
        clean = require_non_empty_str(name, "metric sink name")
        self._metric_lazy[clean] = _LazyPluginEntry(
            module_path=module_path, plugin_attr=plugin_attr
        )

    def register_event_plugin(self, plugin: EventSinkPlugin) -> None:
        name = require_non_empty_str(plugin.name, "EventSinkPlugin.name")
        self._event_plugins[name] = plugin
        self._event_lazy.pop(name, None)

    def register_lazy_event_plugin(
        self, name: str, module_path: str, *, plugin_attr: str
    ) -> None:
        clean = require_non_empty_str(name, "event sink name")
        self._event_lazy[clean] = _LazyPluginEntry(
            module_path=module_path, plugin_attr=plugin_attr
        )

    def register_batch_plugin(self, plugin: BatchExporterPlugin[Any]) -> None:
        name = require_non_empty_str(plugin.name, "BatchExporterPlugin.name")
        self._batch_plugins[name] = plugin
        self._batch_lazy.pop(name, None)

    def register_lazy_batch_plugin(
        self,
        name: str,
        module_path: str,
        *,
        plugin_attr: str,
        default_scope: ExportScope = ExportScope.ALL_ACTORS,
    ) -> None:
        clean = require_non_empty_str(name, "batch exporter name")
        self._batch_lazy[clean] = _LazyPluginEntry(
            module_path=module_path,
            plugin_attr=plugin_attr,
            default_scope=default_scope,
        )

    def _load_lazy[P](
        self,
        kind: SinkKind,
        name: str,
        plugins: dict[str, P],
        lazy: dict[str, _LazyPluginEntry],
        expected_type: type[P],
    ) -> P:
        plugin = plugins.get(name)
        if plugin is not None:
            return plugin
        entry = lazy.get(name)
        if entry is None:
            available = sorted(set(plugins) | set(lazy))
            raise MonitorConfigError(
                f"Unknown {kind} sink {name!r}. Registered {kind} sinks: {available!r}."
            )
        module = importlib.import_module(entry.module_path)
        loaded = getattr(module, entry.plugin_attr)
        if not isinstance(loaded, expected_type):
            raise TypeError(
                f"Lazy plugin {entry.module_path}.{entry.plugin_attr} must be "
                f"{expected_type.__name__}, got {type(loaded).__name__}."
            )
        plugins[name] = loaded
        return loaded

    def create_metric_sink(
        self, name: str, *, actor_tag: str = "monitor"
    ) -> MetricSink:
        plugin = self._load_lazy(
            "metric", name, self._metric_plugins, self._metric_lazy, MetricSinkPlugin
        )
        return plugin.create(actor_tag=actor_tag)

    def create_event_sink(self, name: str, *, actor_tag: str = "monitor") -> EventSink:
        plugin = self._load_lazy(
            "event", name, self._event_plugins, self._event_lazy, EventSinkPlugin
        )
        return plugin.create(actor_tag=actor_tag)

    def create_batch_exporter(
        self, spec: BatchExporterSpec, *, actor_tag: str = "monitor"
    ) -> BatchTelemetryExporter:
        plugin, cfg = self._resolve_batch_exporter(spec)
        return plugin.create(cfg, actor_tag=actor_tag)

    def _resolve_batch_exporter(
        self, spec: BatchExporterSpec
    ) -> tuple[BatchExporterPlugin[Any], ExporterConfig | None]:
        if isinstance(spec, ExporterConfig):
            name = spec.exporter_name
            cfg: ExporterConfig | None = spec
        else:
            name = spec
            cfg = None
        plugin = self._load_lazy(
            "batch",
            name,
            self._batch_plugins,
            self._batch_lazy,
            BatchExporterPlugin,
        )
        expected_cfg = plugin.config_type
        if expected_cfg is not None:
            if cfg is None or not isinstance(cfg, expected_cfg):
                raise MonitorConfigError(
                    f"Batch exporter {name!r} requires {expected_cfg.__name__}, "
                    f"got {type(cfg).__name__ if cfg is not None else 'None'}."
                )
        return plugin, cfg

    def _scope_for_spec(self, spec: BatchExporterSpec) -> ExportScope:
        if isinstance(spec, ExporterConfig):
            return spec.scope
        plugin = self._batch_plugins.get(spec)
        if plugin is not None:
            return plugin.default_scope
        entry = self._batch_lazy.get(spec)
        if entry is not None:
            return entry.default_scope
        available = sorted(set(self._batch_plugins) | set(self._batch_lazy))
        raise MonitorConfigError(
            f"Unknown batch sink {spec!r}. Registered batch sinks: {available!r}."
        )

    def create_batch_exporters_for_scope(
        self,
        specs: Sequence[BatchExporterSpec],
        *,
        is_worker: bool,
        actor_tag: str,
    ) -> list[BatchTelemetryExporter]:
        exporters: list[BatchTelemetryExporter] = []
        for spec in specs:
            scope = self._scope_for_spec(spec)
            if is_worker and scope is ExportScope.AGGREGATED:
                continue
            exporters.append(self.create_batch_exporter(spec, actor_tag=actor_tag))
        return exporters

    def select(self, config: MonitorConfig) -> MonitorSinkRegistry:
        selected = MonitorSinkRegistry()
        for name in config.metric_sinks:
            selected.register_metric_plugin(
                self._load_lazy(
                    "metric",
                    name,
                    self._metric_plugins,
                    self._metric_lazy,
                    MetricSinkPlugin,
                )
            )
        for name in config.event_sinks:
            selected.register_event_plugin(
                self._load_lazy(
                    "event",
                    name,
                    self._event_plugins,
                    self._event_lazy,
                    EventSinkPlugin,
                )
            )
        for spec in config.batch_exporters:
            plugin, _ = self._resolve_batch_exporter(spec)
            selected.register_batch_plugin(plugin)
        return selected

    def registered_names(self, kind: SinkKind) -> tuple[str, ...]:
        if kind == "metric":
            return tuple(sorted(set(self._metric_plugins) | set(self._metric_lazy)))
        if kind == "event":
            return tuple(sorted(set(self._event_plugins) | set(self._event_lazy)))
        return tuple(sorted(set(self._batch_plugins) | set(self._batch_lazy)))


def _build_default_registry() -> MonitorSinkRegistry:
    registry = MonitorSinkRegistry()
    registry.register_lazy_metric_plugin(
        "ray",
        "fluxway.monitoring.sinks.ray_metrics",
        plugin_attr="RAY_METRICS_SINK_PLUGIN",
    )
    registry.register_lazy_metric_plugin(
        "memory",
        "fluxway.monitoring.sinks.memory",
        plugin_attr="MEMORY_METRIC_SINK_PLUGIN",
    )
    registry.register_lazy_metric_plugin(
        "logging",
        "fluxway.monitoring.sinks.logging_sink",
        plugin_attr="LOGGING_METRIC_SINK_PLUGIN",
    )
    registry.register_lazy_event_plugin(
        "ray_events",
        "fluxway.monitoring.sinks.ray_events",
        plugin_attr="RAY_EVENTS_SINK_PLUGIN",
    )
    registry.register_lazy_event_plugin(
        "memory",
        "fluxway.monitoring.sinks.memory",
        plugin_attr="MEMORY_EVENT_SINK_PLUGIN",
    )
    registry.register_lazy_event_plugin(
        "logging",
        "fluxway.monitoring.sinks.logging_sink",
        plugin_attr="LOGGING_EVENT_SINK_PLUGIN",
    )
    registry.register_lazy_batch_plugin(
        "jsonl_spool",
        "fluxway.monitoring.exporters.jsonl_spool",
        plugin_attr="JSONL_SPOOL_EXPORTER_PLUGIN",
        default_scope=ExportScope.ALL_ACTORS,
    )
    registry.register_lazy_batch_plugin(
        "otlp",
        "fluxway.monitoring.exporters.otlp",
        plugin_attr="OTLP_EXPORTER_PLUGIN",
        default_scope=ExportScope.AGGREGATED,
    )
    registry.register_lazy_batch_plugin(
        "kafka",
        "fluxway.monitoring.exporters.kafka",
        plugin_attr="KAFKA_EXPORTER_PLUGIN",
        default_scope=ExportScope.AGGREGATED,
    )
    registry.register_lazy_batch_plugin(
        "memory",
        "fluxway.monitoring.sinks.memory",
        plugin_attr="MEMORY_BATCH_EXPORTER_PLUGIN",
        default_scope=ExportScope.ALL_ACTORS,
    )
    return registry


DEFAULT_MONITOR_SINK_REGISTRY = _build_default_registry()


def get_sink_registry() -> MonitorSinkRegistry:
    return DEFAULT_MONITOR_SINK_REGISTRY


__all__ = [
    "DEFAULT_MONITOR_SINK_REGISTRY",
    "MonitorSinkRegistry",
    "SinkKind",
    "get_sink_registry",
]
