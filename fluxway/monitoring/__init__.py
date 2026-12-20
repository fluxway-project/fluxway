"""Lazy public facade for fluxway.monitoring (zero eager backend imports)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.monitoring.anomalies import (
        AnomalyEngine,
        BackpressureSaturationRule,
        DirectPlacementFallbackSpikeRule,
        HeartbeatDegradedRule,
        MemoryPressureRule,
        RankSkewRule,
        StragglerRankRule,
        WorkerStallRule,
    )
    from fluxway.monitoring.catalog import (
        FORBIDDEN_TAG_KEYS,
        METRIC_SPECS,
        Metrics,
        get_metric_spec,
    )
    from fluxway.monitoring.collectors import (
        RayStateInspector,
        collect_process_resources,
    )
    from fluxway.monitoring.config import (
        AnomalyThresholds,
        BatchExporterSpec,
        MonitorConfig,
    )
    from fluxway.monitoring.contracts import (
        AnomalyEvalContext,
        AnomalyHook,
        AnomalyRule,
        BatchExporterPlugin,
        BatchTelemetryExporter,
        EventSink,
        EventSinkPlugin,
        ExporterConfig,
        FunctionEventSinkPlugin,
        FunctionMetricSinkPlugin,
        MetricKind,
        MetricSample,
        MetricSink,
        MetricSinkPlugin,
        MetricSpec,
    )
    from fluxway.monitoring.exporters import (
        JsonlSpoolBatchExporter,
        JsonlSpoolConfig,
        KafkaBatchExporter,
        KafkaExporterConfig,
        OtlpBatchExporter,
        OtlpExporterConfig,
    )
    from fluxway.monitoring.pipeline import (
        AccumulatorDelta,
        AsyncBatchDispatcher,
        MonitorTelemetryBus,
        WorkerHotPathAccumulator,
    )
    from fluxway.monitoring.registry import (
        DEFAULT_MONITOR_SINK_REGISTRY,
        MonitorSinkRegistry,
        get_sink_registry,
    )
    from fluxway.monitoring.runtimes import (
        ControllerMonitorRuntime,
        CoordinatorMonitorRuntime,
        EagerMonitorSession,
        WorkerMonitorRuntime,
        current_eager_session,
        eager_session,
    )
    from fluxway.monitoring.schema import (
        AnomalyRecord,
        AnomalySeverity,
        AssemblyMetricsDigest,
        ClusterHealthSnapshot,
        DeviceMemoryStats,
        ExportScope,
        LifecycleEventKind,
        LifecycleEventRecord,
        MetricGranularity,
        MonitorConfigError,
        MonitorExportError,
        MonitorLevel,
        MonitorOverflowError,
        OverflowPolicy,
        PhaseTimingsDigest,
        ProcessResourceStats,
        RayClusterStateSnapshot,
        SpmdTelemetryDetail,
        SpmdTelemetrySummary,
        TelemetryRecord,
        TransportMetricsDigest,
        WorkerTelemetryDigest,
    )
    from fluxway.monitoring.user_api import (
        UserMetricsHandle,
        bind_user_metrics,
        enabled,
        inc,
        observe,
        record,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Layer 0: schema
    "AnomalyRecord": ("fluxway.monitoring.schema", "AnomalyRecord"),
    "AnomalySeverity": ("fluxway.monitoring.schema", "AnomalySeverity"),
    "AnomalyThresholds": ("fluxway.monitoring.schema", "AnomalyThresholds"),
    "AssemblyMetricsDigest": ("fluxway.monitoring.schema", "AssemblyMetricsDigest"),
    "ClusterHealthSnapshot": ("fluxway.monitoring.schema", "ClusterHealthSnapshot"),
    "DeviceMemoryStats": ("fluxway.monitoring.schema", "DeviceMemoryStats"),
    "ExportScope": ("fluxway.monitoring.schema", "ExportScope"),
    "LifecycleEventKind": ("fluxway.monitoring.schema", "LifecycleEventKind"),
    "LifecycleEventRecord": ("fluxway.monitoring.schema", "LifecycleEventRecord"),
    "MetricGranularity": ("fluxway.monitoring.schema", "MetricGranularity"),
    "MonitorConfigError": ("fluxway.monitoring.schema", "MonitorConfigError"),
    "MonitorExportError": ("fluxway.monitoring.schema", "MonitorExportError"),
    "MonitorLevel": ("fluxway.monitoring.schema", "MonitorLevel"),
    "MonitorOverflowError": ("fluxway.monitoring.schema", "MonitorOverflowError"),
    "OverflowPolicy": ("fluxway.monitoring.schema", "OverflowPolicy"),
    "PhaseTimingsDigest": ("fluxway.monitoring.schema", "PhaseTimingsDigest"),
    "ProcessResourceStats": ("fluxway.monitoring.schema", "ProcessResourceStats"),
    "RayClusterStateSnapshot": (
        "fluxway.monitoring.schema",
        "RayClusterStateSnapshot",
    ),
    "SpmdTelemetryDetail": ("fluxway.monitoring.schema", "SpmdTelemetryDetail"),
    "SpmdTelemetrySummary": ("fluxway.monitoring.schema", "SpmdTelemetrySummary"),
    "TelemetryRecord": ("fluxway.monitoring.schema", "TelemetryRecord"),
    "TransportMetricsDigest": ("fluxway.monitoring.schema", "TransportMetricsDigest"),
    "WorkerTelemetryDigest": ("fluxway.monitoring.schema", "WorkerTelemetryDigest"),
    # Layer 0: contracts
    "AnomalyEvalContext": ("fluxway.monitoring.contracts", "AnomalyEvalContext"),
    "AnomalyHook": ("fluxway.monitoring.contracts", "AnomalyHook"),
    "AnomalyRule": ("fluxway.monitoring.contracts", "AnomalyRule"),
    "BatchExporterPlugin": ("fluxway.monitoring.contracts", "BatchExporterPlugin"),
    "BatchTelemetryExporter": (
        "fluxway.monitoring.contracts",
        "BatchTelemetryExporter",
    ),
    "EventSink": ("fluxway.monitoring.contracts", "EventSink"),
    "EventSinkPlugin": ("fluxway.monitoring.contracts", "EventSinkPlugin"),
    "ExporterConfig": ("fluxway.monitoring.contracts", "ExporterConfig"),
    "FunctionEventSinkPlugin": (
        "fluxway.monitoring.contracts",
        "FunctionEventSinkPlugin",
    ),
    "FunctionMetricSinkPlugin": (
        "fluxway.monitoring.contracts",
        "FunctionMetricSinkPlugin",
    ),
    "MetricKind": ("fluxway.monitoring.contracts", "MetricKind"),
    "MetricSample": ("fluxway.monitoring.contracts", "MetricSample"),
    "MetricSink": ("fluxway.monitoring.contracts", "MetricSink"),
    "MetricSinkPlugin": ("fluxway.monitoring.contracts", "MetricSinkPlugin"),
    "MetricSpec": ("fluxway.monitoring.contracts", "MetricSpec"),
    # Layer 0: catalog & config
    "FORBIDDEN_TAG_KEYS": ("fluxway.monitoring.catalog", "FORBIDDEN_TAG_KEYS"),
    "METRIC_SPECS": ("fluxway.monitoring.catalog", "METRIC_SPECS"),
    "Metrics": ("fluxway.monitoring.catalog", "Metrics"),
    "get_metric_spec": ("fluxway.monitoring.catalog", "get_metric_spec"),
    "BatchExporterSpec": ("fluxway.monitoring.config", "BatchExporterSpec"),
    "MonitorConfig": ("fluxway.monitoring.config", "MonitorConfig"),
    # Layer 1: registry
    "DEFAULT_MONITOR_SINK_REGISTRY": (
        "fluxway.monitoring.registry",
        "DEFAULT_MONITOR_SINK_REGISTRY",
    ),
    "MonitorSinkRegistry": ("fluxway.monitoring.registry", "MonitorSinkRegistry"),
    "get_sink_registry": ("fluxway.monitoring.registry", "get_sink_registry"),
    # Layer 2: pipeline, anomalies, collectors
    "AccumulatorDelta": ("fluxway.monitoring.pipeline", "AccumulatorDelta"),
    "AsyncBatchDispatcher": ("fluxway.monitoring.pipeline", "AsyncBatchDispatcher"),
    "MonitorTelemetryBus": ("fluxway.monitoring.pipeline", "MonitorTelemetryBus"),
    "WorkerHotPathAccumulator": (
        "fluxway.monitoring.pipeline",
        "WorkerHotPathAccumulator",
    ),
    "AnomalyEngine": ("fluxway.monitoring.anomalies", "AnomalyEngine"),
    "BackpressureSaturationRule": (
        "fluxway.monitoring.anomalies",
        "BackpressureSaturationRule",
    ),
    "DirectPlacementFallbackSpikeRule": (
        "fluxway.monitoring.anomalies",
        "DirectPlacementFallbackSpikeRule",
    ),
    "HeartbeatDegradedRule": ("fluxway.monitoring.anomalies", "HeartbeatDegradedRule"),
    "MemoryPressureRule": ("fluxway.monitoring.anomalies", "MemoryPressureRule"),
    "RankSkewRule": ("fluxway.monitoring.anomalies", "RankSkewRule"),
    "StragglerRankRule": ("fluxway.monitoring.anomalies", "StragglerRankRule"),
    "WorkerStallRule": ("fluxway.monitoring.anomalies", "WorkerStallRule"),
    "RayStateInspector": ("fluxway.monitoring.collectors", "RayStateInspector"),
    "collect_process_resources": (
        "fluxway.monitoring.collectors",
        "collect_process_resources",
    ),
    # Layer 3: exporters
    "JsonlSpoolBatchExporter": (
        "fluxway.monitoring.exporters.jsonl_spool",
        "JsonlSpoolBatchExporter",
    ),
    "JsonlSpoolConfig": (
        "fluxway.monitoring.exporters.jsonl_spool",
        "JsonlSpoolConfig",
    ),
    "KafkaBatchExporter": (
        "fluxway.monitoring.exporters.kafka",
        "KafkaBatchExporter",
    ),
    "KafkaExporterConfig": (
        "fluxway.monitoring.exporters.kafka",
        "KafkaExporterConfig",
    ),
    "OtlpBatchExporter": (
        "fluxway.monitoring.exporters.otlp",
        "OtlpBatchExporter",
    ),
    "OtlpExporterConfig": (
        "fluxway.monitoring.exporters.otlp",
        "OtlpExporterConfig",
    ),
    # Layer 4: runtimes & user_api
    "ControllerMonitorRuntime": (
        "fluxway.monitoring.runtimes.controller",
        "ControllerMonitorRuntime",
    ),
    "CoordinatorMonitorRuntime": (
        "fluxway.monitoring.runtimes.coordinator",
        "CoordinatorMonitorRuntime",
    ),
    "EagerMonitorSession": (
        "fluxway.monitoring.runtimes.eager",
        "EagerMonitorSession",
    ),
    "WorkerMonitorRuntime": (
        "fluxway.monitoring.runtimes.worker",
        "WorkerMonitorRuntime",
    ),
    "current_eager_session": (
        "fluxway.monitoring.runtimes.eager",
        "current_eager_session",
    ),
    "eager_session": ("fluxway.monitoring.runtimes.eager", "eager_session"),
    "UserMetricsHandle": ("fluxway.monitoring.user_api", "UserMetricsHandle"),
    "bind_user_metrics": ("fluxway.monitoring.user_api", "bind_user_metrics"),
    "enabled": ("fluxway.monitoring.user_api", "enabled"),
    "inc": ("fluxway.monitoring.user_api", "inc"),
    "observe": ("fluxway.monitoring.user_api", "observe"),
    "record": ("fluxway.monitoring.user_api", "record"),
}

__all__ = [
    "AccumulatorDelta",
    "AnomalyEngine",
    "AnomalyEvalContext",
    "AnomalyHook",
    "AnomalyRecord",
    "AnomalyRule",
    "AnomalySeverity",
    "AnomalyThresholds",
    "AssemblyMetricsDigest",
    "AsyncBatchDispatcher",
    "BackpressureSaturationRule",
    "BatchExporterPlugin",
    "BatchExporterSpec",
    "BatchTelemetryExporter",
    "ClusterHealthSnapshot",
    "ControllerMonitorRuntime",
    "DEFAULT_MONITOR_SINK_REGISTRY",
    "DeviceMemoryStats",
    "DirectPlacementFallbackSpikeRule",
    "CoordinatorMonitorRuntime",
    "EagerMonitorSession",
    "EventSink",
    "EventSinkPlugin",
    "ExportScope",
    "ExporterConfig",
    "FORBIDDEN_TAG_KEYS",
    "FunctionEventSinkPlugin",
    "FunctionMetricSinkPlugin",
    "HeartbeatDegradedRule",
    "JsonlSpoolBatchExporter",
    "JsonlSpoolConfig",
    "KafkaBatchExporter",
    "KafkaExporterConfig",
    "LifecycleEventKind",
    "LifecycleEventRecord",
    "METRIC_SPECS",
    "MemoryPressureRule",
    "MetricGranularity",
    "MetricKind",
    "MetricSample",
    "MetricSink",
    "MetricSinkPlugin",
    "MetricSpec",
    "Metrics",
    "MonitorConfig",
    "MonitorConfigError",
    "MonitorExportError",
    "MonitorLevel",
    "MonitorOverflowError",
    "MonitorSinkRegistry",
    "MonitorTelemetryBus",
    "OtlpBatchExporter",
    "OtlpExporterConfig",
    "OverflowPolicy",
    "PhaseTimingsDigest",
    "ProcessResourceStats",
    "RankSkewRule",
    "RayClusterStateSnapshot",
    "RayStateInspector",
    "SpmdTelemetryDetail",
    "SpmdTelemetrySummary",
    "StragglerRankRule",
    "TelemetryRecord",
    "TransportMetricsDigest",
    "UserMetricsHandle",
    "WorkerHotPathAccumulator",
    "WorkerMonitorRuntime",
    "WorkerStallRule",
    "WorkerTelemetryDigest",
    "bind_user_metrics",
    "collect_process_resources",
    "current_eager_session",
    "eager_session",
    "enabled",
    "get_metric_spec",
    "get_sink_registry",
    "inc",
    "observe",
    "record",
]


def __getattr__(name: str) -> Any:
    entry = _LAZY_EXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = entry
    module = importlib.import_module(module_path)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
