"""Layer 3 synchronous MetricSink and EventSink implementations (lazy facade)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.monitoring.sinks.logging_sink import (
        StructuredLogEventSink,
        StructuredLogMetricSink,
    )
    from fluxway.monitoring.sinks.memory import (
        InMemoryBatchExporter,
        InMemoryEventSink,
        InMemoryMetricSink,
    )
    from fluxway.monitoring.sinks.ray_events import RayDashboardEventSink
    from fluxway.monitoring.sinks.ray_metrics import RayMetricsSink

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "InMemoryBatchExporter": (
        "fluxway.monitoring.sinks.memory",
        "InMemoryBatchExporter",
    ),
    "InMemoryEventSink": ("fluxway.monitoring.sinks.memory", "InMemoryEventSink"),
    "InMemoryMetricSink": ("fluxway.monitoring.sinks.memory", "InMemoryMetricSink"),
    "RayDashboardEventSink": (
        "fluxway.monitoring.sinks.ray_events",
        "RayDashboardEventSink",
    ),
    "RayMetricsSink": ("fluxway.monitoring.sinks.ray_metrics", "RayMetricsSink"),
    "StructuredLogEventSink": (
        "fluxway.monitoring.sinks.logging_sink",
        "StructuredLogEventSink",
    ),
    "StructuredLogMetricSink": (
        "fluxway.monitoring.sinks.logging_sink",
        "StructuredLogMetricSink",
    ),
}

__all__ = [
    "InMemoryBatchExporter",
    "InMemoryEventSink",
    "InMemoryMetricSink",
    "RayDashboardEventSink",
    "RayMetricsSink",
    "StructuredLogEventSink",
    "StructuredLogMetricSink",
]


def __getattr__(name: str) -> Any:
    entry = _LAZY_EXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = entry
    value = getattr(importlib.import_module(module_path), attr_name)
    globals()[name] = value
    return value
