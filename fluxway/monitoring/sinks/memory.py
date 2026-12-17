"""Thread-safe in-memory sinks and batch exporter for testing and local inspection."""

from __future__ import annotations

from collections.abc import Sequence
import threading

from fluxway.monitoring.contracts import (
    BatchExporterPlugin,
    BatchTelemetryExporter,
    EventSink,
    ExporterConfig,
    FunctionEventSinkPlugin,
    FunctionMetricSinkPlugin,
    MetricSample,
    MetricSink,
)
from fluxway.monitoring.schema import ExportScope, LifecycleEventRecord, TelemetryRecord


class InMemoryMetricSink(MetricSink):
    """Stores emitted MetricSample records in memory."""

    name = "memory"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._samples: list[MetricSample] = []

    def emit_batch(self, samples: Sequence[MetricSample]) -> None:
        with self._lock:
            self._samples.extend(samples)

    def snapshot(self) -> tuple[MetricSample, ...]:
        with self._lock:
            return tuple(self._samples)

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()


class InMemoryEventSink(EventSink):
    """Stores emitted LifecycleEventRecord instances in memory."""

    name = "memory"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._events: list[LifecycleEventRecord] = []

    def emit_event(self, event: LifecycleEventRecord) -> None:
        with self._lock:
            self._events.append(event)

    def snapshot(self) -> tuple[LifecycleEventRecord, ...]:
        with self._lock:
            return tuple(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


class InMemoryBatchExporter(BatchTelemetryExporter):
    """Stores exported TelemetryRecord batches in memory."""

    name = "memory"
    scope = ExportScope.ALL_ACTORS

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._batches: list[tuple[TelemetryRecord, ...]] = []

    async def export_batch(self, records: Sequence[TelemetryRecord]) -> None:
        with self._lock:
            self._batches.append(tuple(records))

    def snapshot(self) -> tuple[TelemetryRecord, ...]:
        with self._lock:
            return tuple(rec for batch in self._batches for rec in batch)

    def batches(self) -> tuple[tuple[TelemetryRecord, ...], ...]:
        with self._lock:
            return tuple(self._batches)


class _MemoryBatchExporterPlugin(BatchExporterPlugin[ExporterConfig]):
    name = "memory"
    config_type = None
    default_scope = ExportScope.ALL_ACTORS

    def create(
        self, exporter_config: ExporterConfig | None, *, actor_tag: str = "monitor"
    ) -> InMemoryBatchExporter:
        del exporter_config, actor_tag
        return InMemoryBatchExporter()


MEMORY_METRIC_SINK_PLUGIN = FunctionMetricSinkPlugin(
    "memory", lambda _actor_tag: InMemoryMetricSink()
)
MEMORY_EVENT_SINK_PLUGIN = FunctionEventSinkPlugin(
    "memory", lambda _actor_tag: InMemoryEventSink()
)
MEMORY_BATCH_EXPORTER_PLUGIN = _MemoryBatchExporterPlugin()
