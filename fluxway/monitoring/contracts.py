"""Layer 0 abstract protocols, ExporterConfig base, and ISP-segregated plugin contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Protocol

from fluxway.monitoring.schema import (
    AnomalyRecord,
    AnomalyThresholds,
    ExportScope,
    LifecycleEventRecord,
    TelemetryRecord,
    WorkerTelemetryDigest,
)


class MetricKind(StrEnum):
    """Supported time-series metric instrument kinds."""

    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


@dataclass(frozen=True, slots=True)
class MetricSample:
    """One typed metric observation ready for a MetricSink."""

    spec_name: str
    kind: MetricKind
    value: float
    tags: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class MetricSpec:
    """Single-source-of-truth specification for one Prometheus/Ray metric."""

    name: str
    kind: MetricKind
    description: str
    tag_keys: tuple[str, ...] = ()
    unit: str = ""
    boundaries: tuple[float, ...] = ()

    def sample(self, value: int | float, *tags: tuple[str, str]) -> MetricSample:
        """Build a typed MetricSample guaranteed to match this spec's name and kind."""
        return MetricSample(self.name, self.kind, float(value), tags)


class ExporterConfig(ABC):
    """Layer-0 extensible base config for any BatchTelemetryExporter (pure OCP)."""

    __slots__ = ()
    exporter_name: ClassVar[str]

    @property
    @abstractmethod
    def scope(self) -> ExportScope:
        """Return ExportScope controlling which actor tier runs this exporter."""


BatchExporterSpec = str | ExporterConfig


class MetricSink(ABC):
    """Pluggable time-series metric sink (e.g. RayMetricsSink, InMemoryMetricSink)."""

    name: str

    @abstractmethod
    def emit_batch(self, samples: Sequence[MetricSample]) -> None:
        """Emit a batch of metric samples."""

    def close(self) -> None:
        """Release any resources held by the sink."""
        return None


class EventSink(ABC):
    """Pluggable structured lifecycle/anomaly event sink."""

    name: str

    @abstractmethod
    def emit_event(self, event: LifecycleEventRecord) -> None:
        """Emit one structured lifecycle or anomaly event."""

    def close(self) -> None:
        """Release any resources held by the sink."""
        return None


class BatchTelemetryExporter(ABC):
    """Pluggable async batch exporter for Tier 2/3 high-cardinality streams."""

    name: str
    scope: ExportScope

    @abstractmethod
    async def export_batch(self, records: Sequence[TelemetryRecord]) -> None:
        """Export one batch of structured telemetry records off the hot path."""

    async def close(self) -> None:
        """Flush and release underlying exporter resources."""
        return None


class MetricSinkPlugin(ABC):
    """OCP plugin contract for synchronous MetricSink implementations."""

    name: str

    @abstractmethod
    def create(self, *, actor_tag: str = "monitor") -> MetricSink:
        """Instantiate the concrete MetricSink."""


class EventSinkPlugin(ABC):
    """OCP plugin contract for structured EventSink implementations."""

    name: str

    @abstractmethod
    def create(self, *, actor_tag: str = "monitor") -> EventSink:
        """Instantiate the concrete EventSink."""


class BatchExporterPlugin[C: ExporterConfig](ABC):
    """OCP plugin contract for Tier 2/3 async BatchTelemetryExporter implementations."""

    name: str
    config_type: type[C] | None = None
    default_scope: ExportScope = ExportScope.ALL_ACTORS

    @abstractmethod
    def create(
        self, exporter_config: C | None, *, actor_tag: str = "monitor"
    ) -> BatchTelemetryExporter:
        """Instantiate the concrete BatchTelemetryExporter from its typed ExporterConfig."""


class FunctionMetricSinkPlugin(MetricSinkPlugin):
    """Zero-boilerplate MetricSinkPlugin backed by a callable factory."""

    __slots__ = ("name", "_factory")

    def __init__(self, name: str, factory: Callable[[str], MetricSink]) -> None:
        self.name = name
        self._factory = factory

    def create(self, *, actor_tag: str = "monitor") -> MetricSink:
        return self._factory(actor_tag)


class FunctionEventSinkPlugin(EventSinkPlugin):
    """Zero-boilerplate EventSinkPlugin backed by a callable factory."""

    __slots__ = ("name", "_factory")

    def __init__(self, name: str, factory: Callable[[str], EventSink]) -> None:
        self.name = name
        self._factory = factory

    def create(self, *, actor_tag: str = "monitor") -> EventSink:
        return self._factory(actor_tag)


@dataclass(frozen=True, slots=True)
class AnomalyEvalContext:
    """Read-only evaluation context supplied to AnomalyRule instances."""

    spmd_id: str
    now: float
    thresholds: AnomalyThresholds
    worker_count: int = 0
    worker_heartbeats: Mapping[int, Any] = field(default_factory=dict)
    worker_digests: Mapping[int, WorkerTelemetryDigest] = field(default_factory=dict)
    skew_by_op: Mapping[str, int] = field(default_factory=dict)
    max_rank_step_skew: int = 0
    locked_worker_count: int = 0
    heartbeat_timeout_s: float = 90.0
    coordinator_heartbeat_ages_s: Mapping[str, float] = field(default_factory=dict)


class AnomalyRule(Protocol):
    """OCP rule protocol for stateless or sliding-window anomaly detection."""

    rule_id: str

    def evaluate(self, ctx: AnomalyEvalContext) -> list[AnomalyRecord]: ...


class AnomalyHook(Protocol):
    """Read-only observer invoked when a deduplicated anomaly fires."""

    def on_anomaly(self, record: AnomalyRecord) -> None | Awaitable[None]: ...


__all__ = [
    "AnomalyEvalContext",
    "AnomalyHook",
    "AnomalyRule",
    "BatchExporterPlugin",
    "BatchExporterSpec",
    "BatchTelemetryExporter",
    "EventSink",
    "EventSinkPlugin",
    "ExporterConfig",
    "FunctionEventSinkPlugin",
    "FunctionMetricSinkPlugin",
    "MetricKind",
    "MetricSample",
    "MetricSink",
    "MetricSinkPlugin",
    "MetricSpec",
]
