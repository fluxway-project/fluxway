"""Closed-for-modification, open-for-extension top-level monitoring configuration."""

from __future__ import annotations

from dataclasses import dataclass, field

from fluxway.monitoring.contracts import BatchExporterSpec, ExporterConfig
from fluxway.monitoring.registry import MonitorSinkRegistry
from fluxway.monitoring.schema import (
    AnomalyThresholds,
    ExportScope,
    MetricGranularity,
    MonitorConfigError,
    MonitorLevel,
    OverflowPolicy,
    require_non_empty_str,
    require_non_negative_int,
    require_positive_finite,
    require_positive_int,
    require_str_tuple,
    validate_queue_options,
)


def _validate_batch_exporters(
    value: tuple[BatchExporterSpec, ...],
) -> tuple[BatchExporterSpec, ...]:
    if not isinstance(value, tuple):
        raise MonitorConfigError(
            "MonitorConfig.batch_exporters must be a tuple of exporter names or "
            f"ExporterConfig instances, got {type(value).__name__}."
        )
    cleaned: list[BatchExporterSpec] = []
    seen_names: set[str] = set()
    for item in value:
        if isinstance(item, ExporterConfig):
            name = require_non_empty_str(
                getattr(item, "exporter_name", ""),
                f"{type(item).__name__}.exporter_name",
            )
            scope = getattr(item, "scope", None)
            if not isinstance(scope, ExportScope):
                raise MonitorConfigError(
                    f"{type(item).__name__}.scope must be ExportScope, got {scope!r}."
                )
            spec: BatchExporterSpec = item
        elif isinstance(item, str):
            name = require_non_empty_str(item, "MonitorConfig.batch_exporters entry")
            spec = name
        else:
            raise MonitorConfigError(
                "MonitorConfig.batch_exporters entries must be str or ExporterConfig, "
                f"got {type(item).__name__}."
            )
        if name in seen_names:
            raise MonitorConfigError(
                f"Duplicate batch exporter {name!r} in MonitorConfig.batch_exporters."
            )
        seen_names.add(name)
        cleaned.append(spec)
    return tuple(cleaned)


@dataclass(frozen=True, slots=True)
class MonitorConfig:
    """Top-level configuration for Fluxway always-on runtime monitoring."""

    enabled: bool = True
    level: MonitorLevel = MonitorLevel.STANDARD
    granularity: MetricGranularity = MetricGranularity.SPMD
    metric_sinks: tuple[str, ...] = ("ray",)
    event_sinks: tuple[str, ...] = ("ray_events",)
    batch_exporters: tuple[BatchExporterSpec, ...] = ()
    overflow_policy: OverflowPolicy = OverflowPolicy.DROP_OLDEST
    queue_capacity: int = 2048
    batch_max_records: int = 128
    batch_flush_interval_s: float = 2.0
    shutdown_timeout_s: float = 30.0
    max_user_metrics: int = 128
    max_heartbeat_user_metrics: int = 16
    max_lifecycle_events: int = 1024
    ray_state_poll_interval_s: float | None = None
    thresholds: AnomalyThresholds = field(default_factory=AnomalyThresholds)
    registry: MonitorSinkRegistry | None = field(
        default=None, repr=False, compare=False
    )

    @classmethod
    def disabled(cls) -> MonitorConfig:
        """Return an explicitly disabled zero-overhead monitoring configuration."""
        return cls(
            enabled=False,
            metric_sinks=(),
            event_sinks=(),
            batch_exporters=(),
        )

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise MonitorConfigError(
                f"MonitorConfig.enabled must be a bool, got {self.enabled!r}."
            )
        if not isinstance(self.level, MonitorLevel):
            raise MonitorConfigError(
                f"MonitorConfig.level must be MonitorLevel, got {self.level!r}."
            )
        if not isinstance(self.granularity, MetricGranularity):
            raise MonitorConfigError(
                f"MonitorConfig.granularity must be MetricGranularity, got {self.granularity!r}."
            )
        if self.registry is not None and not isinstance(
            self.registry, MonitorSinkRegistry
        ):
            raise MonitorConfigError(
                "MonitorConfig.registry must be a MonitorSinkRegistry."
            )
        validate_queue_options(
            self.queue_capacity,
            self.batch_max_records,
            self.batch_flush_interval_s,
            self.overflow_policy,
        )
        require_positive_finite(
            self.shutdown_timeout_s, "MonitorConfig.shutdown_timeout_s"
        )
        require_positive_int(self.max_user_metrics, "MonitorConfig.max_user_metrics")
        require_non_negative_int(
            self.max_heartbeat_user_metrics, "MonitorConfig.max_heartbeat_user_metrics"
        )
        if self.max_heartbeat_user_metrics > self.max_user_metrics:
            raise MonitorConfigError(
                "MonitorConfig.max_heartbeat_user_metrics cannot exceed max_user_metrics."
            )
        require_positive_int(
            self.max_lifecycle_events, "MonitorConfig.max_lifecycle_events"
        )
        if self.ray_state_poll_interval_s is not None:
            require_positive_finite(
                self.ray_state_poll_interval_s,
                "MonitorConfig.ray_state_poll_interval_s",
            )
        if not isinstance(self.thresholds, AnomalyThresholds):
            raise MonitorConfigError(
                f"MonitorConfig.thresholds must be AnomalyThresholds, got {self.thresholds!r}."
            )

        object.__setattr__(
            self,
            "metric_sinks",
            require_str_tuple(self.metric_sinks, "MonitorConfig.metric_sinks"),
        )
        object.__setattr__(
            self,
            "event_sinks",
            require_str_tuple(self.event_sinks, "MonitorConfig.event_sinks"),
        )
        object.__setattr__(
            self,
            "batch_exporters",
            _validate_batch_exporters(self.batch_exporters),
        )


__all__ = [
    "AnomalyThresholds",
    "BatchExporterSpec",
    "MonitorConfig",
]
