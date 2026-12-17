"""Structured logging sinks for environments without Prometheus/Grafana."""

from __future__ import annotations

from collections.abc import Sequence

from fluxway.common.core.logging import get_logger
from fluxway.monitoring.contracts import (
    EventSink,
    FunctionEventSinkPlugin,
    FunctionMetricSinkPlugin,
    MetricSample,
    MetricSink,
)
from fluxway.monitoring.schema import LifecycleEventRecord, normalize_event_severity

logger = get_logger("fluxway.monitoring")

_LOG_PREVIEW_LIMIT = 12


class StructuredLogMetricSink(MetricSink):
    """Logs compact periodic metric summaries."""

    name = "logging"

    def __init__(self, *, actor_tag: str = "monitor") -> None:
        self._actor_tag = actor_tag

    def emit_batch(self, samples: Sequence[MetricSample]) -> None:
        if not samples:
            return
        preview = ", ".join(
            f"{s.spec_name}={s.value:.4g}" for s in samples[:_LOG_PREVIEW_LIMIT]
        )
        extra = len(samples) - _LOG_PREVIEW_LIMIT
        suffix = f" (+{extra} more)" if extra > 0 else ""
        logger.info(
            "fluxway_monitor_metrics actor=%s count=%d [%s%s]",
            self._actor_tag,
            len(samples),
            preview,
            suffix,
        )


class StructuredLogEventSink(EventSink):
    """Logs lifecycle and anomaly events at matching severity."""

    name = "logging"

    def emit_event(self, event: LifecycleEventRecord) -> None:
        line = (
            f"fluxway_monitor_event kind={event.kind.value} "
            f"spmd_id={event.spmd_id} rank={event.rank} message={event.message}"
        )
        level = normalize_event_severity(event.severity)
        if level == "error":
            logger.error(line)
        elif level == "warning":
            logger.warning(line)
        else:
            logger.info(line)


LOGGING_METRIC_SINK_PLUGIN = FunctionMetricSinkPlugin(
    "logging", lambda actor_tag: StructuredLogMetricSink(actor_tag=actor_tag)
)
LOGGING_EVENT_SINK_PLUGIN = FunctionEventSinkPlugin(
    "logging", lambda _actor_tag: StructuredLogEventSink()
)
