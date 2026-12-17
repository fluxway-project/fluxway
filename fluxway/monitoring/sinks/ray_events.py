"""Ray Dashboard EventLogger sink for critical anomalies and lifecycle events."""

from __future__ import annotations

import json

from fluxway.monitoring.contracts import EventSink, FunctionEventSinkPlugin
from fluxway.monitoring.schema import LifecycleEventRecord, normalize_event_severity

_MAX_MESSAGE_LENGTH = 2048


class RayDashboardEventSink(EventSink):
    """Emits structured Fluxway monitoring events to Ray's native EventLogger."""

    name = "ray_events"

    __slots__ = ("_event_logger",)

    def __init__(self) -> None:
        from ray._private.event.event_logger import get_event_logger
        from ray._private.worker import global_worker
        from ray.core.generated.event_pb2 import Event

        node = global_worker.node
        if node is None:
            raise RuntimeError(
                "RayDashboardEventSink requires an initialized Ray runtime (global_worker.node is None)."
            )
        logs_dir = node.get_logs_dir_path()
        self._event_logger = get_event_logger(Event.SourceType.CORE_WORKER, logs_dir)

    def emit_event(self, event: LifecycleEventRecord) -> None:
        message = event.message
        if len(message) > _MAX_MESSAGE_LENGTH:
            message = message[:_MAX_MESSAGE_LENGTH]
        fields = {
            "diagnostic_kind": f"monitor_{event.kind.value}",
            "event_id": event.event_id,
            "spmd_id": event.spmd_id or "",
            "rank": "" if event.rank is None else str(event.rank),
            "details": json.dumps(event.details, default=str)[:_MAX_MESSAGE_LENGTH],
        }
        level = normalize_event_severity(event.severity)
        if level == "error":
            self._event_logger.error(message, **fields)
        elif level == "warning":
            self._event_logger.warning(message, **fields)
        else:
            self._event_logger.info(message, **fields)


RAY_EVENTS_SINK_PLUGIN = FunctionEventSinkPlugin(
    "ray_events", lambda _actor_tag: RayDashboardEventSink()
)
