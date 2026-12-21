"""Controller-scoped monitoring runtime owning cluster health, event ring, and Ray State inspection (Layer 4)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence, Awaitable, Callable
import time
from typing import Any

from fluxway.monitoring.anomalies.engine import AnomalyEngine
from fluxway.monitoring.anomalies.rules import default_controller_rules
from fluxway.monitoring.catalog import Metrics
from fluxway.monitoring.collectors.ray_state import RayStateInspector
from fluxway.monitoring.config import MonitorConfig
from fluxway.monitoring.contracts import (
    AnomalyEvalContext,
    AnomalyHook,
    AnomalyRule,
    EventSink,
    MetricSample,
    MetricSink,
)
from fluxway.monitoring.pipeline.bus import MonitorTelemetryBus
from fluxway.monitoring.registry import MonitorSinkRegistry
from fluxway.monitoring.schema import (
    AnomalyRecord,
    ClusterHealthSnapshot,
    LifecycleEventKind,
    LifecycleEventRecord,
    RayClusterStateSnapshot,
    SPMDTelemetrySummary,
    SPMDTelemetryDetail,
    normalize_enum_str,
)

_MAX_SEEN_CLUSTER_EVENT_IDS: int = 4096

_CHECKPOINT_OUTCOME_TO_EVENT_KIND: Mapping[str, LifecycleEventKind] = {
    "saved": LifecycleEventKind.CHECKPOINT_SAVED,
    "failed": LifecycleEventKind.CHECKPOINT_FAILED,
    "restored": LifecycleEventKind.CHECKPOINT_RESTORED,
}


class ControllerMonitorRuntime:
    """Global monitoring hub hosted on ControlPlaneController (zero worker RPC fan-in)."""

    def __init__(
        self,
        config: MonitorConfig,
        *,
        registry: MonitorSinkRegistry | None = None,
    ) -> None:
        self._config = config
        self._source = "controller"
        self._enabled = config.enabled
        self._spmd_summaries: dict[str, SPMDTelemetrySummary] = {}
        self._final_details: dict[str, SPMDTelemetryDetail] = {}
        self._active: tuple[AnomalyRecord, ...] = ()
        self._state: str | None = None
        self._coordinator_hb_times: dict[str, float] = {}
        self._bus = MonitorTelemetryBus(
            config,
            source=self._source,
            actor_tag="controller",
            is_worker=False,
            include_event_sinks=True,
            include_event_ring=True,
            registry=registry,
        )
        self._anomaly_engine: AnomalyEngine | None = (
            AnomalyEngine(
                default_controller_rules(),
                overflow_policy=config.overflow_policy,
            )
            if self._enabled
            else None
        )
        self._ray_state_inspector: RayStateInspector | None = None
        self._ray_state_poll_task: asyncio.Task[None] | None = None
        self._seen_ray_cluster_event_ids: set[str] = set()

    @classmethod
    def from_config(
        cls,
        config: MonitorConfig | None,
        *,
        registry: MonitorSinkRegistry | None = None,
    ) -> ControllerMonitorRuntime:
        resolved = config if config is not None else MonitorConfig.disabled()
        return cls(resolved, registry=registry)

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def config(self) -> MonitorConfig:
        return self._config

    @property
    def metric_sinks(self) -> tuple[MetricSink, ...]:
        return self._bus.metric_sinks

    @property
    def event_sinks(self) -> tuple[EventSink, ...]:
        return self._bus.event_sinks

    @property
    def dropped_records(self) -> int:
        return self._bus.dropped_records

    @property
    def export_errors(self) -> int:
        hook_errors = self._anomaly_engine.hook_errors if self._anomaly_engine else 0
        return self._bus.export_errors + hook_errors

    def start(self) -> None:
        if not self._enabled:
            return
        self._bus.start(offload_sinks=True)
        poll_s = self._config.ray_state_poll_interval_s
        if poll_s is not None and (
            self._ray_state_poll_task is None or self._ray_state_poll_task.done()
        ):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._ray_state_poll_task = loop.create_task(
                self._ray_state_poll_loop(poll_s)
            )

    async def stop(self) -> None:
        if not self._enabled:
            return
        poll_task = self._ray_state_poll_task
        self._ray_state_poll_task = None
        if poll_task is not None and not poll_task.done():
            poll_task.cancel()
            try:
                await poll_task
            except asyncio.CancelledError:
                pass
        await self._bus.stop()

    def start_sampling(
        self,
        interval: float,
        sample: Callable[[], Awaitable[None]],
        fail: Callable[[Exception], None],
    ) -> None:
        self._bus.sample_periodically(interval, sample, fail)

    def retain_detail(self, detail: SPMDTelemetryDetail) -> None:
        sid = detail.summary.spmd_id
        self._final_details[sid] = detail
        self._spmd_summaries[sid] = detail.summary

    def final_detail(self, spmd_id: str) -> SPMDTelemetryDetail | None:
        return self._final_details.get(spmd_id)

    def register_anomaly_rule(self, rule: AnomalyRule) -> None:
        if self._anomaly_engine is not None:
            self._anomaly_engine.register_rule(rule)

    def register_anomaly_hook(self, hook: AnomalyHook) -> None:
        if self._anomaly_engine is not None:
            self._anomaly_engine.register_hook(hook)

    def observe_coordinator_heartbeat(self, heartbeat: Any) -> None:
        if not self._enabled:
            return
        spmd_id = str(getattr(heartbeat, "spmd_id", ""))
        if not spmd_id or spmd_id in self._final_details:
            return
        self._coordinator_hb_times[spmd_id] = time.time()
        summary = getattr(heartbeat, "monitor_summary", None)
        if isinstance(summary, SPMDTelemetrySummary):
            self._spmd_summaries[spmd_id] = summary
        healthy_workers = int(getattr(heartbeat, "healthy_num_workers", 0))
        total_workers = int(getattr(heartbeat, "num_workers", 0))
        spmd_tag = ("spmd_id", spmd_id)
        samples: list[MetricSample] = [
            Metrics.SPMD_HEALTHY_WORKERS.sample(healthy_workers, spmd_tag),
            Metrics.SPMD_TOTAL_WORKERS.sample(total_workers, spmd_tag),
        ]
        self._bus.append_self_health_samples(samples)
        self._bus.emit_metrics(samples)

    def observe_state_transition(self, state: Any) -> None:
        if not self._enabled:
            return
        state_str = normalize_enum_str(state)
        samples = []
        if self._state is not None:
            samples.append(Metrics.CONTROLLER_STATE.sample(0.0, ("state", self._state)))
        self._state = state_str
        samples.append(Metrics.CONTROLLER_STATE.sample(1.0, ("state", state_str)))
        self._bus.emit_metrics(samples)
        self.record_lifecycle_event(
            kind=LifecycleEventKind.STATE_TRANSITION,
            severity="info",
            message=f"Controller transitioned to state={state_str}.",
            details={"state": state_str},
        )

    def observe_op_completed(
        self, spmd_id: str, op_name: str, completed_count: int
    ) -> None:
        if not self._enabled:
            return
        self._bus.emit_metrics(
            (
                Metrics.SPMD_COMPLETED_STEP.sample(
                    completed_count, ("spmd_id", spmd_id), ("op_name", op_name)
                ),
            )
        )

    def observe_credit_margins(self, margins: Mapping[str, int]) -> None:
        if not self._enabled or not margins:
            return
        self._bus.emit_metrics(
            tuple(
                Metrics.CREDIT_MARGIN_STEPS.sample(margin, ("edge_id", edge_id))
                for edge_id, margin in margins.items()
            )
        )

    def observe_spmd_paused(self, spmd_id: str, paused: bool) -> None:
        if not self._enabled:
            return
        self._bus.emit_metrics(
            (Metrics.SPMD_PAUSED.sample(1.0 if paused else 0.0, ("spmd_id", spmd_id)),)
        )

    def observe_source_ledger(
        self, *, inflight_leases: int, descriptor_bytes: int
    ) -> None:
        if not self._enabled:
            return
        self._bus.emit_metrics(
            (
                Metrics.SOURCE_INFLIGHT_LEASES.sample(inflight_leases),
                Metrics.SOURCE_DESCRIPTOR_BYTES.sample(descriptor_bytes),
            )
        )

    def observe_checkpoint(
        self,
        *,
        phase: str,
        outcome: str,
        duration_ms: float,
        checkpoint_id: str | None = None,
    ) -> None:
        if not self._enabled:
            return
        self._bus.emit_metrics(
            (
                Metrics.CHECKPOINT_DURATION_MS.sample(duration_ms, ("phase", phase)),
                Metrics.CHECKPOINT_OUTCOMES.sample(1.0, ("outcome", outcome)),
            )
        )
        kind = _CHECKPOINT_OUTCOME_TO_EVENT_KIND.get(
            outcome, LifecycleEventKind.CHECKPOINT_SAVED
        )
        self.record_lifecycle_event(
            kind=kind,
            severity="error" if outcome == "failed" else "info",
            message=f"Checkpoint {checkpoint_id or ''} {outcome} in {duration_ms:.1f}ms.",
            details={
                "checkpoint_id": checkpoint_id,
                "phase": phase,
                "duration_ms": duration_ms,
            },
        )

    def record_lifecycle_event(
        self,
        *,
        kind: LifecycleEventKind,
        severity: str,
        message: str,
        spmd_id: str | None = None,
        rank: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> LifecycleEventRecord:
        return self._bus.record_lifecycle_event(
            kind=kind,
            severity=severity,
            message=message,
            spmd_id=spmd_id,
            rank=rank,
            details=details,
            dispatch_record_type="event",
        )

    async def evaluate_heartbeats(self, heartbeat_timeout_s: float) -> None:
        now = time.time()
        if self._enabled and self._anomaly_engine is not None:
            ages = {
                sid: max(0.0, now - ts)
                for sid, ts in self._coordinator_hb_times.items()
            }
            ctx = AnomalyEvalContext(
                spmd_id="controller",
                now=now,
                thresholds=self._config.thresholds,
                heartbeat_timeout_s=heartbeat_timeout_s,
                coordinator_heartbeat_ages_s=ages,
            )
            ctrl_active, ctrl_emitted = self._anomaly_engine.evaluate(ctx)
            await self._anomaly_engine.drain_hooks()
            self._active = ctrl_active
            for anomaly in ctrl_emitted:
                self.record_lifecycle_event(
                    kind=LifecycleEventKind.ANOMALY,
                    severity=anomaly.severity.value,
                    message=anomaly.message,
                    spmd_id=anomaly.spmd_id,
                    details=dict(anomaly.details),
                )

    def build_health_snapshot(
        self,
        *,
        controller_state: str,
        spmd_statuses: Mapping[str, str],
        step_progress: Mapping[str, Mapping[str, int]],
        credit_margins: Mapping[str, int] | None = None,
        paused_spmds: Sequence[str] = (),
    ) -> ClusterHealthSnapshot:
        now = time.time()
        all_anomalies: list[AnomalyRecord] = []
        total_dropped = self.dropped_records
        total_errors = self.export_errors

        for summary in self._spmd_summaries.values():
            all_anomalies.extend(summary.active_anomalies)
            total_dropped += summary.monitor_dropped_records
            total_errors += summary.monitor_export_errors

        if controller_state == "running":
            all_anomalies.extend(self._active)
        else:
            all_anomalies.clear()

        healthy = controller_state not in ("failed", "failing") and all(
            status == "healthy" for status in spmd_statuses.values()
        )
        return ClusterHealthSnapshot(
            timestamp=now,
            controller_state=controller_state,
            healthy=healthy,
            spmd_statuses=dict(spmd_statuses),
            spmd_summaries=dict(self._spmd_summaries),
            step_progress={k: dict(v) for k, v in step_progress.items()},
            credit_margins=dict(credit_margins) if credit_margins else {},
            paused_spmds=tuple(paused_spmds),
            active_anomalies=tuple(all_anomalies),
            recent_events_count=self._bus.event_count,
            monitor_dropped_records=total_dropped,
            monitor_export_errors=total_errors,
        )

    def get_spmd_summary(self, spmd_id: str) -> SPMDTelemetrySummary | None:
        return self._spmd_summaries.get(spmd_id)

    def get_events(
        self, *, limit: int = 100, kind: str | LifecycleEventKind | None = None
    ) -> tuple[LifecycleEventRecord, ...]:
        return self._bus.get_events(limit=limit, kind=kind)

    def _get_ray_state_inspector(self) -> RayStateInspector:
        if self._ray_state_inspector is None:
            self._ray_state_inspector = RayStateInspector()
        return self._ray_state_inspector

    async def inspect_ray_state(
        self, *, timeout_s: float = 5.0
    ) -> RayClusterStateSnapshot:
        return await self._get_ray_state_inspector().capture_snapshot(
            timeout_s=timeout_s
        )

    async def _ray_state_poll_loop(self, interval_s: float) -> None:
        while True:
            try:
                await asyncio.sleep(interval_s)
                snapshot = await self._get_ray_state_inspector().capture_snapshot(
                    timeout_s=min(5.0, interval_s)
                )
                for raw_event in snapshot.cluster_events:
                    eid = str(
                        raw_event.get("event_id")
                        or raw_event.get("id")
                        or hash(str(raw_event))
                    )
                    if eid in self._seen_ray_cluster_event_ids:
                        continue
                    self._seen_ray_cluster_event_ids.add(eid)
                    if (
                        len(self._seen_ray_cluster_event_ids)
                        > _MAX_SEEN_CLUSTER_EVENT_IDS
                    ):
                        self._seen_ray_cluster_event_ids.clear()
                    self.record_lifecycle_event(
                        kind=LifecycleEventKind.RAY_CLUSTER_EVENT,
                        severity=str(raw_event.get("severity", "info")).lower(),
                        message=str(raw_event.get("message", "Ray cluster event")),
                        details=dict(raw_event),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._bus.handle_export_error("RayStateInspector background poll", exc)


__all__ = ["ControllerMonitorRuntime"]
