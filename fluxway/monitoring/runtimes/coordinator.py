"""Coordinator-scoped monitoring runtime aggregating worker digests & running AnomalyEngine (Layer 4)."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Mapping, Sequence, Callable, Awaitable
from dataclasses import asdict
import math
import time
from typing import Any
import uuid

from fluxway.monitoring.anomalies.engine import AnomalyEngine
from fluxway.monitoring.anomalies.rules import default_coordinator_rules
from fluxway.monitoring.catalog import Metrics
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
    LifecycleEventKind,
    LifecycleEventRecord,
    SpmdTelemetryDetail,
    SpmdTelemetrySummary,
    TelemetryRecord,
    WorkerTelemetryDigest,
    normalize_enum_str,
)


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))
    return ordered[idx]


class CoordinatorMonitorRuntime:
    """Aggregates WorkerHeartbeat + WorkerTelemetryDigest on SPMDCoordinator."""

    def __init__(
        self,
        config: MonitorConfig,
        *,
        spmd_id: str,
        num_workers: int,
        max_rank_step_skew: int = 0,
        registry: MonitorSinkRegistry | None = None,
    ) -> None:
        self._config = config
        self._spmd_id = spmd_id
        self._num_workers = num_workers
        self._max_rank_step_skew = max_rank_step_skew
        self._source = f"coordinator:{spmd_id}"
        self._enabled = config.enabled
        self._worker_digests: dict[int, WorkerTelemetryDigest] = {}
        self._last_detail: SpmdTelemetryDetail | None = None
        self._bus = MonitorTelemetryBus(
            config,
            source=self._source,
            actor_tag=f"coordinator_{spmd_id}",
            is_worker=False,
            include_event_sinks=True,
            include_event_ring=False,
            registry=registry,
        )
        self._anomaly_engine: AnomalyEngine | None = (
            AnomalyEngine(
                default_coordinator_rules(),
                overflow_policy=config.overflow_policy,
            )
            if self._enabled
            else None
        )

    @classmethod
    def from_config(
        cls,
        config: MonitorConfig | None,
        *,
        spmd_id: str,
        num_workers: int,
        max_rank_step_skew: int = 0,
        registry: MonitorSinkRegistry | None = None,
    ) -> CoordinatorMonitorRuntime:
        resolved = config if config is not None else MonitorConfig.disabled()
        return cls(
            resolved,
            spmd_id=spmd_id,
            num_workers=num_workers,
            max_rank_step_skew=max_rank_step_skew,
            registry=registry,
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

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
        self._bus.start()
        if self._anomaly_engine is not None:
            self._anomaly_engine.bind_loop(asyncio.get_running_loop())

    @property
    def latest_summary(self) -> SpmdTelemetrySummary | None:
        detail = self._last_detail
        return detail.summary if detail is not None else None

    def start_sampling(
        self,
        interval: float,
        sample: Callable[[], Awaitable[None]],
        fail: Callable[[Exception], None],
    ) -> None:
        self._bus.sample_periodically(interval, sample, fail)

    async def sample(self, **state: Any) -> None:
        await asyncio.to_thread(self.build_coordinator_summary, **state)
        if self._anomaly_engine is not None:
            await self._anomaly_engine.drain_hooks()

    async def stop(
        self, final_sample: Callable[[], Awaitable[None]] | None = None
    ) -> None:
        async def finish() -> None:
            if final_sample is not None:
                await final_sample()
            if self._anomaly_engine is not None:
                await self._anomaly_engine.drain_hooks()

        await self._bus.stop(finish)

    def register_anomaly_rule(self, rule: AnomalyRule) -> None:
        if self._anomaly_engine is not None:
            self._anomaly_engine.register_rule(rule)

    def register_anomaly_hook(self, hook: AnomalyHook) -> None:
        if self._anomaly_engine is not None:
            self._anomaly_engine.register_hook(hook)

    def observe_worker_heartbeat(self, rank: int, heartbeat: Any) -> None:
        if not self._enabled:
            return
        digest = getattr(heartbeat, "monitor_digest", None)
        if isinstance(digest, WorkerTelemetryDigest):
            self._worker_digests[rank] = digest

    def observe_final_digests(
        self, digests: Mapping[int, WorkerTelemetryDigest]
    ) -> None:
        self._worker_digests.update(digests)

    def build_coordinator_summary(
        self,
        *,
        worker_heartbeats: Mapping[int, Any],
        worker_steps_by_rank: Mapping[int, Mapping[str, int]],
        locked_worker_count: int = 0,
        heartbeat_timeout_s: float = 90.0,
    ) -> SpmdTelemetrySummary | None:
        if not self._enabled:
            return None

        now = time.time()
        wait_state_counts: dict[str, int] = {}
        max_progress_age_s = 0.0
        for hb in worker_heartbeats.values():
            ws_val = normalize_enum_str(getattr(hb, "execution_wait_state", None))
            wait_state_counts[ws_val] = wait_state_counts.get(ws_val, 0) + 1
            age = float(getattr(hb, "committed_progress_age_s", 0.0))
            if age > max_progress_age_s:
                max_progress_age_s = age

        op_names: set[str] = set()
        for counts in worker_steps_by_rank.values():
            op_names.update(counts.keys())
        skew_by_op: dict[str, int] = {}
        max_skew = 0
        straggler_rank: int | None = None
        straggler_step_lag = 0
        active_ranks = (
            range(self._num_workers)
            if self._num_workers > 0
            else sorted(worker_steps_by_rank.keys())
        )
        for op_name in sorted(op_names):
            per_rank = {
                r: worker_steps_by_rank.get(r, {}).get(op_name, 0) for r in active_ranks
            }
            if not per_rank:
                continue
            hi = max(per_rank.values())
            lo = min(per_rank.values())
            skew = hi - lo
            skew_by_op[op_name] = skew
            if skew > max_skew:
                max_skew = skew
            if skew > straggler_step_lag:
                straggler_step_lag = skew
                for r, val in per_rank.items():
                    if val == lo:
                        straggler_rank = r
                        break

        digests = dict(self._worker_digests)
        step_means: list[float] = []
        step_max_ms = 0.0
        step_rate_total = 0.0
        dp_hits = 0
        dp_fallbacks = 0
        max_dev_bytes: int | None = None
        max_dev_ratio: float | None = None
        max_rss_bytes = 0
        bytes_sent_delta = 0
        previous = self._last_detail.workers if self._last_detail is not None else {}
        worker_dropped = 0
        worker_errors = 0
        scalar_buckets: dict[str, list[float]] = defaultdict(list)

        slowest_rank_by_ms: int | None = None
        slowest_ms = 0.0

        for rank, digest in digests.items():
            step_rate_total += digest.step_rate_hz
            pt = digest.phase_timings
            if pt.step_count > 0:
                mean_ms = pt.mean_step_ms
                step_means.append(mean_ms)
                if mean_ms > slowest_ms:
                    slowest_ms = mean_ms
                    slowest_rank_by_ms = rank
                if pt.step_duration_max_ms > step_max_ms:
                    step_max_ms = pt.step_duration_max_ms
            dp_hits += digest.assembly.direct_placement_hits
            dp_fallbacks += digest.assembly.direct_placement_fallbacks
            prior = previous.get(rank)
            bytes_sent_delta += digest.bytes_sent_total
            if prior is not None:
                bytes_sent_delta -= prior.bytes_sent_total
            worker_dropped += digest.monitor_dropped_records
            worker_errors += digest.monitor_export_errors
            if digest.resources.rss_bytes > max_rss_bytes:
                max_rss_bytes = digest.resources.rss_bytes
            dev_mem = digest.resources.device_memory
            if dev_mem is not None and dev_mem.allocated_bytes is not None:
                if max_dev_bytes is None or dev_mem.allocated_bytes > max_dev_bytes:
                    max_dev_bytes = dev_mem.allocated_bytes
                ratio = dev_mem.utilization_ratio
                if ratio is not None and (
                    max_dev_ratio is None or ratio > max_dev_ratio
                ):
                    max_dev_ratio = ratio
            for k, v in digest.user_scalars.items():
                scalar_buckets[k].append(v)

        if straggler_rank is None:
            straggler_rank = slowest_rank_by_ms
        straggler_wait_state: str | None = None
        if straggler_rank is not None and straggler_rank in worker_heartbeats:
            straggler_wait_state = normalize_enum_str(
                getattr(worker_heartbeats[straggler_rank], "execution_wait_state", None)
            )

        step_mean_ms = sum(step_means) / len(step_means) if step_means else 0.0
        step_p95_ms = _percentile(step_means, 0.95)
        dp_total = dp_hits + dp_fallbacks
        dp_hit_ratio = (dp_hits / dp_total) if dp_total > 0 else None
        user_scalar_means = {
            k: sum(vals) / len(vals)
            for k, vals in list(scalar_buckets.items())[
                : self._config.max_heartbeat_user_metrics
            ]
        }

        active_anomalies: tuple[AnomalyRecord, ...] = ()
        emitted_anomalies: tuple[AnomalyRecord, ...] = ()
        if self._anomaly_engine is not None:
            ctx = AnomalyEvalContext(
                spmd_id=self._spmd_id,
                now=now,
                thresholds=self._config.thresholds,
                worker_count=self._num_workers,
                worker_heartbeats=worker_heartbeats,
                worker_digests=digests,
                skew_by_op=skew_by_op,
                max_rank_step_skew=self._max_rank_step_skew,
                locked_worker_count=locked_worker_count,
                heartbeat_timeout_s=heartbeat_timeout_s,
            )
            active_anomalies, emitted_anomalies = self._anomaly_engine.evaluate(ctx)

        summary = SpmdTelemetrySummary(
            spmd_id=self._spmd_id,
            timestamp=now,
            worker_count=self._num_workers,
            reporting_workers=len(worker_heartbeats),
            wait_state_counts=wait_state_counts,
            max_committed_progress_age_s=max_progress_age_s,
            max_rank_step_skew=max_skew,
            skew_by_op=skew_by_op,
            locked_worker_count=locked_worker_count,
            straggler_rank=straggler_rank,
            straggler_wait_state=straggler_wait_state,
            straggler_step_lag=straggler_step_lag,
            step_duration_mean_ms=step_mean_ms,
            step_duration_p95_ms=step_p95_ms,
            step_duration_max_ms=step_max_ms,
            step_rate_total_hz=step_rate_total,
            direct_placement_hit_ratio=dp_hit_ratio,
            max_device_memory_bytes=max_dev_bytes,
            max_device_memory_ratio=max_dev_ratio,
            max_rss_bytes=max_rss_bytes,
            bytes_sent_delta=bytes_sent_delta,
            user_scalar_means=user_scalar_means,
            active_anomalies=active_anomalies,
            monitor_dropped_records=self.dropped_records + worker_dropped,
            monitor_export_errors=self.export_errors + worker_errors,
        )
        self._last_detail = SpmdTelemetryDetail(summary=summary, workers=digests)

        self._emit_summary_metrics(summary, emitted_anomalies)
        for anomaly in emitted_anomalies:
            self._emit_anomaly_event(anomaly)

        if self._bus.exports_batches:
            self._bus.enqueue_record(
                TelemetryRecord(
                    record_type="spmd_summary",
                    timestamp=now,
                    source=self._source,
                    spmd_id=self._spmd_id,
                    payload=asdict(summary),
                )
            )
        return summary

    def get_detail(self, *, include_workers: bool = False) -> SpmdTelemetryDetail:
        detail = self._last_detail
        if detail is None:
            return SpmdTelemetryDetail(
                summary=SpmdTelemetrySummary(
                    spmd_id=self._spmd_id,
                    timestamp=time.time(),
                    worker_count=self._num_workers,
                    reporting_workers=0,
                ),
                workers={},
            )
        return SpmdTelemetryDetail(
            summary=detail.summary,
            workers=dict(detail.workers) if include_workers else {},
        )

    def _emit_summary_metrics(
        self,
        summary: SpmdTelemetrySummary,
        emitted_anomalies: Sequence[AnomalyRecord],
    ) -> None:
        if not self._bus.has_metric_sinks:
            return
        spmd_tag = ("spmd_id", self._spmd_id)
        samples: list[MetricSample] = [
            Metrics.SPMD_STEP_RATE_HZ.sample(summary.step_rate_total_hz, spmd_tag),
            Metrics.SPMD_LOCKED_WORKERS.sample(summary.locked_worker_count, spmd_tag),
            Metrics.SPMD_MAX_PROGRESS_AGE_S.sample(
                summary.max_committed_progress_age_s, spmd_tag
            ),
            Metrics.SPMD_MAX_RSS_BYTES.sample(summary.max_rss_bytes, spmd_tag),
            Metrics.SPMD_ANOMALIES_ACTIVE.sample(
                len(summary.active_anomalies), spmd_tag
            ),
            Metrics.SPMD_STEP_DURATION_MS.sample(
                summary.step_duration_mean_ms, spmd_tag, ("stat", "mean")
            ),
            Metrics.SPMD_STEP_DURATION_MS.sample(
                summary.step_duration_p95_ms, spmd_tag, ("stat", "p95")
            ),
            Metrics.SPMD_STEP_DURATION_MS.sample(
                summary.step_duration_max_ms, spmd_tag, ("stat", "max")
            ),
        ]
        for op_name, skew in summary.skew_by_op.items():
            samples.append(
                Metrics.SPMD_RANK_STEP_SKEW.sample(skew, spmd_tag, ("op_name", op_name))
            )
        for ws, count in summary.wait_state_counts.items():
            samples.append(
                Metrics.SPMD_WAIT_STATE_WORKERS.sample(
                    count, spmd_tag, ("wait_state", ws)
                )
            )
        if summary.direct_placement_hit_ratio is not None:
            samples.append(
                Metrics.SPMD_DP_HIT_RATIO.sample(
                    summary.direct_placement_hit_ratio, spmd_tag
                )
            )
        if summary.max_device_memory_bytes is not None:
            samples.append(
                Metrics.SPMD_MAX_DEVICE_MEMORY_BYTES.sample(
                    summary.max_device_memory_bytes, spmd_tag
                )
            )
        for anomaly in emitted_anomalies:
            samples.append(
                Metrics.SPMD_ANOMALIES_TOTAL.sample(
                    1.0,
                    spmd_tag,
                    ("rule_id", anomaly.rule_id),
                    ("severity", anomaly.severity.value),
                )
            )
        self._bus.append_self_health_samples(samples)
        self._bus.emit_metrics(samples)

    def _emit_anomaly_event(self, anomaly: AnomalyRecord) -> None:
        event = LifecycleEventRecord(
            event_id=uuid.uuid4().hex[:16],
            timestamp=anomaly.timestamp,
            kind=LifecycleEventKind.ANOMALY,
            severity=anomaly.severity.value,
            message=anomaly.message,
            spmd_id=anomaly.spmd_id,
            rank=anomaly.rank,
            details={
                "rule_id": anomaly.rule_id,
                "metric_value": anomaly.metric_value,
                "threshold": anomaly.threshold,
                **anomaly.details,
            },
        )
        self._bus.emit_event(event, record_in_ring=False, dispatch_record_type=None)
        if self._bus.exports_batches:
            self._bus.enqueue_record(
                TelemetryRecord(
                    record_type="anomaly",
                    timestamp=anomaly.timestamp,
                    source=self._source,
                    spmd_id=anomaly.spmd_id,
                    rank=anomaly.rank,
                    payload=asdict(anomaly),
                )
            )


__all__ = ["CoordinatorMonitorRuntime"]
