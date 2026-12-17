"""Worker-scoped monitoring runtime mounted on SPMDWorker (Layer 4)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import asdict, dataclass
import time
from typing import Any

from fluxway.monitoring.catalog import Metrics
from fluxway.monitoring.collectors.process import collect_process_resources
from fluxway.monitoring.config import MonitorConfig
from fluxway.monitoring.contracts import (
    EventSink,
    MetricSample,
    MetricSink,
)
from fluxway.monitoring.pipeline.accumulator import (
    AccumulatorDelta,
    WorkerHotPathAccumulator,
)
from fluxway.monitoring.pipeline.bus import MonitorTelemetryBus
from fluxway.monitoring.registry import MonitorSinkRegistry
from fluxway.monitoring.schema import (
    LifecycleEventKind,
    LifecycleEventRecord,
    MetricGranularity,
    MonitorLevel,
    TelemetryRecord,
    WorkerTelemetryDigest,
)
from fluxway.monitoring.user_api import UserMetricsHandle


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerSample:
    completed_steps_total: int
    execution_queue_depth: int = 0
    pending_plan_tasks: int = 0
    pending_send_tasks: int = 0
    pending_input_prepare_tasks: int = 0
    pending_credit_steps: int = 0
    pending_phase_order_steps: int = 0
    pending_async_lag_steps: int = 0
    active_sinks: int = 0
    mailbox_active_barriers: int = 0
    mailbox_buffered_shards: int = 0
    coherence_inflight_publications: int = 0
    coherence_active_leases: int = 0
    template_cache_delta: tuple[int, int, int] = (0, 0, 0)
    backend: Any | None = None

    def drain(self, accumulator: WorkerHotPathAccumulator) -> AccumulatorDelta:
        return accumulator.drain_delta(
            active_sinks=self.active_sinks,
            mailbox_active_barriers=self.mailbox_active_barriers,
            mailbox_buffered_shards=self.mailbox_buffered_shards,
            coherence_inflight_publications=self.coherence_inflight_publications,
            coherence_active_leases=self.coherence_active_leases,
            template_cache_delta=self.template_cache_delta,
        )


class WorkerMonitorRuntime:
    """Owns WorkerHotPathAccumulator, MonitorTelemetryBus, and WorkerTelemetryDigest construction."""

    def __init__(
        self,
        config: MonitorConfig,
        *,
        spmd_id: str,
        rank: int,
        include_event_sinks: bool = False,
        include_event_ring: bool = False,
        registry: MonitorSinkRegistry | None = None,
    ) -> None:
        self._config = config
        self._spmd_id = spmd_id
        self._rank = rank
        self._rank_str = str(rank)
        self._source = f"worker:{spmd_id}:{rank}"
        self._enabled = config.enabled
        self._bus = MonitorTelemetryBus(
            config,
            source=self._source,
            actor_tag=f"worker_{spmd_id}_rank{rank}",
            is_worker=True,
            include_event_sinks=include_event_sinks,
            include_event_ring=include_event_ring,
            registry=registry,
        )
        self._accumulator: WorkerHotPathAccumulator | None = (
            WorkerHotPathAccumulator(
                level=config.level,
                overflow_policy=config.overflow_policy,
                max_user_metrics=config.max_user_metrics,
                max_heartbeat_user_metrics=config.max_heartbeat_user_metrics,
            )
            if self._enabled
            else None
        )
        self._hot_path_accumulator: WorkerHotPathAccumulator | None = (
            self._accumulator
            if self._accumulator is not None and config.level is not MonitorLevel.BASIC
            else None
        )
        self._detailed_accumulator: WorkerHotPathAccumulator | None = (
            self._accumulator
            if self._accumulator is not None and config.level is MonitorLevel.DETAILED
            else None
        )
        self.latest_digest: WorkerTelemetryDigest | None = None
        self._last_digest_ts = time.monotonic()
        self._last_completed_steps = 0
        self._bytes_sent_total = 0

    @classmethod
    def from_config(
        cls,
        config: MonitorConfig | None,
        *,
        spmd_id: str,
        rank: int,
        include_event_sinks: bool = False,
        include_event_ring: bool = False,
        registry: MonitorSinkRegistry | None = None,
    ) -> WorkerMonitorRuntime:
        resolved = config if config is not None else MonitorConfig.disabled()
        return cls(
            resolved,
            spmd_id=spmd_id,
            rank=rank,
            include_event_sinks=include_event_sinks,
            include_event_ring=include_event_ring,
            registry=registry,
        )

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def config(self) -> MonitorConfig:
        return self._config

    @property
    def accumulator(self) -> WorkerHotPathAccumulator | None:
        return self._accumulator

    @property
    def hot_path_accumulator(self) -> WorkerHotPathAccumulator | None:
        """Returns accumulator only for STANDARD/DETAILED (None in BASIC/disabled)."""
        return self._hot_path_accumulator

    @property
    def detailed_accumulator(self) -> WorkerHotPathAccumulator | None:
        """Returns accumulator only for DETAILED (None in BASIC/STANDARD/disabled)."""
        return self._detailed_accumulator

    @property
    def metric_sinks(self) -> tuple[MetricSink, ...]:
        return self._bus.metric_sinks

    @property
    def event_sinks(self) -> tuple[EventSink, ...]:
        return self._bus.event_sinks

    @property
    def dropped_records(self) -> int:
        acc_dropped = self._accumulator.dropped_records if self._accumulator else 0
        return acc_dropped + self._bus.dropped_records

    @property
    def export_errors(self) -> int:
        return self._bus.export_errors

    def start(self) -> None:
        self._bus.start()

    def start_sampling(
        self,
        interval: float,
        read_state: Callable[[], WorkerSample],
        fail: Callable[[Exception], None],
    ) -> None:
        self._bus.sample_periodically(interval, lambda: self.sample(read_state), fail)

    async def sample(self, read_state: Callable[[], WorkerSample]) -> None:
        if self._accumulator is None:
            return
        state = read_state()
        delta = state.drain(self._accumulator)
        self.latest_digest = await asyncio.to_thread(self._publish, state, delta)

    async def stop(self, read_state: Callable[[], WorkerSample] | None = None) -> None:
        await self._bus.stop(
            None if read_state is None else lambda: self.sample(read_state)
        )

    @property
    def exports_batches(self) -> bool:
        return self._bus.exports_batches

    def close_sinks(self) -> None:
        self._bus.close_sinks()

    def record_lifecycle_event(
        self,
        *,
        kind: LifecycleEventKind,
        severity: str,
        message: str,
        spmd_id: str | None = None,
        rank: int | None = None,
        details: dict[str, Any] | None = None,
        dispatch_record_type: str | None = None,
    ) -> LifecycleEventRecord:
        return self._bus.record_lifecycle_event(
            kind=kind,
            severity=severity,
            message=message,
            spmd_id=spmd_id,
            rank=rank,
            details=details,
            dispatch_record_type=dispatch_record_type,
        )

    def get_events(
        self, *, limit: int = 100, kind: str | LifecycleEventKind | None = None
    ) -> tuple[LifecycleEventRecord, ...]:
        return self._bus.get_events(limit=limit, kind=kind)

    def user_handle(self, op_name: str, step: int | None) -> UserMetricsHandle | None:
        if not self._enabled or self._accumulator is None:
            return None
        return UserMetricsHandle(
            accumulator=self._accumulator,
            spmd_id=self._spmd_id,
            op_name=op_name,
            rank=self._rank,
            step=step,
        )

    def collect_heartbeat_digest(self, **state: Any) -> WorkerTelemetryDigest | None:
        if self._accumulator is None:
            return None
        sample = WorkerSample(**state)
        return self._publish(sample, sample.drain(self._accumulator))

    def _publish(
        self, sample: WorkerSample, delta: AccumulatorDelta
    ) -> WorkerTelemetryDigest:
        completed_steps_total = sample.completed_steps_total
        now_mono = time.monotonic()
        elapsed = max(1e-6, now_mono - self._last_digest_ts)
        step_delta = max(0, completed_steps_total - self._last_completed_steps)
        step_rate_hz = step_delta / elapsed
        self._last_digest_ts = now_mono
        self._last_completed_steps = completed_steps_total

        self._bytes_sent_total += delta.transport.bytes_sent
        resources = collect_process_resources(sample.backend)

        self._emit_delta_metrics(
            delta=delta,
            execution_queue_depth=sample.execution_queue_depth,
        )

        digest = WorkerTelemetryDigest(
            rank=self._rank,
            timestamp=time.time(),
            step_rate_hz=step_rate_hz,
            completed_steps_total=completed_steps_total,
            execution_queue_depth=sample.execution_queue_depth,
            pending_plan_tasks=sample.pending_plan_tasks,
            pending_send_tasks=sample.pending_send_tasks,
            pending_input_prepare_tasks=sample.pending_input_prepare_tasks,
            pending_credit_steps=sample.pending_credit_steps,
            pending_phase_order_steps=sample.pending_phase_order_steps,
            pending_async_lag_steps=sample.pending_async_lag_steps,
            phase_timings=delta.phase_timings,
            assembly=delta.assembly,
            transport=delta.transport,
            bytes_sent_total=self._bytes_sent_total,
            resources=resources,
            user_scalars=delta.heartbeat_user_scalars,
            monitor_dropped_records=self.dropped_records,
            monitor_export_errors=self.export_errors,
        )

        if self._bus.exports_batches:
            self._bus.enqueue_record(
                TelemetryRecord(
                    record_type="worker_digest",
                    timestamp=digest.timestamp,
                    source=self._source,
                    spmd_id=self._spmd_id,
                    rank=self._rank,
                    payload=asdict(digest),
                )
            )
        return digest

    def _emit_delta_metrics(
        self, *, delta: AccumulatorDelta, execution_queue_depth: int
    ) -> None:
        if not self._bus.has_metric_sinks:
            return
        samples: list[MetricSample] = []
        spmd_tag = ("spmd_id", self._spmd_id)
        rank_tags = (spmd_tag, ("rank", self._rank_str))
        is_rank_mode = self._config.granularity is MetricGranularity.RANK

        asm = delta.assembly
        if asm.direct_placement_contiguous_hits > 0:
            samples.append(
                Metrics.WORKER_DP_HITS.sample(
                    asm.direct_placement_contiguous_hits,
                    spmd_tag,
                    ("sink_kind", "contiguous"),
                )
            )
        if asm.direct_placement_indexed_hits > 0:
            samples.append(
                Metrics.WORKER_DP_HITS.sample(
                    asm.direct_placement_indexed_hits,
                    spmd_tag,
                    ("sink_kind", "indexed"),
                )
            )
        for reason, count in delta.fallback_reasons.items():
            if count > 0:
                samples.append(
                    Metrics.WORKER_DP_FALLBACKS.sample(
                        count, spmd_tag, ("reason", reason)
                    )
                )

        tr = delta.transport
        if tr.frames_sent > 0:
            samples.append(
                Metrics.TRANSPORT_FRAMES.sample(
                    tr.frames_sent, spmd_tag, ("direction", "send")
                )
            )
        if tr.frames_received > 0:
            samples.append(
                Metrics.TRANSPORT_FRAMES.sample(
                    tr.frames_received, spmd_tag, ("direction", "recv")
                )
            )
        if tr.batches_sent > 0:
            samples.append(Metrics.TRANSPORT_BATCHES.sample(tr.batches_sent, spmd_tag))
        if tr.bytes_sent > 0:
            samples.append(
                Metrics.TRANSPORT_BYTES.sample(
                    tr.bytes_sent, spmd_tag, ("direction", "send")
                )
            )
        if tr.bytes_received > 0:
            samples.append(
                Metrics.TRANSPORT_BYTES.sample(
                    tr.bytes_received, spmd_tag, ("direction", "recv")
                )
            )
        if tr.delivery_latency_count > 0:
            samples.append(
                Metrics.TRANSPORT_DELIVERY_MS.sample(
                    tr.delivery_latency_sum_ms / tr.delivery_latency_count, spmd_tag
                )
            )
        if tr.queue_wait_count > 0:
            samples.append(
                Metrics.TRANSPORT_QUEUE_WAIT_MS.sample(
                    tr.queue_wait_sum_ms / tr.queue_wait_count, spmd_tag
                )
            )

        if self._config.level is MonitorLevel.DETAILED:
            if tr.rdt_direct_hits > 0:
                samples.append(
                    Metrics.TRANSPORT_RDT_DIRECT_HITS.sample(
                        tr.rdt_direct_hits, spmd_tag, ("mode", "direct")
                    )
                )
            if tr.rdt_inline_fallbacks > 0:
                samples.append(
                    Metrics.TRANSPORT_RDT_DIRECT_HITS.sample(
                        tr.rdt_inline_fallbacks, spmd_tag, ("mode", "inline")
                    )
                )
            if tr.rdt_wait_freed_ms > 0.0:
                samples.append(
                    Metrics.TRANSPORT_RDT_WAIT_FREED_MS.sample(
                        tr.rdt_wait_freed_ms, spmd_tag
                    )
                )
            if tr.plasma_offload_bytes > 0:
                samples.append(
                    Metrics.TRANSPORT_PLASMA_BYTES.sample(
                        tr.plasma_offload_bytes, spmd_tag, ("mode", "offload")
                    )
                )
            if tr.plasma_inline_bytes > 0:
                samples.append(
                    Metrics.TRANSPORT_PLASMA_BYTES.sample(
                        tr.plasma_inline_bytes, spmd_tag, ("mode", "inline")
                    )
                )
            if tr.axon_fence_ms > 0.0:
                samples.append(
                    Metrics.TRANSPORT_AXON_FENCE_MS.sample(tr.axon_fence_ms, spmd_tag)
                )
            for outcome, val in (
                ("hit", tr.template_cache_hits),
                ("miss", tr.template_cache_misses),
                ("eviction", tr.template_cache_evictions),
            ):
                if val > 0:
                    samples.append(
                        Metrics.TRANSPORT_TEMPLATE_CACHE.sample(
                            val, spmd_tag, ("outcome", outcome)
                        )
                    )

        if is_rank_mode:
            pt = delta.phase_timings
            if pt.step_count > 0:
                samples.append(
                    Metrics.WORKER_STEP_DURATION_MS.sample(pt.mean_step_ms, *rank_tags)
                )
                for phase_name, phase_sum in (
                    ("wait_inputs", pt.wait_inputs_sum_ms),
                    ("call_user", pt.call_user_sum_ms),
                    ("commit", pt.commit_sum_ms),
                    ("send_output", pt.send_output_sum_ms),
                    ("await_send", pt.await_send_sum_ms),
                ):
                    samples.append(
                        Metrics.WORKER_PHASE_DURATION_MS.sample(
                            phase_sum / pt.step_count, *rank_tags, ("phase", phase_name)
                        )
                    )
            samples.append(
                Metrics.WORKER_QUEUE_DEPTH.sample(execution_queue_depth, *rank_tags)
            )
            samples.append(
                Metrics.WORKER_MAILBOX_ACTIVE_BARRIERS.sample(
                    asm.mailbox_active_barriers, *rank_tags
                )
            )
            samples.append(
                Metrics.WORKER_COHERENCE_INFLIGHT_PUBS.sample(
                    asm.coherence_inflight_publications, *rank_tags
                )
            )
            samples.append(
                Metrics.WORKER_COHERENCE_ACTIVE_LEASES.sample(
                    asm.coherence_active_leases, *rank_tags
                )
            )
            if asm.ragged_valid_rows > 0:
                samples.append(
                    Metrics.WORKER_RAGGED_PADDING_RATIO.sample(
                        asm.ragged_padded_rows / asm.ragged_valid_rows, *rank_tags
                    )
                )

        for (op_name, metric_name), val in delta.user_gauges.items():
            samples.append(
                Metrics.USER_GAUGE.sample(
                    val, spmd_tag, ("op_name", op_name), ("metric_name", metric_name)
                )
            )
        for (op_name, metric_name), val in delta.user_counters.items():
            if val > 0:
                samples.append(
                    Metrics.USER_COUNTER.sample(
                        val,
                        spmd_tag,
                        ("op_name", op_name),
                        ("metric_name", metric_name),
                    )
                )
        self._bus.append_self_health_samples(
            samples, extra_dropped_delta=delta.dropped_records_delta
        )
        self._bus.emit_metrics(samples)
        for (op_name, metric_name), values in delta.user_observations.items():
            tags = (spmd_tag, ("op_name", op_name), ("metric_name", metric_name))
            self._bus.emit_metrics(
                [Metrics.USER_HISTOGRAM.sample(value, *tags) for value in values]
            )


__all__ = ["WorkerMonitorRuntime"]
