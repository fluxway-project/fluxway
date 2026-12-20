"""Built-in OCP anomaly detection rules (SSOT over ExecutionWaitState)."""

from __future__ import annotations

from statistics import median

from fluxway.common.types.configs import ExecutionWaitState, WorkerStatus
from fluxway.monitoring.contracts import AnomalyEvalContext, AnomalyRule
from fluxway.monitoring.schema import (
    AnomalyRecord,
    AnomalySeverity,
    normalize_enum_str,
)

_BACKPRESSURE_WAIT_STATES: frozenset[str] = frozenset(
    {
        ExecutionWaitState.OPERATOR_ADMISSION_WAIT.value,
        ExecutionWaitState.SOURCE_ADMISSION_WAIT.value,
        ExecutionWaitState.OUTBOUND_TRANSPORT_WAIT.value,
        ExecutionWaitState.EXECUTION_QUEUE_WAIT.value,
    }
)


class WorkerStallRule:
    """Detects workers with no committed step progress beyond worker_stall_s."""

    rule_id = "worker_stall"

    def evaluate(self, ctx: AnomalyEvalContext) -> list[AnomalyRecord]:
        threshold = ctx.thresholds.worker_stall_s
        anomalies: list[AnomalyRecord] = []
        for rank, hb in ctx.worker_heartbeats.items():
            if hb.status not in (WorkerStatus.RUNNING, WorkerStatus.BLOCKED):
                continue
            age_s = float(hb.committed_progress_age_s)
            if age_s < threshold:
                continue
            wait_str = normalize_enum_str(getattr(hb, "execution_wait_state", None))
            op_name = getattr(hb, "execution_operator", None)
            step = getattr(hb, "execution_step", None)
            severity = (
                AnomalySeverity.CRITICAL
                if age_s >= threshold * ctx.thresholds.critical_stall_multiplier
                else AnomalySeverity.WARNING
            )
            anomalies.append(
                AnomalyRecord(
                    rule_id=self.rule_id,
                    severity=severity,
                    spmd_id=ctx.spmd_id,
                    rank=rank,
                    op_name=op_name,
                    step=step,
                    message=(
                        f"Worker rank={rank} stalled for {age_s:.1f}s "
                        f"(wait_state={wait_str}, op={op_name}, step={step})."
                    ),
                    metric_value=age_s,
                    threshold=threshold,
                    timestamp=ctx.now,
                    details={"wait_state": wait_str},
                )
            )
        return anomalies


class StragglerRankRule:
    """Detects slow outlier ranks whose mean step duration exceeds median * straggler_ratio."""

    rule_id = "straggler_rank"

    def evaluate(self, ctx: AnomalyEvalContext) -> list[AnomalyRecord]:
        if len(ctx.worker_digests) < 2:
            return []
        min_steps = ctx.thresholds.straggler_min_steps
        means: dict[int, float] = {}
        for rank, digest in ctx.worker_digests.items():
            if digest.phase_timings.step_count >= min_steps:
                mean_ms = digest.phase_timings.mean_step_ms
                if mean_ms > 0.0:
                    means[rank] = mean_ms
        if len(means) < 2:
            return []
        med = float(median(means.values()))
        if med <= 0.0:
            return []
        ratio_limit = ctx.thresholds.straggler_ratio
        anomalies: list[AnomalyRecord] = []
        for rank, mean_ms in means.items():
            ratio = mean_ms / med
            if ratio >= ratio_limit:
                hb = ctx.worker_heartbeats.get(rank)
                wait_str = normalize_enum_str(
                    getattr(hb, "execution_wait_state", None) if hb else None
                )
                anomalies.append(
                    AnomalyRecord(
                        rule_id=self.rule_id,
                        severity=AnomalySeverity.WARNING,
                        spmd_id=ctx.spmd_id,
                        rank=rank,
                        message=(
                            f"Straggler rank={rank}: mean step {mean_ms:.2f}ms is "
                            f"{ratio:.2f}x median ({med:.2f}ms)."
                        ),
                        metric_value=ratio,
                        threshold=ratio_limit,
                        timestamp=ctx.now,
                        details={
                            "mean_step_ms": mean_ms,
                            "median_step_ms": med,
                            "wait_state": wait_str,
                        },
                    )
                )
        return anomalies


class RankSkewRule:
    """Detects rank step skew saturating max_rank_step_skew with locked workers."""

    rule_id = "rank_skew"

    def evaluate(self, ctx: AnomalyEvalContext) -> list[AnomalyRecord]:
        anomalies: list[AnomalyRecord] = []
        if ctx.locked_worker_count <= 0:
            return anomalies
        for op_name, skew in ctx.skew_by_op.items():
            if skew > 0 and skew >= ctx.max_rank_step_skew:
                anomalies.append(
                    AnomalyRecord(
                        rule_id=self.rule_id,
                        severity=AnomalySeverity.WARNING,
                        spmd_id=ctx.spmd_id,
                        op_name=op_name,
                        message=(
                            f"Op {op_name!r} hit rank step skew={skew} "
                            f"(limit={ctx.max_rank_step_skew}, locked_workers={ctx.locked_worker_count})."
                        ),
                        metric_value=float(skew),
                        threshold=float(ctx.max_rank_step_skew),
                        timestamp=ctx.now,
                        details={"locked_worker_count": ctx.locked_worker_count},
                    )
                )
        return anomalies


class MemoryPressureRule:
    """Detects framework GPU allocator or host RSS memory pressure."""

    rule_id = "memory_pressure"

    def evaluate(self, ctx: AnomalyEvalContext) -> list[AnomalyRecord]:
        ratio_limit = ctx.thresholds.memory_pressure_ratio
        rss_limit = ctx.thresholds.rss_pressure_bytes
        anomalies: list[AnomalyRecord] = []
        for rank, digest in ctx.worker_digests.items():
            dev_mem = digest.resources.device_memory
            if dev_mem is not None:
                ratio = dev_mem.utilization_ratio
                if ratio is not None and ratio >= ratio_limit:
                    severity = (
                        AnomalySeverity.CRITICAL
                        if ratio >= ctx.thresholds.critical_memory_ratio
                        else AnomalySeverity.WARNING
                    )
                    anomalies.append(
                        AnomalyRecord(
                            rule_id=self.rule_id,
                            severity=severity,
                            spmd_id=ctx.spmd_id,
                            rank=rank,
                            message=(
                                f"Worker rank={rank} device memory at {ratio * 100:.1f}% "
                                f"({dev_mem.allocated_bytes}/{dev_mem.limit_bytes} bytes on {dev_mem.device})."
                            ),
                            metric_value=ratio,
                            threshold=ratio_limit,
                            timestamp=ctx.now,
                            details={
                                "backend": dev_mem.backend,
                                "device": dev_mem.device,
                                "allocated_bytes": dev_mem.allocated_bytes,
                                "limit_bytes": dev_mem.limit_bytes,
                            },
                        )
                    )
            if rss_limit is not None and digest.resources.rss_bytes >= rss_limit:
                anomalies.append(
                    AnomalyRecord(
                        rule_id=self.rule_id,
                        severity=AnomalySeverity.WARNING,
                        spmd_id=ctx.spmd_id,
                        rank=rank,
                        message=(
                            f"Worker rank={rank} host RSS {digest.resources.rss_bytes} bytes "
                            f"exceeded threshold {rss_limit} bytes."
                        ),
                        metric_value=float(digest.resources.rss_bytes),
                        threshold=float(rss_limit),
                        timestamp=ctx.now,
                        details={"rss_bytes": digest.resources.rss_bytes},
                    )
                )
        return anomalies


class DirectPlacementFallbackSpikeRule:
    """Detects elevated receiver direct-placement fallback rates."""

    rule_id = "direct_placement_fallback_spike"

    def evaluate(self, ctx: AnomalyEvalContext) -> list[AnomalyRecord]:
        hits = sum(
            d.assembly.direct_placement_hits for d in ctx.worker_digests.values()
        )
        fallbacks = sum(
            d.assembly.direct_placement_fallbacks for d in ctx.worker_digests.values()
        )
        total = hits + fallbacks
        if total < ctx.thresholds.fallback_min_samples:
            return []
        ratio = fallbacks / total
        if ratio < ctx.thresholds.fallback_spike_ratio:
            return []
        return [
            AnomalyRecord(
                rule_id=self.rule_id,
                severity=AnomalySeverity.WARNING,
                spmd_id=ctx.spmd_id,
                message=(
                    f"Direct placement fallback rate {ratio * 100:.1f}% "
                    f"({fallbacks}/{total} shards)."
                ),
                metric_value=ratio,
                threshold=ctx.thresholds.fallback_spike_ratio,
                timestamp=ctx.now,
                details={"hits": hits, "fallbacks": fallbacks, "total": total},
            )
        ]


class BackpressureSaturationRule:
    """Detects SPMD meshes where most workers are blocked in backpressure wait states."""

    rule_id = "backpressure_saturation"

    def evaluate(self, ctx: AnomalyEvalContext) -> list[AnomalyRecord]:
        total = len(ctx.worker_heartbeats)
        if total == 0:
            return []
        bp_count = 0
        for hb in ctx.worker_heartbeats.values():
            if (
                normalize_enum_str(getattr(hb, "execution_wait_state", None))
                in _BACKPRESSURE_WAIT_STATES
            ):
                bp_count += 1
        ratio = bp_count / total
        if ratio < ctx.thresholds.backpressure_worker_ratio:
            return []
        return [
            AnomalyRecord(
                rule_id=self.rule_id,
                severity=AnomalySeverity.WARNING,
                spmd_id=ctx.spmd_id,
                message=(
                    f"{bp_count}/{total} workers ({ratio * 100:.0f}%) are in backpressure wait states."
                ),
                metric_value=ratio,
                threshold=ctx.thresholds.backpressure_worker_ratio,
                timestamp=ctx.now,
                details={"backpressure_workers": bp_count, "total_workers": total},
            )
        ]


class HeartbeatDegradedRule:
    """Controller-level rule warning before a coordinator hits heartbeat timeout."""

    rule_id = "heartbeat_degraded"

    def evaluate(self, ctx: AnomalyEvalContext) -> list[AnomalyRecord]:
        limit_s = ctx.heartbeat_timeout_s * ctx.thresholds.heartbeat_degraded_ratio
        if limit_s <= 0.0:
            return []
        anomalies: list[AnomalyRecord] = []
        for spmd_id, age_s in ctx.coordinator_heartbeat_ages_s.items():
            if age_s >= limit_s:
                severity = (
                    AnomalySeverity.CRITICAL
                    if age_s
                    >= ctx.heartbeat_timeout_s * ctx.thresholds.critical_heartbeat_ratio
                    else AnomalySeverity.WARNING
                )
                anomalies.append(
                    AnomalyRecord(
                        rule_id=self.rule_id,
                        severity=severity,
                        spmd_id=spmd_id,
                        message=(
                            f"Coordinator {spmd_id!r} heartbeat age {age_s:.1f}s approaching "
                            f"timeout {ctx.heartbeat_timeout_s:.1f}s."
                        ),
                        metric_value=age_s,
                        threshold=limit_s,
                        timestamp=ctx.now,
                        details={"heartbeat_timeout_s": ctx.heartbeat_timeout_s},
                    )
                )
        return anomalies


def default_coordinator_rules() -> tuple[AnomalyRule, ...]:
    return (
        WorkerStallRule(),
        StragglerRankRule(),
        RankSkewRule(),
        MemoryPressureRule(),
        DirectPlacementFallbackSpikeRule(),
        BackpressureSaturationRule(),
    )


def default_controller_rules() -> tuple[AnomalyRule, ...]:
    return (HeartbeatDegradedRule(),)


__all__ = [
    "BackpressureSaturationRule",
    "DirectPlacementFallbackSpikeRule",
    "HeartbeatDegradedRule",
    "MemoryPressureRule",
    "RankSkewRule",
    "StragglerRankRule",
    "WorkerStallRule",
    "default_controller_rules",
    "default_coordinator_rules",
]
