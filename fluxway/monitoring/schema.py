"""Immutable monitoring schemas, enums, validators, and domain errors (Layer 0)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum
import math
from typing import Any, Literal

from fluxway.common.tensor.backend.base import DeviceMemoryStats

LOG_THROTTLE_S: float = 10.0


def normalize_enum_str(value: Any, *, default: str = "unknown") -> str:
    """Return an Enum's string value or coerce a non-None object to str."""
    if value is None:
        return default
    if hasattr(value, "value"):
        return str(value.value)
    return str(value)


def normalize_event_severity(severity: str) -> Literal["error", "warning", "info"]:
    """Map arbitrary event severity strings into the canonical 3-level log/event scale."""
    normalized = severity.lower()
    if normalized in ("critical", "error"):
        return "error"
    if normalized == "warning":
        return "warning"
    return "info"


class MonitorConfigError(ValueError):
    """Raised on invalid monitoring configuration or startup setup."""


class MonitorOverflowError(RuntimeError):
    """Raised under OverflowPolicy.FAIL_FAST when a bounded monitor buffer overflows."""


class MonitorExportError(RuntimeError):
    """Raised under OverflowPolicy.FAIL_FAST when an exporter fails to emit a batch."""


class MonitorLevel(StrEnum):
    """Runtime instrumentation level controlling hot-path collection depth."""

    BASIC = "basic"
    STANDARD = "standard"
    DETAILED = "detailed"


class MetricGranularity(StrEnum):
    """Cardinality granularity for Prometheus / Ray time-series export."""

    SPMD = "spmd"
    RANK = "rank"


class OverflowPolicy(StrEnum):
    """Explicit runtime policy for queue overflow or transient exporter failure."""

    DROP_OLDEST = "drop_oldest"
    FAIL_FAST = "fail_fast"


class ExportScope(StrEnum):
    """Which actor tier instantiates a batch telemetry exporter."""

    AGGREGATED = "aggregated"
    ALL_ACTORS = "all_actors"


class AnomalySeverity(StrEnum):
    """Severity classification for detected runtime anomalies."""

    WARNING = "warning"
    CRITICAL = "critical"


class LifecycleEventKind(StrEnum):
    """Structured event kinds recorded in Controller's bounded lifecycle ring."""

    ACTOR_EXIT = "actor_exit"
    SYSTEM_SIGNAL = "system_signal"
    HEARTBEAT_TIMEOUT = "heartbeat_timeout_s"
    WORKER_FAILURE = "worker_failure"
    COORDINATOR_ERROR = "coordinator_error"
    CHECKPOINT_SAVED = "checkpoint_saved"
    CHECKPOINT_FAILED = "checkpoint_failed"
    CHECKPOINT_RESTORED = "checkpoint_restored"
    STATE_TRANSITION = "state_transition"
    RAY_CLUSTER_EVENT = "ray_cluster_event"
    ANOMALY = "anomaly"


# --- SSOT Configuration Validation Primitives ---


def validate_queue_options(
    capacity: int,
    batch_max_records: int,
    flush_interval_s: float,
    overflow_policy: OverflowPolicy,
) -> None:
    require_positive_int(capacity, "queue_capacity")
    require_positive_int(batch_max_records, "batch_max_records")
    require_positive_finite(flush_interval_s, "batch_flush_interval_s")
    if not isinstance(overflow_policy, OverflowPolicy):
        raise MonitorConfigError(
            f"overflow_policy must be OverflowPolicy, got {overflow_policy!r}."
        )


def require_positive_finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0.0
    ):
        raise MonitorConfigError(
            f"{name} must be a positive finite number, got {value!r}."
        )
    return float(value)


def require_non_negative_finite(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0.0
    ):
        raise MonitorConfigError(
            f"{name} must be a non-negative finite number, got {value!r}."
        )
    return float(value)


def require_unit_ratio(value: float, name: str) -> float:
    val = require_positive_finite(value, name)
    if val > 1.0:
        raise MonitorConfigError(f"{name} must be in (0.0, 1.0], got {value!r}.")
    return val


def require_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise MonitorConfigError(f"{name} must be a positive integer, got {value!r}.")
    return value


def require_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MonitorConfigError(
            f"{name} must be a non-negative integer, got {value!r}."
        )
    return value


def require_non_empty_str(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise MonitorConfigError(f"{name} must be a non-empty string, got {value!r}.")
    return value.strip()


def require_str_tuple(value: tuple[str, ...], name: str) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise MonitorConfigError(
            f"{name} must be a tuple of strings, got {type(value).__name__}."
        )
    return tuple(require_non_empty_str(item, f"{name} entry") for item in value)


@dataclass(frozen=True, slots=True)
class AnomalyThresholds:
    """Thresholds and deduplication cooldown for built-in AnomalyEngine rules."""

    worker_stall_s: float = 60.0
    critical_stall_multiplier: float = 2.0
    straggler_ratio: float = 2.5
    straggler_min_steps: int = 5
    memory_pressure_ratio: float = 0.90
    critical_memory_ratio: float = 0.97
    rss_pressure_bytes: int | None = None
    fallback_spike_ratio: float = 0.25
    fallback_min_samples: int = 20
    backpressure_worker_ratio: float = 0.50
    heartbeat_degraded_ratio: float = 0.50
    critical_heartbeat_ratio: float = 0.85
    cooldown_s: float = 30.0

    def __post_init__(self) -> None:
        require_positive_finite(self.worker_stall_s, "AnomalyThresholds.worker_stall_s")
        stall_mult = require_positive_finite(
            self.critical_stall_multiplier,
            "AnomalyThresholds.critical_stall_multiplier",
        )
        if stall_mult < 1.0:
            raise MonitorConfigError(
                f"AnomalyThresholds.critical_stall_multiplier must be >= 1.0, got {stall_mult!r}."
            )
        ratio = require_positive_finite(
            self.straggler_ratio, "AnomalyThresholds.straggler_ratio"
        )
        if ratio <= 1.0:
            raise MonitorConfigError(
                f"AnomalyThresholds.straggler_ratio must be > 1.0, got {ratio!r}."
            )
        require_positive_int(
            self.straggler_min_steps, "AnomalyThresholds.straggler_min_steps"
        )
        mem_warn = require_unit_ratio(
            self.memory_pressure_ratio, "AnomalyThresholds.memory_pressure_ratio"
        )
        mem_crit = require_unit_ratio(
            self.critical_memory_ratio, "AnomalyThresholds.critical_memory_ratio"
        )
        if mem_crit < mem_warn:
            raise MonitorConfigError(
                "AnomalyThresholds.critical_memory_ratio must be >= memory_pressure_ratio."
            )
        if self.rss_pressure_bytes is not None:
            require_positive_int(
                self.rss_pressure_bytes, "AnomalyThresholds.rss_pressure_bytes"
            )
        require_unit_ratio(
            self.fallback_spike_ratio, "AnomalyThresholds.fallback_spike_ratio"
        )
        require_positive_int(
            self.fallback_min_samples, "AnomalyThresholds.fallback_min_samples"
        )
        require_unit_ratio(
            self.backpressure_worker_ratio,
            "AnomalyThresholds.backpressure_worker_ratio",
        )
        hb_warn = require_unit_ratio(
            self.heartbeat_degraded_ratio,
            "AnomalyThresholds.heartbeat_degraded_ratio",
        )
        hb_crit = require_unit_ratio(
            self.critical_heartbeat_ratio,
            "AnomalyThresholds.critical_heartbeat_ratio",
        )
        if hb_crit < hb_warn:
            raise MonitorConfigError(
                "AnomalyThresholds.critical_heartbeat_ratio must be >= heartbeat_degraded_ratio."
            )
        require_non_negative_finite(self.cooldown_s, "AnomalyThresholds.cooldown_s")


@dataclass(frozen=True, slots=True)
class ProcessResourceStats:
    """Lightweight process-level resource snapshot (zero subprocesses, zero CUDA sync)."""

    rss_bytes: int = 0
    open_fds: int = 0
    gc_collections: tuple[int, int, int] = (0, 0, 0)
    device_memory: DeviceMemoryStats | None = None


@dataclass(frozen=True, slots=True)
class PhaseTimingsDigest:
    """Delta 5-phase micro-step timing summary for one heartbeat interval."""

    step_count: int = 0
    step_duration_sum_ms: float = 0.0
    step_duration_max_ms: float = 0.0
    wait_inputs_sum_ms: float = 0.0
    call_user_sum_ms: float = 0.0
    commit_sum_ms: float = 0.0
    send_output_sum_ms: float = 0.0
    await_send_sum_ms: float = 0.0

    @property
    def mean_step_ms(self) -> float:
        return (
            self.step_duration_sum_ms / self.step_count if self.step_count > 0 else 0.0
        )


@dataclass(frozen=True, slots=True)
class AssemblyMetricsDigest:
    """Delta assembly, direct-placement, mailbox, ragged, and coherence digest."""

    direct_placement_hits: int = 0
    direct_placement_contiguous_hits: int = 0
    direct_placement_indexed_hits: int = 0
    direct_placement_fallbacks: int = 0
    direct_placement_absorbed_rows: int = 0
    active_sinks: int = 0
    mailbox_active_barriers: int = 0
    mailbox_buffered_shards: int = 0
    ragged_valid_rows: int = 0
    ragged_padded_rows: int = 0
    coherence_inflight_publications: int = 0
    coherence_active_leases: int = 0


@dataclass(frozen=True, slots=True)
class TransportMetricsDigest:
    """Delta data-plane transport digest across local, axon, ray plasma, and ray_rdt."""

    frames_sent: int = 0
    batches_sent: int = 0
    bytes_sent: int = 0
    frames_received: int = 0
    bytes_received: int = 0
    delivery_latency_sum_ms: float = 0.0
    delivery_latency_max_ms: float = 0.0
    delivery_latency_count: int = 0
    queue_wait_sum_ms: float = 0.0
    queue_wait_count: int = 0
    batch_queue_depth: int = 0
    rdt_direct_hits: int = 0
    rdt_inline_fallbacks: int = 0
    rdt_wait_freed_ms: float = 0.0
    plasma_offload_bytes: int = 0
    plasma_inline_bytes: int = 0
    axon_fence_ms: float = 0.0
    template_cache_hits: int = 0
    template_cache_misses: int = 0
    template_cache_evictions: int = 0


@dataclass(frozen=True, slots=True)
class WorkerTelemetryDigest:
    """Compact bounded per-worker telemetry piggybacked on WorkerHeartbeat."""

    rank: int
    timestamp: float
    step_rate_hz: float = 0.0
    completed_steps_total: int = 0
    execution_queue_depth: int = 0
    pending_plan_tasks: int = 0
    pending_send_tasks: int = 0
    pending_input_prepare_tasks: int = 0
    pending_credit_steps: int = 0
    pending_phase_order_steps: int = 0
    pending_async_lag_steps: int = 0
    phase_timings: PhaseTimingsDigest = field(default_factory=PhaseTimingsDigest)
    assembly: AssemblyMetricsDigest = field(default_factory=AssemblyMetricsDigest)
    transport: TransportMetricsDigest = field(default_factory=TransportMetricsDigest)
    resources: ProcessResourceStats = field(default_factory=ProcessResourceStats)
    user_scalars: dict[str, float] = field(default_factory=dict)
    monitor_dropped_records: int = 0
    monitor_export_errors: int = 0
    bytes_sent_total: int = 0


@dataclass(frozen=True, slots=True)
class AnomalyRecord:
    """Structured anomaly emitted by AnomalyEngine."""

    rule_id: str
    severity: AnomalySeverity
    spmd_id: str
    message: str
    timestamp: float
    rank: int | None = None
    op_name: str | None = None
    step: int | None = None
    metric_value: float = 0.0
    threshold: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LifecycleEventRecord:
    """Structured lifecycle, fault, eviction, or checkpoint event."""

    event_id: str
    timestamp: float
    kind: LifecycleEventKind
    severity: str
    message: str
    spmd_id: str | None = None
    rank: int | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SPMDTelemetrySummary:
    """Compact bounded SPMD-level telemetry piggybacked on CoordinatorHeartbeat."""

    spmd_id: str
    timestamp: float
    worker_count: int
    reporting_workers: int
    wait_state_counts: dict[str, int] = field(default_factory=dict)
    max_committed_progress_age_s: float = 0.0
    max_rank_step_skew: int = 0
    skew_by_op: dict[str, int] = field(default_factory=dict)
    locked_worker_count: int = 0
    straggler_rank: int | None = None
    straggler_wait_state: str | None = None
    straggler_step_lag: int = 0
    step_duration_mean_ms: float = 0.0
    step_duration_p95_ms: float = 0.0
    step_duration_max_ms: float = 0.0
    step_rate_total_hz: float = 0.0
    direct_placement_hit_ratio: float | None = None
    max_device_memory_bytes: int | None = None
    max_device_memory_ratio: float | None = None
    max_rss_bytes: int = 0
    bytes_sent_delta: int = 0
    user_scalar_means: dict[str, float] = field(default_factory=dict)
    active_anomalies: tuple[AnomalyRecord, ...] = ()
    monitor_dropped_records: int = 0
    monitor_export_errors: int = 0


@dataclass(frozen=True, slots=True)
class SPMDTelemetryDetail:
    """On-demand SPMD telemetry detail optionally including per-worker digests."""

    summary: SPMDTelemetrySummary
    workers: dict[int, WorkerTelemetryDigest] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ClusterHealthSnapshot:
    """Read-only cluster health and telemetry overview served by Controller."""

    timestamp: float
    controller_state: str
    healthy: bool
    spmd_statuses: dict[str, str] = field(default_factory=dict)
    spmd_summaries: dict[str, SPMDTelemetrySummary] = field(default_factory=dict)
    step_progress: dict[str, dict[str, int]] = field(default_factory=dict)
    credit_margins: dict[str, int] = field(default_factory=dict)
    paused_spmds: tuple[str, ...] = ()
    active_anomalies: tuple[AnomalyRecord, ...] = ()
    recent_events_count: int = 0
    monitor_dropped_records: int = 0
    monitor_export_errors: int = 0


@dataclass(frozen=True, slots=True)
class TelemetryRecord:
    """Structured telemetry envelope dispatched through AsyncBatchDispatcher."""

    record_type: str
    timestamp: float
    source: str
    spmd_id: str | None = None
    rank: int | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RayClusterStateSnapshot:
    """On-demand snapshot captured via Ray State API."""

    timestamp: float
    nodes: tuple[dict[str, Any], ...] = ()
    actors: tuple[dict[str, Any], ...] = ()
    cluster_events: tuple[dict[str, Any], ...] = ()


__all__ = [
    "LOG_THROTTLE_S",
    "AnomalyRecord",
    "AnomalySeverity",
    "AnomalyThresholds",
    "AssemblyMetricsDigest",
    "ClusterHealthSnapshot",
    "DeviceMemoryStats",
    "ExportScope",
    "LifecycleEventKind",
    "LifecycleEventRecord",
    "MetricGranularity",
    "MonitorConfigError",
    "MonitorExportError",
    "MonitorLevel",
    "MonitorOverflowError",
    "OverflowPolicy",
    "PhaseTimingsDigest",
    "ProcessResourceStats",
    "RayClusterStateSnapshot",
    "SPMDTelemetryDetail",
    "SPMDTelemetrySummary",
    "TelemetryRecord",
    "TransportMetricsDigest",
    "WorkerTelemetryDigest",
    "normalize_enum_str",
    "normalize_event_severity",
    "require_non_empty_str",
    "require_non_negative_finite",
    "require_non_negative_int",
    "require_positive_finite",
    "require_positive_int",
    "require_str_tuple",
    "require_unit_ratio",
]
