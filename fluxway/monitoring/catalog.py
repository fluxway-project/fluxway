"""Single-source-of-truth metric catalog with strict cardinality guardrails."""

from __future__ import annotations

from collections.abc import Mapping

from fluxway.monitoring.contracts import MetricKind, MetricSpec

# Unbounded identifiers must NEVER appear as Prometheus/Ray metric tag_keys.
FORBIDDEN_TAG_KEYS: frozenset[str] = frozenset(
    {"step", "checkpoint_id", "actor_id", "pid", "worker_id"}
)

_LATENCY_MS_BOUNDARIES: tuple[float, ...] = (
    0.1,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    25.0,
    50.0,
    100.0,
    250.0,
    500.0,
    1000.0,
    5000.0,
)

_USER_HISTOGRAM_BOUNDARIES: tuple[float, ...] = (
    0.001,
    0.01,
    0.1,
    0.5,
    1.0,
    5.0,
    10.0,
    50.0,
    100.0,
    500.0,
    1000.0,
    10000.0,
)


class Metrics:
    """Typed SSOT namespace of every Fluxway monitoring MetricSpec."""

    # --- Control Plane ---
    CONTROLLER_STATE = MetricSpec(
        name="fluxway_controller_state",
        kind=MetricKind.GAUGE,
        description="Current Controller FSM state indicator (1 for active state tag).",
        tag_keys=("state",),
    )
    SPMD_HEALTHY_WORKERS = MetricSpec(
        name="fluxway_spmd_healthy_workers",
        kind=MetricKind.GAUGE,
        description="Number of healthy workers reported by an SPMD coordinator.",
        tag_keys=("spmd_id",),
    )
    SPMD_TOTAL_WORKERS = MetricSpec(
        name="fluxway_spmd_total_workers",
        kind=MetricKind.GAUGE,
        description="Total configured workers in an SPMD mesh.",
        tag_keys=("spmd_id",),
    )
    SPMD_COMPLETED_STEP = MetricSpec(
        name="fluxway_spmd_completed_step",
        kind=MetricKind.GAUGE,
        description="Global completed step watermark per SPMD operator.",
        tag_keys=("spmd_id", "op_name"),
    )
    SPMD_STEP_RATE_HZ = MetricSpec(
        name="fluxway_spmd_step_rate_hz",
        kind=MetricKind.GAUGE,
        description="Aggregate step throughput in steps/sec for an SPMD mesh.",
        tag_keys=("spmd_id",),
        unit="Hz",
    )
    CREDIT_MARGIN_STEPS = MetricSpec(
        name="fluxway_credit_margin_steps",
        kind=MetricKind.GAUGE,
        description="Remaining credit margin (allowed_step - upstream_step) per edge.",
        tag_keys=("edge_id",),
        unit="steps",
    )
    SPMD_PAUSED = MetricSpec(
        name="fluxway_spmd_paused",
        kind=MetricKind.GAUGE,
        description="1 if the SPMD source is paused due to backpressure, else 0.",
        tag_keys=("spmd_id",),
    )
    SOURCE_INFLIGHT_LEASES = MetricSpec(
        name="fluxway_source_inflight_leases",
        kind=MetricKind.GAUGE,
        description="Unacknowledged logical work leases in LogicalWorkLedger.",
        tag_keys=(),
    )
    SOURCE_DESCRIPTOR_BYTES = MetricSpec(
        name="fluxway_source_descriptor_bytes",
        kind=MetricKind.GAUGE,
        description="Buffered source planning descriptor bytes in LogicalWorkLedger.",
        tag_keys=(),
        unit="bytes",
    )
    CHECKPOINT_DURATION_MS = MetricSpec(
        name="fluxway_checkpoint_duration_ms",
        kind=MetricKind.HISTOGRAM,
        description="Distributed 2PC checkpoint phase duration in milliseconds.",
        tag_keys=("phase",),
        unit="ms",
        boundaries=_LATENCY_MS_BOUNDARIES,
    )
    CHECKPOINT_OUTCOMES = MetricSpec(
        name="fluxway_checkpoint_outcomes_total",
        kind=MetricKind.COUNTER,
        description="Total checkpoint transactions by outcome (saved/failed/restored).",
        tag_keys=("outcome",),
    )

    # --- Coordinator / SPMD Coordination ---
    SPMD_RANK_STEP_SKEW = MetricSpec(
        name="fluxway_spmd_rank_step_skew",
        kind=MetricKind.GAUGE,
        description="Current max(step) - min(step) across ranks for an SPMD operator.",
        tag_keys=("spmd_id", "op_name"),
        unit="steps",
    )
    SPMD_LOCKED_WORKERS = MetricSpec(
        name="fluxway_spmd_locked_workers",
        kind=MetricKind.GAUGE,
        description="Number of workers blocked by rank skew or operator lock.",
        tag_keys=("spmd_id",),
    )
    SPMD_WAIT_STATE_WORKERS = MetricSpec(
        name="fluxway_spmd_wait_state_workers",
        kind=MetricKind.GAUGE,
        description="Worker count per ExecutionWaitState within an SPMD mesh.",
        tag_keys=("spmd_id", "wait_state"),
    )
    SPMD_MAX_PROGRESS_AGE_S = MetricSpec(
        name="fluxway_spmd_max_progress_age_s",
        kind=MetricKind.GAUGE,
        description="Maximum committed progress age in seconds across ranks.",
        tag_keys=("spmd_id",),
        unit="s",
    )
    SPMD_STEP_DURATION_MS = MetricSpec(
        name="fluxway_spmd_step_duration_ms",
        kind=MetricKind.GAUGE,
        description="Aggregated step duration statistic (mean/p95/max) in milliseconds.",
        tag_keys=("spmd_id", "stat"),
        unit="ms",
    )
    SPMD_DP_HIT_RATIO = MetricSpec(
        name="fluxway_spmd_direct_placement_hit_ratio",
        kind=MetricKind.GAUGE,
        description="Fraction of eligible shards absorbed via receiver direct placement.",
        tag_keys=("spmd_id",),
    )
    SPMD_MAX_DEVICE_MEMORY_BYTES = MetricSpec(
        name="fluxway_spmd_max_device_memory_bytes",
        kind=MetricKind.GAUGE,
        description="Maximum framework allocator allocated bytes across ranks.",
        tag_keys=("spmd_id",),
        unit="bytes",
    )
    SPMD_MAX_RSS_BYTES = MetricSpec(
        name="fluxway_spmd_max_rss_bytes",
        kind=MetricKind.GAUGE,
        description="Maximum process resident set size across ranks.",
        tag_keys=("spmd_id",),
        unit="bytes",
    )
    SPMD_ANOMALIES_ACTIVE = MetricSpec(
        name="fluxway_spmd_anomalies_active",
        kind=MetricKind.GAUGE,
        description="Current number of active anomalies per SPMD.",
        tag_keys=("spmd_id",),
    )
    SPMD_ANOMALIES_TOTAL = MetricSpec(
        name="fluxway_spmd_anomalies_total",
        kind=MetricKind.COUNTER,
        description="Cumulative anomalies detected by rule and severity.",
        tag_keys=("spmd_id", "rule_id", "severity"),
    )

    # --- Worker Execution, Assembly, Coherence & Transport ---
    WORKER_STEP_DURATION_MS = MetricSpec(
        name="fluxway_worker_step_duration_ms",
        kind=MetricKind.HISTOGRAM,
        description="Per-step duration in milliseconds (emitted in RANK granularity).",
        tag_keys=("spmd_id", "rank"),
        unit="ms",
        boundaries=_LATENCY_MS_BOUNDARIES,
    )
    WORKER_PHASE_DURATION_MS = MetricSpec(
        name="fluxway_worker_phase_duration_ms",
        kind=MetricKind.GAUGE,
        description="Mean micro-step phase duration in milliseconds.",
        tag_keys=("spmd_id", "rank", "phase"),
        unit="ms",
    )
    WORKER_QUEUE_DEPTH = MetricSpec(
        name="fluxway_worker_queue_depth",
        kind=MetricKind.GAUGE,
        description="Worker execution queue depth.",
        tag_keys=("spmd_id", "rank"),
    )
    WORKER_DP_HITS = MetricSpec(
        name="fluxway_worker_direct_placement_hits_total",
        kind=MetricKind.COUNTER,
        description="Total shards absorbed via direct placement sink.",
        tag_keys=("spmd_id", "sink_kind"),
    )
    WORKER_DP_FALLBACKS = MetricSpec(
        name="fluxway_worker_direct_placement_fallbacks_total",
        kind=MetricKind.COUNTER,
        description="Total direct placement fallbacks to buffered mailbox assembly.",
        tag_keys=("spmd_id", "reason"),
    )
    WORKER_MAILBOX_ACTIVE_BARRIERS = MetricSpec(
        name="fluxway_worker_mailbox_active_barriers",
        kind=MetricKind.GAUGE,
        description="Active pending OperatorInputBarrier count in WorkerMailbox.",
        tag_keys=("spmd_id", "rank"),
    )
    WORKER_COHERENCE_INFLIGHT_PUBS = MetricSpec(
        name="fluxway_worker_coherence_inflight_publications",
        kind=MetricKind.GAUGE,
        description="In-flight MESI coherence publications awaiting retirement.",
        tag_keys=("spmd_id", "rank"),
    )
    WORKER_COHERENCE_ACTIVE_LEASES = MetricSpec(
        name="fluxway_worker_coherence_active_leases",
        kind=MetricKind.GAUGE,
        description="Active MESI coherence consumer leases.",
        tag_keys=("spmd_id", "rank"),
    )
    WORKER_RAGGED_PADDING_RATIO = MetricSpec(
        name="fluxway_worker_ragged_padding_ratio",
        kind=MetricKind.GAUGE,
        description="Ragged/sparse power-of-2 padding amplification ratio (padded / valid).",
        tag_keys=("spmd_id", "rank"),
    )
    TRANSPORT_FRAMES = MetricSpec(
        name="fluxway_transport_frames_total",
        kind=MetricKind.COUNTER,
        description="Total transport frames sent or received.",
        tag_keys=("spmd_id", "direction"),
    )
    TRANSPORT_BATCHES = MetricSpec(
        name="fluxway_transport_batches_total",
        kind=MetricKind.COUNTER,
        description="Total transport frame batches flushed.",
        tag_keys=("spmd_id",),
    )
    TRANSPORT_BYTES = MetricSpec(
        name="fluxway_transport_bytes_total",
        kind=MetricKind.COUNTER,
        description="Total transport payload bytes sent or received.",
        tag_keys=("spmd_id", "direction"),
        unit="bytes",
    )
    TRANSPORT_DELIVERY_MS = MetricSpec(
        name="fluxway_transport_delivery_ms",
        kind=MetricKind.HISTOGRAM,
        description="Transport batch delivery latency in milliseconds.",
        tag_keys=("spmd_id",),
        unit="ms",
        boundaries=_LATENCY_MS_BOUNDARIES,
    )
    TRANSPORT_QUEUE_WAIT_MS = MetricSpec(
        name="fluxway_transport_queue_wait_ms",
        kind=MetricKind.GAUGE,
        description="Mean batch queue wait latency in milliseconds.",
        tag_keys=("spmd_id",),
        unit="ms",
    )
    TRANSPORT_RDT_DIRECT_HITS = MetricSpec(
        name="fluxway_transport_rdt_direct_hits_total",
        kind=MetricKind.COUNTER,
        description="Ray RDT direct transfer hits vs inline fallbacks.",
        tag_keys=("spmd_id", "mode"),
    )
    TRANSPORT_RDT_WAIT_FREED_MS = MetricSpec(
        name="fluxway_transport_rdt_wait_freed_ms",
        kind=MetricKind.GAUGE,
        description="Cumulative Ray RDT producer retention wait time in ms per flush.",
        tag_keys=("spmd_id",),
        unit="ms",
    )
    TRANSPORT_PLASMA_BYTES = MetricSpec(
        name="fluxway_transport_plasma_bytes_total",
        kind=MetricKind.COUNTER,
        description="Ray Plasma offload vs inline payload bytes.",
        tag_keys=("spmd_id", "mode"),
        unit="bytes",
    )
    TRANSPORT_AXON_FENCE_MS = MetricSpec(
        name="fluxway_transport_axon_fence_ms",
        kind=MetricKind.GAUGE,
        description="Cumulative Axon CUDA fence wait time in ms per flush.",
        tag_keys=("spmd_id",),
        unit="ms",
    )
    TRANSPORT_TEMPLATE_CACHE = MetricSpec(
        name="fluxway_transport_template_cache_total",
        kind=MetricKind.COUNTER,
        description="TransportFrameTemplateCache hits, misses, and evictions.",
        tag_keys=("spmd_id", "outcome"),
    )

    # --- User Custom Metrics (fw.metrics) ---
    USER_GAUGE = MetricSpec(
        name="fluxway_user_gauge",
        kind=MetricKind.GAUGE,
        description="User-defined gauge metric recorded via fluxway.metrics.record().",
        tag_keys=("spmd_id", "op_name", "metric_name"),
    )
    USER_COUNTER = MetricSpec(
        name="fluxway_user_counter_total",
        kind=MetricKind.COUNTER,
        description="User-defined counter metric recorded via fluxway.metrics.inc().",
        tag_keys=("spmd_id", "op_name", "metric_name"),
    )
    USER_HISTOGRAM = MetricSpec(
        name="fluxway_user_histogram",
        kind=MetricKind.HISTOGRAM,
        description="User-defined histogram metric recorded via fluxway.metrics.observe().",
        tag_keys=("spmd_id", "op_name", "metric_name"),
        boundaries=_USER_HISTOGRAM_BOUNDARIES,
    )

    # --- Monitor Self-Health (Never Silent Drops) ---
    MONITOR_DROPPED_RECORDS = MetricSpec(
        name="fluxway_monitor_dropped_records_total",
        kind=MetricKind.COUNTER,
        description="Total telemetry records or user metrics dropped on overflow.",
        tag_keys=("source", "reason"),
    )
    MONITOR_EXPORT_ERRORS = MetricSpec(
        name="fluxway_monitor_export_errors_total",
        kind=MetricKind.COUNTER,
        description="Total runtime exporter or anomaly-hook errors observed.",
        tag_keys=("source", "sink"),
    )
    MONITOR_QUEUE_DEPTH = MetricSpec(
        name="fluxway_monitor_queue_depth",
        kind=MetricKind.GAUGE,
        description="Current depth of the AsyncBatchDispatcher bounded queue.",
        tag_keys=("source",),
    )


def _build_catalog() -> dict[str, MetricSpec]:
    catalog: dict[str, MetricSpec] = {}
    for value in vars(Metrics).values():
        if not isinstance(value, MetricSpec):
            continue
        if value.name in catalog:
            raise ValueError(f"Duplicate metric spec name: {value.name!r}.")
        bad_tags = FORBIDDEN_TAG_KEYS.intersection(value.tag_keys)
        if bad_tags:
            raise ValueError(
                f"Metric {value.name!r} uses forbidden unbounded tag keys: {sorted(bad_tags)!r}."
            )
        if value.kind is MetricKind.HISTOGRAM and not value.boundaries:
            raise ValueError(
                f"Histogram metric {value.name!r} must declare non-empty boundaries."
            )
        catalog[value.name] = value
    return catalog


METRIC_SPECS: Mapping[str, MetricSpec] = _build_catalog()


def get_metric_spec(name: str) -> MetricSpec:
    """Return the SSOT MetricSpec for *name* or raise KeyError."""
    try:
        return METRIC_SPECS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown Fluxway metric spec: {name!r}.") from exc


__all__ = [
    "FORBIDDEN_TAG_KEYS",
    "METRIC_SPECS",
    "Metrics",
    "get_metric_spec",
]
