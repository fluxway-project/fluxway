"""Windowed hot-path scalar accumulator and bounded user-metrics store (Layer 2)."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading

from fluxway.monitoring.schema import (
    AssemblyMetricsDigest,
    MonitorLevel,
    MonitorOverflowError,
    OverflowPolicy,
    PhaseTimingsDigest,
    TransportMetricsDigest,
)


MAX_OBSERVATIONS_PER_FLUSH: int = 1024


@dataclass(frozen=True, slots=True)
class AccumulatorDelta:
    """Snapshot delta drained on heartbeat/flush cadence."""

    phase_timings: PhaseTimingsDigest
    assembly: AssemblyMetricsDigest
    transport: TransportMetricsDigest
    fallback_reasons: dict[str, int]
    user_gauges: dict[tuple[str, str], float]
    user_counters: dict[tuple[str, str], float]
    user_observations: dict[tuple[str, str], list[float]]
    heartbeat_user_scalars: dict[str, float]
    dropped_records_delta: int


class _UserMetricsStore:
    """Cohesive bounded store for operator-emitted user metrics (fw.metrics)."""

    __slots__ = (
        "_lock",
        "_overflow_policy",
        "_max_user_metrics",
        "_max_heartbeat_user_metrics",
        "_keys",
        "_gauges",
        "_counters",
        "_observations",
        "_latest_scalars",
        "_dropped_records",
        "_prev_dropped_records",
    )

    def __init__(
        self,
        *,
        overflow_policy: OverflowPolicy,
        max_user_metrics: int,
        max_heartbeat_user_metrics: int,
    ) -> None:
        self._lock = threading.Lock()
        self._overflow_policy = overflow_policy
        self._max_user_metrics = max_user_metrics
        self._max_heartbeat_user_metrics = max_heartbeat_user_metrics
        self._keys: set[tuple[str, str]] = set()
        self._gauges: dict[tuple[str, str], float] = {}
        self._counters: dict[tuple[str, str], float] = {}
        self._observations: dict[tuple[str, str], list[float]] = {}
        self._latest_scalars: OrderedDict[str, float] = OrderedDict()
        self._dropped_records = 0
        self._prev_dropped_records = 0

    @property
    def dropped_records(self) -> int:
        return self._dropped_records

    def _admit_key(self, key: tuple[str, str]) -> bool:
        if key in self._keys:
            return True
        if len(self._keys) < self._max_user_metrics:
            self._keys.add(key)
            return True
        self._dropped_records += 1
        if self._overflow_policy is OverflowPolicy.FAIL_FAST:
            raise MonitorOverflowError(
                f"User metrics cardinality limit ({self._max_user_metrics}) exceeded "
                f"for metric {key[1]!r} on op {key[0]!r}."
            )
        return False

    def record_gauge(self, op_name: str, name: str, value: float) -> None:
        with self._lock:
            key = (op_name, name)
            if not self._admit_key(key):
                return
            self._gauges[key] = value
            if self._max_heartbeat_user_metrics:
                self._latest_scalars[name] = value
                self._latest_scalars.move_to_end(name)
                if len(self._latest_scalars) > self._max_heartbeat_user_metrics:
                    self._latest_scalars.popitem(last=False)

    def record_counter(self, op_name: str, name: str, delta: float) -> None:
        with self._lock:
            key = (op_name, name)
            if not self._admit_key(key):
                return
            self._counters[key] = self._counters.get(key, 0.0) + delta

    def record_observation(self, op_name: str, name: str, value: float) -> None:
        with self._lock:
            key = (op_name, name)
            if not self._admit_key(key):
                return
            bucket = self._observations.get(key)
            if bucket is None:
                self._observations[key] = [value]
            elif len(bucket) < MAX_OBSERVATIONS_PER_FLUSH:
                bucket.append(value)
            else:
                self._dropped_records += 1
                if self._overflow_policy is OverflowPolicy.FAIL_FAST:
                    raise MonitorOverflowError(
                        f"User observation buffer limit exceeded for {name!r} on op {op_name!r}."
                    )

    def drain(
        self,
    ) -> tuple[
        dict[tuple[str, str], float],
        dict[tuple[str, str], float],
        dict[tuple[str, str], list[float]],
        dict[str, float],
        int,
    ]:
        with self._lock:
            gauges, self._gauges = self._gauges, {}
            counters, self._counters = self._counters, {}
            buckets, self._observations = self._observations, {}
            heartbeat_scalars = dict(self._latest_scalars)
            dropped_delta = self._dropped_records - self._prev_dropped_records
            self._prev_dropped_records = self._dropped_records
        return gauges, counters, buckets, heartbeat_scalars, dropped_delta


class WorkerHotPathAccumulator:
    """Single-loop phase and delivery counters with synchronized offload updates."""

    def __init__(
        self,
        *,
        level: MonitorLevel = MonitorLevel.STANDARD,
        overflow_policy: OverflowPolicy = OverflowPolicy.DROP_OLDEST,
        max_user_metrics: int = 128,
        max_heartbeat_user_metrics: int = 16,
    ) -> None:
        self._level = level
        self._user_store = _UserMetricsStore(
            overflow_policy=overflow_policy,
            max_user_metrics=max_user_metrics,
            max_heartbeat_user_metrics=max_heartbeat_user_metrics,
        )
        self._offload_lock = threading.Lock()
        self._batch_queue_depth = 0
        self._reset_phases()
        self._reset_transport()
        self._reset_assembly()

    def _reset_phases(self) -> None:
        self._step_count = 0
        self._step_duration_sum_ms = self._step_duration_max_ms = 0.0
        self._wait_inputs_sum_ms = self._call_user_sum_ms = 0.0
        self._commit_sum_ms = self._send_output_sum_ms = self._await_send_sum_ms = 0.0

    def _reset_transport(self) -> None:
        self._frames_sent = self._frames_received = self._batches_sent = 0
        self._bytes_sent = self._bytes_received = 0
        self._delivery_latency_sum_ms = self._delivery_latency_max_ms = 0.0
        self._delivery_latency_count = self._queue_wait_count = 0
        self._queue_wait_sum_ms = 0.0
        self._rdt_direct_hits = self._rdt_inline_fallbacks = 0
        self._rdt_wait_freed_ms = self._axon_fence_ms = 0.0
        self._plasma_offload_bytes = self._plasma_inline_bytes = 0

    def _reset_assembly(self) -> None:
        self._dp_contiguous_hits = self._dp_indexed_hits = self._dp_absorbed_rows = 0
        self._dp_fallback_reasons: dict[str, int] = {}
        self._ragged_valid_rows = self._ragged_padded_rows = 0

    @property
    def level(self) -> MonitorLevel:
        return self._level

    @property
    def dropped_records(self) -> int:
        return self._user_store.dropped_records

    def record_step_duration(
        self,
        total_ms: float,
        *,
        wait_inputs_ms: float = 0.0,
        call_user_ms: float = 0.0,
        commit_ms: float = 0.0,
        send_output_ms: float = 0.0,
        await_send_ms: float = 0.0,
    ) -> None:
        if self._level is MonitorLevel.BASIC:
            return
        self._step_count += 1
        self._step_duration_sum_ms += total_ms
        if total_ms > self._step_duration_max_ms:
            self._step_duration_max_ms = total_ms
        self._wait_inputs_sum_ms += wait_inputs_ms
        self._call_user_sum_ms += call_user_ms
        self._commit_sum_ms += commit_ms
        self._send_output_sum_ms += send_output_ms
        self._await_send_sum_ms += await_send_ms

    def record_wait_inputs_ms(self, ms: float) -> None:
        if self._level is not MonitorLevel.BASIC:
            self._wait_inputs_sum_ms += ms

    def record_call_user_ms(self, ms: float) -> None:
        if self._level is not MonitorLevel.BASIC:
            self._call_user_sum_ms += ms

    def record_commit_ms(self, ms: float) -> None:
        if self._level is not MonitorLevel.BASIC:
            self._commit_sum_ms += ms

    def record_send_output_ms(self, ms: float) -> None:
        if self._level is not MonitorLevel.BASIC:
            self._send_output_sum_ms += ms

    def record_await_send_ms(self, ms: float) -> None:
        if self._level is not MonitorLevel.BASIC:
            self._await_send_sum_ms += ms

    def record_direct_placement_hit(self, *, indexed: bool, absorbed_rows: int) -> None:
        if self._level is MonitorLevel.BASIC:
            return
        with self._offload_lock:
            if indexed:
                self._dp_indexed_hits += 1
            else:
                self._dp_contiguous_hits += 1
            if absorbed_rows > 0:
                self._dp_absorbed_rows += absorbed_rows

    def record_direct_placement_fallback(self, reason: str) -> None:
        if self._level is MonitorLevel.BASIC:
            return
        with self._offload_lock:
            self._dp_fallback_reasons[reason] = (
                self._dp_fallback_reasons.get(reason, 0) + 1
            )

    def record_ragged_padding(self, valid_rows: int, padded_rows: int) -> None:
        if self._level is not MonitorLevel.DETAILED:
            return
        with self._offload_lock:
            if valid_rows > 0:
                self._ragged_valid_rows += valid_rows
            if padded_rows > 0:
                self._ragged_padded_rows += padded_rows

    def record_transport_send(
        self,
        *,
        frames: int,
        bytes_count: int,
        delivery_ms: float = 0.0,
        queue_depth: int = 0,
    ) -> None:
        if self._level is MonitorLevel.BASIC:
            return
        self._frames_sent += frames
        self._batches_sent += 1
        self._bytes_sent += bytes_count
        self._batch_queue_depth = queue_depth
        if delivery_ms >= 0.0:
            self._delivery_latency_sum_ms += delivery_ms
            self._delivery_latency_count += 1
            if delivery_ms > self._delivery_latency_max_ms:
                self._delivery_latency_max_ms = delivery_ms

    def record_queue_wait(self, wait_ms: float) -> None:
        self._queue_wait_sum_ms += wait_ms
        self._queue_wait_count += 1

    def record_transport_receive(self, bytes_count: int, *, frames: int = 1) -> None:
        if self._level is MonitorLevel.BASIC:
            return
        self._frames_received += frames
        self._bytes_received += bytes_count

    def record_rdt_transfer(self, *, direct: bool, wait_freed_ms: float = 0.0) -> None:
        if self._level is not MonitorLevel.DETAILED:
            return
        with self._offload_lock:
            if direct:
                self._rdt_direct_hits += 1
            else:
                self._rdt_inline_fallbacks += 1
            if wait_freed_ms > 0.0:
                self._rdt_wait_freed_ms += wait_freed_ms

    def record_plasma_transfer(self, *, offload_bytes: int, inline_bytes: int) -> None:
        if self._level is not MonitorLevel.DETAILED:
            return
        with self._offload_lock:
            if offload_bytes > 0:
                self._plasma_offload_bytes += offload_bytes
            if inline_bytes > 0:
                self._plasma_inline_bytes += inline_bytes

    def record_axon_fence(self, fence_ms: float) -> None:
        if self._level is not MonitorLevel.DETAILED:
            return
        if fence_ms > 0.0:
            self._axon_fence_ms += fence_ms

    def record_user_gauge(self, op_name: str, name: str, value: float) -> None:
        self._user_store.record_gauge(op_name, name, value)

    def record_user_counter(self, op_name: str, name: str, delta: float) -> None:
        self._user_store.record_counter(op_name, name, delta)

    def record_user_observation(self, op_name: str, name: str, value: float) -> None:
        self._user_store.record_observation(op_name, name, value)

    def _drain_phase_timings(self) -> PhaseTimingsDigest:
        digest = PhaseTimingsDigest(
            step_count=self._step_count,
            step_duration_sum_ms=self._step_duration_sum_ms,
            step_duration_max_ms=self._step_duration_max_ms,
            wait_inputs_sum_ms=self._wait_inputs_sum_ms,
            call_user_sum_ms=self._call_user_sum_ms,
            commit_sum_ms=self._commit_sum_ms,
            send_output_sum_ms=self._send_output_sum_ms,
            await_send_sum_ms=self._await_send_sum_ms,
        )
        self._reset_phases()
        return digest

    def _drain_assembly(
        self, **gauges: int
    ) -> tuple[AssemblyMetricsDigest, dict[str, int]]:
        with self._offload_lock:
            contiguous = self._dp_contiguous_hits
            indexed = self._dp_indexed_hits
            reasons = self._dp_fallback_reasons
            rows = self._dp_absorbed_rows
            valid, padded = self._ragged_valid_rows, self._ragged_padded_rows
            self._reset_assembly()
        return AssemblyMetricsDigest(
            direct_placement_hits=contiguous + indexed,
            direct_placement_contiguous_hits=contiguous,
            direct_placement_indexed_hits=indexed,
            direct_placement_fallbacks=sum(reasons.values()),
            direct_placement_absorbed_rows=rows,
            ragged_valid_rows=valid,
            ragged_padded_rows=padded,
            **gauges,
        ), reasons

    def _drain_transport(
        self, template_cache_delta: tuple[int, int, int]
    ) -> TransportMetricsDigest:
        hits, misses, evictions = template_cache_delta
        with self._offload_lock:
            digest = TransportMetricsDigest(
                frames_sent=self._frames_sent,
                batches_sent=self._batches_sent,
                bytes_sent=self._bytes_sent,
                frames_received=self._frames_received,
                bytes_received=self._bytes_received,
                delivery_latency_sum_ms=self._delivery_latency_sum_ms,
                delivery_latency_max_ms=self._delivery_latency_max_ms,
                delivery_latency_count=self._delivery_latency_count,
                queue_wait_sum_ms=self._queue_wait_sum_ms,
                queue_wait_count=self._queue_wait_count,
                batch_queue_depth=self._batch_queue_depth,
                rdt_direct_hits=self._rdt_direct_hits,
                rdt_inline_fallbacks=self._rdt_inline_fallbacks,
                rdt_wait_freed_ms=self._rdt_wait_freed_ms,
                plasma_offload_bytes=self._plasma_offload_bytes,
                plasma_inline_bytes=self._plasma_inline_bytes,
                axon_fence_ms=self._axon_fence_ms,
                template_cache_hits=hits,
                template_cache_misses=misses,
                template_cache_evictions=evictions,
            )
            self._reset_transport()
        return digest

    def drain_delta(
        self,
        *,
        active_sinks: int = 0,
        mailbox_active_barriers: int = 0,
        mailbox_buffered_shards: int = 0,
        coherence_inflight_publications: int = 0,
        coherence_active_leases: int = 0,
        template_cache_delta: tuple[int, int, int] = (0, 0, 0),
    ) -> AccumulatorDelta:
        phase_timings = self._drain_phase_timings()
        assembly, fallback_reasons = self._drain_assembly(
            active_sinks=active_sinks,
            mailbox_active_barriers=mailbox_active_barriers,
            mailbox_buffered_shards=mailbox_buffered_shards,
            coherence_inflight_publications=coherence_inflight_publications,
            coherence_active_leases=coherence_active_leases,
        )
        transport = self._drain_transport(template_cache_delta)
        (
            user_gauges,
            user_counters,
            user_observations,
            heartbeat_scalars,
            dropped_delta,
        ) = self._user_store.drain()

        return AccumulatorDelta(
            phase_timings=phase_timings,
            assembly=assembly,
            transport=transport,
            fallback_reasons=fallback_reasons,
            user_gauges=user_gauges,
            user_counters=user_counters,
            user_observations=user_observations,
            heartbeat_user_scalars=heartbeat_scalars,
            dropped_records_delta=dropped_delta,
        )


__all__ = [
    "MAX_OBSERVATIONS_PER_FLUSH",
    "AccumulatorDelta",
    "WorkerHotPathAccumulator",
]
