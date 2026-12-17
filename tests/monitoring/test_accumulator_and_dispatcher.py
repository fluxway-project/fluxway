"""Unit tests for WorkerHotPathAccumulator, AsyncBatchDispatcher, and fw.metrics."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import pytest

import fluxway as fw
from fluxway.monitoring.pipeline import (
    AsyncBatchDispatcher,
    WorkerHotPathAccumulator,
)
from fluxway.monitoring.contracts import BatchTelemetryExporter
from fluxway.monitoring.schema import (
    ExportScope,
    MonitorExportError,
    MonitorLevel,
    MonitorOverflowError,
    OverflowPolicy,
    TelemetryRecord,
)
from fluxway.monitoring.sinks.memory import InMemoryBatchExporter
from fluxway.monitoring.user_api import UserMetricsHandle, bind_user_metrics


class _FailingExporter(BatchTelemetryExporter):
    name = "failing"
    scope = ExportScope.ALL_ACTORS

    async def export_batch(self, records: Sequence[TelemetryRecord]) -> None:
        del records
        raise ConnectionError("broker unreachable")


def test_accumulator_respects_levels_and_computes_lossless_deltas() -> None:
    basic = WorkerHotPathAccumulator(level=MonitorLevel.BASIC)
    basic.record_step_duration(12.5)
    basic.record_direct_placement_hit(indexed=False, absorbed_rows=100)
    basic.record_transport_send(frames=2, bytes_count=1024, delivery_ms=1.5)
    delta_basic = basic.drain_delta()
    assert delta_basic.phase_timings.step_count == 0
    assert delta_basic.assembly.direct_placement_hits == 0
    assert delta_basic.transport.frames_sent == 0

    detailed = WorkerHotPathAccumulator(level=MonitorLevel.DETAILED)
    detailed.record_step_duration(10.0, call_user_ms=6.0, send_output_ms=2.0)
    detailed.record_step_duration(20.0, call_user_ms=14.0, send_output_ms=3.0)
    detailed.record_direct_placement_hit(indexed=False, absorbed_rows=32)
    detailed.record_direct_placement_hit(indexed=True, absorbed_rows=16)
    detailed.record_direct_placement_fallback("non_canonical_or_ragged")
    detailed.record_ragged_padding(valid_rows=100, padded_rows=128)
    detailed.record_transport_send(frames=4, bytes_count=4096, delivery_ms=2.5)
    detailed.record_rdt_transfer(direct=True, wait_freed_ms=0.4)
    detailed.record_plasma_transfer(offload_bytes=2048, inline_bytes=128)
    detailed.record_axon_fence(0.7)

    delta1 = detailed.drain_delta(template_cache_delta=(10, 2, 1))
    assert delta1.phase_timings.step_count == 2
    assert delta1.phase_timings.mean_step_ms == pytest.approx(15.0)
    assert delta1.phase_timings.step_duration_max_ms == pytest.approx(20.0)
    assert delta1.assembly.direct_placement_hits == 2
    assert delta1.assembly.direct_placement_contiguous_hits == 1
    assert delta1.assembly.direct_placement_indexed_hits == 1
    assert delta1.assembly.direct_placement_fallbacks == 1
    assert delta1.assembly.direct_placement_absorbed_rows == 48
    assert delta1.fallback_reasons == {"non_canonical_or_ragged": 1}
    assert delta1.assembly.ragged_valid_rows == 100
    assert delta1.assembly.ragged_padded_rows == 128
    assert delta1.transport.frames_sent == 4
    assert delta1.transport.bytes_sent == 4096
    assert delta1.transport.rdt_direct_hits == 1
    assert delta1.transport.plasma_offload_bytes == 2048
    assert delta1.transport.template_cache_hits == 10

    # Second drain returns zero deltas when no new increments happened
    delta2 = detailed.drain_delta()
    assert delta2.phase_timings.step_count == 0
    assert delta2.assembly.direct_placement_hits == 0
    assert delta2.transport.frames_sent == 0
    assert delta2.transport.template_cache_hits == 0


def test_user_metrics_contextvar_and_cardinality_cap() -> None:
    assert fw.metrics.enabled() is False
    # Unbound calls are zero-error no-ops
    fw.metrics.record("loss", 1.23)
    fw.metrics.inc("samples", 10)
    fw.metrics.observe("batch_ms", 2.0)

    acc_drop = WorkerHotPathAccumulator(
        overflow_policy=OverflowPolicy.DROP_OLDEST,
        max_user_metrics=2,
        max_heartbeat_user_metrics=2,
    )
    handle = UserMetricsHandle(
        accumulator=acc_drop, spmd_id="train", op_name="step", rank=0, step=1
    )
    with bind_user_metrics(handle):
        assert fw.metrics.enabled() is True
        fw.metrics.record("loss", 0.5)
        fw.metrics.inc("samples", 64)
        # 3rd unique metric key exceeds max_user_metrics=2 -> dropped & counted
        fw.metrics.record("extra_key", 9.9)
    assert fw.metrics.enabled() is False
    delta = acc_drop.drain_delta()
    assert delta.user_gauges == {("step", "loss"): 0.5}
    assert delta.user_counters == {("step", "samples"): 64.0}
    assert delta.heartbeat_user_scalars == {"loss": 0.5}
    assert delta.dropped_records_delta == 1

    # FAIL_FAST raises MonitorOverflowError immediately
    acc_fail = WorkerHotPathAccumulator(
        overflow_policy=OverflowPolicy.FAIL_FAST,
        max_user_metrics=1,
        max_heartbeat_user_metrics=1,
    )
    handle_fail = UserMetricsHandle(
        accumulator=acc_fail, spmd_id="train", op_name="step", rank=0, step=1
    )
    with bind_user_metrics(handle_fail):
        fw.metrics.record("loss", 0.4)
        with pytest.raises(MonitorOverflowError):
            fw.metrics.record("second_key", 1.0)


@pytest.mark.asyncio
async def test_async_batch_dispatcher_overflow_and_error_policies() -> None:
    mem = InMemoryBatchExporter()
    disp = AsyncBatchDispatcher(
        [mem],
        source="test",
        capacity=2,
        batch_max_records=10,
        flush_interval_s=10.0,
        overflow_policy=OverflowPolicy.DROP_OLDEST,
    )
    for i in range(4):
        disp.enqueue_nowait(
            TelemetryRecord(
                record_type="event",
                timestamp=float(i),
                source="test",
                payload={"idx": i},
            )
        )
    assert disp.dropped_records == 2
    await disp.close()
    exported = [r.payload["idx"] for r in mem.snapshot()]
    assert exported == [2, 3]

    # FAIL_FAST on queue overflow
    disp_fail = AsyncBatchDispatcher(
        [InMemoryBatchExporter()],
        source="test_fail",
        capacity=1,
        overflow_policy=OverflowPolicy.FAIL_FAST,
    )
    disp_fail.enqueue_nowait(
        TelemetryRecord(record_type="event", timestamp=1.0, source="test")
    )
    with pytest.raises(MonitorOverflowError):
        disp_fail.enqueue_nowait(
            TelemetryRecord(record_type="event", timestamp=2.0, source="test")
        )
    await disp_fail.close()

    # Transient exporter error: DROP_OLDEST counts & logs, FAIL_FAST raises
    disp_err_drop = AsyncBatchDispatcher(
        [_FailingExporter()],
        source="test_err_drop",
        overflow_policy=OverflowPolicy.DROP_OLDEST,
    )
    disp_err_drop.enqueue_nowait(
        TelemetryRecord(record_type="event", timestamp=1.0, source="test")
    )
    await disp_err_drop.flush()
    assert disp_err_drop.export_errors == 1
    await disp_err_drop.close()

    disp_err_fail = AsyncBatchDispatcher(
        [_FailingExporter()],
        source="test_err_fail",
        overflow_policy=OverflowPolicy.FAIL_FAST,
    )
    disp_err_fail.enqueue_nowait(
        TelemetryRecord(record_type="event", timestamp=1.0, source="test")
    )
    with pytest.raises(MonitorExportError):
        await disp_err_fail.flush()
    with pytest.raises(MonitorExportError):
        await disp_err_fail.close()
    await asyncio.sleep(0)
