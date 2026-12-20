"""Unit tests for all 7 built-in AnomalyRules, AnomalyEngine, and resource collectors."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from fluxway.common.tensor.backend import HybridBackend
from fluxway.common.types import ExecutionWaitState, WorkerHeartbeat
from fluxway.monitoring.anomalies import (
    AnomalyEngine,
    default_controller_rules,
    default_coordinator_rules,
)
from fluxway.monitoring.collectors.process import collect_process_resources
from fluxway.monitoring.config import AnomalyThresholds
from fluxway.monitoring.contracts import AnomalyEvalContext
from fluxway.monitoring.schema import (
    AnomalyRecord,
    AssemblyMetricsDigest,
    DeviceMemoryStats,
    OverflowPolicy,
    PhaseTimingsDigest,
    ProcessResourceStats,
    WorkerTelemetryDigest,
)


def test_coordinator_anomaly_rules_and_cooldown_deduplication() -> None:
    thresholds = AnomalyThresholds(
        worker_stall_s=10.0,
        straggler_ratio=2.0,
        straggler_min_steps=2,
        memory_pressure_ratio=0.85,
        fallback_spike_ratio=0.2,
        fallback_min_samples=10,
        backpressure_worker_ratio=0.5,
        cooldown_s=30.0,
    )
    heartbeats = {
        0: WorkerHeartbeat(
            rank=0,
            timestamp=100.0,
            committed_progress_age_s=15.0,
            execution_wait_state=ExecutionWaitState.OUTBOUND_TRANSPORT_WAIT,
            execution_operator="train",
            execution_step=10,
        ),
        1: WorkerHeartbeat(
            rank=1,
            timestamp=100.0,
            committed_progress_age_s=1.0,
            execution_wait_state=ExecutionWaitState.OPERATOR_EXECUTION_ACTIVE,
            execution_operator="train",
            execution_step=12,
        ),
        2: WorkerHeartbeat(
            rank=2,
            timestamp=100.0,
            committed_progress_age_s=1.0,
            execution_wait_state=ExecutionWaitState.OUTBOUND_TRANSPORT_WAIT,
            execution_operator="train",
            execution_step=12,
        ),
    }
    digests = {
        0: WorkerTelemetryDigest(
            rank=0,
            timestamp=100.0,
            phase_timings=PhaseTimingsDigest(step_count=5, step_duration_sum_ms=250.0),
            assembly=AssemblyMetricsDigest(
                direct_placement_hits=6, direct_placement_fallbacks=10
            ),
            resources=ProcessResourceStats(
                rss_bytes=1024,
                device_memory=DeviceMemoryStats(
                    backend="torch",
                    device="cuda:0",
                    allocated_bytes=920,
                    limit_bytes=1000,
                ),
            ),
        ),
        1: WorkerTelemetryDigest(
            rank=1,
            timestamp=100.0,
            phase_timings=PhaseTimingsDigest(step_count=5, step_duration_sum_ms=50.0),
            assembly=AssemblyMetricsDigest(
                direct_placement_hits=10, direct_placement_fallbacks=0
            ),
        ),
        2: WorkerTelemetryDigest(
            rank=2,
            timestamp=100.0,
            phase_timings=PhaseTimingsDigest(step_count=5, step_duration_sum_ms=50.0),
            assembly=AssemblyMetricsDigest(
                direct_placement_hits=10, direct_placement_fallbacks=0
            ),
        ),
    }
    observed_hooks: list[AnomalyRecord] = []

    class _RecorderHook:
        def on_anomaly(self, record: AnomalyRecord) -> None:
            observed_hooks.append(record)

    class _BrokenHook:
        def on_anomaly(self, record: AnomalyRecord) -> None:
            del record
            raise RuntimeError("webhook down")

    engine = AnomalyEngine(
        default_coordinator_rules(), overflow_policy=OverflowPolicy.DROP_OLDEST
    )
    engine.register_hook(_RecorderHook())
    engine.register_hook(_BrokenHook())

    ctx = AnomalyEvalContext(
        spmd_id="train",
        now=100.0,
        thresholds=thresholds,
        worker_count=2,
        worker_heartbeats=heartbeats,
        worker_digests=digests,
        skew_by_op={"train": 2},
        max_rank_step_skew=2,
        locked_worker_count=1,
    )
    active, emitted = engine.evaluate(ctx)
    rule_ids = {a.rule_id for a in active}
    assert rule_ids == {
        "worker_stall",
        "straggler_rank",
        "rank_skew",
        "memory_pressure",
        "direct_placement_fallback_spike",
        "backpressure_saturation",
    }
    assert len(emitted) == len(active)
    assert len(observed_hooks) == len(emitted)
    assert engine.hook_errors == len(emitted)

    # Within cooldown window: active still reports anomalies, emitted is deduplicated
    ctx_within = AnomalyEvalContext(
        spmd_id="train",
        now=110.0,
        thresholds=thresholds,
        worker_count=2,
        worker_heartbeats=heartbeats,
        worker_digests=digests,
        skew_by_op={"train": 2},
        max_rank_step_skew=2,
        locked_worker_count=1,
    )
    active2, emitted2 = engine.evaluate(ctx_within)
    assert len(active2) == len(active)
    assert emitted2 == ()


def test_controller_heartbeat_degraded_rule() -> None:
    engine = AnomalyEngine(default_controller_rules())
    ctx = AnomalyEvalContext(
        spmd_id="controller",
        now=200.0,
        thresholds=AnomalyThresholds(heartbeat_degraded_ratio=0.5),
        heartbeat_timeout_s=60.0,
        coordinator_heartbeat_ages_s={"spmd_a": 40.0, "spmd_b": 5.0},
    )
    active, emitted = engine.evaluate(ctx)
    assert len(active) == 1
    assert active[0].rule_id == "heartbeat_degraded"
    assert active[0].spmd_id == "spmd_a"
    assert len(emitted) == 1


def test_process_resource_collector_and_backend_memory_stats() -> None:
    backend = HybridBackend(default_device="cpu")
    res = collect_process_resources(backend)
    assert res.rss_bytes > 0
    assert res.open_fds >= 0
    assert len(res.gc_collections) == 3
    assert res.device_memory is not None
    assert res.device_memory.backend.startswith("hybrid")
    assert res.device_memory.device == "cpu"
    assert res.device_memory.allocated_bytes is None
    assert res.device_memory.utilization_ratio is None

    # Verify custom backend memory_stats hook is respected
    @dataclass
    class _FakeGpuBackend:
        def memory_stats(self) -> DeviceMemoryStats:
            return DeviceMemoryStats(
                backend="fake_gpu",
                device="cuda:0",
                allocated_bytes=512,
                reserved_bytes=1024,
                peak_allocated_bytes=768,
                limit_bytes=2048,
            )

    gpu_res = collect_process_resources(_FakeGpuBackend())
    assert gpu_res.device_memory is not None
    assert gpu_res.device_memory.utilization_ratio == pytest.approx(0.25)


def test_worker_runtime_level_accumulator_tiers_and_transport_observer() -> None:
    import numpy as np

    from fluxway.monitoring.config import MonitorConfig
    from fluxway.monitoring.runtimes.worker import WorkerMonitorRuntime
    from fluxway.monitoring.schema import MonitorLevel
    from fluxway.rpc.contracts import TransportFrameEnvelope
    from fluxway.rpc.transports.ray.plasma import RayPlasmaDataPlane, RayPlasmaCodec
    from fluxway.transport.frame import (
        FrameFlag,
        PayloadRole,
        TensorEntryKind,
        TransportFrameBuilder,
    )

    basic_rt = WorkerMonitorRuntime(
        MonitorConfig(
            level=MonitorLevel.BASIC, metric_sinks=("memory",), event_sinks=()
        ),
        spmd_id="s",
        rank=0,
    )
    assert basic_rt.accumulator is not None
    assert basic_rt.hot_path_accumulator is None
    assert basic_rt.detailed_accumulator is None

    std_rt = WorkerMonitorRuntime(
        MonitorConfig(
            level=MonitorLevel.STANDARD, metric_sinks=("memory",), event_sinks=()
        ),
        spmd_id="s",
        rank=0,
    )
    assert std_rt.hot_path_accumulator is not None
    assert std_rt.detailed_accumulator is None

    det_rt = WorkerMonitorRuntime(
        MonitorConfig(
            level=MonitorLevel.DETAILED, metric_sinks=("memory",), event_sinks=()
        ),
        spmd_id="s",
        rank=0,
    )
    assert det_rt.hot_path_accumulator is not None
    assert det_rt.detailed_accumulator is not None

    # Layer-0 TransportMetricsObserver attached to RayPlasmaDataPlane / RayPlasmaCodec
    codec = RayPlasmaCodec(object_store_threshold_bytes=0)
    dp = RayPlasmaDataPlane(
        handle=object(),
        sender_spmd_index=0,
        object_store_threshold_bytes=0,
    )
    dp.set_metrics_observer(det_rt.detailed_accumulator)
    codec.set_metrics_observer(det_rt.detailed_accumulator)

    arr = np.ones((4, 4), dtype=np.float32)
    builder = TransportFrameBuilder(
        step=0,
        sender_spmd_index=0,
        sender_rank=0,
        sender_world_size=1,
        flags=FrameFlag.TENSOR_TRANSFER,
    )
    entry_index = builder.add_tensor_transfer_entry(
        transfer_code=1,
        layout_state=0,
        tensor_kind=TensorEntryKind.TENSOR,
        expected_count=1,
        coherence_epoch=0,
    )
    builder.add_payload(
        entry_index,
        PayloadRole.VALUES,
        arr,
        valid_count=arr.shape[0],
    )
    header = builder.build().header
    codec.encode_batch(
        (TransportFrameEnvelope(header=header, payload_segments=(arr,)),),
        sender_events=(),
    )
    digest = det_rt.collect_heartbeat_digest(completed_steps_total=1)
    assert digest is not None
    assert digest.transport.plasma_inline_bytes == arr.nbytes


def test_controller_runtime_fsm_and_checkpoint_events() -> None:
    from fluxway.monitoring.config import MonitorConfig
    from fluxway.monitoring.runtimes.controller import ControllerMonitorRuntime
    from fluxway.monitoring.schema import LifecycleEventKind
    from fluxway.monitoring.sinks.memory import InMemoryEventSink, InMemoryMetricSink

    ctrl = ControllerMonitorRuntime(
        MonitorConfig(metric_sinks=("memory",), event_sinks=("memory",))
    )
    ctrl.observe_state_transition("running")
    ctrl.observe_checkpoint(
        phase="publish", outcome="saved", duration_ms=12.5, checkpoint_id="ckpt-1"
    )
    ctrl.observe_checkpoint(
        phase="rollback", outcome="failed", duration_ms=3.0, checkpoint_id="ckpt-2"
    )
    ctrl.observe_checkpoint(
        phase="restore", outcome="restored", duration_ms=8.0, checkpoint_id="ckpt-1"
    )

    events = ctrl.get_events(limit=10)
    kinds = [e.kind for e in events]
    assert kinds == [
        LifecycleEventKind.STATE_TRANSITION,
        LifecycleEventKind.CHECKPOINT_SAVED,
        LifecycleEventKind.CHECKPOINT_FAILED,
        LifecycleEventKind.CHECKPOINT_RESTORED,
    ]
    metric_sink = ctrl.metric_sinks[0]
    event_sink = ctrl.event_sinks[0]
    assert isinstance(metric_sink, InMemoryMetricSink)
    assert isinstance(event_sink, InMemoryEventSink)
    names = {s.spec_name for s in metric_sink.snapshot()}
    assert "fluxway_controller_state" in names
    assert "fluxway_checkpoint_duration_ms" in names
    assert "fluxway_checkpoint_outcomes_total" in names
    assert len(event_sink.snapshot()) == 4


def test_async_anomaly_hook_without_loop_is_not_silently_swallowed() -> None:
    from fluxway.monitoring.schema import MonitorExportError

    class _AsyncHook:
        async def on_anomaly(self, record: AnomalyRecord) -> None:
            del record

    ctx = AnomalyEvalContext(
        spmd_id="controller",
        now=200.0,
        thresholds=AnomalyThresholds(heartbeat_degraded_ratio=0.5),
        heartbeat_timeout_s=60.0,
        coordinator_heartbeat_ages_s={"spmd_a": 40.0},
    )
    engine_drop = AnomalyEngine(
        default_controller_rules(), overflow_policy=OverflowPolicy.DROP_OLDEST
    )
    engine_drop.register_hook(_AsyncHook())
    engine_drop.evaluate(ctx)
    assert engine_drop.hook_errors == 1

    engine_fail = AnomalyEngine(
        default_controller_rules(), overflow_policy=OverflowPolicy.FAIL_FAST
    )
    engine_fail.register_hook(_AsyncHook())
    with pytest.raises(MonitorExportError, match="without a running event loop"):
        engine_fail.evaluate(ctx)


def test_monitor_telemetry_bus_emits_export_errors_metric() -> None:
    from collections.abc import Sequence

    from fluxway.monitoring.config import MonitorConfig
    from fluxway.monitoring.contracts import (
        FunctionMetricSinkPlugin,
        MetricSample,
        MetricSink,
    )
    from fluxway.monitoring.pipeline.bus import MonitorTelemetryBus
    from fluxway.monitoring.registry import MonitorSinkRegistry
    from fluxway.monitoring.sinks.memory import (
        MEMORY_METRIC_SINK_PLUGIN,
        InMemoryMetricSink,
    )

    class _BrokenMetricSink(MetricSink):
        name = "broken"

        def emit_batch(self, samples: Sequence[MetricSample]) -> None:
            del samples
            raise RuntimeError("sink down")

    reg = MonitorSinkRegistry()
    reg.register_metric_plugin(MEMORY_METRIC_SINK_PLUGIN)
    reg.register_metric_plugin(
        FunctionMetricSinkPlugin("broken", lambda _tag: _BrokenMetricSink())
    )
    bus = MonitorTelemetryBus(
        MonitorConfig(
            metric_sinks=("broken", "memory"),
            event_sinks=(),
            overflow_policy=OverflowPolicy.DROP_OLDEST,
        ),
        source="test:bus",
        actor_tag="test",
        is_worker=False,
        registry=reg,
    )
    samples: list[MetricSample] = []
    bus.handle_export_error("unit_test", RuntimeError("boom"))
    bus.append_self_health_samples(samples)
    bus.emit_metrics(samples)
    mem = bus.metric_sinks[1]
    assert isinstance(mem, InMemoryMetricSink)
    assert any(
        s.spec_name == "fluxway_monitor_export_errors_total" and s.value == 1.0
        for s in mem.snapshot()
    )
