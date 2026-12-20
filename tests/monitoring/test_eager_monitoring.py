"""Tests for Eager execution mode compatibility and dynamic eager scheduling."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import fluxway as fw
from fluxway.common.types import ExecutionWaitState, WorkerHeartbeat
from fluxway.monitoring import (
    ControllerMonitorRuntime,
    CoordinatorMonitorRuntime,
    JsonlSpoolConfig,
    LifecycleEventKind,
    MonitorConfig,
    MonitorLevel,
    current_eager_session,
    eager_session,
)
from fluxway.monitoring.sinks.memory import InMemoryEventSink, InMemoryMetricSink


@fw.spmd(
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(1,),
)
class _EagerModel:
    def __init__(self) -> None:
        self.calls = 0

    @fw.operator(name="sync_step")
    def sync_step(self, x: float) -> float:
        self.calls += 1
        fw.metrics.record("loss", x * 0.5)
        fw.metrics.inc("samples", 8)
        fw.metrics.observe("step_ms", 1.25)
        return x + 1.0

    @fw.operator(name="async_step")
    async def async_step(self, x: float) -> float:
        self.calls += 1
        fw.metrics.record("async_loss", x * 0.25)
        return x + 2.0

    @fw.operator(name="failing_step")
    def failing_step(self) -> None:
        raise ValueError("eager op boom")


def test_eager_execution_without_session_is_safe_noop() -> None:
    assert current_eager_session() is None
    assert fw.metrics.enabled() is False
    with fw.operator_context(
        static_args={}, rank=0, world_size=1, spmd_id="eager_noop"
    ):
        out = _EagerModel.sync_step(2.0)
        assert out == 3.0
    assert fw.metrics.enabled() is False


def test_eager_sync_session_tracks_metrics_steps_and_failures() -> None:
    cfg = MonitorConfig(
        level=MonitorLevel.STANDARD,
        metric_sinks=("memory",),
        event_sinks=("memory",),
    )
    with eager_session(cfg, spmd_id="eager_train", rank=0) as session:
        assert current_eager_session() is session
        with fw.operator_context(
            static_args={}, rank=0, world_size=1, spmd_id="eager_train"
        ):
            assert _EagerModel.sync_step(4.0) == 5.0
            assert _EagerModel.sync_step(2.0) == 3.0
            with pytest.raises(ValueError, match="eager op boom"):
                _EagerModel.failing_step()

        digest = session.snapshot()
        assert digest is not None
        assert digest.completed_steps_total == 2
        assert digest.phase_timings.step_count == 2
        assert digest.user_scalars["loss"] == pytest.approx(1.0)
        assert digest.resources.rss_bytes > 0

        events = session.events(kind=LifecycleEventKind.WORKER_FAILURE)
        assert len(events) == 1
        assert "eager op boom" in events[0].message

        mem_metric = session.metric_sinks[0]
        assert isinstance(mem_metric, InMemoryMetricSink)
        names = {s.spec_name for s in mem_metric.snapshot()}
        assert "fluxway_user_gauge" in names
        assert "fluxway_user_counter_total" in names
        assert "fluxway_user_histogram" in names

        mem_event = session.event_sinks[0]
        assert isinstance(mem_event, InMemoryEventSink)
        assert len(mem_event.snapshot()) == 1
    assert current_eager_session() is None


@pytest.mark.asyncio
async def test_eager_async_session_and_jsonl_spool(tmp_path: Path) -> None:
    spool_dir = tmp_path / "eager_spool"
    cfg = MonitorConfig(
        level=MonitorLevel.STANDARD,
        metric_sinks=("memory",),
        event_sinks=("memory",),
        batch_exporters=(JsonlSpoolConfig(directory=str(spool_dir)),),
        batch_flush_interval_s=0.1,
    )
    async with eager_session(cfg, spmd_id="eager_async") as session:
        with fw.operator_context(
            static_args={}, rank=0, world_size=1, spmd_id="eager_async"
        ):
            out = await _EagerModel.async_step(8.0)
            assert out == 10.0
        digest = session.snapshot()
        assert digest is not None
        assert digest.completed_steps_total == 1
        assert digest.user_scalars["async_loss"] == pytest.approx(2.0)

    spool_files = list(spool_dir.glob("*.jsonl"))
    assert len(spool_files) == 1
    rec = json.loads(spool_files[0].read_text(encoding="utf-8").splitlines()[0])
    assert rec["record_type"] == "worker_digest"
    assert rec["spmd_id"] == "eager_async"


def test_eager_session_disabled_and_ray_fail_fast() -> None:
    with eager_session(MonitorConfig.disabled()) as session:
        assert session.enabled is False
        assert session.snapshot() is None
        with fw.operator_context(
            static_args={}, rank=0, world_size=1, spmd_id="eager_disabled"
        ):
            assert _EagerModel.sync_step(1.0) == 2.0

    # Explicit ray sink outside Ray must fail fast (zero silent fallback)
    import ray

    if not ray.is_initialized():
        with pytest.raises(RuntimeError, match="initialized Ray runtime"):
            eager_session(MonitorConfig(metric_sinks=("ray",), event_sinks=()))


def test_dynamic_eager_ops_on_coordinator_and_controller_runtimes() -> None:
    cfg = MonitorConfig(metric_sinks=("memory",), event_sinks=("memory",))
    coordinator_mon = CoordinatorMonitorRuntime.from_config(
        cfg, spmd_id="dynamic_spmd", num_workers=0, max_rank_step_skew=0
    )
    hb = WorkerHeartbeat(
        rank=0,
        timestamp=10.0,
        execution_operator="dynamic_op_1",
        execution_step=None,
        execution_wait_state=ExecutionWaitState.OPERATOR_EXECUTION_ACTIVE,
    )
    coordinator_mon.observe_worker_heartbeat(0, hb)
    summary = coordinator_mon.build_coordinator_summary(
        worker_heartbeats={0: hb},
        worker_steps_by_rank={0: {"dynamic_op_1": 3}},
        locked_worker_count=0,
    )
    assert summary is not None
    assert summary.skew_by_op == {"dynamic_op_1": 0}

    ctrl_mon = ControllerMonitorRuntime.from_config(cfg)
    ctrl_mon.observe_op_completed("dynamic_spmd", "dynamic_op_1", 3)
    health = ctrl_mon.build_health_snapshot(
        controller_state="running",
        spmd_statuses={"dynamic_spmd": "healthy"},
        step_progress={"dynamic_spmd": {"dynamic_op_1": 3}},
        credit_margins={},
    )
    assert health.healthy is True
    assert health.step_progress["dynamic_spmd"]["dynamic_op_1"] == 3
