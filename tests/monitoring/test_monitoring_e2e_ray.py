"""End-to-end Ray cluster tests for fluxway.monitoring and GraphExecution query APIs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

import fluxway as fw
from fluxway.monitoring import (
    ClusterHealthSnapshot,
    JsonlSpoolConfig,
    LifecycleEventKind,
    MetricGranularity,
    MonitorConfig,
    MonitorLevel,
    SPMDTelemetryDetail,
)
from tests.ray_cluster_process import local_ray_cluster


@pytest.fixture(scope="module", autouse=True)
def ray_session():
    with local_ray_cluster(num_cpus=6):
        yield


def _build_two_stage_graph() -> tuple[fw.Graph, fw.PlacementRecipe]:
    @fw.spmd(
        resource_profile=fw.ResourceProfile(base={"CPU": 1}),
        mesh_axis_names=("data",),
        mesh_axis_shapes=(2,),
        heartbeat_interval_s=0.2,
    )
    class Producer:
        @fw.operator(
            name="produce",
            is_source=True,
            output_sharding={"x": {"type": "static", "axis": ["data"]}},
        )
        def produce(self) -> dict[str, Any]:
            import numpy as np

            fw.metrics.record("loss", 0.25)
            fw.metrics.inc("samples", 4)
            return {"x": np.ones((4, 4), dtype=np.float32)}

    @fw.spmd(
        resource_profile=fw.ResourceProfile(base={"CPU": 1}),
        mesh_axis_names=("data",),
        mesh_axis_shapes=(2,),
        heartbeat_interval_s=0.2,
    )
    class Consumer:
        @fw.operator(
            name="consume",
            input_sharding={"x": {"type": "static", "axis": ["data"]}},
        )
        def consume(self, x: Any) -> None:
            fw.metrics.record("eval_score", float(x.shape[0]))

    with fw.FunctionalGraph("monitor_e2e") as fg:
        p = cast(Any, Producer)(name="Producer")
        c = cast(Any, Consumer)(name="Consumer")
        out = p.produce()
        c.consume(out)
        graph = fg.build()

    recipe = fw.PlacementRecipe(
        recipe_id="monitor_e2e",
        constraints=(),
        objective=fw.AFFINITY_FIRST,
    )
    return graph, recipe


@pytest.mark.asyncio
async def test_monitoring_e2e_default_enabled_and_jsonl_spool(tmp_path: Path) -> None:
    graph, recipe = _build_two_stage_graph()
    spool_dir = tmp_path / "spool"
    cfg = MonitorConfig(
        level=MonitorLevel.STANDARD,
        granularity=MetricGranularity.SPMD,
        metric_sinks=("ray",),
        event_sinks=("ray_events",),
        batch_exporters=(JsonlSpoolConfig(directory=str(spool_dir)),),
        batch_flush_interval_s=0.2,
    )
    execution = await fw.start(
        graph,
        placement_recipe=recipe,
        async_step_config=fw.AsyncStepConfig(max_steps=6),
        heartbeat_config=fw.HeartbeatConfig(heartbeat_interval_s=0.2),
        monitor_config=cfg,
    )
    try:
        await execution.wait(timeout=30.0)
        health = await execution.health()
        assert isinstance(health, ClusterHealthSnapshot)
        assert "Producer" in health.step_progress
        assert "Consumer" in health.step_progress
        assert health.step_progress["Consumer"]["consume"] == 6
        assert health.monitor_export_errors == 0

        detail = await execution.telemetry("Producer", include_workers=True)
        assert isinstance(detail, SPMDTelemetryDetail)
        assert detail.summary.spmd_id == "Producer"
        assert set(detail.workers) == {0, 1}
        assert detail.summary.user_scalar_means["loss"] == 0.25
        for digest in detail.workers.values():
            assert digest.completed_steps_total == 6
            assert digest.resources.rss_bytes > 0
            assert digest.user_scalars["loss"] == 0.25

        anomalies = await execution.anomalies()
        assert isinstance(anomalies, tuple)

        events = await execution.events(limit=50)
        assert isinstance(events, tuple)
        assert any(e.kind is LifecycleEventKind.STATE_TRANSITION for e in events)
    finally:
        await execution.cancel()

    # Spool files should contain valid NDJSON records
    spool_files = list(spool_dir.glob("*.jsonl"))
    (controller_log,) = spool_dir.glob("controller_*.jsonl")
    states = [
        record["payload"]["details"]["state"]
        for record in map(json.loads, controller_log.read_text().splitlines())
        if record["payload"].get("kind") == "state_transition"
    ]
    assert states[-1] == "completed"
    first_line = spool_files[0].read_text(encoding="utf-8").strip().splitlines()[0]
    parsed = json.loads(first_line)
    assert "record_type" in parsed


@pytest.mark.asyncio
async def test_monitoring_e2e_disabled_mode() -> None:
    graph, recipe = _build_two_stage_graph()
    execution = await fw.start(
        graph,
        placement_recipe=recipe,
        async_step_config=fw.AsyncStepConfig(max_steps=4),
        monitor_config=MonitorConfig.disabled(),
    )
    try:
        await execution.wait(timeout=30.0)
        health = await execution.health()
        assert health.step_progress["Consumer"]["consume"] == 4
        assert health.spmd_summaries == {}
        assert health.active_anomalies == ()
    finally:
        await execution.cancel()


@pytest.mark.asyncio
async def test_monitoring_e2e_default_when_monitor_config_is_none() -> None:
    graph, recipe = _build_two_stage_graph()
    execution = await fw.start(
        graph,
        placement_recipe=recipe,
        async_step_config=fw.AsyncStepConfig(max_steps=4),
        heartbeat_config=fw.HeartbeatConfig(heartbeat_interval_s=0.2),
    )
    try:
        await execution.wait(timeout=30.0)
        health = await execution.health()
        assert isinstance(health, ClusterHealthSnapshot)
        assert health.step_progress["Consumer"]["consume"] == 4
        assert health.monitor_export_errors == 0
        detail = await execution.telemetry("Producer", include_workers=True)
        assert isinstance(detail, SPMDTelemetryDetail)
        assert detail.summary.spmd_id == "Producer"
    finally:
        await execution.cancel()
