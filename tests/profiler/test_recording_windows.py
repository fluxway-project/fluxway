import asyncio
from functools import partial
from typing import Any, cast
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from fluxway.control_plane.controller import ControlPlaneController
from fluxway.control_plane.execution import GraphExecution
from fluxway.profiler import (
    ParsedTrace,
    TraceSlice,
    ProfilerConfig,
    ProfilerRuntimeFactory,
    analyze_trace,
    load_trace,
    load_trace_from_snapshots,
    profile_execution,
    scope,
    profile_block,
    start_async_operation,
)
from fluxway.profiler.errors import ProfilerBufferExhausted
from fluxway.profiler.record import RECORD_BYTES, RecordingChange, TraceArena
from fluxway.profiler.recorder import TraceRecorder, USER_CALLABLE_EXECUTE
from fluxway.profiler.user_api import activate_user_profiler
from tests.compiled_graph_fixtures import compile_read_compute_graph

NS_PER_MS = 1_000_000
TEST_BUFFER_BYTES = 64 * 1024
Controller = cast(Any, ControlPlaneController).__ray_actor_class__


def interval(start_ms, end_ms, *, owner="trainer", rank=0, step=1, phase=False):
    return TraceSlice(
        name="user.phase" if phase else USER_CALLABLE_EXECUTE.name,
        track_uuid=1,
        start_ns=start_ms * NS_PER_MS,
        end_ns=end_ms * NS_PER_MS,
        dur_ns=(end_ms - start_ms) * NS_PER_MS,
        spmd_id=owner,
        rank=rank,
        subsystem=None,
        step=step,
        op_id=None if phase else "op",
        operator_function=None,
        annotations={},
    )


def trace(*slices):
    return ParsedTrace(
        "synthetic",
        {},
        slices,
        (),
        (),
        min(x.start_ns for x in slices),
        max(x.end_ns for x in slices),
    )


@pytest.mark.parametrize(
    "target",
    [{}, {"rank": 0}, {"spmd_id": "trainer"}, {"spmd_id": "trainer", "rank": 0}],
)
def test_global_scope(target):
    source = trace(
        interval(0, 10, owner=None, rank=None, step=None, phase=True), interval(1, 9)
    )
    report = analyze_trace(source, scope="phase", **target)
    assert len(report.operators) == 1
    if target:
        assert report.total_slices == 1


@pytest.mark.parametrize("target", [{}, {"rank": 0}])
def test_coordinator_scope_is_local_to_spmd(target):
    source = trace(
        interval(0, 10, rank=None, step=None, phase=True),
        interval(1, 9),
        interval(1, 9, owner="reader"),
    )
    assert [
        x.spmd_id for x in analyze_trace(source, scope="phase", **target).operators
    ] == ["trainer"]


def test_excluded_gap_is_not_a_bubble():
    source = trace(
        interval(0, 1, phase=True),
        interval(0, 1),
        interval(101, 102, phase=True),
        interval(101, 102),
    )
    (bubble,) = analyze_trace(source, scope="phase").bubbles
    assert (bubble.window_ms, bubble.compute_busy_ms, bubble.bubble_ms) == (2, 2, 0)


def test_clear_fences_late_writes():
    recorder = TraceRecorder(
        TraceArena(TEST_BUFFER_BYTES), run_id="r", process_name="worker/trainer/rank:0"
    )
    with activate_user_profiler(
        recorder=recorder, op_name="op", step=1, rank=0, execution_mode="local"
    ):
        with scope("old"):
            pending = start_async_operation("old_async")
            with profile_block("old_section") as stale:
                recorder.clear()
                with scope("after_clear"):
                    pass
            assert not stale.trace.slices
            pending.complete()
        with scope("new"):
            pass
    assert [s.name for s in load_trace_from_snapshots(recorder).slices] == [
        "user.after_clear",
        "user.new",
    ]


def test_aborted_window_discards_its_cursor():
    arena = TraceArena(TEST_BUFFER_BYTES)
    arena.transition(RecordingChange(True, window="begin"))
    arena.transition(RecordingChange(False))
    with pytest.raises(RuntimeError, match="No profiler window"):
        arena.transition(RecordingChange(False, window="capture"))


@pytest.mark.asyncio
async def test_nested_block_excludes_history_and_deferred_writes():
    with profile_block("outer") as outer:
        with scope("history"):
            pass
        pending = start_async_operation("deferred")
        async with profile_block("inner") as inner:
            pending.complete()
            with scope("current"):
                pass

    assert [s.name for s in inner.trace.slices] == ["user.inner", "user.current"]
    assert inner.report.total_slices == 2
    assert {"user.history", "user.deferred", "user.inner", "user.current"} <= {
        s.name for s in outer.trace.slices
    }


def test_full_buffer_preserves_the_original_exception():
    def run_with_full_buffer() -> None:
        with profile_block(buffer_bytes=RECORD_BYTES):
            raise LookupError("business")

    with pytest.raises(LookupError, match="business") as error:
        run_with_full_buffer()
    assert any("ProfilerBufferExhausted" in note for note in error.value.__notes__)

    with pytest.raises(ProfilerBufferExhausted):
        with profile_block(buffer_bytes=RECORD_BYTES):
            pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "steps,error",
    [
        ("1", TypeError),
        (b"1", TypeError),
        ("", TypeError),
        ([1, True], ValueError),
        ([1, 1.0], ValueError),
    ],
)
@pytest.mark.parametrize("api", ["offline", "context", "execution", "config"])
async def test_reject_steps_before_capture(api, steps, error):
    data = trace(interval(0, 1))
    capture = AsyncMock(return_value=data)
    job = GraphExecution(NS(capture_parsed_profiler_trace=NS(remote=capture)), {}, None)
    with pytest.raises(error):
        if api == "config":
            ProfilerConfig(trace_dir=".", run_id="test", target_steps=steps)
        elif api == "offline":
            analyze_trace(data, steps=steps)
        elif api == "context":
            profile_execution(job, steps=steps)
        else:
            await job.analyze_profiler_trace(steps=steps)
    capture.assert_not_awaited()


def controller(tmp_path, **options):
    config = ProfilerConfig(
        trace_dir=str(tmp_path),
        run_id="review",
        buffer_bytes_per_process=TEST_BUFFER_BYTES,
        **options,
    )
    actor = Controller.__new__(Controller)
    actor._profiler_config = config
    actor._profiler_runtime = ProfilerRuntimeFactory.from_config(
        config, process_name="controller"
    )
    actor._spmd_manager = NS()
    actor._graph = NS(require_compiled_graph=compile_read_compute_graph)
    actor._checkpointer = actor._heartbeat_manager = actor._ingestion_planner = None
    actor._scheduler = NS(placement_group_manager=NS(has_job_placement_group=False))
    actor.stop_checkpointer = AsyncMock()
    actor._release_stopped_spmd_handles = lambda: None
    actor._profiler_lock = asyncio.Lock()
    actor._recording_before_window = None
    empty = ProfilerRuntimeFactory.from_config(
        config, process_name="worker/node/rank:0"
    ).snapshot()
    actor.capture_profiler_snapshots = actor.capture_profiler_snapshots_if_enabled = (
        AsyncMock(return_value={"node": {0: empty}})
    )
    return actor


@pytest.mark.asyncio
async def test_never_started_job_finishes(tmp_path):
    actor = controller(tmp_path, record_on_start=False)
    await actor._finalize_runtime(export_profiler_trace=True)


@pytest.mark.asyncio
async def test_empty_steady_state_skips_only_automatic_export(tmp_path):
    actor = controller(tmp_path, steady_state_only=True)
    recorder = actor._profiler_runtime.recorder
    async with recorder.controller_initialize(spmd_count=1):
        pass
    recorder.set_recording_enabled(False)
    with pytest.raises(RuntimeError, match="No profiler records"):
        await actor.capture_parsed_profiler_trace(
            output_path=str(tmp_path / "manual.pftrace")
        )
    await actor._finalize_runtime(export_profiler_trace=True)
    assert not list(tmp_path.rglob("*.pftrace"))


@pytest.mark.asyncio
@pytest.mark.parametrize("steady", [False, True])
async def test_live_and_file_share_records(tmp_path, steady):
    pytest.importorskip("perfetto")
    actor = controller(tmp_path, steady_state_only=steady)
    async with actor._profiler_runtime.recorder.controller_initialize(spmd_count=1):
        pass
    async with actor._profiler_runtime.recorder.controller_checkpoint(target_step=1):
        pass
    path = tmp_path / "capture.pftrace"
    in_memory = await actor.capture_parsed_profiler_trace(output_path=str(path))
    from_file = load_trace(path)
    assert [x.name for x in in_memory.slices] == [x.name for x in from_file.slices]


@pytest.mark.asyncio
async def test_partial_start_is_compensated(tmp_path):
    actor = controller(tmp_path, record_on_start=False)
    state = {"ok": False, "broken": False}

    async def remote(node, change):
        if node == "broken" and change.enabled:
            raise RuntimeError("RPC failure")
        state[node] = change.enabled

    actor.spmd_manager.get_all_spmd_ids = lambda: list(state)
    actor.spmd_manager.get_coordinator_handle = lambda node: NS(
        set_profiler_recording=NS(remote=partial(remote, node))
    )
    with pytest.raises(RuntimeError, match="RPC failure"):
        await actor.set_profiler_recording(True)
    assert not actor.is_profiler_recording_enabled()
    assert not any(state.values()), state
