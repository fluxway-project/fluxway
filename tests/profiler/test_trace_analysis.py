from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from fluxway.profiler.analysis import (
    analyze_trace,
    format_trace_report,
    load_trace,
)
from fluxway.profiler.graph_symbols import GraphTraceSymbols
from fluxway.profiler.perfetto_writer import PerfettoTraceWriter
from fluxway.profiler.record import (
    TraceArena,
    TraceEventKind,
)
from fluxway.profiler.recorder import TraceRecorder
from tests.compiled_graph_fixtures import compile_read_compute_graph


pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("perfetto") is None,
    reason="perfetto is not installed",
)


def _write_synthetic_trace(
    path: Path,
    *,
    shared_lock_serialized: bool,
    include_open_slice: bool = False,
) -> Path:
    """Write a deterministic .pftrace with known timestamps via PerfettoTraceWriter."""
    plan = compile_read_compute_graph()
    graph_symbols = GraphTraceSymbols.from_compiled_graph(plan)
    recorder = TraceRecorder(
        TraceArena(buffer_bytes=64 * 1024),
        run_id="synthetic",
        process_name="worker/node/rank:0",
    )

    track_read = recorder.intern("worker/node/rank:0/operator/read")
    track_compute = recorder.intern("worker/node/rank:0/operator/compute")
    track_step = recorder.intern("worker/node/rank:0/local_step/execute")

    name_op_fn = recorder.intern("user_callable.execute")
    name_wait_inputs = recorder.intern("local_step.wait_inputs")
    name_call_user = recorder.intern("local_step.call_user")

    recorder._payload_fields_by_name_id[name_op_fn] = ("op_id", "step")
    recorder._payload_fields_by_name_id[name_wait_inputs] = ("op_id", "step")
    recorder._payload_fields_by_name_id[name_call_user] = ("op_id", "step")

    op_read_id = recorder.intern("read")
    op_compute_id = recorder.intern("compute")

    ms = 1_000_000
    t0 = 100 * ms

    if shared_lock_serialized:
        hold = recorder.intern("state_lock.hold")
        wait = recorder.intern("state_lock.wait")
        for name in (hold, wait):
            recorder._payload_fields_by_name_id[name] = ("op_id", "step", "resource_id")
        # 2 steps serialized by shared exclusive lock:
        # step 0: read [1ms, 11ms], compute [11ms, 31ms]
        # step 1: read wait_inputs ends at 11ms, blocked on state lock until 31ms (20ms wait),
        #         then read runs [31ms, 41ms], compute [41ms, 61ms].
        events = [
            (track_step, name_wait_inputs, t0, 1 * ms, (op_read_id, 0)),
            (track_step, name_call_user, t0 + 1 * ms, 10 * ms, (op_read_id, 0)),
            (track_read, name_op_fn, t0 + 1 * ms, 10 * ms, (op_read_id, 0)),
            (track_step, name_wait_inputs, t0 + 11 * ms, 0, (op_compute_id, 0)),
            (track_step, name_call_user, t0 + 11 * ms, 20 * ms, (op_compute_id, 0)),
            (track_compute, name_op_fn, t0 + 11 * ms, 20 * ms, (op_compute_id, 0)),
            (track_step, name_wait_inputs, t0 + 11 * ms, 0, (op_read_id, 1)),
            (
                track_step,
                hold,
                t0 + 11 * ms,
                20 * ms,
                (op_compute_id, 0, recorder.intern("test.Model:shared")),
            ),
            (
                track_step,
                wait,
                t0 + 11 * ms,
                20 * ms,
                (op_read_id, 1, recorder.intern("test.Model:shared")),
            ),
            (
                track_step,
                hold,
                t0 + 11 * ms,
                20 * ms,
                (op_compute_id, 0, recorder.intern("test.Model:other")),
            ),
            (track_step, name_call_user, t0 + 31 * ms, 10 * ms, (op_read_id, 1)),
            (track_read, name_op_fn, t0 + 31 * ms, 10 * ms, (op_read_id, 1)),
            (track_step, name_wait_inputs, t0 + 41 * ms, 0, (op_compute_id, 1)),
            (track_step, name_call_user, t0 + 41 * ms, 20 * ms, (op_compute_id, 1)),
            (track_compute, name_op_fn, t0 + 41 * ms, 20 * ms, (op_compute_id, 1)),
        ]
    else:
        # 2 steps overlapped:
        # read step 0: [1ms, 11ms], compute step 0: [11ms, 31ms]
        # read step 1: [11ms, 21ms] (100% overlapped with compute step 0!), compute step 1: [31ms, 51ms]
        events = [
            (track_step, name_wait_inputs, t0, 1 * ms, (op_read_id, 0)),
            (track_step, name_call_user, t0 + 1 * ms, 10 * ms, (op_read_id, 0)),
            (track_read, name_op_fn, t0 + 1 * ms, 10 * ms, (op_read_id, 0)),
            (track_step, name_wait_inputs, t0 + 11 * ms, 0, (op_compute_id, 0)),
            (track_step, name_call_user, t0 + 11 * ms, 20 * ms, (op_compute_id, 0)),
            (track_compute, name_op_fn, t0 + 11 * ms, 20 * ms, (op_compute_id, 0)),
            (track_step, name_wait_inputs, t0 + 11 * ms, 0, (op_read_id, 1)),
            (track_step, name_call_user, t0 + 11 * ms, 10 * ms, (op_read_id, 1)),
            (track_read, name_op_fn, t0 + 11 * ms, 10 * ms, (op_read_id, 1)),
            (track_step, name_wait_inputs, t0 + 31 * ms, 0, (op_compute_id, 1)),
            (track_step, name_call_user, t0 + 31 * ms, 20 * ms, (op_compute_id, 1)),
            (track_compute, name_op_fn, t0 + 31 * ms, 20 * ms, (op_compute_id, 1)),
        ]

    for track_id, name_id, ts_ns, dur_ns, payload in events:
        recorder.arena.append(
            kind=TraceEventKind.SLICE_BEGIN,
            ts_ns=ts_ns,
            dur_ns=dur_ns,
            track_id=track_id,
            name_id=name_id,
            payload=payload,
        )

    from contextlib import nullcontext
    from fluxway.profiler.recorder import TraceEventSpec

    context = (
        recorder._span(
            TraceEventSpec(
                "user_callable.execute", "operator/read", ("op_id", "step"), "step"
            ),
            payload=(op_read_id, 99),
        )
        if include_open_slice
        else nullcontext()
    )
    with context:
        PerfettoTraceWriter().write(
            recorder.arena.snapshot(),
            path,
            metadata=recorder.metadata,
            graph_symbols=graph_symbols,
        )
    return path


def test_trace_analysis_serialized_vs_overlapped_and_hol(tmp_path):
    serialized_path = _write_synthetic_trace(
        tmp_path / "serialized.pftrace",
        shared_lock_serialized=True,
        include_open_slice=True,
    )
    overlapped_path = _write_synthetic_trace(
        tmp_path / "overlapped.pftrace",
        shared_lock_serialized=False,
    )

    serialized_trace = load_trace(serialized_path)
    serialized_report = analyze_trace(serialized_trace)

    assert serialized_report.steps[0].elapsed_ms == 31.0
    assert len(serialized_report.operators) == 2
    assert len(serialized_report.overlaps) == 1
    ov_ser = serialized_report.overlaps[0]
    assert ov_ser.spmd_id == "node"
    assert ov_ser.rank == 0
    assert ov_ser.overlap_ms == pytest.approx(0.0, abs=1e-3)
    assert ov_ser.overlap_over_a_ratio == pytest.approx(0.0, abs=1e-6)
    assert ov_ser.overlap_over_b_ratio == pytest.approx(0.0, abs=1e-6)

    state_lock_waits = [
        qw for qw in serialized_report.queue_waits if qw.event_name == "state_lock.wait"
    ]
    assert len(state_lock_waits) == 1
    assert state_lock_waits[0].op_id == "read"
    assert state_lock_waits[0].stats.total_ms == pytest.approx(20.0, abs=1e-3)

    assert len(serialized_report.hol_contention) == 1
    hol = serialized_report.hol_contention[0]
    assert hol.blocked_op == "read"
    assert hol.blocker_op == "compute"
    assert hol.total_blocked_ms == pytest.approx(20.0, abs=1e-3)

    assert len(serialized_report.open_slices) == 1
    assert serialized_report.open_slices[0].name == "user_callable.execute"

    overlapped_report = analyze_trace(load_trace(overlapped_path))
    assert len(overlapped_report.overlaps) == 1
    ov_par = overlapped_report.overlaps[0]
    assert ov_par.overlap_ms == pytest.approx(10.0, abs=1e-3)
    assert max(
        ov_par.overlap_over_a_ratio, ov_par.overlap_over_b_ratio
    ) == pytest.approx(0.5, abs=1e-3)
    assert overlapped_report.hol_contention == ()
    assert overlapped_report.open_slices == ()

    table = format_trace_report(serialized_report)
    assert "FluxWay Trace Analysis" in table
    assert "node" in table
    assert "Open" in table or "Unclosed" in table


def test_profiler_cli_analyze_json_and_table(tmp_path):
    trace_path = _write_synthetic_trace(
        tmp_path / "cli.pftrace",
        shared_lock_serialized=False,
    )
    proc_json = subprocess.run(
        [
            sys.executable,
            "-m",
            "fluxway.profiler",
            "analyze",
            str(trace_path),
            "--format",
            "json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(proc_json.stdout)
    assert len(payload["overlaps"]) == 1
    assert payload["overlaps"][0]["spmd_id"] == "node"
    assert payload["overlaps"][0]["overlap_ms"] == pytest.approx(10.0, abs=1e-2)

    proc_table = subprocess.run(
        [
            sys.executable,
            "-m",
            "fluxway.profiler",
            "analyze",
            str(trace_path),
            "--format",
            "table",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "node" in proc_table.stdout


@pytest.mark.asyncio
async def test_analysis_skip_steps_preserves_cross_step_hol_and_cli_validation(
    tmp_path,
):
    import asyncio

    from fluxway.profiler.__main__ import main as cli_main
    from fluxway.profiler.record import TraceArena, TraceEventKind
    from fluxway.profiler.snapshots import collect_snapshots

    serialized_path = _write_synthetic_trace(
        tmp_path / "serialized_skip.pftrace",
        shared_lock_serialized=True,
    )
    # In serialized trace: compute step 0 holds lock while read step 1 waits.
    # Skipping step 0 must STILL attribute HOL blocker=compute for read step 1!
    report_skip = analyze_trace(load_trace(serialized_path), skip_steps=1)
    assert len(report_skip.hol_contention) == 1
    assert report_skip.hol_contention[0].blocker_op == "compute"
    assert report_skip.hol_contention[0].blocked_op == "read"

    # CLI --spmd-id alias and --min-hol-wait-ms + clean exit code 2 on missing file
    assert (
        cli_main(
            [
                "analyze",
                str(serialized_path),
                "--spmd-id",
                "node",
                "--min-hol-wait-ms",
                "1.0",
                "--format",
                "json",
            ]
        )
        == 0
    )
    assert cli_main(["analyze", str(tmp_path / "missing.pftrace")]) == 2

    # TraceArena.complete_duration_record validates bounds, kind, and non-negative duration
    arena = TraceArena(4096)
    idx = arena.append(
        kind=TraceEventKind.OPEN_SLICE,
        ts_ns=100,
        dur_ns=0,
        track_id=1,
        name_id=2,
    )
    with pytest.raises(ValueError):
        arena.complete_duration_record(idx, -1)
    with pytest.raises(IndexError):
        arena.complete_duration_record(idx + 1, 10)
    arena.complete_duration_record(idx, 10)
    with pytest.raises(ValueError, match="OPEN_SLICE"):
        arena.complete_duration_record(idx, 20)

    # collect_snapshots enforces timeout_s even when best_effort=False and rejects invalid timeout_s
    with pytest.raises(ValueError, match="timeout_s"):
        await collect_snapshots({}, best_effort=False, timeout_s=0.0, owner="test")
    with pytest.raises(TimeoutError):
        await collect_snapshots(
            {"hung": lambda: asyncio.sleep(5)},
            best_effort=False,
            timeout_s=0.02,
            owner="test",
        )


def test_segment_filtering_pftrace_and_cli(tmp_path, capsys):
    from fluxway.profiler import profile_block
    from fluxway.profiler.__main__ import main as cli_main

    serialized_path = _write_synthetic_trace(
        tmp_path / "seg_serialized.pftrace",
        shared_lock_serialized=True,
    )
    overlapped_path = _write_synthetic_trace(
        tmp_path / "seg_overlapped.pftrace",
        shared_lock_serialized=False,
    )

    # Bounding to step 1 on .pftrace must keep step 1 ops and still attribute HOL to step 0 compute.
    r_step1 = analyze_trace(load_trace(serialized_path), start_step=1, end_step=1)
    assert [s.step for s in r_step1.steps] == [1]
    assert len(r_step1.hol_contention) == 1
    assert r_step1.hol_contention[0].blocker_op == "compute"
    assert r_step1.hol_contention[0].blocked_op == "read"

    # Relative time window [11ms, 31ms] clips bubbles and overlaps in .pftrace.
    ov_trace = load_trace(overlapped_path)
    r_win = analyze_trace(ov_trace, start_ms=11.0, end_ms=31.0)
    assert len(r_win.bubbles) == 1
    assert r_win.bubbles[0].window_ms == pytest.approx(20.0, abs=1e-3)
    assert r_win.overlaps[0].overlap_ms == pytest.approx(10.0, abs=1e-3)

    # CLI flags: --start-ms, --end-ms, --steps (in-process, avoiding duplicate subprocess spawns)
    assert (
        cli_main(
            [
                "analyze",
                str(overlapped_path),
                "--start-ms",
                "11",
                "--end-ms",
                "31",
                "--format",
                "json",
            ]
        )
        == 0
    )
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["bubbles"][0]["window_ms"] == pytest.approx(20.0, abs=1e-2)

    assert (
        cli_main(
            [
                "analyze",
                str(overlapped_path),
                "--steps",
                "0",
                "--format",
                "json",
            ]
        )
        == 0
    )
    steps_payload = json.loads(capsys.readouterr().out)
    assert [s["step"] for s in steps_payload["steps"]] == [0]

    # profile_block with output_path produces a valid .pftrace matching in-memory trace
    block_trace_path = tmp_path / "block.pftrace"
    with profile_block("bench_block", output_path=block_trace_path, tag="ok") as prof:
        import fluxway as fw

        with fw.profiler.scope("sub_step", size=8):
            pass

    disk_trace = load_trace(block_trace_path)
    disk_report = analyze_trace(disk_trace)
    assert disk_report.operators[0].op_id == "bench_block"
    assert disk_report.operators[0].stats.count == prof.report.operators[0].stats.count
    assert any(sl.name == "user.sub_step" for sl in disk_trace.slices)
