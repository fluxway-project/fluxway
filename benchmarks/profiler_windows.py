"""Measure recorder and window filtering cost without starting a Ray cluster."""

from __future__ import annotations

import argparse
import json
from statistics import median
from time import perf_counter_ns
from collections.abc import Callable

from fluxway.profiler import ParsedTrace, TraceSlice, analyze_trace
from fluxway.profiler.record import RECORD_WIDTH, TraceArena
from fluxway.profiler.recorder import TraceRecorder, USER_CALLABLE_EXECUTE


def median_ns(operation: Callable[[], object], runs: int) -> int:
    operation()
    samples = []
    for _ in range(runs):
        start = perf_counter_ns()
        operation()
        samples.append(perf_counter_ns() - start)
    return int(median(samples))


def time_recording(count: int, runs: int, enabled: bool) -> float:
    recorder = TraceRecorder(
        TraceArena(count * RECORD_WIDTH * 8),
        run_id="benchmark",
        process_name="worker/local/rank:0",
        recording_enabled=enabled,
    )

    def batch() -> None:
        recorder.clear()
        for step in range(count):
            with recorder.user_callable_function_run(
                op_name="compute", step=step, rank=0, execution_mode="local"
            ):
                pass

    elapsed = median_ns(batch, runs)
    assert recorder.arena.size == (count if enabled else 0)
    return elapsed / count


def time_analysis(count: int, runs: int) -> float:
    slices = tuple(
        TraceSlice(
            name=name,
            track_uuid=track,
            start_ns=i * 2000,
            end_ns=i * 2000 + 1000,
            dur_ns=1000,
            spmd_id="local",
            rank=0,
            subsystem="compute",
            step=i,
            op_id="op",
            operator_function=None,
            annotations={},
        )
        for i in range(count)
        for track, name in enumerate(("user.phase", USER_CALLABLE_EXECUTE.name))
    )
    trace = ParsedTrace("benchmark", {}, slices, (), (), 0, slices[-1].end_ns)

    def analyze() -> None:
        report = analyze_trace(trace, scope="phase", rank=0)
        assert report.total_slices == 2 * count
        assert report.bubbles[0].compute_busy_ms == count / 1000

    return median_ns(analyze, runs) / 1_000_000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--events", type=int, default=20000)
    parser.add_argument("--windows", type=int, nargs="+", default=[100, 1000, 5000])
    args = parser.parse_args()
    if min(args.events, args.runs, *args.windows) <= 0:
        parser.error("All counts must be positive.")
    print(
        json.dumps(
            {
                "runs": args.runs,
                "events": args.events,
                "paused_ns_per_span": time_recording(args.events, args.runs, False),
                "recording_ns_per_span": time_recording(args.events, args.runs, True),
                "analysis_ms_by_window_count": {
                    n: time_analysis(n, args.runs) for n in args.windows
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
