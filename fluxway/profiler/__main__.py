"""CLI entry point for FluxWay profiler trace analysis."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import math
import sys

from fluxway.profiler.analysis import analyze_trace, format_trace_report, load_trace


def _parse_non_negative_int(raw: str) -> int:
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {raw!r}.") from exc
    if value < 0:
        raise argparse.ArgumentTypeError(f"Expected non-negative integer, got {value}.")
    return value


def _parse_non_negative_float(raw: str) -> float:
    try:
        value = float(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected number, got {raw!r}.") from exc
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError(
            f"Expected non-negative finite number, got {raw!r}."
        )
    return value


def _parse_steps_arg(raw: str) -> tuple[int, ...]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(
            f"Invalid --steps {raw!r}; expected comma-separated non-negative integers."
        )
    return tuple(_parse_non_negative_int(part) for part in parts)


def _parse_overlap_pair(raw: str) -> tuple[str, str]:
    if raw.count(":") != 1:
        raise argparse.ArgumentTypeError(
            f"Invalid --overlap-pair {raw!r}; expected 'opA:opB'."
        )
    left, _, right = raw.partition(":")
    left = left.strip()
    right = right.strip()
    if not left or not right or left == right:
        raise argparse.ArgumentTypeError(
            f"Invalid --overlap-pair {raw!r}; expected two distinct non-empty operator names 'opA:opB'."
        )
    return left, right


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fluxway-profiler",
        description="Analyze FluxWay Perfetto (.pftrace) traces.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Summarize operator latencies, overlap, bubbles, queue waits, and HOL contention.",
    )
    analyze_parser.add_argument("trace_path", help="Path to a .pftrace file.")
    analyze_parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Output format (default: table).",
    )
    analyze_parser.add_argument(
        "--skip-steps",
        type=_parse_non_negative_int,
        default=0,
        help="Exclude step-tagged events with step < N (default: 0).",
    )
    analyze_parser.add_argument(
        "--start-step",
        type=_parse_non_negative_int,
        default=None,
        help="Include step-tagged events starting at step N (inclusive).",
    )
    analyze_parser.add_argument(
        "--end-step",
        type=_parse_non_negative_int,
        default=None,
        help="Include step-tagged events up to step N (inclusive).",
    )
    analyze_parser.add_argument(
        "--steps",
        action="append",
        type=_parse_steps_arg,
        default=None,
        help="Comma-separated step numbers to analyze (repeatable).",
    )
    analyze_parser.add_argument(
        "--start-ms",
        type=_parse_non_negative_float,
        default=None,
        help="Window start offset in milliseconds relative to trace start.",
    )
    analyze_parser.add_argument(
        "--end-ms",
        type=_parse_non_negative_float,
        default=None,
        help="Window end offset in milliseconds relative to trace start.",
    )
    analyze_parser.add_argument(
        "--scope",
        default=None,
        help="Restrict analysis to intervals covered by a user scope (name or 'user.<name>').",
    )
    analyze_parser.add_argument(
        "--spmd",
        "--spmd-id",
        dest="spmd_id",
        default=None,
        help="Filter metrics to one SPMD ID.",
    )
    analyze_parser.add_argument(
        "--rank",
        type=_parse_non_negative_int,
        default=None,
        help="Filter metrics to one worker rank.",
    )
    analyze_parser.add_argument(
        "--overlap-pair",
        action="append",
        type=_parse_overlap_pair,
        default=None,
        help="Explicit operator pair 'opA:opB' for overlap reporting (repeatable).",
    )
    analyze_parser.add_argument(
        "--min-hol-wait-ms",
        type=_parse_non_negative_float,
        default=0.1,
        help="Minimum lock wait duration in ms to report as HOL contention (default: 0.1).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "analyze":
        try:
            steps = (
                tuple(step for group in args.steps for step in group)
                if args.steps is not None
                else None
            )
            trace = load_trace(args.trace_path)
            report = analyze_trace(
                trace,
                skip_steps=args.skip_steps,
                start_step=args.start_step,
                end_step=args.end_step,
                steps=steps,
                start_ms=args.start_ms,
                end_ms=args.end_ms,
                scope=args.scope,
                spmd_id=args.spmd_id,
                rank=args.rank,
                overlap_pairs=args.overlap_pair,
                min_hol_wait_ns=int(round(args.min_hol_wait_ms * 1_000_000)),
            )
        except (FileNotFoundError, ValueError, ImportError) as exc:
            print(f"fluxway-profiler: {exc}", file=sys.stderr)
            return 2
        if args.format == "json":
            print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
        else:
            print(format_trace_report(report))
        return 0
    parser.error(f"Unknown command: {args.command!r}")


if __name__ == "__main__":
    sys.exit(main())
