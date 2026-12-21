"""Runtime Python profiling sessions for code blocks and live executions."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, Protocol

from fluxway.profiler.analysis import (
    ParsedTrace,
    TraceAnalysisFilter,
    TraceAnalysisReport,
    analyze_trace,
    format_trace_report,
    load_trace_from_snapshots,
)
from fluxway.profiler.config import ProfilerLevel
from fluxway.profiler.record import ProfilerSnapshot, TraceArena, TraceCursor
from fluxway.profiler.recorder import TraceRecorder
from fluxway.profiler.user_api import (
    UserScopeContext,
    _attrs_json,
    _event_name,
    activate_user_profiler,
    get_active_user_profiler,
)


class ProfiledExecution(Protocol):
    async def _begin_profiler_window(self, *, clear_buffer: bool) -> Any: ...

    async def _finish_profiler_window(
        self,
        *,
        stop_recording_on_exit: bool | None,
        capture: bool,
        output_path: Path | None,
    ) -> ParsedTrace | None: ...


_DEFAULT_BLOCK_BUFFER_BYTES = 16 * 1024 * 1024


class ProfileSession:
    """Result container populated when a profiling context manager exits."""

    def __init__(self, *, output_path: Path | None = None) -> None:
        self._output_path = output_path
        self._trace: ParsedTrace | None = None
        self._report: TraceAnalysisReport | None = None

    @property
    def output_path(self) -> Path | None:
        return self._output_path

    @property
    def trace(self) -> ParsedTrace:
        if self._trace is None:
            raise RuntimeError(
                "ProfileSession.trace is only available after the profiling block exits."
            )
        return self._trace

    @property
    def report(self) -> TraceAnalysisReport:
        if self._report is None:
            raise RuntimeError(
                "ProfileSession.report is only available after the profiling block exits."
            )
        return self._report

    def summary(self) -> str:
        """Format the captured ``TraceAnalysisReport`` as a human-readable table."""
        return format_trace_report(self.report)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-serializable dictionary representation of ``report``."""
        return self.report.to_dict()

    def _finalize(
        self,
        *,
        trace: ParsedTrace,
        report: TraceAnalysisReport,
    ) -> None:
        self._trace = trace
        self._report = report


def _standalone_graph_symbols(*, spmd_id: str, op_id: str) -> Any:
    from fluxway.common.graph import OperatorKey
    from fluxway.profiler.graph_symbols import GraphTraceSymbols, OperatorTraceSymbol

    op_key = OperatorKey(spmd_id=spmd_id, op_id=op_id)
    return GraphTraceSymbols.create(
        graph_id=f"block:{op_id}",
        generation=0,
        operators={
            op_key: OperatorTraceSymbol(
                key=op_key,
                function_id=op_id,
                input_data_ports=(),
                output_data_ports=(),
            )
        },
        transfers={},
        logical_tensors={},
    )


class _ProfileBlockContext:
    """Dual sync/async context manager for profiling a local Python code block."""

    def __init__(
        self,
        name: str,
        *,
        spmd_id: str,
        rank: int,
        step: int,
        output_path: Path | None,
        buffer_bytes: int,
        level: ProfilerLevel,
        overlap_pairs: Sequence[tuple[str, str]] | None,
        min_hol_wait_ns: int,
        attrs: dict[str, Any],
    ) -> None:
        if not isinstance(spmd_id, str) or not spmd_id.strip():
            raise ValueError(f"spmd_id must be a non-empty string, got {spmd_id!r}.")
        if type(rank) is not int or rank < 0:
            raise ValueError(f"rank must be a non-negative int, got {rank!r}.")
        if type(step) is not int or step < 0:
            raise ValueError(f"step must be a non-negative int, got {step!r}.")
        if type(buffer_bytes) is not int or buffer_bytes <= 0:
            raise ValueError(
                f"buffer_bytes must be a positive int, got {buffer_bytes!r}."
            )
        if not isinstance(level, ProfilerLevel):
            raise TypeError(f"level must be a ProfilerLevel, got {level!r}.")

        self._base_filter = TraceAnalysisFilter.create(
            overlap_pairs=overlap_pairs,
            min_hol_wait_ns=min_hol_wait_ns,
        )
        self._name = name
        self._event_name = _event_name(name)
        if name != name.strip():
            raise ValueError("Block names must not have surrounding whitespace.")
        self._attrs_json = _attrs_json(attrs)
        self._spmd_id = spmd_id
        self._rank = rank
        self._step = step
        self._output_path = output_path
        self._buffer_bytes = buffer_bytes
        self._level = level
        self._session = ProfileSession(output_path=output_path)

        self._stack = ExitStack()
        self._recorder: TraceRecorder
        self._block_cursor: TraceCursor | None = None

    def __enter__(self) -> ProfileSession:
        handle = get_active_user_profiler()
        self._block_cursor = None if handle is None else handle.recorder.arena.cursor()
        if handle is None:
            recorder = TraceRecorder(
                TraceArena(self._buffer_bytes),
                run_id=f"block:{self._name}",
                process_name=f"worker/{self._spmd_id}/rank:{self._rank}",
                level=self._level,
            )
            self._stack.enter_context(
                recorder.local_block_execute(
                    graph_id=f"block:{self._name}",
                    spmd_id=self._spmd_id,
                    op_name=self._name,
                    step=self._step,
                    execution_mode="local",
                )
            )
            handle = self._stack.enter_context(
                activate_user_profiler(
                    recorder=recorder,
                    op_name=self._name,
                    step=self._step,
                    rank=self._rank,
                    execution_mode="local",
                )
            )
        elif self._output_path is not None:
            raise RuntimeError(
                "output_path is only supported for standalone profile_block; use GraphExecution.export_profiler_trace inside workers."
            )
        self._recorder = handle.recorder
        if handle.enabled:
            self._stack.enter_context(
                UserScopeContext(
                    recorder=handle.recorder,
                    op_name=handle.op_name,
                    step=handle.step,
                    rank=handle.rank,
                    execution_mode=handle.execution_mode,
                    name=self._event_name,
                    attrs_json=self._attrs_json,
                )
            )
        return self._session

    def _nested_snapshot(self) -> ProfilerSnapshot | None:
        if self._block_cursor is None:
            return None
        return self._recorder.snapshot(since=self._block_cursor)

    def _finalize(self, snapshot: ProfilerSnapshot | None) -> None:
        symbols = None
        query = self._base_filter
        if snapshot is None:
            snapshot = self._recorder.snapshot()
            symbols = _standalone_graph_symbols(spmd_id=self._spmd_id, op_id=self._name)
        else:
            query = replace(query, scope=self._event_name)
        trace = load_trace_from_snapshots(
            snapshot,
            graph_symbols=symbols,
            path=str(self._output_path)
            if self._output_path is not None
            else f"<block:{self._name}>",
        )
        if self._output_path is not None:
            from fluxway.profiler.perfetto_writer import PerfettoTraceWriter

            assert symbols is not None
            PerfettoTraceWriter().write(
                snapshot["records"],
                self._output_path,
                metadata=snapshot["metadata"],
                graph_symbols=symbols,
            )
        self._session._finalize(
            trace=trace, report=analyze_trace(trace, analysis_filter=query)
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: Any,
    ) -> bool:
        self._stack.__exit__(exc_type, exc, traceback)
        if exc_type is None:
            self._finalize(self._nested_snapshot())
        return False

    async def __aenter__(self) -> ProfileSession:
        return self.__enter__()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: Any,
    ) -> bool:
        self._stack.__exit__(exc_type, exc, traceback)
        if exc_type is None:
            await asyncio.to_thread(self._finalize, self._nested_snapshot())
        return False


def profile_block(
    name: str = "block",
    *,
    spmd_id: str = "local",
    rank: int = 0,
    step: int = 0,
    output_path: str | Path | None = None,
    buffer_bytes: int = _DEFAULT_BLOCK_BUFFER_BYTES,
    level: ProfilerLevel = ProfilerLevel.STANDARD,
    overlap_pairs: Sequence[tuple[str, str]] | None = None,
    min_hol_wait_ns: int = 100_000,
    **attrs: Any,
) -> _ProfileBlockContext:
    """Profile and analyze a local Python block (supports ``with`` and ``async with``).

    Inside the block, ``fw.profiler.scope(...)``, ``fw.profiler.async_scope(...)``,
    ``fw.profiler.event(...)``, and ``fw.profiler.enabled()`` work out of the box.
    """
    resolved_output = None if output_path is None else Path(output_path)
    return _ProfileBlockContext(
        name,
        spmd_id=spmd_id,
        rank=rank,
        step=step,
        output_path=resolved_output,
        buffer_bytes=buffer_bytes,
        level=level,
        overlap_pairs=overlap_pairs,
        min_hol_wait_ns=min_hol_wait_ns,
        attrs=attrs,
    )


class _ProfileExecutionContext:
    """Async context manager that profiles and analyzes a live ``GraphExecution`` window."""

    def __init__(
        self,
        execution: ProfiledExecution,
        *,
        clear_buffer: bool,
        stop_recording_on_exit: bool | None,
        output_path: Path | None,
        analysis_filter: TraceAnalysisFilter,
    ) -> None:
        if type(clear_buffer) is not bool:
            raise TypeError(f"clear_buffer must be a bool, got {clear_buffer!r}.")
        if (
            stop_recording_on_exit is not None
            and type(stop_recording_on_exit) is not bool
        ):
            raise TypeError(
                "stop_recording_on_exit must be a bool or None, "
                f"got {stop_recording_on_exit!r}."
            )
        self._execution = execution
        self._clear_buffer = clear_buffer
        self._stop_recording_on_exit = stop_recording_on_exit
        self._output_path = output_path
        self._analysis_filter = analysis_filter
        self._session = ProfileSession(output_path=output_path)

    async def __aenter__(self) -> ProfileSession:
        # A cancelled Ray await can leave the remote start running. Pair it
        # with a close only after this particular request has succeeded.
        begin = asyncio.create_task(
            self._execution._begin_profiler_window(clear_buffer=self._clear_buffer)
        )
        try:
            await asyncio.shield(begin)
        except asyncio.CancelledError as cancelled:
            try:
                await begin
                await self._execution._finish_profiler_window(
                    stop_recording_on_exit=None, capture=False, output_path=None
                )
            except Exception as error:
                cancelled.add_note(f"Profiler start or cleanup failed: {error!r}")
            raise
        return self._session

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: Any,
    ) -> bool:
        try:
            trace = await self._execution._finish_profiler_window(
                stop_recording_on_exit=self._stop_recording_on_exit,
                capture=exc_type is None,
                output_path=self._output_path,
            )
        except Exception as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"Profiler cleanup failed: {cleanup_error!r}")
            return False
        if trace is not None:
            report = await asyncio.to_thread(
                analyze_trace, trace, analysis_filter=self._analysis_filter
            )
            self._session._finalize(trace=trace, report=report)
        return False


def profile_execution(
    execution: ProfiledExecution,
    *,
    clear_buffer: bool = False,
    stop_recording_on_exit: bool | None = None,
    output_path: str | Path | None = None,
    skip_steps: int = 0,
    start_step: int | None = None,
    end_step: int | None = None,
    steps: Iterable[int] | None = None,
    start_ns: int | None = None,
    end_ns: int | None = None,
    start_ms: float | None = None,
    end_ms: float | None = None,
    scope: str | None = None,
    spmd_id: str | None = None,
    rank: int | None = None,
    overlap_pairs: Sequence[tuple[str, str]] | None = None,
    min_hol_wait_ns: int = 100_000,
) -> _ProfileExecutionContext:
    """Profile and analyze one window of a live ``GraphExecution``."""
    analysis_filter = TraceAnalysisFilter.create(
        skip_steps=skip_steps,
        start_step=start_step,
        end_step=end_step,
        steps=steps,
        start_ns=start_ns,
        end_ns=end_ns,
        start_ms=start_ms,
        end_ms=end_ms,
        scope=scope,
        spmd_id=spmd_id,
        rank=rank,
        overlap_pairs=overlap_pairs,
        min_hol_wait_ns=min_hol_wait_ns,
    )
    resolved_output = None if output_path is None else Path(output_path)
    return _ProfileExecutionContext(
        execution,
        clear_buffer=clear_buffer,
        stop_recording_on_exit=stop_recording_on_exit,
        output_path=resolved_output,
        analysis_filter=analysis_filter,
    )
