"""First-class Eager execution monitoring session (Layer 4, 100% DRY over WorkerMonitorRuntime)."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import asyncio
import contextvars
import time
from typing import Any

from fluxway.common.graph.context import (
    EagerOperatorObserver,
    get_eager_operator_observer,
    reset_eager_operator_observer,
    set_eager_operator_observer,
)
from fluxway.monitoring.config import MonitorConfig
from fluxway.monitoring.contracts import EventSink, MetricSink
from fluxway.monitoring.registry import MonitorSinkRegistry
from fluxway.monitoring.runtimes.worker import WorkerMonitorRuntime, WorkerSample
from fluxway.monitoring.schema import (
    LifecycleEventKind,
    LifecycleEventRecord,
    WorkerTelemetryDigest,
)
from fluxway.monitoring.user_api import bind_user_metrics

_DEFAULT_EAGER_CONFIG = MonitorConfig(
    metric_sinks=("memory",),
    event_sinks=("memory",),
)


def current_eager_session() -> EagerMonitorSession | None:
    """Return the active EagerMonitorSession in the current context, or None."""
    obs = get_eager_operator_observer()
    return obs if isinstance(obs, EagerMonitorSession) else None


class EagerMonitorSession:
    """Context manager enabling full Fluxway monitoring during direct eager operator calls."""

    def __init__(
        self,
        config: MonitorConfig = _DEFAULT_EAGER_CONFIG,
        *,
        spmd_id: str = "eager",
        rank: int = 0,
        registry: MonitorSinkRegistry | None = None,
    ) -> None:
        self._spmd_id = spmd_id
        self._rank = rank
        self._runtime = WorkerMonitorRuntime.from_config(
            config,
            spmd_id=spmd_id,
            rank=rank,
            include_event_sinks=True,
            include_event_ring=True,
            registry=registry,
        )
        self._op_steps: dict[str, int] = {}
        self._completed_steps_total = 0
        self._token: contextvars.Token[EagerOperatorObserver | None] | None = None

    @property
    def enabled(self) -> bool:
        return self._runtime.enabled

    @property
    def metric_sinks(self) -> tuple[MetricSink, ...]:
        return self._runtime.metric_sinks

    @property
    def event_sinks(self) -> tuple[EventSink, ...]:
        return self._runtime.event_sinks

    @property
    def completed_steps_total(self) -> int:
        return self._completed_steps_total

    def _enter(self) -> EagerMonitorSession:
        self._token = set_eager_operator_observer(self)
        return self

    def _reset_observer(self) -> None:
        if self._token is not None:
            reset_eager_operator_observer(self._token)
            self._token = None

    def __enter__(self) -> EagerMonitorSession:
        if self._runtime.exports_batches:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return self._enter()
            raise RuntimeError(
                "Batch export in a running event loop requires async with eager_session()."
            )
        return self._enter()

    def __exit__(self, *exc_info: object) -> None:
        try:
            self._reset_observer()
            self.snapshot()
        finally:
            if self._runtime.exports_batches:
                asyncio.run(self._runtime.stop())
            else:
                self._runtime.close_sinks()

    async def __aenter__(self) -> EagerMonitorSession:
        self._runtime.start()
        return self._enter()

    async def __aexit__(self, *exc_info: object) -> None:
        self._reset_observer()
        await self._runtime.stop(
            lambda: WorkerSample(completed_steps_total=self._completed_steps_total)
        )

    @contextmanager
    def track_op(
        self,
        op_name: str,
        *,
        spmd_id: str | None = None,
        rank: int | None = None,
    ) -> Generator[None, None, None]:
        """Track one direct eager operator invocation (sync or async)."""
        if not self._runtime.enabled:
            yield
            return
        step = self._op_steps.get(op_name, 0)
        self._op_steps[op_name] = step + 1
        handle = self._runtime.user_handle(op_name, step)
        hot_acc = self._runtime.hot_path_accumulator
        t0_ns = time.perf_counter_ns() if hot_acc is not None else 0
        try:
            with bind_user_metrics(handle):
                yield
        except Exception as exc:
            self._runtime.record_lifecycle_event(
                kind=LifecycleEventKind.WORKER_FAILURE,
                severity="error",
                message=f"Eager op {op_name!r} failed at step={step}: {exc}",
                spmd_id=spmd_id or self._spmd_id,
                rank=self._rank if rank is None else rank,
                details={
                    "op_name": op_name,
                    "step": step,
                    "exception_type": type(exc).__name__,
                },
            )
            raise
        else:
            self._completed_steps_total += 1
            if hot_acc is not None:
                elapsed_ms = (time.perf_counter_ns() - t0_ns) / 1_000_000.0
                hot_acc.record_step_duration(elapsed_ms, call_user_ms=elapsed_ms)

    def snapshot(self, *, backend: Any | None = None) -> WorkerTelemetryDigest | None:
        """Flush buffered deltas and return a WorkerTelemetryDigest snapshot."""
        if not self._runtime.enabled:
            return None
        return self._runtime.collect_heartbeat_digest(
            completed_steps_total=self._completed_steps_total,
            backend=backend,
        )

    def events(
        self, *, limit: int = 100, kind: str | LifecycleEventKind | None = None
    ) -> tuple[LifecycleEventRecord, ...]:
        return self._runtime.get_events(limit=limit, kind=kind)


def eager_session(
    config: MonitorConfig = _DEFAULT_EAGER_CONFIG,
    *,
    spmd_id: str = "eager",
    rank: int = 0,
    registry: MonitorSinkRegistry | None = None,
) -> EagerMonitorSession:
    """Create a sync/async EagerMonitorSession context manager."""
    return EagerMonitorSession(config, spmd_id=spmd_id, rank=rank, registry=registry)


__all__ = [
    "EagerMonitorSession",
    "current_eager_session",
    "eager_session",
]
