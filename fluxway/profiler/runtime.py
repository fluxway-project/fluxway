from __future__ import annotations

from typing import Any

from fluxway.profiler.clock import ClockCalibration
from fluxway.profiler.config import ProfilerConfig, ProfilerDiagnostic
from fluxway.profiler.diagnostics import HeartbeatProfilerObserver
from fluxway.profiler.record import ProfilerSnapshot, RecordingChange, TraceArena
from fluxway.profiler.recorder import TraceRecorder
from fluxway.profiler.wrappers import (
    TracingDataPlaneBackendExecutor,
    TracingDataPlaneCallable,
    TracingLocalStepPlanExecutor,
    TracingUserCallableExecutor,
    TracingWorkerMailbox,
)
from fluxway.spmd_runtime.worker.mailbox.mailbox import WorkerMailbox


class ProfilerRuntimeFactory:
    def __init__(
        self,
        recorder: TraceRecorder | None = None,
        diagnostics: frozenset[ProfilerDiagnostic] = frozenset(),
        *,
        process_name: str = "controller",
    ) -> None:
        self._process_name = process_name
        self._recorder = recorder
        self._diagnostics = diagnostics

    @classmethod
    def from_config(
        cls,
        config: ProfilerConfig | None,
        *,
        process_name: str,
    ) -> ProfilerRuntimeFactory:
        runtime = cls(process_name=process_name)
        if config is not None:
            runtime._configure(config)
        return runtime

    def _configure(self, config: ProfilerConfig) -> None:
        arena = TraceArena(config.buffer_bytes_per_process)
        self._recorder = TraceRecorder(
            arena,
            run_id=config.run_id,
            process_name=self._process_name,
            clock_calibration=ClockCalibration.measure(
                rounds=config.clock_sync_rounds,
                max_uncertainty_ns=config.max_clock_uncertainty_ns,
            ),
            step_filter=config.create_step_filter(),
            level=config.level,
            recording_enabled=config.record_on_start,
        )
        self._diagnostics = config.diagnostics

    def attach(self) -> None:
        """Install instrumentation on demand without enabling automatic file export."""
        if self._recorder is None:
            self._configure(
                ProfilerConfig(trace_dir=".", run_id="live", record_on_start=False)
            )

    def transition(self, change: RecordingChange) -> ProfilerSnapshot | None:
        if change.enabled:
            self.attach()
        if self._recorder is None:
            return None
        return self._recorder.transition(change)

    @property
    def enabled(self) -> bool:
        return self._recorder is not None

    @property
    def recorder(self) -> TraceRecorder:
        if self._recorder is None:
            raise RuntimeError("Profiler runtime is disabled.")
        return self._recorder

    def data_plane_backend_executor(self, executor: Any) -> Any:
        if self._recorder is None:
            return executor
        return TracingDataPlaneBackendExecutor(executor, self._recorder)

    def local_step_plan_executor(self, executor: Any) -> Any:
        if self._recorder is None:
            return executor
        return TracingLocalStepPlanExecutor(executor, self._recorder)

    def user_callable_executor(self, executor: Any) -> Any:
        if self._recorder is None:
            return executor
        return TracingUserCallableExecutor(executor, self._recorder)

    def create_worker_mailbox(self, **kwargs: Any) -> WorkerMailbox:
        if self._recorder is None:
            return WorkerMailbox(**kwargs)
        return TracingWorkerMailbox(self._recorder, **kwargs)

    def heartbeat_observer(self) -> HeartbeatProfilerObserver | None:
        if self._recorder is None:
            return None
        if ProfilerDiagnostic.HEARTBEAT not in self._diagnostics:
            return None
        return HeartbeatProfilerObserver(self._recorder)

    def heartbeat_diagnostics_enabled(self) -> bool:
        return (
            self._recorder is not None
            and ProfilerDiagnostic.HEARTBEAT in self._diagnostics
        )

    def wrap_data_plane_handlers(
        self, spmd_id: str, handlers: dict[int, Any]
    ) -> dict[int, Any]:
        if self._recorder is None:
            return handlers
        return {
            rank: TracingDataPlaneCallable(
                handler,
                self._recorder,
                remote_spmd_id=spmd_id,
                remote_rank=rank,
            )
            for rank, handler in handlers.items()
        }

    def snapshot(self) -> ProfilerSnapshot | None:
        if self._recorder is None:
            return None
        return self._recorder.snapshot()
