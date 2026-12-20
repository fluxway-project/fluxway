from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, TYPE_CHECKING, cast
from fluxway.common.types import (
    Graph,
    HeartbeatConfig,
    AsyncStepConfig,
    SourceControlConfig,
    CheckpointConfig,
    RestoreOptions,
    validate_restore_options,
)
from fluxway.placement import (
    PlacementRecipe,
    PlacementRuntimeConfig,
)
from fluxway.common.runtime.periodic_loop import consume_task_exception
from fluxway.control_plane.controller import ControlPlaneController

if TYPE_CHECKING:
    from fluxway.monitoring.config import MonitorConfig
    from fluxway.monitoring.schema import (
        AnomalyRecord,
        ClusterHealthSnapshot,
        LifecycleEventRecord,
        RayClusterStateSnapshot,
        SPMDTelemetryDetail,
    )
    from fluxway.profiler.analysis import ParsedTrace, TraceAnalysisReport
    from fluxway.profiler.config import ProfilerConfig
    from fluxway.profiler.session import _ProfileExecutionContext

_DEFAULT_MIN_HOL_WAIT_NS = 100_000


class GraphExecution:
    """
    Facade for interacting with a running Graph execution.
    """

    def __init__(
        self,
        controller_handle: Any,
        allocation: Any,
        restored_step: int | None,
    ):
        self._controller = controller_handle
        self._allocation = allocation
        self._restored_step = restored_step
        self._completion_task: asyncio.Task[bool] | None = None

    @property
    def allocation(self) -> Any:
        return self._allocation

    @property
    def restored_step(self) -> int | None:
        return self._restored_step

    def _ensure_completion_task(self) -> asyncio.Task[bool]:
        if self._completion_task is None:
            ref = self._controller.wait_for_completion.remote(None)
            task = asyncio.create_task(self._await_object_ref(ref))
            task.add_done_callback(consume_task_exception)
            self._completion_task = task
        return self._completion_task

    @staticmethod
    async def _await_object_ref(ref: Any) -> bool:
        return await ref

    async def progress(self) -> dict[str, dict[str, int]]:
        return await self._controller.get_async_step_progress.remote()

    async def wait(self, timeout: float | None = None) -> None:
        """
        Wait for execution to complete.
        Returns None on success.
        Raises ExecutionFailedError on failure.
        Raises TimeoutError on timeout.
        """
        completion = asyncio.shield(self._ensure_completion_task())
        await asyncio.wait_for(completion, timeout=timeout)

    async def monitor_progress(
        self, interval_s: float
    ) -> AsyncIterator[dict[str, dict[str, int]]]:
        """
        Periodically stream progress updates until completion without raising TimeoutError.
        """
        if interval_s <= 0:
            raise ValueError(f"progress interval must be positive, got {interval_s}")
        while True:
            try:
                await self.wait(timeout=interval_s)
                return
            except TimeoutError:
                yield await self.progress()

    async def cancel(self) -> None:
        """
        Cancel execution and clean up resources.
        """
        await self._controller.stop.remote(save_checkpoint=False)

    async def health(self) -> ClusterHealthSnapshot:
        """Return a read-only cluster health, anomaly, and telemetry summary."""
        return await self._controller.get_health_snapshot.remote()

    async def telemetry(
        self,
        spmd_id: str | None = None,
        *,
        include_workers: bool = False,
    ) -> dict[str, SPMDTelemetryDetail] | SPMDTelemetryDetail:
        """Query SPMD telemetry, optionally including per-rank WorkerTelemetryDigest."""
        return await self._controller.get_spmd_telemetry.remote(
            spmd_id, include_workers=include_workers
        )

    async def anomalies(self) -> tuple[AnomalyRecord, ...]:
        """Return currently active anomalies across the cluster."""
        snapshot = await self.health()
        return snapshot.active_anomalies

    async def events(
        self, *, limit: int = 100, kind: str | None = None
    ) -> tuple[LifecycleEventRecord, ...]:
        """Return recent lifecycle, fault, eviction, and checkpoint events."""
        return await self._controller.get_lifecycle_events.remote(
            limit=limit, kind=kind
        )

    async def inspect_ray_state(
        self, *, timeout_s: float = 5.0
    ) -> RayClusterStateSnapshot:
        """Perform an on-demand Ray State API query (zero steady-state GCS polling)."""
        return await self._controller.inspect_ray_state.remote(timeout_s=timeout_s)

    async def is_profiler_recording_enabled(self) -> bool:
        return bool(await self._controller.is_profiler_recording_enabled.remote())

    async def _begin_profiler_window(self, *, clear_buffer: bool) -> None:
        await self._controller.set_profiler_recording.remote(
            True, clear_buffer=clear_buffer, begin_window=True
        )

    async def _finish_profiler_window(
        self,
        *,
        stop_recording_on_exit: bool | None,
        capture: bool,
        output_path: Path | None,
    ) -> ParsedTrace | None:
        return await self._controller.finish_profiler_window.remote(
            stop_recording_on_exit=stop_recording_on_exit,
            capture=capture,
            output_path=None if output_path is None else str(output_path),
        )

    async def start_profiler_recording(self, *, clear_buffer: bool = False) -> int:
        """Enable profiler recording across controller, coordinators, and workers."""
        return int(
            await self._controller.set_profiler_recording.remote(
                True, clear_buffer=clear_buffer
            )
        )

    async def stop_profiler_recording(self) -> int:
        """Pause profiler recording across controller, coordinators, and workers."""
        return int(
            await self._controller.set_profiler_recording.remote(
                False, clear_buffer=False
            )
        )

    async def export_profiler_trace(self, path: str | Path) -> Path:
        """Capture and export the current profiler trace to ``path``."""
        written = await self._controller.export_profiler_trace.remote(str(path))
        return Path(written)

    async def capture_profiler_trace(
        self, *, output_path: str | Path | None = None
    ) -> ParsedTrace:
        """Capture and decode the current profiler trace in memory."""
        return await self._controller.capture_parsed_profiler_trace.remote(
            output_path=None if output_path is None else str(output_path)
        )

    async def analyze_profiler_trace(
        self,
        *,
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
        min_hol_wait_ns: int = _DEFAULT_MIN_HOL_WAIT_NS,
    ) -> TraceAnalysisReport:
        """Capture and analyze the current execution trace (optionally filtered)."""
        from fluxway.profiler.analysis import TraceAnalysisFilter, analyze_trace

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
        trace = await self.capture_profiler_trace(output_path=output_path)
        return await asyncio.to_thread(
            analyze_trace, trace, analysis_filter=analysis_filter
        )

    def profile(
        self,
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
        min_hol_wait_ns: int = _DEFAULT_MIN_HOL_WAIT_NS,
    ) -> _ProfileExecutionContext:
        """Return an async context manager profiling and analyzing one live window."""
        from fluxway.profiler.session import profile_execution

        return profile_execution(
            self,
            clear_buffer=clear_buffer,
            stop_recording_on_exit=stop_recording_on_exit,
            output_path=output_path,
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


async def start(
    graph: Graph,
    /,
    *,
    placement_recipe: PlacementRecipe,
    placement_runtime: PlacementRuntimeConfig | None = None,
    heartbeat_config: HeartbeatConfig | None = None,
    async_step_config: AsyncStepConfig | None = None,
    source_control: SourceControlConfig | None = None,
    checkpoint_config: CheckpointConfig | None = None,
    resume: Literal["latest"] | int | None = None,
    restore_options: RestoreOptions | None = None,
    runtime_env: dict[str, Any] | None = None,
    transport_config: dict[str, str] | None = None,
    profiler_config: ProfilerConfig | None = None,
    monitor_config: MonitorConfig | None = None,
) -> GraphExecution:
    """
    Start a Graph execution.
    """
    if resume is not None and checkpoint_config is None:
        raise ValueError("Cannot specify resume without a checkpoint_config")
    if restore_options is not None and resume is None:
        raise ValueError("Cannot specify restore_options without resume")
    validate_restore_options(restore_options)

    if transport_config is not None:
        if not isinstance(transport_config, Mapping):
            raise TypeError(
                "transport_config must be a mapping of spmd_id -> transport_type, "
                f"got {type(transport_config).__name__}."
            )
        for spmd_key, t_type in transport_config.items():
            if not isinstance(spmd_key, str) or not spmd_key:
                raise ValueError(
                    f"transport_config keys must be non-empty strings, got {spmd_key!r}."
                )
            if not isinstance(t_type, str) or not t_type.strip():
                raise ValueError(
                    f"transport_config[{spmd_key!r}] must be a non-empty string, got {t_type!r}."
                )

    if placement_runtime is None:
        placement_runtime = PlacementRuntimeConfig()

    from fluxway.monitoring.config import MonitorConfig as _MonitorConfig

    resolved_monitor_config = (
        _MonitorConfig() if monitor_config is None else monitor_config
    )
    if not isinstance(resolved_monitor_config, _MonitorConfig):
        raise TypeError(
            f"monitor_config must be MonitorConfig or None, got {type(resolved_monitor_config).__name__}."
        )

    if resolved_monitor_config.enabled:
        from dataclasses import replace
        from fluxway.monitoring.registry import get_sink_registry

        registry = resolved_monitor_config.registry or get_sink_registry()
        resolved_monitor_config = replace(
            resolved_monitor_config, registry=registry.select(resolved_monitor_config)
        )

    controller = (
        cast(Any, ControlPlaneController)
        .options(runtime_env=runtime_env)
        .remote(
            graph=graph,
            placement_recipe=placement_recipe,
            heartbeat_config=heartbeat_config,
            async_step_config=async_step_config,
            source_control=source_control,
            checkpoint_config=checkpoint_config,
            transport_config=transport_config,
            profiler_config=profiler_config,
            monitor_config=resolved_monitor_config,
            placement_runtime=placement_runtime,
        )
    )

    restored_step = await controller.start.remote(
        resume,
        restore_options=restore_options,
    )

    try:
        # Get allocation synchronously after initialization is done
        allocation = await controller.get_resource_allocation_summary.remote()
    except BaseException:
        try:
            await controller.stop.remote(save_checkpoint=False)
        except Exception:
            pass
        raise

    return GraphExecution(
        controller_handle=controller,
        allocation=allocation,
        restored_step=restored_step,
    )
