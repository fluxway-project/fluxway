from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.profiler.runtime import ProfilerRuntimeFactory

from fluxway.common.types.drain import DrainAdmission
from fluxway.common.types import (
    CheckpointComponentPublication,
    CheckpointCommitPermit,
    CheckpointCut,
    checkpoint_position,
    CoordinatorEvent,
    CoordinatorState,
    WorkerSaveResult,
    SPMDCheckpoint,
    TopologySnapshot,
    DrainEvent,
    DrainEventKind,
    RestoreOptionsByRank,
)
from fluxway.common.core.logging import get_logger
from fluxway.common.runtime.components import CoordinatorComponentRegistry
from fluxway.spmd_runtime.coordinator.state_machine import CoordinatorStateMachine

logger = get_logger(__name__)


class CoordinatorCheckpointOrchestrator:
    def __init__(
        self,
        spmd_id: str,
        executor: Any,
        synchronizer: Any,
        controller_handle: Any | None,
        state_machine: CoordinatorStateMachine,
        profiler_runtime: ProfilerRuntimeFactory,
        component_registry: CoordinatorComponentRegistry,
        notify_component_state: Callable[[CoordinatorState], Any],
    ) -> None:
        self.spmd_id = spmd_id
        self.executor = executor
        self.synchronizer = synchronizer
        self.controller_handle = controller_handle
        self.state_machine = state_machine
        self._profiler_runtime = profiler_runtime
        self._component_registry = component_registry
        self._notify_component_state = notify_component_state
        self._admission: DrainAdmission | None = None
        self._admission_application: asyncio.Task[None] | None = None
        self._pending_checkpoint_id: str | None = None
        self._pending_attempt_id: str | None = None
        self._pending_permit: CheckpointCommitPermit | None = None
        self._pending_cut: CheckpointCut | None = None
        self._pending_repository_root: str | None = None
        self._pending_snapshot: SPMDCheckpoint | None = None
        self._published = False
        self._published_has_output = False
        self._rollback_task: asyncio.Task[None] | None = None
        self._failed_checkpoint_id: str | None = None
        self._drained_component_notification: asyncio.Task[None] | None = None

    async def request_drain(self, admission: DrainAdmission) -> None:
        if not admission.supersedes(self._admission):
            if self._admission_application is None:
                raise RuntimeError("accepted admission has no application task")
            await asyncio.shield(self._admission_application)
            return
        entered = self.state_machine.admit_drain()
        self._admission = admission
        self._admission_application = asyncio.create_task(
            self._apply_admission(admission, entered)
        )
        await asyncio.shield(self._admission_application)

    async def _apply_admission(self, admission: DrainAdmission, entered: bool) -> None:
        if entered:
            await self._notify_component_state(CoordinatorState.DRAINING)
        if self._admission != admission:
            return
        if admission.terminal_cut is not None:
            self.synchronizer.apply_boundary_event(
                DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, admission.terminal_cut)
            )
        await self.executor.set_drain_boundary(admission)
        if self._admission != admission:
            return

        def callback() -> None:
            self._on_drain_complete(admission)

        if not self.synchronizer.is_draining:
            self.synchronizer.drain_to_step_count(admission.target, callback)
        else:
            self.synchronizer.shorten_drain_to_step_count(admission.target, callback)

    async def prepare_snapshot(
        self,
        checkpoint_id: str,
        attempt_id: str,
        permit: CheckpointCommitPermit,
        cut: CheckpointCut,
        repository_root: str,
    ) -> None:
        if cut.position is None:
            raise ValueError("checkpoint cut requires a valid position")
        self.state_machine.require_transition(CoordinatorEvent.SNAPSHOT_REQUESTED)
        notification = self._drained_component_notification
        if notification is not None:
            await notification
            self._drained_component_notification = None
        if self._profiler_runtime.enabled:
            async with self._profiler_runtime.recorder.coordinator_snapshot(
                checkpoint_id=checkpoint_id,
                target_step=cut.position,
                worker_count=len(self.executor.get_worker_handles()),
            ):
                await self._prepare_snapshot_unprofiled(
                    checkpoint_id,
                    attempt_id,
                    permit,
                    cut,
                    repository_root,
                )
            return
        await self._prepare_snapshot_unprofiled(
            checkpoint_id, attempt_id, permit, cut, repository_root
        )

    async def _prepare_snapshot_unprofiled(
        self,
        checkpoint_id: str,
        attempt_id: str,
        permit: CheckpointCommitPermit,
        cut: CheckpointCut,
        repository_root: str,
    ) -> None:
        self._pending_checkpoint_id = checkpoint_id
        self._pending_attempt_id = attempt_id
        self._pending_permit = permit
        self._pending_cut = cut
        self._pending_repository_root = repository_root
        self._pending_snapshot = None
        self._published = False
        self._published_has_output = False
        self._rollback_task = None
        self._failed_checkpoint_id = None
        await self._persist_worker_states()

    def _on_drain_complete(self, admission: DrainAdmission) -> None:
        if admission != self._admission:
            raise ValueError("completion belongs to a superseded Coordinator admission")
        if self.state_machine.state is CoordinatorState.DRAINING:
            self.state_machine.require_transition(CoordinatorEvent.DRAIN_COMPLETE)
        elif self.state_machine.state is not CoordinatorState.DRAINED:
            raise RuntimeError(
                "drain completion requires DRAINING or DRAINED Coordinator state, "
                f"got {self.state_machine.state} spmd_id={self.spmd_id}"
            )
        self._drained_component_notification = self._schedule_component_state(
            CoordinatorState.DRAINED
        )
        if self.controller_handle is not None:
            self.controller_handle.report_coordinator_drained.remote(
                self.spmd_id, admission
            )

    async def _persist_worker_states(self) -> None:
        checkpoint_id = self._pending_checkpoint_id
        attempt_id = self._pending_attempt_id
        permit = self._pending_permit
        cut = self._pending_cut
        repository_root = self._pending_repository_root
        if (
            checkpoint_id is None
            or attempt_id is None
            or permit is None
            or cut is None
            or repository_root is None
        ):
            raise RuntimeError("Coordinator checkpoint transaction is incomplete")
        if self.controller_handle is None:
            raise RuntimeError("Coordinator checkpoint requires a Controller handle")
        try:
            await self.executor.checkpoint_prepare_save(
                repository_root, checkpoint_id, attempt_id, permit, cut
            )
            save_results = await self.executor.checkpoint_save()
            if not save_results:
                raise RuntimeError(
                    f"checkpoint save returned no workers for {self.spmd_id!r}"
                )
            await self.executor.checkpoint_finish_save()
            runtime_state = self._canonical_runtime_state(save_results, cut.position)
            component_records = self._gather_component_records(save_results)
            committed = await self.executor.checkpoint_commit_save(component_records)
            publications = self._canonical_publications(committed)
            snapshot = SPMDCheckpoint(
                source_topology=self._current_topology(),
                runtime_state=runtime_state,
                components=publications,
                coordinator_components={},
            )
            self._pending_snapshot = snapshot
        except BaseException as primary_error:
            errors: list[BaseException] = [primary_error]
            try:
                await self._rollback_save_once()
            except BaseException as rollback_error:
                errors.append(rollback_error)
            failure = (
                errors[0]
                if len(errors) == 1
                else BaseExceptionGroup(
                    "Coordinator checkpoint rollback failed", errors
                )
            )
            logger.error(
                "checkpoint lifecycle failed spmd_id=%s error=%r",
                self.spmd_id,
                failure,
            )
            self._fail_snapshot_state()
            return
        self.controller_handle.receive_snapshot_metadata.remote(
            self.spmd_id, checkpoint_id, snapshot, self._pending_permit
        )

    def capture_coordinator_components(
        self, checkpoint_id: str, cut: CheckpointCut
    ) -> SPMDCheckpoint:
        self._require_assembled_snapshot(checkpoint_id)
        snapshot = self._pending_snapshot
        if snapshot is None:
            raise RuntimeError("snapshot transaction has no prepared image")
        if cut.position != checkpoint_position(snapshot.runtime_state):
            raise ValueError(
                "resolved component cut does not match prepared runtime position"
            )
        resolved = replace(
            snapshot,
            coordinator_components=self._component_registry.checkpoint_state(cut),
        )
        self._pending_snapshot = resolved
        return resolved

    async def publish_save(
        self, checkpoint_id: str, permit: CheckpointCommitPermit
    ) -> bool:
        self._require_assembled_snapshot(checkpoint_id)
        if permit != self._pending_permit:
            raise PermissionError("snapshot publication permit is stale")
        if self._published:
            return self._published_has_output
        has_output = await self.executor.checkpoint_publish_save()
        self._published = True
        self._published_has_output = has_output
        return has_output

    async def rollback_save(
        self, checkpoint_id: str, permit: CheckpointCommitPermit
    ) -> None:
        self._require_assembled_snapshot(checkpoint_id)
        if permit != self._pending_permit:
            raise PermissionError("snapshot rollback_save permit is stale")
        if self._published:
            raise RuntimeError(
                "published checkpoint checkpoint_objects cannot be rolled back"
            )
        await self._rollback_save_once()
        self._reset_checkpoint_transaction(preserve_checkpoint_id=True)

    def _require_attempt(self, checkpoint_id: str) -> None:
        if checkpoint_id != self._pending_checkpoint_id:
            raise ValueError(
                f"snapshot transaction does not match Coordinator state: {checkpoint_id!r}"
            )

    def _require_assembled_snapshot(self, checkpoint_id: str) -> None:
        self._require_attempt(checkpoint_id)
        if self._pending_snapshot is None:
            raise RuntimeError("snapshot transaction has no committed publication")

    def _reset_checkpoint_transaction(
        self, *, preserve_checkpoint_id: bool = False
    ) -> None:
        if not preserve_checkpoint_id:
            self._pending_checkpoint_id = None
        self._pending_attempt_id = None
        self._pending_permit = None
        self._pending_cut = None
        self._pending_repository_root = None
        self._pending_snapshot = None
        self._published = False
        self._published_has_output = False

    def _schedule_component_state(self, state: CoordinatorState) -> asyncio.Task[None]:
        task = asyncio.create_task(self._notify_component_state(state))
        task.add_done_callback(self._consume_component_notification)
        return task

    @staticmethod
    def _consume_component_notification(task: asyncio.Task[Any]) -> None:
        error = task.exception()
        if error is not None:
            logger.error("coordinator component state notification failed: %r", error)

    def _fail_snapshot_state(self) -> None:
        self.synchronizer.clear_drain()
        if (
            self.controller_handle is not None
            and self._pending_checkpoint_id is not None
        ):
            self.controller_handle.report_snapshot_failed.remote(
                self.spmd_id, self._pending_checkpoint_id, self._pending_permit
            )
        if self.state_machine.state is CoordinatorState.SNAPSHOTTING:
            self.state_machine.require_transition(CoordinatorEvent.SNAPSHOT_FAILED)

    async def _rollback_save_once(self) -> None:
        task = self._rollback_task
        if task is None:
            task = asyncio.create_task(self.executor.checkpoint_rollback_save())
            self._rollback_task = task
        await asyncio.shield(task)

    async def _cleanup_attempt_once(self, checkpoint_id: str) -> None:
        self._require_attempt(checkpoint_id)
        await self._rollback_save_once()

    async def fail_snapshot(self, checkpoint_id: str) -> None:
        if (
            checkpoint_id == self._failed_checkpoint_id
            and self._pending_checkpoint_id is None
        ):
            return
        self._require_attempt(checkpoint_id)
        if not self._published:
            await self._cleanup_attempt_once(checkpoint_id)
        self._fail_snapshot_state()
        self._failed_checkpoint_id = checkpoint_id
        self._reset_checkpoint_transaction()

    async def resume(self) -> None:
        if not self.state_machine.can_transition(
            self.state_machine.state, CoordinatorEvent.RESUME
        ):
            raise RuntimeError(
                "resume requires SNAPSHOTTING or DRAINED state, "
                f"got {self.state_machine.state} spmd_id={self.spmd_id}"
            )
        if self._pending_snapshot is not None and not self._published:
            raise RuntimeError(
                "Coordinator cannot resume before checkpoint publication"
            )
        self.synchronizer.clear_drain()
        self.state_machine.require_transition(CoordinatorEvent.RESUME)
        await self._notify_component_state(CoordinatorState.RUNNING)
        self._reset_checkpoint_transaction()

    async def restore_from_manifest(
        self,
        checkpoint_id: str,
        cut: CheckpointCut,
        snapshot: SPMDCheckpoint,
        repository_root: str,
        restore_options_by_rank: RestoreOptionsByRank | None = None,
    ) -> None:
        if self._profiler_runtime.enabled:
            async with self._profiler_runtime.recorder.coordinator_restore(
                checkpoint_id=checkpoint_id,
                worker_count=len(self.executor.get_worker_handles()),
            ):
                await self._restore_from_manifest_unprofiled(
                    checkpoint_id,
                    cut,
                    snapshot,
                    repository_root,
                    restore_options_by_rank,
                )
            return
        await self._restore_from_manifest_unprofiled(
            checkpoint_id,
            cut,
            snapshot,
            repository_root,
            restore_options_by_rank,
        )

    async def _restore_from_manifest_unprofiled(
        self,
        checkpoint_id: str,
        cut: CheckpointCut,
        snapshot: SPMDCheckpoint,
        repository_root: str,
        restore_options_by_rank: RestoreOptionsByRank | None = None,
    ) -> None:
        self.state_machine.require_transition(CoordinatorEvent.RESTORE_REQUESTED)
        await self._notify_component_state(CoordinatorState.RESTORING)
        try:
            self._component_registry.restore_state(snapshot.coordinator_components, cut)
            self.synchronizer.load_spmd_state(snapshot.runtime_state)
            await self.executor.checkpoint_restore(
                repository_root,
                checkpoint_id,
                cut,
                snapshot.source_topology,
                self._current_topology(),
                snapshot.runtime_state,
                snapshot.components,
                restore_options_by_rank,
            )
        except BaseException:
            if self.state_machine.state is CoordinatorState.RESTORING:
                self.state_machine.require_transition(CoordinatorEvent.RESTORE_FAILED)
            raise
        self.state_machine.require_transition(CoordinatorEvent.RESTORE_COMPLETE)
        await self._notify_component_state(CoordinatorState.READY)

    @staticmethod
    def _canonical_runtime_state(
        save_results: list[tuple[int, dict[str, Any], Mapping[str, WorkerSaveResult]]],
        position: int | None,
    ) -> dict[str, Any]:
        if position is None:
            raise ValueError("checkpoint runtime state requires a position")
        if position < 0:
            raise ValueError(
                f"checkpoint position must be non-negative, got {position}"
            )
        rank, first, _ = save_results[0]
        for candidate_rank, candidate, _ in save_results[1:]:
            if candidate != first:
                raise ValueError(
                    "worker runtime checkpoint states disagree: "
                    f"rank={rank} state={first!r} rank={candidate_rank} "
                    f"state={candidate!r}"
                )
        runtime_state = dict(first)
        runtime_position = checkpoint_position(runtime_state)
        if runtime_position != position:
            raise RuntimeError(
                "worker runtime checkpoint boundary does not match checkpoint position: "
                f"position={position} runtime_position={runtime_position!r}"
            )
        return runtime_state

    @staticmethod
    def _gather_component_records(
        save_results: list[tuple[int, dict[str, Any], Mapping[str, WorkerSaveResult]]],
    ) -> dict[str, dict[int, WorkerSaveResult]]:
        expected = set(save_results[0][2])
        gathered: dict[str, dict[int, WorkerSaveResult]] = {
            component_id: {} for component_id in expected
        }
        for rank, _, records in save_results:
            if set(records) != expected:
                raise ValueError(
                    "worker checkpoint component sets disagree: "
                    f"expected={sorted(expected)} rank={rank} "
                    f"actual={sorted(records)}"
                )
            for component_id, record in records.items():
                gathered[component_id][rank] = record
        return gathered

    @staticmethod
    def _canonical_publications(
        committed: Mapping[int, Mapping[str, CheckpointComponentPublication]],
    ) -> dict[str, CheckpointComponentPublication]:
        publications: dict[str, CheckpointComponentPublication] = {}
        for rank, rank_publications in committed.items():
            for component_id, publication in rank_publications.items():
                previous = publications.get(component_id)
                if previous is not None and previous != publication:
                    raise ValueError(
                        "checkpoint component publications disagree across ranks: "
                        f"component={component_id!r} rank={rank}"
                    )
                publications[component_id] = publication
        return publications

    def _current_topology(self) -> TopologySnapshot:
        view = self.executor.config.require_graph_view()
        mesh = view.mesh
        if mesh is None:
            raise RuntimeError(
                f"checkpoint requires device mesh for spmd_id={self.spmd_id!r}"
            )
        return TopologySnapshot(
            world_size=view.world_size,
            mesh_axis_names=tuple(mesh.axis_names),
            mesh_axis_shapes=tuple(mesh.shape),
        )
