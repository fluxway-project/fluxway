from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Literal

from fluxway.common.types import (
    ControllerEvent,
    ControllerState,
    DrainEvent,
    DrainEventKind,
    DrainPhase,
    ExecutionFailure,
    RestoreOptions,
    SaveCheckpointRequest,
)
from fluxway.common.types.drain import DrainAdmission
from fluxway.common.core.logging import get_logger
from fluxway.common.runtime.periodic_loop import consume_task_exception
from fluxway.common.runtime.effect_scheduler import (
    BoundedLifecycleEffectScheduler,
    LifecycleEffectSubmission,
)
from fluxway.control_plane.errors import ExecutionFailedError

logger = get_logger(__name__)

if TYPE_CHECKING:
    from fluxway.common.ingestion import SourceLayoutActivation
    from fluxway.control_plane.controller import ControlPlaneController


class ExecutionLifecycle:
    def __init__(self, controller: ControlPlaneController) -> None:
        self._controller = controller
        self._delivery: tuple[DrainAdmission, asyncio.Task[None]] | None = None
        self._operations: set[asyncio.Task[None]] = set()
        self._terminal_cleanup: asyncio.Task[None] | None = None
        self._startup: asyncio.Task[int | None] | None = None
        self._effects = BoundedLifecycleEffectScheduler(queue_size=64, worker_count=4)

    async def transition(self, event: ControllerEvent) -> None:
        if not await self._controller.state_machine.trigger_event(event):
            raise RuntimeError(f"execution lifecycle rejected {event}")

    async def enter_state(self, state: ControllerState) -> None:
        if state in (
            ControllerState.COMPLETED,
            ControllerState.FAILED,
            ControllerState.CANCELLED,
        ):
            return
        controller = self._controller
        try:
            await self._effects.start()
            if controller._profiler_runtime.enabled:

                async def operation() -> None:
                    async with controller._profiler_runtime.recorder.controller_fsm_entry_callback(
                        state=state.name
                    ):
                        await self._enter_state(state)
            else:

                async def operation() -> None:
                    await self._enter_state(state)

            result = await self._effects.submit(
                LifecycleEffectSubmission(
                    operation=operation,
                    ordering_key=f"controller-state:{state.name}",
                    state_revision=controller.state_machine.state_revision,
                )
            )
            current_revision = controller.state_machine.state_revision
            if result.state_revision != current_revision:
                logger.debug(
                    "Discarding stale lifecycle effect state_revision=%s current=%s state=%s",
                    result.state_revision,
                    current_revision,
                    state.name,
                )
                return
            if result.error is not None:
                raise result.error
        except Exception as error:
            await self.fail(error, state.name)
            raise

    async def _enter_state(self, state: ControllerState) -> None:
        controller = self._controller
        await controller._notify_control_plane_components(state)
        if state is ControllerState.TOPOLOGY_REGISTERING:
            await controller._initiate_topology_registration()
        elif state is ControllerState.READY:
            controller._ready_event.set()
        elif state is ControllerState.RUNNING:
            if controller._heartbeat_manager is not None:
                await controller._heartbeat_manager.start_monitoring_async()
            if (
                controller.async_step_manager.is_all_completed()
                and controller._drain_strategy is None
            ):
                await self.transition(ControllerEvent.ALL_COORDINATORS_COMPLETED)

    async def start(
        self,
        resume: str | int | None,
        *,
        restore_options: RestoreOptions | None = None,
    ) -> int | None:
        if (
            self._terminal_cleanup is not None
            or self._controller.state_machine.is_completed()
        ):
            raise RuntimeError("execution startup requires a live execution")
        if self._startup is not None:
            raise RuntimeError("execution startup is already registered")
        await self._effects.start()
        self._startup = asyncio.create_task(
            self._run_startup(resume, restore_options=restore_options)
        )
        self._startup.add_done_callback(self._startup_finished)
        try:
            return await asyncio.shield(self._startup)
        except asyncio.CancelledError:
            failures = self._controller.state_machine.get_failures()
            if self._startup.cancelled() and failures:
                raise ExecutionFailedError(failures) from None
            raise

    def _startup_finished(self, startup: asyncio.Task[int | None]) -> None:
        if not startup.cancelled():
            startup.exception()

    async def _run_startup(
        self,
        resume: str | int | None,
        *,
        restore_options: RestoreOptions | None,
    ) -> int | None:
        try:
            return await self._start(resume, restore_options=restore_options)
        except Exception as error:
            await self.fail(error, "STARTUP")
            raise

    async def _wait_ready_with_source_prefetch(self) -> SourceLayoutActivation | None:
        controller = self._controller
        prefetch = asyncio.create_task(controller.prepare_source_scan())
        ready = asyncio.create_task(controller._ready_event.wait())
        try:
            done, _ = await asyncio.wait(
                (prefetch, ready), return_when=asyncio.FIRST_COMPLETED
            )
            if prefetch in done:
                prefetch.result()
            await ready
            self.require_state(ControllerState.READY)
            activation = await prefetch
        finally:
            for task in (prefetch, ready):
                if not task.done():
                    task.cancel()
            await asyncio.gather(prefetch, ready, return_exceptions=True)
        self.require_state(ControllerState.READY)
        return activation

    async def _start(
        self,
        resume: str | int | None,
        *,
        restore_options: RestoreOptions | None,
    ) -> int | None:
        controller = self._controller
        await controller.initialize()
        source_control = controller._source_control
        prefetched = (
            resume is None
            and source_control is not None
            and source_control.config.prefetch_initial_window
            and controller._require_ingestion_planner().latest_window is None
        )
        prefetched_activation = None
        if prefetched:
            prefetched_activation = await self._wait_ready_with_source_prefetch()
        else:
            await controller._ready_event.wait()
            self.require_state(ControllerState.READY)
        controller._execution_generation = (
            getattr(controller, "_execution_generation", 0) + 1
        )
        await self.transition(ControllerEvent.START)
        restored_step = None
        if resume is not None:
            restored_step = await self.restore(
                resume,
                restore_options=restore_options,
            )
        if prefetched:
            if prefetched_activation is not None:
                node_id, operator_name, _ = controller._source_layout_target()
                await controller.publish_source_layout(
                    node_id, operator_name, prefetched_activation
                )
        elif controller._graph.requires_source_control_runtime:
            await controller.activate_source_layout_from_descriptor()
        self.require_state(ControllerState.ACTIVATING)
        await self.fanout("activate_execution")
        self.require_state(ControllerState.ACTIVATING)
        if controller._drain_boundary.observed_cut != 0:
            await self.fanout("start_source_operators")
        await self.transition(ControllerEvent.ACTIVATION_COMPLETE)
        await self.admit(initial=True)
        return restored_step

    async def restore(
        self,
        reference: object,
        *,
        restore_options: RestoreOptions | None = None,
    ) -> int | None:
        controller = self._controller
        if controller.state_machine.state not in (
            ControllerState.READY,
            ControllerState.ACTIVATING,
        ):
            raise RuntimeError("checkpoint restore requires pre-execution readiness")
        if controller._checkpointer is None:
            raise ValueError("Cannot restore without a checkpoint_config")
        return await controller._checkpointer.restore(
            reference,
            restore_options=restore_options,
        )

    async def resume(self) -> None:
        try:
            if self.completion_reached():
                await self.transition(ControllerEvent.ALL_COORDINATORS_COMPLETED)
                return
            controller = self._controller
            controller._execution_generation = (
                getattr(controller, "_execution_generation", 0) + 1
            )
            await self.transition(ControllerEvent.RESUME)
            await self.fanout("resume")
            await self.transition(ControllerEvent.ACTIVATION_COMPLETE)
            await self.admit(initial=False)
        except Exception as error:
            await self.fail(error, "RESUME")
            raise

    def completion_reached(self) -> bool:
        controller = self._controller
        boundary = controller._drain_boundary
        max_steps = controller.async_step_manager._config.max_steps
        return boundary.phase is DrainPhase.COMPLETED or (
            max_steps is not None and (boundary.committed_cut or 0) >= max_steps
        )

    async def drained(self) -> None:
        controller = self._controller
        boundary = controller._drain_boundary
        target = boundary.admitted_cut
        if target is None:
            raise RuntimeError("drain completion is missing its admitted target")
        if boundary.phase is not DrainPhase.DRAINED or boundary.drained_cut != target:
            return
        admission = controller._admission
        if controller._source_control is not None:
            await controller._source_control.wait_for_work_cut(target)
            await controller.commit_external_source_checkpoint(target)
        if controller._admission != admission:
            return
        await controller._reduce_drain_event(
            DrainEvent(DrainEventKind.SNAPSHOT_BEGIN, target)
        )
        if controller._checkpointer is not None and target != boundary.committed_cut:
            task = asyncio.create_task(self.checkpoint(target))
            task.add_done_callback(consume_task_exception)
            controller._checkpoint_task = task
        else:
            await self.commit(target)

    async def checkpoint(self, target: int) -> None:
        controller = self._controller
        try:
            checkpointer = controller._checkpointer
            if checkpointer is None:
                raise RuntimeError(
                    "checkpoint lifecycle requires a configured checkpointer"
                )
            request = SaveCheckpointRequest.for_step(target)
            if controller._profiler_runtime.enabled:
                async with controller._profiler_runtime.recorder.controller_checkpoint(
                    target_step=target
                ):
                    await checkpointer.save(request)
            else:
                await checkpointer.save(request)
            await self.commit(target)
        except Exception as error:
            await self.fail(error, "CHECKPOINT")
            raise

    async def commit(self, target: int) -> None:
        await self._controller._reduce_drain_event(
            DrainEvent(DrainEventKind.CHECKPOINT_COMMITTED, target)
        )
        await self.resume()

    def require_state(self, expected: ControllerState) -> None:
        actual = self._controller.state_machine.state
        if actual is not expected:
            raise RuntimeError(f"execution requires {expected}, got {actual}")

    async def fail(self, error: BaseException, phase: str) -> None:
        machine = self._controller.state_machine
        if machine.state is not ControllerState.FAILED:
            await machine.trigger_event(
                ControllerEvent.COORDINATOR_ERROR,
                spmd_id="controller",
                failure=ExecutionFailure.from_exception(
                    spmd_id="controller",
                    rank=None,
                    phase=phase,
                    exception=error,
                ),
            )

    async def admit(self, *, initial: bool) -> None:
        controller = self._controller
        if controller._drain_boundary.phase is DrainPhase.DRAINING:
            await self.deliver_current()
        elif controller._drain_strategy is not None:
            if initial:
                await controller._issue_initial_drain()
            else:
                target = controller._drain_strategy.get_next_drain_target(
                    controller._drain_boundary.committed_cut or 0
                )
                if target is not None:
                    await controller._schedule_drain(target)

    async def deliver_current(self) -> None:
        controller = self._controller
        if not controller.state_machine.is_running():
            return
        admission = controller._admission
        if admission is None:
            return
        if self._delivery is None or self._delivery[0] != admission:
            try:
                operation = controller.spmd_manager.enqueue_coordinator_calls(
                    "request_drain", admission
                )
            except Exception as error:
                await self.fail(error, "ADMISSION")
                raise
            supervised = asyncio.create_task(self._supervise_admission(operation))
            self._operations.add(supervised)
            supervised.add_done_callback(self._operation_finished)
            self._delivery = (admission, supervised)
        await asyncio.shield(self._delivery[1])

    async def _supervise_admission(self, operation: asyncio.Future) -> None:
        try:
            await operation
        except Exception as error:
            await self.fail(error, "ADMISSION")
            raise

    def _operation_finished(self, operation: asyncio.Task[None]) -> None:
        self._operations.remove(operation)
        consume_task_exception(operation)

    def begin_terminal_cleanup(self, state: ControllerState) -> None:
        if state not in (
            ControllerState.COMPLETING,
            ControllerState.FAILING,
            ControllerState.CANCELLING,
        ):
            raise ValueError("terminal cleanup requires a terminal transition state")
        if self._terminal_cleanup is not None:
            return
        cleanup = asyncio.create_task(self._run_terminal_cleanup(state))
        self._terminal_cleanup = cleanup
        cleanup.add_done_callback(self._terminal_cleanup_finished)

    async def cancel(self) -> None:
        machine = self._controller.state_machine
        cancelling = not machine.is_completed() and (
            self._terminal_cleanup is None
            or machine.state is ControllerState.CANCELLING
        )
        if cancelling and self._terminal_cleanup is None:
            accepted = await machine.trigger_event(ControllerEvent.CANCEL)
            if not accepted:
                if not (
                    machine.is_completed()
                    or self._terminal_cleanup is not None
                    or machine.state
                    in (
                        ControllerState.COMPLETING,
                        ControllerState.FAILING,
                        ControllerState.CANCELLING,
                    )
                ):
                    raise RuntimeError(
                        f"execution lifecycle rejected {ControllerEvent.CANCEL}"
                    )
                cancelling = machine.state is ControllerState.CANCELLING
        await self.wait_for_cleanup()
        if cancelling and machine.state is ControllerState.FAILED:
            raise ExecutionFailedError(machine.get_failures())

    async def wait_for_cleanup(self) -> None:
        if self._terminal_cleanup is not None:
            await asyncio.shield(self._terminal_cleanup)

    async def _run_terminal_cleanup(self, state: ControllerState) -> None:
        controller = self._controller
        errors: list[Exception] = []
        if state is not ControllerState.COMPLETING and self._startup is not None:
            if not self._startup.done():
                self._startup.cancel()
            await asyncio.gather(self._startup, return_exceptions=True)
        try:
            await controller._notify_control_plane_components(state)
        except Exception as error:
            logger.exception("Terminal component notification failed")
            errors.append(error)
        try:
            current_state = controller.state_machine.state
            profiler_config = getattr(controller, "_profiler_config", None)
            export_on_failure = getattr(
                profiler_config, "export_on_failure", False
            ) is True and current_state in (
                ControllerState.FAILING,
                ControllerState.CANCELLING,
            )
            if current_state is ControllerState.COMPLETING:
                await controller._finalize_runtime(export_profiler_trace=True)
            elif export_on_failure:
                await controller._finalize_runtime(
                    export_profiler_trace=True,
                    best_effort_profiler_export=True,
                )
            else:
                await controller._finalize_runtime(export_profiler_trace=False)
        except Exception as error:
            logger.exception("Terminal resource finalization failed")
            errors.append(error)
        if controller._spmd_manager is not None:
            try:
                await controller._spmd_manager.close_coordinator_calls()
            except Exception as error:
                errors.append(error)
        await asyncio.gather(*tuple(self._operations), return_exceptions=True)
        outcome = {
            ControllerState.FAILING: ControllerState.FAILED,
            ControllerState.CANCELLING: ControllerState.CANCELLED,
            ControllerState.COMPLETING: ControllerState.COMPLETED,
        }[controller.state_machine.state]
        if errors:
            outcome = ControllerState.FAILED
        try:
            await controller._notify_control_plane_components(outcome)
        except Exception as error:
            errors.append(error)
        try:
            if errors:
                error = (
                    errors[0]
                    if len(errors) == 1
                    else ExceptionGroup("terminal cleanup failed", errors)
                )
                await controller.state_machine.trigger_event(
                    ControllerEvent.CLEANUP_FAILED,
                    failure=ExecutionFailure.from_exception(
                        spmd_id="controller",
                        rank=None,
                        phase="CONTROLLER_CLEANUP",
                        exception=error,
                    ),
                )
                return
            await controller.state_machine.trigger_event(
                ControllerEvent.CLEANUP_FINISHED
            )
        finally:
            try:
                monitor = getattr(controller, "_monitor", None)
                if monitor is not None:
                    await monitor.stop()
            finally:
                await self._effects.close()

    def _terminal_cleanup_finished(self, cleanup: asyncio.Task[None]) -> None:
        consume_task_exception(cleanup)

    async def fanout(
        self, method: Literal["activate_execution", "start_source_operators", "resume"]
    ) -> None:
        await self._controller.spmd_manager.enqueue_coordinator_calls(method)
