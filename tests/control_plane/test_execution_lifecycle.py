import asyncio
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest

from fluxway.common.types import (
    ControllerState,
    DrainBoundary,
    DrainEvent,
    DrainEventKind,
    CoordinatorEvent,
    CoordinatorState,
)
from fluxway.common.types.drain import DrainAdmission, GraphModeDrainStrategy
from fluxway.control_plane.controller import ControlPlaneController
from fluxway.control_plane.lifecycle import ExecutionLifecycle
from fluxway.control_plane.state_machine import ControllerStateMachine
from fluxway.control_plane.spmd_manager.manager import SPMDHandle, SPMDManager
from fluxway.spmd_runtime.coordinator.coordinator import SPMDCoordinator
from fluxway.spmd_runtime.coordinator.checkpoint.orchestrator import (
    CoordinatorCheckpointOrchestrator,
)
from fluxway.spmd_runtime.coordinator.state_machine import CoordinatorStateMachine
from fluxway.spmd_runtime.coordinator.synchronizer import SPMDSynchronizer

Controller = cast(Any, ControlPlaneController).__ray_metadata__.modified_class
Coordinator = cast(Any, SPMDCoordinator).__ray_metadata__.modified_class


def harness(count=2):
    controller = object.__new__(Controller)
    controller._initialized = False
    controller._ready_event = asyncio.Event()
    controller._drain_boundary = DrainBoundary()
    controller._drain_boundary_lock = asyncio.Lock()
    controller._admission = None
    controller._checkpoint_task = None
    controller._drained_coordinators = set()
    controller._source_control = None
    controller._ingestion_planner = SimpleNamespace(latest_window=None)
    controller._profiler_runtime = SimpleNamespace(enabled=False)
    controller._checkpointer = None
    controller._heartbeat_manager = None
    controller._async_step_manager = SimpleNamespace(
        _config=SimpleNamespace(max_steps=None),
        is_all_completed=lambda: False,
    )
    controller._drain_strategy = GraphModeDrainStrategy(10)
    controller._notify_control_plane_components = AsyncMock()
    machine = ControllerStateMachine(controller)
    machine._state = ControllerState.READY
    controller._finalize_runtime = AsyncMock()
    controller._state_machine = machine
    controller._execution_lifecycle = ExecutionLifecycle(controller)
    calls: list[tuple[Any, ...]] = []
    receivers = {}
    handles = {}
    for index in range(count):
        name = f"coordinator{index}"
        sync = SPMDSynchronizer(name, 1)
        sync.register_expected_ops(("read",))
        local = SimpleNamespace(spmd_id=name)
        local._submit_coordinator_effect = lambda operation, args=(), **_: operation(
            *args
        )
        fsm = CoordinatorStateMachine(local)
        fsm.require_transition(CoordinatorEvent.INIT_COMPLETE)
        local.state_machine = fsm
        local.spmd_synchronizer = sync
        local._notify_coordinator_components = AsyncMock()
        local._profiler_runtime = SimpleNamespace(enabled=False)
        local._report_flow_control_state = lambda: None

        async def install(admission, name=name):
            calls.append((name, "admit", admission.target))

        async def source(name=name):
            calls.append((name, "source"))

        local.executor = SimpleNamespace(
            start_source_operators=source, activate_execution=AsyncMock()
        )
        receiver = CoordinatorCheckpointOrchestrator(
            name,
            SimpleNamespace(set_drain_boundary=install),
            sync,
            None,
            fsm,
            cast(Any, SimpleNamespace(enabled=False)),
            cast(Any, None),
            AsyncMock(),
        )
        receivers[name] = receiver

        async def activate(local=local, name=name):
            calls.append((name, "activate"))
            await Coordinator.activate_execution(local)

        async def start_source(local=local):
            await Coordinator.start_source_operators(local)

        handles[name] = SimpleNamespace(
            activate_execution=SimpleNamespace(remote=activate),
            start_source_operators=SimpleNamespace(remote=start_source),
            request_drain=SimpleNamespace(remote=receiver.request_drain),
            resume=SimpleNamespace(remote=receiver.resume),
        )
    controller._graph = SimpleNamespace(
        requires_source_control_runtime=True,
        nodes=dict.fromkeys(handles),
    )
    controller._spmd_manager = SPMDManager()
    for spmd_id, coordinator in handles.items():
        handle = SPMDHandle(spmd_id)
        handle.set_coordinator_handle(coordinator)
        controller._spmd_manager.register_spmd(spmd_id, handle)

    async def initialize():
        controller._initialized = True
        controller._ready_event.set()

    async def layout():
        calls.append(("layout",))

    controller.initialize = initialize
    controller.activate_source_layout_from_descriptor = layout
    return controller, handles, receivers, calls


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", [0, 3, None])
@pytest.mark.parametrize("phase", ["ready", "layout", "coordinators", "sources"])
async def test_startup_waits_for_all_receivers(cut, phase):
    controller, handles, receivers, calls = harness()
    entered, release = asyncio.Event(), asyncio.Event()
    if phase == "ready":
        if cut is not None:
            await controller._reduce_drain_event(
                DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, cut)
            )
    else:
        if phase == "layout":
            original = controller.activate_source_layout_from_descriptor
        elif phase == "coordinators":
            original = handles["coordinator1"].activate_execution.remote
        else:
            original = handles["coordinator1"].start_source_operators.remote

        async def pause():
            entered.set()
            await release.wait()
            await original()

        if phase == "layout":
            controller.activate_source_layout_from_descriptor = pause
        elif phase == "coordinators":
            handles["coordinator1"].activate_execution.remote = pause
        else:
            handles["coordinator1"].start_source_operators.remote = pause
    startup = asyncio.create_task(controller.start())
    if phase != "ready":
        await asyncio.wait_for(entered.wait(), 2)
        assert controller.state_machine.state is ControllerState.ACTIVATING
        if cut is not None:
            await controller._reduce_drain_event(
                DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, cut)
            )
        assert not [call for call in calls if len(call) > 1 and call[1] == "admit"]
        release.set()
    await asyncio.wait_for(startup, 2)
    target = 10 if cut is None else cut
    assert [call for call in calls if len(call) > 1 and call[1] == "admit"] == [
        ("coordinator0", "admit", target),
        ("coordinator1", "admit", target),
    ]
    if cut == 0 and phase != "sources":
        assert not any("source" in call for call in calls)
    expected_state = CoordinatorState.DRAINED if cut == 0 else CoordinatorState.DRAINING
    assert all(r.state_machine.state is expected_state for r in receivers.values())
    assert controller.state_machine.state is ControllerState.RUNNING


@pytest.mark.asyncio
async def test_failed_activation_never_admits():
    controller, handles, _, calls = harness()

    async def fail():
        raise RuntimeError("activation failed")

    handles["coordinator1"].activate_execution.remote = fail
    with pytest.raises(RuntimeError, match="activation failed"):
        await controller.start()
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    assert not any("admit" in call for call in calls)


@pytest.mark.asyncio
async def test_ready_receiver_rejection_does_not_poison_replay():
    _, _, receivers, calls = harness(1)
    receiver = receivers["coordinator0"]
    admission = DrainAdmission(1, 3)
    with pytest.raises(RuntimeError, match="drain requires"):
        await receiver.request_drain(admission)
    assert receiver._admission is None
    receiver.state_machine.require_transition(CoordinatorEvent.START)
    receiver.state_machine.require_transition(CoordinatorEvent.ACTIVATION_COMPLETE)
    await receiver.request_drain(admission)
    assert calls == [("coordinator0", "admit", 3)]


@pytest.mark.asyncio
async def test_receiver_duplicate_awaits_failed_application():
    _, _, receivers, _ = harness(1)
    receiver = receivers["coordinator0"]
    receiver.state_machine.require_transition(CoordinatorEvent.START)
    receiver.state_machine.require_transition(CoordinatorEvent.ACTIVATION_COMPLETE)
    entered, release = asyncio.Event(), asyncio.Event()

    async def fail(admission):
        entered.set()
        await release.wait()
        raise RuntimeError("install failed")

    receiver.executor.set_drain_boundary = fail
    admission = DrainAdmission(1, 3)
    first = asyncio.create_task(receiver.request_drain(admission))
    await entered.wait()
    second = asyncio.create_task(receiver.request_drain(admission))
    await asyncio.sleep(0)
    assert not second.done()
    release.set()
    outcomes = await asyncio.gather(first, second, return_exceptions=True)
    assert all(isinstance(outcome, RuntimeError) for outcome in outcomes)
    with pytest.raises(RuntimeError, match="install failed"):
        await receiver.request_drain(admission)


@pytest.mark.asyncio
async def test_concurrent_delivery_waits_for_one_application():
    controller, _, _, calls = harness(1)
    await controller.start()
    await asyncio.gather(
        *(controller._execution_lifecycle.deliver_current() for _ in range(10))
    )
    assert [call for call in calls if "admit" in call] == [
        ("coordinator0", "admit", 10)
    ]


@pytest.mark.asyncio
async def test_cancelled_admission_waiter_does_not_lose_late_failure():
    controller, handles, _, _ = harness(1)
    await controller.start()
    entered, release = asyncio.Event(), asyncio.Event()

    def fail_later(_admission):
        async def operation():
            entered.set()
            await release.wait()
            raise RuntimeError("late admission failure")

        return asyncio.create_task(operation())

    handles["coordinator0"].request_drain.remote = fail_later
    request = asyncio.create_task(
        controller._reduce_drain_event(
            DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 2)
        )
    )
    await entered.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    release.set()
    delivery = controller._execution_lifecycle._delivery
    assert delivery is not None
    with pytest.raises(RuntimeError, match="late admission failure"):
        await delivery[1]
    await asyncio.sleep(0)
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    assert not controller._execution_lifecycle._operations


@pytest.mark.asyncio
async def test_new_revision_completes_while_old_admission_waits():
    controller, handles, _, _ = harness(1)
    await controller.start()
    entered, release = asyncio.Event(), asyncio.Event()
    delivered = []

    async def receive(admission):
        delivered.append(admission.target)
        if admission.target == 7:
            entered.set()
            await release.wait()

    handles["coordinator0"].request_drain.remote = receive
    old = asyncio.create_task(
        controller._reduce_drain_event(
            DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 7)
        )
    )
    await entered.wait()
    await asyncio.wait_for(
        controller._reduce_drain_event(
            DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 3)
        ),
        2,
    )
    assert delivered == [7, 3]
    assert not old.done()
    release.set()
    await old
    await asyncio.sleep(0)
    assert not controller._execution_lifecycle._operations


@pytest.mark.asyncio
async def test_preflight_failure_enters_failure_lifecycle():
    controller, _, _, _ = harness(1)
    await controller.start()
    controller.spmd_manager.release_all_coordinator_handles()
    with pytest.raises(RuntimeError, match="Coordinator handle not set"):
        await controller._reduce_drain_event(
            DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 2)
        )
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    assert controller.state_machine.get_failures()["controller"].phase == "ADMISSION"


@pytest.mark.asyncio
async def test_admission_failure_reclaims_slow_peer_without_self_await():
    controller, handles, _, _ = harness(2)
    await controller.start()
    waiting = asyncio.Event()

    async def slow(_admission):
        waiting.set()
        await asyncio.Event().wait()

    async def fail(_admission):
        await waiting.wait()
        raise RuntimeError("peer failed")

    handles["coordinator0"].request_drain.remote = slow
    handles["coordinator1"].request_drain.remote = fail
    with pytest.raises(RuntimeError, match="peer failed"):
        await controller._reduce_drain_event(
            DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 2)
        )
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    assert not controller.spmd_manager._pending_coordinator_calls
    assert not controller._execution_lifecycle._operations
    controller._finalize_runtime.assert_awaited_once()


@pytest.mark.asyncio
async def test_reductions_before_delivery_task_starts_do_not_lose_terminal():
    controller, _, _, calls = harness(1)
    await controller._execution_lifecycle.fanout("activate_execution")
    controller.state_machine._state = ControllerState.RUNNING
    await asyncio.gather(
        controller._reduce_drain_event(DrainEvent(DrainEventKind.PERIODIC_REQUEST, 10)),
        controller._reduce_drain_event(
            DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 2)
        ),
    )
    assert ("coordinator0", "admit", 2) in calls


@pytest.mark.asyncio
async def test_resume_defers_terminal_until_every_coordinator_resumed():
    controller, handles, receivers, calls = harness()
    await controller.start()
    for receiver in receivers.values():
        receiver.synchronizer.report_worker_op_completed(0, "read", 10)
        notification = receiver._drained_component_notification
        assert notification is not None
        await notification
    await controller._reduce_drain_event(DrainEvent(DrainEventKind.DRAIN_COMPLETE, 10))
    await controller._reduce_drain_event(DrainEvent(DrainEventKind.SNAPSHOT_BEGIN, 10))
    await controller._reduce_drain_event(
        DrainEvent(DrainEventKind.CHECKPOINT_COMMITTED, 10)
    )
    entered, release = asyncio.Event(), asyncio.Event()
    original = handles["coordinator1"].resume.remote

    async def pause():
        entered.set()
        await release.wait()
        await original()

    handles["coordinator1"].resume.remote = pause
    continuation = asyncio.create_task(controller._resume_and_schedule_next_drain())
    await asyncio.wait_for(entered.wait(), 2)
    assert controller.state_machine.state is ControllerState.RESUMING
    await controller._reduce_drain_event(
        DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 12)
    )
    assert not any(len(call) == 3 and call[2] == 12 for call in calls)
    release.set()
    await asyncio.wait_for(continuation, 2)
    assert [call for call in calls if len(call) == 3 and call[2] == 12] == [
        ("coordinator0", "admit", 12),
        ("coordinator1", "admit", 12),
    ]


@pytest.mark.asyncio
async def test_failed_resume_does_not_open_next_gate():
    controller, handles, _, calls = harness(1)
    controller.state_machine._state = ControllerState.RUNNING
    controller._drain_boundary = DrainBoundary.from_committed_cut(2)

    async def fail():
        raise RuntimeError("resume failed")

    handles["coordinator0"].resume.remote = fail
    with pytest.raises(RuntimeError, match="resume failed"):
        await controller._resume_and_schedule_next_drain()
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    assert not any("admit" in call for call in calls)


@pytest.mark.asyncio
async def test_topology_readiness_cannot_manufacture_committed_progress():
    controller, _, _, _ = harness()
    controller._checkpointer = SimpleNamespace(interval_steps=10)
    controller._async_step_manager.get_all_spmd_steps = lambda: {
        "reader": SimpleNamespace(completed_step_count={"read": 25})
    }
    controller._drain_boundary = DrainBoundary.from_committed_cut(0)
    controller.state_machine._state = ControllerState.TOPOLOGY_REGISTERING
    await controller._on_all_topology_ready()
    assert controller._drain_boundary.committed_cut == 0
    assert controller.state_machine.state is ControllerState.READY


@pytest.mark.asyncio
@pytest.mark.parametrize("terminal", [False, True])
async def test_drained_save_commit_resume_or_complete(terminal):
    controller, _, receivers, calls = harness(1)
    controller._checkpointer = SimpleNamespace(save=AsyncMock())
    if terminal:
        controller._async_step_manager._config.max_steps = 10
    await controller.start()
    receiver = receivers["coordinator0"]
    receiver.synchronizer.report_worker_op_completed(0, "read", 10)
    notification = receiver._drained_component_notification
    assert notification is not None
    await notification
    await controller.report_coordinator_drained("coordinator0", controller._admission)
    await asyncio.wait_for(controller._checkpoint_task, 2)
    assert controller._drain_boundary.committed_cut == 10
    controller._checkpointer.save.assert_awaited_once()
    if terminal:
        assert (
            await controller.state_machine.wait_until_terminal(2)
            is ControllerState.COMPLETED
        )
        assert receiver.state_machine.state is CoordinatorState.DRAINED
        assert [call for call in calls if "admit" in call] == [
            ("coordinator0", "admit", 10)
        ]
    else:
        assert controller.state_machine.state is ControllerState.RUNNING
        assert receiver.state_machine.state is CoordinatorState.DRAINING
        assert [call for call in calls if "admit" in call] == [
            ("coordinator0", "admit", 10),
            ("coordinator0", "admit", 20),
        ]


@pytest.mark.asyncio
async def test_failed_save_is_visible_and_never_resumes():
    controller, _, receivers, calls = harness(1)
    controller._checkpointer = SimpleNamespace(
        save=AsyncMock(side_effect=RuntimeError("save failed"))
    )
    await controller.start()
    receiver = receivers["coordinator0"]
    receiver.synchronizer.report_worker_op_completed(0, "read", 10)
    notification = receiver._drained_component_notification
    assert notification is not None
    await notification
    await controller.report_coordinator_drained("coordinator0", controller._admission)
    with pytest.raises(RuntimeError, match="save failed"):
        await asyncio.wait_for(controller._checkpoint_task, 2)
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    assert controller._drain_boundary.committed_cut is None
    assert [call for call in calls if "admit" in call] == [
        ("coordinator0", "admit", 10)
    ]


@pytest.mark.asyncio
async def test_restore_precedes_layout_and_admits_from_committed_cut():
    controller, _, _, calls = harness(1)

    async def restore(reference, *, restore_options=None):
        assert reference == "latest"
        assert restore_options is None
        assert controller.state_machine.state is ControllerState.ACTIVATING
        assert not calls
        calls.append(("restore",))
        controller._drain_boundary = DrainBoundary.from_committed_cut(17)
        return 17

    controller._checkpointer = SimpleNamespace(restore=restore)
    assert await controller.start("latest") == 17
    assert calls[:2] == [("restore",), ("layout",)]
    assert calls[-1] == ("coordinator0", "admit", 27)


@pytest.mark.asyncio
async def test_restore_rejects_running_graph_before_io():
    controller, _, _, _ = harness(1)
    controller._checkpointer = SimpleNamespace(restore=AsyncMock())
    controller.state_machine._state = ControllerState.RUNNING
    with pytest.raises(RuntimeError, match="pre-execution"):
        await controller.restore_checkpoint()
    controller._checkpointer.restore.assert_not_awaited()


@pytest.mark.asyncio
async def test_admission_rpc_failure_enters_failed_lifecycle():
    controller, handles, _, calls = harness(1)
    await controller.start()
    failed = AsyncMock(side_effect=RuntimeError("admission delivery failed"))
    handles["coordinator0"].request_drain.remote = failed
    with pytest.raises(RuntimeError, match="admission delivery failed"):
        await controller._reduce_drain_event(
            DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 2)
        )
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    await controller._execution_lifecycle.deliver_current()
    failed.assert_awaited_once()
    assert [call for call in calls if "admit" in call] == [
        ("coordinator0", "admit", 10)
    ]


@pytest.mark.asyncio
async def test_checkpoint_requires_configured_owner():
    controller, _, _, _ = harness(1)
    controller.state_machine._state = ControllerState.RUNNING
    with pytest.raises(RuntimeError, match="configured checkpointer"):
        await controller._execution_lifecycle.checkpoint(3)
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )


@pytest.mark.asyncio
async def test_terminal_shortening_progresses_while_old_coordinator_rpc_waits():
    controller, handles, receivers, calls = harness(1)
    await controller._execution_lifecycle.fanout("activate_execution")
    controller.state_machine._state = ControllerState.RUNNING
    entered, release = asyncio.Event(), asyncio.Event()
    original = handles["coordinator0"].request_drain.remote

    async def delayed_reply(admission):
        await original(admission)
        if admission.target == 10:
            entered.set()
            await release.wait()

    handles["coordinator0"].request_drain.remote = delayed_reply
    periodic = asyncio.create_task(
        controller._reduce_drain_event(DrainEvent(DrainEventKind.PERIODIC_REQUEST, 10))
    )
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await asyncio.wait_for(
            controller._reduce_drain_event(
                DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 2)
            ),
            2,
        )
        assert receivers["coordinator0"].synchronizer.drain_step_count == 2
        assert not controller._drain_boundary_lock.locked()
        assert not periodic.done()
    finally:
        release.set()
        await asyncio.wait_for(periodic, 2)
    assert [call for call in calls if "admit" in call] == [
        ("coordinator0", "admit", 10),
        ("coordinator0", "admit", 2),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("export_on_failure", [False, True])
async def test_failure_and_cancellation_respect_export_on_failure(
    tmp_path, export_on_failure
):
    from fluxway.profiler import ProfilerConfig, ProfilerRuntimeFactory

    # 1. Failure path
    fail_cfg = ProfilerConfig(
        trace_dir=str(tmp_path),
        run_id="fail-test",
        export_on_failure=export_on_failure,
    )
    controller, handles, _, _ = harness(1)
    controller._profiler_config = fail_cfg
    controller._profiler_runtime = ProfilerRuntimeFactory.from_config(
        fail_cfg, process_name="controller"
    )
    await controller.start()
    handles["coordinator0"].request_drain.remote = AsyncMock(
        side_effect=RuntimeError("boom")
    )
    with pytest.raises(RuntimeError, match="boom"):
        await controller._reduce_drain_event(
            DrainEvent(DrainEventKind.TERMINAL_OBSERVATION, 2)
        )
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    if export_on_failure:
        controller._finalize_runtime.assert_awaited_once_with(
            export_profiler_trace=True,
            best_effort_profiler_export=True,
        )
    else:
        controller._finalize_runtime.assert_awaited_once_with(
            export_profiler_trace=False
        )

    # 2. Cancellation path
    cancel_cfg = ProfilerConfig(
        trace_dir=str(tmp_path),
        run_id="cancel-test",
        export_on_failure=export_on_failure,
    )
    controller_cancel, _, _, _ = harness(1)
    controller_cancel._profiler_config = cancel_cfg
    controller_cancel._profiler_runtime = ProfilerRuntimeFactory.from_config(
        cancel_cfg, process_name="controller"
    )
    await controller_cancel.start()
    await controller_cancel._execution_lifecycle.cancel()
    assert (
        await controller_cancel.state_machine.wait_until_terminal(2)
        is ControllerState.CANCELLED
    )
    if export_on_failure:
        controller_cancel._finalize_runtime.assert_awaited_once_with(
            export_profiler_trace=True,
            best_effort_profiler_export=True,
        )
    else:
        controller_cancel._finalize_runtime.assert_awaited_once_with(
            export_profiler_trace=False
        )


@pytest.mark.asyncio
async def test_cancel_preserves_failure_and_reuses_terminal_cleanup():
    from fluxway.control_plane.errors import ExecutionFailedError

    controller, *_ = harness(1)
    lifecycle = controller._execution_lifecycle
    await lifecycle.fail(ValueError("producer failed"), "EXECUTE")
    assert (
        await controller.state_machine.wait_until_terminal(2) is ControllerState.FAILED
    )
    with pytest.raises(ExecutionFailedError) as error:
        try:
            await controller.wait_for_completion()
        finally:
            await lifecycle.cancel()
    assert error.value.__context__ is None
    await lifecycle.cancel()
    controller._finalize_runtime.assert_awaited_once()


@pytest.mark.asyncio
async def test_first_cancel_reports_cleanup_failure_only_once():
    from fluxway.control_plane.errors import ExecutionFailedError

    controller, *_ = harness(1)
    controller._finalize_runtime.side_effect = ValueError("cleanup failed")
    with pytest.raises(ExecutionFailedError, match="cleanup failed"):
        await controller.stop()
    await controller.stop()
    controller._finalize_runtime.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [None, 10.0])
async def test_waiter_cancellation_is_isolated(timeout):
    from fluxway.control_plane.execution import GraphExecution

    result = asyncio.get_running_loop().create_future()
    handle = SimpleNamespace(
        wait_for_completion=SimpleNamespace(remote=lambda _: result)
    )
    execution = GraphExecution(handle, None, None)
    first, second = [asyncio.create_task(execution.wait(timeout)) for _ in range(2)]
    await asyncio.sleep(0)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    result.set_result(True)
    await second
    await execution.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "failed", "cancelled"])
async def test_stop_response_does_not_overwrite_pending_completion(outcome):
    from fluxway.control_plane.execution import GraphExecution

    result = asyncio.get_running_loop().create_future()
    waiting = asyncio.Event()

    async def completion(_):
        waiting.set()
        return await result

    handle = SimpleNamespace(
        wait_for_completion=SimpleNamespace(remote=completion),
        stop=SimpleNamespace(remote=AsyncMock()),
    )
    execution = GraphExecution(handle, None, None)
    pending = asyncio.create_task(execution.wait())
    await waiting.wait()
    await execution.cancel()
    assert not result.done()
    if outcome == "completed":
        result.set_result(True)
        await pending
        await execution.wait()
        return
    if outcome == "failed":
        result.set_exception(ValueError("producer failed"))
        expected = ValueError
    else:
        result.cancel()
        expected = asyncio.CancelledError
    with pytest.raises(expected):
        await pending
    with pytest.raises(expected):
        await execution.wait()


@pytest.mark.asyncio
async def test_report_spmd_completed_waits_for_all_spmds():
    controller, _, _, _ = harness(2)
    controller.state_machine._state = ControllerState.RUNNING
    controller._heartbeat_manager = SimpleNamespace(
        get_coordinator_heartbeat=AsyncMock(return_value=object())
    )

    await controller.report_spmd_completed("coordinator0")
    assert controller.state_machine.state is ControllerState.RUNNING

    with pytest.raises(ValueError, match="Unknown SPMD"):
        await controller.report_spmd_completed("nonexistent")

    await controller.report_spmd_completed("coordinator1")
    assert controller.state_machine.state in (
        ControllerState.COMPLETING,
        ControllerState.COMPLETED,
    )


@pytest.mark.asyncio
async def test_cancel_racing_concurrent_failing_transition_does_not_raise():
    controller, *_ = harness(1)
    controller.state_machine._state = ControllerState.RUNNING
    cleanup_gate = asyncio.Event()
    original_finalize = controller._finalize_runtime

    async def slow_finalize(*args, **kwargs):
        await cleanup_gate.wait()
        return await original_finalize(*args, **kwargs)

    controller._finalize_runtime = AsyncMock(side_effect=slow_finalize)
    orig_trigger = controller.state_machine.trigger_event

    async def racing_trigger(event, **kwargs):
        if event.name == "CANCEL":
            await controller._execution_lifecycle.fail(ValueError("boom"), "RUNTIME")
            return False
        return await orig_trigger(event, **kwargs)

    controller.state_machine.trigger_event = racing_trigger  # type: ignore[method-assign]

    cancel_task = asyncio.create_task(controller._execution_lifecycle.cancel())
    await asyncio.sleep(0)
    cleanup_gate.set()
    await cancel_task
    assert controller.state_machine.state is ControllerState.FAILED


@pytest.mark.asyncio
async def test_initial_scan_overlaps_ready_but_dispatch_waits_for_activation():
    controller, _, _, _ = harness()
    controller._ready_event.clear()
    controller.initialize = AsyncMock()
    controller._source_control = SimpleNamespace(
        config=SimpleNamespace(prefetch_initial_window=True)
    )
    prepared = asyncio.Event()
    activation = object()

    async def prepare():
        prepared.set()
        return activation

    controller.prepare_source_scan = prepare
    controller.publish_source_layout = AsyncMock()
    controller._source_layout_target = lambda: ("reader", "read", None)
    startup = asyncio.create_task(controller.start())
    await asyncio.wait_for(prepared.wait(), 2)
    controller.publish_source_layout.assert_not_called()
    controller._ready_event.set()
    await asyncio.wait_for(startup, 2)
    controller.publish_source_layout.assert_awaited_once_with(
        "reader", "read", activation
    )


@pytest.mark.asyncio
async def test_initial_scan_prefetch_propagates_original_error_immediately():
    controller, _, _, _ = harness()
    controller._ready_event.clear()
    controller.initialize = AsyncMock()
    controller._source_control = SimpleNamespace(
        config=SimpleNamespace(prefetch_initial_window=True)
    )

    async def fail_prepare():
        raise ValueError("invalid source binding")

    controller.prepare_source_scan = fail_prepare
    with pytest.raises(ValueError, match="invalid source binding"):
        await asyncio.wait_for(controller.start(), 2)


@pytest.mark.asyncio
async def test_prefetch_rechecks_ready_after_slow_scan():
    controller, _, _, _ = harness()
    ready_checked = asyncio.Event()
    controller._ready_event.set()
    lifecycle = controller._execution_lifecycle
    require_state = lifecycle.require_state

    def check(state):
        require_state(state)
        ready_checked.set()

    async def scan():
        await ready_checked.wait()
        controller.state_machine._state = ControllerState.FAILED
        return object()

    lifecycle.require_state = check
    controller.prepare_source_scan = scan
    scan_task = asyncio.create_task(lifecycle._wait_ready_with_source_prefetch())
    with pytest.raises(RuntimeError, match=ControllerState.READY.value):
        await asyncio.wait_for(scan_task, 2)


@pytest.mark.asyncio
async def test_failed_ready_cancels_pending_prefetch():
    controller, _, _, _ = harness()
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def scan():
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    controller.prepare_source_scan = scan
    scan_task = asyncio.create_task(
        controller._execution_lifecycle._wait_ready_with_source_prefetch()
    )
    await entered.wait()
    controller.state_machine._state = ControllerState.FAILED
    controller._ready_event.set()
    with pytest.raises(RuntimeError, match=ControllerState.READY.value):
        await asyncio.wait_for(scan_task, 2)
    assert cancelled.is_set()


@pytest.mark.asyncio
async def test_prefetch_skips_already_planned_windows():
    controller, _, _, calls = harness()
    controller._source_control = SimpleNamespace(
        config=SimpleNamespace(prefetch_initial_window=True)
    )
    controller._ingestion_planner.latest_window = object()
    controller.prepare_source_scan = AsyncMock()
    await controller.start()
    controller.prepare_source_scan.assert_not_called()
    assert calls.count(("layout",)) == 1
