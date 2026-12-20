from __future__ import annotations

import asyncio
import time
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from fluxway import OperatorSpec
from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.common.types import (
    CoordinatorEvent,
    CoordinatorStatus,
    CoordinatorState,
    ExecutionFailure,
    WorkerHeartbeat,
    WorkerStatus,
)
from fluxway.spmd_runtime.coordinator.coordinator import SPMDCoordinator
from fluxway.spmd_runtime.coordinator.state_machine.coordinator_fsm import (
    CoordinatorStateMachine,
)
from tests.compiled_graph_fixtures import single_spmd_config


def _failure(
    *,
    rank: int | None = 0,
    phase: str = "LOCAL_STEP_PLAN",
    exception_type: str = "RuntimeError",
    message: str = "worker failed",
) -> ExecutionFailure:
    return ExecutionFailure(
        spmd_id="dense",
        rank=rank,
        op_name="train" if rank is not None else None,
        step=3 if rank is not None else None,
        phase=phase,
        exception_type=exception_type,
        message=message,
        traceback="traceback",
    )


def _running_fsm() -> tuple[CoordinatorStateMachine, MagicMock]:
    coordinator = MagicMock()
    coordinator.spmd_id = "dense"
    coordinator._submit_coordinator_effect.side_effect = (
        lambda operation, args=(), **_: operation(*args)
    )
    fsm = CoordinatorStateMachine(coordinator)
    assert fsm.trigger(CoordinatorEvent.INIT_COMPLETE)
    assert fsm.trigger(CoordinatorEvent.START)
    assert fsm.trigger(CoordinatorEvent.ACTIVATION_COMPLETE)
    assert fsm.state is CoordinatorState.RUNNING
    return fsm, coordinator


def _coordinator() -> tuple[Any, MagicMock]:
    controller = MagicMock()
    config = single_spmd_config(
        name="coordinator-failure-channel",
        spmd_id="dense",
        mesh=DeviceMesh(("worker",), (1,)),
        operators={"train": OperatorSpec(name="train")},
    )
    coordinator = SPMDCoordinator.__ray_actor_class__(  # type: ignore[reportAttributeAccessIssue]
        spmd_id="dense",
        config=config,
        placement_group=object(),
        worker_bundle_indices=[0],
        controller_handle=controller,
        graph_topology={},
        worker_resource={"CPU": 0},
        expected_node_ids=["node-a"],
    )
    assert coordinator.state_machine.trigger(CoordinatorEvent.INIT_COMPLETE)
    assert coordinator.state_machine.trigger(CoordinatorEvent.START)
    assert coordinator.state_machine.trigger(CoordinatorEvent.ACTIVATION_COMPLETE)
    coordinator._submit_coordinator_effect = lambda operation, args=(), **_: operation(
        *args
    )
    return coordinator, controller


def test_worker_error_preserves_structured_failure_as_the_only_error_fact() -> None:
    fsm, coordinator = _running_fsm()
    failure = _failure()

    assert fsm.trigger(CoordinatorEvent.WORKER_ERROR, failure=failure)

    assert fsm.state is CoordinatorState.ERROR
    assert fsm.failure is failure
    assert fsm.get_worker_failures() == {0: failure}
    assert not hasattr(fsm, "get_error_message")
    coordinator._report_error.assert_called_once_with(failure)


def test_rejected_worker_failure_does_not_mutate_fsm_error_facts() -> None:
    fsm, _ = _running_fsm()

    with pytest.raises(ValueError, match="requires a worker rank"):
        fsm.trigger(CoordinatorEvent.WORKER_ERROR, failure=_failure(rank=None))

    assert fsm.state is CoordinatorState.RUNNING
    assert fsm.failure is None
    assert fsm.get_worker_failures() == {}

    failure = _failure()
    assert fsm.trigger(CoordinatorEvent.WORKER_ERROR, failure=failure)
    assert fsm.failure is failure


@pytest.mark.parametrize(
    "initial_state",
    (CoordinatorState.INITIALIZING, CoordinatorState.READY),
)
def test_worker_failure_fails_coordinator_before_running(
    initial_state: CoordinatorState,
) -> None:
    coordinator = MagicMock()
    coordinator.spmd_id = "dense"
    coordinator._submit_coordinator_effect.side_effect = (
        lambda operation, args=(), **_: operation(*args)
    )
    fsm = CoordinatorStateMachine(coordinator)
    if initial_state is CoordinatorState.READY:
        assert fsm.trigger(CoordinatorEvent.INIT_COMPLETE)
    assert fsm.state is initial_state
    failure = _failure()

    assert fsm.trigger(CoordinatorEvent.WORKER_ERROR, failure=failure)

    assert fsm.state is CoordinatorState.ERROR
    assert fsm.failure is failure
    coordinator._report_error.assert_called_once_with(failure)


def test_coordinator_receive_worker_failure_reports_the_same_structured_fact() -> None:
    coordinator, controller = _coordinator()
    failure = _failure()

    coordinator.receive_worker_failure(0, failure)

    assert coordinator.state_machine.state is CoordinatorState.ERROR
    assert coordinator.state_machine.failure is failure
    assert coordinator.state_machine.get_worker_failures() == {0: failure}
    controller.report_spmd_error.remote.assert_called_once_with("dense", failure)


@pytest.mark.asyncio
async def test_worker_failure_notifies_registered_coordinator_components() -> None:
    coordinator, _ = _coordinator()
    component = MagicMock()
    component.component_id = "dense:train"
    component.on_state = AsyncMock()
    component.checkpoint_state.return_value = {}
    coordinator.coordinator_components.register(component)

    coordinator.receive_worker_failure(0, _failure())
    await coordinator._wait_for_coordinator_component_notifications()

    component.on_state.assert_awaited_once_with(CoordinatorState.ERROR)


@pytest.mark.asyncio
async def test_coordinator_retains_error_component_task_until_lifecycle_join() -> None:
    coordinator, _ = _coordinator()
    release = asyncio.Event()
    component = MagicMock()
    component.component_id = "dense:train"

    async def on_state(state):
        assert state is CoordinatorState.ERROR
        await release.wait()

    component.on_state = on_state
    component.checkpoint_state.return_value = {}
    coordinator.coordinator_components.register(component)

    coordinator.receive_worker_failure(0, _failure())
    await asyncio.sleep(0)
    assert len(coordinator._coordinator_component_notification_tasks) == 1
    release.set()
    await coordinator._wait_for_coordinator_component_notifications()
    assert coordinator._coordinator_component_notification_tasks == set()


def test_worker_failure_propagates_controller_report_submission_error() -> None:
    coordinator, controller = _coordinator()
    failure = _failure()
    controller.report_spmd_error.remote.side_effect = RuntimeError(
        "controller unavailable"
    )

    with pytest.raises(RuntimeError, match="controller unavailable"):
        coordinator.receive_worker_failure(0, failure)

    assert coordinator.state_machine.state is CoordinatorState.ERROR
    assert coordinator.state_machine.failure is failure


def test_coordinator_status_exposes_structured_failures() -> None:
    coordinator, _ = _coordinator()
    failure = _failure()
    coordinator.receive_worker_failure(0, failure)

    status = coordinator.get_status()

    assert status["failure"] is failure
    assert status["worker_failures"] == {0: failure}
    assert status["worker_failures"][0] is failure
    assert "error_workers" not in status


def test_worker_heartbeat_failure_uses_the_structured_failure_channel() -> None:
    coordinator, controller = _coordinator()
    failure = _failure()
    heartbeat = WorkerHeartbeat(
        rank=0,
        timestamp=1.0,
        status=WorkerStatus.ERROR,
        failure=failure,
    )

    coordinator.receive_worker_heartbeat(0, heartbeat)

    assert coordinator.state_machine.state is CoordinatorState.ERROR
    assert coordinator.state_machine.failure is failure
    assert coordinator._worker_heartbeats == {0: heartbeat}
    assert not coordinator._workers_ready
    controller.report_spmd_error.remote.assert_called_once_with("dense", failure)


def test_coordinator_heartbeat_exposes_failure_only_in_error_state() -> None:
    coordinator, controller = _coordinator()
    coordinator._worker_heartbeat_times[0] = time.time()

    coordinator.heartbeat_manager._send_heartbeat()

    healthy = controller.receive_coordinator_heartbeat.remote.call_args.args[0]
    assert healthy.status is CoordinatorStatus.HEALTHY
    assert healthy.failure is None

    failure = _failure()
    coordinator.receive_worker_failure(0, failure)
    coordinator.heartbeat_manager._send_heartbeat()

    failed = controller.receive_coordinator_heartbeat.remote.call_args.args[0]
    assert failed.status is CoordinatorStatus.ERROR
    assert failed.failure is failure


def test_running_worker_heartbeat_timeout_fails_immediately() -> None:
    coordinator, controller = _coordinator()
    coordinator._worker_heartbeat_times[0] = (
        time.time()
        - coordinator.heartbeat_manager._heartbeat_config.heartbeat_timeout_s
        - 1.0
    )

    coordinator.heartbeat_manager._send_heartbeat()

    failure = coordinator.state_machine.failure
    assert failure is not None
    assert failure.spmd_id == "dense"
    assert failure.rank == 0
    assert failure.phase == "WORKER_HEARTBEAT"
    assert failure.exception_type == "WorkerHeartbeatTimeout"
    assert coordinator.state_machine.state is CoordinatorState.ERROR
    controller.report_spmd_error.remote.assert_called_once_with("dense", failure)
    heartbeat = controller.receive_coordinator_heartbeat.remote.call_args.args[0]
    assert heartbeat.status is CoordinatorStatus.ERROR
    assert heartbeat.failure is failure


def test_snapshotting_worker_heartbeat_timeout_does_not_fail_coordinator() -> None:
    coordinator, controller = _coordinator()
    assert coordinator.state_machine.trigger(CoordinatorEvent.DRAIN_REQUESTED)
    assert coordinator.state_machine.trigger(CoordinatorEvent.DRAIN_COMPLETE)
    assert coordinator.state_machine.trigger(CoordinatorEvent.SNAPSHOT_REQUESTED)
    assert coordinator.state_machine.state is CoordinatorState.SNAPSHOTTING
    coordinator._worker_heartbeat_times[0] = (
        time.time()
        - coordinator.heartbeat_manager._heartbeat_config.heartbeat_timeout_s
        - 1.0
    )

    coordinator.heartbeat_manager._send_heartbeat()

    assert coordinator.state_machine.failure is None
    assert coordinator.state_machine.state is CoordinatorState.SNAPSHOTTING
    controller.report_spmd_error.remote.assert_not_called()


@pytest.mark.parametrize(
    "live_state",
    (CoordinatorState.READY, CoordinatorState.BLOCKED),
)
def test_worker_heartbeat_timeout_fails_other_live_states(
    live_state: CoordinatorState,
) -> None:
    coordinator, controller = _coordinator()
    if live_state is CoordinatorState.READY:
        coordinator.state_machine.reset()
        assert coordinator.state_machine.trigger(CoordinatorEvent.INIT_COMPLETE)
    else:
        assert coordinator.state_machine.trigger(CoordinatorEvent.BLOCK_REQUESTED)
    assert coordinator.state_machine.state is live_state
    coordinator._worker_heartbeat_times[0] = (
        time.time()
        - coordinator.heartbeat_manager._heartbeat_config.heartbeat_timeout_s
        - 1.0
    )

    coordinator.heartbeat_manager._send_heartbeat()

    failure = coordinator.state_machine.failure
    assert failure is not None
    assert failure.phase == "WORKER_HEARTBEAT"
    assert failure.exception_type == "WorkerHeartbeatTimeout"
    assert coordinator.state_machine.state is CoordinatorState.ERROR
    controller.report_spmd_error.remote.assert_called_once_with("dense", failure)


def test_initializing_worker_heartbeat_age_is_governed_by_init_timeout() -> None:
    coordinator, controller = _coordinator()
    coordinator.state_machine.reset()
    coordinator._worker_heartbeat_times[0] = (
        time.time()
        - coordinator.heartbeat_manager._heartbeat_config.heartbeat_timeout_s
        - 1.0
    )

    coordinator.heartbeat_manager._send_heartbeat()

    assert coordinator.state_machine.state is CoordinatorState.INITIALIZING
    assert coordinator.state_machine.failure is None
    controller.report_spmd_error.remote.assert_not_called()
    heartbeat = controller.receive_coordinator_heartbeat.remote.call_args.args[0]
    assert heartbeat.status is CoordinatorStatus.WARNING
    assert heartbeat.failure is None


@pytest.mark.asyncio
async def test_coordinator_initialization_exception_preserves_exception_context(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "ray.get_runtime_context", lambda: MagicMock(current_actor=None)
    )
    coordinator, controller = _coordinator()
    coordinator.state_machine.reset()
    coordinator.executor.start_workers = AsyncMock(
        side_effect=RuntimeError("startup boom")
    )

    with pytest.raises(RuntimeError, match="startup boom"):
        await coordinator.initialize()

    failure = coordinator.state_machine.failure
    assert failure is not None
    assert failure.spmd_id == "dense"
    assert failure.rank is None
    assert failure.phase == "COORDINATOR_INITIALIZATION"
    assert failure.exception_type == "RuntimeError"
    assert failure.message == "startup boom"
    assert failure.traceback is not None
    assert "RuntimeError: startup boom" in failure.traceback
    controller.report_spmd_error.remote.assert_called_once_with("dense", failure)


def test_coordinator_initialization_timeout_is_a_named_structured_failure() -> None:
    coordinator, controller = _coordinator()
    coordinator.state_machine.reset()
    coordinator.heartbeat_manager._init_start_time = (
        time.time() - coordinator.heartbeat_manager._init_timeout - 1.0
    )
    coordinator.heartbeat_manager._send_heartbeat = MagicMock()

    coordinator.heartbeat_manager._tick()

    failure = coordinator.state_machine.failure
    assert failure is not None
    assert failure.phase == "COORDINATOR_INITIALIZATION"
    assert failure.exception_type == "WorkerInitializationTimeout"
    assert "0/1 workers reported" in failure.message
    assert failure.traceback is None
    controller.report_spmd_error.remote.assert_called_once_with("dense", failure)


def test_worker_heartbeat_reports_readiness_without_starting_execution() -> None:
    coordinator, _ = _coordinator()
    coordinator.state_machine._state = CoordinatorState.READY
    coordinator.receive_worker_heartbeat(
        0, WorkerHeartbeat(rank=0, timestamp=1.0, status=WorkerStatus.RUNNING)
    )
    assert coordinator._workers_ready
    assert coordinator._topology_ready
    assert coordinator.state_machine.state is CoordinatorState.READY


@pytest.mark.asyncio
async def test_async_heartbeat_timeout_delivers_error_and_component_transition() -> (
    None
):
    coordinator, controller = _coordinator()
    coordinator.state_machine._state = CoordinatorState.RUNNING
    coordinator._worker_heartbeat_times[0] = time.time() - 10.0
    coordinator.heartbeat_manager._heartbeat_config.heartbeat_interval_s = 0.02
    coordinator.heartbeat_manager._heartbeat_config.heartbeat_timeout_s = 0.05
    coordinator.heartbeat_manager._loop._interval_s = 0.02

    observed_states: list[CoordinatorState] = []

    async def _on_state_change(state: CoordinatorState) -> None:
        observed_states.append(state)

    dummy_registry = MagicMock()
    dummy_registry.component_ids = ("dummy-component",)
    dummy_registry.notify_state = _on_state_change
    coordinator._coordinator_components = dummy_registry
    await coordinator._effect_scheduler.start()
    coordinator.heartbeat_manager.start(time.time())
    try:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            if (
                coordinator.state_machine.state is CoordinatorState.ERROR
                and controller.report_spmd_error.remote.called
                and CoordinatorState.ERROR in observed_states
            ):
                break
            await asyncio.sleep(0.01)
    finally:
        await coordinator.heartbeat_manager.stop()
        await coordinator._effect_scheduler.close()

    assert coordinator.state_machine.state is CoordinatorState.ERROR
    failure = coordinator.state_machine.failure
    assert failure is not None
    assert failure.exception_type == "WorkerHeartbeatTimeout"
    controller.report_spmd_error.remote.assert_called_once_with("dense", failure)
    assert CoordinatorState.ERROR in observed_states
