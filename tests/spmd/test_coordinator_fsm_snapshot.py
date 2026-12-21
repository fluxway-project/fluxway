"""
Unit tests for CoordinatorStateMachine snapshot-related transitions.

Proves that DRAINING and SNAPSHOTTING states are correctly entered/exited,
and that BLOCK/UNBLOCK events are rejected during drain/snapshot.
"""

from unittest.mock import MagicMock

from fluxway.common.types import CoordinatorEvent, CoordinatorState, ExecutionFailure
from fluxway.spmd_runtime.coordinator.state_machine.coordinator_fsm import (
    CoordinatorStateMachine,
)


def _make_fsm() -> tuple[CoordinatorStateMachine, MagicMock]:
    coordinator = MagicMock()
    coordinator.spmd_id = "test_spmd"
    coordinator._submit_coordinator_effect.side_effect = (
        lambda operation, args=(), **_: operation(*args)
    )
    fsm = CoordinatorStateMachine(coordinator)
    # Advance to RUNNING so snapshot path is reachable
    fsm.trigger(CoordinatorEvent.INIT_COMPLETE)  # INITIALIZING → READY
    fsm.trigger(CoordinatorEvent.START)  # READY → RUNNING
    fsm.trigger(CoordinatorEvent.ACTIVATION_COMPLETE)
    assert fsm.state == CoordinatorState.RUNNING
    return fsm, coordinator


def _worker_failure() -> ExecutionFailure:
    return ExecutionFailure(
        spmd_id="test_spmd",
        rank=0,
        op_name=None,
        step=None,
        phase="WORKER_EXECUTION",
        exception_type="RuntimeError",
        message="crash",
        traceback=None,
    )


class TestSnapshotHappyPath:
    def test_running_to_draining(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        assert fsm.state == CoordinatorState.DRAINING

    def test_draining_to_drained(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        assert fsm.state == CoordinatorState.DRAINED

    def test_drained_to_snapshotting(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        fsm.trigger(CoordinatorEvent.SNAPSHOT_REQUESTED)
        assert fsm.state == CoordinatorState.SNAPSHOTTING

    def test_snapshotting_to_running(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        fsm.trigger(CoordinatorEvent.SNAPSHOT_REQUESTED)
        fsm.trigger(CoordinatorEvent.RESUME)
        assert fsm.state == CoordinatorState.RUNNING

    def test_snapshotting_can_reenter_draining_for_terminal_shorten(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        fsm.trigger(CoordinatorEvent.SNAPSHOT_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        assert fsm.state == CoordinatorState.DRAINING

    def test_drained_to_running_no_snapshot(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        fsm.trigger(CoordinatorEvent.RESUME)
        assert fsm.state == CoordinatorState.RUNNING

    def test_restore_round_trip_requires_ready_before_start(self):
        fsm = CoordinatorStateMachine(MagicMock(spmd_id="test_spmd"))
        fsm.require_transition(CoordinatorEvent.INIT_COMPLETE)
        fsm.require_transition(CoordinatorEvent.RESTORE_REQUESTED)
        state = fsm.state
        assert state is CoordinatorState.RESTORING
        assert not fsm.trigger(CoordinatorEvent.START)
        fsm.require_transition(CoordinatorEvent.RESTORE_COMPLETE)
        state = fsm.state
        assert state is CoordinatorState.READY
        fsm.require_transition(CoordinatorEvent.START)
        fsm.require_transition(CoordinatorEvent.ACTIVATION_COMPLETE)
        assert fsm.state is CoordinatorState.RUNNING

    def test_repeated_drain_admission_is_state_owned(self):
        fsm, _ = _make_fsm()
        assert fsm.admit_drain() is True
        assert fsm.admit_drain() is False
        fsm.require_transition(CoordinatorEvent.DRAIN_COMPLETE)
        assert fsm.admit_drain() is False


class TestSnapshotErrorPaths:
    def test_running_worker_error_fails_collective(self):
        fsm, coordinator = _make_fsm()
        failure = _worker_failure()
        fsm.trigger(CoordinatorEvent.WORKER_ERROR, failure=failure)
        assert fsm.state == CoordinatorState.ERROR
        coordinator._report_error.assert_called_once_with(failure)
        coordinator._recover_worker.assert_not_called()

    def test_blocked_worker_error_fails_collective(self):
        fsm, coordinator = _make_fsm()
        fsm.trigger(CoordinatorEvent.BLOCK_REQUESTED)
        failure = _worker_failure()
        fsm.trigger(CoordinatorEvent.WORKER_ERROR, failure=failure)
        assert fsm.state == CoordinatorState.ERROR
        coordinator._report_error.assert_called_once_with(failure)
        coordinator._recover_worker.assert_not_called()

    def test_draining_worker_error_goes_to_error(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        failure = _worker_failure()
        fsm.trigger(CoordinatorEvent.WORKER_ERROR, failure=failure)
        assert fsm.state == CoordinatorState.ERROR
        assert fsm.failure is failure

    def test_snapshotting_worker_error_goes_to_error(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        fsm.trigger(CoordinatorEvent.SNAPSHOT_REQUESTED)
        failure = _worker_failure()
        fsm.trigger(CoordinatorEvent.WORKER_ERROR, failure=failure)
        assert fsm.state == CoordinatorState.ERROR
        assert fsm.failure is failure

    def test_snapshotting_failure_goes_to_error(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        fsm.trigger(CoordinatorEvent.SNAPSHOT_REQUESTED)
        fsm.trigger(CoordinatorEvent.SNAPSHOT_FAILED)
        assert fsm.state == CoordinatorState.ERROR
        assert fsm.failure is not None
        assert fsm.failure.phase == "SNAPSHOT"
        assert fsm.failure.exception_type == "SnapshotFailed"


class TestBlockGuard:
    def test_block_requested_ignored_during_draining(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        result = fsm.trigger(CoordinatorEvent.BLOCK_REQUESTED)
        assert result is False
        assert fsm.state == CoordinatorState.DRAINING

    def test_unblock_requested_ignored_during_draining(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        result = fsm.trigger(CoordinatorEvent.UNBLOCK_REQUESTED)
        assert result is False
        assert fsm.state == CoordinatorState.DRAINING

    def test_block_requested_ignored_during_snapshotting(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        fsm.trigger(CoordinatorEvent.SNAPSHOT_REQUESTED)
        result = fsm.trigger(CoordinatorEvent.BLOCK_REQUESTED)
        assert result is False
        assert fsm.state == CoordinatorState.SNAPSHOTTING

    def test_unblock_requested_ignored_during_snapshotting(self):
        fsm, _ = _make_fsm()
        fsm.trigger(CoordinatorEvent.DRAIN_REQUESTED)
        fsm.trigger(CoordinatorEvent.DRAIN_COMPLETE)
        fsm.trigger(CoordinatorEvent.SNAPSHOT_REQUESTED)
        result = fsm.trigger(CoordinatorEvent.UNBLOCK_REQUESTED)
        assert result is False
        assert fsm.state == CoordinatorState.SNAPSHOTTING
