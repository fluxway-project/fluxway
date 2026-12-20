"""
CoordinatorStateMachine for managing SPMD Coordinator lifecycle.

State transitions:
- INITIALIZING -> READY (on INIT_COMPLETE)
- INITIALIZING -> ERROR (on INIT_FAILED)
- READY -> RUNNING (on START)
- RUNNING -> BLOCKED (on BLOCK_REQUESTED)
- RUNNING -> ERROR (on WORKER_ERROR)
- BLOCKED -> RUNNING (on UNBLOCK_REQUESTED)
- RUNNING -> COMPLETED (on ALL_WORKERS_COMPLETED or COMPLETE)
"""

import logging
import threading
from typing import Any

from fluxway.common.types import CoordinatorEvent, CoordinatorState, ExecutionFailure
from fluxway.spmd_runtime.coordinator.state_machine.coordinator_transitions import (
    CoordinatorEffect,
    plan_coordinator_transition,
)

logger = logging.getLogger(__name__)


class CoordinatorStateMachine:
    """
    State machine for SPMD Coordinator lifecycle management.

    Applies pure lifecycle transitions and executes their local effects.
    """

    def __init__(self, coordinator: "Any"):
        """
        Initialize CoordinatorStateMachine.

        Args:
            coordinator: Reference to the SPMDCoordinator instance
        """
        self._coordinator = coordinator
        self._state = CoordinatorState.INITIALIZING
        self._state_revision = 0
        self._lock = threading.Lock()

        self._worker_failures: dict[int, ExecutionFailure] = {}
        self._failure: ExecutionFailure | None = None

    @property
    def state(self) -> CoordinatorState:
        """Get current state."""
        with self._lock:
            return self._state

    @property
    def state_revision(self) -> int:
        with self._lock:
            return self._state_revision

    @classmethod
    def can_transition(cls, state: CoordinatorState, event: CoordinatorEvent) -> bool:
        return plan_coordinator_transition(state, event) is not None

    def trigger(self, event: CoordinatorEvent, **kwargs) -> bool:
        """
        Trigger a state transition event.

        Args:
            event: The event to trigger
            **kwargs: Additional event data
                - failure: Structured execution failure

        Returns:
            True if transition occurred, False otherwise
        """
        invalid_reason: str | None = None
        failure_to_report: ExecutionFailure | None = None
        with self._lock:
            current = self._state
            if event in (
                CoordinatorEvent.BLOCK_REQUESTED,
                CoordinatorEvent.UNBLOCK_REQUESTED,
            ) and current in (
                CoordinatorState.DRAINING,
                CoordinatorState.DRAINED,
                CoordinatorState.SNAPSHOTTING,
            ):
                invalid_reason = (
                    f"Ignoring {event} in {current} state "
                    f"spmd_id={self._coordinator.spmd_id}"
                )
                transition = None
            else:
                transition = plan_coordinator_transition(current, event)
                if transition is None:
                    invalid_reason = f"No transition for: {current} + {event}"

            old_state = current
            next_state = current
            state_revision = self._state_revision
            if invalid_reason is not None or transition is None:
                pass
            else:
                next_state = transition.target_state
                if next_state is CoordinatorState.ERROR:
                    failure = self._failure_for_event(event, kwargs)
                    if event is CoordinatorEvent.WORKER_ERROR:
                        worker_rank = failure.rank
                        if worker_rank is None:
                            raise ValueError(
                                "WORKER_ERROR failure requires a worker rank."
                            )
                    else:
                        worker_rank = None
                    if self._failure is None:
                        self._failure = failure
                    if worker_rank is not None:
                        self._worker_failures[worker_rank] = failure
                    failure_to_report = failure
                old_state = self._state
                self._state = next_state
                self._state_revision += 1
                state_revision = self._state_revision

        if invalid_reason is not None or transition is None:
            logger.debug("%s", invalid_reason)
            return False
        logger.debug(
            "SPMD %s state transition: %s -> %s (event: %s)",
            self._coordinator.spmd_id,
            old_state,
            next_state,
            event,
        )
        if failure_to_report is not None:
            logger.error(
                "Coordinator failure in SPMD %s: %s",
                self._coordinator.spmd_id,
                failure_to_report,
            )

        self._apply_effect(transition.effect, state_revision=state_revision)

        return True

    def require_transition(self, event: CoordinatorEvent, **kwargs) -> CoordinatorState:
        if not self.trigger(event, **kwargs):
            raise RuntimeError(
                f"Coordinator event {event.name} is invalid in {self.state.name} state "
                f"spmd_id={self._coordinator.spmd_id}"
            )
        return self.state

    def admit_drain(self) -> bool:
        """Admit a periodic or terminal drain through one lifecycle path.

        Returns whether this call entered DRAINING. Existing DRAINING/DRAINED
        states are already owned by the same drain cycle and are handled by the
        synchronizer target reducer.
        """
        state = self.state
        if state in (CoordinatorState.RUNNING, CoordinatorState.SNAPSHOTTING):
            self.require_transition(CoordinatorEvent.DRAIN_REQUESTED)
            return True
        if state in (CoordinatorState.DRAINING, CoordinatorState.DRAINED):
            return False
        raise RuntimeError(
            "drain requires RUNNING, DRAINING, or DRAINED Coordinator state, "
            f"got {state} spmd_id={self._coordinator.spmd_id}"
        )

    def _failure_for_event(
        self,
        event: CoordinatorEvent,
        event_data: dict[str, Any],
    ) -> ExecutionFailure:
        failure = event_data.get("failure")
        if failure is not None:
            if not isinstance(failure, ExecutionFailure):
                raise TypeError(
                    f"{event.name} failure must be ExecutionFailure, "
                    f"got {type(failure).__name__}."
                )
            if failure.spmd_id != self._coordinator.spmd_id:
                raise ValueError(
                    f"{event.name} failure SPMD {failure.spmd_id!r} does not match "
                    f"coordinator {self._coordinator.spmd_id!r}."
                )
            return failure
        if event is CoordinatorEvent.WORKER_ERROR:
            raise TypeError("WORKER_ERROR requires failure=ExecutionFailure(...).")
        if event is CoordinatorEvent.COMPONENT_ERROR:
            raise TypeError("COMPONENT_ERROR requires failure=ExecutionFailure(...).")
        if event is CoordinatorEvent.INIT_FAILED:
            return ExecutionFailure(
                spmd_id=self._coordinator.spmd_id,
                rank=None,
                op_name=None,
                step=None,
                phase="COORDINATOR_INITIALIZATION",
                exception_type="CoordinatorInitializationFailed",
                message="SPMD coordinator initialization failed.",
                traceback=None,
            )
        if event is CoordinatorEvent.SNAPSHOT_FAILED:
            return ExecutionFailure(
                spmd_id=self._coordinator.spmd_id,
                rank=None,
                op_name=None,
                step=None,
                phase="SNAPSHOT",
                exception_type="SnapshotFailed",
                message="SPMD snapshot failed.",
                traceback=None,
            )
        if event is CoordinatorEvent.RESTORE_FAILED:
            return ExecutionFailure(
                spmd_id=self._coordinator.spmd_id,
                rank=None,
                op_name=None,
                step=None,
                phase="RESTORE",
                exception_type="RestoreFailed",
                message="SPMD restore failed.",
                traceback=None,
            )
        raise ValueError(f"Coordinator event {event.name} cannot enter ERROR.")

    def get_state(self) -> CoordinatorState:
        """Get current state (alias for property)."""
        return self.state

    def is_running(self) -> bool:
        """Check if coordinator is in RUNNING state."""
        return self.state == CoordinatorState.RUNNING

    def is_ready(self) -> bool:
        """Check if coordinator is in READY state."""
        return self.state == CoordinatorState.READY

    def is_error(self) -> bool:
        """Check if coordinator is in ERROR state."""
        return self.state == CoordinatorState.ERROR

    def is_completed(self) -> bool:
        """Check if coordinator has completed."""
        return self.state == CoordinatorState.COMPLETED

    @property
    def failure(self) -> ExecutionFailure | None:
        with self._lock:
            return self._failure

    def get_worker_failures(self) -> dict[int, ExecutionFailure]:
        with self._lock:
            return dict(self._worker_failures)

    def _apply_effect(self, effect: CoordinatorEffect, *, state_revision: int) -> None:
        if effect is CoordinatorEffect.NONE:
            return
        if effect is CoordinatorEffect.BLOCK_WORKERS:
            submit = getattr(self._coordinator, "_submit_coordinator_effect", None)
            if not callable(submit):
                raise RuntimeError("Coordinator effect sink is not configured")
            submit(
                self._coordinator.spmd_synchronizer.block_all_ops,
                effect_name=effect.value,
                state_revision=state_revision,
            )
            return
        if effect is CoordinatorEffect.REPORT_COMPLETION:
            submit = getattr(self._coordinator, "_submit_coordinator_effect", None)
            if not callable(submit):
                raise RuntimeError("Coordinator effect sink is not configured")
            submit(
                self._coordinator._report_completion,
                effect_name=effect.value,
                state_revision=state_revision,
            )
            return
        if effect is CoordinatorEffect.REPORT_ERROR:
            failure = self.failure
            if failure is None:
                raise RuntimeError("ERROR state requires an ExecutionFailure.")
            self._coordinator._schedule_coordinator_component_state(
                CoordinatorState.ERROR
            )
            submit = getattr(self._coordinator, "_submit_coordinator_effect", None)
            if not callable(submit):
                raise RuntimeError("Coordinator effect sink is not configured")
            submit(
                self._coordinator._report_error,
                args=(failure,),
                effect_name=effect.value,
                state_revision=state_revision,
            )
            return
        raise RuntimeError(f"unsupported Coordinator effect: {effect}")

    def reset(self) -> None:
        """Reset state machine to initial state."""
        with self._lock:
            self._state = CoordinatorState.INITIALIZING
            self._state_revision = 0
            self._worker_failures.clear()
            self._failure = None
        logger.debug(f"SPMD {self._coordinator.spmd_id} state machine reset")
