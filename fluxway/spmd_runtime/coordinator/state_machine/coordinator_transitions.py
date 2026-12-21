"""Pure Coordinator lifecycle transition relation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from fluxway.common.types import CoordinatorEvent, CoordinatorState


class CoordinatorEffect(StrEnum):
    NONE = "none"
    BLOCK_WORKERS = "block_workers"
    REPORT_COMPLETION = "report_completion"
    REPORT_ERROR = "report_error"


@dataclass(frozen=True, slots=True)
class CoordinatorTransitionPlan:
    source_state: CoordinatorState
    event: CoordinatorEvent
    target_state: CoordinatorState
    effect: CoordinatorEffect


_TRANSITIONS: dict[tuple[CoordinatorState, CoordinatorEvent], CoordinatorState] = {
    (
        CoordinatorState.INITIALIZING,
        CoordinatorEvent.INIT_COMPLETE,
    ): CoordinatorState.READY,
    (
        CoordinatorState.INITIALIZING,
        CoordinatorEvent.INIT_FAILED,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.INITIALIZING,
        CoordinatorEvent.WORKER_ERROR,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.INITIALIZING,
        CoordinatorEvent.COMPONENT_ERROR,
    ): CoordinatorState.ERROR,
    (CoordinatorState.READY, CoordinatorEvent.START): CoordinatorState.ACTIVATING,
    (
        CoordinatorState.ACTIVATING,
        CoordinatorEvent.ACTIVATION_COMPLETE,
    ): CoordinatorState.RUNNING,
    (
        CoordinatorState.ACTIVATING,
        CoordinatorEvent.WORKER_ERROR,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.ACTIVATING,
        CoordinatorEvent.COMPONENT_ERROR,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.READY,
        CoordinatorEvent.RESTORE_REQUESTED,
    ): CoordinatorState.RESTORING,
    (
        CoordinatorState.RESTORING,
        CoordinatorEvent.RESTORE_COMPLETE,
    ): CoordinatorState.READY,
    (
        CoordinatorState.RESTORING,
        CoordinatorEvent.RESTORE_FAILED,
    ): CoordinatorState.ERROR,
    (CoordinatorState.RESTORING, CoordinatorEvent.WORKER_ERROR): CoordinatorState.ERROR,
    (
        CoordinatorState.RESTORING,
        CoordinatorEvent.COMPONENT_ERROR,
    ): CoordinatorState.ERROR,
    (CoordinatorState.READY, CoordinatorEvent.WORKER_ERROR): CoordinatorState.ERROR,
    (CoordinatorState.READY, CoordinatorEvent.COMPONENT_ERROR): CoordinatorState.ERROR,
    (
        CoordinatorState.RUNNING,
        CoordinatorEvent.BLOCK_REQUESTED,
    ): CoordinatorState.BLOCKED,
    (CoordinatorState.RUNNING, CoordinatorEvent.WORKER_ERROR): CoordinatorState.ERROR,
    (
        CoordinatorState.RUNNING,
        CoordinatorEvent.COMPONENT_ERROR,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.BLOCKED,
        CoordinatorEvent.UNBLOCK_REQUESTED,
    ): CoordinatorState.RUNNING,
    (CoordinatorState.BLOCKED, CoordinatorEvent.WORKER_ERROR): CoordinatorState.ERROR,
    (
        CoordinatorState.BLOCKED,
        CoordinatorEvent.COMPONENT_ERROR,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.RUNNING,
        CoordinatorEvent.ALL_WORKERS_COMPLETED,
    ): CoordinatorState.COMPLETED,
    (CoordinatorState.RUNNING, CoordinatorEvent.COMPLETE): CoordinatorState.COMPLETED,
    (
        CoordinatorState.RUNNING,
        CoordinatorEvent.DRAIN_REQUESTED,
    ): CoordinatorState.DRAINING,
    (
        CoordinatorState.DRAINING,
        CoordinatorEvent.DRAIN_COMPLETE,
    ): CoordinatorState.DRAINED,
    (CoordinatorState.DRAINING, CoordinatorEvent.WORKER_ERROR): CoordinatorState.ERROR,
    (
        CoordinatorState.DRAINING,
        CoordinatorEvent.COMPONENT_ERROR,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.DRAINED,
        CoordinatorEvent.SNAPSHOT_REQUESTED,
    ): CoordinatorState.SNAPSHOTTING,
    (
        CoordinatorState.SNAPSHOTTING,
        CoordinatorEvent.DRAIN_REQUESTED,
    ): CoordinatorState.DRAINING,
    (CoordinatorState.DRAINED, CoordinatorEvent.WORKER_ERROR): CoordinatorState.ERROR,
    (
        CoordinatorState.DRAINED,
        CoordinatorEvent.COMPONENT_ERROR,
    ): CoordinatorState.ERROR,
    (CoordinatorState.DRAINED, CoordinatorEvent.RESUME): CoordinatorState.RUNNING,
    (CoordinatorState.SNAPSHOTTING, CoordinatorEvent.RESUME): CoordinatorState.RUNNING,
    (
        CoordinatorState.SNAPSHOTTING,
        CoordinatorEvent.SNAPSHOT_FAILED,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.SNAPSHOTTING,
        CoordinatorEvent.WORKER_ERROR,
    ): CoordinatorState.ERROR,
    (
        CoordinatorState.SNAPSHOTTING,
        CoordinatorEvent.COMPONENT_ERROR,
    ): CoordinatorState.ERROR,
}

for _state in CoordinatorState:
    if _state not in (CoordinatorState.STOPPING, CoordinatorState.STOPPED):
        _TRANSITIONS[(_state, CoordinatorEvent.STOP)] = CoordinatorState.STOPPING
_TRANSITIONS[(CoordinatorState.STOPPING, CoordinatorEvent.STOPPED)] = (
    CoordinatorState.STOPPED
)


def plan_coordinator_transition(
    state: CoordinatorState, event: CoordinatorEvent
) -> CoordinatorTransitionPlan | None:
    next_state = _TRANSITIONS.get((state, event))
    if next_state is None:
        return None
    effect = {
        CoordinatorState.BLOCKED: CoordinatorEffect.BLOCK_WORKERS,
        CoordinatorState.COMPLETED: CoordinatorEffect.REPORT_COMPLETION,
        CoordinatorState.ERROR: CoordinatorEffect.REPORT_ERROR,
    }.get(next_state, CoordinatorEffect.NONE)
    return CoordinatorTransitionPlan(state, event, next_state, effect)
