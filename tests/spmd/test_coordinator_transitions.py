from fluxway.common.types import CoordinatorEvent, CoordinatorState
from fluxway.spmd_runtime.coordinator.state_machine.coordinator_transitions import (
    CoordinatorEffect,
    plan_coordinator_transition,
)


def test_block_transition_has_explicit_worker_effect() -> None:
    transition = plan_coordinator_transition(
        CoordinatorState.RUNNING, CoordinatorEvent.BLOCK_REQUESTED
    )

    assert transition is not None
    assert transition.target_state is CoordinatorState.BLOCKED
    assert transition.effect is CoordinatorEffect.BLOCK_WORKERS


def test_invalid_coordinator_transition_has_no_effect() -> None:
    assert (
        plan_coordinator_transition(CoordinatorState.STOPPED, CoordinatorEvent.START)
        is None
    )
