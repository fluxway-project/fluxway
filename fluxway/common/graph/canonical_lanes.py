from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from fluxway.common.core.frozen_mapping import freeze_mapping
from fluxway.common.graph.spec import OperatorExecutionTrait, OperatorSpec

if TYPE_CHECKING:
    from fluxway.common.graph.ir import SPMDGraphSpec
    from fluxway.common.graph.policy import SchedulePolicy

CANONICAL_LANE_COMPUTE: str = "compute"
CANONICAL_LANE_IO: str = "io"
CANONICAL_LANE_ORDER: tuple[str, ...] = (CANONICAL_LANE_COMPUTE, CANONICAL_LANE_IO)
DEFAULT_EXECUTION_LANE: str = "__default__"


_BASE_READER_CLS: type | None = None


def _get_base_reader() -> type:
    global _BASE_READER_CLS
    if _BASE_READER_CLS is None:
        from fluxway.reader.base_reader import BaseReader

        _BASE_READER_CLS = BaseReader
    return _BASE_READER_CLS


def uses_lane_aware_phase_priority(policy: SchedulePolicy) -> bool:
    """Return True when scheduling priority incorporates explicit lane or phase weights."""
    return bool(
        policy.lane_ordering or policy.lane_priorities or policy.phase_priorities
    )


def compute_lane_priority(policy: SchedulePolicy, lane: str | None) -> int:
    """Compute the effective priority score for a lane under a SchedulePolicy.

    Single source of truth for lane ordering and priority calculation.
    """
    if lane is None:
        return 0
    priorities = policy.lane_priorities
    if lane in priorities:
        return priorities[lane]
    lane_order = policy.lane_ordering
    if not lane_order:
        return 0
    if lane not in lane_order:
        raise ValueError(f"lane {lane!r} is not in lane_order={lane_order!r}.")
    return len(lane_order) - lane_order.index(lane) - 1


def compute_operator_static_priority(spec: OperatorSpec) -> int:
    """Compute the step-independent static scheduling priority for an operator.

    Higher returned values represent higher scheduling priority, matching the
    negated primary key in ``SPMDWorker._effective_schedule_key``.
    """
    runtime_policy = spec.runtime_policy
    policy = runtime_policy.schedule
    base_priority = runtime_policy.priority
    kind = policy.kind

    if kind in ("fifo", "deadline_boost"):
        if uses_lane_aware_phase_priority(policy):
            return base_priority + compute_lane_priority(policy, policy.lane)
        return base_priority

    if kind in ("phase_order", "phase_graph"):
        phase = policy.phase
        phase_order = policy.phase_ordering
        if phase is None or not phase_order or phase not in phase_order:
            raise ValueError(
                f"{kind} schedule for op={spec.name!r} has invalid phase={phase!r} "
                f"phase_order={phase_order!r}."
            )
        if uses_lane_aware_phase_priority(policy):
            return (
                base_priority
                + compute_lane_priority(policy, policy.lane)
                + policy.phase_priorities.get(phase, 0)
            )
        return base_priority - phase_order.index(phase)

    raise ValueError(f"Unsupported schedule policy {kind!r} for op={spec.name!r}.")


def resolve_operator_execution_trait(
    spec: OperatorSpec, spmd_class: type | None = None
) -> OperatorExecutionTrait:
    """Resolve the execution trait of an operator cleanly from static metadata."""
    if spec.execution_trait is not None:
        return spec.execution_trait
    return OperatorExecutionTrait.from_owner(spec.owner or spmd_class, spec.method_name)


def is_io_operator(spec: OperatorSpec, spmd_class: type | None = None) -> bool:
    """Return True if the operator is an I/O source or reader operator."""
    if spec.is_source is True or spec.source is not None:
        return True
    owner = spec.owner or spmd_class
    if (
        owner is not None
        and isinstance(owner, type)
        and issubclass(owner, _get_base_reader())
    ):
        return True
    return False


def is_coroutine_operator(spec: OperatorSpec, spmd_class: type | None = None) -> bool:
    """Return True if the operator implementation is an async coroutine function."""
    return (
        resolve_operator_execution_trait(spec, spmd_class)
        == OperatorExecutionTrait.ASYNC_COROUTINE
    )


def infer_canonical_lane(
    spec: OperatorSpec, spmd_class: type | None = None
) -> str | None:
    """Infer the default canonical lane for an operator based on its metadata.

    If the operator already declares an explicit lane, the declared lane is returned.
    Otherwise:
    - Coroutine operators return None (unassigned lane, executed in event loop).
    - Synchronous I/O / source operators default to 'io'.
    - Synchronous compute operators default to 'compute'.
    """
    if spec.async_policy.schedule.lane is not None:
        return spec.async_policy.schedule.lane
    if is_coroutine_operator(spec, spmd_class):
        return None
    if is_io_operator(spec, spmd_class):
        return CANONICAL_LANE_IO
    return CANONICAL_LANE_COMPUTE


def apply_canonical_lane_presets(
    spmds: tuple[SPMDGraphSpec, ...],
) -> tuple[SPMDGraphSpec, ...]:
    """Inspect SPMD operator metadata and apply canonical lane and ordering presets.

    1. Operators without an explicit lane are classified into 'io' or 'compute'.
    2. Execution traits are resolved and populated onto OperatorSpec.
    3. When both canonical lanes ('compute' and 'io') are identified across the graph,
       operators in canonical lanes without custom lane_ordering/lane_priorities
       are injected with lane_order=('compute', 'io') to prioritize compute over I/O.
    """
    inferred_lanes: dict[tuple[int, str], str | None] = {}
    resolved_traits: dict[tuple[int, str], OperatorExecutionTrait] = {}
    io_flags: dict[tuple[int, str], bool] = {}
    has_compute = False
    has_io = False
    for spmd_idx, spmd in enumerate(spmds):
        for op_id, spec in spmd.operators.items():
            trait = resolve_operator_execution_trait(spec, spmd.spmd_class)
            resolved_traits[(spmd_idx, op_id)] = trait
            io_flags[(spmd_idx, op_id)] = is_io_operator(spec, spmd.spmd_class)
            target_lane = infer_canonical_lane(spec, spmd.spmd_class)
            inferred_lanes[(spmd_idx, op_id)] = target_lane
            if target_lane == CANONICAL_LANE_COMPUTE:
                has_compute = True
            elif target_lane == CANONICAL_LANE_IO:
                has_io = True

    should_inject_ordering = has_compute and has_io

    updated_spmds: list[SPMDGraphSpec] = []
    for spmd_idx, spmd in enumerate(spmds):
        spmd_changed = False
        new_operators: dict[str, OperatorSpec] = {}
        for op_id, spec in spmd.operators.items():
            schedule = spec.async_policy.schedule
            target_lane = inferred_lanes[(spmd_idx, op_id)]
            trait = resolved_traits[(spmd_idx, op_id)]

            updates: dict[str, Any] = {}
            if schedule.lane is None and target_lane is not None:
                updates["lane"] = target_lane
            if (
                should_inject_ordering
                and target_lane in (CANONICAL_LANE_COMPUTE, CANONICAL_LANE_IO)
                and not schedule.lane_ordering
                and not schedule.lane_priorities
            ):
                updates["lane_ordering"] = CANONICAL_LANE_ORDER

            spec_updates: dict[str, Any] = {}
            if spec.execution_trait is None:
                spec_updates["execution_trait"] = trait
            if io_flags[(spmd_idx, op_id)] and not spec.is_source:
                spec_updates["is_source"] = True
            if updates:
                new_schedule = schedule.updated(**updates)
                spec_updates["async_policy"] = spec.async_policy.updated(
                    schedule=new_schedule
                )

            if spec_updates:
                new_operators[op_id] = spec.updated(**spec_updates)
                spmd_changed = True
            else:
                new_operators[op_id] = spec

        if spmd_changed:
            updated_spmds.append(replace(spmd, operators=freeze_mapping(new_operators)))
        else:
            updated_spmds.append(spmd)

    return tuple(updated_spmds)
