"""Compile-time static graph diagnostics and warning hierarchy.

Separates static analysis rules from lane-preset resolution so ``ir.py`` can
reference ``GraphCompileDiagnostic`` without circular dependencies.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fluxway.common.graph.canonical_lanes import (
    DEFAULT_EXECUTION_LANE,
    compute_operator_static_priority,
    is_coroutine_operator,
)
from fluxway.common.graph.schedule_semantics import compile_phase_schedule

if TYPE_CHECKING:
    from fluxway.common.graph.ir import SPMDGraphView


class FluxwayGraphWarning(UserWarning):
    """Base warning emitted by FluxWay graph compilation diagnostics."""


class CrossLaneExclusiveLockWarning(FluxwayGraphWarning):
    """Emitted when operators on distinct lanes share one exclusive state lock."""


class PhaseGraphHOLBlockingWarning(FluxwayGraphWarning):
    """Emitted when a phase_graph edge risks head-of-line lock blocking."""


@dataclass(frozen=True, slots=True)
class GraphCompileDiagnostic:
    """Structured static diagnostic attached to ``CompiledGraph.diagnostics``."""

    code: str
    spmd_id: str
    operators: tuple[str, ...]
    lock_key: str
    message: str
    warning_cls: type[FluxwayGraphWarning]


type GraphDiagnosticRule = Callable[[SPMDGraphView], tuple[GraphCompileDiagnostic, ...]]


def _format_exclusive_lock_label(lock_key: str) -> str:
    _, _, resource_name = lock_key.partition(":")
    if not resource_name:
        return "StatePolicy.exclusive()"
    return f"StatePolicy.exclusive({resource_name!r})"


def _diagnose_cross_lane_exclusive_locks(
    spmd: SPMDGraphView,
) -> tuple[GraphCompileDiagnostic, ...]:
    """Detect synchronous operators in different lanes serialized by one exclusive lock."""
    spmd_class = spmd.declaration.spmd_class
    state_locks = spmd.state_lock_orders()
    groups: dict[str, list[tuple[str, str]]] = {}
    for op in spmd.operators:
        if is_coroutine_operator(op.spec, spmd_class):
            continue
        effective_lane = op.spec.runtime_policy.schedule.lane or DEFAULT_EXECUTION_LANE
        for lock_key in state_locks[op.key.op_id]:
            groups.setdefault(lock_key, []).append((op.key.op_id, effective_lane))

    diagnostics: list[GraphCompileDiagnostic] = []
    for lock_key, members in sorted(groups.items()):
        distinct_lanes = sorted({lane for _, lane in members})
        if len(distinct_lanes) < 2:
            continue
        lock_label = _format_exclusive_lock_label(lock_key)
        member_desc = ", ".join(f"{op_id} (lane={lane!r})" for op_id, lane in members)
        message = (
            f"[Fluxway Graph Diagnostic] SPMD {spmd.spmd_id!r} assigns operators "
            f"[{member_desc}] to distinct thread lanes {distinct_lanes!r}, but they "
            f"share the same {lock_label} lock "
            f"({lock_key!r}), serializing those lanes and preventing overlap. "
            'Fix: split independent resources (e.g. StatePolicy.exclusive("reader") '
            '/ StatePolicy.exclusive("model")) or declare StatePolicy.thread_safe().'
        )
        diagnostics.append(
            GraphCompileDiagnostic(
                code="cross_lane_exclusive_lock",
                spmd_id=spmd.spmd_id,
                operators=tuple(op_id for op_id, _ in members),
                lock_key=lock_key,
                message=message,
                warning_cls=CrossLaneExclusiveLockWarning,
            )
        )
    return tuple(diagnostics)


def _diagnose_phase_graph_hol_blocking(
    spmd: SPMDGraphView,
) -> tuple[GraphCompileDiagnostic, ...]:
    """Detect (high_pri_phase, low_pri_phase, delta >= 2) edges sharing an exclusive lock."""
    operators = {op.key.op_id: op for op in spmd.operators}
    state_locks = spmd.state_lock_orders()
    schedule = compile_phase_schedule(
        {
            name: op.spec.runtime_policy.schedule
            for name, op in operators.items()
            if op.spec.runtime_policy.schedule.kind == "phase_graph"
        }
    )
    diagnostics: list[GraphCompileDiagnostic] = []
    for before, after, step_delta in schedule.relations:
        if step_delta < 2:
            continue
        before_op, after_op = operators[before], operators[after]
        before_phase = before_op.spec.runtime_policy.schedule.phase
        after_phase = after_op.spec.runtime_policy.schedule.phase
        shared = set(state_locks[before]).intersection(state_locks[after])
        if not shared:
            continue
        before_priority = compute_operator_static_priority(before_op.spec)
        after_priority = compute_operator_static_priority(after_op.spec)
        if before_priority <= after_priority:
            continue
        for before_lock in sorted(shared):
            lock_label = _format_exclusive_lock_label(before_lock)
            message = (
                f"[Fluxway Graph Diagnostic] Potential head-of-line (HOL) blocking in "
                f"SPMD {spmd.spmd_id!r}: phase_graph edge "
                f"({before_phase!r}, {after_phase!r}, step_delta={step_delta}) allows "
                f"lower-priority phase {after_phase!r} (op={after_op.key.op_id!r}, "
                f"priority={after_priority}) to run ahead and acquire shared "
                f"{lock_label} lock ({before_lock!r}), "
                f"blocking higher-priority phase {before_phase!r} "
                f"(op={before_op.key.op_id!r}, priority={before_priority}). "
                "Fix: split StatePolicy.exclusive(...) resources, use "
                "StatePolicy.thread_safe(), or tighten step_delta <= 1."
            )
            diagnostics.append(
                GraphCompileDiagnostic(
                    code="phase_graph_hol_blocking",
                    spmd_id=spmd.spmd_id,
                    operators=(before_op.key.op_id, after_op.key.op_id),
                    lock_key=before_lock,
                    message=message,
                    warning_cls=PhaseGraphHOLBlockingWarning,
                )
            )
    return tuple(diagnostics)


DEFAULT_GRAPH_DIAGNOSTIC_RULES: tuple[GraphDiagnosticRule, ...] = (
    _diagnose_cross_lane_exclusive_locks,
    _diagnose_phase_graph_hol_blocking,
)


def diagnose_compiled_spmds(
    spmds: tuple[SPMDGraphView, ...],
    *,
    rules: tuple[GraphDiagnosticRule, ...] = DEFAULT_GRAPH_DIAGNOSTIC_RULES,
) -> tuple[GraphCompileDiagnostic, ...]:
    """Run registered static graph diagnostic rules over compiled SPMD views."""
    diagnostics: list[GraphCompileDiagnostic] = []
    for spmd in spmds:
        for rule in rules:
            diagnostics.extend(rule(spmd))
    return tuple(diagnostics)


__all__ = [
    "CrossLaneExclusiveLockWarning",
    "DEFAULT_GRAPH_DIAGNOSTIC_RULES",
    "FluxwayGraphWarning",
    "GraphCompileDiagnostic",
    "GraphDiagnosticRule",
    "PhaseGraphHOLBlockingWarning",
    "diagnose_compiled_spmds",
]
