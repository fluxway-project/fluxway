from __future__ import annotations

import threading
from collections import defaultdict

from fluxway.common.graph import CompiledGraph, GraphExecutionMode
from fluxway.common.types import AsyncStepConfig, FlowControlState, Graph
from fluxway.common.graph.credit import (
    CreditEdge,
    CreditWindow,
    build_credit_edges,
    credit_topology_for_coordinator,
)


class _GlobalStrictSyncStepGate:
    """One last-op acknowledgement per SPMD, one first-op window per step.

    Coordinator completion counts already cover all ranks. Local phase gates order
    every operator, so only the endpoints participate in the rendezvous.
    """

    def __init__(self, graph: CompiledGraph):
        self.first: dict[str, str] = {}
        self._counts: dict[tuple[str, str], int] = {}
        self._watermark = 0
        for view in graph.spmds:
            if not view.operators:
                continue
            op = view.operators[0]
            order = (
                (op.key.op_id,)
                if len(view.operators) == 1
                else op.spec.runtime_policy.schedule.phase_ordering
            )
            if not order or set(order) != set(view.operator_ids):
                raise ValueError(
                    f"STRICT_SYNC barrier for SPMD {view.spmd_id!r} requires a "
                    f"phase_ordering covering all operators {sorted(view.operator_ids)!r}, "
                    f"got {order!r}."
                )
            self.first[view.spmd_id] = order[0]
            self._counts[view.spmd_id, order[-1]] = 0
        self._waiting = set(self._counts)

    def observe(self, key: tuple[str, str], count: int) -> bool:
        if key not in self._counts or count <= self._counts[key]:
            return False
        self._counts[key] = count
        self._waiting.discard(key)
        if self._waiting:
            return False
        self._watermark = min(self._counts.values())
        self._waiting = {k for k, v in self._counts.items() if v == self._watermark}
        return True

    def windows(self, spmd_id: str, epoch: int) -> tuple[CreditWindow, ...]:
        if spmd_id not in self.first:
            return ()
        return (CreditWindow(epoch, self.first[spmd_id], self._watermark),)


class FlowControlManager:
    def __init__(self, graph: Graph, config: AsyncStepConfig | None = None):
        self._epoch = 0
        compiled = graph.require_compiled_graph()
        resolved_config = config or AsyncStepConfig()
        if compiled.execution_mode is GraphExecutionMode.STRICT_SYNC:
            limits = {
                view.spmd_id: resolved_config.spmd_max_steps.get(
                    view.spmd_id, resolved_config.max_steps
                )
                for view in compiled.spmds
                if view.operators
            }
            if len(set(limits.values())) > 1:
                raise ValueError(
                    "STRICT_SYNC requires uniform max_steps across all SPMDs to avoid "
                    f"step-barrier deadlock, got {limits!r}."
                )
        self._barrier = (
            _GlobalStrictSyncStepGate(compiled)
            if compiled.execution_mode is GraphExecutionMode.STRICT_SYNC
            else None
        )
        self._credit_edges = build_credit_edges(
            compiled,
            resolved_config,
        )
        self._edges_by_target_op: dict[tuple[str, str], list[CreditEdge]] = defaultdict(
            list
        )
        self._allowed_by_edge_id: dict[str, int] = {}
        self._states_by_spmd_id: dict[str, FlowControlState] = {}
        self._lock = threading.Lock()

        for edge in self._credit_edges:
            self._edges_by_target_op[(edge.target_spmd_id, edge.target_op)].append(edge)
            self._allowed_by_edge_id[edge.edge_id] = edge.max_inflight_steps

    @property
    def epoch(self) -> int:
        return self._epoch

    def credit_edges(self) -> tuple[CreditEdge, ...]:
        return self._credit_edges

    def topology_for_coordinator(
        self, spmd_id: str
    ) -> tuple[tuple[CreditEdge, ...], tuple[CreditEdge, ...]]:
        return credit_topology_for_coordinator(spmd_id, self._credit_edges)

    def initial_windows_for_coordinator(self, spmd_id: str) -> tuple[CreditWindow, ...]:
        with self._lock:
            if self._barrier is not None:
                return self._barrier.windows(spmd_id, self._epoch)
            return self._windows_for_coordinator_locked(spmd_id)

    def observe_op_completed(
        self, spmd_id: str, op_name: str, completed_count: int
    ) -> dict[str, tuple[CreditWindow, ...]]:
        if completed_count < 0:
            raise ValueError(
                f"completed_count must be non-negative for {spmd_id}.{op_name}, "
                f"got {completed_count}."
            )

        changed_source_spmds: set[str] = set()
        with self._lock:
            if self._barrier is not None:
                if not self._barrier.observe((spmd_id, op_name), completed_count):
                    return {}
                return {
                    sid: self._barrier.windows(sid, self._epoch)
                    for sid in self._barrier.first
                }
            for edge in self._edges_by_target_op.get((spmd_id, op_name), ()):
                allowed_step = completed_count + edge.max_inflight_steps
                current = self._allowed_by_edge_id[edge.edge_id]
                if allowed_step <= current:
                    continue
                self._allowed_by_edge_id[edge.edge_id] = allowed_step
                changed_source_spmds.add(edge.source_spmd_id)

            windows = {
                source_spmd_id: self._windows_for_coordinator_locked(source_spmd_id)
                for source_spmd_id in sorted(changed_source_spmds)
            }
            return windows

    def report_state(self, state: FlowControlState) -> None:
        if state.epoch != self._epoch:
            raise ValueError(
                f"Flow-control state epoch mismatch for {state.spmd_id!r}: "
                f"expected={self._epoch}, got={state.epoch}."
            )
        with self._lock:
            self._states_by_spmd_id[state.spmd_id] = state

    def state_for_coordinator(self, spmd_id: str) -> FlowControlState | None:
        with self._lock:
            return self._states_by_spmd_id.get(spmd_id)

    def paused_spmds(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                sorted(
                    spmd_id
                    for spmd_id, state in self._states_by_spmd_id.items()
                    if state.paused
                )
            )

    def credit_margins(
        self, completed_steps: dict[str, dict[str, int]]
    ) -> dict[str, int]:
        with self._lock:
            margins: dict[str, int] = {}
            for edge in self._credit_edges:
                allowed = self._allowed_by_edge_id[edge.edge_id]
                upstream_step = completed_steps.get(edge.source_spmd_id, {}).get(
                    edge.source_op, 0
                )
                margins[edge.edge_id] = max(0, allowed - upstream_step)
            return margins

    def _windows_for_coordinator_locked(self, spmd_id: str) -> tuple[CreditWindow, ...]:
        allowed_by_op: dict[str, int] = {}
        for edge in self._credit_edges:
            if edge.source_spmd_id != spmd_id:
                continue
            allowed = self._allowed_by_edge_id[edge.edge_id]
            current = allowed_by_op.get(edge.source_op)
            if current is None or allowed < current:
                allowed_by_op[edge.source_op] = allowed

        return tuple(
            CreditWindow(
                epoch=self._epoch,
                op_name=op_name,
                allowed_step=allowed_step,
            )
            for op_name, allowed_step in sorted(allowed_by_op.items())
        )
