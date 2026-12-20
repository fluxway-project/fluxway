from __future__ import annotations

from collections import defaultdict
from typing import Any

from fluxway.common.graph.credit import (
    CreditEdge,
    CreditUpdate,
    CreditWindow,
    UpstreamCreditState,
    build_credit_edges,
    credit_topology_for_coordinator,
    edge_credit_id,
    validate_credit_epoch,
)

__all__ = [
    "CreditEdge",
    "CreditManager",
    "CreditUpdate",
    "CreditWindow",
    "UpstreamCreditState",
    "build_credit_edges",
    "credit_topology_for_coordinator",
    "edge_credit_id",
]


class CreditManager:
    def __init__(self, spmd_id: str, synchronizer: Any):
        self.spmd_id = spmd_id
        self.synchronizer = synchronizer
        self._credit_epoch = 0
        self._upstream_credit_state = UpstreamCreditState((), self._credit_epoch)
        self._upstream_credit_edges_by_id: dict[str, CreditEdge] = {}
        self._downstream_credit_edges_by_target_op: dict[str, list[CreditEdge]] = (
            defaultdict(list)
        )
        self._upstream_coordinator_handles: dict[str, Any] = {}
        self._controller_credit_windows_by_op: dict[str, int] = {}
        self._peer_credit_hints_by_op: dict[str, int] = {}
        self._credit_sequence_by_edge_id: dict[str, int] = {}
        self._last_sent_allowed_by_edge_id: dict[str, int] = {}

    def get_credit_epoch(self) -> int:
        return self._credit_epoch

    def register_credit_topology(
        self,
        upstream_coordinator_handles: dict[str, Any],
        upstream_edges: tuple[CreditEdge, ...],
        downstream_edges: tuple[CreditEdge, ...],
        epoch: int = 0,
        controller_only: tuple[CreditWindow, ...] = (),
    ) -> None:
        self._credit_epoch = validate_credit_epoch(epoch)
        if controller_only and upstream_edges:
            raise ValueError(
                f"Coordinator {self.spmd_id!r} cannot combine controller_only windows "
                "with non-empty upstream_edges."
            )
        for window in controller_only:
            if window.epoch != self._credit_epoch:
                raise ValueError(
                    f"Initial credit window epoch mismatch for {self.spmd_id}.{window.op_name}: "
                    f"expected={self._credit_epoch}, got={window.epoch}."
                )
            if type(window.allowed_step) is not int or window.allowed_step < 0:
                raise ValueError(
                    f"Initial credit window cannot be negative for {self.spmd_id}.{window.op_name}: "
                    f"{window.allowed_step!r}."
                )
        self._upstream_coordinator_handles = dict(upstream_coordinator_handles)
        self._upstream_credit_state = UpstreamCreditState(
            tuple(upstream_edges), self._credit_epoch
        )
        self._upstream_credit_edges_by_id = {
            edge.edge_id: edge for edge in upstream_edges
        }
        self._downstream_credit_edges_by_target_op = defaultdict(list)
        self._controller_credit_windows_by_op = {}
        self._peer_credit_hints_by_op = {}
        self._credit_sequence_by_edge_id = {}
        self._last_sent_allowed_by_edge_id = {}

        for edge in downstream_edges:
            handle = self._upstream_coordinator_handles.get(edge.source_spmd_id)
            if handle is None:
                raise ValueError(
                    f"Missing upstream coordinator handle for credit edge {edge.edge_id!r} "
                    f"on coordinator {self.spmd_id!r}."
                )
            self._downstream_credit_edges_by_target_op[edge.target_op].append(edge)
            self._credit_sequence_by_edge_id[edge.edge_id] = 0
            self._last_sent_allowed_by_edge_id[edge.edge_id] = edge.max_inflight_steps

        initial_allowed_steps = self._upstream_credit_state.allowed_steps()
        self._peer_credit_hints_by_op = dict(initial_allowed_steps)
        self._controller_credit_windows_by_op = dict(initial_allowed_steps)
        self._controller_credit_windows_by_op.update(
            (w.op_name, w.allowed_step) for w in controller_only
        )
        self._apply_effective_credit_windows(
            tuple(self._controller_credit_windows_by_op)
        )

    def apply_credit_window(self, windows: tuple[CreditWindow, ...]) -> None:
        changed_ops: set[str] = set()
        for window in windows:
            if window.epoch != self._credit_epoch:
                raise ValueError(
                    f"Credit window epoch mismatch for {self.spmd_id}.{window.op_name}: "
                    f"expected={self._credit_epoch}, got={window.epoch}."
                )
            allowed_step = window.allowed_step
            if allowed_step < 0:
                raise ValueError(
                    f"Credit window cannot be negative for {self.spmd_id}.{window.op_name}: "
                    f"{allowed_step}."
                )
            if window.op_name not in self._controller_credit_windows_by_op:
                raise ValueError(
                    f"Coordinator {self.spmd_id!r} received controller credit window "
                    f"for unknown upstream op {window.op_name!r}."
                )
            current = self._controller_credit_windows_by_op.get(window.op_name)
            if current is not None and allowed_step <= current:
                continue
            self._controller_credit_windows_by_op[window.op_name] = allowed_step
            changed_ops.add(window.op_name)
        self._apply_effective_credit_windows(changed_ops)

    def receive_credit_update(
        self, downstream_id: str, edge_id: str, update: CreditUpdate
    ) -> None:
        edge = self._upstream_credit_edges_by_id.get(edge_id)
        if edge is None:
            raise ValueError(
                f"Coordinator {self.spmd_id!r} received unknown credit edge {edge_id!r}."
            )
        if edge.target_spmd_id != downstream_id:
            raise ValueError(
                f"Credit edge {edge_id!r} downstream mismatch: "
                f"expected={edge.target_spmd_id!r}, got={downstream_id!r}."
            )
        accepted = self._upstream_credit_state.receive(edge_id, update)
        if accepted:
            self._peer_credit_hints_by_op[edge.source_op] = (
                self._upstream_credit_state.allowed_step(edge.source_op)
            )
            self._apply_effective_credit_windows((edge.source_op,))

    def _apply_effective_credit_windows(
        self, op_names: tuple[str, ...] | set[str]
    ) -> None:
        for op_name in op_names:
            controller_allowed = self._controller_credit_windows_by_op.get(op_name)
            peer_allowed = self._peer_credit_hints_by_op.get(op_name)
            if controller_allowed is None:
                raise RuntimeError(
                    f"Coordinator {self.spmd_id!r} has no controller credit window "
                    f"for op {op_name!r}."
                )
            effective_allowed = (
                controller_allowed
                if peer_allowed is None
                else min(controller_allowed, peer_allowed)
            )
            self.synchronizer.update_allowed_step(
                op_name, effective_allowed, epoch=self._credit_epoch
            )

    def send_credit_updates(self, op_name: str, completed_count: int) -> None:
        edges = self._downstream_credit_edges_by_target_op.get(op_name, ())
        for edge in edges:
            allowed_step = completed_count + edge.max_inflight_steps
            last_allowed = self._last_sent_allowed_by_edge_id[edge.edge_id]
            if allowed_step <= last_allowed:
                continue
            handle = self._upstream_coordinator_handles.get(edge.source_spmd_id)
            if handle is None:
                raise ValueError(
                    f"Missing upstream coordinator handle for credit edge {edge.edge_id!r} "
                    f"on coordinator {self.spmd_id!r}."
                )
            sequence = self._credit_sequence_by_edge_id[edge.edge_id] + 1
            self._credit_sequence_by_edge_id[edge.edge_id] = sequence
            self._last_sent_allowed_by_edge_id[edge.edge_id] = allowed_step
            handle.receive_credit_update.remote(
                self.spmd_id,
                edge.edge_id,
                CreditUpdate(
                    epoch=self._credit_epoch,
                    sequence=sequence,
                    allowed_step=allowed_step,
                ),
            )
