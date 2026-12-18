from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from fluxway.common.graph.receipt_completion import ReceiptCompletion
from fluxway.transport.communication import (
    TransportFrameBatch,
    build_transport_frame_batches,
)
from fluxway.transport.manifest import PAYLOAD_REPLY_COUNT, TensorEntryKind

if TYPE_CHECKING:
    import numpy as np
    from fluxway.spmd_runtime.worker.data_plane import CompiledSendPlan, StepFrameGroup


@dataclass(frozen=True, slots=True)
class ReceiptSource:
    op_name: str
    spmd_id: str
    world_size: int
    completion: ReceiptCompletion


@dataclass(frozen=True, slots=True)
class ReplyBinding:
    request: ReceiptCompletion
    senders: frozenset[int]


@dataclass(slots=True)
class _Request:
    plan: ReceiptCompletion
    preferred_rank: int
    active: dict[int, np.ndarray] = field(default_factory=dict)
    empty: tuple[int, np.ndarray] | None = None

    def record(self, rank: int, kind: TensorEntryKind, payload: np.ndarray) -> None:
        if kind is TensorEntryKind.TENSOR:
            self.active[rank] = payload
        elif not self.active and (self.empty is None or rank == self.preferred_rank):
            self.empty = rank, payload

    def bind(self) -> ReplyBinding:
        if not self.active:
            if self.empty is None:
                raise ValueError(
                    f"request transfer {self.plan.request_code} produced no frames"
                )
            rank, payload = self.empty
            self.active[rank] = payload
        for payload in self.active.values():
            payload[PAYLOAD_REPLY_COUNT] = len(self.active)
        return ReplyBinding(self.plan, frozenset(self.active))


def prepare_frame_batches(
    plan: CompiledSendPlan, groups: list[StepFrameGroup], *, batch_max_frames: int
) -> tuple[list[TransportFrameBatch], tuple[ReplyBinding, ...]]:
    if not plan.requests:
        return build_transport_frame_batches(
            groups, batch_max_frames=batch_max_frames
        ), ()

    requests = {
        req.request_code: _Request(req, plan.rank % req.server_count)
        for req in plan.requests.values()
    }

    def observe(
        code: int, rank: int, kind: TensorEntryKind, payload: np.ndarray
    ) -> None:
        request = requests.get(code)
        if request is not None:
            request.record(rank, kind, payload)

    batches = build_transport_frame_batches(
        groups, batch_max_frames=batch_max_frames, on_tensor_entry=observe
    )
    return batches, tuple(request.bind() for request in requests.values())
