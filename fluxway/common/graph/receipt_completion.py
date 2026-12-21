from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from fluxway.common.graph.policy import PeriodicInputBarrierConfig
from fluxway.common.tensor.sharding import ReferentialRouting

if TYPE_CHECKING:
    from fluxway.common.graph.ir import (
        CompiledDependency,
        CompiledTensorTransfer,
        OperatorKey,
    )


@dataclass(frozen=True, slots=True)
class CompiledReceiptRouting:
    input_transfer_code: int
    reference_path: str
    rank_count: int


@dataclass(frozen=True, slots=True)
class ReceiptCompletion:
    request_code: int
    server_count: int
    replies: tuple[tuple[str, int], ...]


def _same_step(edge: CompiledDependency, conditional: set[OperatorKey]) -> bool:
    if edge.spec.local_only or edge.spec.condition is not None:
        return False
    for op, mesh in (
        (edge.source_operator, edge.source_mesh),
        (edge.target_operator, edge.target_mesh),
    ):
        ranks = tuple(range(mesh.size))
        if (
            op.key in conditional
            or op.execution_layout.is_interleaved
            or isinstance(op.spec.barrier_config, PeriodicInputBarrierConfig)
            or op.execution_layout.cycle != (ranks,)
            or tuple(mesh.flatten()) != ranks
        ):
            return False
    return True


def _supports_request(
    edge: CompiledDependency, transfer: CompiledTensorTransfer
) -> bool:
    return (
        transfer.spec.unit_routing is None
        and not transfer.uses_receipt_routing
        and not transfer.target_sharding.is_referential
        and transfer.source_sharding.bind(edge.source_mesh).replica_size == 1
        and transfer.target_sharding.bind(edge.target_mesh).replica_size == 1
    )


def bind_receipt_completions(
    dependencies: list[CompiledDependency],
) -> tuple[CompiledDependency, ...]:
    followers: dict[
        tuple[OperatorKey, str], list[tuple[CompiledDependency, CompiledTensorTransfer]]
    ] = defaultdict(list)
    for edge in dependencies:
        for item in edge.transfers:
            routing = item.source_sharding.routing
            if isinstance(routing, ReferentialRouting):
                followers[edge.spec.source, routing.path].append((edge, item))
    if not followers:
        return tuple(dependencies)

    conditional = {
        edge.spec.target for edge in dependencies if edge.spec.condition is not None
    }
    eligible = {edge.code for edge in dependencies if _same_step(edge, conditional)}
    routes = {}
    plans = {}
    for request in dependencies:
        op = request.spec.target
        for source in request.transfers:
            path = f"{op.op_id}.{source.spec.target.name}"
            outputs = followers.get((op, path))
            if not outputs:
                continue
            symmetric = request.code in eligible and _supports_request(request, source)
            replies = []
            for edge, item in outputs:
                routing = item.source_sharding.routing
                if (
                    not isinstance(routing, ReferentialRouting)
                    or routing.logical_tensor_id != source.logical_tensor_id
                    or item.transfer_code in routes
                ):
                    raise ValueError(f"ambiguous receipt input {path!r}")
                routes[item.transfer_code] = CompiledReceiptRouting(
                    source.transfer_code, path, edge.target_world_size
                )
                if (
                    symmetric
                    and edge.code in eligible
                    and edge.spec.target.spmd_id == request.spec.source.spmd_id
                    and edge.target_operator.effective_input_sharding[
                        item.spec.target.name
                    ]
                    == source.source_sharding
                ):
                    replies.append((edge.spec.target.op_id, item.transfer_code))
            if replies:
                plan = ReceiptCompletion(
                    source.transfer_code, request.target_world_size, tuple(replies)
                )
                plans[source.transfer_code] = plan
                for _, code in replies:
                    plans[code] = plan

    def bind(item: CompiledTensorTransfer) -> CompiledTensorTransfer:
        return replace(
            item,
            receipt_routing=routes.get(item.transfer_code),
            completion=plans.get(item.transfer_code),
        )

    return tuple(
        replace(edge, transfers=tuple(map(bind, edge.transfers)))
        if any(
            t.transfer_code in plans or t.transfer_code in routes
            for t in edge.transfers
        )
        else edge
        for edge in dependencies
    )
