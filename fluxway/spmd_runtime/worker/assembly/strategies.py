"""Assembly strategies, compiled plan, and dispatch entry points (Layer 3B, OCP/SSOT)."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Protocol, TYPE_CHECKING

import numpy as np

from fluxway.common.graph import (
    CompiledDependency,
    CompiledLogicalTensor,
    CompiledTensorTransfer,
)
from fluxway.common.tensor.backend import get_backend
from fluxway.common.tensor.dlpack import device_str_of
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.tensor.jit import jit_compile
from fluxway.common.tensor.index_descriptor import ContinuousIndex
from fluxway.common.tensor.ragged import ragged_level_count
from fluxway.common.tensor.sharding import PhysicalLayout
from fluxway.common.tensor.transport_tensor import SymmetryReceipt, TransportTensor
from fluxway.profiler.recorder import (
    WORKER_ASSEMBLE_CAT_VALUES,
    WORKER_ASSEMBLE_FILTER_SHARDS,
    WORKER_ASSEMBLE_MERGE_METADATA,
    WORKER_ASSEMBLE_SCATTER,
    WORKER_ASSEMBLE_SORT,
)
from fluxway.spmd_runtime.worker.assembly.buffer_domain import (
    allocate_mutable_buffer,
    finalize_mutable_buffer_to_backend,
    invert_permutation_1d,
    normalize_device_str,
    to_domain_int64,
    to_matching_tensor,
)
from fluxway.spmd_runtime.worker.assembly.shard_ops import (
    AssemblyMetadataConsensus,
    assert_no_lossy_float_to_int,
    collect_source_shards,
    continuous_index_is_strictly_increasing,
    describe_shard_flow_for_error,
    flatten_shards,
    get_shard_routing_indices,
    get_shard_values,
    is_strictly_increasing_1d,
    maybe_merge_receipts,
    merge_index_descriptors,
    merge_nested_splits,
    normalize_and_cat_shards,
    normalize_global_shape,
    require_shard_key,
    validate_assembly_metadata,
    validate_layout_global_shape,
    wrap_shard_for_operator,
)
from fluxway.spmd_runtime.worker.assembly.sinks import (
    IndexedScatterSink,
    TargetBufferSink,
)
from fluxway.transport.coherence import LAYOUT_FLAG_NON_CANONICAL_PLACEMENT
from fluxway.transport.frame import PayloadRole, TensorEntryKind

if TYPE_CHECKING:
    from fluxway.spmd_runtime.worker.operator_manager.operator_manager import (
        ResolvedDependencyRoute,
    )


class AssemblyRouteResolver(Protocol):
    def get_predecessor_route(
        self,
        op_name: str,
        transfer_code: int,
    ) -> ResolvedDependencyRoute: ...

    def get_transfer_source_layout(
        self,
        op_name: str,
        transfer_code: int,
    ) -> PhysicalLayout: ...

    def get_transfer_target_layout(
        self,
        op_name: str,
        transfer_code: int,
    ) -> PhysicalLayout: ...

    def resolve_tensor_producers(
        self,
        op_name: str,
        transfer_code: int,
        current_rank: int,
        step: int = 0,
        *,
        global_shape: tuple[int, ...] | None = None,
    ) -> list[int]: ...


@dataclass(frozen=True, slots=True)
class CompiledAssemblePlan:
    op_name: str
    dependency: CompiledDependency
    transfer: CompiledTensorTransfer
    logical_tensor: CompiledLogicalTensor
    source_spmd_id: str
    source_layout: PhysicalLayout
    target_layout: PhysicalLayout

    @property
    def transfer_code(self) -> int:
        return self.transfer.transfer_code

    @property
    def tensor_identity(self) -> str:
        return (
            f"logical_tensor={self.logical_tensor.name!r} "
            f"logical_tensor_id={self.logical_tensor.logical_tensor_id}"
        )

    @property
    def assembles_to_dynamic(self) -> bool:
        return self.target_layout.is_content_addressable

    @property
    def has_dynamic_predecessor(self) -> bool:
        return self.source_layout.is_content_addressable

    @property
    def dynamic_to_static(self) -> bool:
        return self.has_dynamic_predecessor and not self.assembles_to_dynamic

    def filter_shards(
        self,
        *,
        op_manager: AssemblyRouteResolver,
        worker_rank: int,
        step: int,
        shards_dict: dict[Any, list[Any]],
        flatten_shards: Callable[[dict[Any, list[Any]], int], list[Any]],
        global_shape: tuple[int, ...] | None = None,
        include_all_arrived: bool = False,
    ) -> list[Any]:
        if (
            self.dynamic_to_static
            or self.transfer.uses_receipt_routing
            or include_all_arrived
        ):
            return collect_source_shards(
                self.source_spmd_id,
                shards_dict,
                flatten_shards,
            )

        filtered_shards: list[Any] = []
        producer_ranks = op_manager.resolve_tensor_producers(
            self.op_name,
            self.transfer_code,
            worker_rank,
            step=step,
            global_shape=global_shape,
        )
        for rank in producer_ranks:
            key = (self.source_spmd_id, rank)
            if key in shards_dict:
                filtered_shards.extend(flatten_shards({key: shards_dict[key]}, 0))
        return filtered_shards

    def collect_arrived_shards(
        self,
        shards_dict: dict[Any, list[Any]],
        flatten_shards: Callable[[dict[Any, list[Any]], int], list[Any]],
    ) -> list[Any]:
        return collect_source_shards(
            self.source_spmd_id,
            shards_dict,
            flatten_shards,
        )

    def collect_arrivals(
        self,
        arrivals_dict: dict[Any, dict[str, Any]],
    ) -> dict[tuple[str, int], dict[str, Any]]:
        arrivals: dict[tuple[str, int], dict[str, Any]] = {}
        for key, meta in arrivals_dict.items():
            shard_key = require_shard_key(key)
            if shard_key[0] == self.source_spmd_id:
                arrivals[shard_key] = meta
        return arrivals

    def completed_without_tensor(
        self,
        arrivals_dict: dict[Any, dict[str, Any]],
    ) -> bool:
        if not arrivals_dict:
            raise ValueError(
                f"Transfer code {self.transfer_code} has no arrival metadata."
            )
        completed_without_tensor = True
        for key, metadata in arrivals_dict.items():
            source_spmd_id, _ = require_shard_key(key)
            if source_spmd_id != self.source_spmd_id:
                raise ValueError(
                    f"Transfer code {self.transfer_code} received unexpected source "
                    f"{source_spmd_id!r}; expected {self.source_spmd_id!r}."
                )
            raw_kind = metadata.get("tensor_kind")
            if raw_kind is None:
                raise ValueError(
                    f"Transfer code {self.transfer_code} arrival {key!r} lacks "
                    "tensor_kind."
                )
            tensor_kind = TensorEntryKind(int(raw_kind))
            if tensor_kind is TensorEntryKind.NOT_APPLICABLE:
                raise ValueError(
                    f"Tensor transfer code {self.transfer_code} cannot use "
                    "NOT_APPLICABLE."
                )
            if tensor_kind is not TensorEntryKind.COMPLETED_WITHOUT_TENSOR:
                completed_without_tensor = False
        return completed_without_tensor


def compile_assemble_plan(
    *,
    op_manager: AssemblyRouteResolver,
    op_name: str,
    transfer_code: int,
) -> CompiledAssemblePlan:
    route = op_manager.get_predecessor_route(op_name, transfer_code)
    return CompiledAssemblePlan(
        op_name=op_name,
        dependency=route.dependency,
        transfer=route.transfer,
        logical_tensor=route.logical_tensor,
        source_spmd_id=route.spmd_id,
        source_layout=op_manager.get_transfer_source_layout(op_name, transfer_code),
        target_layout=op_manager.get_transfer_target_layout(op_name, transfer_code),
    )


def _detail_span(
    profiler_recorder: Any | None,
    *,
    spec: Any,
    op_name: str,
    transfer_code: int,
    logical_tensor_id: int,
    step: int,
    first_count: int,
    second_count: int = 0,
) -> Any:
    if profiler_recorder is None:
        return nullcontext()
    return profiler_recorder.worker_assemble_detail(
        spec=spec,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=first_count,
        second_count=second_count,
    )


@jit_compile(static_argnums=())
def _jit_sort_fused(values, origin_indices, routing_indices, receipt_tags):
    backend = get_backend()
    sort_idx = backend.argsort(origin_indices)
    return (
        backend.take(values, sort_idx),
        backend.take(origin_indices, sort_idx),
        backend.take(routing_indices, sort_idx),
        backend.take(receipt_tags, sort_idx),
        sort_idx,
    )


def _pad_tensor_to_power_of_2(tensor, original_length: int, cap: int, pad_value=0):
    if cap == original_length:
        return tensor
    backend = get_backend()
    pad_shape = list(backend.shape(tensor))
    pad_shape[0] = cap - original_length
    dev = backend.device_of(tensor)
    if pad_value == 0:
        zeros = backend.zeros(tuple(pad_shape), dtype=backend.dtype(tensor), device=dev)
    else:
        zeros = backend.full(
            tuple(pad_shape), pad_value, dtype=backend.dtype(tensor), device=dev
        )
    return backend.cat([tensor, zeros], dim=0)


def _filter_shards_traced(
    *,
    profiler_recorder: Any | None,
    op_name: str,
    transfer_code: int,
    logical_tensor_id: int,
    step: int,
    shards: dict[Any, list[Any]],
    collect_fn: Callable[[], list[Any]],
) -> list[Any]:
    shard_count = (
        sum(len(items) for items in shards.values())
        if profiler_recorder is not None
        else 0
    )
    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_FILTER_SHARDS,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=len(shards),
        second_count=shard_count,
    ):
        return collect_fn()


def _can_scatter_non_canonical_static(
    *,
    is_non_canonical_or_receipt: bool,
    uses_receipt_routing: bool,
    consensus_global_shape: tuple[int, ...] | None,
    input_layout: PhysicalLayout,
    shard_list: list[Any],
) -> bool:
    return (
        is_non_canonical_or_receipt
        and not uses_receipt_routing
        and consensus_global_shape is not None
        and input_layout.is_static
        and bool(input_layout.partitions)
        and any(input_layout.shard_size(d) > 1 for d in input_layout.partitions)
        and all(
            not getattr(shard, "is_ragged", False)
            and shard.origin_indices_materialized is not None
            for shard in shard_list
        )
    )


def _scatter_shards_via_sink(
    *,
    shard_list: list[Any],
    op_name: str,
    transfer_code: int,
    logical_tensor_id: int,
    step: int,
    worker_rank: int,
    shards: dict[Any, list[Any]],
    input_layout: PhysicalLayout,
    assemble_plan: CompiledAssemblePlan,
    consensus_global_shape: tuple[int, ...] | None,
    backend: Any,
    profiler_recorder: Any | None,
    allow_routing_fallback: bool,
    require_complete_coverage: bool,
) -> TransportTensor:
    sink = IndexedScatterSink(
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        consumer_rank=worker_rank,
        target_layout=input_layout,
        device_str=normalize_device_str(backend.default_device),
        backend_name=backend.name(),
    )
    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_SCATTER,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=len(shard_list),
    ):
        for shard in shard_list:
            idx = shard.origin_indices_materialized
            if idx is None and allow_routing_fallback:
                idx = get_shard_routing_indices(shard)
            sink.scatter_shard(
                values=get_shard_values(shard),
                global_indices=idx,
                global_shape=normalize_global_shape(shard.global_shape),
                receipt=shard.receipt,
                is_ragged=getattr(shard, "is_ragged", False),
            )
    return sink.finalize(
        backend=backend,
        consensus_global_shape=consensus_global_shape,
        require_complete_coverage=require_complete_coverage,
        flow_detail_fn=lambda: describe_shard_flow_for_error(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            worker_rank=worker_rank,
            shards_dict=shards,
            filtered_shards=shard_list,
            input_layout=input_layout,
            assemble_plan=assemble_plan,
        ),
    )


def assemble_routing_miss_tensor(
    *,
    op_name: str,
    transfer_code: int,
    step: int,
    arrivals: dict[Any, dict[str, Any]],
    assemble_plan: CompiledAssemblePlan,
    consensus: AssemblyMetadataConsensus | None = None,
) -> TransportTensor:
    if consensus is None:
        consensus = validate_assembly_metadata(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            assemble_plan=assemble_plan,
            shards=None,
            arrivals=arrivals,
        )

    source_arrivals = consensus.source_arrivals
    tensor_identity = assemble_plan.tensor_identity
    expected_values = {
        int(meta.get("expected_count", 0)) for meta in source_arrivals.values()
    }
    if len(expected_values) != 1:
        raise ValueError(
            f"[Fluxway Protocol Error] Conflicting expected_count metadata "
            f"for routing-miss tensor op={op_name} "
            f"transfer_code={transfer_code} {tensor_identity} "
            f"step={step}: {sorted(expected_values)}."
        )
    expected = next(iter(expected_values), 0)
    if expected <= 0:
        raise ValueError(
            f"[Fluxway Protocol Error] Missing expected_count for routing-miss "
            f"tensor op={op_name} transfer_code={transfer_code} "
            f"{tensor_identity} step={step}."
        )
    if len(source_arrivals) != expected:
        raise ValueError(
            f"[Fluxway Protocol Error] Incomplete routing-miss tensor "
            f"arrival metadata op={op_name} transfer_code={transfer_code} "
            f"{tensor_identity} step={step}: "
            f"arrived={len(source_arrivals)} expected={expected}."
        )

    routing_miss_arrivals = {}
    for key, meta in consensus.participating_arrivals.items():
        tensor_kind = TensorEntryKind(int(meta["tensor_kind"]))
        if tensor_kind is TensorEntryKind.ROUTING_MISS:
            routing_miss_arrivals[key] = meta
            continue
        raise ValueError(
            f"[Fluxway Protocol Error] Tensor kind {tensor_kind.name} has no "
            f"business shard op={op_name} transfer_code={transfer_code} "
            f"{tensor_identity} step={step} sender={key}."
        )
    if not routing_miss_arrivals:
        raise ValueError(
            f"[Fluxway Protocol Error] Transfer completed without tensor but "
            f"reached dynamic assembly op={op_name} transfer_code={transfer_code} "
            f"{tensor_identity} step={step}."
        )

    first_meta = next(iter(routing_miss_arrivals.values()))
    first_schema = tuple(first_meta.get("payload_schema") or ())
    if not first_schema:
        raise ValueError(
            f"[Fluxway Protocol Error] Routing-miss tensor lacks payload schema "
            f"op={op_name} transfer_code={transfer_code} "
            f"{tensor_identity} step={step}."
        )
    for key, meta in routing_miss_arrivals.items():
        schema = tuple(meta.get("payload_schema") or ())
        if schema != first_schema:
            raise ValueError(
                f"[Fluxway Protocol Error] Routing-miss schema mismatch "
                f"op={op_name} transfer_code={transfer_code} "
                f"{tensor_identity} step={step} sender={key}."
            )

    value_schema = [
        schema_entry
        for schema_entry in first_schema
        if int(schema_entry["role"]) == int(PayloadRole.VALUES)
    ]
    if len(value_schema) != 1:
        raise ValueError(
            f"[Fluxway Protocol Error] Routing-miss tensor requires exactly "
            f"one VALUES payload schema op={op_name} "
            f"transfer_code={transfer_code} {tensor_identity} "
            f"step={step}; got {len(value_schema)}."
        )
    lengths = [
        entry
        for entry in first_schema
        if int(entry["role"]) == int(PayloadRole.RAGGED_LENGTHS)
    ]
    if any(
        ragged_level_count(int(meta["meta_state"])) != len(lengths)
        for meta in routing_miss_arrivals.values()
    ):
        raise ValueError(f"routing-miss ragged schema mismatch for {tensor_identity}")
    shape = list(value_schema[0]["shape"])
    if not shape:
        shape = [0]
    shape[0] = 0

    backend = get_backend()
    values = backend.zeros(
        tuple(shape), dtype=backend.resolve_dtype(value_schema[0]["dtype"])
    )
    sender_world_sizes = {
        int(meta.get("sender_world_size", 0)) for meta in source_arrivals.values()
    }
    if len(sender_world_sizes) != 1:
        raise ValueError(
            f"[Fluxway Protocol Error] Conflicting sender_world_size metadata "
            f"for routing-miss tensor op={op_name} "
            f"transfer_code={transfer_code} {tensor_identity} "
            f"step={step}: {sorted(sender_world_sizes)}."
        )
    sender_world_size = next(iter(sender_world_sizes), 0)
    if sender_world_size <= 0:
        raise ValueError(
            f"[Fluxway Protocol Error] Missing sender_world_size for routing-miss "
            f"tensor op={op_name} transfer_code={transfer_code} "
            f"{tensor_identity} step={step}."
        )
    receipt = SymmetryReceipt(
        sender_world_size,
        backend.zeros((0,), dtype=backend.int32()),
    )
    return TransportTensor(
        values,
        nested_splits=[
            backend.zeros((1,), dtype=backend.resolve_dtype(entry["dtype"]))
            for entry in lengths
        ],
        global_shape=consensus.global_shape,
        receipt=receipt,
    )


def assemble_static_to_static(
    *,
    op_name: str,
    transfer_code: int,
    step: int,
    worker_rank: int,
    shards: dict[Any, list[Any]],
    arrivals: dict[Any, dict[str, Any]] | None,
    input_layout: PhysicalLayout,
    assemble_plan: CompiledAssemblePlan,
    op_manager: AssemblyRouteResolver,
    profiler_recorder: Any | None = None,
) -> TransportTensor:
    logical_tensor_id = assemble_plan.transfer.logical_tensor_id
    consensus = validate_assembly_metadata(
        op_name=op_name,
        transfer_code=transfer_code,
        step=step,
        assemble_plan=assemble_plan,
        shards=shards,
        arrivals=arrivals,
    )

    if (
        not shards
        and arrivals
        and consensus.global_shape
        and input_layout.shard_extent(
            worker_rank, input_layout.primary_routing_dim, consensus.global_shape
        )
        == 0
    ):
        return assemble_routing_miss_tensor(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            arrivals=arrivals,
            assemble_plan=assemble_plan,
            consensus=consensus,
        )

    is_non_canonical_or_receipt = assemble_plan.transfer.uses_receipt_routing or any(
        TensorEntryKind(int(meta["tensor_kind"])) is TensorEntryKind.ROUTING_MISS
        or bool(int(meta.get("meta_state", 0)) & LAYOUT_FLAG_NON_CANONICAL_PLACEMENT)
        for meta in consensus.participating_arrivals.values()
    )

    shard_list = _filter_shards_traced(
        profiler_recorder=profiler_recorder,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        shards=shards,
        collect_fn=lambda: assemble_plan.filter_shards(
            op_manager=op_manager,
            worker_rank=worker_rank,
            step=step,
            shards_dict=shards,
            flatten_shards=flatten_shards,
            global_shape=consensus.global_shape,
            include_all_arrived=is_non_canonical_or_receipt,
        ),
    )

    if not shard_list:
        flow_detail = describe_shard_flow_for_error(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            worker_rank=worker_rank,
            shards_dict=shards,
            filtered_shards=shard_list,
            input_layout=input_layout,
            assemble_plan=assemble_plan,
        )
        raise ValueError(
            f"[Fluxway Assembly Error] Static-to-static assembly for op "
            f"'{op_name}' (transfer_code={transfer_code}, "
            f"logical_tensor_id={logical_tensor_id}, rank {worker_rank}, step {step}) "
            f"received no routed shards. Flow detail: {flow_detail}"
        )

    if _can_scatter_non_canonical_static(
        is_non_canonical_or_receipt=is_non_canonical_or_receipt,
        uses_receipt_routing=assemble_plan.transfer.uses_receipt_routing,
        consensus_global_shape=consensus.global_shape,
        input_layout=input_layout,
        shard_list=shard_list,
    ):
        return _scatter_shards_via_sink(
            shard_list=shard_list,
            op_name=op_name,
            transfer_code=transfer_code,
            logical_tensor_id=logical_tensor_id,
            step=step,
            worker_rank=worker_rank,
            shards=shards,
            input_layout=input_layout,
            assemble_plan=assemble_plan,
            consensus_global_shape=consensus.global_shape,
            backend=get_backend(),
            profiler_recorder=profiler_recorder,
            allow_routing_fallback=False,
            require_complete_coverage=True,
        )

    if len(shard_list) == 1:
        return wrap_shard_for_operator(shard_list[0])

    flat_values = [get_shard_values(shard) for shard in shard_list]
    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_CAT_VALUES,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=len(flat_values),
    ):
        merged_values = normalize_and_cat_shards(flat_values, dim=0)
    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_MERGE_METADATA,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=len(shard_list),
    ):
        merged_nested_splits = merge_nested_splits(shard_list)
        merged_routing_indices = merge_index_descriptors(shard_list, "routing_indices")
        merged_origin_indices = merge_index_descriptors(shard_list, "origin_indices")
        merged_receipt = maybe_merge_receipts(shard_list)

    return TransportTensor(
        merged_values,
        nested_splits=merged_nested_splits,
        routing_indices=merged_routing_indices,
        origin_indices=merged_origin_indices,
        global_shape=consensus.global_shape,
        receipt=merged_receipt,
    )


def assemble_dynamic_to_static(
    *,
    op_name: str,
    transfer_code: int,
    step: int,
    worker_rank: int,
    shards: dict[Any, list[Any]],
    arrivals: dict[Any, dict[str, Any]] | None,
    input_layout: PhysicalLayout,
    assemble_plan: CompiledAssemblePlan,
    op_manager: AssemblyRouteResolver,
    profiler_recorder: Any | None = None,
) -> TransportTensor:
    backend = get_backend()
    logical_tensor_id = assemble_plan.transfer.logical_tensor_id

    consensus = validate_assembly_metadata(
        op_name=op_name,
        transfer_code=transfer_code,
        step=step,
        assemble_plan=assemble_plan,
        shards=shards,
        arrivals=arrivals,
    )

    layout_global_shape = normalize_global_shape(input_layout.global_shape)
    global_shape = validate_layout_global_shape(
        consensus.global_shape,
        layout_global_shape,
        context=(
            f"op={op_name} transfer_code={transfer_code} "
            f"{assemble_plan.tensor_identity} step={step}"
        ),
    )

    filtered_shards = _filter_shards_traced(
        profiler_recorder=profiler_recorder,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        shards=shards,
        collect_fn=lambda: assemble_plan.filter_shards(
            op_manager=op_manager,
            worker_rank=worker_rank,
            step=step,
            shards_dict=shards,
            flatten_shards=flatten_shards,
        ),
    )

    return _scatter_shards_via_sink(
        shard_list=filtered_shards,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        worker_rank=worker_rank,
        shards=shards,
        input_layout=input_layout,
        assemble_plan=assemble_plan,
        consensus_global_shape=global_shape,
        backend=backend,
        profiler_recorder=profiler_recorder,
        allow_routing_fallback=True,
        require_complete_coverage=False,
    )


def _select_cat_prototype(
    tensors: list[Any], *, backend: Any
) -> tuple[Any, tuple[int, ...], Any]:
    for tensor in tensors:
        shape = backend.shape(tensor)
        if all(extent > 0 for extent in shape):
            return tensor, shape, backend.dtype(tensor)
    for tensor in tensors:
        shape = backend.shape(tensor)
        if shape and shape[0] > 0:
            return tensor, shape, backend.dtype(tensor)
    first = tensors[0]
    return first, backend.shape(first), backend.dtype(first)


def _collect_consistent_routing_indices(
    filtered_shards: list[Any],
    *,
    op_name: str,
    transfer_code: int,
    logical_tensor_id: int,
) -> list[Any] | None:
    if not any(
        get_shard_routing_indices(shard) is not None for shard in filtered_shards
    ):
        return None
    routing_list: list[Any] = []
    for shard in filtered_shards:
        idx = get_shard_routing_indices(shard)
        if idx is None:
            raise ValueError(
                f"[Fluxway Protocol Error] Dynamic assembly for op "
                f"'{op_name}' (transfer_code={transfer_code}, "
                f"logical_tensor_id={logical_tensor_id}) received an inconsistent "
                f"set of shards: some carry routing_indices and some "
                f"do not.  routing_indices encode per-row *global* "
                f"positions; producers must agree on whether to emit "
                f"them.  An arange fallback would generate "
                f"sender-local positions that collide across senders "
                f"and silently corrupt downstream routing."
            )
        routing_list.append(idx)
    return routing_list


def fused_sorted_gather_to_dynamic(
    *,
    filtered_shards: list[Any],
    merged_origin_indices: Any,
    global_shape: tuple[int, ...] | None,
    op_name: str,
    transfer_code: int,
    logical_tensor_id: int,
    step: int,
    backend: Any,
    profiler_recorder: Any | None = None,
) -> TransportTensor:
    """Single-pass Fused Gather-Cat for multi-shard eager To-Dynamic origin sorting."""
    values_list = [get_shard_values(shard) for shard in filtered_shards]
    shard_shapes = [backend.shape(vals) for vals in values_list]
    for shape in shard_shapes:
        if not shape:
            raise ValueError(
                f"[Fluxway Assembly Error] Fused to-dynamic sort requires at least 1-D shards, "
                f"got 0-D shard in op '{op_name}' (transfer_code={transfer_code}, step={step})."
            )
    shard_lengths = [shape[0] for shape in shard_shapes]
    actual_len = sum(shard_lengths)
    origin_len = backend.shape(merged_origin_indices)[0]
    if origin_len != actual_len:
        raise ValueError(
            f"[Fluxway Assembly Error] To-dynamic origin_indices length {origin_len} "
            f"disagrees with total shard rows {actual_len} for op '{op_name}' "
            f"(transfer_code={transfer_code}, logical_tensor_id={logical_tensor_id}, step={step})."
        )

    proto_tensor, proto_shape, proto_dtype = _select_cat_prototype(
        values_list, backend=backend
    )
    for vals, shape in zip(values_list, shard_shapes, strict=True):
        if shape[0] > 0 and shape[1:] != proto_shape[1:]:
            raise ValueError(
                f"[Fluxway Assembly Error] Incompatible shard trailing shape {shape} "
                f"vs prototype {proto_shape} in op '{op_name}' "
                f"(transfer_code={transfer_code}, step={step})."
            )
        assert_no_lossy_float_to_int(
            backend.dtype(vals), proto_dtype, context="fused to-dynamic sort"
        )

    routing_list = _collect_consistent_routing_indices(
        filtered_shards,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
    )

    raw_receipts = [shard.receipt for shard in filtered_shards]
    any_has_receipts = any(r is not None for r in raw_receipts)
    all_have_receipts = bool(raw_receipts) and all(r is not None for r in raw_receipts)
    if any_has_receipts and not all_have_receipts:
        raise ValueError(
            f"[Fluxway Protocol Error] Partial SymmetryReceipt metadata in fused "
            f"to-dynamic sort for op '{op_name}' (transfer_code={transfer_code}, step={step})."
        )
    receipt_world_size: int | None = None
    scalar_receipt: SymmetryReceipt | None = None
    need_vector_receipt = False
    if all_have_receipts:
        domains = {r.world_size for r in raw_receipts}
        if len(domains) != 1:
            raise ValueError(
                f"Cannot concatenate receipts from different rank domains: {sorted(domains)}."
            )
        receipt_world_size = next(iter(domains))
        for r, length in zip(raw_receipts, shard_lengths, strict=True):
            if not r.is_scalar():
                r.validate_entity_count(length)
        if all(r.is_scalar() for r in raw_receipts):
            first_rank = raw_receipts[0].sender_rank_tags
            if all(r.sender_rank_tags == first_rank for r in raw_receipts):
                scalar_receipt = SymmetryReceipt(receipt_world_size, first_rank)
            else:
                need_vector_receipt = True
        else:
            need_vector_receipt = True

    device_str = device_str_of(proto_tensor)
    backend_name = backend.name()
    out_shape = (actual_len, *proto_shape[1:])

    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_SORT,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=actual_len,
        second_count=len(filtered_shards),
    ):
        sort_idx = backend.argsort(merged_origin_indices)
        sort_idx_native = to_domain_int64(
            sort_idx, backend_name=backend_name, device_str=device_str
        )
        dst_pos = invert_permutation_1d(sort_idx_native)
        sorted_origin = backend.take(merged_origin_indices, sort_idx)

        out_values = allocate_mutable_buffer(
            out_shape,
            proto_dtype,
            zero_init=False,
            device_str=device_str,
            backend_name=backend_name,
        )

        out_routing: Any | None = None
        if routing_list is not None:
            _, r_proto_shape, routing_proto_dtype = _select_cat_prototype(
                routing_list, backend=backend
            )
            out_routing = allocate_mutable_buffer(
                (actual_len, *r_proto_shape[1:]),
                routing_proto_dtype,
                zero_init=False,
                device_str=device_str,
                backend_name=backend_name,
            )

        out_receipt_tags: Any | None = None
        if need_vector_receipt:
            out_receipt_tags = allocate_mutable_buffer(
                (actual_len,),
                np.int32,
                zero_init=False,
                device_str=device_str,
                backend_name=backend_name,
            )

        cursor = 0
        for shard_idx, (vals, length) in enumerate(
            zip(values_list, shard_lengths, strict=True)
        ):
            if length == 0:
                continue
            shard_dst = dst_pos[cursor : cursor + length]
            out_values[shard_dst] = to_matching_tensor(vals, like_target=out_values)

            if out_routing is not None and routing_list is not None:
                out_routing[shard_dst] = to_matching_tensor(
                    routing_list[shard_idx], like_target=out_routing
                )

            if out_receipt_tags is not None:
                receipt = raw_receipts[shard_idx]
                if receipt.is_scalar():
                    out_receipt_tags[shard_dst] = int(receipt.sender_rank_tags)
                else:
                    out_receipt_tags[shard_dst] = to_matching_tensor(
                        receipt.sender_rank_tags, like_target=out_receipt_tags
                    )
            cursor += length

    final_values = finalize_mutable_buffer_to_backend(out_values, backend=backend)
    final_routing = (
        finalize_mutable_buffer_to_backend(out_routing, backend=backend)
        if out_routing is not None
        else None
    )

    out_receipt: SymmetryReceipt | None
    if scalar_receipt is not None:
        out_receipt = scalar_receipt
    elif out_receipt_tags is not None and receipt_world_size is not None:
        out_receipt = SymmetryReceipt(
            receipt_world_size,
            finalize_mutable_buffer_to_backend(out_receipt_tags, backend=backend),
        )
    else:
        out_receipt = None

    return TransportTensor(
        final_values,
        nested_splits=[],
        routing_indices=final_routing,
        global_shape=global_shape,
        receipt=out_receipt,
        origin_indices=sorted_origin,
    )


def assemble_to_dynamic(
    *,
    op_name: str,
    transfer_code: int,
    step: int,
    worker_rank: int,
    shards: dict[Any, list[Any]],
    arrivals: dict[Any, dict[str, Any]],
    assemble_plan: CompiledAssemblePlan,
    profiler_recorder: Any | None = None,
    monitor_accumulator: Any | None = None,
) -> TransportTensor:
    backend = get_backend()
    logical_tensor_id = assemble_plan.transfer.logical_tensor_id

    filtered_shards = _filter_shards_traced(
        profiler_recorder=profiler_recorder,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        shards=shards,
        collect_fn=lambda: assemble_plan.collect_arrived_shards(shards, flatten_shards),
    )

    consensus = validate_assembly_metadata(
        op_name=op_name,
        transfer_code=transfer_code,
        step=step,
        assemble_plan=assemble_plan,
        shards=shards,
        arrivals=arrivals,
    )

    if not filtered_shards:
        if consensus.source_arrivals:
            return assemble_routing_miss_tensor(
                op_name=op_name,
                transfer_code=transfer_code,
                step=step,
                arrivals=arrivals,
                assemble_plan=assemble_plan,
                consensus=consensus,
            )
        flow_detail = describe_shard_flow_for_error(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            worker_rank=worker_rank,
            shards_dict=shards,
            filtered_shards=filtered_shards,
            input_layout=None,
            assemble_plan=assemble_plan,
        )
        raise ValueError(
            f"[Fluxway Assembly Error] Dynamic assembly for op '{op_name}' "
            f"(transfer_code={transfer_code}, logical_tensor_id={logical_tensor_id}, "
            f"rank {worker_rank}, step {step}) received no "
            "arrived shards. Dynamic inputs require an explicit empty or "
            "non-empty packet from every expected sender; synthesizing an "
            f"empty TransportTensor would hide a transport/barrier bug. "
            f"Flow detail: {flow_detail}"
        )

    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_MERGE_METADATA,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=len(filtered_shards),
    ):
        merged_origin_descriptor = merge_index_descriptors(
            filtered_shards,
            "origin_indices",
            require_all_if_any=True,
        )

    is_any_ragged = any(getattr(shard, "is_ragged", False) for shard in filtered_shards)
    requires_static_shapes = backend.requires_static_shapes()
    merged_origin_indices = None
    needs_sort = False
    if merged_origin_descriptor is not None:
        if isinstance(merged_origin_descriptor, ContinuousIndex):
            origin_is_identity_sorted = continuous_index_is_strictly_increasing(
                merged_origin_descriptor
            )
        elif is_any_ragged or not requires_static_shapes:
            merged_origin_indices = merged_origin_descriptor.materialize()
            origin_is_identity_sorted = is_strictly_increasing_1d(merged_origin_indices)
        else:
            origin_is_identity_sorted = False
        if is_any_ragged:
            if not origin_is_identity_sorted:
                raise ValueError(
                    f"[Fluxway Assembly Error] To-dynamic assembly for op '{op_name}' "
                    f"(transfer_code={transfer_code}, logical_tensor_id={logical_tensor_id}, step={step}) "
                    "received ragged shards with unsorted origin_indices; flat value sorting "
                    "cannot preserve ragged nested_splits boundaries."
                )
            needs_sort = False
        else:
            needs_sort = requires_static_shapes or not origin_is_identity_sorted

    if (
        needs_sort
        and not requires_static_shapes
        and not is_any_ragged
        and len(filtered_shards) >= 2
        and merged_origin_descriptor is not None
    ):
        if merged_origin_indices is None:
            merged_origin_indices = merged_origin_descriptor.materialize()
        return fused_sorted_gather_to_dynamic(
            filtered_shards=filtered_shards,
            merged_origin_indices=merged_origin_indices,
            global_shape=consensus.global_shape,
            op_name=op_name,
            transfer_code=transfer_code,
            logical_tensor_id=logical_tensor_id,
            step=step,
            backend=backend,
            profiler_recorder=profiler_recorder,
        )

    all_values_list = [get_shard_values(shard) for shard in filtered_shards]
    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_CAT_VALUES,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=len(all_values_list),
    ):
        merged_values = normalize_and_cat_shards(all_values_list, dim=0)
    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_MERGE_METADATA,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=len(filtered_shards),
    ):
        merged_nested_splits = merge_nested_splits(filtered_shards)

    merged_routing_indices = None
    indices_list = _collect_consistent_routing_indices(
        filtered_shards,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
    )
    if indices_list is not None:
        with _detail_span(
            profiler_recorder,
            spec=WORKER_ASSEMBLE_MERGE_METADATA,
            op_name=op_name,
            transfer_code=transfer_code,
            logical_tensor_id=logical_tensor_id,
            step=step,
            first_count=len(indices_list),
        ):
            merged_routing_indices = normalize_and_cat_shards(indices_list, dim=0)

    with _detail_span(
        profiler_recorder,
        spec=WORKER_ASSEMBLE_MERGE_METADATA,
        op_name=op_name,
        transfer_code=transfer_code,
        logical_tensor_id=logical_tensor_id,
        step=step,
        first_count=len(filtered_shards),
    ):
        merged_receipt = maybe_merge_receipts(filtered_shards)

    if merged_origin_descriptor is not None:
        shape_merged = backend.shape(merged_values)
        actual_len: int = shape_merged[0] if shape_merged else 0

        if needs_sort:
            if merged_origin_indices is None:
                merged_origin_indices = merged_origin_descriptor.materialize()
            receipt_tags = None
            if merged_receipt is not None and not merged_receipt.is_scalar():
                receipt_tags = merged_receipt.sender_rank_tags

            if requires_static_shapes:
                dummy_routing = merged_routing_indices is None
                sort_routing = (
                    merged_origin_indices if dummy_routing else merged_routing_indices
                )
                dummy_receipt = receipt_tags is None
                raw_tags = merged_origin_indices if dummy_receipt else receipt_tags
                cap = 1 if actual_len <= 1 else 1 << (actual_len - 1).bit_length()
                if monitor_accumulator is not None:
                    monitor_accumulator.record_ragged_padding(actual_len, cap)

                sort_values = _pad_tensor_to_power_of_2(
                    merged_values, actual_len, cap, pad_value=0
                )
                sort_origin = _pad_tensor_to_power_of_2(
                    merged_origin_indices,
                    actual_len,
                    cap,
                    pad_value=DTypeRegistry.max_integer_sentinel(
                        backend.dtype(merged_origin_indices)
                    ),
                )
                sort_routing = _pad_tensor_to_power_of_2(
                    sort_routing, actual_len, cap, pad_value=0
                )
                sort_tags = _pad_tensor_to_power_of_2(
                    raw_tags, actual_len, cap, pad_value=0
                )

                with _detail_span(
                    profiler_recorder,
                    spec=WORKER_ASSEMBLE_SORT,
                    op_name=op_name,
                    transfer_code=transfer_code,
                    logical_tensor_id=logical_tensor_id,
                    step=step,
                    first_count=actual_len,
                    second_count=cap,
                ):
                    (
                        sorted_values,
                        sorted_origin,
                        sorted_routing,
                        sorted_tags,
                        _sort_idx,
                    ) = _jit_sort_fused(
                        sort_values, sort_origin, sort_routing, sort_tags
                    )

                merged_values = sorted_values[:actual_len]
                merged_origin_indices = sorted_origin[:actual_len]
                merged_routing_indices = (
                    sorted_routing[:actual_len] if not dummy_routing else None
                )
                if merged_receipt is not None and not dummy_receipt:
                    merged_receipt = SymmetryReceipt(
                        merged_receipt.world_size, sorted_tags[:actual_len]
                    )
            else:
                with _detail_span(
                    profiler_recorder,
                    spec=WORKER_ASSEMBLE_SORT,
                    op_name=op_name,
                    transfer_code=transfer_code,
                    logical_tensor_id=logical_tensor_id,
                    step=step,
                    first_count=actual_len,
                    second_count=actual_len,
                ):
                    sort_idx = backend.argsort(merged_origin_indices)
                    merged_values = backend.take(merged_values, sort_idx)
                    merged_origin_indices = backend.take(
                        merged_origin_indices, sort_idx
                    )
                    if merged_routing_indices is not None:
                        merged_routing_indices = backend.take(
                            merged_routing_indices, sort_idx
                        )
                    if merged_receipt is not None and receipt_tags is not None:
                        merged_receipt = SymmetryReceipt(
                            merged_receipt.world_size,
                            backend.take(receipt_tags, sort_idx),
                        )
        elif merged_origin_indices is None:
            merged_origin_indices = merged_origin_descriptor

    return TransportTensor(
        merged_values,
        nested_splits=merged_nested_splits,
        routing_indices=merged_routing_indices,
        global_shape=consensus.global_shape,
        receipt=merged_receipt,
        origin_indices=merged_origin_indices,
    )


def assemble_tensor_sync(
    *,
    op_name: str,
    transfer_code: int,
    step: int,
    worker_rank: int,
    shards: dict[Any, list[Any]],
    arrivals: dict[Any, dict[str, Any]],
    assemble_plan: CompiledAssemblePlan,
    op_manager: AssemblyRouteResolver,
    profiler_recorder: Any | None = None,
    placement_sink: TargetBufferSink | None = None,
    monitor_accumulator: Any | None = None,
) -> TransportTensor:
    if placement_sink is not None:
        if not placement_sink.matches_plan(assemble_plan):
            raise TypeError(
                f"Incompatible placement_sink {type(placement_sink).__name__} for "
                f"op '{op_name}' transfer_code={transfer_code}."
            )
        consensus = validate_assembly_metadata(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            assemble_plan=assemble_plan,
            shards=shards,
            arrivals=arrivals,
        )
        return placement_sink.finalize_assembled(
            backend=get_backend(),
            consensus=consensus,
            assemble_plan=assemble_plan,
            op_manager=op_manager,
            worker_rank=worker_rank,
            step=step,
            shards=shards,
        )

    if not shards and arrivals and assemble_plan.transfer.uses_receipt_routing:
        return assemble_routing_miss_tensor(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            arrivals=arrivals,
            assemble_plan=assemble_plan,
        )

    if assemble_plan.assembles_to_dynamic:
        return assemble_to_dynamic(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            worker_rank=worker_rank,
            shards=shards,
            arrivals=arrivals,
            assemble_plan=assemble_plan,
            profiler_recorder=profiler_recorder,
            monitor_accumulator=monitor_accumulator,
        )

    if assemble_plan.has_dynamic_predecessor:
        return assemble_dynamic_to_static(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            worker_rank=worker_rank,
            shards=shards,
            arrivals=arrivals,
            input_layout=assemble_plan.target_layout,
            assemble_plan=assemble_plan,
            op_manager=op_manager,
            profiler_recorder=profiler_recorder,
        )

    return assemble_static_to_static(
        op_name=op_name,
        transfer_code=transfer_code,
        step=step,
        worker_rank=worker_rank,
        shards=shards,
        arrivals=arrivals,
        input_layout=assemble_plan.target_layout,
        assemble_plan=assemble_plan,
        op_manager=op_manager,
        profiler_recorder=profiler_recorder,
    )


__all__ = [
    "AssemblyRouteResolver",
    "CompiledAssemblePlan",
    "assemble_dynamic_to_static",
    "assemble_routing_miss_tensor",
    "assemble_static_to_static",
    "assemble_tensor_sync",
    "assemble_to_dynamic",
    "compile_assemble_plan",
    "fused_sorted_gather_to_dynamic",
]
