"""Stateless shard helpers, metadata validation, and error diagnostics (Layer 1, SSOT)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

import numpy as np

from fluxway.common.tensor.backend import force_writable, get_backend
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.tensor.index_descriptor import (
    ContinuousIndex,
    IndexDescriptor,
)
from fluxway.common.tensor.sharding import PhysicalLayout, ShardingSpec
from fluxway.common.tensor.transport_tensor import (
    SymmetryReceipt,
    TransportTensor,
)
from fluxway.spmd_runtime.worker.shard_primitives import (
    TransportShardBase,
    extract_origin_descriptor,
    slice_leading_valid,
    unwrap_payload,
)
from fluxway.transport.manifest import TensorEntryKind

if TYPE_CHECKING:
    from fluxway.spmd_runtime.worker.assembly.strategies import CompiledAssemblePlan


@dataclass(frozen=True, slots=True)
class AssemblyMetadataConsensus:
    global_shape: tuple[int, ...] | None
    participating_arrivals: dict[tuple[str, int], dict[str, Any]]
    source_arrivals: dict[tuple[str, int], dict[str, Any]]


def normalize_routing_dim(target_layout: PhysicalLayout) -> int:
    routing_dim = target_layout.routing_dim
    if isinstance(routing_dim, list | tuple):
        return routing_dim[0]
    return routing_dim


def normalize_global_shape(raw_shape: Any) -> tuple[int, ...] | None:
    if raw_shape is None:
        return None
    return tuple(int(dim) for dim in raw_shape)


def require_shard_key(key: Any) -> tuple[str, int]:
    if (
        not isinstance(key, tuple)
        or len(key) != 2
        or not isinstance(key[0], str)
        or not isinstance(key[1], int)
    ):
        raise ValueError(f"Invalid tensor shard key {key!r}.")
    return key


def is_strictly_increasing_1d(tensor: Any) -> bool:
    backend = get_backend()
    shape = backend.shape(tensor)
    if not shape or shape[0] <= 1:
        return True
    return bool(backend.to_numpy(backend.min(tensor[1:] > tensor[:-1])))


def continuous_index_is_strictly_increasing(index: ContinuousIndex) -> bool:
    return index.count <= 1 or index.step > 0


def describe_layout_for_error(layout: ShardingSpec | PhysicalLayout | None) -> str:
    if layout is None:
        return "None"

    if isinstance(layout, ShardingSpec):
        strategy_name = type(layout.strategy).__name__
        return (
            f"ShardingSpec(strategy={strategy_name}, "
            f"content={layout.is_content_addressable}, "
            f"static={layout.is_static}, "
            f"partitions={layout.partitions}, "
            f"routing_dim={layout.routing_dim})"
        )

    if isinstance(layout, PhysicalLayout):
        strategy_name = type(layout.strategy).__name__
        return (
            f"PhysicalLayout(strategy={strategy_name}, "
            f"content={layout.is_content_addressable}, "
            f"static={layout.is_static}, "
            f"partitions={layout.partitions}, "
            f"routing_dim={layout.routing_dim}, "
            f"global_shape={layout.global_shape}, "
            f"mesh_shape={layout.mesh.shape}, "
            f"mesh_axes={layout.mesh.axis_names})"
        )

    raise TypeError(
        f"[Fluxway Protocol Error] Unsupported layout descriptor "
        f"{type(layout).__name__}; expected ShardingSpec, PhysicalLayout, or None."
    )


def get_shard_values(obj: Any) -> Any:
    if isinstance(obj, (TransportTensor, TransportShardBase)):
        return obj.flat_values
    return obj


def get_shard_routing_indices(obj: Any) -> Any | None:
    if isinstance(obj, (TransportTensor, TransportShardBase)):
        return obj.routing_indices_materialized
    return None


def flatten_shards(
    shards: dict[tuple[str, int], list[Any]], index: int = 0
) -> list[Any]:
    tensors = []
    for sender_res in shards.values():
        if index < len(sender_res):
            tensors.append(sender_res[index])
    return tensors


def assert_no_lossy_float_to_int(
    src_dtype: Any, dst_dtype: Any, *, context: str
) -> None:
    """Reject lossy floating-to-integer casts consistently across assembly paths."""
    src_np = DTypeRegistry.resolve(src_dtype).numpy_dtype
    dst_np = DTypeRegistry.resolve(dst_dtype).numpy_dtype
    if np.issubdtype(src_np, np.floating) and np.issubdtype(dst_np, np.integer):
        raise ValueError(
            f"Refusing lossy float-to-int cast during {context}: "
            f"shard_dtype={src_np} -> target_dtype={dst_np}."
        )


def validate_layout_global_shape(
    producer_global_shape: tuple[int, ...] | None,
    layout_global_shape: tuple[int, ...] | None,
    *,
    context: str,
) -> tuple[int, ...] | None:
    """Reconcile producer-declared global_shape against target PhysicalLayout.global_shape."""
    if (
        producer_global_shape is not None
        and layout_global_shape is not None
        and producer_global_shape != layout_global_shape
    ):
        raise ValueError(
            f"[Fluxway Protocol Error] Conflicting global_shape between producers "
            f"{producer_global_shape} and target layout {layout_global_shape} "
            f"for {context}."
        )
    return (
        producer_global_shape
        if producer_global_shape is not None
        else layout_global_shape
    )


def collect_source_shards(
    source_spmd_id: str,
    shards_dict: dict[Any, list[Any]],
    flatten_fn: Callable[[dict[Any, list[Any]], int], list[Any]],
) -> list[Any]:
    matching_entries: list[tuple[tuple[str, int], list[Any]]] = []
    for key, rank_shards in shards_dict.items():
        shard_key = require_shard_key(key)
        if shard_key[0] == source_spmd_id:
            matching_entries.append((shard_key, rank_shards))
    matching_entries.sort(key=lambda item: item[0][1])

    collected: list[Any] = []
    if flatten_fn is flatten_shards:
        for _shard_key, rank_shards in matching_entries:
            if rank_shards:
                collected.append(rank_shards[0])
        return collected
    for shard_key, rank_shards in matching_entries:
        collected.extend(flatten_fn({shard_key: rank_shards}, 0))
    return collected


def normalize_and_cat_shards(tensor_list: list[Any], dim: int = 0) -> Any:
    backend = get_backend()
    count = len(tensor_list)
    if count == 0:
        raise ValueError("Cannot concatenate an empty shard list.")

    if count == 1:
        shard = tensor_list[0]
        if isinstance(shard, np.ndarray) and not shard.flags.writeable:
            return backend.asarray(shard, device=backend.default_device)
        return backend.as_tensor(force_writable(shard))

    prototype = None
    for tensor in tensor_list:
        if all(extent > 0 for extent in backend.shape(tensor)):
            prototype = tensor
            break

    if prototype is None:
        proto_shape = backend.shape(tensor_list[0])
        proto_dtype = backend.dtype(tensor_list[0])
        for tensor in tensor_list[1:]:
            if backend.shape(tensor) != proto_shape:
                raise ValueError(
                    "Cannot concatenate all-empty shards with different shapes."
                )
            if backend.dtype(tensor) != proto_dtype:
                raise ValueError(
                    "Cannot concatenate all-empty shards with different dtypes."
                )
        return backend.cat(tensor_list, dim=dim)

    proto_shape = backend.shape(prototype)
    proto_dtype = backend.dtype(prototype)
    needs_normalization = any(
        backend.shape(tensor) != proto_shape or backend.dtype(tensor) != proto_dtype
        for tensor in tensor_list
    )
    if not needs_normalization:
        return backend.cat(tensor_list, dim=dim)

    proto_ndims = len(proto_shape)
    normalized = []
    for tensor in tensor_list:
        t_shape = backend.shape(tensor)
        if len(t_shape) != proto_ndims:
            is_empty = bool(t_shape) and any(extent == 0 for extent in t_shape)
            if not is_empty:
                raise ValueError(
                    f"Cannot concatenate non-empty shard with mismatched ndim: "
                    f"shard_shape={t_shape}, expected ndim={proto_ndims} (proto_shape={proto_shape})."
                )
            new_shape = list(proto_shape)
            new_shape[dim] = 0
            normalized.append(
                backend.zeros(
                    tuple(new_shape),
                    dtype=proto_dtype,
                    device=backend.device_of(prototype),
                )
            )
        elif backend.dtype(tensor) != proto_dtype:
            assert_no_lossy_float_to_int(
                backend.dtype(tensor), proto_dtype, context="shard concatenation"
            )
            normalized.append(backend.cast(tensor, proto_dtype))
        else:
            normalized.append(tensor)

    return backend.cat(normalized, dim=dim)


def merge_index_descriptors(
    shard_list: list[Any],
    property: str = "origin_indices",
    *,
    require_all_if_any: bool = False,
) -> IndexDescriptor | None:
    descriptors: list[IndexDescriptor] = [
        getattr(shard, property)
        for shard in shard_list
        if getattr(shard, property) is not None
    ]
    if not descriptors:
        return None
    if len(descriptors) != len(shard_list):
        if require_all_if_any:
            raise ValueError(
                f"Partial {property} metadata cannot be merged; "
                f"got {len(descriptors)} descriptors for {len(shard_list)} shards."
            )
        return None
    return IndexDescriptor.concatenate(descriptors)


def routing_entity_count(shard: Any) -> int:
    backend = get_backend()
    if getattr(shard, "is_ragged", False):
        splits = shard.nested_splits
        if not splits:
            raise ValueError("Ragged shard is missing nested_splits.")
        return backend.shape(splits[0])[0] - 1
    values = get_shard_values(shard)
    shape = backend.shape(values)
    if not shape:
        return 1
    return shape[0]


def maybe_merge_receipts(shards: list[Any]) -> SymmetryReceipt | None:
    if not shards:
        return None
    receipts: list[SymmetryReceipt | None] = []
    for shard in shards:
        receipt = shard.receipt
        if receipt is None:
            return None
        receipts.append(receipt)
    lengths = [routing_entity_count(shard) for shard in shards]
    return SymmetryReceipt.concatenate(receipts, lengths)


def merge_nested_splits(shards: list[Any]) -> list[Any]:
    if not any(getattr(shard, "is_ragged", False) for shard in shards):
        return []
    if not all(getattr(shard, "is_ragged", False) for shard in shards):
        raise ValueError("Cannot merge mixed dense and ragged shards.")

    backend = get_backend()
    level_count = len(shards[0].nested_splits)
    if level_count == 0:
        raise ValueError("Ragged shard is missing nested_splits.")
    for shard in shards[1:]:
        if len(shard.nested_splits) != level_count:
            raise ValueError(
                "Cannot merge ragged shards with different nested level counts."
            )

    merged_splits = []
    for level in range(level_count):
        lengths = []
        for shard in shards:
            splits = shard.nested_splits[level]
            lengths.append(splits[1:] - splits[:-1])
        merged_lengths = normalize_and_cat_shards(lengths, dim=0)
        zero = backend.zeros(
            (1,),
            dtype=backend.dtype(merged_lengths),
            device=backend.device_of(merged_lengths),
        )
        merged_splits.append(
            backend.cat([zero, backend.cumsum(merged_lengths, dim=0)], dim=0)
        )
    return merged_splits


def wrap_shard_for_operator(shard: Any) -> TransportTensor:
    if isinstance(shard, TransportTensor):
        return shard
    return TransportTensor(
        get_shard_values(shard),
        nested_splits=shard.nested_splits,
        routing_indices=shard.routing_indices,
        origin_indices=shard.origin_indices,
        global_shape=shard.global_shape,
        receipt=shard.receipt,
        routing_axes=shard.routing_axes,
    )


def _format_index_summary(backend: Any, label: str, arr: Any | None) -> str:
    if arr is not None and backend.shape(arr)[0] > 0:
        arr_np = backend.to_numpy(arr)
        return (
            f"{label}_len={len(arr_np)}, "
            f"{label}_min={int(arr_np.min())}, "
            f"{label}_max={int(arr_np.max())}"
        )
    return f"{label}_len=0"


def describe_shard_flow_for_error(
    *,
    op_name: str,
    transfer_code: int,
    step: int,
    worker_rank: int,
    shards_dict: dict[Any, list[Any]],
    filtered_shards: list[Any],
    input_layout: PhysicalLayout | None,
    assemble_plan: CompiledAssemblePlan,
) -> str:
    backend = get_backend()
    logical_tuuid = assemble_plan.transfer.logical_tuuid
    source_spmd_id = assemble_plan.source_spmd_id
    source_keys = [
        key
        for key in shards_dict
        if isinstance(key, tuple) and len(key) == 2 and key[0] == source_spmd_id
    ]

    shard_lines = []
    for idx, shard in enumerate(filtered_shards[:16]):
        values = get_shard_values(shard)
        shape = backend.shape(values)
        origin_text = _format_index_summary(
            backend, "origin", shard.origin_indices_materialized
        )
        routing_text = _format_index_summary(
            backend, "routing", get_shard_routing_indices(shard)
        )
        shard_lines.append(
            f"shard[{idx}]: shape={shape}, global_shape={shard.global_shape}, "
            f"{origin_text}, {routing_text}, ragged_levels={len(shard.nested_splits)}"
        )

    shard_summary = "; ".join(shard_lines) if shard_lines else "none"
    return (
        f"op={op_name}, transfer_code={transfer_code}, "
        f"logical_tuuid={logical_tuuid}, source_spmd={source_spmd_id}, "
        f"step={step}, "
        f"consumer_rank={worker_rank}, consumer={describe_layout_for_error(input_layout)}, "
        f"mailbox_keys={list(shards_dict.keys())}, "
        f"source_mailbox_keys={source_keys}, "
        f"source_layout={describe_layout_for_error(assemble_plan.source_layout)}, "
        f"filtered_shards={len(filtered_shards)}, "
        f"filtered_detail=[{shard_summary}]"
    )


def validate_assembly_metadata(
    *,
    op_name: str,
    transfer_code: int,
    step: int,
    assemble_plan: CompiledAssemblePlan,
    shards: dict[Any, list[Any]] | None,
    arrivals: dict[Any, dict[str, Any]] | None,
    scoped_shards: list[Any] | None = None,
) -> AssemblyMetadataConsensus:
    """Single source of truth validating cross-producer global_shape consensus."""
    tensor_identity = assemble_plan.tensor_identity
    source_spmd_id = assemble_plan.source_spmd_id

    source_arrivals = assemble_plan.collect_arrivals(arrivals) if arrivals else {}
    participating_arrivals: dict[tuple[str, int], dict[str, Any]] = {}
    arrival_shapes_by_sender: dict[tuple[str, int], tuple[int, ...] | None] = {}
    completed_senders: set[tuple[str, int]] = set()
    declared_shapes: set[tuple[int, ...] | None] = set()

    for key, meta in source_arrivals.items():
        raw_tensor_kind = meta.get("tensor_kind")
        if raw_tensor_kind is None:
            raise ValueError(
                f"[Fluxway Protocol Error] Tensor arrival lacks tensor_kind "
                f"op={op_name} transfer_code={transfer_code} "
                f"{tensor_identity} step={step} sender={key}."
            )
        tensor_kind = TensorEntryKind(int(raw_tensor_kind))
        if tensor_kind is TensorEntryKind.NOT_APPLICABLE:
            raise ValueError(
                f"[Fluxway Protocol Error] Tensor transfer cannot use "
                f"NOT_APPLICABLE op={op_name} transfer_code={transfer_code} "
                f"{tensor_identity} step={step} sender={key}."
            )
        if tensor_kind is TensorEntryKind.COMPLETED_WITHOUT_TENSOR:
            completed_senders.add(key)
            continue
        participating_arrivals[key] = meta
        meta_shape = normalize_global_shape(meta.get("global_shape"))
        arrival_shapes_by_sender[key] = meta_shape
        declared_shapes.add(meta_shape)

    if shards:
        for key, rank_shards in shards.items():
            shard_key = require_shard_key(key)
            if shard_key[0] != source_spmd_id:
                continue
            if shard_key in completed_senders and rank_shards:
                raise ValueError(
                    f"[Fluxway Protocol Error] Sender {shard_key} declared "
                    f"COMPLETED_WITHOUT_TENSOR but deposited business shard(s) "
                    f"op={op_name} transfer_code={transfer_code} "
                    f"{tensor_identity} step={step}."
                )
            if scoped_shards is not None:
                continue
            for shard in rank_shards:
                if not isinstance(shard, (TransportTensor, TransportShardBase)):
                    raise TypeError("assembled shard must be a typed transport shard")
                shard_shape = normalize_global_shape(shard.global_shape)
                declared_shapes.add(shard_shape)
                if (
                    shard_key in arrival_shapes_by_sender
                    and arrival_shapes_by_sender[shard_key] != shard_shape
                ):
                    raise ValueError(
                        f"[Fluxway Protocol Error] Conflicting global_shape metadata "
                        f"between shard payload and arrival metadata for op={op_name} "
                        f"transfer_code={transfer_code} {tensor_identity} step={step} "
                        f"sender={shard_key}: shard={shard_shape} "
                        f"arrival={arrival_shapes_by_sender[shard_key]}."
                    )

    if scoped_shards is not None:
        for shard in scoped_shards:
            if not isinstance(shard, (TransportTensor, TransportShardBase)):
                raise TypeError("assembled shard must be a typed transport shard")
            declared_shapes.add(normalize_global_shape(shard.global_shape))

    if len(declared_shapes) > 1:
        raise ValueError(
            f"[Fluxway Protocol Error] Conflicting global_shape metadata for "
            f"op={op_name} transfer_code={transfer_code} "
            f"{tensor_identity} step={step}: {declared_shapes}."
        )

    consensus_shape = next(iter(declared_shapes)) if declared_shapes else None
    return AssemblyMetadataConsensus(
        global_shape=consensus_shape,
        participating_arrivals=participating_arrivals,
        source_arrivals=source_arrivals,
    )


__all__ = [
    "AssemblyMetadataConsensus",
    "TransportShardBase",
    "assert_no_lossy_float_to_int",
    "collect_source_shards",
    "continuous_index_is_strictly_increasing",
    "describe_layout_for_error",
    "describe_shard_flow_for_error",
    "extract_origin_descriptor",
    "flatten_shards",
    "get_shard_routing_indices",
    "get_shard_values",
    "is_strictly_increasing_1d",
    "maybe_merge_receipts",
    "merge_index_descriptors",
    "merge_nested_splits",
    "normalize_and_cat_shards",
    "normalize_global_shape",
    "normalize_routing_dim",
    "require_shard_key",
    "routing_entity_count",
    "slice_leading_valid",
    "unwrap_payload",
    "validate_assembly_metadata",
    "validate_layout_global_shape",
    "wrap_shard_for_operator",
]
