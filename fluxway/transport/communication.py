"""Communication layer for scatter-send and fan-out operations."""

from __future__ import annotations

import dataclasses
from contextlib import nullcontext
from functools import lru_cache
from itertools import product
from typing import Any
from collections.abc import Callable, Mapping
from types import MappingProxyType
import logging
import threading

import asyncio
import numpy as np

from fluxway.common.tensor.backend import get_backend, infer_common_device
from fluxway.common.tensor.dlpack import is_gpu_payload
from fluxway.common.coherence import CoherenceInstance
from fluxway.transport.planner import DestinationAssignment, TransportPlanner
from fluxway.common.tensor.sharding import (
    PhysicalLayout,
    RoutingAxis,
    RoutingDomain,
    ChunkPartition,
    ConstantIndices,
    CyclicPartition,
    IdentityIndices,
    IndicesSpec,
    LiteralIndices,
    RangeIndices,
    ceil_chunk_size,
    chunk_bounds,
)
from fluxway.common.tensor.transport_tensor import SymmetryReceipt, TransportTensor
from fluxway.common.tensor.jit import jit_compile
from fluxway.common.tensor.index_descriptor import (
    ContinuousIndex,
    ExplicitIndex,
    IndexDescriptor,
)
from fluxway.common.tensor.ragged import encode_ragged_level_count, ragged_level_count
from fluxway.common.tensor.components import (
    index_descriptor_length,
    index_source_to_indices_spec,
    routing_entity_count,
)
from fluxway.transport.frame import (
    COMPACT_PARAM_COUNT,
    ENTRY_AUX,
    ENTRY_EXPECTED_COUNT,
    ENTRY_PAYLOAD_BEGIN,
    ENTRY_PAYLOAD_COUNT,
    ENTRY_ROUTE_CODE,
    ENTRY_STATE_FLAGS,
    PAYLOAD_VALID_COUNT,
    UniformFanIn,
    PayloadRole,
    ReceiptTargets,
    TensorEntryKind,
    TransportFrameBuilder,
    TransportFrameHeader,
    TransportFrameTemplate,
    StaticTargets,
    dtype_code,
)
from fluxway.transport.coherence import (
    LAYOUT_FLAG_COMPACT_ORIGIN,
    LAYOUT_FLAG_NON_CANONICAL_PLACEMENT,
    LAYOUT_FLAG_ORIGIN,
    LAYOUT_FLAG_RAGGED,
    entry_tensor_kind,
    unpack_entry_state_flags,
)
from fluxway.common.coherence import CoherenceAction
from fluxway.transport.kernels import FrameTableCapacity
from fluxway.transport.routing import (
    RoutingSourceKind,
    compile_complete_shard_target,
    SelectedRoutingSource,
    TransportRoutingMode,
    receipt_destination_assignment,
    routing_extents,
    select_routing_source,
)

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True, slots=True)
class TransportDelegationDescriptor:
    transfer_code: int
    epoch: int


@dataclasses.dataclass(frozen=True, slots=True)
class TransportFrameBatch:
    context_index: int
    target_rank: int
    batch_seq: int
    frames: tuple[tuple[TransportFrameHeader, tuple[Any, ...]], ...]
    delegations: tuple[TransportDelegationDescriptor, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class TransportPayloadPlan:
    role: PayloadRole
    segment: Any
    valid_count: int


@dataclasses.dataclass(frozen=True, slots=True)
class TransportFrameEntryPlan:
    transfer_code: int
    layout_state: int
    tensor_kind: TensorEntryKind
    coherence_epoch: int
    expected_count: int
    compact_params: tuple[int, ...] | None
    global_shape: tuple[int, ...] | None
    payloads: tuple[TransportPayloadPlan, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class AggregatedTransportGroup:
    transfer_codes: tuple[int, ...]
    tensors: tuple[Any, ...]
    counts: tuple[int, ...]
    global_shapes: tuple[tuple[int, ...] | None, ...]
    layout_states: tuple[int, ...]
    compact_params: tuple[tuple[int, ...] | None, ...] | None
    tensor_kinds: tuple[int, ...]
    coherence_epochs: tuple[int, ...]
    expected_count: int

    def __post_init__(self) -> None:
        if self.expected_count <= 0:
            raise ValueError(
                f"aggregated transport expected_count must be positive, got {self.expected_count}."
            )


@dataclasses.dataclass(frozen=True, slots=True)
class TransportFrameTemplateKey:
    target_rank: int
    sender_spmd_index: int
    sender_rank: int
    sender_world_size: int
    entries: tuple[tuple[Any, ...], ...]


_MAX_TRANSPORT_FRAME_TEMPLATES = 256


class TransportFrameTemplateCache:
    """Thread-safe bounded LRU cache for compiled transport frame templates."""

    __slots__ = (
        "_lock",
        "_entries",
        "_max_entries",
        "_hits",
        "_misses",
        "_evictions",
        "_reported",
    )

    def __init__(self, max_entries: int = _MAX_TRANSPORT_FRAME_TEMPLATES) -> None:
        if max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries}.")
        self._lock = threading.Lock()
        self._entries: dict[TransportFrameTemplateKey, TransportFrameTemplate] = {}
        self._max_entries = max_entries
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._reported = (0, 0, 0)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> tuple[int, int, int]:
        """Return monotonic (hits, misses, evictions) counters."""
        with self._lock:
            return (self._hits, self._misses, self._evictions)

    def drain_stats(self) -> tuple[int, int, int]:
        with self._lock:
            previous = self._reported
            self._reported = self._hits, self._misses, self._evictions
            return (
                self._hits - previous[0],
                self._misses - previous[1],
                self._evictions - previous[2],
            )

    def get(self, key: TransportFrameTemplateKey) -> TransportFrameTemplate | None:
        with self._lock:
            template = self._entries.get(key)
            if template is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries[key] = self._entries.pop(key)
            return template

    def put(
        self,
        key: TransportFrameTemplateKey,
        template: TransportFrameTemplate,
    ) -> None:
        with self._lock:
            if key in self._entries:
                self._entries.pop(key)
            elif len(self._entries) >= self._max_entries:
                self._entries.pop(next(iter(self._entries)))
                self._evictions += 1
            self._entries[key] = template

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


def build_transport_frame_batches(
    frame_groups: list[tuple[int, tuple[int, TransportFrameHeader, tuple[Any, ...]]]],
    *,
    batch_max_frames: int,
    on_tensor_entry: Callable[[int, int, TensorEntryKind, np.ndarray], None]
    | None = None,
) -> list[TransportFrameBatch]:
    if batch_max_frames <= 0:
        raise ValueError(f"batch_max_frames must be positive, got {batch_max_frames}.")
    frames_by_target: dict[
        tuple[int, int],
        list[tuple[TransportFrameHeader, tuple[Any, ...]]],
    ] = {}
    for context_index, frame_arg in frame_groups:
        target_rank, header, payload_segments = frame_arg
        if not isinstance(header, TransportFrameHeader):
            raise TypeError(
                f"frame_arg header must be TransportFrameHeader, got {type(header).__name__}."
            )
        key = (context_index, target_rank)
        frames_by_target.setdefault(key, []).append((header, tuple(payload_segments)))

    batches: list[TransportFrameBatch] = []
    for (context_index, target_rank), frames in frames_by_target.items():
        batch_seq = 0
        for start in range(0, len(frames), batch_max_frames):
            batch_frames = tuple(frames[start : start + batch_max_frames])
            delegations: list[TransportDelegationDescriptor] = []
            seen_delegations: set[TransportDelegationDescriptor] = set()
            for header, _payload_segments in batch_frames:
                for entry in header.entry_i32:
                    flags = int(entry[ENTRY_STATE_FLAGS])
                    _, tensor_kind_code, coherence_action = unpack_entry_state_flags(
                        flags
                    )
                    kind = TensorEntryKind(tensor_kind_code)
                    if (
                        on_tensor_entry is not None
                        and kind is not TensorEntryKind.NOT_APPLICABLE
                    ):
                        on_tensor_entry(
                            int(entry[ENTRY_ROUTE_CODE]),
                            target_rank,
                            kind,
                            header.payload_i32[entry[ENTRY_PAYLOAD_BEGIN]],
                        )
                    if (
                        kind is not TensorEntryKind.TENSOR
                        or coherence_action is not CoherenceAction.READ_REQUEST
                    ):
                        continue
                    descriptor = TransportDelegationDescriptor(
                        int(entry[ENTRY_ROUTE_CODE]),
                        int(entry[ENTRY_AUX]),
                    )
                    if descriptor not in seen_delegations:
                        seen_delegations.add(descriptor)
                        delegations.append(descriptor)
            batches.append(
                TransportFrameBatch(
                    context_index=context_index,
                    target_rank=target_rank,
                    batch_seq=batch_seq,
                    frames=batch_frames,
                    delegations=tuple(delegations),
                )
            )
            batch_seq += 1
    return batches


@dataclasses.dataclass(frozen=True, slots=True)
class SourceSideView:
    """Local indices, replica ownership and static sender counts for one source."""

    per_dim_indices: tuple[tuple[int, IndicesSpec], ...]
    is_sender_active: bool
    expected_senders_per_dst: tuple[int, ...] | None
    schema_targets: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.per_dim_indices:
            raise ValueError(
                "SourceSideView.per_dim_indices must be non-empty; fully "
                "replicated targets should be filtered out before reaching L2."
            )
        seen: set[int] = set()
        for dim, spec in self.per_dim_indices:
            if not isinstance(dim, int) or dim < 0:
                raise TypeError(
                    f"per_dim_indices key must be a non-negative int dim; got {dim!r}"
                )
            if dim in seen:
                raise ValueError(f"per_dim_indices contains duplicate dim={dim}")
            seen.add(dim)
            if not isinstance(spec, IndicesSpec):
                raise TypeError(
                    f"per_dim_indices[{dim}] must be IndicesSpec; got "
                    f"{type(spec).__name__}"
                )

    @property
    def routed_dims(self) -> tuple[int, ...]:
        """Sorted tuple of routed dim indices."""
        return tuple(d for d, _ in self.per_dim_indices)

    def indices_for(self, dim: int) -> IndicesSpec:
        """Look up the LOCAL ``IndicesSpec`` for a routed dim."""
        for d, spec in self.per_dim_indices:
            if d == dim:
                return spec
        raise KeyError(f"dim {dim} is not routed in this SourceSideView")


def _replica_positions(layout: PhysicalLayout) -> tuple[int, ...]:
    return tuple(layout.mesh.axis_map[axis] for axis in layout.replica_axes or ())


def _replica_ranks(
    layout: PhysicalLayout,
    coords: tuple[int, ...] | list[int],
    positions: tuple[int, ...],
) -> list[int]:
    mesh = layout.mesh
    if not positions:
        return [mesh.get_rank(tuple(coords))]
    axes = [
        range(mesh.shape[i]) if i in positions else (value,)
        for i, value in enumerate(coords)
    ]
    return [mesh.get_rank(point) for point in product(*axes)]


def _is_owner_on_replicated_axes(
    src_spec: PhysicalLayout | None, src_local_rank: int
) -> bool:
    if src_spec is None or not src_spec.replica_axes:
        return True
    coords = src_spec.mesh.get_coordinate(src_local_rank)
    return not any(coords[pos] for pos in _replica_positions(src_spec))


def _src_local_indices_for_routed_dim(
    src_spec: PhysicalLayout | None,
    src_local_rank: int,
    dim: int,
    dst_global_dim: int,
    target: PhysicalLayout | None = None,
) -> IndicesSpec:
    """Derive the LOCAL IndicesSpec held by ``src_local_rank`` along ``dim``.

    Structural cases (no runtime data inspection):

    1. ``src_spec`` does not partition ``dim`` (src is replicated on this
       dim, or src has no spec at all): the rank holds the *full* global
       extent — ``IdentityIndices(length=dst_global_dim)``.
    2. ``src_spec`` partitions ``dim`` AND the dst chunk geometry is
       *isomorphic* (``src.shard_size(dim) == dst.shard_size(dim)``,
       i.e. the chunk boundary alignment maps each src shard to exactly
       one dst sub-rank): every local entity (row) on this rank shares
       the same dst sub-rank along ``dim``, so the per-axis routing
       decision degenerates to a constant.  We emit
       ``ConstantIndices(value=shard_rank * chunk, length=-1)`` — the
       length placeholder is finalised by ``_build_routing_domain`` to
       the primary axis length, and the planner uses an XLA broadcast
       fast path that never materialises a length-sized constant array.

    3. ``src_spec`` partitions ``dim`` with heterogeneous chunk geometry
       (``src.shard_size(dim) != dst.shard_size(dim)``): each rank owns a
       contiguous slice ``[shard_rank * chunk, (shard_rank+1) * chunk)``
       — expressed as ``RangeIndices.contiguous(...)``.  This case is
       only legal as the *primary* routed dim under current
       ``axes=(0,)`` row-binding; multi-routing-dim heterogeneous splits
       must be decomposed at the call-site (``_build_routing_domain``
       enforces zip-length consistency for non-primary axes).
    4. ``src_spec`` uses cyclic routing: each rank owns
       ``{shard_rank + k * sub_size}``, expressed as ``RangeIndices`` with
       ``stride=sub_size``.
    """
    if src_spec is None or dim not in src_spec.partitions:
        return IdentityIndices(length=dst_global_dim)

    if src_spec.is_content_addressable:
        return IdentityIndices(length=dst_global_dim)

    sub_size = src_spec.shard_size(dim)
    if sub_size <= 0:
        return IdentityIndices(length=dst_global_dim)

    shard_rank = src_spec.get_shard_rank(src_local_rank, dim)

    if isinstance(src_spec.strategy, CyclicPartition):
        if dst_global_dim <= shard_rank:
            length = 0
        else:
            length = ((dst_global_dim - 1 - shard_rank) // sub_size) + 1
        return RangeIndices.strided(
            start=shard_rank,
            length=length,
            stride=sub_size,
        )

    if not isinstance(src_spec.strategy, ChunkPartition):
        raise NotImplementedError(
            f"Static source-side index derivation for {type(src_spec.strategy).__name__} "
            "is not implemented. Supply explicit routing_indices for this tensor."
        )

    start, end = chunk_bounds(shard_rank, sub_size, dst_global_dim)
    length = end - start

    # Detect isomorphic chunk geometry so the auxiliary axis
    # collapses to a constant under zip semantics.  When ``target`` is
    # supplied and ``target.shard_size(dim) == src.shard_size(dim)`` along
    # this dim, every entity on this rank routes to the *same* dst
    # sub-rank; emit ``ConstantIndices`` with the GLOBAL chunk start as
    # the routing key (the strategy maps it to ``start // dst_chunk ==
    # shard_rank``).  ``length=-1`` defers length finalisation to
    # ``_build_routing_domain``.
    if target is not None and dim in target.partitions:
        dst_sub_size = target.shard_size(dim)
        if dst_sub_size > 0 and dst_sub_size == sub_size:
            if length == 0:
                return RangeIndices.contiguous(start=start, length=0)
            return ConstantIndices(value=start, length=-1)

    return RangeIndices.contiguous(start=start, length=length)


@dataclasses.dataclass(frozen=True, slots=True)
class _StaticCoverage:
    counts: tuple[int, ...]
    schema_targets: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self) -> None:
        if any(n <= 0 for n in self.counts):
            raise ValueError("static coverage requires a sender for every destination")


@lru_cache
def _ranks_by_shard(
    target: PhysicalLayout,
) -> Mapping[tuple[int, ...], tuple[int, ...]]:
    dims = target.partitions
    ranks: dict[tuple[int, ...], list[int]] = {}
    for rank in range(target.mesh.size):
        shard = tuple(target.get_shard_rank(rank, dim) for dim in dims)
        ranks.setdefault(shard, []).append(rank)
    return MappingProxyType({key: tuple(group) for key, group in ranks.items()})


@lru_cache
def _static_coverage(
    src_spec: PhysicalLayout,
    target: PhysicalLayout,
    extents: tuple[int, ...],
    requires_reply: bool,
) -> _StaticCoverage:
    dst_world = target.mesh.size
    counts = [0] * dst_world

    src_world = src_spec.mesh.size
    routed_dims = target.partitions
    owners = []
    idle = []
    ranks_by_shard = _ranks_by_shard(target)

    for src_rank in range(src_world):
        if not _is_owner_on_replicated_axes(src_spec, src_rank):
            continue

        owners.append(src_rank)
        per_dim_subranks: list[list[int]] = []
        for dim, global_dim in zip(routed_dims, extents, strict=True):
            per_dim_subranks.append(
                _hit_dst_subranks_for_dim(src_spec, target, src_rank, dim, global_dim)
            )
            if not per_dim_subranks[-1]:
                if requires_reply:
                    idle.append(src_rank)
                break
        else:
            for shard in product(*per_dim_subranks):
                for dst_rank in ranks_by_shard[shard]:
                    counts[dst_rank] += 1

    empty = [rank for rank, count in enumerate(counts) if not count]
    if not empty and not idle:
        return _StaticCoverage(tuple(counts))
    providers = idle or owners
    targets = empty or range(dst_world)
    schema: list[list[int]] = [[] for _ in range(src_world)]
    for i in range(max(len(empty), len(idle))):
        src = providers[i % len(providers)]
        dst = targets[i % len(targets)]
        schema[src].append(dst)
        counts[dst] += 1
    return _StaticCoverage(tuple(counts), tuple(map(tuple, schema)))


def _hit_dst_subranks_for_dim(
    src_spec: PhysicalLayout,
    target: PhysicalLayout,
    src_rank: int,
    dim: int,
    global_dim: int,
) -> list[int]:
    src_strategy = src_spec.strategy
    dst_strategy = target.strategy
    dst_sub_size = target.shard_size(dim)
    if dst_sub_size <= 0:
        raise ValueError(f"target shard size for dim={dim} must be positive.")

    if global_dim == 0:
        return []
    if dim not in src_spec.partitions:
        return [
            rank
            for rank in range(dst_sub_size)
            if dst_strategy.shard_extent(rank, dst_sub_size, global_dim)
        ]

    src_sub_size = src_spec.shard_size(dim)
    src_sub_rank = src_spec.get_shard_rank(src_rank, dim)

    if isinstance(src_strategy, ChunkPartition) and isinstance(
        dst_strategy, ChunkPartition
    ):
        src_start, src_end = chunk_bounds(src_sub_rank, src_sub_size, global_dim)
        if src_start >= src_end:
            return []
        dst_chunk = ceil_chunk_size(global_dim, dst_sub_size)
        first = src_start // dst_chunk
        last = (src_end - 1) // dst_chunk
        return list(range(max(0, first), min(dst_sub_size - 1, last) + 1))

    if isinstance(src_strategy, ChunkPartition) and isinstance(
        dst_strategy, CyclicPartition
    ):
        src_start, src_end = chunk_bounds(src_sub_rank, src_sub_size, global_dim)
        if src_start >= src_end:
            return []
        width = src_end - src_start
        if width >= dst_sub_size:
            return list(range(dst_sub_size))
        seen = [False] * dst_sub_size
        for idx in range(src_start, src_end):
            seen[idx % dst_sub_size] = True
        return [sub_rank for sub_rank, present in enumerate(seen) if present]

    if isinstance(src_strategy, CyclicPartition) and isinstance(
        dst_strategy, ChunkPartition
    ):
        hits = []
        for dst_sub_rank in range(dst_sub_size):
            dst_start, dst_end = chunk_bounds(dst_sub_rank, dst_sub_size, global_dim)
            if dst_start >= dst_end:
                continue
            first = dst_start + ((src_sub_rank - dst_start) % src_sub_size)
            if first < dst_end:
                hits.append(dst_sub_rank)
        return hits

    if isinstance(src_strategy, CyclicPartition) and isinstance(
        dst_strategy, CyclicPartition
    ):
        return sorted(
            src_strategy.peer_ranks(
                src_sub_rank, src_sub_size, dst_sub_size, global_dim
            )
        )

    raise NotImplementedError(
        f"Static expected sender count is not implemented for "
        f"{type(src_strategy).__name__} -> {type(dst_strategy).__name__}."
    )


def derive_src_side_view(
    src_spec: PhysicalLayout | None,
    src_local_rank: int,
    target: PhysicalLayout,
    dst_global_shape: tuple[int | None, ...],
    *,
    requires_reply: bool = False,
) -> SourceSideView:
    """Resolve the source geometry for the routed target dimensions."""
    if target is None or not target.partitions:
        raise ValueError(
            "derive_src_side_view: target must be a routed PhysicalLayout "
            "(target.partitions must be non-empty); fully replicated dst "
            "should not reach the planner."
        )
    routed_dims = target.partitions
    extents = routing_extents(target, dst_global_shape)
    per_dim: list[tuple[int, IndicesSpec]] = []
    for dim, global_dim in zip(routed_dims, extents, strict=True):
        per_dim.append(
            (
                dim,
                _src_local_indices_for_routed_dim(
                    src_spec, src_local_rank, dim, global_dim, target=target
                ),
            )
        )
    coverage = None
    if (
        src_spec is not None
        and not src_spec.is_content_addressable
        and not target.is_content_addressable
    ):
        coverage = _static_coverage(src_spec, target, extents, requires_reply)
    return SourceSideView(
        per_dim_indices=tuple(per_dim),
        is_sender_active=_is_owner_on_replicated_axes(src_spec, src_local_rank),
        expected_senders_per_dst=coverage.counts if coverage else None,
        schema_targets=coverage.schema_targets[src_local_rank]
        if coverage and coverage.schema_targets
        else (),
    )


def _has_device_data(tensor: TransportTensor) -> bool:
    if is_gpu_payload(tensor.flat_values) or any(
        map(is_gpu_payload, tensor.nested_splits)
    ):
        return True
    for desc in (tensor.origin_indices, tensor.routing_indices):
        if isinstance(desc, ExplicitIndex) and is_gpu_payload(desc.indices):
            return True
    return tensor.receipt is not None and is_gpu_payload(
        tensor.receipt.sender_rank_tags
    )


class BaseDataDistributor:
    """Base class for data distribution using TransportPlanner.

    Provides core logic for planning and sharding tensors across a distributed
    mesh network, handling both dense and ragged tensor layouts.
    """

    @staticmethod
    def _format_transfer_codes(transfer_codes, transfer_code_to_name):
        def _format(transfer_code):
            if transfer_code_to_name and transfer_code in transfer_code_to_name:
                return f"{transfer_code} ({transfer_code_to_name[transfer_code]})"
            return str(transfer_code)

        if isinstance(transfer_codes, list | tuple):
            return "[" + ", ".join(_format(code) for code in transfer_codes) + "]"
        return _format(transfer_codes)

    def __init__(self, local_rank: int, *, preserve_host_payloads: bool = False):
        self.local_rank = local_rank
        self._preserve_host_payloads = preserve_host_payloads
        from collections import defaultdict

        # Internal aggregation retains plan-local ABI metadata per target.
        # {target_rank: [AggregatedTransportGroup]}
        self._dest_agg: dict[int, list[AggregatedTransportGroup]] = defaultdict(list)
        self._meta_sort_indices = None
        self._current_src_view: SourceSideView | None = None
        self._current_plan_manifest: (
            StaticTargets | UniformFanIn | ReceiptTargets | None
        ) = None

    @property
    def last_src_view(self) -> SourceSideView | None:
        """Return the SourceSideView of the most recent ``plan_and_shard`` call.

        ``None`` until the first plan has been built. After ``distribute``
        clears internal state the view is retained until the next plan
        overwrites it.
        """
        return self._current_src_view

    def expected_n_for_dst(self, dst_rank: int) -> int:
        if self._current_plan_manifest is not None:
            return self._current_plan_manifest.expected_count_for(dst_rank)
        entries = self._dest_agg.get(dst_rank)
        if not entries:
            raise ValueError(f"no transfer planned for target rank {dst_rank}")
        expected = entries[0].expected_count
        if any(entry.expected_count != expected for entry in entries):
            raise ValueError(f"ambiguous transfer counts for target rank {dst_rank}")
        return expected

    def plan_routing_miss(
        self,
        *,
        target_rank: int,
        expected_count: int,
        transfer_code: int,
        payload: Any,
        coherence_instance: CoherenceInstance,
    ) -> None:
        self._plan_absent_tensor_entry(
            target_rank=target_rank,
            expected_count=expected_count,
            transfer_code=transfer_code,
            payload=payload,
            coherence_instance=coherence_instance,
            tensor_kind=TensorEntryKind.ROUTING_MISS,
        )

    def plan_completed_without_tensor(
        self,
        *,
        target_rank: int,
        expected_count: int,
        transfer_code: int,
        payload: Any,
        coherence_instance: CoherenceInstance,
    ) -> None:
        self._plan_absent_tensor_entry(
            target_rank=target_rank,
            expected_count=expected_count,
            transfer_code=transfer_code,
            payload=payload,
            coherence_instance=coherence_instance,
            tensor_kind=TensorEntryKind.COMPLETED_WITHOUT_TENSOR,
        )

    def _plan_absent_tensor_entry(
        self,
        *,
        target_rank: int,
        expected_count: int,
        transfer_code: int,
        payload: Any,
        coherence_instance: CoherenceInstance,
        tensor_kind: TensorEntryKind,
    ) -> None:
        if tensor_kind not in (
            TensorEntryKind.ROUTING_MISS,
            TensorEntryKind.COMPLETED_WITHOUT_TENSOR,
        ):
            raise ValueError(
                "Absent tensor entries require ROUTING_MISS or "
                "COMPLETED_WITHOUT_TENSOR, "
                f"got {tensor_kind!r}."
            )
        if target_rank < 0:
            raise ValueError(f"target_rank must be non-negative, got {target_rank}.")
        if expected_count <= 0:
            raise ValueError(f"expected_count must be positive, got {expected_count}.")
        if not isinstance(coherence_instance, CoherenceInstance):
            raise TypeError(
                "coherence_instance must be CoherenceInstance, "
                f"got {type(coherence_instance).__name__}."
            )
        self._current_plan_manifest = None
        self._dest_agg[target_rank].append(
            AggregatedTransportGroup(
                transfer_codes=(transfer_code,),
                tensors=(payload,),
                counts=(0,),
                global_shapes=(None,),
                layout_states=(0,),
                compact_params=None,
                tensor_kinds=(int(tensor_kind),),
                coherence_epochs=(coherence_instance.epoch,),
                expected_count=expected_count,
            )
        )

    def _plan_single_tensor_group(
        self,
        tensors_to_pack: list[TransportTensor],
        source: PhysicalLayout | None,
        target: PhysicalLayout | None,
        *,
        routing_source: SelectedRoutingSource,
        capacity: int | list[int] | None = None,
        transfer_codes: int | list[int] | None = None,
        transfer_code_to_name: dict[int, str] | None = None,
        direct_targets: tuple[int, ...] | None = None,
        receipt_targets: ReceiptTargets | None = None,
        requires_reply: bool = False,
    ):
        """Generates plans and padded sequences for a single distribution group.

        A group is defined as one or more tensors that SHARE the same routing indices
        (e.g. follow-sharding or explicitly aligned tensors).
        """
        if transfer_codes is None:
            raise ValueError(
                "[Fluxway Distributor Error] transfer_codes is required for "
                "TransportFrame planning."
            )
        if not isinstance(routing_source, SelectedRoutingSource):
            raise TypeError("routing_source must be a SelectedRoutingSource.")
        if source is not None and source.is_referential:
            raise ValueError(
                "Transport source must use compiled non-referential geometry."
            )
        if target is not None and target.is_referential:
            raise ValueError(
                "Transport target must use compiled non-referential geometry."
            )

        if not tensors_to_pack:
            raise ValueError("Transport planning requires at least one tensor.")
        if target is None:
            raise ValueError("Transport planning requires a target PhysicalLayout.")
        coherence_epochs_list = []
        for tt_idx, tt in enumerate(tensors_to_pack):
            instances = tt._coherence_instances
            if not instances:
                raise ValueError(
                    "[Fluxway Distributor Error] each TransportTensor must carry "
                    "at least one canonical coherence instance before frame planning: "
                    f"transfer_codes={self._format_transfer_codes(transfer_codes, transfer_code_to_name)} "
                    f"tt_idx={tt_idx} instances={instances!r}."
                )
            epochs = {instance.epoch for instance in instances}
            if len(epochs) != 1:
                raise ValueError(
                    "[Fluxway Distributor Error] one TransportTensor cannot carry "
                    "coherence instances from multiple epochs: "
                    f"transfer_codes={self._format_transfer_codes(transfer_codes, transfer_code_to_name)} "
                    f"tt_idx={tt_idx} instances={instances!r}."
                )
            coherence_epochs_list.append(next(iter(epochs)))

        primary = tensors_to_pack[0]
        local_shape = primary.logical_shape
        dst_shape = (
            primary.global_shape if primary.global_shape is not None else local_shape
        )
        backend = get_backend()
        actual_req = primary.routing_entity_count
        if routing_source.entity_count != actual_req:
            raise ValueError(
                "Selected routing source entity count does not match the primary "
                f"tensor: routing_source={routing_source.entity_count} "
                f"tensor={actual_req}."
            )
        uses_receipt_routing = routing_source.kind is RoutingSourceKind.RECEIPT
        if receipt_targets is not None and (
            not uses_receipt_routing or direct_targets is not None
        ):
            raise ValueError("receipt targets require receipt routing")
        receipt: SymmetryReceipt | None = None
        if uses_receipt_routing:
            receipt = routing_source.value
            if not isinstance(receipt, SymmetryReceipt):
                raise TypeError(
                    "Receipt routing requires a SymmetryReceipt routing source."
                )
            if receipt.world_size != target.mesh.size:
                raise ValueError(
                    "Receipt rank domain does not match the target mesh: "
                    f"receipt={receipt.world_size} target={target.mesh.size}."
                )
            receipt.validate_entity_count(actual_req)
            if (
                actual_req == 0
                and receipt_targets is not None
                and not receipt_targets.counts
            ):
                self._current_plan_manifest = receipt_targets
                return

        direct_views = self._preserve_host_payloads and direct_targets is not None
        payloads = []
        payload_routing_axes: list[tuple[int, ...]] = []
        has_meta_tensor_state_list = []
        nested_length_list: list[tuple | None] = []
        compact_desc_info: list[IndexDescriptor | None] = []

        for tt_idx, tt in enumerate(tensors_to_pack):
            tensor_entity_count = tt.routing_entity_count
            if tensor_entity_count != actual_req:
                raise ValueError(
                    "Tensors in one routing batch must have the same entity count: "
                    f"primary={actual_req} tensor[{tt_idx}]={tensor_entity_count}."
                )
            payloads.append(
                tt.flat_values
                if direct_views
                else backend.as_tensor(
                    tt.flat_values, device=backend.staging_device(tt.flat_values)
                )
            )
            payload_routing_axes.append(tt.routing_axes)
            meta_tensor_state = 0
            if routing_source.kind is not RoutingSourceKind.SOURCE_LAYOUT:
                meta_tensor_state |= LAYOUT_FLAG_NON_CANONICAL_PLACEMENT
            elif (
                source is not None
                and target is not None
                and source.spec.is_static
                and target.spec.is_static
                and isinstance(source.spec.strategy, ChunkPartition)
                and set(source.partitions.keys()) == {0}
                and source.replica_size == 1
                and tt.global_shape is not None
                and len(tt.global_shape) > 0
                and type(tt.global_shape[0]) is int
                and actual_req
                != source.shard_extent(self.local_rank, 0, data_shape=tt.global_shape)
            ):
                meta_tensor_state |= LAYOUT_FLAG_NON_CANONICAL_PLACEMENT

            if tt.is_ragged:
                meta_tensor_state |= LAYOUT_FLAG_RAGGED
                meta_tensor_state = encode_ragged_level_count(
                    meta_tensor_state, len(tt.nested_splits)
                )
                level_lengths = []
                for splits in tt.nested_splits:
                    adopted_splits = (
                        splits
                        if direct_views
                        else backend.as_tensor(
                            splits, device=backend.staging_device(splits)
                        )
                    )
                    level_lengths.append(adopted_splits[1:] - adopted_splits[:-1])
                nested_length_list.append(tuple(level_lengths))
            else:
                nested_length_list.append(None)

            if tt.origin_indices is not None:
                is_order_preserving_route = direct_targets is not None or (
                    not uses_receipt_routing
                    and routing_source.kind
                    in (
                        RoutingSourceKind.SOURCE_LAYOUT,
                        RoutingSourceKind.ORIGIN_INDICES,
                    )
                    and target is not None
                    and target.spec.is_static
                    and isinstance(target.spec.strategy, ChunkPartition)
                    and (
                        not isinstance(tt.origin_indices, ContinuousIndex)
                        or tt.origin_indices.step >= 0
                    )
                )
                preserve_compact_origin = (
                    isinstance(tt.origin_indices, ContinuousIndex)
                    and is_order_preserving_route
                )
                if preserve_compact_origin:
                    meta_tensor_state |= LAYOUT_FLAG_COMPACT_ORIGIN
                    compact_desc_info.append(tt.origin_indices)
                else:
                    meta_tensor_state |= LAYOUT_FLAG_ORIGIN
                    routing_len = routing_entity_count(tt.payload, tt.layout, backend)
                    idx_len = index_descriptor_length(tt.origin_indices, backend)
                    if idx_len is not None and idx_len != routing_len:
                        raise RuntimeError(
                            "[Fluxway TransportTensor Error] origin_indices "
                            "length mismatch for transfer code(s)="
                            f"{self._format_transfer_codes(transfer_codes, transfer_code_to_name)} "
                            f"(tt_idx={tt_idx}): "
                            f"flat_values.shape={tuple(getattr(tt.flat_values, 'shape', ()))}, "
                            f"nested_levels={len(tt.nested_splits)}, "
                            f"routing_axes={tt.routing_axes}, "
                            f"routing_entity_count={routing_len}, "
                            f"origin_indices type={type(tt.origin_indices).__name__}, "
                            f"origin_indices length={idx_len}. "
                            "For ragged tensors origin_indices describe outer routing "
                            "entities, not flat occurrences."
                        )
                    idx = tt.origin_indices.materialize()
                    payloads.append(
                        idx
                        if direct_views
                        else backend.asarray(
                            idx, copy=False, device=backend.staging_device(idx)
                        )
                    )
                    payload_routing_axes.append((0,))
                    nested_length_list.append(None)
                    compact_desc_info.append(None)
            else:
                compact_desc_info.append(None)

            has_meta_tensor_state_list.append(meta_tensor_state)

        source_layout = routing_source.kind is RoutingSourceKind.SOURCE_LAYOUT
        global_shapes_list = [tt.global_shape for tt in tensors_to_pack]
        empty_shard = (
            actual_req == 0
            and source_layout
            and source is not None
            and source.is_static
            and target.is_static
        )
        if (
            source_layout
            and source is not None
            and source.partitions
            and source.mesh.size > 1
            and (direct_targets is None or empty_shard)
            and primary.shape != ()
            and primary.global_shape is None
            and not source.is_content_addressable
            and not target.is_content_addressable
        ):
            raise ValueError(
                "[Distributor] Static-to-Static routing requires a valid 'global_shape' "
                "to determine shard boundaries for transfer code(s) "
                f"{self._format_transfer_codes(transfer_codes, transfer_code_to_name)}."
            )

        if empty_shard and source is not None and primary.global_shape is not None:
            if source.shard_extent(
                self.local_rank, source.primary_routing_dim, primary.global_shape
            ):
                raise ValueError(
                    f"[Fluxway Static Sharding Error] unexpected empty source shard "
                    f"on rank {self.local_rank} for global_shape={dst_shape}"
                )

        def schema_shapes():
            if source is None or (source.partitions and source.mesh.size > 1):
                return global_shapes_list
            return [
                tt.shape
                if tt.global_shape is None and not tt.is_ragged
                else tt.global_shape
                for tt in tensors_to_pack
            ]

        def direct_group(
            targets: tuple[int, ...] | range, coverage: StaticTargets | None = None
        ):
            self._current_plan_manifest = coverage or UniformFanIn(1, target.mesh.size)
            kind = (
                TensorEntryKind.ROUTING_MISS if empty_shard else TensorEntryKind.TENSOR
            )
            values, counts, params = _static_identity_payload_group(
                payloads=payloads,
                nested_length_list=nested_length_list,
                has_meta_tensor_state_list=has_meta_tensor_state_list,
                compact_desc_info=compact_desc_info,
            )
            return (
                targets,
                values,
                counts,
                None,
                schema_shapes() if empty_shard else global_shapes_list,
                has_meta_tensor_state_list,
                params,
                [int(kind)] * len(tensors_to_pack),
                coherence_epochs_list,
            )

        if direct_targets is not None:
            if len(set(direct_targets)) != len(direct_targets) or any(
                type(rank) is not int or not 0 <= rank < target.mesh.size
                for rank in direct_targets
            ):
                raise ValueError("direct destination ranks are invalid")
            yield direct_group(direct_targets)
            return

        if source is None:
            raise ValueError(
                "Transport manifest requires a source PhysicalLayout to determine "
                "the sender rank domain."
            )

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[Distributor] Planning: src_mesh=%s dst_mesh=%s "
                "local_rank=%s src_index_source=%s",
                source.mesh.size,
                target.mesh.size,
                self.local_rank,
                routing_source.kind.value,
            )

        replicated = source_layout and not source.partitions and not target.partitions
        if not uses_receipt_routing and (primary.shape == () or replicated):
            targets = source.replica_targets(self.local_rank, target.mesh.size)
            if targets:
                yield direct_group(targets)
            return

        if source_layout:
            identity = compile_complete_shard_target(source, target, self.local_rank)
            if identity is not None:
                yield direct_group((identity,))
                return

        src_view: SourceSideView | None = None
        if not uses_receipt_routing:
            src_view = derive_src_side_view(
                src_spec=source,
                src_local_rank=self.local_rank,
                target=target,
                dst_global_shape=dst_shape,
                requires_reply=requires_reply,
            )
            self._current_src_view = src_view
            if empty_shard and src_view.expected_senders_per_dst is not None:
                coverage = StaticTargets(
                    src_view.expected_senders_per_dst, src_view.schema_targets
                )
                self._current_plan_manifest = coverage
                if coverage.destinations:
                    yield direct_group(coverage.destinations, coverage)
                return

        # Set capacity bucket. Bucketing is *only* needed when the active
        # backend requires static shapes (jax.jit / torch.compile). Pure
        # eager paths (HybridBackend default, TorchBackend eager) retention
        # capacity == actual_req so all padding branches below are no-ops.
        bk_static = backend.requires_static_shapes()
        if isinstance(capacity, list | tuple):
            selected_capacity = None
            for cap in capacity:
                if cap >= actual_req and (
                    selected_capacity is None or cap < selected_capacity
                ):
                    selected_capacity = cap
            if selected_capacity is None:
                selected_capacity = actual_req
            capacity = selected_capacity
        elif capacity is None:
            if bk_static:
                capacity = None if actual_req is None else _bucket_capacity(actual_req)
            else:
                capacity = actual_req

        # Pad payloads and lengths to capacity bucket shape to avoid JAX JIT recompilation
        # (only when the active backend requires static shapes; for pure
        # eager backends the capacity equals actual_req and all branches
        # below are no-ops).
        padded_payloads = []
        padded_nested_length_list: list[tuple[Any, ...] | None] = []
        if capacity is None:
            raise RuntimeError("capacity must be resolved to an int before packing.")
        static_shapes = [capacity]

        for p, p_len in zip(payloads, nested_length_list, strict=True):
            if p_len is not None:
                # Ragged payload
                padded_levels = []
                for level, lengths in enumerate(p_len):
                    if (
                        bk_static
                        and actual_req is not None
                        and capacity != actual_req
                        and level == 0
                    ):
                        pad_len_size = capacity - actual_req
                    else:
                        pad_len_size = 0
                    padded_levels.append(
                        _pad_leading_zeros(backend, lengths, pad_len_size)
                    )
                padded_nested_length_list.append(tuple(padded_levels))

                flat_req = p.shape[0]
                flat_capacity = (
                    _bucket_capacity(flat_req)
                    if bk_static and capacity != actual_req
                    else flat_req
                )
                static_shapes.append(flat_capacity)
                padded_payloads.append(
                    _pad_leading_zeros(backend, p, flat_capacity - flat_req)
                )
            else:
                # Dense payload
                padded_nested_length_list.append(None)

                payload_req = backend.shape(p)[0]
                payload_capacity = (
                    _bucket_capacity(payload_req)
                    if bk_static and capacity != actual_req
                    else payload_req
                )
                static_shapes.append(payload_capacity)
                padded_payloads.append(
                    _pad_leading_zeros(backend, p, payload_capacity - payload_req)
                )

        # NOTE: ``capacity`` is a per-rank *padding bucket* applied to in-flight
        # tensors so XLA can trace stable shapes; it is intentionally decoupled
        # from the routing domain (which drives the routing math).  Do *not*
        # derive a ``global_capacity = capacity * mesh_size`` here -- such an
        # inference is wrong whenever per-rank shard sizes are non-uniform
        # (e.g. a sender that holds 4 items in a 12/4 ChunkPartition) and would
        # corrupt the routing dim_size on the planner side.

        payloads_tuple = tuple(padded_payloads)
        payload_routing_axes_tuple = tuple(payload_routing_axes)
        static_shapes_tuple = tuple(static_shapes)
        invalid_destination_count = None
        if uses_receipt_routing:
            if receipt is None:
                raise RuntimeError("Receipt routing lost its validated receipt.")
            assignment = receipt_destination_assignment(
                receipt,
                entity_count=actual_req,
                capacity=capacity,
            )
            (
                flat_buffers_lists,
                counts_per_payload,
                offsets_per_payload,
                send_counts,
                send_offsets,
                target_devices,
                replication_factor,
                sort_indices,
                invalid_destination_count,
            ) = _destination_assignment_and_pack(
                payloads_tuple,
                tuple(padded_nested_length_list),
                assignment,
                payload_routing_axes_tuple,
                static_shapes_tuple,
            )
        else:
            if src_view is None:
                raise RuntimeError("Algebraic routing requires a source-side view.")
            domain = _build_routing_domain(
                target=target,
                src_view=src_view,
                primary_local_shape=local_shape,
                primary_indices=routing_source.value,
                bk_static=bk_static,
                capacity=capacity,
                actual_req=actual_req,
                dst_global_shape=dst_shape,
            )

            def _split_axis(ax: RoutingAxis) -> tuple[RoutingAxis, Any]:
                spec = ax.indices
                if isinstance(spec, LiteralIndices):
                    static_spec = dataclasses.replace(spec, values=None)
                    return dataclasses.replace(ax, indices=static_spec), spec.values
                return ax, None

            split_pairs = [_split_axis(ax) for ax in domain.axes]
            domain_static = dataclasses.replace(
                domain,
                axes=tuple(p[0] for p in split_pairs),
            )
            indices_dyn = tuple(p[1] for p in split_pairs)
            (
                flat_buffers_lists,
                counts_per_payload,
                offsets_per_payload,
                send_counts,
                send_offsets,
                target_devices,
                replication_factor,
                sort_indices,
                invalid_destination_count,
            ) = _jit_plan_and_pack(
                payloads_tuple,
                tuple(padded_nested_length_list),
                self.local_rank,
                domain_static,
                indices_dyn,
                payload_routing_axes_tuple,
                static_shapes_tuple,
            )

        if invalid_destination_count is not None:
            invalid_count = int(backend.to_numpy(invalid_destination_count))
            if invalid_count:
                if uses_receipt_routing:
                    raise ValueError(
                        "Destination assignment contains invalid rank entries: "
                        f"count={invalid_count} target_rank_count={target.mesh.size}."
                    )
                raise ValueError(
                    "[Fluxway Coordinate Error] Routing coordinates out of global "
                    f"bounds for transfer code(s) "
                    f"{self._format_transfer_codes(transfer_codes, transfer_code_to_name)}: "
                    f"invalid_count={invalid_count}, dst_global_shape={dst_shape}, "
                    f"routing_source={routing_source.kind.value}."
                )

        if (
            sort_indices is not None
            and capacity is not None
            and actual_req is not None
            and capacity > actual_req
        ):
            # Static-shape path only: trim sentinel rows that were padded into
            # the routing domain. Eager path has capacity == actual_req so
            # this branch is skipped.
            mask = sort_indices < actual_req
            sort_indices = sort_indices[mask]

        # Materialise per-device send counts/offsets on the host once.  Dense
        # payloads share `send_counts` / `send_offsets` by identity, so avoid
        # redundant GPU->CPU syncs and compute offsets on host from counts.
        counts_host = backend.to_numpy(send_counts).flatten()
        offsets_host = np.zeros_like(counts_host)
        if counts_host.size > 1:
            np.cumsum(counts_host[:-1], out=offsets_host[1:])
        counts_per_payload_host = [
            counts_host if c is send_counts else backend.to_numpy(c).flatten()
            for c in counts_per_payload
        ]
        offsets_per_payload_host: list[np.ndarray[Any, Any]] = []
        for c_host, o in zip(counts_per_payload_host, offsets_per_payload, strict=True):
            if o is send_offsets:
                offsets_per_payload_host.append(offsets_host)
            else:
                off = np.zeros_like(c_host)
                if c_host.size > 1:
                    np.cumsum(c_host[:-1], out=off[1:])
                offsets_per_payload_host.append(off)

        def _get_slice_compact_desc_params(device_id):
            slice_compact_desc_params: list[list[int] | None] = []
            for meta_tensor_state, desc_obj in zip(
                has_meta_tensor_state_list,
                compact_desc_info,
                strict=True,
            ):
                if meta_tensor_state & LAYOUT_FLAG_COMPACT_ORIGIN:
                    offset = int(offsets_host[device_id])
                    count = int(counts_host[device_id])
                    if not isinstance(desc_obj, ContinuousIndex):
                        raise TypeError(
                            "Compact origin slice requires ContinuousIndex, "
                            f"got {type(desc_obj).__name__}."
                        )
                    slice_compact_desc_params.append(
                        desc_obj.slice(offset, offset + count).to_compact_params()
                    )
                else:
                    slice_compact_desc_params.append(None)
            return slice_compact_desc_params

        def _get_flat_payloads_for_rank(device_id):
            """Slice this device's segment out of each O(N) flat buffer.

            flat_buffers_lists holds globally-reordered 1-D arrays.  Each device's
            data occupies a contiguous window [offset, offset+count), so a single
            backend.get_contiguous_view call extracts the view.

            On backends with DMA support (NCCL/UCX), the returned view exposes
            __cuda_array_interface__ without any data copy; on Ray the default
            implementation falls back to a plain Python slice.
            """
            p_flat = []
            c_flat = []
            p_idx = 0
            c_idx = 0
            for meta_state in has_meta_tensor_state_list:
                p_data, p_len = flat_buffers_lists[p_idx]
                offset = int(offsets_per_payload_host[c_idx][device_id])
                count = int(counts_per_payload_host[c_idx][device_id])
                p_flat.append(backend.get_contiguous_view(p_data, offset, count))
                c_flat.append(count)

                for level_lengths in p_len or ():
                    len_offset = int(offsets_per_payload_host[c_idx + 1][device_id])
                    count_len = int(counts_per_payload_host[c_idx + 1][device_id])
                    p_flat.append(
                        backend.get_contiguous_view(
                            level_lengths, len_offset, count_len
                        )
                    )
                    c_flat.append(count_len)
                    c_idx += 1

                p_idx += 1
                c_idx += 1

                if meta_state & LAYOUT_FLAG_ORIGIN:  # materialized origin indices
                    p_data, _ = flat_buffers_lists[p_idx]
                    offset = int(offsets_per_payload_host[c_idx][device_id])
                    count = int(counts_per_payload_host[c_idx][device_id])
                    p_flat.append(backend.get_contiguous_view(p_data, offset, count))
                    c_flat.append(count)
                    p_idx += 1
                    c_idx += 1
            return p_flat, c_flat

        empty_flat_payloads_cache = None

        def _get_empty_flat_payloads():
            nonlocal empty_flat_payloads_cache
            if empty_flat_payloads_cache is not None:
                return empty_flat_payloads_cache
            p_flat = []
            p_idx = 0
            for meta_state in has_meta_tensor_state_list:
                p_data, p_len = flat_buffers_lists[p_idx]
                p_flat.append(backend.get_contiguous_view(p_data, 0, 0))
                for level_lengths in p_len or ():
                    p_flat.append(backend.get_contiguous_view(level_lengths, 0, 0))
                p_idx += 1
                if meta_state & LAYOUT_FLAG_ORIGIN:
                    p_data, _ = flat_buffers_lists[p_idx]
                    p_flat.append(backend.get_contiguous_view(p_data, 0, 0))
                    p_idx += 1
            empty_flat_payloads_cache = (p_flat, [0] * len(p_flat))
            return empty_flat_payloads_cache

        is_replicated = replication_factor > 1

        miss_shapes = global_shapes_list
        if receipt_targets is not None:
            receipt_targets.validate_counts(counts_host)
            manifest = receipt_targets
        elif (
            source_layout
            and src_view is not None
            and src_view.expected_senders_per_dst is not None
        ):
            if src_view.schema_targets:
                miss_shapes = schema_shapes()
            manifest = StaticTargets(
                src_view.expected_senders_per_dst,
                tuple(counts_host.nonzero()[0].tolist()) + src_view.schema_targets
                if src_view.is_sender_active
                else (),
            )
        else:
            manifest = UniformFanIn(source.mesh.size, len(counts_host))
        self._current_plan_manifest = manifest

        replica_positions = _replica_positions(target) if is_replicated else ()
        for device_id in manifest.destinations:
            if is_replicated and (
                counts_host[device_id] or not isinstance(manifest, StaticTargets)
            ):
                coord = target.mesh.get_coordinate(device_id)
                if any(coord[pos] != 0 for pos in replica_positions):
                    continue
                targets = _replica_ranks(target, coord, replica_positions)
            else:
                targets = [device_id]

            if counts_host[device_id]:
                p_flat, c_flat = _get_flat_payloads_for_rank(device_id)
                kind = TensorEntryKind.TENSOR
            else:
                p_flat, c_flat = _get_empty_flat_payloads()
                kind = TensorEntryKind.ROUTING_MISS
            yield (
                targets,
                p_flat,
                c_flat,
                None if is_replicated else sort_indices,
                global_shapes_list if kind is TensorEntryKind.TENSOR else miss_shapes,
                has_meta_tensor_state_list,
                _get_slice_compact_desc_params(device_id),
                [int(kind)] * len(has_meta_tensor_state_list),
                coherence_epochs_list,
            )

    def plan_and_shard(
        self,
        local_data: TransportTensor | list[TransportTensor],
        source: PhysicalLayout | None = None,
        target: PhysicalLayout | None = None,
        *,
        routing_source: SelectedRoutingSource,
        capacity: int | list[int] | None = None,
        transfer_codes: int | list[int] | None = None,
        transfer_code_to_name: dict[int, str] | None = None,
        direct_targets: tuple[int, ...] | None = None,
        receipt_targets: ReceiptTargets | None = None,
        requires_reply: bool = False,
    ) -> None:
        """Computes sharding plan and buffers data for all destinations."""
        if transfer_codes is None:
            raise ValueError(
                "[Fluxway Distributor Error] transfer_codes is required for "
                "TransportFrame planning."
            )

        self._meta_sort_indices = None
        self._current_src_view = None
        self._current_plan_manifest = None

        backend = get_backend()
        tensors_to_pack = (
            [local_data] if isinstance(local_data, TransportTensor) else local_data
        )
        if (
            self._preserve_host_payloads
            and backend.default_device != "cpu"
            and direct_targets is None
            and not any(map(_has_device_data, tensors_to_pack))
        ):
            scope = backend.host_scope()
        else:
            scope = nullcontext()
        with scope:
            for (
                targets,
                tensors,
                counts,
                sort_idx,
                global_shapes_list,
                has_meta_tensor_state_list,
                slice_compact_desc_params,
                tensor_kind_list,
                coherence_epochs_list,
            ) in self._plan_single_tensor_group(
                tensors_to_pack,
                source,
                target,
                routing_source=routing_source,
                capacity=capacity,
                transfer_codes=transfer_codes,
                transfer_code_to_name=transfer_code_to_name,
                direct_targets=direct_targets,
                receipt_targets=receipt_targets,
                requires_reply=requires_reply,
            ):
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "[Distributor Plan] [Rank %s] targets=%s tensors=%s counts=%s "
                        "sort_idx=%s global_shapes_list=%s "
                        "has_meta_tensor_state_list=%s slice_compact_desc_params=%s "
                        "tensor_kind_list=%s coherence_epochs_list=%s",
                        self.local_rank,
                        targets,
                        tensors,
                        counts,
                        sort_idx,
                        global_shapes_list,
                        has_meta_tensor_state_list,
                        slice_compact_desc_params,
                        tensor_kind_list,
                        coherence_epochs_list,
                    )
                if self._meta_sort_indices is None:
                    self._meta_sort_indices = sort_idx
                for target_id in targets:
                    manifest = self._current_plan_manifest
                    if manifest is None:
                        raise RuntimeError(
                            "transport aggregation requires a plan manifest before staging frames."
                        )
                    self._dest_agg[target_id].append(
                        AggregatedTransportGroup(
                            transfer_codes=(
                                tuple(transfer_codes)
                                if isinstance(transfer_codes, list | tuple)
                                else (transfer_codes,)
                            ),
                            tensors=tuple(tensors),
                            counts=tuple(counts),
                            global_shapes=tuple(global_shapes_list),
                            layout_states=tuple(has_meta_tensor_state_list),
                            compact_params=(
                                None
                                if slice_compact_desc_params is None
                                else tuple(
                                    None if compact is None else tuple(compact)
                                    for compact in slice_compact_desc_params
                                )
                            ),
                            tensor_kinds=tuple(tensor_kind_list),
                            coherence_epochs=tuple(coherence_epochs_list),
                            expected_count=manifest.expected_count_for(target_id),
                        )
                    )


class AsyncDataDistributor(BaseDataDistributor):
    """Frame-only asynchronous data distributor."""

    def build_transport_frame_args(
        self,
        *,
        step: int,
        sender_spmd_index: int,
        sender_world_size: int,
        sender_rank: int,
        template_cache: TransportFrameTemplateCache | None = None,
    ) -> list[tuple[int, TransportFrameHeader, tuple[Any, ...]]]:
        frame_args = []
        for target_id, groups in self._dest_agg.items():
            frame = self._build_transport_frame_for_target(
                target_id=target_id,
                groups=groups,
                step=step,
                sender_spmd_index=sender_spmd_index,
                sender_rank=sender_rank,
                sender_world_size=sender_world_size,
                template_cache=template_cache,
            )
            if logger.isEnabledFor(logging.DEBUG):
                entry_summary = []
                for entry in frame.entry_i32:
                    payload_begin = int(entry[ENTRY_PAYLOAD_BEGIN])
                    payload_count = int(entry[ENTRY_PAYLOAD_COUNT])
                    valid_count = 0
                    if payload_count > 0:
                        valid_count = int(
                            frame.payload_i32[payload_begin][PAYLOAD_VALID_COUNT]
                        )
                    entry_summary.append(
                        (
                            int(entry[ENTRY_ROUTE_CODE]),
                            valid_count,
                            TensorEntryKind(
                                entry_tensor_kind(int(entry[ENTRY_STATE_FLAGS]))
                            ).name,
                            int(entry[ENTRY_EXPECTED_COUNT]),
                        )
                    )
                logger.debug(
                    "[TransportFrame] sender_rank=%d target_rank=%d step=%d entries=%s",
                    sender_rank,
                    target_id,
                    step,
                    entry_summary,
                )
            frame_args.append(
                (
                    target_id,
                    frame.header,
                    frame.payload_segments,
                )
            )
        return frame_args

    async def distribute(
        self,
        local_data: TransportTensor | list[TransportTensor] | None = None,
        source: PhysicalLayout | None = None,
        target: PhysicalLayout | None = None,
        send_fn: Callable | None = None,
        capacity: int | list[int] | None = None,
        transfer_codes: int | list[int] | None = None,
        transfer_code_to_name: dict[int, str] | None = None,
        step: int = 0,
        sender_spmd_index: int = 0,
        sender_rank: int | None = None,
        sender_world_size: int = 1,
        routing_mode: TransportRoutingMode = TransportRoutingMode.ALGEBRAIC,
    ) -> tuple[list[Any], Any]:
        if local_data is not None:
            tensors = (
                [local_data] if isinstance(local_data, TransportTensor) else local_data
            )
            if not tensors:
                raise ValueError("Transport distribution requires at least one tensor.")
            expected_receipt_world_size = (
                target.mesh.size if target is not None else None
            )
            routing_sources = [
                select_routing_source(
                    tensor=tensor,
                    source=source,
                    target=target,
                    mode=routing_mode,
                    expected_receipt_world_size=expected_receipt_world_size,
                )
                for tensor in tensors
            ]
            routing_source = routing_sources[0]
            if any(
                candidate.batch_key != routing_source.batch_key
                for candidate in routing_sources[1:]
            ):
                raise ValueError(
                    "One transport distribution call cannot combine tensors with "
                    "different destination assignments."
                )
            self.plan_and_shard(
                tensors,
                source,
                target,
                routing_source=routing_source,
                capacity=capacity,
                transfer_codes=transfer_codes,
                transfer_code_to_name=transfer_code_to_name,
            )

        if send_fn is None:
            return [], self._meta_sort_indices
        if sender_rank is None:
            raise ValueError("sender_rank is required when sending transport frames.")

        frame_args = self.build_transport_frame_args(
            step=step,
            sender_spmd_index=sender_spmd_index,
            sender_rank=sender_rank,
            sender_world_size=sender_world_size,
        )
        tasks = []
        for target_id, header, payload_segments in frame_args:
            tasks.append(send_fn(target_id, header, *payload_segments))

        res = await asyncio.gather(*tasks) if tasks else []
        self._dest_agg.clear()
        sort_indices = self._meta_sort_indices
        self._meta_sort_indices = None
        return res, sort_indices

    def _build_transport_frame_for_target(
        self,
        *,
        target_id: int,
        groups: list[AggregatedTransportGroup],
        step: int,
        sender_spmd_index: int,
        sender_rank: int,
        sender_world_size: int,
        template_cache: TransportFrameTemplateCache | None = None,
    ):
        if template_cache is not None:
            return self._build_transport_frame_for_target_from_template(
                target_id=target_id,
                groups=groups,
                step=step,
                sender_spmd_index=sender_spmd_index,
                sender_rank=sender_rank,
                sender_world_size=sender_world_size,
                template_cache=template_cache,
            )
        return self._build_transport_frame_for_target_with_builder(
            target_id=target_id,
            groups=groups,
            step=step,
            sender_spmd_index=sender_spmd_index,
            sender_rank=sender_rank,
            sender_world_size=sender_world_size,
        )

    def _build_transport_frame_for_target_with_builder(
        self,
        *,
        target_id: int,
        groups: list[AggregatedTransportGroup],
        step: int,
        sender_spmd_index: int,
        sender_rank: int,
        sender_world_size: int,
    ):
        entry_plans = _iter_transport_frame_entry_plans(
            groups,
            target_id=target_id,
        )
        builder = TransportFrameBuilder(
            step=step,
            sender_spmd_index=sender_spmd_index,
            sender_rank=sender_rank,
            sender_world_size=sender_world_size,
            capacity=_frame_table_capacity_for_entry_plans(entry_plans),
        )
        for entry_plan in entry_plans:
            entry_index = builder.add_tensor_transfer_entry(
                transfer_code=entry_plan.transfer_code,
                layout_state=entry_plan.layout_state,
                tensor_kind=entry_plan.tensor_kind,
                coherence_epoch=entry_plan.coherence_epoch,
                expected_count=entry_plan.expected_count,
                compact_params=entry_plan.compact_params,
                global_shape=entry_plan.global_shape,
            )
            for payload in entry_plan.payloads:
                builder.add_payload(
                    entry_index,
                    payload.role,
                    payload.segment,
                    payload.valid_count,
                )
        return builder.build()

    def _build_transport_frame_for_target_from_template(
        self,
        *,
        target_id: int,
        groups: list[AggregatedTransportGroup],
        step: int,
        sender_spmd_index: int,
        sender_rank: int,
        sender_world_size: int,
        template_cache: TransportFrameTemplateCache,
    ):
        entry_plans = tuple(
            _iter_transport_frame_entry_plans(
                groups,
                target_id=target_id,
            )
        )
        key = _transport_frame_template_key(
            target_rank=target_id,
            sender_spmd_index=sender_spmd_index,
            sender_rank=sender_rank,
            sender_world_size=sender_world_size,
            entry_plans=entry_plans,
        )
        template = template_cache.get(key)
        if template is None:
            frame = self._build_transport_frame_for_target_with_builder(
                target_id=target_id,
                groups=groups,
                step=step,
                sender_spmd_index=sender_spmd_index,
                sender_rank=sender_rank,
                sender_world_size=sender_world_size,
            )
            template_cache.put(key, TransportFrameTemplate.from_frame(frame))
            return frame
        return template.instantiate(
            step=step,
            payload_segments=tuple(
                payload.segment for entry in entry_plans for payload in entry.payloads
            ),
            payload_valid_counts=tuple(
                payload.valid_count
                for entry in entry_plans
                for payload in entry.payloads
            ),
            global_shapes=tuple(entry.global_shape for entry in entry_plans),
            coherence_epochs=tuple(entry.coherence_epoch for entry in entry_plans),
        )


def _iter_transport_frame_entry_plans(
    groups: list[AggregatedTransportGroup],
    *,
    target_id: int,
) -> tuple[TransportFrameEntryPlan, ...]:
    entries: list[TransportFrameEntryPlan] = []
    for group_index, group in enumerate(groups):
        transfer_codes = group.transfer_codes
        tensors = group.tensors
        counts = group.counts
        global_shapes = group.global_shapes
        layout_states = group.layout_states
        compact_params = group.compact_params
        tensor_kinds = group.tensor_kinds
        coherence_epochs = group.coherence_epochs
        transfer_code_seq = transfer_codes
        if len(tensor_kinds) != len(transfer_code_seq):
            raise ValueError(
                f"tensor_kinds length {len(tensor_kinds)} does not match "
                f"transfer code count {len(transfer_code_seq)} for target_id={target_id}."
            )
        if len(layout_states) != len(transfer_code_seq):
            raise ValueError(
                f"layout_states length {len(layout_states)} does not match "
                f"transfer code count {len(transfer_code_seq)} for target_id={target_id}."
            )
        if len(global_shapes) != len(transfer_code_seq):
            raise ValueError(
                f"global_shapes length {len(global_shapes)} does not match "
                f"transfer code count {len(transfer_code_seq)} for target_id={target_id}."
            )
        if len(coherence_epochs) != len(transfer_code_seq):
            raise ValueError(
                f"coherence_epochs length {len(coherence_epochs)} does not match "
                f"transfer code count {len(transfer_code_seq)} for target_id={target_id}."
            )
        cursor = 0
        for entry_index, transfer_code in enumerate(transfer_code_seq):
            layout_state = layout_states[entry_index]
            component_count = 1 + ragged_level_count(layout_state)
            if layout_state & LAYOUT_FLAG_ORIGIN:
                component_count += 1
            if cursor + component_count > len(tensors):
                raise ValueError(
                    f"group_index={group_index} entry_index={entry_index} requires "
                    f"{component_count} payload components from cursor={cursor}, "
                    f"but tensors length is {len(tensors)}."
                )
            payload_counts = counts[cursor : cursor + component_count]
            compact = (
                compact_params[entry_index]
                if compact_params is not None and entry_index < len(compact_params)
                else None
            )
            if compact is not None:
                compact = tuple(value for value in compact)
            payloads = [
                TransportPayloadPlan(
                    role=PayloadRole.VALUES,
                    segment=tensors[cursor],
                    valid_count=payload_counts[0],
                )
            ]
            cursor += 1
            for _ in range(ragged_level_count(layout_state)):
                payloads.append(
                    TransportPayloadPlan(
                        role=PayloadRole.RAGGED_LENGTHS,
                        segment=tensors[cursor],
                        valid_count=counts[cursor],
                    )
                )
                cursor += 1
            if layout_state & LAYOUT_FLAG_ORIGIN:
                payloads.append(
                    TransportPayloadPlan(
                        role=PayloadRole.ORIGIN,
                        segment=tensors[cursor],
                        valid_count=counts[cursor],
                    )
                )
                cursor += 1
            shape = global_shapes[entry_index]
            entries.append(
                TransportFrameEntryPlan(
                    transfer_code=transfer_code,
                    layout_state=layout_state,
                    tensor_kind=TensorEntryKind(tensor_kinds[entry_index]),
                    coherence_epoch=coherence_epochs[entry_index],
                    expected_count=group.expected_count,
                    compact_params=compact,
                    global_shape=tuple(value for value in shape)
                    if shape is not None
                    else None,
                    payloads=tuple(payloads),
                )
            )
        if cursor != len(tensors):
            raise ValueError(
                f"group_index={group_index} consumed {cursor} payload components, "
                f"but tensors length is {len(tensors)}."
            )
    return tuple(entries)


def _transport_frame_template_key(
    *,
    target_rank: int,
    sender_spmd_index: int,
    sender_rank: int,
    sender_world_size: int,
    entry_plans: tuple[TransportFrameEntryPlan, ...],
) -> TransportFrameTemplateKey:
    return TransportFrameTemplateKey(
        target_rank=target_rank,
        sender_spmd_index=sender_spmd_index,
        sender_rank=sender_rank,
        sender_world_size=sender_world_size,
        entries=tuple(
            (
                entry.transfer_code,
                entry.layout_state,
                int(entry.tensor_kind),
                entry.expected_count,
                entry.compact_params,
                0 if entry.global_shape is None else len(entry.global_shape),
                tuple(
                    (
                        int(payload.role),
                        dtype_code(payload.segment.dtype),
                        len(getattr(payload.segment, "shape", ())),
                    )
                    for payload in entry.payloads
                ),
            )
            for entry in entry_plans
        ),
    )


def _payload_row_count(payload: Any) -> int:
    shape = get_backend().shape(payload)
    if not shape:
        return 1
    return shape[0]


def _static_identity_payload_group(
    *,
    payloads: list[Any],
    nested_length_list: list[tuple[Any, ...] | None],
    has_meta_tensor_state_list: list[int],
    compact_desc_info: list[IndexDescriptor | None],
) -> tuple[list[Any], list[int], list[list[int] | None]]:
    direct_payloads: list[Any] = []
    counts: list[int] = []
    compact_params: list[list[int] | None] = []
    payload_cursor = 0

    for meta_state, desc_obj in zip(
        has_meta_tensor_state_list,
        compact_desc_info,
        strict=True,
    ):
        if payload_cursor >= len(payloads):
            raise ValueError(
                "Static identity transport payload cursor exceeded payload list "
                f"at meta_state={meta_state}."
            )
        values = payloads[payload_cursor]
        nested_lengths = nested_length_list[payload_cursor]
        payload_cursor += 1
        direct_payloads.append(values)
        counts.append(_payload_row_count(values))

        for lengths in nested_lengths or ():
            direct_payloads.append(lengths)
            counts.append(_payload_row_count(lengths))

        if meta_state & LAYOUT_FLAG_ORIGIN:
            if payload_cursor >= len(payloads):
                raise ValueError(
                    "Static identity transport expected materialized origin payload "
                    f"for meta_state={meta_state}, but no payload remains."
                )
            origin = payloads[payload_cursor]
            payload_cursor += 1
            direct_payloads.append(origin)
            counts.append(_payload_row_count(origin))

        if meta_state & LAYOUT_FLAG_COMPACT_ORIGIN:
            if not isinstance(desc_obj, ContinuousIndex):
                raise TypeError(
                    "Static identity compact origin metadata requires ContinuousIndex, "
                    f"got {type(desc_obj).__name__}."
                )
            compact_params.append(desc_obj.to_compact_params())
        else:
            compact_params.append(None)

    if payload_cursor != len(payloads):
        raise ValueError(
            "Static identity transport consumed an unexpected number of payloads: "
            f"consumed={payload_cursor}, total={len(payloads)}."
        )
    return direct_payloads, counts, compact_params


def _bucket_capacity(length: int) -> int:
    if length == 0:
        return 0
    if length <= 1024:
        return 1 << (length - 1).bit_length()
    return ((length + 1023) // 1024) * 1024


def _pad_leading_zeros(backend: Any, tensor: Any, pad_size: int) -> Any:
    if pad_size <= 0:
        return tensor
    pad_shape = (pad_size,) + backend.shape(tensor)[1:]
    padding = backend.zeros(
        pad_shape, dtype=backend.dtype(tensor), device=backend.device_of(tensor)
    )
    return backend.cat([tensor, padding], dim=0)


def _frame_table_capacity_for_entry_plans(
    entry_plans: tuple[TransportFrameEntryPlan, ...],
) -> FrameTableCapacity:
    payload_count = 0
    shape_count = 0
    global_shape_count = 0
    compact_count = 0
    for entry in entry_plans:
        payload_count += len(entry.payloads)
        for payload in entry.payloads:
            shape_count += len(getattr(payload.segment, "shape", ()))
        if entry.global_shape is not None:
            global_shape_count += len(entry.global_shape)
        if entry.compact_params is not None:
            compact_count += COMPACT_PARAM_COUNT
    return FrameTableCapacity(
        entry_count=len(entry_plans),
        payload_count=payload_count,
        shape_count=shape_count,
        global_shape_count=global_shape_count,
        compact_count=compact_count,
        segment_count=payload_count,
    )


def _build_routing_domain(
    target: PhysicalLayout,
    src_view: SourceSideView,
    primary_local_shape: tuple[int | None, ...],
    primary_indices: Any | None,
    bk_static: bool,
    capacity: int,
    actual_req: int,
    dst_global_shape: tuple[int | None, ...] | None = None,
) -> RoutingDomain:
    """Bind the primary indices and local auxiliary axes to the target layout."""
    partitions = target.partitions
    ordered_dims = sorted(partitions)
    if not ordered_dims:
        raise ValueError(
            "_build_routing_domain requires a target with non-empty partitions; "
            "fully replicated targets must be handled before reaching the planner."
        )

    if tuple(src_view.routed_dims) != tuple(ordered_dims):
        raise ValueError(
            f"SourceSideView.routed_dims={src_view.routed_dims} does not match "
            f"target routed dims {tuple(ordered_dims)}; caller must pass the"
            f" SourceSideView produced by derive_src_side_view(target=target)."
        )

    primary_dim = target.primary_routing_dim
    if primary_dim not in partitions:
        primary_dim = ordered_dims[0]

    padded = bk_static and capacity > actual_req
    primary_length = capacity if padded else actual_req
    primary_valid_length: int | None = actual_req if padded else None

    def _global_dim(d: int) -> int:
        if dst_global_shape is not None and d < len(dst_global_shape):
            v = dst_global_shape[d]
            if v is not None:
                return v
        if d < len(primary_local_shape):
            v2 = primary_local_shape[d]
            if v2 is not None:
                return v2
        raise ValueError(
            f"_build_routing_domain: cannot determine global size of routing dim {d}; "
            f"dst_global_shape={dst_global_shape}, primary_local_shape={primary_local_shape}"
        )

    axis_sizes: list[int] = []
    axis_indices_list: list[IndicesSpec] = []
    for dim in ordered_dims:
        axis_sizes.append(_global_dim(dim))
        if dim == primary_dim:
            if primary_indices is not None:
                axis_indices_list.append(
                    index_source_to_indices_spec(
                        primary_indices,
                        length=primary_length,
                        valid_length=primary_valid_length,
                        backend=get_backend(),
                    )
                )
            else:
                src_spec = src_view.indices_for(dim)
                if isinstance(src_spec, ConstantIndices) and src_spec.length < 0:
                    axis_indices_list.append(
                        RangeIndices.contiguous(
                            start=src_spec.value,
                            length=primary_length,
                            valid_length=primary_valid_length,
                        )
                    )
                elif not isinstance(src_spec, ConstantIndices):
                    if src_spec.length != actual_req:
                        raise ValueError(
                            f"[Fluxway Static Sharding Error] Local shard extent "
                            f"{actual_req} on dim {dim} disagrees with canonical "
                            f"source shard extent {src_spec.length} for "
                            f"global_shape={dst_global_shape}. Pass explicit "
                            "origin_indices or routing_indices for non-canonical "
                            "or unequal shards."
                        )
                    if padded:
                        if isinstance(src_spec, RangeIndices):
                            axis_indices_list.append(
                                RangeIndices.strided(
                                    start=src_spec.start,
                                    length=primary_length,
                                    stride=src_spec.stride,
                                    valid_length=primary_valid_length,
                                )
                            )
                        elif isinstance(src_spec, IdentityIndices):
                            axis_indices_list.append(
                                IdentityIndices(
                                    length=primary_length,
                                    valid_length=primary_valid_length,
                                )
                            )
                        else:
                            axis_indices_list.append(src_spec)
                    else:
                        axis_indices_list.append(src_spec)
                else:
                    axis_indices_list.append(src_spec)
        else:
            axis_indices_list.append(src_view.indices_for(dim))

    primary_eff_length: int | None = None
    for spec in axis_indices_list:
        if not (isinstance(spec, ConstantIndices) and spec.length < 0):
            primary_eff_length = spec.length
            break
    if primary_eff_length is None:
        primary_eff_length = 1
    finalised: list[IndicesSpec] = []
    for spec in axis_indices_list:
        if isinstance(spec, ConstantIndices) and spec.length < 0:
            finalised.append(
                ConstantIndices(
                    value=spec.value,
                    length=primary_eff_length,
                    valid_length=spec.valid_length,
                )
            )
        else:
            finalised.append(spec)
    axis_indices_list = finalised

    return RoutingDomain.from_layout(
        target=target,
        axis_sizes=tuple(axis_sizes),
        axis_indices=tuple(axis_indices_list),
        combine="zip",
    )


def _ragged_project_rows_to_flat(
    backend,
    level_lengths: tuple[Any, ...],
    row_sort_indices,
    level_caps: tuple[int, ...],
):
    """Project routed outer rows through all ragged levels to flat values.

    Example:
      rows -> lists -> values
      splits0: [0, 2, 3]      row 0 owns child lists [0, 2)
      splits1: [0, 2, 3, 6]   those child lists own flat values [0, 3)

    The planner only sorts outer rows. This helper retentions transport open to
    deeper ragged topologies by repeatedly expanding sorted parent ids into
    child ids until the last level describes flat value segments.
    """
    dev = (
        backend.device_of(level_lengths[0])
        if level_lengths
        else backend.device_of(row_sort_indices)
    )
    zero = backend.zeros((1,), dtype=backend.int32(), device=dev)
    parent_ids = row_sort_indices
    reordered_levels = []

    for lengths, total_children in zip(level_lengths, level_caps, strict=True):
        offsets = backend.cat([zero, backend.cumsum(lengths)[:-1]], dim=0)
        starts = backend.take(offsets, parent_ids)
        reordered_lengths = backend.take(lengths, parent_ids)
        reordered_levels.append(reordered_lengths)

        child_offsets = backend.cat([zero, backend.cumsum(reordered_lengths)], dim=0)
        child_count = backend.shape(reordered_lengths)[0]
        child_parent_ids = backend.repeat_interleave(
            backend.arange(0, child_count, dtype=backend.int32(), device=dev),
            reordered_lengths,
            total_repeat_length=total_children,
        )
        child_iota = backend.arange(
            0, total_children, dtype=backend.int32(), device=dev
        )
        child_starts = backend.take(child_offsets, child_parent_ids)
        child_inner_offsets = child_iota - child_starts
        parent_starts = backend.take(starts, child_parent_ids)
        parent_ids = parent_starts + child_inner_offsets

    return parent_ids, tuple(reordered_levels)


def _pack_payloads_by_plan(
    *,
    backend: Any,
    payloads_tuple: tuple[Any, ...],
    nested_length_list: tuple[Any | None, ...],
    payload_routing_axes: tuple[tuple[int, ...], ...],
    static_shapes: tuple[int, ...],
    sort_indices: Any | None,
    send_counts: Any,
):
    cs = backend.cumsum(send_counts, dim=0)
    zero = send_counts[:1] * 0
    send_offsets = backend.cat([zero, cs[:-1]], dim=0)
    packing_send_counts = send_counts
    packing_send_offsets = send_offsets
    packing_zero = zero

    # Reorder data per payload — O(N) flat reorder, no vmap padding.
    flat_buffers_lists: list[tuple[Any, tuple[Any, ...] | None]] = []
    counts_per_payload = []
    offsets_per_payload = []

    for i in range(len(payloads_tuple)):
        data = payloads_tuple[i]
        level_lengths = nested_length_list[i]
        is_ragged = level_lengths is not None
        axes = payload_routing_axes[i]

        if not is_ragged:
            if sort_indices is None:
                reordered_data = data
            elif axes == (0,):
                reordered_data = backend.take(data, sort_indices)
            else:
                raise NotImplementedError(
                    "Non-leading routing_axes binding is not yet supported across "
                    f"all backends. Got axes={axes}; only (0,) is supported."
                )
            flat_buffers_lists.append((reordered_data, None))
            counts_per_payload.append(send_counts)
            offsets_per_payload.append(send_offsets)

        else:
            if sort_indices is None:
                reordered_data = data
                reordered_levels = level_lengths
            else:
                level_caps = tuple(
                    int(backend.shape(level_lengths[j + 1])[0])
                    if j + 1 < len(level_lengths)
                    else static_shapes[i + 1]
                    for j in range(len(level_lengths))
                )
                flat_indices, reordered_levels = _ragged_project_rows_to_flat(
                    backend, level_lengths, sort_indices, level_caps
                )
                reordered_data = backend.take(data, flat_indices)

            level_counts = []
            level_offsets = []
            parent_offsets = packing_send_offsets
            parent_counts = packing_send_counts
            for reordered_lengths in reordered_levels:
                level_counts.append(parent_counts)
                level_offsets.append(parent_offsets)
                level_cs = backend.cat(
                    [packing_zero, backend.cumsum(reordered_lengths)], dim=0
                )
                child_offsets = backend.take(level_cs, parent_offsets)
                child_counts = (
                    backend.take(level_cs, parent_offsets + parent_counts)
                    - child_offsets
                )
                parent_offsets = child_offsets
                parent_counts = child_counts

            send_flat_counts = parent_counts
            send_flat_offsets = parent_offsets

            flat_buffers_lists.append((reordered_data, reordered_levels))
            counts_per_payload.append(send_flat_counts)
            offsets_per_payload.append(send_flat_offsets)
            for child_counts, child_offsets in zip(
                level_counts, level_offsets, strict=True
            ):
                counts_per_payload.append(child_counts)
                offsets_per_payload.append(child_offsets)

    return (
        flat_buffers_lists,
        counts_per_payload,
        offsets_per_payload,
        send_offsets,
    )


@jit_compile(static_argnums=(2, 3, 5, 6))
def _jit_plan_and_pack(
    payloads_tuple: tuple[Any, ...],
    nested_length_list: tuple[Any | None, ...],
    src_local_rank: int,
    domain_static: RoutingDomain,
    indices_dyn: tuple[Any, ...],
    payload_routing_axes: tuple[tuple[int, ...], ...],
    static_shapes: tuple[int, ...],
):
    backend = get_backend()

    def _merge_axis(ax: RoutingAxis, dyn: Any) -> RoutingAxis:
        spec = ax.indices
        if isinstance(spec, LiteralIndices) and dyn is not None:
            new_spec = dataclasses.replace(spec, values=dyn)
            return dataclasses.replace(ax, indices=new_spec)
        return ax

    merged_axes = tuple(
        _merge_axis(ax, dyn)
        for ax, dyn in zip(domain_static.axes, indices_dyn, strict=True)
    )
    domain = dataclasses.replace(domain_static, axes=merged_axes)
    payload_dev = infer_common_device(payloads_tuple, backend, default="cpu")
    plan = TransportPlanner.compute_plan(
        src_local_rank,
        domain,
        target_device=payload_dev if payload_dev != "cpu" else None,
    )
    (
        flat_buffers_lists,
        counts_per_payload,
        offsets_per_payload,
        send_offsets,
    ) = _pack_payloads_by_plan(
        backend=backend,
        payloads_tuple=payloads_tuple,
        nested_length_list=nested_length_list,
        payload_routing_axes=payload_routing_axes,
        static_shapes=static_shapes,
        sort_indices=plan.sort_indices,
        send_counts=plan.send_counts,
    )
    return (
        flat_buffers_lists,
        counts_per_payload,
        offsets_per_payload,
        plan.send_counts,
        send_offsets,
        plan.target_devices,
        plan.replication_factor,
        plan.sort_indices,
        plan.invalid_destination_count,
    )


@jit_compile(static_argnums=(3, 4, 5, 6))
def _jit_destination_assignment_and_pack(
    payloads_tuple: tuple[Any, ...],
    nested_length_list: tuple[Any | None, ...],
    destination_ranks: Any,
    entity_count: int,
    target_rank_count: int,
    payload_routing_axes: tuple[tuple[int, ...], ...],
    static_shapes: tuple[int, ...],
):
    backend = get_backend()
    plan = TransportPlanner.compute_destination_assignment(
        DestinationAssignment(
            ranks=destination_ranks,
            entity_count=entity_count,
            target_rank_count=target_rank_count,
        )
    )
    (
        flat_buffers_lists,
        counts_per_payload,
        offsets_per_payload,
        send_offsets,
    ) = _pack_payloads_by_plan(
        backend=backend,
        payloads_tuple=payloads_tuple,
        nested_length_list=nested_length_list,
        payload_routing_axes=payload_routing_axes,
        static_shapes=static_shapes,
        sort_indices=plan.sort_indices,
        send_counts=plan.send_counts,
    )
    return (
        flat_buffers_lists,
        counts_per_payload,
        offsets_per_payload,
        plan.send_counts,
        send_offsets,
        plan.target_devices,
        plan.replication_factor,
        plan.sort_indices,
        plan.invalid_destination_count,
    )


@jit_compile(static_argnums=(4, 5))
def _jit_pack_destination_plan(
    payloads_tuple: tuple[Any, ...],
    nested_length_list: tuple[Any | None, ...],
    sort_indices: Any | None,
    send_counts: Any,
    payload_routing_axes: tuple[tuple[int, ...], ...],
    static_shapes: tuple[int, ...],
):
    return _pack_payloads_by_plan(
        backend=get_backend(),
        payloads_tuple=payloads_tuple,
        nested_length_list=nested_length_list,
        payload_routing_axes=payload_routing_axes,
        static_shapes=static_shapes,
        sort_indices=sort_indices,
        send_counts=send_counts,
    )


def _destination_assignment_and_pack(
    payloads_tuple: tuple[Any, ...],
    nested_length_list: tuple[Any | None, ...],
    assignment: DestinationAssignment,
    payload_routing_axes: tuple[tuple[int, ...], ...],
    static_shapes: tuple[int, ...],
):
    if isinstance(assignment.ranks, int | np.integer | np.ndarray):
        plan = TransportPlanner.compute_destination_assignment(assignment)
        (
            flat_buffers_lists,
            counts_per_payload,
            offsets_per_payload,
            send_offsets,
        ) = _jit_pack_destination_plan(
            payloads_tuple,
            nested_length_list,
            plan.sort_indices,
            plan.send_counts,
            payload_routing_axes,
            static_shapes,
        )
        return (
            flat_buffers_lists,
            counts_per_payload,
            offsets_per_payload,
            plan.send_counts,
            send_offsets,
            plan.target_devices,
            plan.replication_factor,
            plan.sort_indices,
            plan.invalid_destination_count,
        )
    return _jit_destination_assignment_and_pack(
        payloads_tuple,
        nested_length_list,
        assignment.ranks,
        assignment.entity_count,
        assignment.target_rank_count,
        payload_routing_axes,
        static_shapes,
    )
