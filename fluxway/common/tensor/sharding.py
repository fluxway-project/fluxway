"""Algebraic Sharding — Layout as Function."""

from __future__ import annotations

import enum
import functools
import heapq
import operator
import inspect
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Literal, SupportsIndex
from collections.abc import Callable, Mapping
from pydantic import (
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from fluxway.common.tensor.backend import get_backend
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.common.tensor.index_descriptor import (
    IndexDescriptor,
    ContinuousIndex,
    ExplicitIndex,
    RaggedIndex,
)
from fluxway.common.core.schema import FluxwayBaseSchema
from fluxway.common.core.frozen_mapping import FrozenMap
from fluxway.common.runtime.shared_object_registry import (
    SharedObjectHandle,
    get_active_shared_object_registry,
)

logger = logging.getLogger(__name__)

# ============================================================
# Enums — Routing Semantics
# ============================================================


class RoutingParadigm(enum.StrEnum):
    """Semantics of routing: static (rank-based) or dynamic (content-based)."""

    STATIC = "static"
    DYNAMIC = "dynamic"


# ============================================================
# Routing Sources — Algebraic vs Referential
# ============================================================


class Routing(FluxwayBaseSchema):
    """Base class for routing logic."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    def __hash__(self):
        return hash(tuple(self.__dict__.values()))

    @property
    def is_static(self) -> bool:
        return False

    @property
    def is_dynamic(self) -> bool:
        return False

    @property
    def is_referential(self) -> bool:
        return False


class AlgebraicRouting(Routing):
    """Routing derived from algebraic logic (strategy + axes)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    strategy: PartitionStrategy
    partition: PartitionSpec
    routing_dim: int | tuple[int, ...] = 0
    index_descriptor: IndexDescriptor | None = None

    @field_validator("strategy", mode="before")
    @classmethod
    def validate_strategy(cls, value: Any) -> PartitionStrategy:
        return _parse_partition_strategy(value)

    @property
    def is_static(self) -> bool:
        return self.strategy.routing_paradigm == RoutingParadigm.STATIC

    @property
    def is_dynamic(self) -> bool:
        return self.strategy.routing_paradigm == RoutingParadigm.DYNAMIC


class ReferentialRouting(Routing):
    """Routing derived from referencing another TUUID (mirror/follow)."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    path: str
    logical_tensor_id: int | None = None
    # Map: Target Dimension -> Source Dimension
    dim_map: dict[int, int] = Field(default_factory=lambda: {0: 0})

    @property
    def is_referential(self) -> bool:
        return True

    @property
    def routing_dim(self) -> int | tuple[int, ...]:
        raise RuntimeError(
            f"[Fluxway Referential Error] Unresolved 'mirror/follow' routing at path '{self.path}'.\n"
            f"  Status: Unresolved (TUUID: {self.logical_tensor_id})\n"
            f"  Fix: Ensure this strategy is resolved via Controller/Planner before the first step execution."
        )

    @property
    def strategy(self) -> PartitionStrategy:
        raise RuntimeError(
            f"[Fluxway Referential Error] Strategy accessed on unresolved path '{self.path}'.\n"
            f"  Fix: This typically means a 'mirror' tensor was used in a Forward path where its source was not yet materialized."
        )

    @property
    def partition(self) -> PartitionSpec:
        raise RuntimeError(
            f"[Fluxway Referential Error] Partition accessed on unresolved path '{self.path}'."
        )

    def resolved(
        self,
        resolver_fn: Callable[[str], int | None],
        *,
        required: bool,
    ) -> ReferentialRouting:
        if self.logical_tensor_id is not None:
            return self
        logical_tensor_id = resolver_fn(self.path)
        if logical_tensor_id is None:
            if required:
                raise ValueError(
                    f"referential routing path {self.path!r} does not resolve to a TUUID"
                )
            return self
        return self.model_copy(update={"logical_tensor_id": logical_tensor_id})

    def __hash__(self):
        items = tuple(sorted(self.dim_map.items())) if self.dim_map else ()
        return hash((self.path, self.logical_tensor_id, items))


# ============================================================
# PartitionSpec — JAX-style Partition Description
# ============================================================


class PartitionSpec(FluxwayBaseSchema):
    """Maps tensor dimensions to device mesh axes by position."""

    model_config = ConfigDict(frozen=True)

    specs: tuple[str | tuple[str, ...] | None, ...] = Field(default_factory=tuple)
    _partitions_cache: dict[int, tuple[str, ...]] = PrivateAttr(default_factory=dict)

    def __init__(
        self,
        *specs: str | tuple[str, ...] | None,
        **data: Any,
    ):
        if data:
            if specs:
                raise TypeError("PartitionSpec accepts positional specs or model data")
            super().__init__(**data)
            return
        if len(specs) == 1 and isinstance(specs[0], list | tuple) and not specs[0]:
            normalized: tuple[str | tuple[str, ...] | None, ...] = ()
        else:
            normalized = specs
        super().__init__(specs=normalized)

    def model_post_init(self, __context: Any) -> None:
        result: dict[int, tuple[str, ...]] = {}
        for i, s in enumerate(self.specs):
            if s is not None:
                result[i] = (s,) if isinstance(s, str) else tuple(s)
        self._partitions_cache = result

    @property
    def partitions(self) -> dict[int, tuple[str, ...]]:
        return self._partitions_cache

    def __repr__(self) -> str:
        return f"P({', '.join(repr(s) for s in self.specs)})"

    def __str__(self) -> str:
        return self.__repr__()


P = PartitionSpec


# ============================================================
# PartitionStrategy — Composable Algebraic Mappings
# ============================================================


@dataclass(frozen=True, slots=True)
class LocalSlotProjection:
    owned_mask: Any
    local_slots: Any
    shard_extent: int


@dataclass(frozen=True, slots=True)
class ContiguousTargetSlice:
    dim: int
    local_start: int
    local_end: int
    target_extent: int
    target_shape: tuple[int, ...]
    slice_shape: tuple[int, ...]

    @property
    def length(self) -> int:
        return self.local_end - self.local_start


def ceil_chunk_size(dim_size: int, num_workers: int) -> int:
    worker_count = _require_positive_worker_count(num_workers)
    if dim_size < 0:
        raise ValueError(f"dim_size must be non-negative; got {dim_size}")
    return max((dim_size + worker_count - 1) // worker_count, 1)


def chunk_bounds(rank: int, world_size: int, dim_size: int) -> tuple[int, int]:
    worker_count = _require_positive_worker_count(world_size)
    if rank < 0 or rank >= worker_count:
        raise ValueError(f"rank {rank} out of bounds for world_size={worker_count}")
    if dim_size < 0:
        raise ValueError(f"dim_size must be non-negative; got {dim_size}")
    chunk_size = ceil_chunk_size(dim_size, worker_count)
    start = min(rank * chunk_size, dim_size)
    end = min(start + chunk_size, dim_size)
    return start, end


def _require_integer_coordinates(values: Any, backend: Any) -> None:
    dtype = backend.dtype(values)
    if not DTypeRegistry.resolve(dtype).is_integer:
        raise TypeError(f"Static coordinates require an integer dtype, got {dtype}.")


def _local_slots(values: Any, extent: int, backend: Any) -> Any:
    if extent - 1 <= DTypeRegistry.max_integer_sentinel(backend.int32()):
        return backend.cast(values, backend.int32())
    if extent - 1 > DTypeRegistry.max_integer_sentinel(backend.resolve_dtype("int64")):
        raise OverflowError(
            f"Local extent {extent} exceeds 64-bit signed slot index maximum."
        )
    slots = backend.cast(values, backend.resolve_dtype("int64"))
    if DTypeRegistry.resolve(backend.dtype(slots)).bits < 64:
        raise OverflowError(f"Local extent {extent} requires 64-bit slot indices.")
    return slots


def _validate_global_coordinates(
    global_indices: Any,
    *,
    dim_size: int,
    backend: Any,
    dim: int | None = None,
) -> None:
    if dim_size < 0:
        raise ValueError(f"dim_size must be non-negative; got {dim_size}")
    _require_integer_coordinates(global_indices, backend)
    shape = backend.shape(global_indices)
    if len(shape) != 1:
        raise ValueError(
            f"global_indices must be 1-D for local slot projection; got shape={shape}."
        )
    if int(shape[0]) == 0:
        return
    invalid_mask = (global_indices < 0) | (global_indices >= dim_size)
    if int(backend.item(backend.sum(backend.cast(invalid_mask, backend.int32())))) > 0:
        min_idx = int(backend.item(backend.min(global_indices)))
        max_idx = int(backend.item(backend.max(global_indices)))
        dim_label = "" if dim is None else f" on dim={dim}"
        raise ValueError(
            f"[Fluxway Coordinate Error] Global coordinates{dim_label} out of "
            f"bounds for global extent {dim_size}: min={min_idx}, max={max_idx}."
        )


class PartitionStrategy(FluxwayBaseSchema):
    """Base class for partitioning strategies.

    Encapsulates core algorithm for determining rank assignments (partitioning logic)
    along with derived metadata indicating how the index_desc should be interpreted.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    type: Any
    routing_paradigm: RoutingParadigm = RoutingParadigm.STATIC

    def __call__(
        self,
        indices: Any,
        dim_size: int,
        num_workers: int,
        index_desc: IndexDescriptor | None = None,
    ) -> Any:
        """Map a 1-D index tensor to a 1-D rank tensor.

        This is the L3 routing primitive. It is a pure function over a
        single ``RoutingAxis`` — it never sees tensor data shape.

        Contract:
            - ``indices`` MUST be a 1-D tensor of length ``axis_size``
              (== ``RoutingAxis.size``). Multi-dimensional inputs are a
              category error and indicate a leak from the data layer
              into the routing layer; subclasses are encouraged to assert
              ``ndim == 1`` in debug builds.
            - ``dim_size`` is the routing-domain extent along this axis
              (NOT a tensor data dim). It bounds the legal value range of
              ``indices`` to ``[0, dim_size)``.
            - ``num_workers`` is the product of mesh-axis sizes consumed
              by this routing axis (== ``RoutingAxis.num_workers``).
            - ``index_desc`` is an optional ``IndexDescriptor`` used by
              ragged / explicit-index strategies; static strategies
              ignore it.

        Returns:
            A 1-D rank tensor of the same length as ``indices``, with
            entries in ``[0, num_workers)``.
        """
        raise NotImplementedError

    @property
    def name(self) -> str:
        return self.__class__.__name__

    def ranks_for_indices_spec(
        self,
        spec: IndicesSpec,
        dim_size: int,
        num_workers: int,
        index_desc: IndexDescriptor | None = None,
        *,
        device: str | None = None,
    ) -> tuple[Any, Any]:
        raise NotImplementedError(
            f"{self.name} must implement ranks_for_indices_spec for "
            f"{type(spec).__name__}; implicit materialization is forbidden."
        )

    def plan_indices_spec(
        self,
        spec: IndicesSpec,
        dim_size: int,
        num_workers: int,
        index_desc: IndexDescriptor | None = None,
        *,
        device: str | None = None,
    ) -> tuple[Any, Any, Any | None]:
        ranks, valid = self.ranks_for_indices_spec(
            spec, dim_size, num_workers, index_desc=index_desc, device=device
        )
        return ranks, valid, None

    def shard_extent(self, rank: int, world_size: int, dim_size: int) -> int:
        raise NotImplementedError(
            f"{self.name} does not implement closed-form shard_extent."
        )

    def shard_bounds(
        self, rank: int, world_size: int, dim_size: int
    ) -> tuple[int, int]:
        raise ValueError(
            f"{self.name} does not form a contiguous index interval; "
            "use project_global_to_local() instead."
        )

    def project_global_to_local(
        self,
        global_indices: Any,
        rank: int,
        world_size: int,
        dim_size: int,
        *,
        _validated: bool = False,
    ) -> LocalSlotProjection:
        del _validated
        if self.routing_paradigm is not RoutingParadigm.STATIC:
            raise TypeError(
                f"{self.name} is content-addressable and has no static local slot projection."
            )
        raise NotImplementedError(
            f"{self.name} must implement project_global_to_local() for static slot assembly."
        )

    def intersects(
        self,
        src_rank: int,
        src_world_size: int,
        dst_rank: int,
        dst_world_size: int,
        dim_size: int,
        dst_strategy: PartitionStrategy,
    ) -> bool:
        """Topological test: does this rank have common indices with dst_rank?
        Determines if a 'link' (communication channel) should exist between them.
        """
        # Conservative default for unknown strategies
        return True

    def __repr__(self) -> str:
        return self.name


class ChunkPartition(PartitionStrategy):
    """Chunk partitioning: idx → idx // chunk_size"""

    type: Literal["chunk"] = "chunk"
    routing_paradigm: RoutingParadigm = RoutingParadigm.STATIC

    def __call__(self, indices, dim_size, num_workers, index_desc=None):
        backend = get_backend()
        chunk_size = ceil_chunk_size(dim_size, num_workers)
        return backend.cast(backend.floor_divide(indices, chunk_size), backend.int32())

    def plan_indices_spec(
        self,
        spec: IndicesSpec,
        dim_size: int,
        num_workers: int,
        index_desc: IndexDescriptor | None = None,
        *,
        device: str | None = None,
    ) -> tuple[Any, Any, Any]:
        backend = get_backend()
        return _chunk_plan_indices_spec(
            spec, dim_size, num_workers, backend, device=device
        )

    def ranks_for_indices_spec(
        self,
        spec: IndicesSpec,
        dim_size: int,
        num_workers: int,
        index_desc: IndexDescriptor | None = None,
        *,
        device: str | None = None,
    ) -> tuple[Any, Any]:
        ranks, valid, _ = self.plan_indices_spec(
            spec, dim_size, num_workers, index_desc=index_desc, device=device
        )
        return ranks, valid

    def shard_extent(self, rank: int, world_size: int, dim_size: int) -> int:
        start, end = chunk_bounds(rank, world_size, dim_size)
        return end - start

    def shard_bounds(
        self, rank: int, world_size: int, dim_size: int
    ) -> tuple[int, int]:
        return chunk_bounds(rank, world_size, dim_size)

    def project_global_to_local(
        self,
        global_indices: Any,
        rank: int,
        world_size: int,
        dim_size: int,
        *,
        _validated: bool = False,
    ) -> LocalSlotProjection:
        backend = get_backend()
        if not _validated:
            _validate_global_coordinates(
                global_indices, dim_size=dim_size, backend=backend
            )
        start, end = chunk_bounds(rank, world_size, dim_size)
        owned_mask = (global_indices >= start) & (global_indices < end)
        local_slots = _local_slots(
            global_indices[owned_mask] - start, end - start, backend
        )
        return LocalSlotProjection(
            owned_mask=owned_mask,
            local_slots=local_slots,
            shard_extent=end - start,
        )

    def intersects(
        self, src_rank, src_world_size, dst_rank, dst_world_size, dim_size, dst_strategy
    ) -> bool:
        """Cross-mesh chunk intersection math."""
        if not isinstance(dst_strategy, ChunkPartition):
            return True
        if dim_size > 0:
            src_start, src_end = chunk_bounds(src_rank, src_world_size, dim_size)
            dst_start, dst_end = chunk_bounds(dst_rank, dst_world_size, dim_size)
            return (
                src_start < src_end
                and dst_start < dst_end
                and max(src_start, dst_start) < min(src_end, dst_end)
            )
        return max(src_rank * dst_world_size, dst_rank * src_world_size) < min(
            (src_rank + 1) * dst_world_size, (dst_rank + 1) * src_world_size
        )


class CyclicPartition(PartitionStrategy):
    """Cyclic partitioning: idx → idx % num_workers"""

    type: Literal["cyclic"] = "cyclic"
    routing_paradigm: RoutingParadigm = RoutingParadigm.STATIC

    def __call__(self, indices, dim_size, num_workers, index_desc=None):
        backend = get_backend()
        worker_count = _require_positive_worker_count(num_workers)
        return backend.cast(backend.mod(indices, worker_count), backend.int32())

    def plan_indices_spec(
        self,
        spec: IndicesSpec,
        dim_size: int,
        num_workers: int,
        index_desc: IndexDescriptor | None = None,
        *,
        device: str | None = None,
    ) -> tuple[Any, Any, Any]:
        backend = get_backend()
        return _cyclic_plan_indices_spec(
            spec, dim_size, num_workers, backend, device=device
        )

    def ranks_for_indices_spec(
        self,
        spec: IndicesSpec,
        dim_size: int,
        num_workers: int,
        index_desc: IndexDescriptor | None = None,
        *,
        device: str | None = None,
    ) -> tuple[Any, Any]:
        ranks, valid, _ = self.plan_indices_spec(
            spec, dim_size, num_workers, index_desc=index_desc, device=device
        )
        return ranks, valid

    def shard_extent(self, rank: int, world_size: int, dim_size: int) -> int:
        worker_count = _require_positive_worker_count(world_size)
        if rank < 0 or rank >= worker_count:
            raise ValueError(f"rank {rank} out of bounds for world_size={worker_count}")
        if dim_size < 0:
            raise ValueError(f"dim_size must be non-negative; got {dim_size}")
        if dim_size <= rank:
            return 0
        return ((dim_size - 1 - rank) // worker_count) + 1

    def project_global_to_local(
        self,
        global_indices: Any,
        rank: int,
        world_size: int,
        dim_size: int,
        *,
        _validated: bool = False,
    ) -> LocalSlotProjection:
        backend = get_backend()
        if not _validated:
            _validate_global_coordinates(
                global_indices, dim_size=dim_size, backend=backend
            )
        extent = self.shard_extent(rank, world_size, dim_size)
        worker_count = _require_positive_worker_count(world_size)
        owned_mask = backend.mod(global_indices, worker_count) == rank
        local_slots = _local_slots(
            backend.floor_divide(global_indices[owned_mask], worker_count),
            extent,
            backend,
        )
        return LocalSlotProjection(
            owned_mask=owned_mask,
            local_slots=local_slots,
            shard_extent=extent,
        )

    @staticmethod
    @functools.lru_cache
    def peer_ranks(
        rank: int, world_size: int, peer_size: int, dim_size: int
    ) -> range | frozenset[int]:
        stride = math.gcd(world_size, peer_size)
        if dim_size <= 0 or dim_size >= world_size * (peer_size // stride):
            return range(rank % stride, peer_size, stride)
        return frozenset(i % peer_size for i in range(rank, dim_size, world_size))

    def intersects(
        self, src_rank, src_world_size, dst_rank, dst_world_size, dim_size, dst_strategy
    ) -> bool:
        if not isinstance(dst_strategy, CyclicPartition):
            return True
        return dst_rank in self.peer_ranks(
            src_rank, src_world_size, dst_world_size, dim_size
        )


class _IndexValuePartition(PartitionStrategy):
    def ranks_for_indices_spec(
        self,
        spec: IndicesSpec,
        dim_size: int,
        num_workers: int,
        index_desc: IndexDescriptor | None = None,
        *,
        device: str | None = None,
    ) -> tuple[Any, Any]:
        backend = get_backend()
        indices, valid = _values_for_indices_spec(spec, backend, device=device)
        ranks = self(indices, dim_size, num_workers, index_desc=index_desc)
        return ranks, valid


class IndexedChunkPartition(_IndexValuePartition):
    """Dynamic partitioning using continuous chunks based on index values."""

    type: Literal["indexed_chunk"] = "indexed_chunk"
    routing_paradigm: RoutingParadigm = RoutingParadigm.DYNAMIC

    def __call__(self, indices, dim_size, num_workers, index_desc=None):
        backend = get_backend()

        values = _dynamic_routing_values(indices, index_desc, backend)

        if num_workers <= 1:
            return backend.zeros(
                backend.shape(values),
                dtype=backend.int32(),
                device=backend.device_of(values),
            )

        chunk_size = ceil_chunk_size(dim_size, num_workers)
        ranks = backend.cast(values // chunk_size, backend.int32())
        return backend.clip(ranks, 0, num_workers - 1)


class IndexedModuloPartition(_IndexValuePartition):
    """Dynamic partitioning using modulo hashing based on index values."""

    type: Literal["indexed_modulo"] = "indexed_modulo"
    routing_paradigm: RoutingParadigm = RoutingParadigm.DYNAMIC

    def __call__(self, indices, dim_size, num_workers, index_desc=None):
        backend = get_backend()
        worker_count = _require_positive_worker_count(num_workers)
        values = _dynamic_routing_values(indices, index_desc, backend)
        return backend.cast(backend.mod(values, worker_count), backend.int32())


class GreedyPartition(_IndexValuePartition):
    """Greedy load balancing partitioning."""

    type: Literal["greedy"] = "greedy"
    routing_paradigm: RoutingParadigm = RoutingParadigm.DYNAMIC

    def __call__(self, indices, dim_size, num_workers, index_desc=None):
        backend = get_backend()

        if isinstance(index_desc, RaggedIndex):
            splits = index_desc.splits[0]
            lengths = splits[1:] - splits[:-1]
            lengths_list = backend.to_numpy(lengths).tolist()
        elif isinstance(index_desc, ExplicitIndex):
            lengths = index_desc.indices
            lengths_list = backend.to_numpy(lengths).tolist()
        else:
            lengths_list = [1] * dim_size

        heap: list[tuple[int, int]] = [(0, i) for i in range(num_workers)]
        heapq.heapify(heap)
        assigned: list[int] = []
        for length in lengths_list:
            load, best = heapq.heappop(heap)
            assigned.append(best)
            heapq.heappush(heap, (load + int(length), best))

        target_dev = backend.device_of(indices) if backend.is_tensor(indices) else "cpu"
        return backend.tensor(assigned, dtype=backend.int32(), device=target_dev)


def _validate_routing_arguments(value: Any) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("routing arguments must be a mapping")
    reserved = {"partition_count", "domain_size"}.intersection(value)
    if reserved:
        raise ValueError(f"routing arguments use reserved names: {sorted(reserved)}")
    for name, argument in value.items():
        if not isinstance(name, str) or not name:
            raise TypeError("routing argument names must be non-empty strings")
        try:
            hash(argument)
        except TypeError as error:
            raise TypeError(f"routing argument {name!r} must be hashable") from error
    return FrozenMap(value)


class FunctionPartition(_IndexValuePartition):
    type: Literal["function"] = "function"
    routing_paradigm: RoutingParadigm = RoutingParadigm.DYNAMIC
    target: Callable[..., Any] | SharedObjectHandle
    arguments: Mapping[str, Any] = Field(default_factory=lambda: FrozenMap({}))

    @field_validator("target", mode="before")
    @classmethod
    def validate_target(cls, value: Any) -> Callable[..., Any] | SharedObjectHandle:
        if isinstance(value, SharedObjectHandle):
            return value
        if (
            isinstance(value, Mapping)
            and "namespace" in value
            and "resource_id" in value
        ):
            return SharedObjectHandle.model_validate(value)
        if callable(value):
            return value
        raise TypeError(
            f"function partition target must be callable or SharedObjectHandle, got {type(value).__name__}"
        )

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, value: Any) -> Mapping[str, Any]:
        return _validate_routing_arguments(value)

    def validate_contract(self) -> None:
        if isinstance(self.target, SharedObjectHandle):
            return
        if callable(self.target):
            _resolve_and_validate_callable(self.target, self.arguments)
            return
        raise TypeError(
            f"unsupported target type for contract validation: {type(self.target).__name__}"
        )

    def resolve_callable(self) -> Callable[..., Any]:
        registry = (
            get_active_shared_object_registry()
            if isinstance(self.target, SharedObjectHandle)
            else None
        )
        return _resolve_and_validate_callable(self.target, self.arguments, registry)

    def __call__(self, indices, dim_size, num_workers, index_desc=None):
        backend = get_backend()
        values = _dynamic_routing_values(indices, index_desc, backend)
        callable_target = self.resolve_callable()
        result = callable_target(
            values,
            partition_count=num_workers,
            domain_size=dim_size,
            **self.arguments,
        )
        return backend.asarray(result, copy=False, device=backend.device_of(values))


@functools.lru_cache(maxsize=256)
def _resolve_and_validate_callable(
    target: Callable[..., Any] | SharedObjectHandle,
    arguments: Mapping[str, Any],
    registry: Any = None,
) -> Callable[..., Any]:
    if callable(target):
        provider = target
    elif isinstance(target, SharedObjectHandle):
        if registry is None:
            raise RuntimeError(
                "No active SharedObjectRegistry bound to resolve SharedObjectHandle"
            )
        provider = registry.resolve(target.namespace, target.resource_id)
        if not callable(provider):
            raise TypeError(
                f"resolved resource {target.resource_id!r} in namespace "
                f"{target.namespace!r} is not callable"
            )
    else:
        raise TypeError(f"unsupported target type: {type(target).__name__}")

    try:
        inspect.signature(provider).bind(
            object(),
            partition_count=1,
            domain_size=1,
            **arguments,
        )
    except (TypeError, ValueError) as error:
        raise TypeError(
            "function partition target does not satisfy the routing contract"
        ) from error

    return provider


def _require_positive_worker_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError("partition worker count must be an integer")
    try:
        worker_count = operator.index(value)
    except TypeError as error:
        raise TypeError("partition worker count must be an integer") from error
    if worker_count <= 0:
        raise ValueError(f"partition worker count must be positive; got {worker_count}")
    return worker_count


def _dynamic_routing_values(indices: Any, index_desc: Any, backend: Any) -> Any:
    if isinstance(index_desc, ExplicitIndex):
        return index_desc.indices
    if isinstance(index_desc, RaggedIndex):
        starts = index_desc.splits[0][:-1]
        return backend.take(starts, indices)
    return indices


def _values_for_indices_spec(
    spec: IndicesSpec, backend: Any, *, device: str | None = None
) -> tuple[Any, Any]:
    values, valid = _closed_form_indices_for_static_spec(spec, backend, device=device)
    return values, valid


def _valid_mask_for_length(
    spec: IndicesSpec,
    length: int,
    backend: Any,
    *,
    device: str = "cpu",
) -> Any:
    valid_length = length if spec.valid_length is None else spec.valid_length
    iota = backend.arange(0, length, dtype=backend.int32(), device=device)
    return backend.cast(iota < valid_length, backend.int32())


def _literal_values_and_valid(
    spec: LiteralIndices, backend: Any, *, device: str | None = None
) -> tuple[Any, Any]:
    values = spec.values
    val_device = backend.device_of(values)
    if device is not None and val_device != device:
        values = backend.as_tensor(values, device=device)
        val_device = device
    valid = _valid_mask_for_length(spec, spec.length, backend, device=val_device)
    return values, valid


def _range_iota(length: int, backend: Any, *, device: str = "cpu") -> Any:
    return backend.arange(0, length, dtype=backend.int32(), device=device)


def _static_indices_values_and_invalid(
    spec: IndicesSpec,
    dim_size: int,
    backend: Any,
    *,
    device: str | None = None,
) -> tuple[Any, Any, Any]:
    length = spec.length
    target_device = device or "cpu"
    if isinstance(spec, LiteralIndices):
        values, valid = _literal_values_and_valid(spec, backend, device=device)
    elif isinstance(spec, IdentityIndices):
        values = _range_iota(length, backend, device=target_device)
        valid = _valid_mask_for_length(spec, length, backend, device=target_device)
    elif isinstance(spec, RangeIndices):
        iota = _range_iota(length, backend, device=target_device)
        valid = _valid_mask_for_length(spec, length, backend, device=target_device)
        values = spec.start + iota * spec.stride
    else:
        raise TypeError(f"Static strategy cannot route {type(spec).__name__}.")
    _require_integer_coordinates(values, backend)
    in_bounds = (values >= 0) & (values < dim_size)
    is_valid = valid > 0
    invalid_mask = backend.cast(is_valid & (~in_bounds), backend.int32())
    invalid_count = backend.sum(invalid_mask)
    safe_values = backend.where(is_valid & in_bounds, values, 0)
    return safe_values, valid, invalid_count


def _chunk_plan_indices_spec(
    spec: IndicesSpec,
    dim_size: int,
    num_workers: int,
    backend: Any,
    *,
    device: str | None = None,
) -> tuple[Any, Any, Any]:
    chunk_size = ceil_chunk_size(dim_size, num_workers)
    safe_values, valid, invalid_count = _static_indices_values_and_invalid(
        spec, dim_size, backend, device=device
    )
    ranks = backend.cast(backend.floor_divide(safe_values, chunk_size), backend.int32())
    return ranks, valid, invalid_count


def _cyclic_plan_indices_spec(
    spec: IndicesSpec,
    dim_size: int,
    num_workers: int,
    backend: Any,
    *,
    device: str | None = None,
) -> tuple[Any, Any, Any]:
    worker_count = _require_positive_worker_count(num_workers)
    safe_values, valid, invalid_count = _static_indices_values_and_invalid(
        spec, dim_size, backend, device=device
    )
    ranks = backend.cast(backend.mod(safe_values, worker_count), backend.int32())
    return ranks, valid, invalid_count


def _closed_form_indices_for_static_spec(
    spec: IndicesSpec, backend: Any, *, device: str | None = None
) -> tuple[Any, Any]:
    length = spec.length
    target_device = device or "cpu"
    if isinstance(spec, LiteralIndices):
        values = spec.values
        if device is not None and backend.device_of(values) != device:
            values = backend.as_tensor(values, device=device)
    elif isinstance(spec, IdentityIndices):
        values = backend.arange(0, length, dtype=backend.int32(), device=target_device)
    elif isinstance(spec, RangeIndices):
        iota = backend.arange(0, length, dtype=backend.int32(), device=target_device)
        values = spec.start + iota * spec.stride
    elif isinstance(spec, ConstantIndices):
        if length <= 0:
            values = backend.zeros((0,), dtype=backend.int32(), device=target_device)
        else:
            values = backend.tensor(
                [spec.value], dtype=backend.int32(), device=target_device
            )
    else:
        raise TypeError(f"Unsupported IndicesSpec type {type(spec).__name__}.")

    valid = _valid_mask_for_length(
        spec, length, backend, device=backend.device_of(values)
    )
    return values, valid


# Singleton instances for common strategies.
_CHUNK = ChunkPartition()
_CYCLIC = CyclicPartition()
_INDEXED_CHUNK = IndexedChunkPartition()
_INDEXED_MODULO = IndexedModuloPartition()
_GREEDY = GreedyPartition()


_PARTITION_STRATEGY_TYPES: dict[str, type[PartitionStrategy]] = {
    "chunk": ChunkPartition,
    "cyclic": CyclicPartition,
    "indexed_chunk": IndexedChunkPartition,
    "indexed_modulo": IndexedModuloPartition,
    "greedy": GreedyPartition,
    "function": FunctionPartition,
}


def _parse_partition_strategy(value: Any) -> PartitionStrategy:
    if isinstance(value, PartitionStrategy):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("partition strategy must be a typed mapping")
    strategy_type = value.get("type")
    if not isinstance(strategy_type, str):
        raise ValueError(f"unsupported partition strategy type {strategy_type!r}")
    model = _PARTITION_STRATEGY_TYPES.get(strategy_type)
    if model is None:
        raise ValueError(f"unsupported partition strategy type {strategy_type!r}")
    return model.model_validate(value)


_CONFIG_STRATEGIES: dict[tuple[str, str], PartitionStrategy] = {
    ("static", "chunk"): _CHUNK,
    ("static", "cyclic"): _CYCLIC,
    ("dynamic", "chunk"): _INDEXED_CHUNK,
    ("dynamic", "modulo"): _INDEXED_MODULO,
    ("dynamic", "greedy"): _GREEDY,
}


class ShardingConfig(FluxwayBaseSchema):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    sharding_type: str = Field(default="static", alias="type")
    axis: list[str] = Field(default_factory=list)
    strategy: str | FunctionPartition = "chunk"
    routing_dim: int | tuple[int, ...] = 0
    reference: str | None = None

    def bind(self, mesh: DeviceMesh) -> PhysicalLayout:
        return self.to_spec().bind(mesh)

    def to_spec(self) -> ShardingSpec:
        return self.to_routing()

    def to_routing(self) -> ShardingSpec:
        partition = PartitionSpec(*self.axis)
        if self.sharding_type == "replicated":
            return ShardingSpec(
                routing=AlgebraicRouting(
                    strategy=_CHUNK,
                    partition=PartitionSpec(),
                )
            )
        if self.sharding_type == "mirror":
            if not self.reference:
                raise ValueError("mirror routing requires a reference path")
            return ShardingSpec.follow(reference_path=self.reference)
        if self.sharding_type not in ("static", "dynamic"):
            raise ValueError(f"unsupported sharding type {self.sharding_type!r}")
        if isinstance(self.strategy, FunctionPartition):
            if self.sharding_type != "dynamic":
                raise ValueError(
                    "function partition strategies require dynamic routing"
                )
            self.strategy.validate_contract()
            strategy = self.strategy
        else:
            strategy = _CONFIG_STRATEGIES.get((self.sharding_type, self.strategy))
            if strategy is None:
                raise ValueError(
                    f"strategy {self.strategy!r} is invalid for "
                    f"{self.sharding_type!r} routing"
                )
        return ShardingSpec(
            routing=AlgebraicRouting(
                strategy=strategy,
                partition=partition,
                routing_dim=self.routing_dim,
            )
        )


# ============================================================
# ShardingSpec — Algebraic Partitioning Description
# ============================================================


def _ravel_multi_index(coords, sizes):
    """Pure-python ravel_multi_index (row-major) in O(ndim) Horner's rule."""
    result = 0
    for c, s in zip(coords, sizes, strict=True):
        result = result * s + c
    return result


class ShardingSpec(FluxwayBaseSchema):
    """Logical partitioning description for routing strategy."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    routing: AlgebraicRouting | ReferentialRouting

    def __init__(self, routing: AlgebraicRouting | ReferentialRouting, **kwargs: Any):
        super().__init__(routing=routing, **kwargs)

    @property
    def strategy(self) -> PartitionStrategy:
        if isinstance(self.routing, AlgebraicRouting):
            return self.routing.strategy

        raise RuntimeError(
            f"Sharding strategy accessed on unresolved referential routing: {self.routing.path} (TUUID {self.routing.logical_tensor_id}). "
            "Referential sharding (mirror/follow) MUST be resolved against its source producer before use."
        )

    @property
    def partition(self) -> PartitionSpec:
        if isinstance(self.routing, AlgebraicRouting):
            return self.routing.partition

        raise RuntimeError(
            f"Partition spec accessed on unresolved referential routing: {self.routing.path} (TUUID {self.routing.logical_tensor_id})"
        )

    @property
    def routing_dim(self) -> int | tuple[int, ...]:
        if isinstance(self.routing, AlgebraicRouting):
            return self.routing.routing_dim

        raise RuntimeError(
            f"Routing dim accessed on unresolved referential routing: {self.routing.path} (TUUID {self.routing.logical_tensor_id})"
        )

    @property
    def index_descriptor(self) -> IndexDescriptor | None:
        if isinstance(self.routing, AlgebraicRouting):
            return self.routing.index_descriptor
        return None

    def bind(self, mesh: DeviceMesh) -> PhysicalLayout:
        """Bind this logical routing to a physical mesh to create a layout."""
        return PhysicalLayout(spec=self, mesh=mesh)

    @property
    def is_referential(self) -> bool:
        """Returns True if this is a referential (Mirror/Follow) routing."""
        return self.routing.is_referential

    @property
    def is_dynamic(self) -> bool:
        """Returns True if the routing is value-based (Algebraic DYNAMIC)."""
        return self.routing.is_dynamic

    @property
    def partitions(self):
        """Returns the partition specification dictionary."""
        return self.partition.partitions

    @property
    def is_content_addressable(self) -> bool:
        """Alias for is_dynamic."""
        return self.is_dynamic

    @property
    def is_static(self) -> bool:
        """Returns True if the routing is rank-based (Algebraic STATIC)."""
        return self.routing.is_static

    def resolved(
        self,
        resolver_fn: Callable[[str], int | None],
        *,
        required: bool = True,
    ) -> ShardingSpec:
        if not isinstance(self.routing, ReferentialRouting):
            return self
        routing = self.routing.resolved(resolver_fn, required=required)
        if routing is self.routing:
            return self
        return self.model_copy(update={"routing": routing})

    # ---- Factory Methods ----

    @staticmethod
    def chunk(partition: PartitionSpec) -> ShardingSpec:
        return ShardingSpec(
            routing=AlgebraicRouting(strategy=_CHUNK, partition=partition)
        )

    @staticmethod
    def cyclic(partition: PartitionSpec) -> ShardingSpec:
        return ShardingSpec(
            routing=AlgebraicRouting(strategy=_CYCLIC, partition=partition)
        )

    @staticmethod
    def index(partition: PartitionSpec, routing_dim: int = 0) -> ShardingSpec:
        """Dynamic: routing based on explicit array/tuple indices. Default to chunking."""
        return ShardingSpec(
            routing=AlgebraicRouting(
                strategy=_INDEXED_CHUNK, partition=partition, routing_dim=routing_dim
            )
        )

    @staticmethod
    def hash(partition: PartitionSpec, routing_dim: int = 0) -> ShardingSpec:
        """Dynamic: routing based on element values directly. Uses modulo hashing."""
        return ShardingSpec(
            routing=AlgebraicRouting(
                strategy=_INDEXED_MODULO, partition=partition, routing_dim=routing_dim
            )
        )

    @staticmethod
    def greedy(partition: PartitionSpec, routing_dim: int = 0) -> ShardingSpec:
        return ShardingSpec(
            routing=AlgebraicRouting(
                strategy=_GREEDY, partition=partition, routing_dim=routing_dim
            )
        )

    @staticmethod
    def follow(
        reference_path: str, dim_map: dict[int, int] | None = None
    ) -> ShardingSpec:
        if not isinstance(reference_path, str):
            raise TypeError(
                f"ShardingSpec.follow() expects a string path (e.g., 'train_step.embedding.weight'), "
                f"but received {type(reference_path).__name__}. "
                f"If you want to copy an existing layout's strategy, use ShardingSpec.chunk(layout.routing.partition) "
                f"and bind it to the same mesh explicitly."
            )
        return ShardingSpec(
            routing=ReferentialRouting(path=reference_path, dim_map=dim_map or {0: 0})
        )

    @staticmethod
    def derive_from(
        reference_layout: PhysicalLayout,
        reference_data_shape: tuple[int, ...] | None = None,
        reference_index_desc: Any = None,
        follow_dim: int = 0,
    ) -> ShardingSpec:
        """One-liner for routing_indices distribution. Follows the same strategy but for a different tensor."""
        del reference_data_shape
        return ShardingSpec(
            routing=AlgebraicRouting(
                strategy=reference_layout.spec.strategy,
                partition=reference_layout.spec.partition,
                index_descriptor=reference_index_desc,
                routing_dim=follow_dim,
            )
        )

    def __repr__(self) -> str:
        if isinstance(self.routing, AlgebraicRouting):
            return f"ShardingSpec(algebraic, strategy={self.strategy.name}, partition={self.partition!r})"
        return f"ShardingSpec(referential, path={self.routing.path}, logical_tensor_id={self.routing.logical_tensor_id})"


class PhysicalLayout(FluxwayBaseSchema):
    """Algebraic partitioning bound to a physical Mesh."""

    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    spec: ShardingSpec
    mesh: DeviceMesh

    replica_axes: tuple[str, ...] | None = Field(default=None)
    replica_size: int = Field(default=1)

    global_shape: tuple[int, ...] | None = Field(default=None)

    @property
    def partitions(self) -> dict[int, tuple[str, ...]]:
        return self.spec.partitions

    @property
    def is_content_addressable(self) -> bool:
        return self.spec.is_content_addressable

    @property
    def is_referential(self) -> bool:
        return self.spec.is_referential

    @property
    def is_static(self) -> bool:
        return self.spec.is_static

    @property
    def routing(self) -> AlgebraicRouting | ReferentialRouting:
        return self.spec.routing

    @property
    def strategy(self) -> PartitionStrategy:
        return self.spec.strategy

    @property
    def routing_dim(self) -> int | tuple[int, ...]:
        return self.spec.routing_dim

    @property
    def index_descriptor(self) -> IndexDescriptor | None:
        return self.spec.index_descriptor

    @model_validator(mode="before")
    @classmethod
    def _compute_replica_info(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        spec = value.get("spec")
        mesh = value.get("mesh")
        if not isinstance(spec, ShardingSpec) or not isinstance(mesh, DeviceMesh):
            return value
        if spec.is_referential:
            return value
        used = set()
        for axes in spec.partitions.values():
            used.update(ax for ax in axes if ax in mesh.axis_map)

        repl = [ax for ax in mesh.axis_names if ax not in used]
        if not repl:
            return value
        size = 1
        for ax in repl:
            size *= mesh.size_map[ax]
        return {**value, "replica_axes": tuple(repl), "replica_size": size}

    def shard_size(self, dim: int) -> int:
        """Returns the effective size of the sub-mesh assigned to a given dimension."""
        if not self.spec.partitions or dim not in self.spec.partitions:
            return 1
        result = 1
        for ax in self.spec.partitions[dim]:
            ax_size = self.mesh.size_map.get(ax)
            if ax_size is not None:
                result *= ax_size
        return result

    def get_shard_rank(self, physical_rank: int, dim: int) -> int:
        """Projects a physical mesh rank down to the logical 1D rank for a given dimension."""
        coords = self.mesh.get_coordinate(physical_rank)
        if not self.spec.partitions or dim not in self.spec.partitions:
            return 0
        sub_coords = []
        sub_sizes = []
        for ax in self.spec.partitions[dim]:
            axis_idx = self.mesh.axis_map.get(ax)
            if axis_idx is not None:
                sub_coords.append(coords[axis_idx])
                sub_sizes.append(self.mesh.shape[axis_idx])
        if not sub_sizes:
            return 0
        return _ravel_multi_index(sub_coords, sub_sizes)

    def get_shard_shape(
        self,
        rank: int,
        data_shape: tuple[int, ...],
        index_desc: IndexDescriptor | None = None,
    ) -> tuple[int, ...]:
        """Returns the shape of the local shard for a given rank."""
        return tuple(
            self.shard_extent(rank, dim, data_shape, index_desc)
            for dim in range(len(data_shape))
        )

    def shard_extent(
        self,
        rank: int,
        dim: int,
        data_shape: tuple[int, ...],
        index_desc: IndexDescriptor | None = None,
    ) -> int:
        if dim < 0 or dim >= len(data_shape):
            raise ValueError(f"dim={dim} out of bounds for data_shape={data_shape}.")
        dim_size = data_shape[dim]
        world_size = self.shard_size(dim)
        if world_size == 1 or dim not in self.spec.partitions:
            return dim_size
        if self.spec.is_static:
            return self.spec.strategy.shard_extent(
                self.get_shard_rank(rank, dim), world_size, dim_size
            )
        indices = self.get_shard_indices(rank, dim, dim_size, index_desc)
        return get_backend().shape(indices[indices != -1])[0]

    def get_shard_bounds(
        self,
        rank: int,
        dim: int,
        data_shape: tuple[int, ...],
        index_desc: IndexDescriptor | None = None,
    ) -> tuple[int, int]:
        """Returns the contiguous (start, end) index bounds for a given dimension and rank."""
        if dim < 0:
            raise ValueError(f"dim must be non-negative; got {dim}.")
        world_size = self.shard_size(dim)
        dim_size = data_shape[dim] if data_shape and dim < len(data_shape) else 0

        if (
            world_size == 1
            or not self.spec.partitions
            or dim not in self.spec.partitions
        ):
            return 0, dim_size

        effective_rank = self.get_shard_rank(rank, dim)
        return self.spec.strategy.shard_bounds(effective_rank, world_size, dim_size)

    def project_global_to_local(
        self,
        rank: int,
        dim: int,
        global_indices: Any,
        data_shape: tuple[int, ...],
    ) -> LocalSlotProjection:
        if dim < 0 or dim >= len(data_shape):
            raise ValueError(
                f"routing dim={dim} out of bounds for global_shape={data_shape}."
            )
        dim_size = data_shape[dim]
        backend = get_backend()
        _validate_global_coordinates(
            global_indices, dim=dim, dim_size=dim_size, backend=backend
        )
        world_size = self.shard_size(dim)
        if (
            world_size == 1
            or not self.spec.partitions
            or dim not in self.spec.partitions
        ):
            return LocalSlotProjection(
                owned_mask=global_indices >= 0,
                local_slots=_local_slots(global_indices, dim_size, backend),
                shard_extent=dim_size,
            )
        effective_rank = self.get_shard_rank(rank, dim)
        return self.spec.strategy.project_global_to_local(
            global_indices,
            effective_rank,
            world_size,
            dim_size,
            _validated=True,
        )

    def get_shard_indices(
        self,
        rank: int,
        dim: int,
        dim_size: int | None = None,
        index_desc: IndexDescriptor | None = None,
    ) -> Any:
        """Returns the global indices held by this rank along a specific dimension."""
        backend = get_backend()
        effective_rank = self.get_shard_rank(rank, dim)
        world_size = self.shard_size(dim)

        target_dev = (
            backend.device_of(index_desc.indices)
            if isinstance(index_desc, ExplicitIndex)
            else None
        )

        # Standard full replication or not partitioned on this dim
        if (
            world_size == 1
            or not self.spec.partitions
            or dim not in self.spec.partitions
        ):
            if dim_size is None or dim_size < 0:
                raise ValueError(
                    f"dim_size must be provided and >= 0 for unpartitioned dimension {dim}."
                )
            return backend.arange(0, dim_size, dtype=backend.int32(), device=target_dev)

        fn = self.spec.strategy
        if isinstance(fn, ChunkPartition):
            if dim_size is None or dim_size < 0:
                raise ValueError(
                    f"dim_size must be provided and >= 0 for chunk partitioned dimension {dim}."
                )
            start, end = chunk_bounds(effective_rank, world_size, dim_size)
            if start >= end:
                return backend.arange(0, 0, dtype=backend.int32(), device=target_dev)
            return backend.arange(start, end, dtype=backend.int32(), device=target_dev)

        elif isinstance(fn, CyclicPartition):
            if dim_size is None or dim_size < 0:
                raise ValueError(
                    f"dim_size must be provided and >= 0 for cyclic partitioned dimension {dim}."
                )
            return backend.arange(
                effective_rank,
                dim_size,
                step=world_size,
                dtype=backend.int32(),
                device=target_dev,
            )

        # Fallback: materialize and filter
        if dim_size is None or dim_size < 0:
            if self.spec.is_content_addressable:
                return backend.zeros((0,), dtype=backend.int32(), device=target_dev)
            else:
                raise ValueError(
                    f"dim_size must be provided and >= 0 for static sharding fallback dimension {dim}."
                )

        indices = backend.arange(0, dim_size, dtype=backend.int32(), device=target_dev)
        if index_desc is None and not self.spec.is_content_addressable:
            index_desc = ContinuousIndex.chunk(0, dim_size)

        target_ranks = fn(indices, dim_size, world_size, index_desc=index_desc)
        mask = target_ranks == effective_rank
        return backend.nonzero_1d(mask, static_size=dim_size, fill_value=-1)

    def infer_global_shape(self, local_shape: tuple[int, ...]) -> tuple[int, ...]:
        if self.spec.is_dynamic or not local_shape:
            return local_shape

        inferred = list(local_shape)

        for dim, axes in self.spec.partitions.items():
            if dim < 0 or dim >= len(inferred):
                raise ValueError(
                    f"Partitioned dimension {dim} is out of bounds for local_shape={local_shape}."
                )
            multiplier = 1
            for ax in axes:
                ax_idx = self.mesh.axis_map[ax]
                multiplier *= self.mesh.shape[ax_idx]
            inferred[dim] *= multiplier

        return tuple(inferred)

    def supports_contiguous_target_slice(self, source_layout: PhysicalLayout) -> bool:
        """Return True when canonical dim-0 ChunkPartition direct-slice placement applies."""
        return (
            self.spec.is_static
            and source_layout.spec.is_static
            and isinstance(source_layout.spec.strategy, ChunkPartition)
            and isinstance(self.spec.strategy, ChunkPartition)
            and set(source_layout.partitions.keys()) == {0}
            and set(self.partitions.keys()) == {0}
            and source_layout.replica_size == 1
        )

    def resolve_contiguous_target_slice(
        self,
        source_layout: PhysicalLayout,
        sender_rank: int,
        consumer_rank: int,
        global_shape: tuple[int, ...] | None,
        dim: int = 0,
    ) -> ContiguousTargetSlice | None:
        """Compute canonical contiguous target-buffer slice for static ChunkPartition M:N."""
        if (
            dim != 0
            or global_shape is None
            or not global_shape
            or any(type(d) is not int or d < 0 for d in global_shape)
            or global_shape[0] <= 0
        ):
            return None
        if not self.supports_contiguous_target_slice(source_layout):
            return None

        dim_size = global_shape[0]
        s_logic = source_layout.get_shard_rank(sender_rank, 0)
        s_world = source_layout.shard_size(0)
        d_logic = self.get_shard_rank(consumer_rank, 0)
        d_world = self.shard_size(0)

        s_start, s_end = chunk_bounds(s_logic, s_world, dim_size)
        d_start, d_end = chunk_bounds(d_logic, d_world, dim_size)
        ov_start = max(s_start, d_start)
        ov_end = min(s_end, d_end)
        if ov_start >= ov_end:
            return None

        tail = global_shape[1:]
        target_extent = d_end - d_start
        return ContiguousTargetSlice(
            dim=0,
            local_start=ov_start - d_start,
            local_end=ov_end - d_start,
            target_extent=target_extent,
            target_shape=(target_extent, *tail),
            slice_shape=(ov_end - ov_start, *tail),
        )

    @staticmethod
    def _resolve_known_dim_size(
        first_shape: tuple[int, ...] | None,
        second_shape: tuple[int, ...] | None,
        dim: int,
    ) -> int:
        for shape in (first_shape, second_shape):
            if (
                shape is not None
                and 0 <= dim < len(shape)
                and type(shape[dim]) is int
                and shape[dim] > 0
            ):
                return shape[dim]
        return 0

    @property
    def primary_routing_dim(self) -> int:
        dim = self.routing_dim
        return dim[0] if isinstance(dim, tuple) else dim

    def replica_targets(self, source_rank: int, target_world: int) -> range:
        source_world = self.mesh.size
        start = (source_rank * target_world + source_world - 1) // source_world
        end = ((source_rank + 1) * target_world + source_world - 1) // source_world
        return range(start, end)

    def _resolve_peer_ranks(
        self,
        target_layout: PhysicalLayout,
        *,
        fixed_rank: int,
        dim: int,
        dim_size: int | None,
        resolve_producers: bool,
    ) -> list[int]:
        source_world = self.mesh.size
        target_world = target_layout.mesh.size
        peer_world = source_world if resolve_producers else target_world

        if not (self.spec.is_static and target_layout.spec.is_static):
            return list(range(peer_world))

        if not self.spec.partitions or (
            dim not in self.spec.partitions and dim not in target_layout.spec.partitions
        ):
            if resolve_producers:
                return [(fixed_rank * source_world) // target_world]
            return list(self.replica_targets(fixed_rank, target_world))

        s_strategy = self.spec.strategy
        d_strategy = target_layout.spec.strategy
        s_world_size = self.shard_size(dim)
        d_world_size = target_layout.shard_size(dim)
        effective_dim_size = (
            dim_size
            if dim_size is not None
            else self._resolve_known_dim_size(
                self.global_shape, target_layout.global_shape, dim
            )
        )

        if resolve_producers:
            d_logic = target_layout.get_shard_rank(fixed_rank, dim)
            return [
                sr
                for sr in range(source_world)
                if s_strategy.intersects(
                    self.get_shard_rank(sr, dim),
                    s_world_size,
                    d_logic,
                    d_world_size,
                    effective_dim_size,
                    d_strategy,
                )
            ]

        s_logic = self.get_shard_rank(fixed_rank, dim)
        return [
            tr
            for tr in range(target_world)
            if s_strategy.intersects(
                s_logic,
                s_world_size,
                target_layout.get_shard_rank(tr, dim),
                d_world_size,
                effective_dim_size,
                d_strategy,
            )
        ]

    def resolve_producers(
        self,
        target_layout: PhysicalLayout,
        target_rank: int,
        dim: int = 0,
        *,
        dim_size: int | None = None,
    ) -> list[int]:
        """
        Determine which source ranks produce data that overlaps with target_rank's shard.
        Based on the Unified Mathematical Model: S_src(r_s) INTERSECT S_dst(r_d) != EMPTY
        """
        return self._resolve_peer_ranks(
            target_layout,
            fixed_rank=target_rank,
            dim=dim,
            dim_size=dim_size,
            resolve_producers=True,
        )

    def resolve_consumers(
        self,
        target_layout: PhysicalLayout,
        source_rank: int,
        dim: int = 0,
        *,
        dim_size: int | None = None,
    ) -> list[int]:
        """
        Determine which target ranks consume data produced by source_rank's shard.
        """
        return self._resolve_peer_ranks(
            target_layout,
            fixed_rank=source_rank,
            dim=dim,
            dim_size=dim_size,
            resolve_producers=False,
        )

    def __hash__(self):
        return hash(
            (
                self.spec,
                self.mesh,
                self.replica_axes,
                self.replica_size,
                self.global_shape,
            )
        )

    def __eq__(self, other):
        if not isinstance(other, PhysicalLayout):
            return False
        return (
            self.spec == other.spec
            and self.mesh == other.mesh
            and self.replica_axes == other.replica_axes
            and self.replica_size == other.replica_size
            and self.global_shape == other.global_shape
        )

    def __repr__(self) -> str:
        return f"PhysicalLayout(routing={self.routing!r}, mesh={self.mesh.shape}, replica_size={self.replica_size})"


# ============================================================
# IndicesSpec — strict sum type for per-axis index descriptions
# ============================================================
#
# A `RoutingAxis.indices` is ALWAYS an `IndicesSpec` instance. Under no
# circumstances should it be `None` or a bare runtime tensor.  Three
# concrete shapes:
#
#   - `LiteralIndices(values, length, valid_length=None)`: a materialised
#     1-D tensor.  `values` is excluded from eq/hash so the spec stays
#     usable as a jax.jit static argument — the runtime tensor flows
#     through the dynamic leg of `(domain_static, indices_dyn)`.
#
#   - `RangeIndices(start, length, stride, valid_length=None)`: a closed
#     form arithmetic progression `{start + k*stride : 0 <= k < length}`.
#     Constructed only via the explicit factories `contiguous()` /
#     `cyclic()` / `strided()` (no bare constructor at the call sites).
#
#   - `IdentityIndices(length, valid_length=None)`: equivalent to
#     `RangeIndices.contiguous(0, length)`, but cheaper to inspect.
#
# `valid_length`, when not `None`, marks the first N entries as the only
# valid ones (the rest are sentinel padding produced by L1 capacity
# bucketing).  When `None` the entire `length` is valid.
#
# This sum type unifies sentinel handling between the materialised path
# (sentinels are `-1` rows in the tensor) and the symbolic path (sentinels
# are the tail rows beyond `valid_length`).


@dataclass(frozen=True)
class IndicesSpec:
    """Abstract base for per-axis index descriptions.

    Subclasses must expose a `length: int` field — the static logical
    length of the index sequence (== `len(sort_indices)` contribution
    along this axis).  Subclasses may carry an optional `valid_length:
    int | None`; when set, only the first `valid_length` entries are
    real and the rest are sentinel padding.
    """

    length: int
    valid_length: int | None


@dataclass(frozen=True)
class LiteralIndices(IndicesSpec):
    """Materialised 1-D index tensor.

    `values` is the runtime tensor of shape `(length,)`.  It is excluded
    from eq/hash so this dataclass remains hashable and usable as a
    jax.jit static argument; the tensor flows through the dynamic leg of
    the planner call.
    """

    length: int
    values: Any = field(compare=False, hash=False, repr=False)
    valid_length: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.length < 0:
            raise ValueError(f"LiteralIndices.length must be >= 0; got {self.length}")
        if self.valid_length is not None and not (
            0 <= self.valid_length <= self.length
        ):
            raise ValueError(
                f"LiteralIndices.valid_length out of range: "
                f"valid_length={self.valid_length}, length={self.length}"
            )


@dataclass(frozen=True)
class RangeIndices(IndicesSpec):
    """Closed-form arithmetic progression `{start + k*stride}`.

    Construct via the explicit factories below — never call the bare
    constructor at user code sites.  Three modes are recognised:

      - `contiguous(start, length)` -> `stride = 1`
      - `cyclic(start, length, num_workers)` -> `stride = num_workers`
      - `strided(start, length, stride)` -> generic
    """

    start: int
    length: int
    stride: int = 1
    valid_length: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.length < 0:
            raise ValueError(f"RangeIndices.length must be >= 0; got {self.length}")
        if self.stride == 0:
            raise ValueError("RangeIndices.stride must be non-zero")
        if self.valid_length is not None and not (
            0 <= self.valid_length <= self.length
        ):
            raise ValueError(
                f"RangeIndices.valid_length out of range: "
                f"valid_length={self.valid_length}, length={self.length}"
            )

    @classmethod
    def contiguous(
        cls, start: int, length: int, valid_length: int | None = None
    ) -> RangeIndices:
        """Standard chunk source: rank `r` holds `[r*chunk, r*chunk+length)`."""
        return cls(start=start, length=length, stride=1, valid_length=valid_length)

    @classmethod
    def cyclic(
        cls,
        start: int,
        length: int,
        num_workers: int,
        valid_length: int | None = None,
    ) -> RangeIndices:
        """Cyclic source: rank `r` holds `{r, r+W, r+2W, ...}` of `length` items."""
        if num_workers <= 0:
            raise ValueError(
                f"RangeIndices.cyclic.num_workers must be > 0; got {num_workers}"
            )
        return cls(
            start=start,
            length=length,
            stride=num_workers,
            valid_length=valid_length,
        )

    @classmethod
    def strided(
        cls,
        start: int,
        length: int,
        stride: int,
        valid_length: int | None = None,
    ) -> RangeIndices:
        """Generic strided range — used by tests covering degenerate cases."""
        return cls(
            start=start,
            length=length,
            stride=stride,
            valid_length=valid_length,
        )


@dataclass(frozen=True)
class IdentityIndices(IndicesSpec):
    """Anonymous identity over `[0, length)`.

    Equivalent to `RangeIndices.contiguous(0, length)` but cheaper to
    construct and pattern-match.
    """

    length: int
    valid_length: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.length < 0:
            raise ValueError(f"IdentityIndices.length must be >= 0; got {self.length}")
        if self.valid_length is not None and not (
            0 <= self.valid_length <= self.length
        ):
            raise ValueError(
                f"IdentityIndices.valid_length out of range: "
                f"valid_length={self.valid_length}, length={self.length}"
            )


# Patch L: ConstantIndices — degenerate single-valued axis.
#
# Used when src is partitioned on an *auxiliary* routed dst dim under
# isomorphic chunk geometry: every local entity (row) on this rank shares
# the same dim sub-rank, so the per-axis routing decision collapses to a
# constant.  The planner pattern-matches this and avoids materialising a
# `length`-sized array of repeated values; the `(1,)` rank tensor flows
# through XLA broadcast naturally to align with the primary axis length.
#
# Construction contract:
#   - `value`: the GLOBAL routing key (single int in `[0, dim_size)`).
#   - `length`: the placeholder length.  When set to ``-1`` (the default
#     produced by ``derive_src_side_view``), ``_build_routing_domain``
#     finalises it to the primary axis length so all axes share the same
#     zip-mode entity count before reaching the planner.
@dataclass(frozen=True)
class ConstantIndices(IndicesSpec):
    """Single-valued axis: every entity holds the same routing key.

    The `value` is the GLOBAL coordinate that the per-axis strategy maps
    to a `sub_rank`.  `length` is the logical entity count along this
    axis (== primary axis length under zip semantics).  Use
    `length=-1` to defer length finalisation until
    `_build_routing_domain` learns the primary axis length.
    """

    value: int
    length: int = field(default=-1, kw_only=True)
    valid_length: int | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.length < -1:
            raise ValueError(
                f"ConstantIndices.length must be >= 0 (or -1 placeholder); "
                f"got {self.length}"
            )
        if self.valid_length is not None and (
            self.length < 0 or not (0 <= self.valid_length <= self.length)
        ):
            raise ValueError(
                f"ConstantIndices.valid_length out of range: "
                f"valid_length={self.valid_length}, length={self.length}"
            )


# ============================================================
# RoutingDomain — Decoupled Routing Abstraction (L2 contract)
# ============================================================
#
# RoutingDomain is the *only* object the planner (L2) sees. It carries the
# 1-D routing space (a Cartesian product of independent RoutingAxes) and the
# DeviceMesh, but is structurally incapable of leaking tensor data shape
# (e.g. embedding dim D) into the routing math. The historical bug where
# `sort_indices.len = N × D` is eliminated at the API layer.
#
# Hashability rules (so RoutingDomain can be passed via jax.jit static_argnums):
#   - RoutingAxis / ReplicaSpec / RoutingDomain are frozen dataclasses, hashable
#     by virtue of all *static* fields being hashable.
#   - `RoutingAxis.indices` is an `IndicesSpec` instance.  For
#     `RangeIndices` / `IdentityIndices` the spec is fully hashable.  For
#     `LiteralIndices` the runtime `values` tensor is excluded from eq/hash
#     so the spec stays hashable; the tensor flows through the dynamic leg
#     of `(domain_static, indices_dyn)` at the jit boundary.
#   - PartitionStrategy / IndexDescriptor / DeviceMesh are already frozen and
#     hashable in this codebase; embedding them is safe.


@dataclass(frozen=True)
class RoutingAxis:
    """One independent routing dimension.

    Maps a 1-D `IndicesSpec` of effective length `len(indices)` to a 1-D
    rank tensor of the same length over `num_workers` workers (the product
    of mesh sub-axis sizes).  The strategy is a pure function
    `(indices, dim_size, num_workers, idx_desc) -> ranks` and never sees
    tensor data shape.

    Decoupling rule (axis.size vs len(indices)):
        - ``size`` is the strategy's ``dim_size`` — the GLOBAL routing
          extent (e.g. ``vocab_size`` / ``global_N``).  Used by the
          strategy to compute chunk boundaries, hash buckets, etc.  It
          is a property of the routing domain, NOT a per-rank shape.
        - ``len(indices)`` is the LOCAL per-rank entity count
          (== ``indices.length``).  ``sort_indices`` length along this
          axis equals ``indices.length``.
        These two quantities are orthogonal; conflating them is the
        category error that produced the historical ``N x D`` broadcast
        leak.

    Fields:
        size: routing-domain extent along this axis (strategy dim_size).
        num_workers: product of mesh-axis sizes that this routing axis
            occupies. Cached here so the planner does not need to walk the
            mesh for every call.
        mesh_axes: ordered tuple of mesh axis names this routing axis is
            sharded across. Length 1 for simple DP/MP, >1 for hybrid.
        strategy: 1-D partition function (already frozen pydantic, hashable).
        paradigm: STATIC (rank-based) or DYNAMIC (content-based).
        index_descriptor: optional descriptor for ragged/explicit indices.
        indices: an `IndicesSpec` instance — REQUIRED, never `None`.
            `IdentityIndices(length)` is the only way to express the
            anonymous identity case; bare tensors must be wrapped in
            `LiteralIndices(values, length)` by the caller.
    """

    size: int
    num_workers: int
    mesh_axes: tuple[str, ...]
    strategy: PartitionStrategy
    indices: IndicesSpec = field(default_factory=lambda: IdentityIndices(length=0))
    paradigm: RoutingParadigm = RoutingParadigm.STATIC
    index_descriptor: IndexDescriptor | None = None

    def __post_init__(self):
        if not isinstance(self.indices, IndicesSpec):
            raise TypeError(
                f"RoutingAxis.indices must be an IndicesSpec instance "
                f"(use IdentityIndices/RangeIndices/LiteralIndices); got "
                f"{type(self.indices).__name__}"
            )


@dataclass(frozen=True)
class ReplicaSpec:
    """Replication group living on the dimensions complementary to routing.

    `axes` are mesh-axis names that are *not* consumed by any RoutingAxis.
    `size` is their product. The planner fans the primary destination out to
    every coordinate along these axes (mirror replication).
    """

    axes: tuple[str, ...]
    size: int


@dataclass(frozen=True)
class RoutingDomain:
    """Pure routing space — independent of any tensor's data shape.

    `axes` is a tuple of independent RoutingAxis whose Cartesian product
    forms the full routing domain. `mesh` is the DeviceMesh those axes are
    embedded in. `replica` (optional) describes mirror replication on the
    mesh-axes not covered by any RoutingAxis.

    `combine` controls how multiple axes are combined into the entity
    domain.  "cartesian" (default) gives ``∏ axis.indices.length``
    entities — the planner's general routing engine semantics.  "zip"
    gives ``primary axis length`` entities — required by L1 transport's
    row-binding (``backend.take(data, sort_indices, axes=(0,))``) so the
    sort_indices length matches the row count rather than the inflated
    Cartesian product.

    Invariants enforced by `__post_init__`:
        - All axes' mesh_axes are valid names in mesh.axis_names
        - No mesh axis is consumed twice across different RoutingAxes
        - replica.axes (if present) are disjoint from any axis.mesh_axes
        - replica.size equals the product of replica.axes' mesh shape
        - combine ∈ {"cartesian", "zip"}
    """

    axes: tuple[RoutingAxis, ...]
    mesh: DeviceMesh
    replica: ReplicaSpec | None = None
    combine: str = "cartesian"

    def __post_init__(self):
        if self.combine not in ("cartesian", "zip"):
            raise ValueError(
                f"RoutingDomain.combine must be 'cartesian' or 'zip'; "
                f"got {self.combine!r}"
            )
        seen: set[str] = set()
        mesh_names = tuple(self.mesh.axis_names)
        for ax in self.axes:
            for name in ax.mesh_axes:
                if name not in mesh_names:
                    raise ValueError(
                        f"RoutingAxis references unknown mesh axis {name!r}; "
                        f"available: {mesh_names}"
                    )
                if name in seen:
                    raise ValueError(
                        f"Mesh axis {name!r} is consumed by more than one RoutingAxis"
                    )
                seen.add(name)
            expected = 1
            for name in ax.mesh_axes:
                expected *= self.mesh.shape[mesh_names.index(name)]
            if ax.num_workers != expected:
                raise ValueError(
                    f"RoutingAxis(num_workers={ax.num_workers}) does not match "
                    f"product of mesh shape over {ax.mesh_axes} (={expected})"
                )
        if self.replica is not None:
            for name in self.replica.axes:
                if name not in mesh_names:
                    raise ValueError(
                        f"ReplicaSpec references unknown mesh axis {name!r}"
                    )
                if name in seen:
                    raise ValueError(
                        f"Mesh axis {name!r} cannot be both routed and replicated"
                    )
            expected_rep = 1
            for name in self.replica.axes:
                expected_rep *= self.mesh.shape[mesh_names.index(name)]
            if self.replica.size != expected_rep:
                raise ValueError(
                    f"ReplicaSpec(size={self.replica.size}) does not match "
                    f"product of mesh shape over {self.replica.axes} (={expected_rep})"
                )

    @property
    def domain_size(self) -> int:
        """Length of the flat routing domain (product over all axes' size)."""
        n = 1
        for ax in self.axes:
            n *= ax.size
        return n

    @property
    def replica_size(self) -> int:
        return self.replica.size if self.replica is not None else 1

    @staticmethod
    def from_layout(
        target: PhysicalLayout,
        axis_sizes: tuple[int, ...],
        axis_indices: tuple[IndicesSpec, ...],
        combine: str = "cartesian",
    ) -> RoutingDomain:
        """Derive a RoutingDomain from a target PhysicalLayout.

        This is the *single* place that reads `target.partitions` /
        `target.replica_axes` / `target.replica_size`, sealing the
        data-shape boundary so the planner never sees tensor dims.

        Args:
            target: destination PhysicalLayout produced by the sharding API.
            axis_sizes: tuple of `size` per RoutingAxis, in the same order as
                `sorted(target.partitions.keys())`.  This is the strategy's
                ``dim_size`` (the GLOBAL routing extent), independent of
                the per-rank `axis_indices` length.
            axis_indices: tuple of `IndicesSpec` instances, one per
                RoutingAxis, in the same order.  STRICT TYPING: bare
                tensors / `None` are rejected.  Use
                `IdentityIndices(length)` for the anonymous identity case,
                `LiteralIndices(values=tensor, length=N)` for materialised
                tensors, or `RangeIndices.contiguous/cyclic/strided(...)`
                for closed-form ranges.

        Returns:
            A RoutingDomain whose Cartesian product equals the routed portion
            of the target layout, with replica axes captured separately.

        Raises:
            TypeError: any element of `axis_indices` is not an `IndicesSpec`.
            ValueError: target has no algebraic routing partitions, or
                len(axis_sizes) / len(axis_indices) is inconsistent with
                target.partitions.
        """
        for i, idx in enumerate(axis_indices):
            if not isinstance(idx, IndicesSpec):
                raise TypeError(
                    f"RoutingDomain.from_layout: axis_indices[{i}] must be an "
                    f"IndicesSpec instance (use IdentityIndices / RangeIndices / "
                    f"LiteralIndices); got {type(idx).__name__}.  Bare tensors "
                    f"and None are not accepted (strict typing contract)."
                )
        routing = target.routing
        if not isinstance(routing, AlgebraicRouting):
            raise ValueError(
                f"RoutingDomain.from_layout requires AlgebraicRouting; got "
                f"{type(routing).__name__}"
            )
        partitions = target.partitions
        if not partitions:
            raise ValueError(
                "RoutingDomain.from_layout requires at least one routed dim; "
                "target has empty partitions (full replication should not enter L2)"
            )
        ordered_dims = sorted(partitions.keys())
        if len(axis_sizes) != len(ordered_dims) or len(axis_indices) != len(
            ordered_dims
        ):
            raise ValueError(
                f"axis_sizes/axis_indices length ({len(axis_sizes)}/{len(axis_indices)}) "
                f"does not match number of routed dims ({len(ordered_dims)})"
            )
        mesh = target.mesh
        mesh_names = tuple(mesh.axis_names)
        axes_list: list[RoutingAxis] = []
        for size, idx, dim in zip(axis_sizes, axis_indices, ordered_dims, strict=True):
            mesh_axes = tuple(partitions[dim])
            num_workers = 1
            for name in mesh_axes:
                num_workers *= mesh.shape[mesh_names.index(name)]
            axes_list.append(
                RoutingAxis(
                    size=size,
                    num_workers=num_workers,
                    mesh_axes=mesh_axes,
                    strategy=routing.strategy,
                    paradigm=routing.strategy.routing_paradigm,
                    index_descriptor=routing.index_descriptor,
                    indices=idx,
                )
            )
        replica: ReplicaSpec | None = None
        if target.replica_axes:
            replica = ReplicaSpec(
                axes=tuple(target.replica_axes),
                size=target.replica_size,
            )
        return RoutingDomain(
            axes=tuple(axes_list), mesh=mesh, replica=replica, combine=combine
        )


AlgebraicRouting.model_rebuild()
