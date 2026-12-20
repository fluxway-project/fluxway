"""Receiver-side direct-placement sinks (Layer 2, flat polymorphic OCP/SSOT)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
import threading
from typing import Any, ClassVar, TYPE_CHECKING

import numpy as np

from fluxway.common.tensor.backend import get_backend
from fluxway.common.tensor.dlpack import is_gpu_payload
from fluxway.common.tensor.dtype import DTypeRegistry, DTypeSpec
from fluxway.common.tensor.index_descriptor import IndexDescriptor
from fluxway.common.tensor.sharding import ContiguousTargetSlice, PhysicalLayout
from fluxway.common.tensor.transport_tensor import SymmetryReceipt, TransportTensor
from fluxway.rpc.contracts import ReservedTargetSlice
from fluxway.rpc.primitives import known_payload_nbytes
from fluxway.spmd_runtime.worker.assembly.buffer_domain import (
    all_true,
    allocate_mutable_buffer,
    any_true,
    as_torch_view_zero_copy,
    copy_into_slice,
    finalize_mutable_buffer_to_backend,
    has_duplicate_slots,
    nonzero_1d_indices,
    to_domain_int64,
    to_matching_tensor,
)
from fluxway.spmd_runtime.worker.assembly.shard_ops import (
    AssemblyMetadataConsensus,
    describe_shard_flow_for_error,
    extract_origin_descriptor,
    normalize_global_shape,
    slice_leading_valid,
    unwrap_payload,
    validate_layout_global_shape,
)
from fluxway.transport.coherence import (
    LAYOUT_FLAG_NON_CANONICAL_PLACEMENT,
    LAYOUT_FLAG_ORIGIN,
    LAYOUT_FLAG_RAGGED,
)
from fluxway.transport.frame import TensorEntryKind

if TYPE_CHECKING:
    from fluxway.spmd_runtime.worker.assembly.strategies import (
        AssemblyRouteResolver,
        CompiledAssemblePlan,
    )
    from fluxway.spmd_runtime.worker.mailbox.mailbox import TransportShardView

_OFFLOAD_COPY_THRESHOLD_BYTES = 65536


def is_non_canonical_or_ragged(
    meta_state: int, global_shape: tuple[int, ...] | None
) -> bool:
    """SSOT predicate rejecting ragged, non-canonical, or shape-less direct slice placement."""
    return bool(
        (meta_state & LAYOUT_FLAG_RAGGED)
        or (meta_state & LAYOUT_FLAG_NON_CANONICAL_PLACEMENT)
        or global_shape is None
    )


@dataclass(slots=True)
class _PlacedStaticShardRecord:
    sender_id: str
    sender_rank: int
    sender_world_size: int
    target_slice: ContiguousTargetSlice
    meta_state: int
    origin_descriptor: IndexDescriptor | None
    compact_params: tuple[int, ...] | None


class TargetBufferSink(ABC):
    """Closed polymorphic OCP contract for receiver-side direct-placement sinks."""

    supports_pre_receive_reservation: ClassVar[bool] = False
    requires_multi_sender_without_reservation: ClassVar[bool] = False
    rejects_non_canonical_on_create: ClassVar[bool] = False

    __slots__ = (
        "_op_name",
        "_transfer_code",
        "_logical_tuuid",
        "_step",
        "_consumer_rank",
        "_target_layout",
        "_device_str",
        "_backend_name",
        "_global_shape",
        "_dtype_name",
        "_target_buf",
        "_retired",
    )

    def __init__(
        self,
        *,
        op_name: str,
        transfer_code: int,
        logical_tensor_id: int,
        step: int,
        consumer_rank: int,
        target_layout: PhysicalLayout,
        device_str: str,
        backend_name: str,
    ) -> None:
        self._op_name = op_name
        self._transfer_code = transfer_code
        self._logical_tuuid = logical_tensor_id
        self._step = step
        self._consumer_rank = consumer_rank
        self._target_layout = target_layout
        self._device_str = device_str
        self._backend_name = backend_name
        self._global_shape: tuple[int, ...] | None = None
        self._dtype_name: str | None = None
        self._target_buf: Any | None = None
        self._retired = False

    def _format_context(self) -> str:
        return (
            f"op '{self._op_name}' (transfer_code={self._transfer_code}, "
            f"logical_tensor_id={self._logical_tuuid}, rank {self._consumer_rank}, "
            f"step {self._step})"
        )

    @property
    def target_buffer(self) -> Any | None:
        return self._target_buf

    @classmethod
    @abstractmethod
    def from_spec(
        cls,
        spec: Any,
        *,
        step: int,
        consumer_rank: int,
        device_str: str,
        backend_name: str,
    ) -> TargetBufferSink: ...

    @classmethod
    def should_offload_payload(cls, payload: Any) -> bool:
        """Whether absorbing *payload* should run off the asyncio event loop."""
        if is_gpu_payload(payload):
            return True
        nbytes = known_payload_nbytes(payload)
        return nbytes is not None and nbytes >= _OFFLOAD_COPY_THRESHOLD_BYTES

    @classmethod
    def should_fallback_on_non_tensor(cls, tensor_kind: TensorEntryKind) -> bool:
        """Whether receiving a non-TENSOR *tensor_kind* should fall back to mailbox."""
        del tensor_kind
        return True

    @property
    def has_activity(self) -> bool:
        return False

    def reserve_slice(
        self,
        *,
        sender_rank: int,
        payload_segment_index: int,
        global_shape: tuple[int, ...] | None,
        dtype_spec: DTypeSpec,
        payload_shape: tuple[int, ...],
        valid_count: int,
        meta_state: int,
        prefer_torch_tensor: bool = False,
    ) -> ReservedTargetSlice | None:
        del (
            sender_rank,
            payload_segment_index,
            global_shape,
            dtype_spec,
            payload_shape,
            valid_count,
            meta_state,
            prefer_torch_tensor,
        )
        return None

    @abstractmethod
    def absorb_frame_entry(
        self,
        *,
        sender_id: str,
        sender_rank: int,
        sender_world_size: int,
        payloads: list[Any],
        valid_counts: list[int],
        meta_state: int,
        global_shape: tuple[int, ...] | None,
        compact_params: tuple[int, ...] | None,
    ) -> bool:
        """Attempt to absorb one arriving TENSOR frame entry directly into this sink."""

    def drain_to_shard_views(
        self,
    ) -> tuple[tuple[tuple[str, int], TransportShardView], ...]:
        """Release the sink and return any previously absorbed shards for fallback."""
        self.release()
        return ()

    def release_reservation(self, sender_rank: int) -> None:
        """Release a pre-receive reservation if transport receive fails before ingest."""
        del sender_rank

    @abstractmethod
    def matches_plan(self, plan: CompiledAssemblePlan) -> bool: ...

    @abstractmethod
    def finalize_assembled(
        self,
        *,
        backend: Any,
        consensus: AssemblyMetadataConsensus,
        assemble_plan: CompiledAssemblePlan,
        op_manager: AssemblyRouteResolver,
        worker_rank: int,
        step: int,
        shards: dict[Any, list[Any]],
    ) -> TransportTensor: ...

    @abstractmethod
    def finalize(
        self,
        *,
        backend: Any | None = None,
        consensus_global_shape: tuple[int, ...] | None = None,
    ) -> TransportTensor: ...

    @abstractmethod
    def release(self) -> None: ...


class ContiguousSliceSink(TargetBufferSink):
    """Direct target-slice sink for canonical dim-0 static ``ChunkPartition`` M:N."""

    supports_pre_receive_reservation: ClassVar[bool] = True
    requires_multi_sender_without_reservation: ClassVar[bool] = True
    rejects_non_canonical_on_create: ClassVar[bool] = True

    __slots__ = (
        "_lock",
        "_source_layout",
        "_source_logical_rank_fn",
        "_target_extent",
        "_placed_records",
        "_reserved_ranks",
        "_in_flight_ranks",
        "_zero_copy_hits",
        "_direct_copy_hits",
    )

    def __init__(
        self,
        *,
        op_name: str,
        transfer_code: int,
        logical_tensor_id: int,
        step: int,
        consumer_rank: int,
        source_layout: PhysicalLayout,
        target_layout: PhysicalLayout,
        device_str: str,
        backend_name: str,
        source_logical_rank_fn: Callable[[int], int] | None = None,
    ) -> None:
        super().__init__(
            op_name=op_name,
            transfer_code=transfer_code,
            logical_tensor_id=logical_tensor_id,
            step=step,
            consumer_rank=consumer_rank,
            target_layout=target_layout,
            device_str=device_str,
            backend_name=backend_name,
        )
        self._lock = threading.RLock()
        self._source_layout = source_layout
        self._source_logical_rank_fn = source_logical_rank_fn
        self._target_extent: int | None = None
        self._placed_records: dict[int, _PlacedStaticShardRecord] = {}
        self._reserved_ranks: set[int] = set()
        self._in_flight_ranks: set[int] = set()
        self._zero_copy_hits = 0
        self._direct_copy_hits = 0

    @classmethod
    def from_spec(
        cls,
        spec: Any,
        *,
        step: int,
        consumer_rank: int,
        device_str: str,
        backend_name: str,
    ) -> ContiguousSliceSink:
        return cls(
            op_name=spec.op_name,
            transfer_code=spec.transfer_code,
            logical_tensor_id=spec.logical_tensor_id,
            step=step,
            consumer_rank=consumer_rank,
            source_layout=spec.source_layout,
            target_layout=spec.target_layout,
            device_str=device_str,
            backend_name=backend_name,
            source_logical_rank_fn=spec.source_logical_rank_fn,
        )

    def _logical_sender_rank(self, sender_rank: int) -> int:
        if self._source_logical_rank_fn is not None:
            return self._source_logical_rank_fn(sender_rank)
        return sender_rank

    @property
    def has_activity(self) -> bool:
        with self._lock:
            return bool(
                self._placed_records or self._reserved_ranks or self._in_flight_ranks
            )

    @property
    def zero_copy_hits(self) -> int:
        return self._zero_copy_hits

    @property
    def direct_copy_hits(self) -> int:
        return self._direct_copy_hits

    def release_reservation(self, sender_rank: int) -> None:
        with self._lock:
            self._reserved_ranks.discard(sender_rank)

    def _ensure_buffer_locked(
        self,
        *,
        target_slice: ContiguousTargetSlice,
        global_shape: tuple[int, ...],
        dtype_spec: DTypeSpec,
    ) -> Any:
        if self._target_buf is None:
            self._global_shape = global_shape
            self._dtype_name = dtype_spec.name
            self._target_extent = target_slice.target_extent
            self._target_buf = allocate_mutable_buffer(
                target_slice.target_shape,
                dtype_spec,
                zero_init=False,
                device_str=self._device_str,
                backend_name=self._backend_name,
            )
        return self._target_buf

    def reserve_slice(
        self,
        *,
        sender_rank: int,
        payload_segment_index: int,
        global_shape: tuple[int, ...] | None,
        dtype_spec: DTypeSpec,
        payload_shape: tuple[int, ...],
        valid_count: int,
        meta_state: int,
        prefer_torch_tensor: bool = False,
    ) -> ReservedTargetSlice | None:
        """Thread-safe pre-receive target slice reservation for Axon RNDV / Ray RDT NIXL."""
        if is_non_canonical_or_ragged(meta_state, global_shape):
            return None
        assert global_shape is not None

        if prefer_torch_tensor and dtype_spec.torch_attr is None:
            return None

        target_slice = self._target_layout.resolve_contiguous_target_slice(
            self._source_layout,
            self._logical_sender_rank(sender_rank),
            self._consumer_rank,
            global_shape,
        )
        if target_slice is None or (
            valid_count != target_slice.length
            or payload_shape != target_slice.slice_shape
        ):
            return None

        with self._lock:
            if (
                self._retired
                or sender_rank in self._placed_records
                or sender_rank in self._reserved_ranks
                or sender_rank in self._in_flight_ranks
            ):
                return None
            if self._global_shape is not None and self._global_shape != global_shape:
                return None
            if self._dtype_name is not None and self._dtype_name != dtype_spec.name:
                return None

            buf = self._ensure_buffer_locked(
                target_slice=target_slice,
                global_shape=global_shape,
                dtype_spec=dtype_spec,
            )
            slice_view = buf[target_slice.local_start : target_slice.local_end]
            exposed = (
                as_torch_view_zero_copy(slice_view)
                if prefer_torch_tensor
                else slice_view
            )
            if exposed is None:
                return None
            self._reserved_ranks.add(sender_rank)
            return ReservedTargetSlice(
                payload_segment_index=payload_segment_index,
                buffer=exposed,
                storage_owner=buf,
                transfer_code=self._transfer_code,
                step=self._step,
                sender_rank=sender_rank,
            )

    def absorb_frame_entry(
        self,
        *,
        sender_id: str,
        sender_rank: int,
        sender_world_size: int,
        payloads: list[Any],
        valid_counts: list[int],
        meta_state: int,
        global_shape: tuple[int, ...] | None,
        compact_params: tuple[int, ...] | None,
    ) -> bool:
        origin_descriptor = extract_origin_descriptor(
            payloads=payloads,
            valid_counts=valid_counts,
            meta_state=meta_state,
            compact_params=compact_params,
        )
        return self.try_place_slice(
            sender_id=sender_id,
            sender_rank=sender_rank,
            sender_world_size=sender_world_size,
            values_payload=payloads[0],
            valid_count=valid_counts[0],
            meta_state=meta_state,
            global_shape=global_shape,
            origin_descriptor=origin_descriptor,
            compact_params=compact_params,
        )

    def try_place_slice(
        self,
        *,
        sender_id: str,
        sender_rank: int,
        sender_world_size: int,
        values_payload: Any,
        valid_count: int,
        meta_state: int,
        global_shape: tuple[int, ...] | None,
        origin_descriptor: IndexDescriptor | None,
        compact_params: tuple[int, ...] | None,
    ) -> bool:
        """Try to place one arriving shard directly into its canonical target buffer slice."""
        with self._lock:
            if self._retired:
                return False
            if (
                sender_rank in self._placed_records
                or sender_rank in self._in_flight_ranks
            ):
                raise ValueError(
                    f"[Fluxway Protocol Error] Duplicate shard received for "
                    f"{self._format_context()} sender={sender_id}:{sender_rank}."
                )

            if self._global_shape is not None and global_shape != self._global_shape:
                raise ValueError(
                    f"[Fluxway Protocol Error] Conflicting global_shape metadata for "
                    f"{self._format_context()}: {{{self._global_shape}, {global_shape}}}."
                )

            if is_non_canonical_or_ragged(meta_state, global_shape):
                return False
            assert global_shape is not None

            target_slice = self._target_layout.resolve_contiguous_target_slice(
                self._source_layout,
                self._logical_sender_rank(sender_rank),
                self._consumer_rank,
                global_shape,
            )
            if target_slice is None or valid_count != target_slice.length:
                return False

            raw = slice_leading_valid(unwrap_payload(values_payload), valid_count)
            if tuple(int(d) for d in raw.shape) != target_slice.slice_shape:
                return False

            dtype_spec = DTypeRegistry.resolve(raw.dtype)
            if self._dtype_name is not None and self._dtype_name != dtype_spec.name:
                return False

            buf = self._ensure_buffer_locked(
                target_slice=target_slice,
                global_shape=global_shape,
                dtype_spec=dtype_spec,
            )
            dst_slice = buf[target_slice.local_start : target_slice.local_end]
            self._in_flight_ranks.add(sender_rank)

        try:
            was_zero_copy = copy_into_slice(dst_slice, raw)
        except BaseException:
            with self._lock:
                self._in_flight_ranks.discard(sender_rank)
            raise

        with self._lock:
            self._in_flight_ranks.discard(sender_rank)
            self._reserved_ranks.discard(sender_rank)
            if self._retired:
                return False
            if was_zero_copy:
                self._zero_copy_hits += 1
            else:
                self._direct_copy_hits += 1
            self._placed_records[sender_rank] = _PlacedStaticShardRecord(
                sender_id=sender_id,
                sender_rank=sender_rank,
                sender_world_size=sender_world_size,
                target_slice=target_slice,
                meta_state=meta_state,
                origin_descriptor=origin_descriptor,
                compact_params=compact_params,
            )
            return True

    def drain_to_shard_views(
        self,
    ) -> tuple[tuple[tuple[str, int], TransportShardView], ...]:
        """Losslessly export already-placed slices if a later shard is non-canonical."""
        from fluxway.spmd_runtime.worker.mailbox.mailbox import TransportShardView

        with self._lock:
            self._retired = True
            buf = self._target_buf
            records = self._placed_records
            global_shape = self._global_shape
            self._placed_records = {}
            self._reserved_ranks.clear()
            self._in_flight_ranks.clear()
            self._target_buf = None

        if buf is None or not records:
            return ()

        drained: list[tuple[tuple[str, int], TransportShardView]] = []
        for rank in sorted(records):
            rec = records[rank]
            slice_view = buf[rec.target_slice.local_start : rec.target_slice.local_end]
            payloads: list[Any] = [slice_view]
            counts: list[int] = [rec.target_slice.length]
            if rec.meta_state & LAYOUT_FLAG_ORIGIN:
                if rec.origin_descriptor is None:
                    raise ValueError(
                        "Missing materialized origin descriptor when draining static sink."
                    )
                payloads.append(rec.origin_descriptor.materialize())
                counts.append(rec.target_slice.length)
            view = TransportShardView(
                payloads=tuple(payloads),
                counts=tuple(counts),
                meta_state=rec.meta_state,
                sender_world_size=rec.sender_world_size,
                sender_rank=rec.sender_rank,
                global_shape=global_shape,
                compact_params=rec.compact_params,
            )
            drained.append(((rec.sender_id, rec.sender_rank), view))
        return tuple(drained)

    def matches_plan(self, plan: CompiledAssemblePlan) -> bool:
        return not plan.assembles_to_dynamic and not plan.has_dynamic_predecessor

    def finalize_assembled(
        self,
        *,
        backend: Any,
        consensus: AssemblyMetadataConsensus,
        assemble_plan: CompiledAssemblePlan,
        op_manager: AssemblyRouteResolver,
        worker_rank: int,
        step: int,
        shards: dict[Any, list[Any]],
    ) -> TransportTensor:
        del shards
        producer_ranks = op_manager.resolve_tensor_producers(
            assemble_plan.op_name,
            assemble_plan.transfer_code,
            worker_rank,
            step=step,
            global_shape=consensus.global_shape,
        )
        return self.finalize(
            backend=backend,
            consensus_global_shape=consensus.global_shape,
            expected_producer_ranks=producer_ranks,
        )

    def finalize(
        self,
        *,
        backend: Any | None = None,
        consensus_global_shape: tuple[int, ...] | None = None,
        expected_producer_ranks: list[int] | None = None,
    ) -> TransportTensor:
        resolved_backend = get_backend() if backend is None else backend
        with self._lock:
            self._retired = True
            buf = self._target_buf
            records = self._placed_records
            target_extent = self._target_extent
            global_shape = (
                consensus_global_shape
                if consensus_global_shape is not None
                else self._global_shape
            )
            self._target_buf = None
            self._placed_records = {}
            self._reserved_ranks.clear()
            self._in_flight_ranks.clear()

        if buf is None or target_extent is None or not records:
            raise ValueError(
                f"[Fluxway Assembly Error] Static direct-placement sink for "
                f"{self._format_context()} received no placed shards."
            )

        placed_rows = sum(rec.target_slice.length for rec in records.values())
        if placed_rows != target_extent:
            raise ValueError(
                f"[Fluxway Assembly Error] Incomplete static direct placement for "
                f"{self._format_context()}: placed_rows={placed_rows}, expected={target_extent}."
            )

        if expected_producer_ranks is not None:
            ordered_ranks = [r for r in expected_producer_ranks if r in records]
            if len(ordered_ranks) != len(records):
                raise ValueError(
                    f"[Fluxway Assembly Error] Static direct placement received unexpected "
                    f"producer ranks {sorted(records)} vs expected {expected_producer_ranks} "
                    f"for {self._format_context()}."
                )
        else:
            ordered_ranks = sorted(records)

        row_ordered_ranks = sorted(
            ordered_ranks, key=lambda r: records[r].target_slice.local_start
        )

        world_sizes = {records[r].sender_world_size for r in row_ordered_ranks}
        if len(world_sizes) != 1:
            raise ValueError(
                f"Cannot concatenate receipts from different rank domains: {sorted(world_sizes)}."
            )
        sender_world_size = next(iter(world_sizes))

        if len(row_ordered_ranks) == 1:
            merged_receipt = SymmetryReceipt(sender_world_size, row_ordered_ranks[0])
        else:
            rank_tags_buf = allocate_mutable_buffer(
                (target_extent,),
                np.int32,
                zero_init=False,
                device_str=self._device_str,
                backend_name=self._backend_name,
            )
            for rank in row_ordered_ranks:
                sl = records[rank].target_slice
                rank_tags_buf[sl.local_start : sl.local_end] = rank
            merged_receipt = SymmetryReceipt(
                sender_world_size,
                finalize_mutable_buffer_to_backend(
                    rank_tags_buf, backend=resolved_backend
                ),
            )

        origin_descriptors = [
            descriptor
            for r in row_ordered_ranks
            if (descriptor := records[r].origin_descriptor) is not None
        ]
        merged_origin: IndexDescriptor | None = None
        if len(origin_descriptors) == len(row_ordered_ranks):
            merged_origin = IndexDescriptor.concatenate(origin_descriptors)

        final_values = finalize_mutable_buffer_to_backend(buf, backend=resolved_backend)
        return TransportTensor(
            final_values,
            routing_indices=None,
            origin_indices=merged_origin,
            global_shape=global_shape,
            receipt=merged_receipt,
        )

    def release(self) -> None:
        with self._lock:
            self._retired = True
            self._target_buf = None
            self._placed_records = {}
            self._reserved_ranks.clear()
            self._in_flight_ranks.clear()


class IndexedScatterSink(TargetBufferSink):
    """Slot-addressed scatter sink projecting global indices into a static target buffer."""

    __slots__ = (
        "_lock",
        "_routing_dim",
        "_layout_global_shape",
        "_local_shape",
        "_buffer_capacity",
        "_occupied",
        "_receipt_world_size",
        "_receipt_ranks",
        "_has_missing_receipt",
        "_non_empty_shard_count",
    )

    def __init__(
        self,
        *,
        op_name: str,
        transfer_code: int,
        logical_tensor_id: int,
        step: int,
        consumer_rank: int,
        target_layout: PhysicalLayout,
        device_str: str,
        backend_name: str,
    ) -> None:
        super().__init__(
            op_name=op_name,
            transfer_code=transfer_code,
            logical_tensor_id=logical_tensor_id,
            step=step,
            consumer_rank=consumer_rank,
            target_layout=target_layout,
            device_str=device_str,
            backend_name=backend_name,
        )
        self._lock = threading.Lock()
        self._routing_dim = target_layout.primary_routing_dim
        self._layout_global_shape = target_layout.global_shape
        self._local_shape: tuple[int, ...] | None = None
        self._buffer_capacity: int | None = None
        self._occupied: Any | None = None
        self._receipt_world_size: int | None = None
        self._receipt_ranks: Any | None = None
        self._has_missing_receipt = False
        self._non_empty_shard_count = 0

    @classmethod
    def from_spec(
        cls,
        spec: Any,
        *,
        step: int,
        consumer_rank: int,
        device_str: str,
        backend_name: str,
    ) -> IndexedScatterSink:
        return cls(
            op_name=spec.op_name,
            transfer_code=spec.transfer_code,
            logical_tensor_id=spec.logical_tensor_id,
            step=step,
            consumer_rank=consumer_rank,
            target_layout=spec.target_layout,
            device_str=device_str,
            backend_name=backend_name,
        )

    @classmethod
    def should_offload_payload(cls, payload: Any) -> bool:
        del payload
        return True

    @classmethod
    def should_fallback_on_non_tensor(cls, tensor_kind: TensorEntryKind) -> bool:
        return tensor_kind is not TensorEntryKind.ROUTING_MISS

    def _duplicate_slot_error(
        self,
        ctx: str,
        global_shape: tuple[int, ...],
        local_shape: tuple[int, ...],
    ) -> ValueError:
        return ValueError(
            f"[Fluxway Assembly Error] Duplicate destination slots detected in {ctx}. "
            f"Received colliding target slots "
            f"(global_shape={global_shape}, local_shape={local_shape}). "
            "Dense slot-addressed assembly forbids silent index_update overwrite; "
            "ensure upstream global coordinates are unique or use an explicit reduction."
        )

    def _reconcile_global_shape_locked(
        self,
        candidate_global_shape: tuple[int, ...] | None,
        *,
        ctx: str,
    ) -> tuple[int, ...] | None:
        if (
            self._global_shape is not None
            and candidate_global_shape is not None
            and self._global_shape != candidate_global_shape
        ):
            raise ValueError(
                f"[Fluxway Protocol Error] Conflicting global_shape metadata for "
                f"{ctx}: {{{self._global_shape}, {candidate_global_shape}}}."
            )
        return (
            candidate_global_shape
            if candidate_global_shape is not None
            else self._global_shape
        )

    def _validate_meta_locked(
        self,
        *,
        candidate_global_shape: tuple[int, ...] | None,
        dtype_spec: DTypeSpec,
        receipt: SymmetryReceipt | None,
        ctx: str,
    ) -> tuple[int, ...] | None:
        if self._retired:
            raise RuntimeError(
                f"Cannot scatter into retired IndexedScatterSink for {ctx}."
            )
        resolved_shape = self._reconcile_global_shape_locked(
            candidate_global_shape, ctx=ctx
        )
        if (
            receipt is not None
            and self._receipt_world_size is not None
            and not self._has_missing_receipt
            and receipt.world_size != self._receipt_world_size
        ):
            raise ValueError(
                "Cannot concatenate receipts from different rank domains: "
                f"{sorted({self._receipt_world_size, receipt.world_size})}."
            )
        if self._dtype_name is not None and self._dtype_name != dtype_spec.name:
            raise ValueError(
                f"[Fluxway Protocol Error] Conflicting shard dtype for {ctx}: "
                f"{self._dtype_name} and {dtype_spec.name}."
            )
        return resolved_shape

    def absorb_frame_entry(
        self,
        *,
        sender_id: str,
        sender_rank: int,
        sender_world_size: int,
        payloads: list[Any],
        valid_counts: list[int],
        meta_state: int,
        global_shape: tuple[int, ...] | None,
        compact_params: tuple[int, ...] | None,
    ) -> bool:
        del sender_id
        origin_descriptor = extract_origin_descriptor(
            payloads=payloads,
            valid_counts=valid_counts,
            meta_state=meta_state,
            compact_params=compact_params,
        )
        self.scatter_shard(
            values=slice_leading_valid(unwrap_payload(payloads[0]), valid_counts[0]),
            global_indices=(
                origin_descriptor.materialize()
                if origin_descriptor is not None
                else None
            ),
            global_shape=global_shape,
            receipt=SymmetryReceipt(sender_world_size, sender_rank),
            is_ragged=bool(meta_state & LAYOUT_FLAG_RAGGED),
        )
        return True

    def scatter_shard(
        self,
        *,
        values: Any,
        global_indices: Any | None,
        global_shape: tuple[int, ...] | None,
        receipt: SymmetryReceipt | None,
        is_ragged: bool = False,
    ) -> None:
        """Project, duplicate-check, and scatter one shard into target buffer."""
        ctx = self._format_context()
        backend = get_backend()
        raw_values = unwrap_payload(values)
        values_tensor = backend.asarray(
            raw_values, device=backend.staging_device(raw_values)
        )
        val_shape = backend.shape(values_tensor)
        ndim = len(val_shape)
        dim = self._routing_dim + ndim if self._routing_dim < 0 else self._routing_dim
        if dim < 0 or dim >= ndim:
            raise ValueError(
                f"Missing routing dimension {self._routing_dim} in shard shape {val_shape}."
            )
        entity_count = val_shape[dim]

        if is_ragged:
            raise ValueError(
                f"[Fluxway Assembly Error] Dynamic-to-static assembly for {ctx} "
                "received ragged payload shards. Fluxway transport keeps dynamic "
                "ragged streams compact; consumer-specific padding/pooling/masking "
                "must be implemented in the SPMD operator input adapter."
            )

        if receipt is not None:
            receipt.validate_entity_count(entity_count)
            if not receipt.is_scalar():
                tags_spec = DTypeRegistry.resolve(
                    backend.dtype(receipt.sender_rank_tags)
                )
                if not np.issubdtype(tags_spec.numpy_dtype, np.integer):
                    raise TypeError(
                        f"SymmetryReceipt sender_rank_tags must have integer dtype, "
                        f"got {tags_spec.name!r}."
                    )

        dtype_spec = DTypeRegistry.resolve(backend.dtype(values_tensor))

        # Phase 1 (lock-free): reconcile layout global_shape & project coordinates.
        effective_global_shape = validate_layout_global_shape(
            global_shape,
            self._layout_global_shape,
            context=ctx,
        )
        if effective_global_shape is None:
            with self._lock:
                effective_global_shape = self._global_shape

        local_shape: tuple[int, ...] | None = None
        if effective_global_shape is not None:
            local_shape = self._target_layout.get_shard_shape(
                self._consumer_rank, data_shape=effective_global_shape
            )
            expected_shape = (
                local_shape[:dim] + (entity_count,) + local_shape[dim + 1 :]
            )
            if val_shape != expected_shape:
                raise ValueError(
                    f"[Fluxway Protocol Error] Invalid shard shape for {ctx}: "
                    f"values={val_shape}, expected={expected_shape}."
                )

        if entity_count == 0:
            if global_indices is not None:
                indices_tensor = backend.asarray(
                    global_indices, device=backend.staging_device(global_indices)
                )
                index_shape = backend.shape(indices_tensor)
                if index_shape != (0,):
                    raise ValueError(
                        f"[Fluxway Protocol Error] Invalid 0-row shard indices shape "
                        f"for {ctx}: indices={index_shape}, expected (0,)."
                    )
            with self._lock:
                resolved_shape = self._validate_meta_locked(
                    candidate_global_shape=effective_global_shape,
                    dtype_spec=dtype_spec,
                    receipt=receipt,
                    ctx=ctx,
                )
                if resolved_shape is not None:
                    self._global_shape = resolved_shape
            return

        if effective_global_shape is None:
            raise ValueError(
                f"[Fluxway Assembly Error] Dynamic-to-Static conversion failed for "
                f"transfer_code={self._transfer_code}, logical_tensor_id={self._logical_tuuid}. "
                "Global shape information is missing. Inference from raw indices is forbidden. "
                "Please Ensure the producer TransportTensor has global_shape set."
            )

        if global_indices is None:
            raise ValueError(
                f"[Fluxway Protocol Error] Dynamic-to-static assembly for {ctx} "
                "received a shard with neither origin_indices nor routing_indices. "
                "The producer must attach per-row global position metadata so each row "
                "can be deterministically scattered into the destination buffer; "
                "arange-style fallbacks would yield colliding sender-local positions "
                "across multiple senders and silently corrupt the result."
            )

        indices_tensor = backend.asarray(
            global_indices, device=backend.staging_device(global_indices)
        )
        index_shape = backend.shape(indices_tensor)
        assert local_shape is not None
        if index_shape != (entity_count,):
            raise ValueError(
                f"[Fluxway Protocol Error] Invalid shard shape for {ctx}: "
                f"values={val_shape}, indices={index_shape}, expected "
                f"indices=({entity_count},)."
            )

        buffer_capacity = local_shape[dim]
        projection = self._target_layout.project_global_to_local(
            self._consumer_rank,
            dim,
            indices_tensor,
            data_shape=effective_global_shape,
        )
        if projection.shard_extent != buffer_capacity:
            raise ValueError(
                f"[Fluxway Assembly Error] Projection shard extent {projection.shard_extent} "
                f"disagrees with local_shape[{dim}]={buffer_capacity} in {ctx}."
            )

        local_slots = projection.local_slots
        owned_count = backend.shape(local_slots)[0]
        slots_native: Any = None
        owned_values: Any = None
        owned_mask = projection.owned_mask
        if owned_count > 0:
            slots_native = to_domain_int64(
                local_slots,
                backend_name=self._backend_name,
                device_str=self._device_str,
            )
            if has_duplicate_slots(slots_native):
                raise self._duplicate_slot_error(
                    ctx, effective_global_shape, local_shape
                )
            if owned_count == entity_count:
                owned_values = values_tensor
            elif dim == 0:
                owned_values = values_tensor[owned_mask]
            else:
                indices_to_take = nonzero_1d_indices(backend, owned_mask)
                take_tuple: list[Any] = [slice(None)] * len(local_shape)
                take_tuple[dim] = indices_to_take
                owned_values = values_tensor[tuple(take_tuple)]

        # Phase 2 (short critical section): validate consensus, allocate once, claim slots.
        with self._lock:
            resolved_shape = self._validate_meta_locked(
                candidate_global_shape=effective_global_shape,
                dtype_spec=dtype_spec,
                receipt=receipt,
                ctx=ctx,
            )
            assert resolved_shape is not None
            if (
                owned_count > 0
                and self._occupied is not None
                and any_true(self._occupied[slots_native])
            ):
                raise self._duplicate_slot_error(ctx, resolved_shape, local_shape)

            self._global_shape = resolved_shape
            if self._target_buf is None:
                self._local_shape = local_shape
                self._buffer_capacity = buffer_capacity
                self._dtype_name = dtype_spec.name
                self._target_buf = allocate_mutable_buffer(
                    local_shape,
                    dtype_spec,
                    zero_init=True,
                    device_str=self._device_str,
                    backend_name=self._backend_name,
                )
                self._occupied = allocate_mutable_buffer(
                    (buffer_capacity,),
                    np.bool_,
                    zero_init=True,
                    device_str=self._device_str,
                    backend_name=self._backend_name,
                )

            if receipt is None:
                self._has_missing_receipt = True
                self._receipt_ranks = None
            elif not self._has_missing_receipt and self._receipt_world_size is None:
                self._receipt_world_size = receipt.world_size
                self._receipt_ranks = allocate_mutable_buffer(
                    (buffer_capacity,),
                    np.int32,
                    zero_init=False,
                    device_str=self._device_str,
                    backend_name=self._backend_name,
                )
                self._receipt_ranks[:] = receipt.world_size

            self._non_empty_shard_count += 1
            if owned_count == 0:
                return

            assert self._occupied is not None
            self._occupied[slots_native] = True
            target_buf = self._target_buf
            receipt_ranks = self._receipt_ranks
            committed_local_shape = self._local_shape

        # Phase 3 (lock-free): scatter into atomically claimed disjoint slots.
        assert target_buf is not None and committed_local_shape is not None
        values_native = to_matching_tensor(owned_values, like_target=target_buf)
        if dim == 0:
            target_buf[slots_native] = values_native
        else:
            scatter_idx: list[Any] = [slice(None)] * len(committed_local_shape)
            scatter_idx[dim] = slots_native
            target_buf[tuple(scatter_idx)] = values_native

        if receipt_ranks is not None and receipt is not None:
            if receipt.is_scalar():
                receipt_ranks[slots_native] = int(receipt.sender_rank_tags)
            else:
                raw_tags = (
                    receipt.sender_rank_tags
                    if owned_count == entity_count
                    else receipt[owned_mask].sender_rank_tags
                )
                receipt_ranks[slots_native] = to_matching_tensor(
                    raw_tags, like_target=receipt_ranks
                )

    def matches_plan(self, plan: CompiledAssemblePlan) -> bool:
        return plan.dynamic_to_static

    def finalize_assembled(
        self,
        *,
        backend: Any,
        consensus: AssemblyMetadataConsensus,
        assemble_plan: CompiledAssemblePlan,
        op_manager: AssemblyRouteResolver,
        worker_rank: int,
        step: int,
        shards: dict[Any, list[Any]],
    ) -> TransportTensor:
        del op_manager
        layout_global_shape = normalize_global_shape(
            assemble_plan.target_layout.global_shape
        )
        global_shape = validate_layout_global_shape(
            consensus.global_shape,
            layout_global_shape,
            context=(
                f"op={assemble_plan.op_name} transfer_code={assemble_plan.transfer_code} "
                f"{assemble_plan.tensor_identity} step={step}"
            ),
        )
        return self.finalize(
            backend=backend,
            consensus_global_shape=global_shape,
            flow_detail_fn=lambda: describe_shard_flow_for_error(
                op_name=assemble_plan.op_name,
                transfer_code=assemble_plan.transfer_code,
                step=step,
                worker_rank=worker_rank,
                shards_dict=shards,
                filtered_shards=[],
                input_layout=assemble_plan.target_layout,
                assemble_plan=assemble_plan,
            ),
        )

    def finalize(
        self,
        *,
        backend: Any | None = None,
        consensus_global_shape: tuple[int, ...] | None = None,
        flow_detail_fn: Callable[[], str] | None = None,
        require_complete_coverage: bool = False,
    ) -> TransportTensor:
        resolved_backend = get_backend() if backend is None else backend
        ctx = self._format_context()
        validated_consensus = (
            validate_layout_global_shape(
                consensus_global_shape, self._layout_global_shape, context=ctx
            )
            if consensus_global_shape is not None
            else None
        )
        with self._lock:
            self._retired = True
            if validated_consensus is not None:
                self._global_shape = self._reconcile_global_shape_locked(
                    validated_consensus, ctx=ctx
                )

            if self._non_empty_shard_count == 0 or self._target_buf is None:
                detail = (
                    f" Flow detail: {flow_detail_fn()}"
                    if flow_detail_fn is not None
                    else ""
                )
                raise ValueError(
                    f"[Fluxway Assembly Error] Dynamic-to-static assembly for {ctx} "
                    "received no non-empty data shards. Dense SPMD inputs must be "
                    "slot-addressed by real payload rows; constructing a zero local "
                    f"buffer would hide upstream routing data loss.{detail}"
                )

            if (
                require_complete_coverage
                and self._occupied is not None
                and not all_true(self._occupied)
            ):
                raise ValueError(
                    f"[Fluxway Assembly Error] Incomplete static slot coverage for {ctx}: "
                    f"expected all {self._buffer_capacity} destination slots to be "
                    f"populated (global_shape={self._global_shape})."
                )

            target_buf = self._target_buf
            receipt_ranks = self._receipt_ranks
            receipt_world_size = self._receipt_world_size
            global_shape = self._global_shape

            self._target_buf = None
            self._occupied = None
            self._receipt_ranks = None

        assembled_data = finalize_mutable_buffer_to_backend(
            target_buf, backend=resolved_backend
        )
        assembled_receipt: SymmetryReceipt | None = None
        if receipt_ranks is not None and receipt_world_size is not None:
            assembled_receipt = SymmetryReceipt(
                receipt_world_size,
                finalize_mutable_buffer_to_backend(
                    receipt_ranks, backend=resolved_backend
                ),
            )

        return TransportTensor(
            assembled_data,
            routing_indices=None,
            global_shape=global_shape,
            receipt=assembled_receipt,
        )

    def release(self) -> None:
        with self._lock:
            self._retired = True
            self._target_buf = None
            self._occupied = None
            self._receipt_ranks = None


__all__ = [
    "ContiguousSliceSink",
    "IndexedScatterSink",
    "TargetBufferSink",
    "is_non_canonical_or_ragged",
]
