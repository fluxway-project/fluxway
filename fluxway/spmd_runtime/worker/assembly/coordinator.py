"""Worker-scoped direct-placement coordinator (Layer 3A, flat polymorphic OCP/SSOT)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import threading
from typing import Any, Protocol, TYPE_CHECKING

from fluxway.common.graph import CompiledDependency
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.tensor.sharding import PhysicalLayout
from fluxway.rpc.contracts import ReservedTargetSlice
from fluxway.spmd_runtime.worker.assembly.buffer_domain import normalize_device_str
from fluxway.spmd_runtime.worker.assembly.sinks import (
    ContiguousSliceSink,
    IndexedScatterSink,
    TargetBufferSink,
    is_non_canonical_or_ragged,
)
from fluxway.transport.coherence import (
    LAYOUT_FLAG_NON_CANONICAL_PLACEMENT,
    LAYOUT_FLAG_RAGGED,
    entry_layout_state,
    entry_tensor_kind,
)
from fluxway.transport.frame import (
    ENTRY_GLOBAL_SHAPE_BEGIN,
    ENTRY_GLOBAL_SHAPE_COUNT,
    ENTRY_PAYLOAD_BEGIN,
    ENTRY_PAYLOAD_COUNT,
    ENTRY_ROUTE_CODE,
    ENTRY_STATE_FLAGS,
    FRAME_FLAGS,
    FRAME_SENDER_RANK,
    FRAME_SENDER_SPMD_CODE,
    FRAME_STEP,
    PAYLOAD_DTYPE,
    PAYLOAD_ROLE,
    PAYLOAD_SEGMENT_ARG_INDEX,
    PAYLOAD_SHAPE_BEGIN,
    PAYLOAD_SHAPE_COUNT,
    PAYLOAD_VALID_COUNT,
    FrameFlag,
    PayloadRole,
    TensorEntryKind,
    TransportFrameHeader,
)

if TYPE_CHECKING:
    from fluxway.spmd_runtime.worker.assembly.strategies import CompiledAssemblePlan
    from fluxway.spmd_runtime.worker.mailbox.mailbox import TransportShardView


@dataclass(frozen=True, slots=True)
class _CompiledTransferPlacementSpec:
    op_name: str
    transfer_code: int
    logical_tensor_id: int
    source_spmd_id: str
    source_layout: PhysicalLayout
    target_layout: PhysicalLayout
    sink_cls: type[TargetBufferSink] | None
    source_logical_rank_fn: Callable[[int], int] | None = None


@dataclass(frozen=True, slots=True)
class FrameIngestOutcome:
    handled: bool
    absorbed_rows: int = 0
    fallback_shards: tuple[tuple[tuple[str, int], TransportShardView], ...] = ()
    sink: TargetBufferSink | None = None


class MailboxPlacementHook(Protocol):
    """Typed boundary consumed by ``WorkerMailbox`` for direct-placement ingress."""

    def should_offload_ingest(self, transfer_code: int, payload: Any) -> bool: ...

    def try_ingest_frame_entry(
        self,
        *,
        op_name: str,
        transfer_code: int,
        step: int,
        sender_id: str,
        sender_rank: int,
        sender_world_size: int,
        expected_count: int,
        payloads: list[Any],
        valid_counts: list[int],
        meta_state: int,
        global_shape: tuple[int, ...] | None,
        compact_params: tuple[int, ...] | None,
    ) -> FrameIngestOutcome: ...

    def on_non_tensor_entry(
        self,
        op_name: str,
        transfer_code: int,
        step: int,
        tensor_kind: TensorEntryKind,
    ) -> tuple[tuple[tuple[str, int], TransportShardView], ...]: ...

    def peek_sink(
        self, op_name: str, transfer_code: int, step: int
    ) -> TargetBufferSink | None: ...

    def discard_sink_if_matches(
        self, op_name: str, transfer_code: int, step: int, sink: TargetBufferSink
    ) -> None: ...

    def rollback_uncommitted_sender(
        self,
        op_name: str,
        transfer_code: int,
        step: int,
        sink: TargetBufferSink,
        *,
        sender_id: str,
        sender_rank: int,
    ) -> tuple[tuple[tuple[str, int], TransportShardView], ...]: ...

    def clear_step(self, op_name: str, step: int) -> None: ...

    def clear_all(self) -> None: ...


class TargetBufferAssembler:
    """Worker-scoped direct-placement coordinator implementing ``TargetBufferReservationProvider``."""

    __slots__ = (
        "_lock",
        "_worker_rank",
        "_device_str",
        "_backend_name_fn",
        "_op_manager",
        "_resolve_spmd_id",
        "_compile_plan_fn",
        "_is_periodic_op_fn",
        "_spec_cache",
        "_sinks",
        "_fallback_keys",
        "_monitor_accumulator",
    )

    def __init__(
        self,
        *,
        worker_rank: int,
        device_str: Any,
        backend_name: str | Callable[[], str],
        op_manager: Any,
        spmd_id_by_code: Mapping[int, str] | Callable[[int], str | None],
        compile_plan_fn: Callable[[str, int], CompiledAssemblePlan],
        is_periodic_op_fn: Callable[[str], bool] | None = None,
        monitor_accumulator: Any | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._worker_rank = worker_rank
        self._device_str = normalize_device_str(device_str)
        self._backend_name_fn: Callable[[], str] = (
            backend_name
            if callable(backend_name)
            else (lambda _name=backend_name: _name)
        )
        self._op_manager = op_manager
        self._resolve_spmd_id: Callable[[int], str | None] = (
            spmd_id_by_code if callable(spmd_id_by_code) else spmd_id_by_code.get
        )
        self._compile_plan_fn = compile_plan_fn
        self._is_periodic_op_fn = is_periodic_op_fn
        self._spec_cache: dict[int, _CompiledTransferPlacementSpec] = {}
        self._sinks: dict[tuple[str, int, int], TargetBufferSink] = {}
        self._fallback_keys: set[tuple[str, int, int]] = set()
        self._monitor_accumulator = monitor_accumulator

    @property
    def active_sink_count(self) -> int:
        return len(self._sinks)

    def _get_spec(self, transfer_code: int) -> _CompiledTransferPlacementSpec | None:
        with self._lock:
            cached = self._spec_cache.get(transfer_code)
            if cached is not None:
                return cached
        try:
            op_name = self._op_manager.get_transfer_target_op(transfer_code)
        except (KeyError, ValueError):
            return None
        plan = self._compile_plan_fn(op_name, transfer_code)
        source_layout = plan.source_layout
        target_layout = plan.target_layout

        dep = getattr(plan, "dependency", None)
        is_compiled_dep = type(dep) is CompiledDependency
        is_whole_unit = is_compiled_dep and dep.unit_relation(transfer_code) is not None
        exec_layout = (
            getattr(dep.source_operator, "execution_layout", None)
            if is_compiled_dep
            else None
        )
        source_logical_rank_fn = (
            (lambda r, _el=exec_layout: _el.group_for_rank(r).logical_rank(r))
            if exec_layout is not None
            else None
        )

        sink_cls: type[TargetBufferSink] | None
        if plan.dynamic_to_static:
            sink_cls = IndexedScatterSink
        elif (
            not is_whole_unit
            and not plan.transfer.uses_receipt_routing
            and not plan.assembles_to_dynamic
            and not plan.has_dynamic_predecessor
            and target_layout.supports_contiguous_target_slice(source_layout)
        ):
            sink_cls = ContiguousSliceSink
        else:
            sink_cls = None

        spec = _CompiledTransferPlacementSpec(
            op_name=op_name,
            transfer_code=transfer_code,
            logical_tensor_id=plan.transfer.logical_tensor_id,
            source_spmd_id=plan.source_spmd_id,
            source_layout=source_layout,
            target_layout=target_layout,
            sink_cls=sink_cls,
            source_logical_rank_fn=source_logical_rank_fn,
        )
        with self._lock:
            self._spec_cache[transfer_code] = spec
        return spec

    def should_offload_ingest(self, transfer_code: int, payload: Any) -> bool:
        spec = self._get_spec(transfer_code)
        if spec is None or spec.sink_cls is None:
            return False
        return spec.sink_cls.should_offload_payload(payload)

    def _is_periodic_op(self, op_name: str) -> bool:
        return self._is_periodic_op_fn(op_name) if self._is_periodic_op_fn else False

    def on_non_tensor_entry(
        self,
        op_name: str,
        transfer_code: int,
        step: int,
        tensor_kind: TensorEntryKind,
    ) -> tuple[tuple[tuple[str, int], TransportShardView], ...]:
        """Polymorphically handle non-TENSOR arrival (e.g. ROUTING_MISS / COMPLETED_WITHOUT_TENSOR)."""
        sink_key = (op_name, transfer_code, step)
        with self._lock:
            existing = self._sinks.get(sink_key)
            if existing is not None:
                if not existing.should_fallback_on_non_tensor(tensor_kind):
                    return ()
                self._fallback_keys.add(sink_key)
                existing = self._sinks.pop(sink_key, None)
            else:
                spec = self._get_spec(transfer_code)
                if (
                    spec is not None
                    and spec.sink_cls is not None
                    and not spec.sink_cls.should_fallback_on_non_tensor(tensor_kind)
                ):
                    return ()
                self._fallback_keys.add(sink_key)
                return ()
        if existing is None:
            return ()
        return existing.drain_to_shard_views()

    def release_reservations(
        self,
        reservations: Mapping[int, ReservedTargetSlice],
    ) -> None:
        """Release pre-receive reservations if transport receive fails before ingest."""
        for reserved in reservations.values():
            spec = self._get_spec(reserved.transfer_code)
            if spec is None:
                continue
            sink_key = (spec.op_name, reserved.transfer_code, reserved.step)
            with self._lock:
                sink = self._sinks.get(sink_key)
            if sink is not None:
                sink.release_reservation(reserved.sender_rank)

    def reserve_for_frame(
        self,
        header: TransportFrameHeader,
        *,
        prefer_torch_tensor: bool = False,
    ) -> dict[int, ReservedTargetSlice]:
        """Pre-receive reservation hook for Axon RNDV ``memory_policy`` & Ray RDT NIXL."""
        if (
            FrameFlag(int(header.frame_i32[FRAME_FLAGS]))
            is not FrameFlag.TENSOR_TRANSFER
        ):
            return {}

        sender_spmd_index = int(header.frame_i32[FRAME_SENDER_SPMD_CODE])
        sender_id = self._resolve_spmd_id(sender_spmd_index)
        if sender_id is None:
            return {}

        step = int(header.frame_i32[FRAME_STEP])
        sender_rank = int(header.frame_i32[FRAME_SENDER_RANK])
        reservations: dict[int, ReservedTargetSlice] = {}

        for entry in header.entry_i32:
            state_flags = int(entry[ENTRY_STATE_FLAGS])
            if (
                TensorEntryKind(entry_tensor_kind(state_flags))
                is not TensorEntryKind.TENSOR
            ):
                continue
            meta_state = entry_layout_state(state_flags)
            if (
                meta_state & LAYOUT_FLAG_RAGGED
                or meta_state & LAYOUT_FLAG_NON_CANONICAL_PLACEMENT
            ):
                continue

            transfer_code = int(entry[ENTRY_ROUTE_CODE])
            spec = self._get_spec(transfer_code)
            if (
                spec is None
                or spec.sink_cls is None
                or not spec.sink_cls.supports_pre_receive_reservation
                or spec.source_spmd_id != sender_id
                or self._is_periodic_op(spec.op_name)
            ):
                continue

            gs_begin = int(entry[ENTRY_GLOBAL_SHAPE_BEGIN])
            gs_count = int(entry[ENTRY_GLOBAL_SHAPE_COUNT])
            if gs_count <= 0:
                continue
            global_shape = tuple(
                int(x) for x in header.global_shape_i64[gs_begin : gs_begin + gs_count]
            )

            p_begin = int(entry[ENTRY_PAYLOAD_BEGIN])
            p_count = int(entry[ENTRY_PAYLOAD_COUNT])
            values_row = None
            for payload_row in header.payload_i32[p_begin : p_begin + p_count]:
                if PayloadRole(int(payload_row[PAYLOAD_ROLE])) is PayloadRole.VALUES:
                    values_row = payload_row
                    break
            if values_row is None:
                continue

            seg_idx = int(values_row[PAYLOAD_SEGMENT_ARG_INDEX])
            valid_count = int(values_row[PAYLOAD_VALID_COUNT])
            dtype_spec = DTypeRegistry.from_wire_code(int(values_row[PAYLOAD_DTYPE]))
            s_begin = int(values_row[PAYLOAD_SHAPE_BEGIN])
            s_count = int(values_row[PAYLOAD_SHAPE_COUNT])
            payload_shape = tuple(
                int(x) for x in header.shape_i32[s_begin : s_begin + s_count]
            )

            sink_key = (spec.op_name, transfer_code, step)
            created_new = False
            with self._lock:
                if sink_key in self._fallback_keys:
                    continue
                sink = self._sinks.get(sink_key)
                if sink is None:
                    sink = spec.sink_cls.from_spec(
                        spec,
                        step=step,
                        consumer_rank=self._worker_rank,
                        device_str=self._device_str,
                        backend_name=self._backend_name_fn(),
                    )
                    self._sinks[sink_key] = sink
                    created_new = True

            reserved = sink.reserve_slice(
                sender_rank=sender_rank,
                payload_segment_index=seg_idx,
                global_shape=global_shape,
                dtype_spec=dtype_spec,
                payload_shape=payload_shape,
                valid_count=valid_count,
                meta_state=meta_state,
                prefer_torch_tensor=prefer_torch_tensor,
            )
            if reserved is not None:
                reservations[seg_idx] = reserved
            elif created_new:
                with self._lock:
                    if self._sinks.get(sink_key) is sink and not sink.has_activity:
                        self._sinks.pop(sink_key, None)

        return reservations

    def try_ingest_frame_entry(
        self,
        *,
        op_name: str,
        transfer_code: int,
        step: int,
        sender_id: str,
        sender_rank: int,
        sender_world_size: int,
        expected_count: int,
        payloads: list[Any],
        valid_counts: list[int],
        meta_state: int,
        global_shape: tuple[int, ...] | None,
        compact_params: tuple[int, ...] | None,
    ) -> FrameIngestOutcome:
        """Attempt direct streaming placement of an arriving TENSOR entry inside mailbox ingress."""
        if self._is_periodic_op(op_name):
            return FrameIngestOutcome(handled=False)

        spec = self._get_spec(transfer_code)
        if (
            spec is None
            or spec.sink_cls is None
            or spec.op_name != op_name
            or spec.source_spmd_id != sender_id
        ):
            return FrameIngestOutcome(handled=False)

        sink_cls = spec.sink_cls
        sink_key = (op_name, transfer_code, step)
        with self._lock:
            if sink_key in self._fallback_keys:
                return FrameIngestOutcome(handled=False)
            sink = self._sinks.get(sink_key)
            if sink is None:
                if (
                    sink_cls.requires_multi_sender_without_reservation
                    and expected_count <= 1
                ):
                    return FrameIngestOutcome(handled=False)
                if (
                    sink_cls.rejects_non_canonical_on_create
                    and is_non_canonical_or_ragged(meta_state, global_shape)
                ):
                    self._fallback_keys.add(sink_key)
                    if self._monitor_accumulator is not None:
                        self._monitor_accumulator.record_direct_placement_fallback(
                            "non_canonical_or_ragged"
                        )
                    return FrameIngestOutcome(handled=False)
                sink = sink_cls.from_spec(
                    spec,
                    step=step,
                    consumer_rank=self._worker_rank,
                    device_str=self._device_str,
                    backend_name=self._backend_name_fn(),
                )
                self._sinks[sink_key] = sink

        absorbed = sink.absorb_frame_entry(
            sender_id=sender_id,
            sender_rank=sender_rank,
            sender_world_size=sender_world_size,
            payloads=payloads,
            valid_counts=valid_counts,
            meta_state=meta_state,
            global_shape=global_shape,
            compact_params=compact_params,
        )
        if absorbed:
            if self._monitor_accumulator is not None:
                self._monitor_accumulator.record_direct_placement_hit(
                    indexed=(sink_cls is IndexedScatterSink),
                    absorbed_rows=valid_counts[0] if valid_counts else 0,
                )
            return FrameIngestOutcome(
                handled=True, absorbed_rows=valid_counts[0], sink=sink
            )

        with self._lock:
            self._sinks.pop(sink_key, None)
            self._fallback_keys.add(sink_key)
        if self._monitor_accumulator is not None:
            self._monitor_accumulator.record_direct_placement_fallback(
                "absorb_rejected"
            )
        fallback_shards = sink.drain_to_shard_views()
        return FrameIngestOutcome(handled=False, fallback_shards=fallback_shards)

    def peek_sink(
        self, op_name: str, transfer_code: int, step: int
    ) -> TargetBufferSink | None:
        with self._lock:
            return self._sinks.get((op_name, transfer_code, step))

    def take_sink(
        self, op_name: str, transfer_code: int, step: int
    ) -> TargetBufferSink | None:
        with self._lock:
            return self._sinks.pop((op_name, transfer_code, step), None)

    def discard_sink_if_matches(
        self, op_name: str, transfer_code: int, step: int, sink: TargetBufferSink
    ) -> None:
        sink_key = (op_name, transfer_code, step)
        release = False
        with self._lock:
            if self._sinks.get(sink_key) is sink:
                self._sinks.pop(sink_key, None)
                release = True
        if release:
            sink.release()

    def rollback_uncommitted_sender(
        self,
        op_name: str,
        transfer_code: int,
        step: int,
        sink: TargetBufferSink,
        *,
        sender_id: str,
        sender_rank: int,
    ) -> tuple[tuple[tuple[str, int], TransportShardView], ...]:
        sink_key = (op_name, transfer_code, step)
        with self._lock:
            if self._sinks.get(sink_key) is not sink:
                return ()
            self._sinks.pop(sink_key, None)
            self._fallback_keys.add(sink_key)
        drained = sink.drain_to_shard_views()
        failed_key = (sender_id, sender_rank)
        return tuple(item for item in drained if item[0] != failed_key)

    def clear_step(self, op_name: str, step: int) -> None:
        with self._lock:
            keys_to_drop = [
                key for key in self._sinks if key[0] == op_name and key[2] == step
            ]
            sinks_to_release = [self._sinks.pop(key) for key in keys_to_drop]
            fallback_to_drop = [
                key
                for key in self._fallback_keys
                if key[0] == op_name and key[2] == step
            ]
            self._fallback_keys.difference_update(fallback_to_drop)
        for sink in sinks_to_release:
            sink.release()

    def clear_all(self) -> None:
        with self._lock:
            sinks_to_release = list(self._sinks.values())
            self._sinks.clear()
            self._fallback_keys.clear()
        for sink in sinks_to_release:
            sink.release()


__all__ = [
    "FrameIngestOutcome",
    "MailboxPlacementHook",
    "TargetBufferAssembler",
]
