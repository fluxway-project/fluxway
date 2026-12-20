"""
Mailbox module for dual-stream convergence.

Data plane: tensor shards from upstream workers, indexed by (op_type, name, step).
Control plane: state scalars from Coordinator.

Completion tracking is event-driven, not polled:
  - Each (op_type, step) has a OperatorInputBarrier composed of ArrivalBarriers.
  - When all expected shards and states arrive, the barrier fires automatically.
  - Worker registers an on_ready callback.

"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, TYPE_CHECKING
from collections.abc import Callable

from fluxway.common.tensor.backend import get_backend
from fluxway.common.tensor.index_descriptor import ExplicitIndex
from fluxway.common.tensor.ragged import ragged_level_count
from fluxway.common.runtime import ArrivalBarrier
from fluxway.spmd_runtime.worker.receipt import ReceiptSource
from fluxway.common.graph.policy import InputBarrierConfig
from fluxway.common.tensor.transport_tensor import TransportTensor
from fluxway.spmd_runtime.worker.shard_primitives import (
    TransportShardBase,
    extract_origin_descriptor,
    slice_leading_valid,
    unwrap_payload,
)
from fluxway.transport.frame import (
    DependencyDecision,
    DependencyDecisionMismatchError,
    ENTRY_AUX,
    ENTRY_COMPACT_BEGIN,
    ENTRY_EXPECTED_COUNT,
    ENTRY_GLOBAL_SHAPE_BEGIN,
    ENTRY_GLOBAL_SHAPE_COUNT,
    ENTRY_PAYLOAD_BEGIN,
    ENTRY_PAYLOAD_COUNT,
    ENTRY_ROUTE_CODE,
    ENTRY_STATE_FLAGS,
    FRAME_FLAGS,
    FRAME_SENDER_RANK,
    FRAME_SENDER_WORLD_SIZE,
    FRAME_STEP,
    PAYLOAD_ROLE,
    PAYLOAD_REPLY_COUNT,
    ReceiptTargets,
    PAYLOAD_SEGMENT_ARG_INDEX,
    PAYLOAD_DTYPE,
    PAYLOAD_NDIM,
    PAYLOAD_SHAPE_BEGIN,
    PAYLOAD_SHAPE_COUNT,
    PAYLOAD_VALID_COUNT,
    FrameFlag,
    PayloadRole,
    TensorEntryKind,
    TransportFrame,
    dtype_from_code,
)
from fluxway.transport.coherence import (
    LAYOUT_FLAG_COMPACT_ORIGIN,
    LAYOUT_FLAG_ORIGIN,
    LAYOUT_FLAG_RAGGED,
    entry_layout_state,
    entry_tensor_kind,
)

if TYPE_CHECKING:
    from fluxway.spmd_runtime.worker.assembly.coordinator import MailboxPlacementHook

logger = logging.getLogger(__name__)


_MISSING = object()


@dataclass(slots=True)
class TransportShardView(TransportShardBase):
    payloads: tuple[Any, ...]
    counts: tuple[int, ...]
    meta_state: int
    sender_world_size: int
    sender_rank: int
    global_shape: tuple[int, ...] | None
    compact_params: tuple[int, ...] | None
    _flat_values_cache: Any = field(default=_MISSING, init=False, repr=False)
    _nested_splits_cache: Any = field(default=_MISSING, init=False, repr=False)
    _origin_indices_cache: Any = field(default=_MISSING, init=False, repr=False)
    _origin_values_cache: Any = field(default=_MISSING, init=False, repr=False)
    _receipt_cache: Any = field(default=_MISSING, init=False, repr=False)

    @property
    def data_count(self) -> int:
        return self.counts[0] if self.counts else 0

    def _payload_view(self, index: int) -> Any:
        backend = get_backend()
        raw = unwrap_payload(self.payloads[index])
        payload = backend.asarray(raw, device=backend.staging_device(raw))
        return slice_leading_valid(payload, self.counts[index])

    @property
    def flat_values(self) -> Any:
        if self._flat_values_cache is not _MISSING:
            return self._flat_values_cache
        data_payload = self._payload_view(0)
        self._flat_values_cache = data_payload
        return data_payload

    @property
    def nested_splits(self) -> list[Any]:
        if self._nested_splits_cache is not _MISSING:
            return list(self._nested_splits_cache)
        backend = get_backend()
        splits = []
        cursor = 1
        for _ in range(ragged_level_count(self.meta_state)):
            if cursor >= len(self.payloads):
                raise ValueError(
                    "TransportShardView is missing ragged lengths payload."
                )
            lengths = self._payload_view(cursor)
            zero = backend.zeros(
                (1,),
                dtype=backend.dtype(lengths),
                device=backend.device_of(lengths),
            )
            splits.append(backend.cat([zero, backend.cumsum(lengths, dim=0)], dim=0))
            cursor += 1
        self._nested_splits_cache = tuple(splits)
        return list(splits)

    @property
    def origin_indices(self) -> Any | None:
        if self._origin_indices_cache is not _MISSING:
            return self._origin_indices_cache
        if bool(self.meta_state & LAYOUT_FLAG_ORIGIN) and not bool(
            self.meta_state & LAYOUT_FLAG_COMPACT_ORIGIN
        ):
            self._origin_indices_cache = ExplicitIndex(self._origin_payload_view())
        else:
            self._origin_indices_cache = extract_origin_descriptor(
                payloads=self.payloads,
                valid_counts=self.counts,
                meta_state=self.meta_state,
                compact_params=self.compact_params,
            )
        return self._origin_indices_cache

    @property
    def origin_indices_materialized(self) -> Any | None:
        if self._origin_values_cache is not _MISSING:
            return self._origin_values_cache
        indices = self.origin_indices
        if indices is None:
            self._origin_values_cache = None
        elif isinstance(indices, ExplicitIndex):
            self._origin_values_cache = indices.indices
        else:
            self._origin_values_cache = indices.materialize()
        return self._origin_values_cache

    @property
    def routing_indices(self) -> None:
        return None

    @property
    def routing_indices_materialized(self) -> None:
        return None

    @property
    def receipt(self) -> Any:
        if self._receipt_cache is _MISSING:
            from fluxway.common.tensor.transport_tensor import SymmetryReceipt

            self._receipt_cache = SymmetryReceipt(
                self.sender_world_size, self.sender_rank
            )
        return self._receipt_cache

    @property
    def routing_axes(self) -> tuple[int, ...]:
        return (0,)

    @property
    def shape(self) -> tuple[int, ...]:
        return get_backend().shape(self.flat_values)

    @property
    def dtype(self) -> Any:
        return get_backend().dtype(self.flat_values)

    @property
    def is_ragged(self) -> bool:
        return bool(self.meta_state & LAYOUT_FLAG_RAGGED)

    @property
    def is_dense(self) -> bool:
        return not self.is_ragged

    def __len__(self) -> int:
        if self.is_ragged:
            if len(self.counts) < 2:
                raise ValueError("TransportShardView is missing ragged row counts.")
            return self.counts[1]
        shape = self.shape
        if not shape:
            return 1
        return shape[0]

    def _origin_payload_view(self) -> Any:
        origin_index = 1 + ragged_level_count(self.meta_state)
        if origin_index >= len(self.payloads):
            raise ValueError("TransportShardView is missing origin payload.")
        return self._payload_view(origin_index)


# ---------------------------------------------------------------------------
# OperatorInputBarrier — one per (op_type, step)
# ---------------------------------------------------------------------------


class OperatorInputBarrier:
    """
    Fires when all declared tensor names have received their expected shard
    counts AND all declared state names have been received.

    Internally composes one ArrivalBarrier per named stream.

    Args:
        expected_transfers: {transfer_code: required_shard_count}
        expected_states:  list of required state names
    """

    __slots__ = (
        "_op_name",
        "_step",
        "_transfer_barriers",
        "_control_arg_barriers",
        "_ordering_barriers",
        "_dependency_transfer_codes",
        "_dependency_codes",
        "_dependency_decision_barriers",
        "_combined",
        "_periodic",
        "_periodic_epoch",
        "_last_completion_skipped",
        "_dynamic_transfer_max",
        "_bound_transfer_counts",
        "_reply_senders",
    )

    def __init__(
        self,
        op_name: str,
        step: int,
        expected_transfers: dict[int, int],
        expected_states: list[str],
        expected_orderings: dict[int, int] | None = None,
        transfer_dependencies: dict[int, int] | None = None,
        expected_dependency_decisions: dict[int, int] | None = None,
        periodic: bool = False,
        dynamic_expected_transfers: dict[int, int] | None = None,
    ) -> None:
        self._op_name = op_name
        self._step = step
        self._periodic = periodic
        self._periodic_epoch = 0
        self._reply_senders: dict[int, frozenset[int]] | None = None
        self._last_completion_skipped = False
        self._transfer_barriers: dict[int, ArrivalBarrier] = {
            transfer_code: ArrivalBarrier(count)
            for transfer_code, count in expected_transfers.items()
        }
        self._dynamic_transfer_max: dict[int, int] = (
            {
                code: max_count
                for code, max_count in (dynamic_expected_transfers or {}).items()
                if code in self._transfer_barriers and max_count > 0
            }
            if not periodic
            else {}
        )
        self._bound_transfer_counts: dict[int, int] = {}
        self._control_arg_barriers: dict[str, ArrivalBarrier] = {
            name: ArrivalBarrier(1) for name in expected_states
        }
        self._ordering_barriers: dict[int, ArrivalBarrier] = {
            code: ArrivalBarrier(count)
            for code, count in (expected_orderings or {}).items()
        }
        dependency_codes = (
            {transfer_code: transfer_code for transfer_code in expected_transfers}
            if transfer_dependencies is None
            else dict(transfer_dependencies)
        )
        if set(dependency_codes) != set(expected_transfers):
            raise ValueError(
                f"OperatorInputBarrier {op_name}:{step} transfer dependency keys must "
                "exactly match expected transfer codes."
            )
        grouped: dict[int, list[int]] = {}
        for transfer_code, dependency_code in dependency_codes.items():
            grouped.setdefault(dependency_code, []).append(transfer_code)
        self._dependency_transfer_codes = {
            dependency_code: tuple(sorted(transfer_codes))
            for dependency_code, transfer_codes in grouped.items()
        }
        condition_counts = (
            {}
            if expected_dependency_decisions is None
            else expected_dependency_decisions
        )
        transfer_dependency_codes = set(self._dependency_transfer_codes)
        ordering_dependency_codes = set(self._ordering_barriers)
        overlapping_dependencies = transfer_dependency_codes.intersection(
            ordering_dependency_codes
        )
        if overlapping_dependencies:
            raise ValueError(
                f"OperatorInputBarrier {op_name}:{step} dependencies cannot be both tensor "
                f"and ordering dependencies: {sorted(overlapping_dependencies)}."
            )
        self._dependency_decision_barriers: dict[int, _DependencyDecisionBarrier] = {
            dependency_code: _DependencyDecisionBarrier(expected_count)
            for dependency_code, expected_count in condition_counts.items()
        }
        self._dependency_codes = tuple(
            sorted(
                transfer_dependency_codes
                | ordering_dependency_codes
                | set(self._dependency_decision_barriers)
            )
        )
        # Combined completion event (one-shot mode only)
        self._combined = asyncio.Event()
        if not periodic:
            self._check()

    @property
    def transfer_progress(self) -> dict[int, str]:
        return {
            transfer_code: f"{barrier.count}/{barrier.target}"
            for transfer_code, barrier in self._transfer_barriers.items()
        }

    # ------------------------------------------------------------------
    # Arrival notification
    # ------------------------------------------------------------------

    def set_periodic_target(self, target: int) -> None:
        for b in self._transfer_barriers.values():
            b._n = target
        for b in self._control_arg_barriers.values():
            b._n = target
        for b in self._ordering_barriers.values():
            b._n = target

    def transfer_arrived(
        self, transfer_code: int, current_step: int | None = None
    ) -> bool:
        barrier = self._transfer_barriers.get(transfer_code)
        if barrier is not None:
            fired = barrier.arrive()
            if logger.isEnabledFor(logging.DEBUG):
                step_to_log = current_step if current_step is not None else self._step
                logger.debug(
                    f"[OperatorInputBarrier {self._op_name}:{step_to_log}] TRANSFER ARRIVED: "
                    f"transfer_code={transfer_code}, count={barrier.count}/{barrier.target}, "
                    f"fired={fired}"
                )
            return self._check(current_step=current_step)
        else:
            logger.warning(
                f"[OperatorInputBarrier] UNEXPECTED TRANSFER: transfer_code={transfer_code}, "
                f"expected={list(self._transfer_barriers)}"
            )
        return False

    def control_arg_arrived(self, name: str, current_step: int | None = None) -> bool:
        """Record state data arriving for `name`. Returns True if barrier just fired."""
        barrier = self._control_arg_barriers.get(name)
        if barrier is not None:
            fired = barrier.arrive()
            if logger.isEnabledFor(logging.DEBUG):
                step_to_log = current_step if current_step is not None else self._step
                logger.debug(
                    f"[OperatorInputBarrier {self._op_name}:{step_to_log}] STATE ARRIVED: name={name}, count={barrier.count}/{barrier.target}, fired={fired}"
                )
            return self._check(current_step=current_step)
        else:
            logger.warning(
                f"[OperatorInputBarrier {self._op_name}:{self._step}] UNEXPECTED STATE: name={name}, expected={list(self._control_arg_barriers.keys())}"
            )
        return False

    def ordering_arrived(
        self, dependency_code: int, current_step: int | None = None
    ) -> bool:
        barrier = self._ordering_barriers.get(dependency_code)
        if barrier is None:
            raise ValueError(
                f"[OperatorInputBarrier {self._op_name}:{self._step}] Unexpected ordering "
                f"dependency code={dependency_code}; "
                f"expected={list(self._ordering_barriers)}."
            )
        barrier.arrive()
        return self._check(current_step=current_step)

    def ordering_expected_count(self, dependency_code: int) -> int:
        barrier = self._ordering_barriers.get(dependency_code)
        if barrier is None:
            raise ValueError(
                f"[OperatorInputBarrier {self._op_name}:{self._step}] Unexpected ordering "
                f"dependency code={dependency_code}."
            )
        return barrier.target

    def dependency_decision_arrived(
        self,
        dependency_code: int,
        decision: DependencyDecision,
        expected_count: int,
        current_step: int | None = None,
    ) -> bool:
        if dependency_code not in self._dependency_codes:
            raise ValueError(
                f"[OperatorInputBarrier {self._op_name}:{self._step}] Unexpected dependency "
                "decision "
                f"dependency code={dependency_code}."
            )
        barrier = self._dependency_decision_barriers.get(dependency_code)
        if barrier is None:
            if decision is not DependencyDecision.SKIP:
                raise ValueError(
                    f"[OperatorInputBarrier {self._op_name}:{self._step}] Unconditional "
                    f"dependency code={dependency_code} can only receive propagated "
                    "SKIP decision."
                )
            barrier = _DependencyDecisionBarrier(expected_count)
            self._dependency_decision_barriers[dependency_code] = barrier
        if barrier.expected_count != expected_count:
            raise ValueError(
                f"[OperatorInputBarrier {self._op_name}:{self._step}] Dependency decision expected "
                f"count mismatch for dependency_code={dependency_code}: "
                f"frame={expected_count} declared={barrier.expected_count}."
            )
        barrier.arrive(decision)
        return self._check(current_step=current_step)

    def dependency_decision_expected_count(self, dependency_code: int) -> int | None:
        barrier = self._dependency_decision_barriers.get(dependency_code)
        return None if barrier is None else barrier.expected_count

    def is_skipped(self) -> bool:
        return any(
            barrier.is_done and barrier.decision is DependencyDecision.SKIP
            for barrier in self._dependency_decision_barriers.values()
        )

    def transfer_expected_count(self, transfer_code: int) -> int:
        barrier = self._transfer_barriers.get(transfer_code)
        if barrier is None:
            raise ValueError(
                f"[OperatorInputBarrier {self._op_name}:{self._step}] Unexpected "
                f"transfer_code={transfer_code}; "
                f"expected={list(self._transfer_barriers)}."
            )
        return barrier.target

    def bind_reply_senders(self, code: int, ranks: frozenset[int]) -> None:
        if self._reply_senders is None:
            self._reply_senders = {}
        if code in self._reply_senders:
            raise ValueError(f"duplicate request binding for transfer {code}")
        self._set_transfer_count(code, len(ranks))
        self._reply_senders[code] = ranks

    def accepts_reply(self, code: int, rank: int) -> bool:
        return self._reply_senders is not None and rank in self._reply_senders.get(
            code, ()
        )

    def validate_transfer_expected_count(
        self, transfer_code: int, expected_count: int, *, step: int | None = None
    ) -> None:
        declared_count = self.transfer_expected_count(transfer_code)
        actual_step = self._step if step is None else step
        max_count = self._dynamic_transfer_max.get(transfer_code)
        if max_count is None:
            if expected_count != declared_count:
                raise ValueError(
                    f"[WorkerMailbox] Tensor expected count mismatch: "
                    f"op={self._op_name} transfer_code={transfer_code} "
                    f"step={actual_step} frame={expected_count} "
                    f"declared={declared_count}."
                )
            return
        bound_count = self._bound_transfer_counts.get(transfer_code)
        if bound_count is not None:
            if expected_count != bound_count:
                raise ValueError(
                    f"[WorkerMailbox] Tensor expected count mismatch: "
                    f"op={self._op_name} transfer_code={transfer_code} "
                    f"step={actual_step} frame={expected_count} "
                    f"declared={bound_count}."
                )
            return
        if expected_count <= 0 or expected_count > max_count:
            raise ValueError(
                f"[WorkerMailbox] Tensor expected count mismatch: "
                f"op={self._op_name} transfer_code={transfer_code} "
                f"step={actual_step} frame={expected_count} "
                f"max_declared={max_count}."
            )

    def bind_transfer_expected_count(
        self, transfer_code: int, expected_count: int
    ) -> None:
        if transfer_code not in self._dynamic_transfer_max:
            return
        bound = self._bound_transfer_counts.get(transfer_code)
        if bound is not None:
            if bound != expected_count:
                raise ValueError(
                    f"[WorkerMailbox] Tensor expected count mismatch: "
                    f"op={self._op_name} transfer_code={transfer_code} "
                    f"step={self._step} frame={expected_count} declared={bound}."
                )
            return
        self._set_transfer_count(transfer_code, expected_count)
        self._bound_transfer_counts[transfer_code] = expected_count

    def _set_transfer_count(self, transfer_code: int, expected_count: int) -> None:
        existing = self._transfer_barriers[transfer_code]
        if existing.count != 0:
            raise ValueError(
                f"[WorkerMailbox] Cannot rebind active transfer barrier "
                f"op={self._op_name} transfer_code={transfer_code} step={self._step}."
            )
        if existing.target != expected_count:
            self._transfer_barriers[transfer_code] = ArrivalBarrier(expected_count)

    # ------------------------------------------------------------------
    # Completion query
    # ------------------------------------------------------------------

    def _check(self, current_step: int | None = None) -> bool:
        if not self._periodic and self._combined.is_set():
            return False

        def arrival_is_done(barrier: ArrivalBarrier) -> bool:
            if not self._periodic:
                return barrier.is_done()
            return barrier.count >= barrier.target * (self._periodic_epoch + 1)

        dependencies_ok = True
        for dependency_code in self._dependency_codes:
            decision_barrier = self._dependency_decision_barriers.get(dependency_code)
            if decision_barrier is not None and not decision_barrier.is_done:
                dependencies_ok = False
                break
            if (
                decision_barrier is not None
                and decision_barrier.decision is DependencyDecision.SKIP
            ):
                continue
            transfer_codes = self._dependency_transfer_codes.get(dependency_code, ())
            if not all(
                arrival_is_done(self._transfer_barriers[transfer_code])
                for transfer_code in transfer_codes
            ):
                dependencies_ok = False
                break
            ordering_barrier = self._ordering_barriers.get(dependency_code)
            if ordering_barrier is not None and not arrival_is_done(ordering_barrier):
                dependencies_ok = False
                break
        skipped = self.is_skipped()
        states_ok = skipped or all(
            arrival_is_done(b) for b in self._control_arg_barriers.values()
        )
        if dependencies_ok and states_ok:
            if logger.isEnabledFor(logging.DEBUG):
                step_to_log = current_step if current_step is not None else self._step
                logger.debug(
                    f"[OperatorInputBarrier {self._op_name}:{step_to_log}] FIRED."
                )
            self._last_completion_skipped = skipped
            if self._periodic:
                self._combined.set()
                self._combined = asyncio.Event()
                self._periodic_epoch += 1
                for barrier in self._dependency_decision_barriers.values():
                    barrier.reset()
                return True
            self._combined.set()
            return True

        if logger.isEnabledFor(logging.DEBUG):
            step_to_log = current_step if current_step is not None else self._step
            waiting_transfers = [
                transfer_code
                for transfer_code, barrier in self._transfer_barriers.items()
                if not arrival_is_done(barrier)
            ]
            waiting_states = [
                n
                for n, b in self._control_arg_barriers.items()
                if not arrival_is_done(b)
            ]
            logger.debug(
                f"[OperatorInputBarrier {self._op_name}:{step_to_log}] NOT READY: "
                f"waiting_transfers={waiting_transfers}, waiting_states={waiting_states}"
            )
        return False

    def is_ready(self) -> bool:
        if self._periodic:
            return self._periodic_epoch > 0
        return self._combined.is_set()

    @property
    def last_completion_skipped(self) -> bool:
        return self._last_completion_skipped

    async def wait(self) -> None:
        await self._combined.wait()


@dataclass(slots=True)
class _DependencyDecisionBarrier:
    expected_count: int
    decision: DependencyDecision | None = None
    count: int = 0

    def __post_init__(self) -> None:
        if self.expected_count <= 0:
            raise ValueError(
                f"Dependency decision expected_count must be positive, got {self.expected_count}."
            )

    @property
    def is_done(self) -> bool:
        return self.count == self.expected_count

    def arrive(self, decision: DependencyDecision) -> None:
        if self.decision is not None and self.decision is not decision:
            raise DependencyDecisionMismatchError(
                f"Dependency decisions disagree: first={self.decision.name} "
                f"incoming={decision.name}."
            )
        if self.count >= self.expected_count:
            raise ValueError(
                "Dependency decision arrivals exceed the declared expected count."
            )
        self.decision = decision
        self.count += 1

    def reset(self) -> None:
        self.decision = None
        self.count = 0


# ---------------------------------------------------------------------------
# WorkerMailbox
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ParsedFrameEntry:
    transfer_code: int
    tensor_kind: TensorEntryKind
    meta_state: int
    expected_count: int
    entry_payloads: list[Any]
    payload_valid_counts: list[int]
    global_shape: tuple[int, ...] | None
    compact_params: tuple[int, ...] | None
    arrival_metadata: dict[str, Any]
    pending_key: tuple[str, int, int, tuple[str, int]]


@dataclass
class MailboxStepState:
    control_args: dict[str, Any] = field(default_factory=dict)
    transfer_slots: dict[
        int, dict[tuple[str, int], list[TransportShardView | TransportTensor]]
    ] = field(default_factory=dict)
    transfer_arrivals: dict[int, dict[tuple[str, int], dict[str, Any]]] = field(
        default_factory=dict
    )
    sink_absorbed_counts: dict[int, int] = field(default_factory=dict)
    ordering_arrivals: dict[int, set[tuple[str, int]]] = field(default_factory=dict)
    dependency_decision_arrivals: dict[
        int, dict[tuple[str, int], DependencyDecision]
    ] = field(default_factory=dict)


class WorkerMailbox:
    """
    Mailbox for caching incoming data in an SPMD Worker.

    Control plane (state):
        {op_type → {name → {step → data}}}

    Data plane (tensors):
        {op_type → {name → {step → {rank → (data, meta)}}}}

    Completion tracking:
        One OperatorInputBarrier per (op_type, step), registered via declare_step().
        When a step becomes ready, the on_ready callback registered via
        set_ready_callback() is called immediately — no external polling.

    """

    def __init__(self) -> None:
        self._states: dict[str, dict[int, MailboxStepState]] = {}
        self.receipt_sources: dict[int, ReceiptSource] = {}

        # Completion barriers: {op_name: {step: OperatorInputBarrier}}
        self._barriers: dict[str, dict[int, OperatorInputBarrier]] = {}

        # Called with (op_name, step) when a step barrier fires
        self._on_ready: Callable[[str, int], None] | None = None

        # Periodic mode state: {op_name: current_virtual_step}
        self._periodic_steps: dict[str, int] = {}
        # Mapping from periodic op to its perpetual barrier
        self._periodic_barriers: dict[str, OperatorInputBarrier] = {}
        self._periodic_skipped_steps: dict[str, set[int]] = {}

        # Expected counts for satisfying staleness: {op_name: {transfer_code: expected_count}}
        self._expected_transfer_counts: dict[str, dict[int, int]] = {}
        self._placement_coordinator: MailboxPlacementHook | None = None
        self._pending_arrivals: set[tuple[str, int, int, tuple[str, int]]] = set()

        self._lock = asyncio.Lock()

    def set_placement_coordinator(
        self, coordinator: MailboxPlacementHook | None
    ) -> None:
        self._placement_coordinator = coordinator

    @property
    def active_barrier_count(self) -> int:
        return sum(len(step_map) for step_map in self._barriers.values()) + len(
            self._periodic_barriers
        )

    @property
    def buffered_shard_count(self) -> int:
        total = 0
        for step_map in self._states.values():
            for state in step_map.values():
                for sender_map in state.transfer_slots.values():
                    for shards in sender_map.values():
                        total += len(shards)
        return total

    def is_periodic_op(self, op_name: str) -> bool:
        return op_name in self._periodic_barriers

    # ------------------------------------------------------------------
    # Step barrier lifecycle
    # ------------------------------------------------------------------

    def _get_step_state(self, op_name: str, step: int) -> MailboxStepState:
        return self._states.setdefault(op_name, {}).setdefault(step, MailboxStepState())

    def set_ready_callback(self, callback: Callable[[str, int], None]) -> None:
        """
        Register a callback fired when a step becomes ready.

        The callback is invoked inside the asyncio.Lock, synchronously —
        use asyncio.create_task() inside it for non-blocking work.

        Args:
            callback: callable(op_name, step)
        """
        self._on_ready = callback

    def _step_completed(
        self, op_name: str, step: int, barrier: OperatorInputBarrier
    ) -> None:
        if op_name in self._periodic_barriers:
            if barrier.last_completion_skipped:
                self._periodic_skipped_steps.setdefault(op_name, set()).add(step)
            self._periodic_steps[op_name] += 1
        if self._on_ready:
            self._on_ready(op_name, step)

    def declare_step(
        self,
        op_name: str,
        step: int,
        expected_transfers: dict[int, int],
        expected_states: list[str],
        barrier_config: InputBarrierConfig | None = None,
        expected_orderings: dict[int, int] | None = None,
        transfer_dependencies: dict[int, int] | None = None,
        expected_dependency_decisions: dict[int, int] | None = None,
        dynamic_expected_transfers: dict[int, int] | None = None,
    ) -> None:
        """
        Declare the expected arrivals for a step.

        Must be called before the first tensor frame or control argument for
        that step.

        Args:
            op_name: Operation name
            step: Execution step (ignored for periodic ops)
            expected_transfers: {transfer_code: required_shard_count}
            expected_states: list of required state names
            barrier_config: Configuration for the step barrier
        """
        from fluxway.common.graph.policy import InputBarrierType

        is_periodic = (
            barrier_config.type == InputBarrierType.PERIODIC
            if barrier_config
            else False
        )

        ordering_counts = {} if expected_orderings is None else expected_orderings
        condition_counts = (
            {}
            if expected_dependency_decisions is None
            else expected_dependency_decisions
        )
        dependency_codes = (
            {transfer_code: transfer_code for transfer_code in expected_transfers}
            if transfer_dependencies is None
            else transfer_dependencies
        )
        self._expected_transfer_counts[op_name] = expected_transfers

        if is_periodic:
            if op_name not in self._periodic_barriers:
                from fluxway.common.graph.policy import PeriodicInputBarrierConfig

                if not isinstance(barrier_config, PeriodicInputBarrierConfig):
                    raise TypeError(
                        f"Periodic operator {op_name!r} requires PeriodicInputBarrierConfig, "
                        f"got {type(barrier_config).__name__}."
                    )
                self._periodic_barriers[op_name] = OperatorInputBarrier(
                    op_name,
                    -1,
                    expected_transfers,
                    expected_states,
                    ordering_counts,
                    dependency_codes,
                    condition_counts,
                    periodic=True,
                )
                self._periodic_barriers[op_name].set_periodic_target(barrier_config.n)

                self._periodic_steps[op_name] = 0
            return

        if op_name in self._barriers and step in self._barriers[op_name]:
            old_b = self._barriers[op_name][step]
            logger.warning(
                f"[WorkerMailbox] DUPLICATE declare_step: op={op_name}, step={step}. "
                f"Progress: {old_b.transfer_progress}"
            )

        barrier = OperatorInputBarrier(
            op_name,
            step,
            expected_transfers,
            expected_states,
            ordering_counts,
            dependency_codes,
            condition_counts,
            dynamic_expected_transfers=dynamic_expected_transfers,
        )
        self._barriers.setdefault(op_name, {})[step] = barrier
        logger.debug(
            f"[WorkerMailbox] declare_step: op={op_name}, step={step}, "
            f"expected_transfers={expected_transfers}, expected_states={expected_states}"
        )

        # Check if any data for THIS EXACT step has already arrived.
        # This prevents progress loss if declare_step is called after some deposit_* calls.
        if expected_transfers:
            for transfer_code in expected_transfers:
                state = self._states.get(op_name, {}).get(step)
                transfer_arrivals = (
                    state.transfer_arrivals.get(transfer_code, {}) if state else {}
                )
                for _ in transfer_arrivals:
                    barrier.transfer_arrived(transfer_code)
        # Check for states
        for name in expected_states:
            state = self._states.get(op_name, {}).get(step)
            if state and name in state.control_args:
                barrier.control_arg_arrived(name)
        state = self._states.get(op_name, {}).get(step)
        if state is not None:
            for dependency_code, ordering_senders in state.ordering_arrivals.items():
                for _ in ordering_senders:
                    barrier.ordering_arrived(dependency_code)
            for (
                dependency_code,
                decision_senders,
            ) in state.dependency_decision_arrivals.items():
                expected_count = condition_counts.get(dependency_code)
                for decision in decision_senders.values():
                    barrier.dependency_decision_arrived(
                        dependency_code,
                        decision,
                        (
                            len(decision_senders)
                            if expected_count is None
                            else expected_count
                        ),
                    )

        # In case expected counts are all zero the barrier is already ready
        if barrier.is_ready() and self._on_ready:
            self._on_ready(op_name, step)

    # ------------------------------------------------------------------
    # Control plane — state data
    # ------------------------------------------------------------------

    def _resolve_step_and_barrier(
        self, op_name: str, step: int
    ) -> tuple[int, OperatorInputBarrier | None, bool]:
        if op_name in self._periodic_barriers:
            return self._periodic_steps[op_name], self._periodic_barriers[op_name], True
        return step, self._barriers.get(op_name, {}).get(step), False

    def _restore_fallback_shards(
        self,
        op_name: str,
        transfer_code: int,
        actual_step: int,
        fallback_shards: tuple[tuple[tuple[str, int], TransportShardView], ...],
    ) -> None:
        slot = self._buffered_transfer_slot(op_name, transfer_code, actual_step)
        for fallback_key, fallback_view in fallback_shards:
            slot[fallback_key] = [fallback_view]
        self._get_step_state(op_name, actual_step).sink_absorbed_counts.pop(
            transfer_code, None
        )

    async def deposit_control_arguments(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> None:
        """Cache state data and notify the step barrier."""
        if len(names) != len(values):
            raise ValueError("names and values must have the same length")

        async with self._lock:
            actual_step, barrier, _ = self._resolve_step_and_barrier(op_name, step)

            any_fired = False
            for name, data in zip(names, values, strict=True):
                state = self._get_step_state(op_name, actual_step)
                state.control_args[name] = data
                if barrier is not None:
                    if barrier.control_arg_arrived(name, current_step=actual_step):
                        any_fired = True

            if any_fired and barrier is not None:
                self._step_completed(op_name, actual_step, barrier)
        logger.debug(
            "Mailbox deposit_control_arguments: op=%s names=%s step=%d",
            op_name,
            names,
            step,
        )

    async def deposit_ordering(
        self,
        op_name: str,
        dependency_code: int,
        step: int,
        *,
        sender_id: str,
        rank: int,
        expected_count: int,
    ) -> int:
        async with self._lock:
            actual_step, barrier, _ = self._resolve_step_and_barrier(op_name, step)
            if barrier is None:
                raise ValueError(
                    f"[WorkerMailbox] Cannot deposit ordering before declare_step: "
                    f"op={op_name} dependency_code={dependency_code} step={step}."
                )
            declared_count = barrier.ordering_expected_count(dependency_code)
            if expected_count != declared_count:
                raise ValueError(
                    f"[WorkerMailbox] Ordering expected count mismatch: op={op_name} "
                    f"dependency_code={dependency_code} step={actual_step} "
                    f"frame={expected_count} declared={declared_count}."
                )
            state = self._get_step_state(op_name, actual_step)
            arrivals = state.ordering_arrivals.setdefault(dependency_code, set())
            sender = (sender_id, rank)
            if sender in arrivals:
                raise ValueError(
                    f"[WorkerMailbox Error] DUPLICATE ORDERING RECEIVED: "
                    f"op={op_name} dependency_code={dependency_code} "
                    f"step={actual_step} sender={sender_id}:{rank}."
                )
            arrivals.add(sender)
            fired = barrier.ordering_arrived(dependency_code, current_step=actual_step)
            if fired:
                self._step_completed(op_name, actual_step, barrier)
            return self._get_size_lock_free()

    async def deposit_dependency_decision(
        self,
        op_name: str,
        dependency_code: int,
        step: int,
        *,
        sender_id: str,
        rank: int,
        expected_count: int,
        decision: DependencyDecision,
    ) -> int:
        if not isinstance(decision, DependencyDecision):
            raise TypeError(
                f"decision must be DependencyDecision, got {type(decision).__name__}."
            )
        async with self._lock:
            actual_step, barrier, _ = self._resolve_step_and_barrier(op_name, step)
            if barrier is None:
                raise ValueError(
                    "[WorkerMailbox] Cannot deposit dependency decision before "
                    "declare_step: "
                    f"op={op_name} dependency_code={dependency_code} step={step}."
                )
            declared_count = barrier.dependency_decision_expected_count(dependency_code)
            if declared_count is not None and expected_count != declared_count:
                raise ValueError(
                    f"[WorkerMailbox] Dependency decision expected count mismatch: op={op_name} "
                    f"dependency_code={dependency_code} step={actual_step} "
                    f"frame={expected_count} declared={declared_count}."
                )
            state = self._get_step_state(op_name, actual_step)
            arrivals = state.dependency_decision_arrivals.setdefault(
                dependency_code, {}
            )
            sender = (sender_id, rank)
            if sender in arrivals:
                raise ValueError(
                    f"[WorkerMailbox Error] DUPLICATE DEPENDENCY DECISION RECEIVED: "
                    f"op={op_name} dependency_code={dependency_code} "
                    f"step={actual_step} sender={sender_id}:{rank}."
                )
            fired = barrier.dependency_decision_arrived(
                dependency_code,
                decision,
                expected_count,
                current_step=actual_step,
            )
            arrivals[sender] = decision
            if fired:
                self._step_completed(op_name, actual_step, barrier)
            return self._get_size_lock_free()

    async def get_control_argument(
        self, op_name: str, name: str, step: int
    ) -> Any | None:
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            return state.control_args.get(name) if state else None

    async def get_all_control_arguments(
        self, op_name: str, step: int
    ) -> dict[str, Any]:
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            return dict(state.control_args) if state else {}

    async def has_control_argument(self, op_name: str, name: str, step: int) -> bool:
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            return name in state.control_args if state else False

    # ------------------------------------------------------------------
    # Data plane — tensor shards
    # ------------------------------------------------------------------

    def _buffered_transfer_slot(
        self, op_name: str, transfer_code: int, step: int
    ) -> dict[tuple[str, int], list[TransportShardView | TransportTensor]]:
        state = self._get_step_state(op_name, step)
        return state.transfer_slots.setdefault(transfer_code, {})

    def _transfer_arrival_slot(
        self, op_name: str, transfer_code: int, step: int
    ) -> dict[tuple[str, int], dict[str, Any]]:
        state = self._get_step_state(op_name, step)
        return state.transfer_arrivals.setdefault(transfer_code, {})

    def bind_reply_senders(
        self, op_name: str, step: int, code: int, ranks: frozenset[int]
    ) -> None:
        source = self.receipt_sources[code]
        barrier = self._get_barrier(op_name, step)
        if (
            barrier is None
            or source.op_name != op_name
            or code == source.completion.request_code
            or not ranks
            or min(ranks) < 0
            or max(ranks) >= source.world_size
        ):
            raise ValueError(
                f"invalid request binding for {op_name}:{step} transfer {code}"
            )
        barrier.bind_reply_senders(code, ranks)

    def validate_receipt_frame(
        self,
        sender_id: str,
        frame: TransportFrame,
        completed_steps: dict[str, int] | None = None,
    ) -> None:
        rank = int(frame.frame_i32[FRAME_SENDER_RANK])
        world = int(frame.frame_i32[FRAME_SENDER_WORLD_SIZE])
        step = int(frame.frame_i32[FRAME_STEP])
        for entry in frame.entry_i32:
            code = int(entry[ENTRY_ROUTE_CODE])
            source = self.receipt_sources.get(code)
            if source is None:
                continue
            if completed_steps is not None and step < completed_steps[source.op_name]:
                raise ValueError(f"late receipt frame for {source.op_name}:{step}")
            if (
                sender_id != source.spmd_id
                or world != source.world_size
                or not 0 <= rank < world
            ):
                raise ValueError(
                    f"unexpected receipt sender for transfer {code} from {sender_id}:{rank}"
                )
            count = int(
                frame.payload_i32[entry[ENTRY_PAYLOAD_BEGIN], PAYLOAD_REPLY_COUNT]
            )
            if code == source.completion.request_code:
                kind = entry_tensor_kind(int(entry[ENTRY_STATE_FLAGS]))
                if kind == TensorEntryKind.TENSOR:
                    valid = 0 < count <= source.completion.server_count
                else:
                    valid = count in (0, 1)
                if not valid:
                    raise ValueError(
                        f"invalid reply count {count} for request transfer {code}"
                    )
                continue
            barrier = self._get_barrier(source.op_name, step)
            if barrier is None or not barrier.accepts_reply(code, rank):
                raise ValueError(
                    f"unbound reply sender {rank} for transfer {code} step {step}"
                )
            if count or int(
                entry[ENTRY_EXPECTED_COUNT]
            ) != barrier.transfer_expected_count(code):
                raise ValueError(f"unexpected receipt count for transfer {code}")

    async def deposit_transport_frame(
        self,
        op_name: str,
        sender_id: str,
        frame: TransportFrame,
        *,
        validated: bool = False,
    ) -> int:
        if not validated:
            frame.validate()
            if self.receipt_sources:
                self.validate_receipt_frame(sender_id, frame)
        frame_flag = FrameFlag(int(frame.frame_i32[FRAME_FLAGS]))
        if frame_flag is not FrameFlag.TENSOR_TRANSFER:
            raise ValueError(
                "WorkerMailbox.deposit_transport_frame requires FrameFlag.TENSOR_TRANSFER, "
                f"got {frame_flag.name}."
            )
        step = int(frame.frame_i32[FRAME_STEP])
        rank = int(frame.frame_i32[FRAME_SENDER_RANK])
        sender_world_size = int(frame.frame_i32[FRAME_SENDER_WORLD_SIZE])
        key = (sender_id, rank)

        parsed_entries: list[_ParsedFrameEntry] = []
        offload_indices: list[int] = []
        pending_keys: list[tuple[str, int, int, tuple[str, int]]] = []

        async with self._lock:
            actual_step, barrier, is_periodic = self._resolve_step_and_barrier(
                op_name, step
            )
            if barrier is None:
                raise ValueError(
                    f"[WorkerMailbox] Cannot deposit tensor frame before "
                    f"declare_step: op={op_name} step={step}."
                )

            existing_state = self._states.get(op_name, {}).get(actual_step)
            seen_transfer_codes: set[int] = set()
            for idx, entry in enumerate(frame.entry_i32):
                transfer_code = int(entry[ENTRY_ROUTE_CODE])
                state_flags = int(entry[ENTRY_STATE_FLAGS])
                meta_state = entry_layout_state(state_flags)
                tensor_kind = TensorEntryKind(entry_tensor_kind(state_flags))
                expected_count = int(entry[ENTRY_EXPECTED_COUNT])
                source_step = step
                if expected_count <= 0:
                    raise ValueError(
                        f"[WorkerMailbox Error] Invalid ENTRY_EXPECTED_COUNT={expected_count}: "
                        f"op={op_name} transfer_code={transfer_code} step={actual_step} "
                        f"sender={sender_id}:{rank}."
                    )
                barrier.validate_transfer_expected_count(
                    transfer_code, expected_count, step=actual_step
                )
                payload_begin = int(entry[ENTRY_PAYLOAD_BEGIN])
                payload_count = int(entry[ENTRY_PAYLOAD_COUNT])
                compact_begin = int(entry[ENTRY_COMPACT_BEGIN])
                compact_count = 4 if meta_state & LAYOUT_FLAG_COMPACT_ORIGIN else 0
                global_shape_begin = int(entry[ENTRY_GLOBAL_SHAPE_BEGIN])
                global_shape_count = int(entry[ENTRY_GLOBAL_SHAPE_COUNT])

                need_payload_schema = tensor_kind is TensorEntryKind.ROUTING_MISS
                entry_payloads = []
                payload_valid_counts = []
                payload_schema = []
                for payload_row in frame.payload_i32[
                    payload_begin : payload_begin + payload_count
                ]:
                    role = PayloadRole(int(payload_row[PAYLOAD_ROLE]))
                    if role in (
                        PayloadRole.VALUES,
                        PayloadRole.RAGGED_LENGTHS,
                        PayloadRole.ORIGIN,
                    ):
                        segment_idx = int(payload_row[PAYLOAD_SEGMENT_ARG_INDEX])
                        valid_count = int(payload_row[PAYLOAD_VALID_COUNT])
                        entry_payloads.append(frame.payload_segments[segment_idx])
                        payload_valid_counts.append(valid_count)
                        if need_payload_schema:
                            shape_begin = int(payload_row[PAYLOAD_SHAPE_BEGIN])
                            shape_count = int(payload_row[PAYLOAD_SHAPE_COUNT])
                            shape = tuple(
                                int(x)
                                for x in frame.shape_i32[
                                    shape_begin : shape_begin + shape_count
                                ]
                            )
                            payload_schema.append(
                                {
                                    "role": int(role),
                                    "dtype": dtype_from_code(
                                        int(payload_row[PAYLOAD_DTYPE])
                                    ),
                                    "shape": shape,
                                    "valid_count": valid_count,
                                    "ndim": int(payload_row[PAYLOAD_NDIM]),
                                }
                            )

                if not entry_payloads:
                    raise ValueError(
                        f"[WorkerMailbox Error] Transport frame entry has no payload schema: "
                        f"op={op_name} transfer_code={transfer_code} "
                        f"step={actual_step} "
                        f"sender={sender_id}:{rank} tensor_kind={tensor_kind.name}."
                    )

                arrival_slot = (
                    existing_state.transfer_arrivals.get(transfer_code)
                    if existing_state is not None
                    else None
                )
                pending_key = (op_name, transfer_code, actual_step, key)
                if (
                    (arrival_slot is not None and key in arrival_slot)
                    or pending_key in self._pending_arrivals
                    or transfer_code in seen_transfer_codes
                ):
                    raise ValueError(
                        f"[WorkerMailbox Error] DUPLICATE SHARD RECEIVED: "
                        f"op={op_name} transfer_code={transfer_code} "
                        f"step={actual_step} "
                        f"sender={sender_id} rank={rank}."
                    )
                seen_transfer_codes.add(transfer_code)

                compact_params = None
                if compact_count:
                    compact_params = tuple(
                        int(x)
                        for x in frame.compact_i64[
                            compact_begin : compact_begin + compact_count
                        ]
                    )
                global_shape = None
                if global_shape_count:
                    global_shape = tuple(
                        int(x)
                        for x in frame.global_shape_i64[
                            global_shape_begin : global_shape_begin + global_shape_count
                        ]
                    )
                arrival_metadata = {
                    "tensor_kind": tensor_kind,
                    "meta_state": meta_state,
                    "payload_schema": tuple(payload_schema),
                    "global_shape": global_shape,
                    "compact_params": compact_params,
                    "sender_world_size": sender_world_size,
                    "expected_count": expected_count,
                    "source_step": source_step,
                    "coherence_epoch": int(entry[ENTRY_AUX]),
                }

                reply_count = int(frame.payload_i32[payload_begin, PAYLOAD_REPLY_COUNT])
                if reply_count:
                    arrival_metadata["reply_count"] = reply_count
                if tensor_kind is TensorEntryKind.TENSOR:
                    self._validate_tensor_shard_payloads(
                        op_name=op_name,
                        transfer_code=transfer_code,
                        step=actual_step,
                        sender_id=sender_id,
                        rank=rank,
                        payloads=entry_payloads,
                        counts=payload_valid_counts,
                        meta_state=meta_state,
                        compact_desc_params=compact_params,
                    )

                parsed_entries.append(
                    _ParsedFrameEntry(
                        transfer_code=transfer_code,
                        tensor_kind=tensor_kind,
                        meta_state=meta_state,
                        expected_count=expected_count,
                        entry_payloads=entry_payloads,
                        payload_valid_counts=payload_valid_counts,
                        global_shape=global_shape,
                        compact_params=compact_params,
                        arrival_metadata=arrival_metadata,
                        pending_key=pending_key,
                    )
                )

                if (
                    not is_periodic
                    and self._placement_coordinator is not None
                    and tensor_kind is TensorEntryKind.TENSOR
                    and self._placement_coordinator.should_offload_ingest(
                        transfer_code, entry_payloads[0]
                    )
                ):
                    offload_indices.append(idx)

            if not offload_indices:
                return self._commit_frame_entries_locked(
                    op_name=op_name,
                    actual_step=actual_step,
                    barrier=barrier,
                    is_periodic=is_periodic,
                    sender_id=sender_id,
                    rank=rank,
                    sender_world_size=sender_world_size,
                    parsed_entries=parsed_entries,
                    offloaded_outcomes={},
                )

            for item in parsed_entries:
                barrier.bind_transfer_expected_count(
                    item.transfer_code, item.expected_count
                )
            for item in parsed_entries:
                self._pending_arrivals.add(item.pending_key)
                pending_keys.append(item.pending_key)

        offloaded_outcomes: dict[int, Any] = {}
        try:
            coordinator = self._placement_coordinator
            assert coordinator is not None

            def _run_offloaded() -> None:
                for idx in offload_indices:
                    item = parsed_entries[idx]
                    offloaded_outcomes[idx] = coordinator.try_ingest_frame_entry(
                        op_name=op_name,
                        transfer_code=item.transfer_code,
                        step=actual_step,
                        sender_id=sender_id,
                        sender_rank=rank,
                        sender_world_size=sender_world_size,
                        expected_count=item.expected_count,
                        payloads=item.entry_payloads,
                        valid_counts=item.payload_valid_counts,
                        meta_state=item.meta_state,
                        global_shape=item.global_shape,
                        compact_params=item.compact_params,
                    )

            await asyncio.to_thread(_run_offloaded)
        except BaseException:
            async with self._lock:
                current_barrier = (
                    self._periodic_barriers.get(op_name)
                    if is_periodic
                    else self._barriers.get(op_name, {}).get(actual_step)
                )
                if self._placement_coordinator is not None:
                    for idx, outcome in offloaded_outcomes.items():
                        item = parsed_entries[idx]
                        if current_barrier is not barrier:
                            if outcome.sink is not None:
                                self._placement_coordinator.discard_sink_if_matches(
                                    op_name,
                                    item.transfer_code,
                                    actual_step,
                                    outcome.sink,
                                )
                        else:
                            if outcome.fallback_shards:
                                self._restore_fallback_shards(
                                    op_name,
                                    item.transfer_code,
                                    actual_step,
                                    outcome.fallback_shards,
                                )
                            if outcome.handled and outcome.sink is not None:
                                restored = self._placement_coordinator.rollback_uncommitted_sender(
                                    op_name,
                                    item.transfer_code,
                                    actual_step,
                                    outcome.sink,
                                    sender_id=sender_id,
                                    sender_rank=rank,
                                )
                                if restored:
                                    self._restore_fallback_shards(
                                        op_name,
                                        item.transfer_code,
                                        actual_step,
                                        restored,
                                    )
                for pk in pending_keys:
                    self._pending_arrivals.discard(pk)
            raise

        async with self._lock:
            try:
                return self._commit_frame_entries_locked(
                    op_name=op_name,
                    actual_step=actual_step,
                    barrier=barrier,
                    is_periodic=is_periodic,
                    sender_id=sender_id,
                    rank=rank,
                    sender_world_size=sender_world_size,
                    parsed_entries=parsed_entries,
                    offloaded_outcomes=offloaded_outcomes,
                )
            finally:
                for pk in pending_keys:
                    self._pending_arrivals.discard(pk)

    def _commit_frame_entries_locked(
        self,
        *,
        op_name: str,
        actual_step: int,
        barrier: OperatorInputBarrier,
        is_periodic: bool,
        sender_id: str,
        rank: int,
        sender_world_size: int,
        parsed_entries: list[_ParsedFrameEntry],
        offloaded_outcomes: dict[int, Any],
    ) -> int:
        current_barrier = (
            self._periodic_barriers.get(op_name)
            if is_periodic
            else self._barriers.get(op_name, {}).get(actual_step)
        )
        if current_barrier is not barrier:
            if self._placement_coordinator is not None:
                for idx, outcome in offloaded_outcomes.items():
                    if outcome.sink is not None:
                        self._placement_coordinator.discard_sink_if_matches(
                            op_name,
                            parsed_entries[idx].transfer_code,
                            actual_step,
                            outcome.sink,
                        )
            return self._get_size_lock_free()

        key = (sender_id, rank)
        any_fired = False
        watermark = 0

        for item in parsed_entries:
            barrier.bind_transfer_expected_count(
                item.transfer_code, item.expected_count
            )

        for idx, item in enumerate(parsed_entries):
            transfer_code = item.transfer_code
            tensor_kind = item.tensor_kind
            meta_state = item.meta_state
            expected_count = item.expected_count
            entry_payloads = item.entry_payloads
            payload_valid_counts = item.payload_valid_counts
            global_shape = item.global_shape
            compact_params = item.compact_params
            arrival_metadata = item.arrival_metadata

            arrival_slot = self._transfer_arrival_slot(
                op_name, transfer_code, actual_step
            )

            if tensor_kind is TensorEntryKind.TENSOR:
                handled_by_sink = False
                if not is_periodic and self._placement_coordinator is not None:
                    outcome = (
                        offloaded_outcomes[idx]
                        if idx in offloaded_outcomes
                        else self._placement_coordinator.try_ingest_frame_entry(
                            op_name=op_name,
                            transfer_code=transfer_code,
                            step=actual_step,
                            sender_id=sender_id,
                            sender_rank=rank,
                            sender_world_size=sender_world_size,
                            expected_count=expected_count,
                            payloads=entry_payloads,
                            valid_counts=payload_valid_counts,
                            meta_state=meta_state,
                            global_shape=global_shape,
                            compact_params=compact_params,
                        )
                    )
                    if outcome.fallback_shards:
                        self._restore_fallback_shards(
                            op_name, transfer_code, actual_step, outcome.fallback_shards
                        )
                    if outcome.handled:
                        handled_by_sink = True
                        watermark = max(watermark, outcome.absorbed_rows)
                        sink_still_active = (
                            outcome.sink is None
                            or self._placement_coordinator.peek_sink(
                                op_name, transfer_code, actual_step
                            )
                            is outcome.sink
                        )
                        if sink_still_active:
                            step_state = self._get_step_state(op_name, actual_step)
                            step_state.sink_absorbed_counts[transfer_code] = (
                                step_state.sink_absorbed_counts.get(transfer_code, 0)
                                + 1
                            )
                        entry_payloads.clear()
                if not handled_by_sink:
                    watermark = max(
                        watermark,
                        self._deposit_buffered_shard_views(
                            op_name,
                            transfer_code,
                            actual_step,
                            sender_id,
                            rank,
                            sender_world_size,
                            entry_payloads,
                            payload_valid_counts,
                            meta_state=meta_state,
                            global_shape=global_shape,
                            compact_desc_params=list(compact_params)
                            if compact_params is not None
                            else None,
                            _validated=True,
                        ),
                    )
            elif (
                not is_periodic
                and tensor_kind
                in (
                    TensorEntryKind.ROUTING_MISS,
                    TensorEntryKind.COMPLETED_WITHOUT_TENSOR,
                )
                and self._placement_coordinator is not None
            ):
                fallback_shards = self._placement_coordinator.on_non_tensor_entry(
                    op_name,
                    transfer_code,
                    actual_step,
                    tensor_kind,
                )
                if fallback_shards:
                    self._restore_fallback_shards(
                        op_name, transfer_code, actual_step, fallback_shards
                    )

            arrival_slot[key] = arrival_metadata

            if barrier.transfer_arrived(transfer_code, current_step=actual_step):
                any_fired = True

        if any_fired:
            self._step_completed(op_name, actual_step, barrier)

        return max(watermark, self._get_size_lock_free())

    async def deposit_local_tensor(
        self,
        op_name: str,
        transfer_code: int,
        step: int,
        sender_id: str,
        rank: int,
        tensor: Any,
    ) -> int:
        async with self._lock:
            barrier = self._barriers.get(op_name, {}).get(step)
            if barrier is None:
                raise ValueError(
                    f"[WorkerMailbox] Cannot deposit local tensor before declare_step: "
                    f"op={op_name} transfer_code={transfer_code} step={step}."
                )
            expected = barrier.transfer_expected_count(transfer_code)
            if expected != 1:
                raise ValueError(
                    f"[WorkerMailbox] local_only tensor requires expected_count=1, "
                    f"op={op_name} transfer_code={transfer_code} step={step} "
                    f"expected={expected}."
                )
            key = (sender_id, rank)
            arrival_slot = self._transfer_arrival_slot(op_name, transfer_code, step)
            if key in arrival_slot:
                raise ValueError(
                    f"[WorkerMailbox Error] DUPLICATE LOCAL SHARD RECEIVED: "
                    f"op={op_name} transfer_code={transfer_code} step={step} "
                    f"sender={sender_id} rank={rank}."
                )

            if not isinstance(tensor, TransportTensor):
                raise TypeError(
                    "WorkerMailbox.deposit_local_tensor requires a TransportTensor, "
                    f"got {type(tensor).__name__}."
                )
            if tensor.source_step is None:
                raise ValueError(
                    "WorkerMailbox.deposit_local_tensor requires tensor.source_step, "
                    f"op={op_name} transfer_code={transfer_code} step={step} "
                    f"sender={sender_id}:{rank}."
                )
            values = tensor.flat_values
            backend = get_backend()
            shape = backend.shape(values)
            dtype = backend.dtype(values)
            data_count = tensor.routing_entity_count
            global_shape = tensor.global_shape
            arrival_slot[key] = {
                "tensor_kind": TensorEntryKind.TENSOR,
                "meta_state": 0,
                "payload_schema": (
                    {
                        "role": int(PayloadRole.VALUES),
                        "dtype": dtype,
                        "shape": shape,
                        "valid_count": data_count,
                        "ndim": len(shape),
                    },
                ),
                "global_shape": global_shape,
                "compact_params": None,
                "sender_world_size": 1,
                "expected_count": 1,
                "source_step": tensor.source_step,
            }
            state = self._get_step_state(op_name, step)
            state.transfer_slots.setdefault(transfer_code, {})[key] = [tensor]

            if (
                barrier.transfer_arrived(transfer_code, current_step=step)
                and self._on_ready
            ):
                self._on_ready(op_name, step)
            return data_count

    @staticmethod
    def _validate_tensor_shard_payloads(
        *,
        op_name: str,
        transfer_code: int,
        step: int,
        sender_id: str,
        rank: int,
        payloads: list[Any],
        counts: list[int],
        meta_state: int,
        compact_desc_params: list[int] | tuple[int, ...] | None,
    ) -> None:
        is_ragged = bool(meta_state & LAYOUT_FLAG_RAGGED)
        has_origin_indices = bool(meta_state & LAYOUT_FLAG_ORIGIN)
        has_compact_index = bool(meta_state & LAYOUT_FLAG_COMPACT_ORIGIN)
        expected_payload_count = 1
        if is_ragged:
            expected_payload_count += ragged_level_count(meta_state)
        if has_origin_indices or has_compact_index:
            expected_payload_count += 0 if has_compact_index else 1
        if len(payloads) != expected_payload_count:
            raise ValueError(
                f"[WorkerMailbox Error] payload count mismatch: op={op_name} "
                f"transfer_code={transfer_code} step={step} sender={sender_id}:{rank} "
                f"payloads={len(payloads)} expected={expected_payload_count}."
            )
        if len(counts) != len(payloads):
            raise ValueError(
                f"[WorkerMailbox Error] count count mismatch: op={op_name} "
                f"transfer_code={transfer_code} step={step} sender={sender_id}:{rank} "
                f"counts={len(counts)} payloads={len(payloads)}."
            )
        if has_compact_index and compact_desc_params is None:
            raise ValueError(
                f"[WorkerMailbox Error] missing compact metadata: op={op_name} "
                f"transfer_code={transfer_code} step={step} sender={sender_id}:{rank}."
            )

    def _deposit_buffered_shard_views(
        self,
        op_name: str,
        transfer_code: int,
        step: int,
        sender_id: str,
        rank: int,
        sender_world_size: int,
        payloads: list[Any],
        counts: list[int],
        meta_state: int,
        global_shape: tuple[int, ...] | None = None,
        compact_desc_params: list[int] | None = None,
        *,
        _validated: bool = False,
    ) -> int:
        if not _validated:
            self._validate_tensor_shard_payloads(
                op_name=op_name,
                transfer_code=transfer_code,
                step=step,
                sender_id=sender_id,
                rank=rank,
                payloads=payloads,
                counts=counts,
                meta_state=meta_state,
                compact_desc_params=compact_desc_params,
            )

        key = (sender_id, rank)
        self._buffered_transfer_slot(op_name, transfer_code, step)[key] = [
            TransportShardView(
                payloads=tuple(payloads),
                counts=tuple(count for count in counts),
                meta_state=meta_state,
                sender_world_size=sender_world_size,
                sender_rank=rank,
                global_shape=global_shape,
                compact_params=tuple(compact_desc_params)
                if compact_desc_params is not None
                else None,
            )
        ]

        # Debug Trace for barrier status
        barrier = self._barriers.get(op_name, {}).get(step)
        if barrier and logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                f"[WorkerMailbox] Shard stored: op={op_name} "
                f"transfer_code={transfer_code} step={step} rank={rank}"
            )
        return counts[0] if counts else 0

    async def get_all_tensor_shard_views(
        self, op_name: str, step: int
    ) -> dict[int, dict[tuple[str, int], list[TransportShardView | TransportTensor]]]:
        async with self._lock:
            expected_counts = self._expected_transfer_counts.get(op_name, {})
            barrier = self._get_barrier(op_name, step)
            state = self._states.get(op_name, {}).get(step)
            if state is None:
                return {}
            transfer_codes = expected_counts.keys() | state.transfer_slots.keys()
            result: dict[
                int, dict[tuple[str, int], list[TransportShardView | TransportTensor]]
            ] = {}
            for transfer_code in transfer_codes:
                slotted = state.transfer_slots.get(transfer_code)
                if not slotted:
                    continue
                target_count = (
                    barrier.transfer_expected_count(transfer_code)
                    if barrier is not None
                    and transfer_code in barrier._transfer_barriers
                    else expected_counts.get(transfer_code, 0)
                )
                arrived_count = len(slotted) + state.sink_absorbed_counts.get(
                    transfer_code, 0
                )
                if target_count > 0 and arrived_count < target_count:
                    raise ValueError(
                        f"[WorkerMailbox Error] Incomplete tensor shards for "
                        f"op={op_name} transfer_code={transfer_code} step={step}: "
                        f"arrived={arrived_count} expected={target_count}."
                    )
                result[transfer_code] = dict(slotted)
            return result

    def _get_barrier(self, op_name: str, step: int) -> OperatorInputBarrier | None:
        """Internal helper to get barrier."""
        if op_name in self._periodic_barriers:
            return self._periodic_barriers[op_name]
        return self._barriers.get(op_name, {}).get(step)

    async def get_tensor_shard_views(
        self, op_name: str, transfer_code: int, step: int
    ) -> dict[tuple[str, int], list[TransportShardView | TransportTensor]]:
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            return dict(state.transfer_slots.get(transfer_code, {})) if state else {}

    async def get_receipt_targets(
        self, op_name: str, step: int, inputs: tuple[int, ...]
    ) -> dict[int, ReceiptTargets] | None:
        if not inputs:
            return None
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            barrier = self._get_barrier(op_name, step)
            if state is None or barrier is None:
                raise ValueError(f"missing request state for {op_name}:{step}")
            result = {}
            for code in inputs:
                arrivals = state.transfer_arrivals.get(code)
                if arrivals is None or len(arrivals) != barrier.transfer_expected_count(
                    code
                ):
                    raise ValueError(
                        f"incomplete request arrivals for transfer {code} step {step}"
                    )
                counts = {}
                requesters = set()
                for (_, rank), meta in arrivals.items():
                    if count := meta.get("reply_count"):
                        counts[rank] = count
                        if meta["tensor_kind"] == TensorEntryKind.TENSOR:
                            requesters.add(rank)
                result[code] = ReceiptTargets(
                    MappingProxyType(counts), frozenset(requesters)
                )
            return result

    async def get_tensor_arrivals(
        self, op_name: str, transfer_code: int, step: int
    ) -> dict[tuple[str, int], dict[str, Any]]:
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            return dict(state.transfer_arrivals.get(transfer_code, {})) if state else {}

    async def get_tensor_shard_views_and_arrivals(
        self, op_name: str, transfer_code: int, step: int
    ) -> tuple[
        int,
        dict[tuple[str, int], list[TransportShardView | TransportTensor]],
        dict[tuple[str, int], dict[str, Any]],
    ]:
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            return self._snapshot_tensor_shard_views_and_arrivals(
                op_name, transfer_code, step, state
            )

    async def get_tensor_shard_views_and_arrivals_many(
        self,
        op_name: str,
        transfer_codes: list[int] | tuple[int, ...],
        step: int,
    ) -> list[
        tuple[
            int,
            dict[tuple[str, int], list[TransportShardView | TransportTensor]],
            dict[tuple[str, int], dict[str, Any]],
        ]
    ]:
        if len(transfer_codes) != len(set(transfer_codes)):
            raise ValueError(
                f"tensor snapshot transfer_codes must be unique: op={op_name} "
                f"step={step} transfer_codes={transfer_codes}."
            )
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            return [
                self._snapshot_tensor_shard_views_and_arrivals(
                    op_name, transfer_code, step, state
                )
                for transfer_code in transfer_codes
            ]

    @staticmethod
    def _snapshot_tensor_shard_views_and_arrivals(
        op_name: str,
        transfer_code: int,
        step: int,
        state: MailboxStepState | None,
    ) -> tuple[
        int,
        dict[tuple[str, int], list[TransportShardView | TransportTensor]],
        dict[tuple[str, int], dict[str, Any]],
    ]:
        shards = dict(state.transfer_slots.get(transfer_code, {})) if state else {}
        arrivals = dict(state.transfer_arrivals.get(transfer_code, {})) if state else {}
        source_steps = {
            int(metadata["source_step"])
            for metadata in arrivals.values()
            if "source_step" in metadata
        }
        if not source_steps:
            raise ValueError(
                f"[WorkerMailbox Error] missing source_step arrival metadata: "
                f"op={op_name} transfer_code={transfer_code} step={step}."
            )
        if len(source_steps) != 1:
            raise ValueError(
                f"[WorkerMailbox Error] mixed source_step arrival metadata: "
                f"op={op_name} transfer_code={transfer_code} step={step} "
                f"source_steps={sorted(source_steps)}."
            )
        return next(iter(source_steps)), shards, arrivals

    async def get_tensor_shard_count(
        self, op_name: str, transfer_code: int, step: int
    ) -> int:
        async with self._lock:
            state = self._states.get(op_name, {}).get(step)
            if state is None:
                return 0
            return len(
                state.transfer_slots.get(transfer_code, {})
            ) + state.sink_absorbed_counts.get(transfer_code, 0)

    # ------------------------------------------------------------------
    # Step readiness
    # ------------------------------------------------------------------

    def is_step_ready(self, op_name: str, step: int) -> bool:
        """Non-blocking: True if the step barrier has fired."""
        if op_name in self._periodic_steps:
            return step < self._periodic_steps[op_name]
        barrier = self._barriers.get(op_name, {}).get(step)
        return barrier is not None and barrier.is_ready()

    def is_step_skipped(self, op_name: str, step: int) -> bool:
        if op_name in self._periodic_steps:
            return step in self._periodic_skipped_steps.get(op_name, ())
        barrier = self._barriers.get(op_name, {}).get(step)
        return barrier is not None and barrier.is_skipped()

    async def snapshot(self) -> dict[str, Any]:
        async with self._lock:
            barriers = {
                op_name: {
                    str(step): {
                        "ready": barrier.is_ready(),
                        "transfer_progress": dict(barrier.transfer_progress),
                        "control_progress": {
                            name: f"{arg_barrier.count}/{arg_barrier.target}"
                            for name, arg_barrier in barrier._control_arg_barriers.items()
                        },
                    }
                    for step, barrier in step_map.items()
                }
                for op_name, step_map in self._barriers.items()
            }
            transfer_arrivals: dict[str, dict[str, dict[str, int]]] = {}
            transfer_slots: dict[str, dict[str, dict[str, int]]] = {}
            sink_absorbed_counts: dict[str, dict[str, dict[str, int]]] = {}
            for op_name, steps in self._states.items():
                transfer_arrivals[op_name] = {}
                transfer_slots[op_name] = {}
                sink_absorbed_counts[op_name] = {}
                for step, state in steps.items():
                    for (
                        transfer_code,
                        arrival_senders,
                    ) in state.transfer_arrivals.items():
                        transfer_arrivals[op_name].setdefault(str(transfer_code), {})[
                            str(step)
                        ] = len(arrival_senders)
                    for transfer_code, slot_senders in state.transfer_slots.items():
                        transfer_slots[op_name].setdefault(str(transfer_code), {})[
                            str(step)
                        ] = sum(len(x) for x in slot_senders.values())
                    for (
                        transfer_code,
                        absorbed_count,
                    ) in state.sink_absorbed_counts.items():
                        sink_absorbed_counts[op_name].setdefault(
                            str(transfer_code), {}
                        )[str(step)] = absorbed_count
            return {
                "barriers": barriers,
                "transfer_arrivals": transfer_arrivals,
                "transfer_slots": transfer_slots,
                "sink_absorbed_counts": sink_absorbed_counts,
                "expected_transfer_counts": {
                    op_name: {str(k): v for k, v in values.items()}
                    for op_name, values in self._expected_transfer_counts.items()
                },
            }

    async def wait_step_ready(self, op_name: str, step: int) -> None:
        """Async wait until the step barrier fires.

        Raises RuntimeError if declare_step() was never called for this step.
        """
        barrier = self._get_barrier(op_name, step)
        if barrier is None:
            raise RuntimeError(
                f"No barrier declared for op={op_name} step={step}. Call declare_step() first."
            )
        while not self.is_step_ready(op_name, step):
            await barrier.wait()

    # ------------------------------------------------------------------
    # Reclaim
    # ------------------------------------------------------------------

    async def clear_step(self, op_name: str, step: int) -> None:
        """Release all data for a completed step."""
        async with self._lock:
            if op_name in self._states:
                self._states[op_name].pop(step, None)
                if not self._states[op_name]:
                    del self._states[op_name]

            if op_name in self._barriers:
                self._barriers[op_name].pop(step, None)
            if op_name in self._periodic_skipped_steps:
                self._periodic_skipped_steps[op_name].discard(step)
        if self._placement_coordinator is not None:
            self._placement_coordinator.clear_step(op_name, step)

    async def clear_all(self) -> None:
        async with self._lock:
            self._states.clear()
            self._barriers.clear()
            self._periodic_skipped_steps.clear()
            self._pending_arrivals.clear()
        if self._placement_coordinator is not None:
            self._placement_coordinator.clear_all()

    # ------------------------------------------------------------------
    # Backpressure monitoring
    # ------------------------------------------------------------------

    async def get_size(self) -> int:
        async with self._lock:
            return self._get_size_lock_free()

    def _get_size_lock_free(self) -> int:
        """Internal helper to compute size without acquiring lock."""
        size = 0
        for steps in self._states.values():
            for state in steps.values():
                size += len(state.control_args)
                for rank_dict in state.transfer_slots.values():
                    size += len(rank_dict)
                for count in state.sink_absorbed_counts.values():
                    size += count
        return size
