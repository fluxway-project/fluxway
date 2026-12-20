from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import NewType


class CoherenceError(RuntimeError):
    pass


class StaleEpochError(CoherenceError):
    pass


class CoherenceBackpressureError(CoherenceError):
    pass


class CoherenceStateTransitionError(CoherenceError):
    pass


class UnsupportedRemoteWritebackError(CoherenceError):
    pass


class RetirementInvariantError(CoherenceError):
    pass


class UnsupportedAllocationHandoffError(CoherenceError):
    pass


class CoherenceState(IntEnum):
    INVALID = 0
    EXCLUSIVE = 1
    SHARED = 2
    MODIFIED = 3


class CoherenceAction(IntEnum):
    NONE = 0
    READ_REQUEST = 1
    WRITE_OWNERSHIP_REQUEST = 2
    SNOOP_INVALIDATE = 4
    GRANT_RETURN = 5
    OWNERSHIP_GRANT = 7
    OWNERSHIP_CANCEL = 8


class ParentAuthority(IntEnum):
    NONE = 0
    SHARED = 1
    OWNERSHIP = 2


class InvalidationResult(IntEnum):
    STARTED = 1
    SATISFIED_BY_PARENT_RETURN = 2


class ExecutionFenceState(IntEnum):
    OPEN = 0
    CLOSING = 1
    FENCED = 2


class GrantKind(IntEnum):
    READ = 1
    WRITE = 2
    DELEGATED_READ = 3


class TensorAccessIntent(StrEnum):
    READONLY = "readonly"
    WRITABLE = "writable"
    DONATE = "donate"


class PhysicalMutability(StrEnum):
    PROVEN_WRITABLE = "proven_writable"
    UNKNOWN = "unknown"
    READONLY = "readonly"


class CoherenceEvent(IntEnum):
    LOCAL_READ = 1
    LOCAL_WRITE = 2
    SEND_READ_REQUEST = 3
    RECV_READ_REQUEST = 4
    PublishLocal = 5
    TxGrantReturn = 6
    TxOwnershipGrant = 7
    RxOwnershipGrant = 8
    TxOwnershipCancel = 9
    RECV_INVALIDATE = 10
    ACK_INVALIDATE = 11


class TransitionStatus(StrEnum):
    READY = "ready"
    PENDING = "pending"
    ERROR = "error"
    ERROR_BACKPRESSURE = "error_backpressure"


class PendingDisposition(IntEnum):
    BLOCKED = 1
    GRANTED = 2
    REJECTED = 3


ExecutionToken = NewType("ExecutionToken", int)


@dataclass(frozen=True, slots=True)
class CoherenceTransitionContext:
    execution: ExecutionToken | None = None
    child_id: int | None = None
    publishes_local_payload: bool = False


@dataclass(frozen=True, slots=True)
class TransitionResult:
    status: TransitionStatus
    message: str = ""
    action: Callable[[CoherenceEntryState, CoherenceTransitionContext], None] | None = (
        None
    )

    def commit(
        self,
        entry: CoherenceEntryState,
        context: CoherenceTransitionContext = CoherenceTransitionContext(),
    ) -> None:
        if self.status is not TransitionStatus.READY or self.action is None:
            raise CoherenceStateTransitionError(
                f"cannot commit transition status={self.status}."
            )
        self.action(entry, context)


@dataclass(frozen=True, slots=True, order=True)
class CoherenceSubject:
    owner_spmd_index: int
    owner_rank: int
    logical_tensor_id: int

    def __post_init__(self) -> None:
        if type(self.owner_spmd_index) is not int:
            raise TypeError(
                f"owner_spmd_index must be an int, got {type(self.owner_spmd_index).__name__}."
            )
        if type(self.owner_rank) is not int:
            raise TypeError(
                f"owner_rank must be an int, got {type(self.owner_rank).__name__}."
            )
        if type(self.logical_tensor_id) is not int:
            raise TypeError(
                f"logical_tensor_id must be an int, got {type(self.logical_tensor_id).__name__}."
            )
        if self.owner_spmd_index < 0:
            raise ValueError("owner_spmd_index must be non-negative.")
        if self.owner_rank < 0:
            raise ValueError("owner_rank must be non-negative.")
        if self.logical_tensor_id <= 0:
            raise ValueError("logical_tensor_id must be positive.")


@dataclass(frozen=True, slots=True, order=True)
class CoherenceInstance:
    subject: CoherenceSubject
    epoch: int

    def __post_init__(self) -> None:
        if type(self.epoch) is not int:
            raise TypeError("CoherenceInstance.epoch must be an int.")
        if self.epoch < 0:
            raise ValueError("CoherenceInstance.epoch must be non-negative.")


@dataclass(frozen=True, slots=True)
class GrantToken:
    key: CoherenceSubject
    epoch: int
    kind: GrantKind
    execution: ExecutionToken
    new_grant: bool = True
    grant_id: int = 0


@dataclass(frozen=True, slots=True)
class GrantReady:
    token: GrantToken


@dataclass(frozen=True, slots=True)
class GrantPending:
    request_id: int
    reason: str
    requires_parent_ownership: bool = False
    invalidate_children: int = 0


@dataclass(frozen=True, slots=True)
class GrantRejected:
    error: CoherenceError


GrantResult = GrantReady | GrantPending | GrantRejected


@dataclass(frozen=True, slots=True)
class ParentReturnToken:
    key: CoherenceSubject
    epoch: int
    transaction_id: int


@dataclass(slots=True)
class ParentGrantState:
    authority: ParentAuthority = ParentAuthority.NONE
    return_transaction: ParentReturnToken | None = None
    return_tombstone_epoch: int | None = None

    def begin_return(self, token: ParentReturnToken) -> None:
        if self.return_transaction is not None:
            raise CoherenceStateTransitionError(
                "parent return transaction is already active."
            )
        if self.authority not in (
            ParentAuthority.SHARED,
            ParentAuthority.OWNERSHIP,
        ):
            raise CoherenceStateTransitionError("parent grant is not returnable.")
        self.authority = ParentAuthority.NONE
        self.return_transaction = token
        self.return_tombstone_epoch = token.epoch

    def observe_return(self, key: CoherenceSubject) -> None:
        if self.return_transaction is None:
            raise CoherenceStateTransitionError(
                f"coherence key={key} has no active parent return transaction."
            )
        self.return_transaction = None

    def complete_return(self, token: ParentReturnToken) -> None:
        if self.return_transaction != token:
            raise CoherenceStateTransitionError(
                f"parent return id={token.transaction_id} is not bound to entry."
            )
        self.return_transaction = None

    def accept_shared(self, epoch: int) -> None:
        if self.authority is not ParentAuthority.NONE:
            raise CoherenceStateTransitionError("parent authority is already active.")
        if self.return_transaction is not None:
            raise CoherenceStateTransitionError(
                "parent return transaction is still active."
            )
        self.authority = ParentAuthority.SHARED
        if self.return_tombstone_epoch == epoch:
            self.return_tombstone_epoch = None

    def coalesces_invalidation(self, epoch: int) -> bool:
        return self.return_tombstone_epoch == epoch

    @property
    def return_in_flight(self) -> bool:
        return self.return_transaction is not None


@dataclass(slots=True)
class _PendingRequest:
    request_id: int
    epoch: int
    kind: GrantKind
    execution: ExecutionToken
    publishes_local_payload: bool = False
    result: GrantReady | GrantRejected | None = None


@dataclass(slots=True)
class CoherenceEntryState:
    epoch: int
    state: CoherenceState = CoherenceState.INVALID
    child_share_bitmap: int = 0
    child_delivery_committed_bitmap: int = 0
    child_return_pending_bitmap: int = 0
    child_delivery_inflight: dict[int, int] = field(default_factory=dict)
    local_reader_count: int = 0
    local_read_grants: set[int] = field(default_factory=set)
    local_writer: ExecutionToken | None = None
    local_writer_grant_id: int | None = None
    ownership_child_id: int | None = None
    parent_grant: ParentGrantState = field(default_factory=ParentGrantState)
    revoking: bool = False
    pending_readers: deque[_PendingRequest] = field(default_factory=deque)
    pending_writers: deque[_PendingRequest] = field(default_factory=deque)


@dataclass(frozen=True, slots=True)
class TransitionGuard:
    predicate: Callable[[CoherenceEntryState, CoherenceTransitionContext], bool]
    result: TransitionResult


@dataclass(frozen=True, slots=True)
class TransitionSpec:
    guards: tuple[TransitionGuard, ...]
    ready: TransitionResult
    validate: Callable[[CoherenceTransitionContext], None] | None = None
