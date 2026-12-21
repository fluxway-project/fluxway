"""Source-neutral adapter contract for algebraic ingestion planning."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from fluxway.common.ingestion.source_scan import (
    OpaqueSourceCursor,
    SourceBindingIdentity,
    SourceScanBudget,
    SourceScanResult,
)
from fluxway.control_plane.ingestion.compiler import (
    AssignmentPolicy,
    TailLayoutMode,
)


@runtime_checkable
class IngestionSourceAdapter(Protocol):
    """Bounded source scan result owner shared by all controlled source kinds."""

    def scan_next(
        self, cursor: OpaqueSourceCursor, budget: SourceScanBudget
    ) -> SourceScanResult | Awaitable[SourceScanResult]: ...

    def close(self) -> None | Awaitable[None]: ...

    def advance_cursor(
        self, cursor: OpaqueSourceCursor, records: int
    ) -> OpaqueSourceCursor: ...


@runtime_checkable
class ExternalSourceCheckpoint(Protocol):
    """Contract for externally managed model checkpoints tied to source progress."""

    @property
    def operator(self) -> str: ...

    def position(self, completed: int) -> int: ...

    def validate(
        self, position: int, cursor: OpaqueSourceCursor
    ) -> None | Awaitable[None]: ...


@dataclass(frozen=True, slots=True)
class SourceScanBinding:
    """One source session owner for topology, scan adapter, and initial position."""

    adapter: IngestionSourceAdapter
    identity: SourceBindingIdentity
    initial_cursor_factory: Callable[
        [], OpaqueSourceCursor | None | Awaitable[OpaqueSourceCursor | None]
    ]
    topology: object
    tail_layout_mode: TailLayoutMode | str
    assignment_policy: AssignmentPolicy = field(
        default_factory=AssignmentPolicy.default
    )
    external_checkpoint: ExternalSourceCheckpoint | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.adapter, IngestionSourceAdapter):
            raise TypeError("source binding requires an ingestion source adapter")
        if not isinstance(self.identity, SourceBindingIdentity):
            raise TypeError("source binding requires SourceBindingIdentity")
        if not callable(self.initial_cursor_factory):
            raise TypeError("source binding requires an initial cursor factory")
        if not isinstance(self.tail_layout_mode, TailLayoutMode):
            object.__setattr__(
                self,
                "tail_layout_mode",
                TailLayoutMode.from_value(self.tail_layout_mode),
            )
        if not isinstance(self.assignment_policy, AssignmentPolicy):
            object.__setattr__(
                self,
                "assignment_policy",
                AssignmentPolicy.from_value(self.assignment_policy),
            )
        checkpoint = self.external_checkpoint
        if checkpoint is None:
            return
        if (
            not isinstance(checkpoint, ExternalSourceCheckpoint)
            or not callable(checkpoint.position)
            or not callable(checkpoint.validate)
        ):
            raise TypeError(
                "source binding external_checkpoint must implement ExternalSourceCheckpoint"
            )
        name = checkpoint.operator
        if not isinstance(name, str) or not name or name.strip() != name:
            raise ValueError(
                "external source checkpoint requires a non-empty operator name without surrounding whitespace"
            )


__all__ = [
    "ExternalSourceCheckpoint",
    "IngestionSourceAdapter",
    "SourceScanBinding",
]
