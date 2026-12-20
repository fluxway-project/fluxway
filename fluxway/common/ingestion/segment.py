"""Canonical work intervals and compiled ingestion segments."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any, Literal

from fluxway.common.core.metadata import metadata_digest


SplitPolicy = Literal["AtomicItem", "SplittableSpan"]

SYNTHETIC_PAD_IDENTITY: str = "__VIRTUAL_PAD__"


class SourceWorkKind(StrEnum):
    PHYSICAL = "physical"
    SYNTHETIC_PADDING = "synthetic_padding"


@dataclass(frozen=True, slots=True)
class LayoutUnitDescriptor:
    unit_id: str
    revision_identity: str
    cardinality: int
    cardinality_metric: str
    split_policy: SplitPolicy
    locality_key: str
    storage_locator: str
    logical_start: int
    opaque_token: str | bytes
    work_kind: SourceWorkKind = SourceWorkKind.PHYSICAL

    def __post_init__(self) -> None:
        _id(self.unit_id, "layout unit id")
        _id(self.revision_identity, "layout unit revision identity")
        _count(self.cardinality, "layout unit cardinality", positive=True)
        _id(self.cardinality_metric, "layout unit cardinality metric")
        if self.split_policy not in {"AtomicItem", "SplittableSpan"}:
            raise ValueError("layout unit split policy is unsupported")
        if self.split_policy == "AtomicItem" and self.cardinality != 1:
            raise ValueError("AtomicItem cardinality must be one")
        _id(self.locality_key, "layout unit locality key")
        _id(self.storage_locator, "layout unit storage locator")
        _count(self.logical_start, "layout unit logical start")
        _opaque_token(self.opaque_token)
        if not isinstance(self.work_kind, SourceWorkKind):
            raise TypeError("layout unit work kind must be SourceWorkKind")

    def slice(self, offset: int, count: int) -> LayoutUnitDescriptor:
        _count(offset, "layout slice offset")
        _count(count, "layout slice count", positive=True)
        if offset + count > self.cardinality:
            raise ValueError("layout slice exceeds its source interval")
        if offset == 0 and count == self.cardinality:
            return self
        start = self.logical_start + offset
        return replace(
            self,
            unit_id=metadata_digest(
                (
                    self.revision_identity,
                    self.storage_locator,
                    self.cardinality_metric,
                    start,
                    start + count,
                )
            ),
            logical_start=start,
            cardinality=count,
        )

    @property
    def is_synthetic_padding(self) -> bool:
        return self.work_kind is SourceWorkKind.SYNTHETIC_PADDING

    def canonical_work_interval(self, source_identity: str) -> CanonicalWorkInterval:
        return CanonicalWorkInterval(
            source_identity=source_identity,
            revision_identity=self.revision_identity,
            storage_locator=self.storage_locator,
            cardinality_metric=self.cardinality_metric,
            logical_start=self.logical_start,
            logical_end=self.logical_start + self.cardinality,
        )


def _id(value: str, name: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be a non-empty canonical string")
    return value


def _opaque_token(value: str | bytes) -> None:
    if isinstance(value, bytes):
        if not value:
            raise ValueError("opaque metadata must not be empty")
        return
    _id(value, "opaque token")


def _count(value: int, name: str, *, positive: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    if positive and value == 0:
        raise ValueError(f"{name} must be positive")
    return value


@dataclass(frozen=True, slots=True)
class CanonicalWorkInterval:
    source_identity: str
    revision_identity: str
    storage_locator: str
    cardinality_metric: str
    logical_start: int
    logical_end: int

    def __post_init__(self) -> None:
        _id(self.source_identity, "canonical interval source identity")
        _id(self.revision_identity, "canonical interval revision identity")
        _id(self.storage_locator, "canonical interval storage locator")
        _id(self.cardinality_metric, "canonical interval cardinality metric")
        _count(self.logical_start, "canonical interval logical start")
        _count(self.logical_end, "canonical interval logical end", positive=True)
        if self.logical_end <= self.logical_start:
            raise ValueError("canonical work interval must be non-empty")

    @property
    def identity(self) -> tuple[str, str, str, str]:
        return (
            self.source_identity,
            self.revision_identity,
            self.storage_locator,
            self.cardinality_metric,
        )


@dataclass(frozen=True, slots=True)
class SourceWorkKey:
    epoch: int
    step: int
    assignment_id: str

    def __post_init__(self) -> None:
        _count(self.epoch, "source work epoch")
        _count(self.step, "source work step")
        _id(self.assignment_id, "source assignment id")

    @classmethod
    def for_provenance(
        cls,
        *,
        epoch: int,
        step: int,
        source_identity: str,
        view_identity: str,
        schema_digest: str,
        lineage_digest: str,
        descriptor: LayoutUnitDescriptor,
        global_start: int,
        global_batch_size: int,
        global_valid_count: int,
    ) -> SourceWorkKey:
        identity = metadata_digest(
            {
                "epoch": epoch,
                "step": step,
                "source_identity": source_identity,
                "view_identity": view_identity,
                "schema_digest": schema_digest,
                "lineage_digest": lineage_digest,
                "descriptor": asdict(descriptor),
                "global_start": global_start,
                "global_batch_size": global_batch_size,
                "global_valid_count": global_valid_count,
            }
        )
        return cls(epoch=epoch, step=step, assignment_id=identity)


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceWorkAssignment:
    epoch: int
    step: int
    source_identity: str
    view_identity: str
    schema_digest: str
    lineage_digest: str
    descriptor: LayoutUnitDescriptor
    global_start: int
    global_batch_size: int
    key: SourceWorkKey
    global_valid_count: int

    def __post_init__(self) -> None:
        _count(self.epoch, "source assignment epoch")
        _count(self.step, "source assignment step")
        _id(self.source_identity, "source assignment source")
        _id(self.view_identity, "source assignment view")
        _id(self.schema_digest, "source assignment schema")
        _id(self.lineage_digest, "source assignment lineage")
        if not isinstance(self.descriptor, LayoutUnitDescriptor):
            raise TypeError("source assignment requires LayoutUnitDescriptor")
        _count(self.global_start, "source assignment global start")
        _count(
            self.global_batch_size, "source assignment global batch size", positive=True
        )
        _count(self.global_valid_count, "source assignment global valid count")
        if self.global_valid_count > self.global_batch_size:
            raise ValueError(
                "source assignment global valid count exceeds global batch size"
            )
        if (
            not self.step * self.global_batch_size
            <= self.global_start
            < self.global_start + self.descriptor.cardinality
            <= (self.step + 1) * self.global_batch_size
        ):
            raise ValueError(
                "source assignment provenance is outside its logical batch"
            )
        start = self.batch_relative_global_start
        end = start + self.descriptor.cardinality
        if (self.is_synthetic_padding and start < self.global_valid_count) or (
            not self.is_synthetic_padding and end > self.global_valid_count
        ):
            raise ValueError(
                "source assignment conflicts with global valid count prefix"
            )
        if not isinstance(self.key, SourceWorkKey):
            raise TypeError("source assignment key must be SourceWorkKey")
        if (self.key.epoch, self.key.step) != (self.epoch, self.step):
            raise ValueError(
                "source assignment key epoch/step does not match provenance"
            )

    @classmethod
    def create(
        cls,
        *,
        epoch: int,
        step: int,
        source_identity: str,
        view_identity: str,
        schema_digest: str,
        lineage_digest: str,
        descriptor: LayoutUnitDescriptor,
        global_start: int,
        global_batch_size: int,
        global_valid_count: int,
        key: SourceWorkKey | None = None,
    ) -> SourceWorkAssignment:
        resolved_key = SourceWorkKey.for_provenance(
            epoch=epoch,
            step=step,
            source_identity=source_identity,
            view_identity=view_identity,
            schema_digest=schema_digest,
            lineage_digest=lineage_digest,
            descriptor=descriptor,
            global_start=global_start,
            global_batch_size=global_batch_size,
            global_valid_count=global_valid_count,
        )
        if key is not None and key != resolved_key:
            raise ValueError("source assignment key does not match provenance")
        return cls(
            epoch=epoch,
            step=step,
            source_identity=source_identity,
            view_identity=view_identity,
            schema_digest=schema_digest,
            lineage_digest=lineage_digest,
            descriptor=descriptor,
            global_start=global_start,
            global_batch_size=global_batch_size,
            key=resolved_key,
            global_valid_count=global_valid_count,
        )

    @property
    def is_synthetic_padding(self) -> bool:
        return self.descriptor.is_synthetic_padding

    @property
    def batch_relative_global_start(self) -> int:
        return self.global_start - self.step * self.global_batch_size

    @property
    def interval(self) -> CanonicalWorkInterval:
        return self.descriptor.canonical_work_interval(self.source_identity)

    @property
    def cardinality(self) -> int:
        return self.descriptor.cardinality

    @property
    def batch_provenance(self) -> tuple[int, int, str, str, str, str, int, int]:
        return (
            self.epoch,
            self.step,
            self.source_identity,
            self.view_identity,
            self.schema_digest,
            self.lineage_digest,
            self.global_batch_size,
            self.global_valid_count,
        )


@dataclass(frozen=True, slots=True)
class SourceWorkItem:
    assignment: SourceWorkAssignment
    logical_start: int
    logical_end: int

    def __post_init__(self) -> None:
        if not isinstance(self.assignment, SourceWorkAssignment):
            raise TypeError("source work item requires SourceWorkAssignment")
        _count(self.logical_start, "source work start")
        _count(self.logical_end, "source work end", positive=True)
        interval = self.assignment.interval
        if not (
            interval.logical_start
            <= self.logical_start
            < self.logical_end
            <= interval.logical_end
        ):
            raise ValueError("source work interval is outside its assignment")

    @property
    def is_synthetic_padding(self) -> bool:
        return self.assignment.is_synthetic_padding

    @property
    def global_valid_count(self) -> int:
        return self.assignment.global_valid_count

    @property
    def batch_relative_global_start(self) -> int:
        return (
            self.global_start - self.assignment.step * self.assignment.global_batch_size
        )

    @property
    def key(self) -> SourceWorkKey:
        return self.assignment.key

    @property
    def global_start(self) -> int:
        return (
            self.assignment.global_start
            + self.logical_start
            - self.assignment.descriptor.logical_start
        )

    @property
    def cardinality(self) -> int:
        return self.logical_end - self.logical_start


def source_work_global_valid_count(work_items: Sequence[SourceWorkItem]) -> int:
    if not work_items:
        raise ValueError("global valid count requires source work items")
    if any(not isinstance(item, SourceWorkItem) for item in work_items):
        raise TypeError("global valid count requires SourceWorkItem values")
    provenances = {item.assignment.batch_provenance for item in work_items}
    if len(provenances) != 1:
        raise ValueError(
            "source work items have conflicting batch provenance or global valid count"
        )
    (single_provenance,) = provenances
    return single_provenance[7]


@dataclass(frozen=True, slots=True)
class SourceWorkLease:
    item: SourceWorkItem
    lease_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.item, SourceWorkItem):
            raise TypeError("source work lease requires SourceWorkItem")
        _id(self.lease_id, "source lease id")


@dataclass(frozen=True, slots=True)
class SourceWorkAcknowledgement:
    key: SourceWorkKey
    lease_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, SourceWorkKey):
            raise TypeError("source acknowledgement requires SourceWorkKey")
        _id(self.lease_id, "source acknowledgement lease id")


def validate_canonical_work_intervals(
    intervals: tuple[CanonicalWorkInterval, ...],
) -> None:
    ordered = sorted(
        intervals,
        key=lambda interval: (
            interval.identity,
            interval.logical_start,
            interval.logical_end,
        ),
    )
    for left, right in itertools.pairwise(ordered):
        if left.identity == right.identity and right.logical_start < left.logical_end:
            raise ValueError("duplicate canonical work intervals overlap")


def assert_strict_interval_partition(
    target_start: int,
    target_end: int,
    items: Sequence[Any],
    *,
    start_fn: Callable[[Any], int],
    end_fn: Callable[[Any], int],
    overlap_or_gap_error: str,
    boundary_error: str,
) -> None:
    if target_end < target_start:
        raise ValueError("target interval boundaries are inverted")
    if not items:
        if target_start == target_end:
            return
        raise ValueError(boundary_error)

    sorted_items = sorted(items, key=start_fn)
    cursor = target_start
    for item in sorted_items:
        start = start_fn(item)
        end = end_fn(item)
        if start != cursor or end <= start:
            raise ValueError(overlap_or_gap_error)
        cursor = end
    if cursor != target_end:
        raise ValueError(boundary_error)


@dataclass(frozen=True, slots=True)
class CompiledWorkSpan:
    step: int
    assignment_id: str
    worker_id: str
    unit_id: str
    revision_identity: str
    locality_key: str
    storage_locator: str
    cardinality_metric: str
    logical_start: int
    logical_end: int
    opaque_token: str | bytes

    def __post_init__(self) -> None:
        _count(self.step, "compiled segment step")
        _id(self.assignment_id, "compiled segment assignment")
        _id(self.worker_id, "compiled segment worker id")
        _id(self.unit_id, "compiled segment unit id")
        _id(self.revision_identity, "compiled segment revision identity")
        _id(self.locality_key, "compiled segment locality key")
        _id(self.storage_locator, "compiled segment storage locator")
        _id(self.cardinality_metric, "compiled segment cardinality metric")
        _count(self.logical_start, "compiled segment logical start")
        _count(self.logical_end, "compiled segment logical end", positive=True)
        if self.logical_end <= self.logical_start:
            raise ValueError("compiled segment logical interval must be non-empty")
        _opaque_token(self.opaque_token)

    @property
    def cardinality(self) -> int:
        return self.logical_end - self.logical_start

    def canonical_work_interval(self, source_identity: str) -> CanonicalWorkInterval:
        return CanonicalWorkInterval(
            source_identity=source_identity,
            revision_identity=self.revision_identity,
            storage_locator=self.storage_locator,
            cardinality_metric=self.cardinality_metric,
            logical_start=self.logical_start,
            logical_end=self.logical_end,
        )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "assignment_id": self.assignment_id,
            "unit_id": self.unit_id,
            "revision_identity": self.revision_identity,
            "locality_key": self.locality_key,
            "storage_locator": self.storage_locator,
            "cardinality_metric": self.cardinality_metric,
            "logical_start": self.logical_start,
            "logical_end": self.logical_end,
            "opaque_token": self.opaque_token,
        }


__all__ = [
    "CanonicalWorkInterval",
    "CompiledWorkSpan",
    "LayoutUnitDescriptor",
    "SourceWorkAssignment",
    "SourceWorkKey",
    "SourceWorkKind",
    "assert_strict_interval_partition",
    "source_work_global_valid_count",
    "validate_canonical_work_intervals",
]
