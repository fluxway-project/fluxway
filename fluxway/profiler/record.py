from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from hashlib import blake2b
import time
import threading
from collections.abc import Mapping
from typing import Literal, TypedDict

import numpy as np

from fluxway.profiler.errors import (
    CausalClockViolation,
    MissingTraceMetadata,
    ProfilerBufferExhausted,
)


RECORD_WIDTH = 16
_RECORD_DTYPE = np.dtype(np.int64)
RECORD_BYTES = RECORD_WIDTH * _RECORD_DTYPE.itemsize
START_NS_COLUMN = 1
PAYLOAD_START_COLUMN = 8
MAX_PAYLOAD_FIELDS = RECORD_WIDTH - PAYLOAD_START_COLUMN
EMPTY_TRACE_PAYLOAD: tuple[int, ...] = ()


class TraceEventKind(IntEnum):
    INSTANT = 1
    SLICE_BEGIN = 2
    SLICE_END = 3
    COUNTER = 4
    FLOW_START = 5
    FLOW_END = 6
    OPEN_SLICE = 7


class TraceClockSource(IntEnum):
    FLUXWAY_RAY = 1
    AXON_NATIVE = 2


@dataclass(frozen=True, slots=True)
class TraceMetadata:
    names_by_id: Mapping[int, str]
    payload_fields_by_name_id: Mapping[int, tuple[str, ...]]

    def name_for(self, ident: int) -> str:
        try:
            return self.names_by_id[ident]
        except KeyError as exc:
            raise MissingTraceMetadata(metadata_kind="name", ident=ident) from exc

    def payload_fields_for(self, name_id: int) -> tuple[str, ...]:
        try:
            return self.payload_fields_by_name_id[name_id]
        except KeyError as exc:
            raise MissingTraceMetadata(
                metadata_kind="payload_fields",
                ident=name_id,
            ) from exc


class ProfilerSnapshot(TypedDict):
    records: np.ndarray
    metadata: TraceMetadata
    process_name: str
    monotonic_to_epoch_offset_ns: int
    clock_uncertainty_ns: int


@dataclass(frozen=True, slots=True)
class TraceCarrier:
    run_id_hash: int
    flow_id: int
    task_id: int
    parent_task_id: int
    sender_local_ts_ns: int
    sender_hlc_physical_ns: int
    sender_hlc_logical: int
    receiver_hlc_physical_ns: int = 0
    receiver_hlc_logical: int = 0
    clock_source: int = int(TraceClockSource.FLUXWAY_RAY)

    @classmethod
    def root(cls, run_id: str) -> TraceCarrier:
        now = time.perf_counter_ns()
        return cls(
            run_id_hash=stable_u64(run_id),
            flow_id=0,
            task_id=stable_u64(run_id, "root"),
            parent_task_id=0,
            sender_local_ts_ns=now,
            sender_hlc_physical_ns=now,
            sender_hlc_logical=0,
        )

    def child(self, *parts: object) -> TraceCarrier:
        now = time.perf_counter_ns()
        task_id = stable_u64(self.run_id_hash, self.task_id, *parts)
        return TraceCarrier(
            run_id_hash=self.run_id_hash,
            flow_id=self.flow_id,
            task_id=task_id,
            parent_task_id=self.task_id,
            sender_local_ts_ns=now,
            sender_hlc_physical_ns=max(now, self.sender_hlc_physical_ns),
            sender_hlc_logical=self.sender_hlc_logical + 1,
            clock_source=self.clock_source,
        )


def stable_u64(*parts: object) -> int:
    h = blake2b(digest_size=8)
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\0")
    return int.from_bytes(h.digest(), "little", signed=False) & ((1 << 63) - 1)


def merge_hlc(
    local_physical_ns: int, local_logical: int, carrier: TraceCarrier
) -> tuple[int, int]:
    remote_physical = carrier.sender_hlc_physical_ns
    remote_logical = carrier.sender_hlc_logical
    physical = max(local_physical_ns, remote_physical)
    if physical == local_physical_ns and physical == remote_physical:
        logical = max(local_logical, remote_logical) + 1
    elif physical == local_physical_ns:
        logical = local_logical + 1
    else:
        logical = remote_logical + 1
    if (physical, logical) <= (remote_physical, remote_logical):
        raise CausalClockViolation(
            sender_hlc_physical_ns=remote_physical,
            sender_hlc_logical=remote_logical,
            receiver_hlc_physical_ns=physical,
            receiver_hlc_logical=logical,
        )
    return physical, logical


@dataclass(frozen=True, slots=True)
class RecordingChange:
    """One operation applied at the local append boundary on each actor."""

    enabled: bool
    clear_buffer: bool = False
    window: Literal["begin", "capture"] | None = None

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool or type(self.clear_buffer) is not bool:
            raise TypeError("enabled and clear_buffer must be bools.")


@dataclass(frozen=True, slots=True)
class TraceCursor:
    generation: int
    start_index: int
    start_ns: int

    def exclude_earlier_starts(self, records: np.ndarray) -> np.ndarray:
        if len(records) and records[:, START_NS_COLUMN].min() < self.start_ns:
            return records[records[:, START_NS_COLUMN] >= self.start_ns]
        return records


class TraceArena:
    def __init__(self, buffer_bytes: int, *, record_width: int = RECORD_WIDTH) -> None:
        if buffer_bytes <= 0:
            raise ValueError("buffer_bytes must be positive.")
        if record_width <= 0:
            raise ValueError("record_width must be positive.")
        record_bytes = _RECORD_DTYPE.itemsize * record_width
        capacity = buffer_bytes // record_bytes
        if capacity <= 0:
            raise ValueError(
                f"buffer_bytes={buffer_bytes} cannot hold one profiler record."
            )
        self._records = np.zeros((capacity, record_width), dtype=_RECORD_DTYPE)
        self._size = 0
        self._generation = 0
        self._enabled = True
        self._window_cursor: TraceCursor | None = None
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return self._records.shape[0]

    @property
    def size(self) -> int:
        return self._size

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def recording_enabled(self) -> bool:
        return self._enabled

    def _clear_locked(self) -> None:
        self._size = 0
        self._window_cursor = None
        self._generation += 1

    def clear(self) -> int:
        with self._lock:
            self._clear_locked()
            return self._generation

    def _cursor_locked(self) -> TraceCursor:
        return TraceCursor(self._generation, self._size, time.perf_counter_ns())

    def cursor(self) -> TraceCursor:
        with self._lock:
            return self._cursor_locked()

    def _copy_locked(self, cursor: TraceCursor | None) -> np.ndarray:
        if cursor is not None and cursor.generation != self._generation:
            return self._records[:0].copy()
        start = 0 if cursor is None else cursor.start_index
        return self._records[start : self._size].copy()

    def transition(self, change: RecordingChange) -> np.ndarray | None:
        """Serialize window boundaries with appends, without copying previous windows."""
        with self._lock:
            if change.clear_buffer:
                self._clear_locked()
            if change.window != "capture":
                self._window_cursor = (
                    self._cursor_locked() if change.window == "begin" else None
                )
                self._enabled = change.enabled
                return None
            cursor = self._window_cursor
            if cursor is None:
                raise RuntimeError("No profiler window is active.")
            records = self._copy_locked(cursor)
            self._window_cursor = None
            self._enabled = change.enabled
        return cursor.exclude_earlier_starts(records)

    def append(
        self,
        *,
        kind: TraceEventKind,
        ts_ns: int,
        dur_ns: int,
        track_id: int,
        name_id: int,
        flow_id: int = 0,
        task_id: int = 0,
        parent_task_id: int = 0,
        payload: tuple[int, ...] = EMPTY_TRACE_PAYLOAD,
        expected_generation: int | None = None,
    ) -> int:
        _, index = self._append_record(
            kind=kind,
            ts_ns=ts_ns,
            dur_ns=dur_ns,
            track_id=track_id,
            name_id=name_id,
            flow_id=flow_id,
            task_id=task_id,
            parent_task_id=parent_task_id,
            payload=payload,
            expected_generation=expected_generation,
        )
        return index

    def open_duration_record(
        self,
        *,
        ts_ns: int,
        track_id: int,
        name_id: int,
        flow_id: int = 0,
        task_id: int = 0,
        parent_task_id: int = 0,
        payload: tuple[int, ...] = EMPTY_TRACE_PAYLOAD,
        expected_generation: int | None = None,
    ) -> tuple[int, int]:
        """Append an in-progress timed record (``dur_ns=0``) and return ``(generation, record_index)``."""
        return self._append_record(
            kind=TraceEventKind.OPEN_SLICE,
            ts_ns=ts_ns,
            dur_ns=0,
            track_id=track_id,
            name_id=name_id,
            flow_id=flow_id,
            task_id=task_id,
            parent_task_id=parent_task_id,
            payload=payload,
            expected_generation=expected_generation,
        )

    def _append_record(
        self,
        *,
        kind: TraceEventKind,
        ts_ns: int,
        dur_ns: int,
        track_id: int,
        name_id: int,
        flow_id: int,
        task_id: int,
        parent_task_id: int,
        payload: tuple[int, ...],
        expected_generation: int | None,
    ) -> tuple[int, int]:
        if len(payload) > MAX_PAYLOAD_FIELDS:
            raise ValueError(
                f"trace payload has {len(payload)} fields; max={MAX_PAYLOAD_FIELDS}"
            )
        with self._lock:
            if not self._enabled or (
                expected_generation is not None
                and expected_generation != self._generation
            ):
                return self._generation, -1
            index = self._size
            if index >= self.capacity:
                raise ProfilerBufferExhausted(
                    capacity=self.capacity,
                    attempted_index=index,
                )
            row = self._records[index]
            row[:PAYLOAD_START_COLUMN] = (
                kind,
                ts_ns,
                dur_ns,
                track_id,
                name_id,
                flow_id,
                task_id,
                parent_task_id,
            )
            if payload:
                row[PAYLOAD_START_COLUMN : PAYLOAD_START_COLUMN + len(payload)] = (
                    payload
                )
            self._size = index + 1
            return self._generation, index

    def complete_duration_record(
        self,
        record_index: int,
        duration_ns: int,
        *,
        expected_generation: int | None = None,
    ) -> None:
        """Atomically commit ``duration_ns`` onto an open timed record."""
        if type(duration_ns) is not int or duration_ns < 0:
            raise ValueError(
                f"duration_ns must be a non-negative int, got {duration_ns!r}."
            )
        with self._lock:
            if (
                expected_generation is not None
                and expected_generation != self._generation
            ):
                return
            if record_index < 0 or record_index >= self._size:
                raise IndexError(
                    f"TraceArena record index {record_index} out of range [0, {self._size})."
                )
            current_kind = int(self._records[record_index, 0])
            if current_kind != int(TraceEventKind.OPEN_SLICE):
                raise ValueError(
                    f"TraceArena record {record_index} is not an OPEN_SLICE (kind={current_kind})."
                )
            self._records[record_index, 2] = duration_ns
            self._records[record_index, 0] = TraceEventKind.SLICE_BEGIN

    def snapshot(self, *, since: TraceCursor | None = None) -> np.ndarray:
        with self._lock:
            records = self._copy_locked(since)
        return records if since is None else since.exclude_earlier_starts(records)
