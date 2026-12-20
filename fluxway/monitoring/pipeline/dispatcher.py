"""Bounded non-blocking ring queue and async background batch flusher (Layer 2)."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Sequence
import threading
import time

from typing import Protocol

from fluxway.common.core.logging import get_logger
from fluxway.common.runtime.periodic_loop import consume_task_exception
from fluxway.monitoring.schema import (
    LOG_THROTTLE_S,
    MonitorExportError,
    MonitorOverflowError,
    OverflowPolicy,
    validate_queue_options,
)

logger = get_logger(__name__)


class BatchConsumer[T](Protocol):
    name: str

    async def export_batch(self, records: Sequence[T]) -> None: ...

    async def close(self) -> None: ...


class AsyncBatchDispatcher[T]:
    """Bounded non-blocking ring queue + serialized async background batch flusher."""

    def __init__(
        self,
        exporters: Sequence[BatchConsumer[T]],
        *,
        source: str,
        capacity: int = 2048,
        batch_max_records: int = 128,
        flush_interval_s: float = 2.0,
        overflow_policy: OverflowPolicy = OverflowPolicy.DROP_OLDEST,
        immediate: bool = False,
    ) -> None:
        validate_queue_options(
            capacity, batch_max_records, flush_interval_s, overflow_policy
        )
        self._source = source
        self._exporters = tuple(exporters)
        self._queue: deque[T] = deque()
        self._capacity = capacity
        self._batch_max_records = batch_max_records
        self._wake_at = 1 if immediate else min(batch_max_records, capacity)
        self._flush_interval_s = flush_interval_s
        self._overflow_policy = overflow_policy
        self._guard = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._closing: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._flush_lock = asyncio.Lock()
        self._manual_flush: asyncio.Task[None] | None = None
        self._task: asyncio.Task[None] | None = None
        self._closed = False
        self._dropped_records = 0
        self._reported_drops = 0
        self._inflight = 0
        self._export_errors = 0
        self._fatal_error: MonitorExportError | None = None
        self._last_error_log_ts = 0.0

    @property
    def queue_depth(self) -> int:
        return len(self._queue)

    @property
    def pending_records(self) -> int:
        return self.queue_depth + self._inflight

    @property
    def dropped_records(self) -> int:
        return self._dropped_records

    @property
    def export_errors(self) -> int:
        return self._export_errors

    @property
    def active(self) -> bool:
        return bool(self._exporters)

    def start(self) -> None:
        if not self._exporters or self._closed:
            return
        if self._task is not None and not self._task.done():
            return
        self._loop = asyncio.get_running_loop()
        self._task = self._loop.create_task(self._flush_loop())

    def on_failure(self, fail: Callable[[Exception], None]) -> None:
        def finished(task: asyncio.Task[None]) -> None:
            if not task.cancelled() and isinstance(
                error := task.exception(), Exception
            ):
                fail(error)

        if self._task is None:
            raise RuntimeError("Start the dispatcher before subscribing to failures.")
        self._task.add_done_callback(finished)

    def enqueue_nowait(self, record: T) -> bool:
        with self._guard:
            if not self._exporters or self._closed:
                return False
            fatal_error = self._fatal_error
            if fatal_error is not None:
                raise fatal_error
            full = len(self._queue) == self._capacity
            if full:
                self._dropped_records += 1
                if self._overflow_policy is OverflowPolicy.FAIL_FAST:
                    raise MonitorOverflowError(
                        f"AsyncBatchDispatcher({self._source}) queue full (capacity={self._capacity})."
                    )
                self._queue.popleft()
            self._queue.append(record)
            if (
                not full
                and len(self._queue) == self._wake_at
                and self._loop is not None
            ):
                self._loop.call_soon_threadsafe(self._wake.set)
        return True

    async def flush(self) -> None:
        """Drain pending records even if the caller cancels its wait."""
        while self._manual_flush is not None and not self._manual_flush.done():
            await asyncio.shield(self._manual_flush)
            if not self._queue:
                return
        self._manual_flush = asyncio.create_task(self._drain())
        self._manual_flush.add_done_callback(consume_task_exception)
        await asyncio.shield(self._manual_flush)

    async def _drain(self) -> None:
        async with self._flush_lock:
            fatal_error = self._fatal_error
            if fatal_error is not None:
                raise fatal_error
            if self._reported_drops != self._dropped_records:
                self._reported_drops = self._dropped_records
                self._log_throttled_error(
                    "Monitor queue full on %s, dropped records (total=%d)",
                    self._source,
                    self._reported_drops,
                )
            remaining = len(self._queue)
            while remaining:
                with self._guard:
                    count = min(remaining, self._batch_max_records)
                    batch = [self._queue.popleft() for _ in range(count)]
                remaining -= count
                self._inflight = count
                try:
                    await self._export_batch(batch)
                finally:
                    self._inflight = 0

    async def close(self) -> None:
        if self._closing is None:
            with self._guard:
                self._closed = True
            self._wake.set()
            self._closing = asyncio.create_task(self._finish())
        await asyncio.shield(self._closing)

    async def _finish(self) -> None:
        try:
            if self._task is not None:
                await self._task
            await self._drain()
        finally:
            errors = await asyncio.gather(
                *(exporter.close() for exporter in self._exporters),
                return_exceptions=True,
            )
            for exporter, error in zip(self._exporters, errors, strict=True):
                if isinstance(error, Exception):
                    self._record_error(exporter, error)

    def _record_error(self, exporter: BatchConsumer[T], exc: Exception) -> None:
        self._export_errors += 1
        if self._overflow_policy is OverflowPolicy.FAIL_FAST:
            fatal_error = MonitorExportError(
                f"Batch exporter {exporter.name!r} failed on {self._source}: {exc}"
            )
            self._fatal_error = fatal_error
            raise fatal_error from exc
        self._log_throttled_error(
            "Batch exporter %r failed on %s (export_errors=%d): %r",
            exporter.name,
            self._source,
            self._export_errors,
            exc,
        )

    async def _export_batch(self, batch: list[T]) -> None:
        for exporter in self._exporters:
            try:
                await exporter.export_batch(batch)
            except Exception as exc:
                self._record_error(exporter, exc)

    async def _flush_loop(self) -> None:
        while not self._closed:
            try:
                async with asyncio.timeout(self._flush_interval_s):
                    await self._wake.wait()
            except TimeoutError:
                pass
            self._wake.clear()
            await self._drain()

    def _log_throttled_error(self, msg: str, *args: object) -> None:
        now = time.monotonic()
        if now - self._last_error_log_ts >= LOG_THROTTLE_S:
            self._last_error_log_ts = now
            logger.error(msg, *args)


__all__ = ["AsyncBatchDispatcher"]
