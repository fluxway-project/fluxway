"""SSOT telemetry bus shared by Worker, Coordinator, Controller, and Eager runtimes (Layer 2)."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Sequence, Callable, Awaitable
from dataclasses import asdict
import time
from typing import Any
import uuid

from fluxway.common.core.logging import get_logger
from fluxway.common.runtime.periodic_loop import consume_task_exception
from fluxway.monitoring.catalog import Metrics
from fluxway.monitoring.config import MonitorConfig
from fluxway.monitoring.contracts import EventSink, MetricSample, MetricSink
from fluxway.monitoring.pipeline.dispatcher import AsyncBatchDispatcher
from fluxway.monitoring.registry import MonitorSinkRegistry, get_sink_registry
from fluxway.monitoring.schema import (
    LOG_THROTTLE_S,
    LifecycleEventKind,
    LifecycleEventRecord,
    MonitorExportError,
    MonitorOverflowError,
    OverflowPolicy,
    TelemetryRecord,
)

logger = get_logger(__name__)


type SinkInput = Sequence[MetricSample] | LifecycleEventRecord


class _SinkBatch:
    name = "realtime"

    def __init__(self, bus: MonitorTelemetryBus) -> None:
        self._bus = bus

    async def export_batch(self, records: Sequence[SinkInput]) -> None:
        await asyncio.to_thread(self._emit, records)

    def _emit(self, records: Sequence[SinkInput]) -> None:
        for record in records:
            self._bus._emit_sync(record)

    async def close(self) -> None:
        await asyncio.to_thread(self._bus.close_sinks)


class MonitorTelemetryBus:
    """Single source of truth for sink wiring, batch dispatch, event ring, and self-health."""

    __slots__ = (
        "_realtime",
        "_sampling",
        "_closing",
        "_stopping",
        "_config",
        "_source",
        "_enabled",
        "_events",
        "_metric_sinks",
        "_event_sinks",
        "_dispatcher",
        "_export_errors",
        "_prev_emitted_dropped",
        "_prev_emitted_errors",
        "_last_error_log_ts",
    )

    def __init__(
        self,
        config: MonitorConfig,
        *,
        source: str,
        actor_tag: str,
        is_worker: bool,
        include_event_sinks: bool = False,
        include_event_ring: bool = False,
        registry: MonitorSinkRegistry | None = None,
    ) -> None:
        self._realtime: AsyncBatchDispatcher[SinkInput] | None = None
        self._closing: asyncio.Task[None] | None = None
        self._sampling: asyncio.Task[None] | None = None
        self._stopping = asyncio.Event()
        self._config = config
        self._source = source
        self._enabled = config.enabled
        self._events: deque[LifecycleEventRecord] = deque(
            maxlen=config.max_lifecycle_events if include_event_ring else 0
        )
        self._metric_sinks: tuple[MetricSink, ...] = ()
        self._event_sinks: tuple[EventSink, ...] = ()
        self._dispatcher: AsyncBatchDispatcher[TelemetryRecord] | None = None
        self._export_errors = 0
        self._prev_emitted_dropped = 0
        self._prev_emitted_errors = 0
        self._last_error_log_ts = 0.0

        if not self._enabled:
            return

        reg = registry or config.registry or get_sink_registry()
        self._metric_sinks = tuple(
            reg.create_metric_sink(name, actor_tag=actor_tag)
            for name in config.metric_sinks
        )
        if include_event_sinks:
            self._event_sinks = tuple(
                reg.create_event_sink(name, actor_tag=actor_tag)
                for name in config.event_sinks
            )
        exporters = reg.create_batch_exporters_for_scope(
            config.batch_exporters,
            is_worker=is_worker,
            actor_tag=actor_tag,
        )
        if exporters:
            self._dispatcher = AsyncBatchDispatcher(
                exporters,
                source=source,
                capacity=config.queue_capacity,
                batch_max_records=config.batch_max_records,
                flush_interval_s=config.batch_flush_interval_s,
                overflow_policy=config.overflow_policy,
            )

    @property
    def metric_sinks(self) -> tuple[MetricSink, ...]:
        return self._metric_sinks

    @property
    def event_sinks(self) -> tuple[EventSink, ...]:
        return self._event_sinks

    @property
    def has_metric_sinks(self) -> bool:
        return bool(self._metric_sinks)

    @property
    def exports_batches(self) -> bool:
        return self._dispatcher is not None

    @property
    def queue_depth(self) -> int | None:
        return self._dispatcher.queue_depth if self._dispatcher is not None else None

    @property
    def dropped_records(self) -> int:
        return sum(queue.dropped_records for queue in self._queues())

    def _queues(self):
        return (
            queue for queue in (self._dispatcher, self._realtime) if queue is not None
        )

    @property
    def export_errors(self) -> int:
        return self._export_errors + sum(
            queue.export_errors for queue in self._queues()
        )

    @property
    def event_count(self) -> int:
        return len(self._events)

    def start(self, *, offload_sinks: bool = False) -> None:
        if not self._enabled:
            return
        if offload_sinks and (self._metric_sinks or self._event_sinks):
            self._realtime = AsyncBatchDispatcher(
                [_SinkBatch(self)],
                source=self._source,
                capacity=self._config.queue_capacity,
                batch_max_records=self._config.batch_max_records,
                flush_interval_s=self._config.batch_flush_interval_s,
                overflow_policy=self._config.overflow_policy,
                immediate=True,
            )
        for queue in self._queues():
            queue.start()

    def sample_periodically(
        self,
        interval: float,
        sample: Callable[[], Awaitable[None]],
        fail: Callable[[Exception], None],
    ) -> None:
        def report(error: Exception) -> None:
            if not self._stopping.is_set():
                self._stopping.set()
                fail(error)

        for queue in self._queues():
            queue.on_failure(report)

        async def run() -> None:
            while not self._stopping.is_set():
                try:
                    await self.sample_once(sample)
                except Exception as exc:
                    report(exc)
                    return
                try:
                    async with asyncio.timeout(interval):
                        await self._stopping.wait()
                except TimeoutError:
                    pass

        self._sampling = asyncio.create_task(run())

    async def sample_once(self, sample: Callable[[], Awaitable[None]]) -> None:
        try:
            await sample()
        except (MonitorOverflowError, MonitorExportError):
            raise
        except Exception as exc:
            self.handle_export_error("sampling", exc)

    async def stop(
        self, final_sample: Callable[[], Awaitable[None]] | None = None
    ) -> None:
        if not self._enabled:
            return
        if self._closing is None:
            self._stopping.set()
            self._closing = asyncio.create_task(self._finish(final_sample))
            self._closing.add_done_callback(consume_task_exception)
        deadline = asyncio.timeout(self._config.shutdown_timeout_s)
        try:
            async with deadline:
                await asyncio.shield(self._closing)
        except TimeoutError as exc:
            if not deadline.expired():
                raise
            pending = sum(queue.pending_records for queue in self._queues())
            raise MonitorExportError(
                f"Monitor shutdown timed out on {self._source}, unconfirmed exports: {pending}"
            ) from exc

    async def _finish(self, final_sample: Callable[[], Awaitable[None]] | None) -> None:
        try:
            if self._sampling is not None:
                await self._sampling
            if final_sample is not None:
                await self.sample_once(final_sample)
        finally:
            closers = [queue.close() for queue in self._queues()]
            if self._realtime is None and (self._metric_sinks or self._event_sinks):
                closers.append(asyncio.to_thread(self.close_sinks))
            results = await asyncio.gather(*closers, return_exceptions=True)
            for result in results:
                if isinstance(result, BaseException):
                    raise result

    def close_sinks(self) -> None:
        for sink in self._metric_sinks:
            sink.close()
        for sink in self._event_sinks:
            sink.close()

    def append_self_health_samples(
        self,
        samples: list[MetricSample],
        *,
        extra_dropped_delta: int = 0,
        extra_dropped_reason: str = "user_metric_limit",
    ) -> None:
        """Append monitor self-health metrics (queue depth, drops, export errors)."""
        source_tag = ("source", self._source)
        if extra_dropped_delta > 0:
            samples.append(
                Metrics.MONITOR_DROPPED_RECORDS.sample(
                    extra_dropped_delta, source_tag, ("reason", extra_dropped_reason)
                )
            )
        disp_dropped = self.dropped_records
        disp_dropped_delta = disp_dropped - self._prev_emitted_dropped
        if disp_dropped_delta > 0:
            self._prev_emitted_dropped = disp_dropped
            samples.append(
                Metrics.MONITOR_DROPPED_RECORDS.sample(
                    disp_dropped_delta, source_tag, ("reason", "queue_overflow")
                )
            )
        total_errors = self.export_errors
        errors_delta = total_errors - self._prev_emitted_errors
        if errors_delta > 0:
            self._prev_emitted_errors = total_errors
            samples.append(
                Metrics.MONITOR_EXPORT_ERRORS.sample(
                    errors_delta, source_tag, ("sink", "bus")
                )
            )
        queue_depth = self.queue_depth
        if queue_depth is not None:
            samples.append(Metrics.MONITOR_QUEUE_DEPTH.sample(queue_depth, source_tag))

    def emit_metrics(self, samples: Sequence[MetricSample]) -> None:
        if not self._metric_sinks or not samples:
            return
        self._emit(samples)

    def _emit(self, record: SinkInput) -> None:
        if self._realtime is not None:
            self._realtime.enqueue_nowait(record)
        else:
            self._emit_sync(record)

    def _emit_sync(self, record: SinkInput) -> None:
        if isinstance(record, LifecycleEventRecord):
            for sink in self._event_sinks:
                try:
                    sink.emit_event(record)
                except Exception as exc:
                    self._sink_error(f"event sink {sink.name!r}", exc)
            return
        for sink in self._metric_sinks:
            try:
                sink.emit_batch(record)
            except Exception as exc:
                self._sink_error(f"metric sink {sink.name!r}", exc)

    def _sink_error(self, context: str, error: Exception) -> None:
        if (
            self._realtime is not None
            and self._config.overflow_policy is OverflowPolicy.FAIL_FAST
        ):
            raise error
        self.handle_export_error(context, error)

    def emit_event(
        self,
        event: LifecycleEventRecord,
        *,
        record_in_ring: bool = False,
        dispatch_record_type: str | None = None,
    ) -> LifecycleEventRecord:
        if record_in_ring:
            self._events.append(event)
        if not self._enabled:
            return event
        if self._event_sinks:
            self._emit(event)
        if dispatch_record_type is not None and self._dispatcher is not None:
            self._dispatcher.enqueue_nowait(
                TelemetryRecord(
                    record_type=dispatch_record_type,
                    timestamp=event.timestamp,
                    source=self._source,
                    spmd_id=event.spmd_id,
                    rank=event.rank,
                    payload=asdict(event),
                )
            )
        return event

    def record_lifecycle_event(
        self,
        *,
        kind: LifecycleEventKind,
        severity: str,
        message: str,
        spmd_id: str | None = None,
        rank: int | None = None,
        details: dict[str, Any] | None = None,
        dispatch_record_type: str | None = "event",
    ) -> LifecycleEventRecord:
        event = LifecycleEventRecord(
            event_id=uuid.uuid4().hex[:16],
            timestamp=time.time(),
            kind=kind,
            severity=severity,
            message=message,
            spmd_id=spmd_id,
            rank=rank,
            details=dict(details) if details else {},
        )
        return self.emit_event(
            event,
            record_in_ring=True,
            dispatch_record_type=dispatch_record_type,
        )

    def enqueue_record(self, record: TelemetryRecord) -> None:
        if self._dispatcher is not None:
            self._dispatcher.enqueue_nowait(record)

    def get_events(
        self, *, limit: int = 100, kind: str | LifecycleEventKind | None = None
    ) -> tuple[LifecycleEventRecord, ...]:
        if limit <= 0:
            raise ValueError(f"limit must be positive, got {limit!r}.")
        events = list(self._events)
        if kind is not None:
            target = kind.value if isinstance(kind, LifecycleEventKind) else kind
            events = [e for e in events if e.kind.value == target]
        return tuple(events[-limit:])

    def handle_export_error(self, context: str, exc: Exception) -> None:
        self._export_errors += 1
        if self._config.overflow_policy is OverflowPolicy.FAIL_FAST:
            raise MonitorExportError(
                f"Monitor {context} failed on {self._source}: {exc}"
            ) from exc
        now = time.monotonic()
        if now - self._last_error_log_ts >= LOG_THROTTLE_S:
            self._last_error_log_ts = now
            logger.error(
                "Monitor %s failed on %s (export_errors=%d): %r",
                context,
                self._source,
                self._export_errors,
                exc,
            )


__all__ = ["MonitorTelemetryBus"]
