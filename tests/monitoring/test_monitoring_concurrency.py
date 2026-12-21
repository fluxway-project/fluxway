from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fluxway.common.types import (
    ControllerEvent,
    ControllerState,
    WorkerHeartbeat,
    WorkerStatus,
)
from fluxway.control_plane.state_machine.controller_fsm import ControllerStateMachine
from fluxway.monitoring import (
    ControllerMonitorRuntime,
    CoordinatorMonitorRuntime,
    JsonlSpoolConfig,
    MonitorConfig,
    OverflowPolicy,
    eager_session,
)
from fluxway.monitoring.exporters.kafka import KafkaBatchExporter, KafkaExporterConfig
from fluxway.monitoring.pipeline import AsyncBatchDispatcher, WorkerHotPathAccumulator
from fluxway.monitoring.runtimes.worker import WorkerMonitorRuntime, WorkerSample
from fluxway.monitoring.schema import (
    MonitorExportError,
    MonitorOverflowError,
    TelemetryRecord,
)
from fluxway.monitoring.sinks.memory import InMemoryBatchExporter
from fluxway.spmd_runtime.worker.data_plane_executor import BatchingDataPlaneExecutor


def test_atomic_windows_and_recent_gauges():
    acc = WorkerHotPathAccumulator(max_heartbeat_user_metrics=1)
    acc.record_user_gauge("op", "first", 1)
    acc.record_user_gauge("op", "latest", 2)
    assert acc.drain_delta().heartbeat_user_scalars == {"latest": 2}

    def write():
        for _ in range(10000):
            acc.record_user_counter("op", "samples", 1)

    with ThreadPoolExecutor(4) as pool:
        writers = [pool.submit(write) for _ in range(4)]
        total = 0
        while not all(writer.done() for writer in writers):
            total += sum(acc.drain_delta().user_counters.values())
        for writer in writers:
            writer.result()
    assert total + sum(acc.drain_delta().user_counters.values()) == 40000


@pytest.mark.asyncio
@pytest.mark.parametrize("manual_flush", [False, True])
async def test_cross_thread_wake_and_inflight_close(manual_flush: bool):
    entered, release = asyncio.Event(), asyncio.Event()

    class HeldExporter(InMemoryBatchExporter):
        async def export_batch(self, records):
            entered.set()
            await release.wait()
            await super().export_batch(records)

    exporter = HeldExporter()
    queue = AsyncBatchDispatcher(
        [exporter], source="coordinator", batch_max_records=1, flush_interval_s=60
    )
    if not manual_flush:
        queue.start()
        await asyncio.sleep(0)
    record = TelemetryRecord("event", 1, "coordinator")
    await asyncio.to_thread(queue.enqueue_nowait, record)
    caller = asyncio.create_task(queue.flush()) if manual_flush else None
    await asyncio.wait_for(entered.wait(), 2)
    if caller is not None:
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert queue.pending_records == 1
    close = asyncio.create_task(queue.close())
    await asyncio.sleep(0)
    assert not close.done()
    assert not queue.enqueue_nowait(record)
    release.set()
    await asyncio.wait_for(close, 2)
    assert exporter.snapshot() == (record,)
    assert queue.pending_records == 0


@pytest.mark.asyncio
async def test_controller_cancel_starts_cleanup_even_when_full():
    monitor = ControllerMonitorRuntime(
        MonitorConfig(
            metric_sinks=(),
            event_sinks=(),
            batch_exporters=("memory",),
            queue_capacity=1,
            overflow_policy=OverflowPolicy.FAIL_FAST,
        )
    )
    cleanup = Mock()
    machine = ControllerStateMachine(
        Mock(
            _profiler_runtime=None,
            _monitor=monitor,
            _execution_lifecycle=SimpleNamespace(begin_terminal_cleanup=cleanup),
        )
    )
    monitor.observe_state_transition(machine.state)
    with pytest.raises(MonitorOverflowError):
        await machine.trigger_event(ControllerEvent.CANCEL)
    cleanup.assert_called_once_with(ControllerState.CANCELLING)
    await monitor.stop()


@pytest.mark.asyncio
async def test_worker_sampling_releases_loop_and_reports_errors(monkeypatch):
    from fluxway.monitoring.runtimes import worker

    entered, release = threading.Event(), threading.Event()
    runtime = WorkerMonitorRuntime(
        MonitorConfig(metric_sinks=(), event_sinks=()), spmd_id="g", rank=0
    )
    owner = threading.get_ident()

    def blocked(backend):
        assert threading.get_ident() != owner
        entered.set()
        assert release.wait(3)
        raise OSError("collector failed")

    monkeypatch.setattr(worker, "collect_process_resources", blocked)
    fail = Mock()
    runtime.start_sampling(60, lambda: WorkerSample(completed_steps_total=1), fail)
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        assert runtime.latest_digest is None
    finally:
        release.set()
        await runtime.stop()
    assert runtime.export_errors == 1
    fail.assert_not_called()


@pytest.mark.asyncio
async def test_coordinator_hook_and_read_only_queries():
    loop = asyncio.get_running_loop()
    seen = asyncio.Event()

    class Hook:
        async def on_anomaly(self, record):
            assert asyncio.get_running_loop() is loop
            seen.set()

    runtime = CoordinatorMonitorRuntime(
        MonitorConfig(metric_sinks=("memory",), event_sinks=()),
        spmd_id="g",
        num_workers=1,
    )
    runtime.start()
    runtime.register_anomaly_hook(Hook())
    for status in (WorkerStatus.READY, WorkerStatus.RUNNING):
        heartbeat = WorkerHeartbeat(
            status=status, rank=0, timestamp=1, committed_progress_age_s=300
        )
        summary = await asyncio.to_thread(
            runtime.build_coordinator_summary,
            worker_heartbeats={0: heartbeat},
            worker_steps_by_rank={},
        )
        assert summary is not None
        assert bool(summary.active_anomalies) == (status is WorkerStatus.RUNNING)
    await asyncio.wait_for(seen.wait(), 2)
    from fluxway.monitoring.sinks.memory import InMemoryMetricSink

    sink = runtime.metric_sinks[0]
    assert isinstance(sink, InMemoryMetricSink)
    samples = sink.snapshot()
    assert (
        runtime.get_detail().summary == runtime.get_detail(include_workers=True).summary
    )
    assert samples == sink.snapshot()
    await runtime.stop()


def test_sync_eager_drains_spool(tmp_path: Path):
    with eager_session(
        MonitorConfig(
            metric_sinks=(),
            event_sinks=(),
            batch_exporters=(JsonlSpoolConfig(str(tmp_path)),),
        )
    ) as session:
        with session.track_op("op"):
            pass
    (path,) = tmp_path.glob("*.jsonl")
    assert len(path.read_text().splitlines()) == 1


@pytest.mark.asyncio
async def test_delivery_errors_are_not_flush_success():
    class Producer:
        def produce(self, *, on_delivery, **kwargs):
            on_delivery("delivery timeout", None)

        def flush(self, timeout):
            return 0

    exporter = KafkaBatchExporter(
        KafkaExporterConfig("test"), producer_factory=lambda _: Producer()
    )
    with pytest.raises(MonitorExportError, match="delivery timeout"):
        await exporter.export_batch([TelemetryRecord("event", 1, "coordinator")])


@pytest.mark.asyncio
async def test_physical_batch_and_logical_wait():
    acc = WorkerHotPathAccumulator()
    executor = BatchingDataPlaneExecutor(monitor_accumulator=acc)
    calls = []

    async def receive(frames):
        calls.append(len(frames))

    handler = Mock(receive_transport_frames=receive)
    plan = Mock(source_spmd_id="A", rank=0, op_name="op")

    def send(step):
        return executor._enqueue_batch_delivery(
            handler=handler,
            frames=(Mock(),),
            compiled_plan=plan,
            output_step=step,
            context_index=0,
            target_spmd_id="B",
            target_rank=0,
            batch_seq=step,
            profiler_recorder=None,
            batch_max_frames=2,
            batch_flush_us=100000,
            schedule_key=(step, 0, 0, "op"),
            payload_bytes=8,
        )

    await asyncio.gather(send(0), send(1))
    await executor.close()
    stats = acc.drain_delta().transport
    assert calls == [2]
    assert stats.batches_sent == stats.delivery_latency_count == 1
    assert stats.frames_sent == stats.queue_wait_count == 2
    assert stats.bytes_sent == 16
    assert stats.queue_wait_sum_ms > 0


@pytest.mark.asyncio
async def test_shutdown_timeout_keeps_inflight_sample_alive():
    from fluxway.monitoring.pipeline.bus import MonitorTelemetryBus

    bus = MonitorTelemetryBus(
        MonitorConfig(metric_sinks=(), event_sinks=(), shutdown_timeout_s=0.05),
        source="worker",
        actor_tag="worker",
        is_worker=True,
    )
    entered, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def sample():
        entered.set()
        await release.wait()
        completed.set()

    fail = Mock()
    bus.sample_periodically(60, sample, fail)
    await asyncio.wait_for(entered.wait(), 2)
    with pytest.raises(MonitorExportError, match="timed out"):
        await bus.stop()
    release.set()
    await bus.stop()
    assert completed.is_set()
    fail.assert_not_called()


@pytest.mark.asyncio
async def test_background_failure_notifies_owner_without_another_write():
    from fluxway.monitoring.contracts import FunctionMetricSinkPlugin
    from fluxway.monitoring.registry import MonitorSinkRegistry
    from fluxway.monitoring.sinks.memory import InMemoryMetricSink

    class BrokenSink(InMemoryMetricSink):
        def emit_batch(self, samples):
            raise OSError("unavailable")

    registry = MonitorSinkRegistry()
    registry.register_metric_plugin(
        FunctionMetricSinkPlugin("broken", lambda _: BrokenSink())
    )
    runtime = ControllerMonitorRuntime(
        MonitorConfig(
            metric_sinks=("broken",),
            event_sinks=(),
            registry=registry,
            overflow_policy=OverflowPolicy.FAIL_FAST,
        )
    )
    failure = asyncio.get_running_loop().create_future()
    runtime.start()
    runtime.start_sampling(60, lambda: asyncio.sleep(0), failure.set_result)
    runtime.observe_state_transition(ControllerState.RUNNING)
    assert isinstance(await asyncio.wait_for(failure, 2), MonitorExportError)
    with pytest.raises(MonitorExportError, match="unavailable"):
        await runtime.stop()
    assert runtime.export_errors == 1


def test_jax_aggregates_local_devices_without_combining_peaks():
    from fluxway.common.tensor.backend.jax import JaxBackend

    devices = [
        SimpleNamespace(
            memory_stats=lambda n=n: {"bytes_in_use": n, "peak_bytes_in_use": 10}
        )
        for n in (3, 5)
    ]
    backend = object.__new__(JaxBackend)
    backend._jax = Mock(
        config=SimpleNamespace(jax_default_device=None),
        Device=type("Device", (), {}),
        default_backend=lambda: "gpu",
        local_devices=lambda backend: devices,
    )
    stats = backend.memory_stats()
    assert stats.allocated_bytes == 8
    assert stats.peak_allocated_bytes is stats.reserved_bytes is None


def test_frame_metadata_uses_dlpack_shape_without_materialization():
    import numpy as np
    from fluxway.rpc.primitives import capture_payload_metadata

    segment = SimpleNamespace(
        shape=(2, 3), dtype=np.dtype("float32"), __dlpack__=Mock()
    )
    events, size = capture_payload_metadata(
        (segment, np.ones(3, dtype="uint8")), measure_bytes=True
    )
    segment.__dlpack__.assert_not_called()
    assert events == () and size == 27


def test_template_windows_belong_to_each_cache():
    from fluxway.transport.communication import (
        TransportFrameTemplateCache,
        TransportFrameTemplateKey,
    )

    cache = TransportFrameTemplateCache()
    cache.get(TransportFrameTemplateKey(0, 0, 0, 1, ()))
    assert cache.drain_stats() == (0, 1, 0)
    assert cache.drain_stats() == (0, 0, 0)
    assert cache.stats() == (0, 1, 0)
    assert TransportFrameTemplateCache().drain_stats() == (0, 0, 0)


def test_summary_preserves_bytes_across_skipped_and_repeated_heartbeats():
    config = MonitorConfig(metric_sinks=(), event_sinks=())
    worker = WorkerMonitorRuntime(config, spmd_id="g", rank=0)
    coordinator = CoordinatorMonitorRuntime(config, spmd_id="g", num_workers=1)

    def sample(size):
        assert worker.accumulator is not None
        worker.accumulator.record_transport_send(
            frames=1, bytes_count=size, delivery_ms=1
        )
        return worker.collect_heartbeat_digest(completed_steps_total=1)

    def report(digest):
        heartbeat = SimpleNamespace(monitor_digest=digest)
        coordinator.observe_worker_heartbeat(0, heartbeat)
        summary = coordinator.build_coordinator_summary(
            worker_heartbeats={}, worker_steps_by_rank={}
        )
        assert summary is not None
        return summary.bytes_sent_delta

    digest = sample(42)
    assert report(digest) == 42
    assert report(digest) == 0
    sample(15)
    assert report(sample(8)) == 23
