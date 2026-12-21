"""Unit tests for JsonlSpool, OTLP, Kafka, Logging, Memory, and Ray sinks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fluxway.monitoring.contracts import MetricKind, MetricSample
from fluxway.monitoring.exporters.jsonl_spool import (
    JsonlSpoolBatchExporter,
    JsonlSpoolConfig,
)
from fluxway.monitoring.exporters.kafka import KafkaBatchExporter, KafkaExporterConfig
from fluxway.monitoring.exporters.otlp import OtlpBatchExporter, OtlpExporterConfig
from fluxway.monitoring.registry import get_sink_registry
from fluxway.monitoring.schema import (
    LifecycleEventKind,
    LifecycleEventRecord,
    MonitorExportError,
    TelemetryRecord,
)


@pytest.mark.asyncio
async def test_jsonl_spool_writes_and_rotates(tmp_path: Path) -> None:
    cfg = JsonlSpoolConfig(
        directory=str(tmp_path),
        max_file_bytes=120,
        max_backup_count=2,
    )
    exporter = JsonlSpoolBatchExporter(cfg, actor_tag="worker_train_0")
    for idx in range(5):
        await exporter.export_batch(
            [
                TelemetryRecord(
                    record_type="worker_digest",
                    timestamp=1000.0 + idx,
                    source="worker:train:0",
                    spmd_id="train",
                    rank=0,
                    payload={"step": idx, "msg": "x" * 60},
                )
            ]
        )
    await exporter.close()
    files = sorted(p.name for p in tmp_path.iterdir())
    assert exporter.file_path.name in files
    assert f"{exporter.file_path.name}.1" in files
    lines = exporter.file_path.read_text(encoding="utf-8").strip().splitlines()
    parsed = json.loads(lines[-1])
    assert parsed["spmd_id"] == "train"
    assert parsed["payload"]["step"] == 4


@pytest.mark.asyncio
async def test_otlp_exporter_http_json_and_protobuf_fail_fast() -> None:
    captured: list[tuple[str, bytes, dict[str, str]]] = []

    async def fake_post(
        url: str, body: bytes, headers: dict[str, str], timeout_s: float
    ) -> int:
        del timeout_s
        captured.append((url, body, headers))
        return 200

    cfg = OtlpExporterConfig(
        endpoint="http://otel-collector:4318",
        protocol="http/json",
        headers=(("X-Cluster", "prod"),),
    )
    exporter = OtlpBatchExporter(cfg, transport_post=fake_post)
    await exporter.export_batch(
        [
            TelemetryRecord(
                record_type="spmd_summary",
                timestamp=1700000000.0,
                source="coordinator:train",
                spmd_id="train",
                payload={"step_rate_total_hz": 12.5},
            )
        ]
    )
    await exporter.close()
    assert len(captured) == 1
    url, body, headers = captured[0]
    assert url == "http://otel-collector:4318/v1/logs"
    assert headers["Content-Type"] == "application/json"
    assert headers["X-Cluster"] == "prod"
    decoded = json.loads(body.decode("utf-8"))
    assert "resourceLogs" in decoded
    log_rec = decoded["resourceLogs"][0]["scopeLogs"][0]["logRecords"][0]
    assert json.loads(log_rec["body"]["stringValue"])["step_rate_total_hz"] == 12.5

    # Non-2xx status raises MonitorExportError
    async def failing_post(
        url: str, body: bytes, headers: dict[str, str], timeout_s: float
    ) -> int:
        del url, body, headers, timeout_s
        return 503

    bad_exporter = OtlpBatchExporter(cfg, transport_post=failing_post)
    with pytest.raises(MonitorExportError, match="503"):
        await bad_exporter.export_batch(
            [TelemetryRecord(record_type="event", timestamp=1.0, source="ctrl")]
        )

    # http/protobuf fails fast when fluxway[otel] is not installed
    proto_cfg = OtlpExporterConfig(
        endpoint="http://otel-collector:4318", protocol="http/protobuf"
    )
    with pytest.raises(ImportError, match="fluxway\\[otel\\]"):
        OtlpBatchExporter(proto_cfg)


@pytest.mark.asyncio
async def test_kafka_exporter_with_injected_producer_and_missing_extra() -> None:
    produced: list[tuple[str, bytes | None, bytes]] = []
    flushed = {"count": 0}

    class _FakeProducer:
        def __init__(self, conf: dict[str, Any]) -> None:
            self.conf = conf

        def produce(
            self, *, topic: str, key: bytes | None, value: bytes, on_delivery: Any
        ) -> None:
            produced.append((topic, key, value))
            on_delivery(None, None)

        def poll(self, timeout: float) -> int:
            del timeout
            return 0

        def flush(self, timeout: float) -> int:
            del timeout
            flushed["count"] += 1
            return 0

    cfg = KafkaExporterConfig(
        bootstrap_servers="kafka:9092",
        topic="fluxway.metrics",
        compression_type="lz4",
    )
    exporter = KafkaBatchExporter(
        cfg, producer_factory=lambda conf: _FakeProducer(dict(conf))
    )
    await exporter.export_batch(
        [
            TelemetryRecord(
                record_type="spmd_summary",
                timestamp=1.0,
                source="coordinator:train",
                spmd_id="train",
                payload={"ok": True},
            )
        ]
    )
    await exporter.close()
    assert len(produced) == 1
    topic, key, value = produced[0]
    assert topic == "fluxway.metrics"
    assert key == b"train"
    assert json.loads(value.decode("utf-8"))["payload"]["ok"] is True
    assert flushed["count"] == 1

    # Without confluent-kafka installed, default factory raises clear ImportError
    with pytest.raises(ImportError, match="fluxway\\[kafka\\]"):
        KafkaBatchExporter(cfg)


def test_logging_and_memory_sinks_via_registry() -> None:
    reg = get_sink_registry()
    mem_m = reg.create_metric_sink("memory")
    log_m = reg.create_metric_sink("logging", actor_tag="test")
    sample = MetricSample(
        "fluxway_spmd_completed_step",
        MetricKind.GAUGE,
        42.0,
        (("spmd_id", "s"), ("op_name", "op")),
    )
    mem_m.emit_batch([sample])
    log_m.emit_batch([sample])

    mem_e = reg.create_event_sink("memory")
    log_e = reg.create_event_sink("logging")
    evt = LifecycleEventRecord(
        event_id="e1",
        timestamp=1.0,
        kind=LifecycleEventKind.STATE_TRANSITION,
        severity="info",
        message="running",
        spmd_id="s",
    )
    mem_e.emit_event(evt)
    log_e.emit_event(evt)
