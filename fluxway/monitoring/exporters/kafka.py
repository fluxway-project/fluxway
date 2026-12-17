"""Optional C++ librdkafka (confluent-kafka) batch exporter (Tier 3, fluxway[kafka])."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from typing import Any, ClassVar

from fluxway.monitoring.contracts import (
    BatchExporterPlugin,
    BatchTelemetryExporter,
    ExporterConfig,
)
from fluxway.monitoring.schema import (
    ExportScope,
    MonitorConfigError,
    MonitorExportError,
    TelemetryRecord,
    require_non_empty_str,
    require_non_negative_int,
    require_positive_finite,
    require_positive_int,
)

KafkaProducerFactory = Callable[[Mapping[str, Any]], Any]


@dataclass(frozen=True, slots=True)
class KafkaExporterConfig(ExporterConfig):
    """Configuration for optional high-throughput confluent-kafka batch exporter."""

    exporter_name: ClassVar[str] = "kafka"

    bootstrap_servers: str
    topic: str = "fluxway.telemetry"
    client_id: str = "fluxway-monitor"
    compression_type: str = "lz4"
    linger_ms: int = 50
    batch_size: int = 65536
    flush_timeout_s: float = 5.0
    extra_config: tuple[tuple[str, Any], ...] = ()
    scope: ExportScope = ExportScope.AGGREGATED

    def __post_init__(self) -> None:
        require_non_empty_str(
            self.bootstrap_servers, "KafkaExporterConfig.bootstrap_servers"
        )
        require_non_empty_str(self.topic, "KafkaExporterConfig.topic")
        require_non_empty_str(self.client_id, "KafkaExporterConfig.client_id")
        require_non_negative_int(self.linger_ms, "KafkaExporterConfig.linger_ms")
        require_positive_int(self.batch_size, "KafkaExporterConfig.batch_size")
        require_positive_finite(
            self.flush_timeout_s, "KafkaExporterConfig.flush_timeout_s"
        )
        if not isinstance(self.scope, ExportScope):
            raise MonitorConfigError(
                f"KafkaExporterConfig.scope must be ExportScope, got {self.scope!r}."
            )


def _default_producer_factory(conf: Mapping[str, Any]) -> Any:
    try:
        from confluent_kafka import Producer
    except ImportError as exc:
        raise ImportError(
            "KafkaBatchExporter requires optional extra 'fluxway[kafka]'. "
            "Install with: pip install 'fluxway[kafka]'."
        ) from exc
    return Producer(dict(conf))


class KafkaBatchExporter(BatchTelemetryExporter):
    """High-throughput librdkafka batch exporter with explicit ExportScope control."""

    name = "kafka"

    def __init__(
        self,
        config: KafkaExporterConfig,
        *,
        producer_factory: KafkaProducerFactory | None = None,
    ) -> None:
        self._config = config
        self.scope = config.scope
        conf: dict[str, Any] = {
            "bootstrap.servers": config.bootstrap_servers,
            "client.id": config.client_id,
            "compression.type": config.compression_type,
            "linger.ms": config.linger_ms,
            "batch.size": config.batch_size,
        }
        for key, value in config.extra_config:
            conf[key] = value
        factory = producer_factory or _default_producer_factory
        self._producer = factory(conf)

    async def export_batch(self, records: Sequence[TelemetryRecord]) -> None:
        if not records:
            return
        await asyncio.to_thread(self._produce_batch_sync, records)

    def _produce_batch_sync(self, records: Sequence[TelemetryRecord]) -> None:
        errors = []
        confirmed = 0

        def on_delivery(error: Any, message: Any) -> None:
            nonlocal confirmed
            if error is not None:
                errors.append(error)
            confirmed += 1

        try:
            for record in records:
                self._producer.produce(
                    topic=self._config.topic,
                    key=record.spmd_id.encode() if record.spmd_id else None,
                    value=json.dumps(
                        record.to_json_dict(), separators=(",", ":"), default=str
                    ).encode(),
                    on_delivery=on_delivery,
                )
        finally:
            self._flush_sync()
        if errors:
            raise MonitorExportError(
                f"Kafka failed to deliver {len(errors)} records: {errors[0]}"
            )
        if confirmed != len(records):
            raise MonitorExportError(
                f"Kafka confirmed {confirmed} of {len(records)} records"
            )

    def _flush_sync(self) -> None:
        remaining = self._producer.flush(self._config.flush_timeout_s)
        if remaining and int(remaining) > 0:
            raise MonitorExportError(
                f"KafkaBatchExporter failed to flush {remaining} queued messages."
            )


class _KafkaExporterPlugin(BatchExporterPlugin[KafkaExporterConfig]):
    name = "kafka"
    config_type = KafkaExporterConfig
    default_scope = ExportScope.AGGREGATED

    def create(
        self,
        exporter_config: KafkaExporterConfig | None,
        *,
        actor_tag: str = "monitor",
    ) -> KafkaBatchExporter:
        del actor_tag
        if exporter_config is None:
            raise MonitorConfigError(
                "KafkaExporterConfig is required for 'kafka' exporter."
            )
        return KafkaBatchExporter(exporter_config)


KAFKA_EXPORTER_PLUGIN = _KafkaExporterPlugin()

__all__ = [
    "KAFKA_EXPORTER_PLUGIN",
    "KafkaBatchExporter",
    "KafkaExporterConfig",
    "KafkaProducerFactory",
]
