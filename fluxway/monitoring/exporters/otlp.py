"""OTLP/HTTP batch telemetry exporter (Tier 3: native http/json or fluxway[otel] protobuf)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import importlib
import importlib.util
import json
from typing import Any, ClassVar, Literal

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
    require_positive_finite,
)

OtlpTransportPost = Callable[[str, bytes, dict[str, str], float], Awaitable[int]]


@dataclass(frozen=True, slots=True)
class OtlpExporterConfig(ExporterConfig):
    """Configuration for OTLP/HTTP batch telemetry exporter."""

    exporter_name: ClassVar[str] = "otlp"

    endpoint: str
    protocol: Literal["http/json", "http/protobuf"] = "http/json"
    headers: tuple[tuple[str, str], ...] = ()
    timeout_s: float = 5.0
    scope: ExportScope = ExportScope.AGGREGATED

    def __post_init__(self) -> None:
        require_non_empty_str(self.endpoint, "OtlpExporterConfig.endpoint")
        if self.protocol not in ("http/json", "http/protobuf"):
            raise MonitorConfigError(
                "OtlpExporterConfig.protocol must be 'http/json' or 'http/protobuf', "
                f"got {self.protocol!r}."
            )
        require_positive_finite(self.timeout_s, "OtlpExporterConfig.timeout_s")
        if not isinstance(self.scope, ExportScope):
            raise MonitorConfigError(
                f"OtlpExporterConfig.scope must be ExportScope, got {self.scope!r}."
            )
        for pair in self.headers:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not isinstance(pair[1], str)
            ):
                raise MonitorConfigError(
                    f"OtlpExporterConfig.headers entries must be (str, str), got {pair!r}."
                )


def _records_to_otlp_logs_json(records: Sequence[TelemetryRecord]) -> dict[str, Any]:
    log_records: list[dict[str, Any]] = []
    for rec in records:
        ts_ns = str(int(rec.timestamp * 1_000_000_000))
        attrs: list[dict[str, Any]] = [
            {"key": "fluxway.record_type", "value": {"stringValue": rec.record_type}},
            {"key": "fluxway.source", "value": {"stringValue": rec.source}},
        ]
        if rec.spmd_id is not None:
            attrs.append(
                {"key": "fluxway.spmd_id", "value": {"stringValue": rec.spmd_id}}
            )
        if rec.rank is not None:
            attrs.append({"key": "fluxway.rank", "value": {"intValue": str(rec.rank)}})
        log_records.append(
            {
                "timeUnixNano": ts_ns,
                "observedTimeUnixNano": ts_ns,
                "body": {
                    "stringValue": json.dumps(
                        rec.payload, separators=(",", ":"), default=str
                    )
                },
                "attributes": attrs,
            }
        )
    return {
        "resourceLogs": [
            {
                "resource": {
                    "attributes": [
                        {
                            "key": "service.name",
                            "value": {"stringValue": "fluxway"},
                        }
                    ]
                },
                "scopeLogs": [
                    {
                        "scope": {"name": "fluxway.monitoring"},
                        "logRecords": log_records,
                    }
                ],
            }
        ]
    }


def _encode_otlp_logs_protobuf(records: Sequence[TelemetryRecord]) -> bytes:
    json_format = importlib.import_module("google.protobuf.json_format")
    logs_pb2 = importlib.import_module(
        "opentelemetry.proto.collector.logs.v1.logs_service_pb2"
    )
    msg = logs_pb2.ExportLogsServiceRequest()
    json_format.ParseDict(_records_to_otlp_logs_json(records), msg)
    return bytes(msg.SerializeToString())


class OtlpBatchExporter(BatchTelemetryExporter):
    """Exports structured telemetry batches via OTLP/HTTP (JSON or optional protobuf)."""

    name = "otlp"

    def __init__(
        self,
        config: OtlpExporterConfig,
        *,
        transport_post: OtlpTransportPost | None = None,
    ) -> None:
        self._config = config
        self.scope = config.scope
        self._endpoint = config.endpoint.rstrip("/")
        if not self._endpoint.endswith("/v1/logs"):
            self._url = f"{self._endpoint}/v1/logs"
        else:
            self._url = self._endpoint
        self._transport_post = transport_post
        self._session: Any | None = None

        if config.protocol == "http/protobuf":
            try:
                spec = importlib.util.find_spec("opentelemetry.proto.collector.logs.v1")
            except ModuleNotFoundError:
                spec = None
            if spec is None:
                raise ImportError(
                    "OtlpBatchExporter(protocol='http/protobuf') requires optional "
                    "extra 'fluxway[otel]'. Install with: pip install 'fluxway[otel]'."
                )
        if transport_post is None and importlib.util.find_spec("aiohttp") is None:
            raise ImportError("OtlpBatchExporter requires 'aiohttp'.")

    async def export_batch(self, records: Sequence[TelemetryRecord]) -> None:
        if not records:
            return
        body, headers = await asyncio.to_thread(self._encode, records)
        status = await self._post(self._url, body, headers, self._config.timeout_s)
        if not 200 <= status < 300:
            raise MonitorExportError(
                f"OTLP endpoint {self._url!r} returned HTTP status {status}."
            )

    def _encode(
        self, records: Sequence[TelemetryRecord]
    ) -> tuple[bytes, dict[str, str]]:
        headers = dict(self._config.headers)
        if self._config.protocol == "http/protobuf":
            body = _encode_otlp_logs_protobuf(records)
            headers["Content-Type"] = "application/x-protobuf"
        else:
            body = json.dumps(
                _records_to_otlp_logs_json(records), separators=(",", ":"), default=str
            ).encode("utf-8")
            headers["Content-Type"] = "application/json"

        return body, headers

    async def _post(
        self, url: str, body: bytes, headers: dict[str, str], timeout_s: float
    ) -> int:
        if self._transport_post is not None:
            return await self._transport_post(url, body, headers, timeout_s)
        import aiohttp

        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=timeout_s)
            self._session = aiohttp.ClientSession(timeout=timeout)
        async with self._session.post(url, data=body, headers=headers) as resp:
            return int(resp.status)

    async def close(self) -> None:
        session = self._session
        self._session = None
        if session is not None and not session.closed:
            await session.close()


class _OtlpExporterPlugin(BatchExporterPlugin[OtlpExporterConfig]):
    name = "otlp"
    config_type = OtlpExporterConfig
    default_scope = ExportScope.AGGREGATED

    def create(
        self,
        exporter_config: OtlpExporterConfig | None,
        *,
        actor_tag: str = "monitor",
    ) -> OtlpBatchExporter:
        del actor_tag
        if exporter_config is None:
            raise MonitorConfigError(
                "OtlpExporterConfig is required for 'otlp' exporter."
            )
        return OtlpBatchExporter(exporter_config)


OTLP_EXPORTER_PLUGIN = _OtlpExporterPlugin()

__all__ = [
    "OTLP_EXPORTER_PLUGIN",
    "OtlpBatchExporter",
    "OtlpExporterConfig",
    "OtlpTransportPost",
]
