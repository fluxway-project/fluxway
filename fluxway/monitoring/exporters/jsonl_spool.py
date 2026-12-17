"""Rotating node-local NDJSON spool exporter (Tier 2, Ray Export API pattern)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import ClassVar

from fluxway.monitoring.contracts import (
    BatchExporterPlugin,
    BatchTelemetryExporter,
    ExporterConfig,
)
from fluxway.monitoring.schema import (
    ExportScope,
    MonitorConfigError,
    TelemetryRecord,
    require_non_empty_str,
    require_non_negative_int,
    require_positive_int,
)

_SAFE_TAG_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True, slots=True)
class JsonlSpoolConfig(ExporterConfig):
    """Configuration for rotating node-local NDJSON telemetry spool files."""

    exporter_name: ClassVar[str] = "jsonl_spool"

    directory: str
    max_file_bytes: int = 64 * 1024 * 1024
    max_backup_count: int = 5
    scope: ExportScope = ExportScope.ALL_ACTORS

    def __post_init__(self) -> None:
        require_non_empty_str(self.directory, "JsonlSpoolConfig.directory")
        require_positive_int(self.max_file_bytes, "JsonlSpoolConfig.max_file_bytes")
        require_non_negative_int(
            self.max_backup_count, "JsonlSpoolConfig.max_backup_count"
        )
        if not isinstance(self.scope, ExportScope):
            raise MonitorConfigError(
                f"JsonlSpoolConfig.scope must be ExportScope, got {self.scope!r}."
            )


class JsonlSpoolBatchExporter(BatchTelemetryExporter):
    """Writes telemetry batches as rotating NDJSON lines for host log shippers."""

    name = "jsonl_spool"

    def __init__(self, config: JsonlSpoolConfig, *, actor_tag: str = "monitor") -> None:
        self._config = config
        self.scope = config.scope
        safe_tag = _SAFE_TAG_RE.sub("_", actor_tag).strip("_") or "monitor"
        self._dir = Path(config.directory)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._file_path = self._dir / f"{safe_tag}_{os.getpid()}.jsonl"
        self._current_bytes = (
            self._file_path.stat().st_size if self._file_path.exists() else 0
        )

    @property
    def file_path(self) -> Path:
        return self._file_path

    async def export_batch(self, records: Sequence[TelemetryRecord]) -> None:
        if not records:
            return
        await asyncio.to_thread(self._write_and_rotate_sync, records)

    def _write_and_rotate_sync(self, records: Sequence[TelemetryRecord]) -> None:
        lines = "".join(
            json.dumps(record.to_json_dict(), separators=(",", ":"), default=str) + "\n"
            for record in records
        )
        data = lines.encode("utf-8")
        if (
            self._current_bytes > 0
            and self._current_bytes + len(data) > self._config.max_file_bytes
        ):
            self._rotate_sync()
        with self._file_path.open("ab") as fh:
            fh.write(data)
        self._current_bytes += len(data)

    def _rotate_sync(self) -> None:
        backups = self._config.max_backup_count
        if backups == 0:
            if self._file_path.exists():
                self._file_path.unlink()
            self._current_bytes = 0
            return
        for idx in range(backups - 1, 0, -1):
            src = self._dir / f"{self._file_path.name}.{idx}"
            dst = self._dir / f"{self._file_path.name}.{idx + 1}"
            if src.exists():
                src.replace(dst)
        if self._file_path.exists():
            first_backup = self._dir / f"{self._file_path.name}.1"
            self._file_path.replace(first_backup)
        self._current_bytes = 0


class _JsonlSpoolExporterPlugin(BatchExporterPlugin[JsonlSpoolConfig]):
    name = "jsonl_spool"
    config_type = JsonlSpoolConfig
    default_scope = ExportScope.ALL_ACTORS

    def create(
        self,
        exporter_config: JsonlSpoolConfig | None,
        *,
        actor_tag: str = "monitor",
    ) -> JsonlSpoolBatchExporter:
        if exporter_config is None:
            raise MonitorConfigError(
                "JsonlSpoolConfig is required for 'jsonl_spool' exporter."
            )
        return JsonlSpoolBatchExporter(exporter_config, actor_tag=actor_tag)


JSONL_SPOOL_EXPORTER_PLUGIN = _JsonlSpoolExporterPlugin()

__all__ = [
    "JSONL_SPOOL_EXPORTER_PLUGIN",
    "JsonlSpoolBatchExporter",
    "JsonlSpoolConfig",
]
