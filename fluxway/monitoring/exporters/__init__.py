"""Layer 3 async Tier 2/3 batch telemetry exporters (lazy facade)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.monitoring.exporters.jsonl_spool import (
        JsonlSpoolBatchExporter,
        JsonlSpoolConfig,
    )
    from fluxway.monitoring.exporters.kafka import (
        KafkaBatchExporter,
        KafkaExporterConfig,
    )
    from fluxway.monitoring.exporters.otlp import (
        OtlpBatchExporter,
        OtlpExporterConfig,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "JsonlSpoolBatchExporter": (
        "fluxway.monitoring.exporters.jsonl_spool",
        "JsonlSpoolBatchExporter",
    ),
    "JsonlSpoolConfig": (
        "fluxway.monitoring.exporters.jsonl_spool",
        "JsonlSpoolConfig",
    ),
    "KafkaBatchExporter": (
        "fluxway.monitoring.exporters.kafka",
        "KafkaBatchExporter",
    ),
    "KafkaExporterConfig": (
        "fluxway.monitoring.exporters.kafka",
        "KafkaExporterConfig",
    ),
    "OtlpBatchExporter": (
        "fluxway.monitoring.exporters.otlp",
        "OtlpBatchExporter",
    ),
    "OtlpExporterConfig": (
        "fluxway.monitoring.exporters.otlp",
        "OtlpExporterConfig",
    ),
}

__all__ = [
    "JsonlSpoolBatchExporter",
    "JsonlSpoolConfig",
    "KafkaBatchExporter",
    "KafkaExporterConfig",
    "OtlpBatchExporter",
    "OtlpExporterConfig",
]


def __getattr__(name: str) -> Any:
    entry = _LAZY_EXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = entry
    value = getattr(importlib.import_module(module_path), attr_name)
    globals()[name] = value
    return value
