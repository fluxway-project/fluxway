"""Unit tests for MonitorConfig, catalog cardinality guardrails, and fail-fast contracts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, cast, get_type_hints

import pytest

from fluxway.monitoring import (
    FORBIDDEN_TAG_KEYS,
    METRIC_SPECS,
    AnomalyThresholds,
    AsyncBatchDispatcher,
    BatchExporterPlugin,
    BatchTelemetryExporter,
    ExporterConfig,
    ExportScope,
    JsonlSpoolConfig,
    KafkaExporterConfig,
    MetricGranularity,
    MonitorConfig,
    MonitorConfigError,
    MonitorLevel,
    OtlpExporterConfig,
    OverflowPolicy,
    TelemetryRecord,
    get_metric_spec,
)
from fluxway.monitoring.registry import MonitorSinkRegistry, get_sink_registry


def test_default_monitor_config_is_lightweight_and_enabled() -> None:
    cfg = MonitorConfig()
    assert cfg.enabled is True
    assert cfg.level is MonitorLevel.STANDARD
    assert cfg.granularity is MetricGranularity.SPMD
    assert cfg.metric_sinks == ("ray",)
    assert cfg.event_sinks == ("ray_events",)
    assert cfg.batch_exporters == ()
    assert cfg.overflow_policy is OverflowPolicy.DROP_OLDEST
    assert cfg.ray_state_poll_interval_s is None


def test_disabled_monitor_config_has_zero_sinks() -> None:
    cfg = MonitorConfig.disabled()
    assert cfg.enabled is False
    assert cfg.metric_sinks == ()
    assert cfg.event_sinks == ()
    assert cfg.batch_exporters == ()


def test_config_rejects_invalid_values_and_duplicate_exporters() -> None:
    with pytest.raises(MonitorConfigError):
        MonitorConfig(batch_flush_interval_s=0.0)
    with pytest.raises(MonitorConfigError):
        MonitorConfig(queue_capacity=0)
    with pytest.raises(MonitorConfigError):
        MonitorConfig(max_user_metrics=8, max_heartbeat_user_metrics=16)
    with pytest.raises(MonitorConfigError, match="Duplicate batch exporter"):
        MonitorConfig(
            batch_exporters=(
                JsonlSpoolConfig(directory="/tmp/a"),
                JsonlSpoolConfig(directory="/tmp/b"),
            )
        )
    with pytest.raises(MonitorConfigError):
        MonitorConfig(batch_exporters=cast(Any, (123,)))
    with pytest.raises(MonitorConfigError):
        AnomalyThresholds(straggler_ratio=1.0)
    with pytest.raises(MonitorConfigError):
        AnomalyThresholds(critical_stall_multiplier=0.5)
    with pytest.raises(MonitorConfigError):
        AnomalyThresholds(memory_pressure_ratio=1.5)
    with pytest.raises(MonitorConfigError):
        AnomalyThresholds(memory_pressure_ratio=0.95, critical_memory_ratio=0.90)
    with pytest.raises(MonitorConfigError):
        AnomalyThresholds(heartbeat_degraded_ratio=0.9, critical_heartbeat_ratio=0.8)
    with pytest.raises(MonitorConfigError):
        JsonlSpoolConfig(directory="")
    with pytest.raises(MonitorConfigError):
        OtlpExporterConfig(endpoint="http://localhost:4318", protocol=cast(Any, "grpc"))
    with pytest.raises(MonitorConfigError):
        KafkaExporterConfig(bootstrap_servers="")
    with pytest.raises(MonitorConfigError):
        KafkaExporterConfig(bootstrap_servers="localhost:9092", flush_timeout_s=0.0)


@pytest.mark.parametrize(
    "options",
    [
        {"capacity": 0},
        {"capacity": -1},
        {"batch_max_records": 0},
        {"flush_interval_s": float("nan")},
        {"flush_interval_s": 0},
        {"overflow_policy": "fail_fast"},
    ],
)
def test_dispatcher_rejects_invalid_options(options: dict[str, Any]) -> None:
    with pytest.raises(MonitorConfigError):
        AsyncBatchDispatcher([], source="test", **options)


def test_registry_config_contract() -> None:
    assert get_type_hints(MonitorConfig)["registry"] == MonitorSinkRegistry | None
    with pytest.raises(MonitorConfigError, match="registry"):
        MonitorConfig(registry=cast(Any, False))


def test_catalog_enforces_no_forbidden_unbounded_tag_keys() -> None:
    assert len(METRIC_SPECS) >= 25
    for name, spec in METRIC_SPECS.items():
        assert name.startswith("fluxway_")
        assert FORBIDDEN_TAG_KEYS.isdisjoint(spec.tag_keys)
    assert get_metric_spec("fluxway_spmd_completed_step").tag_keys == (
        "spmd_id",
        "op_name",
    )
    with pytest.raises(KeyError):
        get_metric_spec("fluxway_nonexistent_metric")


def test_sink_registry_fail_fast_on_unknown_and_missing_config() -> None:
    registry = get_sink_registry()
    with pytest.raises(MonitorConfigError, match="Unknown metric sink"):
        registry.create_metric_sink("does_not_exist")

    # Passing bare string for typed-config exporters fails fast
    for name in ("jsonl_spool", "otlp", "kafka"):
        with pytest.raises(MonitorConfigError):
            registry.create_batch_exporter(name)
        with pytest.raises(MonitorConfigError, match="requires"):
            registry.select(MonitorConfig(batch_exporters=(name,)))

    # Fresh registry isolates scope resolution and supports custom metric/event plugins
    from fluxway.monitoring.sinks.memory import (
        MEMORY_EVENT_SINK_PLUGIN,
        InMemoryEventSink,
    )

    custom_reg = MonitorSinkRegistry()
    assert custom_reg.registered_names("metric") == ()
    custom_reg.register_event_plugin(MEMORY_EVENT_SINK_PLUGIN)
    assert isinstance(custom_reg.create_event_sink("memory"), InMemoryEventSink)

    # Scope filtering keeps AGGREGATED remote exporters off workers without importing them
    kafka_cfg = MonitorConfig(
        metric_sinks=("memory",),
        event_sinks=("memory",),
        batch_exporters=(
            KafkaExporterConfig(
                bootstrap_servers="localhost:9092", scope=ExportScope.AGGREGATED
            ),
            OtlpExporterConfig(
                endpoint="http://localhost:4318", scope=ExportScope.AGGREGATED
            ),
        ),
    )
    worker_exporters = registry.create_batch_exporters_for_scope(
        kafka_cfg.batch_exporters,
        is_worker=True,
        actor_tag="worker_test",
    )
    assert worker_exporters == []


def test_custom_ocp_exporter_config_and_plugin_without_modifying_monitor_config() -> (
    None
):
    @dataclass(frozen=True, slots=True)
    class _CustomAggConfig(ExporterConfig):
        exporter_name: ClassVar[str] = "custom_agg"
        dsn: str
        scope: ExportScope = ExportScope.AGGREGATED

    class _CustomAggregatedExporter(BatchTelemetryExporter):
        name = "custom_agg"
        scope = ExportScope.AGGREGATED

        def __init__(self, dsn: str) -> None:
            self.dsn = dsn

        async def export_batch(self, records: Sequence[TelemetryRecord]) -> None:
            del records

    class _CustomAggregatedPlugin(BatchExporterPlugin[_CustomAggConfig]):
        name = "custom_agg"
        config_type = _CustomAggConfig
        default_scope = ExportScope.AGGREGATED

        def create(
            self,
            exporter_config: _CustomAggConfig | None,
            *,
            actor_tag: str = "monitor",
        ) -> _CustomAggregatedExporter:
            del actor_tag
            assert exporter_config is not None
            return _CustomAggregatedExporter(exporter_config.dsn)

    reg = MonitorSinkRegistry()
    reg.register_batch_plugin(_CustomAggregatedPlugin())
    cfg = MonitorConfig(
        metric_sinks=(),
        event_sinks=(),
        batch_exporters=(_CustomAggConfig(dsn="clickhouse://localhost:9000"),),
    )
    assert (
        reg.create_batch_exporters_for_scope(
            cfg.batch_exporters, is_worker=True, actor_tag="worker_0"
        )
        == []
    )
    agg = reg.create_batch_exporters_for_scope(
        cfg.batch_exporters, is_worker=False, actor_tag="coordinator_0"
    )
    assert len(agg) == 1
    assert isinstance(agg[0], _CustomAggregatedExporter)
    assert agg[0].dsn == "clickhouse://localhost:9000"
