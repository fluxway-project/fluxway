"""Ray native OpenTelemetry/Prometheus metric sink (Tier 1)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fluxway.monitoring.catalog import get_metric_spec
from fluxway.monitoring.contracts import (
    FunctionMetricSinkPlugin,
    MetricKind,
    MetricSample,
    MetricSink,
    MetricSpec,
)


class RayMetricsSink(MetricSink):
    """Emits SSOT low-cardinality metrics directly to ``ray.util.metrics``."""

    name = "ray"

    __slots__ = ("_counter_cls", "_gauge_cls", "_histogram_cls", "_instruments")

    def __init__(self) -> None:
        import ray
        from ray.util.metrics import Counter, Gauge, Histogram

        if not ray.is_initialized():
            raise RuntimeError(
                "RayMetricsSink requires an initialized Ray runtime (ray.is_initialized() is False)."
            )
        self._counter_cls = Counter
        self._gauge_cls = Gauge
        self._histogram_cls = Histogram
        self._instruments: dict[str, tuple[MetricSpec, frozenset[str], Any]] = {}

    def _get_instrument(self, spec_name: str) -> tuple[MetricSpec, frozenset[str], Any]:
        cached = self._instruments.get(spec_name)
        if cached is not None:
            return cached
        spec = get_metric_spec(spec_name)
        tag_keys = spec.tag_keys if spec.tag_keys else None
        if spec.kind is MetricKind.COUNTER:
            inst = self._counter_cls(
                spec.name, description=spec.description, tag_keys=tag_keys
            )
        elif spec.kind is MetricKind.GAUGE:
            inst = self._gauge_cls(
                spec.name, description=spec.description, tag_keys=tag_keys
            )
        elif spec.kind is MetricKind.HISTOGRAM:
            inst = self._histogram_cls(
                spec.name,
                description=spec.description,
                boundaries=list(spec.boundaries),
                tag_keys=tag_keys,
            )
        else:
            raise ValueError(f"Unsupported metric kind: {spec.kind!r}.")
        triple = (spec, frozenset(spec.tag_keys), inst)
        self._instruments[spec_name] = triple
        return triple

    def emit_batch(self, samples: Sequence[MetricSample]) -> None:
        for sample in samples:
            spec, allowed_tags, instrument = self._get_instrument(sample.spec_name)
            if sample.kind is not spec.kind:
                raise ValueError(
                    f"Metric {spec.name!r} kind mismatch: expected {spec.kind.value!r}, "
                    f"got {sample.kind.value!r}."
                )
            tags: dict[str, str] | None = None
            if sample.tags:
                tags = {}
                for k, v in sample.tags:
                    if k not in allowed_tags:
                        raise ValueError(
                            f"Tag {k!r} is not declared on metric {spec.name!r} "
                            f"(allowed: {spec.tag_keys!r})."
                        )
                    tags[k] = v
            if spec.kind is MetricKind.COUNTER:
                if sample.value < 0:
                    raise ValueError(
                        f"Counter metric {spec.name!r} cannot be incremented by negative value {sample.value}."
                    )
                if sample.value == 0:
                    continue
                instrument.inc(sample.value, tags=tags)
            elif spec.kind is MetricKind.GAUGE:
                instrument.set(sample.value, tags=tags)
            elif spec.kind is MetricKind.HISTOGRAM:
                instrument.observe(sample.value, tags=tags)


RAY_METRICS_SINK_PLUGIN = FunctionMetricSinkPlugin(
    "ray", lambda _actor_tag: RayMetricsSink()
)
