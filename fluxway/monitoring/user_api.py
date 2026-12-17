"""ContextVar-bound user custom metrics API (fluxway.metrics)."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
import contextvars
import math

from fluxway.monitoring.pipeline.accumulator import WorkerHotPathAccumulator


class UserMetricsHandle:
    """Operator-scoped handle binding user metrics to (spmd_id, op_name, rank, step)."""

    __slots__ = ("_accumulator", "_spmd_id", "_op_name", "_rank", "_step")

    def __init__(
        self,
        *,
        accumulator: WorkerHotPathAccumulator,
        spmd_id: str,
        op_name: str,
        rank: int,
        step: int | None,
    ) -> None:
        self._accumulator = accumulator
        self._spmd_id = spmd_id
        self._op_name = op_name
        self._rank = rank
        self._step = step

    @property
    def spmd_id(self) -> str:
        return self._spmd_id

    @property
    def op_name(self) -> str:
        return self._op_name

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def step(self) -> int | None:
        return self._step

    def record(self, name: str, value: float) -> None:
        self._accumulator.record_user_gauge(self._op_name, name, value)

    def inc(self, name: str, value: float) -> None:
        self._accumulator.record_user_counter(self._op_name, name, value)

    def observe(self, name: str, value: float) -> None:
        self._accumulator.record_user_observation(self._op_name, name, value)


_ACTIVE_USER_METRICS: contextvars.ContextVar[UserMetricsHandle | None] = (
    contextvars.ContextVar("fluxway_active_user_metrics", default=None)
)


@contextmanager
def bind_user_metrics(
    handle: UserMetricsHandle | None,
) -> Generator[UserMetricsHandle | None, None, None]:
    if handle is None:
        yield None
        return
    token = _ACTIVE_USER_METRICS.set(handle)
    try:
        yield handle
    finally:
        _ACTIVE_USER_METRICS.reset(token)


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Metric name must be a non-empty string, got {name!r}.")
    return name.strip()


def _validate_finite_float(value: float, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(
            f"Metric {name!r} value must be a finite number, got {value!r}."
        )
    return float(value)


def enabled() -> bool:
    """Return True when called inside an operator with monitoring active."""
    return _ACTIVE_USER_METRICS.get() is not None


def record(name: str, value: float) -> None:
    """Record a gauge scalar (e.g. loss, lr) for the active operator."""
    handle = _ACTIVE_USER_METRICS.get()
    if handle is None:
        return
    handle.record(_validate_name(name), _validate_finite_float(value, name))


def inc(name: str, value: float = 1.0) -> None:
    """Increment a monotonic counter (e.g. samples, tokens) for the active operator."""
    handle = _ACTIVE_USER_METRICS.get()
    if handle is None:
        return
    val = _validate_finite_float(value, name)
    if val <= 0.0:
        raise ValueError(f"Counter metric {name!r} increment must be > 0, got {val!r}.")
    handle.inc(_validate_name(name), val)


def observe(name: str, value: float) -> None:
    """Record a distribution/histogram observation (e.g. batch_ms) for the active operator."""
    handle = _ACTIVE_USER_METRICS.get()
    if handle is None:
        return
    handle.observe(_validate_name(name), _validate_finite_float(value, name))


class _MetricsFacade:
    """Ergonomic namespace object exposed as ``fluxway.metrics``."""

    __slots__ = ()

    @staticmethod
    def enabled() -> bool:
        return enabled()

    @staticmethod
    def record(name: str, value: float) -> None:
        record(name, value)

    @staticmethod
    def inc(name: str, value: float = 1.0) -> None:
        inc(name, value)

    @staticmethod
    def observe(name: str, value: float) -> None:
        observe(name, value)


metrics = _MetricsFacade()

__all__ = [
    "UserMetricsHandle",
    "bind_user_metrics",
    "enabled",
    "inc",
    "metrics",
    "observe",
    "record",
]
