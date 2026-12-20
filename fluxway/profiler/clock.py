from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import threading
import time
from typing import Any

from fluxway.profiler.errors import (
    ClockSyncUnstable,
    MissingAxonNativeHybridLogicalClockError,
)
from fluxway.profiler.record import TraceCarrier, TraceClockSource, merge_hlc
from fluxway.rpc.contracts import HybridLogicalClockBridge


@dataclass(frozen=True, slots=True)
class ClockCalibration:
    monotonic_to_epoch_offset_ns: int
    uncertainty_ns: int

    @classmethod
    def measure(
        cls,
        *,
        rounds: int,
        max_uncertainty_ns: int,
    ) -> ClockCalibration:
        if rounds <= 0:
            raise ValueError("clock calibration rounds must be positive.")
        best_offset = 0
        best_uncertainty = 1 << 62
        best_start = 0
        best_end = 0
        for _ in range(rounds):
            start = time.perf_counter_ns()
            epoch = time.time_ns()
            end = time.perf_counter_ns()
            midpoint = (start + end) // 2
            uncertainty = (end - start) // 2
            if uncertainty < best_uncertainty:
                best_offset = epoch - midpoint
                best_uncertainty = uncertainty
                best_start = start
                best_end = end
        if best_uncertainty > max_uncertainty_ns:
            raise ClockSyncUnstable(
                sender_ts_ns=best_start,
                receiver_ts_ns=best_end,
                max_uncertainty_ns=max_uncertainty_ns,
            )
        return cls(
            monotonic_to_epoch_offset_ns=best_offset,
            uncertainty_ns=best_uncertainty,
        )


class RayHybridLogicalClockBridge:
    def receive(self, carrier: TraceCarrier) -> TraceCarrier:
        physical, logical = merge_hlc(time.perf_counter_ns(), 0, carrier)
        return replace(
            carrier,
            receiver_hlc_physical_ns=physical,
            receiver_hlc_logical=logical,
            clock_source=int(TraceClockSource.FLUXWAY_RAY),
        )

    def receive_carrier(self, carrier: TraceCarrier, result: Any) -> TraceCarrier:
        del result
        return self.receive(carrier)


class AxonNativeHybridLogicalClockBridge:
    def receive_result(self, carrier: TraceCarrier, result: Any) -> TraceCarrier:
        physical = getattr(result, "native_hlc_physical_ns", None)
        logical = getattr(result, "native_hlc_logical", None)
        metadata = None
        if physical is None or logical is None:
            metadata = getattr(result, "metadata", None)
            if metadata is not None:
                physical = getattr(metadata, "native_hlc_physical_ns", physical)
                logical = getattr(metadata, "native_hlc_logical", logical)
        if physical is None or logical is None or int(physical) <= 0:
            raise MissingAxonNativeHybridLogicalClockError(
                result_type=type(result).__qualname__,
                has_metadata=metadata is not None,
            )
        return replace(
            carrier,
            receiver_hlc_physical_ns=int(physical),
            receiver_hlc_logical=int(logical),
            clock_source=int(TraceClockSource.AXON_NATIVE),
        )

    def receive_carrier(self, carrier: TraceCarrier, result: Any) -> TraceCarrier:
        return self.receive_result(carrier, result)


_CLOCK_BRIDGE_LOCK = threading.RLock()
_CLOCK_BRIDGE_FACTORIES: dict[str, Callable[[], HybridLogicalClockBridge]] = {
    "ray": RayHybridLogicalClockBridge,
    "axon": AxonNativeHybridLogicalClockBridge,
}


def register_clock_bridge(
    clock_mode: str,
    factory: Callable[[], HybridLogicalClockBridge],
) -> None:
    """Register an HLC clock bridge factory for a transport clock_mode (OCP)."""
    normalized = clock_mode.strip().lower()
    if not normalized:
        raise ValueError("clock_mode must be a non-empty string.")
    with _CLOCK_BRIDGE_LOCK:
        _CLOCK_BRIDGE_FACTORIES[normalized] = factory


def resolve_clock_bridge(
    clock_mode: str,
    clock_bridge_factory: Callable[[], HybridLogicalClockBridge] | None = None,
) -> HybridLogicalClockBridge:
    """Resolve the HLC clock bridge from an explicit factory or registered clock_mode."""
    if clock_bridge_factory is not None:
        return clock_bridge_factory()
    normalized = clock_mode.strip().lower()
    with _CLOCK_BRIDGE_LOCK:
        factory = _CLOCK_BRIDGE_FACTORIES.get(normalized)
        if factory is None:
            registered = sorted(_CLOCK_BRIDGE_FACTORIES)
            raise ValueError(
                f"Unsupported transport clock_mode={clock_mode!r}; registered modes: "
                f"{registered}."
            )
    return factory()
