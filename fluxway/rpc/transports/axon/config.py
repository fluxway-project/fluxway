"""AxonDataPlane configuration, completion mode, and retention strategy contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from fluxway.common.runtime.transport import DEFAULT_AXON_TIMEOUT_MS
from fluxway.rpc.contracts import (
    TransportConfig,
    WorkerTransportContext,
    coerce_str_enum,
)


class AxonCompletionMode(StrEnum):
    RECEIVER_SUCCESS = "receiver_success"
    SEND_ENQUEUED = "send_enqueued"


def coerce_axon_completion_mode(value: AxonCompletionMode | str) -> AxonCompletionMode:
    return coerce_str_enum(value, AxonCompletionMode, "Axon completion mode")


@runtime_checkable
class AxonBulkRetentionStrategy(Protocol):
    """OCP hook wrapping received bulk tensors (e.g. deferred-materialization handles)."""

    def wrap_received_bulk(
        self, bulk_tensors: tuple[Any, ...], /
    ) -> tuple[Any, ...]: ...


@dataclass(frozen=True, slots=True)
class AxonTransportConfig(TransportConfig):
    transport_type: str = "axon"
    timeout_ms: int = DEFAULT_AXON_TIMEOUT_MS
    thread_pool_size: int | None = None
    allow_heterogeneous_host_metadata: bool = True
    memory_policy_factory: Callable[[WorkerTransportContext], Any] | None = None
    retention_strategy: AxonBulkRetentionStrategy | None = None

    def __post_init__(self) -> None:
        if type(self.timeout_ms) is not int or self.timeout_ms <= 0:
            raise ValueError(
                f"timeout_ms must be a positive int, got {self.timeout_ms!r}."
            )
        if self.thread_pool_size is not None and (
            type(self.thread_pool_size) is not int or self.thread_pool_size <= 0
        ):
            raise ValueError(
                f"thread_pool_size must be a positive int or None, got {self.thread_pool_size!r}."
            )
        if type(self.allow_heterogeneous_host_metadata) is not bool:
            raise TypeError(
                "allow_heterogeneous_host_metadata must be bool, "
                f"got {type(self.allow_heterogeneous_host_metadata).__name__}."
            )


__all__ = [
    "AxonCompletionMode",
    "AxonTransportConfig",
    "AxonBulkRetentionStrategy",
    "coerce_axon_completion_mode",
]
