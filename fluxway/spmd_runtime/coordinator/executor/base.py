from __future__ import annotations

from dataclasses import dataclass, field
from abc import ABC, abstractmethod
from typing import Any, TYPE_CHECKING

from fluxway.common.types.drain import DrainAdmission

if TYPE_CHECKING:
    from fluxway.monitoring.schema import WorkerTelemetryDigest
    from fluxway.common.ingestion.coordinator_control import CoordinatorControlRequest
    from fluxway.profiler.record import ProfilerSnapshot, RecordingChange
    from fluxway.rpc.contracts import PeerEndpointDescriptor, TransportConfig


@dataclass(slots=True)
class WorkerShutdownResult:
    errors: list[Exception] = field(default_factory=list)
    digests: dict[int, WorkerTelemetryDigest] = field(default_factory=dict)


class AbstractWorkerExecutor(ABC):
    """Abstract base class for executing commands across a fleet of SPMD workers."""

    @abstractmethod
    async def activate_execution(self) -> None: ...

    @abstractmethod
    async def start_workers(
        self, spmd_id: str, coordinator_handle: Any, controller_handle: Any
    ) -> None: ...

    @abstractmethod
    async def stop_workers(self) -> WorkerShutdownResult: ...

    @abstractmethod
    def get_attested_node_ids(self) -> tuple[str, ...]: ...

    @abstractmethod
    def get_worker_handles(self) -> dict[int, Any]: ...

    @abstractmethod
    async def export_data_plane_endpoints(
        self,
        transport_type: str,
        transport_config: TransportConfig | None = None,
    ) -> dict[int, PeerEndpointDescriptor]: ...

    @abstractmethod
    async def register_endpoint_topology(
        self,
        predecessor_endpoints: dict[str, dict[int, PeerEndpointDescriptor]],
        successor_endpoints: dict[str, dict[int, PeerEndpointDescriptor]],
        predecessor_count: int,
        successor_count: int,
        local_spmd_code: int,
        spmd_id_by_code: dict[int, str],
        *,
        predecessor_configs: dict[str, TransportConfig],
        successor_configs: dict[str, TransportConfig],
    ) -> None: ...

    @abstractmethod
    async def inspect_operator_state(self) -> dict[int, Any]: ...

    @abstractmethod
    async def export_profiler_snapshots(
        self,
        *,
        timeout_s: float | None = None,
        best_effort: bool = False,
    ) -> dict[Any, Any]: ...

    @abstractmethod
    async def set_profiler_recording(
        self, change: RecordingChange
    ) -> dict[int, ProfilerSnapshot | None]: ...

    @abstractmethod
    async def set_drain_boundary(self, admission: DrainAdmission) -> None: ...

    @abstractmethod
    def clear_drain_boundary(self) -> None: ...

    @abstractmethod
    async def checkpoint_prepare_save(
        self,
        repository_root: str,
        checkpoint_id: str,
        attempt_id: str,
        permit: Any,
        cut: Any,
    ) -> None: ...

    @abstractmethod
    async def checkpoint_save(self) -> list[tuple[int, Any, Any]]: ...

    @abstractmethod
    async def checkpoint_finish_save(self) -> None: ...

    @abstractmethod
    async def checkpoint_commit_save(self, gathered_records: Any) -> Any: ...

    @abstractmethod
    async def checkpoint_rollback_save(self) -> None: ...

    @abstractmethod
    async def checkpoint_publish_save(self) -> bool: ...

    @abstractmethod
    async def checkpoint_restore(self, *args: Any, **kwargs: Any) -> None: ...

    @abstractmethod
    def block_worker_op(
        self, rank: int, op_name: str, op_runnable_epoch: int
    ) -> None: ...

    @abstractmethod
    def unblock_worker_op(
        self, rank: int, op_name: str, op_runnable_epoch: int
    ) -> None: ...

    @abstractmethod
    def update_worker_allowed_step(
        self, op_name: str, allowed_step: int, credit_epoch: int = 0
    ) -> None: ...

    @abstractmethod
    def broadcast_control_argument(
        self, target_op: str, names: list[str], step: int, values: list[Any]
    ) -> None: ...

    @abstractmethod
    async def dispatch(self, request: CoordinatorControlRequest) -> object: ...

    @abstractmethod
    def pause_sources(self) -> None: ...

    @abstractmethod
    def resume_sources(self) -> None: ...

    @abstractmethod
    async def start_source_operators(self) -> None: ...
