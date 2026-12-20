"""Control-plane runtime configuration, status, and telemetry schemas."""

import os
from enum import StrEnum
from typing import Any

from pydantic import ConfigDict, Field, model_validator

from fluxway.common.core.schema import FluxwayBaseSchema
from fluxway.common.graph.config import DEFAULT_INACTIVITY_TIMEOUT_SECS
from fluxway.common.types.checkpoint import CheckpointRetentionPolicy
from fluxway.common.types.failure import ExecutionFailure

DEFAULT_SNAPSHOT_TIMEOUT_SECS: float = 86400.0


class GlobalState(FluxwayBaseSchema):
    """Global training state aggregated from all SPMDs."""

    current_step: int = 0
    # TODO: Add global metrics (loss, throughput, etc.)
    # TODO: Add checkpoint metadata
    # TODO: Add resource usage statistics


class SPMDState(FluxwayBaseSchema):
    """State of a single SPMD instance."""

    spmd_id: str = ""
    current_step: int = 0
    # TODO: Add SPMD-specific metrics
    # TODO: Add model parameters reference
    # TODO: Add optimizer state reference


# =============================================================================
# Handle Types (Section 3.2.1, 6.1)
# =============================================================================


class LogicalHandle(FluxwayBaseSchema):
    """
    Logical handle providing a stable interface.

    Logical handles don't change when nodes are evicted and restored.
    """

    logical_id: str
    spmd_id: str
    worker_id: str


class ActualHandle(FluxwayBaseSchema):
    """
    Actual handle corresponding to a Ray Actor.

    May change when nodes are evicted and rebuilt.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    actor_handle: Any  # ray.actor.ActorHandle
    worker_id: str
    created_at: float = 0.0  # Creation timestamp


class NodeView(FluxwayBaseSchema):
    """
    Worker's view of the SPMD topology.

    Maintains logical handle mappings for predecessors and successors.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    current_spmd_id: str = ""
    current_worker_id: str = ""
    predecessor_logical_handles: dict[str, list[LogicalHandle]] = Field(
        default_factory=dict
    )
    successor_logical_handles: dict[str, list[LogicalHandle]] = Field(
        default_factory=dict
    )
    handle_mapping: dict[str, ActualHandle] = Field(default_factory=dict)

    def get_predecessor_handles(self, spmd_id: str) -> list[LogicalHandle]:
        """Get all logical handles for a predecessor SPMD."""
        # TODO: Implement handle lookup
        return self.predecessor_logical_handles.get(spmd_id, [])

    def get_successor_handles(self, spmd_id: str) -> list[LogicalHandle]:
        """Get all logical handles for a successor SPMD."""
        # TODO: Implement handle lookup
        return self.successor_logical_handles.get(spmd_id, [])

    def call_logical_handle(self, logical_id: str, method: str, *args, **kwargs):
        """
        Call a method through logical handle, auto-mapping to actual handle.

        TODO: Implement auto-mapping logic
        TODO: Handle node eviction and recovery
        TODO: Implement retry mechanism
        """

    def update_handle_mapping(self, logical_id: str, actual_handle: ActualHandle):
        """Update handle mapping when node changes."""
        # TODO: Implement mapping update

    def handle_node_eviction(self, spmd_id: str):
        """Handle node eviction and trigger recovery."""
        # TODO: Implement eviction handling


# =============================================================================
# Coordinator and Worker Status Types (for heartbeat and state management)
# =============================================================================


class CoordinatorStatus(StrEnum):
    """Coordinator health status."""

    HEALTHY = "healthy"
    WARNING = "warning"
    ERROR = "error"
    TIMEOUT = "timeout"


class WorkerStatus(StrEnum):
    """Worker operational status."""

    INITIALIZING = "initializing"
    READY = "ready"
    RESTORING = "restoring"
    STOPPED = "stopped"
    RUNNING = "running"
    BLOCKED = "blocked"
    ERROR = "error"


class ExecutionWaitState(StrEnum):
    """Worker execution wait classification for diagnostics only."""

    IDLE = "idle"
    OPERATOR_EXECUTION_ACTIVE = "operator_execution_active"
    OPERATOR_ADMISSION_WAIT = "operator_admission_wait"
    SOURCE_ADMISSION_WAIT = "source_admission_wait"
    OUTBOUND_TRANSPORT_WAIT = "outbound_transport_wait"
    INPUT_PREPARE_WAIT = "input_prepare_wait"
    EXECUTION_QUEUE_WAIT = "execution_queue_wait"
    COMPLETION_BARRIER_OR_COORDINATOR_WAIT = "completion_barrier_or_coordinator_wait"


class CheckpointActivityPhase(StrEnum):
    """Worker-local checkpoint activity reported in heartbeats."""

    IDLE = "idle"
    CUTTING = "cutting"
    CAPTURING = "capturing"
    STAGING = "staging"
    COMMITTING = "committing"
    PUBLISHED = "published"
    FAILED = "failed"


class ControllerState(StrEnum):
    """Controller lifecycle phases coordinated by ExecutionLifecycle."""

    INITIALIZING = "initializing"  # Allocating resources, starting SPMDs
    PENDING = "pending"  # Waiting for all coordinators to init (workers_ready)
    TOPOLOGY_REGISTERING = "topology_registering"  # topology registration in progress
    READY = "ready"  # Topology ready, waiting for start
    ACTIVATING = "activating"
    RESUMING = "resuming"
    RUNNING = "running"  # Normal execution
    COMPLETING = "completing"  # Final cleanup after successful execution
    FAILING = "failing"  # Final cleanup after unrecoverable failure
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    COMPLETED = "completed"  # Task completed
    FAILED = "failed"  # Task failed


class ControllerEvent(StrEnum):
    """Events that trigger controller state transitions."""

    INIT_COMPLETE = "init_complete"  # Resources allocated, SPMDs started
    ALL_COORDINATORS_READY = (
        "all_coordinators_ready"  # All coordinators report workers_ready
    )
    ALL_SPMDS_TOPOLOGY_READY = (
        "all_spmds_topology_ready"  # All worker topologies ready after topology
    )
    START = "start"  # Start execution
    ACTIVATION_COMPLETE = "activation_complete"
    RESUME = "resume"
    COORDINATOR_ERROR = "coordinator_error"  # Coordinator heartbeat timeout or error
    ALL_COORDINATORS_COMPLETED = (
        "all_coordinators_completed"  # All coordinators report completion
    )
    CLEANUP_FINISHED = "cleanup_finished"  # Terminal cleanup completed
    CLEANUP_FAILED = "cleanup_failed"  # Terminal cleanup failed
    CANCEL = "cancel"


class CoordinatorState(StrEnum):
    """SPMD Coordinator state machine states."""

    INITIALIZING = "initializing"  # Initializing workers
    READY = "ready"  # Ready, waiting for Controller command
    RESTORING = "restoring"  # Restoring a published checkpoint
    ACTIVATING = "activating"
    RUNNING = "running"  # Running
    BLOCKED = "blocked"  # Blocked
    DRAINING = "draining"  # Draining to checkpoint_object step
    DRAINED = "drained"  # Reached the drain checkpoint_object step
    SNAPSHOTTING = "snapshotting"  # Extracting operator states via save_state
    ERROR = "error"  # Error state
    COMPLETED = "completed"  # Completed
    STOPPING = "stopping"
    STOPPED = "stopped"


class CoordinatorEvent(StrEnum):
    """Events that trigger coordinator state transitions."""

    INIT_COMPLETE = "init_complete"
    INIT_FAILED = "init_failed"
    START = "start"
    ACTIVATION_COMPLETE = "activation_complete"
    WORKER_ERROR = "worker_error"
    COMPONENT_ERROR = "component_error"
    BLOCK_REQUESTED = "block_requested"
    UNBLOCK_REQUESTED = "unblock_requested"
    ALL_WORKERS_COMPLETED = "all_workers_completed"
    COMPLETE = "complete"
    DRAIN_REQUESTED = "drain_requested"
    DRAIN_COMPLETE = "drain_complete"
    SNAPSHOT_REQUESTED = "snapshot_requested"
    RESUME = "resume"
    SNAPSHOT_FAILED = "snapshot_failed"
    RESTORE_REQUESTED = "restore_requested"
    RESTORE_COMPLETE = "restore_complete"
    RESTORE_FAILED = "restore_failed"
    STOP = "stop"
    STOPPED = "stopped"


class _FailureHeartbeat[StatusT](FluxwayBaseSchema):
    status: StatusT
    failure: ExecutionFailure | None = None

    @model_validator(mode="after")
    def validate_failure_status(self):
        is_error = self.status in (WorkerStatus.ERROR, CoordinatorStatus.ERROR)
        if is_error != (self.failure is not None):
            raise ValueError("ERROR heartbeat status and failure must occur together.")
        return self


class WorkerHeartbeat(_FailureHeartbeat[WorkerStatus]):
    """Worker heartbeat data."""

    rank: int
    timestamp: float
    status: WorkerStatus = WorkerStatus.RUNNING
    checkpoint_phase: CheckpointActivityPhase = CheckpointActivityPhase.IDLE
    checkpoint_progress_timestamp: float = 0.0
    checkpoint_id: str | None = None
    checkpoint_completed_units: int = 0
    # Opaque execution metadata for cross-framework diagnostics. Fluxway records
    # it and never interprets framework-specific phases or compilation states.
    execution_generation: int = 0
    execution_operator: str | None = None
    execution_step: int | None = None
    execution_epoch: int = 0
    execution_sequence: int = 0
    execution_in_flight: bool = False
    execution_phase: str | None = None
    execution_phase_age_s: float = 0.0
    execution_activity_age_s: float = 0.0
    committed_progress_age_s: float = 0.0
    execution_wait_state: ExecutionWaitState = ExecutionWaitState.IDLE
    monitor_digest: Any = None


class CoordinatorHeartbeat(_FailureHeartbeat[CoordinatorStatus]):
    """Coordinator heartbeat data reported to Controller."""

    spmd_id: str
    timestamp: float
    status: CoordinatorStatus = CoordinatorStatus.HEALTHY
    state: CoordinatorState = CoordinatorState.INITIALIZING
    num_workers: int = 0
    healthy_num_workers: int = 0
    workers_ready: bool = False  # All workers have reported heartbeat
    topology_ready: bool = False
    monitor_summary: Any = None


class FlowControlState(FluxwayBaseSchema):
    """Coordinator flow-control state reported outside the heartbeat channel."""

    spmd_id: str
    timestamp: float
    paused: bool = False
    epoch: int = 0


class HeartbeatConfig(FluxwayBaseSchema):
    """Heartbeat configuration."""

    heartbeat_interval: float = 10.0  # Heartbeat interval (seconds)
    heartbeat_timeout: float = 600.0  # Heartbeat timeout (seconds)
    max_missed_heartbeats: int = 60  # Maximum missed heartbeats before error


DEFAULT_SOURCE_MAX_IN_FLIGHT_STEPS: int = 100
DEFAULT_SOURCE_PLANNING_WINDOW_STEPS: int = 100
DEFAULT_SOURCE_MAX_PLANNING_RECORDS: int = 1_000_000
DEFAULT_SOURCE_MAX_PLANNING_UNITS: int = 100_000
DEFAULT_SOURCE_MAX_PLANNING_DESCRIPTOR_BYTES: int = 64 * 1024 * 1024


class SourceControlConfig(FluxwayBaseSchema):
    """Configuration for bounded logical source work acquisition."""

    model_config = ConfigDict(extra="forbid")

    max_in_flight_steps: int = Field(
        default=DEFAULT_SOURCE_MAX_IN_FLIGHT_STEPS, gt=0, strict=True
    )
    planning_window_steps: int = Field(
        default=DEFAULT_SOURCE_PLANNING_WINDOW_STEPS, gt=0, strict=True
    )
    max_planning_records: int = Field(
        default=DEFAULT_SOURCE_MAX_PLANNING_RECORDS, gt=0, strict=True
    )
    max_planning_units: int = Field(
        default=DEFAULT_SOURCE_MAX_PLANNING_UNITS, gt=0, strict=True
    )
    max_planning_descriptor_bytes: int = Field(
        default=DEFAULT_SOURCE_MAX_PLANNING_DESCRIPTOR_BYTES, gt=0, strict=True
    )


class CheckpointConfig(FluxwayBaseSchema):
    """Configuration for checkpoint manager."""

    repository_dir: str
    interval_steps: int
    snapshot_timeout_s: float = Field(
        default_factory=lambda: float(
            os.environ.get(
                "FLUXWAY_SNAPSHOT_TIMEOUT_SECS",
                str(DEFAULT_SNAPSHOT_TIMEOUT_SECS),
            )
        )
    )
    inactivity_timeout_s: float = DEFAULT_INACTIVITY_TIMEOUT_SECS
    retention_policy: CheckpointRetentionPolicy = Field(
        default_factory=CheckpointRetentionPolicy
    )
    retention_domains: dict[str, CheckpointRetentionPolicy] = Field(
        default_factory=dict
    )
    restore_scope: tuple[str, ...] | None = None
    restore_spmd_bindings: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_checkpoint_config(self):
        if not self.repository_dir:
            raise ValueError("repository_dir must be non-empty")
        if self.interval_steps < 1:
            raise ValueError("interval_steps must be positive")
        if self.snapshot_timeout_s <= 0:
            raise ValueError("snapshot_timeout_s must be positive")
        if self.inactivity_timeout_s <= 0:
            raise ValueError("inactivity_timeout_s must be positive")
        if any(not domain for domain in self.retention_domains):
            raise ValueError("retention_domains keys must be non-empty")
        if self.restore_scope is not None:
            if not self.restore_scope:
                raise ValueError("restore_scope must not be empty when provided")
            if any(not value for value in self.restore_scope):
                raise ValueError("restore_scope entries must be non-empty")
            if len(set(self.restore_scope)) != len(self.restore_scope):
                raise ValueError("restore_scope entries must be unique")
        if any(
            not source or not target
            for source, target in self.restore_spmd_bindings.items()
        ):
            raise ValueError("restore_spmd_bindings requires non-empty IDs")
        if len(set(self.restore_spmd_bindings.values())) != len(
            self.restore_spmd_bindings
        ):
            raise ValueError("restore_spmd_bindings targets must be unique")
        if self.restore_scope is not None and not set(
            self.restore_spmd_bindings
        ).issubset(self.restore_scope):
            raise ValueError(
                "restore_spmd_bindings sources must belong to restore_scope"
            )
        return self


class AsyncStepConfig(FluxwayBaseSchema):
    """Configuration for async step difference control."""

    max_steps: int | None = None  # Maximum steps to run (global limit)
    node_max_steps: dict[str, int] = Field(
        default_factory=dict
    )  # Per-node step overrides
    default_max_inflight_steps: int = (
        1  # Maximum generic step difference for flow control
    )
    min_lock_duration: float = (
        1.0  # Minimum lock duration (prevent frequent lock/unlock)
    )


class CoordinatorResourceSpec(FluxwayBaseSchema):
    """Coordinator management resource configuration (system default)."""

    num_cpus: float = 1.0
    memory_gb: float = 1.0


class SPMDOpStep(FluxwayBaseSchema):
    """SPMD operation step tracking."""

    spmd_id: str
    completed_step_count: dict[str, int] = Field(
        default_factory=dict
    )  # op_name -> completed count


class OpLockState(FluxwayBaseSchema):
    """Operation lock state."""

    spmd_id: str
    op_name: str  # Operator name
    locked_at: float
    reason: str
