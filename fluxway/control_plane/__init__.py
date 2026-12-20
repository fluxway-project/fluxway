"""Control Plane: Core coordination layer for the training framework."""

# Ensure INFO logs are visible even when importing this subpackage directly.
from fluxway.common.core.logging import ensure_logging_configured


from .graph import GraphBuilder, FunctionalGraph
from .scheduler import ClusterPlacementScheduler
from .spmd_manager import SPMDManager, SPMDHandle
from .snapshot_store import ControlPlaneSnapshotStore
from .heartbeat import CoordinatorHeartbeatMonitor
from .state_machine import ControllerStateMachine
from .step_progress import StepProgressTracker
from .errors import ExecutionFailedError
from fluxway.common.runtime.components import (
    ControlPlaneComponent,
    ControlPlaneComponentRegistry,
    TransactionalControlPlaneComponent,
    CoordinatorComponentContext,
    CoordinatorComponentRegistry,
)
from fluxway.common.ingestion.ledger_client import SourceWorkClient
from .source_control import SourceControlRuntime
from .logical_work_ledger import LogicalWorkEpoch, LogicalWorkLedger, StepBatchLayout
from .ingestion import (
    AlgebraicLayoutCompiler,
    CanonicalWorkInterval,
    CompiledIngestionLayout,
    CompiledWorkSpan,
    DirectIngestionSourceDescriptor,
    EncodedWorkerLayoutDescriptor,
    SourceLayoutCompletion,
    IngestionLayoutActivation,
    IngestionLayoutActivationComponent,
    SourceLayoutActivation,
    IngestionLayoutEpoch,
    IngestionLayoutPlanningComponent,
    IngestionLayoutReceiver,
    IngestionSourceAdapter,
    LayoutCompileRequest,
    AssignmentPolicy,
    LayoutUnitDescriptor,
    RankDemand,
    ReaderGroupDemand,
    ReaderTopologyDescriptor,
    WorkerCompiledLayout,
    WorkerLayoutDescriptor,
    ingestion_worker_id,
    validate_canonical_work_intervals,
)
from .execution import start, GraphExecution
from .checkpointer import (
    CheckpointComponentRegistration,
    CheckpointComponentRegistry,
    SaveSession,
    CheckpointCut,
    FluxwayCheckpointer,
    InlineCheckpointComponent,
    SafeTensorsCheckpointComponent,
    CloudpickleCheckpointComponent,
    OrbaxCheckpointComponent,
)

__all__ = [
    "GraphBuilder",
    "FunctionalGraph",
    "ClusterPlacementScheduler",
    "SPMDManager",
    "SPMDHandle",
    "ControlPlaneSnapshotStore",
    "CoordinatorHeartbeatMonitor",
    "ControllerStateMachine",
    "StepProgressTracker",
    "ExecutionFailedError",
    "ControlPlaneComponent",
    "ControlPlaneComponentRegistry",
    "TransactionalControlPlaneComponent",
    "CoordinatorComponentContext",
    "CoordinatorComponentRegistry",
    "SourceWorkClient",
    "SourceControlRuntime",
    "LogicalWorkEpoch",
    "LogicalWorkLedger",
    "StepBatchLayout",
    "EncodedWorkerLayoutDescriptor",
    "DirectIngestionSourceDescriptor",
    "IngestionLayoutActivation",
    "IngestionLayoutActivationComponent",
    "SourceLayoutActivation",
    "SourceLayoutCompletion",
    "IngestionLayoutEpoch",
    "WorkerLayoutDescriptor",
    "AlgebraicLayoutCompiler",
    "CanonicalWorkInterval",
    "CompiledIngestionLayout",
    "CompiledWorkSpan",
    "IngestionLayoutPlanningComponent",
    "IngestionLayoutReceiver",
    "LayoutCompileRequest",
    "AssignmentPolicy",
    "LayoutUnitDescriptor",
    "RankDemand",
    "ReaderGroupDemand",
    "ReaderTopologyDescriptor",
    "WorkerCompiledLayout",
    "validate_canonical_work_intervals",
    "IngestionSourceAdapter",
    "ingestion_worker_id",
    "start",
    "GraphExecution",
    "FluxwayCheckpointer",
    "SaveSession",
    "CheckpointComponentRegistration",
    "CheckpointComponentRegistry",
    "CheckpointCut",
    "InlineCheckpointComponent",
    "SafeTensorsCheckpointComponent",
    "CloudpickleCheckpointComponent",
    "OrbaxCheckpointComponent",
]

ensure_logging_configured()
