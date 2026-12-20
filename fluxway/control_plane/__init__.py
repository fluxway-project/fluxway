"""Control Plane: Core coordination layer for the training framework."""

# Ensure INFO logs are visible even when importing this subpackage directly.
from fluxway.common.core.logging import ensure_logging_configured


from .graph import Builder, FunctionalGraph
from .scheduler import Scheduler
from .spmd_manager import SPMDManager, SPMDHandle
from .state_manager import StateManager
from .heartbeat import HeartbeatManager
from .state_machine import ControllerStateMachine
from .async_manager import AsyncStepManager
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
    CompiledSegment,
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
    StateCheckpointComponent,
    SafeTensorsCheckpointComponent,
    WorkerLocalCheckpointComponent,
    OrbaxCheckpointComponent,
)

__all__ = [
    "Builder",
    "FunctionalGraph",
    "Scheduler",
    "SPMDManager",
    "SPMDHandle",
    "StateManager",
    "HeartbeatManager",
    "ControllerStateMachine",
    "AsyncStepManager",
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
    "CompiledSegment",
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
    "StateCheckpointComponent",
    "SafeTensorsCheckpointComponent",
    "WorkerLocalCheckpointComponent",
    "OrbaxCheckpointComponent",
]

ensure_logging_configured()
