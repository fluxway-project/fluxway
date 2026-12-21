"""
Fluxway: A distributed deep learning framework for large-scale training.

Features:
- Dual-Plane Propagation Protocol
- Dual-Stream Convergence
- Asynchronous Execution
- Graph-based Orchestration

Usage:
    import fluxway as fw
    from fluxway import Control, Data, ResourceProfile, spmd

    @fw.data_type()
    class MyData:
        id: Control[int]
        tensor: Data[torch.Tensor]

    # Use tuple-based mesh with user-defined axis names
    @spmd(
        resource_profile=ResourceProfile(base={"CPU": 4, "GPU": 2}),
        mesh_axis_names=("data", "model"),
        mesh_axis_shapes=(4, 2),
    )
    class MySPMD:
        def forward(self, data):
            return process(data)
"""

import ml_dtypes as _ml_dtypes  # noqa: F401

# Force logging to be visible across the Ray driver + Ray worker processes.
# Users of this repo want INFO logs by default.
from fluxway.common.core.logging import (
    ensure_logging_configured as _ensure_logging_configured,
    get_logger,
)
from fluxway.common.core.markers import Control, ControlFlow, Data, DataFlow

# SPMD & Common Types (imported first to initialize type definitions and prevent circular imports)
from fluxway.common.graph.config import Graph, GraphNode, SPMDConfig
from fluxway.common.tensor.backend import (
    TensorBackendRegistration,
    TensorBackendRegistry,
    configure_worker_backend,
    get_backend,
    set_backend,
    use_backend,
)
from fluxway.common.tensor.index_descriptor import (
    ContinuousIndex,
    ExplicitIndex,
    IndexDescriptor,
    IndexMorphology,
    IndexPattern,
    RaggedIndex,
)
from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.common.tensor.sharding import (
    ChunkPartition,
    CyclicPartition,
    FunctionPartition,
    GreedyPartition,
    IndexedChunkPartition,
    IndexedModuloPartition,
    P,
    PartitionSpec,
    PartitionStrategy,
    PhysicalLayout,
    ShardingConfig,
    ShardingSpec,
)
from fluxway.common.tensor.transport_tensor import SymmetryReceipt, TransportTensor
from fluxway.common.types.checkpoint import RestoreOptions
from fluxway.common.types.configs import (
    AsyncStepConfig,
    CheckpointConfig,
    HeartbeatConfig,
    SourceControlConfig,
)
from fluxway.common.types.failure import ExecutionFailure

# Decorators & Operator Declarations
from fluxway.common.graph.context import (
    OperatorContext,
    get_current_context,
    operator_context,
)
from fluxway.common.graph.decorators import (
    data_type,
    get_spmd_config,
    operator,
    requires_worker_process,
    spmd,
    spmd_source,
)
from fluxway.common.graph.bind import bind_spmd
from fluxway.common.graph.compiler import compile_graph
from fluxway.common.graph.execution_layout import (
    contiguous_step_cycle_groups,
    strided_step_cycle_groups,
)
from fluxway.common.graph.transfer import UnitRouting, WholeUnitRouting

# Resource Registry & Execution Binding
from fluxway.common.runtime.shared_object_registry import (
    SharedObjectHandle,
    SharedObjectRegistry,
    bind_shared_object_registry,
    get_active_shared_object_registry,
    reset_active_shared_object_registry,
    set_active_shared_object_registry,
)
from fluxway.common.graph.logical_partition_binding import LogicalPartitionBinding

# Control Plane, Graph & Orchestration
from fluxway.control_plane import (
    GraphBuilder,
    ExecutionFailedError,
    FunctionalGraph,
    GraphExecution,
    start,
)
from fluxway.runner import run_in_sandbox
from fluxway.common.graph.diagnostics import (
    CrossLaneExclusiveLockWarning,
    FluxwayGraphWarning,
    GraphCompileDiagnostic,
    PhaseGraphHOLBlockingWarning,
)
from fluxway.common.graph.policy import (
    AsyncPolicy,
    InputBarrierConfig,
    GraphExecutionMode,
    PeriodicInputBarrierConfig,
    SchedulePolicy,
    StandardInputBarrierConfig,
    StatePolicy,
)
from fluxway.common.runtime.worker_env import WorkerEnvMode
from fluxway.common.graph.spec import OperatorSpec
from fluxway.common.coherence import TensorAccessIntent
from fluxway import checkpoint, monitoring, profiler, reader
from fluxway.monitoring import (
    AnomalyRecord,
    AnomalySeverity,
    AnomalyThresholds,
    ClusterHealthSnapshot,
    EagerMonitorSession,
    ExportScope,
    ExporterConfig,
    JsonlSpoolConfig,
    KafkaExporterConfig,
    LifecycleEventKind,
    LifecycleEventRecord,
    MetricGranularity,
    MonitorConfig,
    MonitorLevel,
    OtlpExporterConfig,
    OverflowPolicy,
    SPMDTelemetryDetail,
    SPMDTelemetrySummary,
    WorkerTelemetryDigest,
    eager_session,
)
from fluxway.monitoring.user_api import metrics
from fluxway.visualization import view_graph, visualize_graph

# Placement & Scheduling Engine
from fluxway.placement import (
    AFFINITY_FIRST,
    PlacementAttestationError,
    PlacementContractError,
    PlacementError,
    PlacementGroupTimeoutError,
    PlacementInfeasibleError,
    PlacementMaterializationError,
    PlacementRecipe,
    PlacementRuntimeConfig,
    PlacementSolveTimeoutError,
    ResourceProfile,
    ResourceScale,
    SPMDRef,
    affinity_constraints,
    affinity_coverage,
    all_of,
    all_workers,
    allocated_quanta,
    any_of,
    cardinality,
    co_location_mass,
    difference,
    disjoint,
    equal,
    incident_spmds,
    instance,
    intersection,
    isolated_spmds,
    less_equal,
    lexicographic,
    max_min,
    maximize,
    maximize_majorization,
    minimize,
    negate,
    occupancy,
    rank,
    ranks,
    resource_capacity,
    resource_fragmentation,
    resource_usage,
    subseteq,
    support,
    target_occupancy,
    union,
    weighted_dominant_share,
    workers,
)

__all__ = [
    # Decorators & Operator Declarations
    "Control",
    "ControlFlow",
    "Data",
    "DataFlow",
    "data_type",
    "get_spmd_config",
    "operator",
    "requires_worker_process",
    "spmd",
    "spmd_source",
    "bind_spmd",
    "contiguous_step_cycle_groups",
    "strided_step_cycle_groups",
    "OperatorContext",
    "OperatorSpec",
    "get_current_context",
    "operator_context",
    "FluxwayGraphWarning",
    "CrossLaneExclusiveLockWarning",
    "PhaseGraphHOLBlockingWarning",
    "GraphCompileDiagnostic",
    # Execution, Scheduling & Barrier Policies
    "AsyncPolicy",
    "SchedulePolicy",
    "StatePolicy",
    "InputBarrierConfig",
    "StandardInputBarrierConfig",
    "PeriodicInputBarrierConfig",
    "AsyncStepConfig",
    "CheckpointConfig",
    "HeartbeatConfig",
    "RestoreOptions",
    "SourceControlConfig",
    "GraphExecutionMode",
    "WorkerEnvMode",
    "TensorAccessIntent",
    # Graph & Orchestration
    "GraphBuilder",
    "FunctionalGraph",
    "GraphExecution",
    "compile_graph",
    "start",
    "run_in_sandbox",
    "view_graph",
    "visualize_graph",
    # SPMD, Mesh, Routing & Common Types
    "DeviceMesh",
    "Graph",
    "GraphNode",
    "SPMDConfig",
    "UnitRouting",
    "WholeUnitRouting",
    "ExecutionFailure",
    "ExecutionFailedError",
    "get_logger",
    # Sharding, Tensor & Layout Primitives
    "ChunkPartition",
    "ContinuousIndex",
    "CyclicPartition",
    "ExplicitIndex",
    "FunctionPartition",
    "GreedyPartition",
    "IndexDescriptor",
    "IndexMorphology",
    "IndexPattern",
    "IndexedChunkPartition",
    "IndexedModuloPartition",
    "P",
    "PartitionSpec",
    "PartitionStrategy",
    "PhysicalLayout",
    "RaggedIndex",
    "ShardingConfig",
    "ShardingSpec",
    "SymmetryReceipt",
    "TransportTensor",
    "TensorBackendRegistration",
    "TensorBackendRegistry",
    "configure_worker_backend",
    "get_backend",
    "set_backend",
    "use_backend",
    # Resource Registry & Execution Binding
    "SharedObjectHandle",
    "SharedObjectRegistry",
    "LogicalPartitionBinding",
    "bind_shared_object_registry",
    "get_active_shared_object_registry",
    "reset_active_shared_object_registry",
    "set_active_shared_object_registry",
    # Subpackage Facades
    "checkpoint",
    "metrics",
    "monitoring",
    "profiler",
    "reader",
    # Monitoring & Observability
    "AnomalyRecord",
    "AnomalySeverity",
    "AnomalyThresholds",
    "ClusterHealthSnapshot",
    "EagerMonitorSession",
    "ExportScope",
    "ExporterConfig",
    "JsonlSpoolConfig",
    "KafkaExporterConfig",
    "LifecycleEventKind",
    "LifecycleEventRecord",
    "MetricGranularity",
    "MonitorConfig",
    "MonitorLevel",
    "OtlpExporterConfig",
    "OverflowPolicy",
    "SPMDTelemetryDetail",
    "SPMDTelemetrySummary",
    "WorkerTelemetryDigest",
    "eager_session",
    # Placement & Scheduling Engine
    "AFFINITY_FIRST",
    "PlacementRecipe",
    "PlacementRuntimeConfig",
    "ResourceProfile",
    "ResourceScale",
    "SPMDRef",
    # Placement Exceptions
    "PlacementAttestationError",
    "PlacementContractError",
    "PlacementError",
    "PlacementGroupTimeoutError",
    "PlacementInfeasibleError",
    "PlacementMaterializationError",
    "PlacementSolveTimeoutError",
    # Placement Constraint & Objective DSL
    "affinity_constraints",
    "affinity_coverage",
    "all_of",
    "all_workers",
    "allocated_quanta",
    "any_of",
    "cardinality",
    "co_location_mass",
    "difference",
    "disjoint",
    "equal",
    "incident_spmds",
    "instance",
    "intersection",
    "isolated_spmds",
    "less_equal",
    "lexicographic",
    "max_min",
    "maximize",
    "maximize_majorization",
    "minimize",
    "negate",
    "occupancy",
    "rank",
    "ranks",
    "resource_capacity",
    "resource_fragmentation",
    "resource_usage",
    "subseteq",
    "support",
    "target_occupancy",
    "union",
    "weighted_dominant_share",
    "workers",
]

_ensure_logging_configured()
del _ml_dtypes, _ensure_logging_configured
