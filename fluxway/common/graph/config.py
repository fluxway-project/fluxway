"""SPMD and task graph declaration configuration models."""

from enum import StrEnum
from typing import Any

from pydantic import ConfigDict, Field

from fluxway.common.core.schema import FluxwayBaseSchema
from fluxway.common.graph.ir import CompiledGraph, DependencySpec, SPMDGraphView
from fluxway.common.graph.spec import OperatorSpec
from fluxway.common.runtime.transport import (
    DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
    DEFAULT_TRANSPORT_TYPE,
)
from fluxway.common.runtime.worker_env import WorkerEnvMode
from fluxway.resources import ResourceProfile

DEFAULT_INACTIVITY_TIMEOUT_SECS: float = 600.0


class TensorProxy(FluxwayBaseSchema):
    """
    A lightweight proxy representing a tensor in the computational graph.

    It uses a globally unique identifier (int TUUID) to track dependencies and
    sharding specifications independently of the variable names used in
    operator functions.
    """

    tuuid: int
    name: str | None = None  # Original name for debugging
    shape: tuple[int, ...] | None = None
    dtype: str | None = None

    def __repr__(self):
        return f"TensorProxy(tuuid={self.tuuid}, name={self.name})"


class NodeType(StrEnum):
    """Node type identifier."""

    SPMD = "spmd"  # Normal SPMD node


class MailboxStatus(FluxwayBaseSchema):
    """Mailbox status for backpressure monitoring."""

    is_full: bool = False
    capacity: int = 100
    current_size: int = 0
    full_ratio: float = 0.8  # Ratio threshold to consider mailbox as full


class SPMDConfig(FluxwayBaseSchema):
    """
    Configuration for a single SPMD (Single Program, Multiple Data) execution unit.

    This defines how the SPMD operates, including its mesh, operators, and execution
    parameters.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Mesh axis configuration (e.g., ("data", 4), ("model", 2))
    spmd_id: str = ""
    graph_view: SPMDGraphView | None = Field(default=None, frozen=True)
    mesh: Any = None  # DeviceMesh (use Any to avoid circular import)

    operator_specs: dict[str, OperatorSpec] = Field(default_factory=dict)
    checkpoint_components: tuple[Any, ...] = ()

    # Static arguments for operators: {arg_name: arg_value}
    static_args: dict[str, Any] = Field(default_factory=dict)

    max_rank_step_skew: int = Field(
        default=0,
        ge=0,
        strict=True,
        description=(
            "Maximum completed-step difference between ranks in this SPMD. "
            "Zero enforces lockstep."
        ),
    )
    # Global step limit for the SPMD. If set, source operators will self-terminate
    max_steps: int | None = None

    # If true, worker will block identically at step=0 until a drain checkpoint_object is provided.
    requires_drain_at_startup: bool = False

    # If true, workers enqueue source operators immediately after topology startup.
    auto_start_source_operators: bool = True

    # Inactivity timeout threshold for checkpointing watchdog
    inactivity_timeout_s: float = DEFAULT_INACTIVITY_TIMEOUT_SECS

    def require_graph_view(self) -> SPMDGraphView:
        if self.graph_view is None:
            raise RuntimeError(
                "SPMDConfig has no graph view. Compile the graph before creating "
                "workers."
            )
        if self.graph_view.spmd_id != self.spmd_id:
            raise RuntimeError(
                f"SPMDConfig {self.spmd_id!r} received graph view for "
                f"{self.graph_view.spmd_id!r}."
            )
        return self.graph_view

    # Per-node Ray runtime_env for Driver/Worker actors.
    # Passed through to .options(runtime_env=...) when creating actors.
    # Example: {"env_vars": {"JAX_PLATFORMS": "gpu"}}
    runtime_env: dict[str, Any] | None = None

    # Dedicated runtime_env for the SPMDDriver actor.
    # The driver is a control-plane actor and MUST NOT inherit GPU-related
    # env_vars (CUDA_VISIBLE_DEVICES / JAX_PLATFORMS=cuda,...) from the
    # worker side, otherwise pickle.loads of jax.Array on the driver will
    # eagerly initialize a CUDA backend in a process that holds no GPU.
    # When None, SPMDManager applies a safe default that explicitly hides
    # GPUs from the driver actor.
    driver_runtime_env: dict[str, Any] | None = None

    # Controls automatic rank/topology process environment variable injection
    # for SPMDWorker Ray actors (pre-spawn runtime_env + early setup_and_start).
    worker_env_mode: WorkerEnvMode = WorkerEnvMode.FLUXWAY_ONLY

    # Transport backend for data plane RPC (e.g. "axon", "ray", "ray_rdt", "local")
    transport_type: str = DEFAULT_TRANSPORT_TYPE
    # Transport-specific options passed to DataPlaneRegistry.build_link_config (OCP)
    transport_options: dict[str, Any] = Field(default_factory=dict)

    data_plane_batch_max_frames: int = 8
    data_plane_batch_flush_us: int = 100
    data_plane_max_in_flight: int = 50
    data_plane_ray_object_store_threshold_bytes: int = Field(
        default=DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
        ge=0,
        strict=True,
        description=(
            "Minimum payload byte size for RayActorDataPlane to spill arrays "
            "into the Ray Plasma Object Store. Set to 0 to disable this path."
        ),
    )

    heartbeat_interval_s: float = 5.0
    # Diagnostic only. A quiet progress interval must not affect liveness.
    execution_progress_warning_s: float = 90.0
    heartbeat_timeout_s: float = 90.0

    # Optional profiler runtime configuration. ``None`` is the zero-overhead path:
    # workers construct the original executors and data-plane handlers directly.
    profiler_config: Any | None = None

    # Optional monitoring configuration propagated from Controller.
    monitor_config: Any | None = None

    @property
    def num_workers(self) -> int:
        """Derive world size (total workers) from mesh size."""
        if self.graph_view is not None:
            return self.graph_view.world_size
        if self.mesh is None:
            return 1
        return int(self.mesh.size)


# =============================================================================
# Resource and Scheduling Types (Section 2.1.2)
# =============================================================================


# =============================================================================
# Graph Builder Types (Based on graph_example.py)
# =============================================================================


class Node(FluxwayBaseSchema):
    """
    Represents a node in the task graph.

    Each node corresponds to an SPMD compute unit with resource requirements
    and connections to other nodes.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str = ""
    resource_profile: ResourceProfile | None = None
    spmd_config: SPMDConfig = Field(default_factory=SPMDConfig)
    node_type: NodeType = NodeType.SPMD  # Node type: SPMD
    spmd_class: type


class Graph(FluxwayBaseSchema):
    """
    Complete task graph with nodes and edges.

    Built using the Builder class for programmatic construction.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = ""
    nodes: dict[str, Node] = Field(default_factory=dict)
    compiled_graph: CompiledGraph | None = Field(default=None, frozen=True)

    def require_compiled_graph(self) -> CompiledGraph:
        if self.compiled_graph is None:
            raise RuntimeError(
                "Graph has no compiled graph. Build it with fluxway.Builder before "
                "starting execution or querying topology."
            )
        return self.compiled_graph

    @property
    def dependency_specs(self) -> tuple[DependencySpec, ...]:
        return self.require_compiled_graph().dependency_specs

    @property
    def source_nodes(self) -> tuple[str, ...]:
        return self.require_compiled_graph().source_spmd_ids

    @property
    def sink_nodes(self) -> tuple[str, ...]:
        return self.require_compiled_graph().sink_spmd_ids

    @property
    def requires_source_control_runtime(self) -> bool:
        """Whether this graph contains a descriptor-backed source operator."""
        return self.require_compiled_graph().requires_source_control_runtime

    @property
    def source_control_spmd_ids(self) -> tuple[str, ...]:
        """Canonical SPMD owners for ordered source-control publication."""
        return self.require_compiled_graph().source_control_spmd_ids


class GraphValidationResult(FluxwayBaseSchema):
    """
    Result of graph validation.

    Contains validation status and any errors/warnings found.
    """

    is_valid: bool = True
    is_acyclic: bool = True
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    unreachable_nodes: list[str] = Field(default_factory=list)
