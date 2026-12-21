"""SPMD and task graph declaration configuration models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, TypedDict

from pydantic import ConfigDict, Field, field_validator

from fluxway.common.core.schema import FluxwayBaseSchema
from fluxway.common.graph.ir import CompiledGraph, DependencySpec, SPMDGraphView
from fluxway.common.graph.spec import OperatorSpec
from fluxway.common.runtime.transport import (
    DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
    DEFAULT_TRANSPORT_TYPE,
    validate_ray_object_store_threshold_bytes,
)
from fluxway.common.runtime.worker_env import WorkerEnvMode, coerce_worker_env_mode
from fluxway.common.tensor.backend.registry import TensorBackendRegistry
from fluxway.resources import ResourceProfile

DEFAULT_INACTIVITY_TIMEOUT_SECS: float = 600.0
DEFAULT_TENSOR_BACKEND: str = "hybrid"
DEFAULT_HEARTBEAT_INTERVAL_S: float = 5.0
DEFAULT_EXECUTION_PROGRESS_WARNING_S: float = 90.0
DEFAULT_HEARTBEAT_TIMEOUT_S: float = 90.0
DEFAULT_MAX_RANK_STEP_SKEW: int = 0


def validate_checkpoint_components(value: Any) -> tuple[Any, ...]:
    from fluxway.common.types.checkpoint_component import (
        CheckpointComponentRegistration,
    )

    if not isinstance(value, tuple):
        raise TypeError("checkpoint_components must be a tuple")
    invalid = [
        component
        for component in value
        if not isinstance(component, CheckpointComponentRegistration)
    ]
    if invalid:
        raise TypeError(
            "checkpoint_components must contain CheckpointComponentRegistration instances"
        )
    component_ids = [component.descriptor.component_id for component in value]
    if len(component_ids) != len(set(component_ids)):
        raise ValueError("checkpoint_components must have unique component IDs")
    return value


def normalize_transport_type(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"transport_type must be a non-empty str, got {value!r}.")
    return value.strip().lower()


def normalize_transport_options(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise TypeError(
            f"transport_options must be a mapping or None, got {type(value).__name__}."
        )
    return dict(value)


class SPMDDeclarationKwargs(TypedDict, total=False):
    """Single source of truth for keyword options shared by @spmd, @spmd_source, and bind_spmd."""

    resource_profile: ResourceProfile | None
    runtime_env: dict[str, Any] | None
    coordinator_runtime_env: dict[str, Any] | None
    mesh_axis_names: tuple[str, ...] | None
    mesh_axis_shapes: tuple[int, ...] | None
    checkpoint_components: tuple[Any, ...]
    heartbeat_interval_s: float
    execution_progress_warning_s: float
    heartbeat_timeout_s: float
    max_rank_step_skew: int
    worker_env_mode: WorkerEnvMode | str
    tensor_backend: str
    transport_type: str
    transport_options: dict[str, Any] | None
    data_plane_ray_object_store_threshold_bytes: int


SPMD_DECLARATION_KEYS: frozenset[str] = frozenset(SPMDDeclarationKwargs.__annotations__)


@dataclass(frozen=True, slots=True)
class SPMDDeclaration:
    """Validated immutable SPMD declaration stored once on decorated SPMD classes."""

    resource_profile: ResourceProfile | None
    mesh: Any
    runtime_env: dict[str, Any] | None
    coordinator_runtime_env: dict[str, Any] | None
    worker_env_mode: WorkerEnvMode
    tensor_backend: str
    transport_type: str
    transport_options: dict[str, Any]
    data_plane_ray_object_store_threshold_bytes: int
    max_rank_step_skew: int
    checkpoint_components: tuple[Any, ...]
    heartbeat_interval_s: float
    execution_progress_warning_s: float
    heartbeat_timeout_s: float

    @classmethod
    def from_kwargs(cls, kwargs: Mapping[str, Any]) -> SPMDDeclaration:
        from fluxway.common.tensor.mesh import DeviceMesh

        unknown = set(kwargs) - SPMD_DECLARATION_KEYS
        if unknown:
            raise TypeError(
                f"Unexpected SPMD declaration option(s): {sorted(unknown)!r}."
            )
        resource_profile = kwargs.get("resource_profile")
        if resource_profile is not None and not isinstance(
            resource_profile, ResourceProfile
        ):
            raise TypeError("resource_profile must be a ResourceProfile")

        checkpoint_components = validate_checkpoint_components(
            kwargs.get("checkpoint_components", ())
        )
        worker_env_mode = coerce_worker_env_mode(
            kwargs.get("worker_env_mode", WorkerEnvMode.FLUXWAY_ONLY)
        )
        tensor_backend = TensorBackendRegistry.normalize_worker_backend_name(
            kwargs.get("tensor_backend", DEFAULT_TENSOR_BACKEND)
        )
        transport_type = normalize_transport_type(
            kwargs.get("transport_type", DEFAULT_TRANSPORT_TYPE)
        )
        transport_options = normalize_transport_options(kwargs.get("transport_options"))
        ray_threshold = validate_ray_object_store_threshold_bytes(
            kwargs.get(
                "data_plane_ray_object_store_threshold_bytes",
                DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
            )
        )
        mesh_axis_names = kwargs.get("mesh_axis_names")
        mesh_axis_shapes = kwargs.get("mesh_axis_shapes")
        if (mesh_axis_names is None) != (mesh_axis_shapes is None):
            raise ValueError(
                "mesh_axis_names and mesh_axis_shapes must be provided together."
            )
        mesh = (
            DeviceMesh(axis_names=mesh_axis_names, device_shape=mesh_axis_shapes)
            if mesh_axis_names is not None
            else None
        )
        return cls(
            resource_profile=resource_profile,
            mesh=mesh,
            runtime_env=kwargs.get("runtime_env"),
            coordinator_runtime_env=kwargs.get("coordinator_runtime_env"),
            worker_env_mode=worker_env_mode,
            tensor_backend=tensor_backend,
            transport_type=transport_type,
            transport_options=transport_options,
            data_plane_ray_object_store_threshold_bytes=ray_threshold,
            max_rank_step_skew=kwargs.get(
                "max_rank_step_skew", DEFAULT_MAX_RANK_STEP_SKEW
            ),
            checkpoint_components=checkpoint_components,
            heartbeat_interval_s=kwargs.get(
                "heartbeat_interval_s", DEFAULT_HEARTBEAT_INTERVAL_S
            ),
            execution_progress_warning_s=kwargs.get(
                "execution_progress_warning_s", DEFAULT_EXECUTION_PROGRESS_WARNING_S
            ),
            heartbeat_timeout_s=kwargs.get(
                "heartbeat_timeout_s", DEFAULT_HEARTBEAT_TIMEOUT_S
            ),
        )

    def to_spmd_config(self, *, operator_specs: dict[str, OperatorSpec]) -> SPMDConfig:
        return SPMDConfig(
            mesh=self.mesh,
            operator_specs=operator_specs,
            max_rank_step_skew=self.max_rank_step_skew,
            runtime_env=self.runtime_env,
            coordinator_runtime_env=self.coordinator_runtime_env,
            worker_env_mode=self.worker_env_mode,
            tensor_backend=self.tensor_backend,
            transport_type=self.transport_type,
            transport_options=dict(self.transport_options),
            data_plane_ray_object_store_threshold_bytes=self.data_plane_ray_object_store_threshold_bytes,
            checkpoint_components=self.checkpoint_components,
            heartbeat_interval_s=self.heartbeat_interval_s,
            execution_progress_warning_s=self.execution_progress_warning_s,
            heartbeat_timeout_s=self.heartbeat_timeout_s,
        )


class TensorProxy(FluxwayBaseSchema):
    """
    A lightweight proxy representing a tensor in the computational graph.

    It uses a globally unique identifier (int TUUID) to track dependencies and
    sharding specifications independently of the variable names used in
    operator functions.
    """

    logical_tensor_id: int
    name: str | None = None  # Original name for debugging
    shape: tuple[int, ...] | None = None
    dtype: str | None = None

    def __repr__(self):
        return (
            f"TensorProxy(logical_tensor_id={self.logical_tensor_id}, name={self.name})"
        )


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
        default=DEFAULT_MAX_RANK_STEP_SKEW,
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

    # Per-node Ray runtime_env for SPMDWorker actors.
    # Passed through to .options(runtime_env=...) when creating worker actors.
    # Example: {"env_vars": {"JAX_PLATFORMS": "gpu"}}
    runtime_env: dict[str, Any] | None = None

    # Dedicated Ray runtime_env for the SPMDCoordinator actor.
    # When None, SPMDCoordinator does NOT inherit worker ``runtime_env``
    # (preventing worker GPU env vars such as JAX_PLATFORMS=cuda from leaking
    # into the coordinator process) and leaves Ray's default actor environment
    # untouched so child GPU workers do not inherit poisoned CPU-only env vars
    # or masked CUDA_VISIBLE_DEVICES.
    coordinator_runtime_env: dict[str, Any] | None = None

    # Controls automatic rank/topology process environment variable injection
    # for SPMDWorker Ray actors (pre-spawn runtime_env + early setup_and_start).
    worker_env_mode: WorkerEnvMode = WorkerEnvMode.FLUXWAY_ONLY

    # Tensor backend initialized inside SPMDWorker actors (validated via TensorBackendRegistry).
    tensor_backend: str = DEFAULT_TENSOR_BACKEND

    # Transport backend for data plane RPC (e.g. "axon", "ray", "ray_rdt", "local")
    transport_type: str = DEFAULT_TRANSPORT_TYPE
    # Transport-specific options passed to DataPlaneRegistry.build_link_config (OCP)
    transport_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("worker_env_mode", mode="before")
    @classmethod
    def _validate_worker_env_mode(cls, value: Any) -> WorkerEnvMode:
        return coerce_worker_env_mode(value)

    @field_validator("tensor_backend", mode="before")
    @classmethod
    def _validate_tensor_backend(cls, value: Any) -> str:
        return TensorBackendRegistry.normalize_worker_backend_name(value)

    @field_validator("transport_type", mode="before")
    @classmethod
    def _validate_transport_type(cls, value: Any) -> str:
        return normalize_transport_type(value)

    @field_validator("transport_options", mode="before")
    @classmethod
    def _validate_transport_options(cls, value: Any) -> dict[str, Any]:
        return normalize_transport_options(value)

    @field_validator("checkpoint_components", mode="before")
    @classmethod
    def _validate_checkpoint_components(cls, value: Any) -> tuple[Any, ...]:
        return validate_checkpoint_components(value)

    data_plane_batch_max_frames: int = 8
    data_plane_batch_flush_us: int = 100
    data_plane_max_in_flight: int = 50
    data_plane_ray_object_store_threshold_bytes: int = Field(
        default=DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
        ge=0,
        strict=True,
        description=(
            "Minimum payload byte size for RayPlasmaDataPlane to spill arrays "
            "into the Ray Plasma Object Store. Set to 0 to disable this path."
        ),
    )

    heartbeat_interval_s: float = DEFAULT_HEARTBEAT_INTERVAL_S
    # Diagnostic only. A quiet progress interval must not affect liveness.
    execution_progress_warning_s: float = DEFAULT_EXECUTION_PROGRESS_WARNING_S
    heartbeat_timeout_s: float = DEFAULT_HEARTBEAT_TIMEOUT_S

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
# Graph GraphBuilder Types (Based on graph_example.py)
# =============================================================================


class GraphNode(FluxwayBaseSchema):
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

    Built using the GraphBuilder class for programmatic construction.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = ""
    nodes: dict[str, GraphNode] = Field(default_factory=dict)
    compiled_graph: CompiledGraph | None = Field(default=None, frozen=True)

    def require_compiled_graph(self) -> CompiledGraph:
        if self.compiled_graph is None:
            raise RuntimeError(
                "Graph has no compiled graph. Build it with fluxway.GraphBuilder before "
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
