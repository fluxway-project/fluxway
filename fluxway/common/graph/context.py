"""Operator runtime context, worker-process markers, and instance ownership."""

from __future__ import annotations

import contextvars
import inspect
import threading
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from pydantic import ConfigDict

from fluxway.common.core.schema import FluxwayBaseSchema
from fluxway.resources import FrozenResourceVector, normalize_resource_vector


class OperatorInitializationError(TypeError):
    pass


def operator_initialization_arguments(
    owner: type,
    static_args: Mapping[str, Any],
) -> dict[str, Any]:
    initializer = inspect.getattr_static(owner, "__init__")
    try:
        signature = inspect.signature(initializer)
    except (TypeError, ValueError) as error:
        raise OperatorInitializationError(
            f"cannot inspect initializer for {owner.__module__}.{owner.__qualname__}"
        ) from error
    parameters = signature.parameters
    if any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    ):
        return dict(static_args)
    accepted = set(parameters) - {"self", "cls"}
    return {name: value for name, value in static_args.items() if name in accepted}


class OperatorInstanceContainer:
    """Own one lazily-created instance for each operator owner class."""

    def __init__(self) -> None:
        self._instances: dict[type, Any] = {}
        self._lock = threading.Lock()

    def get(self, owner_cls: type) -> Any | None:
        if not isinstance(owner_cls, type):
            raise TypeError("operator owner must be a class")
        with self._lock:
            return self._instances.get(owner_cls)

    def require(self, owner_cls: type) -> Any:
        instance = self.get(owner_cls)
        if instance is None:
            raise RuntimeError(
                f"operator owner {owner_cls.__module__}.{owner_cls.__qualname__} "
                "has not been instantiated"
            )
        return instance

    def get_or_create(self, owner_cls: type, factory: Callable[[], Any]) -> Any:
        if not isinstance(owner_cls, type):
            raise TypeError("operator owner must be a class")
        if not callable(factory):
            raise TypeError("operator instance factory must be callable")
        with self._lock:
            instance = self._instances.get(owner_cls)
            if instance is None:
                instance = factory()
                self._instances[owner_cls] = instance
            return instance


@dataclass
class _OperatorContextState:
    static_args: dict[str, Any] = field(default_factory=dict)
    spmd_id: str | None = None
    operator_name: str | None = None
    rank: int = 0
    world_size: int = 1
    ctx: Any = None
    control_plane: Any = None
    local_rank: int | None = None
    local_world_size: int | None = None
    node_rank: int = 0
    num_nodes: int = 1
    rank0_address: str | None = None
    ray_component_limits: Mapping[str, Decimal] = field(
        default_factory=lambda: FrozenResourceVector({})
    )
    instance_container: OperatorInstanceContainer = field(
        default_factory=OperatorInstanceContainer
    )
    lane_runner: Any = None


_DEFAULT_CONTEXT_STATE = _OperatorContextState()

_operator_context_var: contextvars.ContextVar[_OperatorContextState] = (
    contextvars.ContextVar("operator_context", default=_DEFAULT_CONTEXT_STATE)
)


@contextmanager
def operator_context(
    static_args: dict[str, Any],
    rank: int,
    world_size: int,
    spmd_id: str | None = None,
    operator_name: str | None = None,
    operator_ctx: Any | None = None,
    control_plane: Any | None = None,
    local_rank: int | None = None,
    local_world_size: int | None = None,
    node_rank: int = 0,
    num_nodes: int = 1,
    rank0_address: str | None = None,
    ray_component_limits: Mapping[str, Decimal] | None = None,
    instance_container: OperatorInstanceContainer | None = None,
    lane_runner: Any = None,
):
    """Context manager to inject operator runtime context into current coroutine/thread.

    Uses contextvars.ContextVar so each asyncio Task and each to_thread worker
    gets an isolated snapshot — no cross-coroutine state pollution.
    """
    normalized_ray_component_limits = (
        FrozenResourceVector({})
        if ray_component_limits is None
        else ray_component_limits
        if isinstance(ray_component_limits, FrozenResourceVector)
        else FrozenResourceVector(normalize_resource_vector(ray_component_limits))
    )
    state = _OperatorContextState(
        static_args=static_args,
        spmd_id=spmd_id,
        operator_name=operator_name,
        rank=rank,
        world_size=world_size,
        ctx=operator_ctx,
        control_plane=control_plane,
        local_rank=local_rank,
        local_world_size=local_world_size,
        node_rank=node_rank,
        num_nodes=num_nodes,
        rank0_address=rank0_address,
        ray_component_limits=normalized_ray_component_limits,
        instance_container=(
            OperatorInstanceContainer()
            if instance_container is None
            else instance_container
        ),
        lane_runner=lane_runner,
    )
    token = _operator_context_var.set(state)
    try:
        yield state
    finally:
        _operator_context_var.reset(token)


def get_current_context() -> _OperatorContextState:
    """Return the operator context state for the current coroutine/thread."""
    return _operator_context_var.get()


_STATIC_CONTEXT_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "rank",
        "world_size",
        "local_rank",
        "local_world_size",
        "node_rank",
        "num_nodes",
        "static_args",
        "rank0_address",
        "ray_component_limits",
    }
)
_DYNAMIC_CONTEXT_ATTR_NAMES: frozenset[str] = frozenset({"ctx"})
_WORKER_PROCESS_PROTOCOL_ATTR = "__fluxway_process_affine__"


def requires_worker_process(cls: type) -> type:
    """Run a stateful operator class inside its owning SPMD worker process.

    Use this for operators that initialize process-local systems such as
    ``jax.distributed.initialize``. The marker declares that construction
    depends on worker-process topology being available before execution starts.
    """
    setattr(cls, _WORKER_PROCESS_PROTOCOL_ATTR, True)
    return cls


def _is_worker_process_required(cls: type) -> bool:
    return bool(getattr(cls, _WORKER_PROCESS_PROTOCOL_ATTR, False))


def _source_mentions_jax_distributed_initialize(cls: type) -> bool:
    try:
        source = inspect.getsource(cls)
    except (OSError, TypeError):
        source = ""
    if "jax.distributed.initialize" in source:
        return True
    for value in cls.__dict__.values():
        fn = value
        if isinstance(value, (staticmethod, classmethod)):
            fn = value.__func__
        code = getattr(fn, "__code__", None)
        if code is None:
            continue
        names = set(code.co_names)
        if {"jax", "distributed", "initialize"}.issubset(names):
            return True
    return False


def _validate_worker_process_marker(cls: type) -> None:
    if _is_worker_process_required(cls):
        return
    if not _source_mentions_jax_distributed_initialize(cls):
        return
    raise RuntimeError(
        "Fluxway Worker Process Error: "
        f"{cls.__module__}.{cls.__qualname__} calls jax.distributed.initialize "
        "but is not marked with @fluxway.requires_worker_process.\n"
        "Fix: add @fluxway.requires_worker_process above the class definition. "
        "This declares that operator construction depends on worker-process "
        "topology initialization."
    )


def _inject_context_properties(cls: type) -> None:
    """Inject ContextVar-backed property only for per-invocation dynamic attributes.

    Static attributes (rank, world_size, local_rank, …) are fixed for the
    lifetime of a worker actor and are stored as plain instance attributes in
    ``_get_or_create_instance``.  Only ``ctx`` (which carries per-step state
    like ``step``) varies between concurrent coroutine invocations and
    therefore needs a ContextVar property for isolation.
    """
    sentinel = f"_fluxway_ctx_props_{cls.__qualname__}"
    if getattr(cls, sentinel, False):
        return
    for attr in _DYNAMIC_CONTEXT_ATTR_NAMES:
        prop = property(lambda self, a=attr: getattr(get_current_context(), a))
        setattr(cls, attr, prop)
    setattr(cls, sentinel, True)


class OperatorContext(FluxwayBaseSchema):
    """Context provided to an operator during execution."""

    model_config = ConfigDict(frozen=True)

    physical_rank: int
    physical_world_size: int
    logical_rank: int
    logical_world_size: int
    step: int
    global_source_offset: int | None = None
    is_interleaved: bool = False
    source_work_items: Any | None = None

    async def run_in_lane(
        self,
        fn: Callable[..., Any],
        *args: Any,
        lane: str = "default",
        **kwargs: Any,
    ) -> Any:
        """Execute a blocking or CPU-bound callable in a worker-managed thread lane."""
        state = get_current_context()
        if state.lane_runner is None:
            raise RuntimeError(
                f"Cannot run in lane {lane!r}: no active lane runner configured "
                "in current operator context."
            )
        return await state.lane_runner(fn, *args, lane=lane, **kwargs)
