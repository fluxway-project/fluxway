"""Operator runtime context, worker-process markers, and instance ownership."""

from __future__ import annotations

import asyncio
import contextvars
from concurrent.futures import Future
import inspect
import threading
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

from pydantic import ConfigDict

from fluxway.common.core.schema import FluxwayBaseSchema
from fluxway.resources import FrozenResourceVector, normalize_resource_vector


class OperatorInitializationError(TypeError):
    pass


class EagerOperatorObserver(Protocol):
    """Layer-0 observer hook invoked by direct eager @operator calls."""

    def track_op(self, op_name: str) -> AbstractContextManager[None]: ...


_ACTIVE_EAGER_OBSERVER: contextvars.ContextVar[EagerOperatorObserver | None] = (
    contextvars.ContextVar("fluxway_active_eager_observer", default=None)
)


def get_eager_operator_observer() -> EagerOperatorObserver | None:
    """Return the active Layer-0 eager operator observer, or None (~15 ns)."""
    return _ACTIVE_EAGER_OBSERVER.get()


def set_eager_operator_observer(
    observer: EagerOperatorObserver | None,
) -> contextvars.Token[EagerOperatorObserver | None]:
    return _ACTIVE_EAGER_OBSERVER.set(observer)


def reset_eager_operator_observer(
    token: contextvars.Token[EagerOperatorObserver | None],
) -> None:
    _ACTIVE_EAGER_OBSERVER.reset(token)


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


@dataclass(frozen=True, slots=True)
class _PendingWait:
    scoped_key: tuple[type | None, str]
    waiter: Future[None]


class _EagerState:
    """Reserve all resources atomically. Nested calls borrow same-task grants."""

    def __init__(self) -> None:
        self._owners: dict[tuple[type | None, str], object] = {}
        self._waiters: dict[tuple[type | None, str], set[Future[None]]] = {}
        self._guard = threading.Lock()
        self._thread = threading.local()
        self._next_thread_id = 0

    def _wait_key(
        self,
        candidates: tuple[tuple[type | None, str], ...],
        first_busy: tuple[type | None, str],
    ) -> tuple[type | None, str]:
        """Spread waiters across busy resources without changing grant order.

        Called under _guard only on contention. Knuth's Fibonacci multiplier
        maps consecutive thread numbers across the full 32-bit range.
        """
        if len(candidates) == 1:
            return first_busy
        seed = getattr(self._thread, "seed", None)
        if seed is None:
            seed = (self._next_thread_id * 0x9E3779B9) & 0xFFFFFFFF
            self._next_thread_id += 1
            self._thread.seed = seed
        start = (seed * len(candidates)) >> 32
        for index in range(start, len(candidates)):
            if candidates[index] in self._owners:
                return candidates[index]
        # Wrapping around always reaches the first busy key.
        return first_busy

    def _reserve(
        self,
        keys: tuple[str, ...],
        caller: object,
        *,
        owner: type | None = None,
    ) -> _PendingWait | tuple[tuple[type | None, str], ...]:
        if not keys:
            return ()
        scope, named, _ = keys[0].partition(":")
        instance_key = (owner, scope)
        scoped_keys = tuple((owner, key) for key in keys)
        with self._guard:
            # Eager calls can introduce previously unseen resources. Check the
            # instance grant and all conflicting grants in one critical section.
            if instance_key in self._owners:
                if self._owners[instance_key] is caller:
                    return ()
                conflicts = (instance_key,)
            elif named:
                conflicts = scoped_keys
            else:
                conflicts = tuple(
                    key
                    for key in self._owners
                    if key[0] is owner and key[1].partition(":")[0] == scope
                )
            for scoped_key in conflicts:
                current_owner = self._owners.get(scoped_key)
                if current_owner is None or current_owner is caller:
                    continue
                if caller in self._owners.values():
                    raise RuntimeError(
                        "Declare all contended nested resources on the outer operator."
                    )
                scoped_key = self._wait_key(conflicts, scoped_key)
                waiter: Future[None] = Future()
                self._waiters.setdefault(scoped_key, set()).add(waiter)
                return _PendingWait(scoped_key=scoped_key, waiter=waiter)
            acquired = tuple(k for k in scoped_keys if k not in self._owners)
            for scoped_key in acquired:
                self._owners[scoped_key] = caller
            return acquired

    def _discard_waiter(
        self, scoped_key: tuple[type | None, str], waiter: Future[None]
    ) -> None:
        with self._guard:
            waiters = self._waiters.get(scoped_key)
            if waiters is not None:
                waiters.discard(waiter)
                if not waiters:
                    del self._waiters[scoped_key]

    def _release(self, scoped_keys: tuple[tuple[type | None, str], ...]) -> None:
        with self._guard:
            ready: list[Future[None]] = []
            for scoped_key in scoped_keys:
                del self._owners[scoped_key]
                waiters = self._waiters.pop(scoped_key, None)
                if waiters:
                    ready.extend(waiters)
        # Run completion callbacks outside the reservation lock.
        for done in ready:
            if not done.done():
                done.set_result(None)

    @asynccontextmanager
    async def acquire_async(self, keys: tuple[str, ...], *, owner: type | None = None):
        caller = asyncio.current_task() or threading.current_thread()
        while True:
            reserved = self._reserve(keys, caller, owner=owner)
            if isinstance(reserved, _PendingWait):
                try:
                    await asyncio.wrap_future(reserved.waiter)
                finally:
                    self._discard_waiter(reserved.scoped_key, reserved.waiter)
                continue
            acquired = reserved
            break
        try:
            yield
        finally:
            if acquired:
                self._release(acquired)

    @contextmanager
    def acquire(self, keys: tuple[str, ...], *, owner: type | None = None):
        try:
            task = asyncio.current_task()
            on_loop = True
        except RuntimeError:
            task = None
            on_loop = False
        caller = task or threading.current_thread()
        while True:
            reserved = self._reserve(keys, caller, owner=owner)
            if isinstance(reserved, _PendingWait):
                if on_loop:
                    self._discard_waiter(reserved.scoped_key, reserved.waiter)
                    raise RuntimeError(
                        "Contended synchronous operator on an event loop. "
                        "Use await asyncio.to_thread(operator, ...) to wait safely."
                    )
                try:
                    reserved.waiter.result()
                finally:
                    self._discard_waiter(reserved.scoped_key, reserved.waiter)
                continue
            acquired = reserved
            break
        try:
            yield
        finally:
            if acquired:
                self._release(acquired)


class OperatorInstanceContainer:
    """Own one lazily-created instance for each operator owner class."""

    def __init__(self) -> None:
        self._instances: dict[type, Any] = {}
        self.eager_state = _EagerState()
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
_READER_CLASS_PROTOCOL_ATTR = "_fluxway_is_reader_class"
_CURRENT_FUNCTIONAL_GRAPH: contextvars.ContextVar[Any | None] = contextvars.ContextVar(
    "fluxway_current_functional_graph", default=None
)


def is_reader_class(cls: Any) -> bool:
    """Return True if *cls* is a Fluxway Reader class without importing fluxway.reader."""
    return isinstance(cls, type) and bool(
        getattr(cls, _READER_CLASS_PROTOCOL_ATTR, False)
    )


def get_current_functional_graph() -> Any | None:
    return _CURRENT_FUNCTIONAL_GRAPH.get()


def set_current_functional_graph(graph: Any) -> Any:
    return _CURRENT_FUNCTIONAL_GRAPH.set(graph)


def reset_current_functional_graph(token: Any) -> None:
    _CURRENT_FUNCTIONAL_GRAPH.reset(token)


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
