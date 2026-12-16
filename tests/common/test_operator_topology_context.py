import asyncio
from typing import Any, cast

import pytest

from fluxway.common.graph.context import (
    OperatorInstanceContainer,
    _STATIC_CONTEXT_ATTR_NAMES,
    get_current_context,
    operator_context,
)
from fluxway.common.graph.decorators import operator
from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.spmd_runtime.worker.operator_manager import OperatorManager
from fluxway.spmd_runtime.worker.worker import SPMDWorker
from fluxway.resources import ResourceProfile
from tests.compiled_graph_fixtures import single_spmd_config


class TopologyAwareOperator:
    seen_in_init = None
    rank: int
    world_size: int

    def __init__(self):
        type(self).seen_in_init = (
            self.rank,
            self.world_size,
            getattr(self, "local_rank", None),
            getattr(self, "local_world_size", None),
            getattr(self, "node_rank", None),
            getattr(self, "num_nodes", None),
        )

    @operator(name="inspect")
    def inspect(self):
        return (
            self.rank,
            self.world_size,
            getattr(self, "local_rank", None),
            getattr(self, "local_world_size", None),
            getattr(self, "node_rank", None),
            getattr(self, "num_nodes", None),
        )


class RayComponentLimitsAwareOperator:
    seen_in_init = None
    ray_component_limits: object

    def __init__(self):
        type(self).seen_in_init = self.ray_component_limits

    @operator(name="inspect_ray_component_limits")
    def inspect_ray_component_limits(self):
        return self.ray_component_limits


def _clear_operator_instance():
    TopologyAwareOperator.seen_in_init = None


def _topology_config():
    operator_spec = TopologyAwareOperator.inspect._fluxway_operator_spec.updated(
        owner=TopologyAwareOperator
    )
    return single_spmd_config(
        name="operator-topology-context",
        spmd_id="spmd-a",
        mesh=DeviceMesh(axis_names=("dp",), device_shape=(8,)),
        operators={"inspect": operator_spec},
    )


def test_operator_context_exposes_topology_fields():
    with operator_context(
        static_args={},
        rank=3,
        world_size=8,
        local_rank=1,
        local_world_size=4,
        node_rank=0,
        num_nodes=2,
    ):
        ctx = get_current_context()
        assert ctx.local_rank == 1
        assert ctx.local_world_size == 4
        assert ctx.node_rank == 0
        assert ctx.num_nodes == 2


def test_operator_context_exposes_ray_component_limits_in_eager_execution():
    ray_component_limits = ResourceProfile(
        base={"CPU": 1}, ray_component_limits={"CPU": "0.5"}
    ).ray_component_limits

    with operator_context(
        static_args={},
        rank=0,
        world_size=1,
        ray_component_limits=ray_component_limits,
    ):
        assert get_current_context().ray_component_limits is ray_component_limits


def test_preinstantiate_operator_exposes_compiled_ray_component_limits():
    RayComponentLimitsAwareOperator.seen_in_init = None
    operator_spec = RayComponentLimitsAwareOperator.inspect_ray_component_limits._fluxway_operator_spec.updated(
        owner=RayComponentLimitsAwareOperator
    )
    profile = ResourceProfile(
        base={"CPU": 1}, ray_component_limits={"CPU": "0.5", "memory": 1024}
    )
    config = single_spmd_config(
        name="ray-component-limits-context",
        spmd_id="metrics",
        mesh=DeviceMesh(axis_names=("dp",), device_shape=(1,)),
        operators={"inspect_ray_component_limits": operator_spec},
        resource_profile=profile,
    )
    cls = getattr(SPMDWorker, "__ray_metadata__", None)
    worker_cls = cls.modified_class if cls else SPMDWorker

    container = OperatorInstanceContainer()
    worker_cls._pre_instantiate_operators(
        config, 0, static_args={}, instance_container=container
    )

    assert RayComponentLimitsAwareOperator.seen_in_init is profile.ray_component_limits


def test_operator_wrapper_sets_topology_fields_on_instance():
    _clear_operator_instance()

    with operator_context(
        static_args={},
        rank=3,
        world_size=8,
        local_rank=1,
        local_world_size=4,
        node_rank=0,
        num_nodes=2,
    ):
        result = TopologyAwareOperator.inspect()

    assert result == (3, 8, 1, 4, 0, 2)


def test_preinstantiate_operator_sets_topology_fields_in_init():
    _clear_operator_instance()
    config = _topology_config()
    container = OperatorInstanceContainer()

    cls = getattr(SPMDWorker, "__ray_metadata__", None)
    worker_cls = cls.modified_class if cls else SPMDWorker
    worker_cls._pre_instantiate_operators(  # type: ignore
        config,
        3,
        static_args={},
        instance_container=container,
        local_rank=1,
        local_world_size=4,
        node_rank=0,
        num_nodes=2,
    )

    instance = container.require(TopologyAwareOperator)

    assert TopologyAwareOperator.seen_in_init == (3, 8, 1, 4, 0, 2)

    # Static attrs are plain instance attributes: they retain creation-time values
    # regardless of the active context, because rank/world_size/local_rank etc.
    # are fixed for the entire lifetime of a worker actor.
    assert instance.rank == 3
    assert instance.world_size == 8
    assert instance.local_rank == 1
    assert instance.local_world_size == 4
    assert instance.node_rank == 0
    assert instance.num_nodes == 2

    # Inside a different context: static attrs still return creation-time values;
    # only `ctx` (carrying per-step state) changes.
    with operator_context(
        static_args={},
        rank=99,
        world_size=1,
        local_rank=0,
        local_world_size=1,
        node_rank=0,
        num_nodes=1,
    ):
        assert instance.rank == 3  # plain attr, ignores context
        assert instance.local_rank == 1  # plain attr, ignores context


def test_operator_manager_execute_preserves_topology_fields():
    _clear_operator_instance()
    config = _topology_config()
    manager = OperatorManager(
        config,
        rank=3,
        spmd_id="spmd-a",
        static_args={},
        instance_container=OperatorInstanceContainer(),
        local_rank=1,
        local_world_size=4,
        node_rank=0,
        num_nodes=2,
    )

    result = manager.execute("inspect", step=0)

    assert result == (3, 8, 1, 4, 0, 2)


def test_operator_wrapper_resolves_local_classes():
    """
    Test that the _OperatorWrapper descriptor correctly resolves the owner class
    even if the class is defined inside a local scope (e.g. factory function),
    where importlib string-based reflection would normally fail.
    """

    def make_local_spmd():
        class LocalTopologyAwareOperator:
            @operator(name="inspect_local")
            def inspect_local(self):
                return getattr(self, "rank", -1)

        return LocalTopologyAwareOperator

    LocalClass = make_local_spmd()

    with operator_context(
        static_args={},
        rank=5,
        world_size=8,
    ):
        # Trigger __get__(None, LocalClass) on the descriptor so bind() resolves
        # LocalClass and injects context properties without importlib reflection.
        result = LocalClass.inspect_local()

    assert result == 5


def test_operator_wrapper_surfaces_descriptor_conflict_as_error():
    class ConflictingDescriptorOperator:
        @property
        def rank(self) -> int:
            return 999

        @operator(name="conflicting_op")
        def conflicting_op(self):
            return self.rank

    with pytest.raises(AttributeError):
        with operator_context(
            static_args={},
            rank=3,
            world_size=4,
        ):
            ConflictingDescriptorOperator.conflicting_op()


def test_operator_wrapper_supports_slotted_owner():
    seen = {}

    class SlottedOperator:
        __slots__ = tuple(_STATIC_CONTEXT_ATTR_NAMES) + ("extra",)

        def __init__(self):
            seen["rank"] = cast(Any, self).rank
            seen["world_size"] = cast(Any, self).world_size

        @operator(name="slotted_op")
        def slotted_op(self):
            return cast(Any, self).rank

    with operator_context(
        static_args={},
        rank=7,
        world_size=8,
    ):
        result = SlottedOperator.slotted_op()

    assert result == 7
    assert seen == {"rank": 7, "world_size": 8}


@pytest.mark.asyncio
async def test_eager_state_conflicts_across_threads_and_cancelled_waiters():
    from fluxway.common.graph.policy import AsyncPolicy, StatePolicy

    entered = asyncio.Event()
    finish = asyncio.Event()

    class Model:
        @operator(
            async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("model", "cache"))
        )
        async def update(self):
            assert await self.read() == "read"
            assert self.export() == "exported"
            entered.set()
            await finish.wait()

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("cache")))
        async def read(self):
            return "read"

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("model")))
        def export(self):
            return "exported"

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("queue")))
        async def prefetch(self):
            return "ready"

    async with asyncio.timeout(3):
        with operator_context(static_args={}, rank=0, world_size=1):
            owner = asyncio.create_task(Model.update())
            await entered.wait()
            try:
                blocked = asyncio.create_task(Model.read())
                waiting = asyncio.create_task(Model.read())
                await asyncio.sleep(0)
                assert not blocked.done() and not waiting.done()
                blocked.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await blocked
                assert await Model.prefetch() == "ready"
                with pytest.raises(RuntimeError, match="to_thread"):
                    Model.export()
                export = asyncio.create_task(asyncio.to_thread(Model.export))
                with operator_context(static_args={}, rank=0, world_size=1):
                    assert await Model.read() == "read"
                assert not waiting.done()
            finally:
                finish.set()
                await owner
            assert await waiting == "read"
            assert await export == "exported"


def test_eager_threads_spread_waits_across_busy_resources():
    from concurrent.futures import ThreadPoolExecutor
    import threading

    from fluxway.common.graph.context import _PendingWait

    state = OperatorInstanceContainer().eager_state
    keys = ("Model:a", "Model:b", "Model:c", "Model:d")
    ready = threading.Barrier(8, timeout=5)

    def reserve():
        ready.wait()
        caller = threading.current_thread()
        named = state._reserve(keys, caller)
        default = state._reserve(("Model",), caller)
        assert isinstance(named, _PendingWait) and isinstance(default, _PendingWait)
        assert named.scoped_key == default.scoped_key
        return named, default

    with state.acquire(keys), ThreadPoolExecutor(max_workers=8) as pool:
        pending = [pool.submit(reserve) for _ in range(8)]
        waits = [wait for job in pending for wait in job.result()]
        assert {wait.scoped_key[1] for wait in waits} == set(keys)
        assert all(not wait.waiter.done() for wait in waits)
    assert all(wait.waiter.done() for wait in waits)


@pytest.mark.asyncio
@pytest.mark.parametrize("default_first", [True, False])
async def test_eager_instance_lock_conflicts_with_named_locks_in_both_orders(
    default_first,
):
    from fluxway.common.graph.policy import AsyncPolicy, StatePolicy

    entered = asyncio.Event()
    finish = asyncio.Event()

    class Model:
        @operator
        async def checkpoint(self):
            assert self.export() == "model"
            entered.set()
            await finish.wait()
            return "checkpoint"

        @operator(
            async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("model", "cache"))
        )
        async def update(self):
            entered.set()
            await finish.wait()
            return "update"

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("model")))
        def export(self):
            return "model"

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("queue")))
        def fetch(self):
            return "queue"

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.thread_safe()))
        def stats(self):
            return "stats"

    async with asyncio.timeout(3):
        with operator_context(static_args={}, rank=0, world_size=1):
            first, second = Model.checkpoint, Model.update
            if not default_first:
                first, second = second, first
            holder = asyncio.create_task(first())
            await entered.wait()
            waiter = asyncio.create_task(second())
            try:
                await asyncio.sleep(0)
                assert not waiter.done()
                assert Model.stats() == "stats"
                if default_first:
                    with pytest.raises(RuntimeError, match="to_thread"):
                        Model.fetch()
                else:
                    assert Model.fetch() == "queue"
            finally:
                finish.set()
            assert set(await asyncio.gather(holder, waiter)) == {"checkpoint", "update"}


@pytest.mark.asyncio
async def test_eager_state_nested_contention_partial_borrow_and_distinct_class_scopes():
    from fluxway.common.graph.policy import AsyncPolicy, StatePolicy

    init_calls = 0
    entered = asyncio.Event()
    release = asyncio.Event()

    class Model:
        def __init__(self):
            nonlocal init_calls
            init_calls += 1

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("a")))
        async def outer_partial(self):
            return await self.inner_ab()

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("a")))
        async def upgrade(self):
            return self.all_resources()

        @operator
        def all_resources(self):
            return "all"

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("a", "b")))
        async def inner_ab(self):
            return "ab"

        @operator(async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("b")))
        async def hold_b(self):
            entered.set()
            await release.wait()
            return "b"

    async with asyncio.timeout(3):
        with operator_context(static_args={}, rank=0, world_size=1):
            assert await Model.outer_partial() == "ab"
            assert await Model.upgrade() == "all"
            assert init_calls == 1

            holder = asyncio.create_task(Model.hold_b())
            await entered.wait()
            try:
                with pytest.raises(
                    RuntimeError, match="Declare all contended nested resources"
                ):
                    await Model.outer_partial()
                with pytest.raises(
                    RuntimeError, match="Declare all contended nested resources"
                ):
                    await Model.upgrade()
            finally:
                release.set()
                await holder

    # Two distinct local classes with identical __qualname__ must not collide in _EagerState.
    def make_cls(named: bool):
        policy = (
            AsyncPolicy.sync(state=StatePolicy.exclusive("r"))
            if named
            else AsyncPolicy.sync()
        )

        class SameName:
            @operator(async_policy=policy)
            def run(self):
                return named

        return SameName

    cls_default = make_cls(False)
    cls_named = make_cls(True)
    with operator_context(static_args={}, rank=0, world_size=1):
        assert cls_default.run() is False
        assert cls_named.run() is True
