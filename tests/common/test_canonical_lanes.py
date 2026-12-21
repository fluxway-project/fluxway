from __future__ import annotations

import pytest

import warnings

import fluxway as fw
from fluxway.common.graph.canonical_lanes import (
    CANONICAL_LANE_COMPUTE,
    CANONICAL_LANE_IO,
    compute_lane_priority,
    compute_operator_static_priority,
    infer_canonical_lane,
    is_coroutine_operator,
    is_io_operator,
    resolve_operator_execution_trait,
)
from fluxway.common.graph.diagnostics import (
    CrossLaneExclusiveLockWarning,
    PhaseGraphHOLBlockingWarning,
)
from fluxway.common.graph.decorators import get_spmd_config, operator, spmd
from fluxway.common.graph.policy import AsyncPolicy, SchedulePolicy, StatePolicy
from fluxway.common.graph.spec import OperatorExecutionTrait, OperatorSpec
from fluxway.reader.base_reader import BaseReader


@spmd(
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(1,),
)
class DummyReader(BaseReader):
    @operator("read", output_sharding={"data": {"type": "static", "axis": []}})
    def read(self) -> dict[str, list[int]]:
        return {"data": [1, 2, 3]}


@spmd(
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(1,),
)
class AsyncDummyReader(BaseReader):
    @operator("read", output_sharding={"data": {"type": "static", "axis": []}})
    async def read(self) -> dict[str, list[int]]:
        return {"data": [1, 2, 3]}


@spmd(
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(1,),
)
class DummyTrainer:
    @operator("train", input_sharding={"data": {"type": "static", "axis": []}})
    def train(self, data: list[int]) -> int:
        return len(data)

    @operator("async_fetch")
    async def async_fetch(self) -> str:
        return "async_data"

    @operator(
        "custom_op",
        async_policy=AsyncPolicy.pipelined(
            depth=2,
            schedule=SchedulePolicy.fifo(
                lane="custom_lane", lane_order=("custom_lane",)
            ),
        ),
    )
    def custom_op(self) -> str:
        return "custom"


def test_operator_classification():
    read_spec = OperatorSpec(name="read", method_name="read", owner=DummyReader)
    assert is_io_operator(read_spec)
    assert not is_coroutine_operator(read_spec)
    assert infer_canonical_lane(read_spec) == CANONICAL_LANE_IO
    assert (
        resolve_operator_execution_trait(read_spec)
        == OperatorExecutionTrait.SYNC_COMPUTE
    )
    assert not read_spec.is_coroutine_function

    async_read_spec = OperatorSpec(
        name="read", method_name="read", owner=AsyncDummyReader
    )
    assert is_io_operator(async_read_spec)
    assert is_coroutine_operator(async_read_spec)
    assert infer_canonical_lane(async_read_spec) is None
    assert (
        resolve_operator_execution_trait(async_read_spec)
        == OperatorExecutionTrait.ASYNC_COROUTINE
    )
    assert async_read_spec.is_coroutine_function

    source_spec = OperatorSpec(name="src", is_source=True)
    assert is_io_operator(source_spec)
    assert not is_coroutine_operator(source_spec)
    assert infer_canonical_lane(source_spec) == CANONICAL_LANE_IO
    assert (
        resolve_operator_execution_trait(source_spec)
        == OperatorExecutionTrait.SYNC_COMPUTE
    )

    train_spec = OperatorSpec(name="train", method_name="train", owner=DummyTrainer)
    assert not is_io_operator(train_spec)
    assert not is_coroutine_operator(train_spec)
    assert infer_canonical_lane(train_spec) == CANONICAL_LANE_COMPUTE
    assert (
        resolve_operator_execution_trait(train_spec)
        == OperatorExecutionTrait.SYNC_COMPUTE
    )

    async_spec = OperatorSpec(
        name="async_fetch",
        method_name="async_fetch",
        owner=DummyTrainer,
        execution_trait=OperatorExecutionTrait.ASYNC_COROUTINE,
    )
    assert not is_io_operator(async_spec)
    assert is_coroutine_operator(async_spec)
    assert infer_canonical_lane(async_spec) is None
    assert (
        resolve_operator_execution_trait(async_spec)
        == OperatorExecutionTrait.ASYNC_COROUTINE
    )

    explicit_spec = OperatorSpec(
        name="custom",
        method_name="custom",
        execution_trait=OperatorExecutionTrait.SYNC_COMPUTE,
    )
    assert (
        resolve_operator_execution_trait(explicit_spec)
        == OperatorExecutionTrait.SYNC_COMPUTE
    )
    assert not explicit_spec.is_coroutine_function


def test_builder_canonical_lane_integration():
    builder = fw.GraphBuilder()
    builder.add_node("reader", DummyReader)
    builder.add_node("trainer", DummyTrainer)
    builder.add_func_edge(
        "reader",
        "read",
        "trainer",
        "train",
        tensor_map={"data": "data"},
    )
    builder.add_func_edge(
        "trainer",
        "train",
        "trainer",
        "async_fetch",
        local_only=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph = builder.build("canonical_graph")

    # Separate SPMDs (reader on 'io', trainer on 'compute') must not trigger
    # cross-lane exclusive lock diagnostics.
    assert graph.require_compiled_graph().diagnostics == ()
    assert not [
        w
        for w in caught
        if issubclass(
            w.category,
            (CrossLaneExclusiveLockWarning, PhaseGraphHOLBlockingWarning),
        )
    ]

    reader_specs = graph.nodes["reader"].spmd_config.operator_specs
    trainer_specs = graph.nodes["trainer"].spmd_config.operator_specs

    # Reader op gets inferred 'io' lane and collaborative priority
    assert reader_specs["read"].async_policy.schedule.lane == "io"
    assert reader_specs["read"].async_policy.schedule.lane_ordering == ("compute", "io")

    # Trainer sync op gets inferred 'compute' lane and collaborative priority
    assert trainer_specs["train"].async_policy.schedule.lane == "compute"
    assert trainer_specs["train"].async_policy.schedule.lane_ordering == (
        "compute",
        "io",
    )

    # Async coroutine op keeps lane None
    assert trainer_specs["async_fetch"].async_policy.schedule.lane is None
    assert trainer_specs["async_fetch"].async_policy.schedule.lane_ordering == ()

    # Explicit user configuration is strictly preserved
    assert trainer_specs["custom_op"].async_policy.schedule.lane == "custom_lane"
    assert trainer_specs["custom_op"].async_policy.schedule.lane_ordering == (
        "custom_lane",
    )

    # Verify execution traits are populated
    assert reader_specs["read"].execution_trait == OperatorExecutionTrait.SYNC_COMPUTE
    assert reader_specs["read"].is_source is True
    assert not reader_specs["read"].is_coroutine_function

    assert trainer_specs["train"].execution_trait == OperatorExecutionTrait.SYNC_COMPUTE
    assert not trainer_specs["train"].is_source
    assert not trainer_specs["train"].is_coroutine_function

    assert (
        trainer_specs["async_fetch"].execution_trait
        == OperatorExecutionTrait.ASYNC_COROUTINE
    )
    assert not trainer_specs["async_fetch"].is_source
    assert trainer_specs["async_fetch"].is_coroutine_function


def test_builder_async_reader_integration():
    builder = fw.GraphBuilder()
    builder.add_node("async_reader", AsyncDummyReader)
    builder.add_node("trainer", DummyTrainer)
    builder.add_func_edge(
        "async_reader",
        "read",
        "trainer",
        "train",
        tensor_map={"data": "data"},
    )
    graph = builder.build("async_canonical_graph")

    async_reader_specs = graph.nodes["async_reader"].spmd_config.operator_specs
    assert async_reader_specs["read"].async_policy.schedule.lane is None
    assert async_reader_specs["read"].async_policy.schedule.lane_ordering == ()
    assert (
        async_reader_specs["read"].execution_trait
        == OperatorExecutionTrait.ASYNC_COROUTINE
    )
    assert async_reader_specs["read"].is_source is True
    assert async_reader_specs["read"].is_coroutine_function


def test_canonical_lane_single_lane_no_ordering():
    builder = fw.GraphBuilder()
    builder.add_node("trainer", DummyTrainer)
    builder.add_func_edge(
        "trainer",
        "train",
        "trainer",
        "custom_op",
        local_only=True,
    )
    graph = builder.build("single_node_graph")

    train_op = graph.nodes["trainer"].spmd_config.operator_specs["train"]
    assert train_op.async_policy.schedule.lane == CANONICAL_LANE_COMPUTE
    # When io is absent, ordering is not injected
    assert train_op.async_policy.schedule.lane_ordering == ()


def test_worker_priority_cooperation():
    schedule_compute = SchedulePolicy.fifo(lane="compute", lane_order=("compute", "io"))
    schedule_io = SchedulePolicy.fifo(lane="io", lane_order=("compute", "io"))

    assert compute_lane_priority(schedule_compute, "compute") == 1
    assert compute_lane_priority(schedule_io, "io") == 0


def test_subclass_override_updates_execution_trait():
    @spmd()
    class BaseWorker:
        @operator()
        async def work(self):
            pass

    @spmd()
    class SyncOverride(BaseWorker):
        def work(self):
            pass

    config = get_spmd_config(SyncOverride)
    work_spec = config.operator_specs["work"]
    assert work_spec.execution_trait == OperatorExecutionTrait.SYNC_COMPUTE
    assert not work_spec.is_coroutine_function
    assert not is_coroutine_operator(work_spec)
    assert infer_canonical_lane(work_spec) == CANONICAL_LANE_COMPUTE


def test_compile_warns_on_same_spmd_cross_lane_shared_exclusive_lock():
    @spmd(
        resource_profile=fw.ResourceProfile(base={"CPU": 2}),
        mesh_axis_names=("data",),
        mesh_axis_shapes=(1,),
    )
    class SharedLockSPMD:
        @operator(
            "read",
            is_source=True,
            output_sharding={"x": {"type": "static", "axis": []}},
        )
        def read(self) -> list[int]:
            return [1, 2, 3]

        @operator("compute", input_sharding={"x": {"type": "static", "axis": []}})
        def compute(self, x: list[int]) -> int:
            return len(x)

    builder = fw.GraphBuilder()
    builder.add_node("worker", SharedLockSPMD)
    builder.add_func_edge("worker", "read", "worker", "compute", local_only=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph = builder.build("shared_lock_graph")

    diagnostics = graph.require_compiled_graph().diagnostics
    assert len(diagnostics) == 1
    assert diagnostics[0].code == "cross_lane_exclusive_lock"
    assert diagnostics[0].spmd_id == "worker"
    assert set(diagnostics[0].operators) == {"read", "compute"}
    assert diagnostics[0].warning_cls is CrossLaneExclusiveLockWarning
    assert any(w.category is CrossLaneExclusiveLockWarning for w in caught)

    # Splitting exclusive resources or using thread_safe() eliminates the warning.
    @spmd(
        resource_profile=fw.ResourceProfile(base={"CPU": 2}),
        mesh_axis_names=("data",),
        mesh_axis_shapes=(1,),
    )
    class SplitLockSPMD:
        @operator(
            "read",
            is_source=True,
            async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("reader")),
            output_sharding={"x": {"type": "static", "axis": []}},
        )
        def read(self) -> list[int]:
            return [1, 2, 3]

        @operator(
            "compute",
            async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive("model")),
            input_sharding={"x": {"type": "static", "axis": []}},
        )
        def compute(self, x: list[int]) -> int:
            return len(x)

    builder_split = fw.GraphBuilder()
    builder_split.add_node("worker", SplitLockSPMD)
    builder_split.add_func_edge("worker", "read", "worker", "compute", local_only=True)
    with warnings.catch_warnings(record=True) as caught_split:
        warnings.simplefilter("always")
        graph_split = builder_split.build("split_lock_graph")
    assert graph_split.require_compiled_graph().diagnostics == ()
    assert not [
        w for w in caught_split if issubclass(w.category, CrossLaneExclusiveLockWarning)
    ]

    read_spec = graph_split.nodes["worker"].spmd_config.operator_specs["read"]
    compute_spec = graph_split.nodes["worker"].spmd_config.operator_specs["compute"]
    assert read_spec.shard_lock_order != compute_spec.shard_lock_order


@pytest.mark.parametrize(
    "state", [StatePolicy.exclusive(), StatePolicy.exclusive("model")]
)
def test_compile_warns_on_phase_graph_hol_blocking_shared_lock(state):
    phases = ("compute", "prefetch")
    deps = (("compute", "prefetch", 2), ("prefetch", "compute", 0))
    phase_prios = {"compute": 100, "prefetch": 10}

    @spmd(
        resource_profile=fw.ResourceProfile(base={"CPU": 2}),
        mesh_axis_names=("data",),
        mesh_axis_shapes=(1,),
    )
    class HOLSPMD:
        @operator(
            "prefetch",
            is_source=True,
            async_policy=AsyncPolicy.pipelined(
                depth=3,
                state=state,
                schedule=SchedulePolicy.phase_graph(
                    phase="prefetch",
                    phase_order=phases,
                    dependencies=deps,
                    lane="compute",
                    lane_order=("compute",),
                    phase_priorities=phase_prios,
                ),
            ),
            output_sharding={"x": {"type": "static", "axis": []}},
        )
        def prefetch(self) -> list[int]:
            return [1]

        @operator(
            "compute",
            async_policy=AsyncPolicy.pipelined(
                depth=2,
                schedule=SchedulePolicy.phase_graph(
                    phase="compute",
                    phase_order=phases,
                    dependencies=deps,
                    lane="compute",
                    lane_order=("compute",),
                    phase_priorities=phase_prios,
                ),
            ),
            input_sharding={"x": {"type": "static", "axis": []}},
        )
        def compute(self, x: list[int]) -> int:
            return len(x)

    builder = fw.GraphBuilder()
    builder.add_node("worker", HOLSPMD)
    builder.add_func_edge("worker", "prefetch", "worker", "compute", local_only=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph = builder.build("hol_graph")

    hol_diags = [
        d
        for d in graph.require_compiled_graph().diagnostics
        if d.code == "phase_graph_hol_blocking"
    ]
    assert len(hol_diags) == 1
    assert hol_diags[0].operators == ("compute", "prefetch")
    assert hol_diags[0].warning_cls is PhaseGraphHOLBlockingWarning
    assert any(w.category is PhaseGraphHOLBlockingWarning for w in caught)
    assert compute_operator_static_priority(
        graph.nodes["worker"].spmd_config.operator_specs["compute"]
    ) > compute_operator_static_priority(
        graph.nodes["worker"].spmd_config.operator_specs["prefetch"]
    )


def test_hol_diagnostics_scope_phase_names_to_schedule_group():
    from fluxway.common.graph import compile_graph
    from fluxway.common.tensor.mesh import DeviceMesh
    from tests.compiled_graph_fixtures import compiled_spmd_spec

    operators = {}
    for high in ("train", "reduce"):
        for phase in (high, "prefetch"):
            name = f"{high}_{phase}"
            schedule = SchedulePolicy.phase_graph(
                phase=phase,
                phase_order=(high, "prefetch"),
                dependencies=((high, "prefetch", 2),),
            )
            operators[name] = OperatorSpec(
                name=name,
                owner=DummyTrainer,
                method_name=name,
                async_policy=AsyncPolicy.pipelined(depth=3, schedule=schedule),
            )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PhaseGraphHOLBlockingWarning)
        graph = compile_graph(
            name="groups",
            spmds=(
                compiled_spmd_spec(
                    spmd_id="node",
                    mesh=DeviceMesh(("data",), (1,)),
                    operators=operators,
                ),
            ),
            dependencies=(),
        )
    assert {d.operators for d in graph.diagnostics} == {
        ("train_train", "train_prefetch"),
        ("reduce_reduce", "reduce_prefetch"),
    }


@pytest.mark.parametrize("reverse", [True, False])
def test_mixed_state_locks_cover_named_resources_in_plans_and_diagnostics(reverse):
    from fluxway.common.graph.compiler import GraphCompiler
    from fluxway.common.tensor.mesh import DeviceMesh
    from fluxway.spmd_runtime.worker.operator_plan import compile_operator_plans
    from tests.compiled_graph_fixtures import compiled_spmd_spec

    policies = [
        ("checkpoint", StatePolicy.exclusive()),
        ("train", StatePolicy.exclusive("model", "cache")),
        ("fetch", StatePolicy.exclusive("queue")),
        ("stats", StatePolicy.thread_safe()),
    ]
    if reverse:
        policies.reverse()
    specs = {
        name: OperatorSpec(
            name=name,
            owner=DummyTrainer,
            async_policy=AsyncPolicy.sync(
                state=policy,
                schedule=SchedulePolicy(
                    lane="io" if name == "checkpoint" else "compute"
                ),
            ),
        )
        for name, policy in policies
    }
    graph = GraphCompiler(graph_id="mixed").compile(
        name="mixed",
        spmds=(compiled_spmd_spec("trainer", DeviceMesh(("dp",), (1,)), specs),),
        dependencies=(),
    )
    plans = compile_operator_plans(graph.spmd("trainer"))
    locks = {name: plan.lock_keys[1] for name, plan in plans.items()}
    assert locks["stats"] == ()
    assert set(locks["train"]).isdisjoint(locks["fetch"])
    assert locks["checkpoint"] == (
        *specs["checkpoint"].shard_lock_order,
        *locks["train"],
        *locks["fetch"],
    )
    assert {d.lock_key: set(d.operators) for d in graph.diagnostics} == {
        key: {"checkpoint", name} for name in ("train", "fetch") for key in locks[name]
    }


def test_append_does_not_renumber_existing_state_or_commit_locks():
    from fluxway.common.graph.compiler import GraphCompiler
    from fluxway.common.tensor.mesh import DeviceMesh
    from fluxway.spmd_runtime.worker.operator_plan import compile_operator_plans
    from tests.compiled_graph_fixtures import compiled_spmd_spec

    compiler = GraphCompiler(graph_id="append-state")
    mesh = DeviceMesh(("dp",), (1,))

    def compile_generation(names):
        specs = {
            name: OperatorSpec(
                name=name,
                owner=DummyTrainer,
                async_policy=AsyncPolicy.sync(state=StatePolicy.exclusive(name)),
            )
            for name in names
        }
        graph = compiler.compile(
            name="append-state",
            spmds=(compiled_spmd_spec("trainer", mesh, specs),),
            dependencies=(),
        )
        return compile_operator_plans(graph.spmd("trainer"))

    first = compile_generation(("z",))
    appended = compile_generation(("a", "z"))
    assert first["z"].lock_keys == appended["z"].lock_keys
    assert first["z"].lock_keys[1]
    assert first["z"].lock_keys[1] != appended["a"].lock_keys[1]


def test_multi_resource_order_is_derived_once_and_shared_by_plan_and_diagnostics():
    from fluxway.common.graph.compiler import GraphCompiler
    from fluxway.common.tensor.mesh import DeviceMesh
    from fluxway.spmd_runtime.worker.operator_plan import compile_operator_plans
    from tests.compiled_graph_fixtures import compiled_spmd_spec

    resources = {
        "read": ("queue", "cache"),
        "update": ("model", "cache", "model"),
        "reverse": ("cache", "model"),
    }
    specs = {
        name: OperatorSpec(
            name=name,
            owner=DummyTrainer,
            async_policy=AsyncPolicy.sync(
                state=StatePolicy.exclusive(*names),
                schedule=SchedulePolicy(lane="io" if name == "read" else "compute"),
            ),
        )
        for name, names in resources.items()
    }
    graph = GraphCompiler(graph_id="named").compile(
        name="named",
        spmds=(compiled_spmd_spec("trainer", DeviceMesh(("dp",), (1,)), specs),),
        dependencies=(),
    )
    view = graph.spmd("trainer")
    orders = {name: op.shard_lock_order for name, op in specs.items()}
    assert orders["update"] == orders["reverse"]
    assert [k.split(":")[-1] for k in orders["update"]] == ["cache", "model"]
    assert [d.lock_key for d in graph.diagnostics] == [orders["update"][0]]
    plans = compile_operator_plans(view)
    for name in resources:
        assert plans[name].lock_keys[1] is view.operator(name).spec.shard_lock_order


def test_canonical_lane_preset_preserves_phase_graph_priority_and_hol_diagnostic():
    from fluxway.common.graph.canonical_lanes import compute_operator_static_priority
    from fluxway.common.graph.diagnostics import PhaseGraphHOLBlockingWarning
    from fluxway.common.graph.policy import AsyncPolicy, SchedulePolicy, StatePolicy
    from fluxway.resources import ResourceProfile

    order = ("train", "eval")
    deps = (("train", "eval", 2),)

    @spmd(
        resource_profile=ResourceProfile(base={"CPU": 1}),
        mesh_axis_names=("dp",),
        mesh_axis_shapes=(1,),
    )
    class ComputeOnlyModel:
        @operator(
            name="train",
            output_sharding={"x": {"type": "static", "axis": []}},
            async_policy=AsyncPolicy.pipelined(
                depth=2,
                state=StatePolicy.exclusive("gpu:0"),
                schedule=SchedulePolicy.phase_graph(
                    phase="train", phase_order=order, dependencies=deps
                ),
            ),
        )
        def train(self) -> dict[str, int]:
            return {"x": 1}

        @operator(
            name="eval",
            input_sharding={"x": {"type": "static", "axis": []}},
            async_policy=AsyncPolicy.pipelined(
                depth=2,
                state=StatePolicy.exclusive("gpu:0"),
                schedule=SchedulePolicy.phase_graph(
                    phase="eval", phase_order=order, dependencies=deps
                ),
            ),
        )
        def eval(self, x: int) -> int:
            return x

    builder = fw.GraphBuilder()
    builder.add_node("m", ComputeOnlyModel)
    builder.add_func_edge("m", "train", "m", "eval", tensor_map={"x": "x"})
    with pytest.warns(PhaseGraphHOLBlockingWarning, match="gpu:0"):
        graph = builder.build("hol-check")

    compiled = graph.require_compiled_graph()
    train_spec = compiled.spmd("m").operator("train").spec
    eval_spec = compiled.spmd("m").operator("eval").spec
    assert compute_operator_static_priority(
        train_spec
    ) > compute_operator_static_priority(eval_spec)


def test_strict_sync_skips_diagnostics_rewrites_single_op_and_rejects_periodic_barrier():
    from fluxway.common.graph.compiler import GraphCompiler
    from fluxway.common.graph.policy import (
        AsyncPolicy,
        GraphExecutionMode,
        PeriodicInputBarrierConfig,
        SchedulePolicy,
    )
    from fluxway.common.tensor import DeviceMesh
    from tests.compiled_graph_fixtures import compiled_spmd_spec

    invalid_n: int = 0
    with pytest.raises(ValueError):
        PeriodicInputBarrierConfig(n=invalid_n)

    p = SchedulePolicy.fifo(lane="compute")
    updated = p.updated(lane_order=("compute", "io"))
    assert updated.lane_ordering == ("compute", "io")

    single_op = OperatorSpec(
        name="step",
        owner=DummyTrainer,
        method_name="train",
        async_policy=AsyncPolicy.bounded_stale(
            depth=3,
            max_staleness=2,
            schedule=SchedulePolicy.deadline_boost(),
        ),
    )
    compiled = GraphCompiler(graph_id="strict-single").compile(
        name="strict-single",
        spmds=(
            compiled_spmd_spec(
                "trainer", DeviceMesh(("dp",), (1,)), {"step": single_op}
            ),
        ),
        dependencies=(),
        execution_mode=GraphExecutionMode.STRICT_SYNC,
    )
    assert compiled.diagnostics == ()
    assert (
        compiled.spmd("trainer").operator("step").spec.runtime_policy.schedule.kind
        == "fifo"
    )

    periodic_op = OperatorSpec(
        name="step",
        owner=DummyTrainer,
        method_name="train",
        barrier_config=PeriodicInputBarrierConfig(n=2),
    )
    with pytest.raises(ValueError, match="PeriodicInputBarrierConfig"):
        GraphCompiler(graph_id="strict-periodic").compile(
            name="strict-periodic",
            spmds=(
                compiled_spmd_spec(
                    "trainer", DeviceMesh(("dp",), (1,)), {"step": periodic_op}
                ),
            ),
            dependencies=(),
            execution_mode=GraphExecutionMode.STRICT_SYNC,
        )
