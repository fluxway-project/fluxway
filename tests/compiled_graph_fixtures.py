from __future__ import annotations

from collections.abc import Mapping

from fluxway.common.graph import (
    DependencySpec,
    CompiledGraph,
    GraphExecutionMode,
    SPMDGraphSpec,
    compile_graph,
)
from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.common.graph.spec import OperatorSpec
from fluxway.common.graph.config import SPMDConfig
from fluxway.resources import ResourceProfile


class CompiledGraphFixtureSPMD:
    pass


COMPILED_GRAPH_FIXTURE_PROFILE = ResourceProfile(base={"CPU": 1})


type SPMDDeclarations = Mapping[
    str,
    tuple[DeviceMesh, Mapping[str, OperatorSpec]],
]


def compiled_spmd_spec(
    spmd_id: str,
    mesh: DeviceMesh,
    operators: Mapping[str, OperatorSpec],
    *,
    spmd_class: type = CompiledGraphFixtureSPMD,
    resource_profile: ResourceProfile = COMPILED_GRAPH_FIXTURE_PROFILE,
) -> SPMDGraphSpec:
    return SPMDGraphSpec.create(
        spmd_id=spmd_id,
        spmd_class=spmd_class,
        mesh=mesh,
        resource_profile=resource_profile,
        operators=operators,
    )


def compile_test_graph(
    *,
    name: str,
    spmds: SPMDDeclarations,
    dependencies: tuple[DependencySpec, ...] = (),
    execution_mode: GraphExecutionMode = GraphExecutionMode.PIPELINED,
) -> CompiledGraph:
    return compile_graph(
        name=name,
        spmds=tuple(
            compiled_spmd_spec(spmd_id, mesh, operators)
            for spmd_id, (mesh, operators) in spmds.items()
        ),
        dependencies=dependencies,
        execution_mode=execution_mode,
    )


def spmd_config_from_graph(
    plan: CompiledGraph,
    spmd_id: str,
) -> SPMDConfig:
    spmd_plan = plan.spmd(spmd_id)
    return SPMDConfig(
        spmd_id=spmd_id,
        graph_view=spmd_plan,
        mesh=spmd_plan.mesh,
        operator_specs={
            operator.key.op_id: operator.spec for operator in spmd_plan.operators
        },
    )


def single_spmd_config(
    *,
    name: str,
    spmd_id: str,
    mesh: DeviceMesh,
    operators: Mapping[str, OperatorSpec],
    resource_profile: ResourceProfile = COMPILED_GRAPH_FIXTURE_PROFILE,
) -> SPMDConfig:
    plan = compile_graph(
        name=name,
        spmds=(
            compiled_spmd_spec(
                spmd_id,
                mesh,
                operators,
                resource_profile=resource_profile,
            ),
        ),
        dependencies=(),
    )
    return spmd_config_from_graph(plan, spmd_id)


def compile_read_compute_graph() -> CompiledGraph:
    operators = {
        "read": OperatorSpec(
            name="read",
            method_name="tests.Node.read",
            is_source=True,
            output_arguments={"data": ("batch",)},
        ),
        "compute": OperatorSpec(
            name="compute",
            method_name="tests.Node.compute",
            input_arguments={"data": ("batch",)},
        ),
    }
    return compile_test_graph(
        name="synthetic-analysis",
        spmds={"node": (DeviceMesh(("data",), (1,)), operators)},
    )
