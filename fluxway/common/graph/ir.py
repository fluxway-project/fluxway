"""Compiled SPMD graph IR data structures and per-SPMD views."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from fluxway.common.core.frozen_mapping import freeze_mapping
from fluxway.common.graph.receipt_completion import (
    CompiledReceiptRouting,
    ReceiptCompletion,
)
from fluxway.common.graph.diagnostics import GraphCompileDiagnostic
from fluxway.common.graph.execution_layout import ExecutionLayout
from fluxway.common.graph.policy import ArgumentType, GraphExecutionMode
from fluxway.common.graph.spec import OperatorSpec
from fluxway.common.graph.transfer import TransferRelation, UnitRouting
from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.common.tensor.sharding import ReferentialRouting, ShardingSpec
from fluxway.resources import ResourceProfile

ArgumentKind = Literal["data", "control", "static"]
DependencyKey = tuple[str, str, str, str]
PortSlot = tuple[str, str, Literal["in", "out"], str]


@dataclass(frozen=True, slots=True, order=True)
class OperatorKey:
    spmd_id: str
    op_id: str

    def __post_init__(self) -> None:
        if not self.spmd_id or not self.op_id:
            raise ValueError("OperatorKey requires non-empty SPMD and operator IDs.")


@dataclass(frozen=True, slots=True)
class OperatorPort:
    name: str
    kind: ArgumentKind = "data"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("OperatorPort requires a non-empty name.")


@dataclass(frozen=True, slots=True)
class TensorTransfer:
    source: OperatorPort
    target: OperatorPort
    unit_routing: UnitRouting | None = None

    def __post_init__(self) -> None:
        if self.source.kind != "data" or self.target.kind != "data":
            raise ValueError("TensorTransfer ports must both use kind='data'.")


def _tensor_transfer_key(
    transfer: TensorTransfer,
) -> tuple[ArgumentKind, str, ArgumentKind, str]:
    return (
        transfer.source.kind,
        transfer.source.name,
        transfer.target.kind,
        transfer.target.name,
    )


@dataclass(frozen=True, slots=True)
class DependencySpec:
    source: OperatorKey
    target: OperatorKey
    transfers: tuple[TensorTransfer, ...] = ()
    local_only: bool = False
    condition: Callable[[Any], bool | Awaitable[bool]] | None = None
    symmetric_to: DependencyKey | None = None

    def __post_init__(self) -> None:
        if self.local_only and self.source.spmd_id != self.target.spmd_id:
            raise ValueError("Local-only dependencies require the same SPMD.")
        if self.condition is not None and not callable(self.condition):
            raise TypeError("Dependency condition must be callable.")
        transfer_keys = {_tensor_transfer_key(transfer) for transfer in self.transfers}
        if len(transfer_keys) != len(self.transfers):
            raise ValueError(f"Dependency {self.key!r} contains duplicate transfers.")

    @property
    def key(self) -> DependencyKey:
        return (
            self.source.spmd_id,
            self.source.op_id,
            self.target.spmd_id,
            self.target.op_id,
        )

    @property
    def source_node(self) -> str:
        return self.source.spmd_id

    @property
    def source_op(self) -> str:
        return self.source.op_id

    @property
    def target_node(self) -> str:
        return self.target.spmd_id

    @property
    def target_op(self) -> str:
        return self.target.op_id


@dataclass(frozen=True, slots=True)
class SPMDGraphSpec:
    spmd_id: str
    spmd_class: type
    mesh: DeviceMesh
    resource_profile: ResourceProfile
    operators: Mapping[str, OperatorSpec]

    @classmethod
    def create(
        cls,
        *,
        spmd_id: str,
        spmd_class: type,
        mesh: DeviceMesh,
        resource_profile: ResourceProfile,
        operators: Mapping[str, OperatorSpec],
    ) -> SPMDGraphSpec:
        return cls(
            spmd_id=spmd_id,
            spmd_class=spmd_class,
            mesh=mesh.frozen_copy(),
            resource_profile=resource_profile,
            operators=freeze_mapping(operators),
        )

    def __post_init__(self) -> None:
        if not self.spmd_id:
            raise ValueError("SPMDGraphSpec requires a non-empty spmd_id.")
        if not isinstance(self.spmd_class, type):
            raise TypeError("SPMDGraphSpec.spmd_class must be a type.")
        if not isinstance(self.mesh, DeviceMesh):
            raise TypeError("SPMDGraphSpec.mesh must be a DeviceMesh.")
        if self.mesh.size <= 0:
            raise ValueError("SPMDGraphSpec.mesh must contain at least one worker.")
        if not isinstance(self.resource_profile, ResourceProfile):
            raise TypeError("SPMDGraphSpec.resource_profile must be a ResourceProfile.")
        if not self.mesh.is_frozen:
            raise TypeError("SPMDGraphSpec.mesh must be frozen")
        if self.operators.__class__.__name__ != "FrozenMap":
            raise TypeError("SPMDGraphSpec.operators must be frozen")


@dataclass(frozen=True, slots=True)
class CompiledSPMDDeclaration:
    spmd_id: str
    spmd_class: type
    mesh: DeviceMesh
    resource_profile: ResourceProfile

    @classmethod
    def from_spec(cls, spec: SPMDGraphSpec) -> CompiledSPMDDeclaration:
        return cls(
            spmd_id=spec.spmd_id,
            spmd_class=spec.spmd_class,
            mesh=spec.mesh,
            resource_profile=spec.resource_profile,
        )

    def __post_init__(self) -> None:
        if not self.spmd_id:
            raise ValueError("CompiledSPMDDeclaration requires a non-empty spmd_id.")
        if not isinstance(self.spmd_class, type):
            raise TypeError("CompiledSPMDDeclaration.spmd_class must be a type.")
        if not isinstance(self.mesh, DeviceMesh):
            raise TypeError("CompiledSPMDDeclaration.mesh must be a DeviceMesh.")
        if self.mesh.size <= 0:
            raise ValueError(
                "CompiledSPMDDeclaration.mesh must contain at least one worker."
            )
        if not isinstance(self.resource_profile, ResourceProfile):
            raise TypeError(
                "CompiledSPMDDeclaration.resource_profile must be a ResourceProfile."
            )
        if not self.mesh.is_frozen:
            raise TypeError("CompiledSPMDDeclaration.mesh must be frozen")

    @property
    def world_size(self) -> int:
        return self.mesh.size


@dataclass(frozen=True, slots=True)
class _CompiledOperatorFacts:
    key: OperatorKey
    spec: OperatorSpec
    input_sharding: Mapping[str, ShardingSpec]
    output_sharding: Mapping[str, ShardingSpec]
    output_uuids: tuple[int, ...]
    output_state_names: tuple[str, ...]
    function_id: str
    input_signature_id: str
    output_signature_id: str

    def __post_init__(self) -> None:
        if self.input_sharding.__class__.__name__ != "FrozenMap":
            raise TypeError("compiled operator input_sharding must be frozen")
        if self.output_sharding.__class__.__name__ != "FrozenMap":
            raise TypeError("compiled operator output_sharding must be frozen")

    def get_arguments(self, is_output: bool, arg_type: ArgumentType) -> list[str]:
        if is_output and arg_type is ArgumentType.CONTROL:
            return list(self.output_state_names)
        return list(self.spec.get_arguments(is_output, arg_type))

    def state_names(self, *, is_output: bool) -> list[str]:
        return self.get_arguments(is_output, ArgumentType.CONTROL)


@dataclass(frozen=True, slots=True)
class CompiledOperator(_CompiledOperatorFacts):
    effective_input_sharding: Mapping[str, ShardingSpec]
    execution_layout: ExecutionLayout

    @classmethod
    def create(
        cls,
        *,
        key: OperatorKey,
        spec: OperatorSpec,
        input_sharding: Mapping[str, ShardingSpec],
        output_sharding: Mapping[str, ShardingSpec],
        output_uuids: Sequence[int],
        output_state_names: Sequence[str],
        function_id: str,
        input_signature_id: str,
        output_signature_id: str,
        effective_input_sharding: Mapping[str, ShardingSpec],
        execution_layout: ExecutionLayout,
    ) -> CompiledOperator:
        return cls(
            key=key,
            spec=spec,
            input_sharding=freeze_mapping(input_sharding),
            output_sharding=freeze_mapping(output_sharding),
            output_uuids=tuple(output_uuids),
            output_state_names=tuple(output_state_names),
            function_id=function_id,
            input_signature_id=input_signature_id,
            output_signature_id=output_signature_id,
            effective_input_sharding=freeze_mapping(effective_input_sharding),
            execution_layout=execution_layout,
        )

    def __post_init__(self) -> None:
        _CompiledOperatorFacts.__post_init__(self)
        if self.effective_input_sharding.__class__.__name__ != "FrozenMap":
            raise TypeError("compiled operator effective sharding must be frozen")
        if set(self.effective_input_sharding) != set(self.input_sharding):
            raise ValueError(
                f"Operator {self.key!r} effective input sharding ports differ "
                "from input sharding ports."
            )
        referential = [
            name
            for name, sharding in self.effective_input_sharding.items()
            if sharding.is_referential
        ]
        if referential:
            raise ValueError(
                f"Operator {self.key!r} has referential effective input sharding "
                f"for ports {referential}."
            )


@dataclass(frozen=True, slots=True)
class _LogicalTensorProducer:
    operator: OperatorKey
    port: str
    sharding: ShardingSpec | None

    @property
    def name(self) -> str:
        return f"{self.operator.spmd_id}.{self.operator.op_id}:{self.port}"


@dataclass(frozen=True, slots=True)
class CompiledLogicalTensor:
    logical_tensor_id: int
    producer: OperatorKey
    producer_port: str
    producer_sharding: ShardingSpec | None
    effective_sharding: ShardingSpec | None

    def __post_init__(self) -> None:
        if self.logical_tensor_id <= 0:
            raise ValueError("CompiledLogicalTensor requires a positive logical TUUID.")
        if not self.producer_port:
            raise ValueError("CompiledLogicalTensor requires a producer port.")
        if self.producer_sharding is None:
            if self.effective_sharding is not None:
                raise ValueError(
                    f"Logical tensor {self.name} has effective sharding without "
                    "producer sharding."
                )
            return
        if self.effective_sharding is None:
            raise ValueError(
                f"Logical tensor {self.name} has producer sharding without "
                "effective sharding."
            )
        if self.effective_sharding.is_referential:
            raise ValueError(
                f"Logical tensor {self.name} requires non-referential effective "
                "sharding."
            )

    @property
    def name(self) -> str:
        return f"{self.producer.spmd_id}.{self.producer.op_id}:{self.producer_port}"

    def require_effective_sharding(self) -> ShardingSpec:
        if self.effective_sharding is None:
            raise ValueError(f"Logical tensor {self.name} has no producer sharding.")
        return self.effective_sharding


@dataclass(frozen=True, slots=True)
class CompiledTensorTransfer:
    spec: TensorTransfer
    transfer_code: int
    dependency_code: int
    logical_tensor_id: int
    source_sharding: ShardingSpec
    target_sharding: ShardingSpec
    receipt_routing: CompiledReceiptRouting | None = None
    completion: ReceiptCompletion | None = None

    def __post_init__(self) -> None:
        if self.transfer_code <= 0:
            raise ValueError(
                "CompiledTensorTransfer requires a positive transfer code."
            )
        if self.dependency_code <= 0:
            raise ValueError(
                "CompiledTensorTransfer requires a positive dependency code."
            )
        if self.logical_tensor_id <= 0:
            raise ValueError(
                "CompiledTensorTransfer requires a positive logical TUUID."
            )

    @property
    def uses_receipt_routing(self) -> bool:
        return isinstance(self.source_sharding.routing, ReferentialRouting)


@dataclass(frozen=True, slots=True)
class CompiledDependency:
    code: int
    spec: DependencySpec
    source_operator: CompiledOperator
    target_operator: CompiledOperator
    transfers: tuple[CompiledTensorTransfer, ...]
    source_world_size: int
    target_world_size: int
    source_mesh: DeviceMesh
    target_mesh: DeviceMesh

    _unit_relations: Mapping[int, TransferRelation] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        transfer_codes = {transfer.transfer_code for transfer in self.transfers}
        if len(transfer_codes) != len(self.transfers):
            raise ValueError(
                f"Dependency code {self.code} has duplicate transfer codes."
            )
        if any(transfer.dependency_code != self.code for transfer in self.transfers):
            raise ValueError(
                f"Dependency code {self.code} owns a transfer with a different "
                "dependency code."
            )
        if self._unit_relations.__class__.__name__ != "FrozenMap":
            raise TypeError("compiled dependency unit relations must be frozen")

    @classmethod
    def create(
        cls,
        *,
        code: int,
        spec: DependencySpec,
        source_operator: CompiledOperator,
        target_operator: CompiledOperator,
        transfers: tuple[CompiledTensorTransfer, ...]
        | Sequence[CompiledTensorTransfer],
        source_world_size: int,
        target_world_size: int,
        source_mesh: DeviceMesh,
        target_mesh: DeviceMesh,
        _unit_relations: Mapping[int, TransferRelation] | None = None,
    ) -> CompiledDependency:
        canonical_transfers = tuple(transfers)
        if _unit_relations is not None:
            unit_relations = freeze_mapping(_unit_relations)
        else:
            relations: dict[int, TransferRelation] = {}
            for transfer in canonical_transfers:
                routing = transfer.spec.unit_routing
                if routing is None:
                    continue
                if spec.local_only:
                    raise ValueError("whole-unit routing is not a local-only transfer")
                if transfer.uses_receipt_routing:
                    raise ValueError(
                        "whole-unit and receipt routing cannot share a transfer"
                    )
                relation = routing.bind(
                    source_operator.execution_layout.logical_mesh.size,
                    target_world_size,
                )
                if (
                    relation.source_count
                    != source_operator.execution_layout.logical_mesh.size
                    or len(relation.producers_by_target) != target_world_size
                ):
                    raise ValueError("unit routing changed the compiled rank domains")
                if any(not targets for targets in relation.consumers_by_source):
                    raise ValueError("unit routing requires complete producer coverage")
                if any(
                    len(producers) != 1 for producers in relation.producers_by_target
                ):
                    raise ValueError(
                        "whole-unit targets require exactly one producer per execution"
                    )
                relations[transfer.transfer_code] = relation
            unit_relations = freeze_mapping(relations)
        return cls(
            code=code,
            spec=spec,
            source_operator=source_operator,
            target_operator=target_operator,
            transfers=canonical_transfers,
            source_world_size=source_world_size,
            target_world_size=target_world_size,
            source_mesh=source_mesh,
            target_mesh=target_mesh,
            _unit_relations=unit_relations,
        )

    def unit_relation(self, transfer_code: int) -> TransferRelation | None:
        return self._unit_relations.get(transfer_code)

    @property
    def key(self) -> DependencyKey:
        return self.spec.key

    @property
    def source_participating_count(self) -> int:
        if self.spec.local_only:
            return 1
        return self.source_operator.execution_layout.logical_mesh.size


@dataclass(frozen=True, slots=True)
class SPMDGraphView:
    graph_id: str
    generation: int
    name: str
    declaration: CompiledSPMDDeclaration
    operators: tuple[CompiledOperator, ...]
    logical_tensors: tuple[CompiledLogicalTensor, ...]
    incoming: tuple[CompiledDependency, ...]
    outgoing: tuple[CompiledDependency, ...]
    operator_ids: tuple[str, ...]
    _operators_by_id: Mapping[str, CompiledOperator] = field(
        repr=False,
        compare=False,
    )
    _dependencies_by_code: Mapping[int, CompiledDependency] = field(
        repr=False,
        compare=False,
    )
    _transfers_by_code: Mapping[int, CompiledTensorTransfer] = field(
        repr=False,
        compare=False,
    )
    _logical_tensors_by_tuuid: Mapping[int, CompiledLogicalTensor] = field(
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        if not self.graph_id:
            raise ValueError("SPMDGraphView requires a non-empty graph_id.")
        if self.generation < 0:
            raise ValueError("SPMDGraphView generation must be non-negative.")
        operators = {operator.key.op_id: operator for operator in self.operators}
        if len(operators) != len(self.operators):
            raise ValueError(f"SPMD {self.spmd_id!r} has duplicate operators.")
        if self.operator_ids != tuple(operators):
            raise ValueError("SPMD operator_ids are inconsistent")
        if self._operators_by_id.__class__.__name__ != "FrozenMap":
            raise TypeError("SPMD operator index must be frozen")
        if self._dependencies_by_code.__class__.__name__ != "FrozenMap":
            raise TypeError("SPMD dependency index must be frozen")
        if self._transfers_by_code.__class__.__name__ != "FrozenMap":
            raise TypeError("SPMD transfer index must be frozen")
        if self._logical_tensors_by_tuuid.__class__.__name__ != "FrozenMap":
            raise TypeError("SPMD logical tensor index must be frozen")

    @classmethod
    def create(
        cls,
        *,
        graph_id: str,
        generation: int,
        name: str,
        declaration: CompiledSPMDDeclaration,
        operators: Sequence[CompiledOperator],
        logical_tensors: Sequence[CompiledLogicalTensor],
        incoming: Sequence[CompiledDependency],
        outgoing: Sequence[CompiledDependency],
        operator_ids: Sequence[str] | None = None,
        _operators_by_id: Mapping[str, CompiledOperator] | None = None,
        _dependencies_by_code: Mapping[int, CompiledDependency] | None = None,
        _transfers_by_code: Mapping[int, CompiledTensorTransfer] | None = None,
        _logical_tensors_by_tuuid: Mapping[int, CompiledLogicalTensor] | None = None,
    ) -> SPMDGraphView:
        canonical_operators = tuple(operators)
        canonical_logical_tensors = tuple(logical_tensors)
        canonical_incoming = tuple(incoming)
        canonical_outgoing = tuple(outgoing)

        operators_map = (
            freeze_mapping(_operators_by_id)
            if _operators_by_id is not None
            else freeze_mapping({op.key.op_id: op for op in canonical_operators})
        )
        canonical_operator_ids = (
            tuple(operator_ids)
            if operator_ids is not None
            else tuple(operators_map.keys())
        )
        dependencies_map = (
            freeze_mapping(_dependencies_by_code)
            if _dependencies_by_code is not None
            else freeze_mapping(
                _index_dependencies_by_code(
                    (*canonical_incoming, *canonical_outgoing), owner="SPMD"
                )
            )
        )
        transfers_map = (
            freeze_mapping(_transfers_by_code)
            if _transfers_by_code is not None
            else freeze_mapping(
                _index_transfers_by_code(tuple(dependencies_map.values()), owner="SPMD")
            )
        )
        logical_tensors_map = (
            freeze_mapping(_logical_tensors_by_tuuid)
            if _logical_tensors_by_tuuid is not None
            else freeze_mapping(
                _index_logical_tensors(canonical_logical_tensors, owner="SPMD")
            )
        )
        return cls(
            graph_id=graph_id,
            generation=generation,
            name=name,
            declaration=declaration,
            operators=canonical_operators,
            logical_tensors=canonical_logical_tensors,
            incoming=canonical_incoming,
            outgoing=canonical_outgoing,
            operator_ids=canonical_operator_ids,
            _operators_by_id=operators_map,
            _dependencies_by_code=dependencies_map,
            _transfers_by_code=transfers_map,
            _logical_tensors_by_tuuid=logical_tensors_map,
        )

    @property
    def spmd_id(self) -> str:
        return self.declaration.spmd_id

    @property
    def spmd_class(self) -> type:
        return self.declaration.spmd_class

    @property
    def mesh(self) -> DeviceMesh:
        return self.declaration.mesh

    @property
    def resource_profile(self) -> ResourceProfile:
        return self.declaration.resource_profile

    @property
    def world_size(self) -> int:
        return self.declaration.world_size

    def state_lock_orders(self) -> dict[str, tuple[str, ...]]:
        """Expand instance-wide locks over this generation's named resources.

        Keep declarations stable across graph appends. Both diagnostics and
        worker plans use the same sorted keys, including the instance key.
        """
        orders = {op.key.op_id: op.spec.shard_lock_order for op in self.operators}
        resources: dict[str, set[str]] = {}
        for keys in orders.values():
            if keys and ":" in keys[0]:
                scope = keys[0].partition(":")[0]
                resources.setdefault(scope, set()).update(keys)
        expanded = {scope: (scope, *sorted(keys)) for scope, keys in resources.items()}
        for name, keys in orders.items():
            if keys and keys[0] in expanded:
                orders[name] = expanded[keys[0]]
        return orders

    def operator(self, op_id: str) -> CompiledOperator:
        try:
            return self._operators_by_id[op_id]
        except KeyError as exc:
            raise ValueError(
                f"SPMD {self.spmd_id!r} has no operator {op_id!r}."
            ) from exc

    def dependency(self, code: int) -> CompiledDependency:
        try:
            return self._dependencies_by_code[code]
        except KeyError as exc:
            raise ValueError(
                f"SPMD {self.spmd_id!r} has no dependency code {code}."
            ) from exc

    def transfer(self, code: int) -> CompiledTensorTransfer:
        try:
            return self._transfers_by_code[code]
        except KeyError as exc:
            raise ValueError(
                f"SPMD {self.spmd_id!r} has no transfer code {code}."
            ) from exc

    def logical_tensor(self, logical_tensor_id: int) -> CompiledLogicalTensor:
        try:
            return self._logical_tensors_by_tuuid[logical_tensor_id]
        except KeyError as exc:
            raise ValueError(
                f"SPMD {self.spmd_id!r} has no logical tensor {logical_tensor_id}."
            ) from exc


@dataclass(frozen=True, slots=True)
class CompiledGraph:
    graph_id: str
    generation: int
    name: str
    logical_tensors: tuple[CompiledLogicalTensor, ...]
    spmds: tuple[SPMDGraphView, ...]
    dependencies: tuple[CompiledDependency, ...]
    _spmds_by_id: Mapping[str, SPMDGraphView] = field(
        repr=False,
        compare=False,
    )
    _logical_tensors_by_tuuid: Mapping[int, CompiledLogicalTensor] = field(
        repr=False,
        compare=False,
    )
    diagnostics: tuple[GraphCompileDiagnostic, ...] = ()
    execution_mode: GraphExecutionMode = GraphExecutionMode.PIPELINED

    def __post_init__(self) -> None:
        if not self.graph_id:
            raise ValueError("CompiledGraph requires a non-empty graph_id.")
        if not isinstance(self.execution_mode, GraphExecutionMode):
            raise TypeError(
                "CompiledGraph.execution_mode must be a GraphExecutionMode, "
                f"got {type(self.execution_mode).__name__}."
            )
        if not isinstance(self.diagnostics, tuple) or any(
            not isinstance(item, GraphCompileDiagnostic) for item in self.diagnostics
        ):
            raise TypeError(
                "CompiledGraph.diagnostics must be a tuple of GraphCompileDiagnostic."
            )
        if self.generation < 0:
            raise ValueError("CompiledGraph generation must be non-negative.")
        spmds = {spmd.spmd_id: spmd for spmd in self.spmds}
        if len(spmds) != len(self.spmds):
            raise ValueError("CompiledGraph has duplicate SPMD IDs.")
        logical_tensors = _index_logical_tensors(
            self.logical_tensors,
            owner="CompiledGraph",
        )
        for spmd in self.spmds:
            if spmd.graph_id != self.graph_id:
                raise ValueError(
                    f"SPMD {spmd.spmd_id!r} graph_id {spmd.graph_id!r} does not "
                    f"match CompiledGraph {self.graph_id!r}."
                )
            if spmd.generation != self.generation:
                raise ValueError(
                    f"SPMD {spmd.spmd_id!r} generation {spmd.generation} does not "
                    f"match CompiledGraph generation {self.generation}."
                )
            for logical_tensor in spmd.logical_tensors:
                canonical = logical_tensors.get(logical_tensor.logical_tensor_id)
                if canonical is not logical_tensor:
                    raise ValueError(
                        f"SPMD {spmd.spmd_id!r} logical tensor "
                        f"{logical_tensor.logical_tensor_id} is not the canonical "
                        "CompiledGraph definition."
                    )
        for dependency in self.dependencies:
            source = spmds[dependency.spec.source.spmd_id].declaration
            target = spmds[dependency.spec.target.spmd_id].declaration
            if dependency.source_mesh is not source.mesh:
                raise ValueError(
                    f"Dependency {dependency.code} source mesh is not the compiled "
                    "SPMD declaration mesh."
                )
            if dependency.target_mesh is not target.mesh:
                raise ValueError(
                    f"Dependency {dependency.code} target mesh is not the compiled "
                    "SPMD declaration mesh."
                )
            if dependency.source_world_size != source.world_size:
                raise ValueError(
                    f"Dependency {dependency.code} source world size differs from "
                    "the compiled SPMD declaration."
                )
            if dependency.target_world_size != target.world_size:
                raise ValueError(
                    f"Dependency {dependency.code} target world size differs from "
                    "the compiled SPMD declaration."
                )
        _index_dependencies_by_code(
            self.dependencies,
            owner="CompiledGraph",
        )
        _index_transfers_by_code(
            self.dependencies,
            owner="CompiledGraph",
        )
        if self._spmds_by_id.__class__.__name__ != "FrozenMap":
            raise TypeError("compiled graph SPMD index must be frozen")
        if self._logical_tensors_by_tuuid.__class__.__name__ != "FrozenMap":
            raise TypeError("compiled graph logical tensor index must be frozen")

    @classmethod
    def create(
        cls,
        *,
        graph_id: str,
        generation: int,
        name: str,
        logical_tensors: Sequence[CompiledLogicalTensor],
        spmds: Sequence[SPMDGraphView],
        dependencies: Sequence[CompiledDependency],
        diagnostics: Sequence[GraphCompileDiagnostic] = (),
        execution_mode: GraphExecutionMode = GraphExecutionMode.PIPELINED,
        _spmds_by_id: Mapping[str, SPMDGraphView] | None = None,
        _logical_tensors_by_tuuid: Mapping[int, CompiledLogicalTensor] | None = None,
    ) -> CompiledGraph:
        canonical_logical_tensors = tuple(logical_tensors)
        canonical_spmds = tuple(spmds)
        canonical_dependencies = tuple(dependencies)
        canonical_diagnostics = tuple(diagnostics)

        spmds_map = (
            freeze_mapping(_spmds_by_id)
            if _spmds_by_id is not None
            else freeze_mapping({spmd.spmd_id: spmd for spmd in canonical_spmds})
        )
        logical_tensors_map = (
            freeze_mapping(_logical_tensors_by_tuuid)
            if _logical_tensors_by_tuuid is not None
            else freeze_mapping(
                _index_logical_tensors(canonical_logical_tensors, owner="CompiledGraph")
            )
        )
        return cls(
            graph_id=graph_id,
            generation=generation,
            name=name,
            logical_tensors=canonical_logical_tensors,
            spmds=canonical_spmds,
            dependencies=canonical_dependencies,
            diagnostics=canonical_diagnostics,
            execution_mode=execution_mode,
            _spmds_by_id=spmds_map,
            _logical_tensors_by_tuuid=logical_tensors_map,
        )

    def spmd(self, spmd_id: str) -> SPMDGraphView:
        try:
            return self._spmds_by_id[spmd_id]
        except KeyError as exc:
            raise ValueError(f"CompiledGraph has no SPMD {spmd_id!r}.") from exc

    def logical_tensor(self, logical_tensor_id: int) -> CompiledLogicalTensor:
        try:
            return self._logical_tensors_by_tuuid[logical_tensor_id]
        except KeyError as exc:
            raise ValueError(
                f"CompiledGraph has no logical tensor {logical_tensor_id}."
            ) from exc

    @property
    def spmd_ids(self) -> tuple[str, ...]:
        return tuple(self._spmds_by_id)

    @property
    def declarations(self) -> tuple[CompiledSPMDDeclaration, ...]:
        return tuple(spmd.declaration for spmd in self.spmds)

    @property
    def source_spmd_ids(self) -> tuple[str, ...]:
        targets = {dependency.spec.target.spmd_id for dependency in self.dependencies}
        return tuple(spmd_id for spmd_id in self._spmds_by_id if spmd_id not in targets)

    @property
    def source_control_spmd_ids(self) -> tuple[str, ...]:
        """SPMDs whose source descriptor owns ordered publication windows."""
        return tuple(
            spmd_id
            for spmd_id in self.spmd_ids
            if any(
                operator.spec.requires_source_control_runtime
                for operator in self.spmd(spmd_id).operators
            )
        )

    @property
    def sink_spmd_ids(self) -> tuple[str, ...]:
        sources = {dependency.spec.source.spmd_id for dependency in self.dependencies}
        return tuple(spmd_id for spmd_id in self._spmds_by_id if spmd_id not in sources)

    @property
    def dependency_specs(self) -> tuple[DependencySpec, ...]:
        return tuple(dependency.spec for dependency in self.dependencies)

    @property
    def requires_source_control_runtime(self) -> bool:
        """Whether a descriptor-backed source needs global source control.

        This is true for a source operator that publishes windows through a
        source descriptor. Such operators require ordered control records,
        admission leases, and drain-boundary retention; it is not a generic
        test for every source operator or for data-plane ordering.
        """
        return bool(self.source_control_spmd_ids)


def _index_dependencies_by_code(
    dependencies: tuple[CompiledDependency, ...],
    *,
    owner: str,
) -> dict[int, CompiledDependency]:
    indexed: dict[int, CompiledDependency] = {}
    for dependency in dependencies:
        existing = indexed.get(dependency.code)
        if existing is not None and existing is not dependency:
            raise ValueError(
                f"{owner} has duplicate dependency code {dependency.code}."
            )
        indexed[dependency.code] = dependency
    return indexed


def _index_transfers_by_code(
    dependencies: tuple[CompiledDependency, ...],
    *,
    owner: str,
) -> dict[int, CompiledTensorTransfer]:
    indexed: dict[int, CompiledTensorTransfer] = {}
    for dependency in dependencies:
        for transfer in dependency.transfers:
            existing = indexed.get(transfer.transfer_code)
            if existing is not None and existing is not transfer:
                raise ValueError(
                    f"{owner} has duplicate transfer code {transfer.transfer_code}."
                )
            indexed[transfer.transfer_code] = transfer
    return indexed


def _index_logical_tensors(
    logical_tensors: tuple[CompiledLogicalTensor, ...],
    *,
    owner: str,
) -> dict[int, CompiledLogicalTensor]:
    indexed: dict[int, CompiledLogicalTensor] = {}
    for logical_tensor in logical_tensors:
        if logical_tensor.logical_tensor_id in indexed:
            raise ValueError(
                f"{owner} has duplicate logical tensor {logical_tensor.logical_tensor_id}."
            )
        indexed[logical_tensor.logical_tensor_id] = logical_tensor
    return indexed


def _project_logical_tensors(
    *,
    spmd_id: str,
    operators: Mapping[OperatorKey, CompiledOperator],
    dependencies: tuple[CompiledDependency, ...],
    logical_tensors: Mapping[int, CompiledLogicalTensor],
) -> tuple[CompiledLogicalTensor, ...]:
    local_operators = tuple(
        operator for key, operator in operators.items() if key.spmd_id == spmd_id
    )
    pending = {
        logical_tensor_id
        for operator in local_operators
        for logical_tensor_id in operator.output_uuids
    }
    for operator in local_operators:
        for sharding in (
            *operator.input_sharding.values(),
            *operator.output_sharding.values(),
        ):
            routing = sharding.routing
            if isinstance(routing, ReferentialRouting):
                if routing.logical_tensor_id is None:
                    raise ValueError(
                        f"Operator {operator.key!r} has unresolved referential "
                        f"sharding path {routing.path!r}."
                    )
                pending.add(routing.logical_tensor_id)
    for dependency in dependencies:
        if spmd_id not in {
            dependency.spec.source.spmd_id,
            dependency.spec.target.spmd_id,
        }:
            continue
        pending.update(transfer.logical_tensor_id for transfer in dependency.transfers)

    projected: dict[int, CompiledLogicalTensor] = {}
    while pending:
        logical_tensor_id = pending.pop()
        if logical_tensor_id in projected:
            continue
        try:
            logical_tensor = logical_tensors[logical_tensor_id]
        except KeyError as exc:
            raise ValueError(
                f"SPMD {spmd_id!r} references logical tensor {logical_tensor_id}, "
                "which has no canonical CompiledGraph definition."
            ) from exc
        projected[logical_tensor_id] = logical_tensor
        producer_sharding = logical_tensor.producer_sharding
        if producer_sharding is None:
            continue
        routing = producer_sharding.routing
        if not isinstance(routing, ReferentialRouting):
            continue
        if routing.logical_tensor_id is None:
            raise ValueError(
                f"Logical tensor {logical_tensor.name} has unresolved referential "
                f"sharding path {routing.path!r}."
            )
        pending.add(routing.logical_tensor_id)
    return tuple(
        projected[logical_tensor_id] for logical_tensor_id in sorted(projected)
    )
