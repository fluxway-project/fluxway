"""Graph compiler and referential sharding resolver."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from itertools import pairwise
from graphlib import CycleError, TopologicalSorter
from hashlib import sha256
from typing import Literal
from uuid import uuid4
import warnings

from fluxway.common.coherence.types import TensorAccessIntent
from fluxway.common.core.frozen_mapping import freeze_mapping
from fluxway.common.graph.canonical_lanes import (
    apply_canonical_lane_presets,
)
from fluxway.common.graph.receipt_completion import bind_receipt_completions
from fluxway.common.graph.diagnostics import diagnose_compiled_spmds
from fluxway.common.graph.execution_layout import compile_execution_layout
from fluxway.common.graph.ir import (
    CompiledDependency,
    CompiledGraph,
    CompiledLogicalTensor,
    CompiledOperator,
    CompiledSPMDDeclaration,
    CompiledTensorTransfer,
    DependencyKey,
    DependencySpec,
    OperatorKey,
    OperatorPort,
    PortSlot,
    SPMDGraphSpec,
    SPMDGraphView,
    TensorTransfer,
    _CompiledOperatorFacts,
    _index_logical_tensors,
    _LogicalTensorProducer,
    _project_logical_tensors,
    _tensor_transfer_key,
)
from fluxway.common.graph.policy import (
    ArgumentType,
    AsyncPolicy,
    GraphExecutionMode,
    PeriodicInputBarrierConfig,
    SchedulePolicy,
)
from fluxway.common.graph.schedule_semantics import compile_phase_schedule
from fluxway.common.graph.spec import OperatorSpec
from fluxway.common.tensor.sharding import ReferentialRouting, ShardingSpec


class _ShardingReferenceResolver:
    __slots__ = ("_operators", "_producers", "_resolved", "_resolved_targets")

    def __init__(
        self,
        operators: Mapping[OperatorKey, _CompiledOperatorFacts],
    ) -> None:
        producers: dict[int, _LogicalTensorProducer] = {}
        for operator in operators.values():
            output_names = operator.get_arguments(
                is_output=True,
                arg_type=ArgumentType.DATA,
            )
            if len(output_names) != len(operator.output_uuids):
                raise ValueError(
                    f"Operator {operator.key!r} output names and logical TUUIDs "
                    "differ in length."
                )
            for port, logical_tensor_id in zip(
                output_names,
                operator.output_uuids,
                strict=True,
            ):
                if logical_tensor_id in producers:
                    raise ValueError(
                        f"Operators {producers[logical_tensor_id].name} and "
                        f"{operator.key.spmd_id}.{operator.key.op_id}:{port} share "
                        f"logical TUUID {logical_tensor_id}."
                    )
                producers[logical_tensor_id] = _LogicalTensorProducer(
                    operator=operator.key,
                    port=port,
                    sharding=operator.output_sharding.get(port),
                )
        self._operators = operators
        self._producers = producers
        self._resolved: dict[int, ShardingSpec] = {}
        self._resolved_targets: dict[tuple[OperatorKey, str], ShardingSpec] = {}

    def compile_logical_tensors(self) -> tuple[CompiledLogicalTensor, ...]:
        return tuple(
            CompiledLogicalTensor(
                logical_tensor_id=logical_tensor_id,
                producer=producer.operator,
                producer_port=producer.port,
                producer_sharding=producer.sharding,
                effective_sharding=(
                    None
                    if producer.sharding is None
                    else self.resolve_producer(logical_tensor_id)
                ),
            )
            for logical_tensor_id, producer in sorted(self._producers.items())
        )

    def resolve_producer(self, logical_tensor_id: int) -> ShardingSpec:
        producer = self._require_producer(logical_tensor_id, requested_by=None)
        return self._resolve_tuuid(
            logical_tensor_id,
            requested_by=producer.name,
            trace=(),
        )

    def resolve_target(
        self,
        *,
        operator: OperatorKey,
        port: str,
    ) -> ShardingSpec:
        endpoint = (operator, port)
        cached = self._resolved_targets.get(endpoint)
        if cached is not None:
            return cached
        compiled_operator = self._operators[operator]
        try:
            sharding = compiled_operator.input_sharding[port]
        except KeyError as exc:
            raise ValueError(
                f"Target port {operator.spmd_id}.{operator.op_id}:{port} has no "
                "input sharding."
            ) from exc
        if not isinstance(sharding.routing, ReferentialRouting):
            self._resolved_targets[endpoint] = sharding
            return sharding
        resolved = self._resolve_target_reference(
            operator=operator,
            port=port,
            requested_by=f"{operator.spmd_id}.{operator.op_id}:{port}",
            trace=(),
        )
        self._resolved_targets[endpoint] = resolved
        return resolved

    def _resolve_target_reference(
        self,
        *,
        operator: OperatorKey,
        port: str,
        requested_by: str,
        trace: tuple[tuple[OperatorKey, str], ...],
    ) -> ShardingSpec:
        endpoint = (operator, port)
        if endpoint in trace:
            cycle_start = trace.index(endpoint)
            cycle = (*trace[cycle_start:], endpoint)
            names = " -> ".join(
                f"{key.spmd_id}.{key.op_id}:{name}" for key, name in cycle
            )
            raise ValueError(
                f"Referential sharding cycle while resolving {requested_by}: {names}."
            )
        cached = self._resolved_targets.get(endpoint)
        if cached is not None:
            return cached
        compiled_operator = self._operators[operator]
        try:
            sharding = compiled_operator.input_sharding[port]
        except KeyError as exc:
            raise ValueError(
                f"Referential sharding for {requested_by} resolves to target port "
                f"{operator.spmd_id}.{operator.op_id}:{port}, which has no input "
                "sharding."
            ) from exc
        routing = sharding.routing
        if not isinstance(routing, ReferentialRouting):
            self._resolved_targets[endpoint] = sharding
            return sharding
        self._validate_dimension_map(routing, requested_by=requested_by)
        if "." not in routing.path:
            raise ValueError(
                f"Referential target sharding for {requested_by} requires an "
                f"'<operator>.<input>' path, got {routing.path!r}."
            )
        referenced_op, referenced_port = routing.path.split(".", 1)
        if referenced_op == operator.op_id:
            resolved = self._resolve_target_reference(
                operator=operator,
                port=referenced_port,
                requested_by=requested_by,
                trace=(*trace, endpoint),
            )
        else:
            reference_tuuid = routing.logical_tensor_id
            if reference_tuuid is None:
                raise ValueError(
                    f"Referential sharding for {requested_by} has unresolved path "
                    f"{routing.path!r}."
                )
            resolved = self._resolve_tuuid(
                reference_tuuid,
                requested_by=requested_by,
                trace=(),
            )
        self._resolved_targets[endpoint] = resolved
        return resolved

    def _resolve_tuuid(
        self,
        logical_tensor_id: int,
        *,
        requested_by: str,
        trace: tuple[int, ...],
    ) -> ShardingSpec:
        if logical_tensor_id in trace:
            cycle_start = trace.index(logical_tensor_id)
            cycle = (*trace[cycle_start:], logical_tensor_id)
            names = " -> ".join(
                self._require_producer(item, requested_by=requested_by).name
                for item in cycle
            )
            raise ValueError(
                f"Referential sharding cycle while resolving {requested_by}: {names}."
            )
        cached = self._resolved.get(logical_tensor_id)
        if cached is not None:
            return cached
        producer = self._require_producer(logical_tensor_id, requested_by=requested_by)
        sharding = producer.sharding
        if sharding is None:
            raise ValueError(
                f"Referential sharding for {requested_by} resolves to "
                f"{producer.name}, which has no output sharding."
            )
        if isinstance(sharding.routing, ReferentialRouting):
            self._validate_dimension_map(
                sharding.routing,
                requested_by=producer.name,
            )
            reference_tuuid = sharding.routing.logical_tensor_id
            if reference_tuuid is None:
                raise ValueError(
                    f"Referential sharding for {producer.name} has unresolved path "
                    f"{sharding.routing.path!r}."
                )
            sharding = self._resolve_tuuid(
                reference_tuuid,
                requested_by=(
                    f"{producer.name} through reference {sharding.routing.path!r}"
                ),
                trace=(*trace, logical_tensor_id),
            )
        self._resolved[logical_tensor_id] = sharding
        return sharding

    @staticmethod
    def _validate_dimension_map(
        routing: ReferentialRouting,
        *,
        requested_by: str,
    ) -> None:
        if routing.dim_map != {0: 0}:
            raise ValueError(
                f"Referential sharding for {requested_by} uses unsupported dimension "
                f"map {routing.dim_map!r}; only identity mapping {{0: 0}} is "
                "currently executable."
            )

    def _require_producer(
        self,
        logical_tensor_id: int,
        *,
        requested_by: str | None,
    ) -> _LogicalTensorProducer:
        try:
            return self._producers[logical_tensor_id]
        except KeyError as exc:
            context = f" for {requested_by}" if requested_by is not None else ""
            raise ValueError(
                f"Referential sharding{context} resolves to logical TUUID {logical_tensor_id}, "
                "which has no producer port."
            ) from exc


class GraphCompiler:
    """Compile an initial graph and append-only graph generations.

    A compiler instance owns wire identities for one worker lifetime. Existing
    dependency, transfer, and logical tensor identities are never reused.
    """

    def __init__(self, *, graph_id: str | None = None) -> None:
        self._graph_id = graph_id or uuid4().hex
        self._generation = -1
        self._known_name: str | None = None
        self._known_execution_mode: GraphExecutionMode | None = None
        self._known_declarations: dict[str, CompiledSPMDDeclaration] = {}
        self._known_operators: dict[OperatorKey, OperatorSpec] = {}
        self._known_dependencies: dict[DependencyKey, DependencySpec] = {}
        self._port_tuuids: dict[PortSlot, int] = {}
        self._dependency_codes: dict[DependencyKey, int] = {}
        self._transfer_codes: dict[
            tuple[DependencyKey, tuple[str, str, str, str]], int
        ] = {}

    @property
    def graph_id(self) -> str:
        return self._graph_id

    @property
    def generation(self) -> int:
        if self._generation < 0:
            raise RuntimeError("GraphCompiler has not compiled a graph.")
        return self._generation

    def compile(
        self,
        *,
        name: str,
        spmds: tuple[SPMDGraphSpec, ...],
        dependencies: tuple[DependencySpec, ...],
        canonical_lane_presets: bool = False,
        execution_mode: GraphExecutionMode = GraphExecutionMode.PIPELINED,
    ) -> CompiledGraph:
        if not isinstance(execution_mode, GraphExecutionMode):
            raise TypeError(
                "execution_mode must be a GraphExecutionMode, "
                f"got {type(execution_mode).__name__}."
            )
        if canonical_lane_presets:
            spmds = apply_canonical_lane_presets(spmds)
        # Validate SPMD uniqueness before STRICT_SYNC rewrites so duplicate IDs
        # report a clear error rather than colliding inside the topological map.
        spmd_by_id = _index_spmds(spmds)
        if execution_mode is GraphExecutionMode.STRICT_SYNC:
            spmds = _apply_strict_sync_execution_mode(spmds, dependencies)
            spmd_by_id = _index_spmds(spmds)
        declarations = _compile_spmd_declarations(spmd_by_id)
        specs_by_key = _index_operator_specs(spmds)
        self._validate_generation(
            name,
            declarations,
            specs_by_key,
            dependencies,
            execution_mode=execution_mode,
        )
        port_tuuids, output_uuids = _allocate_tuuids(
            specs_by_key,
            existing=self._port_tuuids,
        )
        ordered_dependencies = _validate_dependencies(
            dependencies,
            specs_by_key,
            port_tuuids,
        )
        output_state_names = _compile_output_state_names(
            specs_by_key,
            ordered_dependencies,
        )
        operator_facts = _compile_operator_facts(
            specs_by_key,
            port_tuuids,
            output_uuids,
            output_state_names,
        )
        sharding_resolver = _ShardingReferenceResolver(operator_facts)
        compiled_operators = _compile_operators(
            operator_facts,
            sharding_resolver,
            declarations,
        )
        dependency_codes = _allocate_dependency_codes(
            ordered_dependencies,
            existing=self._dependency_codes,
        )
        transfer_codes = _allocate_transfer_codes(
            ordered_dependencies,
            existing=self._transfer_codes,
        )
        compiled_dependencies = _compile_dependencies(
            ordered_dependencies,
            declarations,
            compiled_operators,
            port_tuuids,
            dependency_codes=dependency_codes,
            transfer_codes=transfer_codes,
        )
        logical_tensors = sharding_resolver.compile_logical_tensors()
        logical_tensors_by_tuuid = _index_logical_tensors(
            logical_tensors,
            owner="GraphCompiler",
        )
        graph_id = self._graph_id
        generation = self._generation + 1
        spmd_views = tuple(
            SPMDGraphView.create(
                graph_id=graph_id,
                generation=generation,
                name=name,
                declaration=declarations[spmd.spmd_id],
                operators=tuple(
                    compiled_operators[OperatorKey(spmd.spmd_id, op_id)]
                    for op_id in sorted(spmd.operators)
                ),
                logical_tensors=_project_logical_tensors(
                    spmd_id=spmd.spmd_id,
                    operators=compiled_operators,
                    dependencies=compiled_dependencies,
                    logical_tensors=logical_tensors_by_tuuid,
                ),
                incoming=tuple(
                    dependency
                    for dependency in compiled_dependencies
                    if dependency.spec.target.spmd_id == spmd.spmd_id
                ),
                outgoing=tuple(
                    dependency
                    for dependency in compiled_dependencies
                    if dependency.spec.source.spmd_id == spmd.spmd_id
                ),
            )
            for spmd in spmds
        )
        diagnostics = (
            ()
            if execution_mode is GraphExecutionMode.STRICT_SYNC
            else diagnose_compiled_spmds(spmd_views)
        )
        compiled_graph = CompiledGraph.create(
            graph_id=graph_id,
            generation=generation,
            name=name,
            logical_tensors=logical_tensors,
            spmds=spmd_views,
            dependencies=compiled_dependencies,
            diagnostics=diagnostics,
            execution_mode=execution_mode,
        )
        # Commit compiler state atomically only after diagnostics and IR creation succeed.
        self._known_name = name
        self._known_execution_mode = execution_mode
        self._known_declarations = dict(declarations)
        self._known_operators = dict(specs_by_key)
        self._known_dependencies = {
            dependency.key: dependency for dependency in ordered_dependencies
        }
        self._port_tuuids = dict(port_tuuids)
        self._dependency_codes = dict(dependency_codes)
        self._transfer_codes = dict(transfer_codes)
        self._generation = generation
        for diagnostic in diagnostics:
            warnings.warn(diagnostic.message, diagnostic.warning_cls, stacklevel=2)
        return compiled_graph

    def _validate_generation(
        self,
        name: str,
        declarations: Mapping[str, CompiledSPMDDeclaration],
        specs_by_key: Mapping[OperatorKey, OperatorSpec],
        dependencies: tuple[DependencySpec, ...],
        *,
        execution_mode: GraphExecutionMode,
    ) -> None:
        if self._generation < 0:
            return
        if name != self._known_name:
            raise ValueError(
                f"GraphCompiler graph name changed from {self._known_name!r} to {name!r}."
            )
        if execution_mode is not self._known_execution_mode:
            raise ValueError(
                "GraphCompiler cannot change execution_mode across generations: "
                f"{self._known_execution_mode!r} -> {execution_mode!r}."
            )
        for spmd_id, previous in self._known_declarations.items():
            current = declarations.get(spmd_id)
            if current is None:
                raise ValueError(f"GraphCompiler cannot remove SPMD {spmd_id!r}.")
            if not _same_spmd_declaration(current, previous):
                raise ValueError(
                    f"GraphCompiler cannot replace declaration for SPMD {spmd_id!r}."
                )
        for key, previous in self._known_operators.items():
            current = specs_by_key.get(key)
            if current is None or current != previous:
                raise ValueError(
                    f"GraphCompiler cannot replace operator {key!r} after install."
                )
        current_by_key = {dependency.key: dependency for dependency in dependencies}
        for key, previous in self._known_dependencies.items():
            current = current_by_key.get(key)
            if current is None:
                raise ValueError(
                    f"GraphCompiler cannot remove dependency {key!r} before drain."
                )
            if replace(current, transfers=()) != replace(previous, transfers=()):
                raise ValueError(
                    f"GraphCompiler cannot replace dependency metadata {key!r}."
                )
            previous_transfers = {
                _transfer_identity(key, transfer) for transfer in previous.transfers
            }
            current_transfers = {
                _transfer_identity(key, transfer) for transfer in current.transfers
            }
            if not previous_transfers.issubset(current_transfers):
                raise ValueError(
                    f"GraphCompiler cannot remove transfers from dependency {key!r}."
                )


def compile_graph(
    *,
    name: str,
    spmds: tuple[SPMDGraphSpec, ...],
    dependencies: tuple[DependencySpec, ...],
    canonical_lane_presets: bool = False,
    execution_mode: GraphExecutionMode = GraphExecutionMode.PIPELINED,
) -> CompiledGraph:
    return GraphCompiler().compile(
        name=name,
        spmds=spmds,
        dependencies=dependencies,
        canonical_lane_presets=canonical_lane_presets,
        execution_mode=execution_mode,
    )


def _apply_strict_sync_execution_mode(
    spmds: tuple[SPMDGraphSpec, ...],
    dependencies: tuple[DependencySpec, ...],
) -> tuple[SPMDGraphSpec, ...]:
    """Project one global topological order onto each worker.

    Every added same-step edge points forward in that order, including when
    a path leaves and re-enters an SPMD. A full barrier subsumes all positive
    step deltas. Only zero-delta constraints affect the order.
    """
    dag = TopologicalSorter()
    orders: dict[str, list[str]] = {}
    for spmd in spmds:
        sid = spmd.spmd_id
        for op_name, spec in spmd.operators.items():
            if (
                isinstance(spec.barrier_config, PeriodicInputBarrierConfig)
                and spec.barrier_config.n > 1
            ):
                raise ValueError(
                    f"STRICT_SYNC does not support PeriodicInputBarrierConfig(n={spec.barrier_config.n}) "
                    f"on {sid}.{op_name} (requires multiple upstream steps per single step)."
                )
        orders[sid] = []
        policies = {
            name: op.async_policy.schedule for name, op in spmd.operators.items()
        }
        for name in sorted(policies):
            dag.add(OperatorKey(sid, name))
        for before, after, delta in compile_phase_schedule(policies).relations:
            if delta == 0:
                dag.add(OperatorKey(sid, after), OperatorKey(sid, before))
    for dep in dependencies:
        dag.add(dep.target, dep.source)
    try:
        dag.prepare()
    except CycleError as exc:
        raise ValueError(
            f"STRICT_SYNC cyclic same-step dependencies: {exc.args[1]}"
        ) from exc
    while dag.is_active():
        ready = sorted(dag.get_ready())
        for key in ready:
            if key.spmd_id not in orders:
                raise ValueError(f"Unknown SPMD in STRICT_SYNC dependency: {key}")
            orders[key.spmd_id].append(key.op_id)
        dag.done(*ready)

    return tuple(_serialize_spmd(spmd, tuple(orders[spmd.spmd_id])) for spmd in spmds)


def _serialize_spmd(spmd: SPMDGraphSpec, order: tuple[str, ...]) -> SPMDGraphSpec:
    if len(order) != len(spmd.operators):
        raise ValueError(
            f"Unknown operator in STRICT_SYNC dependencies for {spmd.spmd_id!r}"
        )
    gates = tuple((a, b, 0) for a, b in pairwise(order))
    if gates:
        gates += ((order[-1], order[0], 1),)
    operators = {}
    for name in order:
        spec = spmd.operators[name]
        policy = spec.async_policy
        schedule = policy.schedule
        if gates:
            schedule = SchedulePolicy.phase_graph(
                phase=name,
                phase_order=order,
                dependencies=gates,
                lane=schedule.lane,
                lane_order=schedule.lane_ordering,
                lane_priorities=dict(schedule.lane_priorities),
                base_priority=schedule.base_priority,
            )
        else:
            schedule = SchedulePolicy.fifo(
                base_priority=schedule.base_priority,
                lane=schedule.lane,
                lane_order=schedule.lane_ordering,
                lane_priorities=dict(schedule.lane_priorities),
            )
        operators[name] = spec.updated(
            async_policy=AsyncPolicy.sync(schedule=schedule, state=policy.state)
        )
    return replace(spmd, operators=freeze_mapping(operators))


def _index_spmds(
    spmds: tuple[SPMDGraphSpec, ...],
) -> dict[str, SPMDGraphSpec]:
    indexed: dict[str, SPMDGraphSpec] = {}
    for spmd in spmds:
        if spmd.spmd_id in indexed:
            raise ValueError(f"Duplicate SPMD ID {spmd.spmd_id!r}.")
        indexed[spmd.spmd_id] = spmd
    return indexed


def _compile_spmd_declarations(
    spmds: Mapping[str, SPMDGraphSpec],
) -> dict[str, CompiledSPMDDeclaration]:
    return {
        spmd_id: CompiledSPMDDeclaration.from_spec(spmd)
        for spmd_id, spmd in spmds.items()
    }


def _same_spmd_declaration(
    left: CompiledSPMDDeclaration,
    right: CompiledSPMDDeclaration,
) -> bool:
    return (
        left.spmd_id == right.spmd_id
        and left.spmd_class is right.spmd_class
        and left.resource_profile == right.resource_profile
        and left.mesh.axis_names == right.mesh.axis_names
        and left.mesh.shape == right.mesh.shape
        and left.mesh.device_ids.tobytes() == right.mesh.device_ids.tobytes()
    )


def _index_operator_specs(
    spmds: tuple[SPMDGraphSpec, ...],
) -> dict[OperatorKey, OperatorSpec]:
    indexed: dict[OperatorKey, OperatorSpec] = {}
    for spmd in spmds:
        for op_id, spec in spmd.operators.items():
            if op_id != spec.name:
                raise ValueError(
                    f"SPMD {spmd.spmd_id!r} operator key {op_id!r} does not match "
                    f"OperatorSpec.name {spec.name!r}."
                )
            indexed[OperatorKey(spmd.spmd_id, op_id)] = spec
    return indexed


def _allocate_tuuids(
    specs_by_key: Mapping[OperatorKey, OperatorSpec],
    *,
    existing: Mapping[PortSlot, int] | None = None,
) -> tuple[dict[PortSlot, int], dict[OperatorKey, tuple[int, ...]]]:
    port_tuuids: dict[PortSlot, int] = dict(existing or {})
    output_uuids: dict[OperatorKey, tuple[int, ...]] = {}
    next_tuuid = max(port_tuuids.values(), default=0) + 1
    for key in sorted(specs_by_key):
        values = []
        for name in specs_by_key[key].get_arguments(True, ArgumentType.DATA):
            slot = (key.spmd_id, key.op_id, "out", name)
            if slot not in port_tuuids:
                port_tuuids[slot] = next_tuuid
                next_tuuid += 1
            values.append(port_tuuids[slot])
        output_uuids[key] = tuple(values)
    return port_tuuids, output_uuids


def _transfer_identity(
    dependency_key: DependencyKey,
    transfer: TensorTransfer,
) -> tuple[DependencyKey, tuple[str, str, str, str]]:
    return (
        dependency_key,
        _tensor_transfer_key(transfer),
    )


def _allocate_dependency_codes(
    dependencies: tuple[DependencySpec, ...],
    *,
    existing: Mapping[DependencyKey, int] | None = None,
) -> dict[DependencyKey, int]:
    codes = dict(existing or {})
    next_code = max(codes.values(), default=0) + 1
    for dependency in dependencies:
        if dependency.key not in codes:
            codes[dependency.key] = next_code
            next_code += 1
    return codes


def _allocate_transfer_codes(
    dependencies: tuple[DependencySpec, ...],
    *,
    existing: Mapping[tuple[DependencyKey, tuple[str, str, str, str]], int]
    | None = None,
) -> dict[tuple[DependencyKey, tuple[str, str, str, str]], int]:
    codes = dict(existing or {})
    next_code = max(codes.values(), default=0) + 1
    for dependency in dependencies:
        for transfer in sorted(dependency.transfers, key=_tensor_transfer_key):
            identity = _transfer_identity(dependency.key, transfer)
            if identity not in codes:
                codes[identity] = next_code
                next_code += 1
    return codes


def _validate_dependencies(
    dependencies: tuple[DependencySpec, ...],
    specs_by_key: Mapping[OperatorKey, OperatorSpec],
    port_tuuids: dict[PortSlot, int],
) -> tuple[DependencySpec, ...]:
    dependencies_by_key: dict[DependencyKey, DependencySpec] = {}
    for dependency in dependencies:
        if dependency.key in dependencies_by_key:
            raise ValueError(f"Duplicate dependency {dependency.key!r}.")
        source = specs_by_key.get(dependency.source)
        if source is None:
            raise ValueError(
                f"Dependency references unknown source operator {dependency.source!r}."
            )
        target = specs_by_key.get(dependency.target)
        if target is None:
            raise ValueError(
                f"Dependency references unknown target operator {dependency.target!r}."
            )
        for transfer in dependency.transfers:
            _validate_port(dependency, transfer.source, source, output=True)
            _validate_port(dependency, transfer.target, target, output=False)
            intent = target.tensor_access[transfer.target.name]
            if intent is TensorAccessIntent.DONATE and not dependency.local_only:
                raise ValueError(
                    f"DONATE input port {dependency.target.spmd_id}."
                    f"{dependency.target.op_id}.{transfer.target.name} requires "
                    "a local_only dependency."
                )
            source_slot: PortSlot = (
                dependency.source.spmd_id,
                dependency.source.op_id,
                "out",
                transfer.source.name,
            )
            logical_tensor_id = port_tuuids[source_slot]
            target_slot: PortSlot = (
                dependency.target.spmd_id,
                dependency.target.op_id,
                "in",
                transfer.target.name,
            )
            existing = port_tuuids.get(target_slot)
            if existing is not None and existing != logical_tensor_id:
                raise ValueError(
                    f"Input port {target_slot!r} is bound to TUUID {existing}, "
                    f"not producer TUUID {logical_tensor_id}."
                )
            port_tuuids[target_slot] = logical_tensor_id
        dependencies_by_key[dependency.key] = dependency
    for dependency in dependencies_by_key.values():
        symmetric_key = dependency.symmetric_to
        if symmetric_key is None:
            continue
        symmetric = dependencies_by_key.get(symmetric_key)
        if symmetric is None:
            raise ValueError(
                f"Dependency {dependency.key!r} references unknown symmetric "
                f"dependency {symmetric_key!r}."
            )
        if symmetric.symmetric_to != dependency.key:
            raise ValueError(
                f"Symmetric dependencies {dependency.key!r} and "
                f"{symmetric_key!r} must reference each other."
            )
    return tuple(dependencies_by_key[key] for key in sorted(dependencies_by_key))


def _validate_port(
    dependency: DependencySpec,
    port: OperatorPort,
    operator: OperatorSpec,
    *,
    output: bool,
) -> None:
    arguments = operator.get_arguments(output, ArgumentType(port.kind))
    if port.name not in arguments:
        direction = "source" if output else "target"
        raise ValueError(
            f"Dependency {dependency.key!r} references unknown {direction} "
            f"{port.kind} port {port.name!r}."
        )


def _compile_output_state_names(
    specs_by_key: Mapping[OperatorKey, OperatorSpec],
    dependencies: tuple[DependencySpec, ...],
) -> dict[OperatorKey, tuple[str, ...]]:
    output_states = {
        key: tuple(spec.get_arguments(True, ArgumentType.CONTROL))
        for key, spec in specs_by_key.items()
    }
    for dependency in dependencies:
        source = specs_by_key[dependency.source]
        target = specs_by_key[dependency.target]
        required = tuple(target.get_arguments(False, ArgumentType.CONTROL))
        current = output_states[dependency.source]
        if current:
            if set(current) != set(required):
                raise ValueError(
                    f"State names mismatch in dependency {dependency.key!r}: "
                    f"source={sorted(current)}, target={sorted(required)}."
                )
            continue
        if not required:
            continue
        if source.owner is None:
            raise ValueError(
                f"Operator {dependency.source!r} requires an owner class to infer "
                "state outputs."
            )
        from fluxway.common.core.tree import infer_fluxway_output_fields

        output_fields = set(
            infer_fluxway_output_fields(source.owner, source.method_name)
        )
        missing = set(required) - output_fields
        if missing:
            raise ValueError(
                f"State coverage mismatch in dependency {dependency.key!r}: "
                f"missing output fields {sorted(missing)}."
            )
        output_states[dependency.source] = required
    return output_states


def _compile_operator_facts(
    specs_by_key: Mapping[OperatorKey, OperatorSpec],
    port_tuuids: Mapping[PortSlot, int],
    output_uuids: Mapping[OperatorKey, tuple[int, ...]],
    output_state_names: Mapping[OperatorKey, tuple[str, ...]],
) -> dict[OperatorKey, _CompiledOperatorFacts]:
    compiled = {}
    known_operators = frozenset(specs_by_key)
    for key, spec in specs_by_key.items():

        def input_resolver(path: str, operator: OperatorKey = key) -> int | None:
            return _resolve_port_tuuid(
                path,
                operator,
                "in",
                port_tuuids,
                known_operators,
            )

        def output_resolver(path: str, operator: OperatorKey = key) -> int | None:
            return _resolve_port_tuuid(
                path,
                operator,
                "out",
                port_tuuids,
                known_operators,
            )

        input_sharding = {
            name: sharding.resolved(input_resolver)
            for name, sharding in spec.input_sharding.items()
        }
        output_sharding = {
            name: sharding.resolved(output_resolver)
            for name, sharding in spec.output_sharding.items()
        }
        output_arguments = dict(spec.output_arguments)
        if output_state_names[key]:
            output_arguments[ArgumentType.CONTROL.value] = output_state_names[key]
        compiled[key] = _CompiledOperatorFacts(
            key=key,
            spec=spec,
            input_sharding=freeze_mapping(input_sharding),
            output_sharding=freeze_mapping(output_sharding),
            output_uuids=output_uuids[key],
            output_state_names=output_state_names[key],
            function_id=_function_id(spec),
            input_signature_id=_signature_id(spec.input_arguments),
            output_signature_id=_signature_id(output_arguments),
        )
    return compiled


def _compile_operators(
    operator_facts: Mapping[OperatorKey, _CompiledOperatorFacts],
    sharding_resolver: _ShardingReferenceResolver,
    declarations: Mapping[str, CompiledSPMDDeclaration],
) -> dict[OperatorKey, CompiledOperator]:
    return {
        key: CompiledOperator.create(
            key=facts.key,
            spec=facts.spec,
            input_sharding=facts.input_sharding,
            output_sharding=facts.output_sharding,
            output_uuids=facts.output_uuids,
            output_state_names=facts.output_state_names,
            function_id=facts.function_id,
            input_signature_id=facts.input_signature_id,
            output_signature_id=facts.output_signature_id,
            effective_input_sharding={
                port: sharding_resolver.resolve_target(operator=key, port=port)
                for port in facts.input_sharding
            },
            execution_layout=compile_execution_layout(
                declarations[key.spmd_id].mesh,
                unit_size=facts.spec.interleave_unit_size
                if facts.spec.is_interleaved
                else None,
                groups=facts.spec.execution_groups,
            ),
        )
        for key, facts in operator_facts.items()
    }


def _resolve_port_tuuid(
    path: str,
    operator: OperatorKey,
    primary_direction: Literal["in", "out"],
    port_tuuids: Mapping[PortSlot, int],
    known_operators: frozenset[OperatorKey],
) -> int | None:
    target_operator = operator
    field_name = path
    if "." in path:
        candidate_op, candidate_field = path.split(".", 1)
        candidate_key = OperatorKey(operator.spmd_id, candidate_op)
        if candidate_key in known_operators:
            target_operator = candidate_key
            field_name = candidate_field
    other_direction: Literal["in", "out"] = "out" if primary_direction == "in" else "in"
    candidate_slots: tuple[PortSlot, PortSlot] = (
        (
            target_operator.spmd_id,
            target_operator.op_id,
            primary_direction,
            field_name,
        ),
        (
            target_operator.spmd_id,
            target_operator.op_id,
            other_direction,
            field_name,
        ),
    )
    matches = {port_tuuids[slot] for slot in candidate_slots if slot in port_tuuids}
    if len(matches) > 1:
        raise ValueError(
            f"Referential path {path!r} is ambiguous for operator {operator!r}."
        )
    return next(iter(matches), None)


def _compile_dependencies(
    dependencies: tuple[DependencySpec, ...],
    declarations: Mapping[str, CompiledSPMDDeclaration],
    operators: Mapping[OperatorKey, CompiledOperator],
    port_tuuids: Mapping[PortSlot, int],
    *,
    dependency_codes: Mapping[DependencyKey, int],
    transfer_codes: Mapping[tuple[DependencyKey, tuple[str, str, str, str]], int],
) -> tuple[CompiledDependency, ...]:
    compiled = []
    for dependency in dependencies:
        code = dependency_codes[dependency.key]
        source = operators[dependency.source]
        target = operators[dependency.target]
        transfers = []
        for transfer in sorted(dependency.transfers, key=_tensor_transfer_key):
            transfers.append(
                _compile_transfer(
                    dependency,
                    transfer,
                    source,
                    target,
                    port_tuuids,
                    dependency_code=code,
                    transfer_code=transfer_codes[
                        _transfer_identity(dependency.key, transfer)
                    ],
                )
            )
        source_spmd = declarations[dependency.source.spmd_id]
        target_spmd = declarations[dependency.target.spmd_id]
        compiled.append(
            CompiledDependency.create(
                code=code,
                spec=dependency,
                source_operator=source,
                target_operator=target,
                transfers=tuple(transfers),
                source_world_size=source_spmd.world_size,
                target_world_size=target_spmd.world_size,
                source_mesh=source_spmd.mesh,
                target_mesh=target_spmd.mesh,
            )
        )
    return bind_receipt_completions(compiled)


def _compile_transfer(
    dependency: DependencySpec,
    transfer: TensorTransfer,
    source: CompiledOperator,
    target: CompiledOperator,
    port_tuuids: Mapping[PortSlot, int],
    *,
    dependency_code: int,
    transfer_code: int,
) -> CompiledTensorTransfer:
    logical_tensor_id = port_tuuids[
        (
            dependency.source.spmd_id,
            dependency.source.op_id,
            "out",
            transfer.source.name,
        )
    ]
    try:
        source_sharding = source.output_sharding[transfer.source.name]
    except KeyError as exc:
        raise ValueError(
            f"Dependency {dependency.key!r} source port {transfer.source.name!r} "
            "has no output sharding."
        ) from exc
    try:
        target_sharding = target.input_sharding[transfer.target.name]
    except KeyError as exc:
        raise ValueError(
            f"Dependency {dependency.key!r} target port {transfer.target.name!r} "
            "has no input sharding."
        ) from exc
    return CompiledTensorTransfer(
        spec=transfer,
        transfer_code=transfer_code,
        dependency_code=dependency_code,
        logical_tensor_id=logical_tensor_id,
        source_sharding=source_sharding,
        target_sharding=target_sharding,
    )


def _function_id(spec: OperatorSpec) -> str:
    owner = spec.owner
    if owner is None:
        return spec.method_name
    return f"{owner.__module__}.{owner.__qualname__}.{spec.method_name}"


def _signature_id(arguments: Mapping[str, tuple[str, ...]]) -> str:
    canonical = tuple((kind, tuple(names)) for kind, names in sorted(arguments.items()))
    return sha256(repr(canonical).encode("utf-8")).hexdigest()
