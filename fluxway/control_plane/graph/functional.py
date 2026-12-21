from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextvars import Token
from typing import Any

from fluxway.common.graph.context import (
    get_current_functional_graph,
    reset_current_functional_graph,
    set_current_functional_graph,
)
from fluxway.common.graph.policy import ArgumentType, GraphExecutionMode
from fluxway.common.graph.transfer import UnitRouting
from fluxway.common.types import Graph
from fluxway.control_plane.graph.builder import GraphBuilder


class OpHandle:
    """
    Handle representing the output of an SPMD operator in the computational graph.

    Used to track dependencies between operators across (or within) SPMD nodes.
    An OpHandle is purely a placeholder for routing purposes during the graph
    compilation phase; it contains no actual tensor data.
    """

    def __init__(
        self,
        node_id: str,
        op_name: str,
        graph: FunctionalGraph,
        output_name: str | None = None,
    ):
        self.node_id = node_id
        self.op_name = op_name
        self._graph = graph
        self.output_name = output_name

    def __getattr__(self, name: str) -> OpHandle:
        """Allows selecting a specific output field, e.g. h_proc.unique_ids1"""
        if name.startswith("_"):
            raise AttributeError(name)
        return OpHandle(
            self.node_id,
            self.op_name,
            self._graph,
            output_name=name,
        )

    def __repr__(self):
        res = f"OpHandle({self.node_id}.{self.op_name})"
        if self.output_name:
            res += f".{self.output_name}"
        return res


class NodeProxy:
    """
    Proxy object representing an SPMD node in the functional graph API.

    Any attribute access on this proxy returns a callable that, when invoked
    with OpHandles, registers a dependency edge in the underlying Graph GraphBuilder.
    """

    def __init__(self, node_id: str, graph: FunctionalGraph):
        self.node_id = node_id
        self._graph = graph

    @property
    def spmd_id(self) -> str:
        return self.node_id

    @property
    def spmd_class(self) -> type:
        return self._graph._builder._nodes[self.node_id].spmd_class

    def _infer_source_output(self, in_handle: OpHandle) -> str | None:
        if in_handle.output_name is not None:
            return in_handle.output_name
        src_node = self._graph._builder._nodes.get(in_handle.node_id)
        if src_node is None:
            return None
        src_meta = src_node.spmd_config.operator_specs.get(in_handle.op_name)
        if src_meta is None:
            return None
        src_output_names = src_meta.get_arguments(
            is_output=True, arg_type=ArgumentType.DATA
        )
        if len(src_output_names) == 1:
            return src_output_names[0]
        return None

    def __getattr__(self, op_name: str) -> Callable[..., OpHandle]:
        """
        Intercepts method calls to dynamically construct graph edges.
        """
        if op_name.startswith("_"):
            raise AttributeError(op_name)

        def _call_op(
            *args: OpHandle,
            condition_fn: Callable[..., bool | Awaitable[bool]] | None = None,
            local: bool = False,
            unit_routing: UnitRouting | None = None,
            **kwargs: OpHandle,
        ) -> OpHandle:
            # Fetch target arguments to map positional args
            target_node = self._graph._builder._nodes.get(self.node_id)
            all_target_args: list[str] = []
            if target_node:
                target_meta = target_node.spmd_config.operator_specs.get(op_name)
                if target_meta:
                    data_args = target_meta.get_arguments(
                        is_output=False, arg_type=ArgumentType.DATA
                    )
                    control_args = target_meta.get_arguments(
                        is_output=False, arg_type=ArgumentType.CONTROL
                    )
                    all_target_args = data_args + control_args

            # Register edges for positional arguments
            for i, in_handle in enumerate(args):
                if not isinstance(in_handle, OpHandle):
                    raise TypeError(
                        f"Inputs must be OpHandle instances. Got {type(in_handle)} "
                        f"for arg to {self.node_id}.{op_name}"
                    )

                inferred_source_output = self._infer_source_output(in_handle)

                # Map positional target arguments, but if the user passed a single
                # handle for an operator with multiple inputs, treat it as a bundle (intersection).
                if (
                    len(args) == 1
                    and len(all_target_args) > 1
                    and inferred_source_output is None
                ):
                    target_input = None
                else:
                    target_input = (
                        all_target_args[i] if i < len(all_target_args) else None
                    )

                self._graph._builder.add_func_edge(
                    source_node=in_handle.node_id,
                    source_op=in_handle.op_name,
                    target_node=self.node_id,
                    target_op=op_name,
                    condition_fn=condition_fn,
                    source_output=inferred_source_output,
                    target_input=target_input,
                    local_only=local,
                    unit_routing=unit_routing,
                )

            # Register edges for keyword arguments (with explicit target mapping)
            for target_arg, in_handle in kwargs.items():
                if not isinstance(in_handle, OpHandle):
                    raise TypeError(
                        f"Keyword inputs must be OpHandle instances. Got {type(in_handle)} "
                        f"for {target_arg!r} on {self.node_id}.{op_name}"
                    )

                inferred_source_output = self._infer_source_output(in_handle)

                self._graph._builder.add_func_edge(
                    source_node=in_handle.node_id,
                    source_op=in_handle.op_name,
                    target_node=self.node_id,
                    target_op=op_name,
                    condition_fn=condition_fn,
                    source_output=inferred_source_output,
                    target_input=target_arg,
                    local_only=local,
                    unit_routing=unit_routing,
                )

            return OpHandle(self.node_id, op_name, self._graph)

        return _call_op


class FunctionalGraph:
    """
    Keras-style functional API for constructing Fluxway's MPMD asynchronous execution graphs.

    This abstracts away the manual `builder.add_func_edge` calls, allowing users
    to define complex multi-stage asynchronous data flows simply by "calling"
    operators on node proxies and passing the resulting handles.

    Example:
        with FunctionalGraph("RL_Task") as graph:
            env = EnvSPMD(name="Env", mesh=mesh0)
            actor = ActorSPMD(name="Actor", mesh=mesh1)

            h_obs = env.step()
            h_action = actor.rollout(h_obs)

            h_reward = env.compute_reward(h_action)
            h_train = actor.train_step(h_reward)

            task_graph = graph.build()
    """

    def __init__(self, name: str = "functional_graph"):
        self._builder = GraphBuilder()
        self.name = name
        self._tokens: list[Token] = []

    @classmethod
    def current(cls) -> FunctionalGraph | None:
        return get_current_functional_graph()

    def __enter__(self):
        self._tokens.append(set_current_functional_graph(self))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        reset_current_functional_graph(self._tokens.pop())

    def node(
        self, name: str, spmd_class: type, description: str = "", *args, **kwargs
    ) -> NodeProxy:
        """
        Registers an SPMD node and returns a proxy for functional graph construction.

        Args:
            name: Unique identifier for the node.
            spmd_class: The SPMDWorker subclass to instantiate.
            description: Human-readable description of the node.
            *args, **kwargs: Additional arguments passed to builder.add_node (e.g., mesh).

        Returns:
            A NodeProxy object representing this SPMD.
        """
        self._builder.add_node(name, spmd_class, description, *args, **kwargs)
        return NodeProxy(name, self)

    def reader(
        self,
        name: str,
        reader_class: type,
        mesh_axis_names: tuple | None = None,
        mesh_shape: tuple | None = None,
        num_workers: int = 1,
        resource_profile: Any | None = None,
        description: str = "",
        **reader_kwargs: Any,
    ) -> NodeProxy:
        """
        Add a Reader node and return its proxy.

        Args:
            name: Unique identifier for the reader node.
            reader_class: The SPMD reader class (must subclass GrainReader with @spmd).
            mesh_axis_names: Axis names for the execution mesh.
            mesh_shape: Shape of the execution mesh.
            num_workers: Number of workers when no explicit mesh is given.
            resource_profile: Optional ResourceProfile override.
            description: Human-readable description.
            **reader_kwargs: Additional static args (data_source, shuffle, etc.)
                             forwarded to the reader via static_args at runtime.
        """
        self._builder.add_reader(
            name=name,
            reader_class=reader_class,
            mesh_axis_names=mesh_axis_names,
            mesh_shape=mesh_shape,
            num_workers=num_workers,
            resource_profile=resource_profile,
            description=description,
            **reader_kwargs,
        )
        return NodeProxy(name, self)

    def add_dependency(
        self,
        source: OpHandle,
        target: OpHandle,
        *,
        condition_fn: Callable[..., bool | Awaitable[bool]] | None = None,
        local: bool = False,
    ) -> OpHandle:
        if not isinstance(source, OpHandle) or not isinstance(target, OpHandle):
            raise TypeError("add_dependency requires source and target OpHandle values")
        if source._graph is not self or target._graph is not self:
            raise ValueError(
                "add_dependency handles must belong to this FunctionalGraph"
            )
        self._builder.add_func_edge(
            source_node=source.node_id,
            source_op=source.op_name,
            target_node=target.node_id,
            target_op=target.op_name,
            tensor_map={},
            condition_fn=condition_fn,
            local_only=local,
        )
        return target

    def build(
        self,
        graph_name: str | None = None,
        *,
        execution_mode: GraphExecutionMode = GraphExecutionMode.PIPELINED,
    ) -> Graph:
        return self._builder.build(
            name=graph_name or self.name,
            execution_mode=execution_mode,
        )
