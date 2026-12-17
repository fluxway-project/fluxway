"""Decorators for Fluxway framework (@operator, @data_type, @spmd, @spmd_source)."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable, Mapping
from typing import Annotated, Any, TypeVar, Union, cast, get_type_hints

from fluxway.common.core.tree import _is_fluxway_data_type, tree_flatten_type
from fluxway.common.graph.config import SPMDConfig
from fluxway.common.runtime.transport import (
    DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
    DEFAULT_TRANSPORT_TYPE,
    validate_ray_object_store_threshold_bytes,
)
from fluxway.common.runtime.worker_env import WorkerEnvMode, coerce_worker_env_mode
from fluxway.common.graph.context import (
    _STATIC_CONTEXT_ATTR_NAMES,
    _inject_context_properties,
    _is_worker_process_required,
    get_current_context,
    get_eager_operator_observer,
    operator_initialization_arguments,
    requires_worker_process as requires_worker_process,
)

logger = logging.getLogger(__name__)


def _unwrap_union_type(tp: Any) -> Any:
    import types as _types

    origin = getattr(tp, "__origin__", None)
    if origin is Union or isinstance(tp, _types.UnionType):
        for arg in getattr(tp, "__args__", []):
            if arg is not type(None) and _is_fluxway_data_type(arg):
                return arg
    return tp


def _get_fluxway_streams(tp: Any, prefix: str = "") -> tuple[list[str], list[str]]:
    from fluxway.common.core.markers import ControlFlow

    if not _is_fluxway_data_type(tp):
        return [], []
    try:
        hints = get_type_hints(_unwrap_union_type(tp), include_extras=True)
    except Exception:
        return [], []

    data_fields: list[str] = []
    control_fields: list[str] = []
    for name, hint in hints.items():
        if name.startswith("_"):
            continue
        full_name = f"{prefix}.{name}" if prefix else name
        is_control = hasattr(hint, "__metadata__") and any(
            m is ControlFlow for m in hint.__metadata__
        )
        if _is_fluxway_data_type(hint):
            d, c = _get_fluxway_streams(hint, prefix=full_name)
            data_fields.extend(d)
            control_fields.extend(c)
        elif is_control:
            control_fields.append(full_name)
        else:
            data_fields.append(full_name)
    return data_fields, control_fields


def _build_hierarchical_map(
    tp: Any, prefix: str = "", include_root: bool = False
) -> dict[str, list[str]]:
    from fluxway.common.core.markers import ControlFlow

    if not _is_fluxway_data_type(tp):
        return {}
    try:
        hints = get_type_hints(_unwrap_union_type(tp), include_extras=True)
    except Exception:
        return {}

    mapping: dict[str, list[str]] = {}
    all_primitive_fields: list[str] = []
    for name, hint in hints.items():
        if name.startswith("_"):
            continue
        full_name = f"{prefix}.{name}" if prefix else name
        is_control = hasattr(hint, "__metadata__") and any(
            m is ControlFlow for m in hint.__metadata__
        )
        if _is_fluxway_data_type(hint):
            sub_map = _build_hierarchical_map(hint, prefix=full_name, include_root=True)
            mapping.update(sub_map)
            all_primitive_fields.extend(sub_map.get(full_name, []))
        elif not is_control:
            mapping[full_name] = [full_name]
            all_primitive_fields.append(full_name)

    if include_root and prefix:
        mapping[prefix] = all_primitive_fields
    return mapping


def _validate_unique(lst: list, context: str) -> list:
    seen: set = set()
    for x in lst:
        if x in seen:
            raise ValueError(
                f"Fluxway Operator Error: Duplicate argument '{x}' in {context}.\n"
                f"Fix: Remove the duplicate entry from your @operator configuration."
            )
        seen.add(x)
    return lst


def _classify_sig_params(
    sig: inspect.Signature,
    static_argument: list[str] | None,
    func_qualname: str,
    func_name: str,
) -> tuple[list[str], bool]:
    data_params: list[str] = []
    has_var_keyword = False
    for p_name, p in sig.parameters.items():
        if p_name in ("self", "cls"):
            continue
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            has_var_keyword = True
            continue
        if p.kind == inspect.Parameter.VAR_POSITIONAL:
            continue
        tp = p.annotation
        if tp is inspect.Parameter.empty:
            if static_argument and p_name in static_argument:
                continue
            raise TypeError(
                f"Fluxway Operator Error: Argument '{p_name}' in '{func_qualname}' missing type annotation.\n"
                f"Fix: Add a type hint, e.g., 'def {func_name}(self, batch: MyDataType):'"
            )
        if _is_fluxway_data_type(tp):
            data_params.append(p_name)
    return data_params, has_var_keyword


def _infer_input_streams(
    sig: inspect.Signature,
    data_params: list[str],
    use_prefix: bool,
) -> tuple[list[str], list[str], dict, dict]:
    all_data_fields: list[str] = []
    all_control_fields: list[str] = []
    input_param_map: dict = {}
    input_treedefs: dict = {}

    for p_name, p in sig.parameters.items():
        if p_name in ("self", "cls"):
            continue
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        tp = p.annotation
        if _is_fluxway_data_type(tp):
            data_fields, control_fields = _get_fluxway_streams(tp)
            d_f_final = (
                [f"{p_name}.{df}" for df in data_fields] if use_prefix else data_fields
            )
            c_f_final = (
                [f"{p_name}.{cf}" for cf in control_fields]
                if use_prefix
                else control_fields
            )
            param_map = _build_hierarchical_map(tp, prefix=p_name if use_prefix else "")
            param_map[p_name] = d_f_final + c_f_final
            input_param_map.update(param_map)
            input_treedefs[p_name] = tree_flatten_type(tp)
        else:
            d_f_final, c_f_final = [p_name], []
            input_param_map[p_name] = [p_name]
            input_treedefs[p_name] = None

        for df in d_f_final:
            if df not in all_data_fields:
                all_data_fields.append(df)
        for cf in c_f_final:
            if cf not in all_control_fields:
                all_control_fields.append(cf)

    return all_data_fields, all_control_fields, input_param_map, input_treedefs


def _resolve_sharding_spec(
    sharding_val: Any,
    data_fields: list[str],
    control_fields: list[str],
    prefix: str,
    operator_name: str,
) -> dict:
    if not isinstance(sharding_val, dict):
        return dict.fromkeys(data_fields, sharding_val)
    if "type" in sharding_val and "axis" in sharding_val:
        return dict.fromkeys(data_fields, sharding_val)

    resolved: dict = {}
    for k, v in sharding_val.items():
        full_k = f"{prefix}.{k}" if prefix else k
        sub_data = [f for f in data_fields if f == full_k or f.startswith(full_k + ".")]
        sub_control = [
            f for f in control_fields if f == full_k or f.startswith(full_k + ".")
        ]
        if not sub_data and not sub_control:
            if k in data_fields:
                resolved[k] = v
                continue
            raise ValueError(
                f"Fluxway Operator Error: Unknown field '{k}' at path '{prefix}' for operator '{operator_name}'.\n"
                f"Available Data fields here: {[f[len(prefix) + 1 :] if prefix else f for f in data_fields]}\n"
                f"Fix: Check for typos in your sharding dictionary or ensure the field is part of the @data_type."
            )
        if sub_control and not sub_data:
            raise ValueError(
                f"Fluxway Operator Error: Control field '{full_k}' does not support sharding.\n"
                f"Fix: Control fields (marked with ControlFlow) are broadcasted; remove them from your sharding configuration."
            )
        resolved.update(
            _resolve_sharding_spec(v, sub_data, sub_control, full_k, operator_name)
        )
    return resolved


def _resolve_input_sharding(
    input_sharding: dict | None,
    data_params: list[str],
    sig: inspect.Signature,
    use_prefix: bool,
    final_tensors: list[str],
    final_states: list[str],
    has_var_keyword: bool,
    input_param_map: dict,
    input_treedefs: dict,
    operator_name: str,
) -> tuple[dict, list[str]]:
    if not input_sharding:
        return {}, final_tensors

    param_to_fields: dict = {}
    for p_name in data_params:
        tp = sig.parameters[p_name].annotation
        d_f, c_f = _get_fluxway_streams(tp)
        if use_prefix:
            d_f = [f"{p_name}.{f}" for f in d_f]
            c_f = [f"{p_name}.{f}" for f in c_f]
        param_to_fields[p_name] = (d_f, c_f)

    resolved: dict = {}
    for k, v in input_sharding.items():
        if k in param_to_fields:
            d_f, c_f = param_to_fields[k]
            resolved.update(
                _resolve_sharding_spec(
                    v, d_f, c_f, k if use_prefix else "", operator_name
                )
            )
        elif k in final_tensors:
            resolved[k] = v
        elif k in final_states:
            raise ValueError(
                f"Fluxway Operator Error: Control field '{k}' does not support sharding."
            )
        elif has_var_keyword:
            final_tensors.append(k)
            resolved[k] = v
            input_param_map[k] = [k]
            input_treedefs[k] = None
        else:
            raise ValueError(
                f"Fluxway Operator Error: Unknown sharding key '{k}' for operator '{operator_name}'."
            )
    return resolved, final_tensors


def _resolve_output_sharding(
    output_sharding: dict | None,
    return_tp: Any,
    operator_name: str,
) -> tuple[dict, list[str], list[str], dict, Any]:
    out_data_fields: list[str] = []
    out_control_fields: list[str] = []
    output_param_map: dict = {}
    meta_output_treedef = None

    # Unwrap Optional / X | None so all downstream code sees the concrete type.
    return_tp = _unwrap_union_type(return_tp)

    if return_tp is not None and return_tp is not inspect.Signature.empty:
        if _is_fluxway_data_type(return_tp):
            out_data_fields, out_control_fields = _get_fluxway_streams(return_tp)
            output_param_map = _build_hierarchical_map(return_tp, include_root=False)
            output_param_map["return"] = out_data_fields + out_control_fields
        elif output_sharding:
            out_data_fields = list(output_sharding.keys())
            output_param_map["return"] = out_data_fields

    if not output_sharding:
        return (
            {},
            out_data_fields,
            out_control_fields,
            output_param_map,
            meta_output_treedef,
        )

    resolved: dict = {}
    if _is_fluxway_data_type(return_tp):
        if "type" in output_sharding and "axis" in output_sharding:
            resolved = dict.fromkeys(out_data_fields, output_sharding)
        else:
            return_type_name = return_tp.__name__.lower()  # type: ignore
            remaining: dict = {}
            for k, v in output_sharding.items():
                if k.lower() in ("return", return_type_name):
                    resolved.update(
                        _resolve_sharding_spec(
                            v, out_data_fields, out_control_fields, "", operator_name
                        )
                    )
                else:
                    remaining[k] = v
            if remaining:
                resolved.update(
                    _resolve_sharding_spec(
                        remaining,
                        out_data_fields,
                        out_control_fields,
                        "",
                        operator_name,
                    )
                )
    else:
        resolved = output_sharding
        if isinstance(output_sharding, dict):
            sharding_keys = list(output_sharding)
            meta_output_treedef = ("dict", sharding_keys, [None] * len(sharding_keys))

    return (
        resolved,
        out_data_fields,
        out_control_fields,
        output_param_map,
        meta_output_treedef,
    )


class _OperatorWrapper:
    def __init__(self, func: Callable, meta: Any):
        functools.update_wrapper(self, func)
        self.func = func
        self._fluxway_operator_spec = meta

    def __get__(self, instance, owner):
        return self.bind(owner, scheduled=False)

    def bind(
        self,
        owner: type,
        *,
        scheduled: bool = False,
        lock_keys: tuple[str, ...] | None = None,
    ):
        is_eager = not scheduled
        op_name = self._fluxway_operator_spec.name
        keys = (
            self._fluxway_operator_spec.async_policy.state._shard_lock_order(owner)
            if lock_keys is None
            else lock_keys
        )
        _inject_context_properties(owner)

        def _get_or_create_instance():
            ctx = get_current_context()

            def factory() -> Any:
                # Write static attributes BEFORE __init__ so lifecycle hooks
                # can use them without a context.
                inst = cast(Any, owner).__new__(owner)
                for attr in _STATIC_CONTEXT_ATTR_NAMES:
                    setattr(inst, attr, getattr(ctx, attr))
                init_kwargs = operator_initialization_arguments(
                    owner, ctx.static_args or {}
                )
                inst.__init__(**init_kwargs)
                return inst

            return ctx.instance_container.get_or_create(owner, factory)

        if inspect.iscoroutinefunction(self.func):

            @functools.wraps(self.func)
            async def async_bound_method(*args, **kwargs):
                observer = get_eager_operator_observer() if is_eager else None
                if not keys:
                    instance = _get_or_create_instance()
                    if observer is None:
                        return await self.func(instance, *args, **kwargs)
                    with observer.track_op(op_name):
                        return await self.func(instance, *args, **kwargs)
                async with (
                    get_current_context().instance_container.eager_state.acquire_async(
                        keys, owner=owner
                    )
                ):
                    instance = _get_or_create_instance()
                    if observer is None:
                        return await self.func(instance, *args, **kwargs)
                    with observer.track_op(op_name):
                        return await self.func(instance, *args, **kwargs)

            cast(
                Any, async_bound_method
            )._fluxway_operator_spec = self._fluxway_operator_spec
            return async_bound_method

        @functools.wraps(self.func)
        def bound_method(*args, **kwargs):
            observer = get_eager_operator_observer() if is_eager else None
            if not keys:
                instance = _get_or_create_instance()
                if observer is None:
                    return self.func(instance, *args, **kwargs)
                with observer.track_op(op_name):
                    return self.func(instance, *args, **kwargs)
            with get_current_context().instance_container.eager_state.acquire(
                keys, owner=owner
            ):
                instance = _get_or_create_instance()
                if observer is None:
                    return self.func(instance, *args, **kwargs)
                with observer.track_op(op_name):
                    return self.func(instance, *args, **kwargs)

        cast(Any, bound_method)._fluxway_operator_spec = self._fluxway_operator_spec
        return bound_method

    def __call__(self, *args, **kwargs):
        # Fallback if called directly without binding (should not happen in fluxway)
        raise RuntimeError(
            "Fluxway operators must be called as class/instance methods."
        )


def operator(
    name: str | Callable | None = None,
    input_sharding: dict[str, Any] | None = None,
    output_sharding: dict[str, Any] | None = None,
    control_argument: list[str] | None = None,
    data_argument: list[str] | None = None,
    static_argument: list[str] | None = None,
    periodic_barrier: int | None = None,
    is_source: bool | None = None,
    source: Any | None = None,
    barrier_config: Any | None = None,
    async_policy: Any | None = None,
    tensor_access: Mapping[str, Any] | None = None,
) -> Any:
    """
    Mark a function as a Fluxway operator with automatic metadata inference.

    The recommended async interface is ``async_policy``.  Use
    ``AsyncPolicy.sync()`` for dense/default synchronous training,
    ``AsyncPolicy.pipelined(...)`` for exact-input local pipelining, and
    ``AsyncPolicy.bounded_stale(max_staleness=N)`` for bounded-lag async
    execution.  Tensors and state remain exact-step inputs; bounded stale never
    substitutes data from another step.
    """
    if callable(name):
        func = name
        return _create_operator_wrapper(
            func,
            func.__name__,
            input_sharding,
            output_sharding,
            control_argument,
            data_argument,
            static_argument,
            periodic_barrier,
            is_source,
            source,
            barrier_config,
            async_policy,
            tensor_access,
        )

    name_str: str | None = name

    def decorator(func: Callable):
        return _create_operator_wrapper(
            func,
            name_str or func.__name__,
            input_sharding,
            output_sharding,
            control_argument,
            data_argument,
            static_argument,
            periodic_barrier,
            is_source,
            source,
            barrier_config,
            async_policy,
            tensor_access,
        )

    return decorator


def _create_operator_wrapper(
    func,
    name: str,
    input_sharding,
    output_sharding,
    control_argument,
    data_argument,
    static_argument,
    periodic_barrier,
    is_source,
    source,
    barrier_config=None,
    async_policy=None,
    tensor_access=None,
):
    from fluxway.common.graph.policy import (
        ArgumentType,
        AsyncPolicy,
        StandardBarrierConfig,
        PeriodicBarrierConfig,
    )
    from fluxway.common.graph.spec import OperatorExecutionTrait, OperatorSpec

    sig = inspect.signature(func)
    data_params, has_var_keyword = _classify_sig_params(
        sig, static_argument, func.__qualname__, func.__name__
    )
    use_prefix = len(data_params) > 1

    all_data_fields, all_control_fields, input_param_map, input_treedefs = (
        _infer_input_streams(sig, data_params, use_prefix)
    )

    final_tensors = (
        _validate_unique(data_argument, "data_argument")
        if data_argument is not None
        else all_data_fields
    )
    final_states = (
        _validate_unique(control_argument, "control_argument")
        if control_argument is not None
        else all_control_fields
    )
    final_statics = (
        _validate_unique(static_argument, "static_argument")
        if static_argument is not None
        else []
    )

    if has_var_keyword:
        for k in final_tensors:
            input_param_map.setdefault(k, [k])
            input_treedefs.setdefault(k, None)

    resolved_input, final_tensors = _resolve_input_sharding(
        input_sharding,
        data_params,
        sig,
        use_prefix,
        final_tensors,
        final_states,
        has_var_keyword,
        input_param_map,
        input_treedefs,
        name,
    )

    return_tp = sig.return_annotation
    (
        resolved_output,
        out_data_fields,
        out_control_fields,
        output_param_map,
        meta_output_treedef,
    ) = _resolve_output_sharding(output_sharding, return_tp, name)

    if periodic_barrier is not None and len(final_tensors) + len(final_states) != 1:
        raise ValueError(
            f"Fluxway Operator Error: Periodic operator '{name}' must have exactly one input field "
            f"(Data or Control), but found {len(final_tensors)} Data fields and {len(final_states)} "
            f"Control fields.\nFix: Use a @data_type with exactly one field for streaming/periodic processing."
        )
    normalized_async_policy = (
        AsyncPolicy.sync() if async_policy is None else async_policy
    )
    if not isinstance(normalized_async_policy, AsyncPolicy):
        raise ValueError(
            f"Fluxway Operator Error: async_policy for operator '{name}' must be an AsyncPolicy, "
            f"got {type(normalized_async_policy).__name__}."
        )
    _is_class_method = "." in func.__qualname__
    if normalized_async_policy.state.access == "thread_safe" and not _is_class_method:
        raise ValueError(
            f"Fluxway Operator Error: StatePolicy.thread_safe() for operator "
            f"'{name}' is only valid on class methods with an explicit state owner."
        )

    if _is_fluxway_data_type(return_tp):
        output_args: dict | None = {
            ArgumentType.DATA.value: out_data_fields,
            ArgumentType.CONTROL.value: out_control_fields,
        }
    elif resolved_output:
        output_args = {ArgumentType.DATA.value: tuple(resolved_output.keys())}
    else:
        output_args = None

    execution_trait = OperatorExecutionTrait.from_callable(func)

    spec = OperatorSpec(
        name=name,
        owner=None,
        method_name=func.__name__,
        execution_trait=execution_trait,
        is_source=is_source or (source is not None),
        source=source,
        async_policy=normalized_async_policy,
        tensor_access={} if tensor_access is None else tensor_access,
        input_arguments={
            ArgumentType.CONTROL.value: tuple(final_states),
            ArgumentType.DATA.value: tuple(final_tensors),
            ArgumentType.STATIC.value: tuple(final_statics),
        },
        output_arguments={} if output_args is None else output_args,
        input_sharding=resolved_input,
        output_sharding=resolved_output,
        input_param_map=input_param_map,
        output_param_map=output_param_map,
        input_treedefs=input_treedefs,
        output_treedef=(
            meta_output_treedef
            if meta_output_treedef is not None
            else (
                tree_flatten_type(return_tp)
                if _is_fluxway_data_type(return_tp)
                else None
            )
        ),
        barrier_config=(
            barrier_config
            if barrier_config
            else (
                PeriodicBarrierConfig(n=periodic_barrier)
                if periodic_barrier is not None
                else StandardBarrierConfig()
            )
        ),
    )

    return _OperatorWrapper(func, spec)


def data_type():
    """
    Mark a class as a Fluxway transportable data type.
    Enforces flattening and adds as_dict() for standard access.
    """
    T = TypeVar("T")

    def decorator(cls: type[T]) -> type[T]:
        try:
            hints = get_type_hints(cls, include_extras=True)
        except Exception as e:
            raise TypeError(
                f"Fluxway Data Error: Cannot inspect type hints for '{cls.__name__}': {e}"
            ) from e

        for name, tp in hints.items():
            if name.startswith("_"):
                continue
            base_tp = tp
            if hasattr(tp, "__origin__") and tp.__origin__ is Annotated:
                base_tp = tp.__args__[0]
            origin = getattr(base_tp, "__origin__", base_tp)
            if origin is dict:
                raise TypeError(
                    f"Fluxway Data Error: Class '{cls.__name__}' field '{name}' uses 'dict', which is not supported.\n"
                    f"Fix: Use a @data_type decorated dataclass instead of a dictionary."
                )

        cls.is_fluxway_data = classmethod(lambda c: True)  # type: ignore

        if not hasattr(cls, "as_dict"):

            def as_dict(self):
                return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

            cls.as_dict = as_dict  # type: ignore

        return cls

    return decorator


def spmd(
    resource_profile: Any | None = None,
    runtime_env: dict[str, Any] | None = None,
    driver_runtime_env: dict[str, Any] | None = None,
    mesh_axis_names: tuple[str, ...] | None = None,
    mesh_axis_shapes: tuple[int, ...] | None = None,
    checkpoint_components: tuple[Any, ...] = (),
    heartbeat_interval_s: float = 5.0,
    execution_progress_warning_s: float = 90.0,
    heartbeat_timeout_s: float = 90.0,
    max_rank_step_skew: int = 0,
    worker_env_mode: WorkerEnvMode | str = WorkerEnvMode.FLUXWAY_ONLY,
    transport_type: str = DEFAULT_TRANSPORT_TYPE,
    transport_options: dict[str, Any] | None = None,
    data_plane_ray_object_store_threshold_bytes: int = DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
):
    """
    Configure a class for SPMD distributed execution.

    Args:
        resource_profile: Per-worker Fluxway actor resources plus optional Ray
                          component soft limits.
        runtime_env: Ray runtime_env dict for Driver/Worker actors.
                     Example: {"env_vars": {"JAX_PLATFORMS": "gpu"}}
        driver_runtime_env: Dedicated Ray runtime_env for the SPMDDriver actor.
                            When None, the framework applies a safe default that
                            hides GPUs from the driver process.  Override this
                            only if you intentionally want the driver to see
                            specific resources (rare).
        mesh_axis_names: Axis names for the execution mesh.
        mesh_axis_shapes: Shape of the execution mesh.
        max_rank_step_skew: Maximum completed-step difference between ranks in
                            this SPMD. Zero enforces lockstep.
        worker_env_mode: Process environment variable injection mode for workers
                         (WorkerEnvMode or "fluxway_only" / "torch_compat" / "none").
        data_plane_ray_object_store_threshold_bytes: Minimum host payload byte size
            to spill to the Ray Plasma Object Store (0 disables spilling).
    """
    from fluxway.resources import ResourceProfile
    from fluxway.common.tensor.mesh import DeviceMesh

    T = TypeVar("T")

    if resource_profile is not None and not isinstance(
        resource_profile, ResourceProfile
    ):
        raise TypeError("resource_profile must be a ResourceProfile")

    if not isinstance(checkpoint_components, tuple):
        raise TypeError("checkpoint_components must be a tuple")
    from fluxway.control_plane.checkpointer.component import (
        CheckpointComponentRegistration,
    )

    invalid_components = [
        component
        for component in checkpoint_components
        if not isinstance(component, CheckpointComponentRegistration)
    ]
    if invalid_components:
        raise TypeError(
            "checkpoint_components must contain CheckpointComponentRegistration instances"
        )
    component_ids = [
        component.descriptor.component_id for component in checkpoint_components
    ]
    if len(component_ids) != len(set(component_ids)):
        raise ValueError("checkpoint_components must have unique component IDs")

    resolved_worker_env_mode = coerce_worker_env_mode(worker_env_mode)
    if not isinstance(transport_type, str) or not transport_type.strip():
        raise ValueError(
            f"transport_type must be a non-empty str, got {transport_type!r}."
        )
    normalized_transport_type = transport_type.strip().lower()
    if transport_options is not None and not isinstance(transport_options, Mapping):
        raise TypeError(
            f"transport_options must be a mapping or None, got {type(transport_options).__name__}."
        )
    resolved_transport_options = (
        dict(transport_options) if transport_options is not None else {}
    )
    resolved_ray_threshold = validate_ray_object_store_threshold_bytes(
        data_plane_ray_object_store_threshold_bytes
    )
    mesh = None
    if mesh_axis_names and mesh_axis_shapes:
        mesh = DeviceMesh(axis_names=mesh_axis_names, device_shape=mesh_axis_shapes)

    def decorator(cls: type[T]) -> type[T]:
        cls_any: Any = cls
        cls_any._resource_profile = resource_profile
        cls_any._mesh = mesh
        cls_any._runtime_env = runtime_env
        cls_any._driver_runtime_env = driver_runtime_env
        cls_any._worker_env_mode = resolved_worker_env_mode
        cls_any._transport_type = normalized_transport_type
        cls_any._transport_options = resolved_transport_options
        cls_any._data_plane_ray_object_store_threshold_bytes = resolved_ray_threshold
        cls_any._max_rank_step_skew = max_rank_step_skew
        cls_any._checkpoint_components = checkpoint_components

        cls_any.get_resource_profile = classmethod(lambda c: c._resource_profile)
        cls_any.get_mesh = classmethod(lambda c: c._mesh)
        cls_any.get_runtime_env = classmethod(lambda c: c._runtime_env)
        cls_any.get_driver_runtime_env = classmethod(lambda c: c._driver_runtime_env)
        cls_any.get_num_workers = classmethod(lambda c: c._mesh.size if c._mesh else 1)
        cls_any.is_fluxway_spmd = classmethod(lambda c: True)
        _inject_context_properties(cls)

        original_new = cls.__new__

        def __new__(cls_obj, *args, **kwargs):
            from fluxway.control_plane.graph.functional import FunctionalGraph

            current_graph = FunctionalGraph.current()
            if current_graph is not None:
                name = kwargs.pop("name", cls_obj.__name__)
                return current_graph.node(name, cls_obj, *args, **kwargs)

            if original_new is object.__new__:
                return original_new(cls_obj)
            return original_new(cls_obj, *args, **kwargs)

        cast(Any, cls).__new__ = __new__

        def get_spmd_config(c) -> SPMDConfig:
            from fluxway.common.graph.spec import (
                OperatorExecutionTrait,
                OperatorSpec,
            )

            # Pass 1: walk the full MRO to collect operator metadata from _OperatorWrapper.
            # A subclass may override a method with a plain function, losing the wrapper.
            # We scan from the bottom of MRO up so that the most-derived _OperatorWrapper
            # (if any) wins, but we never discard metadata just because the attr was already
            # seen as a plain function in a more-derived class.
            wrapper_specs: dict[str, tuple[str, OperatorSpec, type]] = {}
            for klass in reversed(c.__mro__):
                for attr_name, attr in klass.__dict__.items():
                    if not isinstance(attr, _OperatorWrapper):
                        continue
                    spec = attr._fluxway_operator_spec
                    if not isinstance(spec, OperatorSpec):
                        raise TypeError(
                            f"operator {c.__qualname__}.{attr_name} does not carry "
                            "an OperatorSpec"
                        )
                    wrapper_specs[attr_name] = (spec.name, spec, klass)

            # Pass 2: for each discovered operator, resolve the attr_name that the final
            # class actually exposes (may be a plain override — that is fine, the framework
            # only needs to know the correct attr_name for dispatch and the metadata).
            from fluxway.reader.base_reader import BaseReader

            is_reader = issubclass(c, BaseReader)
            operator_specs = {}
            for attr_name, (op_name, spec, owner_cls) in wrapper_specs.items():
                actual_fn = getattr(c, attr_name)
                updates: dict[str, Any] = {
                    "owner": c,
                    "method_name": attr_name,
                    "execution_trait": OperatorExecutionTrait.from_callable(actual_fn),
                    "requires_worker_process": _is_worker_process_required(owner_cls),
                }
                if is_reader or spec.is_source or spec.source is not None:
                    updates["is_source"] = True
                operator_specs[op_name] = spec.updated(**updates)

            return SPMDConfig(
                mesh=c._mesh,
                operator_specs=operator_specs,
                max_rank_step_skew=c._max_rank_step_skew,
                runtime_env=c._runtime_env,
                driver_runtime_env=c._driver_runtime_env,
                worker_env_mode=c._worker_env_mode,
                transport_type=c._transport_type,
                transport_options=dict(c._transport_options),
                data_plane_ray_object_store_threshold_bytes=c._data_plane_ray_object_store_threshold_bytes,
                checkpoint_components=c._checkpoint_components,
                heartbeat_interval_s=heartbeat_interval_s,
                execution_progress_warning_s=execution_progress_warning_s,
                heartbeat_timeout_s=heartbeat_timeout_s,
            )

        cls_any.get_spmd_config = classmethod(get_spmd_config)
        return cls

    return decorator


def spmd_source(
    resource_profile: Any | None = None,
    mesh_axis_names: tuple[str, ...] | None = None,
    mesh_axis_shapes: tuple[int, ...] | None = None,
    interleaved: bool = False,
    interleave_unit_size: int = 1,
    execution_groups: tuple[tuple[int, ...], ...] | None = None,
    source: Any | None = None,
    runtime_env: dict[str, Any] | None = None,
    driver_runtime_env: dict[str, Any] | None = None,
    checkpoint_components: tuple[Any, ...] = (),
    heartbeat_interval_s: float = 5.0,
    execution_progress_warning_s: float = 90.0,
    heartbeat_timeout_s: float = 90.0,
    max_rank_step_skew: int = 0,
    worker_env_mode: WorkerEnvMode | str = WorkerEnvMode.FLUXWAY_ONLY,
    transport_type: str = DEFAULT_TRANSPORT_TYPE,
    transport_options: dict[str, Any] | None = None,
    data_plane_ray_object_store_threshold_bytes: int = DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
):
    """
    Configure a class as an SPMD source.
    Operators defined within will automatically inherit source and interleaving traits.
    """
    base_decorator = spmd(
        resource_profile=resource_profile,
        mesh_axis_names=mesh_axis_names,
        mesh_axis_shapes=mesh_axis_shapes,
        max_rank_step_skew=max_rank_step_skew,
        runtime_env=runtime_env,
        driver_runtime_env=driver_runtime_env,
        worker_env_mode=worker_env_mode,
        transport_type=transport_type,
        transport_options=transport_options,
        data_plane_ray_object_store_threshold_bytes=data_plane_ray_object_store_threshold_bytes,
        checkpoint_components=checkpoint_components,
        heartbeat_interval_s=heartbeat_interval_s,
        execution_progress_warning_s=execution_progress_warning_s,
        heartbeat_timeout_s=heartbeat_timeout_s,
    )

    def decorator(cls):
        cls = base_decorator(cls)
        orig_get_config = cls.get_spmd_config.__func__

        def new_get_config(c):
            config = orig_get_config(c)
            config.operator_specs = {
                name: spec.updated(
                    is_source=True,
                    is_interleaved=interleaved,
                    interleave_unit_size=interleave_unit_size,
                    execution_groups=execution_groups,
                    source=source,
                )
                for name, spec in config.operator_specs.items()
            }
            return config

        cls.get_spmd_config = classmethod(new_get_config)
        return cls

    return decorator


def get_spmd_config(target: type) -> SPMDConfig:
    """Retrieve the compiled SPMDConfig for an SPMD-decorated class."""
    config_getter = getattr(target, "get_spmd_config", None)
    if config_getter is None:
        raise TypeError(f"Class '{target.__name__}' is not decorated with @spmd")
    return config_getter()
