from __future__ import annotations

from collections.abc import Mapping
import inspect
from typing import Any, cast

from fluxway.common.graph.config import SPMD_DECLARATION_KEYS, SPMDDeclarationKwargs
from fluxway.common.graph.decorators import (
    _OperatorWrapper,
    operator,
    spmd,
    spmd_source,
)


def _operator_function(owner: type, name: str):
    descriptor = inspect.getattr_static(owner, name, None)
    if descriptor is None:
        raise ValueError(
            f"Cannot bind operator '{name}': method not found on class '{owner.__name__}'"
        )
    if isinstance(descriptor, _OperatorWrapper):
        return descriptor.func
    if isinstance(descriptor, (staticmethod, classmethod)):
        return descriptor.__func__
    return descriptor


def _apply_operator_configs(
    spmd_config: Any,
    operator_configs: dict[str, dict[str, Any]],
    spmd_class: type,
) -> None:
    from fluxway.common.graph.policy import ArgumentType

    for op_name, op_cfg in operator_configs.items():
        existing_spec = spmd_config.operator_specs.get(op_name)

        if existing_spec is not None:
            updates: dict[str, Any] = {}
            if "input_sharding" in op_cfg:
                updates["input_sharding"] = op_cfg["input_sharding"]
            if "output_sharding" in op_cfg:
                updates["output_sharding"] = op_cfg["output_sharding"]
            if "tensor_access" in op_cfg:
                updates["tensor_access"] = op_cfg["tensor_access"]

            if "input_sharding" in op_cfg and existing_spec.input_arguments:
                data_keys = list(op_cfg["input_sharding"].keys())
                input_arguments = dict(existing_spec.input_arguments)
                existing_data = list(input_arguments.get(ArgumentType.DATA.value, ()))
                for k in data_keys:
                    if k not in existing_data:
                        existing_data.append(k)
                input_arguments[ArgumentType.DATA.value] = tuple(existing_data)
                updates["input_arguments"] = input_arguments

                input_param_map = dict(existing_spec.input_param_map)
                input_treedefs = dict(existing_spec.input_treedefs)
                for k in data_keys:
                    input_param_map.setdefault(k, (k,))
                    input_treedefs.setdefault(k, None)
                updates["input_param_map"] = input_param_map
                updates["input_treedefs"] = input_treedefs

            if "output_sharding" in op_cfg and existing_spec.output_arguments:
                data_keys = list(op_cfg["output_sharding"].keys())
                output_arguments = dict(existing_spec.output_arguments)
                existing_data = list(output_arguments.get(ArgumentType.DATA.value, ()))
                for k in data_keys:
                    if k not in existing_data:
                        existing_data.append(k)
                output_arguments[ArgumentType.DATA.value] = tuple(existing_data)
                updates["output_arguments"] = output_arguments

                output_param_map = dict(existing_spec.output_param_map)
                for k in data_keys:
                    output_param_map.setdefault(k, (k,))
                updates["output_param_map"] = output_param_map
            spmd_config.operator_specs[op_name] = existing_spec.updated(**updates)
        else:
            raw_func = _operator_function(spmd_class, op_name)
            decorated = operator(name=op_name, **op_cfg)(raw_func)
            spec = decorated._fluxway_operator_spec

            setattr(spmd_class, op_name, decorated)
            spmd_config.operator_specs[op_name] = spec.updated(owner=spmd_class)


def bind_spmd(
    cls: type,
    *,
    is_source: bool = False,
    **kwargs: Any,
) -> type:
    """Bind a plain Python class as an SPMD node using SSOT SPMDDeclarationKwargs."""
    source_options = {
        name: kwargs.pop(name)
        for name in ("source", "step_cycle_active_rank_groups")
        if name in kwargs and not isinstance(kwargs[name], Mapping)
    }
    if not is_source and source_options:
        raise ValueError("Source execution options require is_source=True.")
    spmd_kwargs: dict[str, Any] = {}
    operator_configs: dict[str, Mapping[str, Any]] = {}
    for key, value in kwargs.items():
        if key in SPMD_DECLARATION_KEYS:
            spmd_kwargs[key] = value
        else:
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"Operator config {key!r} must be a mapping (or pass a valid "
                    f"SPMD declaration option), got {type(value).__name__}."
                )
            operator_configs[key] = value

    dynamic_cls = type(
        cls.__name__,
        (cls,),
        {"__module__": cls.__module__, "__qualname__": cls.__qualname__},
    )
    source_descriptor = source_options.get("source")

    for op_name, op_cfg in operator_configs.items():
        raw_func = _operator_function(cls, op_name)
        effective_op_config = dict(op_cfg)
        if is_source:
            if effective_op_config.get("is_source") is False:
                raise ValueError(
                    f"Source SPMD operator {op_name!r} cannot set is_source=False"
                )
            effective_op_config["is_source"] = True
            configured_source = effective_op_config.get("source")
            if configured_source is not None:
                if source_descriptor is None:
                    source_descriptor = configured_source
                elif configured_source is not source_descriptor:
                    raise ValueError(
                        "source SPMD operators must share one source descriptor"
                    )
        decorated = operator(name=op_name, **effective_op_config)(raw_func)
        setattr(dynamic_cls, op_name, decorated)

    typed_kwargs = cast(SPMDDeclarationKwargs, spmd_kwargs)
    if is_source:
        spmd_dec = spmd_source(
            step_cycle_active_rank_groups=source_options.get(
                "step_cycle_active_rank_groups"
            ),
            source=source_descriptor,
            **typed_kwargs,
        )
    else:
        spmd_dec = spmd(**typed_kwargs)

    return spmd_dec(dynamic_cls)
