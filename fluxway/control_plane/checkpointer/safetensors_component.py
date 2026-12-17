"""
Per-Worker safetensors serialization utilities.

Called inside Worker Ray Actor processes (not the Controller).
Tensors are stored in a ``.safetensors`` file; non-tensor metadata
(scalars, strings, lists) is stored in a companion ``.meta.json`` sidecar.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
import json
from pathlib import Path
from typing import Any

import numpy as np

from fluxway.common.tensor.dlpack import (
    decode_ndarray_bytes,
    encode_ndarray_bytes,
    ensure_cpu_serializable,
    is_jax_array,
    is_torch_tensor,
)
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.types.checkpoint import (
    CheckpointObjectRecord,
    RestoreSession,
    RestoreTopologyMode,
    SaveSession,
)
from fluxway.control_plane.checkpointer._filesystem_component import (
    FilesystemCheckpointComponent,
)

_SEP = "\x00"  # Separator for composite keys; cannot appear in field names
_TENSORS_FILENAME = "state.safetensors"
_METADATA_FILENAME = "state.meta.json"
_EXTENDED_DTYPE_META_KEY = "__fluxway_tensor_dtypes__"
_HAS_TENSORS_META_KEY = "__fluxway_has_tensors__"
_RESERVED_META_KEYS = frozenset({_EXTENDED_DTYPE_META_KEY, _HAS_TENSORS_META_KEY})


class SafeTensorsCheckpointComponent(FilesystemCheckpointComponent):
    """safetensors tensors + JSON sidecar."""

    def __init__(
        self,
        component_id: str,
        save_state: Callable[..., Any],
        restore_state: Callable[..., Any],
        retention_domain: str | None = None,
    ) -> None:
        super().__init__(
            component_id,
            save_state,
            restore_state,
            restore_topology=RestoreTopologyMode.EXACT_TOPOLOGY,
            retention_domain=retention_domain,
        )

    async def _write_state(
        self, state: Any, directory: Path, context: SaveSession
    ) -> Mapping[str, Any]:
        tensors_path = directory / _TENSORS_FILENAME
        metadata_path = directory / _METADATA_FILENAME
        await asyncio.to_thread(
            save_worker_state, state, str(tensors_path), str(metadata_path)
        )
        return {"tensors": _TENSORS_FILENAME, "metadata": _METADATA_FILENAME}

    async def _read_state(
        self, record: CheckpointObjectRecord, context: RestoreSession
    ) -> Any:
        if len(record.checkpoint_objects) != 1:
            raise ValueError(
                "SafeTensors record must contain exactly one checkpoint_object"
            )
        directory = self._file_path(record.checkpoint_objects[0].storage_locator)
        return await asyncio.to_thread(
            load_worker_state,
            str(directory / _TENSORS_FILENAME),
            str(directory / _METADATA_FILENAME),
        )

    async def _finish_save_io(self, context: SaveSession) -> None:
        return None

    async def _close_resources(self) -> None:
        return None


def _try_jax_flatten(value: Any) -> dict[str, np.ndarray] | None:
    try:
        import jax
    except ImportError:
        return None

    leaves_with_paths = jax.tree_util.tree_leaves_with_path(value)
    if not leaves_with_paths:
        return None
    # JAX treats any unregistered Python object as a single leaf with empty path.
    if len(leaves_with_paths) == 1 and len(leaves_with_paths[0][0]) == 0:
        return None
    result: dict[str, np.ndarray] = {}
    for path, leaf in leaves_with_paths:
        if isinstance(leaf, np.ndarray):
            arr = leaf
        elif is_torch_tensor(leaf):
            arr = ensure_cpu_serializable(leaf)
        elif is_jax_array(leaf):
            arr = np.asarray(leaf)
        else:
            return None
        path_str = "/".join(str(p.key) if hasattr(p, "key") else str(p) for p in path)
        if _SEP in path_str:
            raise ValueError(
                f"JAX pytree path {path_str!r} cannot contain separator {_SEP!r}."
            )
        if path_str in result:
            raise ValueError(f"Duplicate JAX pytree path {path_str!r}.")
        result[path_str] = arr
    return result


def _flatten_worker_state(
    state: dict[str, Any], prefix: str = ""
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Flatten state dict into (flat_tensors, meta_fields), recursing into nested dicts."""
    if not isinstance(state, dict):
        raise TypeError(
            f"_flatten_worker_state expects a dict, got {type(state).__name__}."
        )
    flat_tensors: dict[str, np.ndarray] = {}
    meta_fields: dict[str, Any] = {}

    for field_key, value in state.items():
        if not isinstance(field_key, str):
            raise TypeError(
                f"_flatten_worker_state keys must be str, got {type(field_key).__name__}."
            )
        if _SEP in field_key:
            raise ValueError(
                f"_flatten_worker_state key {field_key!r} cannot contain separator {_SEP!r}."
            )
        if not prefix and field_key in _RESERVED_META_KEYS:
            raise ValueError(
                f"Metadata key {field_key!r} is reserved for Fluxway checkpoint encoding."
            )
        key = f"{prefix}{_SEP}{field_key}" if prefix else field_key

        if isinstance(value, np.ndarray):
            flat_tensors[key] = value
        elif is_torch_tensor(value):
            flat_tensors[key] = ensure_cpu_serializable(value)
        elif is_jax_array(value):
            flat_tensors[key] = np.asarray(value)
        elif isinstance(value, dict):
            if not value:
                meta_fields[key] = {}
            else:
                inner_tensors, inner_meta = _flatten_worker_state(value, prefix=key)
                flat_tensors.update(inner_tensors)
                meta_fields.update(inner_meta)
        else:
            # Primitives must be checked before _try_jax_flatten: JAX treats
            # Python scalars as traceable leaves, producing an empty-path entry.
            if isinstance(value, int | float | bool | str | list | tuple | type(None)):
                meta_fields[key] = value
            else:
                jax_leaves = _try_jax_flatten(value)
                if jax_leaves is not None and len(jax_leaves) > 0:
                    for path_str, arr in jax_leaves.items():
                        flat_tensors[f"{key}{_SEP}{path_str}"] = arr
                else:
                    raise TypeError(
                        f"_flatten_worker_state: non-serializable value at key '{key}': "
                        f"{type(value)!r}. Only NumPy/JAX/PyTorch arrays, JAX pytrees, "
                        f"and JSON-compatible primitives (int, float, bool, str, list, "
                        f"tuple, dict, None) are supported."
                    )

    return flat_tensors, meta_fields


def _unflatten_worker_state(
    flat_tensors: dict[str, Any], meta_fields: dict[str, Any]
) -> dict[str, Any]:
    """Reconstruct state dict from flat tensors + JSON metadata."""

    def _set_nested(d: dict[str, Any], parts: list[str], value: Any) -> None:
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        leaf = parts[-1]
        existing = d.get(leaf)
        # Merge sibling keys that share a parent (pytree group dicts)
        if isinstance(existing, dict) and isinstance(value, dict):
            existing.update(value)
        else:
            d[leaf] = value

    state: dict[str, Any] = {}

    for key, arr in flat_tensors.items():
        parts = key.split(_SEP)
        _set_nested(state, parts, arr)

    for key, val in meta_fields.items():
        parts = key.split(_SEP)
        _set_nested(state, parts, val)

    return state


def _encode_safetensors_payload(
    flat_tensors: dict[str, np.ndarray],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    encoded: dict[str, np.ndarray] = {}
    extended_dtypes: dict[str, dict[str, Any]] = {}
    for key, arr in flat_tensors.items():
        spec = DTypeRegistry.resolve(arr.dtype)
        contiguous = (
            arr if arr.flags.c_contiguous else np.array(arr, copy=True, order="C")
        )
        if spec.safetensors_native:
            encoded[key] = contiguous
            continue
        byte_view, dtype_name, shape, _ = encode_ndarray_bytes(contiguous)
        encoded[key] = byte_view
        extended_dtypes[key] = {
            "dtype": dtype_name,
            "shape": list(shape),
        }
    return encoded, extended_dtypes


def _decode_safetensors_payload(
    flat_tensors: dict[str, np.ndarray],
    extended_dtypes: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    decoded = dict(flat_tensors)
    for key, raw_info in extended_dtypes.items():
        if key not in decoded:
            raise ValueError(
                f"Checkpoint metadata declares extended dtype for missing tensor {key!r}."
            )
        if not isinstance(raw_info, Mapping):
            raise TypeError(
                f"Invalid extended dtype metadata for tensor {key!r}: {raw_info!r}."
            )
        decoded[key] = decode_ndarray_bytes(
            decoded[key],
            raw_info["dtype"],
            raw_info["shape"],
        )
    return decoded


def save_worker_state(state: dict[str, Any], tensors_path: str, meta_path: str) -> None:
    from safetensors.numpy import save_file

    flat_tensors, meta_fields = _flatten_worker_state(state)
    encoded_tensors, extended_dtypes = _encode_safetensors_payload(flat_tensors)
    if extended_dtypes:
        meta_fields[_EXTENDED_DTYPE_META_KEY] = extended_dtypes
    meta_fields[_HAS_TENSORS_META_KEY] = bool(encoded_tensors)
    tensors_file = Path(tensors_path)
    meta_file = Path(meta_path)
    tensors_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    if encoded_tensors:
        save_file(encoded_tensors, tensors_path)
    elif tensors_file.exists():
        tensors_file.unlink()
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(meta_fields, f)


def load_worker_state(tensors_path: str, meta_path: str) -> dict[str, Any]:
    """
    Deserialize one Worker's state dict from disk.

    Args:
        tensors_path: Absolute path to the ``.safetensors`` file.
        meta_path:    Absolute path to the ``.meta.json`` sidecar.

    Returns:
        State dict returned to the registered restore callback.
    """
    from safetensors.numpy import load_file

    meta_file = Path(meta_path)
    if not meta_file.exists():
        raise FileNotFoundError(f"Checkpoint metadata not found: {meta_path}")

    with open(meta_file, encoding="utf-8") as f:
        meta_fields = json.load(f)
    if not isinstance(meta_fields, dict):
        raise TypeError(
            f"Checkpoint metadata must be a JSON object, got {type(meta_fields).__name__}."
        )

    has_tensors = meta_fields.pop(_HAS_TENSORS_META_KEY, None)
    if has_tensors is not None and type(has_tensors) is not bool:
        raise TypeError(
            f"Invalid {_HAS_TENSORS_META_KEY!r} metadata: expected bool, got {type(has_tensors).__name__}."
        )
    extended_dtypes = meta_fields.pop(_EXTENDED_DTYPE_META_KEY, None)

    tensors_file = Path(tensors_path)
    flat_tensors: dict[str, np.ndarray] = {}
    if has_tensors is False:
        if tensors_file.exists():
            raise ValueError(
                f"Unexpected tensors file {tensors_path} when metadata declares no tensors."
            )
    elif tensors_file.exists():
        flat_tensors = load_file(tensors_path)
    elif has_tensors is True or bool(extended_dtypes):
        raise FileNotFoundError(f"Checkpoint tensors file not found: {tensors_path}")

    if extended_dtypes is not None:
        if not isinstance(extended_dtypes, Mapping):
            raise TypeError(
                f"Invalid {_EXTENDED_DTYPE_META_KEY!r} metadata: {type(extended_dtypes).__name__}."
            )
        flat_tensors = _decode_safetensors_payload(flat_tensors, extended_dtypes)

    return _unflatten_worker_state(flat_tensors, meta_fields)
