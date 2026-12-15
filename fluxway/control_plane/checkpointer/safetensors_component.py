"""
Per-Worker safetensors serialization utilities.

Called inside Worker Ray Actor processes (not the Controller).
Tensors are stored in a ``.safetensors`` file; non-tensor metadata
(scalars, strings, lists) is stored in a companion ``.meta.json`` sidecar.
"""

import asyncio
import json
from collections.abc import Mapping
from math import prod
from pathlib import Path
from typing import Any

import numpy as np

from fluxway.common.tensor.dlpack import (
    ensure_cpu_serializable,
    ensure_dlpack_compatible_ndarray,
    strip_dlpack_ndarray_subclass,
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
_EXTENDED_DTYPE_META_KEY = "__fluxway_tensor_dtypes__"


class SafeTensorsCheckpointComponent(FilesystemCheckpointComponent):
    """safetensors tensors + JSON sidecar."""

    def __init__(
        self,
        component_id: str,
        save_state,
        restore_state,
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
        tensors_path = directory / "state.safetensors"
        metadata_path = directory / "state.meta.json"
        await asyncio.to_thread(
            save_worker_state, state, str(tensors_path), str(metadata_path)
        )
        return {"tensors": "state.safetensors", "metadata": "state.meta.json"}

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
            str(directory / "state.safetensors"),
            str(directory / "state.meta.json"),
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
    result = {}
    for path, leaf in leaves_with_paths:
        path_str = "/".join(str(p.key) if hasattr(p, "key") else str(p) for p in path)
        result[path_str] = np.asarray(leaf)
    return result


def _flatten_worker_state(
    state: dict[str, Any], prefix: str = ""
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Flatten state dict into (flat_tensors, meta_fields), recursing into nested dicts."""
    flat_tensors: dict[str, np.ndarray] = {}
    meta_fields: dict[str, Any] = {}

    for field_key, value in state.items():
        key = f"{prefix}{_SEP}{field_key}" if prefix else field_key

        if isinstance(value, np.ndarray):
            flat_tensors[key] = value
        elif hasattr(value, "detach"):  # PyTorch tensor
            flat_tensors[key] = ensure_cpu_serializable(value)
        elif hasattr(value, "__jax_array__") or (
            not isinstance(value, int | float | bool | str | dict | list | type(None))
            and type(value).__module__.startswith("jax")
        ):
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
            if isinstance(
                value, int | float | bool | str | bytes | list | tuple | type(None)
            ):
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
                        f"dict, None) are supported."
                    )

    return flat_tensors, meta_fields


def _unflatten_worker_state(
    flat_tensors: dict[str, Any], meta_fields: dict[str, Any]
) -> dict[str, Any]:
    """Reconstruct state dict from flat tensors + JSON metadata."""

    def _set_nested(d: dict, parts: list, value: Any) -> None:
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
        encoded[key] = (
            strip_dlpack_ndarray_subclass(contiguous).reshape(-1).view(np.uint8)
        )
        extended_dtypes[key] = {
            "dtype": spec.name,
            "shape": list(contiguous.shape),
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
        spec = DTypeRegistry.resolve(raw_info["dtype"])
        shape = tuple(int(dim) for dim in raw_info["shape"])
        if any(dim < 0 for dim in shape):
            raise ValueError(
                f"Extended dtype tensor {key!r} declares negative shape {shape}."
            )
        raw_arr = decoded[key]
        if raw_arr.dtype != np.dtype(np.uint8) or raw_arr.ndim != 1:
            raise ValueError(
                f"Extended dtype tensor {key!r} must be stored as 1D uint8 bytes, "
                f"got dtype={raw_arr.dtype}, shape={raw_arr.shape}."
            )
        expected_nbytes = prod(shape) * spec.itemsize
        if raw_arr.nbytes != expected_nbytes:
            raise ValueError(
                f"Extended dtype tensor {key!r} byte length {raw_arr.nbytes} does not "
                f"match shape={shape} and dtype={spec.name!r} (expected {expected_nbytes})."
            )
        restored = raw_arr.view(spec.numpy_dtype).reshape(shape)
        decoded[key] = ensure_dlpack_compatible_ndarray(restored)
    return decoded


def save_worker_state(state: dict[str, Any], tensors_path: str, meta_path: str) -> None:
    from safetensors.numpy import save_file

    flat_tensors, meta_fields = _flatten_worker_state(state)
    if _EXTENDED_DTYPE_META_KEY in meta_fields:
        raise ValueError(
            f"Metadata key {_EXTENDED_DTYPE_META_KEY!r} is reserved for Fluxway tensor dtype encoding."
        )
    encoded_tensors, extended_dtypes = _encode_safetensors_payload(flat_tensors)
    if extended_dtypes:
        meta_fields[_EXTENDED_DTYPE_META_KEY] = extended_dtypes
    Path(tensors_path).parent.mkdir(parents=True, exist_ok=True)
    if encoded_tensors:
        save_file(encoded_tensors, tensors_path)
    with open(meta_path, "w") as f:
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

    flat_tensors: dict[str, np.ndarray] = {}
    if Path(tensors_path).exists():
        flat_tensors = load_file(tensors_path)

    if not Path(meta_path).exists():
        raise FileNotFoundError(f"Checkpoint metadata not found: {meta_path}")

    with open(meta_path) as f:
        meta_fields = json.load(f)

    extended_dtypes = meta_fields.pop(_EXTENDED_DTYPE_META_KEY, None)
    if extended_dtypes is not None:
        if not isinstance(extended_dtypes, Mapping):
            raise TypeError(
                f"Invalid {_EXTENDED_DTYPE_META_KEY!r} metadata: {type(extended_dtypes).__name__}."
            )
        flat_tensors = _decode_safetensors_payload(flat_tensors, extended_dtypes)

    return _unflatten_worker_state(flat_tensors, meta_fields)
