"""
Device Mesh Abstraction.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

import numpy as np

_INT32_MAX = np.iinfo(np.int32).max


def _coerce_device_ids(device_ids: Any) -> np.ndarray:
    """Validate topology IDs before converting them to Fluxway's int32 ABI."""

    raw = np.asarray(device_ids)
    for value in raw.reshape(-1).tolist():
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise TypeError("device_ids must contain integer ranks")
        rank = int(value)
        if rank < 0 or rank > _INT32_MAX:
            raise ValueError("device_ids must contain non-negative int32 ranks")
    return np.asarray(raw, dtype=np.int32)


class DeviceMesh:
    """
    DeviceMesh represents the topology of devices for distributed computation.

    It maps logical coordinates (axis names/indices) to physical device ranks.

    Attributes:
        shape (Tuple[int, ...]): The shape of the mesh (number of devices per axis).
        axis_names (Tuple[str, ...]): Names for each axis of the mesh.
        device_ids (np.ndarray): Physical device IDs (ranks), shaped like ``shape``.
    """

    _frozen: bool
    axis_map: dict[str, int] | MappingProxyType[str, int]
    size_map: dict[str, int] | MappingProxyType[str, int]
    _inverse_map: dict[int, tuple[int, ...]] | MappingProxyType[int, tuple[int, ...]]

    def __init__(
        self,
        axis_names: tuple[str, ...],
        device_shape: tuple[int, ...] | None = None,
        device_ids: Any | None = None,
    ):
        """
        Initialize a DeviceMesh.

        Args:
            axis_names: Tuple of names for each axis.
            device_shape: Optional tuple defining the dimensions of the mesh.
            device_ids: Optional physical device IDs.
                        A multi-dimensional array infers ``device_shape``.
                        A 1D array uses the supplied shape for reshaping.
        """
        self._frozen = False
        self._cached_hash: int | None = None
        self._axis_names = tuple(axis_names)
        if len(set(self._axis_names)) != len(self._axis_names):
            raise ValueError(
                f"DeviceMesh axis_names must be unique, got {self._axis_names!r}."
            )

        # Determine device_ids and shape
        if device_ids is not None:
            self.device_ids = _coerce_device_ids(device_ids)
            if device_shape is None:
                # Infer shape from device_ids
                if self.device_ids.ndim == 1:
                    # Default to 1D if it's a flat list and no shape provided
                    if len(self._axis_names) == 1:
                        self._shape = self.device_ids.shape
                    else:
                        raise ValueError(
                            "Cannot infer multi-dimensional shape from 1D device_ids "
                            f"without device_shape. axis_names: {self._axis_names}"
                        )
                else:
                    self._shape = tuple(self.device_ids.shape)
            else:
                # Shape provided, validate and reshape if needed
                self._shape = tuple(device_shape)
                expected_size = 1
                for s in self._shape:
                    expected_size *= s
                if self.device_ids.size != expected_size:
                    raise ValueError(
                        f"device_ids size {self.device_ids.size} does not match "
                        f"device_shape {self._shape}"
                    )
                self.device_ids = self.device_ids.reshape(self._shape)
        elif device_shape is not None:
            # Only shape provided, generate default IDs
            self._shape = tuple(device_shape)
            expected_size = 1
            for s in self._shape:
                expected_size *= s
            self.device_ids = np.arange(expected_size, dtype=np.int32).reshape(
                self._shape
            )
        else:
            raise ValueError("Either device_shape or device_ids must be provided.")

        if len(self.shape) != len(axis_names):
            raise ValueError(
                f"Shape {self.shape} and axis_names {axis_names} must have same length."
            )

        self.axis_map = dict(
            zip(self.axis_names, range(len(self.axis_names)), strict=True)
        )
        self.size_map = dict(zip(self.axis_names, self.shape, strict=True))

        # Inverse map: rank -> coordinates (cached)
        self._inverse_map = {}
        for multi_index, x in np.ndenumerate(self.device_ids):
            rank = int(x)
            if rank in self._inverse_map:
                raise ValueError(
                    f"DeviceMesh device_ids contains duplicate rank {rank}."
                )
            self._inverse_map[rank] = multi_index

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("frozen DeviceMesh cannot be modified")
        super().__setattr__(name, value)

    @property
    def is_frozen(self) -> bool:
        return self._frozen

    def copy(self) -> DeviceMesh:
        return DeviceMesh(
            axis_names=self.axis_names,
            device_shape=self.shape,
            device_ids=np.array(self.device_ids, dtype=np.int32, copy=True),
        )

    def frozen_copy(self) -> DeviceMesh:
        return self if self._frozen else self.copy().freeze()

    def freeze(self) -> DeviceMesh:
        if self._frozen:
            return self
        if not isinstance(self.device_ids, np.ndarray):
            raise TypeError("only host DeviceMesh instances can be frozen")
        self.device_ids.setflags(write=False)
        self.axis_map = MappingProxyType(dict(self.axis_map))
        self.size_map = MappingProxyType(dict(self.size_map))
        self._inverse_map = MappingProxyType(dict(self._inverse_map))
        self._frozen = True
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> DeviceMesh:
        if self._frozen:
            return self
        copied = self.copy()
        memo[id(self)] = copied
        return copied

    def __reduce__(self):
        return (
            _restore_device_mesh,
            (
                self.axis_names,
                self.shape,
                np.array(self.device_ids, dtype=np.int32, copy=True),
                self._frozen,
            ),
        )

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return self.device_ids.size

    @property
    def axis_names(self) -> tuple[str, ...]:
        return self._axis_names

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def get_axis_size(self, axis_name: str) -> int:
        """Get the size (number of devices) of the specified axis."""
        if axis_name not in self.size_map:
            raise ValueError(f"Axis {axis_name} not found in mesh {self.axis_names}")
        return self.size_map[axis_name]

    def get_coordinate(self, rank_id: int) -> tuple[int, ...]:
        """Get logical coordinates for a physical rank in the mesh."""
        if rank_id not in self._inverse_map:
            raise ValueError(f"Rank {rank_id} not found in mesh")
        return self._inverse_map[rank_id]

    def get_rank(self, coord: tuple[int, ...]) -> int:
        """Get the physical rank corresponding to logical coordinates."""
        if len(coord) != self.ndim:
            raise ValueError(
                f"Coordinate {coord} dim does not match mesh ndim {self.ndim}"
            )
        return int(self.device_ids[coord])

    def coordinate_to_device(self, coords: tuple[Any, ...]) -> Any:
        """Vectorized get_rank. coords elements can be tensors or numpy arrays."""
        from fluxway.common.tensor.backend import get_backend

        backend = get_backend()

        if backend.is_jax:
            return backend.as_tensor(self.device_ids)[coords]
        if backend.is_torch:
            coord_device: str | None = None
            for c in coords:
                if hasattr(c, "device"):
                    dev_str = backend.device_of(c)
                    if dev_str != "cpu":
                        coord_device = dev_str
                        break
            table = (
                backend.as_tensor(self.device_ids, device=coord_device)
                if coord_device is not None
                else backend.as_tensor(self.device_ids)
            )
            return table[coords]

        # device_ids is a small NumPy lookup table — always index on CPU,
        # then transfer result to device if the backend is on GPU.
        np_coords = tuple(
            backend.to_numpy(c) if hasattr(c, "shape") else c for c in coords
        )
        return backend.tensor(self.device_ids[np_coords], device="cpu")

    def unravel_index(self, ranks: Any) -> tuple[Any, ...]:
        """Convert physical ranks to multi-dimensional logical coordinates."""
        from fluxway.common.tensor.backend import get_backend

        return get_backend().unravel_index(ranks, self.shape)

    def flatten(self) -> list[int]:
        """Return a flattened list of physical device IDs."""
        if not isinstance(self.device_ids, np.ndarray):
            raise TypeError("DeviceMesh.flatten requires host device IDs")
        return self.device_ids.flatten().tolist()

    def __repr__(self) -> str:
        return f"DeviceMesh(shape={self.shape}, axis_names={self.axis_names})"

    def __hash__(self) -> int:
        if self._frozen:
            cached = self._cached_hash
            if cached is None:
                cached = hash((self.shape, self.axis_names, self.device_ids.tobytes()))
                object.__setattr__(self, "_cached_hash", cached)
            return cached
        return hash((self.shape, self.axis_names, self.device_ids.tobytes()))

    def __eq__(self, other):
        if not isinstance(other, DeviceMesh):
            return False
        return (
            self.shape == other.shape
            and self.axis_names == other.axis_names
            and np.array_equal(self.device_ids, other.device_ids)
        )


def _restore_device_mesh(
    axis_names: tuple[str, ...],
    shape: tuple[int, ...],
    device_ids: np.ndarray,
    frozen: bool,
) -> DeviceMesh:
    mesh = DeviceMesh(axis_names, shape, device_ids)
    return mesh.freeze() if frozen else mesh


# JAX Pytree Registration
try:
    import jax

    def _dm_flatten(v):
        children = (v.device_ids,)
        aux_data = (v.shape, v.axis_names)
        return children, aux_data

    def _dm_unflatten(aux_data, children):
        # Reconstruct without invoking __init__ (avoids numpy conversion of Tracers)
        obj = object.__new__(DeviceMesh)
        obj._frozen = False
        obj._shape, obj._axis_names = aux_data
        obj.device_ids = children[0]

        # Restore derived maps (static)
        obj.axis_map = dict(
            zip(obj.axis_names, range(len(obj.axis_names)), strict=True)
        )
        obj.size_map = dict(zip(obj.axis_names, obj.shape, strict=True))

        # _inverse_map relies on iterating device_ids.
        # If device_ids is a Tracer, we CANNOT iterate it.
        # So _inverse_map will be empty or invalid inside JIT.
        # _inverse_map is only used by scalar coordinate/rank methods.
        # Vectorized methods use backend tensor operations instead.
        # So it is safe to skip _inverse_map construction inside JIT.
        obj._inverse_map = {}
        obj._cached_hash = None

        return obj

    jax.tree_util.register_pytree_node(DeviceMesh, _dm_flatten, _dm_unflatten)
except ImportError:
    pass
