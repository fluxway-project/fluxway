"""JAX TensorBackend and zero-copy JAXViewWrapper implementation."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from math import prod
import sys
import threading
from typing import Any

import numpy as np

from fluxway.common.coherence.allocation import AllocationDescriptor
from fluxway.common.coherence.types import PhysicalMutability
from fluxway.common.tensor.backend.base import (
    DeviceMemoryStats,
    TensorBackend,
    _unwrap_ragged,
    jax_allocation_descriptor,
)
from fluxway.common.tensor.dlpack import (
    DLPackObject,
    _get_cupy_module,
    ensure_dlpack_compatible_ndarray,
    is_torch_tensor,
    normalize_device_str,
    prepare_torch_for_dlpack,
)
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.tensor.protocol import is_transport_tensor


class JaxBackend(TensorBackend):
    _default_device: str | None = None

    def __init__(self, default_device: str | None = None):
        import jax
        import jax.numpy as jnp

        self._jnp = jnp
        self._jax = jax
        self._enable_x64 = jax.enable_x64
        if default_device is not None:
            try:
                self._default_device: str | None = normalize_device_str(default_device)
            except ValueError as exc:
                raise ValueError(
                    f"JaxBackend.default_device is invalid ({default_device!r}): {exc}"
                ) from exc
        else:
            self._default_device = None
        _register_jax_view_pytree()
        from fluxway.common.tensor.transport_tensor import (
            register_transport_tensor_jax_pytree,
        )

        register_transport_tensor_jax_pytree()

    def initialize_worker_runtime(self) -> None:
        if self._default_device is not None and self._default_device.startswith("cuda"):
            devices = [d for d in self._jax.devices() if d.platform in ("cuda", "gpu")]
            if not devices:
                raise RuntimeError(
                    f"JaxBackend(default_device={self._default_device!r}) requested "
                    "but no JAX GPU devices are available."
                )

    def _x64_scope(self):
        return self._enable_x64()

    def _resolve_device(self, device: str | None) -> Any:
        if device is None:
            return None
        if isinstance(device, self._jax.Device):
            return device
        raw = device.strip().lower()
        if ":" in raw:
            platform_raw, idx_str = raw.split(":", 1)
            try:
                idx = int(idx_str)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid JAX device index in selector {device!r}."
                ) from exc
            if idx < 0:
                raise ValueError(f"Invalid JAX device index in selector {device!r}.")
            platform = "gpu" if platform_raw == "cuda" else platform_raw
            devices = self._jax.devices(platform)
            for dev in devices:
                if int(dev.id) == idx:
                    return dev
            raise ValueError(f"Unknown JAX device selector: {device!r}.")
        platform = "gpu" if raw == "cuda" else raw
        # A concrete device in the active JAX context disambiguates a platform.
        preferred = self._jax.config.jax_default_device
        if isinstance(preferred, self._jax.Device) and preferred.platform == platform:
            return preferred
        devices = self._jax.devices(platform)
        if len(devices) == 1:
            return devices[0]
        raise ValueError(
            f"JAX device selector must resolve to exactly one device: {device!r}."
        )

    def name(self) -> str:
        return "jax"

    @property
    def default_device(self) -> str:
        preferred = self._jax.config.jax_default_device
        if isinstance(preferred, self._jax.Device):
            if preferred.platform in ("cuda", "gpu"):
                return f"cuda:{int(preferred.id)}"
            return "cpu"
        if self._default_device is not None:
            return self._default_device
        default_platform = self._jax.default_backend()
        if default_platform in ("cuda", "gpu"):
            return "cuda"
        return "cpu"

    @contextmanager
    def host_scope(self):
        cpu_devices = self._jax.devices("cpu")
        with self._jax.default_device(cpu_devices[0]):
            yield

    def empty_cache(self) -> None:
        self._jax.clear_caches()

    def memory_stats(self) -> DeviceMemoryStats:
        dev_str = self.default_device
        if not dev_str.startswith("cuda"):
            return DeviceMemoryStats(backend=self.name(), device=dev_str)
        devices = (
            self._jax.local_devices(backend="gpu")
            if dev_str == "cuda"
            else [self._resolve_device(dev_str)]
        )
        stats = [device.memory_stats() for device in devices]

        def total(key: str) -> int | None:
            if not stats or any(
                values is None or key not in values for values in stats
            ):
                return None
            return sum(int(values[key]) for values in stats)

        return DeviceMemoryStats(
            backend=self.name(),
            device=dev_str,
            allocated_bytes=total("bytes_in_use"),
            reserved_bytes=total("bytes_reserved"),
            peak_allocated_bytes=total("peak_bytes_in_use")
            if len(stats) == 1
            else None,
            limit_bytes=total("bytes_limit"),
        )

    def allocation_descriptor(self, value: Any) -> AllocationDescriptor:
        if not isinstance(value, self._jax.Array):
            return super().allocation_descriptor(value)
        return jax_allocation_descriptor(value)

    def readonly_view(self, value: Any) -> Any:
        if not isinstance(value, self._jax.Array):
            return super().readonly_view(value)
        return value

    def resolve_dtype(self, dtype: Any) -> Any:
        return DTypeRegistry.to_numpy_dtype(dtype)

    def compile_callable(
        self, func: Callable[..., Any], **kwargs: Any
    ) -> Callable[..., Any]:
        return self._jax.jit(func, **kwargs)

    def lookup_mesh_devices(self, mesh: Any, coords: tuple[Any, ...]) -> Any:
        return self.as_tensor(mesh.device_ids)[coords]

    def finalize_mutable_buffer(self, buf: Any) -> Any:
        if is_torch_tensor(buf):
            prepared = prepare_torch_for_dlpack(
                buf, operation="DirectPlacement JAX finalize"
            )
            return self._jax.dlpack.from_dlpack(prepared)
        return self.as_tensor(buf)

    def requires_static_shapes(self) -> bool:
        # JaxBackend always traces through ``jax.jit``; capacity
        # bucketing is required to keep recompilation rate bounded.
        return True

    def asarray(
        self, x: Any, *, copy: bool | None = None, device: str | None = None
    ) -> Any:
        resolved_device = self._resolve_device(device)

        coherent_readonly = is_transport_tensor(x) and x.is_readonly
        if coherent_readonly:
            payload_values = x.payload.values
            if isinstance(payload_values, self._jax.Array):
                x = payload_values
            elif x.physical_mutability is PhysicalMutability.PROVEN_WRITABLE:
                x = x.dlpack_values_for_consumer()
            elif copy is False:
                x.dlpack_values_for_consumer()
            else:
                x = x.flat_values
                coherent_readonly = False
        else:
            x = _unwrap_ragged(x)

        if isinstance(x, self._jax.Array):
            if resolved_device is not None and x.device != resolved_device:
                if copy is False:
                    raise ValueError(
                        "JaxBackend.asarray(copy=False) cannot change device domains."
                    )
                with self._x64_scope():
                    return self._jax.device_put(x, resolved_device)
            if copy:
                with self._x64_scope():
                    return self._jnp.array(x, copy=True)
            return x

        if (
            hasattr(x, "flags")
            and hasattr(x.flags, "c_contiguous")
            and not x.flags.c_contiguous
        ):
            if copy is False:
                raise ValueError(
                    "jax zero-copy conversion requires a contiguous source."
                )
            if hasattr(x, "__cuda_array_interface__"):
                cp = _get_cupy_module()
                if cp is None:
                    raise RuntimeError(
                        "Contiguous CUDA array conversion requires CuPy."
                    )
                x = cp.ascontiguousarray(x)
            else:
                x = np.ascontiguousarray(x)

        with self._x64_scope():
            if copy is True and isinstance(x, np.ndarray):
                return self._jnp.array(x, copy=True, device=resolved_device)
            if (
                hasattr(x, "flags")
                and hasattr(x.flags, "writeable")
                and not x.flags.writeable
                and not coherent_readonly
            ):
                if copy is False:
                    raise BufferError(
                        "Cannot export readonly array with copy=False without a "
                        "proven writable allocation."
                    )
                return self._jnp.asarray(x, device=resolved_device)
            if isinstance(x, np.ndarray):
                x = ensure_dlpack_compatible_ndarray(x)
            elif is_torch_tensor(x):
                x = prepare_torch_for_dlpack(x, operation="JAX DLPack import")
            if hasattr(x, "__dlpack__"):
                return self._jax.dlpack.from_dlpack(
                    x, device=resolved_device, copy=copy
                )
            if hasattr(x, "__cuda_array_interface__"):
                cp = _get_cupy_module()
                if cp is None:
                    raise RuntimeError("CUDA array-interface JAX import requires CuPy.")
                cp_view = cp.asarray(x)
                if not cp_view.flags.c_contiguous:
                    if copy is False:
                        raise ValueError(
                            "jax zero-copy conversion requires a contiguous CUDA source."
                        )
                    cp_view = cp.ascontiguousarray(cp_view)
                return self._jax.dlpack.from_dlpack(
                    cp_view, device=resolved_device, copy=copy
                )
            if copy is False:
                raise TypeError(
                    f"jax zero-copy conversion does not support {type(x).__name__}."
                )
            return self._jnp.asarray(x, device=resolved_device)

    def tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        with self._x64_scope():
            return self._jnp.array(
                data,
                dtype=self.resolve_dtype(dtype),
                device=self._resolve_device(device),
            )

    def as_tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        with self._x64_scope():
            return self._jnp.asarray(
                data,
                dtype=self.resolve_dtype(dtype),
                device=self._resolve_device(device),
            )

    def to_numpy(self, tensor: Any) -> Any:
        return ensure_dlpack_compatible_ndarray(np.array(tensor))

    def zeros(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        with self._x64_scope():
            return self._jnp.zeros(
                shape,
                dtype=self.resolve_dtype(dtype),
                device=self._resolve_device(device),
            )

    def ones(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        with self._x64_scope():
            return self._jnp.ones(
                shape,
                dtype=self.resolve_dtype(dtype),
                device=self._resolve_device(device),
            )

    def full(
        self, shape: Any, fill_value: Any, dtype: Any = None, device: str | None = None
    ) -> Any:
        with self._x64_scope():
            return self._jnp.full(
                shape,
                fill_value,
                dtype=self.resolve_dtype(dtype),
                device=self._resolve_device(device),
            )

    def arange(
        self,
        start: int,
        end: int,
        step: int = 1,
        dtype: Any = None,
        device: str | None = None,
    ) -> Any:
        with self._x64_scope():
            return self._jnp.arange(
                start,
                end,
                step,
                dtype=self.resolve_dtype(dtype),
                device=self._resolve_device(device),
            )

    def cat(self, tensors: list[Any], dim: int = 0) -> Any:
        with self._x64_scope():
            return self._jnp.concatenate(tensors, axis=dim)

    def stack(self, tensors: list[Any], dim: int = 0) -> Any:
        with self._x64_scope():
            return self._jnp.stack(tensors, axis=dim)

    def equal(self, x: Any, y: Any) -> bool:
        return bool(self._jnp.array_equal(x, y))

    def float32(self) -> Any:
        return self._jnp.float32

    def int32(self) -> Any:
        return self._jnp.int32

    def is_tensor(self, obj: Any) -> bool:
        return isinstance(obj, self._jnp.ndarray | np.ndarray | JAXViewWrapper)

    def is_scalar(self, obj: Any) -> bool:
        return self.is_tensor(obj) and obj.ndim == 0

    def dtype(self, tensor: Any) -> Any:
        return tensor.dtype

    def shape(self, tensor: Any) -> tuple[int, ...]:
        return tuple(int(d) for d in tensor.shape)

    def reshape(self, tensor: Any, shape: Any) -> Any:
        return self._jnp.reshape(tensor, shape)

    def size(self, tensor: Any) -> int:
        return tensor.size

    def cast(self, tensor: Any, dtype: Any) -> Any:
        with self._x64_scope():
            return tensor.astype(self.resolve_dtype(dtype))

    def item(self, tensor: Any) -> Any:
        return tensor.item()

    def unravel_index(self, indices: Any, shape: tuple[int, ...]) -> Any:
        return self._jnp.unravel_index(indices, shape)

    def floor_divide(self, x: Any, y: Any) -> Any:
        with self._x64_scope():
            return self._jnp.floor_divide(x, y)

    # --- Algebraic Ops ---
    def mod(self, x: Any, y: Any) -> Any:
        with self._x64_scope():
            return self._jnp.mod(x, y)

    def argsort(
        self, x: Any, dim: int = -1, descending: bool = False, stable: bool = False
    ) -> Any:
        return self._jnp.argsort(x, axis=dim, descending=descending, stable=stable)

    def print(self, fmt: str, **kwargs) -> None:
        self._jax.debug.print(fmt, **kwargs)

    def sort(
        self, x: Any, dim: int = -1, descending: bool = False, stable: bool = False
    ) -> tuple[Any, Any]:
        """Returns (sorted_values, indices)."""
        idx = self.argsort(x, dim, descending, stable=stable)
        val = self._jnp.take_along_axis(x, idx, axis=dim)
        return val, idx

    def gather(self, x: Any, dim: int, index: Any) -> Any:
        if x.shape[dim] == 0:
            with self._x64_scope():
                return self._jnp.zeros(index.shape, dtype=x.dtype)
        return self._jnp.take_along_axis(x, index, axis=dim)

    def take(self, x: Any, indices: Any) -> Any:
        if x.shape[0] == 0:
            indices_shape = getattr(indices, "shape", ())
            with self._x64_scope():
                return self._jnp.zeros(indices_shape + x.shape[1:], dtype=x.dtype)
        return x[indices]

    def select(self, x: Any, dim: int, index: int) -> Any:
        if x.shape[dim] == 0:
            new_shape = x.shape[:dim] + x.shape[dim + 1 :]
            with self._x64_scope():
                return self._jnp.zeros(new_shape, dtype=x.dtype)
        return self._jnp.take(x, index, axis=dim)

    def diff(self, x: Any, dim: int = -1) -> Any:
        with self._x64_scope():
            return self._jnp.diff(x, axis=dim)

    def unique(
        self,
        x: Any,
        return_index: bool = False,
        return_inverse: bool = False,
        return_counts: bool = False,
    ) -> Any:
        with self._x64_scope():
            return self._jnp.unique(
                x,
                return_index=return_index,
                return_inverse=return_inverse,
                return_counts=return_counts,
            )

    def sum(self, x: Any, dim: Any = None) -> Any:
        with self._x64_scope():
            return self._jnp.sum(x, axis=dim)

    def mean(self, x: Any) -> Any:
        with self._x64_scope():
            return self._jnp.mean(x)

    def max(self, x: Any) -> Any:
        with self._x64_scope():
            return self._jnp.max(x)

    def min(self, x: Any) -> Any:
        with self._x64_scope():
            return self._jnp.min(x)

    def where(self, condition: Any, x: Any, y: Any) -> Any:
        with self._x64_scope():
            return self._jnp.where(condition, x, y)

    def clip(self, x: Any, min_value: Any, max_value: Any) -> Any:
        with self._x64_scope():
            return self._jnp.clip(x, min_value, max_value)

    def repeat_interleave(
        self,
        x: Any,
        repeats: Any,
        dim: int | None = None,
        total_repeat_length: int | None = None,
    ) -> Any:
        with self._x64_scope():
            return self._jnp.repeat(
                x, repeats, axis=dim, total_repeat_length=total_repeat_length
            )

    def cumsum(self, x: Any, dim: int = 0) -> Any:
        with self._x64_scope():
            return self._jnp.cumsum(x, axis=dim)

    def nonzero(self, x: Any, *, size: Any = None, fill_value: Any = None) -> Any:
        return self._jnp.nonzero(x, size=size, fill_value=fill_value)

    def nonzero_1d(
        self, mask: Any, *, static_size: int | None = None, fill_value: int = -1
    ) -> Any:
        if static_size is not None:
            nz = self.nonzero(mask, size=static_size, fill_value=fill_value)
        else:
            nz = self.nonzero(mask)
        return self.reshape(nz[0], (-1,))

    def dynamic_slice(self, x: Any, start: Any, size: Any) -> Any:
        if isinstance(x, JAXViewWrapper):
            x = x.arr[x.slices]
        # Ensure start/size are tuples for JAX compatibility
        ndim = x.ndim
        if isinstance(start, int | float) or self.is_scalar(start):
            start = (start,) + (0,) * (ndim - 1)

        if (isinstance(size, int | float) or self.is_scalar(size)) and ndim == 1:
            size = (size,)

        return self._jax.lax.dynamic_slice(x, start, size)

    def bincount(self, x: Any, weights: Any | None = None, minlength: int = 0) -> Any:
        with self._x64_scope():
            return self._jnp.bincount(x, weights=weights, length=minlength)

    def get_dlpack_slice(self, tensor: Any, cursor: Any | None = None) -> Any:
        # returns a zero-copy wrapper for JAX
        return JAXViewWrapper(tensor, cursor) if cursor is not None else tensor

    def from_dlpack(self, dlpack_capsule: Any) -> Any:
        if isinstance(dlpack_capsule, np.ndarray):
            capsule_obj: Any = ensure_dlpack_compatible_ndarray(dlpack_capsule)
        elif is_torch_tensor(dlpack_capsule):
            capsule_obj = prepare_torch_for_dlpack(
                dlpack_capsule, operation="JAX DLPack import"
            )
        elif hasattr(dlpack_capsule, "__dlpack__"):
            capsule_obj = dlpack_capsule
        else:
            capsule_obj = DLPackObject(dlpack_capsule)
        with self._x64_scope():
            return self._jax.dlpack.from_dlpack(capsule_obj)

    def to_dlpack(self, x: Any) -> Any:
        return x.__dlpack__()

    def index_update(self, x: Any, indices: Any, values: Any) -> Any:
        return x.at[indices].set(values)

    @property
    def supports_zero_copy_view(self) -> bool:
        return True

    def get_contiguous_view(self, tensor: Any, offset: int, count: int) -> Any:
        return JAXViewWrapper(tensor, slice(offset, offset + count))


def _reconstruct_jax_array(np_array):
    import jax

    with jax.enable_x64():
        return jax.device_put(np_array)


class JAXViewWrapper:
    __slots__ = ("arr", "slices", "_shape", "_dtype", "_cached_sliced_arr")

    def __init__(self, arr, slices):
        self.arr = arr
        # Normalize integer prefix lengths to explicit slice(0, n, 1) so
        # __array_interface__, __jax_array__, __dlpack__, and __getitem__ agree.
        self.slices = slice(0, slices, 1) if isinstance(slices, int) else slices
        self._cached_sliced_arr: Any = None
        desc = {
            "shape": self.arr.shape,
            "strides": None,
            "data": (0, True),
            "typestr": self.arr.dtype.str,
        }
        self._apply_slicing(desc)
        self._shape = desc["shape"]
        self._dtype = self.arr.dtype
        _register_jax_view_pytree()

    @property
    def shape(self):
        return self._shape

    @property
    def ndim(self):
        return len(self._shape)

    @property
    def size(self):
        return prod(self._shape)

    @property
    def dtype(self):
        return self._dtype

    def __getitem__(self, key):
        return self._sliced_arr[key]

    def __jax_array__(self):
        return self._sliced_arr

    @property
    def __cuda_array_interface__(self):
        if not hasattr(self.arr, "__cuda_array_interface__"):
            raise AttributeError
        desc = self.arr.__cuda_array_interface__.copy()
        self._apply_slicing(desc)
        return desc

    @property
    def __array_interface__(self):
        if hasattr(self.arr, "devices") and any(
            d.platform != "cpu" for d in self.arr.devices()
        ):
            raise AttributeError
        if hasattr(self.arr, "__array_interface__"):
            desc = self.arr.__array_interface__.copy()
        elif hasattr(self.arr, "unsafe_buffer_pointer"):
            desc = {
                "shape": self.arr.shape,
                "typestr": self.arr.dtype.str,
                "data": (self.arr.unsafe_buffer_pointer(), True),
                "version": 3,
            }
        else:
            raise AttributeError
        self._apply_slicing(desc)
        return desc

    @property
    def _sliced_arr(self):
        if self._cached_sliced_arr is None:
            self._cached_sliced_arr = self.arr[self.slices]
        return self._cached_sliced_arr

    def __array__(self, *args, **kwargs):
        return np.asarray(self._sliced_arr, *args, **kwargs)

    def __dlpack__(
        self,
        stream: Any = None,
        *,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ):
        kwargs: dict[str, Any] = {"stream": stream}
        if max_version is not None:
            kwargs["max_version"] = max_version
        if dl_device is not None:
            kwargs["dl_device"] = dl_device
        if copy is not None:
            kwargs["copy"] = copy
        return self._sliced_arr.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self.arr.__dlpack_device__()

    def __reduce__(self):
        sliced_np = np.asarray(self._sliced_arr)
        return (_reconstruct_jax_array, (sliced_np,))

    def _apply_slicing(self, desc):
        shape = desc["shape"]
        strides = desc.get("strides")

        if strides is None:
            itemsize = self.arr.dtype.itemsize

            strides = []
            st = itemsize
            for d in reversed(shape):
                strides.append(st)
                st *= d
            strides = tuple(reversed(strides))

        if isinstance(self.slices, slice):
            key = (self.slices,)
        elif isinstance(self.slices, tuple | list):
            key = tuple(self.slices)
        else:
            raise ValueError(f"Unsupported slice type: {type(self.slices)}")

        new_shape = []
        new_strides = []
        ptr_offset = 0
        dim_idx = 0

        for k in key:
            if isinstance(k, int):
                d_len = shape[dim_idx]
                d_stride = strides[dim_idx]

                idx = k + d_len if k < 0 else k
                if idx < 0 or idx >= d_len:
                    raise IndexError(
                        f"Index {k} out of bounds for dim {dim_idx} size {d_len}"
                    )

                ptr_offset += idx * d_stride
                dim_idx += 1

            elif isinstance(k, slice):
                d_len = shape[dim_idx]
                d_stride = strides[dim_idx]

                start, stop, step = k.indices(d_len)

                if step > 0:
                    new_len = (stop - start + step - 1) // step
                    new_len = max(0, new_len)
                else:
                    new_len = len(range(start, stop, step))

                new_shape.append(new_len)
                new_strides.append(d_stride * step)

                ptr_offset += start * d_stride
                dim_idx += 1
            else:
                raise NotImplementedError(
                    f"Slice type {type(k)} not supported in JAX zero-copy view"
                )

        # Append remaining dims
        while dim_idx < len(shape):
            new_shape.append(shape[dim_idx])
            new_strides.append(strides[dim_idx])
            dim_idx += 1

        # Update desc
        desc["shape"] = tuple(new_shape)
        desc["strides"] = tuple(new_strides)

        ptr, readonly = desc["data"]
        desc["data"] = (ptr + ptr_offset, readonly)


_JAX_VIEW_PYTREE_REGISTERED = False
_JAX_VIEW_PYTREE_LOCK = threading.Lock()


def _register_jax_view_pytree() -> None:
    global _JAX_VIEW_PYTREE_REGISTERED
    if _JAX_VIEW_PYTREE_REGISTERED:
        return
    with _JAX_VIEW_PYTREE_LOCK:
        if _JAX_VIEW_PYTREE_REGISTERED:
            return
        jax = sys.modules.get("jax")
        if jax is None:
            return
        jax.tree_util.register_pytree_node(
            JAXViewWrapper,
            lambda w: ((w.arr,), w.slices),
            lambda slices, arr_tuple: JAXViewWrapper(arr_tuple[0], slices),
        )
        _JAX_VIEW_PYTREE_REGISTERED = True


_register_jax_view_pytree()
