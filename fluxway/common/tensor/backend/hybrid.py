"""Hybrid CPU (NumPy + Numba JIT) / GPU (CuPy) TensorBackend."""

from __future__ import annotations

import operator
import threading
from functools import wraps
from typing import Any

import numpy as np

from fluxway.common.coherence.allocation import AllocationDescriptor, AllocationIdentity
from fluxway.common.coherence.types import UnsupportedAllocationHandoffError
from fluxway.common.runtime.numba_runtime import call_numba_cached
from fluxway.common.tensor.backend.base import TensorBackend, _unwrap_ragged
from fluxway.common.tensor.dlpack import (
    DLPackObject,
    _adopt_dlpack_cpu,
    _is_torch_tensor,
    ensure_cpu_serializable,
    ensure_dlpack_compatible_ndarray,
    force_writable,
    prepare_dlpack_input,
    strip_dlpack_ndarray_subclass,
    torch_to_dlpack,
)
from fluxway.common.tensor.dtype import (
    DLDeviceType,
    DTypeRegistry,
    is_gpu_device_type,
)


# --- Numba JIT helpers (CPU acceleration) ---
_NUMBA_AVAILABLE = False
# Keep parallel-launch overhead out of small routing batches.  This is an
# execution threshold only; modulo semantics remain owned by TensorBackend.
_NUMBA_MODULO_MIN_SIZE = 1 << 17

try:
    import numba as _numba

    _NUMBA_AVAILABLE = True

    def _cached_numba_kernel(**options):
        def decorate(function):
            dispatcher = _numba.jit(**options)(function)

            @wraps(function)
            def call(*args):
                return call_numba_cached(dispatcher, *args)

            return call

        return decorate

    @_cached_numba_kernel(nopython=True, cache=True)
    def _numba_bincount_loop(x, out):
        """Increment out[x[i]] for each element. Caller must zero *out* first."""
        for i in range(x.shape[0]):
            idx = x[i]
            if 0 <= idx < out.shape[0]:
                out[idx] += 1

    @_cached_numba_kernel(nopython=True, cache=True)
    def _numba_bincount_weighted_loop(x, weights, out):
        """Like _numba_bincount_loop but adds weights[i] instead of 1."""
        for i in range(x.shape[0]):
            idx = x[i]
            if 0 <= idx < out.shape[0]:
                out[idx] += weights[i]

    @_cached_numba_kernel(nopython=True, cache=True)
    def _numba_cumsum_loop(x, out):
        """1-D prefix sum. Caller allocates *out*."""
        if x.shape[0] == 0:
            return
        out[0] = x[0]
        for i in range(1, x.shape[0]):
            out[i] = out[i - 1] + x[i]

    @_cached_numba_kernel(nopython=True, cache=True)
    def _numba_take_loop(data, indices, out):
        """1-D gather: out[i] = data[indices[i]]."""
        for i in range(indices.shape[0]):
            out[i] = data[indices[i]]

    @_cached_numba_kernel(nopython=True, parallel=True, nogil=True, cache=True)
    def _numba_modulo_loop(values, partition_count, out):
        """Compute integer modulo into *out* with a dtype-matched divisor.

        The caller must pass ``partition_count`` as a NumPy scalar matching
        ``values.dtype``.  In particular, passing a Python ``int`` for a
        ``uint64`` array makes Numba lower the divisor as signed and produces
        incorrect results for keys above ``2**63 - 1``.
        """
        values_flat = values.reshape(-1)
        out_flat = out.reshape(-1)
        for index in _numba.prange(values_flat.size):
            out_flat[index] = values_flat[index] % partition_count

except ImportError:
    pass


class HybridBackend(TensorBackend):
    """Hybrid backend: NumPy + optional Numba JIT (CPU) | CuPy (GPU).

    Device selection follows the "compute follows data" principle:
    - Factory methods (zeros/ones/arange/tensor/as_tensor) accept an explicit
      ``device`` parameter ('cpu' or 'gpu') that determines where the tensor lives.
    - Compute methods (argsort/bincount/cumsum/…) dispatch on the runtime type of
      their input arrays (np.ndarray → CPU path, cp.ndarray → GPU path).  No
      global device state is consulted, so CPU and GPU tensors can coexist in the
      same process without interference.
    """

    def __init__(self, default_device: str = "cpu", enable_numba_jit: bool = True):
        if default_device not in ("cpu", "cuda", "gpu"):
            raise ValueError(
                "HybridBackend.default_device must be 'cpu' or 'cuda', "
                f"got {default_device!r}."
            )
        if default_device == "gpu":
            default_device = "cuda"
        self._cp = None
        self._torch = None
        self._use_jit = enable_numba_jit and _NUMBA_AVAILABLE
        self._default_device = default_device
        self._worker_runtime_initialization_lock = threading.Lock()
        self._worker_runtime_initialized = False

        try:
            import torch  # pyrefly: ignore [missing-import]

            self._torch = torch
        except ImportError:
            pass

        try:
            import cupy as cp

            cp.cuda.runtime.getDeviceCount()
            self._cp = cp
        except Exception as exc:
            if default_device in ("gpu", "cuda"):
                raise RuntimeError(
                    f"HybridBackend(default_device={default_device!r}) requested "
                    f"but CuPy/CUDA is not available: {exc}"
                ) from exc

    @property
    def default_device(self) -> str:
        return self._default_device

    def initialize_worker_runtime(self) -> None:
        if self._worker_runtime_initialized:
            return
        with self._worker_runtime_initialization_lock:
            if self._worker_runtime_initialized:
                return
            if self._default_device == "cuda":
                self._initialize_cuda_worker_runtime()
            elif self._use_jit:
                self._initialize_numba_worker_runtime()
            self._worker_runtime_initialized = True

    def _initialize_cuda_worker_runtime(self) -> None:
        if self._cp is None:
            raise RuntimeError("CUDA worker runtime initialization requires CuPy.")
        values = self._cp.arange(2, dtype=self._cp.int32)
        is_strictly_increasing = self._cp.min(values[1:] > values[:-1])
        if not bool(is_strictly_increasing):
            raise RuntimeError(
                "CUDA worker runtime initialization produced an invalid ordering."
            )
        self._cp.cuda.Stream.null.synchronize()

    @staticmethod
    def _initialize_numba_worker_runtime() -> None:
        indices = np.asarray([0, 2, 1], dtype=np.intp)
        counts = np.zeros(3, dtype=np.int64)
        _numba_bincount_loop(indices, counts)

        weights = np.asarray([1.0, 2.0, 3.0], dtype=np.float32)
        weighted_counts = np.zeros(3, dtype=np.float32)
        _numba_bincount_weighted_loop(indices, weights, weighted_counts)

        cumulative_input = np.asarray([1, 2, 3], dtype=np.int64)
        cumulative_output = np.empty_like(cumulative_input)
        _numba_cumsum_loop(cumulative_input, cumulative_output)

        source = np.asarray([4, 5, 6], dtype=np.int64)
        taken = np.empty(2, dtype=np.int64)
        _numba_take_loop(source, np.asarray([2, 0], dtype=np.int64), taken)

    def _lib(self, device: str):
        """Return the array library for *device* ('cpu' or 'gpu')."""
        if device in ("gpu", "cuda"):
            if self._cp is None:
                raise RuntimeError("GPU requested but CuPy / CUDA is not available.")
            return self._cp
        return np

    def _lib_for(self, x: Any):
        """Return the library matching the runtime type of *x*."""
        if self._cp is not None and isinstance(x, self._cp.ndarray):
            return self._cp
        return np

    # ------------------------------------------------------------------
    # Identity
    # ------------------------------------------------------------------
    def name(self) -> str:
        return "hybrid_gpu_avail" if self._cp is not None else "hybrid_cpu_only"

    def empty_cache(self) -> None:
        if self._cp is not None:
            self._cp.get_default_memory_pool().free_all_blocks()
            self._cp.get_default_pinned_memory_pool().free_all_blocks()

    def allocation_descriptor(self, value: Any) -> AllocationDescriptor:
        if hasattr(value, "unsafe_buffer_pointer") and hasattr(value, "nbytes"):
            pointer = int(value.unsafe_buffer_pointer())
            nbytes = int(value.nbytes)
            return AllocationDescriptor(
                AllocationIdentity(
                    "jax",
                    str(value.device),
                    pointer,
                    nbytes,
                    pointer,
                    nbytes,
                ),
                value,
            )
        if self._torch is not None and isinstance(value, self._torch.Tensor):
            if not value.is_contiguous():
                raise UnsupportedAllocationHandoffError(
                    "torch allocation handoff requires a contiguous tensor."
                )
            storage = value.untyped_storage()
            return AllocationDescriptor(
                AllocationIdentity(
                    "torch",
                    str(value.device),
                    int(storage.data_ptr()),
                    int(storage.nbytes()),
                    int(value.data_ptr()),
                    int(value.nelement() * value.element_size()),
                ),
                storage,
            )
        if isinstance(value, np.ndarray):
            if not (value.flags.c_contiguous or value.flags.f_contiguous):
                raise UnsupportedAllocationHandoffError(
                    "numpy allocation handoff requires a contiguous array."
                )
            owner = value
            while isinstance(owner.base, np.ndarray):
                owner = owner.base
            root_address = int(owner.__array_interface__["data"][0])
            view_address = int(value.__array_interface__["data"][0])
            return AllocationDescriptor(
                AllocationIdentity(
                    "numpy",
                    "cpu",
                    root_address,
                    owner.nbytes,
                    view_address,
                    value.nbytes,
                ),
                owner,
            )
        if self._cp is not None and isinstance(value, self._cp.ndarray):
            if not (value.flags.c_contiguous or value.flags.f_contiguous):
                raise UnsupportedAllocationHandoffError(
                    "cupy allocation handoff requires a contiguous array."
                )
            memory = value.data.mem
            return AllocationDescriptor(
                AllocationIdentity(
                    "cupy",
                    f"cuda:{int(value.device.id)}",
                    int(memory.ptr),
                    int(memory.size),
                    int(value.data.ptr),
                    int(value.nbytes),
                ),
                memory,
            )
        return super().allocation_descriptor(value)

    @staticmethod
    def _wrap_cpu_result(arr: Any) -> Any:
        if isinstance(arr, np.ndarray):
            return ensure_dlpack_compatible_ndarray(arr)
        return arr

    def resolve_dtype(self, dtype: Any) -> Any:
        return DTypeRegistry.to_numpy_dtype(dtype)

    def readonly_view(self, value: Any) -> Any:
        if hasattr(value, "unsafe_buffer_pointer") and hasattr(value, "nbytes"):
            return value
        if self._torch is not None and isinstance(value, self._torch.Tensor):
            return value
        if self._cp is not None and isinstance(value, self._cp.ndarray):
            return value
        return super().readonly_view(value)

    def asarray(
        self, x: Any, *, copy: bool | None = None, device: str | None = None
    ) -> Any:
        """Zero-copy adopt foreign tensor into this HybridBackend's target device domain."""
        if copy is not True and device is None:
            raise ValueError(
                "HybridBackend.asarray requires an explicit device unless copy=True."
            )
        target_device = device or self._default_device
        if target_device not in ("cpu", "gpu", "cuda"):
            raise ValueError(
                f"HybridBackend.asarray device must be 'cpu' or 'cuda', got {device!r}."
            )
        target_is_gpu = target_device in ("gpu", "cuda")
        cp_mod = self._cp
        if target_is_gpu and cp_mod is None:
            raise RuntimeError(
                "CUDA array adoption requires CuPy and an available CUDA runtime."
            )

        x = _unwrap_ragged(x)

        if isinstance(x, np.ndarray):
            if target_is_gpu:
                if copy is False:
                    raise ValueError(
                        "HybridBackend.asarray(copy=False) cannot convert CPU data to CUDA."
                    )
                assert cp_mod is not None
                return cp_mod.array(x)
            return self._wrap_cpu_result(x.copy() if copy else x)
        if cp_mod is not None and isinstance(x, cp_mod.ndarray):
            if target_is_gpu:
                return x.copy() if copy else x
            if copy is False:
                raise ValueError(
                    "HybridBackend.asarray(copy=False) cannot convert CUDA data to CPU."
                )
            return self._wrap_cpu_result(cp_mod.asnumpy(x))

        if hasattr(x, "__dlpack__"):
            source_device, _ = x.__dlpack_device__()
            if source_device != int(DLDeviceType.CPU) and not is_gpu_device_type(
                source_device
            ):
                raise ValueError(f"unsupported DLPack source device {source_device}")
            source_is_gpu = is_gpu_device_type(source_device)
            if copy is False and source_is_gpu != target_is_gpu:
                raise ValueError(
                    "HybridBackend.asarray(copy=False) cannot change device domains."
                )
            if not target_is_gpu and source_is_gpu:
                return self._wrap_cpu_result(ensure_cpu_serializable(x))
            if target_is_gpu:
                assert cp_mod is not None
                if not source_is_gpu:
                    return cp_mod.array(_adopt_dlpack_cpu(x))
                result = cp_mod.from_dlpack(x)
                return result.copy() if copy else result
            result = _adopt_dlpack_cpu(x)
            return self._wrap_cpu_result(result.copy() if copy else result)

        if copy is False:
            raise TypeError(
                f"hybrid zero-copy conversion does not support {type(x).__name__}."
            )
        if target_is_gpu:
            assert cp_mod is not None
            return cp_mod.array(x)
        return self._wrap_cpu_result(np.array(x))

    # ------------------------------------------------------------------
    # Creation / conversion
    # ------------------------------------------------------------------
    def tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        resolved_dtype = self.resolve_dtype(dtype)
        lib = self._lib(device or self._default_device)
        if lib is np:
            return self._wrap_cpu_result(
                np.array(data, dtype=resolved_dtype, copy=True)
            )
        return lib.array(data, dtype=resolved_dtype)

    def as_tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        resolved_dtype = self.resolve_dtype(dtype)
        if device is None:
            if isinstance(data, np.ndarray):
                return self._wrap_cpu_result(
                    force_writable(
                        data
                        if resolved_dtype is None
                        else np.asarray(data, dtype=resolved_dtype)
                    )
                )
            if self._cp is not None and isinstance(data, self._cp.ndarray):
                return (
                    data
                    if resolved_dtype is None
                    else self._cp.asarray(data, dtype=resolved_dtype)
                )
        lib = self._lib(device or self._default_device)
        if lib is np:
            if self._cp is not None and isinstance(data, self._cp.ndarray):
                data = self._cp.asnumpy(data)
            elif self._cp is not None and hasattr(data, "__cuda_array_interface__"):
                data = self._cp.asarray(data).get()
            return self._wrap_cpu_result(
                force_writable(np.asarray(data, dtype=resolved_dtype))
            )
        return lib.asarray(data, dtype=resolved_dtype)

    def to_numpy(self, tensor: Any) -> Any:
        if isinstance(tensor, np.ndarray):
            return self._wrap_cpu_result(tensor)
        if self._cp is not None and isinstance(tensor, self._cp.ndarray):
            return self._wrap_cpu_result(self._cp.asnumpy(tensor))
        return self._wrap_cpu_result(ensure_cpu_serializable(tensor))

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------
    def zeros(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        return self._wrap_cpu_result(
            self._lib(device or self._default_device).zeros(
                shape, dtype=self.resolve_dtype(dtype)
            )
        )

    def ones(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        return self._wrap_cpu_result(
            self._lib(device or self._default_device).ones(
                shape, dtype=self.resolve_dtype(dtype)
            )
        )

    def full(
        self, shape: Any, fill_value: Any, dtype: Any = None, device: str | None = None
    ) -> Any:
        return self._wrap_cpu_result(
            self._lib(device or self._default_device).full(
                shape, fill_value, dtype=self.resolve_dtype(dtype)
            )
        )

    def arange(
        self,
        start: int,
        end: int,
        step: int = 1,
        dtype: Any = None,
        device: str | None = None,
    ) -> Any:
        return self._wrap_cpu_result(
            self._lib(device or self._default_device).arange(
                start, end, step, dtype=self.resolve_dtype(dtype)
            )
        )

    # ------------------------------------------------------------------
    # Shape / dtype / metadata
    # ------------------------------------------------------------------
    def is_tensor(self, obj: Any) -> bool:
        if self._cp is not None and isinstance(obj, self._cp.ndarray):
            return True
        return isinstance(obj, np.ndarray)

    def is_scalar(self, obj: Any) -> bool:
        if self._cp is not None and isinstance(obj, self._cp.ndarray):
            return obj.ndim == 0
        return isinstance(obj, np.ndarray) and obj.ndim == 0

    def dtype(self, tensor: Any) -> Any:
        return tensor.dtype

    def shape(self, tensor: Any) -> Any:
        return tensor.shape

    def size(self, tensor: Any) -> int:
        return tensor.size

    def cast(self, tensor: Any, dtype: Any) -> Any:
        return self._wrap_cpu_result(tensor.astype(self.resolve_dtype(dtype)))

    def item(self, tensor: Any) -> Any:
        return tensor.item()

    def reshape(self, tensor: Any, shape: tuple[int, ...]) -> Any:
        return self._wrap_cpu_result(self._lib_for(tensor).reshape(tensor, shape))

    def unravel_index(self, indices: Any, shape: tuple[int, ...]) -> Any:
        return self._lib_for(indices).unravel_index(indices, shape)

    def float32(self) -> Any:
        return np.float32

    def int32(self) -> Any:
        return np.int32

    def equal(self, x: Any, y: Any) -> bool:
        lib = self._lib_for(x)
        return bool(lib.array_equal(x, y))

    # ------------------------------------------------------------------
    # Concat / stack
    # ------------------------------------------------------------------
    def cat(self, tensors: list[Any], dim: int = 0) -> Any:
        lib = self._lib_for(tensors[0]) if tensors else np
        return self._wrap_cpu_result(lib.concatenate(tensors, axis=dim))

    def stack(self, tensors: list[Any], dim: int = 0) -> Any:
        lib = self._lib_for(tensors[0]) if tensors else np
        return self._wrap_cpu_result(lib.stack(tensors, axis=dim))

    # ------------------------------------------------------------------
    # Arithmetic / element-wise
    # ------------------------------------------------------------------
    def floor_divide(self, x: Any, y: Any) -> Any:
        return self._wrap_cpu_result(self._lib_for(x).floor_divide(x, y))

    def mod(self, x: Any, y: Any) -> Any:
        lib = self._lib_for(x)
        if (
            lib is np
            and self._use_jit
            and isinstance(x, np.ndarray)
            and x.flags.c_contiguous
            and x.size >= _NUMBA_MODULO_MIN_SIZE
            and DTypeRegistry.resolve(x.dtype).is_integer
            and (
                (isinstance(y, int) and not isinstance(y, bool))
                or (isinstance(y, np.integer) and np.result_type(x.dtype, y) == x.dtype)
            )
        ):
            partition_count = operator.index(y)
            if partition_count > 0:
                dtype_limits = np.iinfo(x.dtype)
                if partition_count <= dtype_limits.max:
                    plain_x = strip_dlpack_ndarray_subclass(x)
                    divisor = np.asarray(partition_count, dtype=plain_x.dtype)[()]
                    out = np.empty_like(plain_x)
                    _numba_modulo_loop(plain_x, divisor, out)
                    return out
        return self._wrap_cpu_result(lib.mod(x, y))

    def where(self, condition: Any, x: Any, y: Any) -> Any:
        if self._cp is not None and (
            isinstance(condition, self._cp.ndarray)
            or isinstance(x, self._cp.ndarray)
            or isinstance(y, self._cp.ndarray)
        ):
            condition_arg = (
                condition
                if isinstance(condition, self._cp.ndarray)
                else self._cp.asarray(condition)
            )
            x_arg = x if not isinstance(x, np.ndarray) else self._cp.asarray(x)
            y_arg = y if not isinstance(y, np.ndarray) else self._cp.asarray(y)
            return self._cp.where(condition_arg, x_arg, y_arg)
        return self._wrap_cpu_result(np.where(condition, x, y))

    # ------------------------------------------------------------------
    # Reduction
    # ------------------------------------------------------------------
    def sum(self, x: Any, dim: Any = None) -> Any:
        return self._wrap_cpu_result(self._lib_for(x).sum(x, axis=dim))

    def mean(self, x: Any) -> Any:
        return self._wrap_cpu_result(self._lib_for(x).mean(x))

    def max(self, x: Any) -> Any:
        return self._wrap_cpu_result(self._lib_for(x).max(x))

    def min(self, x: Any) -> Any:
        return self._wrap_cpu_result(self._lib_for(x).min(x))

    def cumsum(self, x: Any, dim: int = 0) -> Any:
        if self._cp is not None and isinstance(x, self._cp.ndarray):
            return self._cp.cumsum(x, axis=dim)
        out_dtype = DTypeRegistry.cumsum_output_dtype(x.dtype)
        if (
            self._use_jit
            and x.ndim == 1
            and dim in (0, -1)
            and DTypeRegistry.is_numba_supported(x.dtype)
        ):
            plain_x = strip_dlpack_ndarray_subclass(x)
            out = np.empty(plain_x.shape, dtype=out_dtype)
            _numba_cumsum_loop(plain_x, out)
            return self._wrap_cpu_result(out)
        return self._wrap_cpu_result(np.cumsum(x, axis=dim, dtype=out_dtype))

    # ------------------------------------------------------------------
    # Sorting / indexing
    # ------------------------------------------------------------------
    def argsort(
        self, x: Any, dim: int = -1, descending: bool = False, stable: bool = False
    ) -> Any:
        kind = "stable" if stable else None
        lib = self._lib_for(x)
        if not descending or x.ndim == 0:
            return lib.argsort(x, axis=dim, kind=kind)
        if dim < -x.ndim or dim >= x.ndim:
            raise np.exceptions.AxisError(dim, x.ndim)
        axis = dim + x.ndim if dim < 0 else dim
        axis_len = x.shape[axis]
        if axis_len == 0:
            return lib.argsort(x, axis=axis, kind=kind)
        flipped = lib.flip(x, axis=axis)
        flipped_indices = lib.argsort(flipped, axis=axis, kind=kind)
        return (axis_len - 1) - lib.flip(flipped_indices, axis=axis)

    def sort(
        self, x: Any, dim: int = -1, descending: bool = False, stable: bool = False
    ) -> tuple[Any, Any]:
        idx = self.argsort(x, dim, descending, stable=stable)
        lib = self._lib_for(x)
        return self._wrap_cpu_result(lib.take_along_axis(x, idx, axis=dim)), idx

    def gather(self, x: Any, dim: int, index: Any) -> Any:
        lib = self._lib_for(x)
        if x.shape[dim] == 0:
            return self._wrap_cpu_result(lib.zeros(index.shape, dtype=x.dtype))
        return self._wrap_cpu_result(lib.take_along_axis(x, index, axis=dim))

    def take(self, x: Any, indices: Any) -> Any:
        if self._cp is not None and isinstance(x, self._cp.ndarray):
            if x.ndim > 0 and x.shape[0] == 0:
                indices_shape = getattr(indices, "shape", ())
                return self._cp.zeros(indices_shape + x.shape[1:], dtype=x.dtype)
            return x[indices]
        if x.ndim > 0 and x.shape[0] == 0:
            indices_shape = getattr(indices, "shape", ())
            return self._wrap_cpu_result(
                np.zeros(indices_shape + x.shape[1:], dtype=x.dtype)
            )
        if (
            self._use_jit
            and x.ndim == 1
            and isinstance(indices, np.ndarray)
            and indices.ndim == 1
            and DTypeRegistry.is_numba_supported(x.dtype)
            and DTypeRegistry.resolve(indices.dtype).is_integer
        ):
            if indices.size == 0:
                return self._wrap_cpu_result(np.empty(indices.shape, dtype=x.dtype))
            n = x.shape[0]
            min_idx = int(indices.min())
            max_idx = int(indices.max())
            if min_idx < -n or max_idx >= n:
                raise IndexError(
                    f"index out of bounds for axis 0 with size {n} "
                    f"(min={min_idx}, max={max_idx})."
                )
            if min_idx >= 0:
                plain_x = strip_dlpack_ndarray_subclass(x)
                plain_idx = strip_dlpack_ndarray_subclass(indices)
                out = np.empty(plain_idx.shape, dtype=plain_x.dtype)
                _numba_take_loop(plain_x, plain_idx, out)
                return self._wrap_cpu_result(out)
        return self._wrap_cpu_result(np.take(x, indices, axis=0))

    def select(self, x: Any, dim: int, index: int) -> Any:
        lib = self._lib_for(x)
        if x.shape[dim] == 0:
            new_shape = x.shape[:dim] + x.shape[dim + 1 :]
            return self._wrap_cpu_result(lib.zeros(new_shape, dtype=x.dtype))
        return self._wrap_cpu_result(lib.take(x, index, axis=dim))

    def diff(self, x: Any, dim: int = -1) -> Any:
        return self._wrap_cpu_result(self._lib_for(x).diff(x, axis=dim))

    def bincount(self, x: Any, weights: Any | None = None, minlength: int = 0) -> Any:
        if self._cp is not None and isinstance(x, self._cp.ndarray):
            return self._cp.bincount(x, weights=weights, minlength=minlength)
        if minlength < 0:
            raise ValueError("'minlength' must not be negative")
        raw_x = strip_dlpack_ndarray_subclass(np.asarray(x))
        if raw_x.ndim != 1:
            raise ValueError("object too deep for desired array")
        if raw_x.size > 0:
            min_val = int(raw_x.min())
            max_val = int(raw_x.max())
            if min_val < 0:
                raise ValueError("'list' argument must have no negative elements")
            if max_val > np.iinfo(np.intp).max:
                raise OverflowError(
                    f"bincount index {max_val} exceeds platform intp maximum."
                )
            n_out = max(max_val + 1, minlength)
        else:
            n_out = minlength
        host_x = np.asarray(raw_x, dtype=np.intp)
        if weights is not None:
            w_arr = strip_dlpack_ndarray_subclass(np.asarray(weights))
            if w_arr.ndim != 1 or w_arr.shape[0] != host_x.shape[0]:
                raise ValueError("The weights and list don't have the same length.")
            out_dtype = DTypeRegistry.bincount_weight_output_dtype(w_arr.dtype)
            if self._use_jit and DTypeRegistry.is_numba_supported(w_arr.dtype):
                out = np.zeros(n_out, dtype=out_dtype)
                _numba_bincount_weighted_loop(host_x, w_arr, out)
                return self._wrap_cpu_result(out)
            res = np.bincount(
                host_x,
                weights=w_arr.astype(np.float64, copy=False),
                minlength=minlength,
            )
            if res.dtype != out_dtype:
                res = res.astype(out_dtype, copy=False)
            return self._wrap_cpu_result(res)
        if self._use_jit:
            out = np.zeros(n_out, dtype=np.int64)
            _numba_bincount_loop(host_x, out)
            return out
        return np.bincount(host_x, minlength=minlength)

    def repeat_interleave(
        self,
        x: Any,
        repeats: Any,
        dim: int | None = None,
        total_repeat_length: int | None = None,
    ) -> Any:
        lib = self._lib_for(x)
        if (
            self._cp is not None
            and lib is self._cp
            and isinstance(repeats, self._cp.ndarray)
            and repeats.ndim == 1
        ):
            if x.ndim != 1 or dim not in (None, 0):
                raise ValueError(
                    "CuPy vector repeat requires a 1D input and dim=None or dim=0."
                )
            if total_repeat_length is None:
                total_repeat_length = int(self._cp.sum(repeats).item())
            if x.shape[0] == 0:
                return self._cp.zeros((total_repeat_length,), dtype=x.dtype)
            boundaries = self._cp.cumsum(repeats)
            positions = self._cp.arange(total_repeat_length, dtype=self._cp.int32)
            source_indices = self._cp.searchsorted(boundaries, positions, side="right")
            valid = source_indices < x.shape[0]
            safe_indices = self._cp.where(valid, source_indices, 0)
            return self._cp.where(valid, x[safe_indices], 0)

        result = lib.repeat(x, repeats, axis=dim)
        if total_repeat_length is not None:
            repeat_dim = dim if dim is not None else 0
            actual_len = result.shape[repeat_dim]
            if actual_len < total_repeat_length:
                pad_shape = list(result.shape)
                pad_shape[repeat_dim] = total_repeat_length - actual_len
                padding = lib.zeros(pad_shape, dtype=result.dtype)
                result = lib.concatenate([result, padding], axis=repeat_dim)
            elif actual_len > total_repeat_length:
                slices = [slice(None)] * result.ndim
                slices[repeat_dim] = slice(0, total_repeat_length)
                result = result[tuple(slices)]
        return self._wrap_cpu_result(result)

    def nonzero(self, x: Any, *, size: Any = None, fill_value: Any = None) -> Any:
        lib = self._lib_for(x)
        result = lib.nonzero(x)
        if size is not None:
            padded = []
            for arr in result:
                if arr.size < size:
                    pad_len = size - arr.size
                    pad_val = fill_value if fill_value is not None else 0
                    pad = lib.full(pad_len, pad_val, dtype=arr.dtype)
                    padded.append(lib.concatenate([arr, pad]))
                else:
                    padded.append(arr[:size])
            result = tuple(padded)
        return result

    # ------------------------------------------------------------------
    # Dynamic slicing
    # ------------------------------------------------------------------
    def dynamic_slice(self, x: Any, start: Any, size: Any) -> Any:
        slices = []
        for s, l in zip(start, size, strict=True):
            if self.is_scalar(s):
                s = int(s)
            if self.is_scalar(l):
                l = int(l)
            slices.append(slice(int(s), int(s) + int(l)))
        return self._wrap_cpu_result(x[tuple(slices)])

    def dynamic_slice_in_dim(self, x: Any, start: Any, size: int, axis: int = 0) -> Any:
        if self.is_scalar(start):
            start = int(start)
        slices = [slice(None)] * x.ndim
        slices[axis] = slice(int(start), int(start) + size)
        return self._wrap_cpu_result(x[tuple(slices)])

    def dynamic_slice_update(self, x: Any, update: Any, start: Any) -> Any:
        if isinstance(start, int):
            x[start : start + update.shape[0]] = update
        elif isinstance(start, list | tuple):
            sl = [slice(s, s + update.shape[i]) for i, s in enumerate(start)]
            x[tuple(sl)] = update
        elif self.is_scalar(start):
            s = int(start)
            x[s : s + update.shape[0]] = update
        else:
            raise NotImplementedError(f"Unsupported start type: {type(start)}")
        return x

    # ------------------------------------------------------------------
    # Unique
    # ------------------------------------------------------------------
    def unique_consecutive(
        self, x: Any, return_inverse: bool = False, return_counts: bool = False
    ) -> Any:
        lib = self._lib_for(x)
        mask = lib.concatenate([lib.array([True]), x[1:] != x[:-1]])
        uniques = self._wrap_cpu_result(x[mask])
        if not return_inverse and not return_counts:
            return uniques

        outputs: list[Any] = [uniques]
        if return_inverse:
            outputs.append(lib.cumsum(mask) - 1)
        if return_counts:
            indices = lib.flatnonzero(mask)
            appended = lib.concatenate([indices, lib.array([len(x)])])
            outputs.append(lib.diff(appended))
        return tuple(outputs)

    def unique(
        self,
        x: Any,
        return_index: bool = False,
        return_inverse: bool = False,
        return_counts: bool = False,
    ) -> Any:
        lib = self._lib_for(x)
        res = lib.unique(
            x,
            return_index=return_index,
            return_inverse=return_inverse,
            return_counts=return_counts,
        )
        if isinstance(res, tuple):
            return (self._wrap_cpu_result(res[0]), *res[1:])
        return self._wrap_cpu_result(res)

    # ------------------------------------------------------------------
    # Tile / index update
    # ------------------------------------------------------------------
    def tile(self, x: Any, dims: tuple[int, ...]) -> Any:
        return self._wrap_cpu_result(self._lib_for(x).tile(x, dims))

    def index_update(self, x: Any, indices: Any, values: Any) -> Any:
        x[indices] = values
        return x

    # ------------------------------------------------------------------
    # Print
    # ------------------------------------------------------------------
    def print(self, fmt: str, **kwargs) -> None:
        print(fmt.format(**kwargs))

    # ------------------------------------------------------------------
    # Functional: vmap / tree / scan
    # ------------------------------------------------------------------
    def vmap(self, fun: Any, in_axes: Any = 0, out_axes: Any = 0) -> Any:
        backend = self

        def vmap_fn(*args):
            if isinstance(in_axes, int):
                batch_size = args[0].shape[in_axes]
            elif isinstance(in_axes, tuple):
                for a, ax in zip(args, in_axes, strict=True):
                    if ax is not None:
                        batch_size = a.shape[ax]
                        break
                else:
                    raise ValueError("No vmapped axis found in in_axes")
            else:
                batch_size = args[0].shape[0]

            results = []
            for i in range(batch_size):
                vmapped_args = []
                for j, arg in enumerate(args):
                    if not backend.is_tensor(arg):
                        vmapped_args.append(arg)
                        continue
                    if isinstance(in_axes, int):
                        ax = in_axes
                    elif isinstance(in_axes, tuple):
                        ax = in_axes[j] if j < len(in_axes) else 0
                    else:
                        ax = 0
                    if ax is None:
                        vmapped_args.append(arg)
                    else:
                        idx = [slice(None)] * arg.ndim
                        idx[ax] = i
                        vmapped_args.append(arg[tuple(idx)])
                results.append(fun(*vmapped_args))

            out_axis = out_axes if isinstance(out_axes, int) else 0
            return backend.stack(results, dim=out_axis)

        return vmap_fn

    def tree_map(self, fun: Any, tree: Any) -> Any:
        # Pure-Python pytree map; HybridBackend does not depend on JAX.
        if isinstance(tree, dict):
            return {k: self.tree_map(fun, v) for k, v in tree.items()}
        if isinstance(tree, list):
            return [self.tree_map(fun, v) for v in tree]
        if isinstance(tree, tuple):
            return type(tree)(self.tree_map(fun, v) for v in tree)
        return fun(tree)

    def tree_flatten(self, tree: Any) -> tuple[list[Any], Any]:
        # Pure-Python flatten producing a flat leaves list. The second
        # element is a structural placeholder (top-level container type).
        leaves: list[Any] = []

        def _walk(node: Any) -> None:
            if isinstance(node, dict):
                for v in node.values():
                    _walk(v)
            elif isinstance(node, list | tuple):
                for v in node:
                    _walk(v)
            else:
                leaves.append(node)

        _walk(tree)
        return leaves, type(tree)

    def scan(self, f: Any, init: Any, xs: Any, length: int | None = None) -> Any:
        carry = init
        ys = []
        if xs is None:
            if length is None:
                raise ValueError("length must be provided if xs is None")
            xs_iter = range(length)
        else:
            if self.is_tensor(xs):
                xs_iter = xs
            else:
                raise NotImplementedError("Tuple xs scan not fully supported yet")
        for x_item in xs_iter:
            carry, y = f(carry, x_item)
            ys.append(y)
        if not ys:
            return carry, []
        return carry, self.stack(ys)

    # ------------------------------------------------------------------
    # DLPack interop -- zero-copy
    # ------------------------------------------------------------------
    @property
    def supports_zero_copy_view(self) -> bool:
        return True  # Both NumPy and CuPy support zero-copy DLPack

    def get_contiguous_view(self, tensor: Any, offset: int, count: int) -> Any:
        return self._wrap_cpu_result(tensor[offset : offset + count])

    def get_dlpack_slice(self, tensor: Any, cursor: Any | None = None) -> Any:
        sliced = tensor[cursor] if cursor is not None else tensor
        prepared = prepare_dlpack_input(sliced)
        dev_type, dev_id = prepared.__dlpack_device__()
        return DLPackObject(prepared.__dlpack__(), device=(dev_type, dev_id))

    def from_dlpack(self, dlpack_capsule: Any) -> Any:
        if hasattr(dlpack_capsule, "__dlpack_device__"):
            device_type, _ = dlpack_capsule.__dlpack_device__()
            capsule_obj: Any = dlpack_capsule
        else:
            capsule_obj = DLPackObject(dlpack_capsule)
            device_type, _ = capsule_obj.__dlpack_device__()
        if is_gpu_device_type(device_type):
            if self._cp is None:
                raise RuntimeError(
                    "GPU DLPack import requires CuPy and an available CUDA runtime."
                )
            return force_writable(self._cp.from_dlpack(capsule_obj))
        return force_writable(_adopt_dlpack_cpu(capsule_obj))

    def to_dlpack(self, x: Any) -> Any:
        if _is_torch_tensor(x):
            return torch_to_dlpack(x)
        return prepare_dlpack_input(x).__dlpack__()
