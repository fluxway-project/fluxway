"""Abstract TensorBackend interface and ragged unwrapping helper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import numpy as np

from fluxway.common.coherence.allocation import AllocationDescriptor, AllocationIdentity
from fluxway.common.coherence.types import (
    CoherenceStateTransitionError,
    UnsupportedAllocationHandoffError,
)
from fluxway.common.tensor.dlpack import (
    _get_cupy_module,
    device_str_of,
    ensure_dlpack_compatible_ndarray,
    normalize_device_str,
    resolve_visible_cuda_device_index,
)
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.tensor.protocol import is_transport_tensor


@dataclass(frozen=True, slots=True)
class DeviceMemoryStats:
    """Non-synchronizing framework allocator memory snapshot."""

    backend: str
    device: str
    allocated_bytes: int | None = None
    reserved_bytes: int | None = None
    peak_allocated_bytes: int | None = None
    limit_bytes: int | None = None

    @property
    def utilization_ratio(self) -> float | None:
        if (
            self.allocated_bytes is None
            or self.limit_bytes is None
            or self.limit_bytes <= 0
        ):
            return None
        return self.allocated_bytes / self.limit_bytes


def torch_allocation_descriptor(value: Any) -> AllocationDescriptor:
    """Shared SSOT allocation descriptor for contiguous PyTorch tensors."""
    if not value.is_contiguous():
        raise UnsupportedAllocationHandoffError(
            "torch allocation handoff requires a contiguous tensor."
        )
    storage = value.untyped_storage()
    root_address = int(storage.data_ptr())
    root_nbytes = int(storage.nbytes())
    view_address = int(value.data_ptr())
    view_nbytes = int(value.nelement() * value.element_size())
    return AllocationDescriptor(
        AllocationIdentity(
            "torch",
            str(value.device),
            root_address,
            root_nbytes,
            view_address,
            view_nbytes,
        ),
        storage,
    )


def jax_allocation_descriptor(value: Any) -> AllocationDescriptor:
    """Shared SSOT allocation descriptor for single-buffer JAX arrays."""
    address = int(value.unsafe_buffer_pointer())
    nbytes = int(value.nbytes)
    device = str(next(iter(value.devices()))) if hasattr(value, "devices") else "jax"
    return AllocationDescriptor(
        AllocationIdentity("jax", device, address, nbytes, address, nbytes),
        value,
    )


def torch_readonly_view(value: Any) -> Any:
    """Return a detached view when autograd is enabled, avoiding unnecessary wrappers."""
    return value.detach() if getattr(value, "requires_grad", False) else value


def _unwrap_ragged(x: Any) -> Any:
    """Unwrap one level of ragged/sparse tensor to its underlying dense data."""
    if is_transport_tensor(x):
        return x.flat_values
    flat = getattr(x, "flat_values", None)
    if flat is not None and not callable(flat):
        return flat
    values = getattr(x, "values", None)
    if (
        values is not None
        and not callable(values)
        and not isinstance(x, (dict, list, tuple))
    ):
        return values
    return x


class TensorBackend(ABC):
    """Abstract interface for tensor operations across different frameworks.

    This class defines a unified API for common tensor operations like creation,
    manipulation, and mathematical functions, enabling backend-agnostic code.
    """

    @property
    def default_device(self) -> str:
        return "cpu"

    def staging_device(self, value: Any) -> str | None:
        """Target device for transport staging; None preserves the payload's native device."""
        del value
        return None

    def device_of(self, value: Any) -> str:
        return device_str_of(value)

    def host_scope(self) -> AbstractContextManager[None]:
        if self.default_device != "cpu":
            raise NotImplementedError(f"{self.name()} cannot plan on the host")
        return nullcontext()

    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def empty_cache(self) -> None:
        """Release unused memory held by this backend's caching allocator."""
        pass

    def memory_stats(self) -> DeviceMemoryStats:
        """Return non-synchronizing framework allocator memory statistics."""
        return DeviceMemoryStats(backend=self.name(), device=self.default_device)

    @abstractmethod
    def from_dlpack(self, dlpack_capsule: Any) -> Any:
        """Create a tensor from a DLPack capsule."""
        pass

    @abstractmethod
    def to_dlpack(self, x: Any) -> Any:
        """Create a DLPack capsule from a tensor."""
        pass

    def allocation_descriptor(self, value: Any) -> AllocationDescriptor:
        raise UnsupportedAllocationHandoffError(
            f"backend {self.name()!r} cannot prove allocation identity for "
            f"{type(value).__name__}."
        )

    def readonly_view(self, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            view = value.view()
            view.flags.writeable = False
            return ensure_dlpack_compatible_ndarray(view)
        raise CoherenceStateTransitionError(
            f"backend {self.name()!r} cannot enforce readonly access for "
            f"{type(value).__name__}."
        )

    @abstractmethod
    def resolve_dtype(self, dtype: Any) -> Any:
        """Resolve any framework dtype representation into this backend's native dtype."""
        pass

    def initialize_worker_runtime(self) -> None:
        """Warm up or validate worker-local runtime state prior to backend publication."""
        return None

    def compile_cache_key(self) -> tuple[Any, ...]:
        """Cache key identifying this backend's compilation mode."""
        return (self.name(),)

    def compile_callable(
        self, func: Callable[..., Any], **kwargs: Any
    ) -> Callable[..., Any]:
        """Optionally compile *func* according to this backend's execution policy."""
        del kwargs
        return func

    @abstractmethod
    def lookup_mesh_devices(self, mesh: Any, coords: tuple[Any, ...]) -> Any:
        """Vectorized DeviceMesh coordinate -> physical rank lookup."""
        pass

    def finalize_mutable_buffer(self, buf: Any) -> Any:
        """Transfer ownership of a mutable staging buffer to this compute backend."""
        return buf

    def requires_static_shapes(self) -> bool:
        """Whether downstream pipelines must produce static-shape buffers.

        Backends that wrap a tracing/compilation engine (jax.jit,
        torch.compile) need padded capacity buffers so traces are
        reused across varying batch sizes.  Pure eager backends (numpy,
        cupy, torch eager) can run on dynamic shapes directly and skip
        padding entirely on both send and receive sides.

        Default is False; backends override to opt-in.
        """
        return False

    @abstractmethod
    def asarray(
        self, x: Any, *, copy: bool | None = None, device: str | None = None
    ) -> Any:
        """Convert a foreign tensor with an explicit copy policy."""
        ...

    def asarray_tree(
        self, tree: Any, *, copy: bool | None = None, device: str | None = None
    ) -> Any:
        """Recursively convert all leaf tensors with one copy policy."""
        if isinstance(tree, dict):
            return {
                k: self.asarray_tree(v, copy=copy, device=device)
                for k, v in tree.items()
            }
        if isinstance(tree, list):
            return [self.asarray_tree(v, copy=copy, device=device) for v in tree]
        if isinstance(tree, tuple) and hasattr(tree, "_fields"):
            return type(tree)(
                *(self.asarray_tree(v, copy=copy, device=device) for v in tree)
            )
        if isinstance(tree, tuple):
            return tuple(self.asarray_tree(v, copy=copy, device=device) for v in tree)
        return self.asarray(tree, copy=copy, device=device)

    @abstractmethod
    def tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        pass

    @abstractmethod
    def as_tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        pass

    @abstractmethod
    def to_numpy(self, tensor: Any) -> Any:
        pass

    @abstractmethod
    def zeros(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        pass

    @abstractmethod
    def ones(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        pass

    @abstractmethod
    def full(
        self, shape: Any, fill_value: Any, dtype: Any = None, device: str | None = None
    ) -> Any:
        pass

    @abstractmethod
    def arange(
        self,
        start: int,
        end: int,
        step: int = 1,
        dtype: Any = None,
        device: str | None = None,
    ) -> Any:
        pass

    @abstractmethod
    def cat(self, tensors: list[Any], dim: int = 0) -> Any:
        pass

    @abstractmethod
    def stack(self, tensors: list[Any], dim: int = 0) -> Any:
        pass

    @abstractmethod
    def equal(self, x: Any, y: Any) -> bool:
        pass

    @abstractmethod
    def float32(self) -> Any:
        pass

    @abstractmethod
    def int32(self) -> Any:
        pass

    @abstractmethod
    def is_tensor(self, obj: Any) -> bool:
        pass

    @abstractmethod
    def dtype(self, tensor: Any) -> Any:
        pass

    @abstractmethod
    def shape(self, tensor: Any) -> tuple[int, ...]:
        pass

    @abstractmethod
    def size(self, tensor: Any) -> int:
        """Returns the total number of elements in the tensor."""
        pass

    @abstractmethod
    def print(self, fmt: str, **kwargs) -> None:
        """Backend-safe print (e.g., jax.debug.print)."""
        pass

    @abstractmethod
    def cast(self, tensor: Any, dtype: Any) -> Any:
        """Casts the tensor to the specified dtype."""
        pass

    @abstractmethod
    def item(self, tensor: Any) -> Any:
        pass

    @abstractmethod
    def reshape(self, tensor: Any, shape: tuple[int, ...]) -> Any:
        pass

    @abstractmethod
    def unravel_index(self, indices: Any, shape: tuple[int, ...]) -> Any:
        """Converts flat indices into tuple of coordinate arrays."""
        pass

    @abstractmethod
    def is_scalar(self, obj: Any) -> bool:
        """Check if obj is a scalar tensor (ndim == 0)."""
        pass

    @abstractmethod
    def floor_divide(self, x: Any, y: Any) -> Any:
        pass

    # --- Algebraic / Vectorized Ops ---
    @abstractmethod
    def mod(self, x: Any, y: Any) -> Any:
        pass

    @abstractmethod
    def argsort(
        self, x: Any, dim: int = -1, descending: bool = False, stable: bool = False
    ) -> Any:
        pass

    @abstractmethod
    def sort(
        self, x: Any, dim: int = -1, descending: bool = False, stable: bool = False
    ) -> tuple[Any, Any]:
        """Returns (sorted_values, indices)"""
        pass

    @abstractmethod
    def gather(self, x: Any, dim: int, index: Any) -> Any:
        pass

    @abstractmethod
    def take(self, x: Any, indices: Any) -> Any:
        """Flattened take/gather"""
        pass

    @abstractmethod
    def select(self, x: Any, dim: int, index: int) -> Any:
        """Select a single slice along a dimension (x.select(dim, index) or x[:, index])"""
        pass

    @abstractmethod
    def diff(self, x: Any, dim: int = -1) -> Any:
        pass

    @abstractmethod
    def unique(
        self,
        x: Any,
        return_index: bool = False,
        return_inverse: bool = False,
        return_counts: bool = False,
    ) -> Any:
        """Returns the unique elements of the input tensor."""
        pass

    @abstractmethod
    def sum(self, x: Any, dim: Any = None) -> Any:
        pass

    @abstractmethod
    def mean(self, x: Any) -> Any:
        pass

    @abstractmethod
    def max(self, x: Any) -> Any:
        pass

    @abstractmethod
    def min(self, x: Any) -> Any:
        pass

    @abstractmethod
    def where(self, condition: Any, x: Any, y: Any) -> Any:
        pass

    @abstractmethod
    def clip(self, x: Any, min_value: Any, max_value: Any) -> Any:
        """Clamp tensor elements into [min_value, max_value] without full temporary buffers."""
        pass

    @abstractmethod
    def repeat_interleave(
        self,
        x: Any,
        repeats: Any,
        dim: int | None = None,
        total_repeat_length: int | None = None,
    ) -> Any:
        pass

    @abstractmethod
    def cumsum(self, x: Any, dim: int = 0) -> Any:
        pass

    @abstractmethod
    def nonzero(self, x: Any, *, size: Any = None, fill_value: Any = None) -> Any:
        pass

    def nonzero_1d(
        self, mask: Any, *, static_size: int | None = None, fill_value: int = -1
    ) -> Any:
        """Return a 1-D index tensor for truthy entries in *mask*."""
        del static_size, fill_value
        nz = self.nonzero(mask)
        idx = nz[0] if isinstance(nz, list | tuple) else nz
        return self.reshape(idx, (-1,))

    @abstractmethod
    def dynamic_slice(self, x: Any, start: Any, size: Any) -> Any:
        """Slice x starting at `start` with shape `size`. `start` can be a tensor."""
        pass

    @abstractmethod
    def bincount(self, x: Any, weights: Any | None = None, minlength: int = 0) -> Any:
        """Count occurrences of each value in array of non-negative ints."""
        pass

    @abstractmethod
    def get_dlpack_slice(self, tensor: Any, cursor: Any | None = None) -> Any:
        """
        Returns a DLPack-compatible object viewing a slice of the tensor without copying.
        Typically used for ragged/sparse transport optimization.
        """
        pass

    @abstractmethod
    def index_update(self, x: Any, indices: Any, values: Any) -> Any:
        """
        Perform indexed update: x[indices] = values.
        Returns the updated tensor (may be in-place for some backends).
        """
        pass

    @property
    def supports_zero_copy_view(self) -> bool:
        return False

    def get_contiguous_view(self, tensor: Any, offset: int, count: int) -> Any:
        return tensor[offset : offset + count]


def infer_common_device(
    tensors: Iterable[Any],
    backend: TensorBackend,
    *,
    default: str | None = None,
) -> str:
    """Resolve the single coherent device across *tensors*, rejecting mixed non-CPU devices."""
    non_cpu: str | None = None
    saw_tensor = False
    for item in tensors:
        if item is None:
            continue
        if not (
            hasattr(item, "shape")
            or hasattr(item, "device")
            or hasattr(item, "__dlpack__")
        ):
            continue
        saw_tensor = True
        dev = normalize_device_str(backend.device_of(item))
        if dev != "cpu":
            if non_cpu is not None and non_cpu != dev:
                raise ValueError(
                    f"Mixed accelerator devices are not supported: {non_cpu!r} vs {dev!r}."
                )
            non_cpu = dev
    if non_cpu is not None:
        return non_cpu
    if not saw_tensor and default is not None:
        return normalize_device_str(default)
    return "cpu"


def normalize_backend_family(backend_name: str) -> str:
    """Normalize backend names (e.g. 'hybrid_cpu_only', 'hybrid_gpu_avail') to family via SSOT."""
    from fluxway.common.tensor.backend.registry import TensorBackendRegistry

    return TensorBackendRegistry.normalize_family(backend_name)


def target_domain_for_backend(backend_name: str, device_str: str) -> str:
    """Resolve mutable staging buffer domain ('torch', 'cupy', or 'numpy') for a backend/device."""
    is_cuda = normalize_device_str(device_str).startswith("cuda")
    family = normalize_backend_family(backend_name)
    if family == "torch" or (family == "jax" and is_cuda):
        return "torch"
    if family == "hybrid" and is_cuda:
        return "cupy"
    return "numpy"


def allocate_mutable_buffer(
    shape: tuple[int, ...],
    dtype: Any,
    *,
    zero_init: bool,
    device_str: str,
    backend_name: str,
) -> Any:
    """Layer-0 SSOT allocating a writable contiguous staging buffer for any backend/device."""
    spec = DTypeRegistry.resolve(dtype)
    normalized_dev = normalize_device_str(device_str)
    domain = target_domain_for_backend(backend_name, normalized_dev)
    if domain == "torch":
        import torch

        torch_dtype = DTypeRegistry.to_torch_dtype(spec, torch)
        resolved_dev = (
            f"cuda:{resolve_visible_cuda_device_index(normalized_dev)}"
            if normalized_dev.startswith("cuda")
            else "cpu"
        )
        return (
            torch.zeros(shape, dtype=torch_dtype, device=resolved_dev)
            if zero_init
            else torch.empty(shape, dtype=torch_dtype, device=resolved_dev)
        )
    if domain == "cupy":
        cupy = _get_cupy_module()
        if cupy is None:
            raise RuntimeError("CuPy staging buffer allocation requires CuPy.")
        dev_idx = resolve_visible_cuda_device_index(normalized_dev)
        with cupy.cuda.Device(dev_idx):
            return (
                cupy.zeros(shape, dtype=spec.numpy_dtype)
                if zero_init
                else cupy.empty(shape, dtype=spec.numpy_dtype)
            )
    return (
        np.zeros(shape, dtype=spec.numpy_dtype)
        if zero_init
        else np.empty(shape, dtype=spec.numpy_dtype)
    )
