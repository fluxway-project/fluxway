"""Abstract TensorBackend interface and ragged unwrapping helper."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from fluxway.common.coherence.allocation import AllocationDescriptor, AllocationIdentity
from fluxway.common.coherence.types import (
    CoherenceStateTransitionError,
    UnsupportedAllocationHandoffError,
)
from fluxway.common.tensor.dlpack import ensure_dlpack_compatible_ndarray
from fluxway.common.tensor.protocol import is_transport_tensor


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

    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def empty_cache(self) -> None:
        """Release unused memory held by this backend's caching allocator."""
        pass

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

    # ------------------------------------------------------------------
    # Capability flags (used to avoid string-based backend dispatch)
    # ------------------------------------------------------------------
    @property
    def is_jax(self) -> bool:
        """True if this backend uses JAX tracing semantics (JIT, static shapes)."""
        return False

    @property
    def is_torch(self) -> bool:
        """True if this backend uses PyTorch (eager / torch.compile)."""
        return False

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

    def asarray_with_lease(
        self, value: Any, *, copy: bool | None = None, device: str | None = None
    ) -> tuple[Any, Any | None]:
        if not is_transport_tensor(value):
            return self.asarray(value, copy=copy, device=device), None
        lease = value.acquire_consumer_lease()
        try:
            return self.asarray(value, copy=copy, device=device), lease
        except BaseException:
            lease.cancel()
            raise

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
    def shape(self, tensor: Any) -> Any:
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
    def unique_consecutive(
        self, x: Any, return_inverse: bool = False, return_counts: bool = False
    ) -> Any:
        """
        Returns unique elements that are consecutive.
        Similar to torch.unique_consecutive.
        """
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

    @abstractmethod
    def dynamic_slice(self, x: Any, start: Any, size: Any) -> Any:
        """Slice x starting at `start` with shape `size`. `start` can be a tensor."""
        pass

    @abstractmethod
    def dynamic_slice_in_dim(self, x: Any, start: Any, size: int, axis: int = 0) -> Any:
        """Slice x along a specific axis starting at `start` with length `size`."""
        pass

    @abstractmethod
    def dynamic_slice_update(self, x: Any, update: Any, start: Any) -> Any:
        """Update x starting at `start` with `update`. Returns updated tensor."""
        pass

    @abstractmethod
    def bincount(self, x: Any, weights: Any | None = None, minlength: int = 0) -> Any:
        """Count occurrences of each value in array of non-negative ints."""
        pass

    @abstractmethod
    def vmap(self, fun: Any, in_axes: Any = 0, out_axes: Any = 0) -> Any:
        """Vectorizing map."""
        pass

    @abstractmethod
    def tree_map(self, fun: Any, tree: Any) -> Any:
        """Maps fun over pytree leaves."""
        pass

    @abstractmethod
    def tree_flatten(self, tree: Any) -> tuple[list[Any], Any]:
        """Flatten a pytree into (leaves_list, treedef)."""
        pass

    @abstractmethod
    def tile(self, x: Any, dims: tuple[int, ...]) -> Any:
        """Constructs a new tensor by repeating input."""
        pass

    @abstractmethod
    def scan(self, f: Any, init: Any, xs: Any, length: int | None = None) -> Any:
        """
        Scans a function over leading array axes while carrying along state.

        Args:
            f: Function of the form (carry, x) -> (carry, y)
            init: Initial carry value
            xs: Input arrays to scan over
            length: Optional length of scan (if xs is None)

        Returns:
            (final_carry, stacked_outputs)
        """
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
