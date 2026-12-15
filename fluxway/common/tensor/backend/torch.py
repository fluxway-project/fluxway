"""PyTorch TensorBackend implementation."""

from __future__ import annotations

from typing import Any

import numpy as np

from fluxway.common.coherence.allocation import AllocationDescriptor, AllocationIdentity
from fluxway.common.coherence.types import UnsupportedAllocationHandoffError
from fluxway.common.tensor.backend.base import TensorBackend, _unwrap_ragged
from fluxway.common.tensor.dlpack import (
    DLPackObject,
    ensure_cpu_serializable,
    numpy_to_torch_cpu_zerocopy,
    torch_from_dlpack,
    torch_to_dlpack,
)
from fluxway.common.tensor.dtype import DTypeRegistry


class TorchBackend(TensorBackend):
    def __init__(self, compile: bool = False):
        import torch  # type: ignore

        self._torch = torch
        # When ``compile=True`` the user has opted into ``torch.compile``
        # (or any tracing/JIT path).  Communication will then bucket
        # send/receive shapes to capacity so the compiled graph is
        # reused across batches.  Default is False (pure eager).
        self._compile_enabled = compile

    def name(self) -> str:
        return "torch"

    def empty_cache(self) -> None:
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def allocation_descriptor(self, value: Any) -> AllocationDescriptor:
        if not isinstance(value, self._torch.Tensor):
            return super().allocation_descriptor(value)
        if not value.is_contiguous():
            raise UnsupportedAllocationHandoffError(
                "torch allocation handoff requires a contiguous tensor."
            )
        storage = value.untyped_storage()
        root_address = storage.data_ptr()
        root_nbytes = storage.nbytes()
        view_address = value.data_ptr()
        view_nbytes = value.nelement() * value.element_size()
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

    def readonly_view(self, value: Any) -> Any:
        if isinstance(value, self._torch.Tensor):
            return value
        return super().readonly_view(value)

    def resolve_dtype(self, dtype: Any) -> Any:
        return DTypeRegistry.to_torch_dtype(dtype, self._torch)

    @property
    def is_torch(self) -> bool:
        return True

    def requires_static_shapes(self) -> bool:
        return self._compile_enabled

    def _resolve_target_device(self, device: str | None) -> Any:
        if device is None:
            return None
        target = self._torch.device(device)
        if target.type == "cuda" and target.index is None:
            if self._torch.cuda.is_available():
                return self._torch.device("cuda", self._torch.cuda.current_device())
            return self._torch.device("cuda", 0)
        return target

    def asarray(
        self, x: Any, *, copy: bool | None = None, device: str | None = None
    ) -> Any:
        x = _unwrap_ragged(x)
        target_device = self._resolve_target_device(device)

        if isinstance(x, self._torch.Tensor):
            if target_device is not None and x.device != target_device:
                if copy is False:
                    raise ValueError(
                        "TorchBackend.asarray(copy=False) cannot change device domains."
                    )
                return x.to(device=target_device)
            return x.clone() if copy else x
        if isinstance(x, np.ndarray):
            result = numpy_to_torch_cpu_zerocopy(x, self._torch)
            if target_device is not None and result.device != target_device:
                if copy is False:
                    raise ValueError(
                        "TorchBackend.asarray(copy=False) cannot change device domains."
                    )
                return result.to(device=target_device)
            return result.clone() if copy else result
        if hasattr(x, "__dlpack__"):
            result = torch_from_dlpack(x, self._torch)
            if target_device is not None and result.device != target_device:
                if copy is False:
                    raise ValueError(
                        "TorchBackend.asarray(copy=False) cannot change device domains."
                    )
                return result.to(device=target_device)
            return result.clone() if copy else result
        if copy is False:
            raise TypeError(
                f"torch zero-copy conversion does not support {type(x).__name__}."
            )
        return self._torch.tensor(x, device=target_device)

    def tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        resolved_dtype = self.resolve_dtype(dtype)
        if isinstance(data, self._torch.Tensor):
            return data.to(dtype=resolved_dtype, device=device, copy=True)
        if isinstance(data, np.ndarray):
            needs_host_copy = not data.flags.writeable or any(
                stride < 0 for stride in data.strides
            )
            source = np.array(data, copy=True) if needs_host_copy else data
            converted = numpy_to_torch_cpu_zerocopy(source, self._torch)
            if needs_host_copy and (
                (resolved_dtype is None or converted.dtype == resolved_dtype)
                and (
                    device is None
                    or self._resolve_target_device(device) == converted.device
                )
            ):
                return converted
            return converted.to(dtype=resolved_dtype, device=device, copy=True)
        return self._torch.tensor(data, dtype=resolved_dtype, device=device)

    def as_tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        resolved_dtype = self.resolve_dtype(dtype)
        if isinstance(data, self._torch.Tensor):
            return data.to(dtype=resolved_dtype, device=device)
        if isinstance(data, np.ndarray):
            converted = numpy_to_torch_cpu_zerocopy(data, self._torch)
            return converted.to(dtype=resolved_dtype, device=device)
        return self._torch.as_tensor(data, dtype=resolved_dtype, device=device)

    def to_numpy(self, tensor: Any) -> Any:
        if isinstance(tensor, list):
            return np.array(tensor)
        return ensure_cpu_serializable(tensor)

    def zeros(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        return self._torch.zeros(shape, dtype=self.resolve_dtype(dtype), device=device)

    def ones(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        return self._torch.ones(shape, dtype=self.resolve_dtype(dtype), device=device)

    def full(
        self, shape: Any, fill_value: Any, dtype: Any = None, device: str | None = None
    ) -> Any:
        return self._torch.full(
            shape, fill_value, dtype=self.resolve_dtype(dtype), device=device
        )

    def arange(
        self,
        start: int,
        end: int,
        step: int = 1,
        dtype: Any = None,
        device: str | None = None,
    ) -> Any:
        return self._torch.arange(
            start, end, step, dtype=self.resolve_dtype(dtype), device=device
        )

    def cat(self, tensors: list[Any], dim: int = 0) -> Any:
        return self._torch.cat(tensors, dim=dim)

    def stack(self, tensors: list[Any], dim: int = 0) -> Any:
        return self._torch.stack(tensors, dim=dim)

    def equal(self, x: Any, y: Any) -> bool:
        return self._torch.equal(x, y)

    def float32(self) -> Any:
        return self._torch.float32

    def int32(self) -> Any:
        return self._torch.int32

    def is_tensor(self, obj: Any) -> bool:
        return self._torch.is_tensor(obj)

    def is_scalar(self, obj: Any) -> bool:
        return self._torch.is_tensor(obj) and obj.ndim == 0

    def dtype(self, tensor: Any) -> Any:
        return tensor.dtype

    def shape(self, tensor: Any) -> Any:
        return tensor.shape

    def size(self, tensor: Any) -> int:
        return tensor.numel()

    def cast(self, tensor: Any, dtype: Any) -> Any:
        return tensor.to(self.resolve_dtype(dtype))

    def item(self, tensor: Any) -> Any:
        return tensor.item()

    def reshape(self, tensor: Any, shape: tuple[int, ...]) -> Any:
        return self._torch.reshape(tensor, shape)

    def unravel_index(self, indices: Any, shape: tuple[int, ...]) -> Any:
        return self._torch.unravel_index(indices, shape)

    def floor_divide(self, x: Any, y: Any) -> Any:
        return self._torch.floor_divide(x, y)

    # --- Algebraic Ops ---
    def mod(self, x: Any, y: Any) -> Any:
        return x % y

    def argsort(
        self, x: Any, dim: int = -1, descending: bool = False, stable: bool = False
    ) -> Any:
        return self._torch.argsort(x, dim=dim, descending=descending, stable=stable)

    def sort(
        self, x: Any, dim: int = -1, descending: bool = False, stable: bool = False
    ) -> tuple[Any, Any]:
        return self._torch.sort(x, dim=dim, descending=descending, stable=stable)

    def gather(self, x: Any, dim: int, index: Any) -> Any:
        return self._torch.gather(x, dim, index)

    def take(self, x: Any, indices: Any) -> Any:
        return x[indices]  # Torch supports indexing by tensor

    def select(self, x: Any, dim: int, index: int) -> Any:
        return x.select(dim, index)

    def diff(self, x: Any, dim: int = -1) -> Any:
        return self._torch.diff(x, dim=dim)

    def print(self, fmt: str, **kwargs) -> None:
        print(fmt.format(**kwargs))

    def unique_consecutive(
        self, x: Any, return_inverse: bool = False, return_counts: bool = False
    ) -> Any:
        return self._torch.unique_consecutive(
            x, return_inverse=return_inverse, return_counts=return_counts
        )

    def sum(self, x: Any, dim: Any = None) -> Any:
        if dim is not None:
            return x.sum(dim=dim)
        return x.sum()

    def mean(self, x: Any) -> Any:
        spec = DTypeRegistry.resolve(x.dtype)
        if spec.is_integer or spec.is_bool:
            return x.to(self._torch.float64).mean()
        return x.mean()

    def max(self, x: Any) -> Any:
        return self._torch.max(x)

    def min(self, x: Any) -> Any:
        return self._torch.min(x)

    def where(self, condition: Any, x: Any, y: Any) -> Any:
        return self._torch.where(condition, x, y)

    def repeat_interleave(
        self,
        x: Any,
        repeats: Any,
        dim: int | None = None,
        total_repeat_length: int | None = None,
    ) -> Any:
        return self._torch.repeat_interleave(
            x, repeats, dim=dim, output_size=total_repeat_length
        )

    def cumsum(self, x: Any, dim: int = 0) -> Any:
        return self._torch.cumsum(x, dim=dim)

    def nonzero(self, x: Any, *, size: Any = None, fill_value: Any = None) -> Any:
        return self._torch.nonzero(x, as_tuple=False)

    def dynamic_slice(self, x: Any, start: Any, size: Any) -> Any:
        """Simulates dynamic slicing using index_select."""
        # Note: robust for dynamic start without CPU sync if we index manually
        for i, (s, l) in enumerate(zip(start, size, strict=True)):  # type: ignore
            idx = self._torch.arange(l, device=x.device, dtype=self._torch.int64) + s
            x = self._torch.index_select(x, i, idx)

        return x

    def dynamic_slice_in_dim(self, x: Any, start: Any, size: int, axis: int = 0) -> Any:
        idx = self._torch.arange(size, device=x.device, dtype=self._torch.int64) + start
        return self._torch.index_select(x, axis, idx)

    def dynamic_slice_update(self, x: Any, update: Any, start: Any) -> Any:
        """Simulates dynamic update (in-place for Torch).

        Args:
            x: Target tensor to be updated.
            update: Tensor containing the update values.
            start: Tuple of starting indices.

        Returns:
            The updated tensor.
        """
        if isinstance(start, int):
            x[start : start + update.shape[0]] = update
        elif isinstance(start, list | tuple):
            slices = []
            for i, s in enumerate(start):
                slice_len = update.shape[i]
                slices.append(slice(s, s + slice_len))
            x[tuple(slices)] = update
        elif self.is_scalar(start):
            s = int(start)
            x[s : s + update.shape[0]] = update
        else:
            raise NotImplementedError(f"Unsupported start type: {type(start)}")

        return x

    def bincount(self, x: Any, weights: Any | None = None, minlength: int = 0) -> Any:
        return self._torch.bincount(x, weights=weights, minlength=minlength)

    def unique(
        self,
        x: Any,
        return_index: bool = False,
        return_inverse: bool = False,
        return_counts: bool = False,
    ) -> Any:
        if not return_index:
            return self._torch.unique(
                x, return_inverse=return_inverse, return_counts=return_counts
            )
        raw = self._torch.unique(
            x,
            sorted=True,
            return_inverse=True,
            return_counts=return_counts,
        )
        if return_counts:
            uniques, inverse, counts = raw
        else:
            uniques, inverse = raw
            counts = None

        flat_inverse = inverse.reshape(-1)
        if uniques.numel() == 0:
            first_indices = self._torch.empty(
                (0,), dtype=self._torch.int64, device=x.device
            )
        else:
            positions = self._torch.arange(
                flat_inverse.numel(), dtype=self._torch.int64, device=x.device
            )
            first_indices = self._torch.full(
                (uniques.numel(),),
                flat_inverse.numel(),
                dtype=self._torch.int64,
                device=x.device,
            )
            first_indices.scatter_reduce_(
                0, flat_inverse, positions, reduce="amin", include_self=True
            )

        result: list[Any] = [uniques, first_indices]
        if return_inverse:
            result.append(inverse)
        if return_counts:
            result.append(counts)
        return tuple(result)

    def vmap(self, fun: Any, in_axes: Any = 0, out_axes: Any = 0) -> Any:
        return self._torch.vmap(fun, in_dims=in_axes, out_dims=out_axes)

    def tree_map(self, fun: Any, tree: Any) -> Any:
        import torch.utils._pytree as pytree  # type: ignore

        return pytree.tree_map(fun, tree)

    def tree_flatten(self, tree: Any) -> tuple[list[Any], Any]:
        import torch.utils._pytree as pytree  # type: ignore

        return pytree.tree_flatten(tree)

    def tile(self, x: Any, dims: tuple[int, ...]) -> Any:
        return self._torch.tile(x, dims)

    def scan(self, f: Any, init: Any, xs: Any, length: int | None = None) -> Any:
        """PyTorch implementation of scan using a simple loop."""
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
                raise NotImplementedError(
                    "Tuple xs scan not fully supported in simple torch loop yet"
                )

        for x in xs_iter:
            carry, y = f(carry, x)
            ys.append(y)

        if not ys:
            return carry, []

        return carry, self.stack(ys)

    def get_dlpack_slice(self, tensor: Any, cursor: Any | None = None) -> Any:
        sliced_tensor = tensor[cursor] if cursor is not None else tensor
        device_tuple = sliced_tensor.__dlpack_device__()
        return DLPackObject(torch_to_dlpack(sliced_tensor), device=device_tuple)

    def from_dlpack(self, dlpack_capsule: Any) -> Any:
        return torch_from_dlpack(dlpack_capsule, self._torch)

    def to_dlpack(self, x: Any) -> Any:
        return torch_to_dlpack(x)

    def index_update(self, x: Any, indices: Any, values: Any) -> Any:
        x[indices] = values
        return x

    @property
    def supports_zero_copy_view(self) -> bool:
        return True

    def get_contiguous_view(self, tensor: Any, offset: int, count: int) -> Any:
        return tensor[offset : offset + count]
