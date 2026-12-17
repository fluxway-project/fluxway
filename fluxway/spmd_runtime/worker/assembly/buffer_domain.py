"""Cross-framework mutable staging buffer domain backed by Layer-0 backend & dlpack SSOT."""

from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import Any

import numpy as np

from fluxway.common.tensor.backend.base import (
    allocate_mutable_buffer,
    normalize_backend_family,
    target_domain_for_backend,
)
from fluxway.common.tensor.dlpack import (
    _get_cupy_module,
    device_str_of,
    is_cupy_array,
    is_gpu_payload,
    is_jax_array,
    is_torch_tensor,
    normalize_device_str,
    numpy_to_torch_cpu_zerocopy,
    prepare_torch_for_dlpack,
    resolve_visible_cuda_device_index,
    torch_cpu_tensor_to_numpy_zerocopy,
    torch_from_dlpack,
)
from fluxway.common.tensor.dtype import DTypeRegistry


def _resolve_visible_device_str(device_str: str) -> str:
    if device_str.startswith("cuda"):
        return f"cuda:{resolve_visible_cuda_device_index(device_str)}"
    return "cpu"


def _require_cupy() -> Any:
    cp = _get_cupy_module()
    if cp is None:
        raise RuntimeError("CuPy staging buffer domain requires CuPy.")
    return cp


class _StagingDomain(ABC):
    """Minimal polymorphic domain ops shared by NumPy, PyTorch, and CuPy buffers."""

    __slots__ = ()

    @abstractmethod
    def size(self, buf: Any) -> int: ...

    @abstractmethod
    def as_torch_view(self, buf: Any) -> Any | None: ...

    @abstractmethod
    def data_ptr(self, buf: Any) -> int: ...

    @abstractmethod
    def is_contiguous(self, buf: Any) -> bool: ...

    @abstractmethod
    def to_matching(
        self, src: Any, like_target: Any, target_dtype: Any | None
    ) -> Any: ...

    @abstractmethod
    def to_int64(self, src: Any, device_str: str) -> Any: ...

    @abstractmethod
    def copy_into(self, dst_slice: Any, src_payload: Any) -> None: ...

    @abstractmethod
    def any_true(self, mask: Any) -> bool: ...

    @abstractmethod
    def all_true(self, mask: Any) -> bool: ...

    @abstractmethod
    def sort_1d(self, slots: Any) -> Any: ...

    @abstractmethod
    def empty_int64_like(self, ref: Any, n: int) -> Any: ...

    @abstractmethod
    def arange_int64_like(self, ref: Any, n: int) -> Any: ...

    def is_strictly_increasing(self, slots: Any) -> bool:
        if self.size(slots) <= 1:
            return True
        return self.all_true(slots[1:] > slots[:-1])

    def has_duplicates(self, slots: Any) -> bool:
        if self.size(slots) <= 1 or self.is_strictly_increasing(slots):
            return False
        return not self.is_strictly_increasing(self.sort_1d(slots))

    def invert_permutation(self, dst_pos: Any) -> Any:
        n = int(dst_pos.shape[0])
        inv = self.empty_int64_like(dst_pos, n)
        inv[dst_pos] = self.arange_int64_like(dst_pos, n)
        return inv


class _TorchDomain(_StagingDomain):
    __slots__ = ()

    def size(self, buf: Any) -> int:
        return int(buf.numel())

    def as_torch_view(self, buf: Any) -> Any | None:
        return buf if buf.is_contiguous() else None

    def data_ptr(self, buf: Any) -> int:
        return int(buf.data_ptr())

    def is_contiguous(self, buf: Any) -> bool:
        return bool(buf.is_contiguous())

    @staticmethod
    def _from_any(src: Any, torch_mod: Any) -> Any:
        if is_torch_tensor(src):
            return src
        if isinstance(src, np.ndarray):
            arr = (
                src
                if (src.flags.c_contiguous and src.flags.writeable)
                else np.array(src, copy=True, order="C")
            )
            return numpy_to_torch_cpu_zerocopy(arr, torch_mod)
        if hasattr(src, "__dlpack__"):
            return torch_from_dlpack(src, torch_mod)
        return torch_mod.as_tensor(src)

    def to_matching(self, src: Any, like_target: Any, target_dtype: Any | None) -> Any:
        import torch

        tensor = self._from_any(src, torch)
        desired_dtype = like_target.dtype if target_dtype is None else target_dtype
        if tensor.device != like_target.device or tensor.dtype != desired_dtype:
            tensor = tensor.to(device=like_target.device, dtype=desired_dtype)
        return tensor

    def to_int64(self, src: Any, device_str: str) -> Any:
        import torch

        tensor = self._from_any(src, torch)
        resolved_dev = torch.device(_resolve_visible_device_str(device_str))
        if tensor.device != resolved_dev or tensor.dtype != torch.int64:
            tensor = tensor.to(device=resolved_dev, dtype=torch.int64)
        return tensor

    def copy_into(self, dst_slice: Any, src_payload: Any) -> None:
        if dst_slice.numel() == 0:
            return
        dst_slice.copy_(self.to_matching(src_payload, dst_slice, None))

    def any_true(self, mask: Any) -> bool:
        return bool(mask.any().item()) if mask.numel() > 0 else False

    def all_true(self, mask: Any) -> bool:
        return bool(mask.all().item()) if mask.numel() > 0 else True

    def sort_1d(self, slots: Any) -> Any:
        import torch

        return torch.sort(slots)[0]

    def empty_int64_like(self, ref: Any, n: int) -> Any:
        import torch

        return torch.empty((n,), dtype=torch.int64, device=ref.device)

    def arange_int64_like(self, ref: Any, n: int) -> Any:
        import torch

        return torch.arange(n, dtype=torch.int64, device=ref.device)

    def invert_permutation(self, dst_pos: Any) -> Any:
        import torch

        return super().invert_permutation(dst_pos.to(dtype=torch.int64))


class _NumPyDomain(_StagingDomain):
    __slots__ = ()

    def size(self, buf: Any) -> int:
        return int(buf.size)

    def as_torch_view(self, buf: Any) -> Any | None:
        if not (buf.flags.c_contiguous and buf.flags.writeable):
            return None
        if DTypeRegistry.resolve(buf.dtype).torch_attr is None:
            return None
        import torch

        return numpy_to_torch_cpu_zerocopy(buf, torch)

    def data_ptr(self, buf: Any) -> int:
        return int(buf.ctypes.data)

    def is_contiguous(self, buf: Any) -> bool:
        return bool(buf.flags.c_contiguous)

    @staticmethod
    def _from_any(src: Any) -> np.ndarray[Any, Any]:
        if isinstance(src, np.ndarray):
            return src
        if is_torch_tensor(src):
            return torch_cpu_tensor_to_numpy_zerocopy(src.detach().cpu())
        if is_cupy_array(src):
            return src.get()
        return np.asarray(src)

    def to_matching(self, src: Any, like_target: Any, target_dtype: Any | None) -> Any:
        arr = self._from_any(src)
        desired_dtype = (
            like_target.dtype if target_dtype is None else np.dtype(target_dtype)
        )
        return (
            arr if arr.dtype == desired_dtype else arr.astype(desired_dtype, copy=False)
        )

    def to_int64(self, src: Any, device_str: str) -> Any:
        del device_str
        arr = self._from_any(src)
        return arr if arr.dtype == np.int64 else arr.astype(np.int64, copy=False)

    def copy_into(self, dst_slice: Any, src_payload: Any) -> None:
        if dst_slice.size == 0:
            return
        np.copyto(dst_slice, self.to_matching(src_payload, dst_slice, None))

    def any_true(self, mask: Any) -> bool:
        return bool(mask.any()) if mask.size > 0 else False

    def all_true(self, mask: Any) -> bool:
        return bool(mask.all()) if mask.size > 0 else True

    def sort_1d(self, slots: Any) -> Any:
        return np.sort(slots)

    def empty_int64_like(self, ref: Any, n: int) -> Any:
        del ref
        return np.empty((n,), dtype=np.int64)

    def arange_int64_like(self, ref: Any, n: int) -> Any:
        del ref
        return np.arange(n, dtype=np.int64)


class _CuPyDomain(_StagingDomain):
    __slots__ = ()

    def size(self, buf: Any) -> int:
        return int(buf.size)

    def as_torch_view(self, buf: Any) -> Any | None:
        if not buf.flags.c_contiguous:
            return None
        if DTypeRegistry.resolve(buf.dtype).torch_attr is None:
            return None
        import torch

        return torch_from_dlpack(buf, torch)

    def data_ptr(self, buf: Any) -> int:
        return int(buf.data.ptr)

    def is_contiguous(self, buf: Any) -> bool:
        return bool(buf.flags.c_contiguous)

    @staticmethod
    def _from_any(src: Any, cupy: Any) -> Any:
        if is_cupy_array(src):
            return src
        if hasattr(src, "__cuda_array_interface__"):
            return cupy.asarray(src)
        if hasattr(src, "__dlpack__") and is_gpu_payload(src):
            return cupy.from_dlpack(src)
        if is_torch_tensor(src):
            return cupy.asarray(torch_cpu_tensor_to_numpy_zerocopy(src.detach().cpu()))
        return cupy.asarray(np.asarray(src))

    def to_matching(self, src: Any, like_target: Any, target_dtype: Any | None) -> Any:
        cupy = _require_cupy()
        arr = self._from_any(src, cupy)
        desired_dtype = (
            like_target.dtype if target_dtype is None else np.dtype(target_dtype)
        )
        return (
            arr if arr.dtype == desired_dtype else arr.astype(desired_dtype, copy=False)
        )

    def to_int64(self, src: Any, device_str: str) -> Any:
        cupy = _require_cupy()
        dev_idx = resolve_visible_cuda_device_index(device_str)
        with cupy.cuda.Device(dev_idx):
            arr = self._from_any(src, cupy)
            return arr if arr.dtype == np.int64 else arr.astype(np.int64, copy=False)

    def copy_into(self, dst_slice: Any, src_payload: Any) -> None:
        if dst_slice.size == 0:
            return
        dst_slice[...] = self.to_matching(src_payload, dst_slice, None)

    def any_true(self, mask: Any) -> bool:
        return bool(mask.any().item()) if mask.size > 0 else False

    def all_true(self, mask: Any) -> bool:
        return bool(mask.all().item()) if mask.size > 0 else True

    def sort_1d(self, slots: Any) -> Any:
        return _require_cupy().sort(slots)

    def empty_int64_like(self, ref: Any, n: int) -> Any:
        del ref
        cupy = _require_cupy()
        return cupy.empty((n,), dtype=cupy.int64)

    def arange_int64_like(self, ref: Any, n: int) -> Any:
        del ref
        cupy = _require_cupy()
        return cupy.arange(n, dtype=cupy.int64)


_DOMAINS: dict[str, _StagingDomain] = {
    "torch": _TorchDomain(),
    "numpy": _NumPyDomain(),
    "cupy": _CuPyDomain(),
}


def _try_domain_of_buffer(buf: Any) -> _StagingDomain | None:
    if is_torch_tensor(buf):
        return _DOMAINS["torch"]
    if isinstance(buf, np.ndarray):
        return _DOMAINS["numpy"]
    if is_cupy_array(buf):
        return _DOMAINS["cupy"]
    return None


def _domain_of_buffer(buf: Any) -> _StagingDomain:
    domain = _try_domain_of_buffer(buf)
    if domain is None:
        raise TypeError(f"Unsupported mutable buffer type {type(buf).__name__}.")
    return domain


def as_torch_view_zero_copy(buf: Any) -> Any | None:
    """Expose a mutable contiguous buffer as a zero-copy ``torch.Tensor`` view."""
    domain = _try_domain_of_buffer(buf)
    return None if domain is None else domain.as_torch_view(buf)


def buffer_data_ptr(buf: Any) -> int | None:
    if is_jax_array(buf):
        ptr_fn = getattr(buf, "unsafe_buffer_pointer", None)
        return int(ptr_fn()) if callable(ptr_fn) else None
    domain = _try_domain_of_buffer(buf)
    return None if domain is None else domain.data_ptr(buf)


def is_contiguous_buffer(buf: Any) -> bool:
    if is_jax_array(buf):
        return True
    domain = _try_domain_of_buffer(buf)
    return False if domain is None else domain.is_contiguous(buf)


def is_already_placed_in_slice(payload: Any, target_slice: Any) -> bool:
    """O(1) pointer-identity handshake verifying Axon RNDV / Ray RDT NIXL 0-copy."""
    src_ptr = buffer_data_ptr(payload)
    dst_ptr = buffer_data_ptr(target_slice)
    if src_ptr is None or dst_ptr is None or src_ptr != dst_ptr:
        return False
    src_shape = tuple(int(d) for d in payload.shape)
    dst_shape = tuple(int(d) for d in target_slice.shape)
    if src_shape != dst_shape or math.prod(src_shape) == 0:
        return False
    if (
        DTypeRegistry.resolve(payload.dtype).name
        != DTypeRegistry.resolve(target_slice.dtype).name
    ):
        return False
    if device_str_of(payload) != device_str_of(target_slice):
        return False
    return is_contiguous_buffer(payload) and is_contiguous_buffer(target_slice)


def to_matching_tensor(
    src: Any, *, like_target: Any, target_dtype: Any | None = None
) -> Any:
    """Zero-copy (where possible) conversion of *src* into *like_target*'s array domain."""
    return _domain_of_buffer(like_target).to_matching(src, like_target, target_dtype)


def to_domain_int64(src: Any, *, backend_name: str, device_str: str) -> Any:
    """Convert index tensor directly to int64 in the target buffer domain."""
    return _DOMAINS[target_domain_for_backend(backend_name, device_str)].to_int64(
        src, device_str
    )


def copy_into_slice(dst_slice: Any, src_payload: Any) -> bool:
    """Copy *src_payload* into *dst_slice* unless pointer identity proves 0-copy hit."""
    if is_already_placed_in_slice(src_payload, dst_slice):
        return True
    _domain_of_buffer(dst_slice).copy_into(dst_slice, src_payload)
    return False


def finalize_mutable_buffer_to_backend(buf: Any, *, backend: Any) -> Any:
    """Transfer ownership of a mutable staging buffer to the active compute backend."""
    family = normalize_backend_family(backend.name())
    if family == "jax":
        if is_torch_tensor(buf):
            import jax.dlpack as jdlpack

            prepared = prepare_torch_for_dlpack(
                buf, operation="DirectPlacement JAX finalize"
            )
            return jdlpack.from_dlpack(prepared)
        return backend.as_tensor(buf)
    if family in ("torch", "hybrid"):
        return buf
    return backend.as_tensor(buf)


def has_duplicate_slots(slots: Any) -> bool:
    return _domain_of_buffer(slots).has_duplicates(slots)


def any_true(mask_slice: Any) -> bool:
    return _domain_of_buffer(mask_slice).any_true(mask_slice)


def all_true(mask: Any) -> bool:
    return _domain_of_buffer(mask).all_true(mask)


def invert_permutation_1d(dst_pos: Any) -> Any:
    return _domain_of_buffer(dst_pos).invert_permutation(dst_pos)


def nonzero_1d_indices(backend: Any, mask: Any) -> Any:
    """Single source of truth for 1-D boolean mask -> 1-D integer indices across backends."""
    nonzero_result = backend.nonzero(mask)
    if isinstance(nonzero_result, tuple):
        if len(nonzero_result) != 1:
            raise ValueError(
                "Expected a one-dimensional mask for dynamic-to-static assembly."
            )
        return nonzero_result[0]
    result_shape = backend.shape(nonzero_result)
    if len(result_shape) == 1:
        return nonzero_result
    if len(result_shape) == 2 and result_shape[1] == 1:
        return nonzero_result.flatten()
    raise ValueError("Expected a one-dimensional mask for dynamic-to-static assembly.")


__all__ = [
    "all_true",
    "allocate_mutable_buffer",
    "any_true",
    "as_torch_view_zero_copy",
    "buffer_data_ptr",
    "copy_into_slice",
    "finalize_mutable_buffer_to_backend",
    "has_duplicate_slots",
    "invert_permutation_1d",
    "is_already_placed_in_slice",
    "is_contiguous_buffer",
    "nonzero_1d_indices",
    "normalize_backend_family",
    "normalize_device_str",
    "target_domain_for_backend",
    "to_domain_int64",
    "to_matching_tensor",
]
