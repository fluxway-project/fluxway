"""PyTorch TensorBackend implementation."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Any
import weakref

import numpy as np

from fluxway.common.coherence.allocation import AllocationDescriptor
from fluxway.common.coherence.types import (
    CoherenceStateTransitionError,
    TensorAccessIntent,
)
from fluxway.common.tensor.backend.base import (
    DeviceMemoryStats,
    TensorBackend,
    _unwrap_ragged,
    infer_common_device,
    torch_allocation_descriptor,
    torch_readonly_view,
)
from fluxway.common.tensor.cuda_lease import resolve_cuda_stream_pointer
from fluxway.common.tensor.dlpack import (
    DLPackObject,
    ensure_cpu_serializable,
    normalize_device_str,
    numpy_to_torch_cpu_zerocopy,
    resolve_visible_cuda_device_index,
    torch_from_dlpack,
    torch_to_dlpack,
)
from fluxway.common.tensor.dtype import DLDeviceType, DTypeRegistry


_torch_host_scope: ContextVar[bool] = ContextVar("torch_host_scope", default=False)


class TorchBackend(TensorBackend):
    def __init__(self, compile: bool = False, default_device: str | None = None):
        import torch

        self._torch = torch
        # When ``compile=True`` the user has opted into ``torch.compile``
        # (or any tracing/JIT path).  Communication will then bucket
        # send/receive shapes to capacity so the compiled graph is
        # reused across batches.  Default is False (pure eager).
        self._compile_enabled = compile
        normalized_device: str | None = None
        if default_device is not None:
            try:
                normalized_device = normalize_device_str(default_device)
            except ValueError as exc:
                raise ValueError(
                    f"TorchBackend.default_device is invalid ({default_device!r}): {exc}"
                ) from exc
            if (
                normalized_device.startswith("cuda")
                and not self._torch.cuda.is_available()
            ):
                raise RuntimeError(
                    f"TorchBackend(default_device={default_device!r}) requested "
                    "but torch.cuda is not available."
                )
        self._default_device: str | None = normalized_device
        self._cpu_torch_device = self._torch.device("cpu")
        self._default_torch_device = (
            self._resolve_target_device(normalized_device)
            if normalized_device is not None
            else None
        )
        self._mesh_table_cache: weakref.WeakKeyDictionary[Any, dict[str, Any]] = (
            weakref.WeakKeyDictionary()
        )

    def name(self) -> str:
        return "torch"

    @property
    def default_device(self) -> str:
        if _torch_host_scope.get():
            return "cpu"
        if self._default_device is not None:
            return self._default_device
        get_default = getattr(self._torch, "get_default_device", None)
        if callable(get_default):
            dev = get_default()
            if getattr(dev, "type", None) == "cuda":
                idx = getattr(dev, "index", None)
                return f"cuda:{int(idx)}" if idx is not None else "cuda"
        return "cpu"

    def initialize_worker_runtime(self) -> None:
        if self._default_device is not None and self._default_device.startswith("cuda"):
            self._torch.cuda.init()
            self._torch.cuda.set_device(
                resolve_visible_cuda_device_index(self._default_device)
            )

    @contextmanager
    def host_scope(self):
        token = _torch_host_scope.set(True)
        device_ctx = (
            self._torch.device("cpu")
            if hasattr(self._torch, "device")
            else nullcontext()
        )
        try:
            with device_ctx:
                yield
        finally:
            _torch_host_scope.reset(token)

    def empty_cache(self) -> None:
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def memory_stats(self) -> DeviceMemoryStats:
        dev = self.default_device
        if dev.startswith("cuda") and self._torch.cuda.is_available():
            torch_dev = self._torch.device(dev)
            props = self._torch.cuda.get_device_properties(torch_dev)
            return DeviceMemoryStats(
                backend=self.name(),
                device=str(torch_dev),
                allocated_bytes=self._torch.cuda.memory_allocated(torch_dev),
                reserved_bytes=self._torch.cuda.memory_reserved(torch_dev),
                peak_allocated_bytes=self._torch.cuda.max_memory_allocated(torch_dev),
                limit_bytes=int(props.total_memory),
            )
        return DeviceMemoryStats(backend=self.name(), device=dev)

    def allocation_descriptor(self, value: Any) -> AllocationDescriptor:
        if not isinstance(value, self._torch.Tensor):
            return super().allocation_descriptor(value)
        return torch_allocation_descriptor(value)

    def readonly_view(self, value: Any) -> Any:
        if isinstance(value, self._torch.Tensor):
            return torch_readonly_view(value)
        return super().readonly_view(value)

    def consume_tensor(
        self,
        tensor: Any,
        *,
        access: TensorAccessIntent = TensorAccessIntent.READONLY,
        stream: Any | None = None,
    ) -> tuple[Any, Any]:
        """Acquire a consumer lease and return a safe ``torch.Tensor`` view.

        Note: PyTorch tensors lack an immutable storage flag, so readonly NumPy
        payloads (e.g. Plasma mappings) are copied into private writable storage
        while CUDA ``torch.Tensor`` payloads remain zero-copy. Callers must
        release the returned lease via ``lease.release()`` or
        ``lease.release_on_cuda_stream(stream)`` once all work on *stream* has
        been enqueued.
        """
        lease = tensor.acquire_consumer_lease()
        try:
            if access in (
                TensorAccessIntent.WRITABLE,
                TensorAccessIntent.DONATE,
            ) and getattr(tensor, "is_readonly", False):
                raise CoherenceStateTransitionError(
                    "Cannot consume a readonly TransportTensor with writable/donate access."
                )
            wait_fn = getattr(tensor, "_wait_producer_event", None)
            if callable(wait_fn):
                wait_fn(stream)
            raw = tensor.flat_values
            result = self.asarray(raw, stream=stream)
            return result, lease
        except BaseException:
            lease.release()
            raise

    @contextmanager
    def consume_cuda_tensor(
        self,
        tensor: Any,
        *,
        access: TensorAccessIntent = TensorAccessIntent.READONLY,
        stream: Any | None = None,
    ) -> Generator[Any, None, None]:
        """Scoped helper that binds a ``TensorConsumerLease`` to a CUDA stream.

        Yields a ``torch.Tensor`` view and, on block exit, records a CUDA event
        on *stream* so the lease is released only after all kernels enqueued
        inside the ``with`` block finish executing.
        """
        if stream is not None and not callable(getattr(stream, "record_event", None)):
            raise TypeError(
                "consume_cuda_tensor stream must be None, torch.cuda.Stream, or expose "
                f"record_event(), got {type(stream).__name__}."
            )
        context = (
            self._torch.cuda.stream(stream)
            if isinstance(stream, self._torch.cuda.Stream)
            else nullcontext()
        )
        with context:
            torch_tensor, lease = self.consume_tensor(
                tensor, access=access, stream=stream
            )
            try:
                yield torch_tensor
            finally:
                target_stream = stream
                if target_stream is None and torch_tensor.is_cuda:
                    target_stream = self._torch.cuda.current_stream(torch_tensor.device)
                lease.release_on_cuda_stream(target_stream)

    def resolve_dtype(self, dtype: Any) -> Any:
        return DTypeRegistry.to_torch_dtype(dtype, self._torch)

    def compile_cache_key(self) -> tuple[Any, ...]:
        return ("torch", self._compile_enabled)

    def compile_callable(
        self, func: Callable[..., Any], **kwargs: Any
    ) -> Callable[..., Any]:
        if not self._compile_enabled:
            return func
        torch_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key in {"backend", "disable", "dynamic", "fullgraph", "mode", "options"}
        }
        if "mode" not in torch_kwargs:
            torch_kwargs["mode"] = "reduce-overhead"
        return self._torch.compile(func, **torch_kwargs)

    def lookup_mesh_devices(self, mesh: Any, coords: tuple[Any, ...]) -> Any:
        target_dev = infer_common_device(coords, self, default="cpu")
        for coord in coords:
            if isinstance(coord, self._torch.Tensor):
                coord_dev = normalize_device_str(self.device_of(coord))
                if coord_dev != target_dev:
                    raise ValueError(
                        f"Mixed coordinate devices in DeviceMesh lookup: "
                        f"expected {target_dev!r}, got {coord_dev!r}."
                    )
        by_dev = self._mesh_table_cache.get(mesh)
        if by_dev is None:
            by_dev = {}
            self._mesh_table_cache[mesh] = by_dev
        table = by_dev.get(target_dev)
        if table is None:
            table = self.as_tensor(mesh.device_ids, device=target_dev)
            by_dev[target_dev] = table
        return table[coords]

    def requires_static_shapes(self) -> bool:
        return self._compile_enabled

    def _resolve_target_device(self, device: str | None) -> Any:
        if device is None:
            return None
        normalized = normalize_device_str(device)
        if normalized == "cpu":
            return self._cpu_torch_device
        target = self._torch.device(normalized)
        if target.type == "cuda" and target.index is None:
            if not self._torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA device requested on TorchBackend, but torch.cuda is not available."
                )
            return self._torch.device("cuda", self._torch.cuda.current_device())
        return target

    def _resolve_factory_device(self, device: str | None) -> Any:
        if device is not None:
            return self._resolve_target_device(device)
        if _torch_host_scope.get():
            return self._cpu_torch_device
        if self._default_torch_device is not None:
            return self._default_torch_device
        get_default = getattr(self._torch, "get_default_device", None)
        if callable(get_default):
            dev = get_default()
            if getattr(dev, "type", None) == "cuda":
                return dev
        return self._cpu_torch_device

    def _from_numpy(
        self, data: np.ndarray, *, copy: bool | None, device: Any, dtype: Any = None
    ) -> Any:
        # Torch has neither immutable storage nor negative strides.
        if copy is not False and (
            not data.flags.writeable or any(stride < 0 for stride in data.strides)
        ):
            data = data.copy()
            copy = None
        result = numpy_to_torch_cpu_zerocopy(data, self._torch)
        if copy is False and device is not None and device != result.device:
            raise ValueError(
                "TorchBackend.asarray(copy=False) cannot change device domains."
            )
        if dtype is None and device is None and not copy:
            return result
        return result.to(dtype=dtype, device=device, copy=bool(copy))

    def asarray(
        self,
        x: Any,
        *,
        copy: bool | None = None,
        device: str | None = None,
        stream: Any | None = None,
    ) -> Any:
        x = _unwrap_ragged(x)
        target = self._resolve_target_device(device)
        if isinstance(x, self._torch.Tensor):
            result = x
        elif isinstance(x, np.ndarray):
            return self._from_numpy(x, copy=copy, device=target)
        elif hasattr(x, "__dlpack__"):
            pointer = resolve_cuda_stream_pointer(stream)
            device_type: int | None = None
            if hasattr(x, "__dlpack_device__"):
                device_type, device_id = x.__dlpack_device__()
                if device_type == DLDeviceType.CUDA:
                    if pointer is None:
                        pointer = self._torch.cuda.current_stream(device_id).cuda_stream
                    # DLPack reserves 1 for the CUDA legacy default stream.
                    pointer = pointer or 1
                else:
                    pointer = None
            result = torch_from_dlpack(
                x,
                self._torch,
                stream=pointer,
                allow_readonly_copy=(
                    copy is not False and device_type == int(DLDeviceType.CPU)
                ),
            )
        elif copy is False:
            raise TypeError(
                f"torch zero-copy conversion does not support {type(x).__name__}."
            )
        else:
            return self._torch.tensor(x, device=target)
        if target is not None and result.device != target:
            if copy is False:
                raise ValueError(
                    "TorchBackend.asarray(copy=False) cannot change device domains."
                )
            return result.to(device=target)
        return result.clone() if copy else result

    def _coerce_tensor(
        self,
        data: Any,
        *,
        dtype: Any,
        device: str | None,
        copy_always: bool,
    ) -> Any:
        resolved_dtype = self.resolve_dtype(dtype)
        if isinstance(data, self._torch.Tensor):
            target = self._resolve_target_device(device) if device is not None else None
            if copy_always:
                return data.to(dtype=resolved_dtype, device=target, copy=True)
            return data.to(dtype=resolved_dtype, device=target)
        if isinstance(data, np.ndarray):
            target = (
                self._resolve_factory_device(device)
                if copy_always
                else (
                    self._resolve_target_device(device) if device is not None else None
                )
            )
            return self._from_numpy(
                data,
                copy=True if copy_always else None,
                device=target,
                dtype=resolved_dtype,
            )
        target = self._resolve_factory_device(device)
        if copy_always:
            return self._torch.tensor(data, dtype=resolved_dtype, device=target)
        return self._torch.as_tensor(data, dtype=resolved_dtype, device=target)

    def tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        return self._coerce_tensor(data, dtype=dtype, device=device, copy_always=True)

    def as_tensor(self, data: Any, dtype: Any = None, device: str | None = None) -> Any:
        return self._coerce_tensor(data, dtype=dtype, device=device, copy_always=False)

    def to_numpy(self, tensor: Any) -> Any:
        if isinstance(tensor, list):
            return np.array(tensor)
        return ensure_cpu_serializable(tensor)

    def zeros(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        return self._torch.zeros(
            shape,
            dtype=self.resolve_dtype(dtype),
            device=self._resolve_factory_device(device),
        )

    def ones(self, shape: Any, dtype: Any = None, device: str | None = None) -> Any:
        return self._torch.ones(
            shape,
            dtype=self.resolve_dtype(dtype),
            device=self._resolve_factory_device(device),
        )

    def full(
        self, shape: Any, fill_value: Any, dtype: Any = None, device: str | None = None
    ) -> Any:
        return self._torch.full(
            shape,
            fill_value,
            dtype=self.resolve_dtype(dtype),
            device=self._resolve_factory_device(device),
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
            start,
            end,
            step,
            dtype=self.resolve_dtype(dtype),
            device=self._resolve_factory_device(device),
        )

    def _ensure_tensor(self, x: Any) -> Any:
        return x if isinstance(x, self._torch.Tensor) else self.as_tensor(x)

    def cat(self, tensors: list[Any], dim: int = 0) -> Any:
        return self._torch.cat([self._ensure_tensor(t) for t in tensors], dim=dim)

    def stack(self, tensors: list[Any], dim: int = 0) -> Any:
        return self._torch.stack([self._ensure_tensor(t) for t in tensors], dim=dim)

    def equal(self, x: Any, y: Any) -> bool:
        return self._torch.equal(self._ensure_tensor(x), self._ensure_tensor(y))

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
        return x[indices]

    def select(self, x: Any, dim: int, index: int) -> Any:
        return x.select(dim, index)

    def diff(self, x: Any, dim: int = -1) -> Any:
        return self._torch.diff(x, dim=dim)

    def print(self, fmt: str, **kwargs) -> None:
        print(fmt.format(**kwargs))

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

    def clip(self, x: Any, min_value: Any, max_value: Any) -> Any:
        return self._torch.clamp(x, min=min_value, max=max_value)

    def repeat_interleave(
        self,
        x: Any,
        repeats: Any,
        dim: int | None = None,
        total_repeat_length: int | None = None,
    ) -> Any:
        x_t = self._ensure_tensor(x)
        rep = (
            self._ensure_tensor(repeats) if isinstance(repeats, np.ndarray) else repeats
        )
        return self._torch.repeat_interleave(
            x_t, rep, dim=dim, output_size=total_repeat_length
        )

    def cumsum(self, x: Any, dim: int = 0) -> Any:
        return self._torch.cumsum(self._ensure_tensor(x), dim=dim)

    def nonzero(self, x: Any, *, size: Any = None, fill_value: Any = None) -> Any:
        return self._torch.nonzero(self._ensure_tensor(x), as_tuple=False)

    def nonzero_1d(
        self, mask: Any, *, static_size: int | None = None, fill_value: int = -1
    ) -> Any:
        del static_size, fill_value
        return self._torch.nonzero(self._ensure_tensor(mask), as_tuple=False).reshape(
            -1
        )

    def dynamic_slice(self, x: Any, start: Any, size: Any) -> Any:
        """Simulates dynamic slicing using index_select."""
        # Note: robust for dynamic start without CPU sync if we index manually
        for i, (s, l) in enumerate(zip(start, size, strict=True)):
            idx = self._torch.arange(l, device=x.device, dtype=self._torch.int64) + s
            x = self._torch.index_select(x, i, idx)

        return x

    def bincount(self, x: Any, weights: Any | None = None, minlength: int = 0) -> Any:
        w = self._ensure_tensor(weights) if weights is not None else None
        return self._torch.bincount(
            self._ensure_tensor(x), weights=w, minlength=minlength
        )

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
