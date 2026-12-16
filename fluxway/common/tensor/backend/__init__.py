"""TensorBackend registry and per-framework implementations."""

from __future__ import annotations

import contextlib

from fluxway.common.tensor.backend.base import (
    TensorBackend,
    allocate_mutable_buffer,
    normalize_backend_family,
    target_domain_for_backend,
)
from fluxway.common.tensor.backend.hybrid import HybridBackend
from fluxway.common.tensor.backend.jax import JAXViewWrapper, JaxBackend
from fluxway.common.tensor.backend.torch import TorchBackend
from fluxway.common.tensor.dlpack import (
    DLPackCompatibleNDArray,
    DLPackObject,
    as_native_zerocopy,
    ensure_cpu_serializable,
    ensure_dlpack_compatible_ndarray,
    force_writable,
    prepare_cpu_view_for_object_store,
    prepare_dlpack_input,
)


_BACKEND: TensorBackend | None = None


def get_backend() -> TensorBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = HybridBackend()
    return _BACKEND


def set_backend(name: str):
    global _BACKEND
    if name.lower() == "jax":
        _BACKEND = JaxBackend()
    elif name.lower() in ["torch", "pytorch"]:
        _BACKEND = TorchBackend()
    elif name.lower() == "cupy":
        _BACKEND = HybridBackend(default_device="gpu")
    elif name.lower() in ("numba", "numba_cpu"):
        _BACKEND = HybridBackend(default_device="cpu", enable_numba_jit=True)
    elif name.lower() == "hybrid":
        _BACKEND = HybridBackend()
    else:
        raise ValueError(f"Unknown backend: {name}")


def set_hybrid_device(device: str) -> None:
    global _BACKEND
    backend = HybridBackend(
        default_device=device,
        enable_numba_jit=device == "cpu",
    )
    backend.initialize_worker_runtime()
    _BACKEND = backend


@contextlib.contextmanager
def use_backend(name: str):
    global _BACKEND
    old_backend = _BACKEND
    try:
        set_backend(name)
        yield
    finally:
        _BACKEND = old_backend


__all__ = [
    "DLPackCompatibleNDArray",
    "DLPackObject",
    "HybridBackend",
    "JAXViewWrapper",
    "JaxBackend",
    "TensorBackend",
    "TorchBackend",
    "allocate_mutable_buffer",
    "as_native_zerocopy",
    "ensure_cpu_serializable",
    "ensure_dlpack_compatible_ndarray",
    "force_writable",
    "get_backend",
    "normalize_backend_family",
    "prepare_cpu_view_for_object_store",
    "prepare_dlpack_input",
    "set_backend",
    "set_hybrid_device",
    "target_domain_for_backend",
    "use_backend",
]
