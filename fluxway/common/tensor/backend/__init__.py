"""TensorBackend registry and per-framework implementations."""

from __future__ import annotations

import contextlib

from fluxway.common.tensor.backend.base import (
    TensorBackend,
    allocate_mutable_buffer,
    infer_common_device,
    normalize_backend_family,
    target_domain_for_backend,
)
from fluxway.common.tensor.backend.hybrid import HybridBackend
from fluxway.common.tensor.backend.jax import JaxViewWrapper, JaxBackend
from fluxway.common.tensor.backend.registry import (
    TensorBackendRegistration,
    TensorBackendRegistry,
)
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


def set_backend(name: str) -> TensorBackend:
    global _BACKEND
    backend = TensorBackendRegistry.create(name)
    _BACKEND = backend
    return backend


def configure_worker_backend(name: str, device: str) -> TensorBackend:
    """Single-source-of-truth worker tensor backend initializer backed by TensorBackendRegistry."""
    global _BACKEND
    backend = TensorBackendRegistry.create_for_worker(name, device)
    backend.initialize_worker_runtime()
    _BACKEND = backend
    return backend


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
    "JaxViewWrapper",
    "JaxBackend",
    "TensorBackend",
    "TensorBackendRegistration",
    "TensorBackendRegistry",
    "TorchBackend",
    "allocate_mutable_buffer",
    "as_native_zerocopy",
    "configure_worker_backend",
    "ensure_cpu_serializable",
    "ensure_dlpack_compatible_ndarray",
    "force_writable",
    "get_backend",
    "infer_common_device",
    "normalize_backend_family",
    "prepare_cpu_view_for_object_store",
    "prepare_dlpack_input",
    "set_backend",
    "target_domain_for_backend",
    "use_backend",
]
