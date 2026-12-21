"""Native Axon module loader, backend-aware CUDA bootstrap, and DLPack importer."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import os
import sys
import threading
from typing import Any

from fluxway.common.tensor.backend.registry import TensorBackendRegistry
from fluxway.rpc.contracts import PayloadDeviceClass

_DLOPEN_FLAGS_LOCK = threading.Lock()


def _resolve_axon_module(injected: Any | None = None) -> Any:
    if injected is not None:
        return injected
    # Preserve RTLD_GLOBAL for UCX memory hooks (ucm) under a process lock.
    rtld_global = getattr(os, "RTLD_GLOBAL", 0)
    with _DLOPEN_FLAGS_LOCK:
        old_flags = sys.getdlopenflags() if hasattr(sys, "getdlopenflags") else None
        try:
            if old_flags is not None and rtld_global:
                sys.setdlopenflags(old_flags | rtld_global)
            return importlib.import_module("axon")
        except ImportError as exc:
            raise RuntimeError(
                "Axon transport requires the 'axon' package "
                "(https://github.com/MoFHeka/execution-ucx/tree/main/axon) to be installed."
            ) from exc
        finally:
            if old_flags is not None and rtld_global:
                sys.setdlopenflags(old_flags)


def _ensure_cuda_context_for_axon(
    local_device_id: int,
    *,
    backend_name: str = "hybrid",
) -> None:
    """Ensure a CUDA context is active using the worker's registered TensorBackend."""
    TensorBackendRegistry.ensure_cuda_context(backend_name, local_device_id)


def _resolve_from_dlpack_fn(
    backend_name: str, device_class: PayloadDeviceClass
) -> Callable[[Any], Any]:
    return TensorBackendRegistry.resolve_from_dlpack_fn(backend_name, device_class)


__all__ = [
    "_ensure_cuda_context_for_axon",
    "_resolve_axon_module",
    "_resolve_from_dlpack_fn",
]
