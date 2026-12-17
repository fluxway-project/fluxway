"""Native Axon module loader, backend-aware CUDA bootstrap, and DLPack importer."""

from __future__ import annotations

from collections.abc import Callable
import importlib
import importlib.util
import os
import sys
import threading
from typing import Any

import numpy as np

from fluxway.common.tensor.backend.base import normalize_backend_family
from fluxway.common.tensor.dlpack import _get_cupy_module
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


def _init_torch_cuda(local_device_id: int) -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    torch.cuda.init()
    torch.cuda.set_device(local_device_id)
    _ = torch.empty(1, dtype=torch.uint8, device=f"cuda:{local_device_id}")
    return True


def _init_jax_cuda(local_device_id: int) -> bool:
    if importlib.util.find_spec("jax") is None:
        return False
    import jax
    import jax.numpy as jnp

    devices = [d for d in jax.devices() if d.platform in ("cuda", "gpu")]
    if not devices:
        return False
    selected = next(
        (d for d in devices if getattr(d, "id", None) == local_device_id),
        devices[local_device_id] if 0 <= local_device_id < len(devices) else None,
    )
    if selected is None:
        raise ValueError(
            f"JAX CUDA device ordinal {local_device_id} is out of range for "
            f"{len(devices)} visible device(s)."
        )
    _ = jnp.zeros((1,), dtype=jnp.uint8, device=selected)
    return True


def _init_cupy_cuda(local_device_id: int) -> bool:
    cupy = _get_cupy_module()
    if cupy is None:
        return False
    with cupy.cuda.Device(local_device_id):
        _ = cupy.empty((1,), dtype=cupy.uint8)
    return True


def _ensure_cuda_context_for_axon(
    local_device_id: int,
    *,
    backend_name: str = "hybrid",
) -> None:
    """Ensure a CUDA context is active using the worker's configured backend."""
    family = normalize_backend_family(backend_name)
    if family == "torch":
        init_fn = _init_torch_cuda
    elif family == "jax":
        init_fn = _init_jax_cuda
    else:
        init_fn = _init_cupy_cuda
    if init_fn(local_device_id):
        return
    raise RuntimeError(
        f"Axon CUDA endpoint requested for backend={backend_name!r} "
        f"local_device_id={local_device_id}, but matching CUDA runtime is unavailable."
    )


def _resolve_from_dlpack_fn(
    backend_name: str, device_class: PayloadDeviceClass
) -> Callable[[Any], Any]:
    family = normalize_backend_family(backend_name)
    if family == "torch":
        import torch

        return torch.from_dlpack
    if family == "jax":
        import jax.dlpack as jdlpack

        return jdlpack.from_dlpack
    if device_class is PayloadDeviceClass.CUDA:
        cupy = _get_cupy_module()
        if cupy is not None:
            return cupy.from_dlpack
        raise RuntimeError(
            "Axon CUDA receiver with hybrid backend requires CuPy for DLPack import."
        )
    return np.from_dlpack


__all__ = [
    "_ensure_cuda_context_for_axon",
    "_resolve_axon_module",
    "_resolve_from_dlpack_fn",
]
