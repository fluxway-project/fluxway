"""Ray Direct Transport (RDT) configuration and OCP backend capability registry."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
import threading
from typing import Any

from fluxway.common.runtime.transport import (
    DEFAULT_RAY_RDT_BACKEND,
    DEFAULT_RAY_RDT_MIN_BYTES,
    DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S,
    validate_non_negative_int,
    validate_positive_timeout_s,
    validate_rdt_backend_name,
)
from fluxway.rpc.contracts import TransportConfig
from fluxway.rpc.transports.ray.resolver import ExclusiveThreadExecutor


@dataclass(frozen=True, slots=True)
class RayRdtConfig(TransportConfig):
    transport_type: str = "ray_rdt"
    rdt_backend: str = DEFAULT_RAY_RDT_BACKEND
    min_bytes: int = DEFAULT_RAY_RDT_MIN_BYTES
    register_memory_pool_bytes: int | None = None
    target_device: str | None = None
    wait_freed_timeout_s: float = DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S
    strict_wait_freed: bool = True

    def __post_init__(self) -> None:
        normalized = validate_rdt_backend_name(self.rdt_backend)
        object.__setattr__(self, "rdt_backend", normalized)
        validate_non_negative_int(self.min_bytes, field_name="min_bytes")
        if self.register_memory_pool_bytes is not None:
            validate_non_negative_int(
                self.register_memory_pool_bytes,
                field_name="register_memory_pool_bytes",
            )
        if self.target_device is not None and (
            not isinstance(self.target_device, str) or not self.target_device.strip()
        ):
            raise ValueError(
                f"target_device must be a non-empty str or None, got {self.target_device!r}."
            )
        if type(self.strict_wait_freed) is not bool:
            raise TypeError(
                f"strict_wait_freed must be bool, got {type(self.strict_wait_freed).__name__}."
            )
        validate_positive_timeout_s(
            self.wait_freed_timeout_s,
            field_name="wait_freed_timeout_s",
        )


def _bind_nixl_cuda_stream(stream: Any) -> None:
    from ray.experimental.rdt import set_nixl_cuda_stream

    set_nixl_cuda_stream(stream)


def _register_nixl_memory_pool(pool_bytes: int, device: Any) -> None:
    from ray.experimental.rdt import register_nixl_memory_pool

    register_nixl_memory_pool(pool_bytes, device)


def _validate_nixl_runtime(backend: str) -> None:
    import_rdt_util().get_tensor_transport_manager(backend).get_nixl_agent()


def _validate_cuda_ipc_runtime(backend: str) -> None:
    import ray
    import torch

    if (
        not ray.is_initialized()
        or not ray.get_gpu_ids()
        or not torch.cuda.is_available()
    ):
        raise RuntimeError(f"{backend} requires a CUDA device assigned by Ray.")


@dataclass(frozen=True, slots=True)
class RdtBackendCapabilities:
    """Declarative capability descriptor for one-sided Ray RDT backends (OCP)."""

    preserve_host_payloads: bool = True
    supports_direct_target_buffers: bool = False
    supports_memory_pool: bool = False
    bind_cuda_stream: Callable[[Any], None] | None = None
    register_memory_pool: Callable[[int, Any], None] | None = None
    validate_runtime: Callable[[str], None] | None = None
    fetch_executor: ExclusiveThreadExecutor | None = None


NIXL_FETCH_EXECUTOR = ExclusiveThreadExecutor(name="fluxway-nixl-fetch")

_RDT_CAPABILITIES_LOCK = threading.RLock()
_RDT_BACKEND_CAPABILITIES: dict[str, RdtBackendCapabilities] = {
    "NIXL": RdtBackendCapabilities(
        preserve_host_payloads=True,
        supports_direct_target_buffers=True,
        supports_memory_pool=True,
        bind_cuda_stream=_bind_nixl_cuda_stream,
        register_memory_pool=_register_nixl_memory_pool,
        validate_runtime=_validate_nixl_runtime,
        fetch_executor=NIXL_FETCH_EXECUTOR,
    ),
    "CUDA_IPC": RdtBackendCapabilities(
        preserve_host_payloads=False,
        supports_direct_target_buffers=False,
        supports_memory_pool=False,
        validate_runtime=_validate_cuda_ipc_runtime,
    ),
}
_DEFAULT_RDT_CAPABILITIES = RdtBackendCapabilities()
_RDT_RUNTIME_LOCK = threading.Lock()
_VALIDATED_RDT_RUNTIMES: dict[str, Callable[[str], None]] = {}


def register_rdt_backend_capabilities(
    backend_name: str,
    capabilities: RdtBackendCapabilities,
) -> None:
    """Register capabilities for a custom one-sided Ray RDT TensorTransportManager."""
    key = backend_name.strip().upper()
    if not key:
        raise ValueError("backend_name must be a non-empty string.")
    with _RDT_CAPABILITIES_LOCK:
        _RDT_BACKEND_CAPABILITIES[key] = capabilities


def get_rdt_backend_capabilities(backend_name: str) -> RdtBackendCapabilities:
    key = backend_name.strip().upper()
    with _RDT_CAPABILITIES_LOCK:
        return _RDT_BACKEND_CAPABILITIES.get(key, _DEFAULT_RDT_CAPABILITIES)


def import_rdt_util() -> Any:
    try:
        from ray.experimental.rdt import util as rdt_util

        return rdt_util
    except ImportError as exc:
        raise RuntimeError(
            "Ray Direct Transport (ray.experimental.rdt) is unavailable in this Ray installation."
        ) from exc


def validate_one_sided_rdt_backend(backend: str) -> str:
    """Validate that *backend* is registered in Ray RDT and supports one-sided ray.put."""
    rdt_util = import_rdt_util()
    normalized = rdt_util.normalize_and_validate_tensor_transport(backend)
    if not rdt_util.is_one_sided_transport(normalized):
        raise ValueError(
            f"RayRdtDataPlane requires a one-sided RDT backend (e.g. 'nixl', 'cuda_ipc', "
            f"or a custom one-sided TensorTransportManager); got collective backend {backend!r}. "
            "Collective RDT backends cannot be used with ray.put() on asynchronous Fluxway edges."
        )
    return normalized


def _validate_runtime_once(backend: str, validate: Callable[[str], None]) -> None:
    with _RDT_RUNTIME_LOCK:
        if _VALIDATED_RDT_RUNTIMES.get(backend) is not validate:
            validate(backend)
            _VALIDATED_RDT_RUNTIMES[backend] = validate


async def validate_rdt_runtime(backend: str, *, endpoint: str) -> None:
    validate = get_rdt_backend_capabilities(backend).validate_runtime
    if validate is None or _VALIDATED_RDT_RUNTIMES.get(backend) is validate:
        return
    try:
        await asyncio.to_thread(_validate_runtime_once, backend, validate)
    except Exception as exc:
        raise RuntimeError(
            f"Ray RDT backend {backend!r} is unavailable {endpoint}. "
            'Select transport_type="ray" to use the Ray object store.'
        ) from exc


__all__ = [
    "NIXL_FETCH_EXECUTOR",
    "RayRdtConfig",
    "RdtBackendCapabilities",
    "get_rdt_backend_capabilities",
    "import_rdt_util",
    "register_rdt_backend_capabilities",
    "validate_one_sided_rdt_backend",
]
