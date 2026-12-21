"""Open-Closed TensorBackend registry (Layer-0 SSOT)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import importlib.util
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

from fluxway.common.tensor.dlpack import _get_cupy_module, normalize_device_str

if TYPE_CHECKING:
    from fluxway.common.tensor.backend.base import TensorBackend


@dataclass(frozen=True, slots=True)
class TensorBackendRegistration:
    """Declarative plugin descriptor for a TensorBackend family."""

    canonical_name: str
    family: str
    factory: Callable[[str], TensorBackend]
    worker_factory: Callable[[str], TensorBackend]
    aliases: tuple[str, ...] = ()
    worker_supported: bool = True
    cuda_context_initializer: Callable[[int], bool] | None = None
    dlpack_importer_resolver: Callable[[Any], Callable[[Any], Any]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.canonical_name, str) or not self.canonical_name.strip():
            raise ValueError("canonical_name must be a non-empty string.")
        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError("family must be a non-empty string.")
        for alias in self.aliases:
            if not isinstance(alias, str) or not alias.strip():
                raise ValueError(f"Invalid backend alias {alias!r}.")

        object.__setattr__(self, "canonical_name", self.canonical_name.strip().lower())
        object.__setattr__(
            self, "aliases", tuple(a.strip().lower() for a in self.aliases)
        )
        if len(set(self.names)) != len(self.names):
            raise ValueError("Backend names and aliases must be distinct.")

    @property
    def names(self) -> tuple[str, ...]:
        return (self.canonical_name, *self.aliases)


class TensorBackendRegistry:
    """Resolve canonical names and aliases to the same immutable registration."""

    _LOCK = threading.Lock()
    _REGISTRATIONS: dict[str, TensorBackendRegistration] = {}

    @classmethod
    def register(
        cls,
        registration: TensorBackendRegistration,
        *,
        overwrite: bool = False,
    ) -> None:
        canonical = registration.canonical_name
        with cls._LOCK:
            for name in registration.names:
                owner = cls._REGISTRATIONS.get(name)
                if owner is not None and (
                    not overwrite or owner.canonical_name != canonical
                ):
                    raise ValueError(
                        f"Tensor backend name {name!r} is already registered to {owner.canonical_name!r}."
                    )
            cls._remove(canonical)
            cls._REGISTRATIONS.update(dict.fromkeys(registration.names, registration))

    @classmethod
    def _remove(cls, canonical: str) -> None:
        registration = cls._REGISTRATIONS.get(canonical)
        if registration is not None and registration.canonical_name == canonical:
            for name in registration.names:
                del cls._REGISTRATIONS[name]

    @classmethod
    def unregister(cls, name: str) -> None:
        with cls._LOCK:
            cls._remove(name.strip().lower())

    @classmethod
    def supported_worker_backends(cls) -> tuple[str, ...]:
        with cls._LOCK:
            return tuple(
                name
                for name, reg in cls._REGISTRATIONS.items()
                if name == reg.canonical_name and reg.worker_supported
            )

    @classmethod
    def _resolve_registration(
        cls, name: str, *, derived: bool = False, worker: bool = False
    ) -> TensorBackendRegistration:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"tensor_backend must be a non-empty str, got {name!r}.")
        key = name.strip().lower()
        with cls._LOCK:
            reg = cls._REGISTRATIONS.get(key)
            if reg is None and derived:
                while "_" in key:
                    key = key.rpartition("_")[0]
                    reg = cls._REGISTRATIONS.get(key)
                    if reg is not None and reg.canonical_name == key:
                        break
                else:
                    raise ValueError(f"Unsupported backend_name {name!r}.")
            if reg is None:
                raise ValueError(
                    f"Unknown tensor backend {name!r}; registered names: {sorted(cls._REGISTRATIONS)!r}."
                )
        if worker and not reg.worker_supported:
            raise ValueError(
                f"Unsupported worker tensor_backend={name!r}; expected one of {cls.supported_worker_backends()!r}."
            )
        return reg

    @classmethod
    def normalize_name(cls, name: str) -> str:
        return cls._resolve_registration(name).canonical_name

    @classmethod
    def normalize_worker_backend_name(cls, name: str) -> str:
        return cls._resolve_registration(name, worker=True).canonical_name

    @classmethod
    def normalize_family(cls, backend_name: str) -> str:
        return cls._resolve_registration(backend_name, derived=True).family

    @classmethod
    def create(cls, name: str) -> TensorBackend:
        reg = cls._resolve_registration(name)
        return reg.factory(name.strip().lower())

    @classmethod
    def create_for_worker(cls, name: str, device: str) -> TensorBackend:
        reg = cls._resolve_registration(name, worker=True)
        return reg.worker_factory(normalize_device_str(device))

    @classmethod
    def ensure_cuda_context(cls, backend_name: str, local_device_id: int) -> None:
        reg = cls._resolve_registration(backend_name, derived=True)
        initializer = reg.cuda_context_initializer
        if initializer is None or not initializer(local_device_id):
            raise RuntimeError(
                f"CUDA context requested for backend={backend_name!r} "
                f"local_device_id={local_device_id}, but matching CUDA runtime is unavailable."
            )

    @classmethod
    def resolve_from_dlpack_fn(
        cls, backend_name: str, device_class: Any
    ) -> Callable[[Any], Any]:
        reg = cls._resolve_registration(backend_name, derived=True)
        resolver = reg.dlpack_importer_resolver
        if resolver is None:
            raise RuntimeError(
                f"Backend {backend_name!r} does not register a DLPack importer."
            )
        return resolver(device_class)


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


def _torch_dlpack_importer(_device_class: Any) -> Callable[[Any], Any]:
    import torch

    return torch.from_dlpack


def _jax_dlpack_importer(_device_class: Any) -> Callable[[Any], Any]:
    import jax.dlpack as jdlpack

    return jdlpack.from_dlpack


def _hybrid_dlpack_importer(device_class: Any) -> Callable[[Any], Any]:
    if getattr(device_class, "value", device_class) == "cuda":
        cupy = _get_cupy_module()
        if cupy is not None:
            return cupy.from_dlpack
        raise RuntimeError(
            "CUDA receiver with hybrid backend requires CuPy for DLPack import."
        )
    return np.from_dlpack


def _build_hybrid_backend(raw_name: str) -> TensorBackend:
    from fluxway.common.tensor.backend.hybrid import HybridBackend

    if raw_name == "cupy":
        return HybridBackend(default_device="cuda")
    if raw_name in ("numba", "numba_cpu"):
        return HybridBackend(default_device="cpu", enable_numba_jit=True)
    return HybridBackend()


def _build_hybrid_worker_backend(device: str) -> TensorBackend:
    from fluxway.common.tensor.backend.hybrid import HybridBackend

    return HybridBackend(
        default_device=device,
        enable_numba_jit=device == "cpu",
    )


def _build_torch_backend(_raw_name: str) -> TensorBackend:
    from fluxway.common.tensor.backend.torch import TorchBackend

    return TorchBackend()


def _build_torch_worker_backend(device: str) -> TensorBackend:
    from fluxway.common.tensor.backend.torch import TorchBackend

    return TorchBackend(default_device=device)


def _build_jax_backend(_raw_name: str) -> TensorBackend:
    from fluxway.common.tensor.backend.jax import JaxBackend

    return JaxBackend()


def _build_jax_worker_backend(device: str) -> TensorBackend:
    from fluxway.common.tensor.backend.jax import JaxBackend

    return JaxBackend(default_device=device)


def _register_builtin_backends() -> None:
    TensorBackendRegistry.register(
        TensorBackendRegistration(
            canonical_name="hybrid",
            family="hybrid",
            aliases=("cupy", "numba", "numba_cpu"),
            worker_supported=True,
            factory=_build_hybrid_backend,
            worker_factory=_build_hybrid_worker_backend,
            cuda_context_initializer=_init_cupy_cuda,
            dlpack_importer_resolver=_hybrid_dlpack_importer,
        )
    )
    TensorBackendRegistry.register(
        TensorBackendRegistration(
            canonical_name="torch",
            family="torch",
            aliases=("pytorch",),
            worker_supported=True,
            factory=_build_torch_backend,
            worker_factory=_build_torch_worker_backend,
            cuda_context_initializer=_init_torch_cuda,
            dlpack_importer_resolver=_torch_dlpack_importer,
        )
    )
    TensorBackendRegistry.register(
        TensorBackendRegistration(
            canonical_name="jax",
            family="jax",
            aliases=(),
            worker_supported=True,
            factory=_build_jax_backend,
            worker_factory=_build_jax_worker_backend,
            cuda_context_initializer=_init_jax_cuda,
            dlpack_importer_resolver=_jax_dlpack_importer,
        )
    )


_register_builtin_backends()

__all__ = [
    "TensorBackendRegistration",
    "TensorBackendRegistry",
]
