"""Layer-2 transport configuration defaults and validators (SSOT)."""

from __future__ import annotations

import math

DEFAULT_TRANSPORT_TYPE: str = "ray"
DEFAULT_AXON_TIMEOUT_MS: int = 3000
DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES: int = 1024 * 1024
DEFAULT_RAY_RDT_BACKEND: str = "nixl"
DEFAULT_RAY_RDT_MIN_BYTES: int = 64 * 1024
DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S: float = 30.0


def validate_ray_object_store_threshold_bytes(value: int) -> int:
    """Validate that a Ray Object Store spill threshold is a strict non-negative int."""
    return validate_non_negative_int(
        value, field_name="data_plane_ray_object_store_threshold_bytes"
    )


def validate_non_negative_int(value: int, *, field_name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field_name} must be a non-negative int, got {value!r}.")
    return value


def validate_positive_timeout_s(value: float, *, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(
            f"{field_name} must be a finite positive number, got {value!r}."
        )
    return float(value)


def validate_rdt_backend_name(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"rdt_backend must be a non-empty str, got {value!r}.")
    return value.strip().lower()


__all__ = [
    "DEFAULT_AXON_TIMEOUT_MS",
    "DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES",
    "DEFAULT_RAY_RDT_BACKEND",
    "DEFAULT_RAY_RDT_MIN_BYTES",
    "DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S",
    "DEFAULT_TRANSPORT_TYPE",
    "validate_non_negative_int",
    "validate_positive_timeout_s",
    "validate_ray_object_store_threshold_bytes",
    "validate_rdt_backend_name",
]
