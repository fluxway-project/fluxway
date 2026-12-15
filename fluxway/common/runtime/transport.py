"""Layer-2 transport configuration defaults and validators (SSOT)."""

from __future__ import annotations

DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES: int = 1024 * 1024


def validate_ray_object_store_threshold_bytes(value: int) -> int:
    """Validate that a Ray Object Store spill threshold is a strict non-negative int."""
    if type(value) is not int or value < 0:
        raise ValueError(
            "data_plane_ray_object_store_threshold_bytes must be a non-negative int, "
            f"got {value!r}."
        )
    return value


__all__ = [
    "DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES",
    "validate_ray_object_store_threshold_bytes",
]
