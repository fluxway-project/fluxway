"""Zero-dependency transport stream markers for @data_type annotations."""

from __future__ import annotations

from typing import Annotated, TypeVar

T = TypeVar("T")


class DataFlow:
    """Marker for Worker-to-Worker (Data Plane) transport. Supports sharding."""


class ControlFlow:
    """Marker for Coordinator-to-Coordinator (Control Plane) transport. Broadcast to all workers."""


Data = Annotated[T, DataFlow]
Control = Annotated[T, ControlFlow]
