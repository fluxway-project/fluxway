"""Lazy facade for read-only resource and Ray cluster state collectors."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.monitoring.collectors.process import collect_process_resources
    from fluxway.monitoring.collectors.ray_state import RayStateInspector

_EXPORTS = {
    "RayStateInspector": (
        "fluxway.monitoring.collectors.ray_state",
        "RayStateInspector",
    ),
    "collect_process_resources": (
        "fluxway.monitoring.collectors.process",
        "collect_process_resources",
    ),
}

__all__ = ["RayStateInspector", "collect_process_resources"]


def __getattr__(name: str) -> Any:
    entry = _EXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr = entry
    val = getattr(importlib.import_module(mod_path), attr)
    globals()[name] = val
    return val
