"""Layer 4 actor-scoped and eager monitoring runtimes (lazy facade)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.monitoring.runtimes.controller import ControllerMonitorRuntime
    from fluxway.monitoring.runtimes.coordinator import CoordinatorMonitorRuntime
    from fluxway.monitoring.runtimes.eager import (
        EagerMonitorSession,
        current_eager_session,
        eager_session,
    )
    from fluxway.monitoring.runtimes.worker import WorkerMonitorRuntime

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ControllerMonitorRuntime": (
        "fluxway.monitoring.runtimes.controller",
        "ControllerMonitorRuntime",
    ),
    "CoordinatorMonitorRuntime": (
        "fluxway.monitoring.runtimes.coordinator",
        "CoordinatorMonitorRuntime",
    ),
    "EagerMonitorSession": (
        "fluxway.monitoring.runtimes.eager",
        "EagerMonitorSession",
    ),
    "WorkerMonitorRuntime": (
        "fluxway.monitoring.runtimes.worker",
        "WorkerMonitorRuntime",
    ),
    "current_eager_session": (
        "fluxway.monitoring.runtimes.eager",
        "current_eager_session",
    ),
    "eager_session": ("fluxway.monitoring.runtimes.eager", "eager_session"),
}

__all__ = [
    "ControllerMonitorRuntime",
    "CoordinatorMonitorRuntime",
    "EagerMonitorSession",
    "WorkerMonitorRuntime",
    "current_eager_session",
    "eager_session",
]


def __getattr__(name: str) -> Any:
    entry = _LAZY_EXPORTS.get(name)
    if entry is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr_name = entry
    value = getattr(importlib.import_module(module_path), attr_name)
    globals()[name] = value
    return value
