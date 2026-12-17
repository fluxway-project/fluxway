"""SPMD Worker execution package (lazy facade avoiding eager Ray/worker imports)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.spmd_runtime.worker.mailbox import WorkerMailbox
    from fluxway.spmd_runtime.worker.worker import SPMDWorker

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SPMDWorker": ("fluxway.spmd_runtime.worker.worker", "SPMDWorker"),
    "WorkerMailbox": ("fluxway.spmd_runtime.worker.mailbox", "WorkerMailbox"),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr = spec
    value = getattr(importlib.import_module(module_path), attr)
    globals()[name] = value
    return value


__all__ = ["SPMDWorker", "WorkerMailbox"]
