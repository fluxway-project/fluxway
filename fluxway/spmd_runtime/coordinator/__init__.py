"""SPMD Coordinator: Coordinates all workers within an SPMD (lazy subpackage facade)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.spmd_runtime.coordinator.credit import (
        CreditEdge,
        CreditUpdate,
        CreditWindow,
        UpstreamCreditState,
    )
    from fluxway.spmd_runtime.coordinator.coordinator import SPMDCoordinator
    from fluxway.spmd_runtime.coordinator.state_machine import CoordinatorStateMachine
    from fluxway.spmd_runtime.coordinator.synchronizer import (
        MaxRankStepSkewSyncPolicy,
        SPMDSynchronizer,
        SyncPolicy,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SPMDCoordinator": (
        "fluxway.spmd_runtime.coordinator.coordinator",
        "SPMDCoordinator",
    ),
    "CreditUpdate": ("fluxway.spmd_runtime.coordinator.credit", "CreditUpdate"),
    "CreditWindow": ("fluxway.spmd_runtime.coordinator.credit", "CreditWindow"),
    "CreditEdge": ("fluxway.spmd_runtime.coordinator.credit", "CreditEdge"),
    "UpstreamCreditState": (
        "fluxway.spmd_runtime.coordinator.credit",
        "UpstreamCreditState",
    ),
    "SPMDSynchronizer": (
        "fluxway.spmd_runtime.coordinator.synchronizer",
        "SPMDSynchronizer",
    ),
    "SyncPolicy": ("fluxway.spmd_runtime.coordinator.synchronizer", "SyncPolicy"),
    "MaxRankStepSkewSyncPolicy": (
        "fluxway.spmd_runtime.coordinator.synchronizer",
        "MaxRankStepSkewSyncPolicy",
    ),
    "CoordinatorStateMachine": (
        "fluxway.spmd_runtime.coordinator.state_machine",
        "CoordinatorStateMachine",
    ),
}


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_path, attr = spec
    value = getattr(importlib.import_module(module_path), attr)
    globals()[name] = value
    return value


__all__ = [
    "SPMDCoordinator",
    "CreditUpdate",
    "CreditWindow",
    "CreditEdge",
    "UpstreamCreditState",
    "SPMDSynchronizer",
    "SyncPolicy",
    "MaxRankStepSkewSyncPolicy",
    "CoordinatorStateMachine",
]
