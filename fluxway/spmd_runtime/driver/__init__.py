"""SPMD Driver: Coordinates all workers within an SPMD (lazy subpackage facade)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fluxway.spmd_runtime.driver.credit import (
        CreditEdge,
        CreditUpdate,
        CreditWindow,
        UpstreamCreditState,
    )
    from fluxway.spmd_runtime.driver.driver import SPMDDriver
    from fluxway.spmd_runtime.driver.state_machine import DriverStateMachine
    from fluxway.spmd_runtime.driver.synchronizer import (
        MaxRankStepSkewSyncPolicy,
        SPMDSynchronizer,
        SyncPolicy,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "SPMDDriver": ("fluxway.spmd_runtime.driver.driver", "SPMDDriver"),
    "CreditUpdate": ("fluxway.spmd_runtime.driver.credit", "CreditUpdate"),
    "CreditWindow": ("fluxway.spmd_runtime.driver.credit", "CreditWindow"),
    "CreditEdge": ("fluxway.spmd_runtime.driver.credit", "CreditEdge"),
    "UpstreamCreditState": (
        "fluxway.spmd_runtime.driver.credit",
        "UpstreamCreditState",
    ),
    "SPMDSynchronizer": (
        "fluxway.spmd_runtime.driver.synchronizer",
        "SPMDSynchronizer",
    ),
    "SyncPolicy": ("fluxway.spmd_runtime.driver.synchronizer", "SyncPolicy"),
    "MaxRankStepSkewSyncPolicy": (
        "fluxway.spmd_runtime.driver.synchronizer",
        "MaxRankStepSkewSyncPolicy",
    ),
    "DriverStateMachine": (
        "fluxway.spmd_runtime.driver.state_machine",
        "DriverStateMachine",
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
    "SPMDDriver",
    "CreditUpdate",
    "CreditWindow",
    "CreditEdge",
    "UpstreamCreditState",
    "SPMDSynchronizer",
    "SyncPolicy",
    "MaxRankStepSkewSyncPolicy",
    "DriverStateMachine",
]
