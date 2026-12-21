"""
State Manager for global state management and snapshot persistence.

Responsibilities:
- Aggregate snapshot states received from all SPMDs
- Provide in-memory save/load interface (persistence backend is user responsibility)
- Track SPMD runtime states for monitoring
"""

from typing import Any

from fluxway.common.types import GlobalState, SPMDState


class ControlPlaneSnapshotStore:
    """
    Global State Manager.

    Stores snapshots keyed by checkpoint_id.  The snapshot payload is a nested dict:
        {spmd_id: {rank: worker_state_dict}}

    Persistence (writing to disk, GCS, etc.) is the caller's responsibility;
    this class provides the in-memory aggregation layer only.
    """

    def __init__(self):
        self._global_state: GlobalState = GlobalState()
        self._spmd_states: dict[str, SPMDState] = {}
        self._snapshot_store: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}

    # =========================================================================
    # Snapshot API (framework-level, no persistence)
    # =========================================================================

    def save_snapshot(
        self, checkpoint_id: str, spmd_states: dict[str, dict[int, dict[str, Any]]]
    ) -> None:
        self._snapshot_store[checkpoint_id] = spmd_states

    def load_snapshot(self, checkpoint_id: str) -> dict[str, dict[int, dict[str, Any]]]:
        if checkpoint_id not in self._snapshot_store:
            raise KeyError(f"Snapshot {checkpoint_id!r} not found")
        return self._snapshot_store[checkpoint_id]

    def list_snapshots(self) -> list[str]:
        return list(self._snapshot_store.keys())

    def delete_snapshot(self, checkpoint_id: str) -> None:
        if checkpoint_id not in self._snapshot_store:
            raise KeyError(f"Snapshot {checkpoint_id!r} not found")
        del self._snapshot_store[checkpoint_id]

    # =========================================================================
    # SPMD Runtime State
    # =========================================================================

    def update_spmd_state(self, spmd_id: str, state: SPMDState) -> None:
        self._spmd_states[spmd_id] = state

    def get_spmd_state(self, spmd_id: str) -> SPMDState | None:
        return self._spmd_states.get(spmd_id)

    def get_global_state(self) -> GlobalState:
        return self._global_state
