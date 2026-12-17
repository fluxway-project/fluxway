"""On-demand Ray State API inspector (zero steady-state GCS polling by default)."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, is_dataclass
import time
from typing import Any

from fluxway.monitoring.schema import RayClusterStateSnapshot


def _to_plain_dict(item: Any) -> dict[str, Any]:
    if isinstance(item, dict):
        return dict(item)
    if is_dataclass(item) and not isinstance(item, type):
        return asdict(item)
    model_dump = getattr(item, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dumped
    raw = getattr(item, "__dict__", None)
    if isinstance(raw, dict):
        return dict(raw)
    return {"value": repr(item)}


class RayStateInspector:
    """Queries Ray State API on demand (or opt-in low-frequency Controller poll)."""

    def _capture_sync(self, *, timeout_s: float) -> RayClusterStateSnapshot:
        import ray
        from ray.util.state import list_actors, list_cluster_events, list_nodes

        if not ray.is_initialized():
            raise RuntimeError("RayStateInspector requires an initialized Ray runtime.")
        timeout_int = max(1, int(timeout_s))
        try:
            nodes = tuple(_to_plain_dict(n) for n in list_nodes(timeout=timeout_int))
            actors = tuple(_to_plain_dict(a) for a in list_actors(timeout=timeout_int))
            events = tuple(
                _to_plain_dict(e) for e in list_cluster_events(timeout=timeout_int)
            )
        except Exception as exc:
            raise RuntimeError(
                f"Ray State API query failed (ensure Ray Dashboard/State API is reachable): {exc}"
            ) from exc
        return RayClusterStateSnapshot(
            timestamp=time.time(),
            nodes=nodes,
            actors=actors,
            cluster_events=events,
        )

    async def capture_snapshot(
        self, *, timeout_s: float = 5.0
    ) -> RayClusterStateSnapshot:
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s!r}.")
        return await asyncio.to_thread(self._capture_sync, timeout_s=timeout_s)
