from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable, Mapping
import logging
import math
from typing import Any

import numpy as np

from fluxway.profiler.record import ProfilerSnapshot, RecordingChange, TraceMetadata

_FAILED = object()


def _cancel_if_ray_object_ref(awaitable: object) -> None:
    try:
        import ray
    except ImportError:
        return
    if isinstance(awaitable, ray.ObjectRef):
        try:
            ray.cancel(awaitable, force=False)
        except Exception:
            pass


async def collect_snapshots[K, V](
    requests: Mapping[K, Callable[[], Awaitable[V]]],
    *,
    best_effort: bool,
    timeout_s: float | None,
    owner: str,
) -> dict[K, V]:
    """Isolate both RPC submission and response failures for each actor."""
    if timeout_s is not None and (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError(
            f"timeout_s must be a positive finite number or None, got {timeout_s!r}."
        )

    keys = tuple(requests.keys())

    async def capture(key: K) -> Any:
        awaitable: Awaitable[V] | None = None
        try:
            awaitable = requests[key]()
            if timeout_s is None:
                return await awaitable
            async with asyncio.timeout(timeout_s):
                return await awaitable
        except TimeoutError as exc:
            if awaitable is not None:
                _cancel_if_ray_object_ref(awaitable)
            if not best_effort:
                raise
            logging.getLogger(__name__).warning(
                "Profiler snapshot timed out for %s/%s: %r", owner, key, exc
            )
            return _FAILED
        except asyncio.CancelledError:
            if awaitable is not None:
                _cancel_if_ray_object_ref(awaitable)
            raise
        except Exception as exc:
            if not best_effort:
                raise
            logging.getLogger(__name__).warning(
                "Profiler snapshot failed for %s/%s: %r", owner, key, exc
            )
            return _FAILED

    results = await asyncio.gather(*(capture(key) for key in keys))
    return {
        key: value
        for key, value in zip(keys, results, strict=True)
        if value is not _FAILED and value is not None
    }


async def apply_recording_change[K](
    actors: Mapping[K, Any], change: RecordingChange, *, owner: str
) -> dict[K, Any]:
    """Drain the entire fan-out before returning, including submission failures."""

    async def apply(key: K) -> Any:
        try:
            return await actors[key].set_profiler_recording.remote(change)
        except Exception as error:
            error.add_note(f"Profiler transition failed on {owner}/{key}")
            raise

    results = await asyncio.gather(
        *(apply(key) for key in actors), return_exceptions=True
    )
    failures = [result for result in results if isinstance(result, BaseException)]
    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup(f"Profiler transition failed on {owner}", failures)
    return dict(zip(actors, results, strict=True))


def merge_profiler_snapshots(
    snapshots: Iterable[ProfilerSnapshot | None],
    *,
    process_name: str,
) -> ProfilerSnapshot | None:
    present = [snapshot for snapshot in snapshots if snapshot is not None]
    if not present:
        return None

    if len(present) == 1 and present[0]["monotonic_to_epoch_offset_ns"] == 0:
        return {**present[0], "process_name": process_name}
    # Ray arrays may be read-only. Copy each row once into its final position.
    records = np.empty(
        (sum(len(item["records"]) for item in present), present[0]["records"].shape[1]),
        dtype=np.int64,
    )
    cursor = 0
    names_by_id: dict[int, str] = {}
    payload_fields_by_name_id: dict[int, tuple[str, ...]] = {}
    clock_uncertainty_ns = 0

    for snapshot in present:
        metadata = snapshot["metadata"]
        _merge_names(names_by_id, metadata.names_by_id)
        _merge_payload_fields(
            payload_fields_by_name_id,
            metadata.payload_fields_by_name_id,
        )
        end = cursor + len(snapshot["records"])
        records_array = records[cursor:end]
        records_array[:] = snapshot["records"]
        cursor = end
        records_array[:, 1] += snapshot["monotonic_to_epoch_offset_ns"]
        clock_uncertainty_ns = max(
            clock_uncertainty_ns,
            snapshot["clock_uncertainty_ns"],
        )

    return {
        "records": records,
        "metadata": TraceMetadata(
            names_by_id=names_by_id,
            payload_fields_by_name_id=payload_fields_by_name_id,
        ),
        "process_name": process_name,
        "monotonic_to_epoch_offset_ns": 0,
        "clock_uncertainty_ns": clock_uncertainty_ns,
    }


def _merge_names(target: dict[int, str], incoming: Mapping[int, str]) -> None:
    for ident, name in incoming.items():
        existing = target.get(ident)
        if existing is not None and existing != name:
            raise ValueError(
                f"profiler metadata name id conflict for id={ident}: "
                f"{existing!r} != {name!r}."
            )
        target[ident] = name


def _merge_payload_fields(
    target: dict[int, tuple[str, ...]],
    incoming: Mapping[int, tuple[str, ...]],
) -> None:
    for ident, fields in incoming.items():
        existing = target.get(ident)
        if existing is not None and existing != fields:
            raise ValueError(
                f"profiler payload schema conflict for name_id={ident}: "
                f"{existing!r} != {fields!r}."
            )
        target[ident] = fields
