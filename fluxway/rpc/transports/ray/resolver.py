"""Unified Ray ObjectRef / RDT external segment resolver with O(1) declarative discovery."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import dataclass
import threading
from typing import Any

from fluxway.rpc.contracts import (
    ReservedTargetSlice,
    TargetPlacementProvider,
    TransportFrameEnvelope,
)


@dataclass(frozen=True, slots=True)
class PreparedTargetBuffers:
    """Return value of ``prepare_target_buffers`` keeping target storage strongly pinned."""

    pinned: Any
    placed_frame_segments: frozenset[tuple[int, int]] = frozenset()
    reservations: tuple[Mapping[int, ReservedTargetSlice], ...] = ()


@dataclass(frozen=True, slots=True)
class ExternalSegmentDecoderEntry:
    """C-dict keyed decoder registration for an external ObjectRef-backed segment type."""

    extract_ref: Callable[[Any], Any]
    decode: Callable[[Any, Any], Any]
    pre_get: Callable[[Any, Any], None] | None = None
    native_await: bool = False
    prepare_target_buffers: (
        Callable[[Any, list[tuple[Any, Any, int, int]], TargetPlacementProvider], Any]
        | None
    ) = None
    decode_placed: Callable[[Any, Any], Any] | None = None


type _RefBindings = list[tuple[Any, Any, int, int]]
type _Requests = dict[Any, tuple[ExternalSegmentDecoderEntry, _RefBindings]]
type _FrameDecoders = list[tuple[int, ExternalSegmentDecoderEntry, Any]]
type _DecodePlan = list[tuple[int, _FrameDecoders]]
type _BatchGet = Callable[[list[Any]], list[Any]]

_DECODER_REGISTRY_LOCK = threading.RLock()
_MISSING: Any = object()
_MAX_NEGATIVE_CACHE_ENTRIES = 256


def _validate_decoder_entry(entry: ExternalSegmentDecoderEntry) -> None:
    if entry.native_await and (
        entry.pre_get is not None or entry.prepare_target_buffers is not None
    ):
        raise ValueError("Native references cannot require thread-local pre_get.")


def _fetch_sync(
    requests: _Requests,
    batch_get: _BatchGet | None,
    placement_provider: TargetPlacementProvider | None = None,
) -> tuple[dict[Any, Any], set[tuple[int, int]]]:
    # Strong-reference anchor keeping target buffers and backing storage alive
    # across ray.get() (Ray 2.61 RDTManager holds weakrefs only).
    pinned_target_refs: list[Any] = []
    placed_frame_segments: set[tuple[int, int]] = set()
    all_reservations: list[Mapping[int, ReservedTargetSlice]] = []
    try:
        for ref, (entry, bindings) in requests.items():
            prepared: PreparedTargetBuffers | None = None
            if (
                placement_provider is not None
                and entry.prepare_target_buffers is not None
            ):
                prepared = entry.prepare_target_buffers(
                    ref, bindings, placement_provider
                )
            if prepared is not None:
                pinned_target_refs.append(prepared.pinned)
                placed_frame_segments.update(prepared.placed_frame_segments)
                if prepared.reservations:
                    all_reservations.extend(prepared.reservations)
            elif entry.pre_get is not None:
                entry.pre_get(ref, bindings[0][0])

        if batch_get is None:
            import ray

            batch_get = ray.get
        values = batch_get(list(requests))
        return dict(zip(requests, values, strict=True)), placed_frame_segments
    except BaseException:
        if placement_provider is not None:
            for frame_res in all_reservations:
                if frame_res:
                    placement_provider.release_reservations(frame_res)
        raise
    finally:
        pinned_target_refs.clear()


async def _fetch_native(refs: list[Any]) -> dict[Any, Any]:
    values = await asyncio.gather(*refs)
    return dict(zip(refs, values, strict=True))


class UnifiedExternalSegmentResolver:
    """Resolve each external reference once, retaining frame and segment order.

    Supports both explicit ``register()`` and zero-side-effect declarative
    discovery via an ``external_segment_decoder()`` classmethod on segment types.
    Hot-path lookup is a single C-dict access for both hits and cached misses.
    """

    __slots__ = ("_decoders", "_negative_count")

    def __init__(self) -> None:
        self._decoders: dict[type, ExternalSegmentDecoderEntry | None] = {}
        self._negative_count = 0

    def register(
        self,
        segment_type: type,
        *,
        extract_ref: Callable[[Any], Any],
        decode: Callable[[Any, Any], Any],
        pre_get: Callable[[Any, Any], None] | None = None,
        native_await: bool = False,
        prepare_target_buffers: (
            Callable[
                [Any, list[tuple[Any, Any, int, int]], TargetPlacementProvider], Any
            ]
            | None
        ) = None,
        decode_placed: Callable[[Any, Any], Any] | None = None,
    ) -> None:
        entry = ExternalSegmentDecoderEntry(
            extract_ref=extract_ref,
            decode=decode,
            pre_get=pre_get,
            native_await=native_await,
            prepare_target_buffers=prepare_target_buffers,
            decode_placed=decode_placed,
        )
        _validate_decoder_entry(entry)
        with _DECODER_REGISTRY_LOCK:
            if segment_type in self._decoders and self._decoders[segment_type] is None:
                self._negative_count -= 1
            self._decoders[segment_type] = entry

    def _discover_decoder(self, seg_type: type) -> ExternalSegmentDecoderEntry | None:
        factory = getattr(seg_type, "external_segment_decoder", None)
        entry: ExternalSegmentDecoderEntry | None = None
        if callable(factory):
            candidate = factory()
            if not isinstance(candidate, ExternalSegmentDecoderEntry):
                raise TypeError(
                    f"{seg_type.__name__}.external_segment_decoder() must return "
                    f"ExternalSegmentDecoderEntry, got {type(candidate).__name__}."
                )
            _validate_decoder_entry(candidate)
            entry = candidate
        with _DECODER_REGISTRY_LOCK:
            existing = self._decoders.get(seg_type, _MISSING)
            if existing is not _MISSING:
                return existing
            if entry is not None:
                self._decoders[seg_type] = entry
                return entry
            if self._negative_count < _MAX_NEGATIVE_CACHE_ENTRIES:
                self._decoders[seg_type] = None
                self._negative_count += 1
            return None

    @property
    def registered_types(self) -> tuple[type, ...]:
        with _DECODER_REGISTRY_LOCK:
            return tuple(t for t, e in self._decoders.items() if e is not None)

    def _collect(
        self, frames: tuple[TransportFrameEnvelope, ...]
    ) -> tuple[_Requests, _DecodePlan]:
        requests: _Requests = {}
        plan: _DecodePlan = []
        decoders = self._decoders
        for frame_idx, frame in enumerate(frames):
            segments: _FrameDecoders = []
            for seg_idx, seg in enumerate(frame.payload_segments):
                seg_type = type(seg)
                entry = decoders.get(seg_type, _MISSING)
                if entry is _MISSING:
                    entry = self._discover_decoder(seg_type)
                if entry is None:
                    continue
                ref = entry.extract_ref(seg)
                request = requests.get(ref)
                if request is None:
                    bindings: _RefBindings = []
                    requests[ref] = (entry, bindings)
                else:
                    previous, bindings = request
                    if previous is not entry:
                        raise ValueError(
                            "Conflicting decoder registrations for one ObjectRef."
                        )
                if (
                    entry.prepare_target_buffers is not None
                    or entry.pre_get is not None
                ):
                    bindings.append((seg, frame.header, frame_idx, seg_idx))
                segments.append((seg_idx, entry, ref))
            if segments:
                plan.append((frame_idx, segments))
        return requests, plan

    @staticmethod
    def _decode(
        frames: tuple[TransportFrameEnvelope, ...],
        plan: _DecodePlan,
        values: dict[Any, Any],
        placed_frame_segments: set[tuple[int, int]] | None = None,
    ) -> tuple[TransportFrameEnvelope, ...]:
        resolved = list(frames)
        for frame_idx, segments in plan:
            frame = frames[frame_idx]
            payloads = list(frame.payload_segments)
            for seg_idx, entry, ref in segments:
                decode = entry.decode
                if (
                    placed_frame_segments
                    and entry.decode_placed is not None
                    and (frame_idx, seg_idx) in placed_frame_segments
                ):
                    decode = entry.decode_placed
                payloads[seg_idx] = decode(payloads[seg_idx], values[ref])
            resolved[frame_idx] = TransportFrameEnvelope(
                header=frame.header,
                payload_segments=tuple(payloads),
                producer_events=frame.producer_events,
            )
        return tuple(resolved)

    def _resolve_threaded(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        plan: _DecodePlan,
        requests: _Requests,
        batch_get: _BatchGet | None,
        placement_provider: TargetPlacementProvider | None,
    ) -> tuple[TransportFrameEnvelope, ...]:
        values, placed = _fetch_sync(requests, batch_get, placement_provider)
        return self._decode(frames, plan, values, placed)

    def resolve_sync(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        batch_get: _BatchGet | None = None,
        placement_provider: TargetPlacementProvider | None = None,
    ) -> tuple[TransportFrameEnvelope, ...]:
        requests, plan = self._collect(frames)
        if not requests:
            return frames
        return self._resolve_threaded(
            frames, plan, requests, batch_get, placement_provider
        )

    async def resolve(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        batch_get: _BatchGet | None = None,
        placement_provider: TargetPlacementProvider | None = None,
    ) -> tuple[TransportFrameEnvelope, ...]:
        requests, plan = self._collect(frames)
        if not requests:
            return frames
        native = [
            ref
            for ref, (entry, _) in requests.items()
            if entry.native_await and batch_get is None
        ]
        if not native:
            return await asyncio.to_thread(
                self._resolve_threaded,
                frames,
                plan,
                requests,
                batch_get,
                placement_provider,
            )
        if len(native) == len(requests):
            return self._decode(frames, plan, await _fetch_native(native))
        for ref in native:
            del requests[ref]
        direct, (threaded, placed) = await asyncio.gather(
            _fetch_native(native),
            asyncio.to_thread(_fetch_sync, requests, batch_get, placement_provider),
        )
        direct.update(threaded)
        return await asyncio.to_thread(self._decode, frames, plan, direct, placed)


DEFAULT_EXTERNAL_SEGMENT_RESOLVER = UnifiedExternalSegmentResolver()

__all__ = [
    "DEFAULT_EXTERNAL_SEGMENT_RESOLVER",
    "ExternalSegmentDecoderEntry",
    "PreparedTargetBuffers",
    "UnifiedExternalSegmentResolver",
]
