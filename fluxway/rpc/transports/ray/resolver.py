"""Unified Ray ObjectRef / RDT external segment resolver with O(1) declarative discovery."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import logging
import threading
from typing import Any

from fluxway.rpc.contracts import (
    ReservedTargetSlice,
    TargetBufferReservationProvider,
    TransportFrameEnvelope,
)

logger = logging.getLogger(__name__)


async def _await_offloaded_future[T](
    async_future: asyncio.Future[T],
    *,
    thread_future: Future[T] | None = None,
    pinned: Any = None,
    on_cancelled_result: Callable[[T], None] | None = None,
    owner: str,
    method_name: str,
) -> T:
    """Await a worker-thread future with pre-start cancellation and in-flight pinning.

    If cancelled while still queued in a ``ThreadPoolExecutor``, ``thread_future.cancel()``
    aborts dispatch before entering the critical section. Once running, waits for
    completion while keeping *pinned* alive and invokes *on_cancelled_result* so
    direct-placement reservations are never leaked.
    """
    try:
        return await asyncio.shield(async_future)
    except asyncio.CancelledError:
        if thread_future is not None and thread_future.cancel():
            del pinned
            raise
        while not async_future.done():
            try:
                await asyncio.wait((async_future,))
            except asyncio.CancelledError:
                continue
        if not async_future.cancelled():
            exc = async_future.exception()
            if exc is not None:
                logger.warning(
                    "%s %s failed after caller cancellation: %r",
                    owner,
                    method_name,
                    exc,
                )
            elif on_cancelled_result is not None:
                on_cancelled_result(async_future.result())
        del pinned
        raise


class ExclusiveThreadExecutor:
    """Mutually exclusive executor backed by a dedicated single worker thread.

    Async callers queue onto a dedicated 1-thread executor so fan-in contention
    never occupies or starves the event loop's default ``ThreadPoolExecutor``.
    Sync and async callers acquire the same internal lock for strict exclusion.
    """

    __slots__ = ("_name", "_lock", "_executor_lock", "_executor")

    def __init__(self, *, name: str) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"ExclusiveThreadExecutor.name must be a non-empty str, got {name!r}."
            )
        self._name = name.strip()
        self._lock = threading.Lock()
        self._executor_lock = threading.Lock()
        self._executor: ThreadPoolExecutor | None = None

    @property
    def name(self) -> str:
        return self._name

    def _get_executor(self) -> ThreadPoolExecutor:
        executor = self._executor
        if executor is not None:
            return executor
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix=self._name,
                )
            return self._executor

    def run_sync[T](self, fn: Callable[[], T]) -> T:
        with self._lock:
            return fn()

    def submit[T](self, fn: Callable[[], T]) -> Future[T]:
        return self._get_executor().submit(self.run_sync, fn)

    async def run_async[T](
        self,
        fn: Callable[[], T],
        *,
        pinned: Any = None,
        on_cancelled_result: Callable[[T], None] | None = None,
        owner: str = "ExclusiveThreadExecutor",
        method_name: str = "run_async",
    ) -> T:
        thread_future = self.submit(fn)
        async_future = asyncio.wrap_future(thread_future)
        return await _await_offloaded_future(
            async_future,
            thread_future=thread_future,
            pinned=pinned,
            on_cancelled_result=on_cancelled_result,
            owner=owner,
            method_name=method_name,
        )


@dataclass(frozen=True, slots=True)
class PreparedTargetBuffers:
    """Return value of ``prepare_target_buffers`` keeping target storage strongly pinned."""

    pinned: Any
    placed_frame_segments: frozenset[tuple[int, int]] = frozenset()
    reservations: tuple[Mapping[int, ReservedTargetSlice], ...] = ()


type FetchExecutorSelector = (
    ExclusiveThreadExecutor | Callable[[Any], ExclusiveThreadExecutor | None]
)


@dataclass(frozen=True, slots=True)
class ExternalSegmentDecoderEntry:
    """C-dict keyed decoder registration for an external ObjectRef-backed segment type."""

    extract_ref: Callable[[Any], Any]
    decode: Callable[[Any, Any], Any]
    pre_get: Callable[[Any, Any], None] | None = None
    native_await: bool = False
    prepare_target_buffers: (
        Callable[
            [Any, list[tuple[Any, Any, int, int]], TargetBufferReservationProvider], Any
        ]
        | None
    ) = None
    decode_placed: Callable[[Any, Any], Any] | None = None
    fetch_executor: FetchExecutorSelector | None = None


@dataclass(frozen=True, slots=True)
class _FetchBatchResult:
    values: dict[Any, Any]
    placed_frame_segments: set[tuple[int, int]]
    reservations: tuple[Mapping[int, ReservedTargetSlice], ...]


type _RefBindings = list[tuple[Any, Any, int, int]]
type _PendingRefFetches = dict[Any, tuple[ExternalSegmentDecoderEntry, _RefBindings]]
type _FrameDecoders = list[tuple[int, ExternalSegmentDecoderEntry, Any]]
type _DecodePlan = list[tuple[int, _FrameDecoders]]
type _BatchGet = Callable[[list[Any]], list[Any]]

_DECODER_REGISTRY_LOCK = threading.RLock()
_MISSING: Any = object()
_MAX_NEGATIVE_CACHE_ENTRIES = 256


def _validate_decoder_entry(entry: ExternalSegmentDecoderEntry) -> None:
    if (
        entry.fetch_executor is not None
        and not isinstance(entry.fetch_executor, ExclusiveThreadExecutor)
        and not callable(entry.fetch_executor)
    ):
        raise TypeError(
            "ExternalSegmentDecoderEntry.fetch_executor must be an "
            "ExclusiveThreadExecutor, a callable returning one or None, or None; "
            f"got {type(entry.fetch_executor).__name__}."
        )
    if entry.native_await and (
        entry.pre_get is not None
        or entry.prepare_target_buffers is not None
        or entry.fetch_executor is not None
    ):
        raise ValueError(
            "Native references cannot require synchronous get hooks or fetch executors."
        )


def _select_fetch_executor(
    entry: ExternalSegmentDecoderEntry, seg: Any
) -> ExclusiveThreadExecutor | None:
    selector = entry.fetch_executor
    if selector is None:
        return None
    if isinstance(selector, ExclusiveThreadExecutor):
        return selector
    executor = selector(seg)
    if executor is not None and not isinstance(executor, ExclusiveThreadExecutor):
        raise TypeError(
            "ExternalSegmentDecoderEntry.fetch_executor callable must return "
            f"ExclusiveThreadExecutor or None, got {type(executor).__name__}."
        )
    return executor


def _release_all_reservations(
    placement_provider: TargetBufferReservationProvider,
    reservations: tuple[Mapping[int, ReservedTargetSlice], ...],
) -> None:
    for frame_res in reservations:
        if frame_res:
            placement_provider.release_reservations(frame_res)


def _run_on_executors_sync[T](
    executors: tuple[ExclusiveThreadExecutor, ...],
    fn: Callable[[], T],
) -> T:
    if not executors:
        return fn()
    if len(executors) == 1:
        return executors[0].run_sync(fn)
    with ExitStack() as stack:
        for executor in executors:
            stack.enter_context(executor._lock)
        return fn()


async def _run_on_executors_async[T](
    executors: tuple[ExclusiveThreadExecutor, ...],
    fn: Callable[[], T],
    *,
    pinned: Any = None,
    on_cancelled_result: Callable[[T], None] | None = None,
    owner: str,
    method_name: str,
) -> T:
    if not executors:
        if pinned is None and on_cancelled_result is None:
            return await asyncio.to_thread(fn)
        async_future = asyncio.get_running_loop().run_in_executor(None, fn)
        return await _await_offloaded_future(
            async_future,
            pinned=pinned,
            on_cancelled_result=on_cancelled_result,
            owner=owner,
            method_name=method_name,
        )
    if len(executors) == 1:
        return await executors[0].run_async(
            fn,
            pinned=pinned,
            on_cancelled_result=on_cancelled_result,
            owner=owner,
            method_name=method_name,
        )
    thread_future = (
        executors[0]._get_executor().submit(_run_on_executors_sync, executors, fn)
    )
    async_future = asyncio.wrap_future(thread_future)
    return await _await_offloaded_future(
        async_future,
        thread_future=thread_future,
        pinned=pinned,
        on_cancelled_result=on_cancelled_result,
        owner=owner,
        method_name=method_name,
    )


def _fetch_batch(
    pending_fetches: _PendingRefFetches,
    batch_get: _BatchGet | None,
    placement_provider: TargetBufferReservationProvider | None,
) -> _FetchBatchResult:
    # Strong-reference anchor keeping target buffers and backing storage alive
    # across ray.get() (Ray 2.61 RDTManager holds weakrefs only).
    pinned_target_refs: list[Any] = []
    placed_frame_segments: set[tuple[int, int]] = set()
    all_reservations: list[Mapping[int, ReservedTargetSlice]] = []
    try:
        for ref, (entry, bindings) in pending_fetches.items():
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
        values = batch_get(list(pending_fetches))
        return _FetchBatchResult(
            values=dict(zip(pending_fetches, values, strict=True)),
            placed_frame_segments=placed_frame_segments,
            reservations=tuple(all_reservations),
        )
    except BaseException:
        if placement_provider is not None and all_reservations:
            _release_all_reservations(placement_provider, tuple(all_reservations))
        raise
    finally:
        pinned_target_refs.clear()


async def _fetch_native(refs: list[Any]) -> dict[Any, Any]:
    values = await asyncio.gather(*refs)
    return dict(zip(refs, values, strict=True))


async def _wait_task_settled(task: asyncio.Task[Any]) -> None:
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError:
            continue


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
                [Any, list[tuple[Any, Any, int, int]], TargetBufferReservationProvider],
                Any,
            ]
            | None
        ) = None,
        decode_placed: Callable[[Any, Any], Any] | None = None,
        fetch_executor: FetchExecutorSelector | None = None,
    ) -> None:
        entry = ExternalSegmentDecoderEntry(
            extract_ref=extract_ref,
            decode=decode,
            pre_get=pre_get,
            native_await=native_await,
            prepare_target_buffers=prepare_target_buffers,
            decode_placed=decode_placed,
            fetch_executor=fetch_executor,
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
    ) -> tuple[_PendingRefFetches, _DecodePlan, tuple[ExclusiveThreadExecutor, ...]]:
        pending_fetches: _PendingRefFetches = {}
        plan: _DecodePlan = []
        executors_by_id: dict[int, ExclusiveThreadExecutor] = {}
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
                pending = pending_fetches.get(ref)
                if pending is None:
                    bindings: _RefBindings = []
                    pending_fetches[ref] = (entry, bindings)
                else:
                    previous, bindings = pending
                    if previous is not entry:
                        raise ValueError(
                            "Conflicting decoder registrations for one ObjectRef."
                        )
                if (
                    entry.prepare_target_buffers is not None
                    or entry.pre_get is not None
                ):
                    bindings.append((seg, frame.header, frame_idx, seg_idx))
                executor = _select_fetch_executor(entry, seg)
                if executor is not None:
                    executors_by_id[id(executor)] = executor
                segments.append((seg_idx, entry, ref))
            if segments:
                plan.append((frame_idx, segments))
        if not executors_by_id:
            executors: tuple[ExclusiveThreadExecutor, ...] = ()
        elif len(executors_by_id) == 1:
            executors = (next(iter(executors_by_id.values())),)
        else:
            executors = tuple(executors_by_id[k] for k in sorted(executors_by_id))
        return pending_fetches, plan, executors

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

    def _decode_with_rollback(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        plan: _DecodePlan,
        values: dict[Any, Any],
        *,
        placed_frame_segments: set[tuple[int, int]] | None,
        reservations: tuple[Mapping[int, ReservedTargetSlice], ...],
        placement_provider: TargetBufferReservationProvider | None,
    ) -> tuple[TransportFrameEnvelope, ...]:
        try:
            return self._decode(frames, plan, values, placed_frame_segments)
        except BaseException:
            if placement_provider is not None and reservations:
                _release_all_reservations(placement_provider, reservations)
            raise

    def resolve_sync(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        batch_get: _BatchGet | None = None,
        placement_provider: TargetBufferReservationProvider | None = None,
    ) -> tuple[TransportFrameEnvelope, ...]:
        pending_fetches, plan, executors = self._collect(frames)
        if not pending_fetches:
            return frames
        result = _run_on_executors_sync(
            executors,
            lambda: _fetch_batch(pending_fetches, batch_get, placement_provider),
        )
        return self._decode_with_rollback(
            frames,
            plan,
            result.values,
            placed_frame_segments=result.placed_frame_segments,
            reservations=result.reservations,
            placement_provider=placement_provider,
        )

    async def _fetch_async(
        self,
        pending_fetches: _PendingRefFetches,
        executors: tuple[ExclusiveThreadExecutor, ...],
        batch_get: _BatchGet | None,
        placement_provider: TargetBufferReservationProvider | None,
    ) -> _FetchBatchResult:
        on_cancelled: Callable[[_FetchBatchResult], None] | None = None
        if placement_provider is not None:

            def _rollback(result: _FetchBatchResult) -> None:
                if result.reservations:
                    _release_all_reservations(placement_provider, result.reservations)

            on_cancelled = _rollback

        return await _run_on_executors_async(
            executors,
            lambda: _fetch_batch(pending_fetches, batch_get, placement_provider),
            on_cancelled_result=on_cancelled,
            owner=type(self).__name__,
            method_name="resolve",
        )

    async def resolve(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        batch_get: _BatchGet | None = None,
        placement_provider: TargetBufferReservationProvider | None = None,
    ) -> tuple[TransportFrameEnvelope, ...]:
        pending_fetches, plan, executors = self._collect(frames)
        if not pending_fetches:
            return frames
        native = [
            ref
            for ref, (entry, _) in pending_fetches.items()
            if entry.native_await and batch_get is None
        ]
        if not native:
            result = await self._fetch_async(
                pending_fetches, executors, batch_get, placement_provider
            )
            return self._decode_with_rollback(
                frames,
                plan,
                result.values,
                placed_frame_segments=result.placed_frame_segments,
                reservations=result.reservations,
                placement_provider=placement_provider,
            )
        if len(native) == len(pending_fetches):
            return self._decode(frames, plan, await _fetch_native(native))
        for ref in native:
            del pending_fetches[ref]
        native_task = asyncio.create_task(_fetch_native(native))
        threaded_task = asyncio.create_task(
            self._fetch_async(pending_fetches, executors, batch_get, placement_provider)
        )
        try:
            direct, fetch_result = await asyncio.gather(native_task, threaded_task)
        except BaseException:
            if not native_task.done():
                native_task.cancel()
            if not threaded_task.done():
                threaded_task.cancel()
            await _wait_task_settled(threaded_task)
            await _wait_task_settled(native_task)
            if not threaded_task.cancelled():
                threaded_exc = threaded_task.exception()
                if threaded_exc is None and placement_provider is not None:
                    res = threaded_task.result()
                    if res.reservations:
                        _release_all_reservations(placement_provider, res.reservations)
            if not native_task.cancelled():
                native_task.exception()
            raise
        direct.update(fetch_result.values)
        return self._decode_with_rollback(
            frames,
            plan,
            direct,
            placed_frame_segments=fetch_result.placed_frame_segments,
            reservations=fetch_result.reservations,
            placement_provider=placement_provider,
        )


DEFAULT_EXTERNAL_SEGMENT_RESOLVER = UnifiedExternalSegmentResolver()

__all__ = [
    "DEFAULT_EXTERNAL_SEGMENT_RESOLVER",
    "ExclusiveThreadExecutor",
    "ExternalSegmentDecoderEntry",
    "FetchExecutorSelector",
    "PreparedTargetBuffers",
    "UnifiedExternalSegmentResolver",
]
