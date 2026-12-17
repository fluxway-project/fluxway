"""Asynchronous CUDA-stream-bound consumer lease releaser.

Binds a FluxWay ``TensorConsumerLease`` lifetime to a CUDA stream's execution
timeline so that GPU kernels enqueued on a consumer stream are guaranteed to
finish reading the underlying buffer before the producer's allocation can be
reused or reclaimed.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import Future
import logging
import threading
from typing import Any, Protocol

from fluxway.common.tensor.dlpack import is_torch_tensor

logger = logging.getLogger(__name__)

_DEFAULT_POLL_INTERVAL_S: float = 0.0002


class _CudaEventLike(Protocol):
    """Minimal protocol satisfied by ``torch.cuda.Event`` and deterministic test fakes."""

    def query(self) -> bool: ...

    def synchronize(self) -> None: ...


def record_cuda_stream_event(stream: Any) -> _CudaEventLike:
    """Record a non-timing event on *stream* (real ``torch.cuda.Stream`` or protocol fake).

    Raises:
        TypeError: If *stream* does not expose a callable ``record_event()`` method.
    """
    record_fn = getattr(stream, "record_event", None)
    if callable(record_fn):
        return record_fn()

    raise TypeError(
        "Unsupported CUDA stream object for lease binding: "
        f"expected torch.cuda.Stream or record_event()-capable stream, got {type(stream).__name__}."
    )


def resolve_cuda_stream_pointer(stream: Any | None) -> int | None:
    """Extract the raw integer CUDA stream handle for DLPack ``stream=`` handoff."""
    if stream is None:
        return None
    if isinstance(stream, int) and not isinstance(stream, bool):
        return stream
    cuda_stream = getattr(stream, "cuda_stream", None)
    if isinstance(cuda_stream, int) and not isinstance(cuda_stream, bool):
        return cuda_stream
    return None


def torch_cuda_stream(value: Any) -> Any | None:
    """Resolve the current CUDA stream on the calling thread for a CUDA PyTorch tensor."""
    if not getattr(value, "is_cuda", False):
        return None
    if not is_torch_tensor(value):
        return None
    import torch

    return torch.cuda.current_stream(value.device)


class CudaStreamLeaseReleaser:
    """Background event-poller releasing consumer leases once CUDA events complete.

    A single daemon thread sleeps on a condition variable with zero CPU usage
    when no leases are pending and polls active CUDA events at a fine-grained
    interval (200 us) while GPU work is in flight.
    """

    _default_lock = threading.Lock()
    _default_instance: CudaStreamLeaseReleaser | None = None

    def __init__(self, *, poll_interval_s: float = _DEFAULT_POLL_INTERVAL_S) -> None:
        if isinstance(poll_interval_s, bool) or poll_interval_s <= 0:
            raise ValueError(
                f"poll_interval_s must be positive, got {poll_interval_s!r}."
            )
        self._poll_interval_s = float(poll_interval_s)
        self._cond = threading.Condition()
        self._pending: list[
            tuple[_CudaEventLike, Callable[[], None], Future[None]]
        ] = []
        self._failed: list[tuple[Callable[[], None], Exception]] = []
        self._thread: threading.Thread | None = None
        self._drain_waiters: int = 0
        self._closed = False
        self._thread_exited = False

    @classmethod
    def default(cls) -> CudaStreamLeaseReleaser:
        with cls._default_lock:
            if cls._default_instance is None:
                cls._default_instance = cls()
            return cls._default_instance

    @classmethod
    async def drain_default_if_initialized(cls) -> None:
        """Drain the process-wide default releaser if it was ever instantiated.

        Safe to call from per-worker shutdown without instantiating a poller
        thread on CPU-only workers or closing a singleton shared by sibling
        workers in the same process.
        """
        with cls._default_lock:
            instance = cls._default_instance
        if instance is not None:
            await instance.drain()

    def schedule(
        self, event: _CudaEventLike, release_callback: Callable[[], None]
    ) -> Future[None]:
        """Transfer ownership to the poller, independent of any async waiter."""
        done: Future[None] = Future()
        # Once enqueued, cancellation must never invalidate the poller's completion.
        done.set_running_or_notify_cancel()
        with self._cond:
            if self._closed:
                raise RuntimeError("CUDA lease releaser is closed")
            self._pending.append((event, release_callback, done))
            if self._thread is None:
                self._thread_exited = False
                self._thread = threading.Thread(
                    target=self._run, name="fluxway-cuda-lease-releaser", daemon=True
                )
                self._thread.start()
            self._cond.notify_all()
        return done

    def _run(self) -> None:
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._pending or self._closed)
                    if not self._pending:
                        return
                    batch = tuple(self._pending)
                    drain = self._drain_waiters > 0
                completed = set()
                for event, callback, done in batch:
                    try:
                        if drain:
                            event.synchronize()
                        elif not event.query():
                            continue
                        callback()
                    except Exception as exc:
                        # Retain the callback (and allocation) until process teardown.
                        with self._cond:
                            self._failed.append((callback, exc))
                        logger.exception("CUDA lease failure, allocation quarantined")
                        done.set_exception(exc)
                    else:
                        done.set_result(None)
                    completed.add(done)
                # A sleeping thread must not pin the previous batch's allocations.
                del batch, event, callback, done
                with self._cond:
                    if completed:
                        self._pending = [
                            item for item in self._pending if item[2] not in completed
                        ]
                        self._cond.notify_all()
                    if self._pending and self._drain_waiters == 0:
                        self._cond.wait(timeout=self._poll_interval_s)
        finally:
            with self._cond:
                self._thread_exited = True
                self._cond.notify_all()

    def _drain(self, close: bool) -> None:
        with self._cond:
            self._closed |= close
            self._drain_waiters += 1
            try:
                self._cond.notify_all()
                self._cond.wait_for(lambda: not self._pending or self._thread_exited)
                abandoned = bool(self._pending and self._thread_exited)
                failed = tuple(self._failed)
                self._failed.clear()
            finally:
                self._drain_waiters -= 1
                self._cond.notify_all()
            thread = self._thread
        if close and thread is not None:
            thread.join()
        if abandoned:
            raise RuntimeError(
                "CUDA lease releaser thread exited unexpectedly with pending leases."
            )
        if failed:
            raise RuntimeError("CUDA consumer lease release failed") from failed[0][1]

    async def drain(self) -> None:
        if self._thread is not None:
            await asyncio.to_thread(self._drain, False)

    async def shutdown(self) -> None:
        with self._default_lock:
            if type(self)._default_instance is self:
                type(self)._default_instance = None
        await asyncio.to_thread(self._drain, True)
