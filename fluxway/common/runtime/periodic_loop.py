"""Shared asynchronous task helpers (SSOT)."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any


def consume_task_exception(task: asyncio.Future[Any]) -> None:
    """Retrieve a completed task/future's exception so asyncio does not log an unhandled warning."""
    if not task.cancelled():
        task.exception()


class PeriodicAsyncLoop:
    """Non-blocking periodic asyncio loop with immediate wake-up on stop()."""

    __slots__ = ("_interval_s", "_tick", "_on_error", "_stop_event", "_task")

    def __init__(
        self,
        interval_s: float,
        tick: Callable[[], Awaitable[None] | None],
        *,
        on_error: Callable[[Exception], None] | None = None,
    ) -> None:
        if interval_s <= 0:
            raise ValueError(f"interval_s must be positive, got {interval_s!r}.")
        self._interval_s = float(interval_s)
        self._tick = tick
        self._on_error = on_error
        self._stop_event: asyncio.Event | None = None
        self._task: asyncio.Task[None] | None = None

    @property
    def is_running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if self.is_running:
            return
        loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self._task = loop.create_task(self._run())

    async def stop(self) -> None:
        stop_event = self._stop_event
        if stop_event is not None:
            stop_event.set()
        task = self._task
        self._task = None
        self._stop_event = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    async def _run(self) -> None:
        stop_event = self._stop_event
        assert stop_event is not None
        while not stop_event.is_set():
            try:
                result = self._tick()
                if inspect.isawaitable(result):
                    await result
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._on_error is not None:
                    self._on_error(exc)
                else:
                    raise

            if stop_event.is_set():
                break
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self._interval_s)
            except TimeoutError:
                continue


__all__ = ["PeriodicAsyncLoop", "consume_task_exception"]
