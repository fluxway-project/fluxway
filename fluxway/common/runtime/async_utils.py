"""Shared asynchronous task helpers (SSOT)."""

from __future__ import annotations

import asyncio
from typing import Any


def consume_task_exception(task: asyncio.Future[Any]) -> None:
    """Retrieve a completed task/future's exception so asyncio does not log an unhandled warning."""
    if not task.cancelled():
        task.exception()


__all__ = ["consume_task_exception"]
