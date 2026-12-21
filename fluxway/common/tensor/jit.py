"""Execution utilities for polymorphic backend JIT compilation."""

from __future__ import annotations

from collections.abc import Callable
import functools
import threading
from typing import Any, cast

from fluxway.common.tensor.backend import get_backend


def jit_compile[**P, R](
    func: Callable[P, R] | None = None, **kwargs: Any
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """Unified compilation decorator delegating compilation policy to the active TensorBackend."""
    if func is None:

        def _decorator(target: Callable[P, R]) -> Callable[P, R]:
            return cast(Callable[P, R], jit_compile(target, **kwargs))

        return _decorator

    cache: dict[tuple[Any, ...], Callable[..., Any]] = {}
    lock = threading.Lock()

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs_call: P.kwargs) -> R:
        backend = get_backend()
        cache_key = backend.compile_cache_key()
        compiled = cache.get(cache_key)
        if compiled is None:
            with lock:
                compiled = cache.get(cache_key)
                if compiled is None:
                    compiled = backend.compile_callable(func, **kwargs)
                    cache[cache_key] = compiled
        return compiled(*args, **kwargs_call)

    return wrapper


__all__ = ["jit_compile"]
