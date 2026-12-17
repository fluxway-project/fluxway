"""Execution utilities for controlling JIT behavior."""

from typing import Any, cast
from collections.abc import Callable
import functools

from fluxway.common.tensor.backend import get_backend


def shield(
    func: Callable[..., Any] | None = None, *, result_shape: Any = None
) -> Callable[..., Any]:
    """
    Decorator/Context Manager to shield a function from JIT compilation.

    When running under JAX JIT, this executes the function on the host using
    `jax.debug.callback` (if no result_shape) or `jax.pure_callback` (if result_shape).

    When running under PyTorch Compile, this uses `torch.compiler.disable`.

    Args:
        func: The function to shield.
        result_shape: (JAX only) The expected shape/dtype of the result if the function returns a value.
                      If None, the function is assumed to have no return value (side-effect only)
                      and will return None.
    """
    if func is None:
        return functools.partial(shield, result_shape=result_shape)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        backend = get_backend()

        if backend.is_jax:
            import jax

            # Safe Strategy: Always use callback mechanism.
            # In eager execution, jax.debug.callback / pure_callback executes immediately
            # with minimal overhead, which is acceptable.
            # In JIT execution, this safely breaks out to host, ensuring no Tracer leaks.
            # Trying to manually detect 'is_jitted' via tracers is error-prone.

            if result_shape is None:

                def _host_runner(packed):
                    a, k = packed
                    return func(*a, **k)

                # Use debug.callback for side-effects (returns None)
                jax.debug.callback(_host_runner, (args, kwargs))
                return None
            else:

                def _host_runner(packed):
                    a, k = packed
                    return func(*a, **k)

                # Use pure_callback for return values
                return jax.pure_callback(_host_runner, result_shape, (args, kwargs))

        elif backend.is_torch:
            import torch

            # Optimization: Only use disable if we are actually compiling.
            # Avoids overhead in eager mode.
            if torch.compiler.is_compiling():
                return torch.compiler.disable(func)(*args, **kwargs)
            else:
                return func(*args, **kwargs)

        else:
            return func(*args, **kwargs)

    return wrapper


def compile[**P, R](
    func: Callable[P, R] | None = None, **kwargs
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Unified compilation decorator (JAX JIT / PyTorch Compile).

    Args:
        func: Function to compile.
        **kwargs: Backend-specific arguments.
            - JAX: static_argnums, inline, etc.
            - PyTorch: mode, fullgraph, dynamic, etc.
              (Defaults to mode="reduce-overhead" if not specified)
    """
    if func is None:

        def _decorator(target: Callable[P, R]) -> Callable[P, R]:
            return cast(Callable[P, R], compile(target, **kwargs))

        return _decorator

    cache: dict[str, Callable[..., Any]] = {}

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs_call: P.kwargs) -> R:
        backend = get_backend()
        backend_name = backend.name()
        if backend_name not in cache:
            if backend.is_jax:
                import jax

                # Identify JIT-specific args.
                # jax.jit(fun, static_argnums=None, device=None, backend=None, donate_argnums=None, inline=False, retention_unused=False, abstracted_axes=None)
                # We pass everything in kwargs to jax.jit
                cache[backend_name] = jax.jit(func, **kwargs)

            elif backend.is_torch:
                import torch

                # JAX call sites may pass options like static_argnums; torch.compile does
                # not accept those, so retention only parameters from torch.compile's API.
                torch_kwargs = {
                    key: value
                    for key, value in kwargs.items()
                    if key
                    in {"backend", "disable", "dynamic", "fullgraph", "mode", "options"}
                }

                # Set default mode to reduce-overhead if not provided, per user request
                if "mode" not in torch_kwargs:
                    torch_kwargs["mode"] = "reduce-overhead"

                cache[backend_name] = torch.compile(func, **torch_kwargs)

            else:
                # No-op for other backends (e.g. numpy?)
                cache[backend_name] = func
        return cache[backend_name](*args, **kwargs_call)

    return wrapper
