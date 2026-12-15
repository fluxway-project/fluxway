"""Layer 1 runtime concurrency, lifecycle, and execution primitives."""

from fluxway.common.runtime.arrival_barrier import ArrivalBarrier
from fluxway.common.runtime.async_close import AsyncCloseOnce
from fluxway.common.runtime.async_operations import AsyncOperationSupervisor
from fluxway.common.runtime.asyncio_runtime import run, use_uvloop
from fluxway.common.runtime.effect_scheduler import (
    BoundedLifecycleEffectScheduler,
    LifecycleEffectExecutionMode,
    LifecycleEffectOutcome,
    LifecycleEffectQueueFullError,
    LifecycleEffectSchedulerClosedError,
    LifecycleEffectSubmission,
)
from fluxway.common.runtime.io_lane import IOLane
from fluxway.common.runtime.numba_runtime import (
    call_numba_cached,
    numba_compile_lock,
    verify_numba_threading_layer,
)
from fluxway.common.runtime.resource_registry import (
    ResourceHandle,
    ResourceRegistry,
    bind_resource_registry,
    get_active_resource_registry,
    reset_active_resource_registry,
    set_active_resource_registry,
)

__all__ = [
    "ArrivalBarrier",
    "AsyncCloseOnce",
    "AsyncOperationSupervisor",
    "BoundedLifecycleEffectScheduler",
    "IOLane",
    "LifecycleEffectExecutionMode",
    "LifecycleEffectOutcome",
    "LifecycleEffectQueueFullError",
    "LifecycleEffectSchedulerClosedError",
    "LifecycleEffectSubmission",
    "ResourceHandle",
    "ResourceRegistry",
    "bind_resource_registry",
    "call_numba_cached",
    "get_active_resource_registry",
    "numba_compile_lock",
    "reset_active_resource_registry",
    "run",
    "set_active_resource_registry",
    "use_uvloop",
    "verify_numba_threading_layer",
]
