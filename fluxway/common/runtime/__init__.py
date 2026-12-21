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
from fluxway.common.runtime.async_io_loop import AsyncIOThreadLoop
from fluxway.common.runtime.numba_runtime import (
    call_numba_cached,
    numba_compile_lock,
    verify_numba_threading_layer,
)
from fluxway.common.runtime.shared_object_registry import (
    SharedObjectHandle,
    SharedObjectRegistry,
    bind_shared_object_registry,
    get_active_shared_object_registry,
    reset_active_shared_object_registry,
    set_active_shared_object_registry,
)
from fluxway.common.runtime.transport import (
    DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES,
    validate_ray_object_store_threshold_bytes,
)
from fluxway.common.runtime.worker_env import (
    WorkerEnvMode,
    apply_worker_process_env_vars,
    build_worker_rank_env_vars,
    coerce_worker_env_mode,
    merge_worker_runtime_env,
    restore_worker_process_env_vars,
    split_rank0_host_port,
)

__all__ = [
    "ArrivalBarrier",
    "AsyncCloseOnce",
    "AsyncOperationSupervisor",
    "BoundedLifecycleEffectScheduler",
    "DEFAULT_RAY_OBJECT_STORE_THRESHOLD_BYTES",
    "AsyncIOThreadLoop",
    "LifecycleEffectExecutionMode",
    "LifecycleEffectOutcome",
    "LifecycleEffectQueueFullError",
    "LifecycleEffectSchedulerClosedError",
    "LifecycleEffectSubmission",
    "SharedObjectHandle",
    "SharedObjectRegistry",
    "WorkerEnvMode",
    "apply_worker_process_env_vars",
    "bind_shared_object_registry",
    "build_worker_rank_env_vars",
    "call_numba_cached",
    "coerce_worker_env_mode",
    "get_active_shared_object_registry",
    "merge_worker_runtime_env",
    "numba_compile_lock",
    "reset_active_shared_object_registry",
    "restore_worker_process_env_vars",
    "run",
    "set_active_shared_object_registry",
    "split_rank0_host_port",
    "use_uvloop",
    "validate_ray_object_store_threshold_bytes",
    "verify_numba_threading_layer",
]
