"""Pure diagnostic snapshot and stall-classification helpers for SPMDWorker."""

from __future__ import annotations

import logging
import time
from typing import Any

from fluxway.common.types import ExecutionWaitState


def classify_execution_wait_state(
    *,
    execution_phase: str | None,
    execution_phase_active: bool,
    active_plan_steps: bool,
    pending_plan_tasks: bool,
    pending_send_tasks: bool,
    pending_input_prepare_tasks: bool,
    queued_work: bool,
    pending_admission: bool,
) -> ExecutionWaitState:
    if execution_phase_active and execution_phase is not None:
        if execution_phase.startswith("source_scope."):
            return ExecutionWaitState.SOURCE_ADMISSION_WAIT
        return ExecutionWaitState.OPERATOR_EXECUTION_ACTIVE
    if active_plan_steps or pending_plan_tasks:
        return ExecutionWaitState.OPERATOR_EXECUTION_ACTIVE
    if pending_send_tasks:
        return ExecutionWaitState.OUTBOUND_TRANSPORT_WAIT
    if pending_input_prepare_tasks:
        return ExecutionWaitState.INPUT_PREPARE_WAIT
    if queued_work:
        return ExecutionWaitState.EXECUTION_QUEUE_WAIT
    if pending_admission:
        return ExecutionWaitState.OPERATOR_ADMISSION_WAIT
    return ExecutionWaitState.COMPLETION_BARRIER_OR_COORDINATOR_WAIT


def build_execution_diagnostic_snapshot(
    worker: Any, *, now: float | None = None
) -> dict[str, Any]:
    timestamp = time.time() if now is None else now
    checkpoint_activity = worker._checkpoint_activity.snapshot()
    active_plan_steps = {
        op_name: sorted(steps)
        for op_name, steps in sorted(worker._running_plan_steps.items())
        if steps
    }
    queue_sizes = {
        lane: queue.qsize() for lane, queue in sorted(worker._execution_queues.items())
    }
    pending_plan_steps = sorted(
        {
            (op_name, step)
            for task, (op_name, step) in worker._plan_task_steps.items()
            if not task.done()
        }
    )
    pending_send_steps = sorted(
        {
            (op_name, step)
            for task, (op_name, step) in worker._send_tasks.items()
            if not task.done()
        }
    )
    pending_plan_tasks = sum(1 for task in worker._plan_tasks if not task.done())
    pending_send_tasks = sum(1 for task in worker._send_tasks if not task.done())
    pending_input_prepare_tasks = worker._input_prepare_runtime.pending_count()
    pending_admission = worker._admission_state.has_pending_admission()
    execution_phase = getattr(worker, "_execution_phase", None)
    execution_phase_active = bool(getattr(worker, "_execution_phase_active", False))
    execution_phase_age_s = (
        max(
            0.0,
            timestamp
            - getattr(
                worker,
                "_execution_phase_started_timestamp",
                timestamp,
            ),
        )
        if execution_phase_active
        else 0.0
    )
    execution_activity_age_s = max(
        0.0,
        timestamp
        - getattr(
            worker,
            "_last_execution_activity_timestamp",
            worker._last_progress_timestamp,
        ),
    )
    committed_progress_age_s = max(0.0, timestamp - worker._last_progress_timestamp)
    execution_wait_state = classify_execution_wait_state(
        execution_phase=execution_phase,
        execution_phase_active=execution_phase_active,
        active_plan_steps=bool(active_plan_steps),
        pending_plan_tasks=bool(pending_plan_tasks),
        pending_send_tasks=bool(pending_send_tasks),
        pending_input_prepare_tasks=bool(pending_input_prepare_tasks),
        queued_work=any(queue_sizes.values()),
        pending_admission=pending_admission,
    )

    if active_plan_steps or pending_plan_tasks:
        stall_reason = "operator_plan"
    elif pending_send_tasks:
        stall_reason = "outbound_transport"
    elif pending_input_prepare_tasks:
        stall_reason = "input_prepare"
    elif any(queue_sizes.values()):
        stall_reason = "execution_queue"
    elif pending_admission:
        stall_reason = "admission_wait"
    else:
        stall_reason = "completion_barrier_or_coordinator_wait"

    return {
        "execution_generation": getattr(worker, "_execution_generation", 0),
        "execution_operator": getattr(worker, "_execution_operator", None),
        "execution_step": getattr(worker, "_execution_step", None),
        "execution_epoch": getattr(worker, "_execution_epoch", 0),
        "execution_sequence": getattr(worker, "_execution_sequence", 0),
        "execution_in_flight": bool(active_plan_steps),
        "execution_phase": execution_phase,
        "execution_phase_age_s": execution_phase_age_s,
        "execution_activity_age_s": execution_activity_age_s,
        "committed_progress_age_s": committed_progress_age_s,
        "execution_wait_state": execution_wait_state.value,
        "active_plan_steps": active_plan_steps,
        "pending_plan_steps": [
            {"op_name": op_name, "step": step} for op_name, step in pending_plan_steps
        ],
        "pending_send_steps": [
            {"op_name": op_name, "step": step} for op_name, step in pending_send_steps
        ],
        "completed_step_count": dict(sorted(worker._completed_step_count.items())),
        "scheduled_step_count": dict(sorted(worker._scheduled_step_count.items())),
        "execution_queue_sizes": queue_sizes,
        "pending_background_tasks": sum(
            1 for task in worker._background_tasks if not task.done()
        ),
        "pending_plan_tasks": pending_plan_tasks,
        "pending_send_tasks": pending_send_tasks,
        "pending_input_prepare_tasks": pending_input_prepare_tasks,
        "pending_phase_order_steps": {
            op_name: list(steps)
            for op_name, steps in sorted(worker._pending_phase_order_steps.items())
            if steps
        },
        "pending_future_steps": {
            op_name: list(steps)
            for op_name, steps in sorted(worker._pending_future_steps.items())
            if steps
        },
        "pending_async_lag_steps": {
            op_name: list(steps)
            for op_name, steps in sorted(worker._pending_async_lag_steps.items())
            if steps
        },
        "pending_credit_steps": {
            op_name: list(steps)
            for op_name, steps in sorted(worker._pending_credit_steps.items())
            if steps
        },
        "checkpoint_phase": checkpoint_activity.phase.value,
        "checkpoint_id": checkpoint_activity.checkpoint_id,
        "checkpoint_progress_timestamp": checkpoint_activity.progress_timestamp,
        "checkpoint_completed_units": checkpoint_activity.completed_units,
        "stall_reason": stall_reason,
    }


def maybe_warn_if_stalled(worker: Any, logger: logging.Logger) -> None:
    if worker._failure is not None or not worker._running:
        return
    now = time.time()
    elapsed = now - worker._last_progress_timestamp
    threshold = worker.config.execution_progress_warning_s
    if elapsed < threshold:
        return
    if worker._last_stall_warning_timestamp == worker._last_progress_timestamp:
        return
    worker._last_stall_warning_timestamp = worker._last_progress_timestamp
    diagnostics = worker._execution_diagnostic_snapshot()
    logger.warning(
        "Worker execution has no committed progress for %.3fs; "
        "wait_state=%s phase=%s phase_age=%.3fs activity_age=%.3fs "
        "stall_reason=%s. "
        "spmd_id=%s rank=%s diagnostics=%s",
        elapsed,
        diagnostics.get("execution_wait_state", "unknown"),
        diagnostics.get("execution_phase"),
        diagnostics.get("execution_phase_age_s", 0.0),
        diagnostics.get("execution_activity_age_s", 0.0),
        diagnostics["stall_reason"],
        worker.spmd_id,
        worker.rank,
        diagnostics,
    )


__all__ = [
    "build_execution_diagnostic_snapshot",
    "classify_execution_wait_state",
    "maybe_warn_if_stalled",
]
