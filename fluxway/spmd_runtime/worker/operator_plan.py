"""Bind the compiled graph to the five local worker stages."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from fluxway.common.graph.ir import SPMDGraphView
from fluxway.spmd_runtime.worker.local_plan import (
    LocalNodeSpec,
    LocalStepContext,
    LocalStepNodeKind,
    LocalStepPlan,
)

if TYPE_CHECKING:
    from fluxway.spmd_runtime.worker.worker import SPMDWorker

_STAGES = (
    LocalStepNodeKind.WAIT,
    LocalStepNodeKind.CALL,
    LocalStepNodeKind.SEND,
    LocalStepNodeKind.AWAIT_SEND,
    LocalStepNodeKind.BARRIER,
)
_NAMES = tuple(stage.name for stage in _STAGES)


def compile_operator_plans(view: SPMDGraphView) -> dict[str, LocalStepPlan]:
    """Commit locks never alias state locks or other operators' commits."""
    plans = {}
    state_locks = view.state_lock_orders()
    for op in view.operators:
        name = op.key.op_id
        plans[name] = LocalStepPlan(
            node_kinds=_STAGES,
            callable_ids=_NAMES,
            lock_keys=((), state_locks[name], (), (), (f"commit:{name}",)),
            dependency_offsets=(0, 0, 1, 3, 4, 5),
            dependencies=(0, 0, 1, 2, 3),
            result_node=4,
        )
    return plans


class OperatorLocalNodeRegistry:
    """Reuse worker method bindings. Each execution owns its immutable step context."""

    def __init__(self, worker: SPMDWorker) -> None:
        self._call = worker._local_plan_call_user
        self._await_send = LocalNodeSpec(
            LocalStepNodeKind.AWAIT_SEND.name, fn=worker._local_plan_await_send
        )
        self._stages = {
            LocalStepNodeKind.WAIT: worker._local_plan_wait_inputs,
            LocalStepNodeKind.SEND: worker._local_plan_send_output,
            LocalStepNodeKind.BARRIER: worker._local_plan_commit,
        }

    def spec_for(
        self,
        kind: LocalStepNodeKind,
        callable_id: str,
        step_context: LocalStepContext,
    ) -> LocalNodeSpec:
        if kind is LocalStepNodeKind.AWAIT_SEND:
            return self._await_send
        name, step = step_context.op_name, step_context.step
        if kind is LocalStepNodeKind.CALL:
            return LocalNodeSpec(
                callable_id, user_runner=lambda args: self._call(name, step, args[0])
            )
        return LocalNodeSpec(callable_id, fn=partial(self._stages[kind], name, step))
