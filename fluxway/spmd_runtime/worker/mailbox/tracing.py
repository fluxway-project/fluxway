"""Profiler-instrumented WorkerMailbox subclass (owned by worker plane to keep DAG acyclic)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from fluxway.common.graph.policy import InputBarrierConfig
from fluxway.common.tensor.transport_tensor import TransportTensor
from fluxway.profiler.recorder import TraceRecorder
from fluxway.spmd_runtime.worker.mailbox.mailbox import WorkerMailbox
from fluxway.transport.frame import (
    FRAME_ENTRY_COUNT,
    FRAME_PAYLOAD_COUNT,
    FRAME_STEP,
    TransportFrame,
)

if TYPE_CHECKING:
    from fluxway.profiler.runtime import ProfilerRuntimeFactory


class TracingWorkerMailbox(WorkerMailbox):
    def __init__(self, recorder: TraceRecorder) -> None:
        super().__init__()
        self._recorder = recorder

    def set_ready_callback(self, callback: Callable[[str, int], None]) -> None:
        def traced_callback(op_name: str, step: int) -> None:
            self._recorder.mailbox_ready_fire(op_name=op_name, step=step)
            callback(op_name, step)

        super().set_ready_callback(traced_callback)

    def declare_step(
        self,
        op_name: str,
        step: int,
        expected_transfers: dict[int, int],
        expected_states: list[str],
        barrier_config: InputBarrierConfig | None = None,
        expected_orderings: dict[int, int] | None = None,
        transfer_dependencies: dict[int, int] | None = None,
        expected_dependency_decisions: dict[int, int] | None = None,
        dynamic_expected_transfers: dict[int, int] | None = None,
    ) -> None:
        self._recorder.mailbox_declare_step(
            op_name=op_name,
            step=step,
            transfer_count=len(expected_transfers),
            state_count=len(expected_states),
        )
        super().declare_step(
            op_name,
            step,
            expected_transfers,
            expected_states,
            barrier_config,
            expected_orderings,
            transfer_dependencies,
            expected_dependency_decisions,
            dynamic_expected_transfers=dynamic_expected_transfers,
        )

    async def deposit_control_arguments(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> None:
        if not self._recorder.recording_enabled:
            await super().deposit_control_arguments(op_name, step, names, values)
            return
        async with self._recorder.mailbox_deposit_control(
            op_name=op_name,
            step=step,
            field_count=len(names),
        ):
            await super().deposit_control_arguments(op_name, step, names, values)

    async def deposit_transport_frame(
        self,
        op_name: str,
        sender_id: str,
        frame: TransportFrame,
        *,
        validated: bool = False,
    ) -> int:
        if not self._recorder.recording_enabled:
            return await super().deposit_transport_frame(
                op_name, sender_id, frame, validated=validated
            )
        step = int(frame.frame_i32[FRAME_STEP])
        async with self._recorder.mailbox_deposit_frame(
            op_name=op_name,
            step=step,
            entry_count=int(frame.frame_i32[FRAME_ENTRY_COUNT]),
            payload_count=int(frame.frame_i32[FRAME_PAYLOAD_COUNT]),
        ):
            return await super().deposit_transport_frame(
                op_name,
                sender_id,
                frame,
                validated=validated,
            )

    async def deposit_local_tensor(
        self,
        op_name: str,
        transfer_code: int,
        step: int,
        sender_id: str,
        rank: int,
        tensor: Any,
    ) -> int:
        if not self._recorder.recording_enabled or not isinstance(
            tensor, TransportTensor
        ):
            return await super().deposit_local_tensor(
                op_name,
                transfer_code,
                step,
                sender_id,
                rank,
                tensor,
            )
        expected_count = tensor.routing_entity_count
        async with self._recorder.mailbox_deposit_local_tensor(
            op_name=op_name,
            transfer_code=transfer_code,
            step=step,
            data_count=expected_count,
        ):
            return await super().deposit_local_tensor(
                op_name,
                transfer_code,
                step,
                sender_id,
                rank,
                tensor,
            )

    async def clear_step(self, op_name: str, step: int) -> None:
        if not self._recorder.recording_enabled:
            await super().clear_step(op_name, step)
            return
        async with self._recorder.mailbox_clear_step(op_name=op_name, step=step):
            await super().clear_step(op_name, step)

    async def wait_step_ready(self, op_name: str, step: int) -> None:
        if not self._recorder.recording_enabled:
            await super().wait_step_ready(op_name, step)
            return
        async with self._recorder.mailbox_wait_step_ready(op_name=op_name, step=step):
            await super().wait_step_ready(op_name, step)


def create_worker_mailbox(
    profiler_runtime: ProfilerRuntimeFactory, **kwargs: Any
) -> WorkerMailbox:
    if not profiler_runtime.enabled:
        return WorkerMailbox(**kwargs)
    return TracingWorkerMailbox(profiler_runtime.recorder, **kwargs)


__all__ = ["TracingWorkerMailbox", "create_worker_mailbox"]
