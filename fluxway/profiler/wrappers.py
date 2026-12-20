from __future__ import annotations

from collections.abc import Awaitable
from contextlib import AsyncExitStack
from typing import Any

from fluxway.profiler.clock import resolve_clock_bridge
from fluxway.profiler.record import TraceCarrier
from fluxway.profiler.recorder import TraceRecorder
from fluxway.profiler.user_api import activate_user_profiler
from fluxway.rpc.contracts import (
    DataPlaneCallable,
    HlcClockBridge,
    ReceiverIngressCompletion,
    TransportTelemetryAdapter,
)
from fluxway.transport.manifest import (
    FRAME_STEP,
)


class TracingDataPlaneCallable(DataPlaneCallable):
    def __init__(
        self,
        delegate: DataPlaneCallable,
        recorder: TraceRecorder,
        *,
        remote_spmd_id: str,
        remote_rank: int,
    ) -> None:
        self._delegate = delegate
        self._recorder = recorder
        self._remote_spmd_id = remote_spmd_id
        self.preserve_host_payloads = delegate.preserve_host_payloads
        self._remote_rank = remote_rank
        telemetry = delegate.telemetry_adapter()
        self._receive_frames_profiled = telemetry.receive_frames_profiled
        self._clock_bridge: HlcClockBridge = resolve_clock_bridge(
            telemetry.clock_mode,
            telemetry.clock_bridge_factory,
        )

    def telemetry_adapter(self) -> TransportTelemetryAdapter:
        return self._delegate.telemetry_adapter()

    @property
    def delegate(self) -> DataPlaneCallable:
        return self._delegate

    def receive_transport_frames(
        self,
        frames: tuple[Any, ...],
    ) -> Awaitable[ReceiverIngressCompletion]:
        if not frames:
            raise ValueError("receive_transport_frames requires at least one frame.")
        if not self._recorder.recording_enabled:
            # Zero-coroutine bypass when recording is paused.
            return self._delegate.receive_transport_frames(frames)
        return self._receive_transport_frames_traced(frames)

    async def _receive_transport_frames_traced(
        self,
        frames: tuple[Any, ...],
    ) -> ReceiverIngressCompletion:
        carrier = self._recorder.root_carrier.child(
            "transport_frame", self._remote_spmd_id, self._remote_rank
        )
        async with AsyncExitStack() as stack:
            for frame in frames:
                step = int(frame.header.frame_i32[FRAME_STEP])
                await stack.enter_async_context(
                    self._recorder.data_plane_receive_transport_frame(
                        carrier=carrier,
                        remote_rank=self._remote_rank,
                        step=step,
                    )
                )
                await stack.enter_async_context(
                    self._recorder.data_plane_receiver_wait(
                        remote_rank=self._remote_rank,
                        step=step,
                    )
                )
            if self._receive_frames_profiled is not None:
                result = await self._receive_frames_profiled(frames, self._recorder)
            else:
                result = await self._delegate.receive_transport_frames(frames)
        self._record_receive_clock(carrier, result.result)
        return result

    def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        if not self._recorder.recording_enabled:
            return self._delegate.receive_control(op_name, step, names, values)
        return self._receive_control_traced(op_name, step, names, values)

    async def _receive_control_traced(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        carrier = self._recorder.root_carrier.child(
            "control", self._remote_spmd_id, self._remote_rank, op_name, step
        )
        async with self._recorder.data_plane_receive_control(
            carrier=carrier,
            step=step,
            field_count=len(names),
        ):
            result = await self._delegate.receive_control(op_name, step, names, values)
        self._record_receive_clock(carrier, result)
        return result

    async def close(self) -> None:
        await self._delegate.close()

    def _record_receive_clock(self, carrier: TraceCarrier, result: Any) -> None:
        received = self._clock_bridge.receive_carrier(carrier, result)
        self._recorder.data_plane_hlc_receive(
            carrier=received,
            receiver_hlc_physical_ns=received.receiver_hlc_physical_ns,
            receiver_hlc_logical=received.receiver_hlc_logical,
            clock_source=received.clock_source,
        )

    def __repr__(self) -> str:
        return (
            "TracingDataPlaneCallable("
            f"delegate={self._delegate!r}, remote={self._remote_spmd_id}:{self._remote_rank})"
        )


class TracingDataPlaneBackendExecutor:
    def __init__(self, delegate: Any, recorder: TraceRecorder) -> None:
        self._delegate = delegate
        self._recorder = recorder

    async def send_tensor_frames(self, **kwargs: Any) -> Any:
        return await self._send(self._delegate.send_tensor_frames, kwargs)

    async def send_completed_without_tensor_frames(self, **kwargs: Any) -> Any:
        return await self._send(
            self._delegate.send_completed_without_tensor_frames,
            kwargs,
        )

    async def send_dependency_decision_frames(self, **kwargs: Any) -> Any:
        return await self._send(
            self._delegate.send_dependency_decision_frames,
            kwargs,
        )

    async def _send(self, send: Any, kwargs: dict[str, Any]) -> Any:
        if not self._recorder.recording_enabled:
            return await send(**kwargs)
        compiled_plan = kwargs.get("compiled_plan")
        rank = getattr(compiled_plan, "rank", 0)
        async with self._recorder.data_plane_send_step_frames(
            rank=int(rank),
            exec_step=int(kwargs.get("exec_step", 0)),
        ):
            kwargs["profiler_recorder"] = self._recorder
            return await send(**kwargs)

    async def close(self) -> None:
        await self._delegate.close()


class TracingLocalStepPlanExecutor:
    def __init__(self, delegate: Any, recorder: TraceRecorder) -> None:
        self._delegate = delegate
        self._recorder = recorder

    async def execute(self, plan: Any, registry: Any, step_context: Any = None) -> Any:
        if step_context is None:
            raise ValueError("TracingLocalStepPlanExecutor requires a step context.")
        if not self._recorder.recording_enabled:
            return await self._delegate.execute(plan, registry, step_context)
        async with self._recorder.local_step_plan_execute(
            op_name=step_context.op_name,
            step=step_context.step,
            node_count=len(getattr(plan, "node_kinds", ())),
        ):
            return await self._delegate.execute(plan, registry, step_context)

    async def drain_user_callables(self) -> None:
        return await self._delegate.drain_user_callables()

    def install_instrumentation(self, instrumentation: Any) -> None:
        self._delegate.install_instrumentation(instrumentation)

    def select(self, spec: Any) -> Any:
        return self._delegate.select(spec)

    async def execute_selected(self, selected: Any) -> Any:
        return await self._delegate.execute_selected(selected)

    async def drain(self) -> None:
        return await self._delegate.drain()

    @property
    def user_callable_executor(self) -> Any:
        return self._delegate.user_callable_executor


class TracingUserCallableExecutor:
    def __init__(self, delegate: Any, recorder: TraceRecorder) -> None:
        self._delegate = delegate
        self._recorder = recorder

    async def execute(self, spec: Any) -> Any:
        if not self._recorder.recording_enabled:
            return await self._delegate.execute(spec)
        selected = self._delegate.select(spec)
        execution_mode = selected.lane.value
        compiled_operator = spec.compiled_operator
        if compiled_operator is None:
            raise ValueError(
                "traced user callable execution requires compiled_operator."
            )
        graph_id = spec.graph_id
        if graph_id is None:
            raise ValueError("traced user callable execution requires graph_id.")
        op_name = compiled_operator.key.op_id
        step = self._operator_step(spec)
        rank = self._operator_rank(spec)
        async with self._recorder.user_callable_execute(
            graph_id=graph_id,
            compiled_operator=compiled_operator,
            step=step,
            execution_mode=execution_mode,
        ):
            with activate_user_profiler(
                recorder=self._recorder,
                op_name=op_name,
                step=step,
                rank=rank,
                execution_mode=execution_mode,
            ):
                return await self._delegate.execute_selected(selected)

    def install_instrumentation(self, instrumentation: Any) -> None:
        self._delegate.install_instrumentation(instrumentation)

    def select(self, spec: Any) -> Any:
        return self._delegate.select(spec)

    async def execute_selected(self, selected: Any) -> Any:
        return await self._delegate.execute_selected(selected)

    async def drain(self) -> None:
        return await self._delegate.drain()

    async def shutdown(self) -> None:
        return await self._delegate.shutdown()

    @staticmethod
    def _operator_step(spec: Any) -> int:
        step = getattr(spec, "operator_step", None)
        if step is None:
            raise ValueError("traced user callable execution requires operator_step.")
        return int(step)

    @staticmethod
    def _operator_rank(spec: Any) -> int:
        scope = getattr(spec, "object_scope", None)
        if scope is None:
            raise ValueError(
                "traced user callable execution requires an SPMDObjectScope."
            )
        return int(scope.rank)
