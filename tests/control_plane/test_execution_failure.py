import asyncio
import pickle
import time

import pytest
from ray import cloudpickle

from fluxway.common.types import (
    CoordinatorHeartbeat,
    CoordinatorState,
    CoordinatorStatus,
    ExecutionFailure,
    HeartbeatConfig,
)
from fluxway.control_plane import ExecutionFailedError
from fluxway.control_plane.heartbeat import CoordinatorHeartbeatMonitor


def _coordinator_failure() -> ExecutionFailure:
    return ExecutionFailure(
        spmd_id="dense",
        rank=None,
        op_name=None,
        step=None,
        phase="COORDINATOR",
        exception_type="RuntimeError",
        message="coordinator failed",
        traceback=None,
    )


@pytest.mark.asyncio
async def test_heartbeat_manager_forwards_coordinator_failure() -> None:
    received: list[tuple[str, ExecutionFailure]] = []
    manager = CoordinatorHeartbeatMonitor(
        on_coordinator_error=lambda spmd_id, failure: received.append(
            (spmd_id, failure)
        )
    )
    manager.register_spmd("dense")
    failure = _coordinator_failure()

    await manager.receive_heartbeat(
        CoordinatorHeartbeat(
            spmd_id="dense",
            timestamp=time.time(),
            status=CoordinatorStatus.ERROR,
            state=CoordinatorState.ERROR,
            failure=failure,
        )
    )

    assert received == [("dense", failure)]
    assert received[0][1] is failure


@pytest.mark.asyncio
async def test_heartbeat_manager_propagates_error_callback_failure() -> None:
    async def reject_failure(spmd_id: str, failure: ExecutionFailure) -> None:
        raise RuntimeError(f"{spmd_id}: {failure.message}")

    manager = CoordinatorHeartbeatMonitor(on_coordinator_error=reject_failure)
    manager.register_spmd("dense")

    with pytest.raises(RuntimeError, match="dense: coordinator failed"):
        await manager.receive_heartbeat(
            CoordinatorHeartbeat(
                spmd_id="dense",
                timestamp=time.time(),
                status=CoordinatorStatus.ERROR,
                state=CoordinatorState.ERROR,
                failure=_coordinator_failure(),
            )
        )


@pytest.mark.asyncio
async def test_heartbeat_manager_rejects_missing_error_failure_invariant() -> None:
    manager = CoordinatorHeartbeatMonitor()
    manager.register_spmd("dense")
    heartbeat = CoordinatorHeartbeat.model_construct(
        spmd_id="dense",
        timestamp=time.time(),
        status=CoordinatorStatus.ERROR,
        state=CoordinatorState.ERROR,
        failure=None,
        num_workers=0,
        healthy_num_workers=0,
        workers_ready=False,
        topology_ready=False,
    )

    with pytest.raises(RuntimeError, match="ERROR invariant violated"):
        await manager.receive_heartbeat(heartbeat)


@pytest.mark.asyncio
async def test_heartbeat_timeout_reports_structured_failure() -> None:
    received: list[tuple[str, ExecutionFailure]] = []
    received_event = asyncio.Event()

    async def receive_failure(spmd_id: str, failure: ExecutionFailure) -> None:
        received.append((spmd_id, failure))
        received_event.set()

    manager = CoordinatorHeartbeatMonitor(
        config=HeartbeatConfig(
            heartbeat_interval_s=0.001,
            heartbeat_timeout_s=0.001,
            max_missed_heartbeats=1,
        ),
        on_coordinator_error=receive_failure,
    )
    manager.register_spmd("dense")

    await manager.start_monitoring_async()
    try:
        await asyncio.wait_for(received_event.wait(), timeout=0.2)
    finally:
        await manager.stop_monitoring_async()

    assert len(received) == 1
    spmd_id, failure = received[0]
    assert spmd_id == "dense"
    assert failure.spmd_id == "dense"
    assert failure.rank is None
    assert failure.op_name is None
    assert failure.step is None
    assert failure.phase == "COORDINATOR_HEARTBEAT"
    assert failure.exception_type == "CoordinatorHeartbeatTimeout"
    assert failure.message == "Heartbeat timeout (missed 1)"
    assert failure.traceback is None


def test_execution_failed_error_is_public_and_carries_failures() -> None:
    failure = _coordinator_failure()
    error = ExecutionFailedError({"dense": failure})

    assert error.failures == {"dense": failure}
    assert "dense phase=COORDINATOR RuntimeError: coordinator failed" in str(error)
    assert pickle.loads(pickle.dumps(error)).failures == {"dense": failure}
    assert cloudpickle.loads(cloudpickle.dumps(error)).failures == {"dense": failure}
