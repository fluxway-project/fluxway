"""
CoordinatorHeartbeatMonitor for managing SPMD coordinator heartbeats.

Responsibilities:
- Maintain heartbeat state for all SPMD coordinators
- Provide heartbeat reporting interface (called by coordinators)
- Periodically detect heartbeat timeouts
- Notify Controller state machine on heartbeat anomalies

Uses asyncio for non-blocking monitoring loop.
"""

import asyncio
from contextlib import AbstractAsyncContextManager
import time
from collections.abc import Awaitable, Callable
from typing import Protocol

from fluxway.common.types import (
    CoordinatorHeartbeat,
    CoordinatorStatus,
    CoordinatorState,
    ExecutionFailure,
    HeartbeatConfig,
)
from fluxway.common.core.logging import get_logger

logger = get_logger(__name__)

# Type aliases for callbacks
SyncCallback = Callable[[], None]
AsyncCallback = Callable[[], Awaitable[None]]
SyncErrorCallback = Callable[[str, ExecutionFailure], None]
AsyncErrorCallback = Callable[[str, ExecutionFailure], Awaitable[None]]


class HeartbeatObserver(Protocol):
    def monitor_loop(self, *, spmd_count: int) -> AbstractAsyncContextManager[None]: ...

    def timeout_check(self, *, spmd_id: str, elapsed_ms: int) -> None: ...


class CoordinatorHeartbeatMonitor:
    """
    Manages heartbeats from all SPMD coordinators.

    Tracks coordinator health status and triggers callbacks on state changes.
    Uses asyncio for the monitoring loop.
    """

    def __init__(
        self,
        config: HeartbeatConfig | None = None,
        on_all_ready: SyncCallback | AsyncCallback | None = None,
        on_all_topology_ready: SyncCallback | AsyncCallback | None = None,
        on_coordinator_error: SyncErrorCallback | AsyncErrorCallback | None = None,
        observer: HeartbeatObserver | None = None,
    ):
        """
        Initialize CoordinatorHeartbeatMonitor.

        Args:
            config: Heartbeat configuration
            on_all_ready: Callback when all registered coordinators are ready (workers_ready=True)
            on_all_topology_ready: Callback when all coordinators report topology_ready=True
                (after topology registration completes)
            on_coordinator_error: Callback when a coordinator has error (spmd_id, failure) (sync or async)
        """
        self._config = config or HeartbeatConfig()
        self._on_all_ready = on_all_ready
        self._on_all_topology_ready = on_all_topology_ready
        self._on_coordinator_error = on_coordinator_error
        self._observer = observer

        # Registered SPMD IDs that we expect heartbeats from
        self._registered_spmds: set[str] = set()

        # Latest heartbeat from each coordinator
        self._heartbeats: dict[str, CoordinatorHeartbeat] = {}

        # Missed heartbeat counts
        self._missed_counts: dict[str, int] = {}

        # Coordinators currently in error state
        self._error_coordinators: set[str] = set()

        # Phase trigger flags (one-shot)
        self._all_ready_triggered = False
        self._all_topology_ready_triggered = False
        self._all_ready_event = asyncio.Event()

        # Lock for thread safety (asyncio.Lock for async context)
        self._lock = asyncio.Lock()

        # Monitoring task
        self._monitoring = False
        self._monitor_task: asyncio.Task | None = None

    def register_spmd(self, spmd_id: str) -> None:
        """
        Register an SPMD to expect heartbeats from.

        Note: This is a sync method for initialization phase.

        Args:
            spmd_id: SPMD identifier
        """
        self._registered_spmds.add(spmd_id)
        self._missed_counts[spmd_id] = 0
        logger.debug(f"Registered SPMD {spmd_id} for heartbeat monitoring")

    def unregister_spmd(self, spmd_id: str) -> None:
        """
        Unregister an SPMD from heartbeat monitoring.

        Note: This is a sync method.

        Args:
            spmd_id: SPMD identifier
        """
        self._registered_spmds.discard(spmd_id)
        self._heartbeats.pop(spmd_id, None)
        self._missed_counts.pop(spmd_id, None)
        self._error_coordinators.discard(spmd_id)
        logger.debug(f"Unregistered SPMD {spmd_id} from heartbeat monitoring")

    async def receive_heartbeat(self, heartbeat: CoordinatorHeartbeat) -> None:
        """
        Receive heartbeat from a coordinator.

        Args:
            heartbeat: Coordinator heartbeat data
        """
        spmd_id = heartbeat.spmd_id
        error_notification: tuple[str, ExecutionFailure] | None = None

        async with self._lock:
            if spmd_id not in self._registered_spmds:
                logger.warning(f"Received heartbeat from unregistered SPMD: {spmd_id}")
                return

            self._heartbeats[spmd_id] = heartbeat
            self._missed_counts[spmd_id] = 0

            # Check if coordinator reported error
            if heartbeat.status == CoordinatorStatus.ERROR:
                failure = heartbeat.failure
                if failure is None:
                    raise RuntimeError(
                        "CoordinatorHeartbeat ERROR invariant violated: failure is None."
                    )
                if spmd_id not in self._error_coordinators:
                    self._error_coordinators.add(spmd_id)
                    error_notification = (spmd_id, failure)
                    logger.error(f"Coordinator {spmd_id} reported error: {failure}")

            # Check if all coordinators are ready (first time) — Phase 1
            should_trigger_ready = False
            if not self._all_ready_triggered:
                if self._check_all_ready_internal():
                    self._all_ready_triggered = True
                    self._all_ready_event.set()
                    should_trigger_ready = True
                    logger.heartbeat("All coordinators ready workers_ready=True")

            # Check topology readiness (first time) — Phase 2
            should_trigger_topology = False
            if self._all_ready_triggered and not self._all_topology_ready_triggered:
                if self._check_all_topology_ready_internal():
                    self._all_topology_ready_triggered = True
                    should_trigger_topology = True
                    logger.heartbeat("All worker topologies ready topology_ready=True")

        # Call callbacks outside lock to prevent deadlock
        if error_notification is not None:
            await self._call_error_callback(*error_notification)

        if should_trigger_ready:
            await self._call_ready_callback()

        if should_trigger_topology:
            await self._call_topology_ready_callback()

        logger.heartbeat(
            f"Received heartbeat spmd_id={spmd_id} status={heartbeat.status.name} "
            f"state={heartbeat.state.name} timestamp={heartbeat.timestamp:.3f} "
            f"healthy_workers={heartbeat.healthy_num_workers}/{heartbeat.num_workers} "
            f"workers_ready={heartbeat.workers_ready}"
        )

    async def _call_ready_callback(self) -> None:
        """Call the on_all_ready callback (handles sync and async)."""
        if self._on_all_ready is None:
            return
        try:
            result = self._on_all_ready()
            if asyncio.iscoroutine(result):
                await result
        except Exception as e:
            logger.error(f"Error in on_all_ready callback: {e}")

    async def _call_error_callback(
        self, spmd_id: str, failure: ExecutionFailure
    ) -> None:
        """Call the on_coordinator_error callback (handles sync and async)."""
        if self._on_coordinator_error is None:
            return
        result = self._on_coordinator_error(spmd_id, failure)
        if asyncio.iscoroutine(result):
            await result

    async def _call_topology_ready_callback(self) -> None:
        """Call the on_all_topology_ready callback (handles sync and async)."""
        if self._on_all_topology_ready is None:
            return
        try:
            result = self._on_all_topology_ready()
            if asyncio.iscoroutine(result):
                await result
        except Exception as e:
            logger.error(f"Error in on_all_topology_ready callback: {e}")

    def _check_all_ready_internal(self) -> bool:
        """Check if all registered coordinators are ready (must hold lock).

        Phase 1 check: All coordinators have workers_ready=True and are in
        READY or RUNNING state.
        """
        if not self._registered_spmds:
            return False

        for spmd_id in self._registered_spmds:
            heartbeat = self._heartbeats.get(spmd_id)
            if heartbeat is None:
                return False
            if heartbeat.status != CoordinatorStatus.HEALTHY:
                return False
            if heartbeat.state not in (
                CoordinatorState.READY,
                CoordinatorState.RUNNING,
            ):
                return False
            # Check if all workers have reported heartbeat
            if not heartbeat.workers_ready:
                return False

        return True

    def _check_all_topology_ready_internal(self) -> bool:
        """Check if all registered coordinators report topology_ready=True (must hold lock).

        Phase 2 check: After topology registration, all workers should be running.
        """
        if not self._registered_spmds:
            return False

        for spmd_id in self._registered_spmds:
            heartbeat = self._heartbeats.get(spmd_id)
            if heartbeat is None:
                return False
            if not heartbeat.topology_ready:
                return False

        return True

    async def all_coordinators_healthy(self) -> bool:
        """Check if all coordinators are currently healthy."""
        async with self._lock:
            if not self._registered_spmds:
                return False

            for spmd_id in self._registered_spmds:
                if not self._is_coordinator_healthy_internal(spmd_id):
                    return False

            return True

    async def wait_until_all_coordinators_ready(
        self, timeout: float | None = None
    ) -> bool:
        """Wait until all registered coordinators report workers_ready=True."""
        async with self._lock:
            if self._check_all_ready_internal():
                self._all_ready_triggered = True
                self._all_ready_event.set()
                return True

        try:
            if timeout is None:
                await self._all_ready_event.wait()
            else:
                await asyncio.wait_for(self._all_ready_event.wait(), timeout=timeout)
        except TimeoutError:
            return False
        return True

    def _is_coordinator_healthy_internal(self, spmd_id: str) -> bool:
        """Check if a coordinator is healthy (must hold lock)."""
        heartbeat = self._heartbeats.get(spmd_id)
        if heartbeat is None:
            return False

        if heartbeat.status != CoordinatorStatus.HEALTHY:
            return False

        # Check if heartbeat is recent
        if time.time() - heartbeat.timestamp > self._config.heartbeat_timeout_s:
            return False

        return True

    async def is_coordinator_healthy(self, spmd_id: str) -> bool:
        """Check if a specific coordinator is healthy."""
        async with self._lock:
            return self._is_coordinator_healthy_internal(spmd_id)

    async def get_coordinator_status(self, spmd_id: str) -> CoordinatorStatus | None:
        """Get the status of a specific coordinator."""
        async with self._lock:
            heartbeat = self._heartbeats.get(spmd_id)
            if heartbeat is None:
                return None
            return heartbeat.status

    async def get_all_coordinator_status(self) -> dict[str, CoordinatorStatus]:
        """Get status of all registered coordinators."""
        async with self._lock:
            result = {}
            for spmd_id in self._registered_spmds:
                heartbeat = self._heartbeats.get(spmd_id)
                if heartbeat:
                    result[spmd_id] = heartbeat.status
                else:
                    result[spmd_id] = CoordinatorStatus.TIMEOUT
            return result

    async def get_unhealthy_coordinators(self) -> list[str]:
        """Get list of unhealthy coordinator SPMD IDs."""
        async with self._lock:
            unhealthy = []
            for spmd_id in self._registered_spmds:
                if not self._is_coordinator_healthy_internal(spmd_id):
                    unhealthy.append(spmd_id)
            return unhealthy

    async def get_coordinator_heartbeat(
        self, spmd_id: str
    ) -> CoordinatorHeartbeat | None:
        """Get the latest heartbeat from a coordinator."""
        async with self._lock:
            return self._heartbeats.get(spmd_id)

    async def get_all_heartbeats(self) -> dict[str, CoordinatorHeartbeat]:
        """Get all latest heartbeats."""
        async with self._lock:
            return dict(self._heartbeats)

    def start_monitoring(self) -> None:
        """
        Start the heartbeat monitoring loop.

        Creates an asyncio task for monitoring.
        Should be called from an async context or event loop.
        """
        if self._monitoring:
            return

        self._monitoring = True

        # Get or create event loop
        try:
            loop = asyncio.get_running_loop()
            self._monitor_task = loop.create_task(self._monitor_loop())
        except RuntimeError:
            # No running loop, will be started when loop runs
            logger.warning(
                "No running event loop, monitoring will start when loop runs"
            )

        logger.debug("Heartbeat monitoring started")

    async def start_monitoring_async(self) -> None:
        """Start the heartbeat monitoring loop (async version)."""
        if self._monitoring:
            return

        self._monitoring = True
        self._monitor_task = asyncio.create_task(self._monitor_loop())
        logger.debug("Heartbeat monitoring started (async)")

    def stop_monitoring(self) -> None:
        """Stop the heartbeat monitoring loop."""
        self._monitoring = False
        if self._monitor_task:
            self._monitor_task.cancel()
            self._monitor_task = None
        logger.debug("Heartbeat monitoring stopped")

    async def stop_monitoring_async(self) -> None:
        """Stop the heartbeat monitoring loop (async version)."""
        self._monitoring = False
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
            self._monitor_task = None
        logger.debug("Heartbeat monitoring stopped (async)")

    async def _monitor_loop(self) -> None:
        """Async monitoring loop that checks for heartbeat timeouts."""
        logger.debug("Heartbeat monitor loop started")

        while self._monitoring:
            try:
                if self._observer is None:
                    await self._check_heartbeat_timeouts()
                else:
                    async with self._observer.monitor_loop(
                        spmd_count=len(self._registered_spmds),
                    ):
                        await self._check_heartbeat_timeouts()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in heartbeat monitoring loop: {e}")

            await asyncio.sleep(self._config.heartbeat_interval_s)

        logger.debug("Heartbeat monitor loop ended")

    async def _check_heartbeat_timeouts(self) -> None:
        """Check for heartbeat timeouts and trigger callbacks."""
        current_time = time.time()
        timeout_coordinators: list[tuple[str, ExecutionFailure]] = []

        async with self._lock:
            for spmd_id in self._registered_spmds:
                heartbeat = self._heartbeats.get(spmd_id)

                if heartbeat is None:
                    # Never received a heartbeat
                    self._missed_counts[spmd_id] = (
                        self._missed_counts.get(spmd_id, 0) + 1
                    )
                    missed = self._missed_counts[spmd_id]
                    logger.heartbeat(
                        f"Heartbeat check spmd_id={spmd_id} result=no_heartbeat "
                        f"missed={missed}/{self._config.max_missed_heartbeats}"
                    )
                    if self._observer is not None:
                        self._observer.timeout_check(
                            spmd_id=spmd_id,
                            elapsed_ms=0,
                        )
                elif (
                    current_time - heartbeat.timestamp
                    > self._config.heartbeat_timeout_s
                ):
                    # Heartbeat timeout
                    self._missed_counts[spmd_id] = (
                        self._missed_counts.get(spmd_id, 0) + 1
                    )
                    missed = self._missed_counts[spmd_id]
                    age = current_time - heartbeat.timestamp
                    logger.heartbeat(
                        f"Heartbeat check spmd_id={spmd_id} result=timeout "
                        f"age={age:.2f}s timeout={self._config.heartbeat_timeout_s}s "
                        f"missed={missed}/{self._config.max_missed_heartbeats}"
                    )
                    if self._observer is not None:
                        self._observer.timeout_check(
                            spmd_id=spmd_id,
                            elapsed_ms=int(age * 1000),
                        )
                else:
                    # Heartbeat is healthy
                    age = current_time - heartbeat.timestamp
                    logger.heartbeat(
                        f"Heartbeat check spmd_id={spmd_id} result=healthy age={age:.2f}s"
                    )
                    continue

                missed = self._missed_counts[spmd_id]

                if missed >= self._config.max_missed_heartbeats:
                    if spmd_id not in self._error_coordinators:
                        self._error_coordinators.add(spmd_id)
                        failure = ExecutionFailure(
                            spmd_id=spmd_id,
                            rank=None,
                            op_name=None,
                            step=None,
                            phase="COORDINATOR_HEARTBEAT",
                            exception_type="CoordinatorHeartbeatTimeout",
                            message=f"Heartbeat timeout (missed {missed})",
                            traceback=None,
                        )
                        timeout_coordinators.append((spmd_id, failure))
                        logger.error(
                            f"Coordinator {spmd_id} heartbeat timeout (missed {missed})"
                        )

        # Call callbacks outside lock
        for spmd_id, failure in timeout_coordinators:
            await self._call_error_callback(spmd_id, failure)

    async def reset(self) -> None:
        """Reset all heartbeat state."""
        async with self._lock:
            self._heartbeats.clear()
            self._missed_counts.clear()
            self._error_coordinators.clear()
            self._all_ready_triggered = False
            self._all_topology_ready_triggered = False
            self._all_ready_event = asyncio.Event()
            for spmd_id in self._registered_spmds:
                self._missed_counts[spmd_id] = 0
