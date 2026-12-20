"""
SPMD Manager for global SPMD lifecycle management.

Based on ARCHITECTURE.md Section 2.1.3

Responsibilities:
- SPMD lifecycle: Start SPMD Coordinator based on scheduling results
- SPMD topology: Establish connections between SPMDs
- SPMD initialization: Initialize SPMD state and internal FSM
- State recovery: Direct or FSM-triggered checkpoint recovery
- Node changes: Manage node creation, eviction, and rebuilding

Note: Controller layer only starts coordinators. Workers are started by coordinators.
"""

import asyncio
from collections.abc import Callable
from typing import Any

from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from fluxway.common.types import SPMDConfig
from fluxway.monitoring.schema import SpmdTelemetryDetail
from fluxway.common.core.logging import get_logger
from fluxway.placement import SPMDWorkerGroup
from fluxway.placement.worker_group import ray_actor_options

logger = get_logger(__name__)


class SPMDHandle:
    """
    Handle to an SPMD instance.

    Contains reference to the coordinator actor only.
    Worker handles are managed internally by the coordinator.
    """

    def __init__(self, spmd_id: str):
        self.spmd_id = spmd_id
        self._coordinator_handle: Any | None = None  # ray.ActorHandle
        self._config: SPMDConfig | None = None
        self._attested_node_ids: tuple[str, ...] | None = None

    @property
    def attested_node_ids(self) -> tuple[str, ...] | None:
        return self._attested_node_ids

    @property
    def coordinator_handle(self) -> Any | None:
        """Get the coordinator actor handle."""
        return self._coordinator_handle

    def set_coordinator_handle(self, handle: Any | None) -> None:
        """Set the coordinator actor handle."""
        self._coordinator_handle = handle

    def resolve_coordinator_method(self, method: str) -> Callable[..., Any]:
        if self._coordinator_handle is None:
            raise RuntimeError(f"Coordinator handle not set for SPMD {self.spmd_id}")
        remote = getattr(self._coordinator_handle, method).remote
        if not callable(remote):
            raise TypeError(
                f"Coordinator method {method!r} has no callable remote endpoint"
            )
        return remote

    def call_coordinator(self, method: str, *args, **kwargs) -> Any:
        return self.resolve_coordinator_method(method)(*args, **kwargs)


class SPMDManager:  # pyright: ignore[reportRedeclaration]
    """
    Global SPMD Manager (Orchestrator).

    Manages the lifecycle of all SPMD coordinators in the training job.
    Workers are managed by their respective coordinators.
    """

    def __init__(
        self,
        controller_handle: Any | None = None,
    ):
        """
        Initialize SPMDManager.

        Args:
            controller_handle: Reference to the Controller (for coordinator callbacks)
        """
        self._controller_handle = controller_handle
        self._spmd_handles: dict[str, SPMDHandle] = {}
        self._pending_coordinator_calls: set[asyncio.Future] = set()
        self._topology: dict[str, list[str]] = {}  # spmd_id -> downstream spmd_ids
        self._reverse_topology: dict[
            str, list[str]
        ] = {}  # spmd_id -> upstream spmd_ids

    def set_controller_handle(self, controller_handle: Any) -> None:
        """Set the controller handle for coordinator callbacks."""
        self._controller_handle = controller_handle

    def register_spmd(self, spmd_id: str, handle: SPMDHandle) -> None:
        """
        Register an SPMD instance.

        Args:
            spmd_id: SPMD identifier
            handle: SPMD handle
        """
        if spmd_id in self._spmd_handles:
            logger.warning(f"SPMD {spmd_id} already registered, overwriting")

        self._spmd_handles[spmd_id] = handle
        logger.info(f"Registered SPMD: {spmd_id}")

    async def start_spmd(
        self,
        spmd_id: str,
        config: SPMDConfig,
        worker_group: SPMDWorkerGroup,
        checkpoint_id: str | None = None,
    ) -> SPMDHandle:
        """
        Start an SPMD instance by creating its coordinator.

        The coordinator will start workers internally using the provided
        placement group and bundle indices.

        Args:
            spmd_id: Unique identifier for the SPMD
            config: SPMD configuration
            placement_group: Ray PlacementGroup for resource allocation
            worker_bundle_indices: Bundle indices for workers [1, 2, ..., n]
            coordinator_bundle_index: Bundle index for coordinator (default 0)
            checkpoint_id: Optional checkpoint to restore from
            node_type: Type of node (SPMD or READER)
            reader_config: Reader configuration (required for READER nodes)

        Returns:
            Handle to the started SPMD, or None on failure
        """
        # Create handle
        handle = SPMDHandle(spmd_id)
        handle._config = config

        try:
            # Import coordinator here to avoid circular imports
            from fluxway.spmd_runtime.coordinator import SPMDCoordinator

            # Case to Any to satisfy static type checkers for Ray-specific calls (.remote, .options)
            spmd_coordinator_cls: Any = SPMDCoordinator

            # Build graph topology for this SPMD (self-loops are already filtered)
            graph_topology = {
                "predecessors": self.get_predecessors(spmd_id),
                "successors": self.get_successors(spmd_id),
            }

            # Create coordinator actor with placement group
            coordinator_name = f"spmd_coordinator_{spmd_id}"
            coordinator_opts: dict[str, Any] = {"name": coordinator_name}
            coordinator_opts.update(
                ray_actor_options(worker_group.coordinator_resources)
            )
            coordinator_opts["scheduling_strategy"] = PlacementGroupSchedulingStrategy(
                placement_group=worker_group.placement_group,
                placement_group_bundle_index=worker_group.coordinator_bundle_index,
                placement_group_capture_child_tasks=False,
            )
            # Coordinator is a control-plane actor: it must NOT inherit worker
            # GPU env_vars (such as JAX_PLATFORMS=cuda) from config.runtime_env.
            # When config.coordinator_runtime_env is None, we leave
            # coordinator_opts["runtime_env"] unset so Ray's default actor
            # environment is used without injecting CPU-only env_vars or masking
            # CUDA_VISIBLE_DEVICES (which Ray propagates to child worker actors
            # and uses for accelerator id propagation).
            if config.coordinator_runtime_env is not None:
                coordinator_opts["runtime_env"] = config.coordinator_runtime_env

            coordinator = spmd_coordinator_cls.options(**coordinator_opts).remote(  # type: ignore
                spmd_id=spmd_id,
                config=config,
                placement_group=worker_group.placement_group,
                worker_bundle_indices=list(worker_group.rank_to_bundle),
                controller_handle=self._controller_handle,
                graph_topology=graph_topology,
                worker_resource=worker_group.worker_resources,
                expected_node_ids=list(worker_group.expected_node_ids),
            )

            handle.set_coordinator_handle(coordinator)

            initialization = coordinator.initialize.remote(checkpoint_id)
            await initialization
            handle._attested_node_ids = tuple(
                await coordinator.get_attested_node_ids.remote()
            )

            # Register handle
            self._spmd_handles[spmd_id] = handle
            return handle

        except Exception as e:
            logger.error(f"Failed to start SPMD {spmd_id}: {e}")
            raise

    async def stop_spmd(
        self,
        spmd_id: str,
        save_checkpoint: bool = True,
        release_coordinator_handle: bool = True,
    ) -> SpmdTelemetryDetail | None:
        """
        Stop an SPMD instance.

        Args:
            spmd_id: ID of SPMD to stop
            save_checkpoint: Whether to save checkpoint before stopping
            release_coordinator_handle: Whether to clear the controller-side coordinator
                reference immediately after stop returns. Terminal reclaim retentions
                handles until the controller reaches its terminal state so Ray
                bookretentioning can settle before actor references are dropped.
        """
        handle = self._spmd_handles.get(spmd_id)
        if handle is None:
            logger.warning(f"SPMD {spmd_id} not found")
            return

        if handle.coordinator_handle is None:
            logger.warning(f"SPMD {spmd_id} has no coordinator handle")
            return

        try:
            # Stop the coordinator and wait for its worker shutdown path.
            return await handle.call_coordinator("stop", save_checkpoint)
        finally:
            if release_coordinator_handle:
                handle.set_coordinator_handle(None)
            logger.info(f"Stopped SPMD {spmd_id}")

    def release_coordinator_handle(self, spmd_id: str) -> None:
        """Release the controller-side handle to a stopped coordinator actor."""
        handle = self._spmd_handles.get(spmd_id)
        if handle is None:
            return
        handle.set_coordinator_handle(None)

    def release_all_coordinator_handles(self) -> None:
        """Release controller-side handles for all registered SPMDs."""
        for handle in self._spmd_handles.values():
            handle.set_coordinator_handle(None)

    def get_spmd_handle(self, spmd_id: str) -> SPMDHandle | None:
        """
        Get handle to an SPMD instance.

        Args:
            spmd_id: SPMD identifier

        Returns:
            SPMDHandle or None if not found
        """
        return self._spmd_handles.get(spmd_id)

    def get_coordinator_handle(self, spmd_id: str) -> Any | None:
        """
        Get the coordinator actor handle for an SPMD.

        Args:
            spmd_id: SPMD identifier

        Returns:
            Coordinator ActorHandle or None
        """
        handle = self._spmd_handles.get(spmd_id)
        if handle is None:
            return None
        return handle.coordinator_handle

    def get_all_spmd_ids(self) -> list[str]:
        """Get all registered SPMD IDs."""
        return list(self._spmd_handles.keys())

    def establish_topology(self, topology: dict[str, list[str]]) -> None:
        """
        Establish SPMD topology connections.

        Args:
            topology: Mapping of SPMD ID to downstream SPMD IDs
        """
        if self._spmd_handles:
            raise RuntimeError(
                "Topology must be established before Coordinator registration"
            )

        self._topology = {source: list(targets) for source, targets in topology.items()}

        # Build reverse topology
        self._reverse_topology = {spmd_id: [] for spmd_id in topology}
        for source, targets in topology.items():
            for target in targets:
                if target not in self._reverse_topology:
                    self._reverse_topology[target] = []
                if source not in self._reverse_topology[target]:
                    self._reverse_topology[target].append(source)

        logger.debug(f"Established topology with {len(topology)} SPMDs")

    def get_predecessors(self, spmd_id: str) -> list[str]:
        """
        Get predecessor SPMD IDs.
        """
        return self._reverse_topology.get(spmd_id, [])

    def get_successors(self, spmd_id: str) -> list[str]:
        """
        Get successor SPMD IDs.
        """
        return self._topology.get(spmd_id, [])

    def enqueue_coordinator_calls(
        self, method: str, *args, **kwargs
    ) -> asyncio.Future[list[Any]]:
        if not self._spmd_handles:
            raise RuntimeError("Coordinator fan-out requires registered participants")
        remotes = []
        for handle in self._spmd_handles.values():
            remotes.append(handle.resolve_coordinator_method(method))
        refs = []
        for remote in remotes:
            try:
                ref = asyncio.ensure_future(remote(*args, **kwargs))
                self._pending_coordinator_calls.add(ref)
                ref.add_done_callback(self._coordinator_call_finished)
                refs.append(ref)
            except Exception as error:
                logger.exception("Coordinator fan-out submission failed")
                failure = asyncio.get_running_loop().create_future()
                failure.set_exception(error)
                refs.append(failure)
                break
        return asyncio.gather(*refs)

    def _coordinator_call_finished(self, operation: asyncio.Future) -> None:
        self._pending_coordinator_calls.remove(operation)
        if not operation.cancelled():
            operation.exception()

    async def close_coordinator_calls(self) -> None:
        pending = tuple(self._pending_coordinator_calls)
        for operation in pending:
            operation.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
