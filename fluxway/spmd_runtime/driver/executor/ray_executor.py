import asyncio
from functools import partial
from typing import Any, cast
from collections.abc import Mapping

import ray
from ray.runtime_env import RuntimeEnv
from ray.util.scheduling_strategies import (
    PlacementGroupSchedulingStrategy,
)


from fluxway.common.types.drain import DrainAdmission
from fluxway.common.types import (
    CheckpointComponentPublication,
    CheckpointCommitPermit,
    CheckpointCut,
    WorkerSaveResult,
    SPMDConfig,
    TopologySnapshot,
    RestoreOptionsByRank,
)
from fluxway.common.ingestion.driver_control import (
    DriverControlRequest,
    IngestionLayoutActivationRequest,
)
from fluxway.spmd_runtime.worker import SPMDWorker
from fluxway.placement import PlacementAttestationError
from fluxway.placement.worker_group import (
    attest_node_ids,
    ray_actor_options,
    worker_tensor_device,
)
from fluxway.common.core.logging import get_logger
from fluxway.common.runtime.worker_env import (
    build_worker_rank_env_vars,
    merge_worker_runtime_env,
)
from fluxway.profiler.snapshots import apply_recording_change, collect_snapshots
from fluxway.profiler.record import RecordingChange, ProfilerSnapshot
from fluxway.diagnostics import prepare_worker_runtime_env
from fluxway.rpc.contracts import PeerEndpointDescriptor, TransportConfig
from fluxway.spmd_runtime.driver.executor.base import AbstractWorkerExecutor

logger = get_logger(__name__)


class RayWorkerExecutor(AbstractWorkerExecutor):
    """Ray-based implementation of the Worker Executor."""

    def __init__(
        self,
        config: SPMDConfig,
        placement_group: Any | None,
        worker_bundle_indices: list[int],
        worker_resource: Mapping[str, Any],
        expected_node_ids: list[str],
    ):
        self.config = config
        self.placement_group = placement_group
        self.worker_bundle_indices = worker_bundle_indices
        self.worker_resource = worker_resource
        self.expected_node_ids = expected_node_ids
        self._runtime_env = config.runtime_env
        self._worker_handles: dict[int, Any] = {}
        self._attested_node_ids: tuple[str, ...] | None = None
        self.spmd_id = None
        self._startup_credits: dict[str, tuple[int, int]] | None = {}

    def _build_worker_opts(
        self,
        bundle_idx: int,
        name: str,
        *,
        rank: int | None = None,
        world_size: int | None = None,
        rank_topology: Mapping[str, int] | None = None,
    ) -> dict[str, Any]:
        """Build .options() kwargs for a worker actor."""
        opts: dict[str, Any] = {"name": name}
        if self.placement_group is not None:
            opts["scheduling_strategy"] = PlacementGroupSchedulingStrategy(
                placement_group=self.placement_group,
                placement_group_bundle_index=bundle_idx,
                placement_group_capture_child_tasks=False,
            )
        runtime_env = self._runtime_env
        if (
            rank is not None
            and world_size is not None
            and rank_topology is not None
            and self.spmd_id is not None
        ):
            generated_env = build_worker_rank_env_vars(
                mode=self.config.worker_env_mode,
                spmd_id=self.spmd_id,
                rank=rank,
                world_size=world_size,
                local_rank=rank_topology["local_rank"],
                local_world_size=rank_topology["local_world_size"],
                node_rank=rank_topology["node_rank"],
                num_nodes=rank_topology["num_nodes"],
            )
            runtime_env = merge_worker_runtime_env(runtime_env, generated_env)
        opts["runtime_env"] = RuntimeEnv(**prepare_worker_runtime_env(runtime_env))

        opts.update(ray_actor_options(self.worker_resource))
        logger.debug(f"Worker opts for {name}: {opts}")
        return opts

    def _compute_rank_info(self, node_ids: dict[int, str]) -> dict[int, dict[str, int]]:
        from collections import defaultdict

        node_groups: dict[str, list[int]] = defaultdict(list)
        for rank, node_id in node_ids.items():
            node_groups[node_id].append(rank)

        for ranks in node_groups.values():
            ranks.sort()

        sorted_nodes = sorted(node_groups, key=lambda node_id: node_groups[node_id][0])
        node_to_rank = {
            node_id: node_rank for node_rank, node_id in enumerate(sorted_nodes)
        }

        return {
            rank: {
                "local_rank": local_rank,
                "local_world_size": len(ranks),
                "node_rank": node_to_rank[node_id],
                "num_nodes": len(sorted_nodes),
            }
            for node_id, ranks in node_groups.items()
            for local_rank, rank in enumerate(ranks)
        }

    def get_attested_node_ids(self) -> tuple[str, ...]:
        if self._attested_node_ids is None:
            raise PlacementAttestationError(
                f"SPMD {self.spmd_id!r} has not attested worker node IDs"
            )
        return self._attested_node_ids

    def get_worker_handles(self) -> dict[int, Any]:
        return dict(self._worker_handles)

    async def export_data_plane_endpoints(
        self,
        transport_type: str,
        transport_config: TransportConfig | None = None,
    ) -> dict[int, PeerEndpointDescriptor]:
        ranks = list(self._worker_handles.keys())
        if not ranks:
            return {}
        descriptors = await asyncio.gather(
            *(
                self._worker_handles[rank].export_data_plane_endpoint.remote(
                    transport_type,
                    transport_config,
                    self._worker_handles[rank],
                )
                for rank in ranks
            )
        )
        return dict(zip(ranks, descriptors, strict=True))

    async def register_endpoint_topology(
        self,
        predecessor_endpoints: dict[str, dict[int, PeerEndpointDescriptor]],
        successor_endpoints: dict[str, dict[int, PeerEndpointDescriptor]],
        predecessor_count: int,
        successor_count: int,
        local_spmd_code: int,
        spmd_id_by_code: dict[int, str],
        *,
        predecessor_configs: dict[str, TransportConfig],
        successor_configs: dict[str, TransportConfig],
    ) -> None:
        workers = list(self._worker_handles.values())
        if not workers:
            return
        setup_refs = []
        for worker in workers:
            setup_refs.append(
                worker.set_expected_topology.remote(predecessor_count, successor_count)
            )
            setup_refs.append(
                worker.register_spmd_code_map.remote(local_spmd_code, spmd_id_by_code)
            )
        await asyncio.gather(*setup_refs)

        connect_refs = []
        if predecessor_endpoints:
            for worker in workers:
                connect_refs.append(
                    worker.connect_data_plane_peers.remote(
                        "predecessor",
                        predecessor_endpoints,
                        sender_spmd_code=local_spmd_code,
                        link_configs=predecessor_configs,
                    )
                )
        if successor_endpoints:
            for worker in workers:
                connect_refs.append(
                    worker.connect_data_plane_peers.remote(
                        "successor",
                        successor_endpoints,
                        sender_spmd_code=local_spmd_code,
                        link_configs=successor_configs,
                    )
                )
        if connect_refs:
            await asyncio.gather(*connect_refs)

    async def start_workers(
        self, spmd_id: str, driver_handle: Any, controller_handle: Any
    ) -> None:
        self.spmd_id = spmd_id
        world_size = len(self.worker_bundle_indices)
        if self.expected_node_ids and len(self.expected_node_ids) != world_size:
            raise ValueError(
                f"expected_node_ids length ({len(self.expected_node_ids)}) does not "
                f"match world_size ({world_size}) for SPMD {spmd_id!r}."
            )
        precomputed_rank_info: dict[int, dict[str, int]] = (
            self._compute_rank_info(dict(enumerate(self.expected_node_ids)))
            if self.expected_node_ids and world_size > 0
            else {}
        )
        for rank, bundle_idx in enumerate(self.worker_bundle_indices):
            opts = self._build_worker_opts(
                bundle_idx,
                f"spmd_worker_{self.spmd_id}_{rank}",
                rank=rank,
                world_size=world_size,
                rank_topology=precomputed_rank_info.get(rank),
            )
            worker = (
                cast(Any, SPMDWorker)
                .options(**opts)
                .remote(
                    config=self.config,
                    rank=rank,
                    spmd_id=self.spmd_id,
                    driver_handle=driver_handle,
                    tensor_device=worker_tensor_device(self.worker_resource),
                    control_plane_handle=controller_handle,
                )
            )
            self._worker_handles[rank] = worker
            logger.debug(f"Started worker rank={rank} spmd_id={self.spmd_id}")

        node_id_refs = {
            rank: worker.get_node_id.remote()
            for rank, worker in self._worker_handles.items()
        }
        ranks = list(node_id_refs.keys())
        node_id_values = await asyncio.gather(*node_id_refs.values())
        node_ids = dict(zip(ranks, node_id_values, strict=True))
        actual = tuple(node_ids[rank] for rank in range(len(node_ids)))
        self._attested_node_ids = actual
        expected = tuple(self.expected_node_ids)
        attest_node_ids(self.spmd_id, expected, actual)
        logger.info(
            "placement.worker.attested spmd_id=%s node_ids=%s",
            self.spmd_id,
            actual,
        )

        rank_info = self._compute_rank_info(node_ids)

        if 0 in self._worker_handles:
            rank0_ip = await self._worker_handles[0].get_node_ip.remote()
            if rank_info[0]["num_nodes"] == 1:
                rank0_ip = "127.0.0.1"

            max_retries = 5
            for attempt in range(max_retries):
                rank0_port = await self._worker_handles[0].find_free_port.remote(
                    rank0_ip
                )
                rank0_address = (
                    f"[{rank0_ip}]:{rank0_port}"
                    if ":" in rank0_ip and not rank0_ip.startswith("[")
                    else f"{rank0_ip}:{rank0_port}"
                )
                try:
                    await asyncio.gather(
                        *[
                            worker.setup_and_start.remote(
                                **rank_info[rank],
                                rank0_address=rank0_address,
                            )
                            for rank, worker in self._worker_handles.items()
                        ]
                    )
                    logger.info(
                        "workers.setup_completed spmd_id=%s worker_count=%s",
                        self.spmd_id,
                        len(self._worker_handles),
                    )
                    break
                except Exception as e:
                    if (
                        "already in use" in str(e).lower()
                        or "address already in use" in str(e).lower()
                        or "eaddrinuse" in str(e).lower()
                    ):
                        if attempt < max_retries - 1:
                            await asyncio.sleep(0.1 * (2**attempt))
                            continue
                    raise

    async def stop_workers(self) -> list[Exception]:
        shutdown_errors: list[Exception] = []

        async def _wait_with_timeout(
            rank: int, ref: Any, action: str
        ) -> Exception | None:
            try:
                await asyncio.wait_for(ref, timeout=60.0)
                return None
            except TimeoutError:
                return TimeoutError(f"Worker rank={rank} timed out during {action}")
            except Exception as e:
                return e

        stop_refs: list[tuple[int, Any]] = []
        for rank, worker in self._worker_handles.items():
            try:
                stop_refs.append((rank, worker.stop.remote()))
            except Exception as e:
                shutdown_errors.append(e)

        worker_handles = list(self._worker_handles.items())
        if stop_refs:
            results = await asyncio.gather(
                *(_wait_with_timeout(rank, ref, "stop()") for rank, ref in stop_refs)
            )
            for result in results:
                if result is not None:
                    shutdown_errors.append(result)

        detach_refs: list[tuple[int, Any]] = []
        for rank, worker in worker_handles:
            try:
                detach_refs.append((rank, worker.set_driver_handle.remote(None)))
            except Exception as e:
                shutdown_errors.append(e)

        if detach_refs:
            detach_results = await asyncio.gather(
                *(
                    _wait_with_timeout(rank, ref, "set_driver_handle()")
                    for rank, ref in detach_refs
                )
            )
            for result in detach_results:
                if result is not None:
                    shutdown_errors.append(result)

        for _rank, worker in worker_handles:
            try:
                ray.kill(worker, no_restart=True)
            except Exception as error:
                shutdown_errors.append(error)

        self._worker_handles.clear()
        return shutdown_errors

    async def inspect_operator_state(self) -> dict[int, Any]:
        tasks = {
            rank: worker.inspect_operator_state.remote()
            for rank, worker in self._worker_handles.items()
        }
        if not tasks:
            return {}
        results = await asyncio.gather(*tasks.values())
        return dict(zip(tasks.keys(), results, strict=True))

    async def export_profiler_snapshots(
        self,
        *,
        timeout_s: float | None = None,
        best_effort: bool = False,
    ) -> dict[Any, Any]:
        return await collect_snapshots(
            {
                rank: partial(
                    worker.export_profiler_snapshot.remote,
                    best_effort=best_effort,
                )
                for rank, worker in self._worker_handles.items()
            },
            best_effort=best_effort,
            timeout_s=timeout_s,
            owner=f"worker/{self.spmd_id}",
        )

    async def set_profiler_recording(
        self, change: RecordingChange
    ) -> dict[int, ProfilerSnapshot | None]:
        return await apply_recording_change(
            self._worker_handles, change, owner=f"worker/{self.spmd_id}"
        )

    async def set_drain_boundary(self, admission: DrainAdmission) -> None:
        await asyncio.gather(
            *[
                worker.install_admission.remote(admission)
                for worker in self._worker_handles.values()
            ]
        )

    def clear_drain_boundary(self) -> None:
        for worker in self._worker_handles.values():
            worker.clear_drain_boundary.remote()

    async def checkpoint_prepare_save(
        self,
        repository_root: str,
        checkpoint_id: str,
        attempt_id: str,
        permit: CheckpointCommitPermit,
        cut: CheckpointCut,
    ) -> None:
        await asyncio.gather(
            *(
                worker.checkpoint_prepare_save.remote(
                    repository_root,
                    checkpoint_id,
                    attempt_id,
                    permit,
                    cut,
                )
                for worker in self._worker_handles.values()
            )
        )

    async def checkpoint_save(
        self,
    ) -> list[tuple[int, dict[str, Any], Mapping[str, WorkerSaveResult]]]:
        ranks = list(self._worker_handles.keys())
        results = await asyncio.gather(
            *(self._worker_handles[rank].checkpoint_save.remote() for rank in ranks)
        )
        return [
            (rank, result[0], result[1])
            for rank, result in zip(ranks, results, strict=True)
        ]

    async def checkpoint_finish_save(self) -> None:
        await asyncio.gather(
            *(
                worker.checkpoint_finish_save.remote()
                for worker in self._worker_handles.values()
            )
        )

    async def checkpoint_commit_save(
        self,
        gathered_records: Mapping[str, Mapping[int, WorkerSaveResult]],
    ) -> dict[int, Mapping[str, CheckpointComponentPublication]]:
        ranks = list(self._worker_handles)
        results = await asyncio.gather(
            *(
                self._worker_handles[rank].checkpoint_commit_save.remote(
                    gathered_records
                )
                for rank in ranks
            )
        )
        return dict(zip(ranks, results, strict=True))

    async def checkpoint_rollback_save(self) -> None:
        await asyncio.gather(
            *(
                worker.checkpoint_rollback_save.remote()
                for worker in self._worker_handles.values()
            )
        )

    async def checkpoint_publish_save(self) -> bool:
        results = await asyncio.gather(
            *(
                worker.checkpoint_publish_save.remote()
                for worker in self._worker_handles.values()
            )
        )
        return any(results)

    async def checkpoint_restore(
        self,
        repository_root: str,
        checkpoint_id: str,
        cut: CheckpointCut,
        source_topology: TopologySnapshot,
        current_topology: TopologySnapshot,
        runtime_state: Mapping[str, Any],
        publications: Mapping[str, CheckpointComponentPublication],
        restore_options_by_rank: RestoreOptionsByRank | None = None,
    ) -> None:
        if restore_options_by_rank is not None:
            unknown_ranks = set(restore_options_by_rank).difference(
                self._worker_handles
            )
            if unknown_ranks:
                raise ValueError(
                    "restore_options_by_rank contains unknown worker ranks: "
                    f"{sorted(unknown_ranks)!r}"
                )
        tasks = [
            worker.checkpoint_restore.remote(
                repository_root,
                checkpoint_id,
                cut,
                source_topology,
                current_topology,
                runtime_state,
                publications,
                None
                if restore_options_by_rank is None
                else restore_options_by_rank.get(rank),
            )
            for rank, worker in self._worker_handles.items()
        ]
        await asyncio.gather(*tasks)

    def _set_worker_op_runnable(
        self, rank: int, op_name: str, runnable: bool, op_runnable_epoch: int
    ) -> None:
        if not self._worker_handles:
            return
        worker = self._worker_handles.get(rank)
        if worker is None:
            raise KeyError(
                f"Unknown worker rank {rank} for SPMD {self.spmd_id!r} in "
                f"{'unblock_worker_op' if runnable else 'block_worker_op'}."
            )
        worker.set_op_runnable.remote(op_name, runnable, op_runnable_epoch)

    def block_worker_op(self, rank: int, op_name: str, op_runnable_epoch: int) -> None:
        self._set_worker_op_runnable(rank, op_name, False, op_runnable_epoch)

    def unblock_worker_op(
        self, rank: int, op_name: str, op_runnable_epoch: int
    ) -> None:
        self._set_worker_op_runnable(rank, op_name, True, op_runnable_epoch)

    def update_worker_allowed_step(
        self, op_name: str, allowed_step: int, credit_epoch: int = 0
    ) -> None:
        if self._startup_credits is not None:
            self._startup_credits[op_name] = (allowed_step, credit_epoch)
            return
        for worker in self._worker_handles.values():
            worker.set_allowed_step.remote(op_name, allowed_step, credit_epoch)

    def broadcast_control_argument(
        self, target_op: str, names: list[str], step: int, values: list[Any]
    ) -> None:
        for rank, worker in self._worker_handles.items():
            worker.receive_control.remote(target_op, step, names, values)

    async def dispatch(self, request: DriverControlRequest) -> object:
        if not isinstance(request, IngestionLayoutActivationRequest):
            raise TypeError(
                "Ray worker control requires a registered DriverControlRequest"
            )
        try:
            worker = self._worker_handles[request.rank]
        except KeyError as error:
            raise ValueError(
                f"ingestion activation references unknown worker rank {request.rank}"
            ) from error
        return await worker.dispatch_control.remote(request)

    def pause_sources(self) -> None:
        for worker in self._worker_handles.values():
            worker.pause_sources.remote()

    def resume_sources(self) -> None:
        for worker in self._worker_handles.values():
            worker.resume_sources.remote()

    async def activate_execution(self) -> None:
        # Install the complete initial view in the activation RPC. Subsequent
        # advances can race with it safely because workers reject stale epochs.
        credits, self._startup_credits = self._startup_credits, None
        await asyncio.gather(
            *(
                worker.activate_execution.remote(credits)
                for worker in self._worker_handles.values()
            )
        )

    async def start_source_operators(self) -> None:
        tasks = [
            worker.start_source_operators.remote()
            for worker in self._worker_handles.values()
        ]
        if tasks:
            await asyncio.gather(*tasks)
