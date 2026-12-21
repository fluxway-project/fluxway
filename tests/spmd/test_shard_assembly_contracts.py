"""Regression tests for cross-rank assembly consensus, sparse-unique decoupling,
uneven/non-contiguous static coordinate projection, and sender/receiver bounds."""

from __future__ import annotations

import dataclasses
from unittest.mock import Mock

import numpy as np
import pytest

from fluxway.common.coherence import CoherenceInstance, CoherenceSubject
from fluxway.common.graph import (
    CompiledLogicalTensor,
    CompiledTensorTransfer,
    OperatorKey,
    OperatorPort,
    TensorTransfer,
)
from fluxway.common.tensor.backend import get_backend, use_backend
from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.common.tensor.sharding import (
    AlgebraicRouting,
    ChunkPartition,
    CyclicPartition,
    IndexedModuloPartition,
    PartitionSpec,
    ShardingSpec,
)
from fluxway.common.tensor.transport_tensor import SymmetryReceipt, TransportTensor
from fluxway.spmd_runtime.worker.assembly import (
    AssemblyRouteResolver,
    CompiledAssemblePlan,
)
from fluxway.spmd_runtime.worker.data_plane import CompiledTensorRoute
from fluxway.spmd_runtime.worker.worker import SPMDWorker as RaySPMDWorker
from fluxway.transport.communication import BaseDataDistributor
from fluxway.transport.frame import PayloadRole, TensorEntryKind
from fluxway.transport.routing import (
    RoutingSourceKind,
    SelectedRoutingSource,
    TransportRoutingMode,
    select_routing_source,
)

SPMDWorker = getattr(RaySPMDWorker, "__ray_actor_class__", RaySPMDWorker)  # type: ignore


def _layout(world: int, strategy=None):
    mesh = DeviceMesh(device_shape=(world,), axis_names=("dp",))
    return ShardingSpec(
        routing=AlgebraicRouting(
            strategy=strategy or ChunkPartition(),
            partition=PartitionSpec("dp"),
        )
    ).bind(mesh)


def _assemble_plan(mode: str, *, world: int = 1, strategy=None):
    dst_layout = _layout(world, strategy)
    dyn_layout = _layout(world, IndexedModuloPartition())
    sharding = dst_layout.spec
    transfer = CompiledTensorTransfer(
        spec=TensorTransfer(OperatorPort("output"), OperatorPort("input")),
        transfer_code=7,
        dependency_code=1,
        logical_tensor_id=7,
        source_sharding=sharding,
        target_sharding=sharding,
    )
    source_layout = dst_layout if mode == "stat_stat" else dyn_layout
    target_layout = dyn_layout if mode == "dyn_dyn" else dst_layout
    plan = CompiledAssemblePlan(
        op_name="step",
        dependency=Mock(code=1),
        transfer=transfer,
        logical_tensor=CompiledLogicalTensor(
            logical_tensor_id=7,
            producer=OperatorKey("src", "produce"),
            producer_port="output",
            producer_sharding=sharding,
            effective_sharding=sharding,
        ),
        source_spmd_id="src",
        source_layout=source_layout,
        target_layout=target_layout,
    )
    return plan, dst_layout


def _worker(rank: int, plan: CompiledAssemblePlan, producer_count: int):
    worker = SPMDWorker.__new__(SPMDWorker)
    worker.rank = rank
    worker._profiler_runtime = Mock(enabled=False)
    manager = Mock(spec=AssemblyRouteResolver)
    manager.resolve_tensor_producers.return_value = list(range(producer_count))
    worker._op_manager = manager
    worker._assemble_plan_cache = {("step", 7): plan}
    return worker


def _make_tt(
    values,
    *,
    origin_indices=None,
    routing_indices=None,
    receipt: SymmetryReceipt | None = None,
    global_shape=None,
) -> TransportTensor:
    backend = get_backend()
    arr = backend.tensor(np.asarray(values, dtype=np.float32))
    orig = (
        backend.tensor(np.asarray(origin_indices, dtype=np.int32))
        if origin_indices is not None
        else None
    )
    rout = (
        backend.tensor(np.asarray(routing_indices, dtype=np.int32))
        if routing_indices is not None
        else None
    )
    tensor = TransportTensor(
        arr,
        origin_indices=orig,
        routing_indices=rout,
        receipt=receipt,
        global_shape=global_shape,
        source_step=0,
    )
    tensor._bind_coherence_instances((CoherenceInstance(CoherenceSubject(1, 0, 1), 0),))
    return tensor


def _run_assemble(
    shards: dict,
    *,
    mode: str,
    world: int = 1,
    rank: int = 0,
    strategy=None,
    arrivals: dict | None = None,
) -> TransportTensor:
    plan, _ = _assemble_plan(mode, world=world, strategy=strategy)
    producer_count = max(len(shards), len(arrivals or {}), 1)
    worker = _worker(rank, plan, producer_count)
    return worker._assemble_tensor_sync("step", 7, 0, shards, arrivals or {})


@pytest.mark.parametrize("backend_name", ["hybrid", "jax", "torch"])
@pytest.mark.parametrize("mode", ["stat_stat", "dyn_stat", "dyn_dyn"])
def test_cross_rank_global_shape_conflict_rejected_regardless_of_arrival_order(
    backend_name: str, mode: str, optional_backend
):
    with optional_backend(backend_name):
        order_a = {
            ("src", 0): [_make_tt([[11.0]], origin_indices=[0], global_shape=(2, 1))],
            ("src", 1): [_make_tt([[22.0]], origin_indices=[1], global_shape=(4, 1))],
        }
        order_b = {
            ("src", 1): [_make_tt([[22.0]], origin_indices=[1], global_shape=(4, 1))],
            ("src", 0): [_make_tt([[11.0]], origin_indices=[0], global_shape=(2, 1))],
        }
        with pytest.raises(ValueError, match="Conflicting global_shape"):
            _run_assemble(order_a, mode=mode)
        with pytest.raises(ValueError, match="Conflicting global_shape"):
            _run_assemble(order_b, mode=mode)


@pytest.mark.parametrize("mode", ["stat_stat", "dyn_stat", "dyn_dyn"])
def test_mixed_tensor_and_routing_miss_global_shape_conflict_rejected(mode: str):
    with use_backend("hybrid"):
        arrivals = {
            ("src", 0): {
                "expected_count": 2,
                "sender_world_size": 2,
                "global_shape": (2, 1),
                "tensor_kind": TensorEntryKind.TENSOR,
                "payload_schema": (
                    {"role": PayloadRole.VALUES, "shape": (1, 1), "dtype": "float32"},
                ),
            },
            ("src", 1): {
                "expected_count": 2,
                "sender_world_size": 2,
                "global_shape": (4, 1),
                "tensor_kind": TensorEntryKind.ROUTING_MISS,
                "payload_schema": (
                    {"role": PayloadRole.VALUES, "shape": (0, 1), "dtype": "float32"},
                ),
            },
        }
        shards = {
            ("src", 0): [_make_tt([[11.0]], origin_indices=[0], global_shape=(2, 1))]
        }
        with pytest.raises(ValueError, match="Conflicting global_shape"):
            _run_assemble(shards, mode=mode, arrivals=arrivals)


def test_empty_data_shard_global_shape_conflict_rejected():
    with use_backend("hybrid"):
        shards = {
            ("src", 0): [
                _make_tt([[11.0], [22.0]], origin_indices=[0, 1], global_shape=(2, 1))
            ],
            ("src", 1): [
                _make_tt(
                    np.zeros((0, 1), dtype=np.float32),
                    origin_indices=[],
                    global_shape=(4, 1),
                )
            ],
        }
        with pytest.raises(ValueError, match="Conflicting global_shape"):
            _run_assemble(shards, mode="dyn_stat")


def test_completed_without_tensor_excluded_from_global_shape_consensus():
    with use_backend("hybrid"):
        arrivals = {
            ("src", 0): {
                "expected_count": 2,
                "sender_world_size": 2,
                "global_shape": (2, 1),
                "tensor_kind": TensorEntryKind.TENSOR,
                "payload_schema": (
                    {"role": PayloadRole.VALUES, "shape": (1, 1), "dtype": "float32"},
                ),
            },
            ("src", 1): {
                "expected_count": 2,
                "sender_world_size": 2,
                "global_shape": None,
                "tensor_kind": TensorEntryKind.COMPLETED_WITHOUT_TENSOR,
                "payload_schema": (
                    {"role": PayloadRole.VALUES, "shape": (0, 1), "dtype": "float32"},
                ),
            },
        }
        shards = {
            ("src", 0): [_make_tt([[11.0]], origin_indices=[0], global_shape=(2, 1))]
        }
        result = _run_assemble(shards, mode="dyn_dyn", arrivals=arrivals)
        assert result.global_shape == (2, 1)


def test_sparse_unique_recommendation_decouples_arrived_rows_from_global_shape():
    """Post-unique sparse IDs have unequal per-rank counts and far fewer rows
    than the global coordinate domain upper bound."""
    with use_backend("hybrid"):
        arrivals = {
            ("src", 0): {
                "expected_count": 3,
                "sender_world_size": 3,
                "global_shape": (1_000_000, 1),
                "tensor_kind": TensorEntryKind.TENSOR,
                "payload_schema": (
                    {"role": PayloadRole.VALUES, "shape": (1, 1), "dtype": "float32"},
                ),
            },
            ("src", 1): {
                "expected_count": 3,
                "sender_world_size": 3,
                "global_shape": (1_000_000, 1),
                "tensor_kind": TensorEntryKind.TENSOR,
                "payload_schema": (
                    {"role": PayloadRole.VALUES, "shape": (3, 1), "dtype": "float32"},
                ),
            },
            ("src", 2): {
                "expected_count": 3,
                "sender_world_size": 3,
                "global_shape": (1_000_000, 1),
                "tensor_kind": TensorEntryKind.ROUTING_MISS,
                "payload_schema": (
                    {"role": PayloadRole.VALUES, "shape": (0, 1), "dtype": "float32"},
                ),
            },
        }
        shards = {
            ("src", 1): [
                _make_tt(
                    [[100.0], [300.0], [500.0]],
                    origin_indices=[500, 1000, 50000],
                    global_shape=(1_000_000, 1),
                )
            ],
            ("src", 0): [
                _make_tt(
                    [[10.0]],
                    origin_indices=[7],
                    global_shape=(1_000_000, 1),
                )
            ],
        }
        assembled = _run_assemble(shards, mode="dyn_dyn", arrivals=arrivals)
        assert assembled.global_shape == (1_000_000, 1)
        assert np.asarray(assembled.flat_values).flatten().tolist() == [
            10.0,
            100.0,
            300.0,
            500.0,
        ]


def test_to_dynamic_preserves_none_global_shape_across_hops():
    """When producers emit global_shape=None, dynamic assembly must not
    fabricate per-rank local shapes that would conflict on the next hop."""
    with use_backend("hybrid"):
        hop1_r0 = _run_assemble(
            {("src", 0): [_make_tt([[1.0], [2.0]], origin_indices=[0, 1])]},
            mode="dyn_dyn",
        )
        hop1_r1 = _run_assemble(
            {("src", 0): [_make_tt([[3.0], [4.0], [5.0]], origin_indices=[2, 3, 4])]},
            mode="dyn_dyn",
        )
        assert hop1_r0.global_shape is None
        assert hop1_r1.global_shape is None

        hop2 = _run_assemble(
            {("src", 0): [hop1_r0], ("src", 1): [hop1_r1]},
            mode="dyn_dyn",
        )
        assert hop2.global_shape is None
        assert np.asarray(hop2.flat_values).flatten().tolist() == [
            1.0,
            2.0,
            3.0,
            4.0,
            5.0,
        ]


@pytest.mark.parametrize("backend_name", ["hybrid", "jax", "torch"])
@pytest.mark.parametrize(
    ("strategy", "global_n", "origins", "expected_by_rank"),
    [
        (ChunkPartition(), 5, [4, 1, 2, 0, 3], {0: [4.0, 2.0, 3.0], 1: [5.0, 1.0]}),
        (CyclicPartition(), 4, [0, 1, 2, 3], {0: [1.0, 3.0], 1: [2.0, 4.0]}),
        (CyclicPartition(), 5, [4, 1, 2, 0, 3], {0: [4.0, 3.0, 1.0], 1: [2.0, 5.0]}),
    ],
)
def test_uneven_and_cyclic_explicit_routing_e2e(
    backend_name: str,
    strategy,
    global_n: int,
    origins: list[int],
    expected_by_rank: dict,
    optional_backend,
):
    with optional_backend(backend_name):
        backend = get_backend()
        src_layout = _layout(2, IndexedModuloPartition())
        dst_layout = _layout(2, strategy)
        vals = np.arange(1, global_n + 1, dtype=np.float32).reshape(global_n, 1)
        tensor = _make_tt(vals, origin_indices=origins, global_shape=(global_n, 1))
        routing = select_routing_source(
            tensor=tensor,
            source=src_layout,
            target=dst_layout,
            mode=TransportRoutingMode.ALGEBRAIC,
        )
        distributor = BaseDataDistributor(0)
        distributor.plan_and_shard(
            tensor,
            src_layout,
            dst_layout,
            routing_source=routing,
            transfer_codes=1,
        )
        for dst_rank in (0, 1):
            group = distributor._dest_agg[dst_rank][0]
            received = {
                ("src", 0): [
                    _make_tt(
                        group.tensors[0],
                        origin_indices=group.tensors[1],
                        global_shape=(global_n, 1),
                    )
                ]
            }
            assembled = _run_assemble(
                received,
                mode="dyn_stat",
                world=2,
                rank=dst_rank,
                strategy=strategy,
            )
            got = np.asarray(backend.to_numpy(assembled.flat_values)).flatten().tolist()
            assert got == expected_by_rank[dst_rank]


def test_static_explicit_routing_indices_not_bypassed_by_identity_shortcut():
    with use_backend("hybrid"):
        layout = _layout(2, ChunkPartition())
        tensor = _make_tt(
            [[10.0], [20.0]],
            routing_indices=[0, 3],
            global_shape=(5, 1),
        )
        routing = select_routing_source(
            tensor=tensor,
            source=layout,
            target=layout,
            mode=TransportRoutingMode.ALGEBRAIC,
        )
        assert routing.kind is RoutingSourceKind.ROUTING_INDICES

        distributor = BaseDataDistributor(0)
        distributor.plan_and_shard(
            tensor, layout, layout, routing_source=routing, transfer_codes=1
        )
        assert sorted(distributor._dest_agg.keys()) == [0, 1]
        assert np.asarray(
            distributor._dest_agg[0][0].tensors[0]
        ).flatten().tolist() == [10.0]
        assert np.asarray(
            distributor._dest_agg[1][0].tensors[0]
        ).flatten().tolist() == [20.0]

        identity_route = CompiledTensorRoute(
            output_index=0,
            transfer_code=1,
            dependency_code=1,
            logical_tensor_id=1,
            target_spmd_id="dst",
            target_op="consume",
            target_port="x",
            source_spec=layout,
            target_spec=layout,
            receipt_routing=None,
            tensor_name="t",
            empty_targets=((0, 1),),
            child_slots=(0, 1),
            direct_targets=(0,),
            direct_targets_require_source_layout=True,
        )
        assert identity_route.effective_direct_targets(routing) is None
        source_layout_routing = SelectedRoutingSource(
            RoutingSourceKind.SOURCE_LAYOUT, None, 2
        )
        assert identity_route.effective_direct_targets(source_layout_routing) == (0,)

        whole_unit_route = dataclasses.replace(
            identity_route, direct_targets_require_source_layout=False
        )
        assert whole_unit_route.effective_direct_targets(routing) == (0,)


@pytest.mark.parametrize("strategy", [ChunkPartition(), CyclicPartition()])
@pytest.mark.parametrize("bad_indices", [[0, 4], [-1, 0]])
def test_out_of_bounds_global_coordinates_rejected_on_sender_and_receiver(
    strategy, bad_indices: list[int]
):
    with use_backend("hybrid"):
        src_layout = _layout(2, IndexedModuloPartition())
        dst_layout = _layout(2, strategy)
        tensor = _make_tt(
            [[1.0], [2.0]], origin_indices=bad_indices, global_shape=(4, 1)
        )
        routing = select_routing_source(
            tensor=tensor,
            source=src_layout,
            target=dst_layout,
            mode=TransportRoutingMode.ALGEBRAIC,
        )
        distributor = BaseDataDistributor(0)
        with pytest.raises(ValueError, match="out of global bounds"):
            distributor.plan_and_shard(
                tensor, src_layout, dst_layout, routing_source=routing, transfer_codes=1
            )

        with pytest.raises(ValueError, match="out of bounds"):
            _run_assemble(
                {("src", 0): [tensor]},
                mode="dyn_stat",
                world=2,
                rank=0,
                strategy=strategy,
            )


def test_duplicate_destination_slots_rejected_even_within_capacity():
    with use_backend("hybrid"):
        shards = {
            ("src", 0): [_make_tt([[11.0]], origin_indices=[0], global_shape=(2, 1))],
            ("src", 1): [_make_tt([[22.0]], origin_indices=[0], global_shape=(2, 1))],
        }
        with pytest.raises(ValueError, match="Duplicate destination slots"):
            _run_assemble(shards, mode="dyn_stat", world=1)


def test_cyclic_get_shard_bounds_rejects_coarse_interval_and_chunk_intersects_exact():
    with use_backend("hybrid"):
        cyclic_layout = _layout(2, CyclicPartition())
        with pytest.raises(ValueError, match="contiguous index interval"):
            cyclic_layout.get_shard_bounds(0, 0, (4, 1))

        chunk = ChunkPartition()
        # global_dim=5, src_world=4 -> src chunks [0,2), [2,4), [4,5), [5,5)
        # dst_world=2 -> dst chunks [0,3), [3,5)
        assert chunk.intersects(1, 4, 1, 2, 5, chunk) is True
        assert chunk.intersects(3, 4, 1, 2, 5, chunk) is False

        assert _layout(3, ChunkPartition()).get_shard_shape(2, (10**9, 128)) == (
            333_333_332,
            128,
        )
        assert _layout(3, CyclicPartition()).get_shard_shape(0, (10**9, 128)) == (
            333_333_334,
            128,
        )


@pytest.mark.parametrize("strategy", [ChunkPartition(), CyclicPartition()])
def test_projection_retains_wide_indices_and_rejects_fractional_coordinates(strategy):
    with use_backend("hybrid"):
        layout = _layout(2, strategy)
        coordinate = 2**32 + 2
        shape = (2 * coordinate + 2,)
        projection = layout.project_global_to_local(0, 0, np.array([coordinate]), shape)
        expected = (
            coordinate if isinstance(strategy, ChunkPartition) else coordinate // 2
        )
        assert projection.local_slots.tolist() == [expected]
        with pytest.raises(TypeError, match="integer dtype"):
            layout.project_global_to_local(0, 0, np.array([0.5]), shape)


@pytest.mark.parametrize("direct", [True, False])
def test_host_payload_planning_on_cuda_worker(monkeypatch, direct):
    from fluxway.rpc.transports.ray.plasma import RayPlasmaDataPlane

    with use_backend("hybrid"):
        backend = get_backend()
        target = _layout(2)
        source = target if direct else _layout(2, IndexedModuloPartition())
        tt = _make_tt([[11], [22]], origin_indices=[0, 1], global_shape=(4, 1))
        routing = select_routing_source(
            tensor=tt, source=source, target=target, mode=TransportRoutingMode.ALGEBRAIC
        )
        monkeypatch.setattr(backend, "_default_device", "cuda")
        dist = BaseDataDistributor(
            0, preserve_host_payloads=RayPlasmaDataPlane.preserve_host_payloads
        )
        dist.plan_and_shard(
            tt,
            source,
            target,
            routing_source=routing,
            direct_targets=(0,) if direct else None,
            transfer_codes=1,
        )
        assert backend.default_device == "cuda"
        values, indices = dist._dest_agg[0][0].tensors
        np.testing.assert_array_equal(values, [[11], [22]])
        np.testing.assert_array_equal(indices, [0, 1])


def test_normalize_and_cat_shards_rejects_ndim_mismatch_and_lossy_float_to_int():
    from fluxway.spmd_runtime.worker.assembly import (
        fused_sorted_gather_to_dynamic,
        normalize_and_cat_shards,
    )

    with use_backend("hybrid"):
        with pytest.raises(ValueError, match="mismatched ndim"):
            normalize_and_cat_shards(
                [np.ones((2, 3), dtype=np.float32), np.ones((2,), dtype=np.float32)]
            )
        with pytest.raises(ValueError, match="lossy float-to-int"):
            normalize_and_cat_shards(
                [np.ones((2, 2), dtype=np.int32), np.ones((2, 2), dtype=np.float32)]
            )
        s0 = TransportTensor(
            np.ones((2, 3), dtype=np.float32),
            origin_indices=np.array([2, 0], dtype=np.int64),
            receipt=SymmetryReceipt(2, 0),
        )
        s1 = TransportTensor(
            np.ones((2, 3), dtype=np.float32),
            origin_indices=np.array([3, 1], dtype=np.int64),
            receipt=None,
        )
        with pytest.raises(ValueError, match="Partial SymmetryReceipt"):
            fused_sorted_gather_to_dynamic(
                filtered_shards=[s0, s1],
                merged_origin_indices=np.array([2, 0, 3, 1], dtype=np.int64),
                global_shape=(4, 3),
                op_name="op",
                transfer_code=1,
                logical_tensor_id=1,
                step=0,
                backend=get_backend(),
            )


def test_static_canonical_extent_mismatch_fails_fast_instead_of_index_error():
    with use_backend("hybrid"):
        src_layout = _layout(6, ChunkPartition())
        dst_layout = _layout(2, ChunkPartition())
        # Rank 4 canonical extent for global_dim=112 is 19, not 18.
        tt = _make_tt(np.zeros((18, 4), dtype=np.float32), global_shape=(112, 4))
        routing = select_routing_source(
            tensor=tt,
            source=src_layout,
            target=dst_layout,
            mode=TransportRoutingMode.ALGEBRAIC,
        )
        dist = BaseDataDistributor(4)
        with pytest.raises(ValueError, match="disagrees with canonical source shard"):
            dist.plan_and_shard(
                tt, src_layout, dst_layout, routing_source=routing, transfer_codes=1
            )


def test_dynamic_static_barrier_and_routing_miss_preservation_on_dynamic_sink():
    import asyncio
    from fluxway.spmd_runtime.worker.mailbox.mailbox import WorkerMailbox
    from fluxway.spmd_runtime.worker.assembly import (
        IndexedScatterSink,
        TargetBufferAssembler,
    )
    from fluxway.transport.frame import (
        FrameFlag,
        TransportFrameBuilder,
    )

    async def _run() -> None:
        with use_backend("hybrid"):
            # 1. Dynamic static barrier binds on first frame and rejects later mismatch.
            mailbox = WorkerMailbox()
            mailbox.declare_step(
                "op",
                0,
                {1: 3},
                [],
                dynamic_expected_transfers={1: 6},
            )
            b0 = TransportFrameBuilder(
                step=0,
                sender_spmd_index=0,
                sender_rank=0,
                sender_world_size=6,
                flags=FrameFlag.TENSOR_TRANSFER,
            )
            e0 = b0.add_tensor_transfer_entry(
                transfer_code=1,
                layout_state=0,
                tensor_kind=TensorEntryKind.TENSOR,
                expected_count=4,
                coherence_epoch=0,
                global_shape=(112, 2),
            )
            b0.add_payload(
                e0, PayloadRole.VALUES, np.zeros((1, 2), dtype=np.float32), 1
            )
            await mailbox.deposit_transport_frame("op", "src", b0.build())

            b1_bad = TransportFrameBuilder(
                step=0,
                sender_spmd_index=0,
                sender_rank=1,
                sender_world_size=6,
                flags=FrameFlag.TENSOR_TRANSFER,
            )
            e1 = b1_bad.add_tensor_transfer_entry(
                transfer_code=1,
                layout_state=0,
                tensor_kind=TensorEntryKind.TENSOR,
                expected_count=3,
                coherence_epoch=0,
                global_shape=(112, 2),
            )
            b1_bad.add_payload(
                e1, PayloadRole.VALUES, np.zeros((1, 2), dtype=np.float32), 1
            )
            with pytest.raises(ValueError, match="expected count mismatch"):
                await mailbox.deposit_transport_frame("op", "src", b1_bad.build())

            # 2. IndexedScatterSink survives interleaved ROUTING_MISS.
            plan, dst_layout = _assemble_plan("dyn_stat", world=2)
            op_mgr = Mock(spec=AssemblyRouteResolver)
            op_mgr.get_transfer_target_op = Mock(return_value="step")
            op_mgr.resolve_tensor_producers.return_value = [0, 1]
            coord = TargetBufferAssembler(
                worker_rank=0,
                device_str="cpu",
                backend_name="hybrid",
                op_manager=op_mgr,
                spmd_id_by_code={0: "src"},
                compile_plan_fn=lambda _op, _tc: plan,
            )
            dyn_mailbox = WorkerMailbox()
            dyn_mailbox.set_placement_coordinator(coord)
            dyn_mailbox.declare_step("step", 0, {7: 2}, [])

            f_data = TransportFrameBuilder(
                step=0,
                sender_spmd_index=0,
                sender_rank=0,
                sender_world_size=2,
                flags=FrameFlag.TENSOR_TRANSFER,
            )
            ed = f_data.add_tensor_transfer_entry(
                transfer_code=7,
                layout_state=2,
                tensor_kind=TensorEntryKind.TENSOR,
                expected_count=2,
                coherence_epoch=0,
                global_shape=(4, 1),
            )
            f_data.add_payload(
                ed, PayloadRole.VALUES, np.array([[9.0]], dtype=np.float32), 1
            )
            f_data.add_payload(ed, PayloadRole.ORIGIN, np.array([1], dtype=np.int32), 1)
            await dyn_mailbox.deposit_transport_frame("step", "src", f_data.build())
            assert isinstance(coord.peek_sink("step", 7, 0), IndexedScatterSink)

            f_miss = TransportFrameBuilder(
                step=0,
                sender_spmd_index=0,
                sender_rank=1,
                sender_world_size=2,
                flags=FrameFlag.TENSOR_TRANSFER,
            )
            em = f_miss.add_tensor_transfer_entry(
                transfer_code=7,
                layout_state=2,
                tensor_kind=TensorEntryKind.ROUTING_MISS,
                expected_count=2,
                coherence_epoch=0,
                global_shape=(4, 1),
            )
            f_miss.add_payload(
                em, PayloadRole.VALUES, np.zeros((0, 1), dtype=np.float32), 0
            )
            f_miss.add_payload(
                em, PayloadRole.ORIGIN, np.zeros((0,), dtype=np.int32), 0
            )
            await dyn_mailbox.deposit_transport_frame("step", "src", f_miss.build())
            sink = coord.take_sink("step", 7, 0)
            assert isinstance(sink, IndexedScatterSink)
            out = sink.finalize(backend=get_backend(), consensus_global_shape=(4, 1))
            assert out.flat_values.tolist() == [[0.0], [9.0]]

            # 3. Incomplete static slot coverage raises ValueError when required.
            incomplete = IndexedScatterSink(
                op_name="step",
                transfer_code=7,
                logical_tensor_id=7,
                step=1,
                consumer_rank=0,
                target_layout=dst_layout,
                device_str="cpu",
                backend_name="hybrid",
            )
            incomplete.scatter_shard(
                values=np.array([[1.0]], dtype=np.float32),
                global_indices=np.array([0], dtype=np.int32),
                global_shape=(4, 1),
                receipt=SymmetryReceipt(2, 0),
            )
            with pytest.raises(ValueError, match="Incomplete static slot coverage"):
                incomplete.finalize(
                    backend=get_backend(),
                    consensus_global_shape=(4, 1),
                    require_complete_coverage=True,
                )

    asyncio.run(_run())


def test_e2e_6_to_2_canonical_and_unequal_origin_roundtrip_ray():
    import asyncio
    from typing import Any, cast
    import ray
    import fluxway as fw

    started_here = not ray.is_initialized()
    if started_here:
        ray.init(ignore_reinit_error=True, num_cpus=12)

    @ray.remote
    class _Recorder:
        def __init__(self) -> None:
            self.data: dict[str, dict[int, tuple[tuple[int, ...], list[float]]]] = {}

        def put(
            self, tag: str, rank: int, shape: tuple[int, ...], vals: list[float]
        ) -> None:
            self.data.setdefault(tag, {})[rank] = (shape, vals)

        def get(self) -> dict[str, dict[int, tuple[tuple[int, ...], list[float]]]]:
            return self.data

    async def _run_all() -> None:
        recipe = fw.PlacementRecipe(
            recipe_id="test_unequal", constraints=(), objective=fw.AFFINITY_FIRST
        )

        # Case A: Canonical 6 -> 2 ChunkPartition with non-divisible global_shape=(112, 2)
        rec_a = cast(Any, _Recorder).remote()

        class _CanonProd:
            rank: int

            def emit(self):
                sizes = [19, 19, 19, 19, 19, 17]
                starts = [0, 19, 38, 57, 76, 95]
                st, sz = starts[self.rank], sizes[self.rank]
                arr = np.arange(st * 2, (st + sz) * 2, dtype=np.float32).reshape(sz, 2)
                return {"x": fw.TransportTensor(arr, global_shape=(112, 2))}

        class _CanonCons:
            rank: int

            def __init__(self, rec):
                self._rec = rec

            def consume(self, x: fw.TransportTensor):
                self._rec.put.remote(
                    "c",
                    self.rank,
                    tuple(x.flat_values.shape),
                    np.asarray(x.flat_values)[:, 0].tolist(),
                )

        ba = fw.GraphBuilder()
        spec = {"x": fw.ShardingSpec.chunk(fw.P("data"))}
        ba.add_node(
            "p",
            fw.bind_spmd(
                _CanonProd,
                resource_profile=fw.ResourceProfile(base={"CPU": 1}),
                mesh_axis_names=("data",),
                mesh_axis_shapes=(6,),
                emit={"output_sharding": spec, "is_source": True},
            ),
        )
        ba.add_node(
            "c",
            fw.bind_spmd(
                _CanonCons,
                resource_profile=fw.ResourceProfile(base={"CPU": 1}),
                mesh_axis_names=("data",),
                mesh_axis_shapes=(2,),
                consume={"input_sharding": spec, "data_argument": ["x"]},
            ),
            rec=rec_a,
        )
        ba.add_func_edge("p", "emit", "c", "consume", tensor_map={"x": "x"})
        exa = await fw.start(
            ba.build("test_6to2_canonical_112"),
            placement_recipe=recipe,
            async_step_config=fw.AsyncStepConfig(max_steps=1),
            transport_config={"*": "ray"},
        )
        try:
            await exa.wait()
        finally:
            await exa.cancel()

        res_a = ray.get(rec_a.get.remote())["c"]
        assert res_a[0][0] == (56, 2)
        assert res_a[1][0] == (56, 2)
        assert res_a[0][1] == [float(i * 2) for i in range(0, 56)]
        assert res_a[1][1] == [float(i * 2) for i in range(56, 112)]

        # Case B: Unequal balanced 19/19/19/19/18/18 (total=112) 6 -> 2 -> 6 round-trip
        rec_b = cast(Any, _Recorder).remote()

        class _Student:
            rank: int

            def __init__(self, rec):
                self._rec = rec

            def read(self):
                sizes = [19, 19, 19, 19, 18, 18]
                starts = [0, 19, 38, 57, 76, 94]
                st, sz = starts[self.rank], sizes[self.rank]
                arr = np.arange(st * 2, (st + sz) * 2, dtype=np.float32).reshape(sz, 2)
                return {
                    "frames": fw.TransportTensor(
                        arr,
                        global_shape=(112, 2),
                        origin_indices=fw.ContinuousIndex.chunk(st, sz),
                    )
                }

            def finish(self, latent: fw.TransportTensor):
                self._rec.put.remote(
                    "student",
                    self.rank,
                    tuple(latent.flat_values.shape),
                    np.asarray(latent.flat_values)[:, 0].tolist(),
                )

        class _Codec:
            rank: int

            def __init__(self, rec):
                self._rec = rec

            def encode(self, frames: fw.TransportTensor):
                vals = np.asarray(frames.flat_values)
                self._rec.put.remote(
                    "codec", self.rank, tuple(vals.shape), vals[:, 0].tolist()
                )
                return {
                    "latent": fw.TransportTensor(vals * 10.0, global_shape=(112, 2))
                }

        bb = fw.GraphBuilder()
        bb.add_node(
            "student",
            fw.bind_spmd(
                _Student,
                resource_profile=fw.ResourceProfile(base={"CPU": 1}),
                mesh_axis_names=("data",),
                mesh_axis_shapes=(6,),
                read={
                    "output_sharding": {"frames": fw.ShardingSpec.chunk(fw.P("data"))},
                    "is_source": True,
                },
                finish={
                    "input_sharding": {"latent": fw.ShardingSpec.chunk(fw.P("data"))},
                    "data_argument": ["latent"],
                },
            ),
            rec=rec_b,
        )
        bb.add_node(
            "codec",
            fw.bind_spmd(
                _Codec,
                resource_profile=fw.ResourceProfile(base={"CPU": 1}),
                mesh_axis_names=("data",),
                mesh_axis_shapes=(2,),
                encode={
                    "input_sharding": {"frames": fw.ShardingSpec.chunk(fw.P("data"))},
                    "output_sharding": {
                        "latent": fw.ShardingSpec.follow("encode.frames")
                    },
                    "data_argument": ["frames"],
                },
            ),
            rec=rec_b,
        )
        bb.add_func_edge(
            "student", "read", "codec", "encode", tensor_map={"frames": "frames"}
        )
        bb.add_func_edge(
            "codec", "encode", "student", "finish", tensor_map={"latent": "latent"}
        )
        exb = await fw.start(
            bb.build("test_6to2to6_unequal_19_18"),
            placement_recipe=recipe,
            async_step_config=fw.AsyncStepConfig(max_steps=1),
            transport_config={"*": "ray"},
        )
        try:
            await exb.wait()
        finally:
            await exb.cancel()

        res_b = ray.get(rec_b.get.remote())
        assert res_b["codec"][0][0] == (56, 2)
        assert res_b["codec"][1][0] == (56, 2)
        assert res_b["codec"][0][1] == [float(i * 2) for i in range(0, 56)]
        assert res_b["codec"][1][1] == [float(i * 2) for i in range(56, 112)]
        expected_slices = [
            (0, 19),
            (19, 38),
            (38, 57),
            (57, 76),
            (76, 94),
            (94, 112),
        ]
        for rank, (st, end) in enumerate(expected_slices):
            assert res_b["student"][rank][0] == (end - st, 2)
            assert res_b["student"][rank][1] == [float(i * 20) for i in range(st, end)]

    try:
        asyncio.run(_run_all())
    finally:
        if started_here:
            ray.shutdown()
