from __future__ import annotations

import asyncio
import gc
import threading
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock
import weakref

import numpy as np
import pytest
import ray

from fluxway.common.coherence import (
    CoherenceAction,
    CoherenceInstance,
    CoherenceSubject,
)
from fluxway.common.graph import (
    CompiledDependency,
    CompiledLogicalTensor,
    DependencySpec,
    CompiledTensorTransfer,
    OperatorKey,
    OperatorPort,
    TensorTransfer,
)
from fluxway.common.tensor.backend import get_backend
from fluxway.common.tensor.sharding import DeviceMesh, P, PhysicalLayout, ShardingSpec
from fluxway.common.tensor.transport_tensor import SymmetryReceipt, TransportTensor
from fluxway.rpc.contracts import (
    TransportFrameEnvelope,
    WorkerTransportContext,
)
from fluxway.rpc.transports.axon import (
    AxonDirectBufferMemoryPolicy,
    AxonServerEndpoint,
    AxonTransportConfig,
    decode_batch_from_axon_raw,
    encode_batch_for_axon_raw,
    pack_heterogeneous_batch,
)
from fluxway.rpc.transports.ray.plasma import RayObjectRefSegment
from fluxway.rpc.transports.ray.rdt import codec as ray_rdt_codec
from fluxway.rpc.transports.ray.resolver import DEFAULT_EXTERNAL_SEGMENT_RESOLVER
from fluxway.spmd_runtime.worker import assembly as assembly_mod
from fluxway.spmd_runtime.worker.assembly import (
    CompiledAssemblePlan,
    ContiguousSliceSink,
    IndexedScatterSink,
    TargetBufferAssembler,
    assemble_tensor_sync,
    buffer_data_ptr,
    compile_assemble_plan,
)
from fluxway.spmd_runtime.worker.operator_manager.operator_manager import (
    ResolvedDependencyRoute,
)
from fluxway.spmd_runtime.worker.mailbox.mailbox import WorkerMailbox
from fluxway.transport.coherence import (
    LAYOUT_FLAG_NON_CANONICAL_PLACEMENT,
    entry_layout_state,
)
from fluxway.transport.communication import AsyncDataDistributor
from fluxway.transport.frame import (
    ENTRY_STATE_FLAGS,
    PayloadRole,
    TensorEntryKind,
    TransportFrameBuilder,
)


@pytest.fixture(params=["hybrid", "torch", "jax"])
def backend_name(request, optional_backend):
    with optional_backend(request.param):
        yield request.param


class _StubOpManager:
    def __init__(
        self,
        *,
        op_name: str,
        transfer_code: int,
        source_spmd_id: str,
        source_layout: PhysicalLayout,
        target_layout: PhysicalLayout,
        producers: list[int],
    ) -> None:
        self._op_name = op_name
        self._transfer_code = transfer_code
        self._source_layout = source_layout
        self._target_layout = target_layout
        self._producers = producers
        logical_tensor = CompiledLogicalTensor(
            logical_tensor_id=2001,
            producer=OperatorKey(source_spmd_id, "produce"),
            producer_port="out",
            producer_sharding=source_layout.spec,
            effective_sharding=source_layout.spec,
        )
        transfer = CompiledTensorTransfer(
            spec=TensorTransfer(OperatorPort("out"), OperatorPort("x")),
            transfer_code=transfer_code,
            dependency_code=1,
            logical_tensor_id=2001,
            source_sharding=source_layout.spec,
            target_sharding=target_layout.spec,
        )
        dependency = Mock(
            spec_set=CompiledDependency,
            code=transfer.dependency_code,
            transfers=(transfer,),
        )
        dependency.spec = DependencySpec(
            source=logical_tensor.producer,
            target=OperatorKey("consumer", op_name),
            transfers=(transfer.spec,),
        )
        self._route = ResolvedDependencyRoute(
            dependency=dependency,
            transfer=transfer,
            logical_tensor=logical_tensor,
            peer_is_source=True,
        )

    def get_transfer_target_op(self, transfer_code: int) -> str:
        if transfer_code != self._transfer_code:
            raise KeyError(transfer_code)
        return self._op_name

    def get_predecessor_route(
        self, op_name: str, transfer_code: int
    ) -> ResolvedDependencyRoute:
        if self.get_transfer_target_op(transfer_code) != op_name:
            raise KeyError(op_name)
        return self._route

    def get_transfer_source_layout(
        self, op_name: str, transfer_code: int
    ) -> PhysicalLayout:
        del op_name, transfer_code
        return self._source_layout

    def get_transfer_target_layout(
        self, op_name: str, transfer_code: int
    ) -> PhysicalLayout:
        del op_name, transfer_code
        return self._target_layout

    def resolve_tensor_producers(
        self,
        op_name: str,
        transfer_code: int,
        current_rank: int,
        step: int = 0,
        *,
        global_shape: tuple[int, ...] | None = None,
    ) -> list[int]:
        del op_name, transfer_code, current_rank, step, global_shape
        return list(self._producers)


def _make_plan(op_mgr: _StubOpManager) -> CompiledAssemblePlan:
    return compile_assemble_plan(
        op_manager=op_mgr, op_name=op_mgr._op_name, transfer_code=op_mgr._transfer_code
    )


def _build_tensor_envelope(
    *,
    step: int,
    sender_spmd_index: int,
    sender_rank: int,
    sender_world_size: int,
    transfer_code: int,
    expected_count: int,
    values: np.ndarray,
    global_shape: tuple[int, ...] | None,
    origin: np.ndarray | None = None,
    extra_layout_flags: int = 0,
) -> TransportFrameEnvelope:
    builder = TransportFrameBuilder(
        step=step,
        sender_spmd_index=sender_spmd_index,
        sender_rank=sender_rank,
        sender_world_size=sender_world_size,
    )
    layout_state = extra_layout_flags | (2 if origin is not None else 0)
    entry_idx = builder.add_tensor_transfer_entry(
        transfer_code=transfer_code,
        layout_state=layout_state,
        tensor_kind=TensorEntryKind.TENSOR,
        expected_count=expected_count,
        coherence_epoch=step,
        coherence_action=CoherenceAction.READ_REQUEST,
        global_shape=global_shape,
    )
    builder.add_payload(entry_idx, PayloadRole.VALUES, values, int(values.shape[0]))
    if origin is not None:
        builder.add_payload(entry_idx, PayloadRole.ORIGIN, origin, int(origin.shape[0]))
    frame = builder.build()
    return TransportFrameEnvelope(
        header=frame.header,
        payload_segments=frame.payload_segments,
    )


def _static_pair_4_to_2() -> tuple[PhysicalLayout, PhysicalLayout]:
    src_mesh = DeviceMesh(("dp",), (4,), [0, 1, 2, 3])
    dst_mesh = DeviceMesh(("dp",), (2,), [0, 1])
    return (
        ShardingSpec.chunk(P("dp")).bind(src_mesh),
        ShardingSpec.chunk(P("dp")).bind(dst_mesh),
    )


def test_path_a_axon_rndv_zero_copy_direct_placement(backend_name: str) -> None:
    src_layout, dst_layout = _static_pair_4_to_2()
    op_mgr = _StubOpManager(
        op_name="dense_op",
        transfer_code=77,
        source_spmd_id="SrcSPMD",
        source_layout=src_layout,
        target_layout=dst_layout,
        producers=[0, 1],
    )
    plan = _make_plan(op_mgr)
    mailbox = WorkerMailbox()
    coordinator = TargetBufferAssembler(
        worker_rank=0,
        device_str="cpu",
        backend_name=backend_name,
        op_manager=op_mgr,
        spmd_id_by_code={1: "SrcSPMD"},
        compile_plan_fn=lambda _op, _tc: plan,
        is_periodic_op_fn=mailbox.is_periodic_op,
    )
    mailbox.set_placement_coordinator(coordinator)
    mailbox.declare_step("dense_op", 0, {77: 2}, [])

    worker_ctx = WorkerTransportContext(
        spmd_id="DstSPMD",
        rank=0,
        local_rank=0,
        tensor_device="cpu",
        backend_name=backend_name,
        placement_provider=coordinator,
    )
    policy = AxonDirectBufferMemoryPolicy(worker_ctx)

    s0 = np.arange(12, dtype=np.float32).reshape(3, 4)
    s1 = (np.arange(8, dtype=np.float32) + 100.0).reshape(2, 4)

    async def _run() -> None:
        for rank, src_arr in ((0, s0), (1, s1)):
            env = _build_tensor_envelope(
                step=0,
                sender_spmd_index=1,
                sender_rank=rank,
                sender_world_size=4,
                transfer_code=77,
                expected_count=2,
                values=src_arr,
                global_shape=(10, 4),
            )
            packed = pack_heterogeneous_batch(
                (env,), expected_device_class=worker_ctx.payload_device_class
            )
            raw_params = encode_batch_for_axon_raw((env,), packed, sender_spmd_index=1)
            metas = [SimpleNamespace(shape=src_arr.shape, dtype=src_arr.dtype)]
            rdma_dst_bufs = policy(raw_params, metas)
            assert len(rdma_dst_bufs) == 1 and rdma_dst_bufs[0] is not None
            if hasattr(rdma_dst_bufs[0], "copy_"):
                import torch

                rdma_dst_bufs[0].copy_(torch.from_numpy(src_arr))
            else:
                np.copyto(rdma_dst_bufs[0], src_arr)
            _, decoded = decode_batch_from_axon_raw(*raw_params, rdma_dst_bufs)
            frame = decoded[0].header.to_frame(decoded[0].payload_segments)
            await mailbox.deposit_transport_frame("dense_op", "SrcSPMD", frame)

        sink = coordinator.peek_sink("dense_op", 77, 0)
        assert isinstance(sink, ContiguousSliceSink)
        assert sink.zero_copy_hits == 2
        assert sink.direct_copy_hits == 0
        target_ptr = buffer_data_ptr(sink.target_buffer)

        _, shards, arrivals = await mailbox.get_tensor_shard_views_and_arrivals(
            "dense_op", 77, 0
        )
        assert shards == {}
        assert await mailbox.get_tensor_shard_count("dense_op", 77, 0) == 2

        assembled = assemble_tensor_sync(
            op_name="dense_op",
            transfer_code=77,
            step=0,
            worker_rank=0,
            shards=shards,
            arrivals=arrivals,
            assemble_plan=plan,
            op_manager=op_mgr,
            placement_sink=coordinator.take_sink("dense_op", 77, 0),
        )
        np.testing.assert_array_equal(
            get_backend().to_numpy(assembled.flat_values),
            np.concatenate([s0, s1], axis=0),
        )
        assert assembled.receipt is not None
        np.testing.assert_array_equal(
            get_backend().to_numpy(assembled.receipt.sender_rank_tags),
            np.array([0, 0, 0, 1, 1], dtype=np.int32),
        )
        if backend_name in ("hybrid", "torch"):
            assert buffer_data_ptr(assembled.flat_values) == target_ptr
        await mailbox.clear_step("dense_op", 0)
        assert coordinator.active_sink_count == 0

    asyncio.run(_run())


def test_path_a_rdt_nixl_target_buffers_and_cuda_ipc_isolation(
    backend_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    src_layout, dst_layout = _static_pair_4_to_2()
    op_mgr = _StubOpManager(
        op_name="rdt_op",
        transfer_code=88,
        source_spmd_id="SrcSPMD",
        source_layout=src_layout,
        target_layout=dst_layout,
        producers=[0, 1],
    )
    plan = _make_plan(op_mgr)
    mailbox = WorkerMailbox()
    coordinator = TargetBufferAssembler(
        worker_rank=0,
        device_str="cpu",
        backend_name=backend_name,
        op_manager=op_mgr,
        spmd_id_by_code={1: "SrcSPMD"},
        compile_plan_fn=lambda _op, _tc: plan,
        is_periodic_op_fn=mailbox.is_periodic_op,
    )
    mailbox.set_placement_coordinator(coordinator)

    s0 = np.arange(12, dtype=np.float32).reshape(3, 4)
    s1 = (np.arange(8, dtype=np.float32) + 200.0).reshape(2, 4)
    orig_fw = {"hybrid": "numpy", "torch": "torch", "jax": "jax"}[backend_name]

    weak_targets: dict[object, list[weakref.ref]] = {}
    set_target_calls: list[object] = []

    def _mock_set_target(ref, target_buffers):
        set_target_calls.append(ref)
        weak_targets[ref] = [weakref.ref(t) for t in target_buffers]

    monkeypatch.setattr(ray_rdt_codec, "_set_rdt_target_for_ref", _mock_set_target)

    async def _run() -> None:
        # NIXL (supports_direct_target_buffers=True): 0-copy direct write with strong pinning
        mailbox.declare_step("rdt_op", 0, {88: 2}, [])
        for rank, arr in ((0, s0), (1, s1)):
            raw_env = _build_tensor_envelope(
                step=0,
                sender_spmd_index=1,
                sender_rank=rank,
                sender_world_size=4,
                transfer_code=88,
                expected_count=2,
                values=arr,
                global_shape=(10, 4),
            )
            rdt_slice = ray_rdt_codec.RayRdtSegmentSlice(
                object_ref=Mock(spec=ray.ObjectRef),
                tensor_index=0,
                origin_framework=orig_fw,
                dtype_name="float32",
                shape=arr.shape,
                batch_size=1,
                supports_direct_target_buffers=True,
            )
            rdt_env = TransportFrameEnvelope(
                header=raw_env.header, payload_segments=(rdt_slice,)
            )

            def _mock_batch_get(refs, _arr=arr):
                out = []
                for ref in refs:
                    gc.collect()
                    target_tensor = weak_targets[ref][0]()
                    assert target_tensor is not None
                    target_tensor.copy_(torch.from_numpy(_arr))
                    out.append([target_tensor])
                return out

            resolved = await DEFAULT_EXTERNAL_SEGMENT_RESOLVER.resolve(
                (rdt_env,),
                batch_get=_mock_batch_get,
                placement_provider=coordinator,
            )
            frame = resolved[0].header.to_frame(resolved[0].payload_segments)
            await mailbox.deposit_transport_frame("rdt_op", "SrcSPMD", frame)

        assert len(set_target_calls) == 2
        sink = coordinator.peek_sink("rdt_op", 88, 0)
        assert isinstance(sink, ContiguousSliceSink)
        assert sink.zero_copy_hits == 2
        assert sink.direct_copy_hits == 0

        _, shards, arrivals = await mailbox.get_tensor_shard_views_and_arrivals(
            "rdt_op", 88, 0
        )
        assembled = assemble_tensor_sync(
            op_name="rdt_op",
            transfer_code=88,
            step=0,
            worker_rank=0,
            shards=shards,
            arrivals=arrivals,
            assemble_plan=plan,
            op_manager=op_mgr,
            placement_sink=coordinator.take_sink("rdt_op", 88, 0),
        )
        np.testing.assert_array_equal(
            get_backend().to_numpy(assembled.flat_values),
            np.concatenate([s0, s1], axis=0),
        )

        # CUDA_IPC (supports_direct_target_buffers=False): must NOT call set_target_for_ref
        set_target_calls.clear()
        mailbox.declare_step("rdt_op", 1, {88: 2}, [])
        for rank, arr in ((0, s0), (1, s1)):
            raw_env = _build_tensor_envelope(
                step=1,
                sender_spmd_index=1,
                sender_rank=rank,
                sender_world_size=4,
                transfer_code=88,
                expected_count=2,
                values=arr,
                global_shape=(10, 4),
            )
            ipc_slice = ray_rdt_codec.RayRdtSegmentSlice(
                object_ref=Mock(spec=ray.ObjectRef),
                tensor_index=0,
                origin_framework=orig_fw,
                dtype_name="float32",
                shape=arr.shape,
                batch_size=1,
                supports_direct_target_buffers=False,
            )
            ipc_env = TransportFrameEnvelope(
                header=raw_env.header, payload_segments=(ipc_slice,)
            )
            resolved = await DEFAULT_EXTERNAL_SEGMENT_RESOLVER.resolve(
                (ipc_env,),
                batch_get=lambda refs, _arr=arr: [
                    [torch.from_numpy(_arr.copy())] for _ in refs
                ],
                placement_provider=coordinator,
            )
            frame = resolved[0].header.to_frame(resolved[0].payload_segments)
            await mailbox.deposit_transport_frame("rdt_op", "SrcSPMD", frame)

        assert len(set_target_calls) == 0
        ipc_sink = coordinator.peek_sink("rdt_op", 88, 1)
        assert isinstance(ipc_sink, ContiguousSliceSink)
        assert ipc_sink.direct_copy_hits == 2
        _, shards, arrivals = await mailbox.get_tensor_shard_views_and_arrivals(
            "rdt_op", 88, 1
        )
        assembled_ipc = assemble_tensor_sync(
            op_name="rdt_op",
            transfer_code=88,
            step=1,
            worker_rank=0,
            shards=shards,
            arrivals=arrivals,
            assemble_plan=plan,
            op_manager=op_mgr,
            placement_sink=coordinator.take_sink("rdt_op", 88, 1),
        )
        np.testing.assert_array_equal(
            get_backend().to_numpy(assembled_ipc.flat_values),
            np.concatenate([s0, s1], axis=0),
        )

    asyncio.run(_run())


def test_plasma_native_await_immediate_gc_and_single_sender_zero_copy(
    backend_name: str,
) -> None:
    src_layout, dst_layout = _static_pair_4_to_2()

    async def _run() -> None:
        main_tid = threading.get_ident()
        awaited_tids: list[int] = []

        class _AwaitablePlasmaRef:
            def __init__(self, payload: np.ndarray) -> None:
                self._payload = payload

            def __await__(self):
                async def _coro():
                    awaited_tids.append(threading.get_ident())
                    return self._payload.view(np.uint8).ravel()

                return _coro().__await__()

        src_arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        src_arr.setflags(write=False)
        env = _build_tensor_envelope(
            step=0,
            sender_spmd_index=1,
            sender_rank=0,
            sender_world_size=4,
            transfer_code=99,
            expected_count=2,
            values=src_arr,
            global_shape=(10, 4),
        )
        seg = RayObjectRefSegment(
            object_ref=cast(ray.ObjectRef, _AwaitablePlasmaRef(src_arr)),
            dtype_name="float32",
            shape=src_arr.shape,
            nbytes=src_arr.nbytes,
        )
        resolved = await DEFAULT_EXTERNAL_SEGMENT_RESOLVER.resolve(
            (TransportFrameEnvelope(header=env.header, payload_segments=(seg,)),)
        )
        assert awaited_tids == [main_tid]
        np.testing.assert_array_equal(resolved[0].payload_segments[0], src_arr)

        # Multi-sender Plasma shard 0 GC'd immediately after streaming ingest
        op_mgr = _StubOpManager(
            op_name="plasma_op",
            transfer_code=99,
            source_spmd_id="SrcSPMD",
            source_layout=src_layout,
            target_layout=dst_layout,
            producers=[0, 1],
        )
        plan = _make_plan(op_mgr)
        mailbox = WorkerMailbox()
        coordinator = TargetBufferAssembler(
            worker_rank=0,
            device_str="cpu",
            backend_name=backend_name,
            op_manager=op_mgr,
            spmd_id_by_code={1: "SrcSPMD"},
            compile_plan_fn=lambda _op, _tc: plan,
            is_periodic_op_fn=mailbox.is_periodic_op,
        )
        mailbox.set_placement_coordinator(coordinator)
        mailbox.declare_step("plasma_op", 0, {99: 2}, [])

        class _TrackedArray(np.ndarray):
            pass

        buf0 = np.arange(12, dtype=np.float32).reshape(3, 4).view(_TrackedArray)
        buf0.setflags(write=False)
        wref0 = weakref.ref(buf0)
        f0 = _build_tensor_envelope(
            step=0,
            sender_spmd_index=1,
            sender_rank=0,
            sender_world_size=4,
            transfer_code=99,
            expected_count=2,
            values=buf0,
            global_shape=(10, 4),
        )
        await mailbox.deposit_transport_frame(
            "plasma_op", "SrcSPMD", f0.header.to_frame(f0.payload_segments)
        )
        del buf0, f0
        gc.collect()
        assert wref0() is None

        # Single-sender Plasma without pre-receive reservation stays 0-copy wrap
        op_mgr_1 = _StubOpManager(
            op_name="single_op",
            transfer_code=101,
            source_spmd_id="SrcSPMD",
            source_layout=dst_layout,
            target_layout=dst_layout,
            producers=[0],
        )
        plan_1 = _make_plan(op_mgr_1)
        mb1 = WorkerMailbox()
        coord1 = TargetBufferAssembler(
            worker_rank=0,
            device_str="cpu",
            backend_name=backend_name,
            op_manager=op_mgr_1,
            spmd_id_by_code={1: "SrcSPMD"},
            compile_plan_fn=lambda _op, _tc: plan_1,
            is_periodic_op_fn=mb1.is_periodic_op,
        )
        mb1.set_placement_coordinator(coord1)
        mb1.declare_step("single_op", 0, {101: 1}, [])
        single_env = _build_tensor_envelope(
            step=0,
            sender_spmd_index=1,
            sender_rank=0,
            sender_world_size=2,
            transfer_code=101,
            expected_count=1,
            values=np.arange(20, dtype=np.float32).reshape(5, 4),
            global_shape=(10, 4),
        )
        await mb1.deposit_transport_frame(
            "single_op",
            "SrcSPMD",
            single_env.header.to_frame(single_env.payload_segments),
        )
        assert coord1.peek_sink("single_op", 101, 0) is None

    asyncio.run(_run())


def test_path_b_dynamic_to_static_streaming_scatter_and_sparse_unique(
    backend_name: str,
) -> None:
    src_mesh = DeviceMesh(("emb",), (2,), [0, 1])
    dst_mesh = DeviceMesh(("dp",), (2,), [0, 1])
    src_layout = ShardingSpec.hash(P("emb")).bind(src_mesh)
    dst_layout = ShardingSpec.chunk(P("dp")).bind(dst_mesh)
    op_mgr = _StubOpManager(
        op_name="dense_consumer",
        transfer_code=200,
        source_spmd_id="SparseEmb",
        source_layout=src_layout,
        target_layout=dst_layout,
        producers=[0, 1],
    )
    plan = _make_plan(op_mgr)
    mailbox = WorkerMailbox()
    coordinator = TargetBufferAssembler(
        worker_rank=0,
        device_str="cpu",
        backend_name=backend_name,
        op_manager=op_mgr,
        spmd_id_by_code={2: "SparseEmb"},
        compile_plan_fn=lambda _op, _tc: plan,
        is_periodic_op_fn=mailbox.is_periodic_op,
    )
    mailbox.set_placement_coordinator(coordinator)

    async def _run() -> None:
        mailbox.declare_step("dense_consumer", 0, {200: 2}, [])

        class _TrackedArray(np.ndarray):
            pass

        v0 = np.array(
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]], dtype=np.float32
        ).view(_TrackedArray)
        i0 = np.array([2, 17, 49], dtype=np.int32)
        wref0 = weakref.ref(v0)
        f0 = _build_tensor_envelope(
            step=0,
            sender_spmd_index=2,
            sender_rank=0,
            sender_world_size=2,
            transfer_code=200,
            expected_count=2,
            values=v0,
            global_shape=(100, 4),
            origin=i0,
        )
        await mailbox.deposit_transport_frame(
            "dense_consumer", "SparseEmb", f0.header.to_frame(f0.payload_segments)
        )
        del v0, f0
        gc.collect()
        assert wref0() is None

        v1 = np.array([[21, 22, 23, 24], [25, 26, 27, 28]], dtype=np.float32)
        i1 = np.array([5, 30], dtype=np.int32)
        f1 = _build_tensor_envelope(
            step=0,
            sender_spmd_index=2,
            sender_rank=1,
            sender_world_size=2,
            transfer_code=200,
            expected_count=2,
            values=v1,
            global_shape=(100, 4),
            origin=i1,
        )
        await mailbox.deposit_transport_frame(
            "dense_consumer", "SparseEmb", f1.header.to_frame(f1.payload_segments)
        )

        _, shards, arrivals = await mailbox.get_tensor_shard_views_and_arrivals(
            "dense_consumer", 200, 0
        )
        assert shards == {}
        assembled = assemble_tensor_sync(
            op_name="dense_consumer",
            transfer_code=200,
            step=0,
            worker_rank=0,
            shards=shards,
            arrivals=arrivals,
            assemble_plan=plan,
            op_manager=op_mgr,
            placement_sink=coordinator.take_sink("dense_consumer", 200, 0),
        )
        out = get_backend().to_numpy(assembled.flat_values)
        assert out.shape == (50, 4)
        np.testing.assert_array_equal(out[2], [1, 2, 3, 4])
        np.testing.assert_array_equal(out[5], [21, 22, 23, 24])
        np.testing.assert_array_equal(out[17], [5, 6, 7, 8])
        np.testing.assert_array_equal(out[30], [25, 26, 27, 28])
        np.testing.assert_array_equal(out[49], [9, 10, 11, 12])
        np.testing.assert_array_equal(out[0], [0, 0, 0, 0])
        assert assembled.receipt is not None
        ranks = get_backend().to_numpy(assembled.receipt.sender_rank_tags)
        assert ranks[2] == 0 and ranks[5] == 1 and ranks[0] == 2

        # Cross-shard duplicate slot fails fast immediately on shard 1
        mailbox.declare_step("dense_consumer", 1, {200: 2}, [])
        fd0 = _build_tensor_envelope(
            step=1,
            sender_spmd_index=2,
            sender_rank=0,
            sender_world_size=2,
            transfer_code=200,
            expected_count=2,
            values=np.ones((2, 4), dtype=np.float32),
            global_shape=(100, 4),
            origin=np.array([4, 9], dtype=np.int32),
        )
        fd1 = _build_tensor_envelope(
            step=1,
            sender_spmd_index=2,
            sender_rank=1,
            sender_world_size=2,
            transfer_code=200,
            expected_count=2,
            values=np.ones((1, 4), dtype=np.float32),
            global_shape=(100, 4),
            origin=np.array([9], dtype=np.int32),
        )
        await mailbox.deposit_transport_frame(
            "dense_consumer", "SparseEmb", fd0.header.to_frame(fd0.payload_segments)
        )
        with pytest.raises(ValueError, match="Duplicate destination slots"):
            await mailbox.deposit_transport_frame(
                "dense_consumer", "SparseEmb", fd1.header.to_frame(fd1.payload_segments)
            )
        await mailbox.clear_all()
        assert coordinator.active_sink_count == 0

    asyncio.run(_run())


@pytest.mark.parametrize("global_shape", [(10_000_000, 8), None])
def test_path_c_to_dynamic_fused_gather_cat(
    backend_name: str,
    global_shape: tuple[int, ...] | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = get_backend()
    src_mesh = DeviceMesh(("emb",), (3,), [0, 1, 2])
    dst_mesh = DeviceMesh(("dp",), (2,), [0, 1])
    src_layout = ShardingSpec.hash(P("emb")).bind(src_mesh)
    dst_layout = ShardingSpec.hash(P("dp")).bind(dst_mesh)
    op_mgr = _StubOpManager(
        op_name="dyn_agg",
        transfer_code=300,
        source_spmd_id="SparseEmb",
        source_layout=src_layout,
        target_layout=dst_layout,
        producers=[0, 1, 2],
    )
    plan = _make_plan(op_mgr)

    v0 = np.arange(24, dtype=np.float32).reshape(3, 8)
    o0 = np.array([50, 10, 90], dtype=np.int64)
    r0 = np.array([500, 100, 900], dtype=np.int64)

    v1 = np.empty((0, 8), dtype=np.float32)
    o1 = np.empty((0,), dtype=np.int64)
    r1 = np.empty((0,), dtype=np.int64)

    v2 = (np.arange(16, dtype=np.float32) + 100.0).reshape(2, 8)
    o2 = np.array([25, 5], dtype=np.int64)
    r2 = np.array([250, 50], dtype=np.int64)

    shards = {
        ("SparseEmb", 0): [
            TransportTensor(
                backend.as_tensor(v0),
                origin_indices=backend.as_tensor(o0),
                routing_indices=backend.as_tensor(r0),
                global_shape=global_shape,
                receipt=SymmetryReceipt(3, 0),
            )
        ],
        ("SparseEmb", 1): [
            TransportTensor(
                backend.as_tensor(v1),
                origin_indices=backend.as_tensor(o1),
                routing_indices=backend.as_tensor(r1),
                global_shape=global_shape,
                receipt=SymmetryReceipt(3, 1),
            )
        ],
        ("SparseEmb", 2): [
            TransportTensor(
                backend.as_tensor(v2),
                origin_indices=backend.as_tensor(o2),
                routing_indices=backend.as_tensor(r2),
                global_shape=global_shape,
                receipt=SymmetryReceipt(3, 2),
            )
        ],
    }
    arrivals = {
        ("SparseEmb", r): {
            "tensor_kind": TensorEntryKind.TENSOR,
            "global_shape": global_shape,
        }
        for r in (0, 1, 2)
    }

    cat_calls: list[int] = []
    orig_cat = assembly_mod.normalize_and_cat_shards

    def _spy_cat(tensor_list, dim=0):
        cat_calls.append(len(tensor_list))
        return orig_cat(tensor_list, dim=dim)

    monkeypatch.setattr(assembly_mod, "normalize_and_cat_shards", _spy_cat)
    assembled = assemble_tensor_sync(
        op_name="dyn_agg",
        transfer_code=300,
        step=0,
        worker_rank=0,
        shards=shards,
        arrivals=arrivals,
        assemble_plan=plan,
        op_manager=op_mgr,
    )

    if backend_name in ("hybrid", "torch"):
        assert cat_calls == []

    ref_v = np.concatenate([v0, v1, v2], axis=0)
    ref_o = np.concatenate([o0, o1, o2], axis=0)
    ref_r = np.concatenate([r0, r1, r2], axis=0)
    ref_t = np.array([0, 0, 0, 2, 2], dtype=np.int32)
    assert assembled.receipt is not None
    assert assembled.origin_indices is not None
    order = np.argsort(ref_o)
    np.testing.assert_array_equal(backend.to_numpy(assembled.flat_values), ref_v[order])
    np.testing.assert_array_equal(
        backend.to_numpy(assembled.origin_indices.materialize()), ref_o[order]
    )
    np.testing.assert_array_equal(
        backend.to_numpy(assembled.routing_indices_materialized), ref_r[order]
    )
    np.testing.assert_array_equal(
        backend.to_numpy(assembled.receipt.sender_rank_tags), ref_t[order]
    )
    assert assembled.global_shape == global_shape


def test_explicit_routing_flag_mixed_demotion_and_conflict_reclamation(
    optional_backend,
) -> None:
    async def _run() -> None:
        # 1. Explicit routing_indices sets LAYOUT_FLAG_NON_CANONICAL_PLACEMENT
        mesh2 = DeviceMesh(("dp",), (2,), [0, 1])
        layout2 = ShardingSpec.chunk(P("dp")).bind(mesh2)
        dist = AsyncDataDistributor(local_rank=0)
        tt = TransportTensor(
            np.arange(6, dtype=np.float32).reshape(3, 2),
            routing_indices=np.array([0, 1, 7], dtype=np.int32),
            global_shape=(8, 2),
            source_step=0,
        )
        tt._bind_coherence_instances(
            (CoherenceInstance(CoherenceSubject(1, 0, 55), 0),)
        )
        await dist.distribute(
            local_data=tt, source=layout2, target=layout2, transfer_codes=55
        )
        frames = dist.build_transport_frame_args(
            step=0, sender_spmd_index=1, sender_rank=0, sender_world_size=2
        )
        assert frames
        for _dst_rank, header, _payloads in frames:
            layout_state = entry_layout_state(
                int(header.entry_i32[0, ENTRY_STATE_FLAGS])
            )
            assert bool(layout_state & LAYOUT_FLAG_NON_CANONICAL_PLACEMENT)

        # 2. Mixed unequal static shard lossless demotion
        src_layout4, dst_layout2 = _static_pair_4_to_2()
        op_mgr = _StubOpManager(
            op_name="mixed_op",
            transfer_code=56,
            source_spmd_id="SrcSPMD",
            source_layout=src_layout4,
            target_layout=dst_layout2,
            producers=[0, 1],
        )
        plan = _make_plan(op_mgr)
        mailbox = WorkerMailbox()
        coordinator = TargetBufferAssembler(
            worker_rank=0,
            device_str="cpu",
            backend_name="hybrid",
            op_manager=op_mgr,
            spmd_id_by_code={1: "SrcSPMD"},
            compile_plan_fn=lambda _op, _tc: plan,
            is_periodic_op_fn=mailbox.is_periodic_op,
        )
        mailbox.set_placement_coordinator(coordinator)
        mailbox.declare_step("mixed_op", 0, {56: 2}, [])

        s0 = np.arange(12, dtype=np.float32).reshape(3, 4)
        s1_unequal = np.array([[99, 98, 97, 96]], dtype=np.float32)
        f0 = _build_tensor_envelope(
            step=0,
            sender_spmd_index=1,
            sender_rank=0,
            sender_world_size=4,
            transfer_code=56,
            expected_count=2,
            values=s0,
            global_shape=(10, 4),
        )
        f1 = _build_tensor_envelope(
            step=0,
            sender_spmd_index=1,
            sender_rank=1,
            sender_world_size=4,
            transfer_code=56,
            expected_count=2,
            values=s1_unequal,
            global_shape=(10, 4),
            extra_layout_flags=LAYOUT_FLAG_NON_CANONICAL_PLACEMENT,
        )
        await mailbox.deposit_transport_frame(
            "mixed_op", "SrcSPMD", f0.header.to_frame(f0.payload_segments)
        )
        assert coordinator.peek_sink("mixed_op", 56, 0) is not None
        await mailbox.deposit_transport_frame(
            "mixed_op", "SrcSPMD", f1.header.to_frame(f1.payload_segments)
        )
        assert coordinator.peek_sink("mixed_op", 56, 0) is None
        _, shards, arrivals = await mailbox.get_tensor_shard_views_and_arrivals(
            "mixed_op", 56, 0
        )
        assembled = assemble_tensor_sync(
            op_name="mixed_op",
            transfer_code=56,
            step=0,
            worker_rank=0,
            shards=shards,
            arrivals=arrivals,
            assemble_plan=plan,
            op_manager=op_mgr,
            placement_sink=coordinator.take_sink("mixed_op", 56, 0),
        )
        np.testing.assert_array_equal(
            assembled.flat_values, np.concatenate([s0, s1_unequal], axis=0)
        )

        # 3. Cross-rank global_shape conflict fails fast + clear_step reclaims sink
        mailbox.declare_step("mixed_op", 1, {56: 2}, [])
        fc0 = _build_tensor_envelope(
            step=1,
            sender_spmd_index=1,
            sender_rank=0,
            sender_world_size=4,
            transfer_code=56,
            expected_count=2,
            values=s0,
            global_shape=(10, 4),
        )
        fc1 = _build_tensor_envelope(
            step=1,
            sender_spmd_index=1,
            sender_rank=1,
            sender_world_size=4,
            transfer_code=56,
            expected_count=2,
            values=np.zeros((2, 4), dtype=np.float32),
            global_shape=(12, 4),
        )
        await mailbox.deposit_transport_frame(
            "mixed_op", "SrcSPMD", fc0.header.to_frame(fc0.payload_segments)
        )
        with pytest.raises(ValueError, match="Conflicting global_shape"):
            await mailbox.deposit_transport_frame(
                "mixed_op", "SrcSPMD", fc1.header.to_frame(fc1.payload_segments)
            )
        await mailbox.clear_step("mixed_op", 1)
        assert coordinator.active_sink_count == 0

    with optional_backend("hybrid"):
        asyncio.run(_run())


def test_axon_server_endpoint_auto_wires_direct_placement_memory_policy(
    optional_backend,
) -> None:
    from tests.rpc.test_dataplane_ocp_and_rdt import _build_mock_axon_module

    src_layout, dst_layout = _static_pair_4_to_2()
    op_mgr = _StubOpManager(
        op_name="axon_ep_op",
        transfer_code=66,
        source_spmd_id="SrcSPMD",
        source_layout=src_layout,
        target_layout=dst_layout,
        producers=[0, 1],
    )
    plan = _make_plan(op_mgr)
    coordinator = TargetBufferAssembler(
        worker_rank=0,
        device_str="cpu",
        backend_name="hybrid",
        op_manager=op_mgr,
        spmd_id_by_code={1: "SrcSPMD"},
        compile_plan_fn=lambda _op, _tc: plan,
    )
    worker_ctx = WorkerTransportContext(
        spmd_id="DstSPMD",
        rank=0,
        local_rank=0,
        tensor_device="cpu",
        backend_name="hybrid",
        placement_provider=coordinator,
    )
    mock_axon = _build_mock_axon_module()
    endpoint = AxonServerEndpoint(
        worker_ctx, AxonTransportConfig(), axon_module=mock_axon
    )

    async def _noop_frames(_envelopes):
        return (0,)

    async def _noop_control(_op, _step, _names, _values):
        return None

    async def _run() -> None:
        await endpoint.start(on_raw_frames=_noop_frames, on_control=_noop_control)
        try:
            _callable, registered_policy, _from_dlpack = endpoint.runtime.functions[
                next(iter(endpoint.runtime.functions))
            ]
            assert isinstance(registered_policy, AxonDirectBufferMemoryPolicy)
        finally:
            await endpoint.stop()

    with optional_backend("hybrid"):
        asyncio.run(_run())


@pytest.mark.parametrize(
    "values, coordinates, message",
    [
        (np.array([[9]], np.int32), [1], "Invalid shard shape"),
        (np.array([[3.5, 4.5]], np.float32), [1], "Conflicting shard dtype"),
        (np.array([[3, 4]], np.int32), [1, 2], "Invalid shard shape"),
    ],
)
def test_dense_scatter_rejects_incompatible_shards_before_writing(
    backend_name, values, coordinates, message
):
    sink = IndexedScatterSink(
        op_name="consume",
        transfer_code=1,
        logical_tensor_id=1,
        step=0,
        consumer_rank=0,
        target_layout=ShardingSpec.chunk(P("dp")).bind(DeviceMesh(("dp",), (1,), [0])),
        device_str="cpu",
        backend_name=backend_name,
    )

    def ingest(rows, indices):
        sink.scatter_shard(
            values=rows,
            global_indices=np.array(indices, np.int32),
            global_shape=(3, 2),
            receipt=None,
        )

    ingest(np.array([[1, 2]], np.int32), [0])
    with pytest.raises(ValueError, match=message):
        ingest(values, coordinates)
    ingest(np.array([[3, 4], [5, 6]], np.int32), [1, 2])
    np.testing.assert_array_equal(
        get_backend().to_numpy(sink.finalize().flat_values),
        [[1, 2], [3, 4], [5, 6]],
    )


def test_empty_buffer_never_matches_zero_copy_pointer_identity() -> None:
    from fluxway.spmd_runtime.worker.assembly import is_already_placed_in_slice

    empty_a = np.empty((0, 4), dtype=np.float32)
    assert is_already_placed_in_slice(empty_a, empty_a) is False


def test_static_sink_rejects_duplicate_sender_and_prevents_zombie_on_failed_reserve() -> (
    None
):
    src_layout, dst_layout = _static_pair_4_to_2()
    op_mgr = _StubOpManager(
        op_name="dup_op",
        transfer_code=88,
        source_spmd_id="SrcSPMD",
        source_layout=src_layout,
        target_layout=dst_layout,
        producers=[0, 1],
    )
    plan = _make_plan(op_mgr)
    mailbox = WorkerMailbox()
    coordinator = TargetBufferAssembler(
        worker_rank=0,
        device_str="cpu",
        backend_name="hybrid",
        op_manager=op_mgr,
        spmd_id_by_code={1: "SrcSPMD"},
        compile_plan_fn=lambda _op, _tc: plan,
        is_periodic_op_fn=mailbox.is_periodic_op,
    )

    # Bad shape fails reserve_slice and must NOT leave a zombie sink behind.
    bad_env = _build_tensor_envelope(
        step=0,
        sender_spmd_index=1,
        sender_rank=0,
        sender_world_size=4,
        transfer_code=88,
        expected_count=2,
        values=np.zeros((1, 4), dtype=np.float32),
        global_shape=(10, 4),
    )
    assert coordinator.reserve_for_frame(bad_env.header) == {}
    assert coordinator.active_sink_count == 0

    sink = ContiguousSliceSink(
        op_name="dup_op",
        transfer_code=88,
        logical_tensor_id=2001,
        step=0,
        consumer_rank=0,
        source_layout=src_layout,
        target_layout=dst_layout,
        device_str="cpu",
        backend_name="hybrid",
    )
    s0 = np.ones((3, 4), dtype=np.float32)
    assert sink.try_place_slice(
        sender_id="SrcSPMD",
        sender_rank=0,
        sender_world_size=4,
        values_payload=s0,
        valid_count=3,
        meta_state=0,
        global_shape=(10, 4),
        origin_descriptor=None,
        compact_params=None,
    )
    with pytest.raises(ValueError, match="Duplicate shard"):
        sink.try_place_slice(
            sender_id="SrcSPMD",
            sender_rank=0,
            sender_world_size=4,
            values_payload=s0,
            valid_count=3,
            meta_state=0,
            global_shape=(10, 4),
            origin_descriptor=None,
            compact_params=None,
        )


def test_mailbox_snapshot_reports_sink_absorbed_counts_and_large_offload() -> None:
    src_layout, dst_layout = _static_pair_4_to_2()
    op_mgr = _StubOpManager(
        op_name="big_op",
        transfer_code=99,
        source_spmd_id="SrcSPMD",
        source_layout=src_layout,
        target_layout=dst_layout,
        producers=[0, 1],
    )
    plan = _make_plan(op_mgr)
    mailbox = WorkerMailbox()
    coordinator = TargetBufferAssembler(
        worker_rank=0,
        device_str="cpu",
        backend_name="hybrid",
        op_manager=op_mgr,
        spmd_id_by_code={1: "SrcSPMD"},
        compile_plan_fn=lambda _op, _tc: plan,
        is_periodic_op_fn=mailbox.is_periodic_op,
    )
    mailbox.set_placement_coordinator(coordinator)
    mailbox.declare_step("big_op", 0, {99: 2}, [])

    # Large (>= 64 KiB) payloads trigger non-blocking offloaded sink ingest.
    s0 = np.ones((5000, 4), dtype=np.float32)
    s1 = np.full((5000, 4), 2.0, dtype=np.float32)

    async def _run() -> None:
        for rank, arr in ((0, s0), (1, s1)):
            env = _build_tensor_envelope(
                step=0,
                sender_spmd_index=1,
                sender_rank=rank,
                sender_world_size=4,
                transfer_code=99,
                expected_count=2,
                values=arr,
                global_shape=(20000, 4),
            )
            frame = env.header.to_frame(env.payload_segments)
            await mailbox.deposit_transport_frame("big_op", "SrcSPMD", frame)
        snap = await mailbox.snapshot()
        assert snap["sink_absorbed_counts"]["big_op"]["99"]["0"] == 2

    asyncio.run(_run())
