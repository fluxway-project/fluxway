from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from fluxway.common.graph import (
    DependencySpec,
    OperatorKey,
    OperatorPort,
    TensorTransfer,
)
from fluxway.common.graph.context import OperatorInstanceContainer
from fluxway.common.graph.spec import OperatorSpec
from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.common.tensor.sharding import P, ShardingSpec
from fluxway.common.tensor.transport_tensor import SymmetryReceipt, TransportTensor
from fluxway.spmd_runtime.worker.assembly import (
    assemble_tensor_sync,
    compile_assemble_plan,
)
from fluxway.spmd_runtime.worker.data_plane import (
    SuccessorRouteContext,
    build_completed_without_tensor_step_frame_groups,
    build_step_frame_groups,
    compile_send_plan,
)
from fluxway.spmd_runtime.worker.mailbox import WorkerMailbox
from fluxway.spmd_runtime.worker.operator_manager.operator_manager import (
    OperatorManager,
)
from fluxway.spmd_runtime.worker.receipt import prepare_frame_batches
from fluxway.transport import communication
from fluxway.transport.manifest import (
    ENTRY_EXPECTED_COUNT,
    ENTRY_PAYLOAD_BEGIN,
    FRAME_SENDER_RANK,
    PAYLOAD_REPLY_COUNT,
)
from tests.compiled_graph_fixtures import compile_test_graph, spmd_config_from_graph


class _Client:
    def read(self):
        raise RuntimeError

    def finish(self, embedding: TransportTensor, gradient: TransportTensor):
        raise RuntimeError


class _Server:
    def lookup(self, ids: TransportTensor):
        raise RuntimeError


def _graph(
    clients=3,
    servers=2,
    *,
    dynamic=False,
    partition=ShardingSpec.chunk,
    gradient_input="ids",
):
    chunk = partition(P("data"))
    layout = ShardingSpec.hash(P("data")) if dynamic else chunk
    inputs = tuple(dict.fromkeys(("ids", gradient_input)))
    outputs = {
        "embedding": ShardingSpec.follow("lookup.ids"),
        "gradient": ShardingSpec.follow(f"lookup.{gradient_input}"),
    }
    read = OperatorSpec(
        name="read",
        owner=_Client,
        is_source=True,
        output_arguments={"data": inputs},
        output_sharding=dict.fromkeys(inputs, chunk),
    )
    lookup = OperatorSpec(
        name="lookup",
        owner=_Server,
        input_arguments={"data": inputs},
        input_sharding=dict.fromkeys(inputs, layout),
        output_arguments={"data": tuple(outputs)},
        output_sharding=outputs,
    )
    finish = OperatorSpec(
        name="finish",
        owner=_Client,
        input_arguments={"data": tuple(outputs)},
        input_sharding=dict.fromkeys(outputs, chunk),
    )

    def edge(a, b, names):
        return DependencySpec(
            source=OperatorKey(*a),
            target=OperatorKey(*b),
            transfers=tuple(
                TensorTransfer(OperatorPort(n), OperatorPort(n)) for n in names
            ),
        )

    return compile_test_graph(
        name="receipt-completion",
        spmds={
            "client": (
                DeviceMesh(("data",), (clients,)),
                {"read": read, "finish": finish},
            ),
            "server": (DeviceMesh(("data",), (servers,)), {"lookup": lookup}),
        },
        dependencies=(
            edge(("client", "read"), ("server", "lookup"), inputs),
            edge(("server", "lookup"), ("client", "finish"), outputs),
        ),
    )


def _plan(graph, group, rank):
    view = graph.spmd(group)
    return compile_send_plan(
        graph_view=view,
        source_op_id=view.outgoing[0].spec.source.op_id,
        rank=rank,
        successor_contexts=(
            SuccessorRouteContext(0, view.outgoing, effective_rank=rank),
        ),
        sender_spmd_code=1,
        interleave_unit_size=None,
    )


def _receiver(graph, group, rank, steps):
    op = OperatorManager(
        spmd_config_from_graph(graph, group),
        rank=rank,
        spmd_id=group,
        static_args={},
        instance_container=OperatorInstanceContainer(),
    )
    box = WorkerMailbox()
    box.receipt_sources = op.receipt_sources
    name = graph.spmd(group).incoming[0].spec.target.op_id
    for step in steps:
        box.declare_step(
            name,
            step,
            op.get_expected_transfer_shards(name),
            [],
            dynamic_expected_transfers=op.get_dynamic_expected_transfer_max(name),
        )
    return op, box


async def _assemble(op, box, code, rank, step, name="finish"):
    _, shards, arrivals = await box.get_tensor_shard_views_and_arrivals(
        name, code, step
    )
    assert {m["expected_count"] for m in arrivals.values()} == {len(arrivals)}
    return assemble_tensor_sync(
        op_name=name,
        transfer_code=code,
        step=step,
        worker_rank=rank,
        shards=shards,
        arrivals=arrivals,
        assemble_plan=compile_assemble_plan(
            op_manager=op, op_name=name, transfer_code=code
        ),
        op_manager=op,
    )


def _reply(plan, tags, step=0, **kwargs):
    value = np.arange(len(tags), dtype=np.float32)
    receipt = SymmetryReceipt(3, np.array(tags, dtype=np.int32))
    source = TransportTensor(value, global_shape=(9,), receipt=receipt)
    code = plan.successor_routes[0].tensor_routes[0].receipt_routing.input_transfer_code
    return build_step_frame_groups(
        compiled_plan=plan,
        flat_results=[value, TransportTensor(value * 2, receipt=receipt)],
        step_transfer_cache={code: source},
        exec_step=step,
        **kwargs,
    )


def _bind(box, binding, step):
    for name, code in binding.request.replies:
        box.bind_reply_senders(name, step, code, binding.senders)


def _request(plan, values, rows, step=0):
    tensor = TransportTensor(np.asarray(values, dtype=np.int64), global_shape=(rows,))
    frames = build_step_frame_groups(
        compiled_plan=plan,
        flat_results=[tensor],
        step_transfer_cache={},
        exec_step=step,
    )
    _, (binding,) = prepare_frame_batches(plan, frames, batch_max_frames=1)
    return frames, binding


async def _deliver(servers, frames):
    for _, (dst, header, payload) in frames:
        await servers[dst][1].deposit_transport_frame(
            "lookup", "client", header.to_frame(payload)
        )


@pytest.mark.asyncio
async def test_unequal_chunks_follow_actual_shape_and_share_routing():
    graph = _graph()
    a, b = graph.spmd("server").outgoing[0].transfers
    (request,) = graph.spmd("server").incoming[0].transfers
    assert a.completion is b.completion is request.completion
    assert a.completion is not None
    assert a.receipt_routing is not None
    assert a.receipt_routing.input_transfer_code == request.transfer_code
    plans = [_plan(graph, "client", rank) for rank in range(3)]
    steps = (0, 1)
    servers = [_receiver(graph, "server", rank, steps) for rank in range(2)]
    for step, (rows, width, expected) in enumerate(((3, 1, {0}), (9, 3, {0, 1}))):
        for rank, plan in enumerate(plans):
            frames, binding = _request(
                plan, range(rank * width, (rank + 1) * width), rows, step
            )
            if rank == 1:
                assert binding.senders == expected
            await _deliver(servers, frames)
        assert all(box.is_step_ready("lookup", step) for _, box in servers)
    plan = _plan(graph, "server", 0)
    peers = await servers[0][1].get_receipt_targets("lookup", 1, plan.reply_inputs)
    with patch.object(
        communication,
        "receipt_destination_assignment",
        wraps=communication.receipt_destination_assignment,
    ) as route:
        frames = _reply(plan, [1, 0, 1, 0, 0], 1, peer_targets=peers)
        assert route.call_count == 1
    assert [dst for _, (dst, _, _) in frames] == [0, 1]
    for _, (rank, header, payload) in frames:
        assert header.entry_i32[:, ENTRY_EXPECTED_COUNT].tolist() == [rank + 1] * 2
        np.testing.assert_array_equal(payload[0], [1, 3, 4] if rank == 0 else [0, 2])
        np.testing.assert_array_equal(payload[1], 2 * payload[0])
    with pytest.raises(ValueError, match="outside the original request"):
        _reply(plan, [0, 0, 0, 2, 2], 1, peer_targets=peers)
    with pytest.raises(ValueError, match="missing receipt targets"):
        _reply(plan, [0, 1])


@pytest.mark.asyncio
async def test_sparse_replies_are_step_local_and_complete_filtered_results():
    graph = _graph(servers=4, dynamic=True)
    steps = (0, 1)
    clients = [_receiver(graph, "client", rank, steps) for rank in range(3)]
    servers = [_receiver(graph, "server", rank, steps) for rank in range(4)]
    inputs = (([0, 4, 1], [], [4]), ([], [], []))
    for step, requests in enumerate(inputs):
        for client, ids in enumerate(requests):
            plan = _plan(graph, "client", client)
            frames, binding = _request(plan, ids, 32, step)
            assert binding.senders == ({x % 4 for x in ids} if ids else {client})
            box = clients[client][1]
            _bind(box, binding, step)
            with pytest.raises(ValueError, match="duplicate request binding"):
                _bind(box, binding, step)
            await _deliver(servers, frames)
    for step in reversed(steps):
        for server in reversed(range(4)):
            plan = _plan(graph, "server", server)
            peers = await servers[server][1].get_receipt_targets(
                "lookup", step, plan.reply_inputs
            )
            if step == 0 and server == 1:
                with pytest.raises(ValueError, match="outside the original request"):
                    _reply(plan, [1], step, peer_targets=peers)
            expected = {
                i
                for i, ids in enumerate(inputs[step])
                if server in ({x % 4 for x in ids} if ids else {i})
            }
            if not expected:
                with pytest.raises(ValueError, match="outside the original request"):
                    _reply(plan, [0], step, peer_targets=peers)
            tags = [0] if step == 0 and server == 0 else []
            with patch.object(
                communication,
                "receipt_destination_assignment",
                wraps=communication.receipt_destination_assignment,
            ) as route:
                groups = _reply(plan, tags, step, peer_targets=peers)
                assert route.call_count == int(bool(expected))
            assert {dst for _, (dst, _, _) in groups} == expected
            for _, (dst, h, p) in groups:
                _, box = clients[dst]
                frame = h.to_frame(p)
                assert not box.is_step_ready("finish", step)
                with pytest.raises(ValueError, match="unexpected receipt"):
                    await box.deposit_transport_frame("finish", "other", frame)
                await box.deposit_transport_frame("finish", "server", frame)
                with pytest.raises(ValueError, match="DUPLICATE"):
                    await box.deposit_transport_frame("finish", "server", frame)
                if step == 1:
                    assert not box.is_step_ready("finish", 0)
        for rank, (op, box) in enumerate(clients):
            assert box.is_step_ready("finish", step)
            for code in op.get_expected_transfer_codes("finish"):
                out = await _assemble(op, box, code, rank, step)
                assert out.shape == ((1,) if step == 0 and rank == 0 else (0,))
            await box.clear_step("finish", step)
    assert all(box.active_barrier_count == 0 for _, box in clients)


def test_batched_requests_bind_independently_across_steps():
    graph = _graph(servers=4, dynamic=True, gradient_input="more")
    plan = _plan(graph, "client", 2)
    steps = (([], [0, 2]), ([3], [1, 2, 3]), ([0, 1, 2, 3], []), ([], []))
    for step, inputs in enumerate(steps):
        groups = build_step_frame_groups(
            compiled_plan=plan,
            flat_results=[
                TransportTensor(np.asarray(ids, dtype=np.int64), global_shape=(32,))
                for ids in inputs
            ],
            step_transfer_cache={},
            exec_step=step,
        )
        _, bindings = prepare_frame_batches(plan, groups, batch_max_frames=2)
        expected = [set(ids) if ids else {2} for ids in inputs]
        assert [b.senders for b in bindings] == expected
        assert len(groups) == 4
        for _, (dst, header, _) in groups:
            rows = header.entry_i32[:, ENTRY_PAYLOAD_BEGIN]
            assert header.payload_i32[rows, PAYLOAD_REPLY_COUNT].tolist() == [
                len(ranks) if dst in ranks else 0 for ranks in expected
            ]


@pytest.mark.asyncio
async def test_request_validation_and_partial_arrival():
    graph = _graph()
    plan = _plan(graph, "client", 0)
    frames, _ = _request(plan, [0, 1, 2], 9)
    _, table = _receiver(graph, "server", 0, [0])
    _, (_, header, payload) = frames[0]
    frame = header.to_frame(payload)
    invalid = replace(frame, payload_i32=frame.payload_i32.copy())
    invalid.payload_i32[0, PAYLOAD_REPLY_COUNT] = 0
    with pytest.raises(ValueError, match="invalid reply count"):
        await table.deposit_transport_frame("lookup", "client", invalid)
    await table.deposit_transport_frame("lookup", "client", frame)
    with pytest.raises(ValueError, match="incomplete request arrivals"):
        await table.get_receipt_targets(
            "lookup", 0, _plan(graph, "server", 0).reply_inputs
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("dynamic", [True, False])
async def test_control_has_one_bound_reply_and_rejects_late_frames(dynamic):
    graph = _graph(servers=2, dynamic=dynamic)
    _, client = _receiver(graph, "client", 0, [0])
    servers = [_receiver(graph, "server", rank, [0]) for rank in range(2)]

    def complete(plan, targets=None):
        return build_completed_without_tensor_step_frame_groups(
            compiled_plan=plan,
            exec_step=0,
            empty_values=np.zeros(0, dtype=np.int32),
            peer_targets=targets,
        )

    bindings = []
    for rank in range(3):
        request = _plan(graph, "client", rank)
        frames = complete(request)
        _, (binding,) = prepare_frame_batches(request, frames, batch_max_frames=1)
        bindings.append(binding)
        await _deliver(servers, frames)
    replies = {}
    for rank, (_, table) in enumerate(servers):
        plan = _plan(graph, "server", rank)
        targets = await table.get_receipt_targets("lookup", 0, plan.reply_inputs)
        for _, (dst, h, p) in complete(plan, targets):
            assert dst not in replies
            assert np.all(h.entry_i32[:, ENTRY_EXPECTED_COUNT] == 1)
            replies[dst] = h.to_frame(p)
    assert set(replies) == {0, 1, 2}
    frame = replies[0]
    with pytest.raises(ValueError, match="unbound reply"):
        await client.deposit_transport_frame("finish", "server", frame)
    _bind(client, bindings[0], 0)
    invalid = replace(frame, entry_i32=frame.entry_i32.copy())
    invalid.entry_i32[:, ENTRY_EXPECTED_COUNT] = 2
    with pytest.raises(ValueError, match="unexpected receipt"):
        await client.deposit_transport_frame("finish", "server", invalid)
    invalid = replace(frame, frame_i32=frame.frame_i32.copy())
    invalid.frame_i32[FRAME_SENDER_RANK] = 1
    with pytest.raises(ValueError, match="unbound reply"):
        await client.deposit_transport_frame("finish", "server", invalid)
    await client.deposit_transport_frame("finish", "server", frame)
    assert client.is_step_ready("finish", 0)
    await client.clear_all()
    with pytest.raises(ValueError, match="unbound reply"):
        await client.deposit_transport_frame("finish", "server", frame)


@pytest.mark.asyncio
async def test_ragged_empty_entity_and_unrouted_rank_are_distinct():
    graph = _graph(servers=1, dynamic=True)
    servers = [_receiver(graph, "server", 0, [0])]
    clients = [_receiver(graph, "client", rank, [0]) for rank in range(3)]
    for rank, ids in enumerate(([0], [1], [])):
        groups, binding = _request(_plan(graph, "client", rank), ids, 32)
        _bind(clients[rank][1], binding, 0)
        await _deliver(servers, groups)
    plan = _plan(graph, "server", 0)
    code = graph.spmd("server").incoming[0].transfers[0].transfer_code
    values = TransportTensor(
        np.ones((2, 4), np.float32),
        nested_splits=[np.array([0, 2, 2], np.int32), np.array([0, 0, 2], np.int32)],
        receipt=SymmetryReceipt(3, np.array([0, 1], np.int32)),
    )
    frames = build_step_frame_groups(
        compiled_plan=plan,
        flat_results=[values, values],
        peer_targets=await servers[0][1].get_receipt_targets(
            "lookup", 0, plan.reply_inputs
        ),
        step_transfer_cache={code: values},
        exec_step=0,
    )
    assert [rank for _, (rank, _, _) in frames] == [0, 1, 2]
    for _, (rank, header, payload) in frames[1:]:
        op, box = clients[rank]
        await box.deposit_transport_frame("finish", "server", header.to_frame(payload))
        code = op.get_expected_transfer_codes("finish")[0]
        out = await _assemble(op, box, code, rank, 0)
        assert out.flat_values.shape == (0, 4)
        assert [x.tolist() for x in out.nested_splits] == (
            [[0, 0], [0]] if rank == 1 else [[0], [0]]
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("clients", "servers", "rows", "lengths", "frame_count"),
    [
        (2, 3, 4, [2, 2, 0], 3),
        (3, 2, 4, [2, 2], 3),
        (3, 3, 4, [2, 2, 0], 3),
        (2, 3, 0, [0, 0, 0], 3),
        (3, 2, 1, [1, 0], 3),
    ],
)
async def test_dense_empty_shards_round_trip(
    clients, servers, rows, lengths, frame_count
):
    graph = _graph(clients, servers)
    senders = [_receiver(graph, "client", i, [0]) for i in range(clients)]
    receivers = [_receiver(graph, "server", i, [0]) for i in range(servers)]
    values = np.arange(rows * 3, dtype=np.float32).reshape(rows, 3)
    width = (rows + clients - 1) // clients
    shards = [values[i * width : (i + 1) * width] for i in range(clients)]
    sent = 0
    for i, (_, box) in enumerate(senders):
        plan = _plan(graph, "client", i)
        frames = build_step_frame_groups(
            compiled_plan=plan,
            flat_results=[TransportTensor(shards[i], global_shape=values.shape)],
            step_transfer_cache={},
            exec_step=0,
        )
        _, (binding,) = prepare_frame_batches(plan, frames, batch_max_frames=1)
        _bind(box, binding, 0)
        sent += len(frames)
        await _deliver(receivers, frames)
    assert sent == frame_count
    for i, (op, box) in enumerate(receivers):
        assert box.is_step_ready("lookup", 0)
        (code,) = op.get_expected_transfer_codes("lookup")
        src = await _assemble(op, box, code, i, 0, "lookup")
        assert src.shape == (lengths[i], 3)
        assert src.global_shape == values.shape
        assert src.receipt is not None and src.receipt.world_size == clients
        plan = _plan(graph, "server", i)
        replies = build_step_frame_groups(
            compiled_plan=plan,
            flat_results=[src.flat_values, 2 * src.flat_values],
            step_transfer_cache={code: src},
            exec_step=0,
            peer_targets=await box.get_receipt_targets("lookup", 0, plan.reply_inputs),
        )
        for _, (rank, header, payload) in replies:
            await senders[rank][1].deposit_transport_frame(
                "finish", "server", header.to_frame(payload)
            )
    for rank, (op, box) in enumerate(senders):
        assert box.is_step_ready("finish", 0)
        for multiplier, code in enumerate(op.get_expected_transfer_codes("finish"), 1):
            result = await _assemble(op, box, code, rank, 0)
            np.testing.assert_array_equal(result.flat_values, multiplier * shards[rank])


def test_dense_nonempty_source_cannot_disappear():
    with pytest.raises(ValueError, match="unexpected empty source shard"):
        _request(_plan(_graph(2, 3), "client", 0), [], 4)


@pytest.mark.asyncio
async def test_cyclic_completion_uses_finite_global_extent():
    graph = _graph(clients=2, servers=3, partition=ShardingSpec.cyclic)
    servers = [_receiver(graph, "server", rank, [0, 1]) for rank in range(3)]
    for step, size in enumerate((3, 6)):
        for client in range(2):
            frames, binding = _request(
                _plan(graph, "client", client), range(client, size, 2), size, step
            )
            expected = {i % 3 for i in range(client, size, 2)}
            assert binding.senders == expected
            await _deliver(servers, frames)
        for rank, (_, box) in enumerate(servers):
            assert box.is_step_ready("lookup", step)
            inputs = _plan(graph, "server", rank).reply_inputs
            targets = await box.get_receipt_targets("lookup", step, inputs)
            assert targets is not None
            expected_clients = {i % 2 for i in range(rank, size, 3)}
            assert targets[inputs[0]].requesters == expected_clients


@pytest.mark.asyncio
@pytest.mark.parametrize("sizes", [(3, 4), (4, 3), (4, 4)])
async def test_batch_uses_routed_extents_only(sizes):
    graph = _graph(2, 3, gradient_input="more")
    servers = [_receiver(graph, "server", rank, [0]) for rank in range(3)]
    inputs = [
        np.arange(n * width).reshape(n, width) for width, n in enumerate(sizes, 1)
    ]
    for rank in range(2):
        plan = _plan(graph, "client", rank)
        groups = build_step_frame_groups(
            compiled_plan=plan,
            flat_results=[
                TransportTensor(x[rank * 2 : rank * 2 + 2], global_shape=x.shape)
                for x in inputs
            ],
            step_transfer_cache={},
            exec_step=0,
        )
        _, bindings = prepare_frame_batches(plan, groups, batch_max_frames=1)
        if rank == 0:
            assert [b.senders for b in bindings] == [
                {0, 1} if n == 3 else {0} for n in sizes
            ]
        if sizes[0] == sizes[1]:
            assert all(len(header.entry_i32) == 2 for _, (_, header, _) in groups)
        await _deliver(servers, groups)
    for rank, (op, box) in enumerate(servers):
        assert box.is_step_ready("lookup", 0)
        for code, values in zip(
            op.get_expected_transfer_codes("lookup"), inputs, strict=True
        ):
            result = await _assemble(op, box, code, rank, 0, "lookup")
            width = (len(values) + 2) // 3
            np.testing.assert_array_equal(
                result.flat_values, values[rank * width : (rank + 1) * width]
            )


def test_direct_empty_shard_requires_global_shape():
    with pytest.raises(ValueError, match="global_shape"):
        build_step_frame_groups(
            compiled_plan=_plan(_graph(3, 3), "client", 2),
            flat_results=[TransportTensor(np.empty((0, 2)))],
            step_transfer_cache={},
            exec_step=0,
        )
