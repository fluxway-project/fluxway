"""Comprehensive tests for OCP DataPlane layering, Axon-first hot path, and Ray RDT."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
import gc
import subprocess
import sys
from threading import Event, get_ident
from typing import Any, cast
from unittest.mock import AsyncMock, Mock
import weakref

import numpy as np
import pytest
import ray

from fluxway.common.tensor.transport_tensor import TransportTensor
from fluxway.profiler.config import ProfilerConfig
from fluxway.profiler.runtime import ProfilerRuntimeFactory
from fluxway.profiler.wrappers import TracingDataPlaneSender
from fluxway.rpc.contracts import (
    DataPlaneSender,
    DeferredPayloadHandle,
    PayloadDeviceClass,
    PeerEndpointDescriptor,
    ReceiverIngressCompletion,
    TransportFrameEnvelope,
    TransportTelemetryAdapter,
    WorkerTransportContext,
)
from fluxway.rpc.primitives import (
    CudaDeviceFenceProvider,
    await_future_pinned,
    capture_cuda_events,
    materialize_deferred_segments,
    resolve_device_fence_provider,
)
from fluxway.rpc.registry import DataPlaneRegistry
from fluxway.rpc.transports.axon import (
    AxonDataPlane,
    AxonTransportConfig,
    AxonTransportPlugin,
    decode_batch_from_axon_raw,
    encode_batch_for_axon_raw,
    pack_heterogeneous_batch,
)
from fluxway.rpc.transports.ray.plasma import RayObjectRefSegment
from fluxway.rpc.transports.ray.rdt.config import RayRdtConfig
from fluxway.rpc.transports.ray.resolver import DEFAULT_EXTERNAL_SEGMENT_RESOLVER
from fluxway.transport.frame import (
    FrameFlag,
    PayloadRole,
    TensorEntryKind,
    TransportFrameBuilder,
    TransportFrameHeader,
)


def _make_header(
    payload_segments: tuple[Any, ...],
    *,
    roles: tuple[PayloadRole, ...] | None = None,
    step: int = 0,
    sender_spmd_index: int = 0,
) -> TransportFrameHeader:
    builder = TransportFrameBuilder(
        step=step,
        sender_spmd_index=sender_spmd_index,
        sender_rank=0,
        sender_world_size=1,
        flags=FrameFlag.TENSOR_TRANSFER,
    )
    entry_index = builder.add_tensor_transfer_entry(
        transfer_code=1,
        layout_state=0,
        tensor_kind=TensorEntryKind.TENSOR,
        expected_count=1,
        coherence_epoch=step,
    )
    effective_roles = (
        roles if roles is not None else (PayloadRole.VALUES,) * len(payload_segments)
    )
    for payload, role in zip(payload_segments, effective_roles, strict=True):
        builder.add_payload(
            entry_index,
            role,
            payload,
            valid_count=int(payload.shape[0]) if payload.shape else 1,
        )
    return builder.build().header


class _FakeCudaArray:
    """Deterministic CUDA DLPack payload for CPU Docker test execution."""

    def __init__(self, data: np.ndarray, *, device_id: int = 0, contig: bool = True):
        self._data = data
        self.dtype = data.dtype
        self.shape = data.shape
        self.nbytes = data.nbytes
        self._device_id = device_id
        self.flags = type("_Flags", (), {"c_contiguous": contig})()

    def __dlpack__(self, stream=None):
        return self._data.__dlpack__()

    def __dlpack_device__(self):
        return (2, self._device_id)  # DLDeviceType.CUDA


class _FakeJaxGpuArray(_FakeCudaArray):
    def __init__(self, data: np.ndarray, *, device_id: int = 0):
        super().__init__(data, device_id=device_id, contig=True)
        self.blocked_count = 0

    def block_until_ready(self):
        self.blocked_count += 1
        return self


class _MockAxonFuture:
    """Faithful model of MoFHeka/execution-ucx axon.future.AxonFuture."""

    __slots__ = ("_future", "_poll_fn")

    def __init__(self, future: asyncio.Future[Any], poll_fn) -> None:
        self._future = future
        self._poll_fn = poll_fn

    def get_asyncio_future(self) -> asyncio.Future[Any]:
        return self._future

    def done(self) -> bool:
        return self._future.done()

    def result(self) -> Any:
        return self._future.result()

    def __await__(self):
        self._poll_fn()
        if self._future.done():
            return self._future.result()
        return (yield from self._future.__await__())


def _build_mock_axon_module():
    """In-process mock mirroring execution-ucx/axon's exact Python binding contract."""
    runtimes_by_addr: dict[bytes, _MockAxonRuntime] = {}
    poll_calls = 0

    class _ParamType(IntEnum):
        VECTOR_INT32 = 1
        VECTOR_INT64 = 2
        VECTOR_UINT8 = 3

    class _PayloadType(IntEnum):
        UCX_BUFFER = 1
        UCX_BUFFER_VEC = 2
        NO_PAYLOAD = 3

    class _RpcRequestHeader:
        def __init__(self) -> None:
            self.function_id = 0
            self.session_id = 0
            self.request_id = 0
            self.workflow_id = 0
            self.params: list[Any] = []

        def AddParam(self, val: Any) -> None:
            self.params.append(val)

    def _poll_wake_queue() -> int:
        nonlocal poll_calls
        poll_calls += 1
        return poll_calls

    class _MockAxonRuntime:
        def __init__(self, worker_name: str, device: Any = None, timeout: int = 3000):
            self.worker_name = worker_name
            self.device = device
            self.timeout = timeout
            self.started = False
            self.stopped = False
            self.functions: dict[int, tuple[Any, Any, Any]] = {}
            self.peers: dict[str, _MockAxonRuntime] = {}
            self.addr = f"ucp://{worker_name}".encode()
            self.memory_policy_calls = 0
            self.invoke_raw_calls = 0

        def start(self) -> None:
            self.started = True
            runtimes_by_addr[self.addr] = self

        def stop(self) -> None:
            self.stopped = True
            runtimes_by_addr.pop(self.addr, None)

        def get_local_address(self) -> bytes:
            return self.addr

        def register_function_raw(
            self,
            *,
            function_id: int,
            function_name: str,
            param_types: list[Any],
            return_types: list[Any],
            input_payload_type: Any,
            return_payload_type: Any,
            callable: Any,
            memory_policy: Any = None,
            from_dlpack_fn: Any = None,
        ) -> None:
            del (
                function_name,
                param_types,
                return_types,
                input_payload_type,
                return_payload_type,
            )
            self.functions[function_id] = (callable, memory_policy, from_dlpack_fn)

        def register_function(
            self, fn: Any, function_id: int, function_name: str = ""
        ) -> None:
            del function_name
            self.functions[function_id] = (fn, None, None)

        async def connect_endpoint_async(
            self, ucp_address: bytes, worker_name: str
        ) -> int:
            self.peers[worker_name] = runtimes_by_addr[ucp_address]
            return len(self.peers)

        def invoke_raw(
            self,
            *,
            worker_name: str,
            request_header: _RpcRequestHeader,
            payload: Any = None,
        ) -> _MockAxonFuture:
            self.invoke_raw_calls += 1
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[Any] = loop.create_future()
            peer = self.peers[worker_name]
            fn, memory_policy, _from_dlpack = peer.functions[request_header.function_id]
            if memory_policy is not None and payload is not None:
                peer.memory_policy_calls += 1
                items = payload if isinstance(payload, list) else [payload]
                meta = [type("_Meta", (), {"shape": x.shape})() for x in items]
                memory_policy(meta)

            async def _dispatch() -> None:
                try:
                    res = await fn(*request_header.params, payload)
                except BaseException as exc:
                    if not fut.done():
                        fut.set_exception(exc)
                else:
                    if not fut.done():
                        fut.set_result(res)

            loop.create_task(_dispatch())
            return _MockAxonFuture(fut, _poll_wake_queue)

        def invoke(
            self,
            *args: Any,
            worker_name: str,
            session_id: int,
            function: int,
            workflow_id: int = 0,
        ) -> _MockAxonFuture:
            del session_id, workflow_id
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[Any] = loop.create_future()
            peer = self.peers[worker_name]
            fn, _, _ = peer.functions[function]

            async def _dispatch() -> None:
                try:
                    res = await fn(*args)
                except BaseException as exc:
                    if not fut.done():
                        fut.set_exception(exc)
                else:
                    if not fut.done():
                        fut.set_result(res)

            loop.create_task(_dispatch())
            return _MockAxonFuture(fut, _poll_wake_queue)

    class _MockAxonMod:
        ParamType = _ParamType
        PayloadType = _PayloadType
        RpcRequestHeader = _RpcRequestHeader
        AxonRuntime = _MockAxonRuntime
        _process_wake_queue = staticmethod(_poll_wake_queue)

        @staticmethod
        def cpu():
            return ("cpu",)

        @staticmethod
        def cuda(device_id: int = 0):
            return ("cuda", device_id)

        @staticmethod
        def get_poll_calls() -> int:
            return poll_calls

    return _MockAxonMod


def test_lazy_rdt_zero_import_tax():
    """Importing core fluxway.rpc must NOT import ray.rdt (0 load tax on Axon)."""
    code = (
        "import sys, fluxway.rpc; "
        "assert 'fluxway.rpc.transports.ray.rdt' not in sys.modules; "
        "assert 'fluxway.rpc.transports.ray.rdt.dataplane' not in sys.modules; "
        "assert 'fluxway.rpc.transports.ray.rdt.bridge' not in sys.modules; "
        "print('ZERO_TAX_OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert "ZERO_TAX_OK" in out


def test_heterogeneous_axon_raw_wire_roundtrip_zero_pickle():
    """Cuda VALUES + CPU RAGGED_LENGTHS/ORIGIN encode/decode zero-pickle with exact slot fidelity."""
    cuda_vals = _FakeCudaArray(np.arange(12, dtype=np.float32).reshape(4, 3))
    cpu_lengths = np.array([1, 2, 1], dtype=np.int32)
    cpu_origin = np.array([10, 20, 30], dtype=np.int64)
    segs1 = (cuda_vals, cpu_lengths, cpu_origin)
    hdr1 = _make_header(
        segs1,
        roles=(PayloadRole.VALUES, PayloadRole.RAGGED_LENGTHS, PayloadRole.ORIGIN),
        step=3,
        sender_spmd_index=5,
    )
    cuda_vals2 = _FakeCudaArray(np.ones((2, 3), dtype=np.float32))
    hdr2 = _make_header((cuda_vals2,), step=4, sender_spmd_index=5)

    frames = (
        TransportFrameEnvelope(header=hdr1, payload_segments=segs1),
        TransportFrameEnvelope(header=hdr2, payload_segments=(cuda_vals2,)),
    )
    packed = pack_heterogeneous_batch(
        frames,
        expected_device_class=PayloadDeviceClass.CUDA,
        allow_host_metadata_with_cuda=True,
    )
    assert len(packed.bulk_tensors) == 2
    assert len(packed.host_inline_segments) == 2

    wire_vecs = encode_batch_for_axon_raw(frames, packed, sender_spmd_index=5)
    sender_code, decoded = decode_batch_from_axon_raw(*wire_vecs, packed.bulk_tensors)

    assert sender_code == 5
    assert len(decoded) == 2
    assert decoded[0].payload_segments[0] is cuda_vals
    np.testing.assert_array_equal(decoded[0].payload_segments[1], cpu_lengths)
    np.testing.assert_array_equal(decoded[0].payload_segments[2], cpu_origin)
    assert decoded[1].payload_segments[0] is cuda_vals2
    np.testing.assert_array_equal(decoded[0].header.frame_i32, hdr1.frame_i32)
    np.testing.assert_array_equal(decoded[1].header.frame_i32, hdr2.frame_i32)


@pytest.mark.asyncio
async def test_axon_two_phase_endpoint_exchange_memory_policy_and_hive_anchor():
    """Full AxonServerEndpoint -> Descriptor -> Worker-Local Connect -> invoke_raw -> DeferredHandle."""
    axon_mod = _build_mock_axon_module()
    plugin = AxonTransportPlugin(axon_module=axon_mod)

    received_batches: list[tuple[TransportFrameEnvelope, ...]] = []
    received_controls: list[tuple[str, int, list[str], list[Any]]] = []
    released_handles: list[int] = []

    class _MockHiveDeferredHandle:
        def __init__(self, idx: int, value: Any) -> None:
            self._idx = idx
            self._value = value

        def materialize(self) -> Any:
            return self._value

        def release(self) -> None:
            released_handles.append(self._idx)

    class _MockHiveRetentionStrategy:
        def wrap_received_bulk(self, bulk: tuple[Any, ...]) -> tuple[Any, ...]:
            return tuple(_MockHiveDeferredHandle(i, x) for i, x in enumerate(bulk))

    async def on_raw_frames(
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> tuple[int, ...]:
        for f in frames:
            for s in f.payload_segments:
                assert isinstance(s, DeferredPayloadHandle)
            materialized = materialize_deferred_segments(f.payload_segments)
            for s in f.payload_segments:
                s.release()
            received_batches.append(
                (
                    TransportFrameEnvelope(
                        header=f.header, payload_segments=materialized
                    ),
                )
            )
        return tuple(range(len(frames)))

    async def on_control(op_name: str, step: int, names: list[str], values: list[Any]):
        received_controls.append((op_name, step, names, values))
        return "ctrl_ok"

    policy_called = 0

    def memory_policy_factory(_ctx: WorkerTransportContext):
        def _policy(metas):
            nonlocal policy_called
            policy_called += len(metas)
            return [np.zeros(m.shape, dtype=np.float32) for m in metas]

        return _policy

    srv_cfg = AxonTransportConfig(
        memory_policy_factory=memory_policy_factory,
        retention_strategy=_MockHiveRetentionStrategy(),
    )
    cli_cfg = AxonTransportConfig()

    srv_ep = plugin.create_server_endpoint(
        WorkerTransportContext(
            spmd_id="dst", rank=0, local_rank=0, tensor_device="cpu"
        ),
        srv_cfg,
    )
    cli_ep = plugin.create_server_endpoint(
        WorkerTransportContext(
            spmd_id="src", rank=0, local_rank=0, tensor_device="cpu"
        ),
        cli_cfg,
    )

    await srv_ep.start(on_raw_frames=on_raw_frames, on_control=on_control)
    await cli_ep.start(on_raw_frames=on_raw_frames, on_control=on_control)
    try:
        desc = srv_ep.export_descriptor(control_handle="fake_actor_handle")
        assert desc.transport_type == "axon"
        assert desc.endpoint_meta["worker_name"] == "fluxway_dst_0"
        assert desc.endpoint_meta["ucp_address"].startswith(b"ucp://")

        sender = await plugin.connect_peer(
            cli_ep, desc, sender_spmd_index=3, config=cli_cfg
        )
        assert isinstance(sender, AxonDataPlane)

        arr1 = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        arr2 = np.array([4.0, 5.0], dtype=np.float32)
        env = TransportFrameEnvelope(
            header=_make_header((arr1, arr2), step=7, sender_spmd_index=3),
            payload_segments=(arr1, arr2),
        )
        completion = await sender.receive_transport_frames((env,))
        assert completion.receiver_accepted is True
        assert completion.producer_retention_released is True
        assert completion.result == (0,)
        assert policy_called == 2
        assert released_handles == [0, 1]
        assert axon_mod.get_poll_calls() >= 1
        np.testing.assert_array_equal(received_batches[0][0].payload_segments[0], arr1)
        np.testing.assert_array_equal(received_batches[0][0].payload_segments[1], arr2)

        ctrl_res = await sender.receive_control("op_a", 7, ["lr"], [0.01])
        assert ctrl_res == "ctrl_ok"
        assert received_controls == [("op_a", 7, ["lr"], [0.01])]
    finally:
        await cli_ep.stop()
        await srv_ep.stop()


@pytest.mark.asyncio
async def test_await_future_pinned_zero_yield_and_cancel_safety():
    """AxonFuture fast-path resolves with 0 Task creation; slow-path pins across cancel."""
    loop = asyncio.get_running_loop()

    # 1. Zero-yield fast path
    f_fast = loop.create_future()
    polls = 0

    def poll_and_finish():
        nonlocal polls
        polls += 1
        if not f_fast.done():
            f_fast.set_result("fast_ok")

    af = _MockAxonFuture(f_fast, poll_and_finish)
    res = await await_future_pinned(
        af, pinned=object(), owner="Axon", method_name="invoke", poll_fn=poll_and_finish
    )
    assert res == "fast_ok" and polls == 1

    # 2. Native Future slow path cancellation safety (no create_task, payload stays pinned)
    f_slow = loop.create_future()

    class _PinObj:
        pass

    pin = _PinObj()
    wref = weakref.ref(pin)
    waiter = asyncio.create_task(
        await_future_pinned(
            _MockAxonFuture(f_slow, lambda: None),
            pinned=pin,
            owner="Axon",
            method_name="invoke",
        )
    )
    del pin
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.sleep(0)
    gc.collect()
    assert not waiter.done()
    assert not f_slow.cancelled()
    assert wref() is not None

    f_slow.set_result("settled")
    with pytest.raises(asyncio.CancelledError):
        await waiter
    gc.collect()
    assert wref() is None


@pytest.mark.asyncio
async def test_device_fence_provider_supports_jax_gpu_and_cpu_noop():
    """JAX GPU arrays are fenced via block_until_ready(); CPU links resolve None (0 cost)."""
    assert resolve_device_fence_provider(PayloadDeviceClass.CPU) is None

    jax_arr = _FakeJaxGpuArray(np.ones((4,), dtype=np.float32))
    events = capture_cuda_events((jax_arr,))
    assert len(events) == 1

    env = TransportFrameEnvelope(
        header=_make_header((jax_arr,)),
        payload_segments=(jax_arr,),
        producer_events=events,
    )
    provider = CudaDeviceFenceProvider()
    await provider.fence_frames((env,))
    assert jax_arr.blocked_count == 1


@pytest.mark.asyncio
async def test_profiler_ocp_custom_transport_telemetry_without_isinstance():
    """TracingDataPlaneSender dispatches via telemetry_adapter() with zero isinstance."""
    profiled_calls = 0

    class _CustomPluginSender(DataPlaneSender):
        def __init__(self, handle: Any, sender_spmd_index: int) -> None:
            self._handle = handle
            self._code = sender_spmd_index

        def telemetry_adapter(self) -> TransportTelemetryAdapter:
            return TransportTelemetryAdapter(
                clock_mode="axon",
                receive_frames_profiled=self._send_profiled,
            )

        async def _send_profiled(self, frames, recorder):
            nonlocal profiled_calls
            profiled_calls += 1
            assert recorder is not None
            return ReceiverIngressCompletion(
                type(
                    "_Res", (), {"native_hlc_physical_ns": 999, "native_hlc_logical": 2}
                )()
            )

        async def receive_transport_frames(self, frames):
            return ReceiverIngressCompletion("untraced_ok")

        async def receive_control(self, op_name, step, names, values):
            return "ctrl"

    factory = ProfilerRuntimeFactory.from_config(
        ProfilerConfig(trace_dir=".", run_id="ocp-test", record_on_start=True),
        process_name="worker/0",
    )
    wrapped = TracingDataPlaneSender(
        _CustomPluginSender(None, 0),
        factory.recorder,
        remote_spmd_id="dst",
        remote_rank=0,
    )
    env = TransportFrameEnvelope(
        header=_make_header((np.zeros(2, dtype=np.float32),)),
        payload_segments=(np.zeros(2, dtype=np.float32),),
    )
    res = await wrapped.receive_transport_frames((env,))
    assert profiled_calls == 1
    assert res.receiver_accepted is True


def test_ray_rdt_strict_fail_fast_no_fallback():
    """Collective RDT backends and non-contiguous tensors fail fast (no silent degradation)."""
    torch = pytest.importorskip("torch")
    from fluxway.rpc.transports.ray.rdt import (
        RayRdtCodec,
        validate_one_sided_rdt_backend,
    )

    with pytest.raises(ValueError, match="one-sided"):
        validate_one_sided_rdt_backend("nccl")
    with pytest.raises(ValueError, match="one-sided"):
        validate_one_sided_rdt_backend("gloo")

    # Non-contiguous tensor rejected without silent copy
    from fluxway.rpc.transports.ray.rdt import (
        to_rdt_torch_tensor as _to_rdt_torch_tensor,
    )

    non_contig_torch = torch.arange(12, dtype=torch.float32).reshape(3, 4).t()
    assert not non_contig_torch.is_contiguous()
    with pytest.raises(ValueError, match="contiguous"):
        _to_rdt_torch_tensor(non_contig_torch)

    non_contig_np = np.arange(12, dtype=np.float32).reshape(3, 4).T
    assert not non_contig_np.flags.c_contiguous
    with pytest.raises(ValueError, match="C-contiguous"):
        _to_rdt_torch_tensor(non_contig_np)

    # Uninitialized Ray fails fast on encode_batch
    if not ray.is_initialized():
        codec = RayRdtCodec(RayRdtConfig(rdt_backend="nixl", min_bytes=0))
        arr = np.arange(4, dtype=np.float32)
        env = TransportFrameEnvelope(
            header=_make_header((arr,)), payload_segments=(arr,)
        )
        with pytest.raises(RuntimeError, match="Ray to be initialized"):
            codec.encode_batch((env,), sender_events=())


@pytest.mark.asyncio
async def test_ray_rdt_topology_validates_runtime_on_both_ends(monkeypatch):
    pytest.importorskip("torch")
    from fluxway.rpc.transports.ray.rdt import config as rdt_config
    from fluxway.rpc.transports.ray.rdt.dataplane import RayRdtDataPlane

    monkeypatch.setattr(rdt_config, "_VALIDATED_RDT_RUNTIMES", {})
    manager = rdt_config.import_rdt_util().get_tensor_transport_manager("NIXL")
    failure = ModuleNotFoundError("No module named 'nixl'", name="nixl")
    initialize = Mock(side_effect=failure)
    monkeypatch.setattr(manager, "get_nixl_agent", initialize)

    config = RayRdtConfig()
    endpoint = DataPlaneRegistry.create_server_endpoint(
        "ray_rdt", WorkerTransportContext("receiver", 2, 0, "cpu"), config
    )
    peer = PeerEndpointDescriptor(
        "ray_rdt", "receiver", 2, object(), endpoint_meta={"rdt_backend": "NIXL"}
    )
    callbacks = {"on_raw_frames": AsyncMock(), "on_control": AsyncMock()}

    with pytest.raises(RuntimeError, match=r"NIXL.*receiver.*rank=2") as receive:
        await endpoint.start(**callbacks)
    assert receive.value.__cause__ is failure

    with pytest.raises(RuntimeError, match=r"NIXL.*sender to peer.*rank=2") as send:
        await DataPlaneRegistry.connect_peer(
            None, peer, sender_spmd_index=1, config=config
        )
    assert send.value.__cause__ is failure
    assert initialize.call_count == 2

    probe_threads = []
    monkeypatch.setattr(
        manager, "get_nixl_agent", lambda: probe_threads.append(get_ident())
    )
    links = await asyncio.gather(
        *(
            DataPlaneRegistry.connect_peer(
                None, peer, sender_spmd_index=code, config=config
            )
            for code in range(8)
        )
    )
    await endpoint.start(**callbacks)
    for link in links:
        assert isinstance(link, RayRdtDataPlane)
        assert link.backend == "NIXL"
    assert len(probe_threads) == 1
    assert probe_threads[0] != get_ident()


@pytest.mark.asyncio
async def test_ray_rdt_cuda_ipc_requires_a_ray_gpu(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "get_gpu_ids", list)
    endpoint = DataPlaneRegistry.create_server_endpoint(
        "ray_rdt",
        WorkerTransportContext("receiver", 0, 0, "cpu"),
        RayRdtConfig(rdt_backend="cuda_ipc"),
    )

    with pytest.raises(RuntimeError, match="CUDA_IPC.*receiver") as error:
        await endpoint.start(on_raw_frames=AsyncMock(), on_control=AsyncMock())
    assert "requires a CUDA device assigned by Ray" in str(error.value.__cause__)


@pytest.mark.asyncio
async def test_rdt_get_serializes_across_resolvers_and_bridge(monkeypatch):
    from ray.experimental import rdt

    from fluxway.rpc.transports.ray.rdt import RdtIngressAdapter, RayRdtSegmentSlice
    from fluxway.rpc.transports.ray.resolver import UnifiedExternalSegmentResolver

    first, second, third = (ray.ObjectRef.from_random() for _ in range(3))
    data = np.array([7], dtype=np.uint8)
    header = _make_header((data,))
    native = asyncio.get_running_loop().create_future()
    native.set_result(data)
    plasma = RayObjectRefSegment(cast(Any, native), "uint8", (1,), 1)

    def segment(ref):
        return RayRdtSegmentSlice(ref, 0, "numpy", "uint8", (1,), target_device="cpu")

    entered, release, overlap = Event(), Event(), Event()
    targets = []

    def set_target(ref, device):
        assert device == "cpu"
        if entered.is_set() and not release.is_set():
            overlap.set()
        targets.append(ref)

    def get(refs):
        (ref,) = refs
        assert targets[-1] == ref
        if ref == first:
            entered.set()
            assert release.wait(5)
            raise RuntimeError("failed RDT get")
        if not release.is_set():
            overlap.set()
        return [data]

    monkeypatch.setattr(rdt, "set_target_device_for_ref", set_target)
    monkeypatch.setattr(ray, "get", get)
    mixed = (TransportFrameEnvelope(header, (plasma, segment(first))),)
    blocked = asyncio.create_task(DEFAULT_EXTERNAL_SEGMENT_RESOLVER.resolve(mixed))
    assert await asyncio.to_thread(entered.wait, 5)
    resolver = UnifiedExternalSegmentResolver()
    pending = asyncio.gather(
        asyncio.to_thread(
            resolver.resolve_sync, (TransportFrameEnvelope(header, (segment(second),)),)
        ),
        RdtIngressAdapter(target_device="cpu").fetch(third),
    )
    try:
        plain = (TransportFrameEnvelope(header, (plasma,)),)
        resolved = await asyncio.wait_for(
            resolver.resolve(plain, batch_get=lambda refs: [data]), timeout=2
        )
        np.testing.assert_array_equal(resolved[0].payload_segments[0], data)
        assert not await asyncio.to_thread(overlap.wait, 0.1)
    finally:
        release.set()
    with pytest.raises(RuntimeError, match="failed RDT get"):
        await blocked
    frames, fetched = await asyncio.wait_for(pending, timeout=5)
    assert set(targets) == {first, second, third}
    np.testing.assert_array_equal(frames[0].payload_segments[0], data)
    np.testing.assert_array_equal(fetched, data)


@pytest.mark.asyncio
async def test_cuda_ipc_and_stateless_backends_bypass_nixl_fetch_executor(monkeypatch):
    from fluxway.rpc.transports.ray.rdt import RayRdtSegmentSlice, RdtIngressAdapter
    from fluxway.rpc.transports.ray.resolver import UnifiedExternalSegmentResolver

    nixl_ref, ipc_ref, bridge_ipc_ref = (ray.ObjectRef.from_random() for _ in range(3))
    data = np.array([9], dtype=np.uint8)
    header = _make_header((data,))
    entered, release = Event(), Event()

    def get(refs):
        (ref,) = refs
        if ref == nixl_ref:
            entered.set()
            assert release.wait(5)
        return [data]

    monkeypatch.setattr(ray, "get", get)
    resolver = UnifiedExternalSegmentResolver()
    nixl_env = (
        TransportFrameEnvelope(
            header,
            (
                RayRdtSegmentSlice(
                    nixl_ref, 0, "numpy", "uint8", (1,), rdt_backend="nixl"
                ),
            ),
        ),
    )
    ipc_env = (
        TransportFrameEnvelope(
            header,
            (
                RayRdtSegmentSlice(
                    ipc_ref, 0, "numpy", "uint8", (1,), rdt_backend="cuda_ipc"
                ),
            ),
        ),
    )
    blocked = asyncio.create_task(resolver.resolve(nixl_env))
    assert await asyncio.to_thread(entered.wait, 5)
    try:
        ipc_resolved, bridge_fetched = await asyncio.wait_for(
            asyncio.gather(
                resolver.resolve(ipc_env),
                RdtIngressAdapter(rdt_backend="cuda_ipc").fetch(bridge_ipc_ref),
            ),
            timeout=2,
        )
        np.testing.assert_array_equal(ipc_resolved[0].payload_segments[0], data)
        np.testing.assert_array_equal(bridge_fetched, data)
        with pytest.raises(ValueError, match="target_buffers count"):
            await asyncio.wait_for(
                RdtIngressAdapter().fetch([nixl_ref, ipc_ref], target_buffers=[data]),
                timeout=1,
            )
    finally:
        release.set()
    nixl_resolved = await asyncio.wait_for(blocked, timeout=5)
    np.testing.assert_array_equal(nixl_resolved[0].payload_segments[0], data)


@pytest.mark.asyncio
async def test_rdt_fetch_executor_dedicated_thread_and_cancellation_rollback(
    monkeypatch,
):
    torch = pytest.importorskip("torch")
    from fluxway.rpc.contracts import ReservedTargetSlice
    from fluxway.rpc.transports.ray.rdt import RayRdtSegmentSlice
    from fluxway.rpc.transports.ray.rdt import codec as rdt_codec
    from fluxway.rpc.transports.ray.resolver import UnifiedExternalSegmentResolver

    first, second = (ray.ObjectRef.from_random() for _ in range(2))
    buf = torch.zeros((2,), dtype=torch.float32)
    header = _make_header((np.zeros((2,), dtype=np.float32),))
    entered, release = Event(), Event()
    released_reservations: list[Any] = []
    seen_threads: set[int] = set()
    executed_refs: list[Any] = []

    class _Provider:
        def reserve_for_frame(
            self,
            header: TransportFrameHeader,
            *,
            prefer_torch_tensor: bool = False,
        ) -> dict[int, ReservedTargetSlice]:
            del header, prefer_torch_tensor
            return {
                0: ReservedTargetSlice(
                    payload_segment_index=0,
                    buffer=buf,
                    storage_owner=buf,
                    transfer_code=1,
                    step=0,
                    sender_rank=0,
                )
            }

        def release_reservations(
            self, reservations: Mapping[int, ReservedTargetSlice]
        ) -> None:
            released_reservations.append(dict(reservations))

    monkeypatch.setattr(rdt_codec, "_set_rdt_target_for_ref", lambda ref, targets: None)

    def fake_get(refs):
        (ref,) = refs
        seen_threads.add(get_ident())
        executed_refs.append(ref)
        if ref == first:
            entered.set()
            assert release.wait(5)
        return [[buf]]

    resolver = UnifiedExternalSegmentResolver()
    first_env = (
        TransportFrameEnvelope(
            header,
            (
                RayRdtSegmentSlice(
                    first,
                    0,
                    "torch",
                    "float32",
                    (2,),
                    supports_direct_target_buffers=True,
                    rdt_backend="nixl",
                ),
            ),
        ),
    )
    second_env = (
        TransportFrameEnvelope(
            header,
            (
                RayRdtSegmentSlice(
                    second,
                    0,
                    "torch",
                    "float32",
                    (2,),
                    supports_direct_target_buffers=True,
                    rdt_backend="nixl",
                ),
            ),
        ),
    )
    provider = _Provider()
    inflight = asyncio.create_task(
        resolver.resolve(first_env, batch_get=fake_get, placement_provider=provider)
    )
    assert await asyncio.to_thread(entered.wait, 5)
    queued = asyncio.create_task(
        resolver.resolve(second_env, batch_get=fake_get, placement_provider=provider)
    )
    await asyncio.sleep(0.02)
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(queued, timeout=1)

    inflight.cancel()
    await asyncio.sleep(0.02)
    assert not inflight.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(inflight, timeout=5)

    assert executed_refs == [first]
    assert len(seen_threads) == 1
    assert len(released_reservations) == 1
    assert 0 in released_reservations[0]


def test_unified_resolver_batches_plasma_and_rdt_in_single_get():
    """UnifiedExternalSegmentResolver deduplicates shared RDT batch refs and merges Plasma in 1 get."""
    torch = pytest.importorskip("torch")
    from fluxway.rpc.transports.ray.rdt import RayRdtSegmentSlice

    get_calls = 0

    def fake_get(refs: list[Any]) -> list[Any]:
        nonlocal get_calls
        get_calls += 1
        out: list[Any] = []
        for r in refs:
            if r == "plasma_ref":
                out.append(np.array([10, 20], dtype=np.int32).view(np.uint8))
            elif r == "rdt_batch_ref":
                out.append(
                    [
                        torch.tensor([1.0, 2.0], dtype=torch.float32),
                        torch.tensor([3.0, 4.0], dtype=torch.float32),
                    ]
                )
        return out

    plasma_seg = RayObjectRefSegment(
        object_ref=cast(Any, "plasma_ref"),
        dtype_name="int32",
        shape=(2,),
        nbytes=8,
    )
    rdt_s0 = RayRdtSegmentSlice(
        object_ref=cast(Any, "rdt_batch_ref"),
        batch_size=2,
        tensor_index=0,
        origin_framework="torch",
        dtype_name="float32",
        shape=(2,),
    )
    rdt_s1 = RayRdtSegmentSlice(
        object_ref=cast(Any, "rdt_batch_ref"),
        batch_size=2,
        tensor_index=1,
        origin_framework="numpy",
        dtype_name="float32",
        shape=(2,),
    )
    hdr = _make_header((np.zeros(2, dtype=np.float32),))
    frames = (
        TransportFrameEnvelope(header=hdr, payload_segments=(plasma_seg, rdt_s0)),
        TransportFrameEnvelope(header=hdr, payload_segments=(rdt_s1,)),
    )
    resolved = DEFAULT_EXTERNAL_SEGMENT_RESOLVER.resolve_sync(
        frames, batch_get=fake_get
    )
    assert get_calls == 1
    np.testing.assert_array_equal(resolved[0].payload_segments[0], [10, 20])
    assert isinstance(resolved[0].payload_segments[1], torch.Tensor)
    torch.testing.assert_close(
        resolved[0].payload_segments[1], torch.tensor([1.0, 2.0])
    )
    assert isinstance(resolved[1].payload_segments[0], np.ndarray)
    np.testing.assert_array_equal(resolved[1].payload_segments[0], [3.0, 4.0])


def test_real_ray_async_actor_batched_rdt_and_boundary_bridge_e2e():
    """Real multi-process Ray 2.61.0 test of:
    1. Batched One-Sided RayRdtDataPlane across Async Actors (Torch + JAX + NumPy + inline meta)
    2. RdtEgressAdapter (ConsumerLease <-> wait_tensor_freed) + RdtIngressAdapter
    3. SyncRdtProxyActor creation
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("jax")
    from ray.experimental.rdt import (
        CommunicatorMetadata,
        TensorTransportManager,
        TensorTransportMetadata,
    )
    from ray.experimental.rdt.util import register_tensor_transport

    @dataclass
    class _LoopbackMeta(TensorTransportMetadata):
        tensor_meta: list[Any]
        tensor_device: str | None = None
        raw_bytes: list[bytes] = field(default_factory=list)
        shapes: list[tuple[int, ...]] = field(default_factory=list)
        dtypes: list[str] = field(default_factory=list)

    @dataclass
    class _LoopbackComm(CommunicatorMetadata):
        pass

    class _OneSidedLoopbackTransport(TensorTransportManager):
        def tensor_transport_backend(self) -> str:
            return "FLUXWAY_TEST_RDT"

        @staticmethod
        def is_one_sided() -> bool:
            return True

        @staticmethod
        def can_abort_transport() -> bool:
            return False

        def actor_has_tensor_transport(self, actor) -> bool:
            return True

        def extract_tensor_transport_metadata(self, obj_id, rdt_object):
            raw, shapes, dtypes = [], [], []
            for t in rdt_object:
                raw.append(t.contiguous().numpy().tobytes())
                shapes.append(tuple(t.shape))
                dtypes.append(str(t.dtype).replace("torch.", ""))
            return _LoopbackMeta(
                tensor_meta=[(tuple(t.shape), t.dtype) for t in rdt_object],
                tensor_device="cpu",
                raw_bytes=raw,
                shapes=shapes,
                dtypes=dtypes,
            )

        def get_communicator_metadata(
            self, src_actor: Any, dst_actor: Any, backend: str | None = None
        ) -> CommunicatorMetadata:
            del src_actor, dst_actor, backend
            return _LoopbackComm()

        def recv_multiple_tensors(
            self,
            obj_id,
            tensor_transport_metadata,
            communicator_metadata,
            target_buffers=None,
        ):
            out: list[Any] = []
            for b, s, d in zip(
                tensor_transport_metadata.raw_bytes,
                tensor_transport_metadata.shapes,
                tensor_transport_metadata.dtypes,
                strict=True,
            ):
                dt = getattr(torch, d)
                out.append(torch.frombuffer(bytearray(b), dtype=dt).reshape(s))
            return out

        def send_multiple_tensors(
            self, tensors, tensor_transport_metadata, communicator_metadata
        ):
            raise NotImplementedError

        def garbage_collect(self, obj_id, tensor_transport_meta, tensors):
            pass

        def abort_transport(self, obj_id, communicator_metadata):
            pass

    def _ensure_registered() -> None:
        try:
            register_tensor_transport(
                "FLUXWAY_TEST_RDT", ["cpu"], _OneSidedLoopbackTransport, torch.Tensor
            )
        except ValueError:
            pass

    started_here = not ray.is_initialized()
    if started_here:
        ray.init(ignore_reinit_error=True, num_cpus=2)
    try:
        _ensure_registered()

        @ray.remote
        class _RdtAsyncWorker:
            def __init__(self) -> None:
                _ensure_registered()
                # Ensure RayRdtSegmentSlice decoder is registered in worker process.
                import fluxway.rpc.transports.ray.rdt  # noqa: F401

            async def receive_transport_frames(
                self, frames: tuple[TransportFrameEnvelope, ...]
            ) -> dict[str, Any]:
                from fluxway.rpc.transports.ray.rdt import RayRdtSegmentSlice

                # Verify batched single ObjectRef across all frames!
                unique_refs = {
                    seg.object_ref
                    for f in frames
                    for seg in f.payload_segments
                    if isinstance(seg, RayRdtSegmentSlice)
                }
                resolved = await DEFAULT_EXTERNAL_SEGMENT_RESOLVER.resolve(frames)
                f0_s0, f0_s1 = resolved[0].payload_segments
                f1_s0 = resolved[1].payload_segments[0]
                return {
                    "unique_ref_count": len(unique_refs),
                    "f0_s0_type": type(f0_s0).__name__,
                    "f0_s0_sum": float(f0_s0.sum()),
                    "f0_s1_inline": f0_s1.tolist(),
                    "f1_s0_type": type(f1_s0).__name__,
                    "f1_s0_sum": float(f1_s0.sum()),
                }

            async def send_via_ray_rdt(self, peer_handle: Any) -> dict[str, Any]:
                import jax.numpy as jnp

                cfg = RayRdtConfig(
                    rdt_backend="fluxway_test_rdt",
                    min_bytes=16,
                    strict_wait_freed=True,
                    wait_freed_timeout_s=10.0,
                )
                dp = DataPlaneRegistry.create(
                    "ray_rdt",
                    peer_handle,
                    sender_spmd_index=1,
                    transport_config=cfg,
                )
                t_torch = torch.arange(16, dtype=torch.float32)  # 64B -> RDT
                small_meta = np.array([1, 2], dtype=np.int32)  # 8B -> inline
                t_jax = jnp.arange(
                    8, dtype=jnp.float32
                )  # 32B -> RDT (DLPack zero-copy)

                def _local_header(
                    segs: tuple[Any, ...], step: int
                ) -> TransportFrameHeader:
                    b = TransportFrameBuilder(
                        step=step,
                        sender_spmd_index=1,
                        sender_rank=0,
                        sender_world_size=1,
                        flags=FrameFlag.TENSOR_TRANSFER,
                    )
                    ei = b.add_tensor_transfer_entry(
                        transfer_code=1,
                        layout_state=0,
                        tensor_kind=TensorEntryKind.TENSOR,
                        expected_count=1,
                        coherence_epoch=step,
                    )
                    for seg in segs:
                        b.add_payload(
                            ei,
                            PayloadRole.VALUES,
                            seg,
                            valid_count=int(seg.shape[0]) if seg.shape else 1,
                        )
                    return b.build().header

                env0 = TransportFrameEnvelope(
                    header=_local_header((t_torch, small_meta), step=0),
                    payload_segments=(t_torch, small_meta),
                )
                env1 = TransportFrameEnvelope(
                    header=_local_header((t_jax,), step=1),
                    payload_segments=(t_jax,),
                )
                comp = await dp.receive_transport_frames((env0, env1))
                assert comp.receiver_accepted is True
                assert comp.producer_retention_released is True
                return comp.result

            async def ingest_external_rdt_nested(
                self, ref_box: list[Any]
            ) -> tuple[str, float]:
                from fluxway.rpc.transports.ray.rdt import RdtIngressAdapter

                ingress = RdtIngressAdapter(target_framework="jax")
                tt = await ingress.fetch(
                    ref_box[0], wrap_transport_tensor=True, source_step=9
                )
                assert isinstance(tt, TransportTensor)
                assert tt.source_step == 9
                return type(tt.flat_values).__name__, float(tt.flat_values.sum())

            async def ingest_external_rdt_toplevel(
                self, tensor: Any
            ) -> tuple[str, float]:
                from fluxway.rpc.transports.ray.rdt import RdtIngressAdapter

                ingress = RdtIngressAdapter(target_framework="jax")
                tt = ingress.adopt(tensor, wrap_transport_tensor=True, source_step=10)
                assert isinstance(tt, TransportTensor)
                assert tt.source_step == 10
                return type(tt.flat_values).__name__, float(tt.flat_values.sum())

            async def export_via_bridge(
                self, peer_handle: Any
            ) -> tuple[str, float, str, float, int, int]:
                from fluxway.rpc.transports.ray.rdt import RdtEgressAdapter

                egress = RdtEgressAdapter(
                    rdt_backend="fluxway_test_rdt",
                    wait_freed_timeout_s=10.0,
                )
                tt = TransportTensor(torch.arange(10, dtype=torch.float32))
                handle = await egress.export(tt)
                leases_while_exported = tt._active_consumer_leases
                # Both nested ObjectRef fetch AND top-level Ray auto-deref work cleanly!
                (
                    fw_nested,
                    total_nested,
                ) = await peer_handle.ingest_external_rdt_nested.remote(
                    [handle.object_ref]
                )
                (
                    fw_top,
                    total_top,
                ) = await peer_handle.ingest_external_rdt_toplevel.remote(
                    handle.object_ref
                )
                await handle.finalize()
                leases_after_finalize = tt._active_consumer_leases
                return (
                    fw_nested,
                    total_nested,
                    fw_top,
                    total_top,
                    leases_while_exported,
                    leases_after_finalize,
                )

        actor_cls: Any = _RdtAsyncWorker
        sender_actor = actor_cls.remote()
        recv_actor = actor_cls.remote()

        # 1. Batched RayRdtDataPlane end-to-end across Async Actors
        rdt_res = ray.get(sender_actor.send_via_ray_rdt.remote(recv_actor))
        assert rdt_res["unique_ref_count"] == 1
        assert rdt_res["f0_s0_type"] == "Tensor"
        assert rdt_res["f0_s0_sum"] == pytest.approx(120.0)
        assert rdt_res["f0_s1_inline"] == [1, 2]
        assert "Array" in rdt_res["f1_s0_type"]  # jax.Array restored zero-copy!
        assert rdt_res["f1_s0_sum"] == pytest.approx(28.0)

        # 2. External RdtEgressAdapter (ConsumerLease <-> wait_tensor_freed) + RdtIngressAdapter
        (
            fw_nested,
            total_nested,
            fw_top,
            total_top,
            leases_during,
            leases_after,
        ) = ray.get(sender_actor.export_via_bridge.remote(recv_actor))
        assert "Array" in fw_nested
        assert total_nested == pytest.approx(45.0)
        assert "Array" in fw_top
        assert total_top == pytest.approx(45.0)
        assert leases_during == 1
        assert leases_after == 0

        # 3. SyncRdtProxyActor creation for external collective interop
        from fluxway.rpc.transports.ray.rdt import create_sync_rdt_proxy_class

        proxy_cls = create_sync_rdt_proxy_class("gloo")
        proxy = proxy_cls.remote()
        assert ray.get(proxy.stage_from_ref.remote("k1", torch.ones(4))) == 1
        assert ray.get(proxy.staged_keys.remote()) == ["k1"]
        ray.kill(proxy)
        ray.kill(sender_actor)
        ray.kill(recv_actor)
    finally:
        if started_here:
            ray.shutdown()


def test_transport_options_fail_fast_rdt_default_and_axon_header_bounds():
    import sys
    from fluxway.rpc.contracts import extract_transport_options
    from fluxway.rpc.registry import DataPlaneRegistry
    from fluxway.rpc.transports.axon import decode_headers_from_axon_raw
    from fluxway.rpc.transports.ray.rdt import RayRdtTransportPlugin

    with pytest.raises(ValueError, match="Unknown"):
        extract_transport_options(
            {"unknown_opt": 123},
            None,
            allowed_keys=frozenset({"timeout_ms"}),
            transport_name="axon",
        )

    rdt_cfg = RayRdtTransportPlugin().build_config(
        legacy_object_store_threshold_bytes=2 * 1024 * 1024
    )
    assert rdt_cfg.min_bytes == 64 * 1024

    DataPlaneRegistry.register_lazy_plugin("__lazy_no_import__", "no_such_module_abc")
    try:
        assert DataPlaneRegistry.has_plugin("__lazy_no_import__") is True
        assert "no_such_module_abc" not in sys.modules
    finally:
        DataPlaneRegistry._lazy_loaders.pop("__lazy_no_import__", None)

    with pytest.raises(ValueError, match="meta_i32"):
        decode_headers_from_axon_raw(
            np.array([0, 1], dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int64),
        )


def test_transport_host_policies_and_rdt_numpy_cuda_placed():
    from types import SimpleNamespace
    from unittest.mock import patch

    from fluxway.rpc.transports.axon import AxonDataPlane
    from fluxway.rpc.transports.local import LocalWorkerDataPlane
    from fluxway.rpc.transports.ray.rdt import RayRdtDataPlane, RayRdtSegmentSlice
    from fluxway.rpc.transports.ray.rdt.codec import _decode_rdt_placed_slice

    local_dp = LocalWorkerDataPlane(
        SimpleNamespace(
            receive_transport_frames=lambda x: x, receive_control=lambda *a: None
        ),
        sender_spmd_index=0,
    )
    assert local_dp.preserve_host_payloads is True

    axon_cpu = AxonDataPlane(
        SimpleNamespace(
            payload_device_class="cpu",
            completion_mode="receiver_success",
            invoke_transport_frames=lambda *a: None,
        ),
        sender_spmd_index=0,
    )
    axon_cuda = AxonDataPlane(
        SimpleNamespace(
            payload_device_class="cuda",
            completion_mode="receiver_success",
            invoke_transport_frames=lambda *a: None,
        ),
        sender_spmd_index=0,
    )
    assert axon_cpu.preserve_host_payloads is True
    assert axon_cuda.preserve_host_payloads is False

    rdt_nixl = RayRdtDataPlane.__new__(RayRdtDataPlane)
    rdt_nixl._rdt_codec = cast(Any, SimpleNamespace(backend="NIXL"))
    rdt_nixl.preserve_host_payloads = rdt_nixl._rdt_codec.backend != "CUDA_IPC"
    rdt_cuda_ipc = RayRdtDataPlane.__new__(RayRdtDataPlane)
    rdt_cuda_ipc._rdt_codec = cast(Any, SimpleNamespace(backend="CUDA_IPC"))
    rdt_cuda_ipc.preserve_host_payloads = rdt_cuda_ipc._rdt_codec.backend != "CUDA_IPC"
    assert rdt_nixl.preserve_host_payloads is True
    assert rdt_cuda_ipc.preserve_host_payloads is False

    fake_cuda = SimpleNamespace(is_cuda=True)
    seg = RayRdtSegmentSlice(
        object_ref=cast(Any, object()),
        tensor_index=0,
        origin_framework="numpy",
        dtype_name="float32",
        shape=(2, 2),
        batch_size=1,
        supports_direct_target_buffers=True,
    )
    with patch(
        "fluxway.rpc.transports.ray.rdt.codec.is_torch_tensor", return_value=True
    ):
        decoded_cuda = _decode_rdt_placed_slice(seg, [fake_cuda])
    assert decoded_cuda is fake_cuda


def test_torch_backend_host_scope_and_rdt_cpu_placed():
    torch = pytest.importorskip("torch")
    from fluxway.common.tensor.backend import TorchBackend
    from fluxway.rpc.transports.ray.rdt.codec import (
        RayRdtSegmentSlice,
        _decode_rdt_placed_slice,
    )

    tb = TorchBackend()
    with tb.host_scope():
        assert tb.default_device == "cpu"

    seg = RayRdtSegmentSlice(
        object_ref=cast(Any, object()),
        tensor_index=0,
        origin_framework="numpy",
        dtype_name="float32",
        shape=(2, 2),
        batch_size=1,
        supports_direct_target_buffers=True,
    )
    cpu_buf = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    decoded_cpu = _decode_rdt_placed_slice(seg, [cpu_buf])
    assert isinstance(decoded_cpu, np.ndarray)
    assert decoded_cpu.ctypes.data == cpu_buf.data_ptr()


def test_jax_backend_host_scope():
    pytest.importorskip("jax")
    from fluxway.common.tensor.backend import JaxBackend

    jb = JaxBackend()
    with jb.host_scope():
        assert jb.default_device == "cpu"


def test_top_level_fluxway_public_api_exports():
    import ast
    import os
    import types
    from pathlib import Path

    import fluxway as fw
    import fluxway.control_plane
    import fluxway.spmd_runtime.coordinator
    import fluxway.spmd_runtime.worker
    from fluxway.common.graph import (
        decorators as graph_decorators,
        policy as graph_policy,
    )

    for attr in (
        "Control",
        "ControlFlow",
        "Data",
        "DataFlow",
        "spmd",
        "spmd_source",
        "get_spmd_config",
        "OperatorContext",
        "get_current_context",
        "operator_context",
        "FunctionalGraph",
        "compile_graph",
        "DeviceMesh",
        "UnitRouting",
        "WholeUnitRouting",
        "P",
        "PartitionStrategy",
        "ShardingConfig",
        "ShardingSpec",
        "IndexedChunkPartition",
        "IndexedModuloPartition",
        "TransportTensor",
        "SymmetryReceipt",
        "IndexDescriptor",
        "IndexMorphology",
        "IndexPattern",
        "ContinuousIndex",
        "ExplicitIndex",
        "RaggedIndex",
        "AsyncPolicy",
        "SchedulePolicy",
        "StatePolicy",
        "InputBarrierConfig",
        "StandardInputBarrierConfig",
        "PeriodicInputBarrierConfig",
        "AsyncStepConfig",
        "CheckpointConfig",
        "HeartbeatConfig",
        "RestoreOptions",
        "SourceControlConfig",
        "TensorBackendRegistration",
        "TensorBackendRegistry",
        "configure_worker_backend",
        "get_backend",
        "set_backend",
        "use_backend",
        "get_logger",
        "checkpoint",
        "profiler",
        "reader",
    ):
        assert hasattr(fw, attr), f"Missing top-level export fluxway.{attr}"
        assert attr in fw.__all__, f"Missing {attr!r} in fluxway.__all__"

    for policy_attr in (
        "AsyncPolicy",
        "SchedulePolicy",
        "StatePolicy",
        "InputBarrierConfig",
        "StandardInputBarrierConfig",
        "PeriodicInputBarrierConfig",
    ):
        assert getattr(fw, policy_attr) is getattr(graph_policy, policy_attr)

    assert fw.spmd is graph_decorators.spmd
    assert callable(fw.spmd)

    subpackage_facades = {"checkpoint", "monitoring", "profiler", "reader"}
    assert fw.__file__ is not None
    pkg_dir = os.path.dirname(fw.__file__)
    subnames = {
        name[:-3] if name.endswith(".py") else name
        for name in os.listdir(pkg_dir)
        if not name.startswith("_")
        and (os.path.isdir(os.path.join(pkg_dir, name)) or name.endswith(".py"))
    }
    assert (subnames & set(fw.__all__)) == subpackage_facades
    for attr in fw.__all__:
        if attr not in subpackage_facades:
            assert not isinstance(getattr(fw, attr), types.ModuleType), (
                f"fluxway.{attr} was shadowed by a module"
            )

    spmd_runtime_init = Path(pkg_dir) / "spmd_runtime" / "__init__.py"
    init_tree = ast.parse(spmd_runtime_init.read_text(encoding="utf-8"))
    init_imports = [
        node
        for node in ast.walk(init_tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
    ]
    assert not init_imports, (
        "fluxway/spmd_runtime/__init__.py must stay import-free to preserve "
        "unidirectional coordinator -> worker layering"
    )

    monkeypatch = pytest.MonkeyPatch()
    try:
        sentinel_op_mgr = object()
        sentinel_worker = object()
        monkeypatch.setattr(
            "fluxway.spmd_runtime.worker.worker.OperatorManager", sentinel_op_mgr
        )
        monkeypatch.setattr(
            "fluxway.spmd_runtime.coordinator.executor.ray_executor.SPMDWorker",
            sentinel_worker,
        )
        assert fw.spmd is graph_decorators.spmd
    finally:
        monkeypatch.undo()
