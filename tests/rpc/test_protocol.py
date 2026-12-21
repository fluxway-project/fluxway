from collections.abc import Callable, Sequence
from typing import Any, cast

import numpy as np
import asyncio
import pytest
import ray

from fluxway.common.tensor.backend import ensure_cpu_serializable
from fluxway.rpc import (
    AxonDataPlane,
    DataPlaneRegistry,
    PayloadDeviceClass,
    RayPlasmaDataPlane,
    TransportFrameEnvelope,
)
from fluxway.rpc.contracts import (
    payload_device_class,
    validate_payload_segments_device_class,
)
from fluxway.rpc.transports.ray.base import _await_ray_object_ref
from fluxway.transport.frame import (
    FrameFlag,
    PayloadRole,
    TensorEntryKind,
    TransportFrameBuilder,
    TransportFrameHeader,
)


def _make_header(payload_segments: Sequence[Any]) -> TransportFrameHeader:
    builder = TransportFrameBuilder(
        step=0,
        sender_spmd_index=0,
        sender_rank=0,
        sender_world_size=1,
        flags=FrameFlag.TENSOR_TRANSFER,
    )
    entry_index = builder.add_tensor_transfer_entry(
        transfer_code=0,
        layout_state=0,
        tensor_kind=TensorEntryKind.TENSOR,
        expected_count=1,
        coherence_epoch=0,
    )
    for payload in payload_segments:
        builder.add_payload(
            entry_index,
            PayloadRole.VALUES,
            payload,
            valid_count=payload.shape[0],
        )
    return builder.build().header


class _CudaArrayInterfaceOnlyPayload:
    dtype = np.dtype(np.float32)
    __cuda_array_interface__ = {
        "shape": (1,),
        "typestr": "<f4",
        "data": (1, False),
        "version": 3,
    }


class _DLPackOnlyPayload:
    dtype = np.dtype(np.float32)
    shape = (1,)

    def __dlpack__(self, stream=None):
        return object()


class _DLPackCpuPayload(_DLPackOnlyPayload):
    def __dlpack_device__(self):
        return (1, 0)


class _DLPackCudaPayload(_DLPackOnlyPayload):
    def __dlpack_device__(self):
        return (2, 0)


def test_registry():
    class MockHandle:
        pass

    handle = MockHandle()
    dp = DataPlaneRegistry.create("ray", handle, sender_spmd_index=0)
    assert isinstance(dp, RayPlasmaDataPlane)


def test_registry_creates_axon_data_plane():
    class MockHandle:
        payload_device_class = "cpu"
        completion_mode = "receiver_success"

        async def invoke_transport_frames(
            self, frames, payload_device_class, sender_spmd_index
        ):
            return True

        async def invoke_control(self, op_name, step, names, values, sender_spmd_index):
            return True

    dp = DataPlaneRegistry.create("axon", MockHandle(), sender_spmd_index=0)
    assert isinstance(dp, AxonDataPlane)


def test_axon_data_plane_requires_explicit_receiver_success_completion_mode():
    class MissingCompletionMode:
        payload_device_class = "cpu"

    with pytest.raises(TypeError, match="completion_mode"):
        AxonDataPlane(MissingCompletionMode(), sender_spmd_index=0)

    class SendEnqueuedHandle:
        payload_device_class = "cpu"
        completion_mode = "send_enqueued"

    with pytest.raises(ValueError, match="receiver_success"):
        AxonDataPlane(SendEnqueuedHandle(), sender_spmd_index=0)


def test_ensure_cpu_serializable():
    # Test 1: normal array (should pass through)
    a = np.array([1, 2, 3])
    b = ensure_cpu_serializable(a)
    assert a is b

    # Test 2: memory view without owndata
    # create a large array and take a view
    base = np.zeros(1000)
    view = base[10:20]

    assert not view.flags.owndata

    fixed = ensure_cpu_serializable(view)

    assert fixed is not view
    assert fixed.flags.owndata
    assert np.array_equal(fixed, view)


@pytest.fixture
def ray_reply(monkeypatch):
    class Reply(asyncio.Future):
        pass

    monkeypatch.setattr(ray, "ObjectRef", Reply)
    return Reply


@pytest.mark.asyncio
async def test_ray_actor_data_plane_sends_header_and_payload_buffers(ray_reply):
    class RemoteMethod:
        def __init__(self):
            self.args = None

        def remote(self, *args):
            self.args = args
            reply = ray_reply()
            reply.set_result(True)
            return reply

    class MockHandle:
        def __init__(self):
            self.receive_transport_frames = RemoteMethod()

    handle = MockHandle()
    adapter = RayPlasmaDataPlane(handle, sender_spmd_index=7)
    ids = np.array([2**40], dtype=np.uint64)
    emb = np.arange(4, dtype=np.float32)
    payload_segments = (ids, emb)
    header = _make_header(payload_segments)
    await adapter.receive_transport_frames(
        (
            TransportFrameEnvelope(
                header=header,
                payload_segments=payload_segments,
            ),
        )
    )

    args = handle.receive_transport_frames.args
    assert args is not None
    frames = args[0]
    assert len(frames) == 1
    assert frames[0].header is header
    assert isinstance(frames[0].header, TransportFrameHeader)
    assert isinstance(frames[0].payload_segments[0], np.ndarray)
    assert isinstance(frames[0].payload_segments[1], np.ndarray)
    assert frames[0].payload_segments[0].dtype == np.uint64
    assert not any(
        isinstance(arg, (str, list, dict))
        for frame in frames
        for arg in frame.payload_segments
    )


def test_payload_device_class_detects_cpu_cuda_and_dlpack_cpu():
    assert payload_device_class(np.zeros(1, dtype=np.float32)) is PayloadDeviceClass.CPU
    assert payload_device_class(_DLPackCudaPayload()) is PayloadDeviceClass.CUDA
    assert payload_device_class(_DLPackCpuPayload()) is PayloadDeviceClass.CPU


def test_payload_device_class_rejects_unverifiable_dlpack_payload():
    for payload in (_DLPackOnlyPayload(), _CudaArrayInterfaceOnlyPayload()):
        with pytest.raises(TypeError, match="__dlpack_device__"):
            payload_device_class(payload)


def test_payload_device_class_rejects_non_tensor_dlpack_object():
    class DLPackObjectWithoutTensorMetadata:
        def __dlpack__(self, stream=None):
            return object()

        def __dlpack_device__(self):
            return (1, 0)

    with pytest.raises(TypeError, match="dtype and shape"):
        payload_device_class(DLPackObjectWithoutTensorMetadata())


def test_payload_device_class_does_not_export_dlpack_capsule():
    class InstrumentedDLPackTensor:
        dtype = np.dtype(np.float32)
        shape = (1,)

        def __init__(self):
            self.device_queries = 0

        def __dlpack__(self, stream=None):
            raise AssertionError("classification must not export a DLPack capsule")

        def __dlpack_device__(self):
            self.device_queries += 1
            return (1, 0)

    payload = InstrumentedDLPackTensor()

    assert payload_device_class(payload) is PayloadDeviceClass.CPU
    assert payload.device_queries == 1


def test_validate_payload_iov_device_class_rejects_mixed_payloads():
    with pytest.raises(ValueError, match="must share one device class"):
        validate_payload_segments_device_class(
            (np.zeros(1, dtype=np.float32), _DLPackCudaPayload())
        )


def test_validate_payload_iov_device_class_rejects_destination_mismatch():
    with pytest.raises(ValueError, match="source=cpu destination=cuda"):
        validate_payload_segments_device_class(
            (np.zeros(1, dtype=np.float32),),
            expected_device_class=PayloadDeviceClass.CUDA,
        )


@pytest.mark.asyncio
async def test_axon_data_plane_validates_and_invokes_flat_payload_iovs():
    class MockHandle:
        payload_device_class = "cpu"
        completion_mode = "receiver_success"

        def __init__(self):
            self.args = None

        async def invoke_transport_frames(
            self, frames, payload_device_class, sender_spmd_index
        ):
            self.args = (frames, payload_device_class, sender_spmd_index)
            return True

    handle = MockHandle()
    adapter = AxonDataPlane(handle, sender_spmd_index=11)
    ids = np.array([2**40], dtype=np.uint64)
    emb = np.arange(4, dtype=np.float32)
    payload_segments = (ids, emb)
    header = _make_header(payload_segments)

    result = await adapter.receive_transport_frames(
        (TransportFrameEnvelope(header=header, payload_segments=payload_segments),)
    )

    assert result.result is True
    assert handle.args is not None
    assert handle.args[0][0].header is header
    assert handle.args[1] == "cpu"
    assert handle.args[2] == 11
    assert handle.args[0][0].payload_segments[0] is ids
    assert handle.args[0][0].payload_segments[1] is emb


@pytest.mark.asyncio
async def test_axon_data_plane_rejects_payload_before_invoking_handle():
    class MockHandle:
        payload_device_class = "cuda"
        completion_mode = "receiver_success"

        def __init__(self):
            self.called = False

        async def invoke_transport_frames(
            self, frames, payload_device_class, sender_spmd_index
        ):
            self.called = True
            return True

    handle = MockHandle()
    adapter = AxonDataPlane(handle, sender_spmd_index=0)
    payload_segments = (
        np.zeros(1, dtype=np.float32),
        np.ones(1, dtype=np.float32),
    )

    with pytest.raises(ValueError, match="source=cpu destination=cuda"):
        await adapter.receive_transport_frames(
            (
                TransportFrameEnvelope(
                    header=_make_header(payload_segments),
                    payload_segments=payload_segments,
                ),
            )
        )
    assert handle.called is False


@pytest.mark.asyncio
async def test_ray_object_ref_wait_yields_to_owner_loop(ray_reply):
    ref = ray_reply()
    asyncio.get_running_loop().call_soon(ref.set_result, True)
    assert await _await_ray_object_ref(ref) is True


@pytest.mark.asyncio
async def test_ray_actor_data_plane_receive_control_awaits_object_ref(
    ray_reply, monkeypatch
):
    result = {"accepted": True}
    ref = ray_reply()

    class RemoteMethod:
        def remote(self, *args):
            assert args == ("update", 3, ["weight"], [result])
            return ref

    class MockHandle:
        receive_control = RemoteMethod()

    adapter = RayPlasmaDataPlane(MockHandle(), sender_spmd_index=0)
    ref.set_result(result)
    assert await adapter.receive_control("update", 3, ["weight"], [result]) is result

    ref = ray_reply()
    failure = RuntimeError("control RPC failed")
    ref.set_exception(failure)
    with pytest.raises(RuntimeError) as error:
        await adapter.receive_control("update", 3, ["weight"], [result])
    assert error.value is failure

    ref = ray_reply()
    cancelled_refs = []
    monkeypatch.setattr(
        ray,
        "cancel",
        lambda received_ref, force: cancelled_refs.append((received_ref, force)),
    )
    task = asyncio.create_task(
        adapter.receive_control("update", 3, ["weight"], [result])
    )
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancelled_refs == [(ref, False)]


def test_ensure_cpu_serializable_handles_extended_numpy_and_torch_dtypes():
    import pickle
    from fluxway.common.tensor.dlpack import (
        ensure_cpu_serializable,
        ensure_dlpack_compatible_ndarray,
    )
    from fluxway.common.tensor.dtype import DTypeRegistry

    for dtype_name in (
        "uint8",
        "int8",
        "uint16",
        "int16",
        "complex64",
        "complex128",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
    ):
        spec = DTypeRegistry.resolve(dtype_name)
        dt = spec.numpy_dtype
        raw = (
            np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=dt)
            if spec.is_complex
            else np.array([1, 2], dtype=dt)
        )
        ser = ensure_cpu_serializable(ensure_dlpack_compatible_ndarray(raw))
        assert ser.dtype == dt
        assert payload_device_class(ser) is PayloadDeviceClass.CPU
        roundtripped = pickle.loads(pickle.dumps(ser))
        assert roundtripped.dtype == dt
        np.testing.assert_array_equal(roundtripped.view(np.uint8), raw.view(np.uint8))

    torch = pytest.importorskip("torch")
    for td_name in ("uint8", "int8", "complex64", "bfloat16", "float8_e4m3fn"):
        spec = DTypeRegistry.resolve(td_name)
        assert spec.torch_attr is not None
        tdt = getattr(torch, spec.torch_attr)
        t = (
            torch.tensor([1.0 + 2.0j, -1.0j], dtype=tdt)
            if spec.is_complex
            else torch.tensor([1, 2], dtype=torch.float32).to(tdt)
        )
        ser_t = ensure_cpu_serializable(t)
        assert ser_t.dtype == spec.numpy_dtype
        assert payload_device_class(ser_t) is PayloadDeviceClass.CPU
        assert pickle.loads(pickle.dumps(ser_t)).dtype == spec.numpy_dtype

    t_grad = torch.tensor([1.0, 2.0], dtype=torch.bfloat16, requires_grad=True)
    assert (
        ensure_cpu_serializable(t_grad).dtype
        == DTypeRegistry.resolve("bfloat16").numpy_dtype
    )


@pytest.mark.asyncio
async def test_ray_actor_data_plane_object_store_threshold_and_roundtrip(
    monkeypatch, ray_reply
):
    from fluxway.common.tensor.dtype import DTypeRegistry
    from fluxway.rpc import (
        DataPlaneRegistry,
        RayObjectRefSegment,
        resolve_ray_object_ref_segments,
    )

    store = []
    loop = asyncio.get_running_loop()

    def fake_put(arr):
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.uint8
        assert arr.ndim == 1
        ref = loop.create_future()
        stored = arr.copy()
        stored.setflags(write=False)
        ref.set_result(stored)
        store.append(ref)
        return ref

    def fake_get(ref_or_refs):
        pytest.fail("Plasma resolution must await ObjectRefs directly")

    received_frames: list[tuple[TransportFrameEnvelope, ...]] = []

    class RemoteMethod:
        def remote(self, frames):
            received_frames.append(frames)
            reply = ray_reply()
            reply.set_result(True)
            return reply

    class MockHandle:
        receive_transport_frames = RemoteMethod()

    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr(ray, "put", fake_put)
    monkeypatch.setattr(ray, "get", fake_get)

    adapter = DataPlaneRegistry.create(
        "ray",
        MockHandle(),
        sender_spmd_index=2,
        object_store_threshold_bytes=128,
    )
    assert isinstance(adapter, RayPlasmaDataPlane)
    assert adapter.object_store_threshold_bytes == 128

    # Mix sub-threshold inline array + large C-contiguous slice view + ml_dtypes bfloat16
    small = np.arange(8, dtype=np.float32)  # 32 bytes (< 128)
    big_parent = np.arange(128, dtype=np.float32).reshape(16, 8)
    big_slice = big_parent[4:12]  # 256 bytes (>= 128), owndata=False, c_contiguous=True
    assert not big_slice.flags.owndata and big_slice.flags.c_contiguous

    bf16_dtype = DTypeRegistry.resolve("bfloat16").numpy_dtype
    big_bf16 = (
        np.arange(128, dtype=np.float32).astype(bf16_dtype).reshape(16, 8)
    )  # 256 bytes

    payloads = (small, big_slice, big_bf16)
    envelope = TransportFrameEnvelope(
        header=_make_header(payloads),
        payload_segments=payloads,
    )
    await adapter.receive_transport_frames((envelope,))

    assert len(received_frames) == 1
    sent_segs = received_frames[0][0].payload_segments
    assert isinstance(sent_segs[0], np.ndarray)
    assert isinstance(sent_segs[1], RayObjectRefSegment)
    assert sent_segs[1].shape == (8, 8)
    assert sent_segs[1].dtype_name == "float32"
    assert isinstance(sent_segs[2], RayObjectRefSegment)
    assert sent_segs[2].dtype_name == "bfloat16"

    resolved = await resolve_ray_object_ref_segments(received_frames[0])
    resolved_segs = resolved[0].payload_segments
    assert isinstance(resolved_segs[0], np.ndarray)
    assert isinstance(resolved_segs[1], np.ndarray)
    assert isinstance(resolved_segs[2], np.ndarray)
    np.testing.assert_array_equal(resolved_segs[0], small)
    np.testing.assert_array_equal(resolved_segs[1], big_slice)
    assert resolved_segs[1].flags.writeable is False
    assert resolved_segs[2].dtype == bf16_dtype
    np.testing.assert_array_equal(
        resolved_segs[2].view(np.uint8), big_bf16.view(np.uint8)
    )

    inline = RayPlasmaDataPlane(MockHandle(), 2, object_store_threshold_bytes=0)
    await inline.receive_transport_frames((envelope,))
    assert len(store) == 2
    assert all(
        isinstance(p, np.ndarray) for p in received_frames[-1][0].payload_segments
    )


@pytest.mark.asyncio
async def test_axon_data_plane_cuda_contiguity_stream_sync_and_pinning(monkeypatch):
    import weakref

    class _FakeCudaEvent:
        def __init__(self, tag: str):
            self.tag = tag

        def query(self) -> bool:
            return True

        def synchronize(self) -> None:
            pass

    class _FakeCudaStream:
        def __init__(self):
            self.events_recorded = 0
            self.synced = 0

        def record_event(self):
            self.events_recorded += 1
            return _FakeCudaEvent(f"ev-{self.events_recorded}")

        def synchronize(self):
            self.synced += 1

    class _FakeCudaPayload:
        def __init__(self, *, c_contiguous: bool = True):
            self.dtype = np.dtype(np.float32)
            self.shape = (4, 4)
            self.flags = type("_Flags", (), {"c_contiguous": c_contiguous})()

        def __dlpack__(self, stream=None):
            return object()

        def __dlpack_device__(self):
            return (2, 0)  # DLDeviceType.CUDA

    class MockHandle:
        payload_device_class = "cuda"
        completion_mode = "receiver_success"

        def __init__(self):
            self.waited_events: list[object] = []
            self.alive_during_invoke: bool = False
            self.weak_payload: Callable[[], object] | None = None

        def wait_cuda_event(self, event):
            self.waited_events.append(event)

        async def invoke_transport_frames(
            self, frames, payload_device_class, sender_spmd_index
        ):
            assert self.weak_payload is not None
            self.alive_during_invoke = self.weak_payload() is not None
            return True

    # 1. Non-contiguous CUDA payload rejected fail-fast before invoke
    handle = MockHandle()
    adapter = AxonDataPlane(handle, sender_spmd_index=0)
    non_contig = _FakeCudaPayload(c_contiguous=False)
    with pytest.raises(ValueError, match="contiguous"):
        await adapter.receive_transport_frames(
            (
                TransportFrameEnvelope(
                    header=_make_header((non_contig,)),
                    payload_segments=(non_contig,),
                ),
            )
        )
    assert handle.waited_events == []

    # 2. Contiguous CUDA payload records stream event on handle and stays pinned
    stream = _FakeCudaStream()
    monkeypatch.setattr("fluxway.rpc.primitives.torch_cuda_stream", lambda _: stream)
    contig = _FakeCudaPayload()
    handle.weak_payload = weakref.ref(contig)
    res = await adapter.receive_transport_frames(
        (
            TransportFrameEnvelope(
                header=_make_header((contig,)),
                payload_segments=(contig,),
            ),
        )
    )
    assert res.result is True
    assert stream.events_recorded == 1
    assert len(handle.waited_events) == 1
    assert handle.alive_during_invoke is True

    # Cancellation cannot drop storage while the native transport is reading it.
    started = asyncio.Event()
    finish = asyncio.Event()

    async def delayed_invoke(*args):
        del args
        started.set()
        await finish.wait()
        assert handle.weak_payload is not None
        assert handle.weak_payload() is not None
        return True

    cast(Any, handle).invoke_transport_frames = delayed_invoke
    task = asyncio.ensure_future(
        adapter.receive_transport_frames(
            (TransportFrameEnvelope(_make_header((contig,)), (contig,)),)
        )
    )
    del contig
    await asyncio.wait_for(started.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)


def test_small_single_use_dlpack_segment_is_consumed_once():
    from fluxway.common.tensor.dlpack import DLPackObject
    from fluxway.rpc import RayPlasmaDataPlane

    source = np.arange(4, dtype=np.float32)
    payload = DLPackObject(source.__dlpack__())
    inline = RayPlasmaDataPlane(None, 0)._serialize_segment(
        payload, use_object_store=True
    )
    np.testing.assert_array_equal(inline, source)


@pytest.mark.asyncio
async def test_axon_cancellation_preserves_cancelled_error_and_rejects_unverifiable_cuda():
    class _UnverifiableCudaPayload:
        dtype = np.dtype(np.float32)
        shape = (4,)

        def __dlpack__(self, stream=None):
            return object()

        def __dlpack_device__(self):
            return (2, 0)

    class _FailingHandle:
        payload_device_class = "cuda"
        completion_mode = "receiver_success"

        def __init__(self):
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        def wait_cuda_event(self, _event):
            pass

        async def invoke_transport_frames(self, *_args):
            self.started.set()
            await self.release.wait()
            raise RuntimeError("remote DMA error")

    handle = _FailingHandle()
    adapter = AxonDataPlane(handle, sender_spmd_index=0)

    unverifiable = _UnverifiableCudaPayload()
    with pytest.raises(TypeError, match="Cannot verify contiguity"):
        await adapter.receive_transport_frames(
            (TransportFrameEnvelope(_make_header((unverifiable,)), (unverifiable,)),)
        )

    class _ContigCudaPayload(_UnverifiableCudaPayload):
        flags = type("_Flags", (), {"c_contiguous": True})()

    contig = _ContigCudaPayload()
    task = asyncio.ensure_future(
        adapter.receive_transport_frames(
            (TransportFrameEnvelope(_make_header((contig,)), (contig,)),)
        )
    )
    await asyncio.wait_for(handle.started.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    handle.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 2)


def test_estimate_payload_bytes_and_gpu_and_ocp_registry():
    from fluxway.rpc import (
        DataPlaneSender,
        RayObjectRefSegment,
    )
    from fluxway.rpc.primitives import estimate_payload_bytes_and_gpu

    class _FakeJaxGpu:
        nbytes = 64
        dtype = np.dtype(np.float32)
        shape = (16,)

        def __dlpack__(self, stream=None):
            return object()

        def __dlpack_device__(self):
            return (2, 0)

    seg = RayObjectRefSegment(
        object_ref=cast(Any, object()),
        dtype_name="float32",
        shape=(16,),
        nbytes=64,
    )
    frame = TransportFrameEnvelope(
        header=_make_header((np.zeros(4, dtype=np.float32),)),
        payload_segments=(seg, _FakeJaxGpu()),
    )
    total_bytes, has_gpu = estimate_payload_bytes_and_gpu(
        (frame,), external_segment_types=(RayObjectRefSegment,)
    )
    assert total_bytes == 64  # RayObjectRefSegment excluded
    assert has_gpu is True

    class _CustomDataPlane(DataPlaneSender):
        def __init__(self, handle, sender_spmd_index, *, custom_threshold=None):
            self.handle = handle
            self.sender_spmd_index = sender_spmd_index
            self.custom_threshold = custom_threshold

        @classmethod
        def from_config(
            cls,
            handle,
            sender_spmd_index,
            *,
            object_store_threshold_bytes=None,
            transport_config=None,
        ):
            return cls(
                handle,
                sender_spmd_index=sender_spmd_index,
                custom_threshold=object_store_threshold_bytes,
            )

        async def receive_transport_frames(self, frames):
            raise NotImplementedError

        async def receive_control(self, op_name, step, names, values):
            raise NotImplementedError

    DataPlaneRegistry.register("_test_custom_ocp", _CustomDataPlane)
    try:
        dp = DataPlaneRegistry.create(
            "_test_custom_ocp",
            object(),
            sender_spmd_index=1,
            object_store_threshold_bytes=4096,
        )
        assert isinstance(dp, _CustomDataPlane)
        assert dp.custom_threshold == 4096
    finally:
        DataPlaneRegistry._registry.pop("_test_custom_ocp", None)


@pytest.mark.asyncio
async def test_mixed_reference_resolution_deduplicates_and_preserves_order(monkeypatch):
    from fluxway.rpc.transports.ray.resolver import UnifiedExternalSegmentResolver

    resolver = UnifiedExternalSegmentResolver()
    extracted = []

    def extract_ref(segment):
        extracted.append(segment)
        return segment[0]

    resolver.register(
        tuple,
        extract_ref=extract_ref,
        decode=lambda s, v: v[s[1]],
        native_await=True,
    )
    prepared = []
    resolver.register(
        list,
        extract_ref=extract_ref,
        decode=lambda s, v: v[s[1]],
        pre_get=lambda ref, _: prepared.append(ref),
    )
    native = asyncio.get_running_loop().create_future()
    native.set_result([1, 2])
    threaded = object()
    calls = []

    def batch_get(refs):
        calls.append(refs)
        return [[3, 4]]

    monkeypatch.setattr(ray, "get", batch_get)
    header = _make_header((np.ones(1),))
    frames = (
        TransportFrameEnvelope(header, ((native, 1), [threaded, 0])),
        TransportFrameEnvelope(header, (5,)),
        TransportFrameEnvelope(header, ([threaded, 1], (native, 0))),
    )
    resolved = await resolver.resolve(frames)
    assert [frame.payload_segments for frame in resolved] == [(2, 3), (5,), (4, 1)]
    assert resolved[1] is frames[1]
    assert extracted == [*frames[0].payload_segments, *frames[2].payload_segments]
    assert calls == [[threaded]]
    assert prepared == [threaded]


def test_resolution_keeps_the_collected_decoder_during_registration():
    from fluxway.rpc.transports.ray.resolver import UnifiedExternalSegmentResolver

    resolver = UnifiedExternalSegmentResolver()
    resolver.register(tuple, extract_ref=lambda s: s[0], decode=lambda s, v: v[s[1]])
    header = _make_header((np.ones(1),))
    frames = (TransportFrameEnvelope(header, (("ref", 0),)),)

    def batch_get(refs):
        assert refs == ["ref"]
        resolver.register(tuple, extract_ref=lambda s: s[0], decode=lambda s, v: v[1])
        return [[1, 2]]

    assert resolver.resolve_sync(frames, batch_get=batch_get)[0].payload_segments == (
        1,
    )
    assert resolver.resolve_sync(frames, batch_get=batch_get)[0].payload_segments == (
        2,
    )
