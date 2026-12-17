import pytest

from fluxway.common.coherence import (
    CoherenceInstance,
    CoherenceStateTransitionError,
    CoherenceSubject,
)
from fluxway.common.coherence.payload_lifetime import (
    PayloadHandle,
    PayloadLifetime,
    ReceiverAcceptanceReceipt,
)


class _Recycler:
    def __init__(self) -> None:
        self.handles: list[PayloadHandle] = []

    def release(self, handle: PayloadHandle) -> None:
        self.handles.append(handle)
        handle._drop_owner()


def _receipt(publication_id: int, child_slot: int, context: int, rank: int, seq: int):
    return ReceiverAcceptanceReceipt(
        publication_id,
        CoherenceInstance(CoherenceSubject(1, 0, 1), 0),
        child_slot,
        context,
        rank,
        seq,
    )


def test_payload_lifetime_releases_once_after_acceptance_and_local_lease() -> None:
    recycler = _Recycler()
    handle = PayloadHandle("payload", object())
    instance = CoherenceInstance(CoherenceSubject(1, 0, 1), 0)
    lifetime = PayloadLifetime(
        1,
        (handle,),
        ((instance, 4, 0, 0, 2), (instance, 5, 1, 1, 2)),
        recycler,
    )
    lifetime.retain_local_lease()
    lifetime.accept(_receipt(1, 4, 0, 0, 2))
    lifetime.accept(_receipt(1, 5, 1, 1, 2))
    lifetime.release_transport_retention()
    assert recycler.handles == []
    with pytest.raises(CoherenceStateTransitionError, match="already released"):
        lifetime.release_transport_retention()
    lifetime.release_local_lease()
    assert recycler.handles == [handle]
    assert handle.released


def test_payload_lifetime_rejects_duplicate_and_missing_children() -> None:
    recycler = _Recycler()
    lifetime = PayloadLifetime(
        2,
        (PayloadHandle("payload", object()),),
        ((CoherenceInstance(CoherenceSubject(1, 0, 1), 0), 8, 0, 0, 1),),
        recycler,
    )
    lifetime.accept(_receipt(2, 8, 0, 0, 1))
    with pytest.raises(CoherenceStateTransitionError, match="twice"):
        lifetime.accept(_receipt(2, 8, 0, 0, 1))
    other = PayloadLifetime(
        3,
        (PayloadHandle("other", object()),),
        ((CoherenceInstance(CoherenceSubject(1, 0, 1), 0), 8, 0, 0, 1),),
        recycler,
    )
    with pytest.raises(
        CoherenceStateTransitionError, match="requires receiver acceptance"
    ):
        other.release_transport_retention()


def test_payload_lifetime_fence_prevents_reuse() -> None:
    recycler = _Recycler()
    lifetime = PayloadLifetime(
        4,
        (PayloadHandle("fenced", object()),),
        ((None, 3, 0, 0, 1),),
        recycler,
    )
    lifetime.fence(RuntimeError("receiver failed"))
    with pytest.raises(RuntimeError, match="receiver failed"):
        lifetime.accept_child(0, 0, 1, 3)
    assert recycler.handles == []


@pytest.mark.asyncio
async def test_torch_payload_mutability_and_cuda_stream_lease_deferral() -> None:
    import asyncio
    import time
    import numpy as np

    torch = pytest.importorskip("torch")
    from fluxway.common.coherence.types import PhysicalMutability, TensorAccessIntent
    from fluxway.common.tensor.backend.torch import TorchBackend
    from fluxway.common.tensor.components import TensorPayload
    from fluxway.common.tensor.transport_tensor import TransportTensor

    # 1. Torch TensorPayload mutability & readonly_view detach
    t_grad = torch.ones((4,), dtype=torch.float32, requires_grad=True)
    assert (
        TensorPayload.create(t_grad).physical_mutability
        is PhysicalMutability.PROVEN_WRITABLE
    )
    backend = TorchBackend()
    ro = backend.readonly_view(t_grad)
    assert not ro.requires_grad

    ro_np = np.arange(4, dtype=np.float32)
    ro_np.setflags(write=False)
    with pytest.raises(ValueError, match="readonly"):
        backend.asarray(ro_np, copy=False)
    shared = TransportTensor(ro_np)
    shared._set_runtime_access_intent(TensorAccessIntent.READONLY)
    private, lease = backend.consume_tensor(shared)
    private.detach()[0] = 92
    assert ro_np[0] == 0 and not ro_np.flags.writeable
    lease.release()

    reversed_values = np.arange(4, dtype=np.float32)[::-1]
    with pytest.raises(ValueError, match="negative strides"):
        backend.asarray(reversed_values, copy=False)
    assert backend.asarray(reversed_values).tolist() == [3, 2, 1, 0]

    ro_np2 = np.arange(4, dtype=np.float32)
    ro_np2.setflags(write=False)
    tt_ro = TransportTensor(ro_np2)
    before = tt_ro._payload.physical_mutability
    assert before is PhysicalMutability.READONLY
    tt_ro._ensure_physically_writable()
    assert tt_ro._payload.physical_mutability is PhysicalMutability.PROVEN_WRITABLE
    assert tt_ro._flat_values is tt_ro._payload.values
    tt_ro._payload.values[0] = 99.0
    assert ro_np2[0] == 0.0  # Original readonly buffer untouched

    # 2. Deterministic CUDA-stream-bound lease deferral (sync + async)
    class _FakeEvent:
        def __init__(self) -> None:
            self.completed = False

        def query(self) -> bool:
            return self.completed

        def synchronize(self) -> None:
            self.completed = True

    class _FakeStream:
        def __init__(self) -> None:
            self.last_event: _FakeEvent | None = None

        def record_event(self) -> _FakeEvent:
            self.last_event = _FakeEvent()
            return self.last_event

    stream = _FakeStream()
    tt = TransportTensor(torch.arange(4, dtype=torch.float32))
    with backend.consume_cuda_tensor(
        tt, access=TensorAccessIntent.READONLY, stream=stream
    ) as view:
        assert torch.equal(view, torch.arange(4, dtype=torch.float32))
        assert tt._active_consumer_leases == 1

    # Lease must STILL be held because the stream event has not completed yet!
    assert stream.last_event is not None
    assert tt._active_consumer_leases == 1

    # Complete the event -> background releaser must release the lease promptly.
    stream.last_event.completed = True
    deadline = time.monotonic() + 2.0
    while tt._active_consumer_leases != 0 and time.monotonic() < deadline:
        await asyncio.sleep(0.005)
    assert tt._active_consumer_leases == 0

    # 3. Async CUDA stream lease release
    stream2 = _FakeStream()
    _view2, lease2 = backend.consume_tensor(tt, stream=stream2)
    assert tt._active_consumer_leases == 1
    task = asyncio.create_task(lease2.async_release_on_cuda_stream(stream2))
    await asyncio.sleep(0.01)
    assert tt._active_consumer_leases == 1
    assert stream2.last_event is not None
    stream2.last_event.completed = True
    await asyncio.wait_for(task, timeout=2.0)
    assert tt._active_consumer_leases == 0

    stream3 = _FakeStream()
    lease3 = tt.acquire_consumer_lease()
    task = asyncio.create_task(lease3.async_release_on_cuda_stream(stream3))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert tt._active_consumer_leases == 1
    from fluxway.common.tensor.cuda_lease import CudaStreamLeaseReleaser

    await CudaStreamLeaseReleaser.default().drain()
    assert tt._active_consumer_leases == 0


@pytest.mark.asyncio
async def test_idle_cuda_poller_releases_completed_callbacks():
    import asyncio
    import weakref
    from fluxway.common.tensor.cuda_lease import CudaStreamLeaseReleaser

    class Allocation:
        def release(self):
            pass

    class Event:
        def query(self):
            return True

        def synchronize(self):
            pass

    poller = CudaStreamLeaseReleaser()
    owner = Allocation()
    ref = weakref.ref(owner)
    try:
        completion = poller.schedule(Event(), owner.release)
        del owner
        await asyncio.wrap_future(completion)
        await poller.drain()
        assert ref() is None
    finally:
        await poller.shutdown()


@pytest.mark.asyncio
async def test_failed_event_quarantines_allocation():
    from fluxway.common.tensor.cuda_lease import CudaStreamLeaseReleaser
    from unittest.mock import Mock
    import asyncio

    event = Mock()
    event.query.side_effect = RuntimeError("device fault")
    release = Mock()
    poller = CudaStreamLeaseReleaser()
    with pytest.raises(RuntimeError, match="device fault"):
        await asyncio.wrap_future(poller.schedule(event, release))
    with pytest.raises(RuntimeError, match="lease release failed"):
        await poller.shutdown()
    release.assert_not_called()


def test_cuda_consumer_stream_waits_for_real_producer():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    from fluxway.common.tensor.backend import TorchBackend
    from fluxway.common.tensor.transport_tensor import TransportTensor

    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        payload = TransportTensor(torch.arange(65536, device="cuda"))
    with TorchBackend().consume_cuda_tensor(payload, stream=consumer) as view:
        assert torch.cuda.current_stream() == consumer
        result = view.sum()
    consumer.synchronize()
    assert result.item() == sum(range(65536))
