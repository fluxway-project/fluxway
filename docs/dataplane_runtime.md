# Data-plane runtime

[Chinese edition](dataplane_runtime_zh.md)

The data plane turns operator results into frames, groups deliveries, applies
bounded backpressure and sends asynchronously. It does not allocate source work,
admit operator steps or advance checkpoint progress. `local_only` edges may
pass references directly while preserving the tensor access contract.

## Describe the actual payload

`TransportTensor` holds values, layout, routing indices, origin lineage,
receipts and runtime access state. Metadata describes routing entities: rows for
dense batches and outer rows for ragged batches. A short final batch uses its
actual row count, not the configured capacity:

```python
import numpy as np
from fluxway import (
    ContinuousIndex,
    SymmetryReceipt,
    TransportTensor,
    use_backend,
)

with use_backend("numba_cpu"):
    values = np.array([[10, 11], [20, 21]], dtype=np.int32)
    tensor = TransportTensor(
        values,
        global_shape=values.shape,
        origin_indices=ContinuousIndex.chunk(start=40, count=len(values)),
        receipt=SymmetryReceipt(world_size=4, sender_rank_tags=2),
        source_step=7,
    )
    assert tensor.shape == (2, 2)
    assert tensor.origin_indices_materialized.tolist() == [40, 41]
    assert tensor.receipt.materialize(2).tolist() == [2, 2]
    assert np.shares_memory(tensor.flat_values, values)
```

The origin indices identify sample positions. The receipt records producer
ranks for reverse routing; it is distinct from a delivery acceptance receipt.
`source_step` records provenance and does not create a coherence identity or
epoch. Production identity comes from the compiled transfer; see the
[coherence protocol](coherence_protocol.md).

Ragged rows may contain different numbers of values. Their metadata still has
one entry per outer row:

```python
import numpy as np
from fluxway import TransportTensor, use_backend

with use_backend("numba_cpu"):
    tensor = TransportTensor.from_lists(
        [[10, 11], [20]],
        dtype=np.int32,
        origin_indices=np.array([40, 41], dtype=np.int64),
    )
    assert tensor.logical_shape == (2, None)
    assert tensor.flat_values.tolist() == [10, 11, 20]
    assert tensor.nested_splits[0].tolist() == [0, 2, 3]
    assert tensor.origin_indices_materialized.tolist() == [40, 41]
```

Mismatched metadata lengths raise. Filtered, ragged and partial batches must
not infer a global size by multiplying local length by worker count.

## Build and submit one publication

`CompiledSendPlan` uses the relation described in
[transfer planning](transfer_planning.md). Complete-unit routes select one
complete producer result per target; fragment routes assemble shard
intersections. Direct delivery skips packing gathers and concatenation of
several shards. Frame identity retains the physical sender rank even when
layout calculations use an execution group's logical coordinates.

The Worker supplies one callback for the complete frame plan. This function is
for internal integration: both arguments come from the initialized Worker.

```python
from functools import partial
from fluxway.spmd_runtime.worker.coherence_runtime import CoherenceBatchRetireRuntime
from fluxway.spmd_runtime.worker.data_plane import CompiledSendPlan


def publication_callback(
    runtime: CoherenceBatchRetireRuntime,
    plan: CompiledSendPlan,
):
    return partial(runtime.retire_publication, plan)
```

`BatchingDataPlaneExecutor` invokes the callback once with an immutable tuple
of all target `TransportFrameBatch` values and an asynchronous enqueue callable.
The Worker registers every publication and local-only ticket before sealing the
intent with `close_intent()`. Sealing must happen before awaiting retirement;
otherwise each side can wait for the other.

`retire_publication()` derives the union of coherence instances, records each
distinct `(instance, child_slot)` delegation once, and starts all target
enqueues concurrently. A target batch is a physical carrier, not a separate
ordering unit. Calling `CoherenceSequencer.commit_payload()` once per target
would introduce an extra ordering boundary.

`_ChildDeliveryAcks` owns all terminal directory receipt transitions. One
failed enqueue cancels unfinished siblings and completes the registered receipts
as failed in reverse order; the original exception propagates. No target retry
or timeout substitutes for successful acceptance.

```mermaid
sequenceDiagram
    participant W as Sending Worker
    participant P as Publication runtime
    participant D as Local directory and<br/>payload lifetime
    participant A as Target A
    participant B as Target B
    Note over W,P: All tickets registered, intents sealed, sequencer admits publication
    W->>P: Retirement callback executes complete target<br/>tuple
    P->>D: Register each unique child delegation and<br/>receipt
    par Enqueue A concurrently
        P->>A: await enqueue(batch_A)
        A->>A: Validate ingress and deposit in mailbox
    and Enqueue B concurrently
        P->>B: await enqueue(batch_B)
        B->>B: Validate ingress and deposit in mailbox
    end
    alt All acceptance and carrier-release proofs valid
        A-->>P: ReceiverIngressCompletion
        B-->>P: ReceiverIngressCompletion
        P->>D: Record all acceptances and release transport<br/>retention
        P->>D: Complete directory receipts through sole owner
        P-->>W: Publication delivery complete
    else Any target fails or supplies an invalid proof
        A-->>P: Error or invalid proof
        P->>B: Cancel and join unfinished sibling deliveries
        P->>D: Fence lifetime and fail receipts in reverse<br/>order
        P-->>W: Propagate original error
    end
    Note over W,B: Consumer leases may remain active after acceptance, storage reuse is<br/>not implied
```

A represents whichever target fails first. Producer references remain retained until
sibling deliveries settle. More targets do not create extra ordering boundaries for the
same instance.

## Acceptance and payload lifetime

A carrier returns `ReceiverIngressCompletion` only after receiver ingress and
release of its producer-side retention are proven. For CPU/Ray, awaiting the
receiver's frame admission and mailbox deposit supplies that carrier completion.
The publication runtime validates its type and both proof flags, then records
`ReceiverAcceptanceAck` values using the declared batch identities:

```text
(publication_id, instance, child_slot, context_index, target_rank, batch_seq)
```

A bare RPC result cannot complete the publication. Acceptance also does not
mean that the receiver's operator has finished reading: parent grant return and
quiescence remain separate obligations.

The following isolated CPU example exercises the lifetime owner. Its receipt
objects are test inputs; a real carrier must establish acceptance first.

```python
import numpy as np
from fluxway.common.coherence import CoherenceInstance, CoherenceSubject
from fluxway.common.coherence.payload_lifetime import (
    PayloadLifetime,
    ReceiverAcceptanceAck,
    ReferencePayloadRecycler,
    payload_handle,
)

instance = CoherenceInstance(CoherenceSubject(1, 0, 41), epoch=7)
handle = payload_handle(np.array([10, 20], dtype=np.int32))
lifetime = PayloadLifetime(
    publication_id=1,
    handles=(handle,),
    expected_children=((instance, 0, 0, 0, 0), (instance, 1, 0, 1, 0)),
    recycler=ReferencePayloadRecycler(),
)
lifetime.retain_local_lease()
for child_slot in (0, 1):
    lifetime.accept(
        ReceiverAcceptanceAck(
            publication_id=1,
            instance=instance,
            child_slot=child_slot,
            context_index=0,
            target_rank=child_slot,
            batch_seq=0,
        )
    )
lifetime.release_transport_retention()
assert not handle.released
lifetime.release_local_lease()
assert handle.released
assert lifetime.released
```

`PayloadLifetime` releases its handles once all receipts, transport retention
and local leases complete. A duplicate receipt, duplicate terminal transition
or failed recycler raises or fences the lifetime. `AllocationRegistry` tracks
identity and exact handoff; it cannot release a buffer by advancing a watermark.
Same-worker aliases retain their `ConsumerLease` until reading finishes.

## Operator Mailbox and Direct Local Fast-Path

The worker runtime maintains an explicit `OperatorMailbox` abstraction for each operator, cleanly separating distributed network ingress from intra-worker local fast paths:

1. **Direct Local Mailbox (`DirectLocalMailbox`)**:
   - For operators whose inbound edges are compiled with `local_only=True`, the mailbox completely bypasses global worker locks and asynchronous event queues.
   - The upstream producer calls `deposit()` to place tensors directly into the step slot `DirectLocalInputSlot`.
   - As soon as all required transfer codes (`expected_transfer_codes`) arrive for a given step, it immediately fires the `on_step_ready` callback to trigger operator dispatch.
   - Upon completion of the operator step, slots are reclaimed immediately via `clear_step_sync()` or `clear_step()`.
2. **Delegated Worker Mailbox (`DelegatedWorkerMailbox`)**:
   - For inter-rank, inter-process, or remote transports, requests are delegated to the shared `WorkerMailbox`.
   - Coordinates global `OperatorInputBarrier` barriers and dependency condition adjudication (`CompiledDependencyCondition`).

```mermaid
flowchart TD
    Inbound["Inbound Tensor"] --> Branch{"Routing Topology"}
    Branch -->|"Intra-worker (local_only=True)"| FastPath["DirectLocalMailbox (Zero-Lock Fast-Path)"]
    Branch -->|Cross-Worker / Distributed| DistPath["DelegatedWorkerMailbox -> WorkerMailbox"]

    subgraph DirectLocal["DirectLocalMailbox Fast-Path"]
        FastPath --> Deposit["deposit() writes directly to DirectLocalInputSlot"]
        Deposit --> CheckReady{"Are all expected_transfer_codes present?"}
        CheckReady -->|Yes| TriggerReady["Invoke on_step_ready callback"]
        CheckReady -->|No| WaitSlots["Hold slot, await remaining transfer codes"]
        TriggerReady --> Assemble["Assemble inputs via get_step_slots()"]
        Assemble --> Compute["Execute operator computation"]
        Compute --> ClearStep["Reclaim slots via clear_step_sync()"]
    end

    subgraph Distributed["Distributed Delegated Path"]
        DistPath --> IngressQueue["Async ingress queue & frame admission"]
        IngressQueue --> OperatorInputBarrier["OperatorInputBarrier synchronization & dependency checks"]
        OperatorInputBarrier --> DistAssemble["Assemble inputs & dispatch execution"]
    end
```

The following example demonstrates direct local mailbox deposit, ready detection, and step clearance:

```python
import numpy as np
from fluxway import TransportTensor
from fluxway.spmd_runtime.worker.mailbox import (
    DirectLocalMailbox,
    create_operator_mailbox,
)

ready_records = []

mailbox = create_operator_mailbox(
    "dense_mlp",
    expected_direct_transfer_codes={101, 102},
    on_step_ready=lambda op, step: ready_records.append((op, step)),
    worker_mailbox=None,
)
assert mailbox.is_direct_fast_path

# Deposit local tensors directly without locks
t1 = TransportTensor(np.array([1, 2, 3]))
mailbox.deposit(transfer_code=101, step=0, sender_id="worker_0", rank=0, tensor=t1)
assert not mailbox.is_ready(0)

# Once all transfer codes arrive, the step becomes ready
t2 = TransportTensor(np.array([4, 5, 6]))
mailbox.deposit(transfer_code=102, step=0, sender_id="worker_0", rank=0, tensor=t2)
assert mailbox.is_ready(0)
assert ready_records == [("dense_mlp", 0)]

# Input assembly reads slots, and worker reclaims slots after compute
assert isinstance(mailbox, DirectLocalMailbox)
slots = mailbox.get_step_slots(0)
assert slots[101].tensor is t1
assert slots[102].tensor is t2

mailbox.clear_step_sync(0)
assert not mailbox.is_ready(0)
```

## Source acquisition and backpressure

For controlled sources, the Worker indexes planned segments by step and
acquires complete step prefixes through batched Controller calls. Ownership
comes from `SourceWorkItem` coordinates, not the dispatcher's physical rank.
Acknowledgements enter the bounded `SourceAcknowledgementRuntime` queue and
flush during checkpoint drain. Below capacity, each acknowledgement need not
wait for a separate call; a grant cache miss still waits for acquisition.

The Controller's event-driven `SourceProgressSupervisor` scans adapters and
refills contiguous immutable windows. The startup API starts this lifecycle;
the adapter does not own refill. See [source coordination](source_coordination.md)
for the declaration and acquisition examples.

Credit and execution cycles bound batch size. A Reader active once every
`L` logical steps sees at most `ceil(C / L)` active steps in `C` consecutive
credited steps; pipeline depth and remaining work impose further limits.
For example, `L=4`, `C=10`, depth 8 and 20 remaining steps allow at most three
grants. More physical Readers with unchanged logical parallelism and credit can
therefore reduce batching efficiency. A partial-prefix reply leaves the suffix
available for a later request. Size credit together with the checkpoint interval.

## Export and device boundaries

Adopting a value with `copy=False` requires the destination backend to use the
same device domain. This local CPU check establishes only array aliasing:

```python
import numpy as np
from fluxway.common.tensor.backend import HybridBackend

backend = HybridBackend(default_device="cpu")
values = np.array([10, 20], dtype=np.float32)
adopted = backend.asarray(values, device="cpu", copy=False)
assert np.shares_memory(adopted, values)
np.testing.assert_array_equal(adopted, values)
```

GPU JAX outputs must first select their sole addressable local shard. The
backend uses DLPack for lifetime transfer and consumer-stream negotiation;
a shared pointer alone does not prove producer completion. Parameter gradients
must be fully replicated before flattening. Unsupported devices, missing CUDA
support and cross-device zero-copy adoption raise. Frame staging uses the
configured backend device with `copy=False`; ragged lengths may still need
separate metadata buffers.

An adapter exporting a runtime input must retain its lease through the entire
consumer operation. This internal integration function requires a live,
readonly tensor backed by physically writable storage and a synchronous
consumer that finishes using the storage before it returns:

```python
from collections.abc import Callable
from typing import Any
from fluxway import TransportTensor


def consume_dlpack(tensor: TransportTensor, consume: Callable[[Any], Any]) -> Any:
    lease = tensor.acquire_consumer_lease()
    try:
        return consume(tensor.dlpack_values_for_consumer())
    finally:
        lease.release()
```

Returning a pending device operation violates that function's lifetime contract;
an asynchronous integration must retain the lease until its completion is proven.
An invalidated tensor cannot be read or exported.

Same-process aliasing, same-node Ray delivery and cross-node transport require
separate measurements. Reader/Input node affinity does not by itself guarantee
shared-memory transfer. Below `data_plane_ray_object_store_threshold_bytes` (or
when set to `0`), `RayPlasmaDataPlane` passes payloads inline in Ray actor RPCs,
which may use private memory even for readonly NumPy arrays; payloads at or
above the threshold use the Ray Plasma Object Store path described below.
Aliasing the received array during assembly does not prove copy-free delivery.
Receiver producer caches use execution-cycle slots rather than one entry per
absolute step.

## Delivery identity and numerical replay

Routing a sample to the right consumer does not select which version of mutable
operator state its computation reads. A bounded-staleness policy is declared as:

```python
from fluxway import AsyncPolicy

policy = AsyncPolicy.bounded_stale(depth=8, max_staleness=7)
assert policy.max_staleness == 7
assert policy.commit == "relaxed"
```

This bounds execution lag; it does not impose an identical lookup/update order
after restore. Equal checkpoint state and committed sample order do not guarantee
the same numerical trajectory, even with unchanged worker counts. GPU gradient
scatter with duplicate indices may also differ in floating-point accumulation.
Check restored state, sample provenance and numerical behavior separately.
For transport validation, compare a produced value with its received value;
comparisons between independent computations test a different property.

## Local commit and delivery locks

`SEND` starts a send task. `AWAIT_SEND` awaits that task without the operator
commit resource. `BARRIER/COMMIT` acquires the ordered commit lock
only to publish the contiguous watermark. Drain, checkpoint, export and stop
still await every registered delivery through the delivery fence.

```mermaid
sequenceDiagram
    participant P as Local step plan
    participant S as Send task
    participant D as OutboundDeliveryRuntime
    participant K as Ordered commit lock
    participant R as Receiver
    P->>S: SEND: start send task
    P->>S: AWAIT_SEND: wait without commit lock
    S->>S: Build frames, register all tickets, seal intents
    S->>D: Register tracked deliveries
    D->>R: Send frames and await acceptance proofs
    R-->>D: Acceptance or failure
    D-->>S: Publication tasks and local deliveries complete
    S-->>P: Ordinary tensor send task complete
    P->>K: BARRIER/COMMIT
    K->>K: Publish contiguous step watermark
    K-->>P: Release commit lock
    P->>D: Fence all deliveries at<br/>drain/checkpoint/export/stop
    D-->>P: All registered deliveries settled, or failure<br/>propagated
```

This is the ordinary tensor path: its send task awaits complete publication and local
delivery. Protocol-only frame paths can return after registration and are still joined
by the drain fence. Send failures prevent normal commit or enter execution failure
handling. Acceptance still does not imply consumer-lease return or physical storage
reclamation.

The ordered commit lock is not held across send registration or network waits. Step
progress, receiver completion, and physical input release are distinct events.

Protocol failure closes frame admission and propagates through the execution
failure channel. Input release and payload retirement remain tracked
asynchronous operations; scheduling them does not prove they have finished.
See [coherence protocol](coherence_protocol.md) and [architecture](ARCHITECTURE.md).

## `RayPlasmaDataPlane` Plasma Object Store path for large tensors

When Ray is initialized and a sender SPMD's
`data_plane_ray_object_store_threshold_bytes` (configurable via `@spmd`,
`@spmd_source`, `bind_spmd`, `GraphBuilder.add_node`, `GraphBuilder.add_reader`, or
`RayPlasmaDataPlane(..., object_store_threshold_bytes=...)`; default `1 MiB` /
`1_048_576` bytes on `SPMDConfig`) is positive, `RayPlasmaDataPlane` spills
arrays whose host byte size meets or exceeds the threshold into the Ray Plasma
Object Store via `RayObjectRefSegment`. Set the threshold to `0` to disable this
path.

- **Sender**: C-contiguous CPU `np.ndarray` views (including `owndata=False`
  slice views) and contiguous CPU `torch.Tensor` payloads are placed into Plasma
  without a pre-copy; non-contiguous CPU arrays and GPU tensors are materialized
  to contiguous host memory first. Serialization encodes a 1-D `uint8` byte view
  off the event loop (`asyncio.to_thread`) and supports all 23 registered
  standard and `ml_dtypes` dtypes (`bfloat16`, `float8_*`, etc.).
- **Receiver** deduplicates Plasma references and awaits them with
  `asyncio.gather`. The decoder restores read-only NumPy views with
  `.view(dtype).reshape(shape)`. RDT references use a separate worker thread
  for target binding and retrieval, including in mixed batches.
- **Device selection** keeps CPU inputs on the host during transport planning
  even when a worker computes on CUDA across `HybridBackend`, `TorchBackend`,
  and `JaxBackend` (`host_scope()`) for all host-capable carriers
  (`RayPlasmaDataPlane`, `LocalWorkerDataPlane`, `RayRdtDataPlane` with non-`CUDA_IPC`
  backends such as `NIXL`, and `AxonDataPlane` targeting CPU peers). `AxonDataPlane`
  targeting CUDA peers and `RayRdtDataPlane` using `CUDA_IPC` retain device staging.
  When Ray RDT NIXL writes a `numpy` host payload directly into a pre-reserved CUDA
  `ContiguousSliceSink` slice, `_decode_rdt_placed_slice` preserves the placed
  CUDA tensor zero-copy.
- **Access-intent safety**: backends that enforce readonly CPU views consume
  single-shard Plasma buffers zero-copy on `TensorAccessIntent.READONLY` ports.
  `TensorAccessIntent.WRITABLE` and `TensorAccessIntent.DONATE` ports
  materialize a private writable copy before `AllocationRegistry.bind` so Plasma
  shared memory is never mutated in place. PyTorch cannot enforce readonly CPU
  storage, so importing a readonly NumPy array into `TorchBackend` creates a
  private copy (and `copy=False` raises `ValueError`).

## `AxonDataPlane` and `TorchBackend` CUDA integration

When sending CUDA `torch.Tensor` payloads over `AxonDataPlane`:

- **Contiguity**: non-contiguous CUDA views raise `ValueError` immediately with
  no silent copy.
- **Producer synchronization and pinning**: construct CUDA `TransportTensor`
  instances on the stream that performed the last write (joining any other
  writing streams before handoff) so the recorded producer CUDA event covers
  all prior writes. Before RDMA/IPC transmission, `AxonDataPlane` orders
  producer events through `handle.wait_cuda_event(event)`,
  `handle.get_cuda_stream(device).wait_event(event)`, or
  `handle.cuda_stream.wait_event(event)`, falling back to off-loop
  `event.synchronize()` when no stream hook is provided. Strong references stay
  pinned until `ReceiverIngressCompletion` settles, including across caller
  cancellation.
- **Consumer lease binding**:
  - `TorchBackend.consume_cuda_tensor(tt, *, access=TensorAccessIntent.READONLY, stream=None)`
    acquires a consumer lease, waits for the producer event on `stream`
    (defaulting to the current CUDA stream), yields a zero-copy `torch.Tensor`,
    and records a CUDA event on exit so `CudaStreamLeaseReleaser` releases the
    lease after all enqueued GPU kernels complete.
  - `TorchBackend.consume_tensor(tt, *, access=TensorAccessIntent.READONLY, stream=None)`
    returns `(tensor, lease)` for manual release via
    `lease.release_on_cuda_stream(stream=None)` or
    `await lease.async_release_on_cuda_stream(stream=None)`. PyTorch CUDA
    tensors default to the current stream, non-PyTorch GPU tensors require an
    explicit stream, and CPU tensors release immediately. Cancelling
    `async_release_on_cuda_stream` stops waiting without dropping the deferred
    release.
  - `TorchBackend.asarray(x, *, copy=None, device=None, stream=None)` forwards
    `stream` for DLPack CUDA stream handoff.

## Pluggable transport architecture, two-phase endpoint exchange, and Ray RDT

`fluxway.rpc` separates transport interfaces, shared helpers, carrier plugins, and
control-plane wiring so new backends can be added without modifying the controller,
coordinators, or batching executor:

```mermaid
flowchart TD
    L3["Control-plane two-phase endpoint exchange<br/>export_data_plane_endpoints -> PeerEndpointDescriptor -> register_endpoint_topology"]
    L0["Transport Interfaces (fluxway/rpc/contracts.py)<br/>TransportConfig, PeerEndpointDescriptor, DataPlaneSender,<br/>DataPlaneServerEndpoint, DataPlaneTransportPlugin, TargetBufferReservationProvider"]
    L1["Shared Primitives & Registry (fluxway/rpc/primitives.py, registry.py)<br/>DeviceFenceProvider, await_future_pinned, DataPlaneRegistry (lazy plugins)"]
    L2["Built-in Transport Plugins (fluxway/rpc/transports/)<br/>local.py | axon/ (config, codec, runtime, memory_policy, peer_handle, endpoint, dataplane)<br/>ray/ (resolver, base, plasma, lazy rdt/: config, codec, dataplane, bridge)"]

    L3 --> L0
    L1 --> L0
    L2 --> L0
    L2 --> L1
```

- **Two-phase endpoint exchange and worker-local connection**: During topology
  registration, the controller invokes `export_data_plane_endpoints` on each coordinator
  (calling `SPMDWorker.export_data_plane_endpoint` to collect serializable
  `PeerEndpointDescriptor` records), then delivers peer descriptors through
  `register_endpoint_topology` so each sender worker connects peer links locally via
  `SPMDWorker.connect_data_plane_peers` and `DataPlaneRegistry.connect_peer(...)`
  without pickling native RDMA/UCX handles. All built-in transports are registered
  declaratively as lazy descriptors in `fluxway/rpc/transports/__init__.py` with
  zero module-import side effects.
- **Standalone `AxonDataPlane` primary path (`fluxway/rpc/transports/axon/`)**:
  Decomposed into cohesive modules (`config.py`, `codec.py`, `memory_policy.py`,
  `runtime.py`, `peer_handle.py`, `endpoint.py`, `dataplane.py`). `config.py` owns
  `AxonTransportConfig`, `AxonCompletionMode`, and `AxonBulkRetentionStrategy`; `codec.py`
  owns both the heterogeneous host-inline/bulk slot-map batch packer and zero-pickle
  Cista flat-vector wire serialization. `AxonServerEndpoint` offloads
  blocking runtime/CUDA bootstrap off the event loop, deduplicates concurrent
  UCX peer handshakes per `peer_name`,
  and registers `FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID` and
  `FLUXWAY_AXON_CONTROL_FN_ID`. `AxonNativePeerHandle` drives `invoke_raw`
  using zero-pickle Cista `RpcRequestHeader` tables paired with a homogeneous
  `UcxBufferVec`, always stripping local `producer_events` before wire send.
  `AxonDataPlane` declares `clock_mode="axon"` and resolves its HLC bridge via
  `fluxway.profiler.clock.resolve_clock_bridge`. On the receiver, `AxonDirectBufferMemoryPolicy`
  enables RNDV direct placement via `WorkerTransportContext.placement_provider`
  with strict shape/dtype validation and transactional batch reservation rollback,
  and `SPMDWorker._shutdown()` stops `AxonRuntime` only
  after draining tasks, `CudaStreamLeaseReleaser`, and tensor invalidation.
- **Unified external segment resolution (`fluxway/rpc/transports/ray/resolver.py`)**:
  `AxonServerEndpoint` and `LocalWorkerDataPlane` deliver envelopes straight to
  raw ingress; Ray RPC receivers resolve external segments through
  `UnifiedExternalSegmentResolver` with O(1) cached declarative discovery
  (`external_segment_decoder()` classmethod on `RayObjectRefSegment` and
  `RayRdtSegmentSlice`, zero import-time side effects), deduplicating
  `RayObjectRefSegment` references with native `asyncio.gather` concurrently
  alongside worker-thread RDT target binding and batch `ray.get`. Each batch
  captures the decoder and reference once per external segment before any waits.
  Only frames with external segments are rebuilt, in input order. Both ingress
  paths share the admission fence and batch profiling scope. They deliver frames
  in order and return one watermark per frame.
- **Opt-in community `RayRdtDataPlane` (`transport_type="ray_rdt"`) and external RDT
  bridge (`fluxway/rpc/transports/ray/rdt/`)**: Decomposed into `config.py`,
  `codec.py`, `dataplane.py`, and `bridge.py`, registered lazily through
  `DataPlaneRegistry.register_lazy_plugin` so unused jobs pay zero RDT import or
  runtime overhead. `RayRdtDataPlane` shares `RayRpcDataPlane`
  (`fluxway/rpc/transports/ray/base.py`) with `RayPlasmaDataPlane`, packs all
  qualifying tensors in a coalesced frame batch into one
  `ray.put(..., _tensor_transport=...)` referenced by `RayRdtSegmentSlice`,
  requires one-sided backends (such as `nixl` or `cuda_ipc`), fails fast on
  collective backends or non-contiguous tensors, and checks backend runtime
  availability on the receiver at endpoint startup and on the sender at peer
  connection. NIXL initializes its Ray transport agent, and CUDA IPC requires
  a Ray-assigned CUDA device. Unavailable backends fail topology registration.
  Select `transport_type="ray"` to use Ray Actor RPC with the Plasma object
  store. `RayRdtConfig.min_bytes` applies per host segment of known size;
  GPU tensors always use RDT. Fetch mutual exclusion is governed per backend by
  `RdtBackendCapabilities.fetch_executor` (`fluxway/rpc/transports/ray/rdt/config.py`):
  `NIXL` binds a process-wide `ExclusiveThreadExecutor` (`NIXL_FETCH_EXECUTOR`,
  backed by a dedicated single worker thread so fan-in never starves the event loop's
  default thread pool) shared by `UnifiedExternalSegmentResolver` and
  `RdtIngressAdapter` to serialize target binding and batched `ray.get` on the
  shared NIXL agent, while stateless backends (`CUDA_IPC` and thread-safe custom
  backends) remain fully parallel; zero-copy decoding and native Plasma awaits
  always run outside the exclusive executor (note that this guards concurrent receives;
  Ray's internal `ray.put` and `_ray_system` release paths remain outside the receive
  executor to avoid head-of-line blocking).
  For NIXL, the RDT plugin supports
  `set_target_for_ref` direct placement with strong pinning governed by the
  `RdtBackendCapabilities` registry in `fluxway/rpc/transports/ray/rdt/config.py`
  (exposing stream-binding and memory-pool hooks offloaded off the event loop, with
  automatic `TargetBufferReservationProvider.release_reservations` rollback on receive failure
  or cancellation),
  and confirms producer release via `ProducerRetentionGuard` on a dedicated bounded
  executor whenever the RPC has already been submitted (preserving RDMA memory safety
  even on post-submit cancellation without masking the caller's exception).
  Both `dataplane.py` and `bridge.py` share `decode_rdt_tensor` (`codec.py`) over
  `dlpack.torch_cpu_tensor_to_numpy_zerocopy` for extended `bfloat16`/`float8_*`
  dtypes. For external Ray RDT ecosystems (such as serving or rollout actors),
  `fluxway.rpc.transports.ray.rdt` (`bridge.py`) provides `RdtIngressAdapter`,
  `RdtEgressAdapter` / `RdtExportHandle` (pairing Fluxway `ConsumerLease` with
  `wait_tensor_freed`), and `create_sync_rdt_proxy_class`.

See [shard assembly and direct placement](shard_assembly.md) for cross-producer
metadata consensus, sparse post-`unique` rules, and receiver-side placement sinks.
