# Shard assembly and direct placement

[Chinese edition](shard_assembly_zh.md)

The receiver assembly layer turns inbound shards for one `(op_name, transfer_code, step)`
into a single `TransportTensor` ready for operator execution. Zero-dependency Layer-0
shard payload primitives (`TransportShardBase`, `unwrap_payload`, `slice_leading_valid`,
`extract_origin_descriptor`) live in `fluxway.spmd_runtime.worker.shard_primitives` and are
shared by `WorkerMailbox` and `assembly/shard_ops.py` without upward imports. The
layered `fluxway.spmd_runtime.worker.assembly` package (`buffer_domain.py`, `shard_ops.py`,
`sinks.py`, `coordinator.py`, `strategies.py`) provides the single source of truth for
cross-producer metadata validation, mutable staging buffers (`dlpack.py`/`dtype.py`
zero-copy including `bfloat16`/`float8_*` and JAX backends), polymorphic `PlacementSink`
direct placement, and step assembly. See
[transfer planning](transfer_planning.md) for sender-side routing geometry and
[data-plane runtime](dataplane_runtime.md) for transport carriers, mailbox admission,
and payload lifetimes.

## Cross-producer metadata consensus

Before dispatching to any assembly path, `validate_assembly_metadata()` reconciles
`global_shape` across every tensor-participating producer for the transfer and step:

- `TensorEntryKind.TENSOR` arrivals (including zero-row shards) and
  `TensorEntryKind.ROUTING_MISS` arrivals participate in the consensus set.
- `TensorEntryKind.COMPLETED_WITHOUT_TENSOR` arrivals are pure control completions and
  are excluded from shape consensus.
- Conflicting declarations (including mixing `None` with a concrete shape tuple) raise
  `ValueError` immediately across `assemble_static_to_static`,
  `assemble_dynamic_to_static`, `assemble_to_dynamic`, and all-miss assembly.
- Shards are collected in deterministic ascending producer-rank order rather than
  network arrival order.

## Sparse and post-`unique` tensor semantics

In sparse ID pipelines (such as per-rank deduplication followed by sparse embedding
lookup and dense training), producers naturally emit unequal local row counts or zero
rows (`ROUTING_MISS`), and total arrived rows may be far smaller than `global_shape[0]`
(or `global_shape` may be `None`).

Assembly enforces three invariants for these workloads:

1. Cross-producer validation compares only declared `global_shape`, never requiring equal
   producer shard lengths or requiring arrived row counts to equal `global_shape[0]`.
2. When upstream consensus `global_shape` is `None`, `assemble_to_dynamic` preserves
   `None` on the assembled `TransportTensor` instead of substituting the local
   concatenated shape.
3. `IndexedScatterSink` accepts any local occupancy `0 <= N_local <= capacity`
   for sparse slot-addressed scattering, leaving unfilled slots zeroed and unfilled
   `SymmetryReceipt` entries at the `world_size` sentinel.

## Receiver-side direct placement and assembly paths

```mermaid
flowchart TD
    Frame["Inbound transport frame"] --> Reserve{"Pre-receive hook?<br/>Axon RNDV / Ray RDT NIXL"}
    Reserve -->|Canonical static ChunkPartition| PreSlice["TargetPlacementCoordinator.reserve_for_frame<br/>ContiguousSliceSink slice"]
    Reserve -->|Other transports or non-canonical| Buffer["Transport receive buffer"]

    PreSlice --> Ingress["WorkerMailbox.deposit_transport_frame"]
    Buffer --> Ingress

    Ingress --> Mode{"Compiled sink class"}
    Mode -->|ContiguousSliceSink| S2S["ContiguousSliceSink<br/>O(1) pointer-identity check or direct copy<br/>Lossless fallback on non-canonical shard"]
    Mode -->|IndexedScatterSink| D2S["IndexedScatterSink<br/>Coordinate projection, occupancy bitmap,<br/>duplicate rejection, in-place scatter"]
    Mode -->|None / To-Dynamic| Mailbox["Buffered TransportShardView slots"]

    S2S --> Finalize["assemble_tensor_sync<br/>validate_assembly_metadata + finalize_assembled"]
    D2S --> Finalize
    Mailbox --> Assemble{"Target layout"}
    Assemble -->|Static| StaticAsm["assemble_static_to_static /<br/>assemble_dynamic_to_static"]
    Assemble -->|Dynamic| DynAsm["assemble_to_dynamic<br/>Eager multi-shard: fused_sorted_gather_to_dynamic<br/>Static-shape JAX: _jit_sort_fused"]
```

| Assembly path | Engine | Memory traffic and peak storage | Key guardrails |
| --- | --- | --- | --- |
| Static → Static canonical `ChunkPartition` (M:N) | `ContiguousSliceSink` + `TargetPlacementCoordinator` | Pre-reserved Axon RNDV / Ray RDT NIXL writes directly into target slices (`0` assembly copies); buffered multi-sender carriers copy once into the slice and release the shard immediately; unreserved single-sender transfers keep 0-copy `wrap_shard_for_operator` | Pure dim-0 `ChunkPartition`, `source_layout.replica_size == 1`, non-ragged, `LAYOUT_FLAG_NON_CANONICAL_PLACEMENT` unset, exact `valid_count` and `payload_shape` match on pre-reserve; `finalize()` verifies total placed rows equal target extent |
| Dynamic → Static slot-addressed scatter | `IndexedScatterSink` | Single shared implementation for mailbox streaming ingest and direct `assemble_dynamic_to_static`; scatters each shard in place and releases it immediately without intermediate `cat(values)` | Pre-write validation of non-routing shape, index count, `receipt` entity count, and `dtype`; `PhysicalLayout.project_global_to_local` enforces `[0, dim_size)`; 1-byte/slot occupancy bitmap plus intra-shard check rejects duplicate destination slots |
| To-Dynamic sparse aggregation with `origin_indices` sort | `assemble_to_dynamic` + `fused_sorted_gather_to_dynamic` | Eager multi-shard non-ragged sorting (`hybrid` / `torch`) computes inverse permutation `dst_pos` from 1-D `origin_indices` and writes each shard straight into its final sorted slots in one output buffer; static-shape backends (`jax`) use power-of-two capacity-bucketed `_jit_sort_fused` | Strictly-increasing `origin_indices` skips sorting; `consensus.global_shape` (including `None`) is preserved; inconsistent `routing_indices` across shards raise `ValueError` |

### Static-to-static direct placement (`ContiguousSliceSink`)

`TargetPlacementCoordinator` implements `TargetPlacementProvider` and compiles per-transfer
placement specs once per `transfer_code`.

- **Geometry SSOT**: `PhysicalLayout.resolve_contiguous_target_slice()` computes the
  intersection `[max(s_start, d_start), min(s_end, d_end))` between pure dim-0
  `ChunkPartition` source and target layouts (requiring `source_layout.replica_size == 1`)
  and returns a `ContiguousTargetSlice` describing `[local_start, local_end)`,
  `target_shape`, and `slice_shape`.
- **Pre-receive zero-copy hooks**:
  - **Axon RNDV**: `AxonDirectPlacementMemoryPolicy` decodes raw Cista header tables via
    `decode_headers_from_axon_raw()` and reserves target slices via
    `reserve_for_frame(header, prefer_torch_tensor=False)`.
  - **Ray RDT NIXL**: `UnifiedExternalSegmentResolver` calls `_prepare_rdt_target_buffers`
    before `ray.get()`, binding writable `torch.Tensor` slices via `set_target_for_ref`
    and strongly pinning both the target list and `ReservedTargetSlice.storage_owner`
    until `ray.get()` finishes. Backends without target-buffer support (such as
    `CUDA_IPC`) set `RayRdtSegmentSlice.supports_target_buffers = False` and bypass
    `set_target_for_ref`.
- **Zero-copy verification**: On mailbox ingest, `is_already_placed_in_slice()` checks
  pointer identity, shape, dtype, and contiguity in `O(1)`. Matching buffers incur zero
  additional copy; otherwise `copy_into_slice()` writes directly into the target slice and
  releases the inbound shard reference.
- **Non-canonical wire flag and lossless demotion**: Senders set
  `LAYOUT_FLAG_NON_CANONICAL_PLACEMENT = 0x08` (`fluxway.transport.coherence`) for
  explicit `routing_indices` / `origin_indices` / receipt routing or unequal static source
  shard extents. When a non-canonical shard or `ROUTING_MISS` arrives for a transfer with
  an active static sink, `drain_as_shard_views()` exports already-placed slices back to
  mailbox slots for general static assembly.
- **Runtime-bound static barriers and cross-mesh non-divisible `ChunkPartition`**: For
  non-periodic, multi-sender static transfers whose runtime `global_shape` is not fixed at
  compile time (e.g. `6 -> 2` with `global_shape=(112, ...)` where `ceil(112/6)=19` causes
  rank 2 to span `[38, 57)` across the `56` boundary), `StepBarrier` binds the step's
  `expected_count` transactionally from the first validated frame (within
  `[1, source_participating_count]`) and enforces exact consensus across all subsequent
  frames. `OperatorManager.resolve_tensor_producers(..., global_shape=consensus.global_shape)`
  resolves the exact intersecting producers for both `ContiguousSliceSink.finalize()`
  and buffered `assemble_static_to_static()`.
- **Non-canonical unequal static sharding with explicit `origin_indices`**: On
  partitioned static targets (`shard_size > 1`), supplying explicit `origin_indices` or
  `routing_indices` (e.g. balanced `19/19/19/19/18/18` shards over `global_shape=(112, ...)`)
  routes by those coordinates using `ALL_EXPECTED_SENDERS` emission (`ROUTING_MISS` for
  non-hitting targets). On the receiver, `assemble_static_to_static()` delegates
  non-ragged explicit-origin shards to `IndexedScatterSink` with
  `require_complete_coverage=True`, scattering every row into its exact destination slot
  while rejecting duplicates and uncovered holes. Reverse edges can return exact unequal
  shards to their original senders via `ShardingSpec.follow(...)` receipt routing, and
  `assemble_static_to_static()` collects all arrived shards without static producer pruning.

### Dynamic-to-static streaming scatter (`IndexedScatterSink`)

`IndexedScatterSink` serves as the single execution engine for both streaming
mailbox ingest and synchronous `assemble_dynamic_to_static` (and complete-coverage
non-canonical static) calls:

1. Reconciles producer `global_shape` against `target_layout.global_shape` and validates
   non-ragged payloads, non-routing dimensions, coordinate shape, `SymmetryReceipt` entity
   count, and dtype.
2. Lazily allocates the zero-initialized target buffer, a 1-byte/slot boolean occupancy
   bitmap (`_occupied`), and an optional `int32` receipt array initialized with the
   `world_size` sentinel.
3. Projects global coordinates through `PhysicalLayout.project_global_to_local(...)`,
   supporting equal-length chunks, unequal-length chunks, and non-contiguous static
   partitions such as `CyclicPartition`.
4. Rejects both cross-shard collisions (`_occupied[local_slots]`) and intra-shard
   duplicate slots with `ValueError`—never silently overwriting slots. `ROUTING_MISS`
   arrivals from non-contributing senders never demote or clear an active
   `IndexedScatterSink`.

### Local CPU example

The following standalone CPU example exercises contiguous target-slice geometry and
slot-addressed streaming scatter with sparse occupancy and duplicate rejection:

```python
import numpy as np
from fluxway import DeviceMesh, P, ShardingSpec, SymmetryReceipt, use_backend
from fluxway.spmd_runtime.worker.assembly import IndexedScatterSink

with use_backend("numba_cpu"):
    src_layout = ShardingSpec.chunk(P("data")).bind(DeviceMesh(("data",), (2,)))
    dst_layout = ShardingSpec.chunk(P("data")).bind(DeviceMesh(("data",), (1,)))

    # 2 -> 1 canonical ChunkPartition target slices for an uneven 5-row global tensor
    s0 = dst_layout.resolve_contiguous_target_slice(src_layout, 0, 0, (5, 2))
    s1 = dst_layout.resolve_contiguous_target_slice(src_layout, 1, 0, (5, 2))
    assert s0 is not None and (s0.local_start, s0.local_end) == (0, 3)
    assert s1 is not None and (s1.local_start, s1.local_end) == (3, 5)

    # Sparse Dynamic -> Static scatter across two producers with unequal lengths
    sink = IndexedScatterSink(
        op_name="dense_step",
        transfer_code=1,
        logical_tuuid=1,
        step=0,
        consumer_rank=0,
        target_layout=dst_layout,
        device_str="cpu",
        backend_name="hybrid",
    )
    sink.ingest_shard(
        values=np.array([[10.0, 11.0]], dtype=np.float32),
        global_indices=np.array([1], dtype=np.int64),
        global_shape=(5, 2),
        receipt=SymmetryReceipt(world_size=2, sender_rank_tags=0),
    )
    sink.ingest_shard(
        values=np.array([[40.0, 41.0]], dtype=np.float32),
        global_indices=np.array([4], dtype=np.int64),
        global_shape=(5, 2),
        receipt=SymmetryReceipt(world_size=2, sender_rank_tags=1),
    )
    assembled = sink.finalize()
    assert assembled.shape == (5, 2)
    assert assembled.flat_values[1].tolist() == [10.0, 11.0]
    assert assembled.flat_values[4].tolist() == [40.0, 41.0]
    assert assembled.flat_values[0].tolist() == [0.0, 0.0]
    assert assembled.receipt is not None
    assert assembled.receipt.sender_rank_tags.tolist() == [2, 0, 2, 2, 1]
```

## Boundaries and limits

- Pre-receive reservation requires exact `valid_count == target_slice.length` and
  `payload_shape == target_slice.slice_shape`, excluding capacity-bucketed padded frames
  from overwriting adjacent slices.
- Periodic trigger operators skip both pre-receive reservation and inline sink
  commit to avoid virtual-step aliasing; reclamation of active sinks is tied to
  `WorkerMailbox.clear_step()` and `clear_all()`.
- `PlacementSink` defines a closed polymorphic OCP contract (`from_spec`,
  `absorb_frame_entry`, `reserve_slice`, `should_offload_payload`,
  `should_fallback_on_non_tensor`, `release_reservation`, `matches_plan`, and
  `finalize_assembled` with zero `**kwargs` and zero enum/binding-table indirection);
  mutable staging buffer allocation (`allocate_mutable_buffer`, `normalize_backend_family`)
  is shared from Layer-0 `fluxway.common.tensor.backend.base` across assembly and
  Axon RNDV memory policies; `IndexedScatterSink` runs coordinate projection,
  intra-shard duplicate checks, and disjoint-slot scatters lock-free outside the
  short occupancy-bitmap reservation section; `assemble_tensor_sync` fails fast
  with `TypeError` on mismatched sink instances rather than silently discarding buffers.
- Dynamic `StepBarrier` expected-count binding commits transactionally only
  after offloaded sink ingest succeeds.
- Local pointer-identity checks confirm receiver-side buffer reuse; they do not establish
  cluster RDMA throughput, GPU memory bandwidth, or multi-node zero-copy performance.
