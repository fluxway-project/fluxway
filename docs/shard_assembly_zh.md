# 分片装配与直接落地

[英文版](shard_assembly.md)

接收端装配层将同一 `(op_name, transfer_code, step)` 下的入站分片合并为可供算子执行的单一
`TransportTensor`。零依赖 Layer-0 分片载荷原语（`TransportShardBase`、`unwrap_payload`、
`slice_leading_valid`、`extract_origin_descriptor`）位于 `fluxway.spmd_runtime.worker.shard_primitives`，
由 `WorkerMailbox` 与 `assembly/shard_ops.py` 共享且不产生反向依赖；分层包
`fluxway.spmd_runtime.worker.assembly`（`buffer_domain.py`、`shard_ops.py`、`sinks.py`、
`coordinator.py`、`strategies.py`）统一承担跨生产者元数据共识校验、基于 `dlpack.py`/`dtype.py`
的可变暂存缓冲域（支持 `bfloat16`/`float8_*` 零拷贝与 JAX 后端）、多态 `PlacementSink` 直接落地及步进装配。
发送端路由几何见[传输计划](transfer_planning_zh.md)，
传输载体、邮箱准入与载荷生命周期见[数据面运行时](dataplane_runtime_zh.md)。

## 跨生产者元数据共识

在进入任何装配分支之前，`validate_assembly_metadata()` 统一校验该传输与步骤下全部参与张量路由的生产者
`global_shape` 声明：

- `TensorEntryKind.TENSOR`（包含 0 行空分片）与 `TensorEntryKind.ROUTING_MISS` 均参与形状共识集合；
- `TensorEntryKind.COMPLETED_WITHOUT_TENSOR` 为纯控制完成信号，不参与形状共识；
- 任何声明冲突（包含 `None` 与具体形状元组混用）在 `assemble_static_to_static`、`assemble_dynamic_to_static`、
  `assemble_to_dynamic` 及全未命中分支均立即抛出 `ValueError`；
- 分片按生产者 rank 升序确定性收集，不依赖网络到达顺序。

## 大规模稀疏与去重（Post-`unique`）语义

在大规模稀疏 ID 推荐等链路（按 rank `unique` 去重 → 稀疏表查表 → 稠密训练）中，各生产者本地分片长度天然不等
或为 0 行（`ROUTING_MISS`），到达总行数通常远小于 `global_shape[0]`，或上游 `global_shape` 为 `None`。

装配层对这类场景遵守三条契约：

1. 跨生产者校验仅比较声明的 `global_shape` 是否一致，不要求各上游本地长度相等，也不要求到达行数等于 `global_shape[0]`；
2. 当上游共识 `global_shape` 为 `None` 时，`assemble_to_dynamic` 在输出 `TransportTensor` 上原样保留 `None`，
   不以本地拼接后的形状替代全局形状；
3. `IndexedScatterSink` 支持任意稀疏占空率 `0 <= N_local <= capacity`，未填充槽位保持零值，
   未填充 `SymmetryReceipt` 槽位保持 `world_size` 哨兵。

## 接收端直接落地与三条装配路径

```mermaid
flowchart TD
    Frame["入站传输帧"] --> Reserve{"支持预接收预留?<br/>Axon RNDV / Ray RDT NIXL"}
    Reserve -->|规范静态 ChunkPartition| PreSlice["TargetPlacementCoordinator.reserve_for_frame<br/>预留 ContiguousSliceSink 目标切片"]
    Reserve -->|其他载体或非规范帧| Buffer["传输默认接收缓冲"]

    PreSlice --> Ingress["WorkerMailbox.deposit_transport_frame"]
    Buffer --> Ingress

    Ingress --> Mode{"已编译写入器类"}
    Mode -->|ContiguousSliceSink| S2S["ContiguousSliceSink<br/>O(1) 指针一致零拷贝确认或直拷入片<br/>遇非规范分片无损退回"]
    Mode -->|IndexedScatterSink| D2S["IndexedScatterSink<br/>坐标投影、占用位图判重与原地散射"]
    Mode -->|None / 转动态| Mailbox["缓存 TransportShardView 槽位"]

    S2S --> Finalize["assemble_tensor_sync<br/>validate_assembly_metadata + finalize_assembled"]
    D2S --> Finalize
    Mailbox --> Assemble{"目标布局类型"}
    Assemble -->|静态布局| StaticAsm["assemble_static_to_static /<br/>assemble_dynamic_to_static"]
    Assemble -->|动态布局| DynAsm["assemble_to_dynamic<br/>Eager 多分片: fused_sorted_gather_to_dynamic<br/>静态图 JAX: _jit_sort_fused"]
```

| 装配路径 | 执行组件 | 搬运与峰值内存特征 | 关键护栏 |
| --- | --- | --- | --- |
| 静态 → 静态规范 `ChunkPartition`（M:N） | `ContiguousSliceSink` + `TargetPlacementCoordinator` | Axon RNDV / Ray RDT NIXL 预留目标切片后直接落盘（`0` 次装配拷贝）；多发送方缓存载体到包即直拷入目标切片并立即释放分片；无预留的单发送方保持 0-copy `wrap_shard_for_operator` | 仅限纯 dim-0 `ChunkPartition`、`source_layout.replica_size == 1`、非不规则张量、未置位 `LAYOUT_FLAG_NON_CANONICAL_PLACEMENT`；预留要求 `valid_count` 与 `payload_shape` 精确匹配切片；`finalize()` 校验写入总行数严格等于目标分片长度 |
| 动态 → 静态槽位寻址散射 | `IndexedScatterSink` | 邮箱流式入队与同步 `assemble_dynamic_to_static` 共用唯一实现；逐片原地散射并立即释放分片，消除中间全量 `cat(values)` | 写前校验非路由维度、索引长度、`receipt` 实体数与 `dtype`；`PhysicalLayout.project_global_to_local` 强制校验全局域 `[0, dim_size)`；1 字节/槽位占用位图与分片内查重拒绝重复目标槽位 |
| 转动态稀疏聚合（按 `origin_indices` 排序） | `assemble_to_dynamic` + `fused_sorted_gather_to_dynamic` | 非静态图后端（`hybrid` / `torch`）的多分片规则排序由 1-D `origin_indices` 计算逆置换 `dst_pos`，一次性分配输出缓冲并逐片直写最终排序槽位；静态图后端（`jax`）沿用 2 的幂次容量分桶 `_jit_sort_fused` | 严格递增的 `origin_indices` 跳过排序；原样保留 `consensus.global_shape`（含 `None`）；跨分片 `routing_indices` 存在与否不一致时抛 `ValueError` |

### 静态到静态直接落地（`ContiguousSliceSink`）

`TargetPlacementCoordinator` 实现 `TargetPlacementProvider`，按 `transfer_code` 编译并缓存落地规约：

- **几何单点真相**：`PhysicalLayout.resolve_contiguous_target_slice()` 基于 `chunk_bounds` 计算纯 dim-0
  `ChunkPartition` 源/目标布局的交集 `[max(s_start, d_start), min(s_end, d_end))`（要求 `source_layout.replica_size == 1`），
  返回包含 `[local_start, local_end)`、`target_shape` 与 `slice_shape` 的 `ContiguousTargetSlice`。
- **预接收零拷贝钩子**：
  - **Axon RNDV**：`AxonDirectPlacementMemoryPolicy` 通过 `decode_headers_from_axon_raw()` 解码原始 Cista 帧头表，
    调用 `reserve_for_frame(header, prefer_torch_tensor=False)` 直接向 RDMA RNDV 提供目标切片缓冲。
  - **Ray RDT NIXL**：`UnifiedExternalSegmentResolver` 在 `ray.get()` 之前调用 `_prepare_rdt_target_buffers`，
    通过 `set_target_for_ref` 绑定可写 `torch.Tensor` 切片，并强引用固定目标列表与 `ReservedTargetSlice.storage_owner`
    直至 `ray.get()` 完成；不支持目标缓冲的后端（如 `CUDA_IPC`）置 `RayRdtSegmentSlice.supports_target_buffers = False`，
    跳过 `set_target_for_ref`。
- **零拷贝握手**：入箱时 `is_already_placed_in_slice()` 以 `O(1)` 校验指针、形状、dtype 与连续性；命中则零拷贝完成，
  否则经 `copy_into_slice()` 写入目标切片并立即释放入站分片引用。
- **非规范线缆标志与无损退回**：发送端对显式 `routing_indices` / `origin_indices` / 回执路由或实际长度不等于规范
  `shard_extent` 的静态分片置位 `LAYOUT_FLAG_NON_CANONICAL_PLACEMENT = 0x08`（`fluxway.transport.coherence`）。
  当活跃静态写入器遇到非规范分片或 `ROUTING_MISS` 时，`drain_as_shard_views()` 将已落盘切片无损导回邮箱槽位，
  转交通用静态装配。
- **静态跨网格非整除 `ChunkPartition` 与运行时屏障绑定**：对于编译期未固定 `global_shape` 的非周期多发送方静态边
  （例如 `6 -> 2` 且 `global_shape=(112, ...)`，`ceil(112/6)=19` 使 rank 2 跨越 `56` 边界覆盖 `[38, 57)`），
  `StepBarrier` 在首帧校验通过后事务性地将本步 `expected_count` 绑定到 `[1, source_participating_count]` 内，
  并要求后续所有帧严格一致；`OperatorManager.resolve_tensor_producers(..., global_shape=consensus.global_shape)`
  为 `ContiguousSliceSink.finalize()` 与缓存路径 `assemble_static_to_static()` 精确解析交集生产者。
- **显式 `origin_indices` 非规范不等长静态分片**：在分区静态目标（`shard_size > 1`）上，传入显式 `origin_indices`
  或 `routing_indices`（如 `global_shape=(112, ...)` 下的均衡 `19/19/19/19/18/18` 分片）按这些坐标路由并采用
  `ALL_EXPECTED_SENDERS` 发送协议（未命中目标发送 `ROUTING_MISS`）。接收端 `assemble_static_to_static()` 将非不规则
  显式来源分片委托给 `IndexedScatterSink`（启用 `require_complete_coverage=True`），按精确全局槽位散射并
  拒绝重复或空洞；反向边可通过 `ShardingSpec.follow(...)` 回执路由将不等长分片精确还原给原始发送方，且
  `assemble_static_to_static()` 收集全部到达分片而不被静态生产者过滤裁掉。

### 动态到静态流式散射（`IndexedScatterSink`）

`IndexedScatterSink` 同时承担异步邮箱流式入队、同步 `assemble_dynamic_to_static` 以及完整覆盖
非规范静态分片的执行核心：

1. 对齐生产者 `global_shape` 与 `target_layout.global_shape`，拒绝不规则载荷并校验非路由维度、坐标形状、`SymmetryReceipt`
   实体数及 dtype；
2. 首次有效分片到达时懒分配零初始化目标缓冲、1 字节/槽位布尔占用位图（`_occupied`）以及以 `world_size` 哨兵填充的可选 `int32` 回执数组；
3. 通过 `PhysicalLayout.project_global_to_local(...)` 投影全局坐标，统一支持等长分块、不等长分块以及 `CyclicPartition` 等非连续静态策略；
4. 跨分片占用位图检查（`_occupied[local_slots]`）与分片内查重拒绝任何重复目标槽位并抛出 `ValueError`，禁止静默覆盖；
   来自无命中发送方的 `ROUTING_MISS` 不会退化或清空活跃的 `IndexedScatterSink`。

### 本地处理器示例

以下独立 CPU 示例验证不等长分块的连续目标切片几何，以及双生产者稀疏动态到静态流式散射：

```python
import numpy as np
from fluxway import DeviceMesh, P, ShardingSpec, SymmetryReceipt, use_backend
from fluxway.spmd_runtime.worker.assembly import IndexedScatterSink

with use_backend("numba_cpu"):
    src_layout = ShardingSpec.chunk(P("data")).bind(DeviceMesh(("data",), (2,)))
    dst_layout = ShardingSpec.chunk(P("data")).bind(DeviceMesh(("data",), (1,)))

    # 5 行不等长全局张量在 2 -> 1 规范 ChunkPartition 下的目标切片区间
    s0 = dst_layout.resolve_contiguous_target_slice(src_layout, 0, 0, (5, 2))
    s1 = dst_layout.resolve_contiguous_target_slice(src_layout, 1, 0, (5, 2))
    assert s0 is not None and (s0.local_start, s0.local_end) == (0, 3)
    assert s1 is not None and (s1.local_start, s1.local_end) == (3, 5)

    # 双生产者稀疏不等长动态到静态流式散射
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

## 边界与限制

- 预接收预留要求 `valid_count == target_slice.length` 且 `payload_shape == target_slice.slice_shape`，
  防止容量分桶填充帧越界覆盖相邻切片。
- 周期性触发算子同时跳过预接收预留与内联写入器提交，避免虚拟步号冲突；活跃写入器由 `WorkerMailbox.clear_step()` 与 `clear_all()` 回收。
- `PlacementSink` 通过封闭多态 OCP 契约（`from_spec`、`absorb_frame_entry`、`reserve_slice`、`should_offload_payload`、`should_fallback_on_non_tensor`、`release_reservation`、`matches_plan` 与 `finalize_assembled`，无 `**kwargs` 且无枚举/绑定表中间层）直接解耦协调器、邮箱与装配分发；可变暂存缓冲分配（`allocate_mutable_buffer`、`normalize_backend_family`）下沉至 Layer-0 `fluxway.common.tensor.backend.base`，在装配层与 Axon RNDV 内存策略之间单一事实来源共享；`IndexedScatterSink` 将坐标投影、片内查重与互斥槽位散射移至短临界区外无锁并行执行；`assemble_tensor_sync` 遇到不匹配的写入器实例时立即抛出 `TypeError`（禁止静默丢弃）。
- 动态 `StepBarrier` 的预期计数绑定仅在卸载入槽成功后事务性提交。
- 本地指针一致性校验仅确认接收端缓冲复用，不代表已测得跨节点 RDMA 吞吐、显存带宽或集群零拷贝性能。
