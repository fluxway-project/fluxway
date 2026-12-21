# 传输计划

[英文版](transfer_planning.md)

传输计划回答两个问题：消费者从哪个生产者接收数据，以及需要发送张量的哪一部分。
`CompiledGraph` 保存声明，`CompiledDependency` 绑定活动编号范围，
`CompiledSendPlan` 生成发送指令。来源任务、步骤准入和检查点进度各有独立责任者，
见[来源协调](source_coordination_zh.md)和[执行生命周期](execution_lifecycle_zh.md)。

## 传递完整单元

消费者需要一个生产者的完整结果时，使用 `WholeUnitRouting`。
在执行实例 `e` 中，生产者 `p` 产生 `U(e, p)`；映射 `f` 让消费者 `c`
恰好接收 `U(e, f(c))`：

```python
from fluxway import WholeUnitRouting

relation = WholeUnitRouting((1, 0, 1, 0)).bind(source_count=2, target_count=4)
assert relation.producers_by_target == ((1,), (0,), (1,), (0,))
assert relation.consumers_by_source == ((1, 3), (0, 2))
```

消费者 0、2 接收生产者 1，消费者 1、3 接收生产者 0。排列用于交换完整单元，
重复的生产者编号用于复制。每个消费者必须指定一个有效生产者，每个活动生产者都必须被使用。
例如，两个生产者使用 `(0, 0)` 会遗漏生产者 1，因此抛出 `ValueError`。
自定义声明实现 `UnitRouting.bind()` 并返回 `TransferRelation`，编译器检查相同的编号范围和完整性。

以下公开接口示例只在本地编译计算图，不启动工作进程：

```python
import numpy as np
import fluxway as fw
from fluxway import P, ShardingSpec, TransportTensor, WholeUnitRouting


class Producer:
    def emit(self) -> dict[str, TransportTensor]:
        return {"value": TransportTensor(np.array([10, 20], dtype=np.int32))}


class Consumer:
    def accept(self, value: TransportTensor) -> None:
        self.total = int(value.flat_values.sum())


builder = fw.GraphBuilder()
builder.add_node(
    "producer",
    fw.bind_spmd(
        Producer,
        mesh_axis_names=("data",),
        mesh_axis_shapes=(2,),
        resource_profile=fw.ResourceProfile(base={"CPU": 1}),
        emit={"output_sharding": {"value": ShardingSpec.chunk(P("data"))}},
    ),
)
builder.add_node(
    "consumer",
    fw.bind_spmd(
        Consumer,
        mesh_axis_names=("data",),
        mesh_axis_shapes=(4,),
        resource_profile=fw.ResourceProfile(base={"CPU": 1}),
        accept={"input_sharding": {"value": ShardingSpec.chunk(P("data"))}},
    ),
)
builder.add_func_edge(
    "producer",
    "emit",
    "consumer",
    "accept",
    tensor_map={"value": "value"},
    unit_routing=WholeUnitRouting((1, 0, 1, 0)),
)
graph = builder.build("complete-units").require_compiled_graph()
dependency = graph.dependencies[0]
relation = dependency.unit_relation(dependency.transfers[0].transfer_code)
assert relation is not None
assert relation.consumers_by_source == ((1, 3), (0, 2))
```

该关系应用于边上每个映射的张量端口，普通算子与来源算子都能使用。
函数式构图调用也接受相同的 `unit_routing` 参数。仅表达先后顺序的边和 `local_only` 边拒绝此声明。

选定完整单元关系后，`input_sharding` 不会再次拆分单元。同一执行实例中的多个完整单元
不能悄悄合并为一个输入；需要保持独立时，使用不同执行实例或显式输入端口。

## 按周期执行分组

执行组保存有序物理编号和从零编号的逻辑网格。布局计算使用组内逻辑坐标，
传输帧和一致性主体保留发送端的物理编号。

以下本地编译示例用于检查运行时内部接入所使用的布局：

```python
from fluxway import DeviceMesh
from fluxway.common.graph.execution_layout import compile_execution_layout

layout = compile_execution_layout(
    DeviceMesh(("data",), (8,)),
    groups=((0, 4), (1, 5), (2, 6), (3, 7)),
)
assert layout.group_for_step(0).physical_ranks == (0, 4)
assert layout.group_for_step(1).physical_ranks == (1, 5)
assert layout.group_for_step(4).physical_ranks == (0, 4)
assert layout.group_for_rank(5).logical_rank(5) == 1
assert layout.group_for_rank(5).physical_rank(0) == 1
```

如果两个消费者使用恒等映射 `(0, 1)`，第一步由读取进程 0 供应输入进程 0，
读取进程 4 供应输入进程 1；下一步使用读取进程 1、5。每个输入进程在一个周期内
接收四个独立的小批次，每个执行实例只接收其中一个。

通过 `spmd_source(step_cycle_active_rank_groups=...)`、
`bind_spmd(..., is_source=True, step_cycle_active_rank_groups=...)` 或
`OperatorSpec.step_cycle_active_rank_groups` 声明源算子分组。编译器把布局保存在
`CompiledOperator.execution_layout` 中。执行第 `s` 步时，图调度
`groups[s % len(groups)]` 中的物理 rank，组内顺序决定各自的逻辑 rank。下游算子
遵循各自编译后的布局。直接 eager 调用会立即执行该方法，在 `operator_context` 中
调用也是如此。

各组必须同样大小、完整且不重复地覆盖所有物理 rank，并保留网格的尾部维度。只有一组时，
所有 rank 每步都参与，组内顺序可用于调整逻辑 rank。省略声明时，所有 rank 按物理
rank 顺序组成一组。

辅助函数可生成连续或交错的分组，也可用显式元组指定组内物理 rank 的顺序。

```python
from fluxway import (
    contiguous_step_cycle_groups,
    spmd_source,
    strided_step_cycle_groups,
)

# 1) 连续轮转：step 0 用 (0, 1)，step 1 用 (2, 3) -> ((0, 1), (2, 3))
@spmd_source(step_cycle_active_rank_groups=contiguous_step_cycle_groups(4, 2))
class ContiguousSource: ...

# 2) 跨步交错：step 0 用 (0, 2)，step 1 用 (1, 3) -> ((0, 2), (1, 3))
@spmd_source(step_cycle_active_rank_groups=strided_step_cycle_groups(4, 2))
class StridedSource: ...

# 3) 完全自定义物理 rank 顺序：step 0 用 (3, 0)，step 1 用 (2, 1)
@spmd_source(step_cycle_active_rank_groups=((3, 0), (2, 1)))
class CustomSource: ...
```

非法编号查询直接抛错。调度器、来源计划、控制消息主节点、发送计划和放置引擎都使用同一份编译结果。

读取与输入进程的同节点约束由完整单元关系和执行周期确定；用户放置约束与之冲突时直接失败。
其他节点之间的亲和性需要单独声明，例如输入与稠密计算节点。
同节点约束本身不会选择共享内存传输。

## 跨网格轴传递分片

未声明 `unit_routing` 时，计划器计算 `output_sharding` 与 `input_sharding` 的分片交集，
多个生产者的分片可以装配为一个目标张量。回执路由按记录的生产者标签返回，优先于静态分片几何。
即使布局相同，只要目标由回执决定，也不能改走静态直达路径。完整单元路由与回执路由不能用于同一传输。

以下本地示例将 12 个坐标分配到两个数据编号，并沿三个模型编号复制各分区：

```python
from fluxway import DeviceMesh, P, ShardingSpec
from fluxway.common.tensor.sharding import RangeIndices, RoutingDomain

mesh = DeviceMesh(("data", "model"), (2, 3))
target = ShardingSpec.chunk(P("data")).bind(mesh)
domain = RoutingDomain.from_layout(
    target=target,
    axis_sizes=(12,),
    axis_indices=(RangeIndices.contiguous(start=6, length=6),),
)
assert domain.domain_size == 12
assert domain.axes[0].num_workers == 2
assert domain.replica is not None
assert domain.replica.axes == ("model",)
assert domain.replica_size == 3
```

`axis_sizes` 表示全局路由范围，索引长度表示本地实体数，两者不必相同。
规则跨步使用 `RangeIndices.cyclic()`，显式键使用 `LiteralIndices`，完整区间使用 `IdentityIndices`：

```python
import numpy as np
from fluxway.common.tensor.sharding import IdentityIndices, LiteralIndices, RangeIndices

cyclic = RangeIndices.cyclic(start=1, length=3, num_workers=2)
explicit = LiteralIndices(length=3, values=np.array([5, 1, 4], dtype=np.int64))
identity = IdentityIndices(length=6)
assert tuple(cyclic.start + i * cyclic.stride for i in range(cyclic.length)) == (
    1,
    3,
    5,
)
assert explicit.values.tolist() == [5, 1, 4]
assert identity.length == 6
```

多个路由轴使用 `combine="cartesian"` 时形成笛卡尔积；运行时逐行绑定使用
`combine="zip"`，让每行只有一个路由决定。可选的 `valid_length` 表示容量填充前的有效前缀。

## 回传路由

使用 `ShardingSpec.follow("lookup.ids")` 按输入的 `SymmetryReceipt` 逐行回传。
跟随同一请求的输出共享完成计划。筛选或重排行时，同步变换回执和原始索引。

在同一步按原布局回传给原请求组时，请求方只等待收到数据的分片。
即使所有行都被过滤，收到请求的分片也须回复。空请求由一个分片返回输出结构。
向未发出请求的进程回传数据会报错。

该优化适用于无条件、非交错的远程传输，要求布局无副本且所有进程按物理编号顺序参与。
请求须使用独立布局，不使用整单元路由。其他回执路由等待参与发送的进程，周期屏障按配置的数量完成。

静态分片合批要求路由维度的全局长度一致，未参与分片的特征宽度可以不同。
稠密分片输入需声明 `global_shape`。零行分片保留数据类型、后续维度和全局形状，算子照常执行。
按内容路由的请求允许任意数量的空分片。

## 静态坐标投影与边界校验

静态分区策略在 `fluxway.common.tensor.sharding` 中同时定义正向路由（`__call__`、`plan_indices_spec`）与
逆向局部投影（`shard_extent`、`shard_bounds`、`project_global_to_local -> LocalSlotProjection`）。
`ceil_chunk_size` 与 `chunk_bounds` 作为分块几何的唯一数学实现，使 `PhysicalLayout.get_shard_shape()`
能够以 `O(1)` 闭式计算静态分片形状而无需分配坐标数组。`CyclicPartition` 等非连续静态策略直接将全局坐标投影到
局部槽位，不依赖连续包围区间假设：

```python
import numpy as np
from fluxway import DeviceMesh, P, ShardingSpec, use_backend

with use_backend("numba_cpu"):
    mesh = DeviceMesh(("data",), (2,))
    cyclic = ShardingSpec.cyclic(P("data")).bind(mesh)
    coords = np.array([0, 1, 2, 3, 4], dtype=np.int64)
    proj = cyclic.project_global_to_local(1, 0, coords, data_shape=(5, 2))
    assert proj.shard_extent == 2
    assert proj.owned_mask.tolist() == [False, True, False, True, False]
    assert proj.local_slots.tolist() == [0, 1]
```

- **静态与动态坐标域**：静态策略（`RoutingParadigm.STATIC`）要求整数坐标严格位于 `[0, dim_size)` 内。
  `TransportPlanner` 在规划阶段将越界静态坐标统计至 `TransportPlan.invalid_destination_count`，由
  `BaseDataDistributor.plan_and_shard()` 立即抛错，接收端在 `PhysicalLayout.project_global_to_local()`
  中执行同等校验；动态策略（`RoutingParadigm.DYNAMIC`）支持任意业务键域。
- **显式路由、规范落地与有界缓存**：1:1 恒等直发捷径（`CompiledTensorRoute.effective_direct_targets()`）仅在
  `RoutingSourceKind.SOURCE_LAYOUT` 时生效，显式 `routing_indices` 或回执路由不会被静态捷径绕过。
  `PhysicalLayout.supports_contiguous_target_slice()` 作为规范 dim-0 `ChunkPartition` 直接落地的单一事实来源；
  当实际行数偏离规范 `shard_extent` 时置位 `LAYOUT_FLAG_NON_CANONICAL_PLACEMENT = 0x08`（由
  `fluxway.transport.coherence.unpack_entry_state_flags` 单次解包校验）。副本展开与目标映射统一经
  `DeviceMesh.get_rank()` 支持非恒等 `device_ids`，`TransportFrameTemplateCache` 采用有界 LRU，规范 CUDA 设备字符串
  （`cuda`、`cuda:N`）在 `HybridBackend` 与 `dlpack` 中语义一致。接收端装配契约见[分片装配与直接落地](shard_assembly_zh.md)。

## 解析动态路由资源

`FunctionPartition` 为每个输入键计算目标分区。函数接收 `values`，以及关键字参数
`partition_count`、`domain_size`；附加 `arguments` 必须可哈希，且不能占用这两个名称。
以下处理器示例通过资源句柄解析路由函数：

```python
import numpy as np
from fluxway import (
    FunctionPartition,
    SharedObjectHandle,
    SharedObjectRegistry,
    bind_shared_object_registry,
    use_backend,
)


def route(values, *, partition_count, domain_size, offset):
    return (values + domain_size + offset) % partition_count


registry = SharedObjectRegistry()
registry.register("routing", "offset", route)
partition = FunctionPartition(
    target=SharedObjectHandle(namespace="routing", resource_id="offset"),
    arguments={"offset": 1},
)
with use_backend("numba_cpu"), bind_shared_object_registry(registry):
    destinations = partition(np.array([0, 1, 2, 3]), dim_size=8, num_workers=2)
    assert destinations.tolist() == [1, 0, 1, 0]
```

直接传入 `target=route` 使用相同的函数契约，不需要注册表。
未绑定注册表、资源缺失或函数签名不匹配时直接抛错；图声明不需要嵌入工作进程地址或远程对象句柄。

`LogicalPartitionBinding` 按逻辑编号选择工作进程内的值，也可以先投影到指定轴。
它不映射物理编号，也不负责扩缩容后的状态恢复：

```python
from fluxway import DeviceMesh, LogicalPartitionBinding

mesh = DeviceMesh(("data", "model"), (2, 3))
binding = LogicalPartitionBinding({0: "left", 1: "right"}, axes=("data",))
assert binding.resolve(2, logical_mesh=mesh) == "left"
assert binding.resolve(3, logical_mesh=mesh) == "right"
```

## 从声明交接到执行

```mermaid
sequenceDiagram
    participant A as 应用构图
    participant G as CompiledGraph
    participant P as CompiledSendPlan
    participant W as 工作进程
    participant T as 数据面
    A->>G: 编译依赖、执行组及张量声明
    G->>G: 绑定完整单元关系并校验编号范围
    G-->>W: 不可变 SPMD 图投影
    W->>P: 用编译依赖和当前秩构建发送指令
    P-->>W: 冻结路由、端口和一致性身份绑定
    loop 每个已获准步骤
        W->>W: 运行算子，得到 TransportTensor
        W->>P: 传入步骤及实际张量元数据
        P->>P: 按完整单元、回执或分片规则生成帧
        P-->>W: 完整目标批次元组
        W->>T: 一次登记完整发布
        T-->>W: 异步交付结果
    end
```

布局和静态路由在初始化时绑定；动态索引与回执在每次执行时求值。交付排序、并发扇出及接收证明见[数据面运行时](dataplane_runtime_zh.md)。

## 交付与内存边界

完整单元关系以及可证明等价的静态连续分片可以编译为直达目标，复用现有分发器和传输帧格式。
直达交付跳过排序、收集打包和多分片值拼接。分片计划中，`sort_indices=None` 表示无需重排，
真实排列才调用后端收集操作。某个批次恰好有序，不能证明动态路由始终为恒等映射。

这些结论只涉及计划和本地装配，不能证明跨进程零复制、网络吞吐、来源处理恰好一次或数值重放。
相关边界见[数据面运行时](dataplane_runtime_zh.md)，载荷生命周期见[一致性协议](coherence_protocol_zh.md)。
