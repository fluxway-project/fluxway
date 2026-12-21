# 资源放置与调度指南

[English](resource_placement.md)

在异构多机集群上运行 Fluxway 计算图时，**资源放置（Resource Placement）** 负责回答两个核心问题：
1. **哪些工作进程必须共机，哪些必须隔离？**（硬约束）
2. **在所有满足条件的排布方案里，优先选哪一种？**（优化目标，例如打散均衡、减少占用机器数、提高同机亲和度）

职责拆分遵循单一事实来源原则：
- **单进程硬件需求**写在各 SPMD 节点的 `ResourceProfile` 中（例如每个 Worker 需要 1 GPU、4 CPU）；
- **跨角色拓扑约束与优化优先级**写在全局的 `PlacementRecipe` 中（中文统称**放置策略**），不重复声明单进程资源。

```mermaid
flowchart LR
    G["计算图声明<br/>各 SPMD 进程数 + ResourceProfile"] --> S["PlacementPlanner<br/>(约束求解与多目标优化)"]
    R["放置策略 PlacementRecipe<br/>硬约束 + 优化优先级"] --> S
    C["集群实时快照 ClusterSnapshot<br/>各物理节点可用 CPU / GPU / 内存"] --> S
    S --> P["精确放置方案 ResolvedPlacementPlan<br/>每个 (spmd_id, rank) -> node_id"]
    P --> Ray["Ray 按 NodeID 固定预留资源包<br/>启动 Worker 并核验真实所在节点"]
```

---

## 示例 1：同节点亲和 + 负载均衡（本地离线演练）

假设集群有 2 台 2-CPU 节点（`node-a`、`node-b`），我们需要部署 **2 个 Reader**（各 1 CPU）和 **2 个 Trainer**（各 1 CPU），并要求：
- **硬约束**：Reader 和 Trainer 使用完全相同的节点集合（`equal(support(ReaderSPMD), support(TrainerSPMD))`）；
- **第 1 优先级目标**：让 Trainer 尽量均匀分散到各节点（`max_min(occupancy(TrainerSPMD))`）；
- **第 2 优先级目标**：在不破坏第 1 目标的前提下，尽量少占机器（`minimize(occupied_nodes)`）。

求解器得到的唯一最优拓扑如下：

```mermaid
flowchart TB
    subgraph NodeA["node-a (已用 2 / 2 CPU)"]
        direction LR
        R0["readers #0 (1 CPU)"]
        T0["trainers #0 (1 CPU)"]
        R0 ---|"同机本地通信"| T0
    end
    subgraph NodeB["node-b (已用 2 / 2 CPU)"]
        direction LR
        R1["readers #1 (1 CPU)"]
        T1["trainers #1 (1 CPU)"]
        R1 ---|"同机本地通信"| T1
    end
```

下面的代码可在本地直接运行并校验求解结果（使用模拟集群快照，不启动 Ray，也不预留真实资源）：

<!-- test:placement-offline-recipe -->
```python
import fluxway as fw
from fluxway.placement import ClusterNode, ClusterSnapshot, PlacementPlanner
from fluxway.placement.inventory import PlacementInventory


class Reader:
    def ready(self) -> None:
        return None


class Trainer:
    def train(self) -> None:
        return None


ReaderSPMD = fw.bind_spmd(
    Reader,
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(2,),
    ready={},
)
TrainerSPMD = fw.bind_spmd(
    Trainer,
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(2,),
    train={},
)
builder = fw.GraphBuilder()
builder.add_node("readers", ReaderSPMD)
builder.add_node("trainers", TrainerSPMD)
builder.add_func_edge("readers", "ready", "trainers", "train")
graph = builder.build("placement-example")

occupied_nodes = fw.cardinality(fw.support(fw.all_workers()))
recipe = fw.PlacementRecipe(
    recipe_id="shared-nodes",
    constraints=(fw.equal(fw.support(ReaderSPMD), fw.support(TrainerSPMD)),),
    objective=fw.lexicographic(
        fw.max_min(fw.occupancy(TrainerSPMD)),
        fw.minimize(occupied_nodes),
    ),
)
snapshot = ClusterSnapshot.from_nodes(
    (
        ClusterNode(node_id="node-a", resources={"CPU": 2}),
        ClusterNode(node_id="node-b", resources={"CPU": 2}),
    )
)
inventory = PlacementInventory.from_compiled_graph(graph.require_compiled_graph())
plan = PlacementPlanner(solve_timeout_s=10).resolve(inventory, recipe, snapshot)

assert plan.worker_counts_by_node("readers") == [1, 1]
assert plan.worker_counts_by_node("trainers") == [1, 1]
assert all(result.satisfied for result in plan.constraint_results)
assert {item.node_id for item in plan.assignments} == {"node-a", "node-b"}
```

> 说明：`PlacementInventory` 用于离线校验场景；通过 `fluxway.start()` 正常启动作业时，运行时会自动从编译图构建它。当多台节点完全对称时，不要假设 rank 0 一定固定落在 `node-a`。

---

## 示例 2：典型异构集群三角色放置（CPU 节点 + GPU 节点）

在推荐训练或全模态训练中，集群通常同时包含 **GPU 节点** 和 **大内存纯 CPU 节点**。例如：
- `gpu-node-0`、`gpu-node-1`：每台 `8 CPU + 2 GPU`；
- `cpu-node-0`：`16 CPU + 0 GPU`。

我们希望：
1. **Dense（4 个进程，各 1 GPU + 2 CPU）** 自动落到两台 GPU 节点上；
2. **Reader（4 个进程，各 2 CPU）** 必须放在 Dense 所在的机器内（`subseteq(support(Reader), support(Dense))`），减少跨机传输；
3. **SparseTable（2 个进程，各 8 CPU）** 与 Dense 严格隔离（`disjoint(support(SparseTable), support(Dense))`），独占纯 CPU 节点，避免与 GPU 宿主机争抢内存带宽。

只需两条硬约束 + 预置目标 `fw.AFFINITY_FIRST` 即可得到清晰的异构拓扑：

```mermaid
flowchart TB
    subgraph GPU0["gpu-node-0 (8 CPU, 2 GPU)"]
        D0["Dense #0 (1 GPU, 2 CPU)"]
        D1["Dense #1 (1 GPU, 2 CPU)"]
        RD0["Reader #0 (2 CPU)"]
        RD1["Reader #1 (2 CPU)"]
        RD0 --> D0
        RD1 --> D1
    end
    subgraph GPU1["gpu-node-1 (8 CPU, 2 GPU)"]
        D2["Dense #2 (1 GPU, 2 CPU)"]
        D3["Dense #3 (1 GPU, 2 CPU)"]
        RD2["Reader #2 (2 CPU)"]
        RD3["Reader #3 (2 CPU)"]
        RD2 --> D2
        RD3 --> D3
    end
    subgraph CPU0["cpu-node-0 (16 CPU, 0 GPU)"]
        S0["SparseTable #0 (8 CPU)"]
        S1["SparseTable #1 (8 CPU)"]
    end
    GPU0 <-->|"跨机稀疏查询 / 梯度回传"| CPU0
    GPU1 <-->|"跨机稀疏查询 / 梯度回传"| CPU0
```

所有节点选择、约束语法与优化目标详见 [资源放置规则与约束参考](placement_constraints_zh.md)。

---

## 使用放置策略启动作业

在已初始化的 Ray 集群上，将完整计算图和 `PlacementRecipe` 传入 `fluxway.start()`：

<!-- test:placement-controller-entry -->
```python
from fluxway import Graph, GraphExecution, PlacementRecipe, start


async def run_job(graph: Graph, recipe: PlacementRecipe) -> GraphExecution:
    execution = await start(graph, placement_recipe=recipe)
    try:
        await execution.wait()
        return execution
    finally:
        await execution.cancel()
```

- `wait()` 在作业成功后返回，执行失败时直接抛出异常；`finally` 保证异常或取消时释放全部 Ray 资源包与进程。
- 资源不足、未知 SPMD、硬约束冲突或求解超时都会立即报错，**绝不悄悄放宽硬约束**。
- 控制器持有 Ray 放置组（PlacementGroup），按规划出的 `NodeID` 通过 `ray.io/node-id` 标签逐节点固定资源包；每个工作进程启动后必须回传自身真实 `NodeID` 供控制器复核（IP 地址不能替代节点身份）。

```mermaid
sequenceDiagram
    participant C as 控制器调度器
    participant P as 规划求解线程
    participant R as Ray 集群
    participant D as SPMD 协调器组
    participant W as 工作进程组
    C->>R: 读取各节点与可用资源
    R-->>C: ClusterSnapshot
    C->>P: to_thread(PlacementPlanner.resolve)
    P->>P: 求解硬约束 -> 按优先级优化 -> 独立复核
    P-->>C: ResolvedPlacementPlan
    C->>R: 二次核对集群快照未失效
    C->>R: 按 NodeID 创建固定共享资源包 (PlacementGroup)
    C->>R: await pg.ready()
    R-->>C: 全部资源包就绪
    C->>D: 并发启动各 SPMD，传入 rank -> bundle 映射
    D->>W: 在指定资源包内创建工作进程
    W-->>D: 上报真实 NodeID 与拓扑
    D-->>C: 启动完成并汇总节点校验结果
    C->>C: 按原策略复核真实落点，进入 READY
```

> 注意：离线调用 `PlacementPlanner.resolve()` 仅做方案计算，不预留 Ray 资源；若快照在预留前发生变化、放置组等待失败或取消，都会自动释放已申请资源并报错，不能把“已求解”等同于“已就绪”。

---

## 区分硬件配额与进程内运行时对象（`SharedObjectRegistry`）

- **集群硬件配额**（CPU / GPU / 内存 / 自定义加速器）：通过 `ResourceProfile` 声明，由放置求解器分配。
- **进程内活对象**（如路由表、设备网格、本地句柄）：不能放进 `PlacementRecipe`，而是由 `SharedObjectRegistry` 管理，并通过轻量的 `SharedObjectHandle` 引用。

<!-- test:placement-resource-registry -->
```python
from io import BytesIO

from fluxway import (
    SharedObjectHandle,
    SharedObjectRegistry,
    bind_shared_object_registry,
    get_active_shared_object_registry,
)

registry = SharedObjectRegistry()
handle = SharedObjectHandle(namespace="buffers", resource_id="batch")
buffer = BytesIO(b"input")
registry.register(handle.namespace, handle.resource_id, buffer)

try:
    with bind_shared_object_registry(registry):
        active = get_active_shared_object_registry()
        resource = active.resolve(handle.namespace, handle.resource_id)
        assert resource.read() == b"input"
finally:
    owned_resource = registry.unregister(handle.namespace, handle.resource_id)
    owned_resource.close()

assert buffer.closed
assert not registry.contains(handle.namespace, handle.resource_id)
```

- 退出 `with bind_shared_object_registry(registry)` 时会自动恢复先前上下文；无法使用 `with` 的代码需成对调用 `token = set_active_shared_object_registry(registry)` 与 `reset_active_shared_object_registry(token)`。
- 重复注册、缺失目标或在无活动注册表时查找都会直接抛出异常。
- `unregister()` 与 `clear()` 仅移除引用而不关闭底层对象，资源所有者必须在[算子关闭阶段](worker_process_operators_zh.md)主动关闭。
