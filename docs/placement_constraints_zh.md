# 资源放置规则与约束参考

[English](placement_constraints.md)

本文档用直观示例和图解说明如何编写 Fluxway 资源放置策略（`PlacementRecipe`）中的**对象选择、硬约束、优化优先级与弹性资源扩充**。作业启动与运行时校验流程见[资源放置与调度指南](resource_placement_zh.md)。

每个逻辑工作进程由 `(spmd_id, rank)` 唯一标识；这里的 `rank` 是逻辑分片编号，**不是**机器编号、GPU 卡号或单机进程号。放置求解器（底层基于 OR-Tools CP-SAT）的目标，就是把每个 `(spmd_id, rank)` 恰好分配到一台物理节点上。

---

## 一、先分清两类对象：进程集合 vs. 节点集合

很多初学者容易把“选中哪些进程”和“这些进程落在哪些机器上”混在一起。Fluxway 用严格类型把它们分开：

```mermaid
flowchart LR
    W["进程集合 (WorkerSet)<br/>例：workers(Trainer) = {Trainer#0, #1, #2, #3}"] -->|"support(W)<br/>看用到了哪些机器"| N["节点集合 (NodeSet)<br/>例：{node-a, node-b}"]
    W -->|"occupancy(W)<br/>数每台机器各放几个"| V["节点分布向量<br/>例：[node-a: 2, node-b: 2, node-c: 0]"]
    N -->|"cardinality(N)<br/>数一共占了几台机器"| K["标量 (Scalar)<br/>例：2 台"]
```

| 表达式 | 返回类型 | 大白话含义 | 常见例子 |
| --- | --- | --- | --- |
| `workers(S)` | 进程集合 | 计算图中所有使用类 `S` 的工作进程 | `workers(DenseSPMD)` |
| `instance("left")` | 进程集合 | 图中名为 `"left"` 这一个节点实例的进程 | 同一个类在图里挂了两个实例时区分彼此 |
| `rank(W, 0)` / `ranks(W, (0, 1))` | 进程集合 | 从 `W` 中挑出指定逻辑编号的进程 | `rank(instance("left"), 0)` |
| `all_workers()` / `union(A, B)` | 进程集合 | 全部进程，或两组进程的合并 | `union(workers(A), workers(B))` |
| `support(W)` | **节点集合** | 至少放了 1 个 `W` 进程的**物理节点集合** | `support(ReaderSPMD)` |
| `union` / `intersection` / `difference` | **节点集合** | 两个节点集合的并集、交集、差集 | `difference(support(A), support(B))` |
| `cardinality(N)` | 标量 | 节点集合 `N` 里一共有几台机器 | `cardinality(support(all_workers()))` |
| `occupancy(W)` | 节点分布向量 | 每台集群节点上放了几个 `W` 进程（含 0） | 用于配合打散/集中优化目标 |

> 常见坑提醒：同一个类如果在图中注册了两个实例（如 `"left"` 和 `"right"`），`rank(workers(S), 0)` 会同时选中两者的 0 号进程；只想选 `"left"` 的 0 号进程请写 `rank(instance("left"), 0)`。

---

## 二、三大节点集合硬约束（图解）

硬约束必须**全部同时满足**，否则求解直接报错（`PlacementInfeasibleError`），绝不悄悄退化。

```mermaid
flowchart TB
    subgraph EqualBox["equal(A, B)：完全共用同一批机器"]
        direction LR
        EA["node-a: A + B"]
        EB["node-b: A + B"]
    end
    subgraph SubBox["subseteq(A, B)：A 只能放在 B 已使用的机器内"]
        direction LR
        SA["node-a: A + B"]
        SB["node-b: 仅 B（允许）"]
    end
    subgraph DisjBox["disjoint(A, B)：A 与 B 严格隔离，绝不同机"]
        direction LR
        DA["node-a: 仅 A"]
        DB["node-b: 仅 B"]
    end
```

还可用 `equal(x, y)`、`less_equal(x, y)` 比较标量（如限制最多占用 2 台机器：`less_equal(cardinality(support(all_workers())), 2)`），并用 `all_of`、`any_of`、`negate` 逻辑组合约束。

### 完整示例：强制同实例不同 rank 分机 + 跨实例同机对齐

假设 `TaskSPMD`（2 个 rank，各 1 CPU）在计算图中被注册为 `"left"` 和 `"right"` 两个实例，集群有 `node-a` 和 `node-b`（各 2 CPU）：
- 约束 1：`disjoint(support(rank(left, 0)), support(rank(left, 1)))` → `left #0` 和 `left #1` 必须分到两台不同机器；
- 约束 2：`equal(support(left), support(right))` → `right` 必须落在与 `left` 相同的两台机器上。

```mermaid
flowchart TB
    subgraph NA["node-a (2 / 2 CPU)"]
        L0["left #0"] --- R0["right #0"]
    end
    subgraph NB["node-b (2 / 2 CPU)"]
        L1["left #1"] --- R1["right #1"]
    end
```

离线校验代码（不启动 Ray）：

<!-- test:placement-logical-mapping -->
```python
import fluxway as fw
from fluxway.placement import ClusterNode, ClusterSnapshot, PlacementPlanner
from fluxway.placement.inventory import PlacementInventory


class Task:
    def run(self) -> None:
        return None


TaskSPMD = fw.bind_spmd(
    Task,
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(2,),
    run={},
)
builder = fw.GraphBuilder()
builder.add_node("left", TaskSPMD)
builder.add_node("right", TaskSPMD)
builder.add_func_edge("left", "run", "right", "run")
graph = builder.build("logical-mapping")

left = fw.instance("left")
right = fw.instance("right")
recipe = fw.PlacementRecipe(
    recipe_id="separate-ranks",
    constraints=(
        fw.disjoint(fw.support(fw.rank(left, 0)), fw.support(fw.rank(left, 1))),
        fw.equal(fw.support(left), fw.support(right)),
    ),
    objective=fw.lexicographic(fw.max_min(fw.occupancy(fw.workers(TaskSPMD)))),
)
snapshot = ClusterSnapshot.from_nodes(
    (
        ClusterNode(node_id="node-a", resources={"CPU": 2}),
        ClusterNode(node_id="node-b", resources={"CPU": 2}),
    )
)
plan = PlacementPlanner(solve_timeout_s=10).resolve(
    PlacementInventory.from_compiled_graph(graph.require_compiled_graph()),
    recipe,
    snapshot,
)

mapping = {(item.spmd_id, item.rank): item.node_id for item in plan.assignments}
assert mapping["left", 0] != mapping["left", 1]
assert plan.node_ids_for("left") == plan.node_ids_for("right")
assert plan.worker_counts_by_node("right") == [1, 1]
assert all(result.satisfied for result in plan.constraint_results)
```

---

## 三、优化目标：打散（Spread）vs. 装箱集中（Pack）与优先级链

当多个方案都满足硬约束时，用 `lexicographic(第1目标, 第2目标, ...)` 指定**严格先后优先级**：先求出第 1 目标的最优值并锁死，再在同等最优的方案中优化第 2 目标，后续目标**绝不会牺牲**前面目标的结果。

下面用「把 4 个进程放到 2 台 4-CPU 机器上」直观对比两种最常用的分布优化目标：

```mermaid
flowchart LR
    subgraph Spread["max_min(occupancy(W))：尽量打散均衡"]
        direction TB
        S1["node-a: 2 个进程"]
        S2["node-b: 2 个进程"]
        SN["分布 [2, 2]：避免单机热点"]
    end
    subgraph Pack["maximize_majorization(occupancy(W))：尽量装箱集中"]
        direction TB
        P1["node-a: 4 个进程"]
        P2["node-b: 0 个进程（空出整机）"]
        PN["分布 [4, 0]：减少跨机通信 / 省机器"]
    end
```

| 目标表达式 | 工程效果 | 典型用途 |
| --- | --- | --- |
| `minimize(x)` / `maximize(x)` | 最小化或最大化某个标量 | 尽量少占机器数 `minimize(cardinality(support(all_workers())))` |
| `max_min(v)` | **打散均衡**：把向量从小到大排，优先抬高最小值 | 让各节点负载均衡、避免单机过载 |
| `maximize_majorization(v)` | **装箱集中**：把向量从大到小排，优先把高负载节点装满 | 把关联进程尽量塞进同一台机器，减少跨机流量 |

### 推荐直接使用的预置目标：`AFFINITY_FIRST`

多数异构训练作业不需要从零手写多目标链，直接传 `objective=fw.AFFINITY_FIRST` 即可。它的内置优先级顺序非常符合集群直觉：
1. 优先公平扩充参与了节点亲和约束的 SPMD 的弹性资源，再扩充其余独立 SPMD；
2. 尽量减少总共占用的物理节点数；
3. 集中目标进程分布；
4. 提高亲和关系的覆盖率与同机进程对数；
5. 最后尽量降低集群剩余资源碎片率。

> 说明：`AFFINITY_FIRST` 自动从你的 `constraints` 中提取节点亲和关系，无需额外配置映射表。

---

## 四、弹性资源档位（`ResourceScale`）与资源核算

除了固定底线配额 `base`，你还可以给某组 SPMD 声明 `ResourceScale`：**当集群有富余 CPU/内存时，求解器为该实例的每个进程同步追加相同整数档位 `q`（`0 <= q <= max_steps`）的资源**，每个进程最终拿到 `base + q * step`。

此外，`ray_component_limits` 会额外叠加在每个进程的集群预留量上（为 Ray 运行时组件留出余量，但不计入用户可见的 `resources_at(q)`）。资源量必须使用整数或精确的 `Decimal`（内存单位为字节），禁止浮点数。

```mermaid
flowchart LR
    B["基础配额 base<br/>1 CPU"] --> S["+ 弹性档位 q=1 (step=1 CPU)<br/>resources_at(1) = 2 CPU"]
    S --> R["+ Ray 组件预留 (0.25 CPU)<br/>placement_resources_at(1) = 2.25 CPU"]
```

<!-- test:placement-resource-scaling -->
```python
from decimal import Decimal

from fluxway import ResourceProfile, ResourceScale

profile = ResourceProfile(
    base={"CPU": 1, "memory": 1024 * 1024},
    scale=ResourceScale(step={"CPU": 1}, max_steps=2, weight=Decimal("1.5")),
    ray_component_limits={"CPU": Decimal("0.25")},
)

assert profile.minimum["CPU"] == 1
assert profile.maximum["CPU"] == 3
assert profile.resources_at(1)["CPU"] == 2
assert profile.placement_resources_at(1)["CPU"] == Decimal("2.25")
```

常用资源核算表达式：
- `resource_usage(W, "CPU")`：累加选中进程的总 CPU 分配量（含 `ray_component_limits`）。
- `resource_capacity(N, "CPU")`：累加节点集合 `N` 的总 CPU 容量。
- `allocated_quanta(W)`：累加选中实例各自获得的弹性档位数（按实例计数，不按进程数重复累加）。
- `weighted_dominant_share(W)`：用于按权重公平分配弹性资源的向量目标（仅作优化目标，不能作标量硬约束）。
- `resource_fragmentation()`：集群资源碎片度标量，可用于约束或最小化目标。

---

## 五、求解器原理与严格失败语义

- 求解器为每个 `(worker, node)` 建立 0-1 决策变量 `x[w, n]`，强制每个进程恰好落在一台节点上（`sum_n x[w, n] = 1`），且每台节点上每种资源（含 Coordinator 预留量与 `ray_component_limits`）总分配量不超过节点容量。
- 求解完成后，独立的求值器会再次逐条核验全部硬约束。
- 遇到非法表达式、未知类或实例、越界 rank、无解（`PlacementInfeasibleError`）或超时（`PlacementSolveTimeoutError`）均会直接抛出异常，**不会静默放宽约束或降级为默认放置**。
