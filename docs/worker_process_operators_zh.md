# 工作进程算子

[英文版](worker_process_operators.md)

有状态算子实例属于一个 SPMD 工作进程。如果构造函数创建进程本地句柄，
或者需要最终的工作进程拓扑，例如调用 `jax.distributed.initialize`，使用
`@requires_worker_process`。普通有状态类不需要这一标记。

## 声明算子并释放资源

下面将无状态的输入准备与有状态的文件写入分开。
`bind_spmd` 保留原始类供本地检查，并创建用于计算图执行的 SPMD 声明。
写入器只有一个工作进程，因此输出路径只有一个所有者。该路径必须尚不存在。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import fluxway as fw
from fluxway.common.graph.policy import AsyncPolicy, StatePolicy


@fw.requires_worker_process
class BatchWriter:
    def __init__(self, output_path: str):
        self._stream = Path(output_path).open("x", encoding="utf-8")

    def prepare(self, values: np.ndarray) -> dict[str, np.ndarray]:
        return {"values": np.abs(values)}

    def write(self, values: np.ndarray) -> int:
        self._stream.writelines(f"{value}\n" for value in values.tolist())
        return len(values)

    def on_shutdown(self) -> None:
        self._stream.close()


replicated = {"type": "static", "axis": []}
WriterSPMD = fw.bind_spmd(
    BatchWriter,
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(1,),
    prepare={
        "input_sharding": {"values": replicated},
        "output_sharding": {"values": replicated},
        "async_policy": AsyncPolicy.pipelined(depth=2, state=StatePolicy.thread_safe()),
    },
    write={
        "input_sharding": {"values": replicated},
        "async_policy": AsyncPolicy.pipelined(depth=2, state=StatePolicy.exclusive()),
    },
)


def build_writer_graph(output_path: str) -> fw.Graph:
    builder = fw.Builder()
    builder.add_node("writer", WriterSPMD, output_path=output_path)
    builder.add_func_edge(
        "writer",
        "prepare",
        "writer",
        "write",
        tensor_map={"values": "values"},
        local_only=True,
    )
    return builder.build("batch-writer")


Path("tmp").mkdir(exist_ok=True)
with TemporaryDirectory(dir="tmp") as directory:
    output = Path(directory) / "batch.txt"
    writer = BatchWriter(str(output))
    try:
        prepared = writer.prepare(np.array([-1, 2, -3]))
        assert writer.write(prepared["values"]) == 3
    finally:
        writer.on_shutdown()
    assert output.read_text() == "1\n2\n3\n"

    graph = build_writer_graph(str(Path(directory) / "runtime.txt"))
    view = graph.require_compiled_graph().spmd("writer")
    assert view.operator("prepare").spec.async_policy.state.access == "thread_safe"
    assert view.operator("write").spec.async_policy.state.access == "exclusive"
    assert view.operator("write").spec.requires_worker_process
```

直接调用会在 CPU 上检查文件内容、资源生命周期和编译后的策略，不会运行 Ray 工作进程。
计算图展示了本地交接；启动作业前，需要为 `prepare` 连接实际数据源。
`local_only=True` 表示同一工作进程内的依赖，不是远程调用。

启动时，Fluxway 在每个工作进程内为每个所有者类创建一个实例，并在该类的算子之间共享。
构造参数取自节点的静态参数，例如上面的 `output_path`。
在 `__init__` 之前，Fluxway 还会提供 `rank`、`world_size`、`local_rank`、
`local_world_size`、`node_rank`、`num_nodes`、`spmd_id`、`rank0_address`
和 `ray_component_limits`。`self.ctx` 携带当前调用的上下文，会随调用变化。

正常关闭工作进程时，即使多个算子共享同一实例，Fluxway 也只调用一次该实例的
`on_shutdown()`。该方法可以是同步函数，也可以返回可等待对象。
关闭过程会尝试清理所有实例，并传播清理错误。强制终止进程不能保证执行清理；
缓冲文件也不提供检查点或崩溃恢复保证。注册表不会替资源所有者关闭对象，见
[资源所有权](resource_placement_zh.md#区分硬件配额与进程内运行时对象resourceregistry)。

## 用户代码在哪里运行

| 可调用对象 | 执行方式 |
| --- | --- |
| 普通 Python 函数 | 异步提交到工作进程内的命名线程通道 |
| 返回协程对象的普通函数 | 工作线程运行该协程至完成 |
| 协程函数（`async def`） | 使用 `COROUTINE_ASYNC`，在执行器的事件循环上协作运行 |

`@requires_worker_process` 控制构造位置，不改变上表中的选择。
协程等待时必须让出控制权；在 `async def` 内执行阻塞操作会阻塞执行器的事件循环。
进程编号和执行步等上下文变量会随调用传入工作线程。异常会传播到本地执行计划并使工作进程失败。

这样，普通算子运行时，传输接收、信箱更新、输入准备、输出交付和调度器唤醒仍可推进。
标准 CPython 下，计算密集的 Python 代码仍然竞争 GIL。
释放 GIL 的原生代码可以重叠；自由线程版 CPython 还可以并行执行 Python 字节码，
通道和调度规则保持一致。

```mermaid
sequenceDiagram
    participant P as 本地执行计划
    participant E as UserCallableExecutor
    participant T as 命名线程通道
    participant L as 工作进程事件循环
    P->>P: 按状态策略取得所需资源
    P->>E: execute(spec)
    alt 普通 Python 函数
        E->>T: 提交函数及上下文变量
        par 用户函数在线程运行
            T->>T: fn()
            opt 返回协程对象
                T->>T: 在线程中运行协程至完成
            end
        and 事件循环继续推进
            L->>L: 接收、邮箱、交付与调度
        end
        T-->>E: 结果或异常
    else 协程函数
        E->>L: await fn()
        L->>L: 在每次 await 处协作让出控制权
        L-->>E: 结果或异常
    end
    E-->>P: 返回结果或使本地计划失败
    P->>P: 释放本次调用的状态资源
```

线程通道与状态锁是不同边界：`thread_safe()` 允许共用实例的调用重叠，`exclusive()` 保留互斥。协程内的同步阻塞工作仍会阻塞事件循环。

启用性能分析后，`user_callable.execute` 包含排队时间；
`user_callable.function_run` 只测量函数调用，不包含通道排队和工作进程上下文设置。
`worker_process_call.thread_run` 记录工作线程的执行区间，性能分析直接记录所选通道。

### 关闭时的并发边界

```mermaid
sequenceDiagram
    participant C as 关闭调用方
    participant W as 工作进程唯一关闭任务
    participant T as 用户调用运行时
    participant O as 算子拥有者
    participant P as 检查点协调器
    C->>W: await close()
    W->>W: 停止调度，取消并等待计划、交付与后台任务
    par 结算用户调用
        W->>T: await drain()
        T-->>W: 调用结算结果
    and 清理实例
        W->>O: 每个唯一实例调用一次 on_shutdown()
        O-->>W: 同步返回或等待异步钩子
    and 清理检查点
        W->>P: 回滚活动尝试并关闭
        P-->>W: 清理结果
    end
    W->>W: 关闭执行器，使张量失效并封锁协议
    W-->>C: 共享结果或汇总异常
```

同步 `on_shutdown()` 直接在工作进程事件循环调用；耗时清理应使用异步钩子并自行分派阻塞工作。实例钩子与用户调用排空并发执行，不保证钩子开始前所有线程调用已经结束。拥有者须协调仍在进行的资源访问；取消协程等待也不能终止已运行的 Python 线程。强制结束进程不保证执行钩子。

## 异步执行与协同调度架构

在 Fluxway 中，算子的并发执行由三个正交的策略维度共同决定：**异步并发策略 (`AsyncPolicy`)**、**队列调度策略 (`SchedulePolicy`)** 与 **状态互斥策略 (`StatePolicy`)**。三者彼此解耦，由框架编译引擎统一组装为高性能、内存安全的运行时控制块。

```mermaid
flowchart TD
    subgraph Spec["算子策略声明 (Operator Policy Declaration)"]
        AP["AsyncPolicy<br/>(滑动窗口与在飞步数)"]
        SP["SchedulePolicy<br/>(阶段顺序与队列优先级)"]
        ST["StatePolicy<br/>(实例锁与线程互斥)"]
    end

    AP -->|编译为| CAP["CompiledAsyncPolicy<br/>(is_pipelined, max_staleness)"]
    SP -->|编译为| PG["PhaseGate 门禁 & 队列排序器"]
    ST -->|绑定至| LK["状态资源锁 / 线程安全调度"]

    CAP & PG & LK --> RUNTIME["SPMDWorker 协同执行引擎"]
```

---

### 1. 异步执行策略 (`AsyncPolicy`)

`AsyncPolicy` 定义算子在步数（Step / Microbatch）维度的向前推进能力与重叠窗口，提供三种平级且正交的原生并发执行模式：

#### `AsyncPolicy.sync`（单算子单步同步）

* **核心语义**：单算子单步执行（`depth=1`）。该算子的下一步在当前步的输入准备、执行与提交全部完成之前不会启动。如需全图跨算子与跨 SPMD 的严格单步串行，请使用 `GraphExecutionMode.STRICT_SYNC`（见下文）。
* **适用场景**：单算子串行调试、强屏障阶段或不可重叠的有状态更新。

```mermaid
gantt
    title AsyncPolicy.sync (depth=1) 执行甘特图
    dateFormat X
    axisFormat %s
    section Worker 计算
    Step 0 执行 :active, 0, 10
    Step 1 执行 :active, 10, 20
    section Ingress 输入准备
    Step 0 准备 :0, 3
    Step 1 准备 :10, 13
```

```mermaid
sequenceDiagram
    participant Ingress as 输入通道 (Input Ingress)
    participant Worker as 工作计算 (Compute Worker)
    participant Sink as 输出提交通道 (Commit Sink)

    Ingress->>Worker: Step 0 输入准备就绪
    Worker->>Sink: Step 0 执行计算并提交
    Ingress->>Worker: Step 1 输入准备就绪 (必须等待 Step 0 完成提交)
    Worker->>Sink: Step 1 执行计算并提交
```

#### `AsyncPolicy.pipelined`（滑动窗口流水线）

* **核心语义**：滑动窗口异步流水线。允许算子同时在飞（in-flight）最多 $K$ 个微批次或步数。框架自动重叠上游预取（Prefetching）、输入准备（Input Prepare）与工作线程执行，消除 IO 与网络等待气泡；在飞步数达到 $K$ 时天然触发背压限流。
* **适用场景**：数据读取、特征物化变换、深度学习前向/反向计算、标准流水线并行。

```mermaid
gantt
    title AsyncPolicy.pipelined (depth=2) 执行甘特图
    dateFormat X
    axisFormat %s
    section Worker 计算
    Step 0 执行 :active, 3, 10
    Step 1 执行 :active, 10, 17
    Step 2 执行 :active, 17, 24
    section Ingress 输入预取
    Step 0 准备 :0, 3
    Step 1 预取 (并发重叠) :3, 6
    Step 2 预取 (并发重叠) :10, 13
    Step 3 预取 (并发重叠) :17, 20
```

```mermaid
sequenceDiagram
    participant Ingress as 输入通道 (Input Ingress)
    participant Worker as 工作计算 (Compute Worker)
    participant Sink as 输出提交通道 (Commit Sink)

    Ingress->>Worker: Step 0 输入准备就绪
    par 计算与预取重叠
        Worker->>Sink: Step 0 执行计算
    and
        Ingress->>Worker: Step 1 输入提前就绪 (Prefetch)
    end
    Worker->>Sink: Step 1 执行计算 (零气泡接力)
```

#### `AsyncPolicy.bounded_stale`（有界陈旧度并行 / SSP）

* **核心语义**：有界陈旧度参数并行（Stale Synchronous Parallelism, SSP）。允许算子在本地使用落后至多 $M$ 步的陈旧参数（Stale Parameters）高速迭代；当滞后步数达到 $M$ 时，框架触发强制屏障同步（Staleness Fence Barrier）挂起算子，等待全局参数同步对齐。
* **适用场景**：大规模推荐系统 Embedding 异步查表更新、参数服务器（Parameter Server）架构、容忍轻微滞后的分布式 SGD。

```mermaid
gantt
    title AsyncPolicy.bounded_stale (depth=2, max_staleness=2) 执行甘特图
    dateFormat X
    axisFormat %s
    section Worker 计算
    Step 0 (使用参数 W0) :active, 0, 6
    Step 1 (使用参数 W0) :active, 6, 12
    Step 2 (使用参数 W0) :active, 12, 18
    Staleness 超限屏障挂起 :crit, 18, 24
    Step 3 (使用参数 W1) :active, 24, 30
    section 参数同步
    W0 到 W1 异步网络传输 :0, 24
```

```mermaid
sequenceDiagram
    participant Worker as 工作计算 (Compute Worker)
    participant Param as 全局参数同步 (Param Sync)

    Worker->>Worker: Step 0 计算 (使用参数 W0)
    Worker->>Worker: Step 1 计算 (允许使用滞后参数 W0)
    Worker->>Worker: Step 2 计算 (达到滞后上限 M=2)
    Note over Worker,Param: 触发 Staleness Fence 强同步屏障，挂起等待参数对齐
    Param-->>Worker: W1 全局参数同步就绪
    Worker->>Worker: Step 3 计算 (恢复最新参数 W1)
```

#### 选型决策树

```mermaid
flowchart TD
    Start{"算子需要何种并发执行语义？"}
    Start -->|单算子串行执行| Sync["AsyncPolicy.sync()<br/>(depth=1，单算子串行)"]
    Start -->|常规数据流 / 滑动窗口流水 / 多微批次计算| Pipe["AsyncPolicy.pipelined(depth=K)<br/>(滑动窗口重叠，有界背压)"]
    Start -->|参数服务器 / 异步 SGD / 容忍参数滞后| Stale["AsyncPolicy.bounded_stale(depth=K, max_staleness=M)<br/>(SSP 模式，陈旧度超限自动对齐)"]
```

---

### 2. 状态访问策略 (`StatePolicy`)

同一实例可以混用默认锁和命名锁。省略 `state` 等同于 `StatePolicy.exclusive()`，
适用于 `sync()`、`pipelined()` 和 `bounded_stale()`。默认锁独占整个实例，
与该实例上所有使用默认锁或命名锁的算子互斥。

需要并发时，只给相关算子声明各自访问的全部资源。例如，更新算子使用
`StatePolicy.exclusive("cache", "model")`，预取算子使用 `StatePolicy.exclusive("queue")`。
两者在通道和依赖允许时可以并发。使用默认锁的检查点算子会等两者都结束后再执行，
执行期间两者也都要等待。使用命名锁的算子只要有一个共同资源就会互斥。
`StatePolicy` 会自动去重并排序资源名。

在 `operator_context` 中直接调用时，同一任务的嵌套调用可复用外层已持有的锁。
外层持有默认锁时，内层可以访问该实例上的任意命名资源。若嵌套调用需要等待其他
任务释放资源（包括从命名锁升级为默认锁时），会抛出 `RuntimeError`，避免死锁。
事件循环中的同步调用如果可能等待锁，请使用 `await asyncio.to_thread(Model.update, ...)`。

只有无状态或内部已保证线程安全的算子才适合显式声明 `StatePolicy.thread_safe()`。
这类调用跳过所有状态锁，即使默认锁已被占用也能运行。原先依赖
`bounded_stale()` 隐式无锁行为的算子，请先确认线程安全，再显式指定此策略。

---

### 3. 队列调度策略 (`SchedulePolicy`)

以下决策树与速查表概括了四种队列调度策略的适用场景：

```mermaid
flowchart TD
    Q1{"同一 SPMD 内是否包含多个修改共享状态的连续阶段？\n(如 Forward -> Backward -> Update)"}
    Q1 -- "否 (Reader、ETL、无状态变换、单算子训练)" --> R1["使用默认 FIFO\n自动分配规范通道 + 协同优先级"]
    Q1 -- "是 (同一实例包含多阶段更新)" --> Q2{"阶段间是否有跨步非对称重叠需求？"}
    Q2 -- "否 (标准的步内串行阶段)" --> R2["SchedulePolicy.phase_order\n步进门控防止跨步脏读"]
    Q2 -- "是 (细粒度重叠优化)" --> R3["SchedulePolicy.phase_graph\n显式定义跨步因果依赖图"]
    
    Q3{"是否需要防掉队者 / 滞后提权？"} -->|是| R4["SchedulePolicy.deadline_boost\n滞后超限时提升队列优先级"]
```

#### 策略速查表

| 策略类型 | 适用场景 | 框架行为 | 核心代码范式 |
| :--- | :--- | :--- | :--- |
| **`fifo` (默认)** | 数据读取、特征变换、无状态前向、单算子训练。 | 自动归入 `io`/`compute` 规范通道并配齐协同优先级 `("compute", "io")`，优先消费就绪数据。 | `@operator("read", async_policy=AsyncPolicy.pipelined(depth=4))` *(无需显式指定 schedule)* |
| **`phase_order`** | 同一实例内包含 `fwd`/`bwd`/`opt` 等多阶段更新，防止下一步读取未完成更新的权重。 | 编译 `PhaseGate` 门控，在 Step $S$ 尾阶段完成前阻止 Step $S+1$ 进入执行队列。 | `SchedulePolicy.phase_order(phase="fwd", phase_order=("fwd", "bwd", "opt"))` |
| **`phase_graph`** | 允许 Step $S+1$ 的部分阶段与 Step $S$ 更新重叠，而核心阶段仍需等待。 | 通过 `(before, after, step_delta)` 显式声明细粒度跨步因果依赖图。 | `SchedulePolicy.phase_graph(phase="fwd", phase_order=..., dependencies=(("opt", "fwd", 1),))` |
| **`deadline_boost`** | 防掉队者 / 周期性刷新：默认低优先级让出资源，滞后超限时临时提权。 | 监控调度滞后，超限时将优先级提升至 `boost_priority`。 | `SchedulePolicy.deadline_boost(base_priority=0, boost_priority=100)` |

---

### 4. 正交组合范式

将 `AsyncPolicy`（推进深度与窗口）与 `SchedulePolicy`（因果依赖与顺序）正交组合：

#### 范式 A：流式数据预取与背压流水（Streaming Ingestion & Backpressure）

适用于纯数据加载、特征变换与无状态前向。无需声明阶段门禁，直接由 `pipelined` 与默认 `FIFO` 协同工作，提供天然的内存有界反压：

```python
# 最简流式数据处理：上游预取与当前步计算自动重叠，在飞步数达到 4 时自动反压限流
@operator("process", async_policy=AsyncPolicy.pipelined(depth=4))
def process(self, batch: Batch) -> Tensor:
    return self.transform(batch)
```

#### 范式 B：多阶段流水线并行（Cross-Phase Pipeline Parallelism / 1F1B）

适用于现代大模型与分布式深度学习流水线并行。由 `AsyncPolicy.pipelined(depth=K)` 驱动 $K$ 个微批次（Microbatch）同时在流水线中流动，并由 `SchedulePolicy.phase_order` 提供前向（Forward）与反向（Backward）阶段的因果门禁：

```mermaid
sequenceDiagram
    participant Driver as 驱动层 / 数据输入
    participant Gate as PhaseGate (阶段门禁)
    participant FWD as Forward 阶段算子 (fwd)
    participant BWD as Backward 阶段算子 (bwd)

    Driver->>Gate: Microbatch 0 输入
    Gate->>FWD: 准入执行 Step 0 Forward
    FWD-->>Gate: Step 0 Forward 完成
    Gate->>BWD: 准入执行 Step 0 Backward
    par 流水线重叠推进 (1F1B)
        Driver->>Gate: Microbatch 1 输入
        Gate->>FWD: 准入执行 Step 1 Forward
    and
        BWD-->>Gate: Step 0 Backward 完成
    end
```

```python
class PipelineParallelStage:
    """标准 1F1B 流水线并行阶段算子组"""

    @operator(
        "fwd_stage",
        async_policy=AsyncPolicy.pipelined(
            depth=4,  # 在飞微批次深度
            schedule=SchedulePolicy.phase_order(phase="fwd", phase_order=("fwd", "bwd")),
            state=StatePolicy.exclusive(),
        ),
    )
    def fwd_stage(self, microbatch: Tensor) -> Tensor:
        return self.forward_compute(microbatch)

    @operator(
        "bwd_stage",
        async_policy=AsyncPolicy.pipelined(
            depth=4,
            schedule=SchedulePolicy.phase_order(phase="bwd", phase_order=("fwd", "bwd")),
            state=StatePolicy.exclusive(),
        ),
    )
    def bwd_stage(self, grad_output: Tensor) -> Tensor:
        return self.backward_compute(grad_output)
```

#### 范式 C：多阶段步内屏障隔离（Barrier-Isolated Multi-Phase Training）

适用于单 Actor 内包含核心计算与参数更新的多阶段任务，通过 `depth=1` 结合 `phase_order` 门禁，物理阻止下一步读到未更新完成的脏权重：

```python
@operator(
    "train_core",
    async_policy=AsyncPolicy.pipelined(
        depth=1,
        schedule=SchedulePolicy.phase_order(phase="train", phase_order=("train", "update")),
    ),
)
def train_core(self, batch: Batch) -> Gradients:
    return self.backward(batch)

@operator(
    "update",
    async_policy=AsyncPolicy.pipelined(
        depth=1,
        schedule=SchedulePolicy.phase_order(phase="update", phase_order=("train", "update")),
    ),
)
def update(self, grads: Gradients) -> None:
    self.optimizer_step(grads)
```

## 初始化错误

类调用 `jax.distributed.initialize` 却缺少标记时，会被拒绝并报
`Fluxway Worker Process Error`。应使用装饰器，不要直接设置内部字段
`__fluxway_process_affine__`。该标记不会安装 JAX、创建分布式协调器或修正不一致的工作进程拓扑。

## 标准执行通道与协同调度

在分布式与高性能计算中，算子通常具有不同的计算与 IO 特征。若将所有算子混入单一无序队列，或为每个函数动态分裂出无界线程池，会导致线程上下文切换过载与内存反压失效。

Fluxway 在编译计算图时，基于算子元数据自动进行粗粒度的**标准通道（Canonical Lanes）归类与协同调度规划**：

```mermaid
flowchart TD
    subgraph SPMDWorker["SPMD 工作进程 (Worker Actor)"]
        direction TB
        subgraph EventLoop["AsyncIO 主事件循环 (COROUTINE_ASYNC)"]
            CoroutineOp["async def 算子\n(调度、网络、等待 IPC、数据面流转)"]
            Heartbeat["节点心跳 & 集群协调"]
        end

        subgraph WorkerProcessRuntime["WorkerProcessCallRuntime (工作进程有界通道)"]
            ComputeLane["'compute' 通道\n(同步普通计算算子、矩阵运算、特征提取)"]
            IOLane["'io' 通道\n(BaseReader 来源读取、is_source=True 算子、磁盘拉取)"]
        end

        subgraph PriorityQueue["Min-Heap 协同调度优先队列"]
            ComputeHigher["compute 算子 (优先级更高: 1)"]
            IOLower["io 算子 (优先级更低: 0)"]
            ComputeHigher -->|优先消费就绪数据| IOLower
        end
    end

    EventLoop -. "保持事件循环响应" .-> Heartbeat
    PriorityQueue --> ComputeLane
    PriorityQueue --> IOLane
```

### 1. 标准通道自动规划规则

在 `Builder.build` 编译图阶段，框架根据算子的静态元数据解析执行特征（Execution Trait）并推导标准通道（实现位于 `fluxway.common.graph.canonical_lanes`）：

* **I/O 来源算子（`is_io_operator`）**：标记为 `is_source=True`、声明了 `source` 描述符或所属类继承自 `BaseReader` 的同步算子默认归入 `"io"` 通道（执行特征为 `OperatorExecutionTrait.SYNC_COMPUTE`）。
* **`OperatorExecutionTrait.SYNC_COMPUTE`（非 I/O）**：普通同步 `def` 算子默认归入 `"compute"` 通道，在有界工作线程池中执行，C 扩展释放 GIL 时不阻塞主事件循环。
* **`OperatorExecutionTrait.ASYNC_COROUTINE`**：`async def` 协程算子不分配线程通道（`lane=None`），直接在 asyncio 主事件循环上执行。

```mermaid
flowchart TD
    Op["@operator 算子定义"] --> Resolve["resolve_operator_execution_trait()"]
    Resolve --> Trait{"OperatorExecutionTrait"}
    Trait -->|SYNC_COMPUTE| IOCheck{"is_io_operator()"}
    IOCheck -->|True| IOLane["标准 'io' 通道"]
    IOCheck -->|False| CompLane["标准 'compute' 通道"]
    Trait -->|ASYNC_COROUTINE| Loop["Asyncio 主事件循环 (lane=None)"]

    IOLane --> Sched["compute_lane_priority(policy, lane)"]
    CompLane --> Sched
    Sched --> PriQueue["协同优先级调度队列"]
```

辅助函数 `compute_lane_priority(policy, lane)` 统一依据 `SchedulePolicy.lane_priorities` 或 `SchedulePolicy.lane_ordering` 计算调度优先级分值。

以下独立示例展示了静态特征解析、标准通道推导与优先级计算：

```python
from fluxway.common.graph.canonical_lanes import (
    compute_lane_priority,
    infer_canonical_lane,
    is_io_operator,
    resolve_operator_execution_trait,
)
from fluxway.common.graph.decorators import get_spmd_config, operator, spmd
from fluxway.common.graph.policy import SchedulePolicy
from fluxway.common.graph.spec import OperatorExecutionTrait
from fluxway.resources import ResourceProfile


@spmd(resource_profile=ResourceProfile(base={"CPU": 1}))
class PipelineModel:
    @operator(name="read_batch", is_source=True)
    def read_batch(self) -> dict:
        return {"x": 1}

    @operator(name="sync_compute")
    def sync_compute(self, x: int) -> int:
        return x * 2

    @operator(name="async_coord")
    async def async_coord(self, x: int) -> int:
        return x + 1


config = get_spmd_config(PipelineModel)
read_spec = config.operator_specs["read_batch"]
compute_spec = config.operator_specs["sync_compute"]
async_spec = config.operator_specs["async_coord"]

assert resolve_operator_execution_trait(read_spec, PipelineModel) == OperatorExecutionTrait.SYNC_COMPUTE
assert is_io_operator(read_spec, PipelineModel)
assert infer_canonical_lane(read_spec, PipelineModel) == "io"

assert resolve_operator_execution_trait(compute_spec, PipelineModel) == OperatorExecutionTrait.SYNC_COMPUTE
assert infer_canonical_lane(compute_spec, PipelineModel) == "compute"

assert resolve_operator_execution_trait(async_spec, PipelineModel) == OperatorExecutionTrait.ASYNC_COROUTINE
assert infer_canonical_lane(async_spec, PipelineModel) is None

policy = SchedulePolicy.fifo(lane="compute", lane_order=("compute", "io"))
assert compute_lane_priority(policy, "compute") == 1
assert compute_lane_priority(policy, "io") == 0
```

### 2. 自动协同优先级与背压

当框架在图中同时识别到 `compute` 通道与 `io` 通道时，会自动为未显式指定排序的算子注入标准协同优先级：
```python
lane_order = ("compute", "io")
```
在 Worker 调度优先队列中，`compute` 通道算子获得更高的调度权重（`priority(compute) > priority(io)`），确保已就绪批次被下游优先消费，抑制无界预取并形成生产-消费背压。

### 3. 显式定制

默认规则适用于常见流水线；有定制需求时可在 `SchedulePolicy` 中显式指定通道或顺序，框架不会覆盖显式配置：

```python
# 示例：显式定制算子通道与优先级
@operator(
    "custom_transform",
    async_policy=AsyncPolicy.pipelined(
        depth=2,
        schedule=SchedulePolicy.fifo(
            lane="custom_lane",
            lane_order=("custom_lane", "io"),
        ),
    ),
)
def custom_transform(self, batch: UserBatch) -> NodeOutput:
    ...
```

## 检查点扩展边界

算子不实现检查点钩子。通过 SPMD 的 `checkpoint_components` 注册
`CheckpointComponentRegistration`。
`SAVE` 组件处理 `prepare_save`、`save`、`finish_save`、`commit_save` 和
`publish_save`；`rollback_save` 处理失败事务。`RESTORE` 组件处理 `restore`。
对象持有和清理预留属于 `OBJECT_LIFECYCLE`，物理删除属于 `OBJECT_CLEANUP`。
控制侧通过 `abort_save` 丢弃未完成的保存尝试，在全局提交成功后调用 `acknowledge_save`。

控制器负责事务顺序和清单发布。组件负责物理 URI、暂存布局、版本和保留操作。
保存方法接收 `SaveSession`，`commit_save` 接收包含全部工作进程结果的
`CommitSaveSession`。`restore` 接收 `RestoreSession`，其中包含保存时和目标拓扑以及组件发布结果。
用 `session.checkpoint_object_ref` 描述由组件管理的对象，再用
`session.component_checkpoint` 发布这些引用。
工作进程的 `save` 返回 `WorkerSaveResult`，`commit_save` 返回
`CheckpointComponentPublication`。变更保存状态的会话携带 `CheckpointCommitPermit`；
协调器换代后，旧许可会被拒绝。注册示例与完整能力约定见[检查点组件](checkpoint_zh.md)。

## 图编译期跨通道互斥锁与队头阻塞（HOL）诊断

图编译阶段（`Builder.build`、`FunctionalGraph.build` 或 `compile_graph`），
Fluxway 会对每个 SPMD 执行静态检查，将结构化的 `GraphCompileDiagnostic` 记录（字段：
`code`、`spmd_id`、`operators`、`lock_key`、`message`、`warning_cls`）写入
`CompiledGraph.diagnostics`，并发出 `FluxwayGraphWarning` 子类警告（均从顶层
`fluxway` 导出）：

- `CrossLaneExclusiveLockWarning`（`code="cross_lane_exclusive_lock"`）：同一
  SPMD 内分配到不同线程通道（例如默认 `"io"` 与 `"compute"`）的同步算子共享同一把
  `StatePolicy.exclusive(...)` 锁导致串行化时触发。建议拆分为独立资源锁（如
  `StatePolicy.exclusive("reader")` 与 `StatePolicy.exclusive("model")`）或声明
  `StatePolicy.thread_safe()`。
- `PhaseGraphHOLBlockingWarning`（`code="phase_graph_hol_blocking"`）：
  `phase_graph` 中存在 `delta >= 2` 的 `(before_phase, after_phase, delta)` 边，
  且较高优先级算子与较低优先级算子共用同一把 `StatePolicy.exclusive(...)` 锁时触发，
  提示潜在队头阻塞（HOL）风险。建议拆分资源锁、使用 `StatePolicy.thread_safe()` 或将
  `delta` 收紧至 `<= 1`。

在 `GraphExecutionMode.STRICT_SYNC` 模式下跳过静态诊断（`CompiledGraph.diagnostics == ()`）。

## `AsyncPolicy.sync()` 与 `GraphExecutionMode.STRICT_SYNC`

`AsyncPolicy.sync()` 仅将**单个算子**限制为 `depth=1`（该算子同时最多执行 1 步）。
若未配置跨算子阶段门控或流控信用窗口，同一 SPMD 的不同算子（例如 `read(t+1)` 与
`compute(t)`）或下游 SPMD 仍可跨步重叠执行。

若需要全图严格单步串行执行（用于调试或串行基线），可在 `Builder.build(...)`、
`FunctionalGraph.build(...)` 或 `compile_graph(...)` 中传入
`execution_mode=fw.GraphExecutionMode.STRICT_SYNC`（默认
`GraphExecutionMode.PIPELINED`）：

- 将所有算子统一转换为 `AsyncPolicy.sync()`（保留状态锁与通道配置）。
- 对多算子 SPMD，按全局拓扑序自动注入同一步串行边 `(a, b, 0)` 及跨步回绕门控边
  `(last_op, first_op, 1)`。
- 以所有 SPMD 末算子的最小完成步数为全局水位门控各 SPMD 首算子，确保第 `t`
  步全部算子完成后第 `t+1` 步才启动。

`STRICT_SYNC` 会拒绝 `PeriodicBarrierConfig(n > 1)`、同一步依赖环、
`AsyncStepConfig` 中各 SPMD 不一致的 `max_steps`，以及 SPMD 缺失或步数不一致的检查点恢复。

## 工作进程环境变量注入（`WorkerEnvMode`）

`@spmd`、`@spmd_source`、`bind_spmd`、`Builder.add_node(...)` 与
`Builder.add_reader(...)` 均支持 `worker_env_mode`（接收 `fw.WorkerEnvMode` 或字符串
`"fluxway_only"`、`"torch_compat"`、`"none"`，默认 `WorkerEnvMode.FLUXWAY_ONLY`）。
当放置拓扑在启动前已确定时，rank 与拓扑变量会先通过 Ray `runtime_env["env_vars"]`
注入，并在 `SPMDWorker.setup_and_start` 实例化用户算子类之前再次补齐（工作进程关闭时还原）：

- `WorkerEnvMode.FLUXWAY_ONLY`（`"fluxway_only"`，默认）：注入 `FLUXWAY_SPMD_ID`、
  `FLUXWAY_RANK`、`FLUXWAY_WORLD_SIZE`、`FLUXWAY_LOCAL_RANK`、
  `FLUXWAY_LOCAL_WORLD_SIZE`、`FLUXWAY_NODE_RANK` 与 `FLUXWAY_NUM_NODES`；在
  `setup_and_start` 解析 `rank0_address` 后同时注入 `FLUXWAY_RANK0_ADDRESS`。
- `WorkerEnvMode.TORCH_COMPAT`（`"torch_compat"`）：在全部 `FLUXWAY_*` 变量基础上，
  额外注入 PyTorch / Triton / NCCL 标准变量 `RANK`、`WORLD_SIZE`、`LOCAL_RANK`、
  `LOCAL_WORLD_SIZE`、`GROUP_RANK`（`node_rank`）与 `ROLE_RANK`（`rank`）；在
  `setup_and_start` 解析 `rank0_address` 后同时注入 `MASTER_ADDR` 与 `MASTER_PORT`。
- `WorkerEnvMode.NONE`（`"none"`）：禁用自动环境变量注入。

节点 `runtime_env["env_vars"]` 中由用户显式指定的键值始终优先。
