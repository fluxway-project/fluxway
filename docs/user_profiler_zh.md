# 用户性能分析

[英文版](user_profiler.md)

Fluxway 会将整个算子调用记录为 `user_callable.execute`。
对内部较小的耗时区域使用 `profiler.scope()`，对特定时间点的瞬时事件使用 `profiler.event()`。
不需要再给整个算子增加分析装饰器。

![Perfetto 时间轴对比 Fluxway 不同 rank 的 lookup 耗时与下游等待](pictures/profiler_timeline.png)

在同一时间轴上对比不同 rank，可以从生产者追踪延迟如何传递到消费者。
这个[文档示例](pictures/README.md)中，embedding rank 1 在 step 1 的 lookup 更长，
对应 trainer 的信箱等待（Mailbox wait）也随之延长。调用、传输、信箱和调度使用独立轨道，
便于区分实际工作与等待。图中时间为示意数据。

## 添加作用域与标记

下面的辅助函数可以在算子内部调用，并提供了本地检查所需的输入。
直接调用只验证计算结果；只有 Fluxway 在启用分析的情况下调用算子时，才会记录事件。

```python
import fluxway as fw


def lookup(ids: list[int], table: dict[int, float]) -> list[float]:
    attrs = {}
    if fw.profiler.enabled():
        attrs["ids_preview"] = ",".join(str(value) for value in ids[:8])

    with fw.profiler.scope("embedding_lookup", table="item", count=len(ids), **attrs):
        values = [table[item_id] for item_id in ids]

    fw.profiler.event("lookup_complete", result_count=len(values))
    return values


assert lookup([2, 1], {1: 0.5, 2: 1.5}) == [1.5, 0.5]
assert not fw.profiler.enabled()
```

作用域显示为名叫 `user.embedding_lookup` 的持续时间切片，
事件显示为名叫 `user.lookup_complete` 的即时标记。
`enabled()` 只有在活动的 Fluxway 用户调用内才为真。
生成开销较大的属性前先检查它，示例中的输入预览就是这种用法。

名称必须是非空字符串，不能含控制字符，也不要自行添加 `user.` 前缀。
属性值只能是 `str`、`int`、`float`、`bool` 或 `None`；记录启用时，复杂对象会触发 `TypeError`。
`op_id`、`step`、`rank`、`execution_mode` 和 `attrs_id` 是保留属性名。
分析未启用时，作用域和事件不执行记录，也不校验、驻留或序列化属性。
大型张量和结构化数据应写入应用日志。

### 异步操作与发射耗时采集

当用户自定义算子或函数包含异步操作时，`fw.profiler.scope` 和 `fw.profiler.async_scope` 同时支持同步与异步上下文管理器（`with` 与 `async with`）。

针对具有同步阻塞发射（例如向队列派发任务或发射 GPU Kernel）并在异步回调后完成的操作，可以调用 `op.launched()` 显式区分发射耗时与实际完成耗时：

```python
async def async_lookup(ids: list[int]):
    async with fw.profiler.async_scope("async_embedding_lookup") as op:
        # 1. 同步阻塞发射阶段
        future = launch_request(ids)
        op.launched()  # 记录 user.async_embedding_lookup.launch 的短耗时

        # 2. 异步回调等待阶段
        values = await future
    # 代码块退出时自动记录完整的 user.async_embedding_lookup 真耗时
    return values
```

基于回调形式的异步操作：

```python
op = fw.profiler.start_async_operation("callback_lookup")
future = launch_request(ids)
op.launched()
future.add_done_callback(lambda _: op.complete())
```

在算子层面，`user_callable.execute` 记录整个调用，`user_callable.function_run`
记录函数体耗时；`async def` 算子的等待也计入函数体。仅创建 coroutine 对象并未发射操作；
需要区分真实发射阶段时，在自定义作用域内显式调用 `op.launched()`。

## 为作业启用采集

安装导出依赖：

```bash
python -m pip install "fluxway[profiler]"
```

下面的函数需要已初始化的 Ray 集群、包含有限数据源的完整计算图及其放置策略。
轨迹目录需要由控制器和调用方共享，才能在函数最后检查同一个文件。
所有节点必须满足项目的依赖和时钟同步要求。该函数会启动作业，不是本地记录示例。

```python
from pathlib import Path

from fluxway import Graph, PlacementRecipe, start
from fluxway.profiler import ProfilerConfig, ProfilerLevel


async def profile_job(
    graph: Graph,
    recipe: PlacementRecipe,
    trace_directory: str | Path,
    run_id: str,
    *,
    level: ProfilerLevel = ProfilerLevel.STANDARD,
    skip_initial_steps: int = 0,
    step_interval: int = 1,
    target_steps: tuple[int, ...] | None = None,
    max_steps: int | None = None,
    steady_state_only: bool = False,
) -> Path:
    config = ProfilerConfig(
        trace_dir=str(trace_directory),
        run_id=run_id,
        level=level,
        skip_initial_steps=skip_initial_steps,
        step_interval=step_interval,
        target_steps=target_steps,
        max_steps=max_steps,
        steady_state_only=steady_state_only,
    )
    execution = await start(graph, placement_recipe=recipe, profiler_config=config)
    try:
        await execution.wait()
    finally:
        await execution.cancel()
    assert config.output_path.is_file()
    return config.output_path
```

Profiler 采集分为四个等级：

- `summary`：顶层生命周期、prepare、local-plan、算子、检查点和高层 transport 计时。
- `standard`（默认）：增加用户自定义作用域/事件、callable 线程执行（`worker_process_call.thread_run`）和状态锁区间（`state_lock.wait`、`state_lock.hold`）。
- `detailed`：增加 runtime queue/future、delivery 和 mailbox deposit 内部事件。
- `debug`：增加 scheduler、heartbeat、FSM 以及准入决策（admission decision）。

未启用的等级在事件注册和缓冲区写入前过滤。Heartbeat 诊断通过
`ProfilerDiagnostic.HEARTBEAT` 单独开启。

控制器在完成阶段收集工作进程的快照并写出轨迹。
默认输出为 `trace_directory/run_id/trace.pftrace`；可以用 `output_file` 指定其他位置。
用 [Perfetto](https://ui.perfetto.dev/) 打开该文件。
没有共享存储时，应从控制器所在机器取回文件，不能检查调用方本地的同名路径。

步数采集控制参数包括：
- `skip_initial_steps`：跳过最初若干执行步（如 warmup 预热阶段）。
- `step_interval`：控制采集步数间隔（例如 `step_interval=2` 每隔 2 步采集一次）。
- `target_steps`：显式指定仅采集列表或集合中的具体步数。
- `max_steps`：控制最大采集步数上限，累计达到该步数后自动停止采样。

`steady_state_only` 只保留稳定执行区间内的记录。
若过滤移除了全部记录，导出将抛出异常。
采集使用固定大小的进程缓冲区，由 `buffer_bytes_per_process` 配置。
默认启用严格的耗尽检查，容量不足时抛出 `ProfilerBufferExhausted`。
时钟不确定度超过配置上限也会使采集失败，避免输出误导性的耗时。

```mermaid
sequenceDiagram
    participant A as 应用
    participant C as 控制器完成清理
    participant D as 协调器组
    participant W as 工作进程记录器
    participant F as 轨迹文件
    Note over C,W: 执行期间在各进程固定缓冲区记录事件
    A->>C: await execution.wait()
    C->>C: 进入 COMPLETING，停止检查点并关闭协调器
    C->>D: 并发请求性能快照
    D->>W: 并发捕获各 Rank 记录与时钟映射
    W-->>D: ProfilerSnapshot
    D-->>C: 全部 SPMD 快照
    C->>D: 回收各 Actor 并释放资源
    D-->>C: 回收完成
    C->>C: 关闭来源规划器，合并控制器记录并解析符号
    C->>F: 应用过滤并写出 Perfetto 文件
    F-->>C: 文件写出完成
    C->>C: 通知最终结果，发布终态
    C-->>A: wait() 成功返回
```

图示正常完成的自动导出路径。默认情况下取消与失败清理不导出轨迹；如需在失败或取消时尽力导出，请启用 `export_on_failure=True`（见下文）。采集、回收或写出异常会使完成结果失败。记录区间含 CPU 排队与调用事实，设备实际完成时间仍需相应后端事件证明。

## 阅读轨迹

工作进程轨道使用以下层级：

```text
SPMDs/<spmd_id>/rank:<rank>/<subsystem>/<leaf>/lane:<lane>
Controller/<subsystem>/<leaf>
```

`SPMDs` 和 `Controller` 是两个顶层所有者。
展开某个 Rank 即可查看计算、传输、信箱和调度活动。
末尾的 `lane:<lane>` 将同一叶节点上重叠的切片分到不同泳道（Lane），同时保留原始持续时间。
泳道分配是确定性的，数量等于该叶节点最大并发度所需的最少值，不会为每一步新建轨道（Track）。

调度活动按职责分到 `scheduler/task`、`scheduler/queue`、`scheduler/step`
和 `scheduler/loop`。状态锁等待与持有区间位于 `compute/state_lock`（锁发生竞争时记录
`state_lock.wait`，每次持锁记录 `state_lock.hold`）。检查点组件操作位于
`checkpoint/storage`，快照协调位于 `checkpoint/hook`。

自定义作用域和标记位于 `compute/user_custom/<execution_mode>`。
其中的 `execution_mode` 表示运行时调用模式，末尾的泳道编号用于区分重叠切片。
每条记录关联外围调用的 `op_id`、`step`、`rank` 和 `execution_mode`。
用户属性显示为可读的调试注解，内部的 `attrs_id` 不显示。

![Perfetto 中选中的 user.embedding_lookup 作用域及其算子、执行步、rank 和应用属性](pictures/profiler_scope.png)

选中自定义作用域，即可将耗时关联到 `op_id`、`step`、`rank`，以及 `table`、`count`
等应用属性。应用细节与运行时活动放在一起，便于判断调用何时执行、时间花在哪里。
该示例与[计算图配图](graph_visualization_zh.md)使用同一份编译图。

## 将事件对应到编译后的计算图

外围的 `user_callable.execute` 切片携带 `graph_id`、`spmd_id` 和 `op_id`，
可据此在 [Model Explorer](graph_visualization_zh.md) 中定位算子。
导出的 `operator.function` 注解显示函数名。
执行步和调用模式属于运行时事实，不属于编译后的计算图字段。

`CompiledGraph` 保存算子函数、已声明的数据端口、控制端口、静态端口名称、签名，
以及显式的参数到字段路径。trace 只重复函数名以方便阅读；静态端口和参数细节在 Model Explorer 中查看。
`transfer_code` 标识从源端口到目标端口的一次传输，`logical_tensor_id` 标识生产者输出。
同一个输出可以供给多个目标端口：它们共享逻辑张量标识，但具有各自的传输编码。

记录器在热路径上保存定宽整数记录，图名称在导出时通过冻结的符号投影统一解析。
显式的算子、传输或张量标识必须能解析，否则抛出 `MissingGraphTraceSymbol`。
`execution.phase` 等生命周期事件可以不携带算子标识，按非算子元数据处理。
控制器使用独立的记录入口，但共用同一记录格式和导出流程。

Trace 消费端使用 `graph_id`、`spmd_id` 和 `op_id` 关联编译图，以查询函数签名、端口
和参数路径。切片属性记录在 `TYPE_SLICE_BEGIN` 包中，按 `track_uuid` 匹配无名称和
属性的 `TYPE_SLICE_END` 结束包。

## 失败与取消时导出轨迹（`export_on_failure`）

默认仅在正常 `COMPLETED` 结束时导出 `.pftrace`。如需排查死锁、超时或终止前的卡顿，
可在 `ProfilerConfig` 中开启 `export_on_failure=True`：

```python
from fluxway.profiler import ProfilerConfig

config = ProfilerConfig(
    trace_dir="/tmp/traces",
    run_id="debug_run",
    export_on_failure=True,
    failure_export_timeout_s=10.0,  # 默认值
)
```

进入 `FAILING` 或 `CANCELLING` 清理流程时，控制器会在
`failure_export_timeout_s`（默认 `10.0` 秒）超时上限内对存活的 Coordinator/Worker
执行尽力快照采集与导出；采集期间跳过工作进程出站排空等待和 `steady_state_only`
过滤，若无可用记录则仅记录告警并跳过写出。导出异常不会阻塞清理，也不会掩盖原始
`ExecutionFailure`。活动区间在进入时即写入记录，因此快照时刻仍在运行或阻塞的操作会以
未闭合切片（`open_slices`）保留在轨迹中。

## 内置 `.pftrace` 解析器、分段分析与 Python 运行时采集

`fluxway.profiler` 内置 `.pftrace` 解析器与分析 CLI（需要安装 `fluxway[profiler]`）：

```bash
python -m fluxway.profiler analyze /path/to/trace.pftrace --skip-steps 1 --format table
fluxway-profiler analyze /path/to/trace.pftrace --spmd-id node --rank 0 --format json

# 仅分析指定步数区间、相对时间窗口（ms）或用户 scope 区间
fluxway-profiler analyze /path/to/trace.pftrace --start-step 10 --end-step 20
fluxway-profiler analyze /path/to/trace.pftrace --steps 2,5,8 --format json
fluxway-profiler analyze /path/to/trace.pftrace --start-ms 100 --end-ms 250 --scope forward_pass
```

`analyze` 子命令支持 `--format {table,json}`（默认 `table`）、`--skip-steps N`
（默认 `0`）、`--start-step N`、`--end-step N`、`--steps 1,2,3`（可重复传入）、
`--start-ms MS`、`--end-ms MS`、`--scope NAME`、`--spmd` / `--spmd-id ID`、
`--rank N`、可重复传入的 `--overlap-pair opA:opB`，以及
`--min-hol-wait-ms MS`（默认 `0.1`）。

### Python 离线分段分析与内存解码

Python API（`fluxway.profiler` 导出的 `load_trace`、`load_trace_from_snapshots`、
`analyze_trace`、`format_trace_report`）支持直接指定分析某一段，无需额外脚本切分：

```python
from fluxway.profiler import analyze_trace, format_trace_report, load_trace

trace = load_trace("/path/to/trace.pftrace")

# 1. 按步数区间或离散步集合分析
step_report = analyze_trace(trace, start_step=10, end_step=20)
picked_report = analyze_trace(trace, steps=[2, 5, 8])

# 2. 按时间窗口（相对轨迹起始偏移 ms，或绝对纳秒 start_ns/end_ns）分析
window_report = analyze_trace(trace, start_ms=100.0, end_ms=250.0)

# 3. 以用户 profiler.scope("forward_pass") 的区间作为分析边界
scope_report = analyze_trace(trace, scope="forward_pass", spmd_id="trainer", rank=0)
print(format_trace_report(scope_report))
```

若已有内存中的 `ProfilerSnapshot` 或 `TraceRecorder`，可直接调用
`load_trace_from_snapshots(...)` 解码为 `ParsedTrace` 再传入 `analyze_trace(...)`，
免去 `.pftrace` 磁盘往返。

### Python 代码中按块采集与动态启停分析

1. **本地代码块 / 算子内部即时分析（`profile_block`）**：支持 `with` 与 `async with`，块内可直接使用 `fw.profiler.scope(...)` 与 `fw.profiler.event(...)`，退出时自动计算 `session.trace` 与 `session.report`（可选 `output_path` 写出 `.pftrace`）：

```python
import fluxway as fw

with fw.profiler.profile_block(
    "embedding_bench",
    output_path="/tmp/embedding_bench.pftrace",  # 可选
) as prof:
    with fw.profiler.scope("lookup"):
        ...
    fw.profiler.event("lookup_done")

print(prof.summary())
```

2. **分布式运行期动态启停与分段分析（`execution.profile` / `profile_execution`）**：在 `ProfilerConfig(..., record_on_start=False)` 下跳过预热阶段，在运行时按执行窗口启停录制并直接返回该窗口的分析报告：

```python
import fluxway as fw
from fluxway.profiler import ProfilerConfig

config = ProfilerConfig(trace_dir="/tmp/traces", run_id="live_seg", record_on_start=False)
execution = await fw.start(graph, placement_recipe=recipe, profiler_config=config)

async with execution.profile(
    clear_buffer=True,
    output_path="/tmp/steady_window.pftrace",  # 可选
    skip_steps=1,
) as prof:
    await run_steady_window(...)

print(prof.summary())
```

也可直接调用 `await execution.start_profiler_recording(clear_buffer=...)`、`await execution.stop_profiler_recording()`、
`await execution.export_profiler_trace(path)` 与 `await execution.analyze_profiler_trace(...)`
精细控制采集窗口。

### 在作业运行期间接入采集

即使启动时省略了 `profiler_config`，持有 `GraphExecution` 的调用方也可以在作业运行期间接入采集。首次启用时，各进程按需分配默认缓冲区。未提供配置时，作业结束不会自动写文件。

```python
import asyncio

async with execution.profile() as window:
    await asyncio.sleep(2)  # 作业继续运行
print(window.summary())
```

- 每个进程独立标记采集起点，在退出时截取本地快照。只纳入在该进程窗口内开始的事件，尚未结束的计时记录可在 `open_slices` 中查看。不同主机之间的时间关联仍依赖时钟同步。
- 默认保留历史记录，`window.trace` 和可选输出文件仅包含本次采集。分析参数只缩小报告范围，毫秒偏移相对本次轨迹起点。需要查看完整缓冲区时调用 `capture_profiler_trace()`。
- `clear_buffer=True` 会清空旧记录，即使部分节点切换失败也无法恢复已清空的数据。退出时默认恢复原录制状态，也可用 `stop_recording_on_exit` 显式指定。同一作业同时只允许一个采集窗口。
- 全局 scope 覆盖所有进程，Coordinator scope 覆盖所属 SPMD，Worker scope 只覆盖所属 rank。气泡统计排除不连续 scope 之间的空档。
- 如需从首个事件开始覆盖邮箱等初始化时安装的探针，启动时传入 `ProfilerConfig(..., record_on_start=False)`。整个作业未采集到记录时，自动导出会跳过空缓冲区。

`TraceAnalysisReport` 输出以下分析结果：

- `operators`：各 Rank 上 `user_callable.execute` 与 `user_callable.function_run` 的耗时分布（count、total、mean、P50、P95、P99、max）。
- `overlaps`：基于 `O(N log N)` 区间合并与扫描线求交的同 Rank 成对算子重叠统计（按窗口裁剪）。
- `bubbles`：各 Rank 执行窗口利用率与气泡（Bubble）占比（按窗口裁剪）。
- `queue_waits`：`worker_process_call.queue_wait`、`prepare_assemble.queue_wait`、`delivery.semaphore_wait` 与 `state_lock.wait` 的等待耗时统计。
- `hol_contention`：将达到 `min_hol_wait_ns`（默认 `100_000` ns）的 `state_lock.wait` 归因至同一 Rank、同一锁上与之重叠的其他算子 `state_lock.hold`（保留跨步/跨边界锁持有归因）。
- `critical_path_stages` 与 `steps`：各关键路径阶段耗时分布，以及每步墙钟时间与各阶段区间并集（存在重叠时各阶段之和不必等于 `elapsed_ms`）。
- `open_slices`：文件末尾仍未闭合的 `TYPE_SLICE_BEGIN` 切片，用于死锁或超时定位。
