# 监控与可观测性

英文版见 [monitoring.md](monitoring.md)。

Fluxway 在 `fluxway.monitoring` 中内置了常驻运行时监控，用于在训练或推理全程持续查看集群健康状态、步数进度、慢节点、内存/显存占用、数据传输吞吐以及用户自定义指标。它与 Ray 原生节点监控、[Perfetto 性能分析器](user_profiler_zh.md) 和崩溃信号[诊断模块](ARCHITECTURE_zh.md) 配合使用。

## 快速上手

调用 `fluxway.start()` 时监控**默认开启**，无需额外配置即可实时查询作业状态：

```python
import fluxway as fw

execution = await fw.start(graph, placement_recipe=recipe)

# 1. 集群健康概览、各 SPMD 摘要、Credit 余量与当前活跃异常
health = await execution.health()

# 2. 查看某个 SPMD 的详细遥测（传入 include_workers=True 可查看每个 Rank 的明细）
detail = await execution.telemetry("TrainSPMD", include_workers=True)

# 3. 查看全集群当前活跃的异常
anomalies = await execution.anomalies()

# 4. 查看最近的生命周期、故障、Checkpoint 与状态切换事件
events = await execution.events(limit=100)

# 5. 按需查询 Ray 集群快照（节点、Actor 与集群事件）
ray_state = await execution.inspect_ray_state(timeout_s=5.0)
```

如果希望完全关闭监控，传入 `MonitorConfig.disabled()` 即可：

```python
execution = await fw.start(
    graph,
    placement_recipe=recipe,
    monitor_config=fw.MonitorConfig.disabled(),
)
```

## 与其他可观测工具的分工

| 工具 | 负责的内容 | 对性能的影响 |
| --- | --- | --- |
| Ray Metrics Agent 与 State API | 节点级 CPU、内存、GPU 利用率、网卡、Plasma 对象存储、Actor 与节点生命周期 | 直接复用 Ray 原生能力，不启动 `nvidia-smi` 子进程 |
| `fluxway.monitoring` | 作业整体健康、SPMD 步长偏斜、慢 Rank、等待状态、直写装配命中率、Mailbox、一致性租约、数据面吞吐、进程/框架显存、用户自定义指标 | 热路径只做内存标量累加，定期批量上报；摘要随现有心跳一起携带（稳态无新增 RPC、无 GPU 同步） |
| `fluxway.profiler` | 短窗口纳秒级 Perfetto `.pftrace` 追踪（算子重叠率、队头阻塞、关键路径） | 按需开启，用于定位细粒度性能瓶颈 |
| `fluxway.diagnostics` | 非阻塞拦截 `SIGTERM`/`SIGINT`/`SIGQUIT` 与 Actor 退出死因记录 | 仅在异常信号或崩溃时触发，事件同步记录到 Controller 历史列表 |

## 监控数据流向

```mermaid
flowchart TB
    subgraph Worker["SPMDWorker (每个 Rank)"]
        Hot["热路径标量累加器"]
        Proc["进程与框架分配器内存采集"]
        WM["WorkerMonitorRuntime"]
        Hot -->|"周期汇总"| WM
        Proc -->|"独立周期采样"| WM
    end

    subgraph Coordinator["SPMDCoordinator (每个 SPMD 组)"]
        DM["CoordinatorMonitorRuntime"]
        AE["AnomalyEngine<br/>(异常规则 + 告警回调)"]
        Sync["SPMDSynchronizer 与 CreditManager"]
        Sync --> DM
        DM --> AE
    end

    subgraph Controller["ControlPlaneController"]
        CM["ControllerMonitorRuntime"]
        Ring["有界历史事件列表"]
        RayState["RayStateInspector<br/>(按需查 ray.util.state)"]
        CP["Heartbeat / AsyncStep /<br/>FlowControl / Checkpointer"]
        CP --> CM
        Ring --> CM
        RayState -.->|"显式查询或可选低频轮询"| CM
    end

    subgraph Realtime["实时指标与事件"]
        RayM["RayMetricsSink<br/>(ray.util.metrics -> Prometheus / Dashboard)"]
        RayE["RayDashboardEventSink"]
    end

    subgraph Buffered["异步批量导出"]
        Disp["AsyncBatchDispatcher<br/>(有界队列 + 后台批量刷新)"]
        Spool["JsonlSpoolBatchExporter<br/>(本地轮转 NDJSON 文件)"]
        OTLP["OtlpBatchExporter<br/>(HTTP JSON 或 protobuf)"]
        Kafka["KafkaBatchExporter<br/>(confluent-kafka)"]
    end

    WM -->|"逐 Rank 指标 (RANK 模式)"| RayM
    WM -->|"WorkerTelemetryDigest<br/>(随 WorkerHeartbeat 上报)"| DM
    DM -->|"SPMD 聚合指标"| RayM
    DM -->|"SPMDTelemetrySummary<br/>(随 CoordinatorHeartbeat 上报)"| CM
    CM -->|"集群级指标"| RayM
    DM --> Disp
    CM --> Disp
    WM -.->|"ALL_ACTORS 导出器 (如本地 JSONL 文件)"| Disp
    Disp --> Spool
    Disp --> OTLP
    Disp --> Kafka
    DM --> RayE
    CM --> RayE
```

### 采样与关闭

直接构造 `AsyncBatchDispatcher` 时，容量和每批记录数必须是正整数，刷新间隔必须为有限正数。取消 `flush()` 的等待后，队列仍负责已开始的写入。退出前应等待 `close()` 完成。

Worker 与 Coordinator 各自串行采样。Worker 在事件循环交换指标窗口，后台线程采集资源、汇总并调用同步 Sink。心跳携带最近的快照。首轮采样前摘要可能为空，慢采样时相邻心跳可能携带同一快照。Coordinator 根据 Worker 累计发送字节数计算增量。合批后按实际 RPC 统计批次和耗时，按请求统计排队等待。

查询只读。正常停止时，Worker 和 Coordinator 通过已有停止 RPC 交接末次快照。成功的 `await execution.wait()` 返回后，Controller 保留每个 SPMD 的摘要和逐 Rank 详情，直到 Controller 释放。

批量导出和 Controller 实时 Sink 各使用独立的有界队列，每队列默认容纳 2048 条记录。每个运行时的 `shutdown_timeout_s` 默认 30 秒，覆盖在途采样、末次采样、排空和关闭。超时抛出 `MonitorExportError`，已开始的后台写入可能仍在执行。Kafka 按批检查投递回执，OTLP 两种 HTTP 编码都使用基础依赖 `aiohttp`。

### 大集群下的指标量控制

- **禁止高基数标签**：`fluxway.monitoring.catalog` 不允许将 `step`、`checkpoint_id`、`actor_id`、`pid`、`worker_id` 用作 Prometheus 标签，避免时序数据库序列数爆炸。
- **默认按 SPMD 聚合上报（`MetricGranularity.SPMD`）**：Coordinator 先在本地把各个 Worker 的摘要聚合成 SPMD 级统计（均值、P95、最大值及慢节点信息），再写入 `ray.util.metrics`。需要排查单个 Rank 时，随时调用 `execution.telemetry(spmd_id, include_workers=True)` 即可拉取完整逐 Rank 明细；中小规模任务也可以显式设为 `MetricGranularity.RANK`。
- **按角色控制导出位置（`ExportScope`）**：远程推送导出器（`OtlpExporterConfig`、`KafkaExporterConfig`）默认 `ExportScope.AGGREGATED`，只在 Coordinator 和 Controller 建立网络连接，避免成千上万个 Worker 同时连向 Broker；本地轮转文件导出器（`JsonlSpoolConfig`）默认 `ExportScope.ALL_ACTORS`，方便宿主机上的 Vector、FluentBit 或 OTel Collector 统一采集。

## 配置与异常处理

通过 `MonitorConfig` 传入 `fluxway.start()`。需要启用批量导出器时，直接把对应的配置对象放进 `batch_exporters` 即可：

```python
import fluxway as fw

execution = await fw.start(
    graph,
    placement_recipe=recipe,
    monitor_config=fw.MonitorConfig(
        level=fw.MonitorLevel.STANDARD,
        granularity=fw.MetricGranularity.SPMD,
        batch_flush_interval_s=2.0,
        metric_sinks=("ray",),
        event_sinks=("ray_events",),
        batch_exporters=(
            fw.JsonlSpoolConfig(directory="/var/log/fluxway/telemetry"),
        ),
        overflow_policy=fw.OverflowPolicy.DROP_OLDEST,
    ),
)
```

### 采集详细度（`MonitorLevel`）

- `MonitorLevel.BASIC`：采集心跳摘要、健康状态、异常、步数速率、进程 RSS/FD、框架显存和生命周期事件。Worker 热路径不打任何计时器，也不扫描张量字节数。
- `MonitorLevel.STANDARD`（默认）：增加微步五阶段耗时（`wait_inputs`、`call_user`、`commit`、`send_output`、`await_send`）、直写装配命中/回退数、Mailbox 活跃栅障、一致性发布与租约、Credit 余量、Rank 偏斜以及数据面批量吞吐和延迟。
- `MonitorLevel.DETAILED`：增加传输后端细分统计（RDT 直传/内联回退与释放等待时间、Plasma 对象存储与内联字节数、Axon CUDA fence 耗时）、Ragged 填充放大比，以及 `TransportFrameTemplateCache` 命中/淘汰统计。

### 启动期与运行期错误处理

1. **配置与初始化错误立即报错**：参数不合法、未知 Sink 名称、重复配置同一导出器、未初始化 Ray 就使用 `"ray"`、或未安装可选依赖就启用 `KafkaExporterConfig` / `OtlpExporterConfig(protocol="http/protobuf")`，都会在启动时直接抛出明确异常。
2. **运行期队列满或导出失败（`OverflowPolicy`）**：
   - `OverflowPolicy.DROP_OLDEST`（默认）在队列满时移除最早的待处理记录。采样和导出异常会计数，可通过 `execution.health()` 查看最近上报的结果。
   - `OverflowPolicy.FAIL_FAST` 在写入溢出时抛出 `MonitorOverflowError`。后台采样与导出失败通过运行时失败通道上报，关闭过程也会传播错误。

## 用户自定义指标（`fw.metrics`）

在任意算子内部直接上报业务或训练指标，无需修改函数签名：

```python
import fluxway as fw


def train_step(batch):
    loss = compute_loss(batch)
    fw.metrics.record("loss", float(loss))
    fw.metrics.inc("samples", len(batch))
    fw.metrics.observe("batch_ms", 4.2)
    return loss
```

- 通过 `ContextVar` 自动关联当前的 `(spmd_id, op_name, rank, step)`；监控关闭时直接返回。
- 指标值必须是有限的 Python `int` 或 `float`，不会隐式对 GPU 张量调用 `.item()` 触发同步。
- 每个 Worker 的 `max_user_metrics` 默认允许 128 个算子名与指标名组合。每个组合在单个采样窗口最多保留 1024 条直方图观测，超限时记录丢弃或按严格模式抛错。心跳按指标名保留最近更新的标量，默认上限 `max_heartbeat_user_metrics=16`。多个算子写同名标量时，最近一次写入生效。

## 内置异常检测与只读回调

`AnomalyEngine` 在 Coordinator 和 Controller 周期性评估内置规则，并按 `thresholds.cooldown_s` 做冷却去重：

| 规则 ID | 检测内容 | 运行位置 |
| --- | --- | --- |
| `worker_stall` | 运行或阻塞中的 Worker 超过 `thresholds.worker_stall_s` 无已提交步数推进 | Coordinator |
| `straggler_rank` | 单个 Rank 的平均步耗时达到中位数的 `thresholds.straggler_ratio` 倍以上 | Coordinator |
| `rank_skew` | 存在 Worker 因达到 `max_rank_step_skew` 上限而被阻塞 | Coordinator |
| `memory_pressure` | 设备分配器显存占比达到 `thresholds.memory_pressure_ratio` 或进程 RSS 达到 `rss_pressure_bytes` | Coordinator |
| `direct_placement_fallback_spike` | 采样数达到 `fallback_min_samples` 且直写装配回退率达到 `fallback_spike_ratio` | Coordinator |
| `backpressure_saturation` | 处于背压等待状态的 Worker 比例达到 `backpressure_worker_ratio` | Coordinator |
| `heartbeat_degraded` | Coordinator 心跳间隔达到 `heartbeat_degraded_ratio * heartbeat_timeout_s` | Controller |

可以通过 `register_anomaly_rule()` 注册自定义规则，或通过 `register_anomaly_hook()` 注册告警/诊断回调。监控回调只能读取和通知，不会暂停、杀死或取消作业。

## Eager 模式支持

监控同样支持在本地直接调用 `@fw.operator`（在 `operator_context(...)` 内直接执行，无需启动 Controller/Coordinator/Worker），也支持动态 Eager 调度模式（`step=None`、`GraphExecutionMode.STRICT_SYNC`）：

- 未开启 Eager 监控会话时，`fw.metrics.*` 和直接算子调用几乎零开销，且不依赖 Ray。
- 使用 `fw.monitoring.eager_session()`（支持 `with` 和 `async with`）即可用同一套运行时和 Sink 统计步数、耗时、自定义指标和算子异常：

```python
import fluxway as fw

with fw.monitoring.eager_session(
    fw.MonitorConfig(metric_sinks=("memory",), event_sinks=("memory",))
) as session:
    with fw.operator_context(static_args={}, rank=0, world_size=1, spmd_id="eager_demo"):
        obj.train_step(batch)
    digest = session.snapshot()
```

同步 `with` 在退出时刷新批量记录。运行中的事件循环内使用批量导出时，必须使用 `async with`。显式调用 `session.snapshot()` 会同步采样。

## 扩展自定义导出器与目录结构

在 `fw.start()` 之前注册插件。启动时只把配置选中的插件工厂传给 Ray Actor。工厂必须可序列化，运行依赖需在 Actor 环境可用。

新增自定义批量导出器时，继承 `ExporterConfig` 与 `BatchExporterPlugin` 并注册到 `get_sink_registry()` 即可，不需要改动 `MonitorConfig`：

```python
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar
import fluxway as fw
from fluxway.monitoring import (
    BatchExporterPlugin,
    BatchTelemetryExporter,
    TelemetryRecord,
    get_sink_registry,
)


@dataclass(frozen=True, slots=True)
class MyExporterConfig(fw.ExporterConfig):
    exporter_name: ClassVar[str] = "my_exporter"
    endpoint: str
    scope: fw.ExportScope = fw.ExportScope.AGGREGATED


class MyExporter(BatchTelemetryExporter):
    name = "my_exporter"

    def __init__(self, cfg: MyExporterConfig) -> None:
        self.scope = cfg.scope
        self.endpoint = cfg.endpoint

    async def export_batch(self, records: Sequence[TelemetryRecord]) -> None:
        ...


class MyExporterPlugin(BatchExporterPlugin[MyExporterConfig]):
    name = "my_exporter"
    config_type = MyExporterConfig
    default_scope = fw.ExportScope.AGGREGATED

    def create(self, exporter_config: MyExporterConfig | None, *, actor_tag: str = "monitor") -> MyExporter:
        assert exporter_config is not None
        return MyExporter(exporter_config)


get_sink_registry().register_batch_plugin(MyExporterPlugin())
cfg = fw.MonitorConfig(batch_exporters=(MyExporterConfig(endpoint="https://metrics.example.com"),))
```

### 代码目录说明（`fluxway/monitoring/`）

| 路径 | 职责 |
| --- | --- |
| `schema.py`、`contracts.py`、`catalog.py`、`config.py` | 数据结构、异常类型、统一指标定义（`Metrics`）、插件接口（`ExporterConfig`、`MetricSinkPlugin`、`EventSinkPlugin`、`BatchExporterPlugin`）与 `MonitorConfig` |
| `registry.py` | 延迟加载插件注册表（`MonitorSinkRegistry`） |
| `pipeline/` | 热路径累加器（`accumulator.py`）、有界异步批量队列（`dispatcher.py`）与公共事件/指标分发总线（`bus.py`） |
| `anomalies/` | 异常检测引擎（`engine.py`）与内置规则（`rules.py`） |
| `collectors/` | 进程/分配器内存采集（`process.py`）与按需 Ray State API 查询（`ray_state.py`） |
| `sinks/` | 同步指标与事件输出（`ray_metrics.py`、`ray_events.py`、`logging_sink.py`、`memory.py`） |
| `exporters/` | 异步批量导出器及各自的配置类（`jsonl_spool.py`、`otlp.py`、`kafka.py`） |
| `runtimes/` | `WorkerMonitorRuntime`、`CoordinatorMonitorRuntime`、`ControllerMonitorRuntime` 与 `EagerMonitorSession` |
| `user_api.py` | `fw.metrics` 用户接口（`record`、`inc`、`observe`、`enabled`） |

## 可选依赖安装

```bash
# 可选：为 OTLP 启用 protobuf 编码（默认的 http/json 直接使用 aiohttp，无需额外安装）
python -m pip install "fluxway[otel]"

# 可选：高性能 C++ librdkafka 批量导出器
python -m pip install "fluxway[kafka]"
```
