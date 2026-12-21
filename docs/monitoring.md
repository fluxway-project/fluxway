# Monitoring and Observability

[Chinese edition](monitoring_zh.md)

Fluxway includes built-in runtime monitoring (`fluxway.monitoring`) that stays on throughout a job. It tracks cluster health, step progress, slow ranks, memory usage, data-plane throughput, and custom user metrics, while working alongside Ray's node metrics, Fluxway's [Perfetto profiler](user_profiler.md), and crash [diagnostics](ARCHITECTURE.md).

## Quick Start

Monitoring is **enabled by default** when you call `fluxway.start()`. You do not need any extra setup to inspect a running job:

```python
import fluxway as fw

execution = await fw.start(graph, placement_recipe=recipe)

# Cluster health overview, SPMD summaries, credit margins, and active anomalies
health = await execution.health()

# Detailed metrics for one SPMD group (set include_workers=True for per-rank data)
detail = await execution.telemetry("TrainSPMD", include_workers=True)

# Currently active anomalies across the cluster
anomalies = await execution.anomalies()

# Recent lifecycle, fault, checkpoint, and state-transition events
events = await execution.events(limit=100)

# On-demand Ray cluster snapshot (nodes, actors, cluster events)
ray_state = await execution.inspect_ray_state(timeout_s=5.0)
```

To turn monitoring off completely:

```python
execution = await fw.start(
    graph,
    placement_recipe=recipe,
    monitor_config=fw.MonitorConfig.disabled(),
)
```

## How Monitoring Fits with Other Tools

| Tool | What it covers | Performance behavior |
| --- | --- | --- |
| Ray Metrics Agent & State API | Node CPU, RAM, GPU utilization, network, Plasma object store, actor and node lifecycle | Used directly; Fluxway never spawns `nvidia-smi` subprocesses |
| `fluxway.monitoring` | Whole-job health, SPMD step skew, slow ranks, wait states, direct placement, mailbox, coherence, transport throughput, process/allocator memory, custom user metrics | In-memory scalar counters flushed periodically; summaries travel inside existing heartbeats (no extra steady-state RPCs, no GPU sync) |
| `fluxway.profiler` | Short-window nanosecond Perfetto `.pftrace` traces (overlap, head-of-line blocking, critical path) | Opt-in for targeted performance analysis |
| `fluxway.diagnostics` | Non-blocking `SIGTERM`/`SIGINT`/`SIGQUIT` handling and actor-exit cause reporting | Triggered only on signals or crashes; feeds into the Controller event history |

## How Monitoring Data Flows

```mermaid
flowchart TB
    subgraph Worker["SPMDWorker (Per Rank)"]
        Hot["Hot-Path Counter Accumulator"]
        Proc["Process & Allocator Memory Collector"]
        WM["WorkerMonitorRuntime"]
        Hot -->|"Periodic flush"| WM
        Proc -->|"Periodic sampling"| WM
    end

    subgraph Coordinator["SPMDCoordinator (Per SPMD Group)"]
        DM["CoordinatorMonitorRuntime"]
        AE["AnomalyEngine<br/>(Rules + Alert Hooks)"]
        Sync["SPMDSynchronizer & CreditManager"]
        Sync --> DM
        DM --> AE
    end

    subgraph Controller["ControlPlaneController"]
        CM["ControllerMonitorRuntime"]
        Ring["Bounded Event History"]
        RayState["RayStateInspector<br/>(On-demand ray.util.state)"]
        CP["Heartbeat / AsyncStep /<br/>FlowControl / Checkpointer"]
        CP --> CM
        Ring --> CM
        RayState -.->|"On query or opt-in poll"| CM
    end

    subgraph Realtime["Real-Time Metrics & Events"]
        RayM["RayMetricsSink<br/>(ray.util.metrics -> Prometheus / Dashboard)"]
        RayE["RayDashboardEventSink"]
    end

    subgraph Buffered["Buffered Async Export"]
        Disp["AsyncBatchDispatcher<br/>(Bounded queue + batch flusher)"]
        Spool["JsonlSpoolBatchExporter<br/>(Rotating local NDJSON files)"]
        OTLP["OtlpBatchExporter<br/>(HTTP JSON or protobuf)"]
        Kafka["KafkaBatchExporter<br/>(confluent-kafka)"]
    end

    WM -->|"Per-rank metrics (RANK mode)"| RayM
    WM -->|"WorkerTelemetryDigest<br/>(attached to WorkerHeartbeat)"| DM
    DM -->|"SPMD aggregated metrics"| RayM
    DM -->|"SPMDTelemetrySummary<br/>(attached to CoordinatorHeartbeat)"| CM
    CM -->|"Cluster metrics"| RayM
    DM --> Disp
    CM --> Disp
    WM -.->|"ALL_ACTORS exporters (e.g. JSONL spool)"| Disp
    Disp --> Spool
    Disp --> OTLP
    Disp --> Kafka
    DM --> RayE
    CM --> RayE
```

### Sampling and shutdown

When constructing `AsyncBatchDispatcher` directly, use positive integers for capacity and batch size and a finite positive flush interval. Cancelling a `flush()` wait leaves the in-flight write running. Await `close()` before exiting.

Each Worker and Coordinator runs one sampling cycle at a time. Workers exchange metric buffers on the event loop. Background threads collect resources, aggregate samples and call synchronous sinks. Heartbeats carry the latest snapshot, which may be absent before the first sample or unchanged during a slow cycle. Coordinators compute byte deltas from cumulative Worker totals. Batch counts and delivery latency refer to physical RPCs. Queue wait is measured per request.

Queries read snapshots without publishing. Workers and Coordinators return final samples through existing stop RPCs. After `await execution.wait()` succeeds, the Controller retains summaries and per-rank details for its remaining lifetime.

Batch exports and Controller real-time sinks use separate bounded queues with 2048 entries each by default. Each runtime has a `shutdown_timeout_s` budget of 30 seconds by default for pending and final samples, draining queues and closing sinks. A timeout raises `MonitorExportError`. An in-flight write can still finish later. Kafka checks delivery reports per batch. Both OTLP HTTP encodings use the core `aiohttp` dependency.

### Controlling Metric Volume at Scale

- **High-cardinality labels blocked**: `step`, `checkpoint_id`, `actor_id`, `pid`, and `worker_id` are rejected as Prometheus metric tags in `fluxway.monitoring.catalog` so time-series backends do not blow up.
- **SPMD-level aggregation by default (`MetricGranularity.SPMD`)**: Each Coordinator aggregates its workers into SPMD-level stats (`mean`, `p95`, `max`, plus slow-rank info) before publishing to `ray.util.metrics`. You can still inspect every individual rank on demand with `execution.telemetry(spmd_id, include_workers=True)`, or switch to `MetricGranularity.RANK` for smaller jobs.
- **Exporter placement (`ExportScope`)**: Network exporters (`OtlpExporterConfig`, `KafkaExporterConfig`) default to `ExportScope.AGGREGATED` so only Coordinators and the Controller open remote connections. Local file spooling (`JsonlSpoolConfig`) defaults to `ExportScope.ALL_ACTORS` so a host collector (Vector, FluentBit, OTel Collector) can tail local files from every node.

## Configuration and Error Handling

Pass a `MonitorConfig` to `fluxway.start()`. Add batch exporters by placing their config objects directly in `batch_exporters`:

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

### Detail Levels (`MonitorLevel`)

- `MonitorLevel.BASIC`: Heartbeat digests, health/anomalies, step progress and rate, process RSS/FD, framework allocator memory, and lifecycle events. No per-step timers or payload-size scans run on the worker hot path.
- `MonitorLevel.STANDARD` (default): Adds 5-phase step timings (`wait_inputs`, `call_user`, `commit`, `send_output`, `await_send`), direct-placement hit/fallback counts, mailbox barriers, coherence leases/publications, credit margins, rank skew, and transport batch throughput/latency.
- `MonitorLevel.DETAILED`: Adds per-transport breakdown (RDT direct vs inline & `wait_tensor_freed`, Plasma offload vs inline bytes, Axon CUDA fence wait), ragged padding ratio, and `TransportFrameTemplateCache` hit/miss/eviction counts.

### Startup vs Runtime Errors

1. **Startup and configuration errors fail immediately**: Invalid settings, unknown sink names, duplicate exporters, using `"ray"` outside an active Ray runtime, or enabling `KafkaExporterConfig` / `OtlpExporterConfig(protocol="http/protobuf")` without their optional packages raise right away.
2. **Runtime queue overflow and export errors (`OverflowPolicy`)**:
   - `OverflowPolicy.DROP_OLDEST` (default) evicts the oldest queued record when full. Sampling and export failures are counted. Check `execution.health()` for the last reported totals.
   - `OverflowPolicy.FAIL_FAST` raises `MonitorOverflowError` on overflow. Background sampling and export failures reach the runtime failure channel. Shutdown also propagates errors.

## User Custom Metrics (`fw.metrics`)

Log custom training or business scalars from inside any operator without changing its function signature:

```python
import fluxway as fw


def train_step(batch):
    loss = compute_loss(batch)
    fw.metrics.record("loss", float(loss))
    fw.metrics.inc("samples", len(batch))
    fw.metrics.observe("batch_ms", 4.2)
    return loss
```

- Automatically tagged with `(spmd_id, op_name, rank, step)` via `ContextVar`. When monitoring is off, each call is a fast no-op.
- Values must be finite Python `int` or `float` numbers (Fluxway never calls `.item()` on GPU tensors implicitly).
- Each Worker accepts up to `max_user_metrics` operator and metric name pairs (default 128). Each pair can hold 1024 histogram values per window. Excess values count as drops or raise under the strict policy. Heartbeats carry the most recent gauges by name (default `max_heartbeat_user_metrics=16`). The last write wins across operators sharing a name.

## Built-In Anomaly Detection and Hooks

`AnomalyEngine` checks built-in rules on the Coordinator and Controller sampling cycles and deduplicates repeated alerts during `thresholds.cooldown_s`:

| Rule ID | What it detects | Runs on |
| --- | --- | --- |
| `worker_stall` | A running or blocked worker has made no committed step progress for `>= thresholds.worker_stall_s` | Coordinator |
| `straggler_rank` | One rank's mean step time is `>= thresholds.straggler_ratio * median` | Coordinator |
| `rank_skew` | Workers are blocked by `max_rank_step_skew` | Coordinator |
| `memory_pressure` | Device allocator usage `>= thresholds.memory_pressure_ratio` or RSS `>= rss_pressure_bytes` | Coordinator |
| `direct_placement_fallback_spike` | Direct-placement fallback rate `>= thresholds.fallback_spike_ratio` (with `>= fallback_min_samples`) | Coordinator |
| `backpressure_saturation` | Share of workers in backpressure wait states `>= backpressure_worker_ratio` | Coordinator |
| `heartbeat_degraded` | A Coordinator's heartbeat age reaches `>= heartbeat_degraded_ratio * heartbeat_timeout_s` | Controller |

You can register custom `AnomalyRule` rules or read-only `AnomalyHook` callbacks (for example, to send alerts or trigger a profiler capture). Monitoring hooks are strictly read-only and never pause, kill, or cancel a job.

## Using Monitoring in Eager Mode

Monitoring also works when running `@fw.operator` functions directly inside `operator_context(...)` (without starting a Controller, Coordinator, or Worker), as well as in dynamic eager scheduling (`step=None`, `GraphExecutionMode.STRICT_SYNC`):

- When no eager monitoring session is active, `fw.metrics.*` and eager operator calls have near-zero overhead and do not require Ray.
- Wrap local eager calls in `fw.monitoring.eager_session()` (supports both `with` and `async with`) to collect step counts, timings, `fw.metrics`, and failure events using the same runtime and sinks:

```python
import fluxway as fw

with fw.monitoring.eager_session(
    fw.MonitorConfig(metric_sinks=("memory",), event_sinks=("memory",))
) as session:
    with fw.operator_context(static_args={}, rank=0, world_size=1, spmd_id="eager_demo"):
        obj.train_step(batch)
    digest = session.snapshot()
```

A synchronous `with` block flushes batch records on exit. In a running event loop, use `async with` for batch export. Explicit calls to `session.snapshot()` sample synchronously.

## Extending with Custom Exporters and Package Layout

Register plugins before `fw.start()`. Only factories selected by the configuration travel to Ray actors. Factories must be serializable and dependencies must be available in the actor environment.

To add a custom batch exporter, subclass `ExporterConfig` and `BatchExporterPlugin` and register it on `get_sink_registry()` — no changes to `MonitorConfig` are needed:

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

### Package Layout (`fluxway/monitoring/`)

| Path | Responsibility |
| --- | --- |
| `schema.py`, `contracts.py`, `catalog.py`, `config.py` | Data types, errors, metric definitions (`Metrics`), plugin interfaces (`ExporterConfig`, `MetricSinkPlugin`, `EventSinkPlugin`, `BatchExporterPlugin`), and `MonitorConfig` |
| `registry.py` | Lazy plugin registry (`MonitorSinkRegistry`) |
| `pipeline/` | Hot-path accumulator (`accumulator.py`), bounded async queue (`dispatcher.py`), and shared event/sink bus (`bus.py`) |
| `anomalies/` | `AnomalyEngine` (`engine.py`) and built-in rules (`rules.py`) |
| `collectors/` | Process/allocator memory collector (`process.py`) and on-demand Ray State API client (`ray_state.py`) |
| `sinks/` | Synchronous sinks (`ray_metrics.py`, `ray_events.py`, `logging_sink.py`, `memory.py`) |
| `exporters/` | Async batch exporters and their configs (`jsonl_spool.py`, `otlp.py`, `kafka.py`) |
| `runtimes/` | `WorkerMonitorRuntime`, `CoordinatorMonitorRuntime`, `ControllerMonitorRuntime`, and `EagerMonitorSession` |
| `user_api.py` | `fw.metrics` user API (`record`, `inc`, `observe`, `enabled`) |

## Optional Dependencies

```bash
# Optional protobuf wire format for OTLP (http/json works out of the box with aiohttp)
python -m pip install "fluxway[otel]"

# Optional C++ librdkafka batch exporter
python -m pip install "fluxway[kafka]"
```
