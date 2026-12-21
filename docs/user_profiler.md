# User profiling

[Chinese edition](user_profiler_zh.md)

Fluxway records the whole operator call as `user_callable.execute`. Add
`profiler.scope()` for smaller timed regions and `profiler.event()` for facts at
one instant; no additional decorator is required around the operator.

![Perfetto timeline comparing lookup durations and downstream waits across Fluxway ranks](pictures/profiler_timeline.png)

Compare ranks on one time axis to follow a delay from producer to consumer.
In this [documentation example](pictures/README.md), the longer lookup on
embedding rank 1 at step 1 extends the corresponding trainer's mailbox wait.
Separate call, transport, mailbox, and scheduler tracks help distinguish work
from waiting. The timings are illustrative.

## Add a scope and a marker

This helper can run inside an operator. It supplies its own inputs for a local
check. The direct call below verifies the calculation; recording activates only
when Fluxway invokes an operator with profiling enabled.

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

The scope appears as a duration slice named `user.embedding_lookup`; the event
appears as an instant marker named `user.lookup_complete`. `enabled()` is true
only inside an active Fluxway user call. Use it before building expensive
attributes, as the preview example does.

Names must be nonempty strings without control characters. Do not include the
`user.` prefix yourself. Attribute values must be `str`, `int`, `float`, `bool`,
or `None`; complex objects raise `TypeError` while recording is active.
`op_id`, `step`, `rank`, `execution_mode`, and `attrs_id` are reserved keys.
When profiling is inactive, scopes and events do nothing and do not validate,
intern, or serialize attributes. Large tensors and structured payloads belong
in application logs.

### Asynchronous operations and launch latency

When operators or helper functions perform asynchronous operations, `fw.profiler.scope` and `fw.profiler.async_scope` support both synchronous and asynchronous context managers (`with` and `async with`).

For async operations with a synchronous blocking launch (e.g. kernel submission or queue dispatch) followed by async callback completion, call `op.launched()`:

```python
async def async_lookup(ids: list[int]):
    async with fw.profiler.async_scope("async_embedding_lookup") as op:
        # 1. Synchronous blocking launch
        future = launch_request(ids)
        op.launched()  # Records user.async_embedding_lookup.launch

        # 2. Asynchronous wait until callback / completion
        values = await future
    # Exiting the block records user.async_embedding_lookup true completion
    return values
```

For callback-based async operations:

```python
op = fw.profiler.start_async_operation("callback_lookup")
future = launch_request(ids)
op.launched()
future.add_done_callback(lambda _: op.complete())
```

At the operator level, `user_callable.execute` measures the whole call and
`user_callable.function_run` measures the function body, including awaits in
an `async def` operator. Coroutine creation does not launch the operation;
use `op.launched()` inside a custom scope when there is a real launch boundary.

## Enable collection for a job

Install the export dependency:

```bash
python -m pip install "fluxway[profiler]"
```

The function below requires an initialized Ray cluster, a complete graph with a
finite source, and its placement recipe. Use a trace directory shared by the
controller and caller so the final file check refers to the same filesystem.
All nodes must satisfy the project's dependency and clock-synchronization
requirements. This function starts the job; it is not a local recording example.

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

Profiler collection has four levels:

- `summary`: top-level lifecycle, prepare, local-plan, operator, checkpoint, and high-level transport timings.
- `standard` (default): adds user custom scopes/events, callable thread execution (`worker_process_call.thread_run`), and state lock spans (`state_lock.wait`, `state_lock.hold`).
- `detailed`: adds runtime queue/future, delivery, and mailbox deposit internals.
- `debug`: adds scheduler, heartbeat, FSM, and admission decisions.

Disabled levels are filtered before event registration and trace-buffer writes.
Heartbeat diagnostics are enabled separately via `ProfilerDiagnostic.HEARTBEAT`.

The controller collects worker snapshots and writes the trace during completion.
By default, the result is `trace_directory/run_id/trace.pftrace`; `output_file`
can override that location. Open the file with [Perfetto](https://ui.perfetto.dev/).
Without shared storage, retrieve it from the controller machine instead of
checking a caller-local path.

Step-based collection is configured through:
- `skip_initial_steps`: excludes early operator steps (e.g. warmup).
- `step_interval`: controls the sampling interval (e.g. `step_interval=2` collects every 2 steps).
- `target_steps`: restricts collection to an explicit list or set of steps.
- `max_steps`: limits the total number of distinct steps collected before sampling stops.

`steady_state_only` keeps records in the steady-state execution interval; a filter that removes every
record raises an error. Collection uses a fixed per-process buffer configured
by `buffer_bytes_per_process`. With its default strict exhaustion policy,
insufficient capacity raises `ProfilerBufferExhausted`. Clock uncertainty beyond
the configured limit also fails collection instead of presenting misleading
timings.

```mermaid
sequenceDiagram
    participant A as Application
    participant C as Controller completion<br/>cleanup
    participant D as Coordinators
    participant W as Worker recorders
    participant F as Trace file
    Note over C,W: Each process records events in a fixed buffer during execution
    A->>C: await execution.wait()
    C->>C: Enter COMPLETING, stop checkpointing and close<br/>checkpointer
    C->>D: Request snapshots concurrently
    D->>W: Capture rank records and clock mappings<br/>concurrently
    W-->>D: ProfilerSnapshot
    D-->>C: Snapshots from all SPMDs
    C->>D: Reclaim actors and resources
    D-->>C: Reclamation complete
    C->>C: Close source planner, merge Controller records,<br/>resolve symbols
    C->>F: Apply filters and write Perfetto file
    F-->>C: File written
    C->>C: Notify final outcome and publish terminal state
    C-->>A: wait() returns successfully
```

This sequence shows automatic export on normal completion. By default,
cancellation and failure cleanup do not export a trace; enable
`export_on_failure=True` for best-effort export (see below). Capture,
reclamation, or write errors fail completion. Records show CPU queueing and
invocation facts; device completion requires corresponding backend events.

## Read the trace

Worker tracks follow this hierarchy:

```text
SPMDs/<spmd_id>/rank:<rank>/<subsystem>/<leaf>/lane:<lane>
Controller/<subsystem>/<leaf>
```

`SPMDs` and `Controller` are separate top-level owners. Expand a rank to inspect
compute, transport, mailbox, and scheduler work. The final `lane:<lane>` separates
overlapping slices on one leaf without changing their duration. Lane allocation
is deterministic and uses the minimum lanes needed for that leaf's maximum
concurrency, rather than a new track for each step.

ClusterPlacementScheduler leaves are grouped under `scheduler/task`, `scheduler/queue`,
`scheduler/step`, and `scheduler/loop`. State lock contention and hold spans
appear under `compute/state_lock` (`state_lock.wait` is recorded when a lock is
contended; `state_lock.hold` records each hold). Checkpoint component work uses
`checkpoint/storage`; snapshot coordination uses `checkpoint/hook`.

Custom scopes and markers appear under
`compute/user_custom/<execution_mode>`. Here, `execution_mode` identifies the
runtime call mode, while the final lane number identifies overlapping trace
slices. Each record is correlated with the surrounding call's `op_id`, `step`,
`rank`, and `execution_mode`. User attributes appear as readable debug
annotations; the internal `attrs_id` does not.

![Selected user.embedding_lookup scope with operator, step, rank, and readable application attributes in Perfetto](pictures/profiler_scope.png)

Select a custom scope to connect its duration to `op_id`, `step`, `rank`, and
application attributes such as `table` and `count`. This keeps the application
detail beside the runtime activity that explains when the call ran. The example
uses the same compiled graph as the [graph screenshots](graph_visualization.md).

## Match events to the compiled graph

The surrounding `user_callable.execute` slice carries `graph_id`, `spmd_id`,
and `op_id` to locate the operator in
[Model Explorer](graph_visualization.md). The exported `operator.function`
annotation identifies its function. Step and execution mode are runtime facts,
not compiled graph fields.

The compiled graph owns operator functions, declared data/control/static port
names, signatures, and explicit parameter-to-field paths. The trace repeats
only the function name for readability; inspect static port and parameter
details in Model Explorer. A `transfer_code` identifies one source-to-
target port transfer; `logical_tensor_id` identifies the producer output. One output
may feed multiple target ports, sharing a logical tensor ID but using separate
transfer codes.

The recorder stores fixed-width integer records on the hot path. Graph names
are resolved during export through the frozen symbol projection. Explicit
operator, transfer, or tensor IDs must resolve or raise `MissingGraphTraceSymbol`.
Lifecycle events such as `execution.phase` may intentionally have no operator
ID and remain non-operator metadata. Controller records use a separate entry
point with the same recorder format and export pipeline.

Trace consumers join `graph_id`, `spmd_id`, and `op_id` against the compiled
graph to look up function signatures, ports, and parameter paths. Slice
annotations are stored on `TYPE_SLICE_BEGIN` packets; match closing
`TYPE_SLICE_END` packets (which carry no name or annotations) by `track_uuid`.

## Failure and cancellation trace export (`export_on_failure`)

By default, traces are exported only on normal `COMPLETED` shutdown. To diagnose
deadlocks, timeouts, or stalls before termination, set `export_on_failure=True`
on `ProfilerConfig`:

```python
from fluxway.profiler import ProfilerConfig

config = ProfilerConfig(
    trace_dir="/tmp/traces",
    run_id="debug_run",
    export_on_failure=True,
    failure_export_timeout_s=10.0,  # default
)
```

During `FAILING` or `CANCELLING` cleanup, the controller runs a best-effort
snapshot capture across live coordinators and workers bounded by
`failure_export_timeout_s` (default `10.0` seconds), skips worker outbound-drain
waits and `steady_state_only` filtering, and skips writing with a warning if no
records are available. Export errors are logged without blocking teardown or
masking the primary `ExecutionFailure`. Active spans are recorded on entry, so
in-flight operations at snapshot time appear as unclosed slices (`open_slices`).

## Built-in `.pftrace` parser, segment analysis & Python runtime sessions

`fluxway.profiler` includes a `.pftrace` parser and CLI (requires `fluxway[profiler]`):

```bash
python -m fluxway.profiler analyze /path/to/trace.pftrace --skip-steps 1 --format table
fluxway-profiler analyze /path/to/trace.pftrace --spmd-id node --rank 0 --format json

# Filter to a specific step range, relative time window (ms), or user scope
fluxway-profiler analyze /path/to/trace.pftrace --start-step 10 --end-step 20
fluxway-profiler analyze /path/to/trace.pftrace --steps 2,5,8 --format json
fluxway-profiler analyze /path/to/trace.pftrace --start-ms 100 --end-ms 250 --scope forward_pass
```

`analyze` supports `--format {table,json}` (default `table`), `--skip-steps N`
(default `0`), `--start-step N`, `--end-step N`, `--steps 1,2,3` (repeatable),
`--start-ms MS`, `--end-ms MS`, `--scope NAME`, `--spmd` / `--spmd-id ID`,
`--rank N`, repeatable `--overlap-pair opA:opB`, and `--min-hol-wait-ms MS`
(default `0.1`).

### Python offline segment filtering & in-memory decoding

The Python APIs (`load_trace`, `load_trace_from_snapshots`, `analyze_trace`,
`format_trace_report` in `fluxway.profiler`) can analyze any selected segment
directly:

```python
from fluxway.profiler import analyze_trace, format_trace_report, load_trace

trace = load_trace("/path/to/trace.pftrace")

# 1. Step range or explicit step set
step_report = analyze_trace(trace, start_step=10, end_step=20)
picked_report = analyze_trace(trace, steps=[2, 5, 8])

# 2. Time window (relative ms from trace start, or absolute start_ns/end_ns)
window_report = analyze_trace(trace, start_ms=100.0, end_ms=250.0)

# 3. User profiler.scope("forward_pass") boundaries
scope_report = analyze_trace(trace, scope="forward_pass", spmd_id="trainer", rank=0)
print(format_trace_report(scope_report))
```

When you already hold in-memory `ProfilerSnapshot` objects or a `TraceRecorder`,
call `load_trace_from_snapshots(...)` to decode a `ParsedTrace` directly without
a `.pftrace` disk round-trip.

### Dynamic block & live execution profiling in Python

1. **Local code block / nested operator block (`profile_block`)**: supports both `with` and `async with`. Inside the block, `fw.profiler.scope(...)` and `fw.profiler.event(...)` are active, and `prof.trace` / `prof.report` are populated on exit (with optional `output_path` export):

```python
import fluxway as fw

with fw.profiler.profile_block(
    "embedding_bench",
    output_path="/tmp/embedding_bench.pftrace",  # optional
) as prof:
    with fw.profiler.scope("lookup"):
        ...
    fw.profiler.event("lookup_done")

print(prof.summary())
```

2. **Distributed live execution windows (`execution.profile` / `profile_execution`)**: pass `ProfilerConfig(..., record_on_start=False)` to skip warmup, then toggle recording or profile a live window directly in Python:

```python
import fluxway as fw
from fluxway.profiler import ProfilerConfig

config = ProfilerConfig(trace_dir="/tmp/traces", run_id="live_seg", record_on_start=False)
execution = await fw.start(graph, placement_recipe=recipe, profiler_config=config)

async with execution.profile(
    clear_buffer=True,
    output_path="/tmp/steady_window.pftrace",  # optional
    skip_steps=1,
) as prof:
    await run_steady_window(...)

print(prof.summary())
```

For manual control, `GraphExecution` also exposes
`await execution.start_profiler_recording(clear_buffer=...)`,
`await execution.stop_profiler_recording()`,
`await execution.export_profiler_trace(path)`, and
`await execution.analyze_profiler_trace(...)`.

### Attaching to a running execution

A caller with the `GraphExecution` handle can start collecting events even when the job started without `profiler_config`. Each process allocates its default buffer on first use. Without a startup configuration there is no automatic file export at shutdown.

```python
import asyncio

async with execution.profile() as window:
    await asyncio.sleep(2)  # The job continues running.
print(window.summary())
```

- Each process marks its own start and takes a local snapshot at exit. Events must start inside that local window. Unfinished duration records appear in `open_slices`. Correlating events across hosts still requires synchronized clocks.
- The buffer retains earlier records by default. Both `window.trace` and the optional file contain only this capture. Analysis filters narrow the report, with millisecond offsets relative to the captured trace. Use `capture_profiler_trace()` to read the full buffer.
- `clear_buffer=True` discards previous records. A failed transition cannot recover discarded data. On exit the previous recording state is restored unless you specify `stop_recording_on_exit`. Only one window can be active per execution.
- Global scopes apply to all processes, coordinator scopes to their SPMD, and worker scopes to their rank. Bubble metrics exclude gaps between disjoint scopes.
- To include probes installed at initialization, including mailbox events, pass `ProfilerConfig(..., record_on_start=False)` at startup. Automatic export skips an empty capture.

`TraceAnalysisReport` computes:

- `operators`: per-rank latency distributions (count, total, mean, P50, P95, P99, max) for `user_callable.execute` and `user_callable.function_run`.
- `overlaps`: pairwise same-rank operator overlap via `O(N log N)` interval merging and sweep-line intersection (clipped to active windows).
- `bubbles`: per-rank execution-window utilization and bubble ratio (clipped to active windows).
- `queue_waits`: wait statistics for `worker_process_call.queue_wait`, `prepare_assemble.queue_wait`, `delivery.semaphore_wait`, and `state_lock.wait`.
- `hol_contention`: attributes `state_lock.wait` spans (`>= min_hol_wait_ns`, default `100_000` ns) to overlapping `state_lock.hold` spans from another operator on the same rank and lock (preserving cross-boundary hold attribution).
- `critical_path_stages` and `steps`: per-stage latency distributions and per-step wall times with merged stage interval unions (overlapping stages need not sum to `elapsed_ms`).
- `open_slices`: unclosed `TYPE_SLICE_BEGIN` slices remaining at EOF for deadlock or timeout diagnosis.
