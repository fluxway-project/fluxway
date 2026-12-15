# Fluxway

[中文文档](README_zh.md)

**An open, framework-agnostic MPMD-over-SPMD orchestration framework for heterogeneous large-scale clusters.**

Once training or inference outgrows homogeneous SPMD (PB-scale sparse recommendation, disaggregated multimodal pipelines, multi-role RLHF), pure SPMD stacks (Megatron / TorchTitan / MaxText) hit a wall, hand-rolled Ray/RPC glue becomes brittle, and closed MPMD systems like Pathways lock you into one vendor and stack. Fluxway compiles heterogeneous SPMD worker groups into one executable graph with every missing systems layer built in:

- **Multi-framework heterogeneous orchestration**: freely mix CPU/GPU pools with **JAX, PyTorch, CuPy, DLPack, and native C++ extensions** in one graph via `@spmd` or zero-intrusion `bind_spmd`.
- **Algebraic `M:N` routing & Mirror Return**: native resharding across mismatched meshes, ragged tensors, `WholeUnitRouting`, and receipt-based `SymmetryReceipt` return paths—no manual All-to-All index bookkeeping.
- **Constraint-solved cluster placement**: declare node-affinity rules and priority objectives in `PlacementRecipe` (solved automatically via OR-Tools) instead of brittle hand-tuned PlacementGroups.
- **Bounded async pipelining & software MESI**: explicit pipeline depth, phase DAGs, and credit backpressure paired with endpoint-local software MESI ownership (`readonly` / `writable` / `donate`).
- **2PC heterogeneous checkpoints & observability**: `LogicalWorkLedger` + 2PC atomically commit source cuts with Orbax, SafeTensors, and Lance sparse tables (supporting elastic topology changes on resume), backed by Model Explorer graphs and HLC-synchronized Perfetto traces.

**In short**: write ordinary Python operators and get an industrial-grade MPMD runtime with cross-framework routing, mathematical placement, elastic 2PC recovery, and graph-to-trace observability. Start with the **30-second quick start** below or explore the end-to-end **[recommendation training example](fluxway/example/recommendation/README.md)**.

---

## 30-Second Quick Start

Wire **4 CPU preprocessor workers** to **2 GPU trainer workers** with automatic `4 -> 2` cross-mesh sharding and a co-located placement policy:

```python
import numpy as np
import fluxway as fw
from fluxway.common.tensor.sharding import P, ShardingSpec
from fluxway.common.tensor.transport_tensor import TransportTensor


class Preprocessor:
    def prepare(self) -> dict[str, TransportTensor]:
        return {"batch": TransportTensor(np.arange(4, dtype=np.float32))}


class Trainer:
    def step(self, batch: TransportTensor) -> None:
        # Use JAX, PyTorch, DLPack, or native C++ extensions freely inside operators
        _ = batch.flat_values


PrepSPMD = fw.bind_spmd(
    Preprocessor,
    resource_profile=fw.ResourceProfile(base={"CPU": 2}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(4,),
    prepare={"output_sharding": {"batch": ShardingSpec.chunk(P("data"))}},
)
TrainSPMD = fw.bind_spmd(
    Trainer,
    resource_profile=fw.ResourceProfile(base={"CPU": 2, "GPU": 1}),
    mesh_axis_names=("dp",),
    mesh_axis_shapes=(2,),
    step={"input_sharding": {"batch": ShardingSpec.chunk(P("dp"))}},
)

builder = fw.Builder()
builder.add_node("prep", PrepSPMD)
builder.add_node("train", TrainSPMD)
builder.add_func_edge("prep", "prepare", "train", "step")
graph = builder.build("heterogeneous-quickstart")

recipe = fw.PlacementRecipe(
    recipe_id="co-locate-prep-and-train",
    constraints=(fw.equal(fw.support(PrepSPMD), fw.support(TrainSPMD)),),
    objective=fw.lexicographic(
        fw.max_min(fw.occupancy(TrainSPMD)),
        fw.minimize(fw.cardinality(fw.support(fw.all_workers()))),
    ),
)
```

Looking for a full multi-role end-to-end workload (Reader pools + deduplication + sharded CPU sparse tables + GPU dense training + mirror gradient return + elastic 2PC checkpoint recovery)? Start with the **[recommendation training example](fluxway/example/recommendation/README.md)**.

---

## Installation

Fluxway supports **Python 3.12–3.14** (matching Ray's supported Python versions).

### Stable release (PyPI)

```bash
pip install fluxway
# With optional extras (e.g. jax, torch, profiler, visualization, cuda12x/cuda13x)
pip install "fluxway[jax,profiler,visualization]"
```

### Nightly builds

1. **`pip` via PEP 503 `--find-links` index (recommended)** — automatically resolves the latest nightly wheel and verifies its SHA256 digest:

   ```bash
   pip install --pre -f https://github.com/fluxway-project/fluxway/releases/download/nightly/index.html fluxway
   # With optional extras
   pip install --pre -f https://github.com/fluxway-project/fluxway/releases/download/nightly/index.html "fluxway[jax,profiler]"
   ```

2. **`uv`**:

   ```bash
   uv pip install --prerelease=allow -f https://github.com/fluxway-project/fluxway/releases/download/nightly/index.html fluxway
   ```

3. **Direct from Git (`main` or a pinned commit SHA)** — ideal for `requirements.txt` / `pyproject.toml`:

   ```bash
   pip install "fluxway @ git+https://github.com/fluxway-project/fluxway.git@main"
   # Pinned commit with extras
   pip install "fluxway[jax] @ git+https://github.com/fluxway-project/fluxway.git@<commit-sha>"
   ```

4. **Direct wheel URL + checksum verification** — download the wheel and `SHA256SUMS.txt` from the [`nightly` GitHub Release](https://github.com/fluxway-project/fluxway/releases/tag/nightly) and verify with `sha256sum -c SHA256SUMS.txt` before installing.

5. **Docker** — see [docker/README.md](docker/README.md) for layered `base`, `dev`, `jax`, `torch`, and `recommendation` images.

---

## Documentation

Start with the [documentation index](docs/README.md). Sequence diagrams for
complex flows identify concurrent calls, barriers, cancellation, and commit boundaries.

| Topic | Guides |
| --- | --- |
| Architecture and execution | [Architecture](docs/ARCHITECTURE.md), [execution lifecycle](docs/execution_lifecycle.md), [checkpoints](docs/checkpoint.md) |
| Reading data | [Source coordination](docs/source_coordination.md), [source work protocol](docs/source_spmd_formal_protocol.md), [reader API](docs/base_reader.md) |
| Delivering data | [Transfer planning](docs/transfer_planning.md), [data-plane runtime](docs/dataplane_runtime.md), [coherence protocol](docs/coherence_protocol.md) |
| Resources and operators | [Resource placement](docs/resource_placement.md), [placement constraints](docs/placement_constraints.md), [worker-process operators](docs/worker_process_operators.md) |
| Observation and diagnostics | [User profiling](docs/user_profiler.md), [graph visualization](docs/graph_visualization.md) |
| Development and releases | [Contributing](CONTRIBUTING.md), [releasing](docs/releasing.md) |

## View a graph

Install the viewer dependency:

```bash
python -m pip install "fluxway[visualization]"
```

This example needs an existing `graph` and a new output directory. Export does
not execute the graph; the viewer blocks while running a local server.

```python
import fluxway

bundle = fluxway.visualize_graph(graph, "tmp/training-graph")
fluxway.view_graph(bundle)
```

See [graph visualization](docs/graph_visualization.md) for a complete graph-building
example, remote viewing, and trace correlation.
