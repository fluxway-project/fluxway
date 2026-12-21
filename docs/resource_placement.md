# Resource Placement & Scheduling

[中文版](resource_placement_zh.md)

When running a Fluxway graph on a heterogeneous multi-node cluster, **resource placement** answers two questions:
1. **Which workers must share nodes, and which must stay isolated?** (Hard constraints)
2. **Among all valid layouts, which one should Fluxway prefer?** (Ordered optimization objectives such as spreading load evenly, minimizing occupied nodes, or maximizing locality)

Responsibilities follow a Single Source of Truth split:
- **Per-worker hardware quotas** live in each SPMD's `ResourceProfile` (for example, 1 GPU and 4 CPUs per worker).
- **Cross-role topology rules and optimization priorities** live in `PlacementRecipe` (the placement policy) without repeating per-worker resource declarations.

```mermaid
flowchart LR
    G["Compiled Graph<br/>Per-SPMD worker counts + ResourceProfile"] --> S["PlacementPlanner<br/>(Constraint Solver & Multi-Objective Optimizer)"]
    R["Placement Policy (PlacementRecipe)<br/>Hard constraints + Ordered objectives"] --> S
    C["Cluster Snapshot<br/>Per-node available CPU / GPU / memory"] --> S
    S --> P["ResolvedPlacementPlan<br/>Exact (spmd_id, rank) -> node_id mapping"]
    P --> Ray["Ray PlacementGroup pinned by NodeID<br/>Start workers & attest actual nodes"]
```

---

## Example 1: Co-located Affinity + Balanced Spread (Offline Local Check)

Suppose a cluster has two 2-CPU nodes (`node-a`, `node-b`), and we need to place **2 Readers** (1 CPU each) and **2 Trainers** (1 CPU each):
- **Hard constraint**: Readers and Trainers must occupy the exact same set of nodes (`equal(support(ReaderSPMD), support(TrainerSPMD))`).
- **Priority 1 objective**: Spread Trainers as evenly as possible across nodes (`max_min(occupancy(TrainerSPMD))`).
- **Priority 2 objective**: Without weakening Priority 1, minimize total occupied nodes (`minimize(occupied_nodes)`).

The solver yields this balanced co-located topology:

```mermaid
flowchart TB
    subgraph NodeA["node-a (2 / 2 CPU used)"]
        direction LR
        R0["readers #0 (1 CPU)"]
        T0["trainers #0 (1 CPU)"]
        R0 ---|"node-local delivery"| T0
    end
    subgraph NodeB["node-b (2 / 2 CPU used)"]
        direction LR
        R1["readers #1 (1 CPU)"]
        T1["trainers #1 (1 CPU)"]
        R1 ---|"node-local delivery"| T1
    end
```

Run and verify this plan locally with an offline snapshot (does not start Ray or reserve real resources):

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

> Note: `PlacementInventory` is the offline integration entry point; `fluxway.start()` builds it automatically from your compiled graph. When two nodes are symmetric, do not assume rank 0 always lands on `node-a`.

---

## Example 2: Heterogeneous 3-Role Cluster (CPU Nodes + GPU Nodes)

Recommendation and multimodal workloads routinely combine **GPU compute nodes** with **high-memory CPU-only nodes**:
- `gpu-node-0`, `gpu-node-1`: `8 CPU + 2 GPU` each;
- `cpu-node-0`: `16 CPU + 0 GPU`.

Desired layout:
1. **Dense (4 workers, 1 GPU + 2 CPU each)** naturally lands on the two GPU nodes.
2. **Reader (4 workers, 2 CPU each)** must stay inside Dense's nodes (`subseteq(support(Reader), support(Dense))`) to avoid cross-node batch copies.
3. **SparseTable (2 workers, 8 CPU each)** stays strictly isolated from Dense (`disjoint(support(SparseTable), support(Dense))`) on the CPU-only node so large embedding tables never contend with GPU hosts.

With those two constraints plus the built-in `fw.AFFINITY_FIRST` objective, the planner materializes:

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
    GPU0 <-->|"cross-node sparse lookup / gradient return"| CPU0
    GPU1 <-->|"cross-node sparse lookup / gradient return"| CPU0
```

See [Placement Constraints & Objectives Reference](placement_constraints.md) for all selectors, constraints, elastic scaling, and optimization goals.

---

## Start a Job with a Placement Policy

On an initialized Ray cluster, pass your compiled graph and `PlacementRecipe` to `fluxway.start()`:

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

- `wait()` returns on successful completion and raises on failure; `finally` releases all reserved Ray bundles on failure or cancellation.
- Insufficient resources, unknown SPMDs, infeasible constraints, or solver timeouts fail explicitly—Fluxway never silently relaxes hard constraints.
- The controller owns one shared Ray placement group with one composite bundle per planned `NodeID` (pinned via `ray.io/node-id`). Every worker attests its actual `NodeID` on startup (IP addresses are never used as node identity).

```mermaid
sequenceDiagram
    participant C as Controller scheduler
    participant P as Planner thread
    participant R as Ray cluster
    participant D as SPMD coordinators
    participant W as Workers
    C->>R: Read cluster nodes and available resources
    R-->>C: ClusterSnapshot
    C->>P: to_thread(PlacementPlanner.resolve)
    P->>P: Solve constraints -> Optimize objectives -> Re-evaluate
    P-->>C: ResolvedPlacementPlan
    C->>R: Re-read resources and verify snapshot still holds
    C->>R: Create shared PlacementGroup pinned by NodeID
    C->>R: await pg.ready()
    R-->>C: All bundles ready
    C->>D: Start SPMDs concurrently with rank-to-bundle map
    D->>W: Spawn workers inside assigned bundles
    W-->>D: Report actual NodeID and topology
    D-->>C: Startup complete with node attestations
    C->>C: Recheck actual placement against policy -> READY
```

> Offline `resolve()` only computes a plan and reserves no Ray resources. Snapshot drift, infeasibility, timeout, or cancelled bundle waits abort cleanly and release any partial reservation.

---

## Hardware Quotas vs. Live In-Worker Objects (`SharedObjectRegistry`)

- **Cluster hardware quotas** (CPU, GPU, memory, custom accelerators) belong in `ResourceProfile`.
- **Live runtime objects** (routing tables, device meshes, open buffers) belong in `SharedObjectRegistry` and are referenced by lightweight `SharedObjectHandle` IDs rather than serialized into a placement policy.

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

- Exiting `bind_shared_object_registry(registry)` restores the previous context; integrations unable to use `with` must pair `token = set_active_shared_object_registry(registry)` with `reset_active_shared_object_registry(token)`.
- Duplicate registration, missing handles, or lookups with no active registry raise immediately.
- `unregister()` and `clear()` remove references without closing underlying objects; owners must close them explicitly, including during [operator shutdown](worker_process_operators.md).
