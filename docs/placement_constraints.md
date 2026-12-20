# Placement Constraints & Objectives Reference

[中文版](placement_constraints_zh.md)

This guide explains how to write Fluxway placement policies (`PlacementRecipe`) using concrete examples and visual diagrams—covering **worker/node selectors, hard constraints, ordered optimization goals, and elastic resource scaling**. For job startup and runtime attestation, see [Resource Placement & Scheduling](resource_placement.md).

Each logical worker is uniquely identified by `(spmd_id, rank)`. Here `rank` is a logical shard index—**not** a node ID, GPU index, or local process index. The planner (backed by OR-Tools CP-SAT) assigns every `(spmd_id, rank)` to exactly one physical node.

---

## 1. Two Distinct Types: Worker Sets vs. Node Sets

A common source of confusion is mixing up *which workers* are selected with *which physical nodes* those workers land on. Fluxway keeps these two types strictly separate:

```mermaid
flowchart LR
    W["WorkerSet<br/>e.g. workers(Trainer) = {Trainer#0, #1, #2, #3}"] -->|"support(W)<br/>which nodes host them?"| N["NodeSet<br/>e.g. {node-a, node-b}"]
    W -->|"occupancy(W)<br/>how many per node?"| V["Per-node count vector<br/>e.g. [node-a: 2, node-b: 2, node-c: 0]"]
    N -->|"cardinality(N)<br/>how many nodes total?"| K["Scalar<br/>e.g. 2 nodes"]
```

| Expression | Return Type | Plain Meaning | Example |
| --- | --- | --- | --- |
| `workers(S)` | WorkerSet | All workers across every graph instance of class `S` | `workers(DenseSPMD)` |
| `instance("left")` | WorkerSet | Workers belonging to the specific graph node `"left"` | Disambiguates two instances of the same class |
| `rank(W, 0)` / `ranks(W, (0, 1))` | WorkerSet | Workers in `W` matching the given logical rank(s) | `rank(instance("left"), 0)` |
| `all_workers()` / `union(A, B)` | WorkerSet | Every worker in the graph, or the union of two sets | `union(workers(A), workers(B))` |
| `support(W)` | **NodeSet** | Physical nodes hosting at least one worker from `W` | `support(ReaderSPMD)` |
| `union` / `intersection` / `difference` | **NodeSet** | Set algebra over physical node sets | `difference(support(A), support(B))` |
| `cardinality(N)` | Scalar | Number of physical nodes in `N` | `cardinality(support(all_workers()))` |
| `occupancy(W)` | Vector | Worker count per cluster node (including zeros) | Input to spread / pack objectives |

> Tip: When one class is added twice to a graph (e.g. `"left"` and `"right"`), `rank(workers(S), 0)` selects rank 0 from *both* instances. Use `rank(instance("left"), 0)` to select only one.

---

## 2. The Three Node-Set Hard Constraints

Every top-level hard constraint **must hold simultaneously**; otherwise the solver raises `PlacementInfeasibleError` and never silently relaxes rules.

```mermaid
flowchart TB
    subgraph EqualBox["equal(A, B): use the exact same set of nodes"]
        direction LR
        EA["node-a: A + B"]
        EB["node-b: A + B"]
    end
    subgraph SubBox["subseteq(A, B): every node running A must also run B"]
        direction LR
        SA["node-a: A + B"]
        SB["node-b: B only (allowed)"]
    end
    subgraph DisjBox["disjoint(A, B): never place A and B on the same node"]
        direction LR
        DA["node-a: A only"]
        DB["node-b: B only"]
    end
```

You can also compare scalars with `equal(x, y)` and `less_equal(x, y)` (for example, capping total occupied nodes with `less_equal(cardinality(support(all_workers())), 2)`), and combine constraints using `all_of`, `any_of`, and `negate`.

### Worked Example: Separate Ranks Across Nodes + Align Two Instances

Suppose `TaskSPMD` (2 ranks, 1 CPU each) is added as two graph instances `"left"` and `"right"` on two 2-CPU nodes (`node-a`, `node-b`):
- Constraint 1: `disjoint(support(rank(left, 0)), support(rank(left, 1)))` → put `left #0` and `left #1` on different nodes.
- Constraint 2: `equal(support(left), support(right))` → place `right` on the exact same two nodes as `left`.

```mermaid
flowchart TB
    subgraph NA["node-a (2 / 2 CPU)"]
        L0["left #0"] --- R0["right #0"]
    end
    subgraph NB["node-b (2 / 2 CPU)"]
        L1["left #1"] --- R1["right #1"]
    end
```

Offline executable check (no Ray actors started):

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

## 3. Objectives: Spread (`max_min`) vs. Pack (`maximize_majorization`) & Priority Chains

When multiple valid layouts exist, `lexicographic(first, second, ...)` optimizes them in strict priority order: it finds the optimum for `first`, locks that optimum, and optimizes `second` only among tied best solutions—later goals **never trade away** earlier goals.

Compare the two core distribution objectives on **4 workers across two 4-CPU nodes**:

```mermaid
flowchart LR
    subgraph Spread["max_min(occupancy(W)): Spread Evenly"]
        direction TB
        S1["node-a: 2 workers"]
        S2["node-b: 2 workers"]
        SN["Counts [2, 2]: avoids single-node hotspots"]
    end
    subgraph Pack["maximize_majorization(occupancy(W)): Pack Tightly"]
        direction TB
        P1["node-a: 4 workers"]
        P2["node-b: 0 workers (left idle)"]
        PN["Counts [4, 0]: minimizes cross-node traffic / saves nodes"]
    end
```

| Objective | Effect | Typical Use |
| --- | --- | --- |
| `minimize(x)` / `maximize(x)` | Minimize or maximize a scalar | Minimize occupied nodes: `minimize(cardinality(support(all_workers())))` |
| `max_min(v)` | **Spread evenly**: sort counts ascending and maximize from the smallest upward | Balance load across nodes, prevent hotspots |
| `maximize_majorization(v)` | **Pack tightly**: sort counts descending and maximize the largest entries first | Consolidate related workers onto fewer nodes |

### Built-In Preset: `AFFINITY_FIRST`

Most heterogeneous jobs can simply pass `objective=fw.AFFINITY_FIRST` instead of crafting a custom objective chain. Its ordered priorities are:
1. Fairly scale elastic resources for SPMDs participating in node-affinity constraints, then isolated SPMDs.
2. Minimize total occupied cluster nodes.
3. Concentrate target occupancy.
4. Maximize affinity coverage and co-located worker pairs.
5. Minimize leftover cluster resource fragmentation.

> `AFFINITY_FIRST` derives node-affinity relations directly from your recipe's `constraints`—no separate relation registry is required.

---

## 4. Elastic Resource Scaling (`ResourceScale`) & Quota Accounting

Beyond a fixed minimum `base` quota, an SPMD can declare `ResourceScale`: **when spare cluster CPU/memory exists, the planner adds the same integer number of scale steps `q` (`0 <= q <= max_steps`) to every worker of that instance**, yielding `base + q * step`.

`ray_component_limits` are reserved on top of `base + q * step` for Ray runtime components (excluded from `resources_at(q)`, included in `placement_resources_at(q)`). Use exact integers or `Decimal` values (memory in bytes)—floats are rejected.

```mermaid
flowchart LR
    B["Base quota<br/>1 CPU"] --> S["+ Scale step q=1 (step=1 CPU)<br/>resources_at(1) = 2 CPU"]
    S --> R["+ Ray component limit (0.25 CPU)<br/>placement_resources_at(1) = 2.25 CPU"]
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

Resource accounting helpers:
- `resource_usage(W, "CPU")`: total allocated CPU for selected workers (including `ray_component_limits`).
- `resource_capacity(N, "CPU")`: total CPU capacity across nodes in `N`.
- `allocated_quanta(W)`: sum of scale steps granted across selected instances (counted once per instance, not per rank).
- `weighted_dominant_share(W)`: vector objective for weighted fair elastic scaling (objective only, not a scalar hard constraint).
- `resource_fragmentation()`: scalar fragmentation metric for constraints or minimization.

---

## 5. Solver Model & Strict Failure Semantics

- Internally, the compiler lowers frozen expressions into binary CP-SAT variables `x[w, n]`, enforcing `sum_n x[w, n] = 1` (each worker lands on exactly one node) and ensuring per-node resource allocations (including coordinator reservations and `ray_component_limits`) never exceed node capacity.
- After solving, an independent evaluator re-verifies every constraint against the materialized plan.
- Unsupported expressions, unknown classes or instances, out-of-range ranks, infeasibility (`PlacementInfeasibleError`), and timeouts (`PlacementSolveTimeoutError`) always fail explicitly without silently relaxing constraints or switching placement strategies.
