# Fluxway

[English](README.md)

**面向异构大规模集群的、开源且框架无关的 MPMD-over-SPMD 分布式编排框架。**

当训练或推理超越同构 SPMD（PB 级推荐稀疏表、全模态分离流水线、RLHF 多角色协同），纯 SPMD 框架（Megatron / TorchTitan / MaxText）会撞墙，手写 Ray Actor / RPC 胶水难以维护，而 Pathways 类闭源方案又绑定单一厂商与单框架栈。Fluxway 将不同资源规格与后端的 SPMD 工作组编译为同一张计算图，一次补齐异构编排缺失的底层能力：

- **异构多框架同图混编**：自由组合 CPU/GPU 池与 **JAX、PyTorch、CuPy、DLPack、原生 C++ 扩展**，用 `@spmd` 或零侵入 `bind_spmd` 直接包装现有 Python 类。
- **代数跨 Mesh `M:N` 路由与镜像回传**：原生处理不匹配并行度重分片、Ragged 张量与整单元路由，通过 `SymmetryReceipt` 自动回传查询结果与稀疏梯度，告别手写索引簿记。
- **声明式约束求解放置**：用 `PlacementRecipe` 声明节点亲和约束与优先级目标，由 OR-Tools 自动求解最优集群拓扑，替代手工维护 PlacementGroup。
- **有界异步流水与软件 MESI 一致性**：显式声明流水深度、阶段依赖与背压，由端点本地软件 MESI 协议管理 `readonly` / `writable` / `donate` 张量生命周期。
- **2PC 异构检查点与闭环可观测**：`LogicalWorkLedger` + 两阶段事务原子提交数据进度与 Orbax / SafeTensors / Lance 稀疏表（支持改拓扑不丢不重恢复），并打通 Model Explorer 编译图与 HLC 同步 Perfetto 分布式轨迹。

**总结**：保留写普通 Python 算子的简洁度，即可获得跨框架异构编排、最优拓扑放置、弹性事务恢复与全链路可观测的工业级 MPMD 运行时。立即看下方 **30 秒上手**，或直接体验端到端 **[推荐训练完整示例](fluxway/example/recommendation/README_zh.md)**。

---

## 30 秒快速上手

下面的最小示例将 **4 个 CPU 预处理工作进程** 连接到 **2 个 GPU 训练工作进程**，声明 `4 -> 2` 跨 Mesh 分片传输、同节点亲和放置策略，并编译为一张 Fluxway 计算图：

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
        # 算子内可自由接入 JAX / PyTorch / DLPack / 原生 C++ 扩展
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

---

## 安装

Fluxway 支持 **Python 3.12–3.14**（与 Ray 支持的 Python 版本范围一致）。

### 正式版（PyPI）

```bash
pip install fluxway
# 按需安装可选依赖（如 jax、torch、profiler、visualization、cuda12x/cuda13x）
pip install "fluxway[jax,profiler,visualization]"
```

### Nightly 每日构建版

1. **`pip` + PEP 503 `--find-links` 索引（推荐）**——无需关心 wheel 文件名，自动解析最新 nightly 并校验 SHA256 哈希：

   ```bash
   pip install --pre -f https://github.com/fluxway-project/fluxway/releases/download/nightly/index.html fluxway
   # 附带可选依赖
   pip install --pre -f https://github.com/fluxway-project/fluxway/releases/download/nightly/index.html "fluxway[jax,profiler]"
   ```

2. **`uv`**：

   ```bash
   uv pip install --prerelease=allow -f https://github.com/fluxway-project/fluxway/releases/download/nightly/index.html fluxway
   ```

3. **直接从 Git 安装（`main` 分支或固定 commit SHA）**——适合写入 `requirements.txt` / `pyproject.toml`：

   ```bash
   pip install "fluxway @ git+https://github.com/fluxway-project/fluxway.git@main"
   # 锁定 commit 并附带可选依赖
   pip install "fluxway[jax] @ git+https://github.com/fluxway-project/fluxway.git@<commit-sha>"
   ```

4. **直接下载 Wheel 并校验校验和**——从 [`nightly` GitHub Release](https://github.com/fluxway-project/fluxway/releases/tag/nightly) 下载 `.whl` 与 `SHA256SUMS.txt`，执行 `sha256sum -c SHA256SUMS.txt` 校验后安装。

5. **Docker 镜像**——参考 [docker/README_zh.md](docker/README_zh.md) 构建 `base`、`dev`、`jax`、`torch`、`recommendation` 分层镜像。

## 文档

从[文档总览](docs/README_zh.md)开始。复杂流程的时序图标明并发调用、屏障、取消和提交边界。

| 主题 | 文档 |
| --- | --- |
| 架构与执行 | [架构](docs/ARCHITECTURE_zh.md)、[执行生命周期](docs/execution_lifecycle_zh.md)、[检查点与恢复](docs/checkpoint_zh.md) |
| 数据读取 | [来源协调](docs/source_coordination_zh.md)、[来源任务协议](docs/source_spmd_formal_protocol_zh.md)、[读取接口](docs/base_reader_zh.md) |
| 数据交付 | [传输计划](docs/transfer_planning_zh.md)、[数据面运行时](docs/dataplane_runtime_zh.md)、[一致性协议](docs/coherence_protocol_zh.md) |
| 资源与算子 | [资源放置与调度](docs/resource_placement_zh.md)、[放置约束与优化参考](docs/placement_constraints_zh.md)、[工作进程算子](docs/worker_process_operators_zh.md) |
| 观察与诊断 | [用户性能分析](docs/user_profiler_zh.md)、[计算图可视化](docs/graph_visualization_zh.md) |
| 开发与发布 | [贡献指南](CONTRIBUTING_zh.md)、[版本发布](docs/releasing_zh.md) |

## 查看计算图

安装查看器依赖：

```bash
python -m pip install "fluxway[visualization]"
```

下例需要已构建的 `graph`，输出目录必须尚不存在。导出不启动图执行，查看器会阻塞运行本地服务器。

```python
import fluxway

bundle = fluxway.visualize_graph(graph, "tmp/training-graph")
fluxway.view_graph(bundle)
```

完整构图示例、远程查看和轨迹关联见[计算图可视化](docs/graph_visualization_zh.md)。
