# Fluxway 架构

英文版见 [ARCHITECTURE.md](ARCHITECTURE.md)。

Fluxway 将算子声明编译为计算图，分配工作进程，协调执行与恢复。控制面决定何时允许执行，数据面传递执行所需的张量。

图中一个 SPMD 节点表示一组在网格上运行相同程序的工作进程，边连接算子输出与输入。

```mermaid
sequenceDiagram
    participant A as 应用
    participant G as 编译图
    participant C as 控制器
    participant D as 协调器组
    participant W as 工作进程组
    participant T as 数据面
    A->>G: 构建声明并编译依赖、路由和资源
    G-->>A: 不可变图及各 SPMD 投影
    A->>C: await start(图、放置策略)
    C->>D: 分配资源、创建角色并登记拓扑
    D->>W: 安装编译投影
    W-->>C: 经协调器汇总就绪状态
    opt 请求恢复
        C->>D: 并发恢复全部已选状态
        D->>W: 恢复组件，保持执行门关闭
        W-->>C: 经协调器确认恢复完成
    end
    C->>D: 激活执行并按需启动来源
    C->>D: 为受控执行交付有限准入
    C-->>A: GraphExecution
    loop 获准的执行步骤
        W->>W: 调用算子
        W->>T: 发布张量
        T-->>W: 接收准入与邮箱交付完成
        W-->>C: 经协调器报告进度或排空
    end
    A->>C: await wait() 或 cancel()
    C->>D: 终止清理并回收角色和资源
    C-->>A: 完成、取消或失败
```

图示普通张量路径并聚合多级确认；协调器和工作进程调用保持并发，获准工作可能在 `start()` 返回前开始。协议空帧等分支与统一交付屏障见[数据面运行时](dataplane_runtime_zh.md)。详细屏障与异常边界见[执行生命周期](execution_lifecycle_zh.md)。

## 分层架构

Fluxway 划分为五个职责明确的平面：

1. **控制平面 (Control Plane)**：负责全局计算图编译、放置优化、生命周期协调、数据摄取布局以及分布式检查点事务。
2. **协调平面 (Coordinator Plane)**：监督各个 SPMD 网格，协调步进同步、流控信用（Credit）与工作进程健康状态。
3. **工作进程平面 (Worker Plane)**：执行分片后的用户算子，管理本地微步流水线、输入汇聚组装与本地状态持久化。
4. **数据与传输平面 (Data / Transport Plane)**：负责点对点（P2P）张量交付、MESI 缓存一致性、数据帧批处理、两阶段端点交换以及可插拔传输载体（`AxonDataPlane`、`RayPlasmaDataPlane`、按需加载的 `RayRdtDataPlane` 与 `LocalWorkerDataPlane`）。
5. **观测、分析与横切基础设施 (Observability, Diagnostics, Profiling & Cross-Cutting Plane)**：提供全周期常驻三层监控（`fluxway.monitoring`）、非阻塞操作系统信号捕获与退出归因、HLC 混合逻辑时钟同步的 Perfetto 跟踪，以及动态资源绑定。

```mermaid
flowchart TB
    subgraph ControlPlane["控制平面 (Control Plane)"]
        direction TB
        CP_Ctrl["ControlPlaneController / Controller<br/>(全局主控协调器与生命周期中心)"]
        CP_FSM["ControllerStateMachine (状态机)<br/>与 BoundedEffectScheduler (纯状态归约/有界效应调度)"]
        CP_SPMD["SPMDManager 与 SPMDHandle<br/>(SPMD 网格拓扑与协调器生命周期)"]
        CP_Sched["PlacementPlanner 与 ClusterPlacementScheduler (PlacementGroupManager)<br/>(基于 PlacementRecipe 求解与 STRICT_SPREAD 绑定)"]
        CP_HBFc["CoordinatorHeartbeatMonitor<br/>与 FlowControlManager (健康检测与全局流控)"]
        CP_Ing["IngestionLayoutPlanningComponent<br/>与 SourceProgressSupervisor (专用 AsyncIOThreadLoop 规划)"]
        CP_Ledger["LogicalWorkLedger 与 AlgebraicLayoutCompiler<br/>(逻辑任务账本、租约、确认前沿与编译布局)"]
        CP_Ckpt["FluxwayCheckpointer 与 CheckpointRepository<br/>(两阶段事务: STAGED -> COMMIT_DECIDED -> COMMITTED)"]
        CP_CkptReg["CheckpointComponentRegistry 与保留协调器<br/>(SafeTensors, Orbax, WorkerLocal/Pickle, Inline)"]
        
        CP_Ctrl --- CP_FSM
        CP_Ctrl --> CP_SPMD
        CP_Ctrl --> CP_Sched
        CP_Ctrl --> CP_HBFc
        CP_Ctrl --> CP_Ing
        CP_Ing --> CP_Ledger
        CP_Ctrl --> CP_Ckpt
        CP_Ckpt --> CP_CkptReg
    end

    subgraph CoordinatorPlane["协调平面 (Coordinator Plane - 按 SPMD 划分)"]
        direction TB
        DR_Coordinator["SPMDCoordinator (Ray 角色)<br/>(SPMD 网格监督者与准入协调中心)"]
        DR_FSM["CoordinatorStateMachine (状态机)<br/>与 BoundedEffectScheduler"]
        DR_Exec["RayWorkerExecutor<br/>与 CoordinatorComponentRegistry (工作进程执行代理)"]
        DR_Credit["CreditManager (信用窗口/边)<br/>与 SPMDSynchronizer (MaxRankStepSkewSyncPolicy 步进防倾斜同步)"]
        DR_Mon["CoordinatorCheckpointOrchestrator<br/>与 CoordinatorHeartbeatReporter (快照编排与就绪聚合)"]
        
        DR_Coordinator --- DR_FSM
        DR_Coordinator --> DR_Exec
        DR_Coordinator --> DR_Credit
        DR_Coordinator --> DR_Mon
    end

    subgraph WorkerPlane["工作进程/执行平面 (Worker / Execution Plane - 按分片/Rank划分)"]
        direction TB
        WK_Worker["SPMDWorker (Ray 角色)<br/>(算子分片执行实体)"]
        WK_Lifecycle["WorkerExecutionLifecycle<br/>与 StepAdmissionState (步骤准入状态与执行门)"]
        WK_SourcePipe["SourcePipelineMaintenance<br/>与 SourceExecutionScope (来源流水维护与租约确认)"]
        WK_PlanExec["LocalStepPlanExecutor 与 LocalStepPlan<br/>(微步流水: 等待输入 -> 用户调用 -> 提交 -> 发送 -> 等待完成)"]
        WK_Mailbox["WorkerMailbox (张量邮箱)<br/>(步骤栅障 OperatorInputBarrier 与依赖条件裁决)"]
        WK_Assemble["LocalInputPrepareRuntime 与 assembly/<br/>(buffer_domain、shard_ops、sinks、coordinator、strategies)"]
        WK_OpMgr["OperatorManager 与 ExecutionLayoutResolver<br/>(算子分发、实例管理与参数准备)"]
        WK_UserCall["UserCallableExecutor (进程内算子通道)<br/>与 WorkerProcessCallRuntime (BaseReader/独立进程算子)"]
        WK_Ckpt["WorkerCheckpointCoordinator<br/>与 CheckpointActivity (本地状态持久化保存/恢复)"]
        
        WK_Worker --> WK_Lifecycle
        WK_Lifecycle --> WK_SourcePipe
        WK_SourcePipe --> WK_PlanExec
        WK_Mailbox --> WK_Assemble
        WK_Assemble --> WK_PlanExec
        WK_PlanExec --> WK_OpMgr
        WK_OpMgr --> WK_UserCall
        WK_Worker --> WK_Ckpt
    end

    subgraph DataPlane["数据与传输平面 (Data / Transport Plane - 点对点高性能传输)"]
        direction TB
        DP_Out["LocalWorkerDataPlane<br/>与 BatchingDataPlaneExecutor (出站数据面与批处理调度)"]
        DP_Coherence["CoherenceDirectory (端点本地 MESI 目录)<br/>与 CoherenceSequencer (主体排序与消费租约)"]
        DP_Retire["CoherenceAdmissionRuntime 与 BatchRetireRuntime<br/>(多目标原子发布、并发入队与子回执跟踪)"]
        DP_Routing["CompiledSendPlan 与 CompiledTensorRoute<br/>(Dense 规则、Sparse/MoE 稀疏、Replicated 广播、Unit 单元)"]
        DP_Wire["TransportTensor ABI 与 TransportFrame 封包协议<br/>(位打包状态标志、数据帧头、DLPack 内存段)"]
        DP_Distrib["AsyncDataDistributor 与 TransportReceiver<br/>(聚合传输组 AggregatedTransportGroup)"]
        DP_Backends["fluxway.rpc 分层传输插件:<br/>AxonDataPlane、RayPlasmaDataPlane、RayRdtDataPlane（按需）、Local"]
        DP_Kernels["数据汇聚与帧表内核<br/>(FrameTableKernel、Numba JIT 内核、RaggedTensor)"]
        
        DP_Out --> DP_Coherence
        DP_Coherence --> DP_Retire
        DP_Retire --> DP_Routing
        DP_Routing --> DP_Wire
        DP_Wire --> DP_Distrib
        DP_Distrib --> DP_Backends
        DP_Backends --> DP_Kernels
    end

    subgraph CrossCutting["观测、监控、性能分析与横切基础设施 (Cross-Cutting Plane)"]
        direction LR
        CC_Mon["fluxway.monitoring 常驻监控系统<br/>(Controller/Coordinator/WorkerMonitorRuntime、AnomalyEngine、<br/>MonitorSinkRegistry: Ray Metrics / JSONL Spool / OTLP / Kafka)"]
        CC_Diag["fluxway.diagnostics 诊断系统<br/>(prepare_worker_runtime_env 启动注入、Ray SIGTERM 拦截、<br/>非阻塞管道守护输出、进程退出归因)"]
        CC_Prof["fluxway.profiler 性能分析系统<br/>(ProfilerRuntimeFactory、PerfettoTraceWriter、<br/>HLC 混合逻辑时钟同步、分层跟踪作用域)"]
        CC_Res["fluxway.common 基础构件<br/>(SharedObjectRegistry 动态资源、LogicalPartitionBinding 分片绑定、msgpack_codec)"]
    end

    %% Inter-plane control and supervision flows
    CP_SPMD ==>|"监督协调器并下发计算图投影"| DR_Coordinator
    CP_Sched -.->|"分配 Ray 放置组"| DR_Coordinator
    DR_Exec ==>|"监督工作进程并转发控制准入"| WK_Lifecycle
    DR_Credit -.->|"管理阶段信用与防倾斜上限"| WK_SourcePipe
    WK_SourcePipe -.->|"异步来源确认与步进汇报"| CP_Ledger
    WK_Ckpt -.->|"组件清单与两阶段提交许可"| CP_Ckpt
    DR_Mon -.->|"协调器与工作进程就绪及遥测"| CP_HBFc

    %% Worker to Data Plane flows
    WK_PlanExec ==>|"1. 发布输出张量 (SEND_OUTPUT)"| DP_Out
    DP_Backends ==>|"2. 点对点传输 (Axon / Ray) 至远端工作进程"| WK_Mailbox
    WK_PlanExec -.->|"3. 归还消费租约与退役通知 (InputGrant / MESI)"| DP_Coherence

    %% Cross-cutting observability
    CC_Diag -.-|"信号拦截与退出归因"| WorkerPlane
    CC_Prof -.-|"Perfetto 追踪与 HLC 时钟同步"| WorkerPlane
    CC_Prof -.-|"追踪载体上下文"| DataPlane
    CC_Res -.-|"运行时句柄与 DLPack 设备上下文"| WorkerPlane

```

### 各平面核心组件与职责划分

#### 1. 控制平面 (`fluxway.control_plane`)
- **主控制器与生命周期中心**：`ControlPlaneController` / `Controller` 担任全局编排中心。`ExecutionLifecycle` 严格把控启动、恢复、排空（Drain）、检查点事务、准入下发以及故障传播的执行顺序。
- **纯状态机与效应调度器**：`ControllerStateMachine` (`ControllerFSM`) 以纯状态转移归约集群状态。外部副作用由 `BoundedLifecycleEffectScheduler` 在有界容量通道中调度（`ASYNC` 处理可等待 I/O，`THREAD` 处理阻塞调用，`PROCESS` 处理 CPU 密集型编译）。
- **SPMD 与协调器管理**：`SPMDManager` 与 `SPMDHandle` 维护 SPMD 网格拓扑，负责协调器（`SPMDCoordinator`）角色的创建、拓扑注册与生命周期管理。
- **放置求解与资源调度**：`PlacementPlanner` 求解多维约束与按优先级排序的目标（`PlacementRecipe`），通过 `PlacementGroupManager` 与 `ClusterPlacementScheduler` 将其映射为带有 `STRICT_SPREAD` 绑定的 Ray 异构放置组（Placement Group）。
- **健康监测与全局流控**：`CoordinatorHeartbeatMonitor` 汇总协调器就绪心跳并监控节点存活；`FlowControlManager` 管理全局步进准入边界与缓冲区配额。
- **数据源规划与账本管理**：`IngestionLayoutPlanningComponent` 将数据扫描与布局规划隔离在专用 `AsyncIOThreadLoop` 中，`SourceProgressSupervisor` 按事件驱动补窗，`LogicalWorkLedger` 维护任务纪元、租约、确认前沿与提交切点，`AlgebraicLayoutCompiler` 编译输出 `CompiledIngestionLayout` 与 `WorkerCompiledLayout`。
- **检查点事务编排**：`FluxwayCheckpointer` 与 `CheckpointRepository` 协调两阶段提交事务（`STAGED` -> `COMMIT_DECIDED` -> `COMMITTED` / `ABANDONED`）。`CheckpointRetentionCoordinator` 负责版本保留与清理，`CheckpointComponentRegistry` 集成可插拔状态组件（`SafeTensors`、`Orbax`、`CloudpickleCheckpointComponent`、`InlineCheckpointComponent`）。

#### 2. 协调平面 (`fluxway.spmd_runtime.coordinator`)
- **SPMD 协调器角色**：`SPMDCoordinator` 作为单个 SPMD 网格节点的协调根节点。
- **协调器状态机**：`CoordinatorStateMachine` (`CoordinatorFSM`) 负责本地网格状态转移，通过 `BoundedLifecycleEffectScheduler` 调度执行副作用。
- **工作进程代理执行**：`RayWorkerExecutor` 与 `CoordinatorComponentRegistry` 向工作进程下发计算图投影并转发控制准入。
- **流控信用管理**：`CreditManager` 跟踪跨阶段依赖缓冲区（`CreditWindow`、`CreditEdge`、`UpstreamCreditState`），防止缓冲区无限膨胀。
- **步进同步与防倾斜**：`SPMDSynchronizer` 基于 `MaxRankStepSkewSyncPolicy` 协调网格内部各 rank 的步进推进。通过 `SPMDConfig.max_rank_step_skew` 约束最快与最慢 rank 之间已完成步数的最大差值：`0` 表示严格步进锁定（Lockstep），`N > 0` 则允许领先 rank 最多超前完成 `N` 步，超出后暂停准入调度。该 rank 级防倾斜同步约束完全独立于算子流水线深度与跨 SPMD 信用窗口。支持通过 `@spmd(max_rank_step_skew=...)` 静态声明，或通过 `bind_spmd(..., max_rank_step_skew=...)` 动态配置：

  ```python
  @spmd(max_rank_step_skew=0)  # RecsysBackboneTrain：集合通信严格同步
  class RecsysBackboneTrain:
      ...

  @spmd(max_rank_step_skew=2)  # Input：允许有限步数超前
  class Input:
      ...
  ```
- **局部快照与健康聚合**：`CoordinatorCheckpointOrchestrator` 在检查点期间编排本地工作进程状态快照；`CoordinatorHeartbeatReporter` 通过 `PeriodicAsyncLoop` 在协调器事件循环上非阻塞聚合工作进程健康与就绪状态。

#### 3. 工作进程/执行平面 (`fluxway.spmd_runtime.worker`)
- **SPMD 工作进程实体**：`SPMDWorker` 对应 SPMD 网格物理坐标上的分片工作节点，执行具体算子计算。
- **执行生命周期与门控**：`WorkerExecutionLifecycle` 管理工作进程运行阶段，通过 `StepAdmissionState`（`AdmissionAction`、`AdmissionDecision`）严格控制执行门开关。
- **数据源流水维护**：`SourcePipelineMaintenance` 与 `SourceExecutionScope` 维护工作进程的待执行步进队列，在额度与流水深度允许时入队；`SourceWorkRuntime` 与 `SourceAcknowledgementRuntime` 异步确认租约并上报 ACK。
- **本地步骤流水线执行器**：`LocalStepPlanExecutor` 驱动算子五阶段微步流水线：
  1. `WAIT_INPUTS`：等待所需张量帧抵达 `OperatorMailbox` 并满足 `OperatorInputBarrier` 栅障或直接本地就绪条件。
  2. `CALL_USER`：准备算子入参并调用用户函数。
  3. `COMMIT`：提交算子输出与状态变更。
  4. `SEND_OUTPUT`：将生成张量提交至出站数据面传输队列。
  5. `AWAIT_SEND`：确认传输载体接收端已完成准入。
- **算子邮箱、直接落地与输入组装**：基于统一 `OperatorMailbox` 抽象，严格区分 `DirectLocalMailbox`（面向 `local_only` 边的零锁直通入站）与 `DelegatedWorkerMailbox`（委托 `WorkerMailbox` 处理分布式步进栅障与依赖裁决）。分层包 `fluxway/spmd_runtime/worker/assembly/`（`buffer_domain.py`、`shard_ops.py`、`sinks.py`、`coordinator.py`、`strategies.py`）作为单一事实来源，统一提供可变暂存缓冲域、分片与来源索引操作、多态 `TargetBufferSink`（`ContiguousSliceSink`、`IndexedScatterSink`）、`TargetBufferAssembler` 预接收切片预留、跨生产者 `global_shape` 共识校验以及静态、动态转静态与融合转动态装配。
- **算子管理与分发**：`OperatorManager` 与 `ExecutionLayoutResolver` 负责算子实例管理、生命周期挂钩以及依赖路由解析。
- **执行通道划分**：`UserCallableExecutor` 在进程内通道（`UserCallableDispatchMode`）运行用户算子；对于需要进程隔离的算子（如 `BaseReader`、`GrainReader`），由 `WorkerProcessCallRuntime` 调度独立子进程算子（Worker Process Operators）。
- **本地状态持久化与执行诊断**：`WorkerCheckpointCoordinator` 与 `CheckpointActivity` 负责在检查点切点处保持执行门关闭并持久化本地组件状态；`fluxway.spmd_runtime.worker.diagnostics` 提供无副作用的执行停滞与等待状态诊断快照。

#### 4. 数据与传输平面 (`fluxway.transport` 与 `fluxway.rpc`)
- **出站数据面与批处理**：`LocalWorkerDataPlane` 与 `BatchingDataPlaneExecutor` 将出站张量帧聚合成批次进行高效传输。
- **MESI 缓存一致性子系统**：
  - `CoherenceDirectory`：端点本地 MESI 目录，跟踪条目状态（`Modified`、`Exclusive`、`Shared`、`Invalid`）。
  - `CoherenceSequencer`：负责主体纪元准入与意图排序，严格解耦交付流水线（Delivery Pipeline）推进与底层资源退役回收（Resource Retirement），以 Ticket 级精确仲裁并发消费租约（`ConsumerLease`）。
  - `CoherenceAdmissionRuntime` 与 `CoherenceBatchRetireRuntime`：负责多目标发布的原子准入、并发入队以及子回执（Receipt）跟踪管理。
  - `ParentGrantReturnRuntime`：在发布退役时向上游生产者归还输入授权。
- **编译路由与分片方案**：`CompiledSendPlan`、`CompiledAssemblePlan` 与 `CompiledTensorRoute` 编译并降低逻辑分片规约：Dense（规则切分）、Sparse（哈希/MoE 路由）、Replicated（广播复制）与 Unit（单元路由）。
- **线协议与物理传输载体**：
  - 规范 ABI：集成 DLPack 的 `TransportTensor`。
  - 封包格式：带有位打包状态标志（`entry_state_flags`）的 `TransportFrame`、`TransportFrameEnvelope` 与 `TransportFrameHeader`。
  - 传输分发器：`AsyncDataDistributor`、`TransportReceiver` 与 `AggregatedTransportGroup`。
  - 传输插件（`fluxway.rpc`，经 `DataPlaneRegistry` 与两阶段端点交换统一管理）：
    - `AxonDataPlane` / `AxonServerEndpoint`：独立点对点 UCX/RDMA 传输主干，原生支持 CPU/CUDA 内存、零 pickle `invoke_raw` 帧头、接收端 RNDV `memory_policy` 直接落地与严格本地落盘边界语义。
    - `RayPlasmaDataPlane`：基于 Ray Actor RPC 与 Plasma Object Store 的传输载体，接收端经 `UnifiedExternalSegmentResolver` 原生异步解析引用。
    - `RayRdtDataPlane` 与 `fluxway.rpc.transports.ray.rdt`（可选、按需延迟加载）：单边 Ray Direct Transport（`nixl`、`cuda_ipc`）图边插件及外部生态入口/出口桥接适配器（`bridge.py`）。
    - `LocalWorkerDataPlane`：同进程直通传输载体。
  - 高性能汇聚内核：`FrameTableKernel`、`ragged.py` 以及用于加速帧表拼接的 Numba JIT 内核。

#### 5. 观测、监控、性能分析与横切基础设施 (`fluxway.monitoring`、`fluxway.diagnostics`、`fluxway.profiler`、`fluxway.common`)
- **常驻运行时监控 (`fluxway.monitoring`)**：覆盖 Worker、Coordinator 与 Controller 的低开销监控系统。默认按 SPMD 聚合后向 `ray.util.metrics` 上报低基数指标，摘要随现有心跳一起携带（稳态无新增 RPC、无 GPU 同步），明细与事件通过有界异步队列 `AsyncBatchDispatcher` 批量导出到可插拔后端（`JsonlSpoolConfig`、`OtlpExporterConfig`、`KafkaExporterConfig`），并对外提供 `fw.metrics` 以及 `GraphExecution.health()` / `telemetry()` / `anomalies()` / `events()` / `inspect_ray_state()` 查询接口。详见[监控与可观测性](monitoring_zh.md)。
- **非阻塞诊断与信号捕获**：`prepare_worker_runtime_env` 向 Ray 工作进程注入 `worker_process_setup_hook`，拦截 Ray SIGTERM 处理，通过非阻塞管道（`os.pipe()` 配合 `os.set_blocking(..., False)`）向后台守护输出线程（`_SignalEventEmitter`）投递事件，避免在信号处理上下文中执行阻塞 I/O；`report_actor_exit` 精准归因外部驱逐与抢占。
- **高精分布式 Profiler**：`ProfilerRuntimeFactory` 与 `PerfettoTraceWriter` 输出 Perfetto `.pftrace` 跟踪文件与 Google Model Explorer 计算图，基于混合逻辑时钟（`TraceClockSource` HLC）对齐多节点时间戳，提供分层跟踪作用域（`async_scope`、`function_scope`）和由 `scope().launched()` 显式标记的用户发射边界。
- **动态资源注册中心**：`SharedObjectRegistry` 与 `LogicalPartitionBinding` 在运行时跨分片绑定动态资源句柄（`SharedObjectHandle(namespace, resource_id)`）。
- **张量后端注册表与序列化**：`TensorBackendRegistry`（`fluxway.common.tensor.backend.registry`）统一管理可插拔张量后端（PyTorch、Hybrid、JAX），支持零拷贝 DLPack 桥接与 `SPMDConfig` 快速失败校验；`msgpack_codec.py` 负责事务清单与持久化元数据的二进制序列化。

## 构建并检查计算图

下面是完整的本地例子，无需启动 Ray。依赖边将生产端的 `value` 输出连接到消费端的 `item` 输入。

```python
import fluxway as fw


@fw.spmd(
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(1,),
)
class Producer:
    @fw.operator(
        name="produce", output_sharding={"value": {"type": "static", "axis": []}}
    )
    def produce(self) -> dict[str, int]:
        return {"value": 1}


@fw.spmd(
    resource_profile=fw.ResourceProfile(base={"CPU": 1}),
    mesh_axis_names=("data",),
    mesh_axis_shapes=(1,),
)
class Consumer:
    @fw.operator(
        name="consume", input_sharding={"item": {"type": "static", "axis": []}}
    )
    def consume(self, item: int) -> None:
        self.last_value = item


builder = fw.GraphBuilder()
builder.add_node("source", Producer)
builder.add_node("sink", Consumer)
builder.add_func_edge(
    "source", "produce", "sink", "consume", tensor_map={"value": "item"}
)
graph = builder.build("two-operators")
compiled = graph.require_compiled_graph()

assert len(compiled.dependencies) == 1
assert graph.nodes["source"].spmd_config.graph_view is compiled.spmd("source")
assert compiled.spmd("source").outgoing[0] is compiled.dependencies[0]
```

两个身份检查引用的都是同一份编译结果。工作进程和传输规划使用这份图的投影，不各自构造另一份元数据。例子只检查构图，不调用算子；执行方法见[执行生命周期](execution_lifecycle_zh.md#使用方式)。

## 运行时职责

编译图是 SPMD 声明、算子身份、依赖、张量传输、资源清单和工作进程路由的唯一来源。工作进程接收不可变的图投影，不重建分片或张量身份。

| 对象 | 负责的工作 |
| --- | --- |
| 控制器 | 图生命周期、资源放置、协调器、心跳、排空、检查点编排与故障传播 |
| 协调器 | 监督工作进程，转发控制命令 |
| 工作进程 | 本地执行、准入、待执行步骤、传输交付和本地计划 |
| `ExecutionLifecycle` | 启动、恢复、准入交付、检查点后继续执行及故障处理的顺序 |

协调器心跳只报告就绪情况，不授权开始执行。详细状态流见[执行生命周期](execution_lifecycle_zh.md)。

控制器和协调器使用纯状态转移：锁内只提交状态与失败记录，释放锁后才执行外部操作。来源进度由唯一的监督器管理；终止清理和工作进程资源释放各自复用同一个异步结果，重复请求不会创建重复任务。

`BoundedLifecycleEffectScheduler` 以有界队列和固定数量的执行任务处理外部操作。同一排序键串行，不同键在容量内并发；队列满时抛出异常。真正可等待的输入输出使用 `ASYNC`，短阻塞调用或释放 GIL 的调用使用 `THREAD`，可序列化的纯 Python 计算使用 `PROCESS`。结果带有 `state_revision`，状态拥有者忽略过期结果。仅写成 `async def` 不会把阻塞代码移出事件循环。

## 一致性与数据面

端点本地的 MESI 目录独占一致性状态，以 `CoherenceInstance(subject, epoch)` 标识一个实例。`CoherenceDirectory.admit` 创建或返回该实例的目录项，`CoherenceSequencer` 负责同一主体的意图排序。目录在所属事件循环内使用，不持有工作进程任务或传输队列。

`TransportTensor` 是统一的张量表示。切片、数据帧组装、批处理、路由和谱系属于传输与数据面，不属于工作进程调度器。输入必须匹配指定步骤，不能取其他步骤的数据代替。示例见[数据面运行时](dataplane_runtime_zh.md)。

## 编译传输计划

`TensorTransfer.unit_routing` 声明完整单元的路由关系，不依赖特定来源算子。`CompiledDependency` 验证并绑定该关系，`CompiledSendPlan` 将它与分片和回执路由一起编译为执行指令。执行组区分物理身份和逻辑布局坐标，所有载荷仍由数据面传递。示例见[传输计划](transfer_planning_zh.md)。

## 多目标发布

一个工作进程步骤将全部目标批次作为不可变元组，提交给 `CoherenceBatchRetireRuntime.retire_publication()`。运行时一次准入所需实例，登记每个子回执，并发向全部目标发送；同一实例的只读交付不会被主体排序器逐个串行化。

CPU 与 Ray 承载方式下，接收完成表示数据帧已通过准入并进入接收邮箱。接收端负责物化后的载荷，生产端引用保留到所有子结果结束；同一工作进程内的别名仍受消费租约保护。这不保证跨进程零复制。任一目标失败都会取消尚未结束的同批交付，由唯一回执拥有者使整个发布失败。接入示例见[一致性协议](coherence_protocol_zh.md)。

## 排空与恢复

`DrainBoundary` 统一归约已观察、已准入、已排空和已提交的边界。控制器据此产生 `DrainAdmission(revision, target, terminal_cut)`，通过控制消息和完成报告交接。协调器与工作进程先拒绝过期或冲突版本，再开放有限执行范围。排空完成要求全部已登记参与者在当前准入版本下报告完成。

控制器锁内不等待远程调用、来源确认或检查点取消。排空后、准备检查点前，需要确认来源任务已完整确认。恢复先重建逻辑计划与物理绑定，应用已提交位置，再恢复模型与运行状态；此时工作进程的执行门保持关闭。协调器继续执行时只重置检查点记账，新的准入才提供下一段执行范围。

## 检查点事务

控制器与仓库使用 `CheckpointTransactionState`，工作进程使用另一套 `CheckpointSaveState`，两者不能混用：

```mermaid
flowchart LR
    S[STAGED] --> D[COMMIT_DECIDED]
    D --> C[COMMITTED]
    S --> A[ABANDONED]
    D --> A
```

`COMMIT_DECIDED` 表示物理发布已经开始。若崩溃前未写入全局提交标记，重启时调用 `abort_save(permit)` 并置为 `ABANDONED`；若标记已写入，则重放 `acknowledge_save(permit)`，完成到 `COMMITTED` 的转移。只有 `COMMITTED` 清单可用于恢复。清单、事务和清理意图通过 `fluxway.common.core.metadata` 保存为二进制 MessagePack，不保证固定存储大小或延迟。注册与恢复示例见[检查点](checkpoint_zh.md)。

## 放置与执行

资源声明来自编译后的 SPMD 和 `ResourceProfile`。`PlacementRecipe` 表达约束和按优先级排序的目标，不另建资源清单。每个已求解的节点身份对应共享异构放置组中的一个组合资源包。Ray 通过 `ray.io/node-id` 标签在 `STRICT_SPREAD` 下固定节点；IP 地址资源标记不能充当节点身份。实际 CPU、GPU 和其他加速器用量保留求解结果，工作进程启动后校验实际节点身份。

多节点执行要求环境兼容；启用恢复时，各参与者还需访问检查点仓库。例子见[资源放置与调度](resource_placement_zh.md)和[放置约束与优化参考](placement_constraints_zh.md)。

动态路由表、设备网格等运行时资源由 `SharedObjectRegistry` 管理，通过 `SharedObjectHandle(namespace, resource_id)` 引用。`bind_shared_object_registry` 提供当前上下文。`LogicalPartitionBinding` 根据逻辑分片选择工作进程内的值，也可按指定布局轴投影；它不提供物理秩重映射，拓扑恢复仍由组件契约约束。

工作进程中的准入拥有者管理执行门和待执行状态。`SourcePipelineMaintenance.request()` 合并补队列请求；`fill()` 检查运行阶段、流水深度、排空边界和总步骤上限后才入队。它不扫描来源或发布新窗口。执行任务消费队列、检查准入、运行计划，并完成队列记账。

## 摄取布局与来源协调

适配器 `IngestionSourceAdapter` 按有界请求返回不可变的 `SourceScanResult`。控制器中的 `SourceProgressSupervisor` 负责事件驱动的扫描与激活发布。编译器先构建由 `SourceWorkKey(epoch, step, assignment_id)` 标识的规范任务，再按当前读取配额绑定为瞬态的 `WorkerLayoutDescriptor`。只有 `LogicalWorkLedger` 管理租约、确认前沿和已提交位置，协调器不保存激活检查点状态。

`IngestionLayoutPlanningComponent` 统一管理来源绑定与适配器的生命周期。绑定构造、数据扫描和资源关闭均在专用 `AsyncIOThreadLoop` 中执行，纯编译使用常驻进程池。规划器关闭时拒绝新请求并等待已有任务落盘，随后并发释放适配器并退出编译池，最后彻底回收各通道。

规划器与 `AsyncIOThreadLoop` 通过 `AsyncOperationSupervisor` 与 `AsyncCloseOnce` 保证并发安全：外部取消等待不会造成后台任务或资源泄漏，关闭逻辑保证幂等执行一次，且防止操作反向关闭拥有者导致的死锁。详情见[来源协调](source_coordination_zh.md)。

规划和账本发布在同一拥有者事件循环内完成，中间不挂起；其校验成本仍随窗口大小增加。输入输出线程隔离阻塞调用，不消除 Python 计算的 GIL 限制。

`SourceExecutionScope` 管理工作进程窗口安装、活跃步骤索引和瞬态授权。它按算子流水深度批量请求，只获取信用额度允许的完整步骤前缀。普通检查点继续使用当前作用域；恢复使用新的执行角色，随后才激活来源。确认通过有界异步队列提交，容量满时施加背压。

公开启动入口启动生命周期，控制器监督器负责补窗；适配器自身不调度补窗。规划器支持暂时无新数据和待补齐尾部。持久化切点会回收已完成的控制器窗口、账本绑定和扫描观察，同时保留连续性锚点、工作进程安装窗口与协调器激活摘要。示例与协议边界见[来源协调](source_coordination_zh.md)和[来源任务协议](source_spmd_formal_protocol_zh.md)。

## 进程诊断与信号捕获

`fluxway.diagnostics` 用于记录外部抢占、驱逐或系统信号造成的进程退出：

- 启动器通过 `prepare_worker_runtime_env` 注入诊断挂钩，并串联用户提供的可导入挂钩。
- 诊断层记录 Ray 的终止处理函数，并保留其原有退出流程。
- 信号处理函数只登记事件，通过非阻塞管道唤醒后台输出线程，不在信号处理期间执行阻塞输出。
- 信号继续交给原处理方式，保留默认终止、忽略或自定义处理语义。
- 只在进程主线程安装信号处理函数，异步执行线程仅发布诊断元数据。

工作进程启动器会自动准备环境。下面是启动器作者使用的本地配置例子，不会在提交进程安装信号处理函数：

```python
from fluxway.diagnostics import prepare_worker_runtime_env

original = {"env_vars": {"PYTHONUNBUFFERED": "1"}}
prepared = prepare_worker_runtime_env(original)

assert original == {"env_vars": {"PYTHONUNBUFFERED": "1"}}
assert prepared["env_vars"]["PYTHONUNBUFFERED"] == "1"
assert len(prepared["env_vars"]) == 2
```

新增变量选择 Fluxway 启动挂钩。用户挂钩须使用可导入的模块路径；可调用对象或手动设置的 Ray 挂钩环境变量会被拒绝。`SIGKILL` 等无法拦截的信号不能由进程内部记录。

```mermaid
sequenceDiagram
    participant O as 操作系统
    participant H as 主线程信号处理函数
    participant E as 后台输出线程
    participant P as 原信号处理方式
    O->>H: 可捕获的系统信号
    H->>H: 登记事件
    H->>E: 非阻塞管道唤醒
    H->>P: 转交原处理方式
    par 诊断输出
        E->>E: 读取事件并输出诊断
    and 原有信号语义
        P->>P: 终止、忽略或执行用户处理函数
    end
```

信号处理函数不等待输出完成。进程立即退出时，诊断记录仍可能来不及写出。

## 各机制示例

| 要做的事 | 文档 |
| --- | --- |
| 启动、观察、取消与恢复执行 | [执行生命周期](execution_lifecycle_zh.md) |
| 注册状态、保存、恢复与配置保留策略 | [检查点](checkpoint_zh.md) |
| 限制扫描预算与跟踪来源任务 | [来源协调](source_coordination_zh.md) |
| 编译路由、传递张量与装配分片 | [传输计划](transfer_planning_zh.md)、[数据面运行时](dataplane_runtime_zh.md)、[分片装配与直接落地](shard_assembly_zh.md) |
| 准入实例与释放消费租约 | [一致性协议](coherence_protocol_zh.md) |
| 放置工作进程与绑定运行时资源 | [资源放置与调度](resource_placement_zh.md) |
