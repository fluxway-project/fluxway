# 数据面运行时

[英文版](dataplane_runtime.md)

数据面将算子结果编码为传输帧，分组投递，施加有限背压，并异步发送。
它不分配来源任务、不决定算子步骤准入，也不推进检查点进度。
`local_only` 边可以直接传递引用，同时遵守张量访问契约。

## 描述真实载荷

`TransportTensor` 保存值、布局、路由索引、来源信息、回执和运行时访问状态。
元数据对应路由实体：规则批次按行计数，不规则批次按最外层行计数。
最后一个不足容量的批次必须使用真实行数：

```python
import numpy as np
from fluxway import (
    ContinuousIndex,
    SymmetryReceipt,
    TransportTensor,
    use_backend,
)

with use_backend("numba_cpu"):
    values = np.array([[10, 11], [20, 21]], dtype=np.int32)
    tensor = TransportTensor(
        values,
        global_shape=values.shape,
        origin_indices=ContinuousIndex.chunk(start=40, count=len(values)),
        receipt=SymmetryReceipt(world_size=4, sender_rank_tags=2),
        source_step=7,
    )
    assert tensor.shape == (2, 2)
    assert tensor.origin_indices_materialized.tolist() == [40, 41]
    assert tensor.receipt.materialize(2).tolist() == [2, 2]
    assert np.shares_memory(tensor.flat_values, values)
```

来源索引标识样本位置，回执记录反向路由所需的生产者编号，与交付接收回执不同。
`source_step` 只记录来源，不创建一致性身份或版本。生产环境的身份来自编译后的传输，
见[一致性协议](coherence_protocol_zh.md)。

不规则数据的各行可以有不同数量的值，元数据仍然每个外层行一项：

```python
import numpy as np
from fluxway import TransportTensor, use_backend

with use_backend("numba_cpu"):
    tensor = TransportTensor.from_lists(
        [[10, 11], [20]],
        dtype=np.int32,
        origin_indices=np.array([40, 41], dtype=np.int64),
    )
    assert tensor.logical_shape == (2, None)
    assert tensor.flat_values.tolist() == [10, 11, 20]
    assert tensor.nested_splits[0].tolist() == [0, 2, 3]
    assert tensor.origin_indices_materialized.tolist() == [40, 41]
```

元数据长度不匹配时直接抛错。经过筛选、不规则或不足容量的批次，不能通过
“本地长度乘以工作进程数”推断全局大小。

## 构建并提交一次发布

`CompiledSendPlan` 使用[传输计划](transfer_planning_zh.md)中的关系。
完整单元路由为每个目标选定一个生产者的完整结果，分片路由装配分片交集。
直达交付跳过收集打包和多分片拼接。即使布局计算使用执行组内的逻辑坐标，
传输帧仍保留发送端的物理编号。

工作进程为完整帧计划提供一个回调。以下函数仅供内部接入，两个参数均来自已初始化的工作进程：

```python
from functools import partial
from fluxway.spmd_runtime.worker.coherence_runtime import CoherenceBatchRetireRuntime
from fluxway.spmd_runtime.worker.data_plane import CompiledSendPlan


def publication_callback(
    runtime: CoherenceBatchRetireRuntime,
    plan: CompiledSendPlan,
):
    return partial(runtime.retire_publication, plan)
```

`BatchingDataPlaneExecutor` 向该回调传入全部目标 `TransportFrameBatch` 的不可变元组，
以及异步入队函数，只调用一次。工作进程必须先登记全部发布票据和本地引用票据，再用
`close_intent()` 封闭该意图；封闭后才能等待退休，否则双方可能互相等待。

`retire_publication()` 求出一致性实例并集，为每个唯一的 `(instance, child_slot)`
登记一次委派，然后并发启动全部目标入队。目标批次只是物理载体，不是独立的排序单元。
逐目标调用 `CoherenceSequencer.commit_payload()` 会增加额外排序边界。

`_ChildDeliveryAcks` 统一拥有目录回执的终态转换。任一入队失败时，取消尚未完成的同级任务，
按相反顺序将已登记回执完成为失败，并传播原始异常。目标重试或超时不能代替接收成功证明。

```mermaid
sequenceDiagram
    participant W as 发送工作进程
    participant P as 完整发布运行时
    participant D as 本地目录与载荷生命周期
    participant A as 目标 A
    participant B as 目标 B
    Note over W,P: 全部票据已登记且意图已封闭，排序器允许发布
    W->>P: 退休回调执行完整目标批次
    P->>D: 每个唯一子端点登记委派与回执
    par 并发投递 A
        P->>A: await enqueue(batch_A)
        A->>A: 校验准入并存入邮箱
    and 并发投递 B
        P->>B: await enqueue(batch_B)
        B->>B: 校验准入并存入邮箱
    end
    alt 全部接收及发送引用释放证明有效
        A-->>P: ReceiverIngressCompletion
        B-->>P: ReceiverIngressCompletion
        P->>D: 记录全部接收回执并释放传输保留引用
        P->>D: 由唯一拥有者完成目录回执
        P-->>W: 发布交付完成
    else 任一目标失败或证明无效
        A-->>P: 异常或无效证明
        P->>B: 取消并等待尚未结束的同级交付
        P->>D: 封锁生命周期，逆序完成失败回执
        P-->>W: 传播原始异常
    end
    Note over W,B: 接收完成后消费租约仍可能活跃，不能据此复用存储
```

图用 A 表示最先失败的任意目标。生产端引用保留到同批交付全部结算；目标数量不会增加同一实例的排序边界。

## 接收证明与载荷生命周期

承载方证明接收准入完成，并且不再保留发送端引用后，才返回 `ReceiverIngressCompletion`。
对于处理器上的 Ray 传输，等待接收端完成帧准入和邮箱存放可得到该完成证明。
发布运行时检查返回类型及两个证明标志，再按声明的批次身份记录 `ReceiverAcceptanceAck`：

```text
(publication_id, instance, child_slot, context_index, target_rank, batch_seq)
```

普通远程调用返回值不能完成发布。接收成功也不代表接收端算子已经读完，
父级授权归还和静默仍是独立义务。

以下独立处理器示例检查生命周期责任者。回执对象只是测试输入；真实承载方必须先建立接收证明。

```python
import numpy as np
from fluxway.common.coherence import CoherenceInstance, CoherenceSubject
from fluxway.common.coherence.payload_lifetime import (
    PayloadLifetime,
    ReceiverAcceptanceAck,
    ReferencePayloadRecycler,
    payload_handle,
)

instance = CoherenceInstance(CoherenceSubject(1, 0, 41), epoch=7)
handle = payload_handle(np.array([10, 20], dtype=np.int32))
lifetime = PayloadLifetime(
    publication_id=1,
    handles=(handle,),
    expected_children=((instance, 0, 0, 0, 0), (instance, 1, 0, 1, 0)),
    recycler=ReferencePayloadRecycler(),
)
lifetime.retain_local_lease()
for child_slot in (0, 1):
    lifetime.accept(
        ReceiverAcceptanceAck(
            publication_id=1,
            instance=instance,
            child_slot=child_slot,
            context_index=0,
            target_rank=child_slot,
            batch_seq=0,
        )
    )
lifetime.release_transport_retention()
assert not handle.released
lifetime.release_local_lease()
assert handle.released
assert lifetime.released
```

全部回执、传输保留引用和本地租约都完成后，`PayloadLifetime` 才释放句柄一次。
重复回执、重复终态或回收器失败会抛错或封锁生命周期。
`AllocationRegistry` 只管理身份和精确交接，不能靠推进水位释放内存。
同一工作进程内的别名必须保留 `ConsumerLease`，直到读取结束。

## 算子邮箱与本地直通路径

工作进程为每个算子维护专属的 `OperatorMailbox` 抽象，严格区分分布式入站传输与同工作进程内的本地直通路径：

1. **本地直通邮箱（`DirectLocalMailbox`）**：
   - 针对 `local_only=True` 边编译确定的算子，完全绕过全局工作进程锁与异步事件队列。
   - 生产端通过 `deposit()` 直接存入目标步进槽位 `DirectLocalInputSlot`。
   - 当特定步进的所有预期传输码（`expected_transfer_codes`）集齐后，立即触发就绪回调 `on_step_ready` 唤醒算子执行。
   - 计算完成后，通过 `clear_step_sync()` 或 `clear_step()` 立即释放步进槽位。
2. **委托工作进程邮箱（`DelegatedWorkerMailbox`）**：
   - 面向跨 Rank、跨节点或异构传输的入站数据，委托由共享的 `WorkerMailbox` 统一处理。
   - 维护完整的步进栅障（`OperatorInputBarrier`）与依赖条件裁决（`CompiledDependencyCondition`）。

```mermaid
flowchart TD
    Inbound["入站张量传输 (Inbound Tensor)"] --> Branch{"传输拓扑类型"}
    Branch -->|"同进程内部 (local_only=True)"| FastPath["DirectLocalMailbox (零锁直通)"]
    Branch -->|跨节点/跨进程传输| DistPath["DelegatedWorkerMailbox -> WorkerMailbox"]

    subgraph DirectLocal["DirectLocalMailbox 极速路径"]
        FastPath --> Deposit["deposit() 直接写入 DirectLocalInputSlot"]
        Deposit --> CheckReady{"检查 expected_transfer_codes 是否全部集齐?"}
        CheckReady -->|是| TriggerReady["立即调用 on_step_ready 触发算子就绪"]
        CheckReady -->|否| WaitSlots["保留槽位等待后续传输码"]
        TriggerReady --> Assemble["get_step_slots() 组装输入"]
        Assemble --> Compute["算子执行计算"]
        Compute --> ClearStep["clear_step_sync() 释放步进槽位"]
    end

    subgraph Distributed["分布式委托路径"]
        DistPath --> IngressQueue["异步入站队列与帧准入"]
        IngressQueue --> OperatorInputBarrier["OperatorInputBarrier 栅障与依赖条件裁决"]
        OperatorInputBarrier --> DistAssemble["组装入参并派发调度"]
    end
```

以下独立示例展示了本地直通邮箱的存放、就绪判定以及步进清理过程：

```python
import numpy as np
from fluxway import TransportTensor
from fluxway.spmd_runtime.worker.mailbox import (
    DirectLocalMailbox,
    create_operator_mailbox,
)

ready_records = []

mailbox = create_operator_mailbox(
    "dense_mlp",
    expected_direct_transfer_codes={101, 102},
    on_step_ready=lambda op, step: ready_records.append((op, step)),
    worker_mailbox=None,
)
assert mailbox.is_direct_fast_path

# 零锁直通存放本地张量
t1 = TransportTensor(np.array([1, 2, 3]))
mailbox.deposit(transfer_code=101, step=0, sender_id="worker_0", rank=0, tensor=t1)
assert not mailbox.is_ready(0)

# 全部预期传输码就绪后，步进状态变为 ready
t2 = TransportTensor(np.array([4, 5, 6]))
mailbox.deposit(transfer_code=102, step=0, sender_id="worker_0", rank=0, tensor=t2)
assert mailbox.is_ready(0)
assert ready_records == [("dense_mlp", 0)]

# 输入组装读取槽位，计算完成后工作进程立即释放步进
assert isinstance(mailbox, DirectLocalMailbox)
slots = mailbox.get_step_slots(0)
assert slots[101].tensor is t1
assert slots[102].tensor is t2

mailbox.clear_step_sync(0)
assert not mailbox.is_ready(0)
```

## 来源获取与背压

对于受控来源，工作进程按步骤索引计划片段，并批量向控制器获取完整步骤前缀。
任务所有权由 `SourceWorkItem` 的坐标决定，不由调度器的物理编号决定。
确认消息进入有界 `SourceAcknowledgementRuntime` 队列，并在检查点排空阶段刷新。
容量允许时不必为每项确认单独等待调用，授权缓存未命中时仍需等待获取。

控制器的事件驱动 `SourceProgressSupervisor` 扫描适配器并补充连续不可变窗口。
启动接口负责启动生命周期，适配器不负责补窗。
声明与获取示例见[来源协调](source_coordination_zh.md)。

信用额度和执行周期共同限制批量大小。每隔 `L` 个逻辑步骤执行一次的读取进程，
在覆盖 `C` 个连续逻辑步骤的额度中最多有 `ceil(C / L)` 个活动步骤，
还受到流水深度和剩余任务数限制。例如，`L=4`、`C=10`、深度为 8、剩余 20 步时，
最多只能授予三步。逻辑并行度和额度不变时，增加物理读取进程可能降低批量效率。
部分前缀回复会保留尚未授予的后缀，后续请求可以继续获取。额度需要与检查点间隔一起配置。

## 导出与设备边界

使用 `copy=False` 接收值时，目标后端必须位于相同设备域。
以下本地处理器检查只证明数组共享内存：

```python
import numpy as np
from fluxway.common.tensor.backend import HybridBackend

backend = HybridBackend(default_device="cpu")
values = np.array([10, 20], dtype=np.float32)
adopted = backend.asarray(values, device="cpu", copy=False)
assert np.shares_memory(adopted, values)
np.testing.assert_array_equal(adopted, values)
```

加速器上的 JAX 输出必须先取出唯一可寻址的本地分片。后端通过 DLPack 交接生命周期并协商消费者流，
共享指针本身不能证明生产计算已经结束。参数梯度必须完整复制后才能展平。
不支持的设备、缺少 CUDA 支持和跨设备免复制接收都会直接抛错。
帧暂存按配置的后端设备使用 `copy=False`；不规则行长度仍可能需要独立元数据缓冲区。

导出运行时输入的适配器必须在消费者使用期间保留租约。以下函数仅供内部接入，要求张量仍有效、
获得只读授权、底层存储可写，而且同步消费者在返回前已结束所有存储访问：

```python
from collections.abc import Callable
from typing import Any
from fluxway import TransportTensor


def consume_dlpack(tensor: TransportTensor, consume: Callable[[Any], Any]) -> Any:
    lease = tensor.acquire_consumer_lease()
    try:
        return consume(tensor.dlpack_values_for_consumer())
    finally:
        lease.release()
```

返回尚未完成的设备操作会违反该函数的生命周期契约；异步接入必须一直保留租约，直到证明操作完成。
张量失效后不可读取或导出。

同进程别名、同节点 Ray 交付和跨节点传输需要分别测量。读取与输入进程同节点本身并不保证使用共享内存传输。
小于 `data_plane_ray_object_store_threshold_bytes`（或该阈值为 `0`）时，
`RayPlasmaDataPlane` 通过 Ray RPC 内联传递载荷，即使只读 NumPy 数组也可能使用私有内存；
达到或超过阈值时则走下文的 Ray Plasma Object Store 路径。装配时直接引用收到的数组，
不能证明交付过程没有复制。接收端生产者缓存按执行周期位置索引，不为每个绝对步骤新建条目。

## 交付身份与数值重放

样本被送到正确消费者，不会决定该次计算读取哪个版本的可变算子状态。
有界过时策略声明如下：

```python
from fluxway import AsyncPolicy

policy = AsyncPolicy.bounded_stale(depth=8, max_staleness=7)
assert policy.max_staleness == 7
assert policy.commit == "relaxed"
```

该策略限制执行进度差，不保证恢复后的查询与更新顺序完全相同。
相同检查点状态和已提交样本顺序不保证相同数值轨迹，即使工作进程数未变。
加速器上的重复索引梯度分散操作也可能有不同的浮点累加结果。
应分别验证恢复状态、样本来源和数值行为。验证传输时比较某次计算的输出与接收值；
比较两次独立计算则检查另一项性质。

## 本地提交与交付锁

`SEND` 启动发送任务，`AWAIT_SEND` 不持有算子提交资源等待该任务完成，
`BARRIER/COMMIT` 只在发布连续水位时获取有序提交锁。
排空、检查点、导出和停止仍通过交付屏障等待全部已登记交付。

```mermaid
sequenceDiagram
    participant P as 本地步骤计划
    participant S as 发送任务
    participant D as OutboundDeliveryRuntime
    participant K as 有序提交锁
    participant R as 接收端
    P->>S: SEND：启动发送任务
    P->>S: AWAIT_SEND：不持提交锁等待
    S->>S: 构建帧，登记全部票据并封闭意图
    S->>D: 登记受跟踪的交付
    D->>R: 发送帧并等待接收证明
    R-->>D: 接收完成或失败
    D-->>S: 发布任务与本地交付全部完成
    S-->>P: 普通张量发送任务完成
    P->>K: BARRIER/COMMIT
    K->>K: 发布连续步骤水位
    K-->>P: 释放提交锁
    P->>D: 排空/检查点/导出/停止时再次等待全部交付
    D-->>P: 全部已登记交付结算，或传播失败
```

图示普通张量路径：发送任务会等待完整发布和本地交付。仅协议空帧等分支可以在登记后返回，统一排空屏障仍会等待它们。发送失败阻止正常提交或经执行失败通道传播；接收完成仍不等于消费租约归还或物理存储回收。

有序提交锁不跨发送登记等待或网络等待持有。步骤水位推进、接收完成和输入物理释放是不同事件。

协议失败后关闭帧准入，并通过执行失败通道传播错误。输入释放和载荷退休仍是受跟踪的异步操作，
仅仅启动它们不能证明已经完成。见[一致性协议](coherence_protocol_zh.md)和[架构](ARCHITECTURE_zh.md)。

## `RayPlasmaDataPlane` 大张量 Plasma Object Store 路径

在 Ray 已初始化且发送端 SPMD 的 `data_plane_ray_object_store_threshold_bytes`
（可通过 `@spmd`、`@spmd_source`、`bind_spmd`、`GraphBuilder.add_node`、`GraphBuilder.add_reader`
或 `RayPlasmaDataPlane(..., object_store_threshold_bytes=...)` 配置，位于
`SPMDConfig`，默认 `1 MiB` / `1_048_576` 字节）大于 `0` 时，`RayPlasmaDataPlane`
会将主机字节数达到或超过该阈值的张量通过 `RayObjectRefSegment` 写入 Ray Plasma
Object Store。阈值设为 `0` 时关闭该路径。

- **发送侧**：C 连续 CPU `np.ndarray` 视图（包括 `owndata=False` 切片视图）与连续
  CPU `torch.Tensor` 无需预拷贝即可写入 Plasma；非连续 CPU 数组及 GPU 张量会先转为连续主机内存再写入。序列化过程在事件循环外（`asyncio.to_thread`）编码为 1-D `uint8` 字节视图，完整支持全部 23 种已注册的标准及 `ml_dtypes` 类型（如 `bfloat16`、`float8_*`）。
- **接收侧**先去重 Plasma 引用，通过 `asyncio.gather` 原生等待，再用 `.view(dtype).reshape(shape)` 还原只读 NumPy 视图。混合批次中的 RDT 引用在独立工作线程绑定目标并批量获取。
- **设备选择**由建链时的传输能力决定：对于所有支持主机内存直传的载体（`RayPlasmaDataPlane`、`LocalWorkerDataPlane`、使用非 `CUDA_IPC` 后端如 `NIXL` 的 `RayRdtDataPlane`，以及面向 CPU 对端的 `AxonDataPlane`），即使工作进程在 CUDA 上计算，`HybridBackend`、`TorchBackend` 与 `JaxBackend` 均通过 `host_scope()` 在传输规划期间将纯 CPU 载荷保留在主机内存，避免无谓的 H2D/D2H；面向 CUDA 对端的 `AxonDataPlane` 与 `CUDA_IPC` 模式的 `RayRdtDataPlane` 保持设备侧暂存。当 Ray RDT NIXL 将 `numpy` 主机载荷零拷贝直写进预留的 CUDA `ContiguousSliceSink` 切片时，`_decode_rdt_placed_slice` 直接保留已落位的 CUDA 张量指针。
- **访问契约安全**：支持只读 CPU 视图的后端可在 `TensorAccessIntent.READONLY` 端口零拷贝消费单分片 Plasma 缓冲区。`TensorAccessIntent.WRITABLE` 与 `TensorAccessIntent.DONATE` 端口在 `AllocationRegistry.bind` 之前物化私有可写副本，避免原地修改 Plasma 共享内存。PyTorch 无法强制 CPU 存储只读，因此 `TorchBackend` 导入只读 NumPy 数组时会创建私有副本，显式指定 `copy=False` 则抛出 `ValueError`。

## `AxonDataPlane` 与 `TorchBackend` CUDA 集成

通过 `AxonDataPlane` 传输 CUDA `torch.Tensor` 时：

- **连续性校验**：非连续 CUDA 视图直接抛出 `ValueError`，不执行静默拷贝。
- **生产者同步与引用固定**：请在完成最后一次写入的流上构造 CUDA `TransportTensor`
  （交付前先等待其他写入流完成），使自动记录的生产者 CUDA Event 覆盖全部前置写入。
  RDMA/IPC 发送前，`AxonDataPlane` 依次通过 `handle.wait_cuda_event(event)`、
  `handle.get_cuda_stream(device).wait_event(event)` 或
  `handle.cuda_stream.wait_event(event)` 衔接生产者事件，未提供流钩子时在事件循环外
  执行 `event.synchronize()`。传输在 `ReceiverIngressCompletion` 结算前持续保持强引用，
  即使调用方被取消也会等待传输落定。
- **消费者租约绑定**：
  - `TorchBackend.consume_cuda_tensor(tt, *, access=TensorAccessIntent.READONLY, stream=None)`
    上下文管理器获取消费租约、在 `stream`（默认当前 CUDA 流）上等待生产者事件、
    产出零拷贝 `torch.Tensor` 视图，并在退出时记录 CUDA Event，由
    `CudaStreamLeaseReleaser` 在已入队 GPU Kernel 全部完成后释放租约。
  - `TorchBackend.consume_tensor(tt, *, access=TensorAccessIntent.READONLY, stream=None)`
    返回 `(tensor, lease)`，可手动调用 `lease.release_on_cuda_stream(stream=None)` 或
    `await lease.async_release_on_cuda_stream(stream=None)`。PyTorch CUDA 张量默认使用
    当前流，非 PyTorch GPU 张量必须显式传入 `stream`，CPU 张量则立即释放。取消
    `async_release_on_cuda_stream` 仅停止等待，后台仍会按事件完成时刻释放租约。
  - `TorchBackend.asarray(x, *, copy=None, device=None, stream=None)` 支持通过
    `stream` 参数传递 DLPack CUDA 流。

## 可插拔传输架构、两阶段端点交换与 Ray RDT 接入

`fluxway.rpc` 将传输接口、公共工具、具体传输插件与控制面建链流程解耦，新增或替换传输后端无需修改控制器、协调器或批处理执行器：

```mermaid
flowchart TD
    L3["控制面两阶段端点交换<br/>export_data_plane_endpoints -> PeerEndpointDescriptor -> register_endpoint_topology"]
    L0["传输接口定义 (fluxway/rpc/contracts.py)<br/>TransportConfig、PeerEndpointDescriptor、DataPlaneSender、<br/>DataPlaneServerEndpoint、DataPlaneTransportPlugin、TargetBufferReservationProvider"]
    L1["公共原语与插件注册表 (fluxway/rpc/primitives.py、registry.py)<br/>DeviceFenceProvider、await_future_pinned、DataPlaneRegistry（按需懒加载）"]
    L2["内置传输插件 (fluxway/rpc/transports/)<br/>local.py | axon/ (config、codec、runtime、memory_policy、peer_handle、endpoint、dataplane)<br/>ray/ (resolver、base、plasma、按需 rdt/: config、codec、dataplane、bridge)"]

    L3 --> L0
    L1 --> L0
    L2 --> L0
    L2 --> L1
```

- **两阶段端点交换与工作进程本地建链**：拓扑注册阶段，控制器先向各协调器调用 `export_data_plane_endpoints`（由
  `SPMDWorker.export_data_plane_endpoint` 导出可序列化的 `PeerEndpointDescriptor`），随后通过
  `register_endpoint_topology` 下发对端描述符，由各发送端工作进程通过 `SPMDWorker.connect_data_plane_peers`
  与 `DataPlaneRegistry.connect_peer(...)` 在本地完成建链，避免在控制器进程实例化并序列化原生 RDMA/UCX 句柄。
  全部内建载体在 `fluxway/rpc/transports/__init__.py` 中以声明式懒加载描述符注册，载体模块导入零全局副作用。
- **`AxonDataPlane` 独立主干（`fluxway/rpc/transports/axon/`）**：拆分为高内聚子模块
  （`config.py`、`codec.py`、`memory_policy.py`、`runtime.py`、`peer_handle.py`、`endpoint.py`、
  `dataplane.py`）。`config.py` 归口 `AxonTransportConfig`、`AxonCompletionMode` 与 `AxonBulkRetentionStrategy`；
  `codec.py` 统一承载异构 host-inline/bulk 槽位打包与零 pickle 的 Cista 扁平向量编解码。
  `AxonServerEndpoint` 将阻塞的运行时与 CUDA 上下文初始化卸载至工作线程，
  并按 `peer_name` 并发去重 UCX 握手。`AxonNativePeerHandle` 通过
  `invoke_raw` 发送零 pickle 的 Cista `RpcRequestHeader` 与同构 `UcxBufferVec`，并在所有路径
  统一剥离本地 `producer_events`。`AxonDataPlane` 仅声明 `clock_mode="axon"`，由
  `fluxway.profiler.clock.resolve_clock_bridge` 解析时钟桥。
  接收端 `AxonDirectBufferMemoryPolicy` 通过 `WorkerTransportContext.placement_provider`
  支持 RNDV 直写，对尺寸/类型不匹配直接快速失败并事务性回滚批次预留；
  `SPMDWorker._shutdown()` 在排空任务、`CudaStreamLeaseReleaser` 并失效全部张量后再停止
  `AxonRuntime`。
- **统一外部段解析（`fluxway/rpc/transports/ray/resolver.py`）**：`AxonServerEndpoint` 与
  `LocalWorkerDataPlane` 直达原始入站路径；Ray RPC 接收端通过 `UnifiedExternalSegmentResolver`
  （基于 `RayObjectRefSegment`/`RayRdtSegmentSlice` 的 `external_segment_decoder()` 类方法实现 O(1) 缓存声明式发现，零导入副作用）对 `RayObjectRefSegment` 去重并以原生
  `asyncio.gather` 等待，混合批次中与 RDT 工作线程目标绑定和批量 `ray.get` 并发推进。
  每批在等待前为每个外部段记录一次解码器和引用，只按输入顺序重建含外部段的帧。
  两个入口共用准入检查和批次计时，依次投递各帧并按序返回每帧的水位。
- **可选社区 `RayRdtDataPlane`（`transport_type="ray_rdt"`）与外部 RDT 桥接（`fluxway/rpc/transports/ray/rdt/`）**：
  拆分为 `config.py`、`codec.py`、`dataplane.py`、`bridge.py`，通过
  `DataPlaneRegistry.register_lazy_plugin` 按需延迟加载，未启用时零 RDT 模块导入与运行时开销。图边插件与
  `RayPlasmaDataPlane` 共享 `RayRpcDataPlane`（`fluxway/rpc/transports/ray/base.py`），将整批合格张量打包进单次
  `ray.put(..., _tensor_transport=...)` 的共享 `RayRdtSegmentSlice`，仅允许单边后端（如 `nixl`、`cuda_ipc`），
  对集合后端与非连续张量立即抛错。接收端启动时与发送端建链时都会检查后端运行时。NIXL 初始化 Ray 的传输 agent，
  CUDA IPC 要求 Ray 分配可用的 CUDA 设备。后端不可用时拓扑注册失败。使用普通 Ray Actor RPC 和 Plasma 对象存储时，
  请指定 `transport_type="ray"`。`RayRdtConfig.min_bytes` 按段筛选已知大小的主机载荷，GPU 张量始终走 RDT。
  接收端互斥策略由 `fluxway/rpc/transports/ray/rdt/config.py` 中的 `RdtBackendCapabilities.fetch_executor` 按后端声明：
  `NIXL` 绑定进程级 `ExclusiveThreadExecutor`（`NIXL_FETCH_EXECUTOR`，底层采用专用单工作线程，避免扇入排队占满事件循环默认线程池），
  供 `UnifiedExternalSegmentResolver` 与 `RdtIngressAdapter` 共享以串行执行目标绑定与批量 `ray.get`，避免并发操作共享的 NIXL agent；
  `CUDA_IPC` 及线程安全的自定义后端保持完全并行；零拷贝解码与 Plasma 原生等待始终在互斥执行器外执行（该执行器保护并发接收路径，不与发送侧 `ray.put` 及 Ray 内部 `_ray_system` 释放合锁，以避免队头阻塞）。
  NIXL 支持带强引用锚定的 `set_target_for_ref` 直接落地，后端能力由
  `fluxway/rpc/transports/ray/rdt/config.py` 的 `RdtBackendCapabilities` 注册表统一描述（提供流绑定与工作线程卸载的内存池注册钩子，接收失败或取消时通过 `TargetBufferReservationProvider.release_reservations` 事务性回滚预留），只要 RPC 已提交即通过独立有界线程池上的
  `ProducerRetentionGuard` 确认发送端释放（提交后取消同样保障 RDMA 显存安全且不遮蔽原始异常）。
  `dataplane.py` 与 `bridge.py` 共用 `codec.py` 中基于 `dlpack.torch_cpu_tensor_to_numpy_zerocopy` 的
  `decode_rdt_tensor` 支持 `bfloat16`/`float8_*` 扩展类型。与外部 Ray RDT 生态（如推理或 Rollout 角色）互通时，可使用 `fluxway.rpc.transports.ray.rdt`（`bridge.py`）提供的
  `RdtIngressAdapter`、`RdtEgressAdapter` / `RdtExportHandle`（关联 `ConsumerLease` 与 `wait_tensor_freed`）
  及 `create_sync_rdt_proxy_class`。

跨生产者元数据共识、稀疏去重（Post-`unique`）契约与接收端直接落地写入器见[分片装配与直接落地](shard_assembly_zh.md)。
