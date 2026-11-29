# NInfer 面向 8/16 芯高性能推理的平台无关调度与扩展契约设计（已由 V2 取代）

> **状态提示**：本设计文档已被 [multi-gpu-engine-v2-plan.md](multi-gpu-engine-v2-plan.md) 正式取代。旧文档中的“原则 #1（封杀 AG+RS、锁死平铺 L2 A2A 唯一基线）”与默认强开 TBO 假设已废止，新实施与接口边界以 V2 文档及 [multi_gpu_engine_v2_requirements_and_split.md](multi_gpu_engine_v2_requirements_and_split.md) 为准。

> **文档定位**：继 Phase 1 引擎从零重构（见 [multi-gpu-engine-architecture.md](multi-gpu-engine-architecture.md)，已在 `refactor/multi-gpu-engine` 分支完成并在 RTX 5090 / 双机 DGX Spark 通过性能验收）之后的 **Phase 2 架构设计、平台解耦边界、实施优先级与双环境验证规范**。  
> **核心目标**：在当前开发环境（单机 RTX 5090 + 双机 DGX Spark + CPU 仿真）完成所有**平台无关的调度策略、控制面编排、通用并行规划与下层稳定 SPI 契约**；未来切入真实 **8 芯 / 2×8 16 芯目标硬件平台** 时，只需填装目标平台的算子内核与通信后端，**引擎调度、路由、控制面与模型编排零重写**。

---

## 0. 四条硬性架构原则

1. **L2 设备侧 All-to-All 是分布式 EP 的唯一基线合同，不设能力开关**：
   - 高性能分布式 MoE 推理必须具备设备侧计数、可被 CUDA Graph 捕获的 All-to-All 能力（L2）。
   - 上层（调度器、并行规划器、模型执行准备与前向编排）**严禁**存在 `VariableAllToAllCapabilities`、`supports_cuda_graph()`、`ep_size <= tp_size` 之类的能力探测开关或 L1/L2 双分支。
   - `Group` 与 `DistributedMoeBackend` 对外只暴露**唯一的设备侧 A2A 合同**；开发环境若某个具体后端（如当前双机 RoCE NCCL）尚不支持 Graph 捕获，由**该后端自己在底层边界报错拒绝**，绝不污染上层逻辑。
2. **下层算子与通信能力校验严禁侵入上层**：
   - 拓扑、并行规划（`plan_parallel`）、调度器（`DomainStepPlanner` / `ClusterRouter`）和运行时（`StageProgramRuntime`）**只校验自身职责范围内的数学与结构不变量**（如 `dp * pp * tp == world`、`pp <= total_layers`、head/expert/vocab 切分几何、请求生命周期不变量）。
   - 上层**不预判、不复制**下层算子或通信库的支持矩阵（例如删除 `TP in {1, 2}`、`PP>1 && EP>TP`、`PP=1 && TP<=2` 等硬编码限制）。某一几何或通信形态在当前硬件缺乏对应内核或后端时，由具体算子绑定或通信后端在自身入口明确报错。
3. **单副本内维持不合并 Prefill 与 Decode**：
   - 单副本在单步内仍保持原生 `Control` / `Decode` / `Prefill` / `Replay` 互斥，保持模型计算内核简洁；高并发与长文本场景下的 TTFT / TPOT 隔离通过**跨域变长混合步**与 **PD 分离（Prefill-Decode Disaggregation）** 实现。
4. **开发期硬件聚焦**：
   - 不在当前开发机上为非既有切分补充 GLM 专用 CUDA 算子；所有平台无关的契约、调度与控制面逻辑通过 CPU 确定性仿真、RTX 5090 单卡（含单卡多 rank 模拟后端）以及双机 DGX Spark（`Qwen4Exp` 全模式 + `GLM5Next` 既有 `tp2+adp2+ep1/ep2` 回归）闭环验证。

---

## 一、职责边界总览：平台无关（当前做） vs 平台相关（目标平台做）

```mermaid
flowchart TD
    subgraph PIndep["平台无关层（当前阶段定型并验证）"]
        Router["ClusterRouter: P/D 角色池 + 联合代价路由 + 故障隔离"]
        Domain["ExecutionDomain & DomainStepPlanner: 异步多步 Decode + PD 生命周期 + N-Stage PP 微批 + EPLB 策略"]
        Ctrl["控制面与 Runtime: 广播+Delta 帧编码 + 机内 SHM/IPC + StageProgramRuntime + 动态 PpStageLink"]
        Plan["纯数学并行规划: 通用 TP/PP/ADP/EP 切分 + 加权 PP 切层 + 有界 MoE Workspace 策略"]
    end

    subgraph SPI["稳定交接契约（SPI · 无开关、无下层校验上渗）"]
        CommSPI["Group SPI: 对称缓冲 + 设备侧计数 A2A（Graph 安全）+ 分层互联视图 + 可选融合 Collective"]
        MoeSPI["DistributedMoeBackend SPI: 双流 Shared-Expert + TBO 两微批重叠编排"]
        KvSPI["KvTransferPlane SPI: Attention KV + 循环线性状态（GDN/QSA/KDA/PLE）异步迁移"]
        OpSPI["ops::* 算子合同: Attention / GDN / QSA / Linear / Grouped MoE / Quant Wire"]
    end

    subgraph PDep["平台相关层（8/16 芯目标平台填装）"]
        TargetComm["目标通信后端: >2 卡高速互联 CCL + NVSHMEM/DeepEP/IBGDA 设备侧 A2A + 两级分层 A2A + 融合 AllReduce+Norm"]
        TargetKV["目标 KV 传输后端: RDMA / GPUDirect / 高速总线零拷贝 KvTransferPlane 实现"]
        TargetOps["目标芯片算子库: TP4/TP8 窄维算子 + EP8/EP16 Grouped MoE + 量化 Wire Pack/Unpack + Shared/Combine 融合"]
        TargetTune["目标硬件标定: RoutingCostPolicy / CommunicationBudget / Graph 分桶表 / 机内广播权重加载"]
    end

    Router --> Domain
    Domain --> Ctrl
    Ctrl --> Plan
    Plan --> CommSPI
    Plan --> MoeSPI
    Domain --> KvSPI
    Plan --> OpSPI

    CommSPI -.->|"目标平台实现"| TargetComm
    KvSPI -.->|"目标平台实现"| TargetKV
    MoeSPI -.->|"目标平台实现"| TargetOps
    OpSPI -.->|"目标平台实现"| TargetOps
    Domain -.->|"参数配置注入"| TargetTune
```

| 层次 | 当前阶段完成（平台无关） | 目标 8/16 芯平台完成（平台相关） | 交接契约文件 |
| :--- | :--- | :--- | :--- |
| **通信抽象** | `Group` 统一设备侧 A2A、对称内存注册、机内/跨机层级视图；删除所有 L1/L2 能力开关 | >2 卡高速互联集合通信、NVSHMEM / DeepEP / IBGDA 设备侧 A2A、机内+跨机两级分层 A2A、融合 `AllReduce + RMSNorm` | `src/distributed/communication.h`<br>`src/distributed/topology.h` |
| **分布式 MoE** | 分阶段双流（Shared Expert 并行）与 TBO 两微批重叠状态机、有界 chunk workspace 策略、动态 EPLB 求解与原子表热切换 | 异步/设备侧 Dispatch & Combine 内核、FP8/低比特 Wire Pack/Unpack、`EP8/EP16` 稀疏 Grouped MoE / `routed_swiglu` 调优、Shared+Combine 融合 | `src/models/common/moe/distributed_moe.h`<br>`src/models/common/moe/dispatch_policy.h` |
| **并行规划与流水** | 清除上层 `TP<=2` / `PP>1` / `ep<=tp` 硬编码；加权 PP 切层；动态 `PpStageLink` 槽位；PP Decode 连续微批；PP+Graph/MTP/SP | `TP4/TP8` 窄 head 与窄中间维度的 Attention / GDN / QSA / Linear 算子实现与微架构调优 | `src/models/*/parallel/plan.cpp`<br>`src/distributed/pipeline_link.h`<br>`src/runtime/stage/stage_runtime.h` |
| **步进调度与控制面** | 异步多步 Decode（Async Lookahead）；8/16 卡广播+Delta 控制帧与机内 SHM/IPC；轻量内置遥测 | 按实测硬件时延标定 `DomainPlannerConfig` / `RoutingCostPolicy` / Graph 分桶表 | `src/runtime/domain/execution_domain.h`<br>`src/runtime/domain/step_planner.h`<br>`src/runtime/executor/` |
| **PD 分离与上下文平面** | `ReplicaRole::{Unified, Prefill, Decode}` 池、P→D 路由与生命周期状态机、含循环状态的 `KvTransferPlane` 合同、双机参考传输闭环 | RDMA / GPUDirect / 高速总线零拷贝 `KvTransferPlane` 后端实现 | `src/runtime/context/plane.h`<br>`src/runtime/router/cluster_router.h` |

---

## 二、分优先级详细设计（P1 → P5）

### P1 · 统一 L2 设备侧 A2A 合同、清除侵入式校验与重叠/迁移 SPI 定型

**目标**：一次性锁定面向 8/16 芯的下层契约并扫清全部 2 卡与 L1 遗留分支，为 P2–P5 及未来目标平台接入建立干净地基。

#### 1.1 `Group` 统一设备侧 A2A 与分层互联契约

- **现状缺口**（[src/distributed/communication.h](../../src/distributed/communication.h)）：
  - 存在 `VariableAllToAllCapabilities{host_varlen, device_driven_graph}`（L66–L73）这类向上泄漏实现细节的开关；
  - `Group` 仅暴露 Host 计数的 `variable_all_to_all(std::span<const PeerTransfer>, CudaExecutionView)`（L179），缺少对称内存窗口与 CUDA Graph 安全的设备侧计数 A2A 接口；
  - [src/distributed/topology.h](../../src/distributed/topology.h)（L26–L31）虽定义了 `InterconnectTier`，但未向 `Group` 暴露“哪些 peer 在同节点高速互联域、哪些跨节点”的层级信息，不利于两级分层 A2A。
- **目标契约设计**：
  1. **删除开关**：移除 `VariableAllToAllCapabilities`、`Group::variable_all_to_all_capabilities()` 以及 `VariableAllToAllRequirement::device_driven` 布尔开关。所有声明 `VariableAllToAllRequirement` 的组**一律按统一设备侧 A2A 合同准备**。
  2. **对称/注册设备缓冲合同**：
     - 在 `Group` 增加对称缓冲区申请/注册抽象（如 `SymmetricWindow` / `allocate_symmetric(bytes)` 或 `register_symmetric(MemorySpan)`），保证在对称堆硬件（NVSHMEM / RDMA MR / 目标互联共享内存）上零拷贝直通，在普通后端上退化为普通设备内存注册，上层无需感知差异。
  3. **唯一设备侧 A2A 执行入口**：
     - 定义 `DeviceVarlenAllToAllDescriptor`（包含已注册的 `send_window`、`recv_window`、设备侧 `send_counts[P]` / `send_offsets[P]` / `recv_counts[P]` / `recv_offsets[P]` 指针、最大单 peer 字节上界 `max_peer_bytes`、可选两级路由元数据）。
     - `Group::variable_all_to_all(const DeviceVarlenAllToAllDescriptor&, CudaExecutionView)` **按合同为 CUDA Graph 可捕获操作**。
     - **双机 DGX Spark Native RDMA L2 后端（已实现并实机验证）**：依托 GB10 统一缓存一致内存与双 200GbE RoCE RDMA，在 `native` 后端实现 `transfer_varlen` 协作核函数，直接从设备侧 `send_bytes_dev` / `send_offsets_dev` 动态分派多 lane 变长 RDMA 传输并在接收端通过 64B 包头回写 `recv_bytes_dev`，原生支持零字节 inline 同步与 **100% CUDA Graph 捕获/动态变长回放**；`nccl` 后端则实现同一入口并在 Graph 捕获态下于自身边界抛出明确错误，绝不要求上层加判断分支。
     - **单机多 rank 参考后端（用于 5090 端到端验证）**：实现一个纯设备内复制（device-to-device kernel）的本地参考 `Group` 后端，完整满足设备侧计数 + CUDA Graph 捕获/回放合同，用于在单张 RTX 5090 上直接实测 EP2/EP4/EP8 的 Graph 捕获与 TBO 编排。
  4. **分层互联视图**：
     - 在 `Group` 上提供只读拓扑查询：`peer_tier(std::uint32_t peer) -> InterconnectTier`、`intra_node_peers()`、`node_index()`，供目标平台的机内+跨机两级分层 A2A 后端直接消费。

#### 1.2 彻底清除上层侵入式能力校验

按照原则 2，逐点清理当前代码库中“上层替下层做决定”的硬编码限制：

| 文件与位置 | 当前侵入式硬编码 | 清理方案（职责归位） |
| :--- | :--- | :--- |
| [src/models/qwen4_exp/program/planning.cpp](../../src/models/qwen4_exp/program/planning.cpp#L200-L201) | `o.use_cuda_graph && profile.local.pp_size == 1 && profile.local.ep_size <= profile.local.size` | 删除 `ep_size <= profile.local.size` 判断；`use_cuda_graph` 直接透传（PP+Graph 在 P4 一并放开） |
| [src/models/qwen4_exp/parallel/preparation.cpp](../../src/models/qwen4_exp/parallel/preparation.cpp#L203-L218) | 三处重复硬编码 `profile_->local.ep_size <= profile_->local.size` 跳过 Graph 探针 | 删除该判断，Graph 探针统一按 `options_.use_cuda_graph` 驱动；若后端不支持捕获由通信后端报错 |
| [src/models/common/moe/distributed_moe.h](../../src/models/common/moe/distributed_moe.h#L54) | `virtual bool supports_cuda_graph() const noexcept = 0` | 删除该方法，Graph 可捕获性为基线合同的一部分 |
| [src/models/qwen4_exp/parallel/plan.cpp](../../src/models/qwen4_exp/parallel/plan.cpp#L263-L276) | 硬编码 `o.tp != 1 && o.tp != 2`、`o.pp > 1 && o.ep > o.tp`、`o.pp > 1 && mtp()` | 改为仅校验模型数学不变量：`dp * pp * tp == world`、`pp <= total_layers`、attention/gdn/qsa head 与 expert 整除性（含 `kv_heads < tp` 时按 GQA 复制规则切分），不限制 `tp` 取值集合 |
| [src/models/qwen4_exp/parallel/plan.cpp](../../src/models/qwen4_exp/parallel/plan.cpp#L122-L126) | 硬编码 `mtp_ep_size = (ep_size > tp_size) ? tp_size : ep_size` | 抽离为显式并行策略项 `MtpExpertPolicy::{ReplicaLocal, CoupledDomain}`，不再暗中改写拓扑 |
| [src/models/glm5next/parallel/rank_preparation.cpp](../../src/models/glm5next/parallel/rank_preparation.cpp#L25-L29) | 硬编码 `pp == 1 && tp in {1, 2} && adp == tp && ep in {1, tp}` | 删除该重复门禁；`glm5next/parallel/plan.cpp` 已具备通用几何切分，算子不支持的形态交由绑定/算子层报告 |

#### 1.3 `DistributedMoeBackend` 双流重叠与 TBO（Two-Batch Overlap）编排合同

- **现状缺口**（[src/models/common/moe/distributed_moe.h](../../src/models/common/moe/distributed_moe.h#L50-L69)）：
  - 当前为单次同步黑盒 `execute(...)`，无法把 Shared Expert 与 EP 通信并行，也无法在大 batch 下用两个微批掩盖跨卡 All-to-All 延迟；
  - 静态接收缓冲区按 `ep_size * max_local_tokens` 估算，在 `EP16` + 长 prefill chunk 下显存膨胀严重。
- **目标编排合同**：
  1. **显式分阶段接口**（均在设备流上无 Host 阻塞）：
     - `prepare_dispatch(layer, hidden, params, state, workspace, compute_stream)`：路由评分、去重打包与设备侧计数写入；
     - `launch_dispatch(state, comm_stream)`：触发设备侧变长 Dispatch A2A（与 `compute_stream` 通过 `CudaEvent` 同步，期间 `compute_stream` 可并发执行 Shared Expert 或另一微批 B 的 Attention/MoE）；
     - `execute_local_experts(layer, params, state, workspace, compute_stream)`：等待 Dispatch 事件后执行本地紧凑分组专家计算与局部归约；
     - `launch_combine(state, comm_stream)`：触发设备侧变长 Combine A2A；
     - `finalize_combine(layer, params, epilogue, output, state, workspace, compute_stream)`：等待 Combine 事件并与 Shared Expert 输出及残差合流。
     - 保留便捷包装 `execute(...)`（单微批场景内部自动完成 Shared Expert 与 Dispatch/Combine 的双流并发）和 `execute_zero_source(...)`。
  2. **Two-Batch Overlap（TBO）微批状态机**（平台无关编排）：
     - 当单步本地 token 数（或微批数）超过可配置阈值时，模型层/执行编排将输入切分为独立子批 `A` / `B`，持双份 `MoeLayerFlightState` 与双缓冲对称窗口，按如下流水交错推进：

```mermaid
sequenceDiagram
    participant C as Compute Stream
    participant N as Comm Stream (A2A)
    Note over C: Batch A: Attention + Route + Pack
    C->>N: Event(A_pack_done)
    par Overlap Window 1
        N->>N: Batch A: Device Dispatch A2A
    and
        C->>C: Batch A: Shared Expert + Batch B: Attention + Route + Pack
    end
    N->>C: Event(A_disp_done)
    C->>N: Event(B_pack_done)
    par Overlap Window 2
        C->>C: Batch A: Local Experts GEMM
    and
        N->>N: Batch B: Device Dispatch A2A
    end
    C->>N: Event(A_gemm_done)
    N->>C: Event(B_disp_done)
    par Overlap Window 3
        N->>N: Batch A: Device Combine A2A
    and
        C->>C: Batch B: Shared Expert + Local Experts GEMM
    end
    N->>C: Event(A_comb_done)
    C->>N: Event(B_gemm_done)
    par Overlap Window 4
        C->>C: Batch A: Finalize + Next Layer Attn
    and
        N->>N: Batch B: Device Combine A2A
    end
```

  3. **有界显存分块策略（防 `EP16` 显存爆炸）**：
     - 对 Prefill / 大 batch，在 `DistributedMoeConfig` 中引入统一的**每步最大交换 token 上界**（按 `chunk_tokens` 切分进入 A2A 窗口，而非按 `ep_size * prefill_chunk` 无界静态预留）；Decode 路径按 `max_concurrency * (draft_tokens + 1)` 与实际接收容量因子计算有界对称窗口，使 `EP16` 显存开销与 `EP` 规模解耦可控。

#### 1.4 补全 `KvTransferPlane` 混合架构状态合同

- **现状缺口**（[src/runtime/context/plane.h](../../src/runtime/context/plane.h#L137-L164)）：`KvBlockTransferRequest` 仅描述 KV 的 `[token_begin, token_count]`，无法承载 `Qwen4Exp`（GDN/QSA/PLE）、`GLM5Next`（KDA/MLA）、`Qwen3.5`（SSM/SWA）等混合架构的循环状态。
- **目标合同扩展**：
  - 将单次序列交接建模为 **`SequenceContextTransferRequest`**，包含：
    1. `kv_ranges`：分层/分页 KV 物理区段描述符（支持设备页表散列描述符列表，避免强制连续拷贝）；
    2. `recurrent_states`：循环/线性状态快照区段列表（明确 `state_kind`、层范围、元素格式/字节大小、设备内存基址或句柄）；
    3. `prefix_identity`：逻辑前缀键、有效 token 长度、采样/草稿初始状态元信息；
    4. `reservation_token`：目标 D 副本预先签发的槽位与容量预留凭证（见 P3 背压防死锁规则）。
  - 接口增加 `register_memory_region(MemorySpan)`（供目标平台 RDMA MR / IPC 句柄一次性预注册，避免每次请求动态注册内存）以及异步完成通知回调/事件句柄，避免轮询烧核。

---

### P2 · 异步多步 Decode 调度（Async Lookahead / 零主机气泡）

**问题背景**：当前纯 Decode 每一步都需等待 GPU 采样完成 D2H → Host 收到 `ResultReady` → `Session` 提交 token → `DomainStepPlanner` 重算下一步 → 序列化并发送下一帧 `Submit`。当未来扩展到 8/16 芯使单步计算压低至 5–15 ms 时，Host 往返和调度气泡会直接吃掉 15%–30% 的吞吐与 TPOT；即便在当前 5090 与双 Spark 上也有明显可测收益。

#### 2.1 核心机制设计（100% 平台无关）

1. **步间流水重叠（Lookahead Depth = 1）**：
   - 在 `ExecutionDomain`（[execution_domain.h](../../src/runtime/domain/execution_domain.h)）与 `StageProgramRuntime`（[stage_runtime.h](../../src/runtime/stage/stage_runtime.h)）之间建立**双槽在飞（In-Flight Depth = 2）纯 Decode 流水**：
   - 当 step `t` 的计算与通信已经在 GPU 流上入队后，无需等待 step `t` 的 Host `ResultReady` 返回，`DomainStepPlanner` 立即基于**乐观续跑集合**（当前仍在 Decode、未触达 `max_tokens - 1`、无需同步 Grammar 决策、且无阻塞性 Context 操作的活跃行）规划并提交 step `t+1`。
2. **设备侧 Token 接力（Device-Resident Token Chaining）**：
   - 末阶段采样算子在写回 D2H 异步输出缓冲的同时，直接把 `sampled_ids` 写入下一槽位可读的设备侧输入缓冲（由相邻步在 GPU Stream 上自然保序，零 Host 往返）。
   - `StageProgramRuntime` 的每个 `FlightSlot` 持有独立输入元数据帧与独立完成事件；step `t+1` 的核函数在 GPU 侧直接消费 step `t` 写入的 `sampled_ids` 与自增的 `position_ids`（设备侧原地推进，单步无需 Host 重传 token ID）。

```mermaid
sequenceDiagram
    participant CPU as Domain Reactor & Coordinator
    participant GPU as Worker GPU Stream (StageProgramRuntime)
    CPU->>GPU: Submit Step t (Slot 0)
    Note over GPU: Run Step t (Graph Replay + Sample -> dev_next_ids[0])
    CPU->>GPU: Submit Step t+1 (Slot 1, consumes dev_next_ids[0])
    GPU-->>CPU: Event(Step t D2H ResultReady)
    Note over GPU: Run Step t+1 immediately (Zero Host Bubble!)
    CPU->>CPU: Commit Step t (Token Emit / EOS Check / Quota Update)
    CPU->>GPU: Submit Step t+2 (Slot 0, consumes dev_next_ids[1])
```

3. **确定性收敛与安全退避边界**（严禁牺牲语义正确性）：
   - **触发回退为同步单步（Depth = 0）的条件**（逐行自动识别，不需手工配置）：
     - 启用依赖最新采样结果的 Host XGrammar 掩码推进；
     - 启用动态接受长度 Speculative Decoding（如 MTP/DFlash/DSpark）且尚未引入设备侧动态步进接力时——**注**：对于固定长度验证或设备侧已维护接受长度与位置偏移的 MTP 路径，可直接通过设备侧 `accepted_count` 与 `verified_tail_token` 接入 Lookahead，不回退同步！
     - 批次内出现新 Prefill 准入或排空栅栏（`SubmissionCutFence`）。
   - **EOS / Stop / Cancel 发生时的精确处理**：
     - 若 step `t` 的 Host 提交发现序列 `s` 命中 EOS、Stop Sequence 或收到外部取消，而 step `t+1` 已乐观发射：step `t+1` 仍按原批次在 GPU 上完成（零破坏集合通信一致性与 Graph 桶），但在 step `t+1` 的 Host `Commit` 阶段**直接丢弃序列 `s` 的多算输出并回滚 1 个 KV/状态步长（或释放槽位）**，对客户端输出 100% 严格等价。

---

### P3 · PD 分离（Prefill-Decode Disaggregation）控制面与生命周期编排

**目标**：在不合并单副本 Prefill/Decode 的前提下，支持将集群划分为独立的 **Prefill 池（P-Pool）** 与 **Decode 池（D-Pool）**（例如 16 芯部署 `4P (2×PP2+TP2)` + `1D (DP4+TP2+EP8)`），实现长输入高吞吐与低延迟生成彻底隔离。

#### 3.1 拓扑与路由角色扩展

1. **`ExecutionTopology` 扩展**（[src/distributed/topology.h](../../src/distributed/topology.h)）：
   - 为 `ReplicaTopology` 增加 `ReplicaRole::{Unified, Prefill, Decode}`；
   - 允许同一集群中 P 池与 D 池拥有**完全不同的内部并行切分**（例如 P 池采用 `PP2+TP2`，D 池采用 `DP4+EP8`），各自归属独立的 `ExecutionDomain` 与失败域。
2. **`ClusterRouter` 升级**（[src/runtime/router/cluster_router.h](../../src/runtime/router/cluster_router.h)）：
   - 请求进入后，若集群配置了分离式 P/D 池：
     - **P 池路由**：沿用锁外前缀指纹 + 联合代价打分，优先命中 P 池热前缀缓存并均衡排队 Prefill token 数；
     - **D 池选择**：在 P 池即将完成最后一段 Prefill（或准入时根据预估长度预选）时，基于 D 池驻留余量、KV 压力、EP 倾斜度选择最优目标 D 副本并申请**目标槽位与 KV+State 预留凭证**（`ReservationToken`）。

#### 3.2 PD 迁移全生命周期状态机与防死锁不变量

```mermaid
stateDiagram-v2
    [*] --> Admitted
    Admitted --> PrefillAssigned : Router selects P-Replica
    PrefillAssigned --> PrefillRunning : P-Domain schedules native Prefill chunks
    PrefillRunning --> ReserveDecodeSlot : Final Prefill chunk finishes (first token produced)
    ReserveDecodeSlot --> ContextTransferring : D-Replica grants ReservationToken (KV+State reserved)
    ContextTransferring --> DecodeMounted : KvTransferPlane completes KV + Recurrent State transfer
    DecodeMounted --> Decoding : D-Domain mounts sequence into native Decode loop
    Decoding --> Completed : EOS / Stop / MaxTokens
    PrefillRunning --> Cancelled : Client cancel / deadline
    ReserveDecodeSlot --> Cancelled : Client cancel / D-Pool timeout
    ContextTransferring --> Cancelled : Client cancel -> KvTransferPlane::cancel()
    ContextTransferring --> Failed : Transfer error or P/D domain failure
    Decoding --> Failed : D-Domain failure
    Completed --> [*]
    Cancelled --> [*]
    Failed --> [*]
```

- **四条硬不变量**：
  1. **先预留再迁移（杜绝跨池死锁）**：严禁 P 副本在未取得目标 D 副本 `ReservationToken` 的情况下发起 `KvTransferPlane::submit`；若 D 池全满，P 侧按显式超时/背压策略排队等待或将已计算上下文暂存至 Host Tier，绝不阻塞 P 池计算流。
  2. **P 侧租约保活与零泄放**：P 副本的 KV 页与循环状态在 `ContextTransferring` 期间由迁移租约钉住（Pinned），禁止被 LRU 驱逐；收到 D 侧 `DecodeMounted` 确认、取消或失败事件后立即释放租约。
  3. **首 token 零多余等待**：P 副本完成最后一段 Prefill 时直接产生首 token 并立即流式回传给用户，同时后台异步并发推送 KV + 循环状态到 D 副本，用网络回传首 token 的时间掩盖部分迁移开销。
  4. **开发期验证闭环**：在 `src/runtime/context/` 提供一个轻量的参考 `KvTransferPlane` 实现（基于现有节点间 TCP/Socket 传输），**直接在双机 DGX Spark 上以 `1P + 1D` 模式验证完整状态机、GDN/QSA 状态跨机数值精确性、并发隔离与取消/故障清理**；后续上目标平台只需替换为 RDMA / GPUDirect 实现类。

---

### P4 · N-Stage PP（PP4/PP8）与多路并行完整编排

**现状缺口**：当前双 Spark `PP2` Prefill 吞吐已达标，但存在 4 个阻碍 `PP4/PP8` 与 PP Decode 高性能的平台无关缺口：
1. [src/models/qwen4_exp/parallel/plan.cpp](../../src/models/qwen4_exp/parallel/plan.cpp#L282) 简单均分层数，忽略 Stage 0（Embedding / Vision / PLE）与末 Stage（LM Head / 采样 / MTP）的额外算力与显存负载；
2. [src/distributed/pipeline_link.h](../../src/distributed/pipeline_link.h#L31) 与 [src/models/qwen4_exp/program/buffers.cpp](../../src/models/qwen4_exp/program/buffers.cpp#L272) 硬编码 `kDefaultSlots = 2`，在 `PP4/PP8` 多微批在飞时会造成发送侧提前反压；
3. [DomainStepPlanner::split_decode_micro_batches](../../src/runtime/domain/step_planner.h#L69-L70) 已实现切分器，但尚未接入 `EngineCore` 的多 flight 连续 Decode 执行闭环；
4. [src/models/qwen4_exp/execution/text.cpp](../../src/models/qwen4_exp/execution/text.cpp#L15) 在 `pp > 1` 时关闭了 Sequence Parallelism，且 PP 尚不支持 CUDA Graph 与 MTP。

#### 4.1 设计方案

1. **加权 PP 切层器**：
   - 在 `src/models/common/parallel.h` 提供通用的加权切层求解器（输入每层计算/显存权重及首尾 stage 附加权重，或用户显式 `explicit_counts`），使各 stage 稳态 step 时间与 KV 可用显存同时均衡，消除首尾 stage 成为全局瓶颈。
2. **动态 `PpStageLink` 槽位与帧池容量**：
   - 将 `PpStageLink` 缓冲槽数与 `StageProgramRuntime` 的 `compute_frames` 统一按 `max(2, pp_size + 1)`（受显存预算上限约束）动态派生，确保 `PP4/PP8` 任意时刻满流水不出现边界槽位争用。
3. **PP Decode 连续微批流水**：
   - 在 `EngineCore` / `ReplicaStateOwner` 接入 `DomainStepPlanner::split_decode_micro_batches`，将同一轮可运行的 Decode 请求按行均分为 `>= pp_size` 个**序列不相交**微批连续发射；
   - 配合 `StageProgramRuntime` 现有的无 `AwaitForward` 异步接力机制，使所有 `pp_size` 个 stage 在并发 Decode 下保持满载。
4. **PP + SP / PP + CUDA Graph / PP + MTP 编排**：
   - **PP + SP**：解除 `text.cpp` 中 `pp_size == 1` 的限制，确保每个 stage 的 `TP > 1` 组内独立执行 Sequence Parallelism（ReduceScatter/AllGather），与 stage 间 `PpStageLink` 传输完全正交；
   - **PP + CUDA Graph**：将 `PpStageLink` 的边界收发与 stage 内部计算按段分离（或纳入 Graph 外部异步事件衔接），使每个 PP stage 内部的固定行桶 Decode 计算均可正常 Graph 回放；
   - **PP + MTP**：明确跨 stage 的验证草稿窗口传递合同（Stage `0..P-2` 透传验证宽度 `W` 个连续 token 隐状态，仅 Stage `P-1` 拥有 MTP 层、验证采样与接受长度裁决，并通过 `Commit` 广播接受步长回各 stage 的 KV/状态管理器）。

---

### P5 · 大规模集群伸缩性：动态 EPLB 策略 + 控制面扇出优化 + 轻量遥测

#### 5.1 动态 EPLB（Expert Load Balancing）平台无关策略层

充分利用 [src/models/common/parallel.h](../../src/models/common/parallel.h#L26-L39) 已预留的 `ExpertPlacementTable`（单逻辑专家支持多个物理 `ep_ranks` 副本）与 [MoeDispatchPolicy](../../src/models/common/moe/dispatch_policy.h#L82-L92) 已实现的本地优先+确定性分散路由：

1. **轻量热度采集**：在每层路由阶段累加极小的设备侧计数数组 `expert_hit_counts[num_experts]`（单次 `atomicAdd`，几乎零开销）；每 `K` 步（如每 256 或 512 步）异步 D2H 汇总到 `ExecutionDomain` 控制线程。
2. **平台无关求解器（`src/models/common/moe/eplb_solver.h`）**：
   - 基于滑动窗口热度分布运行确定性贪心复制/重排算法（先将最热专家复制到冗余槽位，再按负载均值约束分配各 rank 承载集合），输出新的 `ExpertPlacementTable` 与最小权重迁移差集（Diff）。
3. **Epoch 边界原子切换协议**：
   - 启动期在各 rank 预留少量冗余专家权重槽位（如每卡 `+1 ~ +2` 个热专家槽，配置可控）；
   - 后台按 Diff 经 `Group` 的 Transfer 流域异步拉取新增热专家权重到空闲冗余槽位；
   - 同步完成后，在 `ExecutionDomain` 的下一个安全步边界递增 `placement_epoch` 并原子切换路由查找表，**零计算停顿、零显存重分配**。

#### 5.2 8/16 卡控制面扇出优化

- **共享广播帧 + Per-Rank Delta 编码**（[src/runtime/executor/protocol.h](../../src/runtime/executor/protocol.h)）：
  - 当前每次 `Submit` 针对每个 rank 独立编码完整负载，在 16 rank 高频 Decode 下 coordinator CPU 扇出开销按 $O(N)$ 放大。
  - 改为“每步编码 1 份跨 rank 共享体（batch 形状、序列元数据、公共控制标志）+ 每个 rank 仅附带极小的 rank 专属 delta（如局部行切片/边界标识）”，将 coordinator 编码拷贝开销压低一个数量级。
- **机内 SHM / IPC 控制通道抽象**：
  - 在 `Transport` 抽象下新增面向同物理机 ranks 的共享内存环形队列（SHM Ring + `eventfd`），避免单机 8 卡控制面走 loopback TCP 协议栈；跨机自动沿用现有 TCP 通道，上层协议代码完全透明。

#### 5.3 内置零开销轻量遥测

- 在 `StageRuntimeStats`、`DomainPlannerStats` 与 `DistributedMoeBackend` 中内置默认常开、极低开销的关键指标（无需挂载 `nsys` 即可实时观测）：
  - **EP 负载倾斜度**：每步/窗口的 `max_rank_tokens / mean_rank_tokens`；
  - **主机控制面气泡**：相邻两步 GPU 事件间隔中的非计算空窗时长占比；
  - **PP 流水填充率**：各 stage 并发在飞微批平均深度与边界槽位等待次数；
  - **PD 迁移开销**：预留等待时延、KV+State 传输时延与吞吐。

---

## 三、目标 8/16 芯平台接入契约清单（留给目标硬件侧）

当 P1–P5 全部就绪后，你在 8 芯 / 16 芯目标平台上只需聚焦实现以下 4 类平台相关模块，上层引擎零改动：

| 目标平台模块 | 实现位置 / 对接契约 | 必须履行的合同 | 上层影响 |
| :--- | :--- | :--- | :--- |
| **1. 高性能多卡通信后端** | `src/distributed/communication/`（实现 `Group` 后端） | 实现 >2 卡集合通信、`SymmetricWindow`、CUDA Graph 可捕获的设备侧 `variable_all_to_all`（含机内+跨机两级分层路由）及可选融合 `AllReduce + RMSNorm` | 零改动 |
| **2. 零拷贝 KV+State 传输后端** | `src/runtime/context/`（继承 `KvTransferPlane`） | 实现 `register_memory_region` 与 `SequenceContextTransferRequest` 的异步零拷贝 RDMA / GPUDirect / 高速互联传输与 `cancel()` | 零改动 |
| **3. 目标芯片算子与 MoE 内核** | `src/ops/` & `DistributedMoeBackend` 内核 | 实现目标芯片 `TP4/TP8` 窄维算子、`EP8/EP16` Grouped MoE GEMM / `routed_swiglu`、线缆量化（FP8/低比特）Pack/Unpack、Shared+Combine 融合 | 零改动 |
| **4. 硬件标定与部署配置** | TOML 配置 / 平台参数表 | 标定 `RoutingCostPolicy`、`CommunicationBudget`、`cross_replica_prefill_budget`、Graph 分桶表、PP 加权切层系数、按需启用机内广播权重加载 | 仅配置注入 |

---

## 四、双环境验证矩阵：当前设备可验证 vs 后续目标平台验证

严格区分“当前在 5090 + 双机 DGX Spark + CPU 仿真上必须验完的项”与“必须等到真机 8/16 芯平台才能验的项”，杜绝用单机模拟冒充真机性能结论：

| 阶段 | 当前设备环境可完整验证（5090 + 双 Spark + CPU 仿真） | 必须留待真实 8/16 芯目标平台验证 |
| :--- | :--- | :--- |
| **P1 · 统一 L2 契约、去侵入式校验与 TBO SPI** | **真实双机 L2 A2A + CUDA Graph 性能与数学正确性（全部闭环）**：<br>• CPU 单测：`TP4/TP8`、`EP8/EP16`、`PP4/PP8` 拓扑与权重切分计划；下层拒绝对外报错归属验证<br>• **RTX 5090 单卡 & Spark0 单卡模拟后端**：真实执行统一设备侧 A2A 契约的 **CUDA Graph 单次捕获 + 多路由变长回放**、TBO 两微批与 Shared Expert 双流重叠数值精确性（对比独立数学参考）、`ZeroSource PROT_NONE` 防护与有界 workspace 上限检查<br>• **双机 DGX Spark 真机闭环**：`native` RDMA 后端直接跑通 **L2 设备侧变长 A2A + CUDA Graph**（`ninfer_distributed_execution_test` 与 `Qwen4Exp DP2+EP2` MTP3 Decode / 102K Prefill / 混合负载全量实测），并验证 `nccl` 后端在请求 Graph 捕获时于自身边界精准报错 | • 真机 8/16 卡 NVSHMEM / DeepEP / IBGDA 设备侧 A2A 延迟、有效带宽与超短单步（5–15 ms）下 Graph 端到端收益<br>• 真实多卡下 TBO 计算-通信重叠加速比与机内+跨机两级分层 A2A 收益<br>• 目标芯片 `TP4/TP8`、`EP8/EP16` 真实算子数值与性能 |
| **P2 · 异步多步 Decode（Lookahead）** | **功能 + 真实硬件性能收益（全部闭环）**：<br>• **RTX 5090 单机**（`Inkling2` / `Qwen3.6`）与 **双 Spark**（`Qwen4Exp` TP2 / DP2+EP1 / DP2+EP2，`GLM5Next` TP2+ADP2）：验证 EOS、Stop Sequence、XGrammar 自动退避、取消、抢占与 MTP 回滚语义 100% 精确<br>• **实测性能门禁**：记录开启前后 TPOT 与步间主机气泡占比变化，验证明显收益且零回退 | • 8/16 芯超短单步（5–15 ms）下主机调度/控制面完全隐藏的极限表现与多机抖动尾延迟 |
| **P3 · PD 分离控制面与生命周期** | **全链路功能 + 2 节点实机隔离闭环**：<br>• CPU 仿真：多 P 多 D 路由打分、预留防死锁、背压超时、迁移取消与单域故障隔离<br>• **双机 DGX Spark `1P + 1D` 实跑**：使用轻量参考传输后端跑通端到端推理，验证 Attention KV + **GDN/QSA 循环状态**跨机迁移后生成序列与单机参考数学合同一致、长输入并发下 D 端 TPOT 不受 P 端长 Prefill 干扰 | • 替换为目标硬件 RDMA / GPUDirect 零拷贝 `KvTransferPlane` 后的 32K–128K 长上下文真实迁移耗时<br>• `4P+4D` / `8P+8D` 等多机异构配比下的集群最大有效吞吐与最佳 P:D 配比标定 |
| **P4 · N-Stage PP 完整化** | **PP2 实机性能 + PP4/PP8 调度仿真**：<br>• **双机 DGX Spark `PP2` 实测**：PP2 Decode 连续微批流水吞吐对比单 flight、PP2+MTP、PP2+SP、加权切层均衡性改善、PP2+Graph 正确性与延迟<br>• CPU 仿真：`PP4/PP8` 多 flight 并发流水、动态 `PpStageLink` 槽位复用、取消与排空零死锁 | • 真机 4/8/16 芯 `PP4/PP8` 及 `PP×TP`、`PP×EP` 组合下的真实流水线填充率与跨 stage 通信开销 |
| **P5 · 动态 EPLB + 控制面扇出 + 遥测** | **策略正确性 + 控制面微基准**：<br>• CPU 单测：EPLB 求解器在不同 Zipf 热点分布下的均衡度收敛测试<br>• **双机 DGX Spark `DP2+EP2`**：验证热度计数采集与 epoch 边界 `ExpertPlacementTable` 原子热切换零错数、零停顿<br>• 本机 16 虚拟 rank 压测：广播+Delta 编码耗时与 SHM/IPC vs loopback TCP 扇出延迟对比 | • 8/16 芯真实长稳高并发流量下的专家热度分布、跨卡权重副本同步开销与 EPLB 端到端吞吐/尾延迟收益<br>• 真机 16-rank 混合（机内 SHM + 跨机网络）控制面扇出尾延迟 |

---

## 五、实施推进建议

建议严格按 **P1 → P2 → P3 → P4 → P5** 逐阶段独立验收、逐阶段提交：
- **每个阶段交付物**：干净代码实现 + 对应单元/仿真测试 + 当前硬件实测对比报告（遵守“基线一致、如实报告不确定性”原则），阶段结束清理 `.agent-tmp/` 临时文件；
- **严禁跨阶段耦合**：在 P1 的统一 L2 契约与去侵入式校验彻底合入并回归绿灯之前，不启动 P2/P3 代码改动，避免返工。
