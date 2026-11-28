# NInfer 多卡推理引擎从零重构总纲：最终架构蓝图与实施方案

> **文档定位**：NInfer 多卡推理引擎**从零重构（Clean-Slate Refactor）的唯一权威架构设计、子系统需求合同与分阶段实施任务书**。  
> **干净起点**：从主线 `dev`（`5aaa64869`，包含 `Qwen4Exp`、`GLM5Next`、`Qwen3.5`、`Inkling2` 四模型及最新算子）重建的 `refactor/multi-gpu-engine` 分支。  
> **旧分支处置**：原实现已封存为只读反面教材分支 `backup/multi-gpu-engine-2026-11-28`（`b44ffb215`），禁止在其上继续打补丁或直接合并；仅允许在审慎核验边界后，按本蓝图新契约干净重制其中少数验证合理的底层机制。  
> **平台无关铁律**：硬件上下文、算子实现、图捕获细节与底层集合/RDMA/CCL 通信严格收敛在 `src/core/`、`src/ops/` 与 `src/distributed/communication/`（`Backend`）内部；**引擎调度、多副本协同、多帧运行时、路由控制面与模型并行骨架 100% 平台无关**，后续接入 8 芯 / 2×8 16 芯多卡集群无需触动引擎核心架构。

---

## 0. 执行共识与六条不可妥协的工程红线

在写任何一行代码前，先锁死 6 条架构铁律（融合 `AGENTS.md` 与前次重构教训）：

1. **绝不“单卡套壳”**：多卡引擎的调度单元是**执行域（`ExecutionDomain`）**，不是把单卡同步循环横向复制 N 份再在 `Executor` 外面硬包一层拦截器。
2. **绝不合并单副本内 Prefill 与 Decode**：单个副本在单步内只执行原生 Decode 或原生 Prefill / Replay / Control，**保持各模型单卡 Attention/SSM/Graph 算子合同零膨胀**。跨副本耦合 EP 场景下，各副本本地仍独立运行各自原生的 Prefill 或 Decode Attention/SSM，仅在 MoE 层按需通过变长后端汇合或受控交替。
3. **实机算子锚定，绝不为测试造无用算子**：
   - **`Qwen4Exp`**（在 RTX 5090 与双机 DGX Spark 上同时具备完整的 TP1 `i=640` 与 TP2 `i=320` 算子）作为**全多卡特性（跨副本 EP `dp2+tp1+ep2`、真流水线 `pp2+tp1`、TP2+EP2/EP1、独立 PLE）的首个实机标杆模型**；
   - **`Qwen3.5` 与 `Inkling2`** 验证单卡零退化与解耦多副本 DP；
   - **`GLM5Next`** 在双 Spark 上**仅回归其已有算子覆盖的 `tp2+adp2+ep2` 路线**（不为双 Spark 额外开发非 TP2/EP2 算子），同时通过 Tier 0 完整验证 8 卡 / 16 卡的规划、权重三态切分、Wire 协议、ADP/EP/PP 调度与运行时，确保在具备完整算子的目标 8 芯 / 16 芯集群上即插即用。
4. **单模型打穿、公共运行时先立柱，严禁跨模型复制粘贴**：所有与具体模型数学无关的分布式壳（多帧槽位、PP 边界接力、EP Service、Service Graphs、取消与退役状态机）必须一次性沉入 `src/runtime/stage/`，严禁再在多个模型目录中各自维护数千行雷同状态机。
5. **严禁硬件/Checkpoint 嗅探与私有状态反向穿透**：禁止在 `models/` 或 `runtime/` 中出现诸如 `compute_capability == 121`、`hidden == 2560` 等特判，也禁止为了弥补错位抽象而把上层调度标志反向塞入底层通用接口（如旧分支的 `Executor::flush(PeerService)`）。
6. **定量门禁高于 CPU Mock 单测**：CPU 协议单测只证明状态机没写崩；每个阶段必须通过对应的通信有效载荷比、出口均衡度、乒乓空陪跑率、PP 流水线利用率、空闲 CPU、Host 控制面暴露占比与独立高精度数值参考门禁。

---

## 第一部分：最终架构需求总纲（R1–R7）

面向最终 **8 卡 / 2×8 16 卡及多机生产级 LLM 推理服务**，重构后的 NInfer 必须满足以下 7 条一等架构需求：

### R1 · 正交并行与拓扑感知部署模型

1. **四层正交嵌套模型**：任意部署满足 `world_size = dp × pp × tp`（铁律：EP 绝不跨 PP 阶段）：
   - **L1 · DP 副本（Replica）**：独立持有请求生命周期、KV/State 目录与本地序列状态；权威维护全局 `RankId` ↔ 副本局部下标 `[0, pp × tp)` 双射。
   - **L2 · PP 流水阶段（Stage）**：持有连续层区间 `[layer_begin, layer_end)`；仅 Stage 0 持 Embedding/Vision，仅 Stage `pp-1` 持 LM Head/采样/Grammar/结果属主。
   - **L3 · 阶段内 TP 组**：切分稠密投影、线性注意力（KDA/GDN）、词表（128 对齐）与共享专家。
   - **L4 · ADP 属主组 & EP 专家组**：
     - ADP：`adp`（单副本内属主数 `A`，`tp % A == 0`），每属主占 `G = tp / A` 张卡；
     - EP：若 `ep <= tp`，EP 闭环在副本内（独立失败域）；若 `ep > tp`，EP 横跨 `ep / tp` 个完整副本组成同一耦合执行域与失败域。
2. **全主力生产拓扑覆盖**：
   - **低延迟 / 高并发 Decode（主力）**：`dp4+tp2+adp2+ep8`（全局 `adp=8`）、`dp8+tp1+adp1+ep8`、`dp1+tp8+adp1+ep8`、`dp8+tp2+adp2+ep16`（2×8 跨机）及解耦纯 DP（`dp8`、`dp4+tp2+ep2`）。
   - **高吞吐 Prefill / P 端 / 大模**：`pp2+tp4`、`pp4+tp2`、`pp2+tp8`（2×8 跨机）、`pp2+dp2+tp4`。
   - **架构不写死互斥假设**：底层的拓扑结构、调度协议与执行帧合同**不得写死** `pp > 1 ⇒ dp = 1` 或 `pp > 1 ⇒ W = 1`；分阶段尚未启用的组合仅由具体模型/策略入口明确拒绝并说明原因。
3. **物理层级感知与非对称放置预留**：
   - `ClusterTopology` 显式区分高速互联域（板内/同机）与低速互联域（跨 NUMA / 跨机），供规划与路由消费；
   - 专家放置表按“逻辑专家 → 所需 intermediate 切片 → 物理承载 rank 集合”建模，**与“按 `ep_rank` 均匀整除”解耦**，为后续热点专家复制与动态负载均衡（EPLB）原生留位。

### R2 · 域级原生协同调度（不合并单副本 Prefill/Decode）

1. **一等调度单位 `ExecutionDomain`**：
   - 解耦形态（单卡、纯 DP、`ep <= tp`）：1 Replica = 1 Domain，调度器零额外开销直通；
   - 耦合 EP 形态（`ep > tp`）：共享同一路由专家组的 `ep / tp` 个副本归属同一个 `ExecutionDomain`，由域内唯一的一等 **`DomainStepPlanner`** 统一统筹排批与步进。
2. **明确不合并单副本 Prefill 与 Decode**：
   - 每个副本在单步内仍按原生模型边界运行（`Control` / `Decode` / `Prefill` / `Replay` 互斥），完全复用既有经过验证的单卡 Attention / SSM / Graph 算子，不引入单副本混合批算子重写风险。
3. **三阶段确定性域协同（`collect_offers → plan_step → materialize`）**：
   - **彻底消灭“冻结后再碰撞”与“乒乓串行”**：各副本先在不冻结最终 `Work`、不提交 `Executor` 的前提下上报轻量结构化候选报价（`ReplicaStepOffer`：可运行 Decode 行与草稿上限、可用 Graph 桶集合、可运行 Prefill 行及合法分块点、Vision/控制约束、空闲状态）；
   - **Graph 共同桶向上对齐**：当多副本均处于 Decode 且开启 Graph 时，`DomainStepPlanner` 从合法交集桶中选择联合最优共同桶（允许少量活跃行副本**向上 pad 到共同桶**同步回放，或倾斜超阈值时全体切 Eager+MTP 共跑），**严禁因局部桶号不等将健康有请求的副本踢进 `ZeroSource` 空陪跑**；
   - **跨副本 Prefill + Decode 协同与双向公平**：当副本 A 待做 Prefill、副本 B/C/D 待做 Decode 时，**禁止 `max(extents)` 盲扩**：
     - 若各副本处于兼容的 Main MoE 层序列，允许在 `DomainStepPlanner` 受控 Prefill chunk 预算下，各副本本地各自运行原生的 Prefill / Decode Attention，在 MoE 层汇合进变长 `DistributedMoeBackend`；
     - 若存在不兼容阶段（如 Vision / 特殊控制步），按受控 chunk 与**“每 N 轮含 Prefill 步后必跟至少 1 轮纯 Decode”**的双向公平铁律交替推进，保证 Decode 连续饥饿轮数为 0、Prefill 最大等待有界；
   - **轻量 `ZeroSource` 与去全域退役硬锁步**：仅真正无本地可运行工作的副本生成轻量 `ZeroSource` 服务步（**不走冗余的 `ResultReady → service_commit` Socket 往返**）；下一步域协商只需确认本步集合通信已在各副本流序上安全完成/隔离，**严禁被最慢副本的 Host 采样、XGrammar 或 `CommitOutput` 串行锁死整组 GPU**。
4. **原生 PP 微批切分（`PP > 1`）**：
   - 当 `pp > 1` 时，`DomainStepPlanner` 主动将同一轮可运行的 Decode 行按行均分、将长 Prefill 按 chunk 切分为 $\ge \text{PP}$ 个**序列不相交的微批（Micro-batches）**连续发射，彻底消除“一把塞进 1 个 flight 导致 `PP - 1` 级空转”的致命缺陷。

### R3 · 高性能、平台无关的多卡 MoE 分布式执行边界

1. **三层契约彻底解耦**：
   - **模型层**：仅声明路由数学（Softmax/Sigmoid/Bias/Scaling）、源 `hidden`、本地专家权重视图、shared 权重与数值精度合同；**严禁碰触包布局、线上 dtype、静态填充长度或 `ExpertPeerBuffers`**。
   - **均衡派发策略层（`MoeDispatchPolicy`）**：依据 `(tp, adp, ep)` 决定谁派发哪些列。当 **`tp > 1` 且 `ep > 1`** 时，无论 Decode 还是 Prefill，副本内各 TP 卡必须**按列分片或按 ADP 属主均衡分担 Dispatch/Combine 出口流量**（例如 `dp4+tp2+adp2+ep8` 下每张卡天然只派发自己持有的那一半 token，归回后按需与副本内布局自然合并），**彻底消灭 `tp_rank == 1` 全额零计数哑包风暴与每层冗余 TP Broadcast**。
   - **可插拔传输与计算后端（`DistributedMoeBackend`）**：整体拥有 `Dispatch → Local Expert Compute → Combine` 闭环，隐藏具体通信与打包细节。
2. **正视硬件与 CCL 边界的分层后端能力**：
   - **L1 · 全平台高效主力后端（NCCL / Native / 任意 CCL 立即可得）**：
     - **低精度压缩线上派发 + 合规精度归回**：支持激活量化压缩（如 FP8 + block scale）派发、BF16（或按合同 FP32）局部和回传，即便在固定上限 Graph 中也能将线上传输量直接砍半；
     - **Eager 路径真实变长 All-to-All**：在 Prefill 与跨副本混合步，先极轻量交换各 peer 真实计数，再按真实有效字节发起变长 P2P/A2A，**彻底消灭 EP8/EP16 的 3.1×~5.0× 静态满额填充膨胀**；
     - **Tensor Core 紧凑分组专家 GEMM**：在 `src/ops/moe/` 提供真正基于 Tensor Core（消费按本地专家分组的紧凑 `[U, H]` + `offsets[S+1]` + `assign_row/weight`）的高性能分组专家算子，**彻底废除标量参考 kernel 与 `TokenRoutes` 铺平回退路径**。
   - **L2 · 高阶低延迟与重叠后端插拔点（面向 8/16 卡目标集群）**：
     - 通过同一 `DistributedMoeBackend` 边界，无缝承接基于对称内存 / DeepEP / 国产设备端变长 A2A 的 **Graph 内零同步变长 Dispatch/Combine** 以及 **双微批 TBO（Two-Batch Overlap）计算-通信重叠**（同时覆盖 Decode 与 Prefill），**完全不改动模型层、调度器与 Wire 协议**。
   - **L0 · `ReferenceMoeBackend`**：有界静态填充 P2P 参考实现，仅作无变长原语兜底及独立数学回归对照，严禁将其静态填充字节模型泄漏到上层 Wire 协议或调度器。

### R4 · 无队头阻塞多帧控制面与真异步流水线

1. **协议命令序彻底解耦（HOL-Free）**：
   - **`submit_seq`（仅约束 `Submit`）**：保证同一通信组内所有 rank 的 `Submit` 启动次序 100% 一致；
   - **Per-Ticket 独立续行序（`Supply / Commit / Discard`）**：挂载到具体 `(epoch, ticket_id, frame_generation)`，仅需**单票据内单调有序**，**彻底废除全局 `peer_sequence == applied_prefix_ + 1` 闸门**；Ticket 1 等待慢速 `Supply`/`Commit` 时，绝不阻塞 Ticket 2/3 进入空闲硬件槽位。
2. **统一事件驱动反应堆（零双睡眠撕裂、零 `yield()` 烧核）**：
   - **主控侧**：每个 `ExecutionDomain` 使用单一 `epoll` / `poll` 反应堆，统一监听 `domain_wake_eventfd`（接收新请求、取消、停止、测量与内部状态事件）+ 域内所有 `ReplicaGroup::poll_fd()` + 精确最近超时（deadline / heartbeat），**彻底消除“空闲睡 `cv(100ms)`、忙碌睡 `transport(1ms)`”的唤醒盲区**；
   - **Worker 侧**：精准区分“真正需要轮询的活跃 GPU 事件”与“等待 Host Socket 指令（如 `Phase::Decision` / `Phase::Result` / HOL 队列）”，等待远端控制帧时直接挂起在 `transport.poll_fd()`，**杜绝 `std::this_thread::yield()` 空转烧满 CPU 核**。
3. **真多帧 `FlightSlot` + 无气泡异步 PP 接力**：
   - `StageProgramRuntime` 为每个在飞微批维护独立轻量化 `FlightSlot` 与独立 `CudaCompletionEvent`；
   - 复用双缓冲流隔离的 `PpStageLink`，阶段间数据交接**完全在 GPU Stream + Event 上异步接力**，**彻底取消非末阶段每帧结束后回 Host 同步 `AwaitForward → AwaitResult → PendingCommit` 才放行下一微批的伪多帧机制**；
   - 仅末阶段产生采样结果与 `ResultReady`，非末阶段在边界发送入队且本地流序安全后即可立即接纳下一微批，待对应票据 `Commit` 到达后仅完成状态提交与租约退役。
4. **`PP = 1` 最小化 Host 控制面暴露**：
   - 明确在动态 Speculative Decoding（接受长度未知）与 XGrammar（依赖采样结果推进状态机）下，不对同一未决序列盲目投机执行；
   - 通过 **零轮询 `epoll` 唤醒 + 取消 `ZeroSource` 往返 RTT + 异步化上步 Commit/观测发布 + 去全域 `DeviceRetired` 硬锁步 + 预留大 batch 双微批交错通道**，将 `PP = 1` 8 卡 Decode 的 Host 控制面暴露压至单步 TPOT 的 `< 5%`。

### R5 · 无锁热路径与联合代价路由（`ClusterRouter`）

1. **锁外计算前缀指纹**：
   - 维护轻量只读 `active_frontiers` 快照（版本号/RCU 或短锁拷贝）；请求到达后在调用线程**锁外**完成增量 `key_at(frontier)` 计算并封装预计算指纹表；
   - 进入路由互斥锁后仅执行纯内存 $O(R)$ 查表打分与原子许可扣减，彻底消除锁竞争瓶颈。
2. **联合代价打分模型（彻底废除“唯前缀论”）**：
   - 路由目标函数显式量化前缀收益与负载/显存代价：
     $$\text{Score}(r) = \alpha \cdot T_{\text{saved\_prefill}}(r) - \beta \cdot T_{\text{queue\_wait}}(r) - \gamma \cdot P_{\text{kv\_pressure}}(r) - \delta \cdot P_{\text{ep\_skew}}(r)$$
   - 当目标副本处于低可用余量（需驱逐/高压力）或队列/活跃 token 显著高于其他健康副本时，自动溢流冷副本重算，**绝不因多命中 1 个前缀块把单副本打爆并连累整个耦合 EP 域**。
3. **保留并精炼的准入与隔离不变量**：
   - 双层全局许可：`GlobalOutstandingGate`（上限 `C + max_pending`）与 `GlobalResidencyGate`（上限 `C`）；
   - 抢占恢复防饿死优先权（腾空槽位原地移交本地恢复请求，高于中心队列新请求）；
   - 目标副本瞬时容量不足时的未绑定无损退回（Bounce）；
   - 提交切口测量栅栏（`SubmissionCutFence`）与幂等两步失败域隔离。

### R6 · 引擎运行时壳与模型数学彻底解耦（统一 `StageProgramRuntime`）

将前次实现散落在 `glm5next` / `qwen4_exp` / `qwen3_5` 三个模型目录里高达 15,000+ 行的重复分布式运行壳**全部上收到 `src/runtime/stage/`**：

- **公共层 `StageProgramRuntime` 唯一负责**：
  - 多计算槽 `FlightSlot[]` 池、单上下文槽 `ContextSlot`、等待队列与票据查找；
  - 边界 `PpStageLink` 双缓冲信用、GPU Stream/Event 异步接力、Graph 外边界拷贝；
  - EP `ZeroSource` 服务步调度与 `ExpertServiceGraphs` 生命周期；
  - `BeforeSupply / AfterSupply` 取消状态机、Grammar 预置/供给与 `DecisionConsumed` 上报；
  - 统一的 GPU 计时器、内存/峰值观测、通用 Wire 编解码框架与校验底座。
- **具体模型（`qwen4_exp`、`glm5next`、`qwen3_5`、`inkling2`）仅实现 4 个纯模型模块**：
  1. `ParallelPlan`：权重三态分类（`Whole/Sliced/Expert/Omitted`）、状态/KV 放置、通信角色、模型级能力检查；
  2. `StageKernel`：给定当前 Stage/Rank 视图和批次，编排具体算子与 `DistributedMoeBackend` 调用（纯计算，零票据/状态机逻辑）；
  3. `StateContract`：模型特有状态更新（如 MLA/KDA/mHC/DFlash2、GDN/QSA/PLE/HC、SWA/MarkovHead）与采样接受语义；
  4. `OfferAdapter`：把 `Session` 的本地候选状态编码为 `ReplicaStepOffer`，并根据 `DomainStepDecision` 构造本地 `StepWork`。

### R7 · 通信平面治理、两阶段零重启启动与解耦 KV/Context 平面

1. **`distributed::CommunicationPlane` 与并发流域铁律**：
   - 保留按 `(usage, stream_domain, members)` 自动去重，**显式按并发 CUDA Stream 流域隔离 communicator**（**硬红线：`compute_stream` 上的 `tensor` 与 `transfer_stream` 上的 `context` 严禁强行合并为同一物理 NCCL comm，防止并发入队死锁**）；
   - 新增按需惰性建组（例如无跨卡迁移/单属主不建 `context` 组）与**启动期单卡 comm 数量及显存硬预算前置核算**；
   - 一等支持四类原语：`Collective`、`PointToPoint`、`VariableAllToAll`、`AsyncStreamSync`。
2. **可靠进程监督与两阶段零重启启动**：
   - 单一属主 `NodeProcessSupervisor`（本地 `PR_SET_PDEATHSIG` + 远端 SSH 保活与按域隔离回收）；
   - Worker `Join` 按副本直挂独立 `Transport`，启动完成后连同 `inbox` / `epoch` / 错误优先级完整移交；
   - Phase 1（权重 + 常驻通信一次性物化）与 Phase 2（统一物理采样时刻容量求解、图探针、原地 `Release` 重试）分离；
   - 目标 `WeightId` 严格三态校验 + 128 对齐词表切分。
3. **解耦 KV/Context 平面（为分层 Host KV 与未来 PD 分离留门）**：
   - 将逻辑前缀目录（`LogicalPrefixCatalog`）、物理存储池（`PhysicalPoolBacking`：Device Pool + 可选 Host Tier）与跨卡/跨节点传输（`KvTransferPlane`）解耦；
   - **移除分布式启动入口一刀切硬拒 `host_capacity_bytes > 0` 的限制**——多卡是否启用 Host KV 由物理内存求解器与配置客观裁决，不再写死在框架门禁中；同时为未来 PD 分离（Prefill → Decode 跨节点 KV 传输）预留天然传输抽象。

---

## 第二部分：五层目标架构与七大子系统精确规格

### 2.1 五层总体架构图

```mermaid
flowchart TD
    subgraph L1["L1 · API、共享 Frontend 与无锁代价路由"]
        API["Public Engine (CLI / Serve / Bench / PPL)"]
        FE["Shared Frontend (Tokenizer, MediaCache, XGrammar)"]
        Router["ClusterRouter (Lock-Free Prefix Hash + Cost Model + Dual Permits + CutFence)"]
    end

    subgraph L2["L2 · 域级原生协同调度层 (src/runtime/domain/)"]
        Domain["ExecutionDomain (1 Reactor Thread per Domain, epoll/eventfd)"]
        Planner["DomainStepPlanner (Offers -> Plan -> Materialize | Common Graph Bucket | PP Micro-Batch)"]
        Rep0["ReplicaStateOwner 0 (Local KV Dir, Scheduler, Session)"]
        RepK["ReplicaStateOwner k (Local KV Dir, Scheduler, Session)"]
    end

    subgraph L3["L3 · 统一分布式执行运行时 (src/runtime/executor/ & stage/)"]
        Exec["AsyncReplicaExecutor (LocalExecutor / DistributedExecutor, Zero Polling)"]
        WLoop["HOL-Free WorkerLoop (Submit collective_seq + Per-Ticket Continuation)"]
        StageRT["StageProgramRuntime (Multi-Flight Pool + Async PP Relay + EP Service + Cancel FSM)"]
    end

    subgraph L4["L4 · 高性能数据与通信平面 (src/distributed/ & common/moe/ & ops/)"]
        Comm["CommunicationPlane (Collective / P2P / VariableAllToAll / Stream-Domain Budgeted Comms)"]
        PPLink["PpStageLink (Double-Buffered Async Transfer Stream + CUDA Events)"]
        MoeBE["DistributedMoeBackend (Balanced TP/ADP Policy + Compressed/VarLen A2A + TC Compact GEMM + L2 TBO Hook)"]
    end

    subgraph L5["L5 · 纯模型数学与解耦 KV 平面 (src/models/<arch>/)"]
        Model["Pure Model (ParallelPlan + StageKernel + StateContract + OfferAdapter)"]
        KV["Decoupled KV/Context Plane (LogicalCatalog + Device/Host Pool + Future PD Transfer)"]
    end

    API --> FE
    API --> Router
    Router --> Domain
    Domain --> Planner
    Planner <--> Rep0
    Planner <--> RepK
    Planner --> Exec
    Exec --> WLoop
    WLoop --> StageRT
    StageRT --> Model
    StageRT --> PPLink
    Model --> MoeBE
    Model --> KV
    MoeBE --> Comm
    PPLink --> Comm
```

> **关键架构决策说明（为什么 1 Domain = 1 Reactor 线程？）**：  
> - **解耦 DP**（如 `dp8`）：8 个独立 `ExecutionDomain`，8 个独立 Reactor 线程，互不干扰、完全并行、独立失败域；
> - **耦合 EP**（如 `dp4+tp2+adp2+ep8`）：共享同一专家组的 4 个副本本身就是**同一失败域与同步协同域**，由 **1 个 `ExecutionDomain` Reactor 线程**通过统一 `epoll` 同时监听 `wake_eventfd` 与 4 套 `ReplicaGroup::poll_fd()`，同步直接调用 `ReplicaStateOwner[0..3]` 完成 `collect_offers → plan_step → materialize`；
> - 彻底消灭跨副本线程锁争抢、双睡眠撕裂、唤醒竞态与 `PreparingSource` 补丁，同时保持每个副本完全隔离的 KV 目录、序列账本与独立 `ReplicaGroup` / `Transport`。

### 2.2 七大子系统规格摘要

1. **`src/distributed/`**：四层 `ClusterTopology`（物理层级、全局↔局部双射、`TopologyPlanDigest`、按 `(usage, stream_domain, members)` 去重）、单一属主 `NodeProcessSupervisor`、按副本直挂 `Transport`（分级信用 + `eventfd` + 完整移交）、`CommunicationPlane`（新增 `VariableAllToAll` 原语 + 预算校验 + 惰性建组）、`PpStageLink` 双缓冲流隔离。
2. **`src/runtime/router/`**：`ClusterRouter`（锁外版本化 `ActiveFrontierSnapshot` 预计算指纹、联合代价评分公式、双层全局许可、抢占恢复原地移交、未绑定无损 Bounce、`SubmissionCutFence`、幂等两步失败域隔离）。
3. **`src/runtime/domain/`**：`ExecutionDomain`（单 `epoll` 反应堆）、`ReplicaStateOwner`、`DomainStepPlanner`（`collect_offers → plan_step → materialize`、Graph 共同桶向上对齐、跨副本受控 Prefill+Decode 变长汇合与双向公平、轻量 `ZeroSource`、去全域 `DeviceRetired` 硬锁步、`PP > 1` 微批切分器）。
4. **`src/runtime/executor/`**：纯净 `Executor<Types>`、HOL-Free `WorkerLoop` & `DistributedExecutor`（`transport_seq` / `submit_seq` / Per-Ticket `ticket_seq` 彻底分离、`BeforeSupply/AfterSupply` 安全 `Discard`、轻量 `auto_retire` 服务步、零 `yield()` 烧核）。
5. **`src/runtime/stage/`**：统一模型无关 `StageProgramRuntime`（真多物理 `FlightSlot[]` 池 + 独立 GPU 完成事件 + `PpStageLink` GPU Stream/Event 无气泡接力消除 `AwaitForward` + `ExpertServiceGraphs` + `ContextSlot` + 通用 Wire 框架）。
6. **`src/models/common/moe/` + `src/ops/moe/`**：`MoeDispatchPolicy`（`TP > 1` 按列/ADP 均衡派发、按物理 `ep_peer` 追踪、零哑包、零冗余 Broadcast）、`DistributedMoeBackend`（L1 压缩派发 + Eager 变长 A2A + Tensor Core 紧凑分组专家 GEMM；L2 TBO/对称内存插拔契约；L0 `ReferenceMoeBackend`）。
7. **`src/models/<arch>/`**：
   - `Qwen4Exp`：首个全多卡特性实机标杆（5090 + 双 Spark：`dp2+tp1+ep2`、`pp2+tp1`、`tp2+ep2`、`tp2+ep1`、`dp2+ep1`、独立 PLE）；
   - `GLM5Next`：8/16 卡旗舰模型（双 Spark 回归 `tp2+adp2+ep2`，不为双 Spark 新增非 TP2/EP2 算子；Tier 0 全覆盖 8/16 卡矩阵）；
   - `Qwen3.5`、`Inkling2`：单卡零退化与解耦纯 DP 标杆。

---

## 第三部分：前次失败分支反面教材核查清单（严禁重犯）

每个阶段出口必须逐条核查以下 8 条反面清单（参考 `backup/multi-gpu-engine-2026-11-28`），命中任何一条直接打回：

| # | 旧分支反面案例（`backup/multi-gpu-engine-2026-11-28`） | 新架构强制替代方案 |
|---|---|---|
| 1 | `CollectiveExecutor` 伪装成透明 `Executor`，冻结 `Work` 后才做桶等值比对导致乒乓串行 | 彻底废除；域级唯一 `DomainStepPlanner` 在冻结前执行 `collect_offers → plan_step → materialize` |
| 2 | `Executor::flush(PeerService::PreparingSource)` 把调度私有态反向穿透到底层通用接口 | 1 Domain = 1 Reactor 线程，调度与执行完全解耦，`Executor` 保持纯粹无调度参数 |
| 3 | `exchange_layer.cpp` Decode 只让 `tp_rank==0` 派发 + `peer_owners` 用 replica ID 判活导致 `tp_rank==1` 哑包风暴 | `MoeDispatchPolicy` 按列/ADP 属主均衡派发，按物理 `ep_peer` 精准追踪来源，零哑包、零多余 Broadcast |
| 4 | `models/qwen4_exp/parallel/startup.cpp` 硬编码嗅探 `compute_capability == 121` 和 `hidden == 2560` | 严格遵守平台无关原则与 `AGENTS.md`，模型层零硬件嗅探、零 checkpoint 几何特判 |
| 5 | `ops/moe/compact/entry.cu` 无 Tensor Core 标量 kernel 迫使退回 `TokenRoutes` 铺平拷贝 `[H, EP×b]` | 复用/扩展 `block_scaled` Tensor Core 紧凑分组专家 GEMM，废除铺平回退 |
| 6 | `WorkerLoop::next_to_apply()` 强锁全局 `applied_prefix_ + 1` + `Phase::Decision` 触发 `yield()` 烧核 | 分离 `Submit` 组序与 Per-Ticket 续行序；等 Host 控制帧直接阻塞在 `poll_fd()` |
| 7 | `ReplicaEngine` 空闲睡 `cv(100ms)`、忙碌睡 `transport(1ms)` 双睡眠撕裂 | `ExecutionDomain` 单一 `epoll`/`poll` 反应堆统一监听 `wake_eventfd` + 所有 `ReplicaGroup::poll_fd()` |
| 8 | `RankProgramImpl` 单 `compute` 槽 + `retained[]` + `AwaitForward` 伪多帧，且在模型间复制 1.5 万行 | 统一 `src/runtime/stage/StageProgramRuntime` 真多物理 `FlightSlot` + GPU Stream/Event 异步 PP 接力 |

---

## 第四部分：分阶段实施计划与硬门禁（S0 → S6）

- **S0 · 干净切线与基线锁定**：归档旧分支为 `backup/multi-gpu-engine-2026-11-28`，在干净 `refactor/multi-gpu-engine` 上落盘本蓝图，验证 `NINFER_ENABLE_DISTRIBUTED=ON/OFF` 基线编译测试并记录 S0 单卡/双机基线。
- **S1 · 分布式底座、统一事件环与 HOL-Free 控制协议**：`src/distributed/`（四层拓扑、监督、按副本传输、`CommunicationPlane`、`PpStageLink`）、`src/runtime/executor/`（纯净 `Executor` + HOL-Free `WorkerLoop`/`DistributedExecutor`）、`src/runtime/domain/reactor.h`、两阶段零重启启动与三态 `parallel_weights`。门禁：乱序续行无 HOL 阻塞、空闲 CPU `< 0.2%`、单跳唤醒 `p99 < 100 us`、强杀零孤儿、8/16 卡 comm 预算与并发流域校验全绿。
- **S2 · 无锁联合代价路由与一等 `ExecutionDomain / DomainStepPlanner`**：`ClusterRouter`、`ExecutionDomain`、`DomainStepPlanner`、`CausalScoreCore` 域协同、解耦 KV/Context 平面接口。门禁：热点前缀 4 副本负载方差 `< 15%`、异构负载乒乓空陪跑率 `< 5%`、Decode 饥饿 `= 0`、PP=2/4 微批切分通过。
- **S3 · 统一 `StageProgramRuntime` 与 `Qwen4Exp` 标杆打通**：模型无关真多帧无气泡 PP 运行时 + `Qwen4Exp` 瘦身迁移与独立 PLE 选址。门禁：双 Spark 实跑 `Qwen4Exp` `dp2+ep1`、`tp2+ep1`、`tp2+ep2`、`pp2+tp1`（稳态利用率显著突破 `1/PP`）。
- **S4 · 高性能 `DistributedMoeBackend` 与 Tensor Core 紧凑分组专家 Op**：`MoeDispatchPolicy`、`DistributedMoeBackend`（L1 压缩派发 + Eager 变长 A2A + TC 紧凑 GEMM + L2 插拔契约）、`ReferenceMoeBackend`。门禁：EP8 有效传输比 `≥ 80%`、`tp2+dp4+adp2+ep8` 出口均衡 `0.9~1.1` 且 0 哑包、双 Spark 实跑 `Qwen4Exp dp2+tp1+ep2`（Native & NCCL）端到端与 `score_tokens()` 全绿。
- **S5 · `GLM5Next`、`Qwen3.5`、`Inkling2` 迁移与全模型瘦身**：全模型统一接入 `StageProgramRuntime` + `DomainStepPlanner` + `DistributedMoeBackend`，删清旧壳；5090 单卡零退化、双 Spark `GLM5Next tp2+adp2+ep2` & `Qwen3.5 dp2` 全绿、Tier 0 覆盖 8/16 卡矩阵。
- **S6 · 全量实机诊断终验与目标 8/16 芯平台接入就绪**：产出关键路径拆解与故障注入诊断报告，固化目标集群底层适配清单。
