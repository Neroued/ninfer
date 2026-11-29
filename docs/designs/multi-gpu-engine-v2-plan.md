# NInfer 多卡推理引擎 V2 架构设计与分阶段重构方案

> **文档定位**：基于 [multi_gpu_engine_v2_requirements_and_split.md](multi_gpu_engine_v2_requirements_and_split.md) 的目标平台需求与当前代码库实测状态，从第一性原理重新厘清核心概念、修正既有文档中的设计偏差，并固化 Track A（5090 / 2× DGX Spark 架构与参考实现）与 Track B（16× TG-V300 `ivcore30` 适配层）之间的全部稳定接口契约（SPI）及四阶段（Wave A → Wave D）实施方案。  
> **取代文档**：本方案正式取代 [scale-out-8-16-chip-design.md](scale-out-8-16-chip-design.md)（其中旧原则 #1“封杀 AG+RS、锁死平铺 L2 A2A 唯一基线”以及默认开启 TBO 的假设已正式废止）。

---

## 1. 第一性原理纠偏：澄清既有文档中的 4 处关键设计偏差

在全面编码前，先逐一修正旧设计与需求输入文档中发现的 4 处结构性偏差，避免重构再次走弯路：

### 纠偏 1：彻底厘清 `DP` / `TP` / `ADP` / `EP` / `Vocab_TP`（纠正“无 TP 却设 `adp=8`”的概念混淆）

需求文档中将 8 芯单实例形态写作 `dp=1, tp=1, adp=8, ep=8, vocab_tp=8`。从物理计算与显存归属看，这与 **`dp=8, tp=1, adp=1, ep=8, vocab_tp=8`** 完全一致，但在架构概念上混淆了 `DP` 与 `ADP`：

- **`DP`（Data Parallel）**：完整模型副本数。每个副本持有独立的请求集合、独立的 KV / KDA / GDN / PLE 状态（0 份冗余拷贝）与独立的非 MoE 计算。`world_size = dp * pp * tp` **恒成立**。
- **`TP`（Tensor Parallel）**：单个副本内将 KDA / GDN / QSA / Dense / Shared 权重切分到 `tp` 张卡协同计算同一批 token。`tp = 1` 时层内零 TP 通信。
- **`ADP`（Intra-TP Attention Data Parallel）**：**仅在 `tp > 1` 时存在的副本内优化**（严格满足 `adp | tp`）。当模型采用 MLA（单一压缩 `c_kv` latent）且 `tp > 1` 时，避免 KV Cache 复制 `tp` 份而在 TP 组内将序列切分给 `adp` 个属主。**当 `tp = 1` 时必然 `adp = 1`，不存在无 TP 的 ADP**。
- **`EP`（Expert Parallel）**：路由专家（含主干 MoE 与 MTP MoE）的切分宽度，满足 `ep | (dp * tp)` 且不跨 PP stage。`ep <= tp` 为副本内解耦域；`ep > tp` 构成跨 `ep / tp` 个 DP 副本的耦合执行域。
- **`Vocab_TP`（词表头并行）**：LM Head 与 MTP/Draft Head 的词表维度切分宽度，**不再与 `tp` 绑死**。合法范围为 `vocab_tp | max(tp, ep)`（默认 `0` 自动推导为 `tp`，显式可设为 `ep` 实现跨耦合域切分）。

由此，目标平台全部生产形态完全统一在同一套 `world_size = dp * pp * tp` + `adp | tp` 正交几何下，彻底避免维护两套重复的 8/16 卡调度体系：

| 生产形态 | 规范并行配置 | 执行域与故障域 | 物理行为 |
|---|---|---|---|
| **8 芯主力** | `dp=8, pp=1, tp=1, adp=1, ep=8, vocab_tp=8` | 1 个 8 卡耦合域 | 非 MoE 0 通信、0 KV/KDA 冗余；主干+MTP 走 EP8；词表头走 VocabTP8 |
| **16 芯 `2×8` 解耦** | `dp=16, pp=1, tp=1, adp=1, ep=8, vocab_tp=8` | **2 个解耦 8 卡域** | 2 个独立故障域，各自满速运行 8 芯主力形态 |
| **16 芯 `8P + 8D` PD 分离** | P 池 `dp=8, tp=1, ep=8, vocab_tp=8` + D 池同构或异构 | 2 个独立角色域 | 跨池走 0-CU CE `KvTransferTransport` 迁移全状态 |
| **16 芯大 EP** | `dp=16, pp=1, tp=1, adp=1, ep=16, vocab_tp=16` | 1 个 16 卡耦合域 | 16 卡统一 EP16 + VocabTP16 |
| **2× Spark 等比验真** | `dp=2, pp=1, tp=1, adp=1, ep=2, vocab_tp=2` | 1 个 2 卡耦合域 | 8 芯主力的 2 卡等比缩小版（同时保留既有 `tp=2, adp=2, ep=2`） |

### 纠偏 2：跨耦合域 `vocab_tp > tp` 的采样、惩罚与语法约束语义

在 `dp=8, tp=1, ep=8, vocab_tp=8` 下，各 DP 副本持有各自独立的 `penalties`、语法掩码 `grammar_mask`、RNG seed 与 top-1 logprobs。若采用 `AllGather(candidates)` 做跨副本分布式采样，就必须跨 8 个 DP 副本广播每个请求的惩罚频次表与语法位掩码，极度复杂且破坏副本封装。

**更优且完全精确的方案**：
1. 各副本将本地待采样行的隐状态 `sample_hidden_local [H, b_r]`（ZeroSource / 非采样 Prefill 块为 0 行，Graph 下按统一桶）经 `vocab_group` 执行 `AllGather` → `[H, B_total]`（CC=64 时仅 `512 KB`）；
2. 每卡并行计算自己持有的 `1/vocab_tp` 词表分片 GEMM：`[V/8, H] @ [H, B_total] → [V/8, B_total]`（权重读流直降 8×、算术强度提升 8×）；
3. 经 `vocab_group` 执行分片 `AllToAll`（仅将各卡算出的 `b_r` 对应列送回属主卡 `r`）：CC=64 每卡仅搬 `~2.1 MB`（120 GB/s 下仅 `~17 µs`），属主卡立刻拿到**自己全部 `b_r` 行的完整 `[V, b_r]` logits**，本地零耦合完成所有采样、惩罚、语法约束、MTP 验证与 logprobs 计算。
4. 在 `DomainStepPlanner` 中增加域级步进决策字段 `vocab_collective` 与 `mtp_rounds`，确保耦合域内所有副本（含 `ZeroSource`）在主干步与 MTP 步以严格相同的集合顺序参与 `ep` 与 `vocab_tp`，杜绝死锁且 100% 可录进单张 CUDA Graph。

### 纠偏 3：废除平铺 A2A 教条，同时解决 Graph 下 `routed_swiglu` 16× 哑行问题

- 旧设计文档原则 #1 封杀 AG+RS 在非对称互联（`BW_AG/RS = 3–4× BW_A2A`）上会导致 1.8×–2.6× 物理退化；新架构将 `DistributedMoeBackend` 彻底升级为黑盒全流程执行器（Router + Quant/Pack + Dispatch + Local Experts + Shared 重叠 + Combine + Epilogue + `plan_memory` + `group_requirements`），由工厂根据只读 `GroupFabricProfile` 自动选型（对称高速域选 `DeviceVarlenA2ABackend`，非对称多环优势域选 `PackedFp8AgRsMoeBackend` / 分层 A2A）。
- 同时修复现网 `ops::routed_swiglu` 在 Graph 下吃进 `ep * max_local_tokens`（15/16 全 `-1` 哑行）的硬伤：为 `routed_swiglu` 提供可选设备端实时 token 计数指针 `active_tokens_dev`，使分组索引、输出清零与归约内核在设备端直接按真实 `num_recv_tokens` 裁剪，零哑行写回、零 `__trap()`、零 `<<<1,1>>>` 串行核。

### 纠偏 4：Single-Graph Double-Slot Lookahead 必须保护循环状态（KDA/GDN）前缀捕获

在 `PP = 1` 下开启 Depth=1 Async Lookahead 时：
- **严禁为双槽位翻倍 `cudaGraphExec_t` 数量**：每档桶严格维持 **1 份 Graph**，通过固定设备端控制槽 + Graph 首尾极轻核函数切换 `slot[0/1]` 读写与 pinned egress 环形槽；
- **循环状态（KDA / GDN）回滚安全**：若第 `k` 步命中 EOS（同时可能触发终止前缀 checkpoint 捕获），第 `k+1` 步已在 GPU 上乐观推进。利用既有双份循环状态槽（`state_slot[0/1]`，第 `k` 步写 `0 → 1`，第 `k+1` 步写 `1 → 0`），当第 `k` 步触发 EOS 时，第 `k` 步的状态副本 `slot 1` 保持完好无损，Host 直接丢弃 `k+1` 步输出并从 `slot 1` 安全发布/回收，杜绝状态污染。

---

## 2. 四阶段重构路线与交付契约（Wave A → Wave D）

### Wave A：地基重构 — 分层拓扑、通信 SPI 与正交并行几何（AR-3 + AR-1 + AR-7）

- **A1 · 拓扑与通信 SPI（AR-3 + AR-7）**：
  - [topology.h](../../src/distributed/topology.h)：`RankIdentity` 新增 `fabric_domain_id`、`local_clique_id`、`vocab_tp`；新增 `GroupFabricProfile` 绑定至 `Group`。
  - [communication.h](../../src/distributed/communication.h)：新增 `SymmetricWindowHandle` / `register_window` / `unregister_window`、`CommExecutionHint`（`max_ctas` / `prefer_copy_engine`）、`Group::fabric_profile()`；确保公共协议零 64-bit / 跨卡 P2P atomic 假设。
  - [pipeline_link.h](../../src/distributed/pipeline_link.h) 与 `partition_pipeline_layers`：增加零拷贝直发钩子与显式 `stage_layer_counts` 数组；审计并消除全仓绕过 `ExpertPlacementTable` 的专家索引硬编码。
- **A2 · 正交几何、独立 `Vocab_TP`、共享 `MTP_EP` 与 `TextRun` 清理（AR-1）**：
  - [deployment.h](../../include/ninfer/deployment.h) / [deployment.cpp](../../src/distributed/deployment.cpp)：`ParallelOptions` 新增 `vocab_tp`（0 = 自动）与 `MtpExpertPolicy`；严守 `world = dp * pp * tp`、`adp | tp`、`ep | (dp * tp)`、`vocab_tp | max(tp, ep)`。
  - `GLM5Next` & `Qwen4Exp`：`vocabulary` 角色按 `vocab_tp` 建组与切分（支持 `vocab_tp > tp` 跨耦合域 `AllGather(hidden) + ShardGEMM + AllToAll(logits)`）；耦合域下 `mtp_ep` 支持共享 `ep`（`DomainStepPlanner` 统一同步 `draft_tokens` / `vocab_collective`，`ZeroSource` 协同参与零源 MTP/Vocab 步）；消除 MoE 层尾冗余 TP `reduce_output()`；泛化 [glm5next/execution/text.cpp](../../src/models/glm5next/execution/text.cpp) 的 `SequenceParallel` 支持任意 `tp >= 1`。

### Wave B：黑盒自治 `DistributedMoeBackend` 重写与双后端（AR-2）

- 彻底重构 [distributed_moe.h](../../src/models/common/moe/distributed_moe.h) 与 [distributed_moe.cpp](../../src/models/common/moe/distributed_moe.cpp)：
  - 新边界封装 `MoeLayerDescriptor`（含 `router`, `routed_experts`, `optional<shared_expert>`）+ `MoeExecutionContext`（含 `comm` 流、`capturing_graph`、`is_prefill`、`max_peer_tokens`）+ 自报 `plan_memory()` / `group_requirements()` + 按 `GroupFabricProfile` 自动选型的 `MoeBackendFactory`（附测试覆写钩子）。
  - **后端 1 — `DeviceVarlenA2ABackend`**：融合胶水核（消灭 11 核与 `<<<1,1>>>` + `__trap()`）、FP8/NVFP4 路由专家走低精度+scale 线缆派发、大 Prefill 有界分块封顶常驻缓冲、设备端实时计数 `active_tokens_dev` 驱动紧凑 `routed_swiglu`、独立流 `Shared || Dispatch/Combine` 重叠、`compute_units >= 48` 门控 TBO、`SymmetricWindow` 零查表注册。
  - **后端 2 — `DenseAgRsReferenceBackend`**：基于 `Group::enqueue(AllGather)` || `Shared` → 紧凑本地专家 → `Group::enqueue(ReduceScatter)`，在 5090 多 rank 模拟与双机 Spark 上与 `DeviceVarlenA2ABackend` 交叉验证数值与 Graph 一致性。
  - 模型层（`GLM5Next` / `Qwen4Exp`）彻底清除协议字样泄漏。

### Wave C：低延迟 SHM 控制面、强保 Graph 调度与 Single-Graph Lookahead（AR-6 + AR-4）

- **C1 · 事件驱动控制面与单机 SHM（AR-6）**：
  - 清除 [worker_loop.h](../../src/runtime/executor/worker_loop.h) 的 `25 µs` 固定睡眠，收口至 `EventReactor`（活跃期可配极短自旋微退避，空闲 ~0% CPU）。
  - 抽象 `ControlChannel` SPI：同机走 POSIX SHM 无锁 SPSC 环形缓冲 + `eventfd` 门铃（SIGKILL 异常 `< 50 ms` 回收且零 `/dev/shm` 残留），跨机透明复用 TCP；实现 **Broadcast + Per-Rank Delta** 帧编码；参数化 `ClusterRouter::RoutingCostPolicy`。
- **C2 · 强保 Graph 调度与 Single-Graph Double-Slot Lookahead Depth=1（AR-4）**：
  - `DomainPlannerConfig` 强化 Graph 优先策略（支持高/`+inf` 偏斜阈值与关闭跨副本混合步）。
  - 落地每档桶严格 1 份 `cudaGraphExec_t` 的双缓冲槽位异步前瞻（Device-Side `StepAdvance` 核 + pinned egress ping-pong 槽 + 循环状态双槽安全 EOS 裁切）；投机可变接受长度按架构规范显式边界降级，零竞态。

### Wave D：统一单机/跨机 PD 分离与多态全状态迁移（AR-5）

- 模型无关多态迁移契约：`ContextObjectKind::{KvCachePages, RecurrentState, ConvState, DraftCachePages}`、`StateTransferObject`、`SequenceContextTransferRequest`，原子打包 MLA Latent KV + Indexer KV + KDA/GDN Recurrent/Conv + Draft Cache，支持异构 P/D 拓扑由 D 端本地映射偏移。
- 可插拔 `KvTransferTransport` SPI（透传 `SymmetricWindow` 与 `prefer_copy_engine` 给机房 0-CU CE Direct-IPC 后端）+ 家中实现 `TcpKvTransferTransport`（及 Spark 参考路径）。
- `ClusterRouter` 扩展 `ReplicaRole::{Unified, Prefill, Decode}` 角色池与完整 P→D 状态机（预留 D 槽 → 异步推送 → `TransferReady` → D 接管 Decode → P 回收/取消防泄漏）。

---

## 3. 平台验证矩阵

| 阶段 | CPU 确定性仿真 / 单测 | RTX 5090 GPU | 双机 DGX Spark |
|---|---|---|---|
| **Wave A** | 8/16 卡正交几何矩阵、VocabTP/MtpEP/SP>2 单测 | 单卡全量编译 + 核心/模型 GPU 单测 | `Qwen4Exp` & `GLM5Next` `DP2+EP2` (+ VocabTP2 / MtpEP2) 实机精度与通信计数验收 |
| **Wave B** | 后端工厂按 `GroupFabricProfile` 选型、有界内存单测 | 单卡多 rank 模拟（EP2/EP4/EP8）双后端数值与 Graph 一致性 | 2× Spark 双后端（VarlenA2A vs AG+RS）实机精度与显存/时延对比 |
| **Wave C** | 16 进程 SHM P50 `< 15 µs` + SIGKILL 回收单测；Lookahead 状态机单测 | 单卡开启 Lookahead Depth=1 气泡收敛 + 全边界回归 | 2× Spark Graph 强保 + Lookahead 稳定性验收 |
| **Wave D** | 异构拓扑多态状态打包/解包与 P→D 故障状态机单测 | 本地 1P+1D（TCP Loopback）多态全状态迁移逐 token 对齐 | 2× Spark 1P+1D `GLM5Next`（MLA KV + KDA State）接力与混压 TPOT 零抖动验收 |
