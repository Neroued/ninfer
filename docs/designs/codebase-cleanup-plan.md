# NInfer 代码库全面整理与架构收口实施计划

> **文档定位**：在进入 Phase 2（[scale-out-8-16-chip-design.md](scale-out-8-16-chip-design.md) 中的 P2 Lookahead / P3 PD 分离 / P4 N-Stage PP / P5 EPLB）之前，对当前代码库做一次系统性去冗余、清死码、拆巨类、统合同的分阶段整理。  
> **核实状态**：本文档中所有行号、调用统计、重复比例与接口差异均已直接在 `refactor/multi-gpu-engine` 分支源码（commit `4769ac129`）逐项二次核实确认，不依赖二手推断。  
> **执行原则**（严格遵循 [AGENTS.md](../../AGENTS.md)）：
> 1. 内部合同不背历史兼容包袱：已被取代的算子、字段、兼容分支与对应死测试直接删除；
> 2. 按语义与变化边界决定合还是分：只合并真正同构的重复实现，**不强行把数学或资源生命周期本质不同的能力揉成大杂烩**；
> 3. 分 3 个独立 Wave 推进，每个 Wave 开始前逐项敲定方案，完成后独立验收（CPU + RTX 5090 + 双机 DGX Spark）并独立提交，绝不大爆炸重写。

---

## 一、全库现状体检与核心病灶（实测基线）

### 1.1 体量分布（核心源码，含 `.h/.inl/.cpp/.cu`）

| 子系统 | 代码量（LOC） | 文件数 | 健康度评估 |
| :--- | ---: | ---: | :--- |
| `src/models/common` | 30,496 | 150 | 中等：核心组件扎实，但存在零调用 helper、测试 Oracle 混入、各模型接入不齐 |
| `src/models/{qwen4_exp,glm5next,qwen3_5,inkling2}` | 72,625 | 414 | **高风险**：4 代演进分叉，`session/`（18,774 LOC）存在 **79%–95%** 逐行克隆 |
| `src/ops/`（含 `linear` / `softmax_attention` / `moe` / `linear_attention`） | ~72,000+ | ~850+ | 总体扎实；`ops/moe` 残留废弃 `grouped_expert_swiglu` 与 15 份重复 shape 调优表 |
| `src/runtime/engine` + `executor` + `domain` + `router` + `stage` | ~20,500 | ~65 | **高风险**：`EngineCore` 单类 4,833 LOC / 72 字段；单机与域托管路径重复且已分叉；`if constexpr (requires)` 蔓延 |
| `src/serve` | 12,487 | — | 良好；存在 `request_log.cpp` 越界直调 CUDA API、3 份 SSE 流式泵重复 |
| `src/core` | 8,452 | — | 良好；`gdn_replay_records` 与 `kda_replay_records` 98% 复制；`context_pool.cpp` 偏大（1,269 LOC） |
| `src/distributed` | ~7,000 | ~22 | 较干净；公有头文件泄露 `NativeProgress`，另有少量零调用接口与重复循环 |
| `src/product` / `src/artifact` | 4,501 / 2,674 | — | 干净；`EngineOptions` 模型专属参数缺少不适用模型校验；`materialize()` 单函数 335 行 |

### 1.2 四大核心结构性问题（直接核实）

1. **MoE 演进残留与表漂移**：
   - `ops::grouped_expert_swiglu`（~470 LOC + 3 个 Blackwell MMA 热路径空指针分支）在生产代码中 **0 调用**，完全被单遍 `routed_swiglu(MaskOnes)` 取代。
   - `topk_sigmoid_swiglu_moe`（4 份，258 LOC）与 `topk_softmax_swiglu_moe`（11 份，612 LOC）从 `routed_swiglu/cuda` 拷贝了 15 份 shape 调度表，且已出现参数漂移（如 `h2560_i640_e512_k10` Spark 的 `.shared_columns` 与 `q4_q5` 5090 阈值）。
   - `DistributedMoeBackend` 锁死 `moe::Parameters` 与 `topk_softmax_route`，无法复用给 `glm5next`（Sigmoid 路由），且私有永久分配 `routed_ws` 未复用主 `MemoryArena`。
2. **`EngineCore` 上帝类与双轨执行分叉**：
   - `EngineCore<Instance>` 跨 `engine_core.h`（1,059）+ 4 个 `.inl` 文件合计 **4,833 LOC、72 字段、23 嵌套类型、124 方法**，塞进了 9 种职责；搭配 `resource_manager.h`（2,140 LOC 头文件），`src/runtime/engine/engine.cpp:189-204` 单 TU 实例化了 **8 份**完整模板（包含不支持分布式的 `Qwen35` / `Inkling` 集群实例）。
   - 单机 `worker_loop() + advance_cycle()` 与域托管 `poll_and_prepare() + materialize_and_submit()` 大段复制且产生真实缺陷：托管路径漏传 `decision.draft_tokens`、Prefill 忽略 `decision.micro_batches`、用 `cancel(UINT32_MAX, 0)` 伪装域唤醒、`ClusterEngineCore::snapshot()` 漏聚合 speculative/KV 容量且把并行 DP 副本的 `total_ns` 误累加导致吞吐统计减半。
3. **跨模型合同漂移逼出 30+ 处 `if constexpr (requires { ... })`**：
   - 仅 `qwen4_exp` 支持 3 参 `start_prefill`、6 参 `start_decode`、`decode_graph_rows()` 与 2 参 `start_zero_source`；`glm5next` 留着空壳 1 参 `start_zero_source(bool)` 且缺失 `PreparedPrompt::token_ids()`（导致多副本前缀路由静默跳过）。
4. **`src/models/` 4 套副本高度克隆**：
   - `glm5next/session/`（4,194 LOC）与 `inkling2/session/`（4,178 LOC）归一化后 **94.8% 一致**；`qwen4_exp/session/`（4,677 LOC）与 `glm5next` **81.0% 一致**。两套本地启动管线（`build_local_model` vs `build_prepared_local_model`）并存；`program/` 普遍存在 `RankProgram -> RankProgramImpl -> StageProgramRuntime -> StageKernel` 三层机械转发与 3 份复制的 `FrameGuard`。

---

## 二、关键架构边界：什么合并、什么删除、什么必须保留

### 2.1 MoE 接口边界决策矩阵

| 类别 | 具体接口 / 模块 | 处理结论 | 理由（按 `AGENTS.md` 边界原则） |
| :--- | :--- | :--- | :--- |
| **删除** | `ops::grouped_expert_swiglu` + `CompactExpertGroups` + `launch_compact_grouped` + 3 处 MMA `compute.cuh` null 分支 + `test_grouped_expert_swiglu.cpp` | **Wave 1 删除** | 0 生产调用，已完全被 `routed_swiglu(MaskOnes)` 取代。 |
| **迁移** | `src/models/common/moe/reference_backend.h`（183 LOC） | **Wave 1 迁入 `tests/models/common/`** | 纯 CPU FP32 测试 Oracle，不应驻留生产源码目录。 |
| **裁剪** | `MoeDispatchPolicy::{plan_dispatch, DispatchStats, target_ep_rank}`、`ep_combine_outputs_bf16_device` 的 `shared_coeff`、`distributed_moe.cpp:272` 死分支、`qwen4_exp/execution/workspace.cpp:115` 冗余保留 | **Wave 1 清理** | 均已核实 0 生产调用或不可达；消除 `target_ep_rank` 与 `build_primary_owner_table` 的映射规则分叉。 |
| **合并** | `topk_sigmoid_swiglu_moe`（4 份）与 `topk_softmax_swiglu_moe`（11 份）中与 `routed_swiglu/cuda` 重复的 shape 调优表 | **Wave 2 合并为单份权威表** | 消除 ~870 LOC 重复与调优漂移，**须逐项核对差异参数保证性能零回退**。 |
| **泛化** | `DistributedMoeBackend` + `DeviceVarlenMoeBackend` | **Wave 2 泛化路由/共享输入并收拢 `routed_ws`** | 解除对 `moe::Parameters`（Softmax 专用）的硬绑定，统一支撑 Softmax + Sigmoid 家族；将 `routed_ws` 归入可复用 `MemoryArena`（或显式区分预估峰值）。 |
| **去薄壳** | `src/models/common/moe/execution.{h,cpp}`（53 LOC） | **Wave 2 重命名或内联** | 仅包装 Softmax MoE，却占据通用命名 `moe::execute`。 |
| **保留独立** | `ops::topk_softmax_route` vs `ops::topk_sigmoid_route` | **保持独立** | 数学合同（softmax+共享门控 vs sigmoid+correction_bias）与权重布局完全不同。 |
| **保留独立** | 融合算子 `topk_*_swiglu_moe` vs 拆分算子 `topk_*_route` + `routed_swiglu` | **保持独立** | 融合版拥有 PDL 重叠与 FP32 join 性能收益；拆分版服务 `inkling2`（无 shared）、5090 offload 与跨卡 EP。仅统一二者内部的调优表。 |
| **保留独立** | `ops::routed_swiglu` CUDA vs CPU 重载、`ops::swiglu`（独立稠密/共享 FFN） | **保持独立** | 设备/ISA/权重形态不同（后续可将 `ops::swiglu` 移出 `moe.h` 到独立 FFN 头文件）。 |
| **保留独立** | 本地 `ep <= tp`（融合 MoE + TP AllReduce）vs 跨副本 `ep > tp`（`DistributedMoeBackend` L2 A2A）vs 5090 `moe::Schedule` offload | **保持独立** | 通信拓扑、显存缓存与 Graph 生命周期本质不同，绝不能把本地 `ep <= tp` 绕进 A2A。 |

### 2.2 `EngineCore` 拆解蓝图（Wave 2）

保持零虚函数、值组合、清晰单一所有权，把 4,833 行 72 字段的 `EngineCore<Instance>` 拆成薄协调壳 + 4 个高内聚协作者：

```text
EngineCore<Instance>  (核心协调壳：槽位表 + 步骤调度入口，~600–800 LOC)
  ├── HostExposureTracker          [非模板] 宿主阶段耗时/暴露统计、NVTX scope（原 engine_metrics.inl）
  ├── CompletionBatcher<Request>   完成队列缓冲、CompletionScope、GenerationResult 组装（原 engine_requests.inl 后半）
  ├── FlightTracker<Contract>      active/retiring flights、decision supply、commit/rollback/retire（原 engine_execution.inl）
  └── AdmissionReclaimController   ResourceManager 持有、binding/materializing、reclaim/pause/capture（原 engine_schedule.inl）
```

同时抽取公共无状态工具 `RequestWaiter`（共享给 `EngineCore` 与 `ClusterEngineCore`），并用 1-replica 解耦 `ExecutionDomain`（或共享 `prepare_step()` + `submit_*_step()`）统一单机与多副本执行路径。

---

## 三、双视角决策准则：现有支持面 × 未来 8/16 芯大规模并行

清理决策绝不能只看“今天生产调用数是不是 0”，否则容易误删即将用于 8/16 芯的基础设施，或对已过时的单机历史代码做无意义大改。所有取舍按以下**双视角标尺**评判：

- **视角 A（现有支持面）**：RTX 5090 单机（`Qwen3.5` / `Qwen4-27B` / `Inkling2`，要求极短步延迟不回退）+ 双机 DGX Spark（`Qwen4Exp` TP2/PP2/DP2+EP1/DP2+EP2，`GLM5Next` TP2+ADP2+EP1/EP2）。
- **视角 B（未来 8/16 芯扩展需求，见 [scale-out-8-16-chip-design.md](scale-out-8-16-chip-design.md)）**：`DP4/8 + EP8/16`、`DP4+TP2+ADP2+EP8`（GLM 类）、`PP4/PP8` 多微批、P2 异步 Lookahead、P3 PD 分离（含 KV + GDN/QSA 混合状态迁移）、P5 动态 EPLB 热专家复制。

按这两条标尺逐项复审，形成 **7 项明确推荐决策**：

| # | 决策项 | 归类 | 推荐结论 | 现网 + 8/16 芯双视角依据 |
| :-: | :--- | :---: | :--- | :--- |
| **D1** | `EpWireCompression::Fp8Group128`（~85 LOC） | **删除**（Wave 1） | **直接删除**，保持 `moe_ep.h` 最简 | ① 双 Spark 为延迟受限（`transfer_varlen` 中位 22.3 us）且 NVFP4+FP8 线压缩存在二次量化精度劣化（`rel_l2=0.18`）；② 未来 8/16 芯真正的通信压缩应是“直接量化为 GEMM 所需的 block-scaled 格式并直发”，而不是 `BF16 → FP8Group128 → BF16 → NVFP4` 往返。保留旧方案反而误导后续设计。 |
| **D2** | `KvTransferPlane` vs `LogicalPrefixCatalog` + 前缀亲和路由 | **拆分处理**（Wave 1 删旧桩 / Wave 2 接真路由） | ① **Wave 1 删过时 `KvTransferPlane`/`NullKvTransferPlane` 桩**；② **保留 `LogicalPrefixCatalog` + `ReplicaPrefixSummary`，Wave 1 补 `token_ids()`，Wave 2 真正接线** | ① 旧 `KvTransferPlane` 只抽象了 `KvBlockTransferRequest`，无法表达混合架构的 GDN/QSA 循环状态，与 P3 的 `ContextTransferManifest` 冲突；② 但前缀亲和路由与 token 级 KV 压力遥测在双 Spark `DP2`、`1P+1D` 和 8/16 芯 `DP4/DP8` 下都是刚需（不接则前缀命中率退化为 `1/DP`）。 |
| **D3** | `glm5next` 的 `ZeroSourceWork` 与跨副本 EP（`ep > tp`） | **先保防线、再真打通**（Wave 1 fail-fast / Wave 2 真接入） | ① **Wave 1 不拆 11 文件管道，改为无 `DistributedMoeBackend` 时明确抛错**（杜绝静默 no-op）；② **Wave 2 泛化 `DistributedMoeBackend` 后直接为 `glm5next` 接入真实现** | 8/16 芯上 GLM 类（MLA + ADP + Sigmoid MoE）必跑 `DP4+TP2+ADP2+EP8`（`ep > tp`）。`glm5next` 已具备 `ExpertPlacementTable` 与 `ZeroSourceWork` 管道，且无需任何新 GLM CUDA 算子（复用现有 `topk_sigmoid_route` + `routed_swiglu` + `swiglu` + `ep_*_device`），Wave 1 删掉 Wave 2 再加纯属折腾。 |
| **D4** | `interconnect_tier()`、`validate_communication_budget()` 与 `transport.cpp` 心跳/租约 | **保留并激活**（Wave 2） | **绝不删除**；Wave 2 将 `validate_communication_budget()` 接入启动检查，为 `control_transport_limits()` 配置生产心跳/租约默认值（如 5s / 30s） | 这三项虽在 2 机测试中“未被调用”，但直接对应 8/16 芯的机内/跨机分层拓扑视图、多通信域显存预算校验与多机静默挂死检测，属于高价值已写好的基础设施，应激活而非删除。 |
| **D5** | `MoeDispatchPolicy`（`dispatch_policy.h`） | **收口到 GPU 权威规则**（Wave 1） | 保留 `RankGeometry`、`owned_tokens()`、`build_primary_owner_table()`（天然支持 P5 EPLB 多副本专家）；将 CPU 模拟统计 `plan_dispatch`/`DispatchStats` 迁回测试并对齐 `build_primary_owner_table` | `build_primary_owner_table()` 已经通过 `(e + ep_rank) % owners.size()` 支撑 P5 动态 EPLB 的 O(1) GPU 路由表；清理与 GPU 规则分叉的 `target_ep_rank(t, e)` 避免测试和生产脱节。 |
| **D6** | `DeviceVarlenMoeBackend` 的 `routed_ws` 显存所有权 | **归回主 Arena 复用**（Wave 2） | 将永久私有分配的 `routed_ws` 改为借用主 `MemoryArena` | EP=2 时占用尚小，但在 8/16 芯 `EP=16, chunk=4096` 下 `max_recv = 65,536` token，私有常驻 `routed_ws` 单项将吃掉 **1.5+ GiB/卡**。提前改为 Arena 峰值复用直接为 EP8/16 减负。 |
| **D7** | Wave 3 `ModelSession<Traits>` 与启动收敛的覆盖边界 | **聚焦现代/多卡线，冻结单卡旧线**（Wave 3） | **统一 `qwen4_exp` + `glm5next` + `inkling2`** 到共享 `ModelSession<Traits>` 与 `build_prepared_local_model`；**冻结 `qwen3_5`** 内部实现，仅在 Wave 2 对齐外部 `Session` 合同 | ① P2（Lookahead 回滚）、P3（PD Context 导出/导入）、P4（PP 多 flight `computes[]`）全落在 `Session` 层——合并 3 个现代模型后只需改 1 处（且直接让 `glm5next` 补齐 `computes[]` 多 flight）；② `qwen3_5` 是单卡 5090 遗留一代（与其余 3 模型仅 24% 文本重叠、无多卡需求），强行重写风险高、8/16 芯收益为 0。 |

---

## 四、三波次详细实施计划

---

### Wave 1 · 精准“减脂”与明确缺陷修复（低风险，无大架构改动）

**目标**：清掉 100% 确认的废弃代码、错误抽象桩、测试污染、分层越界与真实观测缺陷，预计净删 **~1,500+ LOC**，不对未来 8/16 芯资产做“先删后加”的折腾。

#### 实施清单（逐项核实定位）
1. **MoE 死代码清理**：
   - 删除 `ops::grouped_expert_swiglu` 全链路：[include/ninfer/ops/moe.h](../../include/ninfer/ops/moe.h#L285-L301)、[src/ops/moe/grouped_expert_swiglu/entry.cpp](../../src/ops/moe/grouped_expert_swiglu/entry.cpp)、[src/ops/moe/sources.cmake](../../src/ops/moe/sources.cmake#L19)、[src/ops/moe/kernels/cuda/block_scaled/launch.h](../../src/ops/moe/kernels/cuda/block_scaled/launch.h#L109-L113)、[launch.cu](../../src/ops/moe/kernels/cuda/block_scaled/launch.cu#L305-L373)、[workspace.h](../../src/ops/moe/kernels/cuda/block_scaled/workspace.h#L62-L94)、3 处 MMA `compute.cuh`（`nvfp4/compute.cuh:346`、`fp8/compute.cuh:63`、`fp8/block64/compute.cuh:160`）以及 [tests/ops/moe/test_grouped_expert_swiglu.cpp](../../tests/ops/moe/test_grouped_expert_swiglu.cpp) / [tests.cmake](../../tests/ops/moe/tests.cmake#L68-L72)。
   - 按 **D1** 删除 `EpWireCompression::Fp8Group128` 及其未接入的二次量化 pack/unpack 核函数（[moe_ep.h](../../include/ninfer/ops/moe_ep.h#L14-L17)、[kernels.cu](../../src/ops/moe/distributed_ep/kernels.cu#L94-L141)），精简 `moe_ep.h` 为纯零往返 BF16 线协议（未来 8/16 芯直接量化直发单独按块量化契约设计）。
   - 将 [src/models/common/moe/reference_backend.h](../../src/models/common/moe/reference_backend.h) 移至 `tests/models/common/`。
   - 按 **D5** 收口 [src/models/common/moe/dispatch_policy.h](../../src/models/common/moe/dispatch_policy.h#L35-L158)：保留 `RankGeometry`、`owned_tokens()`、`build_primary_owner_table()`，将 CPU 模拟统计迁至 `tests/models/common/test_distributed_moe_policy.cpp` 并与 `build_primary_owner_table()` 对齐。
   - 删除 `ops::ep_combine_outputs_bf16_device`（[moe_ep.h](../../include/ninfer/ops/moe_ep.h#L89)、[kernels.cu](../../src/ops/moe/distributed_ep/kernels.cu#L281-L413)）永远为 `nullptr` 的 `shared_coeff` 参数；删除 [distributed_moe.cpp](../../src/models/common/moe/distributed_moe.cpp#L272-L274) 不可达的 `clamp_limit` 死分支；修正 [qwen4_exp/execution/workspace.cpp](../../src/models/qwen4_exp/execution/workspace.cpp#L115-L124) 在 `!mtp && ep_size > tp_size` 时多预留 `moe::workspace_bytes` 的浪费。
2. **Runtime & Models 零调用死代码与错误抽象清理**：
   - 删除 [src/runtime/domain/scoring_domain.h](../../src/runtime/domain/scoring_domain.h)（`DomainScoringCoordinator`）及 [cluster_engine.h](../../src/runtime/engine/cluster_engine.h#L4) 未使用引用与过期注释（`L773`），同步清理 `test_domain_planner.cpp:515` 对应 mock 测试。
   - 删除 [src/runtime/stage/ple_policy.h](../../src/runtime/stage/ple_policy.h)（`test_stage_runtime.cpp` 直接测 `ninfer::ple_placement_from_option`）。
   - 按 **D2** 从 [src/runtime/context/plane.h](../../src/runtime/context/plane.h#L120-L174) 与 [plane.cpp](../../src/runtime/context/plane.cpp#L52-L58) 删除过时的 `KvTransferPlane` / `NullKvTransferPlane` / `KvBlockTransferRequest` 桩；**保留** `L1-118`（`StorageTier` / `TierBackingStats` / `PhysicalPoolBacking` / `PrefixKeyHash` / `ReplicaPrefixSummary` / `LogicalPrefixCatalog`）供 Wave 2 前缀亲和路由接线。
   - 删除 `EngineCore::make_external_submission()`（`engine_core.h:418`）、`EngineCore::hosted_`（`L105,988`）、`ClusterEngineCore::{max_context_, max_concurrency_, speculative_positions_}`（`cluster_engine.h:53-57,747-749`）、`ClusterScoringCore::instance_`（`L784,821`）、`StageProgramRuntime` 零生产调用的 `can_overlap_during_decision` 检查（`stage_runtime.h:384`）以及 `runtime/engine/startup.cpp:4` 未使用的 `#include "models/qwen3_5/measurement.h"`。
   - 删除 [models/common/context/work.h](../../src/models/common/context/work.h#L13-L17) 中 0 调用的 `Clock` / `elapsed_ns` / `checked_i32`，以及 [models/common/parallel_execution.h](../../src/models/common/parallel_execution.h#L41-L59) 中 0 调用的 `exchange()`、2 参 `broadcast()` 与 `ParallelBinding::output_rank`。
   - 按 **D3** 将 [glm5next/program/execution.cpp](../../src/models/glm5next/program/execution.cpp#L429-L432) 的静默 no-op `ZeroSourceWork` 改为 fail-fast 抛错（保留管道待 Wave 2 接真 `DistributedMoeBackend`）；删除 `inkling2/program/program.{h,cpp}` 复制来的未使用 `input_storage()`。
3. **直接核实的确定性小修复与同构合并**：
   - **合并 `gdn_replay_records` 与 `kda_replay_records`**（[gdn_replay_records.cpp](../../src/core/gdn_replay_records.cpp) vs [kda_replay_records.cpp](../../src/core/kda_replay_records.cpp) 仅 3 行差异）：统一为 `src/core/linear_replay_records.{h,cpp}`（按 `AlphaLayout::PerHead` / `PerKeyChannel` 参数化），消除 ~250 LOC 复制。
   - **补齐 `PreparedPrompt::token_ids()`**：为 `glm5next::PreparedPrompt`（[frontend.h](../../src/models/glm5next/frontend/frontend.h#L14-L31)）与 `inkling2::PreparedPrompt` 暴露只读 `token_ids()`，消除 [cluster_engine.h](../../src/runtime/engine/cluster_engine.h#L234) 的 `if constexpr`。
   - **修复 `ClusterEngineCore::snapshot()` 统计聚合缺陷**（[cluster_engine.h](../../src/runtime/engine/cluster_engine.h#L329-L399)）：补全 `speculative_attempted_per_position` / `speculative_accepted_per_position` / `speculative` 计数与 `kv_pools[i].capacity_page_groups` 累加；修正并行 DP 副本 `executions[k].exposure.total.total_ns` 误累加导致吞吐统计按 `1/DP` 缩放的问题。
   - **解除 `src/serve/request_log.cpp` 对 `<cuda_runtime.h>` 的越界依赖**（[request_log.cpp](../../src/serve/request_log.cpp#L9)）：将 GPU 设备信息查询收拢到 `core/device` / `Engine::description()`，并抽取 `request_log.cpp` 与 `operational_log.cpp` 重复的 4 组格式化 helper。
   - *注*：`qwen3_5/program/planning/startup.cpp:643` 的 `SM 12.0` 校验维持不动（除非确认其 groupwise-int 算子已覆盖 Spark `sm_121`）。

#### Wave 1 验收标准
- 本地（`rtx5090`）与 Spark0/Spark1（`dgx_spark`）全目标零新增警告编译通过；
- 全量受影响 CPU 单测（`ninfer_distributed_protocol_test`、`ninfer_domain_planner_test`、`ninfer_domain_cluster_e2e_test`、`ninfer_cluster_router_test`、`ninfer_cluster_engine_test`、`ninfer_distributed_moe_policy_test`、`ninfer_stage_runtime_test`）全部通过；
- RTX 5090 GPU 单测（`ninfer_distributed_moe_ep_test`、GDN/KDA replay 单测）全部通过；
- 双机 DGX Spark `Qwen4Exp` `DP2+EP2` Graph 抽检确认 `ninfer_bench` `prefill_tokens_per_second` / `decode_tokens_per_second` 统计准确且性能零回退。

---

### Wave 2 · MoE 调优表/后端收口、`EngineCore` 拆解与 `distributed/` 精修（高杠杆核心重构）

**目标**：彻底解决 `EngineCore` 上帝类、双轨执行分叉、`if constexpr (requires)` 蔓延、MoE 15 份重复调优表、`DistributedMoeBackend` 泛化及多卡基础设施接线，直接为 Phase 2（P2 Lookahead / P3 PD / P4 N-Stage PP / 8–16 芯扩展）扫清障碍。

#### 实施清单
1. **MoE 调优表统一与 `DistributedMoeBackend` 泛化（面向 EP8/16 + GLM 类多卡）**：
   - 删除 `src/ops/moe/topk_sigmoid_swiglu_moe/` 下 4 份拷贝的 `h4096_*` shape 文件（258 LOC），在 [topk_sigmoid_swiglu_moe/entry.cpp](../../src/ops/moe/topk_sigmoid_swiglu_moe/entry.cpp#L46-L93) 全部统一委托给 `detail::moe_routed::execute_contribution`（核对 `direct_assignments` / `active_tokens` 语义一致）。
   - 将 `topk_softmax_swiglu_moe`（11 份，612 LOC）与 `routed_swiglu/cuda` 重复的 shape 调优表收拢为每 `(format, target, shape)` 唯一权威 `select_*_plan(..., fused_router)`，逐项核实 `h2560_i640` / `q4_q5` 漂移差异并保持双平台基准零回退。
   - 按 **D3 / D6** 泛化 `DistributedMoeBackend`（[distributed_moe.h](../../src/models/common/moe/distributed_moe.h)、[distributed_moe.cpp](../../src/models/common/moe/distributed_moe.cpp)）：
     - 用显式 `DistributedMoeLayerInputs`（支持 SoftmaxGated / SigmoidBiased 路由与 None / GatedShared / UnscaledClampedShared 共享专家）替代 `const moe::Parameters&`；
     - 为 `glm5next` 接入 `DistributedMoeBackend` 与真 `ZeroSourceWork`（复用既有算子，无需新增 GLM CUDA 算子，打通未来 8/16 芯 `DP+TP+ADP+EP>TP` 路径）；
     - 将 `DeviceVarlenMoeBackend` 私有常驻的 `routed_ws` 改为借用主 `MemoryArena`，避免 EP=8/16 下多 GiB 显存常驻膨胀；
     - 清理过薄的 `src/models/common/moe/execution.{h,cpp}`。
2. **统一 4 模型 `Session` 合同，消灭 `if constexpr (requires)` 蔓延**：
   - 在 `src/runtime/contract/execution.h` 引入 `PrefillStepHints{domain_max_tokens}` 与 `DecodeStepHints{force_eager, bucket_rows, domain_max_tokens, max_draft_tokens}`。
   - 统一 4 个模型 `Session` 的 `start_prefill(..., PrefillStepHints = {})`、`start_decode(..., DecodeStepHints = {})`、`decode_graph_rows()`、`start_zero_source(bool, std::uint32_t = 0)`，一次性删除 [engine_execution.inl](../../src/runtime/engine/engine_execution.inl) 与 [causal_score_core.h](../../src/runtime/engine/causal_score_core.h) 中全部 7 处 `if constexpr (requires)` 补丁。
   - 给 `tests/` 中的 mock `Connection` / `Program` 补默认空方法，大幅消减 `src/runtime/executor/worker_loop.h` 中的 15 处 `if constexpr (requires)`。
3. **`EngineCore` 拆解、单机/域托管统一与前缀路由真实接线**：
   - **第一步（统一执行循环与请求泵，守住 5090 单机低延迟底线）**：
     - 给 `ExecutionDomain` 新增显式 `wake()`，删掉 [cluster_engine.h](../../src/runtime/engine/cluster_engine.h#L100-L103) 的 `cancel(UINT32_MAX, 0)` hack 与多余的 `HostedReplica` 包装。
     - 抽出共享 `prepare_step()` + 4 个 `submit_*_step()`，统一单机与托管执行路径（并评估单机直接走轻量 1-replica `ExecutionDomain` 时 5090 短步延迟零回退）；补全托管路径对 `decision.draft_tokens` 和 `Prefill` `decision.micro_batches`（PP 多 flight）的传递，保留单机 `prepare_speculative_startup()`。
     - 抽出共享 `RequestWaiter` 与 `prepare_request_record()`，消除 `EngineCore` 与 `ClusterEngineCore` 之间 ~200 行重复的 `Submission` / `wait_for_admission()` / `wait_for_request()`（同时补全 `ClusterEngineCore` 缺失的 `ConsumerGuard`）。
   - **第二步（按所有权拆分为 4 个协作者）**：
     - 拆分 `HostExposureTracker`（非模板）、`CompletionBatcher`、`FlightTracker`、`AdmissionAndReclaimController`，把 `EngineCore` 本体从 4,833 行 / 72 字段压回 ~700–900 行薄协调壳。
     - 在 [src/runtime/engine/engine.cpp](../../src/runtime/engine/engine.cpp#L189-L204) 停止为纯单卡模型（`Qwen35`、`Inkling`）实例化 `ClusterEngineCore` / `ClusterScoringCore`（模板实例 8 → 6）。
   - **第三步（按 D2 真正打通多副本前缀亲和路由与容量遥测）**：
     - 在 `EngineCore::emit_host_telemetry()` 中导出真实 `LogicalPrefixCatalog` 快照（基于模型真实 `PrefixKey`，删除 `cluster_engine.h:238-247` 临时 FNV 哈希）并填充 `capacity_tokens` / `used_tokens` / `evictable_tokens`，让双 Spark `DP2` 与未来 `DP4/8`、`PD` 路由真实生效。
4. **`src/distributed/` 精准清理与 8/16 芯能力激活（按 D4）**：
   - 把 `detail::NativeProgress` 隐藏进 `CommunicationContext::Impl`（消除 [communication.h](../../src/distributed/communication.h#L19-L21) 的 Spark 平台泄露及 `communication.cpp` 7 处 `#ifdef`）。
   - **保留并激活** `interconnect_tier()` / `group_interconnect_tier()`（8/16 芯分层互联基础），将 `validate_communication_budget()` 接入 `prepare_communication()` 启动检查，为 `control_transport_limits()` 启用合理生产心跳/租约默认值（支持 8/16 芯静默挂死检测）。
   - 删掉 0 调用的 `ReplicaGroup::transport()`、`NodeProcessSupervisor::domain_exits()`；抽取统一 `eventfd` 小工具复用至 `launch.cpp` / `transport.cpp` / `reactor.cpp`；合并 `ReplicaChannel::await()` 与 `ExecutionGroup::receive_all()`；用 `wait_domain_exit()` 替代 `bootstrap.cpp:239,275` 的 2ms sleep 轮询；将 `transport.cpp` 5 路流量统计收束为 `std::array<TrafficAccounting, 5>`；抽取 `native/collective.cu:445-544` 重复的 RX tile 循环为 `__device__` helper；将 `nccl.cpp:341-342` 的每 peer 8B H2D 拷贝合并为单次拷贝。

#### Wave 2 验收标准
- 双平台（`rtx5090` + `dgx_spark`）全目标编译通过，测量 `engine.cpp` 编译时间显著下降；
- 全量 runtime / distributed / MoE 单元测试通过（含双机 Spark `ninfer_distributed_execution_test --backend native` & `--backend nccl`、前缀亲和路由真实命中测试）；
- RTX 5090 单机低延迟基准（`Qwen3.6` / `Inkling2`）与双机 DGX Spark 基准（`Qwen4Exp` `DP2+EP2` L2 Graph + `TP2` + `PP2` 102K Prefill、`GLM5Next` `tp2+adp2+ep2`）对比 Wave 1 基线确认**性能零回退、数值合同完全一致**。

---

### Wave 3 · `src/models/` 根治克隆膨胀与 `serve/` 收敛（最高长期净减量）

**目标**：消除现代模型控制面 79%–95% 的复制粘贴（预计净删 **~8,000–10,000 LOC**），让 P2（Lookahead 回滚）、P3（PD Context 导入导出）、P4（PP 多 flight `computes[]`）只需在一处实现并同时覆盖所有多卡模型。

#### 实施清单
1. **统一现代模型本地与分布式启动管线（~500+ LOC 净减）**：
   - 按 **D7** 将 `qwen4_exp` 本地启动迁至 `build_prepared_local_model`（`qwen4_exp` 已有完整 `RankPreparation`），删除 `qwen4_exp/program/graph_preparation.{h,cpp}`；`qwen3_5` 保持稳定冻结（如后续不再扩展 `qwen3_5`，仅保留极简本地启动入口即可，不强行大改）。
2. **抽出 `models/common/` 编解码与工作校验公共层（~850 LOC 净减）**：
   - 提取 `models/common/wire.{h,cpp}`（复用 `qwen4_exp/wire.cpp` 与 `glm5next/wire.cpp` 71% 相同的原语编解码）与 `models/common/vision/wire.{h,cpp}`（复用 `parallel/inputs.cpp` 81% 相同的分块 Vision 传输）；
   - 提取 `models/common/work.{h,cpp}`（复用 `qwen4_exp` / `glm5next` / `inkling2` 70%–88% 相同的 `WorkContract` 校验）与 `models/common/frontend/prefix_identity.{h,cpp}`（合并 `glm5next` / `inkling2` 95%+ 相同的实现）。
3. **收敛 `qwen4_exp` + `glm5next` + `inkling2` 的 `session/` 克隆状态机（~7,000–8,500 LOC 净减，按 D7）**：
   - 将 79%–95% 同构的 `glm5next/session/`、`inkling2/session/`、`qwen4_exp/session/` 收敛为参数化的 `models::common::ModelSession<Traits>`，各模型仅保留 300–500 LOC 的 `SessionTraits`（continuation 元数据、host cache 策略、multi-flight、speculative route、prompt traits）。
   - 直接让 `glm5next` 免费获得 `qwen4_exp` 已验证的多 flight `computes[]`（为 P4 N-Stage PP 铺路），同时消除 `glm5next` / `inkling2` 残留的 5 个空 Host Cache throw/0 桩方法（`start_demote` 等）。
   - 冻结 `qwen3_5/session/`（不重写旧一代 5,725 行单卡逻辑）。
4. **消除 `program/` 三层转发与 `FrameGuard` 裸指针（~1,200 LOC 净减）**：
   - 将 `RankProgramImpl` 成员方法改为显式接收 `ComputeFrame&`，删除 3 份拷贝的 `FrameGuard` 与裸成员 `ComputeFrame* compute`；
   - 简化 `RankProgram -> RankProgramImpl -> StageProgramRuntime -> *StageKernel` 机械转发层。
5. **外围子系统收尾（`serve/`、`product/`、`artifact/`、`core/`）**：
   - 在 `src/serve/` 抽取共享 `SseStreamPump`（消除 `openai_chat_http.cpp` / `anthropic_messages_http.cpp` / `openai_responses_http.cpp` 52%–61% 相同的流式泵与取消样板），拆分 `Metrics::render()`（560 行单函数）；
   - 在 `src/product/` + 各模型启动边界对模型专属 `EngineOptions`（`--swa-kv-dtype`、`--ple-placement`、`--linear-state-dtype`、`moe.*`）增加显式不支持校验或告警；
   - 小幅拆分 `src/artifact/materializer.cpp::materialize()`（335 行）与 `src/core/context_pool.cpp`（1,269 行）；评估是否将 `expert_priority.cpp`（1,515 LOC）与 `moe_priority.cpp`（707 LOC）静态整数表移出 C++ 源码。

#### Wave 3 验收标准
- 全模型测试集回归通过（`tests/models/qwen4_exp/*`、`tests/models/glm5next/*`、`tests/models/inkling2/*`、`tests/models/qwen3_5/*`、`tests/models/common/*`、`tests/test_openai_*`、`tests/test_anthropic_*`）；
- 双机 DGX Spark（`Qwen4Exp` 全模式 + `GLM5Next` `tp2+adp2+ep2`）与 RTX 5090（`Inkling2` + `Qwen3.6`）端到端推理与性能基线零回退。

---

## 五、协作节奏建议

每进入一个 Wave，按 **3 步短闭环** 推进：
1. **敲定清单**：确认该 Wave 的具体决策项与改动边界；
2. **小步实施 + 独立验证**：只改该 Wave 范围内文件，跑齐 CPU + 5090 + 双 Spark 对应测试与性能抽检；
3. **干净提交**：按 Conventional Commit 归档当前 Wave，再共同敲定下一 Wave 或切入 Phase 2。
