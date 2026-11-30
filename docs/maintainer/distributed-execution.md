# 分布式执行

单 rank 在进程内直接调用，多 rank 由协调进程按执行域集中调度并下发给独立 worker；
模型数学、Context 所有权和提交语义遵循[Engine 架构](engine-architecture.md)。

## 并行几何与执行域

并行配置沿正交维度表达，总卡数满足 `world_size = dp * pp * tp`：

- **DP**：完整模型副本数。每个副本拥有独立的请求集合、KV/State Context 与非 MoE 计算。
- **PP**：流水线阶段数，阶段层数可均分或由 `stage_layers` 显式指定。
- **TP**：单个副本内的张量并行；`tp = 1` 时层内无 TP 通信。
- **ADP**：仅在 `tp > 1` 时生效的副本内 Attention DP（严格满足 `adp | tp`），在 TP 组内按请求分配 attention owner。
- **EP**：路由专家并行（满足 `ep | (dp * tp)` 且不跨 PP stage）。`ep <= tp` 构成按副本解耦的执行域与故障域；`ep > tp` 构成跨 `ep / tp` 个 DP 副本的耦合执行域与故障域。
- **Vocab TP**：LM Head 与草拟词表头的词表并行（默认随 `tp`，显式可设为 `vocab_tp | max(tp, ep)`）。

多副本部署由 [ClusterEngineCore](../../src/runtime/engine/cluster_engine.h) 统一接管请求，
经无锁前缀指纹与联合代价路由器 [ClusterRouter](../../src/runtime/router/cluster_router.h) 路由至目标副本。
每个执行域由单线程 `epoll` Reactor（[ExecutionDomain](../../src/runtime/domain/execution_domain.h)）与
[DomainStepPlanner](../../src/runtime/domain/step_planner.h) 驱动：

- 解耦域（`ep <= tp`）：每个副本独立推进，单个故障域失效时由路由器隔离并重排未绑定请求，不波及健康域。
- 耦合域（`ep > tp`）：域内副本在同一 Reactor 线程上统一协调 Graph 桶、EP/MTP/Vocab 集合步次，空闲副本以轻量 `ZeroSource` 同步参与集合通信，避免跨副本锁竞争与双睡眠割裂。

具体并行支持组合与权重切片由各模型的 `ParallelPlan` 决定。

## 进程、控制面与失败隔离

协调进程持有 Frontend、路由器、调度器、模型 Session 和 ContextDirectory；每个 worker 持有本地 CUDA
环境、权重、RankProgram 与数据通信资源，不自行决定请求或缓存来源。

[NodeProcessSupervisor](../../src/distributed/launch.h) 在单一常驻线程管理全部本地（`posix_spawn`）与远端
（非交互 SSH）worker 进程生命周期与日志管道。本地与远端 worker 均绑定父进程生命周期（`PR_SET_PDEATHSIG`），
故障域终止采用并行 `SIGKILL` 与异步/析构同步回收，避免僵尸或孤儿进程残留。

控制面按节点位置自动选择传输（[bootstrap](../../src/distributed/bootstrap.h)、
[ShmControlHub](../../src/distributed/shm_control_channel.h)）：

- **同机 worker（`auto` / `shm`）**：通过匿名 `memfd` + Unix Socket `SCM_RIGHTS` 建立无锁 SPSC SHM 环形队列与共享 Broadcast Slab（`Broadcast + Delta` 单次写入扇出），零 `/dev/shm` 命名文件残留；worker 主线程持有进程间 `PTHREAD_MUTEX_ROBUST` 活性锁，进程被 `SIGKILL` 时由内核 `exit_robust_list()` 在驱动显存回收前亚毫秒级唤醒协调端。
- **跨机 worker（`auto` / `tcp`）**：透明复用持久 TCP 控制连接；同一执行域内支持同机 SHM 与跨机 TCP 混合运行。
- Worker 主循环（[WorkerLoop](../../src/runtime/executor/worker_loop.h)）按配置的可调活跃自旋与阻塞间隔在 `epoll` 上事件驱动推进。

## 启动与失败

准备过程依次建立执行组、模型计划、权重和必要通信资源，协调 Graph 校准、容量选择和正式准备。
每个 rank 先报告本地准备结果，协调侧收齐后才允许进入涉及 collective 的阶段。
不能让一侧在准备失败后退出，另一侧仍自行进入下一次通信。

资源按 rank 报告；共享物理内存还计入协调节点自身的控制与 Frontend 开销。
Context 容量可不对称，模型声明每个 placement 所需的完整工作集，公共容量求解使用这些事实。
预算和 Graph 重建计费见[启动资源](engine-architecture.md#启动与资源准备)。

启动事件带 rank/node 与阶段身份，进度转发有界且允许合并。终态保留最后进度，展示失败不影响
引擎启动控制。Worker 报告的原始加载原因优先于随后观察到的连接关闭或退出码；协调侧补充来源，
不以通用进程错误覆盖具体原因。

正常结束等待既有工作和消费者完成，再销毁图与存储。通信或执行组失败时立即标记故障域隔离、中止在途请求并并行终止该域进程，不等待已无法成立的正常 collective 或长超时排空。

实现入口：[ExecutionGroup](../../src/distributed/bootstrap.h)、
[准备编排](../../src/runtime/executor/preparation.h)、
[rank 准备](../../src/runtime/executor/rank_preparation.h)。

## 命令与完成

控制消息按字段编码拥有型数据，不传进程指针或 C++ 对象内存。执行组使用同一套内部合同，
没有跨版本兼容层。消息顺序、ticket 和 frame generation 防止迟到结果作用于新请求。

Executor 在接收工作前保障后续 supply、commit、discard 与完成事件的额度。普通工作占满队列，
不能阻止已有 ticket 收尾。大媒体输入通过独立有界输入传输；Context 动作按批传递，
整个事务持续持有源与目的。控制描述不随整个物理池容量展开。

Compute 的结果由指定结果方交付，退役覆盖全部必要参与者；Context 发布同样等待完整参与集合。
各 rank 可以有不同的本地动作与地址，但最终采用同一逻辑前缀。Host decision 输入属于原 ticket，
其消费和传输寿命独立于 Host 函数返回。

[Executor 合同](../../src/runtime/executor/contract.h)维护事件含义；
[模型 Context 动作](../../src/models/common/context/contract.h)维护局部与 peer 范围的交接。

## 数据通信、分布式 MoE 与耦合词表

模型声明逻辑通信组、操作与容量需求；物理通信组按成员与域去重，并携带只读拓扑与带宽画像
`GroupFabricProfile`（以及对称显存窗口注册与可选执行提示 `CommExecutionHint`）。
双 rank Spark 优先选择 Native RDMA，其他组合按共享能力选择 NCCL；后端决策归属
[communication](../../src/distributed/communication.h)。

- **黑盒分布式 MoE**（[DistributedMoeBackend](../../src/models/common/moe/distributed_moe.h)）：
  统一封装 Router、Dispatch、本地路由专家计算、Shared Expert 与 Combine，返回当前 rank 语义完整的 FFN 输出，模型层不感知底层通信协议。后端工厂按 `GroupFabricProfile` 与配置（`distributed.moe_backend`）自动在变长 All-to-All（`DeviceVarlenA2ABackend`）、稠密 `AllGather + ReduceScatter`（`DenseAgRsReferenceBackend`）或通过注册表扩展的平台后端间选择。
- **Candidate-First 耦合词表**（[CoupledVocabExecutor](../../src/models/common/vocabulary.h)）：
  在 `vocab_tp > tp` 跨副本词表并行下，各 rank 先就地对本分片词表输出抽取紧凑 Top-K 候选（`Keys` / `KeysWithLse`）或 MTP Greedy ArgMax，再经 `vocab_tp` 组完成候选交换并在属主 rank 本地采样，热路径不常驻、不交换全词表 logits；仅在 Grammar 约束或惩罚需要全词表 logits 时按单列懒回退。

同一执行要求各参与方匹配通信次序、count、dtype 与角色。某侧没有本地 expert、attention 行或采样列时，
仍通过 `ZeroSource` 履行已安排的通信。多个 communicator（TP / EP / Vocab）的相对提交顺序属于模型执行合同。

计算和通信可以一起捕获。上下文桶变化时，按 `ContextBucket` 在固定外层图内更新 Attention/Indexer
的局部 kernel 参数切片，保持通信节点和缓冲稳定。只有实际需要不同计算几何或通信形状时才创建图变体，
不按 owner 向量、采样方式和每行接受长度枚举图。

多请求 Packed Prefill 保持 Eager 执行：GLM ADP 在冻结分组阶段按 attention owner 排列成员，使每个 rank
的 MLA/Indexer 仅处理本地 owner 段的打包视图（`local_mla_ragged`）并并行推进，同时 KDA、mHC 与 FFN
仍在 TP 组上消费统一全局打包 token 流；TP2 下的 DFlash2 打包上下文特征按 rank 局部切片单次汇聚并广播后，
一次性物化所有段的局部上下文 KV。

权重分片后的普通 Linear/MoE 贡献遵循既有输出数值合同，分布式层不统一强制 FP32。
Router、selection 和 token 决策需要共同离散结果时，由模型保证生产方式与消费一致。

模型放置见 [Qwen4Exp](qwen4_exp-model.md#并行与放置)和
[GLM5Next](glm5next-model.md#并行与放置)；通信代码见
[distributed](../../src/distributed/)和[collective Op](../../include/ninfer/ops/collective.h)。
