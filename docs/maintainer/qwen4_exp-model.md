# Qwen4 架构（Qwen4-35B-A3B / Qwen3.8-Flash-Next）

Qwen4-35B-A3B 与 Qwen3.8-Flash-Next（兼容历史 `Qwen4Exp` 制品）共用统一 Qwen4 架构：GDN/QSA、
四路 Gated Residual（HC）、MoE 与可选 PLE 的组合。实例维度来自 config，逻辑权重来自绑定；
不根据 checkpoint 名称选择另一套层实现。
主要入口为 [config](../../src/models/qwen4/config.cpp)、
[load](../../src/models/qwen4/load/)和 [execution](../../src/models/qwen4/execution/)。

## 主干与状态

```text
embedding / Vision features → 四路 residual
  → attention HC → GDN 或 QSA → HC combine
  → FFN HC → routed + shared MoE → HC combine
  → final HC mixer → Main head
```

PLE 在配置指定层的 attention HC 前加入。HC 的 streams 是特征轴，不增加 GDN、QSA 或 MoE
的 token 数。Final mixer 的 sample hidden 与 mixer 前的四流 residual 是不同结果，
MTP conditioning 使用后者，并在进入 MTP stem `fc_hidden` 前对其完整 `4*H` 宽度执行全局
`ops::rmsnorm`（`pre_fc_norm_hidden`）。

GDN 从 HC 输入形成 QKVZ 和 controls。Q/K/V 经过因果卷积与 SiLU，Z 绕过卷积；
递推输出经过直接 gamma 的 head norm 和 `sigmoid(Z)`，再投影回 hidden。
Conv 的 SiLU 与输出 gate 的 sigmoid 分属不同位置。

QSA 保存完整主 K/V；四 token 压缩只作用于 index key。完整块的 pooled key 经 norm/RoPE
参与打分，所有 query heads 共用 TopK 块集合；Sparse GQA 另消费未完成块的可见 tail。
Indexer score 不加入 attention logits。Raw index tail 与位置属于定长 State，完整历史属于 KV。

完整 checkpoint 还包含 GDN、PLE conv、continuation hidden 及启用 MTP 时所需的状态。
Raw token 账本与模型前沿归 Session。具体恢复、共享和分配沿用[Context 管理](context-management.md)。

## 权重选择与合并

精确参数映射由 [converter](../../tools/convert/qwen4.py) 与
[official_recipes.py](../../tools/convert/official_recipes.py) 维护。两个正式 recipe 的主要取舍：

### Qwen4-35B-A3B（`qwen4_35b_a3b`）

| 角色 | 选择 |
|---|---|
| Main 与 MTP routed experts（40 + 1 层，E=256, K=8, I=512） | NVFP4（`batched_block_scale_k16_m128x4_v1`）+ 离线激活校准（82 组），允许 A4 |
| GDN / QSA / HC / Shared Expert / MTP 线性投影、Token Embedding、Main Head | 行缩放 FP8（`fp8_e4m3fn_row_bf16`），线性投影允许 A8 |
| GDN `a/b` 控制投影、Router、Norms、卷积 tap | BF16 / FP32 保留精度 |
| Vision（27 层 ViT） | Q4/Q5/Q6/Q8/BF16 混合精度（~0.26 GiB） |
| PLE table（10M 行 × 2048 维，128 分片） | NF4（`row_paged_g16_4k_v1`，约 10.7 GiB；RTX 5090 驻留 Host RAM，单机 Spark 驻留 Device） |
| DFlash2 因果滑窗草稿模型（5 层，`sliding_window=2048`, `block_size=8`） | 注意力与 MLP 投影 `q8_g32_fp16`，卷积/selector/norm 保留 BF16/FP32（合计 ~410 MiB），共享 Main Embedding 与 FP8 Main Head |
| Optimized MTP head | 额外生成完整词表 Q4 A16，Main FP8 head 保持不变 |

### Qwen3.8-Flash-Next（`qwen3_8_flash_next`）

| 角色 | 选择 |
|---|---|
| Main routed experts | 导入 NVIDIA NVFP4，允许 A4 |
| GDN 大投影、Main QSA Q/gate 与 O | Q8 A16 |
| MTP routed experts | Block-FP8，允许 A8 |
| HC、控制投影、shared、主 head、Vision、其他保留投影 | BF16，保留对应数学边界 |
| PLE table | NF4，精确 BF16 lookup 出口 |
| Optimized MTP head | 从 Main 源 head 额外生成完整词表 Q4 A16，不裁词表 |

Offset norm 保留源 offset words，`1+w` 与 HC 缩放不提前折入低精度权重。
GDN/PLE convolution 转为 tap 外、channel 连续的布局，保持 tap 时间次序。
NVFP4 weight divisor 与 activation divisor 分属权重和 Use，见[权重与加载](weights-and-loading.md)。

合并投影保留逻辑角色。Main QSA 支持按表示分开（Flash Next）或单 parent 融合（Qwen4-35B-A3B FP8
按 `key_value_index_key_query_output_gate_index_query` 排列）；MTP 的 K、V、index-K 放在连续前缀，
完整投影与 history-only 计算共享权重，避免补齐历史时多次小 Linear。TP 先按角色切片再合并，不能把整个
QKV 类 parent 简单对半截断。LinearSplit 直接写各段连续输出，模型不重复整理这些投影结果。

## PLE

PLE 根据 raw token 的二、三元组 hash 查表，组合 lookup embedding，再经投影、gate 与
带 dilation 的卷积作用于 residual。视觉特征不替换 hash 输入的 token IDs。
Lookup、投影和卷积有各自表示与历史合同，表的驻留位置与外部替换不改变 Main 的消费语义。

- **多精度可选 n-gram 替换包**：除主模型内置的 NF4（`nf4_g16_e4m3fn` / `row_paged_g16_4k_v1`）外，支持通过 `--ngram-table FILE` / `model.ngram_table`（分布式为每节点 `distributed.nodes[].ngram_table`）显式加载独立 v3 覆盖包（`architectures=["NInferTableOverride"]`、`override_kind="ngram_table"`），支持 `q8_g32_fp16`（4 KiB 分页 AoS 布局 `row_paged_g32_4k_v1`，在 `W=128/160` 仅 0.39% padding）与无损 `bf16`（`contiguous_le_v1`）。仅替换静态查表 `text/layers/<L>/ple/table`，不动常驻 VRAM 的 `key`/`value` 投影、norms 与 `conv1d`。启动期执行五重校验（架构/模型类型、单层绑定集合、分片几何、格式布局及 280B `ple_hash_controls` 逐字节一致），无自动目录发现或静默回退；启用外部包时主模型内置 NF4 零 I/O 读取。
- **表驻留策略（`--ple-placement auto|device|host|disk`）**：
  - **Device 路径**：单机 Spark 运行 Qwen4-35B-A3B 与双机 Spark 分布式部署（分布式强制 Device，按 rank 分片独立物化并在握手期强校验跨节点 `ple_artifact_id` 一致；外部 4 KiB 分页表按 `device_alignment` 对齐分配）。
  - **Host RAM 路径**：仅用于独立显存目标（RTX 5090）；使用 `O_DIRECT` 流式加载（避免 10–40 GiB 表污染 OS page cache）剥离 4K 页尾 padding 后紧排进 2 MiB THP 内存，热路径以 AVX-512/AVX2/NEON 查表解码并异步上传至 GPU，完全避免 MoE 专家卸载或磁盘随机读瓶颈。统一内存目标（DGX Spark）只有 `device` 与 `disk` 两种语义，显式 `host` 在启动与规划阶段会被拒绝；显式 `device` 在容量不足时直接报错不静默降级。
  - **Disk 路径**：单机 Spark 运行 Flash Next 或内存受限时，按行从主模型或外部覆盖包（支持多卷 `.part-xxxx`）通过 `io_uring` `O_DIRECT` 读取，使用按 `align_up(row_bytes, 16)` 寻址的有界行缓存与准备/上传槽。

数据生产可与前序计算重叠；Main 抓图不按 Host/Disk/Device 来源任意切碎。
PLE 缓存不属于请求 State，只有卷积历史和真实 token 前沿参与恢复。
`LoadSummary` 与 `prefill_signature` 均纳入 n-gram 表实际格式、布局、来源与放置策略。

实现入口：[PLE](../../src/models/qwen4/ple/)、
[PLE Pipeline](../../src/models/qwen4/program/ple_pipeline.cpp)。

## 并行与放置

| 部分 | 双 Spark 分工 |
|---|---|
| GDN / Sparse GQA | 按完整 heads TP；O 产生局部贡献后归约 |
| QSA Indexer | 投影、评分、index cache/tail 复制，供本地 GQA 使用 |
| HC / residual | 复制；消费完整归约结果 |
| Routed experts | TP2/EP1 时每个 expert 的 intermediate TP；TP2/EP2 时完整 expert EP |
| Router / shared | Router 复制，shared intermediate TP；贡献统一汇合 |
| Embedding / head | Embedding 复制，head 按词表 TP |
| PLE / Vision | PLE 表分片；Vision 权重复制、独立编码单元分工 |

EP 保留全局 expert IDs 和 route 系数，不在本地集合重新归一化。TP 的 GU 与 down 沿对应
intermediate 同时切分，block-FP8 必要时保值 refine。共享专家只贡献一次完整数学结果。

Router/Indexer 的复制决策使用一致的输入与计算条件；模型需要共同的离散结果，不能用单个
Op 的近似精度容限替代一致性要求。具体切片、expert 映射与通信由
[ParallelPlan](../../src/models/qwen4/parallel/plan.cpp)维护。

RTX 5090 运行 Qwen4-35B-A3B 时全部 Main/DFlash2（或 MTP）/Vision 权重（~20.0–20.5 GiB）直接常驻显存，仅 PLE 驻留 Host RAM；
单机 DGX Spark 运行 Qwen4-35B-A3B 时全部 Main/DFlash2（或 MTP）/Vision 与约 10.7 GiB NF4 PLE 权重均直接常驻 Device（统一内存受限时退回 Disk，不走 Host 路径）；
RTX 5090 运行超大模型（Flash Next）时仍可通过[expert cache](expert-weight-cache.md)执行 Main experts 的 CPU/GPU 混合路径。
Spark 使用 GPU 计算；Context 每 rank 持有本地 State/KV，普通 TP histories 构成完整共同恢复点。

## MTP、DFlash2、Vision 与 Graph

MTP 使用私有 HC/QSA/MoE 层，与 Main 共享 embedding，默认共享 Main head；optimized 时只改变
其 draft head 绑定。Conditioning 为 Main 四流 residual，经全局 `4*H` RMSNorm 后进入 stem。

单机 Qwen4-35B-A3B（RTX 5090 与单机 DGX Spark）同时支持因果滑窗 **DFlash2**（5 层 `sliding_window=2048`、`conv_kernel_size=2`、
`selector_rank=256 / top_k=16`、`block_size=8`）：从指定 Main 层的 `attention_hc` 边界采集四流均值特征，
经分组因果卷积与低秩 selector 融合注入草稿网络，并与 Main 共享词表 embedding 与输出 head（`--proposal-head full`
复用 FP8 Main head，`--proposal-head optimized` 使用额外 Q4 完整词表草稿 head）。草稿滑窗 KV 随请求状态归属
Context 池统一管理与迁移；RTX 5090 的 Host PLE 在 DFlash2 verify 轮按块一次性准备并回传，单机 Spark 则直接从 Device PLE 查表。
稳定前沿、首步采用、自适应验证长度与真实 conditioning 的 history repair 见[Speculative 执行](speculative-decoding.md)。

Vision 复用 Qwen tower 与 MRoPE 输入机制。编码 features 与 prefill 窗口按真实媒体 spans 交接，
状态与前缀身份同时包含媒体和位置。资源机制见[Frontend](frontend.md)。

Resident decode 捕获连续设备主体，QSA 按 `ContextBucket` 在扁平图内更新局部 kernel 参数切片（RTX 5090
与单机 DGX Spark 均支持最高 256 槽位 bucket patch）。普通/MTP 的决定与最终状态采用保留各自依赖边界。Offload 保留 CPU
expert 所需交接，Prefill、Replay 与 Vision encoder 使用 eager。纯文本多请求 Prefill 在 eager 路径上沿
GDN、因果卷积、Host/Device PLE（`ngram_embedding_lookup` / `ple_conv` / `ple_state_extract`）、
QSA（`prepare_update` / `indexer` / `sparse_gqa`）与 MTP 历史补齐（`qsa_prepare_kv_update`）全链路执行原生 ragged 打包，
末尾以 `scatter_ragged_last_columns` 与 `ops::gather` 完成 `sample_hidden` 写回及批量采样汇聚。
图目录和节点选择属于 [Program](../../src/models/qwen4/program/)，
不在文档维护 executable 数量或逐 shape 的分派表。
