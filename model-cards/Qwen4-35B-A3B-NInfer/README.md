---
library_name: ninfer
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
tags:
- ninfer
- qwen4
- nvfp4
- fp8
- dflash2
- mtp
- blackwell
- rtx-5090
- dgx-spark
- multimodal
- conversational
- cuda
model-index:
- name: Qwen4-35B-A3B-NInfer
  results:
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: GPQA-Diamond
      type: gpqa_diamond
    metrics:
    - type: accuracy
      value: 87.12
      name: Mean sample accuracy (4 repeats, 0-shot, rule)
    source:
      url: https://github.com/Neroued/ninfer/blob/master/model-cards/Qwen4-35B-A3B-NInfer/evaluation.json
      name: NInfer / EvalScope 1.10.0
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: AIME 2026
      type: aime26
    metrics:
    - type: accuracy
      value: 94.44
      name: Mean sample accuracy (3 repeats, 0-shot, rule)
    source:
      url: https://github.com/Neroued/ninfer/blob/master/model-cards/Qwen4-35B-A3B-NInfer/evaluation.json
      name: NInfer / EvalScope 1.10.0
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: AIME 2025
      type: aime25
    metrics:
    - type: accuracy
      value: 96.67
      name: Mean sample accuracy (3 repeats, 0-shot, rule)
    source:
      url: https://github.com/Neroued/ninfer/blob/master/model-cards/Qwen4-35B-A3B-NInfer/evaluation.json
      name: NInfer / EvalScope 1.10.0
  - task:
      type: text-generation
      name: Text Generation
    dataset:
      name: IFBench
      type: ifbench
    metrics:
    - type: prompt_level_strict
      value: 45.67
      name: Prompt-level strict accuracy (0-shot, rule)
    - type: prompt_level_loose
      value: 54.33
      name: Prompt-level loose accuracy (0-shot, rule)
    source:
      url: https://github.com/Neroued/ninfer/blob/master/model-cards/Qwen4-35B-A3B-NInfer/evaluation.json
      name: NInfer / EvalScope 1.10.0
  - task:
      type: image-text-to-text
      name: Image Text to Text
    dataset:
      name: MMMU-Pro (standard, 10 options)
      type: mmmu_pro
    metrics:
    - type: accuracy
      value: 76.3
      name: Accuracy (0-shot, rule)
    source:
      url: https://github.com/Neroued/ninfer/blob/master/model-cards/Qwen4-35B-A3B-NInfer/evaluation.json
      name: NInfer / EvalScope 1.10.0
---

# Qwen4-35B-A3B for NInfer

A single-file native NInfer v3 artifact of
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) with offline-calibrated Blackwell
W4A4 NVFP4 routed MoE experts, row-scaled FP8 projections and Main output head, paged NF4 10M-row
n-gram PLE table (automatically resident in Host RAM for **zero MoE expert CPU offload** on a single
32 GiB RTX 5090, or directly resident in Device memory on a single DGX Spark), 27-layer Vision encoder,
native 1-layer MTP (+ optional full-vocabulary Q4 proposal head), and the integrated 5-layer causal
sliding-window DFlash2 speculative draft model
from [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

Use it with [NInfer](https://github.com/Neroued/ninfer) for CLI generation or OpenAI-/Anthropic-compatible
HTTP serving on RTX 5090 (`sm_120a`) or a single DGX Spark (`sm_121a`). The native architecture is `Qwen4MoeForCausalLM`: a 40-layer
hybrid Gated DeltaNet (30 layers) and Qwen Sparse Attention (10 layers, 2 KV heads × 256 dim with
4×-compressed indexer keys) backbone with 4-stream gated residuals (HC), 256 routed experts
(top-8, 3B active), and a 20B-parameter 10M-row n-gram PLE table. The artifact embeds the tokenizer,
chat template (`qwen4.jinja`), generation config, PLE hash controls, and image/video processor
configs. `.ninfer` files are consumed directly by NInfer.

## Download

```bash
hf download neroued/Qwen4-35B-A3B-NInfer \
  qwen4_35b_a3b.ninfer --local-dir models
```

The base artifact is a single **31.86 GiB** (`34,205,684,228` bytes) v3 file with an embedded
10M-row paged NF4 n-gram PLE table (recommended default).

Optional standalone higher-precision n-gram table overrides are also published in this repository:

```bash
# Optional Q8 override (20.35 GiB, single file)
hf download neroued/Qwen4-35B-A3B-NInfer \
  qwen4_35b_a3b.ngram-q8.ninfer --local-dir models

# Optional lossless BF16 override (38.15 GiB, single file)
hf download neroued/Qwen4-35B-A3B-NInfer \
  qwen4_35b_a3b.ngram-bf16.ninfer --local-dir models
```

Verify whichever files you downloaded (run inside `models/` with [SHA256SUMS](SHA256SUMS)):

```bash
sha256sum --ignore-missing -c SHA256SUMS
```

File sizes, SHA-256 checksums, component geometry, companion overrides, and object inventory are
recorded in [artifact-manifest.json](artifact-manifest.json) and [SHA256SUMS](SHA256SUMS).

## Representation

| Weights | Stored representation | Execution policy |
|---|---|---|
| Routed MoE experts (40 Main + 1 MTP banks, 82 tensors) | Calibrated `nvfp4` (`batched_block_scale_k16_m128x4_v1`) + offline activation divisors (`82` tensors) | `AllowA4` (123 uses) |
| GDN/QSA/HC/shared-expert/MTP linear projections, token embedding, Main output head (336 tensors) | Row-scaled FP8 (`fp8_e4m3fn_row_bf16`, `row_scale_v1`) | `AllowA8` (520 uses) / `A16Only` (head/embed) |
| 10M-row n-gram PLE table (128 paged shards, ~10.73 GiB) | Paged NF4 (`nf4_g16_e4m3fn`, `row_paged_g16_4k_v1`); optional standalone Q8 / BF16 overrides available below | Host RAM on RTX 5090, Device on DGX Spark (`--ple-placement auto`) |
| 5-layer causal sliding-window DFlash2 (`W=2048`, `block=8`, ~410 MiB) | `q8_g32_fp16` attention/MLP projections (25 tensors) + BF16/FP32 conv/selector/norms | Shares Main embedding and FP8 Main head (`--proposal-head full`) |
| 27-layer Vision encoder (~0.26 GiB) | Mixed `q4_g64_fp16` / `q5_g64_fp16` / `q6_g64_fp16` / `bf16` | Eager Vision encoding |
| Optional full-vocabulary Q4 draft head (~0.25 GiB) | `q4_g64_fp16` (`row_split_k128_v1`) | `A16Only` (unloaded when `--proposal-head full`) |
| Norms, routers, GDN controls, conv taps, calibration divisors | BF16 (613 tensors) / FP32 (142 tensors) (`contiguous_le_v1`) | Retained precision |

Offline W4A4 activation calibration observed 272 mixed text, chat, and vision samples (`870,979`
tokens per layer across Main and MTP) and improved held-out text NLL by `-0.0075` relative to
`A16Only`.

## Optional higher-precision n-gram table overrides

The base artifact already embeds a 10M-row NF4 n-gram lookup table (~10.73 GiB). Two optional
standalone v3 companion artifacts (`NInferTableOverride`, `override_kind = "ngram_table"`) replace
**only** the static n-gram lookup table (leaving `key`/`value` projections, norms, and `conv1d`
resident in the base model) without reading the embedded NF4 table:

| File | Format / layout | File size | RTX 5090 Host RAM (`auto`) | Single DGX Spark Device (`auto`) |
|---|---|---:|---:|---:|
| `qwen4_35b_a3b.ninfer` *(embedded default)* | `nf4_g16_e4m3fn` / `row_paged_g16_4k_v1` | embedded (~10.90 GiB) | **10.73 GiB** *(64+ GiB RAM)* | **10.90 GiB** *(~30.5–31.1 GiB total, ~80 GiB KV)* |
| `qwen4_35b_a3b.ngram-q8.ninfer` | `q8_g32_fp16` / `row_paged_g32_4k_v1` | **20.35 GiB** (`21,846,065,152` B) | **20.27 GiB** *(64+ GiB RAM)* | **20.35 GiB** *(~39.9–40.6 GiB total, ~70 GiB KV)* |
| `qwen4_35b_a3b.ngram-bf16.ninfer` | `bf16` / `contiguous_le_v1` | **38.15 GiB** (`40,960,946,688` B) | **38.15 GiB** *(96+ GiB RAM)* | **38.15 GiB** *(~57.7–58.4 GiB total, ~52 GiB KV)* |

Loading is strictly explicit (no directory auto-discovery and no silent fallback):

```bash
# CLI / Serve / Perplexity: pass --ngram-table explicitly
./build/rtx5090-release/apps/ninfer-serve --config ninfer.local.toml \
  --ngram-table models/qwen4_35b_a3b.ngram-q8.ninfer

# Or set model.ngram_table in TOML; pass --ngram-table "" on the CLI to revert to embedded NF4.
```

`--ple-placement` accepts `auto`, `device`, `host`, or `disk`. On RTX 5090, `auto` falls back to
`disk` if available Host RAM (after the 8 GiB system reserve and Host context cache) cannot fit the
selected table; on DGX Spark unified memory, `auto` keeps all three precisions in Device memory and
rejects explicit `host`.

### 1M-token perplexity comparison

Measured with `ninfer-perplexity` on the full 16-stream `ninfer-ppl-1m-v1` corpus (**1,044,551**
scored tokens across English reference, English long-form, Chinese reference, and C++/CUDA code) on
RTX 5090 with Host RAM PLE (`--ple-placement host`) and identical base artifact `qwen4_35b_a3b.ninfer`:

| Scoring protocol | Embedded NF4 (NLL / PPL) | Q8 override (NLL / PPL) | BF16 override (NLL / PPL) |
|---|---:|---:|---:|
| `context=4096, stride=2048, kv=bf16` | `1.628225` / **5.0948** | `1.627257` / **5.0899** (`-0.00097` NLL) | `1.627484` / **5.0911** (`-0.00074` NLL) |
| `context=4096, stride=2048, kv=fp8` | `1.628279` / **5.0951** | `1.627844` / **5.0929** (`-0.00044` NLL) | `1.627677` / **5.0920** (`-0.00060` NLL) |
| `context=65536, stride=32768, kv=fp8` | `1.560661` / **4.7620** | `1.560597` / **4.7617** (`-0.00006` NLL) | `1.560041` / **4.7590** (`-0.00062` NLL) |

**Practical guidance:** the embedded NF4 table stays within `< 0.1%` relative PPL of Q8 and lossless
BF16 across both 4K and 64K contexts, so most users should stick with `qwen4_35b_a3b.ninfer` alone.
Download `qwen4_35b_a3b.ngram-q8.ninfer` if you have 64+ GiB RAM (or a DGX Spark) and want near-lossless
n-gram reconstruction (`0.999989` mean row cosine) at half the size of BF16; use
`qwen4_35b_a3b.ngram-bf16.ninfer` as a lossless reference.

## Run on RTX 5090

Build NInfer from source using its
[build instructions](https://github.com/Neroued/ninfer#build) with the `rtx5090-release` preset.
From the NInfer repository root:

```bash
cp examples/configs/rtx5090-qwen4-35b-a3b.toml ninfer.local.toml
# Set model.path to the downloaded qwen4_35b_a3b.ninfer file.
./build/rtx5090-release/apps/ninfer-serve --config ninfer.local.toml
```

[`rtx5090-qwen4-35b-a3b.toml`](https://github.com/Neroued/ninfer/blob/master/examples/configs/rtx5090-qwen4-35b-a3b.toml)
enables Vision (`1 GiB` window budget), FP8 KV (`--kv-dtype fp8`), FP32 GDN linear state, automatic
Host RAM PLE (`ple_placement = "auto"`), causal DFlash2 speculative decoding (`--spec dflash2
--draft-tokens 7 --proposal-head full`), CUDA Graph decode, a 4,096-token prefill chunk,
`memory_headroom = "1GiB"`, `max_context = 262144`, `max_concurrency = 8`, and public model alias
`qwen4-35b-a3b`.

For a single CLI request:

```bash
./build/rtx5090-release/apps/ninfer models/qwen4_35b_a3b.ninfer \
  --prompt "Explain hybrid linear and sparse attention briefly." \
  --max-context 16384 --max-tokens 2048 \
  --kv-dtype fp8 --spec dflash2 --draft-tokens 7 --proposal-head full
```

Resident device weights are **19.56 GiB** (`MTP0`, no Vision), **19.96 GiB** (`DFlash2 K=7`, no
Vision), and **20.22 GiB** (`DFlash2 K=7` + Vision), while the 10.73 GiB NF4 PLE table stays in Host
RAM. On a 32 GiB RTX 5090 with `memory_headroom = "1GiB"`, this leaves **~7.3–8.7 GiB** for the
automatic shared Device FP8 KV/State Context pool (~550K–820K estimated KV tokens). Native MTP3
(`--spec mtp --draft-tokens 3 --proposal-head optimized`) is also bundled in the same file.

## Run on DGX Spark

The same artifact runs directly on a single DGX Spark (`sm_121a`) built with the `dgx-spark-release`
preset:

```bash
cp examples/configs/spark-qwen4-35b-a3b.toml ninfer.local.toml
# Set model.path to the downloaded qwen4_35b_a3b.ninfer file.
./build/dgx-spark-release/apps/ninfer-serve --config ninfer.local.toml
```

[`spark-qwen4-35b-a3b.toml`](https://github.com/Neroued/ninfer/blob/master/examples/configs/spark-qwen4-35b-a3b.toml)
enables Vision, FP8 KV, FP32 GDN linear state, causal DFlash2 (`--spec dflash2 --draft-tokens 7
--proposal-head optimized`, with `--proposal-head full` and native MTP also supported), CUDA Graph
decode, and `ple_placement = "auto"`. On Spark unified memory, `auto` keeps all model weights and
the 10.9 GiB Device NF4 PLE table resident in Device memory (**30.5 GiB** `MTP0` / **31.1 GiB**
`DFlash2 K=7` with the Q4 proposal head, leaving **~80 GiB** for the automatic shared Device FP8
KV/State Context pool, ~5.5M–7.8M estimated KV tokens; `disk` fallback is available if constrained,
while explicit `host` placement is rejected).

## Features

- Text, image, and video prompts (27-layer ViT + MRoPE), streaming, tool calls, and constrained
  output (GBNF, regex, choice, JSON object/schema).
- Native causal sliding-window DFlash2 (`1..15` draft tokens, recommended `7`, adaptive length,
  `--proposal-head full|optimized`) and native 1-layer MTP (`1..5` draft tokens, `--proposal-head optimized|full`).
- CUDA Graph decode, exact text/multimodal prefix reuse, Host context cache spillover, and
  configurable resident-request capacity.
- Official Qwen4 thinking (`T=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0`) and
  non-thinking (`T=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5`) sampling presets
  switch automatically based on `enable_thinking` / `reasoning_effort` (`off`/`none`/`low`/`high`/`xhigh`,
  default `high`, `preserve_thinking=true`).
- CLI, OpenAI Chat Completions / Responses, Anthropic Messages, and offline perplexity scoring
  through the same Engine.

The context limit is per request (up to 1,048,576 positions in model config). Actual shared
KV/State capacity is reported at startup and depends on the selected KV dtype and enabled
components. NInfer returns tool calls to the client; it does not execute them.

## Performance

Both deployments below use FP8 KV, FP32 linear state, CUDA Graphs, a 4,096-token prefill chunk,
adaptive DFlash2 `K=7`, and Vision/prefix reuse disabled. See the
[complete serving report](https://github.com/Neroued/ninfer/blob/master/docs/performance/qwen4-35b-a3b.md)
for per-scenario breakdowns, step latencies, completion outcomes, charts, and reproduction commands.

### RTX 5090

Measured on December 5, 2026 on one NVIDIA GeForce RTX 5090 (SM 12.0, 32 GiB, CUDA 13.4, NInfer
revision `2e8058461`) with Host RAM NF4 PLE (zero MoE offload) and `--proposal-head full` (FP8 head).

Structured JSONL decode saturation (`150`-token prompt, `8,192`-token output budget, thinking
disabled, 0 preemptions):

| Concurrency | C=1 | C=2 | C=4 | C=8 | C=16 | C=32 |
|---|---:|---:|---:|---:|---:|---:|
| Steady decode (tok/s) | 1,288.6 | 1,826.2 | 2,754.3 | 4,476.3 | 6,689.5 | 9,197.5 |
| Full-batch step (ms) | 5.72 | 7.47 | 9.61 | 12.37 | 16.66 | 24.54 |
| DFlash2 acceptance | 92.1% | 84.7% | 79.3% | 85.4% | 85.1% | 87.1% |

On verbatim C++ refactoring (`copy_edit_cpp_4k`, `3,823`-token prompt, `4,096`-token budget), steady
decode scales from **860.3 tok/s at C=1** to **6,210.5 tok/s at C=32** (7.22× scaling, `24.92 ms`
step, 55.5%–56.9% acceptance).

Single-request Long NIAH context profile (mean across 5 seeds, `128`-token output budget):

| Prompt tokens | DFlash2 K=7 prefill (tok/s) | Server TTFT (s) | DFlash2 K=7 decode (tok/s) | MTP0 decode (tok/s) | Speedup vs MTP0 |
|---:|---:|---:|---:|---:|---:|
| 7,691 | 45,728.4 | 0.17 | 568.2 | 338.8 | 1.68× |
| 64,523 | 39,643.9 | 1.64 | 1,210.1 | 330.4 | 3.66× |
| 130,059 | 37,651.6 | 3.47 | 750.7 | 326.6 | 2.30× |
| 260,107 | 34,914.5 | 7.48 | 518.1 | 320.8 | 1.62× |

On the 75-request fixed serving corpus (`131,072` context limit), DFlash2 `K=7` reaches **661.5
tok/s at C=1** (859.0 tok/s Code, 993.7 tok/s Structured) and **1,993.6 tok/s at C=8** (2.97×
makespan speedup, 0 repetitive-suffix detections across all 466 published requests).

### Single DGX Spark

Measured on December 7, 2026 on one NVIDIA DGX Spark (GB10, SM 12.1, 128 GiB unified memory,
CUDA 13.4, NInfer revision `c64a4600f`) with Device NF4 PLE and `--proposal-head optimized`
(full-vocabulary Q4 head).

Structured JSONL decode saturation (`150`-token prompt, `8,192`-token output budget, thinking
disabled, 0 preemptions):

| Concurrency | C=1 | C=2 | C=4 | C=8 | C=16 | C=32 |
|---|---:|---:|---:|---:|---:|---:|
| Steady decode (tok/s) | 251.3 | 361.1 | 536.6 | 771.3 | 1,217.9 | 1,672.1 |
| Full-batch step (ms) | 28.19 | 37.39 | 51.84 | 69.48 | 92.20 | 133.75 |
| DFlash2 acceptance | 86.9% | 82.4% | 85.3% | 80.1% | 86.1% | 85.4% |

On verbatim C++ refactoring (`copy_edit_cpp_4k`, `3,823`-token prompt, `4,096`-token budget), steady
decode scales from **168.2 tok/s at C=1** to **1,096.7 tok/s at C=32** (6.52× scaling, `141.15 ms`
step, 54.9%–58.0% acceptance).

Single-request Long NIAH context profile (mean across 5 seeds, `128`-token output budget):

| Prompt tokens | DFlash2 K=7 prefill (tok/s) | Server TTFT (s) | DFlash2 K=7 decode (tok/s) | MTP0 decode (tok/s) | Speedup vs MTP0 |
|---:|---:|---:|---:|---:|---:|
| 7,691 | 8,573.8 | 1.03 | 92.0 | 68.7 | 1.34× |
| 64,523 | 7,885.3 | 8.32 | 156.6 | 64.9 | 2.41× |
| 130,059 | 7,562.6 | 17.22 | 180.2 | 61.5 | 2.93× |
| 260,107 | 7,009.8 | 37.14 | 91.1 | 55.5 | 1.64× |

On the 75-request fixed serving corpus (`131,072` context limit), DFlash2 `K=7` reaches **143.5
tok/s at C=1** (177.0 tok/s Code, 205.0 tok/s Structured) and **343.8 tok/s at C=8** (2.21×
makespan speedup, 2.40× decode throughput, 0 repetitive-suffix detections across all 466 published
requests).

## Evaluation

Recorded on **2026-12-05** through NInfer's public OpenAI Chat Completions service on one **RTX 5090**
(`build/rtx5090-release/apps/ninfer-serve` @ `2e8058461`) with EvalScope 1.10.0 (0-shot, rule-based
scoring, official Qwen4 Thinking sampling `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
presence_penalty=0.0`, template default `reasoning_effort="high"`), FP8 KV, FP32 linear state, Host
RAM NF4 PLE, adaptive **DFlash2 `K=7`** (`--proposal-head full`), CUDA Graphs, and a 4,096-token
prefill chunk.

| Benchmark | Primary metric | Score | Correct / scored | Repeats | Configuration |
|---|---|---:|---:|---:|---|
| GPQA-Diamond | Mean sample accuracy | **87.12%** | 690 / 792 | 4 | DFlash2 K=7, `C=16`, `262K` ctx, `131K` thinking budget |
| AIME 2026 | Mean sample accuracy | **94.44%** | 85 / 90 | 3 | DFlash2 K=7, `C=16`, `262K` ctx, `131K` thinking budget |
| AIME 2025 | Mean sample accuracy | **96.67%** | 87 / 90 | 3 | DFlash2 K=7, `C=16`, `262K` ctx, `131K` thinking budget |
| MMMU-Pro (`standard, 10 options`) | Accuracy | **76.30%** | 1,320 / 1,730 | 1 | Vision + DFlash2 K=7, `C=24`, `163K` ctx, `98K` thinking budget |
| IFBench | Prompt-level strict (loose) | **45.67%** (54.33%) | 137 / 300 (163 / 300) | 1 | DFlash2 K=7, `C=16`, `262K` ctx, `131K` thinking budget |

Additional IFBench metrics: instruction-level strict **49.33%**, instruction-level loose **57.17%**.

All 3,002 scored samples across the five benchmarks completed with **zero request failures and zero
truncations**. Original EvalScope scorer outputs are retained without dropping unparsed samples:

- **GPQA-Diamond / AIME 2026 / AIME 2025**: multi-repeat benchmarks omitted the API seed so repeated
  draws are independent (`max_tokens=163840`, `--thinking-budget 131072`). Reported scores are mean
  sample accuracies (not pass@k), with `0` truncated and `0` unparsed samples across all 972 draws.
  GPQA-Diamond (`87.12%`) aligns with the upstream BF16 reference (`86.9%`).
- **MMMU-Pro**: evaluated with `--vision --vision-memory-budget 1GiB`, `max_tokens=131072`,
  `--thinking-budget 98304`, and `seed=42`. Zero samples truncated; one response out of 1,730 was
  unparsed and remains in the reported `76.30%` total.
- **IFBench**: evaluated at the model's template default `reasoning_effort="high"` (`max_tokens=163840`,
  `seed=42`) with zero truncations or empty answers.

[evaluation.json](evaluation.json) preserves the exact run IDs, timestamps, revisions, server
options, generation parameters, token totals, and diagnostics. A reproducible EvalScope config is
maintained in [`eval/configs/qwen4_35b_a3b.yaml`](https://github.com/Neroued/ninfer/blob/master/eval/configs/qwen4_35b_a3b.yaml).

## Sources and license

- Base checkpoint and frontend resources:
  [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  (revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, Apache-2.0; includes the 2026-12-07 MTP
  weight update with Main and Vision weights unchanged).
- DFlash2 speculative draft model:
  [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
  (revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`).
- Conversion and runtime: [NInfer](https://github.com/Neroued/ninfer) (Apache-2.0).

The base Qwen4-35B-A3B weights and NInfer are licensed under the [Apache License 2.0](LICENSE).
