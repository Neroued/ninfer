# Qwen4-35B-A3B serving performance

[Performance index](../performance.md) · [Measurement method](methodology.md)

Measured on December 5, 2026 (one RTX 5090) and December 7, 2026 (one DGX Spark) (Asia/Shanghai),
with zero MoE expert CPU offload on both deployments.

- **RTX 5090** (Host RAM PLE, DFlash2 `K=7` full FP8 head): structured JSONL decode saturation
  reaches **1,288.6 tok/s at C=1 and 9,197.5 tok/s at C=32** (79.3%–92.1% acceptance, 7.14× scaling),
  C++ copy-edit saturation reaches **860.3 tok/s at C=1 and 6,210.5 tok/s at C=32** (7.22× scaling),
  and 75-request fixed-corpus throughput scales from **661.5 tok/s at C=1** (859.0 tok/s Code, 993.7
  tok/s Structured) to **1,993.6 tok/s at C=8** (2.97× makespan speedup).
- **Single DGX Spark** (Device PLE, DFlash2 `K=7` optimized Q4 head): structured JSONL decode
  saturation reaches **251.3 tok/s at C=1 and 1,672.1 tok/s at C=32** (80.1%–86.9% acceptance, 6.65×
  scaling), C++ copy-edit saturation reaches **168.2 tok/s at C=1 and 1,096.7 tok/s at C=32** (6.52×
  scaling), Long NIAH prefill reaches **8,573.8 tok/s at 8K and 7,009.8 tok/s at 256K**, and
  75-request fixed-corpus throughput scales from **143.5 tok/s at C=1** (177.0 tok/s Code, 205.0
  tok/s Structured) to **343.8 tok/s at C=8** (2.21× makespan speedup, 2.40× decode throughput).

## Configuration

Both deployments measure the same single-file artifact
[Qwen4-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen4-35B-A3B-NInfer)
(artifact ID `43b22931feef47d8a8ad5ea9fd6f37fb`, 31.86 GiB v3): calibrated W4A4 NVFP4 routed MoE
experts (`AllowA4`, 40 Main + 1 MTP banks), row-scaled FP8 linear projections / shared experts /
embedding / Main output head, paged NF4 10M-row n-gram PLE table (~10.73 GiB), Vision encoder,
MTP + optional full-vocabulary Q4 proposal head, and the 5-layer causal sliding-window DFlash2 draft
model (`block_size=8`, `sliding_window=2048`, Q8/BF16 mixed precision). Vision and MTP remain
unloaded during text DFlash2 serving; the Q4 proposal head is unloaded when `--proposal-head full`
is selected.

| Deployment | Date | Revision / preset | Hardware / toolchain | PLE placement & resident device weights | DFlash2 proposal head | Workspace arena |
|---|---|---|---|---|---|---|
| **RTX 5090** | 2026-12-05 | `2e8058461` (`rtx5090-release`) | NVIDIA GeForce RTX 5090 (SM 12.0, 32 GiB), driver `617.14`, CUDA `13.4` | Host RAM PLE (`10.73 GiB`); Device weights **19.56 GiB** (`MTP0`) / **19.96 GiB** (`DFlash2 K=7`) | `full` (shared FP8 Main head) | `403.1–409.0 MiB` |
| **Single DGX Spark** | 2026-12-07 | `c64a4600f` (`dgx-spark-release`) | NVIDIA GB10 (SM 12.1, 128 GiB unified), driver `615.71.09`, CUDA `13.4` | Device PLE (`10.9 GiB`); Device weights **30.46 GiB** (`MTP0`) / **31.11 GiB** (`DFlash2 K=7`, incl. Q4 head) | `optimized` (full-248K Q4 head) | `403.1 MiB` |

Independent single-Spark suites were distributed across two identical single-Spark nodes (same
hardware, binary, and driver) with no cross-node parallelism. Artifact paths were
`/home/neroued/ninfer/out/qwen4_35b_a3b.ninfer` (RTX 5090) and
`/home/neroued/models/Qwen4-35B-A3B-NInfer/qwen4_35b_a3b.ninfer` (DGX Spark).

| Common setting | Value |
|---|---|
| Route | Public OpenAI Chat Completions over loopback, `stream=false` |
| Speculation | Adaptive DFlash2 `K=7` (`--spec dflash2 --draft-tokens 7`); additional MTP0 context profile |
| KV / linear state | FP8 E4M3FN Main KV (`--kv-dtype fp8`), FP32 GDN linear state (`--linear-state-dtype fp32`) |
| PLE placement | Automatic (`--ple-placement auto`) |
| Prefill chunk | 4,096 tokens |
| Context capacity | Automatic shared KV/State Device pool (`1 GiB` memory headroom); Host cache disabled (`0 B`) |
| Engine concurrency | Equal to the measured C |
| CUDA Graph / GPU timing | Enabled |
| Vision / prefix reuse | Disabled |
| Sampling | [Common stochastic profile](methodology.md#common-serving-profile) |
| Startup and warmup | Excluded; fresh server per configuration |

| Workload | Modes | Logical context limit | C | Requests per point | RTX 5090 Context pool (GiB) / KV estimate (tokens) | Single Spark Context pool (GiB) / KV estimate (tokens) |
|---|---|---|---|---|---|---|
| Decode saturation (JSONL) | `dflash2_7` | 16,384 | 1, 2, 4, 8, 16, 32 | C | 8.67–8.11 / 593,920–552,960 | 79.67–80.86 / 5,466,794–5,548,714 |
| Decode saturation (copy-edit) | `dflash2_7` | 16,384 | 1, 2, 4, 8, 16, 32 | C | 8.67–8.11 / 593,920–552,960 | 80.09–81.06 / 5,494,101–5,562,368 |
| Context profile | `mtp0`, `dflash2_7` | 327,680 | 1 | 4 lengths × 5 seeds | 9.20 / 883,565 (`mtp0`); 8.67 / 822,543 (`dflash2_7`) | 81.16 / 7,806,832 (`mtp0`); 80.09 / 7,615,283 (`dflash2_7`) |
| Fixed corpus | `dflash2_7` | 131,072 | 1, 2, 4, 8 | 75 | 8.67–8.53 / 798,915–786,432 | 79.95–80.51 / 7,377,481–7,427,413 |

KV and State share the per-rank Context pool; zero preemptions, Snapshot restores, or Replay
restores occurred across all 932 published formal requests (466 RTX 5090 + 466 Single Spark), with
`0.51–0.73 GiB` (RTX 5090) and `0.72–5.11 GiB` (Single Spark) physical memory remaining free after
startup.

## Decode saturation

Steady throughput selects complete one-second intervals whose actual batch equals C; full-batch
step latency uses all recorded steps at batch C; acceptance covers the full wave. See the
[measurement boundaries](methodology.md#decode-saturation).

- **Structured JSONL (`8,192`-token budget)**: `scenario_structured_jsonl` (150-token prompt,
  thinking disabled, 8,192-token output budget, distinct fixed seeds). All 63/63 requests per
  deployment reach the 8,192-token budget with 0 reasoning tokens.
- **Copy-edit C++ (`4,096`-token budget)**: `copy_edit_cpp_4k.json` (3,823-token verbatim C++
  refactoring prompt, thinking disabled, 4,096-token output budget, distinct fixed seeds). All
  63/63 requests per deployment stop naturally at 3,730 completion tokens (3,729 committed decode
  tokens) with 0 reasoning tokens.

### RTX 5090

#### Structured JSONL (`8,192`-token budget)

| C | Steady (s) | Steady decode (tok/s) | Speedup vs C=1 | Full-batch steps | Step (ms) | DFlash2 acceptance | Decode tokens | Wave makespan (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 5.00 | 1,288.6 | 1.00× | 1,101 | 5.72 | 92.1% | 8,191 | 6.34 |
| 2 | 7.00 | 1,826.2 | 1.42× | 1,140 | 7.47 | 84.7% | 16,382 | 9.05 |
| 4 | 9.00 | 2,754.3 | 2.14× | 1,125 | 9.61 | 79.3% | 32,764 | 13.40 |
| 8 | 13.00 | 4,476.3 | 3.47× | 1,102 | 12.37 | 85.4% | 65,528 | 14.99 |
| 16 | 17.00 | 6,689.5 | 5.19× | 1,108 | 16.66 | 85.1% | 131,056 | 21.75 |
| 32 | 26.00 | 9,197.5 | 7.14× | 1,121 | 24.54 | 87.1% | 262,112 | 29.02 |

#### Copy-edit C++ (`4,096`-token budget)

| C | Steady (s) | Steady decode (tok/s) | Speedup vs C=1 | Full-batch steps | Step (ms) | DFlash2 acceptance | Decode tokens | Wave makespan (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3.00 | 860.3 | 1.00× | 767 | 5.68 | 55.5% | 3,729 | 4.46 |
| 2 | 4.00 | 1,298.5 | 1.51× | 784 | 7.22 | 56.9% | 7,458 | 5.86 |
| 4 | 6.00 | 2,051.2 | 2.38× | 763 | 9.46 | 56.1% | 14,916 | 7.65 |
| 8 | 9.00 | 3,145.6 | 3.66× | 761 | 12.26 | 55.6% | 29,832 | 10.23 |
| 16 | 12.00 | 4,630.9 | 5.38× | 749 | 16.69 | 55.5% | 59,664 | 14.36 |
| 32 | 17.00 | 6,210.5 | 7.22× | 744 | 24.92 | 56.1% | 119,328 | 22.21 |

![RTX 5090 DFlash2 decode throughput and step latency by concurrency](assets/qwen4-35b-a3b-decode.svg)

### Single DGX Spark

#### Structured JSONL (`8,192`-token budget)

| C | Steady (s) | Steady decode (tok/s) | Speedup vs C=1 | Full-batch steps | Step (ms) | DFlash2 acceptance | Decode tokens | Wave makespan (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 32.00 | 251.3 | 1.00× | 1,157 | 28.19 | 86.9% | 8,191 | 32.72 |
| 2 | 42.00 | 361.1 | 1.44× | 1,165 | 37.39 | 82.4% | 16,382 | 46.21 |
| 4 | 58.00 | 536.6 | 2.14× | 1,128 | 51.84 | 85.3% | 32,764 | 62.13 |
| 8 | 77.00 | 771.3 | 3.07× | 1,126 | 69.48 | 80.1% | 65,528 | 96.19 |
| 16 | 103.00 | 1,217.9 | 4.85× | 1,131 | 92.20 | 86.1% | 131,056 | 109.74 |
| 32 | 148.00 | 1,672.1 | 6.65× | 1,114 | 133.75 | 85.4% | 262,112 | 168.03 |

#### Copy-edit C++ (`4,096`-token budget)

| C | Steady (s) | Steady decode (tok/s) | Speedup vs C=1 | Full-batch steps | Step (ms) | DFlash2 acceptance | Decode tokens | Wave makespan (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 21.00 | 168.2 | 1.00× | 780 | 28.47 | 55.3% | 3,729 | 22.99 |
| 2 | 29.00 | 248.7 | 1.48× | 779 | 38.06 | 56.1% | 7,458 | 31.41 |
| 4 | 38.00 | 385.9 | 2.29× | 800 | 47.92 | 58.0% | 14,916 | 40.61 |
| 8 | 52.00 | 553.3 | 3.29× | 764 | 69.28 | 55.6% | 29,832 | 58.59 |
| 16 | 69.00 | 823.4 | 4.89× | 755 | 93.92 | 55.0% | 59,664 | 80.76 |
| 32 | 103.00 | 1,096.7 | 6.52× | 734 | 141.15 | 54.9% | 119,328 | 124.94 |

![Single DGX Spark DFlash2 decode throughput and step latency by concurrency](assets/qwen4-35b-a3b-spark-decode.svg)

## Context profile

The four Long NIAH fixtures use five fixed seeds each, thinking disabled, and a 128-token output
budget (`0` reasoning tokens across all 40 requests on each deployment). Tables show actual Qwen4
prompt lengths and per-request mean ± sample standard deviation. Server TTFT follows the production
first-token boundary; step latency is the mean decode execution time.

### RTX 5090

#### DFlash2 K=7

| Prompt tokens | Prefill (tok/s) | Server TTFT (s) | Decode phase (tok/s) | Step (ms) | DFlash2 acceptance | Tokens/round |
| --- | --- | --- | --- | --- | --- | --- |
| 7,691 | 45,728.4 ± 267.4 | 0.17 ± 0.00 | 568.2 ± 214.0 | 5.1 ± 0.3 | 39.9% ± 18.0% | 3.13 ± 1.63 |
| 64,523 | 39,643.9 ± 59.9 | 1.64 ± 0.00 | 1,210.1 ± 434.8 | 5.6 ± 0.3 | 86.1% ± 31.1% | 6.83 ± 2.61 |
| 130,059 | 37,651.6 ± 38.0 | 3.47 ± 0.00 | 750.7 ± 423.9 | 5.2 ± 0.4 | 57.0% ± 29.9% | 4.03 ± 2.59 |
| 260,107 | 34,914.5 ± 59.7 | 7.48 ± 0.01 | 518.1 ± 78.1 | 5.1 ± 0.2 | 40.5% ± 3.3% | 2.72 ± 0.57 |

#### MTP0

| Prompt tokens | Prefill (tok/s) | Server TTFT (s) | Decode phase (tok/s) | Step (ms) |
| --- | --- | --- | --- | --- |
| 7,691 | 45,145.2 ± 2,912.4 | 0.17 ± 0.01 | 338.8 ± 1.2 | 3.0 ± 0.0 |
| 64,523 | 40,065.6 ± 46.0 | 1.62 ± 0.00 | 330.4 ± 0.8 | 3.0 ± 0.0 |
| 130,059 | 37,995.2 ± 55.5 | 3.44 ± 0.01 | 326.6 ± 1.3 | 3.1 ± 0.0 |
| 260,107 | 35,191.1 ± 15.2 | 7.42 ± 0.00 | 320.8 ± 0.9 | 3.1 ± 0.0 |

On RTX 5090, DFlash2 K=7 accelerates single-request NIAH decode by **1.68×** (8K), **3.66×** (64K),
**2.30×** (128K), and **1.62×** (256K) relative to MTP0, while keeping prefill throughput within
0.8%–1.1% from 64K to 256K (7.48 s TTFT at 260K tokens). The wide per-length decode standard
deviation at 8K–128K comes from bimodal response shapes under stochastic sampling: short 17-token
verbatim needle extractions accept 71%–100% of drafts (~940–1,411 tok/s), whereas 61–128-token
prose explanations accept 28%–46% (~417–647 tok/s).

![RTX 5090 prefill and single-request decode throughput by context length](assets/qwen4-35b-a3b-context.svg)

### Single DGX Spark

#### DFlash2 K=7

| Prompt tokens | Prefill (tok/s) | Server TTFT (s) | Decode phase (tok/s) | Step (ms) | DFlash2 acceptance | Tokens/round |
| --- | --- | --- | --- | --- | --- | --- |
| 7,691 | 8,573.8 ± 64.6 | 1.03 ± 0.31 | 92.0 ± 6.0 | 25.4 ± 1.3 | 29.5% ± 3.5% | 2.35 ± 0.23 |
| 64,523 | 7,885.3 ± 12.3 | 8.32 ± 0.27 | 156.6 ± 88.2 | 28.8 ± 3.5 | 60.4% ± 36.6% | 4.71 ± 3.00 |
| 130,059 | 7,562.6 ± 6.3 | 17.22 ± 0.01 | 180.2 ± 84.6 | 28.4 ± 2.1 | 69.7% ± 32.2% | 5.27 ± 2.75 |
| 260,107 | 7,009.8 ± 4.7 | 37.14 ± 0.03 | 91.1 ± 6.8 | 28.8 ± 1.2 | 34.7% ± 3.0% | 2.70 ± 0.34 |

#### MTP0

| Prompt tokens | Prefill (tok/s) | Server TTFT (s) | Decode phase (tok/s) | Step (ms) |
| --- | --- | --- | --- | --- |
| 7,691 | 8,660.7 ± 235.3 | 1.02 ± 0.32 | 68.7 ± 1.3 | 14.6 ± 0.3 |
| 64,523 | 8,026.8 ± 14.9 | 8.13 ± 0.18 | 64.9 ± 0.2 | 15.4 ± 0.1 |
| 130,059 | 7,660.7 ± 13.9 | 16.99 ± 0.03 | 61.5 ± 0.2 | 16.3 ± 0.0 |
| 260,107 | 7,080.1 ± 5.1 | 36.77 ± 0.03 | 55.5 ± 0.3 | 18.0 ± 0.1 |

On a single DGX Spark, DFlash2 K=7 accelerates single-request NIAH decode by **1.34×** (8K),
**2.41×** (64K), **2.93×** (128K), and **1.64×** (256K) relative to MTP0, while keeping prefill
throughput within 1.0%–1.8% across 8K–256K (37.14 s TTFT at 260K tokens). The same stochastic
bimodal pattern explains the 64K/128K spread: 17-token verbatim needle extractions accept
76.5%–100.0% of drafts (188.9–271.1 tok/s), whereas 56–128-token prose explanations accept
27.2%–42.1% (85.4–99.4 tok/s).

![Single DGX Spark prefill and single-request decode throughput by context length](assets/qwen4-35b-a3b-spark-context.svg)

## Single-request speculative decode

These phase statistics reuse each deployment's C=1 fixed-corpus run. Each reasoning fixture has
five samples with thinking enabled and a 65,536-token output budget. Each other category pools
three fixtures × five seeds, with thinking disabled and a 4,096-token budget. Rates, per-request
step latency (mean Engine decode execution time per round), and ratios are per-request mean ±
sample standard deviation; category deviations include differences between fixtures.

### RTX 5090

| Scenario | Samples | Completion tokens | Decode phase (tok/s) | Step (ms) | DFlash2 acceptance | Tokens/round |
| --- | --- | --- | --- | --- | --- | --- |
| AIME26 #1 | 5 | 948.6 ± 59.4 | 1,147.3 ± 21.7 | 5.44 ± 0.02 | 75.5% ± 1.5% | 6.25 ± 0.12 |
| AIME26 #15 | 5 | 65,536.0 ± 0.0 | 646.0 ± 11.4 | 5.28 ± 0.07 | 43.1% ± 2.4% | 3.41 ± 0.06 |
| AIME26 #30 | 5 | 44,832.2 ± 17,406.6 | 717.4 ± 25.6 | 5.22 ± 0.17 | 50.8% ± 1.7% | 3.75 ± 0.24 |
| Code | 15 | 4,088.7 ± 28.4 | 859.0 ± 55.5 | 5.51 ± 0.04 | 54.2% ± 4.3% | 4.74 ± 0.33 |
| Story | 15 | 4,001.9 ± 147.4 | 390.0 ± 25.6 | 4.61 ± 0.06 | 25.1% ± 3.0% | 1.81 ± 0.13 |
| Translation | 15 | 969.7 ± 167.2 | 746.2 ± 140.0 | 5.40 ± 0.08 | 45.6% ± 10.3% | 4.05 ± 0.81 |
| Structured | 15 | 4,063.4 ± 126.3 | 993.7 ± 211.1 | 5.57 ± 0.11 | 65.5% ± 18.0% | 5.55 ± 1.28 |

### Single DGX Spark

| Scenario | Samples | Completion tokens | Decode phase (tok/s) | Step (ms) | DFlash2 acceptance | Tokens/round |
| --- | --- | --- | --- | --- | --- | --- |
| AIME26 #1 | 5 | 985.0 ± 109.3 | 238.0 ± 8.1 | 25.96 ± 0.17 | 75.7% ± 2.0% | 6.19 ± 0.24 |
| AIME26 #15 | 5 | 65,536.0 ± 0.0 | 139.7 ± 5.7 | 25.95 ± 0.23 | 41.8% ± 1.8% | 3.63 ± 0.17 |
| AIME26 #30 | 5 | 39,223.6 ± 9,407.1 | 163.8 ± 4.5 | 25.59 ± 0.17 | 48.5% ± 1.4% | 4.19 ± 0.10 |
| Code | 15 | 4,042.1 ± 208.6 | 177.0 ± 12.1 | 26.32 ± 0.27 | 53.6% ± 4.3% | 4.66 ± 0.36 |
| Story | 15 | 3,897.7 ± 366.8 | 82.0 ± 5.1 | 21.93 ± 0.35 | 26.1% ± 3.2% | 1.80 ± 0.13 |
| Translation | 15 | 981.1 ± 126.1 | 152.2 ± 25.0 | 25.98 ± 0.87 | 47.0% ± 8.3% | 3.97 ± 0.72 |
| Structured | 15 | 4,096.0 ± 0.0 | 205.0 ± 35.2 | 27.03 ± 0.95 | 65.7% ± 16.1% | 5.57 ± 1.14 |

## Corpus makespan

Each point submits the same 75 requests using fixed shuffle seed `20260811` and ordered HTTP sends.
Every point computes 15,715 prompt tokens. Makespan spans worker release through the last complete
HTTP response; corpus throughput divides actual decode tokens by makespan. Full-batch step
statistics include only executions at the requested batch C. Acceptance is summed accepted / summed
drafted tokens.

### RTX 5090

| C | Decode tokens | Makespan (s) | Requests/s | Corpus decode (tok/s) | Avg batch | Full-batch steps | Step (ms) | DFlash2 acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 753,365 | 1,138.95 | 0.0659 | 661.5 | 1.00 | 218,245 | 5.19 | 45.8% |
| 2 | 773,854 | 764.13 | 0.0982 | 1,012.7 | 1.89 | 104,147 | 6.64 | 49.6% |
| 4 | 797,921 | 544.94 | 0.1376 | 1,464.2 | 3.63 | 50,341 | 9.46 | 42.7% |
| 8 | 764,205 | 383.33 | 0.1957 | 1,993.6 | 6.53 | 22,774 | 13.02 | 40.2% |

Relative to C=1, C=8 achieves a **2.97×** makespan speedup (`1,138.95 / 383.33`) and **3.01×**
higher corpus decode throughput (`1,993.6 / 661.5`). All 240 `thinking=false` scenario requests
across C=1..8 emit direct response text with 0 reasoning tokens; reasoning tokens (72.9%–74.4% of
total corpus output) originate exclusively from the 15 `thinking=true` AIME26 requests.

### Single DGX Spark

| C | Decode tokens | Makespan (s) | Requests/s | Corpus decode (tok/s) | Avg batch | Full-batch steps | Step (ms) | DFlash2 acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 723,902 | 5,046.15 | 0.0149 | 143.5 | 1.00 | 199,278 | 25.28 | 44.7% |
| 2 | 832,556 | 3,906.59 | 0.0192 | 213.1 | 1.96 | 115,008 | 32.81 | 52.1% |
| 4 | 750,926 | 2,757.82 | 0.0272 | 272.3 | 3.72 | 50,078 | 49.56 | 45.8% |
| 8 | 783,971 | 2,280.37 | 0.0329 | 343.8 | 6.01 | 21,466 | 76.87 | 42.2% |

Relative to C=1, C=8 achieves a **2.21×** makespan speedup (`5,046.15 / 2,280.37`) and **2.40×**
higher corpus decode throughput (`343.8 / 143.5`), while emitting 8.3% more stochastic decode
tokens at C=8 (`783,971` vs `723,902`). All 240 `thinking=false` scenario requests across C=1..8
emit direct response text with 0 reasoning tokens; reasoning tokens (71.8%–75.9% of total corpus
output) originate exclusively from the 15 `thinking=true` AIME26 requests.

## Completion outcomes

All 932 published formal requests (466 on RTX 5090 + 466 on Single DGX Spark: 63 JSONL saturation +
63 copy-edit saturation + 40 context profile + 300 fixed corpus per deployment) completed without
request, CUDA, or allocation errors, and with **zero** repetitive-suffix detections across all
workloads.

- **Decode saturation (JSONL)**: all 63/63 requests on both deployments reached the 8,192-token
  output limit (`0` reasoning tokens).
- **Decode saturation (copy-edit)**: all 63/63 requests on both deployments stopped naturally at
  3,730 completion tokens (`0` reasoning tokens).
- **Context profile**: stop-token / output-limit counts are `14 / 6` (`MTP0`) and `15 / 5`
  (`DFlash2 K=7`) on RTX 5090, and `11 / 9` (`MTP0`) and `16 / 4` (`DFlash2 K=7`) on Single DGX
  Spark, all with `0` reasoning tokens.
- **Fixed corpus**: stop-token / output-limit counts across concurrency points are:

| C | RTX 5090 stop / limit | Single Spark stop / limit | Repetitive-suffix samples (both) |
| --- | --- | --- | --- |
| 1 | 31 / 44 | 31 / 44 | 0 |
| 2 | 26 / 49 | 24 / 51 | 0 |
| 4 | 24 / 51 | 31 / 44 | 0 |
| 8 | 26 / 49 | 29 / 46 | 0 |

At C=1, stop-token / output-limit counts by workload are:
- **RTX 5090**: `AIME26 #1` (`5 / 0`), `AIME26 #15` (`0 / 5`), `AIME26 #30` (`4 / 1`), Code
  (`1 / 14`), Story (`5 / 10`), Translation (`15 / 0`), and Structured (`1 / 14`).
- **Single DGX Spark**: `AIME26 #1` (`5 / 0`), `AIME26 #15` (`0 / 5`), `AIME26 #30` (`5 / 0`), Code
  (`1 / 14`), Story (`5 / 10`), Translation (`15 / 0`), and Structured (`0 / 15`).

## Reproduction and reports

Build the target preset (`rtx5090-release` or `dgx-spark-release`), create a local TOML
configuration with the common settings below, and run from the repository root with Python 3.11 and
a fresh output directory (wrapped in `gpu-run` on shared hosts):

```toml
[model]
path = "/path/to/qwen4_35b_a3b.ninfer"
vision = false

[engine]
max_context = 262144
prefill_chunk = 4096
kv_dtype = "fp8"
linear_state_dtype = "fp32"
ple_placement = "auto"
context_capacity = "auto"
memory_headroom = "1GiB"
cuda_graph = true

[context_cache]
prefix_reuse = false
host_capacity = "0B"

[observability]
gpu_timing = true
```

```bash
# RTX 5090:
ninfer_perf_python=/home/neroued/miniconda3/envs/py311/bin/python
ninfer_perf_serve=build/rtx5090-release/apps/ninfer-serve
ninfer_perf_model=/home/neroued/ninfer/out/qwen4_35b_a3b.ninfer
ninfer_perf_head=full
ninfer_perf_out=.agent-tmp/qwen4-perf-rerun

# Single DGX Spark:
# ninfer_perf_python=python3
# ninfer_perf_serve=build/dgx-spark-release/apps/ninfer-serve
# ninfer_perf_model=/home/neroued/models/Qwen4-35B-A3B-NInfer/qwen4_35b_a3b.ninfer
# ninfer_perf_head=optimized
# ninfer_perf_out=.agent-tmp/qwen4-spark-perf-rerun

perf_common=(
  --serve "$ninfer_perf_serve"
  --artifact "qwen4_35b_a3b=$ninfer_perf_model"
  --config perf-qwen4.local.toml
  --sampling stochastic --proposal-head "$ninfer_perf_head"
  --kv-dtype fp8 --context-capacity auto
  --prefill-chunk 4096 --device 0 --thinking fixture --port 18951
)

# 1. Decode saturation (JSONL, C=1..32, 8,192 tok/req)
"$ninfer_perf_python" tools/bench/run_serve_concurrency.py "${perf_common[@]}" \
  --mode dflash2_7 --suite decode-saturation \
  --concurrency 1 --concurrency 2 --concurrency 4 --concurrency 8 --concurrency 16 --concurrency 32 \
  --decode-tokens 8192 --max-context 16384 \
  --output "$ninfer_perf_out/decode-saturation-jsonl"

# 2. Decode saturation (Copy-Edit C++, C=1..32, 4,096 tok/req)
"$ninfer_perf_python" tools/bench/run_serve_concurrency.py "${perf_common[@]}" \
  --mode dflash2_7 --suite decode-saturation \
  --concurrency 1 --concurrency 2 --concurrency 4 --concurrency 8 --concurrency 16 --concurrency 32 \
  --decode-tokens 4096 --max-context 16384 \
  --saturation-messages /home/neroued/ninfer/.agent-tmp/inkling2-perf-20261127/v2/copy_edit_cpp_4k.json \
  --output "$ninfer_perf_out/decode-saturation-copyedit"

# 3. Context profile (MTP0 and DFlash2 K=7, C=1, 8K-256K)
"$ninfer_perf_python" tools/bench/run_serve_concurrency.py "${perf_common[@]}" \
  --mode mtp0 --mode dflash2_7 --suite context-profile \
  --concurrency 1 --max-context 327680 \
  --output "$ninfer_perf_out/context-profile"

# 4. Fixed-corpus makespan (DFlash2 K=7, C=1..8, 75 requests/point)
"$ninfer_perf_python" tools/bench/run_serve_concurrency.py "${perf_common[@]}" \
  --mode dflash2_7 --suite corpus-makespan \
  --concurrency 1 --concurrency 2 --concurrency 4 --concurrency 8 \
  --max-context 131072 --output "$ninfer_perf_out/corpus-makespan"
```

Raw reports for these campaigns are stored under `.agent-tmp/qwen4-perf-20261205/` (RTX 5090) and
`.agent-tmp/qwen4-spark-perf-20261207/` (Single DGX Spark):

| Evidence | RTX 5090 campaign subpath | Single DGX Spark campaign subpath |
|---|---|---|
| Decode saturation (`scenario_structured_jsonl`, `C=1..32`) | `decode-saturation-jsonl/` | `decode-saturation-jsonl/` |
| Decode saturation (`copy_edit_cpp_4k`, `C=1..32`) | `decode-saturation-copyedit/` | `decode-saturation-copyedit/` |
| Context profile (`mtp0`, `dflash2_7`, `8K–256K`) | `context-profile/` | `context-profile-mtp0/`, `context-profile-dflash2/` |
| Fixed-corpus makespan (`dflash2_7`, `C=1..8`) | `corpus-makespan/` | `corpus-makespan-c1/`, `-c2/`, `-c4/`, `-c8/` |

Each point retains its command, startup resources, Engine measurements, server logs, request seeds,
complete responses, and termination records. C=1 corpus summaries also supply the single-request
speculative decode tables.
