# Qwen4-35B-A3B Serving Performance — NVIDIA RTX 5090

End-to-end serving benchmarks of `Qwen4-35B-A3B` on a single NVIDIA GeForce RTX 5090 (32 GiB GDDR7, SM 12.0), measured with `python3 -m tools.bench.serve` under the [Track A Workstation Protocol](../methodology.md).

## Environment & Configuration

| Field | Value |
|---|---|
| **Hardware** | 1× NVIDIA GeForce RTX 5090 (CC `12.0`, `31.82 GiB` usable VRAM), Linux x86_64 (WSL2), Driver `617.14` |
| **Under-Load Telemetry** | SM `2,902 MHz` median (`2,707–2,932 MHz`), Mem `15,801 MHz`, Temp `64 °C` median (`43–72 °C`), Power `452.0 W` median (`601.7 W` peak) |
| **Build** | CMake preset `rtx5090-release` |
| **Artifact** | `qwen4_35b_a3b.ninfer` (`31.86 GiB` total; `10.90 GiB` embedded `nf4_g16_e4m3fn` n-gram table auto-placed on `host`) |
| **Serving Options** | `kv_quant = fp8`, `linear_state_dtype = fp32`, `ngram_placement = auto` (`host`), `speculative = dflash` (`K = 7`, `proposal_head = main`), `prefill_chunk = 4096`, `max_batch = 32`, `device_headroom = auto`, `graph = 1`, `vision = 0` |
| **Memory Footprint (`step_spec`)** | Device weights `19.96 GiB`, workspace `0.59 GiB`, context arena `5.40 GiB` (`kv_peak = 526,528` tokens, `state_slots = 76`), post-boot free `2.06 GiB`; startup load `9.40 s`, warmup `1.82 s` (`87` graphs) |

```bash
python3 -m tools.bench.serve \
  --track workstation --profile release --suite all \
  --serve-bin ./build/rtx5090-release/apps/ninfer-serve \
  --artifact /path/to/qwen4_35b_a3b.ninfer --model qwen4-35b-a3b \
  --kv-quant fp8 --linear-state-dtype fp32 --ngram-placement auto \
  --speculative dflash --draft-tokens 7 --proposal-head main \
  --prefill-chunk 4096 --device-headroom auto --max-batch 32
```

## Long-Context Profile (`context`)

Cold prefill (`prefix_cache = 0`, 3 seeds per length, `ignore_eos = true`, `max_tokens = 128`, 60%-depth needle recall).

![Qwen4-35B-A3B RTX 5090 Long-Context Profile](qwen4-35b-a3b-rtx5090-context.svg)

### Non-Speculative (`speculative = none`)

| Target ISL | Prompt (avg) | Cold Prefill (tok/s) | Server TTFT (ms) | Client TTFT (ms) | Decode (tok/s) | Step (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 8,187 | 44,807.2 ± 74.9 | 183.8 ± 0.5 | 184.9 ± 0.4 | 318.5 ± 0.8 | 3.14 |
| 32,768 | 32,768 | 40,188.0 ± 274.9 | 818.0 ± 5.8 | 819.9 ± 5.8 | 317.2 ± 0.3 | 3.15 |
| 65,536 | 65,527 | 38,466.4 ± 64.1 | 1,707.7 ± 3.2 | 1,710.6 ± 3.2 | 313.2 ± 0.4 | 3.19 |
| 131,072 | 131,060 | 36,694.5 ± 45.7 | 3,579.7 ± 4.3 | 3,584.4 ± 4.2 | 311.3 ± 0.9 | 3.21 |
| 262,144 | 262,148 | 34,043.8 ± 359.2 | 7,717.0 ± 82.1 | 7,724.4 ± 82.9 | 305.0 ± 3.4 | 3.28 |

### Speculative (`dflash`, `K = 7`, `proposal_head = main`, `adaptive = false`)

| Target ISL | Prompt (avg) | Cold Prefill (tok/s) | Server TTFT (ms) | Client TTFT (ms) | Decode (tok/s) | Step (ms) | Mean Acc (%) | Tok/Round | Needle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8,192 | 8,171 | 43,193.1 ± 968.3 | 190.1 ± 4.7 | 191.3 ± 4.7 | 417.5 ± 6.8 | 5.37 | 26.4% | 2.26 | 3/3 |
| 32,768 | 32,770 | 39,709.3 ± 275.3 | 827.8 ± 5.9 | 829.7 ± 5.8 | 402.5 ± 51.8 | 5.12 | 25.7% | 2.16 | 3/3 |
| 65,536 | 65,533 | 37,755.4 ± 210.5 | 1,740.3 ± 9.9 | 1,743.0 ± 9.7 | 369.8 ± 14.1 | 5.18 | 24.8% | 2.01 | 3/3 |
| 131,072 | 131,060 | 35,708.2 ± 585.0 | 3,679.5 ± 61.0 | 3,683.8 ± 60.7 | 366.8 ± 15.3 | 5.20 | 24.6% | 2.08 | 3/3 |
| 262,144 | 262,143 | 33,906.0 ± 160.8 | 7,747.6 ± 36.7 | 7,754.8 ± 36.7 | 389.6 ± 15.4 | 5.41 | 27.1% | 2.22 | 3/3 |

## Fixed-K Step Ruler (`step`) & Decode Scaling

Acceptance-decoupled step latency with `spec_adaptive = false` (`K = 7`) alongside the `none` baseline and concurrency scaling curves.

![Qwen4-35B-A3B RTX 5090 Decode Scaling](qwen4-35b-a3b-rtx5090-decode.svg)

### `L = 2,048` (`decode = 256`, `ignore_eos = true`)

| B | `none` Step (ms) | `none` Steady (tok/s) | `spec` Step (ms) | `spec` Cadence (ms) | Host Gap (ms) | `spec` Steady (tok/s) | Wave Acc (%) | Tok/Round | Steady Steps | Overhead (`spec/none`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.06 | 326.7 | 5.73 | 5.73 | 0.00 | 504.0 | 26.6% | 2.87 | 88 | 1.87× |
| 2 | 3.72 | 538.3 | 7.08 | 7.08 | 0.00 | 739.0 | 23.8% | 2.64 | 94 | 1.91× |
| 4 | 4.61 | 867.7 | 8.67 | 8.67 | 0.00 | 1,313.1 | 26.0% | 2.80 | 75 | 1.88× |
| 8 | 5.79 | 1,382.3 | 11.85 | 11.86 | 0.00 | 1,740.7 | 24.0% | 2.67 | 69 | 2.05× |
| 16 | 7.37 | 2,169.6 | 15.23 | 15.23 | 0.00 | 2,823.7 | 24.7% | 2.71 | 52 | 2.07× |
| 32 | 10.07 | 3,177.8 | 22.81 | 22.79 | -0.02 | 3,810.9 | 25.0% | 2.73 | 15 | 2.27× |

### `L = 32,768` (`dflash`, `K = 7`, `decode = 3,072`)

| B | Status | Step (ms) | Cadence (ms) | Host Gap (ms) | Steady (tok/s) | Wave Acc (%) | Tok/Round | Steady Steps | Peak KV (%) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ok | 5.70 | 5.70 | 0.00 | 550.8 | 30.5% | 3.14 | 978 | 6.7% |
| 2 | ok | 7.32 | 7.32 | 0.00 | 808.2 | 28.0% | 2.96 | 1,023 | 13.5% |
| 4 | ok | 9.02 | 9.02 | 0.00 | 1,388.6 | 29.9% | 3.09 | 877 | 26.9% |
| 8 | ok | 13.58 | 13.58 | 0.00 | 1,850.3 | 30.2% | 3.11 | 737 | 53.6% |
| 16 | exceeds KV pool (`529,408 > 526,528` tokens) | — | — | — | — | — | — | — | — |
| 32 | exceeds KV pool (`1,058,816 > 526,528` tokens) | — | — | — | — | — | — | — | — |

At `L = 32,768`, `decode = 3,072` ensures all `B` requests overlap in steady-state decode after cold prefill. On 32 GiB VRAM with `device_headroom = auto`, `B ∈ {16, 32}` exceed physical KV capacity (`526,528` tokens).

## Agentic Workload (`agentic`)

Closed-loop 4-category pool (`prefix_cache = 1`, `spec_adaptive = 1`, `max_context = 32,768`, 42 requests per concurrency level).

### Single-Request (`C = 1`) Breakdown

| Category | Reqs | Prompt (avg) | Cache Hit (%) | Prefill (tok/s) | Server TTFT (ms) | Decode (tok/s) | TPOT (ms) | Mean Acc (%) | Tok/Round | Reasoning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `multi_turn_agent` | 24 | 4,490 | 50.4% | 30,091.5 ± 9,581.0 | 69.8 ± 30.5 | 408.6 ± 62.8 | 2.50 | 25.8% | 2.35 | 0.0% |
| `code_generation` | 6 | 1,752 | 0.0% | 36,799.2 ± 4,207.1 | 47.5 ± 10.8 | 640.8 ± 74.8 | 1.58 | 41.8% | 3.59 | 0.0% |
| `deep_reasoning` | 6 | 558 | 0.0% | 21,832.8 ± 5,391.0 | 25.1 ± 5.5 | 474.8 ± 69.3 | 2.14 | 31.6% | 2.58 | 100.0% |
| `structured_output` | 6 | 1,204 | 0.0% | 26,339.0 ± 15,042.1 | 36.8 ± 20.4 | 929.2 ± 224.9 | 1.13 | 69.1% | 5.44 | 0.0% |

In `multi_turn_agent` (`C = 1`), turns 2–4 reuse `54.6%` of prompt tokens on average (`2,898 / 5,303` tokens cached, `75.1 ms` server TTFT vs `54.1 ms` for 2,054-token turn 1).

### Concurrency Scaling (`C = 1..8`)

| C | Reqs | Makespan (s) | Aggregate Decode (tok/s) | Req/s | Client TTFT p50/p95 (ms) | Chunk ITL p50/p95 (ms) | Prefix Hit (%) | Wave Acc (%) | Full-B Steady (tok/s) | Peak KV (%) | Preempt |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42 | 148.38 | 510.6 | 0.28 | 57.2 / 125.8 | 0.13 / 5.78 | 42.2% | 36.1% | 518.9 (`28,067` st) | 77.2% | 0 |
| 2 | 42 | 98.86 | 775.3 | 0.42 | 67.7 / 148.8 | 0.31 / 7.30 | 33.5% | 35.5% | 797.8 (`14,078` st) | 99.5% | 0 |
| 4 | 42 | 68.50 | 1,109.6 | 0.61 | 85.2 / 178.5 | 0.33 / 9.16 | 33.6% | 36.0% | 1,272.5 (`6,037` st) | 99.5% | 0 |
| 8 | 42 | 52.06 | 1,496.0 | 0.81 | 114.5 / 236.2 | 0.22 / 13.67 | 33.7% | 27.4% | 1,820.7 (`2,191` st) | 99.5% | 0 |

## Peak Saturation Reference (`saturation`)

Upper-bound decode ceiling using `config_transcode` (`max_tokens = 4096`, `ignore_eos = false`, `temperature = 0.2, top_p = 0.95, presence_penalty = 0.0`, `prefix_cache = 0`, `spec_adaptive = 1`).

| B | Steady @ B (tok/s) | Speedup vs B=1 | Step (ms) | Cadence (ms) | Wave Acc (%) | Tok/Round | Steady Steps | Makespan (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,385.8 | 1.00× | 5.73 | 5.74 | 99.2% | 7.94 | 515 | 3.05 |
| 2 | 2,234.0 | 1.61× | 7.11 | 7.11 | 98.9% | 7.92 | 512 | 3.87 |
| 4 | 3,780.1 | 2.73× | 8.41 | 8.41 | 99.0% | 7.92 | 505 | 4.78 |
| 8 | 5,524.0 | 3.99× | 11.53 | 11.52 | 99.1% | 7.93 | 489 | 6.81 |
| 16 | 8,897.9 | 6.42× | 14.32 | 14.31 | 99.1% | 7.93 | 454 | 9.28 |
| 32 | 11,730.8 | 8.47× | 21.70 | 21.70 | 99.1% | 7.93 | 392 | 15.12 |
