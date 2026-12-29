# Qwen4-35B-A3B Serving Performance — NVIDIA DGX Spark

End-to-end serving benchmarks of `Qwen4-35B-A3B` on a single NVIDIA DGX Spark (NVIDIA GB10, 121.69 GiB unified LPDDR5X, SM 12.1), measured with `python3 -m tools.bench.serve` under the [Track A Workstation Protocol](../methodology.md).

## Environment & Configuration

| Field | Value |
|---|---|
| **Hardware** | 1× NVIDIA GB10 (CC `12.1`, `121.69 GiB` unified LPDDR5X), Linux aarch64, Driver `615.71.09` |
| **Under-Load Telemetry** | SM `2,476–2,509 MHz` median (`2,431–2,580 MHz` range), Temp `65–74 °C` median (`43–80 °C`), Power `50.0–80.7 W` median (`83.3 W` peak), zero clock throttling |
| **Build** | CMake preset `spark-release` |
| **Artifact** | `qwen4_35b_a3b.ninfer` (`31.86 GiB` total; `10.90 GiB` embedded `nf4_g16_e4m3fn` n-gram table auto-placed on `device`) |
| **Serving Options** | `kv_quant = fp8`, `linear_state_dtype = fp32`, `ngram_placement = auto` (`device`), `speculative = dflash` (`K = 7`, `proposal_head = dedicated`), `prefill_chunk = 4096`, `max_batch = 32`, `device_headroom = auto`, `graph = 1`, `vision = 0` |
| **Memory Footprint (`step_spec`)** | Device weights `31.11 GiB`, workspace `0.87 GiB`, chunked-VMM context arena `78.54 GiB` (`kv_peak = 7,671,744` tokens, `state_slots = 1,116`), post-boot free `4.95 GiB`; startup load `22.49 s` (`O_DIRECT`), warmup `2.58 s` (`75` graphs) |

```bash
python3 -m tools.bench.serve \
  --track workstation --profile release --suite all \
  --serve-bin ./build/spark-release/apps/ninfer-serve \
  --artifact /path/to/qwen4_35b_a3b.ninfer --model qwen4-35b-a3b \
  --kv-quant fp8 --linear-state-dtype fp32 --ngram-placement auto \
  --speculative dflash --draft-tokens 7 --proposal-head dedicated \
  --prefill-chunk 4096 --device-headroom auto --max-batch 32
```

## Long-Context Profile (`context`)

Cold prefill (`prefix_cache = 0`, 3 seeds per length, `ignore_eos = true`, `max_tokens = 128`, 60%-depth needle recall).

![Qwen4-35B-A3B DGX Spark Long-Context Profile](qwen4-35b-a3b-spark-context.svg)

### Non-Speculative (`speculative = none`)

| Target ISL | Prompt (avg) | Cold Prefill (tok/s) | Server TTFT (ms) | Client TTFT (ms) | Decode (tok/s) | Step (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 8,187 | 8,034.7 ± 542.1 | 1,024.1 ± 71.6 | 1,029.7 ± 79.5 | 72.2 ± 3.7 | 13.88 |
| 32,768 | 32,768 | 7,595.7 ± 36.6 | 4,318.5 ± 20.5 | 4,319.5 ± 20.3 | 73.9 ± 0.1 | 13.53 |
| 65,536 | 65,527 | 7,253.8 ± 23.5 | 9,041.2 ± 31.8 | 9,042.5 ± 32.1 | 73.2 ± 0.2 | 13.67 |
| 131,072 | 131,060 | 6,928.3 ± 5.9 | 18,934.1 ± 15.5 | 18,935.7 ± 15.5 | 71.7 ± 0.5 | 13.95 |
| 262,144 | 262,148 | 6,593.0 ± 3.7 | 39,783.8 ± 15.4 | 39,785.8 ± 15.6 | 70.2 ± 0.1 | 14.25 |

### Speculative (`dflash`, `K = 7`, `proposal_head = dedicated`, `adaptive = false`)

| Target ISL | Prompt (avg) | Cold Prefill (tok/s) | Server TTFT (ms) | Client TTFT (ms) | Decode (tok/s) | Step (ms) | Mean Acc (%) | Tok/Round | Needle |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8,192 | 8,171 | 8,207.8 ± 66.4 | 997.2 ± 9.2 | 999.7 ± 9.5 | 107.2 ± 8.2 | 23.63 | 29.8% | 2.56 | 3/3 |
| 32,768 | 32,770 | 7,535.6 ± 42.3 | 4,352.9 ± 25.3 | 4,354.1 ± 25.2 | 88.6 ± 7.0 | 22.02 | 24.7% | 2.12 | 3/3 |
| 65,536 | 65,533 | 7,209.8 ± 4.7 | 9,098.6 ± 5.9 | 9,099.8 ± 6.1 | 95.6 ± 8.3 | 23.31 | 26.8% | 2.24 | 3/3 |
| 131,072 | 131,060 | 6,913.3 ± 4.2 | 18,969.4 ± 12.5 | 18,971.0 ± 12.2 | 90.4 ± 3.3 | 22.69 | 26.5% | 2.16 | 3/3 |
| 262,144 | 262,143 | 6,601.8 ± 2.3 | 39,730.0 ± 7.2 | 39,732.1 ± 7.2 | 80.8 ± 8.6 | 20.84 | 23.4% | 1.93 | 3/3 |

## Fixed-K Step Ruler (`step`) & Decode Scaling

Acceptance-decoupled step latency with `spec_adaptive = false` (`K = 7`) alongside the `none` baseline and concurrency scaling curves.

![Qwen4-35B-A3B DGX Spark Decode Scaling](qwen4-35b-a3b-spark-decode.svg)

### `L = 2,048` (`decode = 256`, `ignore_eos = true`)

| B | `none` Step (ms) | `none` Steady (tok/s) | `spec` Step (ms) | `spec` Cadence (ms) | Host Gap (ms) | `spec` Steady (tok/s) | Wave Acc (%) | Tok/Round | Steady Steps | Overhead (`spec/none`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13.39 | 74.7 | 25.39 | 25.40 | 0.01 | 109.9 | 25.6% | 2.77 | 91 | 1.90× |
| 2 | 16.91 | 118.3 | 33.38 | 33.39 | 0.02 | 152.5 | 22.6% | 2.56 | 97 | 1.97× |
| 4 | 21.69 | 184.4 | 45.27 | 45.30 | 0.04 | 247.5 | 26.1% | 2.80 | 79 | 2.09× |
| 8 | 30.11 | 265.6 | 61.07 | 61.11 | 0.04 | 332.4 | 22.9% | 2.59 | 77 | 2.03× |
| 16 | 42.34 | 377.8 | 83.34 | 83.32 | -0.02 | 533.9 | 24.7% | 2.71 | 56 | 1.97× |
| 32 | 63.04 | 507.7 | 123.89 | 123.88 | 0.00 | 678.7 | 23.5% | 2.63 | 27 | 1.97× |

### `L = 32,768` (`dflash`, `K = 7`, `decode = 4,096`)

| B | Status | Step (ms) | Cadence (ms) | Host Gap (ms) | Steady (tok/s) | Wave Acc (%) | Tok/Round | Steady Steps | Peak KV (%) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | ok | 25.45 | 25.45 | 0.00 | 113.5 | 27.0% | 2.89 | 1,417 | 0.6% |
| 2 | ok | 34.16 | 34.16 | 0.00 | 189.5 | 31.7% | 3.22 | 1,213 | 1.1% |
| 4 | ok | 46.96 | 46.96 | 0.00 | 231.4 | 23.3% | 2.63 | 1,249 | 2.3% |
| 8 | ok | 64.87 | 64.86 | 0.00 | 370.6 | 28.1% | 2.97 | 1,147 | 4.5% |
| 16 | ok | 88.83 | 88.83 | 0.00 | 527.1 | 28.0% | 2.96 | 777 | 8.9% |
| 32 | ok | 137.79 | 137.79 | 0.01 | 714.2 | 29.1% | 3.03 | 226 | 17.4% |

At `L = 32,768`, `decode = 4,096` ensures all `B` requests overlap in steady-state decode after cold prefill; all six batch sizes (`B = 1..32`, up to `1.05M` active KV tokens) fit within `17.4%` of the `7.67M`-token KV pool on DGX Spark's unified memory.

## Agentic Workload (`agentic`)

Closed-loop 4-category pool (`prefix_cache = 1`, `spec_adaptive = 1`, `max_context = 32,768`, 42 requests per concurrency level).

### Single-Request (`C = 1`) Breakdown

| Category | Reqs | Prompt (avg) | Cache Hit (%) | Prefill (tok/s) | Server TTFT (ms) | Decode (tok/s) | TPOT (ms) | Mean Acc (%) | Tok/Round | Reasoning |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `multi_turn_agent` | 24 | 4,474 | 63.4% | 5,731.6 ± 2,070.8 | 256.5 ± 126.9 | 91.0 ± 14.7 | 11.27 | 24.6% | 2.24 | 0.0% |
| `code_generation` | 6 | 1,752 | 0.0% | 7,233.5 ± 640.2 | 239.1 ± 60.9 | 141.4 ± 15.6 | 7.14 | 40.7% | 3.47 | 0.0% |
| `deep_reasoning` | 6 | 558 | 0.0% | 4,672.6 ± 1,069.9 | 114.9 ± 27.3 | 111.3 ± 18.0 | 9.19 | 31.8% | 2.60 | 100.0% |
| `structured_output` | 6 | 1,204 | 0.0% | 5,216.6 ± 2,754.2 | 183.6 ± 109.8 | 213.6 ± 40.8 | 4.83 | 67.9% | 5.49 | 0.0% |

In `multi_turn_agent` (`C = 1`), turns 2–4 reuse `69.3%` of prompt tokens on average (`3,659 / 5,281` tokens cached, `255.9 ms` server TTFT vs `258.2 ms` for 2,054-token turn 1).

### Concurrency Scaling (`C = 1..8`)

| C | Reqs | Makespan (s) | Aggregate Decode (tok/s) | Req/s | Client TTFT p50/p95 (ms) | Chunk ITL p50/p95 (ms) | Prefix Hit (%) | Wave Acc (%) | Full-B Steady (tok/s) | Peak KV (%) | Preempt |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42 | 631.21 | 117.6 | 0.07 | 268.3 / 501.9 | 0.07 / 25.48 | 53.0% | 36.0% | 119.4 (`28,155` st) | 5.8% | 0 |
| 2 | 42 | 443.37 | 167.0 | 0.09 | 291.3 / 584.5 | 22.50 / 34.28 | 54.4% | 35.3% | 170.1 (`14,143` st) | 11.4% | 0 |
| 4 | 42 | 356.16 | 221.7 | 0.12 | 332.8 / 766.9 | 20.62 / 47.43 | 54.7% | 35.8% | 247.5 (`6,412` st) | 17.4% | 0 |
| 8 | 42 | 248.42 | 305.5 | 0.17 | 425.4 / 1,352.9 | 0.04 / 71.00 | 53.3% | 27.9% | 367.1 (`1,780` st) | 23.3% | 0 |

## Peak Saturation Reference (`saturation`)

Upper-bound decode ceiling using `config_transcode` (`max_tokens = 4096`, `ignore_eos = false`, `temperature = 0.2, top_p = 0.95, presence_penalty = 0.0`, `prefix_cache = 0`, `spec_adaptive = 1`).

| B | Steady @ B (tok/s) | Speedup vs B=1 | Step (ms) | Cadence (ms) | Wave Acc (%) | Tok/Round | Steady Steps | Makespan (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 307.6 | 1.00× | 25.78 | 25.78 | 98.9% | 7.92 | 516 | 13.82 |
| 2 | 486.3 | 1.58× | 32.70 | 32.70 | 99.2% | 7.94 | 511 | 17.90 |
| 4 | 756.2 | 2.46× | 42.08 | 42.07 | 99.1% | 7.93 | 503 | 23.94 |
| 8 | 1,163.6 | 3.78× | 54.71 | 54.69 | 99.1% | 7.93 | 487 | 32.92 |
| 16 | 1,646.6 | 5.35× | 77.26 | 77.24 | 99.0% | 7.93 | 456 | 49.72 |
| 32 | 1,791.3 | 5.82× | 142.19 | 142.23 | 99.1% | 7.93 | 391 | 92.30 |
