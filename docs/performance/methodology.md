# Serving Performance Methodology

NInfer measures performance across three layers so kernel efficiency, engine scheduling, and HTTP serving behavior can be evaluated independently:

1. **Operator & collective microbenchmarks (`bench/ops/`, `bench/comm/`)**: Cold-cache roofline measurements, linear cost calibration, and collective latency sweeps.
2. **Direct engine harness (`ninfer-bench`)**: In-process engine evaluation reusing production `serve.toml` configurations without HTTP overhead, including synthetic prefix-hit sweeps and profiler gating (`--profile-measured`).
3. **End-to-end serving suite (`python3 -m tools.bench.serve`)**: Pure Python standard-library harness driving `ninfer-serve` and `ninfer-router` over OpenAI-compatible HTTP/SSE and native telemetry endpoints (`GET /v1/system/info`, `GET /stats`, `POST /v1/responses/input_tokens`, and `X-NInfer-Metrics: 1`).

For CLI options, JSON result schemas, and cost calibration usage see [../../tools/bench/README.md](../../tools/bench/README.md).

## Measurement Boundaries & Telemetry

- **Fixed-`K` step ruler (`--spec-adaptive 0`)**: End-to-end decode throughput (`tok/s`) scales with speculative acceptance rate, which depends on the model and prompt distribution. To isolate engine and kernel execution speed, step-latency sweeps run the full speculative path with adaptive draft shrinking disabled (`T = B * (K + 1)` verify + draft + execution graph) and report server-measured full-batch **`Step (ms)`** (`step_latency_mean_ms`) and **`Cadence (ms)`** (`steady_cadence_ms`). Non-speculative (`speculative = none`) runs establish the break-even ratio (`spec_step_ms / none_step_ms`).
- **Server-side `/stats` buckets**: Step latency, cadence, and steady throughput come from monotonic `GET /stats` deltas on `steps.decode_by_batch`, indexed by active global decode concurrency (`B` or `CC`) across all data-parallel replicas.
- **Hardware telemetry & response checks**: Local runs poll device clocks, temperature, and power continuously under load. Responses are verified for HTTP/SSE completion, non-emptiness, structured output validity, needle recall, and server-reported prefix hit ratios. Startup and warmup are excluded from measured intervals.

## Track A — Workstation Protocol (`--track workstation`)

Evaluates single-GPU and compact workstation deployments across four suites. In managed mode (`--serve-bin` + `--artifact`), the harness starts clean servers per regime (`none`, fixed-`K` `step_spec`, `agentic`, and `saturation`); in external mode (`--url`), it targets a running endpoint.

| Suite | Server Regime | Workload | Primary Metrics |
|---|---|---|---|
| **`context`** | `prefix_cache=0`; `none` and `spec`; `ignore_eos=true`, `max_tokens=128` | Cold long-context sweep (`8K..256K`), calibrated via `/v1/responses/input_tokens` with 60%-depth needle recall. | Cold prefill (`tok/s`), server & client TTFT (`ms`), single-request decode (`tok/s`), `Step (ms)`, needle recall. |
| **`step`** | `prefix_cache=0`; `spec_adaptive=0` (fixed `K`) plus `none` baseline | Simultaneous waves at `L ∈ {2048, 32768}` × `B ∈ {1, 2, 4, 8, 16, 32}` (`ignore_eos=true`). | Full-batch `Step (ms)`, `Cadence (ms)`, `Host Gap (ms)`, `spec / none` break-even ratio. |
| **`agentic`** | `prefix_cache=1`, `spec_adaptive=1` | 4-category closed-loop pool (`C = 1..8`): 4-turn tool-using agent (Radix prefix reuse), code generation, deep reasoning, and structured JSON/JSONL. | Per-category `C=1` breakdown, multi-turn prefix hit & TTFT, closed-loop aggregate decode (`tok/s`), TTFT & ITL p50/p95. |
| **`saturation`** | `prefix_cache=0`, `spec_adaptive=1` | High-acceptance deterministic transcoding (`config_transcode`, `max_tokens=4096`) across `B ∈ {1, 2, 4, 8, 16, 32}`. | Full-batch steady decode ceiling (`tok/s`), `Speedup vs B=1`, `Step (ms)`, wave acceptance. Reported separately from `agentic`. |

Track A renders two SVG figures from `results.json`: `*-context.svg` (prefill and single-request decode across context length) and `*-decode.svg` (fixed-`K` step latency and decode throughput scaling).

## Track B — Cluster SLA Protocol (`--track sla`)

Evaluates externally deployed multi-GPU, multi-node, or disaggregated Prefill/Decode pools (`--url`) on their native production topologies.

| Suite | Pool Topology | Workload | Primary Metrics |
|---|---|---|---|
| **`sla_prefill`** | Prefill pool (e.g., `PP` stages) | High-hit SLA cases (default `ISL = 112,640`, `93%` target hit via a shared leading prefix) plus cold sweeps (`8K / 32K / 110K`, `max_tokens=1`). | Computed prefill (`tok/s` total & per die), effective input (`tok/s`), actual prefix hit, server & client TTFT p50/p95. |
| **`sla_decode`** | Decode pool (e.g., `DP + EP + VTP`, fixed-`K` speculative) | Simultaneous long-context decode waves (`ISL = 112,640`, `decode = 224`, `ignore_eos=true`, `sla` sampling `presence_penalty=0.0`) seeded with a shared `system` anchor across target global concurrency `CC`. | `Step (ms)`, `Cadence (ms)`, normalized cluster & per-die TPS and `Norm TPOT` (`--norm-tokens-per-step`, `--sla-tpot-ms`), real TPS, wave acceptance. Emits `*-sla.svg`. |
| **`sla_drift`** | Decode pool with dynamic `EPLB` | Sequential domain shifts (e.g., `code -> math`) exercising online MoE routing migration without synthetic traces. | Per-stage throughput, acceptance rate, and EPLB migration telemetry across convergence and post-shift stages. |

## Performance Archives

- [rtx5090/qwen4-35b-a3b.md](rtx5090/qwen4-35b-a3b.md) — `Qwen4-35B-A3B` on NVIDIA RTX 5090 (Track A)
- [spark/qwen4-35b-a3b.md](spark/qwen4-35b-a3b.md) — `Qwen4-35B-A3B` on single NVIDIA DGX Spark (Track A)

Additional target-specific archives live under `docs/performance/<target>/` in their corresponding target branches.
