# Performance Evaluation Methodology

NInfer evaluates performance across three orthogonal layers so kernel efficiency, engine scheduling overhead, and end-to-end serving behavior can be measured and diagnosed independently without conflating hardware limits with model or workload variance.

1. **L1 — Operator & Collective Microbenchmarks (`bench/ops/`, `bench/comm/`)**: Cold-cache roofline characterization (`L2` flush >= `max(256 MiB, 3 * L2)`), linear cost calibration, and collective latency sweeps.
2. **L2 — Direct Engine Harness (`ninfer-bench`)**: In-process `EngineRuntime` evaluation reusing production `serve.toml` configurations without HTTP overhead, including synthetic prefix-hit sweeps and profiler gating (`--profile-measured`).
3. **L3 — Native End-to-End Serving Suite (`python3 -m tools.bench.serve`)**: Pure Python standard-library harness driving `ninfer-serve` and `ninfer-router` over HTTP/SSE and native server telemetry (`GET /v1/system/info`, `GET /stats`, `POST /v1/responses/input_tokens`, and `X-NInfer-Metrics: 1`). Zero third-party dependencies, zero log scraping.

For CLI flags, artifact schemas, and linear cost calibration procedures see [../../tools/bench/README.md](../../tools/bench/README.md).

---

## 1. Shared Telemetry & Honesty Invariants

Every end-to-end benchmark run—whether on a single workstation GPU or a multi-node disaggregated cluster—shares the same telemetry layer and reporting discipline:

- **Acceptance-Decoupled Optimization Ruler (`--spec-adaptive 0`, fixed `K`)**: Speculative acceptance rate is a property of the model and prompt distribution rather than kernel efficiency. End-to-end throughput (`tok/s`) scales linearly with acceptance and therefore mixes algorithmic luck with engine speed. Optimization rulers run the production speculative execution path with adaptive draft shrinking disabled (`--spec-adaptive 0`), exercising the true `T = B * (K + 1)` verify + draft + execution-graph workload, and anchor directly on full-batch **`step_latency_mean_ms`** (`Step (ms)`) and **`steady_cadence_ms`** (`Cadence (ms)`). Non-speculative (`speculative = "none"`) runs serve strictly as a reference baseline to compute the speculative step overhead ratio (`spec_step_ms / none_step_ms`, equal to break-even tokens per round).
- **Exact Monotonic `/stats` Buckets Without Silent Fallback**: Step latency, cadence, and steady throughput come from monotonic `GET /stats` deltas on `steps.decode_by_batch` rather than client wall-clock proxies. `StepMetricsTable` always indexes `decode_by_batch[B]` by global active decode rows (`CC`) across all replicas. When the exact target concurrency bucket is absent (for example, staggered prefill preventing all `CC` requests from decoding simultaneously), the harness records `null` and surfaces `BATCH_BUCKET_MISSING` instead of silently substituting a smaller transient bucket.
- **Under-Load Hardware Telemetry & Automatic Anomaly Surfacing**: Local runs poll device clocks, temperature, and power continuously under load, filtering idle clock samples before computing min/median/max statistics. Structural defects are promoted into a top-level **Anomalies & Warnings** table rather than buried in raw JSON:
  - `CLOCK_THROTTLE_DETECTED`: Loaded SM clock dropped more than `15%` below peak.
  - `LOW_VRAM_HEADROOM`: Post-boot free memory fell below the guard threshold (`--allow-low-vram-headroom`).
  - `ADAPTIVE_ENABLED_IN_STEP_RULER` / `ADAPTIVE_ENABLED_IN_SLA_DECODE`: Server reported `speculative_adaptive = true` during a fixed-`K` ruler.
  - `BATCH_BUCKET_MISSING`, `PREEMPTIONS_DETECTED`, `EARLY_STOP_DETECTED`, and `HIT_RATIO_MISMATCH`.
- **Non-Destructive Quality Audit & Explicit Capacity Boundaries**: Every response is audited for HTTP/SSE completion, emptiness, repetition loops, structured JSON/JSONL validity, needle recall, and target prefix hit tolerance. Context lengths or batch sizes exceeding `max_context_tokens`, KV pool capacity, or `max_batch_size` are recorded explicitly as `skipped_capacity`—never omitted or counted as passed.

---

## 2. Track A — Workstation & Open-Source Protocol (`--track workstation`)

Track A evaluates single-GPU and compact multi-GPU setups (such as desktop GPUs and unified-memory workstations) across four orthogonal suites. In managed mode (`--serve-bin` + `--artifact`), the CLI orchestrates up to four clean server groups (`none`, `step_spec`, `agentic`, `peak`); in external mode (`--url`), it runs directly against a live endpoint.

| Suite | Server Regime | Workload & Calibration | Primary Metrics |
|---|---|---|---|
| **`context`** | `prefix_cache=0`; `none` and optional `spec`; **`ignore_eos=true`**, `max_tokens=128` | Cold long-context sweep (`8K..256K` on `release`) calibrated via `/v1/responses/input_tokens` (`±16` tokens), with 60%-depth `AUDIT_TOKEN` recall. | Cold prefill (`tok/s`), server & client TTFT (`ms`), fixed-length single-request decode (`tok/s`), `Step (ms)`, needle recall. |
| **`step`** | `prefix_cache=0`; **`spec_adaptive=0`** (fixed `K`), plus optional `none` baseline | Simultaneous waves at `L ∈ {2048, 32768}` × `B ∈ {1, 2, 4, 8, 16, 32}` (`ignore_eos=true`, `decode=256`). | Full-batch `Step (ms)`, `Cadence (ms)`, `Host Gap (ms)`, optional `Norm TPS` / `Norm TPOT`, and `spec / none` break-even ratio. |
| **`agentic`** | `prefix_cache=1`, `spec_adaptive=1` | 4-category closed-loop pool across `C = 1..8`: 4-turn tool-using coding agent (Radix prefix reuse), code generation/bugfix, deep reasoning, and structured JSON/JSONL. | Category `C=1` breakdown, multi-turn prefix hit & TTFT speedup, closed-loop aggregate decode (`tok/s`), TTFT & ITL p50/p95, peak KV utilization. |
| **`saturation`** | `prefix_cache=0`, `spec_adaptive=1` | Strictly **one** highest-acceptance deterministic transcoding workload (`config_transcode`, `max_tokens=4096`) swept over `B ∈ {1, 2, 4, 8, 16, 32}`. | Full-batch steady decode ceiling (`tok/s`), `Speedup vs B=1`, `Step (ms)`, wave acceptance, early-stop audit. Reported strictly as an upper-bound reference, separate from `agentic`. |

Track A automatically renders two publication-ready pure-stdlib SVG figures from `results.json`: `*-context.svg` (cold prefill + single-request decode across context length) and `*-decode.svg` (left: fixed-`K` step latency ruler vs `none`; right: `saturation` ceiling vs realistic `agentic` throughput scaling).

---

## 3. Track B — Cluster & Business SLA Protocol (`--track sla`)

Track B targets externally deployed multi-GPU, multi-node, or disaggregated Prefill/Decode endpoints (`--url`). Prefill and Decode pools must be evaluated on their native production topologies—never running Prefill sweeps against Decode-only data-parallel pools.

| Suite | Target Pool Topology | Workload & Verification | Primary Metrics |
|---|---|---|---|
| **`sla_prefill`** | Prefill pool (e.g., `PP` stages) | High-hit business SLA cases (default `ISL = 112,640`, target `0.93` hit built from a byte-identical shared prefix + unique high-entropy suffix, verified against server-reported `cached_prompt / prompt`) plus cold sweeps (`8K / 32K / 110K @ 0.0`, `max_tokens=1`). | Computed prefill (`tok/s` total & per rank), effective input throughput (`tok/s`), actual prefix hit verification, server & client TTFT p50/p95. |
| **`sla_decode`** | Decode pool (e.g., `DP + EP + VTP`, fixed-`K` speculative) | Long-context simultaneous decode waves (`ISL = 112,640`, `decode = 224`, `ignore_eos=true`, default `sla` sampling `temperature=0.6, top_p=0.95, top_k=20, presence_penalty=0.0` so cross-replica VTP stays on its `Portable` collective path) aligned by `B_local * dp` or explicit `CC`, seeded via a leading `system` shared anchor (`--sla-decode-prefix-hit`). | `Step (ms)`, `Cadence (ms)`, normalized cluster & per-rank TPS and `Norm TPOT` (`--norm-tokens-per-step`, optional `--sla-tpot-ms` `PASS`/`FAIL`), alongside real measured TPS, wave acceptance, and exact global DP bucket match status; emits `*-sla.svg`. |
| **`sla_drift`** | Decode pool with dynamic `EPLB` | Sequential multi-stage real domain shifts (e.g., `code -> math` using built-in or custom `--domain-file` corpora, `sla` sampling) exercising natural MoE routing migration without synthetic trace injection. | Per-stage `Step (ms)`, `Cadence (ms)`, normalized & real TPS, acceptance rate, and preemptions across convergence and post-shift stages. |

---

## 4. Archiving Target Performance Reports

Locked-clock target performance archives live under `docs/performance/<target>/<model>.md` (with sibling SVG charts) in each target's corresponding branch so hardware-specific archives remain cleanly isolated across targets. Every archived report must include:

1. **Anomalies, Limitations & Unmeasured Scope First**: Any clock throttling, capacity skips, preemptions, or unmeasured regimes stated upfront.
2. **Exact Reproduction Envelope**: Git commit, binary build preset, artifact precision/quantization recipe, topology, full launch config or CLI flags, driver/toolkit versions, and under-load clock/temperature/power medians.
3. **Complete Point-by-Point Tables & Embedded SVGs**: Full `context`, `step`, `agentic`, and `saturation` tables (Track A) or `sla_prefill`, `sla_decode`, and `sla_drift` tables (Track B) backed by archived `manifest.json` and `results.json` (`schema_version = 3`). Summary means never substitute for per-point metrics.
