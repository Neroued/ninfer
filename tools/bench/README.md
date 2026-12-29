# NInfer Benchmark Tools

NInfer divides performance evaluation into three orthogonal layers:

1. **Layer 1 — Op & Comm Microbenchmarks** (`bench/ops/`, `bench/comm/`): Kernel roofline and collective latency.
   - [Linear cost calibration](#linear-cost-calibration) uses `gen_linear_suites.py` and `calibrate_linear.py`.
2. **Layer 2 — Engine Direct Benchmark** (`apps/ninfer-bench`): In-process `EngineRuntime` micro-harness with synthetic token sweeps, `--prefix-hit-ratio`, and `--profile-measured` (`cudaProfilerStart/Stop` + NVTX) for `nsys`.
3. **Layer 3 — Native end-to-end serving benchmark** (`tools/bench/serve/`) uses the Python standard library to drive `ninfer-serve` or `ninfer-router` over HTTP/SSE. Both tracks use `GET /obs/info`, `GET /obs/snapshot`, `POST /v1/responses/input_tokens` and `X-NInfer-Metrics: 1`. The suite generates SVG charts from measured data.

See [docs/performance/methodology.md](../../docs/performance/methodology.md) for the complete evaluation methodology and reporting invariants.

## Quick Start (`tools.bench.serve`)

### Track A — Workstation Managed Mode (launches up to 4 clean `ninfer-serve` groups)

Fast development iteration (`dev`):

```bash
python3 -m tools.bench.serve \
  --track workstation --profile dev \
  --serve-bin ./build/rtx5090-release/apps/ninfer-serve \
  --artifact out/qwen4_35b_a3b.ninfer \
  --kv-quant fp8 --linear-state-dtype fp32 \
  --speculative dflash --draft-tokens 7 --proposal-head main \
  --prefill-chunk 4096 --device-headroom auto
```

Full milestone release campaign (`release`, 4 suites: `context`, `agentic`, `step`, `saturation`, auto-generating `*-context.svg` and `*-decode.svg`):

```bash
python3 -m tools.bench.serve \
  --track workstation --profile release \
  --serve-bin ./build/rtx5090-release/apps/ninfer-serve \
  --artifact out/qwen4_35b_a3b.ninfer \
  --kv-quant fp8 --linear-state-dtype fp32 \
  --speculative dflash --draft-tokens 7 --proposal-head main \
  --prefill-chunk 4096 --device-headroom auto \
  --chart-prefix qwen4-35b-a3b
```

### Track A — External Endpoint Mode (`--url`)

Benchmark an already-running `ninfer-serve` or `ninfer-router` instance:

```bash
python3 -m tools.bench.serve --track workstation --profile dev \
  --url http://127.0.0.1:8000 --suite agentic,saturation
```

### Track B — Cluster / Business SLA Mode (`--track sla`, `--url` required)

Use a unified Serve endpoint or route through the cluster gateway. Dedicated Prefill and Decode workers accept generation through Mux. On a multi-model router, pass `--model ID` to select the workload. The harness counts ranks, replicas and capacity by stage for the selected model. Unified workers participate in both stages. The deployment table identifies the reference worker used for device and model details.

```bash
# Prefill pool (110K @ 0.93 prefix hit + cold 8K/32K/110K)
python3 -m tools.bench.serve --track sla --suite sla_prefill \
  --url http://127.0.0.1:8080 --sla-isl 112640 --sla-prefill-hit-ratio 0.93

# Decode pool (DP-aligned local batches + normalized TPOT SLA gate + *-sla.svg)
python3 -m tools.bench.serve --track sla --suite sla_decode \
  --url http://127.0.0.1:8080 --sla-isl 112640 \
  --sla-local-batches 4,8,16,24,32 --norm-tokens-per-step 3.2 --sla-tpot-ms 20.0

# Online EPLB domain drift (real code -> math shift)
python3 -m tools.bench.serve --track sla --suite sla_drift \
  --url http://127.0.0.1:8080 --drift-concurrency 64 --norm-tokens-per-step 3.2
```

### Regenerate SVG Charts Standalone & Run Unit Tests (Pure CPU)

```bash
python3 -m tools.bench.serve.charts bench_results/<run>/results.json --prefix model-name
python3 -m unittest -v tools/bench/serve/test_serve_bench.py
```

## Suites

### Track A (`--track workstation`)

- **`context`**: Cold long-context sweep (`8K..256K` on `release`) calibrated via `POST /v1/responses/input_tokens` (`±16` tokens). Runs `none` and optional `spec`, both with **`ignore_eos=true`** (`max_tokens=128`) plus 60%-depth `AUDIT_TOKEN` recall and `B=1` `step_latency_mean_ms`. Marks over-capacity lengths as `skipped_capacity`.
- **`step`**: Acceptance-decoupled fixed-`K` optimization ruler (`--spec-adaptive 0`, `prefix_cache=0`) across `L ∈ {2048, 32768}` and `B ∈ {1, 2, 4, 8, 16, 32}` (`ignore_eos=true`), reporting `step_latency_mean_ms`, `steady_cadence_ms`, `host_gap_ms`, optional `norm_tps`/`norm_TPOT` (`--norm-tokens-per-step`), and `spec / none` step overhead break-even table.
- **`agentic`**: 4 modern categories (4-turn coding agent with tool schemas + Radix prefix reuse, code generation/bugfix, deep reasoning with `thinking=true`, structured JSON/JSONL) run in a fixed-shuffle closed-loop pool across `C = 1..8` (`prefix_cache=1`, `spec_adaptive=1`).
- **`saturation`**: Single highest-acceptance upper-bound showcase reference (`fixtures/config_transcode_jsonl.txt`, deterministic 90-record JSONL -> TOML conversion, `ignore_eos=false`, `max_tokens=4096`, `presence_penalty=0.0`) scaled across `B = 1..32`. Reported strictly separately from realistic `agentic` throughput.

### Track B (`--track sla`)

- **`sla_prefill`**: High-hit business SLA (`110K @ 0.93` with strict server-reported hit-ratio verification) plus cold sweeps (`8K / 32K / 110K @ 0.0`, `max_tokens=1`), reporting total and per-rank computed prefill throughput, effective input throughput, and TTFT p50/p95.
- **`sla_decode`**: Long-context simultaneous decode waves (`ISL = 112,640`, `decode = 224`, `ignore_eos=true`) using a leading `system` shared context for single-wave `SharedAnchor` warmup and exact global `decode_by_batch[CC]` lookup, reporting `step_ms`, `cadence_ms`, `norm_tps` (total & per rank), `norm_TPOT` with optional SLA `PASS`/`FAIL`, alongside real measured throughput and wave acceptance.
- **`sla_drift`**: Multi-stage real domain shift (`code -> math`, built-in or `--domain-file domain=/path`) evaluating online `EPLB` dynamic convergence.

## Artifacts

Every run writes a self-contained directory under `--out-dir` (or `--run-dir`):

- `manifest.json` records the CLI, track and profile, source revision, server commands, available device telemetry and memory checks. `boot_reports` stores full engine inventories. For a router, the harness enriches the selected workers in `GET /obs/info` with their full `workers[].info` inventories.
- `results.json` contains suite summaries, `/obs/snapshot` deltas with batch matching metadata, anomalies, quality audits, chart names and per-request records.
- `report.md`: Structured Markdown report leading with **Anomalies & Warnings**, hardware/deployment telemetry, per-suite tables, break-even or SLA status, and completion/quality audit outcomes.
- `<chart-prefix>-{context,decode,sla}.svg`: Pure-stdlib vector charts (disable with `--charts 0`).
- `server_<group>.log`: Raw `ninfer-serve` stdout/stderr logs in managed mode (`none`, `step_spec`, `agentic`, `peak`).

## Measurement and report conventions

`ninfer-bench` uses `--warmup 0|1|true|false` for startup and `--warmup-rounds N` for unmeasured rounds per point. A positive `--prefix-hit-ratio` requires prefix caching. The direct JSON and CSV reports share the same point summaries. JSON includes the build `version`, engine inventory under `info` and raw `points[].repeats[]`. With `--step-timing`, points and measured repeats include `step_timing`. Rank activity skew (`gpu_skew_ms`) is reported under `step_timing.gpu_skew` as `mean_ms`, `p50_ms` and `p95_ms`.

* `prefill_tokens_per_second` in the direct benchmark uses computed tokens and the union of prefill time intervals, including mixed steps with prefill rows. Each `step_latency_*` sample measures submit-to-commit time for one pure, unpreempted decode or verify step with exactly B active rows. `step_latency_samples` counts these observations.
* `steady_decode_tokens_per_second` and `steady_cadence_ms` use commit-to-commit intervals between consecutive qualifying steps at `B`. One such step provides a latency sample but no interval. Serving `aggregate_decode_tokens_per_second` divides committed decode tokens by the entire wave duration, including prefill. Serving step latency uses the exact `steps.decode_by_batch` entry for `CC` from drained `/obs/snapshot` samples. The average batch is the delta of `scheduling.decode_row_rounds` divided by the delta of `scheduling.decode_steps`. Serving `lifetime_max_pressure_ratio` reports the highest lifetime device pressure among measured workers at the end of the wave. The router’s `cluster_totals.peak_pressure_ratio` instead compares current worker pressures.
* Router rollups are asynchronous. The harness reads healthy workers’ full snapshots over `/obs/workers/{id}/snapshot` at idle boundaries. It sums their counters and only uses an exact batch bucket when one decode-capable worker supplies it. When `stats_delta.steps.decode_engine_count` exceeds one, the engines have independent step clocks and the harness skips the missing global bucket warning.
* Normalized decode metrics (`norm_decode_tokens_per_second = CC * R * 1000 / cadence_ms`, `norm_tpot_ms = cadence_ms / R`, with `R = --norm-tokens-per-step` and fallback to `step_latency_mean_ms` when no steady interval exists) decouple engine step speed from workload acceptance variance on fixed-`K` runs (`--spec-adaptive 0`).
* Direct point summaries average available repeat values, including per-repeat percentiles. Preemptions are summed. `speculative_acceptance_rate_mean` weights each repeat (direct) or request (serving) with drafts equally. `overall_speculative_acceptance_rate` (direct point) and `wave_speculative_acceptance_rate` (serving wave) divide total accepted drafts by total drafted tokens.
* Serving `*_stddev` is the sample standard deviation (denominator N − 1), available for two or more observations. A measured zero remains zero. Missing means, percentiles, standard deviations, steady rates, cadence and acceptance ratios use JSON `null`, empty CSV cells and a dash in tables. Raw counters remain numeric.
* The engine inventory exposes `model.ngram.placement`, `model.features.prefix_cache`, `model.speculative`, `model.limits` and `capacity`. The memory guard uses `ranks[0].unified_memory` and `ranks[0].memory.device_free_post_boot_bytes`. Startup timings include `model_load_rank0`, `warmup_total_rank0` and `total_boot` in `startup_timings_ms`. Each rank reports `warmup_graphs_captured`.
* Per-request `ninfer_metrics` carries token, speculative and scheduling counters directly. The suite computes rates from `computed_prefill_tokens` and `committed_decode_tokens` over the corresponding stages in `timings_ms`. Cached and computed prompt tokens must sum to the prompt length. Preemptions and P/D tail recomputation can increase this sum.

## Linear cost calibration

Build `ninfer_linear_cost_capi` in a CPU or GPU build tree. The shared object lives at the build root. Python fitting requires NumPy and SciPy. The generator and the ABI check only require the Python standard library.

```bash
python3 tools/bench/gen_linear_suites.py --arch sm12x --self-check --output out/suites
python3 tools/bench/check_linear_cost_abi.py build-cpu-rel
```

The generator expands production tokens before excluding production keys. Use `--production PATH...` to supply the complete production CSV set for a different target. Use only the Train and Val manifests during calibration. Keep Held-Out sealed until final acceptance. For SM12x, `Production.csv` lists the expanded application cases, including split segments, candidates, epilogues and opaque activation packets. Reserve the frozen acceptance keys for exclusion. Use `--prequantized` for prepacked calibration samples and `--opaque-only` for production packets without a BF16 view.

Capture the target's `ninfer_bench_linear --probe-hw` JSON and use `--sweep-pool --dump-candidates PATH` with cold operands, GraphBody and one invocation per sample. Use `--cache cold --graph 1 --body-timing --graph-batch 1` and flush at least 256 MiB or three times L2, whichever is larger. Each sample records its clock and the workspace budget of the public route. When splitting one long sweep across jobs, pass the full original token interval to each shard with `--workspace-range MIN,MAX`. Pass one dtype per fit. The FP8 block and NVFP4 scale variants share their respective tables. Check alias parity separately when fitting only the primary format. Linear and SwiGLU use independent parameters and share a generated header. Repeat `--samples SKU=PATH` for additional CSVs. Spark is calibrated separately from desktop GPUs.

```bash
python3 tools/bench/calibrate_linear.py --lib build-cpu-rel/libninfer_linear_cost.so \
  --manifest out/suites --profile 5090=out/probe.json \
  --samples 5090=out/train.csv --samples 5090=out/val.csv \
  --emit-header out/coefficients --report out/report.json
```

The fitter reads the ABI version from `cost_capi.h`. Rebuild the shared object after changes to the hardware, kernel or plan records. A diagnostic sweep measures all legal raster orders. The C++ production selector supplies the single raster per tile used for fitting and ranking. The full measured pool remains the oracle.

The first stage jointly fits each kernel with a weighted Huber loss and mild priors. On SM12x, the weight for each Train observation includes its squared throughput relative to the fastest legal plan for that problem. The weights are normalized per kernel so heavily oversampled slow split counts cannot dominate the fit. All coefficients active for that kernel stay in the joint fit, including dequantization for quantized GEMV and SIMT paths. The second stage refines those coefficients within bounded intervals using steady-clock Train regret and the loaded-clock loss. For three-repeat Spark Train samples, `--burst-guard-ratio 1.08` substitutes the minimum when the median exceeds the minimum by more than 8%. Both statistics are retained for validation. The report lists separate Top 20 timing residuals and routing losses for each statistic, fold and operation.

The optional CSV columns `retained` (0 or 1) and `baseline_us` specify the final subset and external comparison for each point. Without a pruning decision the full pool is retained. Missing external measurements leave baseline ratios null. The report gives measured costs of the full-pool winner, retained winner and predicted choice. Timing errors use per-plan loaded clocks. Selection uses the target profile clock for all plans. The `--noise-us` and `--noise-fraction` options set lower bounds for the noise estimates in the residual report.
