# NInfer v2 Benchmark Tools

NInfer v2 divides performance evaluation into three orthogonal layers:

1. **Layer 1 — Op & Comm Microbenchmarks** (`bench/ops/`, `bench/comm/`): Kernel roofline and collective latency.
   - [Linear cost calibration](#linear-cost-calibration) uses `gen_linear_suites.py` and `calibrate_linear_v2.py`.
2. **Layer 2 — Engine Direct Benchmark** (`apps/ninfer-bench`): In-process `EngineRuntime` micro-harness with synthetic token sweeps, `--prefix-hit-ratio`, and `--profile-measured` (`cudaProfilerStart/Stop` + NVTX) for `nsys`.
3. **Layer 3 — Native End-to-End Serving Benchmark** (`tools/bench/serve/`): Pure Python standard-library suite targeting `ninfer-serve`'s native HTTP/SSE APIs (`GET /v1/system/info`, `GET /stats`, `POST /v1/responses/input_tokens`, and `X-NInfer-Metrics: 1`). Zero log scraping, zero third-party pip dependencies.

## Quick Start (`tools.bench.serve`)

### Managed Mode (launches & reuses up to 3 `ninfer-serve` groups automatically)

Fast development iteration (`dev`, ~2.5–4 min on RTX 5090):

```bash
python3 -m tools.bench.serve \
  --profile dev \
  --serve-bin ./build/rtx5090-release/apps/ninfer-serve \
  --artifact out/qwen4_35b_a3b.ninfer \
  --kv-quant fp8 --linear-state-dtype fp32 \
  --speculative dflash --draft-tokens 7 --proposal-head main \
  --prefill-chunk 4096 --device-headroom 4G
```

Full milestone release campaign (`release`, 4 suites: `context`, `agentic`, `batch`, `saturation`):

```bash
python3 -m tools.bench.serve \
  --profile release \
  --serve-bin ./build/rtx5090-release/apps/ninfer-serve \
  --artifact out/qwen4_35b_a3b.ninfer \
  --kv-quant fp8 --linear-state-dtype fp32 \
  --speculative dflash --draft-tokens 7 --proposal-head main \
  --prefill-chunk 4096 --device-headroom 4G
```

### External Endpoint Mode (`--url`)

Benchmark an already-running `ninfer-serve` or `ninfer-router` cluster (single-node, dual-Spark, or PD-disaggregated):

```bash
python3 -m tools.bench.serve --profile dev --url http://127.0.0.1:8000 --suite agentic,saturation
```

### Unit Tests (Pure CPU)

```bash
python3 -m unittest tools/bench/serve/test_serve_bench.py
```

## Suites

- **`context`**: Cold long-context sweep (`8K..256K`) calibrated via `POST /v1/responses/input_tokens` (±16 tokens). Runs `none` (`ignore_eos=true`) and optional Spec (`ignore_eos=false` + 60%-depth `AUDIT_TOKEN` recall). Automatically marks over-capacity lengths as `skipped_capacity`.
- **`agentic`**: 4 modern categories (4-turn coding agent with tool schemas + Radix prefix reuse, code generation/bugfix, deep reasoning with `thinking=true`, structured JSON/JSONL) run in a fixed-shuffle closed-loop worker pool across concurrencies `C=1..8`.
- **`batch`**: Pure `none` simultaneous waves (`C=1..16`, `prompt=2048`, `ignore_eos=true`) using `GET /stats` monotonic deltas on `decode_by_batch[B]` for exact full-batch steady throughput and cadence.
- **`saturation`**: Peak ceiling reference using `fixtures/config_transcode_jsonl.txt` (deterministic 90-record JSONL → TOML conversion, `ignore_eos=false`, `presence_penalty=0.0`). Reported separately from realistic `agentic` throughput.

## Artifacts

Every run writes a self-contained directory under `--out-dir` (or `--run-dir`):

- `manifest.json`: Full CLI, git commit/dirty state, `nvidia-smi` snapshot, server commands, VRAM guard checks, and raw `GET /v1/system/info` BootReports.
- `results.json` (`schema_version: 2`): Suite summaries, `/stats` deltas, quality audit totals, and per-request raw records.
- `report.md`: Structured Markdown report with hardware summary, per-suite tables, and completion/quality audit outcomes.
- `server_<group>.log`: Raw `ninfer-serve` stdout/stderr logs in managed mode.

## Measurement and report conventions

`ninfer-bench` uses `--warmup 0|1|true|false` for startup and `--warmup-rounds N` for unmeasured rounds per point. A positive `--prefix-hit-ratio` requires prefix caching. The direct JSON and CSV reports share the same point summaries. JSON schema 2 also includes raw repeats and the boot report.

* `prefill_tokens_per_second` in the direct benchmark uses computed tokens and the union of prefill time intervals. Each `step_latency_*` sample measures submit-to-commit time for one pure, unpreempted decode or verify step with exactly B active rows. `step_latency_samples` counts these observations.
* `steady_decode_tokens_per_second` and `steady_cadence_ms` use commit-to-commit intervals between consecutive qualifying steps at B. One such step provides a latency sample but no interval. Serving `aggregate_decode_tokens_per_second` divides committed decode tokens by the entire wave duration, including prefill. Serving step latency uses the full `/stats` batch bucket, and serving `peak_kv_utilization` is the server lifetime peak at the end of the wave.
* Direct point summaries average available repeat values, including per-repeat percentiles. Preemptions are summed. `speculative_acceptance_rate_mean` weights each repeat (direct) or request (serving) with drafts equally. `overall_speculative_acceptance_rate` (direct point) and `wave_speculative_acceptance_rate` (serving wave) divide total accepted drafts by total drafted tokens.
* Serving `*_stddev` is the sample standard deviation (denominator N − 1), available for two or more observations. A measured zero remains zero. Missing means, percentiles, standard deviations, steady rates, cadence and acceptance ratios use JSON `null`, empty CSV cells and a dash in tables. Raw counters remain numeric.
* The schema 3 boot report uses `model.ngram_placement` and `model.prefix_cache`. Model load and warmup describe rank 0, with graph count in `warmup_graphs_captured` and milliseconds in `startup_timings_ms`. The loader timer excludes the distributed barrier and warmup. `total_boot` includes distributed coordination.

## Linear cost calibration

Build `ninfer_linear_cost_capi` in a CPU or GPU build tree. The shared object lives at the build root. Python fitting requires NumPy and SciPy. The generator and the ABI check only require the Python standard library.

```bash
python3 tools/bench/gen_linear_suites.py --arch sm12x --self-check --output out/suites
python3 tools/bench/check_linear_cost_abi.py build-cpu-rel
```

The generator expands production tokens before excluding production keys. Use `--production PATH...` to supply the complete production CSV set for a different target. Use only the Train and Val manifests during calibration. Keep Held-Out sealed until final acceptance. For SM12x, `Production.csv` lists the expanded application cases, including split segments, candidates, epilogues and opaque activation packets. Reserve the legacy frozen keys for exclusion. Use `--prequantized` for prepacked calibration samples and `--opaque-only` for production packets without a BF16 view.

Capture the target's `ninfer_bench_linear --probe-hw` JSON and use `--sweep-pool --dump-candidates PATH` with cold operands, GraphBody and one invocation per sample. Use `--cache cold --graph 1 --body-timing --graph-batch 1` and flush at least 256 MiB or three times L2, whichever is larger. Each sample records its clock and the workspace budget of the public route. When splitting one long sweep across jobs, pass the full original token interval to each shard with `--workspace-range MIN,MAX`. Pass one dtype per fit. The FP8 block and NVFP4 scale variants share their respective tables. Check alias parity separately when fitting only the primary format. Linear and SwiGLU use independent parameters and share a generated header. Repeat `--samples SKU=PATH` for additional CSVs. For `ivcore30`, supply both `oam` and `pcie` profiles and their respective samples. Spark is calibrated separately from desktop GPUs.

```bash
python3 tools/bench/calibrate_linear_v2.py --lib build-cpu-rel/libninfer_linear_cost.so \
  --manifest out/suites --profile 5090=out/probe.json \
  --samples 5090=out/train.csv --samples 5090=out/val.csv \
  --emit-header out/coefficients --report out/report.json
```

The fitter reads the ABI version from `cost_capi.h`. Rebuild the shared object after changes to the hardware, kernel or plan records. A diagnostic sweep measures all legal raster orders. The C++ production selector supplies the single raster per tile used for fitting and ranking. The full measured pool remains the oracle.

The first stage jointly fits each kernel with a weighted Huber loss and mild priors. On SM12x, the weight for each Train observation includes its squared throughput relative to the fastest legal plan for that problem. The weights are normalized per kernel so heavily oversampled slow split counts cannot dominate the fit. All coefficients active for that kernel stay in the joint fit, including dequantization for quantized GEMV and SIMT paths. The second stage refines those coefficients within bounded intervals using steady-clock Train regret and the loaded-clock loss. For three-repeat Spark Train samples, `--burst-guard-ratio 1.08` substitutes the minimum when the median exceeds the minimum by more than 8%. Both statistics are retained for validation. The report lists separate Top 20 timing residuals and routing losses for each statistic, fold and operation.

The optional CSV columns `retained` (0 or 1) and `baseline_us` specify the final subset and external comparison for each point. Without a pruning decision the full pool is retained. Missing external measurements leave baseline ratios null. The report gives measured costs of the full-pool winner, retained winner and predicted choice. Timing errors use per-plan loaded clocks. Selection uses the target profile clock for all plans. The `--noise-us` and `--noise-fraction` options set lower bounds for the noise estimates in the residual report.
