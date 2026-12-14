# NInfer v2 Benchmark Tools

NInfer v2 divides performance evaluation into three orthogonal layers:

1. **Layer 1 — Op & Comm Microbenchmarks** (`bench/ops/`, `bench/comm/`): Kernel roofline and collective latency.
   - SM12x Linear Cost Model Calibration: `fit_sm12x_linear.py`, `run_sm12x_calibration.py`, `run_sm12x_heldout.py`.
2. **Layer 2 — Engine Direct Benchmark** (`apps/ninfer-bench`): In-process `EngineRuntime` micro-harness with synthetic token sweeps, `--prefix-hit-ratio`, and `--profile-measured` (`cudaProfilerStart/Stop` + NVTX) for `nsys`.
3. **Layer 3 — Native End-to-End Serving Benchmark** (`tools/bench/serve/`): Pure Python standard-library suite targeting `ninfer-serve`'s native HTTP/SSE APIs (`GET /v1/system/info`, `GET /stats`, `POST /v1/responses/input_tokens`, and `X-NInfer-Metrics: 1`). Zero log scraping, zero third-party pip dependencies.

## Quick Start (`tools.bench.serve`)

### Managed Mode (launches & reuses up to 3 `ninfer-serve` groups automatically)

Fast development iteration (`dev`, ~2.5–4 min on RTX 5090):

```bash
python3 -m tools.bench.serve \
  --profile dev \
  --serve-bin ./build/rtx5090-release/apps/ninfer-serve \
  --artifact /home/neroued/ninfer/out/qwen4_35b_a3b.ninfer \
  --kv-quant fp8 --gdn-state-dtype fp32 \
  --speculative dflash --draft-tokens 7 --proposal-head full \
  --prefill-chunk 4096 --gpu-memory-utilization 0.85
```

Full milestone release campaign (`release`, 4 suites: `context`, `agentic`, `batch`, `saturation`):

```bash
python3 -m tools.bench.serve \
  --profile release \
  --serve-bin ./build/rtx5090-release/apps/ninfer-serve \
  --artifact /home/neroued/ninfer/out/qwen4_35b_a3b.ninfer \
  --kv-quant fp8 --gdn-state-dtype fp32 \
  --speculative dflash --draft-tokens 7 --proposal-head full \
  --prefill-chunk 4096 --gpu-memory-utilization 0.85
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

- **`context`**: Cold long-context sweep (`8K..256K`) calibrated via `POST /v1/responses/input_tokens` (±16 tokens). Runs MTP0 (`ignore_eos=true`) and optional Spec (`ignore_eos=false` + 60%-depth `AUDIT_TOKEN` recall). Automatically marks over-capacity lengths as `skipped_capacity`.
- **`agentic`**: 4 modern categories (4-turn coding agent with tool schemas + Radix prefix reuse, code generation/bugfix, deep reasoning with `thinking=true`, structured JSON/JSONL) run in a fixed-shuffle closed-loop worker pool across concurrencies `C=1..8`.
- **`batch`**: Pure MTP0 simultaneous waves (`C=1..16`, `prompt=2048`, `ignore_eos=true`) using `GET /stats` monotonic deltas on `decode_by_batch[B]` for exact full-batch steady throughput and cadence.
- **`saturation`**: Peak ceiling reference using `fixtures/config_transcode_jsonl.txt` (deterministic 90-record JSONL → TOML conversion, `ignore_eos=false`, `presence_penalty=0.0`). Reported separately from realistic `agentic` throughput.

## Artifacts

Every run writes a self-contained directory under `--out-dir` (or `--run-dir`):

- `manifest.json`: Full CLI, git commit/dirty state, `nvidia-smi` snapshot, server commands, VRAM guard checks, and raw `GET /v1/system/info` BootReports.
- `results.json` (`schema_version: 1`): Suite summaries, `/stats` deltas, quality audit totals, and per-request raw records.
- `report.md`: Structured Markdown report with hardware summary, per-suite tables, and completion/quality audit outcomes.
- `server_<group>.log`: Raw `ninfer-serve` stdout/stderr logs in managed mode.
