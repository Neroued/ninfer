# Upgrading from Legacy NInfer (`archive/v1`)

This guide helps existing open-source users—primarily single-GPU RTX 5090 and DGX Spark deployments—migrate from the previous mainline (preserved at tag `archive/v1`) to the current mainline.

## Staying on `archive/v1`

The legacy v1 monitor remains on `archive/v1`. Pin your checkout to that tag if you need the original monitor, the standalone `apps/ninfer` interactive CLI, `apps/ninfer-perplexity`, pre-v3 `.ninfer` upgrade tools, or a model marked as removed below.

```bash
git fetch --tags
git checkout archive/v1
```

## Artifact & Model Compatibility

The `.ninfer v3` binary container format, quantization layouts, and weight bindings for retained models are backward-compatible.

| Model / Artifact | Status on Current Mainline | Action Required |
|---|---|---|
| **Qwen4-35B-A3B** (`.ninfer` + optional `.ngram-{q8,bf16}.ninfer`) | Supported | None — reuse existing files directly |
| **Qwen3.6 / Qwen3.8-27B** (`groupwise-int`, `nvfp4`) | Supported | None — reuse existing files directly |
| **Qwen3.6-35B-A3B** | Supported | None — reuse existing files directly |
| **Qwen3.8-Flash-Next** | Supported | None — reuse existing files directly |
| **GLM-5.3-Flash** | Supported | None — reuse existing files directly |
| **DeepSeek-V4.1-Flash** | Added | Convert with `deepseek_v41_spark_exl3` or `deepseek_v41_f4f8` |
| **Inkling-2-Mini** | Removed | Stay on `archive/v1` |
| **Pre-v3 `.ninfer` artifacts** | Upgrade tool removed | Upgrade on `archive/v1` or re-convert via `tools.convert` |

## Build, Binaries & Docker

1. **Install `libpng-dev`** alongside the existing build dependencies (`libjpeg`, `FFmpeg`, `hwloc >= 2.5`, `libcurl >= 7.85`, optional `liburing >= 2.5`). See [deployment.md](deployment.md) for the full list.
2. **Remove old `build/` directories** before re-configuring so stale CMake caches and removed binaries are cleared.
3. **Update CMake presets**:
   - `rtx5090-release` stays `rtx5090-release`; `rtx5090-dev` and `rtx5090-ops` are replaced by `rtx5090-debug` (and `rtx5090-release`).
   - `dgx-spark-release` / `dgx-spark-dev` are renamed to `spark-release` / `spark-debug`.
   - Distributed execution (`ninfer-worker`) is built by default on GPU targets; `-DNINFER_ENABLE_DISTRIBUTED=ON` is no longer needed.
4. **Updated binary set**:
   - **Removed**: `apps/ninfer` (use `ninfer-serve` + HTTP requests) and `apps/ninfer-perplexity`.
   - **Retained**: `apps/ninfer-serve`, `apps/ninfer-worker`.
   - **Added**: `apps/ninfer-bench` (direct engine benchmark) and `apps/ninfer-router` (pure-CPU multi-instance and P/D router).
5. **Docker**: Rebuild from the updated [Dockerfile](../Dockerfile). Pass `--artifact` or `--config` instead of a positional model path, and publish port `8000` (or pass `--port 8080`):

```bash
docker build --tag ninfer:local .
docker run --rm --gpus '"device=0"' --publish 8000:8000 \
  --volume "$PWD/models:/models:ro" ninfer:local \
  ninfer-serve --artifact /models/qwen4_35b_a3b.ninfer --kv-quant fp8 --max-context 262144
```

## Configuration & CLI Migration (RTX 5090)

Old `examples/configs/rtx5090-*.toml` files and the root `ninfer.example.toml` schema are incompatible—the parser strictly rejects unknown keys. Start from a template in [examples/configs/rtx5090/](../examples/configs/README.md) and validate with `--dry-run` before loading weights:

```bash
cp examples/configs/rtx5090/qwen4-35b-a3b.toml serve.local.toml
# Edit [model].artifact (and [server].port = 8080 if existing clients expect 8080)
./build/rtx5090-release/apps/ninfer-serve --config serve.local.toml --dry-run
./build/rtx5090-release/apps/ninfer-serve --config serve.local.toml
```

### Key & Flag Mapping

| Previous (`archive/v1`) | Current Mainline (TOML / CLI) | Notes |
|---|---|---|
| Positional `<model.ninfer>` / `[model].path` | `[model].artifact` / `--artifact` | **`--model` now sets the served model ID**, not the file path |
| `[server].model_id` | `[model].model_id` / `--model` | Defaults to the artifact filename stem |
| `[model].ngram_table` / `--ngram-table` | `[model].ngram_artifact` / `--ngram-artifact` | Companion Q8/BF16 n-gram override |
| `[engine].ple_placement` / `--ple-placement` | `[model].ngram_placement` / `--ngram-placement` | `auto \| device \| host \| disk` |
| `[engine].kv_dtype` (default `bf16`) | `[model].kv_quant` / `--kv-quant` | Now defaults to `fp8` |
| `[model].vision` (default `false`) | `[model].vision` / `--vision <0\|1>` | Now defaults to `true` when bundled; set `false` for text-only |
| `[engine].max_concurrency` | `[engine].max_batch` / `--max-batch` | Active decode batch ceiling |
| `[engine].cuda_graph` | `[engine].graph` / `--graph <0\|1>` | CUDA Graph decode and verify |
| `[context_cache].prefix_reuse` | `[engine].prefix_cache` / `--prefix-cache` | Radix prefix cache |
| `[engine].memory_headroom`, `context_capacity` | `[memory].device_headroom`, `kv_cache_budget` | `"auto"` applies 256 MiB (Linux) / 2 GiB (WSL2) |
| `[vision].memory_budget` | `[memory].vision_memory_budget` | Per-rank vision output pool |
| `[context_cache].host_capacity` | `[memory].host_cache_budget` | Now `0` (off) by default; set `"auto"` or `"8GiB"` to enable |
| `[speculative].backend = "dflash2"` | `[model].speculative = "dflash"` | Auto-dispatches DFlash1 or causal DFlash2 from artifact metadata |
| `[speculative].proposal_head` (`full` / `optimized`) | `[model].proposal_head` (`main` / `dedicated`) | Defaults to `dedicated` |
| `[speculative].length_policy` | `[engine].spec_adaptive` | Boolean (`true` / `false`) |
| `NINFER_VRAM_BUDGET_MIB` (CPU expert offload) | `[memory].expert_cache` + `[model].moe_backend` | Set `expert_cache = "auto"` (or size) and `moe_backend = "local_offload"`; optional `[memory].device_memory_budget` sets a hard VRAM ceiling |
| `[logging].level`, `stats_interval` | `[observability].log_level`, `status_interval` | `status_interval` is now integer seconds (e.g. `10`) |
| `[server].port = 8080`, `host = "127.0.0.1"` | `[server].port = 8000` (CLI `--host` defaults to `0.0.0.0`) | Example configs still bind `127.0.0.1`; set `port = 8080` to preserve old client URLs |

Removed sections (`[cli]`, `[generation]`, `[generation.sampling]`, `[media]`, `[server.responses]`) are no longer read from `serve.toml`; pass per-request sampling and generation parameters in the HTTP request body. See [configuration.md](configuration.md) for the complete schema.

## HTTP Serving, Auth & Monitoring

- **Generation and stored responses.** Use `/v1/chat/completions`, `/v1/completions`, `/v1/responses` or `/v1/messages`. Token counting uses `/v1/responses/input_tokens` and `/v1/messages/count_tokens`. List models at `/v1/models`. Stored Responses and `previous_response_id` remain local to the process that handled the request.
- **Authentication and CORS.** Configure TLS, authentication and CORS at the edge. The server no longer accepts `[server].api_key` or `[server].cors`.
- **Monitoring.** The rebuilt [v2 observability dashboard](../dashboard/README.md) under `dashboard/` supports both `ninfer-serve` and `ninfer-router`. Point liveness and readiness probes at `/health` and `/ready`. Scrape `/metrics` for Prometheus. Use `/obs/info` for inventory and `/obs/snapshot` for live counters, memory pressure and engine or cluster details. Both services expose `/obs/requests`, `/obs/events` (SSE) and `/obs/events/recent` (JSON). The router forwards worker queries under `/obs/workers/{id}/`. Update clients to read the build `version` and tolerate additional fields.
- **Request metrics.** Send `X-NInfer-Metrics: 1` to either service. Read flat token and scheduling counters from `ninfer_metrics` and durations from `ninfer_metrics.timings_ms`. See the [deployment guide](deployment.md#3-http-api--operational-control-plane) for streaming locations and timing controls.
