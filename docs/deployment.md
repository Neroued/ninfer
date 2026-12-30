# Build, Deployment & Operations Guide

NInfer builds into standalone C++ native binaries from one CMake tree with zero runtime framework dependencies and zero network downloads during configuration (all C++ protocol, parsing, and utility libraries are vendored under `third_party/`). The same binary set deploys cleanly from single-GPU workstations to multi-node SSH or container-orchestrated domains and disaggregated Prefill/Decode (P/D) clusters behind pure-CPU `ninfer-router`.

This guide covers build prerequisites, CMake presets, and Docker images; launch topologies, network ports, and host checks; the complete HTTP inference, observability, and admin control plane; and Prometheus monitoring and three-tier benchmarking workflows. For full TOML schemas and environment variables see [configuration.md](configuration.md); for ready-to-edit config templates see [../examples/configs/README.md](../examples/configs/README.md); for container format and offline quantization see [artifact-format.md](artifact-format.md) and [weight-conversion.md](weight-conversion.md); and for distributed and router internals see [architecture/distributed-and-pd.md](architecture/distributed-and-pd.md) and [architecture/serving-and-router.md](architecture/serving-and-router.md).

---

## 1. Build Prerequisites, CMake Presets & Container Images

### Native Build Requirements
- **Core Toolchain (All Targets)**: Linux, CMake `>= 3.25`, Ninja, C++20/C11 compiler, `pkg-config`, `hwloc >= 2.5`, optional `liburing >= 2.5` (enables async disk I/O), `libjpeg`, `libpng`, `libcurl >= 7.85`, and `FFmpeg` development libraries (`libavformat`, `libavcodec`, `libavutil`, `libswscale`). Pass `-DNINFER_BUILD_ROUTER_ONLY=ON` with `NINFER_TARGET=cpu-only` to build `ninfer-router` without media/FFmpeg dependencies.
- **GPU Targets**: Target GPU toolkit (e.g., CUDA Toolkit for `rtx5090` / `spark`), `libibverbs-dev` (for RoCE collectives and P/D RDMA), and `libnccl-dev` (for NCCL collective support). Target plugins under `cmake/targets/*.cmake` automatically set `CMAKE_CUDA_ARCHITECTURES` and validate host CPU architecture (`x86_64` for `rtx5090`, `aarch64` for `spark`).

### CMake Presets & Produced Binaries ([CMakePresets.json](../CMakePresets.json))
- **Presets**: `cpu-only-{debug,release,asan,tsan}` (`NINFER_TARGET=cpu-only`), `rtx5090-{debug,release}` (`sm_120a`), and `spark-{debug,release}` (`sm_121a`). GPU presets enable `NINFER_WARNINGS_AS_ERRORS=ON`; enable microbenchmarks with `-DNINFER_BUILD_BENCH=ON` and disable tests with `-DNINFER_BUILD_TESTS=OFF`.
- **Binaries**: `cpu-only` builds `ninfer-router` (pure CPU, dynamically linking only `libhwloc`) and `ninfer-worker`. GPU targets build all four executables: `ninfer-serve`, `ninfer-worker`, `ninfer-bench`, and `ninfer-router`.

```bash
# Configure, build, and verify CPU tests or a GPU target preset
cmake --preset rtx5090-release
cmake --build --preset rtx5090-release --parallel
ctest --preset cpu-only-release --output-on-failure
```

### Multi-Stage Container Images ([Dockerfile](../Dockerfile))
```bash
# GPU runtime image containing ninfer-serve, ninfer-worker, ninfer-bench, ninfer-router
docker build -t ninfer:rtx5090 --build-arg NINFER_TARGET=rtx5090 .
docker build -t ninfer:spark   --build-arg NINFER_TARGET=spark .

# Minimal pure-CPU cluster router image (zero CUDA toolchain or runtime dependency)
docker build --target router -t ninfer-router:latest .
```

---

## 2. Launch Topologies & Network Port Matrix

Always validate new configurations with `--dry-run` before allocating GPUs (see [configuration.md](configuration.md) and [../examples/configs/README.md](../examples/configs/README.md)).

```mermaid
flowchart LR
    CLI["Clients\n(OpenAI / Anthropic HTTP + SSE)"]
    RTR["ninfer-router\n:8080 (Active / Standby HA)"]
    P["ninfer-serve (Prefill Pool)\n:8000 HTTP + Upgrade: ninfer-mux"]
    D["ninfer-serve (Decode Pool)\n:8000 HTTP + Upgrade: ninfer-mux"]
    NP["ninfer-worker --mode node-proxy\n:29501 Control Mux -> Local SHM"]
    RW["ninfer-worker --mode rank-worker\n(Per Local Non-Zero GPU Rank)"]

    CLI --> RTR
    RTR -- "12B MuxPool (:8000)" --> P
    RTR -- "12B MuxPool (:8000)" --> D
    P -. "Pull-Only P/D Transfer (IPC / RDMA / TCP)" .-> D
    D -- "Bootstrap :29500 & Mux :29501" --> NP --> RW
```

- **1. Single-Node (`launcher = "local"`)**: Copy a template from `examples/configs/` (e.g., `rtx5090/` or `spark/`), verify with `--dry-run`, and start `ninfer-serve --config serve.local.toml`. For multi-GPU single-node topologies (`world > 1`), Rank 0 spawns sibling `ninfer-worker --mode rank-worker` processes automatically over shared memory (`ShmControlBus`).
- **2. Multi-Node SSH (`launcher = "ssh"`)**: Ensure passwordless SSH from the Leader (Node 0) to every remote host in `[[nodes]]` and consistent binary/artifact paths (or per-node overrides). Running `ninfer-serve --config serve.local.toml` on Node 0 starts remote `ninfer-worker --mode node-proxy` daemons over SSH with each node's `effective_env()`, waits for bootstrap registration, and brings up all ranks atomically.
- **3. External Orchestrator (`launcher = "external"`, e.g., Kubernetes / Slurm / systemd)**: Start the Leader on Node 0 with `launcher = "external"` and `expected_nodes = N` (or explicit `[[nodes]]`), and symmetrically start one proxy per worker node `k = 1..N-1`:
  ```bash
  # Leader (Node 0)
  ninfer-serve --config serve.toml --launcher external --expected-nodes 2 \
    --bootstrap-host 198.51.100.50 --bootstrap-port 29500

  # Worker Node k (dynamic rank & spec rendezvous via Leader Bootstrap)
  ninfer-worker --mode node-proxy --node-id 1 --bind 0.0.0.0 --port 29501 \
    --bootstrap-host 198.51.100.50 --bootstrap-port 29500
  ```
- **4. Multi-Instance HA & Disaggregated P/D Cluster**: Start independent `ninfer-serve` instances (`role = "unified"`, or dedicated `"prefill"` and `"decode"` pools), then front them with one or more `ninfer-router` processes (using `--standby` on passive replicas and `POST /admin/promote` for failover):
  ```bash
  ninfer-router --config examples/configs/router/pd-disaggregated.toml
  ```

### Network Ports & Host Checks

| Port / Fabric | Default | Owner | Purpose |
|---|---|---|---|
| HTTP / Mux | `8000/tcp` | `ninfer-serve` | External OpenAI/Anthropic HTTP + SSE and same-port `Upgrade: ninfer-mux` from `ninfer-router`. |
| Router HTTP | `8080/tcp` | `ninfer-router` | External HTTP + SSE cluster gateway and admin/metrics plane. |
| Bootstrap | `29500/tcp` | Leader (`ninfer-serve` / `ninfer-bench`) | Multi-node proxy registration, topology digest check, `WorkerRuntimeSpec` fetch, and endpoint exchange. |
| Control Mux | `29501/tcp` | `ninfer-worker --mode node-proxy` | Persistent Leader-to-NodeProxy binary control channel (`/internal/mux`). |
| Data / Media | Ephemeral TCP & RDMA/RoCE | Distributed & P/D instances | Cross-node vision media transfer (`dp > 1`), P/D TCP data plane (`data_bind_host` / `advertised_host`), and RoCE v2 QPs. |

- **Host Preflight**: For RDMA/RoCE, raise locked-memory limits (`ulimit -l unlimited`) and ensure consistent GID/HCA configuration (`NINFER_RDMA_HCAS`, `NINFER_ROCE_GID_INDEX`). At boot, `ninfer-serve` inspects PCIe/IOMMU state and logs a warning if the kernel runs translated IOMMU without `iommu=pt`—do not disable upstream PCIe ACS on such hosts.

---

## 3. HTTP API & Operational Control Plane

All inference endpoints accept W3C `traceparent` headers (propagated across mux and P/D workers) and return `x-request-id` (OpenAI routes) or `request-id` (Anthropic routes).

Both `ninfer-serve` and `ninfer-router` accept `X-NInfer-Metrics: 1` for all four generation APIs. Set `[observability].always_return_metrics = true` on the HTTP entry point to enable it by default. Non-streaming replies include a top-level `ninfer_metrics` object. Streaming clients should read the final record from the following events.

| API | SSE location of `ninfer_metrics` |
|---|---|
| Chat Completions | Usage chunk with empty `choices` before `[DONE]` |
| Completions | Finish chunk, or the separate usage chunk when `stream_options.include_usage` is true |
| Responses | `response.ninfer_metrics` in the terminal response event |
| Messages | Top-level field alongside `delta` and `usage` in `message_delta`, before `message_stop` |

The record uses the same fields as `/obs/requests`. Read execution counters such as `computed_prefill_tokens`, `committed_decode_tokens` and `decode_rounds` directly from the record. Stage durations are in `timings_ms`. The router reports `route_mode` (`direct` or `pd`), `prefill_instance_id` and `decode_instance_id`. For P/D requests it combines both execution stages and measures `timings_ms.pd_transfer` through receipt of the import acknowledgement.

| Endpoint | `ninfer-serve` | `ninfer-router` | Purpose & Key Semantics |
|---|---|---|---|
| `POST /v1/chat/completions`, `/v1/completions` | Yes | Yes | OpenAI-compatible streaming (SSE) and non-streaming generation. |
| `POST /v1/responses`, `/v1/responses/input_tokens` | Yes | Yes | OpenAI Responses API generation and exact token counting (`previous_response_id` uses process-local `InMemoryResponseStore`, not shared across HA routers). |
| `GET`/`DELETE /v1/responses/{id}`, `GET .../input_items` | Yes | Yes | Stored response retrieval, deletion, and paginated input-item inspection. |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Yes | Yes | Anthropic Messages API generation and exact token counting. |
| `GET /v1/models` | Yes | Yes | Model listing, aggregated from connected workers on the router. |
| `GET /health` | Yes | Yes | Liveness. Returns `200` normally. Serve returns `503` on a fatal engine error. |
| `GET /ready` | Yes | Yes | Readiness. Returns `503` during drain, on engine failure, or when the router is on standby or lacks a viable route. |
| `GET /metrics` | Yes | Yes | Prometheus text exposition (`text/plain; version=0.0.4`). |
| `GET /obs/info` | Yes | Yes | Build `version`, model, topology and startup inventory. Serve includes `ranks[]` and capacity. Router lists models and worker summaries from Mux handshakes. |
| `GET /obs/snapshot` | Yes | Yes | Current state, cumulative counters and `window_10s` rates. `detail=full` is the default. `detail=compact` omits Serve batch and shard arrays or the router’s `pd_bandwidth_matrix`. |
| `GET /obs/requests` | Yes | Yes | Metadata in `active` and `recent`. Filter by `state` (`all`, `active`, `recent`, `failed`) and `ingress` (`direct`, `mux_unified`, `mux_prefill`, `mux_decode`, `router`). `limit` applies to each list. |
| `GET /obs/events` | Yes | Yes | Operational SSE. Resume with `Last-Event-ID` or request `replay=N`. Add `heartbeat_ms=1000` for periodic compact `snapshot` events (minimum 500 ms). With zero or omitted `heartbeat_ms`, only keepalive comments are sent during quiet periods (every 15 seconds by default). |
| `GET /obs/events/recent` | Yes | Yes | JSON event history with `limit` and exclusive `since_seq` filters. Use the response’s `latest_seq` as the next cursor. |
| `GET /obs/workers/{id}/info` | No | Yes | Full worker inventory, including all ranks. |
| `GET /obs/workers/{id}/snapshot` | No | Yes | Serve snapshot for one worker, including step timing, context, graph and EPLB statistics. Supports `detail`. |
| `GET /obs/workers/{id}/requests` | No | Yes | Worker request ledger with the same query filters. |
| `GET /obs/workers/{id}/events/recent` | No | Yes | Worker event history with the same query filters. |
| `POST /admin/step-timing` | Yes | No | Send `{"enabled":true}` or `{"enabled":false}` to control host and device step timing at runtime. |
| `POST /admin/workers/{id}/step-timing` | No | Yes | Forward the same JSON to the worker over its persistent Mux connection. |
| `POST /admin/drain` | Yes | Yes | Marks instance draining (`/ready -> 503`), rejects new ingress, and broadcasts drain over mux on `ninfer-serve`. |
| `POST /admin/refit` | Yes | No | Queues weight-epoch refit (optional JSON body `{"epoch": N}`). |
| `POST /admin/promote`, `POST /admin/demote` | No | Yes | Switches `ninfer-router` HA role between `active` and `standby` without dropping worker mux links. |

Use the string `instance_id` from `/obs/info` in worker URLs. An unknown worker returns `404`, and a known offline worker returns `503`. Check `instance.step_timing_enabled` and the `step_timing_toggled` event on that worker after a change. The timing window starts fresh when the setting changes.

- **Graceful Shutdown**: Sending `SIGTERM` or `SIGINT` initiates drain, waits up to `5 s` for inflight requests to finish, emits a structured shutdown summary (plus graph hit/miss and EPLB counters on `ninfer-serve`), and tears down worker processes cleanly.

---

## 4. Monitoring & Benchmarking Workflows

### Web Dashboard

Run the [Web Dashboard](../dashboard/README.md) as a standalone Node.js service or Docker container, independent of the CMake build. One dashboard can monitor multiple `ninfer-serve` and `ninfer-router` targets, inspect individual workers on demand, and store history in SQLite.

### Prometheus metrics

Both services expose `ninfer_up`, `ninfer_draining`, active and queued requests, and `ninfer_requests_total` split by terminal `outcome`. Serve also separates HTTP and Mux traffic by `ingress`. The latency histograms `ninfer_request_ttft_seconds`, `ninfer_request_tpot_seconds`, `ninfer_request_e2e_seconds`, `ninfer_request_queue_seconds` and `ninfer_pd_transfer_seconds` use separate bucket boundaries.

- Serve reports computed and reused prompt tokens, `ninfer_decode_tokens_committed_total`, `ninfer_decode_steps_total`, `ninfer_decode_row_rounds_total`, speculative drafts, graph hits, host cache activity, P/D transfers and EPLB plans. Compare `ninfer_context_device_pressure_ratio` with `ninfer_context_device_occupancy_ratio` to distinguish non-reclaimable pressure from live allocations.
- Router reports route evaluations by mode (`ninfer_router_routes_total`), rejections, retries, failovers and prefix hits. Worker series use `instance`, `role` and `model`. Health and drain state are values of `ninfer_worker_up` and `ninfer_worker_draining`. Other gauges cover active requests, export leases, KV pressure, decode step time and Mux round-trip time.

### Benchmark layers

See [measurement methodology](performance/methodology.md) and the [CLI and calibration reference](../tools/bench/README.md).

1. **L1 microbenchmarks** in `bench/ops/` and `bench/comm/` use `-DNINFER_BUILD_BENCH=ON` for kernel and collective timing.
2. **L2 direct engine runs** use `ninfer-bench --config serve.toml` to run `EngineRuntime` without HTTP. Control the sweep with `--prompt-tokens`, `--decode-tokens`, `--batch` and `--prefix-hit-ratio`. Use `--step-timing`, `--profile-measured`, `--json-out` and `--csv-out` for diagnostics and reports.
3. **L3 serving runs** use `python3 -m tools.bench.serve` with `--track workstation` (managed or `--url`) or `--track sla` (`--url`). Both tracks read `/obs/info`, sample `/obs/snapshot` around drained waves and request SSE metrics. With a router, use `--model <id>` to select a model when several are available. The harness queries worker details through the router.
