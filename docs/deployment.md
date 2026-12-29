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

All inference endpoints accept W3C `traceparent` headers (propagated across mux and P/D workers) and return `x-request-id` (OpenAI routes) or `request-id` (Anthropic routes). Passing `X-NInfer-Metrics: 1` (or setting `[observability].always_return_metrics = true`) attaches per-request `ninfer_metrics` on `ninfer-serve`.

| Endpoint | `ninfer-serve` | `ninfer-router` | Purpose & Key Semantics |
|---|---|---|---|
| `POST /v1/chat/completions`, `/v1/completions` | Yes | Yes | OpenAI-compatible streaming (SSE) and non-streaming generation. |
| `POST /v1/responses`, `/v1/responses/input_tokens` | Yes | Yes | OpenAI Responses API generation and exact token counting (`previous_response_id` uses process-local `InMemoryResponseStore`, not shared across HA routers). |
| `GET`/`DELETE /v1/responses/{id}`, `GET .../input_items` | Yes | Yes | Stored response retrieval, deletion, and paginated input-item inspection. |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Yes | Yes | Anthropic Messages API generation and exact token counting. |
| `GET /health` | Yes | Yes | Liveness probe: `200 {"status":"ok"}` (`503` if engine fatal error on `ninfer-serve`). |
| `GET /ready` | Yes | Yes | Readiness probe: `200` when healthy and active; `503` when draining, Standby, or lacking ready workers. |
| `GET /v1/models` | Yes | Yes | OpenAI model listing (auto-aggregated from connected workers on `ninfer-router`). |
| `GET /v1/system/info` | Yes | No | Full JSON `BootReport` (device, memory zones, KV token capacity, warmup timings, PD config). |
| `GET /metrics` | Yes | Yes | Prometheus text exposition (`text/plain; version=0.0.4`). |
| `GET /stats` | Yes | Yes | Structured JSON telemetry (10 s rolling throughput, memory/KV, step buckets, host cache, PD, and runtime EPLB counters on `ninfer-serve`; HA role & worker list on `ninfer-router`). |
| `POST /admin/drain` | Yes | Yes | Marks instance draining (`/ready -> 503`), rejects new ingress, and broadcasts drain over mux on `ninfer-serve`. |
| `POST /admin/refit` | Yes | No | Queues weight-epoch refit (optional JSON body `{"epoch": N}`). |
| `POST /admin/promote`, `POST /admin/demote` | No | Yes | Switches `ninfer-router` HA role between `active` and `standby` without dropping worker mux links. |

- **Graceful Shutdown**: Sending `SIGTERM` or `SIGINT` initiates drain, waits up to `5 s` for inflight requests to finish, emits a structured shutdown summary (plus graph hit/miss and EPLB counters on `ninfer-serve`), and tears down worker processes cleanly.

---

## 4. Monitoring & Benchmarking Workflows

- **Prometheus Metric Families (`GET /metrics`)**: Exposes request states (`ninfer_requests_*`, `ninfer_queued_prefill_tokens`), unified context store utilization (`ninfer_kv_device_{used,usable}_bytes`), token and decode round counters (`ninfer_prompt_tokens_{computed,reused}_total`, `ninfer_committed_decode_tokens_total`, `ninfer_decode_rounds_total`), speculative acceptance (`ninfer_speculative_drafts_{proposed,accepted}_total`), host-tier activity (`ninfer_host_{demotions,promotions}_completed_total`), P/D transfer health (`ninfer_pd_*`), latency histograms (`ninfer_{ttft,tpot,e2e_request_latency}_seconds`), and per-worker router gauges (`ninfer_instance_kv_utilization`).
- **Three-Tier Benchmarking** (methodology in [performance/methodology.md](performance/methodology.md); CLI & calibration reference in [../tools/bench/README.md](../tools/bench/README.md)):
  1. **L1 Microbenchmarks (`bench/ops/`, `bench/comm/`)**: Build with `-DNINFER_BUILD_BENCH=ON` for isolated kernel roofline, linear cost calibration, and collective latency sweeps.
  2. **L2 Direct Engine Harness (`ninfer-bench`)**: Reuses any `serve.toml` (`--config`) directly against `EngineRuntime` without HTTP overhead, supporting `--prompt-tokens`, `--decode-tokens`, `--batch`, `--prefix-hit-ratio`, `--step-timing`, `--json-out` / `--csv-out`, and `--profile-measured` (gating `profiler_start`/`profiler_stop` + NVTX around one steady point).
  3. **L3 Native End-to-End Serving Suite (`python3 -m tools.bench.serve`)**: Pure Python standard-library dual-track harness supporting `--track workstation` (`context`, `agentic`, `step`, `saturation`, in managed `--serve-bin` + `--artifact` or `--url` mode) and `--track sla` (`sla_prefill`, `sla_decode`, `sla_drift` over `--url`; pass `--model <id>` when targeting `ninfer-router` since routers do not expose `/v1/system/info`), with automatic pure-stdlib SVG chart generation.
