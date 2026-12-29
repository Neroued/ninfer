# Configuration Reference

NInfer configures single-GPU servers, multi-node coupled domains, disaggregated Prefill/Decode (P/D) pools, direct engine benchmarks, and pure-CPU cluster routers through strict, schema-validated TOML files paired with deterministic CLI overrides. Unknown keys, type mismatches, and conflicting policies fail fast before GPU memory allocation.

This reference covers configuration precedence, TOML primitives, and `--dry-run` validation; the unified `serve.toml` schema shared by `ninfer-serve` and `ninfer-bench`; cross-section auto-resolution and coupling invariants; `ninfer-router` and `ninfer-worker` configuration; and runtime environment variables. Starting-point templates live in [../examples/configs/README.md](../examples/configs/README.md), operational launch workflows live in [deployment.md](deployment.md), and architectural plane contracts live in [architecture/context-storage.md](architecture/context-storage.md), [architecture/engine-and-scheduling.md](architecture/engine-and-scheduling.md), [architecture/distributed-and-pd.md](architecture/distributed-and-pd.md), [architecture/serving-and-router.md](architecture/serving-and-router.md), and [architecture/eplb.md](architecture/eplb.md).

---

## 1. Precedence, TOML Primitives & `--dry-run` Validation

```mermaid
flowchart LR
    L1["Layer 1: --config serve.toml\n(+ optional single-level topology_file)"]
    L2["Layer 2: --deployment topology.toml\n(Cluster / Nodes + optional [parallel])"]
    L3["Layer 3: Explicit CLI Flags\n(Always Highest Precedence)"]
    VAL["Strict Validation & Resolution\nConfigNode + normalize_model_parallel_config\n+ resolve_launch_topology + MemoryPolicyConfig"]
    DRY["--dry-run\nPrint Effective Summary & Exit 0\n(Zero GPU Alloc / Zero Sockets)"]
    BOOT["Production Boot\nFabric Probe -> Load -> Warmup -> Serve"]

    L1 --> L2 --> L3 --> VAL
    VAL --> DRY
    VAL --> BOOT
```

- **Three-Layer Precedence**: For `ninfer-serve` and `ninfer-bench`, Layer 1 (`--config`) loads first, optional Layer 2 (`--deployment`, via `apply_deployment_toml`) overlays cluster, bootstrap, communication, and node entries, and Layer 3 (explicit CLI flags) always wins. If a standalone `deployment.toml` omits `[parallel]` (acting as a pure host inventory), Layer 1's `[parallel]` section is preserved; if it declares `[parallel]`, it overrides Layer 1. `ninfer-bench` consumes the same `serve.toml` and `deployment.toml` files, defaulting `vision` to off and explicitly disabling `[pd]` so production configs can be benchmarked directly.
- **Strict Closed-World Schema**: Every TOML table validates keys through `ConfigNode::reject_unknown_keys` and typed accessors, throwing `ConfigError` with the full dotted key path on unknown keys, type errors, negative unsigned counts, or integer overflow. Missing values on CLI flags (including trailing `--config` or `--deployment`) fail immediately.
- **Environment Expansion & Binary Byte Sizes**: Every TOML string, string array element, and string map value expands `${VAR}` (throwing `ConfigError` when unset or empty) and `${VAR:-default}` (falling back when unset or empty). Byte-size keys accept raw non-negative byte integers, `"auto"` (resolving to `0` or the platform profile sentinel), or integer strings with case-insensitive binary suffixes `B`, `K`/`KB`/`KiB`, `M`/`MB`/`MiB`, `G`/`GB`/`GiB`, and `T`/`TB`/`TiB` (all powers of `1024`). This grammar applies uniformly across `[memory]`, `[frontend].grammar_cache_size`, `[eplb].step_chunk_bytes`, and their matching CLI flags.
- **Zero-GPU `--dry-run` Preflight**: Passing `--dry-run` to `ninfer-serve` or `ninfer-router` resolves all three layers, normalizes model-specific parallel constraints when the local artifact exists (logging a warning and continuing if the artifact resides on a remote host), validates `ExecutionTopology`, `MemoryPolicyConfig`, and frontend family registration, prints the effective summary, and exits `0` without touching GPU memory or listening ports.

---

## 2. Unified `serve.toml` Schema (`ninfer-serve` & `ninfer-bench`)

Concise single-node configs may also specify flat top-level keys (`artifact`, `ngram_artifact`, `model_id`, `instance_id`, `numeric_instance_id`, `role`, `family`, `frontend_threads`, `comm_backend`, `log_level`, `log_format`, `topology_file`); explicit section tables override matching flat keys. Most TOML keys map 1:1 to kebab-case CLI flags (run `--help` for the complete flag list).

```toml
topology_file = "cluster-hosts.toml"         # Optional single-level include (nested includes rejected)

[server]
host = "0.0.0.0"
port = 8000
role = "unified"                             # unified | prefill | decode

[model]
artifact = "${MODEL_DIR}/model.ninfer"
kv_quant = "fp8"                             # fp8 | bf16 | int8 | nvfp4 | k8v4
speculative = "none"                         # none | mtp | dflash | dspark

[memory]
device_headroom = "auto"                     # Platform profile (256MiB Linux / 2GiB WSL2 / UMA 0)
host_cache_budget = "${HOST_KV:-0}"          # 0 = off | "auto" | >= 4MiB (discrete GPUs only)

[parallel]
tp = 2                                       # vocab_tp=0 -> tp; etp=0 -> auto
```

| Section | Core Keys & Defaults | Role |
|---|---|---|
| `[server]` | `host` (`"0.0.0.0"`), `port` (`8000`), `io_threads` (`2`), `frontend_threads` (`clamp(cores/2, 4, 16)`, `>= 1`), `role` (`"unified"` \| `"prefill"` \| `"decode"`), `instance_id` (`"serve-0"`, auto `<role>-<port>` on non-default role/port), `numeric_instance_id` (auto), `family`, `log_level` | HTTP/Mux endpoint identity, I/O and frontend worker pools, and serving role. |
| `[model]` | `artifact` (required unless set on node 0 / CLI), `ngram_artifact`, `ngram_placement` (`"auto"` \| `"device"` \| `"host"` \| `"disk"`), `model_id` (artifact stem), `device` (`0`), `kv_quant` (`"fp8"` \| `"bf16"` \| `"int8"` \| `"nvfp4"` \| `"k8v4"`), `index_cache_quant` (`"auto"` \| `"bf16"` \| `"fp8"`), `linear_state_dtype` (`"fp32"` \| `"bf16"`), `speculative` (`"none"` \| `"mtp"` \| `"dflash"` \| `"dspark"`), `draft_tokens` (`0` = mode default), `proposal_head` (`"dedicated"` \| `"main"`), `vision` (`true`), `comm_backend` (`"auto"`), `moe_backend` (`"auto"` \| `"local_resident"` \| `"local_offload"` \| `"ep_varlen_a2a"` \| `"ep_dense_agrs"`), `moe_decode_backend` / `moe_prefill_backend` (`"inherit"`), `ep_wire` (`"bf16"` \| `"fp8"`) | Model artifact binding, KV/state precision, speculative mode (DFlash1 vs. DFlash2 auto-dispatched from artifact; `dspark` for DeepSeek-V4.1), multimodal toggle, and collective/MoE backend policies. |
| `[memory]` | `device_headroom` (`"auto"`, `0` disables), `host_headroom` (`"auto"`, `0` disables), `device_memory_budget` (`0` = unbounded), `kv_cache_budget` (`0` = fill Zone 3), `min_kv_tokens` (`0`), `host_cache_budget` (`0` = off, `"auto"`, or `>= 4 MiB`), `expert_cache` (`0` = off, `"auto"`, or size), `vision_memory_budget` (`0` = auto), `media_cache` (`"auto"` = `512 MiB` discrete, `0` unified/text-only) | Orthogonal physical memory budgets across Zones 1–3 (`StartupMemoryPlanner`); legacy utilization-fraction flags are intentionally rejected. |
| `[engine]` | `max_batch` (`64`), `max_context` (`"auto"`), `prefill_chunk` (`1024`), `min_pp_chunk` (`512`, `0` = fixed), `budget_policy` (`"fixed"` \| `"wave-adaptive"` \| `"itl-slo"`), `itl_prefill_chunk_cap` (`1024`), `prefill_decode_credit_tokens` (`1024`, `0` = fixed cadence), `max_prefill_decode_credit_steps` (`4`), `max_prefill_wait_steps` (`1`), `max_consecutive_prefill_steps` (`4`), `graph` (`true`), `warmup` (`true`), `prefix_cache` (`true`), `overlap` (`true`), `batch_shape` (`"graph-bucket"` \| `"mixed-packed"`), `spec_adaptive` (`true`), `spec_min_expand` (`0.45`), `spec_max_shrink` (`0.20`) | Continuous-batching scheduler cadence, execution graphs, startup warmup, prefix radix cache, decode overlap, and adaptive speculative length bounds. |
| `[frontend]` | `family`, `default_chat_template_kwargs` (JSON string), `tool_strict_level` (`"auto"` \| `"function"` \| `"parameter"`), `grammar_cache_size` (`"256MiB"`, `0` = off), `grammar_compiler_threads` (`0` = `clamp(cores/2, 2, 8)`) | Family frontend override, default template kwargs, tool-call grammar strictness, and constrained-decoding compiler pool. |
| `[observability]` | See [Observability settings](#observability-settings) for defaults and CLI flags. | Logs, heartbeat, request history, response metrics and engine timing. |
| `[parallel]` | `dp`, `pp`, `pcp`, `tp`, `dcp`, `sp`, `ep`, `etp` (`0` = auto), `vocab_tp` (`0` = auto → `tp`), `ranks_per_node`, `ranks_per_clique`, and mutually exclusive `stage_layers` (`["0:22", ...]`) or `stage_layer_counts` (`[22, ...]`) | Two-tier nine-axis parallelism grid and optional explicit pipeline stage partitioning. |
| `[eplb]` | `mode` (`"off"` \| `"auto"` \| `"on"`), `pool_mode` (`"auto"` \| `"unified"` \| `"prefill"` \| `"decode"`), `extra_slots_per_rank` (`"auto"` → `2`, `0` = swaps only), `slow_window_steps` (`128`), `fast_window_steps` (`64`), `window_token_budget` (`65536`, `0` = steps only), `step_chunk_bytes` (`0`/`"auto"` or byte size), `max_moves_per_layer` (`0` = auto), `roi_factor` (`0.0` = auto), `calib_cache_dir` (empty → `~/.cache/ninfer/eplb_calib`), `enable_calibration` (`true`) | Dynamic expert-parallel load balancing observation windows, replica slots, migration pacing, and calibration cache. |
| `[pd]` | `enabled` (`true` when `[pd]` is present), `handoff_mode` (`"full-state"` \| `"encoder-bridge"`, CLI `--pd-handoff-mode`; `encoder-bridge` requires `role = "prefill"` or `"decode"`), `transfer_backends` (`["auto"]`), `intra_node_backends`, `inter_node_backends`, `data_bind_host`, `advertised_host`, `rdma_hcas`, `rdma_gid_index` (`-1` = auto), `rdma_qps_per_rail` (`2`), `staging_ring_mb` (`0` = auto), `staging_chunk_kb` (`2048`), `max_concurrent_staged_lanes` (`0` = auto), `transfer_timeout_ms` (`30000`), `disconnect_deadline_ms` (`3000`), plus RDMA/IPC queue controls (`rdma_traffic_class`, `rdma_sl`, `rdma_ctrl_srq_slots`, `rdma_shared_cq_entries`, `rdma_max_inflight_per_peer`, `max_inflight_ipc_transfers`) | Disaggregated KV/state handoff mode, transfer backend selection, RDMA/TCP addressing, staging ring sizing, and inflight credit limits. |
| `[cluster]` | `launcher` (`"local"` \| `"ssh"` \| `"external"`, default `"ssh"` in deployment files), `master_host` (`"127.0.0.1"`), `bootstrap_bind_host` (`"0.0.0.0"`), `bootstrap_port` (`29500`), `control_port` / `control_mux_port` (`29501`), `connect_timeout_ms` / `bootstrap_timeout_ms` (`120000`), `shutdown_timeout_ms` (`3000`), `expected_nodes` (`0`), `worker_binary`, `comm_backend` | Multi-node bootstrap rendezvous, remote launcher mode, timeouts, and cluster-level collective backend fallback. |
| `[node_defaults]` & `[[nodes]]` | `node_id`, `domain_id`, `clique_id`, `host`, `data_ip`, `control_port`, `ssh_user`, `ssh_port`, `ssh_options`, `artifact`, `ngram_artifact`, `worker_binary`, `rdma_hcas`, `nccl_socket_ifname`, `env`, `devices` or `gpus`, `numa_nodes`, `local` | Inheritable defaults (`[node_defaults]`) and per-node GPU/NUMA mapping, path overrides, and process environments. |

### Observability settings

`ninfer-serve` and `ninfer-router` read the following keys from the top-level `[observability]` table. The table overrides root `log_level` and `log_format`. Explicit CLI flags take precedence.

| TOML key | Default | Serve CLI | Router CLI | Effect |
|---|---|---|---|---|
| `log_level` | `"info"` | `--log-level LEVEL` | `--log-level LEVEL` | Select `trace`, `debug`, `info`, `warn` or `error`. |
| `log_format` | `"pretty"` | `--log-format FORMAT` | `--log-format FORMAT` | Use `pretty` for terminal output or `json` for newline-delimited structured logs. |
| `status_interval` | `10` | `--status-interval N` | `--status-interval N` | Seconds between active-traffic heartbeats. Zero disables them. |
| `request_ledger_capacity` | `512` | `--request-ledger-capacity N` | `--request-ledger-capacity N` | Number of finished requests to retain. Zero keeps only active requests. |
| `log_requests` | `false` | `--log-requests 0\|1` | `--log-requests` | Emit per-request summaries at info level. |
| `always_return_metrics` | `false` | `--always-return-metrics 0\|1` | `--always-return-metrics` | Attach `ninfer_metrics` to generation responses without a request header. |
| `step_timing` | `false` | `--step-timing [0\|1\|true\|false]` | Unsupported | Enable host and device timing on the engine. A bare flag enables it. |

The router accepts `--log-requests` and `--always-return-metrics` as switches. Only engines collect step timings. Set `step_timing` on the serving worker at startup, or send `POST /admin/workers/{id}/step-timing` through the router at runtime. See the [HTTP control plane](deployment.md#3-http-api--operational-control-plane) for request bodies and response locations.

---

## 3. Auto-Resolution & Cross-Section Coupling Invariants

- **Parallel Defaults & Single-Node Locality**: Setting `vocab_tp = 0` (default) resolves to `tp` (`TP > 1` shards output heads automatically; pure `DP > 1` keeps `vocab_tp = 1` until `vocab_tp` is set explicitly). Setting `etp = 0` resolves to `tp / ep` when evenly divisible. For single-node multi-GPU launches without `[[nodes]]`, `--node-proxy`, or an explicit `ranks_per_node`, `resolve_launch_topology` keeps all ranks on node 0 (`IntraNodeHighSpeed`) rather than splitting across synthetic nodes.
- **Platform Memory Profiles (`DeviceMemoryProfile`)**: Setting `device_headroom = "auto"` and `host_headroom = "auto"` selects platform-aware defaults—native discrete Linux (`256 MiB` device / `4 GiB` host), WSL2 WDDM (`2 GiB` device / `4 GiB` host), and unified-memory SoC (`0` device headroom, `2 GiB` host headroom, `512 MiB` runtime init reserve, plus automatic page-table overhead accounting). Unified-memory systems reject any non-zero `host_cache_budget` (`"auto"` or explicit) at startup because host and device share one physical pool.
- **Serving Role Coupling**: Setting `role = "prefill"` or `"decode"` automatically activates `[pd]` with the corresponding `PdPoolRole` (`PrefillOnly` / `DecodeOnly`) and rejects a conflicting `[pd] enabled = false` unless explicitly overridden via CLI `--pd-enable`. Setting `role = "decode"` also forces `vision = false`, `vision_memory_budget = 0`, and `media_cache = 0` so decode workers dedicate full memory to KV/state capacity.
- **P/D Transport Probing vs. Strict GDR Enforcement**: Leaving `transfer_backends = ["auto"]` probes registered backends and skips unsupported arenas gracefully. Naming `"rdma_gdr"` explicitly in `transfer_backends`, `intra_node_backends`, or `inter_node_backends` enforces strict GPUDirect RDMA availability and fails startup on hosts without DMA-BUF/GDR support.
- **EPLB & MoE Offload Mutual Exclusion**: `[eplb]` (`mode = "auto"` or `"on"`) requires `ep > 1`, is mutually exclusive with `[memory].expert_cache` host offload, and inherits `pool_mode` from `[server].role` (`unified` / `prefill` / `decode`) when set to `"auto"`.
- **Node Inheritance & Environment Precedence**: Every `[[nodes]]` entry inherits `[node_defaults]` and `[cluster].worker_binary`; Node 0's per-node `artifact` and `ngram_artifact` override `[model]` locally. `NodeLaunchSpec::effective_env` expands `rdma_hcas` to `NINFER_RDMA_HCAS` and `nccl_socket_ifname` to `NCCL_SOCKET_IFNAME`, with explicit per-node `env` entries winning on key collision. `[cluster].comm_backend` applies only when `[model]` / root `comm_backend` remains `"auto"`.

---

## 4. `ninfer-router` & `ninfer-worker` Configuration

- **`ninfer-router`** reads `--config <router.toml>` overlaid by CLI flags and repeatable `--worker id=host:port[:role]` (supports IPv6 `[addr]:port[:role]` and rejects duplicate `instance_id`s). The router supports [observability settings](#observability-settings) alongside `[server]` (`host` default `"0.0.0.0"`, `port` default `8080`, `io_threads` default `2`), root orchestration parameters (`model_id` empty = auto-discover from worker `MuxHello`, `family` optional required frontend family, `frontend_threads` `2`, `mux_connections_per_peer` `2`, `upstream_timeout_ms` `0` = use phase timeouts `prefill_timeout_ms` `300000` / `import_timeout_ms` `60000` / `inter_token_timeout_ms` `30000`, `reconnect_base_ms` `500`, `reconnect_max_ms` `5000`, `standby` `false` / `--standby`, `log_level`, `log_format`), and `[[workers]]` (`instance_id` required, `host`, `port`, `role`, optional `model_id`, `incarnation_epoch`). Supports `--dry-run`.
- **`ninfer-worker` (Distributed Rank & Node-Proxy Daemon)**:
  - `--mode rank-worker`: Spawned per non-zero local rank with an inherited shared-memory socket FD (`NINFER_SHM_SOCK_FD`). With `--fetch-spec 1` (standard cluster path), pulls the authoritative `WorkerRuntimeSpec` from Leader bootstrap (`--bootstrap-host`, `--bootstrap-port`), honoring optional node-local `--artifact` / `--ngram-artifact` overrides.
  - `--mode node-proxy`: Runs the per-node mux-to-SHM fan-out daemon (`--node-id`, `--bind`, `--port` default `29501`, `--advertise-host`, optional `--ranks`/`--devices`, `--bootstrap-host`/`--bootstrap-port`). Under `launcher = "ssh"`, the Leader starts proxies remotely; under `launcher = "external"`, external orchestrators launch each node proxy symmetrically and fetch rank assignments dynamically via Leader bootstrap.

---

## 5. Runtime Environment Variables

Only the variables below are read by NInfer binaries and conversion tooling (in addition to arbitrary `${VAR}` references inside TOML strings):

| Variable | Scope | Values & Behavior |
|---|---|---|
| `NINFER_WEIGHT_IO` | Artifact loader (`ninfer-serve`, `ninfer-bench`, `ninfer-worker`) | `auto` (default) \| `buffered` \| `direct`. Under `auto`, unified-memory systems (`shared_physical_memory`) default to `O_DIRECT` (avoiding page-cache weight duplication) with automatic fallback to buffered I/O on filesystems that reject `O_DIRECT`; discrete-memory hosts choose buffered I/O when host page cache can fit the artifact and `O_DIRECT` otherwise (`resolve_weight_read_mode`). |
| `NINFER_RDMA_HCAS` | RoCE collectives & P/D RDMA (`NINFER_COMM_HCA` fallback) | Comma-separated InfiniBand/RoCE HCA device allowlist; also populated by `--rdma-hcas` and per-node `rdma_hcas`. |
| `NINFER_ROCE_GID_INDEX` | RoCE collectives & P/D RDMA | Explicit RoCE v2 GID index (`0..255`) used when `[pd].rdma_gid_index` is `-1` (auto). |
| `NINFER_COMM_CPU` | RoCE progress engine | Explicit OS CPU core index for pinning the high-frequency progress thread (must be inside the process affinity mask; otherwise auto-pins to the highest-frequency allowed core). |
| `NINFER_CUDA_SYNC` | Device runtime | `spin` (default) \| `blocking` \| `yield` \| `auto`. Controls device synchronization scheduling flags. |
| `NINFER_QUANT_BACKEND_LIB` | Offline converter (`tools.convert`) | Path to an explicit `quant_abi.h` shared library override (see [weight-conversion.md](weight-conversion.md)). |
| `HOME` | EPLB & offline converter | Resolves default cache roots `~/.cache/ninfer/eplb_calib` (when `[eplb].calib_cache_dir` is empty) and `~/.cache/ninfer/quant_backends/`. |
