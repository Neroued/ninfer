# Layered Architecture & Build Boundaries

NInfer is a pure C++20 inference engine engineered to scale seamlessly from a single workstation GPU to multi-node disaggregated clusters. One codebase, one CMake build graph, and one shared set of tokenization, prefix-hashing, and internal framing primitives serve both direct single-instance deployments and distributed clusters.

This document establishes the structural skeleton of the engine: its design philosophy, its logical five-layer model, the intentional inversion in its physical build graph, the compile-time walls that enforce each boundary, and the cross-layer invariants that govern every subsystem.

---

## 1. Design Philosophy

Five principles shape how NInfer partitions code and defines interfaces:

1. **Pure C++20 Single-Repository Stack**: Every runtime component—from GPU kernels and collective transports to the asynchronous HTTP/1.1 server and cluster router—lives in one C++20 repository. Host-side step overhead stays sub-millisecond, single-instance deployments execute in-process without serialization hops, and the serving engine and cluster router share exact tokenization, prefix-key, and binary-framing definitions.
2. **Three Hard Walls, Flat Internals**: Structural enforcement focuses on the three boundaries dictated by hardware and deployment physics:
   - **Wall 1 — The Compile-Time Platform Wall** isolating hardware-specific kernels, device runtimes, and collective transports (L1) from platform-agnostic models, context management, scheduling, and serving (L2–L5).
   - **Wall 2 — The Pure-CPU Router Wall** keeping `ninfer-router` a lightweight, stateless CPU control-plane binary independent of GPU runtimes, media codecs, and grammar engines.
   - **Wall 3 — The Unidirectional Layer Wall** decoupling model execution (L2), context memory ownership (L3), real-time scheduling (L4), and serving protocols (L5).
   Inside each wall, modules prefer direct, flat C++ over extra indirection layers.
3. **Polymorphism Earned by Multiple Implementations**: Abstract interfaces exist where the engine genuinely hosts two or more concrete implementations—collective transports, MoE execution backends, P/D transfer backends, model factories, model-family frontends, and local/distributed execution drivers. Narrow single-method inversions use lightweight callbacks rather than inheritance frameworks.
4. **Single Source of Truth for Configuration**: Startup configuration structures (such as `model::ModelLoadOptions` and `model::ParallelConfig`) pass directly through the layers that consume them, preserving one canonical schema and strict validation at entry points.
5. **Three-Phase Lifecycle Separation**:
   - **Offline (`tools/convert/`)**: Performs all platform-independent mathematics, quantization, static folding, and bundling into portable `.ninfer` artifacts (see [artifact-format.md](../artifact-format.md) and [weight-conversion.md](../weight-conversion.md)).
   - **Load-Time (`src/artifact/` + L1 `WeightStoragePreparer`)**: Loads only the tensor shards required by the local rank's `ShardingRule` and performs target-private layout packing into immutable device memory.
   - **Runtime (L1–L5)**: Executes against startup-validated contracts and pre-partitioned memory zones, validating external inputs once at API and load boundaries so per-step hot paths remain lean and predictable.

---

## 2. Logical Five-Layer Model (L1–L5)

Conceptually, NInfer organizes responsibilities into five orthogonal layers on top of a pure-CPU foundation (L0), separated by a single horizontal compile-time platform line between L1 and L2–L5:

```mermaid
flowchart TB
    GW["External Edge Gateway\n(TLS, HTTP/2, Auth, Rate Limiting)"]

    subgraph L5["L5 · Serving & Cluster Orchestration (Pure C++20)"]
        direction LR
        NET["Network Plane\nAsync HTTP/1.1 Server\n12B Aligned Upgrade Mux Stream"]
        PROTO["Protocol & Text Frontends\nArena-Backed JSON + Zero-DOM SSE\nTokenizer, Templates, Tool Parsing, Grammar"]
        RTR["Shared Replica Router\nLock-Free Topology View + Sharded Prefix Table\nUnified Replica & Disaggregated Cost Model"]
        ORCH["ninfer-router (Pure CPU)\nStateless Multi-Instance & P/D Orchestration\nAtomic AfterImport Handoff + Active-Standby HA"]
    end

    subgraph L4["L4 · Real-Time Execution Engine & Distributed Control (Platform-Agnostic)"]
        direction LR
        RT["Real-Time Step Loop\nRequest Registry & Token-Budget Scheduler\nFlightWindow Pipelining\nLocal / Multi-Rank Execution Driver"]
        BG["Async Background Plane\nLow-Watermark Cache Trimming & Host Pacing\nP/D Lease & Remap Coordination"]
    end

    subgraph L3["L3 · Polymorphic Context Storage (Pure-CPU Control Plane)"]
        L3C["Model-Agnostic ContextSchema (Paged Tracks + State Images)\nBidirectional ChunkArena & Prefix Radix Tree\nDecoupled O(1) LRU & Incremental ContextStepPatch\nUnion-of-All-Readers Asynchronous Retirement"]
    end

    subgraph L2["L2 · Model Contracts & Execution Programs (Platform-Agnostic)"]
        L2C["Pure-CPU Contracts: 9-Axis Topology, ShardingRule, StepCommand, CollectiveEnvelope\nReusable Execution Tools: Graph Suite, Coupled Vocab, Pipeline Stages, Speculative, EPLB\nPluggable Model Families (Text, Vision, Hybrid Attention/State, MoE)"]
    end

    LINE["Compile-Time Single-Target Platform Line (NINFER_TARGET)"]

    subgraph L1["L1 · Hardware Foundation (Uniform Public Contracts, Target-Owned Implementations)"]
        direction LR
        DEV["Device & Memory Base\nDeviceContext, ExecutionView, DecodeGraph\n3-Zone Memory Planner & DeviceMemoryProfile\nContextStepPatch GPU Applicator"]
        OPS["Modular Semantic Op Domains\nTarget-Private Kernels + WeightStoragePreparer\nActivationPacket & CPU MoE Offload"]
        COMM["Open Communication Registries\nCollectives (CollectiveGroup)\nDistributed MoE (MoeBackend)\nP/D Arena Transfer (PdTransferHub)"]
    end

    GW --> NET
    NET --> PROTO
    PROTO -->|"In-Process Direct (ninfer-serve)"| RT
    PROTO -.-> RTR
    PROTO -->|"Cluster / P/D (ninfer-router)"| ORCH
    ORCH <--> RTR
    ORCH -->|"12B Mux Binary + Delta"| RT
    RT <--> BG
    RT --> L3C
    BG --> L3C
    BG --> COMM
    RT --> L2C
    L2C --> OPS
    L2C --> COMM
    L2C --> DEV
    DEV --- LINE
    OPS --- LINE
    COMM --- LINE
```

| Layer | Core Responsibility | Scope Boundary |
|---|---|---|
| **L0 · Foundation** | Logging, configuration, arena-backed JSON facade, fast hashing, thread pools, async file I/O (with portable fallback), tokenization, templates, and grammar compilation. | Pure CPU; independent of GPU runtimes, scheduling, and model architectures. |
| **L1 · Hardware Foundation** | Device/stream/graph primitives, three-zone memory allocation, modular semantic operator domains, load-time weight preparation, collective/MoE/P/D transport plugins, and GPU load-balancing kernels. | Owns all ISA, on-chip memory hierarchy, driver graph behavior, and interconnect details; independent of scheduling, prefix trees, and serving protocols. |
| **L2 · Model Contracts & Implementations** | Pure-CPU parallel topology, declarative sharding, P/D remap compilation, reusable multi-rank/speculative execution tools, and pluggable model-family execution graphs. | Expresses model math strictly through L1 public contracts; independent of L4 scheduling, L5 protocols, and GPU SDK headers. |
| **L3 · Context Storage** | Model-agnostic heterogeneous context allocator (e.g., combining paged KV caches with fixed-size recurrent state images), prefix radix tree, decoupled LRU eviction, host tiering, and safe retirement. | Pure-CPU metadata and address control plane; delegates device copies and page-table updates to L1 via `ContextStepPatch`. |
| **L4 · Real-Time Engine & Distributed Control** | Continuous-batching scheduler, flight pipelining, recompute preemption, background maintenance, two-tier multi-rank control (`ShmControlBus` + `NodeProxy`), and process launching. | Owns one coupled communication generation per engine instance; invokes L2 exclusively through `model::ExecutionBackend`. |
| **L5 · Serving & Cluster Orchestration** | Asynchronous HTTP/1.1 APIs, zero-DOM SSE streaming, 12-byte internal multiplexed binary framing, pure-text family frontends, and stateless `ninfer-router` cluster/P/D routing. | Terminates inference APIs and cluster routing in pure C++20; leaves TLS, HTTP/2, and edge auth to external gateways. |

---

## 3. Physical Dependency Structure: Why Contracts Sit Below L1

While the logical model reads top-down from L5 to L1, NInfer's **physical build graph** deliberately splits pure-CPU value contracts and state-control planes *below* L1 hardware implementations, while placing L2 GPU model implementations *above* L1:

```mermaid
flowchart BT
    T0["Tier 0 · Pure-CPU Foundation\nCore utilities, async I/O, text/templates/grammar, protocol, async network, isolated media"]
    T1["Tier 1 · Pure-CPU Contracts & Control Plane\nL3 ContextStore, weight/arena metadata, L2 topology/sharding/step contracts, EPLB planner"]
    T2["Tier 2 · L1 Hardware Implementations (Target-Selected)\nDevice runtime bridge, artifact materializer, modular op domains, comm/MoE/PD plugins, GPU EPLB"]
    T3A["Tier 3A · L2 GPU Model Implementations\nShared execution tools + pluggable model families"]
    T3B["Tier 3B · L4/L5 Platform-Agnostic Runtimes\nReal-time engine, distributed driver, pure-text frontends, replica router, HTTP/Mux server"]
    T4A["Tier 4 · Execution Binaries\nninfer-serve, ninfer-worker, ninfer-bench"]
    T4B["Tier 4 · Pure-CPU Router Binary\nninfer-router"]

    T1 --> T0
    T2 --> T1
    T3A --> T2
    T3B --> T1
    T3B -.->|"Communication plugins (distributed driver)"| T2
    T4A --> T3A
    T4A --> T3B
    T4B --> T3B
```

This acyclic split delivers three concrete engineering advantages:

1. **Fast CPU-Only Verification**: The `cpu-only` target compiles and tests L2 topology/sharding/remap contracts, L3 context allocation and retirement, L4 scheduling/preemption/pipelining, and L5 HTTP/Mux/router pipelines in seconds without a GPU toolchain.
2. **Concrete Hardware Bridges Without Circularity**: L1 `ninfer_device` can apply L3 `ContextStepPatch` operations and P/D transfers directly on GPU streams because L3 metadata (`ninfer_context`) and L2 contracts (`ninfer_model_contract`) sit below it, while L2 model execution graphs sit cleanly above L1 operators.
3. **Clean Separation of Heavy Optional Subsystems**: Heavy runtime dependencies remain isolated behind their own leaf libraries—asynchronous networking is privately encapsulated inside `ninfer_net`, image/video decoding inside `ninfer_media` (linked only by vision-enabled models), and grammar compilation inside `ninfer_grammar` / `ninfer_frontend_grammar` (excluded from `ninfer-router`).

---

## 4. How the Three Walls Are Enforced at Build Time

NInfer enforces its architectural walls mechanically during CMake configuration (`cmake/NinferPlatform.cmake`, `cmake/NinferCompiler.cmake`, and `src/ops/cmake/NinferOpsTarget.cmake`) so boundary regressions fail immediately before compilation even begins.

### Wall 1: Compile-Time Single-Target Platform Wall (`NINFER_TARGET`)

Each build directory targets one hardware platform selected via `-DNINFER_TARGET=<target>` and locked to `NINFER_CONFIGURED_TARGET`.

- **Plugin Discovery & Backend Contract**: `cmake/NinferPlatform.cmake` discovers `cmake/targets/*.cmake` automatically. Each GPU target pairs with a backend module (`cmake/backends/<backend>.cmake`) providing four uniform hooks: toolchain configuration, GPU runtime/driver dependency setup, `RDC`/`NON_RDC` library compilation (L1 operator domains compile `NON_RDC` for tight register allocation and fast linking), and compiler warning enforcement.
- **Private Scoping of Hardware Internals**: Target macros (`NINFER_TARGET_*`), low-level feature flags, GPU runtime headers (`ninfer_gpu_internal`), and target hardware profiles (`ninfer_ops_target_hw`, used by L1 ops, tests, and benchmarks) are linked strictly `PRIVATE` on L1 targets. Upper layers never receive internal `src/ops` include directories or GPU SDK headers in their compile flags.
- **Compile-Closure Assertions Across L2–L5**: Every L2–L5 library invokes `ninfer_assert_no_compile_dependency` against `ninfer_gpu_runtime`, `ninfer_gpu_internal`, `ninfer_ops_target_hw`, and `ninfer_ops_common`. Promoting any hardware-internal dependency to `PUBLIC` fails CMake configuration immediately.
- **Four Target-Owned Extension Seams**: All hardware specialization lives behind four localized entry points:
  1. `cmake/targets/<target>.cmake` (and an optional `cmake/backends/<backend>.cmake`);
  2. `src/ops/targets/<target>/` (with voluntary reuse from `src/ops/shared/` and load-time packing via `ops::make_weight_preparer()`);
  3. `src/comm/targets/<target>/` (registering collective, MoE, and P/D transfer plugins);
  4. `src/core/targets/<target>/device_properties.cpp` (`apply_target_device_properties()`).

  Onboarding a new GPU architecture or vendor software stack plugs cleanly into these four seams while leaving L2–L5 untouched.

### Wall 2: Pure-CPU `ninfer-router` Wall

`ninfer-router` links solely `ninfer_router_service`. Compile-time assertions in `apps/CMakeLists.txt` (`ninfer_assert_no_link_dependency` and `ninfer_assert_no_link_prefix(ninfer-router ninfer_ops_)`) verify that its entire transitive link closure excludes engine, model, artifact, device, communication, EPLB, media, grammar, and operator libraries.

Pure-text family frontends (`ninfer_frontends`) are cleanly separated from both media decoding (`ninfer_media`) and grammar compilation (`ninfer_frontend_grammar`), allowing `ninfer-router` to render chat templates, tokenize prompts, compute prefix keys and multimodal affinity hashes, and route cluster traffic with a minimal pure-CPU footprint even when built under a GPU preset.

### Wall 3: Unidirectional Layer Contract Wall

- **L2 Model Libraries** assert `ninfer_assert_no_link_dependency` against L4/L5 (`engine`, `distributed`, `frontends`, `protocol`, `grammar`, `serve`, `net`), ensuring models implement `model::ModelInstance` and `model::ExecutionBackend` independently of serving or scheduling policy.
- **L1 Operator Domains** enforce internal domain hygiene (for example, keeping linear-attention kernels decoupled from GEMM dispatch via `ninfer_assert_no_link_dependency`).
- **L4 Engine** depends exclusively on `context::ContextStore` and abstract `model::ExecutionBackend` contracts, decoupling scheduling and preemption from concrete GPU models.

---

## 5. Cross-Layer Invariants

Five architectural invariants hold uniformly across the stack:

1. **Explicit Configuration & Semantic L1 Contracts**: Parallelism axes, quantization choices, and backend selections are resolved explicitly at startup (`--config` → `--deployment` → CLI overrides; see [examples/configs/README.md](../../examples/configs/README.md)). Upper layers express mathematical and operational intent directly through uniform L1 interfaces; the selected L1 target owns the authoritative support matrix and fails fast during startup planning, weight preparation, or initial invocation if a requested combination is unsupported.
   - *Physical startup profiles vs. behavioral branching*: L1 legitimately exports startup **physical resource profiles**—such as `DeviceMemoryProfile` (distinguishing discrete VRAM, virtualized discrete, and unified-memory SoC headroom) and `DeviceProperties` (populated via `apply_target_device_properties()` for hardware-bounded graph pool sizing)—so L2–L5 adapt memory and graph budgets uniformly without vendor conditionals.
2. **Single Scheduling Ownership**: Each coupled communication generation (whether a single GPU or a coupled collective domain) has exactly one scheduling owner (`EngineCore`). Independent replicas run as separate instances orchestrated by `ninfer-router`, while coupled data-parallel replicas share the same `ninfer_replica_router` selection core in both direct and cluster modes.
3. **Deterministic Three-Zone Device Memory Ownership**: Startup planning partitions device memory into three non-overlapping regions so steady-state inference runs with deterministic arena execution:
   - **Zone 1 (`WeightBank`)**: Immutable weights packed during load time by L1 `WeightStoragePreparer`.
   - **Zone 2 (`ExecutionArena`)**: Peak-sized transient `WorkspaceArena` plus `TableRow`-indexed `FixedAuxPool` for page tables, speculative draft buffers, and step metadata.
   - **Zone 3 (L3 `ChunkArena`)**: All remaining device memory (plus optional pinned host memory on discrete GPUs) dynamically managed for paged KV tracks and recurrent state images.
4. **Union-of-All-Readers Asynchronous Retirement**: Physical context pages and slabs are reclaimed or relocated only after every local execution stream (`compute`, `pipeline`, `transfer`) and every active remote P/D reader has retired, preventing asynchronous GPU and RDMA use-after-free hazards by construction.
5. **Boundary Validation & Lean Hot Paths**: External API payloads, TOML configurations, artifact schemas, and parallel topologies are validated thoroughly at entry points and startup. Once validated, per-step runtime dispatch and device kernels trust established internal contracts directly.

---

## Companion Architecture Documents

Each subsystem introduced above has a dedicated, functionally orthogonal specification under `docs/architecture/`:

- **System Planes**
  - [context-storage.md](context-storage.md) — Polymorphic `ContextSchema`, Zone-1/2/3 memory governance, bidirectional `ChunkArena`, prefix radix tree, host tiering, and asynchronous retirement.
  - [engine-and-scheduling.md](engine-and-scheduling.md) — Single-writer `EngineCore`, token-budget continuous batching, `FlightWindow` pipelining, recompute preemption, and fault isolation.
  - [distributed-and-pd.md](distributed-and-pd.md) — 9-axis parallel topology, two-tier multi-rank control plane, open communication registries, and `AfterImport` P/D disaggregation.
  - [serving-and-router.md](serving-and-router.md) — Async HTTP/1.1 & 12-byte Mux framing, zero-DOM protocol/SSE, pure-text frontends, prefix-aware replica routing, and stateless `ninfer-router` HA.
  - [speculative-decoding.md](speculative-decoding.md) — Unified draft-and-verify execution (MTP and DFlash), state checkpoint rollback, and adaptive draft length control.
  - [eplb.md](eplb.md) — Cross-model `ReplicaGated` MoE load balancing, self-calibration, and lockstep zero-graph-miss expert migration.
- **Extension Guides**
  - [model-onboarding.md](model-onboarding.md) — Adding a new model family across L2 contracts, reusable execution tools, pure-text frontends, and offline converters.
  - [op-and-platform-extension.md](op-and-platform-extension.md) — Adding a new hardware `NINFER_TARGET` and developing Roofline-verified L1 operators.
