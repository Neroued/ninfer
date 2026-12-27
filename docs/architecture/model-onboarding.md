# Model Family Onboarding Guide

Adding a new model family to NInfer touches a narrow, well-defined set of extension seams across the offline converter, Layer 2 model plugins, and Layer 5 pure-text frontends—leaving L1 operators, L3 context storage, L4 continuous-batching scheduling, distributed transport, and cluster routing completely untouched. Models express what they are declaratively through schemas, sharding rules, and runtime descriptors, then compose NInfer's shared memory-planning, graph-capture, collective, speculative, and EPLB toolset on top of semantic L1 interfaces.

This document explains how to decide when a new model family is needed, the compile- and link-time walls every model plugin must satisfy, the offline converter adapter contract, L2 declarative registration, sharding, and context-schema wiring, composing the shared L2 execution toolset, optional L5 frontend and grammar registration, and the four-tier qualification gate. For the overall five-layer structure see [layered-architecture.md](layered-architecture.md). Context arenas and schemas live in [context-storage.md](context-storage.md); scheduling and `FlightWindow` live in [engine-and-scheduling.md](engine-and-scheduling.md); multi-rank transport and P/D remapping live in [distributed-and-pd.md](distributed-and-pd.md); serving and router orchestration live in [serving-and-router.md](serving-and-router.md); speculative execution lives in [speculative-decoding.md](speculative-decoding.md); MoE load balancing lives in [eplb.md](eplb.md); adding new L1 operators or hardware targets lives in [op-and-platform-extension.md](op-and-platform-extension.md); container and conversion details live in [artifact-format.md](../artifact-format.md) and [weight-conversion.md](../weight-conversion.md); and contributor policy lives in [CONTRIBUTING.md](../../CONTRIBUTING.md).

---

## 1. Extension Scope & Architectural Walls

Before creating a new model directory, check whether the incoming architecture is truly a distinct family or a configuration variant of an existing one. Variants that share layer semantics, parameter conventions, and chat protocol should extend an existing family's `ArtifactMatcher` and configuration parser rather than duplicating an execution graph.

```mermaid
flowchart LR
    CONV["Offline Converter (tools/convert/)\nLogical Model + Parameter + Resources\n-> Hardware-Agnostic .ninfer v3 Artifact"]
    L2["L2 Model Plugin (src/models/<family>/)\nModelFactory + ShardingRule + ContextSchema\nGpuStepExecutor + Optional MultimodalPreprocessor"]
    L1["L1 Semantic Ops & Comm\ninclude/ninfer/ops/ & include/ninfer/comm/\nWeightStoragePreparer (Load-Time Pack)"]
    L5["L5 Pure-Text Frontend (src/frontends/<family>/)\nFrontendFactory + TextFrontend + StreamingOutputDecoder\nOptional FrontendGrammarCompiler (Serve Only)"]
    ASM["Thin Runtime Assembly (apps/)\nModelRegistry + FrontendRegistry\n(Router Links Pure-Text Frontends Only)"]

    CONV --> L2
    L2 --> L1
    L2 --> ASM
    L5 --> ASM
```

Every L2 model library and L5 frontend library enforces strict build-time firewalls:

- **Pure C++20 Against Semantic L1**: L2 model code consumes only public semantic headers under `include/ninfer/` (operators, collectives, EPLB, artifact loading, context schemas, and core execution abstractions). Every model CMake target declares `ninfer_assert_no_compile_dependency` against GPU SDK runtimes and target-internal operator headers, keeping every model family single-source across all hardware targets.
- **No Upward Coupling From L2**: Every model target declares `ninfer_assert_no_link_dependency` against all L4 and L5 libraries (engine, distributed control, frontends, protocol, grammar, serving, and networking). Models never parse HTTP requests, render chat templates, or run scheduling loops.
- **Router Isolation From L2, L4 & GPU**: Pure-text frontends in `ninfer_frontends` remain zero-media, zero-grammar-engine, and CPU-only so `ninfer-router` links them directly for prompt rendering and prefix hashing while staying strictly walled off from `ninfer_model_contract`, `ninfer_frontend_grammar`, and all GPU libraries.

---

## 2. Offline Model Adapter (`tools/convert/`)

Offline conversion produces a single, hardware-agnostic `.ninfer v3` artifact that runs unchanged across every target platform. A new model family contributes a focused builder module under `tools/convert/`:

- **Logical Model Declaration (`Model` & `Parameter`)**: Map source checkpoint tensors into logical parameters grouped under explicit components (text, plus optional vision, MTP, or DFlash companions), declare projection input groupings and candidate packing groups for quantization recipes, and perform any hardware-independent mathematical folding offline. Hardware-specific memory layouts and panel padding are never baked into disk files; L1 `WeightStoragePreparer` handles those at load time.
- **Embedded Frontend Resources**: Bundle canonical tokenizer files, chat template, and generation metadata into the artifact's resource table so the loaded instance can publish complete `ModelTextResources` without external filesystem dependencies at serve time.
- **Explicit Source Architecture Dispatch**: Register the supported source architecture names in the converter CLI entrypoint (`tools/convert/__main__.py`), leaving quantization recipe execution, multi-pass streaming, and v3 container serialization to the shared conversion pipeline (`convert` and `Recipe`). See [artifact-format.md](../artifact-format.md) and [weight-conversion.md](../weight-conversion.md) for container invariants and recipe authoring.

---

## 3. L2 Declarative Contracts: Registration, Sharding & Context Schema

A model family exposes itself to upper layers exclusively through three declarative L2 contracts under `include/ninfer/model/` and `include/ninfer/context/`.

### Factory Registration & Runtime Descriptor (`ModelRegistry`)

Implement `ModelFactory` and register it with `ModelRegistry`:

- **Artifact Matching (`ArtifactMatcher`)**: Declare the supported model-type and architecture identifiers. Artifact lookup evaluates model types before architectures in declaration order and throws on any ambiguous tie, guaranteeing deterministic auto-detection from `.ninfer` metadata.
- **Topology Normalization**: When pipeline parallelism (`PP > 1`) is configured without explicit stage ranges, populate balanced byte-weighted stage layer partitions across the model's transformer layers and validate architecture-specific divisibility rules up front.
- **Instance & Descriptor Publication (`ModelInstance` & `ModelRuntimeDescriptor`)**: Factory creation consumes `ModelLoadOptions` and builds a `ModelInstance` exposing `ExecutionBackend`, optional `MultimodalPreprocessor`, device/host context arenas, startup warmup, and an immutable `ModelRuntimeDescriptor`. The descriptor publishes `ModelSpec` (including the compiled context schema, graph batch buckets, draft cap, vision unit limit, and optional sampling defaults), `PdEndpointLayout`, `ModelTextResources`, memory accounting, and the `frontend_family` key consumed by serving and routing.

### Declarative Weight Sharding (`ShardingRule` & `plan_rank_weights`)

Describe every logical parameter in a `WeightParamSpec` table with a `ShardingRule` selecting its `ShardingKind` (replication, row/column or fused-segment slicing, grouped-query head replication, mixed segments, 2D `EP × ETP` expert sharding, stage ownership, or custom assembly), parallel axis, and quantization group alignment. `plan_rank_weights` validates exact-once global parameter coverage across all ranks and produces the rank's `RankWeightPlan` so the shared materializer loads only the exact local byte slices required for Zone 1.

### Polymorphic Context & P/D ABI (`ContextSchema` & `PdEndpointLayout`)

Build a `ContextSchema` declaring every paged track (standard KV, sliding-window KV, compressed latent KV, indexer, or draft KV tracks) and optional per-sequence state image (one field per recurrent attention, state-space, convolution, or cyclic draft-window state), then compile it with `compile_schema`. Populate a matching `PdEndpointLayout` with parallelism-independent logical and draft ABI fingerprints. Once declared, L3 `ChunkArena` allocation, prefix radix caching, host tiering, and heterogeneous `compile_pd_remap` P/D transfers work automatically with zero L3 or L4 model-specific code.

---

## 4. Composing the Shared L2 Execution & Memory Toolset

Rather than re-implementing runtime plumbing, new models live under `src/models/<family>/` and compose shared L2 building blocks from `ninfer_models_common` and `include/ninfer/core/`:

- **Parallel Materialization & Three-Zone Memory Planning**: Load weights through the shared parallel loader (chaining sharding plans, artifact slice reading, and load-time weight preparation), record all Zone-1 weights and Zone-2 workspaces/auxiliaries in `StartupMemoryPlanner`, synchronize Zone-3 context budgets across all ranks, and recompile the context schema against the settled Zone-3 arena. Perform startup warmup through the shared graph-warmup flow so any driver growth rebalances Zone 3 cleanly, freezes captured graphs, and leaves zero live-context or telemetry residue.
- **Async Step Execution & Graph Capture (`GpuStepExecutor` & `GpuExecutionBackend`)**: Implement `GpuStepExecutor` (and optional `GpuStepLifecycle` for per-step bracketing) behind `GpuExecutionBackend`. Partition decode and speculative execution into reusable heavy trunk graphs and lightweight head/decision phases so sampling modes share captured trunk graphs. Handle `StepMode::ZeroSource` uniformly across all collectives (vocabulary sharding, expert parallelism, sequence parallelism, and `PpStageLink` relays), and use the shared coupled-vocabulary helper for compact candidate exchange across sharded output heads.
- **Optional First-Class Subsystems**:
  - **Speculative Decoding**: Bind `SpeculativeKind::Mtp` or `SpeculativeKind::DFlash` (with `ProposalHeadMode`), emit `LinearReplayRecordLayout` deltas for any recurrent layers, and execute Stage 4 state folding and checkpoint side-capture in lockstep (see [speculative-decoding.md](speculative-decoding.md)).
  - **MoE Load Balancing**: Bind expert banks for EPLB during loading, attach pointer-stable `MoeLayerEplbView` to MoE dispatches, and wire `EplbRuntime` through step lifecycle and shutdown quiesce hooks (see [eplb.md](eplb.md)).
  - **Multimodal Vision**: Implement `MultimodalPreprocessor` to run single-pass literal-span-protected tokenization, emit remote transfer registrations for P/D disaggregation, and manage encoder outputs through the shared Stage-0 paged vision feature pool sized by physical headroom.

---

## 5. L5 Pure-Text Frontend & Structured Grammar

Every model's runtime descriptor names a `frontend_family` resolved at startup through `FrontendRegistry`. New models should reuse an existing family whenever their chat template, reasoning tags, and tool-call syntax match. When a genuinely new text protocol is required:

1. **Pure-Text Frontend (`ninfer_frontends`)**: Implement `FrontendFactory`, `TextFrontend`, and `StreamingOutputDecoder` under `src/frontends/<family>/` and register the factory in `FrontendRegistry`. The frontend owns canonical Jinja prompt rendering, literal-span protection, semantic prefix boundaries, reasoning/content/tool-call streaming extraction, stop-string matching, and declaring visible added tokens. Keep it strictly CPU-only and independent of media decoding or grammar libraries so both serving and routing share identical tokenization and prefix boundaries.
2. **Constrained Tool Grammar (`ninfer_frontend_grammar`)**: Register a matching `FrontendGrammarCompiler` in `FrontendGrammarRegistry` to compile structured tool-call and output constraints for serve instances without pulling grammar dependencies into the router.
3. **Shared Lightweight Protocol Predicates**: When L2 model loading and an L5 frontend must agree on a small tokenizer-config protocol check (such as visible special markers or default sampling presets), place that pure-text predicate in `ninfer_text`—which both L2 and L5 legitimately link—rather than weakening the L2-to-L5 firewall.

---

## 6. Build Wiring & Four-Tier Qualification Checklist

### Explicit Assembly Touchpoints

NInfer uses explicit static registration rather than linker-sensitive global initializers, keeping build wiring transparent:

1. Add the model library target under `src/models/<family>/CMakeLists.txt` with both compile- and link-dependency firewall assertions, and register the subdirectory in `src/models/CMakeLists.txt`.
2. Link the model target into `ninfer_runtime` in `apps/CMakeLists.txt` and invoke its registration entry point inside `register_builtin_models()`.
3. If adding a new frontend family, register its sources and default chat template in `src/frontends/CMakeLists.txt` and add its factory to both frontend registries.

### Four-Tier Verification Gate

Consistent with [CONTRIBUTING.md](../../CONTRIBUTING.md), a new model family is complete only after passing four progressive verification tiers:

| Tier | Scope | Required Evidence |
|---|---|---|
| **1. Pure-CPU Contracts** | Config parsing, artifact matching, `plan_rank_weights`, `compile_schema`, `compile_pd_remap`, and L5 frontend / grammar suites. | Exact-once sharding coverage across multi-axis topologies, valid ABI hashes and heterogeneous P/D remap plans, and full prompt/tool-call/grammar round-trips under release and ASan CPU builds. |
| **2. Offline Conversion** | Converter builder, recipes, packing groups, and embedded resources. | Converter `pytest` suite passing with verified parameter shapes, monotonic bit-width policy, and zero hardware-specific layouts in v3 output. |
| **3. Synthetic GPU Harness** | Single-GPU and multi-rank synthetic tests exercising full forward, graph capture, warmup, speculative, EPLB, and P/D flows. | Zero graph misses on steady-state buckets, zero warmup state residue, `StepMode::ZeroSource` collective parity, and numerical agreement against independent math references. |
| **4. Real-Weight Validation** | End-to-end real checkpoint loading (`--dry-run` and live serving), task/accuracy sanity, and locked-clock cold-cache benchmarks. | No NaN/Inf or quality collapse, verified prefix-cache and streaming semantics, and reproducible latency/throughput measurements reported alongside hardware roofline efficiency. |
