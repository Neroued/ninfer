# Operator & Hardware Platform Extension Guide

NInfer keeps its upper layers (`L2`–`L5`) completely hardware-agnostic by resolving hardware targets statically at build time (`-DNINFER_TARGET=<name>`) and organizing every GPU runtime, operator domain, weight preparer, communication plugin, test gate, and benchmark probe behind uniform target-discovered plugins. Adding a new hardware target or extending an L1 operator requires zero vendor conditionals in upper layers and zero edits to mainline CMake files.

This document explains NInfer's single-target plugin boundary, adding a new hardware target and GPU backend toolchain, authoring modular L1 operator domains and load-time weight preparation, designing semantic L1 operator contracts and activation packets, registering target communication and transfer plugins, and satisfying the correctness and cold-cache Roofline qualification gates. For the overall five-layer structure see [layered-architecture.md](layered-architecture.md). Memory arenas live in [context-storage.md](context-storage.md); communication registries live in [distributed-and-pd.md](distributed-and-pd.md); EPLB calibration lives in [eplb.md](eplb.md); adding new model families lives in [model-onboarding.md](model-onboarding.md); container and conversion formats live in [artifact-format.md](../artifact-format.md) and [weight-conversion.md](../weight-conversion.md); and contributor policy lives in [CONTRIBUTING.md](../../CONTRIBUTING.md).

---

## 1. Single-Target Plugin Philosophy & Compilation Boundary

Each build directory targets exactly one hardware platform (`NINFER_TARGET`), enforced persistently across reconfigures by `cmake/NinferPlatform.cmake`. Rather than shipping fat multi-vendor binaries or runtime vendor dispatch switches in hot paths, compile-time selection lets every target optimize register allocation, shared-memory layout, and instruction scheduling directly for its hardware microarchitecture while exposing one uniform semantic API upward.

```mermaid
flowchart TB
    PLAT["cmake/NinferPlatform.cmake\nAuto-Discovers cmake/targets/<target>.cmake\n+ cmake/backends/<backend>.cmake (4 Toolchain Hooks)"]
    CORE["Core Device Profile\nsrc/core/targets/<target>/device_properties.cpp\napply_target_device_properties"]
    OPS["L1 Operator Domains\nsrc/ops/targets/<target>/CMakeLists.txt\nninfer_ops_target_hw + 6 Modular Domains + WeightStoragePreparer"]
    COMM["L1 Comm & Transfer Plugins\nsrc/comm/targets/<target>/\nCommBackendRegistry + MoeBackendRegistry + TransferBackendRegistry"]
    GATE["Target Tests & Benchmarks\ntests/targets/<target>.cmake + tests/ops/targets/<target>.cmake\nbench/targets/<target>.cmake"]
    WALL["Strict Compile Firewall (ninfer_assert_no_compile_dependency)\nL2-L5 See Only Public Semantic include/ninfer/ Headers"]

    PLAT --> CORE
    PLAT --> OPS
    PLAT --> COMM
    PLAT --> GATE
    CORE --> WALL
    OPS --> WALL
    COMM --> WALL
```

- **Strict L1 Private Closure**: GPU runtime headers (`ninfer_gpu_runtime`), the internal device bridge (`ninfer_gpu_internal`), target hardware profiles (`ninfer_ops_target_hw`), and internal operator helpers (`ninfer_ops_common`) are linked strictly `PRIVATE` inside L1 and low-level tests/benchmarks. L2–L5 targets enforce `ninfer_assert_no_compile_dependency` against all four so platform SDK headers and target macros never leak upward.
- **Disk Independence vs. Load-Time Adaptation**: `.ninfer v3` weight files stay 100% hardware-agnostic. Any target-specific tile swizzling, panel interleaving, or alignment padding happens strictly during model load via the target's `WeightStoragePreparer`.

---

## 2. Adding a New Hardware Target (`cmake/targets/` & `cmake/backends/`)

Mainline CMake automatically discovers every target plugin by filename without modifying root build files:

1. **Target Descriptor (`cmake/targets/<target>.cmake`)**: Declare `NINFER_HAS_GPU`, `NINFER_GPU_BACKEND`, `NINFER_GPU_ARCHITECTURE`, host architecture validation pattern, private target macro (injected strictly `PRIVATE` on L1 targets via `ninfer_apply_target_private_defines`), and optional target feature flags or linear cost C ABI source overrides.
2. **Backend Toolchain Hooks (`cmake/backends/<backend>.cmake`)**: Targets sharing an existing GPU toolchain reuse its backend module directly. A new GPU toolchain supplies four CMake hooks—`ninfer_target_configure_toolchain`, `ninfer_target_configure_dependencies` (exporting `ninfer_gpu_runtime` and `ninfer_gpu_driver`), `ninfer_target_configure_gpu_library` (supporting `RDC` and `NON_RDC` modes), and `ninfer_target_apply_gpu_warnings`—plugging cleanly into the build with zero edits to mainline CMake.
3. **Device Physical Profile (`src/core/targets/<target>/device_properties.cpp`)**: Optionally override `apply_target_device_properties` to populate target-bounded `DeviceProperties` and `DeviceMemoryProfile` parameters (such as discrete vs. unified-memory headroom, graph pool ceilings, or eager light-head preference) so L2–L4 size arenas and execution graphs uniformly without vendor branching.

---

## 3. Authoring L1 Operator Domains (`src/ops/targets/<target>/`)

Each GPU target implements `src/ops/targets/<target>/CMakeLists.txt` using three macros from `src/ops/cmake/NinferOpsTarget.cmake`:

1. **`ninfer_init_ops_target`**: Builds `ninfer_ops_target_hw` from the target's hardware profile source, exporting two pure-L1 hooks:
   - `target_chip_profile` returning `ChipHardwareProfile` (measured physical constants shared across all L1 domains and benchmark reporting: SM/CU count, L2 and shared memory capacity, HBM/L2 bandwidth, bandwidth saturation curve, precision peak TFLOPS, and launch overhead).
   - `target_capabilities` returning `TargetCapabilities` (declarative supported linear, MoE, embedding, and KV quantization formats consumed strictly by L1 tests and benchmarks—never by L2).
2. **`ninfer_add_ops_domain`**: Registers the six modular L1 operator libraries (`base`, `linear`, `attention`, `linear_attention`, `moe`, `residual`). Device kernel archives compile non-RDC by default (`ninfer_gpu_non_rdc_archive`) to preserve peak register allocation and avoid cross-translation-unit linking overhead, while pure-CPU host dispatch and cost modeling compile cleanly via `HOST_SOURCES`. Domain-level link guards enforce internal isolation (for example, `ninfer_ops_linear_attention` never links `ninfer_ops_linear`).
3. **`ninfer_finalize_ops_target`**: Builds `ninfer_ops_weight_preparer` (implementing `make_weight_preparer` and `WeightStoragePreparer`) and wires the umbrella `ninfer_ops` target.

Targets reuse `ninfer_ops_common` for pure-CPU operand validation, geometry math, and replay layouts, and validate against independent FP64 CPU references in `ninfer_ops_test_support`. Targets belonging to the same hardware family can factor common kernels under `src/ops/shared/<family>/` while keeping per-target tuning and profiles cleanly isolated.

---

## 4. Designing & Extending L1 Operator Contracts (`include/ninfer/ops/`)

Every public L1 operator header follows four design rules:

- **Semantic-First Contracts**: Public interfaces express mathematical operations, tensor layouts, and caller intent—never target-specific tile sizes, CTA grids, or microarchitectural quirks. Internal kernel selection and dispatch live behind the public entry point.
- **Activation Policy & Opaque Packets (`ActivationPolicy` & `ActivationPacket`)**: Callers declare numerical intent (`A16Only`, `AllowA8`, or `AllowA4`) alongside consumer descriptors. During startup, `plan_activation_packet` determines an opaque storage budget across 1-to-N fan-out consumers (such as fused projections) and indicates when every consumer executes directly from packed storage without BF16 fallback; at runtime, `prepare_activation_packet` or a fused normalization/activation producer quantizes inputs once for all consumers without exposing target-private encodings to L2.
- **Fail-Fast Support Matrix & Lean Hot Paths**: L1 owns the authoritative format and shape support matrix. Unsupported combinations fail fast during weight preparation, startup planning, or boundary checks rather than silently dropping to unverified slow paths; once validated, device kernels execute without per-step defensive queries or redundant bounds guards.
- **Physical Roofline vs. Domain Empirical Models**: Measured chip physics live once in `ChipHardwareProfile`, while kernel-specific empirical efficiency models live strictly inside `src/ops/targets/<target>/<domain>/` and enforce physically legal efficiency bounds. Offline dispatch calibration can load the pure-C++ linear cost model directly via the shared C ABI without GPU execution.

---

## 5. Communication & Transfer Plugins (`src/comm/targets/<target>/`)

Each target supplies `src/comm/targets/<target>/sources.cmake` and `register.cpp` to populate NInfer's three open communication registries without touching L2–L5:

- **`CommBackendRegistry`**: Registers collective backends (such as vendor collective libraries, RDMA fabrics, native device collectives, and the `noop` single-rank fallback) with priority scores for `auto` selection.
- **`MoeBackendRegistry`**: Registers resident, host-offload, dense AllGather/ReduceScatter, and variable-length All-to-All MoE dispatchers, letting each target tune default backend preference for its interconnect topology.
- **`TransferBackendRegistry`**: Registers P/D and EPLB bulk transfer backends (peer IPC, RDMA, and TCP) backing `PdTransferHub` and `ExpertTransferChannel`.

Targets inherit NInfer's portable `PpStageLink`, `PdTransferHub`, and shared MoE dispatchers automatically, adding native transport plugins only where target fabrics unlock higher bandwidth or lower latency.

---

## 6. Qualification, Cold-Cache Roofline Benchmarking & Target Gates

Aligned with [CONTRIBUTING.md](../../CONTRIBUTING.md), every new operator or target passes both independent numerical qualification and physically rigorous cold-cache performance verification:

- **Correctness & Target Gates (`tests/`)**:
  - **Independent Reference Verification**: Every floating-point operator validates across representative shapes, alignments, and edge cases against pure-CPU FP64 references in `ninfer_ops_test_support` under an explicit numerical contract (exact comparison applies strictly to integer indices, discrete selections, and byte transfers).
  - **Capability-Driven Suites & Custom Target Gates**: Shared operator suites under `tests/ops/` query `target_capabilities` to exercise every advertised format cleanly. Targets plug in extra operator suites via `tests/ops/targets/<target>.cmake` and target-wide verification gates (such as static device-assembly or register/spill audits) via `tests/targets/<target>.cmake`.
- **Cold-Cache Roofline Benchmarking (`bench/`)**:
  - **Valid Physical State (`CacheProtocol::ColdPerCall`)**: Production operator benchmarks flush the last-level cache before every timed call (`plan_l2_flush` sizing at least three times device L2). `validate_unindexed_measure_config` rejects invalid multi-call cold loops that would silently hit warm cache, while explicit cache-resident upper-bound probes mark outputs clearly via `CacheProtocol::WarmUpperBound`.
  - **Timing & Roofline Accountability**: Operators measure locked-clock steady-state latency via `TimingMode::GraphBody` (excluding host dispatch jitter) alongside `TimingMode::GraphLaunch` or `TimingMode::Eager` when launch overhead matters. Performance reports present absolute hardware roofline efficiency (achieved bandwidth or TFLOPS against `ChipHardwareProfile`) alongside relative deltas across the full operating matrix.
  - **Target Benchmark Plugins**: Targets attach architecture-specific reference baselines, probes, or interconnect microbenchmarks through `bench/targets/<target>.cmake` without modifying shared `bench/CMakeLists.txt`.
