# AGENTS.md

Permanent engineering contracts for NInfer. Keep this file strictly about enduring architectural, testing, and performance invariants—never put transient progress logs, hardware inventories, or migration checklists here.

## Project Scope

NInfer is a pure-C++20 LLM inference engine designed for minimal runtime dependencies, static memory predictability, and hardware-native performance from single-GPU workstations to multi-node clusters and disaggregated Prefill/Decode (P/D) pools.

## Layered Architecture & Platform Boundary

- **L0 (`core/`, `text/`, `media/`)**: Hardware-agnostic base types, strict TOML/CLI config, I/O, JSON, telemetry, tokenizer, grammar compiler, and media decoding.
- **L1 (`ops/`, `comm/`, `core/targets/`)**: The **sole compile-time hardware platform boundary**. Target-specific kernels, weight packing (`WeightStoragePreparer`), hardware profiles, and collective/transfer backends stay isolated under their target directories (`cmake/targets/*.cmake`, `src/ops/targets/<target>/`, `src/ops/shared/<arch>/`, `src/comm/`).
- **L2 (`artifact/`, `model_contract/`, `models/`)**: Portable `.ninfer v3` container reader/materializer, 9-axis parallel topology (`dp`/`pp`/`pcp`/`tp`/`dcp`/`sp`/`ep`/`etp`/`vocab_tp`), and model programs. Disk artifacts remain hardware-neutral; target-specific weight layout preparation happens strictly at load time.
- **L3 (`context/`)**: Pure-CPU unified context control plane (`ContextStore`, bidirectional `ChunkArena`, radix prefix sharing, tiered eviction, epoch-safe retirement) bridging to L1 via incremental `ContextStepPatch` descriptors.
- **L4 (`engine/`, `distributed/`, `eplb/`)**: Continuous-batching scheduler, `EngineCore`, speculative verification orchestration, distributed bootstrap/SHM control plane, and cross-model dynamic expert load balancing (`eplb`).
- **L5 (`protocol/`, `net/`, `frontends/`, `serve/`, `router/`)**: OpenAI and Anthropic HTTP/SSE codecs, `ninfer-serve`, and pure-CPU `ninfer-router`.

Hard boundary rules:
- `ninfer-router` must remain 100% pure CPU and must never link GPU, weight, engine, grammar, or media libraries (enforced by CMake `ninfer_assert_no_link_dependency`).
- L0 and L2–L5 must never include GPU runtime headers or vendor/private hardware identifiers.
- Public headers under `include/ninfer/` must remain clean of third-party implementation leakage and platform macros.

## Naming, Contracts & Lifecycle

- Keep cross-architecture abstractions named by semantic contract (e.g., `ngram`, `linear_attention`, `speculative`, `pd_transfer`), never by a single model or vendor alias.
- Every resource allocation, ownership transfer, synchronization point, and release must have one explicit owner. Asynchronous buffers, pages, and radix pins are recycled only after all local streams and remote P/D readers have retired.
- Do not retain obsolete internal compatibility shims, legacy version suffixes (`v2`), or dead fallback paths inside internal contracts. External protocol compatibility applies strictly to the public OpenAI and Anthropic HTTP/SSE APIs.
- Follow Conventional Commits with concise lowercase types. Commit messages, branch names, and trailers must never include AI tool names, model identifiers, or `Co-Authored-By` trailers.

## Testing & Numerical Verification

- Use doctest across `tests/unit_cpu/`, `tests/gpu/`, `tests/ops/`, and `tests/models/` to verify observable contracts, and pytest for Python tooling under `tools/` and `eval/`.
- Validate floating-point operators against independent mathematical references (FP64/FP32) and explicit numerical tolerances on real production paths.
- Floating-point arithmetic is non-associative across batch shapes, reduction orders, parallel sharding, and execution paths. Never require end-to-end bit-exactness or greedy token-for-token identity across distinct execution paths; enforce exact equality only for integer/index/byte-transport contracts.
- Avoid white-box mirror tests that replicate private helpers or internal branches; append new cases to existing data-driven test tables rather than creating one file per bug or shape; do not duplicate shared-layer tests inside individual model directories.

## Performance & Benchmarking Discipline

- Verify measurement validity before optimizing: ensure cache state, in-place state resets, synchronization boundaries, and clock/power conditions match real production physics. Investigate any super-roofline or physically inconsistent result immediately.
- Operator benchmarks call only public `include/ninfer/ops/` interfaces and default to cold-cache measurements (flushing LLC and resetting mutated state between timed calls); explicitly label any hot-cache probe.
- Anchor performance acceptance against measured target hardware rooflines (bandwidth / compute `RF%`) alongside zero-regression checks across the full continuous dynamic axis (`T`, `B`, `W`, `L`)—never optimize only for isolated benchmark points or hide regressions behind averages.
- Keep cost-model parameters physically valid (e.g., efficiency factors `<= 1.0`).
- Engine benchmarks evaluate Prefill (cold and prefix-hit) and Decode separately, excluding prefill time and speculative acceptance variance when reporting per-step decode latency at exact batch size `B`.

## Documentation & Workspace Hygiene

- Keep a single authoritative source for each stable rule or contract; verify all documentation links and code symbols remain valid as code evolves.
- Use portable paths in shared configs, docs, and tests—never hardcode personal home directories or machine-specific paths.
- Place temporary scratch files under `.agent-tmp/<task>/` (cleaned up on completion) and explicit retained outputs under `out/`.
