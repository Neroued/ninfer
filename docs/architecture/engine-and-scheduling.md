# Real-Time Engine & Continuous-Batching Scheduler

NInfer runs continuous batching, multi-flight GPU pipelining, asynchronous request preparation, and multi-replica collective coordination inside a pure-CPU real-time core (`EngineCore`) hosted by an event-driven runtime (`EngineRuntime`). Decoupling step scheduling from concrete model math lets one deterministic engine drive single-GPU hosts, multi-stage pipelines, coupled data- and expert-parallel domains, and disaggregated prefill/decode pools uniformly.

This document explains NInfer's L4 threading and wakeup model, request lifecycle and replica placement, single-replica and coupled-domain scheduling policies, `FlightWindow` pipelining modes, off-thread preparation and two-phase host decisions, memory-pressure preemption, and operational fault isolation. For the overall five-layer structure see [layered-architecture.md](layered-architecture.md). Context memory ownership and host tiering live in [context-storage.md](context-storage.md); multi-rank transport and P/D protocols live in [distributed-and-pd.md](distributed-and-pd.md); serving and cluster orchestration live in [serving-and-router.md](serving-and-router.md); speculative verification lives in [speculative-decoding.md](speculative-decoding.md); expert load balancing lives in [eplb.md](eplb.md); and user-facing scheduler options live in [../configuration.md](../configuration.md).

---

## 1. Design Principles

Four principles govern the L4 execution engine:

1. **Single-Writer Real-Time Determinism**: All mutable engine state—request tables, per-replica `ContextStore` metadata, `FlightWindow` state, and P/D coordination tables—belongs exclusively to the real-time (RT) thread. Eliminating data-plane locks keeps host step overhead predictable and allows `EngineCore` to run deterministically in pure-CPU tests.
2. **One Scheduling Owner per Coupled Domain**: Every coupled collective group (such as data-parallel replicas sharing expert parallelism or vocabulary sharding) has a single `DomainPlanner` issuing synchronized `CollectiveEnvelope` steps. Independent instances run separate engines coordinated upstream by `ninfer-router`.
3. **Graph-Preserving, Fairness-Bounded Waves**: Continuous batching balances TTFT, ITL, and GPU saturation without breaking captured device execution graphs. Coupled domains default to homogeneous Decode and Prefill waves with aligned graph buckets and bidirectional anti-starvation guards.
4. **Non-Blocking Preparation with Symmetric Wakeup**: Heavy CPU and I/O work—constrained grammar compilation, multimodal decoding, and host-tier DMA—runs on dedicated background lanes communicating with the RT loop through lock-free queues and symmetric event wakeups.

---

## 2. Execution Threading Model & Control Plane

`EngineRuntime` isolates `EngineCore` inside a strict actor-style threading topology:

```mermaid
flowchart LR
    CALLERS["Ingress Threads\n(HTTP Server / Mux / Bench)"]

    subgraph RT["EngineRuntime RT Thread (Single Writer, Lock-Free Data Plane)"]
        CMD["Ingress Command Queue\n(submit / cancel / refit / role / PD)"]
        CORE["EngineCore\nRequest Registry + StepScheduler\nDomainPlanner + FlightWindow + Watchdog"]
        STORES["Per-Replica & Per-CP\nContextStore Metadata"]
        PD["PdCoordinator\nExport Leases & Remap Pulls"]
        SNAP["EngineRuntimeSnapshot\n(Published Periodically & on Change)"]
    end

    subgraph AUX["Asynchronous Off-Thread Lanes"]
        BG["AsyncBackgroundPlane\nSpscRing + HostTransferPacer\n(Promote > Demote)"]
        MEDIA["Media Worker Pool\nLookahead Vision Preparation"]
        GRAM["Grammar Worker Pool\nAsync Constraint Compilation"]
    end

    MUX["TransferDispatchMux\nDisjoint Completion Routing"]
    BE["model::ExecutionBackend\n(Local GPU or Multi-Rank Driver)"]

    CALLERS -->|"Command Queue + Wakeup"| CMD
    CMD --> CORE
    CORE --> STORES
    CORE -->|"Step Envelopes / Completions"| BE
    CORE <-->|"SpscRing + Wakeup"| BG
    CORE <-->|"Async Wakeup"| MEDIA
    CORE <-->|"Async Wakeup"| GRAM
    BG --> MUX
    PD --> MUX
    RT --> SNAP
    SNAP -.->|"Published State (/ready, /obs/snapshot, /metrics)"| CALLERS
```

- **RT-Exclusive Single Writer**: External callers enqueue typed commands (submit, cancel, role switch, weight refit, P/D lease/import, host demotion) into an ingress queue and signal the RT thread. Each tick drains queued commands in one swap and drives all engine, context, and P/D state transitions without acquiring further locks.
- **Disjoint Transfer Multiplexing**: When host-tier DMA and P/D disaggregation share one underlying `TransferSubmitter`, `TransferDispatchMux` partitions transfer ID spaces and demultiplexes completions cleanly across `PdCoordinator` and `AsyncBackgroundPlane` so neither lane can steal the other's completions.
- **Active-Flight Yield vs. Symmetric Idle Wakeup**: While device steps or remote P/D pulls are in flight, the RT loop yields immediately so overlapped and speculative steps launch without kernel sleep slack. When idle, it waits on one condition variable woken symmetrically by every asynchronous producer—incoming commands, multimodal readiness, grammar readiness, and completed host-tier transfers (`AsyncBackgroundPlane`).

### Engine observations

The runtime publishes health, role, cumulative counters, host transfer pacing and per-replica, per-context-parallel shard accounting in `EngineRuntimeSnapshot`. The serving layer uses `ninfer::obs` to sum bytes across shards before computing pressure and occupancy. Evictable pages count toward live occupancy and remain available for allocation. The lifetime maximum tracks sampled pressure.

On each commit, `EngineCore` increments `decode_steps` once if the step contains decode or verification work, and adds the number of such rows to `decode_row_rounds`. The Serve observer feeds `obs::StepMetricsTable` on the engine thread. It keeps separate prefill, decode, speculative verification and mixed buckets, sharing a single commit cursor to account for overlap. Only decode and verification steps enter `decode_by_batch`. Consecutive uninterrupted pure steps at the same batch size provide steady cadence samples.

`EngineRuntime::set_step_timing_enabled` applies changes on the engine thread and resets the observer’s 256-sample timing window. With timing enabled, distributed step outcomes supply the maximum and minimum measured rank activity for the GPU skew summary. Readers take snapshots of the table using a sequence counter. HTTP serialization stays off the scheduling thread.

---

## 3. Request Lifecycle, Admission Control & Replica Placement

Every request moves through explicit `RequestPhase` states tracked in `EngineCore`:

```mermaid
stateDiagram
    [*] --> Queued: submit
    Queued --> Promoting: Cost-gated Host prefix hit
    Promoting --> Prefilling: Host promote complete
    Queued --> Prefilling: Device or cold admission
    Queued --> Decoding: Full prefix / PD ready
    [*] --> Decoding: Zero-copy PD adoption
    Prefilling --> PreparingVision: Waiting on multimodal unit
    PreparingVision --> Prefilling: Vision features ready
    Prefilling --> Decoding: Prompt & bounded replay done
    Prefilling --> PreemptedRecovery: KV pressure victim (Unified)
    Decoding --> PreemptedRecovery: KV pressure victim (Unified)
    PreemptedRecovery --> Prefilling: Priority re-admission
    Queued --> Cancelled: Cancel or queue timeout
    Promoting --> Cancelled: Cancel
    Prefilling --> Completed: PrefillOnly export / max output
    Decoding --> Completed: EOS / stop / max output
    Prefilling --> Failed: Error / fatal backend / OOM (DecodeOnly)
    Decoding --> Failed: Error / fatal backend / OOM (DecodeOnly)
```

- **Bounded Admission & Anti-Spin Gating**: Request submission enforces token-domain validity, multimodal unit ceilings, pending request/token limits, and queue expiration before admission. When a replica lacks capacity for the head of its pending queue, it records the current allocation epoch across its CP shards and skips redundant admission attempts until a release, eviction, or transfer advances that epoch.
- **Zero-Copy P/D Adoption**: Disaggregated Decode instances adopt already-imported P/D sequences straight into `Decoding` with their allocated page tables, row binding, and optional draft context—avoiding duplicate prefix hashing or context copies.
- **Role-Aware Multi-Replica Placement**: When a domain hosts multiple replicas without an explicit replica pin, placement combines three guards:
  1. *Non-Evictable KV Safety Filter*: Excludes replicas under heavy non-evictable working-set pressure (pinned, retiring, and quarantined memory—never counting reclaimable cold prefix cache) whenever healthier peers are available.
  2. *Single-Pass Prefix Reuse*: Under `PrefillOnly` and `Unified` roles with prefix caching enabled, prompt prefix keys are computed once during replica selection (valuing device hits above host-only hits) and handed directly to admission, invalidating automatically if a weight refit advances the namespace before admission.
  3. *Role-Matched Objective*: `PrefillOnly` minimizes total pending and new prefill tokens; `DecodeOnly` minimizes active request load while preserving current coupled graph buckets; `Unified` balances prefix reuse savings against decode concurrency cost, graph-bucket bump overhead, and an active-decode skew guard for long outputs.

---

## 4. Single-Replica & Coupled-Domain Step Scheduling

Scheduling splits into two stages: `StepScheduler` constructs a per-replica `ReplicaOffer` (ordering, prefill chunking, and eligibility), and `DomainPlanner` reconciles offers across the domain into one `CollectiveEnvelope`.

### Orthogonal Policy Axes (`SchedulerPolicy`)

| Axis | Modes | Architectural Role |
|---|---|---|
| **Ordering (`OrderPolicy`)** | `Fcfs`, `SrptAging`, `Auto` | `Auto` selects `Fcfs` on single-stage deployments and `SrptAging` on multi-stage pipelines. Aging prevents long prompts from starving under shortest-remaining-prefill ordering, while preempted recovery sequences always precede ordinary prefills. |
| **Token Budget (`BudgetPolicy`)** | `Fixed`, `WaveAdaptive`, `ItlSloGuard` | Caps per-step prefill tokens; `ItlSloGuard` tightens prefill chunks while active Decode sequences exist; `WaveAdaptive` adapts chunk size to concurrency and pipeline depth. |
| **Batch Shape (`BatchShapePolicy`)** | `GraphBucketFirst`, `MixedPacked` | `GraphBucketFirst` keeps pure-Decode steps on captured execution graphs; `MixedPacked` permits packing waiting prefill tokens alongside Decode rows on eager non-speculative single-replica or adaptive-hybrid steps. |

### Flow-Shop Pipeline Chunking & Unit Atomicity

- **Adaptive Pipeline Sizing**: Under pipeline parallelism (`P > 1`), prefill chunking balances pipeline bubble overhead against per-stage compute via a flow-shop trade-off between total remaining work, per-stage overhead, and pipeline depth. Sustained busy bursts ramp up toward the full prefill budget, while lighter arrivals floor at a block-aligned minimum quantum and snap cleanly to a near-matching head sequence to avoid tiny trailing micro-batches.
- **Checkpoint & Vision Atomicity**: Chunk boundaries honor planned recurrent-state checkpoint offsets and never split inside a multimodal unit—either deferring a boundary-straddling vision unit cleanly when most of the step budget is already filled, or rounding up to include the unit atomically.

### Bidirectional Fairness & Coupled-Domain Waves

When both Prefill and Decode work are ready, `DomainPlanner` enforces bidirectional fairness: waiting Prefills break through after a bounded number of Decode steps, while large Prefill injections grant proportional Decode credit so Decode ITL recovers smoothly; conversely, consecutive Prefill waves are capped whenever active Decode sequences exist.

Across coupled collective domains, `CoupledStepMode` governs cross-replica alignment:
- **`CoupledStepMode::Homogeneous` (Default)**: Aligns all replicas onto either a pure-Decode wave or a pure-Prefill wave so captured execution graphs and unified speculative verify widths remain intact. Pure Prefill bursts run at full chunk capacity, mixed arrivals tighten Prefill chunks to protect Decode ITL, and idle peers participate with graph-safe `StepMode::ZeroSource` commands carrying identical collective geometry.
- **`CoupledStepMode::AdaptiveHybrid`**: Allows eager hybrid waves where replicas run Prefill and Decode concurrently under bounded prefill caps and per-replica fairness tracking.

Before submission, collective geometry alignment unifies `verify_width`, padded token geometry, and vocabulary reduction mode across every command in the `CollectiveEnvelope`.

---

## 5. Multi-Flight Pipelining (`FlightWindow`)

`FlightWindow` bounds concurrent in-flight device steps according to topology and speculative mode:

| `FlightMode` | Condition | In-Flight Bound | Execution Semantics |
|---|---|---|---|
| **`OverlapDepth1`** | Single stage, non-speculative | `2` (overlap on) or `1` | Overlaps authoritative Decode step `k` with optimistic step `k + 1` to hide host scheduling and synchronization latency. |
| **`SpeculativeFourStage`** | Single stage, speculative | `1` (or `2` with retirement overlap) | Executes variable-length draft-verify transactions, optionally overlapping next-step execution with prior device retirement. |
| **`PipelineMicroBatch`** | Multi-stage pipeline (`P > 1`) | `P + 2` | Sustains all `P` stages with dual-frontier Prefill and disjoint Decode micro-batches. |

- **Optimistic Overlap & Atomic Rollback (`OverlapDepth1`)**: A second pure-Decode flight launches optimistically using step `k`'s device-resident output token only when the active Decode set is unchanged, no joiners or fairness switches are pending, and tail blocks secure without preemption. If any sequence in step `k` terminates, cancels, or fails grammar validation, the engine marks step `k + 1` for domain-wide discard on completion, rolls back tentative KV and state metadata, and anchors every release fence above the highest in-flight step touching that replica.
- **Retirement Overlap (`SpeculativeFourStage`)**: Because speculative verification commits a variable number of tokens, logical commitment stays one transaction at a time. On durable-state models without host tiering, separating token-authority completion from full device retirement allows the next speculative step to launch immediately after logical commit while the retiring flight remains tracked for slot ownership, drain, watchdog, and retirement fences.
- **Dual-Frontier Pipeline (`PipelineMicroBatch`)**: Each sequence tracks both a retired frontier and an ahead-of-retirement scheduled frontier so one long prompt can keep up to `P + 1` consecutive chunks in flight across pipeline stages simultaneously. Active Decode sequences split into disjoint micro-batches to keep all stages busy without overlapping a single sequence's own KV updates.
- **Maintenance Launches**: When pending `ContextStepPatch` operations or P/D import compactions accumulate while no compute step launches, the engine dispatches lightweight `StepMode::ZeroSource` maintenance envelopes so copies and retirement fences drain promptly.

---

## 6. Off-Thread Preparation & Two-Phase Host Decisions

Three CPU-heavy workloads run off the RT loop so GPU step cadence stays unblocked:

1. **Non-Blocking Grammar Compilation**: Structured output constraints compile asynchronously on the grammar worker pool. While compilation is pending, Prefill still advances right up to the final pre-sampling token (never splitting inside a multimodal unit), pausing only before sampling the first constrained token.
2. **Two-Phase Host Decisions**: Steps requiring host-side grammar filtering or verification feedback track pending host decisions on the in-flight step. When the device signals a decision boundary (including split-head sampling under optimistic overlap), the RT loop resolves masks and selection on CPU and returns the decision to the backend; retirement and rollback fences wait until all pending decisions settle.
3. **Multimodal Lookahead (`VisionWindow`)**: Multimodal requests decode and preprocess visual units asynchronously ahead of the scheduled prefill frontier. A sequence reaching an unready unit parks locally in `PreparingVision` without stalling sibling sequences, and on multi-rank deployments streams payloads over the configured `VisionTransfer` channel.

---

## 7. Preemption, Operational Control & Fault Isolation

- **Role-Aware Recompute Preemption**: When tail allocation fails after zero-loss eviction and waterline retraction are exhausted, `ServingRole::Unified` preempts the newest low-investment victim, preserves its generated tokens, releases its context under the active in-flight fence, promotes it into high-priority `PreemptedRecovery`, and freezes new Prefills until recovery drains—eliminating preemption livelock. `ServingRole::DecodeOnly` fails starved sequences fast rather than injecting heavy recomputation into a disaggregated decode pool.
- **Hot Serving-Role Switch & Drained Weight Refit**: Role switches pause incompatible admissions and drain active incompatible work before flipping roles. Live weight refits serialize through a drain barrier (`pause_drain → refit_weights → resume`), advancing the weight generation so prefix namespaces partition cleanly without synchronous cache flushes.
- **Watchdog & Fatal-Error Latching**: `StallWatchdog` monitors the oldest in-flight step on every tick and flips `EngineRuntimeSnapshot` unhealthy on timeout so cluster routers evict traffic immediately. Any unrecoverable backend or distributed transport error latches a fatal state, closes admission, fails queued work cleanly, and retains pinned DMA arenas intact until teardown.
