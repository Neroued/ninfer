# Dynamic Expert Parallelism Load Balancing (EPLB)

Mixture-of-Experts (MoE) inference across Expert Parallelism (`EP > 1`) groups suffers from sharp skew when domain shifts, popular prompts, or long-context batches concentrate routed tokens on a subset of experts—leaving some ranks compute-bound on tail waves while peers sit idle at collective barriers. NInfer solves this with a cross-model, hardware-calibrated, zero-graph-recapture Expert Parallelism Load Balancing (EPLB) plane that observes live routing traffic, models hardware execution cost directly on the target GPU, migrates expert weights asynchronously over paced background transfers, and switches routing tables in strict lockstep without interrupting captured execution graphs.

This document explains NInfer's EPLB layering and pool specialization, placement invariants and graph-safe `ReplicaGated` routing, three-probe cold self-calibration and caching, dual-window observation and bounded incremental planning, paced background weight migration and lockstep execution, and operational boundaries. For the overall five-layer structure see [layered-architecture.md](layered-architecture.md). Device memory zones live in [context-storage.md](context-storage.md); `FlightWindow` pipelining lives in [engine-and-scheduling.md](engine-and-scheduling.md); EP collectives and `PdTransferHub` transport live in [distributed-and-pd.md](distributed-and-pd.md); cluster serving lives in [serving-and-router.md](serving-and-router.md); speculative verification lives in [speculative-decoding.md](speculative-decoding.md); model integration lives in [model-onboarding.md](model-onboarding.md); and user-facing EPLB options live in [../configuration.md](../configuration.md).

---

## 1. Design Philosophy & Layering

Four principles shape NInfer's EPLB subsystem:

1. **Physical Split Between Pure-CPU Policy & Device Runtime**: All statistical modeling, curve fitting, disk cache hashing, placement planning, routing-table packing, and leader lockstep coordination live in a pure-CPU library (`ninfer_eplb_core`) that enforces compile-time isolation from GPU runtimes and operators. Device calibration, hit-counter collection, slot packing, and weight transport live in a thin runtime layer (`ninfer_eplb`) bridged into every MoE model through a shared L2 host adapter and `GpuStepLifecycle`.
2. **Hardware-Measured Cost Over Analytical Guesses**: Real MoE kernels exhibit non-linear launch plateaus, wave-quantization steps, and tail-expert straggler effects that differ sharply across hardware architectures, quantization formats, and backend implementations. EPLB calibrates each distinct MoE layer shape directly on the target GPU rather than assuming idealized FLOP or bandwidth formulas.
3. **Zero Graph Recapture Under Live Migration**: Device pointers for expert banks, routing metadata, and active-token counters are allocated once at startup and remain constant for the lifetime of the model instance. Committing a new placement updates slot contents and device lookup tables in place on the compute stream before step replay—preserving captured `ExecutionGraph` instances without invalidation.
4. **Role-Aware Pool Specialization (`EplbMode` & `EplbPoolMode`)**: `EplbMode` supports explicit disable (`Off`), opportunistic activation whenever `EP > 1` (`Auto`), and strict opt-in (`On`). `EplbPoolMode` derives its optimization objective automatically from `ServingRole` (`Unified`, `PdPrefill`, or `PdDecode`) unless explicitly overridden, while cleanly rejecting incompatible combinations such as CPU host expert offloading.

---

## 2. Placement Invariants & Graph-Safe `ReplicaGated` Routing

### Primary-Slot-Balance Invariant (`EplbLayerPlacement`)

During model loading, each MoE layer reserves a fixed number of primary physical expert slots per EP rank plus a bounded number of extra replica slots (configured in `EplbConfig`) inside Zone 1 device weights. Every placement state satisfies the invariants checked by `validate_placement_invariants`:

- **Fixed Primary Partition**: Every logical expert owns exactly one primary slot inside the primary slot range of its owning EP rank, and every rank keeps its primary slot count invariant across all migrations. Primary slots move only via balanced 1-for-1 swaps (`EplbMoveKind::SwapPrimary`).
- **Bounded Replica Pool**: Hot experts may additionally occupy extra slots on remote ranks (`EplbMoveKind::Replicate`) and release them with zero weight movement when load cools (`EplbMoveKind::EvictReplica`).
- **Multi-Plane Slot Abstraction (`ExpertSlotPayload`)**: Regardless of quantization format or fused vs. split gate-up layout, every physical expert slot is described uniformly as a small fixed set of strided device planes (`ExpertSlotPlane` covering weight codes, auxiliary tables, scales, and matrix scalars). Because the transfer plane operates purely on opaque slot payloads, EPLB is completely agnostic to quantization format and model family.

### Token-Gated Replicas & Dual-Backend Bijection (`MoeLayerEplbView`)

Naively splitting a hot expert across multiple replicas helps compute-bound Prefill or high-concurrency batches, yet hurts low-concurrency Decode by multiplying redundant weight reads across ranks. NInfer resolves this tension through dynamic wake-threshold gating:

- **Progressive Replica Activation (`active_replica_count`)**: Each logical expert carries an ordered owner list (index 0 is primary, followed by replicas) and a calibrated token wake threshold. At the start of every step, `EplbRuntime` publishes the step's effective routed token count—clamped to the active MoE backend's chunk limit so chunked backends stay consistent—into a constant device scalar. Each routed token computes how many replicas are currently awake for its target expert and deterministically hashes to one active owner; at low token volume only the primary rank executes, while at high token volume replicas open progressively to split the tail wave.
- **Bit-Exact Parity Across MoE Backends**: `pack_layer_routing_tables` populates both the per-rank `ExpertSubsetKind::ReplicaGated` mask consumed by dense AllGather/ReduceScatter backends and the compact per-expert `EplbA2aHeader` plus owner-rank table consumed by variable-length All-to-All backends from the exact same `EplbLayerPlacement` and wake threshold. Both paths receive the pointer-stable `MoeLayerEplbView` via `MoeDispatchInput` and produce an identical token-to-rank bijection with zero dropped or duplicated tokens.

---

## 3. Three-Probe Cold Self-Calibration & Build-Scoped Caching

When `EplbRuntime` finalizes registered MoE layers at startup, it deduplicates layers by immutable `MoeLayerSignature` (covering weight formats, prepared storage layout tag, hidden and local intermediate dimensions, expert count, top-k, split vs. fused structure, and exact slot byte size) so homogeneous layers calibrate only once.

### Silent Multi-Rank Calibration & Three Black-Box Probes

To eliminate inter-rank power, memory-bus, or fabric interference during timing, peer ranks quiesce through the startup rendezvous while EP rank 0 executes `LayerCurveCalibrator` over real L1 routed MoE kernels using cold cache flushes and graph-timed execution:

| Probe | Controlled Measurement Axis | Fitted Model Output (`CalibratedCurve`) |
|---|---|---|
| **Probe A (Load & Occupancy Sweep)** | Sweeps active-expert counts across a fixed per-expert token anchor grid (`ThreeProbeMeasurements`). | Monotone per-expert latency curve (fitted via least-squares and isotonic regression) and the replication split threshold where marginal load escapes the low-occupancy plateau. |
| **Probe B (Equal-Token Slope Floor)** | Holds total routed tokens fixed while varying active expert count. | Marginal compute slope floor that anchors high-token tail extrapolation so heavy prefill batches never underestimate split gains. |
| **Probe C (Tail-Wave Straggler Stress)** | Pairs uniform background experts with a single hot straggler expert. | Relative-weighted non-negative fit (`fit_three_probe_curve`) for base launch overhead, linear per-token cost, and the tail-wave straggler multiplier. |

Once calibrated, EP rank 0 broadcasts the fitted `CalibratedCurve` across the EP group over the host exchange channel. Separately, `ExpertTransferChannel` warms staging rings and transport connections while probing conflict-free peer pairs across the group's highest locality tier to measure the actual single-slot migration tax (wire transfer plus memory-bus contention) used in ROI gating.

### Build-Scoped Disk Cache (`CalibCacheKey`)

Every calibrated curve is persisted atomically as JSON under a SHA-256 hash of `CalibCacheKey`, combining the GPU SKU fingerprint (device identity, compute capability, multiprocessor count, cache size, and clocks), EP and ETP dimensions, MoE backend name, `MoeLayerSignature`, and the executable's embedded build fingerprint. Subsequent restarts on the same binary and hardware configuration hit cache in microseconds, while kernel upgrades, clock changes, or topology shifts automatically invalidate stale entries.

---

## 4. Dual-Window Observation, Drift Detection & Bounded Incremental Planning

### Warmup Isolation & Non-Blocking Observation

- **Device-Side Telemetry**: Each MoE forward pass updates a constant-pointer `MoeHitCounter` (per-expert token hits and valid token counts) and records periodic sparse co-activation samples (`CoactivationTable`) to capture hot expert pairs that frequently fire together on the same token.
- **Warmup Isolation & Deferred Readback**: `GpuStepLifecycle` suppresses observation during startup graph warmup and clears all device counters before serving begins so synthetic warmup batches never pollute production placement. When a host drives multiple coupled ranks, `EplbRuntime` defers window readback and EP-group AllReduce aggregation until the compute stream retires, preventing window boundaries from stalling two-phase host decisions on sibling ranks.

### Dual-Regime Tracking, Shot-Noise Debiasing & Off-Thread Planning

- **Dual Step/Token Windows & Fast Drift Ring**: Observation windows close on whichever arrives first—a step count threshold or a routed-token budget—so both high-concurrency bursts and low-concurrency tails trigger timely updates. Under `EplbPoolMode::Unified`, `EplbRuntime` separates low-token and high-token steps into distinct exponentially smoothed traffic regimes so Decode efficiency and Prefill peak throughput are co-optimized together; disaggregated `PdPrefill` and `PdDecode` pools track a single specialized regime. A fast ring monitors back-layer routing cosine similarity after subtracting finite-sample Poisson shot noise, distinguishing genuine workload domain shifts from statistical jitter and accelerating adaptation only on real drift.
- **Bounded Incremental Planner (`plan_incremental_bounded`)**: Whenever a window closes, EP rank 0 submits an asynchronous planning job on a dedicated background thread (keeping the real-time execution thread completely non-blocking). For each layer, the planner evaluates expected cluster makespan (`evaluate_placement_makespan_us`) under the calibrated curve and exact `ReplicaGated` wake rules:
  1. **Zero-Transfer Eviction**: Releases replicas that have fallen below their wake utility (`EplbMoveKind::EvictReplica`) at zero wire cost.
  2. **Round-Aware Disjoint Matching**: Matches disjoint rank pairs into conflict-free parallel transfer rounds (`build_transfer_rounds`), considering both primary swaps (`SwapPrimary`, with co-activation separation tie-breaking) and wake-gated replication (`Replicate`, including direct replacement of cold occupied replica slots).
  3. **Amortized ROI & Multi-Layer Ranking**: Accepts a plan only when its amortized makespan reduction strictly exceeds the calibrated slot migration tax by the configured ROI margin (`IncrementalPlanOptions`). Accepted plans across all layers are queued in descending order of expected gain so the highest-impact layers migrate first.

---

## 5. Paced Background Data Plane & Strict Lockstep Execution

Expert migration separates bulk weight movement from atomic routing table publication through two cooperating components: `ExpertTransferChannel` (data plane) and `EplbLockstepCoordinator` (control plane).

```mermaid
flowchart TB
    OBS["Per-Step MoE Observation\nMoeHitCounter + CoactivationTable\n(EP AllReduce on Window Close)"]
    PLAN["EP Rank 0 Off-Thread Planner\nplan_incremental_bounded\nRanked EplbMigrationPlan Queue"]
    ACK["Piggybacked EplbAckState\non StepOutcome\n(Proposal / Ready / Failed)"]
    LEAD["Leader EplbLockstepCoordinator\nSingle-Plan-Per-EP-Group State Machine\n(Idempotent Across FlightWindow)"]
    DIR["Piggybacked EplbStepDirective\non CollectiveEnvelope\n(Launch / Commit / Abort)"]
    XFER["ExpertTransferChannel (Zone-2 Staging)\nPack -> Pull over PdTransferHub (IPC/RDMA/TCP)\nPer-Step Chunk Pacing -> Unpack"]
    PUB["Cross-Stream Unpack Fence\nIn-Place Update of MoeLayerEplbView &\nExpertBankDeviceView (Zero Graph Recapture)"]

    OBS --> PLAN
    PLAN --> ACK
    ACK --> LEAD
    LEAD --> DIR
    DIR -->|"Launch"| XFER
    XFER -->|"TransferJobStatus::Ready / Failed"| ACK
    DIR -->|"Commit"| PUB
    PUB -.->|"Next Step Replay"| OBS
```

### Pull-Only Paced Data Plane (`ExpertTransferChannel`)

- **Constant Zone-2 Staging & Transport Reuse**: Each rank allocates one fixed TX staging slot and a small bounded set of page-aligned RX staging slots in Zone 2, registering the staging arena with `PdTransferHub` so expert migration automatically inherits the cluster's fastest negotiated fabric (peer IPC, RDMA, or TCP) without duplicating transport stacks.
- **Single-Launch Pack/Unpack & Lock-Free Pairwise Handshaking**: `ExpertTransferChannel` packs all planes of a source physical slot into a contiguous packet with a single device launch, transfers chunks on a pull-only schedule paced per inference step (adapting default chunk aggressiveness between intra-node discrete GPUs and unified-memory or cross-node links), and unpacks directly into the destination physical slot. Parallel transfer rounds synchronize through lock-free pairwise monotonic ready/done signals rather than EP-wide host barriers, eliminating head-of-line stalls between unrelated rank pairs.

### Leader-Mediated Lockstep Protocol (`EplbLockstepCoordinator`)

- **Control-Plane Piggybacking**: `DistributedExecutionDriver` owns one `EplbLockstepCoordinator` across all EP groups. Rank 0 proposes queued plans—and every rank reports `TransferJobStatus::Ready` or `TransferJobStatus::Failed`—by piggybacking `EplbAckState` onto ordinary `StepOutcome` messages. The leader attaches `EplbStepDirective` (launch, commit, or abort) directly onto outgoing `CollectiveEnvelope` frames, keeping L4 `EngineCore` and the scheduler completely unaware of expert migrations.
- **Overlapping-Flight Idempotence & Atomic Switch**: Because multiple steps may overlap inside `FlightWindow`, `EplbLockstepCoordinator` tracks one active plan per EP group and deduplicates repeated acknowledgements idempotently. Only once every rank in the EP group reports readiness does the leader emit a lockstep commit directive for the next envelope. Before graph replay on that step, every rank inserts a device-side cross-stream fence waiting on its transfer stream's unpack completion and atomically publishes the updated `MoeLayerEplbView` and `ExpertBankDeviceView` slot mappings on the compute stream.
- **Two-Phase Shutdown Quiesce**: Before destroying exported Zone-2 arenas on teardown, `DistributedExecutionDriver` broadcasts a quiesce barrier invoking `quiesce_eplb_transfers` on `ExecutionBackend` so every rank drains outbound DMA reads and releases remote peer imports while peer arenas remain valid.

---

## 6. Observability & Operational Boundaries

- **Startup & Runtime Telemetry (`EplbRuntimeStats`)**: At startup, EP rank 0 logs a compact calibration summary (layer count, extra slots, calibration latency, cache hits and misses, fitted curve anchors, measured slot tax, and Zone-2 staging footprint). Runtime counters in `EplbRuntimeStats` track observed steps, slow windows, fast-ring drifts, proposed/committed/aborted plans, primary swaps, replica creations and evictions, slots transferred, and the latest drift cosine, surfaced on graceful server shutdown.
- **Graceful Degradation & Failure Isolation**:
  - **Calibration Disabled Without Cache**: Disabling online calibration in `EplbConfig` when no valid cache entry matches degrades cleanly to observation-only mode rather than planning with uncalibrated costs.
  - **Transport Failure Isolation**: Any rank encountering a transfer error reports the failed plan ID in `EplbAckState`; `EplbLockstepCoordinator` broadcasts a lockstep abort directive that cleans up staging state across the EP group while active routing tables remain untouched and serving continues uninterrupted.
  - **Scope Boundaries**: EPLB activates strictly for multi-rank EP groups (`EP > 1`) with resident device expert banks; single-rank EP runs with zero overhead, and CPU host expert offloading is mutually exclusive with EPLB by design.
