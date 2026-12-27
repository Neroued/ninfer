# Distributed Execution, Communication & P/D Disaggregation

NInfer scales one pure-CPU execution core and one set of platform-agnostic model programs from a single GPU to multi-node coupled domains and disaggregated Prefill/Decode (P/D) pools. Multi-rank coordination is split cleanly into four orthogonal contracts: a pure-CPU nine-axis topology and declarative sharding model, a two-tier host control plane, three open L1 communication registries, and a pull-only P/D data plane with compiled cross-topology remapping.

This document explains NInfer's parallelism grid and domain partitioning, hierarchical control plane and cluster launch modes, collective/pipeline/MoE registries, disaggregated P/D protocol, heterogeneous remapping and multi-backend negotiation, and failure isolation guarantees. For the overall five-layer structure see [layered-architecture.md](layered-architecture.md). Context memory arenas and union-of-all-readers retirement live in [context-storage.md](context-storage.md); real-time step scheduling lives in [engine-and-scheduling.md](engine-and-scheduling.md); cluster routing and external APIs live in [serving-and-router.md](serving-and-router.md); speculative execution lives in [speculative-decoding.md](speculative-decoding.md); dynamic expert balancing lives in [eplb.md](eplb.md); platform communication plugin authoring lives in [op-and-platform-extension.md](op-and-platform-extension.md); and cluster TOML schemas live in [../configuration.md](../configuration.md).

---

## 1. Design Principles

Four principles govern NInfer's distributed architecture:

1. **One Coupled Domain, One Scheduling Owner**: Every communication domain coupled by shared collectives—such as data-parallel replicas sharing expert parallelism or vocabulary sharding—has exactly one scheduling owner (`EngineCore`). Independent replicas run as separate engine instances orchestrated upstream by `ninfer-router`, keeping collective boundaries explicit and fault domains small.
2. **Two-Tier Orthogonal Parallelism & Declarative Sharding**: Physical grid axes determine world size, while stage-internal subsystem views reuse those same ranks without multiplying rank counts. Models declare per-tensor sharding intent rather than hand-coding rank arithmetic, ensuring exact-once weight ownership and quantization-block alignment across arbitrary grids.
3. **Open L1 Communication Registries Without Upward Probing**: Collectives, distributed MoE backends, and P/D arena transfers register through open L1 plugin registries and validate upfront requirements at startup. Upper layers express semantic intent directly; explicit backend overrides fail fast instead of silently downgrading.
4. **Pull-Only Disaggregation with Topological & Memory Safety**: Disaggregated Decode instances pull only missing KV prefix blocks and terminal recurrent state directly from Prefill's registered Zone-3 arenas through compiled 1D/2D remap plans, committing tokens to clients only after import completes (`AfterImport`) and quarantining pages whenever remote RDMA/DMA retirement is unproven.

---

## 2. Two-Tier Nine-Axis Parallelism & Declarative Sharding

`ParallelConfig` separates physical rank allocation from stage-internal collective views (`ParallelAxis`), compiling into an immutable `ExecutionTopology`:

| Tier | Axes | Rank Semantics |
|---|---|---|
| **Tier 1 · Physical Grid** | `Dp`, `Pp`, `Pcp`, `Tp` | Defines total world size (product of the four axes), ordering ranks by data-parallel replica, pipeline stage, prefill context shard, and tensor shard. |
| **Tier 2 · Stage-Internal Views** | `Dcp`, `KvCp`, `Sp`, `Ep`, `Etp`, `VocabTp` | Reuses existing ranks inside each pipeline stage without multiplying world size: decode context parallelism subdivides tensor parallelism (giving combined KV context sharding across prefill and decode); sequence parallelism partitions activations across prefill-context and tensor ranks; expert and expert-tensor parallelism form a 2D MoE grid (auto-resolving expert-tensor width when tensor width divides evenly by expert count); vocabulary parallelism shards output heads, grammar masks, and sampling reductions (defaulting to tensor parallelism while input token embeddings replicate on consuming stages). |

- **Domain Partitioning & Group Deduplication**: `ExecutionTopology` partitions replicas into `ExecutionDomainTopology` units—coupled expert or vocabulary parallelism merges sharing replicas into one domain, whereas decoupled data parallelism assigns one replica per domain. Named communication roles resolve to deduplicated `GroupDescription` entries keyed by usage, stream domain, and membership, tagged with a `GroupFabricProfile` distinguishing intra-node high-speed links, intra-clique fabrics, inter-clique RDMA, and host shared memory. A deterministic cluster digest (`compute_topology_digest`) verifies topology agreement across all ranks at startup.
- **Exact Minimax Pipeline Partitioning**: For pipeline parallelism, `plan_balanced_stage_layers` (with compute-weighted variants for heterogeneous dense and MoE stacks) computes optimal contiguous stage-layer partitions via dynamic programming, balancing per-stage layer weights together with stage-0 embedding and final-stage output-head costs.
- **Declarative Weight Sharding**: Model definitions describe every parameter through a `ShardingRule` covering replication, row/column and fused-segment slicing, grouped-query head replication, stage ownership, 2D expert-and-tensor slicing, and custom assembly. `plan_rank_weights` materializes each rank's exact local slices, enforces exact-once parameter coverage, aligns slice boundaries to quantization group sizes, and accepts dynamic expert placement maps for [eplb.md](eplb.md).

---

## 3. Two-Tier Multi-Rank Control Plane & Cluster Launch

Multi-rank step dispatch scales cleanly across nodes without multiplying leader fan-out sockets or host copies:

```mermaid
flowchart TB
    subgraph N0["Leader Node (Node 0)"]
        RT["EngineRuntime RT Thread"]
        DRV["DistributedExecutionDriver"]
        R0["Rank 0 ExecutionBackend\n(In-Process)"]
        SHM0["ShmControlBus\n(memfd Broadcast Slab + SPSC Rings + eventfd)"]
        W0["Local ninfer-worker Ranks"]
        BOOT["BootstrapCoordinator\n(TCP Rendezvous + Spec Push + Digest Check)"]
        MED["MediaTransferHub\n(Out-of-Band Vision Streams)"]
    end

    subgraph N1["Remote Worker Node (Node k)"]
        PRX["NodeProxy\n(1 Persistent 12B Mux Session per Node)"]
        SHM1["Node-Local ShmControlBus"]
        W1["Remote ninfer-worker Ranks"]
        MEDC["MediaTransferClient\n(Per-DP Producer)"]
    end

    RT --> DRV
    DRV --> R0
    DRV --> SHM0
    SHM0 <-->|"Zero-Copy Slab + SPSC + Liveness"| W0
    DRV <-->|"12B Aligned Mux Session"| PRX
    PRX --> SHM1
    SHM1 <--> W1
    BOOT -.->|"Startup Rendezvous & Group Endpoints"| W0
    BOOT -.->|"NodeProxy Plan & Group Endpoints"| PRX
    MED <-.->|"Chunked Multimodal Payloads"| MEDC
```

- **Intra-Node `ShmControlBus`**: Rank 0 executes in-process while local sibling ranks communicate through anonymous `memfd` shared memory—leaving no filesystem artifacts after an abrupt crash. Shared step envelopes are written once into a read-only broadcast slab while per-rank deltas travel over cache-line-aligned lock-free SPSC rings with `eventfd` doorbells and Unix socketpair liveness handles. Ring and slab capacities size dynamically from batch, speculative verify width, and vocabulary geometry.
- **Cross-Node `HierarchicalControlBus` & `NodeProxy`**: Across nodes, the leader transmits one combined envelope per remote node over a persistent 12-byte aligned Mux session. Each remote `NodeProxy` fans out the payload locally through its own `ShmControlBus` and relays worker acknowledgements back, keeping leader serialization and network fan-out proportional to node count rather than rank count.
- **Bootstrap & Three Launch Modes**: `BootstrapCoordinator` coordinates startup over TCP—distributing the authoritative `WorkerRuntimeSpec` (including optional per-node artifact overrides), verifying the topology digest, exchanging per-group transport endpoints, and running startup barriers. `ProcessLauncher` supports three uniform `ClusterLauncherKind` modes—local single-node workers (with Unix descriptor passing), leader-driven SSH remote proxies, and external orchestrator registration (Kubernetes, Slurm, or systemd)—all wired through the same `DistributedExecutionDriver`.
- **Out-of-Band Multimodal Streaming**: `MediaTransferHub` streams decoded visual payloads over dedicated per-replica Mux channels, keeping large multimodal frames off the latency-sensitive step control bus.

---

## 4. Open L1 Communication Registries

L1 exposes three target-extensible communication registries behind uniform platform-agnostic headers (`include/ninfer/comm/`):

### Collectives (`CommBackendRegistry` & `CollectiveGroup`)

- **Upfront Requirement Validation**: Models declare all required collective operations, peer exchanges, and device-driven variable-length All-to-All bounds in `GroupRequirements`. `CommBackendRegistry` selects the highest-priority compatible plugin under automatic policy or matches an exact plugin under explicit `CommSelectionPolicy`, rejecting unsupported combinations at startup without runtime capability probing.
- **Graph-Capturable Execution & Symmetric Windows**: After two-phase endpoint exchange, groups execute fixed collectives, peer transfers, and device-driven variable-length All-to-All (`DeviceVarlenAllToAll`) with execution hints for graph capture and compute-stream overlap. Pre-registered transport buffers use RAII `ScopedSymmetricWindow` handles, providing GPU-addressable host-pinned aliases on unified-memory targets for zero-bounce RDMA.

### Pipeline Stage Channels (`PpStageLink`)

- **Cross-Stream Event Pipelining**: `PpStageLink` provides a transport-agnostic multi-slot channel on `StreamDomain::Pipeline` backed by pre-registered symmetric slots. Cross-stream ordering between compute and pipeline streams uses device completion events rather than host synchronization, supporting zero-copy direct transfers, multi-field packed frames, and single-field workspace borrowing.

### Distributed MoE (`MoeBackendRegistry` & `MoeBackend`)

- **Unified Single-GPU, Offload & 2D EP/ETP Contract**: Every MoE layer targets `MoeBackend` parameterized by `MoeTopologySpec` and `MoeDispatchInput`. Registered plugins cover local resident execution (including expert-tensor parallelism with direct ReduceScatter under sequence parallelism), host-offload paging with two-phase segmented graphs, variable-length All-to-All dispatch/combine (supporting compressed wire formats and shared-expert compute overlap), and dense AllGather/ReduceScatter (with a single-AllReduce fast path when inputs are replicated across expert-parallel ranks).
- **Graph-Safe Participation & Overflow Accounting**: Idle peers in coupled domains participate cleanly with `StepMode::ZeroSource` ownership. During graph replay, host-syncing readbacks are suppressed and post-step capacity checks read device-latched `MoeOverflowResult`, while live expert-table views remain pointer-stable for lockstep [eplb.md](eplb.md) migrations.

---

## 5. Disaggregated Prefill/Decode (P/D) Architecture

NInfer implements **Pull-Only P/D disaggregation** with atomic **`AfterImport`** handoff coordinated between `ninfer-router` and instance `EngineRuntime` loops:

```mermaid
sequenceDiagram
    participant C as Client
    participant R as ninfer-router
    participant P as Prefill Instance
    participant D as Decode Instance

    C->>R: Inference Request
    R->>P: Execute Prefill (PrefillOnly)
    P->>P: Run Prompt, Pin Export Lease, Sample First Token
    P-->>R: First Token + PdContextManifest + Export Lease ID
    Note over R: Hold First Token (AfterImport Barrier)
    R->>D: Start Import (Prompt + First Token + Manifest + Lease)
    D->>D: Match Local Prefix, Allocate Missing Pages, Compile/Lookup PdRemapPlan
    D->>P: Pull Delta Pages + Terminal StateImage (PdTransferHub)
    P-->>D: Direct Zone-3 DMA / RDMA Transfer Complete
    D->>D: Publish Prefix, Adopt Zero-Copy into Decoding
    D-->>R: PD Imported Event
    R-->>C: Stream First Token (Committed)
    R->>P: Release Export Lease
    D-->>R: Stream Subsequent Tokens
    R-->>C: Stream Subsequent Tokens
```

- **Why Pull-Only + `AfterImport`**: Decode initiates every data transfer after allocating local destination pages, eliminating remote destination management and receiver-side buffer overruns on Prefill. Holding the first token until Decode emits its imported event guarantees clients never observe a first token followed by an unrecoverable transfer failure; if Decode import fails, the router can safely abort or recover before any output leaves the cluster.
- **Replica Selection on Multi-Replica Decode**: When Decode spans a coupled multi-replica domain and no explicit replica pin is supplied, `EngineRuntime` chooses the replica with the lowest peak **non-evictable** working-set utilization (pinned, retiring, and quarantined memory across all context-parallel shards)—avoiding misrouting away from replicas that merely hold reclaimable cold prefix cache. Out-of-range explicit replica pins fail fast at the engine boundary.

---

## 6. Heterogeneous Remapping & Multi-Backend Transfer Hub

### Topology- & Schema-Agnostic Remap (`compile_pd_remap` & `materialize_pd_transfers`)

Prefill and Decode pools routinely run incompatible parallelisms (for example, pipeline-parallel Prefill feeding data- and expert-parallel Decode) and may differ in speculative draft heads:

- **Instance Layout & Compatibility Contract**: Each instance exports a compact binary `PdInstanceLayout` recording its `ExecutionTopology`, logical and draft ABI fingerprints, block size, and per-rank `PdEndpointLayout` descriptions covering paged tracks and recurrent state fields. Scanning across all ranks of a replica supports asymmetric pipeline layouts where optional draft tracks live exclusively on the final stage.
- **Compiled `PdRemapPlan`**: `compile_pd_remap` validates ABI compatibility and compiles a cached, block-phase-indexed transfer schedule covering arbitrary pipeline, tensor, data, and context parallelism mismatches. It preserves 2D pitched multi-segment state slices across changing tensor parallelism, collapses compatible slices into contiguous 1D copies, skips replayable bounded state (`StatePersistence::ExactBoundedReplay`) cleanly, and omits optional draft tracks whenever draft ABIs do not match.
- **Prefix-Delta Materialization**: Per request, `materialize_pd_transfers` intersects Decode's local Radix prefix hits against Prefill's run-length-encoded `PdContextManifest`, skipping every already-resident prefix block, addressing each source recurrent state slice via the source rank's exact KV context-parallel coordinate, and coalescing adjacent byte ranges per rank and tier pair.

### 1-RTT Multi-Backend Negotiation (`TransferBackendRegistry` & `PdTransferHub`)

Each rank owns a `PdTransferHub` registering its Zone-3 device arena and optional host-pinned arena across configured `TransferBackend` plugins (such as intra-node direct IPC, GPUDirect RDMA, host-staged RDMA, and TCP):

- **1-RTT Per-Peer Negotiation**: Peers exchange transport capability summaries and negotiate the highest-priority mutually available backend per `(PdPeerHandle, StorageTier)` in one round trip (client offer, server accept, client connect). Incarnation epochs embedded in `PdPeerHandle` prevent stale connection reuse across restarts.
- **Explicit Policy & Unified Memory Safety**: Automatic backend policy selects each platform's highest-priority supported transport, whereas an explicit backend list enforces strict selection without silent downgrade. Staged RDMA pools auto-size from the target's `DeviceMemoryProfile` so discrete and unified-memory hosts maintain deterministic memory headroom.

---

## 7. Failure Isolation, Quarantine & Safe Retirement

Distributed execution preserves strict failure-domain boundaries across both control and data planes:

- **Immediate Control-Plane Liveness & Clean Teardown**: Intra-node workers monitor leader and peer health via Unix socketpair hang-up detection, while cross-node sessions detect node Mux disconnects immediately. Any startup fault aborts the `BootstrapCoordinator` so peer ranks never hang on rendezvous barriers, and `ProcessLauncher` tears down entire child process groups cleanly with zero orphaned workers.
- **Collective Failure Latching**: `CollectiveGroup` latches asynchronous transport errors so failures surface even during captured graph replay; group shutdown aborts active peers before waiting for outstanding streams to drain so teardown remains bounded.
- **P/D Quarantine & Bounded Drain**: If an asynchronous P/D pull fails without confirmed remote retirement, `ContextStore` marks affected destination pages `Quarantined` and refuses to reallocate them until bounded peer teardown returns `InboundDrainStatus::Drained`. This guarantees an in-flight remote RDMA or DMA writer can never corrupt subsequently allocated KV slots.
- **Union-of-All-Readers Export Leases**: Prefill export leases participate directly in `ContextStore`'s reader retirement rules (see [context-storage.md](context-storage.md)): slabs referenced by an active lease remain pinned against eviction or compaction until Decode explicitly releases the lease or its safety deadline expires.
