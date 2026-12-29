# Context Storage & Memory Architecture

NInfer separates context memory governance from device kernel execution so a single pure-CPU control plane (`context::ContextStore`) manages paged key-value caches, recurrent state images, prefix sharing, host tiering, and remote transfer safety across every model family and hardware target.

This document explains NInfer's static three-zone memory model, declarative polymorphic `ContextSchema`, bidirectional `ChunkArena`, prefix radix sharing and zero-copy state checkpointing, O(1) topology-consistent eviction, epoch-safe retirement, asynchronous host tiering, and the incremental execution bridge to GPU streams. For the overall five-layer structure see [layered-architecture.md](layered-architecture.md). Scheduling and preemption live in [engine-and-scheduling.md](engine-and-scheduling.md); cross-instance transfer protocols live in [distributed-and-pd.md](distributed-and-pd.md); speculative checkpoint rollback lives in [speculative-decoding.md](speculative-decoding.md); and memory configuration options live in [../configuration.md](../configuration.md).

---

## 1. Design Principles

Four principles govern how NInfer allocates memory and tracks sequence state:

1. **Static Three-Zone Ownership**: Startup planning partitions device and host pinned memory into three non-overlapping zones before serving starts. Steady-state steps execute against fixed arenas and deterministic table addresses, supporting captured device execution graphs and keeping host dispatch predictable.
2. **Pure-CPU Control Plane, Incremental Device Patch**: `ContextStore` owns all radix nodes, free-lists, page mappings, reference counts, and retirement fences on CPU. Mutations emit compact descriptors into a reusable `ContextStepPatch` that L1 applies atomically on the compute stream ahead of model kernels.
3. **One Unified Dynamic Pool for Heterogeneous Contexts**: Models that mix full-history KV caches, sliding-window KV caches, auxiliary draft/index tracks, and fixed-size recurrent states draw from a single bidirectional arena, allowing the split between paged KV capacity and recurrent state capacity to adapt fluidly to live traffic.
4. **Union-of-All-Readers Asynchronous Safety**: Physical pages, table rows, and radix pins are recycled only after every local stream (`compute`, `pipeline`, `transfer`) and every remote P/D reader has retired, eliminating GPU and RDMA use-after-free hazards by construction.

---

## 2. Static Three-Zone Memory Governance

Device memory and host pinned memory are planned through a single-anchor ledger (`StartupMemoryPlanner`) across three non-overlapping zones:

```mermaid
flowchart LR
    subgraph DEV["Device Memory Ceiling (Dedicated VRAM or Unified Physical Pool)"]
        Z1["Zone 1 · Model Weights\nWeightBank (Target-Packed)\nOptional MoE ExpertCache"]
        Z2["Zone 2 · Static Execution\nWorkspaceArena (Peak Transient)\nFixedAuxPool (Page Tables + Sequence Aux)\nStage-0 VisionOutputPool + Flight Staging"]
        COMM["Driver & Comm Retained\nMeasured by Snapshot Delta\n+ Graph Reserve + Headroom"]
        Z3["Zone 3 · Unified Context Arena\n2 MiB ChunkArena (Contiguous Allocation)\nPaged Pools (Low -> High) + State Pool (High -> Low)"]
    end

    subgraph HOST["Host System RAM (Per-Rank Share Below OS Reserve)"]
        H1["Zone 1 Host · Optional Offloaded Experts"]
        H2["Zone 2 Host · Pinned Staging & HostDirect Tables"]
        H3["Zone 3 Host · Optional Host-Pinned ChunkArena"]
    end

    Z3 <-->|"Async Transfer Stream\n(Write-Back / Promote)"| H3
```

- **Zone 1 (Immutable Weights)**: Target-packed per-rank shards loaded according to each model's `ShardingRule`, plus an optional GPU expert cache sized from remaining headroom when local host-offloaded MoE execution is enabled.
- **Zone 2 (Static Execution)**: A peak-sized transient `WorkspaceArena` (measured via a startup dry-run pass), a contiguous `FixedAuxPool` holding per-track page tables and `TableRow`-indexed auxiliary buffers, per-flight staging slots, and Stage-0 multimodal pools.
- **Zone 3 (Unified Context Arena)**: One contiguous, 2 MiB-aligned device allocation claiming all remaining budgeted capacity—ensuring direct compatibility with peer-to-peer IPC and RDMA registration—paired with an optional host-pinned Zone 3 arena on discrete-memory systems.

### Multi-Rank Startup Planning & Post-Warmup Recalibration

Startup sizing runs in four phases across co-located and distributed ranks:

1. **Baseline Anchor**: Each rank snapshots free device memory and binds its target `DeviceMemoryProfile` (headroom, runtime reserve, unified-memory flag, and page-table overhead ratio).
2. **Measured Fixed Footprint**: After Zone 1, Zone 2, and collective handles allocate, a second memory snapshot isolates unattributed driver and communication buffers directly by measurement rather than estimation.
3. **Node-Local Water-Filling & Global Alignment**: Co-located ranks share physical pools fairly via iterative water-filling. Discrete multi-GPU hosts partition per-device VRAM and shared host RAM independently; unified-memory SoCs draw device and host budgets from one shared physical pool and disable redundant host tiering for device-resident tracks. Across the distributed world, ranks synchronize the minimum realizable Zone 3 budget, select slab geometry for the realized arena size, and validate or clamp the effective context limit.
4. **Post-Warmup Recalibration**: After startup prefill and graph-capture warmup, if actual driver and graph growth erodes the configured headroom floor, all ranks coordinate a single synchronized Zone 3 shrink, re-bind transfer arenas, and re-capture graphs cleanly before opening traffic.

---

## 3. Declarative `ContextSchema` & Physical Layout

Models declare their context requirements through a hardware-agnostic `ContextSchema` composed of two orthogonal primitives compiled into exact byte layouts (`CompiledContextSchema`):

| Primitive | Purpose | Key Capabilities |
|---|---|---|
| **`PagedTrackSpec`** | Variable-length block-paged sequences packed into 256-byte-aligned records across a track's layers. | Multiple independent tracks per model (full KV, sliding-window KV, draft/speculative KV, auxiliary index tracks); `DeviceResident` or `HostDirect` residency; bounded sliding windows; and shifted-frontier trailing write lag for multi-block lookback tracks. |
| **`StateImageSpec`** | Fixed-size contiguous per-sequence state (such as linear-attention matrices and short-convolution histories). | Supports `Durable` state (deep receptive field requiring explicit prefix checkpoints), `ExactBoundedReplay` state (short exact receptive field reconstructible by replaying a bounded KV tail), and `HybridBoundedReplay` state (long-range paged KV paired with bounded SWA/encoder state that retains warm checkpoints without dead-tail KV cascades). |

Many-to-one layer bindings let layer-sharing or compressed-cache attention architectures map logical layers onto shared tracks without duplicating storage.

- **2 MiB Chunks & Compact Addressing**: Arenas allocate in `2 MiB` physical chunks. Each paged track selects a multi-chunk slab granularity matched to arena scale to minimize internal waste while keeping tail reclamation agile. Device page tables store 4-byte 256-byte-shifted offsets (`PageOffset256`), addressing up to `1 TiB` of contiguous Device Arena per rank with compact page-table footprint; `HostDirect` tracks use full 64-bit host offsets.
- **Three-Tier ABI Fingerprints**: Every compiled schema derives a parallelism-independent logical fingerprint (for cross-topology P/D matching), a local KV fingerprint salting prefix keys, and a draft fingerprint isolating speculative compatibility.

---

## 4. Bidirectional `ChunkArena` & Waterline Retraction

Each storage tier (`Device` and optional `Host`) owns one `ChunkArena` managing coalesced `2 MiB` spans shared dynamically by two opposing pools:

```mermaid
flowchart LR
    LOW["Low Address\nPaged Slab Pools (Track 0..T-1)\nGrow Upward · Low-Address Packing"]
    GAP["Shared Free Chunk Band\n(Dynamic Waterline Gap)"]
    HIGH["High Address\nState Image Pool\nGrows Downward · High-Address Packing"]

    LOW -->|"Grow Up"| GAP
    HIGH -->|"Grow Down"| GAP
```

Paged tracks allocate slabs upward from low addresses and fill partially occupied low-address slabs first via lock-free slot bitmaps; empty slabs coalesce back into `ChunkArena` immediately. The state pool grows downward from high addresses, re-allocating freed slots from the high end while returning low-end free slots straight to the waterline gap in O(1).

When workload mix shifts (for example, from long-context KV prefill to high-concurrency recurrent-state decode) and the central gap narrows below a needed slab, bounded waterline retraction opens contiguous chunks in three progressive levels:

1. **Zero-Copy State Trim**: Return retained low-end free state slabs directly to `ChunkArena`.
2. **Zero-Copy Waterline Sweep**: Reclaim cold, unpinned radix leaves and expired auxiliary slots from the highest paged slab touching the waterline in reverse slot order, collapsing cold prefix tails without copying bytes.
3. **Bounded Live-Page Relocation**: Relocate remaining live slots on the boundary slab into lower-address slabs and emit corresponding copy and page-table updates under the step fence—strictly skipping externally pinned P/D tails, active remote or quarantined readers, in-flight migrations, and importing sequences.

Incremental capacity counters updated on every state transition let admission checks evaluate exact tier headroom—distinguishing shared free chunks, trimmable state slabs, and non-interchangeable per-track partial slots—in O(tracks) without walking the radix tree.

---

## 5. Radix Prefix Index & Zero-Copy State Checkpointing

### Shared Prefix Hashing & Multi-Track Integrity

Prefix keys are computed incrementally block-by-block through a pure stateless hash shared verbatim by L3 `ContextStore`, L4 `EngineCore`, and L5 `ninfer-router`, eliminating drift between local cache lookup and cluster routing. Namespace derivation folds caller namespace, weight-refit generation, and adapter identity into every key so weight updates or tenant boundaries invalidate stale hits without synchronous flushes. Sorted multimodal tags fold directly into block hashes so distinct visual payloads sharing identical placeholder tokens never alias. Under Context Parallelism (`CP > 1`), all CP shards maintain identical logical radix topology while storing only their round-robin owned blocks.

Prefix matching validates three track-level invariants simultaneously:
- **Sliding-Window Intactness**: Windowed tracks match only when every locally owned block in the trailing window remains resident on the permitted tier(s); advancing sequences release blocks falling behind the window without touching full-history tracks.
- **Shifted-Frontier Templates**: Tracks with trailing write lag preserve an immutable frontier template block that forks clone via copy-on-write into a private tail block.
- **Recurrent State Alignment**: `Durable` state models step back to the deepest valid checkpoint; `ExactBoundedReplay` models retain the full KV match and report the exact bounded suffix length to replay; `HybridBoundedReplay` models distinguish `KvProvenance` (`Exact` vs. `ApproxEncoderReplay`) and monotonic `CheckpointScope` tiers (`EncoderRegion1Only` < `FullYoCo` < `FullExact`) so cold bounded replay never contaminates exact prefix hits or P/D exports.

### Copy-on-Write `StateBinding` & Checkpoint Tiers

Each active sequence receives a stable `TableRow` for its lifetime. Rather than double-buffering active recurrent states, each step binds a `(src, dst)` `StateBinding` describing whether to zero-initialize, update in place (`src == dst`), read an immutable shared checkpoint directly into a fresh private slot (zero-copy CoW), or freeze the pre-step slot in place for zero-copy checkpoint publication under overlapped execution. Speculative verification uses side-capture checkpoint slots committed on acceptance or retired on rejection.

Checkpoints belong to three retention tiers (`CheckpointTier`): **`SharedAnchor`** (system/tool boundaries and confirmed multi-child radix forks), **`TurnAnchor`** (conversation turn tails, promoted to warm upon first reuse), and **`SparseStride`** (periodic anchors bounding worst-case long-context recomputation).

---

## 6. O(1) Tiered Eviction & Epoch-Safe Retirement

### Topology-Consistent Eviction

Each radix node embeds intrusive linked-list hooks so unpinned KV leaves, device/host checkpoints, and expired auxiliary slots partition cleanly into mutually exclusive O(1) eviction buckets. Two structural invariants hold on every topology or pin change:

- **Orphan Checkpoint Cascade**: Removing a node's last KV blocks across *both* Device and Host tiers makes any unpinned state checkpoint on that node unreachable and immediately cascade-retires it; host demotion never triggers this cascade because the host KV mirror preserves reachability.
- **Dead-Tail Classification**: On `Durable` state models, unpinned radix leaves with no checkpoint on either tier cannot be matched and route straight into zero-loss reclamation.

Device eviction proceeds strictly from lowest recompute loss to highest value:
1. **Zero-Loss GC**: Expired sliding-window/template slots and unreachable dead-tail leaves.
2. **Host-Backed Device Checkpoints**: Checkpoints safely mirrored on Host (reclaiming whole state slabs with zero recomputation cost).
3. **Soft State-Cache Guardrail**: Bounds cold cached state occupancy so passive state checkpoints never crowd out active KV working sets (never capping actively running sequences).
4. **Age-Balanced Competition**: Competes cold KV leaves against cold/warm checkpoints using a monotonic access clock that grants reused turn anchors an age advantage.
5. **Extreme-Pressure Fallback**: Reclaims remaining warm checkpoints, shared anchors, and anchor-protecting KV only when all lower tiers are exhausted.

*(An urgent state-allocation fast path pops one evictable state slab directly so a state miss never shreds unrelated KV cache.)*

### Union-of-All-Readers Retirement & Peer Quarantine

Logical release is decoupled from physical recycling through `RetirementFence`, tracking three independent clocks (`compute`, `pipeline`, `transfer`). Freed slots, `TableRow` indices, and node pins reclaim immediately only when all three clocks satisfy the fence; otherwise they drain asynchronously as completions advance. Cold unpinned radix nodes clamp their compute fence to their last writing epoch so truly cold blocks reclaim synchronously without stalling behind unrelated in-flight steps.

For disaggregated P/D export, `ContextStore` pins shared prefix nodes as remote readers and transfers private tail blocks and terminal states into externally pinned lease ownership so waterline retraction never moves them. If a remote peer disconnects or a lease expires before transport teardown finishes, those pins transition into quarantine—keeping memory untouched until teardown confirms zero in-flight RDMA reads.

---

## 7. Asynchronous Host Tiering, GPU Bridge & Stage-0 Vision Boundary

### Hysteresis Host Tiering & Cost-Gated Promotion

On discrete-memory hosts with a Host Zone 3 arena, tiering runs off the real-time critical path:

- **Three-Watermark Hysteresis Demotion**: Under moderate pressure above the high watermark, cold checkpoints and leaf-to-root KV chains mirror asynchronously to Host in **Write-Back mode** while remaining hot in VRAM, preventing thrashing; above the urgent watermark, completion also drops the Device copy to reclaim VRAM. Write-Back completions propagate Host presence to `ninfer-router` without clearing the active Device prefix bit, whereas actual Device drops atomically flip Device presence to Host.
- **Cost-Gated Promotion**: Admission promotes Host-only prefix matches only when reusable tokens justify the transfer, in-flight promotion footprint stays within budget, and online EWMA H2D transfer time beats estimated prefill recomputation with margin. Waiting requests park cleanly in `Promoting` and deduplicate concurrent hits onto one shared migration; `AsyncBackgroundPlane` paces transfers with strict priority for waiting promotions over background demotions, prevents starvation on large state images, and yields host bandwidth whenever active MoE expert offload or disk table I/O is running.

### Incremental Execution Bridge (`ContextPatchApplier`)

L1 `ContextPatchApplier` materializes pure-CPU `ContextStepPatch` descriptors on device streams using per-flight staging slots:

1. **Stream-Ordered Record Operations**: Batches live-page relocations with hazard detection, executes graph-safe state zeroing, and synchronizes any pending background state work ahead of state clears or copies.
2. **Coalesced Page-Table Scatter**: Deduplicates per-step page-table writes on CPU (last-write-wins, applying CP shard division and sliding-window wrapping) and applies them in one race-free device scatter ahead of model kernels; `HostDirect` page tables update directly on host memory.
3. **Independent Transfer Stream**: Asynchronous host tiering runs on a dedicated transfer stream synchronized against per-slot write epochs so transfers never read pages still being written by compute kernels.

### Stage-0 Multimodal Output Pool Boundary

Transient multimodal encoder outputs reside in L2 `VisionOutputPool` (sized within Zone 2 headroom) rather than L3 `ContextStore`. Because encoder features exist only on Pipeline Stage-0 producer ranks and are consumed immediately as their prefill chunks enter the text trunk, isolating them preserves CP round-robin symmetry, prevents non-relocatable islands inside Zone 3, and lets Stage 0 manage unread chunk suffixes separately from opportunistic cold cross-request visual cache hits.
