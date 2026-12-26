# Context Storage & Memory Architecture

NInfer decouples context metadata management from physical GPU execution so that a single pure-CPU storage engine governs paged key-value caches, recurrent state images, prefix sharing, host tiering, and remote transfer safety across every supported model family and hardware target.

This document describes the engine's static three-zone memory model, declarative polymorphic context schema, bidirectional unified arena, prefix radix tree and zero-copy state checkpointing, O(1) tiered eviction, epoch-safe retirement, asynchronous host tiering, and the execution bridge that materializes metadata changes on device streams. For the overall five-layer structure see [layered-architecture.md](layered-architecture.md). Scheduling and preemption policies live in `engine-and-scheduling.md`; cross-instance transfer protocols and topology remapping live in `distributed-and-pd.md`; speculative verification mechanics live in `speculative-decoding.md`; and user-facing memory flags live in `docs/configuration.md`.

---

## 1. Design Principles

Four structural choices govern how NInfer allocates memory and tracks sequence state:

1. **Static Three-Zone Ownership for Deterministic Runtime Execution**: Startup planning partitions physical device and host memory into three non-overlapping zones before serving begins. Steady-state inference executes against pre-allocated arenas and fixed auxiliary tables with deterministic addresses, enabling capture of device execution graphs and keeping host-side step latency low.
2. **Pure-CPU Control Plane with Incremental Device Patches**: `context::ContextStore` owns all radix nodes, slab free-lists, page mappings, reference counts, and retirement fences entirely on CPU. Rather than issuing driver calls from inside the allocator, every mutation appends compact descriptors to a reusable `ContextStepPatch` that L1 `ContextPatchApplier` executes atomically on the compute stream ahead of model kernels.
3. **One Unified Dynamic Pool for Heterogeneous Contexts**: Modern models combine full-history attention KV caches, sliding-window KV caches, auxiliary draft/index tracks, and fixed-size recurrent states (such as linear-attention matrices and short-convolution histories). NInfer packs all dynamic context state into a single bidirectional `ChunkArena` so the split between paged KV capacity and recurrent state capacity adapts smoothly to live workload shape.
4. **Union-of-All-Readers Asynchronous Safety**: Physical slots, sequence table rows, and radix pins are recycled only after every local stream (`compute`, `pipeline`, `transfer`) and every remote P/D reader has retired, ensuring asynchronous execution and RDMA transfers remain memory-safe by construction.

---

## 2. Three-Zone Static Memory Governance & Startup Lifecycle

Device memory and host pinned memory are governed through a single-anchor ledger (`StartupMemoryPlanner`) across three non-overlapping zones:

```mermaid
flowchart LR
    subgraph DEV["Device Memory Ceiling (Dedicated VRAM or Unified Physical Pool)"]
        Z1["Zone 1 · Model Weights\nWeightBank (Target-Packed)\nOptional MoE ExpertCache"]
        Z2["Zone 2 · Static Execution\nWorkspaceArena (Peak Transient)\nFixedAuxPool (Page Tables + Row/Global Aux)\nStage-0 VisionOutputPool + Flight Staging"]
        COMM["Driver & Comm Retained\nMeasured by Snapshot Delta\n+ Graph Driver Reserve + Headroom"]
        Z3["Zone 3 · Unified Context Arena\n2 MiB ChunkArena (DirectMalloc)\nPagedSlabPools (Low->High) + StatePool (High->Low)"]
    end

    subgraph HOST["Host System RAM (Per-Rank Fair Share Below OS Reserve)"]
        H1["Zone 1 Host\nOptional Offloaded Experts"]
        H2["Zone 2 Host\nPinned Flight Staging & HostDirect Page Tables"]
        H3["Zone 3 Host (Optional / HostDirect)\nHost-Pinned ChunkArena"]
    end

    Z3 <-->|"Async Transfer Stream\n(Write-Back / Promote)"| H3
```

### Zone Responsibilities

- **Zone 1 (Immutable Weights & Optional Expert Cache)**: Target-packed model weights loaded per rank according to its `ShardingRule`. When local host-offloaded MoE execution is enabled, `StartupMemoryPlanner::plan_auto_expert_cache()` sizes the GPU expert cache from remaining headroom while preserving the explicit KV budget (or at least 25% of remaining capacity).
- **Zone 2 (Static Execution Arena)**:
  - `WorkspaceArena` is a scoped bump allocator sized during startup by executing a dry-run `SizingArena` pass over peak prefill, decode, and encoder scratch demands.
  - `FixedAuxPool` is a single contiguous device (and optional host) allocation partitioned by `plan_fixed_aux_pool()` into per-track page tables (`max_active_seqs × max_logical_pages`), named `TableRow`-indexed auxiliary slots (for per-sequence metadata and draft buffers), and named global auxiliary slots.
  - Stage-0 multimodal pools (`VisionOutputPool`) and per-flight pinned staging buffers are sized inside the same ceiling.
- **Zone 3 (Unified Context Arena)**: A single contiguous `DirectMalloc` allocation (2 MiB aligned) sized from all remaining budgeted device memory, paired with an optional host-pinned Zone 3 arena on discrete-memory systems. Contiguous allocation guarantees direct compatibility with peer-to-peer IPC and RDMA memory registration.

### Single-Anchor Multi-Rank Planning & Post-Warmup Recalibration

Startup accounting progresses through four deterministic phases:

1. **Phase 0 (Anchor Snapshot)**: Before allocating model resources, each rank captures `device_memory_snapshot()` and binds its `DeviceMemoryProfile` (headroom, runtime init reserve, unified-memory flag, and page-table overhead ratio).
2. **Phase 1 (Fixed Resource Accounting)**: Every Zone 1, Zone 2, and communication allocation is recorded in `StartupMemoryPlanner`. Taking a pre-Zone-3 snapshot isolates unattributed driver and collective buffers (`comm_and_retained_device`) directly by measurement rather than guesswork.
3. **Phase 2 (Node-Local Pool Solver & Global Sync)**: All ranks sharing a host synchronize at a barrier and exchange `NodeRankMemoryProposal` records. `solve_node_pool_budgets()` partitions capacity fairly across co-located ranks using iterative water-filling:
   - On **discrete multi-GPU nodes**, ranks are grouped by physical device pool ID for VRAM and share host RAM symmetrically below the host OS reserve (`host_headroom`).
   - On **unified-memory SoCs** (`shared_physical_memory == true`), device and host allocations draw from one shared physical pool (`pool 0`), jointly accounting for page-table overhead (`page_table_overhead_ppm`), shared node media caches, and OS headroom. Host Tier-2 caching of `DeviceResident` tracks is disabled because both tiers back onto the same physical DRAM.

   Across the full distributed world, ranks synchronize `min(zone3_device_bytes)` and `min(zone3_host_bytes)`, recompile `ContextSchema` slab granularity for the realized arena size, and align `effective_max_context_tokens` against physical single-sequence Zone 3 capacity (`resolve_context_capacity_and_validate()`). Explicit `--max-context` or `--min-kv-tokens` demands that exceed physical capacity fail fast at startup; `auto` clamps cleanly to the feasible block-aligned limit.
4. **Phase 3 (Warmup Recalibration & Audit)**: During `run_graph_warmup()`, the engine executes representative prefill, decode-graph capture, and multimodal warmup passes. Under auto-sized Zone 3, if actual driver and graph growth leaves free memory more than `64 MiB` below `device_headroom`, all ranks exchange the maximum deficit, invalidate captured graphs, unregister transfer arenas, shrink and re-bind Zone 3, re-register arenas, and re-run warmup once before freezing the graph suite. `reconcile_post_warmup()` records final device growth and budget compliance in `MemoryBudgetReport`.

---

## 3. Declarative Context Schema & Physical Packing

Models never instantiate custom KV allocators. Instead, each model declares a `ContextSchema` built from two orthogonal storage primitives—**paged tracks** and an optional **fixed-size state image**—compiled by `compile_schema()` into exact byte layouts (`CompiledContextSchema`).

### Storage Primitives

| Primitive | Representation | Key Capabilities |
|---|---|---|
| **`PagedTrackSpec`** | Array of `PlaneDesc` planes packed inline inside one 256-byte-aligned physical page record (one page-table entry covers all planes of a track across its layers). | Multiple independent tracks per model (e.g., main attention KV, sliding-window KV, draft/speculative KV, summary/index tracks); independent per-track frontiers; `TrackResidency::DeviceResident` (GPU arena with optional host tiering) or `TrackResidency::HostDirect` (allocated directly in host-pinned arena); bounded sliding windows (`sliding_window_blocks > 0`); and trailing write lag (`frontier_lag_tokens > 0`) for shifted-pair tracks. |
| **`StateImageSpec`** | Array of `StateFieldDesc` fields packed into one contiguous 256-byte-aligned per-sequence image. | Holds fixed-size recurrent state (such as linear-attention matrices and short-convolution buffers). Supports `StatePersistence::Durable` (deep/infinite receptive field requiring explicit prefix checkpoints) and `StatePersistence::ExactBoundedReplay` (short exact receptive field of `exact_receptive_tokens` that can reconstruct state by replaying a bounded tail over cached KV). |

A `LogicalLayerBinding` table optionally records many-to-one mappings from logical model layers to `(track_id, plane_group_index)` so layer-sharing and compressed-cache attention architectures describe their sharing layout declaratively without duplicating storage.

### Adaptive Slab Sizing, Compact Addressing & ABI Fingerprints

- **2 MiB Chunk & Adaptive Slab Selection**: Physical memory is partitioned into `2 MiB` chunks (`kChunkBytes`). For each `PagedTrack`, `compile_schema()` selects a slab size in `[4, 16]` chunks (`8–32 MiB`, capped dynamically by `max_slab_chunks_for_arena()` so smaller arenas stay agile while large arenas pack odd-sized compound records with minimal internal waste). Each `StateImage` occupies an exact integer number of `2 MiB` chunks (`slab_chunks = ceil(stride_bytes / 2 MiB)`).
- **256-Byte Compressed Page Offsets**: Device page tables store 4-byte `PageOffset256` entries (`byte_offset >> 8`, sentinel `0xFFFFFFFFu`), addressing up to `1 TiB` of contiguous Device Arena with compact page-table footprint and strong type safety against 32-bit shift overflow. `HostDirect` page tables store full 64-bit byte offsets on host memory.
- **Three-Tier ABI Fingerprints**:
  - `logical_abi_fingerprint`: Parallelism- and hardware-independent content identity (model geometry, data types, quantization formats, layer bindings) shared across heterogeneous P/D instances so prefix keys match regardless of local TP/PP/CP sharding.
  - `kv_abi_fingerprint`: Extends logical identity with local prefix-key semantics (including shifted-track `frontier_lag_tokens` when applicable) to salt every computed `PrefixKey`.
  - `draft_abi_fingerprint`: Isolates speculative draft-head compatibility during P/D handoff.

---

## 4. Dual-End Unified `ChunkArena` & Bounded Waterline Retraction

Each storage tier (`Device` and optional `Host`) owns one `ChunkArena` managing a coalesced sorted free-list of `2 MiB` chunk spans, shared dynamically by two opposing allocators:

```mermaid
flowchart LR
    LOW["Low Address (Chunk 0)\nPagedSlabPools (Track 0..T-1)\nGrow Upward via alloc_low()\nPartial-Slab Min-Heap + 64-bit Slot Bitmaps"]
    GAP["Shared Free Chunk Band\n(Waterline Gap)\nDynamically Absorbs KV <-> State Ratio Shifts"]
    HIGH["High Address (Chunk N-1)\nStatePool (1 StateImage / Slab)\nGrows Downward via alloc_high()\nSorted Free-Slot Retention"]

    LOW -->|"alloc_low()"| GAP
    HIGH -->|"alloc_high()"| GAP
```

### Dual-End Allocator Mechanics

- **`PagedSlabPool` (Low → High)**: Each paged track maintains a min-heap of partially occupied slabs ordered by ascending chunk start address (`partial_heap_`), so new pages pack tightly toward low addresses and keep the upper waterline free. Within each slab, slot allocation and deallocation use a 64-bit free bitmap (`std::countr_zero`) with zero heap allocation on the fast path; a slab whose `live_count` drops to zero immediately returns its chunks to `ChunkArena` where adjacent free spans coalesce.
- **`StatePool` (High → Low)**: Allocates state slabs downward via `alloc_high()`. Freed state slots are retained in a sorted `free_slot_ids_` list ordered by ascending chunk start address: re-allocation pops from the **back** (highest address, keeping active states packed at the top), while `trim_lowest_free()` pops from the **front** (lowest address, returning chunks directly to the waterline gap in O(1) with zero copies).

### Three-Level Progressive Waterline Retraction

When a workload shifts sharply (for example, from long-context KV-heavy prefill to high-concurrency recurrent-state decode) and the central waterline gap shrinks below a needed slab size, `ContextStore::retract_waterline()` opens contiguous chunks using three strictly bounded levels:

1. **Level 1 — State Free-Slot Trim (O(1), Zero Copy)**: Calls `StatePool::trim_lowest_free()` to return retained low-end free state slots directly back to `ChunkArena`.
2. **Level 2 — Cold Waterline Leaf Sweep (Zero Copy)**: Identifies the highest-address active paged slab touching the waterline and sweeps its cold, unpinned radix leaves and reclaimable auxiliary slots in **reverse slot order**. Because prefix chains allocate root-to-leaf in ascending slot order, reverse scanning collapses intra-slab cold chains in a single fixed-point pass without copying a single byte.
3. **Level 3 — Bounded Live-Page Relocation (Capped at 4 Slabs per Call)**: For genuinely pinned slots remaining on the highest waterline slab, allocates destination slots strictly below the waterline (`PagedSlabPool::allocate_below()`), emits `RecordOp::RelocatePage` copies plus updated `PageTableWrite` entries for all referencing active sequences, and retires the old slots under the step fence. Relocations never move slots marked `PinnedExternal` (exported P/D ephemeral tails), nodes with active `remote_readers` or `quarantined_readers`, nodes with in-flight host migrations, or sequences currently in `importing` state.

### O(1) Incremental Capacity Ledger & Admission Gate

Every node and slot state transition updates per-tier accounting counters incrementally (`live_bytes`, `pinned_bytes`, `evictable_bytes`, `retiring_bytes`, `quarantined_bytes`, per-track free/evictable pages, and state pool counts). `ContextStore::capacity()` assembles `TieredCapacity` in O(tracks) without walking the radix tree, and `ContextStore::can_admit()` verifies admission demand per tier while accurately separating shared free chunks, trimmable state slabs, evictable state slab padding, and non-interchangeable per-track partial-slab free slots (capping sliding-window tracks at `min(req_blocks, sliding_window_blocks)` and routing `HostDirect` tracks exclusively to the host tier).

---

## 5. Radix Prefix Index, Multi-Track Matching & Zero-Copy State Checkpoints

### Incremental Prefix Hashing & Context-Parallel Ownership

Prefix identity is computed incrementally one complete block at a time via the stateless pure function `compute_next_prefix_key(prev, block_index, block_tokens, block_mm_tags, namespace_id, kv_abi_fingerprint)`. The same function is shared by L3 `ContextStore`, L4 `EngineCore`, and L5 `ninfer-router`, eliminating drift between local cache lookup and cluster prefix routing.

- **Namespace Isolation**: `derive_prefix_namespace(base_ns, weight_epoch, lora_id)` folds caller namespace, weight-refit generation, and adapter identity into every key so weight updates or tenant boundaries invalidate stale matches cleanly without flushing memory synchronously.
- **Multimodal Tagging**: `compute_prefix_keys()` merges sorted `MultimodalTag` entries in a single linear O(L + M) pass, ensuring identical placeholder tokens carrying different visual or media content never alias.
- **Context Parallelism (CP) Round-Robin**: When `cp_size > 1`, each CP shard stores only logical blocks satisfying `(logical_block_index % cp_size) == cp_rank`, while maintaining the identical logical radix tree topology so every shard agrees on `NodeId` paths and prefix match lengths.

### Multi-Track, Sliding-Window & Shifted-Frontier Matching

`match_prefix(keys, allow_host_hit)` walks `children_index` to find the longest shared KV chain (`raw_kv_blocks`), then validates two integrity constraints to determine `matched_blocks` (and simultaneously computes the zero-H2D `device_only_blocks` baseline plus exact `host_promote_bytes` for cost-gated promotion):

- **Sliding-Window Tail Intactness (`tip_intact`)**: For tracks with `sliding_window_blocks > 0`, a match at depth `L` is valid only if all locally owned blocks in the trailing window `[L - W_b, L)` remain intact on the permitted tier(s). As sequences advance, `release_prefix_window()` unpins blocks older than `frontier_blocks - W_b` on the windowed track without disturbing full-history tracks.
- **Shifted-Frontier Template Slots**: Tracks with `frontier_lag_tokens > 0` (whose page `b` seals only once token block `b + 1` arrives) hold a sealed page at `depth = b + 1` plus an immutable frontier template slot at `depth = b`. When a new sequence forks at tip `b`, `attach_prefix()` clones the template into a private writable tail block via `RelocatePage` (or `PromoteH2D`), keeping the cached template immutable for future siblings.
- **Recurrent State Alignment**:
  - For `Durable` state models, `matched_blocks` steps back to the deepest node carrying a valid `StateImage` checkpoint (`device_checkpoint` or, when permitted, `host_checkpoint`).
  - For `ExactBoundedReplay` models without a device checkpoint, `match_prefix()` retains the full KV match and reports `exact_replay_tokens = min(matched_blocks * block_tokens, exact_receptive_tokens)` so the engine reconstructs the short recurrent state in one bounded suffix pass.

### Zero-Copy State Checkpointing & Sequence Lifecycle

Every admitted sequence receives a stable `TableRow ∈ [0, max_active_seqs)` for its lifetime. For models with a `StateImage`, `ContextStore` avoids double-buffering active sequences by expressing every step transition as a `(src_byte_offset, dst_byte_offset)` `StateBinding`:

| Step Situation | `StateBinding` | Memory Cost & Semantics |
|---|---|---|
| **Cold start (no checkpoint)** | `src = invalid`, `dst = fresh`, `zero_init_src = true` | Emits `RecordOp::ClearState` ahead of kernels. |
| **Private active state (`Normal`)** | `src == dst == current` | In-place update using 1× state slot. |
| **First write after borrowing shared checkpoint** | `src = checkpoint`, `dst = fresh` | Zero-copy Copy-on-Write: model reads immutable checkpoint and writes directly to new private slot; borrow pin retires when step commits. |
| **Explicit checkpoint freeze (`CowFreezeSource`)** | `src = current`, `dst = fresh` | Preserves pre-step `src` slot unchanged so `publish_frozen_checkpoint()` can mount it into the radix tree with zero copies even under overlapped execution (`Overlap = 1`). Graceful degradation falls back to in-place update if HBM is tight and freeze is optional. |
| **Speculative verification boundary** | Private side-capture slot via `allocate_spec_checkpoint_slot()` | Model writes the exact intermediate state at a crossed block boundary during verify; `commit_spec_checkpoint_slot()` publishes it on acceptance or `release_spec_checkpoint_slot()` retires it on rejection. |

Checkpoints carry one of three retention tiers (`CheckpointTier`):
- **`SharedAnchor`** (highest priority): System/tool prompt boundaries and confirmed radix fork points (automatically flagged when `child_count >= fork_checkpoint_threshold`, default `2`, and surfaced back via `PrefixMatch::fork_hint_blocks`).
- **`TurnAnchor`** (medium priority): Conversation turn tails; starts cold and promotes to warm upon its first reuse hit (`ckpt_hit_count > 0`).
- **`SparseStride`** (lowest priority): Periodic long-context anchors bounding worst-case recomputation.

All checkpoint publication paths (`publish_state_checkpoint`, `publish_frozen_checkpoint`, `commit_spec_checkpoint_slot`) advance `PrefixNode::last_compute_epoch` so deferred eviction fences stay strictly ordered with the writing GPU step.

---

## 6. O(1) Topology-Consistent Eviction & Epoch-Safe Retirement

### 14 Logical LRU Buckets in 5 Mutually Exclusive Link Slots

Every `PrefixNode` embeds five intrusive doubly-linked list slots (`IntrusiveLruLinks lru[5]`) supporting 14 mutually exclusive logical eviction buckets with zero heap allocations and O(1) insertion, touch, and removal:

| Link Slot | Mutually Exclusive Buckets (`LruKind`) | Role |
|---|---|---|
| **Slot 0 (Device KV Leaves)** | `DeadTailKvDev`, `DeviceKv`, `AnchorKvDev` | Unpinned Device KV leaves (`tier_kv_children[0] == 0`); `AnchorKvDev` shields `SharedAnchor` nodes until extreme pressure. |
| **Slot 1 (Host KV Leaves)** | `DeadTailKvHost`, `HostKv`, `AnchorKvHost` | Unpinned Host KV leaves (`tier_kv_children[1] == 0`). |
| **Slot 2 (Device Checkpoints)** | `DevStateBacked`, `DevStateCold`, `DevStateWarm`, `DevStateAnchor` | Unpinned Device `StateImage` checkpoints, ordered from host-backed (zero loss) up to un-backed `SharedAnchor`. |
| **Slot 3 (Host Checkpoints)** | `HostStateCold`, `HostStateWarm`, `HostStateAnchor` | Unpinned Host `StateImage` checkpoints. |
| **Slot 4 (Device Auxiliary)** | `DeviceAux` | Expired paged SWA blocks and unreachable shifted-frontier template slots on interior nodes. |

### Two O(1) Topological Invariants & Eviction Order

`refresh_node()` maintains two structural invariants incrementally on every topology or pin change:

- **Invariant I-1 (Orphan Checkpoint Cascade)**: When eviction removes a node's last KV blocks across *both* Device and Host tiers, any unpinned `StateImage` checkpoints on that node become unreachable and are immediately cascade-retired inside `drop_node_kv_tier()`. Conversely, Host demotion never triggers I-1 because the Host KV mirror keeps the node reachable.
- **Invariant I-2 (Dead-Tail KV Classification)**: On `Durable` state models, any unpinned radix leaf (`child_count == 0`) with no checkpoint on either tier is unreachable by `match_prefix()` and routes straight into `DeadTailKvDev` / `DeadTailKvHost` for zero-loss reclamation.

`evict_to_free(Device, target_bytes)` executes five strictly O(1) passes:

1. **Pass 0 — Zero-Loss GC**: Drains `DeviceAux` (expired SWA and unreachable frontier templates) and `DeadTailKvDev` (Invariant I-2).
2. **Pass 1 — Host-Backed Device State**: Drops `DevStateBacked` checkpoints (zero recompute loss, reclaiming an entire state slab per pop) and re-sweeps Pass 0.
   *(When `prefer_state_slot` is set for an urgent state allocation, a direct O(1) fast path pops one evictable state slot—`Cold → Warm → Anchor`—so a state miss never shreds unrelated KV cache.)*
3. **Pass 2 — Soft State-Cache Guardrail**: If evictable cached Device states exceed `state_cache_soft_ratio` (default `0.40`) of effective Device Arena, trims `DevStateCold` while protecting `SharedAnchor` and hit-confirmed `TurnAnchor`. (Active running sequences are never capped by this soft ratio.)
4. **Pass 3 — Age-Balanced Competition**: Competes the LRU head of `DeviceKv` against `DevStateCold` / `DevStateWarm` using the monotonic `last_access_tick` clock, granting `DevStateWarm` a `warm_state_age_bonus_ticks` advantage (default `64`).
5. **Pass 4 — Extreme-Pressure Fallback**: Drains remaining `DevStateWarm`, `DevStateAnchor`, `DeviceKv`, and finally `AnchorKvDev`.

Host-tier eviction follows the matching three-pass sequence: `DeadTailKvHost` → age-balanced `HostKv` vs. `HostStateCold`/`HostStateWarm` → `HostStateAnchor` and `AnchorKvHost`.

### Epoch-Safe Retirement & Remote Reader Quarantine

Physical memory reclamation is decoupled from logical release through `RetirementQueue`, keyed by a three-clock `RetirementFence { compute_epoch, pipeline_epoch, transfer_epoch }`:

- **Deferred Resource Drain**: Retired slots, `TableRow` indices, and node reference decrements (`TrackActive`, `StateActive`, `RemoteReader`, `QuarantinedReader`) are freed immediately only when `completed_epochs.satisfies(fence)`; otherwise they wait in `RetirementQueue` until `advance_completed_epochs()` advances past their fence.
- **Cold-Node Fast Reclamation**: When allocation-triggered eviction drops a cold unpinned radix node, `node_eviction_fence()` clamps the compute fence to `min(caller_fence.compute_epoch, node.last_compute_epoch)` (while still honoring any pending `SlotOwner::copy_epoch`), allowing truly cold blocks to free synchronously without stalling behind an unrelated in-flight step.
- **Remote P/D Leases & Peer Quarantine**: `export_sequence_context()` pins shared prefix nodes under `remote_readers` and transfers ownership of private tail KV blocks and private terminal states into `RemoteLease::ephemeral_slots` (marked `PinnedExternal` so waterline retraction never relocates them). If a remote peer disconnects or a lease expires before RDMA teardown is confirmed, `quarantine_peer()` transitions those pins to `quarantined_readers` and accounts them under `quarantined_bytes`, holding memory untouched until transport teardown confirms zero in-flight RDMA reads and calls `release_quarantined_peer()`.

---

## 7. Asynchronous Host Tiering & GPU Execution Bridge

### Dual-Watermark Write-Back Demotion & Cost-Gated Promotion

On discrete-memory hosts with a configured Host Zone 3 arena, `EngineCore` (`src/engine/engine_cache_policy.cpp`) manages device↔host tiering asynchronously off the real-time critical path:

- **Hysteresis Watermarks (`0.78` high / `0.65` low / `0.90` urgent drop)**:
  - Between `78%` and `90%` Device Arena pressure, demotion runs in **Write-Back mode** (`drop_device_on_complete = false`): cold checkpoints (`DevStateAnchor → DevStateWarm → DevStateCold`, skipping un-hit `SparseStride` when host availability falls below 40%) and leaf-to-root KV chains (`pick_demote_candidates()` with bounded resume cursors) are mirrored to Host while remaining hot in HBM, preventing ping-pong thrashing.
  - Above `90%` pressure, demotion flips to **urgent drop** (`drop_device_on_complete = true`) to reclaim Device slots upon D2H completion. KV demotion and checkpoint demotion remain strictly independent—dropping a node's Device KV never discards its Device checkpoint.
  - **Accurate Router Delta Propagation**: `complete_demote_to_host()` inspects whether the node still retains Device blocks after completion: Write-Back (or active/remote-pinned) completions emit `PrefixDeltaKind::Add` on `StorageTier::Host` so `ninfer-router` adds Host presence without wiping the hot Device bit; actual Device drops emit `PrefixDeltaKind::DemoteToHost`, clearing Device presence and setting Host presence atomically.
- **Cost-Gated Asynchronous Promotion**: During request admission, `should_use_host_match()` accepts a Host-tier match only when the extra reusable tokens exceed `min_host_promote_tokens`, total in-flight promotion stays within `max_promoting_arena_ratio`, and estimated H2D time (`host_promote_bytes / ewma_h2d_bw + 0.5 ms`) beats `promote_benefit_margin` (default `0.70`) times estimated prefill recompute time. Accepted requests transition to `RequestPhase::Promoting` without blocking other active requests; concurrent requests sharing the same cold nodes deduplicate onto one in-flight `MigrationId`.
- **Pacing & Offload Yielding**: `AsyncBackgroundPlane` executes `TransferCopy` jobs through `HostTransferPacer` (`max_bytes_per_tick = 4 MiB`, `max_in_flight_bytes = 16 MiB`), strictly prioritizing waiting `PromoteCopy` jobs ahead of background `DemoteCopy` jobs, allowing idle oversized single transfers (such as large `StateImage` checkpoints) to make forward progress without starvation, and yielding PCIe bandwidth whenever `external_l2_offload_busy` signals active MoE expert paging or disk-backed table reads.

### GPU Execution Bridge (`ContextPatchApplier` & Dual Streams)

L1 `ContextPatchApplier` (`src/core/device/context_bridge.cu`) bridges pure-CPU `ContextStepPatch` commands onto physical device memory using per-flight staging slots so pipelined flights never overwrite one another:

```mermaid
flowchart LR
    PATCH["L3 ContextStepPatch\n(record_ops, device_page_writes,\nhost_page_writes, state_bindings)"]
    STEP1["1. Causal RecordOps on Compute Stream\nBatched RelocatePage (CopyBatch)\nPromoteH2D / CopyState / Graph-Safe Zero Kernel"]
    STEP2["2. Coalesced Device Page-Table Scatter\nCPU Last-Write-Wins Dedup -> Pinned Staging\nSingle H2D + scatter_page_table_kernel"]
    STEP3["3. HostDirect Page-Table Writes\nDirect CPU Writes to FixedAuxPool Host Table"]
    STEP4["4. Zero-Lock StateBinding Resolution\nByte Offsets -> Direct Device src/dst Pointers"]
    KERNELS["Model Step Kernels on Compute Stream"]

    PATCH --> STEP1 --> STEP2 --> STEP3 --> STEP4 --> KERNELS
```

1. **Causal Stream Ordering**: `RelocatePage` copies batch through `CopyBatch` (which automatically detects read/write hazards while allowing shared sources); `ClearState` launches a device zeroing kernel (`zero_device_bytes_kernel_async`) safe for graph execution; and if `ClearState` or `CopyState` is present, `GpuExecutionBackend` synchronizes any background state work first (`sync_background_state_work()`).
2. **Race-Free Page-Table Scatter**: `device_page_writes` are deduplicated on CPU with deterministic last-write-wins coalescing (incorporating CP division `logical_page / cp_size` and sliding-window modulo wrapping `local_p % swa_blocks`), copied once to device staging, and applied in parallel by `scatter_page_table_kernel` with zero write races.
3. **Independent Transfer Stream**: Asynchronous Host Tiering (`submit_arena_transfer()`) submits `TransferCopy` batches on `StreamDomain::Transfer` with pooled `CompletionEvent` tracking, completely off the compute stream. `SlotOwner::copy_epoch` ensures no freshly relocated or template-snapshotted Device page is read by the `Transfer` stream before its producing `Compute` epoch has retired.

---

## 8. Stage-0 Multimodal Output Pool Boundary

Multimodal encoder outputs (such as vision or audio feature sequences produced at Pipeline Stage 0) intentionally reside in L2 `models::vision::VisionOutputPool` (`src/models/common/vision/output_pool.{h,cpp}`) rather than inside L3 `ContextStore`. Keeping transient encoder outputs separate preserves three invariants:

- **CP and PP Symmetry**: Encoder features exist only on Stage-0 producer ranks and are consumed as soon as their prefill chunks enter the text trunk; isolating them avoids empty holes across non-zero pipeline stages and preserves exact CP round-robin symmetry in Zone 3.
- **Clean Waterline Physics**: `VisionOutputPool` uses fixed-size paged blocks (`block_features`, 256-byte aligned, parameterized by `bytes_per_feature`) sized inside Zone 2 by `plan_vision_pool_capacity()` against remaining memory headroom—eliminating non-relocatable islands inside Zone 3's `ChunkArena`.
- **Stream-Ordered Dual-LRU Reuse**: Entries are managed under one producer stream via two LRU lists: `suffix_lru_` protects unread suffixes of large multimodal units spanning multiple chunked-prefill steps, while `cold_lru_` retains already-consumed units opportunistically for cross-request cache hits and yields first under memory pressure.
