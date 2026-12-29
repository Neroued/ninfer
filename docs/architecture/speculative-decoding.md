# Speculative Decoding & Verification Architecture

NInfer treats speculative decoding as a first-class execution mode unified across draft architectures, sampling policies, hybrid recurrent-state models, multi-rank collective domains, and disaggregated Prefill/Decode (P/D) pools. Rather than bolting bespoke draft loops onto individual models, NInfer executes every speculative step as one deterministic four-stage transaction (`StepMode::SpeculativeVerify`) backed by lossless L1 candidate verification, atomic replay-record state folding, and split token-authority vs. device-retirement pipelining.

This document explains NInfer's four-stage speculative pipeline and retirement overlap, supported draft families (`Mtp`, `DFlash`, and `DSpark`), unified summary-based lossless verification and constrained grammar handling, recurrent-state folding and cross-boundary prefix checkpointing, adaptive draft length control, and multi-rank / P/D interoperability. For the overall five-layer structure see [layered-architecture.md](layered-architecture.md). Context arenas and checkpoint retention tiers live in [context-storage.md](context-storage.md); continuous-batching scheduling and `FlightWindow` modes live in [engine-and-scheduling.md](engine-and-scheduling.md); multi-rank transport and P/D remapping live in [distributed-and-pd.md](distributed-and-pd.md); external serving APIs live in [serving-and-router.md](serving-and-router.md); dynamic expert balancing lives in [eplb.md](eplb.md); model integration details live in [model-onboarding.md](model-onboarding.md); and user-facing speculative options live in [../configuration.md](../configuration.md).

---

## 1. Design Principles

Four principles govern NInfer's speculative execution plane:

1. **One Four-Stage Transaction Across Draft Families**: Autoregressive Multi-Token Prediction (`SpeculativeKind::Mtp`), parallel masked-block drafting (`SpeculativeKind::DFlash`), and multi-layer block-plus-Markov drafting (`SpeculativeKind::DSpark`) plug into the same `StepMode::SpeculativeVerify` contract and target verification path—keeping L3 context storage and L4 scheduling draft-agnostic.
2. **Exact Distribution Preservation Over Unified Shard Summaries**: Both greedy and stochastic verification execute through one pointer-free L1 reduction pipeline (`vocab_reduce_shards` → `ShardSummary` → `verify_accept_from_summaries`, plus graph-resident exact tail completion for `VTP == 1`), combining counter-based RNG subkeys (`SamplePurpose`) with exact rejection residuals so speculative acceleration stays statistically lossless even under grammar masks, penalties, and sharded vocabularies.
3. **Atomic Recurrent-State Folding Without Rollback Copies**: Hybrid attention and recurrent-state models never mutate live state images speculatively. Instead, target verification records compact per-column transition deltas (`LinearReplayRecordLayout`) and folds strictly the accepted prefix into live state—capturing cross-block prefix checkpoints (`SpecCaptureTarget`) before live mutation so rejected drafts leave zero state residue.
4. **Graph-Preserving Scale Across Ranks & Roles**: Separate proposal, target, and decision graph phases keep heavy `K + 1` target verification graphs shared across sampling regimes. Synchronized `StepMode::ZeroSource` collective participation and split token-authority / device-retirement pipelining scale speculative decoding across coupled multi-rank domains and both unified and disaggregated Decode roles.

---

## 2. Four-Stage Speculative Pipeline & Retirement Overlap

Every speculative step verifies a width `W = K + 1` window (one committed anchor plus up to K proposed draft tokens) through four deterministic stages coordinated between L4 `EngineCore` and L2 model executors:

```mermaid
flowchart LR
    S1["Stage 1 · Draft Proposal\nResolve Anchor + Propose K Drafts\n(MTP Chain or Parallel DFlash Block)"]
    G{"Any Active\nGrammar Mask?"}
    HOST["Async Two-Phase Host Handshake\nDecisionNeeded(DraftProposal)\nCPU Mask Validation -> DecisionBatch"]
    S2["Stage 2 · Target Forward (W = K + 1)\nShared Trunk Graph Across Sampling Modes\nEmit Hidden States + Replay Records"]
    S3["Stage 3 · Verify & Accept\nBounded Candidate Reduction + Lossless Accept\n(Greedy / Sparse / Exact Residual)"]
    S4["Stage 4 · Fold, Commit & Align\nSide-Capture Checkpoints -> Fold Accepted State\nCommit Tokens + Align Draft Context"]
    EARLY["Early Token Authority (tokens_ready)\nLogical Commit -> Launch Next Proposal\n(Disjoint Flight Slot)"]
    RET["Background Device Retirement\n(device_retired)\nAdvance Epoch & Release Slot/Fences"]

    S1 --> G
    G -->|"No"| S2
    G -->|"Yes"| HOST
    HOST --> S2
    S2 --> S3
    S3 --> S4
    S4 --> EARLY
    S4 --> RET
```

- **Graph-Friendly Phase Decomposition**: Separating Stage 1 (draft proposal), Stage 2 (parallel `K + 1` target forward), and Stages 3–4 (verification, state folding, token commit, and draft alignment) lets all sampling regimes—greedy, stochastic, penalized, and grammar-constrained—reuse the exact same captured heavy target trunk graph. Under pipeline parallelism (`P > 1`), Stage 3 runs on the final output stage, broadcasts accepted counts backward outside graph capture, and lets every stage execute Stage 4 state folding in lockstep.
- **Decoupled Token Authority & Retirement Overlap (`FlightMode::SpeculativeFourStage`)**: Because each speculative transaction commits a variable token count (`1 .. K + 1`), logical commitment remains strictly one transaction at a time. When retirement overlap is enabled in `SpeculativePolicy` on durable-state models without host tiering, `StepOutcome` separates host-visible token commitment from full device retirement. Across both `ServingRole::Unified` and `ServingRole::DecodeOnly`, once all token authorities deliver committed tokens, `EngineCore` commits logically and immediately dispatches the next speculative step on a disjoint flight slot—hiding background recurrent-state folding behind the next draft proposal while keeping the retiring flight pinned in `FlightWindow` for drain, watchdog, and `RetirementFence` safety.

---

## 3. Draft Families: MTP, DFlash & DSpark

NInfer supports three complementary L2 draft architectures behind the uniform `SpeculativeKind` and `ProposalHeadMode` contracts:

| Dimension | `SpeculativeKind::Mtp` | `SpeculativeKind::DFlash` | `SpeculativeKind::DSpark` |
|---|---|---|---|
| **Draft Mechanism** | Autoregressive lightweight draft layers chained sequentially for K steps from the committed anchor and prior conditioning state. | Parallel masked-block draft model running all `K + 1` anchor and mask columns in one forward pass, conditioned on captured target hidden features. | Multi-layer parallel draft trunk with bidirectional temporary KV (`bidirectional_temp_kv`) followed by a K-step Markov proposal chain over top-`kMarkovProposalCandidates` transitions. |
| **Proposal Selection** | Sequential per-step greedy argmax feeding each drafted token into the next chain step. | Supports single-shot greedy blocks (DFlash1) and sparse conditional path selection (`candidate_selector_path`, DFlash2) producing a top-`kSparseSpeculativeCandidates` conditional proposal distribution and confidence score. | Exact-proposal Markov sampling (`SamplePurpose::MarkovProposal`) producing normalized per-step candidate IDs and probabilities for lossless `(P, Q)` rejection verification. |
| **Draft Context Storage** | Dedicated paged draft KV track and/or continuation state field updated only for accepted prefix columns during Stage 4 alignment. | Cyclic sliding-window draft KV fields inside the per-sequence state image (and optional full-history paged draft KV tracks), materialized from captured target layers with tail-window clipping for long prefills. | Reuses the model's shared compressed/SWA context representation without requiring a separate long-history draft KV track; optional in Prefill Form II (`encoder-bridge`) where Decode initializes drafting locally. |
| **Pipeline Parallelism (`P > 1`)** | Runs on the final stage that owns the output head and draft context. | Intermediate stages capture configured target hidden planes and relay them forward across `PpStageLink` multi-field frames to the final stage for draft KV materialization. | Runs on the final decoder stage alongside the main output head. |

- **Flexible Proposal Head Binding (`ProposalHeadMode`)**: Draft families support binding either the target model's own output head (`ProposalHeadMode::Main`) or a lightweight dedicated draft head (`ProposalHeadMode::Dedicated`)—including indexed vocabulary-subset heads where local rows map back to global token IDs through `CandidateSpec` without replicating full-vocabulary weights.

---

## 4. Unified Summary-Based Lossless Verification & Grammar Integrity

All vocabulary projection, sampling, and speculative acceptance operations execute through a single pointer-free O(V) reduction architecture in L1 (`include/ninfer/ops/sampling.h`):

- **Pointer-Free Per-Row Descriptors & VTP-Sharded State**: Every active row carries a 96-byte POD `SamplingRowDesc` (temperature, arbitrary `top_k`, `top_p`, `min_p`, repetition/presence/frequency penalties, RNG seed, banned tokens, and slot indices—zero device pointers). Penalty bitmaps/counts live in rank-local `ShardedPenaltyTable` (`output_bits`, `prompt_bits`, `output_counts`) covering only each rank's `[shard_begin, shard_begin + shard_rows)` vocabulary slice, and constrained grammar bitsets live in rank-local `ShardedGrammarMaskTable`.
- **Single-Round O(V_local) Shard Reduction**: `vocab_reduce_shards` applies penalties in canonical order (`repetition_penalty` over `prompt_bits | output_bits | drafts[0:t]` → `presence_penalty` → `frequency_penalty` → grammar masks and `min_tokens_remaining` bans), records exact unit-temperature logprob normalization when requested (`kFlagWantLogprobs`), and emits one compact 544-byte `ShardSummary` per column containing descending Top-`kUnifiedShardSummaryCap` (`64`) keys, temperature-scaled `(max_temp, sum_temp)`, exact `draft_score`, unclipped Gumbel winner, and allowed-token count.
- **Unified Sampling & Lossless Verification Primitives**:
  - `sample_from_summaries` merges `R = 1..16` gathered `ShardSummary` records for single-token prefill/decode sampling, emitting optional exact unit-temperature logprobs (`LogprobOutputs`) and flagging rows that need full-vocabulary tail cutoff resolution when `VTP == 1`.
  - `verify_accept_from_summaries` unifies greedy-draft MTP (point-mass `Q = delta(draft)`), sparse DFlash2 proposals, and exact Markov DSpark proposals into one `(P, Q)` lossless rejection verifier over `R = 1..16` gathered summaries, with per-step RNG nonces and disjoint `SamplePurpose` subkeys (`Prefill`, `Decode`, `SpeculativeAccept`, `SpeculativeCorrection`, `SpeculativeBonus`, `DFlashProposal`, `MarkovProposal`).
  - `local_exact_tail_sample` and `local_exact_tail_verify` execute graph-resident exact radix/pivot tail cutoffs on `VTP == 1` only for rows whose `tail_flags` bit is set (zero-cost no-op otherwise); on `VTP > 1`, clipped rows exceeding the top-64 summary mass safely renormalize within the exact global Top-64 without spilling truncated mass into unclipped Gumbel winners.
- **Two-Phase Constrained Grammar Verification (`DecisionStage::DraftProposal`)**: When any row in a speculative batch carries an active structured-output grammar, Stage 1 reads back proposed drafts to host and raises `DecisionNeeded`. L4 validates each sequence's draft chain against its incremental grammar state off the critical GPU path, truncates any invalid suffix into `SequenceDecisionInput`, and populates per-column bitmasks in `ShardedGrammarMaskTable` over the surviving prefix. When truncation occurs because a proposed draft violated the grammar, L4 sets `SamplingRowDesc::kFlagRejectAtExtent`, instructing `verify_accept_from_summaries` to draw from the exact rejection residual `(P - Q)+` at the truncation frontier rather than issuing an unconditional bonus draw—preserving exact constrained target probabilities.

---

## 5. Recurrent State Folding, Checkpointing & Adaptive Draft Control

### Replay-Record Folding & Cross-Boundary Checkpoints

Speculative verification requires special care for models with in-place recurrent states (linear attention, state-space layers, and short convolutions) because a `K + 1` target pass cannot know how many tokens will be accepted until Stage 3 completes:

- **Zero-Rollback Replay Folding (`LinearReplayRecordLayout`)**: During Stage 2, recurrent layers read the committed pre-step state image without overwriting it and emit compact per-column transition records parameterized by `LinearReplayKind` (covering scalar-gate and per-channel vector-gate recurrences as well as optional short-convolution lanes). In Stage 4, a single all-layer fold advances each row's live state across strictly its accepted column count—with exact numerical fidelity and optional asynchronous stream execution for retirement overlap.
- **Side-Capture Cross-Boundary Checkpoints (`SpecCaptureTarget`)**: Because one accepted speculative step can advance across a planned prefix-cache block boundary mid-step, `EngineCore` attaches `SpecCaptureTarget` descriptors naming the exact boundary column count and an isolated destination state slot. Stage 4 folds both recurrent replay records and draft sliding-window rings into the checkpoint slot strictly *before* live-state mutation overwrites the source state; L4 then publishes the checkpoint under its `CheckpointTier` if accepted tokens reach the boundary, or releases the slot cleanly under the step fence otherwise.

### Adaptive Draft Length Control (`AdaptiveSpecState`)

`EngineCore` tracks per-sequence speculative efficiency through `AdaptiveSpecState` governed by `SpeculativePolicy`:

- **Low-Concurrency Adaptive Shrink & Probe**: At low batch concurrency where speculative verification directly accelerates inter-token latency, an exponentially weighted acceptance rate shrinks the per-sequence draft budget when acceptance collapses and periodically probes upward to recover full draft length once context predictability improves.
- **High-Concurrency & Graph-Width Alignment**: At higher concurrency, draft budgets stay pinned to avoid asymmetric padding overhead across sibling rows. Across the domain, `DomainPlanner` aligns every replica's verify width inside `CollectiveGeometry` onto pre-captured graph verify widths so speculative steps never trigger runtime graph misses.

---

## 6. Multi-Rank Collectives, VocabTP & Disaggregated P/D Compatibility

### Cross-Replica Vocabulary Sharding & `ZeroSource` Parity

When data-parallel replicas share vocabulary shards (`VocabTp`) or expert parallelism (`Ep`), every rank in the coupled domain must execute identical collective sequences even when some replicas have no active local rows:

- **Single-Round VTP Summary Exchange Without Pointer-Locality Fallback**: Because `SamplingRowDesc` carries zero device pointers and both `ShardedPenaltyTable` and `ShardedGrammarMaskTable` are sharded directly across vocabulary ranks, coupled `VocabTp` replicas run one unified path across greedy, stochastic, penalized, and grammar-constrained batches. Ranks `AllGather` hidden states and exchange compact 544-byte `ShardSummary` payloads via `AllToAll`, keeping wire traffic orders of magnitude smaller than full logits without ever falling back to rank-local unsharded evaluation.
- **Uniform `StepMode::ZeroSource` Participation**: Idle replicas execute `StepMode::ZeroSource` commands carrying the domain's unified `CollectiveGeometry`. Across target trunk layers, MTP proposal chains, cross-replica DFlash proposal heads, and vocabulary verification, idle ranks supply zeroed dummy inputs to participate in every collective and pre-capture dedicated zero-source graphs at startup—preventing cross-replica draft interference and collective deadlock.

### Topology-Agnostic P/D Draft Handoff (`PdContextManifest`)

Disaggregated Prefill and Decode pools frequently run asymmetric topologies and optional draft heads:

- **Declarative Draft ABI Matching**: `PdInstanceLayout` publishes an independent draft ABI fingerprint alongside the main logical ABI fingerprint, and each exported request declares draft availability inside `PdContextManifest`.
- **Automatic Transfer or Graceful Non-Speculative Fallback**: When Prefill and Decode share a matching draft ABI and Prefill materialized draft context, `compile_pd_remap` includes optional draft KV tracks and draft state fields directly in the compiled transfer plan so Decode begins `StepMode::SpeculativeVerify` on its very first step. When Prefill ran without a draft head or with a mismatched draft ABI, Decode still imports the main KV and recurrent state seamlessly and caps that sequence's draft budget to zero (falling back to standard `StepMode::Decode` for that request) without failing the import or disabling speculation for other requests in the pool.
