#pragma once

#include <cstdint>
#include <optional>
#include <vector>

namespace ninfer::runtime::domain {

// Single-replica step mode: a replica NEVER merges Prefill and Decode within a single local step.
// Cross-replica coupled EP domains may run native Decode on replica A and native Prefill on
// replica B simultaneously, meeting strictly at the variable-length DistributedMoeBackend.
enum class StepMode : std::uint8_t {
    Idle = 0,
    Control,
    Decode,
    Prefill,
    Replay,
    ZeroSource
};

struct DecodeOffer {
    std::uint32_t runnable_rows    = 0;
    std::uint32_t max_draft_tokens = 0;
    // Sorted ascending CUDA Graph row buckets prepared on this replica (empty if Graph disabled).
    std::vector<std::uint32_t> graph_buckets;
    bool supports_eager = true;
    // Sequence IDs of runnable decode rows (used by PP > 1 micro-batch splitter).
    std::vector<std::uint64_t> sequence_ids;
    // True when speculative verification accepts variable token counts per step (falls back from
    // device-side single-graph lookahead to host-control overlap cleanly).
    bool variable_speculative_acceptance = false;
    // True when any runnable decode row requires full-vocabulary logits (Grammar Mask or Penalties).
    bool needs_full_logits = false;
    // True when Ordinary Decode collects target top-1 probabilities (KeysWithLse).
    bool wants_top1_probabilities = false;
    // Physical width captured by the speculative Verify CUDA Graph (draft_tokens + 1; e.g. 4 for
    // MTP draft=3). Even when remaining budget trims active MTP rounds to 1..draft-1, the captured
    // Verify Graph still replays at `graph_verify_width` so ZeroSource peers must match it!
    std::uint32_t graph_verify_width = 0;
};

struct PrefillOffer {
    std::uint32_t runnable_sequences     = 0;
    std::uint32_t total_remaining_tokens = 0;
    std::uint32_t max_chunk_tokens       = 0;
    std::uint32_t chunk_alignment        = 128;
    bool exclusive_phase                 = false; // e.g., Vision or non-MoE exclusive step
    bool moe_compatible                  = true;  // Can meet Decode replicas at variable-length MoE
    std::vector<std::uint64_t> sequence_ids;
    std::vector<std::uint32_t> sequence_remaining_tokens;
    bool needs_full_logits = false; // Any prefill row has Grammar Mask or Penalties
};

struct ControlOffer {
    std::uint32_t runnable_rows = 0;
    std::uint32_t traversals    = 1;
    bool exclusive_phase        = true;
    std::vector<std::uint64_t> sequence_ids;
};

struct ReplayOffer {
    std::uint32_t runnable_rows = 0;
    bool moe_compatible         = true;
    std::vector<std::uint64_t> sequence_ids;
};

// Lightweight pre-freeze scheduling offer emitted by one ReplicaStateOwner during `collect_offers`.
// Constructing an offer MUST NOT freeze Work, reserve an Executor frame, or mutate Session state.
struct ReplicaStepOffer {
    std::uint32_t replica_id          = 0;
    std::uint32_t free_compute_slots  = 0;
    // True when this replica's local GPU stream & collective enqueue order are ready for the next
    // step. Crucially, this does NOT require remote replicas to have completed Host CommitOutput
    // or global DeviceRetired of the previous step (non-lockstep progression).
    bool stream_order_ready              = true;
    bool has_context_op_blocking_compute = false;

    std::optional<ControlOffer> control;
    std::optional<DecodeOffer> decode;
    std::optional<PrefillOffer> prefill;
    std::optional<ReplayOffer> replay;

    [[nodiscard]] bool has_any_work() const noexcept {
        return control.has_value() || decode.has_value() || prefill.has_value() ||
               replay.has_value();
    }
};

// One disjoint micro-batch slice produced by `DomainStepPlanner` (always >= 1 slice for active work;
// >= PP disjoint slices when PP > 1 and sufficient concurrency / prompt tokens exist).
struct MicroBatchSlice {
    std::uint32_t micro_batch_index = 0;
    std::vector<std::uint64_t> sequence_ids;
    std::uint32_t token_budget = 0;
};

struct ReplicaStepDecision {
    std::uint32_t replica_id = 0;
    StepMode mode            = StepMode::Idle;
    bool use_cuda_graph      = false;
    // Common aligned CUDA Graph bucket when `use_cuda_graph == true`. Replicas with fewer active
    // rows pad upward to `graph_bucket_rows` instead of being kicked into ZeroSource ping-pong.
    std::uint32_t graph_bucket_rows    = 0;
    std::uint32_t draft_tokens         = 0;
    std::uint32_t prefill_token_budget = 0;
    // Upper bound on tokens any single replica in this coupled domain may submit in this step
    // (0 = unspecified / full cfg.max_local_tokens). Allows ZeroSource & hybrid peers to size
    // L2 device-driven MoE receive buffers tightly without Host sync.
    std::uint32_t domain_max_tokens = 0;
    // Number of model traversals for coupled-EP Control / matching ZeroSource rounds.
    std::uint32_t control_rounds = 1;
    // Coupled-domain MTP EP/vocab lockstep rounds (`mtp_ep > tp` or `vocab_tp > tp`): every replica
    // in the domain runs exact `mtp_rounds` MTP steps (padding trailing real/zero-source MTP steps)
    // BEFORE entering Main Target layers so coupled MTP collectives never deadlock.
    std::uint32_t mtp_rounds     = 0;
    std::uint32_t mtp_max_tokens = 0;
    // Coupled-domain vocabulary lockstep (`vocab_tp > tp`): agreed AllGather column count and
    // CoupledVocabMode (0=None, 1=Keys, 2=KeysWithLse, 3=FullLogits) across every replica.
    std::uint32_t vocab_slot_cols = 0;
    std::uint8_t vocab_mode       = 0;
    // True for lightweight ZeroSource service steps (direct DeviceRetired with zero Commit RTT).
    bool auto_retire = false;
    // True when this decision belongs to a coupled EP domain (guarantees ZeroSource fallback if
    // local materialization defers so coupled peers never deadlock on EP collectives).
    bool coupled_ep = false;
    // True when this Decode Graph step is eligible for Single-Graph Double-Slot Depth=1 lookahead.
    bool lookahead_eligible = false;
    std::vector<MicroBatchSlice> micro_batches;
};

struct DomainStepPlan {
    std::uint64_t step_id = 0;
    bool is_hybrid_step   = false;
    std::vector<ReplicaStepDecision> decisions;
};

} // namespace ninfer::runtime::domain
