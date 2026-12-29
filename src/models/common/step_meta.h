#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::common {

inline constexpr std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

inline constexpr std::int32_t kMaxGraphWidth  = 8;
inline constexpr std::int32_t kMaxTopLogprobs = ops::kMaxTopLogprobs;

// Device views shared by the projection, summary reduction and local sampler.
// All-peer tensors have B * peers entries. Local tensors refer to B of those.
struct SamplingBatchView {
    const ops::SamplingRowDesc* rows_all_dev   = nullptr;
    const ops::SamplingRowDesc* rows_local_dev = nullptr;
    ops::ShardedPenaltyTable penalties{};
    ops::ShardedGrammarMaskTable masks{};
    Tensor positions_all, positions_local;
    Tensor nonces_all, nonces_local;
    Tensor live_rows_all, live_rows_local;
    Tensor valid_columns_all;
};

// Fixed per-step Device metadata layout.
// Body-immutable fields precede `decision_begin_off`; decision-mutable fields
// (live_rows, extents, valid_cols, peer descriptors, compact grammar_masks) sit contiguously
// from `decision_begin_off` so Phase 2 (`on_decision_batch`) updates everything in 1 async DMA.
struct StepMetaLayout {
    std::size_t tokens_off         = 0;
    std::size_t positions_off      = 0;
    std::size_t prev_pos_off       = 0;
    std::size_t rope_positions_off = 0;
    std::size_t prev_rope_pos_off  = 0;
    std::size_t table_rows_off     = 0;
    std::size_t use_gpu_prev_off   = 0;
    std::size_t state_src_off      = 0;
    std::size_t state_dst_off      = 0;
    std::size_t emb_enabled_off    = 0;
    std::size_t draft_valid_off    = 0;
    std::size_t decision_begin_off = 0;
    std::size_t live_rows_off      = 0;
    std::size_t extents_off        = 0;
    std::size_t valid_cols_off     = 0;
    // Peer-major [batch, vtp_peer_count] with the active padded batch as stride.
    std::size_t sampling_descs_off  = 0;
    std::size_t all_positions_off   = 0;
    std::size_t all_nonces_off      = 0;
    std::size_t all_live_rows_off   = 0;
    std::size_t all_valid_cols_off  = 0;
    std::size_t header_bytes        = 0;
    std::size_t grammar_masks_off   = 0;
    std::size_t total_bytes         = 0;
    std::size_t decision_bytes      = 0; // total_bytes - decision_begin_off
    std::int32_t max_batch          = 0;
    std::int32_t vtp_peer_count     = 1;
    std::int32_t max_eff_batch      = 0;
    std::int32_t max_w              = 0;
    std::int32_t mask_words         = 0; // Full-vocab words: ceil(vocab / 32)
    std::int32_t shard_word_begin   = 0; // vocab_shard_begin / 32
    std::int32_t shard_mask_words   = 0; // Words covering local VTP shard
    std::int32_t shard_vocab_origin = 0; // shard_word_begin * 32

    // The wire slice excludes padding. The device column stride covers the physical shard.
    [[nodiscard]] std::uint32_t wire_mask_words() const noexcept {
        return static_cast<std::uint32_t>(
            std::clamp(mask_words - shard_word_begin, 0, shard_mask_words));
    }

    [[nodiscard]] static StepMetaLayout build(std::int32_t max_b, std::int32_t max_width,
                                              std::int32_t vocab_size,
                                              std::int32_t vocab_shard_begin,
                                              std::int32_t vocab_shard_rows,
                                              std::int32_t vtp_peer_count = 1);
    [[nodiscard]] ops::ShardedGrammarMaskTable mask_table(const std::byte* dev_base,
                                                          std::int32_t total_cols,
                                                          std::int32_t device_id) const noexcept;
    // Bind the full mask capacity for replay, even when the capture batch is unmasked.
    [[nodiscard]] SamplingBatchView sampling_view(MemorySpan meta, std::int32_t batch,
                                                  std::uint32_t vtp_rank,
                                                  const ops::ShardedPenaltyTable& penalties) const;
};

// Deterministic byte offsets inside GpuStepContext::output_staging for tokens, counts, and
// logprobs.
struct OutputStagingLayout {
    std::int32_t rows     = 0;
    std::int32_t width    = 1;
    bool has_counts       = false;
    bool has_logprobs     = false;
    std::int32_t top_lp_k = 0;

    std::size_t tok_off     = 0;
    std::size_t tok_bytes   = 0;
    std::size_t cnt_off     = 0;
    std::size_t cnt_bytes   = 0;
    std::size_t slp_off     = 0;
    std::size_t slp_bytes   = 0;
    std::size_t tid_off     = 0;
    std::size_t tid_bytes   = 0;
    std::size_t tlp_off     = 0;
    std::size_t tlp_bytes   = 0;
    std::size_t total_bytes = 0;

    [[nodiscard]] static OutputStagingLayout compute(std::int32_t rows, std::int32_t width,
                                                     bool has_counts, bool has_logprobs,
                                                     std::int32_t top_lp_k) noexcept;
};

// Physical peers follow collective order. Penalty slots and decision batches
// instead use distinct replicas, even when several peers compute the same rows.
struct VtpPeerTopology {
    std::vector<std::uint32_t> peer_dp_ranks;
    std::vector<std::uint32_t> distinct_dp_ranks;
    std::vector<std::uint32_t> peer_replica_ordinal;
    bool is_replica_token_authority = false;
};

[[nodiscard]] VtpPeerTopology resolve_vtp_peer_replicas(const model::ExecutionTopology& topo,
                                                        std::uint32_t rank);

[[nodiscard]] std::vector<std::uint32_t>
vtp_expected_decision_replicas(const model::CollectiveEnvelope& env,
                               std::span<const std::uint32_t> distinct_dp_ranks,
                               bool is_split_head);

// One group-local shard per rank. Resets, history seeding, sampling and commit
// must be ordered on the same stream. The owner drains it before destruction.
class ShardedPenaltyState {
public:
    static constexpr std::size_t kChunkTokens = 16384;
    static constexpr std::size_t kChunkBytes  = kChunkTokens * sizeof(std::int32_t);

    ShardedPenaltyState(const DeviceContext& ctx, std::int32_t max_seqs_per_replica,
                        std::int32_t vtp_replicas, std::int32_t shard_begin,
                        std::int32_t shard_rows, bool enable_output_counts = true,
                        std::int32_t token_domain = 0);

    [[nodiscard]] static std::size_t device_bytes(std::int32_t max_seqs_per_replica,
                                                  std::int32_t vtp_replicas,
                                                  std::int32_t shard_rows,
                                                  bool enable_output_counts = true) noexcept;
    [[nodiscard]] std::size_t pinned_bytes() const noexcept;

    [[nodiscard]] ops::ShardedPenaltyTable view() const noexcept { return table_; }

    // Reset all state after graph warmup. Normal row reuse is driven by reset_penalties.
    void clear(const ExecutionView& exec);
    void prepare_penalty_slots(std::span<const model::SequenceStepWork> rows, WorkspaceArena& ws,
                               const ExecutionView& exec, std::uint32_t peer_replica_idx = 0);
    void prepare_penalty_slots(const model::CollectiveEnvelope& env,
                               std::span<const std::uint32_t> distinct_dp_ranks, WorkspaceArena& ws,
                               const ExecutionView& exec);

private:
    struct Upload {
        PinnedHostBuffer host;
        CompletionEvent copied;
        bool in_use = false;
    };

    Upload& acquire_upload();
    static void upload(Upload& src, MemorySpan dst, const ExecutionView& exec);

    std::int32_t max_seqs_;
    std::int32_t seed_rows_;
    DeviceBuffer storage_;
    ops::ShardedPenaltyTable table_;
    std::vector<bool> slot_zeroed_;
    std::array<Upload, 2> uploads_;
    std::size_t next_upload_ = 0;
};

struct EnvelopeSyncInfo {
    bool coupled               = false;
    bool domain_use_graph      = true;
    bool domain_is_spec        = false;
    bool domain_any_ragged     = false;
    bool domain_any_split_head = false;
    std::int32_t max_tokens    = 0;
    std::int32_t max_batch     = 0;
    std::int32_t verify_w      = 1;
    std::int32_t max_samp      = 0;
    std::int32_t max_mtp_pairs = 0;
};

[[nodiscard]] bool is_ragged_step(const model::StepCommand& cmd) noexcept;

[[nodiscard]] EnvelopeSyncInfo analyze_envelope_sync(const model::CollectiveEnvelope* envelope,
                                                     bool is_coupled_dp) noexcept;

// Include model EOS IDs before request-specific stop IDs for minimum-length bans.
[[nodiscard]] ops::SamplingRowDesc
build_sampling_row_desc(const model::SequenceStepWork& w, std::int32_t penalty_slot,
                        std::int32_t mask_slot, bool want_top1_prob = false,
                        bool reject_at_extent                  = false,
                        std::span<const TokenId> eos_token_ids = {}) noexcept;

// Pack active columns into the local shard. Both mask_slot and the cursor are
// measured in columns. Source words may be full-vocabulary or already sharded.
void pack_compact_grammar_mask_row(const StepMetaLayout& layout, ops::SamplingRowDesc& desc,
                                   std::span<const std::uint32_t> mask, std::int32_t active_cols,
                                   std::uint32_t* dst_pinned_words,
                                   std::int32_t& compact_cols_cursor,
                                   std::uint32_t mask_word_begin = 0U);

// Extract shard-local [shard_begin, shard_begin + shard_rows) bits from a global or
// word-sliced prompt bitmap into dst_words (size == ceil(shard_rows / 32)).
// Returns false when the source has no words overlapping this shard.
[[nodiscard]] bool pack_sharded_prompt_bitmap_words(std::span<const std::uint32_t> prompt_bitmap,
                                                    std::uint32_t bitmap_word_begin,
                                                    std::int32_t shard_begin,
                                                    std::int32_t shard_rows,
                                                    std::span<std::uint32_t> dst_words) noexcept;

[[nodiscard]] model::TokenLogprob unpack_token_logprob(const model::SequenceStepWork& w,
                                                       const OutputStagingLayout& sl,
                                                       ConstMemorySpan staging,
                                                       std::size_t flat_idx, TokenId tok_id);

// A decision is applied only once, after every served replica that deferred has replied.
struct SamplingDecisions {
    std::vector<std::uint32_t> expected;
    std::vector<model::DecisionBatch> replies;
    bool aborted = false;

    [[nodiscard]] bool collect(const model::DecisionBatch& reply);
};

// The envelope is borrowed for this step. The local span also supports single-rank
// calls with no envelope. A ragged batch projects only its sampled last columns.
struct SamplingStage {
    const VtpPeerTopology* peers              = nullptr;
    const model::CollectiveEnvelope* envelope = nullptr;
    ops::ShardedPenaltyTable penalties{};
    std::uint32_t rank          = 0;
    std::int32_t padded_samples = 0;
    std::uint64_t nonce_base    = 0;
    bool defer_masks            = false;
    // A compacted or bridged prefill can use a different logical origin. A
    // negative result means this row has no projected output column.
    int (*prefill_position)(const model::SequenceStepWork&) = nullptr;

    [[nodiscard]] SamplingDecisions decisions(const model::StepCommand& cmd, bool split_head) const;
};

struct StagedSampling {
    SamplingBatchView batch{};
    std::size_t mask_bytes        = 0;
    bool any_logprobs             = false;
    std::int32_t max_top_logprobs = 0;
};

// The caller uploads the completed header and variable payload in one transfer.
// Width zero denotes compacted ragged output. Padding is inactive on every peer.
[[nodiscard]] StagedSampling
pack_sampling_rows(const StepMetaLayout& layout, std::byte* host, MemorySpan device,
                   std::span<const model::SequenceStepWork> rows, std::int32_t batch,
                   std::int32_t width, const SamplingStage& stage, std::span<const TokenId> eos);

void upload_sampling_decisions(const StepMetaLayout& layout, PinnedHostBuffer& pinned,
                               MemorySpan device, std::span<const model::SequenceStepWork> rows,
                               std::int32_t batch, std::int32_t width, const SamplingStage& stage,
                               std::span<const model::DecisionBatch> replies,
                               std::span<const TokenId> eos, const ExecutionView& exec);

} // namespace ninfer::models::common
