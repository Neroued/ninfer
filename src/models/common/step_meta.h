#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/model/contract.h"
#include "ninfer/ops/sampling.h"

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
inline constexpr std::int32_t kMaxTopLogprobs = ops::kSamplerCandidateCap; // 20

// Fixed per-step Device metadata layout.
// Body-immutable fields precede `decision_begin_off`; decision-mutable fields
// (live_rows, extents, valid_cols, sampling_cfgs, compact grammar_masks) sit contiguously
// from `decision_begin_off` so Phase 2 (`on_decision_batch`) updates everything in 1 async DMA.
struct StepMetaLayout {
    std::size_t tokens_off          = 0;
    std::size_t positions_off       = 0;
    std::size_t prev_pos_off        = 0;
    std::size_t rope_positions_off  = 0;
    std::size_t prev_rope_pos_off   = 0;
    std::size_t table_rows_off      = 0;
    std::size_t use_gpu_prev_off    = 0;
    std::size_t state_src_off       = 0;
    std::size_t state_dst_off       = 0;
    std::size_t emb_enabled_off     = 0;
    std::size_t draft_valid_off     = 0;
    std::size_t decision_begin_off  = 0;
    std::size_t live_rows_off       = 0;
    std::size_t extents_off         = 0;
    std::size_t valid_cols_off      = 0;
    std::size_t sampling_cfgs_off   = 0;
    std::size_t header_bytes        = 0;
    std::size_t grammar_masks_off   = 0;
    std::size_t total_bytes         = 0;
    std::size_t decision_bytes      = 0; // total_bytes - decision_begin_off
    std::int32_t max_batch          = 0;
    std::int32_t max_w              = 0;
    std::int32_t mask_words         = 0; // Full-vocab words: ceil(vocab / 32)
    std::int32_t shard_word_begin   = 0; // vocab_shard_begin / 32
    std::int32_t shard_mask_words   = 0; // Words covering local VTP shard
    std::int32_t shard_vocab_origin = 0; // shard_word_begin * 32

    [[nodiscard]] static StepMetaLayout build(std::int32_t max_b, std::int32_t max_width,
                                              std::int32_t vocab_size,
                                              std::int32_t vocab_shard_begin,
                                              std::int32_t vocab_shard_rows);
};

// Deterministic byte offsets inside GpuStepContext::output_staging for tokens, counts, and logprobs.
struct OutputStagingLayout {
    std::int32_t rows   = 0;
    std::int32_t width  = 1;
    bool has_counts     = false;
    bool has_logprobs   = false;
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

class PenaltySeedStaging {
public:
    static constexpr std::size_t kChunkTokens = 16384;
    static constexpr std::size_t kSlots = 2;
    static constexpr std::size_t kChunkBytes = kChunkTokens * sizeof(std::int32_t);

    PenaltySeedStaging(const DeviceContext& ctx, std::size_t max_rows,
                       std::uint32_t token_domain, std::uint32_t row_width);

    void prepare_penalty_rows(std::span<const model::SequenceStepWork> rows, MemorySpan counts,
                              std::vector<bool>& row_penalties_zeroed, WorkspaceArena& ws,
                              const ExecutionView& exec);

private:
    struct Rebuild {
        std::uint32_t table_row;
        std::span<const TokenId> history;
        std::size_t seed_count;
    };
    std::uint32_t token_domain_;
    std::uint32_t row_width_;
    std::vector<Rebuild> rebuilds_;
    std::array<PinnedHostBuffer, kSlots> pinned_;
    std::array<CompletionEvent, kSlots> events_;
    std::array<bool, kSlots> slot_in_use_{};
    std::size_t next_slot_ = 0;
};

struct AdpSlotPlan {
    std::int32_t adp_rank = 0;
    std::int32_t B_slot   = 1;
    bool use_graph        = false;
    std::vector<std::int32_t> work_to_slot{};
};

struct EnvelopeSyncInfo {
    bool coupled               = false;
    bool domain_use_graph      = true;
    bool domain_is_spec        = false;
    bool domain_any_ragged     = false;
    bool domain_any_ms         = false;
    bool domain_any_lp         = false;
    bool domain_any_split_head = false;
    std::int32_t max_tokens    = 0;
    std::int32_t max_batch     = 0;
    std::int32_t verify_w      = 1;
    std::int32_t max_samp      = 0;
    std::int32_t max_mtp_pairs = 0;
};

[[nodiscard]] bool is_ragged_step(const model::StepCommand& cmd) noexcept;

// Lane counts are executor scratch. The mapping lives through retirement of its flight.
void compute_adp_slot_plan(const model::StepCommand& cmd, std::span<std::int32_t> lane_counts,
                           std::int32_t min_slot, std::span<const std::uint32_t> graph_buckets,
                           AdpSlotPlan& plan);

[[nodiscard]] EnvelopeSyncInfo analyze_envelope_sync(const model::CollectiveEnvelope* envelope,
                                                     bool is_coupled_dp,
                                                     std::span<std::int32_t> adp_counts = {}) noexcept;

// G-02: Compact shard-local grammar mask packer.
// Slices active columns (cols_per_row) of constrained rows to [shard_word_begin, shard_word_end)
// contiguously into dst_pinned_words and sets scfg.mask.{words, stride, vocab_begin}.
// Supports both full-vocab (mask_word_begin == 0) and pre-sharded masks from DistributedExecutionDriver.
[[nodiscard]] std::size_t pack_compact_grammar_mask_row(
    const StepMetaLayout& layout, const std::byte* fixed_meta_dev_base,
    ops::SamplingConfig& scfg, std::span<const std::uint32_t> full_mask, std::int32_t active_cols,
    std::uint32_t* dst_pinned_words, std::size_t& compact_words_cursor,
    std::uint32_t mask_word_begin = 0U);

[[nodiscard]] model::TokenLogprob unpack_token_logprob(const model::SequenceStepWork& w,
                                                       const OutputStagingLayout& sl,
                                                       ConstMemorySpan staging,
                                                       std::size_t flat_idx, TokenId tok_id);

} // namespace ninfer::models::common
