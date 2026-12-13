#pragma once

#include "common/step_meta.h"
#include "ninfer/ops/attention/qsa.h"
#include "qwen4/context_schema.h"

namespace ninfer::models::qwen4 {

class VisionItemStore;
struct Qwen4Weights;

struct Qwen4ContextViews {
    ops::PagedKvTrackView main_kv, main_qsa_index, mtp_kv, mtp_qsa_index;
    ops::StateFieldSlice gdn_recurrent, gdn_conv;
    ops::StateFieldSlice main_qsa_raw_keys, main_qsa_first_rope;
    ops::StateFieldSlice ple_conv_history, ple_raw_tail, sample_hidden;
    ops::StateFieldSlice mtp_conditioning, mtp_qsa_raw_keys, mtp_qsa_first_rope;
    ops::StateFieldSlice dflash_swa_k, dflash_swa_v;
    MemorySpan arena;
    std::size_t image_bytes = 0;

    [[nodiscard]] ops::StateImageBatchView state(const Tensor& src, const Tensor& dst) const;
    [[nodiscard]] ops::QsaTailStateView mtp_tail(const ops::StateImageBatchView& state) const;
};

[[nodiscard]] Qwen4ContextViews bind_qwen4_context(const Qwen4ContextLayout& layout,
                                                   MemorySpan arena, const FixedAuxPool& aux,
                                                   std::uint32_t cp_rank = 0);

struct Qwen4Capture {
    std::int32_t row                 = 0;
    std::int32_t conditioning_column = 0; // Flattened last Main column
    std::int32_t pair_begin          = 0;
    std::int32_t pair_count          = 0;
    Tensor cap_cols;    // Device I32 [1], adjusted for the missing initial pair
    Tensor destination; // Device I64 [1]
};

struct Qwen4StepView {
    std::int32_t batch = 0, width = 0; // width == 0 for ragged
    std::int32_t tokens = 0, max_seqlen = 0;
    Tensor token_ids, positions; // [N] or [W, B]
    Tensor rope_positions;       // Three axes, [N, 3] or [W, 3, B] in Tensor order
    Tensor cu_seqlens, table_rows, valid_columns, live_rows;
    Tensor src_state_offsets, dst_state_offsets;
    Tensor anchors, use_gpu_prev, base_positions, extents, last_columns;
    Tensor ple_prev_tails; // I32 [2, B], missing raw token == -1
    Tensor ple_token_ids;  // Current raw IDs, shares token_ids storage
    const ops::SamplingConfig* sampling_configs = nullptr;

    std::int32_t pairs = 0, max_pairs = 0;
    Tensor pair_cu_seqlens, skip_first, history_base, previous_rope;
    Tensor draft_positions, draft_rope, draft_valid; // [B,K], [3,B,K], [B,K]
    Tensor working_offsets; // I64 [B] offsets into a compact, private MTP tail batch
    std::vector<Qwen4Capture> captures;

    [[nodiscard]] ops::RaggedBatchView ragged() const;
    [[nodiscard]] ops::StateImageBatchView state(const Qwen4ContextViews& ctx) const;
};

struct Qwen4StageOptions {
    const VisionItemStore* vision = nullptr;
    Tensor token_counts{}; // Optional Device I32 [vocab_size, table_rows]
    std::span<const model::SpecCaptureTarget> captures{};
    std::int32_t padded_rows = 0; // Batched graph/collective envelope
};

// One per flight slot. Reuse only after the slot has retired. Identical physical shapes
// reuse the same device addresses, including when live lengths and masks change.
class Qwen4StepMeta {
public:
    Qwen4StepMeta(const Qwen4Config& cfg, const Qwen4Weights& weights, std::int32_t max_tokens,
                  std::int32_t max_batch, std::int32_t max_width, std::int32_t device_id);

    [[nodiscard]] Qwen4StepView stage_ragged(std::span<const model::SequenceStepWork> rows,
                                             const ExecutionView& exec,
                                             const Qwen4StageOptions& opts = {});
    [[nodiscard]] Qwen4StepView stage_batched(std::span<const model::SequenceStepWork> rows,
                                              std::int32_t width, const ExecutionView& exec,
                                              const Qwen4StageOptions& opts = {});

    [[nodiscard]] std::size_t device_bytes() const noexcept { return device_.size(); }

private:
    Qwen4StepView stage(std::span<const model::SequenceStepWork> rows, std::int32_t width,
                        const ExecutionView& exec, const Qwen4StageOptions& opts);
    common::StepMetaLayout layout_;
    std::vector<TokenId> eos_;
    std::int32_t max_tokens_;
    PinnedHostBuffer pinned_;
    DeviceBuffer device_;
};

} // namespace ninfer::models::qwen4
