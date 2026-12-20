#pragma once

#include "common/step_meta.h"
#include "glm5next/config.h"
#include "glm5next/execution/comm_bindings.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/contract.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/views.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::glm5next {

struct Glm5NextWeights;

struct Glm5NextCapture {
    std::int32_t row                    = 0;
    std::int32_t conditioning_column    = 0; // Flattened last Main column
    std::int32_t pair_begin             = 0;
    std::int32_t pair_count             = 0;
    std::int32_t raw_cap_cols_host      = 0;
    std::int64_t src_state_offset_host  = -1;
    std::int64_t dst_state_offset_host  = -1;
    std::int64_t live_state_offset_host = -1;
    Tensor cap_cols{};     // Device I32 [1], adjusted for the missing initial pair (MTP)
    Tensor raw_cap_cols{}; // Device I32 [1], unadjusted cap_cols (KDA/KPool/DFlash2)
    Tensor source{};       // Device I64 [1], src_state_offset
    Tensor destination{};  // Device I64 [1], dst_state_offset
};

struct Glm5NextSamplingFlags {
    bool any_penalties            = false;
    bool any_masked_or_stochastic = false;
    bool any_logprobs             = false;
    std::int32_t max_top_logprobs = 0;
};

struct Glm5NextStepView {
    std::int32_t batch      = 0;
    std::int32_t width      = 0; // width == 0 for ragged
    std::int32_t tokens     = 0;
    std::int32_t max_seqlen = 0;
    Tensor token_ids{};          // I32 [N] or [W, B]
    Tensor positions{};          // I32 [N] or [W, B]
    Tensor cu_seqlens{};         // I32 [B + 1]
    Tensor table_rows{};         // I32 [B]
    Tensor valid_columns{};      // I32 [B]
    Tensor live_rows{};          // I32 [B]
    Tensor src_state_offsets{};  // I64 [B]
    Tensor dst_state_offsets{};  // I64 [B]
    Tensor anchors{};            // I32 [B]
    Tensor use_gpu_prev{};       // I32 [B]
    Tensor base_positions{};     // I32 [B]
    Tensor extents{};            // I32 [B]
    Tensor last_columns{};       // I32 [B] (per-row local last column index, -1 inactive)
    Tensor sample_cols{};        // I32 [B] (flattened column index of each row's last token, -1 inactive)
    const ops::SamplingConfig* sampling_configs = nullptr;
    std::size_t grammar_masks_off               = 0;
    Glm5NextSamplingFlags sampling_flags{};

    // MTP causal-pair & draft staging metadata
    std::int32_t pairs     = 0;
    std::int32_t max_pairs = 0;
    Tensor pair_cu_seqlens{}; // I32 [B + 1]
    Tensor skip_first{};      // I32 [B]
    Tensor history_base{};    // I32 [B]
    Tensor draft_positions{}; // I32 [B, K] (when width > 1)
    Tensor draft_valid{};     // I32 [B, K] (when width > 1)
    Tensor working_offsets{}; // I64 [B] offsets into scratch MTP KPool tail batch
    std::vector<Glm5NextCapture> captures;

    [[nodiscard]] ops::RaggedBatchView ragged() const;
    [[nodiscard]] ops::StateImageBatchView state(const Glm5NextContextViews& ctx) const noexcept;
};

struct Glm5NextStageOptions {
    Tensor token_counts{}; // Optional Device I32 [vocab_size, table_rows]
    std::span<const model::SpecCaptureTarget> captures{};
    std::int32_t padded_rows   = 0;     // Batched graph/collective envelope
    std::uint32_t flight_slot  = 0;     // Pinned host staging slot index
    bool skip_sampling_configs = false; // True on SplitHead / SpecGrammar Phase 1
};

// Pre-allocated single DeviceBuffer + per-flight pinned host staging buffers.
// Zero runtime allocation; fixed device addresses preserve CUDA Graph capture/replay invariance.
class Glm5NextStepMeta {
public:
    Glm5NextStepMeta(const Glm5NextConfig& cfg, const Glm5NextWeights& weights,
                     std::int32_t max_tokens, std::int32_t max_batch, std::int32_t max_width,
                     std::int32_t device_id, std::uint32_t max_flight_slots = 1U,
                     bool force_full_vocab_mask = false, std::uint32_t public_vocab_size = 0U);

    [[nodiscard]] Glm5NextStepView stage_ragged(std::span<const model::SequenceStepWork> rows,
                                                const ExecutionView& exec,
                                                const Glm5NextStageOptions& opts = {});

    [[nodiscard]] Glm5NextStepView stage_batched(std::span<const model::SequenceStepWork> rows,
                                                 std::int32_t width, const ExecutionView& exec,
                                                 const Glm5NextStageOptions& opts = {});

    // Phase 2 decision staging for SplitHead (HeadSampling) and SpecVerify (DraftProposal):
    // uploads updated live_rows/extents/valid_cols/sampling_cfgs and compact shard grammar masks.
    [[nodiscard]] Glm5NextSamplingFlags
    stage_decision(std::span<const model::SequenceStepWork> rows, const Glm5NextStepView& view,
                   const model::DecisionBatch& batch, bool is_spec, const Tensor& token_counts,
                   std::uint32_t flight_slot, const ExecutionView& exec);

    [[nodiscard]] const common::StepMetaLayout& layout() const noexcept { return layout_; }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return device_.size(); }
    [[nodiscard]] std::size_t pinned_bytes_total() const noexcept;

private:
    Glm5NextStepView stage(std::span<const model::SequenceStepWork> rows, std::int32_t width,
                           const ExecutionView& exec, const Glm5NextStageOptions& opts);

    common::StepMetaLayout layout_;
    std::vector<TokenId> eos_;
    std::int32_t max_tokens_ = 0;
    std::vector<PinnedHostBuffer> pinned_slots_;
    std::vector<PinnedHostBuffer> decision_slots_;
    DeviceBuffer device_;
};

} // namespace ninfer::models::glm5next
