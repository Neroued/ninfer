#pragma once

#include "common/step_meta.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/context_schema.h"
#include "deepseek_v41/execution/text.h"
#include "deepseek_v41/weights.h"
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

namespace ninfer::models::deepseek_v41 {

struct DeepSeekV41SamplingFlags {
    bool any_penalties            = false;
    bool any_masked_or_stochastic = false;
    bool any_logprobs             = false;
    std::int32_t max_top_logprobs = 0;
};

struct DeepSeekV41StepView {
    std::int32_t batch      = 0;
    std::int32_t width      = 0; // 0 for ragged
    std::int32_t tokens     = 0;
    std::int32_t max_seqlen = 0;

    Tensor token_ids{};               // I32 [N] or [W, B]
    Tensor positions{};               // I32 [N] or [W, B]
    Tensor cu_seqlens{};              // I32 [B + 1]
    Tensor table_rows{};              // I32 [B]
    Tensor valid_columns{};           // I32 [B]
    Tensor dspark_valid_columns{};    // I32 [B] (block_size for live rows, 0 for padded)
    Tensor live_rows{};               // I32 [B]
    Tensor src_state_offsets{};       // I64 [B]
    Tensor dst_state_offsets{};       // I64 [B]
    Tensor anchors{};                 // I32 [B]
    Tensor use_gpu_prev{};            // I32 [B]
    Tensor base_positions{};          // I32 [B]
    Tensor extents{};                 // I32 [B]
    Tensor step_nonces{};             // U64 [B]
    Tensor encoder_swa_valid_floor{}; // I32 [B]
    Tensor decoder_swa_valid_floor{}; // I32 [B]
    Tensor dspark_swa_valid_floor{};  // I32 [B]

    const ops::SamplingConfig* sampling_configs = nullptr;
    const ops::SamplingConfig* proposal_configs = nullptr;
    DeepSeekV41SamplingFlags sampling_flags{};

    // Ragged CED / YoCo / Form II / Vision / Engram metadata:
    std::uint32_t start_layer        = 0;
    bool is_kv_readonly_replay       = false;
    DecoderCompactionPlan compaction{};
    std::vector<BridgeSeqRange> bridge_ranges;
    Tensor engram_active_mask{};      // Optional Device U8 [N] (1=active, 0=vision)
    Tensor image_mask{};              // Optional Device U8 [N] (1=vision, 0=text) for all ragged stages
    Tensor form2_tail_image_mask{};   // Optional Device U8 [N] for Form II D start_layer=20

    // Per-row output mapping for ragged sampling (in decoder token coordinates [0, dec_tokens)).
    std::vector<std::int32_t> samp_dec_cols;
    std::vector<std::int32_t> samp_table_rows;
    std::vector<std::int32_t> samp_positions;
    std::vector<std::int32_t> samp_work_indices;

    [[nodiscard]] ops::RaggedBatchView ragged() const noexcept {
        return ops::RaggedBatchView{
            .cu_seqlens   = cu_seqlens,
            .table_rows   = table_rows,
            .positions    = positions,
            .num_seqs     = batch,
            .total_tokens = tokens,
            .max_seqlen   = max_seqlen,
        };
    }

    [[nodiscard]] ops::StateImageBatchView state(const DeepSeekV41ContextViews& ctx) const noexcept {
        return ctx.state(src_state_offsets, dst_state_offsets);
    }
};

struct DeepSeekV41StageOptions {
    Tensor token_counts{};                         // Optional Device I32 [vocab_size, max_seqs]
    std::span<const std::uint8_t> vision_mask_host{}; // Host U8 [N] (1=vision, 0=text) for ragged
    std::int32_t padded_rows           = 0;
    std::uint32_t flight_slot          = 0;
    std::uint64_t step_nonce_base      = 1;
    std::int32_t decoder_domain_max    = 0; // From CollectiveGeometry for YoCo coupled EP
    std::uint32_t decoder_tail_tokens  = 134;
    bool skip_sampling_configs         = false;
    bool encoder_only_prefill          = false;
};

// Pre-allocated single DeviceBuffer + per-flight pinned host staging buffers.
// Fixed device addresses guarantee CUDA Graph capture/replay invariance.
class DeepSeekV41StepMeta {
public:
    DeepSeekV41StepMeta(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                        std::int32_t max_tokens, std::int32_t max_batch, std::int32_t max_width,
                        std::int32_t device_id, std::uint32_t max_flight_slots = 4U,
                        bool force_full_vocab_mask = false, std::uint32_t public_vocab_size = 0U);

    [[nodiscard]] DeepSeekV41StepView
    stage_ragged(std::span<const model::SequenceStepWork> rows, const ExecutionView& exec,
                 const DeepSeekV41StageOptions& opts = {});

    [[nodiscard]] DeepSeekV41StepView
    stage_batched(std::span<const model::SequenceStepWork> rows, std::int32_t width,
                  const ExecutionView& exec, const DeepSeekV41StageOptions& opts = {});

    [[nodiscard]] DeepSeekV41SamplingFlags
    stage_decision(std::span<const model::SequenceStepWork> rows, const DeepSeekV41StepView& view,
                   const model::DecisionBatch& batch, bool is_spec, const Tensor& token_counts,
                   std::uint32_t flight_slot, const ExecutionView& exec);

    [[nodiscard]] const common::StepMetaLayout& layout() const noexcept { return base_layout_; }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return device_.size(); }
    [[nodiscard]] std::size_t pinned_bytes_total() const noexcept;

private:
    struct ExtraOffsets {
        std::size_t enc_floor_off       = 0;
        std::size_t dec_floor_off       = 0;
        std::size_t dspark_floor_off    = 0;
        std::size_t dspark_valid_off    = 0;
        std::size_t nonces_off          = 0;
        std::size_t proposal_cfgs_off   = 0;
        std::size_t ragged_cu_off       = 0;
        std::size_t ragged_toks_off     = 0;
        std::size_t ragged_pos_off      = 0;
        std::size_t dec_keep_cols_off   = 0;
        std::size_t dec_cu_off          = 0;
        std::size_t dec_pos_off         = 0;
        std::size_t dec_rows_off        = 0;
        std::size_t dec_src_state_off   = 0;
        std::size_t dec_dst_state_off   = 0;
        std::size_t dec_floor_comp_off  = 0;
        std::size_t dec_img_mask_off    = 0;
        std::size_t enc_img_mask_off    = 0;
        std::size_t eng_act_mask_off    = 0;
        std::size_t total_bytes         = 0;
    };

    const DeepSeekV41Config& cfg_;
    common::StepMetaLayout base_layout_;
    ExtraOffsets extra_;
    std::vector<TokenId> eos_;
    std::int32_t max_tokens_ = 0;
    std::int32_t max_batch_  = 0;
    std::int32_t max_width_  = 1;
    std::vector<PinnedHostBuffer> pinned_slots_;
    std::vector<PinnedHostBuffer> decision_slots_;
    DeviceBuffer device_;
};

} // namespace ninfer::models::deepseek_v41
