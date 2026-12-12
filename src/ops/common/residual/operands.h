#pragma once

#include "ninfer/ops/residual/dynamic_grouped_conv.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "ninfer/ops/residual/ple.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::common {

// Exact 64-bit N-gram hash matching Qwen4 PLE specification (bit-exact U64 wrap + positive mod).
[[nodiscard]] constexpr std::uint32_t ngram_hash_row(std::int32_t x_id, std::int32_t p_id,
                                                     std::int32_t o_id, std::int32_t head,
                                                     const NgramHashParameters& hash,
                                                     std::int32_t eos) noexcept {
    const std::int32_t eff_o = (p_id == eos) ? eos : o_id;
    std::uint64_t u =
        (static_cast<std::uint64_t>(static_cast<std::int64_t>(x_id)) * hash.multipliers[0]) ^
        (static_cast<std::uint64_t>(static_cast<std::int64_t>(p_id)) * hash.multipliers[1]);
    if (head >= 8) {
        u ^= static_cast<std::uint64_t>(static_cast<std::int64_t>(eff_o)) * hash.multipliers[2];
    }
    const std::int64_t signed_u = static_cast<std::int64_t>(u);
    const std::int64_t mod_v    = static_cast<std::int64_t>(hash.vocab_sizes[static_cast<std::size_t>(head)]);
    std::int64_t rem            = signed_u % mod_v;
    if (rem < 0) { rem += mod_v; }
    return hash.offsets[static_cast<std::size_t>(head)] + static_cast<std::uint32_t>(rem);
}

struct ValidatedHcGeometry {
    std::int32_t hidden_size = 0;
    std::int32_t tokens      = 0;
};

struct HcMixWeightView {
    const Weight& down;
    const Weight& up;
    const Weight* inject;

    HcMixWeightView(const HcMixWeights& w) : down(w.down), up(w.up), inject(&w.inject) {}
    HcMixWeightView(const HcFinalMixWeights& w) : down(w.down), up(w.up), inject(nullptr) {}
};

struct ValidatedHcMixOperands {
    std::int32_t hidden_size     = 0;
    std::int32_t bottleneck      = 0;
    std::int32_t tokens          = 0;
    bool has_injection           = false; // for hc_combine_mix
    bool in_place_residual       = false;
};

[[nodiscard]] ValidatedHcGeometry validate_hc_expand_norm(const Tensor& embedding,
                                                          const Tensor& norm_weight, float epsilon,
                                                          const Tensor& residual,
                                                          const Tensor& normalized);

[[nodiscard]] ValidatedHcGeometry validate_hc_grouped_rmsnorm(const Tensor& residual,
                                                              const Tensor& norm_weight,
                                                              float epsilon,
                                                              const Tensor& normalized);

[[nodiscard]] ValidatedHcGeometry validate_hc_combine(const Tensor& residual,
                                                      const Tensor& block_output,
                                                      const Tensor& injection,
                                                      const Tensor& updated_residual);

[[nodiscard]] ValidatedHcGeometry validate_hc_stream_mean(const Tensor& residual,
                                                          const Tensor& output);

[[nodiscard]] ValidatedHcGeometry validate_hc_combine_norm(const Tensor& residual,
                                                           const Tensor& block_output,
                                                           const Tensor* injection,
                                                           const Tensor& next_norm_weight,
                                                           float epsilon,
                                                           const Tensor& updated_residual,
                                                           const Tensor& normalized);

void validate_hc_weight_shapes(const HcMixWeightView& weights, int hidden_size, const char* op);

[[nodiscard]] ValidatedHcMixOperands validate_hc_mix(const Tensor& normalized,
                                                     const HcMixWeightView& weights,
                                                     const Tensor& x_out,
                                                     const Tensor* injection_out);

[[nodiscard]] ValidatedHcMixOperands validate_hc_combine_mix(const Tensor& residual,
                                                             const Tensor& block_output,
                                                             const Tensor& injection,
                                                             const Tensor& next_norm_weight,
                                                             float epsilon,
                                                             const HcMixWeightView& weights,
                                                             const Tensor& updated_residual,
                                                             const Tensor& x_out,
                                                             const Tensor* next_injection_out);

struct ValidatedPleLookupOperands {
    std::int32_t tokens        = 0;
    std::int32_t batch         = 0;
    std::int32_t num_seqs      = 0;
    std::int32_t width         = 0;
    std::int32_t hidden_size   = 0;
    bool is_ragged             = false;
    QType format               = QType::NF4_G16_E4M3FN;
    QuantLayout layout         = QuantLayout::RowPagedG16_4K;
};

[[nodiscard]] ValidatedPleLookupOperands
validate_ple_lookup(const Tensor& token_ids, const Tensor* valid_columns,
                    const RaggedBatchView* ragged, const PleTokenTailView& before,
                    const NgramHashParameters& hash, std::int32_t eos,
                    std::span<const PleTableShard> shards, const Tensor& embedding);

struct ValidatedPleGateOperands {
    std::int32_t hidden_size = 0;
    std::int32_t tokens      = 0;
    std::int32_t batch       = 0;
    std::int32_t record_cols = 0;
    bool is_ragged           = false;
};

[[nodiscard]] ValidatedPleGateOperands
validate_ple_gate(const PleProjectionView& projected, const Tensor& residual,
                  const PleGateParameters& parameters, const Tensor* valid_columns,
                  const RaggedBatchView* ragged, const Tensor& record_values,
                  const Tensor* record_offsets, const Tensor& gated_value);

struct ValidatedPleConvOperands {
    std::int32_t hidden_size = 0;
    std::int32_t channels    = 0;
    std::int32_t tokens      = 0;
    std::int32_t batch       = 0;
    std::int32_t num_seqs    = 0;
    std::int32_t record_cols = 0;
    bool is_ragged           = false;
    bool has_norm            = false;
};

[[nodiscard]] ValidatedPleConvOperands
validate_ple_conv_add(const Tensor& residual, const Tensor& gated_value, const Tensor& kernel,
                      const Tensor* valid_columns, const RaggedBatchView* ragged,
                      const PleConvStateView& before, const Tensor& current_values,
                      const Tensor* current_offsets, const Tensor& updated_residual,
                      const PleConvNormOutput* norm);

[[nodiscard]] ValidatedPleConvOperands validate_ple_gate_conv_add(
    const PleProjectionView& projected, const Tensor& residual, const PleGateParameters& parameters,
    const Tensor& kernel, const Tensor& valid_columns, const PleConvStateView& before,
    const PleConvRecordWindowView* record_dest, const PleConvStateView* state_after,
    const Tensor* live_rows, const Tensor& updated_residual, const PleConvNormOutput* norm);

struct ValidatedPleExtractOperands {
    std::int32_t channels    = 0;
    std::int32_t batch       = 0;
    std::int32_t record_cols = 0;
    bool is_ragged           = false;
};

[[nodiscard]] ValidatedPleExtractOperands
validate_ple_state_extract(const PleConvStateView& before, const Tensor& record_values,
                           const Tensor* record_valid, const Tensor* accepted_columns,
                           const RaggedBatchView* ragged, const PleConvStateView& after,
                           const Tensor* live_rows);

struct PleTokenTailExtractShape {
    std::int32_t tokens   = 0;
    std::int32_t num_seqs = 0;
    bool is_ragged        = false;
};

[[nodiscard]] PleTokenTailExtractShape
validate_ple_token_tail_extract(const Tensor& token_ids, const Tensor* accepted_columns,
                                const RaggedBatchView* ragged, const PleTokenTailView& before,
                                const PleTokenTailView& after, const Tensor* live_rows);

[[nodiscard]] std::size_t ple_gate_conv_add_scratch_bytes(std::int32_t features,
                                                          std::int32_t max_tokens,
                                                          std::int32_t max_batch,
                                                          bool update_history);

struct ValidatedDynamicGroupedConv {
    std::int32_t hidden_size   = 0;
    std::int32_t width         = 0;
    std::int32_t batch         = 0;
    std::int32_t group_size    = 0;
    std::int32_t num_groups    = 0;
    std::int32_t side          = 0;
    std::int32_t delta_stride  = 0;
    std::int32_t delta_side_off = 0;
    bool base_has_two_sides    = false;
};

[[nodiscard]] ValidatedDynamicGroupedConv
validate_dynamic_grouped_conv(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                              const Tensor& out, const DynamicGroupedConvOptions& opts);

} // namespace ninfer::ops::common
