#pragma once

#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "ninfer/ops/linear_attention/kda.h"
#include "ninfer/ops/linear_attention/types.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::common {

inline constexpr std::int32_t kLinearChunkSize  = 16;
inline constexpr std::int32_t kLinearHeadDim    = 128;
inline constexpr float kLinearQkL2NormEps       = 1.0e-6F;
inline constexpr std::int32_t kCausalConvWidth  = 4;

// Friend bridge exposing private ReplaySSM transition planes strictly inside src/ops/.
struct LinearReplayRecordAccess {
    template <class Plane>
    struct Planes {
        const Plane& key;
        const Plane& delta;
        const Plane& alpha;
    };

    static Planes<TensorRegion> planes(const LinearReplayRecordLayout& layout) noexcept {
        return {layout.key_, layout.delta_, layout.alpha_};
    }

    static Planes<Tensor> planes(const LinearRecurrenceRecordView& view) noexcept {
        return {view.key_, view.delta_, view.alpha_};
    }

    static Planes<Tensor> planes(const LinearReplayRecordView& view) noexcept {
        return planes(view.recurrence_);
    }

    static LinearRecurrenceRecordView make_view(LinearReplayKind kind, bool normalize_qk,
                                                Tensor key, Tensor delta, Tensor alpha) {
        return LinearRecurrenceRecordView(kind, normalize_qk, key, delta, alpha);
    }
};

struct ValidatedCausalConv {
    std::int32_t channels = 0;
    std::int32_t width    = 0; // W per sequence (or total_tokens for single/ragged)
    std::int32_t batch    = 1; // B (or num_seqs for ragged)
    std::int32_t split[3] = {0, 0, 0};
    bool is_split         = false;
    bool weight_is_fp32   = false;
    bool masked           = false;
    bool apply_silu       = true;
    bool pdl_dependent    = false;
    std::size_t state_field_offset = 0; // byte offset inside StateImage for layer_idx
};

struct ValidatedGdnOperands {
    LinearAttentionGeometry geometry{};
    std::int32_t width             = 0; // W (batched) or T (single) or N (ragged)
    std::int32_t batch             = 1; // B (batched) or 1 (single) or S (ragged)
    DType state_dtype              = DType::FP32;
    float scale                    = 0.0F;
    bool normalize_qk              = true;
    bool masked                    = false;
    bool has_state_in              = true; // false when single-seq state_in is empty (zero-init)
    std::size_t state_field_offset = 0;
};

struct ValidatedKdaOperands {
    LinearAttentionGeometry geometry{};
    std::int32_t width             = 0;
    std::int32_t batch             = 1;
    DType state_dtype              = DType::FP32;
    float lower_bound              = -5.0F;
    float scale                    = 0.0F;
    bool normalize_qk              = true;
    bool masked                    = false;
    bool has_state_in              = true;
    std::size_t state_field_offset = 0;
};

struct ValidatedReplayFold {
    LinearReplayKind kind                  = LinearReplayKind::Gdn;
    LinearAttentionGeometry geometry{};
    std::int32_t layers                    = 0;
    std::int32_t record_capacity           = 0;
    std::int32_t width                     = 0;
    std::int32_t conv_channels             = 0;
    std::int32_t active_rows               = 0;
    std::int32_t record_row_begin          = 0;
    DType state_dtype                      = DType::FP32;
    std::size_t recurrent_offset_bytes     = 0;
    std::size_t recurrent_layer_stride     = 0;
    std::size_t conv_offset_bytes          = 0;
    std::size_t conv_layer_stride          = 0;
    bool normalize_qk                      = true;
};

struct ValidatedGdnControlProj {
    std::int32_t value_heads = 0;
    std::int32_t hidden_dim  = 0;
    std::int32_t tokens      = 0;
    bool with_norm           = false;
    bool unit_offset         = true;
    bool has_residual        = false;
    float epsilon            = 0.0F;
};

[[nodiscard]] bool is_supported_linear_state_dtype(DType dtype) noexcept;
void check_linear_geometry(LinearAttentionGeometry geom, const char* op_name);
[[nodiscard]] float resolve_linear_scale(LinearAttentionGeometry geom, float requested_scale,
                                         const char* op_name);
void validate_linear_ragged_batch(const RaggedBatchView& batch, std::int32_t exec_device,
                                  const char* op_name);
[[nodiscard]] std::size_t validate_linear_state_view(const LinearStateView& view,
                                                     DType expected_dtype,
                                                     std::size_t expected_layer_bytes,
                                                     std::int32_t expected_seqs, bool read_only,
                                                     std::int32_t exec_device,
                                                     const char* op_name);

// CausalConv validators
[[nodiscard]] ValidatedCausalConv
validate_causal_conv_direct(const Tensor& x, const Tensor& weight, const Tensor& state_in,
                            const Tensor& state_out, const Tensor* out_single,
                            const CausalConvSplitOutputs* out_split, const CausalConvOptions& opts,
                            std::int32_t exec_device, const char* op_name);

[[nodiscard]] ValidatedCausalConv
validate_causal_conv_batched(const Tensor& x, const Tensor& weight, const LinearStateView& state,
                             const Tensor& valid_columns, const Tensor* conv_record,
                             const Tensor* out_single, const CausalConvSplitOutputs* out_split,
                             const CausalConvOptions& opts, std::int32_t exec_device,
                             const char* op_name);

[[nodiscard]] ValidatedCausalConv
validate_causal_conv_ragged(const Tensor& x, const Tensor& weight, const RaggedBatchView& batch,
                            const LinearStateView& state, const Tensor* out_single,
                            const CausalConvSplitOutputs* out_split, const CausalConvOptions& opts,
                            std::int32_t exec_device, const char* op_name);

// GDN validators
[[nodiscard]] ValidatedGdnOperands
validate_gdn_direct(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, LinearAttentionGeometry geometry, const Tensor& state_in,
                    const Tensor& state_out, const Tensor& out, const GdnOptions& opts,
                    std::int32_t exec_device, const char* op_name);

[[nodiscard]] ValidatedGdnOperands
validate_gdn_batched(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, const Tensor& valid_columns,
                     LinearAttentionGeometry geometry, const LinearStateView& state,
                     const LinearRecurrenceRecordView* record, const Tensor& out,
                     const GdnOptions& opts, std::int32_t exec_device, const char* op_name);

[[nodiscard]] ValidatedGdnOperands
validate_gdn_ragged(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, const RaggedBatchView& batch,
                    LinearAttentionGeometry geometry, const LinearStateView& state,
                    const Tensor& out, const GdnOptions& opts, std::int32_t exec_device,
                    const char* op_name);

// KDA validators
[[nodiscard]] ValidatedKdaOperands
validate_kda_direct(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                    LinearAttentionGeometry geometry, const Tensor& state_in,
                    const Tensor& state_out, const Tensor& out, const KdaOptions& opts,
                    std::int32_t exec_device, const char* op_name);

[[nodiscard]] ValidatedKdaOperands
validate_kda_batched(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                     const Tensor& valid_columns, LinearAttentionGeometry geometry,
                     const LinearStateView& state, const LinearRecurrenceRecordView* record,
                     const Tensor& out, const KdaOptions& opts, std::int32_t exec_device,
                     const char* op_name);

[[nodiscard]] ValidatedKdaOperands
validate_kda_ragged(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                    const Tensor& beta, const Tensor& a_log, const Tensor& dt_bias,
                    const RaggedBatchView& batch, LinearAttentionGeometry geometry,
                    const LinearStateView& state, const Tensor& out, const KdaOptions& opts,
                    std::int32_t exec_device, const char* op_name);

// Replay Fold validators (shared by GDN & KDA)
[[nodiscard]] ValidatedReplayFold
validate_replay_fold_device(LinearReplayKind expected_kind, const LinearReplayRecordView& records,
                            const LinearStateAllLayersView& states, const Tensor& commit_columns,
                            std::int32_t record_row_begin, std::int32_t exec_device,
                            const char* op_name);

[[nodiscard]] ValidatedReplayFold
validate_replay_fold_host(LinearReplayKind expected_kind, const LinearReplayRecordView& records,
                          const LinearStateAllLayersView& states,
                          std::span<const LinearReplayFoldRow> rows, std::int32_t record_row_begin,
                          std::int32_t exec_device, const char* op_name);

// GDN Control validators
[[nodiscard]] std::int32_t validate_gdn_control(const Tensor& a, const Tensor& b,
                                                const Tensor& a_log, const Tensor& dt_bias,
                                                const GdnControlOutputs& out,
                                                std::int32_t exec_device, const char* op_name);

[[nodiscard]] ValidatedGdnControlProj
validate_gdn_control_proj(const Tensor& x, const Tensor* norm_weight, float epsilon,
                          const Tensor& a_weight, const Tensor& b_weight, const Tensor& a_log,
                          const Tensor& dt_bias, const Tensor* normalized_out,
                          const GdnControlOutputs& out, bool unit_offset, std::int32_t exec_device,
                          const char* op_name, const Tensor* residual = nullptr,
                          const Tensor* residual_out = nullptr);

} // namespace ninfer::ops::common
