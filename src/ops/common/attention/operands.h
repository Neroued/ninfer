#pragma once

#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/attention/geometry.h"
#include "ninfer/ops/attention/sliding_window.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::common {

enum class KvCodecKind : std::uint8_t {
    Bf16F16  = 0,
    Bf16Bf16 = 1,
    Int8G64  = 2,
    Fp8G128  = 3,
    Nvfp4G16 = 4,
    K8V4     = 5,
};

struct ResolvedKvPlanes {
    KvCodecKind codec            = KvCodecKind::Bf16F16;
    std::size_t k_data_off       = 0;
    std::size_t v_data_off       = 0;
    std::size_t k_scale_off      = 0;
    std::size_t v_scale_off      = 0;
    bool has_k_scale             = false;
    bool has_v_scale             = false;
    bool host_direct             = false;
    bool hadamard_k              = false;
    bool hadamard_v              = false;
    std::uint32_t block_tokens   = 64;
    std::uint32_t max_pages      = 0;
    std::uint32_t swa_blocks     = 0;
    std::uint32_t cp_rank        = 0;
    std::uint32_t cp_size        = 1;
};

struct ValidatedDenseOperands {
    std::int32_t tokens   = 0;
    std::int64_t q_stride = 0; // token stride in elements (ne[2] stride)
    std::int64_t k_stride = 0;
    std::int64_t v_stride = 0;
    float scale           = 0.0F;
};

struct ValidatedCausalBatchedOperands {
    std::int32_t width    = 0;
    std::int32_t batch    = 0;
    bool appends_kv       = false;
    bool masked           = false;
    float scale           = 0.0F;
    ResolvedKvPlanes kv{};
};

struct ValidatedCausalRaggedOperands {
    std::int32_t total_tokens = 0;
    std::int32_t num_seqs     = 0;
    std::int32_t max_seqlen   = 0;
    bool appends_kv           = false;
    float scale               = 0.0F;
    ResolvedKvPlanes kv{};
};

struct ValidatedContextQueryOperands {
    std::int32_t tokens   = 0;
    std::int32_t batch    = 0;
    float scale           = 0.0F;
    ResolvedKvPlanes kv{};
};

struct ValidatedCyclicSwaOperands {
    std::int32_t tokens     = 0;
    std::int32_t batch      = 0;
    float scale             = 0.0F;
    bool v_is_f16           = true;
    std::size_t k_field_off = 0;
    std::size_t v_field_off = 0;
};

[[nodiscard]] float resolve_attention_scale(AttentionHeadGeometry geometry, float requested_scale,
                                            const char* op_name);

[[nodiscard]] KvCodecKind classify_kv_codec(const AttentionKvFormat& fmt,
                                            AttentionHeadGeometry geometry, const char* op_name);

[[nodiscard]] ResolvedKvPlanes validate_paged_kv_track(const PagedKvTrackView& track,
                                                       std::uint32_t layer_idx,
                                                       AttentionHeadGeometry geometry,
                                                       const AttentionMathOptions& opts,
                                                       std::int32_t exec_device,
                                                       const char* op_name);

void validate_math_options(const AttentionMathOptions& opts, AttentionHeadGeometry geometry,
                           std::int32_t tokens, std::int32_t batch, bool is_ragged,
                           std::int32_t exec_device, const Tensor& out, const char* op_name);

[[nodiscard]] ValidatedDenseOperands
validate_dense_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                         AttentionHeadGeometry geometry, const Tensor& out,
                         const AttentionMathOptions& opts, std::int32_t exec_device,
                         const char* op_name);

[[nodiscard]] ValidatedDenseOperands
validate_packed_varlen_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& cu_seqlens, AttentionHeadGeometry geometry,
                                 const Tensor& out, const AttentionMathOptions& opts,
                                 std::int32_t exec_device, std::int32_t& out_segments);

[[nodiscard]] ValidatedDenseOperands
validate_packed_uniform_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                  std::int32_t segment_length, AttentionHeadGeometry geometry,
                                  const Tensor& out, const AttentionMathOptions& opts,
                                  std::int32_t exec_device);

[[nodiscard]] ValidatedCausalBatchedOperands
validate_causal_paged_batched(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& table_rows, AttentionHeadGeometry geometry,
                              const PagedKvTrackView& track, std::uint32_t layer_idx,
                              const Tensor& out, const AttentionMathOptions& opts,
                              std::int32_t exec_device);

[[nodiscard]] ValidatedCausalRaggedOperands
validate_causal_paged_ragged(const Tensor& q, const Tensor& k, const Tensor& v,
                             const RaggedBatchView& batch, AttentionHeadGeometry geometry,
                             const PagedKvTrackView& track, std::uint32_t layer_idx,
                             const Tensor& out, const AttentionMathOptions& opts,
                             std::int32_t exec_device);

[[nodiscard]] ValidatedContextQueryOperands
validate_context_query_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                 const Tensor& context_lengths, const Tensor& valid_columns,
                                 const Tensor& table_rows, AttentionHeadGeometry geometry,
                                 const PagedKvTrackView& context, std::uint32_t layer_idx,
                                 const Tensor& out, const AttentionMathOptions& opts,
                                 std::int32_t exec_device);

[[nodiscard]] ValidatedCyclicSwaOperands
validate_cyclic_swa_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const CyclicWindowAnchor& anchor, const Tensor& valid_columns,
                              AttentionHeadGeometry geometry, std::uint32_t window,
                              CyclicWindowMode mode, const CyclicKvRingView& context,
                              const Tensor& out, const AttentionMathOptions& opts,
                              std::int32_t exec_device);

} // namespace ninfer::ops::common
