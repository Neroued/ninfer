#pragma once

#include "cuda_bridge.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/types.h"
#include "common/numeric/math.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x::candidates {

inline constexpr std::int32_t kFusedCandidatesBlockRows  = 128;
inline constexpr std::int32_t kFusedCandidatesMaxTopK    = 32;
inline constexpr std::int32_t kFusedCandidatesMaxTokens  = 32;

[[nodiscard]] inline bool can_fuse_linear_candidates(QType qtype, QuantLayout layout,
                                                     std::int32_t rows, std::int32_t k,
                                                     const CandidateSpec& spec,
                                                     ActivationPolicy policy,
                                                     std::int32_t tokens) noexcept {
    // Above kFusedCandidatesMaxTokens (32), a 128xCapacity fused tile would reload the entire
    // [N, K] weight matrix ceil(T/32) times; 2-pass TMA GEMM + post reads W once per 64-128 tokens.
    if (rows < 1 || tokens < 1 || tokens > kFusedCandidatesMaxTokens) { return false; }
    if (spec.kind == CandidateKind::TopK &&
        (spec.k < 1 || spec.k > kFusedCandidatesMaxTopK)) {
        return false;
    }
    if (qtype == QType::Q4_G64_FP16 && layout == QuantLayout::RowSplit) {
        return k >= 256 && (k % 256) == 0;
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16 && layout == QuantLayout::RowScale) {
        (void)policy;
        return k >= 128 && (k % 128) == 0;
    }
    if (qtype == QType::BF16 && layout == QuantLayout::Contiguous) {
        return k >= 64 && (k % 64) == 0;
    }
    return false;
}

[[nodiscard]] inline std::size_t fused_candidates_workspace_bytes(std::int32_t rows,
                                                                  std::int32_t tokens,
                                                                  const CandidateSpec& spec) noexcept {
    const std::int32_t groups = common::div_up(rows, kFusedCandidatesBlockRows);
    if (groups <= 1) { return 0; }
    std::size_t per_group_elems = 1;
    if (spec.kind == CandidateKind::Top1WithLse) {
        per_group_elems = 2; // {int64 max_key, double chunk_sum}
    } else if (spec.kind == CandidateKind::TopK) {
        per_group_elems = static_cast<std::size_t>(spec.k);
    }
    return common::align_up<256>(static_cast<std::size_t>(tokens) *
                                 static_cast<std::size_t>(groups) * per_group_elems *
                                 sizeof(std::int64_t));
}

void launch_fused_q4_candidates(const __nv_bfloat16* x, const std::uint8_t* codes,
                                const std::uint8_t* scales, const __nv_bfloat16* bias,
                                std::int64_t* out_keys, void* workspace, std::int32_t rows,
                                std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                                const CandidateSpec& spec, int dev, cudaStream_t stream);

void launch_fused_fp8_row_candidates(const __nv_bfloat16* x, const std::uint8_t* codes,
                                     const __nv_bfloat16* scales, const __nv_bfloat16* bias,
                                     std::int64_t* out_keys, void* workspace, std::int32_t rows,
                                     std::int32_t k, std::int32_t tokens, const CandidateSpec& spec,
                                     int dev, cudaStream_t stream);

void launch_fused_bf16_candidates(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                  const __nv_bfloat16* bias, std::int64_t* out_keys,
                                  void* workspace, std::int32_t rows, std::int32_t k,
                                  std::int32_t tokens, const CandidateSpec& spec,
                                  int dev, cudaStream_t stream);

} // namespace ninfer::ops::sm12x::candidates
