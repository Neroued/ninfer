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
// Sliced-K visits adjacent token tiles of a row group consecutively. Two
// tiles can reuse the same weight stripe before eviction, even for a large head.
inline constexpr int kSmallPanelTokens = 16;
inline constexpr int kQ4SlicedTokens = 8;
inline constexpr int kSlicedTokens = 64;
inline constexpr int kMergeKeys = 4096;

[[nodiscard]] inline int candidate_merge_chunks(int groups, int topk) noexcept {
    return common::div_up(groups * topk, kMergeKeys);
}

[[nodiscard]] inline int candidate_panel_rows(QType qtype, int k, int tokens, int rows,
                                               const CandidateSpec& spec) noexcept {
    // Every row of a complete 16-row panel survives a K16 merge. Store
    // the unsorted keys directly, leaving ranking to the hierarchical merge.
    if (qtype == QType::Q4_G64_FP16 && tokens <= kQ4SlicedTokens && rows > 16 &&
        rows % 16 == 0 && spec.kind == CandidateKind::TopK && spec.k == 16) {
        return 16;
    }
    if (qtype == QType::MXFP8) { return tokens <= kSmallPanelTokens ? 16 : 32; }
    if (qtype == QType::BF16 && k >= 1024) { return tokens <= kSmallPanelTokens ? 16 : 64; }
    return kFusedCandidatesBlockRows;
}

[[nodiscard]] inline int candidate_token_limit(QType qtype, int k, int rows,
                                                const CandidateSpec& spec) noexcept {
    if (qtype == QType::Q4_G64_FP16 ||
        candidate_panel_rows(qtype, k, 1, rows, spec) == kFusedCandidatesBlockRows) {
        return 32;
    }
    // Parallel BF16 selection makes two passes cheaper once the cost of
    // publishing and merging the sliced panels exceeds the logits traffic.
    // Small and remapped vocabularies keep the full-precision fused scores.
    if (rows > 4096 && !spec.row_to_global_ids && spec.kind == CandidateKind::TopK && spec.k > 1) {
        return qtype == QType::MXFP8 ? 32 : 48;
    }
    return kSlicedTokens;
}

[[nodiscard]] inline bool can_fuse_linear_candidates(QType qtype, QuantLayout layout,
                                                     std::int32_t rows, std::int32_t k,
                                                     const CandidateSpec& spec,
                                                     ActivationPolicy policy,
                                                     std::int32_t tokens) noexcept {
    if (rows < 1 || tokens < 1 || tokens > candidate_token_limit(qtype, k, rows, spec)) {
        return false;
    }
    if (spec.kind == CandidateKind::TopK &&
        (spec.k < 1 || spec.k > kFusedCandidatesMaxTopK)) {
        return false;
    }
    if (qtype == QType::Q4_G64_FP16 && layout == QuantLayout::RowSplit) {
        return k >= 256 && (k % 256) == 0;
    }
    if ((qtype == QType::FP8_E4M3FN_ROW_BF16 && layout == QuantLayout::RowScale) ||
        (qtype == QType::MXFP8 && layout == QuantLayout::RowGroupScale)) {
        (void)policy;
        return k >= 128 && (k % 128) == 0;
    }
    if (qtype == QType::BF16 && layout == QuantLayout::Contiguous) {
        return k >= 64 && (k % 64) == 0;
    }
    return false;
}

[[nodiscard]] inline std::size_t fused_candidates_workspace_bytes(QType qtype, int k, std::int32_t rows,
                                                                  std::int32_t tokens,
                                                                  const CandidateSpec& spec) noexcept {
    const std::int32_t groups = common::div_up(rows, candidate_panel_rows(qtype, k, tokens, rows, spec));
    if (groups <= 1) { return 0; }
    std::size_t per_group_elems = 1;
    if (spec.kind == CandidateKind::Top1WithLse) {
        per_group_elems = 2; // {int64 max_key, double chunk_sum}
    } else if (spec.kind == CandidateKind::TopK) {
        per_group_elems = static_cast<std::size_t>(spec.k);
    }
    const int chunks = spec.kind == CandidateKind::TopK ? candidate_merge_chunks(groups, spec.k) : 1;
    const std::size_t slots = static_cast<std::size_t>(groups) + (chunks > 1 ? chunks : 0);
    return common::align_up<256>(static_cast<std::size_t>(tokens) * slots * per_group_elems *
                                 sizeof(std::int64_t));
}

void launch_sliced_candidates(const __nv_bfloat16* x, const Weight& w, const __nv_bfloat16* bias,
                              std::int64_t* out_keys, void* workspace, std::int32_t tokens,
                              const CandidateSpec& spec, int dev, cudaStream_t stream);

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
