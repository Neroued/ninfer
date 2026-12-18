#pragma once

#include "common/linear/operands.h"
#include "common/linear/routing_types.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace ninfer::ops::sm12x::candidates {

inline constexpr std::int32_t kFusedCandidatesBlockRows      = 128;
inline constexpr std::int32_t kFusedCandidatesMxfp8BlockRows = 64;
inline constexpr std::int32_t kFusedCandidatesMaxTopK        = 32;
// Small-vocabulary sliced-K thresholds when div_up(V, 128) underfills SMs.
inline constexpr int kSmallPanelTokens = 16;
inline constexpr int kQ4SlicedTokens   = 8;
inline constexpr int kSlicedTokens     = 64;
inline constexpr int kMergeKeys        = 4096;

enum class CandidatesKernelId : std::uint32_t {
    kBf16Sliced16x16     = 9001,
    kBf16Sliced64x32     = 9002,
    kBf16GemvPublishAll  = 9003,
    kBf16Grouped128_T8   = 9011,
    kBf16Grouped128_T16  = 9012,
    kBf16Grouped128_T32  = 9013,
    kBf16Grouped128_T64  = 9014,
    kFp8RowGrouped128_T8 = 9021,
    kFp8RowGrouped128_T16 = 9022,
    kFp8RowGrouped128_T32 = 9023,
    kFp8RowGrouped128_T64 = 9024,
    kMxfp8Grouped64_T8   = 9031,
    kMxfp8Grouped64_T16  = 9032,
    kMxfp8Grouped64_T32  = 9033,
    kMxfp8Grouped64_T64  = 9034,
    kMxfp8Sliced16x16    = 9035,
    kMxfp8Sliced32x32    = 9036,
    kMxfp8GemvPublishAll = 9037,
    kQ4Sliced16x16       = 9041,
    kQ4Grouped128_T8     = 9042,
    kQ4Grouped128_T16    = 9043,
    kQ4Grouped128_T32    = 9044,
    kStage2Top1          = 9091,
    kStage2Top1Lse       = 9092,
    kStage2TopK          = 9093,
};

struct CandidatesKernelMeta {
    CandidatesKernelId id        = CandidatesKernelId::kBf16Grouped128_T8;
    const char* name             = "";
    QType qtype                  = QType::BF16;
    QuantLayout layout           = QuantLayout::Contiguous;
    std::int32_t panel_rows      = kFusedCandidatesBlockRows;
    std::int32_t tile_tokens     = 8;
    std::int32_t bk              = 64;
    std::int32_t warps_per_cta   = 8;
    std::int32_t k_warps         = 1;
    std::int32_t stages          = 2;
    std::int32_t align_k         = 64;
    std::int32_t min_k           = 64;
    std::int32_t smem_bytes      = 0;
    std::int32_t min_blocks_sm   = 1;
    bool token_fast_grid         = true;
    bool publish_all_only        = false;
    bool is_stage2               = false;
};

struct CandidatesOccInfo {
    CandidatesKernelId id        = CandidatesKernelId::kBf16Grouped128_T8;
    const char* name             = "";
    std::int32_t max_blocks_sm   = 0;
    std::int32_t warps_per_cta   = 0;
    std::int32_t num_regs        = 0;
    std::int32_t static_smem     = 0;
    std::int32_t dynamic_smem    = 0;
    std::int32_t local_mem_bytes = 0;
    bool probed                  = false;
};

inline constexpr std::array<CandidatesKernelMeta, 25> kCandidatesKernelMetas{{
    // BF16 fused candidates
    {CandidatesKernelId::kBf16Sliced16x16, "cand_bf16_sliced_16x16_kw16", QType::BF16,
     QuantLayout::Contiguous, 16, 16, 512, 16, 16, 2, 64, 1024, 65536, 1, true, false, false},
    {CandidatesKernelId::kBf16Sliced64x32, "cand_bf16_sliced_64x32_kw8", QType::BF16,
     QuantLayout::Contiguous, 64, 32, 256, 8, 8, 2, 64, 1024, 98304, 1, true, false, false},
    {CandidatesKernelId::kBf16GemvPublishAll, "cand_bf16_gemv_publish_all", QType::BF16,
     QuantLayout::Contiguous, 16, 1, 1024, 8, 4, 1, 1024, 1024, 128, 2, true, true, false},
    {CandidatesKernelId::kBf16Grouped128_T8, "cand_bf16_grouped_128x8", QType::BF16,
     QuantLayout::Contiguous, 128, 8, 64, 8, 1, 2, 64, 64, 34816, 2, true, false, false},
    {CandidatesKernelId::kBf16Grouped128_T16, "cand_bf16_grouped_128x16", QType::BF16,
     QuantLayout::Contiguous, 128, 16, 64, 8, 1, 2, 64, 64, 36864, 2, true, false, false},
    {CandidatesKernelId::kBf16Grouped128_T32, "cand_bf16_grouped_128x32", QType::BF16,
     QuantLayout::Contiguous, 128, 32, 64, 8, 1, 2, 64, 64, 40960, 2, true, false, false},
    {CandidatesKernelId::kBf16Grouped128_T64, "cand_bf16_grouped_128x64", QType::BF16,
     QuantLayout::Contiguous, 128, 64, 64, 8, 1, 2, 64, 64, 49152, 2, true, false, false},
    // FP8_ROW fused candidates
    {CandidatesKernelId::kFp8RowGrouped128_T8, "cand_fp8_row_grouped_128x8",
     QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 128, 8, 128, 8, 1, 2, 128, 128, 36864, 2,
     true, false, false},
    {CandidatesKernelId::kFp8RowGrouped128_T16, "cand_fp8_row_grouped_128x16",
     QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 128, 16, 128, 8, 1, 2, 128, 128, 40960, 2,
     true, false, false},
    {CandidatesKernelId::kFp8RowGrouped128_T32, "cand_fp8_row_grouped_128x32",
     QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 128, 32, 128, 8, 1, 2, 128, 128, 49152, 2,
     true, false, false},
    {CandidatesKernelId::kFp8RowGrouped128_T64, "cand_fp8_row_grouped_128x64",
     QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 128, 64, 128, 8, 1, 2, 128, 128, 65536, 1,
     true, false, false},
    // MXFP8 fused candidates (64-row 2-stage grouped + small-V sliced-K fallbacks)
    {CandidatesKernelId::kMxfp8Grouped64_T8, "cand_mxfp8_grouped_64x8", QType::MXFP8,
     QuantLayout::RowGroupScale, 64, 8, 128, 4, 1, 2, 128, 128, 20992, 4, true, false, false},
    {CandidatesKernelId::kMxfp8Grouped64_T16, "cand_mxfp8_grouped_64x16", QType::MXFP8,
     QuantLayout::RowGroupScale, 64, 16, 128, 4, 1, 2, 128, 128, 25088, 3, true, false, false},
    {CandidatesKernelId::kMxfp8Grouped64_T32, "cand_mxfp8_grouped_64x32", QType::MXFP8,
     QuantLayout::RowGroupScale, 64, 32, 128, 4, 1, 2, 128, 128, 33280, 2, true, false, false},
    {CandidatesKernelId::kMxfp8Grouped64_T64, "cand_mxfp8_grouped_64x64", QType::MXFP8,
     QuantLayout::RowGroupScale, 64, 64, 128, 4, 1, 2, 128, 128, 49664, 2, true, false, false},
    {CandidatesKernelId::kMxfp8Sliced16x16, "cand_mxfp8_sliced_16x16_kw8", QType::MXFP8,
     QuantLayout::RowGroupScale, 16, 16, 2048, 8, 8, 1, 128, 128, 99328, 1, true, false, false},
    {CandidatesKernelId::kMxfp8Sliced32x32, "cand_mxfp8_sliced_32x32_kw4", QType::MXFP8,
     QuantLayout::RowGroupScale, 32, 32, 512, 4, 4, 1, 128, 128, 49664, 2, true, false, false},
    {CandidatesKernelId::kMxfp8GemvPublishAll, "cand_mxfp8_sliced_8x1_publish_all", QType::MXFP8,
     QuantLayout::RowGroupScale, 16, 1, 2048, 16, 16, 2, 128, 128, 41984, 1, true, true, false},
    // Q4 fused candidates
    {CandidatesKernelId::kQ4Sliced16x16, "cand_q4_sliced_16x16_kw8", QType::Q4_G64_FP16,
     QuantLayout::RowSplit, 16, 16, 512, 8, 8, 2, 256, 256, 41472, 2, true, true, false},
    {CandidatesKernelId::kQ4Grouped128_T8, "cand_q4_grouped_128x8", QType::Q4_G64_FP16,
     QuantLayout::RowSplit, 128, 8, 256, 8, 1, 2, 256, 256, 43008, 2, true, false, false},
    {CandidatesKernelId::kQ4Grouped128_T16, "cand_q4_grouped_128x16", QType::Q4_G64_FP16,
     QuantLayout::RowSplit, 128, 16, 256, 8, 1, 2, 256, 256, 51200, 1, true, false, false},
    {CandidatesKernelId::kQ4Grouped128_T32, "cand_q4_grouped_128x32", QType::Q4_G64_FP16,
     QuantLayout::RowSplit, 128, 32, 256, 8, 1, 2, 256, 256, 67584, 1, true, false, false},
    // Stage-2 merge kernels
    {CandidatesKernelId::kStage2Top1, "cand_stage2_top1", QType::BF16, QuantLayout::Contiguous, 1,
     1, 1, 8, 1, 1, 1, 1, 256, 4, false, false, true},
    {CandidatesKernelId::kStage2Top1Lse, "cand_stage2_top1_lse", QType::BF16,
     QuantLayout::Contiguous, 1, 1, 1, 8, 1, 1, 1, 1, 528, 4, false, false, true},
    {CandidatesKernelId::kStage2TopK, "cand_stage2_topk", QType::BF16, QuantLayout::Contiguous, 1,
     1, 1, 8, 1, 1, 1, 1, 4096, 4, false, false, true},
}};

[[nodiscard]] constexpr std::span<const CandidatesKernelMeta>
default_candidates_kernel_metas() noexcept {
    return kCandidatesKernelMetas;
}

[[nodiscard]] constexpr int candidate_merge_chunks(int groups, int topk) noexcept {
    return common::div_up(groups * topk, kMergeKeys);
}

// Pure hardware/alignment legality for single-pass fused linear_candidates.
// No arbitrary token cutoffs: the physical cost model decides fused vs two-pass.
[[nodiscard]] constexpr bool can_fuse_linear_candidates_legal(QType qtype, QuantLayout layout,
                                                              std::int32_t rows, std::int32_t k,
                                                              const CandidateSpec& spec,
                                                              std::int32_t tokens) noexcept {
    if (rows < 1 || tokens < 1) { return false; }
    if (spec.kind == CandidateKind::TopK &&
        (spec.k < 1 || spec.k > kFusedCandidatesMaxTopK)) {
        return false;
    }
    if (qtype == QType::Q4_G64_FP16 && layout == QuantLayout::RowSplit) {
        return k >= 256 && (k % 256) == 0;
    }
    if ((qtype == QType::FP8_E4M3FN_ROW_BF16 && layout == QuantLayout::RowScale) ||
        (qtype == QType::MXFP8 && layout == QuantLayout::RowGroupScale)) {
        return k >= 128 && (k % 128) == 0;
    }
    if (qtype == QType::BF16 && layout == QuantLayout::Contiguous) {
        return k >= 64 && (k % 64) == 0;
    }
    return false;
}

[[nodiscard]] constexpr int candidate_panel_rows(QType qtype, int k, int tokens, int rows,
                                                 const CandidateSpec& spec) noexcept {
    // Small-vocabulary sliced panels keep SM occupancy high when div_up(rows, 128)
    // would underfill a wide GPU. Large vocabularies use wide grouped panels (64/128)
    // to minimize partial traffic (K_top < R_panel / 4) and maximize DRAM efficiency.
    if (qtype == QType::Q4_G64_FP16 && tokens <= kQ4SlicedTokens && rows > 16 && rows <= 8192 &&
        rows % 16 == 0 && spec.kind == CandidateKind::TopK && spec.k == 16) {
        return 16;
    }
    if (qtype == QType::MXFP8) { return kFusedCandidatesMxfp8BlockRows; }
    if (qtype == QType::BF16 && rows < 8192 && k >= 1024) {
        return tokens <= kSmallPanelTokens ? 16 : 64;
    }
    return kFusedCandidatesBlockRows;
}

[[nodiscard]] constexpr std::size_t
fused_candidates_workspace_bytes_for_panel(std::int32_t rows, std::int32_t tokens,
                                           const CandidateSpec& spec, int panel_rows) noexcept {
    if (rows < 1 || tokens < 1 || panel_rows < 1) { return 0; }
    const std::int32_t groups = common::div_up(rows, panel_rows);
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

[[nodiscard]] constexpr std::size_t fused_candidates_workspace_bytes(
    QType qtype, int k, std::int32_t rows, std::int32_t tokens, const CandidateSpec& spec) noexcept {
    return fused_candidates_workspace_bytes_for_panel(
        rows, tokens, spec, candidate_panel_rows(qtype, k, tokens, rows, spec));
}

[[nodiscard]] constexpr std::size_t two_pass_candidates_logits_bytes(std::int32_t rows,
                                                                     std::int32_t tokens) noexcept {
    if (rows < 1 || tokens < 1) { return 0; }
    return common::align_up<256>(static_cast<std::size_t>(rows) * static_cast<std::size_t>(tokens) *
                                 2ULL);
}

[[nodiscard]] constexpr std::size_t two_pass_candidates_post_partials_bytes(
    std::int32_t rows, std::int32_t tokens, const CandidateSpec& spec) noexcept {
    if (rows <= 4096 || tokens < 1) { return 0; }
    if (spec.kind != CandidateKind::TopK && spec.kind != CandidateKind::Top1) { return 0; }
    const std::size_t chunks = static_cast<std::size_t>(common::div_up(rows, 2048));
    const std::size_t eff_k =
        (spec.kind == CandidateKind::Top1) ? 1ULL : static_cast<std::size_t>(spec.k);
    return common::align_up<256>(chunks * eff_k * static_cast<std::size_t>(tokens) *
                                 sizeof(std::int64_t));
}

namespace detail {

[[nodiscard]] constexpr double eff_clock_ghz(const common::ChipHardwareProfile& hw) noexcept {
    return hw.sm_clock_ghz > 0.0 ? hw.sm_clock_ghz : 2.5;
}

[[nodiscard]] constexpr double eff_write_bw_gbps(const common::ChipHardwareProfile& hw) noexcept {
    return hw.hbm_write_bw_gbps > 0.0 ? hw.hbm_write_bw_gbps : hw.hbm_bw_gbps;
}

// SM12x GeForce (512 BF16 FLOPs/SM/clk) and GB10/workstation (1024) share 1:64 FP64
// throughput (2 FP64 ops/SM/clk), giving ~11.85 cycles/row for double exp() in a 16-warp CTA.
inline constexpr double kFp64LseCyclesPerRow = 11.85;

[[nodiscard]] inline double estimate_fallback_linear_us(const common::ChipHardwareProfile& hw,
                                                        QType qtype, ActivationPolicy policy,
                                                        int rows, int k, int tokens) noexcept {
    const double bpe = common::qtype_weight_bytes_per_elem(qtype);
    const double w_bytes =
        static_cast<double>(rows) * k * bpe + (qtype == QType::FP8_E4M3FN_ROW_BF16 ? 2.0 * rows : 0.0);
    const double x_bytes = 2.0 * k * tokens;
    const double y_bytes = 2.0 * rows * tokens;
    const bool use_a8 =
        common::policy_allows_path(policy, common::ActivationPath::A8) &&
        (qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::MXFP8);
    const double tc_peak = use_a8
                               ? (qtype == QType::MXFP8 ? hw.mxfp8_tflops : hw.fp8_tflops)
                               : hw.bf16_tflops;
    const double comp_eff = use_a8 ? 0.65 : 0.72;
    const int est_ctas = std::max(1, common::div_up(rows, 128) * common::div_up(tokens, 64));
    const double sat =
        common::eval_bw_sat(hw, static_cast<double>(std::min(est_ctas, hw.sm_count)) / hw.sm_count, true);
    const double read_us  = (w_bytes + x_bytes) / (1e3 * hw.hbm_bw_gbps * 0.96 * sat);
    const double write_us = y_bytes / (1e3 * eff_write_bw_gbps(hw));
    const double mem_us   = hw.mixed_bw_gbps > 0.0
                                ? std::max({read_us, write_us,
                                            (w_bytes + x_bytes + y_bytes) /
                                                (1e3 * hw.mixed_bw_gbps * 0.96 * sat)})
                                : (read_us + write_us);
    const double mma_us   = (2.0 * rows * k * tokens) / (1e6 * tc_peak * comp_eff);
    double deq_us         = 0.0;
    if (qtype == QType::Q4_G64_FP16) {
        const double deq_rate = 17.6 * (hw.sm_count / 170.0) * (eff_clock_ghz(hw) / 2.65);
        deq_us = (static_cast<double>(rows) * common::div_up(tokens, 64) * k) / (1e6 * deq_rate);
    }
    const double quant_us =
        use_a8 ? (hw.launch_overhead_us + 2.5 + 3.0 * k * tokens / (1e3 * hw.hbm_bw_gbps * 0.9))
               : 0.0;
    return hw.launch_overhead_us + 2.0 + std::max({mem_us, mma_us, deq_us}) + quant_us;
}

[[nodiscard]] inline const CandidatesKernelMeta*
select_fused_kernel_meta(QType qtype, int rows, int k, int tokens, const CandidateSpec& spec,
                         int panel_rows) noexcept {
    if (qtype == QType::BF16) {
        if (panel_rows == 16) {
            const bool pub = (tokens == 1 && rows > 16 && (rows % 16) == 0 &&
                              spec.kind == CandidateKind::TopK && spec.k == 16 && (k % 1024) == 0);
            const auto id = pub ? CandidatesKernelId::kBf16GemvPublishAll
                                : CandidatesKernelId::kBf16Sliced16x16;
            for (const auto& m : kCandidatesKernelMetas) {
                if (m.id == id) return &m;
            }
        }
        if (panel_rows == 64) {
            for (const auto& m : kCandidatesKernelMetas) {
                if (m.id == CandidatesKernelId::kBf16Sliced64x32) return &m;
            }
        }
        const auto id = tokens <= 8    ? CandidatesKernelId::kBf16Grouped128_T8
                        : tokens <= 16 ? CandidatesKernelId::kBf16Grouped128_T16
                        : tokens <= 32 ? CandidatesKernelId::kBf16Grouped128_T32
                                       : CandidatesKernelId::kBf16Grouped128_T64;
        for (const auto& m : kCandidatesKernelMetas) {
            if (m.id == id) return &m;
        }
    } else if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        const auto id = tokens <= 8    ? CandidatesKernelId::kFp8RowGrouped128_T8
                        : tokens <= 16 ? CandidatesKernelId::kFp8RowGrouped128_T16
                        : tokens <= 32 ? CandidatesKernelId::kFp8RowGrouped128_T32
                                       : CandidatesKernelId::kFp8RowGrouped128_T64;
        for (const auto& m : kCandidatesKernelMetas) {
            if (m.id == id) return &m;
        }
    } else if (qtype == QType::MXFP8) {
        if (panel_rows == 16) {
            const bool pub = (tokens == 1 && rows > 16 && (rows % 16) == 0 &&
                              spec.kind == CandidateKind::TopK && spec.k == 16);
            const auto id = pub ? CandidatesKernelId::kMxfp8GemvPublishAll
                                : CandidatesKernelId::kMxfp8Sliced16x16;
            for (const auto& m : kCandidatesKernelMetas) {
                if (m.id == id) return &m;
            }
        }
        if (panel_rows == 32) {
            for (const auto& m : kCandidatesKernelMetas) {
                if (m.id == CandidatesKernelId::kMxfp8Sliced32x32) return &m;
            }
        }
        const auto id = tokens <= 8    ? CandidatesKernelId::kMxfp8Grouped64_T8
                        : tokens <= 16 ? CandidatesKernelId::kMxfp8Grouped64_T16
                        : tokens <= 32 ? CandidatesKernelId::kMxfp8Grouped64_T32
                                       : CandidatesKernelId::kMxfp8Grouped64_T64;
        for (const auto& m : kCandidatesKernelMetas) {
            if (m.id == id) return &m;
        }
    } else if (qtype == QType::Q4_G64_FP16) {
        if (panel_rows == 16) {
            for (const auto& m : kCandidatesKernelMetas) {
                if (m.id == CandidatesKernelId::kQ4Sliced16x16) return &m;
            }
        }
        const auto id = tokens <= 8    ? CandidatesKernelId::kQ4Grouped128_T8
                        : tokens <= 16 ? CandidatesKernelId::kQ4Grouped128_T16
                                       : CandidatesKernelId::kQ4Grouped128_T32;
        for (const auto& m : kCandidatesKernelMetas) {
            if (m.id == id) return &m;
        }
    }
    return nullptr;
}

} // namespace detail

// First-principles cost model for two-pass bf16::launch_bf16_candidates_post.
// Explicitly captures:
//   - Reading back 2 * rows * tokens BF16 logits (L2-warm vs DRAM-bound);
//   - Single-CTA-per-token FP64 exp() cost in candidates_top1_lse_from_bf16_kernel;
//   - Single-CTA serial k-pass cost for small rows <= 4096 TopK;
//   - 2-stage parallel compact (32-bit) vs 64-bit (row_to_global_ids) selection for rows > 4096.
[[nodiscard]] inline double
estimate_two_pass_candidates_post_us(const common::ChipHardwareProfile& hw, int rows, int tokens,
                                     const CandidateSpec& spec) noexcept {
    const double clk = detail::eff_clock_ghz(hw);
    const double logits_bytes = 2.0 * static_cast<double>(rows) * tokens;
    const double l2_bytes     = static_cast<double>(hw.l2_bytes);
    const double hbm_read_bw  = hw.hbm_bw_gbps;
    const double write_bw     = detail::eff_write_bw_gbps(hw);
    // Small logits fit in L2 right after linear(); larger logits stream through HBM.
    const double l2_frac      = std::clamp(1.0 - (logits_bytes / (0.35 * l2_bytes)), 0.0, 0.75);
    const double eff_read_bw  = hbm_read_bw * (1.0 - l2_frac) + (hw.l2_bw_gbps * 0.45) * l2_frac;
    const int eff_k           = (spec.kind == CandidateKind::TopK) ? spec.k : 1;

    if (spec.kind == CandidateKind::Top1WithLse) {
        // candidates_top1_lse_from_bf16_kernel<<<tokens, 512>>>:
        // 1 CTA per token executes 2 passes over logits + `rows` FP64 exp() calls.
        const int waves       = common::div_up(tokens, hw.sm_count);
        const double sat      = common::eval_bw_sat(
            hw, static_cast<double>(std::min(tokens, hw.sm_count)) / hw.sm_count, true);
        const double read_us  = (2.0 * logits_bytes) / (1e3 * hbm_read_bw * 0.80 * sat);
        const double exp_us   = static_cast<double>(waves) * rows * detail::kFp64LseCyclesPerRow /
                                (1e3 * clk);
        return hw.launch_overhead_us + 2.0 + std::max(read_us, exp_us);
    }

    if (rows <= 4096) {
        const int waves  = common::div_up(tokens, hw.sm_count);
        const double sat = common::eval_bw_sat(
            hw, static_cast<double>(std::min(tokens, hw.sm_count)) / hw.sm_count, true);
        if (spec.kind == CandidateKind::Top1) {
            const double read_us = logits_bytes / (1e3 * eff_read_bw * sat);
            return hw.launch_overhead_us + 1.8 + read_us;
        }
        // candidates_topk_from_bf16_kernel: `eff_k` full passes over `rows` per CTA.
        const double read_us =
            (static_cast<double>(eff_k) * logits_bytes) / (1e3 * hw.l2_bw_gbps * 0.35 * sat);
        const double scan_us =
            static_cast<double>(waves) * rows * eff_k * 0.55 / (1e3 * clk);
        return hw.launch_overhead_us + 2.0 + std::max(read_us, scan_us);
    }

    // rows > 4096, Top1 or TopK: 2-stage parallel selection (chunks = div_up(rows, 2048)).
    const int chunks           = common::div_up(rows, 2048);
    const int s1_ctas          = chunks * tokens;
    const double s1_sat        = common::eval_bw_sat(
        hw, static_cast<double>(std::min(s1_ctas, hw.sm_count)) / hw.sm_count, true);
    const double partial_bytes = static_cast<double>(chunks) * eff_k * tokens * 8.0;
    const double s1_read_us    = logits_bytes / (1e3 * eff_read_bw * 0.82 * s1_sat);
    const double s1_write_us   = partial_bytes / (1e3 * write_bw);
    const bool use_compact     = (!spec.row_to_global_ids && eff_k >= 8 && eff_k <= 32);
    const int s1_waves         = common::div_up(s1_ctas, hw.sm_count * 4);
    const double s1_comp_us =
        use_compact
            ? static_cast<double>(s1_waves) * (0.45 + 0.08 * eff_k) * (2.65 / clk)
            : static_cast<double>(s1_waves) * (0.35 + (eff_k > 1 ? 0.55 * eff_k : 0.0)) * (2.65 / clk);
    const double s1_us = hw.launch_overhead_us + 2.0 + std::max(s1_read_us + s1_write_us, s1_comp_us);

    // Stage-2 merge: grid = tokens, 512 threads, `eff_k` passes over `chunks * eff_k` keys.
    const int s2_waves    = common::div_up(tokens, hw.sm_count);
    const double s2_sat   = common::eval_bw_sat(
        hw, static_cast<double>(std::min(tokens, hw.sm_count)) / hw.sm_count, true);
    const double s2_bw    = partial_bytes < 0.5 * l2_bytes ? (hw.l2_bw_gbps * 0.5) : hbm_read_bw;
    const double s2_mem   = partial_bytes / (1e3 * s2_bw * s2_sat);
    const double s2_comp  = static_cast<double>(s2_waves) *
                            (1.2 + 0.0045 * chunks * eff_k * (eff_k > 1 ? 1.8 : 1.0)) * (2.65 / clk);
    const double s2_us    = hw.launch_overhead_us + 1.5 + std::max(s2_mem, s2_comp);
    return s1_us + s2_us;
}

// First-principles cost model for fused Stage-1 + Stage-2 candidate reduction.
// Explicitly accounts for:
//   1. Weight DRAM reads with TokenFast L2 weight-stripe reuse when tiles_n > 1;
//   2. A16 BF16 Tensor Core compute (vs A8 on two-pass!) and Q4/FP8/MXFP8 dequant roof;
//   3. 2x Partial round-trip traffic (Stage-1 write [T, groups, K_eff] x 8B + Stage-2 read,
//      plus secondary 2-level merge round-trip when chunks > 1), exposing K_top < R_panel / 4;
//   4. Parallel FP64 LSE exp() in Stage-1 and Stage-2 (`groups` vs `rows`);
//   5. Active SM saturation & wave quantization for small vocabularies (e.g. V = 4096).
struct FusedCandidatesBreakdown {
    int panel_rows               = kFusedCandidatesBlockRows;
    double stage1_us             = 0.0;
    double stage2_us             = 0.0;
    double total_us              = 0.0;
    std::size_t partial_bytes    = 0;
    std::size_t workspace_bytes  = 0;
};

[[nodiscard]] inline FusedCandidatesBreakdown
estimate_fused_candidates_cost(const common::ChipHardwareProfile& hw, QType qtype, int rows, int k,
                               int tokens, const CandidateSpec& spec, int panel_rows) noexcept {
    FusedCandidatesBreakdown out{};
    out.panel_rows = panel_rows;
    const auto* meta = detail::select_fused_kernel_meta(qtype, rows, k, tokens, spec, panel_rows);
    if (!meta) {
        out.total_us = std::numeric_limits<double>::infinity();
        return out;
    }

    const int bm         = meta->panel_rows;
    const int bn         = meta->tile_tokens;
    const int groups     = common::div_up(rows, bm);
    const int tiles_n    = common::div_up(tokens, bn);
    const int total_ctas = groups * tiles_n;
    const int occ        = std::max(1, meta->min_blocks_sm);
    const int slots      = hw.sm_count * occ;
    const int active_sms = std::min(total_ctas, hw.sm_count);
    const double sat =
        common::eval_bw_sat(hw, static_cast<double>(active_sms) / hw.sm_count, meta->warps_per_cta >= 8);
    const double clk      = detail::eff_clock_ghz(hw);
    const double write_bw = detail::eff_write_bw_gbps(hw);

    const int eff_k = (spec.kind == CandidateKind::TopK) ? spec.k : 1;
    const int per_group_elems =
        (spec.kind == CandidateKind::Top1WithLse) ? 2 : eff_k;
    const int chunks =
        (spec.kind == CandidateKind::TopK && groups > 1) ? candidate_merge_chunks(groups, eff_k) : 1;

    out.partial_bytes =
        groups <= 1 ? 0ULL
                    : static_cast<std::size_t>(tokens) * static_cast<std::size_t>(groups) *
                          static_cast<std::size_t>(per_group_elems) * sizeof(std::int64_t);
    out.workspace_bytes = fused_candidates_workspace_bytes_for_panel(rows, tokens, spec, bm);

    // 1. Stage-1 weight + activation DRAM/L2 traffic.
    const double bpe = common::qtype_weight_bytes_per_elem(qtype);
    const double w_bytes =
        static_cast<double>(rows) * k * bpe + (qtype == QType::FP8_E4M3FN_ROW_BF16 ? 2.0 * rows : 0.0);
    const double x_bytes = 2.0 * static_cast<double>(k) * tokens;

    // With TokenFast grid, `tiles_n` paired CTAs step through K-tiles in lockstep,
    // so the live L2 working set per stripe is bounded by a small K-window (~8*bk), not full K.
    double w_dram_passes = 1.0;
    if (tiles_n > 1) {
        if (meta->token_fast_grid) {
            const int live_k          = std::min(k, meta->bk * 8);
            const double stripe_bytes = static_cast<double>(bm) * live_k * bpe;
            const int active_stripes  = common::div_up(std::min(total_ctas, slots), tiles_n);
            const double working_set  = static_cast<double>(active_stripes) * stripe_bytes;
            const double l2_cap       = static_cast<double>(hw.l2_bytes);
            const double miss_frac =
                std::clamp((working_set - 0.65 * l2_cap) / (0.55 * l2_cap), 0.0, 1.0);
            // Asynchronous CTA skew across SMs causes a small (~15%) L2 miss tail even when fitting L2.
            w_dram_passes = 1.0 + static_cast<double>(tiles_n - 1) * std::max(0.15, miss_frac);
        } else {
            w_dram_passes = (w_bytes > static_cast<double>(hw.l2_bytes)) ? static_cast<double>(tiles_n) : 1.0;
        }
    }
    const double r_bytes =
        w_bytes * w_dram_passes +
        x_bytes * (x_bytes > static_cast<double>(hw.l2_bytes) ? static_cast<double>(groups) : 1.0);
    const double l2_traffic = w_bytes * tiles_n + x_bytes * groups;
    const double z_bytes =
        groups <= 1 ? static_cast<double>(tokens) * per_group_elems * 8.0
                    : static_cast<double>(out.partial_bytes);

    // Effective DRAM bandwidth utilization by kernel family (stages=1 occ=1 stalls cp.async;
    // narrow 4-warp occ=2 = 8 warps/SM at bn=32 has slight latency-hiding headroom loss).
    const double bw_eff =
        (meta->stages == 1 && occ == 1) ? 0.86
        : (qtype == QType::Q4_G64_FP16 && bm == 16) ? 0.72
        : (qtype == QType::MXFP8 && bm == 64 && bn == 32) ? 0.93
        : (qtype == QType::Q4_G64_FP16) ? 0.98
        : 1.00;
    const double read_us  = r_bytes / (1e3 * hw.hbm_bw_gbps * bw_eff * sat);
    const double write_us = z_bytes / (1e3 * write_bw);
    // Blend pure-read BW (`hbm_bw_gbps * bw_eff`) into `mixed_bw_gbps` by actual write share
    // so near-pure-read fused paths (tiny partial outputs) do not pay a 50/50 R/W bus penalty.
    const double total_rw = r_bytes + z_bytes;
    const double w_frac   = total_rw > 0.0 ? (z_bytes / total_rw) : 0.0;
    const double mix_w    = std::clamp(w_frac / 0.20, 0.0, 1.0);
    const double eff_mix  = hw.mixed_bw_gbps > 0.0
                                ? (hw.hbm_bw_gbps * bw_eff * (1.0 - mix_w) + hw.mixed_bw_gbps * mix_w)
                                : 0.0;
    const double rw_us    = eff_mix > 0.0
                                ? std::max({read_us, write_us, total_rw / (1e3 * eff_mix * sat)})
                                : (read_us + write_us);
    const double mem_us   = std::max(rw_us, l2_traffic / (1e3 * hw.l2_bw_gbps * 0.85));

    // 2. Stage-1 A16 BF16 Tensor Core compute & dequant roof with wave quantization and SM fill.
    // Integer wave quantization: partial final waves still occupy full CTA execution latency.
    const int waves              = common::div_up(total_ctas, slots);
    const int active_slots       = std::min(total_ctas, slots);
    const double layers_per_sm   = static_cast<double>(active_slots) / active_sms;
    const double sm_frac         = static_cast<double>(active_sms) / hw.sm_count;
    const double warps_per_sm    = static_cast<double>(meta->warps_per_cta) * layers_per_sm;
    const double wave_work_scale =
        (total_ctas > slots)
            ? (static_cast<double>(waves * slots) / static_cast<double>(total_ctas))
            : 1.0;
    // Narrow 4-warp CTAs running alone (1 CTA/SM) have fewer warps to hide MMA/dequant latency
    // unless kTokenMmas >= 8 (Cap=64) supplies intra-warp ILP.
    const double warp_ilp_factor =
        (meta->warps_per_cta <= 4 && layers_per_sm < 1.5 && bn < 64) ? 0.65 : 1.0;
    const double eff_tc    = hw.bf16_tflops * sm_frac;
    const double pad_m     = static_cast<double>(groups) * bm;
    const double pad_n     = static_cast<double>(tiles_n) * bn;
    const double eff_flops = 2.0 * pad_m * pad_n * k;
    const double base_comp_eff =
        (qtype == QType::BF16)           ? (bm == 128 && bn >= 64 ? 0.85 : 0.74)
        : (qtype == QType::Q4_G64_FP16)  ? 0.61
        : (qtype == QType::MXFP8)        ? (bn >= 64 ? 0.76 : 0.71)
                                         : (bn >= 64 ? 0.73 : 0.68);
    // Quantize compute across waves (partial tail wave executes at full per-CTA latency).
    const double mma_us =
        (eff_flops / (1e6 * eff_tc * base_comp_eff * warp_ilp_factor)) *
        (1.0 + 0.75 * (wave_work_scale - 1.0));

    double deq_us = 0.0;
    if (qtype == QType::Q4_G64_FP16) {
        const double deq_rate = 15.8 * sm_frac * (hw.sm_count / 170.0) * (clk / 2.65);
        deq_us = (pad_m * tiles_n * k) / (1e6 * deq_rate) *
                 (1.0 + 0.75 * (wave_work_scale - 1.0));
    } else if (qtype == QType::MXFP8) {
        // UE8M0 bf16x2 dequant throughput scales with resident warps/SM (16w -> 27, 8w -> ~15.4).
        const double warp_scale = std::clamp(warps_per_sm / 14.0, 0.50, 1.0);
        const double deq_rate   = 27.0 * warp_scale * sm_frac * (hw.sm_count / 170.0) * (clk / 2.65);
        deq_us = (pad_m * tiles_n * k) / (1e6 * deq_rate) *
                 (1.0 + 0.50 * (wave_work_scale - 1.0));
    } else if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        const double deq_rate = 38.0 * sm_frac * (hw.sm_count / 170.0) * (clk / 2.65);
        deq_us = (pad_m * tiles_n * k) / (1e6 * deq_rate);
    }

    // Per-CTA serial K latency floor (matters for small V where active_sms < sm_count).
    const double base_cpk = (qtype == QType::Q4_G64_FP16)          ? 9.5
                            : (qtype == QType::FP8_E4M3FN_ROW_BF16) ? 9.5
                            : (qtype == QType::MXFP8)               ? 6.6
                                                                    : (bm == 128 ? 8.2 : 6.8);
    const double serial_us =
        static_cast<double>(waves) * k * base_cpk / (1e3 * clk) * (1.0 + 0.15 * (layers_per_sm - 1.0));

    // Cross-warp K-reduction SMEM overhead for sliced-K kernels (`k_warps > 1`).
    const double kw_reduce_us =
        (meta->k_warps > 1)
            ? static_cast<double>(waves) * std::ceil(std::log2(static_cast<double>(meta->k_warps))) *
                  1.35 * (2.65 / clk)
            : 0.0;

    // Overlap between memory and compute:
    // - stages=1 occ=1 stalls cp.async against MMA;
    // - SM-underfilled single-wave grids (total_ctas < sm_count, e.g. V=4096) see partial
    //   mem/MMA overlap (~0.26) without inter-wave hiding;
    // - full multi-wave 2-stage cp.async hides memory cleanly behind max().
    const double comp_max = std::max(mma_us, deq_us);
    const bool underfilled_single_wave = (total_ctas < hw.sm_count);
    const double core_us =
        (meta->stages == 1 && occ == 1)
            ? (mem_us + 0.55 * comp_max)
            : (underfilled_single_wave
                   ? (std::max({mem_us, comp_max, serial_us}) + 0.26 * std::min(mem_us, comp_max))
                   : std::max({mem_us, comp_max, serial_us}));
    const double body_us = core_us + kw_reduce_us;

    // 3. Stage-1 CTA-end selection / LSE FP64 epilogue cost.
    // occ=1 CTAs serialize epilogue FP64 exp() after MMA; occ>=2 4-warp CTAs (MXFP8 64-row)
    // dual-issue FP64 exp() alongside the resident sibling CTA's Tensor Core MMA.
    double epi_us = 0.0;
    if (spec.kind == CandidateKind::Top1WithLse) {
        const double total_exp_us =
            (static_cast<double>(rows) * tokens / static_cast<double>(active_sms)) *
            detail::kFp64LseCyclesPerRow / (1e3 * clk) *
            (1.0 + 0.65 * (wave_work_scale - 1.0));
        const double expose_frac =
            (occ <= 1 || layers_per_sm < 1.5) ? 0.90
            : (meta->warps_per_cta <= 4)      ? 0.19
                                              : (tiles_n > 1 ? 0.42 : 0.68);
        epi_us = std::max(expose_frac * total_exp_us, total_exp_us - body_us);
    } else if (spec.kind == CandidateKind::TopK && !meta->publish_all_only &&
               !(bm == 16 && eff_k == 16 && groups > 1)) {
        epi_us = (static_cast<double>(rows) * tokens / static_cast<double>(active_sms)) *
                 (1.05 / (1e3 * clk)) * (1.0 + 0.65 * (wave_work_scale - 1.0));
    }

    out.stage1_us = hw.launch_overhead_us + 1.0 + body_us + epi_us;

    // 4. Stage-2 merge cost (explicitly captures 2x partial readback + chunks > 1 2nd pass!).
    if (groups > 1) {
        const double p_bytes    = static_cast<double>(out.partial_bytes);
        const double l2_cap     = static_cast<double>(hw.l2_bytes);
        // If weight matrix exceeded L2, earlier Stage-1 partial writes were partially evicted.
        const double p_l2_frac  = (p_bytes < 0.35 * l2_cap && w_bytes < 0.8 * l2_cap)
                                      ? 0.8
                                      : std::clamp(1.0 - p_bytes / (0.35 * l2_cap), 0.0, 0.45);
        const double p_read_bw  = hw.hbm_bw_gbps * (1.0 - p_l2_frac) + (hw.l2_bw_gbps * 0.45) * p_l2_frac;
        const int s2_waves      = common::div_up(tokens, hw.sm_count);
        const double s2_sat     = common::eval_bw_sat(
            hw, static_cast<double>(std::min(tokens, hw.sm_count)) / hw.sm_count, true);

        double s2_raw_us = 0.0;
        if (spec.kind == CandidateKind::Top1) {
            const double mem = p_bytes / (1e3 * p_read_bw * s2_sat);
            s2_raw_us        = hw.launch_overhead_us + 1.5 + mem;
        } else if (spec.kind == CandidateKind::Top1WithLse) {
            const double mem = (2.0 * p_bytes) / (1e3 * p_read_bw * s2_sat);
            const double exp_us =
                static_cast<double>(s2_waves) * groups * detail::kFp64LseCyclesPerRow / (1e3 * clk);
            s2_raw_us = hw.launch_overhead_us + 1.8 + std::max(mem, exp_us);
        } else {
            // TopK: streaming threshold-pruned warp bitonic merge (`kMergeKeys = 4096`).
            if (chunks > 1) {
                const int s2a_ctas   = tokens * chunks;
                const double s2a_sat = common::eval_bw_sat(
                    hw, static_cast<double>(std::min(s2a_ctas, hw.sm_count)) / hw.sm_count, true);
                const double s2b_bytes =
                    static_cast<double>(tokens) * chunks * eff_k * sizeof(std::int64_t);
                const double s2a_mem =
                    p_bytes / (1e3 * p_read_bw * s2a_sat) + s2b_bytes / (1e3 * write_bw);
                const int s2a_waves  = common::div_up(s2a_ctas, hw.sm_count * 4);
                const double s2a_cmp =
                    static_cast<double>(s2a_waves) * 3.8 * (2.65 / clk);
                const double s2a_us  = hw.launch_overhead_us + 1.6 + std::max(s2a_mem, s2a_cmp);

                const double s2b_mem = s2b_bytes / (1e3 * hw.l2_bw_gbps * 0.4 * s2_sat);
                const double s2b_cmp = static_cast<double>(s2_waves) *
                                       (1.8 + 0.002 * chunks * eff_k) * (2.65 / clk);
                const double s2b_us  = hw.launch_overhead_us + 1.5 + std::max(s2b_mem, s2b_cmp);
                s2_raw_us = s2a_us + s2b_us;
            } else {
                const double mem = p_bytes / (1e3 * p_read_bw * s2_sat);
                const double cmp = static_cast<double>(s2_waves) *
                                   (1.8 + 0.0018 * groups * eff_k) * (2.65 / clk);
                s2_raw_us = hw.launch_overhead_us + 1.6 + std::max(mem, cmp);
            }
        }
        // Stage-2 is PDL-dependent on Stage-1 (`pdl::launch_dependent`): subtract overlap tail.
        const double pdl_save = hw.pdl_overlap_frac * std::min(s2_raw_us * 0.35, 3.0);
        out.stage2_us = std::max(0.5, s2_raw_us - pdl_save);
    }

    out.total_us = out.stage1_us + out.stage2_us;
    return out;
}

struct CandidatesRouteDecision {
    bool use_fused                  = false;
    int panel_rows                  = kFusedCandidatesBlockRows;
    double fused_us                 = std::numeric_limits<double>::infinity();
    double two_pass_us              = std::numeric_limits<double>::infinity();
    std::size_t workspace_bytes     = 0;
    bool legal_fused                = false;
    bool forced_fp32_lse            = false;
    double fused_stage1_us          = 0.0;
    double fused_stage2_us          = 0.0;
    double two_pass_post_us         = 0.0;
    std::size_t fused_partial_bytes = 0;
    std::size_t two_pass_logits_bytes = 0;
};

// First-principles physical routing decision for linear_candidates:
//   - Evaluates fused Stage-1 + Stage-2 cost vs two-pass (`two_pass_linear_us` + `candidates_post`).
//   - Explicitly respects the FP32 LSE numerical contract (`require_fp32_lse`): fused kernels
//     retain FP32 scores + FP64 LSE (<1e-12 vs FP64 ref), whereas two-pass quantizes logits to
//     BF16 (measured LSE drift ~1.799e-7 > 1e-9).
//   - Zero magic token limits (`32/48/64`): switching point emerges purely from hardware physics.
[[nodiscard]] inline CandidatesRouteDecision
decide_linear_candidates_route(const common::ChipHardwareProfile& hw, QType qtype,
                               QuantLayout layout, ActivationPolicy policy, int rows, int k,
                               int tokens, const CandidateSpec& spec, double two_pass_linear_us,
                               bool require_fp32_lse = false) noexcept {
    CandidatesRouteDecision dec{};
    dec.two_pass_logits_bytes = two_pass_candidates_logits_bytes(rows, tokens);
    dec.two_pass_post_us      = estimate_two_pass_candidates_post_us(hw, rows, tokens, spec);
    const double lin_us       = two_pass_linear_us > 0.0
                                    ? two_pass_linear_us
                                    : detail::estimate_fallback_linear_us(hw, qtype, policy, rows, k, tokens);
    dec.two_pass_us           = lin_us + dec.two_pass_post_us;

    dec.legal_fused = can_fuse_linear_candidates_legal(qtype, layout, rows, k, spec, tokens);
    if (!dec.legal_fused) {
        dec.use_fused       = false;
        dec.workspace_bytes = dec.two_pass_logits_bytes +
                              two_pass_candidates_post_partials_bytes(rows, tokens, spec);
        return dec;
    }

    // Evaluate the legal panel candidates for this (qtype, rows, k, tokens, spec) and pick the fastest.
    std::array<int, 3> panel_cands{};
    int n_cands = 0;
    if (qtype == QType::BF16) {
        panel_cands[n_cands++] = kFusedCandidatesBlockRows; // 128
        if (k >= 1024) {
            panel_cands[n_cands++] = (tokens <= kSmallPanelTokens) ? 16 : 64;
        }
    } else if (qtype == QType::MXFP8) {
        panel_cands[n_cands++] = kFusedCandidatesMxfp8BlockRows; // 64 (primary 2-stage grouped)
    } else if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
        panel_cands[n_cands++] = kFusedCandidatesBlockRows; // 128
    } else if (qtype == QType::Q4_G64_FP16) {
        panel_cands[n_cands++] = kFusedCandidatesBlockRows; // 128
        if (tokens <= kQ4SlicedTokens && rows > 16 && (rows % 16) == 0 &&
            spec.kind == CandidateKind::TopK && spec.k == 16) {
            panel_cands[n_cands++] = 16;
        }
    }

    FusedCandidatesBreakdown best{};
    best.total_us = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n_cands; ++i) {
        const auto est =
            estimate_fused_candidates_cost(hw, qtype, rows, k, tokens, spec, panel_cands[i]);
        if (est.total_us < best.total_us) { best = est; }
    }

    dec.panel_rows          = best.panel_rows;
    dec.fused_stage1_us     = best.stage1_us;
    dec.fused_stage2_us     = best.stage2_us;
    dec.fused_us            = best.total_us;
    dec.fused_partial_bytes = best.partial_bytes;

    // Respect FP32 LSE numerical precision contract (avoids BF16 logits quantization drift).
    if (require_fp32_lse && spec.kind == CandidateKind::Top1WithLse) {
        dec.use_fused       = true;
        dec.forced_fp32_lse = true;
    } else {
        dec.use_fused = (dec.fused_us <= dec.two_pass_us);
    }

    if (dec.use_fused) {
        dec.workspace_bytes = best.workspace_bytes;
    } else {
        dec.workspace_bytes = dec.two_pass_logits_bytes +
                              two_pass_candidates_post_partials_bytes(rows, tokens, spec);
    }
    return dec;
}

struct LinearRouteEstimate {
    double linear_us          = 0.0;
    std::size_t linear_ws     = 0;
};

// 100% unified workspace envelope sharing `decide_linear_candidates_route` across [min_tokens, max_tokens].
// Guarantees zero under-allocation across all regimes (including CUDA Graph capture ranges)
// without wasting memory on unreachable paths.
template <class LinearEstimateFn>
    requires std::invocable<LinearEstimateFn&, int>
[[nodiscard]] inline std::size_t
candidates_workspace_envelope_bytes(const common::ChipHardwareProfile& hw, QType qtype,
                                    QuantLayout layout, ActivationPolicy policy, int rows, int k,
                                    const CandidateSpec& spec, int min_tokens, int max_tokens,
                                    LinearEstimateFn&& linear_est_fn,
                                    bool require_fp32_lse = false,
                                    bool allow_opaque_packet_fallback = false) noexcept {
    if (rows < 1 || min_tokens < 1 || max_tokens < min_tokens) { return 0; }
    std::size_t peak = 0;
    auto check_t = [&](int t) {
        const LinearRouteEstimate est = linear_est_fn(t);
        const auto dec = decide_linear_candidates_route(hw, qtype, layout, policy, rows, k, t, spec,
                                                        est.linear_us, require_fp32_lse);
        if (dec.use_fused) {
            peak = std::max(peak, dec.workspace_bytes);
        }
        if (!dec.use_fused || allow_opaque_packet_fallback) {
            const std::size_t logits = two_pass_candidates_logits_bytes(rows, t);
            const std::size_t post_p = two_pass_candidates_post_partials_bytes(rows, t, spec);
            peak = std::max(peak, logits + std::max(est.linear_ws, post_p));
        }
    };

    // Exact scan up to 256 (covers all decode / MTP / graph capture crossovers cleanly),
    // plus tile-aligned checkpoints and exact endpoints for large prefill ranges.
    const int dense_end = std::min(max_tokens, 256);
    for (int t = min_tokens; t <= dense_end; ++t) { check_t(t); }
    if (max_tokens > dense_end) {
        for (int t = common::round_up(dense_end + 1, 64); t < max_tokens; t += 64) { check_t(t); }
        check_t(max_tokens);
    }
    return peak;
}

// Backward-compatible overload using the internal fallback linear estimator + fixed linear_ws bound.
[[nodiscard]] inline std::size_t
candidates_workspace_envelope_bytes(const common::ChipHardwareProfile& hw, QType qtype,
                                    QuantLayout layout, ActivationPolicy policy, int rows, int k,
                                    const CandidateSpec& spec, int min_tokens, int max_tokens,
                                    std::size_t max_linear_ws_bytes = 0,
                                    bool require_fp32_lse = false,
                                    bool allow_opaque_packet_fallback = false) noexcept {
    return candidates_workspace_envelope_bytes(
        hw, qtype, layout, policy, rows, k, spec, min_tokens, max_tokens,
        [max_linear_ws_bytes](int) noexcept -> LinearRouteEstimate {
            return {0.0, max_linear_ws_bytes};
        },
        require_fp32_lse, allow_opaque_packet_fallback);
}

// Legacy compatibility wrapper retained for unmodified sm12x_route.cpp / sm12x_dispatch.cpp
// prior to Wave B Hub wiring. Hub wiring switches directly to `decide_linear_candidates_route`.
[[nodiscard]] constexpr int candidate_token_limit(QType qtype, int k, int rows,
                                                  const CandidateSpec& spec) noexcept {
    if (spec.kind == CandidateKind::Top1WithLse) {
        // Grouped 64/128-row fused kernels with Cap=64 + TokenFast beat single-CTA BF16 LSE
        // and preserve full FP32 scores + FP64 LSE precision.
        return kSlicedTokens;
    }
    if (qtype == QType::Q4_G64_FP16) { return 32; }
    if (qtype == QType::BF16) {
        return (rows > 4096 && !spec.row_to_global_ids && spec.kind == CandidateKind::TopK &&
                spec.k > 1 && k < 1024)
                   ? 32
                   : kSlicedTokens;
    }
    if (qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::MXFP8) {
        if (rows > 4096 && !spec.row_to_global_ids) { return 32; }
        return kSlicedTokens;
    }
    return 32;
}

[[nodiscard]] constexpr bool can_fuse_linear_candidates(QType qtype, QuantLayout layout,
                                                        std::int32_t rows, std::int32_t k,
                                                        const CandidateSpec& spec,
                                                        ActivationPolicy policy,
                                                        std::int32_t tokens) noexcept {
    (void)policy;
    if (!can_fuse_linear_candidates_legal(qtype, layout, rows, k, spec, tokens)) { return false; }
    return tokens <= candidate_token_limit(qtype, k, rows, spec);
}

} // namespace ninfer::ops::sm12x::candidates
