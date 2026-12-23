#pragma once

#include "ninfer/ops/activation_packet.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninfer::ops::common {

enum class ProjectionKind : std::uint8_t { Linear, Split, SwiGlu };

enum class SplitKCapability : std::uint8_t {
    None     = 0,
    Uniform  = 1,
    TailWave = 2,
    Both     = 3,
};

enum class SplitKMode : std::uint8_t {
    None     = 0,
    Uniform  = 1,
    TailWave = 2,
};

enum class ActivationPath : std::uint8_t {
    A16 = 0,
    A8  = 1,
    A4  = 2,
};

enum class RasterOrder : std::uint8_t {
    RowFast       = 0,
    TokenFast     = 1,
    GroupedRows   = 2,
    GroupedTokens = 3,
};

enum class ScaleLayout : std::uint8_t { None, RowMajor, Tiled128, Tiled256, Block128, Pack32G256 };
enum class EpilogueMask : std::uint16_t {
    None = 0, Pure = 1, Bias = 2, Residual = 4, SingleSegSplit = 8,
};
constexpr EpilogueMask operator|(EpilogueMask a, EpilogueMask b) noexcept {
    return static_cast<EpilogueMask>(static_cast<unsigned>(a) | static_cast<unsigned>(b));
}
constexpr bool includes(EpilogueMask mask, EpilogueMask bit) noexcept {
    return (static_cast<unsigned>(mask) & static_cast<unsigned>(bit)) == static_cast<unsigned>(bit);
}

// Architecture-specific specs map to a physical prototype for offline calibration.
enum class CostPrototype : std::uint8_t {
    Memory            = 0,
    Hybrid            = 1,
    Compute           = 2,
    TmaCompute        = 3,
    PersistentCompute = 4
};

struct KernelMeta {
    std::uint32_t id = 0;
    CostPrototype prototype = CostPrototype::Compute;
    ActivationPath act_path = ActivationPath::A16;
    ScaleLayout scale_layout = ScaleLayout::None;
    std::int32_t bm = 64, bn = 64, bk = 64, split_row_granularity = 64;
    std::int32_t k_warps = 1, warps_per_cta = 4;
    std::int32_t align_m = 1, align_k = 1;
    std::int32_t min_k = 1, max_k = INT32_MAX, min_tokens = 1, max_tokens = INT32_MAX;
    SplitKCapability split_k_cap = SplitKCapability::None;
    EpilogueMask epilogue_mask = EpilogueMask::Pure;
    std::uint8_t supports_dynamic_raster = 0, is_short_k_unpipelined = 0;
    std::uint8_t fused_quantize = 0, uses_group_w_ratios = 0, strided_splitk_store = 0, single_wave_only = 0;
    std::int32_t dynamic_smem_bytes = 0, static_smem_bytes = 0, real_occ = 1;
    std::int32_t fixed_split_k = 1;
    std::uint64_t internal_partial_bytes = 0;
    std::uint8_t fixed_group_rows = 0; // Nonzero for a statically grouped CTA raster.
    RasterOrder fixed_raster = RasterOrder::TokenFast; // Static raster when supports_dynamic_raster == 0.
    std::int32_t pipeline_stages = 0; // K-loop weight ring depth, zero for unstaged loads.
};

struct KernelCalib {
    std::uint32_t id = 0;
    double bw_eff = 0.85;
    double comp_eff = 0.70;
    double deq_eff = 0.70;
    double occ_overlap_alpha = 0.55;
    double cta_cycles_per_k = 0.0;
    double fixed_us = 0.8;
    std::uint8_t ident_flags = 0; // bit i corresponds to double field i, in declaration order
};

struct LinearProblemDesc {
    QType qtype = QType::BF16;
    QuantLayout layout = QuantLayout::Contiguous;
    std::int32_t m = 0, n = 0, k = 0; // weight rows, tokens, reduction
    ActivationPolicy policy = ActivationPolicy::A16Only;
    std::uint8_t has_bias = 0, has_residual = 0, has_bf16_input = 1;
    std::int32_t split_bm_gcd = 0;
    ScaleLayout packet_scale_layout = ScaleLayout::None;
    std::uint8_t prequantized = 0;
    ProjectionKind kind = ProjectionKind::Linear;
    std::uint64_t workspace_limit = UINT64_MAX;
};

struct SplitKPlan {
    SplitKMode mode         = SplitKMode::None;
    std::int32_t splits     = 1; // Uniform split count
    std::int32_t full_tiles = 0; // TailWave: non-split leading tiles
    std::int32_t tail_tiles = 0; // TailWave: tail tiles that split K
    std::int32_t split_ctas = 0; // TailWave: total CTAs launched for tail_tiles
};

struct RasterPlan {
    RasterOrder order       = RasterOrder::TokenFast;
    std::int32_t group_size = 1;
};

struct RouteDecision {
    bool found               = false;
    std::size_t kernel_index = 0;
    std::uint32_t kernel_id  = 0;
    double est_us            = std::numeric_limits<double>::infinity();
    SplitKPlan split_k{};
    RasterPlan raster{};
};

[[nodiscard]] inline bool policy_allows_path(ActivationPolicy policy,
                                             ActivationPath path) noexcept {
    switch (path) {
    case ActivationPath::A16: return true;
    case ActivationPath::A8:
        return policy == ActivationPolicy::AllowA8 || policy == ActivationPolicy::AllowA4;
    case ActivationPath::A4: return policy == ActivationPolicy::AllowA4;
    }
    return false;
}

} // namespace ninfer::ops::common
