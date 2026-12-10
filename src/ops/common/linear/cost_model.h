#pragma once

#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"
#include "ops/common/linear/operands.h"
#include "ops/common/numeric/math.h"
#include "ops/common/target_hardware.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace ninfer::ops::common {

enum class KernelArchetype : std::uint8_t {
    Gemv             = 0,
    Simt             = 1,
    SlicedKMma       = 2,
    CpAsyncMma       = 3,
    TmaMma           = 4,
    PersistentTmaMma = 5,
};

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

struct TargetHardwareProfile {
    int sm_count                  = 1;
    std::size_t l2_bytes          = 16ULL << 20;
    std::size_t smem_per_sm_bytes = 99ULL << 10;
    double hbm_bw_gbps            = 1000.0;
    double l2_bw_gbps             = 4000.0;
    double bw_sat_fraction        = 0.35;
    double bf16_tflops            = 100.0;
    double fp8_tflops             = 200.0;
    double mxfp8_tflops           = 200.0;
    double fp4_tflops             = 400.0;
    double launch_overhead_us     = 3.0;
    double quant_bw_efficiency    = 0.75;
    double reduce_bw_efficiency   = 0.80;
};

[[nodiscard]] constexpr TargetHardwareProfile
make_linear_hardware_profile(const ChipHardwareProfile& chip, double quant_bw_efficiency,
                             double reduce_bw_efficiency) noexcept {
    return TargetHardwareProfile{
        .sm_count             = chip.sm_count,
        .l2_bytes             = chip.l2_bytes,
        .smem_per_sm_bytes    = chip.smem_per_sm_bytes,
        .hbm_bw_gbps          = chip.hbm_bw_gbps,
        .l2_bw_gbps           = chip.l2_bw_gbps,
        .bw_sat_fraction      = chip.bw_sat_fraction,
        .bf16_tflops          = chip.bf16_tflops,
        .fp8_tflops           = chip.fp8_tflops,
        .mxfp8_tflops         = chip.mxfp8_tflops,
        .fp4_tflops           = chip.fp4_tflops,
        .launch_overhead_us   = chip.launch_overhead_us,
        .quant_bw_efficiency  = quant_bw_efficiency,
        .reduce_bw_efficiency = reduce_bw_efficiency,
    };
}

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

struct KernelDescriptor {
    std::uint32_t id               = 0;
    const char* name               = "";
    KernelArchetype archetype      = KernelArchetype::TmaMma;
    ActivationPath act_path        = ActivationPath::A16;
    SplitKCapability split_k_cap   = SplitKCapability::None;
    std::int32_t bm                = 64;
    std::int32_t bn                = 64;
    std::int32_t bk                = 64;
    std::int32_t k_warps           = 1;
    std::int32_t min_blocks_per_sm = 1;
    std::int32_t smem_bytes        = 0;
    std::int32_t align_m           = 1;
    std::int32_t align_k           = 1;
    std::int32_t min_k             = 0;
    std::int32_t max_k             = std::numeric_limits<std::int32_t>::max();
    std::int32_t min_tokens        = 1;
    std::int32_t max_tokens        = std::numeric_limits<std::int32_t>::max();
    double bw_efficiency           = 0.80;
    double mma_efficiency          = 0.70;
    double fixed_us                = 1.0;
    double occ_overlap_alpha       = 0.55;
    bool internal_tail_split_k     = false;
    std::int32_t fixed_split_k     = 1;
};

struct ProblemDesc {
    QType qtype             = QType::BF16;
    std::int32_t m          = 0; // output rows N
    std::int32_t n          = 0; // tokens T
    std::int32_t k          = 0; // reduction dim K
    ActivationPolicy policy = ActivationPolicy::A16Only;
    bool prequantized       = false;
    bool has_workspace        = true;
    bool allow_split_k        = true;
    bool is_swiglu            = false;
    double out_bytes_per_elem = 2.0; // 2.0 for BF16 linear, 1.0 for BF16 SwiGLU, <1.0 for packet SwiGLU
};

struct CostEvalResult {
    bool eligible = false;
    double est_us = std::numeric_limits<double>::infinity();
    SplitKPlan split_k{};
    RasterPlan raster{};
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

[[nodiscard]] inline double peak_tflops_for_path(const TargetHardwareProfile& hw,
                                                 QType qtype,
                                                 ActivationPath path) noexcept {
    switch (path) {
    case ActivationPath::A16: return hw.bf16_tflops;
    case ActivationPath::A8:
        return qtype == QType::MXFP8 ? hw.mxfp8_tflops : hw.fp8_tflops;
    case ActivationPath::A4: return hw.fp4_tflops;
    }
    return hw.bf16_tflops;
}

[[nodiscard]] inline double act_bytes_per_elem(ActivationPath path) noexcept {
    switch (path) {
    case ActivationPath::A16: return 2.0;
    case ActivationPath::A8: return 1.0 + 1.0 / 32.0;
    case ActivationPath::A4: return 0.5 + 1.0 / 16.0;
    }
    return 2.0;
}

[[nodiscard]] inline std::int32_t kernel_residency(const TargetHardwareProfile& hw,
                                                    const KernelDescriptor& d) noexcept {
    const std::int32_t smem_max_occ =
        (d.smem_bytes > 0)
            ? std::max<std::int32_t>(
                  1, static_cast<std::int32_t>(hw.smem_per_sm_bytes /
                                               static_cast<std::size_t>(d.smem_bytes)))
            : 8;
    return std::clamp(d.min_blocks_per_sm, 1, smem_max_occ);
}

[[nodiscard]] inline std::int32_t kernel_wave_slots(const TargetHardwareProfile& hw,
                                                    const KernelDescriptor& d) noexcept {
    return std::max<std::int32_t>(1, hw.sm_count * kernel_residency(hw, d));
}

[[nodiscard]] inline RasterPlan choose_raster_plan(const TargetHardwareProfile& hw,
                                                   const KernelDescriptor& d,
                                                   const ProblemDesc& p) noexcept {
    const std::int32_t tiles_m = div_up(p.m, d.bm);
    const std::int32_t tiles_n = div_up(p.n, d.bn);
    if (tiles_m <= 1 || tiles_n <= 1) { return {RasterOrder::RowFast, 1}; }
    if (d.archetype == KernelArchetype::Gemv || d.archetype == KernelArchetype::Simt) {
        return {RasterOrder::RowFast, 1};
    }
    const double wt_elem        = qtype_weight_bytes_per_elem(p.qtype);
    const double act_elem       = act_bytes_per_elem(d.act_path);
    const double w_bytes        = static_cast<double>(p.m) * static_cast<double>(p.k) * wt_elem;
    const double x_bytes        = static_cast<double>(p.n) * static_cast<double>(p.k) * act_elem;
    const double row_tile_bytes = static_cast<double>(d.bm) * static_cast<double>(p.k) * wt_elem;
    const double tok_tile_bytes = static_cast<double>(d.bn) * static_cast<double>(p.k) * act_elem;
    const double l2_f           = static_cast<double>(hw.l2_bytes);
    const double l2_eff         = 0.78 * l2_f;

    // Fast path: when X fits comfortably in L2 and W > L2, TokenFast streams each W row tile once.
    if (x_bytes <= 0.45 * l2_f && w_bytes > l2_f) { return {RasterOrder::TokenFast, 1}; }

    const double wave_ctas = static_cast<double>(kernel_wave_slots(hw, d));

    // First-principles 2D L2 working-set DRAM traffic minimizer across GroupedRows(g) and GroupedTokens(g).
    // Handles both L2-resident strips (g*strip <= l2_eff) and lockstep wave-square sharing when both W and X >> L2.
    RasterPlan best{RasterOrder::TokenFast, 1};
    double best_dram = std::numeric_limits<double>::infinity();

    auto eval_rows = [&](std::int32_t g) {
        if (g > tiles_m) { return; }
        const double g_f     = static_cast<double>(g);
        const double c_wave  = std::min(static_cast<double>(tiles_n), std::max(1.0, wave_ctas / g_f));
        const double w_strip = g_f * row_tile_bytes;
        const double w_spill = std::clamp((w_strip - 0.65 * l2_eff) / (0.35 * l2_eff), 0.0, 1.0);
        const double n_waves = std::max(1.0, static_cast<double>(tiles_n) / c_wave);
        const double w_mult  = 1.0 + (n_waves - 1.0) * w_spill;
        const double x_spill = std::clamp((x_bytes - 0.55 * l2_eff) / (0.45 * l2_eff), 0.0, 1.0);
        const double m_grps  = static_cast<double>(div_up(tiles_m, g));
        const double x_mult  = 1.0 + (m_grps - 1.0) * x_spill;
        const double dram    = w_mult * w_bytes + x_mult * x_bytes;
        // Slight preference for larger g when tied (reduces L2 bank contention and X re-reads)
        const double score   = dram * (1.0 - 1e-4 * g_f);
        if (score < best_dram) {
            best_dram = score;
            best      = (g <= 1) ? RasterPlan{RasterOrder::TokenFast, 1}
                                 : RasterPlan{RasterOrder::GroupedRows, g};
        }
    };

    auto eval_tokens = [&](std::int32_t g) {
        if (g > tiles_n) { return; }
        const double g_f     = static_cast<double>(g);
        const double r_wave  = std::min(static_cast<double>(tiles_m), std::max(1.0, wave_ctas / g_f));
        const double x_strip = g_f * tok_tile_bytes;
        const double x_spill = std::clamp((x_strip - 0.65 * l2_eff) / (0.35 * l2_eff), 0.0, 1.0);
        const double m_waves = std::max(1.0, static_cast<double>(tiles_m) / r_wave);
        const double x_mult  = 1.0 + (m_waves - 1.0) * x_spill;
        const double w_spill = std::clamp((w_bytes - 0.55 * l2_eff) / (0.45 * l2_eff), 0.0, 1.0);
        const double n_grps  = static_cast<double>(div_up(tiles_n, g));
        const double w_mult  = 1.0 + (n_grps - 1.0) * w_spill;
        const double dram    = w_mult * w_bytes + x_mult * x_bytes;
        // Slight bias (1.01x) toward GroupedRows unless GroupedTokens saves meaningful DRAM traffic
        const double score   = dram * 1.01 * (1.0 - 1e-4 * g_f);
        if (score < best_dram) {
            best_dram = score;
            best      = (g <= 1) ? RasterPlan{RasterOrder::RowFast, 1}
                                 : RasterPlan{RasterOrder::GroupedTokens, g};
        }
    };

    for (std::int32_t g : {1, 2, 4, 6, 8, 12, 16}) {
        eval_rows(g);
        eval_tokens(g);
    }
    return best;
}

[[nodiscard]] inline SplitKPlan compute_tail_wave_plan(std::int32_t base_tiles,
                                                       std::int32_t wave_slots,
                                                       std::int32_t k_tiles,
                                                       std::int32_t max_parts = 24) noexcept {
    SplitKPlan plan{};
    if (wave_slots <= 1 || base_tiles <= 0 || k_tiles < 2) { return plan; }
    const std::int32_t tail = base_tiles % wave_slots;
    if (tail == 0 || tail > wave_slots / 2) { return plan; }
    const std::int32_t k_cap       = k_tiles >= 4 ? (k_tiles / 2) : k_tiles;
    const std::int32_t avail_parts = std::min<std::int32_t>(max_parts, k_cap);
    if (avail_parts < 2) { return plan; }
    const std::int32_t split_ctas = std::min<std::int32_t>(wave_slots, tail * avail_parts);
    if (split_ctas <= tail) { return plan; }
    plan.mode       = SplitKMode::TailWave;
    plan.full_tiles = base_tiles - tail;
    plan.tail_tiles = tail;
    plan.split_ctas = split_ctas;
    return plan;
}

inline constexpr std::int32_t kUniformSplitKParts[] = {2, 4, 8};

[[nodiscard]] inline CostEvalResult evaluate_kernel_cost(const TargetHardwareProfile& hw,
                                                         const KernelDescriptor& d,
                                                         const ProblemDesc& p) noexcept {
    CostEvalResult best{};
    if (p.m <= 0 || p.n <= 0 || p.k <= 0) { return best; }
    if (!policy_allows_path(p.policy, d.act_path)) { return best; }
    if (p.n < d.min_tokens || p.n > d.max_tokens) { return best; }
    if (d.align_m > 1 && (p.m % d.align_m) != 0) { return best; }
    if (d.align_k > 1 && (p.k % d.align_k) != 0) { return best; }
    if (p.k < d.min_k || p.k > d.max_k) { return best; }
    if (d.act_path != ActivationPath::A16 && !p.prequantized && !p.has_workspace) { return best; }

    const std::int32_t tiles_m    = div_up(p.m, d.bm);
    const std::int32_t tiles_n    = div_up(p.n, d.bn);
    const std::int32_t base_tiles = tiles_m * tiles_n;
    const std::int32_t k_tiles    = std::max<std::int32_t>(1, div_up(p.k, d.bk));
    const std::int32_t occ        = kernel_residency(hw, d);
    const std::int32_t wave_slots = std::max<std::int32_t>(1, hw.sm_count * occ);

    const double bw_elem = qtype_weight_bytes_per_elem(p.qtype);
    const double ax_elem = act_bytes_per_elem(d.act_path);
    const double w_bytes = static_cast<double>(p.m) * static_cast<double>(p.k) * bw_elem;
    const double x_bytes = static_cast<double>(p.n) * static_cast<double>(p.k) * ax_elem;
    const double y_bytes = static_cast<double>(p.m) * static_cast<double>(p.n) * p.out_bytes_per_elem;

    double quant_us = 0.0;
    if (d.act_path != ActivationPath::A16 && !p.prequantized) {
        const double q_bytes =
            static_cast<double>(p.n) * static_cast<double>(p.k) * (2.0 + ax_elem);
        quant_us = hw.launch_overhead_us +
                   (q_bytes / (hw.hbm_bw_gbps * 1e3 * hw.quant_bw_efficiency));
    }

    const double l2_f       = static_cast<double>(hw.l2_bytes);
    const RasterPlan raster = choose_raster_plan(hw, d, p);
    // First-principles L2 working-set traffic model:
    // - Under TokenFast / GroupedRows, concurrent CTAs share the SAME weight row-tile across N-tiles,
    //   so W is only re-read from DRAM if a single group's weight tiles exceed L2, OR if tiles_n > wave_slots!
    const double row_tile_bytes = static_cast<double>(d.bm) * static_cast<double>(p.k) * bw_elem;
    double w_read_mult = 1.0;
    double x_read_mult = 1.0;
    if (raster.order == RasterOrder::TokenFast || raster.order == RasterOrder::GroupedRows) {
        const double sm_f     = static_cast<double>(std::max(1, hw.sm_count));
        const double g_rows   = (raster.order == RasterOrder::GroupedRows)
                                    ? static_cast<double>(raster.group_size)
                                    : std::max(1.0, sm_f / std::max(1.0, static_cast<double>(tiles_n)));
        const double active_w = (raster.order == RasterOrder::GroupedRows)
                                    ? (g_rows * row_tile_bytes)
                                    : row_tile_bytes;
        const double w_spill  = std::clamp((active_w + std::min(x_bytes, 0.25 * l2_f) - 0.75 * l2_f) /
                                               (0.50 * l2_f), 0.0, 1.0);
        const double n_waves_per_row = std::max(1.0, static_cast<double>(tiles_n) / sm_f);
        // Slight L2 bandwidth overhead per extra N-tile pass (0.04) + real DRAM re-read only on L2 spill!
        w_read_mult = 1.0 + (n_waves_per_row - 1.0) * 0.65 +
                      static_cast<double>(tiles_n - 1) * (0.03 + 0.60 * w_spill);
        const double x_spill  = std::clamp((x_bytes - 0.55 * l2_f) / (0.50 * l2_f), 0.0, 1.0);
        const double m_groups = std::max(1.0, static_cast<double>(tiles_m) / g_rows);
        x_read_mult = 1.0 + (m_groups - 1.0) * (0.04 + 0.75 * x_spill);
    } else if (raster.order == RasterOrder::GroupedTokens) {
        const double sm_f           = static_cast<double>(std::max(1, hw.sm_count));
        const double g_toks         = static_cast<double>(std::max<std::int32_t>(1, raster.group_size));
        const double tok_tile_bytes = static_cast<double>(d.bn) * static_cast<double>(p.k) * ax_elem;
        const double active_x       = g_toks * tok_tile_bytes;
        const double x_spill = std::clamp((active_x + std::min(w_bytes, 0.25 * l2_f) - 0.75 * l2_f) /
                                              (0.50 * l2_f), 0.0, 1.0);
        const double m_waves_per_tok = std::max(1.0, static_cast<double>(tiles_m) / sm_f);
        x_read_mult = 1.0 + (m_waves_per_tok - 1.0) * 0.65 +
                      static_cast<double>(tiles_m - 1) * (0.03 + 0.60 * x_spill);
        const double w_spill  = std::clamp((w_bytes - 0.55 * l2_f) / (0.50 * l2_f), 0.0, 1.0);
        const double n_groups = std::max(1.0, static_cast<double>(tiles_n) / g_toks);
        w_read_mult = 1.0 + (n_groups - 1.0) * (0.04 + 0.75 * w_spill);
    } else {
        // RowFast (e.g. GEMV/SIMT or single tile): X stays resident across all M-tiles if X fits in L2
        const double w_spill = std::clamp((w_bytes - 0.60 * l2_f) / (0.50 * l2_f), 0.0, 1.0);
        const double x_spill = std::clamp((x_bytes - 0.55 * l2_f) / (0.50 * l2_f), 0.0, 1.0);
        w_read_mult = 1.0 + static_cast<double>(tiles_n - 1) * (0.08 + 0.85 * w_spill);
        x_read_mult = 1.0 + static_cast<double>(tiles_m - 1) * (0.02 + 0.65 * x_spill);
    }

    const double padded_m = static_cast<double>(tiles_m) * d.bm;
    const double padded_n = static_cast<double>(tiles_n) * d.bn;
    const double padded_k = static_cast<double>(k_tiles) * d.bk;
    const double flops    = 2.0 * padded_m * padded_n * padded_k;
    const double peak_tf  = peak_tflops_for_path(hw, p.qtype, d.act_path);
    const double base_comp_us = flops / (peak_tf * std::max(0.002, d.mma_efficiency) * 1e6);

    auto score_variant = [&](const SplitKPlan& sk) {
        double active_blocks = static_cast<double>(base_tiles);
        double extra_mem_us  = 0.0;
        double reduce_us     = 0.0;

        if (sk.mode == SplitKMode::Uniform) {
            active_blocks = static_cast<double>(base_tiles) * sk.splits;
            const double partial_bytes =
                static_cast<double>(p.m) * static_cast<double>(p.n) * sk.splits * 4.0;
            extra_mem_us = partial_bytes / (hw.hbm_bw_gbps * 1e3 * hw.reduce_bw_efficiency);
            reduce_us    = hw.launch_overhead_us +
                        (partial_bytes + y_bytes) / (hw.hbm_bw_gbps * 1e3 * hw.reduce_bw_efficiency);
        } else if (sk.mode == SplitKMode::TailWave) {
            const double avg_parts =
                static_cast<double>(sk.split_ctas) / static_cast<double>(sk.tail_tiles);
            const double tail_elems    = static_cast<double>(sk.tail_tiles) * d.bm * d.bn;
            const double partial_bytes = tail_elems * avg_parts * 4.0;
            extra_mem_us = partial_bytes / (hw.hbm_bw_gbps * 1e3 * hw.reduce_bw_efficiency);
            reduce_us    = hw.launch_overhead_us +
                        (partial_bytes + tail_elems * 2.0) /
                            (hw.hbm_bw_gbps * 1e3 * hw.reduce_bw_efficiency);
        }

        // Exact SM Resident-Wave physics (R concurrent CTAs/SM with overlap alpha)
        const std::int32_t sm_i      = std::max<std::int32_t>(1, hw.sm_count);
        const double sm_f            = static_cast<double>(sm_i);
        const std::int32_t active_i  = std::max<std::int32_t>(1, static_cast<std::int32_t>(std::llround(active_blocks)));
        const std::int32_t res_r     = std::clamp(occ, 1, 8);
        const std::int32_t res_slots = sm_i * res_r;
        const std::int32_t full_rw   = active_i / res_slots;
        const std::int32_t rem_rw    = active_i - full_rw * res_slots;
        const double alpha           = std::clamp(d.occ_overlap_alpha, 0.10, 0.98);
        const double w_full          = 1.0 + alpha * static_cast<double>(res_r - 1);
        const double w_rem           = (rem_rw == 0)
                                           ? 0.0
                                           : (1.0 + alpha * static_cast<double>(div_up(rem_rw, sm_i) - 1));
        const double eff_waves       = static_cast<double>(full_rw) * w_full + w_rem;
        const double ideal_waves     = static_cast<double>(active_i) * (w_full / static_cast<double>(res_slots));
        const double raw_res_wave    = eff_waves / std::max(1e-9, ideal_waves);

        double comp_wave_factor = raw_res_wave;
        if ((d.archetype == KernelArchetype::PersistentTmaMma || d.internal_tail_split_k) &&
            sk.mode == SplitKMode::None) {
            comp_wave_factor = 1.0 + 0.20 * (raw_res_wave - 1.0);
        } else if (sk.mode == SplitKMode::TailWave) {
            comp_wave_factor = 1.0 + 0.15 * (raw_res_wave - 1.0);
        }

        const std::int32_t full_mw = active_i / sm_i;
        const std::int32_t tail_mb = active_i - full_mw * sm_i;
        const double bw_sat        = std::max(1.0, sm_f * hw.bw_sat_fraction);
        const double tail_eff      = (tail_mb > 0)
                                         ? std::clamp(std::pow(static_cast<double>(tail_mb) / bw_sat, 0.55), 0.18, 1.0)
                                         : 1.0;
        const double mem_wave_factor =
            (sk.mode == SplitKMode::TailWave || d.internal_tail_split_k)
                ? 1.03
                : ((static_cast<double>(full_mw) * sm_f + static_cast<double>(tail_mb) / tail_eff) /
                   static_cast<double>(active_i));

        const double split_eff =
            (sk.mode == SplitKMode::Uniform) ? (1.0 + 0.04 * (sk.splits - 1)) : 1.0;

        const double hbm_bytes = w_bytes * w_read_mult + x_bytes * x_read_mult + y_bytes;
        const double l2_traffic =
            w_bytes * static_cast<double>(tiles_n) + x_bytes * static_cast<double>(tiles_m) + y_bytes;
        const double eff_bw = std::max(0.05, d.bw_efficiency);
        const double hbm_us = hbm_bytes / (hw.hbm_bw_gbps * 1e3 * eff_bw);
        const double l2_us  = l2_traffic / (hw.l2_bw_gbps * 1e3 * eff_bw);
        const double mem_us =
            (std::max(hbm_us, l2_us) + 0.12 * std::min(hbm_us, l2_us)) * mem_wave_factor +
            extra_mem_us;
        const double comp_us = base_comp_us * split_eff * comp_wave_factor;

        double tma_oob_mult = 1.0;
        if ((d.archetype == KernelArchetype::TmaMma ||
             d.archetype == KernelArchetype::PersistentTmaMma) &&
            p.n < d.bn) {
            const double oob_frac  = static_cast<double>(d.bn - p.n) / static_cast<double>(d.bn);
            const double oob_coeff = 0.15 * (ax_elem / 2.0);
            tma_oob_mult           = 1.0 + oob_coeff * oob_frac;
        }
        const double body_us =
            (std::max(mem_us, comp_us) + 0.15 * std::min(mem_us, comp_us)) * tma_oob_mult;
        const double total_us = body_us + reduce_us + quant_us + d.fixed_us + hw.launch_overhead_us;

        if (!best.eligible || total_us < best.est_us) {
            best.eligible = true;
            best.est_us   = total_us;
            best.split_k  = sk;
            best.raster   = raster;
        }
    };

    if (d.fixed_split_k > 1) {
        if (!p.has_workspace || !p.allow_split_k || k_tiles < d.fixed_split_k) { return best; }
        SplitKPlan fixed_sk{};
        fixed_sk.mode   = SplitKMode::Uniform;
        fixed_sk.splits = d.fixed_split_k;
        score_variant(fixed_sk);
        best.split_k = SplitKPlan{}; // Fixed-split-K kernel manages its own partitions internally.
        return best;
    }

    score_variant(SplitKPlan{});

    const bool can_uniform = p.has_workspace && p.allow_split_k &&
                             (d.split_k_cap == SplitKCapability::Uniform ||
                              d.split_k_cap == SplitKCapability::Both);
    if (can_uniform && base_tiles < wave_slots && k_tiles >= 4) {
        for (std::int32_t sp : kUniformSplitKParts) {
            if (k_tiles >= sp * 2) {
                SplitKPlan sk{};
                sk.mode   = SplitKMode::Uniform;
                sk.splits = sp;
                score_variant(sk);
            }
        }
    }

    const bool can_tail = p.has_workspace && p.allow_split_k &&
                          (d.split_k_cap == SplitKCapability::TailWave ||
                           d.split_k_cap == SplitKCapability::Both);
    if (can_tail && base_tiles > wave_slots) {
        const SplitKPlan tw = compute_tail_wave_plan(base_tiles, wave_slots, k_tiles, 8);
        if (tw.mode == SplitKMode::TailWave) { score_variant(tw); }
    }

    return best;
}

[[nodiscard]] inline RouteDecision
select_best_generic_kernel(const TargetHardwareProfile& hw,
                           std::span<const KernelDescriptor> pool,
                           const ProblemDesc& prob) noexcept {
    RouteDecision best{};
    for (std::size_t i = 0; i < pool.size(); ++i) {
        const CostEvalResult res = evaluate_kernel_cost(hw, pool[i], prob);
        if (res.eligible && (!best.found || res.est_us < best.est_us)) {
            best.found        = true;
            best.kernel_index = i;
            best.kernel_id    = pool[i].id;
            best.est_us       = res.est_us;
            best.split_k      = res.split_k;
            best.raster       = res.raster;
        }
    }
    return best;
}

} // namespace ninfer::ops::common
