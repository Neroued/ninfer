#pragma once

#include "ninfer/ops/activation_packet.h"
#include "ninfer/types.h"
#include "common/linear/operands.h"
#include "common/linear/routing_types.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace ninfer::ops::sm12x {

using common::ActivationPath;
using common::ChipHardwareProfile;
using common::RasterOrder;
using common::RasterPlan;
using common::RouteDecision;
using common::SplitKCapability;
using common::SplitKMode;
using common::SplitKPlan;
using common::div_up;
using common::policy_allows_path;
using common::qtype_weight_bytes_per_elem;

enum class KernelArchetype : std::uint8_t {
    Gemv             = 0,
    Simt             = 1,
    SlicedKMma       = 2,
    CpAsyncMma       = 3,
    TmaMma           = 4,
    PersistentTmaMma = 5,
};

[[nodiscard]] inline const char* kernel_archetype_name(KernelArchetype a) noexcept {
    switch (a) {
    case KernelArchetype::Gemv: return "gemv";
    case KernelArchetype::Simt: return "simt";
    case KernelArchetype::SlicedKMma: return "sliced_k";
    case KernelArchetype::CpAsyncMma: return "cpasync_mma";
    case KernelArchetype::TmaMma: return "tma_mma";
    case KernelArchetype::PersistentTmaMma: return "persistent_tma";
    }
    return "unknown";
}

struct ProblemDesc;

// A calibrated ranking is a preference among legal schedules. Geometry,
// workspace and activation requirements still belong to the descriptors.
struct SchedulePreference {
    std::uint32_t kernel_id = 0;
    SplitKMode mode = SplitKMode::None;
    int split_limit = 1; // Uniform partitions or tail CTA budget
};

using ScheduleRanker = SchedulePreference (*)(const ProblemDesc&) noexcept;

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
    ScheduleRanker rank_cold      = nullptr;
};

[[nodiscard]] constexpr TargetHardwareProfile
make_linear_hardware_profile(const ChipHardwareProfile& chip, double quant_bw_efficiency,
                             double reduce_bw_efficiency, ScheduleRanker rank_cold = nullptr) noexcept {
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
        .rank_cold            = rank_cold,
    };
}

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
    std::int32_t warps_per_cta     = 4;
    double cta_lat_ns_per_k        = 0.0;
    bool fused_quantize            = false;
    bool single_k_step             = false;
    bool supports_raster           = true;
};

struct ProblemDesc {
    QType qtype               = QType::BF16;
    std::int32_t m            = 0; // output rows N
    std::int32_t n            = 0; // tokens T
    std::int32_t k            = 0; // reduction dim K
    ActivationPolicy policy   = ActivationPolicy::A16Only;
    bool prequantized         = false;
    bool has_workspace        = true;
    bool allow_split_k        = true;
    common::ProjectionKind kind = common::ProjectionKind::Linear;
    double out_bytes_per_elem = 2.0; // 2.0 for BF16 linear, 1.0 for BF16 SwiGLU, <1.0 for packet SwiGLU
};

struct CostEvalResult {
    bool eligible = false;
    double est_us = std::numeric_limits<double>::infinity();
    SplitKPlan split_k{};
    RasterPlan raster{};
};

[[nodiscard]] inline double peak_tflops_for_path(const TargetHardwareProfile& hw, QType qtype,
                                                 ActivationPath path) noexcept {
    switch (path) {
    case ActivationPath::A16: return hw.bf16_tflops;
    case ActivationPath::A8: return qtype == QType::MXFP8 ? hw.mxfp8_tflops : hw.fp8_tflops;
    case ActivationPath::A4: return hw.fp4_tflops;
    }
    return hw.bf16_tflops;
}

[[nodiscard]] inline double act_bytes_per_elem(ActivationPath path, QType qtype = QType::BF16,
                                               std::int32_t k = 128) noexcept {
    switch (path) {
    case ActivationPath::A16: return 2.0;
    case ActivationPath::A8:
        if (qtype == QType::FP8_E4M3FN_ROW_BF16) {
            return 1.0 + 4.0 / static_cast<double>(std::max<std::int32_t>(k, 32));
        }
        if (qtype == QType::FP8_E4M3FN_BLOCK128X128_FP32 ||
            qtype == QType::FP8_E4M3FN_BLOCK128X128_BF16) {
            return 1.0 + 4.0 / 128.0;
        }
        return 1.0 + 1.0 / 32.0; // MXFP8 UE8M0 group-32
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
            : 16;
    return std::clamp<std::int32_t>(d.min_blocks_per_sm, 1, std::min<std::int32_t>(16, smem_max_occ));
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
    if (!d.supports_raster || d.archetype == KernelArchetype::Gemv ||
        d.archetype == KernelArchetype::Simt) {
        return {RasterOrder::RowFast, 1};
    }
    const double wt_elem        = qtype_weight_bytes_per_elem(p.qtype);
    const double act_elem       = act_bytes_per_elem(d.act_path, p.qtype, p.k);
    const double w_bytes        = static_cast<double>(p.m) * static_cast<double>(p.k) * wt_elem;
    const double x_bytes        = static_cast<double>(p.n) * static_cast<double>(p.k) * act_elem;
    const double y_bytes        = static_cast<double>(p.m) * static_cast<double>(p.n) * p.out_bytes_per_elem;
    const double row_tile_bytes = static_cast<double>(d.bm) * static_cast<double>(p.k) * wt_elem;
    const double tok_tile_bytes = static_cast<double>(d.bn) * static_cast<double>(p.k) * act_elem;
    const double l2_f           = static_cast<double>(hw.l2_bytes);
    const double l2_eff         = 0.78 * l2_f;

    // Short-K output-write-dominated fast path (e.g. HC up 10240x320, KDA 8192x128):
    // contiguous row sweeps keep output writes coalesced and avoid X-strip churn.
    if (y_bytes >= 1.5 * (w_bytes + x_bytes) && w_bytes <= 0.35 * l2_f) { return {RasterOrder::RowFast, 1}; }

    // Fast path: when X fits comfortably in L2 and W > L2, TokenFast streams each W row tile once.
    if (x_bytes <= 0.45 * l2_f && w_bytes > l2_f) { return {RasterOrder::TokenFast, 1}; }

    const double wave_ctas = static_cast<double>(kernel_wave_slots(hw, d));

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
        const double x_avail = std::max(0.20 * l2_eff, l2_eff - std::min(w_strip, 0.70 * l2_eff));
        const double x_spill = std::clamp((x_bytes - 0.65 * x_avail) / (0.35 * l2_eff), 0.0, 1.0);
        const double m_grps  = static_cast<double>(div_up(tiles_m, g));
        const double x_mult  = 1.0 + (m_grps - 1.0) * x_spill;
        const double dram    = w_mult * w_bytes + x_mult * x_bytes;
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
                                                       std::int32_t max_parts = 24,
                                                       std::int32_t max_split_ctas = 0,
                                                       bool measured_tail = false) noexcept {
    SplitKPlan plan{};
    if (wave_slots <= 1 || base_tiles <= wave_slots || k_tiles < 4 ||
        (!measured_tail && (base_tiles > 3 * wave_slots || k_tiles < 12))) {
        return plan;
    }
    const std::int32_t tail = base_tiles % wave_slots;
    if (tail == 0 || tail > wave_slots / 2) { return plan; }
    const std::int32_t k_cap       = k_tiles >= 4 ? (k_tiles / 2) : k_tiles;
    const std::int32_t avail_parts = std::min<std::int32_t>(max_parts, k_cap);
    if (avail_parts < 2) { return plan; }
    const std::int32_t cta_cap =
        (max_split_ctas > 0) ? std::min(wave_slots, max_split_ctas) : wave_slots;
    const std::int32_t split_ctas = std::min<std::int32_t>(cta_cap, tail * avail_parts);
    if (split_ctas <= tail) { return plan; }
    plan.mode       = SplitKMode::TailWave;
    plan.full_tiles = base_tiles - tail;
    plan.tail_tiles = tail;
    plan.split_ctas = split_ctas;
    return plan;
}

inline constexpr std::int32_t kUniformSplitKParts[] = {2, 3, 4, 5, 6, 8, 12, 16};

namespace detail {

struct L2TrafficMults {
    double w_read_mult = 1.0;
    double x_read_mult = 1.0;
};

[[nodiscard]] inline L2TrafficMults
compute_l2_traffic_multipliers(const TargetHardwareProfile& hw, const KernelDescriptor& d,
                               const ProblemDesc& p, const RasterPlan& raster,
                               std::int32_t tiles_m, std::int32_t tiles_n, double w_bytes,
                               double x_bytes, double bw_elem, double ax_elem) noexcept {
    const double l2_f           = static_cast<double>(hw.l2_bytes);
    const double sm_f           = static_cast<double>(std::max(1, hw.sm_count));
    const double row_tile_bytes = static_cast<double>(d.bm) * static_cast<double>(p.k) * bw_elem;
    const double tok_tile_bytes = static_cast<double>(d.bn) * static_cast<double>(p.k) * ax_elem;
    L2TrafficMults out{};
    if (raster.order == RasterOrder::TokenFast || raster.order == RasterOrder::GroupedRows) {
        const double g_rows = (raster.order == RasterOrder::GroupedRows)
                                  ? static_cast<double>(raster.group_size)
                                  : std::max(1.0, sm_f / std::max(1.0, static_cast<double>(tiles_n)));
        const double conc_n = std::min(static_cast<double>(tiles_n), std::max(1.0, sm_f / std::max(1.0, g_rows)));
        const double wave_l2 = g_rows * row_tile_bytes + conc_n * tok_tile_bytes;
        const double w_spill = std::clamp((wave_l2 - 0.70 * l2_f) / (0.45 * l2_f), 0.0, 1.0);
        const double n_waves = std::max(1.0, static_cast<double>(tiles_n) / conc_n);
        out.w_read_mult      = 1.0 + (n_waves - 1.0) * (0.05 + 0.80 * w_spill);
        const double x_spill  = std::clamp((x_bytes - 0.60 * l2_f) / (0.45 * l2_f), 0.0, 1.0);
        const double m_groups = std::max(1.0, static_cast<double>(tiles_m) / g_rows);
        out.x_read_mult       = 1.0 + (m_groups - 1.0) * (0.008 + 0.75 * x_spill);
    } else if (raster.order == RasterOrder::GroupedTokens) {
        const double g_toks  = static_cast<double>(std::max<std::int32_t>(1, raster.group_size));
        const double conc_m  = std::min(static_cast<double>(tiles_m), std::max(1.0, sm_f / std::max(1.0, g_toks)));
        const double wave_l2 = g_toks * tok_tile_bytes + conc_m * row_tile_bytes;
        const double x_spill = std::clamp((wave_l2 - 0.70 * l2_f) / (0.45 * l2_f), 0.0, 1.0);
        const double m_waves = std::max(1.0, static_cast<double>(tiles_m) / conc_m);
        out.x_read_mult      = 1.0 + (m_waves - 1.0) * (0.05 + 0.80 * x_spill);
        const double w_spill  = std::clamp((w_bytes - 0.60 * l2_f) / (0.45 * l2_f), 0.0, 1.0);
        const double n_groups = std::max(1.0, static_cast<double>(tiles_n) / g_toks);
        out.w_read_mult       = 1.0 + (n_groups - 1.0) * (0.008 + 0.75 * w_spill);
    } else {
        const double w_spill    = std::clamp((w_bytes - 0.45 * l2_f) / (0.35 * l2_f), 0.0, 1.0);
        const double conc_w_rf  = std::min(w_bytes, sm_f * row_tile_bytes);
        const double x_spill    = std::clamp((tok_tile_bytes + conc_w_rf - 0.70 * l2_f) / (0.45 * l2_f), 0.0, 1.0);
        const double m_waves_rf = std::max(1.0, static_cast<double>(tiles_m) / sm_f);
        out.w_read_mult         = 1.0 + static_cast<double>(tiles_n - 1) * (0.02 + 0.96 * w_spill);
        out.x_read_mult         = 1.0 + (m_waves_rf - 1.0) * (0.04 + 0.70 * x_spill);
    }
    return out;
}

struct SplitKOverhead {
    double active_blocks = 1.0;
    double extra_mem_us  = 0.0;
    double reduce_us     = 0.0;
    bool tw_valid        = false;
    double tw_wave_mult  = 1.0;
};

[[nodiscard]] inline SplitKOverhead
compute_splitk_overhead(const TargetHardwareProfile& hw, const KernelDescriptor& d,
                        const ProblemDesc& p, const SplitKPlan& sk, std::int32_t base_tiles,
                        std::int32_t wave_slots, std::int32_t k_tiles, double w_bytes,
                        double x_bytes, double y_bytes) noexcept {
    SplitKOverhead out{};
    out.active_blocks = static_cast<double>(base_tiles);
    if (sk.mode == SplitKMode::None) { return out; }

    const double l2_f      = static_cast<double>(hw.l2_bytes);
    const double wx_l2_occ = std::min(w_bytes + x_bytes, 0.85 * l2_f);
    const double red_eff   = std::max(0.10, hw.reduce_bw_efficiency);

    auto apply_partials = [&](double partial_bytes, double out_write_bytes) noexcept {
        const double l2_used = partial_bytes + wx_l2_occ;
        const double l2_miss = std::clamp((l2_used - 0.72 * l2_f) / (0.35 * l2_f), 0.0, 1.0);
        const double sk_bw   = hw.l2_bw_gbps * (1.0 - l2_miss) + hw.hbm_bw_gbps * l2_miss;
        const double evicted_wx =
            std::max(0.0, std::min(w_bytes + x_bytes, l2_used - 0.90 * l2_f));
        out.extra_mem_us = (partial_bytes / (sk_bw * 1e3 * red_eff)) +
                           (evicted_wx / (hw.hbm_bw_gbps * 1e3));
        out.reduce_us = hw.launch_overhead_us + 0.90 +
                        partial_bytes / (sk_bw * 1e3 * red_eff) +
                        out_write_bytes / (hw.hbm_bw_gbps * 1e3 * red_eff);
    };

    if (sk.mode == SplitKMode::Uniform && sk.splits > 1) {
        out.active_blocks = static_cast<double>(base_tiles) * static_cast<double>(sk.splits);
        const double partial_bytes =
            static_cast<double>(p.m) * static_cast<double>(p.n) * static_cast<double>(sk.splits) * 4.0;
        apply_partials(partial_bytes, y_bytes);
    } else if (sk.mode == SplitKMode::TailWave && sk.tail_tiles > 0 && sk.split_ctas > sk.tail_tiles) {
        out.tw_valid = true;
        const double avg_parts =
            static_cast<double>(sk.split_ctas) / static_cast<double>(sk.tail_tiles);
        const double tail_elems    = static_cast<double>(sk.tail_tiles) * d.bm * d.bn;
        const double partial_bytes = tail_elems * avg_parts * 4.0;
        apply_partials(partial_bytes, tail_elems * p.out_bytes_per_elem);
        const std::int32_t min_parts =
            std::max<std::int32_t>(1, sk.split_ctas / std::max<std::int32_t>(1, sk.tail_tiles));
        const double k_per_tail_split =
            std::max(1.0, static_cast<double>(k_tiles) / static_cast<double>(min_parts));
        const double tail_k_frac =
            (1.0 / static_cast<double>(min_parts)) * (1.0 + 1.2 / k_per_tail_split) * 1.08;
        out.tw_wave_mult =
            (static_cast<double>(sk.full_tiles) + static_cast<double>(wave_slots) * tail_k_frac) /
            static_cast<double>(std::max(1, base_tiles));
    }
    return out;
}

struct ResidentWaveFactors {
    double eff_waves        = 1.0;
    double comp_wave_factor = 1.0;
    double mem_wave_factor  = 1.0;
};

[[nodiscard]] inline ResidentWaveFactors
compute_resident_wave_factors(const TargetHardwareProfile& hw, const KernelDescriptor& d,
                              const SplitKPlan& sk, const SplitKOverhead& sko, std::int32_t occ,
                              std::int32_t active_i) noexcept {
    const std::int32_t sm_i      = std::max<std::int32_t>(1, hw.sm_count);
    const double sm_f            = static_cast<double>(sm_i);
    const std::int32_t res_r     = std::clamp<std::int32_t>(occ, 1, 16);
    const std::int32_t res_slots = sm_i * res_r;
    const std::int32_t full_rw   = active_i / res_slots;
    const std::int32_t rem_rw    = active_i - full_rw * res_slots;
    const double alpha           = std::clamp(d.occ_overlap_alpha, 0.10, 0.98);
    const double w_full          = 1.0 + alpha * static_cast<double>(res_r - 1);
    const double w_rem           = (rem_rw == 0)
                                       ? 0.0
                                       : (1.0 + alpha * static_cast<double>(div_up(rem_rw, sm_i) - 1));
    const double eff_waves       = static_cast<double>(full_rw) * w_full + w_rem;
    const double ideal_waves =
        static_cast<double>(active_i) * (w_full / static_cast<double>(res_slots));
    const double raw_res_wave = eff_waves / std::max(1e-9, ideal_waves);

    double comp_wave_factor = raw_res_wave;
    if (d.archetype == KernelArchetype::PersistentTmaMma && sk.mode == SplitKMode::None) {
        comp_wave_factor = 1.0 + 0.20 * (raw_res_wave - 1.0);
    } else if (sko.tw_valid) {
        comp_wave_factor = sko.tw_wave_mult;
    }

    // Unified Resident-Wave Memory Integral:
    double mem_wave_factor = 1.03;
    if (sko.tw_valid) {
        mem_wave_factor = std::max(1.03, sko.tw_wave_mult);
    } else {
        const double warp_sat_boost =
            (d.warps_per_cta >= 8)
                ? 1.0
                : std::sqrt(8.0 / static_cast<double>(std::max<std::int32_t>(2, d.warps_per_cta)));
        const double bw_sat =
            std::clamp(sm_f * hw.bw_sat_fraction * warp_sat_boost, 1.0, sm_f);
        double equiv_ctas   = static_cast<double>(full_rw) * static_cast<double>(res_slots);
        if (rem_rw > 0) {
            const std::int32_t rem_full_layers = rem_rw / sm_i;
            const std::int32_t rem_tail_sm     = rem_rw - rem_full_layers * sm_i;
            if (rem_full_layers > 0) {
                const double layer_eff =
                    (res_r >= 2 && d.warps_per_cta < 8 && rem_full_layers < res_r)
                        ? (0.90 + 0.10 * static_cast<double>(rem_full_layers) /
                                      static_cast<double>(res_r))
                        : 1.0;
                equiv_ctas +=
                    (static_cast<double>(rem_full_layers) * sm_f) / std::max(0.5, layer_eff);
            }
            if (rem_tail_sm > 0) {
                const double tail_frac = static_cast<double>(rem_tail_sm) / sm_f;
                const double sat_ratio = static_cast<double>(rem_tail_sm) / bw_sat;
                const double bw_tail   = std::clamp(std::pow(sat_ratio, 0.78), tail_frac, 1.0);
                const bool is_mma_tile = (d.archetype == KernelArchetype::TmaMma ||
                                          d.archetype == KernelArchetype::PersistentTmaMma ||
                                          d.archetype == KernelArchetype::CpAsyncMma);
                const double tail_eff =
                    (is_mma_tile && full_rw >= 1) ? std::min(bw_tail, 0.75 + 0.25 * tail_frac) : bw_tail;
                equiv_ctas += static_cast<double>(rem_tail_sm) / tail_eff;
            }
        }
        mem_wave_factor = equiv_ctas / static_cast<double>(active_i);
    }

    return ResidentWaveFactors{
        .eff_waves        = eff_waves,
        .comp_wave_factor = comp_wave_factor,
        .mem_wave_factor  = mem_wave_factor,
    };
}

[[nodiscard]] inline double
compute_roofline_latency(const TargetHardwareProfile& hw, const KernelDescriptor& d,
                         const ProblemDesc& p, const SplitKPlan& sk,
                         const ResidentWaveFactors& wave, const SplitKOverhead& sko,
                         std::int32_t tiles_m, std::int32_t tiles_n, std::int32_t k_tiles,
                         double w_bytes, double x_bytes, double y_bytes, double ax_elem,
                         double w_read_mult, double x_read_mult, double base_comp_us,
                         double quant_us) noexcept {
    double sk_pipe_mult = 1.0;
    if (sk.mode == SplitKMode::Uniform && sk.splits > 1) {
        const double k_per_split =
            std::max(1.0, static_cast<double>(k_tiles) / static_cast<double>(sk.splits));
        sk_pipe_mult =
            (1.0 + 0.02 * static_cast<double>(sk.splits - 1)) * (1.0 + 0.75 / k_per_split);
    }

    const double hbm_bytes = w_bytes * w_read_mult + x_bytes * x_read_mult + 1.15 * y_bytes;
    const double l2_traffic =
        w_bytes * static_cast<double>(tiles_n) + x_bytes * static_cast<double>(tiles_m) + 1.15 * y_bytes;
    const double eff_bw = std::max(0.05, d.bw_efficiency);
    const double hbm_us = hbm_bytes / (hw.hbm_bw_gbps * 1e3 * eff_bw);
    const double l2_us  = l2_traffic / (hw.l2_bw_gbps * 1e3 * eff_bw);

    double short_k_mult = 1.0;
    if ((d.archetype == KernelArchetype::TmaMma ||
         d.archetype == KernelArchetype::PersistentTmaMma ||
         d.archetype == KernelArchetype::CpAsyncMma) &&
        k_tiles == 1 && sk.mode == SplitKMode::None) {
        short_k_mult = 1.20;
    } else if (d.archetype == KernelArchetype::SlicedKMma && p.k <= 512) {
        short_k_mult = 1.0 + 0.25 * (512.0 / static_cast<double>(std::max<std::int32_t>(64, p.k)));
    }

    const double mem_us = std::max(hbm_us, l2_us) * wave.mem_wave_factor * short_k_mult *
                              (1.0 + 0.35 * (sk_pipe_mult - 1.0)) +
                          sko.extra_mem_us;
    const double comp_us = base_comp_us * sk_pipe_mult * wave.comp_wave_factor * short_k_mult;

    // 3rd Roofline: pure single-CTA serial K-loop latency lower bound.
    const double k_per_cta =
        (sk.mode == SplitKMode::Uniform && sk.splits > 1)
            ? (static_cast<double>(p.k) / static_cast<double>(sk.splits))
            : static_cast<double>(p.k);
    const double cta_lat_us =
        (d.cta_lat_ns_per_k > 0.0) ? (k_per_cta * d.cta_lat_ns_per_k * 1e-3) : 0.0;

    double tma_oob_mult = 1.0;
    if (d.archetype == KernelArchetype::TmaMma ||
        d.archetype == KernelArchetype::PersistentTmaMma) {
        if (p.n < d.bn) {
            const double oob_frac  = static_cast<double>(d.bn - p.n) / static_cast<double>(d.bn);
            const double oob_coeff = 0.18 * (ax_elem / 2.0);
            const double severe    = std::max(0.0, oob_frac - 0.50) / 0.50;
            tma_oob_mult *= (1.0 + oob_coeff * oob_frac + 0.55 * severe * severe);
        }
        const std::int32_t padded_m_i = tiles_m * d.bm;
        if (padded_m_i > p.m) {
            const double m_oob_frac =
                static_cast<double>(padded_m_i - p.m) / static_cast<double>(padded_m_i);
            tma_oob_mult *= (1.0 + 0.12 * m_oob_frac);
        }
    } else if (d.archetype == KernelArchetype::CpAsyncMma) {
        const std::int32_t padded_m_i = tiles_m * d.bm;
        if (padded_m_i > p.m) {
            const double m_oob_frac =
                static_cast<double>(padded_m_i - p.m) / static_cast<double>(padded_m_i);
            // FullM=false disables vector loads & warp-shuffle BF16 epilogue in cpasync MMA.
            tma_oob_mult *= (1.35 + 0.30 * m_oob_frac);
        }
    } else if (d.archetype == KernelArchetype::SlicedKMma && d.act_path == ActivationPath::A16 &&
               qtype_weight_bytes_per_elem(p.qtype) < 2.0 && tiles_n > 1) {
        // Each extra token tile repeats full quantized weight unpack & cross-warp K reduction.
        tma_oob_mult *= (1.0 + std::min(0.28, 0.07 * static_cast<double>(tiles_n - 1)));
    }

    double cta_dispatch_us = 0.0;
    if (d.archetype == KernelArchetype::Gemv || d.archetype == KernelArchetype::Simt) {
        const double sm_f = static_cast<double>(std::max<std::int32_t>(1, hw.sm_count));
        cta_dispatch_us   = (static_cast<double>(tiles_m) * static_cast<double>(tiles_n) / sm_f) * 0.075;
    }
    const double core_us = std::max({mem_us, comp_us, cta_lat_us, cta_dispatch_us});
    const double body_us = (core_us + 0.06 * std::min(mem_us, comp_us)) * tma_oob_mult;
    return body_us + sko.reduce_us + quant_us + d.fixed_us + hw.launch_overhead_us;
}

} // namespace detail

[[nodiscard]] inline CostEvalResult evaluate_kernel_cost(const TargetHardwareProfile& hw,
                                                         const KernelDescriptor& d,
                                                         const ProblemDesc& p,
                                                         SchedulePreference preference = {}) noexcept {
    CostEvalResult best{};
    if (p.m <= 0 || p.n <= 0 || p.k <= 0) { return best; }
    if (!policy_allows_path(p.policy, d.act_path)) { return best; }
    if (p.n < d.min_tokens || p.n > d.max_tokens) { return best; }
    if (d.align_m > 1 && (p.m % d.align_m) != 0) { return best; }
    if (d.align_k > 1 && (p.k % d.align_k) != 0) { return best; }
    if (p.k < d.min_k || p.k > d.max_k) { return best; }
    if (d.act_path != ActivationPath::A16 && !p.prequantized && !d.fused_quantize &&
        !p.has_workspace) {
        return best;
    }

    const std::int32_t tiles_m    = div_up(p.m, d.bm);
    const std::int32_t tiles_n    = div_up(p.n, d.bn);
    const std::int32_t base_tiles = tiles_m * tiles_n;
    const std::int32_t k_tiles    = std::max<std::int32_t>(1, div_up(p.k, d.bk));
    const std::int32_t occ        = kernel_residency(hw, d);
    const std::int32_t wave_slots = std::max<std::int32_t>(1, hw.sm_count * occ);

    const double bw_elem = qtype_weight_bytes_per_elem(p.qtype);
    const double ax_elem = act_bytes_per_elem(d.act_path, p.qtype, p.k);
    const double w_bytes = static_cast<double>(p.m) * static_cast<double>(p.k) * bw_elem;
    const double x_bytes = static_cast<double>(p.n) * static_cast<double>(p.k) * ax_elem;
    const double y_bytes = static_cast<double>(p.m) * static_cast<double>(p.n) * p.out_bytes_per_elem;

    double quant_us = 0.0;
    if (d.act_path != ActivationPath::A16 && !p.prequantized && !d.fused_quantize) {
        const double q_bytes =
            static_cast<double>(p.n) * static_cast<double>(p.k) * (2.0 + ax_elem);
        const double l2_f = static_cast<double>(hw.l2_bytes);
        const double q_l2_miss = std::clamp((q_bytes - 0.45 * l2_f) / (0.45 * l2_f), 0.0, 1.0);
        const double q_bw = hw.l2_bw_gbps * (1.0 - q_l2_miss) + hw.hbm_bw_gbps * q_l2_miss;
        const double q_cta_floor_us = (d.act_path == ActivationPath::A4) ? 1.45 : 0.95;
        quant_us = hw.launch_overhead_us + q_cta_floor_us +
                   (q_bytes / (q_bw * 1e3 * hw.quant_bw_efficiency));
    }

    const RasterPlan raster = choose_raster_plan(hw, d, p);
    const auto l2_mult = detail::compute_l2_traffic_multipliers(
        hw, d, p, raster, tiles_m, tiles_n, w_bytes, x_bytes, bw_elem, ax_elem);

    const double padded_m     = static_cast<double>(tiles_m) * d.bm;
    const double padded_n     = static_cast<double>(tiles_n) * d.bn;
    const double padded_k     = static_cast<double>(k_tiles) * d.bk;
    const double flops        = 2.0 * padded_m * padded_n * padded_k;
    const double peak_tf      = peak_tflops_for_path(hw, p.qtype, d.act_path);
    const double base_comp_us = flops / (peak_tf * std::max(0.002, d.mma_efficiency) * 1e6);

    const bool preferred = preference.kernel_id == d.id;
    auto score_variant = [&](const SplitKPlan& sk) {
        const auto sko = detail::compute_splitk_overhead(
            hw, d, p, sk, base_tiles, wave_slots, k_tiles, w_bytes, x_bytes, y_bytes);
        const std::int32_t active_i =
            std::max<std::int32_t>(1, static_cast<std::int32_t>(std::llround(sko.active_blocks)));
        const auto wave = detail::compute_resident_wave_factors(hw, d, sk, sko, occ, active_i);
        const double total_us = detail::compute_roofline_latency(
            hw, d, p, sk, wave, sko, tiles_m, tiles_n, k_tiles, w_bytes, x_bytes, y_bytes, ax_elem,
            l2_mult.w_read_mult, l2_mult.x_read_mult, base_comp_us, quant_us);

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

    if (d.internal_tail_split_k && base_tiles > wave_slots) {
        const SplitKPlan itw =
            compute_tail_wave_plan(base_tiles, wave_slots, k_tiles, 8, hw.sm_count);
        score_variant(itw.mode == SplitKMode::TailWave ? itw : SplitKPlan{});
        best.split_k = SplitKPlan{}; // Internal tail split-K manages its own schedule.
    } else {
        score_variant(SplitKPlan{});
    }

    if (preferred && preference.mode == SplitKMode::None) { return best; }

    const bool can_uniform = p.has_workspace && p.allow_split_k &&
                             (d.split_k_cap == SplitKCapability::Uniform ||
                              d.split_k_cap == SplitKCapability::Both);
    const bool uniform_useful =
        base_tiles < wave_slots ||
        (base_tiles < 2 * hw.sm_count && (base_tiles % std::max(1, hw.sm_count)) != 0);
    if (can_uniform && uniform_useful && k_tiles >= 2) {
        for (std::int32_t sp : kUniformSplitKParts) {
            const bool k_ok = (k_tiles >= sp * 2) || (base_tiles <= hw.sm_count / 2 && k_tiles >= sp);
            if (!k_ok) { continue; }
            if (static_cast<std::int64_t>(base_tiles) * sp >
                static_cast<std::int64_t>(wave_slots) * 4) {
                continue;
            }
            SplitKPlan sk{};
            sk.mode   = SplitKMode::Uniform;
            sk.splits = sp;
            if (preferred && preference.mode == sk.mode && preference.split_limit == sp) {
                best = {};
                score_variant(sk);
                return best;
            }
            score_variant(sk);
        }
    }

    const bool can_tail = p.has_workspace && p.allow_split_k &&
                          (d.split_k_cap == SplitKCapability::TailWave ||
                           d.split_k_cap == SplitKCapability::Both);
    if (can_tail && base_tiles > wave_slots) {
        const bool measured = preferred && preference.mode == SplitKMode::TailWave;
        const SplitKPlan tw = compute_tail_wave_plan(
            base_tiles, wave_slots, k_tiles, 8, measured ? preference.split_limit : hw.sm_count, measured);
        if (tw.mode == SplitKMode::TailWave) {
            if (measured) { best = {}; }
            score_variant(tw);
        }
    }

    return best;
}

template <class Eligible>
[[nodiscard]] inline RouteDecision
select_best_generic_kernel(const TargetHardwareProfile& hw, std::span<const KernelDescriptor> pool,
                           const ProblemDesc& prob, Eligible&& eligible) noexcept {
    const auto preferred =
        hw.rank_cold && !prob.prequantized ? hw.rank_cold(prob) : SchedulePreference{};
    auto decide = [&](std::size_t i, const CostEvalResult& cost) {
        return RouteDecision{true, i, pool[i].id, cost.est_us, cost.split_k, cost.raster};
    };
    if (preferred.kernel_id) {
        for (std::size_t i = 0; i < pool.size(); ++i) {
            if (pool[i].id != preferred.kernel_id || !eligible(pool[i])) { continue; }
            const auto res = evaluate_kernel_cost(hw, pool[i], prob, preferred);
            if (res.eligible) { return decide(i, res); }
            break;
        }
    }

    RouteDecision best{};
    for (std::size_t i = 0; i < pool.size(); ++i) {
        if (!eligible(pool[i])) { continue; }
        const auto res = evaluate_kernel_cost(hw, pool[i], prob);
        if (res.eligible && (!best.found || res.est_us < best.est_us)) { best = decide(i, res); }
    }
    return best;
}

[[nodiscard]] inline RouteDecision
select_best_generic_kernel(const TargetHardwareProfile& hw, std::span<const KernelDescriptor> pool,
                           const ProblemDesc& prob) noexcept {
    return select_best_generic_kernel(hw, pool, prob, [](const KernelDescriptor&) { return true; });
}

} // namespace ninfer::ops::sm12x
