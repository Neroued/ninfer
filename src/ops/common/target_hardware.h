#pragma once

#include "ninfer/context/types.h"
#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstddef>
#include <span>

namespace ninfer::ops::common {

struct BwSatPoint {
    double active_sm_frac = 1.0;
    double bw_frac = 1.0;
};

struct AuxKernelCostModel {
    double fixed_us = 0.0;
    double eff_bw_gbps = 0.0;
    std::int32_t two_pass_k_threshold = 0;
    double two_pass_bw_factor = 1.0;
    double resident_eff_bw_gbps = 0.0;
};

// Pure chip physical hardware profile shared across ALL L1 op domains (linear, attention,
// linear_attention, moe, comm) and benchmark harnesses. Measured physical constants only;
// domain-specific empirical efficiencies live in targets/<target>/<domain>/.
struct ChipHardwareProfile {
    const char* name              = "unknown";
    int sm_count                  = 1;
    std::size_t l2_bytes          = 16ULL << 20;
    std::size_t smem_per_sm_bytes = 99ULL << 10;
    double dram_spec_gbps         = 0.0; // 0.0 -> defaults to hbm_bw_gbps in bench reporting
    double hbm_bw_gbps            = 1000.0;
    double hbm_write_bw_gbps      = 0.0; // 0.0 -> symmetric with hbm_bw_gbps
    double l2_bw_gbps             = 4000.0;
    double bw_sat_fraction        = 0.35;
    double bf16_tflops            = 100.0;
    double fp8_tflops             = 200.0;
    double mxfp8_tflops           = 200.0;
    double fp4_tflops             = 400.0;
    double int8_tflops            = 0.0;
    double sm_clock_ghz           = 0.0; // 0.0 -> static SKU clock
    double launch_overhead_us     = 3.0;
    std::uint16_t bf16_fp32_flops_per_sm_clk = 512;
    std::array<BwSatPoint, 16> bw_sat_curve{};
    std::array<BwSatPoint, 16> bw_sat_curve_wide{};
    std::uint8_t bw_sat_points = 0;
    std::uint8_t bw_sat_wide_points = 0;
    double pdl_overlap_frac = 0.0;
    double mixed_bw_gbps = 0.0;
};

[[nodiscard]] constexpr double eval_bw_sat(const ChipHardwareProfile& hw, double fraction,
                                            bool wide = false) noexcept {
    const bool use_wide = wide && hw.bw_sat_wide_points;
    const auto& curve = use_wide ? hw.bw_sat_curve_wide : hw.bw_sat_curve;
    const auto count = use_wide ? hw.bw_sat_wide_points : hw.bw_sat_points;
    if (!count) return std::clamp(fraction / hw.bw_sat_fraction, 0.0, 1.0);
    BwSatPoint prev{0, 0};
    for (int i = 0; i < count; ++i) {
        const auto point = curve[i];
        if (fraction <= point.active_sm_frac) {
            const double t = (fraction - prev.active_sm_frac) /
                             (point.active_sm_frac - prev.active_sm_frac);
            return prev.bw_frac + t * (point.bw_frac - prev.bw_frac);
        }
        prev = point;
    }
    return prev.bw_frac;
}

[[nodiscard]] constexpr double eval_aux_cost(const ChipHardwareProfile& hw,
                                             const AuxKernelCostModel& aux, double bytes,
                                             int active_ctas, int k = 0) noexcept {
    const double sat = eval_bw_sat(hw, static_cast<double>(active_ctas) / hw.sm_count);
    const double bw = aux.eff_bw_gbps > 0 ? aux.eff_bw_gbps : hw.hbm_bw_gbps;
    const double factor = aux.two_pass_k_threshold > 0 && k > aux.two_pass_k_threshold
                              ? aux.two_pass_bw_factor : 1.0;
    return hw.launch_overhead_us + aux.fixed_us + bytes / (1000 * sat * bw * factor);
}

// Measured helper intercepts exclude the common graph launch increment.
// A producer's intermediate can still be resident when the consumer starts.
[[nodiscard]] constexpr double eval_aux_l2_blended(const ChipHardwareProfile& hw,
                                                     const AuxKernelCostModel& aux, double bytes,
                                                     int k = 0) noexcept {
    if (bytes <= 0) return aux.fixed_us;
    double bw = aux.eff_bw_gbps > 0 ? aux.eff_bw_gbps : hw.hbm_bw_gbps;
    if (aux.resident_eff_bw_gbps > aux.eff_bw_gbps && aux.eff_bw_gbps > 0) {
        const double capacity = 0.45 * hw.l2_bytes;
        const double miss = std::clamp((bytes - capacity) / capacity, 0., 1.);
        bw = aux.resident_eff_bw_gbps * (1. - miss) + aux.eff_bw_gbps * miss;
    }
    const double factor = aux.two_pass_k_threshold > 0 && k > aux.two_pass_k_threshold
                              ? aux.two_pass_bw_factor : 1.;
    return aux.fixed_us + bytes / (1000. * bw * factor);
}

struct LinearFormatSupport {
    QType qtype        = QType::BF16;
    QuantLayout layout = QuantLayout::Contiguous;
};

struct AttentionKvSupport {
    context::KvQuantFormat k_quant = context::KvQuantFormat::None;
    context::KvQuantFormat v_quant = context::KvQuantFormat::None;
};

// Declarative static capabilities exported by each target's hw_profile.cpp so tests and benches
// probe supported formats cleanly without vendor #ifdefs or warp_size heuristics.
struct TargetCapabilities {
    std::span<const LinearFormatSupport> linear_formats{};
    std::span<const LinearFormatSupport> moe_formats{};
    std::span<const QType> embedding_qtypes{};
    std::span<const QType> kv_materialize_qtypes{};
    std::span<const AttentionKvSupport> attention_kv_formats{};
    bool has_fused_bf16_swiglu = false;
    bool has_sparse_attention  = false;
    bool has_hc_ple            = false;

    [[nodiscard]] bool supports_linear(QType qtype, QuantLayout layout) const noexcept {
        for (const auto& f : linear_formats) {
            if (f.qtype == qtype && f.layout == layout) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_linear_qtype(QType qtype) const noexcept {
        for (const auto& f : linear_formats) {
            if (f.qtype == qtype) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_moe(QType qtype, QuantLayout layout) const noexcept {
        for (const auto& f : moe_formats) {
            if (f.qtype == qtype && f.layout == layout) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_moe_qtype(QType qtype) const noexcept {
        for (const auto& f : moe_formats) {
            if (f.qtype == qtype) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_embedding(QType qtype) const noexcept {
        for (const auto qt : embedding_qtypes) {
            if (qt == qtype) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_kv_materialize(QType qtype) const noexcept {
        for (const auto qt : kv_materialize_qtypes) {
            if (qt == qtype) { return true; }
        }
        return false;
    }

    [[nodiscard]] bool supports_attention_kv(context::KvQuantFormat k_quant,
                                             context::KvQuantFormat v_quant) const noexcept {
        for (const auto& f : attention_kv_formats) {
            if (f.k_quant == k_quant && f.v_quant == v_quant) { return true; }
        }
        return false;
    }
};

// Target-implemented hooks (provided by ninfer_ops_target_hw in src/ops/targets/<T>/hw_profile.cpp).
[[nodiscard]] const ChipHardwareProfile& target_chip_profile(int device_id = 0) noexcept;
[[nodiscard]] const TargetCapabilities& target_capabilities() noexcept;

} // namespace ninfer::ops::common
