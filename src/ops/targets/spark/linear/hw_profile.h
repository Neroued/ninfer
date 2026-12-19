#pragma once

#include "../hw_profile.h"
#include "shared/sm12x/linear/core/cost_model.h"

namespace ninfer::ops::target_linear {

inline constexpr common::AuxKernelCostModel kSwigluPost{3.56381101969, 227.067313304, 0, 1, 1230.7230505};

inline constexpr common::AuxKernelCostModel
scaled_aux(common::AuxKernelCostModel a, const common::ChipHardwareProfile& hw) {
    const double factor = hw.hbm_bw_gbps / target_hw::kChipProfile.hbm_bw_gbps;
    a.eff_bw_gbps *= factor;
    a.resident_eff_bw_gbps *= factor;
    return a;
}

// GraphBody intercepts exclude the common node increment. Unpack rates are
// normalized from measured chip throughput to the target's steady clock.
inline constexpr sm12x::cost::PathMeasurements
path_measurements(QType q, common::ScaleLayout layout, const common::ChipHardwareProfile& hw) {
    sm12x::cost::PathMeasurements x{};
    x.uniform_reduce = {3.17981112252, 243.128780648, 0, 1, 241.496095103};
    x.tail_reduce    = {3.65981081936, 265.823920728, 0, 1, 265.823920728};
    switch (q) {
    case QType::FP8_E4M3FN_ROW_BF16:
        x.quantize = {3.46781122002, 245.525804776, 8192, 0.958134713816, 1175.9163425};
        break;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        x.quantize = {3.69181106302, 251.784418415, 0, 1, 797.015025427};
        break;
    case QType::MXFP8:
        x.quantize = {3.14781111169, 248.884592047, 0, 1, 719.768099971};
        break;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if (layout == common::ScaleLayout::Tiled128)
            x.quantize = {3.56381101969, 239.457140581, 0, 1, 1299.31146584};
        else if (layout == common::ScaleLayout::Tiled256)
            x.quantize = {3.40381119835, 237.436366225, 0, 1, 1230.30031049};
        else
            x.quantize = {3.24381114419, 244.967699121, 0, 1, 1301.82953064};
        break;
    case QType::Q4_G64_FP16:
        x.deq_telements_per_s = 4.53057314971;
        break;
    case QType::Q5_G64_FP16:
        x.deq_telements_per_s = 1.44520431072;
        break;
    case QType::Q6_G64_FP16:
        x.deq_telements_per_s = 1.3568919994;
        break;
    case QType::Q8_G32_FP16:
        x.deq_telements_per_s = 1.87487512656;
        break;
    default:
        break;
    }
    x.deq_telements_per_s *=
        (hw.sm_clock_ghz / 2.50212599213) *
        (static_cast<double>(hw.sm_count) / target_hw::kChipProfile.sm_count);
    x.uniform_reduce = scaled_aux(x.uniform_reduce, hw);
    x.tail_reduce = scaled_aux(x.tail_reduce, hw);
    x.quantize = scaled_aux(x.quantize, hw);
    return x;
}

} // namespace ninfer::ops::target_linear
