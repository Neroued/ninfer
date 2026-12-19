#pragma once

#include "../hw_profile.h"
#include "shared/sm12x/linear/core/cost_model_v2.h"

namespace ninfer::ops::target_linear {

inline constexpr common::AuxKernelCostModel kSwigluPost{3.56381101969, 227.067313304};

// GraphBody intercepts exclude the common node increment. Unpack rates are
// normalized from measured chip throughput to the target's steady clock.
inline constexpr sm12x::v2::PathMeasurements
path_measurements(QType q, common::ScaleLayout layout, const common::ChipHardwareProfile& hw) {
    sm12x::v2::PathMeasurements x{};
    if (hw.sm_count != 48) return x;
    x.uniform_reduce = {3.17981112252, 243.128780648, 0, 1};
    x.tail_reduce    = {3.65981081936, 265.823920728, 0, 1};
    switch (q) {
    case QType::FP8_E4M3FN_ROW_BF16:
        x.quantize = {3.46781122002, 245.525804776, 8192, 0.958134713816};
        break;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        x.quantize = {3.69181106302, 251.784418415, 0, 1};
        break;
    case QType::MXFP8:
        x.quantize = {3.14781111169, 248.884592047, 0, 1};
        break;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if (layout == common::ScaleLayout::Tiled128)
            x.quantize = {3.56381101969, 239.457140581, 0, 1};
        else if (layout == common::ScaleLayout::Tiled256)
            x.quantize = {3.40381119835, 237.436366225, 0, 1};
        else
            x.quantize = {3.24381114419, 244.967699121, 0, 1};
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
    x.deq_telements_per_s *= hw.sm_clock_ghz / 2.50212599213;
    return x;
}

} // namespace ninfer::ops::target_linear
