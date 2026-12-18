#pragma once

#include "../hw_profile.h"
#include "shared/sm12x/linear/core/cost_model_v2.h"
#include "shared/sm12x/linear/core/cost_model.h"

namespace ninfer::ops::target_linear {

inline constexpr sm12x::TargetHardwareProfile kHardwareProfile =
    sm12x::make_linear_hardware_profile(target_hw::kChipProfile, 0.78, 0.82);

// GraphBody intercepts exclude the common node increment. Unpack rates are
// normalized from measured chip throughput to the target's steady clock.
inline constexpr sm12x::v2::PathMeasurements
path_measurements(QType q, common::ScaleLayout layout, const common::ChipHardwareProfile& hw) {
    sm12x::v2::PathMeasurements x{};
    if (hw.sm_count != 170) return x;
    x.uniform_reduce = {2.6384, 1813.97, 0, 1};
    x.tail_reduce    = {2.7024, 2194.29, 0, 1};
    switch (q) {
    case QType::FP8_E4M3FN_ROW_BF16:
        x.quantize = {2.6064, 1798.81, 8192, 0.88626};
        break;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        x.quantize = {2.6064, 1806.54, 0, 1};
        break;
    case QType::MXFP8:
        x.quantize = {2.5744, 1801.08, 0, 1};
        break;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if (layout == common::ScaleLayout::Tiled128)
            x.quantize = {2.7664, 1814.48, 0, 1};
        else if (layout == common::ScaleLayout::Tiled256)
            x.quantize = {2.5744, 1812.24, 0, 1};
        else
            x.quantize = {2.5104, 1793.79, 0, 1};
        break;
    case QType::Q4_G64_FP16:
        x.deq_telements_per_s = 17.6284;
        break;
    case QType::Q5_G64_FP16:
        x.deq_telements_per_s = 5.8627;
        break;
    case QType::Q6_G64_FP16:
        x.deq_telements_per_s = 5.5209;
        break;
    case QType::Q8_G32_FP16:
        x.deq_telements_per_s = 7.6040;
        break;
    default:
        break;
    }
    x.deq_telements_per_s *= hw.sm_clock_ghz / 2.949;
    return x;
}

} // namespace ninfer::ops::target_linear
