#pragma once

#include "../hw_profile.h"
#include "shared/sm12x/linear/core/cost_model.h"

namespace ninfer::ops::target_linear {

inline constexpr common::AuxKernelCostModel kSwigluPost{2.57435399053, 1831.99957053, 0, 1, 1876.92606336};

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
    x.uniform_reduce = {2.63835377936, 1813.96686665, 0, 1, 4207.76866443};
    x.tail_reduce    = {2.70235380103, 2194.28554164, 0, 1, 2194.28554164};
    switch (q) {
    case QType::FP8_E4M3FN_ROW_BF16:
        x.quantize = {2.60635376853, 1798.81091559, 8192, 0.886261946419, 1846.68538858};
        break;
    case QType::FP8_E4M3FN_BLOCK128X128_FP32:
    case QType::FP8_E4M3FN_BLOCK128X128_BF16:
        x.quantize = {2.60635376853, 1806.54403164, 0, 1, 1966.89113171};
        break;
    case QType::MXFP8:
        x.quantize = {2.57435399053, 1801.08437019, 0, 1, 1814.21009451};
        break;
    case QType::NVFP4:
    case QType::NVFP4_MUL:
        if (layout == common::ScaleLayout::Tiled128)
            x.quantize = {2.76635382269, 1814.48417509, 0, 1, 1654.54184552};
        else if (layout == common::ScaleLayout::Tiled256)
            x.quantize = {2.57435399053, 1812.24053397, 0, 1, 1622.5700123};
        else
            x.quantize = {2.51035396886, 1793.79039578, 0, 1, 1671.00495382};
        break;
    case QType::Q4_G64_FP16:
        x.deq_telements_per_s = 17.6283544157;
        break;
    case QType::Q5_G64_FP16:
        x.deq_telements_per_s = 5.86271895403;
        break;
    case QType::Q6_G64_FP16:
        x.deq_telements_per_s = 5.52087215276;
        break;
    case QType::Q8_G32_FP16:
        x.deq_telements_per_s = 7.6039952968;
        break;
    default:
        break;
    }
    x.deq_telements_per_s *=
        (hw.sm_clock_ghz / 2.94901222285) *
        (static_cast<double>(hw.sm_count) / target_hw::kChipProfile.sm_count);
    x.uniform_reduce = scaled_aux(x.uniform_reduce, hw);
    x.tail_reduce = scaled_aux(x.tail_reduce, hw);
    x.quantize = scaled_aux(x.quantize, hw);
    return x;
}

} // namespace ninfer::ops::target_linear
