#pragma once

#include "../hw_profile.h"
#include "shared/sm12x/linear/core/cost_model_v2.h"
#include "pools.h"
#include "shared/sm12x/linear/core/cost_model.h"

namespace ninfer::ops::target_linear {

inline constexpr sm12x::TargetHardwareProfile kHardwareProfile =
    sm12x::make_linear_hardware_profile(target_hw::kChipProfile, 0.75, 0.80, rank_cold);

// UMA measurements are independent of the discrete GPU profiles.
inline constexpr sm12x::v2::PathMeasurements path_measurements(QType, common::ScaleLayout,
                                                               const common::ChipHardwareProfile&) {
    return {};
}

} // namespace ninfer::ops::target_linear
