#pragma once

#include "../hw_profile.h"
#include "shared/sm12x/linear/core/cost_model.h"

namespace ninfer::ops::target_linear {

inline constexpr sm12x::TargetHardwareProfile kHardwareProfile =
    sm12x::make_linear_hardware_profile(target_hw::kChipProfile, 0.78, 0.82);

} // namespace ninfer::ops::target_linear
