#pragma once

#include "../hw_profile.h"
#include "ops/common/linear/cost_model.h"

namespace ninfer::ops::target_linear {

inline constexpr common::TargetHardwareProfile kHardwareProfile =
    common::make_linear_hardware_profile(target_hw::kChipProfile, 0.78, 0.82);

} // namespace ninfer::ops::target_linear
