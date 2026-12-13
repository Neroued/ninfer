#pragma once

#include "../hw_profile.h"
#include "shared/sm12x/linear_attention/policy.h"

namespace ninfer::ops::target_linear_attention {

inline constexpr sm12x::linear_attn::TargetPolicy kPolicy =
    sm12x::linear_attn::make_default_sm12x_policy(target_hw::kChipProfile, 3, true);

} // namespace ninfer::ops::target_linear_attention
