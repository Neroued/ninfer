#pragma once

#include "../hw_profile.h"
#include "shared/sm12x/linear_attention/policy.h"

namespace ninfer::ops::target_linear_attention {

inline constexpr sm12x::linear_attn::TargetPolicy kPolicy = [] {
    auto p = sm12x::linear_attn::make_default_sm12x_policy(target_hw::kChipProfile, 3, true);
    // Keep the staged packets and recurrent state resident between kernels.
    p.kda_chunk.l2_window_budget = p.hw.l2_bytes / 6;
    return p;
}();

} // namespace ninfer::ops::target_linear_attention
