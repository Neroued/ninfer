#pragma once

#include "ops/shared/sm12x/moe/sm12x_dispatch.h"
#include "ops/targets/rtx5090/hw_profile.h"

namespace ninfer::ops::sm12x::moe {

inline constexpr MoeTargetPolicy kTargetMoePolicy{
    .hw                        = target_hw::kChipProfile,
    .bf16_small_t_limit        = 8,
    .nvfp4_small_t_limit       = 2,
    .fp8_small_t_limit         = 2,
    .int_small_t_limit         = 24,
    .atomic_t_thresh           = 32,
    .grouped_tile_n_medium     = 32,
    .grouped_tile_n_large      = 64,
    .large_t_thresh            = 256,
    .grouped_waves_per_sm      = 32,
    .enable_decode_pdl         = true,
    .enable_nvfp4_swizzled_tma = true,
    .compact_sm_schedule       = false,
};

[[nodiscard]] inline constexpr const MoeTargetPolicy& target_moe_policy() noexcept {
    return kTargetMoePolicy;
}

} // namespace ninfer::ops::sm12x::moe
