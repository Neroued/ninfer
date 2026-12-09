#pragma once

#include "ops/shared/sm12x/moe/sm12x_dispatch.h"
#include "ops/targets/spark/hw_profile.h"

namespace ninfer::ops::sm12x::moe {

[[nodiscard]] inline const MoeTargetPolicy& target_moe_policy() noexcept {
    static const MoeTargetPolicy kPolicy = [] {
        MoeTargetPolicy p{};
        p.hw                    = target_hw::kChipProfile;
        p.bf16_small_t_limit    = 8;
        p.nvfp4_small_t_limit   = 1;
        p.fp8_small_t_limit     = 2;
        p.int_small_t_limit     = 8;
        p.atomic_t_thresh       = 64;
        p.grouped_tile_n_medium = 32;
        p.grouped_tile_n_large  = 64;
        p.large_t_thresh        = 256;
        p.queued_ctas_per_sm    = 6;
        p.nvfp4_a4_t_thresh     = 2;
        p.fp8_a8_t_thresh       = 4;
        return p;
    }();
    return kPolicy;
}

} // namespace ninfer::ops::sm12x::moe
