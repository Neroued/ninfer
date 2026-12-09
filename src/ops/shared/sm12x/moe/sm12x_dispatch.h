#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"
#include "ninfer/ops/moe/types.h"
#include "ops/common/target_hardware.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x::moe {

// Per-target SM12x MoE scheduling policy (defined as constexpr in targets/{rtx5090,spark}/moe/policy.h).
struct MoeTargetPolicy {
    common::ChipHardwareProfile hw{};
    // Token thresholds separating Small-M direct-route decode vs Medium/Large-M grouped MMA.
    int bf16_small_t_limit    = 8;
    int nvfp4_small_t_limit   = 2;
    int fp8_small_t_limit     = 2;
    int int_small_t_limit     = 24;
    // Token threshold where atomic routed_sum beats deterministic contributions[K*T, H].
    int atomic_t_thresh       = 32;
    // Default grouped MMA column tile sizes (BF16 / groupwise-int).
    int grouped_tile_n_medium = 32;
    int grouped_tile_n_large  = 64;
    int large_t_thresh        = 256;
    // Persistent CTA waves per SM for grouped MMA work-stealing grid cap.
    int grouped_waves_per_sm  = 32;
    // Architecture-specific schedule toggles (eliminates magic sm_count thresholds inside kernels).
    bool enable_decode_pdl         = true;
    bool enable_nvfp4_swizzled_tma = true;
    bool compact_sm_schedule       = false;
};

} // namespace ninfer::ops::sm12x::moe
