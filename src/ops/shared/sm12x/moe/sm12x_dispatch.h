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

// Per-target SM12x MoE scheduling policy (populated in targets/{rtx5090,spark}/moe/policy.h).
struct MoeTargetPolicy {
    common::ChipHardwareProfile hw{};
    // Token thresholds separating Small-M direct-route decode vs Medium/Large-M grouped MMA.
    int bf16_small_t_limit    = 8;
    int nvfp4_small_t_limit   = 16;
    int fp8_small_t_limit     = 16;
    int int_small_t_limit     = 8;
    // Token thresholds where atomic routed_sum beats deterministic contributions[K*T, H].
    int atomic_t_thresh       = 64;
    // Default grouped MMA column tile sizes.
    int grouped_tile_n_medium = 32;
    int grouped_tile_n_large  = 64;
    int large_t_thresh        = 256;
    // Persistent CTA waves per SM for grouped MMA.
    int queued_ctas_per_sm    = 3;
    // Prefer A16 decode vs A4/A8 activation quantization threshold (Spark higher than 5090).
    int nvfp4_a4_t_thresh     = 16;
    int fp8_a8_t_thresh       = 16;
};

} // namespace ninfer::ops::sm12x::moe
