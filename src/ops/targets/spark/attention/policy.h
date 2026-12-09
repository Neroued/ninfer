#pragma once

#include "ops/common/attention/planner.h"

namespace ninfer::ops::target_attention {

// Calibrated for DGX Spark GB10 (SM121a: 48 SMs, 273.0 GB/s LPDDR5X, 24 MiB L2, BF16 ridge 461).
// max_splits_per_seq=48 allows B=1 Hkv=4 to launch exact 2.00 full waves (24*4=96 CTAs).
inline constexpr common::AttentionTargetPolicy kPolicy{
    .decode_waves               = 2,
    .verify_waves               = 2,
    .max_splits_per_seq         = 48,
    .min_tiles_per_split        = 2,
    .swa_waves                  = 2,
    .swa_max_splits             = 24,
    .swa_min_tiles              = 1,
    .grouped_max_width          = {256, 256, 256, 80, 256, 80},
    .tiled_max_splits           = 8,
    .enable_vision_singleton64  = true,
    .vision_d64_tile128_min_seg = 4096,
};

} // namespace ninfer::ops::target_attention
