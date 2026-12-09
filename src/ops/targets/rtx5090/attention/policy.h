#pragma once

#include "ops/common/attention/planner.h"

namespace ninfer::ops::target_attention {

// Calibrated for RTX 5090 (SM120a: 170 SMs, 1792.0 GB/s GDDR7, 96 MiB L2, BF16 ridge 117 FLOP/B).
// max_splits_per_seq=128 allows B=1 Hkv=4 to launch exact 2.00 full waves (85*4=340 CTAs).
inline constexpr common::AttentionTargetPolicy kPolicy{
    .decode_waves               = 2,
    .verify_waves               = 2,
    .max_splits_per_seq         = 128,
    .min_tiles_per_split        = 2,
    .swa_waves                  = 2,
    .swa_max_splits             = 64,
    .swa_min_tiles              = 1,
    .grouped_max_width          = {256, 256, 256, 80, 256, 80},
    .tiled_max_splits           = 8,
    .enable_vision_singleton64  = true,
    .vision_d64_tile128_min_seg = 0,
};

} // namespace ninfer::ops::target_attention
