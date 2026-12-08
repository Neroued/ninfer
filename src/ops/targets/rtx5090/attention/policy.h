#pragma once

#include "ops/common/attention/planner.h"

namespace ninfer::ops::target_attention {

// Calibrated for RTX 5090 (SM120a: 170 SMs, 1674.5 GB/s GDDR7, 96 MiB L2, BF16 ridge 125 FLOP/B).
inline constexpr common::AttentionTargetPolicy kPolicy{
    .decode_waves               = 2,
    .verify_waves               = 2,
    .max_splits_per_seq         = 64,
    .min_tiles_per_split        = 2,
    .swa_waves                  = 2,
    .swa_max_splits             = 32,
    .swa_min_tiles              = 2,
    .grouped_max_width          = {256, 256, 128, 80, 64, 80},
    .tiled_max_splits           = 16,
    .enable_vision_singleton64  = false,
    .vision_d64_tile128_min_seg = 0,
};

} // namespace ninfer::ops::target_attention
