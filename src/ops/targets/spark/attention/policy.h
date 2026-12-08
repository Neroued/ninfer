#pragma once

#include "ops/common/attention/planner.h"

namespace ninfer::ops::target_attention {

// Calibrated for DGX Spark GB10 (SM121a: 48 SMs, 257.42 GB/s LPDDR5X, 24 MiB L2, BF16 ridge 489).
// Tighter split caps avoid partial-merge amplification on 257 GB/s memory; Vision enables
// singleton64 fast copy and 128x128 tiles for segment_length >= 4096 to cut K/V HBM traffic 2x.
inline constexpr common::AttentionTargetPolicy kPolicy{
    .decode_waves               = 2,
    .verify_waves               = 2,
    .max_splits_per_seq         = 24,
    .min_tiles_per_split        = 4,
    .swa_waves                  = 2,
    .swa_max_splits             = 16,
    .swa_min_tiles              = 4,
    .grouped_max_width          = {384, 384, 192, 128, 96, 128},
    .tiled_max_splits           = 8,
    .enable_vision_singleton64  = true,
    .vision_d64_tile128_min_seg = 4096,
};

} // namespace ninfer::ops::target_attention
