#pragma once

#include "common/linear_attention/planner.h"
#include "common/target_hardware.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x::linear_attn {

struct TargetPolicy {
    common::ChipHardwareProfile hw{};
    common::LinearChunkPolicy gdn_chunk{};
    common::LinearChunkPolicy kda_chunk{};
    int kda_chunk_stages = 3;
    int chunk_stages       = 4; // 4 on RTX 5090, 3 on DGX Spark
    int fold_warps_fp32    = 8; // CTA warps for FP32 all-layer fold
    int fold_rows_per_pass = 4; // Double-buffered prefetch depth for FP32 fold
    bool fold_use_subgroup = false; // Single-pass 8-lane register-resident fold on LPDDR5X (Spark)
};

[[nodiscard]] constexpr TargetPolicy make_default_sm12x_policy(
    const common::ChipHardwareProfile& hw, int chunk_stages = 4,
    bool fold_use_subgroup = false) noexcept {
    TargetPolicy p{};
    p.hw                  = hw;
    p.chunk_stages        = chunk_stages;
    p.fold_use_subgroup   = fold_use_subgroup;
    p.gdn_chunk.first_chunked_tokens = 16;
    p.gdn_chunk.l2_window_budget =
        static_cast<std::size_t>(static_cast<double>(hw.l2_bytes) * 0.42);
    p.gdn_chunk.min_window_chunks = 8;
    p.gdn_chunk.max_window_chunks = 256;

    p.kda_chunk.first_chunked_tokens = 12;
    p.kda_chunk.l2_window_budget =
        static_cast<std::size_t>(static_cast<double>(hw.l2_bytes) * 0.42);
    p.kda_chunk.min_window_chunks = 8;
    p.kda_chunk.max_window_chunks = 128;

    p.fold_warps_fp32    = 8;
    p.fold_rows_per_pass = 4;
    return p;
}

} // namespace ninfer::ops::sm12x::linear_attn
