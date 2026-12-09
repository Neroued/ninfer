#pragma once

#include "ninfer/core/device.h"
#include "ops/common/attention/partition.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/attention/causal/launch.h"
#include "ops/shared/sm12x/attention/core/kv_codec.cuh"
#include "ops/shared/sm12x/attention/core/page_accessor.cuh"
#include "ops/shared/sm12x/attention/core/softmax.cuh"
#include "ops/shared/sm12x/attention/core/split_pool_dev.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

__device__ __forceinline__ int causal_seq_valid(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].seq_len; }
    if (args.valid == nullptr) { return args.width; }
    const int v = args.valid[b];
    return v < 0 ? 0 : (v > args.width ? args.width : v);
}

__device__ __forceinline__ int causal_seq_q_start(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].q_start; }
    return b * args.width;
}

__device__ __forceinline__ int causal_seq_visible_tiles(const CausalBatchedLaunchArgs& args, int b) {
    const int v = causal_seq_valid(args, b);
    if (v <= 0) { return 0; }
    const std::int32_t* p = args.pos + static_cast<std::int64_t>(causal_seq_q_start(args, b));
    const int p_first     = p[0];
    const int p_last      = p[v - 1];
    const int k_begin     = (args.mod.sliding_window > 0U &&
                             p_first + 1 > static_cast<int>(args.mod.sliding_window))
                                ? ((p_first + 1 - static_cast<int>(args.mod.sliding_window)) &
                                   ~(args.split.key_tile - 1))
                                : 0;
    const int visible = max(0, (p_last + 1) - k_begin);
    return (visible + args.split.key_tile - 1) / args.split.key_tile;
}

__device__ __forceinline__ std::int64_t causal_partial_row(int slot, int tok, int q_head, int width,
                                                           int q_heads) {
    return (static_cast<std::int64_t>(slot) * width + tok) * q_heads + q_head;
}

} // namespace ninfer::ops::sm12x_attn
