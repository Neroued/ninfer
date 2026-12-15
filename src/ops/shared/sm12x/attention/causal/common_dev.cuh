#pragma once

#include "ninfer/core/device.h"
#include "common/attention/partition.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/causal/launch.h"
#include "shared/sm12x/attention/core/kv_codec.cuh"
#include "shared/sm12x/attention/core/page_accessor.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/attention/core/split_pool_dev.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

// SM121 (GB10 unified LPDDR5X SoC) reaches ~90% DRAM BW with L1-allocating cp.async.ca
// vs ~70% with L1-bypassing cp.async.cg, whereas discrete GDDR7 SM120 favors cp.async.cg.
__device__ __forceinline__ constexpr Cache quant_kv_load_cache() noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1210)
    return Cache::ca;
#else
    return Cache::cg;
#endif
}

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

// Split zero owns the entire inactive suffix of a batched query tile, even when
// live rows go through partials. Compact ragged tiles never carry a validity mask.
template <int D, int Br>
__device__ __forceinline__ void clear_tiled_query_tail(const CausalBatchedLaunchArgs& args,
                                                       int q0, int live, int q_head, int split) {
    if (!args.valid || split || q0 + Br <= live) { return; }
    const int stop = min(args.width, q0 + Br);
    for (int tok = max(live, q0) + (threadIdx.x >> 5); tok < stop; tok += blockDim.x >> 5) {
        const auto row = static_cast<std::int64_t>(tok) * args.geom.query_heads + q_head;
        const int lane = threadIdx.x & 31;
        for (int d = lane * 8; d < D; d += 32 * 8) {
            common::store_vec(args.out + row * D + d, make_uint4(0, 0, 0, 0));
        }
        if (lane == 0 && args.mod.lse_out) { args.mod.lse_out[row] = -CUDART_INF_F; }
    }
}

} // namespace ninfer::ops::sm12x_attn
