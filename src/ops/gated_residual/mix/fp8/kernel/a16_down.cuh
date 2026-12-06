#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/linear/kernels/fp8/fp8_operands.h"

namespace ninfer::ops::detail::hc::mix::fp8 {

// BF16 tensor cores, with exactly widened FP8 weights. Four independent warps
// reduce separate K stripes before publishing a token-major partition.
template <class G, int Parts, int Tokens>
__global__ __launch_bounds__(128, 3) void down_a16_partition(Fp8A16Operands a,
                                                             const __nv_bfloat16* injection,
                                                             float* partials) {
    constexpr int Rows = 16, Warps = 4, Segment = G::kTotal / Parts;
    static_assert(G::kTotal % (Parts * Warps * 16) == 0);
    static_assert(G::kRank % Rows == 0 && Tokens % 8 == 0 && G::kStreams <= 8);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    if (tid == 0) pdl::trigger_dependents();
    const int row     = blockIdx.x * Rows + lane / 4;
    const bool inject = blockIdx.x == G::kRank / Rows;
    const int token   = blockIdx.y * Tokens + lane / 4;
    const int first   = blockIdx.z * Segment + warp * 16 + (lane % 4) * 2;
    float accumulators[Tokens / 8][4]{};
#pragma unroll 2
    for (int step = 0; step < Segment / (Warps * 16); ++step) {
        const int k          = first + step * Warps * 16;
        const auto load_code = [&](int r, int i) {
            return common::fp8_e4m3x2_to_bf16x2_bits(
                common::load_ldg<std::uint16_t>(a.codes + r * G::kTotal + i));
        };
        unsigned a0, a1, a2, a3;
        if (inject) {
            const int stream = lane / 4;
            a0 = a2 = 0;
            if (stream < G::kStreams) {
                const auto* w = injection + stream * G::kTotal + k;
                a0            = common::load_ldg<unsigned>(w);
                a2            = common::load_ldg<unsigned>(w + 8);
            }
            a1 = a3 = 0;
        } else {
            a0 = load_code(row, k);
            a1 = load_code(row + 8, k);
            a2 = load_code(row, k + 8);
            a3 = load_code(row + 8, k + 8);
        }
#pragma unroll
        for (int tile = 0; tile < Tokens / 8; ++tile) {
            const int t = token + tile * 8;
            unsigned b0 = 0, b1 = 0;
            if (t < a.tokens) {
                const auto* x = a.x + std::int64_t(t) * G::kTotal + k;
                b0            = common::load_ldg<unsigned>(x);
                b1            = common::load_ldg<unsigned>(x + 8);
            }
            auto& c = accumulators[tile];
            common::mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
        }
    }
    __shared__ float4 sums[Warps][Tokens / 8][32];
#pragma unroll
    for (int tile = 0; tile < Tokens / 8; ++tile) {
        const auto& c          = accumulators[tile];
        sums[warp][tile][lane] = make_float4(c[0], c[1], c[2], c[3]);
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int tile = 0; tile < Tokens / 8; ++tile) {
            auto out = sums[0][tile][lane];
#pragma unroll
            for (int w = 1; w < Warps; ++w) {
                const auto v = sums[w][tile][lane];
                out.x += v.x;
                out.y += v.y;
                out.z += v.z;
                out.w += v.w;
            }
            const int t          = blockIdx.y * Tokens + tile * 8 + 2 * (lane % 4);
            constexpr int stride = G::kRank + G::kStreams;
            const auto base      = (std::int64_t(blockIdx.z) * a.tokens + t) * stride + row;
            if ((!inject || lane / 4 < G::kStreams) && t < a.tokens) {
                partials[base] = out.x;
                if (!inject) partials[base + 8] = out.z;
            }
            if ((!inject || lane / 4 < G::kStreams) && t + 1 < a.tokens) {
                partials[base + stride] = out.y;
                if (!inject) partials[base + stride + 8] = out.w;
            }
        }
    }
}
} // namespace ninfer::ops::detail::hc::mix::fp8
