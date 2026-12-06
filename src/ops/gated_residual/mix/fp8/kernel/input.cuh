#pragma once
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/numeric/convert.cuh"
#include <cuda_fp8.h>
#include <cstdint>

namespace ninfer::ops::detail::hc::mix::fp8 {
// Injection consumes original BF16 z even when the down projection uses A8.
template <class G>
__global__ __launch_bounds__(256) void inject_bf16(const __nv_bfloat16* z, const __nv_bfloat16* w,
                                                   float* out) {
    const auto col = std::int64_t(blockIdx.x);
    const int s    = blockIdx.y;
    float dot      = 0;
    for (int k = threadIdx.x; k < G::kTotal; k += 256)
        dot = fmaf(__bfloat162float(z[col * G::kTotal + k]), __bfloat162float(w[s * G::kTotal + k]),
                   dot);
    __shared__ float sums[8];
    dot = common::block_reduce_sum<256>(dot, sums);
    if (threadIdx.x == 0) out[col * G::kStreams + s] = 2.F * common::sigmoid(dot * 0.25F);
}

// Encode the down input and compute all four BF16/A16 injection dots from the
// same original values. The encoded activation is never used by injection.
template <class G, int Threads>
__global__ __launch_bounds__(Threads) void encode_injection_pairs(const __nv_bfloat16* input,
                                                                  const __nv_bfloat16* weight,
                                                                  std::uint8_t* codes,
                                                                  float* scales, float* injection) {
    constexpr int Pairs = G::kTotal / 2, Slots = Pairs / Threads;
    static_assert(Pairs % Threads == 0);
    const auto m  = std::int64_t(blockIdx.x);
    const int tid = threadIdx.x;
    __nv_bfloat162 values[Slots];
    float dots[4]{}, maximum = 0;
    const auto accumulate = [&](int p, float2 x) {
        maximum = fmaxf(maximum, fmaxf(fabsf(x.x), fabsf(x.y)));
#pragma unroll
        for (int stream = 0; stream < 4; ++stream) {
            auto w = __bfloat1622float2(
                reinterpret_cast<const __nv_bfloat162*>(weight)[stream * Pairs + p]);
            dots[stream] = fmaf(x.x, w.x, dots[stream]);
            dots[stream] = fmaf(x.y, w.y, dots[stream]);
        }
    };
#pragma unroll
    for (int v = 0; v < Slots; ++v) {
        const int p = tid + Threads * v;
        values[v]   = reinterpret_cast<const __nv_bfloat162*>(input)[m * Pairs + p];
        accumulate(p, __bfloat1622float2(values[v]));
    }
    __shared__ float sums[4][Threads / 32];
    const float bound = common::block_max_broadcast<Threads>(maximum);
    const float scale = bound > 0 ? bound / 448.F : 0.F, inv = scale > 0 ? 1.F / scale : 0.F;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float dot = common::block_reduce_sum<Threads>(dots[s], sums[s]);
        if (tid == 0) injection[m * 4 + s] = 2.F * common::sigmoid(dot * .25F);
    }
#pragma unroll
    for (int v = 0; v < Slots; ++v) {
        int p        = tid + Threads * v;
        const auto x = __bfloat1622float2(values[v]);
        reinterpret_cast<std::uint16_t*>(codes)[m * Pairs + p] =
            __nv_cvt_float2_to_fp8x2(make_float2(x.x * inv, x.y * inv), __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[m] = scale;
}

// Share the original BF16 loads between quantization and all four injection dots.
// One CTA barrier merges all warp reductions.
template <class G, int Threads, bool Encode>
__global__ __launch_bounds__(Threads) void encode_injection_vector(const __nv_bfloat16* input,
                                                                   const __nv_bfloat16* weight,
                                                                   std::uint8_t* codes,
                                                                   float* scales,
                                                                   float* injection) {
    static_assert(G::kTotal % (8 * Threads) == 0 && Threads % 32 == 0 && Threads <= 1024);
    constexpr int Streams = G::kStreams, Slots = G::kTotal / (8 * Threads);
    const auto token = std::int64_t(blockIdx.x);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    uint4 values[Slots];
    float dots[Streams][2]{};
    float maximum = 0.F;
#pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        const int k  = (tid + slot * Threads) * 8;
        values[slot] = common::load_ldg<uint4>(input + token * G::kTotal + k);
        const auto x = common::load_vec<common::Bf16x8Pack>(&values[slot]);
        float2 xs[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            xs[pair] = __bfloat1622float2(x.pair[pair]);
            if constexpr (Encode)
                maximum = fmaxf(maximum, fmaxf(fabsf(xs[pair].x), fabsf(xs[pair].y)));
        }
#pragma unroll
        for (int s = 0; s < Streams; ++s) {
            const auto bits = common::load_ldg<uint4>(weight + s * G::kTotal + k);
            const auto w    = common::load_vec<common::Bf16x8Pack>(&bits);
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const auto y = __bfloat1622float2(w.pair[pair]);
                auto& d      = dots[s][pair % 2];
                d            = fmaf(xs[pair].x, y.x, d);
                d            = fmaf(xs[pair].y, y.y, d);
            }
        }
    }
    constexpr int Warps = Threads / 32;
    __shared__ float sums[Streams][Warps], maxima[Warps], row_scale;
#pragma unroll
    for (int s = 0; s < Streams; ++s) {
        const float sum = common::warp_reduce_sum(dots[s][0] + dots[s][1]);
        if (lane == 0) sums[s][warp] = sum;
    }
    if constexpr (Encode) {
        maximum = common::warp_max(maximum);
        if (lane == 0) maxima[warp] = maximum;
    }
    __syncthreads();
    if (tid < Streams) {
        float dot = sums[tid][0];
#pragma unroll
        for (int w = 1; w < Warps; ++w) dot += sums[tid][w];
        injection[token * Streams + tid] = 2.F * common::sigmoid(dot * .25F);
    }
    if constexpr (Encode) {
        if (warp == 0) {
            const float bound = common::warp_max(lane < Warps ? maxima[lane] : 0.F);
            if (lane == 0) scales[token] = row_scale = bound / 448.F;
        }
        __syncthreads();
        const float scale = row_scale, inverse = scale > 0.F ? 1.F / scale : 0.F;
#pragma unroll
        for (int slot = 0; slot < Slots; ++slot) {
            const auto x = common::load_vec<common::Bf16x8Pack>(&values[slot]);
            alignas(8) std::uint16_t packed[4];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const auto p = __bfloat1622float2(x.pair[pair]);
                packed[pair] = __nv_cvt_float2_to_fp8x2(make_float2(p.x * inverse, p.y * inverse),
                                                        __NV_SATFINITE, __NV_E4M3);
            }
            common::store_vec(codes + token * G::kTotal + (tid + slot * Threads) * 8,
                              common::load_vec<uint2>(packed));
        }
    }
}

// Materialize complete MMA token tiles in private codes/scales. Padding does
// not read BF16 u and is never published as an output column.
template <class G, int Threads>
__global__ __launch_bounds__(Threads) void encode_up(const __nv_bfloat16* input,
                                                     std::uint8_t* codes, float* scales,
                                                     int columns) {
    constexpr int Pairs = G::kRank / 2, Slots = (Pairs + Threads - 1) / Threads;
    const int token = blockIdx.x, tid = threadIdx.x;
    if (token >= columns) {
        for (int pair = tid; pair < Pairs; pair += Threads)
            reinterpret_cast<std::uint16_t*>(codes)[std::int64_t(token) * Pairs + pair] = 0;
        if (tid == 0) scales[token] = 0;
        return;
    }
    float2 values[Slots];
    float maximum = 0;
#pragma unroll
    for (int item = 0; item < Slots; ++item) {
        const int pair = tid + item * Threads;
        values[item]   = pair < Pairs ? __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(
                                          input)[std::int64_t(token) * Pairs + pair])
                                      : make_float2(0, 0);
        maximum        = fmaxf(maximum, fmaxf(fabsf(values[item].x), fabsf(values[item].y)));
    }
    if constexpr (Threads == common::kWarpSize)
        maximum = common::warp_max(maximum);
    else
        maximum = common::block_max_broadcast<Threads>(maximum);
    const float scale = maximum > 0 ? maximum / 448.F : 0.F, inv = scale > 0 ? 1.F / scale : 0.F;
#pragma unroll
    for (int item = 0; item < Slots; ++item) {
        const int pair = tid + item * Threads;
        if (pair < Pairs)
            reinterpret_cast<std::uint16_t*>(codes)[std::int64_t(token) * Pairs + pair] =
                __nv_cvt_float2_to_fp8x2(make_float2(values[item].x * inv, values[item].y * inv),
                                         __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) scales[token] = scale;
}
} // namespace ninfer::ops::detail::hc::mix::fp8
