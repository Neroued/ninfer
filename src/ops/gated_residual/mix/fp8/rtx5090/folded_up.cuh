#pragma once
#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/linear/kernels/fp8/fp8_a8_mma_common.cuh"
#include "ops/linear/kernels/fp8/fp8_operands.h"

namespace ninfer::ops::detail::hc::mix::fp8 {
// A warp owns eight features of all four streams. Its four B fragments come
// from different physical row slices of the same TMA stage.
template <class S>
__device__ __forceinline__ void folded_stage(const std::uint8_t* x, const std::uint8_t* w,
                                             float (&sum)[S::kMmaTokens][4][4], int wr, int wt,
                                             int lane) {
    constexpr int K = S::kBlockK, F = S::kBlockRows / 4;
    static_assert(S::kWarpRows == 32);
#pragma unroll
    for (int step = 0; step < K / 32; ++step) {
        unsigned a[S::kMmaTokens][4];
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int row = wt * S::kWarpTokens + mt * 16 + (lane % 8) + ((lane / 8) % 2) * 8;
            const int k   = step * 32 + (lane / 16) * 16;
            common::ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                common::smem_addr(x + row * K + fp8_mma_shared_byte<S>(row, k)));
        }
#pragma unroll
        for (int stream = 0; stream < 4; ++stream) {
            const int row = stream * F + wr * 8 + (lane % 8);
            const int k   = step * 32 + (lane / 8 % 2) * 16;
            unsigned b0, b1;
            common::ldmatrix_x2(b0, b1,
                                common::smem_addr(w + row * K + fp8_mma_shared_byte<S>(row, k)));
#pragma unroll
            for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                auto& v = sum[mt][stream];
                common::mma_fp8_e4m3(v[0], v[1], v[2], v[3], a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                     b0, b1);
            }
        }
    }
}

template <class G, class S>
__device__ __forceinline__ void store_folded(Fp8A8Operands a, UpOutput o, int first, int token,
                                             const float (&sum)[S::kMmaTokens][4][4], int wr,
                                             int wt, int lane) {
    constexpr int H = G::kWidth;
    const int d     = first + wr * 8 + 2 * (lane % 4);
    float2 scales[4];
    Pair gains[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        scales[s] = __bfloat1622float2(common::load_vec<Pair>(a.scales + s * H + d));
        gains[s]  = common::load_vec<Pair>(o.gain + s * H + d);
    }
#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const auto t =
                std::int64_t(token) + wt * S::kWarpTokens + mt * 16 + lane / 4 + half * 8;
            if (t >= o.columns) continue;
            const float scale = a.x_scales[t];
            const auto inv    = common::load_vec<float4>(o.inverses + t * 4);
            const float inverses[]{inv.x, inv.y, inv.z, inv.w};
            float2 acc{};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const auto v   = common::load_vec<Pair>(o.z + (t * 4 + s) * H + d);
                const auto z   = __bfloat1622float2(normalize_pair(v, gains[s], inverses[s]));
                const float gx = common::sigmoid(sum[mt][s][half * 2] * scale * scales[s].x);
                const float gy = common::sigmoid(sum[mt][s][half * 2 + 1] * scale * scales[s].y);
                acc.x += __fmul_rn(z.x, gx);
                acc.y += __fmul_rn(z.y, gy);
            }
            common::store_vec(o.x + t * H + d, __floats2bfloat162_rn(acc.x * .25F, acc.y * .25F));
        }
    }
}
} // namespace ninfer::ops::detail::hc::mix::fp8
