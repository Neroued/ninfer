#pragma once

#include "core/pdl.cuh"
#include "ops/common/cuda/mma.cuh"
#include "ops/common/quant/fp8.cuh"
#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/linear/kernels/fp8/fp8_operands.h"

namespace ninfer::ops::detail::hc::mix::fp8 {

// Four warps own disjoint K stripes of one row/token tile. Widen weights and
// reconstruct normalized activations cooperatively so every value is converted
// once per tile. Multiple MMA steps reuse the BF16 tiles in shared memory.
template <class G, int Rows, int Tokens, int Parts, bool Normalize>
__global__ __launch_bounds__(128, Tokens == 8 ? 4 : 2) void stage_down_a16(Fp8A16Operands a,
                                                                           const Bf* injection,
                                                                           float* partials,
                                                                           const Bf* gain,
                                                                           const float* inverses) {
    constexpr int Warps = 4, K = Warps * 16, Pitch = K + 8;
    constexpr int Segment = G::kTotal / Parts, Stride = G::kRank + G::kStreams;
    static_assert(G::kRank % Rows == 0 && Rows % 16 == 0 && Tokens % 8 == 0);
    static_assert(Segment % K == 0 && 128 % (K / 8) == 0);
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = blockIdx.x * Rows, token = blockIdx.y * Tokens;
    const int first   = blockIdx.z * Segment;
    const bool inject = blockIdx.x == G::kRank / Rows;

    __shared__ __align__(16) Bf x[Tokens][Pitch], w[Rows][Pitch];
    float acc[Rows / 16][Tokens / 8][4]{};
    if (tid == 0) pdl::trigger_dependents();
    constexpr bool kPrefetchSingleWeight = (Rows == 16 && Tokens == 8);
    if constexpr (kPrefetchSingleWeight) {
        const int wr = tid / (K / 8), wd = (tid % (K / 8)) * 8;
        const auto load_w_raw = [&](int k_off, uint2& bits, uint4& inj_words) {
            if (inject) {
                inj_words = wr < G::kStreams
                                ? common::load_ldg<uint4>(injection + wr * G::kTotal + k_off + wd)
                                : uint4{};
            } else {
                bits = common::load_ldg<uint2>(a.codes + (row + wr) * G::kTotal + k_off + wd);
            }
        };
        uint2 w_bits{};
        uint4 inj_words{};
        load_w_raw(first, w_bits, inj_words);
        for (int offset = 0; offset < Segment; offset += K) {
            const int k = first + offset;
            if (tid < Tokens * (K / 8)) {
                const int t = tid / (K / 8), d = (tid % (K / 8)) * 8;
                uint4 bits{};
                if (token + t < a.tokens) {
                    const auto col = std::int64_t(token + t);
                    bits           = common::load_vec<uint4>(a.x + col * G::kTotal + k + d);
                    if constexpr (Normalize) {
                        auto values        = common::load_vec<common::Bf16x8Pack>(&bits);
                        const auto affine  = common::load_vec<common::Bf16x8Pack>(gain + k + d);
                        const auto inverse = inverses[col * G::kStreams + k / G::kWidth];
#pragma unroll
                        for (int pair = 0; pair < 4; ++pair)
                            values.pair[pair] =
                                normalize_pair(values.pair[pair], affine.pair[pair], inverse);
                        bits = common::load_vec<uint4>(&values);
                    }
                }
                common::store_vec(&x[t][d], bits);
            }
            const uint4 words =
                inject ? inj_words
                       : make_uint4(common::fp8_e4m3x2_to_bf16x2_bits(w_bits.x),
                                    common::fp8_e4m3x2_to_bf16x2_bits(w_bits.x >> 16),
                                    common::fp8_e4m3x2_to_bf16x2_bits(w_bits.y),
                                    common::fp8_e4m3x2_to_bf16x2_bits(w_bits.y >> 16));
            common::store_vec(&w[wr][wd], words);
            __syncthreads();
            uint2 next_w_bits{};
            uint4 next_inj_words{};
            if (offset + K < Segment) load_w_raw(k + K, next_w_bits, next_inj_words);
            const int d     = warp * 16 + (lane % 4) * 2;
            const int base  = lane / 4;
            const auto a0   = common::load_vec<unsigned>(&w[base][d]);
            const auto a1   = common::load_vec<unsigned>(&w[base + 8][d]);
            const auto a2   = common::load_vec<unsigned>(&w[base][d + 8]);
            const auto a3   = common::load_vec<unsigned>(&w[base + 8][d + 8]);
            const auto b0   = common::load_vec<unsigned>(&x[base][d]);
            const auto b1   = common::load_vec<unsigned>(&x[base][d + 8]);
            auto& c         = acc[0][0];
            common::mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
            w_bits    = next_w_bits;
            inj_words = next_inj_words;
            __syncthreads();
        }
    } else {
        for (int offset = 0; offset < Segment; offset += K) {
            const int k = first + offset;
#pragma unroll
            for (int cell = tid; cell < Tokens * (K / 8); cell += 128) {
                const int t = cell / (K / 8), d = (cell % (K / 8)) * 8;
                uint4 bits{};
                if (token + t < a.tokens) {
                    const auto col = std::int64_t(token + t);
                    bits           = common::load_vec<uint4>(a.x + col * G::kTotal + k + d);
                    if constexpr (Normalize) {
                        auto values        = common::load_vec<common::Bf16x8Pack>(&bits);
                        const auto affine  = common::load_vec<common::Bf16x8Pack>(gain + k + d);
                        const auto inverse = inverses[col * G::kStreams + k / G::kWidth];
#pragma unroll
                        for (int pair = 0; pair < 4; ++pair)
                            values.pair[pair] =
                                normalize_pair(values.pair[pair], affine.pair[pair], inverse);
                        bits = common::load_vec<uint4>(&values);
                    }
                }
                common::store_vec(&x[t][d], bits);
            }
#pragma unroll
            for (int cell = tid; cell < Rows * (K / 8); cell += 128) {
                const int r = cell / (K / 8), d = (cell % (K / 8)) * 8;
                uint4 words{};
                if (inject) {
                    if (r < G::kStreams)
                        words = common::load_ldg<uint4>(injection + r * G::kTotal + k + d);
                } else {
                    const auto bits =
                        common::load_ldg<uint2>(a.codes + (row + r) * G::kTotal + k + d);
                    words = make_uint4(common::fp8_e4m3x2_to_bf16x2_bits(bits.x),
                                       common::fp8_e4m3x2_to_bf16x2_bits(bits.x >> 16),
                                       common::fp8_e4m3x2_to_bf16x2_bits(bits.y),
                                       common::fp8_e4m3x2_to_bf16x2_bits(bits.y >> 16));
                }
                common::store_vec(&w[r][d], words);
            }
            __syncthreads();
            const int d = warp * 16 + (lane % 4) * 2;
#pragma unroll
            for (int r = 0; r < Rows / 16; ++r) {
                const int base = r * 16 + lane / 4;
                const auto a0  = common::load_vec<unsigned>(&w[base][d]);
                const auto a1  = common::load_vec<unsigned>(&w[base + 8][d]);
                const auto a2  = common::load_vec<unsigned>(&w[base][d + 8]);
                const auto a3  = common::load_vec<unsigned>(&w[base + 8][d + 8]);
#pragma unroll
                for (int t = 0; t < Tokens / 8; ++t) {
                    const int base_t = t * 8 + lane / 4;
                    const auto b0    = common::load_vec<unsigned>(&x[base_t][d]);
                    const auto b1    = common::load_vec<unsigned>(&x[base_t][d + 8]);
                    auto& c          = acc[r][t];
                    common::mma_bf16(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    __shared__ float4 sums[Warps][32];
#pragma unroll
    for (int r = 0; r < Rows / 16; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens / 8; ++t) {
            const auto& c    = acc[r][t];
            sums[warp][lane] = make_float4(c[0], c[1], c[2], c[3]);
            __syncthreads();
            if (warp == 0) {
                auto out = sums[0][lane];
#pragma unroll
                for (int w = 1; w < Warps; ++w) {
                    const auto v = sums[w][lane];
                    out.x += v.x;
                    out.y += v.y;
                    out.z += v.z;
                    out.w += v.w;
                }
                const int column = token + 8 * t + 2 * (lane % 4);
                const int r0     = row + r * 16 + lane / 4;
                if (column < a.tokens && (!inject || r0 < G::kRank + G::kStreams)) {
                    auto* dst = partials + (std::int64_t(blockIdx.z) * a.tokens + column) * Stride;
                    dst[r0]   = out.x;
                    if (!inject) dst[r0 + 8] = out.z;
                    if (column + 1 < a.tokens) {
                        dst[Stride + r0] = out.y;
                        if (!inject) dst[Stride + r0 + 8] = out.w;
                    }
                }
            }
            __syncthreads();
        }
    }
}
} // namespace ninfer::ops::detail::hc::mix::fp8
