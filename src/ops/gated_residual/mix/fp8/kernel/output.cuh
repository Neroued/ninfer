#pragma once
#include "ops/common/cuda/memory.cuh"
#include "ops/gated_residual/kernel/norm_word.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/numeric/convert.cuh"
#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::detail::hc::mix::fp8 {
using Bf   = __nv_bfloat16;
using Pair = __nv_bfloat162;

struct DownEpilogue {
    __device__ float apply(int, int, float value) const { return common::silu(value * 0.25F); }
};

struct UpOutput {
    // A normalizing epilogue reads the BF16 updated residual here and uses gain
    // and inverses below. The standalone mixer reads its normalized input here.
    const __nv_bfloat16* z;
    __nv_bfloat16* x;
    int columns;
    const Bf* gain        = nullptr;
    const float* inverses = nullptr;
};

template <class G>
__device__ __forceinline__ Pair normalized_pair(const Bf* z, const Bf* gain,
                                                 const float* inverses, std::int64_t token,
                                                 int row) {
    const auto value = common::load_vec<Pair>(z + token * G::kTotal + row);
    return normalize_pair(value, common::load_vec<Pair>(gain + row),
                          inverses[token * G::kStreams + row / G::kWidth]);
}

// All four streams for a feature tile belong to the same CTA, without repacking weights.
template <class G, int Features>
struct StreamRows {
    static constexpr bool kPaired = false, kContiguousPairs = true;

    __device__ int weight_row(int begin, int row, int) const {
        return (row / Features) * G::kWidth + begin / 4 + row % Features;
    }
};

// Store adjacent FP32 sigmoid values in 8-feature groups. Rotate the shared-memory bank
// groups by feature block so MMA writers and output readers can use vectors.
template <class G>
struct PackedGateOutput {
    template <int Tokens>
    __device__ static int at(int row, int token) {
        static_assert(Tokens % 8 == 0);
        return ((row / 8) * (Tokens / 8) + token / 8) * 64 + ((token % 8) ^ ((row / 8) % 4)) * 8 +
               row % 8;
    }

    template <class S, bool Full = false, bool Normalize = false>
    __device__ static void store(UpOutput o, const float* shared, int first, int token0) {
        constexpr int Features = S::kBlockRows / G::kStreams;
        constexpr int Tokens = S::kBlockTokens, Vectors = Features / 8;
        static_assert(S::kBlockRows % (G::kStreams * 8) == 0);
        for (int i = threadIdx.x; i < Tokens * Vectors; i += S::kThreads) {
            const int t = i / Vectors, d = i % Vectors * 8;
            const auto token = std::int64_t(token0) + t;
            if (Full || token < o.columns) {
                float2 acc[4]{};
#pragma unroll
                for (int stream = 0; stream < G::kStreams; ++stream) {
                    const auto* z =
                        o.z + token * G::kTotal + stream * G::kWidth + first / G::kStreams + d;
                    const uint4 bits = [&] {
                        if constexpr (Normalize && requires { S::kTmaSwizzle; })
                            if constexpr (S::kTmaSwizzle)
                                return common::streaming_load(reinterpret_cast<const uint4*>(z));
                        return common::load_vec<uint4>(z);
                    }();
                    auto residual = common::load_vec<common::Bf16x8Pack>(&bits);
                    if constexpr (Normalize) {
                        const auto weight = common::load_vec<common::Bf16x8Pack>(
                            o.gain + stream * G::kWidth + first / G::kStreams + d);
                        const float inverse = o.inverses[token * G::kStreams + stream];
#pragma unroll
                        for (int p = 0; p < 4; ++p)
                            residual.pair[p] =
                                normalize_pair(residual.pair[p], weight.pair[p], inverse);
                    }
                    const auto* source = shared + at<Tokens>(stream * Features + d, t);
                    const auto lo      = common::load_vec<float4>(source);
                    const auto hi      = common::load_vec<float4>(source + 4);
                    const float2 gates[4]{{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const auto x = __bfloat1622float2(residual.pair[pair]);
                        acc[pair].x += __fmul_rn(gates[pair].x, x.x);
                        acc[pair].y += __fmul_rn(gates[pair].y, x.y);
                    }
                }
                common::Bf16x8Pack result;
#pragma unroll
                for (int pair = 0; pair < 4; ++pair)
                    result.pair[pair] =
                        __floats2bfloat162_rn(acc[pair].x * .25F, acc[pair].y * .25F);
                common::store_vec(o.x + token * G::kWidth + first / G::kStreams + d,
                                  common::load_vec<uint4>(&result));
            }
        }
    }
};

template <class G, bool Coalesced = false, bool Normalize = false>
struct A16UpEpilogue {
    static_assert(!Normalize || Coalesced);

    template <class S>
    static constexpr int kSharedBytes = S::kBlockRows * S::kBlockTokens * 4;

    template <class S, bool Full, class A>
    __device__ void finish_tile(UpOutput output, unsigned char* storage, A& values, int first,
                                int token0, int, int tokens) const {
        constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, F = Rows / 4;
        const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
        // The MMA mainloop shares this storage with the epilogue. Wait for every
        // warp's final operand reads before overwriting it with gate products.
        __syncthreads();
        auto* c          = reinterpret_cast<float*>(storage);
        using Packed     = PackedGateOutput<G>;
        const auto store = [&](int r, int t, float v) {
            if constexpr (Coalesced) {
                c[Packed::template at<Tokens>(r, t)] = common::sigmoid(v);
            } else if (Full || token0 + t < tokens) {
                const int s = r / F, d = first / 4 + r % F;
                c[t * Rows + r] =
                    common::sigmoid(v) *
                    __bfloat162float(
                        output.z[std::int64_t(token0 + t) * G::kTotal + s * G::kWidth + d]);
            }
        };
        const int wr = warp / S::kWarpsTokens, wt = warp % S::kWarpsTokens;
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr)
#pragma unroll
            for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                const int r   = wr * S::kWarpRows + mr * 16 + (lane >> 2),
                          t   = wt * S::kWarpTokens + mt * 8 + 2 * (lane & 3);
                const auto& v = values[mr][mt];
                store(r, t, v[0]);
                store(r, t + 1, v[1]);
                store(r + 8, t, v[2]);
                store(r + 8, t + 1, v[3]);
            }
        __syncthreads();
        if constexpr (Coalesced) {
            Packed::template store<S, Full, Normalize>(output, c, first, token0);
        } else {
            for (int i = tid; i < Tokens * F; i += S::kThreads) {
                const int t = i / F, d = i % F;
                if (Full || token0 + t < tokens) {
                    float sum = 0;
#pragma unroll
                    for (int stream = 0; stream < 4; ++stream) sum += c[t * Rows + stream * F + d];
                    output.x[std::int64_t(token0 + t) * G::kWidth + first / 4 + d] =
                        __float2bfloat16_rn(sum * .25F);
                }
            }
        }
    }
};

// Pairwise, 8x8 microtiles match A8 MMA lanes. A 64-bit shared transaction
// touches each bank once per half warp; adjacent normalized BF16 values share a load.
template <class G, bool Coalesced = false, bool Normalize = false>
struct A8UpEpilogue {
    struct GateInput {
        float2 normalized;
        float2 weight_scale;
    };

    template <class S>
    static constexpr int kSharedBytes = S::kBlockRows * S::kBlockTokens * 4;

    template <int Tokens>
    __device__ static int at(int r, int t) {
        static_assert(Tokens % 8 == 0);
        return ((r / 8) * (Tokens / 8) + t / 8) * 64 + (t % 8) * 8 + r % 8;
    }

    template <class S, bool GuardGates, class A, class LoadGateInput>
    __device__ __forceinline__ static void finish(UpOutput o, unsigned char* storage, A& values,
                                                  int first, int token0, LoadGateInput load) {
        constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, F = Rows / 4;
        static_assert(Rows % (4 * 8) == 0);
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
        auto* c          = reinterpret_cast<float*>(storage);
        const auto store = [&](int r, int t, int token, float x, float y) {
            if (!GuardGates || token < o.columns) {
                const auto gate = load(r, t, token);
                *reinterpret_cast<float2*>(c + at<Tokens>(r, t)) =
                    make_float2(common::sigmoid(x * gate.weight_scale.x) * gate.normalized.x,
                                common::sigmoid(y * gate.weight_scale.y) * gate.normalized.y);
            }
        };
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t     = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
            const int token = GuardGates ? token0 + t : min(token0 + t, o.columns - 1);
            const int next  = GuardGates ? token0 + t + 8 : min(token0 + t + 8, o.columns - 1);
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int r   = wr * S::kWarpRows + mr * 8 + 2 * (lane & 3);
                const auto& v = values[mt][mr];
                store(r, t, token, v[0], v[1]);
                store(r, t + 8, next, v[2], v[3]);
            }
        }
        __syncthreads();
        for (int tile = warp; tile < Tokens / 8 * (F / 8); tile += S::kThreads / 32) {
            const int t = tile / (F / 8) * 8 + (lane >> 2), d = tile % (F / 8) * 8 + 2 * (lane & 3);
            if (token0 + t < o.columns) {
                float2 sum{0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const auto x = *reinterpret_cast<const float2*>(c + at<Tokens>(s * F + d, t));
                    sum.x += x.x;
                    sum.y += x.y;
                }
                *reinterpret_cast<__nv_bfloat162*>(o.x + std::int64_t(token0 + t) * G::kWidth +
                                                   first / 4 + d) =
                    __floats2bfloat162_rn(sum.x * .25F, sum.y * .25F);
            }
        }
    }

    template <class S, bool Full, class A>
    __device__ void finish_tile(UpOutput o, unsigned char* storage, A& values, int first,
                                int token0, int, int) const {
        if constexpr (Coalesced) {
            constexpr int Tokens = S::kBlockTokens;
            const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
            using Packed = PackedGateOutput<G>;
            auto* c      = reinterpret_cast<float*>(storage);
#pragma unroll
            for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                const int t = wt * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
                for (int mr = 0; mr < S::kMmaRows; ++mr) {
                    const int r   = wr * S::kWarpRows + mr * 8 + 2 * (lane % 4);
                    const auto& v = values[mt][mr];
                    common::store_vec(c + Packed::template at<Tokens>(r, t),
                                      make_float2(common::sigmoid(v[0]), common::sigmoid(v[1])));
                    common::store_vec(c + Packed::template at<Tokens>(r, t + 8),
                                      make_float2(common::sigmoid(v[2]), common::sigmoid(v[3])));
                }
            }
            __syncthreads();
            // Full describes the encoded tile and can include private padding.
            Packed::template store<S, false, Normalize>(o, c, first, token0);
        } else {
            const auto load = [&](int row, int, int token) {
                constexpr int Features = S::kBlockRows / 4;
                const int stream = row / Features, d = first / 4 + row % Features;
                auto z = common::load_vec<Pair>(o.z +
                                                (std::int64_t(token) * 4 + stream) * G::kWidth + d);
                if constexpr (Normalize)
                    z = normalize_pair(z, common::load_vec<Pair>(o.gain + stream * G::kWidth + d),
                                       o.inverses[token * 4 + stream]);
                return GateInput{__bfloat1622float2(z), make_float2(1.F, 1.F)};
            };
            // Full describes the private encoded tile; public output columns may be fewer.
            finish<S, false>(o, storage, values, first, token0, load);
        }
    }
};
} // namespace ninfer::ops::detail::hc::mix::fp8
