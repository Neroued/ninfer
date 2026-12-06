#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/moe/kernels/cuda/output.cuh"
#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048 {

template <int H, class Output>
struct SharedOutput {
    Output output;
    const float* beta;
    const float* routed;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const int index     = token * H + row;
        const bool live     = output.is_live(token);
        const float initial = output.initial(index, live);
        const float local   = routed ? routed[index] : 0;
        output.store(index, fmaf(beta[token], value, initial + local), live);
    }

    __device__ __forceinline__ void store_eight(int row, int token, const float* values) const {
        const int index = token * H + row;
        const bool live = output.is_live(token);
        float4 first{}, second{};
        if constexpr (std::is_same_v<Output, BfloatResult>) {
            if (output.add_residual) {
                if (!live) return;
                const auto bits = common::load_vec<uint4>(output.data + index);
                const auto a    = common::bf16x2_bits_to_float2(bits.x);
                const auto b    = common::bf16x2_bits_to_float2(bits.y);
                const auto c    = common::bf16x2_bits_to_float2(bits.z);
                const auto d    = common::bf16x2_bits_to_float2(bits.w);
                first           = make_float4(a.x, a.y, b.x, b.y);
                second          = make_float4(c.x, c.y, d.x, d.y);
            }
        }
        if (live) {
            const float weight = beta[token];
            const auto combine = [&](int offset, float4 initial) {
                float4 local{};
                if (routed) {
                    const uint4 bits =
                        common::streaming_load(reinterpret_cast<const uint4*>(routed + index + offset));
                    local = make_float4(__uint_as_float(bits.x), __uint_as_float(bits.y),
                                        __uint_as_float(bits.z), __uint_as_float(bits.w));
                }
                const auto part = common::load_vec<float4>(values + offset);
                return make_float4(fmaf(weight, part.x, initial.x + local.x),
                                   fmaf(weight, part.y, initial.y + local.y),
                                   fmaf(weight, part.z, initial.z + local.z),
                                   fmaf(weight, part.w, initial.w + local.w));
            };
            first  = combine(0, first);
            second = combine(4, second);
        }
        if constexpr (std::is_same_v<Output, BfloatResult>) {
            common::store_vec(output.data + index,
                              make_uint4(common::pack_bf16x2(first.x, first.y),
                                         common::pack_bf16x2(first.z, first.w),
                                         common::pack_bf16x2(second.x, second.y),
                                         common::pack_bf16x2(second.z, second.w)));
        } else {
            common::store_vec(output.data + index, first);
            common::store_vec(output.data + index + 4, second);
        }
    }
};

struct SharedA8Epilogue {
    template <class S>
    static constexpr int kSharedBytes = S::kBlockTokens * (S::kBlockRows + 8) * sizeof(float);

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4],
                int row_begin, int token_begin, int, int token_end) const {
        constexpr int producers = [] {
            if constexpr (requires { S::kProducerThreads; })
                return S::kProducerThreads;
            else
                return 0;
        }();
        constexpr int threads = S::kThreads - producers;
        constexpr int stride  = S::kBlockRows + 8;
        const int tid = threadIdx.x - producers, warp = tid / 32, lane = tid % 32;
        const int token        = (warp / S::kWarpsRows) * S::kWarpTokens + lane / 4;
        const int row          = (warp % S::kWarpsRows) * S::kWarpRows + 2 * (lane & 3);
        const auto synchronize = [] {
            if constexpr (producers)
                asm volatile("bar.sync 1, %0;" : : "r"(threads) : "memory");
            else
                __syncthreads();
        };
        auto* tile = reinterpret_cast<float*>(scratch);
        // The contraction has released its input staging. Transpose the FP32
        // fragments so each group of lanes can load and store consecutive rows.
#pragma unroll
        for (int n = 0; n < S::kMmaTokens; ++n) {
            const int t = token + n * 16;
#pragma unroll
            for (int m = 0; m < S::kMmaRows; ++m) {
                const int r = row + m * 8;
                *reinterpret_cast<float2*>(tile + t * stride + r) =
                    make_float2(acc[n][m][0], acc[n][m][1]);
                *reinterpret_cast<float2*>(tile + (t + 8) * stride + r) =
                    make_float2(acc[n][m][2], acc[n][m][3]);
            }
        }
        synchronize();
        constexpr int vectors = S::kBlockRows / 8;
        for (int item = tid; item < S::kBlockTokens * vectors; item += threads) {
            const int t = item / vectors;
            const int r = (item % vectors) * 8;
            if (Full || token_begin + t < token_end)
                output.store_eight(row_begin + r, token_begin + t, tile + t * stride + r);
        }
    }
};

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048
