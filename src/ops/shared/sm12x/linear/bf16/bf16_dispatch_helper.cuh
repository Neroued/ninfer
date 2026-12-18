#pragma once

#include "shared/sm12x/linear/bf16/bf16_pool.cuh"
#include "shared/sm12x/linear/epilogue/epilogue.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"

#include <algorithm>
#include <type_traits>

namespace ninfer::ops::sm12x::bf16 {

// Zero-overhead CTA-bound single-segment split output wrapper.
// Passed via const __grid_constant__ so NVCC keeps the 200B plan in constant memory
// (0B stack frame, 0 regs live across K-loop) and binds once per CTA / persistent tile.
struct Bf16SingleSegOutput {
    common::LinearSplitPlan plan{};
};

template <class Output>
inline constexpr bool kIsBf16SingleSegOutput = std::is_same_v<Output, Bf16SingleSegOutput>;

template <class Output>
__device__ __forceinline__ auto bind_bf16_tile_output(const Output& output, int row0) {
    if constexpr (kIsBf16SingleSegOutput<Output>) {
        return SingleSegTileBind{}(output.plan, row0);
    } else {
        return output;
    }
}

// Vectorized warp-shuffle 32-bit BF16 pair store for m16n8 MMA fragments (0 extra SMEM).
// Supports ALL 4 epilogues (Identity, Bias, Residual, BiasResidual) AND CTA-bound SingleSegSplit
// (where out_row is tile-local [0, BM) and ep_row stays in parent coordinates [0, rows)).
// Residual reads & stores are 32-bit coalesced (8 lanes x 4B = 32B/sector) with FP32 accumulation
// before a single BF16 round, eliminating the 2-byte scalar residual bottleneck.
template <bool Streaming = false, bool TokenWindow = false, bool CheckRowBounds = false,
          class Epilogue>
__device__ __forceinline__ void
store_bf16_mma_fragment_warp(const ContiguousBf16Output& output, const Epilogue& epilogue,
                             int out_row, int ep_row, int token, float4 v, int out_rows,
                             int ep_rows, int tokens, int first_token = 0) {
    if constexpr (!Epilogue::kHasResidual) {
        if constexpr (CheckRowBounds) {
            if (((out_rows | output.ld) & 1) != 0) {
                if (token < tokens && (!TokenWindow || token >= first_token)) {
                    if (out_row < out_rows)
                        output.store(out_row, token, epilogue.apply(ep_row, token, v.x));
                    if (out_row + 8 < out_rows)
                        output.store(out_row + 8, token, epilogue.apply(ep_row + 8, token, v.z));
                }
                if (token + 1 < tokens && (!TokenWindow || token + 1 >= first_token)) {
                    if (out_row < out_rows)
                        output.store(out_row, token + 1, epilogue.apply(ep_row, token + 1, v.y));
                    if (out_row + 8 < out_rows)
                        output.store(out_row + 8, token + 1,
                                     epilogue.apply(ep_row + 8, token + 1, v.w));
                }
                return;
            }
        }
        if constexpr (Epilogue::kHasBias) {
            const __nv_bfloat16* bptr = epilogue.bias;
            asm volatile("" : "+l"(bptr)::"memory");
            const float b0 =
                (!CheckRowBounds || ep_row < ep_rows) ? __bfloat162float(bptr[ep_row]) : 0.0F;
            const float b8 = (!CheckRowBounds || ep_row + 8 < ep_rows)
                                 ? __bfloat162float(bptr[ep_row + 8])
                                 : 0.0F;
            v.x += b0;
            v.y += b0;
            v.z += b8;
            v.w += b8;
        }
        const unsigned lane   = threadIdx.x & 31U;
        const int rb          = out_row - static_cast<int>(lane >> 2);
        const int tb          = token - 2 * static_cast<int>(lane & 3U);
        const unsigned source = (lane & 3U) * 8U + (lane >> 3);
        const unsigned shift  = (lane & 4U) * 4U;
        const auto pack2      = [](float lo, float hi) {
            const __nv_bfloat162_raw bits = __floats2bfloat162_rn(lo, hi);
            return static_cast<unsigned>(bits.x) | (static_cast<unsigned>(bits.y) << 16);
        };
        const unsigned even = pack2(v.x, v.z);
        const unsigned odd  = pack2(v.y, v.w);
        const unsigned e0   = __shfl_sync(0xffffffffU, even, source);
        const unsigned e1   = __shfl_sync(0xffffffffU, even, source + 4);
        const unsigned o0   = __shfl_sync(0xffffffffU, odd, source);
        const unsigned o1   = __shfl_sync(0xffffffffU, odd, source + 4);
        const unsigned ev   = ((e0 >> shift) & 0xffffU) | (((e1 >> shift) & 0xffffU) << 16);
        const unsigned od   = ((o0 >> shift) & 0xffffU) | (((o1 >> shift) & 0xffffU) << 16);
        const int rr        = rb + 2 * static_cast<int>(lane & 7U);
        const int tt        = tb + 2 * static_cast<int>(lane >> 3);
        if ((!CheckRowBounds || rr + 1 < out_rows) && tt < tokens &&
            (!TokenWindow || tt >= first_token)) {
            if constexpr (Streaming) {
                asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(output.at(rr, tt)), "r"(ev)
                             : "memory");
            } else {
                common::store_vec(output.at(rr, tt), ev);
            }
        }
        if ((!CheckRowBounds || rr + 1 < out_rows) && tt + 1 < tokens &&
            (!TokenWindow || tt + 1 >= first_token)) {
            if constexpr (Streaming) {
                asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(output.at(rr, tt + 1)), "r"(od)
                             : "memory");
            } else {
                common::store_vec(output.at(rr, tt + 1), od);
            }
        }
    } else {
        // Vectorized 32-bit (2xBF16) warp-shuffle residual load + FP32 add + single BF16 round + store.
        const bool pair_ok = CheckRowBounds ? (((out_rows | output.ld | epilogue.ld) & 1) == 0)
                                            : (((output.ld | epilogue.ld) & 1) == 0);
        if (!pair_ok) {
            if (token < tokens && (!TokenWindow || token >= first_token)) {
                if (!CheckRowBounds || out_row < out_rows)
                    output.store(out_row, token, epilogue.apply(ep_row, token, v.x));
                if (!CheckRowBounds || out_row + 8 < out_rows)
                    output.store(out_row + 8, token, epilogue.apply(ep_row + 8, token, v.z));
            }
            if (token + 1 < tokens && (!TokenWindow || token + 1 >= first_token)) {
                if (!CheckRowBounds || out_row < out_rows)
                    output.store(out_row, token + 1, epilogue.apply(ep_row, token + 1, v.y));
                if (!CheckRowBounds || out_row + 8 < out_rows)
                    output.store(out_row + 8, token + 1,
                                 epilogue.apply(ep_row + 8, token + 1, v.w));
            }
            return;
        }
        if constexpr (Epilogue::kHasBias) {
            const __nv_bfloat16* bptr = epilogue.bias;
            asm volatile("" : "+l"(bptr)::"memory");
            const float b0 =
                (!CheckRowBounds || ep_row < ep_rows) ? __bfloat162float(bptr[ep_row]) : 0.0F;
            const float b8 = (!CheckRowBounds || ep_row + 8 < ep_rows)
                                 ? __bfloat162float(bptr[ep_row + 8])
                                 : 0.0F;
            v.x += b0;
            v.y += b0;
            v.z += b8;
            v.w += b8;
        }
        const unsigned lane   = threadIdx.x & 31U;
        const int rb_out      = out_row - static_cast<int>(lane >> 2);
        const int rb_ep       = ep_row - static_cast<int>(lane >> 2);
        const int tb          = token - 2 * static_cast<int>(lane & 3U);
        const unsigned source = (lane & 3U) * 8U + (lane >> 3);
        const bool hi_half    = (lane & 4U) != 0U;
        const int rr_out      = rb_out + 2 * static_cast<int>(lane & 7U);
        const int rr_ep       = rb_ep + 2 * static_cast<int>(lane & 7U);
        const int tt          = tb + 2 * static_cast<int>(lane >> 3);

        const auto pack2 = [](float lo, float hi) {
            const __nv_bfloat162_raw bits = __floats2bfloat162_rn(lo, hi);
            return static_cast<unsigned>(bits.x) | (static_cast<unsigned>(bits.y) << 16);
        };
        {
            const float ex0 = __shfl_sync(0xffffffffU, v.x, source);
            const float ex1 = __shfl_sync(0xffffffffU, v.x, source + 4);
            const float ez0 = __shfl_sync(0xffffffffU, v.z, source);
            const float ez1 = __shfl_sync(0xffffffffU, v.z, source + 4);
            const float e0  = hi_half ? ez0 : ex0;
            const float e1  = hi_half ? ez1 : ex1;
            if ((!CheckRowBounds || rr_out + 1 < out_rows) && tt < tokens &&
                (!TokenWindow || tt >= first_token)) {
                const std::uint32_t rbits = common::load_vec<std::uint32_t>(
                    epilogue.residual + static_cast<std::int64_t>(tt) * epilogue.ld + rr_ep);
                const float2 rf   = common::bf16x2_bits_to_float2(rbits);
                const unsigned ev = pack2(e0 + rf.x, e1 + rf.y);
                if constexpr (Streaming) {
                    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(output.at(rr_out, tt)), "r"(ev)
                                 : "memory");
                } else {
                    common::store_vec(output.at(rr_out, tt), ev);
                }
            }
        }
        {
            const float ox0 = __shfl_sync(0xffffffffU, v.y, source);
            const float ox1 = __shfl_sync(0xffffffffU, v.y, source + 4);
            const float oz0 = __shfl_sync(0xffffffffU, v.w, source);
            const float oz1 = __shfl_sync(0xffffffffU, v.w, source + 4);
            const float o0  = hi_half ? oz0 : ox0;
            const float o1  = hi_half ? oz1 : ox1;
            if ((!CheckRowBounds || rr_out + 1 < out_rows) && tt + 1 < tokens &&
                (!TokenWindow || tt + 1 >= first_token)) {
                const std::uint32_t rbits = common::load_vec<std::uint32_t>(
                    epilogue.residual + static_cast<std::int64_t>(tt + 1) * epilogue.ld + rr_ep);
                const float2 rf   = common::bf16x2_bits_to_float2(rbits);
                const unsigned od = pack2(o0 + rf.x, o1 + rf.y);
                if constexpr (Streaming) {
                    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(output.at(rr_out, tt + 1)),
                                 "r"(od)
                                 : "memory");
                } else {
                    common::store_vec(output.at(rr_out, tt + 1), od);
                }
            }
        }
    }
}

// Parallel-split uniform Split-K reduction for small output shapes (total_vecs <= 2048):
// blockDim = (32 vec8s, splits) spreads all splits across threads so all partial loads issue
// in parallel instead of serially on 1 SM.
template <class Epilogue>
__global__ void bf16_parallel_uniform_split_k_reduce_vec8(
    const float* partials, ContiguousBf16Output output, Epilogue epilogue,
    std::int32_t vec_rows, common::FastDivisorU31 vec_rows_div,
    std::int32_t tokens, std::int32_t splits) {
    const std::int64_t total_vecs = static_cast<std::int64_t>(vec_rows) * tokens;
    const std::int64_t idx        = static_cast<std::int64_t>(blockIdx.x) * 32LL + threadIdx.x;
    const int s                   = static_cast<int>(threadIdx.y);
    __shared__ float4 smem_a[16][32];
    __shared__ float4 smem_b[16][32];
    const std::int64_t stride_v4 = total_vecs * 2LL;
    const auto* p_v4             = reinterpret_cast<const float4*>(partials);
    const std::int64_t off       = static_cast<std::int64_t>(s) * stride_v4 + idx * 2LL;
    pdl::wait_for_dependencies();
    if (idx < total_vecs) {
        smem_a[s][threadIdx.x] = p_v4[off];
        smem_b[s][threadIdx.x] = p_v4[off + 1];
    }
    __syncthreads();
    if (s == 0 && idx < total_vecs) {
        float4 a = smem_a[0][threadIdx.x];
        float4 b = smem_b[0][threadIdx.x];
        for (int i = 1; i < splits; ++i) {
            const float4 sa = smem_a[i][threadIdx.x];
            const float4 sb = smem_b[i][threadIdx.x];
            a.x += sa.x; a.y += sa.y; a.z += sa.z; a.w += sa.w;
            b.x += sb.x; b.y += sb.y; b.z += sb.z; b.w += sb.w;
        }
        const int tok = static_cast<int>(vec_rows_div.divide(static_cast<std::uint32_t>(idx)));
        const int vr  = static_cast<int>(idx) - tok * vec_rows;
        const int r0  = vr << 3;
        apply_epilogue_vec8(epilogue, r0, tok, a, b);
        output.store_vector(r0, tok, pack_float4x2_to_bf16_vec8(a, b));
    }
    if (threadIdx.x == 0 && threadIdx.y == 0) { pdl::trigger_dependents(); }
}

template <int BM, int BN, class Output, class Epilogue>
inline void launch_bf16_split_k_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                       std::int32_t m, std::int32_t n, Output output,
                                       Epilogue epilogue, cudaStream_t stream) {
    if constexpr (kIsBf16SingleSegOutput<Output> && BM >= 8 && (BM % 8) == 0) {
        if (sched.split_k_mode == common::SplitKMode::Uniform) {
            constexpr int kRows = BM;
            const unsigned blocks_x = static_cast<unsigned>(m / kRows);
            const unsigned blocks_y = static_cast<unsigned>(n);
            const unsigned threads  = static_cast<unsigned>(std::clamp(kRows / 8, 32, 256));
            const pdl::LaunchConfig lcfg{dim3(blocks_x, blocks_y, 1), dim3(threads, 1, 1), 0,
                                         stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, uniform_split_k_reduce_single_seg<kRows, Epilogue>, partials, output.plan, m,
                n, sched.uniform_splits, epilogue));
        } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
            constexpr int kTileVecs = (BM >> 3) * BN;
            const unsigned chunks   = static_cast<unsigned>((kTileVecs + 127) / 128);
            const pdl::LaunchConfig lcfg{
                dim3(static_cast<unsigned>(sched.tail_tiles), chunks, 1), dim3(128, 1, 1), 0,
                stream};
            CUDA_CHECK(pdl::launch_dependent(
                lcfg, tail_wave_split_k_reduce_single_seg<BM, BN, Epilogue>, partials, sched,
                output.plan, n, epilogue));
        }
    } else {
        if constexpr (std::is_same_v<Output, ContiguousBf16Output>) {
            const std::int64_t total_vecs = static_cast<std::int64_t>(m >> 3) * n;
            if (sched.split_k_mode == common::SplitKMode::Uniform && sched.uniform_splits >= 2 &&
                sched.uniform_splits <= 16 && (m & 7) == 0 && (output.ld & 7) == 0 &&
                (reinterpret_cast<std::uintptr_t>(output.data) & 15U) == 0U && total_vecs > 0 &&
                total_vecs <= 2048) {
                const std::int32_t vec_rows = m >> 3;
                const unsigned blocks =
                    static_cast<unsigned>((total_vecs + 31LL) / 32LL);
                const pdl::LaunchConfig lcfg{
                    dim3(blocks, 1, 1),
                    dim3(32U, static_cast<unsigned>(sched.uniform_splits), 1U), 0, stream};
                CUDA_CHECK(pdl::launch_dependent(
                    lcfg, bf16_parallel_uniform_split_k_reduce_vec8<Epilogue>, partials, output,
                    epilogue, vec_rows,
                    common::FastDivisorU31::make(static_cast<std::uint32_t>(vec_rows)), n,
                    sched.uniform_splits));
                return;
            }
        }
        launch_split_k_reduce(sched, partials, m, n, BM, BN, output, epilogue, stream);
    }
}

template <class Fn>
inline void with_bf16_output_epilogue(const Bf16LaunchArgs& a, Fn&& fn) {
    if (a.is_split) {
        Bf16SingleSegOutput out{a.split};
        if (a.bias != nullptr) {
            fn(out, BiasEpilogue{a.bias});
        } else {
            fn(out, IdentityEpilogue{});
        }
        return;
    }
    ContiguousBf16Output out{a.out, a.m};
    if (a.bias != nullptr && a.residual != nullptr) {
        fn(out, BiasResidualEpilogue{a.bias, a.residual, a.residual_ld});
    } else if (a.bias != nullptr) {
        fn(out, BiasEpilogue{a.bias});
    } else if (a.residual != nullptr) {
        fn(out, ResidualEpilogue{a.residual, a.residual_ld});
    } else {
        fn(out, IdentityEpilogue{});
    }
}

} // namespace ninfer::ops::sm12x::bf16
