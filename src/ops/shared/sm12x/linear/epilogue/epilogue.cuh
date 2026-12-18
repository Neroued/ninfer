#include "cuda_bridge.h"
#pragma once

#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "shared/sm12x/linear/epilogue/output.cuh"

#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x {

struct IdentityEpilogue {
    static constexpr bool kHasBias     = false;
    static constexpr bool kHasResidual = false;

    __device__ __forceinline__ float apply(int, int, float v) const { return v; }
};

struct BiasEpilogue {
    static constexpr bool kHasBias     = true;
    static constexpr bool kHasResidual = false;
    const __nv_bfloat16* bias          = nullptr;

    __device__ __forceinline__ float apply(int row, int, float v) const {
        return v + __bfloat162float(bias[row]);
    }
};

struct ResidualEpilogue {
    static constexpr bool kHasBias     = false;
    static constexpr bool kHasResidual = true;
    const __nv_bfloat16* residual      = nullptr;
    std::int32_t ld                    = 0;

    __device__ __forceinline__ float apply(int row, int token, float v) const {
        return v + __bfloat162float(residual[static_cast<std::int64_t>(token) * ld + row]);
    }
};

struct BiasResidualEpilogue {
    static constexpr bool kHasBias     = true;
    static constexpr bool kHasResidual = true;
    const __nv_bfloat16* bias          = nullptr;
    const __nv_bfloat16* residual      = nullptr;
    std::int32_t ld                    = 0;

    __device__ __forceinline__ float apply(int row, int token, float v) const {
        return v + __bfloat162float(bias[row]) +
               __bfloat162float(residual[static_cast<std::int64_t>(token) * ld + row]);
    }
};

// SwiGLU scalar math in FP32 (matching reference_linear_swiglu_f64).
__device__ __forceinline__ float swiglu_scalar(float gate, float up, float clamp_limit) {
    if (clamp_limit > 0.0F) {
        gate = fminf(gate, clamp_limit);
        up   = fmaxf(-clamp_limit, fminf(up, clamp_limit));
    }
    const float silu = gate / (1.0F + __expf(-gate));
    return silu * up;
}

// Generic scalar row-finish helper for GEMV / SIMT.
template <class Output, class Epilogue, int Tokens>
__device__ __forceinline__ void finish_scalar_row(const Output& output, const Epilogue& epilogue,
                                                  int row, int token_begin,
                                                  const float (&values)[Tokens],
                                                  int active_tokens) {
    // A GEMV lane owns one row across all active tokens. Resolve the
    // destination once, keeping the parent row for bias and residual reads.
    const auto& dst = [&]() -> decltype(auto) {
        if constexpr (std::is_same_v<Output, SplitBf16Output>) {
            return output.bind_tile(row, 1).as_shifted();
        } else {
            return output;
        }
    }();
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (t < active_tokens) {
            const int gt = token_begin + t;
            dst.store(row, gt, epilogue.apply(row, gt, values[t]));
        }
    }
}

// Fast warp-shuffle 32-bit BF16 pair store for m16n8 MMA fragments (zero extra SMEM).
// Works for IdentityEpilogue & BiasEpilogue on ContiguousBf16Output when rows are full.
template <bool Streaming = false, bool TokenWindow = false, bool CheckRowBounds = false,
          class OutputT, class Epilogue>
__device__ __forceinline__ void
store_mma_fragment_warp_bf16(const OutputT& output, const Epilogue& epilogue,
                             int row, int token, float4 v, int rows, int tokens,
                             int first_token = 0) {
    if constexpr (!Epilogue::kHasResidual) {
        if constexpr (CheckRowBounds) {
            if (((rows | output.ld) & 1) != 0) {
                if (token < tokens && (!TokenWindow || token >= first_token)) {
                    if (row < rows) output.store(row, token, epilogue.apply(row, token, v.x));
                    if (row + 8 < rows)
                        output.store(row + 8, token, epilogue.apply(row + 8, token, v.z));
                }
                if (token + 1 < tokens && (!TokenWindow || token + 1 >= first_token)) {
                    if (row < rows)
                        output.store(row, token + 1, epilogue.apply(row, token + 1, v.y));
                    if (row + 8 < rows)
                        output.store(row + 8, token + 1, epilogue.apply(row + 8, token + 1, v.w));
                }
                return;
            }
        }
        if constexpr (Epilogue::kHasBias) {
            const float b0 =
                (!CheckRowBounds || row < rows) ? __bfloat162float(epilogue.bias[row]) : 0.0F;
            const float b8 = (!CheckRowBounds || row + 8 < rows)
                                 ? __bfloat162float(epilogue.bias[row + 8])
                                 : 0.0F;
            v.x += b0;
            v.y += b0;
            v.z += b8;
            v.w += b8;
        }
        const unsigned lane   = threadIdx.x & 31U;
        const int rb          = row - static_cast<int>(lane >> 2);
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
        if ((!CheckRowBounds || rr + 1 < rows) && tt < tokens &&
            (!TokenWindow || tt >= first_token)) {
            if constexpr (Streaming) {
                asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(output.at(rr, tt)), "r"(ev)
                             : "memory");
            } else {
                common::store_vec(output.at(rr, tt), ev);
            }
        }
        if ((!CheckRowBounds || rr + 1 < rows) && tt + 1 < tokens &&
            (!TokenWindow || tt + 1 >= first_token)) {
            if constexpr (Streaming) {
                asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(output.at(rr, tt + 1)), "r"(od)
                             : "memory");
            } else {
                common::store_vec(output.at(rr, tt + 1), od);
            }
        }
    } else {
        // Residual path: scalar FP32 add before single BF16 rounding.
        if (token < tokens && (!TokenWindow || token >= first_token)) {
            if (row < rows) output.store(row, token, epilogue.apply(row, token, v.x));
            if (row + 8 < rows) output.store(row + 8, token, epilogue.apply(row + 8, token, v.z));
        }
        if (token + 1 < tokens && (!TokenWindow || token + 1 >= first_token)) {
            if (row < rows) output.store(row, token + 1, epilogue.apply(row, token + 1, v.y));
            if (row + 8 < rows)
                output.store(row + 8, token + 1, epilogue.apply(row + 8, token + 1, v.w));
        }
    }
}

template <class Output>
__device__ __forceinline__ void linear_store_bf16_vector(const Output& output, int row, int token,
                                                         uint4 values) {
    if constexpr (requires { output.store_vector(row, token, values); }) {
        output.store_vector(row, token, values);
    } else if constexpr (std::is_same_v<Output, SplitBf16Output>) {
        const SplitTileBinding b = output.bind_tile(row, 8);
        if (b.vec8_ok) {
            b.as_shifted().store_vector(row, token, values);
        } else {
            const unsigned words[4]{values.x, values.y, values.z, values.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto bits = static_cast<unsigned short>(words[i >> 1] >> ((i & 1) * 16));
                *output.at(row + i, token) = __ushort_as_bfloat16(bits);
            }
        }
    } else {
        const unsigned words[4]{values.x, values.y, values.z, values.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto bits = static_cast<unsigned short>(words[i >> 1] >> ((i & 1) * 16));
            output.store(row + i, token, __bfloat162float(__ushort_as_bfloat16(bits)));
        }
    }
}

// Universal scalar fragment fallback (handles predicated rows, split outputs, or partials).
template <bool FullRows, bool FullTokens, bool TokenWindow = false, class Output, class Epilogue>
__device__ __forceinline__ void
store_mma_fragment_scalar(const Output& output, const Epilogue& epilogue, int row, int token,
                          float4 v, int rows, int tokens, int first_token = 0) {
    if ((FullTokens || token < tokens) && (!TokenWindow || token >= first_token)) {
        if (FullRows || row < rows) output.store(row, token, epilogue.apply(row, token, v.x));
        if (FullRows || row + 8 < rows)
            output.store(row + 8, token, epilogue.apply(row + 8, token, v.z));
    }
    if ((FullTokens || token + 1 < tokens) && (!TokenWindow || token + 1 >= first_token)) {
        if (FullRows || row < rows)
            output.store(row, token + 1, epilogue.apply(row, token + 1, v.y));
        if (FullRows || row + 8 < rows)
            output.store(row + 8, token + 1, epilogue.apply(row + 8, token + 1, v.w));
    }
}


// A split can fall inside a CTA or a warp. Resolve the 16-row interval
// uniformly before issuing any warp shuffle. Bias indexes stay in parent
// coordinates and only the destination address receives the row shift.
template <bool TokenWindow = false, bool FullRows = false, bool Streaming = false, class Output,
          class Epilogue>
__device__ __forceinline__ void
dispatch_store_mma_fragment(const Output& output, const Epilogue& epilogue, int row, int token,
                            float4 v, int rows, int tokens, int first_token = 0) {
    if constexpr (FullRows && (std::is_same_v<Output, ContiguousBf16Output> ||
                               std::is_same_v<Output, ShiftedContiguousBf16Output>) &&
                  !Epilogue::kHasResidual) {
        store_mma_fragment_warp_bf16<Streaming, TokenWindow>(output, epilogue, row, token, v, rows,
                                                             tokens, first_token);
    } else {
        if constexpr (std::is_same_v<Output, SplitBf16Output> && !Epilogue::kHasResidual) {
            const int base = row - static_cast<int>((threadIdx.x & 31U) >> 2);
            const auto binding = output.bind_tile(base, 16);
            if (binding.pair2_ok) {
                store_mma_fragment_warp_bf16<Streaming, TokenWindow>(
                    binding.as_shifted(), epilogue, row, token, v, rows, tokens, first_token);
                return;
            }
        }
        store_mma_fragment_scalar<FullRows, false, TokenWindow>(output, epilogue, row, token, v,
                                                                rows, tokens, first_token);
    }
}

// Explicit zero-SMEM CTA warp-store adapter for [kMmaRows][kMmaTokens][4] MMA/TMA schedules
// whose launchers enforce rows % kBlockRows == 0 (complete 16-row aligned tiles).
template <class BaseEpilogue, bool Streaming = false>
struct CtaWarpStoreAdapter : BaseEpilogue {
    __host__ __device__ explicit CtaWarpStoreAdapter(const BaseEpilogue& base) : BaseEpilogue(base) {}

    template <class Output>
    __device__ __forceinline__ void store_fragment(const Output& output, int row, int token,
                                                   float4 v, int rows, int tokens) const {
        dispatch_store_mma_fragment<false, true, Streaming>(
            output, static_cast<const BaseEpilogue&>(*this), row, token, v, rows, tokens, 0);
    }

    template <class Schedule, bool TokenWindow, class Output>
    __device__ __forceinline__ void
    finish_impl(const Output& output,
                float (&accum)[Schedule::kMmaRows][Schedule::kMmaTokens][4], int row_begin,
                int token_begin, int rows, int tokens, int first_token) const {
        static_assert(Schedule::kBlockRows % 16 == 0, "CtaWarpStoreAdapter requires 16-row tiles");
        constexpr int kProd = []() constexpr {
            if constexpr (requires { Schedule::kProducerThreads; }) {
                return Schedule::kProducerThreads;
            } else {
                return 0;
            }
        }();
        const int tid = static_cast<int>(threadIdx.x) - kProd;
        if (tid < 0) { return; }
        if (tid == 0) { pdl::trigger_dependents(); }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        constexpr int kWt = []() constexpr {
            if constexpr (requires { Schedule::kWarpGridTokens; }) {
                return Schedule::kWarpGridTokens;
            } else {
                return Schedule::kWarpsTokens;
            }
        }();
        const int wm = warp / kWt;
        const int wn = warp % kWt;
        if constexpr (std::is_same_v<Output, SplitBf16Output> && !BaseEpilogue::kHasResidual) {
            const SplitTileBinding binding = output.bind_tile(row_begin, Schedule::kBlockRows);
            if (binding.pair2_ok) {
                const ShiftedContiguousBf16Output fast_out = binding.as_shifted();
#pragma unroll
                for (int mi = 0; mi < Schedule::kMmaRows; ++mi) {
                    const int row = row_begin + wm * Schedule::kWarpRows + mi * 16 + (lane >> 2);
#pragma unroll
                    for (int ni = 0; ni < Schedule::kMmaTokens; ++ni) {
                        const int token =
                            token_begin + wn * Schedule::kWarpTokens + ni * 8 + 2 * (lane & 3);
                        const float* a = accum[mi][ni];
                        store_mma_fragment_warp_bf16<Streaming, TokenWindow>(
                            fast_out, static_cast<const BaseEpilogue&>(*this), row, token,
                            make_float4(a[0], a[1], a[2], a[3]), rows, tokens, first_token);
                    }
                }
                return;
            }
        }
#pragma unroll
        for (int mi = 0; mi < Schedule::kMmaRows; ++mi) {
            const int row = row_begin + wm * Schedule::kWarpRows + mi * 16 + (lane >> 2);
#pragma unroll
            for (int ni = 0; ni < Schedule::kMmaTokens; ++ni) {
                const int token =
                    token_begin + wn * Schedule::kWarpTokens + ni * 8 + 2 * (lane & 3);
                const float* a = accum[mi][ni];
                dispatch_store_mma_fragment<TokenWindow, true, Streaming>(
                    output, static_cast<const BaseEpilogue&>(*this), row, token,
                    make_float4(a[0], a[1], a[2], a[3]), rows, tokens, first_token);
            }
        }
    }

    template <class Schedule, bool Full, class Output>
    __device__ __forceinline__ void
    finish_tile(const Output& output, unsigned char*,
                float (&accum)[Schedule::kMmaRows][Schedule::kMmaTokens][4], int row_begin,
                int token_begin, int rows, int tokens) const {
        finish_impl<Schedule, false>(output, accum, row_begin, token_begin, rows, tokens, 0);
    }

    template <class Schedule, bool Full, class Output>
    __device__ __forceinline__ void
    finish_token_window(const Output& output, unsigned char*,
                        float (&accum)[Schedule::kMmaRows][Schedule::kMmaTokens][4], int row_begin,
                        int token_begin, int rows, int tokens, int first_token) const {
        finish_impl<Schedule, true>(output, accum, row_begin, token_begin, rows, tokens,
                                    first_token);
    }
};

template <class BaseEpilogue>
CtaWarpStoreAdapter(const BaseEpilogue&) -> CtaWarpStoreAdapter<BaseEpilogue, false>;

template <bool Streaming = false, class BaseEpilogue>
__host__ inline CtaWarpStoreAdapter<BaseEpilogue, Streaming>
make_cta_warp_store(const BaseEpilogue& ep) {
    return CtaWarpStoreAdapter<BaseEpilogue, Streaming>{ep};
}

// Fragment-only warp-store adapter (no finish_tile -> safe for warp-specialized kernels where
// the producer warp already exited before native_fp8_finish!). Requires rows % 16 == 0.
template <class BaseEpilogue, bool Streaming = false, bool CheckRowBounds = true>
struct WarpFragmentStoreAdapter : BaseEpilogue {
    __host__ __device__ explicit WarpFragmentStoreAdapter(const BaseEpilogue& base)
        : BaseEpilogue(base) {}

    template <class Output>
    __device__ __forceinline__ void store_fragment(const Output& output, int row, int token,
                                                   float4 v, int rows, int tokens) const {
        if constexpr (std::is_same_v<Output, SplitBf16Output>) {
            dispatch_store_mma_fragment<false, !CheckRowBounds, Streaming>(
                output, static_cast<const BaseEpilogue&>(*this), row, token, v, rows, tokens);
        } else if constexpr ((std::is_same_v<Output, ContiguousBf16Output> ||
                              std::is_same_v<Output, ShiftedContiguousBf16Output>) &&
                             !BaseEpilogue::kHasResidual) {
            store_mma_fragment_warp_bf16<Streaming, false, CheckRowBounds>(
                output, static_cast<const BaseEpilogue&>(*this), row, token, v, rows, tokens);
        } else {
            store_mma_fragment_scalar<false, false>(
                output, static_cast<const BaseEpilogue&>(*this), row, token, v, rows, tokens);
        }
    }
};

template <bool Streaming = false, bool CheckRowBounds = true, class BaseEpilogue>
__host__ inline WarpFragmentStoreAdapter<BaseEpilogue, Streaming, CheckRowBounds>
make_warp_fragment_store(const BaseEpilogue& ep) {
    return WarpFragmentStoreAdapter<BaseEpilogue, Streaming, CheckRowBounds>{ep};
}

// Collective SMEM-transposed 16-byte vectorized TMA epilogue.
// Reuses retired TMA SMEM staging area; adds bias / residual in FP32 before single BF16 round.
// Supports ContiguousBf16Output (full uint4 vector store) AND SplitBf16Output (auto-resolves
// single-segment tiles to the exact same uint4 vector store!).
template <int BR, int BT, int WR, int WT, int ProducerThreads, int TotalThreads,
          bool FullTokens, bool PredicatedRows, bool TokenWindow, bool Streaming = false,
          bool ConsumerSubset = false, class Output, class Epilogue>
__device__ __forceinline__ void
finish_mma_tile_vectorized(const Output& output, const Epilogue& epilogue, unsigned char* scratch,
                           float (&accum)[WR / 16][WT / 8][4], int row_begin, int token_begin,
                           int rows, int tokens, int first_token = 0) {
    constexpr int kPaddedRows = ((BR + 63) / 64) * 64;
    constexpr int kWarpsN     = BT / WT;
    constexpr int kMmaM       = WR / 16;
    constexpr int kMmaN       = WT / 8;

    auto* tile    = reinterpret_cast<__nv_bfloat16*>(scratch);
    const auto at = [&](int r, int t) -> __nv_bfloat16* {
        return tile + t * kPaddedRows + (r ^ ((t & 7) << 3));
    };

    if (static_cast<int>(threadIdx.x) >= ProducerThreads) {
        const int tid  = static_cast<int>(threadIdx.x) - ProducerThreads;
        if constexpr (!ConsumerSubset) {
            if (tid == 0) { pdl::trigger_dependents(); }
        }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int wm   = warp / kWarpsN;
        const int wn   = warp - wm * kWarpsN;
#pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int lr = wm * WR + mi * 16 + (lane >> 2);
            const int gr = row_begin + lr;
            float b0 = 0.0F, b8 = 0.0F;
            if constexpr (Epilogue::kHasBias) {
                if (!PredicatedRows || gr < rows) b0 = __bfloat162float(epilogue.bias[gr]);
                if (!PredicatedRows || gr + 8 < rows) b8 = __bfloat162float(epilogue.bias[gr + 8]);
            }
#pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int lt = wn * WT + ni * 8 + 2 * (lane & 3);
                const int gt = token_begin + lt;
                float v0     = accum[mi][ni][0] + b0;
                float v1     = accum[mi][ni][1] + b0;
                float v2     = accum[mi][ni][2] + b8;
                float v3     = accum[mi][ni][3] + b8;
                if constexpr (Epilogue::kHasResidual) {
                    if ((FullTokens || gt < tokens) && (!TokenWindow || gt >= first_token)) {
                        if (!PredicatedRows || gr < rows)
                            v0 += __bfloat162float(
                                epilogue.residual[static_cast<std::int64_t>(gt) * epilogue.ld + gr]);
                        if (!PredicatedRows || gr + 8 < rows)
                            v2 += __bfloat162float(
                                epilogue.residual[static_cast<std::int64_t>(gt) * epilogue.ld + gr + 8]);
                    }
                    if ((FullTokens || gt + 1 < tokens) && (!TokenWindow || gt + 1 >= first_token)) {
                        if (!PredicatedRows || gr < rows)
                            v1 += __bfloat162float(
                                epilogue.residual[static_cast<std::int64_t>(gt + 1) * epilogue.ld + gr]);
                        if (!PredicatedRows || gr + 8 < rows)
                            v3 += __bfloat162float(
                                epilogue.residual[static_cast<std::int64_t>(gt + 1) * epilogue.ld + gr + 8]);
                    }
                }
                *at(lr, lt)         = __float2bfloat16_rn(v0);
                *at(lr, lt + 1)     = __float2bfloat16_rn(v1);
                *at(lr + 8, lt)     = __float2bfloat16_rn(v2);
                *at(lr + 8, lt + 1) = __float2bfloat16_rn(v3);
            }
        }
    }
    if constexpr (ConsumerSubset) {
        asm volatile("bar.sync 1, %0;" ::"r"(TotalThreads) : "memory");
    } else {
        __syncthreads();
    }

    if constexpr (std::is_same_v<Output, ContiguousBf16Output>) {
        const bool vec_ok = (!PredicatedRows) || output.can_vector_store(row_begin, BR, rows);
        for (int vec = static_cast<int>(threadIdx.x); vec < BT * (BR / 8); vec += TotalThreads) {
            const int lt = vec / (BR / 8);
            const int lr = (vec - lt * (BR / 8)) * 8;
            const int gt = token_begin + lt;
            if ((FullTokens || gt < tokens) && (!TokenWindow || gt >= first_token)) {
                if (vec_ok) {
                    const auto v = common::load_vec<uint4>(at(lr, lt));
                    if constexpr (Streaming) {
                        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                                     : : "l"(output.at(row_begin + lr, gt)), "r"(v.x), "r"(v.y),
                                         "r"(v.z), "r"(v.w) : "memory");
                    } else {
                        output.store_vector(row_begin + lr, gt, v);
                    }
                } else {
                    const __nv_bfloat16* src = at(lr, lt);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (row_begin + lr + i < rows) {
                            *output.at(row_begin + lr + i, gt) = src[i];
                        }
                    }
                }
            }
        }
    } else if constexpr (std::is_same_v<Output, SplitBf16Output>) {
        ContiguousBf16Output fast_out{};
        int fast_row0 = 0;
        // A partial CTA can still contain only complete vectors in the
        // final segment. Bind just the live rows and skip the padded vectors.
        const int valid = PredicatedRows ? min(BR, rows - row_begin) : BR;
        const bool is_fast = (valid & 7) == 0 &&
                             output.try_resolve_contiguous(row_begin, valid, fast_out, fast_row0);
        for (int vec = static_cast<int>(threadIdx.x); vec < BT * (BR / 8); vec += TotalThreads) {
            const int lt = vec / (BR / 8);
            const int lr = (vec - lt * (BR / 8)) * 8;
            const int gt = token_begin + lt;
            if ((FullTokens || gt < tokens) && (!TokenWindow || gt >= first_token)) {
                if (is_fast) {
                    if (!PredicatedRows || lr < valid) {
                        fast_out.store_vector(fast_row0 + lr, gt, common::load_vec<uint4>(at(lr, lt)));
                    }
                } else {
                    const __nv_bfloat16* src = at(lr, lt);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (!PredicatedRows || row_begin + lr + i < rows) {
                            *output.at(row_begin + lr + i, gt) = src[i];
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Unified Split-K Reduce Kernels (Uniform + TailWave)
// ============================================================================
template <class Epilogue>
__device__ __forceinline__ void apply_epilogue_vec8(const Epilogue& epilogue, int r0, int tok,
                                                    float4& a, float4& b) {
    if constexpr (Epilogue::kHasBias) {
        const uint4 bv = common::load_vec<uint4>(epilogue.bias + r0);
        const float2 b0 = common::bf16x2_bits_to_float2(bv.x);
        const float2 b1 = common::bf16x2_bits_to_float2(bv.y);
        const float2 b2 = common::bf16x2_bits_to_float2(bv.z);
        const float2 b3 = common::bf16x2_bits_to_float2(bv.w);
        a.x += b0.x; a.y += b0.y; a.z += b1.x; a.w += b1.y;
        b.x += b2.x; b.y += b2.y; b.z += b3.x; b.w += b3.y;
    }
    if constexpr (Epilogue::kHasResidual) {
        const __nv_bfloat16* rptr = epilogue.residual + static_cast<std::int64_t>(tok) * epilogue.ld + r0;
        if ((epilogue.ld & 7) == 0) {
            const uint4 rv = common::load_vec<uint4>(rptr);
            const float2 r01 = common::bf16x2_bits_to_float2(rv.x);
            const float2 r23 = common::bf16x2_bits_to_float2(rv.y);
            const float2 r45 = common::bf16x2_bits_to_float2(rv.z);
            const float2 r67 = common::bf16x2_bits_to_float2(rv.w);
            a.x += r01.x; a.y += r01.y; a.z += r23.x; a.w += r23.y;
            b.x += r45.x; b.y += r45.y; b.z += r67.x; b.w += r67.y;
        } else {
            a.x += __bfloat162float(rptr[0]); a.y += __bfloat162float(rptr[1]);
            a.z += __bfloat162float(rptr[2]); a.w += __bfloat162float(rptr[3]);
            b.x += __bfloat162float(rptr[4]); b.y += __bfloat162float(rptr[5]);
            b.z += __bfloat162float(rptr[6]); b.w += __bfloat162float(rptr[7]);
        }
    }
}

__device__ __forceinline__ uint4 pack_float4x2_to_bf16_vec8(float4 a, float4 b) {
    uint4 out;
    auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out);
    o2[0] = __floats2bfloat162_rn(a.x, a.y);
    o2[1] = __floats2bfloat162_rn(a.z, a.w);
    o2[2] = __floats2bfloat162_rn(b.x, b.y);
    o2[3] = __floats2bfloat162_rn(b.z, b.w);
    return out;
}

template <int FixedSplits, class Output, class Epilogue>
__global__ void uniform_split_k_reduce_vec8_kernel(const float* partials,
                                                   Output output, Epilogue epilogue,
                                                   std::int32_t vec_rows,
                                                   common::FastDivisorU31 vec_rows_div,
                                                   std::int32_t tokens,
                                                   std::int32_t runtime_splits) {
    pdl::wait_for_dependencies();
    const std::int64_t total_vecs = static_cast<std::int64_t>(vec_rows) * tokens;
    const std::int64_t stride_v4  = total_vecs * 2LL;
    const auto* p_v4              = reinterpret_cast<const float4*>(partials);
    const int splits              = FixedSplits > 0 ? FixedSplits : runtime_splits;

    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t base = idx * 2LL;
        float4 a = p_v4[base];
        float4 b = p_v4[base + 1];
        if constexpr (FixedSplits > 0) {
#pragma unroll
            for (int s = 1; s < FixedSplits; ++s) {
                const float4 sa = p_v4[static_cast<std::int64_t>(s) * stride_v4 + base];
                const float4 sb = p_v4[static_cast<std::int64_t>(s) * stride_v4 + base + 1];
                a.x += sa.x; a.y += sa.y; a.z += sa.z; a.w += sa.w;
                b.x += sb.x; b.y += sb.y; b.z += sb.z; b.w += sb.w;
            }
        } else {
            for (int s = 1; s < splits; ++s) {
                const float4 sa = p_v4[static_cast<std::int64_t>(s) * stride_v4 + base];
                const float4 sb = p_v4[static_cast<std::int64_t>(s) * stride_v4 + base + 1];
                a.x += sa.x; a.y += sa.y; a.z += sa.z; a.w += sa.w;
                b.x += sb.x; b.y += sb.y; b.z += sb.z; b.w += sb.w;
            }
        }
        const int tok = static_cast<int>(vec_rows_div.divide(static_cast<std::uint32_t>(idx)));
        const int vr  = static_cast<int>(idx) - tok * vec_rows;
        const int r0  = vr << 3;
        apply_epilogue_vec8(epilogue, r0, tok, a, b);
        linear_store_bf16_vector(output, r0, tok, pack_float4x2_to_bf16_vec8(a, b));
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <int FixedSplits, class Output, class Epilogue>
__global__ void uniform_split_k_reduce_kernel(const float* partials, Output output,
                                              Epilogue epilogue, std::int32_t rows,
                                              common::FastDivisorU31 rows_div, std::int32_t tokens,
                                              std::int32_t runtime_splits) {
    pdl::wait_for_dependencies();
    const std::int64_t elems = static_cast<std::int64_t>(rows) * tokens;
    const int splits         = FixedSplits > 0 ? FixedSplits : runtime_splits;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < elems; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        float sum = partials[idx];
        if constexpr (FixedSplits > 0) {
#pragma unroll
            for (int s = 1; s < FixedSplits; ++s) { sum += partials[s * elems + idx]; }
        } else {
            for (int s = 1; s < splits; ++s) { sum += partials[s * elems + idx]; }
        }
        const int token = (idx <= 0x7fffffffLL)
                              ? static_cast<int>(rows_div.divide(static_cast<std::uint32_t>(idx)))
                              : static_cast<int>(idx / rows);
        const int row = static_cast<int>(idx - static_cast<std::int64_t>(token) * rows);
        output.store(row, token, epilogue.apply(row, token, sum));
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <class Output, class Epilogue>
__global__ void tail_wave_split_k_reduce_vec8_kernel(
    const float* tail_partials, RuntimeTileSchedule sched, std::int32_t bm,
    std::int32_t bn, std::int32_t rows, std::int32_t tokens, Output output,
    Epilogue epilogue) {
    pdl::wait_for_dependencies();
    const int tail_idx = static_cast<int>(blockIdx.x);
    if (tail_idx >= sched.tail_tiles) { return; }
    int tile_m = 0, tile_n = 0;
    decode_raster_coords(sched, sched.full_tiles + tail_idx, tile_m, tile_n);
    const int row0       = tile_m * bm;
    const int token0     = tile_n * bn;
    const int first_slot = tail_wave_first_slot_for_tile(sched, tail_idx);
    const int parts      = tail_wave_parts_for_tile(sched, tail_idx);
    const int vec_bm     = bm >> 3;
    const int tile_vecs  = vec_bm * bn;
    const std::int64_t tile_v4 = static_cast<std::int64_t>(tile_vecs) * 2LL;
    const auto* p_v4     = reinterpret_cast<const float4*>(tail_partials);

    const int vec_idx = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                        static_cast<int>(threadIdx.x);
    if (vec_idx < tile_vecs) {
        const int lt = vec_idx / vec_bm;
        const int vr = vec_idx - lt * vec_bm;
        const int gr = row0 + (vr << 3);
        const int gt = token0 + lt;
        if (gr + 8 <= rows && gt < tokens) {
            const std::int64_t local_v4 = static_cast<std::int64_t>(vec_idx) * 2LL;
            float4 a = p_v4[static_cast<std::int64_t>(first_slot) * tile_v4 + local_v4];
            float4 b = p_v4[static_cast<std::int64_t>(first_slot) * tile_v4 + local_v4 + 1];
            for (int p = 1; p < parts; ++p) {
                const std::int64_t off =
                    static_cast<std::int64_t>(first_slot + p) * tile_v4 + local_v4;
                const float4 sa = p_v4[off];
                const float4 sb = p_v4[off + 1];
                a.x += sa.x; a.y += sa.y; a.z += sa.z; a.w += sa.w;
                b.x += sb.x; b.y += sb.y; b.z += sb.z; b.w += sb.w;
            }
            apply_epilogue_vec8(epilogue, gr, gt, a, b);
            linear_store_bf16_vector(output, gr, gt, pack_float4x2_to_bf16_vec8(a, b));
        }
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <class Output, class Epilogue>
__global__ void tail_wave_split_k_reduce_kernel(const float* tail_partials,
                                                RuntimeTileSchedule sched, std::int32_t bm,
                                                std::int32_t bn, std::int32_t rows,
                                                std::int32_t tokens, Output output,
                                                Epilogue epilogue) {
    pdl::wait_for_dependencies();
    const int tail_idx = static_cast<int>(blockIdx.x);
    if (tail_idx >= sched.tail_tiles) { return; }
    int tile_m = 0, tile_n = 0;
    decode_raster_coords(sched, sched.full_tiles + tail_idx, tile_m, tile_n);
    const int row0       = tile_m * bm;
    const int token0     = tile_n * bn;
    const int first_slot = tail_wave_first_slot_for_tile(sched, tail_idx);
    const int parts      = tail_wave_parts_for_tile(sched, tail_idx);
    const std::int64_t tile_elems = static_cast<std::int64_t>(bm) * bn;

    const int elem = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x);
    if (elem < bm * bn) {
        const int lt = elem / bm;
        const int lr = elem - lt * bm;
        const int gr = row0 + lr;
        const int gt = token0 + lt;
        if (gr < rows && gt < tokens) {
            float sum = 0.0F;
            for (int p = 0; p < parts; ++p) {
                sum += tail_partials[static_cast<std::int64_t>(first_slot + p) * tile_elems + elem];
            }
            output.store(gr, gt, epilogue.apply(gr, gt, sum));
        }
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <class Output, class Epilogue>
inline void launch_split_k_reduce(const RuntimeTileSchedule& sched, const float* partials,
                                  std::int32_t m, std::int32_t n, std::int32_t bm,
                                  std::int32_t bn, Output output, Epilogue epilogue,
                                  cudaStream_t stream) {
    constexpr bool vector_output = std::is_same_v<Output, ContiguousBf16Output> ||
                                   std::is_same_v<Output, SplitBf16Output>;
    // Split destinations resolve alignment independently for each 8-row
    // vector. Only the FP32 partial rows must be aligned across the parent.
    const bool can_vec8 = (m & 7) == 0;
    if (sched.split_k_mode == common::SplitKMode::Uniform) {
        if constexpr (vector_output) {
            if (can_vec8 &&
                static_cast<std::int64_t>(m >> 3) * n <= 0x7fffffffLL) {
                const std::int32_t vec_rows   = m >> 3;
                const std::int64_t total_vecs = static_cast<std::int64_t>(vec_rows) * n;
                const auto vr_div = common::FastDivisorU31::make(static_cast<std::uint32_t>(vec_rows));
                const unsigned blocks =
                    static_cast<unsigned>(std::min<std::int64_t>((total_vecs + 255) / 256, 65535));
                const pdl::LaunchConfig lcfg{dim3(blocks), dim3(256), 0, stream};
                auto run_v8 = [&]<int Fixed>() {
                    CUDA_CHECK(pdl::launch_dependent(
                        lcfg, uniform_split_k_reduce_vec8_kernel<Fixed, Output, Epilogue>, partials, output,
                        epilogue, vec_rows, vr_div, n, sched.uniform_splits));
                };
                switch (sched.uniform_splits) {
                case 2: run_v8.template operator()<2>(); return;
                case 3: run_v8.template operator()<3>(); return;
                case 4: run_v8.template operator()<4>(); return;
                case 5: run_v8.template operator()<5>(); return;
                case 6: run_v8.template operator()<6>(); return;
                case 8: run_v8.template operator()<8>(); return;
                default: run_v8.template operator()<0>(); return;
                }
            }
        }
        const std::int64_t elems = static_cast<std::int64_t>(m) * n;
        const auto rows_div      = common::FastDivisorU31::make(static_cast<std::uint32_t>(m));
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((elems + 255) / 256, 65535));
        const pdl::LaunchConfig lcfg{dim3(blocks), dim3(256), 0, stream};
        auto run_s = [&]<int Fixed>() {
            CUDA_CHECK(pdl::launch_dependent(lcfg, uniform_split_k_reduce_kernel<Fixed, Output, Epilogue>, partials, output, epilogue, m, rows_div, n,
                                             sched.uniform_splits));
        };
        switch (sched.uniform_splits) {
        case 2: run_s.template operator()<2>(); break;
        case 3: run_s.template operator()<3>(); break;
        case 4: run_s.template operator()<4>(); break;
        case 5: run_s.template operator()<5>(); break;
        case 6: run_s.template operator()<6>(); break;
        case 8: run_s.template operator()<8>(); break;
        default: run_s.template operator()<0>(); break;
        }
    } else if (sched.split_k_mode == common::SplitKMode::TailWave) {
        if constexpr (vector_output) {
            if (((bm & 7) == 0) && can_vec8) {
                const int tile_vecs = (bm >> 3) * bn;
                const int chunks    = (tile_vecs + 127) / 128;
                const pdl::LaunchConfig lcfg{
                    dim3(static_cast<unsigned>(sched.tail_tiles), static_cast<unsigned>(chunks)),
                    dim3(128), 0, stream};
                CUDA_CHECK(pdl::launch_dependent(lcfg, tail_wave_split_k_reduce_vec8_kernel<Output, Epilogue>, partials, sched, bm, bn, m, n, output,
                                                 epilogue));
                return;
            }
        }
        const int chunks = (bm * bn + 255) / 256;
        const pdl::LaunchConfig lcfg{
            dim3(static_cast<unsigned>(sched.tail_tiles), static_cast<unsigned>(chunks)),
            dim3(256), 0, stream};
        CUDA_CHECK(pdl::launch_dependent(lcfg, tail_wave_split_k_reduce_kernel<Output, Epilogue>,
                                         partials, sched, bm, bn, m, n, output, epilogue));
    }
}

} // namespace ninfer::ops::sm12x
