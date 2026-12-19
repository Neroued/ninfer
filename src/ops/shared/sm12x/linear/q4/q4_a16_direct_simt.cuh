#include "cuda_bridge.h"
#pragma once

#include "common/numeric/math.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "shared/sm12x/linear/q4/q4_operands.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninfer::ops::sm12x::q4 {

template <int RowsPerCta, int TokensPerCta, int KWarps, int MinBlocksPerSm>
struct Q4DirectSimtSchedule {
    static constexpr int kBlockRows      = RowsPerCta;
    static constexpr int kBlockTokens    = TokensPerCta;
    static constexpr int kKWarps         = KWarps;
    static constexpr int kThreads        = KWarps * 32;
    static constexpr int kBlockK         = KWarps * 256;
    static constexpr int kMinBlocksPerSm = MinBlocksPerSm;
    static_assert(RowsPerCta >= 1 && RowsPerCta <= 4);
    static_assert(TokensPerCta >= 1 && TokensPerCta <= 8);
    static_assert(KWarps >= 1 && KWarps <= 8);
};

template <class S, bool FullRows, bool FullTokens, bool FullK, class Output, class Epilogue,
          bool Paired = false>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void q4_a16_direct_simt_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const __grid_constant__ Output output,
    const __grid_constant__ Epilogue epilogue, int rows, int k, int tokens, int padded_k,
    int token_begin) {
    constexpr int kOutR = Paired ? (S::kBlockRows == 1 ? 1 : S::kBlockRows / 2) : S::kBlockRows;
    constexpr int R     = Paired ? (kOutR * 2) : S::kBlockRows;
    constexpr int T     = S::kBlockTokens;
    constexpr int W     = S::kKWarps;
    constexpr int BK    = S::kBlockK;

    __shared__ float partial[R][W][T];

    const int warp           = static_cast<int>(threadIdx.x) >> 5;
    const int lane           = static_cast<int>(threadIdx.x) & 31;
    const int lane_in_group  = lane & 7;
    const int out_rows       = Paired ? (rows >> 1) : rows;
    const int row0           = static_cast<int>(blockIdx.x) * kOutR;
    const int token0         = static_cast<int>(blockIdx.y) * T;
    const int active_tokens  = FullTokens ? T : min(T, tokens - token0);
    const int groups_per_row = padded_k >> 6;
    const int iters          = (k + BK - 1) / BK;

    const auto row_gbase = [&](int r) -> std::int64_t {
        int rr = 0;
        if constexpr (Paired) {
            const int lr     = (r < kOutR) ? r : (r - kOutR);
            const int branch = (r < kOutR) ? 0 : out_rows;
            rr               = (FullRows || row0 + lr < out_rows) ? (branch + row0 + lr) : 0;
        } else {
            rr = (FullRows || row0 + r < rows) ? (row0 + r) : 0;
        }
        return static_cast<std::int64_t>(rr) * groups_per_row;
    };

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) { acc[r][t] = 0.0F; }
    }

    auto load_row_scale = [&](int r, int g_off, bool active) -> float {
        std::uint32_t sbits = 0;
        if (lane_in_group == 0 && active) {
            sbits = common::load_vec<std::uint16_t>(scales + (row_gbase(r) + g_off) * 2);
        }
        sbits = __shfl_sync(common::kFullWarpMask, sbits, lane & ~7);
        return __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbits)));
    };

    if constexpr (!FullTokens && T == 2 && FullK) {
        if (active_tokens == 1) {
#pragma unroll 1
            for (int iter = 0; iter < iters; ++iter) {
                const int kk    = iter * BK + warp * 256 + lane * 8;
                const int g_off = kk >> 6;
                const uint4 v = common::load_vec<uint4>(
                    x + static_cast<std::int64_t>(token0) * k + kk);
                const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                const float2 p3 = common::bf16x2_bits_to_float2(v.w);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float sc = load_row_scale(r, g_off, true);
                    const std::uint32_t packed = common::load_vec<std::uint32_t>(
                        codes +
                        (row_gbase(r) + g_off) * common::Q4RowSplitStorage::kCodeBytesPerGroup +
                        lane_in_group * 4);
                    float w[8];
                    common::Q4SimtDecodeAtom::decode_eight_unscaled(packed, w);
                    float d = w[0] * p0.x;
                    d       = fmaf(w[1], p0.y, d);
                    d       = fmaf(w[2], p1.x, d);
                    d       = fmaf(w[3], p1.y, d);
                    d       = fmaf(w[4], p2.x, d);
                    d       = fmaf(w[5], p2.y, d);
                    d       = fmaf(w[6], p3.x, d);
                    d       = fmaf(w[7], p3.y, d);
                    acc[r][0] = fmaf(d, sc, acc[r][0]);
                }
            }
        } else {
#pragma unroll 1
            for (int iter = 0; iter < iters; ++iter) {
                const int kk    = iter * BK + warp * 256 + lane * 8;
                const int g_off = kk >> 6;
                float xf[2][8];
#pragma unroll
                for (int t = 0; t < 2; ++t) {
                    const uint4 v = common::load_vec<uint4>(
                        x + static_cast<std::int64_t>(token0 + t) * k + kk);
                    const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                    const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                    const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                    const float2 p3 = common::bf16x2_bits_to_float2(v.w);
                    xf[t][0] = p0.x;
                    xf[t][1] = p0.y;
                    xf[t][2] = p1.x;
                    xf[t][3] = p1.y;
                    xf[t][4] = p2.x;
                    xf[t][5] = p2.y;
                    xf[t][6] = p3.x;
                    xf[t][7] = p3.y;
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float sc = load_row_scale(r, g_off, true);
                    const std::uint32_t packed = common::load_vec<std::uint32_t>(
                        codes +
                        (row_gbase(r) + g_off) * common::Q4RowSplitStorage::kCodeBytesPerGroup +
                        lane_in_group * 4);
                    float w[8];
                    common::Q4SimtDecodeAtom::decode_eight_unscaled(packed, w);
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        float d = w[0] * xf[t][0];
                        d       = fmaf(w[1], xf[t][1], d);
                        d       = fmaf(w[2], xf[t][2], d);
                        d       = fmaf(w[3], xf[t][3], d);
                        d       = fmaf(w[4], xf[t][4], d);
                        d       = fmaf(w[5], xf[t][5], d);
                        d       = fmaf(w[6], xf[t][6], d);
                        d       = fmaf(w[7], xf[t][7], d);
                        acc[r][t] = fmaf(d, sc, acc[r][t]);
                    }
                }
            }
        }
    } else {
#pragma unroll 1
        for (int iter = 0; iter < iters; ++iter) {
            const int kk      = iter * BK + warp * 256 + lane * 8;
            const bool active = FullK || (kk + 8 <= k);
            const int g_off   = kk >> 6;

            if constexpr (FullK && T <= 4) {
                float xf[T][8];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (FullTokens || t < active_tokens) {
                        const uint4 v = common::load_vec<uint4>(
                            x + static_cast<std::int64_t>(token0 + t) * k + kk);
                        const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                        const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                        const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                        const float2 p3 = common::bf16x2_bits_to_float2(v.w);
                        xf[t][0] = p0.x;
                        xf[t][1] = p0.y;
                        xf[t][2] = p1.x;
                        xf[t][3] = p1.y;
                        xf[t][4] = p2.x;
                        xf[t][5] = p2.y;
                        xf[t][6] = p3.x;
                        xf[t][7] = p3.y;
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float sc = load_row_scale(r, g_off, true);
                    const std::uint32_t packed = common::load_vec<std::uint32_t>(
                        codes +
                        (row_gbase(r) + g_off) * common::Q4RowSplitStorage::kCodeBytesPerGroup +
                        lane_in_group * 4);
                    float w[8];
                    common::Q4SimtDecodeAtom::decode_eight_unscaled(packed, w);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        if (FullTokens || t < active_tokens) {
                            float d = w[0] * xf[t][0];
                            d       = fmaf(w[1], xf[t][1], d);
                            d       = fmaf(w[2], xf[t][2], d);
                            d       = fmaf(w[3], xf[t][3], d);
                            d       = fmaf(w[4], xf[t][4], d);
                            d       = fmaf(w[5], xf[t][5], d);
                            d       = fmaf(w[6], xf[t][6], d);
                            d       = fmaf(w[7], xf[t][7], d);
                            acc[r][t] = fmaf(d, sc, acc[r][t]);
                        }
                    }
                }
            } else {
                // Warp-convergent scale broadcast across all 8 lanes in each 64-element group.
                float sc[R];
#pragma unroll
                for (int r = 0; r < R; ++r) { sc[r] = load_row_scale(r, g_off, active); }

                if (active) {
                    if constexpr (T <= 4) {
                        float xf[T][8];
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            if (FullTokens || t < active_tokens) {
                                const uint4 v = common::load_vec<uint4>(
                                    x + static_cast<std::int64_t>(token0 + t) * k + kk);
                                const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                                const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                                const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                                const float2 p3 = common::bf16x2_bits_to_float2(v.w);
                                xf[t][0] = p0.x;
                                xf[t][1] = p0.y;
                                xf[t][2] = p1.x;
                                xf[t][3] = p1.y;
                                xf[t][4] = p2.x;
                                xf[t][5] = p2.y;
                                xf[t][6] = p3.x;
                                xf[t][7] = p3.y;
                            }
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const std::uint32_t packed = common::load_vec<std::uint32_t>(
                                codes +
                                (row_gbase(r) + g_off) *
                                    common::Q4RowSplitStorage::kCodeBytesPerGroup +
                                lane_in_group * 4);
                            float w[8];
                            common::Q4SimtDecodeAtom::decode_eight_unscaled(packed, w);
#pragma unroll
                            for (int t = 0; t < T; ++t) {
                                if (FullTokens || t < active_tokens) {
                                    float d = w[0] * xf[t][0];
                                    d       = fmaf(w[1], xf[t][1], d);
                                    d       = fmaf(w[2], xf[t][2], d);
                                    d       = fmaf(w[3], xf[t][3], d);
                                    d       = fmaf(w[4], xf[t][4], d);
                                    d       = fmaf(w[5], xf[t][5], d);
                                    d       = fmaf(w[6], xf[t][6], d);
                                    d       = fmaf(w[7], xf[t][7], d);
                                    acc[r][t] = fmaf(d, sc[r], acc[r][t]);
                                }
                            }
                        }
                    } else {
                        float w[R][8];
#pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const std::uint32_t packed = common::load_vec<std::uint32_t>(
                                codes +
                                (row_gbase(r) + g_off) *
                                    common::Q4RowSplitStorage::kCodeBytesPerGroup +
                                lane_in_group * 4);
                            common::Q4SimtDecodeAtom::decode_eight_unscaled(packed, w[r]);
                        }
#pragma unroll
                        for (int t = 0; t < T; ++t) {
                            if (FullTokens || t < active_tokens) {
                                const uint4 v = common::load_vec<uint4>(
                                    x + static_cast<std::int64_t>(token0 + t) * k + kk);
                                const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                                const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                                const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                                const float2 p3 = common::bf16x2_bits_to_float2(v.w);
#pragma unroll
                                for (int r = 0; r < R; ++r) {
                                    float d = w[r][0] * p0.x;
                                    d       = fmaf(w[r][1], p0.y, d);
                                    d       = fmaf(w[r][2], p1.x, d);
                                    d       = fmaf(w[r][3], p1.y, d);
                                    d       = fmaf(w[r][4], p2.x, d);
                                    d       = fmaf(w[r][5], p2.y, d);
                                    d       = fmaf(w[r][6], p3.x, d);
                                    d       = fmaf(w[r][7], p3.y, d);
                                    acc[r][t] = fmaf(d, sc[r], acc[r][t]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float sum = common::warp_reduce_sum(acc[r][t]);
            if (lane == 0) { partial[r][warp][t] = sum; }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    if (warp == 0) {
        const auto output_tile = q4_bind_output(output, row0);
        for (int idx = lane; idx < kOutR * T; idx += 32) {
            const int r = idx / T;
            const int t = idx - r * T;
            if ((FullRows || row0 + r < out_rows) && (FullTokens || t < active_tokens)) {
                const int global_row = row0 + r;
                const int global_tok = token_begin + token0 + t;
                if constexpr (Paired) {
                    float gate_sum = partial[r][0][t];
                    float up_sum   = partial[r + kOutR][0][t];
#pragma unroll
                    for (int w_idx = 1; w_idx < W; ++w_idx) {
                        gate_sum += partial[r][w_idx][t];
                        up_sum += partial[r + kOutR][w_idx][t];
                    }
                    output_tile.store(global_row, global_tok,
                                      epilogue.apply_pair(global_row, global_tok, gate_sum, up_sum));
                } else {
                    float sum = partial[r][0][t];
#pragma unroll
                    for (int w_idx = 1; w_idx < W; ++w_idx) { sum += partial[r][w_idx][t]; }
                    output_tile.store(global_row, global_tok,
                                      epilogue.apply(global_row, global_tok, sum));
                }
            }
        }
    }
}

template <class Schedule, bool Paired = false, class Output, class Epilogue>
void launch_q4_direct_simt(const Q4LinearOperands& operands, Output output, Epilogue epilogue,
                           cudaStream_t stream) {
    constexpr int kOutR =
        Paired ? (Schedule::kBlockRows == 1 ? 1 : Schedule::kBlockRows / 2) : Schedule::kBlockRows;
    const int out_rows = Paired ? (operands.rows / 2) : operands.rows;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        const bool full = (out_rows % kOutR) == 0 && (operands.tokens % Schedule::kBlockTokens) == 0 &&
                          (operands.k % Schedule::kBlockK) == 0;
        if (full) {
            (void)sm12x::maybe_capture_occ(
                q4_a16_direct_simt_kernel<Schedule, true, true, true, Output, Epilogue, Paired>,
                Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(
                q4_a16_direct_simt_kernel<Schedule, false, false, false, Output, Epilogue, Paired>,
                Schedule::kThreads, 0);
        }
        return;
    }
    validate_q4_operands(operands);
    common::for_each_token_slice(
        operands.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
            const dim3 grid(common::div_up(out_rows, kOutR),
                            common::div_up(count, Schedule::kBlockTokens));
            const dim3 block(Schedule::kThreads);
            const auto* x_slice  = operands.x + static_cast<std::int64_t>(offset) * operands.k;
            const bool full_rows = (out_rows % kOutR) == 0;
            const bool full_toks = (count % Schedule::kBlockTokens) == 0;
            const bool full_k    = (operands.k % Schedule::kBlockK) == 0;
            if (full_rows && full_toks && full_k) {
                q4_a16_direct_simt_kernel<Schedule, true, true, true, Output, Epilogue, Paired>
                    <<<grid, block, 0, stream>>>(x_slice, operands.codes, operands.scales, output,
                                                 epilogue, operands.rows, operands.k, count,
                                                 operands.padded_k, offset);
            } else if constexpr (Schedule::kBlockTokens > 1) {
                if (full_rows && full_k) {
                    q4_a16_direct_simt_kernel<Schedule, true, false, true, Output, Epilogue, Paired>
                        <<<grid, block, 0, stream>>>(x_slice, operands.codes, operands.scales,
                                                     output, epilogue, operands.rows, operands.k,
                                                     count, operands.padded_k, offset);
                } else {
                    q4_a16_direct_simt_kernel<Schedule, false, false, false, Output, Epilogue,
                                              Paired>
                        <<<grid, block, 0, stream>>>(x_slice, operands.codes, operands.scales,
                                                     output, epilogue, operands.rows, operands.k,
                                                     count, operands.padded_k, offset);
                }
            } else {
                q4_a16_direct_simt_kernel<Schedule, false, false, false, Output, Epilogue, Paired>
                    <<<grid, block, 0, stream>>>(x_slice, operands.codes, operands.scales, output,
                                                 epilogue, operands.rows, operands.k, count,
                                                 operands.padded_k, offset);
            }
            CUDA_CHECK(cudaGetLastError());
        });
}

} // namespace ninfer::ops::sm12x::q4
