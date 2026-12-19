#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "cuda_bridge.h"
#pragma once

#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/linear/epilogue/single_seg_split.cuh"
#include "shared/sm12x/linear/q6/q6_operands.cuh"
#include "common/numeric/math.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::q6 {

template <int RowsPerCta, int TokensPerCta, int KWarps, int MinBlocksPerSm>
struct Q6DirectSimtSchedule {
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
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void q6_a16_direct_simt_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    const __grid_constant__ Output output, Epilogue epilogue, int rows, int k, int tokens,
    int padded_k, int token_begin) {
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

    std::int64_t row_group_base[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        int rr = 0;
        if constexpr (Paired) {
            const int lr     = (r < kOutR) ? r : (r - kOutR);
            const int branch = (r < kOutR) ? 0 : out_rows;
            rr               = (FullRows || row0 + lr < out_rows) ? (branch + row0 + lr) : 0;
        } else {
            rr = (FullRows || row0 + r < rows) ? (row0 + r) : 0;
        }
        row_group_base[r] = static_cast<std::int64_t>(rr) * groups_per_row;
    }

    auto load_decode = [&](std::int64_t group_index, float (&w)[8]) {
        const std::uint32_t packed = common::load_vec<std::uint32_t>(
            codes + group_index * common::Q6RowSplitStorage::kCodeBytesPerGroup +
            lane_in_group * 4);
        const std::uint16_t high_bits = common::load_vec<std::uint16_t>(
            high + group_index * common::Q6RowSplitStorage::kHighBytesPerGroup +
            lane_in_group * 2);
        common::Q6SimtDecodeAtom::decode_eight_unscaled(packed, high_bits, w);
    };

    if constexpr (T >= 2 && T <= 4 && !FullTokens) {
        auto run_fixed = [&]<int FT>() {
            float acc_f[R][FT];
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int t = 0; t < FT; ++t) { acc_f[r][t] = 0.0F; }
            }
#pragma unroll 1
            for (int iter = 0; iter < iters; ++iter) {
                const int kk    = iter * BK + warp * 256 + lane * 8;
                const int g_off = kk >> 6;
                float sc[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    std::uint32_t sbits = 0;
                    if (lane_in_group == 0) {
                        sbits = common::load_vec<std::uint16_t>(
                            scales + (row_group_base[r] + g_off) * 2);
                    }
                    sbits = __shfl_sync(common::kFullWarpMask, sbits, lane & ~7);
                    sc[r] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbits)));
                }
                float xf[FT][8];
#pragma unroll
                for (int t = 0; t < FT; ++t) {
                    const uint4 v = common::load_vec<uint4>(
                        x + static_cast<std::int64_t>(token0 + t) * k + kk);
                    const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                    const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                    const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                    const float2 p3 = common::bf16x2_bits_to_float2(v.w);
                    xf[t][0] = p0.x; xf[t][1] = p0.y;
                    xf[t][2] = p1.x; xf[t][3] = p1.y;
                    xf[t][4] = p2.x; xf[t][5] = p2.y;
                    xf[t][6] = p3.x; xf[t][7] = p3.y;
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float w[8];
                    load_decode(row_group_base[r] + g_off, w);
#pragma unroll
                    for (int t = 0; t < FT; ++t) {
                        float d = w[0] * xf[t][0];
                        d       = fmaf(w[1], xf[t][1], d);
                        d       = fmaf(w[2], xf[t][2], d);
                        d       = fmaf(w[3], xf[t][3], d);
                        d       = fmaf(w[4], xf[t][4], d);
                        d       = fmaf(w[5], xf[t][5], d);
                        d       = fmaf(w[6], xf[t][6], d);
                        d       = fmaf(w[7], xf[t][7], d);
                        acc_f[r][t] = fmaf(d, sc[r], acc_f[r][t]);
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int t = 0; t < FT; ++t) {
                    const float sum = common::warp_reduce_sum(acc_f[r][t]);
                    if (lane == 0) { partial[r][warp][t] = sum; }
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) { pdl::trigger_dependents(); }
            if (warp == 0) {
                [[maybe_unused]] ContiguousBf16Output bound_split{};
                if constexpr (!Paired && std::is_same_v<Output, Q6SingleSegOutput>) {
                    bound_split = SingleSegTileBind{}(output.plan, row0);
                }
                for (int idx = lane; idx < kOutR * FT; idx += 32) {
                    const int r = idx / FT;
                    const int t = idx - r * FT;
                    if (FullRows || row0 + r < out_rows) {
                        const int global_row = row0 + r;
                        const int global_tok = token_begin + token0 + t;
                        if constexpr (Paired) {
                            float gate_sum = partial[r][0][t];
                            float up_sum   = partial[r + kOutR][0][t];
#pragma unroll
                            for (int w_idx = 1; w_idx < W; ++w_idx) {
                                gate_sum += partial[r][w_idx][t];
                                up_sum   += partial[r + kOutR][w_idx][t];
                            }
                            output.store(
                                global_row, global_tok,
                                epilogue.apply_pair(global_row, global_tok, gate_sum, up_sum));
                        } else {
                            float sum = partial[r][0][t];
#pragma unroll
                            for (int w_idx = 1; w_idx < W; ++w_idx) { sum += partial[r][w_idx][t]; }
                            const float val = epilogue.apply(global_row, global_tok, sum);
                            if constexpr (std::is_same_v<Output, Q6SingleSegOutput>) {
                                bound_split.store(r, global_tok, val);
                            } else {
                                output.store(global_row, global_tok, val);
                            }
                        }
                    }
                }
            }
        };
        if (k % BK == 0) {
            if (active_tokens == 1) {
                run_fixed.template operator()<1>();
                return;
            }
            if constexpr (T >= 4) {
                if (active_tokens == 2) {
                    run_fixed.template operator()<2>();
                    return;
                }
            }
        }
    }

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) { acc[r][t] = 0.0F; }
    }

#pragma unroll 1
    for (int iter = 0; iter < iters; ++iter) {
        const int kk      = iter * BK + warp * 256 + lane * 8;
        const bool active = FullK || (kk + 8 <= k);
        const int g_off   = kk >> 6;

        float sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            std::uint32_t sbits = 0;
            if (lane_in_group == 0 && active) {
                sbits = common::load_vec<std::uint16_t>(scales + (row_group_base[r] + g_off) * 2);
            }
            sbits = __shfl_sync(common::kFullWarpMask, sbits, lane & ~7);
            sc[r] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sbits)));
        }

        if (active) {
            if constexpr (T <= 4 && !(R == 2 && T == 4)) {
                float xf[T][8];
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (FullTokens || t == 0 || t < active_tokens) {
                        const uint4 v = common::load_vec<uint4>(
                            x + static_cast<std::int64_t>(token0 + t) * k + kk);
                        const float2 p0 = common::bf16x2_bits_to_float2(v.x);
                        const float2 p1 = common::bf16x2_bits_to_float2(v.y);
                        const float2 p2 = common::bf16x2_bits_to_float2(v.z);
                        const float2 p3 = common::bf16x2_bits_to_float2(v.w);
                        xf[t][0] = p0.x; xf[t][1] = p0.y;
                        xf[t][2] = p1.x; xf[t][3] = p1.y;
                        xf[t][4] = p2.x; xf[t][5] = p2.y;
                        xf[t][6] = p3.x; xf[t][7] = p3.y;
                    }
                }
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float w[8];
                    load_decode(row_group_base[r] + g_off, w);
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
                    load_decode(row_group_base[r] + g_off, w[r]);
                }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (FullTokens || t == 0 || t < active_tokens) {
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
        [[maybe_unused]] ContiguousBf16Output bound_split{};
        if constexpr (!Paired && std::is_same_v<Output, Q6SingleSegOutput>) {
            bound_split = SingleSegTileBind{}(output.plan, row0);
        }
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
                        up_sum   += partial[r + kOutR][w_idx][t];
                    }
                    output.store(global_row, global_tok,
                                 epilogue.apply_pair(global_row, global_tok, gate_sum, up_sum));
                } else {
                    float sum = partial[r][0][t];
#pragma unroll
                    for (int w_idx = 1; w_idx < W; ++w_idx) { sum += partial[r][w_idx][t]; }
                    const float val = epilogue.apply(global_row, global_tok, sum);
                    if constexpr (std::is_same_v<Output, Q6SingleSegOutput>) {
                        bound_split.store(r, global_tok, val);
                    } else {
                        output.store(global_row, global_tok, val);
                    }
                }
            }
        }
    }
}

template <class Schedule, bool Paired = false, class Output, class Epilogue>
void launch_q6_a16_direct_simt(const Q6LinearOperands& ops, Output output, Epilogue epilogue,
                               cudaStream_t stream) {
    constexpr int kOutR = Paired ? (Schedule::kBlockRows == 1 ? 1 : Schedule::kBlockRows / 2)
                                 : Schedule::kBlockRows;
    const int out_rows  = Paired ? (ops.rows / 2) : ops.rows;
    const bool full_all = (out_rows % kOutR) == 0 && (ops.tokens % Schedule::kBlockTokens) == 0 &&
                          (ops.k % Schedule::kBlockK) == 0;
    if (sm12x::occ_probe_active()) [[unlikely]] {
        if (full_all) {
            (void)sm12x::maybe_capture_occ(
                q6_a16_direct_simt_kernel<Schedule, true, true, true, Output, Epilogue, Paired>,
                Schedule::kThreads, 0);
        } else {
            (void)sm12x::maybe_capture_occ(
                q6_a16_direct_simt_kernel<Schedule, false, false, false, Output, Epilogue, Paired>,
                Schedule::kThreads, 0);
        }
        return;
    }
    validate_q6_operands(ops);
    common::for_each_token_slice(ops.tokens, Schedule::kBlockTokens, [&](int offset, int count) {
        const dim3 grid(static_cast<unsigned>(common::div_up(out_rows, kOutR)),
                        static_cast<unsigned>(common::div_up(count, Schedule::kBlockTokens)));
        const dim3 block(Schedule::kThreads);
        const auto* x_slice  = ops.x + static_cast<std::int64_t>(offset) * ops.k;
        const bool full_rows = (out_rows % kOutR) == 0;
        const bool full_toks = (count % Schedule::kBlockTokens) == 0;
        const bool full_k    = (ops.k % Schedule::kBlockK) == 0;
        if (full_rows && full_toks && full_k) {
            q6_a16_direct_simt_kernel<Schedule, true, true, true, Output, Epilogue, Paired>
                <<<grid, block, 0, stream>>>(x_slice, ops.codes, ops.high, ops.scales, output,
                                             epilogue, ops.rows, ops.k, count, ops.padded_k,
                                             offset);
        } else {
            q6_a16_direct_simt_kernel<Schedule, false, false, false, Output, Epilogue, Paired>
                <<<grid, block, 0, stream>>>(x_slice, ops.codes, ops.high, ops.scales, output,
                                             epilogue, ops.rows, ops.k, count, ops.padded_k,
                                             offset);
        }
        CUDA_CHECK(cudaGetLastError());
    });
}

} // namespace ninfer::ops::sm12x::q6
