#pragma once

#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"

#include "pdl.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/q5/q5_operands.cuh"
#include "shared/sm12x/linear/q5/q5_schedule.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::q5 {

template <int RowsPerCta, int TokensPerCta, int KWarps, int MinBlocksPerSm>
struct Q5RegDirectSimtSchedule {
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

// Zero-SMEM register-sharing multi-row direct-LDG decode kernel for Q5_G64_FP16.
// - Each warp computes R rows simultaneously, sharing loaded BF16 activations across R rows.
// - Deferred FP16 scale multiply: unscaled integer dot product, then single fmaf(dot, scale, acc).
// - Zero-overhead SingleSegTileBind once per CTA in epilogue via __grid_constant__ Output.
template <class S, bool FullRows, bool FullTokens, bool FullK, class Output, class Epilogue,
          bool Paired = false>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void q5_a16_reg_direct_kernel(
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

    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) { acc[r][t] = 0.0F; }
    }

    auto load_decode = [&](std::int64_t group_index, float (&w)[8]) {
        const std::uint32_t packed = common::load_vec<std::uint32_t>(
            codes + group_index * common::Q5RowSplitStorage::kCodeBytesPerGroup +
            lane_in_group * 4);
        const std::uint8_t high_byte =
            high[group_index * common::Q5RowSplitStorage::kHighBytesPerGroup + lane_in_group];
        common::Q5SimtDecodeAtom::decode_eight_unscaled(packed, high_byte, w);
    };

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
                for (int r = 0; r < R; ++r) { load_decode(row_group_base[r] + g_off, w[r]); }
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
        if constexpr (Paired) {
            for (int idx = lane; idx < kOutR * T; idx += 32) {
                const int r = idx / T;
                const int t = idx - r * T;
                if ((FullRows || row0 + r < out_rows) && (FullTokens || t < active_tokens)) {
                    const int global_row = row0 + r;
                    const int global_tok = token_begin + token0 + t;
                    float gate_sum       = partial[r][0][t];
                    float up_sum         = partial[r + kOutR][0][t];
#pragma unroll
                    for (int w_idx = 1; w_idx < W; ++w_idx) {
                        gate_sum += partial[r][w_idx][t];
                        up_sum += partial[r + kOutR][w_idx][t];
                    }
                    output.store(global_row, global_tok,
                                 epilogue.apply_pair(global_row, global_tok, gate_sum, up_sum));
                }
            }
        } else {
            const auto out_tile = bind_q5_shifted_output(output, row0);
            for (int idx = lane; idx < kOutR * T; idx += 32) {
                const int r = idx / T;
                const int t = idx - r * T;
                if ((FullRows || row0 + r < out_rows) && (FullTokens || t < active_tokens)) {
                    const int global_row = row0 + r;
                    const int global_tok = token_begin + token0 + t;
                    float sum            = partial[r][0][t];
#pragma unroll
                    for (int w_idx = 1; w_idx < W; ++w_idx) { sum += partial[r][w_idx][t]; }
                    out_tile.store(global_row, global_tok,
                                   epilogue.apply(global_row, global_tok, sum));
                }
            }
        }
    }
}

// Direct global loads retain the split-2/split-4 SIMT dataflow. Each warp owns
// contiguous 256-value phases; the CTA reduces K before invoking the epilogue.
template <class Schedule, bool FullK, bool FullTokens, class Output, class Epilogue,
          bool TriggerPdl = false, bool JoinPdl = false, bool Paired = false>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q5_a16_direct_simt_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    const __grid_constant__ Output output, Epilogue epilogue, int rows, int k, int tokens,
    int padded_k, int token_begin) {
    static_assert(!Paired || (Schedule::kBlockRows >= 2 && (Schedule::kBlockRows % 2) == 0));
    constexpr int R      = Schedule::kBlockRows;
    constexpr int kHalfR = Paired ? (R / 2) : R;
    constexpr int W      = Schedule::kWarpsPerRow;
    constexpr int T      = Schedule::kBlockTokens;
    constexpr int P      = Schedule::kPhasesPerWarp;
    constexpr int BK     = Schedule::kBlockK;
    if constexpr (TriggerPdl) {
        if (threadIdx.x == 0) pdl::trigger_dependents();
    }
    __shared__ float partial[R][W][T];
    const int warp          = int(threadIdx.x) >> 5;
    const int lane          = int(threadIdx.x) & 31;
    const int local_row     = warp / W;
    const int part          = warp % W;
    const int half_n        = rows >> 1;
    const int block_row0    = int(blockIdx.x) * kHalfR;
    const int out_row       = block_row0 +
                              (Paired ? (local_row < kHalfR ? local_row : local_row - kHalfR)
                                      : local_row);
    const int row           = Paired ? (local_row < kHalfR ? out_row : half_n + out_row) : out_row;
    const bool row_ok       = Paired ? (out_row < half_n) : (row < rows);
    const int token0        = Schedule::kExactTokens ? 0 : int(blockIdx.y) * T;
    const int global_token0 = Schedule::kExactTokens ? 0 : token_begin + token0;
    if constexpr (!Paired && R == 1) {
        if (!row_ok) return;
    }
    const int active_tokens = FullTokens ? T : min(T, tokens - token0);
    const int logical_k     = Schedule::kStaticK ? Schedule::kStaticK : k;
    const int iterations    = (logical_k + BK - 1) / BK;
    const auto group0       = std::int64_t((!Paired && R == 1) || row_ok ? row : 0) * (padded_k / 64);
    float acc[T]            = {};
    constexpr int kUnroll   = Schedule::kStaticK ? (Schedule::kStaticK + BK - 1) / BK : 1;
#pragma unroll kUnroll
    for (int iteration = 0; iteration < iterations; ++iteration) {
#pragma unroll
        for (int phase = 0; phase < P; ++phase) {
            const int kk             = iteration * BK + (part * P + phase) * 256 + lane * 8;
            const bool active        = FullK || kk + 8 <= logical_k;
            const auto group_index   = group0 + kk / 64;
            std::uint32_t scale_bits = 0;
            if ((lane & 7) == 0 && active)
                scale_bits = common::load_vec<std::uint16_t>(scales + group_index * 2);
            scale_bits        = __shfl_sync(common::kFullWarpMask, scale_bits, lane & ~7);
            const float scale = __half2float(__ushort_as_half(static_cast<std::uint16_t>(scale_bits)));
            if (active) {
                const auto word =
                    common::load_vec<std::uint32_t>(codes + group_index * 32 + (kk % 64) / 2);
                const auto high_byte = high[group_index * 8 + (kk % 64) / 8];
                float weights[8];
                common::Q5SimtDecodeAtom::decode_eight_unscaled(word, high_byte, weights);
#pragma unroll
                for (int token = 0; token < T; ++token) {
                    if (FullTokens || token < active_tokens) {
                        const uint4 values = common::load_vec<uint4>(
                            x + std::int64_t(token0 + token) * logical_k + kk);
                        const float2 x0 = common::bf16x2_bits_to_float2(values.x);
                        const float2 x1 = common::bf16x2_bits_to_float2(values.y);
                        const float2 x2 = common::bf16x2_bits_to_float2(values.z);
                        const float2 x3 = common::bf16x2_bits_to_float2(values.w);
                        float d         = weights[0] * x0.x;
                        d               = fmaf(weights[1], x0.y, d);
                        d               = fmaf(weights[2], x1.x, d);
                        d               = fmaf(weights[3], x1.y, d);
                        d               = fmaf(weights[4], x2.x, d);
                        d               = fmaf(weights[5], x2.y, d);
                        d               = fmaf(weights[6], x3.x, d);
                        d               = fmaf(weights[7], x3.y, d);
                        acc[token]      = fmaf(d, scale, acc[token]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int token = 0; token < T; ++token) {
        const float sum = common::warp_reduce_sum(acc[token]);
        if (lane == 0) partial[local_row][part][token] = sum;
    }
    __syncthreads();
    if constexpr (!TriggerPdl) {
        if (threadIdx.x == 0) pdl::trigger_dependents();
    }
    if constexpr (Paired) {
        if (part == 0 && local_row < kHalfR && lane < active_tokens && row_ok) {
            float gate_sum = partial[local_row][0][lane];
            float up_sum   = partial[local_row + kHalfR][0][lane];
#pragma unroll
            for (int split = 1; split < W; ++split) {
                gate_sum += partial[local_row][split][lane];
                up_sum += partial[local_row + kHalfR][split][lane];
            }
            output.store(out_row, global_token0 + lane,
                         epilogue.apply_pair(out_row, global_token0 + lane, gate_sum, up_sum));
        }
    } else {
        constexpr bool kRowConsumer = requires {
            epilogue.apply_row(output, row, global_token0, partial[local_row][0], active_tokens);
        };
        if (part == 0 && lane < active_tokens) {
            float sum = partial[local_row][0][lane];
#pragma unroll
            for (int split = 1; split < W; ++split) sum += partial[local_row][split][lane];
            if constexpr (kRowConsumer) {
                partial[local_row][0][lane] = sum;
            } else if (row < rows) {
                const auto out_tile = bind_q5_shifted_output(output, block_row0);
                out_tile.store(row, global_token0 + lane,
                               epilogue.apply(row, global_token0 + lane, sum));
            }
        }
        if constexpr (kRowConsumer) {
            __syncthreads();
            if (part == 0 && lane == 0 && row < rows) {
                const auto out_tile = bind_q5_shifted_output(output, block_row0);
                linear_finish_row(out_tile, epilogue, row, global_token0, partial[local_row][0],
                                  active_tokens);
            }
        }
    }
    if constexpr (JoinPdl) pdl::wait_for_dependencies();
}

} // namespace ninfer::ops::sm12x::q5
