#pragma once
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"

#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"

// Row/tokens tiled Q5 x BF16 MMA. Scaled weights are materialized as BF16;
// accumulation is FP32. N/K/T stay runtime values and the launcher owns bounds.
#include "shared/sm12x/linear/q5/q5_operands.cuh"
#include "shared/sm12x/linear/q5/q5_schedule.cuh"

namespace ninfer::ops::sm12x::q5 {

// Bit-exact I2F-free FP32 decode for Q5_G64_FP16:
// 0x47000000 | (u << 8) == 32768.0f + u; bias = -32784.0f * scale is exact in FP32 for all FP16 scales
// (12-bit significand * 11-bit significand = 23 <= 24 bits).
__device__ __forceinline__ __nv_bfloat162
q5_mma_decode_pair(const std::uint8_t* staged_codes, const std::uint8_t* staged_high,
                   const std::uint8_t* scale_ptr, std::int64_t staged_group_index, int lane) {
    const float scale =
        __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(scale_ptr)));
    const float bias = -32784.0f * scale;
    const unsigned packed =
        staged_codes[staged_group_index * common::Q5RowSplitStorage::kCodeBytesPerGroup + lane];
    const unsigned nh =
        (static_cast<unsigned>(
             staged_high[staged_group_index * common::Q5RowSplitStorage::kHighBytesPerGroup +
                         (lane >> 2)]) ^
         0xffu) >>
        ((lane & 3) * 2);
    const unsigned u0 = (packed & 0x0fu) | ((nh & 1u) << 4);
    const unsigned u1 = (packed >> 4) | ((nh & 2u) << 3);
    const float f0    = __fmaf_rn(__uint_as_float(0x47000000u | (u0 << 8)), scale, bias);
    const float f1    = __fmaf_rn(__uint_as_float(0x47000000u | (u1 << 8)), scale, bias);
    return __floats2bfloat162_rn(f0, f1);
}

// XOR swizzle for a [rows][64] BF16 tile. The eight 16-byte column groups are
// permuted by the low row bits so ldmatrix reads do not repeatedly hit the same
// shared-memory bank group.
__device__ __forceinline__ int q5_mma_swizzle_k64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

// clang-format off
template <class Schedule, bool Full, class Output, class Epilogue, bool Paired = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm)
void q5_a16_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high,
    const std::uint8_t* __restrict__ scales,
    const __grid_constant__ Output output, Epilogue epilogue,
    std::int32_t rows,
    std::int32_t k,
    std::int32_t cols,
    std::int32_t padded_k, std::int32_t token_begin, RuntimeTileSchedule sched) {
    // clang-format on
    constexpr bool kFull = Full;
    constexpr int BM     = Schedule::kBlockRows;
    constexpr int BN     = Schedule::kBlockTokens;
    constexpr int BK     = Schedule::kBlockK;
    constexpr int WM     = Schedule::kWarpRows;
    constexpr int WN     = Schedule::kWarpTokens;
    constexpr int MT     = Schedule::kMmaRows;
    constexpr int NT     = Schedule::kMmaTokens;
    constexpr int KSUB   = Schedule::kMmaKSteps;
    constexpr int S      = Schedule::kStages;
    constexpr int BS     = Schedule::kActivationStages;
    constexpr int GPB    = Schedule::kGroupsPerK;
    constexpr int SB     = Schedule::kScaleBytes;

    constexpr int kEpBytes = []() constexpr {
        if constexpr (Paired) return Epilogue::template kSharedBytes<Schedule>;
        else return 1;
    }();
    union SharedUnion {
        struct {
            alignas(16) __nv_bfloat16 As[BM * BK];
            alignas(16) __nv_bfloat16 Bs[BS][BN * BK];
            alignas(16) std::uint8_t Cr[S][BM * GPB * common::Q5RowSplitStorage::kCodeBytesPerGroup];
            alignas(16) std::uint8_t Hr[S][BM * GPB * common::Q5RowSplitStorage::kHighBytesPerGroup];
            alignas(16) std::uint8_t Sr[S][BM * GPB * SB];
        } st;
        alignas(16) unsigned char ep_scratch[kEpBytes];
    };
    __shared__ SharedUnion smem;
    auto& As = smem.st.As;
    auto& Bs = smem.st.Bs;
    auto& Cr = smem.st.Cr;
    auto& Hr = smem.st.Hr;
    auto& Sr = smem.st.Sr;

    const int groups_per_row = padded_k / common::Q5RowSplitStorage::kGroupK;
    const int tid            = static_cast<int>(threadIdx.x);
    const int warp           = tid >> 5;
    const int lane           = tid & 31;
    const int warp_row       = warp / Schedule::kWarpGridTokens;
    const int warp_col       = warp % Schedule::kWarpGridTokens;
    const int mma_row        = lane >> 2;
    const int mma_col        = lane & 3;

    std::int32_t tile_m = 0;
    std::int32_t tile_n = 0;
    decode_raster_coords(sched, static_cast<std::int32_t>(blockIdx.x), tile_m, tile_n);
    const int half_rows = rows >> 1;
    const int row0      = tile_m * (Paired ? (BM / 2) : BM);
    const int col0      = tile_n * BN;
    const auto map_row  = [&](int local_row) -> int {
        if constexpr (Paired) {
            const int lr  = (local_row < BM / 2) ? local_row : (local_row - BM / 2);
            const int out = row0 + lr;
            if (!kFull && out >= half_rows) return rows;
            return (local_row < BM / 2) ? out : (half_rows + out);
        } else {
            return row0 + local_row;
        }
    };

    float accum[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            accum[mi][ni][0] = 0.0f;
            accum[mi][ni][1] = 0.0f;
            accum[mi][ni][2] = 0.0f;
            accum[mi][ni][3] = 0.0f;
        }
    }

    const int k_tiles = padded_k / BK;

    const int a_matrix     = lane >> 3;
    const int a_inner_row  = lane & 7;
    const int a_row_offset = a_inner_row + ((a_matrix & 1) << 3);
    const int a_col_offset = (a_matrix >> 1) << 3;
    const int b_inner_row  = lane & 7;
    const int b_k_offset   = ((lane >> 3) & 1) << 3;

    auto stage_activation = [&](int stage, int k_tile) {
        const int k0 = k_tile * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += Schedule::kThreads) {
            const int local_col = item / (BK / 8);
            const int k8        = item - local_col * (BK / 8);
            const int kk        = k0 + k8 * 8;
            const int col       = col0 + local_col;
            auto* dst = &Bs[stage][local_col * BK + q5_mma_swizzle_k64(local_col, k8 * 8)];
            if constexpr (kFull) {
                common::cp_async<16, Schedule::kActivationCache>(
                    dst, &x[static_cast<std::int64_t>(col) * k + kk]);
            } else {
                if (col < cols && kk + 8 <= k) {
                    common::cp_async<16, Schedule::kActivationCache>(
                        dst, &x[static_cast<std::int64_t>(col) * k + kk]);
                } else {
                    common::store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
        }
    };

    auto stage_quant = [&](int stage, int k_tile) {
        const int group0 = (k_tile * BK) / common::Q5RowSplitStorage::kGroupK;
#pragma unroll 1
        for (int item = tid; item < BM * GPB * 2; item += Schedule::kThreads) {
            const int row_group = item >> 1;
            const int half      = item & 1;
            const int local_row = row_group / GPB;
            const int group     = row_group - local_row * GPB;
            const int row       = map_row(local_row);
            auto* dst =
                &Cr[stage][row_group * common::Q5RowSplitStorage::kCodeBytesPerGroup + half * 16];
            if constexpr (kFull) {
                const std::int64_t group_index =
                    static_cast<std::int64_t>(row) * groups_per_row + group0 + group;
                common::cp_async<16, Schedule::kWeightCache>(
                    dst, &codes[group_index * common::Q5RowSplitStorage::kCodeBytesPerGroup +
                                half * 16]);
            } else {
                if (row < rows && group0 + group < (k + 63) / 64) {
                    const std::int64_t group_index =
                        static_cast<std::int64_t>(row) * groups_per_row + group0 + group;
                    common::cp_async<16, Schedule::kWeightCache>(
                        dst, &codes[group_index * common::Q5RowSplitStorage::kCodeBytesPerGroup +
                                    half * 16]);
                } else {
                    common::store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
        }

        constexpr int kHighGroups = GPB % 2 == 0 ? 2 : 1;
        for (int item = tid; item < BM * GPB / kHighGroups; item += Schedule::kThreads) {
            const int local_row = item / (GPB / kHighGroups);
            const int group     = (item % (GPB / kHighGroups)) * kHighGroups;
            const int row       = map_row(local_row);
            const bool valid    = kFull || (row < rows && group0 + group < (k + 63) / 64);
            const std::int64_t index =
                valid ? std::int64_t(row) * groups_per_row + group0 + group : 0;
            common::cp_async_zfill<kHighGroups * 8,
                                   kHighGroups == 2 ? Schedule::kWeightCache : Cache::ca>(
                &Hr[stage][item * kHighGroups * 8], high + index * 8, valid ? kHighGroups * 8 : 0);
        }

#pragma unroll 1
        for (int row_group = tid; row_group < BM * GPB; row_group += Schedule::kThreads) {
            const int local_row   = row_group / GPB;
            const int group       = row_group - local_row * GPB;
            const int row         = map_row(local_row);
            const int scale_group = group0 + group;
            auto* dst             = &Sr[stage][row_group * SB];
            if constexpr (kFull) {
                const std::int64_t group_index =
                    static_cast<std::int64_t>(row) * groups_per_row + scale_group;
                if constexpr (Schedule::kScaleLoadMode == Q5ScaleLoad::Pair32) {
                    const int aligned_group = scale_group & ~1;
                    const std::int64_t aligned_index =
                        static_cast<std::int64_t>(row) * groups_per_row + aligned_group;
                    if (aligned_group + 1 < groups_per_row) {
                        common::cp_async<4>(
                            dst, &scales[aligned_index *
                                         common::Q5RowSplitStorage::kScaleBytesPerGroup]);
                    } else {
                        *reinterpret_cast<std::uint16_t*>(dst) =
                            *reinterpret_cast<const std::uint16_t*>(
                                &scales[group_index *
                                        common::Q5RowSplitStorage::kScaleBytesPerGroup]);
                        *reinterpret_cast<std::uint16_t*>(dst + 2) = 0;
                    }
                } else {
                    *reinterpret_cast<std::uint16_t*>(dst) =
                        *reinterpret_cast<const std::uint16_t*>(
                            &scales[group_index * common::Q5RowSplitStorage::kScaleBytesPerGroup]);
                }
            } else {
                if (row < rows && group0 + group < (k + 63) / 64) {
                    const std::int64_t group_index =
                        static_cast<std::int64_t>(row) * groups_per_row + scale_group;
                    if constexpr (Schedule::kScaleLoadMode == Q5ScaleLoad::Pair32) {
                        const int aligned_group = scale_group & ~1;
                        const std::int64_t aligned_index =
                            static_cast<std::int64_t>(row) * groups_per_row + aligned_group;
                        if (aligned_group + 1 < groups_per_row) {
                            common::cp_async<4>(
                                dst, &scales[aligned_index *
                                             common::Q5RowSplitStorage::kScaleBytesPerGroup]);
                        } else {
                            *reinterpret_cast<std::uint16_t*>(dst) =
                                *reinterpret_cast<const std::uint16_t*>(
                                    &scales[group_index *
                                            common::Q5RowSplitStorage::kScaleBytesPerGroup]);
                            *reinterpret_cast<std::uint16_t*>(dst + 2) = 0;
                        }
                    } else {
                        *reinterpret_cast<std::uint16_t*>(dst) =
                            *reinterpret_cast<const std::uint16_t*>(
                                &scales[group_index *
                                        common::Q5RowSplitStorage::kScaleBytesPerGroup]);
                    }
                } else {
                    dst[0] = 0;
                    dst[1] = 0;
                    if constexpr (Schedule::kScaleLoadMode == Q5ScaleLoad::Pair32) {
                        dst[2] = 0;
                        dst[3] = 0;
                    }
                }
            }
        }
    };

    auto stage_inputs = [&](int stage, int k_tile) {
        stage_activation(stage, k_tile);
        stage_quant(stage, k_tile);
    };

    auto decode_weight = [&](int stage, int k_tile) {
        const int scale_group = (k_tile * BK) / common::Q5RowSplitStorage::kGroupK;
        for (int local_row = warp; local_row < BM; local_row += Schedule::kWarps) {
            auto* dst = &As[local_row * BK];
#pragma unroll
            for (int group = 0; group < GPB; ++group) {
                const int staged_group = local_row * GPB + group;
                const std::uint8_t* scale_ptr =
                    &Sr[stage][staged_group * SB +
                               (Schedule::kScaleLoadMode == Q5ScaleLoad::Pair32
                                    ? ((scale_group + group) & 1) *
                                          common::Q5RowSplitStorage::kScaleBytesPerGroup
                                    : 0)];
                const __nv_bfloat162 weights =
                    q5_mma_decode_pair(Cr[stage], Hr[stage], scale_ptr, staged_group, lane);
                const int shared_col = q5_mma_swizzle_k64(
                    local_row, group * common::Q5RowSplitStorage::kGroupK + 2 * lane);
                common::store_vec(&dst[shared_col], weights);
            }
        }
    };

    if constexpr (BS == S) {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            if (stage < k_tiles) { stage_inputs(stage, stage); }
            common::cp_commit();
        }
    } else {
#pragma unroll
        for (int stage = 0; stage < S; ++stage) {
            if (stage < k_tiles) { stage_quant(stage, stage); }
            common::cp_commit();
        }
        if (k_tiles > 0) { stage_activation(0, 0); }
        common::cp_commit();
    }

    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int stage = k_tile % S;
        if constexpr (BS == S) {
            common::cp_wait<S - 1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();

        decode_weight(stage, k_tile);
        __syncthreads();

        if constexpr (BS == 1 && BS != S) {
            const int prefetch_quant_tile = k_tile + S;
            if (prefetch_quant_tile < k_tiles) { stage_quant(stage, prefetch_quant_tile); }
            common::cp_commit();
        }

        auto load_fragments = [&](int k_step, unsigned(&a_frag)[MT][4], unsigned(&b_frag)[NT][2]) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int row = warp_row * WM + mi * 16 + a_row_offset;
                const int col = k_step + a_col_offset;
                common::ldmatrix_x4(
                    a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                    common::smem_addr(&As[row * BK + q5_mma_swizzle_k64(row, col)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int row = warp_col * WN + ni * 8 + b_inner_row;
                const int col = k_step + b_k_offset;
                common::ldmatrix_x2(
                    b_frag[ni][0], b_frag[ni][1],
                    common::smem_addr(
                        &Bs[BS == 1 ? 0 : stage][row * BK + q5_mma_swizzle_k64(row, col)]));
            }
        };

        if constexpr (Schedule::kFragmentPipeline == Q5MmaFragmentPipeline::PingPong) {
            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][NT][2];
            load_fragments(0, a_frag[0], b_frag[0]);
#pragma unroll
            for (int ki = 0; ki < KSUB; ++ki) {
                const int current = ki & 1;
                const int next    = (ki + 1) & 1;
                if (ki + 1 < KSUB) { load_fragments((ki + 1) * 16, a_frag[next], b_frag[next]); }
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        common::mma_bf16(
                            accum[mi][ni][0], accum[mi][ni][1], accum[mi][ni][2], accum[mi][ni][3],
                            a_frag[current][mi][0], a_frag[current][mi][1], a_frag[current][mi][2],
                            a_frag[current][mi][3], b_frag[current][ni][0], b_frag[current][ni][1]);
                    }
                }
            }
        } else {
            unsigned a_frag[MT][4];
            unsigned b_frag[NT][2];
#pragma unroll
            for (int ki = 0; ki < KSUB; ++ki) {
                load_fragments(ki * 16, a_frag, b_frag);
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni) {
                        common::mma_bf16(accum[mi][ni][0], accum[mi][ni][1], accum[mi][ni][2],
                                         accum[mi][ni][3], a_frag[mi][0], a_frag[mi][1],
                                         a_frag[mi][2], a_frag[mi][3], b_frag[ni][0],
                                         b_frag[ni][1]);
                    }
                }
            }
        }

        __syncthreads();
        if constexpr (BS == S) {
            const int prefetch_tile = k_tile + S;
            if (prefetch_tile < k_tiles) { stage_inputs(stage, prefetch_tile); }
            common::cp_commit();
        } else {
            const int next_tile = k_tile + 1;
            if (next_tile < k_tiles) { stage_activation(0, next_tile); }
            common::cp_commit();
        }
    }

    if constexpr (Paired) {
        common::cp_wait<0>();
        __syncthreads();
        epilogue.template finish_tile<Schedule, Full>(output, smem.ep_scratch, accum, row0,
                                                      token_begin + col0, rows, token_begin + cols);
    } else if constexpr (requires {
                             epilogue.template finish_tile<Schedule, Full>(
                                 bind_q5_shifted_output(output, row0), Bs[0], accum, row0,
                                 token_begin + col0, rows, token_begin + cols);
                         }) {
        const auto out_tile = bind_q5_shifted_output(output, row0);
        epilogue.template finish_tile<Schedule, Full>(out_tile, Bs[0], accum, row0,
                                                      token_begin + col0, rows, token_begin + cols);
    } else {
        const auto out_tile = bind_q5_shifted_output(output, row0);
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int out_row0 = row0 + warp_row * WM + mi * 16 + mma_row;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int token0 = col0 + warp_col * WN + ni * 8 + 2 * mma_col;
                const auto store = [&](int row, int token, float value) {
                    if (kFull || (row < rows && token < cols)) {
                        const int global_token = token_begin + token;
                        out_tile.store(row, global_token,
                                       epilogue.apply(row, global_token, value));
                    }
                };
                store(out_row0, token0, accum[mi][ni][0]);
                store(out_row0, token0 + 1, accum[mi][ni][1]);
                store(out_row0 + 8, token0, accum[mi][ni][2]);
                store(out_row0 + 8, token0 + 1, accum[mi][ni][3]);
            }
        }
    }
}

} // namespace ninfer::ops::sm12x::q5
