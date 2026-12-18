#pragma once

#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/cuda/primitives/convert.cuh"

#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_schedule.cuh"
#include "shared/sm12x/linear/fp8_common/fp8_tma_map.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_operands.cuh"

namespace ninfer::ops::sm12x::fp8_row {

// Epilogues may consume adjacent aligned rows together; the scalar contract remains valid.
template <class Epilogue>
__device__ __forceinline__ float2 fp8_apply_row_pair(Epilogue epilogue, int row, int next_row,
                                                     int token, float2 value) {
    if constexpr (requires { epilogue.apply_row_pair(row, token, value); }) {
        if (next_row == row + 1) return epilogue.apply_row_pair(row, token, value);
    }
    return make_float2(epilogue.apply(row, token, value.x),
                       epilogue.apply(next_row, token, value.y));
}

__device__ __forceinline__ void
fp8_dynamic_tile_coordinates(std::int32_t linear, std::int32_t row_tiles, std::int32_t token_tiles,
                             std::int32_t raster_order, std::int32_t group_size,
                             std::int32_t& row_tile, std::int32_t& token_tile) {
    if (raster_order == 0) {
        token_tile = linear / row_tiles;
        row_tile   = linear - token_tile * row_tiles;
    } else if (raster_order == 1 || group_size <= 1) {
        row_tile   = linear / token_tiles;
        token_tile = linear - row_tile * token_tiles;
    } else if (raster_order == 2) {
        const std::int32_t group_span  = group_size * token_tiles;
        const std::int32_t group       = linear / group_span;
        const std::int32_t first_row   = group * group_size;
        const std::int32_t active_rows = min(group_size, row_tiles - first_row);
        const std::int32_t within      = linear - group * group_span;
        token_tile                     = within / active_rows;
        row_tile                       = first_row + (within - token_tile * active_rows);
    } else {
        const std::int32_t group_span  = group_size * row_tiles;
        const std::int32_t group       = linear / group_span;
        const std::int32_t first_tok   = group * group_size;
        const std::int32_t active_toks = min(group_size, token_tiles - first_tok);
        const std::int32_t within      = linear - group * group_span;
        row_tile                       = within / active_toks;
        token_tile                     = first_tok + (within - row_tile * active_toks);
    }
}

template <class Schedule>
__device__ __forceinline__ void
fp8_mma_tile_coordinates(std::int32_t linear, std::int32_t row_tiles, std::int32_t token_tiles,
                         std::int32_t& row_tile, std::int32_t& token_tile) {
    if constexpr (Schedule::kRaster == Fp8MmaRaster::RowFast) {
        token_tile = linear / row_tiles;
        row_tile   = linear - token_tile * row_tiles;
    } else if constexpr (Schedule::kRaster == Fp8MmaRaster::TokenFast) {
        row_tile   = linear / token_tiles;
        token_tile = linear - row_tile * token_tiles;
    } else {
        constexpr int group_rows       = Schedule::kRasterGroupRows;
        const std::int32_t group_span  = group_rows * token_tiles;
        const std::int32_t group       = linear / group_span;
        const std::int32_t first_row   = group * group_rows;
        const std::int32_t active_rows = min(group_rows, row_tiles - first_row);
        const std::int32_t within      = linear - group * group_span;
        row_tile                       = first_row + within % active_rows;
        token_tile                     = within / active_rows;
    }
}

template <class Schedule>
__device__ __forceinline__ void
fp8_mma_compute_stage(const std::uint8_t* activation_stage, const std::uint8_t* weight_stage,
                      float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4], int warp,
                      int lane) {
    constexpr int BK        = Schedule::kBlockK;
    const int warp_token    = warp / Schedule::kWarpsRows;
    const int warp_row      = warp % Schedule::kWarpsRows;
    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_row_offset  = lane & 7;
    const int b_column_byte = ((lane >> 3) & 1) * 16;
    auto load_fragments     = [&](int k_step, unsigned(&a_fragments)[Schedule::kMmaTokens][4],
                              unsigned(&b_fragments)[Schedule::kMmaRows][2]) {
#pragma unroll
        for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
            const int row = warp_token * Schedule::kWarpTokens + mma_token * 16 + a_row_offset;
            const int logical_byte  = k_step * 32 + a_column_byte;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, logical_byte);
            common::ldmatrix_x4(a_fragments[mma_token][0], a_fragments[mma_token][1],
                                a_fragments[mma_token][2], a_fragments[mma_token][3],
                                common::smem_addr(activation_stage + row * BK + physical_byte));
        }
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int row           = warp_row * Schedule::kWarpRows + mma_row * 8 + b_row_offset;
            const int logical_byte  = k_step * 32 + b_column_byte;
            const int physical_byte = fp8_mma_shared_byte<Schedule>(row, logical_byte);
            common::ldmatrix_x2(b_fragments[mma_row][0], b_fragments[mma_row][1],
                                common::smem_addr(weight_stage + row * BK + physical_byte));
        }
    };

    if constexpr (Schedule::kFragmentPipeline == Fp8MmaFragmentPipeline::PingPong) {
        unsigned a_fragments[2][Schedule::kMmaTokens][4];
        unsigned b_fragments[2][Schedule::kMmaRows][2];
        load_fragments(0, a_fragments[0], b_fragments[0]);
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            const int slot = k_step & 1;
            if (k_step + 1 < Schedule::kMmaK) {
                load_fragments(k_step + 1, a_fragments[slot ^ 1], b_fragments[slot ^ 1]);
            }
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    common::mma_fp8_e4m3(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[slot][mma_token][0], a_fragments[slot][mma_token][1],
                        a_fragments[slot][mma_token][2], a_fragments[slot][mma_token][3],
                        b_fragments[slot][mma_row][0], b_fragments[slot][mma_row][1]);
                }
            }
        }
    } else {
        unsigned a_fragments[Schedule::kMmaTokens][4];
        unsigned b_fragments[Schedule::kMmaRows][2];
#pragma unroll
        for (int k_step = 0; k_step < Schedule::kMmaK; ++k_step) {
            load_fragments(k_step, a_fragments, b_fragments);
#pragma unroll
            for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
#pragma unroll
                for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
                    common::mma_fp8_e4m3(
                        accumulators[mma_token][mma_row][0], accumulators[mma_token][mma_row][1],
                        accumulators[mma_token][mma_row][2], accumulators[mma_token][mma_row][3],
                        a_fragments[mma_token][0], a_fragments[mma_token][1],
                        a_fragments[mma_token][2], a_fragments[mma_token][3],
                        b_fragments[mma_row][0], b_fragments[mma_row][1]);
                }
            }
        }
    }
}

template <class Schedule, bool FullTokens, bool PredicatedRows = false, class Epilogue,
          class Output, class RowPolicy>
__device__ __forceinline__ void
fp8_finish_mma_tile(const Output& output, Epilogue epilogue, RowPolicy row_policy,
                    unsigned char* shared_raw,
                    float (&accumulators)[Schedule::kMmaTokens][Schedule::kMmaRows][4],
                    const float* activation_scales, const __nv_bfloat16* weight_scales,
                    int row_begin, int token_begin, int rows, int tokens, int warp, int lane) {
    constexpr bool PairRows = RowPolicy::kPaired;
    static_assert(!PredicatedRows || (!PairRows && std::is_same_v<Output, ContiguousBf16Output>),
                  "PredicatedRows is supported only for non-paired contiguous outputs");
    constexpr int BM = Schedule::kBlockTokens, BN = Schedule::kBlockRows;
    constexpr int producers = [] {
        if constexpr (requires { Schedule::kProducerThreads; })
            return Schedule::kProducerThreads;
        else
            return 0;
    }();
    constexpr int THREADS     = Schedule::kThreads - producers;
    const int tid             = warp * 32 + lane;
    const int warp_token      = warp / Schedule::kWarpsRows;
    const int warp_row        = warp % Schedule::kWarpsRows;
    constexpr bool collective = requires {
        epilogue.template finish_tile<Schedule, FullTokens>(output, shared_raw, accumulators,
                                                            row_begin, token_begin, rows, tokens);
    };
    static_assert(!PairRows || collective, "paired rows require a collective epilogue");
    const int accumulator_token = lane >> 2;
    const int accumulator_row   = 2 * (lane & 3);
    constexpr int output_stride = BN + 8;
    auto* shared_output         = reinterpret_cast<__nv_bfloat16*>(shared_raw);

    // Load row weight scales via __ldg (L1 constant cache) inside the inner loop to avoid
    // pinning 2*kMmaRows extra live registers alongside 128 accumulators on wide tiles.
#pragma unroll
    for (int mma_token = 0; mma_token < Schedule::kMmaTokens; ++mma_token) {
        const int token0 =
            token_begin + warp_token * Schedule::kWarpTokens + mma_token * 16 + accumulator_token;
        const int token1 = token0 + 8;
        const bool tok0_ok = FullTokens || (token0 < tokens);
        const bool tok1_ok = FullTokens || (token1 < tokens);
        const float activation_scale0 = tok0_ok ? __ldcg(activation_scales + token0) : 0.0F;
        const float activation_scale1 = tok1_ok ? __ldcg(activation_scales + token1) : 0.0F;
        const __nv_bfloat16* res_base0 = nullptr;
        const __nv_bfloat16* res_base1 = nullptr;
        if constexpr (!collective) {
            if constexpr (Epilogue::kHasResidual) {
                res_base0 = tok0_ok ? (epilogue.residual + static_cast<std::int64_t>(token0) * epilogue.ld)
                                    : nullptr;
                res_base1 = tok1_ok ? (epilogue.residual + static_cast<std::int64_t>(token1) * epilogue.ld)
                                    : nullptr;
            }
        }
#pragma unroll
        for (int mma_row = 0; mma_row < Schedule::kMmaRows; ++mma_row) {
            const int local_row0  = warp_row * Schedule::kWarpRows + mma_row * 8 + accumulator_row;
            const int parent_row0 = row_policy.weight_row(row_begin, local_row0, rows);
            const int parent_row1 = row_policy.weight_row(row_begin, local_row0 + 1, rows);
            float2 weight_scale;
            if constexpr (PredicatedRows) {
                weight_scale = make_float2(
                    parent_row0 < rows ? __bfloat162float(__ldg(weight_scales + parent_row0)) : 0.0F,
                    parent_row1 < rows ? __bfloat162float(__ldg(weight_scales + parent_row1)) : 0.0F);
            } else if constexpr (requires { RowPolicy::kContiguousPairs; }) {
                if constexpr (RowPolicy::kContiguousPairs) {
                    weight_scale = common::bf16x2_bits_to_float2(
                        common::load_ldg<std::uint32_t>(weight_scales + parent_row0));
                } else {
                    weight_scale = make_float2(__bfloat162float(weight_scales[parent_row0]),
                                               __bfloat162float(weight_scales[parent_row1]));
                }
            } else {
                weight_scale = make_float2(__bfloat162float(weight_scales[parent_row0]),
                                           __bfloat162float(weight_scales[parent_row1]));
            }
            float value00 =
                accumulators[mma_token][mma_row][0] * activation_scale0 * weight_scale.x;
            float value01 =
                accumulators[mma_token][mma_row][1] * activation_scale0 * weight_scale.y;
            float value10 =
                accumulators[mma_token][mma_row][2] * activation_scale1 * weight_scale.x;
            float value11 =
                accumulators[mma_token][mma_row][3] * activation_scale1 * weight_scale.y;
            if constexpr (collective) {
                accumulators[mma_token][mma_row][0] = value00;
                accumulators[mma_token][mma_row][1] = value01;
                accumulators[mma_token][mma_row][2] = value10;
                accumulators[mma_token][mma_row][3] = value11;
            } else {
                const bool r0_ok = !PredicatedRows || (parent_row0 < rows);
                const bool r1_ok = !PredicatedRows || (parent_row1 < rows);
                if constexpr (Epilogue::kHasBias) {
                    const float b0 = r0_ok ? __bfloat162float(__ldg(epilogue.bias + parent_row0)) : 0.0F;
                    const float b1 = r1_ok ? __bfloat162float(__ldg(epilogue.bias + parent_row1)) : 0.0F;
                    value00 += b0;
                    value01 += b1;
                    value10 += b0;
                    value11 += b1;
                }
                if constexpr (Epilogue::kHasResidual) {
                    if (tok0_ok) {
                        if (r0_ok) value00 += __bfloat162float(res_base0[parent_row0]);
                        if (r1_ok) value01 += __bfloat162float(res_base0[parent_row1]);
                    }
                    if (tok1_ok) {
                        if (r0_ok) value10 += __bfloat162float(res_base1[parent_row0]);
                        if (r1_ok) value11 += __bfloat162float(res_base1[parent_row1]);
                    }
                }
                auto* destination0 = reinterpret_cast<__nv_bfloat162*>(
                    shared_output + (token0 - token_begin) * output_stride + local_row0);
                auto* destination1 = reinterpret_cast<__nv_bfloat162*>(
                    shared_output + (token1 - token_begin) * output_stride + local_row0);
                *destination0 = __floats2bfloat162_rn(value00, value01);
                *destination1 = __floats2bfloat162_rn(value10, value11);
            }
        }
    }
    if constexpr (producers > 0) {
        asm volatile("bar.sync 1, %0;" ::"r"(THREADS) : "memory");
    } else {
        __syncthreads();
    }

    if constexpr (collective) {
        epilogue.template finish_tile<Schedule, FullTokens>(output, shared_raw, accumulators,
                                                            row_begin, token_begin, rows, tokens);
    } else {
        constexpr int stored_rows       = PairRows ? BN / 2 : BN;
        constexpr int vectors_per_token = stored_rows / 8;
        constexpr int output_vectors    = BM * vectors_per_token;
        if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
            const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, row_begin);
            for (int task = tid; task < output_vectors; task += THREADS) {
                const int token_local = task / vectors_per_token;
                const int row_vector  = task - token_local * vectors_per_token;
                const int token       = token_begin + token_local;
                if (FullTokens || token < tokens) {
                    const uint4 values = common::load_vec<uint4>(
                        shared_output + token_local * output_stride + row_vector * 8);
                    bound.store_vector(row_vector * 8, token, values);
                }
            }
        } else if constexpr (PredicatedRows) {
            const int valid_rows = min(stored_rows, rows - row_begin);
            if ((output.ld & 7) == 0 && (valid_rows & 7) == 0) {
                const int valid_vecs = valid_rows >> 3;
                for (int task = tid; task < BM * valid_vecs; task += THREADS) {
                    const int token_local = task / valid_vecs;
                    const int row_vector  = task - token_local * valid_vecs;
                    const int token       = token_begin + token_local;
                    if (FullTokens || token < tokens) {
                        const uint4 values = common::load_vec<uint4>(
                            shared_output + token_local * output_stride + row_vector * 8);
                        output.store_vector(row_begin + row_vector * 8, token, values);
                    }
                }
            } else if ((output.ld & 3) == 0 && (valid_rows & 3) == 0) {
                const int valid_v4 = valid_rows >> 2;
                for (int task = tid; task < BM * valid_v4; task += THREADS) {
                    const int token_local = task / valid_v4;
                    const int v4          = task - token_local * valid_v4;
                    const int token       = token_begin + token_local;
                    if (FullTokens || token < tokens) {
                        const uint2 values = common::load_vec<uint2>(
                            shared_output + token_local * output_stride + v4 * 4);
                        common::store_vec(output.at(row_begin + v4 * 4, token), values);
                    }
                }
            } else if ((output.ld & 1) == 0 && (valid_rows & 1) == 0) {
                const int valid_v2 = valid_rows >> 1;
                for (int task = tid; task < BM * valid_v2; task += THREADS) {
                    const int token_local = task / valid_v2;
                    const int v2          = task - token_local * valid_v2;
                    const int token       = token_begin + token_local;
                    if (FullTokens || token < tokens) {
                        const std::uint32_t pair = common::load_vec<std::uint32_t>(
                            shared_output + token_local * output_stride + v2 * 2);
                        common::store_vec(output.at(row_begin + v2 * 2, token), pair);
                    }
                }
            } else {
                for (int task = tid; task < BM * valid_rows; task += THREADS) {
                    const int token_local = task / valid_rows;
                    const int lr          = task - token_local * valid_rows;
                    const int token       = token_begin + token_local;
                    if (FullTokens || token < tokens) {
                        *output.at(row_begin + lr, token) =
                            shared_output[token_local * output_stride + lr];
                    }
                }
            }
        } else if constexpr (std::is_same_v<Output, SplitBf16Output>) {
            const SplitTileBinding tile_bind = output.bind_tile(row_begin, stored_rows);
            for (int task = tid; task < output_vectors; task += THREADS) {
                const int token_local = task / vectors_per_token;
                const int row_vector  = task - token_local * vectors_per_token;
                const int token       = token_begin + token_local;
                if (FullTokens || token < tokens) {
                    const uint4 values = common::load_vec<uint4>(
                        shared_output + token_local * output_stride + row_vector * 8);
                    linear_store_bf16_vector_split_bound(output, tile_bind,
                                                         row_begin + row_vector * 8, token, values);
                }
            }
        } else {
            for (int task = tid; task < output_vectors; task += THREADS) {
                const int token_local = task / vectors_per_token;
                const int row_vector  = task - token_local * vectors_per_token;
                const int token       = token_begin + token_local;
                if constexpr (FullTokens) {
                    const uint4 values = common::load_vec<uint4>(
                        shared_output + token_local * output_stride + row_vector * 8);
                    linear_store_bf16_vector(output, row_begin + row_vector * 8, token, values);
                } else if (token < tokens) {
                    const uint4 values = common::load_vec<uint4>(
                        shared_output + token_local * output_stride + row_vector * 8);
                    linear_store_bf16_vector(output, row_begin + row_vector * 8, token, values);
                }
            }
        }
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
