#pragma once

#include "pdl.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"

// Small-T row-scaled E4M3 weight x BF16 activation Tensor Core mainloop.
//
// A CTA owns sixteen output rows and splits K across compile-time-selected warps. Persistent E4M3
// codes are widened exactly to BF16 MMA operands; the represented BF16 row multiplier is applied
// once to the complete FP32 dot product. The public activation is never quantized.

#include "shared/sm12x/linear/fp8_common/fp8_schedule.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/fp8_row/fp8_row_operands.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninfer::ops::sm12x::fp8_row {

template <class Schedule, class Output, class Epilogue, class RowPolicy>
__global__
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void fp8_a16_sliced_k_mma_kernel(
    Fp8A16Operands operands, Output output, Epilogue epilogue, RowPolicy row_policy,
    int token_offset) {
    const auto* __restrict__ x            = operands.x;
    const auto* __restrict__ weight_codes = operands.codes;
    const auto* __restrict__ row_scales   = operands.scales;
    const int kHidden                     = Schedule::kStaticK ? Schedule::kStaticK : operands.k;
    constexpr int ActiveTokens =
        Schedule::kTokenCapacity ? Schedule::kTokenCapacity : Schedule::kBlockTokens;
    constexpr bool MaskedColumns = !Schedule::kExactTokens;
    constexpr int kTileK         = Schedule::kTileKPerWarp;
    constexpr int kWarps         = Schedule::kKWarps;
    constexpr int kBlockRows     = Schedule::kBlockRows;
    constexpr int kBlockK        = Schedule::kBlockK;
    const int kGroups            = kHidden / kBlockK;
    constexpr int kBlockTokens   = Schedule::kBlockTokens;
    constexpr int kTokenMmas     = kBlockTokens / 8;
    static_assert(ActiveTokens >= 1 && ActiveTokens <= kBlockTokens);
    static_assert((kWarps & 1) == 0);
    constexpr unsigned kMask = 0xffffffffU;

    union SharedStorage {
        struct {
            std::uint8_t codes[Schedule::kStages][kBlockRows][kBlockK];
            __nv_bfloat16 activations[Schedule::kStages][kWarps][kBlockTokens * kTileK];
        } staging;

        float partial[kWarps * kTokenMmas * 32 * 4];
    };

    static_assert(sizeof(SharedStorage) == Schedule::kSharedBytes);
    auto& shared =
        *reinterpret_cast<SharedStorage*>(common::shared_storage<Schedule::kSharedBytes>());
    auto& code_shared = shared.staging.codes;
    auto& x_shared    = shared.staging.activations;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * (kBlockRows / (RowPolicy::kPaired ? 2 : 1));
    const int token_begin = token_offset + static_cast<int>(blockIdx.y) * ActiveTokens;
    const int live_columns =
        MaskedColumns ? min(ActiveTokens, operands.tokens - token_begin) : ActiveTokens;

    const auto stage_activation = [&](int stage, int group_k0) {
        constexpr auto kActivationCache = Schedule::kActivationCache;
        constexpr bool kPadded     = Schedule::kActivationStage == Fp8ActivationStage::PaddedZero;
        constexpr int kStageTokens = kPadded ? kBlockTokens : ActiveTokens;
        constexpr int kItems       = kStageTokens * (kTileK / 8);
        for (int item = lane; item < kItems; item += 32) {
            const int token = item / (kTileK / 8);
            const int k8    = item - token * (kTileK / 8);
            auto* destination =
                &x_shared[stage][warp][token * kTileK + common::swizzle_xor_64(token, k8 * 8)];
            if constexpr (!MaskedColumns && (!kPadded || ActiveTokens == kBlockTokens)) {
                common::cp_async<16, kActivationCache>(
                    destination, x + static_cast<std::int64_t>(token_begin + token) * kHidden +
                                     group_k0 + warp * kTileK + k8 * 8);
            } else {
                const int source_token = token < live_columns ? token : 0;
                common::cp_async_zfill<16, kActivationCache>(
                    destination,
                    x + static_cast<std::int64_t>(token_begin + source_token) * kHidden + group_k0 +
                        warp * kTileK + k8 * 8,
                    token < live_columns ? 16 : 0);
            }
        }
    };

    const auto stage_codes = [&](int stage, int group_k0) {
        constexpr auto kWeightCache = Schedule::kWeightCache;
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row = warp * Schedule::kRowsPerLoaderWarp + row_item;
            for (int chunk = lane; chunk < kBlockK / 16; chunk += 32) {
                const int swizzled_chunk = chunk ^ (row & 7);
                common::cp_async<16, kWeightCache>(
                    &code_shared[stage][row][swizzled_chunk * 16],
                    weight_codes +
                        static_cast<std::int64_t>(row_policy.weight_row(row0, row, operands.rows)) *
                            kHidden +
                        group_k0 + chunk * 16);
            }
        }
    };

    const int b_row                   = lane & 7;
    const int b_k_offset              = ((lane >> 3) & 1) << 3;
    const int warp_k0                 = warp * kTileK;
    float accumulators[kTokenMmas][4] = {};

#pragma unroll
    for (int stage = 0; stage < Schedule::kStages; ++stage) {
        if (stage < kGroups) {
            stage_codes(stage, stage * kBlockK);
            stage_activation(stage, stage * kBlockK);
            common::cp_commit();
        }
    }
#pragma unroll
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int stage = group_index % Schedule::kStages;
        if (group_index + Schedule::kStages - 1 < kGroups)
            common::cp_wait<Schedule::kStages - 1>();
        else
            common::cp_wait<0>();
        __syncthreads();
#pragma unroll
        for (int k_step = 0; k_step < kTileK / 16; ++k_step) {
            const int code_col        = k_step * 16 + lid * 2;
            const auto load_code_pair = [&](int row, int col) {
                const int chunk  = (warp_k0 + col) >> 4;
                const int offset = (chunk ^ (row & 7)) * 16 + (col & 15);
                return static_cast<unsigned>(
                    *reinterpret_cast<const std::uint16_t*>(&code_shared[stage][row][offset]));
            };
            const unsigned a0 = common::fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid, code_col));
            const unsigned a1 =
                common::fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid + 8, code_col));
            const unsigned a2 =
                common::fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid, code_col + 8));
            const unsigned a3 =
                common::fp8_e4m3x2_to_bf16x2_bits(load_code_pair(gid + 8, code_col + 8));
#pragma unroll
            for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
                unsigned b0;
                unsigned b1;
                const int row = token_mma * 8 + b_row;
                common::ldmatrix_x2(
                    b0, b1,
                    common::smem_addr(
                        &x_shared[stage][warp][row * kTileK + common::swizzle_xor_64(
                                                                  row, k_step * 16 + b_k_offset)]));
                common::mma_bf16(accumulators[token_mma][0], accumulators[token_mma][1],
                                 accumulators[token_mma][2], accumulators[token_mma][3], a0, a1, a2,
                                 a3, b0, b1);
            }
        }

        __syncthreads();
        const int next = group_index + Schedule::kStages;
        if (next < kGroups) {
            stage_codes(stage, next * kBlockK);
            stage_activation(stage, next * kBlockK);
            common::cp_commit();
        }
    }

    __syncthreads();
    auto* partial = shared.partial;
    if ((warp & 1) != 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            common::store_vec(partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                              make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                          accumulators[token_mma][2], accumulators[token_mma][3]));
        }
    }
    __syncthreads();

    if ((warp & 1) == 0) {
#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            const float4 partner = common::load_vec<float4>(
                partial + (((warp + 1) * kTokenMmas + token_mma) * 32 + lane) * 4);
            accumulators[token_mma][0] += partner.x;
            accumulators[token_mma][1] += partner.y;
            accumulators[token_mma][2] += partner.z;
            accumulators[token_mma][3] += partner.w;
            if (warp != 0) {
                common::store_vec(
                    partial + ((warp * kTokenMmas + token_mma) * 32 + lane) * 4,
                    make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                accumulators[token_mma][2], accumulators[token_mma][3]));
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        const auto destination = [&]() {
            if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
                return SingleSegTileBind{}(output.plan, row0);
            } else {
                return linear_output_tile<kBlockRows / (RowPolicy::kPaired ? 2 : 1)>(output, row0);
            }
        }();
        unsigned lane_scale = 0;
        if (lid < 2) {
            lane_scale = static_cast<unsigned>(reinterpret_cast<const std::uint16_t*>(
                row_scales)[row_policy.weight_row(row0, gid + lid * 8, operands.rows)]);
        }
        const unsigned top_scale_bits    = __shfl_sync(kMask, lane_scale, lane & ~3);
        const unsigned bottom_scale_bits = __shfl_sync(kMask, lane_scale, (lane & ~3) + 1);
        const float top_scale =
            __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(top_scale_bits)));
        const float bottom_scale =
            __bfloat162float(__ushort_as_bfloat16(static_cast<std::uint16_t>(bottom_scale_bits)));
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }

#pragma unroll
        for (int token_mma = 0; token_mma < kTokenMmas; ++token_mma) {
            float4 sum = make_float4(accumulators[token_mma][0], accumulators[token_mma][1],
                                     accumulators[token_mma][2], accumulators[token_mma][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 value = common::load_vec<float4>(
                    partial + ((split * kTokenMmas + token_mma) * 32 + lane) * 4);
                sum.x += value.x;
                sum.y += value.y;
                sum.z += value.z;
                sum.w += value.w;
            }
            const int local_token = token_mma * 8 + 2 * lid;
            const int token0      = token_begin + local_token;
            const int row_a       = row_policy.weight_row(row0, gid, operands.rows);
            const int row_b       = row_policy.weight_row(row0, gid + 8, operands.rows);
            if constexpr (RowPolicy::kPaired) {
                if (local_token < live_columns)
                    epilogue.apply_pair(destination, row_a, token0, sum.x * top_scale,
                                        sum.z * bottom_scale);
                if (local_token + 1 < live_columns)
                    epilogue.apply_pair(destination, row_a, token0 + 1, sum.y * top_scale,
                                        sum.w * bottom_scale);
            } else if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
                if (local_token < live_columns) {
                    destination.store(gid, token0, epilogue.apply(row_a, token0, sum.x * top_scale));
                    destination.store(gid + 8, token0,
                                      epilogue.apply(row_b, token0, sum.z * bottom_scale));
                }
                if (local_token + 1 < live_columns) {
                    destination.store(gid, token0 + 1,
                                      epilogue.apply(row_a, token0 + 1, sum.y * top_scale));
                    destination.store(gid + 8, token0 + 1,
                                      epilogue.apply(row_b, token0 + 1, sum.w * bottom_scale));
                }
            } else {
                if (local_token < live_columns) {
                    destination.store(row_a, token0,
                                      epilogue.apply(row_a, token0, sum.x * top_scale));
                    destination.store(row_b, token0,
                                      epilogue.apply(row_b, token0, sum.z * bottom_scale));
                }
                if (local_token + 1 < live_columns) {
                    destination.store(row_a, token0 + 1,
                                      epilogue.apply(row_a, token0 + 1, sum.y * top_scale));
                    destination.store(row_b, token0 + 1,
                                      epilogue.apply(row_b, token0 + 1, sum.w * bottom_scale));
                }
            }
        }
    }
}

} // namespace ninfer::ops::sm12x::fp8_row
