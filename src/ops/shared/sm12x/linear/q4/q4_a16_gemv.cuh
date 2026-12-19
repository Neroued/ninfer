#pragma once
#include "shared/sm12x/primitives/pipeline.cuh"

#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "pdl.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/q4/q4_operands.cuh"
#include "shared/sm12x/linear/q4/q4_schedule.cuh"

namespace ninfer::ops::sm12x::q4 {

template <class Schedule, Q4GemvScaleAccess ScaleAccess = Schedule::kScaleAccess>
struct Q4GemvTileStorage;

template <class Schedule>
struct Q4GemvTileStorage<Schedule, Q4GemvScaleAccess::Scalar16Shuffle> {
    __align__(16) uint4 codes[Schedule::kWarps][Schedule::kStages][Schedule::kCodeVectorsPerTile];
};

template <class Schedule>
struct Q4GemvTileStorage<Schedule, Q4GemvScaleAccess::SharedPair32> {
    __align__(16) uint4 codes[Schedule::kWarps][Schedule::kStages][Schedule::kCodeVectorsPerTile];
    __align__(16) std::uint32_t
        scale_pairs[Schedule::kWarps][Schedule::kStages][Schedule::kScalePairsPerTile];
};

template <class Schedule>
__device__ __forceinline__ void q4_gemv_issue_async_tile(
    uint4* __restrict__ shared_codes, std::uint32_t* __restrict__ shared_scale_pairs,
    const std::uint8_t* __restrict__ code_row, const std::uint8_t* __restrict__ scale_row,
    int group_begin, int active_groups, int lane) {
    static_assert(Schedule::kCodeTransfer == Q4GemvCodeTransfer::AsyncVector16);
    static_assert(Schedule::kScaleAccess == Q4GemvScaleAccess::SharedPair32);

    const int active_code_vectors = active_groups * common::Q4RowSplitStorage::kCodeBytesPerGroup /
                                    static_cast<int>(sizeof(uint4));
    const auto* global_codes = reinterpret_cast<const uint4*>(
        code_row +
        static_cast<std::int64_t>(group_begin) * common::Q4RowSplitStorage::kCodeBytesPerGroup);

    for (int vector = lane; vector < Schedule::kCodeVectorsPerTile; vector += 32) {
        if (vector < active_code_vectors) {
            common::cp_async<16, Schedule::kCodeCache>(&shared_codes[vector],
                                                       &global_codes[vector]);
        } else {
            shared_codes[vector] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    const int active_scale_pairs = active_groups / 2;
    const std::uint8_t* global_scale_pairs =
        scale_row +
        static_cast<std::int64_t>(group_begin) * common::Q4RowSplitStorage::kScaleBytesPerGroup;
    for (int pair = lane; pair < Schedule::kScalePairsPerTile; pair += 32) {
        if (pair < active_scale_pairs) {
            common::cp_async<4>(&shared_scale_pairs[pair], global_scale_pairs + pair * 4);
        } else {
            shared_scale_pairs[pair] = 0u;
        }
    }
    common::cp_commit();
}

template <class Schedule>
__device__ __forceinline__ float
q4_gemv_consume_word_tile(const uint4* __restrict__ shared_codes,
                          const std::uint32_t* __restrict__ shared_scale_pairs,
                          const __nv_bfloat16* __restrict__ activation, int group_begin,
                          int active_groups, int lane, float accumulator) {
    static_assert(Schedule::kLaneMapping == Q4GemvLaneMapping::PackedWord8);
    static_assert(Schedule::kDecodeMode == Q4GemvDecodeMode::Fp16Mantissa);

    const auto* packed_words = reinterpret_cast<const std::uint32_t*>(shared_codes);
    const int lane_group     = lane >> 3;
    const int lane_in_group  = lane & 7;

#pragma unroll
    for (int group_base = 0; group_base < Schedule::kGroupsPerWarpTile; group_base += 4) {
        const int local_group = group_base + lane_group;
        if (local_group < active_groups) {
            const std::uint32_t packed     = packed_words[group_base * 8 + lane];
            const std::uint32_t scale_pair = shared_scale_pairs[local_group >> 1];
            const std::uint16_t scale_bits =
                static_cast<std::uint16_t>(scale_pair >> ((local_group & 1) * 16));

            float weights[8];
            common::Q4SimtDecodeAtom::decode_eight(packed, scale_bits, weights);

            const int k_begin = (group_begin + local_group) * common::Q4RowSplitStorage::kGroupK +
                                lane_in_group * 8;
            const uint4 activation_bits = common::load_vec<uint4>(activation + k_begin);
            const float2 x0             = common::bf16x2_bits_to_float2(activation_bits.x);
            const float2 x1             = common::bf16x2_bits_to_float2(activation_bits.y);
            const float2 x2             = common::bf16x2_bits_to_float2(activation_bits.z);
            const float2 x3             = common::bf16x2_bits_to_float2(activation_bits.w);

            accumulator = fmaf(weights[0], x0.x, accumulator);
            accumulator = fmaf(weights[1], x0.y, accumulator);
            accumulator = fmaf(weights[2], x1.x, accumulator);
            accumulator = fmaf(weights[3], x1.y, accumulator);
            accumulator = fmaf(weights[4], x2.x, accumulator);
            accumulator = fmaf(weights[5], x2.y, accumulator);
            accumulator = fmaf(weights[6], x3.x, accumulator);
            accumulator = fmaf(weights[7], x3.y, accumulator);
        }
    }
    return accumulator;
}

template <class Schedule>
__device__ __forceinline__ float q4_gemv_dot_word_async(
    Q4GemvTileStorage<Schedule>& shared_tiles, int cta_warp,
    const __nv_bfloat16* __restrict__ activation, const std::uint8_t* __restrict__ code_row,
    const std::uint8_t* __restrict__ scale_row, int group_begin, int group_end, int lane) {
    constexpr int kGroupsPerTile    = Schedule::kGroupsPerWarpTile;
    constexpr int kStages           = Schedule::kStages;
    constexpr int kPipelinePrefetch = kStages - 1;

    const int tile_count = common::div_up(group_end - group_begin, kGroupsPerTile);
    float accumulator    = 0.0f;

#pragma unroll
    for (int prefetch = 0; prefetch < kPipelinePrefetch; ++prefetch) {
        if (prefetch < tile_count) {
            const int tile_group_begin = group_begin + prefetch * kGroupsPerTile;
            const int active_groups    = min(kGroupsPerTile, group_end - tile_group_begin);
            q4_gemv_issue_async_tile<Schedule>(shared_tiles.codes[cta_warp][prefetch],
                                               shared_tiles.scale_pairs[cta_warp][prefetch],
                                               code_row, scale_row, tile_group_begin, active_groups,
                                               lane);
        } else {
            common::cp_commit();
        }
    }

    for (int tile = 0; tile < tile_count; ++tile) {
        const int fetch = tile + kPipelinePrefetch;
        if (fetch < tile_count) {
            const int fetch_group_begin   = group_begin + fetch * kGroupsPerTile;
            const int fetch_active_groups = min(kGroupsPerTile, group_end - fetch_group_begin);
            const int fetch_stage         = fetch % kStages;
            q4_gemv_issue_async_tile<Schedule>(shared_tiles.codes[cta_warp][fetch_stage],
                                               shared_tiles.scale_pairs[cta_warp][fetch_stage],
                                               code_row, scale_row, fetch_group_begin,
                                               fetch_active_groups, lane);
        } else {
            common::cp_commit();
        }

        common::cp_wait<kPipelinePrefetch>();
        __syncwarp();

        const int tile_group_begin = group_begin + tile * kGroupsPerTile;
        const int active_groups    = min(kGroupsPerTile, group_end - tile_group_begin);
        const int consume_stage    = tile % kStages;
        accumulator                = q4_gemv_consume_word_tile<Schedule>(
            shared_tiles.codes[cta_warp][consume_stage],
            shared_tiles.scale_pairs[cta_warp][consume_stage], activation, tile_group_begin,
            active_groups, lane, accumulator);
        __syncwarp();
    }
    return accumulator;
}

template <class Schedule, int GroupsPerWarp>
__device__ __forceinline__ float
q4_gemv_dot_byte_static(Q4GemvTileStorage<Schedule>& shared_tiles, int cta_warp,
                        const __nv_bfloat16* __restrict__ activation,
                        const std::uint8_t* __restrict__ code_row,
                        const std::uint8_t* __restrict__ scale_row, int group_begin, int lane) {
    static_assert(Schedule::kLaneMapping == Q4GemvLaneMapping::PackedByte2);
    static_assert(Schedule::kDecodeMode == Q4GemvDecodeMode::ScalarInteger);
    static_assert(Schedule::kCodeTransfer == Q4GemvCodeTransfer::SyncVector16);
    static_assert(Schedule::kScaleAccess == Q4GemvScaleAccess::Scalar16Shuffle);
    static_assert(Schedule::kStages == 1);
    static_assert(GroupsPerWarp > 0 && GroupsPerWarp <= Schedule::kGroupsPerWarpTile);
    static_assert((GroupsPerWarp % 2) == 0, "Q4 GEMV static ownership preserves scale pairs");

    constexpr int kActiveCodeVectors = GroupsPerWarp *
                                       common::Q4RowSplitStorage::kCodeBytesPerGroup /
                                       static_cast<int>(sizeof(uint4));
    auto* shared_codes       = shared_tiles.codes[cta_warp][0];
    const auto* global_codes = reinterpret_cast<const uint4*>(
        code_row +
        static_cast<std::int64_t>(group_begin) * common::Q4RowSplitStorage::kCodeBytesPerGroup);
    if (lane < kActiveCodeVectors) { shared_codes[lane] = global_codes[lane]; }
    __syncwarp();

    std::uint16_t lane_scale_bits = 0;
    if (lane < GroupsPerWarp) {
        lane_scale_bits = common::load_vec<std::uint16_t>(
            scale_row + static_cast<std::int64_t>(group_begin + lane) *
                            common::Q4RowSplitStorage::kScaleBytesPerGroup);
    }

    const auto* tile_codes       = reinterpret_cast<const std::uint8_t*>(shared_codes);
    const auto* activation_pairs = reinterpret_cast<const __nv_bfloat162*>(activation);
    float accumulator            = 0.0f;
#pragma unroll
    for (int local_group = 0; local_group < GroupsPerWarp; ++local_group) {
        const std::uint16_t scale_bits = static_cast<std::uint16_t>(
            __shfl_sync(common::kFullWarpMask, lane_scale_bits, local_group));
        const float scale = __half2float(__ushort_as_half(scale_bits));
        const std::uint8_t packed =
            tile_codes[local_group * common::Q4RowSplitStorage::kCodeBytesPerGroup + lane];
        const int q0      = (static_cast<int>(packed & 0x0fu) ^ 0x08) - 0x08;
        const int q1      = (static_cast<int>(packed >> 4) ^ 0x08) - 0x08;
        const int k_begin =
            (group_begin + local_group) * common::Q4RowSplitStorage::kGroupK + lane * 2;
        const float2 activation_pair = __bfloat1622float2(activation_pairs[k_begin >> 1]);
        accumulator = fmaf(static_cast<float>(q0) * scale, activation_pair.x, accumulator);
        accumulator = fmaf(static_cast<float>(q1) * scale, activation_pair.y, accumulator);
    }
    __syncwarp();
    return accumulator;
}

template <class Schedule>
__device__ __forceinline__ float q4_gemv_dot_byte_sync(Q4GemvTileStorage<Schedule>& shared_tiles,
                                                       int cta_warp,
                                                       const __nv_bfloat16* __restrict__ activation,
                                                       const std::uint8_t* __restrict__ code_row,
                                                       const std::uint8_t* __restrict__ scale_row,
                                                       int group_begin, int group_end, int lane) {
    static_assert(Schedule::kLaneMapping == Q4GemvLaneMapping::PackedByte2);
    static_assert(Schedule::kDecodeMode == Q4GemvDecodeMode::ScalarInteger);
    static_assert(Schedule::kCodeTransfer == Q4GemvCodeTransfer::SyncVector16);
    static_assert(Schedule::kScaleAccess == Q4GemvScaleAccess::Scalar16Shuffle);
    static_assert(Schedule::kStages == 1);

    auto* shared_codes = shared_tiles.codes[cta_warp][0];
    float accumulator0 = 0.0f;
    float accumulator1 = 0.0f;

    for (int tile_group_begin = group_begin; tile_group_begin < group_end;
         tile_group_begin += Schedule::kGroupsPerWarpTile) {
        const int active_groups = min(Schedule::kGroupsPerWarpTile, group_end - tile_group_begin);
        const int active_code_vectors = active_groups *
                                        common::Q4RowSplitStorage::kCodeBytesPerGroup /
                                        static_cast<int>(sizeof(uint4));
        static_assert(Schedule::kCodeVectorsPerTile <= 32,
                      "sync vector transfer currently maps one vector to each lane");
        const auto* global_codes = reinterpret_cast<const uint4*>(
            code_row + static_cast<std::int64_t>(tile_group_begin) *
                           common::Q4RowSplitStorage::kCodeBytesPerGroup);
        if (lane < active_code_vectors) { shared_codes[lane] = global_codes[lane]; }
        __syncwarp();

        std::uint16_t lane_scale_bits = 0;
        if (lane < active_groups) {
            lane_scale_bits = common::load_vec<std::uint16_t>(
                scale_row + static_cast<std::int64_t>(tile_group_begin + lane) *
                                common::Q4RowSplitStorage::kScaleBytesPerGroup);
        }

        const auto* tile_codes       = reinterpret_cast<const std::uint8_t*>(shared_codes);
        const auto* activation_pairs = reinterpret_cast<const __nv_bfloat162*>(activation);
        auto step_group = [&](int local_group, float& acc) {
            const std::uint16_t scale_bits = static_cast<std::uint16_t>(
                __shfl_sync(common::kFullWarpMask, lane_scale_bits, local_group));
            const float scale = __half2float(__ushort_as_half(scale_bits));
            const std::uint8_t packed =
                tile_codes[local_group * common::Q4RowSplitStorage::kCodeBytesPerGroup + lane];
            const int q0      = (static_cast<int>(packed & 0x0fu) ^ 0x08) - 0x08;
            const int q1      = (static_cast<int>(packed >> 4) ^ 0x08) - 0x08;
            const int k_begin =
                (tile_group_begin + local_group) * common::Q4RowSplitStorage::kGroupK + lane * 2;
            const float2 x_pair = __bfloat1622float2(activation_pairs[k_begin >> 1]);
            acc = fmaf(static_cast<float>(q0) * scale, x_pair.x, acc);
            acc = fmaf(static_cast<float>(q1) * scale, x_pair.y, acc);
        };
#pragma unroll
        for (int local_group = 0; local_group < Schedule::kGroupsPerWarpTile; local_group += 2) {
            if (local_group < active_groups) {
                step_group(local_group, accumulator0);
                step_group(local_group + 1, accumulator1);
            }
        }
        __syncwarp();
    }
    return accumulator0 + accumulator1;
}

template <class Schedule, class Output, class Epilogue, bool TriggerPdl = false,
          bool JoinPdl = false, bool Paired = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q4_a16_gemv_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const __grid_constant__ Output output,
    const __grid_constant__ Epilogue epilogue, std::int32_t rows, std::int32_t k,
    std::int32_t padded_k) {
    // clang-format on
    constexpr int kBlockRows   = Schedule::kBlockRows;
    constexpr int kWarpsPerRow = Schedule::kWarpsPerRow;

    if constexpr (TriggerPdl) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }

    __shared__ Q4GemvTileStorage<Schedule> shared_tiles;
    __shared__ float row_partials[kBlockRows][kWarpsPerRow];
    extern __shared__ __align__(16) unsigned char dynamic_shared[];

    auto* shared_x = reinterpret_cast<__nv_bfloat16*>(dynamic_shared);
    if constexpr (Schedule::kActivationAccess == Q4GemvActivationAccess::CtaSharedFullK) {
        const auto* global_vectors = reinterpret_cast<const uint4*>(x);
        auto* shared_vectors       = reinterpret_cast<uint4*>(shared_x);
        const int vector_count     = k / 8;
        for (int vector = static_cast<int>(threadIdx.x); vector < vector_count;
             vector += Schedule::kThreads) {
            common::cp_async<16>(&shared_vectors[vector], &global_vectors[vector]);
        }
        common::cp_commit();
        common::cp_wait<0>();
        __syncthreads();
    }

    static_assert(!Paired || (kBlockRows >= 2 && (kBlockRows % 2) == 0));
    constexpr int kHalfRows = Paired ? (kBlockRows / 2) : kBlockRows;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int cta_warp      = static_cast<int>(threadIdx.x) >> 5;
    const int row_in_cta    = cta_warp / kWarpsPerRow;
    const int warp_in_row   = cta_warp % kWarpsPerRow;
    const int half_n        = rows >> 1;
    const int out_row       = static_cast<int>(blockIdx.x) * kHalfRows +
                              (Paired ? (row_in_cta < kHalfRows ? row_in_cta : row_in_cta - kHalfRows)
                                      : row_in_cta);
    const int row           = Paired ? (row_in_cta < kHalfRows ? out_row : half_n + out_row) : out_row;

    const int groups_per_row = Schedule::kStaticGroupsPerRow > 0
                                   ? Schedule::kStaticGroupsPerRow
                                   : k / common::Q4RowSplitStorage::kGroupK;
    int group_begin;
    int group_end;
    if constexpr (Schedule::kStaticGroupsPerRow > 0) {
        constexpr int kPairsPerRow = Schedule::kStaticGroupsPerRow / 2;
        static_assert((kPairsPerRow % kWarpsPerRow) == 0,
                      "static Q4 GEMV ownership must divide scale pairs across row warps");
        constexpr int kGroupsPerWarp = Schedule::kStaticGroupsPerRow / kWarpsPerRow;
        group_begin                  = warp_in_row * kGroupsPerWarp;
        group_end                    = group_begin + kGroupsPerWarp;
    } else {
        const int pairs_per_row = groups_per_row / 2;
        const int pair_begin    = pairs_per_row * warp_in_row / kWarpsPerRow;
        const int pair_end      = pairs_per_row * (warp_in_row + 1) / kWarpsPerRow;
        group_begin             = pair_begin * 2;
        group_end               = pair_end * 2;
    }

    const std::uint8_t* code_row = codes + static_cast<std::int64_t>(row < rows ? row : 0) *
                                               (padded_k / 64) *
                                               common::Q4RowSplitStorage::kCodeBytesPerGroup;
    const std::uint8_t* scale_row = scales + static_cast<std::int64_t>(row < rows ? row : 0) *
                                                 (padded_k / 64) *
                                                 common::Q4RowSplitStorage::kScaleBytesPerGroup;
    const __nv_bfloat16* activation =
        Schedule::kActivationAccess == Q4GemvActivationAccess::CtaSharedFullK ? shared_x : x;

    float accumulator = 0.0f;
    if constexpr (Schedule::kLaneMapping == Q4GemvLaneMapping::PackedByte2 &&
                  Schedule::kStaticGroupsPerRow > 0) {
        constexpr int kGroupsPerWarp = Schedule::kStaticGroupsPerRow / kWarpsPerRow;
        accumulator                  = q4_gemv_dot_byte_static<Schedule, kGroupsPerWarp>(
            shared_tiles, cta_warp, activation, code_row, scale_row, group_begin, lane);
    } else {
        if (group_begin < group_end) {
            if constexpr (Schedule::kLaneMapping == Q4GemvLaneMapping::PackedByte2) {
                accumulator =
                    q4_gemv_dot_byte_sync<Schedule>(shared_tiles, cta_warp, activation, code_row,
                                                    scale_row, group_begin, group_end, lane);
            } else {
                accumulator =
                    q4_gemv_dot_word_async<Schedule>(shared_tiles, cta_warp, activation, code_row,
                                                     scale_row, group_begin, group_end, lane);
            }
        }
    }

    accumulator = common::warp_reduce_sum(accumulator);
    if constexpr (Paired) {
        if (lane == 0) { row_partials[row_in_cta][warp_in_row] = accumulator; }
        __syncthreads();
        if (row_in_cta < kHalfRows && warp_in_row == 0 && lane == 0 && out_row < half_n) {
            float gate_sum = 0.0f;
            float up_sum   = 0.0f;
#pragma unroll
            for (int warp = 0; warp < kWarpsPerRow; ++warp) {
                gate_sum += row_partials[row_in_cta][warp];
                up_sum   += row_partials[row_in_cta + kHalfRows][warp];
            }
            output.store(out_row, 0, epilogue.apply_pair(out_row, 0, gate_sum, up_sum));
        }
    } else if constexpr (kWarpsPerRow == 1) {
        if (lane == 0 && row < rows) {
            const auto output_tile =
                q4_bind_output(output, static_cast<int>(blockIdx.x) * kBlockRows);
            const float values[1]{accumulator};
            linear_finish_row(output_tile, epilogue, row, 0, values, 1);
        }
    } else {
        if (lane == 0) { row_partials[row_in_cta][warp_in_row] = accumulator; }
        __syncthreads();

        if (warp_in_row == 0 && lane == 0 && row < rows) {
            float row_accumulator = 0.0f;
#pragma unroll
            for (int warp = 0; warp < kWarpsPerRow; ++warp) {
                row_accumulator += row_partials[row_in_cta][warp];
            }
            const auto output_tile =
                q4_bind_output(output, static_cast<int>(blockIdx.x) * kBlockRows);
            const float values[1]{row_accumulator};
            linear_finish_row(output_tile, epilogue, row, 0, values, 1);
        }
    }
    if constexpr (JoinPdl) { pdl::wait_for_dependencies(); }
}

} // namespace ninfer::ops::sm12x::q4
