#pragma once

#include "shared/sm12x/linear/core/occ_probe.cuh"
#include "pdl.cuh"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_operands.cuh"
#include "shared/sm12x/linear/nvfp4/nvfp4_schedule.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>

namespace ninfer::ops::sm12x::nvfp4 {

template <int Values>
struct alignas(Values / 2) Nvfp4CodePack {
    static_assert(Values == 8 || Values == 16 || Values == 32);
    std::uint32_t words[Values / 8];
};

template <Nvfp4CodeCache Cache, int Values>
__device__ __forceinline__ Nvfp4CodePack<Values> load_nvfp4_codes(const std::uint8_t* ptr) {
    if constexpr (Cache == Nvfp4CodeCache::Default) {
        return common::load_vec<Nvfp4CodePack<Values>>(ptr);
    } else if constexpr (Values == 8) {
        Nvfp4CodePack<Values> r;
        asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(r.words[0]) : "l"(ptr));
        return r;
    } else if constexpr (Values == 16) {
        Nvfp4CodePack<Values> r;
        asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];\n"
                     : "=r"(r.words[0]), "=r"(r.words[1])
                     : "l"(ptr));
        return r;
    } else {
        Nvfp4CodePack<Values> r;
        asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(r.words[0]), "=r"(r.words[1]), "=r"(r.words[2]), "=r"(r.words[3])
                     : "l"(ptr));
        return r;
    }
}

__device__ __forceinline__ std::int64_t nvfp4_scale_offset_rt(int parent_row, int group,
                                                              int scale_tiles_per_row) {
    const int m_tile       = parent_row / 128;
    const int row_inner    = parent_row - m_tile * 128;
    const int scale_tile   = group >> 2;
    const int scale_lane   = group & 3;
    const int row_mod32    = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    return static_cast<std::int64_t>(m_tile * scale_tiles_per_row + scale_tile) * 512 +
           row_mod32 * 16 + row_quartile * 4 + scale_lane;
}

template <class Schedule>
__device__ __forceinline__ void stage_nvfp4_scales_rt(const std::uint8_t* __restrict__ scales,
                                                      std::uint8_t* __restrict__ raw_scales,
                                                      int m_tile, int rmod_base, int k) {
    if constexpr (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        constexpr int kQuartetsPerCta = Schedule::kBlockRows / 4;
        const int scale_tiles_per_row = k >> 6;
        const int groups_per_row      = k >> 4;
        const int tasks               = scale_tiles_per_row * kQuartetsPerCta;
        for (int task = static_cast<int>(threadIdx.x); task < tasks; task += Schedule::kThreads) {
            const int scale_tile = task / kQuartetsPerCta;
            const int quartet    = task - scale_tile * kQuartetsPerCta;
            const std::int64_t src =
                static_cast<std::int64_t>(m_tile * scale_tiles_per_row + scale_tile) * 512 +
                static_cast<std::int64_t>(rmod_base + quartet) * 16;
            const uint4 packed           = common::load_vec<uint4>(scales + src);
            const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int local_row = quartet * 4 + q;
                *reinterpret_cast<std::uint32_t*>(raw_scales + local_row * groups_per_row +
                                                  scale_tile * 4) = words[q];
            }
        }
        __syncthreads();
    }
}

template <class Schedule>
__device__ __forceinline__ int nvfp4_physical_row(int block, int local) {
    const int flat = block * Schedule::kBlockRows + local;
    return (flat / 128) * 128 + ((flat & 127) >> 2) + (flat & 3) * 32;
}

template <class Schedule>
__device__ __forceinline__ int nvfp4_physical_row_half(int block, int local) {
    constexpr int kOutBlockRows = Schedule::kBlockRows / 2;
    const int flat = block * kOutBlockRows + local;
    return (flat / 128) * 128 + ((flat & 127) >> 2) + (flat & 3) * 32;
}

template <class Schedule>
__device__ __forceinline__ void stage_nvfp4_scales_paired_rt(
    const std::uint8_t* __restrict__ scales, std::uint8_t* __restrict__ raw_scales,
    int block, int half_rows, int k) {
    if constexpr (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        constexpr int kOutBlockRows   = Schedule::kBlockRows / 2;
        constexpr int kQuartetsBranch = kOutBlockRows / 4;
        constexpr int kCtasPerTile    = 128 / kOutBlockRows;
        const int m_tile_g            = block / kCtasPerTile;
        const int m_tile_u            = m_tile_g + (half_rows / 128);
        const int rmod_base           = (block % kCtasPerTile) * kQuartetsBranch;
        const int scale_tiles_per_row = k >> 6;
        const int groups_per_row      = k >> 4;
        const int tasks               = scale_tiles_per_row * kQuartetsBranch * 2;
        for (int task = static_cast<int>(threadIdx.x); task < tasks; task += Schedule::kThreads) {
            const int branch     = task & 1;
            const int btask      = task >> 1;
            const int scale_tile = btask / kQuartetsBranch;
            const int quartet    = btask - scale_tile * kQuartetsBranch;
            const int m_tile     = branch ? m_tile_u : m_tile_g;
            const std::int64_t src =
                static_cast<std::int64_t>(m_tile * scale_tiles_per_row + scale_tile) * 512 +
                static_cast<std::int64_t>(rmod_base + quartet) * 16;
            const uint4 packed           = common::load_vec<uint4>(scales + src);
            const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int local_row = branch * kOutBlockRows + quartet * 4 + q;
                *reinterpret_cast<std::uint32_t*>(raw_scales + local_row * groups_per_row +
                                                  scale_tile * 4) = words[q];
            }
        }
        __syncthreads();
    }
}

template <class Schedule>
__device__ __forceinline__ void
load_nvfp4_coeffs_rt(const std::uint8_t* __restrict__ scales,
                     const std::uint8_t* __restrict__ raw_scales, int parent_row, int local_row,
                     int phase, int lane, float alpha, int k,
                     float (&coeffs)[Schedule::kValuesPerLane > 16 ? Schedule::kValuesPerLane / 16 : 1]) {
    constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    constexpr int kGroupsPerPhase = kValuesPerPhase / 16;
    constexpr int kGroupsPerLane  = Schedule::kValuesPerLane > 16 ? Schedule::kValuesPerLane / 16 : 1;
    const int groups_per_row      = k >> 4;
    const int scale_tiles_per_row = k >> 6;

    if constexpr (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        constexpr int kSubgroupWidth = 64 / Schedule::kValuesPerLane;
        constexpr int kLanesPerGroup = kSubgroupWidth / 4;
        const int subgroup_lane      = lane & (kSubgroupWidth - 1);
        const int group_base         = phase * kGroupsPerPhase + (lane / kSubgroupWidth) * 4;
        const std::uint32_t word     = *reinterpret_cast<const std::uint32_t*>(
            raw_scales + local_row * groups_per_row + group_base);
        const int first_byte = (subgroup_lane / kLanesPerGroup) * kGroupsPerLane;
#pragma unroll
        for (int g = 0; g < kGroupsPerLane; ++g) {
            const auto sb = static_cast<std::uint8_t>((word >> ((first_byte + g) * 8)) & 0xFFU);
            coeffs[g]     = common::decode_e4m3(sb) * alpha;
        }
    } else {
        const int group_begin = (phase * kValuesPerPhase + lane * Schedule::kValuesPerLane) >> 4;
#pragma unroll
        for (int g = 0; g < kGroupsPerLane; ++g) {
            const auto sb = scales[nvfp4_scale_offset_rt(parent_row, group_begin + g,
                                                         scale_tiles_per_row)];
            coeffs[g]     = common::decode_e4m3(sb) * alpha;
        }
    }
}

template <class Schedule, class Output, class Epilogue, bool Paired = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a16_gemv_rt_kernel(const __nv_bfloat16* __restrict__ x,
                         const std::uint8_t* __restrict__ codes,
                         const std::uint8_t* __restrict__ scales, float alpha,
                         const __grid_constant__ Output output, Epilogue epilogue, int rows,
                         int k) {
    static_assert(Schedule::kBlockRows % 4 == 0 && 128 % Schedule::kBlockRows == 0);
    static_assert(!Paired || (Schedule::kRowsPerWarp % 2 == 0 && Schedule::kBlockRows >= 8));
    extern __shared__ __align__(16) std::uint8_t raw_scales[];
    const int block     = static_cast<int>(blockIdx.x);
    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int half_rows = rows >> 1;

    int parent[Schedule::kRowsPerWarp];
    int local_idx[Schedule::kRowsPerWarp];
    if constexpr (Paired) {
        constexpr int kOutBlockRows   = Schedule::kBlockRows / 2;
        constexpr int kOutRowsPerWarp = Schedule::kRowsPerWarp / 2;
        stage_nvfp4_scales_paired_rt<Schedule>(scales, raw_scales, block, half_rows, k);
        const int local0 = warp * kOutRowsPerWarp;
#pragma unroll
        for (int r = 0; r < kOutRowsPerWarp; ++r) {
            const int g = (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                              ? nvfp4_physical_row_half<Schedule>(block, local0 + r)
                              : (block * kOutBlockRows + local0 + r);
            parent[r]                    = g;
            parent[r + kOutRowsPerWarp]  = g + half_rows;
            local_idx[r]                 = local0 + r;
            local_idx[r + kOutRowsPerWarp] = kOutBlockRows + local0 + r;
        }
    } else {
        constexpr int kCtasPerTile = 128 / Schedule::kBlockRows;
        stage_nvfp4_scales_rt<Schedule>(scales, raw_scales, block / kCtasPerTile,
                                        (block % kCtasPerTile) * (Schedule::kBlockRows / 4), k);
        const int local0 = warp * Schedule::kRowsPerWarp;
#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
            parent[r]    = (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                               ? nvfp4_physical_row<Schedule>(block, local0 + r)
                               : (block * Schedule::kBlockRows + local0 + r);
            local_idx[r] = local0 + r;
        }
    }

    constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    constexpr int kGroupsPerLane  = Schedule::kValuesPerLane > 16 ? Schedule::kValuesPerLane / 16 : 1;
    const int phases              = k / kValuesPerPhase;
    const int code_bytes_per_row  = k >> 1;

    float acc[Schedule::kRowsPerWarp][Schedule::kAccumulatorChains] = {};
    for (int phase = 0; phase < phases; ++phase) {
        const int col0 = phase * kValuesPerPhase + lane * Schedule::kValuesPerLane;
        float coeffs[Schedule::kRowsPerWarp][kGroupsPerLane];
        Nvfp4CodePack<Schedule::kValuesPerLane> rcodes[Schedule::kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
            load_nvfp4_coeffs_rt<Schedule>(scales, raw_scales, parent[r], local_idx[r], phase, lane,
                                           alpha, k, coeffs[r]);
            rcodes[r] = load_nvfp4_codes<Schedule::kCodeCache, Schedule::kValuesPerLane>(
                codes + static_cast<std::int64_t>(parent[r]) * code_bytes_per_row + (col0 >> 1));
        }

        float2 acts[Schedule::kPairsPerLane];
#pragma unroll
        for (int p = 0; p < Schedule::kPairsPerLane; p += 4) {
            const uint4 raw = common::load_vec<uint4>(x + col0 + p * 2);
            acts[p + 0]     = common::bf16x2_bits_to_float2(raw.x);
            acts[p + 1]     = common::bf16x2_bits_to_float2(raw.y);
            acts[p + 2]     = common::bf16x2_bits_to_float2(raw.z);
            acts[p + 3]     = common::bf16x2_bits_to_float2(raw.w);
        }

#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
#pragma unroll
            for (int p = 0; p < Schedule::kPairsPerLane; ++p) {
                const auto packed = static_cast<std::uint8_t>(
                    (rcodes[r].words[p >> 2] >> ((p & 3) * 8)) & 0xFFU);
                const float2 code = common::decode_nvfp4_e2m1x2(packed);
                const float c     = coeffs[r][p >> 3];
                constexpr int kM  = Schedule::kAccumulatorChains - 1;
                acc[r][(2 * p) & kM]     = fmaf(code.x * c, acts[p].x, acc[r][(2 * p) & kM]);
                acc[r][(2 * p + 1) & kM] = fmaf(code.y * c, acts[p].y, acc[r][(2 * p + 1) & kM]);
            }
        }
    }

    (void)rows;
    if (lane == 0) {
        // Reduce per row first across all lanes!
    }
    float totals[Schedule::kRowsPerWarp];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
        float s = 0.0F;
#pragma unroll
        for (int c = 0; c < Schedule::kAccumulatorChains; ++c) { s += acc[r][c]; }
        totals[r] = common::warp_reduce_sum(s);
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    if (lane == 0) {
        if constexpr (Paired) {
            constexpr int kOutRowsPerWarp = Schedule::kRowsPerWarp / 2;
#pragma unroll
            for (int r = 0; r < kOutRowsPerWarp; ++r) {
                epilogue.apply_pair(output, parent[r], 0, totals[r], totals[r + kOutRowsPerWarp]);
            }
        } else if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
            constexpr int kCtasPerTile = 128 / Schedule::kBlockRows;
            const int tile_row0 = (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                                      ? ((block / kCtasPerTile) * 128)
                                      : (block * Schedule::kBlockRows);
            const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, tile_row0);
#pragma unroll
            for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
                bound.store(parent[r] - tile_row0, 0, epilogue.apply(parent[r], 0, totals[r]));
            }
        } else {
#pragma unroll
            for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
                const float v[1]{totals[r]};
                linear_finish_row(output, epilogue, parent[r], 0, v, 1);
            }
        }
    }
}

// Runtime-K NVFP4 A16 SIMT (T = 2..ActiveTokens, weight read ONCE across ActiveTokens!)
template <class Schedule, int ActiveTokens, class Output, class Epilogue, bool Paired = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void
nvfp4_a16_simt_rt_kernel(const __nv_bfloat16* __restrict__ x,
                         const std::uint8_t* __restrict__ codes,
                         const std::uint8_t* __restrict__ scales, float alpha,
                         const __grid_constant__ Output output, Epilogue epilogue, int rows, int k,
                         int tokens) {
    static_assert(Schedule::kBlockRows % 4 == 0 && 128 % Schedule::kBlockRows == 0);
    static_assert(Schedule::kWarpsPerRow == 1, "SIMT runtime kernel uses 1 warp/row group");
    static_assert(!Paired || (Schedule::kRowsPerWarp % 2 == 0 && Schedule::kBlockRows >= 8));
    extern __shared__ __align__(16) std::uint8_t raw_scales[];

    const int block     = static_cast<int>(blockIdx.x);
    const int tok_base  = static_cast<int>(blockIdx.y) * ActiveTokens;
    const int active_t  = min(ActiveTokens, tokens - tok_base);
    if (active_t <= 0) { return; }

    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int warp      = static_cast<int>(threadIdx.x) >> 5;
    const int half_rows = rows >> 1;

    int parent[Schedule::kRowsPerWarp];
    int local_idx[Schedule::kRowsPerWarp];
    if constexpr (Paired) {
        constexpr int kOutBlockRows   = Schedule::kBlockRows / 2;
        constexpr int kOutRowsPerWarp = Schedule::kRowsPerWarp / 2;
        stage_nvfp4_scales_paired_rt<Schedule>(scales, raw_scales, block, half_rows, k);
        const int local0 = warp * kOutRowsPerWarp;
#pragma unroll
        for (int r = 0; r < kOutRowsPerWarp; ++r) {
            const int g = (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                              ? nvfp4_physical_row_half<Schedule>(block, local0 + r)
                              : (block * kOutBlockRows + local0 + r);
            parent[r]                      = g;
            parent[r + kOutRowsPerWarp]    = g + half_rows;
            local_idx[r]                   = local0 + r;
            local_idx[r + kOutRowsPerWarp] = kOutBlockRows + local0 + r;
        }
    } else {
        constexpr int kCtasPerTile = 128 / Schedule::kBlockRows;
        stage_nvfp4_scales_rt<Schedule>(scales, raw_scales, block / kCtasPerTile,
                                        (block % kCtasPerTile) * (Schedule::kBlockRows / 4), k);
        const int local0 = warp * Schedule::kRowsPerWarp;
#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
            parent[r]    = (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                               ? nvfp4_physical_row<Schedule>(block, local0 + r)
                               : (block * Schedule::kBlockRows + local0 + r);
            local_idx[r] = local0 + r;
        }
    }

    constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    constexpr int kGroupsPerLane  = Schedule::kValuesPerLane > 16 ? Schedule::kValuesPerLane / 16 : 1;
    const int phases              = k / kValuesPerPhase;
    const int code_bytes_per_row  = k >> 1;

    float acc[Schedule::kRowsPerWarp][ActiveTokens][Schedule::kAccumulatorChains];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r)
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t)
#pragma unroll
            for (int c = 0; c < Schedule::kAccumulatorChains; ++c) acc[r][t][c] = 0.0F;

    for (int phase = 0; phase < phases; ++phase) {
        const int col0 = phase * kValuesPerPhase + lane * Schedule::kValuesPerLane;
        float coeffs[Schedule::kRowsPerWarp][kGroupsPerLane];
        Nvfp4CodePack<Schedule::kValuesPerLane> rcodes[Schedule::kRowsPerWarp];
#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
            load_nvfp4_coeffs_rt<Schedule>(scales, raw_scales, parent[r], local_idx[r], phase, lane,
                                           alpha, k, coeffs[r]);
            rcodes[r] = load_nvfp4_codes<Schedule::kCodeCache, Schedule::kValuesPerLane>(
                codes + static_cast<std::int64_t>(parent[r]) * code_bytes_per_row + (col0 >> 1));
        }

        float2 acts[ActiveTokens][Schedule::kPairsPerLane];
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) {
            if (t < active_t) {
                const auto* xp = x + static_cast<std::int64_t>(tok_base + t) * k + col0;
#pragma unroll
                for (int p = 0; p < Schedule::kPairsPerLane; p += 4) {
                    const uint4 raw = common::load_vec<uint4>(xp + p * 2);
                    acts[t][p + 0]  = common::bf16x2_bits_to_float2(raw.x);
                    acts[t][p + 1]  = common::bf16x2_bits_to_float2(raw.y);
                    acts[t][p + 2]  = common::bf16x2_bits_to_float2(raw.z);
                    acts[t][p + 3]  = common::bf16x2_bits_to_float2(raw.w);
                }
            }
        }

#pragma unroll
        for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
#pragma unroll
            for (int p = 0; p < Schedule::kPairsPerLane; ++p) {
                const auto packed = static_cast<std::uint8_t>(
                    (rcodes[r].words[p >> 2] >> ((p & 3) * 8)) & 0xFFU);
                const float2 code = common::decode_nvfp4_e2m1x2(packed);
                const float c     = coeffs[r][p >> 3];
                const float wx    = code.x * c;
                const float wy    = code.y * c;
                constexpr int kM  = Schedule::kAccumulatorChains - 1;
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (t < active_t) {
                        acc[r][t][(2 * p) & kM] = fmaf(wx, acts[t][p].x, acc[r][t][(2 * p) & kM]);
                        acc[r][t][(2 * p + 1) & kM] =
                            fmaf(wy, acts[t][p].y, acc[r][t][(2 * p + 1) & kM]);
                    }
                }
            }
        }
    }

    (void)rows;
    float totals[Schedule::kRowsPerWarp][ActiveTokens];
#pragma unroll
    for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
#pragma unroll
        for (int t = 0; t < ActiveTokens; ++t) {
            float s = 0.0F;
#pragma unroll
            for (int c = 0; c < Schedule::kAccumulatorChains; ++c) { s += acc[r][t][c]; }
            totals[r][t] = common::warp_reduce_sum(s);
        }
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    if (lane == 0) {
        if constexpr (Paired) {
            constexpr int kOutRowsPerWarp = Schedule::kRowsPerWarp / 2;
#pragma unroll
            for (int r = 0; r < kOutRowsPerWarp; ++r) {
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (t < active_t) {
                        epilogue.apply_pair(output, parent[r], tok_base + t, totals[r][t],
                                            totals[r + kOutRowsPerWarp][t]);
                    }
                }
            }
        } else if constexpr (std::is_same_v<Output, SingleSegBf16Output>) {
            constexpr int kCtasPerTile = 128 / Schedule::kBlockRows;
            const int tile_row0 = (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                                      ? ((block / kCtasPerTile) * 128)
                                      : (block * Schedule::kBlockRows);
            const ContiguousBf16Output bound = SingleSegTileBind{}(output.plan, tile_row0);
#pragma unroll
            for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
                const int local_r = parent[r] - tile_row0;
#pragma unroll
                for (int t = 0; t < ActiveTokens; ++t) {
                    if (t < active_t) {
                        const int gt = tok_base + t;
                        bound.store(local_r, gt, epilogue.apply(parent[r], gt, totals[r][t]));
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < Schedule::kRowsPerWarp; ++r) {
                linear_finish_row(output, epilogue, parent[r], tok_base, totals[r], active_t);
            }
        }
    }
}

template <class Schedule, bool Paired = false, class Output, class Epilogue>
inline void launch_nvfp4_a16_gemv_rt(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                                     int dev, cudaStream_t stream) {
    const int smem = (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                         ? (Schedule::kBlockRows * (p.k / 16))
                         : 0;
    if (sm12x::maybe_capture_occ(
            nvfp4_a16_gemv_rt_kernel<Schedule, Output, Epilogue, Paired>,
            Schedule::kThreads, smem)) {
        return;
    }
    validate_nvfp4_operands<Schedule>(p);
    constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    if ((p.k % kValuesPerPhase) != 0) {
        throw std::invalid_argument("NVFP4 A16 GEMV requires K % (32*ValuesPerLane) == 0");
    }
    if constexpr (Paired && Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        if (((p.rows / 2) % 128) != 0) {
            throw std::invalid_argument("NVFP4 paired StagedRaw GEMV requires half_rows % 128 == 0");
        }
    }
    const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows), 1, 1);
    if (smem > 48 * 1024) {
        common::prepare_shared<99 * 1024, nvfp4_a16_gemv_rt_kernel<Schedule, Output, Epilogue, Paired>>(dev);
    }
    nvfp4_a16_gemv_rt_kernel<Schedule, Output, Epilogue, Paired>
        <<<grid, Schedule::kThreads, static_cast<std::size_t>(smem), stream>>>(
            p.x, p.codes, p.scales, p.alpha, output, epilogue, p.rows, p.k);
    CUDA_CHECK(cudaGetLastError());
}

template <class Schedule, int ActiveTokens, bool Paired = false, class Output, class Epilogue>
inline void launch_nvfp4_a16_simt_rt(const Nvfp4A16Operands& p, Output output, Epilogue epilogue,
                                     int dev, cudaStream_t stream) {
    const int smem = (Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw)
                         ? (Schedule::kBlockRows * (p.k / 16))
                         : 0;
    if (sm12x::maybe_capture_occ(
            nvfp4_a16_simt_rt_kernel<Schedule, ActiveTokens, Output, Epilogue, Paired>,
            Schedule::kThreads, smem)) {
        return;
    }
    validate_nvfp4_operands<Schedule>(p);
    constexpr int kValuesPerPhase = 32 * Schedule::kValuesPerLane;
    if ((p.k % kValuesPerPhase) != 0) {
        throw std::invalid_argument("NVFP4 A16 SIMT requires K % (32*ValuesPerLane) == 0");
    }
    if constexpr (Paired && Schedule::kScaleAccess == Nvfp4ScaleAccess::StagedRaw) {
        if (((p.rows / 2) % 128) != 0) {
            throw std::invalid_argument("NVFP4 paired StagedRaw SIMT requires half_rows % 128 == 0");
        }
    }
    const dim3 grid(static_cast<unsigned>(p.rows / Schedule::kBlockRows),
                    static_cast<unsigned>(common::div_up(p.tokens, ActiveTokens)), 1);
    if (smem > 48 * 1024) {
        common::prepare_shared<99 * 1024, nvfp4_a16_simt_rt_kernel<Schedule, ActiveTokens, Output, Epilogue, Paired>>(dev);
    }
    nvfp4_a16_simt_rt_kernel<Schedule, ActiveTokens, Output, Epilogue, Paired>
        <<<grid, Schedule::kThreads, static_cast<std::size_t>(smem), stream>>>(
            p.x, p.codes, p.scales, p.alpha, output, epilogue, p.rows, p.k, p.tokens);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::nvfp4
