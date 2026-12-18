#include "cuda_bridge.h"
#pragma once

#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/core/spec.cuh"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"

#include <array>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <span>

namespace ninfer::ops::sm12x::bf16 {

enum Bf16KernelId : std::uint32_t {
    // GEMV (T=1, Cache::ca + RowSwizzled KPhaseStride + multi-row/warp or intra-CTA Split-K)
    kBf16Gemv_R16_RPW4_KW1  = 1001, // 5090 large-N winner (4 warps x 4 rows/warp)
    kBf16Gemv_R4_KW4_V8     = 1003, // Spark GB10 winner (4 row-groups x 4 k-warps = 512t)
    kBf16Gemv_R2_KW4_V8     = 1004, // Skinny N winner
    kBf16Gemv_R2_KW4_V16    = 1005, // Deep K winner
    kBf16Gemv_R1_KW8_V8     = 1006, // Small-N deep-K intra-CTA 8-warp Split-K (dynamic K)
    kBf16Gemv_R1_KW16_V8    = 1007, // StaticK=4096 16-warp single-step GEMV
    kBf16Gemv_R1_KW16_Dyn   = 1008, // Small-N deep-K intra-CTA 16-warp Split-K (dynamic K)
    // SIMT (T=2..32, multi-row WarpPacked or intra-CTA Split-K activation reuse)
    kBf16Simt_R1_T2_KW8     = 1009, // Small-N deep-K T=2 8-warp intra-CTA Split-K
    kBf16Simt_R1_T2_KW16    = 1010, // Skinny-N deep-K T=2 16-warp intra-CTA Split-K
    kBf16Simt_R16_RPW4_T2   = 1011,
    kBf16Simt_R16_RPW4_T3   = 1012,
    kBf16Simt_R16_RPW4_T4   = 1013,
    kBf16Simt_R4_T2_KW2     = 1014,
    kBf16Simt_R4_T4_KW2     = 1015,
    kBf16Simt_R1_T8_KW8     = 1016, // StaticK=4096 8-warp T<=8 SIMT
    kBf16Simt_R1_T4_KW8     = 1017, // Small-N deep-K T=3..4 8-warp intra-CTA Split-K
    kBf16Simt_R1_T4_KW16    = 1018, // Skinny-N deep-K T=3..4 16-warp intra-CTA Split-K
    kBf16Simt_R1_T8_KW8_Dyn = 1019, // Small-N deep-K T=2..32 8-warp intra-CTA Split-K
    kBf16Simt_R1_T8_KW16_Dyn = 1080, // Skinny-N deep-K T=2..32 16-warp intra-CTA Split-K
    // Sliced-K MMA (T=2..64)
    kBf16Sliced_16x8_KW16   = 1020, // Skinny N=256 winner
    kBf16Sliced_16x8_KW8    = 1021,
    kBf16Sliced_16x16_KW8   = 1022,
    kBf16Sliced_16x32_KW8   = 1023,
    kBf16Sliced_32x8_KW4    = 1024,
    kBf16Sliced_32x16_KW4   = 1025,
    kBf16Sliced_32x32_KW4   = 1026,
    kBf16Sliced_64x32_KW8   = 1027,
    kBf16Sliced_16x16_KW4   = 1028, // BK=128x4=512 (occ=1)
    kBf16Sliced_32x64_KW8   = 1029, // StaticK=4096
    kBf16Sliced_16x16_KW4_K64 = 1030, // Spark occ=3 16x16 KW4 (BK=64x4=256, 32 KiB SMEM)
    // CpAsync MMA (universal alignment=1 fallback + deep-K / skinny-N Split-K)
    kBf16CpAsync_32x16_K64  = 1031,
    kBf16CpAsync_32x32_K128 = 1032,
    kBf16CpAsync_32x64_K256 = 1034, // Spark T=33..192 winner (BK=256)
    kBf16CpAsync_64x32_K64  = 1035,
    kBf16CpAsync_64x64_K64  = 1036,
    kBf16CpAsync_16x16_K64  = 1037, // Skinny-N Split-K MMA (BM=16, 2 warps, 12 KiB SMEM)
    // TMA Warp-Specialized MMA (ALL ZERO REGISTER SPILL!)
    kBf16Tma_32x32_K256     = 1040, // Spark T=33..64 / gcd=32 winner
    kBf16Tma_32x128_K64     = 1041, // gcd=32 / Spark occ=2 wide-T (S=2, 40 KiB SMEM)
    kBf16Tma_64x32_K64      = 1042,
    kBf16Tma_64x64_K64      = 1043, // 4 compute warps (WM=32, WN=32), S=3, 2 CTAs/SM!
    kBf16Tma_64x64_K64_S2   = 1053, // 8 compute warps (WM=32, WN=16), S=2, 32 KiB SMEM, 3 CTAs/SM!
    kBf16Tma_64x64_K128     = 1044, // 8 compute warps, 3 stages, 96 KiB
    kBf16Tma_64x80_K64      = 1045,
    kBf16Tma_64x96_K64      = 1046,
    kBf16Tma_64x128_K64     = 1047, // WM=32, WN=32, S=2, 2 CTAs/SM!
    kBf16Tma_128x64_K128    = 1049,
    kBf16Tma_128x128_K64    = 1050, // WM=64, WN=32, S=3, ZERO SPILL!
    kBf16Tma_256x128_K64    = 1051, // WM=128, WN=32, S=2, ZERO SPILL (setmaxnreg 40/232)!
    kBf16Tma_128x256_K64    = 1052, // WM=64, WN=64, S=2, ZERO SPILL (setmaxnreg 40/232)!
    kBf16Tma_48x64_K64      = 1055,
    kBf16Tma_128x64_K64_S2  = 1056, // Spark & 5090 occ=2 (WM=32, WN=32, S=2, 48 KiB SMEM)!
    kBf16Tma_32x256_K64     = 1057, // gcd=32 ultra-wide-T (WM=16, WN=64, S=2, 72 KiB SMEM)!
    kBf16Tma_16x8_K128      = 1058, // Skinny-N deep-K TMA Split-K (S=4, occ=4, 24 KiB SMEM)
    kBf16Tma_16x16_K128     = 1059, // Skinny-N deep-K TMA Split-K (S=3, occ=4, 24 KiB SMEM)
    kBf16Tma_160x128_K64    = 1060, // 170-SM 1-wave compute tile (WM=80, WN=32, S=2, 72 KiB SMEM)
    kBf16Tma_128x208_K64    = 1065, // 170-SM 1-wave 4096x4096x1024 tile (WM=32, WN=104, setmaxnreg 40/232)
    // TMA Register-B All-Compute (high occupancy, ZERO SPILL!)
    kBf16TmaRegB_64x64_K64   = 1061,
    kBf16TmaRegB_64x128_K64  = 1062,
    kBf16TmaRegB_128x64_K64  = 1063,
    kBf16TmaRegB_128x128_K64 = 1064,
    // Persistent TMA MMA (ZERO SPILL only!)
    kBf16PersistTma_64x128_K64  = 1071,
    kBf16PersistTma_128x128_K64 = 1072,
};

// ============================================================================
// C++20 Declarative Kernel Specifications (ZERO local-memory spills!)
// ============================================================================
inline constexpr GemmKernelSpec kSpecGemv_R16_RPW4_KW1{
    .archetype = sm12x::KernelArchetype::Gemv,
    .tile = {.m = 16, .n = 1, .k = 256}, .warp = {.m = 4, .n = 1, .k_warps = 1},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 4, .rows_per_warp = 4, .phase_unroll = 2,
};
// A full warp group streams one row in a single step or in two steps
// with eight simultaneous activation columns.
inline constexpr GemmKernelSpec kSpecGemv_R1_KW16_V8{
    .archetype = sm12x::KernelArchetype::Gemv,
    .tile = {.m = 1, .n = 1, .k = 4096}, .warp = {.m = 1, .n = 1, .k_warps = 16},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .static_k = 16 * 32 * 8, .values_per_lane = 8, .accum_chains = 4,
    .rows_per_warp = 1, .phase_unroll = 4,
};
inline constexpr GemmKernelSpec kSpecSimt_R1_T8_KW8{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 1, .n = 8, .k = 2048}, .warp = {.m = 1, .n = 8, .k_warps = 8},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .static_k = 2 * 8 * 32 * 8, .values_per_lane = 8, .accum_chains = 2,
    .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecGemv_R1_KW8_V8{
    .archetype = sm12x::KernelArchetype::Gemv,
    .tile = {.m = 1, .n = 1, .k = 2048}, .warp = {.m = 1, .n = 1, .k_warps = 8},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 4, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecGemv_R1_KW16_Dyn{
    .archetype = sm12x::KernelArchetype::Gemv,
    .tile = {.m = 1, .n = 1, .k = 4096}, .warp = {.m = 1, .n = 1, .k_warps = 16},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 4, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecGemv_R4_KW4_V8{
    .archetype = sm12x::KernelArchetype::Gemv,
    .tile = {.m = 4, .n = 1, .k = 1024}, .warp = {.m = 1, .n = 1, .k_warps = 4},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 4, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecGemv_R2_KW4_V8{
    .archetype = sm12x::KernelArchetype::Gemv,
    .tile = {.m = 2, .n = 1, .k = 1024}, .warp = {.m = 1, .n = 1, .k_warps = 4},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 4, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecGemv_R2_KW4_V16{
    .archetype = sm12x::KernelArchetype::Gemv,
    .tile = {.m = 2, .n = 1, .k = 2048}, .warp = {.m = 1, .n = 1, .k_warps = 4},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 16, .accum_chains = 4, .rows_per_warp = 1, .phase_unroll = 2,
};

inline constexpr GemmKernelSpec kSpecSimt_R16_RPW4_T2{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 16, .n = 2, .k = 256}, .warp = {.m = 4, .n = 2, .k_warps = 1},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 4, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R16_RPW4_T3{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 16, .n = 3, .k = 256}, .warp = {.m = 4, .n = 3, .k_warps = 1},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 4, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R16_RPW4_T4{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 16, .n = 4, .k = 256}, .warp = {.m = 4, .n = 4, .k_warps = 1},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 4, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R4_T2_KW2{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 4, .n = 2, .k = 512}, .warp = {.m = 1, .n = 2, .k_warps = 2},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R4_T4_KW2{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 4, .n = 4, .k = 512}, .warp = {.m = 1, .n = 4, .k_warps = 2},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R1_T2_KW8{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 1, .n = 2, .k = 2048}, .warp = {.m = 1, .n = 2, .k_warps = 8},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R1_T2_KW16{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 1, .n = 2, .k = 4096}, .warp = {.m = 1, .n = 2, .k_warps = 16},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::ca,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R1_T4_KW8{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 1, .n = 4, .k = 2048}, .warp = {.m = 1, .n = 4, .k_warps = 8},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::cg,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R1_T4_KW16{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 1, .n = 4, .k = 4096}, .warp = {.m = 1, .n = 4, .k_warps = 16},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::cg,
    .values_per_lane = 8, .accum_chains = 2, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R1_T8_KW8_Dyn{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 1, .n = 8, .k = 2048}, .warp = {.m = 1, .n = 8, .k_warps = 8},
    .pipe = {.stages = 1, .min_blocks = 2}, .weight_cache = Cache::cg,
    .values_per_lane = 8, .accum_chains = 1, .rows_per_warp = 1, .phase_unroll = 2,
};
inline constexpr GemmKernelSpec kSpecSimt_R1_T8_KW16_Dyn{
    .archetype = sm12x::KernelArchetype::Simt,
    .tile = {.m = 1, .n = 8, .k = 4096}, .warp = {.m = 1, .n = 8, .k_warps = 16},
    .pipe = {.stages = 1, .min_blocks = 1}, .weight_cache = Cache::cg,
    .values_per_lane = 8, .accum_chains = 1, .rows_per_warp = 1, .phase_unroll = 2,
};

inline constexpr GemmKernelSpec kSpecSliced_16x8_KW16{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 16, .n = 8, .k = 64}, .warp = {.m = 16, .n = 8, .k_warps = 16},
    .pipe = {.stages = 2, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecSliced_16x8_KW8{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 16, .n = 8, .k = 64}, .warp = {.m = 16, .n = 8, .k_warps = 8},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecSliced_16x16_KW4{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 16, .n = 16, .k = 128}, .warp = {.m = 16, .n = 16, .k_warps = 4},
    .pipe = {.stages = 2, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecSliced_16x16_KW4_K64{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 16, .n = 16, .k = 64}, .warp = {.m = 16, .n = 16, .k_warps = 4},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecSliced_16x16_KW8{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 16, .n = 16, .k = 64}, .warp = {.m = 16, .n = 16, .k_warps = 8},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecSliced_16x32_KW8{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 16, .n = 32, .k = 64}, .warp = {.m = 16, .n = 32, .k_warps = 8},
    .pipe = {.stages = 2, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecSliced_32x8_KW4{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 32, .n = 8, .k = 64}, .warp = {.m = 32, .n = 8, .k_warps = 4},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecSliced_32x16_KW4{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 32, .n = 16, .k = 64}, .warp = {.m = 32, .n = 16, .k_warps = 4},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecSliced_32x32_KW4{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 32, .n = 32, .k = 64}, .warp = {.m = 32, .n = 32, .k_warps = 4},
    .pipe = {.stages = 2, .min_blocks = 1},
};
// Eight warps each consume 32 reduction elements. Two complete
// 32-by-64 staging groups fit in 96 KiB without a partial output buffer.
inline constexpr GemmKernelSpec kSpecSliced_32x64_KW8{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 32, .n = 64, .k = 32}, .warp = {.m = 32, .n = 64, .k_warps = 8},
    .pipe = {.stages = 2, .min_blocks = 1},
    .static_k = 4096,
};
inline constexpr GemmKernelSpec kSpecSliced_64x32_KW8{
    .archetype = sm12x::KernelArchetype::SlicedKMma,
    .tile = {.m = 64, .n = 32, .k = 32}, .warp = {.m = 64, .n = 32, .k_warps = 8},
    .pipe = {.stages = 2, .min_blocks = 1},
};

inline constexpr GemmKernelSpec kSpecCpAsync_16x16_K64{
    .archetype = sm12x::KernelArchetype::CpAsyncMma, .split_k = common::SplitKCapability::Both,
    .tile = {.m = 16, .n = 16, .k = 64}, .warp = {.m = 16, .n = 8, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 4},
};
inline constexpr GemmKernelSpec kSpecCpAsync_32x16_K64{
    .archetype = sm12x::KernelArchetype::CpAsyncMma, .split_k = common::SplitKCapability::Both,
    .tile = {.m = 32, .n = 16, .k = 64}, .warp = {.m = 16, .n = 8, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecCpAsync_32x32_K128{
    .archetype = sm12x::KernelArchetype::CpAsyncMma, .split_k = common::SplitKCapability::Both,
    .tile = {.m = 32, .n = 32, .k = 128}, .warp = {.m = 16, .n = 16, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecCpAsync_32x64_K256{
    .archetype = sm12x::KernelArchetype::CpAsyncMma, .split_k = common::SplitKCapability::Both,
    .tile = {.m = 32, .n = 64, .k = 256}, .warp = {.m = 16, .n = 16, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 1},
};
// One complete reduction per CTA. There is no refill and no split workspace.
inline constexpr GemmKernelSpec kSpecCpAsync_64x16_K128{
    .archetype = sm12x::KernelArchetype::CpAsyncMma,
    .tile = {.m = 64, .n = 16, .k = 128}, .warp = {.m = 16, .n = 8, .k_warps = 1},
    .pipe = {.stages = 1, .min_blocks = 2},
    .static_k = 128,
};
inline constexpr GemmKernelSpec kSpecCpAsync_64x32_K64{
    .archetype = sm12x::KernelArchetype::CpAsyncMma, .split_k = common::SplitKCapability::Both,
    .tile = {.m = 64, .n = 32, .k = 64}, .warp = {.m = 32, .n = 16, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecCpAsync_64x64_K64{
    .archetype = sm12x::KernelArchetype::CpAsyncMma, .split_k = common::SplitKCapability::Both,
    .tile = {.m = 64, .n = 64, .k = 64}, .warp = {.m = 32, .n = 16, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 1},
};

inline constexpr GemmKernelSpec kSpecTma_16x8_K128{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 16, .n = 8, .k = 128}, .warp = {.m = 16, .n = 8, .k_warps = 1},
    .pipe = {.stages = 4, .min_blocks = 4},
};
inline constexpr GemmKernelSpec kSpecTma_16x16_K128{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 16, .n = 16, .k = 128}, .warp = {.m = 16, .n = 8, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 4},
};
inline constexpr GemmKernelSpec kSpecTma_32x32_K256{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 32, .n = 32, .k = 256}, .warp = {.m = 16, .n = 8, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecTma_32x128_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 32, .n = 128, .k = 64}, .warp = {.m = 16, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_32x256_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 32, .n = 256, .k = 64}, .warp = {.m = 16, .n = 64, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecTma_64x32_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 64, .n = 32, .k = 64}, .warp = {.m = 32, .n = 16, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_48x64_K64{
    .archetype = sm12x::KernelArchetype::TmaMma,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 48, .n = 64, .k = 64}, .warp = {.m = 16, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_64x64_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 64, .n = 64, .k = 64}, .warp = {.m = 32, .n = 32, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_64x64_K128{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 64, .n = 64, .k = 128}, .warp = {.m = 32, .n = 16, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecTma_64x80_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 64, .n = 80, .k = 64}, .warp = {.m = 16, .n = 40, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_64x96_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 64, .n = 96, .k = 64}, .warp = {.m = 32, .n = 24, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_64x128_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 64, .n = 128, .k = 64}, .warp = {.m = 32, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_128x64_K64_S2{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 128, .n = 64, .k = 64}, .warp = {.m = 32, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_128x64_K128{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 128, .n = 64, .k = 128}, .warp = {.m = 64, .n = 16, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecTma_128x128_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 128, .n = 128, .k = 64}, .warp = {.m = 64, .n = 32, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecTma_64x64_K64_S2{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 64, .n = 64, .k = 64}, .warp = {.m = 32, .n = 16, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTma_160x128_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 160, .n = 128, .k = 64}, .warp = {.m = 80, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecTma_128x208_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::None,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 128, .n = 208, .k = 64}, .warp = {.m = 32, .n = 104, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecTma_256x128_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::None,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 256, .n = 128, .k = 64}, .warp = {.m = 128, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 1},
};
inline constexpr GemmKernelSpec kSpecTma_128x256_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::None,
    .tma_pipe = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 128, .n = 256, .k = 64}, .warp = {.m = 64, .n = 64, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 1},
};

inline constexpr GemmKernelSpec kSpecTmaRegB_64x64_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::RegisterB,
    .tile = {.m = 64, .n = 64, .k = 64}, .warp = {.m = 32, .n = 16, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTmaRegB_64x128_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::RegisterB,
    .tile = {.m = 64, .n = 128, .k = 64}, .warp = {.m = 32, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTmaRegB_128x64_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::RegisterB,
    .tile = {.m = 128, .n = 64, .k = 64}, .warp = {.m = 64, .n = 16, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecTmaRegB_128x128_K64{
    .archetype = sm12x::KernelArchetype::TmaMma, .split_k = common::SplitKCapability::Both,
    .tma_pipe = TmaPipeMode::RegisterB,
    .tile = {.m = 128, .n = 128, .k = 64}, .warp = {.m = 64, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};

inline constexpr GemmKernelSpec kSpecPersistTma_64x128_K64{
    .archetype = sm12x::KernelArchetype::PersistentTmaMma,
    .split_k   = common::SplitKCapability::None,
    .tma_pipe  = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 64, .n = 128, .k = 64}, .warp = {.m = 32, .n = 32, .k_warps = 1},
    .pipe = {.stages = 2, .min_blocks = 2},
};
inline constexpr GemmKernelSpec kSpecPersistTma_128x128_K64{
    .archetype = sm12x::KernelArchetype::PersistentTmaMma,
    .split_k   = common::SplitKCapability::None,
    .tma_pipe  = TmaPipeMode::WarpSpecialized,
    .tile = {.m = 128, .n = 128, .k = 64}, .warp = {.m = 64, .n = 32, .k_warps = 1},
    .pipe = {.stages = 3, .min_blocks = 1},
};

struct Bf16LaunchArgs {
    const __nv_bfloat16* x        = nullptr;
    const __nv_bfloat16* w        = nullptr;
    __nv_bfloat16* out            = nullptr;
    common::LinearSplitPlan split{};
    bool is_split                 = false;
    const __nv_bfloat16* bias     = nullptr;
    const __nv_bfloat16* residual = nullptr;
    std::int32_t residual_ld      = 0;
    float* split_partials         = nullptr;
    std::int32_t m                = 0;
    std::int32_t n                = 0;
    std::int32_t k                = 0;
    RuntimeTileSchedule sched{};
    int sm_count                  = 0;
    int device_id                 = 0;
    cudaStream_t stream           = nullptr;
};

bool dispatch_bf16_gemv(std::uint32_t id, const Bf16LaunchArgs& a);
bool dispatch_bf16_simt(std::uint32_t id, const Bf16LaunchArgs& a);
bool dispatch_bf16_sliced_k(std::uint32_t id, const Bf16LaunchArgs& a);
bool try_launch_pair(const Tensor& x0, const Tensor& x1, const Weight& w0, const Weight& w1,
                     Tensor& y0, Tensor& y1, cudaStream_t stream);

bool dispatch_bf16_cpasync(std::uint32_t id, const Bf16LaunchArgs& a);
bool dispatch_bf16_tma_warpspec(std::uint32_t id, const Bf16LaunchArgs& a);
bool dispatch_bf16_tma_regb_persist(std::uint32_t id, const Bf16LaunchArgs& a);
bool dispatch_bf16_swiglu_small(std::uint32_t id, const Bf16LaunchArgs& a, float clamp_limit);
bool dispatch_bf16_swiglu_tma_a(std::uint32_t id, const Bf16LaunchArgs& a, float clamp_limit);
bool dispatch_bf16_swiglu_tma_b(std::uint32_t id, const Bf16LaunchArgs& a, float clamp_limit);

void launch_bf16_swiglu_post(const __nv_bfloat16* gate_up, __nv_bfloat16* out,
                             std::int32_t half_n, std::int32_t tokens, float clamp_limit,
                             cudaStream_t stream);
void launch_bf16_candidates_post(const __nv_bfloat16* logits, std::int64_t* out_keys,
                                 std::int64_t* stage1_partials, std::int32_t rows,
                                 std::int32_t tokens, const CandidateSpec& spec,
                                 cudaStream_t stream);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_bf16_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::bf16
