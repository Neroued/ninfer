#include "cuda_bridge.h"
#pragma once

#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x::q6 {

// Stable Q6_G64_FP16 generic pool kernel IDs (9000..9099)
enum Q6KernelId : std::uint32_t {
    // GEMV & SIMT (T=1..4)
    kQ6Gemv_R4_W2_G16 = 9001,
    kQ6Simt_R8_T4     = 9002,
    // Direct zero-SMEM register-reusing SIMT (T=1..8)
    kQ6Direct_R1_T1_W4 = 9003,
    kQ6Direct_R2_T1_W4 = 9004,
    kQ6Direct_R2_T2_W4 = 9005,
    kQ6Direct_R4_T2_W4 = 9006,
    kQ6Direct_R4_T4_W4 = 9007,
    kQ6Direct_R4_T8_W4 = 9008,
    kQ6Direct_R4_T1_W4 = 9009,
    // Sliced-K MMA (T=2..64)
    kQ6Sliced_16x8_W4     = 9021,
    kQ6Sliced_16x24_W4    = 9022,
    kQ6Sliced_16x32_W4    = 9023,
    kQ6Sliced_32x16_W4    = 9024,
    kQ6Sliced_32x32_W4_S1 = 9025,
    kQ6Sliced_32x32_W4_S2 = 9026,
    kQ6Sliced_32x64_W2_S1 = 9027,
    // CpAsync MMA (T=1..inf, universal fallback)
    kQ6Mma_32x32_K64      = 9040,
    kQ6Mma_64x40_K128     = 9041,
    kQ6Mma_64x48_K128     = 9042,
    kQ6Mma_64x56_K128     = 9043,
    kQ6Mma_64x64_K128     = 9044,
    kQ6Mma_64x72_K128     = 9045,
    kQ6Mma_64x80_K128     = 9046,
    kQ6Mma_64x96_K128     = 9047,
    kQ6Mma_64x112_K64     = 9048,
    kQ6Mma_64x128_K64     = 9049,
    kQ6TmaPref_32x48_K128     = 9061U,
    kQ6TmaPref_32x64_K64      = 9062U,
    kQ6TmaPref_64x96_K128     = 9063U,
    kQ6TmaPref_64x128_K64     = 9064U,
    kQ6TmaPref_128x96_K64     = 9065U,
    kQ6TmaPref_64x256_K64_R16 = 9066U,
    kQ6TmaPref_32x32_K128      = 9067U,
    kQ6TmaPref_64x64_K128      = 9068U,
};

struct Q6LaunchArgs {
    const __nv_bfloat16* x        = nullptr;
    const std::uint8_t* codes     = nullptr;
    const std::uint8_t* high      = nullptr;
    const std::uint8_t* scales    = nullptr;
    __nv_bfloat16* out            = nullptr;
    common::LinearSplitPlan split{};
    bool is_split                 = false;
    const __nv_bfloat16* bias     = nullptr;
    const __nv_bfloat16* residual = nullptr;
    std::int32_t residual_ld      = 0;
    std::int32_t rows             = 0;
    std::int32_t k                = 0;
    std::int32_t padded_k         = 0;
    std::int32_t tokens           = 0;
    int device_id                 = 0;
    cudaStream_t stream           = nullptr;
    common::RasterPlan raster{};
    float* split_partials         = nullptr;
    RuntimeTileSchedule sched{};
};

bool dispatch_q6_small(std::uint32_t id, const Q6LaunchArgs& a);
bool dispatch_q6_sliced(std::uint32_t id, const Q6LaunchArgs& a);
bool dispatch_q6_mma(std::uint32_t id, const Q6LaunchArgs& a);
bool dispatch_q6_tma(std::uint32_t id, const Q6LaunchArgs& a);
bool dispatch_q6_swiglu(std::uint32_t id, const Q6LaunchArgs& a, float clamp_limit);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_q6_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::q6
