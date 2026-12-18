#include "cuda_bridge.h"
#pragma once

#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x::q4 {

// Stable Q4_G64_FP16 generic pool kernel IDs (7000..7099)
enum Q4KernelId : std::uint32_t {
    // GEMV (T=1)
    kQ4Gemv_R4_W1 = 7001,
    kQ4Gemv_R4_W4 = 7002,
    kQ4Gemv_R1_W8 = 7003,
    // Direct zero-SMEM register-reusing SIMT (T=1..8)
    kQ4Direct_R1_T1_W4 = 7004,
    kQ4Direct_R2_T1_W4 = 7005,
    kQ4Direct_R2_T2_W4 = 7006,
    kQ4Direct_R4_T2_W4 = 7007,
    kQ4Direct_R4_T4_W4 = 7008,
    kQ4Direct_R4_T8_W4 = 7009,
    kQ4Direct_R4_T1_W4 = 7010,
    // SIMT (T=1..4)
    kQ4Simt_R4_T1_W2 = 7011,
    kQ4Simt_R4_T2_W2 = 7012,
    kQ4Simt_R4_T4_W2 = 7013,
    kQ4Simt_R4_T3_W2 = 7014,
    // Sliced-K MMA (T=2..64)
    kQ4Sliced_16x8_W4   = 7021,
    kQ4Sliced_16x8_W8   = 7022,
    kQ4Sliced_16x16_W2  = 7023,
    kQ4Sliced_16x16_W4  = 7024,
    kQ4Sliced_16x16_W8  = 7025,
    kQ4Sliced_16x24_W8  = 7026,
    kQ4Sliced_16x32_W4  = 7027,
    kQ4Sliced_32x8_W4   = 7028,
    kQ4Sliced_32x16_W4  = 7029,
    kQ4Sliced_32x32_W2  = 7030,
    kQ4Sliced_32x32_W4  = 7031,
    kQ4Sliced_32x64_W2  = 7032,
    kQ4Sliced_32x16_W4_S1 = 7033,
    kQ4Sliced_32x32_W4_S1 = 7034,
    // CpAsync MMA (T=1..inf, universal K % 128 == 0 fallback)
    kQ4Mma_32x32_K64    = 7041,
    kQ4Mma_32x32_K128   = 7042,
    kQ4Mma_32x64_K64    = 7043,
    kQ4Mma_32x128_K64   = 7044,
    kQ4Mma_64x48_K64    = 7045,
    kQ4Mma_64x64_K64    = 7046,
    kQ4Mma_64x64_K128   = 7047,
    kQ4Mma_64x72_K64    = 7048,
    kQ4Mma_64x80_K64    = 7049,
    kQ4Mma_64x96_K64    = 7050,
    kQ4Mma_64x112_K64   = 7051,
    kQ4Mma_64x128_K64   = 7052,
    // TMA Prefetch (runtime-K! K % 256 == 0, padding-free)
    kQ4TmaPref_32x48_K128    = 7061,
    kQ4TmaPref_32x64_K64     = 7062,
    kQ4TmaPref_64x96_K128    = 7063,
    kQ4TmaPref_64x128_K64    = 7064,
    kQ4TmaPref_128x96_K64    = 7065,
    kQ4TmaPref_64x256_K64_R16 = 7066,
    kQ4TmaPref_64x256_K64_R64 = 7067,
    kQ4TmaPref_32x32_K128      = 7068U,
    kQ4TmaPref_64x64_K128      = 7069U,
};

struct Q4LaunchArgs {
    const __nv_bfloat16* x        = nullptr;
    const std::uint8_t* codes     = nullptr;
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

bool dispatch_q4_small(std::uint32_t id, const Q4LaunchArgs& a);
bool dispatch_q4_sliced(std::uint32_t id, const Q4LaunchArgs& a);
bool dispatch_q4_mma(std::uint32_t id, const Q4LaunchArgs& a);
bool dispatch_q4_tma(std::uint32_t id, const Q4LaunchArgs& a);
bool dispatch_q4_swiglu(std::uint32_t id, const Q4LaunchArgs& a, float clamp_limit);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_q4_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::q4
