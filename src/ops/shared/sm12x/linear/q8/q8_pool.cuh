#include "cuda_bridge.h"
#pragma once

#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x { struct SwiGluPacketDesc; }

namespace ninfer::ops::sm12x::q8 {

// Stable Q8_G32_FP16 generic pool kernel IDs (3000..3099)
enum Q8KernelId : std::uint32_t {
    // GEMV (T=1)
    kQ8Gemv_R4_W1 = 3001,
    kQ8Gemv_R4_W2 = 3002,
    kQ8Gemv_R4_W4 = 3003,
    kQ8Gemv_R8_W1 = 3004,
    kQ8Gemv_R2_W8 = 3005,
    // SIMT (T=2..8)
    kQ8Simt_R4_T2_W2 = 3011,
    kQ8Simt_R4_T4_W2 = 3012,
    kQ8Simt_R8_T4_W1 = 3013,
    kQ8Simt_R8_T8_W1 = 3014,
    // Sliced-K & Grouped Sliced-K MMA (T=2..48)
    kQ8Sliced_T8_KW4    = 3021,
    kQ8Sliced_T8_KW8    = 3022,
    kQ8Sliced_T8_KW16   = 3023,
    kQ8Sliced_T16_KW4   = 3024,
    kQ8Sliced_T16_KW8   = 3025,
    kQ8Sliced_T24_KW4   = 3026,
    kQ8Sliced_T24_KW8   = 3027,
    kQ8Sliced_T32_KW4   = 3028,
    kQ8Sliced_T32_KW8   = 3029,
    kQ8Sliced_T40_KW4   = 3030,
    kQ8Sliced_T48_KW4   = 3031,
    kQ8Grouped_T16_KW2  = 3032,
    kQ8Grouped_T32_KW2  = 3033,
    // CpAsync MMA (T=1..inf, universal fallback + padded K)
    kQ8Mma_Fallback_Pred = 3040,
    kQ8Mma_32x32_K128    = 3041,
    kQ8Mma_32x64_K64     = 3042,
    kQ8Mma_48x64_K64     = 3043,
    kQ8Mma_64x48_K128    = 3044,
    kQ8Mma_64x64_K128    = 3045,
    kQ8Mma_64x96_K64     = 3046,
    kQ8Mma_64x128_K64    = 3047,
    kQ8Mma_128x64_K64    = 3048,
    kQ8Mma_128x80_K64    = 3049,
    // TMA MMA (T=16..inf, K % 128 == 0, padding-free)
    kQ8Tma_32x64_K128    = 3051,
    kQ8Tma_64x32_K64     = 3052,
    kQ8Tma_64x64_K64     = 3053,
    kQ8Tma_64x64_K128    = 3054,
    kQ8Tma_64x96_K64     = 3055,
    kQ8Tma_64x128_K64    = 3056,
    kQ8Tma_64x128_K128   = 3057,
    kQ8Tma_128x64_K64    = 3058,
    // TMA K32 & TMA Prefetch (T=64..inf, runtime-K unrolled!)
    kQ8TmaK32_128x128_R8       = 3061,
    kQ8TmaK32_128x128_R8_Bias  = 3062,
    kQ8TmaK32Pref_128x128_R8   = 3064,
    kQ8TmaPref_64x128_K64_G2   = 3065,
    kQ8TmaPref_32x64_K64       = 3066,
    kQ8TmaPref_64x96_K64_G2    = 3067,
    kQ8TmaPref_64x128_K64      = 3068,
};

struct Q8LaunchArgs {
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

bool dispatch_q8_small(std::uint32_t id, const Q8LaunchArgs& a);
bool dispatch_q8_sliced(std::uint32_t id, const Q8LaunchArgs& a);
bool dispatch_q8_mma(std::uint32_t id, const Q8LaunchArgs& a);
bool dispatch_q8_tma(std::uint32_t id, const Q8LaunchArgs& a);
bool dispatch_q8_tma_k32_pref(std::uint32_t id, const Q8LaunchArgs& a);
bool dispatch_q8_swiglu(std::uint32_t id, const Q8LaunchArgs& a, float clamp_limit,
                        const SwiGluPacketDesc* pkt);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_q8_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::q8
