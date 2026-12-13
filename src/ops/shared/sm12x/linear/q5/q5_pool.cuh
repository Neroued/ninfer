#include "cuda_bridge.h"
#pragma once

#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/split_plan.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x::q5 {

// Stable Q5_G64_FP16 generic pool kernel IDs (8000..8099)
enum Q5KernelId : std::uint32_t {
    // GEMV & DirectSimt (T=1..4)
    kQ5Gemv_R16_W1       = 8001,
    kQ5Direct_R1_T1_W4   = 8002,
    kQ5Direct_R1_T2_W4   = 8003,
    kQ5Direct_R1_T2_W2   = 8004,
    kQ5Direct_R1_T3_W4   = 8005,
    kQ5Direct_R1_T3_W2   = 8006,
    kQ5Direct_R1_T4_W2   = 8007,
    kQ5Direct_R2_T4_W2   = 8008,
    kQ5Direct_R2_T4_W4   = 8009,
    kQ5Direct_R2_T1_W4   = 8010,
    kQ5Direct_R4_T2_W4   = 8011,
    kQ5Direct_R4_T4_W4   = 8012,
    kQ5Direct_R4_T8_W4   = 8013,
    kQ5Direct_R4_T1_W4   = 8014,
    // Sliced-K MMA (T=2..64)
    kQ5Sliced_16x8_W4     = 8021,
    kQ5Sliced_16x16_W2    = 8022,
    kQ5Sliced_16x16_W4    = 8023,
    kQ5Sliced_16x24_W4    = 8024,
    kQ5Sliced_16x32_W4    = 8025,
    kQ5Sliced_32x16_W4    = 8026,
    kQ5Sliced_32x24_W4_PW = 8027,
    kQ5Sliced_32x32_W2    = 8028,
    kQ5Sliced_32x32_W4_S1 = 8029,
    kQ5Sliced_32x32_W4_S2 = 8030,
    kQ5Sliced_32x64_W2_S1 = 8031,
    kQ5Sliced_32x64_W2_S2 = 8032,
    // CpAsync MMA (T=1..inf, universal fallback)
    kQ5Mma_32x32_K64      = 8041,
    kQ5Mma_32x32_K128     = 8042,
    kQ5Mma_32x128_K64     = 8043,
    kQ5Mma_64x96_K128     = 8044,
    kQ5Mma_64x128_K64     = 8045,
    kQ5TmaPref_32x48_K128     = 8061U,
    kQ5TmaPref_32x64_K64      = 8062U,
    kQ5TmaPref_64x96_K128     = 8063U,
    kQ5TmaPref_64x128_K64     = 8064U,
    kQ5TmaPref_128x96_K64     = 8065U,
    kQ5TmaPref_64x256_K64_R16 = 8066U,
    kQ5TmaPref_32x32_K128      = 8067U,
    kQ5TmaPref_64x64_K128      = 8068U,
};

struct Q5LaunchArgs {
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

bool dispatch_q5_small(std::uint32_t id, const Q5LaunchArgs& a);
bool dispatch_q5_sliced(std::uint32_t id, const Q5LaunchArgs& a);
bool dispatch_q5_mma(std::uint32_t id, const Q5LaunchArgs& a);
bool dispatch_q5_tma(std::uint32_t id, const Q5LaunchArgs& a);
bool dispatch_q5_swiglu(std::uint32_t id, const Q5LaunchArgs& a, float clamp_limit);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_q5_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::q5
