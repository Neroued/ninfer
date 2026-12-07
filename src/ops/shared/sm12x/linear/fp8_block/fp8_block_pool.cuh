#pragma once

#include "ops/common/linear/cost_model.h"
#include "ops/common/linear/split_plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace ninfer::ops::sm12x::fp8_block {

// Stable FP8_E4M3FN_BLOCK128X128_FP32 generic pool kernel IDs (6000..6099)
enum Fp8BlockKernelId : std::uint32_t {
    // A16 SIMT (T=1..4)
    kFp8BlockSimt_T1_W8       = 6001,
    kFp8BlockSimt_T2_W4       = 6002,
    kFp8BlockSimt_T2_W8       = 6003,
    kFp8BlockSimt_T4_W8       = 6004,
    // A16 Sliced-K MMA (T=1..32)
    kFp8BlockSliced_8x2_KW16  = 6011,
    kFp8BlockSliced_8x8_KW8_256 = 6012,
    kFp8BlockSliced_16x8_KW4  = 6013,
    kFp8BlockSliced_16x8_KW8  = 6014,
    kFp8BlockSliced_16x16_KW4 = 6015,
    kFp8BlockSliced_32x16_KW4 = 6016,
    // A16 MMA (T=1..inf, universal fallback K % 128 == 0)
    kFp8BlockMma_16x16_K128   = 6021,
    kFp8BlockMma_16x32_K128   = 6022,
    kFp8BlockMma_32x16_K128   = 6023,
    kFp8BlockMma_32x32_K128   = 6024,
    kFp8BlockMma_48x32_K128   = 6025,
    kFp8BlockMma_48x64_K128   = 6026,
    kFp8BlockMma_64x32_K128   = 6027,
    kFp8BlockMma_64x64_K128   = 6028,
    kFp8BlockMma_96x64_K128   = 6029,
    kFp8BlockMma_128x64_K128  = 6030,
    // A16 TMA MMA (K % 128 == 0)
    kFp8BlockTma_64x64_K128_RG8   = 6041,
    kFp8BlockTma_128x64_K128_RG8  = 6042,
    kFp8BlockTma_128x128_K64_S3   = 6043,
    kFp8BlockTma_128x128_K128_RG2 = 6044,
    kFp8BlockTma_128x128_K128_RG8 = 6045,
};

struct Fp8BlockLaunchArgs {
    const __nv_bfloat16* x        = nullptr;
    const std::uint8_t* codes     = nullptr;
    const float* scales           = nullptr;
    __nv_bfloat16* out            = nullptr;
    common::LinearSplitPlan split{};
    bool is_split                 = false;
    const __nv_bfloat16* bias     = nullptr;
    const __nv_bfloat16* residual = nullptr;
    std::int32_t residual_ld      = 0;
    std::int32_t m                = 0;
    std::int32_t n                = 0;
    std::int32_t k                = 0;
    cudaStream_t stream           = nullptr;
};

bool dispatch_fp8_block_a16(std::uint32_t id, const Fp8BlockLaunchArgs& a);
bool dispatch_fp8_block_tma(std::uint32_t id, const Fp8BlockLaunchArgs& a);

[[nodiscard]] std::span<const common::KernelDescriptor> default_fp8_block_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::fp8_block
