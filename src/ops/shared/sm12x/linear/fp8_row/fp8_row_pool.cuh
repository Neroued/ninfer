#include "cuda_bridge.h"
#pragma once

#include "ninfer/core/execution_arena.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"
#include "common/linear/split_plan.h"
#include "common/numeric/math.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::ops::sm12x { struct SwiGluPacketDesc; }

namespace ninfer::ops::sm12x::fp8_row {

struct Fp8A8Workspace {
    std::uint8_t* codes = nullptr;
    float* scales       = nullptr;
    float* partials     = nullptr;
};

inline std::size_t fp8_a8_code_bytes(std::int32_t tokens, std::int32_t k) {
    if (tokens <= 0 || k <= 0 || (k % 32) != 0) {
        throw std::invalid_argument("FP8 A8: invalid tokens or K (requires K % 32 == 0)");
    }
    return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k);
}

inline std::size_t fp8_a8_scale_bytes(std::int32_t tokens) {
    if (tokens <= 0) { throw std::invalid_argument("FP8 A8: tokens must be positive"); }
    return static_cast<std::size_t>(tokens) * sizeof(float);
}

inline std::size_t fp8_a8_packet_bytes(std::int32_t tokens, std::int32_t k) {
    return common::align_up<256>(fp8_a8_code_bytes(tokens, k)) +
           common::align_up<256>(fp8_a8_scale_bytes(tokens));
}

inline Fp8A8Workspace bind_fp8_a8_packet_storage(MemorySpan storage, std::int32_t tokens,
                                                 std::int32_t k) {
    const std::size_t cb = common::align_up<256>(fp8_a8_code_bytes(tokens, k));
    const std::size_t sb = fp8_a8_scale_bytes(tokens);
    if (!storage.data || storage.bytes < cb + sb) {
        throw std::invalid_argument("FP8 A8 packet storage too small");
    }
    auto* base = reinterpret_cast<std::uint8_t*>(storage.data);
    return {base, reinterpret_cast<float*>(base + cb), nullptr};
}

inline Fp8A8Workspace allocate_fp8_a8_workspace(WorkspaceArena& arena, std::int32_t tokens,
                                                std::int32_t k, std::size_t partial_bytes = 0) {
    const auto codes  = arena.alloc_bytes(fp8_a8_code_bytes(tokens, k), 256);
    const auto scales = arena.alloc_bytes(fp8_a8_scale_bytes(tokens), 256);
    float* partials =
        partial_bytes ? reinterpret_cast<float*>(arena.alloc_bytes(partial_bytes, 256).data)
                      : nullptr;
    return {reinterpret_cast<std::uint8_t*>(codes.data), reinterpret_cast<float*>(scales.data),
            partials};
}

// Stable FP8_E4M3FN_ROW_BF16 generic pool kernel IDs (4000..4099)
enum Fp8RowKernelId : std::uint32_t {
    // A16 GEMV (T=1)
    kFp8RowA16Gemv_W8_R2_V8          = 4001,
    kFp8RowA16Gemv_W4_R4_V16         = 4002,
    kFp8RowA16Gemv_W4_R2_V8          = 4003,
    kFp8RowA16Gemv_W2_R2_V8          = 4004,
    kFp8RowA16SplitKGemv_R4_KW4_V8   = 4005,
    kFp8RowA16SplitKGemv_R4_KW2_V16  = 4006,
    // A16 SIMT (T=2..4)
    kFp8RowA16Simt_T2_W4     = 4011,
    kFp8RowA16Simt_T4_W4     = 4012,
    // A16 Sliced-K MMA (T=2..64)
    kFp8RowA16Sliced_T8_KW4  = 4021,
    kFp8RowA16Sliced_T8_KW8  = 4022,
    kFp8RowA16Sliced_T8_KW16 = 4023,
    kFp8RowA16Sliced_T16_KW2 = 4024,
    kFp8RowA16Sliced_T16_KW4 = 4025,
    kFp8RowA16Sliced_T16_KW8 = 4026,
    kFp8RowA16Sliced_T32_KW4 = 4027,
    kFp8RowA16Sliced_T32_KW8 = 4028,
    kFp8RowA16Sliced_T64_KW2 = 4029,
    // A16 MMA (T=1..inf, universal fallback for K % 64 == 0)
    kFp8RowA16Mma_32x32_K64  = 4031,
    kFp8RowA16Mma_32x64_K128 = 4032,
    kFp8RowA16Mma_64x32_K128 = 4033,
    kFp8RowA16Mma_64x64_K64  = 4034,
    kFp8RowA16Mma_64x64_K128 = 4035,
    kFp8RowA16Mma_64x96_K64  = 4036,
    kFp8RowA16Mma_64x96_K128 = 4037,
    kFp8RowA16Mma_64x128_K64 = 4038,
    kFp8RowA16Mma_128x64_K64 = 4039,
    // A8 MMA (FP8 Tensor Core, K % 64/128 == 0)
    kFp8RowA8Mma_T32_R64_K64   = 4041,
    kFp8RowA8Mma_T32_R64_K128  = 4042,
    kFp8RowA8Mma_T64_R128_K128 = 4043,
    kFp8RowA8Mma_T128_R128_K128 = 4044,
    // A8 TMA MMA (FP8 Tensor Core, K % 128 == 0)
    kFp8RowA8Tma_T32_R64_K128    = 4051,
    kFp8RowA8Tma_T64_R128_K128_S2 = 4052,
    kFp8RowA8Tma_T64_R128_K128_S3 = 4053,
    kFp8RowA8Tma_T64_R256_K128    = 4054,
    kFp8RowA8Tma_T96_R256_K128    = 4055,
    kFp8RowA8Tma_T128_R128_K128   = 4056,
    kFp8RowA8Tma_T128_R256_K128   = 4057,
    kFp8RowA8Tma_T192_R128_K128   = 4058,
    kFp8RowA8Tma_T256_R128_K128   = 4059,
    // A8 TMA Tail-Wave Split-K (runtime sm_count!)
    kFp8RowA8Tma_T64_R128_SK  = 4061,
    kFp8RowA8Tma_T128_R128_SK = 4062,
    kFp8RowA8Tma_T128_R256_SK = 4063,
    kFp8RowA8Tma_T192_R128_SK = 4064,
    kFp8RowA8Tma_T256_R128_SK = 4065,
};

inline constexpr std::size_t fp8_row_tma_split_partial_bytes(std::uint32_t id,
                                                             std::int32_t sm_count) noexcept {
    const std::size_t sm = static_cast<std::size_t>(sm_count);
    switch (id) {
    case kFp8RowA8Tma_T64_R128_SK:  return sm * 64ULL * 128ULL * sizeof(float);
    case kFp8RowA8Tma_T128_R128_SK: return sm * 128ULL * 128ULL * sizeof(float);
    case kFp8RowA8Tma_T128_R256_SK: return sm * 128ULL * 256ULL * sizeof(float);
    case kFp8RowA8Tma_T192_R128_SK: return sm * 192ULL * 128ULL * sizeof(float);
    case kFp8RowA8Tma_T256_R128_SK: return sm * 256ULL * 128ULL * sizeof(float);
    default: return 0;
    }
}

struct Fp8RowLaunchArgs {
    const __nv_bfloat16* x        = nullptr;
    const std::uint8_t* codes     = nullptr;
    const __nv_bfloat16* scales   = nullptr;
    __nv_bfloat16* out            = nullptr;
    common::LinearSplitPlan split{};
    bool is_split                 = false;
    const __nv_bfloat16* bias     = nullptr;
    const __nv_bfloat16* residual = nullptr;
    std::int32_t residual_ld      = 0;
    Fp8A8Workspace a8_ws{};
    bool a8_prequantized          = false;
    std::int32_t m                = 0;
    std::int32_t n                = 0;
    std::int32_t k                = 0;
    std::int32_t sm_count         = 170;
    int device_id                 = 0;
    cudaStream_t stream           = nullptr;
    common::RasterPlan raster{};
    RuntimeTileSchedule sched{};
};

void launch_fp8_a8_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                            Fp8A8Workspace workspace, cudaStream_t stream);

bool dispatch_fp8_row_a16_small(std::uint32_t id, const Fp8RowLaunchArgs& a);
bool dispatch_fp8_row_a16_mma(std::uint32_t id, const Fp8RowLaunchArgs& a);
bool dispatch_fp8_row_a8_mma(std::uint32_t id, const Fp8RowLaunchArgs& a);
bool dispatch_fp8_row_a8_tma(std::uint32_t id, const Fp8RowLaunchArgs& a);
bool dispatch_fp8_row_swiglu(std::uint32_t id, const Fp8RowLaunchArgs& a, float clamp_limit,
                             const SwiGluPacketDesc* pkt);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_fp8_row_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::fp8_row
