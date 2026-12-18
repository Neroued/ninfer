#include "cuda_bridge.h"
#pragma once

#include "ninfer/core/execution_arena.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/split_plan.h"
#include "common/numeric/math.h"
#include "shared/sm12x/linear/core/tile_scheduler.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ninfer::ops::sm12x { struct SwiGluPacketDesc; }

namespace ninfer::ops::sm12x::mxfp8 {

struct Mxfp8A8Workspace {
    std::uint8_t* codes  = nullptr;
    std::uint8_t* scales = nullptr;
};

inline std::size_t mxfp8_a8_padded_tokens(std::int32_t tokens, std::int32_t alignment = 1) {
    if (tokens <= 0 || alignment <= 0) {
        throw std::invalid_argument("MXFP8 A8: invalid tokens or alignment");
    }
    return ((static_cast<std::size_t>(tokens) + static_cast<std::size_t>(alignment) - 1ULL) /
            static_cast<std::size_t>(alignment)) *
           static_cast<std::size_t>(alignment);
}

inline std::size_t mxfp8_a8_code_bytes(std::int32_t tokens, std::int32_t k,
                                       std::int32_t token_align = 1) {
    if (tokens <= 0 || k <= 0 || (k % 32) != 0) {
        throw std::invalid_argument("MXFP8 A8: invalid tokens or K (requires K % 32 == 0)");
    }
    return mxfp8_a8_padded_tokens(tokens, token_align) * static_cast<std::size_t>(k);
}

inline std::size_t mxfp8_a8_scale_bytes(std::int32_t tokens, std::int32_t k,
                                        std::int32_t token_align = 1) {
    if (tokens <= 0 || k <= 0 || (k % 32) != 0) {
        throw std::invalid_argument("MXFP8 A8: invalid tokens or K (requires K % 32 == 0)");
    }
    return mxfp8_a8_padded_tokens(tokens, token_align) * (static_cast<std::size_t>(k) / 32ULL);
}

inline std::size_t mxfp8_a8_packet_bytes(std::int32_t tokens, std::int32_t k) {
    return common::align_up<256>(mxfp8_a8_code_bytes(tokens, k, 1)) +
           common::align_up<256>(mxfp8_a8_scale_bytes(tokens, k, 1));
}

inline Mxfp8A8Workspace bind_mxfp8_a8_packet_storage(MemorySpan storage, std::int32_t tokens,
                                                     std::int32_t k) {
    const std::size_t cb = common::align_up<256>(mxfp8_a8_code_bytes(tokens, k, 1));
    const std::size_t sb = mxfp8_a8_scale_bytes(tokens, k, 1);
    if (!storage.data || storage.bytes < cb + sb) {
        throw std::invalid_argument("MXFP8 A8 packet storage too small");
    }
    auto* base = reinterpret_cast<std::uint8_t*>(storage.data);
    return {base, base + cb};
}

inline Mxfp8A8Workspace allocate_mxfp8_a8_workspace(WorkspaceArena& arena, std::int32_t tokens,
                                                    std::int32_t k) {
    const auto codes  = arena.alloc_bytes(mxfp8_a8_code_bytes(tokens, k, 1), 256);
    const auto scales = arena.alloc_bytes(mxfp8_a8_scale_bytes(tokens, k, 1), 256);
    return {reinterpret_cast<std::uint8_t*>(codes.data),
            reinterpret_cast<std::uint8_t*>(scales.data)};
}

// Stable MXFP8 generic pool kernel IDs (5000..5099)
enum Mxfp8KernelId : std::uint32_t {
    // A16 SIMT (T=1..4)
    kMxfp8A16Simt_T1_W8        = 5001,
    kMxfp8A16Simt_T4_W8        = 5002,
    // A16 Sliced-K MMA (T=1..32)
    kMxfp8A16Sliced_8x1_KW16   = 5011,
    kMxfp8A16Sliced_8x2_KW8    = 5012,
    kMxfp8A16Sliced_8x4_KW8    = 5013,
    kMxfp8A16Sliced_8x4_KW8_K256 = 5014,
    kMxfp8A16Sliced_8x8_KW8    = 5015,
    kMxfp8A16Sliced_16x8_KW4   = 5016,
    kMxfp8A16Sliced_16x8_KW8   = 5017,
    kMxfp8A16Sliced_16x16_KW2  = 5018,
    kMxfp8A16Sliced_16x16_KW4  = 5019,
    kMxfp8A16Sliced_32x8_KW4   = 5020,
    kMxfp8A16Sliced_32x16_KW4  = 5021,
    kMxfp8A16Sliced_32x32_KW4  = 5022,
    kMxfp8A16Sliced_8x4_KW8_K256_S1 = 5024,
    kMxfp8A16Sliced_8x8_KW8_K256 = 5025,
    kMxfp8A16Sliced_8x2_KW8_K256 = 5026,
    // A16 MMA (T=1..inf, universal fallback K % 128 == 0 + A16Only engine)
    kMxfp8A16Mma_32x8_K128     = 5031,
    kMxfp8A16Mma_32x32_K128    = 5032,
    kMxfp8A16Mma_64x16_K128    = 5033,
    kMxfp8A16Mma_64x32_K128    = 5034,
    kMxfp8A16Mma_64x64_K128    = 5035,
    kMxfp8A16Mma_64x128_K128   = 5036,
    // A8 MMA (MXFP8 Tensor Core, K % 128 == 0)
    kMxfp8A8Mma_32x8_K128    = 5040,

    kMxfp8A8Mma_32x32_K128     = 5041,
    kMxfp8A8Mma_64x64_K128     = 5042,
    // A8 TMA MMA (MXFP8 Tensor Core + UE8M0 TMA scales, K % 128/256 == 0)
    kMxfp8A8Tma_16x64_K256     = 5051,
    kMxfp8A8Tma_32x32_K256     = 5052,
    kMxfp8A8Tma_32x128_K256    = 5053,
    kMxfp8A8Tma_48x64_K256     = 5054,
    kMxfp8A8Tma_64x64_K128_S2  = 5055,
    kMxfp8A8Tma_64x64_K128_S3  = 5056,
    kMxfp8A8Tma_64x64_K256     = 5057,
    kMxfp8A8Tma_64x128_K128_S3 = 5058,
    kMxfp8A8Tma_128x64_K128_S3 = 5059,
    kMxfp8A8Tma_128x128_K128_S2 = 5060,
    kMxfp8A8Tma_128x128_K128_RG8 = 5061,
    kMxfp8A8Tma_128x192_K128   = 5062,
    kMxfp8A8Tma_192x128_K128 = 5064,
    kMxfp8A8Tma_128x128_K128_S3_LDG = 5066,
    kMxfp8A8Tma_256x96_K128_S2_LDG  = 5067,
    kMxfp8A8Tma_96x256_K128_S2_LDG  = 5068,
    kMxfp8A8Tma_192x128_K128_S2_LDG = 5069,
    kMxfp8A8Tma_128x192_K128_S2_LDG = 5070,
    kMxfp8A8Tma_128x128_K128_W64 = 5071,
    kMxfp8A8Tma_32x64_K128_S2    = 5072,
    kMxfp8A8Tma_32x128_K128_S2   = 5073,
    kMxfp8A8Tma_128x256_K64_S3   = 5074,
    kMxfp8A8Tma_256x128_K64_S3   = 5075,
    kMxfp8A8Tma_96x128_K64_S3    = 5076,
    kMxfp8A8Tma_128x128_K64_S3   = 5077,
};

struct Mxfp8LaunchArgs {
    const __nv_bfloat16* x        = nullptr;
    const std::uint8_t* codes     = nullptr;
    const std::uint8_t* scales    = nullptr;
    __nv_bfloat16* out            = nullptr;
    common::LinearSplitPlan split{};
    bool is_split                 = false;
    const __nv_bfloat16* bias     = nullptr;
    const __nv_bfloat16* residual = nullptr;
    std::int32_t residual_ld      = 0;
    Mxfp8A8Workspace a8_ws{};
    bool a8_prequantized          = false;
    std::int32_t m                = 0;
    std::int32_t n                = 0;
    std::int32_t k                = 0;
    int device_id                 = 0;
    cudaStream_t stream           = nullptr;
    float* split_partials         = nullptr;
    RuntimeTileSchedule sched{};
};

void launch_mxfp8_a8_quantize_bf16(const __nv_bfloat16* x, std::int32_t k, std::int32_t tokens,
                                   Mxfp8A8Workspace out, cudaStream_t stream);

bool dispatch_mxfp8_a16(std::uint32_t id, const Mxfp8LaunchArgs& a);
bool dispatch_mxfp8_a8_mma(std::uint32_t id, const Mxfp8LaunchArgs& a);
bool dispatch_mxfp8_a8_tma(std::uint32_t id, const Mxfp8LaunchArgs& a);
bool dispatch_mxfp8_swiglu(std::uint32_t id, const Mxfp8LaunchArgs& a, float clamp_limit,
                           const SwiGluPacketDesc* pkt);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_mxfp8_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::mxfp8
