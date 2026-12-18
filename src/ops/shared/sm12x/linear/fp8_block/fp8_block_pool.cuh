#include "cuda_bridge.h"
#pragma once

#include "ninfer/core/execution_arena.h"
#include "shared/sm12x/linear/core/cost_model.h"
#include "shared/sm12x/linear/core/registry.h"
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

namespace ninfer::ops::sm12x::fp8_block {

struct Fp8BlockA8Workspace {
    std::uint8_t* codes = nullptr; // [tokens, k] E4M3FN
    float* scales       = nullptr; // [k / 128, tokens] FP32 (coalesced across tokens per K128 block)
};

inline std::size_t fp8_block_a8_code_bytes(std::int32_t tokens, std::int32_t k) {
    if (tokens <= 0 || k <= 0 || (k % 128) != 0) {
        throw std::invalid_argument("FP8_BLOCK A8: invalid tokens or K (requires K % 128 == 0)");
    }
    return static_cast<std::size_t>(tokens) * static_cast<std::size_t>(k);
}

inline std::size_t fp8_block_a8_scale_bytes(std::int32_t tokens, std::int32_t k) {
    if (tokens <= 0 || k <= 0 || (k % 128) != 0) {
        throw std::invalid_argument("FP8_BLOCK A8: invalid tokens or K (requires K % 128 == 0)");
    }
    return static_cast<std::size_t>(k / 128) * static_cast<std::size_t>(tokens) * sizeof(float);
}

inline std::size_t fp8_block_a8_packet_bytes(std::int32_t tokens, std::int32_t k) {
    return common::align_up<256>(fp8_block_a8_code_bytes(tokens, k)) +
           common::align_up<256>(fp8_block_a8_scale_bytes(tokens, k));
}

inline Fp8BlockA8Workspace bind_fp8_block_a8_packet_storage(MemorySpan storage, std::int32_t tokens,
                                                            std::int32_t k) {
    const std::size_t cbytes = common::align_up<256>(fp8_block_a8_code_bytes(tokens, k));
    const std::size_t sbytes = common::align_up<256>(fp8_block_a8_scale_bytes(tokens, k));
    if (!storage.data || storage.bytes < cbytes + sbytes) {
        throw std::invalid_argument("FP8_BLOCK A8: insufficient packet storage");
    }
    return Fp8BlockA8Workspace{
        .codes  = reinterpret_cast<std::uint8_t*>(storage.data),
        .scales = reinterpret_cast<float*>(storage.subspan(cbytes, sbytes).data),
    };
}

inline Fp8BlockA8Workspace allocate_fp8_block_a8_workspace(WorkspaceArena& ws, std::int32_t tokens,
                                                           std::int32_t k) {
    const std::size_t cbytes = common::align_up<256>(fp8_block_a8_code_bytes(tokens, k));
    const std::size_t sbytes = common::align_up<256>(fp8_block_a8_scale_bytes(tokens, k));
    return Fp8BlockA8Workspace{
        .codes  = reinterpret_cast<std::uint8_t*>(ws.alloc_bytes(cbytes, 256).data),
        .scales = reinterpret_cast<float*>(ws.alloc_bytes(sbytes, 256).data),
    };
}

void launch_fp8_block_a8_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                                  Fp8BlockA8Workspace workspace, cudaStream_t stream);

// Stable FP8_E4M3FN_BLOCK128X128_FP32 generic pool kernel IDs (6000..6099)
enum Fp8BlockKernelId : std::uint32_t {
    // A16 SIMT (T=1..4)
    kFp8BlockSimt_T1_W8         = 6001,
    kFp8BlockSimt_T2_W4         = 6002,
    kFp8BlockSimt_T2_W8         = 6003,
    kFp8BlockSimt_T4_W8         = 6004,
    // A16 Sliced-K MMA (T=1..32)
    kFp8BlockSliced_8x2_KW16    = 6011,
    kFp8BlockSliced_8x8_KW8_256 = 6012,
    kFp8BlockSliced_16x8_KW4    = 6013,
    kFp8BlockSliced_16x8_KW8    = 6014,
    kFp8BlockSliced_16x16_KW4   = 6015,
    kFp8BlockSliced_32x16_KW4   = 6016,
    // A16 MMA (T=1..inf, universal fallback K % 128 == 0)
    kFp8BlockMma_16x16_K128     = 6021,
    kFp8BlockMma_16x32_K128     = 6022,
    kFp8BlockMma_32x16_K128     = 6023,
    kFp8BlockMma_32x32_K128     = 6024,
    kFp8BlockMma_48x32_K128     = 6025,
    kFp8BlockMma_48x64_K128     = 6026,
    kFp8BlockMma_64x32_K128     = 6027,
    kFp8BlockMma_64x64_K128     = 6028,
    kFp8BlockMma_96x64_K128     = 6029,
    kFp8BlockMma_128x64_K128    = 6030,
    // A16 TMA MMA (K % 128 == 0, runtime dynamic Raster)
    kFp8BlockTma_64x64_K128_RG8   = 6041,
    kFp8BlockTma_128x64_K128_RG8  = 6042,
    kFp8BlockTma_128x128_K64_S3   = 6043,
    kFp8BlockTma_128x128_K128_RG8 = 6045,
    // A8 FP8 TMA MMA (unit-scale MXFP8 MMA, 838-1012 TF on 5090 / 250 TF on Spark, K % 128 == 0)
    kFp8BlockA8Tma_64x32_K128_S3   = 6051,
    kFp8BlockA8Tma_64x64_K128_S3   = 6052,
    kFp8BlockA8Tma_128x64_K128_S2  = 6053,
    kFp8BlockA8Tma_64x128_K128_S2  = 6054,
    kFp8BlockA8Tma_128x128_K128_S2 = 6055,
    kFp8BlockA8Tma_128x128_K128_S3 = 6056,
    kFp8BlockA8Tma_192x96_K128_S2  = 6057,
    kFp8BlockA8Tma_128x144_K128_S2 = 6058,
    kFp8BlockA8Tma_192x128_K128_S2 = 6059,
    kFp8BlockA8Tma_128x192_K128_S2 = 6060,
    kFp8BlockA8Tma_32x64_K128_S3   = 6061,
    kFp8BlockA8Tma_32x128_K128_S2  = 6062,
};

struct Fp8BlockLaunchArgs {
    const __nv_bfloat16* x        = nullptr;
    const std::uint8_t* codes     = nullptr;
    const void* scales            = nullptr;
    bool scale_is_bf16            = false;
    __nv_bfloat16* out            = nullptr;
    common::LinearSplitPlan split{};
    bool is_split                 = false;
    const __nv_bfloat16* bias     = nullptr;
    const __nv_bfloat16* residual = nullptr;
    std::int32_t residual_ld      = 0;
    std::int32_t m                = 0;
    std::int32_t n                = 0;
    std::int32_t k                = 0;
    int device_id                 = 0;
    cudaStream_t stream           = nullptr;
    Fp8BlockA8Workspace a8_ws{};
    bool a8_prequantized          = false;
    float* split_partials         = nullptr;
    RuntimeTileSchedule sched{};
};

bool dispatch_fp8_block_a16(std::uint32_t id, const Fp8BlockLaunchArgs& a);
bool dispatch_fp8_block_tma(std::uint32_t id, const Fp8BlockLaunchArgs& a);
bool dispatch_fp8_block_a8_tma(std::uint32_t id, const Fp8BlockLaunchArgs& a);
bool dispatch_fp8_block_swiglu(std::uint32_t id, const Fp8BlockLaunchArgs& a, float clamp_limit,
                               const SwiGluPacketDesc* pkt);

[[nodiscard]] sm12x::OccLadder probe_fp8_block_swiglu_occ(const sm12x::KernelDescriptor& d);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_fp8_block_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::fp8_block
