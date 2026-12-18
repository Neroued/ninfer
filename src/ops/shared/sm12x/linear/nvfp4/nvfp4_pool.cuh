#include "cuda_bridge.h"
#pragma once

#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/linear/core/cost_model.h"
#include "common/linear/split_plan.h"
#include "common/numeric/math.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC__)
#include <cuda.h>
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace ninfer::ops::sm12x { struct SwiGluPacketDesc; }

namespace ninfer::ops::sm12x::nvfp4 {

inline constexpr int kNvfp4ScaleTileGroups = 16;

enum class Nvfp4ScaleLayout : std::uint8_t {
    RowMajor = 0,
    Tiled128 = 1,
    Tiled256 = 2,
};

template <Nvfp4ScaleLayout Layout>
inline constexpr int kNvfp4ScaleTileTokens = Layout == Nvfp4ScaleLayout::Tiled128   ? 128
                                             : Layout == Nvfp4ScaleLayout::Tiled256 ? 256
                                                                                    : 1;

inline constexpr int nvfp4_scale_tile_tokens(Nvfp4ScaleLayout layout) noexcept {
    return layout == Nvfp4ScaleLayout::Tiled128   ? 128
           : layout == Nvfp4ScaleLayout::Tiled256 ? 256
                                                  : 1;
}

inline constexpr int nvfp4_a4_padded_tokens(int tokens,
                                            Nvfp4ScaleLayout layout = Nvfp4ScaleLayout::Tiled256) noexcept {
    const int tile = nvfp4_scale_tile_tokens(layout);
    return ((tokens + tile - 1) / tile) * tile;
}

struct Nvfp4A4Workspace {
    std::uint8_t* codes       = nullptr;
    std::uint8_t* scales      = nullptr;
    std::size_t scale_bytes   = 0;
    float* partials           = nullptr;
    std::size_t partial_bytes = 0;
};

inline std::size_t nvfp4_a4_code_bytes(std::int32_t tokens, std::int32_t k) {
    if (tokens <= 0 || k <= 0 || (k % 64) != 0) {
        throw std::invalid_argument("NVFP4 A4: invalid tokens or K (requires K % 64 == 0)");
    }
    return static_cast<std::size_t>(tokens) * (static_cast<std::size_t>(k) / 2ULL);
}

inline std::size_t nvfp4_a4_scale_bytes(std::int32_t tokens, std::int32_t k,
                                        Nvfp4ScaleLayout layout = Nvfp4ScaleLayout::Tiled256) {
    if (tokens <= 0 || k <= 0 || (k % 64) != 0) {
        throw std::invalid_argument("NVFP4 A4: invalid tokens or K (requires K % 64 == 0)");
    }
    return static_cast<std::size_t>(nvfp4_a4_padded_tokens(tokens, layout)) *
           (static_cast<std::size_t>(k) / 16ULL);
}

inline std::size_t nvfp4_a4_packet_bytes(std::int32_t tokens, std::int32_t k,
                                         Nvfp4ScaleLayout layout = Nvfp4ScaleLayout::Tiled256) {
    const std::size_t cb = common::align_up<256>(nvfp4_a4_code_bytes(tokens, k));
    const std::size_t sb = common::align_up<256>(nvfp4_a4_scale_bytes(tokens, k, layout));
    return cb + sb;
}

inline std::size_t nvfp4_a4_split_k_partial_bytes(std::int32_t rows, std::int32_t tokens,
                                                  std::int32_t partitions) {
    if (rows <= 0 || tokens <= 0 || partitions <= 1) { return 0; }
    return static_cast<std::size_t>(partitions) * static_cast<std::size_t>(rows) *
           static_cast<std::size_t>(tokens) * sizeof(float);
}

inline Nvfp4A4Workspace bind_nvfp4_a4_packet_storage(MemorySpan storage, std::int32_t tokens,
                                                     std::int32_t k, Nvfp4ScaleLayout layout) {
    const std::size_t cb = common::align_up<256>(nvfp4_a4_code_bytes(tokens, k));
    const std::size_t sb = nvfp4_a4_scale_bytes(tokens, k, layout);
    if (!storage.data || storage.bytes < cb + sb) {
        throw std::invalid_argument("NVFP4 A4 packet storage too small");
    }
    auto* base = reinterpret_cast<std::uint8_t*>(storage.data);
    return {base, base + cb, sb, nullptr, 0};
}

inline Nvfp4A4Workspace allocate_nvfp4_a4_workspace(WorkspaceArena& arena, std::int32_t tokens,
                                                    std::int32_t k, Nvfp4ScaleLayout layout,
                                                    std::size_t partial_bytes = 0) {
    const std::size_t cb = nvfp4_a4_code_bytes(tokens, k);
    const std::size_t sb = nvfp4_a4_scale_bytes(tokens, k, layout);
    const auto codes     = arena.alloc_bytes(cb, 256);
    const auto scales    = arena.alloc_bytes(sb, 256);
    float* partials =
        partial_bytes ? reinterpret_cast<float*>(arena.alloc_bytes(partial_bytes, 256).data)
                      : nullptr;
    return {reinterpret_cast<std::uint8_t*>(codes.data),
            reinterpret_cast<std::uint8_t*>(scales.data), sb, partials, partial_bytes};
}

// Stable NVFP4 (+ NVFP4_MUL) generic pool kernel IDs (2000..2099)
enum Nvfp4KernelId : std::uint32_t {
    // A16 GEMV (T=1)
    kNvfp4A16Gemv_W4_R2_V16_Staged = 2001,
    kNvfp4A16Gemv_W8_R2_V16_Staged = 2002,
    kNvfp4A16Gemv_W8_R4_V16_Staged = 2003,
    kNvfp4A16Gemv_W4_R4_V16_Direct = 2004,
    kNvfp4A16Gemv_W4_R2_V8_Direct  = 2005, // works for K % 256 == 0
    kNvfp4A16Gemv_W8_R2_V16_Stream = 2006, // streaming code cache (Spark large-N)
    // A16 SIMT (T=2..4)
    kNvfp4A16Simt_T2_W8_R2_Shared  = 2011,
    kNvfp4A16Simt_T2_W4_R2_Packed  = 2012,
    kNvfp4A16Simt_T4_W8_R2_Shared  = 2013,
    kNvfp4A16Simt_T4_W4_R2_Packed  = 2014,
    kNvfp4A16Simt_T2_R4_W2_Staged  = 2015, // T=2 decode pair StagedRaw
    // A16 Sliced-K MMA (T=2..64)
    kNvfp4A16Sliced_T8_KW16        = 2021,
    kNvfp4A16Sliced_T8_KW8         = 2022,
    kNvfp4A16Sliced_T8_KW8_Vec     = 2028, // VectorCodes=true
    kNvfp4A16Sliced_T16_KW16       = 2023,
    kNvfp4A16Sliced_T16_KW8        = 2024,
    kNvfp4A16Sliced_T16_KW4        = 2029,
    kNvfp4A16Sliced_T32_KW8        = 2025,
    kNvfp4A16Sliced_T32_KW4        = 2026,
    kNvfp4A16Sliced_T64_KW2        = 2027,
    // A16 MMA (T=1..inf, universal K % 64 == 0 fallback + RegisterWeights=true NVFP4_MUL large-T!)
    kNvfp4A16Mma_32x32_K64         = 2031,
    kNvfp4A16Mma_32x32_K128_RegW   = 2032,
    kNvfp4A16Mma_32x64_K128        = 2033,    kNvfp4A16Mma_64x24_K128_RegW = 2056,

    kNvfp4A16Mma_64x32_K128_RegW   = 2038,
    kNvfp4A16Mma_64x64_K64         = 2034,
    kNvfp4A16Mma_64x64_K128_RegW   = 2035,
    kNvfp4A16Mma_64x96_K64_RegW    = 2039,
    kNvfp4A16Mma_64x128_K64_RegW   = 2036,
    kNvfp4A16Mma_64x128_K64_RG8    = 2040,
    kNvfp4A16Mma_128x128_K64_RegW  = 2037,
    // A4 MMA (RowMajor scales, PDL-chained, K % 64/128/256/512 == 0)
    kNvfp4A4Mma_T16_R128_K256      = 2041,
    kNvfp4A4Mma_T32_R128_K256      = 2042,
    kNvfp4A4Mma_T64_R128_K256      = 2043,
    kNvfp4A4Mma_T128_R128_K256_S2  = 2044,
    kNvfp4A4Mma_T128_R128_K256_Res = 2045,
    kNvfp4A4Mma_T32_R128_K64       = 2046,
    kNvfp4A4Mma_T64_R128_K128      = 2047,
    kNvfp4A4Mma_T16_R64_K512       = 2048,
    kNvfp4A4Mma_T32_R64_K256       = 2049,
    kNvfp4A4Mma_T64_R64_K256       = 2050,
    // A4 TMA MMA (RowMajor / Tiled128 / Tiled256 scales, K % 256 == 0, L2_128B, runtime Split-K)
    kNvfp4A4Tma_T128_R128_K256     = 2051,
    kNvfp4A4Tma_T256_R128_K256     = 2052,
    // Deprecated fixed Split-K aliases retained for hub compile compatibility only;
    // all Split-K (Uniform + TailWave) is unified via runtime SplitKPlan.
    kNvfp4A4Tma_T128_R128_K256_SK2 = 2053,
    kNvfp4A4Tma_T128_R128_K256_SK4 = 2054,
    kNvfp4A4Tma_T256_R128_K256_SK2 = 2055,
    kNvfp4A4Tma_T64_R128_K256      = 2057,
    kNvfp4A4Tma_T128_R256_K256     = 2058,
    kNvfp4A4Tma_T64_R64_K256       = 2059,
    kNvfp4A4Tma_T128_R64_K256      = 2060,
    kNvfp4A4Tma_T128_R128_K256_T256 = 2061,
    kNvfp4A4Tma_T128_R128_K256_RM   = 2062,
};

inline constexpr Nvfp4ScaleLayout nvfp4_required_scale_layout(std::uint32_t kernel_id) noexcept {
    switch (kernel_id) {
    case kNvfp4A4Tma_T128_R128_K256:
    case kNvfp4A4Tma_T128_R128_K256_SK2:
    case kNvfp4A4Tma_T128_R128_K256_SK4: return Nvfp4ScaleLayout::Tiled128;
    case kNvfp4A4Tma_T256_R128_K256:
    case kNvfp4A4Tma_T256_R128_K256_SK2:
    case kNvfp4A4Tma_T128_R256_K256:
    case kNvfp4A4Tma_T128_R64_K256:
    case kNvfp4A4Tma_T128_R128_K256_T256: return Nvfp4ScaleLayout::Tiled256;
    case kNvfp4A4Tma_T64_R128_K256:
    case kNvfp4A4Tma_T64_R64_K256:
    case kNvfp4A4Tma_T128_R128_K256_RM:
    default: return Nvfp4ScaleLayout::RowMajor;
    }
}

inline constexpr std::int32_t nvfp4_tma_split_partitions(std::uint32_t) noexcept {
    return 1;
}

struct Nvfp4LaunchArgs {
    const __nv_bfloat16* x        = nullptr;
    const std::uint8_t* codes     = nullptr;
    const std::uint8_t* scales    = nullptr;
    __nv_bfloat16* out            = nullptr;
    common::LinearSplitPlan split{};
    bool is_split                 = false;
    const __nv_bfloat16* bias     = nullptr;
    const __nv_bfloat16* residual = nullptr;
    std::int32_t residual_ld      = 0;
    Nvfp4A4Workspace a4_ws{};
    Nvfp4ScaleLayout a4_layout    = Nvfp4ScaleLayout::RowMajor;
    bool a4_prequantized          = false;
    float alpha                   = 1.0F;
    float input_scale             = 1.0F;
    std::int32_t m                = 0;
    std::int32_t n                = 0;
    std::int32_t k                = 0;
    int device_id                 = 0;
    cudaStream_t stream           = nullptr;
    common::RasterPlan raster{};
    common::SplitKPlan split_k{};
};

void launch_nvfp4_a4_quantize(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t k,
                              float input_scale, Nvfp4A4Workspace workspace,
                              Nvfp4ScaleLayout layout, cudaStream_t stream,
                              bool programmatic = false);

bool dispatch_nvfp4_a16_small(std::uint32_t id, const Nvfp4LaunchArgs& a);
bool dispatch_nvfp4_a16_mma(std::uint32_t id, const Nvfp4LaunchArgs& a);
bool dispatch_nvfp4_a4_mma(std::uint32_t id, const Nvfp4LaunchArgs& a);
bool dispatch_nvfp4_a4_tma(std::uint32_t id, const Nvfp4LaunchArgs& a);
bool dispatch_nvfp4_swiglu(std::uint32_t id, const Nvfp4LaunchArgs& a, float clamp_limit,
                           const SwiGluPacketDesc* pkt);

[[nodiscard]] std::span<const sm12x::KernelDescriptor> default_nvfp4_descriptors() noexcept;

} // namespace ninfer::ops::sm12x::nvfp4
