#pragma once

#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/common/linear/cost_model.h"
#include "ops/common/numeric/math.h"

#include <cstdint>

#if defined(__CUDACC__)
#define SM12X_HD __host__ __device__
#else
#define SM12X_HD
#endif

namespace ninfer::ops::sm12x {

struct TileShape {
    int m = 64; // output rows (N)
    int n = 64; // tokens (T)
    int k = 64; // reduction (K)
};

struct WarpShape {
    int m       = 32;
    int n       = 16;
    int k_warps = 1; // > 1 for Gemv / Simt / SlicedKMma intra-CTA K reduction
};

struct PipelineSpec {
    int stages     = 2;
    int act_stages = 0; // 0 means equal to stages
    int min_blocks = 1;
    bool ping_pong = true;
};

enum class TailMode : std::uint8_t {
    Full           = 0,
    Predicated     = 1,
    ShiftTokenTail = 2,
};

enum class TmaPipeMode : std::uint8_t {
    WarpSpecialized   = 0,
    RegisterB         = 1,
    LookaheadPrefetch = 2,
    K32ThreeStage     = 3,
};

// Unified C++20 NTTP specification for every SM12x Linear kernel archetype.
// Coordinates are strictly (m = output rows, n = tokens, k = reduction).
struct GemmKernelSpec {
    common::KernelArchetype archetype = common::KernelArchetype::TmaMma;
    common::ActivationPath act_path   = common::ActivationPath::A16;
    common::SplitKCapability split_k  = common::SplitKCapability::None;
    TmaPipeMode tma_pipe              = TmaPipeMode::WarpSpecialized;
    TileShape tile{};
    WarpShape warp{};
    PipelineSpec pipe{};
    Cache weight_cache     = Cache::cg;
    Cache act_cache        = Cache::cg;
    bool enable_pdl        = false;
    int static_k           = 0; // 0 = fully dynamic K (default for Tier 3 & Tier 2)
    int code_group         = 1;
    int lookahead          = 0;
    bool biased_decode     = false;
    bool reuse_b_fragments = false;
    bool tma_scales        = false;
    bool direct_simt       = false;
    int values_per_lane    = 8;
    int accum_chains       = 4;
    int rows_per_warp      = 1;
    int phase_unroll       = 2;
    int consumer_k_unroll  = 1;
    int token_groups       = 1;

    [[nodiscard]] SM12X_HD constexpr int effective_act_stages() const noexcept {
        return pipe.act_stages > 0 ? pipe.act_stages : pipe.stages;
    }

    [[nodiscard]] SM12X_HD constexpr int warps_m() const noexcept {
        return (archetype == common::KernelArchetype::Gemv ||
                archetype == common::KernelArchetype::Simt)
                   ? (tile.m / rows_per_warp)
                   : (tile.m / warp.m);
    }

    [[nodiscard]] SM12X_HD constexpr int warps_n() const noexcept {
        return (archetype == common::KernelArchetype::Gemv ||
                archetype == common::KernelArchetype::Simt ||
                archetype == common::KernelArchetype::SlicedKMma)
                   ? 1
                   : (tile.n / warp.n);
    }

    [[nodiscard]] SM12X_HD constexpr int consumer_warps() const noexcept {
        if (archetype == common::KernelArchetype::Gemv ||
            archetype == common::KernelArchetype::Simt) {
            return warps_m() * warp.k_warps;
        }
        if (archetype == common::KernelArchetype::SlicedKMma) {
            return warp.k_warps * token_groups;
        }
        return warps_m() * warps_n();
    }

    [[nodiscard]] SM12X_HD constexpr int producer_warps() const noexcept {
        if ((archetype == common::KernelArchetype::TmaMma ||
             archetype == common::KernelArchetype::PersistentTmaMma) &&
            tma_pipe == TmaPipeMode::WarpSpecialized) {
            return 1;
        }
        return 0;
    }

    [[nodiscard]] SM12X_HD constexpr int threads() const noexcept {
        return (consumer_warps() + producer_warps()) * 32;
    }

    [[nodiscard]] SM12X_HD constexpr int mma_m() const noexcept { return warp.m / 16; }
    [[nodiscard]] SM12X_HD constexpr int mma_n() const noexcept { return warp.n / 8; }
};

constexpr common::KernelDescriptor
make_kernel_descriptor(std::uint32_t id, const char* name, const GemmKernelSpec& spec,
                       int smem_bytes, int align_m, int align_k, int min_tokens, int max_tokens,
                       double bw_eff, double mma_eff, double fixed_us = 1.0) noexcept {
    return common::KernelDescriptor{
        .id                = id,
        .name              = name,
        .archetype         = spec.archetype,
        .act_path          = spec.act_path,
        .split_k_cap       = spec.split_k,
        .bm                = spec.tile.m,
        .bn                = spec.tile.n,
        .bk                = spec.tile.k,
        .k_warps           = spec.warp.k_warps,
        .min_blocks_per_sm = spec.pipe.min_blocks,
        .smem_bytes        = smem_bytes,
        .align_m           = align_m,
        .align_k           = align_k,
        .min_tokens        = min_tokens,
        .max_tokens        = max_tokens,
        .bw_efficiency     = bw_eff,
        .mma_efficiency    = mma_eff,
        .fixed_us          = fixed_us,
    };
}

} // namespace ninfer::ops::sm12x
