#pragma once

#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/types.h"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#if defined(__CUDACC__)
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/sm12x/linear/epilogue/output.cuh"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x::grouped {

// ============================================================================
// Shared SM12x Grouped Linear Internal Contract
//   Weight: raw 3D [G, N_g, K_g]
//   Input:  contiguous [K_g, G, T] (column t * G + g)
//   Output: contiguous [N_g, G, T] (column t * G + g)
// ============================================================================

struct GroupedLaunchCommon {
    std::int32_t groups   = 0;
    std::int32_t n_g      = 0;
    std::int32_t k_g      = 0;
    std::int32_t tokens   = 0;
    std::int32_t sm_count = 48;
    int device_id         = 0;
    cudaStream_t stream   = nullptr;
    __nv_bfloat16* out    = nullptr;
    WorkspaceArena* ws    = nullptr;
};

// Split-K mode for TMA kernels:
//   0 = None     (grid.x = total_tiles, grid.y = 1)
//   1 = Uniform  (grid.x = total_tiles, grid.y = splits, flat [splits, T, G, N_g] partials)
//   2 = TailWave (grid.x = full_tiles + split_ctas, grid.y = 1, compact [split_ctas, BT, BR] partials)
struct GroupedSplitPlan {
    int mode       = 0;
    int splits     = 1;
    int full_tiles = 0;
    int tail_tiles = 0;
    int split_ctas = 0;
};

// Wave-aware Split-K planner targeting 100% SM saturation across both small-grid and
// partial-tail-wave regimes on SM12x (48 SMs on DGX Spark).
inline GroupedSplitPlan plan_grouped_split(int total_tiles, int k_tiles, int sm_count, int occ,
                                           int min_k_per_split = 4, int max_splits = 8,
                                           bool allow_tail = true, int tile_elems = 0) noexcept {
    GroupedSplitPlan p{};
    if (total_tiles <= 0 || sm_count <= 0 || k_tiles < min_k_per_split * 2) { return p; }
    const int eff_occ   = std::max(1, occ);
    const int wave_ctas = sm_count * eff_occ;
    const int max_p     = std::min(max_splits, k_tiles / min_k_per_split);
    if (max_p < 2) { return p; }

    // Case 1: Underfilled wave (total_tiles < wave_ctas).
    // Guard against FP32 partial DRAM amplification on UMA: when enough CTAs already saturate
    // LPDDR5X (occ==1 with >=2/3 SMs and >256K outputs, or occ>=2 with exact-SM fill / >512K
    // outputs), skip full Uniform Split-K (which writes+reads 2*s*4B/elem across ALL tiles).
    // For occ>=2 with sm_count < total_tiles < wave_ctas (e.g., 64 tiles = 48 + 16 on 48 SMs),
    // split ONLY the rem=(total_tiles - sm_count) tail tiles so full + split = 96 CTAs fills
    // 1 exact occ==2 wave with 4x smaller partial traffic than Uniform Split-K!
    if (total_tiles < wave_ctas) {
        const std::int64_t out_elems =
            static_cast<std::int64_t>(total_tiles) * static_cast<std::int64_t>(tile_elems);
        if (eff_occ == 1 && total_tiles >= (sm_count * 2) / 3 && out_elems > 262144LL) {
            return p;
        }
        if (eff_occ >= 2 && total_tiles > sm_count && allow_tail && out_elems > 262144LL) {
            const int rem = total_tiles - sm_count;
            if (rem <= sm_count / 2) {
                const int sp = std::min(std::min(max_p, 4), sm_count / rem);
                if (sp >= 2 && rem * sp * 4 >= sm_count * 3) {
                    p.mode       = 2;
                    p.full_tiles = sm_count;
                    p.tail_tiles = rem;
                    p.split_ctas = rem * sp;
                    return p;
                }
            }
        }
        if (eff_occ >= 2 && total_tiles >= sm_count &&
            ((total_tiles % sm_count == 0 && out_elems > 131072LL) || out_elems > 524288LL)) {
            return p;
        }
        int best_s      = 1;
        double best_eff = static_cast<double>(total_tiles) / static_cast<double>(wave_ctas);
        for (int s = 2; s <= max_p; ++s) {
            const int ctas  = total_tiles * s;
            const int waves = (ctas + wave_ctas - 1) / wave_ctas;
            const double e  = static_cast<double>(ctas) / static_cast<double>(waves * wave_ctas);
            if (e > best_eff + 0.06 && waves <= 2) {
                best_eff = e;
                best_s   = s;
                if (best_eff >= 0.99) { break; }
            }
        }
        if (best_s == 1 && total_tiles < sm_count) {
            best_s = std::min(max_p, (sm_count + total_tiles - 1) / total_tiles);
        }
        if (best_s >= 2) {
            p.mode   = 1;
            p.splits = best_s;
        }
        return p;
    }

    // Case 2: Multi-wave with small underfilled final wave -> TailWave Split-K.
    // For occ==1 allow up to 8 full waves when rem <= wave_ctas/2 (e.g. 352 tiles = 7*48 + 16).
    if (!allow_tail) { return p; }
    const int full_waves = total_tiles / wave_ctas;
    const int rem        = total_tiles - full_waves * wave_ctas;
    const int max_fw     = (eff_occ == 1) ? 8 : 6;
    if (rem == 0 || full_waves > max_fw || rem > wave_ctas / 2) { return p; }

    int best_p                   = 0;
    double best_sav              = 0.0;
    const double base_tail_waves = (eff_occ == 2 && rem <= sm_count) ? 0.65 : 1.0;
    for (int sp = 2; sp <= std::min(max_p, 4); ++sp) {
        const int sctas = rem * sp;
        if (sctas > wave_ctas) { break; }
        const double eq   = 1.0 / static_cast<double>(sp);
        const double sv   = base_tail_waves - eq;
        const double fill = static_cast<double>(sctas) / static_cast<double>(wave_ctas);
        if (fill >= 0.75 && sv > best_sav + 0.05) {
            best_sav = sv;
            best_p   = sp;
            if (fill >= 0.99) { break; }
        }
    }
    if (best_p >= 2 && best_sav >= 0.30) {
        p.mode       = 2;
        p.full_tiles = full_waves * wave_ctas;
        p.tail_tiles = rem;
        p.split_ctas = rem * best_p;
    }
    return p;
}

inline std::size_t grouped_splitk_partial_bytes(const GroupedSplitPlan& plan, std::int32_t groups,
                                                std::int32_t n_g, std::int32_t tokens, int br,
                                                int bt) noexcept {
    if (plan.mode == 1 && plan.splits > 1) {
        return common::align_up<256>(static_cast<std::size_t>(plan.splits) *
                                     static_cast<std::size_t>(groups) *
                                     static_cast<std::size_t>(n_g) *
                                     static_cast<std::size_t>(tokens) * sizeof(float));
    }
    if (plan.mode == 2 && plan.split_ctas > 0) {
        return common::align_up<256>(static_cast<std::size_t>(plan.split_ctas) *
                                     static_cast<std::size_t>(br) *
                                     static_cast<std::size_t>(bt) * sizeof(float));
    }
    return 0ULL;
}

inline std::size_t grouped_tail_max_partial_bytes(int sm_count, int occ, int br, int bt) noexcept {
    const std::size_t max_ctas = static_cast<std::size_t>(2 * sm_count * std::max(1, occ));
    return common::align_up<256>(max_ctas * static_cast<std::size_t>(br) *
                                 static_cast<std::size_t>(bt) * sizeof(float));
}

// ============================================================================
// Device Helpers (Only compiled by NVCC)
// ============================================================================
#if defined(__CUDACC__)

// Block-scaled FP8 m16n8k32 MMA with independent A/B scale-byte selectors.
__device__ __forceinline__ void mma_fp8_e4m3_scaled_ab(
    float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned scale_a, unsigned short sel_a, unsigned scale_b,
    unsigned short sel_b) {
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X."
                 "m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
                 "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(scale_a), "h"(sel_a),
                   "h"(kScaleThreadId), "r"(scale_b), "h"(sel_b), "h"(kScaleThreadId));
}

// Group-outermost 2D swizzled tile decoder:
// Keeps one group's weight W[g] (~4-8 MiB) & active token strip X[:, g, :] L2-resident!
__device__ __forceinline__ void decode_grouped_tile(int linear_tile, int row_tiles, int tok_tiles,
                                                    int group_rows, int& g, int& row_tile,
                                                    int& tok_tile) {
    const int tiles_per_g = row_tiles * tok_tiles;
    g                     = linear_tile / tiles_per_g;
    const int local       = linear_tile - g * tiles_per_g;
    const int gr          = group_rows > 0 ? group_rows : 1;
    const int group_span  = gr * tok_tiles;
    const int rg          = local / group_span;
    const int first_r     = rg * gr;
    const int active_r    = min(gr, row_tiles - first_r);
    const int within      = local - rg * group_span;
    tok_tile              = within / active_r;
    row_tile              = first_r + (within - tok_tile * active_r);
}

// Decode TailWave Split-K work item for SplitMode == 2.
__device__ __forceinline__ void decode_tail_split(int& linear_tile, int& partial_slot, int& k_begin,
                                                  int& k_count, int total_k, int full_tiles,
                                                  int tail_tiles, int split_ctas) {
    if (linear_tile >= full_tiles) {
        partial_slot         = linear_tile - full_tiles;
        const int base       = split_ctas / tail_tiles;
        const int extra      = split_ctas - base * tail_tiles;
        const int pivot      = extra * (base + 1);
        const int tail_idx   = partial_slot < pivot
                                   ? (partial_slot / (base + 1))
                                   : (extra + (partial_slot - pivot) / base);
        const int parts      = base + (tail_idx < extra ? 1 : 0);
        const int first_slot = tail_idx * base + (tail_idx < extra ? tail_idx : extra);
        const int part_idx   = partial_slot - first_slot;
        linear_tile          = full_tiles + tail_idx;
        const int per        = total_k / parts;
        const int rem        = total_k - per * parts;
        k_begin              = part_idx * per + (part_idx < rem ? part_idx : rem);
        k_count              = per + (part_idx < rem ? 1 : 0);
    }
}

// 3D TMA map for raw 3D FP8 weight [G, N_g, K_g] with box {BK, BR, 1}.
inline CUtensorMap make_grouped_fp8_w_tma_map(const std::uint8_t* ptr, int groups, int n_g, int k_g,
                                              int br, int bk, bool l2_128b = true) {
    CUtensorMap result{};
    const std::uint64_t dims[3]{static_cast<std::uint64_t>(k_g), static_cast<std::uint64_t>(n_g),
                                static_cast<std::uint64_t>(groups)};
    const std::uint64_t strides[2]{
        static_cast<std::uint64_t>(k_g),
        static_cast<std::uint64_t>(n_g) * static_cast<std::uint64_t>(k_g)};
    const std::uint32_t box[3]{static_cast<std::uint32_t>(bk), static_cast<std::uint32_t>(br), 1U};
    const std::uint32_t steps[3]{1U, 1U, 1U};
    const auto swizzle = (bk == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const auto promo =
        l2_128b ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<std::uint8_t*>(ptr), dims, strides,
        box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("grouped FP8 W TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

// 3D TMA map for strided-G FP8 activation [K_g, G, T] with box {BK, 1, BT}.
inline CUtensorMap make_grouped_fp8_x_tma_map(const std::uint8_t* ptr, int groups, int tokens,
                                              int k_g, int bt, int bk, bool l2_128b = true) {
    CUtensorMap result{};
    const std::uint64_t dims[3]{static_cast<std::uint64_t>(k_g), static_cast<std::uint64_t>(groups),
                                static_cast<std::uint64_t>(tokens)};
    const std::uint64_t strides[2]{
        static_cast<std::uint64_t>(k_g),
        static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(k_g)};
    const std::uint32_t box[3]{static_cast<std::uint32_t>(bk), 1U, static_cast<std::uint32_t>(bt)};
    const std::uint32_t steps[3]{1U, 1U, 1U};
    const auto swizzle = (bk == 128) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;
    const auto promo =
        l2_128b ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<std::uint8_t*>(ptr), dims, strides,
        box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("grouped FP8 X TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

// 3D TMA map for MXFP8 weight scales [G, N_g, K_g/32] with box {16, BR, 1} (requires K_g % 512 == 0).
inline CUtensorMap make_grouped_mxfp8_ws_tma_map(const std::uint8_t* ptr, int groups, int n_g,
                                                 int k_g, int br) {
    CUtensorMap result{};
    const std::uint64_t ks = static_cast<std::uint64_t>(k_g >> 5);
    const std::uint64_t dims[3]{ks, static_cast<std::uint64_t>(n_g),
                                static_cast<std::uint64_t>(groups)};
    const std::uint64_t strides[2]{ks, static_cast<std::uint64_t>(n_g) * ks};
    const std::uint32_t box[3]{16U, static_cast<std::uint32_t>(br), 1U};
    const std::uint32_t steps[3]{1U, 1U, 1U};
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<std::uint8_t*>(ptr), dims, strides,
        box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("grouped MXFP8 WS TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

// 3D TMA map for MXFP8 activation scales [K_g/32, G, T] with box {16, 1, BT} (requires K_g % 512 == 0).
inline CUtensorMap make_grouped_mxfp8_xs_tma_map(const std::uint8_t* ptr, int groups, int tokens,
                                                 int k_g, int bt) {
    CUtensorMap result{};
    const std::uint64_t ks = static_cast<std::uint64_t>(k_g >> 5);
    const std::uint64_t dims[3]{ks, static_cast<std::uint64_t>(groups),
                                static_cast<std::uint64_t>(tokens)};
    const std::uint64_t strides[2]{ks, static_cast<std::uint64_t>(groups) * ks};
    const std::uint32_t box[3]{16U, 1U, static_cast<std::uint32_t>(bt)};
    const std::uint32_t steps[3]{1U, 1U, 1U};
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<std::uint8_t*>(ptr), dims, strides,
        box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("grouped MXFP8 XS TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

// 4D TMA map for raw 3D BF16 weight [G, N_g, K_g] -> {64, K_g/64, N_g, G}, box {64, BK/64, BM, 1}.
inline CUtensorMap make_grouped_bf16_w_tma_map(const __nv_bfloat16* ptr, int groups, int n_g,
                                               int k_g, int bm, int bk = 64,
                                               bool l2_128b = false) {
    CUtensorMap result{};
    const std::uint64_t dims[4]{64ULL, static_cast<std::uint64_t>(k_g / 64),
                                static_cast<std::uint64_t>(n_g),
                                static_cast<std::uint64_t>(groups)};
    const std::uint64_t strides[3]{
        128ULL, static_cast<std::uint64_t>(k_g) * 2ULL,
        static_cast<std::uint64_t>(n_g) * static_cast<std::uint64_t>(k_g) * 2ULL};
    const std::uint32_t box[4]{64U, static_cast<std::uint32_t>(bk / 64),
                               static_cast<std::uint32_t>(bm), 1U};
    const std::uint32_t steps[4]{1U, 1U, 1U, 1U};
    const auto promo =
        l2_128b ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<__nv_bfloat16*>(ptr), dims,
        strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("grouped BF16 W TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

// 4D TMA map for strided-G BF16 activation [K_g, G, T] -> {64, K_g/64, G, T}, box {64, BK/64, 1, BN}.
inline CUtensorMap make_grouped_bf16_x_tma_map(const __nv_bfloat16* ptr, int groups, int tokens,
                                               int k_g, int bn, int bk = 64,
                                               bool l2_128b = true) {
    CUtensorMap result{};
    const std::uint64_t dims[4]{64ULL, static_cast<std::uint64_t>(k_g / 64),
                                static_cast<std::uint64_t>(groups),
                                static_cast<std::uint64_t>(tokens)};
    const std::uint64_t strides[3]{
        128ULL, static_cast<std::uint64_t>(k_g) * 2ULL,
        static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(k_g) * 2ULL};
    const std::uint32_t box[4]{64U, static_cast<std::uint32_t>(bk / 64), 1U,
                               static_cast<std::uint32_t>(bn)};
    const std::uint32_t steps[4]{1U, 1U, 1U, 1U};
    const auto promo =
        l2_128b ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    const auto status = cuTensorMapEncodeTiled(
        &result, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<__nv_bfloat16*>(ptr), dims,
        strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("grouped BF16 X TMA descriptor: ") +
                                 (name ? name : "CUDA error"));
    }
    return result;
}

// Uniform Split-K reduction: sums [splits, total_elems] FP32 -> [total_elems] BF16.
template <int FixedSplits>
__global__ void grouped_splitk_reduce_vec8_kernel(const float* __restrict__ partials,
                                                  __nv_bfloat16* __restrict__ out,
                                                  std::int64_t total_vecs, int runtime_splits) {
    pdl::wait_for_dependencies();
    const auto* p_v4       = reinterpret_cast<const float4*>(partials);
    auto* o_v8             = reinterpret_cast<uint4*>(out);
    const std::int64_t sv4 = total_vecs * 2LL;
    const int splits       = (FixedSplits > 0) ? FixedSplits : runtime_splits;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t base = idx * 2LL;
        float4 a                = p_v4[base];
        float4 b                = p_v4[base + 1];
        if constexpr (FixedSplits > 0) {
#pragma unroll
            for (int s = 1; s < FixedSplits; ++s) {
                const float4 sa = p_v4[static_cast<std::int64_t>(s) * sv4 + base];
                const float4 sb = p_v4[static_cast<std::int64_t>(s) * sv4 + base + 1];
                a.x += sa.x;
                a.y += sa.y;
                a.z += sa.z;
                a.w += sa.w;
                b.x += sb.x;
                b.y += sb.y;
                b.z += sb.z;
                b.w += sb.w;
            }
        } else {
            for (int s = 1; s < splits; ++s) {
                const float4 sa = p_v4[static_cast<std::int64_t>(s) * sv4 + base];
                const float4 sb = p_v4[static_cast<std::int64_t>(s) * sv4 + base + 1];
                a.x += sa.x;
                a.y += sa.y;
                a.z += sa.z;
                a.w += sa.w;
                b.x += sb.x;
                b.y += sb.y;
                b.z += sb.z;
                b.w += sb.w;
            }
        }
        uint4 packed;
        auto* o2  = reinterpret_cast<__nv_bfloat162*>(&packed);
        o2[0]     = __floats2bfloat162_rn(a.x, a.y);
        o2[1]     = __floats2bfloat162_rn(a.z, a.w);
        o2[2]     = __floats2bfloat162_rn(b.x, b.y);
        o2[3]     = __floats2bfloat162_rn(b.z, b.w);
        o_v8[idx] = packed;
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <int FixedSplits>
__global__ void grouped_splitk_reduce_scalar_kernel(const float* __restrict__ partials,
                                                    __nv_bfloat16* __restrict__ out,
                                                    std::int64_t total_elems, int runtime_splits) {
    pdl::wait_for_dependencies();
    const int splits = (FixedSplits > 0) ? FixedSplits : runtime_splits;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_elems; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        float sum = partials[idx];
        if constexpr (FixedSplits > 0) {
#pragma unroll
            for (int s = 1; s < FixedSplits; ++s) { sum += partials[s * total_elems + idx]; }
        } else {
            for (int s = 1; s < splits; ++s) { sum += partials[s * total_elems + idx]; }
        }
        out[idx] = __float2bfloat16_rn(sum);
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

inline void launch_grouped_splitk_reduce(const float* partials, __nv_bfloat16* out,
                                         std::int32_t groups, std::int32_t n_g, std::int32_t tokens,
                                         int splits, cudaStream_t stream) {
    const std::int64_t total_elems =
        static_cast<std::int64_t>(groups) * static_cast<std::int64_t>(n_g) * tokens;
    const bool vec8_ok = ((total_elems & 7LL) == 0LL) &&
                         ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U);
    if (vec8_ok) {
        const std::int64_t vecs = total_elems >> 3;
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((vecs + 255) / 256, 65535));
        const pdl::LaunchConfig lcfg{dim3(blocks), dim3(256), 0, stream};
        auto go = [&]<int Fixed>() {
            CUDA_CHECK(pdl::launch_dependent(lcfg, grouped_splitk_reduce_vec8_kernel<Fixed>,
                                             partials, out, vecs, splits));
        };
        switch (splits) {
        case 2: go.template operator()<2>(); return;
        case 3: go.template operator()<3>(); return;
        case 4: go.template operator()<4>(); return;
        case 6: go.template operator()<6>(); return;
        case 8: go.template operator()<8>(); return;
        default: go.template operator()<0>(); return;
        }
    }
    const unsigned blocks =
        static_cast<unsigned>(std::min<std::int64_t>((total_elems + 255) / 256, 65535));
    const pdl::LaunchConfig lcfg{dim3(blocks), dim3(256), 0, stream};
    auto go_s = [&]<int Fixed>() {
        CUDA_CHECK(pdl::launch_dependent(lcfg, grouped_splitk_reduce_scalar_kernel<Fixed>, partials,
                                         out, total_elems, splits));
    };
    switch (splits) {
    case 2: go_s.template operator()<2>(); break;
    case 3: go_s.template operator()<3>(); break;
    case 4: go_s.template operator()<4>(); break;
    default: go_s.template operator()<0>(); break;
    }
}

// TailWave Split-K compact tile reducer: 2D grid (tail_tiles, blocks_per_tile) saturates all 48 SMs!
template <int BR, int BT, bool Vec8Aligned>
__global__ void grouped_tail_reduce_kernel(const float* __restrict__ partials,
                                           __nv_bfloat16* __restrict__ out, int groups, int n_g,
                                           int tokens, int group_rows, int full_tiles,
                                           int tail_tiles, int split_ctas) {
    pdl::wait_for_dependencies();
    const int tail_idx = static_cast<int>(blockIdx.x);
    if (tail_idx >= tail_tiles) { return; }

    const int row_tiles = common::div_up(n_g, BR);
    const int tok_tiles = common::div_up(tokens, BT);
    int g = 0, row_tile = 0, tok_tile = 0;
    decode_grouped_tile(full_tiles + tail_idx, row_tiles, tok_tiles, group_rows, g, row_tile,
                        tok_tile);
    const int row0 = row_tile * BR;
    const int tok0 = tok_tile * BT;

    const int base       = split_ctas / tail_tiles;
    const int extra      = split_ctas - base * tail_tiles;
    const int parts      = base + (tail_idx < extra ? 1 : 0);
    const int first_slot = tail_idx * base + (tail_idx < extra ? tail_idx : extra);

    constexpr int kTileElems      = BR * BT;
    const float* p_base           = partials + static_cast<std::int64_t>(first_slot) * kTileElems;
    __nv_bfloat16* out_g          = out + static_cast<std::int64_t>(g) * n_g;
    const std::int64_t col_stride = static_cast<std::int64_t>(groups) * n_g;
    const int local_tid           = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int stride_t            = static_cast<int>(gridDim.y) * blockDim.x;

    if constexpr (Vec8Aligned) {
        constexpr int kVecsPerTok = BR / 8;
        constexpr int kTotalVecs  = BT * kVecsPerTok;
        const auto* p_v4          = reinterpret_cast<const float4*>(p_base);
        constexpr int kTileV4     = kTileElems / 4;
        for (int idx = local_tid; idx < kTotalVecs; idx += stride_t) {
            const int lt = idx / kVecsPerTok;
            const int lr = (idx - lt * kVecsPerTok) * 8;
            const int gt = tok0 + lt;
            if (gt >= tokens) { continue; }
            const int off = idx * 2;
            float4 a      = p_v4[off];
            float4 b      = p_v4[off + 1];
            for (int s = 1; s < parts; ++s) {
                const float4 sa = p_v4[s * kTileV4 + off];
                const float4 sb = p_v4[s * kTileV4 + off + 1];
                a.x += sa.x;
                a.y += sa.y;
                a.z += sa.z;
                a.w += sa.w;
                b.x += sb.x;
                b.y += sb.y;
                b.z += sb.z;
                b.w += sb.w;
            }
            uint4 packed;
            auto* o2 = reinterpret_cast<__nv_bfloat162*>(&packed);
            o2[0]    = __floats2bfloat162_rn(a.x, a.y);
            o2[1]    = __floats2bfloat162_rn(a.z, a.w);
            o2[2]    = __floats2bfloat162_rn(b.x, b.y);
            o2[3]    = __floats2bfloat162_rn(b.z, b.w);
            common::store_vec(out_g + static_cast<std::int64_t>(gt) * col_stride + (row0 + lr),
                              packed);
        }
    } else {
        for (int idx = local_tid; idx < kTileElems; idx += stride_t) {
            const int lt = idx / BR;
            const int lr = idx - lt * BR;
            const int gt = tok0 + lt;
            const int gr = row0 + lr;
            if (gt >= tokens || gr >= n_g) { continue; }
            float sum = p_base[idx];
            for (int s = 1; s < parts; ++s) { sum += p_base[s * kTileElems + idx]; }
            out_g[static_cast<std::int64_t>(gt) * col_stride + gr] = __float2bfloat16_rn(sum);
        }
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <int BR, int BT>
inline void launch_grouped_tail_reduce(const float* partials, __nv_bfloat16* out,
                                       const GroupedLaunchCommon& c, int group_rows,
                                       const GroupedSplitPlan& plan) {
    const bool vec8_ok = ((c.n_g % BR) == 0) && (((c.groups * c.n_g) & 7) == 0) &&
                         ((c.n_g & 7) == 0) &&
                         ((reinterpret_cast<std::uintptr_t>(out) & 15U) == 0U);
    constexpr int kTileVecs = (BR / 8) * BT;
    const int max_bpt       = vec8_ok ? std::max(1, kTileVecs / 256) : std::max(1, (BR * BT) / 256);
    const int bpt           = std::min(max_bpt, std::max(1, (c.sm_count * 2) / std::max(1, plan.tail_tiles)));
    const pdl::LaunchConfig lcfg{
        dim3(static_cast<unsigned>(plan.tail_tiles), static_cast<unsigned>(bpt)), dim3(256), 0,
        c.stream};
    if (vec8_ok) {
        CUDA_CHECK(pdl::launch_dependent(lcfg, grouped_tail_reduce_kernel<BR, BT, true>, partials,
                                         out, c.groups, c.n_g, c.tokens, group_rows,
                                         plan.full_tiles, plan.tail_tiles, plan.split_ctas));
    } else {
        CUDA_CHECK(pdl::launch_dependent(lcfg, grouped_tail_reduce_kernel<BR, BT, false>, partials,
                                         out, c.groups, c.n_g, c.tokens, group_rows,
                                         plan.full_tiles, plan.tail_tiles, plan.split_ctas));
    }
}

#endif // defined(__CUDACC__)

// ============================================================================
// Per-format Dispatch Declarations
// ============================================================================

[[nodiscard]] std::size_t grouped_bf16_workspace_bytes(std::int32_t groups, std::int32_t n_g,
                                                       std::int32_t k_g, std::int32_t min_tokens,
                                                       std::int32_t max_tokens, int sm_count);

void launch_grouped_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
                         const GroupedLaunchCommon& c);

[[nodiscard]] std::size_t grouped_fp8_row_workspace_bytes(std::int32_t groups, std::int32_t n_g,
                                                          std::int32_t k_g, ActivationPolicy policy,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens, int sm_count);

void launch_grouped_fp8_row_bf16(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                                 const __nv_bfloat16* w_scales, ActivationPolicy policy,
                                 const GroupedLaunchCommon& c);

void launch_grouped_fp8_row_a8(const std::uint8_t* x_codes, const float* x_scales,
                               const std::uint8_t* w_codes, const __nv_bfloat16* w_scales,
                               const GroupedLaunchCommon& c);

[[nodiscard]] std::size_t grouped_mxfp8_workspace_bytes(std::int32_t groups, std::int32_t n_g,
                                                        std::int32_t k_g, ActivationPolicy policy,
                                                        std::int32_t min_tokens,
                                                        std::int32_t max_tokens, int sm_count);

void launch_grouped_mxfp8_bf16(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                               const std::uint8_t* w_scales, ActivationPolicy policy,
                               const GroupedLaunchCommon& c);

void launch_grouped_mxfp8_a8(const std::uint8_t* x_codes, const std::uint8_t* x_scales,
                             const std::uint8_t* w_codes, const std::uint8_t* w_scales,
                             const GroupedLaunchCommon& c);

// Shared fused 4D-TMA-X + 3D-TMA-W in-register BF16->UE8M0-FP8 launcher & workspace query
// (MXFP8 & FP8_ROW Tensor entries — single authoritative routing source).
[[nodiscard]] std::size_t grouped_fused_bf16_fp8_workspace_bytes(std::int32_t groups,
                                                                 std::int32_t n_g, std::int32_t k_g,
                                                                 std::int32_t min_tokens,
                                                                 std::int32_t max_tokens,
                                                                 int sm_count);

void launch_grouped_fused_bf16_fp8_tma(const __nv_bfloat16* x, const std::uint8_t* w_codes,
                                       const void* w_scales, bool is_mxfp8,
                                       const GroupedLaunchCommon& c);

} // namespace ninfer::ops::sm12x::grouped
