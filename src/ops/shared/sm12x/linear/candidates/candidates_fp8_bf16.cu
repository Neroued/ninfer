#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/sm12x/linear/candidates/candidates_common.cuh"
#include "shared/sm12x/linear/candidates/candidates_cost.h"
#include "shared/sm12x/linear/core/occ_probe.cuh"

namespace ninfer::ops::sm12x::candidates {
namespace {

__device__ __forceinline__ int cand_swizzle_k64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

// ============================================================================
// Single-Pass Fused FP8_E4M3FN_ROW_BF16 128-Row Grouped MMA + CTA-End Top-K
// Narrow panels load whole FP8 cache lines. For a wide panel, shorten
// the K step and bypass L1 to keep two three-stage CTAs resident.
// ============================================================================
template <int Capacity, Cache WeightCache>
__global__ __launch_bounds__(256, 2) void fp8_row_fused_candidates_kernel(
    const __nv_bfloat16* __restrict__ hidden, const std::uint8_t* __restrict__ codes,
    const __nv_bfloat16* __restrict__ row_scales, std::int64_t* __restrict__ out_or_partials,
    CandidateStageParams cp, std::int32_t k, std::int32_t tokens, std::int32_t tok_tiles, int tok_group_size) {
    constexpr int kWarps       = 8;
    constexpr int kThreads     = kWarps * 32;
    constexpr int kRowsPerWarp = 16;
    constexpr int kBlockRows   = kWarps * kRowsPerWarp;
    constexpr int kBlockK      = Capacity <= 32 ? 128 : 64;
    constexpr int kStages      = Capacity <= 32 ? 2 : 3;
    constexpr int kChunks      = kBlockK / 16;
    constexpr int kTokenMmas   = Capacity / 8;

    union ReusableStorage {
        struct {
            alignas(16) std::uint8_t codes[kStages][kBlockRows][kBlockK];
            alignas(16) __nv_bfloat16 x[kStages][kBlockK / 64][Capacity][64];
        } staging;
        CandidatesEpilogueStorage<Capacity, kBlockRows> epilogue;
    };

    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<ReusableStorage*>(shared_bytes);

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const auto [group, tok_tile] = candidate_tile(cp.groups, tok_tiles, tok_group_size);
    const int cta_row0   = group * kBlockRows;
    const int token_base = tok_tile * Capacity;
    const int col_count  = min(Capacity, tokens - token_base);
    if (col_count <= 0) { return; }

    const int k_tiles = static_cast<unsigned>(k) / kBlockK;

    const auto stage_tile = [&](int slot, int k_tile) {
        const std::int64_t k0 = static_cast<std::int64_t>(k_tile) * kBlockK;

#pragma unroll
        for (int pass = 0; pass < kChunks / 2; ++pass) {
            const int item       = tid + pass * kThreads;
            const int row        = item / kChunks;
            const int chunk      = item % kChunks;
            const int g_row      = cta_row0 + row;
            const bool valid     = g_row < cp.rows;
            const int swiz_chunk = chunk ^ ((row / (8 / kChunks)) % kChunks);
            common::cp_async_zfill<16, WeightCache>(
                &reusable.staging.codes[slot][row][swiz_chunk * 16],
                codes + (valid ? static_cast<std::int64_t>(g_row) * k + k0 + chunk * 16 : 0),
                valid ? 16 : 0);
        }

        constexpr int kXItems = Capacity * (kBlockK / 8);
        for (int item = tid; item < kXItems; item += kThreads) {
            const int k8             = (item & 7) << 3;
            const int tok            = (item >> 3) % Capacity;
            const int sector         = item / (8 * Capacity);
            const bool valid         = tok < col_count;
            const std::int64_t index = valid ? static_cast<std::int64_t>(token_base + tok) * k +
                                                   k0 + sector * 64 + k8
                                             : 0;
            common::cp_async_zfill<16, Capacity <= 32 ? Cache::ca : Cache::cg>(
                &reusable.staging.x[slot][sector][tok][cand_swizzle_k64(tok, k8)], hidden + index,
                valid ? 16 : 0);
        }
        common::cp_commit();
    };

    stage_tile(0, 0);
    if (k_tiles > 1) { stage_tile(1, 1); }

    float acc[kTokenMmas][4] = {};
    const int row0           = warp * kRowsPerWarp;

#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int slot = k_tile % kStages;
        if (k_tile + 1 < k_tiles) {
            common::cp_wait<1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();
        // The barrier retires the preceding tile before its slot is
        // recycled. Keep both future transfers in flight during MMA.
        if (kStages == 3 && k_tile + 2 < k_tiles) stage_tile((k_tile + 2) % kStages, k_tile + 2);

#pragma unroll
        for (int ks = 0; ks < kChunks; ++ks) {
            const int chunk  = ks;
            const int offset = lid * 2;
            const auto load_p = [&](int r, int add8) -> std::uint16_t {
                const int swiz_col = ((chunk ^ ((r / (8 / kChunks)) % kChunks)) << 4) + offset + add8;
                return *reinterpret_cast<const std::uint16_t*>(
                    &reusable.staging.codes[slot][r][swiz_col]);
            };
            const unsigned a0 = common::fp8_e4m3x2_to_bf16x2_bits(load_p(row0 + gid, 0));
            const unsigned a1 = common::fp8_e4m3x2_to_bf16x2_bits(load_p(row0 + gid + 8, 0));
            const unsigned a2 = common::fp8_e4m3x2_to_bf16x2_bits(load_p(row0 + gid, 8));
            const unsigned a3 = common::fp8_e4m3x2_to_bf16x2_bits(load_p(row0 + gid + 8, 8));
#pragma unroll
            for (int ni = 0; ni < kTokenMmas; ++ni) {
                const int br = ni * 8 + (lane & 7);
                const int bk = (ks % 4) * 16 + (((lane >> 3) & 1) << 3);
                unsigned b0, b1;
                common::ldmatrix_x2(
                    b0, b1,
                    common::smem_addr(
                        &reusable.staging.x[slot][ks / 4][br][cand_swizzle_k64(br, bk)]));
                common::mma_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2,
                                 a3, b0, b1);
            }
        }
        if (kStages == 2 && k_tile + 2 < k_tiles) {
            __syncthreads();
            stage_tile(slot, k_tile + 2);
        }
    }

    common::cp_wait<0>();
    __syncthreads();

    const int gr_top = cta_row0 + row0 + gid;
    const int gr_bot = gr_top + 8;
    const float sc_t = (gr_top < cp.rows) ? __bfloat162float(__ldg(row_scales + gr_top)) : 0.0F;
    const float sc_b = (gr_bot < cp.rows) ? __bfloat162float(__ldg(row_scales + gr_bot)) : 0.0F;
#pragma unroll
    for (int ni = 0; ni < kTokenMmas; ++ni) {
        const int col0                                     = ni * 8 + 2 * lid;
        reusable.epilogue.scores[row0 + gid][col0]         = acc[ni][0] * sc_t;
        reusable.epilogue.scores[row0 + gid][col0 + 1]     = acc[ni][1] * sc_t;
        reusable.epilogue.scores[row0 + gid + 8][col0]     = acc[ni][2] * sc_b;
        reusable.epilogue.scores[row0 + gid + 8][col0 + 1] = acc[ni][3] * sc_b;
    }
    __syncthreads();

    finish_candidates_tile<Capacity, kBlockRows, kWarps>(
        reusable.epilogue, cp, out_or_partials, cta_row0, group, token_base, col_count, warp, lane);
}

// ============================================================================
// Single-Pass Fused MXFP8 64-Row Grouped MMA + CTA-End Top-K
// kBlockK = 128 (4 MXFP8 G32 groups = 128B full cache line/row), 2-stage cp.async,
// occ=2..4 across Cap=8..64, zero cross-warp K-reduction, L2 token-band swizzle.
// ============================================================================
template <int Capacity, Cache WeightCache>
__global__ __launch_bounds__(128, Capacity <= 8 ? 4 : (Capacity <= 16 ? 3 : 2)) void
mxfp8_fused_candidates_kernel(const __nv_bfloat16* __restrict__ hidden,
                              const std::uint8_t* __restrict__ codes,
                              const std::uint8_t* __restrict__ scales,
                              std::int64_t* __restrict__ out_or_partials, CandidateStageParams cp,
                              std::int32_t k, std::int32_t tokens, std::int32_t tok_tiles,
                              int tok_group_size) {
    constexpr int kWarps       = 4;
    constexpr int kThreads     = kWarps * 32; // 128
    constexpr int kRowsPerWarp = 16;
    constexpr int kBlockRows   = kWarps * kRowsPerWarp; // 64
    constexpr int kBlockK      = 128;                   // 4 MXFP8 G32 groups = 128B full cache line
    constexpr int kStages      = 2;
    constexpr int kTokenMmas   = Capacity / 8;

    union ReusableStorage {
        struct {
            alignas(16) std::uint8_t codes[kStages][kBlockRows][kBlockK]; // 16 KiB
            alignas(16) std::uint8_t scales[kStages][kBlockRows][4];      // 512 B
            alignas(16) __nv_bfloat16 x[kStages][2][Capacity][64];        // 4/8/16/32 KiB
        } staging;
        CandidatesEpilogueStorage<Capacity, kBlockRows> epilogue;
    };

    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<ReusableStorage*>(shared_bytes);

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const auto [group, tok_tile] = candidate_tile(cp.groups, tok_tiles, tok_group_size);
    const int cta_row0   = group * kBlockRows;
    const int token_base = tok_tile * Capacity;
    const int col_count  = min(Capacity, tokens - token_base);
    if (col_count <= 0) { return; }

    const int k_tiles           = static_cast<unsigned>(k) / kBlockK;
    const std::int64_t scale_ld = static_cast<std::int64_t>(k >> 5); // k / 32, multiple of 4

    const auto stage_tile = [&](int slot, int k_tile) {
        const std::int64_t k0 = static_cast<std::int64_t>(k_tile) * kBlockK;
        // 64 rows x 8 uint4 (128B) = 512 uint4 -> 4 passes across 128 threads.
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int item       = tid + pass * kThreads;
            const int row        = item >> 3;
            const int chunk      = item & 7;
            const int g_row      = cta_row0 + row;
            const bool valid     = g_row < cp.rows;
            const int swiz_chunk = chunk ^ (row & 7);
            common::cp_async_zfill<16, WeightCache>(
                &reusable.staging.codes[slot][row][swiz_chunk * 16],
                codes + (valid ? static_cast<std::int64_t>(g_row) * k + k0 + chunk * 16 : 0),
                valid ? 16 : 0);
        }
        // 64 rows x 4B UE8M0 scales -> first 64 threads issue 4-byte cp.async.ca.
        if (tid < kBlockRows) {
            const int g_row  = cta_row0 + tid;
            const bool valid = g_row < cp.rows;
            common::cp_async_zfill<4, Cache::ca>(
                &reusable.staging.scales[slot][tid][0],
                scales +
                    (valid ? static_cast<std::int64_t>(g_row) * scale_ld +
                                 static_cast<std::int64_t>(k_tile) * 4
                           : 0),
                valid ? 4 : 0);
        }
        // 2 half-K64 slices x Capacity tokens x 8 uint4 = 128..1024 items
        constexpr int kXItems = 2 * Capacity * 8;
        for (int item = tid; item < kXItems; item += kThreads) {
            const int k8             = (item & 7) << 3;
            const int tok_h          = item >> 3;
            const int tok            = tok_h % Capacity;
            const int half           = tok_h / Capacity;
            const bool valid         = tok < col_count;
            const std::int64_t index = valid ? static_cast<std::int64_t>(token_base + tok) * k +
                                                   k0 + half * 64 + k8
                                             : 0;
            common::cp_async_zfill<16, Cache::ca>(
                &reusable.staging.x[slot][half][tok][cand_swizzle_k64(tok, k8)], hidden + index,
                valid ? 16 : 0);
        }
        common::cp_commit();
    };

    stage_tile(0, 0);
    if (k_tiles > 1) { stage_tile(1, 1); }

    float acc[kTokenMmas][4] = {};
    const int row0           = warp * kRowsPerWarp;

#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int slot = k_tile & 1;
        if (k_tile + 1 < k_tiles) {
            common::cp_wait<1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();

        const unsigned s_top_all =
            *reinterpret_cast<const unsigned*>(&reusable.staging.scales[slot][row0 + gid][0]);
        const unsigned s_bot_all =
            *reinterpret_cast<const unsigned*>(&reusable.staging.scales[slot][row0 + gid + 8][0]);

#pragma unroll
        for (int half = 0; half < 2; ++half) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int g32         = (half << 1) | (ks >> 1);
                const std::uint8_t st = static_cast<std::uint8_t>((s_top_all >> (g32 * 8)) & 0xFFU);
                const std::uint8_t sb = static_cast<std::uint8_t>((s_bot_all >> (g32 * 8)) & 0xFFU);
                const int chunk       = (half << 2) | ks;
                const int offset      = lid * 2;
                const auto load_p     = [&](int r, int add8) -> std::uint16_t {
                    const int swiz_col = ((chunk ^ (r & 7)) << 4) + offset + add8;
                    return *reinterpret_cast<const std::uint16_t*>(
                        &reusable.staging.codes[slot][r][swiz_col]);
                };
                const unsigned a0 = common::fp8_dequant_bf16x2(load_p(row0 + gid, 0), st);
                const unsigned a1 = common::fp8_dequant_bf16x2(load_p(row0 + gid + 8, 0), sb);
                const unsigned a2 = common::fp8_dequant_bf16x2(load_p(row0 + gid, 8), st);
                const unsigned a3 = common::fp8_dequant_bf16x2(load_p(row0 + gid + 8, 8), sb);
#pragma unroll
                for (int ni = 0; ni < kTokenMmas; ++ni) {
                    const int br = ni * 8 + (lane & 7);
                    const int bk = ks * 16 + (((lane >> 3) & 1) << 3);
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(
                            &reusable.staging.x[slot][half][br][cand_swizzle_k64(br, bk)]));
                    common::mma_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2,
                                     a3, b0, b1);
                }
            }
        }

        if (k_tile + kStages < k_tiles) {
            __syncthreads();
            stage_tile(slot, k_tile + kStages);
        }
    }

    common::cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int ni = 0; ni < kTokenMmas; ++ni) {
        const int col0                                     = ni * 8 + 2 * lid;
        reusable.epilogue.scores[row0 + gid][col0]         = acc[ni][0];
        reusable.epilogue.scores[row0 + gid][col0 + 1]     = acc[ni][1];
        reusable.epilogue.scores[row0 + gid + 8][col0]     = acc[ni][2];
        reusable.epilogue.scores[row0 + gid + 8][col0 + 1] = acc[ni][3];
    }
    __syncthreads();

    finish_candidates_tile<Capacity, kBlockRows, kWarps>(
        reusable.epilogue, cp, out_or_partials, cta_row0, group, token_base, col_count, warp, lane);
}

// ============================================================================
// Single-Pass Fused BF16 128-Row Grouped MMA + CTA-End Top-K

// ============================================================================
template <int Capacity, Cache WeightCache>
__global__ __launch_bounds__(256, 2) void bf16_fused_candidates_kernel(
    const __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ weights,
    std::int64_t* __restrict__ out_or_partials, CandidateStageParams cp, std::int32_t k,
    std::int32_t tokens, std::int32_t tok_tiles, int tok_group_size) {
    constexpr int kWarps       = 8;
    constexpr int kThreads     = kWarps * 32;
    constexpr int kRowsPerWarp = 16;
    constexpr int kBlockRows   = kWarps * kRowsPerWarp; // 128
    constexpr int kBlockK      = 64;                    // 128B full cache line/row
    constexpr int kStages      = 2;
    constexpr int kTokenMmas   = Capacity / 8;

    union ReusableStorage {
        struct {
            alignas(16) __nv_bfloat16 w[kStages][kBlockRows][kBlockK]; // 32 KiB
            alignas(16) __nv_bfloat16 x[kStages][Capacity][kBlockK];   // 2/4/8/16 KiB
        } staging;
        CandidatesEpilogueStorage<Capacity, kBlockRows> epilogue;
    };

    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto& reusable = *reinterpret_cast<ReusableStorage*>(shared_bytes);

    const int tid        = static_cast<int>(threadIdx.x);
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int gid        = lane >> 2;
    const int lid        = lane & 3;
    const auto [group, tok_tile] = candidate_tile(cp.groups, tok_tiles, tok_group_size);
    const int cta_row0   = group * kBlockRows;
    const int token_base = tok_tile * Capacity;
    const int col_count  = min(Capacity, tokens - token_base);
    if (col_count <= 0) { return; }

    // K is a positive multiple of kBlockK. Unsigned division exposes the
    // range of the loop to the compiler and lowers register pressure.
    const int k_tiles = static_cast<unsigned>(k) / kBlockK;

    const auto stage_tile = [&](int slot, int k_tile) {
        const std::int64_t k0 = static_cast<std::int64_t>(k_tile) * kBlockK;
        // 128 rows x 8 uint4 (64 BF16 = 128B) = 1024 uint4 -> 4 passes across 256 threads.
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int item   = tid + pass * kThreads;
            const int row    = item >> 3;
            const int k8     = (item & 7) << 3;
            const int g_row  = cta_row0 + row;
            const bool valid = g_row < cp.rows;
            common::cp_async_zfill<16, WeightCache>(
                &reusable.staging.w[slot][row][cand_swizzle_k64(row, k8)],
                weights + (valid ? static_cast<std::int64_t>(g_row) * k + k0 + k8 : 0),
                valid ? 16 : 0);
        }
        constexpr int kXItems = Capacity * 8;
#pragma unroll
        for (int item = tid; item < kXItems; item += kThreads) {
            const int k8             = (item & 7) << 3;
            const int tok            = item >> 3;
            const bool valid         = tok < col_count;
            const std::int64_t index = valid ? static_cast<std::int64_t>(token_base + tok) * k +
                                                   k0 + k8
                                             : 0;
            common::cp_async_zfill<16, Cache::ca>(
                &reusable.staging.x[slot][tok][cand_swizzle_k64(tok, k8)], hidden + index,
                valid ? 16 : 0);
        }
        common::cp_commit();
    };

    stage_tile(0, 0);
    if (k_tiles > 1) { stage_tile(1, 1); }

    float acc[kTokenMmas][4] = {};
    const int row0           = warp * kRowsPerWarp;

#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int slot = k_tile & 1;
        if (k_tile + 1 < k_tiles) {
            common::cp_wait<1>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ar = row0 + (lane & 7) + (((lane >> 3) & 1) << 3);
            const int ak = ks * 16 + ((lane >> 4) << 3);
            unsigned a0, a1, a2, a3;
            common::ldmatrix_x4(
                a0, a1, a2, a3,
                common::smem_addr(&reusable.staging.w[slot][ar][cand_swizzle_k64(ar, ak)]));
#pragma unroll
            for (int ni = 0; ni < kTokenMmas; ++ni) {
                const int br = ni * 8 + (lane & 7);
                const int bk = ks * 16 + (((lane >> 3) & 1) << 3);
                unsigned b0, b1;
                common::ldmatrix_x2(
                    b0, b1,
                    common::smem_addr(&reusable.staging.x[slot][br][cand_swizzle_k64(br, bk)]));
                common::mma_bf16(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3,
                                 b0, b1);
            }
        }

        if (k_tile + kStages < k_tiles) {
            __syncthreads();
            stage_tile(slot, k_tile + kStages);
        }
    }

    common::cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int ni = 0; ni < kTokenMmas; ++ni) {
        const int col0                                     = ni * 8 + 2 * lid;
        reusable.epilogue.scores[row0 + gid][col0]         = acc[ni][0];
        reusable.epilogue.scores[row0 + gid][col0 + 1]     = acc[ni][1];
        reusable.epilogue.scores[row0 + gid + 8][col0]     = acc[ni][2];
        reusable.epilogue.scores[row0 + gid + 8][col0 + 1] = acc[ni][3];
    }
    __syncthreads();

    finish_candidates_tile<Capacity, kBlockRows, kWarps>(
        reusable.epilogue, cp, out_or_partials, cta_row0, group, token_base, col_count, warp, lane);
}

template <int Capacity>
constexpr int fp8_row_cand_smem_bytes() noexcept {
    constexpr int depth = Capacity <= 32 ? 128 : 64;
    constexpr int stages = Capacity <= 32 ? 2 : 3;
    const std::size_t a = stages * depth * (128 + 2 * Capacity);
    const std::size_t b = sizeof(CandidatesEpilogueStorage<Capacity, 128>);
    return static_cast<int>(a > b ? a : b);
}

template <int Capacity>
constexpr int mxfp8_cand_smem_bytes() noexcept {
    struct St {
        alignas(16) std::uint8_t c[2][64][128];
        alignas(16) std::uint8_t s[2][64][4];
        alignas(16) __nv_bfloat16 x[2][2][Capacity][64];
    };
    const std::size_t a = sizeof(St);
    const std::size_t b = sizeof(CandidatesEpilogueStorage<Capacity, 64>);
    return static_cast<int>(a > b ? a : b);
}

template <int Capacity>
constexpr int bf16_cand_smem_bytes() noexcept {
    struct St {
        alignas(16) __nv_bfloat16 w[2][128][64];
        alignas(16) __nv_bfloat16 x[2][Capacity][64];
    };
    const std::size_t a = sizeof(St);
    const std::size_t b = sizeof(CandidatesEpilogueStorage<Capacity, 128>);
    return static_cast<int>(a > b ? a : b);
}

template <int Capacity, Cache WeightCache>
void launch_fp8_row_impl(const __nv_bfloat16* x, const std::uint8_t* codes,
                         const __nv_bfloat16* scales, std::int64_t* out_keys,
                         std::int64_t* partials, const CandidateStageParams& cp, std::int32_t k,
                         std::int32_t tokens, int dev, cudaStream_t stream) {
    constexpr int kSmem   = fp8_row_cand_smem_bytes<Capacity>();
    constexpr auto kernel = fp8_row_fused_candidates_kernel<Capacity, WeightCache>;
    if (sm12x::maybe_capture_occ(kernel, 256, kSmem)) { return; }
    (void)common::prepare_shared<kSmem, kernel>(dev);
    const std::int32_t tok_tiles = common::div_up(tokens, Capacity);
    const int width = candidate_token_group_size(common::target_chip_profile(dev), Capacity, k, tok_tiles);
    const dim3 grid(static_cast<unsigned>(cp.groups * tok_tiles));
    std::int64_t* stage1_dst = (cp.groups == 1) ? out_keys : partials;
    kernel<<<grid, 256, kSmem, stream>>>(x, codes, scales, stage1_dst, cp, k, tokens, tok_tiles, width);
    CUDA_CHECK(cudaGetLastError());
    launch_candidates_stage2(cp, partials, out_keys, tokens, stream);
}

template <int Capacity, Cache WeightCache>
void launch_mxfp8_impl(const __nv_bfloat16* x, const std::uint8_t* codes,
                       const std::uint8_t* scales, std::int64_t* out_keys, std::int64_t* partials,
                       const CandidateStageParams& cp, std::int32_t k, std::int32_t tokens,
                       int dev, cudaStream_t stream) {
    constexpr int kSmem   = mxfp8_cand_smem_bytes<Capacity>();
    constexpr auto kernel = mxfp8_fused_candidates_kernel<Capacity, WeightCache>;
    if (sm12x::maybe_capture_occ(kernel, 128, kSmem)) { return; }
    (void)common::prepare_shared<kSmem, kernel>(dev);
    const std::int32_t tok_tiles = common::div_up(tokens, Capacity);
    const int width = candidate_token_group_size(common::target_chip_profile(dev), Capacity, k, tok_tiles);
    const dim3 grid(static_cast<unsigned>(cp.groups * tok_tiles));
    std::int64_t* stage1_dst = (cp.groups == 1) ? out_keys : partials;
    kernel<<<grid, 128, kSmem, stream>>>(x, codes, scales, stage1_dst, cp, k, tokens, tok_tiles, width);
    CUDA_CHECK(cudaGetLastError());
    launch_candidates_stage2(cp, partials, out_keys, tokens, stream);
}

template <int Capacity, Cache WeightCache>
void launch_bf16_impl(const __nv_bfloat16* x, const __nv_bfloat16* w, std::int64_t* out_keys,
                      std::int64_t* partials, const CandidateStageParams& cp, std::int32_t k,
                      std::int32_t tokens, int dev, cudaStream_t stream) {
    constexpr int kSmem   = bf16_cand_smem_bytes<Capacity>();
    constexpr auto kernel = bf16_fused_candidates_kernel<Capacity, WeightCache>;
    if (sm12x::maybe_capture_occ(kernel, 256, kSmem)) { return; }
    (void)common::prepare_shared<kSmem, kernel>(dev);
    const std::int32_t tok_tiles = common::div_up(tokens, Capacity);
    const int width = candidate_token_group_size(common::target_chip_profile(dev), Capacity, k, tok_tiles);
    const dim3 grid(static_cast<unsigned>(cp.groups * tok_tiles));
    std::int64_t* stage1_dst = (cp.groups == 1) ? out_keys : partials;
    kernel<<<grid, 256, kSmem, stream>>>(x, w, stage1_dst, cp, k, tokens, tok_tiles, width);
    CUDA_CHECK(cudaGetLastError());
    launch_candidates_stage2(cp, partials, out_keys, tokens, stream);
}

} // namespace

void launch_fused_fp8_row_candidates(const __nv_bfloat16* x, const std::uint8_t* codes,
                                     const __nv_bfloat16* scales, const __nv_bfloat16* bias,
                                     std::int64_t* out_keys, void* workspace, std::int32_t rows,
                                     std::int32_t k, std::int32_t tokens, const CandidateSpec& spec,
                                     int dev, cudaStream_t stream) {
    const auto cp     = make_candidate_stage_params(rows, bias, spec, kFusedCandidatesBlockRows);
    auto* partials    = reinterpret_cast<std::int64_t*>(workspace);
    const bool use_cg = common::cached_sm_count(dev) > 64;
    auto run = [&]<int Cap>() {
        if (use_cg)
            launch_fp8_row_impl<Cap, Cache::cg>(x, codes, scales, out_keys, partials, cp, k,
                                                tokens, dev, stream);
        else
            launch_fp8_row_impl<Cap, Cache::ca>(x, codes, scales, out_keys, partials, cp, k,
                                                tokens, dev, stream);
    };
    if (tokens <= 8) {
        run.template operator()<8>();
    } else if (tokens <= 16) {
        run.template operator()<16>();
    } else if (tokens <= 32) {
        run.template operator()<32>();
    } else {
        run.template operator()<64>();
    }
}

void launch_fused_mxfp8_candidates(const __nv_bfloat16* x, const std::uint8_t* codes,
                                   const std::uint8_t* scales, const __nv_bfloat16* bias,
                                   std::int64_t* out_keys, void* workspace, std::int32_t rows,
                                   std::int32_t k, std::int32_t tokens, const CandidateSpec& spec,
                                   int dev, cudaStream_t stream) {
    const auto cp =
        make_candidate_stage_params(rows, bias, spec, kFusedCandidatesMxfp8BlockRows);
    auto* partials    = reinterpret_cast<std::int64_t*>(workspace);
    const bool use_cg = common::cached_sm_count(dev) > 64;
    auto run = [&]<int Cap>() {
        if (use_cg)
            launch_mxfp8_impl<Cap, Cache::cg>(x, codes, scales, out_keys, partials, cp, k, tokens,
                                              dev, stream);
        else
            launch_mxfp8_impl<Cap, Cache::ca>(x, codes, scales, out_keys, partials, cp, k, tokens,
                                              dev, stream);
    };
    if (tokens <= 8) {
        run.template operator()<8>();
    } else if (tokens <= 16) {
        run.template operator()<16>();
    } else if (tokens <= 32) {
        run.template operator()<32>();
    } else {
        run.template operator()<64>();
    }
}

void launch_fused_bf16_candidates(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                  const __nv_bfloat16* bias, std::int64_t* out_keys,
                                  void* workspace, std::int32_t rows, std::int32_t k,
                                  std::int32_t tokens, const CandidateSpec& spec,
                                  int dev, cudaStream_t stream) {
    const auto cp     = make_candidate_stage_params(rows, bias, spec, kFusedCandidatesBlockRows);
    auto* partials    = reinterpret_cast<std::int64_t*>(workspace);
    const bool use_cg = common::cached_sm_count(dev) > 64;
    auto run = [&]<int Cap>() {
        if (use_cg)
            launch_bf16_impl<Cap, Cache::cg>(x, w, out_keys, partials, cp, k, tokens, dev, stream);
        else
            launch_bf16_impl<Cap, Cache::ca>(x, w, out_keys, partials, cp, k, tokens, dev, stream);
    };
    if (tokens <= 8) {
        run.template operator()<8>();
    } else if (tokens <= 16) {
        run.template operator()<16>();
    } else if (tokens <= 32) {
        run.template operator()<32>();
    } else {
        run.template operator()<64>();
    }
}

void probe_fp8_bf16_mxfp8_candidates_occ(int dev, std::vector<CandidatesOccInfo>& out) {
    const bool use_cg = common::cached_sm_count(dev) > 64;
    auto probe_bf16 = [&]<int Cap>(CandidatesKernelId id, const char* name) {
        constexpr int smem = bf16_cand_smem_bytes<Cap>();
        out.push_back(use_cg
                          ? probe_candidates_kernel_attrs(
                                id, name, bf16_fused_candidates_kernel<Cap, Cache::cg>, 256, smem)
                          : probe_candidates_kernel_attrs(
                                id, name, bf16_fused_candidates_kernel<Cap, Cache::ca>, 256, smem));
    };
    auto probe_fp8 = [&]<int Cap>(CandidatesKernelId id, const char* name) {
        constexpr int smem = fp8_row_cand_smem_bytes<Cap>();
        out.push_back(use_cg
                          ? probe_candidates_kernel_attrs(
                                id, name, fp8_row_fused_candidates_kernel<Cap, Cache::cg>, 256,
                                smem)
                          : probe_candidates_kernel_attrs(
                                id, name, fp8_row_fused_candidates_kernel<Cap, Cache::ca>, 256,
                                smem));
    };
    auto probe_mxfp8 = [&]<int Cap>(CandidatesKernelId id, const char* name) {
        constexpr int smem = mxfp8_cand_smem_bytes<Cap>();
        out.push_back(use_cg
                          ? probe_candidates_kernel_attrs(
                                id, name, mxfp8_fused_candidates_kernel<Cap, Cache::cg>, 128, smem)
                          : probe_candidates_kernel_attrs(
                                id, name, mxfp8_fused_candidates_kernel<Cap, Cache::ca>, 128, smem));
    };

    probe_bf16.template operator()<8>(CandidatesKernelId::kBf16Grouped128_T8,
                                      "cand_bf16_grouped_128x8");
    probe_bf16.template operator()<16>(CandidatesKernelId::kBf16Grouped128_T16,
                                       "cand_bf16_grouped_128x16");
    probe_bf16.template operator()<32>(CandidatesKernelId::kBf16Grouped128_T32,
                                       "cand_bf16_grouped_128x32");
    probe_bf16.template operator()<64>(CandidatesKernelId::kBf16Grouped128_T64,
                                       "cand_bf16_grouped_128x64");

    probe_fp8.template operator()<8>(CandidatesKernelId::kFp8RowGrouped128_T8,
                                     "cand_fp8_row_grouped_128x8");
    probe_fp8.template operator()<16>(CandidatesKernelId::kFp8RowGrouped128_T16,
                                      "cand_fp8_row_grouped_128x16");
    probe_fp8.template operator()<32>(CandidatesKernelId::kFp8RowGrouped128_T32,
                                      "cand_fp8_row_grouped_128x32");
    probe_fp8.template operator()<64>(CandidatesKernelId::kFp8RowGrouped128_T64,
                                      "cand_fp8_row_grouped_128x64");

    probe_mxfp8.template operator()<8>(CandidatesKernelId::kMxfp8Grouped64_T8,
                                       "cand_mxfp8_grouped_64x8");
    probe_mxfp8.template operator()<16>(CandidatesKernelId::kMxfp8Grouped64_T16,
                                        "cand_mxfp8_grouped_64x16");
    probe_mxfp8.template operator()<32>(CandidatesKernelId::kMxfp8Grouped64_T32,
                                        "cand_mxfp8_grouped_64x32");
    probe_mxfp8.template operator()<64>(CandidatesKernelId::kMxfp8Grouped64_T64,
                                        "cand_mxfp8_grouped_64x64");
}

} // namespace ninfer::ops::sm12x::candidates
