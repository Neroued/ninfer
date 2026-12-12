#include "shared/sm12x/attention/qsa/launch.h"

#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/core/hadamard.cuh"
#include "shared/sm12x/attention/core/kv_codec.cuh"
#include "shared/sm12x/attention/core/page_accessor.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {
namespace {

constexpr float kQsaScaleLog2E = 1.4426950408889634074F / 16.0F; // log2(e) / sqrt(256)

// Union tile descriptor for Prefill (T >= 8): ~12 KB per 8-query tile, O(1) independent of L!
struct QsaUnionTile {
    static constexpr int kUnionLimit   = 1024;
    static constexpr int kSubLimit     = 768;
    static constexpr int kMaxIds       = 1536; // 2 * kSubLimit
    static constexpr int kKindEmpty    = 0;
    static constexpr int kKindUnion8   = 2;
    static constexpr int kKindSub4     = 3;
    static constexpr int kKindFallback = 4;

    std::int32_t kind         = kKindEmpty;
    std::int32_t count        = 0; // Union8 blocks or Dense max_tokens
    std::int32_t sub_count[2] = {0, 0};
    std::uint32_t live_mask   = 0;
    std::int32_t table_row    = 0;
    std::int32_t q_start      = 0;
    std::int32_t q_count      = 0;
    std::int32_t ids[kMaxIds];
    std::uint32_t masks[kMaxIds];
};
static_assert(sizeof(QsaUnionTile) <= common::kQsaUnionTileMaxBytes);

__device__ __forceinline__ int locate_ragged_seq_gqa(const std::int32_t* cu_seqlens, int num_seqs,
                                                     int q) {
    int lo = 0;
    int hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= q) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecUsesF16Q() {
    return Codec != common::KvCodecKind::Bf16F16 && Codec != common::KvCodecKind::Bf16Bf16;
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecUsesF16V() {
    return Codec != common::KvCodecKind::Bf16Bf16;
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecHadK() {
    return Codec != common::KvCodecKind::Bf16F16 && Codec != common::KvCodecKind::Bf16Bf16;
}

template <common::KvCodecKind Codec>
__host__ __device__ constexpr bool kCodecHadV() {
    return Codec == common::KvCodecKind::Nvfp4G16 || Codec == common::KvCodecKind::K8V4;
}

template <common::KvCodecKind Codec>
__device__ __forceinline__ void qsa_mma_qk(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                           unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
    if constexpr (kCodecUsesF16Q<Codec>()) {
        common::mma_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    } else {
        common::mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
}

template <common::KvCodecKind Codec>
__device__ __forceinline__ void qsa_mma_pv(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                           unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
    if constexpr (kCodecUsesF16V<Codec>()) {
        common::mma_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    } else {
        common::mma_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
    }
}

template <common::KvCodecKind Codec>
__device__ __forceinline__ std::uint32_t qsa_pack_p(float lo, float hi) {
    if constexpr (kCodecUsesF16V<Codec>()) {
        return common::pack_f16x2(lo, hi);
    } else {
        return common::pack_bf16x2(lo, hi);
    }
}

// Stage 1 query head (256 dims) into XOR-swizzled SMEM row `dst_row` (BF16 or FP16 depending on Codec),
// applying H256/16 Hadamard when kCodecHadK<Codec>() is true. Full warp collaborates!
template <common::KvCodecKind Codec>
__device__ __forceinline__ void prepare_q_head_to_smem_warp(const __nv_bfloat16* src_q,
                                                            std::uint16_t* dst_row, int lane) {
    const uint4 raw = common::load_vec<uint4>(src_q + lane * 8);
    float vals[8];
    const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
    const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
    const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
    const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
    vals[0] = p0.x; vals[1] = p0.y; vals[2] = p1.x; vals[3] = p1.y;
    vals[4] = p2.x; vals[5] = p2.y; vals[6] = p3.x; vals[7] = p3.y;

    if constexpr (kCodecHadK<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }

    uint4 packed;
    if constexpr (kCodecUsesF16Q<Codec>()) {
        packed = make_uint4(common::pack_f16x2(vals[0], vals[1]),
                            common::pack_f16x2(vals[2], vals[3]),
                            common::pack_f16x2(vals[4], vals[5]),
                            common::pack_f16x2(vals[6], vals[7]));
    } else {
        packed = raw; // Unquantized K has no Hadamard -> exact BF16 copy!
    }
    // Note: row swizzle applied by caller via swizzle_xor_64(row, lane*8)!
    common::store_vec(dst_row, packed);
}

// ============================================================================
// REGIME 1: Decode / Verify Split-Block + Split-D MMA Kernel
//   Instantiated for GqaRatio G in {4, 6, 8, 12} x all 6 KV codecs.
//   8 warps (256 threads) = 4 SeqWarps x 2 DimWarps (slice 0: d=0..127, slice 1: d=128..255).
//   Processes N = 64 KV tokens (16 4-token blocks) per step in 32 KB aliased SMEM!
// ============================================================================
template <common::KvCodecKind Codec, int G, bool IsRagged, bool OnlyFallback>
__global__ __launch_bounds__(256, 2) void qsa_sparse_gqa_split_d_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    static_assert(G <= 16);
    constexpr int kN        = 64; // 16 blocks x 4 tokens
    constexpr int kD        = 256;
    constexpr int kHalfD    = 128;
    constexpr int kPvNt     = kHalfD / 8; // 16 N-tiles per DimWarp

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int seq_w = warp >> 1; // 0..3
    const int slice = warp & 1;  // 0: d=0..127, 1: d=128..255

    const int Q = a.is_ragged ? a.tokens : (a.tokens * a.batch);
    int q       = 0;
    int hkv     = 0;
    int split   = 0;
    if constexpr (OnlyFallback) {
        q     = static_cast<int>(blockIdx.x);
        hkv   = static_cast<int>(blockIdx.y);
        split = 0;
        const auto* tiles = static_cast<const QsaUnionTile*>(a.ws_union_tiles);
        int tile_idx      = 0;
        if constexpr (!IsRagged) {
            const int b = q / a.tokens;
            const int t = q % a.tokens;
            tile_idx    = b * ((a.tokens + 7) / 8) + (t >> 3);
        } else {
            tile_idx = q >> 3;
        }
        if (tiles[tile_idx].kind != QsaUnionTile::kKindFallback) { return; }
    } else {
        const int pair = static_cast<int>(blockIdx.x) / a.max_splits_q;
        split          = static_cast<int>(blockIdx.x) % a.max_splits_q;
        q              = pair / a.geom.kv_heads;
        hkv            = pair % a.geom.kv_heads;
    }
    if (q >= Q) { return; }

    int seg   = 0;
    bool live = true;
    if constexpr (!IsRagged) {
        seg = q / a.tokens;
        const int t = q % a.tokens;
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) { live = false; }
    } else {
        seg = locate_ragged_seq_gqa(a.cu_seqlens, a.num_seqs, q);
    }

    const int first_qh = hkv * G;
    const auto zero_heads = [&]() {
        auto* out_base = static_cast<__nv_bfloat16*>(a.out) +
                         (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh) * kD;
        for (int i = tid; i < G * (kD / 8); i += 256) {
            common::store_vec(out_base + i * 8, make_uint4(0, 0, 0, 0));
        }
        if (!OnlyFallback && a.max_splits_q > 1 && tid < G) {
            const std::int64_t slot0 =
                (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads +
                first_qh + tid;
            a.ws_ml[slot0 * 2 + 1] = -1.0F;
        }
    };

    if (!live) {
        if (split == 0) { zero_heads(); }
        return;
    }

    const int pos = a.positions[q];
    if (pos < 0) {
        if (split == 0) { zero_heads(); }
        return;
    }

    const int C          = (pos + 1) / 4;
    const int tail_len   = (pos + 1) - 4 * C;
    const int blk_cnt    = min(a.top_k, max(0, a.block_counts[q]));
    const int total_blks = blk_cnt + (tail_len > 0 ? 1 : 0);
    if (total_blks <= 0) {
        if (split == 0) { zero_heads(); }
        return;
    }

    const int eff_splits =
        (OnlyFallback || a.max_splits_q <= 1 || total_blks <= 16)
            ? 1
            : min(a.max_splits_q, (total_blks + 15) / 16);
    if (split >= eff_splits) { return; }

    const int blk_begin = (split * total_blks) / eff_splits;
    const int blk_end   = ((split + 1) * total_blks) / eff_splits;
    const std::int32_t table_row = a.table_rows[seg];

    // SMEM layout (~39 KB, fits 2 CTAs/SM comfortably!):
    //   kv_smem:    64 x 256 x 2B = 32,768 B (also reused for Q init & cross-SeqWarp merge!)
    //   score_half: 4 seq_w x 2 dim_w x 2 nt x 32 lanes x 4 floats = 8,192 B (Wait: only 1 float4 per lane per nt = 4*2*2*32*16B = 8 KB!)
    //   blk_meta:   16 page ptrs + 16 slot0 + 16 len (~256 B)
    extern __shared__ __align__(128) unsigned char smem[];
    auto* kv_smem    = reinterpret_cast<std::uint16_t*>(smem);
    auto* score_smem = reinterpret_cast<float*>(smem + kN * kD * sizeof(std::uint16_t));
    auto* page_ptrs  = reinterpret_cast<const std::uint8_t**>(score_smem + 4 * 2 * 2 * 32 * 4);
    auto* tok0_arr   = reinterpret_cast<std::uint32_t*>(page_ptrs + 16);
    auto* blen_arr   = reinterpret_cast<int*>(tok0_arr + 16);

    // 1. Prepare Q [G, 256] (padded to [16, 256]) into swizzled kv_smem[0..15][256]
    const auto* q_base = static_cast<const __nv_bfloat16*>(a.query) +
                         (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh) * kD;
    for (int h = warp; h < 16; h += 8) {
        if (h < G) {
            const uint4 raw = common::load_vec<uint4>(q_base + h * kD + lane * 8);
            float vals[8];
            const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
            const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
            const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
            vals[0] = p0.x; vals[1] = p0.y; vals[2] = p1.x; vals[3] = p1.y;
            vals[4] = p2.x; vals[5] = p2.y; vals[6] = p3.x; vals[7] = p3.y;
            if constexpr (kCodecHadK<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }
            uint4 packed;
            if constexpr (kCodecUsesF16Q<Codec>()) {
                packed = make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                    common::pack_f16x2(vals[2], vals[3]),
                                    common::pack_f16x2(vals[4], vals[5]),
                                    common::pack_f16x2(vals[6], vals[7]));
            } else {
                packed = raw;
            }
            common::store_vec(kv_smem + h * kD + common::swizzle_xor_64(h, lane * 8), packed);
        } else {
            common::store_vec(kv_smem + h * kD + common::swizzle_xor_64(h, lane * 8),
                              make_uint4(0, 0, 0, 0));
        }
    }
    __syncthreads();

    // Load Q fragments into registers for this DimWarp's 128-dim slice (8 K-steps x 4 regs = 32 regs)
    unsigned qf[kHalfD / 16][4];
#pragma unroll
    for (int ks = 0; ks < kHalfD / 16; ++ks) {
        const int r = (lane & 7) + ((lane >> 3) & 1) * 8;
        const int d = slice * kHalfD + ks * 16 + (lane >> 4) * 8;
        common::ldmatrix_x4(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                            common::smem_addr(kv_smem + r * kD + common::swizzle_xor_64(r, d)));
    }
    __syncthreads();

    float acc[kPvNt][4]{};
    float m_row[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_row[2] = {0.0F, 0.0F};

    const std::int32_t* q_bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;

    for (int b0 = blk_begin; b0 < blk_end; b0 += 16) {
        const int nb = min(16, blk_end - b0);
        // 16 threads resolve physical pages for up to 16 4-token blocks (4x fewer page lookups!)
        if (tid < 16) {
            if (tid < nb) {
                const int bi = b0 + tid;
                const bool is_tail = (bi == blk_cnt);
                const int g_blk    = is_tail ? C : __ldg(q_bids + bi);
                const std::uint32_t p0_tok   = static_cast<std::uint32_t>(g_blk) * 4U;
                const std::uint32_t page_idx = p0_tok >> a.main_desc.page_shift;
                const std::uint64_t pg_off =
                    resolve_logical_page_offset_any(a.main_desc, table_row, page_idx);
                page_ptrs[tid] = (pg_off != context::kInvalidByteOffset)
                                     ? (a.main_desc.arena_base + pg_off)
                                     : nullptr;
                tok0_arr[tid] = p0_tok & a.main_desc.page_mask;
                blen_arr[tid] = is_tail ? tail_len : 4;
            } else {
                page_ptrs[tid] = nullptr;
                tok0_arr[tid]  = 0;
                blen_arr[tid]  = 0;
            }
        }
        __syncthreads();

        // Collaboratively decode 64 x 256 K into swizzled kv_smem (256 threads x 8 chunks of 8 elems)
        for (int i = tid; i < kN * (kD / 8); i += 256) {
            const int row  = i >> 5;       // 0..63
            const int col8 = (i & 31) * 8; // 0..248
            const int bi   = row >> 2;
            const int sub  = row & 3;
            auto* dst      = kv_smem + row * kD + common::swizzle_xor_64(row, col8);
            const auto* pg = page_ptrs[bi];
            if (pg != nullptr && sub < blen_arr[bi]) {
                const int4 dec = kv_decode8_to_mma_vec<Codec, false>(
                    pg, a.main_desc.k_data_off, a.main_desc.k_scale_off, kD, hkv,
                    tok0_arr[bi] + static_cast<std::uint32_t>(sub), a.main_desc.block_tokens, col8);
                common::store_vec(dst, dec);
            } else {
                common::store_vec(dst, make_uint4(0, 0, 0, 0));
            }
        }
        __syncthreads();

        // Partial QK MMA over this DimWarp's 128-dim half (16 tokens = 2 N-tiles per SeqWarp)
        float part_s[2][4]{};
#pragma unroll
        for (int ks = 0; ks < kHalfD / 16; ++ks) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int row = seq_w * 16 + nt * 8 + (lane & 7);
                const int d   = slice * kHalfD + ks * 16 + ((lane >> 3) & 1) * 8;
                unsigned b0_f, b1_f;
                common::ldmatrix_x2(
                    b0_f, b1_f,
                    common::smem_addr(kv_smem + row * kD + common::swizzle_xor_64(row, d)));
                qsa_mma_qk<Codec>(part_s[nt][0], part_s[nt][1], part_s[nt][2], part_s[nt][3],
                                  qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0_f, b1_f);
            }
        }

        // Exchange half-scores between slice 0 and slice 1 via score_smem
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float* sp = score_smem + (((seq_w * 2 + slice) * 2 + nt) * 32 + lane) * 4;
            common::store_vec(sp, make_float4(part_s[nt][0], part_s[nt][1], part_s[nt][2],
                                              part_s[nt][3]));
        }
        __syncthreads();

        // Combine full 256D scores + mask invalid slots + online softmax!
        float s_full[2][4];
        float tile_max[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float* partner =
                score_smem + (((seq_w * 2 + (1 - slice)) * 2 + nt) * 32 + lane) * 4;
            const float4 ov = common::load_vec<float4>(partner);
            s_full[nt][0]   = part_s[nt][0] + ov.x;
            s_full[nt][1]   = part_s[nt][1] + ov.y;
            s_full[nt][2]   = part_s[nt][2] + ov.z;
            s_full[nt][3]   = part_s[nt][3] + ov.w;

            const int col0 = seq_w * 16 + nt * 8 + (lane & 3) * 2;
            const int col1 = col0 + 1;
            const bool v0  = (page_ptrs[col0 >> 2] != nullptr) && ((col0 & 3) < blen_arr[col0 >> 2]);
            const bool v1  = (page_ptrs[col1 >> 2] != nullptr) && ((col1 & 3) < blen_arr[col1 >> 2]);
            if (!v0) {
                s_full[nt][0] = -CUDART_INF_F;
                s_full[nt][2] = -CUDART_INF_F;
            }
            if (!v1) {
                s_full[nt][1] = -CUDART_INF_F;
                s_full[nt][3] = -CUDART_INF_F;
            }
            tile_max[0] = fmaxf(tile_max[0], fmaxf(s_full[nt][0], s_full[nt][1]));
            tile_max[1] = fmaxf(tile_max[1], fmaxf(s_full[nt][2], s_full[nt][3]));
        }

        // Reduce tile_max across 4 lanes sharing the same row (lane%4 = 0..3)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 1));
            tile_max[r] = fmaxf(tile_max[r], __shfl_xor_sync(0xffffffffU, tile_max[r], 2));
        }

        float alpha[2] = {1.0F, 1.0F};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (tile_max[r] > m_row[r]) {
                alpha[r] = (m_row[r] == -CUDART_INF_F)
                               ? 0.0F
                               : exp2f((m_row[r] - tile_max[r]) * kQsaScaleLog2E);
                m_row[r] = tile_max[r];
                l_row[r] *= alpha[r];
            }
        }
#pragma unroll
        for (int n = 0; n < kPvNt; ++n) {
            acc[n][0] *= alpha[0];
            acc[n][1] *= alpha[0];
            acc[n][2] *= alpha[1];
            acc[n][3] *= alpha[1];
        }

        unsigned pf[4];
        float p_sum[2] = {0.0F, 0.0F};
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float p0 = (s_full[nt][0] > -1e30F)
                                 ? exp2f((s_full[nt][0] - m_row[0]) * kQsaScaleLog2E)
                                 : 0.0F;
            const float p1 = (s_full[nt][1] > -1e30F)
                                 ? exp2f((s_full[nt][1] - m_row[0]) * kQsaScaleLog2E)
                                 : 0.0F;
            const float p2 = (s_full[nt][2] > -1e30F)
                                 ? exp2f((s_full[nt][2] - m_row[1]) * kQsaScaleLog2E)
                                 : 0.0F;
            const float p3 = (s_full[nt][3] > -1e30F)
                                 ? exp2f((s_full[nt][3] - m_row[1]) * kQsaScaleLog2E)
                                 : 0.0F;
            p_sum[0] += p0 + p1;
            p_sum[1] += p2 + p3;
            pf[nt * 2 + 0] = qsa_pack_p<Codec>(p0, p1);
            pf[nt * 2 + 1] = qsa_pack_p<Codec>(p2, p3);
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            p_sum[r] += __shfl_xor_sync(0xffffffffU, p_sum[r], 1);
            p_sum[r] += __shfl_xor_sync(0xffffffffU, p_sum[r], 2);
            l_row[r] += p_sum[r];
        }

        // Load & decode 64 x 256 V into the exact same aliased kv_smem!
        __syncthreads();
        for (int i = tid; i < kN * (kD / 8); i += 256) {
            const int row  = i >> 5;
            const int col8 = (i & 31) * 8;
            const int bi   = row >> 2;
            const int sub  = row & 3;
            auto* dst      = kv_smem + row * kD + common::swizzle_xor_64(row, col8);
            const auto* pg = page_ptrs[bi];
            if (pg != nullptr && sub < blen_arr[bi]) {
                const int4 dec = kv_decode8_to_mma_vec<Codec, true>(
                    pg, a.main_desc.v_data_off, a.main_desc.v_scale_off, kD, hkv,
                    tok0_arr[bi] + static_cast<std::uint32_t>(sub), a.main_desc.block_tokens, col8);
                common::store_vec(dst, dec);
            } else {
                common::store_vec(dst, make_uint4(0, 0, 0, 0));
            }
        }
        __syncthreads();

        // Split-D PV MMA: each DimWarp accumulates its own 128-dim slice (16 N-tiles)!
#pragma unroll
        for (int n = 0; n < kPvNt; ++n) {
            const int row = seq_w * 16 + (lane & 15);
            const int d   = slice * kHalfD + n * 8;
            unsigned v0, v1;
            common::ldmatrix_x2_t(
                v0, v1, common::smem_addr(kv_smem + row * kD + common::swizzle_xor_64(row, d)));
            qsa_mma_pv<Codec>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2],
                              pf[3], v0, v1);
        }
        __syncthreads();
    }

    // Cross-SeqWarp reduction in SMEM (reuse kv_smem + score_smem = 40 KB >= 4*G*256*4 = 48 KB for G=12?
    // Wait: for G=12, 4*12*256*4 = 49,152 B > 40 KB! Reduce 1 half-slice at a time or 4 heads at a time!
    // Even cleaner: reduce 2 SeqWarps + 2 slices via (4 seq_w x 8 heads x 256 = 32 KB) in 2 passes for G > 8!)
    auto* red_acc = reinterpret_cast<float*>(smem); // >= 32 KB -> holds 4 x 8 x 256 floats (32 KB)!
    auto* red_ml  = reinterpret_cast<float*>(smem + 32768); // holds 4 x 16 x 2 floats (512 B)!

    // Publish (m, l) for all G heads from slice == 0
    if (slice == 0 && (lane & 3) == 0) {
        const int r0 = lane >> 2;
        const int r1 = r0 + 8;
        if (r0 < G) {
            red_ml[(seq_w * 16 + r0) * 2 + 0] = m_row[0];
            red_ml[(seq_w * 16 + r0) * 2 + 1] = l_row[0];
        }
        if (r1 < G) {
            red_ml[(seq_w * 16 + r1) * 2 + 0] = m_row[1];
            red_ml[(seq_w * 16 + r1) * 2 + 1] = l_row[1];
        }
    }
    __syncthreads();

    // Reduce heads in two groups: pass 0 = heads 0..min(G,8)-1 (r=0), pass 1 = heads 8..G-1 (r=1)
    constexpr int kPasses = (G > 8) ? 2 : 1;
    const auto* gate_base = static_cast<const __nv_bfloat16*>(a.output_gate) +
                            (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh) * kD;
    auto* out_base = static_cast<__nv_bfloat16*>(a.out) +
                     (static_cast<std::int64_t>(q) * a.geom.query_heads + first_qh) * kD;

#pragma unroll
    for (int pass = 0; pass < kPasses; ++pass) {
        const int h_off   = pass * 8;
        const int h_cnt   = min(8, G - h_off);
        const int h_local = lane >> 2;
        if (h_local < h_cnt) {
#pragma unroll
            for (int n = 0; n < kPvNt; ++n) {
                const int d = slice * kHalfD + n * 8 + (lane & 3) * 2;
                float* dst  = red_acc + (seq_w * 8 + h_local) * kD + d;
                dst[0]      = acc[n][pass * 2 + 0];
                dst[1]      = acc[n][pass * 2 + 1];
            }
        }
        __syncthreads();

        // 1 warp per head (warps 0 .. h_cnt-1) merges all 4 SeqWarps across full 256 dims!
        if (warp < h_cnt) {
            const int h_abs = h_off + warp;
            float m_all     = -CUDART_INF_F;
            float ms[4], ls[4];
#pragma unroll
            for (int sw = 0; sw < 4; ++sw) {
                ms[sw] = red_ml[(sw * 16 + h_abs) * 2 + 0];
                ls[sw] = red_ml[(sw * 16 + h_abs) * 2 + 1];
                m_all  = fmaxf(m_all, ms[sw]);
            }
            float w_s[4];
            float l_all = 0.0F;
#pragma unroll
            for (int sw = 0; sw < 4; ++sw) {
                w_s[sw] = (ls[sw] > 0.0F && m_all > -1e30F)
                              ? exp2f((ms[sw] - m_all) * kQsaScaleLog2E)
                              : 0.0F;
                l_all += w_s[sw] * ls[sw];
            }

            float vals[8]{};
            const int d0 = lane * 8;
#pragma unroll
            for (int sw = 0; sw < 4; ++sw) {
                if (w_s[sw] > 0.0F) {
                    const float4 a0 = common::load_vec<float4>(red_acc + (sw * 8 + warp) * kD + d0);
                    const float4 a1 =
                        common::load_vec<float4>(red_acc + (sw * 8 + warp) * kD + d0 + 4);
                    vals[0] = fmaf(w_s[sw], a0.x, vals[0]);
                    vals[1] = fmaf(w_s[sw], a0.y, vals[1]);
                    vals[2] = fmaf(w_s[sw], a0.z, vals[2]);
                    vals[3] = fmaf(w_s[sw], a0.w, vals[3]);
                    vals[4] = fmaf(w_s[sw], a1.x, vals[4]);
                    vals[5] = fmaf(w_s[sw], a1.y, vals[5]);
                    vals[6] = fmaf(w_s[sw], a1.z, vals[6]);
                    vals[7] = fmaf(w_s[sw], a1.w, vals[7]);
                }
            }

            if (eff_splits == 1) {
                const float inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
#pragma unroll
                for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
                if constexpr (kCodecHadV<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }
                const uint4 graw = common::load_vec<uint4>(gate_base + h_abs * kD + d0);
                const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                vals[0] *= common::sigmoid(g0.x);
                vals[1] *= common::sigmoid(g0.y);
                vals[2] *= common::sigmoid(g1.x);
                vals[3] *= common::sigmoid(g1.y);
                vals[4] *= common::sigmoid(g2.x);
                vals[5] *= common::sigmoid(g2.y);
                vals[6] *= common::sigmoid(g3.x);
                vals[7] *= common::sigmoid(g3.y);
                common::store_vec(
                    out_base + h_abs * kD + d0,
                    make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                               common::pack_bf16x2(vals[2], vals[3]),
                               common::pack_bf16x2(vals[4], vals[5]),
                               common::pack_bf16x2(vals[6], vals[7])));
                if (!OnlyFallback && a.max_splits_q > 1 && lane == 0) {
                    const std::int64_t slot0 =
                        (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads +
                        first_qh + h_abs;
                    a.ws_ml[slot0 * 2 + 1] = -1.0F;
                }
            } else {
                const std::int64_t slot =
                    (static_cast<std::int64_t>(q) * a.max_splits_q + split) * a.geom.query_heads +
                    first_qh + h_abs;
                common::store_vec(a.ws_acc + slot * kD + d0,
                                  make_float4(vals[0], vals[1], vals[2], vals[3]));
                common::store_vec(a.ws_acc + slot * kD + d0 + 4,
                                  make_float4(vals[4], vals[5], vals[6], vals[7]));
                if (lane == 0) {
                    a.ws_ml[slot * 2 + 0] = m_all;
                    a.ws_ml[slot * 2 + 1] = l_all;
                }
            }
        }
        __syncthreads();
    }

    if (!OnlyFallback && a.max_splits_q > 1 && tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// REGIME 1B: PDL-Chained 1-Warp-Per-(q,h) Split Merge + Hadamard-V + Sigmoid Gate
// ============================================================================
__global__ __launch_bounds__(32) void qsa_sparse_gqa_merge_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    constexpr int kD = 256;
    const int lane   = static_cast<int>(threadIdx.x);
    const int qh_idx = static_cast<int>(blockIdx.x);
    const int q      = qh_idx / a.geom.query_heads;
    const int h      = qh_idx % a.geom.query_heads;

    pdl::wait_for_dependencies();

    const std::int64_t slot0 =
        (static_cast<std::int64_t>(q) * a.max_splits_q) * a.geom.query_heads + h;
    if (a.ws_ml[slot0 * 2 + 1] < 0.0F) { return; }

    const int pos      = a.positions[q];
    const int C        = (pos >= 0) ? ((pos + 1) / 4) : 0;
    const int tail_len = (pos >= 0) ? ((pos + 1) - 4 * C) : 0;
    const int blk_cnt  = min(a.top_k, max(0, a.block_counts[q]));
    const int total_blks = blk_cnt + (tail_len > 0 ? 1 : 0);
    const int eff_splits =
        (total_blks <= 16) ? 1 : min(a.max_splits_q, (total_blks + 15) / 16);

    float m_all = -CUDART_INF_F;
    for (int sp = 0; sp < eff_splits; ++sp) {
        const std::int64_t slot = slot0 + static_cast<std::int64_t>(sp) * a.geom.query_heads;
        if (a.ws_ml[slot * 2 + 1] > 0.0F) { m_all = fmaxf(m_all, a.ws_ml[slot * 2 + 0]); }
    }

    float vals[8]{};
    float l_all  = 0.0F;
    const int d0 = lane * 8;
    for (int sp = 0; sp < eff_splits; ++sp) {
        const std::int64_t slot = slot0 + static_cast<std::int64_t>(sp) * a.geom.query_heads;
        const float ls          = a.ws_ml[slot * 2 + 1];
        if (ls > 0.0F && m_all > -1e30F) {
            const float w   = exp2f((a.ws_ml[slot * 2 + 0] - m_all) * kQsaScaleLog2E);
            l_all += w * ls;
            const float4 a0 = common::load_vec<float4>(a.ws_acc + slot * kD + d0);
            const float4 a1 = common::load_vec<float4>(a.ws_acc + slot * kD + d0 + 4);
            vals[0]         = fmaf(w, a0.x, vals[0]);
            vals[1]         = fmaf(w, a0.y, vals[1]);
            vals[2]         = fmaf(w, a0.z, vals[2]);
            vals[3]         = fmaf(w, a0.w, vals[3]);
            vals[4]         = fmaf(w, a1.x, vals[4]);
            vals[5]         = fmaf(w, a1.y, vals[5]);
            vals[6]         = fmaf(w, a1.z, vals[6]);
            vals[7]         = fmaf(w, a1.w, vals[7]);
        }
    }

    const float inv_l = (l_all > 0.0F) ? (1.0F / l_all) : 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) { vals[i] *= inv_l; }
    if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }

    const auto* gate = static_cast<const __nv_bfloat16*>(a.output_gate) +
                       static_cast<std::int64_t>(qh_idx) * kD + d0;
    const uint4 graw = common::load_vec<uint4>(gate);
    const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
    const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
    const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
    const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
    vals[0] *= common::sigmoid(g0.x);
    vals[1] *= common::sigmoid(g0.y);
    vals[2] *= common::sigmoid(g1.x);
    vals[3] *= common::sigmoid(g1.y);
    vals[4] *= common::sigmoid(g2.x);
    vals[5] *= common::sigmoid(g2.y);
    vals[6] *= common::sigmoid(g3.x);
    vals[7] *= common::sigmoid(g3.y);

    auto* out = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(qh_idx) * kD + d0;
    common::store_vec(out, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                      common::pack_bf16x2(vals[2], vals[3]),
                                      common::pack_bf16x2(vals[4], vals[5]),
                                      common::pack_bf16x2(vals[6], vals[7])));
}

// ============================================================================
// REGIME 2: Prefill Double-Buffered union8 / sub4 / dense MMA Pipeline
//   Kernel 2A: Classify each 8-query tile on device (Graph-safe, zero ContextBucket!)
//   Kernel 2B: 8-warp (1 warp per query) double-buffered K<->V MMA with 8x KV reuse!
// ============================================================================
template <bool IsRagged>
__global__ __launch_bounds__(256) void qsa_classify_union_tiles_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    constexpr int kSlots = 2048;
    const int tid        = static_cast<int>(threadIdx.x);
    const int m          = tid >> 5;
    const int lane       = tid & 31;
    const int tile_idx   = static_cast<int>(blockIdx.x);
    auto& tile           = static_cast<QsaUnionTile*>(a.ws_union_tiles)[tile_idx];

    int q_start = 0;
    int q_count = 0;
    int seg     = 0;
    bool cross_seg = false;
    if constexpr (!IsRagged) {
        const int tiles_per_b = (a.tokens + 7) / 8;
        seg                   = tile_idx / tiles_per_b;
        const int t0          = (tile_idx % tiles_per_b) * 8;
        const int lim =
            (a.valid_cols != nullptr) ? min(a.tokens, max(0, a.valid_cols[seg])) : a.tokens;
        q_start = seg * a.tokens + t0;
        q_count = max(0, min(8, lim - t0));
    } else {
        q_start = tile_idx * 8;
        q_count = max(0, min(8, a.tokens - q_start));
        if (q_count > 0) {
            seg = locate_ragged_seq_gqa(a.cu_seqlens, a.num_seqs, q_start);
            if (q_start + q_count > a.cu_seqlens[seg + 1]) { cross_seg = true; }
        }
    }

    if (tid == 0) {
        tile.q_start   = q_start;
        tile.q_count   = q_count;
        tile.table_row = (q_count > 0 && !cross_seg) ? a.table_rows[seg] : 0;
        tile.live_mask = 0;
        tile.count     = 0;
        tile.sub_count[0] = 0;
        tile.sub_count[1] = 0;
    }
    if (cross_seg) {
        if (tid == 0) { tile.kind = QsaUnionTile::kKindFallback; }
        if (tid == 0) { pdl::trigger_dependents(); }
        return;
    }

    const bool my_live = (m < q_count) && (a.positions[q_start + m] >= 0);
    const int pos      = my_live ? a.positions[q_start + m] : -1;
    const int C        = my_live ? ((pos + 1) / 4) : 0;
    const int tail_len = my_live ? ((pos + 1) - 4 * C) : 0;
    const int bcnt     = my_live ? min(a.top_k, max(0, a.block_counts[q_start + m])) : 0;

    const unsigned any_live = __syncthreads_or(my_live ? 1 : 0);
    if (!any_live) {
        if (tid == 0) {
            tile.kind = QsaUnionTile::kKindEmpty;
            pdl::trigger_dependents();
        }
        return;
    }

    // Check Dense fast path: every live query has bcnt == C and pos + 1 <= 2048 and standard blocks 0..C-1?
    // Wait: to be 100% safe even if caller passes custom block_ids with bcnt == C, only take Dense
    // when block_ids are NOT permuted OR just run Union8 (which takes ~1 us and is ALWAYS exact for any block_ids!).
    // Wait: Union8 handles C <= 512 trivially in 1 hash pass AND verifies exact block_ids! Let's run Union8 -> Sub4 -> Fallback!

    __shared__ int h_ids[kSlots];
    __shared__ unsigned h_masks[kSlots];
    __shared__ int h_used;
    __shared__ int h_written;
    __shared__ unsigned s_live_mask;

    const auto clear_hash = [&]() {
        for (int i = tid; i < kSlots; i += 256) {
            h_ids[i]   = -1;
            h_masks[i] = 0U;
        }
        if (tid == 0) {
            h_used    = 0;
            h_written = 0;
        }
        __syncthreads();
    };

    if (tid == 0) { s_live_mask = 0U; }
    clear_hash();
    if (lane == 0 && my_live) { atomicOr(&s_live_mask, 1U << m); }
    __syncthreads();
    if (tid == 0) { tile.live_mask = s_live_mask; }

    const std::int32_t* my_bids =
        my_live ? (a.block_ids + static_cast<std::int64_t>(q_start + m) * a.top_k) : nullptr;
    const int my_total = bcnt + (tail_len > 0 ? 1 : 0);

    bool overflow = false;
    for (int base = 0; base < a.top_k + 1; base += 32) {
        const int i = base + lane;
        if (my_live && i < my_total) {
            const bool is_tail  = (i == bcnt);
            const int id        = is_tail ? C : __ldg(my_bids + i);
            const unsigned mask = (0x01010101U << m) &
                                  (is_tail ? (~0U >> ((4 - tail_len) * 8)) : ~0U);
            unsigned slot = (static_cast<unsigned>(id) * 2654435761U) >> 21;
            for (;;) {
                const int prior = atomicCAS(&h_ids[slot], -1, id);
                if (prior == -1 || prior == id) {
                    if (prior == -1) { atomicAdd(&h_used, 1); }
                    atomicOr(&h_masks[slot], mask);
                    break;
                }
                slot = (slot + 1U) & (kSlots - 1U);
            }
        }
        __syncthreads();
        if (h_used > QsaUnionTile::kUnionLimit) {
            overflow = true;
            break;
        }
        __syncthreads();
    }

    if (!overflow) {
        for (int i = tid; i < kSlots; i += 256) {
            const int id = h_ids[i];
            if (id != -1) {
                const int dst    = atomicAdd(&h_written, 1);
                tile.ids[dst]    = id;
                tile.masks[dst]  = h_masks[i];
            }
        }
        __syncthreads();
        if (tid == 0) {
            tile.kind  = QsaUnionTile::kKindUnion8;
            tile.count = h_written;
            pdl::trigger_dependents();
        }
        return;
    }

    // Try Sub4 (2 independent 4-query halves, each <= kSubLimit = 768 blocks!)
    bool sub_ok = (q_count > 4);
    if (sub_ok) {
        for (int half = 0; half < 2; ++half) {
            clear_hash();
            const bool in_half = my_live && ((m >> 2) == half);
            const int m_sub    = m & 3;
            bool h_over        = false;
            for (int base = 0; base < a.top_k + 1; base += 32) {
                const int i = base + lane;
                if (in_half && i < my_total) {
                    const bool is_tail  = (i == bcnt);
                    const int id        = is_tail ? C : __ldg(my_bids + i);
                    const unsigned mask = (0x01010101U << m_sub) &
                                          (is_tail ? (~0U >> ((4 - tail_len) * 8)) : ~0U);
                    unsigned slot = (static_cast<unsigned>(id) * 2654435761U) >> 21;
                    for (;;) {
                        const int prior = atomicCAS(&h_ids[slot], -1, id);
                        if (prior == -1 || prior == id) {
                            if (prior == -1) { atomicAdd(&h_used, 1); }
                            atomicOr(&h_masks[slot], mask);
                            break;
                        }
                        slot = (slot + 1U) & (kSlots - 1U);
                    }
                }
                __syncthreads();
                if (h_used > QsaUnionTile::kSubLimit) {
                    h_over = true;
                    break;
                }
                __syncthreads();
            }
            if (h_over) {
                sub_ok = false;
                break;
            }
            const int off = half * QsaUnionTile::kSubLimit;
            for (int i = tid; i < kSlots; i += 256) {
                const int id = h_ids[i];
                if (id != -1) {
                    const int dst         = atomicAdd(&h_written, 1);
                    tile.ids[off + dst]   = id;
                    tile.masks[off + dst] = h_masks[i];
                }
            }
            __syncthreads();
            if (tid == 0) { tile.sub_count[half] = h_written; }
            __syncthreads();
        }
    }

    if (tid == 0) {
        tile.kind = sub_ok ? QsaUnionTile::kKindSub4 : QsaUnionTile::kKindFallback;
        pdl::trigger_dependents();
    }
}

// Kernel 2B: 8-Warp Prefill Union8 / Sub4 Double-Buffered K<->V MMA Kernel!
//   Each warp m (0..7) owns 1 query (G heads <= 12 -> 1 MMA M-tile!), while ALL 8 warps
//   collaboratively load & decode N=32 KV tokens (8 blocks) -> 8x HBM KV reuse!
template <common::KvCodecKind Codec, int G>
__global__ __launch_bounds__(256, 1) void qsa_prefill_union_mma_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    static_assert(G <= 12);
    constexpr int kN     = 64; // 16 blocks x 4 tokens per tile (2x MLP, half barriers!)
    constexpr int kD     = 256;
    constexpr int kQkNt  = kN / 8;  // 8 N-tiles
    constexpr int kPvKs  = kN / 16; // 4 K-steps
    constexpr int kPvNt  = kD / 8;  // 32 N-tiles (acc[32][4] = 128 regs, zero spill!)

    pdl::wait_for_dependencies();

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int hkv      = static_cast<int>(blockIdx.y);
    const int first_qh = hkv * G;

    const auto& tile = static_cast<const QsaUnionTile*>(a.ws_union_tiles)[tile_idx];
    if (tile.kind == QsaUnionTile::kKindFallback) { return; }

    // Zero any inactive queries inside this tile's slice on Empty / partial tiles
    if (tile.kind == QsaUnionTile::kKindEmpty) {
        for (int m = 0; m < tile.q_count; ++m) {
            auto* ob = static_cast<__nv_bfloat16*>(a.out) +
                       (static_cast<std::int64_t>(tile.q_start + m) * a.geom.query_heads + first_qh) *
                           kD;
            for (int i = tid; i < G * (kD / 8); i += 256) {
                common::store_vec(ob + i * 8, make_uint4(0, 0, 0, 0));
            }
        }
        return;
    }

    // Dynamic SMEM (~82 KB <= 99 KB opt-in):
    //   q_smem:  8 x 16 x 256 x 2B = 65,536 B? Wait: only G rows per query (8 * G * 256 * 2B)!
    //   Wait: ldmatrix_x4 reads row 0..15; for G <= 8 only 8 rows needed (if r >= G, read row 0 & mask, OR pad to 8 for G<=8 and 12 for G=12 -> 8*12*512 = 49,152 B)!
    //   Let kQRows = (G <= 8) ? 8 : 16:
    //     G <= 8: 8 * 8 * 512 = 32,768 B + 2 * 32 * 512 (32,768 B) = 65,536 B!
    //     G == 12: 8 * 12 * 512 = 49,152 B + 2 * 32 * 512 (32,768 B) = 81,920 B!
    //   (For G=12, rows 12..15 in MMA are unused since we only write heads 0..11; clamp r = min(r, G-1) on ldmatrix!)
    constexpr int kQRows = G;
    extern __shared__ __align__(128) unsigned char smem[];
    auto* q_smem    = reinterpret_cast<std::uint16_t*>(smem);
    auto* kv_buf0   = q_smem + 8 * kQRows * kD; // 64 x 256 x 2B = 32 KB (aliased K then V!)
    auto* kv_buf1   = kv_buf0;
    auto* page_ptrs = reinterpret_cast<const std::uint8_t**>(kv_buf0 + kN * kD);
    auto* tok0_arr  = reinterpret_cast<std::uint32_t*>(page_ptrs + 16);
    auto* mask_arr  = reinterpret_cast<std::uint32_t*>(tok0_arr + 16);

    const bool my_live = ((tile.live_mask >> warp) & 1U) != 0U;
    const int my_q     = tile.q_start + warp;

    // 1. Prepare Q for all live queries in this tile (1 warp per query!)
    if (my_live) {
        const auto* qb = static_cast<const __nv_bfloat16*>(a.query) +
                         (static_cast<std::int64_t>(my_q) * a.geom.query_heads + first_qh) * kD;
        for (int h = 0; h < G; ++h) {
            const uint4 raw = common::load_vec<uint4>(qb + h * kD + lane * 8);
            float vals[8];
            const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
            const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
            const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
            vals[0] = p0.x; vals[1] = p0.y; vals[2] = p1.x; vals[3] = p1.y;
            vals[4] = p2.x; vals[5] = p2.y; vals[6] = p3.x; vals[7] = p3.y;
            if constexpr (kCodecHadK<Codec>()) { hadamard_d256_warp_contiguous(vals, lane); }
            uint4 packed;
            if constexpr (kCodecUsesF16Q<Codec>()) {
                packed = make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                    common::pack_f16x2(vals[2], vals[3]),
                                    common::pack_f16x2(vals[4], vals[5]),
                                    common::pack_f16x2(vals[6], vals[7]));
            } else {
                packed = raw;
            }
            common::store_vec(q_smem + (warp * kQRows + h) * kD + common::swizzle_xor_64(h, lane * 8),
                              packed);
        }
    } else if (warp < tile.q_count) {
        auto* ob = static_cast<__nv_bfloat16*>(a.out) +
                   (static_cast<std::int64_t>(my_q) * a.geom.query_heads + first_qh) * kD;
        for (int h = 0; h < G; ++h) { common::store_vec(ob + h * kD + lane * 8, make_uint4(0, 0, 0, 0)); }
    }
    __syncthreads();

    const int num_passes = (tile.kind == QsaUnionTile::kKindSub4) ? 2 : 1;
    const auto* my_q_s   = q_smem + warp * kQRows * kD;

    const auto load_kv_stage = [&](std::uint16_t* dst_buf, bool is_v) {
        for (int i = tid; i < kN * (kD / 8); i += 256) {
            const int row  = i >> 5;       // 0..31
            const int col8 = (i & 31) * 8; // 0..248
            const int bi   = row >> 2;     // 0..7
            const int sub  = row & 3;
            auto* dst      = dst_buf + row * kD + common::swizzle_xor_64(row, col8);
            const auto* pg = page_ptrs[bi];
            const bool any_q = ((mask_arr[bi] >> (sub * 8)) & 0xffU) != 0U;
            if (pg != nullptr && any_q) {
                const int4 dec =
                    is_v ? kv_decode8_to_mma_vec<Codec, true>(
                               pg, a.main_desc.v_data_off, a.main_desc.v_scale_off, kD, hkv,
                               tok0_arr[bi] + static_cast<std::uint32_t>(sub),
                               a.main_desc.block_tokens, col8)
                         : kv_decode8_to_mma_vec<Codec, false>(
                               pg, a.main_desc.k_data_off, a.main_desc.k_scale_off, kD, hkv,
                               tok0_arr[bi] + static_cast<std::uint32_t>(sub),
                               a.main_desc.block_tokens, col8);
                common::store_vec(dst, dec);
            } else {
                common::store_vec(dst, make_uint4(0, 0, 0, 0));
            }
        }
    };

    for (int pass = 0; pass < num_passes; ++pass) {
        const int list_off = (num_passes == 2) ? (pass * QsaUnionTile::kSubLimit) : 0;
        const int list_cnt = (num_passes == 2) ? tile.sub_count[pass] : tile.count;
        const bool active_this_pass =
            my_live && ((num_passes == 1) || ((warp >> 2) == pass));
        const int m_bit = (num_passes == 2) ? (warp & 3) : warp;

        float acc[kPvNt][4]{};
        float m_row[2] = {-CUDART_INF_F, -CUDART_INF_F};
        float l_row[2] = {0.0F, 0.0F};

        for (int b0 = 0; b0 < list_cnt; b0 += 16) {
            const int nb = min(16, list_cnt - b0);
            if (tid < 16) {
                if (tid < nb) {
                    const int g_blk              = tile.ids[list_off + b0 + tid];
                    const std::uint32_t p0_tok   = static_cast<std::uint32_t>(g_blk) * 4U;
                    const std::uint32_t page_idx = p0_tok >> a.main_desc.page_shift;
                    const std::uint64_t pg_off =
                        resolve_logical_page_offset_any(a.main_desc, tile.table_row, page_idx);
                    page_ptrs[tid] = (pg_off != context::kInvalidByteOffset)
                                         ? (a.main_desc.arena_base + pg_off)
                                         : nullptr;
                    tok0_arr[tid] = p0_tok & a.main_desc.page_mask;
                    mask_arr[tid] = tile.masks[list_off + b0 + tid];
                } else {
                    page_ptrs[tid] = nullptr;
                    tok0_arr[tid]  = 0U;
                    mask_arr[tid]  = 0U;
                }
            }
            __syncthreads();

            // Stage K into kv_buf0, then V into kv_buf1 (double-buffer K & V concurrently!)
            load_kv_stage(kv_buf0, false);
            __syncthreads();

            float s_tile[kQkNt][4]{};
            if (active_this_pass) {
                const int ar = min(G - 1, (lane & 7) + ((lane >> 3) & 1) * 8);
#pragma unroll
                for (int ks = 0; ks < kD / 16; ++ks) {
                    const int qd = ks * 16 + (lane >> 4) * 8;
                    unsigned q0, q1, q2, q3;
                    common::ldmatrix_x4(
                        q0, q1, q2, q3,
                        common::smem_addr(my_q_s + ar * kD + common::swizzle_xor_64(ar, qd)));
#pragma unroll
                    for (int nt = 0; nt < kQkNt; ++nt) {
                        const int row = nt * 8 + (lane & 7);
                        const int kd  = ks * 16 + ((lane >> 3) & 1) * 8;
                        unsigned b0_f, b1_f;
                        common::ldmatrix_x2(
                            b0_f, b1_f,
                            common::smem_addr(kv_buf0 + row * kD + common::swizzle_xor_64(row, kd)));
                        qsa_mma_qk<Codec>(s_tile[nt][0], s_tile[nt][1], s_tile[nt][2], s_tile[nt][3],
                                          q0, q1, q2, q3, b0_f, b1_f);
                    }
                }
            }

            __syncthreads();
            load_kv_stage(kv_buf1, true);
            __syncthreads();

            if (active_this_pass) {
                float tmax[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
                for (int nt = 0; nt < kQkNt; ++nt) {
                    const int col0 = nt * 8 + (lane & 3) * 2;
                    const int col1 = col0 + 1;
                    const bool v0 =
                        (page_ptrs[col0 >> 2] != nullptr) &&
                        (((mask_arr[col0 >> 2] >> ((col0 & 3) * 8 + m_bit)) & 1U) != 0U);
                    const bool v1 =
                        (page_ptrs[col1 >> 2] != nullptr) &&
                        (((mask_arr[col1 >> 2] >> ((col1 & 3) * 8 + m_bit)) & 1U) != 0U);
                    if (!v0) {
                        s_tile[nt][0] = -CUDART_INF_F;
                        s_tile[nt][2] = -CUDART_INF_F;
                    }
                    if (!v1) {
                        s_tile[nt][1] = -CUDART_INF_F;
                        s_tile[nt][3] = -CUDART_INF_F;
                    }
                    tmax[0] = fmaxf(tmax[0], fmaxf(s_tile[nt][0], s_tile[nt][1]));
                    tmax[1] = fmaxf(tmax[1], fmaxf(s_tile[nt][2], s_tile[nt][3]));
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffU, tmax[r], 1));
                    tmax[r] = fmaxf(tmax[r], __shfl_xor_sync(0xffffffffU, tmax[r], 2));
                }

                float alpha[2] = {1.0F, 1.0F};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (tmax[r] > m_row[r]) {
                        alpha[r] = (m_row[r] == -CUDART_INF_F)
                                       ? 0.0F
                                       : exp2f((m_row[r] - tmax[r]) * kQsaScaleLog2E);
                        m_row[r] = tmax[r];
                        l_row[r] *= alpha[r];
                    }
                }
#pragma unroll
                for (int n = 0; n < kPvNt; ++n) {
                    acc[n][0] *= alpha[0];
                    acc[n][1] *= alpha[0];
                    acc[n][2] *= alpha[1];
                    acc[n][3] *= alpha[1];
                }

                unsigned pf[kPvKs][4];
                float psum[2] = {0.0F, 0.0F};
#pragma unroll
                for (int nt = 0; nt < kQkNt; ++nt) {
                    const float p0 = (s_tile[nt][0] > -1e30F)
                                         ? exp2f((s_tile[nt][0] - m_row[0]) * kQsaScaleLog2E)
                                         : 0.0F;
                    const float p1 = (s_tile[nt][1] > -1e30F)
                                         ? exp2f((s_tile[nt][1] - m_row[0]) * kQsaScaleLog2E)
                                         : 0.0F;
                    const float p2 = (s_tile[nt][2] > -1e30F)
                                         ? exp2f((s_tile[nt][2] - m_row[1]) * kQsaScaleLog2E)
                                         : 0.0F;
                    const float p3 = (s_tile[nt][3] > -1e30F)
                                         ? exp2f((s_tile[nt][3] - m_row[1]) * kQsaScaleLog2E)
                                         : 0.0F;
                    psum[0] += p0 + p1;
                    psum[1] += p2 + p3;
                    pf[nt >> 1][(nt & 1) * 2 + 0] = qsa_pack_p<Codec>(p0, p1);
                    pf[nt >> 1][(nt & 1) * 2 + 1] = qsa_pack_p<Codec>(p2, p3);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    psum[r] += __shfl_xor_sync(0xffffffffU, psum[r], 1);
                    psum[r] += __shfl_xor_sync(0xffffffffU, psum[r], 2);
                    l_row[r] += psum[r];
                }

#pragma unroll
                for (int n = 0; n < kPvNt; ++n) {
#pragma unroll
                    for (int ks = 0; ks < kPvKs; ++ks) {
                        const int row = ks * 16 + (lane & 15);
                        const int d   = n * 8;
                        unsigned v0, v1;
                        common::ldmatrix_x2_t(
                            v0, v1,
                            common::smem_addr(kv_buf1 + row * kD + common::swizzle_xor_64(row, d)));
                        qsa_mma_pv<Codec>(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[ks][0],
                                          pf[ks][1], pf[ks][2], pf[ks][3], v0, v1);
                    }
                }
            }
            __syncthreads();
        }

        // Epilogue for queries active in this pass!
        // Reuse kv_buf0 + kv_buf1 (32 KB = 8 warps x 1024 floats = 4 KB/warp -> 1 head = 256 floats/warp!)
        auto* warp_scratch = reinterpret_cast<float*>(kv_buf0) + warp * 1024;
        if (active_this_pass) {
            const auto* gate_base =
                static_cast<const __nv_bfloat16*>(a.output_gate) +
                (static_cast<std::int64_t>(my_q) * a.geom.query_heads + first_qh) * kD;
            auto* out_base = static_cast<__nv_bfloat16*>(a.out) +
                             (static_cast<std::int64_t>(my_q) * a.geom.query_heads + first_qh) * kD;

            if constexpr (!kCodecHadV<Codec>()) {
                // Direct MMA-register epilogue (zero SMEM roundtrip!)
                const float inv0 = (l_row[0] > 0.0F) ? (1.0F / l_row[0]) : 0.0F;
                const float inv1 = (l_row[1] > 0.0F) ? (1.0F / l_row[1]) : 0.0F;
                const int r0     = lane >> 2;
                const int r1     = r0 + 8;
#pragma unroll
                for (int n = 0; n < kPvNt; ++n) {
                    const int d = n * 8 + (lane & 3) * 2;
                    if (r0 < G) {
                        const auto g = common::load_vec<__nv_bfloat162>(gate_base + r0 * kD + d);
                        const float2 gf = __bfloat1622float2(g);
                        const float o0  = acc[n][0] * inv0 * common::sigmoid(gf.x);
                        const float o1  = acc[n][1] * inv0 * common::sigmoid(gf.y);
                        common::store_vec(out_base + r0 * kD + d, __floats2bfloat162_rn(o0, o1));
                    }
                    if (r1 < G) {
                        const auto g = common::load_vec<__nv_bfloat162>(gate_base + r1 * kD + d);
                        const float2 gf = __bfloat1622float2(g);
                        const float o2  = acc[n][2] * inv1 * common::sigmoid(gf.x);
                        const float o3  = acc[n][3] * inv1 * common::sigmoid(gf.y);
                        common::store_vec(out_base + r1 * kD + d, __floats2bfloat162_rn(o2, o3));
                    }
                }
            } else {
                // Hadamard-V codecs (NVFP4/K8V4): stage 4 heads at a time into warp_scratch (4 KB/warp)
                // so each warp runs hadamard_d256_warp_contiguous cleanly per head!
                const float inv0 = (l_row[0] > 0.0F) ? (1.0F / l_row[0]) : 0.0F;
                const float inv1 = (l_row[1] > 0.0F) ? (1.0F / l_row[1]) : 0.0F;
                const int r0     = lane >> 2;
                const int r1     = r0 + 8;
                for (int h_base = 0; h_base < G; h_base += 4) {
                    const int h_cnt = min(4, G - h_base);
#pragma unroll
                    for (int n = 0; n < kPvNt; ++n) {
                        const int d = n * 8 + (lane & 3) * 2;
                        if (r0 >= h_base && r0 < h_base + h_cnt) {
                            warp_scratch[(r0 - h_base) * kD + d + 0] = acc[n][0] * inv0;
                            warp_scratch[(r0 - h_base) * kD + d + 1] = acc[n][1] * inv0;
                        }
                        if (r1 >= h_base && r1 < h_base + h_cnt) {
                            warp_scratch[(r1 - h_base) * kD + d + 0] = acc[n][2] * inv1;
                            warp_scratch[(r1 - h_base) * kD + d + 1] = acc[n][3] * inv1;
                        }
                    }
                    __syncwarp();
                    const int d0 = lane * 8;
                    for (int hi = 0; hi < h_cnt; ++hi) {
                        const int h_abs = h_base + hi;
                        const float4 a0 = common::load_vec<float4>(warp_scratch + hi * kD + d0);
                        const float4 a1 = common::load_vec<float4>(warp_scratch + hi * kD + d0 + 4);
                        float vals[8]   = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                        hadamard_d256_warp_contiguous(vals, lane);
                        const uint4 graw = common::load_vec<uint4>(gate_base + h_abs * kD + d0);
                        const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                        const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                        const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                        const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                        vals[0] *= common::sigmoid(g0.x);
                        vals[1] *= common::sigmoid(g0.y);
                        vals[2] *= common::sigmoid(g1.x);
                        vals[3] *= common::sigmoid(g1.y);
                        vals[4] *= common::sigmoid(g2.x);
                        vals[5] *= common::sigmoid(g2.y);
                        vals[6] *= common::sigmoid(g3.x);
                        vals[7] *= common::sigmoid(g3.y);
                        common::store_vec(
                            out_base + h_abs * kD + d0,
                            make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                       common::pack_bf16x2(vals[2], vals[3]),
                                       common::pack_bf16x2(vals[4], vals[5]),
                                       common::pack_bf16x2(vals[6], vals[7])));
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// REGIME 3: Universal Generic Fallback (arbitrary Hq % Hkv == 0, all 6 KV codecs!)
//   1 warp (32 lanes) per (q, h_q). Zero ceilings, zero supports_*()!
// ============================================================================
template <bool IsRagged>
__global__ __launch_bounds__(32) void qsa_sparse_gqa_generic_kernel(
    const __grid_constant__ QsaSparseGqaLaunchArgs a) {
    constexpr int kD = 256;
    const int lane   = static_cast<int>(threadIdx.x);
    const int qh_idx = static_cast<int>(blockIdx.x);
    const int q      = qh_idx / a.geom.query_heads;
    const int h      = qh_idx % a.geom.query_heads;
    const int G      = a.geom.query_heads / a.geom.kv_heads;
    const int hkv    = h / G;

    int seg   = 0;
    bool live = true;
    if constexpr (!IsRagged) {
        seg = q / a.tokens;
        const int t = q % a.tokens;
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) { live = false; }
    } else {
        seg = locate_ragged_seq_gqa(a.cu_seqlens, a.num_seqs, q);
    }

    auto* out = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(qh_idx) * kD;
    if (!live) {
        for (int c = 0; c < 8; ++c) { out[c * 32 + lane] = __float2bfloat16_rn(0.0F); }
        return;
    }

    const int pos = a.positions[q];
    if (pos < 0) {
        for (int c = 0; c < 8; ++c) { out[c * 32 + lane] = __float2bfloat16_rn(0.0F); }
        return;
    }

    // Load Q in contiguous lane*8 layout so hadamard_d256_warp_contiguous works directly, then store in SMEM!
    __shared__ float q_s[kD];
    __shared__ float acc_s[kD];
    {
        const auto* q_in = static_cast<const __nv_bfloat16*>(a.query) +
                           static_cast<std::int64_t>(qh_idx) * kD;
        const uint4 raw = common::load_vec<uint4>(q_in + lane * 8);
        float qv[8];
        const float2 p0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 p1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 p2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 p3 = common::bf16x2_bits_to_float2(raw.w);
        qv[0] = p0.x; qv[1] = p0.y; qv[2] = p1.x; qv[3] = p1.y;
        qv[4] = p2.x; qv[5] = p2.y; qv[6] = p3.x; qv[7] = p3.y;
        if (a.hadamard_k) { hadamard_d256_warp_contiguous(qv, lane); }
        common::store_vec(q_s + lane * 8, make_float4(qv[0], qv[1], qv[2], qv[3]));
        common::store_vec(q_s + lane * 8 + 4, make_float4(qv[4], qv[5], qv[6], qv[7]));
    }
    __syncwarp();

    // Stride-32 layout matching kv_load_decoded_warp: c=0..7 -> d = c*32 + lane
    float q_reg[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) { q_reg[c] = q_s[c * 32 + lane]; }

    float acc[8]{};
    float m_max = -CUDART_INF_F;
    float l_sum = 0.0F;

    const int C                = (pos + 1) / 4;
    const int tail_len         = (pos + 1) - 4 * C;
    const int blk_cnt          = min(a.top_k, max(0, a.block_counts[q]));
    const int total_blks       = blk_cnt + (tail_len > 0 ? 1 : 0);
    const std::int32_t trow    = a.table_rows[seg];
    const std::int32_t* q_bids = a.block_ids + static_cast<std::int64_t>(q) * a.top_k;

    for (int bi = 0; bi < total_blks; ++bi) {
        const bool is_tail           = (bi == blk_cnt);
        const int g_blk              = is_tail ? C : __ldg(q_bids + bi);
        const int sub_end            = is_tail ? tail_len : 4;
        const std::uint32_t p0_tok   = static_cast<std::uint32_t>(g_blk) * 4U;
        const std::uint32_t page_idx = p0_tok >> a.main_desc.page_shift;
        const std::uint64_t pg_off =
            resolve_logical_page_offset_any(a.main_desc, trow, page_idx);
        if (pg_off == context::kInvalidByteOffset) { continue; }
        const std::uint8_t* pg  = a.main_desc.arena_base + pg_off;
        const std::uint32_t tp0 = p0_tok & a.main_desc.page_mask;

        for (int sub = 0; sub < sub_end; ++sub) {
            float k_dec[8];
            kv_load_decoded_warp(pg, a.main_desc.k_data_off, a.main_desc.k_scale_off, a.k_quant,
                                 /*v_is_f16=*/false, kD, hkv, tp0 + static_cast<std::uint32_t>(sub),
                                 a.main_desc.block_tokens, lane, k_dec);
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) { dot = fmaf(q_reg[c], k_dec[c], dot); }
            dot = common::warp_sum(dot);

            float alpha = 1.0F;
            if (dot > m_max) {
                alpha = (m_max == -CUDART_INF_F) ? 0.0F : exp2f((m_max - dot) * kQsaScaleLog2E);
                m_max = dot;
                l_sum *= alpha;
#pragma unroll
                for (int c = 0; c < 8; ++c) { acc[c] *= alpha; }
            }
            const float w = exp2f((dot - m_max) * kQsaScaleLog2E);
            l_sum += w;

            float v_dec[8];
            kv_load_decoded_warp(pg, a.main_desc.v_data_off, a.main_desc.v_scale_off, a.v_quant,
                                 a.main_desc.v_is_f16, kD, hkv,
                                 tp0 + static_cast<std::uint32_t>(sub), a.main_desc.block_tokens,
                                 lane, v_dec);
#pragma unroll
            for (int c = 0; c < 8; ++c) { acc[c] = fmaf(w, v_dec[c], acc[c]); }
        }
    }

    const float inv_l = (l_sum > 0.0F) ? (1.0F / l_sum) : 0.0F;
#pragma unroll
    for (int c = 0; c < 8; ++c) { acc_s[c * 32 + lane] = acc[c] * inv_l; }
    __syncwarp();

    const int d0    = lane * 8;
    const float4 a0 = common::load_vec<float4>(acc_s + d0);
    const float4 a1 = common::load_vec<float4>(acc_s + d0 + 4);
    float vals[8]   = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    if (a.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }

    const auto* gate = static_cast<const __nv_bfloat16*>(a.output_gate) +
                       static_cast<std::int64_t>(qh_idx) * kD + d0;
    const uint4 graw = common::load_vec<uint4>(gate);
    const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
    const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
    const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
    const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
    vals[0] *= common::sigmoid(g0.x);
    vals[1] *= common::sigmoid(g0.y);
    vals[2] *= common::sigmoid(g1.x);
    vals[3] *= common::sigmoid(g1.y);
    vals[4] *= common::sigmoid(g2.x);
    vals[5] *= common::sigmoid(g2.y);
    vals[6] *= common::sigmoid(g3.x);
    vals[7] *= common::sigmoid(g3.y);

    common::store_vec(out + d0, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                           common::pack_bf16x2(vals[2], vals[3]),
                                           common::pack_bf16x2(vals[4], vals[5]),
                                           common::pack_bf16x2(vals[6], vals[7])));
}

// Dispatch helpers over Codec x G in {4, 6, 8, 12}
template <common::KvCodecKind Codec, int G>
void launch_qsa_fast_impl(const QsaSparseGqaLaunchArgs& args,
                          const common::ChipHardwareProfile& /*hw*/, cudaStream_t stream) {
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    constexpr std::size_t kSplitDSmem =
        64 * 256 * sizeof(std::uint16_t) + 4 * 2 * 2 * 32 * 4 * sizeof(float) +
        16 * (sizeof(const std::uint8_t*) + sizeof(std::uint32_t) + sizeof(int)) + 128;

    // Prefill Union8 / Sub4 path when tokens >= 8 (and union buffer provided)
    const bool use_union_prefill = (args.tokens >= 8 && args.ws_union_tiles != nullptr);
    if (use_union_prefill) {
        const int num_tiles = args.is_ragged
                                  ? common::div_up(args.tokens, 8)
                                  : (args.batch * common::div_up(args.tokens, 8));
        if (args.is_ragged) {
            qsa_classify_union_tiles_kernel<true><<<num_tiles, 256, 0, stream>>>(args);
        } else {
            qsa_classify_union_tiles_kernel<false><<<num_tiles, 256, 0, stream>>>(args);
        }
        CUDA_CHECK(cudaGetLastError());

        constexpr std::size_t kUnionSmem =
            (8 * G * 256 + 64 * 256) * sizeof(std::uint16_t) +
            16 * (sizeof(const std::uint8_t*) + 2 * sizeof(std::uint32_t)) + 256;
        constexpr auto kUnion = qsa_prefill_union_mma_kernel<Codec, G>;
        const int u_smem      = common::prepare_shared<static_cast<int>(kUnionSmem), kUnion, true>();
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(num_tiles, args.geom.kv_heads), dim3(256), static_cast<std::size_t>(u_smem),
             stream},
            kUnion, args));

        // Handle any tiles marked Fallback (exits in 1 cycle per CTA if none)
        if (args.is_ragged) {
            constexpr auto kFb = qsa_sparse_gqa_split_d_kernel<Codec, G, true, true>;
            const int f_smem   = common::prepare_shared<static_cast<int>(kSplitDSmem), kFb, true>();
            kFb<<<dim3(Q, args.geom.kv_heads), 256, static_cast<std::size_t>(f_smem), stream>>>(
                args);
        } else {
            constexpr auto kFb = qsa_sparse_gqa_split_d_kernel<Codec, G, false, true>;
            const int f_smem   = common::prepare_shared<static_cast<int>(kSplitDSmem), kFb, true>();
            kFb<<<dim3(Q, args.geom.kv_heads), 256, static_cast<std::size_t>(f_smem), stream>>>(
                args);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Decode / Verify Split-Block + Split-D MMA path!
    const int grid = Q * args.geom.kv_heads * args.max_splits_q;
    if (args.is_ragged) {
        constexpr auto k = qsa_sparse_gqa_split_d_kernel<Codec, G, true, false>;
        const int smem_b = common::prepare_shared<static_cast<int>(kSplitDSmem), k, true>();
        k<<<grid, 256, static_cast<std::size_t>(smem_b), stream>>>(args);
    } else {
        constexpr auto k = qsa_sparse_gqa_split_d_kernel<Codec, G, false, false>;
        const int smem_b = common::prepare_shared<static_cast<int>(kSplitDSmem), k, true>();
        k<<<grid, 256, static_cast<std::size_t>(smem_b), stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());

    if (args.max_splits_q > 1) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(Q * args.geom.query_heads), dim3(32), 0, stream}, qsa_sparse_gqa_merge_kernel,
            args));
    }
}

template <common::KvCodecKind Codec>
void dispatch_qsa_ratio(const QsaSparseGqaLaunchArgs& args,
                        const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const int G = args.geom.query_heads / args.geom.kv_heads;
    switch (G) {
    case 4:  launch_qsa_fast_impl<Codec, 4>(args, hw, stream); return;
    case 6:  launch_qsa_fast_impl<Codec, 6>(args, hw, stream); return;
    case 8:  launch_qsa_fast_impl<Codec, 8>(args, hw, stream); return;
    case 12: launch_qsa_fast_impl<Codec, 12>(args, hw, stream); return;
    default: break;
    }
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (args.is_ragged) {
        qsa_sparse_gqa_generic_kernel<true><<<Q * args.geom.query_heads, 32, 0, stream>>>(args);
    } else {
        qsa_sparse_gqa_generic_kernel<false><<<Q * args.geom.query_heads, 32, 0, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_qsa_sparse_gqa(const QsaSparseGqaLaunchArgs& args,
                           const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const int Q = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    if (Q <= 0) { return; }
    switch (args.codec) {
    case common::KvCodecKind::Bf16F16:  dispatch_qsa_ratio<common::KvCodecKind::Bf16F16>(args, hw, stream); return;
    case common::KvCodecKind::Bf16Bf16: dispatch_qsa_ratio<common::KvCodecKind::Bf16Bf16>(args, hw, stream); return;
    case common::KvCodecKind::Int8G64:  dispatch_qsa_ratio<common::KvCodecKind::Int8G64>(args, hw, stream); return;
    case common::KvCodecKind::Fp8G128:  dispatch_qsa_ratio<common::KvCodecKind::Fp8G128>(args, hw, stream); return;
    case common::KvCodecKind::Nvfp4G16: dispatch_qsa_ratio<common::KvCodecKind::Nvfp4G16>(args, hw, stream); return;
    case common::KvCodecKind::K8V4:     dispatch_qsa_ratio<common::KvCodecKind::K8V4>(args, hw, stream); return;
    }
    throw std::invalid_argument("qsa_sparse_gqa: unknown KV codec");
}

} // namespace ninfer::ops::sm12x_attn
