#pragma once

#include "ninfer/core/device.h"
#include "ops/common/attention/operands.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/attention/core/softmax.cuh"
#include "ops/shared/sm12x/attention/noncausal/launch.h"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

template <int PaddedD>
__device__ __forceinline__ int packed_shared_col(int row, int col) {
    static_assert(PaddedD == 64 || PaddedD == 96 || PaddedD == 128);
    if constexpr (PaddedD == 96) { return col ^ (((row >> 1) & 3) << 3); }
    return common::swizzle_xor_64(row, col);
}

template <int Br, int Threads, int PaddedD, int D, bool Aligned>
__device__ __forceinline__ void stage_packed_q(__nv_bfloat16* dst, const __nv_bfloat16* q, int q0,
                                               int end, int head, int tid, std::int64_t q_stride) {
    constexpr int VecsPerRow = PaddedD / 8;
    for (int chunk = tid; chunk < Br * VecsPerRow; chunk += Threads) {
        const int row = chunk / VecsPerRow;
        const int d   = (chunk - row * VecsPerRow) * 8;
        const bool ok = (q0 + row < end) && (d < D);
        __nv_bfloat16* smem = &dst[row * PaddedD + packed_shared_col<PaddedD>(row, d)];
        const __nv_bfloat16* src =
            q + static_cast<std::int64_t>(ok ? (q0 + row) : q0) * q_stride +
            static_cast<std::int64_t>(head) * D + (ok ? d : 0);
        if constexpr (Aligned) {
            common::cp_async_zfill<16, Cache::cg>(smem, src, ok ? 16 : 0);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { smem[i] = ok ? src[i] : __float2bfloat16_rn(0.0F); }
        }
    }
}

template <int Bc, int Threads, int PaddedD, int D, bool Aligned>
__device__ __forceinline__ void stage_packed_kv(__nv_bfloat16* dst, const __nv_bfloat16* src_base,
                                                int key0, int end, int kv_head, int tid,
                                                std::int64_t kv_stride) {
    constexpr int VecsPerRow = PaddedD / 8;
    for (int chunk = tid; chunk < Bc * VecsPerRow; chunk += Threads) {
        const int row = chunk / VecsPerRow;
        const int d   = (chunk - row * VecsPerRow) * 8;
        const bool ok = (key0 + row < end) && (d < D);
        __nv_bfloat16* smem = &dst[row * PaddedD + packed_shared_col<PaddedD>(row, d)];
        const __nv_bfloat16* src =
            src_base + static_cast<std::int64_t>(ok ? (key0 + row) : key0) * kv_stride +
            static_cast<std::int64_t>(kv_head) * D + (ok ? d : 0);
        if constexpr (Aligned) {
            common::cp_async_zfill<16, Cache::cg>(smem, src, ok ? 16 : 0);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { smem[i] = ok ? src[i] : __float2bfloat16_rn(0.0F); }
        }
    }
}

template <bool FullTile, int Bc>
__device__ __forceinline__ float2 packed_probabilities(const float (&score)[Bc / 8][4],
                                                       float scale_log2e, float m0_l2, float m1_l2,
                                                       unsigned (&fragments)[Bc / 16][4]) {
    constexpr int QKNt = Bc / 8;
    float sum0 = 0.0F, sum1 = 0.0F;
#pragma unroll
    for (int nt = 0; nt < QKNt; ++nt) {
        const float p00 =
            (FullTile || isfinite(score[nt][0]))
                ? common::exp2_approx(__fmaf_rn(score[nt][0], scale_log2e, -m0_l2))
                : 0.0F;
        const float p01 =
            (FullTile || isfinite(score[nt][1]))
                ? common::exp2_approx(__fmaf_rn(score[nt][1], scale_log2e, -m0_l2))
                : 0.0F;
        const float p10 =
            (FullTile || isfinite(score[nt][2]))
                ? common::exp2_approx(__fmaf_rn(score[nt][2], scale_log2e, -m1_l2))
                : 0.0F;
        const float p11 =
            (FullTile || isfinite(score[nt][3]))
                ? common::exp2_approx(__fmaf_rn(score[nt][3], scale_log2e, -m1_l2))
                : 0.0F;
        sum0 += p00 + p01;
        sum1 += p10 + p11;
        const int pk                  = nt >> 1;
        fragments[pk][(nt & 1) * 2]     = common::pack_bf16x2(p00, p01);
        fragments[pk][(nt & 1) * 2 + 1] = common::pack_bf16x2(p10, p11);
    }
    return {sum0, sum1};
}

// SM12x MMA FlashAttention for stateless single-segment & packed attention.
// Supports arbitrary GQA (Hq >= Hkv), arbitrary scale, causal/non-causal, and optional lse_out.
// Upgrades:
//   - Register-resident Q for D <= 72 && Br <= 64 (0 q_s SMEM after prologue -> 24 KiB SMEM on
//     D=72 64x64, up to 4 CTAs/SM, and ZERO Q ldmatrix in the inner loop!).
//   - Software-pipelined double-buffered ldmatrix_x4_t PV (halves LDS count vs scalar ldmatrix_x2_t!).
template <int Br, int Bc, int PaddedD, int MinBlocks, int D, bool Causal, bool Aligned>
__launch_bounds__(Br * 2, MinBlocks) __global__ void packed_flash_mma_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, const PackedAttentionTile* __restrict__ tiles,
    std::int32_t tokens, std::int32_t uniform_seg, std::int32_t q_heads, std::int32_t group_size,
    float scale, std::int64_t q_stride, std::int64_t k_stride, std::int64_t v_stride,
    float* __restrict__ lse_out, __nv_bfloat16* __restrict__ out) {
    static_assert(Br == 16 || Br == 32 || Br == 64 || Br == 128);
    static_assert(Bc == 16 || Bc == 32 || Bc == 64 || Bc == 128);
    static_assert(D == 64 || D == 72 || D == 128);
    constexpr int Dp         = PaddedD;
    constexpr int Threads    = Br * 2;
    constexpr int QKNt       = Bc / 8;
    constexpr int QKKs       = (D + 15) / 16;
    constexpr int PVNt       = D / 8;
    constexpr int PVKs       = Bc / 16;
    constexpr int RowBytes   = Dp * static_cast<int>(sizeof(__nv_bfloat16));
    constexpr bool kRegQ     = (D <= 72 && Br <= 64);
    constexpr unsigned kFull = 0xffffffffU;
    const float scale_log2e  = scale * common::kLog2E;

    PackedAttentionTile tile;
    if (tiles != nullptr) {
        tile = tiles[blockIdx.x];
    } else if (uniform_seg > 0) {
        const int tiles_per_seg = (uniform_seg + Br - 1) / Br;
        const int seg           = static_cast<int>(blockIdx.x) / tiles_per_seg;
        const int in_seg        = static_cast<int>(blockIdx.x) - seg * tiles_per_seg;
        const int begin         = seg * uniform_seg;
        tile = {begin + in_seg * Br, begin, begin + uniform_seg, 0};
    } else {
        tile = {static_cast<std::int32_t>(blockIdx.x) * Br, 0, tokens, 0};
    }
    if (tile.q0 < 0 || tile.q0 >= tile.end) { return; }

    const int head    = static_cast<int>(blockIdx.y);
    const int kv_head = head / group_size;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    extern __shared__ __align__(16) __nv_bfloat16 shared[];
    __nv_bfloat16* q_s = shared;
    __nv_bfloat16* k_s = kRegQ ? shared : (q_s + Br * Dp);
    __nv_bfloat16* v_s = k_s + Bc * Dp;

    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;

    const unsigned q_sbase     = common::smem_addr(q_s);
    const unsigned k_sbase     = common::smem_addr(k_s);
    const unsigned v_sbase     = common::smem_addr(v_s);
    const unsigned q_lane_base = q_sbase + static_cast<unsigned>((warp_row0 + a_rowoff) * RowBytes);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>((PaddedD == 96 ? a_rin >> 1 : a_rin) << 4);
    const unsigned k_lane_base = k_sbase + static_cast<unsigned>(b_rin * RowBytes) +
                                 static_cast<unsigned>((lane >> 4) * 8 * RowBytes);
    const unsigned k_as        = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r         = static_cast<unsigned>((PaddedD == 96 ? b_rin >> 1 : b_rin) << 4);
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                 static_cast<unsigned>(b_rin * RowBytes);
    const unsigned v_as        = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r         = static_cast<unsigned>((PaddedD == 96 ? b_rin >> 1 : b_rin) << 4);

    stage_packed_q<Br, Threads, PaddedD, D, Aligned>(q_s, q, tile.q0, tile.end, head, tid, q_stride);

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0F, l1 = 0.0F;

    unsigned q_reg[kRegQ ? QKKs : 1][4];
    if constexpr (kRegQ) {
        if constexpr (Aligned) {
            common::cp_commit();
            common::cp_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < QKKs; ++ks) {
            const unsigned ck = static_cast<unsigned>(ks << 5);
            common::ldmatrix_x4(q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3],
                                common::swizzle_xor_address(q_lane_base, ck, q_as, q_r));
        }
        __syncthreads();
    } else {
        if constexpr (Aligned) { common::cp_commit(); }
    }

    const int k_limit    = Causal ? min(tile.end, tile.q0 + Br) : tile.end;
    const int key_blocks = (k_limit - tile.begin + Bc - 1) / Bc;
    if (key_blocks > 0) {
        stage_packed_kv<Bc, Threads, PaddedD, D, Aligned>(k_s, k, tile.begin, k_limit, kv_head, tid,
                                                          k_stride);
        if constexpr (Aligned) { common::cp_commit(); }
    }

    const int row0   = warp_row0 + gid;
    const int row1   = row0 + 8;
    const int query0 = tile.q0 + row0;
    const int query1 = tile.q0 + row1;

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int key0 = tile.begin + kb * Bc;
        if constexpr (Aligned) { common::cp_wait<0>(); }
        __syncthreads();

        stage_packed_kv<Bc, Threads, PaddedD, D, Aligned>(v_s, v, key0, k_limit, kv_head, tid,
                                                          v_stride);
        if constexpr (Aligned) { common::cp_commit(); }

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }

        if constexpr (kRegQ) {
            // Q stays in registers; double-buffer K across pairs of N-tiles (only 8 regs!)
            constexpr int KPairs = QKNt / 2;
            constexpr int KLoads = QKKs * KPairs;
            unsigned bf[2][4];
            common::ldmatrix_x4(bf[0][0], bf[0][1], bf[0][2], bf[0][3],
                                common::swizzle_xor_address(k_lane_base, 0U, k_as, k_r));
#pragma unroll
            for (int ld = 0; ld < KLoads; ++ld) {
                const int ks  = ld / KPairs;
                const int nt2 = (ld % KPairs) * 2;
                const int cur = ld & 1;
                const int nxt = cur ^ 1;
                if (ld + 1 < KLoads) {
                    const int n_ks  = (ld + 1) / KPairs;
                    const int n_nt2 = ((ld + 1) % KPairs) * 2;
                    common::ldmatrix_x4(
                        bf[nxt][0], bf[nxt][1], bf[nxt][2], bf[nxt][3],
                        common::swizzle_xor_address(
                            k_lane_base + static_cast<unsigned>(n_nt2 * 8 * RowBytes),
                            static_cast<unsigned>(n_ks << 5), k_as, k_r));
                }
                common::mma_bf16(score[nt2][0], score[nt2][1], score[nt2][2], score[nt2][3],
                                 q_reg[ks][0], q_reg[ks][1], q_reg[ks][2], q_reg[ks][3], bf[cur][0],
                                 bf[cur][1]);
                common::mma_bf16(score[nt2 + 1][0], score[nt2 + 1][1], score[nt2 + 1][2],
                                 score[nt2 + 1][3], q_reg[ks][0], q_reg[ks][1], q_reg[ks][2],
                                 q_reg[ks][3], bf[cur][2], bf[cur][3]);
            }
        } else {
            unsigned af[2][4];
            unsigned bf[2][QKNt][2];
            common::ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                                common::swizzle_xor_address(q_lane_base, 0U, q_as, q_r));
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                common::ldmatrix_x4(
                    bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                    common::swizzle_xor_address(
                        k_lane_base + static_cast<unsigned>(nt2 * 8 * RowBytes), 0U, k_as, k_r));
            }
#pragma unroll
            for (int ks = 0; ks < QKKs; ++ks) {
                const int cur = ks & 1;
                const int nxt = cur ^ 1;
                if (ks + 1 < QKKs) {
                    const unsigned ck = static_cast<unsigned>((ks + 1) << 5);
                    common::ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                        common::swizzle_xor_address(q_lane_base, ck, q_as, q_r));
#pragma unroll
                    for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                        common::ldmatrix_x4(
                            bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0],
                            bf[nxt][nt2 + 1][1],
                            common::swizzle_xor_address(
                                k_lane_base + static_cast<unsigned>(nt2 * 8 * RowBytes), ck, k_as,
                                k_r));
                    }
                }
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                     af[cur][0], af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0],
                                     bf[cur][nt][1]);
                }
            }
        }

        const bool full_tile = (tile.q0 + Br <= tile.end) && (key0 + Bc <= k_limit) &&
                               (!Causal || (key0 + Bc - 1 <= tile.q0));

        float block_max0 = -CUDART_INF_F, block_max1 = -CUDART_INF_F;
        if (full_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                block_max0 = fmaxf(block_max0, fmaxf(score[nt][0], score[nt][1]));
                block_max1 = fmaxf(block_max1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int key_a = key0 + nt * 8 + 2 * lid;
                const int key_b = key_a + 1;
                const bool ok00 =
                    query0 < tile.end && key_a < k_limit && (!Causal || key_a <= query0);
                const bool ok01 =
                    query0 < tile.end && key_b < k_limit && (!Causal || key_b <= query0);
                const bool ok10 =
                    query1 < tile.end && key_a < k_limit && (!Causal || key_a <= query1);
                const bool ok11 =
                    query1 < tile.end && key_b < k_limit && (!Causal || key_b <= query1);
                score[nt][0] = ok00 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1] = ok01 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2] = ok10 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3] = ok11 ? score[nt][3] : -CUDART_INF_F;
                block_max0   = fmaxf(block_max0, fmaxf(score[nt][0], score[nt][1]));
                block_max1   = fmaxf(block_max1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        block_max0 = common::warp_max<4>(block_max0, kFull);
        block_max1 = common::warp_max<4>(block_max1, kFull);

        const float next_m0 = fmaxf(m0, block_max0);
        const float next_m1 = fmaxf(m1, block_max1);
        float m0_l2, m1_l2, alpha0, alpha1;
        if (full_tile) {
            m0_l2  = next_m0 * scale_log2e;
            m1_l2  = next_m1 * scale_log2e;
            alpha0 = common::exp2_approx(__fmaf_rn(m0, scale_log2e, -m0_l2));
            alpha1 = common::exp2_approx(__fmaf_rn(m1, scale_log2e, -m1_l2));
        } else {
            m0_l2  = isfinite(next_m0) ? (next_m0 * scale_log2e) : 0.0F;
            m1_l2  = isfinite(next_m1) ? (next_m1 * scale_log2e) : 0.0F;
            alpha0 = (isfinite(m0) && isfinite(next_m0))
                         ? common::exp2_approx(__fmaf_rn(m0, scale_log2e, -m0_l2))
                         : 0.0F;
            alpha1 = (isfinite(m1) && isfinite(next_m1))
                         ? common::exp2_approx(__fmaf_rn(m1, scale_log2e, -m1_l2))
                         : 0.0F;
        }

        unsigned p_frag[PVKs][4];
        const float2 bsum =
            full_tile ? packed_probabilities<true, Bc>(score, scale_log2e, m0_l2, m1_l2, p_frag)
                      : packed_probabilities<false, Bc>(score, scale_log2e, m0_l2, m1_l2, p_frag);

        l0 = __fmaf_rn(l0, alpha0, bsum.x);
        l1 = __fmaf_rn(l1, alpha1, bsum.y);
        m0 = next_m0;
        m1 = next_m1;

        if constexpr (D == 64) {
            if (alpha0 != 1.0F) {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    acc[n][0] *= alpha0;
                    acc[n][1] *= alpha0;
                }
            }
            if (alpha1 != 1.0F) {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    acc[n][2] *= alpha1;
                    acc[n][3] *= alpha1;
                }
            }
        } else {
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
        }

        if constexpr (Aligned) { common::cp_wait<0>(); }
        __syncthreads();

        if (kb + 1 < key_blocks) {
            stage_packed_kv<Bc, Threads, PaddedD, D, Aligned>(k_s, k, key0 + Bc, k_limit, kv_head,
                                                              tid, k_stride);
            if constexpr (Aligned) { common::cp_commit(); }
        }

        // Software-pipelined double-buffered ldmatrix_x4_t PV (works for even and odd PVNt!)
        constexpr int PVTilePairs = (PVNt + 1) / 2;
        constexpr int PVLoads     = PVKs * PVTilePairs;
        unsigned vf[2][4];
        common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                              common::swizzle_xor_address(v_lane_base, 0U, v_as, v_r));
#pragma unroll
        for (int ld = 0; ld < PVLoads; ++ld) {
            const int pk  = ld / PVTilePairs;
            const int n2  = (ld % PVTilePairs) * 2;
            const int cur = ld & 1;
            const int nxt = cur ^ 1;
            if (ld + 1 < PVLoads) {
                const int n_pk = (ld + 1) / PVTilePairs;
                const int n_n2 = ((ld + 1) % PVTilePairs) * 2;
                common::ldmatrix_x4_t(
                    vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                    common::swizzle_xor_address(
                        v_lane_base + static_cast<unsigned>(n_pk * 16 * RowBytes),
                        static_cast<unsigned>(n_n2 << 4), v_as, v_r));
            }
            common::mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[pk][0],
                             p_frag[pk][1], p_frag[pk][2], p_frag[pk][3], vf[cur][0], vf[cur][1]);
            if (n2 + 1 < PVNt) {
                common::mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                 p_frag[pk][0], p_frag[pk][1], p_frag[pk][2], p_frag[pk][3],
                                 vf[cur][2], vf[cur][3]);
            }
        }
    }

    l0 = common::warp_sum<4>(l0, kFull);
    l1 = common::warp_sum<4>(l1, kFull);
    const float inv_l0 = l0 > 0.0F ? __frcp_rn(l0) : 0.0F;
    const float inv_l1 = l1 > 0.0F ? __frcp_rn(l1) : 0.0F;

    if (query0 < tile.end) {
        __nv_bfloat16* dst0 = out + (static_cast<std::int64_t>(query0) * q_heads + head) * D;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0     = n * 8 + lid * 2;
            const unsigned p = common::pack_bf16x2(acc[n][0] * inv_l0, acc[n][1] * inv_l0);
            common::store_vec(dst0 + d0, p);
        }
        if (lse_out != nullptr && lid == 0) {
            lse_out[static_cast<std::int64_t>(query0) * q_heads + head] =
                natural_lse(m0 * scale, l0);
        }
    }
    if (query1 < tile.end) {
        __nv_bfloat16* dst1 = out + (static_cast<std::int64_t>(query1) * q_heads + head) * D;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0     = n * 8 + lid * 2;
            const unsigned p = common::pack_bf16x2(acc[n][2] * inv_l1, acc[n][3] * inv_l1);
            common::store_vec(dst1 + d0, p);
        }
        if (lse_out != nullptr && lid == 0) {
            lse_out[static_cast<std::int64_t>(query1) * q_heads + head] =
                natural_lse(m1 * scale, l1);
        }
    }
}

template <int Br, int Bc, int PaddedD, int MinBlocks, int D, bool Causal>
inline void launch_packed_flash_mma(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const common::ValidatedDenseOperands& desc,
                                    AttentionHeadGeometry g, const PackedAttentionTile* tiles,
                                    std::int32_t query_tiles, std::int32_t uniform_seg,
                                    float* lse_out, Tensor& out, cudaStream_t stream) {
    if (query_tiles <= 0) { return; }
    constexpr bool kRegQ = (D <= 72 && Br <= 64);
    const std::size_t smem_elems =
        kRegQ ? static_cast<std::size_t>(std::max(Br, 2 * Bc)) * PaddedD
              : static_cast<std::size_t>(Br + 2 * Bc) * PaddedD;
    const std::size_t smem = smem_elems * sizeof(__nv_bfloat16);
    const auto* qp         = static_cast<const __nv_bfloat16*>(q.data);
    const auto* kp         = static_cast<const __nv_bfloat16*>(k.data);
    const auto* vp         = static_cast<const __nv_bfloat16*>(v.data);
    auto* op               = static_cast<__nv_bfloat16*>(out.data);
    const std::int64_t qs  = static_cast<std::int64_t>(q.nb[2] / sizeof(__nv_bfloat16));
    const std::int64_t ks  = static_cast<std::int64_t>(k.nb[2] / sizeof(__nv_bfloat16));
    const std::int64_t vs  = static_cast<std::int64_t>(v.nb[2] / sizeof(__nv_bfloat16));
    const bool aligned     = ((reinterpret_cast<std::uintptr_t>(qp) |
                           reinterpret_cast<std::uintptr_t>(kp) |
                           reinterpret_cast<std::uintptr_t>(vp) |
                           static_cast<std::uintptr_t>(q.nb[2]) |
                           static_cast<std::uintptr_t>(k.nb[2]) |
                           static_cast<std::uintptr_t>(v.nb[2])) &
                          15U) == 0U;

    const dim3 grid(static_cast<unsigned>(query_tiles), static_cast<unsigned>(g.query_heads), 1U);
    const dim3 block(static_cast<unsigned>(Br * 2), 1U, 1U);
    if (aligned) {
        auto* fn = packed_flash_mma_kernel<Br, Bc, PaddedD, MinBlocks, D, Causal, true>;
        if (smem > 48U * 1024U) {
            CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
        }
        fn<<<grid, block, smem, stream>>>(qp, kp, vp, tiles, desc.tokens, uniform_seg,
                                          g.query_heads, g.group_size(), desc.scale, qs, ks, vs,
                                          lse_out, op);
    } else {
        auto* fn = packed_flash_mma_kernel<Br, Bc, PaddedD, MinBlocks, D, Causal, false>;
        if (smem > 48U * 1024U) {
            CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(smem)));
        }
        fn<<<grid, block, smem, stream>>>(qp, kp, vp, tiles, desc.tokens, uniform_seg,
                                          g.query_heads, g.group_size(), desc.scale, qs, ks, vs,
                                          lse_out, op);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x_attn
