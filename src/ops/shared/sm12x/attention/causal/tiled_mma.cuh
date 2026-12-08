#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/attention/causal/grouped_mma.cuh"
#include "ops/shared/sm12x/attention/core/hadamard.cuh"
#include "ops/shared/sm12x/attention/core/kv_codec.cuh"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

// High-throughput SM12x Prefill TiledMMA FlashAttention (Br=64, Bc=64, 4 warps = 128 threads):
// - Q stays resident in SMEM (`q_s`, 32 KiB) -> zero register spill!
// - 2-stage cp.async.cg K/V pipeline overlaps V(kb) fetch with QK(kb) MMA and K(kb+1) fetch with PV(kb) MMA!
// - Register double-buffered af[2][4]/bf[2][8][2] + branchless FullTile inner loop + folded scale*log2(e)!
// - Supports BF16/FP16, BF16/BF16, INT8-G64 (+ D256 Hadamard), NVFP4-G16 (+ R*q & R^T*o), FP8 D=128.
template <common::KvCodecKind Codec, int D, bool PagedSwa>
__launch_bounds__(128, 1) __global__ void causal_tiled_mma_kernel(CausalBatchedLaunchArgs args) {
    static_assert(D == 128 || D == 256);
    constexpr int Br         = 64;
    constexpr int Bc         = 64;
    constexpr int Warps      = 4;
    constexpr int Threads    = 128;
    constexpr int QKNt       = Bc / 8;  // 8
    constexpr int QKKs       = D / 16;  // 8 or 16
    constexpr int PVNt       = D / 8;   // 16 or 32
    constexpr int PVKs       = Bc / 16; // 4
    constexpr int RowBytes   = D * 2;
    constexpr bool UseF16Mma = (Codec != common::KvCodecKind::Bf16F16 &&
                                Codec != common::KvCodecKind::Bf16Bf16);
    constexpr bool ValueIsF16 = (Codec != common::KvCodecKind::Bf16Bf16);
    constexpr unsigned kFull  = 0xffffffffU;
    using Lay                 = GroupedRawSmemLayout<Codec, D>;

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int split   = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    const int q_heads = args.geom.query_heads;
    const int kv_head = q_head / (q_heads / args.geom.kv_heads);
    const int width   = args.width;
    const int valid   = causal_seq_valid(args, 0);
    const int q0      = q_block * Br;
    if (q0 >= width) { return; }

    __nv_bfloat16* out_ptr = args.out;
    float* lse_ptr         = args.mod.lse_out;

    if (valid <= 0 || q0 >= valid) {
        if (!args.split.uses_partials && split == 0) {
            for (int r = warp; r < Br; r += Warps) {
                const int tok = q0 + r;
                if (tok >= width) { break; }
                __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + q_head) * D;
                for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + q_head] = -CUDART_INF_F;
                }
            }
        } else if (args.split.uses_partials) {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    const int tile_rows      = min(Br, valid - q0);
    const std::int32_t* bpos = args.pos;
    const int p_first        = bpos[0];
    const int p_last         = bpos[valid - 1];
    const int seq_k_begin =
        (args.mod.sliding_window > 0U && p_first + 1 > static_cast<int>(args.mod.sliding_window))
            ? (p_first + 1 - static_cast<int>(args.mod.sliding_window))
            : 0;
    const int total_vis      = (p_last + 1) - seq_k_begin;
    const int total_k_blocks = (total_vis + Bc - 1) / Bc;

    int num_splits = 1;
    int kb_begin   = 0;
    int kb_end     = total_k_blocks;
    if (args.split.uses_partials) {
        num_splits = max(
            1, min(args.split.pool_splits, total_k_blocks / max(1, args.split.min_tiles_per_split)));
        if (split >= num_splits) {
            ninfer::pdl::trigger_dependents();
            return;
        }
        const int base = total_k_blocks / num_splits;
        const int rem  = total_k_blocks - base * num_splits;
        kb_begin       = split * base + min(split, rem);
        kb_end         = kb_begin + base + (split < rem ? 1 : 0);
    }

    const int q_pmin = bpos[q0];
    const int q_pmax = bpos[q0 + tile_rows - 1];
    const int q_kmin =
        (args.mod.sliding_window > 0U && q_pmin + 1 > static_cast<int>(args.mod.sliding_window))
            ? (q_pmin + 1 - static_cast<int>(args.mod.sliding_window))
            : 0;
    const int tile_kb_min = max(0, (q_kmin - seq_k_begin) / Bc);
    const int tile_kb_max = min(total_k_blocks, ((q_pmax + 1) - seq_k_begin + Bc - 1) / Bc);
    kb_begin              = max(kb_begin, tile_kb_min);
    kb_end                = min(kb_end, tile_kb_max);

    const std::int32_t table_row = args.tbl_rows[0];

    // SMEM layout (<= 98 KiB):
    //   q_s    : Br * D * 2 (32 KiB for D=256) 鈥?stays resident across entire key loop!
    //   If !kIsQuant (BF16):
    //     k_s  : Bc * D * 2 (32 KiB)
    //     v_s  : Bc * D * 2 (32 KiB) -> total 96 KiB
    //   If kIsQuant (INT8 / NVFP4 / FP8-D128):
    //     buf_kv (k_s == v_s): Bc * D * 2 (32 KiB, holds decoded K during QK, decoded V during PV)
    //     raw_k : Bc * kKRowBytes (<= 16 KiB)
    //     raw_v : Bc * kVRowBytes (<= 16 KiB)
    //     sc_k + sc_v : <= 2 KiB -> total <= 98 KiB!
    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    std::uint16_t* q_s  = reinterpret_cast<std::uint16_t*>(smem_raw);
    std::uint16_t* k_s  = q_s + Br * D;
    std::uint16_t* v_s  = Lay::kIsQuant ? k_s : (k_s + Bc * D);
    std::uint8_t* raw_k = reinterpret_cast<std::uint8_t*>(k_s + Bc * D);
    std::uint8_t* raw_v = raw_k + Bc * Lay::kKRowBytes;
    std::uint8_t* sc_k  = raw_v + Bc * Lay::kVRowBytes;
    std::uint8_t* sc_v  = sc_k + ((Bc * Lay::kKScaleRowBytes + 15) & ~15);

    // 1. Stage Q into q_s (cp.async for BF16 without Hadamard; warp transform otherwise)
    if constexpr (!UseF16Mma) {
        if (D == 256 && args.mod.hadamard_k) {
            for (int r = warp; r < Br; r += Warps) {
                float vals[8];
                if (r < tile_rows) {
                    const __nv_bfloat16* src =
                        args.q + (static_cast<std::int64_t>(q0 + r) * q_heads + q_head) * D +
                        lane * 8;
                    const uint4 raw = common::load_vec<uint4>(src);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                    vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
                    vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
                    hadamard_d256_warp_contiguous(vals, lane);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = 0.0F; }
                }
                const int d = lane * 8;
                common::store_vec(&q_s[r * D + common::swizzle_xor_64(r, d)],
                                  make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                             common::pack_bf16x2(vals[2], vals[3]),
                                             common::pack_bf16x2(vals[4], vals[5]),
                                             common::pack_bf16x2(vals[6], vals[7])));
            }
        } else {
            constexpr int VecPerRow = D / 8;
            for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
                const int r   = chunk / VecPerRow;
                const int d   = (chunk - r * VecPerRow) * 8;
                const bool ok = r < tile_rows;
                const __nv_bfloat16* src =
                    args.q + (static_cast<std::int64_t>(q0 + (ok ? r : 0)) * q_heads + q_head) * D +
                    d;
                common::cp_async_zfill<16, Cache::cg>(&q_s[r * D + common::swizzle_xor_64(r, d)],
                                                      src, ok ? 16 : 0);
            }
            common::cp_commit();
        }
    } else {
        for (int r = warp; r < Br; r += Warps) {
            const bool live = r < tile_rows;
            if constexpr (D == 256) {
                float vals[8];
                if (live) {
                    const __nv_bfloat16* src =
                        args.q + (static_cast<std::int64_t>(q0 + r) * q_heads + q_head) * D +
                        lane * 8;
                    const uint4 raw = common::load_vec<uint4>(src);
                    const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                    const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                    const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                    vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
                    vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
                    if (args.mod.hadamard_k) { hadamard_d256_warp_contiguous(vals, lane); }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = 0.0F; }
                }
                const int d = lane * 8;
                common::store_vec(&q_s[r * D + common::swizzle_xor_64(r, d)],
                                  make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                             common::pack_f16x2(vals[2], vals[3]),
                                             common::pack_f16x2(vals[4], vals[5]),
                                             common::pack_f16x2(vals[6], vals[7])));
            } else {
                for (int c = lane; c < D / 8; c += 32) {
                    const int d = c * 8;
                    std::uint16_t* dst = &q_s[r * D + common::swizzle_xor_64(r, d)];
                    if (live) {
                        const __nv_bfloat16* src =
                            args.q + (static_cast<std::int64_t>(q0 + r) * q_heads + q_head) * D + d;
                        common::store_vec(dst, bf16x8_to_f16x8(common::load_vec<int4>(src)));
                    } else {
                        common::store_vec(dst, make_int4(0, 0, 0, 0));
                    }
                }
            }
        }
    }

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int warp_r0  = warp * 16;

    const unsigned q_sbase     = common::smem_addr(q_s);
    const unsigned q_lane_base = q_sbase + static_cast<unsigned>((warp_r0 + a_rowoff) * RowBytes);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);

    const unsigned k_sbase     = common::smem_addr(k_s);
    const unsigned k_lane_base = k_sbase + static_cast<unsigned>(b_rin * RowBytes) +
                                 static_cast<unsigned>((lane >> 4) * 8 * RowBytes);
    const unsigned k_as        = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);

    const unsigned v_sbase     = common::smem_addr(v_s);
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                 static_cast<unsigned>(b_rin * RowBytes);
    const unsigned v_as        = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r         = static_cast<unsigned>(b_rin << 4);

    const int row0   = warp_r0 + gid;
    const int row1   = row0 + 8;
    const bool live0 = row0 < tile_rows;
    const bool live1 = row1 < tile_rows;
    const int qpos0  = live0 ? bpos[q0 + row0] : -1;
    const int qpos1  = live1 ? bpos[q0 + row1] : -1;
    const int qmin0  = (live0 && args.mod.sliding_window > 0U &&
                        qpos0 + 1 > static_cast<int>(args.mod.sliding_window))
                           ? (qpos0 + 1 - static_cast<int>(args.mod.sliding_window))
                           : 0;
    const int qmin1  = (live1 && args.mod.sliding_window > 0U &&
                        qpos1 + 1 > static_cast<int>(args.mod.sliding_window))
                           ? (qpos1 + 1 - static_cast<int>(args.mod.sliding_window))
                           : 0;

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0F, l1 = 0.0F;
    const float scale_l2 = args.mod.scale * common::kLog2E;

    // Prologue: kick off K(kb_begin) overlapping with Q staging!
    if (kb_begin < kb_end) {
        stage_raw_kv_tile_async<Codec, D, Bc, Threads, false, PagedSwa>(
            raw_k, sc_k, k_s, args.paged, table_row, kv_head, seq_k_begin + kb_begin * Bc, p_last,
            tid);
    }

    auto run_step = [&]<bool FullTile>(int kb) {
        const int tile_k0 = seq_k_begin + kb * Bc;

        // Wait for K(kb) (and Q on kb==kb_begin), then IMMEDIATELY launch V(kb) async cp.async.cg!
        common::cp_wait<0>();
        __syncthreads();
        stage_raw_kv_tile_async<Codec, D, Bc, Threads, true, PagedSwa>(
            raw_v, sc_v, v_s, args.paged, table_row, kv_head, tile_k0, p_last, tid);

        if constexpr (Lay::kIsQuant) {
            dequant_raw_smem_to_f16<Codec, D, Bc, Threads, false>(raw_k, sc_k, k_s, tid);
            __syncthreads();
        }

        // QK^T MMA with register double-buffered af[2][4] & bf[2][QKNt][2]!
        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        common::ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                            common::swizzle_xor_address(q_lane_base, 0U, q_as, q_r));
#pragma unroll
        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
            common::ldmatrix_x4(
                bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                common::swizzle_xor_address(k_lane_base + static_cast<unsigned>(nt2 * 8 * RowBytes),
                                            0U, k_as, k_r));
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
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        common::swizzle_xor_address(
                            k_lane_base + static_cast<unsigned>(nt2 * 8 * RowBytes), ck, k_as,
                            k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                if constexpr (UseF16Mma) {
                    common::mma_f16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                    af[cur][0], af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0],
                                    bf[cur][nt][1]);
                } else {
                    common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                     af[cur][0], af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0],
                                     bf[cur][nt][1]);
                }
            }
        }

        // Wait for V(kb) to land; QK is done reading k_s/raw_k -> kick off K(kb+1) overlapping PV!
        common::cp_wait<0>();
        __syncthreads();
        if (kb + 1 < kb_end) {
            stage_raw_kv_tile_async<Codec, D, Bc, Threads, false, PagedSwa>(
                raw_k, sc_k, k_s, args.paged, table_row, kv_head, seq_k_begin + (kb + 1) * Bc,
                p_last, tid);
        }

        if constexpr (Lay::kIsQuant) {
            dequant_raw_smem_to_f16<Codec, D, Bc, Threads, true>(raw_v, sc_v, v_s, tid);
            __syncthreads();
        }

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if constexpr (FullTile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int ka    = tile_k0 + nt * 8 + lid * 2;
                const int kb_c  = ka + 1;
                const bool ok00 = live0 && (ka >= qmin0 && ka <= qpos0);
                const bool ok01 = live0 && (kb_c >= qmin0 && kb_c <= qpos0);
                const bool ok10 = live1 && (ka >= qmin1 && ka <= qpos1);
                const bool ok11 = live1 && (kb_c >= qmin1 && kb_c <= qpos1);
                score[nt][0] = ok00 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1] = ok01 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2] = ok10 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3] = ok11 ? score[nt][3] : -CUDART_INF_F;
                bm0          = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1          = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        bm0 = common::warp_max<4>(bm0, kFull);
        bm1 = common::warp_max<4>(bm1, kFull);

        const float next_m0 = fmaxf(m0, bm0);
        const float next_m1 = fmaxf(m1, bm1);
        const float nm0_l2  = isfinite(next_m0) ? (next_m0 * scale_l2) : 0.0F;
        const float nm1_l2  = isfinite(next_m1) ? (next_m1 * scale_l2) : 0.0F;
        const float alpha0  = (isfinite(m0) && isfinite(next_m0))
                                  ? common::exp2_approx(__fmaf_rn(m0, scale_l2, -nm0_l2))
                                  : 0.0F;
        const float alpha1  = (isfinite(m1) && isfinite(next_m1))
                                  ? common::exp2_approx(__fmaf_rn(m1, scale_l2, -nm1_l2))
                                  : 0.0F;

        unsigned p_frag[PVKs][4];
        float bsum0 = 0.0F, bsum1 = 0.0F;
        if constexpr (FullTile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_l2));
                const float p01 = common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_l2));
                const float p10 = common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_l2));
                const float p11 = common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_l2));
                bsum0 += p00 + p01;
                bsum1 += p10 + p11;
                const int pk = nt >> 1;
                if constexpr (ValueIsF16) {
                    p_frag[pk][(nt & 1) * 2]     = common::pack_f16x2(p00, p01);
                    p_frag[pk][(nt & 1) * 2 + 1] = common::pack_f16x2(p10, p11);
                } else {
                    p_frag[pk][(nt & 1) * 2]     = common::pack_bf16x2(p00, p01);
                    p_frag[pk][(nt & 1) * 2 + 1] = common::pack_bf16x2(p10, p11);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = isfinite(score[nt][0])
                                      ? common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_l2))
                                      : 0.0F;
                const float p01 = isfinite(score[nt][1])
                                      ? common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_l2))
                                      : 0.0F;
                const float p10 = isfinite(score[nt][2])
                                      ? common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_l2))
                                      : 0.0F;
                const float p11 = isfinite(score[nt][3])
                                      ? common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_l2))
                                      : 0.0F;
                bsum0 += p00 + p01;
                bsum1 += p10 + p11;
                const int pk = nt >> 1;
                if constexpr (ValueIsF16) {
                    p_frag[pk][(nt & 1) * 2]     = common::pack_f16x2(p00, p01);
                    p_frag[pk][(nt & 1) * 2 + 1] = common::pack_f16x2(p10, p11);
                } else {
                    p_frag[pk][(nt & 1) * 2]     = common::pack_bf16x2(p00, p01);
                    p_frag[pk][(nt & 1) * 2 + 1] = common::pack_bf16x2(p10, p11);
                }
            }
        }
        l0 = __fmaf_rn(l0, alpha0, bsum0);
        l1 = __fmaf_rn(l1, alpha1, bsum1);
        m0 = next_m0;
        m1 = next_m1;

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

        // PV MMA using ldmatrix.x4.trans (2 n-tiles per instruction!)
#pragma unroll
        for (int ks = 0; ks < PVKs; ++ks) {
            const unsigned v_row_base = v_lane_base + static_cast<unsigned>(ks * 16 * RowBytes);
#pragma unroll
            for (int n2 = 0; n2 < PVNt; n2 += 2) {
                unsigned vb0 = 0, vb1 = 0, vb2 = 0, vb3 = 0;
                common::ldmatrix_x4_t(
                    vb0, vb1, vb2, vb3,
                    common::swizzle_xor_address(v_row_base, static_cast<unsigned>(n2 * 16), v_as,
                                                v_r));
                if constexpr (ValueIsF16) {
                    common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[ks][0],
                                    p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                    common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                    p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2,
                                    vb3);
                } else {
                    common::mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[ks][0],
                                     p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                    common::mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                     p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                                     vb2, vb3);
                }
            }
        }
        __syncthreads();
    };

    // Determine contiguous interior FullTile range [full_lo, full_hi) where EVERY key in tile is
    // visible to EVERY live row in [q0, q0 + tile_rows)!
    const int q_kmin_max =
        (args.mod.sliding_window > 0U && q_pmax + 1 > static_cast<int>(args.mod.sliding_window))
            ? (q_pmax + 1 - static_cast<int>(args.mod.sliding_window))
            : 0;
    const int full_lo = max(kb_begin, (q_kmin_max - seq_k_begin + Bc - 1) / Bc);
    const int full_hi =
        (tile_rows == Br) ? min(kb_end, (q_pmin + 1 - seq_k_begin) / Bc) : kb_begin;

    if (full_lo < full_hi) {
        for (int kb = kb_begin; kb < full_lo; ++kb) { run_step.template operator()<false>(kb); }
        for (int kb = full_lo; kb < full_hi; ++kb) { run_step.template operator()<true>(kb); }
        for (int kb = full_hi; kb < kb_end; ++kb) { run_step.template operator()<false>(kb); }
    } else {
        for (int kb = kb_begin; kb < kb_end; ++kb) { run_step.template operator()<false>(kb); }
    }

    m0 = isfinite(m0) ? (m0 * args.mod.scale) : -CUDART_INF_F;
    m1 = isfinite(m1) ? (m1 * args.mod.scale) : -CUDART_INF_F;
    l0 = common::warp_sum<4>(l0, kFull);
    l1 = common::warp_sum<4>(l1, kFull);

    if (num_splits == 1 && args.mod.hadamard_v && D == 256) {
        float* s_acc = reinterpret_cast<float*>(smem_raw); // 64 * 256 * 4 = 64 KiB <= 96 KiB!
        auto dump = [&](int r, float inv_l, int hidx) {
            float* dst = s_acc + r * 256;
#pragma unroll
            for (int n = 0; n < 32; ++n) {
                const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                common::store_vec(dst + n * 8 + lid * 2, make_float2(v0, v1));
            }
        };
        dump(row0, l0 > 0.0F ? (1.0F / l0) : 0.0F, 0);
        dump(row1, l1 > 0.0F ? (1.0F / l1) : 0.0F, 1);
        __syncthreads();
        for (int r = warp; r < Br; r += Warps) {
            const int tok = q0 + r;
            if (tok >= width) { break; }
            __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + q_head) * 256;
            if (tok >= valid) {
                common::store_vec(dst + lane * 8, make_uint4(0, 0, 0, 0));
                continue;
            }
            const float* src = s_acc + r * 256 + lane * 8;
            const float4 lo  = common::load_vec<float4>(src);
            const float4 hi  = common::load_vec<float4>(src + 4);
            float vals[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            hadamard_d256_warp_contiguous(vals, lane);
            common::store_vec(dst + lane * 8, make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                                         common::pack_bf16x2(vals[2], vals[3]),
                                                         common::pack_bf16x2(vals[4], vals[5]),
                                                         common::pack_bf16x2(vals[6], vals[7])));
        }
        if (lse_ptr != nullptr && lid == 0) {
            if (q0 + row0 < width) {
                lse_ptr[static_cast<std::int64_t>(q0 + row0) * q_heads + q_head] =
                    live0 ? natural_lse(m0, l0) : -CUDART_INF_F;
            }
            if (q0 + row1 < width) {
                lse_ptr[static_cast<std::int64_t>(q0 + row1) * q_heads + q_head] =
                    live1 ? natural_lse(m1, l1) : -CUDART_INF_F;
            }
        }
    } else {
        auto emit = [&](int r, bool live, float m, float l, int hidx) {
            const int tok = q0 + r;
            if (tok >= width) { return; }
            const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + q_head;
            if (num_splits == 1) {
                __nv_bfloat16* dst = out_ptr + row_off * D;
                if (!live) {
#pragma unroll
                    for (int n = 0; n < PVNt; ++n) {
                        common::store_vec(dst + n * 8 + lid * 2, static_cast<std::uint32_t>(0));
                    }
                    if (lse_ptr != nullptr && lid == 0) { lse_ptr[row_off] = -CUDART_INF_F; }
                    return;
                }
                const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                    const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                    common::store_vec(dst + n * 8 + lid * 2, common::pack_bf16x2(v0, v1));
                }
                if (lse_ptr != nullptr && lid == 0) { lse_ptr[row_off] = natural_lse(m, l); }
            } else {
                if (!live) { return; }
                const std::int64_t prow = causal_partial_row(split, tok, q_head, width, q_heads);
                float* pdst             = args.partials.acc + prow * D;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const float v0 = (hidx == 0) ? acc[n][0] : acc[n][2];
                    const float v1 = (hidx == 0) ? acc[n][1] : acc[n][3];
                    common::store_vec(pdst + n * 8 + lid * 2, make_float2(v0, v1));
                }
                if (lid == 0) {
                    args.partials.m[prow] = m;
                    args.partials.l[prow] = l;
                }
            }
        };
        emit(row0, live0, m0, l0, 0);
        emit(row1, live1, m1, l1, 1);
    }

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
}

template <common::KvCodecKind Codec, int D>
inline void launch_causal_tiled_impl(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.k_in != nullptr) { launch_causal_append_batched(args, stream); }
    constexpr int Br = 64;
    constexpr int Bc = 64;
    using Lay        = GroupedRawSmemLayout<Codec, D>;
    const int q_blocks = common::div_up(args.width, Br);
    const int splits   = args.split.uses_partials ? args.split.pool_splits : 1;
    const dim3 grid(static_cast<unsigned>(q_blocks), static_cast<unsigned>(args.geom.query_heads),
                    static_cast<unsigned>(splits));
    const bool swa = args.paged.swa_blocks > 0U;

    constexpr std::size_t q_b  = static_cast<std::size_t>(Br) * D * 2;
    constexpr std::size_t kv_b = (Lay::kIsQuant ? 1U : 2U) * static_cast<std::size_t>(Bc) * D * 2;
    constexpr std::size_t raw_b =
        Lay::kIsQuant
            ? (static_cast<std::size_t>(Bc) * (Lay::kKRowBytes + Lay::kVRowBytes) +
               ((Bc * Lay::kKScaleRowBytes + 15) & ~15) + ((Bc * Lay::kVScaleRowBytes + 15) & ~15))
            : 0U;
    constexpr std::size_t smem = q_b + kv_b + raw_b;
    static_assert(smem <= 99 * 1024);

    if (swa) {
        auto* fn = causal_tiled_mma_kernel<Codec, D, true>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
        fn<<<grid, 128, smem, stream>>>(args);
    } else {
        auto* fn = causal_tiled_mma_kernel<Codec, D, false>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(smem)));
        fn<<<grid, 128, smem, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
    if (args.split.uses_partials) {
        launch_causal_batched_merge(args, q_blocks, Br, true, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
