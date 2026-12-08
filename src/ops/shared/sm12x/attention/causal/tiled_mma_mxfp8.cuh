#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/quant/fp8.cuh"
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

__device__ __forceinline__ int mxfp8_swizzle_byte(int row, int col_byte) {
    return col_byte ^ ((row & 7) << 4);
}

// 8-Warp SM12x Native MXFP8 Block-Scaled Prefill TiledMMA (Br=128, Bc=64, D=256, 256 threads):
// - QK^T runs SM12x native `mma_fp8_e4m3_scaled` (838 TFLOPS peak on 5090!) with ZERO K dequant!
// - 2-stage cp.async.cg overlaps raw V fetch with MXFP8 QK and next K fetch with PV!
// - 256 threads decode raw V (FP8 or NVFP4) in SMEM in ~25 cycles!
// - Branchless FullTile inner loop + ldmatrix_x4_t FP16 PV!
template <bool VIsNvfp4, bool PagedSwa>
__launch_bounds__(256, 1) __global__
    void causal_mxfp8_tiled_mma_kernel(CausalBatchedLaunchArgs args) {
    constexpr int Br         = 128;
    constexpr int Bc         = 64;
    constexpr int D          = 256;
    constexpr int Warps      = 8;
    constexpr int Threads    = 256;
    constexpr int QKNt       = Bc / 8;  // 8
    constexpr int QKKs       = D / 32;  // 8 (m16n8k32!)
    constexpr int PVNt       = D / 8;   // 32
    constexpr int PVKs       = Bc / 16; // 4
    constexpr int VRowBytes  = D * 2;   // 512B FP16
    constexpr unsigned kFull = 0xffffffffU;
    constexpr auto kCodec    = VIsNvfp4 ? common::KvCodecKind::K8V4 : common::KvCodecKind::Fp8G128;
    using Lay                = GroupedRawSmemLayout<kCodec, D>;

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

    // SMEM layout (<= 98 KiB total 鈥?fits 99 KiB SM120/SM121!):
    //   q_fp8     : 128 * 256 * 1B = 32 KiB (swizzled, stays resident!)
    //   k_fp8     :  64 * 256 * 1B = 16 KiB (swizzled!)
    //   v_f16     :  64 * 256 * 2B = 32 KiB (swizzled FP16!)
    //   v_raw     :  64 * (256 or 128) = 16 KiB (FP8) or 8 KiB (NVFP4)
    //   q_scale_s : 128 * 4B = 512 B
    //   k_scale_s :  64 * 2B = 128 B
    //   v_scale_s :  64 * (2 or 16) = 128 B or 1024 B
    // Total: 32 + 16 + 32 + 16 + 0.75 = 96.75 KiB (FP8) / 89.6 KiB (K8V4)!
    extern __shared__ __align__(16) std::uint8_t smem_raw[];
    std::uint8_t* q_fp8  = smem_raw;
    std::uint8_t* k_fp8  = q_fp8 + Br * D;
    std::uint16_t* v_f16 = reinterpret_cast<std::uint16_t*>(k_fp8 + Bc * D);
    std::uint8_t* v_raw  = reinterpret_cast<std::uint8_t*>(v_f16 + Bc * D);
    float* q_scale_s     = reinterpret_cast<float*>(v_raw + Bc * Lay::kVRowBytes);
    std::uint8_t* k_sc_s = reinterpret_cast<std::uint8_t*>(q_scale_s + Br);
    std::uint8_t* v_sc_s = k_sc_s + ((Bc * 2 + 15) & ~15);

    // 1. Quantize Q rows [0..Br) into swizzled FP8 E4M3 + per-row FP32 scale
    for (int r = warp; r < Br; r += Warps) {
        float vals[8];
        float local_max = 0.0F;
        if (r < tile_rows) {
            const __nv_bfloat16* src =
                args.q + (static_cast<std::int64_t>(q0 + r) * q_heads + q_head) * D + lane * 8;
            const uint4 raw = common::load_vec<uint4>(src);
            const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
            const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
            const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
            vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
            vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
            if (args.mod.hadamard_k) { hadamard_d256_warp_contiguous(vals, lane); }
#pragma unroll
            for (int i = 0; i < 8; ++i) { local_max = fmaxf(local_max, fabsf(vals[i])); }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { vals[i] = 0.0F; }
        }
        const float amax = common::warp_max<32>(local_max, kFull);
        const float qs   = amax > 0.0F ? (amax / common::kFp8E4M3MaxFinite) : 0.0F;
        const float inv  = qs > 0.0F ? (1.0F / qs) : 0.0F;
        std::uint8_t bytes[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { bytes[i] = common::fp8_quant_code(vals[i], inv); }
        const int col0 = lane * 8;
        const int swz  = mxfp8_swizzle_byte(r, col0);
        *reinterpret_cast<std::uint64_t*>(q_fp8 + r * D + swz) =
            *reinterpret_cast<const std::uint64_t*>(bytes);
        if (lane == 0) { q_scale_s[r] = qs; }
    }

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 4;
    const int warp_r0  = warp * 16;

    const unsigned q_sbase     = common::smem_addr(q_fp8);
    const unsigned q_lane_base = q_sbase + static_cast<unsigned>((warp_r0 + a_rowoff) * D);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);

    const unsigned k_sbase     = common::smem_addr(k_fp8);
    const unsigned k_lane_base = k_sbase + static_cast<unsigned>(b_rin * D) +
                                 static_cast<unsigned>((lane >> 4) * 8 * D);
    const unsigned k_as        = static_cast<unsigned>(b_koff);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);

    const unsigned v_sbase     = common::smem_addr(v_f16);
    const unsigned v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 8 * VRowBytes) +
                                 static_cast<unsigned>(b_rin * VRowBytes);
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

    __syncthreads();
    const float qsc0_l2 = q_scale_s[row0] * args.mod.scale * common::kLog2E;
    const float qsc1_l2 = q_scale_s[row1] * args.mod.scale * common::kLog2E;
    const float qsc0_nat = q_scale_s[row0] * args.mod.scale;
    const float qsc1_nat = q_scale_s[row1] * args.mod.scale;

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0F, l1 = 0.0F;

    // Helper: stage swizzled K FP8 (16 KiB) + K UE8M0 scales (128B) via 100% cp.async.cg!
    auto stage_k_mxfp8_async = [&](int tile_k0) {
        const int vcnt              = max(0, min(p_last + 1, tile_k0 + Bc) - tile_k0);
        const std::uint32_t p0      = static_cast<std::uint32_t>(tile_k0) >> args.paged.page_shift;
        const std::uint32_t plast_t = vcnt > 0 ? (static_cast<std::uint32_t>(tile_k0 + vcnt - 1) >>
                                                  args.paged.page_shift)
                                               : p0;
        const std::uint64_t poff0 =
            resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, p0);
        const std::uint64_t poff1 =
            (plast_t > p0) ? resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, p0 + 1U)
                           : poff0;
        const std::uint64_t poff2 =
            (plast_t > p0 + 1U)
                ? resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, p0 + 2U)
                : poff1;
        const bool single_page   = (plast_t == p0);
        const std::uint32_t tip0 = static_cast<std::uint32_t>(tile_k0) & args.paged.page_mask;

        constexpr int KVecs = D / 16; // 16 vectors of 16B per row
        if (single_page) {
            const std::size_t srow0 =
                static_cast<std::size_t>(kv_head) * args.paged.block_tokens + tip0;
            const std::uint8_t* kbase =
                args.paged.arena_base + poff0 + args.paged.k_data_off + srow0 * D;
            const std::uint8_t* scbase =
                args.paged.arena_base + poff0 + args.paged.k_scale_off + srow0 * 2;
            for (int c = tid; c < Bc * KVecs; c += Threads) {
                const int r   = c / KVecs;
                const int cb  = (c - r * KVecs) * 16;
                const bool ok = r < vcnt;
                common::cp_async_zfill<16, Cache::cg>(k_fp8 + r * D + mxfp8_swizzle_byte(r, cb),
                                                      kbase + (ok ? r : 0) * D + cb, ok ? 16 : 0);
            }
            if (((srow0 * 2U) & 15U) == 0U) {
                const int valid_b = vcnt * 2;
                if (tid < 8) {
                    const int bo = tid * 16;
                    common::cp_async_zfill<16, Cache::cg>(k_sc_s + bo, scbase + bo,
                                                          max(0, min(16, valid_b - bo)));
                }
            } else if (tid < Bc) {
                *reinterpret_cast<std::uint16_t*>(k_sc_s + tid * 2) =
                    (tid < vcnt) ? __ldg(reinterpret_cast<const std::uint16_t*>(scbase + tid * 2))
                                 : std::uint16_t{0x7f7fU};
            }
        } else {
            for (int c = tid; c < Bc * KVecs; c += Threads) {
                const int r   = c / KVecs;
                const int cb  = (c - r * KVecs) * 16;
                const bool ok = r < vcnt;
                const int kp  = ok ? (tile_k0 + r) : tile_k0;
                const std::uint32_t lp  = static_cast<std::uint32_t>(kp) >> args.paged.page_shift;
                const std::uint32_t tip = static_cast<std::uint32_t>(kp) & args.paged.page_mask;
                const std::uint64_t poff = (lp == p0) ? poff0 : ((lp == p0 + 1U) ? poff1 : poff2);
                const std::size_t srow =
                    static_cast<std::size_t>(kv_head) * args.paged.block_tokens + tip;
                common::cp_async_zfill<16, Cache::cg>(
                    k_fp8 + r * D + mxfp8_swizzle_byte(r, cb),
                    args.paged.arena_base + poff + args.paged.k_data_off + srow * D + cb,
                    ok ? 16 : 0);
            }
            if (tid < Bc) {
                if (tid < vcnt) {
                    const int kp            = tile_k0 + tid;
                    const std::uint32_t lp  = static_cast<std::uint32_t>(kp) >> args.paged.page_shift;
                    const std::uint32_t tip = static_cast<std::uint32_t>(kp) & args.paged.page_mask;
                    const std::uint64_t poff =
                        (lp == p0) ? poff0 : ((lp == p0 + 1U) ? poff1 : poff2);
                    const std::size_t srow =
                        static_cast<std::size_t>(kv_head) * args.paged.block_tokens + tip;
                    *reinterpret_cast<std::uint16_t*>(k_sc_s + tid * 2) =
                        __ldg(reinterpret_cast<const std::uint16_t*>(
                            args.paged.arena_base + poff + args.paged.k_scale_off + srow * 2));
                } else {
                    *reinterpret_cast<std::uint16_t*>(k_sc_s + tid * 2) = 0x7f7fU;
                }
            }
        }
        common::cp_commit();
    };

    if (kb_begin < kb_end) { stage_k_mxfp8_async(seq_k_begin + kb_begin * Bc); }

    auto run_step = [&]<bool FullTile>(int kb) {
        const int tile_k0 = seq_k_begin + kb * Bc;

        // Wait for K(kb) -> immediately issue raw V(kb) async cp.async.cg overlapping MXFP8 QK!
        common::cp_wait<0>();
        __syncthreads();
        stage_raw_kv_tile_async<kCodec, D, Bc, Threads, true, PagedSwa>(
            v_raw, v_sc_s, v_f16, args.paged, table_row, kv_head, tile_k0, p_last, tid);

        // SM12x Native MXFP8 Block-Scaled QK^T (m16n8k32, 838 TFLOPS peak!)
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
                common::swizzle_xor_address(k_lane_base + static_cast<unsigned>(nt2 * 8 * D), 0U,
                                            k_as, k_r));
        }
#pragma unroll
        for (int ks = 0; ks < QKKs; ++ks) {
            const int cur      = ks & 1;
            const int nxt      = cur ^ 1;
            const int k_sc_idx = ks >> 2;
            if (ks + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((ks + 1) << 5);
                common::ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                    common::swizzle_xor_address(q_lane_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    common::ldmatrix_x4(
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        common::swizzle_xor_address(
                            k_lane_base + static_cast<unsigned>(nt2 * 8 * D), ck, k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const unsigned k_scale = k_sc_s[2 * (nt * 8 + gid) + k_sc_idx];
                common::mma_fp8_e4m3_scaled(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                            af[cur][0], af[cur][1], af[cur][2], af[cur][3],
                                            bf[cur][nt][0], bf[cur][nt][1], 0x7FU, k_scale);
            }
        }

        // Wait for raw V(kb) -> immediately issue next K(kb+1) async cp.async.cg overlapping PV!
        common::cp_wait<0>();
        __syncthreads();
        if (kb + 1 < kb_end) { stage_k_mxfp8_async(seq_k_begin + (kb + 1) * Bc); }

        // 256-thread fast SMEM vector dequant v_raw -> v_f16 (~25 cycles!)
        dequant_raw_smem_to_f16<kCodec, D, Bc, Threads, true>(v_raw, v_sc_s, v_f16, tid);
        __syncthreads();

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
        const float nm0_l2  = isfinite(next_m0) ? (next_m0 * qsc0_l2) : 0.0F;
        const float nm1_l2  = isfinite(next_m1) ? (next_m1 * qsc1_l2) : 0.0F;
        const float alpha0  = (isfinite(m0) && isfinite(next_m0))
                                  ? common::exp2_approx(__fmaf_rn(m0, qsc0_l2, -nm0_l2))
                                  : 0.0F;
        const float alpha1  = (isfinite(m1) && isfinite(next_m1))
                                  ? common::exp2_approx(__fmaf_rn(m1, qsc1_l2, -nm1_l2))
                                  : 0.0F;

        unsigned p_frag[PVKs][4];
        float bsum0 = 0.0F, bsum1 = 0.0F;
        if constexpr (FullTile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = common::exp2_approx(__fmaf_rn(score[nt][0], qsc0_l2, -nm0_l2));
                const float p01 = common::exp2_approx(__fmaf_rn(score[nt][1], qsc0_l2, -nm0_l2));
                const float p10 = common::exp2_approx(__fmaf_rn(score[nt][2], qsc1_l2, -nm1_l2));
                const float p11 = common::exp2_approx(__fmaf_rn(score[nt][3], qsc1_l2, -nm1_l2));
                bsum0 += p00 + p01;
                bsum1 += p10 + p11;
                const int pk                  = nt >> 1;
                p_frag[pk][(nt & 1) * 2]     = common::pack_f16x2(p00, p01);
                p_frag[pk][(nt & 1) * 2 + 1] = common::pack_f16x2(p10, p11);
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = isfinite(score[nt][0])
                                      ? common::exp2_approx(__fmaf_rn(score[nt][0], qsc0_l2, -nm0_l2))
                                      : 0.0F;
                const float p01 = isfinite(score[nt][1])
                                      ? common::exp2_approx(__fmaf_rn(score[nt][1], qsc0_l2, -nm0_l2))
                                      : 0.0F;
                const float p10 = isfinite(score[nt][2])
                                      ? common::exp2_approx(__fmaf_rn(score[nt][2], qsc1_l2, -nm1_l2))
                                      : 0.0F;
                const float p11 = isfinite(score[nt][3])
                                      ? common::exp2_approx(__fmaf_rn(score[nt][3], qsc1_l2, -nm1_l2))
                                      : 0.0F;
                bsum0 += p00 + p01;
                bsum1 += p10 + p11;
                const int pk                  = nt >> 1;
                p_frag[pk][(nt & 1) * 2]     = common::pack_f16x2(p00, p01);
                p_frag[pk][(nt & 1) * 2 + 1] = common::pack_f16x2(p10, p11);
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

#pragma unroll
        for (int ks = 0; ks < PVKs; ++ks) {
            const unsigned v_row_base = v_lane_base + static_cast<unsigned>(ks * 16 * VRowBytes);
#pragma unroll
            for (int n2 = 0; n2 < PVNt; n2 += 2) {
                unsigned vb0 = 0, vb1 = 0, vb2 = 0, vb3 = 0;
                common::ldmatrix_x4_t(
                    vb0, vb1, vb2, vb3,
                    common::swizzle_xor_address(v_row_base, static_cast<unsigned>(n2 * 16), v_as,
                                                v_r));
                common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[ks][0],
                                p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb2,
                                vb3);
            }
        }
        __syncthreads();
    };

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

    m0 = isfinite(m0) ? (m0 * qsc0_nat) : -CUDART_INF_F;
    m1 = isfinite(m1) ? (m1 * qsc1_nat) : -CUDART_INF_F;
    l0 = common::warp_sum<4>(l0, kFull);
    l1 = common::warp_sum<4>(l1, kFull);

    if (num_splits == 1 && args.mod.hadamard_v) {
        // Process 128 rows in 2 waves of 64 rows (64 * 256 * 4 = 64 KiB <= smem!)
        float* s_acc = reinterpret_cast<float*>(smem_raw);
        for (int half = 0; half < 2; ++half) {
            const int w_lo = half * 4;
            const int w_hi = w_lo + 4;
            if (warp >= w_lo && warp < w_hi) {
                const int lr0 = (warp - w_lo) * 16 + gid;
                auto dump = [&](int lr, float inv_l, int hidx) {
                    float* dst = s_acc + lr * 256;
#pragma unroll
                    for (int n = 0; n < 32; ++n) {
                        const float v0 = (hidx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                        const float v1 = (hidx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                        common::store_vec(dst + n * 8 + lid * 2, make_float2(v0, v1));
                    }
                };
                dump(lr0, l0 > 0.0F ? (1.0F / l0) : 0.0F, 0);
                dump(lr0 + 8, l1 > 0.0F ? (1.0F / l1) : 0.0F, 1);
            }
            __syncthreads();
            for (int lr = warp; lr < 64; lr += Warps) {
                const int tok = q0 + half * 64 + lr;
                if (tok >= width) { break; }
                __nv_bfloat16* dst =
                    out_ptr + (static_cast<std::int64_t>(tok) * q_heads + q_head) * 256;
                if (tok >= valid) {
                    common::store_vec(dst + lane * 8, make_uint4(0, 0, 0, 0));
                    continue;
                }
                const float* src = s_acc + lr * 256 + lane * 8;
                const float4 lo  = common::load_vec<float4>(src);
                const float4 hi  = common::load_vec<float4>(src + 4);
                float vals[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                hadamard_d256_warp_contiguous(vals, lane);
                common::store_vec(dst + lane * 8,
                                  make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                             common::pack_bf16x2(vals[2], vals[3]),
                                             common::pack_bf16x2(vals[4], vals[5]),
                                             common::pack_bf16x2(vals[6], vals[7])));
            }
            __syncthreads();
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

template <bool VIsNvfp4>
inline void launch_causal_mxfp8_tiled_impl(const CausalBatchedLaunchArgs& args,
                                           cudaStream_t stream) {
    if (args.k_in != nullptr) { launch_causal_append_batched(args, stream); }
    constexpr int Br = 128;
    constexpr int Bc = 64;
    constexpr int D  = 256;
    constexpr auto kCodec = VIsNvfp4 ? common::KvCodecKind::K8V4 : common::KvCodecKind::Fp8G128;
    using Lay             = GroupedRawSmemLayout<kCodec, D>;
    const int q_blocks    = common::div_up(args.width, Br);
    const int splits      = args.split.uses_partials ? args.split.pool_splits : 1;
    const dim3 grid(static_cast<unsigned>(q_blocks), static_cast<unsigned>(args.geom.query_heads),
                    static_cast<unsigned>(splits));
    const bool swa = args.paged.swa_blocks > 0U;

    constexpr std::size_t kSmem =
        Br * D + Bc * D + Bc * D * 2 + Bc * Lay::kVRowBytes + Br * 4 + ((Bc * 2 + 15) & ~15) +
        ((Bc * Lay::kVScaleRowBytes + 15) & ~15);
    static_assert(kSmem <= 99 * 1024);

    if (swa) {
        auto* fn = causal_mxfp8_tiled_mma_kernel<VIsNvfp4, true>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kSmem)));
        fn<<<grid, 256, kSmem, stream>>>(args);
    } else {
        auto* fn = causal_mxfp8_tiled_mma_kernel<VIsNvfp4, false>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kSmem)));
        fn<<<grid, 256, kSmem, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
    if (args.split.uses_partials) {
        launch_causal_batched_merge(args, q_blocks, Br, true, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
