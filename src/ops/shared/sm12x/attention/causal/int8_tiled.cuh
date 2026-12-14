#pragma once

#include "shared/cuda/primitives/launch.h"
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "common/attention/partition.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/causal/launch.h"
#include "shared/sm12x/attention/core/hadamard.cuh"
#include "shared/sm12x/attention/core/kv_codec.cuh"
#include "shared/sm12x/attention/core/page_accessor.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

template <bool DirectOut>
__global__ __maxnreg__(128) void causal_int8_tiled_mma_kernel(CausalBatchedLaunchArgs args) {
    constexpr int D               = 256;
    constexpr int Br              = 64;
    constexpr int Bc              = 64;
    constexpr int Groups          = 4;
    constexpr int GroupKc         = 2;
    constexpr int RowTiles        = 4; // 64 / 16
    constexpr int DConsumers      = 4;
    constexpr int Warps           = RowTiles * DConsumers; // 16
    constexpr int Threads         = Warps * 32;            // 512
    constexpr int ProducerWarps   = RowTiles;              // 4
    constexpr int ProducerThreads = ProducerWarps * 32;    // 128
    constexpr int VWorkerThreads  = Threads - ProducerThreads; // 384
    constexpr int QKNt            = Bc / 8;  // 8
    constexpr int PVKs            = Bc / 16; // 4
    constexpr int PVNtPerWarp     = D / (DConsumers * 8); // 8
    constexpr int PVHalf          = PVNtPerWarp / 2;      // 4
    constexpr unsigned FullMask   = 0xffffffffU;

    // Exact dynamic SMEM (90,624 B <= 99 KiB!):
    //   q_i8 (16384) + k_i8 (16384) + v_i8 (16384) + v_f16 (32768) + p_s (8192)
    //   + q_scale (1024) + k_scale (512) + v_scale (512) + alpha (256) + final_l (256) = 92,672 B
    extern __shared__ std::uint8_t dyn_smem[];
    std::int8_t* q_i8 = reinterpret_cast<std::int8_t*>(dyn_smem);
    std::int8_t* k_i8 = q_i8 + Br * D;
    std::int8_t* v_i8 = k_i8 + Bc * D;
    __half* v_f16     = reinterpret_cast<__half*>(v_i8 + Bc * D);
    __half* p_s       = v_f16 + Bc * D;
    float* q_scale_s  = reinterpret_cast<float*>(p_s + Br * Bc);
    __half* k_scale_s = reinterpret_cast<__half*>(q_scale_s + Br * Groups);
    __half* v_scale_s = k_scale_s + Bc * Groups;
    float* alpha_s    = reinterpret_cast<float*>(v_scale_s + Bc * Groups);
    float* final_l_s  = alpha_s + Br;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    // Longest-Job-First (LJF) grid order!
    const int q_head   = static_cast<int>(blockIdx.x);
    int split          = static_cast<int>(blockIdx.z);
    int partial_base = 0, planned_splits = 0;
    const int q_heads  = args.geom.query_heads;
    const int kv_heads = args.geom.kv_heads;
    const int grp      = q_heads / kv_heads;
    const int kv_head  = q_head / grp;
    const int width    = args.width;
    int q0 = 0, live = 0, table_row = 0;
    if (args.ragged_long != nullptr) {
        const int tidx = static_cast<int>(blockIdx.y);
        if (tidx >= args.ragged_hdr[2]) {
            if constexpr (!DirectOut) { ninfer::pdl::trigger_dependents(); }
            return;
        }
        const auto desc = args.ragged_long_work[tidx];
        split           = desc.local_split;
        partial_base    = desc.partial_base;
        planned_splits  = desc.num_splits;
        q0        = desc.q_start;
        live      = desc.seq_end;
        table_row = desc.tbl_row;
    } else {
        const int q_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
        live             = args.valid != nullptr ? min(width, max(0, args.valid[0])) : width;
        q0               = q_tile * Br;
        table_row        = args.tbl_rows != nullptr ? args.tbl_rows[0] : 0;
    }

    if (args.k_in != nullptr) { ninfer::pdl::wait_for_dependencies(); }

    const int tile_rows = min(Br, max(0, live - q0));
    if (tile_rows <= 0) {
        if constexpr (DirectOut) {
            const int end_tok = min(width, q0 + Br);
            for (int tok = q0 + warp; tok < end_tok; tok += Warps) {
                const std::int64_t roff = static_cast<std::int64_t>(tok) * q_heads + q_head;
                common::store_vec(args.out + roff * D + lane * 8, make_uint4(0, 0, 0, 0));
                if (lane == 0 && args.mod.lse_out != nullptr) {
                    args.mod.lse_out[roff] = -CUDART_INF_F;
                }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    const int min_query_abs = args.pos[q0];
    const int max_query_abs = args.pos[q0 + tile_rows - 1];
    const int max_k_end     = max_query_abs + 1;
    int k_base              = 0;
    if (args.mod.sliding_window > 0U) {
        const int kmin = min_query_abs - static_cast<int>(args.mod.sliding_window) + 1;
        k_base         = kmin > 0 ? (kmin & ~(Bc - 1)) : 0;
    }

    const int total_tiles = max_k_end > k_base ? common::div_up(max_k_end - k_base, Bc) : 0;
    const int active_splits =
        DirectOut        ? 1
        : planned_splits ? planned_splits
                         : max(1, min(args.split.pool_splits,
                                      total_tiles / max(1, args.split.min_tiles_per_split)));
    if (split >= active_splits) {
        if constexpr (!DirectOut) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const int base_t     = total_tiles / active_splits;
    const int rem_t      = total_tiles - base_t * active_splits;
    const int tile_begin = split * base_t + min(split, rem_t);
    const int tile_end   = tile_begin + base_t + (split < rem_t ? 1 : 0);
    const int key_blocks = tile_end - tile_begin;
    const int split_k0   = k_base + tile_begin * Bc;

    // 1. Cooperative 16-warp Hadamard + 4-group INT8 Q quantization (4 rows/warp!)
    for (int r = warp; r < Br; r += Warps) {
        const int qtok = q0 + r;
        float vals[8];
        if (qtok < live) {
            const uint4 raw = common::load_vec<uint4>(
                args.q + (static_cast<std::int64_t>(qtok) * q_heads + q_head) * D + lane * 8);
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
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
        amax = fmaxf(amax, __shfl_xor_sync(FullMask, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(FullMask, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(FullMask, amax, 1));
        const float qs  = amax > 0.0F ? (amax * (1.0F / 127.0F)) : 0.0F;
        const float inv = qs > 0.0F ? __frcp_rn(qs) : 0.0F;

        const std::uint32_t p0 =
            static_cast<std::uint8_t>(common::int8_quant_code(vals[0], inv)) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(common::int8_quant_code(vals[1], inv))) << 8) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(common::int8_quant_code(vals[2], inv))) << 16) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(common::int8_quant_code(vals[3], inv))) << 24);
        const std::uint32_t p1 =
            static_cast<std::uint8_t>(common::int8_quant_code(vals[4], inv)) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(common::int8_quant_code(vals[5], inv))) << 8) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(common::int8_quant_code(vals[6], inv))) << 16) |
            (static_cast<std::uint32_t>(static_cast<std::uint8_t>(common::int8_quant_code(vals[7], inv))) << 24);
        const int d8     = lane * 8;
        const int sw_col = (((d8 >> 4) ^ (r & 7)) << 4) + (d8 & 8);
        *reinterpret_cast<uint2*>(q_i8 + r * D + sw_col) = make_uint2(p0, p1);
        if ((lane & 7) == 0) { q_scale_s[r * Groups + (lane >> 3)] = qs; }
    }
    __syncthreads();

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const float scale_l2 = args.mod.scale * common::kLog2E;

    const int c_tile      = warp % RowTiles;
    const int c_slice     = warp / RowTiles;
    const int c_row_base  = c_tile * 16;
    const int d_base      = c_slice * PVNtPerWarp * 8;
    const unsigned v_base = common::smem_addr(v_f16) + (((lane >> 3) & 1) * 8 + b_rin) * D * 2;
    const unsigned v_as   = (lane >> 4) << 4;
    const unsigned v_r    = b_rin << 4;

    const bool paged_swa         = (args.paged.swa_blocks > 0U);
    const std::uint32_t blk_toks = args.paged.block_tokens;
    const std::size_t kv_stride  = static_cast<std::size_t>(kv_head) * blk_toks;

    auto issue_kv_tile = [&](int k0) {
        const std::uint32_t lp       = static_cast<std::uint32_t>(k0) >> args.paged.page_shift;
        const std::uint32_t local_lp = (args.paged.cp_size > 1U) ? (lp / args.paged.cp_size) : lp;
        const std::uint32_t tip      = static_cast<std::uint32_t>(k0) & args.paged.page_mask;
        const std::uint64_t poff =
            paged_swa ? resolve_local_page_offset<false, true>(args.paged, table_row, local_lp)
                      : resolve_local_page_offset<false, false>(args.paged, table_row, local_lp);
        const std::uint8_t* page_ptr = args.paged.arena_base + poff;
        const std::int8_t* kp =
            reinterpret_cast<const std::int8_t*>(page_ptr + args.paged.k_data_off) +
            (kv_stride + tip) * D;
        const __half* ks =
            reinterpret_cast<const __half*>(page_ptr + args.paged.k_scale_off) +
            (kv_stride + tip) * Groups;
        const std::int8_t* vp =
            reinterpret_cast<const std::int8_t*>(page_ptr + args.paged.v_data_off) +
            (kv_stride + tip) * D;
        const __half* vs =
            reinterpret_cast<const __half*>(page_ptr + args.paged.v_scale_off) +
            (kv_stride + tip) * Groups;

        for (int chunk = tid; chunk < Bc / 2; chunk += Threads) {
            const int kl         = chunk * 2;
            const int valid_keys = max(0, min(2, max_k_end - (k0 + kl)));
            common::cp_async_zfill<16, Cache::cg>(k_scale_s + kl * Groups, ks + kl * Groups,
                                                  valid_keys * 8);
            common::cp_async_zfill<16, Cache::cg>(v_scale_s + kl * Groups, vs + kl * Groups,
                                                  valid_keys * 8);
        }
        const bool full = (k0 + Bc <= max_k_end);
        if (full) {
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
                const int kl    = chunk / (D / 16);
                const int dc    = chunk - kl * (D / 16);
                std::int8_t* kd = k_i8 + kl * D + ((dc ^ (kl & 7)) << 4);
                common::cp_async<16, Cache::cg>(kd, kp + kl * D + dc * 16);
                common::cp_async<16, Cache::cg>(v_i8 + kl * D + dc * 16, vp + kl * D + dc * 16);
            }
        } else {
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
                const int kl    = chunk / (D / 16);
                const int dc    = chunk - kl * (D / 16);
                std::int8_t* kd = k_i8 + kl * D + ((dc ^ (kl & 7)) << 4);
                const int vb    = (k0 + kl < max_k_end) ? 16 : 0;
                common::cp_async_zfill<16, Cache::cg>(kd, kp + kl * D + dc * 16, vb);
                common::cp_async_zfill<16, Cache::cg>(v_i8 + kl * D + dc * 16,
                                                      vp + kl * D + dc * 16, vb);
            }
        }
        common::cp_commit();
    };

    auto next_owned_kb = [&](int start_kb) -> int {
        if (args.paged.cp_size <= 1U) { return start_kb; }
        for (int kb = start_kb; kb < key_blocks; ++kb) {
            const std::uint32_t lp =
                static_cast<std::uint32_t>(split_k0 + kb * Bc) >> args.paged.page_shift;
            if ((lp % args.paged.cp_size) == args.paged.cp_rank) { return kb; }
        }
        return key_blocks;
    };
    const int first_kb = next_owned_kb(0);
    if (first_kb < key_blocks) {
        issue_kv_tile(split_k0 + first_kb * Bc);
        common::cp_wait<0>();
        __syncthreads();
    }

    float acc[PVNtPerWarp][4];
#pragma unroll
    for (int n = 0; n < PVNtPerWarp; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    OnlineSoftmaxRow state0, state1;

    const auto run_tile = [&]<bool FullTile>(int kb, int next_kb) {
        const int k0 = split_k0 + kb * Bc;

        if (warp < ProducerWarps) {
            const int row_base = warp * 16;
            const int row0     = row_base + gid;
            const int row1     = row0 + 8;
            __half* p_sw       = p_s + row_base * Bc;
            float score[QKNt][4];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
            }
            const int ar = row_base + a_rowoff;
#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                const float qs0 = q_scale_s[row0 * Groups + g] * scale_l2;
                const float qs1 = q_scale_s[row1 * Groups + g] * scale_l2;
                unsigned af[GroupKc][4];
#pragma unroll
                for (int kk = 0; kk < GroupKc; ++kk) {
                    const int k      = g * GroupKc + kk;
                    const int acol_b = k * 32 + a_coloff * 2;
                    const int a_sw   = ((acol_b >> 4) ^ (ar & 7)) << 4;
                    common::ldmatrix_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                                        common::smem_addr(q_i8 + ar * D + a_sw));
                }
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
                    for (int kk = 0; kk < GroupKc; ++kk) {
                        const int k      = g * GroupKc + kk;
                        const int br     = nt * 8 + b_rin;
                        const int bcol_b = k * 32 + b_koff * 2;
                        const int b_sw   = ((bcol_b >> 4) ^ (br & 7)) << 4;
                        unsigned bf[2];
                        common::ldmatrix_x2(bf[0], bf[1], common::smem_addr(k_i8 + br * D + b_sw));
                        common::mma_s8(c0, c1, c2, c3, af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                                       bf[0], bf[1]);
                    }
                    const int col0  = nt * 8 + 2 * lid;
                    const float ks0 = __half2float(k_scale_s[col0 * Groups + g]);
                    const float ks1 = __half2float(k_scale_s[(col0 + 1) * Groups + g]);
                    score[nt][0] = __fmaf_rn(static_cast<float>(c0), qs0 * ks0, score[nt][0]);
                    score[nt][1] = __fmaf_rn(static_cast<float>(c1), qs0 * ks1, score[nt][1]);
                    score[nt][2] = __fmaf_rn(static_cast<float>(c2), qs1 * ks0, score[nt][2]);
                    score[nt][3] = __fmaf_rn(static_cast<float>(c3), qs1 * ks1, score[nt][3]);
                }
            }

            float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
            if constexpr (FullTile) {
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                    bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
                }
            } else {
                const int qtok0    = q0 + row0;
                const int qtok1    = q0 + row1;
                const int qabs0    = (qtok0 < live) ? args.pos[qtok0] : -1;
                const int qabs1    = (qtok1 < live) ? args.pos[qtok1] : -1;
                const int swa_min0 = (args.mod.sliding_window > 0U)
                                         ? (qabs0 - static_cast<int>(args.mod.sliding_window) + 1)
                                         : 0;
                const int swa_min1 = (args.mod.sliding_window > 0U)
                                         ? (qabs1 - static_cast<int>(args.mod.sliding_window) + 1)
                                         : 0;
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    const int key0 = k0 + nt * 8 + 2 * lid;
                    const int key1 = key0 + 1;
                    score[nt][0] = (qtok0 < live && key0 <= qabs0 &&
                                    (args.mod.sliding_window == 0U || key0 >= swa_min0))
                                       ? score[nt][0]
                                       : -CUDART_INF_F;
                    score[nt][1] = (qtok0 < live && key1 <= qabs0 &&
                                    (args.mod.sliding_window == 0U || key1 >= swa_min0))
                                       ? score[nt][1]
                                       : -CUDART_INF_F;
                    score[nt][2] = (qtok1 < live && key0 <= qabs1 &&
                                    (args.mod.sliding_window == 0U || key0 >= swa_min1))
                                       ? score[nt][2]
                                       : -CUDART_INF_F;
                    score[nt][3] = (qtok1 < live && key1 <= qabs1 &&
                                    (args.mod.sliding_window == 0U || key1 >= swa_min1))
                                       ? score[nt][3]
                                       : -CUDART_INF_F;
                    bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                    bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
                }
            }
            bm0 = common::warp_max<4>(bm0, FullMask);
            bm1 = common::warp_max<4>(bm1, FullMask);

            const float alpha0 = state0.update<!FullTile>(bm0, 1.0F);
            const float alpha1 = state1.update<!FullTile>(bm1, 1.0F);
            const float nm0    = state0.scaled_maximum;
            const float nm1    = state1.scaled_maximum;

            float bl0 = 0.0F, bl1 = 0.0F;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0 = nt * 8 + 2 * lid;
                const float p00 =
                    (FullTile || score[nt][0] > -CUDART_INF_F)
                        ? common::exp2_approx(score[nt][0] - nm0)
                        : 0.0F;
                const float p01 =
                    (FullTile || score[nt][1] > -CUDART_INF_F)
                        ? common::exp2_approx(score[nt][1] - nm0)
                        : 0.0F;
                const float p10 =
                    (FullTile || score[nt][2] > -CUDART_INF_F)
                        ? common::exp2_approx(score[nt][2] - nm1)
                        : 0.0F;
                const float p11 =
                    (FullTile || score[nt][3] > -CUDART_INF_F)
                        ? common::exp2_approx(score[nt][3] - nm1)
                        : 0.0F;
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                *reinterpret_cast<unsigned*>(p_sw + gid * Bc + common::swizzle_xor_64(gid, col0)) =
                    common::pack_f16x2(p00, p01);
                *reinterpret_cast<unsigned*>(p_sw + (gid + 8) * Bc +
                                             common::swizzle_xor_64(gid + 8, col0)) =
                    common::pack_f16x2(p10, p11);
            }
            state0.accumulate(alpha0, bl0);
            state1.accumulate(alpha1, bl1);
            if (lid == 0) {
                alpha_s[row0] = alpha0;
                alpha_s[row1] = alpha1;
            }
        } else {
            // 12 worker warps (384 threads) expand V INT8 -> swizzled FP16 concurrently with QK!
            const int vtid = tid - ProducerThreads;
#pragma unroll 1
            for (int chunk = vtid; chunk < Bc * 32; chunk += VWorkerThreads) {
                const int kl   = chunk >> 5;
                const int c    = chunk & 31;
                const int d    = c * 8;
                const int4 dec = common::int8_dequant_f16x8(v_i8 + kl * D + d,
                                                            v_scale_s[kl * Groups + (c >> 3)]);
                common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec);
            }
        }

        __syncthreads();

        // Issue NEXT K/V tile NOW (overlapped 100% with 16-warp D-split PV MMA!)
        if (next_kb < key_blocks) { issue_kv_tile(split_k0 + next_kb * Bc); }

        const float a0 = alpha_s[c_row_base + gid];
        const float a1 = alpha_s[c_row_base + gid + 8];
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            acc[n][0] *= a0; acc[n][1] *= a0;
            acc[n][2] *= a1; acc[n][3] *= a1;
        }

        const __half* p_warp = p_s + c_row_base * Bc;
        unsigned vf[2][4];
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
            unsigned pf[4];
            const int pcol = k * 16 + a_coloff;
            common::ldmatrix_x4(
                pf[0], pf[1], pf[2], pf[3],
                common::smem_addr(p_warp + a_rowoff * Bc + common::swizzle_xor_64(a_rowoff, pcol)));
            const unsigned v_kbase = v_base + static_cast<unsigned>(k * (16 * D * 2));
            common::ldmatrix_x4_t(
                vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                common::swizzle_xor_address(v_kbase, static_cast<unsigned>(d_base * 2), v_as, v_r));
#pragma unroll
            for (int h = 0; h < PVHalf; ++h) {
                const int cur = h & 1;
                const int nxt = cur ^ 1;
                if (h + 1 < PVHalf) {
                    const unsigned ckv = static_cast<unsigned>((d_base + (h + 1) * 16) * 2);
                    common::ldmatrix_x4_t(vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                                          common::swizzle_xor_address(v_kbase, ckv, v_as, v_r));
                }
                const int n = h * 2;
                common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2],
                                pf[3], vf[cur][0], vf[cur][1]);
                common::mma_f16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3], pf[0],
                                pf[1], pf[2], pf[3], vf[cur][2], vf[cur][3]);
            }
        }

        if (next_kb < key_blocks) {
            common::cp_wait<0>();
            __syncthreads();
        }
    };

    const bool all_valid_rows = (tile_rows == Br);
    const bool no_swa         = (args.mod.sliding_window == 0U);
    const int full_blocks =
        (all_valid_rows && no_swa && min_query_abs >= split_k0)
            ? min(key_blocks, (min_query_abs + 1 - split_k0) / Bc)
            : 0;
    for (int kb = first_kb; kb < key_blocks;) {
        const int next_kb = next_owned_kb(kb + 1);
        if (kb < full_blocks) {
            run_tile.template operator()<true>(kb, next_kb);
        } else {
            run_tile.template operator()<false>(kb, next_kb);
        }
        kb = next_kb;
    }

    // 3. Epilogue: Direct BF16 when DirectOut || active_splits == 1; else FP32 partials + PDL!
    const bool direct_write = DirectOut || (active_splits == 1);
    const std::int64_t partial_start =
        args.ragged_long ? static_cast<std::int64_t>(partial_base + split) * Br - q0
                         : static_cast<std::int64_t>(split) * width;
    if constexpr (!DirectOut) { ninfer::pdl::trigger_dependents(); }

    if (warp < ProducerWarps) {
        state0.finish();
        state1.finish();
        if (lid == 0) {
            const int r0    = warp * 16 + gid;
            const int r1    = r0 + 8;
            const int qtok0 = q0 + r0;
            const int qtok1 = q0 + r1;
            if (direct_write) {
                final_l_s[r0] = state0.sum;
                final_l_s[r1] = state1.sum;
                if (args.mod.lse_out != nullptr) {
                    if (qtok0 < live) {
                        args.mod.lse_out[static_cast<std::int64_t>(qtok0) * q_heads + q_head] =
                            natural_lse_from_log2(state0.maximum, state0.sum);
                    }
                    if (qtok1 < live) {
                        args.mod.lse_out[static_cast<std::int64_t>(qtok1) * q_heads + q_head] =
                            natural_lse_from_log2(state1.maximum, state1.sum);
                    }
                }
            } else {
                if (qtok0 < live) {
                    const std::int64_t prow = (partial_start + qtok0) * q_heads + q_head;
                    args.partials.m[prow] = state0.maximum;
                    args.partials.l[prow] = state0.sum;
                }
                if (qtok1 < live) {
                    const std::int64_t prow = (partial_start + qtok1) * q_heads + q_head;
                    args.partials.m[prow] = state1.maximum;
                    args.partials.l[prow] = state1.sum;
                }
            }
        }
    }

    if (direct_write) {
        __syncthreads();
        const int r0    = c_row_base + gid;
        const int r1    = r0 + 8;
        const int qtok0 = q0 + r0;
        const int qtok1 = q0 + r1;
        const float inv0 = final_l_s[r0] > 0.0F ? __frcp_rn(final_l_s[r0]) : 0.0F;
        const float inv1 = final_l_s[r1] > 0.0F ? __frcp_rn(final_l_s[r1]) : 0.0F;
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            const int d0 = d_base + n * 8 + 2 * lid;
            if (qtok0 < live) {
                const std::int64_t roff = static_cast<std::int64_t>(qtok0) * q_heads + q_head;
                float v0 = acc[n][0] * inv0;
                float v1 = acc[n][1] * inv0;
                if (args.mod.output_gate != nullptr) {
                    const float2 gf = common::bf16x2_bits_to_float2(
                        *reinterpret_cast<const unsigned*>(args.mod.output_gate + roff * D + d0));
                    v0 *= common::sigmoid(gf.x);
                    v1 *= common::sigmoid(gf.y);
                }
                *reinterpret_cast<unsigned*>(args.out + roff * D + d0) =
                    common::pack_bf16x2(v0, v1);
            }
            if (qtok1 < live) {
                const std::int64_t roff = static_cast<std::int64_t>(qtok1) * q_heads + q_head;
                float v0 = acc[n][2] * inv1;
                float v1 = acc[n][3] * inv1;
                if (args.mod.output_gate != nullptr) {
                    const float2 gf = common::bf16x2_bits_to_float2(
                        *reinterpret_cast<const unsigned*>(args.mod.output_gate + roff * D + d0));
                    v0 *= common::sigmoid(gf.x);
                    v1 *= common::sigmoid(gf.y);
                }
                *reinterpret_cast<unsigned*>(args.out + roff * D + d0) =
                    common::pack_bf16x2(v0, v1);
            }
        }
        if (args.ragged_long == nullptr && live < min(width, q0 + Br)) {
            const int end_tok = min(width, q0 + Br);
            for (int tok = live + warp; tok < end_tok; tok += Warps) {
                const std::int64_t roff = static_cast<std::int64_t>(tok) * q_heads + q_head;
                common::store_vec(args.out + roff * D + lane * 8, make_uint4(0, 0, 0, 0));
            }
        }
    } else {
        const int qtok0 = q0 + c_row_base + gid;
        const int qtok1 = qtok0 + 8;
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            const int d0 = d_base + n * 8 + 2 * lid;
            if (qtok0 < live) {
                const std::int64_t prow = (partial_start + qtok0) * q_heads + q_head;
                *reinterpret_cast<float2*>(args.partials.acc + prow * D + d0) =
                    make_float2(acc[n][0], acc[n][1]);
            }
            if (qtok1 < live) {
                const std::int64_t prow = (partial_start + qtok1) * q_heads + q_head;
                *reinterpret_cast<float2*>(args.partials.acc + prow * D + d0) =
                    make_float2(acc[n][2], acc[n][3]);
            }
        }
    }
}

inline void launch_causal_int8_tiled_impl(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.k_in != nullptr && args.ragged_long == nullptr) { launch_causal_append_batched(args, stream); }
    constexpr int Br         = 64;
    constexpr int Bc         = 64;
    constexpr int D          = 256;
    constexpr int kSmemBytes = Br * D + Bc * D + Bc * D + Bc * D * 2 + Br * Bc * 2 +
                               Br * 4 * 4 + 2 * Bc * 4 * 2 + 2 * Br * 4;
    static_assert(kSmemBytes <= 101376);

    const int q_tiles =
        args.ragged_long != nullptr ? args.split.pool_splits : common::div_up(args.width, Br);
    const bool direct    = !args.split.uses_partials || args.split.pool_splits <= 1;
    const int num_splits = direct || args.ragged_long ? 1 : args.split.pool_splits;

    const dim3 grid(static_cast<unsigned>(args.geom.query_heads), static_cast<unsigned>(q_tiles),
                    static_cast<unsigned>(num_splits));
    const dim3 block(512U, 1U, 1U);

    auto invoke = [&]<bool DirectOut>() {
        constexpr auto fn = &causal_int8_tiled_mma_kernel<DirectOut>;
        common::prepare_shared<kSmemBytes, fn, true>(args.device_id);
        if (args.k_in != nullptr) {
            const ninfer::pdl::LaunchConfig cfg{grid, block, static_cast<std::size_t>(kSmemBytes),
                                                stream};
            CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, fn, args));
        } else {
            fn<<<grid, block, static_cast<std::size_t>(kSmemBytes), stream>>>(args);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    if (direct) { invoke.template operator()<true>(); }
    else {
        invoke.template operator()<false>();
        launch_causal_tiled_merge(args, Br, /*log2_max=*/true, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
