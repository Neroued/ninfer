#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/common/attention/partition.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/quant/nvfp4.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/attention/causal/launch.h"
#include "ops/shared/sm12x/attention/core/hadamard.cuh"
#include "ops/shared/sm12x/attention/core/kv_codec.cuh"
#include "ops/shared/sm12x/attention/core/page_accessor.cuh"
#include "ops/shared/sm12x/attention/core/softmax.cuh"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

struct Nvfp4TiledBarriers {
    alignas(8) std::uint64_t k_full;
    alignas(8) std::uint64_t k_empty;
    alignas(8) std::uint64_t v_full;
    alignas(8) std::uint64_t v_empty;
};

template <bool PagedSwa>
__device__ __forceinline__ void
nvfp4_producer_decode_tile(__half* dst, const CausalBatchedLaunchArgs& args, int table_row,
                           int kv_head, std::size_t data_off, std::size_t scale_off, int tile_k0,
                           int max_query_abs, int producer_tid) {
    constexpr int D               = 256;
    constexpr int Bc              = 64;
    constexpr int RawRowBytes     = 128;
    constexpr int ScaleGroups     = 16;
    constexpr int GroupsPerTile   = Bc * ScaleGroups; // 1024
    constexpr int ProducerThreads = 384;

    const std::uint32_t lp  = static_cast<std::uint32_t>(tile_k0) >> args.paged.page_shift;
    const std::uint32_t tip = static_cast<std::uint32_t>(tile_k0) & args.paged.page_mask;
    const std::uint64_t poff =
        resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, lp);
    const std::uint8_t* page_ptr = args.paged.arena_base + poff;
    const std::size_t kv_stride  = static_cast<std::size_t>(kv_head) * args.paged.block_tokens;
    const std::uint8_t* dp       = page_ptr + data_off + (kv_stride + tip) * RawRowBytes;
    const std::uint8_t* sp       = page_ptr + scale_off + (kv_stride + tip) * ScaleGroups;

#pragma unroll 1
    for (int task = producer_tid; task < GroupsPerTile; task += ProducerThreads) {
        const int kl     = task >> 4;
        const int grp    = task & 15;
        const int d      = grp * 16;
        __half* dst_lo   = dst + kl * D + common::swizzle_xor_64(kl, d);
        __half* dst_hi   = dst + kl * D + common::swizzle_xor_64(kl, d + 8);
        if (tile_k0 + kl <= max_query_abs) {
            const auto dec =
                common::nvfp4_dequant_f16x16(dp + kl * RawRowBytes + grp * 8, sp[kl * ScaleGroups + grp]);
            common::store_vec(dst_lo, dec.lo);
            common::store_vec(dst_hi, dec.hi);
        } else {
            common::store_vec(dst_lo, make_int4(0, 0, 0, 0));
            common::store_vec(dst_hi, make_int4(0, 0, 0, 0));
        }
    }
}

template <bool DirectOut, bool PagedSwa>
__global__ __launch_bounds__(512, 1) void causal_nvfp4_tiled_mma_kernel(
    CausalBatchedLaunchArgs args) {
    constexpr int D                 = 256;
    constexpr int Br                = 64;
    constexpr int Bc                = 64;
    constexpr int ProducerWarps     = 12;
    constexpr int ConsumerWarps     = 4;
    constexpr int ProducerThreads   = ProducerWarps * 32; // 384
    constexpr int ProducerRegisters = 40;
    constexpr int ConsumerRegisters = 232;
    constexpr int QKNt              = Bc / 8;  // 8
    constexpr int QKKs              = D / 16;  // 16
    constexpr int PVNt              = D / 8;   // 32
    constexpr int PVKs              = Bc / 16; // 4
    constexpr int PVHalf            = PVNt / 2; // 16
    constexpr int PVLoads           = PVKs * PVHalf; // 64
    constexpr unsigned FullMask     = 0xffffffffU;

    // SMEM: q_f16 (32KB) + k_f16 (32KB) + v_f16 (32KB) + barriers (32B) = 98,336 B <= 99 KiB!
    extern __shared__ __align__(16) std::uint8_t dyn_smem[];
    __half* q_f16             = reinterpret_cast<__half*>(dyn_smem);
    __half* k_f16             = q_f16 + Br * D;
    __half* v_f16             = k_f16 + Bc * D;
    auto* barriers            = reinterpret_cast<Nvfp4TiledBarriers*>(v_f16 + Bc * D);

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    // Longest-Job-First (LJF) grid order!
    const int q_head   = static_cast<int>(blockIdx.x);
    const int split    = static_cast<int>(blockIdx.z);
    const int q_heads  = args.geom.query_heads;
    const int kv_heads = args.geom.kv_heads;
    const int grp      = q_heads / kv_heads;
    const int kv_head  = q_head / grp;
    const int width    = args.width;
    int q0 = 0, live = 0, table_row = 0;
    if (args.ragged_long != nullptr) {
        const int tidx = static_cast<int>(blockIdx.y);
        if (tidx >= args.ragged_hdr[1]) {
            if constexpr (!DirectOut) { ninfer::pdl::trigger_dependents(); }
            return;
        }
        const auto desc = args.ragged_long[tidx];
        if (desc.q_start < 0 || desc.q_start >= desc.seq_end) {
            if constexpr (!DirectOut) { ninfer::pdl::trigger_dependents(); }
            return;
        }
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
            for (int tok = q0 + warp; tok < end_tok; tok += (ProducerWarps + ConsumerWarps)) {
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
        DirectOut ? 1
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

    if (tid == 0) {
        common::cta_mbarrier_init(&barriers->k_full, 1);
        common::cta_mbarrier_init(&barriers->k_empty, 1);
        common::cta_mbarrier_init(&barriers->v_full, 1);
        common::cta_mbarrier_init(&barriers->v_empty, 1);
        common::cta_mbarrier_fence_init();
    }

    // All 16 warps cooperatively load + Hadamard Q into swizzled FP16 SMEM
    for (int r = warp; r < Br; r += (ProducerWarps + ConsumerWarps)) {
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
        const int d = lane * 8;
        common::store_vec(q_f16 + r * D + common::swizzle_xor_64(r, d),
                          make_uint4(common::pack_f16x2(vals[0], vals[1]),
                                     common::pack_f16x2(vals[2], vals[3]),
                                     common::pack_f16x2(vals[4], vals[5]),
                                     common::pack_f16x2(vals[6], vals[7])));
    }
    __syncthreads();

    // =========================================================================
    // PRODUCER WARPGROUP: 12 Warps (384 thr) @ 40 regs -> non-stop NVFP4 decode!
    // =========================================================================
    if (tid < ProducerThreads) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" : : "n"(ProducerRegisters) : "memory");
        const int ptid = tid;
        for (int kb = 0; kb < key_blocks; ++kb) {
            const int k0                    = split_k0 + kb * Bc;
            const std::uint32_t empty_phase = 1U ^ static_cast<std::uint32_t>(kb & 1);
            common::cta_mbarrier_wait(&barriers->k_empty, empty_phase);
            nvfp4_producer_decode_tile<PagedSwa>(k_f16, args, table_row, kv_head,
                                                 args.paged.k_data_off, args.paged.k_scale_off, k0,
                                                 max_query_abs, ptid);
            asm volatile("bar.sync 1, %0;" : : "r"(ProducerThreads) : "memory");
            if (ptid == 0) { common::cta_mbarrier_arrive(&barriers->k_full); }

            common::cta_mbarrier_wait(&barriers->v_empty, empty_phase);
            nvfp4_producer_decode_tile<PagedSwa>(v_f16, args, table_row, kv_head,
                                                 args.paged.v_data_off, args.paged.v_scale_off, k0,
                                                 max_query_abs, ptid);
            asm volatile("bar.sync 1, %0;" : : "r"(ProducerThreads) : "memory");
            if (ptid == 0) { common::cta_mbarrier_arrive(&barriers->v_full); }
        }
        return;
    }

    // =========================================================================
    // CONSUMER WARPGROUP: 4 Warps (128 thr) @ 232 regs -> 100% Tensor Core MMA!
    // =========================================================================
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" : : "n"(ConsumerRegisters) : "memory");
    const int consumer_tid  = tid - ProducerThreads;
    const int consumer_warp = consumer_tid >> 5;
    const int gid           = lane >> 2;
    const int lid           = lane & 3;
    const int a_mat         = lane >> 3;
    const int a_rin         = lane & 7;
    const int a_rowoff      = a_rin + ((a_mat & 1) << 3);
    const int b_rin         = lane & 7;
    const int b_koff        = ((lane >> 3) & 1) << 3;
    const int warp_row0     = consumer_warp * 16;

    const unsigned q_lane_base =
        common::smem_addr(q_f16) + static_cast<unsigned>((warp_row0 + a_rowoff) * 512);
    const unsigned q_as = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r  = static_cast<unsigned>(a_rin << 4);
    const unsigned k_lane_base = common::smem_addr(k_f16) + static_cast<unsigned>(b_rin * 512) +
                                 (static_cast<unsigned>(lane >> 4) << 12);
    const unsigned k_as = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r  = static_cast<unsigned>(b_rin << 4);
    const unsigned v_lane_base = common::smem_addr(v_f16) +
                                 static_cast<unsigned>(((lane >> 3) & 1) * 4096) +
                                 static_cast<unsigned>(b_rin * 512);
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    const int row0       = warp_row0 + gid;
    const int row1       = row0 + 8;
    const int qtok0      = q0 + row0;
    const int qtok1      = q0 + row1;
    const int qabs0      = (qtok0 < live) ? args.pos[qtok0] : -1;
    const int qabs1      = (qtok1 < live) ? args.pos[qtok1] : -1;
    const float scale_l2 = args.mod.scale * common::kLog2E;

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    OnlineSoftmaxRow state0, state1;

    const auto run_tile = [&]<bool FullTile>(int kb) {
        const int k0                   = split_k0 + kb * Bc;
        const std::uint32_t full_phase = static_cast<std::uint32_t>(kb & 1);
        common::cta_mbarrier_wait(&barriers->k_full, full_phase);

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
                common::swizzle_xor_address(k_lane_base + static_cast<unsigned>(nt2 * 4096), 0U,
                                            k_as, k_r));
        }
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            const int cur = k & 1;
            const int nxt = cur ^ 1;
            if (k + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((k + 1) << 5);
                common::ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                    common::swizzle_xor_address(q_lane_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    common::ldmatrix_x4(
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        common::swizzle_xor_address(k_lane_base + static_cast<unsigned>(nt2 * 4096),
                                                    ck, k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                common::mma_f16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0],
                                af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
            }
        }
        // Release k_f16 IMMEDIATELY so 12 Producers start decoding K[kb+1] during Softmax + PV!
        asm volatile("bar.sync 2, 128;" : : : "memory");
        if (consumer_tid == 0) { common::cta_mbarrier_arrive(&barriers->k_empty); }

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if constexpr (FullTile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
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

        const float alpha0 = state0.update<!FullTile>(bm0, scale_l2);
        const float alpha1 = state1.update<!FullTile>(bm1, scale_l2);
        const float nm0_l2 = state0.scaled_maximum;
        const float nm1_l2 = state1.scaled_maximum;

        float bl0 = 0.0F, bl1 = 0.0F;
        unsigned p_frag[PVKs][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 =
                (FullTile || score[nt][0] > -CUDART_INF_F)
                    ? common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_l2))
                    : 0.0F;
            const float p01 =
                (FullTile || score[nt][1] > -CUDART_INF_F)
                    ? common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_l2))
                    : 0.0F;
            const float p10 =
                (FullTile || score[nt][2] > -CUDART_INF_F)
                    ? common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_l2))
                    : 0.0F;
            const float p11 =
                (FullTile || score[nt][3] > -CUDART_INF_F)
                    ? common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_l2))
                    : 0.0F;
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = common::pack_f16x2(p00, p01);
                p_frag[pk][1] = common::pack_f16x2(p10, p11);
            } else {
                p_frag[pk][2] = common::pack_f16x2(p00, p01);
                p_frag[pk][3] = common::pack_f16x2(p10, p11);
            }
        }
        state0.accumulate(alpha0, bl0);
        state1.accumulate(alpha1, bl1);
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0; acc[n][1] *= alpha0;
            acc[n][2] *= alpha1; acc[n][3] *= alpha1;
        }

        common::cta_mbarrier_wait(&barriers->v_full, full_phase);
        unsigned vf[2][4];
        common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                              common::swizzle_xor_address(v_lane_base, 0U, v_as, v_r));
#pragma unroll
        for (int li = 0; li < PVLoads; ++li) {
            const int k   = li / PVHalf;
            const int n2  = (li % PVHalf) * 2;
            const int cur = li & 1;
            const int nxt = cur ^ 1;
            if (li + 1 < PVLoads) {
                const int k2       = (li + 1) / PVHalf;
                const int n2b      = ((li + 1) % PVHalf) * 2;
                const unsigned ckv = static_cast<unsigned>(n2b << 4);
                common::ldmatrix_x4_t(
                    vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                    common::swizzle_xor_address(v_lane_base + static_cast<unsigned>(k2 * 8192), ckv,
                                                v_as, v_r));
            }
            common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0],
                            p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][0], vf[cur][1]);
            common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                            p_frag[k][0], p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][2],
                            vf[cur][3]);
        }
        asm volatile("bar.sync 2, 128;" : : : "memory");
        if (consumer_tid == 0) { common::cta_mbarrier_arrive(&barriers->v_empty); }
    };

    const bool all_valid_rows = (tile_rows == Br);
    const bool no_swa         = (args.mod.sliding_window == 0U);
    const int full_blocks =
        (all_valid_rows && no_swa && min_query_abs >= split_k0)
            ? min(key_blocks, (min_query_abs + 1 - split_k0) / Bc)
            : 0;
    for (int kb = 0; kb < full_blocks; ++kb) { run_tile.template operator()<true>(kb); }
    for (int kb = full_blocks; kb < key_blocks; ++kb) { run_tile.template operator()<false>(kb); }

    // Epilogue (4 Consumer Warps only 鈥?Producers already exited!)
    const bool direct_write = DirectOut || (active_splits == 1);
    if constexpr (!DirectOut) { ninfer::pdl::trigger_dependents(); }
    state0.finish();
    state1.finish();

    if (direct_write) {
        const float inv0 = state0.sum > 0.0F ? __frcp_rn(state0.sum) : 0.0F;
        const float inv1 = state1.sum > 0.0F ? __frcp_rn(state1.sum) : 0.0F;
        // 64 * 256 * 4 = 65,536 B fits comfortably inside our 98,336 B dyn_smem!
        float* rot_out = reinterpret_cast<float*>(dyn_smem);
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0 = n * 8 + 2 * lid;
            if (row0 < tile_rows) {
                *reinterpret_cast<float2*>(rot_out + row0 * D + d0) =
                    make_float2(acc[n][0] * inv0, acc[n][1] * inv0);
            }
            if (row1 < tile_rows) {
                *reinterpret_cast<float2*>(rot_out + row1 * D + d0) =
                    make_float2(acc[n][2] * inv1, acc[n][3] * inv1);
            }
        }
        asm volatile("bar.sync 2, 128;" : : : "memory");
        for (int r = consumer_warp; r < tile_rows; r += ConsumerWarps) {
            const int qtok          = q0 + r;
            const std::int64_t roff = static_cast<std::int64_t>(qtok) * q_heads + q_head;
            float vals[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { vals[i] = rot_out[r * D + lane * 8 + i]; }
            if (args.mod.hadamard_v) { hadamard_d256_warp_contiguous(vals, lane); }
            if (args.mod.output_gate != nullptr) {
                const uint4 graw = common::load_vec<uint4>(
                    args.mod.output_gate + roff * D + lane * 8);
                const float2 g0 = common::bf16x2_bits_to_float2(graw.x);
                const float2 g1 = common::bf16x2_bits_to_float2(graw.y);
                const float2 g2 = common::bf16x2_bits_to_float2(graw.z);
                const float2 g3 = common::bf16x2_bits_to_float2(graw.w);
                vals[0] *= common::sigmoid(g0.x); vals[1] *= common::sigmoid(g0.y);
                vals[2] *= common::sigmoid(g1.x); vals[3] *= common::sigmoid(g1.y);
                vals[4] *= common::sigmoid(g2.x); vals[5] *= common::sigmoid(g2.y);
                vals[6] *= common::sigmoid(g3.x); vals[7] *= common::sigmoid(g3.y);
            }
            common::store_vec(args.out + roff * D + lane * 8,
                              make_uint4(common::pack_bf16x2(vals[0], vals[1]),
                                         common::pack_bf16x2(vals[2], vals[3]),
                                         common::pack_bf16x2(vals[4], vals[5]),
                                         common::pack_bf16x2(vals[6], vals[7])));
        }
        if (args.ragged_long == nullptr && live < min(width, q0 + Br)) {
            const int end_tok = min(width, q0 + Br);
            for (int tok = live + consumer_warp; tok < end_tok; tok += ConsumerWarps) {
                const std::int64_t roff = static_cast<std::int64_t>(tok) * q_heads + q_head;
                common::store_vec(args.out + roff * D + lane * 8, make_uint4(0, 0, 0, 0));
            }
        }
        if (lid == 0 && args.mod.lse_out != nullptr) {
            if (qtok0 < live) {
                args.mod.lse_out[static_cast<std::int64_t>(qtok0) * q_heads + q_head] =
                    natural_lse_from_log2(state0.maximum * scale_l2, state0.sum);
            }
            if (qtok1 < live) {
                args.mod.lse_out[static_cast<std::int64_t>(qtok1) * q_heads + q_head] =
                    natural_lse_from_log2(state1.maximum * scale_l2, state1.sum);
            }
        }
    } else {
        const float m0_l2 = state0.maximum > -CUDART_INF_F ? state0.maximum * scale_l2 : -CUDART_INF_F;
        const float m1_l2 = state1.maximum > -CUDART_INF_F ? state1.maximum * scale_l2 : -CUDART_INF_F;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0 = n * 8 + 2 * lid;
            if (qtok0 < live) {
                const std::int64_t prow =
                    (static_cast<std::int64_t>(split) * width + qtok0) * q_heads + q_head;
                *reinterpret_cast<float2*>(args.partials.acc + prow * D + d0) =
                    make_float2(acc[n][0], acc[n][1]);
            }
            if (qtok1 < live) {
                const std::int64_t prow =
                    (static_cast<std::int64_t>(split) * width + qtok1) * q_heads + q_head;
                *reinterpret_cast<float2*>(args.partials.acc + prow * D + d0) =
                    make_float2(acc[n][2], acc[n][3]);
            }
        }
        if (lid == 0) {
            if (qtok0 < live) {
                const std::int64_t prow =
                    (static_cast<std::int64_t>(split) * width + qtok0) * q_heads + q_head;
                args.partials.m[prow] = m0_l2;
                args.partials.l[prow] = state0.sum;
            }
            if (qtok1 < live) {
                const std::int64_t prow =
                    (static_cast<std::int64_t>(split) * width + qtok1) * q_heads + q_head;
                args.partials.m[prow] = m1_l2;
                args.partials.l[prow] = state1.sum;
            }
        }
    }
}

inline void launch_causal_nvfp4_tiled_impl(const CausalBatchedLaunchArgs& args,
                                           cudaStream_t stream) {
    if (args.k_in != nullptr && args.ragged_long == nullptr) { launch_causal_append_batched(args, stream); }
    constexpr int Br         = 64;
    constexpr int Bc         = 64;
    constexpr int D          = 256;
    constexpr int kSmemBytes = (Br + 2 * Bc) * D * 2 + sizeof(Nvfp4TiledBarriers);
    static_assert(kSmemBytes <= 101376);

    const int q_tiles    = args.ragged_long != nullptr ? args.ragged_max_tiles : common::div_up(args.width, Br);
    const bool direct    = !args.split.uses_partials || args.split.pool_splits <= 1;
    const int num_splits = direct ? 1 : args.split.pool_splits;
    const bool swa       = (args.paged.swa_blocks > 0U);

    const dim3 grid(static_cast<unsigned>(args.geom.query_heads), static_cast<unsigned>(q_tiles),
                    static_cast<unsigned>(num_splits));
    const dim3 block(512U, 1U, 1U);

    auto invoke = [&]<bool DirectOut, bool PagedSwa>() {
        auto* fn = &causal_nvfp4_tiled_mma_kernel<DirectOut, PagedSwa>;
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
        if (args.k_in != nullptr) {
            const ninfer::pdl::LaunchConfig cfg{grid, block, static_cast<std::size_t>(kSmemBytes),
                                                stream};
            CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, fn, args));
        } else {
            fn<<<grid, block, static_cast<std::size_t>(kSmemBytes), stream>>>(args);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    if (direct) {
        if (swa) { invoke.template operator()<true, true>(); }
        else { invoke.template operator()<true, false>(); }
    } else {
        if (swa) { invoke.template operator()<false, true>(); }
        else { invoke.template operator()<false, false>(); }
        launch_causal_tiled_merge(args, q_tiles, Br, /*log2_max=*/true, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
