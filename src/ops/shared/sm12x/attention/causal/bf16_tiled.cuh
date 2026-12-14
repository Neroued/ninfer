#pragma once

#include "shared/cuda/primitives/launch.h"
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/attention/causal/launch.h"
#include "shared/sm12x/attention/core/page_accessor.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

template <int D, int Br, int Bc, bool VIsF16, bool PagedSwa>
__launch_bounds__((Br / 16) * 32, 1) __global__
    void bf16_tiled_mma_kernel(const __grid_constant__ CausalBatchedLaunchArgs args) {
    constexpr int Warps   = Br / 16;
    constexpr int Threads = Warps * 32;
    constexpr int QKNt    = Bc / 8;
    constexpr int QKKs    = D / 16;
    constexpr int PVNt    = D / 8;
    constexpr int PVKs    = Bc / 16;
    constexpr int VecRow  = D / 8;
    using ValueT          = std::conditional_t<VIsF16, __half, __nv_bfloat16>;

    extern __shared__ __align__(16) __nv_bfloat16 smem[];
    __nv_bfloat16* q_s = smem;
    __nv_bfloat16* k_s = q_s + Br * D;
    ValueT* v_s        = reinterpret_cast<ValueT*>(k_s + Bc * D);

    const bool qblock_first = (args.ragged_long == nullptr && !args.split.uses_partials);
    const int q_head  = static_cast<int>(qblock_first ? blockIdx.y : blockIdx.x);
    int split               = static_cast<int>(blockIdx.z);
    int partial_base = 0, planned_splits = 0;
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;

    const int width   = args.width;
    const int q_heads = args.geom.query_heads;
    const int group   = (args.geom.query_heads / args.geom.kv_heads);
    const int kv_head = q_head / group;
    if (q_head >= q_heads) { return; }

    int q0 = 0, live = 0, table_row = 0;
    if (args.ragged_long != nullptr) {
        const int tidx = static_cast<int>(blockIdx.y);
        if (tidx >= args.ragged_hdr[2]) {
            if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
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
        const int q_block =
            qblock_first ? static_cast<int>(blockIdx.x)
                         : ((static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y));
        live      = (args.valid != nullptr) ? args.valid[0] : width;
        q0        = q_block * Br;
        table_row = args.tbl_rows != nullptr ? args.tbl_rows[0] : 0;
        if (q0 >= width) { return; }
    }

    auto zero_rows = [&](int row_lo, int row_hi) {
        if (args.ragged_long != nullptr || row_lo >= row_hi) { return; }
        for (int i = tid; i < (row_hi - row_lo) * (D / 8); i += Threads) {
            const int r = row_lo + i / (D / 8);
            const int d = (i % (D / 8)) * 8;
            common::store_vec(args.out + (static_cast<std::int64_t>(r) * q_heads + q_head) * D + d,
                              make_int4(0, 0, 0, 0));
        }
        if (args.mod.lse_out != nullptr) {
            for (int r = row_lo + tid; r < row_hi; r += Threads) {
                args.mod.lse_out[static_cast<std::int64_t>(r) * q_heads + q_head] = -CUDART_INF_F;
            }
        }
    };

    if (q0 >= live) {
        if (split == 0) { zero_rows(q0, min(q0 + Br, width)); }
        if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const int max_q_tok     = min(q0 + Br, live) - 1;
    const int min_query_abs = args.pos[q0];
    const int max_query_abs = args.pos[max_q_tok];
    const int k_begin =
        (PagedSwa && args.mod.sliding_window > 0U &&
         min_query_abs + 1 > static_cast<int>(args.mod.sliding_window))
            ? ((min_query_abs + 1 - static_cast<int>(args.mod.sliding_window)) & ~(Bc - 1))
            : 0;
    const int total_k_blocks = (max_query_abs + 1 - k_begin + Bc - 1) / Bc;

    int num_splits = 1;
    int kb_begin   = 0;
    int kb_end     = total_k_blocks;
    if (args.split.uses_partials) {
        num_splits = planned_splits
                         ? planned_splits
                         : max(1, min(args.split.pool_splits,
                                      total_k_blocks / max(1, args.split.min_tiles_per_split)));
        if (split >= num_splits) {
            ninfer::pdl::trigger_dependents();
            return;
        }
        const int base = total_k_blocks / num_splits;
        const int rem  = total_k_blocks - base * num_splits;
        kb_begin       = split * base + min(split, rem);
        kb_end         = kb_begin + base + (split < rem ? 1 : 0);
    }

    const std::size_t kv_h_off = static_cast<std::size_t>(kv_head) * args.paged.block_tokens * D;
    const std::uint32_t pshift = args.paged.page_shift;
    const std::uint32_t pmask  = args.paged.page_mask;

    // Stage Q [Br, D] into swizzled SMEM
    for (int chunk = tid; chunk < Br * VecRow; chunk += Threads) {
        const int row = chunk / VecRow;
        const int d   = (chunk % VecRow) * 8;
        auto* dst     = q_s + row * D + common::swizzle_xor_64(row, d);
        if (q0 + row < live) {
            common::cp_async<16>(
                dst, args.q + (static_cast<std::int64_t>(q0 + row) * q_heads + q_head) * D + d);
        } else {
            common::store_vec(dst, make_int4(0, 0, 0, 0));
        }
    }

    auto stage_kv_plane = [&]<typename Elem>(Elem* dst, std::size_t plane_off, int k0,
                                             std::uint64_t poff) {
        const bool full = (k0 + Bc - 1) <= max_query_abs;
        const Elem* src = reinterpret_cast<const Elem*>(args.paged.arena_base + poff + plane_off) +
                          kv_h_off + static_cast<std::size_t>(k0 & pmask) * D;
        if (full) {
#pragma unroll
            for (int chunk = tid; chunk < Bc * VecRow; chunk += Threads) {
                const int kl = chunk / VecRow;
                const int d  = (chunk % VecRow) * 8;
                common::cp_async<16, Cache::cg>(
                    dst + kl * D + common::swizzle_xor_64(kl, d), src + kl * D + d);
            }
        } else {
#pragma unroll
            for (int chunk = tid; chunk < Bc * VecRow; chunk += Threads) {
                const int kl = chunk / VecRow;
                const int d  = (chunk % VecRow) * 8;
                Elem* p      = dst + kl * D + common::swizzle_xor_64(kl, d);
                if (k0 + kl <= max_query_abs) {
                    common::cp_async<16, Cache::cg>(p, src + kl * D + d);
                } else {
                    common::store_vec(p, make_int4(0, 0, 0, 0));
                }
            }
        }
    };

    const int k_first = k_begin + kb_begin * Bc;
    std::uint64_t cur_poff =
        resolve_local_page_offset<false, PagedSwa>(args.paged, table_row,
                                                   static_cast<std::uint32_t>(k_first) >> pshift);
    if (args.k_in != nullptr) { ninfer::pdl::wait_for_dependencies(); }
    // Stage K[0] alongside Q so Q and K[0] arrive in a single wait!
    stage_kv_plane(k_s, args.paged.k_data_off, k_first, cur_poff);
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();

    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int warp_row0 = warp * 16;
    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int b_rin     = lane & 7;

    // Precompute swizzled SMEM lane bases once (zero swizzle ALU inside inner loops!)
    const unsigned q_lane_base = common::smem_addr(q_s) + static_cast<unsigned>((warp_row0 + a_rowoff) * D * 2);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);
    const unsigned k_lane_base =
        common::smem_addr(k_s) + static_cast<unsigned>(b_rin * D * 2 + (lane >> 4) * (8 * D * 2));
    const unsigned k_as        = static_cast<unsigned>(((lane >> 3) & 1) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);
    const unsigned v_lane_base =
        common::smem_addr(v_s) + static_cast<unsigned>((((lane >> 3) & 1) * 8 + b_rin) * D * 2);
    const unsigned v_as        = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r         = static_cast<unsigned>(b_rin << 4);

    float acc[PVNt][4] = {};
    OnlineSoftmaxRow state0, state1;
    const float scale_l2 = args.mod.scale * kLog2E;

    const int row0  = warp_row0 + gid;
    const int row1  = warp_row0 + gid + 8;
    const int qrow0 = q0 + row0;
    const int qrow1 = q0 + row1;
    const int qabs0 = (qrow0 < live) ? args.pos[qrow0] : -1;
    const int qabs1 = (qrow1 < live) ? args.pos[qrow1] : -1;
    const int swa0  = PagedSwa ? max(0, qabs0 + 1 - static_cast<int>(args.mod.sliding_window)) : 0;
    const int swa1  = PagedSwa ? max(0, qabs1 + 1 - static_cast<int>(args.mod.sliding_window)) : 0;

    auto step = [&]<bool FullTile>(int kb) {
        const int k0 = k_begin + kb * Bc;
        // Stage V[kb] concurrently while QK MMA consumes K[kb]!
        stage_kv_plane(v_s, args.paged.v_data_off, k0, cur_poff);
        common::cp_commit();

        float score[QKNt][4] = {};
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        common::ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                            common::swizzle_xor_address(q_lane_base, 0U, q_as, q_r));
#pragma unroll
        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
            common::ldmatrix_x4(
                bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                common::swizzle_xor_address(k_lane_base + static_cast<unsigned>(nt2 * (8 * D * 2)),
                                            0U, k_as, k_r));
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
                        common::swizzle_xor_address(
                            k_lane_base + static_cast<unsigned>(nt2 * (8 * D * 2)), ck, k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0],
                                 af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
            }
        }

        // Wait V[kb] ready, sync before overwriting K[kb] with K[kb+1]!
        common::cp_wait<0>();
        __syncthreads();
        if (kb + 1 < kb_end) {
            const int knext = k0 + Bc;
            cur_poff        = resolve_local_page_offset<false, PagedSwa>(
                args.paged, table_row, static_cast<std::uint32_t>(knext) >> pshift);
            stage_kv_plane(k_s, args.paged.k_data_off, knext, cur_poff);
            common::cp_commit();
        }

        // Softmax (runs overlapped with K[kb+1] async load!)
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
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                score[nt][0] = (qrow0 < live && key0 <= qabs0 && (!PagedSwa || key0 >= swa0))
                                   ? score[nt][0]
                                   : -CUDART_INF_F;
                score[nt][1] = (qrow0 < live && key1 <= qabs0 && (!PagedSwa || key1 >= swa0))
                                   ? score[nt][1]
                                   : -CUDART_INF_F;
                score[nt][2] = (qrow1 < live && key0 <= qabs1 && (!PagedSwa || key0 >= swa1))
                                   ? score[nt][2]
                                   : -CUDART_INF_F;
                score[nt][3] = (qrow1 < live && key1 <= qabs1 && (!PagedSwa || key1 >= swa1))
                                   ? score[nt][3]
                                   : -CUDART_INF_F;
                bm0          = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1          = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        bm0 = common::warp_max<4>(bm0, 0xffffffffU);
        bm1 = common::warp_max<4>(bm1, 0xffffffffU);

        const float alpha0     = state0.update<!FullTile>(bm0, scale_l2);
        const float alpha1     = state1.update<!FullTile>(bm1, scale_l2);
        const float nm0_scaled = state0.scaled_maximum;
        const float nm1_scaled = state1.scaled_maximum;

        float bl0 = 0.0F, bl1 = 0.0F;
        unsigned p_frag[PVKs][4];
        auto pack_p = [](float x, float y) -> unsigned {
            if constexpr (VIsF16) { return common::pack_f16x2(x, y); }
            else { return common::pack_bf16x2(x, y); }
        };
        if constexpr (FullTile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled));
                const float p01 = common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled));
                const float p10 = common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled));
                const float p11 = common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled));
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                const int pk = nt >> 1;
                if ((nt & 1) == 0) {
                    p_frag[pk][0] = pack_p(p00, p01);
                    p_frag[pk][1] = pack_p(p10, p11);
                } else {
                    p_frag[pk][2] = pack_p(p00, p01);
                    p_frag[pk][3] = pack_p(p10, p11);
                }
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 =
                    score[nt][0] > -CUDART_INF_F
                        ? common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled))
                        : 0.0F;
                const float p01 =
                    score[nt][1] > -CUDART_INF_F
                        ? common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled))
                        : 0.0F;
                const float p10 =
                    score[nt][2] > -CUDART_INF_F
                        ? common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled))
                        : 0.0F;
                const float p11 =
                    score[nt][3] > -CUDART_INF_F
                        ? common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled))
                        : 0.0F;
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                const int pk = nt >> 1;
                if ((nt & 1) == 0) {
                    p_frag[pk][0] = pack_p(p00, p01);
                    p_frag[pk][1] = pack_p(p10, p11);
                } else {
                    p_frag[pk][2] = pack_p(p00, p01);
                    p_frag[pk][3] = pack_p(p10, p11);
                }
            }
        }

        state0.accumulate(alpha0, bl0);
        state1.accumulate(alpha1, bl1);
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        // PV MMA (double-buffered ldmatrix_x4_t, runs overlapped with K[kb+1] async load!)
        constexpr int PVHalf  = PVNt / 2;
        constexpr int PVLoads = PVKs * PVHalf;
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
                    common::swizzle_xor_address(
                        v_lane_base + static_cast<unsigned>(k2 * (16 * D * 2)), ckv, v_as, v_r));
            }
            if constexpr (VIsF16) {
                common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0],
                                p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][0], vf[cur][1]);
                common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                p_frag[k][0], p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][2],
                                vf[cur][3]);
            } else {
                common::mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0],
                                 p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][0], vf[cur][1]);
                common::mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                 p_frag[k][0], p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][2],
                                 vf[cur][3]);
            }
        }

        if (kb + 1 < kb_end) {
            common::cp_wait<0>();
            __syncthreads();
        }
    };

    const int full_end_global =
        (!PagedSwa && q0 + Br <= live && min_query_abs >= k_begin) ? min(total_k_blocks, (min_query_abs + 1 - k_begin) / Bc) : 0;
    const int full_end = max(kb_begin, min(kb_end, full_end_global));
    for (int kb = kb_begin; kb < full_end; ++kb) { step.template operator()<true>(kb); }
    for (int kb = full_end; kb < kb_end; ++kb) { step.template operator()<false>(kb); }

    const std::int64_t partial_start =
        args.ragged_long ? static_cast<std::int64_t>(partial_base + split) * Br - q0
                         : static_cast<std::int64_t>(split) * width;
    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
    state0.finish();
    state1.finish();

    const float m0_log2 = state0.maximum * scale_l2;
    const float m1_log2 = state1.maximum * scale_l2;

    auto emit = [&](int qrow, float m_l2, float l_sum, int hi) {
        if (qrow >= live) { return; }
        if (num_splits == 1) {
            const std::int64_t row_off = static_cast<std::int64_t>(qrow) * q_heads + q_head;
            const float inv            = l_sum > 0.0F ? __frcp_rn(l_sum) : 0.0F;
            __nv_bfloat16* dst         = args.out + row_off * D;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d0 = n * 8 + 2 * lid;
                float v0     = (hi == 0 ? acc[n][0] : acc[n][2]) * inv;
                float v1     = (hi == 0 ? acc[n][1] : acc[n][3]) * inv;
                if (args.mod.output_gate != nullptr) {
                    const float2 gf = common::bf16x2_bits_to_float2(
                        *reinterpret_cast<const unsigned*>(args.mod.output_gate + row_off * D + d0));
                    v0 *= common::sigmoid(gf.x);
                    v1 *= common::sigmoid(gf.y);
                }
                *reinterpret_cast<unsigned*>(dst + d0) = common::pack_bf16x2(v0, v1);
            }
            if (lid == 0 && args.mod.lse_out != nullptr) {
                args.mod.lse_out[row_off] = natural_lse_from_log2(m_l2, l_sum);
            }
        } else {
            const std::int64_t prow = (partial_start + qrow) * q_heads + q_head;
            float* pdst = args.partials.acc + prow * D;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d0 = n * 8 + 2 * lid;
                *reinterpret_cast<float2*>(pdst + d0) =
                    make_float2(hi == 0 ? acc[n][0] : acc[n][2], hi == 0 ? acc[n][1] : acc[n][3]);
            }
            if (lid == 0) {
                args.partials.m[prow] = m_l2;
                args.partials.l[prow] = l_sum;
            }
        }
    };
    emit(qrow0, m0_log2, state0.sum, 0);
    emit(qrow1, m1_log2, state1.sum, 1);
    if (split == 0 && q0 + Br > live) { zero_rows(live, min(q0 + Br, width)); }

}

template <int D, bool VIsF16>
inline void launch_bf16_tiled_for_d(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.k_in != nullptr && args.ragged_long == nullptr) { launch_causal_append_batched(args, stream); }
    constexpr int Br = 64;
    constexpr int Bc = 64;
    const int q_blocks =
        args.ragged_long != nullptr ? args.split.pool_splits : common::div_up(args.width, Br);
    const int splits = args.split.uses_partials && !args.ragged_long ? args.split.pool_splits : 1;
    const bool qblock_first = (args.ragged_long == nullptr && !args.split.uses_partials);
    const dim3 grid = qblock_first
                          ? dim3(static_cast<unsigned>(q_blocks),
                                 static_cast<unsigned>(args.geom.query_heads), 1U)
                          : dim3(static_cast<unsigned>(args.geom.query_heads),
                                 static_cast<unsigned>(q_blocks), static_cast<unsigned>(splits));
    const bool swa = (args.paged.swa_blocks > 0U || args.mod.sliding_window > 0U);
    constexpr std::size_t kSmem = static_cast<std::size_t>(Br + 2 * Bc) * D * 2;
    static_assert(kSmem <= 99 * 1024);

    auto run_tiled = [&]<bool Swa>() {
        constexpr auto fn = bf16_tiled_mma_kernel<D, Br, Bc, VIsF16, Swa>;
        common::prepare_shared<kSmem, fn, true>(args.device_id);
        if (args.k_in != nullptr) {
            const ninfer::pdl::LaunchConfig cfg{grid, dim3((Br / 16) * 32), kSmem, stream};
            CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, fn, args));
        } else {
            fn<<<grid, (Br / 16) * 32, kSmem, stream>>>(args);
        }
    };
    if (swa) { run_tiled.template operator()<true>(); }
    else { run_tiled.template operator()<false>(); }
    CUDA_CHECK(cudaGetLastError());
    if (args.split.uses_partials) {
        launch_causal_tiled_merge(args, Br, /*log2_max=*/true, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
