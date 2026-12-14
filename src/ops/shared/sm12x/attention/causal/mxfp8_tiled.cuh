#pragma once

#include "shared/cuda/primitives/launch.h"
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "common/attention/partition.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/causal/launch.h"
#include "shared/sm12x/attention/core/hadamard.cuh"
#include "shared/sm12x/attention/core/kv_codec.cuh"
#include "shared/sm12x/attention/core/page_accessor.cuh"
#include "shared/sm12x/attention/core/softmax.cuh"
#include "shared/sm12x/attention/core/split_pool_dev.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

template <bool VIsNvfp4, bool DirectOut>
__global__ __launch_bounds__(256, 1) void causal_mxfp8_tiled_mma_kernel(
    const __grid_constant__ CausalBatchedLaunchArgs args) {
    constexpr int D             = 256;
    constexpr int Br            = 128; // 8 warps x 16 rows
    constexpr int Bc            = 64;
    constexpr int Warps         = 8;
    constexpr int Threads       = 256;
    constexpr int QKNt          = Bc / 8;  // 8
    constexpr int QKKs          = D / 32;  // 8
    constexpr int PVKs          = Bc / 16; // 4
    constexpr int PVNt          = D / 8;   // 32
    constexpr int PVHalf        = PVNt / 2; // 16
    constexpr int PVLoads       = PVKs * PVHalf; // 64
    constexpr int kVRawRowBytes = VIsNvfp4 ? 128 : 256;
    constexpr unsigned FullMask = 0xffffffffU;

    // Exact dynamic SMEM layout (fits <= 99 KiB on SM120/SM121!):
    //   q_fp8     [128 * 256]      = 32768 B
    //   k_fp8     [64 * 256]       = 16384 B
    //   v_raw     [64 * 256|128]   = 16384 B | 8192 B
    //   v_f16     [64 * 256 * 2]   = 32768 B
    //   q_scale   [128 * 4]        =   512 B
    //   k_scale   [64 * 2]         =   128 B
    //   v_scale   [64 * 8 | 64*16] =   512 B | 1024 B
    //   Total: FP8 = 99,456 B | K8V4 = 91,776 B  (<= 101,376 B!)
    extern __shared__ std::uint8_t dyn_smem[];
    std::uint8_t* q_fp8     = dyn_smem;
    std::uint8_t* k_fp8     = q_fp8 + Br * D;
    std::uint8_t* v_raw     = k_fp8 + Bc * D;
    __half* v_f16           = reinterpret_cast<__half*>(v_raw + Bc * kVRawRowBytes);
    float* q_scale_s        = reinterpret_cast<float*>(v_f16 + Bc * D);
    std::uint8_t* k_scale_s = reinterpret_cast<std::uint8_t*>(q_scale_s + Br);
    unsigned* v_scale_fp8_s = reinterpret_cast<unsigned*>(k_scale_s + Bc * 2);
    std::uint8_t* v_scale_fp4_s = k_scale_s + Bc * 2;

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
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

    // 1. Load + Hadamard (if enabled) + MXFP8 quantize 128 Q rows into swizzled q_fp8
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
        amax            = common::warp_max(amax, FullMask);
        const float qs  = amax > 0.0F ? (amax * (1.0F / common::kFp8E4M3MaxFinite)) : 0.0F;
        const float inv = qs > 0.0F ? __frcp_rn(qs) : 0.0F;

        const std::uint32_t p0 =
            static_cast<std::uint32_t>(common::fp8_quant_code(vals[0], inv)) |
            (static_cast<std::uint32_t>(common::fp8_quant_code(vals[1], inv)) << 8) |
            (static_cast<std::uint32_t>(common::fp8_quant_code(vals[2], inv)) << 16) |
            (static_cast<std::uint32_t>(common::fp8_quant_code(vals[3], inv)) << 24);
        const std::uint32_t p1 =
            static_cast<std::uint32_t>(common::fp8_quant_code(vals[4], inv)) |
            (static_cast<std::uint32_t>(common::fp8_quant_code(vals[5], inv)) << 8) |
            (static_cast<std::uint32_t>(common::fp8_quant_code(vals[6], inv)) << 16) |
            (static_cast<std::uint32_t>(common::fp8_quant_code(vals[7], inv)) << 24);
        const int d8     = lane * 8;
        const int sw_col = (((d8 >> 4) ^ (r & 7)) << 4) + (d8 & 8);
        *reinterpret_cast<uint2*>(q_fp8 + r * D + sw_col) = make_uint2(p0, p1);
        if (lane == 0) { q_scale_s[r] = qs; }
    }
    __syncthreads();

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int warp_r0  = warp * 16;
    const int row0     = warp_r0 + gid;
    const int row1     = row0 + 8;
    const int qtok0    = q0 + row0;
    const int qtok1    = q0 + row1;
    const int qabs0    = (qtok0 < live) ? args.pos[qtok0] : -1;
    const int qabs1    = (qtok1 < live) ? args.pos[qtok1] : -1;
    const float qs0    = q_scale_s[row0];
    const float qs1    = q_scale_s[row1];
    const float scale_l2 = args.mod.scale * common::kLog2E;

    // Precomputed per-lane swizzled ldmatrix addresses (matches SM12x cuobjdump optimal schedule!)
    const int a_mat        = lane >> 3;
    const int a_rin        = lane & 7;
    const int a_rowoff     = a_rin + ((a_mat & 1) << 3);
    const int a_coloff     = (a_mat >> 1) << 3;
    const int b_rin        = lane & 7;
    const int b_koff       = ((lane >> 3) & 1) << 3;
    const unsigned q_base  = common::smem_addr(q_fp8) + (warp_r0 + a_rowoff) * D;
    const unsigned q_as    = (a_coloff >> 3) << 4;
    const unsigned q_r     = a_rin << 4;
    const unsigned k_base_sm = common::smem_addr(k_fp8) + b_rin * D + (lane >> 4) * (8 * D);
    const unsigned k_as    = (b_koff >> 3) << 4;
    const unsigned k_r     = b_rin << 4;
    const unsigned v_base  = common::smem_addr(v_f16) + (((lane >> 3) & 1) * 8 + b_rin) * D * 2;
    const unsigned v_as    = (lane >> 4) << 4;
    const unsigned v_r     = b_rin << 4;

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
        const std::uint8_t* kp       = page_ptr + args.paged.k_data_off + (kv_stride + tip) * D;
        const std::uint8_t* ks       = page_ptr + args.paged.k_scale_off + (kv_stride + tip) * 2;
        const std::uint8_t* vp =
            page_ptr + args.paged.v_data_off + (kv_stride + tip) * kVRawRowBytes;
        const std::uint8_t* vs =
            page_ptr + args.paged.v_scale_off + (kv_stride + tip) * (VIsNvfp4 ? 16 : 2);

        bool single_factor = true;
        for (int kl = tid; kl < Bc; kl += Threads) {
            if (k0 + kl <= max_query_abs) {
                *reinterpret_cast<std::uint16_t*>(k_scale_s + 2 * kl) =
                    *reinterpret_cast<const std::uint16_t*>(ks + 2 * kl);
                if constexpr (!VIsNvfp4) {
                    const unsigned pair = *reinterpret_cast<const std::uint16_t*>(vs + 2 * kl);
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const unsigned raw = (pair >> (8 * g)) & 255u;
                        const __half fac   = __float2half_rn(__uint_as_float(raw << 23));
                        v_scale_fp8_s[2 * kl + g] =
                            static_cast<unsigned>(__half_as_ushort(fac)) | (raw << 16);
                        single_factor &= (raw >= 103u && raw <= 142u);
                    }
                } else {
                    common::cp_async<16, Cache::cg>(v_scale_fp4_s + kl * 16, vs + kl * 16);
                }
            } else {
                *reinterpret_cast<std::uint16_t*>(k_scale_s + 2 * kl) = 0;
                if constexpr (!VIsNvfp4) {
                    v_scale_fp8_s[2 * kl]     = 0;
                    v_scale_fp8_s[2 * kl + 1] = 0;
                } else {
                    common::store_vec(v_scale_fp4_s + kl * 16, make_int4(0, 0, 0, 0));
                }
            }
        }

#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int kl     = chunk / (D / 16);
            const int dc     = chunk - kl * (D / 16);
            std::uint8_t* kd = k_fp8 + kl * D + ((dc ^ (kl & 7)) << 4);
            if (k0 + kl <= max_query_abs) {
                common::cp_async<16, Cache::cg>(kd, kp + kl * D + dc * 16);
                if constexpr (!VIsNvfp4) {
                    common::cp_async<16, Cache::cg>(v_raw + kl * D + dc * 16,
                                                    vp + kl * D + dc * 16);
                }
            } else {
                common::store_vec(kd, make_int4(0, 0, 0, 0));
                if constexpr (!VIsNvfp4) {
                    common::store_vec(v_raw + kl * D + dc * 16, make_int4(0, 0, 0, 0));
                }
            }
        }
        if constexpr (VIsNvfp4) {
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * (kVRawRowBytes / 16); chunk += Threads) {
                const int kl = chunk / (kVRawRowBytes / 16);
                const int dc = chunk - kl * (kVRawRowBytes / 16);
                if (k0 + kl <= max_query_abs) {
                    common::cp_async<16, Cache::cg>(v_raw + kl * kVRawRowBytes + dc * 16,
                                                    vp + kl * kVRawRowBytes + dc * 16);
                } else {
                    common::store_vec(v_raw + kl * kVRawRowBytes + dc * 16, make_int4(0, 0, 0, 0));
                }
            }
        }
        common::cp_commit();
        return single_factor;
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
    bool value_half    = true;
    const int first_kb = next_owned_kb(0);
    if (first_kb < key_blocks) {
        value_half = issue_kv_tile(split_k0 + first_kb * Bc);
        common::cp_wait<0>();
        if constexpr (!VIsNvfp4) { value_half = __syncthreads_and(value_half); }
        else { __syncthreads(); }
    }

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    OnlineSoftmaxRow state0, state1;

    const auto run_tile = [&]<bool FullTile>(int kb, int next_kb) {
        const int k0 = split_k0 + kb * Bc;

        // Expand V_raw -> swizzled v_f16 (256 threads in parallel!)
        if constexpr (VIsNvfp4) {
#pragma unroll 1
            for (int task = tid; task < Bc * 16; task += Threads) {
                const int kl   = task >> 4;
                const int grp  = task & 15;
                const int d    = grp * 16;
                const auto dec = common::nvfp4_dequant_f16x16(
                    v_raw + kl * kVRawRowBytes + grp * 8, v_scale_fp4_s[kl * 16 + grp]);
                common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec.lo);
                common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d + 8), dec.hi);
            }
        } else {
            if (value_half) {
#pragma unroll 1
                for (int chunk = tid; chunk < Bc * 32; chunk += Threads) {
                    const int kl = chunk >> 5;
                    const int c  = chunk & 31;
                    const int d  = c * 8;
                    const int4 dec = common::fp8_dequant_f16x8_scaled(
                        v_raw + kl * D + d,
                        __ushort_as_half(static_cast<std::uint16_t>(v_scale_fp8_s[2 * kl + (c >> 4)])));
                    common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec);
                }
            } else {
#pragma unroll 1
                for (int chunk = tid; chunk < Bc * 32; chunk += Threads) {
                    const int kl = chunk >> 5;
                    const int c  = chunk & 31;
                    const int d  = c * 8;
                    const int4 dec = common::fp8_dequant_f16x8(
                        v_raw + kl * D + d,
                        static_cast<std::uint8_t>(v_scale_fp8_s[2 * kl + (c >> 4)] >> 16));
                    common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec);
                }
            }
        }

        // Software-pipelined MXFP8 QK MMA (ldmatrix_x4 overlapped with mma_fp8_e4m3_scaled!)
        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        common::ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                            common::swizzle_xor_address(q_base, 0u, q_as, q_r));
#pragma unroll
        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
            common::ldmatrix_x4(
                bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                common::swizzle_xor_address(k_base_sm + static_cast<unsigned>(nt2 * (8 * D)),
                                            0u, k_as, k_r));
        }
#pragma unroll
        for (int kk = 0; kk < QKKs; ++kk) {
            const int cur = kk & 1;
            const int nxt = cur ^ 1;
            if (kk + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((kk + 1) << 5);
                common::ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                                    common::swizzle_xor_address(q_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    common::ldmatrix_x4(
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        common::swizzle_xor_address(
                            k_base_sm + static_cast<unsigned>(nt2 * (8 * D)), ck, k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                common::mma_fp8_e4m3_scaled(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                            af[cur][0], af[cur][1], af[cur][2], af[cur][3],
                                            bf[cur][nt][0], bf[cur][nt][1], 0x7fu,
                                            k_scale_s[2 * (nt * 8 + gid) + (kk >> 2)]);
            }
        }

#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] *= qs0;
            score[nt][1] *= qs0;
            score[nt][2] *= qs1;
            score[nt][3] *= qs1;
        }

        // QK finished reading k_fp8 & V finished expanding into v_f16 -> issue NEXT tile NOW!
        __syncthreads();
        bool next_half = true;
        if (next_kb < key_blocks) { next_half = issue_kv_tile(split_k0 + next_kb * Bc); }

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
        if constexpr (FullTile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_l2));
                const float p01 = common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_l2));
                const float p10 = common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_l2));
                const float p11 = common::exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_l2));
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
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 =
                    score[nt][0] > -CUDART_INF_F
                        ? common::exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_l2))
                        : 0.0F;
                const float p01 =
                    score[nt][1] > -CUDART_INF_F
                        ? common::exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_l2))
                        : 0.0F;
                const float p10 =
                    score[nt][2] > -CUDART_INF_F
                        ? common::exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_l2))
                        : 0.0F;
                const float p11 =
                    score[nt][3] > -CUDART_INF_F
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

        // Software-pipelined FP16 PV MMA (64 ldmatrix_x4_t overlapped with 128 mma_f16!)
        unsigned vf[2][4];
        common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                              common::swizzle_xor_address(v_base, 0u, v_as, v_r));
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
                    common::swizzle_xor_address(v_base + static_cast<unsigned>(k2 * (16 * D * 2)),
                                                ckv, v_as, v_r));
            }
            common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0],
                            p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][0], vf[cur][1]);
            common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                            p_frag[k][0], p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][2],
                            vf[cur][3]);
        }

        if (next_kb < key_blocks) {
            common::cp_wait<0>();
            if constexpr (!VIsNvfp4) { value_half = __syncthreads_and(next_half); }
            else { __syncthreads(); }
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
    state0.finish();
    state1.finish();

    if (direct_write) {
        const float inv0 = state0.sum > 0.0F ? __frcp_rn(state0.sum) : 0.0F;
        const float inv1 = state1.sum > 0.0F ? __frcp_rn(state1.sum) : 0.0F;
        if constexpr (VIsNvfp4) {
            // Inverse Hadamard needs the full 256-dim row -> reuse 16 rows/warp in dyn_smem!
            // 8 warps * 16 rows * 256 * 4 = 131072 > 91KB -> process 2 halves of 8 rows/warp (65536 B <= 91KB)!
            float* out_s = reinterpret_cast<float*>(dyn_smem);
            for (int half = 0; half < 2; ++half) {
                __syncthreads();
                const int r_loc = warp * 8 + gid;
                const float inv = (half == 0) ? inv0 : inv1;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    const int d0 = n * 8 + 2 * lid;
                    *reinterpret_cast<float2*>(out_s + r_loc * D + d0) =
                        make_float2(acc[n][half * 2] * inv, acc[n][half * 2 + 1] * inv);
                }
                __syncthreads();
                for (int r = 0; r < 8; ++r) {
                    const int qtok = q0 + warp * 16 + half * 8 + r;
                    if (qtok >= width || (args.ragged_long != nullptr && qtok >= live)) { continue; }
                    const std::int64_t roff = static_cast<std::int64_t>(qtok) * q_heads + q_head;
                    if (qtok >= live) {
                        common::store_vec(args.out + roff * D + lane * 8, make_uint4(0, 0, 0, 0));
                        continue;
                    }
                    float vals[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = out_s[(warp * 8 + r) * D + lane * 8 + i]; }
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
                    uint4 packed;
                    packed.x = common::pack_bf16x2(vals[0], vals[1]);
                    packed.y = common::pack_bf16x2(vals[2], vals[3]);
                    packed.z = common::pack_bf16x2(vals[4], vals[5]);
                    packed.w = common::pack_bf16x2(vals[6], vals[7]);
                    common::store_vec(args.out + roff * D + lane * 8, packed);
                }
            }
        } else {
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d0 = n * 8 + 2 * lid;
                if (qtok0 < live) {
                    const std::int64_t roff = static_cast<std::int64_t>(qtok0) * q_heads + q_head;
                    float v0 = acc[n][0] * inv0;
                    float v1 = acc[n][1] * inv0;
                    if (args.mod.output_gate != nullptr) {
                        const float2 gf = common::bf16x2_bits_to_float2(
                            *reinterpret_cast<const unsigned*>(args.mod.output_gate + roff * D +
                                                               d0));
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
                            *reinterpret_cast<const unsigned*>(args.mod.output_gate + roff * D +
                                                               d0));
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
        // Store FP32 partials with m in log2-scaled units for unified causal_tiled_merge_kernel!
        const float m0_l2 = state0.maximum > -CUDART_INF_F ? state0.maximum * scale_l2 : -CUDART_INF_F;
        const float m1_l2 = state1.maximum > -CUDART_INF_F ? state1.maximum * scale_l2 : -CUDART_INF_F;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            const int d0 = n * 8 + 2 * lid;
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
        if (lid == 0) {
            if (qtok0 < live) {
                const std::int64_t prow = (partial_start + qtok0) * q_heads + q_head;
                args.partials.m[prow] = m0_l2;
                args.partials.l[prow] = state0.sum;
            }
            if (qtok1 < live) {
                const std::int64_t prow = (partial_start + qtok1) * q_heads + q_head;
                args.partials.m[prow] = m1_l2;
                args.partials.l[prow] = state1.sum;
            }
        }
    }
}

template <bool VIsNvfp4>
void launch_causal_mxfp8_tiled_impl(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    if (args.k_in != nullptr && args.ragged_long == nullptr) { launch_causal_append_batched(args, stream); }
    constexpr int D             = 256;
    constexpr int Br            = 128;
    constexpr int Bc            = 64;
    constexpr int kVRawRowBytes = VIsNvfp4 ? 128 : 256;
    constexpr int kSmemBytes    = Br * D + Bc * D + Bc * kVRawRowBytes + Bc * D * 2 + Br * 4 +
                               Bc * 2 + (VIsNvfp4 ? Bc * 16 : Bc * 2 * 4);
    static_assert(kSmemBytes <= 101376);

    const int q_tiles =
        args.ragged_long != nullptr ? args.split.pool_splits : common::div_up(args.width, Br);
    const bool direct    = !args.split.uses_partials || args.split.pool_splits <= 1;
    const int num_splits = direct || args.ragged_long ? 1 : args.split.pool_splits;

    const dim3 grid(static_cast<unsigned>(args.geom.query_heads), static_cast<unsigned>(q_tiles),
                    static_cast<unsigned>(num_splits));
    const dim3 block(256U, 1U, 1U);

    auto invoke = [&]<bool DirectOut>() {
        constexpr auto fn = &causal_mxfp8_tiled_mma_kernel<VIsNvfp4, DirectOut>;
        common::prepare_shared<kSmemBytes, fn, true>(args.device_id);
        if (args.k_in != nullptr) {
            const ninfer::pdl::LaunchConfig cfg{
                .grid               = grid,
                .block              = block,
                .dynamic_smem_bytes = static_cast<std::size_t>(kSmemBytes),
                .stream             = stream,
            };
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
