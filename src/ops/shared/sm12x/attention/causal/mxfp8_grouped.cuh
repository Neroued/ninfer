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
#include "shared/sm12x/attention/causal/common_dev.cuh"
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

__device__ __forceinline__ int mxfp8_seq_valid(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].seq_len; }
    if (args.valid == nullptr) { return args.width; }
    const int v = args.valid[b];
    return v < 0 ? 0 : (v > args.width ? args.width : v);
}

__device__ __forceinline__ int mxfp8_seq_q_start(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].q_start; }
    return b * args.width;
}

__device__ __forceinline__ int mxfp8_seq_k_begin_aligned(const CausalBatchedLaunchArgs& args,
                                                         int first_pos) {
    if (args.mod.sliding_window == 0U) { return 0; }
    const int kmin = first_pos - static_cast<int>(args.mod.sliding_window) + 1;
    if (kmin <= 0) { return 0; }
    return kmin & ~(args.split.key_tile - 1);
}

__device__ __forceinline__ int mxfp8_seq_visible_tiles(const CausalBatchedLaunchArgs& args, int b) {
    const int live = mxfp8_seq_valid(args, b);
    if (live <= 0) { return 0; }
    const std::int32_t* pos = args.pos + static_cast<std::int64_t>(mxfp8_seq_q_start(args, b));
    const int first_pos     = pos[0];
    const int window        = pos[live - 1] + 1;
    const int k_base        = mxfp8_seq_k_begin_aligned(args, first_pos);
    return window > k_base ? common::div_up(window - k_base, args.split.key_tile) : 0;
}

template <int GroupSize, bool VIsNvfp4, int TokenTile, int Warps, int Bc, int MinBlocks,
          bool FusedAppend, bool PagedSwa>
__global__ __launch_bounds__(Warps * 32, MinBlocks) void mxfp8_grouped_mma_kernel(
    const __grid_constant__ CausalBatchedLaunchArgs args) {
    constexpr int D               = 256;
    constexpr int Wc              = Warps;
    constexpr int Threads         = Wc * 32;
    constexpr int RowCount        = TokenTile * GroupSize;
    constexpr int RowTiles        = (RowCount + 15) / 16;
    constexpr int Br              = RowTiles * 16;
    constexpr int QKNt            = Bc / 8;
    constexpr int QKKs            = D / 32; // 8 (m16n8k32 FP8)
    constexpr int PVKs            = Bc / 16;
    constexpr int PVSlices        = Wc / RowTiles;
    constexpr int PVNtTotal       = D / 8; // 32
    constexpr int PVNtPerWarp     = PVNtTotal / PVSlices;
    constexpr int ProducerThreads = RowTiles * 32;
    constexpr int VLoaderThreads  = Threads - ProducerThreads;
    constexpr int PStride         = Bc;
    constexpr int kVRawRowBytes   = VIsNvfp4 ? 128 : 256;
    constexpr int kVScalePerRow   = VIsNvfp4 ? 16 : 2;
    constexpr bool kSingleFactorFast = (!VIsNvfp4 && TokenTile > 1);
    constexpr bool kPipeDecode       = (TokenTile == 1 && RowTiles == 1 && Bc == 32);
    constexpr bool kRegQ             = kPipeDecode;
    constexpr int kKStages           = kPipeDecode ? 2 : 1;
    constexpr int kVStages           = (kPipeDecode && VIsNvfp4) ? 2 : 1;
    constexpr unsigned FullMask      = 0xffffffffU;

    static_assert(Wc % RowTiles == 0);
    static_assert(PVNtTotal % PVSlices == 0);
    static_assert(PVNtPerWarp % 2 == 0);
    static_assert(VLoaderThreads > 0);
    static_assert(Bc == 32 || Bc == 64);

    // Dynamic SMEM:
    //   kPipeDecode (40 KiB dyn + 2.5-3.4 KiB static <= 49 KiB -> 2 blocks/SM!):
    //     K8V4: 2*K_fp8 (16K) + 2*V_raw (8K) + V_f16 (16K)
    //     FP8 : 2*K_fp8 (16K) + 1*V_raw (8K) + V_f16 (16K)
    extern __shared__ std::uint8_t dyn_smem[];
    std::uint8_t* k_fp8_base = dyn_smem;
    std::uint8_t* v_raw_base = k_fp8_base + kKStages * Bc * D;
    __half* v_f16            = reinterpret_cast<__half*>(v_raw_base + kVStages * Bc * kVRawRowBytes);

    // Static SMEM: Q_fp8 (in warp 0 regs when kRegQ), P_s, scales, alpha, split_info
    __shared__ alignas(16) std::uint8_t q_s[kRegQ ? 1 : (Br * D)];
    __shared__ alignas(16) __half p_s[Br * PStride];
    __shared__ alignas(16) std::uint8_t k_scale_s[kKStages * Bc * 2];
    __shared__ alignas(16) std::uint8_t v_scale_raw_s[kVStages * Bc * kVScalePerRow];
    __shared__ float q_scale_tmp[Br];
    __shared__ float alpha_s[Br];
    __shared__ float final_l_s[Br];
    __shared__ int slice_info[5];

    const int tid      = static_cast<int>(threadIdx.x);
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int kv_head  = static_cast<int>(blockIdx.x);
    const int q_tile   = static_cast<int>(blockIdx.y);
    const int worker   = static_cast<int>(blockIdx.z);
    const int tok_base = q_tile * TokenTile;
    const int width    = args.width;
    const int batch_sz = args.ragged_short != nullptr ? args.ragged_hdr[0] : args.batch;
    if (batch_sz <= 0) {
        if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }
    const int q_heads  = args.geom.query_heads;
    const int kv_heads = args.geom.kv_heads;

    // 1. Resolve (batch, split, num_splits, partial_base, total_tiles) via zero-SMEM warp pool
    int b = -1, split = 0, num_splits = 0, partial_base = 0, total_tiles = 0;
    if (batch_sz == 1 && args.split.uses_partials) {
        b           = 0;
        total_tiles = mxfp8_seq_visible_tiles(args, 0);
        if (total_tiles > 0) {
            const int by_t = total_tiles / max(1, args.split.min_tiles_per_split);
            int c          = by_t < 1 ? 1 : by_t;
            if (c > args.split.max_splits_per_seq) { c = args.split.max_splits_per_seq; }
            num_splits = c < args.split.pool_splits ? c : args.split.pool_splits;
            if (num_splits < 1) { num_splits = 1; }
        } else {
            num_splits = 0;
        }
        split        = worker;
        partial_base = 0;
    } else if (batch_sz <= kMaxDynamicPoolBatch && args.split.uses_partials) {
        if (warp == 0) {
            const auto pool = compute_warp_split_pool(
                args.split, batch_sz, [&](int bi) { return mxfp8_seq_visible_tiles(args, bi); });
            const auto sl = pool.worker(worker);
            if (lane == 0) {
                slice_info[0] = sl.batch;
                slice_info[1] = sl.local_split;
                slice_info[2] = sl.num_splits;
                slice_info[3] = sl.partial_base;
                slice_info[4] = sl.tiles;
            }
        }
        __syncthreads();
        b            = slice_info[0];
        split        = slice_info[1];
        num_splits   = slice_info[2];
        partial_base = slice_info[3];
        total_tiles  = slice_info[4];
    } else if (args.split_plan != nullptr) {
        const auto sl = args.split_plan->worker(args.batch, worker);
        b             = sl.batch;
        split         = sl.local_split;
        num_splits    = sl.num_splits;
        partial_base  = sl.partial_base;
        total_tiles   = sl.tiles;
    } else {
        b            = worker;
        split        = 0;
        total_tiles  = (b < batch_sz) ? mxfp8_seq_visible_tiles(args, b) : 0;
        num_splits   = total_tiles > 0 ? 1 : 0;
        partial_base = b;
    }

    if (b < 0 || b >= batch_sz || num_splits <= 0 || split >= num_splits) {
        if (args.ragged_short == nullptr && b >= 0 && b < batch_sz && num_splits == 0 && split == 0) {
            const int tile_toks = min(TokenTile, max(0, width - tok_base));
            for (int i = tid; i < tile_toks * GroupSize * (D / 8); i += Threads) {
                const int row = i / (D / 8);
                const int dc  = (i % (D / 8)) * 8;
                const int tok = tok_base + row / GroupSize;
                const int qh  = kv_head * GroupSize + (row % GroupSize);
                const std::int64_t roff =
                    (static_cast<std::int64_t>(b) * width + tok) * q_heads + qh;
                common::store_vec(args.out + roff * D + dc, make_int4(0, 0, 0, 0));
                if (dc == 0 && args.mod.lse_out != nullptr) {
                    args.mod.lse_out[roff] = -CUDART_INF_F;
                }
            }
        }
        return;
    }

    const bool write_partial = (num_splits > 1);
    const int live           = mxfp8_seq_valid(args, b);
    const int tile_toks      = min(TokenTile, max(0, width - tok_base));
    const int live_tile_toks = min(TokenTile, max(0, live - tok_base));
    const int live_rows      = live_tile_toks * GroupSize;
    const int live_row_tiles = (live_rows + 15) >> 4;
    const int q_start        = mxfp8_seq_q_start(args, b);
    const std::int32_t* pos  = args.pos + static_cast<std::int64_t>(q_start);
    const __nv_bfloat16* q_b = args.q + static_cast<std::int64_t>(q_start) * q_heads * D;
    const int table_row      = args.ragged_short != nullptr
                                   ? args.ragged_short[b].tbl_row
                                   : (args.tbl_rows != nullptr ? args.tbl_rows[b] : b);

    if constexpr (!FusedAppend) {
        if (args.k_in != nullptr) { ninfer::pdl::wait_for_dependencies(); }
    }

    if (live_tile_toks <= 0) {
        if (!write_partial && args.ragged_short == nullptr) {
            for (int i = tid; i < tile_toks * GroupSize * (D / 8); i += Threads) {
                const int row = i / (D / 8);
                const int dc  = (i % (D / 8)) * 8;
                const int tok = tok_base + row / GroupSize;
                const int qh  = kv_head * GroupSize + (row % GroupSize);
                const std::int64_t roff =
                    (static_cast<std::int64_t>(q_start) + tok) * q_heads + qh;
                common::store_vec(args.out + roff * D + dc, make_int4(0, 0, 0, 0));
                if (dc == 0 && args.mod.lse_out != nullptr) {
                    args.mod.lse_out[roff] = -CUDART_INF_F;
                }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    const int first_pos = pos[0];
    const int window    = pos[live - 1] + 1;
    const int k_base    = mxfp8_seq_k_begin_aligned(args, first_pos);

    const int base_t     = total_tiles / num_splits;
    const int rem_t      = total_tiles - base_t * num_splits;
    const int tile_begin = split * base_t + min(split, rem_t);
    const int tile_end   = tile_begin + base_t + (split < rem_t ? 1 : 0);
    const int split_lo   = k_base + tile_begin * Bc;
    const int split_hi   = min(window, k_base + tile_end * Bc);

    // 2. Inline fused KV append (q_tiles == 1 only, guarded by split_hi > first_pos!)
    if constexpr (FusedAppend) {
        if (split_hi > first_pos) {
            for (int tok = warp; tok < live; tok += Wc) {
                const int key = pos[tok];
                if (key >= split_lo && key < split_hi) {
                    const std::uint32_t lp =
                        static_cast<std::uint32_t>(key) >> args.paged.page_shift;
                    const std::uint32_t tip =
                        static_cast<std::uint32_t>(key) & args.paged.page_mask;
                    const bool cp_ok = (args.paged.cp_size <= 1U) ||
                                       ((lp % args.paged.cp_size) == args.paged.cp_rank);
                    const std::uint32_t local_lp =
                        (args.paged.cp_size > 1U) ? (lp / args.paged.cp_size) : lp;
                    const std::uint64_t poff =
                        cp_ok ? resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, local_lp)
                              : context::kInvalidByteOffset;
                    if (poff != context::kInvalidByteOffset) {
                        std::uint8_t* page_ptr = args.paged.arena_base + poff;
                        const std::int64_t in_off =
                            ((static_cast<std::int64_t>(b) * width + tok) * kv_heads + kv_head) * D;
                        kv_write_plane_warp(args.k_in + in_off, page_ptr, args.paged.k_data_off,
                                            args.paged.k_scale_off,
                                            context::KvQuantFormat::Fp8Group128Ue8m0, false,
                                            args.mod.hadamard_k, D, kv_head, tip,
                                            args.paged.block_tokens, lane);
                        kv_write_plane_warp(
                            args.v_in + in_off, page_ptr, args.paged.v_data_off,
                            args.paged.v_scale_off,
                            VIsNvfp4 ? context::KvQuantFormat::Nvfp4Group16Ue4m3
                                     : context::KvQuantFormat::Fp8Group128Ue8m0,
                            false, args.mod.hadamard_v, D, kv_head, tip,
                            args.paged.block_tokens, lane);
                    }
                }
            }
            __syncthreads();
        }
    }

    const int max_tile_abs = pos[tok_base + live_tile_toks - 1];
    const int eff_end      = min(split_hi, max_tile_abs + 1);
    if (split_lo >= eff_end) {
        if (write_partial) {
            for (int r = tid; r < live_rows; r += Threads) {
                const int tok = tok_base + r / GroupSize;
                const int qh  = kv_head * GroupSize + (r % GroupSize);
                const std::int64_t prow =
                    (static_cast<std::int64_t>(partial_base + split) * width + tok) * q_heads + qh;
                args.partials.m[prow] = -CUDART_INF_F;
                args.partials.l[prow] = 0.0F;
            }
            for (int i = tid; i < live_rows * (D / 4); i += Threads) {
                const int r   = i / (D / 4);
                const int dc  = (i % (D / 4)) * 4;
                const int tok = tok_base + r / GroupSize;
                const int qh  = kv_head * GroupSize + (r % GroupSize);
                const std::int64_t prow =
                    (static_cast<std::int64_t>(partial_base + split) * width + tok) * q_heads + qh;
                *reinterpret_cast<float4*>(args.partials.acc + prow * D + dc) =
                    make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            }
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    // 3. Load + Hadamard (if enabled) + MXFP8 quantize Q rows (reusing v_f16 transiently when kRegQ)
    std::uint8_t* q_stage = kRegQ ? reinterpret_cast<std::uint8_t*>(v_f16) : q_s;
    for (int i = tid; i < Br * (D / 16); i += Threads) {
        common::store_vec(q_stage + i * 16, make_int4(0, 0, 0, 0));
    }
    if (tid < Br) { q_scale_tmp[tid] = 0.0F; }
    __syncthreads();

    for (int r = warp; r < live_rows; r += Wc) {
        const int tok = tok_base + r / GroupSize;
        const int qh  = kv_head * GroupSize + (r % GroupSize);
        float vals[8];
        const uint4 raw = common::load_vec<uint4>(
            q_b + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + lane * 8);
        const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
        const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
        const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
        const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
        vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
        vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
        if (args.mod.hadamard_k) { hadamard_d256_warp_contiguous(vals, lane); }
        float amax = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) { amax = fmaxf(amax, fabsf(vals[i])); }
        amax           = common::warp_max(amax, FullMask);
        const float qs = amax > 0.0F ? (amax * (1.0F / common::kFp8E4M3MaxFinite)) : 0.0F;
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
        const int d8       = lane * 8;
        const int sw_chunk = ((d8 >> 4) ^ (r & 7)) << 4;
        const int sw_col   = sw_chunk + (d8 & 8);
        *reinterpret_cast<uint2*>(q_stage + r * D + sw_col) = make_uint2(p0, p1);
        if (lane == 0) { q_scale_tmp[r] = qs; }
    }
    __syncthreads();

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3; // in 2B units -> *2 = byte offset (0 or 16)
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    unsigned q_reg[kRegQ ? QKKs : 1][4];
    if constexpr (kRegQ) {
        if (warp == 0) {
            const int ar = a_rowoff;
#pragma unroll
            for (int kk = 0; kk < QKKs; ++kk) {
                const int acol_b = kk * 32 + a_coloff * 2;
                const int a_sw   = ((acol_b >> 4) ^ (ar & 7)) << 4;
                common::ldmatrix_x4(q_reg[kk][0], q_reg[kk][1], q_reg[kk][2], q_reg[kk][3],
                                    common::smem_addr(q_stage + ar * D + a_sw));
            }
        }
        __syncthreads();
    }

    const float scale_l2 = args.mod.scale * common::kLog2E;
    float q_scale_l2_r0  = 0.0F;
    float q_scale_l2_r1  = 0.0F;
    if (warp < RowTiles) {
        const int r0 = warp * 16 + gid;
        const float qs0 = (lid == 0 && r0 < live_rows) ? q_scale_tmp[r0] : 0.0F;
        const float qs1 = (lid == 0 && r0 + 8 < live_rows) ? q_scale_tmp[r0 + 8] : 0.0F;
        q_scale_l2_r0   = __shfl_sync(FullMask, qs0, gid * 4) * scale_l2;
        q_scale_l2_r1   = __shfl_sync(FullMask, qs1, gid * 4) * scale_l2;
    }

    // Precompute swizzled QK & PV lane bases!
    const int c_tile      = warp % RowTiles;
    const int c_slice     = warp / RowTiles;
    const int c_row_base  = c_tile * 16;
    const int d_base      = c_slice * PVNtPerWarp * 8;
    const unsigned v_base = common::smem_addr(v_f16) +
                            (((lane >> 3) & 1) * 8 + (lane & 7)) * D * 2;
    const unsigned v_as   = (lane >> 4) << 4;
    const unsigned v_r    = (lane & 7) << 4;

    // 4. Async KV tile loader -- ALL scales AND codes via cp_async_zfill<16, quant_kv_load_cache()> (0 stall!)
    const int key_blocks         = common::div_up(eff_end - split_lo, Bc);
    const std::uint32_t blk_toks = args.paged.block_tokens;
    const std::size_t kv_stride  = static_cast<std::size_t>(kv_head) * blk_toks;
    std::uint32_t cached_lp      = 0xffffffffU;
    std::uint64_t cached_poff    = context::kInvalidByteOffset;

    auto issue_kv_tile = [&](int k0, int stage) {
        const int ks_idx         = (kKStages == 2) ? stage : 0;
        const int vs_idx         = (kVStages == 2) ? stage : 0;
        std::uint8_t* k_fp8_dst  = k_fp8_base + ks_idx * Bc * D;
        std::uint8_t* k_sc_dst   = k_scale_s + ks_idx * Bc * 2;
        std::uint8_t* v_raw_dst  = v_raw_base + vs_idx * Bc * kVRawRowBytes;
        std::uint8_t* v_sc_dst   = v_scale_raw_s + vs_idx * Bc * kVScalePerRow;
        const std::uint32_t lp   = static_cast<std::uint32_t>(k0) >> args.paged.page_shift;
        const std::uint32_t tip = static_cast<std::uint32_t>(k0) & args.paged.page_mask;
        if (lp != cached_lp) {
            cached_lp   = lp;
            const std::uint32_t local_lp =
                (args.paged.cp_size > 1U) ? (lp / args.paged.cp_size) : lp;
            cached_poff = resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, local_lp);
        }
        const std::uint8_t* page_ptr = args.paged.arena_base + cached_poff;
        const std::uint8_t* kp =
            page_ptr + args.paged.k_data_off + (kv_stride + tip) * D;
        const std::uint8_t* ks =
            page_ptr + args.paged.k_scale_off + (kv_stride + tip) * 2;
        const std::uint8_t* vp =
            page_ptr + args.paged.v_data_off + (kv_stride + tip) * kVRawRowBytes;
        const std::uint8_t* vs =
            page_ptr + args.paged.v_scale_off + (kv_stride + tip) * kVScalePerRow;

        // K scales (Bc * 2B -> Bc/8 chunks of 16B) & V scales via async cp_async_zfill<16, quant_kv_load_cache()>!
        for (int chunk = tid; chunk < Bc / 8; chunk += Threads) {
            const int kl         = chunk * 8;
            const int valid_keys = max(0, min(8, eff_end - (k0 + kl)));
            common::cp_async_zfill<16, quant_kv_load_cache()>(k_sc_dst + kl * 2, ks + kl * 2, valid_keys * 2);
            if constexpr (!VIsNvfp4) {
                common::cp_async_zfill<16, quant_kv_load_cache()>(v_sc_dst + kl * 2, vs + kl * 2,
                                                      valid_keys * 2);
            }
        }
        if constexpr (VIsNvfp4) {
            for (int kl = tid; kl < Bc; kl += Threads) {
                const int valid_bytes = (k0 + kl < eff_end) ? 16 : 0;
                common::cp_async_zfill<16, quant_kv_load_cache()>(v_sc_dst + kl * 16, vs + kl * 16,
                                                      valid_bytes);
            }
        }

        // K codes (swizzled) + V codes (linear) via cp_async<16, quant_kv_load_cache()>
        const bool full = (k0 + Bc <= eff_end);
        if (full) {
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
                const int kl     = chunk / (D / 16);
                const int dc     = chunk - kl * (D / 16);
                std::uint8_t* kd = k_fp8_dst + kl * D + ((dc ^ (kl & 7)) << 4);
                common::cp_async<16, quant_kv_load_cache()>(kd, kp + kl * D + dc * 16);
                if constexpr (!VIsNvfp4) {
                    common::cp_async<16, quant_kv_load_cache()>(v_raw_dst + kl * D + dc * 16,
                                                    vp + kl * D + dc * 16);
                }
            }
            if constexpr (VIsNvfp4) {
#pragma unroll 1
                for (int chunk = tid; chunk < Bc * (kVRawRowBytes / 16); chunk += Threads) {
                    const int kl = chunk / (kVRawRowBytes / 16);
                    const int dc = chunk - kl * (kVRawRowBytes / 16);
                    common::cp_async<16, quant_kv_load_cache()>(v_raw_dst + kl * kVRawRowBytes + dc * 16,
                                                    vp + kl * kVRawRowBytes + dc * 16);
                }
            }
        } else {
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
                const int kl     = chunk / (D / 16);
                const int dc     = chunk - kl * (D / 16);
                std::uint8_t* kd = k_fp8_dst + kl * D + ((dc ^ (kl & 7)) << 4);
                const int vb     = (k0 + kl < eff_end) ? 16 : 0;
                common::cp_async_zfill<16, quant_kv_load_cache()>(kd, kp + kl * D + dc * 16, vb);
                if constexpr (!VIsNvfp4) {
                    common::cp_async_zfill<16, quant_kv_load_cache()>(v_raw_dst + kl * D + dc * 16,
                                                          vp + kl * D + dc * 16, vb);
                }
            }
            if constexpr (VIsNvfp4) {
#pragma unroll 1
                for (int chunk = tid; chunk < Bc * (kVRawRowBytes / 16); chunk += Threads) {
                    const int kl = chunk / (kVRawRowBytes / 16);
                    const int dc = chunk - kl * (kVRawRowBytes / 16);
                    const int vb = (k0 + kl < eff_end) ? 16 : 0;
                    common::cp_async_zfill<16, quant_kv_load_cache()>(v_raw_dst + kl * kVRawRowBytes + dc * 16,
                                                          vp + kl * kVRawRowBytes + dc * 16, vb);
                }
            }
        }
        common::cp_commit();
    };

    // Prime tile 0
    auto next_owned_kb = [&](int start_kb) -> int {
        if (args.paged.cp_size <= 1U) { return start_kb; }
        for (int kb = start_kb; kb < key_blocks; ++kb) {
            const std::uint32_t lp =
                static_cast<std::uint32_t>(split_lo + kb * Bc) >> args.paged.page_shift;
            if ((lp % args.paged.cp_size) == args.paged.cp_rank) { return kb; }
        }
        return key_blocks;
    };
    const int first_kb = next_owned_kb(0);
    if (first_kb < key_blocks) {
        issue_kv_tile(split_lo + first_kb * Bc, 0);
        common::cp_wait<0>();
        __syncthreads();
    }

    float acc[PVNtPerWarp][4];
#pragma unroll
    for (int n = 0; n < PVNtPerWarp; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    OnlineSoftmaxRow state0, state1;

    // Main Producer/Consumer loop
    int stage = 0;
    for (int kb = first_kb; kb < key_blocks;) {
        const int next_kb              = next_owned_kb(kb + 1);
        const int k0                   = split_lo + kb * Bc;
        const int cur_k                = (kKStages == 2) ? stage : 0;
        const int cur_v                = (kVStages == 2) ? stage : 0;
        const int nxt                  = stage ^ 1;
        const std::uint8_t* k_fp8_cur  = k_fp8_base + cur_k * Bc * D;
        const std::uint8_t* k_sc_cur   = k_scale_s + cur_k * Bc * 2;
        const std::uint8_t* v_raw_cur  = v_raw_base + cur_v * Bc * kVRawRowBytes;
        const std::uint8_t* v_sc_cur   = v_scale_raw_s + cur_v * Bc * kVScalePerRow;

        // K8V4 2-stage decode: BOTH K and V raw buffers are double-buffered -> fire NEXT DRAM
        // prefetch at the VERY TOP of the loop (100% overlap across QK || V-dequant + PV, 2 barriers)!
        if constexpr (kPipeDecode && VIsNvfp4) {
            if (next_kb < key_blocks) { issue_kv_tile(split_lo + next_kb * Bc, nxt); }
        } else if constexpr (kPipeDecode && !VIsNvfp4) {
            // FP8 2-stage decode: decode V across ALL 8 warps (4 chunks/thread), then free v_raw &
            // fire NEXT DRAM prefetch immediately into (k_fp8[nxt], v_raw) before QK + PV!
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * 32; chunk += Threads) {
                const int kl = chunk >> 5;
                const int c  = chunk & 31;
                const int d  = c * 8;
                const int4 dec =
                    common::fp8_dequant_f16x8(v_raw_cur + kl * D + d, v_sc_cur[2 * kl + (c >> 4)]);
                common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec);
            }
            __syncthreads();
            if (next_kb < key_blocks) { issue_kv_tile(split_lo + next_kb * Bc, nxt); }
        }

        if (warp < RowTiles) {
            if (warp < live_row_tiles) {
            const int row_base = warp * 16;
            __half* p_sw       = p_s + row_base * PStride;
            float score[QKNt][4];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
            }
            const int ar = row_base + a_rowoff;
#pragma unroll
            for (int kk = 0; kk < QKKs; ++kk) {
                unsigned af[4];
                if constexpr (kRegQ) {
                    af[0] = q_reg[kk][0]; af[1] = q_reg[kk][1];
                    af[2] = q_reg[kk][2]; af[3] = q_reg[kk][3];
                } else {
                    const int acol_b = kk * 32 + a_coloff * 2;
                    const int a_sw   = ((acol_b >> 4) ^ (ar & 7)) << 4;
                    common::ldmatrix_x4(af[0], af[1], af[2], af[3],
                                        common::smem_addr(q_s + ar * D + a_sw));
                }
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    const int br     = nt * 8 + b_rin;
                    const int bcol_b = kk * 32 + b_koff * 2;
                    const int b_sw   = ((bcol_b >> 4) ^ (br & 7)) << 4;
                    unsigned bf[2];
                    common::ldmatrix_x2(bf[0], bf[1], common::smem_addr(k_fp8_cur + br * D + b_sw));
                    common::mma_fp8_e4m3_scaled(score[nt][0], score[nt][1], score[nt][2],
                                                score[nt][3], af[0], af[1], af[2], af[3], bf[0],
                                                bf[1], 0x7fu,
                                                k_sc_cur[2 * (nt * 8 + gid) + (kk >> 2)]);
                }
            }

            const int row0 = row_base + gid;
            const int row1 = row0 + 8;
            const int tok0 = tok_base + row0 / GroupSize;
            const int tok1 = tok_base + row1 / GroupSize;
            const int qabs0 = (row0 < live_rows) ? pos[tok0] : -1;
            const int qabs1 = (row1 < live_rows) ? pos[tok1] : -1;
            const int swa_min0 = (PagedSwa && args.mod.sliding_window > 0U)
                                     ? (qabs0 - static_cast<int>(args.mod.sliding_window) + 1)
                                     : 0;
            const int swa_min1 = (PagedSwa && args.mod.sliding_window > 0U)
                                     ? (qabs1 - static_cast<int>(args.mod.sliding_window) + 1)
                                     : 0;

            float bm0 = -CUDART_INF_F;
            float bm1 = -CUDART_INF_F;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0 = nt * 8 + 2 * lid;
                const int key0 = k0 + col0;
                const int key1 = key0 + 1;
                score[nt][0] = (row0 < live_rows && key0 < eff_end && key0 <= qabs0 &&
                                (!PagedSwa || key0 >= swa_min0))
                                   ? (score[nt][0] * q_scale_l2_r0)
                                   : -CUDART_INF_F;
                score[nt][1] = (row0 < live_rows && key1 < eff_end && key1 <= qabs0 &&
                                (!PagedSwa || key1 >= swa_min0))
                                   ? (score[nt][1] * q_scale_l2_r0)
                                   : -CUDART_INF_F;
                score[nt][2] = (row1 < live_rows && key0 < eff_end && key0 <= qabs1 &&
                                (!PagedSwa || key0 >= swa_min1))
                                   ? (score[nt][2] * q_scale_l2_r1)
                                   : -CUDART_INF_F;
                score[nt][3] = (row1 < live_rows && key1 < eff_end && key1 <= qabs1 &&
                                (!PagedSwa || key1 >= swa_min1))
                                   ? (score[nt][3] * q_scale_l2_r1)
                                   : -CUDART_INF_F;
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
            bm0 = common::warp_max<4>(bm0, FullMask);
            bm1 = common::warp_max<4>(bm1, FullMask);

            const float alpha0 = state0.update<true>(bm0, 1.0F);
            const float alpha1 = state1.update<true>(bm1, 1.0F);
            const float nm0    = state0.scaled_maximum;
            const float nm1    = state1.scaled_maximum;

            float bl0 = 0.0F, bl1 = 0.0F;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0 = nt * 8 + 2 * lid;
                const float p00 =
                    score[nt][0] > -CUDART_INF_F ? common::exp2_approx(score[nt][0] - nm0) : 0.0F;
                const float p01 =
                    score[nt][1] > -CUDART_INF_F ? common::exp2_approx(score[nt][1] - nm0) : 0.0F;
                const float p10 =
                    score[nt][2] > -CUDART_INF_F ? common::exp2_approx(score[nt][2] - nm1) : 0.0F;
                const float p11 =
                    score[nt][3] > -CUDART_INF_F ? common::exp2_approx(score[nt][3] - nm1) : 0.0F;
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                // Swizzled P store: xor_64 for Bc=64, xor_32 (r&3)<<3 for Bc=32 (0 bank conflicts, in-bounds!)
                constexpr auto swz_p = [](int r, int c) {
                    return Bc == 64 ? common::swizzle_xor_64(r, c) : (c ^ ((r & 3) << 3));
                };
                *reinterpret_cast<unsigned*>(p_sw + gid * PStride + swz_p(gid, col0)) =
                    common::pack_f16x2(p00, p01);
                *reinterpret_cast<unsigned*>(p_sw + (gid + 8) * PStride + swz_p(gid + 8, col0)) =
                    common::pack_f16x2(p10, p11);
            }
            state0.accumulate(alpha0, bl0);
            state1.accumulate(alpha1, bl1);
            if (lid == 0) {
                alpha_s[row0] = alpha0;
                alpha_s[row1] = alpha1;
            }
            }
        } else if constexpr (!kPipeDecode || VIsNvfp4) {
            // Concurrent V dequantization into swizzled v_f16!
            const int vtid = tid - ProducerThreads;
            if constexpr (VIsNvfp4) {
#pragma unroll 1
                for (int task = vtid; task < Bc * 16; task += VLoaderThreads) {
                    const int kl   = task >> 4;
                    const int grp  = task & 15;
                    const int d    = grp * 16;
                    const auto dec = common::nvfp4_dequant_f16x16(
                        v_raw_cur + kl * kVRawRowBytes + grp * 8, v_sc_cur[kl * 16 + grp]);
                    common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec.lo);
                    common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d + 8), dec.hi);
                }
            } else if constexpr (kSingleFactorFast) {
#pragma unroll 1
                for (int chunk = vtid; chunk < Bc * 32; chunk += VLoaderThreads) {
                    const int kl        = chunk >> 5;
                    const int c         = chunk & 31;
                    const int d         = c * 8;
                    const std::uint8_t sc = v_sc_cur[2 * kl + (c >> 4)];
                    const int4 dec =
                        (sc >= 103u && sc <= 142u)
                            ? common::fp8_dequant_f16x8_scaled(
                                  v_raw_cur + kl * D + d,
                                  __float2half_rn(__uint_as_float(static_cast<unsigned>(sc) << 23)))
                            : common::fp8_dequant_f16x8(v_raw_cur + kl * D + d, sc);
                    common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec);
                }
            } else {
#pragma unroll 1
                for (int chunk = vtid; chunk < Bc * 32; chunk += VLoaderThreads) {
                    const int kl = chunk >> 5;
                    const int c  = chunk & 31;
                    const int d  = c * 8;
                    const int4 dec =
                        common::fp8_dequant_f16x8(v_raw_cur + kl * D + d, v_sc_cur[2 * kl + (c >> 4)]);
                    common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec);
                }
            }
        }

        __syncthreads();

        // Non-pipelined fallback: issue NEXT K/V tile overlapping with D-split PV MMA!
        if constexpr (!kPipeDecode) {
            if (next_kb < key_blocks) { issue_kv_tile(split_lo + next_kb * Bc, 0); }
        }

        if (c_tile < live_row_tiles) {
        // Rescale accumulators
        const float a0 = alpha_s[c_row_base + gid];
        const float a1 = alpha_s[c_row_base + gid + 8];
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            acc[n][0] *= a0;
            acc[n][1] *= a0;
            acc[n][2] *= a1;
            acc[n][3] *= a1;
        }

        // Software-pipelined D-split FP16 PV MMA across ALL Wc warps (0 bank conflicts!)
        const __half* p_warp = p_s + c_row_base * PStride;
        constexpr int PVHalf = PVNtPerWarp / 2;
        unsigned vf[2][4];
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
            unsigned pf[4];
            const int pcol = k * 16 + a_coloff;
            const int sw_pcol = Bc == 64 ? common::swizzle_xor_64(a_rowoff, pcol)
                                         : (pcol ^ ((a_rowoff & 3) << 3));
            common::ldmatrix_x4(pf[0], pf[1], pf[2], pf[3],
                                common::smem_addr(p_warp + a_rowoff * PStride + sw_pcol));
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
        }

        if (next_kb < key_blocks) {
            common::cp_wait<0>();
            __syncthreads();
        }
        stage = nxt;
        kb = next_kb;
    }

    // 5. Epilogue: trigger PDL Merge early, finalize deferred warp_sum<4>, write partials or Direct out!
    if (write_partial) { ninfer::pdl::trigger_dependents(); }

    if (warp < RowTiles) {
        state0.finish();
        state1.finish();
        if (lid == 0) {
            const int r0 = warp * 16 + gid;
            const int r1 = r0 + 8;
            if (r0 < live_rows) {
                if (write_partial) {
                    const int tok = tok_base + r0 / GroupSize;
                    const int qh  = kv_head * GroupSize + (r0 % GroupSize);
                    const std::int64_t prow =
                        (static_cast<std::int64_t>(partial_base + split) * width + tok) * q_heads +
                        qh;
                    args.partials.m[prow] = state0.maximum;
                    args.partials.l[prow] = state0.sum;
                } else {
                    final_l_s[r0] = state0.sum;
                    if (args.mod.lse_out != nullptr) {
                        const int tok = tok_base + r0 / GroupSize;
                        const int qh  = kv_head * GroupSize + (r0 % GroupSize);
                        const std::int64_t roff =
                            (static_cast<std::int64_t>(q_start) + tok) * q_heads + qh;
                        args.mod.lse_out[roff] = natural_lse_from_log2(state0.maximum, state0.sum);
                    }
                }
            }
            if (r1 < live_rows) {
                if (write_partial) {
                    const int tok = tok_base + r1 / GroupSize;
                    const int qh  = kv_head * GroupSize + (r1 % GroupSize);
                    const std::int64_t prow =
                        (static_cast<std::int64_t>(partial_base + split) * width + tok) * q_heads +
                        qh;
                    args.partials.m[prow] = state1.maximum;
                    args.partials.l[prow] = state1.sum;
                } else {
                    final_l_s[r1] = state1.sum;
                    if (args.mod.lse_out != nullptr) {
                        const int tok = tok_base + r1 / GroupSize;
                        const int qh  = kv_head * GroupSize + (r1 % GroupSize);
                        const std::int64_t roff =
                            (static_cast<std::int64_t>(q_start) + tok) * q_heads + qh;
                        args.mod.lse_out[roff] = natural_lse_from_log2(state1.maximum, state1.sum);
                    }
                }
            }
        }
    }

    if (write_partial) {
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            const int d0 = d_base + n * 8 + 2 * lid;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int r = c_row_base + gid + j * 8;
                if (r < live_rows) {
                    const int tok = tok_base + r / GroupSize;
                    const int qh  = kv_head * GroupSize + (r % GroupSize);
                    const std::int64_t prow =
                        (static_cast<std::int64_t>(partial_base + split) * width + tok) * q_heads +
                        qh;
                    *reinterpret_cast<float2*>(args.partials.acc + prow * D + d0) =
                        make_float2(acc[n][2 * j], acc[n][2 * j + 1]);
                }
            }
        }
    } else {
        __syncthreads();
        if constexpr (VIsNvfp4) {
            float* out_smem = reinterpret_cast<float*>(dyn_smem);
#pragma unroll
            for (int n = 0; n < PVNtPerWarp; ++n) {
                const int d0 = d_base + n * 8 + 2 * lid;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r = c_row_base + gid + j * 8;
                    if (r < live_rows) {
                        const float inv = final_l_s[r] > 0.0F ? __frcp_rn(final_l_s[r]) : 0.0F;
                        *reinterpret_cast<float2*>(out_smem + r * D + d0) =
                            make_float2(acc[n][2 * j] * inv, acc[n][2 * j + 1] * inv);
                    }
                }
            }
            __syncthreads();
            for (int r = warp; r < tile_toks * GroupSize; r += Wc) {
                const int tok = tok_base + r / GroupSize;
                const int qh  = kv_head * GroupSize + (r % GroupSize);
                const std::int64_t roff =
                    (static_cast<std::int64_t>(q_start) + tok) * q_heads + qh;
                __nv_bfloat16* dst = args.out + roff * D;
                if (r >= live_rows) {
                    if (args.ragged_short != nullptr) { continue; }
                    common::store_vec(dst + lane * 8, make_uint4(0, 0, 0, 0));
                    if (lane == 0 && args.mod.lse_out != nullptr) {
                        args.mod.lse_out[roff] = -CUDART_INF_F;
                    }
                    continue;
                }
                float vals[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) { vals[i] = out_smem[r * D + lane * 8 + i]; }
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
                common::store_vec(dst + lane * 8, packed);
            }
        } else {
#pragma unroll
            for (int n = 0; n < PVNtPerWarp; ++n) {
                const int d0 = d_base + n * 8 + 2 * lid;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int r = c_row_base + gid + j * 8;
                    if (r < live_rows) {
                        const int tok = tok_base + r / GroupSize;
                        const int qh  = kv_head * GroupSize + (r % GroupSize);
                        const std::int64_t roff =
                            (static_cast<std::int64_t>(q_start) + tok) * q_heads + qh;
                        const float inv = final_l_s[r] > 0.0F ? __frcp_rn(final_l_s[r]) : 0.0F;
                        float v0 = acc[n][2 * j] * inv;
                        float v1 = acc[n][2 * j + 1] * inv;
                        if (args.mod.output_gate != nullptr) {
                            const float2 gf = common::bf16x2_bits_to_float2(
                                *reinterpret_cast<const unsigned*>(args.mod.output_gate +
                                                                   roff * D + d0));
                            v0 *= common::sigmoid(gf.x);
                            v1 *= common::sigmoid(gf.y);
                        }
                        *reinterpret_cast<unsigned*>(args.out + roff * D + d0) =
                            common::pack_bf16x2(v0, v1);
                    }
                }
            }
            if (args.ragged_short == nullptr && live_rows < tile_toks * GroupSize) {
                for (int r = live_rows + warp; r < tile_toks * GroupSize; r += Wc) {
                    const int tok = tok_base + r / GroupSize;
                    const int qh  = kv_head * GroupSize + (r % GroupSize);
                    const std::int64_t roff =
                        (static_cast<std::int64_t>(q_start) + tok) * q_heads + qh;
                    common::store_vec(args.out + roff * D + lane * 8, make_uint4(0, 0, 0, 0));
                    if (lane == 0 && args.mod.lse_out != nullptr) {
                        args.mod.lse_out[roff] = -CUDART_INF_F;
                    }
                }
            }
        }
    }
}

template <int GroupSize, bool VIsNvfp4, int TokenTile, int Warps, int Bc, int MinBlocks>
void invoke_mxfp8_grouped_sched(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    constexpr int D              = 256;
    constexpr int RowTiles       = (TokenTile * GroupSize + 15) / 16;
    constexpr bool kPipeDecode   = (TokenTile == 1 && RowTiles == 1 && Bc == 32);
    constexpr int kKStages       = kPipeDecode ? 2 : 1;
    constexpr int kVStages       = (kPipeDecode && VIsNvfp4) ? 2 : 1;
    constexpr int kVRawRowBytes  = VIsNvfp4 ? 128 : 256;
    constexpr int kMinDirectSmem = VIsNvfp4 ? (RowTiles * 16 * D * 4) : 0;
    constexpr int kArenaBytes    = Bc * (kKStages * D + kVStages * kVRawRowBytes + D * 2);
    constexpr int kDynSmem       = kArenaBytes > kMinDirectSmem ? kArenaBytes : kMinDirectSmem;

    const int q_tiles    = common::div_up(args.width, TokenTile);
    const int workers    = args.split.uses_partials ? args.split.pool_splits : args.batch;
    const bool inline_ap = (args.k_in != nullptr) && (q_tiles == 1) && (args.ragged_short == nullptr);
    const bool need_sep  = (args.k_in != nullptr) && !inline_ap;
    const bool swa       = (args.paged.swa_blocks > 0U || args.mod.sliding_window > 0U);

    if (need_sep) { launch_causal_append_batched(args, stream); }

    const dim3 grid(static_cast<unsigned>(args.geom.kv_heads), static_cast<unsigned>(q_tiles),
                    static_cast<unsigned>(workers));
    const dim3 block(static_cast<unsigned>(Warps * 32), 1U, 1U);

    auto launch_one = [&]<bool FusedAppend, bool PagedSwa>() {
        constexpr auto fn = &mxfp8_grouped_mma_kernel<GroupSize, VIsNvfp4, TokenTile, Warps, Bc, MinBlocks,
                                             FusedAppend, PagedSwa>;
        if constexpr (kDynSmem > 16 * 1024) {
            common::prepare_shared<kDynSmem, fn, true>(args.device_id);
        }
        if (need_sep) {
            const ninfer::pdl::LaunchConfig cfg{
                .grid               = grid,
                .block              = block,
                .dynamic_smem_bytes = static_cast<std::size_t>(kDynSmem),
                .stream             = stream,
            };
            CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, fn, args));
        } else {
            fn<<<grid, block, static_cast<std::size_t>(kDynSmem), stream>>>(args);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    if (inline_ap) {
        if (swa) { launch_one.template operator()<true, true>(); }
        else { launch_one.template operator()<true, false>(); }
    } else {
        if (swa) { launch_one.template operator()<false, true>(); }
        else { launch_one.template operator()<false, false>(); }
    }

    if (args.split.uses_partials) {
        launch_causal_stateless_merge(args, /*log2_max=*/true, stream);
    }
}

template <int GroupSize, bool VIsNvfp4>
void launch_mxfp8_grouped_for_g(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int w = args.width;
    if (w == 1) {
        invoke_mxfp8_grouped_sched<GroupSize, VIsNvfp4, 1, 8, 32, 2>(args, stream);
        return;
    }
    if constexpr (GroupSize == 6) {
        if (w <= 2) {
            invoke_mxfp8_grouped_sched<6, VIsNvfp4, 2, 8, 64, 1>(args, stream);
        } else if (w <= 5) {
            invoke_mxfp8_grouped_sched<6, VIsNvfp4, 5, 8, 64, 1>(args, stream);
        } else {
            invoke_mxfp8_grouped_sched<6, VIsNvfp4, 8, 12, 64, 1>(args, stream);
        }
    } else if constexpr (GroupSize == 8) {
        if (w <= 2) {
            invoke_mxfp8_grouped_sched<8, VIsNvfp4, 2, 8, 64, 1>(args, stream);
        } else if (w <= 4) {
            invoke_mxfp8_grouped_sched<8, VIsNvfp4, 4, 8, 64, 1>(args, stream);
        } else if (w <= 6) {
            invoke_mxfp8_grouped_sched<8, VIsNvfp4, 6, 12, 64, 1>(args, stream);
        } else {
            invoke_mxfp8_grouped_sched<8, VIsNvfp4, 8, 16, 64, 1>(args, stream);
        }
    } else { // GroupSize == 4
        if (w <= 4) {
            invoke_mxfp8_grouped_sched<4, VIsNvfp4, 4, 8, 64, 1>(args, stream);
        } else {
            invoke_mxfp8_grouped_sched<4, VIsNvfp4, 8, 8, 64, 1>(args, stream);
        }
    }
}

} // namespace ninfer::ops::sm12x_attn
