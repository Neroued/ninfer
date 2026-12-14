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

__device__ __forceinline__ int int8_seq_valid(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].seq_len; }
    if (args.valid == nullptr) { return args.width; }
    const int v = args.valid[b];
    return v < 0 ? 0 : (v > args.width ? args.width : v);
}

__device__ __forceinline__ int int8_seq_q_start(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].q_start; }
    return b * args.width;
}

__device__ __forceinline__ int int8_seq_k_begin_aligned(const CausalBatchedLaunchArgs& args,
                                                        int first_pos) {
    if (args.mod.sliding_window == 0U) { return 0; }
    const int kmin = first_pos - static_cast<int>(args.mod.sliding_window) + 1;
    if (kmin <= 0) { return 0; }
    return kmin & ~(args.split.key_tile - 1);
}

__device__ __forceinline__ int int8_seq_visible_tiles(const CausalBatchedLaunchArgs& args, int b) {
    const int live = int8_seq_valid(args, b);
    if (live <= 0) { return 0; }
    const std::int32_t* pos = args.pos + static_cast<std::int64_t>(int8_seq_q_start(args, b));
    const int first_pos     = pos[0];
    const int window        = pos[live - 1] + 1;
    const int k_base        = int8_seq_k_begin_aligned(args, first_pos);
    return window > k_base ? common::div_up(window - k_base, args.split.key_tile) : 0;
}

template <int GroupSize, int TokenTile, int Warps, int Bc, int MinBlocks, bool FusedAppend,
          bool PagedSwa>
__global__ __launch_bounds__(Warps * 32, MinBlocks) void int8_grouped_mma_kernel(
    const __grid_constant__ CausalBatchedLaunchArgs args) {
    constexpr int D               = 256;
    constexpr int Groups          = 4; // 64 elems per group
    constexpr int GroupKc         = 2; // 64 / 32
    constexpr int Wc              = Warps;
    constexpr int Threads         = Wc * 32;
    constexpr int RowCount        = TokenTile * GroupSize;
    constexpr int RowTiles        = (RowCount + 15) / 16;
    constexpr int Br              = RowTiles * 16;
    constexpr int QKNt            = Bc / 8;
    constexpr int PVKs            = Bc / 16;
    constexpr int PVSlices        = Wc / RowTiles;
    constexpr int PVNtTotal       = D / 8; // 32
    constexpr int PVNtPerWarp     = PVNtTotal / PVSlices;
    constexpr int ProducerThreads = RowTiles * 32;
    constexpr int VLoaderThreads  = Threads - ProducerThreads;
    constexpr int PStride         = Bc;
    constexpr bool kPipeDecode    = (TokenTile == 1 && RowTiles == 1 && Bc == 32);
    constexpr int kKStages        = kPipeDecode ? 2 : 1;
    constexpr unsigned FullMask   = 0xffffffffU;

    static_assert(Wc % RowTiles == 0);
    static_assert(PVNtTotal % PVSlices == 0);
    static_assert(PVNtPerWarp % 2 == 0);
    static_assert(VLoaderThreads > 0);
    static_assert(Bc == 32 || Bc == 64);

    // Dynamic SMEM:
    //   kPipeDecode (40 KiB dyn + 7.2 KiB static = 47.2 KiB <= 49 KiB -> 2 blocks/SM, 0 extra regs!):
    //     2*k_i8 (16K) + v_i8 (8K) + v_f16 (16K)
    extern __shared__ std::uint8_t dyn_smem[];
    std::int8_t* k_i8_base = reinterpret_cast<std::int8_t*>(dyn_smem);
    std::int8_t* v_i8      = k_i8_base + kKStages * Bc * D;
    __half* v_f16          = reinterpret_cast<__half*>(v_i8 + Bc * D);

    __shared__ alignas(16) std::int8_t q_i8[Br * D];
    __shared__ alignas(16) __half p_s[Br * PStride];
    __shared__ alignas(16) __half k_scale_s[kKStages * Bc * Groups];
    __shared__ alignas(16) __half v_scale_s[Bc * Groups];
    __shared__ float q_scale_s[Br * Groups];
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

    // 1. Resolve (batch, split, num_splits, partial_base, total_tiles)
    int b = -1, split = 0, num_splits = 0, partial_base = 0, total_tiles = 0;
    if (batch_sz == 1 && args.split.uses_partials) {
        b           = 0;
        total_tiles = int8_seq_visible_tiles(args, 0);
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
                args.split, batch_sz, [&](int bi) { return int8_seq_visible_tiles(args, bi); });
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
        total_tiles  = (b < batch_sz) ? int8_seq_visible_tiles(args, b) : 0;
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
    const int live           = int8_seq_valid(args, b);
    const int tile_toks      = min(TokenTile, max(0, width - tok_base));
    const int live_tile_toks = min(TokenTile, max(0, live - tok_base));
    const int live_rows      = live_tile_toks * GroupSize;
    const int live_row_tiles = (live_rows + 15) >> 4;
    const int q_start        = int8_seq_q_start(args, b);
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
    const int k_base    = int8_seq_k_begin_aligned(args, first_pos);

    const int base_t     = total_tiles / num_splits;
    const int rem_t      = total_tiles - base_t * num_splits;
    const int tile_begin = split * base_t + min(split, rem_t);
    const int tile_end   = tile_begin + base_t + (split < rem_t ? 1 : 0);
    const int split_lo   = k_base + tile_begin * Bc;
    const int split_hi   = min(window, k_base + tile_end * Bc);

    // 2. Inline fused KV append (q_tiles == 1, guarded by split_hi > first_pos)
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
                                            context::KvQuantFormat::Int8Group64F16, false,
                                            args.mod.hadamard_k, D, kv_head, tip,
                                            args.paged.block_tokens, lane);
                        kv_write_plane_warp(args.v_in + in_off, page_ptr, args.paged.v_data_off,
                                            args.paged.v_scale_off,
                                            context::KvQuantFormat::Int8Group64F16, false,
                                            args.mod.hadamard_v, D, kv_head, tip,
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

    // 3. Load + Hadamard (if enabled) + 4-group INT8 quantize Q rows into swizzled q_i8!
    //    Contiguous lane*8 layout: lanes [8*g .. 8*g+7] own ALL 64 elements of group g!
    for (int i = tid; i < Br * (D / 16); i += Threads) {
        common::store_vec(q_i8 + i * 16, make_int4(0, 0, 0, 0));
    }
    for (int i = tid; i < Br * Groups; i += Threads) { q_scale_s[i] = 0.0F; }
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
        // 8-lane sub-warp max reduction (each 8 lanes = 64 dims = 1 INT8 group!)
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
    float q_sc0[Groups], q_sc1[Groups];
    if (warp < RowTiles) {
        const int r0 = warp * 16 + gid;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            q_sc0[g] = (r0 < live_rows ? q_scale_s[r0 * Groups + g] : 0.0F) * scale_l2;
            q_sc1[g] = (r0 + 8 < live_rows ? q_scale_s[(r0 + 8) * Groups + g] : 0.0F) * scale_l2;
        }
    }

    const int c_tile     = warp % RowTiles;
    const int c_slice    = warp / RowTiles;
    const int c_row_base = c_tile * 16;
    const int d_base     = c_slice * PVNtPerWarp * 8;
    const unsigned v_base = common::smem_addr(v_f16) + (((lane >> 3) & 1) * 8 + (lane & 7)) * D * 2;
    const unsigned v_as   = (lane >> 4) << 4;
    const unsigned v_r    = (lane & 7) << 4;

    const int key_blocks         = common::div_up(eff_end - split_lo, Bc);
    const std::uint32_t blk_toks = args.paged.block_tokens;
    const std::size_t kv_stride  = static_cast<std::size_t>(kv_head) * blk_toks;
    std::uint32_t cached_lp      = 0xffffffffU;
    std::uint64_t cached_poff    = context::kInvalidByteOffset;

    auto issue_kv_tile = [&](int k0, int stage) {
        const int ks_idx       = (kKStages == 2) ? stage : 0;
        std::int8_t* k_i8_dst  = k_i8_base + ks_idx * Bc * D;
        __half* k_sc_dst       = k_scale_s + ks_idx * Bc * Groups;
        const std::uint32_t lp = static_cast<std::uint32_t>(k0) >> args.paged.page_shift;
        const std::uint32_t tip = static_cast<std::uint32_t>(k0) & args.paged.page_mask;
        if (lp != cached_lp) {
            cached_lp   = lp;
            const std::uint32_t local_lp =
                (args.paged.cp_size > 1U) ? (lp / args.paged.cp_size) : lp;
            cached_poff = resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, local_lp);
        }
        const std::uint8_t* page_ptr = args.paged.arena_base + cached_poff;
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

        // Async scales (8B per key -> Bc/2 chunks of 16B = 2 keys per cp_async_zfill<16>!)
        for (int chunk = tid; chunk < Bc / 2; chunk += Threads) {
            const int kl         = chunk * 2;
            const int valid_keys = max(0, min(2, eff_end - (k0 + kl)));
            common::cp_async_zfill<16, quant_kv_load_cache()>(k_sc_dst + kl * Groups, ks + kl * Groups,
                                                  valid_keys * 8);
            common::cp_async_zfill<16, quant_kv_load_cache()>(v_scale_s + kl * Groups, vs + kl * Groups,
                                                  valid_keys * 8);
        }
        const bool full = (k0 + Bc <= eff_end);
        if (full) {
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
                const int kl     = chunk / (D / 16);
                const int dc     = chunk - kl * (D / 16);
                std::int8_t* kd  = k_i8_dst + kl * D + ((dc ^ (kl & 7)) << 4);
                common::cp_async<16, quant_kv_load_cache()>(kd, kp + kl * D + dc * 16);
                common::cp_async<16, quant_kv_load_cache()>(v_i8 + kl * D + dc * 16, vp + kl * D + dc * 16);
            }
        } else {
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
                const int kl    = chunk / (D / 16);
                const int dc    = chunk - kl * (D / 16);
                std::int8_t* kd = k_i8_dst + kl * D + ((dc ^ (kl & 7)) << 4);
                const int vb    = (k0 + kl < eff_end) ? 16 : 0;
                common::cp_async_zfill<16, quant_kv_load_cache()>(kd, kp + kl * D + dc * 16, vb);
                common::cp_async_zfill<16, quant_kv_load_cache()>(v_i8 + kl * D + dc * 16,
                                                      vp + kl * D + dc * 16, vb);
            }
        }
        common::cp_commit();
    };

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

    int stage = 0;
    for (int kb = first_kb; kb < key_blocks;) {
        const int next_kb            = next_owned_kb(kb + 1);
        const int k0                 = split_lo + kb * Bc;
        const int cur_k              = (kKStages == 2) ? stage : 0;
        const int nxt                = stage ^ 1;
        const std::int8_t* k_i8_cur  = k_i8_base + cur_k * Bc * D;
        const __half* k_sc_cur       = k_scale_s + cur_k * Bc * Groups;

        if constexpr (kPipeDecode) {
            // Decode V across ALL 8 warps (4 chunks/thread), freeing v_i8 & firing NEXT DRAM
            // prefetch immediately into (k_i8[nxt], v_i8) before QK + PV!
#pragma unroll 1
            for (int chunk = tid; chunk < Bc * 32; chunk += Threads) {
                const int kl   = chunk >> 5;
                const int c    = chunk & 31;
                const int d    = c * 8;
                const int4 dec = common::int8_dequant_f16x8(v_i8 + kl * D + d,
                                                            v_scale_s[kl * Groups + (c >> 3)]);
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
            for (int g = 0; g < Groups; ++g) {
                const float qs0 = q_sc0[g];
                const float qs1 = q_sc1[g];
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
                        common::ldmatrix_x2(bf[0], bf[1], common::smem_addr(k_i8_cur + br * D + b_sw));
                        common::mma_s8(c0, c1, c2, c3, af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                                       bf[0], bf[1]);
                    }
                    const int col0  = nt * 8 + 2 * lid;
                    const float ks0 = __half2float(k_sc_cur[col0 * Groups + g]);
                    const float ks1 = __half2float(k_sc_cur[(col0 + 1) * Groups + g]);
                    score[nt][0] = __fmaf_rn(static_cast<float>(c0), qs0 * ks0, score[nt][0]);
                    score[nt][1] = __fmaf_rn(static_cast<float>(c1), qs0 * ks1, score[nt][1]);
                    score[nt][2] = __fmaf_rn(static_cast<float>(c2), qs1 * ks0, score[nt][2]);
                    score[nt][3] = __fmaf_rn(static_cast<float>(c3), qs1 * ks1, score[nt][3]);
                }
            }

            const int row0  = row_base + gid;
            const int row1  = row0 + 8;
            const int tok0  = tok_base + row0 / GroupSize;
            const int tok1  = tok_base + row1 / GroupSize;
            const int qabs0 = (row0 < live_rows) ? pos[tok0] : -1;
            const int qabs1 = (row1 < live_rows) ? pos[tok1] : -1;
            const int swa_min0 = (PagedSwa && args.mod.sliding_window > 0U)
                                     ? (qabs0 - static_cast<int>(args.mod.sliding_window) + 1)
                                     : 0;
            const int swa_min1 = (PagedSwa && args.mod.sliding_window > 0U)
                                     ? (qabs1 - static_cast<int>(args.mod.sliding_window) + 1)
                                     : 0;

            float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int col0 = nt * 8 + 2 * lid;
                const int key0 = k0 + col0;
                const int key1 = key0 + 1;
                score[nt][0] = (row0 < live_rows && key0 < eff_end && key0 <= qabs0 &&
                                (!PagedSwa || key0 >= swa_min0))
                                   ? score[nt][0]
                                   : -CUDART_INF_F;
                score[nt][1] = (row0 < live_rows && key1 < eff_end && key1 <= qabs0 &&
                                (!PagedSwa || key1 >= swa_min0))
                                   ? score[nt][1]
                                   : -CUDART_INF_F;
                score[nt][2] = (row1 < live_rows && key0 < eff_end && key0 <= qabs1 &&
                                (!PagedSwa || key0 >= swa_min1))
                                   ? score[nt][2]
                                   : -CUDART_INF_F;
                score[nt][3] = (row1 < live_rows && key1 < eff_end && key1 <= qabs1 &&
                                (!PagedSwa || key1 >= swa_min1))
                                   ? score[nt][3]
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
            constexpr auto swz_p = [](int r, int c) {
                return Bc == 64 ? common::swizzle_xor_64(r, c) : (c ^ ((r & 3) << 3));
            };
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
        } else if constexpr (!kPipeDecode) {
            // Concurrent V INT8 -> swizzled FP16 dequantization!
            const int vtid = tid - ProducerThreads;
#pragma unroll 1
            for (int chunk = vtid; chunk < Bc * 32; chunk += VLoaderThreads) {
                const int kl   = chunk >> 5;
                const int c    = chunk & 31;
                const int d    = c * 8;
                const int4 dec = common::int8_dequant_f16x8(v_i8 + kl * D + d,
                                                            v_scale_s[kl * Groups + (c >> 3)]);
                common::store_vec(v_f16 + kl * D + common::swizzle_xor_64(kl, d), dec);
            }
        }

        __syncthreads();

        // Non-pipelined fallback: issue NEXT K/V tile overlapping with D-split PV MMA!
        if constexpr (!kPipeDecode) {
            if (next_kb < key_blocks) { issue_kv_tile(split_lo + next_kb * Bc, 0); }
        }

        if (c_tile < live_row_tiles) {
        const float a0 = alpha_s[c_row_base + gid];
        const float a1 = alpha_s[c_row_base + gid + 8];
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            acc[n][0] *= a0; acc[n][1] *= a0;
            acc[n][2] *= a1; acc[n][3] *= a1;
        }

        const __half* p_warp = p_s + c_row_base * PStride;
        constexpr int PVHalf = PVNtPerWarp / 2;
        unsigned vf[2][4];
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
            unsigned pf[4];
            const int pcol    = k * 16 + a_coloff;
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

    // 5. Epilogue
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
                            *reinterpret_cast<const unsigned*>(args.mod.output_gate + roff * D +
                                                               d0));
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

template <int GroupSize, int TokenTile, int Warps, int Bc, int MinBlocks>
void invoke_int8_grouped_sched(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    constexpr int RowTiles     = (TokenTile * GroupSize + 15) / 16;
    constexpr bool kPipeDecode = (TokenTile == 1 && RowTiles == 1 && Bc == 32);
    constexpr int kDynSmem     = (kPipeDecode ? 5 : 4) * Bc * 256;
    const int q_tiles      = common::div_up(args.width, TokenTile);
    const int workers      = args.split.uses_partials ? args.split.pool_splits : args.batch;
    const bool inline_ap   = (args.k_in != nullptr) && (q_tiles == 1) && (args.ragged_short == nullptr);
    const bool need_sep    = (args.k_in != nullptr) && !inline_ap;
    const bool swa         = (args.paged.swa_blocks > 0U || args.mod.sliding_window > 0U);

    if (need_sep) { launch_causal_append_batched(args, stream); }

    const dim3 grid(static_cast<unsigned>(args.geom.kv_heads), static_cast<unsigned>(q_tiles),
                    static_cast<unsigned>(workers));
    const dim3 block(static_cast<unsigned>(Warps * 32), 1U, 1U);

    auto launch_one = [&]<bool FusedAppend, bool PagedSwa>() {
        constexpr auto fn = &int8_grouped_mma_kernel<GroupSize, TokenTile, Warps, Bc, MinBlocks, FusedAppend,
                                            PagedSwa>;
        if constexpr (kDynSmem > 16 * 1024) {
            common::prepare_shared<kDynSmem, fn, true>(args.device_id);
        }
        if (need_sep) {
            const ninfer::pdl::LaunchConfig cfg{grid, block, static_cast<std::size_t>(kDynSmem),
                                                stream};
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

template <int GroupSize>
void launch_int8_grouped_for_g(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int w = args.width;
    if (w == 1) {
        invoke_int8_grouped_sched<GroupSize, 1, 8, 32, 2>(args, stream);
        return;
    }
    if constexpr (GroupSize == 6) {
        if (w <= 2) {
            invoke_int8_grouped_sched<6, 2, 8, 32, 2>(args, stream);
        } else if (w <= 5) {
            invoke_int8_grouped_sched<6, 5, 8, 32, 2>(args, stream);
        } else {
            invoke_int8_grouped_sched<6, 8, 12, 32, 1>(args, stream);
        }
    } else if constexpr (GroupSize == 8) {
        if (w <= 2) {
            invoke_int8_grouped_sched<8, 2, 8, 32, 2>(args, stream);
        } else if (w <= 4) {
            invoke_int8_grouped_sched<8, 4, 8, 32, 2>(args, stream);
        } else if (w <= 6) {
            invoke_int8_grouped_sched<8, 6, 12, 64, 1>(args, stream);
        } else {
            invoke_int8_grouped_sched<8, 8, 8, 64, 1>(args, stream);
        }
    } else { // GroupSize == 4
        if (w <= 4) {
            invoke_int8_grouped_sched<4, 4, 8, 32, 2>(args, stream);
        } else {
            invoke_int8_grouped_sched<4, 8, 8, 32, 2>(args, stream);
        }
    }
}

} // namespace ninfer::ops::sm12x_attn
