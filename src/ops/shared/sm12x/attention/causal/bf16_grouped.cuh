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
#include "shared/sm12x/attention/core/split_pool_dev.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninfer::ops::sm12x_attn {

template <int QueryRows, int KeyRows = 32, int KVWarps = 1, int MinBlocks = 2, int FixedWidth = 0>
struct Bf16GroupedSchedule {
    static constexpr int kQueryRows          = QueryRows;
    static constexpr int kKeyRows            = KeyRows;
    static constexpr int kWarpsQ             = QueryRows / 16;
    static constexpr int kWarpsKV            = KVWarps;
    static constexpr int kWarps              = kWarpsQ * kWarpsKV;
    static constexpr int kThreads            = kWarps * 32;
    static constexpr int kLaunchBoundThreads = kThreads < 128 ? 128 : kThreads;
    static constexpr int kMinBlocks          = MinBlocks;
    static constexpr int kFixedWidth         = FixedWidth;
};

template <int D, class S>
struct alignas(16) Bf16GroupedStorage {
    static constexpr int kStateRows          = S::kWarpsKV > 1 ? S::kWarpsKV * S::kQueryRows : 1;
    static constexpr int kSharedQueryColumns = (S::kFixedWidth || S::kQueryRows == 16) ? 0 : D / 2;
    static constexpr int kPageWindow         = 32;

    union {
        std::uint16_t qkv[2 * S::kKeyRows * D + S::kQueryRows * kSharedQueryColumns];
        float reduction[S::kWarpsKV > 1 ? kStateRows * D : 1];
    };

    std::uint32_t page_offsets_256[kPageWindow];
    float maximum[kStateRows];
    float sum[kStateRows];
    int slice_info[5]; // warp-0 split pool broadcast (read before Q load)
    // {0:batch, 1:local_split, 2:num_splits, 3:partial_base, 4:live, 5:q_start, 6:table_row,
    //  7:total_end_pages} (written once by tid==0 before Q-load __syncthreads)
    int meta[8];
};

__device__ __forceinline__ int bf16_seq_valid(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].seq_len; }
    return args.valid != nullptr ? args.valid[b] : args.width;
}

__device__ __forceinline__ int bf16_seq_q_start(const CausalBatchedLaunchArgs& args, int b) {
    if (args.ragged_short != nullptr) { return args.ragged_short[b].q_start; }
    return b * args.width;
}

__device__ __forceinline__ int bf16_seq_k_begin_aligned(const CausalBatchedLaunchArgs& args,
                                                        int first_pos) {
    if (args.mod.sliding_window == 0U ||
        first_pos + 1 <= static_cast<int>(args.mod.sliding_window)) {
        return 0;
    }
    const int k_begin = first_pos + 1 - static_cast<int>(args.mod.sliding_window);
    return k_begin & ~(args.split.key_tile - 1);
}

__device__ __forceinline__ int bf16_seq_visible_tiles(const CausalBatchedLaunchArgs& args, int b) {
    const int v = bf16_seq_valid(args, b);
    if (v <= 0) { return 0; }
    const std::int32_t* p = args.pos + static_cast<std::int64_t>(bf16_seq_q_start(args, b));
    const int p_first     = p[0];
    const int p_last      = p[v - 1];
    if (p_first < 0 || p_last < 0) { return 0; }
    const int k_begin = bf16_seq_k_begin_aligned(args, p_first);
    const int vis     = max(0, (p_last + 1) - k_begin);
    return (vis + args.split.key_tile - 1) / args.split.key_tile;
}

template <int D, int GroupSize, bool VIsF16, class S, bool FusedAppend, bool PagedSwa>
__launch_bounds__(S::kLaunchBoundThreads, S::kMinBlocks) __global__
    void bf16_grouped_mma_kernel(const __grid_constant__ CausalBatchedLaunchArgs args) {
    constexpr int M          = S::kQueryRows;
    constexpr int N          = S::kKeyRows;
    constexpr int NK         = N / S::kWarpsKV;
    constexpr int QKNt       = NK / 8;
    constexpr int QKKs       = D / 16;
    constexpr int PVNt       = D / 8;
    constexpr int PVKs       = NK / 16;
    constexpr int kRegQCols  = (S::kFixedWidth || M == 16) ? D : D / 2;
    constexpr int kSmemQCols = (S::kFixedWidth || M == 16) ? 0 : D / 2;
    using Storage            = Bf16GroupedStorage<D, S>;
    using ValueT             = std::conditional_t<VIsF16, __half, __nv_bfloat16>;

    Storage* storage = nullptr;
    if constexpr (sizeof(Storage) <= 48 * 1024) {
        __shared__ Storage fixed;
        storage = &fixed;
    } else {
        extern __shared__ __align__(16) unsigned char dynamic[];
        storage = reinterpret_cast<Storage*>(dynamic);
    }

    const int tid       = static_cast<int>(threadIdx.x);
    const int lane      = tid & 31;
    const int warp      = tid >> 5;
    const int warp_q    = warp % S::kWarpsQ;
    const int warp_kv   = warp / S::kWarpsQ;
    const int kv_head   = static_cast<int>(blockIdx.x);
    const int worker_id = static_cast<int>(blockIdx.y);
    const int q_tile    = S::kFixedWidth ? 0 : static_cast<int>(blockIdx.z);
    const int row_begin = q_tile * M;
    const int batch_sz  = args.ragged_short != nullptr ? args.ragged_hdr[0] : args.batch;
    if (batch_sz <= 0) {
        if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    // 1. Stateless warp-level split assignment (kept in SMEM storage->meta to save ~15 live regs!)
    int b = 0, split = 0, num_splits = 1, partial_base = 0, total_tiles = 0;
    if (batch_sz == 1 && args.split.uses_partials) {
        b           = 0;
        total_tiles = bf16_seq_visible_tiles(args, 0);
        if (total_tiles > 0) {
            const int by_t = total_tiles / args.split.min_tiles_per_split;
            int c          = by_t < 1 ? 1 : by_t;
            if (c > args.split.max_splits_per_seq) { c = args.split.max_splits_per_seq; }
            num_splits = c < args.split.pool_splits ? c : args.split.pool_splits;
            if (num_splits < 1) { num_splits = 1; }
        } else {
            num_splits = 0;
        }
        split        = worker_id;
        partial_base = 0;
    } else if (batch_sz <= kMaxDynamicPoolBatch && args.split.uses_partials) {
        if (warp == 0) {
            const auto pool = compute_warp_split_pool(
                args.split, batch_sz, [&](int bi) { return bf16_seq_visible_tiles(args, bi); });
            const auto sl = pool.worker(worker_id);
            if (lane == 0) {
                storage->slice_info[0] = sl.batch;
                storage->slice_info[1] = sl.local_split;
                storage->slice_info[2] = sl.num_splits;
                storage->slice_info[3] = sl.partial_base;
                storage->slice_info[4] = sl.tiles;
            }
        }
        __syncthreads();
        b            = storage->slice_info[0];
        split        = storage->slice_info[1];
        num_splits   = storage->slice_info[2];
        partial_base = storage->slice_info[3];
        total_tiles  = storage->slice_info[4];
    } else if (args.split_plan != nullptr) {
        const auto sl = args.split_plan->worker(args.batch, worker_id);
        b             = sl.batch;
        split         = sl.local_split;
        num_splits    = sl.num_splits;
        partial_base  = sl.partial_base;
        total_tiles   = sl.tiles;
    } else {
        b            = worker_id;
        split        = 0;
        total_tiles  = (b < batch_sz) ? bf16_seq_visible_tiles(args, b) : 0;
        num_splits   = total_tiles > 0 ? 1 : 0;
        partial_base = b;
    }

    auto write_zero_rows = [&](bool is_partial, int width_v, int q_start_v) {
        const int packed_rows = width_v * GroupSize;
        const int q_heads     = args.geom.query_heads;
        for (int i = tid; i < M * (D / 2); i += S::kThreads) {
            const int row = row_begin + i / (D / 2);
            const int dc  = (i % (D / 2)) * 2;
            if (row < packed_rows) {
                const int tok = row / GroupSize;
                const int qh  = kv_head * GroupSize + (row - tok * GroupSize);
                if (is_partial) {
                    const std::int64_t prow =
                        (static_cast<std::int64_t>(partial_base + split) * width_v + tok) *
                            q_heads +
                        qh;
                    *reinterpret_cast<float2*>(args.partials.acc + prow * D + dc) =
                        make_float2(0.0F, 0.0F);
                    if (dc == 0) {
                        args.partials.m[prow] = -CUDART_INF_F;
                        args.partials.l[prow] = 0.0F;
                    }
                } else {
                    const std::int64_t row_off =
                        (static_cast<std::int64_t>(q_start_v) + tok) * q_heads + qh;
                    *reinterpret_cast<unsigned*>(args.out + row_off * D + dc) = 0U;
                    if (dc == 0 && args.mod.lse_out != nullptr) {
                        args.mod.lse_out[row_off] = -CUDART_INF_F;
                    }
                }
            }
        }
    };

    // Handle inactive CTA or completely empty (valid == 0) sequence
    if (b < 0 || b >= batch_sz || num_splits <= 0 || split >= num_splits) {
        if (args.ragged_short == nullptr && b >= 0 && b < batch_sz && num_splits == 0 && split == 0) {
            write_zero_rows(false, S::kFixedWidth ? 1 : args.width, bf16_seq_q_start(args, b));
        }
        return;
    }

    const int live      = bf16_seq_valid(args, b);
    const int q_start   = bf16_seq_q_start(args, b);
    const int table_row = args.ragged_short != nullptr
                              ? args.ragged_short[b].tbl_row
                              : (args.tbl_rows != nullptr ? args.tbl_rows[b] : b);
    const int width_v   = S::kFixedWidth ? 1 : args.width;

    if (row_begin >= live * GroupSize) {
        if (num_splits == 1 && args.ragged_short == nullptr) {
            write_zero_rows(false, width_v, q_start);
        }
        if (num_splits > 1) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const std::int32_t* pos = args.pos + static_cast<std::int64_t>(q_start);
    const int first_pos     = pos[0];
    const int window        = pos[live - 1] + 1;
    const int k_base        = bf16_seq_k_begin_aligned(args, first_pos);

    const int base_t     = total_tiles / num_splits;
    const int rem_t      = total_tiles - base_t * num_splits;
    const int tile_begin = split * base_t + min(split, rem_t);
    const int tile_end   = tile_begin + base_t + (split < rem_t ? 1 : 0);
    const int start      = k_base + tile_begin * N;
    const int stop       = min(window, k_base + tile_end * N);

    // 2. Inline fused KV append (q_tile == 0 owns cache writes in [start, stop))
    if constexpr (FusedAppend) {
        if (q_tile == 0 && stop > first_pos) {
            const int kv_heads = args.geom.kv_heads;
            if constexpr (S::kFixedWidth == 1) {
                if (first_pos >= start && first_pos < stop && tid < (D / 8)) {
                    const int d = tid * 8;
                    const std::uint32_t lp =
                        static_cast<std::uint32_t>(first_pos) >> args.paged.page_shift;
                    const std::uint32_t tip =
                        static_cast<std::uint32_t>(first_pos) & args.paged.page_mask;
                    const std::uint64_t poff =
                        resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, lp);
                    if (poff != context::kInvalidByteOffset) {
                        const std::int64_t src_off =
                            (static_cast<std::int64_t>(q_start) * kv_heads + kv_head) * D + d;
                        const std::size_t slot_row =
                            static_cast<std::size_t>(kv_head) * args.paged.block_tokens + tip;
                        std::uint8_t* page_ptr = args.paged.arena_base + poff;
                        auto* k_dst = reinterpret_cast<__nv_bfloat16*>(
                                          page_ptr + args.paged.k_data_off) +
                                      slot_row * D + d;
                        auto* v_dst = reinterpret_cast<ValueT*>(
                                          page_ptr + args.paged.v_data_off) +
                                      slot_row * D + d;
                        common::store_vec(k_dst, common::load_vec<int4>(args.k_in + src_off));
                        if constexpr (VIsF16) {
                            common::store_vec(
                                v_dst, common::bf16x8_bits_to_f16x8_bits(
                                           common::load_vec<int4>(args.v_in + src_off)));
                        } else {
                            common::store_vec(v_dst, common::load_vec<int4>(args.v_in + src_off));
                        }
                    }
                }
            } else {
                for (int i = tid; i < live * (D / 8); i += S::kThreads) {
                    const int tok = i / (D / 8);
                    const int d   = (i % (D / 8)) * 8;
                    const int key = pos[tok];
                    if (key >= start && key < stop) {
                        const std::uint32_t lp =
                            static_cast<std::uint32_t>(key) >> args.paged.page_shift;
                        const std::uint32_t tip =
                            static_cast<std::uint32_t>(key) & args.paged.page_mask;
                        const std::uint64_t poff =
                            resolve_local_page_offset<false, PagedSwa>(args.paged, table_row, lp);
                        if (poff != context::kInvalidByteOffset) {
                            const std::int64_t src_off =
                                (static_cast<std::int64_t>(q_start + tok) * kv_heads + kv_head) *
                                    D +
                                d;
                            const std::size_t slot_row =
                                static_cast<std::size_t>(kv_head) * args.paged.block_tokens + tip;
                            std::uint8_t* page_ptr = args.paged.arena_base + poff;
                            auto* k_dst = reinterpret_cast<__nv_bfloat16*>(
                                              page_ptr + args.paged.k_data_off) +
                                          slot_row * D + d;
                            auto* v_dst = reinterpret_cast<ValueT*>(
                                              page_ptr + args.paged.v_data_off) +
                                          slot_row * D + d;
                            common::store_vec(k_dst, common::load_vec<int4>(args.k_in + src_off));
                            if constexpr (VIsF16) {
                                common::store_vec(
                                    v_dst, common::bf16x8_bits_to_f16x8_bits(
                                               common::load_vec<int4>(args.v_in + src_off)));
                            } else {
                                common::store_vec(v_dst,
                                                  common::load_vec<int4>(args.v_in + src_off));
                            }
                        }
                    }
                }
            }
        }
    }

    const int last_tok = min(live, (row_begin + M + GroupSize - 1) / GroupSize) - 1;
    const int end      = min(stop, pos[last_tok] + 1);
    if (start >= end) {
        write_zero_rows(num_splits > 1, width_v, q_start);
        if (num_splits > 1) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    // Save cold metadata in SMEM so registers stay 100% free for the MMA mainloop!
    if (tid == 0) {
        storage->meta[0] = b;
        storage->meta[1] = split;
        storage->meta[2] = num_splits;
        storage->meta[3] = partial_base;
        storage->meta[4] = live;
        storage->meta[5] = q_start;
        storage->meta[6] = table_row;
        storage->meta[7] = (end + static_cast<int>(args.paged.block_tokens) - 1) >>
                           args.paged.page_shift;
    }

    auto* k_s    = reinterpret_cast<__nv_bfloat16*>(storage->qkv);
    auto* v_s    = reinterpret_cast<ValueT*>(storage->qkv + N * D);
    auto* q_tail = k_s + 2 * N * D;

    // 3. Load Q tile into k_s (and q_tail if kSmemQCols > 0), then pull first kRegQCols into regs.
    {
        const int q_heads        = args.geom.query_heads;
        const __nv_bfloat16* q_b = args.q + static_cast<std::int64_t>(q_start) * q_heads * D;
        for (int i = tid; i < M * (D / 8); i += S::kThreads) {
            const int row    = i / (D / 8);
            const int d      = (i % (D / 8)) * 8;
            const int packed = row_begin + row;
            const int tok    = packed / GroupSize;
            const int qh     = kv_head * GroupSize + (packed - tok * GroupSize);
            auto* dst        = k_s + row * D + common::swizzle_xor_64(row, d);
            if constexpr (kSmemQCols > 0) {
                if (d >= kRegQCols) {
                    dst = q_tail + row * kSmemQCols + common::swizzle_xor_64(row, d - kRegQCols);
                }
            }
            if (tok < live) {
                common::cp_async<16>(
                    dst, q_b + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + d);
            } else {
                common::store_vec(dst, make_int4(0, 0, 0, 0));
            }
        }
    }
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();

    unsigned q_frag[kRegQCols / 16][4];
    const int a_row = warp_q * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int k = 0; k < kRegQCols / 16; ++k) {
        const int d = k * 16 + (lane >> 4) * 8;
        common::ldmatrix_x4(q_frag[k][0], q_frag[k][1], q_frag[k][2], q_frag[k][3],
                            common::smem_addr(k_s + a_row * D + common::swizzle_xor_64(a_row, d)));
    }
    __syncthreads();

    float acc[PVNt][4] = {};
    OnlineSoftmaxRow state[2];
    const float scale_log2 = args.mod.scale * kLog2E;
    const int gid          = lane >> 2;
    const int lid          = lane & 3;
    int qabs[2];
    int swa_min[2] = {0, 0};
    {
        const int r0 = row_begin + warp_q * 16 + gid;
        const int r1 = r0 + 8;
        const int t0 = r0 / GroupSize;
        const int t1 = r1 / GroupSize;
        qabs[0]      = t0 < live ? pos[t0] : -1;
        qabs[1]      = t1 < live ? pos[t1] : -1;
        if constexpr (PagedSwa) {
            const int win = static_cast<int>(args.mod.sliding_window);
            swa_min[0]    = max(0, qabs[0] + 1 - win);
            swa_min[1]    = max(0, qabs[1] + 1 - win);
        }
    }

    const bool warp_active = (S::kWarpsQ == 1) || ((row_begin + warp_q * 16) < (live * GroupSize));
    int page_window        = -Storage::kPageWindow;

    // 4. Main KV loop with minimal live state (zero register spills across all schedules!)
    for (int k0 = start; k0 < end; k0 += N) {
        const int lp = k0 >> args.paged.page_shift;
        if (lp >= page_window + Storage::kPageWindow) {
            page_window          = lp;
            const int page_count = min(Storage::kPageWindow, storage->meta[7] - page_window);
            const int tbl_r      = storage->meta[6];
            for (int i = tid; i < page_count; i += S::kThreads) {
                storage->page_offsets_256[i] = static_cast<std::uint32_t>(resolve_local_page_offset<false, PagedSwa>(
                    args.paged, tbl_r, static_cast<std::uint32_t>(page_window + i)) >> 8);
            }
            __syncthreads();
        }

        {
            const std::uint64_t poff = static_cast<std::uint64_t>(storage->page_offsets_256[lp - page_window]) << 8;
            const std::size_t head_tip_el =
                (static_cast<std::size_t>(kv_head) * args.paged.block_tokens +
                 static_cast<std::size_t>(k0 & args.paged.page_mask)) *
                D;
            const std::uint8_t* page_ptr = args.paged.arena_base + poff;
            const __nv_bfloat16* k_pg =
                reinterpret_cast<const __nv_bfloat16*>(page_ptr + args.paged.k_data_off) +
                head_tip_el;
            const ValueT* v_pg =
                reinterpret_cast<const ValueT*>(page_ptr + args.paged.v_data_off) + head_tip_el;

#pragma unroll 1
            for (int i = tid; i < N * (D / 8); i += S::kThreads) {
                const int row     = i / (D / 8);
                const int d       = (i % (D / 8)) * 8;
                const int key     = k0 + row;
                const int smem_el = row * D + common::swizzle_xor_64(row, d);
                auto* kd          = k_s + smem_el;
                auto* vd          = v_s + smem_el;
                if (key >= end) {
                    common::store_vec(kd, make_int4(0, 0, 0, 0));
                    common::store_vec(vd, make_int4(0, 0, 0, 0));
                } else {
                    if constexpr (FusedAppend) {
                        if (key >= first_pos) {
                            const std::int64_t src_off =
                                (static_cast<std::int64_t>(storage->meta[5] + key - first_pos) *
                                     args.geom.kv_heads +
                                 kv_head) *
                                    D +
                                d;
                            common::cp_async<16>(kd, args.k_in + src_off);
                            if constexpr (VIsF16) {
                                common::store_vec(
                                    vd, common::bf16x8_bits_to_f16x8_bits(
                                            common::load_vec<int4>(args.v_in + src_off)));
                            } else {
                                common::cp_async<16>(vd, args.v_in + src_off);
                            }
                            continue;
                        }
                    }
                    common::cp_async<16>(kd, k_pg + row * D + d);
                    common::cp_async<16>(vd, v_pg + row * D + d);
                }
            }
        }
        common::cp_commit();
        common::cp_wait<0>();
        __syncthreads();

        if (warp_active) {
            // QK MMA
            float score[QKNt][4]      = {};
            const auto score_fragment = [&](int n, int k, const unsigned (&af)[4]) {
                unsigned bf[2];
                const int row = warp_kv * NK + n * 8 + (lane & 7);
                const int d   = k * 16 + ((lane >> 3) & 1) * 8;
                common::ldmatrix_x2(
                    bf[0], bf[1],
                    common::smem_addr(k_s + row * D + common::swizzle_xor_64(row, d)));
                common::mma_bf16(score[n][0], score[n][1], score[n][2], score[n][3], af[0], af[1],
                                 af[2], af[3], bf[0], bf[1]);
            };
            if constexpr (kSmemQCols == 0) {
#pragma unroll
                for (int n = 0; n < QKNt; ++n) {
#pragma unroll
                    for (int k = 0; k < QKKs; ++k) { score_fragment(n, k, q_frag[k]); }
                }
            } else {
#pragma unroll
                for (int k = 0; k < kRegQCols / 16; ++k) {
#pragma unroll
                    for (int n = 0; n < QKNt; ++n) { score_fragment(n, k, q_frag[k]); }
                }
#pragma unroll
                for (int k = kRegQCols / 16; k < QKKs; ++k) {
                    unsigned af[4];
                    const int d = k * 16 - kRegQCols + (lane >> 4) * 8;
                    common::ldmatrix_x4(af[0], af[1], af[2], af[3],
                                        common::smem_addr(q_tail + a_row * kSmemQCols +
                                                          common::swizzle_xor_64(a_row, d)));
#pragma unroll
                    for (int n = 0; n < QKNt; ++n) { score_fragment(n, k, af); }
                }
            }

            // Mask + OnlineSoftmaxRow
            float maximum[2] = {-CUDART_INF_F, -CUDART_INF_F};
#pragma unroll
            for (int n = 0; n < QKNt; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int key = k0 + warp_kv * NK + n * 8 + 2 * lid + (j & 1);
                    const int hi  = j >> 1;
                    if (key >= end || key > qabs[hi] || (PagedSwa && key < swa_min[hi])) {
                        score[n][j] = -CUDART_INF_F;
                    }
                    maximum[hi] = fmaxf(maximum[hi], score[n][j]);
                }
            }
            const float alpha[2] = {
                state[0].update(common::warp_max<4>(maximum[0], 0xffffffffU), scale_log2),
                state[1].update(common::warp_max<4>(maximum[1], 0xffffffffU), scale_log2)};

            unsigned pf[PVKs][4];
            float tile_sum[2] = {};
#pragma unroll
            for (int n = 0; n < QKNt; ++n) {
                const float p0 = state[0].probability(score[n][0], scale_log2);
                const float p1 = state[0].probability(score[n][1], scale_log2);
                const float p2 = state[1].probability(score[n][2], scale_log2);
                const float p3 = state[1].probability(score[n][3], scale_log2);
                tile_sum[0] += p0 + p1;
                tile_sum[1] += p2 + p3;
                if constexpr (VIsF16) {
                    pf[n / 2][(n % 2) * 2]     = common::pack_f16x2(p0, p1);
                    pf[n / 2][(n % 2) * 2 + 1] = common::pack_f16x2(p2, p3);
                } else {
                    pf[n / 2][(n % 2) * 2]     = common::pack_bf16x2(p0, p1);
                    pf[n / 2][(n % 2) * 2 + 1] = common::pack_bf16x2(p2, p3);
                }
            }
            state[0].accumulate(alpha[0], tile_sum[0]);
            state[1].accumulate(alpha[1], tile_sum[1]);
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                acc[n][0] *= alpha[0];
                acc[n][1] *= alpha[0];
                acc[n][2] *= alpha[1];
                acc[n][3] *= alpha[1];
            }

            // PV MMA
            if constexpr (S::kWarpsQ >= 4) {
                unsigned vf[2][4];
                const auto load_v = [&](int i, int slot) {
                    const int k   = i / (PVNt / 2);
                    const int n   = (i % (PVNt / 2)) * 2;
                    const int row = warp_kv * NK + k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                    const int d   = n * 8 + (lane >> 4) * 8;
                    common::ldmatrix_x4_t(
                        vf[slot][0], vf[slot][1], vf[slot][2], vf[slot][3],
                        common::smem_addr(v_s + row * D + common::swizzle_xor_64(row, d)));
                };
                load_v(0, 0);
#pragma unroll
                for (int i = 0; i < PVKs * (PVNt / 2); ++i) {
                    const int k    = i / (PVNt / 2);
                    const int n    = (i % (PVNt / 2)) * 2;
                    const int slot = i & 1;
                    if (i + 1 < PVKs * (PVNt / 2)) { load_v(i + 1, slot ^ 1); }
                    if constexpr (VIsF16) {
                        common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0],
                                        pf[k][1], pf[k][2], pf[k][3], vf[slot][0], vf[slot][1]);
                        common::mma_f16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3],
                                        pf[k][0], pf[k][1], pf[k][2], pf[k][3], vf[slot][2],
                                        vf[slot][3]);
                    } else {
                        common::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0],
                                         pf[k][1], pf[k][2], pf[k][3], vf[slot][0], vf[slot][1]);
                        common::mma_bf16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3],
                                         pf[k][0], pf[k][1], pf[k][2], pf[k][3], vf[slot][2],
                                         vf[slot][3]);
                    }
                }
            } else {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
#pragma unroll
                    for (int k = 0; k < PVKs; ++k) {
                        unsigned vf[2];
                        const int row = warp_kv * NK + k * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
                        const int d   = n * 8;
                        common::ldmatrix_x2_t(
                            vf[0], vf[1],
                            common::smem_addr(v_s + row * D + common::swizzle_xor_64(row, d)));
                        if constexpr (VIsF16) {
                            common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0],
                                            pf[k][1], pf[k][2], pf[k][3], vf[0], vf[1]);
                        } else {
                            common::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[k][0],
                                             pf[k][1], pf[k][2], pf[k][3], vf[0], vf[1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // 5. Epilogue: reload cold metadata from SMEM and split partial vs direct paths cleanly!
    const int ep_split        = storage->meta[1];
    const int ep_num_splits   = storage->meta[2];
    const int ep_partial_base = storage->meta[3];
    const int ep_live         = storage->meta[4];
    const int ep_q_start      = storage->meta[5];
    const bool write_partial  = (ep_num_splits > 1);
    if (write_partial) { ninfer::pdl::trigger_dependents(); }

    state[0].finish();
    state[1].finish();
    float m[2]    = {state[0].maximum * scale_log2, state[1].maximum * scale_log2};
    float sums[2] = {state[0].sum, state[1].sum};

    if constexpr (S::kWarpsKV > 1) {
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = warp_kv * M + warp_q * 16 + gid + j * 8;
            if (lid == 0) {
                storage->maximum[row] = m[j];
                storage->sum[row]     = sums[j];
            }
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d = n * 8 + 2 * lid;
                *reinterpret_cast<float2*>(storage->reduction + row * D + d) =
                    make_float2(acc[n][j * 2], acc[n][j * 2 + 1]);
            }
        }
        __syncthreads();
        if (warp_kv != 0) { return; }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = warp_q * 16 + gid + j * 8;
            m[j]          = -CUDART_INF_F;
            sums[j]       = 0.0F;
#pragma unroll
            for (int w = 0; w < S::kWarpsKV; ++w) {
                m[j] = fmaxf(m[j], storage->maximum[w * M + row]);
            }
            float weights[S::kWarpsKV];
#pragma unroll
            for (int w = 0; w < S::kWarpsKV; ++w) {
                weights[w] = softmax_log2_weight(storage->maximum[w * M + row],
                                                       storage->sum[w * M + row], m[j]);
                sums[j] += weights[w] * storage->sum[w * M + row];
            }
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                float a = 0.0F, bval = 0.0F;
#pragma unroll
                for (int w = 0; w < S::kWarpsKV; ++w) {
                    const float2 x = *reinterpret_cast<const float2*>(
                        storage->reduction + (w * M + row) * D + n * 8 + 2 * lid);
                    a += weights[w] * x.x;
                    bval += weights[w] * x.y;
                }
                acc[n][2 * j]     = a;
                acc[n][2 * j + 1] = bval;
            }
        }
    }

    const int q_heads = args.geom.query_heads;
    if (write_partial) {
        const std::int64_t slot_base =
            static_cast<std::int64_t>(ep_partial_base + ep_split) * width_v;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = row_begin + warp_q * 16 + gid + j * 8;
            const int tok = row / GroupSize;
            if (tok < ep_live) {
                const int qh            = kv_head * GroupSize + (row - tok * GroupSize);
                const std::int64_t prow = (slot_base + tok) * q_heads + qh;
                if (lid == 0) {
                    args.partials.m[prow] = m[j];
                    args.partials.l[prow] = sums[j];
                }
                float* dst_acc = args.partials.acc + prow * D;
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    *reinterpret_cast<float2*>(dst_acc + n * 8 + 2 * lid) =
                        make_float2(acc[n][2 * j], acc[n][2 * j + 1]);
                }
            }
        }
    } else {
        const bool has_gate = (args.mod.output_gate != nullptr);
        const bool has_lse  = (args.mod.lse_out != nullptr);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = row_begin + warp_q * 16 + gid + j * 8;
            const int tok = row / GroupSize;
            // Packed segments own only their live tokens. The next row may belong
            // to another segment even when this CTA has unused query capacity.
            if (tok < (args.ragged_short ? ep_live : width_v)) {
                const int qh = kv_head * GroupSize + (row - tok * GroupSize);
                const std::int64_t row_off =
                    (static_cast<std::int64_t>(ep_q_start) + tok) * q_heads + qh;
                __nv_bfloat16* dst_out = args.out + row_off * D;
                if (tok >= ep_live) {
                    if (lid == 0 && has_lse) { args.mod.lse_out[row_off] = -CUDART_INF_F; }
#pragma unroll
                    for (int n = 0; n < PVNt; ++n) {
                        *reinterpret_cast<unsigned*>(dst_out + n * 8 + 2 * lid) = 0U;
                    }
                } else {
                    const float inv = sums[j] > 0.0F ? __frcp_rn(sums[j]) : 0.0F;
                    if (lid == 0 && has_lse) {
                        args.mod.lse_out[row_off] = natural_lse_from_log2(m[j], sums[j]);
                    }
                    const __nv_bfloat16* gate_row =
                        has_gate ? (args.mod.output_gate + row_off * D) : nullptr;
#pragma unroll
                    for (int n = 0; n < PVNt; ++n) {
                        const int dc = n * 8 + 2 * lid;
                        float v0     = acc[n][2 * j] * inv;
                        float v1     = acc[n][2 * j + 1] * inv;
                        if (has_gate) {
                            const auto gbits =
                                *reinterpret_cast<const unsigned*>(gate_row + dc);
                            const float2 gf = common::bf16x2_bits_to_float2(gbits);
                            v0 *= common::sigmoid(gf.x);
                            v1 *= common::sigmoid(gf.y);
                        }
                        *reinterpret_cast<unsigned*>(dst_out + dc) =
                            common::pack_bf16x2(v0, v1);
                    }
                }
            }
        }
    }
}

template <int D, int GroupSize, bool VIsF16>
inline void launch_bf16_grouped_for_dg(const CausalBatchedLaunchArgs& args, cudaStream_t stream) {
    const int rows    = args.width * GroupSize;
    const bool append = (args.k_in != nullptr);
    const bool swa    = (args.paged.swa_blocks > 0U || args.mod.sliding_window > 0U);

    auto dispatch_sched = [&]<class S>() {
        const int q_tiles = (rows + S::kQueryRows - 1) / S::kQueryRows;
        const int workers = args.split.uses_partials ? args.split.pool_splits : args.batch;
        const dim3 grid(static_cast<unsigned>(args.geom.kv_heads),
                        static_cast<unsigned>(workers),
                        static_cast<unsigned>(S::kFixedWidth ? 1 : q_tiles));
        using Storage = Bf16GroupedStorage<D, S>;
        constexpr std::size_t dyn_smem = sizeof(Storage) > 48 * 1024 ? sizeof(Storage) : 0;

        auto run = [&]<bool App, bool Swa>() {
            constexpr auto fn = bf16_grouped_mma_kernel<D, GroupSize, VIsF16, S, App, Swa>;
            if constexpr (dyn_smem > 0) {
                common::prepare_shared<dyn_smem, fn, true>(args.device_id);
            }
            fn<<<grid, S::kThreads, dyn_smem, stream>>>(args);
        };
        if (append) {
            if (swa) { run.template operator()<true, true>(); }
            else { run.template operator()<true, false>(); }
        } else {
            if (swa) { run.template operator()<false, true>(); }
            else { run.template operator()<false, false>(); }
        }
        CUDA_CHECK(cudaGetLastError());
    };

    if (args.width == 1 && GroupSize <= 16) {
        dispatch_sched.template operator()<Bf16GroupedSchedule<16, 32, 2, 2, 1>>();
    } else if (rows <= 16) {
        dispatch_sched.template operator()<Bf16GroupedSchedule<16, 32, 2, 2, 0>>();
    } else if (rows <= 32) {
        dispatch_sched.template operator()<Bf16GroupedSchedule<32, 32, 1, 2, 0>>();
    } else {
        dispatch_sched.template operator()<Bf16GroupedSchedule<64, 32, 1, 2, 0>>();
    }

    if (args.split.uses_partials) {
        launch_causal_stateless_merge(args, /*log2_max=*/true, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
