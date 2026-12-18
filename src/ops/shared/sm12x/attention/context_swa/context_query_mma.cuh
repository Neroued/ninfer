#pragma once

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/context_swa/launch.h"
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

// Visibility tags for the unified Context-Query & Cyclic-SWA engine.
enum class ContextSwaVis : std::uint8_t {
    PagedFullNonCausal = 0,
    PagedFullCausal    = 1,
    CyclicSymmetric    = 2,
    CyclicCausal       = 3,
    CyclicBlockWide    = 4,
};

__device__ __forceinline__ int seq_context_len(const ContextSwaLaunchArgs& a, int b) {
    if (a.valid[b] <= 0) { return 0; }
    if (a.anchor_is_positions) {
        return a.anchor[static_cast<std::int64_t>(b) * a.tokens];
    }
    return a.anchor[b];
}

__device__ __forceinline__ int seq_visible_context_count(const ContextSwaLaunchArgs& a, int b) {
    const int L = seq_context_len(a, b);
    if (a.window > 0U) {
        const int w = static_cast<int>(a.window);
        return L < w ? L : w;
    }
    return L;
}

// Unified tile count = historical context tiles + temporary query tiles.
// Allows the temporary query block to execute in parallel on its own split CTA when pool_splits
// covers all tiles (e.g. W=1024 + Q=16 -> 33 tiles across 33 splits -> 1 tile/CTA, 0 tail!).
__device__ __forceinline__ int seq_visible_tile_count(const ContextSwaLaunchArgs& a, int b) {
    const int v = a.valid[b];
    if (v <= 0) { return 0; }
    const int ctx = seq_visible_context_count(a, b);
    const int kt  = a.split.key_tile;
    const int shift = __ffs(kt) - 1; // key tiles are powers of two
    const int ct    = ctx > 0 ? ((ctx + kt - 1) >> shift) : 0;
    const int tt    = (v + kt - 1) >> shift;
    return ct + tt;
}

__device__ __forceinline__ std::int64_t partial_row_index(int slot, int tok, int q_head, int tokens,
                                                          int q_heads, int pool_splits) {
    (void)tokens;
    return (static_cast<std::int64_t>(tok) * q_heads + q_head) * pool_splits + slot;
}

// Zero-SMEM split resolution for ContextQ / Cyclic SWA:
//   - batch == 1: 4 ALU ops, 0 SMEM, 0 __syncthreads()
//   - batch <= 128: register-only warp-0 compute_warp_split_pool (broadcast via 5-int SMEM)
//   - batch > 128: precomputed worker table
__device__ __forceinline__ common::SequenceSplitSlice resolve_context_swa_worker(
    const ContextSwaLaunchArgs& args, int worker_id, int warp, int lane, int (&s_info)[5]) {
    common::SequenceSplitSlice slice{};
    if (!args.split.uses_partials) {
        if (worker_id < args.batch) {
            slice.batch        = worker_id;
            slice.local_split  = 0;
            slice.num_splits   = 1;
            slice.partial_base = worker_id;
            slice.tile_begin   = 0;
            slice.tile_end     = seq_visible_tile_count(args, worker_id);
        }
        return slice;
    }
    if (args.batch == 1) {
        const int total = seq_visible_tile_count(args, 0);
        if (total <= 0) {
            if (worker_id == 0) {
                slice.batch        = 0;
                slice.local_split  = 0;
                slice.num_splits   = 1;
                slice.partial_base = 0;
            }
            return slice;
        }
        const int by_t = total / max(1, args.split.min_tiles_per_split);
        int cap        = by_t < 1 ? 1 : by_t;
        if (cap > args.split.max_splits_per_seq) { cap = args.split.max_splits_per_seq; }
        const int ns = cap < args.split.pool_splits ? cap : args.split.pool_splits;
        if (worker_id < ns) {
            const int base     = total / ns;
            const int rem      = total - base * ns;
            const int t0       = worker_id * base + (worker_id < rem ? worker_id : rem);
            const int t1       = t0 + base + (worker_id < rem ? 1 : 0);
            slice.batch        = 0;
            slice.local_split  = worker_id;
            slice.num_splits   = ns;
            slice.partial_base = 0;
            slice.tile_begin   = t0;
            slice.tile_end     = t1;
        }
        return slice;
    }
    if (args.batch <= kMaxDynamicPoolBatch) {
        if (warp == 0) {
            const auto pool = compute_warp_split_pool(
                args.split, args.batch, [&](int bi) { return seq_visible_tile_count(args, bi); });
            const auto sl = pool.worker(worker_id);
            if (lane == 0) {
                s_info[0] = sl.batch;
                s_info[1] = sl.local_split;
                s_info[2] = sl.num_splits;
                s_info[3] = sl.partial_base;
                s_info[4] = sl.tiles;
            }
        }
        __syncthreads();
        const int b = s_info[0];
        if (b >= 0 && b < args.batch && s_info[2] > 0) {
            const int ns       = s_info[2];
            const int loc      = s_info[1];
            const int total    = s_info[4];
            const int base     = total / ns;
            const int rem      = total - base * ns;
            const int t0       = loc * base + (loc < rem ? loc : rem);
            const int t1       = t0 + base + (loc < rem ? 1 : 0);
            slice.batch        = b;
            slice.local_split  = loc;
            slice.num_splits   = ns;
            slice.partial_base = s_info[3];
            slice.tile_begin   = t0;
            slice.tile_end     = t1;
        }
        return slice;
    }
    const auto sl = args.split_plan->worker(args.batch, worker_id);
    if (sl.batch >= 0) {
        const int base = sl.tiles / sl.num_splits;
        const int rem  = sl.tiles - base * sl.num_splits;
        const int t0   = sl.local_split * base + min(sl.local_split, rem);
        slice          = {sl.batch,
                          sl.local_split,
                          sl.num_splits,
                          sl.partial_base,
                          t0,
                          t0 + base + (sl.local_split < rem)};
    }
    return slice;
}

// ============================================================================
// Tier 1 SM12x 2-Stage Pipelined MMA Engine (D == 128, GroupSize in {3, 4, 8}, KeyBlock == 32)
//   - Wide paged queries overlap whole K+V tiles. Smaller grids pipeline K and V separately.
//   - Zero SplitPoolSmem, rolling 32-page PageOffset256 cache for Paged
//   - Double-buffered ldmatrix_x4 QK + double-buffered ldmatrix_x4_t PV
//   - Branchless full-tile OnlineSoftmaxRow (log2 domain) + early PDL trigger
// ============================================================================
template <bool IsPaged, ContextSwaVis Vis, int GroupSize, int WarpsPerCta, bool ValueIsF16,
          bool DoubleBuffer = false>
__launch_bounds__(WarpsPerCta * 32, 2) __global__
    void context_swa_mma_d128_kernel(ContextSwaLaunchArgs args, PagedKvDeviceDesc paged,
                                     CyclicRingDeviceDesc ring, int q_tiles_per_head) {
    constexpr int D            = 128;
    constexpr int KeyBlock     = 32;
    constexpr int Threads      = WarpsPerCta * 32;
    constexpr int Br           = WarpsPerCta * 16;
    constexpr int QKNt         = KeyBlock / 8;  // 4
    constexpr int QKKs         = D / 16;        // 8
    constexpr int PVNt         = D / 8;         // 16
    constexpr int PVKs         = KeyBlock / 16; // 2
    constexpr int RowBytes     = D * 2;
    constexpr int kPageWindow  = 32;
    constexpr unsigned kFull   = 0xffffffffU;

    const int y_id      = static_cast<int>(blockIdx.x);
    const int worker_id = static_cast<int>(blockIdx.y);
    const int kv_head   = y_id / q_tiles_per_head;
    const int q_tile    = y_id - kv_head * q_tiles_per_head;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    __shared__ int s_slice_info[5];
    const auto slice = resolve_context_swa_worker(args, worker_id, warp, lane, s_slice_info);
    if (slice.batch < 0) {
        if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const int b         = slice.batch;
    const int valid     = args.valid[b];
    const int tokens    = args.tokens;
    const int q_heads   = args.geom.query_heads;
    const int kv_heads  = args.geom.kv_heads;
    const int row_count = tokens * GroupSize;
    const int row_base  = q_tile * Br;

    const std::int64_t q_batch_off  = static_cast<std::int64_t>(b) * tokens * q_heads * D;
    const std::int64_t kv_batch_off = static_cast<std::int64_t>(b) * tokens * kv_heads * D;
    const __nv_bfloat16* q_ptr      = args.q + q_batch_off;
    const __nv_bfloat16* qk_ptr     = args.query_k + kv_batch_off;
    const __nv_bfloat16* qv_ptr     = args.query_v + kv_batch_off;
    __nv_bfloat16* out_ptr          = args.out + q_batch_off;
    float* lse_ptr =
        args.mod.lse_out != nullptr
            ? (args.mod.lse_out + static_cast<std::int64_t>(b) * tokens * q_heads)
            : nullptr;

    if (valid <= 0) {
        if (!args.split.uses_partials) {
            for (int r = tid >> 4; r < Br; r += Threads >> 4) {
                const int gr = row_base + r;
                if (gr >= row_count) { break; }
                const int tok = gr / GroupSize;
                const int qh  = kv_head * GroupSize + (gr - tok * GroupSize);
                const int sub = tid & 15;
                __nv_bfloat16* dst =
                    out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D + sub * 8;
                common::store_vec(dst, make_int4(0, 0, 0, 0));
                if (lse_ptr != nullptr && sub == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    const int L             = seq_context_len(args, b);
    const int ctx_count     = seq_visible_context_count(args, b);
    const int ctx_start     = L - ctx_count;
    const int ctx_tiles_all = ctx_count > 0 ? ((ctx_count + KeyBlock - 1) / KeyBlock) : 0;
    const int tile_begin    = slice.tile_begin;
    const int total_iters   = slice.tile_end - slice.tile_begin;

    const __nv_bfloat16* ring_k_head = nullptr;
    const std::uint16_t* ring_v_head = nullptr;
    if constexpr (!IsPaged) {
        if (ctx_count > 0) {
            const std::int64_t rec_off = ring.src_offsets[b];
            const std::size_t head_el =
                static_cast<std::size_t>(kv_head) * ring.padded_capacity * D;
            ring_k_head =
                reinterpret_cast<const __nv_bfloat16*>(ring.arena_base + rec_off + ring.k_field_off) +
                head_el;
            ring_v_head =
                reinterpret_cast<const std::uint16_t*>(ring.arena_base + rec_off + ring.v_field_off) +
                head_el;
        }
    }
    const std::int32_t table_row = IsPaged ? args.tbl_rows[b] : 0;
    const int total_pages        = IsPaged && L > 0 ? ((L + static_cast<int>(paged.page_mask)) >> paged.page_shift) : 0;

    // Each K+V buffer takes 16 KiB. The prologue reuses the first buffer to stage Q.
    // Keep each 128-byte sector aligned independently of split metadata
    // placement by the compiler.
    constexpr int alignment = IsPaged ? 16 : 128;
    __shared__ __align__(alignment) __nv_bfloat16 smem_kv[(DoubleBuffer ? 4 : 2) * KeyBlock * D];
    __nv_bfloat16* k_s = smem_kv;
    std::uint16_t* v_s = reinterpret_cast<std::uint16_t*>(smem_kv + KeyBlock * D);
    __shared__ std::uint64_t s_page_offs[kPageWindow];
    int page_win_base = -kPageWindow;

    // Stage Q into smem_kv, pull into af_q[8][4] permanently.
    for (int chunk = tid; chunk < Br * (D / 8); chunk += Threads) {
        const int r     = chunk / (D / 8);
        const int d     = (chunk - r * (D / 8)) * 8;
        const int gr    = row_base + r;
        const int tok   = gr < row_count ? (gr / GroupSize) : tokens;
        const int qh    = gr < row_count ? (kv_head * GroupSize + (gr - tok * GroupSize)) : 0;
        const bool live = (gr < row_count) && (tok < valid);
        const __nv_bfloat16* src =
            q_ptr + (static_cast<std::int64_t>(live ? tok : 0) * q_heads + (live ? qh : 0)) * D + d;
        common::cp_async_zfill<16, Cache::cg>(&smem_kv[r * D + common::swizzle_xor_64(r, d)], src,
                                              live ? 16 : 0);
    }
    common::cp_commit();
    common::cp_wait<0>();
    __syncthreads();

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int warp_r0  = warp * 16;

    unsigned af_q[QKKs][4];
#pragma unroll
    for (int ks = 0; ks < QKKs; ++ks) {
        const int r   = warp_r0 + a_rowoff;
        const int col = ks * 16 + a_coloff;
        common::ldmatrix_x4(af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3],
                            common::smem_addr(&smem_kv[r * D + common::swizzle_xor_64(r, col)]));
    }
    __syncthreads();

    const int row0   = warp_r0 + gid;
    const int row1   = row0 + 8;
    const int gr0    = row_base + row0;
    const int gr1    = row_base + row1;
    const int tok0   = gr0 < row_count ? (gr0 / GroupSize) : tokens;
    const int tok1   = gr1 < row_count ? (gr1 / GroupSize) : tokens;
    const bool live0 = (gr0 < row_count) && (tok0 < valid);
    const bool live1 = (gr1 < row_count) && (tok1 < valid);

    const std::int32_t* batch_pos =
        args.anchor_is_positions ? (args.anchor + static_cast<std::int64_t>(b) * tokens) : nullptr;
    const int q_pos0 = live0 ? (batch_pos != nullptr ? batch_pos[tok0] : (L + tok0)) : 0;
    const int q_pos1 = live1 ? (batch_pos != nullptr ? batch_pos[tok1] : (L + tok1)) : 0;

    const unsigned k_lane_base0 = common::smem_addr(k_s) + static_cast<unsigned>(b_rin * RowBytes) +
                                  static_cast<unsigned>((lane >> 4) * 8 * RowBytes);
    const unsigned k_as        = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);
    const unsigned v_lane_base0 = common::smem_addr(v_s) +
                                  static_cast<unsigned>(((lane >> 3) & 1) * 8 * RowBytes) +
                                  static_cast<unsigned>(b_rin * RowBytes);
    const unsigned v_as        = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r         = static_cast<unsigned>(b_rin << 4);

    const std::size_t kv_head_page_el =
        IsPaged ? (static_cast<std::size_t>(kv_head) * paged.block_tokens * D) : 0U;

    auto ensure_page_window = [&](int lp0, int lp1) {
        if constexpr (IsPaged) {
            if (lp0 < page_win_base || lp1 >= page_win_base + kPageWindow) {
                page_win_base = lp0;
                const int cnt = min(kPageWindow, total_pages - page_win_base);
                for (int i = tid; i < cnt; i += Threads) {
                    s_page_offs[i] = resolve_local_page_offset<false, false>(
                        paged, table_row, static_cast<std::uint32_t>(page_win_base + i));
                }
                __syncthreads();
            }
        }
    };

    auto stage_k_tile = [&](int iter) {
        const int gtile          = tile_begin + iter;
        const bool is_temp       = (gtile >= ctx_tiles_all);
        constexpr int VecsPerRow = D / 8; // 16
        if (is_temp) {
            const int t_off = (gtile - ctx_tiles_all) * KeyBlock;
            const int vcnt  = min(KeyBlock, valid - t_off);
            for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                const int r       = chunk >> 4;
                const int d       = (chunk & 15) << 3;
                const bool ok     = r < vcnt;
                const int tcol    = ok ? (t_off + r) : 0;
                const int dst_off = r * D + common::swizzle_xor_64(r, d);
                const std::int64_t src_off =
                    (static_cast<std::int64_t>(tcol) * kv_heads + kv_head) * D + d;
                common::cp_async_zfill<16, Cache::cg>(k_s + dst_off, qk_ptr + src_off, ok ? 16 : 0);
            }
        } else {
            const int key0 = ctx_start + gtile * KeyBlock;
            const int vcnt = min(KeyBlock, L - key0);
            if constexpr (IsPaged) {
                const int p0 = key0 >> paged.page_shift;
                const int p1 = (key0 + vcnt - 1) >> paged.page_shift;
                ensure_page_window(p0, p1);
                const std::uint64_t off0 = s_page_offs[p0 - page_win_base];
                const std::uint64_t off1 = (p1 == p0) ? off0 : s_page_offs[p1 - page_win_base];
                if (p0 == p1) {
                    const std::size_t tip0 = static_cast<std::size_t>(key0 & paged.page_mask);
                    const __nv_bfloat16* k_base =
                        reinterpret_cast<const __nv_bfloat16*>(paged.arena_base + off0 +
                                                               paged.k_data_off) +
                        kv_head_page_el + tip0 * D;
                    for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                        const int r       = chunk >> 4;
                        const int d       = (chunk & 15) << 3;
                        const bool ok     = r < vcnt;
                        const int dst_off = r * D + common::swizzle_xor_64(r, d);
                        common::cp_async_zfill<16, Cache::cg>(k_s + dst_off,
                                                              k_base + (ok ? r : 0) * D + d,
                                                              ok ? 16 : 0);
                    }
                } else {
                    for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                        const int r              = chunk >> 4;
                        const int d              = (chunk & 15) << 3;
                        const bool ok            = r < vcnt;
                        const int kp             = ok ? (key0 + r) : key0;
                        const int lp             = kp >> paged.page_shift;
                        const int tip            = kp & static_cast<int>(paged.page_mask);
                        const std::uint64_t poff = (lp == p0) ? off0 : off1;
                        const std::size_t el = kv_head_page_el + static_cast<std::size_t>(tip) * D + d;
                        common::cp_async_zfill<16, Cache::cg>(
                            k_s + r * D + common::swizzle_xor_64(r, d),
                            reinterpret_cast<const __nv_bfloat16*>(paged.arena_base + poff +
                                                                   paged.k_data_off) +
                                el,
                            ok ? 16 : 0);
                    }
                }
            } else {
                for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                    const int r              = chunk >> 4;
                    const int d              = (chunk & 15) << 3;
                    const bool ok            = r < vcnt;
                    const std::uint32_t kp   = static_cast<std::uint32_t>(ok ? (key0 + r) : 0);
                    const std::uint32_t slot = ring.cap_mask ? (kp & ring.cap_mask) : (kp % ring.capacity);
                    common::cp_async_zfill<16, Cache::cg>(
                        k_s + r * D + common::swizzle_xor_64(r, d),
                        ring_k_head + static_cast<std::size_t>(slot) * D + d, ok ? 16 : 0);
                }
            }
        }
        common::cp_commit();
    };

    auto stage_v_tile = [&](int iter) {
        const int gtile          = tile_begin + iter;
        const bool is_temp       = (gtile >= ctx_tiles_all);
        constexpr int VecsPerRow = D / 8; // 16
        if (is_temp) {
            const int t_off = (gtile - ctx_tiles_all) * KeyBlock;
            const int vcnt  = min(KeyBlock, valid - t_off);
            for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                const int r       = chunk >> 4;
                const int d       = (chunk & 15) << 3;
                const bool ok     = r < vcnt;
                const int tcol    = ok ? (t_off + r) : 0;
                const int dst_off = r * D + common::swizzle_xor_64(r, d);
                const std::int64_t src_off =
                    (static_cast<std::int64_t>(tcol) * kv_heads + kv_head) * D + d;
                if constexpr (ValueIsF16) {
                    const int4 val =
                        ok ? common::bf16x8_bits_to_f16x8_bits(common::load_vec<int4>(qv_ptr + src_off))
                           : make_int4(0, 0, 0, 0);
                    common::store_vec(v_s + dst_off, val);
                } else {
                    common::cp_async_zfill<16, Cache::cg>(v_s + dst_off, qv_ptr + src_off,
                                                          ok ? 16 : 0);
                }
            }
            if constexpr (!ValueIsF16) { common::cp_commit(); }
        } else {
            const int key0 = ctx_start + gtile * KeyBlock;
            const int vcnt = min(KeyBlock, L - key0);
            if constexpr (IsPaged) {
                const int p0             = key0 >> paged.page_shift;
                const int p1             = (key0 + vcnt - 1) >> paged.page_shift;
                const std::uint64_t off0 = s_page_offs[p0 - page_win_base];
                const std::uint64_t off1 = (p1 == p0) ? off0 : s_page_offs[p1 - page_win_base];
                if (p0 == p1) {
                    const std::size_t tip0 = static_cast<std::size_t>(key0 & paged.page_mask);
                    const std::uint16_t* v_base =
                        reinterpret_cast<const std::uint16_t*>(paged.arena_base + off0 +
                                                               paged.v_data_off) +
                        kv_head_page_el + tip0 * D;
                    for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                        const int r       = chunk >> 4;
                        const int d       = (chunk & 15) << 3;
                        const bool ok     = r < vcnt;
                        const int dst_off = r * D + common::swizzle_xor_64(r, d);
                        common::cp_async_zfill<16, Cache::cg>(v_s + dst_off,
                                                              v_base + (ok ? r : 0) * D + d,
                                                              ok ? 16 : 0);
                    }
                } else {
                    for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                        const int r              = chunk >> 4;
                        const int d              = (chunk & 15) << 3;
                        const bool ok            = r < vcnt;
                        const int kp             = ok ? (key0 + r) : key0;
                        const int lp             = kp >> paged.page_shift;
                        const int tip            = kp & static_cast<int>(paged.page_mask);
                        const std::uint64_t poff = (lp == p0) ? off0 : off1;
                        const std::size_t el = kv_head_page_el + static_cast<std::size_t>(tip) * D + d;
                        common::cp_async_zfill<16, Cache::cg>(
                            v_s + r * D + common::swizzle_xor_64(r, d),
                            reinterpret_cast<const std::uint16_t*>(paged.arena_base + poff +
                                                                   paged.v_data_off) +
                                el,
                            ok ? 16 : 0);
                    }
                }
            } else {
                for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                    const int r              = chunk >> 4;
                    const int d              = (chunk & 15) << 3;
                    const bool ok            = r < vcnt;
                    const std::uint32_t kp   = static_cast<std::uint32_t>(ok ? (key0 + r) : 0);
                    const std::uint32_t slot = ring.cap_mask ? (kp & ring.cap_mask) : (kp % ring.capacity);
                    common::cp_async_zfill<16, Cache::cg>(
                        v_s + r * D + common::swizzle_xor_64(r, d),
                        ring_v_head + static_cast<std::size_t>(slot) * D + d, ok ? 16 : 0);
                }
            }
            common::cp_commit();
        }
    };

    auto allow_key = [&](bool is_temp, int q_tok, int q_pos, int k_col, int k_pos) -> bool {
        if constexpr (Vis == ContextSwaVis::PagedFullNonCausal ||
                      Vis == ContextSwaVis::CyclicBlockWide) {
            return true;
        } else if constexpr (Vis == ContextSwaVis::PagedFullCausal) {
            return !is_temp || (k_col <= q_tok);
        } else if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
            const int diff = q_pos - k_pos;
            const int win  = static_cast<int>(args.window);
            return diff < win && -diff < win;
        } else { // CyclicCausal
            const int diff = q_pos - k_pos;
            return diff >= 0 && diff < static_cast<int>(args.window);
        }
    };

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    OnlineSoftmaxRow state0, state1;
    const float scale_log2e = args.mod.scale * common::kLog2E;

    if (total_iters > 0) {
        stage_k_tile(0);
        if constexpr (DoubleBuffer) { stage_v_tile(0); }
    }

    for (int iter = 0; iter < total_iters; ++iter) {
        common::cp_wait<0>();
        __syncthreads();

        // The barrier completes this tile and retires all readers of the other
        // buffer before it becomes the destination for the next prefetch.
        constexpr unsigned tile_bytes = 2 * KeyBlock * RowBytes;
        const unsigned current        = DoubleBuffer ? (iter & 1) * tile_bytes : 0;
        const unsigned k_lane_base    = k_lane_base0 + current;
        const unsigned v_lane_base    = v_lane_base0 + current;
        if constexpr (DoubleBuffer) {
            if (iter + 1 < total_iters) {
                k_s = smem_kv + ((iter + 1) & 1) * 2 * KeyBlock * D;
                v_s = reinterpret_cast<std::uint16_t*>(k_s + KeyBlock * D);
                stage_k_tile(iter + 1);
                stage_v_tile(iter + 1);
            }
        } else {
            stage_v_tile(iter);
        }

        const int gtile    = tile_begin + iter;
        const bool is_temp = (gtile >= ctx_tiles_all);
        const int key0     = is_temp ? ((gtile - ctx_tiles_all) * KeyBlock)
                                     : (ctx_start + gtile * KeyBlock);
        const int vcnt     = is_temp ? min(KeyBlock, valid - key0) : min(KeyBlock, L - key0);

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }
        unsigned bf[2][QKNt][2];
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
                common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                 af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3], bf[cur][nt][0],
                                 bf[cur][nt][1]);
            }
        }

        // Issue the next ring read before mask evaluation and softmax.
        // V has its own stage so it remains live through the value product.
        constexpr bool early_key = !DoubleBuffer &&
            ((Vis == ContextSwaVis::CyclicSymmetric && GroupSize == 4 && WarpsPerCta == 4) ||
             (Vis == ContextSwaVis::CyclicCausal && GroupSize == 8 && WarpsPerCta == 4) ||
             (Vis == ContextSwaVis::CyclicBlockWide && GroupSize == 3 && WarpsPerCta == 3));
        if constexpr (early_key) {
            common::cp_wait<0>();
            __syncthreads();
            if (iter + 1 < total_iters) { stage_k_tile(iter + 1); }
        }

        bool full_tile = (!is_temp && vcnt == KeyBlock && live0 && live1);
        if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
            const int win = static_cast<int>(args.window);
            full_tile = full_tile && (q_pos0 - key0 < win) && ((key0 + KeyBlock - 1) - q_pos0 < win) &&
                        (q_pos1 - key0 < win) && ((key0 + KeyBlock - 1) - q_pos1 < win);
        } else if constexpr (Vis == ContextSwaVis::CyclicCausal) {
            const int win = static_cast<int>(args.window);
            full_tile = full_tile && (q_pos0 >= key0 + KeyBlock - 1) && (q_pos0 - key0 < win) &&
                        (q_pos1 >= key0 + KeyBlock - 1) && (q_pos1 - key0 < win);
        }

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if (full_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int c0    = nt * 8 + lid * 2;
                const int c1    = c0 + 1;
                const int kcol0 = key0 + c0;
                const int kcol1 = key0 + c1;
                const int kpos0 =
                    is_temp ? (batch_pos != nullptr && c0 < vcnt ? batch_pos[kcol0] : (L + kcol0))
                            : kcol0;
                const int kpos1 =
                    is_temp ? (batch_pos != nullptr && c1 < vcnt ? batch_pos[kcol1] : (L + kcol1))
                            : kcol1;
                const bool a00 = live0 && (c0 < vcnt) && allow_key(is_temp, tok0, q_pos0, kcol0, kpos0);
                const bool a01 = live0 && (c1 < vcnt) && allow_key(is_temp, tok0, q_pos0, kcol1, kpos1);
                const bool a10 = live1 && (c0 < vcnt) && allow_key(is_temp, tok1, q_pos1, kcol0, kpos0);
                const bool a11 = live1 && (c1 < vcnt) && allow_key(is_temp, tok1, q_pos1, kcol1, kpos1);
                score[nt][0] = a00 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1] = a01 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2] = a10 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3] = a11 ? score[nt][3] : -CUDART_INF_F;
                bm0          = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1          = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }

        const float alpha0 = state0.update(common::warp_max<4>(bm0, kFull), scale_log2e);
        const float alpha1 = state1.update(common::warp_max<4>(bm1, kFull), scale_log2e);

        unsigned p_frag[PVKs][4];
        float bsum0 = 0.0F, bsum1 = 0.0F;
        if (full_tile) {
            const float m0_l2 = state0.scaled_maximum;
            const float m1_l2 = state1.scaled_maximum;
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = common::exp2_approx(__fmaf_rn(score[nt][0], scale_log2e, -m0_l2));
                const float p01 = common::exp2_approx(__fmaf_rn(score[nt][1], scale_log2e, -m0_l2));
                const float p10 = common::exp2_approx(__fmaf_rn(score[nt][2], scale_log2e, -m1_l2));
                const float p11 = common::exp2_approx(__fmaf_rn(score[nt][3], scale_log2e, -m1_l2));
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
                const float p00 = state0.probability(score[nt][0], scale_log2e);
                const float p01 = state0.probability(score[nt][1], scale_log2e);
                const float p10 = state1.probability(score[nt][2], scale_log2e);
                const float p11 = state1.probability(score[nt][3], scale_log2e);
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
        state0.accumulate(alpha0, bsum0);
        state1.accumulate(alpha1, bsum1);
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        if constexpr (!DoubleBuffer && !early_key) {
            if (!(is_temp && ValueIsF16)) { common::cp_wait<0>(); }
            __syncthreads();
            if (iter + 1 < total_iters) { stage_k_tile(iter + 1); }
        }

        constexpr int PVPairs = PVNt / 2; // 8
        constexpr int PVLoads = PVKs * PVPairs;
        unsigned vf[2][4];
        common::ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                              common::swizzle_xor_address(v_lane_base, 0U, v_as, v_r));
#pragma unroll
        for (int ld = 0; ld < PVLoads; ++ld) {
            const int pk  = ld / PVPairs;
            const int n2  = (ld % PVPairs) * 2;
            const int cur = ld & 1;
            const int nxt = cur ^ 1;
            if (ld + 1 < PVLoads) {
                const int n_pk = (ld + 1) / PVPairs;
                const int n_n2 = ((ld + 1) % PVPairs) * 2;
                common::ldmatrix_x4_t(
                    vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                    common::swizzle_xor_address(
                        v_lane_base + static_cast<unsigned>(n_pk * 16 * RowBytes),
                        static_cast<unsigned>(n_n2 << 4), v_as, v_r));
            }
            if constexpr (ValueIsF16) {
                common::mma_f16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[pk][0],
                                p_frag[pk][1], p_frag[pk][2], p_frag[pk][3], vf[cur][0], vf[cur][1]);
                common::mma_f16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                p_frag[pk][0], p_frag[pk][1], p_frag[pk][2], p_frag[pk][3],
                                vf[cur][2], vf[cur][3]);
            } else {
                common::mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[pk][0],
                                 p_frag[pk][1], p_frag[pk][2], p_frag[pk][3], vf[cur][0], vf[cur][1]);
                common::mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3],
                                 p_frag[pk][0], p_frag[pk][1], p_frag[pk][2], p_frag[pk][3],
                                 vf[cur][2], vf[cur][3]);
            }
        }
    }

    // Early PDL trigger: dependent reducer pre-launches & hides prologue behind our epilogue stores!
    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }

    state0.finish();
    state1.finish();
    const float m0_l2 = state0.maximum > -CUDART_INF_F ? (state0.maximum * scale_log2e) : -CUDART_INF_F;
    const float m1_l2 = state1.maximum > -CUDART_INF_F ? (state1.maximum * scale_log2e) : -CUDART_INF_F;
    const float l0    = state0.sum;
    const float l1    = state1.sum;

    auto write_row = [&](int gr, int tok, bool live, float m_l2, float m_raw, float l, int half_idx) {
        if (gr >= row_count) { return; }
        const int qh = kv_head * GroupSize + (gr - tok * GroupSize);
        if (slice.num_splits == 1) {
            __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
            if (!live) {
#pragma unroll
                for (int n = 0; n < PVNt; ++n) {
                    common::store_vec(dst + n * 8 + lid * 2, 0U);
                }
                if (lse_ptr != nullptr && lid == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
                return;
            }
            const float inv_l = l > 0.0F ? __frcp_rn(l) : 0.0F;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const float v0 = (half_idx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                const float v1 = (half_idx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                common::store_vec(dst + n * 8 + lid * 2, common::pack_bf16x2(v0, v1));
            }
            if (lse_ptr != nullptr && lid == 0) {
                lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] =
                    natural_lse(m_raw * args.mod.scale, l);
            }
        } else if (live) {
            // Normalized FP16 partials (o_s = acc_s / l_s): 2x less partial traffic, 10-bit
            // mantissa accuracy (8x better than BF16), bounded O(1) range for any L up to 10M+!
            const int slot          = slice.partial_base + slice.local_split;
            const std::int64_t prow = partial_row_index(slot, tok, qh, tokens, q_heads, args.split.pool_splits);
            __half* dst             = reinterpret_cast<__half*>(args.partials.acc) + prow * D;
            const float inv_l       = l > 0.0F ? __frcp_rn(l) : 0.0F;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d0   = n * 8 + lid * 2;
                const float v0 = (half_idx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                const float v1 = (half_idx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                common::store_vec(dst + d0, common::pack_f16x2(v0, v1));
            }
            if (lid == 0) {
                args.partials.m[prow] = m_l2;
                args.partials.l[prow] = l;
            }
        }
    };

    write_row(gr0, tok0, live0, m0_l2, state0.maximum, l0, 0);
    write_row(gr1, tok1, live1, m1_l2, state1.maximum, l1, 1);
}

// ============================================================================
// Tier 2 General Persistent Warp Engine (arbitrary D in [16, 256], arbitrary GQA,
// softcap, sinks, output_gate, HostDirect, CP striping, all 5 visibility modes)
// ============================================================================
template <bool IsPaged, ContextSwaVis Vis>
__global__ void context_swa_general_warp_kernel(ContextSwaLaunchArgs args, PagedKvDeviceDesc paged,
                                                CyclicRingDeviceDesc ring, int q_tiles_per_head) {
    constexpr int kWarpsPerBlock = 4;
    const int worker_id          = static_cast<int>(blockIdx.x);
    const int y_id               = static_cast<int>(blockIdx.y);
    const int kv_head            = y_id / q_tiles_per_head;
    const int q_tile             = y_id - kv_head * q_tiles_per_head;
    const int tid                = static_cast<int>(threadIdx.x);
    const int warp               = tid >> 5;
    const int lane               = tid & 31;

    __shared__ int s_slice_info[5];
    const auto slice = resolve_context_swa_worker(args, worker_id, warp, lane, s_slice_info);
    if (slice.batch < 0) {
        if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
        return;
    }

    const int b          = slice.batch;
    const int valid      = args.valid[b];
    const int D          = args.geom.head_dim;
    const int q_heads    = args.geom.query_heads;
    const int kv_heads   = args.geom.kv_heads;
    const int group_size = args.geom.query_heads / args.geom.kv_heads;
    const int tokens     = args.tokens;
    const int row_count  = tokens * group_size;
    const int row_base   = q_tile * 16;

    const std::int64_t q_batch_off  = static_cast<std::int64_t>(b) * tokens * q_heads * D;
    const std::int64_t kv_batch_off = static_cast<std::int64_t>(b) * tokens * kv_heads * D;
    const __nv_bfloat16* q_ptr      = args.q + q_batch_off;
    const __nv_bfloat16* qk_ptr     = args.query_k + kv_batch_off;
    const __nv_bfloat16* qv_ptr     = args.query_v + kv_batch_off;
    __nv_bfloat16* out_ptr          = args.out + q_batch_off;
    const __nv_bfloat16* gate_base =
        args.mod.output_gate != nullptr ? (args.mod.output_gate + q_batch_off) : nullptr;
    float* lse_ptr =
        args.mod.lse_out != nullptr
            ? (args.mod.lse_out + static_cast<std::int64_t>(b) * tokens * q_heads)
            : nullptr;

    if (valid <= 0) {
        if (!args.split.uses_partials) {
            for (int r = warp; r < 16; r += kWarpsPerBlock) {
                const int gr = row_base + r;
                if (gr >= row_count) { break; }
                const int tok      = gr / group_size;
                const int qh       = kv_head * group_size + (gr - tok * group_size);
                __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
                for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
            }
        } else {
            ninfer::pdl::trigger_dependents();
        }
        return;
    }

    const int L             = seq_context_len(args, b);
    const int ctx_count     = seq_visible_context_count(args, b);
    const int ctx_start     = L - ctx_count;
    const int key_tile      = args.split.key_tile;
    const int ctx_tiles_all = ctx_count > 0 ? ((ctx_count + key_tile - 1) / key_tile) : 0;
    const int t0            = slice.tile_begin;
    const int t1            = min(slice.tile_end, ctx_tiles_all);
    const int k_begin       = ctx_start + t0 * key_tile;
    const int k_end         = (t0 < t1) ? min(L, ctx_start + t1 * key_tile) : k_begin;
    const int temp_t0       = max(slice.tile_begin, ctx_tiles_all) - ctx_tiles_all;
    const int temp_t1       = max(slice.tile_end, ctx_tiles_all) - ctx_tiles_all;
    const int j_begin       = temp_t0 * key_tile;
    const int j_end         = min(valid, temp_t1 * key_tile);

    const std::int32_t table_row     = IsPaged ? args.tbl_rows[b] : 0;
    const __nv_bfloat16* ring_k_head = nullptr;
    const std::uint16_t* ring_v_head = nullptr;
    if constexpr (!IsPaged) {
        if (ctx_count > 0) {
            const std::int64_t rec_off = ring.src_offsets[b];
            const std::size_t head_el  = static_cast<std::size_t>(kv_head) * ring.padded_capacity * D;
            ring_k_head =
                reinterpret_cast<const __nv_bfloat16*>(ring.arena_base + rec_off + ring.k_field_off) +
                head_el;
            ring_v_head =
                reinterpret_cast<const std::uint16_t*>(ring.arena_base + rec_off + ring.v_field_off) +
                head_el;
        }
    }
    const std::int32_t* batch_pos =
        args.anchor_is_positions ? (args.anchor + static_cast<std::int64_t>(b) * tokens) : nullptr;

    for (int r = warp; r < 16; r += kWarpsPerBlock) {
        const int gr = row_base + r;
        if (gr >= row_count) { break; }
        const int tok   = gr / group_size;
        const int qh    = kv_head * group_size + (gr - tok * group_size);
        const bool live = tok < valid;
        if (!live) {
            if (slice.num_splits == 1) {
                __nv_bfloat16* dst = out_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
                for (int d = lane; d < D; d += 32) { dst[d] = __float2bfloat16_rn(0.0F); }
                if (lse_ptr != nullptr && lane == 0) {
                    lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = -CUDART_INF_F;
                }
            }
            continue;
        }

        const __nv_bfloat16* q_row = q_ptr + (static_cast<std::int64_t>(tok) * q_heads + qh) * D;
        float q_reg[8], o_reg[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int d = c * 32 + lane;
            q_reg[c]    = d < D ? __bfloat162float(q_row[d]) : 0.0F;
            o_reg[c]    = 0.0F;
        }
        float m         = (slice.local_split == 0) ? load_sink_logit(args.mod, qh) : -CUDART_INF_F;
        float l         = isfinite(m) ? 1.0F : 0.0F;
        const int q_pos = batch_pos != nullptr ? batch_pos[tok] : (L + tok);

        auto attend_key = [&](const __nv_bfloat16* k_row, const std::uint16_t* v_row, bool v_f16) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) { dot = fmaf(q_reg[c], __bfloat162float(k_row[d]), dot); }
            }
            dot                = common::warp_sum<32>(dot);
            const float s      = apply_softcap_if(dot * args.mod.scale, args.mod.logit_softcap);
            const float next_m = fmaxf(m, s);
            const float alpha  = isfinite(m) ? expf(m - next_m) : 0.0F;
            const float w      = expf(s - next_m);
            l                  = fmaf(l, alpha, w);
            m                  = next_m;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    const float vv = v_f16 ? __half2float(__ushort_as_half(v_row[d]))
                                           : __bfloat162float(__ushort_as_bfloat16(v_row[d]));
                    o_reg[c] = fmaf(w, vv, o_reg[c] * alpha);
                }
            }
        };

        for (int kp = k_begin; kp < k_end; ++kp) {
            bool ok = true;
            if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
                const int diff = q_pos - kp;
                ok             = (diff < static_cast<int>(args.window) &&
                      -diff < static_cast<int>(args.window));
            } else if constexpr (Vis == ContextSwaVis::CyclicCausal) {
                const int diff = q_pos - kp;
                ok             = (diff >= 0 && diff < static_cast<int>(args.window));
            }
            if (!ok) { continue; }
            if constexpr (IsPaged) {
                const std::uint32_t lp   = static_cast<std::uint32_t>(kp) >> paged.page_shift;
                const std::uint32_t tip  = static_cast<std::uint32_t>(kp) & paged.page_mask;
                const std::uint64_t poff = resolve_logical_page_offset_any(paged, table_row, lp);
                if (poff == context::kInvalidByteOffset) { continue; }
                const std::size_t srow = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
                const auto* k_row      = reinterpret_cast<const __nv_bfloat16*>(
                                        paged.arena_base + poff + paged.k_data_off) +
                                    srow * D;
                const auto* v_row = reinterpret_cast<const std::uint16_t*>(
                                        paged.arena_base + poff + paged.v_data_off) +
                                    srow * D;
                attend_key(k_row, v_row, paged.v_is_f16);
            } else {
                const std::uint32_t ukp  = static_cast<std::uint32_t>(kp);
                const std::uint32_t slot = ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                attend_key(ring_k_head + static_cast<std::size_t>(slot) * D,
                           ring_v_head + static_cast<std::size_t>(slot) * D, ring.v_is_f16);
            }
        }

        for (int j = j_begin; j < j_end; ++j) {
            const int kpos = batch_pos != nullptr ? batch_pos[j] : (L + j);
            bool ok        = true;
            if constexpr (Vis == ContextSwaVis::PagedFullCausal) {
                ok = (j <= tok);
            } else if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
                const int diff = q_pos - kpos;
                ok = (diff < static_cast<int>(args.window) && -diff < static_cast<int>(args.window));
            } else if constexpr (Vis == ContextSwaVis::CyclicCausal) {
                const int diff = q_pos - kpos;
                ok             = (diff >= 0 && diff < static_cast<int>(args.window));
            }
            if (!ok) { continue; }
            const std::int64_t tbase = (static_cast<std::int64_t>(j) * kv_heads + kv_head) * D;
            attend_key(qk_ptr + tbase, reinterpret_cast<const std::uint16_t*>(qv_ptr + tbase),
                       false);
        }

        if (slice.num_splits == 1) {
            const float inv_l          = l > 0.0F ? (1.0F / l) : 0.0F;
            const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + qh;
            __nv_bfloat16* dst         = out_ptr + row_off * D;
            const __nv_bfloat16* gptr  = gate_base != nullptr ? (gate_base + row_off * D) : nullptr;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) {
                    float val = o_reg[c] * inv_l;
                    if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
                    dst[d] = __float2bfloat16_rn(val);
                }
            }
            if (lse_ptr != nullptr && lane == 0) { lse_ptr[row_off] = natural_lse(m, l); }
        } else {
            const int slot          = slice.partial_base + slice.local_split;
            const std::int64_t prow = partial_row_index(slot, tok, qh, tokens, q_heads, args.split.pool_splits);
            float* dst              = args.partials.acc + prow * D;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) { dst[d] = o_reg[c]; }
            }
            if (lane == 0) {
                args.partials.m[prow] = m;
                args.partials.l[prow] = l;
            }
        }
    }

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
}

template <bool IsPaged, ContextSwaVis Vis>
inline void dispatch_context_swa_split(const ContextSwaLaunchArgs& args,
                                       const PagedKvDeviceDesc& paged,
                                       const CyclicRingDeviceDesc& ring, cudaStream_t stream) {
    const bool simple_math = args.mod.logit_softcap == 0.0F && args.mod.sinks == nullptr &&
                             args.mod.output_gate == nullptr;
    const bool can_mma = simple_math && (!IsPaged || !paged.host_direct) &&
                         sm12x_has_tier1_context_swa_mma(args.geom);
    const bool v_f16 = IsPaged ? paged.v_is_f16 : ring.v_is_f16;

    if (can_mma) {
        const int g      = args.geom.group_size();
        const int rows   = args.tokens * g;
        const int warps  = rows <= 16 ? 1 : (rows <= 32 ? 2 : (rows <= 48 ? 3 : 4));
        const int br     = warps * 16;
        const int qtiles = common::div_up(rows, br);
        const dim3 grid(static_cast<unsigned>(args.geom.kv_heads * qtiles),
                        static_cast<unsigned>(args.split.pool_splits), 1U);
        const dim3 block(static_cast<unsigned>(warps * 32), 1U, 1U);

        auto launch_gw = [&]<int G, int W, bool F16>() {
            if constexpr (IsPaged && W == 4) {
                if (!args.split.uses_partials && qtiles > 1) {
                    context_swa_mma_d128_kernel<IsPaged, Vis, G, W, F16, true>
                        <<<grid, block, 0, stream>>>(args, paged, ring, qtiles);
                    CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            context_swa_mma_d128_kernel<IsPaged, Vis, G, W, F16>
                <<<grid, block, 0, stream>>>(args, paged, ring, qtiles);
            CUDA_CHECK(cudaGetLastError());
        };
        auto launch_g = [&]<int G>() {
            if (v_f16) {
                if (warps == 1) launch_gw.template operator()<G, 1, true>();
                else if (warps == 2) launch_gw.template operator()<G, 2, true>();
                else if (warps == 3) launch_gw.template operator()<G, 3, true>();
                else launch_gw.template operator()<G, 4, true>();
            } else {
                if (warps == 1) launch_gw.template operator()<G, 1, false>();
                else if (warps == 2) launch_gw.template operator()<G, 2, false>();
                else if (warps == 3) launch_gw.template operator()<G, 3, false>();
                else launch_gw.template operator()<G, 4, false>();
            }
        };
        if (g == 3) launch_g.template operator()<3>();
        else if (g == 4) launch_g.template operator()<4>();
        else launch_g.template operator()<8>();

        if (args.split.uses_partials) {
            launch_context_swa_reduce(args, qtiles, br, /*log2_max=*/true, stream);
        }
        return;
    }

    const int qtiles = common::div_up(args.tokens * args.geom.group_size(), 16);
    const dim3 grid(static_cast<unsigned>(args.split.pool_splits),
                    static_cast<unsigned>(args.geom.kv_heads * qtiles), 1U);
    context_swa_general_warp_kernel<IsPaged, Vis>
        <<<grid, 128, 0, stream>>>(args, paged, ring, qtiles);
    CUDA_CHECK(cudaGetLastError());
    if (args.split.uses_partials) {
        launch_context_swa_reduce(args, qtiles, 16, /*log2_max=*/false, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
