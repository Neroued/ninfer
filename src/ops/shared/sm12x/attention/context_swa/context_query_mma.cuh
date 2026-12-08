#pragma once

#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/attention/core/page_accessor.cuh"
#include "ops/shared/sm12x/attention/core/softmax.cuh"
#include "ops/shared/sm12x/attention/core/split_pool_dev.cuh"
#include "ops/shared/sm12x/attention/context_swa/launch.h"
#include "ops/shared/sm12x/primitives/mma.cuh"
#include "ops/shared/sm12x/primitives/pipeline.cuh"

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

__device__ __forceinline__ int seq_visible_tile_count(const ContextSwaLaunchArgs& a, int b) {
    if (a.valid[b] <= 0) { return 0; }
    const int ctx = seq_visible_context_count(a, b);
    const int kt  = a.split.key_tile;
    const int ct  = ctx > 0 ? ((ctx + kt - 1) / kt) : 0;
    return ct > 0 ? ct : 1; // At least 1 active tile for temporary query block when V > 0
}

// Partial layout for persistent pool:
//   slot_row = ((partial_slot * Hkv + kv_head) * Tokens + tok) * GroupSize + g_local
//   Wait: simpler and completely flat across q_tiles:
//   partial_row(slot, q_head, tok) = ((slot * Tokens + tok) * Hq + q_head)
//   Since total partial slots == split.pool_splits, rows <= pool_splits * Tokens * Hq (exact match
//   to compute_partial_workspace_bytes!).
__device__ __forceinline__ std::int64_t partial_row_index(int slot, int tok, int q_head, int tokens,
                                                          int q_heads) {
    return (static_cast<std::int64_t>(slot) * tokens + tok) * q_heads + q_head;
}

// ============================================================================
// Tier 1 SM12x MMA Persistent Engine (D == 128, GroupSize in {3, 4, 8}, KeyBlock == 32)
// Supports both PagedKvDeviceDesc (4B PageOffset256) and CyclicRingDeviceDesc (StateImage),
// both FP16 and BF16 cached V, and all 5 visibility modes via compile-time policy.
// ============================================================================
template <bool IsPaged, ContextSwaVis Vis, int GroupSize, int WarpsPerCta, bool ValueIsF16>
__launch_bounds__(WarpsPerCta * 32, 2) __global__ void context_swa_mma_d128_kernel(
    ContextSwaLaunchArgs args, PagedKvDeviceDesc paged, CyclicRingDeviceDesc ring,
    int q_tiles_per_head) {
    constexpr int D        = 128;
    constexpr int KeyBlock = 32;
    constexpr int Threads  = WarpsPerCta * 32;
    constexpr int Br       = WarpsPerCta * 16;
    constexpr int QKNt     = KeyBlock / 8; // 4
    constexpr int QKKs     = D / 16;       // 8
    constexpr int PVNt     = D / 8;        // 16
    constexpr int PVKs     = KeyBlock / 16; // 2
    constexpr int RowBytes = D * 2;
    constexpr unsigned kFull = 0xffffffffU;

    const int worker_id = static_cast<int>(blockIdx.x);
    const int y_id      = static_cast<int>(blockIdx.y);
    const int kv_head   = y_id / q_tiles_per_head;
    const int q_tile    = y_id - kv_head * q_tiles_per_head;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    __shared__ DeviceSplitPoolSmem pool_smem;

    common::SequenceSplitSlice slice{};
    if (!args.split.uses_partials) {
        if (worker_id >= args.batch) { return; }
        slice.batch        = worker_id;
        slice.local_split  = 0;
        slice.num_splits   = 1;
        slice.partial_base = worker_id;
        slice.tile_begin   = 0;
        slice.tile_end     = seq_visible_tile_count(args, worker_id);
    } else {
        populate_split_pool_smem(pool_smem, args.split, args.batch, tid,
                                 [&](int b) { return seq_visible_tile_count(args, b); });
        slice = common::resolve_pool_worker(pool_smem.tiles, pool_smem.splits, pool_smem.offsets,
                                            args.batch, worker_id);
        if (slice.batch < 0) {
            ninfer::pdl::trigger_dependents();
            return;
        }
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
    const __nv_bfloat16* q_ptr  = args.q + q_batch_off;
    const __nv_bfloat16* qk_ptr = args.query_k + kv_batch_off;
    const __nv_bfloat16* qv_ptr = args.query_v + kv_batch_off;
    __nv_bfloat16* out_ptr      = args.out + q_batch_off;
    float* lse_ptr =
        args.mod.lse_out != nullptr
            ? (args.mod.lse_out + static_cast<std::int64_t>(b) * tokens * q_heads)
            : nullptr;

    // Direct zeroing for empty row when !uses_partials (when uses_partials, reduce handles V == 0)
    if (valid <= 0) {
        if (!args.split.uses_partials) {
            for (int r = tid >> 4; r < Br; r += Threads >> 4) {
                const int gr = row_base + r;
                if (gr >= row_count) { break; }
                const int tok   = gr / GroupSize;
                const int qh    = kv_head * GroupSize + (gr - tok * GroupSize);
                const int sub   = tid & 15;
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
    const int ctx_tiles_all = (ctx_count + KeyBlock - 1) / KeyBlock;

    int ctx_t0    = slice.tile_begin;
    int ctx_t_cnt = (ctx_tiles_all > 0) ? (slice.tile_end - slice.tile_begin) : 0;
    if (ctx_t0 >= ctx_tiles_all) { ctx_t_cnt = 0; }
    else if (ctx_t0 + ctx_t_cnt > ctx_tiles_all) { ctx_t_cnt = ctx_tiles_all - ctx_t0; }

    // Last active split for this sequence also processes the temporary query block [0, valid).
    const bool owns_temp = (slice.local_split == slice.num_splits - 1);
    const int temp_tiles = owns_temp ? ((valid + KeyBlock - 1) / KeyBlock) : 0;
    const int total_iters = ctx_t_cnt + temp_tiles;

    // Bind cyclic record pointers once if cyclic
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

    // Shared memory: 16 KiB total (K: 32x128x2 = 8 KiB, V: 32x128x2 = 8 KiB).
    // Reused once at entry as 64x128x2 Q staging buffer before holding K/V tiles!
    __shared__ __align__(16) __nv_bfloat16 smem_kv[2 * KeyBlock * D];
    __nv_bfloat16* k_s = smem_kv;
    std::uint16_t* v_s = reinterpret_cast<std::uint16_t*>(smem_kv + KeyBlock * D);

    // Stage Q into smem_kv, load af_q into registers permanently.
    for (int chunk = tid; chunk < Br * (D / 8); chunk += Threads) {
        const int r  = chunk / (D / 8);
        const int d  = (chunk - r * (D / 8)) * 8;
        const int gr = row_base + r;
        const int tok = gr < row_count ? (gr / GroupSize) : tokens;
        const int qh  = gr < row_count ? (kv_head * GroupSize + (gr - tok * GroupSize)) : 0;
        const bool live = (gr < row_count) && (tok < valid);
        const __nv_bfloat16* src =
            q_ptr + (static_cast<std::int64_t>(live ? tok : 0) * q_heads + (live ? qh : 0)) * D + d;
        __nv_bfloat16* dst = &smem_kv[r * D + common::swizzle_xor_64(r, d)];
        common::cp_async_zfill<16, Cache::cg>(dst, src, live ? 16 : 0);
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

    const int row0  = warp_r0 + gid;
    const int row1  = row0 + 8;
    const int gr0   = row_base + row0;
    const int gr1   = row_base + row1;
    const int tok0  = gr0 < row_count ? (gr0 / GroupSize) : tokens;
    const int tok1  = gr1 < row_count ? (gr1 / GroupSize) : tokens;
    const bool live0 = (gr0 < row_count) && (tok0 < valid);
    const bool live1 = (gr1 < row_count) && (tok1 < valid);

    const std::int32_t* batch_pos =
        args.anchor_is_positions ? (args.anchor + static_cast<std::int64_t>(b) * tokens) : nullptr;
    const int q_pos0 = live0 ? (batch_pos != nullptr ? batch_pos[tok0] : (L + tok0)) : 0;
    const int q_pos1 = live1 ? (batch_pos != nullptr ? batch_pos[tok1] : (L + tok1)) : 0;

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

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0F, l1 = 0.0F;

    auto stage_k_iter = [&](int iter) {
        const bool is_temp = (iter >= ctx_t_cnt);
        constexpr int VecsPerRow = D / 8;
        if (is_temp) {
            const int t_off = (iter - ctx_t_cnt) * KeyBlock;
            const int vcnt  = min(KeyBlock, valid - t_off);
            for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                const int r    = chunk / VecsPerRow;
                const int d    = (chunk - r * VecsPerRow) * 8;
                const bool ok  = r < vcnt;
                const int tcol = ok ? (t_off + r) : 0;
                const __nv_bfloat16* src =
                    qk_ptr + (static_cast<std::int64_t>(tcol) * kv_heads + kv_head) * D + d;
                common::cp_async_zfill<16, Cache::cg>(&k_s[r * D + common::swizzle_xor_64(r, d)],
                                                      src, ok ? 16 : 0);
            }
        } else {
            const int key0 = ctx_start + (ctx_t0 + iter) * KeyBlock;
            const int vcnt = min(KeyBlock, L - key0);
            if constexpr (IsPaged) {
                // Tile may cross page boundary only if ctx_start isn't aligned (never for PagedFull
                // where ctx_start == 0), still handle per-row page safely with fast path.
                const std::uint32_t p0 = static_cast<std::uint32_t>(key0) >> paged.page_shift;
                const std::uint32_t p1 =
                    static_cast<std::uint32_t>(key0 + vcnt - 1) >> paged.page_shift;
                const std::uint64_t off0 =
                    resolve_local_page_offset<false, false>(paged, table_row, p0);
                const std::uint64_t off1 =
                    (p1 == p0) ? off0 : resolve_local_page_offset<false, false>(paged, table_row, p1);
                for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                    const int r   = chunk / VecsPerRow;
                    const int d   = (chunk - r * VecsPerRow) * 8;
                    const bool ok = r < vcnt;
                    const int kp  = ok ? (key0 + r) : key0;
                    const std::uint32_t lp  = static_cast<std::uint32_t>(kp) >> paged.page_shift;
                    const std::uint32_t tip = static_cast<std::uint32_t>(kp) & paged.page_mask;
                    const std::uint64_t poff = (lp == p0) ? off0 : off1;
                    const std::size_t slot_row =
                        static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
                    const __nv_bfloat16* src =
                        reinterpret_cast<const __nv_bfloat16*>(paged.arena_base + poff +
                                                               paged.k_data_off) +
                        slot_row * D + d;
                    common::cp_async_zfill<16, Cache::cg>(
                        &k_s[r * D + common::swizzle_xor_64(r, d)], src, ok ? 16 : 0);
                }
            } else {
                for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                    const int r   = chunk / VecsPerRow;
                    const int d   = (chunk - r * VecsPerRow) * 8;
                    const bool ok = r < vcnt;
                    const std::uint32_t kp = static_cast<std::uint32_t>(ok ? (key0 + r) : 0);
                    const std::uint32_t slot =
                        ring.cap_mask ? (kp & ring.cap_mask) : (kp % ring.capacity);
                    const __nv_bfloat16* src =
                        ring_k_head + static_cast<std::size_t>(slot) * D + d;
                    common::cp_async_zfill<16, Cache::cg>(
                        &k_s[r * D + common::swizzle_xor_64(r, d)], src, ok ? 16 : 0);
                }
            }
        }
        common::cp_commit();
    };

    auto stage_v_iter = [&](int iter) {
        const bool is_temp = (iter >= ctx_t_cnt);
        constexpr int VecsPerRow = D / 8;
        if (is_temp) {
            const int t_off = (iter - ctx_t_cnt) * KeyBlock;
            const int vcnt  = min(KeyBlock, valid - t_off);
            for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                const int r    = chunk / VecsPerRow;
                const int d    = (chunk - r * VecsPerRow) * 8;
                const bool ok  = r < vcnt;
                const int tcol = ok ? (t_off + r) : 0;
                const __nv_bfloat16* src =
                    qv_ptr + (static_cast<std::int64_t>(tcol) * kv_heads + kv_head) * D + d;
                std::uint16_t* dst = &v_s[r * D + common::swizzle_xor_64(r, d)];
                if constexpr (ValueIsF16) {
                    const int4 val = ok ? bf16x8_to_f16x8(common::load_vec<int4>(src))
                                        : make_int4(0, 0, 0, 0);
                    common::store_vec(dst, val);
                } else {
                    common::cp_async_zfill<16, Cache::cg>(dst, src, ok ? 16 : 0);
                }
            }
            if constexpr (!ValueIsF16) { common::cp_commit(); }
        } else {
            const int key0 = ctx_start + (ctx_t0 + iter) * KeyBlock;
            const int vcnt = min(KeyBlock, L - key0);
            if constexpr (IsPaged) {
                const std::uint32_t p0 = static_cast<std::uint32_t>(key0) >> paged.page_shift;
                const std::uint32_t p1 =
                    static_cast<std::uint32_t>(key0 + vcnt - 1) >> paged.page_shift;
                const std::uint64_t off0 =
                    resolve_local_page_offset<false, false>(paged, table_row, p0);
                const std::uint64_t off1 =
                    (p1 == p0) ? off0 : resolve_local_page_offset<false, false>(paged, table_row, p1);
                for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                    const int r   = chunk / VecsPerRow;
                    const int d   = (chunk - r * VecsPerRow) * 8;
                    const bool ok = r < vcnt;
                    const int kp  = ok ? (key0 + r) : key0;
                    const std::uint32_t lp  = static_cast<std::uint32_t>(kp) >> paged.page_shift;
                    const std::uint32_t tip = static_cast<std::uint32_t>(kp) & paged.page_mask;
                    const std::uint64_t poff = (lp == p0) ? off0 : off1;
                    const std::size_t slot_row =
                        static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
                    const std::uint16_t* src =
                        reinterpret_cast<const std::uint16_t*>(paged.arena_base + poff +
                                                               paged.v_data_off) +
                        slot_row * D + d;
                    common::cp_async_zfill<16, Cache::cg>(
                        &v_s[r * D + common::swizzle_xor_64(r, d)], src, ok ? 16 : 0);
                }
            } else {
                for (int chunk = tid; chunk < KeyBlock * VecsPerRow; chunk += Threads) {
                    const int r   = chunk / VecsPerRow;
                    const int d   = (chunk - r * VecsPerRow) * 8;
                    const bool ok = r < vcnt;
                    const std::uint32_t kp = static_cast<std::uint32_t>(ok ? (key0 + r) : 0);
                    const std::uint32_t slot =
                        ring.cap_mask ? (kp & ring.cap_mask) : (kp % ring.capacity);
                    const std::uint16_t* src =
                        ring_v_head + static_cast<std::size_t>(slot) * D + d;
                    common::cp_async_zfill<16, Cache::cg>(
                        &v_s[r * D + common::swizzle_xor_64(r, d)], src, ok ? 16 : 0);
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

    if (total_iters > 0) { stage_k_iter(0); }

    const float scale = args.mod.scale;
    for (int iter = 0; iter < total_iters; ++iter) {
        const bool is_temp = (iter >= ctx_t_cnt);
        const int key0 =
            is_temp ? ((iter - ctx_t_cnt) * KeyBlock) : (ctx_start + (ctx_t0 + iter) * KeyBlock);
        const int vcnt = is_temp ? min(KeyBlock, valid - key0) : min(KeyBlock, L - key0);

        common::cp_wait<0>();
        __syncthreads();

        stage_v_iter(iter);

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
        }
#pragma unroll
        for (int ks = 0; ks < QKKs; ++ks) {
            const unsigned ck = static_cast<unsigned>(ks << 5);
            unsigned bf[QKNt][2];
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                common::ldmatrix_x4(
                    bf[nt2][0], bf[nt2][1], bf[nt2 + 1][0], bf[nt2 + 1][1],
                    common::swizzle_xor_address(
                        k_lane_base + static_cast<unsigned>(nt2 * 8 * RowBytes), ck, k_as, k_r));
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                common::mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3],
                                 af_q[ks][0], af_q[ks][1], af_q[ks][2], af_q[ks][3], bf[nt][0],
                                 bf[nt][1]);
            }
        }

        float block_m0 = -CUDART_INF_F, block_m1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int c0 = nt * 8 + lid * 2;
            const int c1 = c0 + 1;
            const int kcol0 = key0 + c0;
            const int kcol1 = key0 + c1;
            const int kpos0 = is_temp ? (batch_pos != nullptr && c0 < vcnt ? batch_pos[kcol0] : (L + kcol0))
                                      : kcol0;
            const int kpos1 = is_temp ? (batch_pos != nullptr && c1 < vcnt ? batch_pos[kcol1] : (L + kcol1))
                                      : kcol1;
            const bool a00 = live0 && (c0 < vcnt) && allow_key(is_temp, tok0, q_pos0, kcol0, kpos0);
            const bool a01 = live0 && (c1 < vcnt) && allow_key(is_temp, tok0, q_pos0, kcol1, kpos1);
            const bool a10 = live1 && (c0 < vcnt) && allow_key(is_temp, tok1, q_pos1, kcol0, kpos0);
            const bool a11 = live1 && (c1 < vcnt) && allow_key(is_temp, tok1, q_pos1, kcol1, kpos1);
            score[nt][0] = a00 ? (score[nt][0] * scale) : -CUDART_INF_F;
            score[nt][1] = a01 ? (score[nt][1] * scale) : -CUDART_INF_F;
            score[nt][2] = a10 ? (score[nt][2] * scale) : -CUDART_INF_F;
            score[nt][3] = a11 ? (score[nt][3] * scale) : -CUDART_INF_F;
            block_m0     = fmaxf(block_m0, fmaxf(score[nt][0], score[nt][1]));
            block_m1     = fmaxf(block_m1, fmaxf(score[nt][2], score[nt][3]));
        }
        block_m0 = common::warp_max<4>(block_m0, kFull);
        block_m1 = common::warp_max<4>(block_m1, kFull);

        const float next_m0 = fmaxf(m0, block_m0);
        const float next_m1 = fmaxf(m1, block_m1);
        const float alpha0  = (isfinite(m0) && isfinite(next_m0))
                                  ? common::exp2_approx((m0 - next_m0) * common::kLog2E)
                                  : 0.0F;
        const float alpha1  = (isfinite(m1) && isfinite(next_m1))
                                  ? common::exp2_approx((m1 - next_m1) * common::kLog2E)
                                  : 0.0F;

        unsigned p_frag[PVKs][4];
        float bsum0 = 0.0F, bsum1 = 0.0F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = isfinite(score[nt][0])
                                  ? common::exp2_approx((score[nt][0] - next_m0) * common::kLog2E)
                                  : 0.0F;
            const float p01 = isfinite(score[nt][1])
                                  ? common::exp2_approx((score[nt][1] - next_m0) * common::kLog2E)
                                  : 0.0F;
            const float p10 = isfinite(score[nt][2])
                                  ? common::exp2_approx((score[nt][2] - next_m1) * common::kLog2E)
                                  : 0.0F;
            const float p11 = isfinite(score[nt][3])
                                  ? common::exp2_approx((score[nt][3] - next_m1) * common::kLog2E)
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

        if (!(is_temp && ValueIsF16)) { common::cp_wait<0>(); }
        __syncthreads();

        if (iter + 1 < total_iters) { stage_k_iter(iter + 1); }

#pragma unroll
        for (int ks = 0; ks < PVKs; ++ks) {
            const unsigned v_row_base = v_lane_base + static_cast<unsigned>(ks * 16 * RowBytes);
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                unsigned vb0 = 0, vb1 = 0;
                common::ldmatrix_x2_t(
                    vb0, vb1,
                    common::swizzle_xor_address(v_row_base, static_cast<unsigned>(n * 16), v_as,
                                                v_r));
                if constexpr (ValueIsF16) {
                    common::mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], p_frag[ks][0],
                                    p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                } else {
                    common::mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], p_frag[ks][0],
                                     p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], vb0, vb1);
                }
            }
        }
    }

    l0 = common::warp_sum<4>(l0, kFull);
    l1 = common::warp_sum<4>(l1, kFull);

    auto write_row = [&](int gr, int tok, bool live, float m, float l, int half_idx) {
        if (gr >= row_count) { return; }
        const int qh = kv_head * GroupSize + (gr - tok * GroupSize);
        if (slice.num_splits == 1) {
            // Direct write path: zero partial traffic, also zero inert tail i >= valid!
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
            const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const float v0 = (half_idx == 0 ? acc[n][0] : acc[n][2]) * inv_l;
                const float v1 = (half_idx == 0 ? acc[n][1] : acc[n][3]) * inv_l;
                common::store_vec(dst + n * 8 + lid * 2, common::pack_bf16x2(v0, v1));
            }
            if (lse_ptr != nullptr && lid == 0) {
                lse_ptr[static_cast<std::int64_t>(tok) * q_heads + qh] = natural_lse(m, l);
            }
        } else if (live) {
            // Split partial write path
            const int slot = slice.partial_base + slice.local_split;
            const std::int64_t prow = partial_row_index(slot, tok, qh, tokens, q_heads);
            float* dst              = args.partials.acc + prow * D;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d0   = n * 8 + lid * 2;
                const float v0 = half_idx == 0 ? acc[n][0] : acc[n][2];
                const float v1 = half_idx == 0 ? acc[n][1] : acc[n][3];
                common::store_vec(dst + d0, make_float2(v0, v1));
            }
            if (lid == 0) {
                args.partials.m[prow] = m;
                args.partials.l[prow] = l;
            }
        }
    };

    write_row(gr0, tok0, live0, m0, l0, 0);
    write_row(gr1, tok1, live1, m1, l1, 1);

    if (args.split.uses_partials) { ninfer::pdl::trigger_dependents(); }
}

// ============================================================================
// Tier 2 General Persistent Warp Engine (arbitrary D, GQA, HostDirect, Softcap/Sinks/Gate)
// ============================================================================
template <bool IsPaged, ContextSwaVis Vis>
__global__ void context_swa_general_warp_kernel(ContextSwaLaunchArgs args, PagedKvDeviceDesc paged,
                                                CyclicRingDeviceDesc ring, int q_tiles_per_head) {
    constexpr int kWarpsPerBlock = 4;
    const int worker_id = static_cast<int>(blockIdx.x);
    const int y_id      = static_cast<int>(blockIdx.y);
    const int kv_head   = y_id / q_tiles_per_head;
    const int q_tile    = y_id - kv_head * q_tiles_per_head;
    const int tid       = static_cast<int>(threadIdx.x);
    const int warp      = tid >> 5;
    const int lane      = tid & 31;

    __shared__ DeviceSplitPoolSmem pool_smem;

    common::SequenceSplitSlice slice{};
    if (!args.split.uses_partials) {
        if (worker_id >= args.batch) { return; }
        slice.batch        = worker_id;
        slice.local_split  = 0;
        slice.num_splits   = 1;
        slice.partial_base = worker_id;
        slice.tile_begin   = 0;
        slice.tile_end     = seq_visible_tile_count(args, worker_id);
    } else {
        populate_split_pool_smem(pool_smem, args.split, args.batch, tid,
                                 [&](int b) { return seq_visible_tile_count(args, b); });
        slice = common::resolve_pool_worker(pool_smem.tiles, pool_smem.splits, pool_smem.offsets,
                                            args.batch, worker_id);
        if (slice.batch < 0) {
            ninfer::pdl::trigger_dependents();
            return;
        }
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
    const __nv_bfloat16* q_ptr  = args.q + q_batch_off;
    const __nv_bfloat16* qk_ptr = args.query_k + kv_batch_off;
    const __nv_bfloat16* qv_ptr = args.query_v + kv_batch_off;
    __nv_bfloat16* out_ptr      = args.out + q_batch_off;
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
                const int tok = gr / group_size;
                const int qh  = kv_head * group_size + (gr - tok * group_size);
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
    const int ctx_tiles_all = (ctx_count + key_tile - 1) / key_tile;
    const int t0            = slice.tile_begin;
    const int t1            = min(slice.tile_end, ctx_tiles_all);
    const int k_begin       = ctx_start + t0 * key_tile;
    const int k_end         = (t0 < t1) ? min(L, ctx_start + t1 * key_tile) : k_begin;
    const bool owns_temp    = (slice.local_split == slice.num_splits - 1);

    const std::int32_t table_row = IsPaged ? args.tbl_rows[b] : 0;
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
        const int tok  = gr / group_size;
        const int qh   = kv_head * group_size + (gr - tok * group_size);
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
        // Only split 0 includes the attention sink logit (avoid double-counting across splits!)
        float m = (slice.local_split == 0) ? load_sink_logit(args.mod, qh) : -CUDART_INF_F;
        float l = isfinite(m) ? 1.0F : 0.0F;
        const int q_pos = batch_pos != nullptr ? batch_pos[tok] : (L + tok);

        auto attend_key = [&](const __nv_bfloat16* k_row, const std::uint16_t* v_row, bool v_f16) {
            float dot = 0.0F;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int d = c * 32 + lane;
                if (d < D) { dot = fmaf(q_reg[c], __bfloat162float(k_row[d]), dot); }
            }
            dot = common::warp_sum<32>(dot);
            const float s = apply_softcap_if(dot * args.mod.scale, args.mod.logit_softcap);
            const float next_m = fmaxf(m, s);
            const float alpha  = isfinite(m) ? expf(m - next_m) : 0.0F;
            const float w      = expf(s - next_m);
            l = fmaf(l, alpha, w);
            m = next_m;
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

        // Historical context keys
        for (int kp = k_begin; kp < k_end; ++kp) {
            bool ok = true;
            if constexpr (Vis == ContextSwaVis::CyclicSymmetric ||
                          Vis == ContextSwaVis::CyclicCausal) {
                const int diff = q_pos - kp;
                ok = (diff >= 0 && diff < static_cast<int>(args.window));
            }
            if (!ok) { continue; }
            if constexpr (IsPaged) {
                const std::uint32_t lp = static_cast<std::uint32_t>(kp) >> paged.page_shift;
                const std::uint32_t tip = static_cast<std::uint32_t>(kp) & paged.page_mask;
                const std::uint64_t poff = resolve_logical_page_offset_any(paged, table_row, lp);
                if (poff == context::kInvalidByteOffset) { continue; }
                const std::size_t srow = static_cast<std::size_t>(kv_head) * paged.block_tokens + tip;
                const auto* k_row = reinterpret_cast<const __nv_bfloat16*>(paged.arena_base + poff +
                                                                           paged.k_data_off) +
                                    srow * D;
                const auto* v_row = reinterpret_cast<const std::uint16_t*>(paged.arena_base + poff +
                                                                           paged.v_data_off) +
                                    srow * D;
                attend_key(k_row, v_row, paged.v_is_f16);
            } else {
                const std::uint32_t ukp = static_cast<std::uint32_t>(kp);
                const std::uint32_t slot =
                    ring.cap_mask ? (ukp & ring.cap_mask) : (ukp % ring.capacity);
                attend_key(ring_k_head + static_cast<std::size_t>(slot) * D,
                           ring_v_head + static_cast<std::size_t>(slot) * D, ring.v_is_f16);
            }
        }

        // Temporary query block keys [0, valid)
        if (owns_temp) {
            for (int j = 0; j < valid; ++j) {
                const int kpos = batch_pos != nullptr ? batch_pos[j] : (L + j);
                bool ok = true;
                if constexpr (Vis == ContextSwaVis::PagedFullCausal) {
                    ok = (j <= tok);
                } else if constexpr (Vis == ContextSwaVis::CyclicSymmetric) {
                    const int diff = q_pos - kpos;
                    ok = (diff < static_cast<int>(args.window) &&
                          -diff < static_cast<int>(args.window));
                } else if constexpr (Vis == ContextSwaVis::CyclicCausal) {
                    const int diff = q_pos - kpos;
                    ok = (diff >= 0 && diff < static_cast<int>(args.window));
                }
                if (!ok) { continue; }
                const std::int64_t tbase = (static_cast<std::int64_t>(j) * kv_heads + kv_head) * D;
                attend_key(qk_ptr + tbase,
                           reinterpret_cast<const std::uint16_t*>(qv_ptr + tbase), false);
            }
        }

        if (slice.num_splits == 1) {
            const float inv_l = l > 0.0F ? (1.0F / l) : 0.0F;
            const std::int64_t row_off = static_cast<std::int64_t>(tok) * q_heads + qh;
            __nv_bfloat16* dst = out_ptr + row_off * D;
            const __nv_bfloat16* gptr = gate_base != nullptr ? (gate_base + row_off * D) : nullptr;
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
            const int slot = slice.partial_base + slice.local_split;
            const std::int64_t prow = partial_row_index(slot, tok, qh, tokens, q_heads);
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
    const bool can_mma = simple_math && args.geom.head_dim == 128 &&
                         (!IsPaged || !paged.host_direct) &&
                         (args.geom.group_size() == 3 || args.geom.group_size() == 4 ||
                          args.geom.group_size() == 8);
    const bool v_f16 = IsPaged ? paged.v_is_f16 : ring.v_is_f16;

    if (can_mma) {
        const int g     = args.geom.group_size();
        const int rows  = args.tokens * g;
        const int warps = rows <= 16 ? 1 : (rows <= 32 ? 2 : (rows <= 48 ? 3 : 4));
        const int br    = warps * 16;
        const int qtiles = common::div_up(rows, br);
        const dim3 grid(static_cast<unsigned>(args.split.pool_splits),
                        static_cast<unsigned>(args.geom.kv_heads * qtiles), 1U);
        const dim3 block(static_cast<unsigned>(warps * 32), 1U, 1U);

        auto launch_gw = [&]<int G, int W, bool F16>() {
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
            launch_context_swa_reduce(args, qtiles, br, stream);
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
        launch_context_swa_reduce(args, qtiles, 16, stream);
    }
}

} // namespace ninfer::ops::sm12x_attn
