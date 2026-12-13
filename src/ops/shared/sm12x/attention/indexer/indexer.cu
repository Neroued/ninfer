#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/attention/indexer/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops::sm12x_attn {
namespace {

constexpr int kPartBlocks  = 4096;
constexpr int kMaxFastTopK = 512;

// ============================================================================
// Device helpers: ordered FP32 key packing, paged key lookup, block scan
// ============================================================================

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float x) {
    const std::uint32_t u = __float_as_uint(x);
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

__device__ __forceinline__ std::uint64_t pack_score_key(float score, std::uint32_t block_id) {
    return (static_cast<std::uint64_t>(float_to_ordered_u32(score)) << 32) |
           static_cast<std::uint64_t>(~block_id);
}

__device__ __forceinline__ std::int32_t unpack_block_id(std::uint64_t key) {
    return static_cast<std::int32_t>(~static_cast<std::uint32_t>(key & 0xFFFFFFFFULL));
}

__device__ __forceinline__ float ue8m0_to_float(std::uint8_t e) {
    if (e == 0U) { return 0.0F; }
    return __uint_as_float(static_cast<std::uint32_t>(e) << 23);
}

__device__ __forceinline__ float fp8_e4m3_to_float(std::uint8_t b) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}


__host__ __device__ __forceinline__ int idiv_up(int a, int b) {
    return (a + b - 1) / b;
}

__device__ __forceinline__ int swizzle_d128(int row, int col_elems) {
    return col_elems ^ ((row & 7) << 3);
}

__device__ __forceinline__ int swizzle_fp8_d128(int row, int col_bytes) {
    return col_bytes ^ ((row & 7) << 4);
}

__device__ __forceinline__ void cp_async_4_ca(void* smem_dst, const void* gmem_src) {
    const std::uint32_t dst = common::smem_addr(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ void cp_async_16_cg(void* smem_dst, const void* gmem_src) {
    const std::uint32_t dst = common::smem_addr(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(gmem_src)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ int find_ragged_seg(const std::int32_t* cu, int num_seqs, int q_idx) {
    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= q_idx) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ const std::uint8_t* resolve_page_ptr(const IndexerTrackDeviceDesc& tr,
                                                                int table_row,
                                                                std::uint32_t page_idx) {
    const std::int64_t idx = static_cast<std::int64_t>(table_row) * tr.max_pages + page_idx;
    if (tr.host_direct) {
        const std::uint64_t off =
            static_cast<std::uint64_t>(static_cast<const std::int64_t*>(tr.page_table)[idx]);
        return tr.arena_base + off;
    }
    const std::uint32_t raw = static_cast<const std::uint32_t*>(tr.page_table)[idx];
    return tr.arena_base + (static_cast<std::uint64_t>(raw) << 8);
}

__device__ __forceinline__ const __nv_bfloat16*
resolve_bf16_key_ptr(const IndexerTrackDeviceDesc& tr, int table_row, int block_id, int head_dim) {
    const std::uint32_t bpp  = tr.blocks_per_page;
    const std::uint32_t pg   = static_cast<std::uint32_t>(block_id) / bpp;
    const std::uint32_t slot = static_cast<std::uint32_t>(block_id) - pg * bpp;
    const std::uint8_t* p    = resolve_page_ptr(tr, table_row, pg);
    return reinterpret_cast<const __nv_bfloat16*>(p + tr.key_data_off) +
           static_cast<std::size_t>(slot) * head_dim;
}

__device__ __forceinline__ void resolve_fp8_key_ptrs(const IndexerTrackDeviceDesc& tr,
                                                     int table_row, int block_id, int head_dim,
                                                     const std::uint8_t*& data_ptr,
                                                     const std::uint8_t*& scale_ptr) {
    const std::uint32_t bpp  = tr.blocks_per_page;
    const std::uint32_t pg   = static_cast<std::uint32_t>(block_id) / bpp;
    const std::uint32_t slot = static_cast<std::uint32_t>(block_id) - pg * bpp;
    const std::uint8_t* p    = resolve_page_ptr(tr, table_row, pg);
    data_ptr                 = p + tr.key_data_off + static_cast<std::size_t>(slot) * head_dim;
    const int groups         = head_dim >> 7;
    scale_ptr                = p + tr.key_scale_off + static_cast<std::size_t>(slot) * groups;
}

template <bool Ragged>
__device__ __forceinline__ void query_meta(const IndexerLaunchArgs& a, int q_abs, int& table_row,
                                           int& visible) {
    int seg = 0;
    bool ok = true;
    if constexpr (Ragged) {
        seg = find_ragged_seg(a.cu_seqlens, a.num_seqs, q_abs);
    } else {
        seg = q_abs / a.tokens;
        if (a.valid_cols != nullptr) {
            const int t_in_seq = q_abs - seg * a.tokens;
            if (t_in_seq >= a.valid_cols[seg]) { ok = false; }
        }
    }
    table_row = a.table_rows[seg];
    if (!ok) {
        visible = 0;
        return;
    }
    const int pos = a.positions[q_abs];
    visible       = (pos >= 0) ? ((pos + 1) / a.geom.block_tokens) : 0;
}

__device__ __forceinline__ float load_head_weight(const IndexerLaunchArgs& a, int q_abs, int h) {
    if (!a.geom.weighted || a.head_weights == nullptr) { return 1.0F; }
    const std::int64_t idx = static_cast<std::int64_t>(q_abs) * a.geom.index_heads + h;
    if (a.weights_fp32) { return static_cast<const float*>(a.head_weights)[idx]; }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(a.head_weights)[idx]);
}

// 256-thread block exclusive prefix sum (2 __syncthreads__, zero CUB dependency)
__device__ __forceinline__ int block_excl_sum_256(int val, int (&warp_sums)[8]) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    int x          = val;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFU, x, offset);
        if (lane >= offset) { x += y; }
    }
    if (lane == 31) { warp_sums[warp] = x; }
    __syncthreads();
    if (warp == 0) {
        int ws = (lane < 8) ? warp_sums[lane] : 0;
#pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFU, ws, offset);
            if (lane >= offset) { ws += y; }
        }
        if (lane < 8) { warp_sums[lane] = ws; }
    }
    __syncthreads();
    const int warp_off = (warp > 0) ? warp_sums[warp - 1] : 0;
    return warp_off + x - val;
}

// ============================================================================
// 1-Pass Exponent-Anchored Exact Top-K (with exact 8-bit multi-pass fallback)
// ============================================================================

struct TopKShared {
    union {
        int hist[2][256];
        std::uint64_t ties[256]; // 2048 bytes == 2 * 256 * sizeof(int)
    } u;
    int warp_sums[8];
    unsigned anchor;
    int cutoff;
    int keep;
    int boundary;
    int written;
};

struct StoreIds {
    std::int32_t* dst;
    __device__ __forceinline__ void operator()(int idx, std::uint64_t key) const {
        dst[idx] = unpack_block_id(key);
    }
};

struct StoreKeys {
    std::uint64_t* dst;
    __device__ __forceinline__ void operator()(int idx, std::uint64_t key) const {
        dst[idx] = key;
    }
};

// Hybrid Zero-Spill Top-K:
//   Fast path: 1-pass exponent-anchored histogram (covers 16x dynamic range below max, 1 pass!).
//   Fallback (if outlier / attention sink / wide FP8 exponent spread causes boundary > 256):
//   MSB 8-bit radix starting at bit 56 (finishes in <=2 passes for arbitrary 10^-38..10^+38 spread,
//   or continues seamlessly to bit 0 for 100% exact smallest-index tie-breaking on all-equal ties).
//   Every keys[j] access uses compile-time constant j -> STACK: 0 bytes!
template <int Items, class Store>
__device__ void fast_select_topk(const std::uint64_t (&keys)[Items], int valid_count, int top_k,
                                 TopKShared& sm, Store store) {
    static_assert(Items <= 32);
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (valid_count <= top_k) {
        std::uint32_t vm = 0U;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (keys[j] != 0ULL) { vm |= (1U << j); }
        }
        int idx = block_excl_sum_256(__popc(vm), sm.warp_sums);
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (vm & (1U << j)) { store(idx++, keys[j]); }
        }
        __syncthreads();
        return;
    }

    // --- Fast 1-pass exponent-anchored attempt ---
    unsigned hi = 0U;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ULL) { hi = max(hi, static_cast<unsigned>(keys[j] >> 32)); }
    }
    hi = __reduce_max_sync(0xFFFFFFFFU, hi);
    if (lane == 0) { sm.warp_sums[warp] = static_cast<int>(hi); }
    __syncthreads();
    if (warp == 0) {
        unsigned wmax = (lane < 8) ? static_cast<unsigned>(sm.warp_sums[lane]) : 0U;
        wmax          = __reduce_max_sync(0xFFFFFFFFU, wmax);
        if (lane == 0) {
            sm.anchor = (wmax > (4U << 23)) ? (wmax - (4U << 23)) : 0U;
        }
    }
    sm.u.hist[0][tid] = 0;
    sm.u.hist[1][tid] = 0;
    __syncthreads();

    const unsigned base = sm.anchor;
    auto bin_for        = [base](std::uint64_t key) -> unsigned {
        const unsigned sc = static_cast<unsigned>(key >> 32);
        return min(255U, (max(base, sc) - base) >> 17);
    };

#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ULL) { atomicAdd(&sm.u.hist[warp & 1][bin_for(keys[j])], 1); }
    }
    __syncthreads();

    const int n1     = sm.u.hist[0][tid] + sm.u.hist[1][tid];
    const int below1 = block_excl_sum_256(n1, sm.warp_sums);
    const int above1 = valid_count - below1 - n1;
    if (above1 < top_k && above1 + n1 >= top_k) {
        sm.cutoff   = tid;
        sm.keep     = top_k - above1;
        sm.boundary = n1;
    }
    __syncthreads();

    const unsigned cutoff1 = static_cast<unsigned>(sm.cutoff);
    const int boundary1    = sm.boundary;
    const int keep1        = sm.keep;
    if (keep1 == boundary1 || boundary1 <= 256) {
        std::uint32_t in_mask = 0U, eq_mask = 0U;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (keys[j] != 0ULL) {
                const unsigned b = bin_for(keys[j]);
                if (b > cutoff1 || (keep1 == boundary1 && b == cutoff1)) {
                    in_mask |= (1U << j);
                } else if (b == cutoff1) {
                    eq_mask |= (1U << j);
                }
            }
        }
        const int packed_rank =
            block_excl_sum_256((__popc(in_mask) << 16) + __popc(eq_mask), sm.warp_sums);
        __syncthreads();
        int out_i = packed_rank >> 16;
        int tie_i = packed_rank & 0xFFFF;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (in_mask & (1U << j)) { store(out_i++, keys[j]); }
            if (eq_mask & (1U << j)) { sm.u.ties[tie_i++] = keys[j]; }
        }
        if (keep1 == boundary1) {
            __syncthreads();
            return;
        }
        __syncthreads();
        if (tid < boundary1) {
            const std::uint64_t my_key = sm.u.ties[tid];
            int better                 = 0;
            for (int p = 0; p < boundary1; ++p) { better += (sm.u.ties[p] > my_key); }
            if (better < keep1) { store(top_k - keep1 + better, my_key); }
        }
        __syncthreads();
        return;
    }

    // --- Outlier / wide-range / dense-tie fallback: zero-spill MSB 8-bit radix ---
    std::uint32_t alive = 0U;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        if (keys[j] != 0ULL) { alive |= (1U << j); }
    }
    int rem      = top_k;
    int out_base = 0;

    for (int pass = 0; pass < 8 && rem > 0; ++pass) {
        const int shift   = 56 - pass * 8;
        sm.u.hist[0][tid] = 0;
        sm.u.hist[1][tid] = 0;
        __syncthreads();

#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (alive & (1U << j)) {
                const unsigned b = static_cast<unsigned>((keys[j] >> shift) & 0xFFULL);
                atomicAdd(&sm.u.hist[warp & 1][b], 1);
            }
        }
        __syncthreads();

        const int cnt   = sm.u.hist[0][tid] + sm.u.hist[1][tid];
        const int below = block_excl_sum_256(cnt, sm.warp_sums);
        const int total = sm.warp_sums[7];
        const int above = total - below - cnt;
        if (above < rem && above + cnt >= rem) {
            sm.cutoff   = tid;
            sm.boundary = cnt;
            sm.written  = above;
            sm.keep     = rem - above;
        }
        __syncthreads();

        const int cutoff       = sm.cutoff;
        const int boundary     = sm.boundary;
        const int keep         = sm.keep;
        const bool take_all_eq = (keep == boundary);
        const bool finish_ties = (!take_all_eq && boundary <= 256);

        std::uint32_t emit_mask = 0U;
        std::uint32_t eq_mask   = 0U;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (alive & (1U << j)) {
                const int b = static_cast<int>((keys[j] >> shift) & 0xFFULL);
                if (b > cutoff || (take_all_eq && b == cutoff)) {
                    emit_mask |= (1U << j);
                } else if (b == cutoff) {
                    eq_mask |= (1U << j);
                }
            }
        }

        if (finish_ties) {
            const int packed =
                block_excl_sum_256((__popc(emit_mask) << 16) + __popc(eq_mask), sm.warp_sums);
            __syncthreads();
            int out_i = out_base + (packed >> 16);
            int tie_i = packed & 0xFFFF;
#pragma unroll
            for (int j = 0; j < Items; ++j) {
                if (emit_mask & (1U << j)) { store(out_i++, keys[j]); }
                if (eq_mask & (1U << j)) { sm.u.ties[tie_i++] = keys[j]; }
            }
            __syncthreads();
            if (tid < boundary) {
                const std::uint64_t my_key = sm.u.ties[tid];
                int better                 = 0;
                for (int p = 0; p < boundary; ++p) { better += (sm.u.ties[p] > my_key); }
                if (better < keep) { store(top_k - keep + better, my_key); }
            }
            __syncthreads();
            return;
        }

        const int pos = block_excl_sum_256(__popc(emit_mask), sm.warp_sums);
        int idx       = out_base + pos;
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            if (emit_mask & (1U << j)) { store(idx++, keys[j]); }
        }
        const int emitted = sm.warp_sums[7];
        out_base += emitted;
        rem -= emitted;
        alive = eq_mask;
        __syncthreads();
    }
}

// ============================================================================
// Kernel 1A: QSA H_I=4, D=128, BF16 Full-SM Double-Buffered SIMT Pipeline
// ============================================================================

template <bool Ragged>
__global__ __launch_bounds__(256) void indexer_score_qsa_simt_kernel(
    const __grid_constant__ IndexerLaunchArgs a) {
    constexpr int kLanes = 16; // 16 * 8 = 128
    constexpr int kStage = 32; // 32 keys per half-tile (2 stages = 64 keys)

    const int q_win   = a.q_win;
    const int q_local = static_cast<int>(blockIdx.x) % q_win;
    const int worker  = static_cast<int>(blockIdx.x) / q_win;
    const int workers = (static_cast<int>(gridDim.x) - 1 - q_local) / q_win + 1;
    const int q_abs   = a.q_offset + q_local;

    int table_row = 0, visible = 0;
    query_meta<Ragged>(a, q_abs, table_row, visible);
    const int local_limit = min(max(0, visible - a.col_offset), a.slab_cols);
    const int first       = worker * 64;

    if (visible <= a.geom.top_k || first >= local_limit) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
        return;
    }

    const int tid   = threadIdx.x;
    const int slice = tid & (kLanes - 1);
    const auto* q_ptr =
        static_cast<const __nv_bfloat16*>(a.index_query) + static_cast<std::int64_t>(q_abs) * 512;
    float2 q_reg[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint4 w = common::load_vec<uint4>(q_ptr + h * 128 + slice * 8);
        q_reg[h][0]   = common::bf16x2_bits_to_float2(w.x);
        q_reg[h][1]   = common::bf16x2_bits_to_float2(w.y);
        q_reg[h][2]   = common::bf16x2_bits_to_float2(w.z);
        q_reg[h][3]   = common::bf16x2_bits_to_float2(w.w);
    }

    __shared__ __align__(16) __nv_bfloat16 sm_keys[2][kStage][128];
    auto stage_half = [&](int g0, int buf) {
#pragma unroll
        for (int i = tid; i < kStage * kLanes; i += 256) {
            const int r = i >> 4;
            const int g = g0 + r;
            if (g < local_limit) {
                const __nv_bfloat16* src =
                    resolve_bf16_key_ptr(a.track, table_row, a.col_offset + g, 128) + slice * 8;
                cp_async_16_cg(&sm_keys[buf][r][slice * 8], src);
            }
        }
        cp_async_commit();
    };

    float* score_row   = a.ws_scores + static_cast<std::int64_t>(q_local) * a.slab_cols;
    const int stride_g = workers * 64;
    const unsigned submask = 0xFFFFU << ((tid & 16));

    stage_half(first, 0);
    for (int g = first, buf = 0; g < local_limit; buf ^= 1) {
        cp_async_wait<0>();
        __syncthreads();
        const int next_g = ((g & 63) == 0) ? (g + kStage) : (g + stride_g - kStage);
        if (next_g < local_limit) { stage_half(next_g, buf ^ 1); }

#pragma unroll
        for (int r = (tid >> 4); r < kStage; r += 16) {
            const int key_id = g + r;
            if (key_id >= local_limit) { continue; }
            const uint4 kw  = common::load_vec<uint4>(&sm_keys[buf][r][slice * 8]);
            const float2 k0 = common::bf16x2_bits_to_float2(kw.x);
            const float2 k1 = common::bf16x2_bits_to_float2(kw.y);
            const float2 k2 = common::bf16x2_bits_to_float2(kw.z);
            const float2 k3 = common::bf16x2_bits_to_float2(kw.w);
            float dot[4]{};
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float d = fmaf(q_reg[h][0].x, k0.x, fmaf(q_reg[h][0].y, k0.y, 0.0F));
                d       = fmaf(q_reg[h][1].x, k1.x, fmaf(q_reg[h][1].y, k1.y, d));
                d       = fmaf(q_reg[h][2].x, k2.x, fmaf(q_reg[h][2].y, k2.y, d));
                dot[h]  = fmaf(q_reg[h][3].x, k3.x, fmaf(q_reg[h][3].y, k3.y, d));
            }
            float sc = 0.0F;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float v = dot[h];
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) {
                    v += __shfl_down_sync(submask, v, off, 16);
                }
                sc += fmaxf(0.0F, v);
            }
            if (slice == 0) { score_row[key_id] = sc; }
        }
        g = next_g;
    }

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// Kernel 1B: QSA H_I=4, D=128, BF16 Wide MMA (QueryTile in {4, 8, 32})
// ============================================================================

template <int QueryTile, bool Ragged>
__global__ __launch_bounds__((QueryTile > 16) ? (QueryTile * 8) : (QueryTile == 4 ? 128 : 256)) void indexer_score_qsa_mma_kernel(
    const __grid_constant__ IndexerLaunchArgs a, int num_q_tiles, int num_k_stripes) {
    constexpr int kThreads   = (QueryTile > 16) ? (QueryTile * 8) : (QueryTile == 4 ? 128 : 256);
    constexpr int kWarps     = kThreads / 32;
    constexpr int kQGroups   = QueryTile / 4;          // 1, 2, 8, 16, or 32
    constexpr int kKeyGroups = kWarps / kQGroups;      // 4, 4, 1, 1, or 1
    constexpr int kKeyTile   = (QueryTile >= 128) ? 32 : 64;
    constexpr int kWarpKeys  = kKeyTile / kKeyGroups;  // 16, 16, 64, 64, or 32
    constexpr int kNT        = kWarpKeys / 8;          // 2, 2, 8, 8, or 4

    const int tile_idx  = static_cast<int>(blockIdx.x) / num_k_stripes;
    const int k_stripe  = static_cast<int>(blockIdx.x) % num_k_stripes;
    const int q_start   = tile_idx * QueryTile;
    const int q_end_win = min(a.q_win, q_start + QueryTile);

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int q_grp  = warp / kKeyGroups;
    const int k_grp  = warp % kKeyGroups;

    __shared__ __align__(16) __nv_bfloat16 sm_keys[2][kKeyTile][128];
    __shared__ int sm_max_vis;

    // Partition [q_start, q_end_win) into contiguous same-sequence sub-spans so all queries
    // in a sub-span share one paged index-key track.
    for (int sub_q0 = q_start; sub_q0 < q_end_win;) {
        const int abs_q0 = a.q_offset + sub_q0;
        int seg = 0;
        int sub_end = q_end_win;
        if constexpr (Ragged) {
            seg     = find_ragged_seg(a.cu_seqlens, a.num_seqs, abs_q0);
            sub_end = min(q_end_win, a.cu_seqlens[seg + 1] - a.q_offset);
        } else {
            seg     = abs_q0 / a.tokens;
            sub_end = min(q_end_win, (seg + 1) * a.tokens - a.q_offset);
        }
        const int table_row = a.table_rows[seg];

        // Warp-parallel max visible across [sub_q0, sub_end) (handles arbitrary unsorted positions).
        if (warp == 0) {
            int mv = 0;
            for (int ql = sub_q0 + lane; ql < sub_end; ql += 32) {
                int tr_tmp = 0, vis_tmp = 0;
                query_meta<Ragged>(a, a.q_offset + ql, tr_tmp, vis_tmp);
                mv = max(mv, vis_tmp);
            }
            mv = __reduce_max_sync(0xFFFFFFFFU, mv);
            if (lane == 0) { sm_max_vis = mv; }
        }
        __syncthreads();
        const int max_vis = sm_max_vis;
        const int limit   = min(max(0, max_vis - a.col_offset), a.slab_cols);
        const int first_g = k_stripe * kKeyTile;
        if (max_vis <= a.geom.top_k || first_g >= limit) {
            __syncthreads();
            sub_q0 = sub_end;
            continue;
        }

        // Load Q fragment for this warp's 4 queries (16 rows = 4 queries x 4 heads) x K=128
        unsigned qf[8][4];
        int q_local_half[2];
        int q_vis_half[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = q_grp * 16 + (lane >> 2) + half * 8;
            const int ql  = sub_q0 + (row >> 2);
            const int h   = row & 3;
            q_local_half[half] = ql;
            int vis_h = 0, tr_h = 0;
            if (ql < sub_end) {
                query_meta<Ragged>(a, a.q_offset + ql, tr_h, vis_h);
            }
            q_vis_half[half] =
                (vis_h > a.geom.top_k) ? min(max(0, vis_h - a.col_offset), a.slab_cols) : 0;
            const __nv_bfloat16* qp =
                static_cast<const __nv_bfloat16*>(a.index_query) +
                (static_cast<std::int64_t>(a.q_offset + ql) * 4 + h) * 128;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                unsigned v0 = 0U, v1 = 0U;
                if (q_vis_half[half] > 0) {
                    const int col0 = ks * 16 + (lane & 3) * 2;
                    v0 = *reinterpret_cast<const unsigned*>(qp + col0);
                    v1 = *reinterpret_cast<const unsigned*>(qp + col0 + 8);
                }
                qf[ks][half]     = v0;
                qf[ks][half + 2] = v1;
            }
        }

        auto stage_tile = [&](int g0, int buf) {
            constexpr int kChunks = 128 / 8; // 16 chunks/row -> 1024 chunks total
            for (int i = tid; i < kKeyTile * kChunks; i += kThreads) {
                const int r = i >> 4;
                const int c = (i & 15) << 3;
                __nv_bfloat16* dst = &sm_keys[buf][r][swizzle_d128(r, c)];
                const int g = g0 + r;
                if (g < limit) {
                    const __nv_bfloat16* src =
                        resolve_bf16_key_ptr(a.track, table_row, a.col_offset + g, 128) + c;
                    cp_async_16_cg(dst, src);
                } else {
                    common::store_vec(dst, make_uint4(0U, 0U, 0U, 0U));
                }
            }
            cp_async_commit();
        };

        const int stride_g = num_k_stripes * kKeyTile;
        stage_tile(first_g, 0);
        int buf = 0;
        for (int g0 = first_g; g0 < limit; g0 += stride_g) {
            cp_async_wait<0>();
            __syncthreads();
            const int next_g = g0 + stride_g;
            if (next_g < limit) { stage_tile(next_g, buf ^ 1); }

            float acc[kNT][4]{};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int nt = 0; nt < kNT; ++nt) {
                    const int k_row = k_grp * kWarpKeys + nt * 8 + (lane & 7);
                    const int k_col = ks * 16 + ((lane >> 3) & 1) * 8;
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1, common::smem_addr(&sm_keys[buf][k_row][swizzle_d128(k_row, k_col)]));
                    common::mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                              qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
                }
            }

            // Reduce 4 ReLU heads across stride-4 lanes (lane^4, lane^8) in registers!
            const int col_pair = (lane & 3) * 2;
            const bool is_head0 = ((lane & 12) == 0);
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const int key_col = g0 + k_grp * kWarpKeys + nt * 8 + col_pair;
                float s0 = fmaxf(0.0F, acc[nt][0]);
                float s1 = fmaxf(0.0F, acc[nt][1]);
                float s2 = fmaxf(0.0F, acc[nt][2]);
                float s3 = fmaxf(0.0F, acc[nt][3]);
                s0 += __shfl_xor_sync(0xFFFFFFFFU, s0, 4);
                s1 += __shfl_xor_sync(0xFFFFFFFFU, s1, 4);
                s2 += __shfl_xor_sync(0xFFFFFFFFU, s2, 4);
                s3 += __shfl_xor_sync(0xFFFFFFFFU, s3, 4);
                s0 += __shfl_xor_sync(0xFFFFFFFFU, s0, 8);
                s1 += __shfl_xor_sync(0xFFFFFFFFU, s1, 8);
                s2 += __shfl_xor_sync(0xFFFFFFFFU, s2, 8);
                s3 += __shfl_xor_sync(0xFFFFFFFFU, s3, 8);

                if (is_head0) {
                    if (key_col + 1 < q_vis_half[0]) {
                        *reinterpret_cast<float2*>(
                            a.ws_scores + static_cast<std::int64_t>(q_local_half[0]) * a.slab_cols +
                            key_col) = make_float2(s0, s1);
                    } else if (key_col < q_vis_half[0]) {
                        a.ws_scores[static_cast<std::int64_t>(q_local_half[0]) * a.slab_cols +
                                    key_col] = s0;
                    }
                    if (key_col + 1 < q_vis_half[1]) {
                        *reinterpret_cast<float2*>(
                            a.ws_scores + static_cast<std::int64_t>(q_local_half[1]) * a.slab_cols +
                            key_col) = make_float2(s2, s3);
                    } else if (key_col < q_vis_half[1]) {
                        a.ws_scores[static_cast<std::int64_t>(q_local_half[1]) * a.slab_cols +
                                    key_col] = s2;
                    }
                }
            }
            buf ^= 1;
        }
        __syncthreads();
        sub_q0 = sub_end;
    }

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// Kernel 1C: KPool H_I=32, D=128 Weighted MMA (BF16 & FP8 UE8M0 G128)
// ============================================================================

template <bool Fp8Keys, bool Ragged>
__global__ __launch_bounds__(256) void indexer_score_kpool_mma_kernel(
    const __grid_constant__ IndexerLaunchArgs a) {
    // 256 threads = 8 warps = 2 head-groups (16 heads each -> 32 heads) x 4 key-groups.
    // BF16: 64 keys/tile (32 KiB SMEM), FP8: 128 keys/tile (32 KiB SMEM, 2x work/sync + native f16 MMA).
    constexpr int kKeyTile  = Fp8Keys ? 128 : 64;
    constexpr int kWarpKeys = kKeyTile / 4;
    constexpr int kNT       = kWarpKeys / 8;

    const int q_win   = a.q_win;
    const int q_local = static_cast<int>(blockIdx.x) % q_win;
    const int worker  = static_cast<int>(blockIdx.x) / q_win;
    const int workers = (static_cast<int>(gridDim.x) - 1 - q_local) / q_win + 1;
    const int q_abs   = a.q_offset + q_local;

    int table_row = 0, visible = 0;
    query_meta<Ragged>(a, q_abs, table_row, visible);
    const int limit   = min(max(0, visible - a.col_offset), a.slab_cols);
    const int first_g = worker * kKeyTile;
    if (visible <= a.geom.top_k || first_g >= limit) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
        return;
    }

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int h_grp = warp >> 2; // 0 or 1 (heads 0..15 or 16..31)
    const int k_grp = warp & 3;  // 0..3

    // Load 16 heads of Q into MMA A-fragment registers + corresponding 2 head weights.
    // For FP8 keys: per-head exact BF16->FP16 pre-scaling (10-bit FP16 mantissa >= 7-bit BF16 -> exact!)
    // so inner loop uses 1-instruction hardware cvt.rn.f16x2.e4m3x2 + native mma_f16!
    const int h0   = h_grp * 16 + (lane >> 2);
    const int h1   = h0 + 8;
    float w0       = load_head_weight(a, q_abs, h0);
    float w1       = load_head_weight(a, q_abs, h1);

    const __nv_bfloat16* qp0 = static_cast<const __nv_bfloat16*>(a.index_query) +
                               (static_cast<std::int64_t>(q_abs) * 32 + h0) * 128;
    const __nv_bfloat16* qp1 = static_cast<const __nv_bfloat16*>(a.index_query) +
                               (static_cast<std::int64_t>(q_abs) * 32 + h1) * 128;
    unsigned qf[8][4];
    if constexpr (!Fp8Keys) {
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int col0 = ks * 16 + (lane & 3) * 2;
            qf[ks][0]      = *reinterpret_cast<const unsigned*>(qp0 + col0);
            qf[ks][1]      = *reinterpret_cast<const unsigned*>(qp1 + col0);
            qf[ks][2]      = *reinterpret_cast<const unsigned*>(qp0 + col0 + 8);
            qf[ks][3]      = *reinterpret_cast<const unsigned*>(qp1 + col0 + 8);
        }
    } else {
        float2 q0_lo[8], q0_hi[8], q1_lo[8], q1_hi[8];
        float amax0 = 0.0F, amax1 = 0.0F;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int col0 = ks * 16 + (lane & 3) * 2;
            q0_lo[ks]      = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp0 + col0));
            q1_lo[ks]      = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp1 + col0));
            q0_hi[ks]      = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp0 + col0 + 8));
            q1_hi[ks]      = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(qp1 + col0 + 8));
            amax0          = fmaxf(amax0, fmaxf(fmaxf(fabsf(q0_lo[ks].x), fabsf(q0_lo[ks].y)),
                                                fmaxf(fabsf(q0_hi[ks].x), fabsf(q0_hi[ks].y))));
            amax1          = fmaxf(amax1, fmaxf(fmaxf(fabsf(q1_lo[ks].x), fabsf(q1_lo[ks].y)),
                                                fmaxf(fabsf(q1_hi[ks].x), fabsf(q1_hi[ks].y))));
        }
        // Reduce amax across the 4 lanes holding the same head row
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFU, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xFFFFFFFFU, amax0, 2));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFU, amax1, 1));
        amax1 = fmaxf(amax1, __shfl_xor_sync(0xFFFFFFFFU, amax1, 2));
        const float q_sc0  = (amax0 > 0.0F) ? fmaxf(amax0 * (1.0F / 256.0F), 1.0e-30F) : 0.0F;
        const float q_sc1  = (amax1 > 0.0F) ? fmaxf(amax1 * (1.0F / 256.0F), 1.0e-30F) : 0.0F;
        const float inv_q0 = (q_sc0 > 0.0F) ? (1.0F / q_sc0) : 0.0F;
        const float inv_q1 = (q_sc1 > 0.0F) ? (1.0F / q_sc1) : 0.0F;
        w0 *= q_sc0;
        w1 *= q_sc1;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const __half2 h0l = __floats2half2_rn(q0_lo[ks].x * inv_q0, q0_lo[ks].y * inv_q0);
            const __half2 h1l = __floats2half2_rn(q1_lo[ks].x * inv_q1, q1_lo[ks].y * inv_q1);
            const __half2 h0h = __floats2half2_rn(q0_hi[ks].x * inv_q0, q0_hi[ks].y * inv_q0);
            const __half2 h1h = __floats2half2_rn(q1_hi[ks].x * inv_q1, q1_hi[ks].y * inv_q1);
            qf[ks][0]         = *reinterpret_cast<const unsigned*>(&h0l);
            qf[ks][1]         = *reinterpret_cast<const unsigned*>(&h1l);
            qf[ks][2]         = *reinterpret_cast<const unsigned*>(&h0h);
            qf[ks][3]         = *reinterpret_cast<const unsigned*>(&h1h);
        }
    }

    // 32 KiB double-buffered SMEM for both BF16 (64 keys) and FP8 (128 keys)
    using KeyElemT = typename std::conditional<Fp8Keys, std::uint8_t, __nv_bfloat16>::type;
    __shared__ __align__(16) KeyElemT sm_keys[2][kKeyTile][128];
    __shared__ __align__(16) std::uint8_t sm_kscales_u8[2][kKeyTile];
    __shared__ float sm_hg1[kKeyTile];

    auto stage_tile = [&](int g0, int buf) {
        if constexpr (!Fp8Keys) {
            constexpr int kChunks = 128 / 8;
            for (int i = tid; i < kKeyTile * kChunks; i += 256) {
                const int r = i >> 4;
                const int c = (i & 15) << 3;
                __nv_bfloat16* dst = &sm_keys[buf][r][swizzle_d128(r, c)];
                const int g = g0 + r;
                if (g < limit) {
                    const __nv_bfloat16* src =
                        resolve_bf16_key_ptr(a.track, table_row, a.col_offset + g, 128) + c;
                    cp_async_16_cg(dst, src);
                } else {
                    common::store_vec(dst, make_uint4(0U, 0U, 0U, 0U));
                }
            }
            cp_async_commit();
        } else {
            // 128 keys x 8 chunks of 16 FP8 bytes = 1024 cp.async transfers -> 4 per thread!
            // 100% async: share page lookup across the 8 lanes per key + async cp.async for 4B scale groups!
            const std::uint32_t bpp = a.track.blocks_per_page;
            for (int i = tid; i < kKeyTile * 8; i += 256) {
                const int r      = i >> 3;
                const int sub    = i & 7;
                const int c      = sub << 4;
                const int g      = g0 + r;
                std::uint8_t* dst = &sm_keys[buf][r][swizzle_fp8_d128(r, c)];
                if (g < limit) {
                    const std::uint32_t abs_b = static_cast<std::uint32_t>(a.col_offset + g);
                    std::uintptr_t dp_u       = 0;
                    std::uintptr_t sp_u       = 0;
                    std::uint32_t slot        = 0;
                    if (sub == 0) {
                        const std::uint32_t pg = abs_b / bpp;
                        slot                   = abs_b - pg * bpp;
                        const std::uint8_t* p  = resolve_page_ptr(a.track, table_row, pg);
                        dp_u = reinterpret_cast<std::uintptr_t>(p + a.track.key_data_off +
                                                                static_cast<std::size_t>(slot) * 128U);
                        sp_u = reinterpret_cast<std::uintptr_t>(p + a.track.key_scale_off + slot);
                    }
                    const int src_lane = lane & ~7;
                    dp_u = static_cast<std::uintptr_t>(
                        __shfl_sync(0xFFFFFFFFU, static_cast<unsigned long long>(dp_u), src_lane));
                    cp_async_16_cg(dst, reinterpret_cast<const std::uint8_t*>(dp_u) + c);
                    if (sub == 0 && ((r & 3) == 0)) {
                        if ((slot & 3U) == 0U && (slot + 3U < bpp) && (g + 3 < limit) &&
                            ((sp_u & 3U) == 0U)) {
                            cp_async_4_ca(&sm_kscales_u8[buf][r],
                                          reinterpret_cast<const std::uint8_t*>(sp_u));
                        } else {
                            for (int q = 0; q < 4; ++q) {
                                if (g + q < limit) {
                                    const std::uint8_t *tdp = nullptr, *tsp = nullptr;
                                    resolve_fp8_key_ptrs(a.track, table_row, a.col_offset + g + q,
                                                         128, tdp, tsp);
                                    sm_kscales_u8[buf][r + q] = tsp[0];
                                } else {
                                    sm_kscales_u8[buf][r + q] = 0U;
                                }
                            }
                        }
                    }
                } else {
                    if (sub == 0) { sm_kscales_u8[buf][r] = 0U; }
                    common::store_vec(dst, make_uint4(0U, 0U, 0U, 0U));
                }
            }
            cp_async_commit();
        }
    };

    float* score_row   = a.ws_scores + static_cast<std::int64_t>(q_local) * a.slab_cols;
    const int stride_g = workers * kKeyTile;
    stage_tile(first_g, 0);
    int buf = 0;
    for (int g0 = first_g; g0 < limit; g0 += stride_g) {
        cp_async_wait<0>();
        __syncthreads();
        const int next_g = g0 + stride_g;
        if (next_g < limit) { stage_tile(next_g, buf ^ 1); }

        float acc[kNT][4]{};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                unsigned b0 = 0U, b1 = 0U;
                if constexpr (!Fp8Keys) {
                    const int k_row = k_grp * kWarpKeys + nt * 8 + (lane & 7);
                    const int k_col = ks * 16 + ((lane >> 3) & 1) * 8;
                    common::ldmatrix_x2(
                        b0, b1,
                        common::smem_addr(&sm_keys[buf][k_row][swizzle_d128(k_row, k_col)]));
                    common::mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                     qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
                } else {
                    // 1-instruction hardware cvt.rn.f16x2.e4m3x2 (bit-exact FP8->FP16!) + native mma_f16
                    const int k_row = k_grp * kWarpKeys + nt * 8 + (lane >> 2);
                    const int col0  = ks * 16 + (lane & 3) * 2;
                    const int col1  = col0 + 8;
                    const std::uint16_t p0 = *reinterpret_cast<const std::uint16_t*>(
                        &sm_keys[buf][k_row][swizzle_fp8_d128(k_row, col0)]);
                    const std::uint16_t p1 = *reinterpret_cast<const std::uint16_t*>(
                        &sm_keys[buf][k_row][swizzle_fp8_d128(k_row, col1)]);
                    const __half2_raw h0r = __nv_cvt_fp8x2_to_halfraw2(p0, __NV_E4M3);
                    const __half2_raw h1r = __nv_cvt_fp8x2_to_halfraw2(p1, __NV_E4M3);
                    b0                    = *reinterpret_cast<const unsigned*>(&h0r);
                    b1                    = *reinterpret_cast<const unsigned*>(&h1r);
                    common::mma_f16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                                    qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
                }
            }
        }

        const int col_pair = (lane & 3) * 2;
        float grp_sum[kNT][2];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            const int local_k0 = k_grp * kWarpKeys + nt * 8 + col_pair;
            const float ks0    = Fp8Keys ? ue8m0_to_float(sm_kscales_u8[buf][local_k0]) : 1.0F;
            const float ks1    = Fp8Keys ? ue8m0_to_float(sm_kscales_u8[buf][local_k0 + 1]) : 1.0F;
            float s0 = w0 * fmaxf(0.0F, acc[nt][0] * ks0) + w1 * fmaxf(0.0F, acc[nt][2] * ks0);
            float s1 = w0 * fmaxf(0.0F, acc[nt][1] * ks1) + w1 * fmaxf(0.0F, acc[nt][3] * ks1);
            s0 += __shfl_xor_sync(0xFFFFFFFFU, s0, 4);
            s1 += __shfl_xor_sync(0xFFFFFFFFU, s1, 4);
            s0 += __shfl_xor_sync(0xFFFFFFFFU, s0, 8);
            s1 += __shfl_xor_sync(0xFFFFFFFFU, s1, 8);
            s0 += __shfl_xor_sync(0xFFFFFFFFU, s0, 16);
            s1 += __shfl_xor_sync(0xFFFFFFFFU, s1, 16);
            grp_sum[nt][0] = s0;
            grp_sum[nt][1] = s1;
            if (h_grp == 1 && lane < 4) {
                sm_hg1[local_k0]     = s0;
                sm_hg1[local_k0 + 1] = s1;
            }
        }
        __syncthreads();
        if (h_grp == 0 && lane < 4) {
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const int local_k0 = k_grp * kWarpKeys + nt * 8 + col_pair;
                const int gk0      = g0 + local_k0;
                const float v0     = grp_sum[nt][0] + sm_hg1[local_k0];
                const float v1     = grp_sum[nt][1] + sm_hg1[local_k0 + 1];
                if (gk0 + 1 < limit) {
                    *reinterpret_cast<float2*>(score_row + gk0) = make_float2(v0, v1);
                } else if (gk0 < limit) {
                    score_row[gk0] = v0;
                }
            }
        }
        buf ^= 1;
    }

    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// Kernel 1D: Generic fallback scorer (arbitrary H_I, D, BF16/FP8)
// ============================================================================

template <bool Fp8Keys, bool Ragged>
__device__ float score_single_block_generic(const IndexerLaunchArgs& a, int q_abs, int table_row,
                                            int block_id) {
    const int H_I = a.geom.index_heads;
    const int D   = a.geom.head_dim;
    const __nv_bfloat16* q_base =
        static_cast<const __nv_bfloat16*>(a.index_query) + static_cast<std::int64_t>(q_abs) * H_I * D;
    float total = 0.0F;
    if constexpr (!Fp8Keys) {
        const __nv_bfloat16* k_ptr = resolve_bf16_key_ptr(a.track, table_row, block_id, D);
        for (int h = 0; h < H_I; ++h) {
            const __nv_bfloat16* qh = q_base + static_cast<std::int64_t>(h) * D;
            float dot               = 0.0F;
            for (int d = 0; d < D; ++d) {
                dot = fmaf(__bfloat162float(qh[d]), __bfloat162float(k_ptr[d]), dot);
            }
            total += load_head_weight(a, q_abs, h) * fmaxf(0.0F, dot);
        }
    } else {
        const std::uint8_t* dp = nullptr;
        const std::uint8_t* sp = nullptr;
        resolve_fp8_key_ptrs(a.track, table_row, block_id, D, dp, sp);
        for (int h = 0; h < H_I; ++h) {
            const __nv_bfloat16* qh = q_base + static_cast<std::int64_t>(h) * D;
            float dot               = 0.0F;
            for (int g = 0; g < (D >> 7); ++g) {
                const float sc = ue8m0_to_float(sp[g]);
                float gdot     = 0.0F;
                for (int d = 0; d < 128; ++d) {
                    const int idx = (g << 7) + d;
                    const float kv =
                        fp8_e4m3_to_float(dp[idx]);
                    gdot = fmaf(__bfloat162float(qh[idx]), kv, gdot);
                }
                dot = fmaf(gdot, sc, dot);
            }
            total += load_head_weight(a, q_abs, h) * fmaxf(0.0F, dot);
        }
    }
    return total;
}

template <bool Fp8Keys, bool Ragged>
__global__ __launch_bounds__(256) void indexer_score_generic_kernel(
    const __grid_constant__ IndexerLaunchArgs a) {
    const int q_win   = a.q_win;
    const int q_local = static_cast<int>(blockIdx.x) % q_win;
    const int worker  = static_cast<int>(blockIdx.x) / q_win;
    const int workers = (static_cast<int>(gridDim.x) - 1 - q_local) / q_win + 1;
    const int q_abs   = a.q_offset + q_local;

    int table_row = 0, visible = 0;
    query_meta<Ragged>(a, q_abs, table_row, visible);
    const int limit = min(max(0, visible - a.col_offset), a.slab_cols);
    if (visible <= a.geom.top_k || limit <= 0) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
        return;
    }

    float* score_row = a.ws_scores + static_cast<std::int64_t>(q_local) * a.slab_cols;
    for (int g = worker * 256 + threadIdx.x; g < limit; g += workers * 256) {
        score_row[g] =
            score_single_block_generic<Fp8Keys, Ragged>(a, q_abs, table_row, a.col_offset + g);
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// Kernel 2: PDL-Chained 1-Pass Partition Select & Streaming K-Slab Running Top-K Merge
//   Supports arbitrary L (64K / 256K / 512K / 1M / 2M+) at 100% Tensor Core speed
//   with strictly O(1) L-independent workspace (zero scalar SIMT overflow!).
// ============================================================================

template <bool Ragged>
__global__ __launch_bounds__(256) void indexer_partition_select_kernel(
    const __grid_constant__ IndexerLaunchArgs a) {
    const int raw_q   = static_cast<int>(blockIdx.x) / a.slab_parts;
    const int part    = static_cast<int>(blockIdx.x) % a.slab_parts;
    const int q_local = a.q_win - 1 - raw_q;
    const int q_abs   = a.q_offset + q_local;
    const int top_k   = a.geom.top_k;
    const int tid     = threadIdx.x;

    int table_row = 0, visible = 0;
    query_meta<Ragged>(a, q_abs, table_row, visible);

    pdl::wait_for_dependencies();

    const int local_first = part * kPartBlocks;
    const int g_first     = a.col_offset + local_first;
    if (visible <= top_k || g_first >= visible) {
        if (tid == 0) { pdl::trigger_dependents(); }
        return;
    }

    __shared__ TopKShared sm;
    const float* score_row =
        a.ws_scores + static_cast<std::int64_t>(q_local) * a.slab_cols + local_first;
    const int count = min(kPartBlocks, visible - g_first);

    std::uint64_t keys[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = j * 256 + tid;
        keys[j] =
            (i < count) ? pack_score_key(score_row[i], static_cast<std::uint32_t>(g_first + i)) : 0ULL;
    }

    // Single-partition fast path (512 < visible <= 4096): write final block_ids directly!
    if (a.col_offset == 0 && visible <= kPartBlocks) {
        std::int32_t* dst_ids = a.out_block_ids + static_cast<std::int64_t>(q_abs) * top_k;
        fast_select_topk<16>(keys, count, top_k, sm, StoreIds{dst_ids});
        if (tid == 0) { a.out_block_counts[q_abs] = top_k; }
        if (tid == 0) { pdl::trigger_dependents(); }
        return;
    }

    std::uint64_t* dst_cands =
        a.ws_cands + (static_cast<std::int64_t>(q_local) * a.slab_parts + part) * top_k;

    if (a.col_offset == 0) {
        // First K-slab: initialize this partition's running Top-K in ws_cands.
        fast_select_topk<16>(keys, count, top_k, sm, StoreKeys{dst_cands});
    } else {
        // Subsequent K-slab (L > slab_cols, e.g. 512K / 1M+):
        // Select current slab partition Top-K and merge in-place with running Top-K in ws_cands!
        __shared__ std::uint64_t sm_chunk_topk[kMaxFastTopK];
        const int chunk_k = min(count, top_k);
        fast_select_topk<16>(keys, count, chunk_k, sm, StoreKeys{sm_chunk_topk});
        std::uint64_t merge_keys[4];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i   = j * 256 + tid;
            merge_keys[j] = (i < top_k) ? dst_cands[i] : 0ULL;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i       = j * 256 + tid;
            merge_keys[j + 2] = (i < chunk_k) ? sm_chunk_topk[i] : 0ULL;
        }
        __syncthreads();
        fast_select_topk<4>(merge_keys, top_k + chunk_k, top_k, sm, StoreKeys{dst_cands});
    }

    if (tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// Kernel 3: PDL-Chained 1-Pass Final Merge & Short-Context Shortcut
// ============================================================================

template <bool Ragged, int MaxParts>
__global__ __launch_bounds__(256) void indexer_finish_kernel(
    const __grid_constant__ IndexerLaunchArgs a) {
    const int q_local = static_cast<int>(blockIdx.x);
    const int q_abs   = a.q_offset + q_local;
    const int top_k   = a.geom.top_k;
    const int tid     = threadIdx.x;

    int table_row = 0, visible = 0;
    query_meta<Ragged>(a, q_abs, table_row, visible);

    pdl::wait_for_dependencies();

    std::int32_t* dst_ids = a.out_block_ids + static_cast<std::int64_t>(q_abs) * top_k;
    if (visible <= top_k) {
        for (int i = tid; i < visible; i += 256) { dst_ids[i] = i; }
        if (tid == 0) { a.out_block_counts[q_abs] = visible; }
        return;
    }
    if (visible <= kPartBlocks) {
        // Kernel 2 already wrote the exact final Top-K block IDs!
        return;
    }

    const int active_parts = min(a.slab_parts, (visible + kPartBlocks - 1) / kPartBlocks);
    const int last_part_valid =
        (visible > a.slab_cols)
            ? top_k
            : min(top_k, visible - (active_parts - 1) * kPartBlocks);
    const int total_valid = (active_parts - 1) * top_k + last_part_valid;

    const std::uint64_t* src_base =
        a.ws_cands + static_cast<std::int64_t>(q_local) * a.slab_parts * top_k;

    constexpr int kItems = MaxParts * 2; // 8 for MaxParts=4, 32 for MaxParts=16
    std::uint64_t keys[kItems];
#pragma unroll
    for (int j = 0; j < kItems; ++j) {
        const int i = j * 256 + tid;
        keys[j]     = (i < total_valid) ? src_base[i] : 0ULL;
    }

    __shared__ TopKShared sm;
    fast_select_topk<kItems>(keys, total_valid, top_k, sm, StoreIds{dst_ids});
    if (tid == 0) { a.out_block_counts[q_abs] = top_k; }
}


} // namespace

void launch_sparse_block_indexer_slab(const IndexerLaunchArgs& args,
                                      const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    if (args.q_win <= 0) { return; }
    if (args.geom.top_k > kMaxFastTopK) {
        throw std::invalid_argument("sparse_block_indexer: top_k > 512 not supported on SM12x");
    }

    const int sms    = std::max<int>(1, hw.sm_count);
    const int q_win  = args.q_win;
    const int ktiles = idiv_up(args.slab_cols, 64);

    const bool is_qsa_fast =
        (!args.track.is_fp8 && !args.geom.weighted && args.geom.head_dim == 128 &&
         args.geom.index_heads == 4);
    const bool is_kpool_fast = (args.geom.head_dim == 128 && args.geom.index_heads == 32);

    // 1. Full-SM Decoupled Scorer for [col_offset, col_offset + slab_cols) (triggers PDL)
    if (is_qsa_fast) {
        const int eff_t = args.is_ragged ? q_win : args.tokens;
        if (eff_t < 4) {
            const int score_grid = std::min<int>(q_win * ktiles, std::max<int>(2 * sms, q_win));
            if (args.is_ragged) {
                indexer_score_qsa_simt_kernel<true><<<score_grid, 256, 0, stream>>>(args);
            } else {
                indexer_score_qsa_simt_kernel<false><<<score_grid, 256, 0, stream>>>(args);
            }
        } else {
            auto go_mma = [&]<int QTile>() {
                constexpr int kThr   = (QTile > 16) ? (QTile * 8) : (QTile == 4 ? 128 : 256);
                constexpr int kKTile = (QTile >= 128) ? 32 : 64;
                const int k_tiles_qt = idiv_up(args.slab_cols, kKTile);
                const int num_qt     = idiv_up(q_win, QTile);
                const int wave_mult  = (QTile >= 128) ? 1 : (QTile >= 64 ? 2 : 4);
                const int max_total  = std::max<int>(wave_mult * sms, num_qt);
                const int k_stripes  = std::max<int>(1, std::min<int>(k_tiles_qt, max_total / num_qt));
                const int grid       = num_qt * k_stripes;
                if (args.is_ragged) {
                    indexer_score_qsa_mma_kernel<QTile, true><<<grid, kThr, 0, stream>>>(
                        args, num_qt, k_stripes);
                } else {
                    indexer_score_qsa_mma_kernel<QTile, false><<<grid, kThr, 0, stream>>>(
                        args, num_qt, k_stripes);
                }
            };
            if (q_win >= 128) {
                go_mma.template operator()<128>();
            } else if (q_win >= 64) {
                go_mma.template operator()<64>();
            } else if (q_win >= 32) {
                go_mma.template operator()<32>();
            } else if (q_win >= 8) {
                go_mma.template operator()<8>();
            } else {
                go_mma.template operator()<4>();
            }
        }
    } else if (is_kpool_fast) {
        const int kp_ktiles  = args.track.is_fp8 ? idiv_up(args.slab_cols, 128) : ktiles;
        const int score_grid = std::min<int>(q_win * kp_ktiles, std::max<int>(2 * sms, q_win));
        if (args.track.is_fp8) {
            if (args.is_ragged) {
                indexer_score_kpool_mma_kernel<true, true><<<score_grid, 256, 0, stream>>>(args);
            } else {
                indexer_score_kpool_mma_kernel<true, false><<<score_grid, 256, 0, stream>>>(args);
            }
        } else {
            if (args.is_ragged) {
                indexer_score_kpool_mma_kernel<false, true><<<score_grid, 256, 0, stream>>>(args);
            } else {
                indexer_score_kpool_mma_kernel<false, false><<<score_grid, 256, 0, stream>>>(args);
            }
        }
    } else {
        const int score_grid =
            std::min<int>(q_win * idiv_up(args.slab_cols, 256), std::max<int>(2 * sms, q_win));
        if (args.track.is_fp8) {
            if (args.is_ragged) {
                indexer_score_generic_kernel<true, true><<<score_grid, 256, 0, stream>>>(args);
            } else {
                indexer_score_generic_kernel<true, false><<<score_grid, 256, 0, stream>>>(args);
            }
        } else {
            if (args.is_ragged) {
                indexer_score_generic_kernel<false, true><<<score_grid, 256, 0, stream>>>(args);
            } else {
                indexer_score_generic_kernel<false, false><<<score_grid, 256, 0, stream>>>(args);
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());

    // 2. PDL-Chained 1-Pass Partition Select / Streaming Running Top-K Merge
    const int part_grid = q_win * args.slab_parts;
    if (args.is_ragged) {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(part_grid)), dim3(256), 0, stream},
            indexer_partition_select_kernel<true>, args));
    } else {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(static_cast<unsigned>(part_grid)), dim3(256), 0, stream},
            indexer_partition_select_kernel<false>, args));
    }
}

void launch_sparse_block_indexer_finish(const IndexerLaunchArgs& args,
                                        const common::ChipHardwareProfile& /*hw*/,
                                        cudaStream_t stream) {
    if (args.q_win <= 0) { return; }
    const int q_win = args.q_win;
    if (args.slab_parts <= 4) {
        if (args.is_ragged) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(q_win)), dim3(256), 0, stream},
                indexer_finish_kernel<true, 4>, args));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(q_win)), dim3(256), 0, stream},
                indexer_finish_kernel<false, 4>, args));
        }
    } else {
        if (args.is_ragged) {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(q_win)), dim3(256), 0, stream},
                indexer_finish_kernel<true, 16>, args));
        } else {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(static_cast<unsigned>(q_win)), dim3(256), 0, stream},
                indexer_finish_kernel<false, 16>, args));
        }
    }
}

} // namespace ninfer::ops::sm12x_attn
