#include "shared/sm12x/attention/core/split_pool_dev.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/attention/indexer/launch.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <climits>
#include <numeric>
#include <type_traits>

namespace ninfer::ops::sm12x_attn {
namespace {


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
    return __half2float(
        __half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(b), __NV_E4M3)));
}

__host__ __device__ __forceinline__ int idiv_up(int a, int b) { return (a + b - 1) / b; }

__device__ __forceinline__ int find_ragged_seg(const std::int32_t* cu, int num_seqs, int q_idx) {
    int lo = 0, hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= q_idx)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

__device__ __forceinline__ const std::uint8_t*
resolve_page_ptr(const IndexerTrackDeviceDesc& tr, int table_row, std::uint32_t page_idx) {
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

__device__ __forceinline__ float load_head_weight(const IndexerLaunchArgs& a, int q_abs, int h) {
    if (!a.geom.weighted || a.head_weights == nullptr) { return 1.0F; }
    const std::int64_t idx = static_cast<std::int64_t>(q_abs) * a.geom.index_heads + h;
    if (a.weights_fp32) { return static_cast<const float*>(a.head_weights)[idx]; }
    return __bfloat162float(static_cast<const __nv_bfloat16*>(a.head_weights)[idx]);
}

template <bool Fp8Keys>
__device__ float score_single_block_generic(const IndexerLaunchArgs& a, int q_abs, int table_row,
                                            int block_id) {
    const int H_I               = a.geom.index_heads;
    const int D                 = a.geom.head_dim;
    const __nv_bfloat16* q_base = static_cast<const __nv_bfloat16*>(a.index_query) +
                                  static_cast<std::int64_t>(q_abs) * H_I * D;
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
        if (a.geom.hadamard_keys) {
            for (int h = 0; h < H_I; ++h) {
                const auto head = std::size_t(q_abs) * H_I + h;
                float dot       = 0.f;
                for (int d = 0; d < 128; ++d)
                    dot = fmaf(fp8_e4m3_to_float(a.prepared_query[head * 128 + d]),
                               fp8_e4m3_to_float(dp[d]), dot);
                total += a.coefficients[head] * fmaxf(dot, 0.f);
            }
            return total * common::ue8m0_to_float(*sp);
        }
        for (int h = 0; h < H_I; ++h) {
            const __nv_bfloat16* qh = q_base + static_cast<std::int64_t>(h) * D;
            float dot               = 0.0F;
            for (int g = 0; g < (D >> 7); ++g) {
                const float sc = ue8m0_to_float(sp[g]);
                float gdot     = 0.0F;
                for (int d = 0; d < 128; ++d) {
                    const int idx  = (g << 7) + d;
                    const float kv = fp8_e4m3_to_float(dp[idx]);
                    gdot           = fmaf(__bfloat162float(qh[idx]), kv, gdot);
                }
                dot = fmaf(gdot, sc, dot);
            }
            total += load_head_weight(a, q_abs, h) * fmaxf(0.0F, dot);
        }
    }
    return total;
}

using Layout            = common::IndexerWorkspace;
using Tile              = common::IndexerTile;
using Key               = std::uint64_t;
constexpr unsigned full       = 0xffffffffU;
constexpr int pitch_qsa       = Layout::row_keys;
constexpr int selection_slack = 128;
// Keep the one-shot warp selection in registers. Longer splits start
// pruning once their first packed candidate buffer has filled.
constexpr int short_columns = 52 * 32;
static_assert(short_columns <= 2 * pitch_qsa);

__device__ __forceinline__ int query_end(const IndexerLaunchArgs& a, int q) {
    if (a.valid_cols && q % a.tokens >= a.valid_cols[q / a.tokens]) return 0;
    return max(0, a.positions[q] + 1);
}

__device__ __forceinline__ int global_visibility(const IndexerLaunchArgs& a, int q) {
    return query_end(a, q) >> (__ffs(a.geom.block_tokens) - 1);
}

__device__ __forceinline__ int visibility(const IndexerLaunchArgs& a, int q) {
    return global_visibility(a, q);
}

template <bool Cp>
__device__ __forceinline__ int local_visibility_from_global(const IndexerLaunchArgs& a, int C) {
    if constexpr (!Cp) return C;
    if (C <= 0) return 0;
    const std::uint32_t bpp    = a.track.blocks_per_page;
    const std::uint32_t cp_r   = a.track.cp_rank;
    const std::uint32_t cp_s   = a.track.cp_size;
    const std::uint32_t uC     = static_cast<std::uint32_t>(C);
    const std::uint32_t P      = uC / bpp;
    const std::uint32_t r      = uC - P * bpp;
    const std::uint32_t p_full = (P > cp_r) ? ((P - 1U - cp_r) / cp_s + 1U) : 0U;
    const bool has_tail        = (r > 0U) && ((P % cp_s) == cp_r);
    return static_cast<int>(p_full * bpp + (has_tail ? r : 0U));
}

template <bool Cp, bool FixedBpp16 = false>
__device__ __forceinline__ std::uint32_t local_to_global_block(const IndexerTrackDeviceDesc& tr,
                                                               int lg) {
    if constexpr (!Cp) return static_cast<std::uint32_t>(lg);
    const std::uint32_t ulg = static_cast<std::uint32_t>(lg);
    if constexpr (FixedBpp16) {
        const std::uint32_t lp   = ulg >> 4;
        const std::uint32_t slot = ulg & 15U;
        return ((lp * tr.cp_size + tr.cp_rank) << 4) + slot;
    } else {
        const std::uint32_t bpp  = tr.blocks_per_page;
        const std::uint32_t lp   = ulg / bpp;
        const std::uint32_t slot = ulg - lp * bpp;
        return (lp * tr.cp_size + tr.cp_rank) * bpp + slot;
    }
}

constexpr float kRegime1SentinelScore = 3.402823466e+38F;

// Each warp owns a head. The low two Sylvester stages are lane-local.
template <bool Packed>
__global__ void prepare_index_query(const __grid_constant__ IndexerLaunchArgs a) {
    // Let the batched consumer start its first K transfer during rotation.
    if (Packed && !threadIdx.x) pdl::trigger_dependents();
    const int head = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int q    = head / a.geom.index_heads;
    if (q >= a.queries || visibility(a, q) <= a.geom.top_k) return;
    const auto off = std::size_t(head) * 128 + lane * 4;
    auto raw = common::load_vec<uint2>(static_cast<const __nv_bfloat16*>(a.index_query) + off);
    const auto* bf = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float x[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(bf[j]);
#pragma unroll
    for (int s = 1; s < 4; s *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j & s) continue;
            float lo = x[j], hi = x[j + s];
            x[j]     = lo + hi;
            x[j + s] = lo - hi;
        }
    }
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float peer = __shfl_xor_sync(full, x[j], s);
            x[j]       = lane & s ? peer - x[j] : peer + x[j];
        }
    }
    float peak = 1.e-4f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] *= 0.08838834764831845f;
        peak = fmaxf(peak, fabsf(x[j]));
    }
    peak              = __uint_as_float(__reduce_max_sync(full, __float_as_uint(peak)));
    const auto scale  = common::fp8_ue8m0_scale(peak);
    const unsigned lo = common::fp8_quant_code2(x[0], x[1], scale.inverse_scale);
    const unsigned hi = common::fp8_quant_code2(x[2], x[3], scale.inverse_scale);
    // Transpose each 4x4 group of words. A lane can then fetch both
    // fragments of two consecutive E4M3 instructions in one vector load.
    const int word = (lane / 16) * 16 + (lane % 4) * 4 + (lane % 16) / 4;
    const auto dst = Packed ? std::size_t(head) * 128 + word * 4 : off;
    *reinterpret_cast<unsigned*>(a.prepared_query + dst) = lo | (hi << 16);
    if (!lane)
        a.coefficients[head] =
            load_head_weight(a, q, head % a.geom.index_heads) * common::ue8m0_to_float(scale.scale);
}

__device__ __forceinline__ int segment(const IndexerLaunchArgs& a, int q) {
    return a.is_ragged ? find_ragged_seg(a.cu_seqlens, a.num_seqs, q) : q / a.tokens;
}

__device__ __forceinline__ int prefix(int n, int* sums) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int x          = n;
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        int v = __shfl_up_sync(full, x, s);
        if (lane >= s) x += v;
    }
    if (lane == 31) sums[warp] = x;
    __syncthreads();
    const int before = __reduce_add_sync(full, lane < warp ? sums[lane] : 0);
    return x - n + before;
}

__host__ __device__ constexpr int max_parts(int top) {
    return top <= 512 ? Layout::max_parts : 16384 / top;
}

// One CTA compacts same-sequence tiles and schedules the longest first. Only
// active tiles compete for split slots. An oversubscribed queue is pulled by
// persistent workers, which can reuse their scratch once an unsplit tile exits.
template <bool Cp = false>
__global__ void indexer_plan_kernel(const __grid_constant__ IndexerLaunchArgs a, int width) {
    __shared__ int sums[32], n, base, shortest, longest;
    __shared__ unsigned long long total;
    __shared__ unsigned long long order[1024];
    const int tid = threadIdx.x;
    // A uniform window needs neither compaction nor sorting.
    if constexpr (!Cp) {
        if (width == 32 && !a.is_ragged && a.batch == 1 && a.queries <= int(blockDim.x)) {
            const int v = visibility(a, 0);
            if (__syncthreads_and(tid >= a.queries || visibility(a, tid) == v)) {
                const int tiles  = v > a.geom.top_k ? idiv_up(a.queries, 32) : 0;
                const int max_p  = min(16, a.pool / max(1, tiles));
                const int base_p = max(1, min(max_p, min(a.sm_count / max(1, tiles), v / 1024)));
                // On compact-SM chips, allow extra waves when doing so lands every split
                // inside the one-shot short_select window (avoiding iterative global warp_select).
                const int parts = (v > base_p * short_columns && v <= max_p * short_columns)
                                      ? idiv_up(v, short_columns)
                                      : base_p;
                if (tid < tiles)
                    a.tiles[tid] = {tid * 32,        min(32, a.queries - tid * 32),
                                    a.table_rows[0], v,
                                    tid * parts,     parts};
                if (tid < a.queries) a.query_tile[tid] = tid >> 5;
                if (!tid) *a.plan = {tiles, a.pool, tiles * parts};
                return;
            }
        }
    }
    if (tid == 0) {
        n        = 0;
        total    = 0;
        base     = 0;
        shortest = INT_MAX;
        longest  = 0;
    }
    __syncthreads();
    const int per_seq = idiv_up(a.tokens, width);
    const int limit   = a.is_ragged ? a.queries : per_seq * a.batch;
    if (!Cp && width == 32 && !a.is_ragged) {
        for (int i = tid / 32; i < limit; i += blockDim.x / 32) {
            const int seq   = i / per_seq;
            const int start = seq * a.tokens + (i % per_seq) * 32;
            const int end   = min(start + 32, (seq + 1) * a.tokens);
            const int q     = start + (tid & 31);
            int v           = q < end ? visibility(a, q) : 0;
            v               = __reduce_max_sync(full, v);
            if ((tid & 31) || v <= a.geom.top_k) continue;
            int j                  = atomicAdd(&n, 1);
            a.tiles[a.queries + j] = {start, end - start, a.table_rows[seq], v, 0, 1};
            atomicAdd(&total, static_cast<unsigned long long>(v));
            atomicMin(&shortest, v);
            atomicMax(&longest, v);
            if (j < 1024) order[j] = (static_cast<unsigned long long>(v) << 32) | j;
        }
    } else
        for (int i = tid; i < limit; i += blockDim.x) {
            int seq, start, end;
            if (a.is_ragged) {
                seq = segment(a, i);
                if ((i - a.cu_seqlens[seq]) % width) continue;
                start = i;
                end   = min(start + width, a.cu_seqlens[seq + 1]);
            } else {
                seq   = i / per_seq;
                start = seq * a.tokens + (i % per_seq) * width;
                end   = min(start + width, (seq + 1) * a.tokens);
            }
            int vg = 0, vl = 0;
            for (int q = start; q < end; ++q) {
                const int gq = global_visibility(a, q);
                vg           = max(vg, gq);
                vl           = max(vl, local_visibility_from_global<Cp>(a, gq));
            }
            if (vg <= a.geom.top_k || (Cp && vl == 0)) continue;
            int j                  = atomicAdd(&n, 1);
            a.tiles[a.queries + j] = {start, end - start, a.table_rows[seq], vl, 0, 1};
            atomicAdd(&total, static_cast<unsigned long long>(vl));
            atomicMin(&shortest, vl);
            atomicMax(&longest, vl);
            if (j < 1024) order[j] = (static_cast<unsigned long long>(vl) << 32) | j;
        }
    __syncthreads();
    int size        = 1;
    const bool sort = shortest < longest;
    if (sort && n <= 1024)
        while (size < n) size *= 2;
    for (int i = tid + n; i < size; i += blockDim.x) order[i] = 0;
    __syncthreads();
    for (int k = 2; k <= size; k *= 2) {
        for (int d = k / 2; d; d /= 2) {
            for (int i = tid; i < size / 2; i += blockDim.x) {
                const int l = (i * 2 & -(2 * d)) + (i & (d - 1));
                auto x = order[l], y = order[l + d];
                order[l]     = l & k ? min(x, y) : max(x, y);
                order[l + d] = l & k ? max(x, y) : min(x, y);
            }
            __syncthreads();
        }
    }
    // Large heterogeneous batches exceed shared sort storage. Merge sorted
    // runs in the two descriptor arrays using stable per-element ranks.
    Tile* src = a.tiles + a.queries;
    if (sort && n > 1024) {
        Tile* dst = a.tiles;
        for (int run = 1; run < n; run *= 2) {
            for (int i = tid; i < n; i += blockDim.x) {
                const int start = (i & -run) ^ run;
                int lo = min(start, n), hi = min(start + run, n);
                const auto item = src[i];
                while (lo < hi) {
                    int mid = (lo + hi) / 2;
                    int v   = src[mid].visible;
                    if (v > item.visible || (v == item.visible && start < i))
                        lo = mid + 1;
                    else
                        hi = mid;
                }
                dst[(i & -(run * 2)) + (i & (run - 1)) + (lo - min(start, n))] = item;
            }
            __syncthreads();
            Tile* temp = dst;
            dst        = src;
            src        = temp;
        }
    }
    for (int off = 0; off < n; off += blockDim.x) {
        const int i = off + tid;
        Tile tile{};
        if (i < n) {
            int j = sort && n <= 1024 ? static_cast<int>(order[i]) : i;
            tile  = src[j];
            // One slot per active tile, then apportion spare slots by
            // live work. Rounding down keeps their sum within the pool.
            if (n < a.pool) {
                const int share =
                    1 + (static_cast<unsigned long long>(a.pool - n) * tile.visible) / total;
                tile.splits = min(min(width > 1 ? 16 : max_parts(a.geom.top_k), share),
                                  max(1, tile.visible / 1024));
            }
        }
        const int index = prefix(tile.splits, sums);
        tile.base       = base + index;
        __syncthreads();
        if (tid == blockDim.x - 1) base = tile.base + tile.splits;
        if (i < n) {
            a.tiles[i] = tile;
            for (int q = tile.first; q < tile.first + tile.count; ++q) a.query_tile[q] = i;
        }
        __syncthreads();
    }
    if (tid == 0) *a.plan = {n, a.pool, base};
}

__device__ __forceinline__ Tile planned_tile(const IndexerLaunchArgs& a, int slot) {
    if (slot >= a.plan->slots) return {};
    int lo = 0, hi = a.plan->active;
    if (hi == a.plan->slots) return a.tiles[slot];
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (a.tiles[mid].base <= slot)
            lo = mid;
        else
            hi = mid;
    }
    return a.tiles[lo];
}

template <bool Cp = false>
__device__ __forceinline__ Tile decode_tile(const IndexerLaunchArgs& a, int slot) {
    if (a.queries > kMaxDynamicPoolBatch || a.queries > a.pool) return planned_tile(a, slot);
    int q, v, parts, base;
    if (a.queries == 1) {
        q            = 0;
        const int vg = global_visibility(a, 0);
        v            = local_visibility_from_global<Cp>(a, vg);
        parts        = min(a.pool, max(1, v / 512));
        if (slot >= parts || vg <= a.geom.top_k || (Cp && v == 0)) return {};
        base = 0;
    } else {
        common::PersistentSplitConfig cfg{a.pool, max_parts(a.geom.top_k),
                                          a.queries > 8 ? 2048 : 512};
        const auto s = compute_warp_split_pool(cfg, a.queries, [&](int i) {
                           const int vg = global_visibility(a, i);
                           return vg > a.geom.top_k ? local_visibility_from_global<Cp>(a, vg) : 0;
                       }).worker(slot);
        if (s.batch < 0) return {};
        q     = s.batch;
        base  = s.partial_base;
        v     = s.tiles;
        parts = s.num_splits;
    }
    Tile t{q, 1, a.table_rows[segment(a, q)], v, base, parts};
    if (slot == base && !threadIdx.x) a.tiles[q] = t;
    return t;
}

__device__ __forceinline__ int next_slot(const IndexerLaunchArgs& a, int& shared) {
    if (a.plan->slots <= int(gridDim.x)) return -1;
    __syncthreads();
    if (!threadIdx.x) shared = atomicAdd(&a.plan->cursor, 1);
    __syncthreads();
    return shared;
}

struct TopKShared {
    int hist[4][512];
    int sums[32];
    unsigned maxima[32];
    int cutoff, above, boundary;
    Key ties[128];
};

// Keys are unique even for identical scores. First zoom into the top four
// exponents; refine a crowded boundary by exact radix bytes down to ID bit 0.
template <bool Compact = false, bool AllowShort = false, int N, class Store>
__device__ __forceinline__ int fast_select_topk(const Key (&keys)[N], int k, TopKShared& sm,
                                                Store store) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    unsigned mask = 0;
    if constexpr (AllowShort) {
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (keys[j]) mask |= 1U << j;
        const int base  = prefix(__popc(mask), sm.sums);
        const int total = __reduce_add_sync(
            full, lane < int(blockDim.x) / 32 ? sm.sums[lane] : 0);
        if (total <= k) {
            int out = base;
#pragma unroll
            for (int j = 0; j < N; ++j)
                if (mask & (1U << j)) store(out++, keys[j]);
            for (int i = total + tid; i < k; i += blockDim.x) store(i, Key(0));
            return total;
        }
    }
    unsigned hi = 0;
#pragma unroll
    for (int j = 0; j < N; ++j) hi = max(hi, unsigned(keys[j] >> 32));
    hi = __reduce_max_sync(full, hi);
    if (!lane) sm.maxima[warp] = hi;
    int need = k, emitted = 0;
    if constexpr (!AllowShort) {
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (keys[j]) mask |= 1U << j;
    }
    // A weighted merge often receives just two leaves. Two replicated
    // byte histograms reduce initialization and scan cost on these rows.
    constexpr int replicas = Compact ? 2 : 4;
    constexpr int buckets  = Compact ? 256 : 512;
    for (int pass = -1; pass < 8; ++pass) {
        for (int i = tid; i < replicas * buckets; i += blockDim.x)
            sm.hist[i / buckets][i % buckets] = 0;
        __syncthreads();
        const unsigned m =
            __reduce_max_sync(full, lane < int(blockDim.x) / 32 ? sm.maxima[lane] : 0U);
        const unsigned anchor = m - min(m, 4U << 23);
        auto bin              = [&](Key x) {
            const unsigned v = x >> 32;
            return pass < 0
                                    ? min(buckets - 1, int((max(v, anchor) - anchor) >> (Compact ? 17 : 16)))
                                    : int(x >> ((7 - pass) * 8)) & 255;
        };
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (mask & (1U << j)) atomicAdd(&sm.hist[warp & (replicas - 1)][bin(keys[j])], 1);
        __syncthreads();
        const int b = (buckets - 1) - tid;
        auto get    = [&](int i) {
            int sum = 0;
#pragma unroll
            for (int j = 0; j < replicas; ++j) sum += sm.hist[j][i];
            return sum;
        };
        const bool pair = !Compact && blockDim.x == 256;
        const int c0    = tid < buckets ? get(pair ? 511 - tid * 2 : b) : 0;
        const int count = c0 + (pair ? get(510 - tid * 2) : 0);
        const int above = prefix(count, sm.sums);
        if (above < need && above + count >= need) {
            const bool second = above + c0 < need;
            sm.cutoff         = pair ? 511 - tid * 2 - int(second) : b;
            sm.above          = above + (second ? c0 : 0);
            sm.boundary       = second ? count - c0 : c0;
        }
        __syncthreads();
        const int cut = sm.cutoff, keep = need - sm.above, boundary = sm.boundary;
        const bool all   = keep == boundary;
        const bool small = boundary <= 128;
        unsigned better = 0, equal = 0;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const int v = bin(keys[j]);
            if (mask & (1U << j)) {
                if (v > cut || (all && v == cut))
                    better |= 1U << j;
                else if (v == cut)
                    equal |= 1U << j;
            }
        }
        int idx = prefix((__popc(better) << 16) + __popc(equal), sm.sums);
        int out = emitted + (idx >> 16), tie = idx & 65535;
#pragma unroll
        for (int j = 0; j < N; ++j) {
            if (better & (1U << j)) store(out++, keys[j]);
            if (small && (equal & (1U << j))) sm.ties[tie++] = keys[j];
        }
        if (all) return k;
        if (small) {
            __syncthreads();
            // Independent warp per group of contenders.
            if (tid < boundary) {
                const auto key = sm.ties[tid];
                int rank       = 0;
#pragma unroll 8
                for (int j = 0; j < boundary; ++j) rank += sm.ties[j] > key;
                if (rank < keep) store(k - keep + rank, key);
            }
            return k;
        }
        mask    = equal;
        need    = keep;
        emitted = k - keep;
        __syncthreads();
    }
    return k;
}

template <int N, bool AllowShort = false>
__device__ __forceinline__ void compress(Key* sm_keys, int n, int k, TopKShared& sm) {
    Key keys[N];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        int idx = threadIdx.x + blockDim.x * j;
        keys[j] = idx < n ? sm_keys[idx] : 0;
    }
    fast_select_topk<false, AllowShort>(keys, k, sm, [&](int idx, Key key) { sm_keys[idx] = key; });
    __syncthreads();
}

// Compute the exact kth packed key; the score alone is insufficient at ties.
__device__ __forceinline__ Key kth(Key* keys, int n, TopKShared& sm) {
    Key value = ~Key(0);
    for (int i = threadIdx.x; i < n; i += blockDim.x) value = min(value, keys[i]);
    auto reduce = [](Key x) {
        auto hi = __reduce_min_sync(full, unsigned(x >> 32));
        auto lo = __reduce_min_sync(full, hi == unsigned(x >> 32) ? unsigned(x) : full);
        return Key(hi) << 32 | lo;
    };
    value = reduce(value);
    if (!(threadIdx.x & 31)) sm.ties[threadIdx.x >> 5] = value;
    __syncthreads();
    int lane = threadIdx.x & 31;
    return reduce(lane < int(blockDim.x) / 32 ? sm.ties[lane] : ~Key(0));
}

template <bool Cp>
__device__ __forceinline__ void emit(const IndexerLaunchArgs& a, int q, int slot, int splits,
                                     Key* keys, int count) {
    const int k = a.geom.top_k;
    if (splits == 1) {
        if constexpr (Cp) {
            auto* dst = a.out_block_keys + std::size_t(q) * k;
            for (int i = threadIdx.x; i < k; i += blockDim.x) dst[i] = i < count ? keys[i] : Key(0);
            if (a.out_block_ids) {
                auto* ids = a.out_block_ids + std::size_t(q) * k;
                for (int i = threadIdx.x; i < count; i += blockDim.x)
                    ids[i] = unpack_block_id(keys[i]);
            }
            if (a.out_block_counts && !threadIdx.x) a.out_block_counts[q] = count;
        } else {
            auto* ids = a.out_block_ids + std::size_t(q) * k;
            for (int i = threadIdx.x; i < count; i += blockDim.x) ids[i] = unpack_block_id(keys[i]);
            if (!threadIdx.x) a.out_block_counts[q] = count;
        }
    } else {
        auto* dst = a.ws_cands + std::size_t(slot) * k;
        for (int i = threadIdx.x; i < k; i += blockDim.x) dst[i] = i < count ? keys[i] : 0;
    }
}

// Decode keeps both Q and one whole page per warp in registers. Permute the
// reduction dimension identically in Q and K for contiguous 16-byte loads.
template <int Heads, bool Fp8, bool Native = false>
struct DecodeMma {
    static constexpr int groups = (Heads + 7) / 8;
    using Fragment              = std::conditional_t<Native, uint2, uint4>;
    Fragment q[groups][4];
    float weights[groups][2];

    __device__ void init(const IndexerLaunchArgs& a, int query) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int j = 0; j < groups; ++j) {
            const auto row = (std::size_t(query) * Heads + (j * 8 + (lane >> 2)) % Heads) * 128;
            const int h    = j * 8 + (lane & 3) * 2;
#pragma unroll
            for (int z = 0; z < 4; ++z) {
                const auto off = row + z * 32 + (lane & 3) * 8;
                if constexpr (Native)
                    q[j][z] = common::load_vec<uint2>(a.prepared_query + off);
                else
                    q[j][z] = common::load_vec<uint4>(
                        static_cast<const __nv_bfloat16*>(a.index_query) + off);
            }
            if constexpr (Heads == 32) {
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    weights[j][r] = Native ? a.coefficients[query * 32 + h + r]
                                           : load_head_weight(a, query, h + r);
            }
        }
    }

    __device__ __forceinline__ Fragment load(const std::uint8_t* row, int z) {
        const int col = z * 32 + (threadIdx.x & 3) * 8;
        if constexpr (Native) {
            return common::load_vec<uint2>(row + col);
        } else {
            if constexpr (!Fp8) return common::load_vec<uint4>(row + col * 2);
            const auto w = common::load_vec<uint2>(row + col);
            return make_uint4(common::fp8_e4m3x2_to_bf16x2_bits(w.x),
                              common::fp8_e4m3x2_to_bf16x2_bits(w.x >> 16),
                              common::fp8_e4m3x2_to_bf16x2_bits(w.y),
                              common::fp8_e4m3x2_to_bf16x2_bits(w.y >> 16));
        }
    }

    __device__ __forceinline__ void score(const IndexerLaunchArgs& a, const std::uint8_t* page,
                                          float (&s)[2]) {
        const int lane = threadIdx.x & 31;

        const auto* keys = page + a.track.key_data_off + (lane >> 2) * (Fp8 ? 128 : 256);
        float acc[groups][4]{};
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            auto ka = load(keys, z), kb = load(keys + 8 * (Fp8 ? 128 : 256), z);
#pragma unroll
            for (int j = 0; j < groups; ++j) {
                const auto b  = q[j][z];
                auto& c       = acc[j];
                if constexpr (Native) {
                    common::mma_fp8_e4m3(c[0], c[1], c[2], c[3], ka.x, kb.x, ka.y, kb.y, b.x, b.y);
                } else {
                    common::mma_bf16(c[0], c[1], c[2], c[3], ka.x, kb.x, ka.y, kb.y, b.x, b.y);
                    common::mma_bf16(c[0], c[1], c[2], c[3], ka.z, kb.z, ka.w, kb.w, b.z, b.w);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float v = 0;
#pragma unroll
            for (int j = 0; j < groups; ++j) {
                float x = fmaxf(acc[j][r * 2], 0.0f), y = fmaxf(acc[j][r * 2 + 1], 0.0f);
                if constexpr (Heads == 4)
                    v = x + y;
                else
                    v += x * weights[j][0] + y * weights[j][1];
            }
            v += __shfl_xor_sync(full, v, 1);
            if constexpr (Heads == 32) v += __shfl_xor_sync(full, v, 2);
            if constexpr (Fp8) {
                const auto scale = page[a.track.key_scale_off + (lane >> 2) + r * 8];
                v *= Native ? common::ue8m0_to_float(scale) : ue8m0_to_float(scale);
            }
            s[r] = v;
        }
    }
};

// A verify window shares the page loads across four queries. For short
// partitions no local reduction is needed: each CTA writes disjoint slices
// of the 512-key sets. Inactive or shorter rows contribute zero sentinels.
__device__ __forceinline__ bool verify_window(const IndexerLaunchArgs& a) {
    if (a.is_ragged || a.batch != 1 || a.tokens < 4 || a.tokens > 16 || a.geom.top_k != 512)
        return false;
    const int lane  = threadIdx.x & 31;
    int v           = lane < a.tokens ? visibility(a, lane) : 0;
    const int limit = __reduce_max_sync(full, v);
    if (limit > 32 * 512) return false;
    if (limit <= 512) return true;
    int groups    = idiv_up(a.tokens, 4);
    int splits    = idiv_up(limit, 512);
    int q0        = blockIdx.x % groups * 4;
    const int idx = blockIdx.x / groups;
    int chunks    = (int(gridDim.x) + groups - 1 - int(blockIdx.x % groups)) / groups;
    if (idx * 128 >= splits * 512) return true;
    DecodeMma<4, false> mma[2];
    int vis[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int x  = __shfl_sync(full, v, q0 + j);
        vis[j] = x > 512 ? x : 0;
        if (idx == 0 && !threadIdx.x && x > 512)
            a.tiles[q0 + j] = {q0 + j, 1, 0, x, (q0 + j) * 32, splits};
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        int query = q0 + j * 2 + (lane >> 4);
        if (lane < 16 ? vis[j * 2] : vis[j * 2 + 1])
            mma[j].init(a, query);
        else {
#pragma unroll
            for (int z = 0; z < 4; ++z) mma[j].q[0][z] = {};
        }
    }
    for (int g = idx * 128 + (threadIdx.x >> 5) * 16; g < splits * 512; g += chunks * 128) {
        const auto* page = g < limit ? resolve_page_ptr(a.track, a.table_rows[0], g >> 4) : nullptr;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float s[2]{};
            if (g < limit) mma[j].score(a, page, s);
            int l    = 2 * j + ((lane >> 1) & 1);
            int maxg = vis[l];
            if (maxg && !(lane & 1)) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    int x                            = g + (lane >> 2) + r * 8;
                    a.ws_cands[(q0 + l) * 16384 + x] = x < maxg ? pack_score_key(s[r], x) : 0;
                }
            }
        }
    }
    return true;
}

template <int Heads, bool Fp8, int Threads = 256, bool Native = false, bool Cp = false>
__global__
__launch_bounds__(Threads) void indexer_decode_kernel(const __grid_constant__ IndexerLaunchArgs a) {
    __shared__ Key keys[4096];
    __shared__ TopKShared sm;
    __shared__ int count, next;
    constexpr int stride = Heads ? Threads / 2 : Threads;
    const int tid = threadIdx.x, lane = tid & 31;
    const int k = a.geom.top_k;
    if (!tid) pdl::trigger_dependents();
    if constexpr (!Cp && Heads == 4 && Threads == 256) {
        if (verify_window(a)) return;
    }
    int slot = blockIdx.x;
    while (slot >= 0) {
        // When the entire partition fits in the result, divide its packed
        // output among independent CTAs. No additional candidate storage.
        const bool assist = gridDim.x > unsigned(a.pool);
        const int owners  = gridDim.x / a.pool;
        const int slice   = assist ? slot / a.pool : 0;
        if (slice >= owners) break;
        slot = assist ? slot % a.pool : slot;
        Tile tile{};
        if constexpr (Threads == 512) {
            const int vg = global_visibility(a, 0);
            const int v  = local_visibility_from_global<Cp>(a, vg);
            if (vg <= k || (Cp && v == 0)) break;
            const int parts = min(a.pool, max(1, v / 512));
            if constexpr (Heads == 32) {
                if (a.use_tree && v <= 16384) {
                    if (slot * 256 >= v) break;
                    int g = slot * 256 + (tid >> 5) * 16;
                    if (g >= v) break;
                    DecodeMma<Heads, Fp8, Native> m;
                    m.init(a, 0);
                    float s[2];
                    m.score(a, resolve_page_ptr(a.track, a.table_rows[0], g >> 4), s);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        int x = g + (lane >> 2) + r * 8;
                        if (!(lane & 3) && x < v)
                            a.ws_cands[x] = pack_score_key(
                                s[r], local_to_global_block<Cp, true>(a.track, x));
                    }
                    break;
                }
            }
            if (slot >= parts) break;
            tile = {0, 1, a.table_rows[0], v, 0, parts};
        } else
            tile = decode_tile<Cp>(a, slot);
        if (!tile.splits) break;
        int part  = slot - tile.base;
        int pages = idiv_up(tile.visible, 16);
        int begin = 16 * (pages * part / tile.splits);
        int end   = min(tile.visible, 16 * (pages * (part + 1) / tile.splits));
        if (slice && end - begin > k) break;
        DecodeMma<Heads ? Heads : 4, Fp8, Native> mma;
        if constexpr (Heads) {
            mma.init(a, tile.first);
            if (end - begin <= k && tile.splits > 1) {
                auto* out = a.ws_cands + std::size_t(slot) * k;
                for (int g = begin + slice * stride + (tid >> 5) * 16; g < end;
                     g += stride * owners) {
                    float score[2];
                    mma.score(a, resolve_page_ptr(a.track, tile.row, g >> 4), score);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        int x = g + (lane >> 2) + r * 8;
                        if (!(lane & 3) && x < end)
                            out[x - begin] = pack_score_key(
                                score[r], local_to_global_block<Cp, true>(a.track, x));
                    }
                }
                if (!slice)
                    for (int j = end - begin + tid; j < k; j += Threads) out[j] = 0;
                if constexpr (Threads == 512) break;
                if (slice || (a.queries <= kMaxDynamicPoolBatch && a.queries <= a.pool)) break;
                slot = next_slot(a, next);
                continue;
            }
        }
        if (slice) break;
        Key cutoff = 0;
        int n      = 0;
        while (begin < end) {
            const int stop = min(begin + ((4096 - n) / stride) * stride, end);
            if (!tid) count = n;
            __syncthreads();
            auto append = [&](int g, float score) {
                Key key = pack_score_key(score, local_to_global_block<Cp, Heads != 0>(a.track, g));
                if (key > cutoff) {
                    int i   = cutoff ? atomicAdd(&count, 1) : g - begin;
                    keys[i] = key;
                }
            };
            if constexpr (Heads) {
                // One address per lane covers the whole micro-slab. Only
                // valid pages participate in the table lookup.
                const int first        = begin + (tid >> 5) * 16;
                const int pre          = first + lane * stride;
                unsigned long long ptr = 0;
                if (pre < stop)
                    ptr = reinterpret_cast<unsigned long long>(
                        resolve_page_ptr(a.track, tile.row, pre >> 4));
#pragma unroll 1
                for (int g = first, j = 0; g < stop; g += stride, ++j) {
                    float score[2];
                    const auto p = __shfl_sync(full, ptr, j);
                    if constexpr (Heads == 32 && Threads == 512) {
                        const auto next = __shfl_sync(full, ptr, j + 2);
                        if (g + 2 * stride < stop) {
                            auto address = next + a.track.key_data_off + lane * (Fp8 ? 64 : 128);
                            asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
                        }
                    }
                    mma.score(a, reinterpret_cast<const std::uint8_t*>(p), score);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        int x = g + (lane >> 2) + r * 8;
                        if (!(lane & 3) && x < stop) append(x, score[r]);
                    }
                }
            } else {
                for (int g = begin + tid; g < stop; g += stride)
                    append(g, score_single_block_generic<Fp8>(a, tile.first, tile.row, g));
            }
            __syncthreads();
            n     = cutoff ? count : stop - begin;
            begin = stop;
            if (n > k) {
                compress<4096 / Threads, Cp>(keys, n, k, sm);
                n = k;
                if (begin < end) cutoff = kth(keys, k, sm);
            }
            __syncthreads();
        }
        emit<Cp>(a, tile.first, slot, tile.splits, keys, n);
        if constexpr (Threads == 512) break;
        if (a.queries <= kMaxDynamicPoolBatch && a.queries <= a.pool) break;
        slot = next_slot(a, next);
    }
}

__device__ __forceinline__ int swizzle_d128(int row, int col_elems) {
    return col_elems ^ ((row & 7) << 3);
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

// Use the range of the surviving score words for one cheap histogram
// pass. Keep the entire boundary bin if it fits in the spare slots. With
// many tied scores, return zero to refine the exact score and ID prefix.
template <int items>
__device__ __forceinline__ Key coarse_cutoff(const Key (&keys)[items], unsigned mask, int need,
                                             int* hist) {
    const int lane = threadIdx.x & 31;
    unsigned hi = 0, lo = full;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        if (mask & (1U << j)) {
            hi = max(hi, unsigned(keys[j] >> 32));
            lo = min(lo, unsigned(keys[j] >> 32));
        }
    }
    hi              = __reduce_max_sync(full, hi);
    lo              = __reduce_min_sync(full, lo);
    const int shift = max(0, 25 - __clz(hi - lo));
#pragma unroll
    for (int j = 0; j < 4; ++j) hist[lane * 4 + j] = 0;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < items; ++j)
        if (mask & (1U << j)) atomicAdd(&hist[(unsigned(keys[j] >> 32) - lo) >> shift], 1);
    __syncwarp();
    int bucket = 127 - lane * 4;
    int x = hist[bucket] + hist[bucket - 1] + hist[bucket - 2] + hist[bucket - 3], n = x;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int v = __shfl_up_sync(full, n, d);
        if (lane >= d) n += v;
    }
    int before = n - x;
    int owner  = __ffs(__ballot_sync(full, n >= need)) - 1;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int n = hist[bucket];
        if (before + n < need) {
            before += n;
            --bucket;
        }
    }
    bucket          = __shfl_sync(full, bucket, owner);
    before          = __shfl_sync(full, before, owner);
    const bool fits = before + hist[bucket] <= need + selection_slack;
    __syncwarp();
    return fits ? Key(lo + (unsigned(bucket) << shift)) << 32 : 0;
}

// Refine the kth prefix in one warp, skipping common high bits (particularly
// useful for dense ties). The packed key is unique at bit zero.
template <bool Streaming = false>
__device__ __forceinline__ Key warp_select(Key* data, int count, int k, int* hist,
                                           int* retained = nullptr, bool intermediate = false) {
    const int lane      = threadIdx.x & 31;
    constexpr int items = pitch_qsa / 32;
    Key keys[items];
    unsigned mask = 0;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        int i = lane + j * 32;
        if (i < count) mask |= 1U << j;
        keys[j] = i < count ? data[i] : 0;
    }
    int need      = k;
    Key threshold = 0;
    if constexpr (Streaming) {
        // A binary split at zero avoids serializing most of a signed tile
        // on just two exponent bins in the first radix round.
        unsigned positive = 0;
#pragma unroll
        for (int j = 0; j < items; ++j)
            if (keys[j] >> 63) positive |= 1u << j;
        const int n = __reduce_add_sync(full, __popc(positive));
        if (n >= k) {
            mask = positive;
            if (n == k || (intermediate && n <= k + selection_slack)) threshold = Key(1) << 63;
        } else {
            mask &= ~positive;
            need -= n;
        }
        if (!threshold && intermediate)
            threshold=coarse_cutoff(keys,mask,need,hist);
    }
    while (!threshold) {
        Key largest, smallest;
        if constexpr (Streaming) {
            // Use 32-bit extrema until all contenders have identical
            // scores. Only a tie or a single missing winner needs ID bits.
            unsigned hi = 0, lo = full;
#pragma unroll
            for (int j = 0; j < items; ++j) {
                const unsigned score = keys[j] >> 32;
                if (mask & (1U << j)) {
                    hi = max(hi, score);
                    lo = min(lo, score);
                }
            }
            hi       = __reduce_max_sync(full, hi);
            lo       = __reduce_min_sync(full, lo);
            largest  = Key(hi) << 32;
            smallest = Key(lo) << 32;
            if (hi == lo || need == 1) {
                unsigned mx = 0, mn = full;
#pragma unroll
                for (int j = 0; j < items; ++j) {
                    if ((mask & (1U << j)) && unsigned(keys[j] >> 32) == hi) {
                        mx = max(mx, unsigned(keys[j]));
                        mn = min(mn, unsigned(keys[j]));
                    }
                }
                largest |= __reduce_max_sync(full, mx);
                smallest |= __reduce_min_sync(full, mn);
            }
        } else {
            Key hi = 0, lo = ~Key(0);
#pragma unroll
        for (int j = 0; j < items; ++j) {
            if (mask & (1U << j)) {
                hi = max(hi, keys[j]);
                lo = min(lo, keys[j]);
            }
        }
        unsigned high     = __reduce_max_sync(full, unsigned(hi >> 32));
        unsigned low      = __reduce_min_sync(full, unsigned(lo >> 32));
        unsigned mx       = __reduce_max_sync(full, high == (hi >> 32) ? unsigned(hi) : 0U);
        unsigned mn       = __reduce_min_sync(full, low == (lo >> 32) ? unsigned(lo) : full);
        largest           = Key(high) << 32 | mx;
        smallest          = Key(low) << 32 | mn;
        }
        if (need == 1) {
            threshold = largest;
            break;
        }
        const int shift = max(0, 57 - static_cast<int>(__clzll(largest ^ smallest)));
#pragma unroll
        for (int j = 0; j < 4; ++j) hist[lane * 4 + j] = 0;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < items; ++j)
            if (mask & (1U << j)) atomicAdd(&hist[(keys[j] >> shift) & 127], 1);
        __syncwarp();
        const int b = 127 - lane * 4;
        int a = hist[b], c = hist[b - 1], d = hist[b - 2], e = hist[b - 3];
        int sum = a + c + d + e;
#pragma unroll
        for (int s = 1; s < 32; s *= 2) {
            const int x = __shfl_up_sync(full, sum, s);
            if (lane >= s) sum += x;
        }
        int before     = sum - a - c - d - e;
        const int best = __ffs(__ballot_sync(full, sum >= need)) - 1;
        int bucket     = b;
        if (need > before + a) {
            before += a;
            --bucket;
            if (need > before + c) {
                before += c;
                --bucket;
                if (need > before + d) {
                    before += d;
                    --bucket;
                }
            }
        }
        need -= __shfl_sync(full, before, best);
        bucket = __shfl_sync(full, bucket, best);
        if constexpr (Streaming) {
            // For an intermediate prune we can retain the entire boundary
            // bin. Every discarded key still has at least k better keys.
            if (intermediate && hist[bucket] - need <= selection_slack) {
                const Key lower = (largest & ~(Key(127) << shift)) | (Key(bucket) << shift);
                threshold       = lower & (~Key(0) << shift);
                break;
            }
        }
        if (!shift) {
            threshold = (largest & ~Key(127)) | bucket;
            break;
        }
#pragma unroll
        for (int j = 0; j < items; ++j)
            if (int((keys[j] >> shift) & 127) != bucket) mask &= ~(1U << j);
        __syncwarp();
    }
    mask = 0;
#pragma unroll
    for (int j = 0; j < items; ++j)
        if (lane + j * 32 < count && keys[j] >= threshold) mask |= 1U << j;
    int sum = __popc(mask);
#pragma unroll
    for (int s = 1; s < 32; s *= 2) {
        int v = __shfl_up_sync(full, sum, s);
        if (lane >= s) sum += v;
    }
    if constexpr (Streaming) *retained = __shfl_sync(full, sum, 31);
    int i = sum - __popc(mask);
#pragma unroll
    for (int j = 0; j < items; ++j)
        if (mask & (1U << j)) data[i++] = keys[j];
    __syncwarp();
    return threshold;
}

#include "shared/sm12x/attention/indexer/weighted.cuh"

// For a complete short split the block ID is implicit in the column, so
// one worker can hold twice as many entries before the first compression.
__device__ __forceinline__ void short_select(Key* buf, int start, int n, int k, int* hist) {
    constexpr int items = short_columns / 32;
    const int lane      = threadIdx.x & 31;
    const auto* src     = reinterpret_cast<const unsigned*>(buf);
    unsigned score[items];
    unsigned hi = 0;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        int i    = j * 32 + lane;
        score[j] = i < n ? src[i] : 0;
        hi       = max(hi, score[j]);
    }
    hi            = __reduce_max_sync(full, hi);
    int need      = k;
    unsigned base = 0, end = full;
    int last = n;
    // The anchored pass narrows to 18 bits. If it misses the boundary,
    // restart from the high byte. Resolve any remaining exact ties by ID.
    for (int pass = -1; pass < 5 && n > k; ++pass) {
        unsigned anchor = hi - min(hi, (4U << 23) - 1);
        int shift       = pass < 0 ? 18 : max(0, 25 - pass * 7);
        unsigned origin = pass < 0 ? anchor : base;

#pragma unroll
        for (int j = 0; j < 4; ++j) hist[lane * 4 + j] = 0;
        __syncwarp();
#pragma unroll
        for (int j = 0; j < items; ++j) {
            if (score[j] - base <= end - base) {
                unsigned bucket = (max(score[j], origin) - origin) >> shift;
                if (bucket) atomicAdd(&hist[bucket], 1);
            }
        }
        __syncwarp();
        int b   = 127 - lane * 4;
        int x   = hist[b] + hist[b - 1] + hist[b - 2] + hist[b - 3];
        int sum = x;
#pragma unroll
        for (int s = 1; s < 32; s *= 2) {
            int v = __shfl_up_sync(full, sum, s);
            if (lane >= s) sum += v;
        }
        const int total = __shfl_sync(full, sum, 31);
        if (total < need) {
            if (pass == -1) {
                __syncwarp();
                continue;
            }
            base = origin;
            end  = min(end, base + ((1U << shift) - 1));
            need -= total;
            __syncwarp();
            continue;
        }
        int before = sum - x;
        int owner  = __ffs(__ballot_sync(full, sum >= need)) - 1;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int count = hist[b];
            if (before + count < need) {
                before += count;
                --b;
            }
        }
        unsigned cut = __shfl_sync(full, b, owner);

        need -= __shfl_sync(full, before, owner);
        base    = origin + (cut << shift);
        end     = min(end, base + ((1U << shift) - 1));
        int cnt = hist[cut];
        __syncwarp();
        if (need == cnt) {
            need = 0;
            break;
        }
        if (cnt <= 32) {
            unsigned fill = 0;
#pragma unroll
            for (int j = 0; j < items; ++j) {
                bool candidate = score[j] >= base && score[j] <= end;
                unsigned live  = __ballot_sync(full, candidate);
                if (candidate) {
                    const int idx  = fill + __popc(live & ((1U << lane) - 1));
                    hist[idx]      = score[j];
                    hist[idx + 32] = j * 32 + lane;
                }
                fill += __popc(live);
            }
            __syncwarp();
            unsigned mine = lane < cnt ? unsigned(hist[lane]) : 0;
            int better    = 0;
#pragma unroll 8
            for (int j = 0; j < cnt; ++j) {
                unsigned val = hist[j];
                better += val > mine || (val == mine && j < lane);
            }
            int owner = __ffs(__ballot_sync(full, lane < cnt && better == need - 1)) - 1;
            base      = __shfl_sync(full, mine, owner);
            last      = hist[owner + 32];
            need      = 0;
            break;
        }
        if (pass == -1) pass = 1;
    }
    if (need > 0 && n > k) {
#pragma unroll
        for (int j = 0; j < items; ++j) {
            unsigned ties = __ballot_sync(full, score[j] == base);
            if (need > 0 && __popc(ties) >= need) {
                int owner =
                    __ffs(__ballot_sync(full, score[j] == base &&
                                                  __popc(ties & ((1U << lane) - 1)) == need - 1)) -
                    1;
                last = j * 32 + owner;
            }
            need -= __popc(ties);
        }
    }
    int index = 0;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int i = j * 32 + lane;
        unsigned v  = score[j];

        const unsigned less = (1U << lane) - 1;
        bool take           = i < n && (v > base || (v == base && i <= last));
        unsigned live       = __ballot_sync(full, take);
        if (take)
            buf[index + __popc(live & less)] = (Key(v | 0x80000000U) << 32) | ~unsigned(start + i);
        index += __popc(live);
    }
    for (int i = lane + n; i < k; i += 32) buf[i] = 0;
    __syncwarp();
}

// Each warp owns two four-head queries and shares K with all other warps.
// Packed survivors remain private to this worker until its last iteration.
template <int Width>
__global__
__launch_bounds__(Width *
                  16) void indexer_prefill_kernel(const __grid_constant__ IndexerLaunchArgs a) {
    constexpr int Threads = Width * 16;
    constexpr int columns = 64;
    __shared__ __align__(16) __nv_bfloat16 sm[2][columns][128];
    __shared__ int hist[Width / 2][128], next;
    int tid = threadIdx.x, warp = tid / 32, lane = tid & 31, slot = blockIdx.x;
    while (slot >= 0) {
        const auto tile = planned_tile(a, slot);
        if (!tile.splits) break;
        const int part   = slot - tile.base;
        const int chunks = idiv_up(tile.visible, columns);
        const int begin  = columns * (part * chunks / tile.splits);
        const int end    = min(tile.visible, columns * ((part + 1) * chunks / tile.splits));
        int q0           = tile.first + warp * 2;
        int k            = a.geom.top_k;
        Key* buf         = a.ws_cands + (blockIdx.x * Width + warp * 2) * pitch_qsa;
        int visible[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            int v      = warp * 2 + j < tile.count ? visibility(a, q0 + j) : 0;
            visible[j] = v > k ? v : 0;
        }
        unsigned long long pages[2]{};
        auto stage = [&](int g, int b) {
            const int stripe = ((g - begin) / 64) % 32;
            if (stripe == 0) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int pre = g + lane * 64 + (tid >> 8) * 16 + i * 32;
                    pages[i]      = pre < end ? reinterpret_cast<unsigned long long>(
                                               resolve_page_ptr(a.track, tile.row, pre >> 4))
                                              : 0;
                }
            }
#pragma unroll
            for (int chunk = 0; chunk < 2; ++chunk) {
                const int i = tid + chunk * Threads;
                int r = i >> 4, c = (i & 15) * 8;
                auto* page =
                    reinterpret_cast<const std::uint8_t*>(__shfl_sync(full, pages[chunk], stripe));
                if (g + r < end) {
                    auto* p = reinterpret_cast<const __nv_bfloat16*>(page + a.track.key_data_off);
                    cp_async_16_cg(&sm[b][r][swizzle_d128(r, c)], p + (r & 15) * 128 + c);
                }
            }
            cp_async_commit();
        };
        stage(begin, 0);
        unsigned q[8][2];
        int qid  = q0 + (lane >> 4);
        auto* qp = static_cast<const __nv_bfloat16*>(a.index_query) +
                   (std::int64_t(qid) * 4 + ((lane >> 2) & 3)) * 128;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
                q[s][j] = (lane < 16 ? visible[0] : visible[1])
                              ? common::load_vec<unsigned>(qp + s * 16 + (lane & 3) * 2 + j * 8)
                              : 0;
        }
        auto scan = [&]<bool short_part>() {
            Key cut[2]{};
            int n[2]{};
            for (int g = begin, b = 0; g < end; g += columns, b ^= 1) {
                cp_async_wait<0>();
                __syncthreads();
                if (g + columns < end) stage(g + columns, b ^ 1);
                float acc[4][4]{};
#pragma unroll
                for (int s = 0; s < 8; ++s) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int r = j * 16 + (lane & 15), c = s * 16 + (lane >> 4) * 8;
                        unsigned a0, a1, a2, a3;
                        common::ldmatrix_x4(a0, a1, a2, a3,
                                            common::smem_addr(&sm[b][r][swizzle_d128(r, c)]));
                        common::mma_bf16(acc[j][0], acc[j][1], acc[j][2], acc[j][3], a0, a1, a2, a3,
                                         q[s][0], q[s][1]);
                    }
                }
                const int half = (lane >> 1) & 1;
                if constexpr (short_part) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float s0    = fmaxf(acc[j][0], 0.f) + fmaxf(acc[j][1], 0.f);
                        float s1    = fmaxf(acc[j][2], 0.f) + fmaxf(acc[j][3], 0.f);
                        float other = __shfl_xor_sync(full, (lane & 1) ? s0 : s1, 1);
                        s0 += other;
                        s1 += other;
                        int col = g + j * 16 + (lane >> 2) + (lane & 1) * 8;
                        reinterpret_cast<float*>(buf + half * pitch_qsa)[col - begin] =
                            lane & 1 ? s1 : s0;
                    }
                    continue;
                }
                int cnt           = half ? n[1] : n[0];
                const Key kth_key = half ? cut[1] : cut[0];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s0    = fmaxf(acc[j][0], 0.f) + fmaxf(acc[j][1], 0.f);
                    float s1    = fmaxf(acc[j][2], 0.f) + fmaxf(acc[j][3], 0.f);
                    float other = __shfl_xor_sync(full, (lane & 1) ? s0 : s1, 1);
                    s0 += other;
                    s1 += other;
                    int col       = g + j * 16 + (lane >> 2) + (lane & 1) * 8;
                    Key key       = pack_score_key(lane & 1 ? s1 : s0, col);
                    bool keep     = key > kth_key && col < (half ? visible[1] : visible[0]);
                    unsigned live = __ballot_sync(full, keep) & (half ? 0xccccccccU : 0x33333333U);
                    if (keep) buf[half * pitch_qsa + cnt + __popc(live & ((1U << lane) - 1))] = key;
                    cnt += __popc(live);
                }
                n[0] = __shfl_sync(full, cnt, 0);
                n[1] = __shfl_sync(full, cnt, 2);
                if (n[0] > pitch_qsa - columns || n[1] > pitch_qsa - columns ||
                    g + columns >= end) {
                    __syncwarp();
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (n[j] > k) {
                            cut[j] = warp_select(buf + j * pitch_qsa, n[j], k, hist[warp]);
                            n[j]   = k;
                        }
                    }
                }
            }
#pragma unroll 1
            for (int j = 0; j < 2; ++j) {
                Key* src   = buf + j * pitch_qsa;
                int limit  = j ? visible[1] : visible[0];
                int filled = j ? n[1] : n[0];
                if constexpr (short_part) {
                    __syncwarp();
                    short_select(src, begin, max(0, min(end, limit) - begin), k, hist[warp]);
                    filled = k;
                }
                if (tile.splits == 1) {
                    if (limit) {
                        auto* dst = a.out_block_ids + std::size_t(q0 + j) * k;
                        for (int i = lane; i < k; i += 32) dst[i] = unpack_block_id(src[i]);
                        if (!lane) a.out_block_counts[q0 + j] = k;
                    }
                } else {
                    for (int i = filled + lane; i < k; i += 32) src[i] = 0;
                }
            }
        };
        if (end - begin <= short_columns)
            scan.template operator()<true>();
        else
            scan.template operator()<false>();
        slot = next_slot(a, next);
    }
    if (!tid) pdl::trigger_dependents();
}

template <bool Cp = false>
__global__
__launch_bounds__(512) void indexer_combine_kernel(const __grid_constant__ IndexerLaunchArgs a) {
    __shared__ TopKShared sm;
    if (!threadIdx.x) pdl::trigger_dependents();
    const int vg = global_visibility(a, 0);
    const int v  = local_visibility_from_global<Cp>(a, vg);
    if (vg <= a.geom.top_k || v <= 16384) {
        // The next consumer reads the leaves directly on this path.
        pdl::wait_for_dependencies();
        return;
    }
    const int parts = min(a.pool, v / 512);
    if (int(blockIdx.x) * Layout::fan_in >= parts) return;
    pdl::wait_for_dependencies();
    Key keys[Layout::fan_in];
#pragma unroll
    for (int j = 0; j < Layout::fan_in; ++j) {
        int i   = blockIdx.x * Layout::fan_in + j;
        keys[j] = i < parts ? a.ws_cands[i * 512 + threadIdx.x] : 0;
    }
    Key* dest = a.ws_cands + (a.pool + blockIdx.x) * 512;
    fast_select_topk<false, Cp>(keys, 512, sm, [&](int i, Key key) { dest[i] = key; });
}

// A 512-thread merge consumes at most 16 leaves with 16 items per lane.
constexpr int weighted_merge_limit = 16;

// Each parent reduces eight consecutive leaves. For long rows the final
// parent to publish its result also reduces the row. Short rows need only
// the root even though their graph reserves the same number of CTAs.
template <bool Cp = false>
__device__ __forceinline__ void weighted_parent(const IndexerLaunchArgs& a, int part, const Tile& t,
                                                TopKShared& sm) {
    Key keys[Layout::fan_in];
#pragma unroll
    for (int j = 0; j < Layout::fan_in; ++j) {
        const int i    = part * Layout::fan_in + j;
        const auto idx = std::size_t(t.base + i) * 512;
        keys[j]        = i < t.splits ? a.ws_cands[idx + threadIdx.x] : 0;
    }
    const auto base = a.pool + t.base / Layout::fan_in + part;
    auto* dest      = a.ws_cands + std::size_t(base) * 512;
    if constexpr (Cp) {
        fast_select_topk<false, true>(keys, 512, sm, [&](int j, Key x) { dest[j] = x; });
    } else if (__syncthreads_or(keys[0] == 0)) {
        // A parent at the visible tail can have fewer than 512 valid
        // candidates, even none for a shorter sibling query. Leaf intervals
        // are consecutive, so an incomplete first leaf is the entire set.
        dest[threadIdx.x] = keys[0];
    } else {
        fast_select_topk<false, false>(keys, 512, sm, [&](int j, Key x) { dest[j] = x; });
    }
}

template <int Items, bool Weighted = false, bool Dense = false, bool Cp = false>
__device__ __forceinline__ void merge_cta(const IndexerLaunchArgs& a, int q, const Tile& tile,
                                          int width, int pitch, TopKShared& sm) {
    const int k = Weighted ? 512 : a.geom.top_k;
    Key keys[Items];
    if constexpr (Dense) {
        // Batched rows have contiguous leaves. Read one aligned pair of
        // ranked keys per lane. Every leaf contains exactly 512 slots.
        const auto* row = a.ws_cands + std::size_t(tile.base) * 512;
#pragma unroll
        for (int j = 0; j < Items / 2; ++j) {
            const int i     = 2 * (threadIdx.x + blockDim.x * j);
            const auto v    = i < tile.splits * 512 ? common::load_vec<ulonglong2>(row + i)
                                                    : make_ulonglong2(0, 0);
            keys[2 * j]     = v.x;
            keys[2 * j + 1] = v.y;
        }
    } else {
#pragma unroll
        for (int j = 0; j < Items; ++j) {
            int i = threadIdx.x + blockDim.x * j;
            if (!Weighted && width == 1) {
                keys[j] = i < min(tile.splits * k, tile.visible)
                              ? a.ws_cands[std::size_t(tile.base) * k + i]
                              : 0;
                continue;
            }
            if (k == 512) {
                const int part   = i >> 9;
                const auto index = std::size_t(tile.base + part) * width + q - tile.first;
                keys[j]          = part < tile.splits
                                       ? a.ws_cands[index * (Weighted ? 512 : pitch) + (i & 511)]
                                       : 0;
                continue;
            }
            int part = i / k;
            const auto offset =
                (std::size_t(tile.base + part) * width + (q - tile.first)) * pitch + i % k;
            keys[j] = part < tile.splits ? a.ws_cands[offset] : 0;
        }
    }
    if constexpr (Cp) {
        auto* out_keys    = a.out_block_keys + std::size_t(q) * k;
        auto* out_ids     = a.out_block_ids ? a.out_block_ids + std::size_t(q) * k : nullptr;
        const int emitted = fast_select_topk<Weighted, true>(keys, k, sm, [&](int idx, Key key) {
            out_keys[idx] = key;
            if (out_ids && key) out_ids[idx] = unpack_block_id(key);
        });
        if (!threadIdx.x && a.out_block_counts) a.out_block_counts[q] = emitted;
    } else {
        auto* ids = a.out_block_ids + std::size_t(q) * k;
        fast_select_topk<Weighted, false>(keys, k, sm,
                                          [&](int idx, Key key) { ids[idx] = unpack_block_id(key); });
        if (!threadIdx.x) a.out_block_counts[q] = k;
    }
}

template <int Threads, bool Weighted = false, bool Cp = false>
__global__
__launch_bounds__(Threads) void indexer_merge_kernel(const __grid_constant__ IndexerLaunchArgs a,
                                                     int width, int pitch, bool planned) {
    __shared__ TopKShared sm;
    const int parents = Weighted && Threads == 512 ? int(gridDim.x) / a.queries : 1;
    const int q       = blockIdx.x / parents;
    const int part    = blockIdx.x % parents;
    const int end     = query_end(a, q);
    if (!part && a.selection_end && !threadIdx.x) a.selection_end[q] = end;
    const int vg = end >> (__ffs(a.geom.block_tokens) - 1);
    const int vl = local_visibility_from_global<Cp>(a, vg);
    if (vg <= a.geom.top_k) {
        if (part) return;
        if constexpr (Cp) {
            const int k = a.geom.top_k;
            auto* dst   = a.out_block_keys + std::size_t(q) * k;
            for (int i = threadIdx.x; i < k; i += blockDim.x) {
                dst[i] = i < vl ? pack_score_key(kRegime1SentinelScore,
                                                 local_to_global_block<true>(a.track, i))
                                : Key(0);
            }
            if (a.out_block_ids) {
                auto* ids = a.out_block_ids + std::size_t(q) * k;
                for (int i = threadIdx.x; i < vl; i += blockDim.x) {
                    ids[i] = static_cast<std::int32_t>(local_to_global_block<true>(a.track, i));
                }
            }
            if (a.out_block_counts && !threadIdx.x) a.out_block_counts[q] = vl;
        } else {
            for (int i = threadIdx.x; i < vl; i += blockDim.x)
                a.out_block_ids[std::size_t(q) * a.geom.top_k + i] = i;
            if (!threadIdx.x) a.out_block_counts[q] = vl;
        }
        return;
    }
    if constexpr (Cp) {
        if (vl == 0) {
            if (part) return;
            const int k = a.geom.top_k;
            auto* dst   = a.out_block_keys + std::size_t(q) * k;
            for (int i = threadIdx.x; i < k; i += blockDim.x) dst[i] = Key(0);
            if (a.out_block_counts && !threadIdx.x) a.out_block_counts[q] = 0;
            return;
        }
    }
    Tile t{};
    // Only single-query decode skips the descriptor. Its tree writes
    // parents immediately after the leaves.
    if (!Weighted && a.queries == 1 && a.use_tree) {
        t.splits = idiv_up(vl, 512);
        if (vl > 16384) {
            t.splits = idiv_up(min(vl / 512, a.pool), Layout::fan_in);
            t.base   = a.pool;
        }
        pdl::wait_for_dependencies();
    } else if (!Weighted && a.queries == 1) {
        t.splits = min(a.pool, max(1, vl / 512));
        pdl::wait_for_dependencies();
    } else {
        pdl::wait_for_dependencies();
        t = a.tiles[planned ? a.query_tile[q] : q];
    }
    if constexpr (Cp && Weighted) {
        if (t.splits < 0) {
            if (part) return;
            const auto* src = a.ws_cands + std::size_t(t.base) * 512;
            auto* out_keys  = a.out_block_keys + std::size_t(q) * 512;
            auto* out_ids   = a.out_block_ids ? a.out_block_ids + std::size_t(q) * 512 : nullptr;
            for (int i = threadIdx.x; i < 512; i += blockDim.x) {
                const Key kv = src[i];
                out_keys[i]  = kv;
                if (out_ids && i < vl) out_ids[i] = unpack_block_id(kv);
            }
            if (a.out_block_counts && !threadIdx.x) a.out_block_counts[q] = vl;
            return;
        }
    }
    if (t.splits <= 1 && !(!Weighted && a.queries == 1 && a.use_tree)) return;
    if constexpr (Weighted && Threads == 512) {
        if (t.splits > weighted_merge_limit) {
            if (part * Layout::fan_in >= t.splits) return;
            weighted_parent<Cp>(a, part, t, sm);
            t.splits = idiv_up(t.splits, Layout::fan_in);
            t.base   = a.pool + t.base / Layout::fan_in;
            // Make all parent writes visible to the last CTA through the
            // per-row arrival counter. No CTA waits for another to run.
            __syncthreads();
            const bool last =
                !threadIdx.x && __nv_atomic_fetch_add(a.query_tile + q, 1, __NV_ATOMIC_ACQ_REL,
                                                      __NV_THREAD_SCOPE_DEVICE) == t.splits - 1;
            if (!__syncthreads_or(last)) return;
        } else if (part)
            return;
    }
    // A partial leaf of the direct KPool path has an implicit tail.
    // The other layouts explicitly zero-pad their partition results.
    t.visible = a.queries == 1 && a.use_tree ? vl : INT_MAX;
    if constexpr (!Weighted) {
        width = Threads == 512 ? Layout::query_width : 1;
        pitch = Threads == 512 ? pitch_qsa : a.geom.top_k;
    }
    if constexpr (Threads == 256) {
        if (t.splits <= 2)
            merge_cta<4, Weighted, true, Cp>(a, q, t, width, pitch, sm);
        else if (t.splits <= 4)
            merge_cta<8, Weighted, true, Cp>(a, q, t, width, pitch, sm);
        else
            merge_cta<16, Weighted, true, Cp>(a, q, t, width, pitch, sm);
    } else if constexpr (Threads == 512 && Weighted) {
        if (t.splits <= 4)
            merge_cta<4, Weighted, false, Cp>(a, q, t, width, pitch, sm);
        else if (t.splits <= 8)
            merge_cta<8, Weighted, false, Cp>(a, q, t, width, pitch, sm);
        else
            merge_cta<16, Weighted, false, Cp>(a, q, t, width, pitch, sm);
    } else if constexpr (Threads == 512) {
        if (t.splits <= 10)
            merge_cta<10, false, false, Cp>(a, q, t, width, pitch, sm);
        else
            merge_cta<16, false, false, Cp>(a, q, t, width, pitch, sm);
    } else if constexpr (Weighted) {
        // The number of active leaves varies across graph replays.
        // Load and reduce only the registers needed by this row.
        if (t.splits <= 2)
            merge_cta<1, true, false, Cp>(a, q, t, width, pitch, sm);
        else if (t.splits <= 4)
            merge_cta<2, true, false, Cp>(a, q, t, width, pitch, sm);
        else if (t.splits <= 8)
            merge_cta<4, true, false, Cp>(a, q, t, width, pitch, sm);
        else if (t.splits <= 16)
            merge_cta<8, true, false, Cp>(a, q, t, width, pitch, sm);
        else
            merge_cta<16, true, false, Cp>(a, q, t, width, pitch, sm);
    } else if (t.splits * a.geom.top_k <= 4096)
        merge_cta<4, false, false, Cp>(a, q, t, width, pitch, sm);
    else if (t.splits * a.geom.top_k <= 6144)
        merge_cta<6, false, false, Cp>(a, q, t, width, pitch, sm);
    else if (t.splits * a.geom.top_k <= 8192)
        merge_cta<8, false, false, Cp>(a, q, t, width, pitch, sm);
    else
        merge_cta<16, false, false, Cp>(a, q, t, width, pitch, sm);
}

template <int N>
__global__ __launch_bounds__(512) void sparse_block_topk_merge_fast_kernel(
    const __grid_constant__ TopkMergeLaunchArgs a) {
    __shared__ TopKShared sm;
    __shared__ Key selected[512];
    const int tid = threadIdx.x;
    const int q   = blockIdx.x;
    Key keys[N];
#pragma unroll
    for (int r = 0; r < N; ++r) {
        keys[r] = (r < int(a.cp_size) && tid < a.top_k)
                      ? a.gathered_keys[(std::size_t(r) * a.queries + q) * a.top_k + tid]
                      : Key(0);
    }
    const int n_sel = fast_select_topk<false, true>(
        keys, a.top_k, sm, [&](int idx, Key key) { selected[idx] = key; });
    __syncthreads();
    std::int32_t my_id = 0;
    bool owned         = false;
    if (tid < n_sel) {
        const std::uint32_t gg = static_cast<std::uint32_t>(unpack_block_id(selected[tid]));
        if (((gg / a.blocks_per_page) % a.cp_size) == a.cp_rank) {
            owned = true;
            my_id = static_cast<std::int32_t>(gg);
        }
    }
    const int pos = prefix(owned ? 1 : 0, sm.sums);
    if (owned) a.out_block_ids[std::size_t(q) * a.top_k + pos] = my_id;
    if (tid == 511) a.out_block_counts[q] = pos + (owned ? 1 : 0);
}

__global__ __launch_bounds__(512) void sparse_block_topk_merge_general_kernel(
    const __grid_constant__ TopkMergeLaunchArgs a) {
    __shared__ TopKShared sm;
    __shared__ Key buf[4096];
    const int tid = threadIdx.x;
    const int q   = blockIdx.x;
    int n_kept    = 0;
    int r         = 0;
    while (r < int(a.cp_size)) {
        int n = n_kept;
        while (r < int(a.cp_size) && n + a.top_k <= 4096) {
            const Key* src = a.gathered_keys + (std::size_t(r) * a.queries + q) * a.top_k;
            for (int i = tid; i < a.top_k; i += 512) buf[n + i] = src[i];
            n += a.top_k;
            ++r;
        }
        __syncthreads();
        Key keys[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = tid + j * 512;
            keys[j]       = idx < n ? buf[idx] : Key(0);
        }
        __syncthreads();
        n_kept = fast_select_topk<false, true>(
            keys, a.top_k, sm, [&](int idx, Key key) { buf[idx] = key; });
        __syncthreads();
    }
    int out_base = 0;
    for (int chunk = 0; chunk < n_kept; chunk += 512) {
        const int idx      = chunk + tid;
        std::int32_t my_id = 0;
        bool owned         = false;
        if (idx < n_kept) {
            const std::uint32_t gg = static_cast<std::uint32_t>(unpack_block_id(buf[idx]));
            if (((gg / a.blocks_per_page) % a.cp_size) == a.cp_rank) {
                owned = true;
                my_id = static_cast<std::int32_t>(gg);
            }
        }
        const int pos = prefix(owned ? 1 : 0, sm.sums);
        if (owned) a.out_block_ids[std::size_t(q) * a.top_k + out_base + pos] = my_id;
        const int chunk_cnt =
            __reduce_add_sync(full, (tid & 31) < 16 ? sm.sums[tid & 31] : 0);
        out_base += chunk_cnt;
        __syncthreads();
    }
    if (tid == 0) a.out_block_counts[q] = out_base;
}

} // namespace

void launch_sparse_block_indexer(IndexerLaunchArgs a, const common::ChipHardwareProfile& hw,
                                 int device, cudaStream_t stream) {
    const bool cp  = (a.track.cp_size > 1U) || (a.out_block_keys != nullptr);
    const bool qsa = !cp && a.geom.head_dim == 128 && a.geom.index_heads == 4 && !a.geom.weighted &&
                     !a.track.is_fp8 && a.track.blocks_per_page == 16;
    const bool kpool =
        a.geom.head_dim == 128 && a.geom.index_heads == 32 && a.track.blocks_per_page == 16;
    const bool streaming =
        kpool && a.geom.top_k == 512 && (!a.track.is_fp8 || a.geom.hadamard_keys);
    if (a.geom.hadamard_keys) {
        if (streaming)
            prepare_index_query<true><<<idiv_up(a.queries * 32, 4), 128, 0, stream>>>(a);
        else
            prepare_index_query<false>
                <<<idiv_up(a.queries * a.geom.index_heads, 4), 128, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
    }
    if (streaming) {
        const auto launch = [&]<int Width, bool Fp8, bool Cp>() {
            constexpr auto kernel = indexer_weighted_kernel<Width, Fp8, false, false, Cp>;
            const int groups      = idiv_up(a.tokens, Width) * a.batch;
            // Limit simultaneous workers by the shared memory needed for
            // both key stages, histograms and per-warp candidate queues.
            const int resident = hw.sm_count * (Width == 8   ? 1
                                                : Width == 4 ? 2
                                                : Width == 2 ? 3
                                                : Fp8        ? 5
                                                             : 4);
            const int slots    = int(a.candidate_bytes / sizeof(Key) / 512 / Width);
            a.pool             = std::min(resident, slots);
            int workers        = std::max(1, a.pool / groups);
            // Reserve a parent for each group of leaves. Round direct
            // scans to the next power of two where the fixed pool permits,
            // keeping the resident worker count for longer histories.
            const int available = slots / groups / (Layout::fan_in + 1) * Layout::fan_in;
            if (a.is_ragged) {
                indexer_plan_kernel<Cp><<<1, 512, 0, stream>>>(a, Width);
                CUDA_CHECK(cudaGetLastError());
            } else {
                // Fill the last wave by subdividing a tile into balanced
                // partitions. Avoid multiplying work for already large grids.
                if ((groups < resident || (Width == 8 && groups <= 2 * resident)) &&
                    resident % groups) {
                    const int balanced = resident / std::gcd(groups, resident);
                    if (balanced <= 3 * workers && balanced * groups <= slots) workers = balanced;
                }
                if (workers > 32) {
                    workers = std::max(32, std::min({workers / Layout::fan_in * Layout::fan_in,
                                                     available, Layout::leaf_count}));
                }
                a.pool = groups * workers;
            }
            // Stripe direct leaves across fewer CTAs than leaf slots.
            // When several tiles share a history, a wider merge avoids
            // incremental pruning up to 8192 pools without rereading K.
            const bool expanded = Width == 4 && a.tokens >= 16 && !a.is_ragged && workers >= 6 &&
                                  workers <= weighted_merge_limit;
            const int padded   = expanded                        ? weighted_merge_limit
                                 : workers > 16 && workers <= 32 ? 32
                                 : workers >= 3 && workers <= 8
                                     ? (Width == 8 || (a.tokens <= Width && groups >= 32) ? 4 : 8)
                                     : workers;
            const int capacity = !a.is_ragged && workers > 32
                                     ? std::min(int(std::bit_ceil(unsigned(workers))), available)
                                     : std::max(workers, std::min(padded, slots / groups));
            // With two full waves, each paired worker gets one eight-query
            // direct scan or two independent four-query streaming scans.
            auto score = kernel;
            int shared = 0;
            if constexpr (Fp8 && Width == 4) {
                if (!a.is_ragged && a.tokens % (2 * Width) == 0 && workers > 1 && workers <= 8 &&
                    groups * workers == 2 * resident) {
                    constexpr auto paired = indexer_weighted_kernel<Width, Fp8, true, false, Cp>;
                    shared =
                        common::prepare_shared<sizeof(WeightedStorage<Width, Fp8>), paired, true>(
                            device);
                    score = paired;
                } else if (!a.is_ragged && workers > 32 && workers % partitions_per_parent == 0 &&
                           workers / partitions_per_parent * Layout::fan_in <= capacity) {
                    constexpr auto wide = indexer_weighted_kernel<Width, Fp8, false, true, Cp>;
                    shared =
                        common::prepare_shared<sizeof(WeightedStorage<Width, Fp8>), wide, true>(
                            device);
                    score = wide;
                }
            }
            if (!shared)
                shared = common::prepare_shared<sizeof(WeightedStorage<Width, Fp8>), kernel, true>(
                    device);
            if (Fp8 && !a.is_ragged) {
                CUDA_CHECK(pdl::launch_dependent({dim3(unsigned(std::min(resident, a.pool))),
                                                  dim3(Width * 32), std::size_t(shared), stream},
                                                 score, a, groups, workers, capacity));
            } else {
                kernel<<<std::min(resident, a.pool), Width * 32, shared, stream>>>(
                    a, groups, workers, capacity);
                CUDA_CHECK(cudaGetLastError());
            }
            const int stride  = a.is_ragged ? Width : 1;
            const int parents = !a.is_ragged && workers > 32 ? capacity / Layout::fan_in : 1;
            // The parent area follows the contiguous leaves of all rows.
            if (parents > 1) a.pool = capacity * groups * Width;
            if (!a.is_ragged &&
                (expanded || workers > 32 || (Width == 8 && workers >= 3 && workers <= 8)))
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(unsigned(a.queries * parents)), dim3(512), 0, stream},
                    indexer_merge_kernel<512, true, Cp>, a, stride, 512, false));
            else if (!a.is_ragged && workers <= 8)
                CUDA_CHECK(pdl::launch_dependent({dim3(unsigned(a.queries)), dim3(256), 0, stream},
                                                 indexer_merge_kernel<256, true, Cp>, a, stride,
                                                 512, false));
            else
                CUDA_CHECK(pdl::launch_dependent({dim3(unsigned(a.queries)), dim3(1024), 0, stream},
                                                 indexer_merge_kernel<1024, true, Cp>, a, stride,
                                                 512, a.is_ragged));
        };
        const auto dispatch = [&]<bool Fp8, bool Cp>() {
            if (a.tokens == 1)
                launch.template operator()<1, Fp8, Cp>();
            else if (a.tokens == 2)
                launch.template operator()<2, Fp8, Cp>();
            // Complete eight-query windows amortize a larger shared tile
            // across requests. Four warps let wider streams run two CTAs per SM.
            else if (a.tokens == 8 && a.batch > 1)
                launch.template operator()<8, Fp8, Cp>();
            else
                launch.template operator()<4, Fp8, Cp>();
        };
        if (a.track.is_fp8) {
            if (cp)
                dispatch.template operator()<true, true>();
            else
                dispatch.template operator()<true, false>();
        } else {
            if (cp)
                dispatch.template operator()<false, true>();
            else
                dispatch.template operator()<false, false>();
        }
        return;
    }
    int width = 1;
    int pitch = a.geom.top_k;
    if (qsa && a.geom.top_k <= 512 && a.tokens >= Layout::query_width) {
        width = Layout::query_width;
        pitch = pitch_qsa;
    }
    a.sm_count = hw.sm_count;
    // On compact-SM chips, keep >= 160 prefill slots so T=512/2048 can hit short_select or
    // 2-split parallelism, and allow 4*sm_count decode slots when B sits in (sm_count, 2*sm_count)
    // to avoid 1.33-wave tails (e.g. B=64 on 48 SMs).
    const int pool_cap =
        width == 32 ? std::max(hw.sm_count, 160)
                    : ((hw.sm_count < 96 && a.queries > hw.sm_count && a.queries < hw.sm_count * 2)
                           ? hw.sm_count * 4
                           : hw.sm_count * 2);
    a.pool = std::min({a.queries * max_parts(a.geom.top_k), pool_cap,
                       int(a.candidate_bytes / sizeof(Key) / pitch / width)});
    const bool tree = a.queries == 1 && kpool && a.geom.top_k == Layout::tree_top_k;
    a.use_tree      = tree;
    if (tree) {
        // Full waves avoid long tails for individual long queries. Retain
        // enough workers for every 256-column leaf in the direct range.
        const int waves = hw.sm_count * 2 / Layout::fan_in * Layout::fan_in;
        a.pool          = std::clamp(waves, 64, Layout::leaf_count);
    }
    bool plan = width > 1 || a.queries > kMaxDynamicPoolBatch || a.queries > a.pool;
    const auto launch_generic = [&]<bool Cp>() {
        if (plan) {
            indexer_plan_kernel<Cp><<<1, 512, 0, stream>>>(a, width);
            CUDA_CHECK(cudaGetLastError());
        }
        const int workers = tree             ? a.pool
                            : a.queries <= 8 ? std::min(hw.sm_count * 2, 4 * a.pool)
                                             : a.pool;
        if (a.queries == 1 && (qsa || kpool)) {
            if constexpr (!Cp) {
                if (qsa) {
                    indexer_decode_kernel<4, false, 512, false, false>
                        <<<workers, 512, 0, stream>>>(a);
                } else if (a.geom.hadamard_keys) {
                    indexer_decode_kernel<32, true, 512, true, false>
                        <<<workers, 512, 0, stream>>>(a);
                } else if (a.track.is_fp8) {
                    indexer_decode_kernel<32, true, 512, false, false>
                        <<<workers, 512, 0, stream>>>(a);
                } else {
                    indexer_decode_kernel<32, false, 512, false, false>
                        <<<workers, 512, 0, stream>>>(a);
                }
            } else {
                if (a.geom.hadamard_keys)
                    indexer_decode_kernel<32, true, 512, true, true>
                        <<<workers, 512, 0, stream>>>(a);
                else if (a.track.is_fp8)
                    indexer_decode_kernel<32, true, 512, false, true>
                        <<<workers, 512, 0, stream>>>(a);
                else
                    indexer_decode_kernel<32, false, 512, false, true>
                        <<<workers, 512, 0, stream>>>(a);
            }
        } else if (!Cp && width == 32) {
            indexer_prefill_kernel<Layout::query_width><<<a.pool, 512, 0, stream>>>(a);
        } else if (!Cp && qsa) {
            indexer_decode_kernel<4, false, 256, false, false><<<workers, 256, 0, stream>>>(a);
        } else if (kpool) {
            if (a.geom.hadamard_keys)
                indexer_decode_kernel<32, true, 256, true, Cp><<<workers, 256, 0, stream>>>(a);
            else if (a.track.is_fp8)
                indexer_decode_kernel<32, true, 256, false, Cp><<<workers, 256, 0, stream>>>(a);
            else
                indexer_decode_kernel<32, false, 256, false, Cp><<<workers, 256, 0, stream>>>(a);
        } else {
            if (a.track.is_fp8)
                indexer_decode_kernel<0, true, 256, false, Cp><<<workers, 256, 0, stream>>>(a);
            else
                indexer_decode_kernel<0, false, 256, false, Cp><<<workers, 256, 0, stream>>>(a);
        }
        CUDA_CHECK(cudaGetLastError());
        if (tree)
            CUDA_CHECK(pdl::launch_dependent({dim3(static_cast<unsigned>(a.pool / Layout::fan_in)),
                                              dim3(512), 0, stream},
                                             indexer_combine_kernel<Cp>, a));
        if (!Cp && width == 32)
            CUDA_CHECK(pdl::launch_dependent({dim3(unsigned(a.queries)), dim3(512), 0, stream},
                                             indexer_merge_kernel<512, false, false>, a, width,
                                             pitch, plan));
        else
            CUDA_CHECK(pdl::launch_dependent({dim3(unsigned(a.queries)), dim3(1024), 0, stream},
                                             indexer_merge_kernel<1024, false, Cp>, a, width, pitch,
                                             plan));
    };
    if (cp)
        launch_generic.template operator()<true>();
    else
        launch_generic.template operator()<false>();
}

void launch_sparse_block_topk_merge(TopkMergeLaunchArgs a, cudaStream_t stream) {
    if (a.queries <= 0) { return; }
    const dim3 grid(static_cast<unsigned>(a.queries));
    if (a.top_k <= 512 && a.cp_size <= 16U) {
        if (a.cp_size == 1U) {
            sparse_block_topk_merge_fast_kernel<1><<<grid, 512, 0, stream>>>(a);
        } else if (a.cp_size == 2U) {
            sparse_block_topk_merge_fast_kernel<2><<<grid, 512, 0, stream>>>(a);
        } else if (a.cp_size <= 4U) {
            sparse_block_topk_merge_fast_kernel<4><<<grid, 512, 0, stream>>>(a);
        } else if (a.cp_size <= 8U) {
            sparse_block_topk_merge_fast_kernel<8><<<grid, 512, 0, stream>>>(a);
        } else {
            sparse_block_topk_merge_fast_kernel<16><<<grid, 512, 0, stream>>>(a);
        }
    } else {
        sparse_block_topk_merge_general_kernel<<<grid, 512, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x_attn
