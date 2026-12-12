#include "shared/sm12x/attention/indexer/launch.h"

#include "common/numeric/math.h"
#include "cuda_bridge.h"
#include "ninfer/context/types.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/primitives/mma.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x_attn {
namespace {

constexpr int kSingleSplitBlocks    = 1024;
constexpr int kTargetBlocksPerSplit = 256;

__device__ __forceinline__ std::uint64_t pack_order_key(float score, std::int32_t g) {
    if (isnan(score)) { return 0ULL; }
    if (score == 0.0F) { score = 0.0F; }
    const std::uint32_t bits    = __float_as_uint(score);
    const std::uint32_t ordered = (bits & 0x80000000U) ? ~bits : (bits ^ 0x80000000U);
    return (static_cast<std::uint64_t>(ordered) << 32) |
           static_cast<std::uint32_t>(0xffffffffU - static_cast<std::uint32_t>(g));
}

__device__ __forceinline__ std::int32_t unpack_block_id(std::uint64_t key) {
    return static_cast<std::int32_t>(0xffffffffU - static_cast<std::uint32_t>(key));
}

__device__ __forceinline__ int locate_ragged_seq(const std::int32_t* cu_seqlens, int num_seqs,
                                                 int q) {
    int lo = 0;
    int hi = num_seqs;
    while (lo + 1 < hi) {
        const int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid] <= q) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

__device__ __forceinline__ const std::uint8_t*
resolve_index_page(const IndexerTrackDeviceDesc& track, std::int32_t table_row,
                   std::uint32_t logical_page) {
    if (logical_page >= track.max_pages) { return nullptr; }
    const std::int64_t idx =
        static_cast<std::int64_t>(table_row) * static_cast<std::int64_t>(track.max_pages) +
        logical_page;
    std::uint64_t off = context::kInvalidByteOffset;
    if (track.host_direct) {
        off = static_cast<std::uint64_t>(
            __ldg(static_cast<const std::int64_t*>(track.page_table) + idx));
    } else {
        const std::uint32_t raw =
            __ldg(static_cast<const std::uint32_t*>(track.page_table) + idx);
        if (raw != context::PageOffset256::kInvalidRaw) { off = static_cast<std::uint64_t>(raw) << 8; }
    }
    if (off == context::kInvalidByteOffset) { return nullptr; }
    return track.arena_base + off;
}

__device__ __forceinline__ float load_head_weight(const IndexerLaunchArgs& a, int q, int h) {
    if (!a.geom.weighted || a.head_weights == nullptr) { return 1.0F; }
    const std::int64_t idx = static_cast<std::int64_t>(q) * a.geom.index_heads + h;
    if (a.weights_fp32) { return __ldg(static_cast<const float*>(a.head_weights) + idx); }
    return __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(a.head_weights) + idx));
}

// ============================================================================
// Exact 64-bit MSB Radix Selection + Bitonic Sort (256 threads, arbitrary K <= 2048)
//   Since logical block IDs g are strictly unique, 64-bit keys (ordered_f32<<32 | ~g)
//   are 100% strictly unique -> zero tie-handling ambiguity, guaranteed exact Top-K!
// ============================================================================
struct RadixScratch {
    int hist[4][256];
    int warp_sums[8];
    int bstar;
    int rem_next;
    int bcount;
    int out_n;
    std::uint64_t found_key;
};

__device__ __forceinline__ std::uint64_t
find_kth_largest_cta(const std::uint64_t* keys, int n, int k, RadixScratch& rs) {
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Fast skip of identical leading bytes (typically skips pass 0, or passes 0..3 on equal ties!)
    std::uint64_t lo_v = ~0ULL;
    std::uint64_t hi_v = 0ULL;
    for (int i = tid; i < n; i += 256) {
        const std::uint64_t v = keys[i];
        if (v != 0ULL) {
            if (v < lo_v) { lo_v = v; }
            if (v > hi_v) { hi_v = v; }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const std::uint64_t olo = __shfl_xor_sync(0xffffffffU, lo_v, off);
        const std::uint64_t ohi = __shfl_xor_sync(0xffffffffU, hi_v, off);
        if (olo < lo_v) { lo_v = olo; }
        if (ohi > hi_v) { hi_v = ohi; }
    }
    auto* w_minmax = reinterpret_cast<std::uint64_t*>(rs.hist[0]);
    if (lane == 0) {
        w_minmax[warp]     = lo_v;
        w_minmax[warp + 8] = hi_v;
    }
    __syncthreads();
    if (warp == 0) {
        std::uint64_t vl = (lane < 8) ? w_minmax[lane] : ~0ULL;
        std::uint64_t vh = (lane < 8) ? w_minmax[lane + 8] : 0ULL;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const std::uint64_t ol = __shfl_xor_sync(0xffffffffU, vl, off);
            const std::uint64_t oh = __shfl_xor_sync(0xffffffffU, vh, off);
            if (ol < vl) { vl = ol; }
            if (oh > vh) { vh = oh; }
        }
        if (lane == 0) {
            const std::uint64_t diff = vh ^ vl;
            const int skip_bytes     = (diff == 0ULL) ? 8 : (__clzll(diff) >> 3);
            rs.bstar                 = skip_bytes;
            rs.found_key             = (skip_bytes == 0) ? 0ULL : (vh & (~0ULL << (64 - skip_bytes * 8)));
        }
    }
    __syncthreads();
    const int start_pass = rs.bstar;
    if (start_pass >= 8) { return rs.found_key; }

    std::uint64_t prefix = rs.found_key;
    int remaining        = k;

    for (int pass = start_pass; pass < 8; ++pass) {
        const int shift         = 56 - pass * 8;
        const std::uint64_t msk = (pass == 0) ? 0ULL : (~0ULL << (64 - pass * 8));

        rs.hist[0][tid] = 0;
        rs.hist[1][tid] = 0;
        rs.hist[2][tid] = 0;
        rs.hist[3][tid] = 0;
        __syncthreads();

        const int h_copy = warp & 3;
        for (int i = tid; i < n; i += 256) {
            const std::uint64_t v = keys[i];
            if (v != 0ULL && (v & msk) == prefix) {
                atomicAdd(&rs.hist[h_copy][static_cast<int>((v >> shift) & 0xffU)], 1);
            }
        }
        __syncthreads();

        // Descending inclusive scan: tid=0 owns bin 255, tid=255 owns bin 0.
        const int r_bin = 255 - tid;
        const int c     = rs.hist[0][r_bin] + rs.hist[1][r_bin] + rs.hist[2][r_bin] + rs.hist[3][r_bin];
        int w_scan      = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffU, w_scan, off);
            if (lane >= off) { w_scan += prev; }
        }
        if (lane == 31) { rs.warp_sums[warp] = w_scan; }
        __syncthreads();

        if (warp == 0) {
            int ws = (lane < 8) ? rs.warp_sums[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int prev = __shfl_up_sync(0xffffffffU, ws, off);
                if (lane >= off) { ws += prev; }
            }
            if (lane < 8) { rs.warp_sums[lane] = ws; }
        }
        __syncthreads();

        const int prior = (warp > 0) ? rs.warp_sums[warp - 1] : 0;
        const int incl  = prior + w_scan;
        const int excl  = incl - c;

        if (tid == 0) {
            rs.bstar    = 0;
            rs.rem_next = 1;
            rs.bcount   = 0;
        }
        __syncthreads();

        if (excl < remaining && incl >= remaining) {
            rs.bstar    = r_bin;
            rs.rem_next = remaining - excl;
            rs.bcount   = c;
        }
        __syncthreads();

        prefix |= (static_cast<std::uint64_t>(rs.bstar) << shift);
        remaining = rs.rem_next;

        if (rs.bcount <= 1 || pass == 7) {
            if (rs.bcount == 1 && pass < 7) {
                const std::uint64_t next_msk = ~0ULL << shift;
                if (tid == 0) { rs.found_key = prefix; }
                __syncthreads();
                for (int i = tid; i < n; i += 256) {
                    const std::uint64_t v = keys[i];
                    if (v != 0ULL && (v & next_msk) == prefix) { rs.found_key = v; }
                }
                __syncthreads();
                return rs.found_key;
            }
            return prefix;
        }
    }
    return prefix;
}

// Compact contiguous keys[0 .. total_n-1] down to exact top K in keys[0 .. K-1] using tmp_buf[K].
// Returns exact K-th largest key (tau_key).
__device__ __forceinline__ std::uint64_t
compact_topk_cta(std::uint64_t* keys, std::uint64_t* tmp_buf, int total_n, int k, RadixScratch& rs) {
    const int tid = static_cast<int>(threadIdx.x);
    if (total_n <= k) {
        std::uint64_t mn = ~0ULL;
        for (int i = tid; i < total_n; i += 256) {
            const std::uint64_t v = keys[i];
            if (v != 0ULL && v < mn) { mn = v; }
        }
        // Warp + CTA min
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const std::uint64_t o = __shfl_xor_sync(0xffffffffU, mn, off);
            if (o < mn) { mn = o; }
        }
        auto* wmin = reinterpret_cast<std::uint64_t*>(rs.hist[0]);
        if ((tid & 31) == 0) { wmin[tid >> 5] = mn; }
        __syncthreads();
        if (tid < 32) {
            std::uint64_t v = (tid < 8) ? wmin[tid] : ~0ULL;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const std::uint64_t o = __shfl_xor_sync(0xffffffffU, v, off);
                if (o < v) { v = o; }
            }
            if (tid == 0) { rs.found_key = (total_n < k || v == ~0ULL) ? 0ULL : v; }
        }
        __syncthreads();
        return rs.found_key;
    }

    const std::uint64_t thresh = find_kth_largest_cta(keys, total_n, k, rs);
    if (tid == 0) { rs.out_n = 0; }
    __syncthreads();

    // Emit strictly > thresh first, then == thresh up to k (handles even degenerate duplicate sentinels)
    for (int i = tid; i < total_n; i += 256) {
        const std::uint64_t v = keys[i];
        if (v > thresh) {
            const int dst = atomicAdd(&rs.out_n, 1);
            if (dst < k) { tmp_buf[dst] = v; }
        }
    }
    __syncthreads();
    for (int i = tid; i < total_n; i += 256) {
        const std::uint64_t v = keys[i];
        if (v == thresh && v != 0ULL) {
            const int dst = atomicAdd(&rs.out_n, 1);
            if (dst < k) { tmp_buf[dst] = v; }
        }
    }
    __syncthreads();
    for (int i = tid; i < k; i += 256) { keys[i] = tmp_buf[i]; }
    __syncthreads();
    return thresh;
}

// Sort keys[0 .. n-1] in descending order using power-of-2 bitonic sort in buffer of capacity >= next_pow2(n).
__device__ __forceinline__ void bitonic_sort_desc_cta(std::uint64_t* buf, int n, int pow2_n) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = n + tid; i < pow2_n; i += 256) { buf[i] = 0ULL; }
    __syncthreads();

    for (int size = 2; size <= pow2_n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int pair = tid; pair < (pow2_n >> 1); pair += 256) {
                const int block_lo = pair & (stride - 1);
                const int i        = ((pair - block_lo) << 1) | block_lo;
                const int j        = i | stride;
                const bool desc    = ((i & size) == 0);
                const std::uint64_t a = buf[i];
                const std::uint64_t b = buf[j];
                if (desc ? (a < b) : (a > b)) {
                    buf[i] = b;
                    buf[j] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ int next_pow2_dev(int x) {
    int p = 1;
    while (p < x) { p <<= 1; }
    return p;
}

// ============================================================================
// KERNEL 1: QSA Prefill / Spec-Verify On-Chip Q_tile=8 MMA + Split-Block Kernel
//   D=128, H_I=4, !weighted, BF16 keys, top_k <= 512.
//   8 queries share EVERY key load (8x HBM reuse) via m16n8k16 MMA + 2-shuffle head sum!
//   Zero FP32 scores HBM buffer! Supports both direct-to-out (splits==1) and Split-Block!
// ============================================================================
template <bool IsRagged>
__global__ __launch_bounds__(256, 1) void indexer_qtile8_mma_kernel(
    const __grid_constant__ IndexerLaunchArgs a, int splits_per_tile) {
    constexpr int kQTile    = 8;
    constexpr int kKeyTile  = 64;
    constexpr int kD        = 128;
    constexpr int kTopMax   = 512;
    constexpr int kSurvCap  = 256;
    constexpr int kBufStr   = kTopMax + kSurvCap; // 768

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tile_idx = static_cast<int>(blockIdx.x) / splits_per_tile;
    const int split    = static_cast<int>(blockIdx.x) % splits_per_tile;

    int q_start = 0;
    int q_count = 0;
    int b_fixed = 0;
    if constexpr (!IsRagged) {
        const int tiles_per_b = (a.tokens + kQTile - 1) / kQTile;
        b_fixed               = tile_idx / tiles_per_b;
        const int t0          = (tile_idx % tiles_per_b) * kQTile;
        const int v_cols      = (a.valid_cols != nullptr) ? a.valid_cols[b_fixed] : a.tokens;
        const int lim         = min(a.tokens, max(0, v_cols));
        q_start               = b_fixed * a.tokens + t0;
        q_count               = max(0, min(kQTile, lim - t0));
    } else {
        q_start = tile_idx * kQTile;
        q_count = max(0, min(kQTile, a.tokens - q_start));
    }

    const int top_k = a.geom.top_k;
    const int p2_k  = next_pow2_dev(top_k);

    // Zero out inactive batched queries on split == 0 so out.block_counts is always well-defined.
    if constexpr (!IsRagged) {
        const int tiles_per_b = (a.tokens + kQTile - 1) / kQTile;
        const int t0          = (tile_idx % tiles_per_b) * kQTile;
        const int tile_end    = min(a.tokens, t0 + kQTile);
        if (split == 0 && tid < (tile_end - t0) && tid >= q_count) {
            const int q_dead = b_fixed * a.tokens + t0 + tid;
            a.out_block_counts[q_dead] = 0;
            if (a.max_splits_q > 1) { a.ws_counts[q_dead * a.max_splits_q] = -1; }
        }
    }
    if (q_count <= 0) { return; }

    extern __shared__ __align__(128) unsigned char smem[];
    // Layout in dynamic SMEM (~80 KB <= 99 KB opt-in):
    //   1. key_pipe[2][64][128] BF16             = 32,768 B
    //   2. top_surv[8][640] U64 (top512+surv128) = 40,960 B
    //   3. tmp_compact[512] U64                  =  4,096 B
    //   4. tau_key[8] U64 + counts[8] + RadixScratch ~ 1,280 B
    //   Total = 79,104 B!
    auto* key_pipe = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* top_surv = reinterpret_cast<std::uint64_t*>(smem + 2 * kKeyTile * kD * sizeof(__nv_bfloat16));
    auto* tmp_buf  = top_surv + kQTile * kBufStr;
    auto* tau_key  = tmp_buf + kTopMax;
    auto* cur_cnt  = reinterpret_cast<int*>(tau_key + kQTile);
    auto* rs       = reinterpret_cast<RadixScratch*>(cur_cnt + kQTile);

    // Process contiguous same-segment sub-ranges inside [q_start, q_start + q_count)
    for (int sub = 0; sub < q_count;) {
        const int q0  = q_start + sub;
        const int seg = IsRagged ? locate_ragged_seq(a.cu_seqlens, a.num_seqs, q0) : b_fixed;
        int sub_end   = q_count;
        if constexpr (IsRagged) {
            const int seg_lim = a.cu_seqlens[seg + 1] - q_start;
            if (seg_lim < sub_end) { sub_end = seg_lim; }
        }
        const int sub_n = sub_end - sub;
        const std::int32_t table_row = a.table_rows[seg];

        int c_vals[kQTile];
        int c_min = 0x7fffffff;
        int c_max = 0;
#pragma unroll
        for (int m = 0; m < kQTile; ++m) {
            if (m < sub_n) {
                const int pos = a.positions[q0 + m];
                const int c   = (pos >= 0) ? ((pos + 1) / a.geom.block_tokens) : 0;
                c_vals[m]     = c;
                if (c > c_max) { c_max = c; }
                if (c < c_min) { c_min = c; }
            } else {
                c_vals[m] = 0;
            }
        }

        // Short-circuit any query in sub-range with C <= top_k on split == 0
        if (split == 0) {
            for (int m = 0; m < sub_n; ++m) {
                const int cm = c_vals[m];
                if (cm <= top_k) {
                    const int qm = q0 + m;
                    if (tid == 0) {
                        a.out_block_counts[qm] = cm;
                        if (a.max_splits_q > 1) { a.ws_counts[qm * a.max_splits_q] = -1; }
                    }
                    for (int i = tid; i < cm; i += 256) {
                        a.out_block_ids[static_cast<std::int64_t>(qm) * top_k + i] = i;
                    }
                }
            }
        }
        if (c_max <= top_k) {
            sub = sub_end;
            continue;
        }

        // Determine dynamic split count for this sub-tile purely from c_max
        const int eff_splits =
            (splits_per_tile <= 1 || c_max <= kSingleSplitBlocks)
                ? 1
                : min(splits_per_tile, (c_max + kTargetBlocksPerSplit - 1) / kTargetBlocksPerSplit);
        if (split >= eff_splits) {
            sub = sub_end;
            continue;
        }

        const int g_begin = static_cast<int>((static_cast<std::int64_t>(split) * c_max) / eff_splits);
        const int g_end   = static_cast<int>((static_cast<std::int64_t>(split + 1) * c_max) / eff_splits);

        if (tid < kQTile) {
            tau_key[tid] = 0ULL;
            cur_cnt[tid] = 0;
        }
        __syncthreads();

        // Load Q MMA A-fragments into registers once for the entire split:
        //   wg = warp >> 2 (0: queries 0..3, 1: queries 4..7)
        //   wk = warp & 3  (owns 16 keys = 2 N-tiles of m16n8k16)
        //   Row r in 0..15 maps to query (wg*4 + r/4), head (r%4)!
        const int wg = warp >> 2;
        const int wk = warp & 3;
        unsigned qf[kD / 16][4];
        const int r0 = (lane >> 2);
        const int r1 = r0 + 8;
        const int q_lo = wg * 4 + (r0 >> 2);
        const int h_lo = r0 & 3;
        const int q_hi = wg * 4 + (r1 >> 2);
        const int h_hi = r1 & 3;
        const bool active_lo = (q_lo < sub_n && c_vals[q_lo] > top_k);
        const bool active_hi = (q_hi < sub_n && c_vals[q_hi] > top_k);
        const auto* q_base   = static_cast<const __nv_bfloat16*>(a.index_query);
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            const int d0 = ks * 16 + (lane & 3) * 2;
            const int d1 = d0 + 8;
            if (active_lo) {
                const auto* p = q_base + (static_cast<std::int64_t>(q0 + q_lo) * 4 + h_lo) * kD;
                qf[ks][0]     = common::load_ldg<unsigned>(p + d0);
                qf[ks][2]     = common::load_ldg<unsigned>(p + d1);
            } else {
                qf[ks][0] = 0U;
                qf[ks][2] = 0U;
            }
            if (active_hi) {
                const auto* p = q_base + (static_cast<std::int64_t>(q0 + q_hi) * 4 + h_hi) * kD;
                qf[ks][1]     = common::load_ldg<unsigned>(p + d0);
                qf[ks][3]     = common::load_ldg<unsigned>(p + d1);
            } else {
                qf[ks][1] = 0U;
                qf[ks][3] = 0U;
            }
        }

        // Helper to cp.async a 64-key tile into XOR-swizzled SMEM
        const auto stage_keys = [&](int g0, int buf_idx) {
            constexpr int kVecs = kD / 8; // 16 uint4s per key
            auto* dst_base      = key_pipe + buf_idx * kKeyTile * kD;
            for (int i = tid; i < kKeyTile * kVecs; i += 256) {
                const int row = i / kVecs;
                const int d   = (i % kVecs) * 8;
                auto* dst     = dst_base + row * kD + (d ^ ((row & 7) * 8));
                const int g   = g0 + row;
                if (g < g_end) {
                    const std::uint32_t page = static_cast<std::uint32_t>(g) / a.track.blocks_per_page;
                    const std::uint32_t slot = static_cast<std::uint32_t>(g) % a.track.blocks_per_page;
                    const auto* pg           = resolve_index_page(a.track, table_row, page);
                    if (pg != nullptr) {
                        const auto* src =
                            reinterpret_cast<const __nv_bfloat16*>(pg + a.track.key_data_off) +
                            static_cast<std::size_t>(slot) * kD + d;
                        common::cp_async<16>(dst, src);
                        continue;
                    }
                }
                common::store_vec(dst, make_uint4(0, 0, 0, 0));
            }
            common::cp_commit();
        };

        if (g_begin < g_end) { stage_keys(g_begin, 0); }
        int buf = 0;

        for (int g0 = g_begin; g0 < g_end; g0 += kKeyTile) {
            common::cp_wait<0>();
            __syncthreads();
            const int g_next = g0 + kKeyTile;
            if (g_next < g_end) { stage_keys(g_next, 1 - buf); }

            const auto* ks_tile = key_pipe + buf * kKeyTile * kD;
            float acc[2][4]{}; // 2 N-tiles (16 keys owned by this warp) x 4 MMA outputs

#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int row = wk * 16 + nt * 8 + (lane & 7);
                    const int d   = ks * 16 + ((lane >> 3) & 1) * 8;
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1, common::smem_addr(ks_tile + row * kD + (d ^ ((row & 7) * 8))));
                    common::mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], qf[ks][0],
                                     qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
                }
            }

            // 2-shuffle in-register ReLU + sum across all 4 QSA heads!
            // lane/4 == 0 holds q0 (in c0/c1) and q2 (in c2/c3); lane/4 == 4 holds q1 and q3!
            const int head_in_q = (lane >> 2) & 3;
            const bool is_rep   = (head_in_q == 0);
            const int q_a       = wg * 4 + ((lane >> 4) & 1);       // 0,1 or 4,5
            const int q_b       = wg * 4 + 2 + ((lane >> 4) & 1);   // 2,3 or 6,7
            const bool full_vis = (g0 + kKeyTile <= c_min);

#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                float s0 = fmaxf(0.0F, acc[nt][0]);
                float s1 = fmaxf(0.0F, acc[nt][1]);
                float s2 = fmaxf(0.0F, acc[nt][2]);
                float s3 = fmaxf(0.0F, acc[nt][3]);
                s0 += __shfl_xor_sync(0xffffffffU, s0, 4);
                s0 += __shfl_xor_sync(0xffffffffU, s0, 8);
                s1 += __shfl_xor_sync(0xffffffffU, s1, 4);
                s1 += __shfl_xor_sync(0xffffffffU, s1, 8);
                s2 += __shfl_xor_sync(0xffffffffU, s2, 4);
                s2 += __shfl_xor_sync(0xffffffffU, s2, 8);
                s3 += __shfl_xor_sync(0xffffffffU, s3, 4);
                s3 += __shfl_xor_sync(0xffffffffU, s3, 8);

                if (is_rep) {
                    const int gk0 = g0 + wk * 16 + nt * 8 + (lane & 3) * 2;
                    const int gk1 = gk0 + 1;

                    const auto push_cand = [&](int qm, int g, float sc) {
                        if (qm >= sub_n || c_vals[qm] <= top_k) { return; }
                        if (!full_vis && g >= c_vals[qm]) { return; }
                        if (g >= g_end) { return; }
                        const std::uint64_t key = pack_order_key(sc, g);
                        if (key > tau_key[qm]) {
                            const int dst = atomicAdd(&cur_cnt[qm], 1);
                            if (dst < kBufStr) { top_surv[qm * kBufStr + dst] = key; }
                        }
                    };
                    push_cand(q_a, gk0, s0);
                    push_cand(q_a, gk1, s1);
                    push_cand(q_b, gk0, s2);
                    push_cand(q_b, gk1, s3);
                }
            }
            __syncthreads();

            // Compact any query whose buffer exceeded top_k + 64 (leaves >= 64 slots of headroom for next tile!)
            for (int m = 0; m < sub_n; ++m) {
                if (c_vals[m] > top_k && cur_cnt[m] >= top_k + 192) {
                    const int n_cur = min(cur_cnt[m], kBufStr);
                    const std::uint64_t new_tau =
                        compact_topk_cta(top_surv + m * kBufStr, tmp_buf, n_cur, top_k, *rs);
                    if (tid == 0) {
                        tau_key[m] = new_tau;
                        cur_cnt[m] = top_k;
                    }
                    __syncthreads();
                }
            }
            buf = 1 - buf;
        }

        // Finalize each query in sub-range
        for (int m = 0; m < sub_n; ++m) {
            if (c_vals[m] <= top_k) { continue; }
            const int n_cur = min(cur_cnt[m], kBufStr);
            const int keep  = min(n_cur, top_k);
            if (n_cur > top_k) {
                compact_topk_cta(top_surv + m * kBufStr, tmp_buf, n_cur, top_k, *rs);
            }
            const int qm = q0 + m;
            if (eff_splits == 1) {
                bitonic_sort_desc_cta(top_surv + m * kBufStr, keep, p2_k);
                if (tid == 0) {
                    a.out_block_counts[qm] = keep;
                    if (a.max_splits_q > 1) { a.ws_counts[qm * a.max_splits_q] = -1; }
                }
                for (int i = tid; i < keep; i += 256) {
                    a.out_block_ids[static_cast<std::int64_t>(qm) * top_k + i] =
                        unpack_block_id(top_surv[m * kBufStr + i]);
                }
            } else {
                const std::int64_t slot = static_cast<std::int64_t>(qm) * a.max_splits_q + split;
                if (tid == 0) { a.ws_counts[slot] = (split == 0) ? ((eff_splits << 16) | keep) : keep; }
                for (int i = tid; i < keep; i += 256) {
                    a.ws_cands[slot * top_k + i] = top_surv[m * kBufStr + i];
                }
            }
            __syncthreads();
        }
        sub = sub_end;
    }

    if (splits_per_tile > 1 && tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// KERNEL 2: Unified Single-Query / Split-Block Kernel
//   Mode 0: QSA BF16 D=128 H_I=4 (zero-SMEM coalesced warp scorer — 100% HBM BW!)
//   Mode 1: KPool D=128 H_I=32 MMA (BF16 or FP8 UE8M0 G128, weighted, m16n8k16 MMA!)
//   Mode 2: Universal Generic (arbitrary D%16==0, arbitrary H_I>0, BF16/FP8, weighted/unweighted)
// ============================================================================
enum class ScorerMode : int {
    QsaD128H4   = 0,
    KpoolD128H32 = 1,
    Generic     = 2,
};

template <ScorerMode Mode, bool IsFp8, bool IsRagged>
__global__ __launch_bounds__(256) void indexer_single_split_kernel(
    const __grid_constant__ IndexerLaunchArgs a) {
    constexpr int kSurvCap = 256;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int q     = static_cast<int>(blockIdx.x) / a.max_splits_q;
    const int split = static_cast<int>(blockIdx.x) % a.max_splits_q;
    const int top_k = a.geom.top_k;
    const int p2_k  = next_pow2_dev(top_k);
    const int buf_cap = top_k + kSurvCap;

    // Check liveness & locate sequence/table_row
    int seg = 0;
    bool live = true;
    if constexpr (!IsRagged) {
        seg = q / a.tokens;
        const int t = q % a.tokens;
        if (a.valid_cols != nullptr && t >= a.valid_cols[seg]) { live = false; }
    } else {
        seg = locate_ragged_seq(a.cu_seqlens, a.num_seqs, q);
    }

    if (!live) {
        if (split == 0 && tid == 0) {
            a.out_block_counts[q] = 0;
            if (a.max_splits_q > 1) { a.ws_counts[q * a.max_splits_q] = -1; }
        }
        return;
    }

    const int pos = a.positions[q];
    const int C   = (pos >= 0) ? ((pos + 1) / a.geom.block_tokens) : 0;

    // Short-circuit 1: C <= top_k -> emit 0..C-1 directly without touching Q/K/page table!
    if (C <= top_k) {
        if (split == 0) {
            if (tid == 0) {
                a.out_block_counts[q] = C;
                if (a.max_splits_q > 1) { a.ws_counts[q * a.max_splits_q] = -1; }
            }
            for (int i = tid; i < C; i += 256) {
                a.out_block_ids[static_cast<std::int64_t>(q) * top_k + i] = i;
            }
        }
        return;
    }

    const int eff_splits =
        (a.max_splits_q <= 1 || C <= kSingleSplitBlocks)
            ? 1
            : min(min(a.max_splits_q, 48), (C + kTargetBlocksPerSplit - 1) / kTargetBlocksPerSplit);
    if (split >= eff_splits) { return; }

    const std::int32_t table_row = a.table_rows[seg];
    const int g_begin = static_cast<int>((static_cast<std::int64_t>(split) * C) / eff_splits);
    const int g_end   = static_cast<int>((static_cast<std::int64_t>(split + 1) * C) / eff_splits);

    // Dynamic SMEM layout:
    //   1. top_surv[max(p2_k, top_k + kSurvCap)] U64
    //   2. tmp_buf[top_k] U64
    //   3. RadixScratch
    //   4. Mode-specific scratch (Kpool: key_tile[64][128] BF16 + weights[32] float)
    extern __shared__ __align__(128) unsigned char smem[];
    const int ts_elems = max(p2_k, buf_cap);
    auto* top_surv     = reinterpret_cast<std::uint64_t*>(smem);
    auto* tmp_buf      = top_surv + ts_elems;
    auto* rs           = reinterpret_cast<RadixScratch*>(tmp_buf + top_k);

    __shared__ std::uint64_t s_tau;
    __shared__ int s_cnt;
    if (tid == 0) {
        s_tau = 0ULL;
        s_cnt = 0;
    }
    __syncthreads();

    const auto* q_all = static_cast<const __nv_bfloat16*>(a.index_query);

    if constexpr (Mode == ScorerMode::QsaD128H4) {
        // Double-buffered cp.async KeyTile=64 pipeline (16 KB/stage): 4 concurrent 16B DRAM loads
        // per thread -> hides HBM latency and saturates full memory bandwidth!
        constexpr int kKeyTile = 64;
        constexpr int kD       = 128;
        const std::size_t off_after_rs =
            common::align_up<128U>(reinterpret_cast<std::uintptr_t>(rs + 1) -
                                   reinterpret_cast<std::uintptr_t>(smem));
        auto* k_pipe = reinterpret_cast<__nv_bfloat16*>(smem + off_after_rs);

        const auto* q_ptr = q_all + static_cast<std::int64_t>(q) * 4 * kD;
        float2 q0_lo[4], q0_hi[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint2 raw = common::load_ldg<uint2>(q_ptr + h * kD + lane * 4);
            q0_lo[h]        = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            q0_hi[h]        = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        }

        const auto stage_k = [&](int g0, int b_idx) {
            constexpr int kVecs = kD / 8; // 16 uint4s per key
            auto* dst_base      = k_pipe + b_idx * kKeyTile * kD;
            for (int i = tid; i < kKeyTile * kVecs; i += 256) {
                const int row = i / kVecs;
                const int d   = (i % kVecs) * 8;
                auto* dst     = dst_base + row * kD + d;
                const int g   = g0 + row;
                if (g < g_end) {
                    const std::uint32_t page =
                        static_cast<std::uint32_t>(g) / a.track.blocks_per_page;
                    const std::uint32_t slot =
                        static_cast<std::uint32_t>(g) % a.track.blocks_per_page;
                    const auto* pg = resolve_index_page(a.track, table_row, page);
                    if (pg != nullptr) {
                        const auto* src =
                            reinterpret_cast<const __nv_bfloat16*>(pg + a.track.key_data_off) +
                            static_cast<std::size_t>(slot) * kD + d;
                        common::cp_async<16>(dst, src);
                        continue;
                    }
                }
                common::store_vec(dst, make_uint4(0, 0, 0, 0));
            }
            common::cp_commit();
        };

        if (g_begin < g_end) { stage_k(g_begin, 0); }
        int buf = 0;
        for (int g_base = g_begin; g_base < g_end; g_base += kKeyTile) {
            common::cp_wait<0>();
            __syncthreads();
            if (g_base + kKeyTile < g_end) { stage_k(g_base + kKeyTile, 1 - buf); }

            const auto* tile_k = k_pipe + buf * kKeyTile * kD;
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int loc = step * 8 + warp;
                const int g   = g_base + loc;
                if (g < g_end) {
                    const uint2 kr = common::load_vec<uint2>(tile_k + loc * kD + lane * 4);
                    const float2 k0 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.x));
                    const float2 k1 =
                        __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kr.y));
                    float score = 0.0F;
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float dot = fmaf(q0_lo[h].x, k0.x,
                                         fmaf(q0_lo[h].y, k0.y,
                                              fmaf(q0_hi[h].x, k1.x, q0_hi[h].y * k1.y)));
                        dot = common::warp_reduce_sum(dot);
                        score += fmaxf(0.0F, dot);
                    }
                    if (lane == 0) {
                        const std::uint64_t key = pack_order_key(score, g);
                        if (key > s_tau) {
                            const int dst = atomicAdd(&s_cnt, 1);
                            if (dst < buf_cap) { top_surv[dst] = key; }
                        }
                    }
                }
            }
            __syncthreads();
            if (s_cnt >= top_k + 128) {
                const int n_cur        = min(s_cnt, buf_cap);
                const std::uint64_t nt = compact_topk_cta(top_surv, tmp_buf, n_cur, top_k, *rs);
                if (tid == 0) {
                    s_tau = nt;
                    s_cnt = top_k;
                }
                __syncthreads();
            }
            buf = 1 - buf;
        }
    } else if constexpr (Mode == ScorerMode::KpoolD128H32) {
        // KPool MLA H_I=32, D=128, weighted, BF16 or FP8 UE8M0 G128 via m16n8k16 MMA!
        //   8 warps: wg = warp >> 2 (0: heads 0..15, 1: heads 16..31), wk = warp & 3 (16 keys = 2 N-tiles).
        constexpr int kKeyTile = 64;
        constexpr int kD       = 128;
        const std::size_t off_after_rs =
            common::align_up<128U>(reinterpret_cast<std::uintptr_t>(rs + 1) -
                                   reinterpret_cast<std::uintptr_t>(smem));
        auto* k_smem = reinterpret_cast<__nv_bfloat16*>(smem + off_after_rs);
        auto* w_smem = reinterpret_cast<float*>(k_smem + kKeyTile * kD);
        // Partial head-weighted sum buffer [2 warp-groups][64 keys]
        auto* s_part = w_smem + 32;

        if (tid < 32) { w_smem[tid] = load_head_weight(a, q, tid); }
        __syncthreads();

        const int wg = warp >> 2;
        const int wk = warp & 3;
        const int h0 = wg * 16 + (lane >> 2);
        const int h1 = h0 + 8;
        const float wh0 = w_smem[h0];
        const float wh1 = w_smem[h1];
        const auto* q_ptr = q_all + static_cast<std::int64_t>(q) * 32 * kD;

        unsigned qf[kD / 16][4];
#pragma unroll
        for (int ks = 0; ks < kD / 16; ++ks) {
            const int d0 = ks * 16 + (lane & 3) * 2;
            const int d1 = d0 + 8;
            qf[ks][0]    = common::load_ldg<unsigned>(q_ptr + h0 * kD + d0);
            qf[ks][1]    = common::load_ldg<unsigned>(q_ptr + h1 * kD + d0);
            qf[ks][2]    = common::load_ldg<unsigned>(q_ptr + h0 * kD + d1);
            qf[ks][3]    = common::load_ldg<unsigned>(q_ptr + h1 * kD + d1);
        }

        for (int g0 = g_begin; g0 < g_end; g0 += kKeyTile) {
            // Stage 64 keys into XOR-swizzled BF16 SMEM (exact decode for FP8 UE8M0 G128!)
            constexpr int kVecs = kD / 8; // 16 x 8-element chunks per key
            for (int i = tid; i < kKeyTile * kVecs; i += 256) {
                const int row = i / kVecs;
                const int d   = (i % kVecs) * 8;
                auto* dst     = k_smem + row * kD + (d ^ ((row & 7) * 8));
                const int g   = g0 + row;
                if (g < g_end) {
                    const std::uint32_t page =
                        static_cast<std::uint32_t>(g) / a.track.blocks_per_page;
                    const std::uint32_t slot =
                        static_cast<std::uint32_t>(g) % a.track.blocks_per_page;
                    const auto* pg = resolve_index_page(a.track, table_row, page);
                    if (pg != nullptr) {
                        if constexpr (!IsFp8) {
                            const auto* src =
                                reinterpret_cast<const __nv_bfloat16*>(pg + a.track.key_data_off) +
                                static_cast<std::size_t>(slot) * kD + d;
                            common::store_vec(dst, common::load_ldg<uint4>(src));
                        } else {
                            const std::uint8_t sc_byte =
                                *(pg + a.track.key_scale_off + slot);
                            const float sc = common::ue8m0_to_float(sc_byte);
                            const auto* cp = pg + a.track.key_data_off +
                                             static_cast<std::size_t>(slot) * kD + d;
                            const uint2 raw = common::load_ldg<uint2>(cp);
                            alignas(16) __nv_bfloat162 out_p[4];
                            const std::uint16_t pairs[4] = {
                                static_cast<std::uint16_t>(raw.x & 0xffffU),
                                static_cast<std::uint16_t>(raw.x >> 16),
                                static_cast<std::uint16_t>(raw.y & 0xffffU),
                                static_cast<std::uint16_t>(raw.y >> 16),
                            };
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const float2 v = common::fp8_code2_to_float2(pairs[p]);
                                out_p[p]       = __floats2bfloat162_rn(v.x * sc, v.y * sc);
                            }
                            common::store_vec(dst, *reinterpret_cast<const uint4*>(out_p));
                        }
                        continue;
                    }
                }
                common::store_vec(dst, make_uint4(0, 0, 0, 0));
            }
            __syncthreads();

            float acc[2][4]{};
#pragma unroll
            for (int ks = 0; ks < kD / 16; ++ks) {
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int row = wk * 16 + nt * 8 + (lane & 7);
                    const int d   = ks * 16 + ((lane >> 3) & 1) * 8;
                    unsigned b0, b1;
                    common::ldmatrix_x2(
                        b0, b1, common::smem_addr(k_smem + row * kD + (d ^ ((row & 7) * 8))));
                    common::mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], qf[ks][0],
                                     qf[ks][1], qf[ks][2], qf[ks][3], b0, b1);
                }
            }

            // Reduce weighted ReLU across all 16 heads owned by this warp-group (8 rows in lane>>2, 2 halves)!
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                float v0 = wh0 * fmaxf(0.0F, acc[nt][0]) + wh1 * fmaxf(0.0F, acc[nt][2]);
                float v1 = wh0 * fmaxf(0.0F, acc[nt][1]) + wh1 * fmaxf(0.0F, acc[nt][3]);
                // Sum across lane/4 = 0..7 keeping lane%4 fixed (shfl_xor 4, 8, 16)
                v0 += __shfl_xor_sync(0xffffffffU, v0, 4);
                v0 += __shfl_xor_sync(0xffffffffU, v0, 8);
                v0 += __shfl_xor_sync(0xffffffffU, v0, 16);
                v1 += __shfl_xor_sync(0xffffffffU, v1, 4);
                v1 += __shfl_xor_sync(0xffffffffU, v1, 8);
                v1 += __shfl_xor_sync(0xffffffffU, v1, 16);
                if (lane < 4) {
                    const int k_loc = wk * 16 + nt * 8 + lane * 2;
                    s_part[wg * kKeyTile + k_loc]     = v0;
                    s_part[wg * kKeyTile + k_loc + 1] = v1;
                }
            }
            __syncthreads();

            // First 64 threads combine the 2 warp-groups and prune against s_tau!
            if (tid < kKeyTile) {
                const int g = g0 + tid;
                if (g < g_end) {
                    const float sc          = s_part[tid] + s_part[kKeyTile + tid];
                    const std::uint64_t key = pack_order_key(sc, g);
                    if (key > s_tau) {
                        const int dst = atomicAdd(&s_cnt, 1);
                        if (dst < buf_cap) { top_surv[dst] = key; }
                    }
                }
            }
            __syncthreads();

            if (s_cnt >= top_k + 128) {
                const int n_cur        = min(s_cnt, buf_cap);
                const std::uint64_t nt = compact_topk_cta(top_surv, tmp_buf, n_cur, top_k, *rs);
                if (tid == 0) {
                    s_tau = nt;
                    s_cnt = top_k;
                }
                __syncthreads();
            }
        }
    } else {
        // Universal Generic Path: arbitrary D%16==0, arbitrary H_I>0, BF16 or FP8 G128!
        const int D  = a.geom.head_dim;
        const int HI = a.geom.index_heads;
        const auto* q_ptr = q_all + static_cast<std::int64_t>(q) * HI * D;

        for (int g_base = g_begin; g_base < g_end; g_base += 64) {
            for (int step = 0; step < 8; ++step) {
                const int g = g_base + step * 8 + warp;
                if (g < g_end) {
                    const std::uint32_t page =
                        static_cast<std::uint32_t>(g) / a.track.blocks_per_page;
                    const std::uint32_t slot =
                        static_cast<std::uint32_t>(g) % a.track.blocks_per_page;
                    const auto* pg = resolve_index_page(a.track, table_row, page);
                    float score    = 0.0F;
                    if (pg != nullptr) {
                        for (int h = 0; h < HI; ++h) {
                            const auto* qh = q_ptr + static_cast<std::int64_t>(h) * D;
                            float dot      = 0.0F;
                            for (int d = lane; d < D; d += 32) {
                                float kv = 0.0F;
                                if constexpr (!IsFp8) {
                                    const auto* kp =
                                        reinterpret_cast<const __nv_bfloat16*>(pg + a.track.key_data_off) +
                                        static_cast<std::size_t>(slot) * D;
                                    kv = __bfloat162float(__ldg(kp + d));
                                } else {
                                    const auto* kp = pg + a.track.key_data_off +
                                                     static_cast<std::size_t>(slot) * D;
                                    const auto* sp = pg + a.track.key_scale_off +
                                                     static_cast<std::size_t>(slot) * (D / 128);
                                    kv = common::decode_e4m3(__ldg(kp + d)) *
                                         common::ue8m0_to_float(__ldg(sp + (d >> 7)));
                                }
                                dot = fmaf(__bfloat162float(__ldg(qh + d)), kv, dot);
                            }
                            dot = common::warp_reduce_sum(dot);
                            if (dot > 0.0F) { score = fmaf(load_head_weight(a, q, h), dot, score); }
                        }
                    }
                    if (lane == 0) {
                        const std::uint64_t key = pack_order_key(score, g);
                        if (key > s_tau) {
                            const int dst = atomicAdd(&s_cnt, 1);
                            if (dst < buf_cap) { top_surv[dst] = key; }
                        }
                    }
                }
            }
            __syncthreads();
            if (s_cnt >= top_k + 128) {
                const int n_cur        = min(s_cnt, buf_cap);
                const std::uint64_t nt = compact_topk_cta(top_surv, tmp_buf, n_cur, top_k, *rs);
                if (tid == 0) {
                    s_tau = nt;
                    s_cnt = top_k;
                }
                __syncthreads();
            }
        }
    }

    // Finalize this split
    const int n_cur = min(s_cnt, buf_cap);
    const int keep  = min(n_cur, top_k);
    if (n_cur > top_k) { compact_topk_cta(top_surv, tmp_buf, n_cur, top_k, *rs); }

    if (eff_splits == 1) {
        bitonic_sort_desc_cta(top_surv, keep, p2_k);
        if (tid == 0) {
            a.out_block_counts[q] = keep;
            if (a.max_splits_q > 1) { a.ws_counts[q * a.max_splits_q] = -1; }
        }
        for (int i = tid; i < keep; i += 256) {
            a.out_block_ids[static_cast<std::int64_t>(q) * top_k + i] = unpack_block_id(top_surv[i]);
        }
    } else {
        const std::int64_t slot = static_cast<std::int64_t>(q) * a.max_splits_q + split;
        if (tid == 0) { a.ws_counts[slot] = (split == 0) ? ((eff_splits << 16) | keep) : keep; }
        for (int i = tid; i < keep; i += 256) { a.ws_cands[slot * top_k + i] = top_surv[i]; }
    }

    if (a.max_splits_q > 1 && tid == 0) { pdl::trigger_dependents(); }
}

// ============================================================================
// KERNEL 3: PDL-Chained Exact Split Merge Kernel (1 CTA per query)
//   Exits in 1 cycle when ws_counts[q * max_splits_q] < 0 (already finalized)!
// ============================================================================
__global__ __launch_bounds__(256) void indexer_merge_splits_kernel(
    const __grid_constant__ IndexerLaunchArgs a) {
    constexpr int kSurvCap = 1024;
    const int tid          = static_cast<int>(threadIdx.x);
    const int q            = static_cast<int>(blockIdx.x);
    const int top_k        = a.geom.top_k;
    const int p2_k         = next_pow2_dev(top_k);
    const int buf_cap      = top_k + kSurvCap;

    pdl::wait_for_dependencies();

    const std::int64_t slot0 = static_cast<std::int64_t>(q) * a.max_splits_q;
    const int w0             = a.ws_counts[slot0];
    if (w0 < 0) { return; }
    const int eff_splits     = w0 >> 16;

    extern __shared__ __align__(128) unsigned char smem[];
    const int ts_elems = max(p2_k, buf_cap);
    auto* top_surv     = reinterpret_cast<std::uint64_t*>(smem);
    auto* tmp_buf      = top_surv + ts_elems;
    auto* rs           = reinterpret_cast<RadixScratch*>(tmp_buf + top_k);

    __shared__ std::uint64_t s_tau;
    __shared__ int s_cnt;
    if (tid == 0) {
        s_tau = 0ULL;
        s_cnt = 0;
    }
    __syncthreads();

    for (int sp = 0; sp < eff_splits; ++sp) {
        const std::int64_t slot = slot0 + sp;
        const int n_sp          = (sp == 0) ? (w0 & 0xffff) : a.ws_counts[slot];
        const auto* src         = a.ws_cands + slot * top_k;
        for (int base = 0; base < n_sp; base += 256) {
            const int end = min(n_sp, base + 256);
            if (tid < end - base) {
                const std::uint64_t key = src[base + tid];
                if (key > s_tau) {
                    const int dst = atomicAdd(&s_cnt, 1);
                    if (dst < buf_cap) { top_surv[dst] = key; }
                }
            }
            __syncthreads();
            if (s_cnt >= top_k + 768) {
                const int n_cur        = min(s_cnt, buf_cap);
                const std::uint64_t nt = compact_topk_cta(top_surv, tmp_buf, n_cur, top_k, *rs);
                if (tid == 0) {
                    s_tau = nt;
                    s_cnt = top_k;
                }
                __syncthreads();
            }
        }
    }

    const int n_cur = min(s_cnt, buf_cap);
    const int keep  = min(n_cur, top_k);
    if (n_cur > top_k) { compact_topk_cta(top_surv, tmp_buf, n_cur, top_k, *rs); }
    bitonic_sort_desc_cta(top_surv, keep, p2_k);

    if (tid == 0) { a.out_block_counts[q] = keep; }
    for (int i = tid; i < keep; i += 256) {
        a.out_block_ids[static_cast<std::int64_t>(q) * top_k + i] = unpack_block_id(top_surv[i]);
    }
}

int next_pow2_host(int x) {
    int p = 1;
    while (p < x) { p <<= 1; }
    return p;
}

} // namespace

void launch_sparse_block_indexer(const IndexerLaunchArgs& args,
                                 const common::ChipHardwareProfile& hw, cudaStream_t stream) {
    const int Q     = args.is_ragged ? args.tokens : (args.tokens * args.batch);
    const int top_k = args.geom.top_k;
    const int p2_k  = next_pow2_host(top_k);
    const int ts_el = std::max(p2_k, top_k + 256);

    const std::size_t base_smem =
        static_cast<std::size_t>(ts_el + top_k) * sizeof(std::uint64_t) + sizeof(RadixScratch);

    // Choose Q_tile=8 MMA path for QSA (D=128, H_I=4, !weighted, BF16, top_k<=512) when T>=4!
    const bool can_qtile8 = (!args.track.is_fp8 && !args.geom.weighted &&
                             args.geom.head_dim == 128 && args.geom.index_heads == 4 &&
                             top_k <= 512 && args.tokens >= 4);

    if (can_qtile8) {
        constexpr std::size_t kQTileSmem =
            2 * 64 * 128 * sizeof(__nv_bfloat16) + 8 * (512 + 256) * sizeof(std::uint64_t) +
            512 * sizeof(std::uint64_t) + 8 * sizeof(std::uint64_t) + 8 * sizeof(int) +
            sizeof(RadixScratch);
        const int num_tiles =
            args.is_ragged ? common::div_up(args.tokens, 8)
                           : (args.batch * common::div_up(args.tokens, 8));
        // Only split Q_tile=8 if num_tiles < 2*sm_count and we have split slots reserved!
        const int splits_per_tile =
            (args.max_splits_q > 1 && num_tiles < hw.sm_count * 2)
                ? std::min(args.max_splits_q,
                           std::max(1, common::div_up(hw.sm_count * 2, std::max(num_tiles, 1))))
                : 1;
        IndexerLaunchArgs a = args;
        a.max_splits_q      = (splits_per_tile > 1) ? splits_per_tile : 1;

        if (args.is_ragged) {
            constexpr auto k = indexer_qtile8_mma_kernel<true>;
            const int smem_b = common::prepare_shared<static_cast<int>(kQTileSmem), k, true>();
            k<<<num_tiles * splits_per_tile, 256, smem_b, stream>>>(a, splits_per_tile);
        } else {
            constexpr auto k = indexer_qtile8_mma_kernel<false>;
            const int smem_b = common::prepare_shared<static_cast<int>(kQTileSmem), k, true>();
            k<<<num_tiles * splits_per_tile, 256, smem_b, stream>>>(a, splits_per_tile);
        }
        CUDA_CHECK(cudaGetLastError());

        if (splits_per_tile > 1) {
            const std::size_t m_smem = common::align_up<128U>(base_smem + 768 * sizeof(std::uint64_t));
            CUDA_CHECK(cudaFuncSetAttribute(indexer_merge_splits_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(m_smem)));
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(Q), dim3(256), m_smem, stream}, indexer_merge_splits_kernel, a));
        }
        return;
    }

    // Single-query / Split-Block path: QSA D=128 H_I=4 | KPool D=128 H_I=32 MMA | Generic
    const int grid = Q * args.max_splits_q;
    const bool is_qsa_fast =
        (!args.track.is_fp8 && !args.geom.weighted && args.geom.head_dim == 128 &&
         args.geom.index_heads == 4);
    const bool is_kpool_fast = (args.geom.head_dim == 128 && args.geom.index_heads == 32);

    const auto launch_single = [&]<ScorerMode M, bool Fp8, bool Rag>(std::size_t dyn_smem) {
        constexpr auto k = indexer_single_split_kernel<M, Fp8, Rag>;
        const int sb     = static_cast<int>(common::align_up<128U>(dyn_smem));
        CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, sb));
        k<<<grid, 256, static_cast<std::size_t>(sb), stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    };

    if (is_qsa_fast) {
        const std::size_t qsa_smem =
            common::align_up<128U>(base_smem) + 2 * 64 * 128 * sizeof(__nv_bfloat16);
        if (args.is_ragged) {
            launch_single.template operator()<ScorerMode::QsaD128H4, false, true>(qsa_smem);
        } else {
            launch_single.template operator()<ScorerMode::QsaD128H4, false, false>(qsa_smem);
        }
    } else if (is_kpool_fast) {
        const std::size_t kpool_smem =
            common::align_up<128U>(base_smem) + 64 * 128 * sizeof(__nv_bfloat16) +
            (32 + 128) * sizeof(float);
        if (args.track.is_fp8) {
            if (args.is_ragged) {
                launch_single.template operator()<ScorerMode::KpoolD128H32, true, true>(kpool_smem);
            } else {
                launch_single.template operator()<ScorerMode::KpoolD128H32, true, false>(kpool_smem);
            }
        } else {
            if (args.is_ragged) {
                launch_single.template operator()<ScorerMode::KpoolD128H32, false, true>(kpool_smem);
            } else {
                launch_single.template operator()<ScorerMode::KpoolD128H32, false, false>(kpool_smem);
            }
        }
    } else {
        if (args.track.is_fp8) {
            if (args.is_ragged) {
                launch_single.template operator()<ScorerMode::Generic, true, true>(base_smem);
            } else {
                launch_single.template operator()<ScorerMode::Generic, true, false>(base_smem);
            }
        } else {
            if (args.is_ragged) {
                launch_single.template operator()<ScorerMode::Generic, false, true>(base_smem);
            } else {
                launch_single.template operator()<ScorerMode::Generic, false, false>(base_smem);
            }
        }
    }

    if (args.max_splits_q > 1) {
        const std::size_t m_smem = common::align_up<128U>(base_smem + 768 * sizeof(std::uint64_t));
        CUDA_CHECK(cudaFuncSetAttribute(indexer_merge_splits_kernel,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(m_smem)));
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(Q), dim3(256), m_smem, stream}, indexer_merge_splits_kernel, args));
    }
}

} // namespace ninfer::ops::sm12x_attn
