#include "indexer_mma.cuh"
#include "pdl.cuh"
#include "indexer_plan.cuh"
#include "shared/sm12x/primitives/pipeline.cuh"
#include "indexer_select.cuh"
#include "ninfer/core/execution_arena.h"
#include <algorithm>
#include <cmath>

namespace ninfer::ops {
namespace sm12x_attn::csa2 {
namespace {
struct Index {
    Query q;
    Batch b;
    Pages p;
    int ratio, splits;
    Selection slots, blocks;
    const int *filter, *counts;
    Key *partial, *parents;
    bool shared;

    __device__ int visible(int i) const {
        return b.valid && i % b.t >= b.valid[i / b.t] ? 0 : max(0, b.pos[i] + 1) / ratio;
    }

    __device__ int length(int i, int visible) const {
        if (filter) return visible ? counts[i] : 0;
        int blocks = (visible + 7) / 8;
        if (p.cp == 1) return blocks;
        int span = (1 << p.shift) / 8, cycle = span * p.cp;
        return (blocks / cycle) * span + min(span, max(0, blocks % cycle - int(p.rank) * span));
    }

    template <bool Source>
    __device__ int global_block(int q, int m) const {
        if (!Source && filter) {
            int id = filter[size_t(q) * blocks.k + m];
            return id >= 0 && p.owned(id * 8) ? id : -1;
        }
        if (p.cp == 1) return m;
        unsigned shift = p.shift - 3;
        return (((m >> shift) * p.cp + p.rank) << shift) + (m & ((1 << shift) - 1));
    }

    // Only unsharded rows without a requested score stream can emit
    // contiguous IDs directly. Sharded ranks must always rank real scores.
    __device__ bool dense_candidates(int n) const {
        return blocks.ids && !blocks.keys && p.cp == 1 && n <= blocks.k;
    }

    __device__ int fanout(int length) const { return min(splits, max(1, (length + 63) / 64)); }
};

// A monotone coarse digit keeps the usual score range spread over many bins.
// Saturated and tied bins are resolved using the original 64-bit keys.
__device__ int coarse(Key key) {
    int v   = int(unsigned(key >> 32) ^ 0x80000000u) >> 20;
    int mag = min(127, max(0, abs(v) - 120 * 8));
    return v < 0 ? 127 - mag : 128 + mag;
}

constexpr int extra = threads * sizeof(int) / sizeof(Key);

// Large score streams would require many CTA-wide bitonic passes.
// Reuse the inactive frontier for the complete 64-bit score/ID ordering.
__device__ void radix_scores(Key* keys, int size) {
    using Radix = cub::BlockRadixSort<Key, threads, 8>;
    static_assert(sizeof(Radix::TempStorage) <= parent_keys * sizeof(Key));
    Key values[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        int i     = j * threads + threadIdx.x;
        values[j] = i < size ? keys[i] : 0;
    }
    __syncthreads();
    auto& scratch = *reinterpret_cast<Radix::TempStorage*>(keys);
    Radix(scratch).SortDescendingBlockedToStriped(values);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) keys[j * threads + threadIdx.x] = values[j];
    __syncthreads();
}

struct Histogram {
    int bins[256], above[8], digit, need, hits;

    __device__ void locate(int k) {
        int t = threadIdx.x, lane = t % 32, w = t / 32;
        int v = bins[255 - t], sum = v;
#pragma unroll
        for (int d = 1; d <= 16; d *= 2) {
            int p = __shfl_up_sync(0xffffffffu, sum, d);
            if (lane >= d) sum += p;
        }
        if (lane == 31) above[w] = sum;
        __syncthreads();
        int warp = lane < 8 ? above[lane] : 0;
#pragma unroll
        for (int d = 1; d <= 4; d *= 2) {
            int p = __shfl_up_sync(0xffffffffu, warp, d);
            if (lane >= d) warp += p;
        }
        int prev = __shfl_sync(0xffffffffu, warp, (w + 7) % 8);
        sum += w ? prev : 0;
        if (sum >= k && sum - v < k) {
            digit = 255 - t;
            need  = k - sum + v;
            hits  = v;
        }
        __syncthreads();
    }

    template <bool Refine>
    __device__ Key threshold(const Key* src, int n, int k) {
        // MSD radix refinement over score, then inverted ID for exact ties.
        Key prefix = 0, mask = 0;
        int t      = threadIdx.x;
        bool exact = false;
        if constexpr (Refine) {
            // A first digit across exponent and mantissa avoids serializing
            // thousands of votes on the common sign and exponent prefix.
            bins[t] = 0;
            __syncthreads();
            for (int i = t; i < n; i += threads) atomicAdd(bins + coarse(src[i]), 1);
            __syncthreads();
            locate(k);
            int d = digit;
            exact = d > 0 && d != 127 && d != 128 && d < 255;
            if (exact) {
                int v  = d > 128 ? d - 128 + 960 : d - 127 - 960;
                mask   = ~Key(0) << 52;
                prefix = (Key(unsigned(v)) << 52) ^ (Key(1) << 63);
                k      = need;
            }
            bool complete = exact && hits == k;
            __syncthreads();
            if (complete) return prefix;
        }
        for (int bit = exact ? 48 : 56; bit >= 0; bit -= 8) {
            bins[t] = 0;
            __syncthreads();
            for (int i = t; i < n; i += threads) {
                Key key = src[i];
                if ((key & mask) == prefix) atomicAdd(bins + unsigned((key >> bit) & 255), 1);
            }
            __syncthreads();
            locate(k);
            prefix |= Key(digit) << bit;
            mask |= Key(255) << bit;
            k         = need;
            bool done = hits == k;
            __syncthreads();
            if (done) break;
        }
        return prefix;
    }
};

__device__ void add(Key* keys, int* size, Key key, bool keep) {
    unsigned ballot = __ballot_sync(0xffffffffu, keep);
    if (!ballot) return;
    int lane = threadIdx.x % 32;
    int off  = lane ? 0 : atomicAdd(size, __popc(ballot));
    off      = __shfl_sync(0xffffffffu, off, 0);
    if (keep) keys[off + __popc(ballot & ((1u << lane) - 1))] = key;
}

__device__ __forceinline__ void mma_fp8_e4m3_fast(float& c0, float& c1, float& c2, float& c3,
                                                  unsigned a0, unsigned a1, unsigned a2,
                                                  unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    common::mma_fp8_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
#endif
}

template <int Capacity, bool Tree = false>
struct Buffer {
    Key keys[Capacity], cut;
    int size;

    __device__ void init() {
        if (!threadIdx.x) {
            cut  = 0;
            size = 0;
        }
    }

    __device__ void insert(Key k) { add(keys, &size, k, k > cut); }

    __device__ void prune(Histogram& hist, int k) {
        int n = size;
        if (n <= k) return;
        Key bound = hist.threshold<Tree>(keys, n, k);
        Key local[(Capacity + threads - 1) / threads];
#pragma unroll
        for (int j = 0; j < int(sizeof(local) / sizeof(Key)); j++) {
            int i    = j * threads + threadIdx.x;
            local[j] = i < n ? keys[i] : 0;
        }
        __syncthreads();
        if (!threadIdx.x) {
            size = 0;
            cut  = bound;
        }
        __syncthreads();
#pragma unroll
        for (auto v : local) add(keys, &size, v, (!Tree || v) && v >= bound);
        __syncthreads();
    }

    __device__ void finish(Histogram& hist, Selection out, Key* dst, int width, int* bins) {
        prune(hist, out.k);
        if (dst && !bins) {
            for (int i = threadIdx.x; i < width; i += threads) dst[i] = i < size ? keys[i] : 0;
            return;
        }
        if (dst) {
            hist.bins[threadIdx.x] = 0;
            __syncthreads();
            for (int i = threadIdx.x; i < width; i += threads) {
                Key k  = i < size ? keys[i] : 0;
                dst[i] = k;
                atomicAdd(hist.bins + coarse(k), 1);
            }
            __syncthreads();
            bins[threadIdx.x] = hist.bins[threadIdx.x];
            __syncthreads();
        } else {
            // Sort only live keys. On short CP rows scores are still exact,
            // including the pinned block, but most of the list is padding.
            for (int i = size + threadIdx.x; i < out.k; i += threads) {
                out.ids[i] = -1;
                if (out.keys) out.keys[i] = 0;
            }
            if (size) {
                out.k      = size;
                bool radix = Tree && out.keys && size > 1024;
                if (radix) radix_scores(keys, size);
                publish_selection<Tree>(keys, out, 1, 0, 1, radix);
            } else if (!threadIdx.x)
                *out.count = 0;
        }
    }
};

__device__ void enumerate(Selection out, int n) {
    if (!threadIdx.x) *out.count = n;
    for (int i = threadIdx.x; i < out.k; i += threads) out.ids[i] = i < n ? i : -1;
}

__device__ void clear_selection(Selection out) {
    if (!threadIdx.x) *out.count = 0;
    for (int i = threadIdx.x; i < out.k; i += threads) {
        out.ids[i] = -1;
        if (out.keys) out.keys[i] = 0;
    }
}

template <Format F, bool Source>
__global__ void score_kernel(Index a) {
    // A candidate source retains a wider block frontier. Non-source CTAs
    // spend that memory on slots, and can fit three CTAs per SM.
    constexpr int slot_capacity  = Source ? 2560 : 3072;
    constexpr int block_capacity = Source ? 3200 : 1;
    __shared__ Buffer<slot_capacity> slots;
    __shared__ Buffer<block_capacity> blocks;
    __shared__ Histogram hist;
    int q = blockIdx.x / a.splits, split = blockIdx.x % a.splits;
    int vis = a.visible(q), n = a.length(q, vis);
    if (!vis && a.splits == 1) {
        clear_selection(a.slots.row(q));
        if constexpr (Source) clear_selection(a.blocks.row(q));
        return;
    }
    int fan = a.fanout(n);
    if (split >= fan) return;
    bool dense = Source && a.dense_candidates(n);
    if (dense && !split) enumerate(a.blocks.row(q), n);
    int lo = n * split / fan, hi = n * (split + 1) / fan;
    int row = a.b.rows[a.b.segment(q)];
    slots.init();
    if constexpr (Source) blocks.init();
    Tile<F> tile;
    if (n) tile.init(a.q, q, a.b.n);
    __syncthreads();
    // Each warp scores two 8-slot blocks. Append survivors above the previous
    // exact cutoff, pruning only when the next tile may overflow shared memory.
    for (int base = lo; base < hi; base += 64) {
        if (slots.size > slot_capacity - 512) slots.prune(hist, a.slots.k);
        if (Source && !dense && blocks.size > block_capacity - 64) blocks.prune(hist, a.blocks.k);
        __syncthreads();
#pragma unroll 1
        for (int m = base + threadIdx.x / 32 * 2; m < min(base + 64, hi); m += 16) {
            int index[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int id   = m + i < hi ? a.global_block<Source>(q, m + i) : -1;
                index[i] = (id >= 0 && id * 8 < vis) ? id : -1;
            }
            if (index[0] < 0 && index[1] < 0) continue;
            float score[2];
            tile.score(a.p, row, index, vis, score);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                int lane = threadIdx.x % 32, id = index[i] * 8 + lane / 4;
                slots.insert(lane % 4 == 0 && id >= 0 && id < vis ? pack(score[i], id) : 0);
                if (Source && !dense) {
                    float best = common::warp_max(score[i]);
                    if (index[i] == (vis - 1) / 8) best = CUDART_INF_F;
                    blocks.insert(!lane && index[i] >= 0 ? pack(best, index[i]) : 0);
                }
            }
        }
        __syncthreads();
    }
    int stride = a.slots.k + extra + (a.blocks.ids ? a.blocks.k + extra : 0);
    Key* dst   = a.splits == 1 ? nullptr : a.partial + size_t(q) * a.splits * stride;
    int width  = (n + fan - 1) / fan;
    int sw     = min(width * 8, a.slots.k);
    slots.finish(hist, a.slots.row(q), dst ? dst + split * sw : nullptr, sw,
                 dst ? reinterpret_cast<int*>(dst + fan * sw + split * extra) : nullptr);
    if (Source && !dense) {
        if (dst) dst += fan * (sw + extra);
        int bw = min(width, a.blocks.k);
        blocks.finish(hist, a.blocks.row(q), dst ? dst + split * bw : nullptr, bw,
                      dst ? reinterpret_cast<int*>(dst + fan * bw + split * extra) : nullptr);
    }
}

#include "indexer_pipeline.cuh"

template <bool Tree>
__global__ void finish_kernel(Index a, int slot_parents = 0, int all_parents = 0) {
    __shared__ Histogram hist;
    __shared__ Buffer<4096, Tree> top;
    int q         = blockIdx.x;
    Selection out = (blockIdx.y ? a.blocks : a.slots).row(q);
    int n, fan;
    const Key* src;
    if constexpr (Tree) {
        Partition part(a, q);
        if (!a.visible(q) || (blockIdx.y && a.dense_candidates(part.n))) return;
        fan = part.parents(blockIdx.y);
        if (fan <= 1) return;
        src = a.parents + size_t(q) * all_parents * parent_stride +
              (blockIdx.y ? slot_parents * parent_stride : 0);
        n = fan * out.k;
    } else {
        int stride = a.slots.k + extra + (a.blocks.ids ? a.blocks.k + extra : 0);
        int len    = a.length(q, a.visible(q));
        fan        = a.fanout(len);
        int width  = (len + fan - 1) / fan;
        if (blockIdx.y && a.dense_candidates(len)) return;
        int sw = min(width * 8, a.slots.k);
        src    = a.partial + size_t(q) * a.splits * stride + (blockIdx.y ? fan * (sw + extra) : 0);
        n      = fan * (blockIdx.y ? min(width, a.blocks.k) : sw);
    }
    top.init();
    if constexpr (Tree) pdl::wait_for_dependencies();
    __syncthreads();
    int digit = 0;
    Key cut   = 0;
    // A short reduction fits entirely in the final CTA. Avoid generating
    // and reloading a second level of histograms for these rows.
    if (n > out.k && (!Tree || n > parent_keys)) {
        auto bins = reinterpret_cast<const int*>(src + n);
        int sum   = 0;
#pragma unroll 8
        for (int s = 0; s < fan; s++) sum += bins[s * threads + threadIdx.x];
        hist.bins[threadIdx.x] = sum;
        __syncthreads();
        hist.locate(out.k);
        digit       = hist.digit;
        bool refine = out.k - hist.need + hist.hits > 4096;
        __syncthreads();
        if (refine) cut = hist.threshold<Tree>(src, n, out.k);
    }
    for (int base = 0; base < n; base += 8 * threads) {
        int i = base + threadIdx.x;
        Key keys[8];
#pragma unroll
        for (int j = 0; j < 8; j++) keys[j] = i + j * threads < n ? src[i + j * threads] : 0;
#pragma unroll
        for (auto key : keys)
            add(top.keys, &top.size, key, key && coarse(key) >= digit && key >= cut);
    }
    __syncthreads();
    top.finish(hist, out, nullptr, 0, nullptr);
}

__device__ __forceinline__ void store_retained_u64(Key* p, Key v, std::uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.u64 [%0], %1, %2;" ::"l"(p), "l"(v), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ void store_retained_u32(int* p, int v, std::uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;" ::"l"(p), "r"(v), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ Key load_l2_u64(const Key* p) {
    Key v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ ulonglong2 load_l2_u128(const Key* p) {
    ulonglong2 v;
    asm volatile("ld.global.cg.v2.u64 {%0,%1}, [%2];" : "=l"(v.x), "=l"(v.y) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int load_l2_i32(const int* p) {
    int v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ unsigned load_l2_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ int4 load_l2_i32x4(const int* p) {
    int4 v;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint4 load_streaming_u128(const void* p, std::uint64_t policy) {
    uint4 v;
    asm volatile("ld.global.nc.L2::64B.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ unsigned load_streaming_u32(const void* p, std::uint64_t policy) {
    unsigned v;
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(p), "l"(policy));
    return v;
}

__device__ __forceinline__ void atomic_max_key(Key* p, Key val) {
    atomicMax(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(val));
}

template <Format F>
__device__ __forceinline__ int swizzle_col16(int row, int col_bytes) {
    if constexpr (F == mx) return col_bytes ^ (((row >> 1) & 3) << 4);
    else return col_bytes ^ ((row & 7) << 4);
}

// 4-lane in-quad 4x4 uint32 transpose (4 shuffles, 0 SMEM):
// Input: lane q holds (w[4q], w[4q+1], w[4q+2], w[4q+3]).
// Output: lane q holds (w[q], w[4+q], w[8+q], w[12+q]).
__device__ __forceinline__ void transpose_quad4(uint4& v, int q) {
    unsigned a = v.x, b = v.y, c = v.z, d = v.w;
    unsigned t0 = __shfl_xor_sync(0xffffffffu, (q & 1) ? a : b, 1);
    if (q & 1) a = t0;
    else b = t0;
    unsigned t1 = __shfl_xor_sync(0xffffffffu, (q & 1) ? c : d, 1);
    if (q & 1) c = t1;
    else d = t1;
    unsigned t2 = __shfl_xor_sync(0xffffffffu, (q & 2) ? a : c, 2);
    if (q & 2) a = t2;
    else c = t2;
    unsigned t3 = __shfl_xor_sync(0xffffffffu, (q & 2) ? b : d, 2);
    if (q & 2) b = t3;
    else d = t3;
    v = make_uint4(a, b, c, d);
}

__device__ __forceinline__ int add_track(Key* keys, int* size, Key key, bool keep) {
    unsigned ballot = __ballot_sync(0xffffffffu, keep);
    if (!ballot) return 0;
    int lane = threadIdx.x & 31;
    int cnt  = __popc(ballot);
    int off  = lane ? 0 : atomicAdd(size, cnt);
    off      = __shfl_sync(0xffffffffu, off, 0);
    if (keep) keys[off + __popc(ballot & ((1u << lane) - 1))] = key;
    return off + cnt;
}

// ============================================================================
// Spark-optimized Register-Direct Streaming Decode & Verify Kernels (Q_seq in 1..8)
//   - query_init_kernel: single Q quantization + zero ctrl & 1024-bin hist10 + PDL trigger
//   - 1-pass fixed-8bit epilogue filter (ZERO min/max scan!) + exact 1024-bin global hist10
//   - Unified zero-carveout 32KB static-SMEM reduce_hist_kernel (slots + blocks in parallel, ~5 us!)
// ============================================================================
constexpr int kMaxReduceSlots  = 16;
constexpr int kMaxReduceBlocks = 16;
constexpr int kHist10Bins      = 1024;
constexpr int kQ1SlotCap       = 768;  // 1-pass 512-bin slack=768 cap (cuts 256K..1M L2 traffic!)
constexpr int kS2SlotCap       = 640;  // Fast/adversarial cap per reduce CTA for slots
constexpr int kS2BlockCap      = 2304; // Fast/adversarial cap per reduce CTA for blocks
constexpr int kVerifySlotCap   = 768;  // 1-pass 512-bin slack=768 cap on q8
constexpr int kVerifyBlockCap  = 2816; // >= 131072/48 (2731) -> direct_blocks=true up to L=1M!

// Exact monotone signed 10-bit score bin [0..1023] covering BOTH negative and positive scores:
//   - bin 0:           s < kNegBinLo                (score < -2^+20, incl. -INF)
//   - bins [1..510]:   kNegBinLo <= s < kNegBinHi   ([-2^+20 .. -2^-12), 16 bins/octave)
//   - bin 511:         kNegBinHi <= s < kPosBinLo   (near-zero [-2^-12 .. +2^-12), incl. +/-0.0f)
//   - bins [512..1022]:kPosBinLo <= s < kPosBinHi   ([+2^-12 .. +2^+20), 16 bins/octave)
//   - bin 1023:        s >= kPosBinHi               (score >= +2^+20, incl. +INF pin!)
// Exact bijection: map_blk_bin10(s) >= bin  <==>  s >= bin10_lower_u32(bin) for ALL s, bin!
constexpr unsigned kNegBinLo = 0x36800000u;                // ~0xc97fffff (~ -2^+20)
constexpr unsigned kNegBinHi = kNegBinLo + (510u << 19);   // 0x46700000u (~ -2^-12)
constexpr unsigned kPosBinLo = 0x80000000u + (115u << 23); // 0xb9800000u (+2^-12)
constexpr unsigned kPosBinHi = kPosBinLo + (511u << 19);   // 0xc9780000u (~ +2^+20)

__device__ __forceinline__ unsigned map_blk_bin10(unsigned s) {
    if (s >= kPosBinLo) {
        if (s >= kPosBinHi) return 1023u;
        return 512u + ((s - kPosBinLo) >> 19);
    }
    if (s >= kNegBinHi) return 511u;
    if (s < kNegBinLo) return 0u;
    return 1u + ((s - kNegBinLo) >> 19);
}

__device__ __forceinline__ unsigned bin10_lower_u32(unsigned bin) {
    if (bin >= 512u) return kPosBinLo + ((bin - 512u) << 19);
    if (bin == 0u) return 0u;
    return kNegBinLo + ((bin - 1u) << 19);
}

struct alignas(64) ReduceCtrl {
    Key cut;
    unsigned arrived;
    unsigned surv_cnt;
    unsigned pad[12];
};
static_assert(sizeof(ReduceCtrl) == 64);

struct StreamLayout {
    ReduceCtrl* ctrl;    // [n_q * kinds]
    int* hist10;         // [n_q * kinds * kHist10Bins]
    int* split_cnt;      // [n_q * kinds * splits]
    int* s2_cnt;         // [n_q * kinds * kMaxReduceBlocks]
    Key* s2_buf;         // [n_q * (kMaxReduceSlots*kS2SlotCap + has_blocks * kMaxReduceBlocks*kS2BlockCap)]
    Key* slot_split_buf; // [n_q * splits * slot_cap]
    Key* blk_split_buf;  // [n_q * splits * block_cap] (when has_blocks)
    size_t slot_cap;
    size_t block_cap;
    size_t s2_q_stride;
    int kinds;

    __host__ __device__ static size_t s2_keys_per_q(bool has_blocks) {
        return size_t(kMaxReduceSlots) * kS2SlotCap +
               (has_blocks ? size_t(kMaxReduceBlocks) * kS2BlockCap : 0);
    }

    __host__ __device__ static size_t header_keys(int n_q, int splits, bool has_blocks) {
        int kinds      = has_blocks ? 2 : 1;
        size_t ctrl_k  = (size_t(n_q) * kinds * (sizeof(ReduceCtrl) / sizeof(Key)) + 31) & ~size_t(31);
        size_t hist_k  = size_t(n_q) * kinds * (kHist10Bins / 2);
        size_t scnt_k  = ((size_t(n_q) * kinds * splits + 1) / 2 + 31) & ~size_t(31);
        size_t s2cnt_k = ((size_t(n_q) * kinds * kMaxReduceBlocks + 1) / 2 + 31) & ~size_t(31);
        size_t s2buf_k = size_t(n_q) * s2_keys_per_q(has_blocks);
        return ctrl_k + hist_k + scnt_k + s2cnt_k + s2buf_k;
    }

    __host__ __device__ static StreamLayout make(Key* base, int n_q, int splits, bool has_blocks,
                                                 size_t slot_cap_, size_t block_cap_) {
        StreamLayout l{};
        l.kinds         = has_blocks ? 2 : 1;
        l.slot_cap      = slot_cap_;
        l.block_cap     = has_blocks ? block_cap_ : 0;
        l.s2_q_stride   = s2_keys_per_q(has_blocks);
        size_t ctrl_k   = (size_t(n_q) * l.kinds * (sizeof(ReduceCtrl) / sizeof(Key)) + 31) & ~size_t(31);
        size_t hist_k   = size_t(n_q) * l.kinds * (kHist10Bins / 2);
        size_t scnt_k   = ((size_t(n_q) * l.kinds * splits + 1) / 2 + 31) & ~size_t(31);
        size_t s2cnt_k  = ((size_t(n_q) * l.kinds * kMaxReduceBlocks + 1) / 2 + 31) & ~size_t(31);
        size_t s2buf_k  = size_t(n_q) * l.s2_q_stride;
        l.ctrl          = reinterpret_cast<ReduceCtrl*>(base);
        size_t off      = ctrl_k;
        l.hist10        = reinterpret_cast<int*>(base + off);
        off += hist_k;
        l.split_cnt     = reinterpret_cast<int*>(base + off);
        off += scnt_k;
        l.s2_cnt        = reinterpret_cast<int*>(base + off);
        off += s2cnt_k;
        l.s2_buf        = base + off;
        off += s2buf_k;
        l.slot_split_buf = base + off;
        off += size_t(n_q) * splits * slot_cap_;
        l.blk_split_buf  = has_blocks ? (base + off) : nullptr;
        return l;
    }

    __device__ ReduceCtrl* ctrl_ptr(int q, int kind) const { return ctrl + size_t(q) * kinds + kind; }
    __device__ int* hist10_ptr(int q, int kind) const {
        return hist10 + (size_t(q) * kinds + kind) * kHist10Bins;
    }
    __device__ int* scnt_ptr(int q, int kind, int splits) const {
        return split_cnt + (size_t(q) * kinds + kind) * splits;
    }
    __device__ int* s2cnt_ptr(int q, int kind) const {
        return s2_cnt + (size_t(q) * kinds + kind) * kMaxReduceBlocks;
    }
    __device__ Key* s2buf_ptr(int q, int kind, int r_idx) const {
        Key* qbase = s2_buf + size_t(q) * s2_q_stride;
        return kind == 0 ? (qbase + size_t(r_idx) * kS2SlotCap)
                         : (qbase + size_t(kMaxReduceSlots) * kS2SlotCap +
                            size_t(r_idx) * kS2BlockCap);
    }
    __device__ Key* slot_buf(int q, int split, int splits) const {
        return slot_split_buf + (size_t(q) * splits + split) * slot_cap;
    }
    __device__ Key* block_buf(int q, int split, int splits) const {
        return blk_split_buf + (size_t(q) * splits + split) * block_cap;
    }
};

__device__ __forceinline__ int stream_fanout_q1(int n_blocks, int max_splits) {
    if (n_blocks <= 128) return 1;
    if (n_blocks <= 512) return min(max_splits, max(1, (n_blocks + 31) / 32));
    if (n_blocks <= 2048) return min(max_splits, 48);
    if (n_blocks <= 4096) return min(max_splits, 96);
    return min(max_splits, 144);
}

__device__ __forceinline__ int stream_fanout_q8(int n_blocks, int max_splits) {
    if (n_blocks <= 128) return 1;
    if (n_blocks <= 512) return min(max_splits, max(1, (n_blocks + 63) / 64));
    return min(max_splits, 48);
}

__host__ __device__ __forceinline__ int reduce_slot_ctas_for(int fan, int max_rs) {
    if (fan <= 4) return 1;
    return min(max_rs, fan);
}

__host__ __device__ __forceinline__ int reduce_blk_ctas_for(int fan, int max_rb) {
    if (fan <= 4) return 1;
    return min(max_rb, fan);
}

// Single-pass Q quantization + zeroing of StreamLayout ctrl & 1024-bin hist10 + PDL trigger!
template <Format F, bool Source>
__global__ void query_init_kernel(Index a, size_t slot_cap, size_t block_cap) {
    int q    = blockIdx.x >> 2;
    int sub  = blockIdx.x & 3;
    int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    auto layout = StreamLayout::make(a.partial, a.b.n, a.splits, Source, slot_cap, block_cap);
    if (sub == 0 && !threadIdx.x) {
        auto* c0     = layout.ctrl_ptr(q, 0);
        c0->cut      = 0;
        c0->arrived  = 0;
        c0->surv_cnt = 0;
        if constexpr (Source) {
            auto* c1     = layout.ctrl_ptr(q, 1);
            c1->cut      = 0;
            c1->arrived  = 0;
            c1->surv_cnt = 0;
        }
    }
    if (threadIdx.x < 64) {
        int v = sub * 64 + threadIdx.x;
        reinterpret_cast<uint4*>(layout.hist10_ptr(q, 0))[v] = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (Source) {
            reinterpret_cast<uint4*>(layout.hist10_ptr(q, 1))[v] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (!a.b.valid || q % a.b.t < a.b.valid[q / a.b.t]) {
        auto input = a.q.raw + size_t(head) * 128 + lane * 4;
        struct alignas(8) Four {
            BF x[4];
        };
        auto v = common::load_vec<Four>(input);
        float x[4], amax = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            x[i] = float(v.x[i]);
            amax = fmaxf(amax, fabsf(x[i]));
        }
        float scale = a.q.scale;
        if constexpr (F == mx) {
            int e     = mx_exponent(common::warp_max<8>(amax));
            auto* dst = a.q.codes + size_t(head) * 64;
            reinterpret_cast<unsigned short*>(dst)[lane] =
                fp4_four(x, __uint_as_float(unsigned(254 - e) << 23));
            if (!(lane & 7)) a.q.codes[size_t(a.b.n) * 32 * 64 + head * 4 + (lane >> 3)] = e;
        } else {
            auto s      = common::fp8_ue8m0_scale(fmaxf(common::warp_max(amax), 1e-4f));
            unsigned lo = common::fp8_quant_code2(x[0], x[1], s.inverse_scale);
            unsigned hi = common::fp8_quant_code2(x[2], x[3], s.inverse_scale);
            reinterpret_cast<unsigned*>(a.q.codes)[size_t(head) * 32 + lane] = lo | (hi << 16);
            scale *= common::ue8m0_to_float(s.scale);
        }
        if (!lane) {
            auto w          = a.q.fp32 ? static_cast<const float*>(a.q.weights)[head]
                                       : float(static_cast<const BF*>(a.q.weights)[head]);
            a.q.coeff[head] = w * scale;
        }
    }
    __syncthreads();
    if (!threadIdx.x) pdl::trigger_dependents();
}

// Initialize Tile<F> in register-direct layout (ZERO SMEM/LDSM in main loop!):
//   MXFP4: standard MMA B layout (w[q], w[4+q]) matching 4-shuffle transposed K.
//   FP8:   0-shuffle contiguous uint4 layout ((v0.x,v0.y), (v0.z,v0.w), (v1.x,v1.y), (v1.z,v1.w)).
template <Format F>
__device__ __forceinline__ void init_tile_direct_from_ptr(Tile<F>& tile, const Byte* q_codes,
                                                          const Byte* q_scales,
                                                          const float* q_coeff) {
    int lane = threadIdx.x & 31;
    int q    = lane & 3;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        int head = h * 8 + (lane >> 2);
        if constexpr (F == mx) {
            const auto* p    = reinterpret_cast<const unsigned*>(q_codes + head * 64);
            tile.query[h][0] = make_uint2(p[q], p[4 + q]);
            tile.query[h][1] = make_uint2(p[8 + q], p[12 + q]);
            tile.qscale[h]   = common::load_vec<unsigned>(q_scales + head * 4);
        } else {
            uint4 v0         = common::load_vec<uint4>(q_codes + head * 128 + q * 16);
            uint4 v1         = common::load_vec<uint4>(q_codes + head * 128 + 64 + q * 16);
            tile.query[h][0] = make_uint2(v0.x, v0.y);
            tile.query[h][1] = make_uint2(v0.z, v0.w);
            tile.query[h][2] = make_uint2(v1.x, v1.y);
            tile.query[h][3] = make_uint2(v1.z, v1.w);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            tile.weights[h][j] = q_coeff[h * 8 + q * 2 + j];
        }
    }
}

template <Format F, bool Swizzled = false>
__device__ __forceinline__ void quantize_q_to_smem(const Query& q, int row, Byte* q_codes,
                                                   Byte* q_scales, float* q_coeff) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp >= 8) return;
    struct alignas(8) Four {
        BF x[4];
    };
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        int h       = warp * 4 + hi;
        size_t head = size_t(row) * 32 + h;
        auto v      = common::load_vec<Four>(q.raw + head * 128 + lane * 4);
        float x[4], amax = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = float(v.x[i]);
            amax = fmaxf(amax, fabsf(x[i]));
        }
        float scale = q.scale;
        if constexpr (F == mx) {
            int e       = mx_exponent(common::warp_max<8>(amax));
            int byte_ix = lane * 2;
            if constexpr (Swizzled) byte_ix ^= (((h >> 1) & 3) << 4);
            *reinterpret_cast<unsigned short*>(q_codes + h * 64 + byte_ix) =
                fp4_four(x, __uint_as_float(unsigned(254 - e) << 23));
            if (!(lane & 7)) q_scales[h * 4 + (lane >> 3)] = Byte(e);
        } else {
            auto s      = common::fp8_ue8m0_scale(fmaxf(common::warp_max(amax), 1e-4f));
            unsigned lo = common::fp8_quant_code2(x[0], x[1], s.inverse_scale);
            unsigned hi = common::fp8_quant_code2(x[2], x[3], s.inverse_scale);
            int byte_ix = lane * 4;
            if constexpr (Swizzled) byte_ix ^= ((h & 7) << 4);
            *reinterpret_cast<unsigned*>(q_codes + h * 128 + byte_ix) = lo | (hi << 16);
            scale *= common::ue8m0_to_float(s.scale);
        }
        if (!lane) {
            float w = q.fp32 ? static_cast<const float*>(q.weights)[head]
                             : float(static_cast<const BF*>(q.weights)[head]);
            q_coeff[h] = w * scale;
        }
    }
}

// Fast 32-bit score-first subtraction-bucket threshold (~1 pass with slack, 1-2 passes exact!):
// - Pure 32-bit arithmetic on upper 32-bit score word (half reg/ALU pressure vs 64-bit!)
// - Outlier-immune body pass isolates 0.0f ReLU zeros & +INF pins into bins 0 / 255
// - Exact lower-32-bit tie-breaker ONLY entered when exact-score ties span the k-th boundary
// - Sets valid_cut = (gnz >= k) so callers NEVER publish a bogus cutoff when fewer than k keys exist!
template <int BlockThreads = 256>
__device__ Key fast_threshold_32(const Key* src, int n, int k, int slack, Histogram& hist,
                                 bool& valid_cut) {
    constexpr int NumWarps = BlockThreads / 32;
    int tid                = threadIdx.x;
    int lane               = tid & 31;
    int warp               = tid >> 5;

    unsigned lmin = 0xffffffffu, lmax = 0u, lbmin = 0xffffffffu, lbmax = 0u;
    int lnz = 0;
#pragma unroll 1
    for (int i = tid; i < n; i += BlockThreads) {
        Key v = src[i];
        if (v) {
            ++lnz;
            unsigned s = unsigned(v >> 32);
            if (s < lmin) lmin = s;
            if (s > lmax) lmax = s;
            if (s > 0x80000000u && s < 0xff800000u) {
                if (s < lbmin) lbmin = s;
                if (s > lbmax) lbmax = s;
            }
        }
    }
#pragma unroll 1
    for (int d = 16; d > 0; d >>= 1) {
        unsigned o1 = __shfl_xor_sync(0xffffffffu, lmin, d);
        unsigned o2 = __shfl_xor_sync(0xffffffffu, lmax, d);
        unsigned o3 = __shfl_xor_sync(0xffffffffu, lbmin, d);
        unsigned o4 = __shfl_xor_sync(0xffffffffu, lbmax, d);
        lnz += __shfl_xor_sync(0xffffffffu, lnz, d);
        if (o1 < lmin) lmin = o1;
        if (o2 > lmax) lmax = o2;
        if (o3 < lbmin) lbmin = o3;
        if (o4 > lbmax) lbmax = o4;
    }
    __shared__ unsigned sm_mm[4][NumWarps];
    __shared__ int sm_nz[NumWarps];
    if (!lane) {
        sm_mm[0][warp] = lmin;
        sm_mm[1][warp] = lmax;
        sm_mm[2][warp] = lbmin;
        sm_mm[3][warp] = lbmax;
        sm_nz[warp]    = lnz;
    }
    __syncthreads();
    unsigned gmin = sm_mm[0][0], gmax = sm_mm[1][0], bmin = sm_mm[2][0], bmax = sm_mm[3][0];
    int gnz = sm_nz[0];
#pragma unroll 1
    for (int w = 1; w < NumWarps; ++w) {
        if (sm_mm[0][w] < gmin) gmin = sm_mm[0][w];
        if (sm_mm[1][w] > gmax) gmax = sm_mm[1][w];
        if (sm_mm[2][w] < bmin) bmin = sm_mm[2][w];
        if (sm_mm[3][w] > bmax) bmax = sm_mm[3][w];
        gnz += sm_nz[w];
    }
    __syncthreads();
    valid_cut = (gnz >= k);
    if (gnz == 0) return 0;
    if (gnz <= k) return Key(gmin) << 32;

    auto do_locate = [&](int need_k) {
        int sum = 0, v_bin = 0;
        if (tid < 256) {
            v_bin = hist.bins[255 - tid];
            sum   = v_bin;
#pragma unroll 1
            for (int d = 1; d <= 16; d <<= 1) {
                int p = __shfl_up_sync(0xffffffffu, sum, d);
                if (lane >= d) sum += p;
            }
            if (lane == 31) hist.above[tid >> 5] = sum;
        }
        __syncthreads();
        if (tid < 256) {
            int w      = tid >> 5;
            int warp_v = lane < 8 ? hist.above[lane] : 0;
#pragma unroll 1
            for (int d = 1; d <= 4; d <<= 1) {
                int p = __shfl_up_sync(0xffffffffu, warp_v, d);
                if (lane >= d) warp_v += p;
            }
            int prev = __shfl_sync(0xffffffffu, warp_v, (w + 7) & 7);
            sum += w ? prev : 0;
            if (sum >= need_k && sum - v_bin < need_k) {
                hist.digit = 255 - tid;
                hist.need  = need_k - sum + v_bin;
                hist.hits  = v_bin;
            }
        }
        __syncthreads();
    };

    const auto* src_u32 = reinterpret_cast<const unsigned*>(src);
    unsigned lo32       = gmin;
    unsigned hi32       = gmax;
    int rem_k           = k;
    bool do_body        = (bmin < bmax) && (bmin > gmin || bmax < gmax);
    bool exact_done     = false;

#pragma unroll 1
    while (lo32 < hi32) {
        unsigned base  = do_body ? bmin : lo32;
        unsigned range = do_body ? (bmax - bmin) : (hi32 - lo32);
        int msb        = 31 - __clz(range);
        int shift      = (msb >= 8) ? (msb - 7) : 0;
        if (do_body && (range >> shift) > 253u) ++shift;

        if (tid < 256) hist.bins[tid] = 0;
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < n; i += BlockThreads) {
            unsigned s = src_u32[i * 2 + 1];
            if (s >= lo32 && s <= hi32 && (gmin > 0u || src[i] != 0)) {
                unsigned bin;
                if (do_body) {
                    if (s > bmax) bin = 255u;
                    else if (s < bmin) bin = 0u;
                    else bin = 1u + ((s - bmin) >> shift);
                } else {
                    bin = (s - base) >> shift;
                }
                atomicAdd(hist.bins + bin, 1);
            }
        }
        __syncthreads();
        do_locate(rem_k);
        int d    = hist.digit;
        int hits = hist.hits;
        int need = hist.need;
        if (do_body) {
            if (d == 255) lo32 = bmax + 1u;
            else if (d == 0) hi32 = bmin - 1u;
            else {
                lo32          = bmin + (unsigned(d - 1) << shift);
                unsigned w_m1 = (1u << shift) - 1u;
                unsigned cand = lo32 + w_m1;
                hi32          = (cand >= lo32 && cand < bmax) ? cand : bmax;
            }
            do_body = false;
        } else {
            lo32          = lo32 + (unsigned(d) << shift);
            unsigned w_m1 = (1u << shift) - 1u;
            unsigned cand = lo32 + w_m1;
            hi32          = (cand >= lo32 && cand < hi32) ? cand : hi32;
        }
        rem_k      = need;
        exact_done = (hits == need) || (slack > 0 && (k - need + hits <= slack));
        __syncthreads();
        if (exact_done) return Key(lo32) << 32;
    }

    // Score-tie resolution on lower 32 bits (~id) ONLY when exact-score ties cross k!
    unsigned tmin = 0xffffffffu, tmax = 0u;
    int tcnt = 0;
#pragma unroll 1
    for (int i = tid; i < n; i += BlockThreads) {
        Key v = src[i];
        if (v && unsigned(v >> 32) == lo32) {
            ++tcnt;
            unsigned lo = unsigned(v);
            if (lo < tmin) tmin = lo;
            if (lo > tmax) tmax = lo;
        }
    }
#pragma unroll 1
    for (int d = 16; d > 0; d >>= 1) {
        unsigned o1 = __shfl_xor_sync(0xffffffffu, tmin, d);
        unsigned o2 = __shfl_xor_sync(0xffffffffu, tmax, d);
        tcnt += __shfl_xor_sync(0xffffffffu, tcnt, d);
        if (o1 < tmin) tmin = o1;
        if (o2 > tmax) tmax = o2;
    }
    if (!lane) {
        sm_mm[0][warp] = tmin;
        sm_mm[1][warp] = tmax;
        sm_nz[warp]    = tcnt;
    }
    __syncthreads();
    unsigned gtmin = sm_mm[0][0], gtmax = sm_mm[1][0];
    int gtcnt = sm_nz[0];
#pragma unroll 1
    for (int w = 1; w < NumWarps; ++w) {
        if (sm_mm[0][w] < gtmin) gtmin = sm_mm[0][w];
        if (sm_mm[1][w] > gtmax) gtmax = sm_mm[1][w];
        gtcnt += sm_nz[w];
    }
    if (gtcnt <= rem_k || gtmin == gtmax || (slack > 0 && (k - rem_k + gtcnt <= slack)))
        return (Key(lo32) << 32) | Key(gtmin);

    unsigned tlo = gtmin, thi = gtmax;
#pragma unroll 1
    while (tlo < thi) {
        unsigned range = thi - tlo;
        int msb        = 31 - __clz(range);
        int shift      = (msb >= 8) ? (msb - 7) : 0;
        if (tid < 256) hist.bins[tid] = 0;
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < n; i += BlockThreads) {
            Key v = src[i];
            if (v && unsigned(v >> 32) == lo32) {
                unsigned lo = unsigned(v);
                if (lo >= tlo && lo <= thi) atomicAdd(hist.bins + ((lo - tlo) >> shift), 1);
            }
        }
        __syncthreads();
        do_locate(rem_k);
        int d         = hist.digit;
        int hits      = hist.hits;
        int need      = hist.need;
        tlo           = tlo + (unsigned(d) << shift);
        unsigned w_m1 = (1u << shift) - 1u;
        unsigned cand = tlo + w_m1;
        thi           = (cand >= tlo && cand < thi) ? cand : thi;
        rem_k         = need;
        bool done     = (hits == need) || (slack > 0 && (k - need + hits <= slack)) || (tlo >= thi);
        __syncthreads();
        if (done) break;
    }
    return (Key(lo32) << 32) | Key(tlo);
}

template <int BlockThreads = 256>
__device__ Key fast_prune_smem_n(Key* keys, int& size, int k, int slack, Histogram& hist,
                                 bool& valid_cut) {
    int n = size;
    if (n <= k) {
        valid_cut = false;
        return 0;
    }
    Key bound = fast_threshold_32<BlockThreads>(keys, n, k, slack, hist, valid_cut);
    __syncthreads();
    if (!threadIdx.x) size = 0;
    __syncthreads();
    int lane = threadIdx.x & 31;
#pragma unroll 1
    for (int base = 0; base < n; base += BlockThreads) {
        int i     = base + threadIdx.x;
        Key v     = i < n ? keys[i] : 0;
        bool keep = v && v >= bound;
        __syncthreads();
        unsigned ballot = __ballot_sync(0xffffffffu, keep);
        if (ballot) {
            int off = lane ? 0 : atomicAdd(&size, __popc(ballot));
            off     = __shfl_sync(0xffffffffu, off, 0);
            if (keep) keys[off + __popc(ballot & ((1u << lane) - 1))] = v;
        }
        __syncthreads();
    }
    return bound;
}

template <int BlockThreads = 256>
__device__ Key compact_global_buf_n(Key* buf, int& cnt_smem, int k, int slack, Histogram& hist,
                                    bool& valid_cut) {
    int n_old = cnt_smem;
    Key bound = fast_threshold_32<BlockThreads>(buf, n_old, k, slack, hist, valid_cut);
    __syncthreads();
    if (!threadIdx.x) cnt_smem = 0;
    __syncthreads();
    auto retained = common::l2_retained_policy();
    int lane      = threadIdx.x & 31;
#pragma unroll 1
    for (int base = 0; base < n_old; base += BlockThreads) {
        int i     = base + threadIdx.x;
        Key v     = i < n_old ? buf[i] : 0;
        bool keep = v && v >= bound;
        __syncthreads();
        unsigned ballot = __ballot_sync(0xffffffffu, keep);
        if (ballot) {
            int off = lane ? 0 : atomicAdd(&cnt_smem, __popc(ballot));
            off     = __shfl_sync(0xffffffffu, off, 0);
            if (keep) store_retained_u64(buf + off + __popc(ballot & ((1u << lane) - 1)), v, retained);
        }
        __syncthreads();
    }
    return bound;
}

// 1-pass signed 512-bin pre-filter (ZERO min/max scan!) + ctrl->cut drop + 512-bin SMEM-aggregated
// 1024-bin global hist10 emit! Uses caller-supplied bins512[512] (0 extra SMEM when aliased!).
// Falls back cleanly to fast_threshold_32 ONLY on extreme adversarial ties (> cap in one 1/8-octave bin).
template <int BlockThreads = 256>
__device__ void emit_slots_with_hist10(const Key* src, int count, int k, int cap, Histogram& hist,
                                       int* bins512, Key* dst, int* cnt_out, int* hist10_ptr,
                                       ReduceCtrl* ctrl = nullptr) {
    __shared__ int out_cnt;
    __shared__ Key bound_s;
    __shared__ int above8[8];
    __shared__ int h_digit, h_need, h_hits;
    int tid   = threadIdx.x;
    int lane  = tid & 31;
    Key bound = 0;
    if (count > cap) {
        if (tid < 256) {
            bins512[tid]       = 0;
            bins512[tid + 256] = 0;
        }
        __syncthreads();
#pragma unroll 1
        for (int i = tid; i < count; i += BlockThreads) {
            Key v = src[i];
            if (v) atomicAdd(bins512 + (map_blk_bin10(unsigned(v >> 32)) >> 1), 1);
        }
        __syncthreads();
        if (tid < 256) {
            int b0   = 511 - tid * 2;
            int c0   = bins512[b0];
            int c1   = bins512[b0 - 1];
            int gsum = c0 + c1;
            int sum  = gsum;
#pragma unroll
            for (int d = 1; d <= 16; d <<= 1) {
                int p = __shfl_up_sync(0xffffffffu, sum, d);
                if (lane >= d) sum += p;
            }
            if (lane == 31) above8[tid >> 5] = sum;
            __syncthreads();
            int w      = tid >> 5;
            int warp_v = lane < 8 ? above8[lane] : 0;
#pragma unroll
            for (int d = 1; d <= 4; d <<= 1) {
                int p = __shfl_up_sync(0xffffffffu, warp_v, d);
                if (lane >= d) warp_v += p;
            }
            int prev = __shfl_sync(0xffffffffu, warp_v, (w + 7) & 7);
            int wtot = __shfl_sync(0xffffffffu, warp_v, 7);
            sum += w ? prev : 0;
            int before = sum - gsum;
            if (!tid && wtot < k) {
                h_digit = -1;
                h_need  = k;
                h_hits  = wtot;
            }
            if (sum >= k && before < k) {
                if (before + c0 >= k) {
                    h_digit = b0;
                    h_need  = k - before;
                    h_hits  = c0;
                } else {
                    h_digit = b0 - 1;
                    h_need  = k - (before + c0);
                    h_hits  = c1;
                }
            }
        } else {
            __syncthreads();
        }
        __syncthreads();
        int d = h_digit;
        if (d >= 0) {
            int est_keep = k - h_need + h_hits;
            if (est_keep <= cap) {
                bound = Key(bin10_lower_u32(unsigned(d) << 1)) << 32;
                if (ctrl && !tid) atomic_max_key(&ctrl->cut, bound);
            } else {
                bool vc = false;
                bound   = fast_threshold_32<BlockThreads>(src, count, k, cap, hist, vc);
                if (ctrl && vc && !tid) atomic_max_key(&ctrl->cut, bound);
            }
        }
    }
    // Synchronize shared global lower bound across all threads so bound & h_off match identically.
    if (!tid) {
        Key b = bound;
        if (ctrl) {
            Key gcut = load_l2_u64(&ctrl->cut);
            if (gcut > b) b = gcut;
        }
        bound_s = b;
        out_cnt = 0;
    }
    if (tid < 256) {
        bins512[tid]       = 0;
        bins512[tid + 256] = 0;
    }
    __syncthreads();
    bound         = bound_s;
    int h_off     = min(kHist10Bins - 512, int(map_blk_bin10(unsigned(bound >> 32))));
    auto retained = common::l2_retained_policy();
#pragma unroll 1
    for (int base = 0; base < count; base += BlockThreads) {
        int i           = base + tid;
        Key v           = i < count ? src[i] : 0;
        bool keep       = v && v >= bound;
        unsigned ballot = __ballot_sync(0xffffffffu, keep);
        if (ballot) {
            int off = lane ? 0 : atomicAdd(&out_cnt, __popc(ballot));
            off     = __shfl_sync(0xffffffffu, off, 0);
            if (keep) {
                store_retained_u64(dst + off + __popc(ballot & ((1u << lane) - 1)), v, retained);
                int b10 = int(map_blk_bin10(unsigned(v >> 32)));
                int rel = b10 - h_off;
                if (unsigned(rel) < 512u) atomicAdd(bins512 + rel, 1);
                else atomicAdd(hist10_ptr + b10, 1);
            }
        }
    }
    __syncthreads();
    if (tid < 256) {
        int c0 = bins512[tid];
        if (c0) atomicAdd(hist10_ptr + h_off + tid, c0);
        int c1 = bins512[tid + 256];
        if (c1) atomicAdd(hist10_ptr + h_off + tid + 256, c1);
    }
    if (!tid) store_retained_u32(cnt_out, out_cnt, retained);
}

// ZERO-BARRIER single-pass filter from SMEM src[0..count-1] directly into L2-retained dst!
template <int BlockThreads = 256>
__device__ void emit_filtered_retained(const Key* src, int count, Key gcut, Key* dst, int* cnt_out) {
    __shared__ int out_cnt;
    if (!threadIdx.x) out_cnt = 0;
    __syncthreads();
    auto retained = common::l2_retained_policy();
    int lane      = threadIdx.x & 31;
#pragma unroll 1
    for (int base = 0; base < count; base += BlockThreads) {
        int i           = base + threadIdx.x;
        Key v           = i < count ? src[i] : 0;
        bool keep       = v && v >= gcut;
        unsigned ballot = __ballot_sync(0xffffffffu, keep);
        if (ballot) {
            int off = lane ? 0 : atomicAdd(&out_cnt, __popc(ballot));
            off     = __shfl_sync(0xffffffffu, off, 0);
            if (keep) store_retained_u64(dst + off + __popc(ballot & ((1u << lane) - 1)), v, retained);
        }
    }
    __syncthreads();
    if (!threadIdx.x) store_retained_u32(cnt_out, out_cnt, retained);
}

template <int BlockThreads = 256>
__device__ __forceinline__ void clear_selection_n(Selection out) {
    if (!threadIdx.x) *out.count = 0;
    for (int i = threadIdx.x; i < out.k; i += BlockThreads) {
        out.ids[i] = -1;
        if (out.keys) out.keys[i] = 0;
    }
}

// Tiny non-unrolled bitonic descending sort for <= 512 u64 keys (supports 256 or 512 threads!)
template <int BlockThreads = 256>
__device__ void tiny_sort_u64_desc(Key* keys, int capacity) {
    int n = max(32, 1 << (32 - __clz(max(1, capacity - 1))));
    for (int i = threadIdx.x; i < n; i += BlockThreads) {
        if (i >= capacity) keys[i] = 0;
    }
    __syncthreads();
#pragma unroll 1
    for (int width = 2; width <= n; width <<= 1) {
#pragma unroll 1
        for (int step = width >> 1; step >= 32; step >>= 1) {
#pragma unroll 1
            for (int i = threadIdx.x; i < (n >> 1); i += BlockThreads) {
                int j          = i + (i & -step);
                Key x          = keys[j];
                Key y          = keys[j + step];
                bool flip      = (j & width) ? (x > y) : (x < y);
                keys[j]        = flip ? y : x;
                keys[j + step] = flip ? x : y;
            }
            __syncthreads();
        }
#pragma unroll 1
        for (int i = threadIdx.x; i < n; i += BlockThreads) {
            Key x = keys[i];
#pragma unroll
            for (int step = 16; step >= 1; step >>= 1) {
                if (step < width) {
                    Key other    = __shfl_xor_sync(0xffffffffu, x, step);
                    bool smaller = bool(i & step) != bool(i & width);
                    if (smaller ? (x > other) : (x < other)) x = other;
                }
            }
            keys[i] = x;
        }
        __syncthreads();
    }
}

// Register-pre-sorted bitonic ascending sort for <= 512 u32 IDs (~0.8 us, ZERO width<=32 barriers!)
template <int BlockThreads = 256>
__device__ void fast_publish_ids_512(Key* keys, int count, int out_k, Selection out) {
    auto* ids = reinterpret_cast<unsigned*>(keys);
    int tid   = threadIdx.x;
    auto warp_bitonic_32 = [](unsigned& x, int idx) {
#pragma unroll
        for (int w = 2; w <= 32; w <<= 1) {
            bool dir = (idx & w) != 0;
#pragma unroll
            for (int s = w >> 1; s >= 1; s >>= 1) {
                unsigned o  = __shfl_xor_sync(0xffffffffu, x, s);
                bool bigger = ((idx & s) != 0) != dir;
                if (bigger ? (x < o) : (x > o)) x = o;
            }
        }
    };
    unsigned a = 0x7fffffffu, b = 0x7fffffffu;
    if constexpr (BlockThreads == 256) {
        a = tid < count && keys[tid] ? ~unsigned(keys[tid]) : 0x7fffffffu;
        b = (tid + 256) < count && keys[tid + 256] ? ~unsigned(keys[tid + 256]) : 0x7fffffffu;
        warp_bitonic_32(a, tid);
        warp_bitonic_32(b, tid + 256);
        __syncthreads();
        ids[tid]       = a;
        ids[tid + 256] = b;
    } else {
        a = tid < count && keys[tid] ? ~unsigned(keys[tid]) : 0x7fffffffu;
        warp_bitonic_32(a, tid);
        __syncthreads();
        ids[tid] = a;
    }
    __syncthreads();
#pragma unroll 1
    for (int width = 64; width <= 512; width <<= 1) {
#pragma unroll 1
        for (int step = width >> 1; step >= 32; step >>= 1) {
            if (tid < 256) {
                int j         = tid + (tid & -step);
                unsigned x    = ids[j];
                unsigned y    = ids[j + step];
                bool flip     = (j & width) ? (x < y) : (x > y);
                ids[j]        = flip ? y : x;
                ids[j + step] = flip ? x : y;
            }
            __syncthreads();
        }
        if constexpr (BlockThreads == 256) {
            unsigned x0 = ids[tid];
            unsigned x1 = ids[tid + 256];
            bool d0     = (tid & width) != 0;
            bool d1     = ((tid + 256) & width) != 0;
#pragma unroll
            for (int step = 16; step >= 1; step >>= 1) {
                unsigned o0 = __shfl_xor_sync(0xffffffffu, x0, step);
                unsigned o1 = __shfl_xor_sync(0xffffffffu, x1, step);
                bool b0     = ((tid & step) != 0) != d0;
                bool b1     = (((tid + 256) & step) != 0) != d1;
                if (b0 ? (x0 < o0) : (x0 > o0)) x0 = o0;
                if (b1 ? (x1 < o1) : (x1 > o1)) x1 = o1;
            }
            ids[tid]       = x0;
            ids[tid + 256] = x1;
        } else {
            unsigned x0 = ids[tid];
            bool d0     = (tid & width) != 0;
#pragma unroll
            for (int step = 16; step >= 1; step >>= 1) {
                unsigned o0 = __shfl_xor_sync(0xffffffffu, x0, step);
                bool b0     = ((tid & step) != 0) != d0;
                if (b0 ? (x0 < o0) : (x0 > o0)) x0 = o0;
            }
            ids[tid] = x0;
        }
        __syncthreads();
    }
    int live_cnt = min(count, out_k);
    for (int i = tid; i < out_k; i += BlockThreads) {
        unsigned v = i < 512 ? ids[i] : 0x7fffffffu;
        bool live  = v != 0x7fffffffu;
        out.ids[i] = live ? int(v) : -1;
        if (!live && (!i || ids[i - 1] != 0x7fffffffu)) *out.count = i;
        if (live && i + 1 == out_k) *out.count = out_k;
    }
    if (!tid && live_cnt == 0) *out.count = 0;
}

// In-SMEM exact Top-512 finish using caller-supplied final_keys[512] (ZERO extra SMEM!)
template <int BlockThreads = 256>
__device__ void finish_slots_in_smem(Key* keys, int n_live, Key* final_keys, Histogram& hist,
                                     Selection out) {
    __shared__ int final_cnt;
    Key* work = keys;
    if (n_live > out.k) {
        bool vc   = false;
        Key bound = fast_threshold_32<BlockThreads>(keys, n_live, out.k, 0, hist, vc);
        if (!threadIdx.x) final_cnt = 0;
        __syncthreads();
        int lane = threadIdx.x & 31;
#pragma unroll 1
        for (int base = 0; base < n_live; base += BlockThreads) {
            int i           = base + threadIdx.x;
            Key v           = i < n_live ? keys[i] : 0;
            bool keep       = v && v >= bound;
            unsigned ballot = __ballot_sync(0xffffffffu, keep);
            if (ballot) {
                int off = lane ? 0 : atomicAdd(&final_cnt, __popc(ballot));
                off     = __shfl_sync(0xffffffffu, off, 0);
                int dst = off + __popc(ballot & ((1u << lane) - 1));
                if (keep && dst < 512) final_keys[dst] = v;
            }
        }
        __syncthreads();
        work   = final_keys;
        n_live = min(final_cnt, out.k);
    } else if (n_live > 0) {
        // Strip any zero slots from unpruned contiguous buffers (e.g. fan == 1).
        if (!threadIdx.x) final_cnt = 0;
        __syncthreads();
        int lane = threadIdx.x & 31;
#pragma unroll 1
        for (int base = 0; base < n_live; base += BlockThreads) {
            int i           = base + threadIdx.x;
            Key v           = i < n_live ? keys[i] : 0;
            bool keep       = v != 0;
            unsigned ballot = __ballot_sync(0xffffffffu, keep);
            if (ballot) {
                int off = lane ? 0 : atomicAdd(&final_cnt, __popc(ballot));
                off     = __shfl_sync(0xffffffffu, off, 0);
                int dst = off + __popc(ballot & ((1u << lane) - 1));
                if (keep && dst < 512) final_keys[dst] = v;
            }
        }
        __syncthreads();
        work   = final_keys;
        n_live = min(final_cnt, out.k);
    }
    if (!n_live) {
        clear_selection_n<BlockThreads>(out);
        return;
    }
    if (out.keys) {
        tiny_sort_u64_desc<BlockThreads>(work, n_live);
        for (int i = threadIdx.x; i < out.k; i += BlockThreads)
            out.keys[i] = i < n_live ? work[i] : 0;
        __syncthreads();
    }
    fast_publish_ids_512<BlockThreads>(work, n_live, out.k, out);
}

// Fast finish for Blocks (<= 2048 keys in 32KB static SMEM keys[4096])
__device__ void fast_finish_blocks(Key* keys, int& size, Histogram& hist, Selection out) {
    bool vc = false;
    if (size > out.k) fast_prune_smem_n<256>(keys, size, out.k, 0, hist, vc);
    int n_live = size;
    if (!n_live) {
        clear_selection(out);
        return;
    }
    for (int i = n_live + threadIdx.x; i < out.k; i += threads) {
        out.ids[i] = -1;
        if (out.keys) out.keys[i] = 0;
    }
    if (out.keys) {
        if (n_live > 1024) radix_scores(keys, n_live);
        else tiny_sort_u64_desc<256>(keys, n_live);
        for (int i = threadIdx.x; i < n_live; i += threads) out.keys[i] = keys[i];
        __syncthreads();
    }
    using Radix   = cub::BlockRadixSort<unsigned, threads, 8>;
    auto& scratch = *reinterpret_cast<typename Radix::TempStorage*>(keys);
    unsigned ids[8];
    unsigned lmax_id = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i      = j * threads + threadIdx.x;
        unsigned v = (i < n_live && keys[i]) ? ~unsigned(keys[i]) : 0x7fffffffu;
        ids[j]     = v;
        if (v != 0x7fffffffu && v > lmax_id) lmax_id = v;
    }
    unsigned gmax_id = common::warp_max(lmax_id);
    __shared__ unsigned wmax_id[8];
    if ((threadIdx.x & 31) == 0) wmax_id[threadIdx.x >> 5] = gmax_id;
    __syncthreads();
    gmax_id = (threadIdx.x < 8) ? wmax_id[threadIdx.x] : 0;
    gmax_id = common::warp_max(gmax_id);
    if (!threadIdx.x) wmax_id[0] = gmax_id;
    __syncthreads();
    unsigned max_id = wmax_id[0];
    int bits        = max_id ? min(31, 32 - __clz(max_id)) : 1;
    unsigned sent   = (bits < 31) ? ((1u << bits) - 1u) : 0x7fffffffu;
    if (sent <= max_id) {
        bits = min(31, bits + 1);
        sent = (bits < 31) ? ((1u << bits) - 1u) : 0x7fffffffu;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (ids[j] == 0x7fffffffu) ids[j] = sent;
    }
    Radix(scratch).SortBlockedToStriped(ids, 0, bits);
    __syncthreads();
    auto* sorted = reinterpret_cast<unsigned*>(keys);
#pragma unroll
    for (int j = 0; j < 8; ++j) sorted[j * threads + threadIdx.x] = ids[j];
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = j * threads + threadIdx.x;
        if (i < n_live) {
            bool live  = ids[j] != sent;
            out.ids[i] = live ? int(ids[j]) : -1;
            if (!live && (!i || sorted[i - 1] != sent)) *out.count = i;
            if (live && i + 1 == n_live) *out.count = n_live;
        }
    }
}

// Register-Direct Streaming Decode Kernel (Q=1 per CTA) with IN-KERNEL last-CTA slots finish:
// - MXFP4: 3 CTAs/SM (144 CTAs/wave), 0 spills, 32KB SMEM (SlotCap=3840 -> 0 K-loop prunes on 1M c2!)
// - FP8:   2 CTAs/SM ( 96 CTAs/wave), 0 spills, 48KB SMEM (SlotCap=5760 -> 0 K-loop prunes on 1M c2!)
// - Shared ctrl->cut drops 99.5% of keys in epilogue -> ~2K contiguous L2 survivors -> ~3 us finish!
// - ZERO separate slots reduce kernel launch! ZERO 64KB carveout switch!
template <Format F, bool Source>
__global__ __launch_bounds__(256, (F == mx ? 3 : 2)) void stream_decode_q1_kernel(Index a) {
    constexpr int BK                = 128; // 8 warps * 16 slots
    constexpr int Bytes             = Tile<F>::bytes;
    constexpr int SlotCap           = (F == mx) ? 3712 : 5632; // 29.7KB + 2KB bins512 = 33.0KB (3 CTAs/SM MXFP4, 2 FP8!)
    constexpr int WorkCap           = SlotCap - 512;           // final_keys[512] shares top of slot_keys!
    constexpr int CheckStridePruned = 4;

    __shared__ union {
        Histogram hist;
        int bins512[512];
    } h_smem;
    __shared__ alignas(16) Key slot_keys[SlotCap];
    __shared__ int slot_size;
    __shared__ int blk_size;

    const int q     = blockIdx.x / a.splits;
    const int split = blockIdx.x % a.splits;
    const int vis   = a.visible(q);
    const int n     = a.length(q, vis);
    if (!vis || !n) {
        if (!split) {
            clear_selection(a.slots.row(q));
            if constexpr (Source) clear_selection(a.blocks.row(q));
            if (!threadIdx.x) pdl::trigger_dependents();
        }
        return;
    }
    const int fan = stream_fanout_q1(n, a.splits);
    if (split >= fan) return;
    const bool dense = Source && a.dense_candidates(n);
    if (dense && !split) enumerate(a.blocks.row(q), n);

    // Wait for query_init_kernel (Q codes/scales/coeff + zeroed ctrl & hist10 hot in L2!)
    pdl::wait_for_dependencies();

    Tile<F> tile;
    {
        const Byte* q_codes  = a.q.codes + size_t(q) * 32 * Bytes;
        const Byte* q_scales = a.q.codes + size_t(a.b.n) * 32 * 64 + size_t(q) * 32 * 4;
        const float* q_coeff = a.q.coeff + size_t(q) * 32;
        init_tile_direct_from_ptr<F>(tile, q_codes, q_scales, q_coeff);
    }
    if (!threadIdx.x) {
        slot_size = 0;
        blk_size  = 0;
    }
    __syncthreads();

    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int r_in_b = lane >> 2;
    const int quad   = lane & 3;

    const bool dense_pages = (Source || !a.filter) && (a.p.shift >= 4);
    int lo, hi;
    if (dense_pages) {
        lo = int(((std::int64_t(n) * split) / fan) & ~std::int64_t(1));
        hi = (split + 1 == fan) ? n : int(((std::int64_t(n) * (split + 1)) / fan) & ~std::int64_t(1));
    } else {
        lo = int((std::int64_t(n) * split) / fan);
        hi = int((std::int64_t(n) * (split + 1)) / fan);
    }
    const int row = a.b.rows[a.b.segment(q)];

    // Keep minimal pointers live across K-loop so MXFP4 fits cleanly in 80 regs with STACK:0!
    Key* blk_stage = nullptr;
    if constexpr (Source) {
        auto l0   = StreamLayout::make(a.partial, a.b.n, a.splits, true, kQ1SlotCap, kVerifyBlockCap);
        blk_stage = l0.block_buf(q, split, a.splits);
    }

    int pt_id            = -1;
    unsigned pt_addr     = 0;
    auto refill_pt_dense = [&](int iter_base) {
        int m = lo + (iter_base + lane) * 16 + 2 * warp;
        int g = m < hi ? a.global_block<Source>(q, m) : -1;
        if (g >= 0 && g * 8 < vis) {
            pt_id       = g;
            unsigned pg = (unsigned(g) * 8) >> a.p.shift;
            pt_addr     = a.p.table[size_t(row) * a.p.stride + (a.p.cp == 1 ? pg : pg / a.p.cp)];
        } else {
            pt_id   = -1;
            pt_addr = 0;
        }
    };
    auto refill_pt_filt = [&](int iter_base) {
        int sub_iter = lane >> 1;
        int b_sub    = lane & 1;
        int m        = lo + (iter_base + sub_iter) * 16 + 2 * warp + b_sub;
        int g        = m < hi ? a.global_block<Source>(q, m) : -1;
        if (g >= 0 && g * 8 < vis) {
            pt_id       = g;
            unsigned pg = (unsigned(g) * 8) >> a.p.shift;
            pt_addr     = a.p.table[size_t(row) * a.p.stride + (a.p.cp == 1 ? pg : pg / a.p.cp)];
        } else {
            pt_id   = -1;
            pt_addr = 0;
        }
    };

    struct RegTile {
        uint4 v0a, v1a;
        uint4 v0b, v1b;
        unsigned sc0, sc1;
        int blk0, blk1;
    };

    auto issue_load = [&](int iter_idx) -> RegTile {
        RegTile rt{};
        size_t pg0, pg1;
        if (dense_pages) {
            if ((iter_idx & 31) == 0) refill_pt_dense(iter_idx);
            int src_lane = iter_idx & 31;
            int g0       = __shfl_sync(0xffffffffu, pt_id, src_lane);
            pg0          = size_t(__shfl_sync(0xffffffffu, pt_addr, src_lane)) << 8;
            pg1          = pg0;
            int m0       = lo + iter_idx * 16 + 2 * warp;
            rt.blk0      = g0;
            rt.blk1      = (g0 >= 0 && m0 + 1 < hi && (g0 + 1) * 8 < vis) ? (g0 + 1) : -1;
        } else {
            if ((iter_idx & 15) == 0) refill_pt_filt(iter_idx);
            int src_lane = (iter_idx & 15) * 2;
            rt.blk0      = __shfl_sync(0xffffffffu, pt_id, src_lane);
            rt.blk1      = __shfl_sync(0xffffffffu, pt_id, src_lane + 1);
            pg0          = size_t(__shfl_sync(0xffffffffu, pt_addr, src_lane)) << 8;
            pg1          = size_t(__shfl_sync(0xffffffffu, pt_addr, src_lane + 1)) << 8;
        }

        const auto policy = common::l2_streaming_policy();
        int j0            = rt.blk0 * 8 + r_in_b;
        bool ok0          = rt.blk0 >= 0 && j0 < vis;
        if (ok0) {
            unsigned sl0   = a.p.slot(j0);
            const Byte* p0 = a.p.codes + pg0 + sl0 * Bytes + quad * 16;
            rt.v0a         = load_streaming_u128(p0, policy);
            if constexpr (is_fp8_code(F)) {
                rt.v0b = load_streaming_u128(p0 + 64, policy);
                if constexpr (has_fp8_k_scale(F)) {
                    if (quad == 0) rt.sc0 = a.p.scales[pg0 + sl0];
                }
            } else {
                if (quad == 0) rt.sc0 = load_streaming_u32(a.p.scales + pg0 + sl0 * 4, policy);
            }
        }
        rt.sc0   = __shfl_sync(0xffffffffu, rt.sc0, lane & ~3);
        int j1   = rt.blk1 * 8 + r_in_b;
        bool ok1 = rt.blk1 >= 0 && j1 < vis;
        if (ok1) {
            unsigned sl1   = a.p.slot(j1);
            const Byte* p1 = a.p.codes + pg1 + sl1 * Bytes + quad * 16;
            rt.v1a         = load_streaming_u128(p1, policy);
            if constexpr (is_fp8_code(F)) {
                rt.v1b = load_streaming_u128(p1 + 64, policy);
                if constexpr (has_fp8_k_scale(F)) {
                    if (quad == 0) rt.sc1 = a.p.scales[pg1 + sl1];
                }
            } else {
                if (quad == 0) rt.sc1 = load_streaming_u32(a.p.scales + pg1 + sl1 * 4, policy);
            }
        }
        rt.sc1 = __shfl_sync(0xffffffffu, rt.sc1, lane & ~3);
        return rt;
    };

    const int n_iters = (hi - lo + 15) / 16;
    RegTile cur{};
    if (n_iters > 0) cur = issue_load(0);

    const bool direct_blocks = Source && !dense && (hi - lo <= kVerifyBlockCap);
    bool pruned_slots        = false;
    Key local_scut           = 0;
    Key local_bcut           = 0;
    int s_max_sz             = 0;
    int b_max_sz             = 0;
    constexpr int s_thresh_p = SlotCap - CheckStridePruned * BK;
    constexpr int b_thresh   = kVerifyBlockCap - CheckStridePruned * 16;

#pragma unroll 1
    for (int iter = 0; iter < n_iters; ++iter) {
        RegTile nxt{};
        if (iter + 1 < n_iters) nxt = issue_load(iter + 1);

        float sc0 = 0.f, sc1 = 0.f;
        if constexpr (F == mx) {
            transpose_quad4(cur.v0a, quad);
            transpose_quad4(cur.v1a, quad);
            unsigned sf = (lane & 1) ? cur.sc1 : cur.sc0;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float c[4]{};
                mma_mx(c, make_uint2(cur.v0a.x, cur.v0a.y), make_uint2(cur.v1a.x, cur.v1a.y),
                       tile.query[h][0], sf, tile.qscale[h]);
                mma_mx(c, make_uint2(cur.v0a.z, cur.v0a.w), make_uint2(cur.v1a.z, cur.v1a.w),
                       tile.query[h][1], sf >> 16, tile.qscale[h] >> 16);
                float w0 = tile.weights[h][0], w1 = tile.weights[h][1];
                sc0 = fmaf(w0, fmaxf(0.f, c[0]), sc0);
                sc0 = fmaf(w1, fmaxf(0.f, c[1]), sc0);
                sc1 = fmaf(w0, fmaxf(0.f, c[2]), sc1);
                sc1 = fmaf(w1, fmaxf(0.f, c[3]), sc1);
            }
        } else {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float c[4]{};
                auto b0 = tile.query[h][0];
                mma_fp8_e4m3_fast(c[0], c[1], c[2], c[3], cur.v0a.x, cur.v1a.x, cur.v0a.y,
                                  cur.v1a.y, b0.x, b0.y);
                auto b1 = tile.query[h][1];
                mma_fp8_e4m3_fast(c[0], c[1], c[2], c[3], cur.v0a.z, cur.v1a.z, cur.v0a.w,
                                  cur.v1a.w, b1.x, b1.y);
                auto b2 = tile.query[h][2];
                mma_fp8_e4m3_fast(c[0], c[1], c[2], c[3], cur.v0b.x, cur.v1b.x, cur.v0b.y,
                                  cur.v1b.y, b2.x, b2.y);
                auto b3 = tile.query[h][3];
                mma_fp8_e4m3_fast(c[0], c[1], c[2], c[3], cur.v0b.z, cur.v1b.z, cur.v0b.w,
                                  cur.v1b.w, b3.x, b3.y);
                float w0 = tile.weights[h][0], w1 = tile.weights[h][1];
                sc0 = fmaf(w0, fmaxf(0.f, c[0]), sc0);
                sc0 = fmaf(w1, fmaxf(0.f, c[1]), sc0);
                sc1 = fmaf(w0, fmaxf(0.f, c[2]), sc1);
                sc1 = fmaf(w1, fmaxf(0.f, c[3]), sc1);
            }
        }

        sc0 = common::warp_sum<4>(sc0);
        sc1 = common::warp_sum<4>(sc1);
        if constexpr (has_fp8_k_scale(F)) {
            sc0 *= common::ue8m0_to_float(cur.sc0);
            sc1 *= common::ue8m0_to_float(cur.sc1);
        }

        int j0     = cur.blk0 * 8 + r_in_b;
        int j1     = cur.blk1 * 8 + r_in_b;
        bool live0 = cur.blk0 >= 0 && j0 < vis;
        bool live1 = cur.blk1 >= 0 && j1 < vis;

        Key sk = 0;
        if (quad == 0 && live0) sk = pack(sc0, unsigned(j0));
        else if (quad == 1 && live1) sk = pack(sc1, unsigned(j1));

        if (!pruned_slots) {
            // Contiguous lock-free write: ZERO atomics, ZERO bank conflicts, ZERO prunes on 1M c2!
            if (quad < 2) slot_keys[iter * BK + warp * 16 + r_in_b * 2 + quad] = sk;
        } else {
            int ns = add_track(slot_keys, &slot_size, sk, sk > local_scut);
            if (ns > s_max_sz) s_max_sz = ns;
        }

        if constexpr (Source) {
            if (!dense) {
                float best0 = common::warp_max(live0 ? sc0 : -CUDART_INF_F);
                float best1 = common::warp_max(live1 ? sc1 : -CUDART_INF_F);
                int pin_blk = (vis - 1) / 8;
                Key bk      = 0;
                if (lane == 0 && cur.blk0 >= 0 && cur.blk0 * 8 < vis)
                    bk = pack(cur.blk0 == pin_blk ? CUDART_INF_F : best0, unsigned(cur.blk0));
                else if (lane == 1 && cur.blk1 >= 0 && cur.blk1 * 8 < vis)
                    bk = pack(cur.blk1 == pin_blk ? CUDART_INF_F : best1, unsigned(cur.blk1));
                if (direct_blocks) {
                    int idx = iter * 16 + warp * 2 + lane;
                    if (lane < 2 && idx < (hi - lo))
                        store_retained_u64(blk_stage + idx, bk, common::l2_retained_policy());
                } else {
                    int nb = add_track(blk_stage, &blk_size, bk, bk > local_bcut);
                    if (nb > b_max_sz) b_max_sz = nb;
                }
            }
        }

        // Exact capacity check: ZERO K-loop prunes on 1M c2 (3712 <= 3840 MXFP4, 5504 <= 5760 FP8),
        // and AT MOST 1 prune on 1M l20!
        if (iter + 1 < n_iters) {
            if (!pruned_slots) {
                int det_cnt = (iter + 1) * BK;
                bool need_s = (det_cnt + BK > SlotCap);
                bool need_b = Source && !dense && !direct_blocks &&
                              (((iter + 1) & (CheckStridePruned - 1)) == 0) &&
                              (b_max_sz > b_thresh);
                if (need_s || (Source && !dense && !direct_blocks &&
                               (((iter + 1) & (CheckStridePruned - 1)) == 0) &&
                               __syncthreads_or(need_b))) {
                    if (need_s) {
                        if (!threadIdx.x) slot_size = det_cnt;
                        __syncthreads();
                        auto* c0 = StreamLayout::make(a.partial, a.b.n, a.splits, Source,
                                                      kQ1SlotCap, kVerifyBlockCap)
                                       .ctrl_ptr(q, 0);
                        Key gcut = load_l2_u64(&c0->cut);
                        if (gcut > local_scut) local_scut = gcut;
                        bool vc = false;
                        Key bnd = fast_prune_smem_n<256>(slot_keys, slot_size, a.slots.k, 640,
                                                         h_smem.hist, vc);
                        if (vc) {
                            if (bnd > local_scut) local_scut = bnd;
                            if (!threadIdx.x) atomic_max_key(&c0->cut, bnd);
                        }
                        pruned_slots = true;
                        s_max_sz     = 0;
                    }
                    if constexpr (Source) {
                        if (!dense && !direct_blocks && blk_size > b_thresh) {
                            bool vc = false;
                            Key bnd = compact_global_buf_n<256>(blk_stage, blk_size, a.blocks.k,
                                                                2160, h_smem.hist, vc);
                            if (vc && bnd > local_bcut) local_bcut = bnd;
                            b_max_sz = 0;
                        }
                    }
                    __syncthreads();
                }
            } else if (((iter + 1) & (CheckStridePruned - 1)) == 0) {
                // Refresh global cut so 99.5% of subsequent keys skip SMEM atomics completely!
                auto* c0 = StreamLayout::make(a.partial, a.b.n, a.splits, Source, kQ1SlotCap,
                                              kVerifyBlockCap)
                               .ctrl_ptr(q, 0);
                Key gcut = load_l2_u64(&c0->cut);
                if (gcut > local_scut) local_scut = gcut;
                bool need_s = (s_max_sz > s_thresh_p);
                bool need_b = Source && !dense && !direct_blocks && (b_max_sz > b_thresh);
                if (__syncthreads_or(need_s || need_b)) {
                    if (slot_size > s_thresh_p) {
                        bool vc = false;
                        Key bnd = fast_prune_smem_n<256>(slot_keys, slot_size, a.slots.k, 640,
                                                         h_smem.hist, vc);
                        if (vc) {
                            if (bnd > local_scut) local_scut = bnd;
                            if (!threadIdx.x) atomic_max_key(&c0->cut, bnd);
                        }
                        s_max_sz = 0;
                    }
                    if constexpr (Source) {
                        if (!dense && !direct_blocks && blk_size > b_thresh) {
                            bool vc = false;
                            Key bnd = compact_global_buf_n<256>(blk_stage, blk_size, a.blocks.k,
                                                                2160, h_smem.hist, vc);
                            if (vc && bnd > local_bcut) local_bcut = bnd;
                            b_max_sz = 0;
                        }
                    }
                    __syncthreads();
                }
            }
        }
        cur = nxt;
    }

    if (!pruned_slots && !threadIdx.x) slot_size = n_iters * BK;
    __syncthreads();

    // Single-CTA fast path (fan == 1, e.g. L <= 1K or splits == 1): finish slots directly in SMEM!
    // When Source && !dense (e.g. cp > 1 or block_keys != nullptr), publish block count for
    // reduce_hist_kernel BEFORE triggering PDL dependents so candidate blocks are never skipped.
    if (fan == 1) {
        if constexpr (Source) {
            if (!dense) {
                int bc = direct_blocks ? (hi - lo) : blk_size;
                if (!direct_blocks && bc > kVerifyBlockCap) {
                    bool vc = false;
                    compact_global_buf_n<256>(blk_stage, blk_size, a.blocks.k, kVerifyBlockCap,
                                              h_smem.hist, vc);
                    bc = blk_size;
                }
                auto layout = StreamLayout::make(a.partial, a.b.n, a.splits, true, kQ1SlotCap,
                                                 kVerifyBlockCap);
                if (!threadIdx.x)
                    store_retained_u32(layout.scnt_ptr(q, 1, a.splits), bc,
                                       common::l2_retained_policy());
                __syncthreads();
            }
        }
        if (!threadIdx.x) pdl::trigger_dependents();
        finish_slots_in_smem<256>(slot_keys, slot_size, slot_keys + WorkCap, h_smem.hist,
                                  a.slots.row(q));
        return;
    }
    if (!threadIdx.x) pdl::trigger_dependents();

    // 1-pass signed 512-bin filter + global ctrl->cut drop + zero-barrier L2 emit + SMEM-aggregated hist10!
    auto layout = StreamLayout::make(a.partial, a.b.n, a.splits, Source, kQ1SlotCap, kVerifyBlockCap);
    emit_slots_with_hist10<256>(slot_keys, slot_size, a.slots.k, kQ1SlotCap, h_smem.hist,
                                h_smem.bins512, layout.slot_buf(q, split, a.splits),
                                layout.scnt_ptr(q, 0, a.splits) + split, layout.hist10_ptr(q, 0),
                                layout.ctrl_ptr(q, 0));

    if constexpr (Source) {
        if (!dense) {
            auto retained = common::l2_retained_policy();
            int bc        = direct_blocks ? (hi - lo) : blk_size;
            if (!direct_blocks && bc > kVerifyBlockCap) {
                bool vc = false;
                compact_global_buf_n<256>(blk_stage, blk_size, a.blocks.k, kVerifyBlockCap,
                                          h_smem.hist, vc);
                bc = blk_size;
            }
            // slot_keys (30.7KB+) is now dead -> reuse first 4KB as SMEM 1024-bin block histogram!
            __syncthreads();
            int* local_bh = reinterpret_cast<int*>(slot_keys);
            reinterpret_cast<uint4*>(local_bh)[threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();
            int pairs = bc >> 1;
#pragma unroll 1
            for (int i = threadIdx.x; i < pairs; i += threads) {
                ulonglong2 p = load_l2_u128(blk_stage + i * 2);
                if (p.x) atomicAdd(local_bh + map_blk_bin10(unsigned(p.x >> 32)), 1);
                if (p.y) atomicAdd(local_bh + map_blk_bin10(unsigned(p.y >> 32)), 1);
            }
            if ((bc & 1) && !threadIdx.x) {
                Key v = load_l2_u64(blk_stage + bc - 1);
                if (v) atomicAdd(local_bh + map_blk_bin10(unsigned(v >> 32)), 1);
            }
            __syncthreads();
            int* g_bh = layout.hist10_ptr(q, 1);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int b = threadIdx.x * 4 + j;
                int c = local_bh[b];
                if (c) atomicAdd(g_bh + b, c);
            }
            if (!threadIdx.x)
                store_retained_u32(layout.scnt_ptr(q, 1, a.splits) + split, bc, retained);
        }
    }
}

// Dynamic SMEM sizing for 512-thread (16 warps/SM, full 99KB SMEM) stream_verify_q8_kernel!
template <Format F>
__host__ __device__ constexpr int verify_q8_slot_cap(int q_cnt) {
    if constexpr (F == mx) {
        if (q_cnt <= 3) return 3072;
        if (q_cnt <= 6) return 1728;
        return 1152;
    } else {
        if (q_cnt <= 3) return 3072;
        if (q_cnt <= 6) return 1472;
        return 960;
    }
}

template <Format F>
__host__ __device__ constexpr size_t verify_q8_smem_bytes(int q_cnt) {
    constexpr int Bytes = Tile<F>::bytes;
    size_t q_bytes = size_t(q_cnt) * (32 * Bytes + (F == mx ? 32 * 4 : 0) + 32 * sizeof(float));
    q_bytes        = (q_bytes + 15) & ~size_t(15);
    size_t s_bytes = size_t(q_cnt) * size_t(verify_q8_slot_cap<F>(q_cnt)) * sizeof(Key);
    return q_bytes + s_bytes;
}

// Multi-query Register-Direct Streaming Verify Kernel (2 <= T_seq <= 8):
// - 512 threads (16 warps/SM, 48 CTAs = 1 exact wave!), global ctrl[qi]->cut refresh in K-loop!
// - Staggered parallel in-kernel last-CTA slots finish across q_cnt SMs (ZERO slots reduce kernel!)
template <Format F, bool Source>
__global__ __launch_bounds__(512, 1) void stream_verify_q8_kernel(Index a) {
    constexpr int VThreads = 512;
    constexpr int MaxQ     = 8;
    constexpr int BK       = 256; // 32 blocks = 16 warps * 2 blocks/warp
    constexpr int Bytes    = Tile<F>::bytes;

    extern __shared__ Byte dyn_smem[];
    __shared__ Histogram hist;
    __shared__ int s_cnt[MaxQ];
    __shared__ int b_cnt[MaxQ];
    __shared__ Key s_cut_smem[MaxQ];
    __shared__ Key b_cut_smem[MaxQ];
    __shared__ int vis_q_arr[MaxQ];
    __shared__ int dense_q_arr[MaxQ];

    int seq     = blockIdx.x / a.splits;
    int split   = blockIdx.x % a.splits;
    int first   = a.b.begin(seq);
    int q_cnt   = min(MaxQ, a.b.t);
    int max_vis = 0, max_n = 0;
    for (int qi = 0; qi < q_cnt; ++qi) {
        int v   = a.visible(first + qi);
        max_vis = max(max_vis, v);
        max_n   = max(max_n, a.length(first + qi, v));
    }
    if (!max_vis || !max_n) {
        if (!split) {
            for (int qi = 0; qi < q_cnt; ++qi) {
                clear_selection_n<VThreads>(a.slots.row(first + qi));
                if constexpr (Source) clear_selection_n<VThreads>(a.blocks.row(first + qi));
            }
        }
        return;
    }
    int fan = stream_fanout_q8(max_n, a.splits);
    if (split >= fan) return;

    auto layout =
        StreamLayout::make(a.partial, a.b.n, a.splits, Source, kVerifySlotCap, kVerifyBlockCap);

    if (!split) {
        for (int qi = 0; qi < q_cnt; ++qi) {
            int q  = first + qi;
            int v  = a.visible(q);
            int nq = a.length(q, v);
            if (!v || !nq) {
                clear_selection_n<VThreads>(a.slots.row(q));
                if constexpr (Source) clear_selection_n<VThreads>(a.blocks.row(q));
            } else if constexpr (Source) {
                if (a.dense_candidates(nq) && threadIdx.x < 256) enumerate(a.blocks.row(q), nq);
            }
        }
    }

    pdl::wait_for_dependencies();

    const int slot_cap_v = verify_q8_slot_cap<F>(q_cnt);
    Byte* q_codes_base   = dyn_smem;
    Byte* q_scales_base  = q_codes_base + size_t(q_cnt) * 32 * Bytes;
    float* q_coeff_base  = reinterpret_cast<float*>(
        q_scales_base + (F == mx ? size_t(q_cnt) * 32 * 4 : 0));
    size_t q_bytes =
        (size_t(q_cnt) * (32 * Bytes + (F == mx ? 32 * 4 : 0) + 32 * sizeof(float)) + 15) &
        ~size_t(15);
    Key* smem_slots_base = reinterpret_cast<Key*>(dyn_smem + q_bytes);

    auto q_codes_ptr    = [&](int qi) -> Byte* { return q_codes_base + size_t(qi) * 32 * Bytes; };
    auto q_scales_ptr   = [&](int qi) -> Byte* { return q_scales_base + size_t(qi) * 32 * 4; };
    auto q_coeff_ptr    = [&](int qi) -> float* { return q_coeff_base + size_t(qi) * 32; };
    auto smem_slots_ptr = [&](int qi) -> Key* { return smem_slots_base + size_t(qi) * slot_cap_v; };

    for (int qi = 0; qi < q_cnt; ++qi) {
        int q                      = first + qi;
        const Byte* src_q          = a.q.codes + size_t(q) * 32 * Bytes;
        Byte* dst_q                = q_codes_ptr(qi);
        constexpr int chunks_per_q = (32 * Bytes) / 16;
        constexpr int vecs_per_row = Bytes / 16;
        for (int c = threadIdx.x; c < chunks_per_q; c += VThreads) {
            int h   = c / vecs_per_row;
            int col = (c % vecs_per_row) * 16;
            *reinterpret_cast<uint4*>(dst_q + h * Bytes + swizzle_col16<F>(h, col)) =
                *reinterpret_cast<const uint4*>(src_q + h * Bytes + col);
        }
        if constexpr (F == mx) {
            for (int i = threadIdx.x; i < 32; i += VThreads) {
                reinterpret_cast<unsigned*>(q_scales_ptr(qi))[i] =
                    reinterpret_cast<const unsigned*>(a.q.codes + size_t(a.b.n) * 32 * 64 +
                                                      size_t(q) * 32 * 4)[i];
            }
        }
        if (threadIdx.x < 32)
            q_coeff_ptr(qi)[threadIdx.x] = a.q.coeff[size_t(q) * 32 + threadIdx.x];
    }
    if (threadIdx.x < MaxQ) {
        int qi          = threadIdx.x;
        s_cnt[qi]       = 0;
        b_cnt[qi]       = 0;
        s_cut_smem[qi]  = 0;
        b_cut_smem[qi]  = 0;
        int vq          = qi < q_cnt ? a.visible(first + qi) : 0;
        vis_q_arr[qi]   = vq;
        dense_q_arr[qi] = (qi < q_cnt && Source && a.dense_candidates(a.length(first + qi, vq))) ? 1 : 0;
    }
    __syncthreads();

    const bool dense_pages = (a.p.shift >= 4);
    int lo, hi;
    if (dense_pages) {
        lo = int(((std::int64_t(max_n) * split) / fan) & ~std::int64_t(1));
        hi = (split + 1 == fan)
                 ? max_n
                 : int(((std::int64_t(max_n) * (split + 1)) / fan) & ~std::int64_t(1));
    } else {
        lo = int((std::int64_t(max_n) * split) / fan);
        hi = int((std::int64_t(max_n) * (split + 1)) / fan);
    }
    int row       = a.b.rows[seq];
    int warp      = threadIdx.x >> 5;
    int lane      = threadIdx.x & 31;
    int r_in_b    = lane >> 2;
    int quad      = lane & 3;
    auto policy   = common::l2_streaming_policy();
    auto retained = common::l2_retained_policy();

    int pt_id            = -1;
    unsigned pt_addr     = 0;
    auto refill_pt_dense = [&](int iter_base) {
        int m = lo + (iter_base + lane) * 32 + 2 * warp;
        int g = m < hi ? a.global_block<Source>(first, m) : -1;
        if (g >= 0 && g * 8 < max_vis) {
            pt_id       = g;
            unsigned pg = (unsigned(g) * 8) >> a.p.shift;
            pt_addr     = a.p.table[size_t(row) * a.p.stride + (a.p.cp == 1 ? pg : pg / a.p.cp)];
        } else {
            pt_id   = -1;
            pt_addr = 0;
        }
    };
    auto refill_pt_gen = [&](int iter_base) {
        int sub_iter = lane >> 1;
        int b_sub    = lane & 1;
        int m        = lo + (iter_base + sub_iter) * 32 + 2 * warp + b_sub;
        int g        = m < hi ? a.global_block<Source>(first, m) : -1;
        if (g >= 0 && g * 8 < max_vis) {
            pt_id       = g;
            unsigned pg = (unsigned(g) * 8) >> a.p.shift;
            pt_addr     = a.p.table[size_t(row) * a.p.stride + (a.p.cp == 1 ? pg : pg / a.p.cp)];
        } else {
            pt_id   = -1;
            pt_addr = 0;
        }
    };

    struct RegTile {
        uint4 v0a, v1a;
        uint4 v0b, v1b;
        unsigned sc0, sc1;
        int blk0, blk1;
    };

    auto issue_load = [&](int iter_idx) -> RegTile {
        RegTile rt{};
        size_t pg0, pg1;
        if (dense_pages) {
            if ((iter_idx & 31) == 0) refill_pt_dense(iter_idx);
            int src_lane = iter_idx & 31;
            int g0       = __shfl_sync(0xffffffffu, pt_id, src_lane);
            pg0          = size_t(__shfl_sync(0xffffffffu, pt_addr, src_lane)) << 8;
            pg1          = pg0;
            int m0       = lo + iter_idx * 32 + 2 * warp;
            rt.blk0      = g0;
            rt.blk1      = (g0 >= 0 && m0 + 1 < hi && (g0 + 1) * 8 < max_vis) ? (g0 + 1) : -1;
        } else {
            if ((iter_idx & 15) == 0) refill_pt_gen(iter_idx);
            int src_lane = (iter_idx & 15) * 2;
            rt.blk0      = __shfl_sync(0xffffffffu, pt_id, src_lane);
            rt.blk1      = __shfl_sync(0xffffffffu, pt_id, src_lane + 1);
            pg0          = size_t(__shfl_sync(0xffffffffu, pt_addr, src_lane)) << 8;
            pg1          = size_t(__shfl_sync(0xffffffffu, pt_addr, src_lane + 1)) << 8;
        }

        int j0   = rt.blk0 * 8 + r_in_b;
        bool ok0 = rt.blk0 >= 0 && j0 < max_vis;
        if (ok0) {
            unsigned sl0   = a.p.slot(j0);
            const Byte* p0 = a.p.codes + pg0 + sl0 * Bytes + quad * 16;
            rt.v0a         = load_streaming_u128(p0, policy);
            if constexpr (is_fp8_code(F)) {
                rt.v0b = load_streaming_u128(p0 + 64, policy);
                if constexpr (has_fp8_k_scale(F)) {
                    if (quad == 0) rt.sc0 = a.p.scales[pg0 + sl0];
                }
            } else {
                if (quad == 0) rt.sc0 = load_streaming_u32(a.p.scales + pg0 + sl0 * 4, policy);
            }
        }
        rt.sc0   = __shfl_sync(0xffffffffu, rt.sc0, lane & ~3);
        int j1   = rt.blk1 * 8 + r_in_b;
        bool ok1 = rt.blk1 >= 0 && j1 < max_vis;
        if (ok1) {
            unsigned sl1   = a.p.slot(j1);
            const Byte* p1 = a.p.codes + pg1 + sl1 * Bytes + quad * 16;
            rt.v1a         = load_streaming_u128(p1, policy);
            if constexpr (is_fp8_code(F)) {
                rt.v1b = load_streaming_u128(p1 + 64, policy);
                if constexpr (has_fp8_k_scale(F)) {
                    if (quad == 0) rt.sc1 = a.p.scales[pg1 + sl1];
                }
            } else {
                if (quad == 0) rt.sc1 = load_streaming_u32(a.p.scales + pg1 + sl1 * 4, policy);
            }
        }
        rt.sc1 = __shfl_sync(0xffffffffu, rt.sc1, lane & ~3);
        return rt;
    };

    int n_iters = (hi - lo + 31) / 32;
    RegTile cur{};
    if (n_iters > 0) cur = issue_load(0);

    const bool direct_blocks = Source && (hi - lo <= kVerifyBlockCap);
    const int check_stride   = (q_cnt <= 3) ? 4 : 2;
    const int s_thresh       = slot_cap_v - check_stride * BK;
    const int b_thresh       = kVerifyBlockCap - check_stride * 32;
    bool pruned_any_q        = false;

#pragma unroll 1
    for (int iter = 0; iter < n_iters; ++iter) {
        RegTile nxt{};
        if (iter + 1 < n_iters) nxt = issue_load(iter + 1);

        transpose_quad4(cur.v0a, quad);
        transpose_quad4(cur.v1a, quad);
        if constexpr (is_fp8_code(F)) {
            transpose_quad4(cur.v0b, quad);
            transpose_quad4(cur.v1b, quad);
        }
        unsigned sf = (lane & 1) ? cur.sc1 : cur.sc0;
        float ksc0  = has_fp8_k_scale(F) ? common::ue8m0_to_float(cur.sc0) : 1.f;
        float ksc1  = has_fp8_k_scale(F) ? common::ue8m0_to_float(cur.sc1) : 1.f;

#pragma unroll 1
        for (int qi = 0; qi < q_cnt; ++qi) {
            int vis_q = vis_q_arr[qi];
            if (!vis_q) continue;
            int q             = first + qi;
            const Byte* qcode = q_codes_ptr(qi);
            const Byte* qsc   = q_scales_ptr(qi);
            const float* qcf  = q_coeff_ptr(qi);
            unsigned qs_reg[4];
            if constexpr (F == mx) {
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    qs_reg[h] = common::load_vec<unsigned>(qsc + (h * 8 + r_in_b) * 4);
            }
            float acc[4][4]{};
            if constexpr (F == mx) {
#pragma unroll
                for (int z = 0; z < 2; ++z) {
                    uint2 ka = z == 0 ? make_uint2(cur.v0a.x, cur.v0a.y) : make_uint2(cur.v0a.z, cur.v0a.w);
                    uint2 kb = z == 0 ? make_uint2(cur.v1a.x, cur.v1a.y) : make_uint2(cur.v1a.z, cur.v1a.w);
#pragma unroll
                    for (int hg = 0; hg < 2; ++hg) {
                        int h_row = hg * 16 + (lane & 7) + ((lane >> 4) << 3);
                        int col   = z * 32 + (((lane >> 3) & 1) << 4);
                        unsigned b0x, b0y, b1x, b1y;
                        common::ldmatrix_x4(
                            b0x, b0y, b1x, b1y,
                            common::smem_addr(qcode + h_row * Bytes + swizzle_col16<F>(h_row, col)));
                        mma_mx(acc[hg * 2], ka, kb, make_uint2(b0x, b0y), sf >> (16 * z),
                               qs_reg[hg * 2] >> (16 * z));
                        mma_mx(acc[hg * 2 + 1], ka, kb, make_uint2(b1x, b1y), sf >> (16 * z),
                               qs_reg[hg * 2 + 1] >> (16 * z));
                    }
                }
            } else {
                const uint2 ka_arr[4] = {{cur.v0a.x, cur.v0a.y},
                                         {cur.v0a.z, cur.v0a.w},
                                         {cur.v0b.x, cur.v0b.y},
                                         {cur.v0b.z, cur.v0b.w}};
                const uint2 kb_arr[4] = {{cur.v1a.x, cur.v1a.y},
                                         {cur.v1a.z, cur.v1a.w},
                                         {cur.v1b.x, cur.v1b.y},
                                         {cur.v1b.z, cur.v1b.w}};
#pragma unroll
                for (int z = 0; z < 4; ++z) {
#pragma unroll
                    for (int hg = 0; hg < 2; ++hg) {
                        int h_row = hg * 16 + (lane & 7) + ((lane >> 4) << 3);
                        int col   = z * 32 + (((lane >> 3) & 1) << 4);
                        unsigned b0x, b0y, b1x, b1y;
                        common::ldmatrix_x4(
                            b0x, b0y, b1x, b1y,
                            common::smem_addr(qcode + h_row * Bytes + swizzle_col16<F>(h_row, col)));
                        mma_fp8_e4m3_fast(acc[hg * 2][0], acc[hg * 2][1], acc[hg * 2][2],
                                          acc[hg * 2][3], ka_arr[z].x, kb_arr[z].x, ka_arr[z].y,
                                          kb_arr[z].y, b0x, b0y);
                        mma_fp8_e4m3_fast(acc[hg * 2 + 1][0], acc[hg * 2 + 1][1],
                                          acc[hg * 2 + 1][2], acc[hg * 2 + 1][3], ka_arr[z].x,
                                          kb_arr[z].x, ka_arr[z].y, kb_arr[z].y, b1x, b1y);
                    }
                }
            }

            float sc0 = 0.f, sc1 = 0.f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float2 w = *reinterpret_cast<const float2*>(qcf + h * 8 + quad * 2);
                sc0      = fmaf(w.x, fmaxf(0.f, acc[h][0]), sc0);
                sc0      = fmaf(w.y, fmaxf(0.f, acc[h][1]), sc0);
                sc1      = fmaf(w.x, fmaxf(0.f, acc[h][2]), sc1);
                sc1      = fmaf(w.y, fmaxf(0.f, acc[h][3]), sc1);
            }
            sc0 = common::warp_sum<4>(sc0);
            sc1 = common::warp_sum<4>(sc1);
            if constexpr (has_fp8_k_scale(F)) {
                sc0 *= ksc0;
                sc1 *= ksc1;
            }
            int j0     = cur.blk0 * 8 + r_in_b;
            int j1     = cur.blk1 * 8 + r_in_b;
            bool live0 = cur.blk0 >= 0 && j0 < vis_q;
            bool live1 = cur.blk1 >= 0 && j1 < vis_q;
            Key sk     = 0;
            if (quad == 0 && live0) sk = pack(sc0, unsigned(j0));
            else if (quad == 1 && live1) sk = pack(sc1, unsigned(j1));

            if (!pruned_any_q) {
                if (quad < 2)
                    smem_slots_ptr(qi)[iter * BK + warp * 16 + r_in_b * 2 + quad] = sk;
            } else {
                add(smem_slots_ptr(qi), &s_cnt[qi], sk, sk > s_cut_smem[qi]);
            }
            if constexpr (Source) {
                if (!dense_q_arr[qi]) {
                    float best0 = common::warp_max(live0 ? sc0 : -CUDART_INF_F);
                    float best1 = common::warp_max(live1 ? sc1 : -CUDART_INF_F);
                    int pin_blk = (vis_q - 1) / 8;
                    Key bk      = 0;
                    if (lane == 0 && cur.blk0 >= 0 && cur.blk0 * 8 < vis_q)
                        bk = pack(cur.blk0 == pin_blk ? CUDART_INF_F : best0, unsigned(cur.blk0));
                    else if (lane == 1 && cur.blk1 >= 0 && cur.blk1 * 8 < vis_q)
                        bk = pack(cur.blk1 == pin_blk ? CUDART_INF_F : best1, unsigned(cur.blk1));
                    if (direct_blocks) {
                        int idx = iter * 32 + warp * 2 + lane;
                        if (lane < 2 && idx < (hi - lo))
                            store_retained_u64(layout.block_buf(q, split, a.splits) + idx, bk,
                                               retained);
                    } else {
                        add(layout.block_buf(q, split, a.splits), &b_cnt[qi], bk,
                            bk > b_cut_smem[qi]);
                    }
                }
            }
        }

        if (((iter + 1) & (check_stride - 1)) == 0 && iter + 1 < n_iters) {
            if (!pruned_any_q) {
                int det_cnt = (iter + 1) * BK;
                bool need_s = det_cnt > s_thresh;
                bool need_b = false;
                if constexpr (Source) {
                    if (!direct_blocks) {
                        __syncthreads();
                        if (threadIdx.x < q_cnt && !dense_q_arr[threadIdx.x])
                            need_b = b_cnt[threadIdx.x] > b_thresh;
                        need_b = __syncthreads_or(need_b);
                    }
                }
                if (need_s || need_b) {
                    if (threadIdx.x < q_cnt) s_cnt[threadIdx.x] = det_cnt;
                    __syncthreads();
                    pruned_any_q = true;
#pragma unroll 1
                    for (int qi = 0; qi < q_cnt; ++qi) {
                        int q = first + qi;
                        if (need_s && vis_q_arr[qi]) {
                            ReduceCtrl* c0 = layout.ctrl_ptr(q, 0);
                            Key gcut       = load_l2_u64(&c0->cut);
                            if (!threadIdx.x && gcut > s_cut_smem[qi]) s_cut_smem[qi] = gcut;
                            bool vc = false;
                            Key bnd = fast_prune_smem_n<VThreads>(smem_slots_ptr(qi), s_cnt[qi],
                                                                  a.slots.k, 576, hist, vc);
                            if (vc && !threadIdx.x) {
                                if (bnd > s_cut_smem[qi]) s_cut_smem[qi] = bnd;
                                atomic_max_key(&c0->cut, bnd);
                            }
                        }
                        if constexpr (Source) {
                            if (!direct_blocks && !dense_q_arr[qi] && b_cnt[qi] > b_thresh) {
                                bool vc = false;
                                Key bnd = compact_global_buf_n<VThreads>(
                                    layout.block_buf(q, split, a.splits), b_cnt[qi], a.blocks.k,
                                    2160, hist, vc);
                                if (!threadIdx.x && vc && bnd > b_cut_smem[qi]) b_cut_smem[qi] = bnd;
                            }
                        }
                    }
                    __syncthreads();
                }
            } else {
                // Refresh global ctrl[qi]->cut so 99.5% of subsequent keys skip SMEM atomics!
                if (threadIdx.x < q_cnt) {
                    int qi   = threadIdx.x;
                    Key gcut = load_l2_u64(&layout.ctrl_ptr(first + qi, 0)->cut);
                    if (gcut > s_cut_smem[qi]) s_cut_smem[qi] = gcut;
                }
                __syncthreads();
                bool any_over = false;
                if (threadIdx.x < q_cnt) {
                    int qi   = threadIdx.x;
                    any_over = (s_cnt[qi] > s_thresh) ||
                               (Source && !direct_blocks && !dense_q_arr[qi] && b_cnt[qi] > b_thresh);
                }
                if (__syncthreads_or(any_over)) {
#pragma unroll 1
                    for (int qi = 0; qi < q_cnt; ++qi) {
                        int q = first + qi;
                        if (s_cnt[qi] > min(a.slots.k + 160, s_thresh - 1)) {
                            ReduceCtrl* c0 = layout.ctrl_ptr(q, 0);
                            bool vc        = false;
                            Key bnd        = fast_prune_smem_n<VThreads>(
                                smem_slots_ptr(qi), s_cnt[qi], a.slots.k, 576, hist, vc);
                            if (vc && !threadIdx.x) {
                                if (bnd > s_cut_smem[qi]) s_cut_smem[qi] = bnd;
                                atomic_max_key(&c0->cut, bnd);
                            }
                        }
                        if constexpr (Source) {
                            if (!direct_blocks && !dense_q_arr[qi] && b_cnt[qi] > b_thresh) {
                                bool vc = false;
                                Key bnd = compact_global_buf_n<VThreads>(
                                    layout.block_buf(q, split, a.splits), b_cnt[qi], a.blocks.k,
                                    2160, hist, vc);
                                if (!threadIdx.x && vc && bnd > b_cut_smem[qi]) b_cut_smem[qi] = bnd;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
        cur = nxt;
    }

    if (!pruned_any_q && threadIdx.x < q_cnt) s_cnt[threadIdx.x] = n_iters * BK;
    __syncthreads();

    // Single-CTA fast path (fan == 1): finish all q_cnt queries' slots directly from SMEM, and
    // publish scnt_ptr(q, 1, a.splits)[0] for any non-dense Source query (e.g. cp > 1 or
    // block_keys != nullptr) BEFORE triggering PDL dependents so reduce_hist_kernel finishes blocks.
    if (fan == 1) {
        if constexpr (Source) {
#pragma unroll 1
            for (int qi = 0; qi < q_cnt; ++qi) {
                int q     = first + qi;
                int vis_q = vis_q_arr[qi];
                if (!vis_q || !a.length(q, vis_q) || dense_q_arr[qi]) continue;
                Key* stg_b = layout.block_buf(q, split, a.splits);
                int bc     = direct_blocks ? (hi - lo) : b_cnt[qi];
                if (!direct_blocks && bc > kVerifyBlockCap) {
                    bool vc = false;
                    compact_global_buf_n<VThreads>(stg_b, b_cnt[qi], a.blocks.k, kVerifyBlockCap,
                                                   hist, vc);
                    bc = b_cnt[qi];
                }
                if (!threadIdx.x)
                    store_retained_u32(layout.scnt_ptr(q, 1, a.splits), bc, retained);
                __syncthreads();
            }
        }
        if (!threadIdx.x) pdl::trigger_dependents();
        Key* final_keys = reinterpret_cast<Key*>(dyn_smem);
#pragma unroll 1
        for (int qi = 0; qi < q_cnt; ++qi) {
            int q     = first + qi;
            int vis_q = vis_q_arr[qi];
            if (!vis_q || !a.length(q, vis_q)) continue;
            finish_slots_in_smem<VThreads>(smem_slots_ptr(qi), s_cnt[qi], final_keys, hist,
                                           a.slots.row(q));
            __syncthreads();
        }
        return;
    }
    if (!threadIdx.x) pdl::trigger_dependents();

    // 1-pass fixed-8bit filter + L2 emit + exact 1024-bin global hist10 for all q_cnt queries!
#pragma unroll 1
    for (int qi = 0; qi < q_cnt; ++qi) {
        int q     = first + qi;
        int vis_q = vis_q_arr[qi];
        if (!vis_q || !a.length(q, vis_q)) continue;
        emit_slots_with_hist10<VThreads>(smem_slots_ptr(qi), s_cnt[qi], a.slots.k, kVerifySlotCap,
                                         hist, reinterpret_cast<int*>(dyn_smem),
                                         layout.slot_buf(q, split, a.splits),
                                         layout.scnt_ptr(q, 0, a.splits) + split,
                                         layout.hist10_ptr(q, 0), layout.ctrl_ptr(q, 0));
        if constexpr (Source) {
            if (!dense_q_arr[qi]) {
                Key* stg_b = layout.block_buf(q, split, a.splits);
                int bc     = direct_blocks ? (hi - lo) : b_cnt[qi];
                if (!direct_blocks && bc > kVerifyBlockCap) {
                    bool vc = false;
                    compact_global_buf_n<VThreads>(stg_b, b_cnt[qi], a.blocks.k, kVerifyBlockCap,
                                                   hist, vc);
                    bc = b_cnt[qi];
                }
                // q_codes_base (>= 4KB at dyn_smem) is dead after K-loop -> 1024-bin SMEM hist!
                int* local_bh = reinterpret_cast<int*>(dyn_smem);
                if (threadIdx.x < 256)
                    reinterpret_cast<uint4*>(local_bh)[threadIdx.x] = make_uint4(0u, 0u, 0u, 0u);
                __syncthreads();
                int pairs = bc >> 1;
#pragma unroll 1
                for (int i = threadIdx.x; i < pairs; i += VThreads) {
                    ulonglong2 p = load_l2_u128(stg_b + i * 2);
                    if (p.x) atomicAdd(local_bh + map_blk_bin10(unsigned(p.x >> 32)), 1);
                    if (p.y) atomicAdd(local_bh + map_blk_bin10(unsigned(p.y >> 32)), 1);
                }
                if ((bc & 1) && !threadIdx.x) {
                    Key v = load_l2_u64(stg_b + bc - 1);
                    if (v) atomicAdd(local_bh + map_blk_bin10(unsigned(v >> 32)), 1);
                }
                __syncthreads();
                int* g_bh = layout.hist10_ptr(q, 1);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int b = threadIdx.x * 2 + j;
                    int c = local_bh[b];
                    if (c) atomicAdd(g_bh + b, c);
                }
                if (!threadIdx.x)
                    store_retained_u32(layout.scnt_ptr(q, 1, a.splits) + split, bc, retained);
            }
        }
        __syncthreads();
    }
}

// Unified Zero-Carveout 32KB Static-SMEM Histogram Reduction Kernel (BOTH slots AND blocks!):
// - ZERO cudaFuncSetAttribute (35.2 KB static SMEM -> 0 carveout reconfig stall, 2 CTAs/SM!)
// - On L20 (HasBlocks=true), slots CTAs and blocks CTAs execute IN PARALLEL in ONE kernel launch!
// - Fast path (total_ge <= 3584 slots / 4096 blocks): 16 CTAs filter L2 splits in ~0.5 us ->
//   1 CTA loads ~700 slots / ~2500 blocks and finishes in ~2-4 us!
// - Adversarial fallback (total_ge > work_cap, e.g. all ties): 100% exact streaming fast_prune!
template <bool Grouped, bool HasBlocks>
__global__ void reduce_hist_kernel(Index a, size_t slot_cap, size_t block_cap, int max_rs,
                                   int max_rb) {
    constexpr int kSmemKeys = 4096;
    __shared__ alignas(16) union {
        Key top_keys[kSmemKeys]; // 32,768 bytes
        int h[kHist10Bins];      //  4,096 bytes
    } smem;
    __shared__ Histogram hist;
    __shared__ int sm_cnts[160];
    __shared__ int top_size;
    __shared__ int cut_bin_s;
    __shared__ int total_ge_s;
    __shared__ bool is_last_cta;

    const int per_q   = max_rs + (HasBlocks ? max_rb : 0);
    const int q       = blockIdx.x / per_q;
    const int local_r = blockIdx.x % per_q;
    const bool is_blk = HasBlocks && (local_r >= max_rs);
    const int r_idx   = is_blk ? (local_r - max_rs) : local_r;
    const int kind    = is_blk ? 1 : 0;

    int vis = a.visible(q);
    int n   = a.length(q, vis);
    if (!vis || !n) return;
    if (is_blk && a.dense_candidates(n)) return;

    int fan_n = n;
    if constexpr (Grouped) {
        int seq   = a.b.segment(q);
        int first = a.b.begin(seq);
        int q_cnt = min(8, a.b.t);
        fan_n     = 0;
        for (int qi = 0; qi < q_cnt; ++qi) {
            int vq = a.visible(first + qi);
            fan_n  = max(fan_n, a.length(first + qi, vq));
        }
    }
    int fan = Grouped ? stream_fanout_q8(fan_n, a.splits) : stream_fanout_q1(fan_n, a.splits);
    if (fan <= 1) {
        if constexpr (HasBlocks) {
            if (is_blk && r_idx == 0) {
                auto layout = StreamLayout::make(a.partial, a.b.n, a.splits, HasBlocks, slot_cap,
                                                 block_cap);
                pdl::wait_for_dependencies();
                int cnt        = load_l2_i32(layout.scnt_ptr(q, 1, a.splits));
                const Key* src = layout.block_buf(q, 0, a.splits);
                int tid        = threadIdx.x;
                int lane       = tid & 31;
                if (!tid) top_size = 0;
                __syncthreads();
#pragma unroll 1
                for (int base = 0; base < cnt; base += threads) {
                    int i           = base + tid;
                    Key v           = i < cnt ? load_l2_u64(src + i) : 0;
                    bool keep       = v != 0;
                    unsigned ballot = __ballot_sync(0xffffffffu, keep);
                    if (ballot) {
                        int off = lane ? 0 : atomicAdd(&top_size, __popc(ballot));
                        off     = __shfl_sync(0xffffffffu, off, 0);
                        if (keep) smem.top_keys[off + __popc(ballot & ((1u << lane) - 1))] = v;
                    }
                }
                __syncthreads();
                fast_finish_blocks(smem.top_keys, top_size, hist, a.blocks.row(q));
            }
        }
        return;
    }
    int r_cnt = is_blk ? reduce_blk_ctas_for(fan, max_rb) : reduce_slot_ctas_for(fan, max_rs);
    if (r_idx >= r_cnt) return;

    auto layout        = StreamLayout::make(a.partial, a.b.n, a.splits, HasBlocks, slot_cap, block_cap);
    Selection out      = (is_blk ? a.blocks : a.slots).row(q);
    ReduceCtrl* ctrl   = layout.ctrl_ptr(q, kind);
    const int work_cap = is_blk ? kSmemKeys : (kSmemKeys - 512);
    const int s2_cap   = is_blk ? kS2BlockCap : kS2SlotCap;

    pdl::wait_for_dependencies();

    // Step 1: Vectorized 128-bit load of 1024-bin histogram (ZERO SMEM, ZERO barrier!) -> cut_bin!
    const int* g_hist = layout.hist10_ptr(q, kind);
    int tid           = threadIdx.x;
    int lane          = tid & 31;
    int warp          = tid >> 5;
    int b0            = 1023 - tid * 4;
    int4 hv           = load_l2_i32x4(g_hist + (255 - tid) * 4);
    int c0 = hv.w, c1 = hv.z, c2 = hv.y, c3 = hv.x;
    int gsum = c0 + c1 + c2 + c3;
    int sum  = gsum;
#pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        int p = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += p;
    }
    if (lane == 31) hist.above[warp] = sum;
    __syncthreads();
    int wv = lane < 8 ? hist.above[lane] : 0;
#pragma unroll
    for (int d = 1; d <= 4; d <<= 1) {
        int p = __shfl_up_sync(0xffffffffu, wv, d);
        if (lane >= d) wv += p;
    }
    int wprev = __shfl_sync(0xffffffffu, wv, (warp + 7) & 7);
    int wtot  = __shfl_sync(0xffffffffu, wv, 7);
    sum += warp ? wprev : 0;
    int before = sum - gsum;
    if (!tid) {
        cut_bin_s  = 0;
        total_ge_s = wtot;
    }
    __syncthreads();
    if (sum >= out.k && before < out.k) {
        int acc = before + c0, bin = b0;
        if (acc < out.k) {
            acc += c1;
            bin = b0 - 1;
            if (acc < out.k) {
                acc += c2;
                bin = b0 - 2;
                if (acc < out.k) {
                    acc += c3;
                    bin = b0 - 3;
                }
            }
        }
        cut_bin_s  = bin;
        total_ge_s = acc;
    }
    __syncthreads();
    int cut_bin  = cut_bin_s;
    int total_ge = total_ge_s;
    Key bin_lo   = Key(bin10_lower_u32(unsigned(cut_bin))) << 32;
    Key bin_hi =
        (cut_bin < 1023) ? (Key(bin10_lower_u32(unsigned(cut_bin + 1))) << 32) : ~Key(0);

    auto split_ptr = [&](int sp_idx) -> const Key* {
        return is_blk ? layout.block_buf(q, sp_idx, a.splits)
                      : layout.slot_buf(q, sp_idx, a.splits);
    };

    if (total_ge <= work_cap) {
        int s_lo = (fan * r_idx) / r_cnt;
        int s_hi = (fan * (r_idx + 1)) / r_cnt;
        int n_s  = s_hi - s_lo;
        if (tid < n_s) sm_cnts[tid] = load_l2_i32(layout.scnt_ptr(q, kind, a.splits) + s_lo + tid);
        if (!tid) top_size = 0;
        __syncthreads();

        // Fast Path: 48 CTAs (1 CTA/SM -> 3 splits/CTA!), 2x-ILP L2 scan!
#pragma unroll 1
        for (int k = 0; k < n_s; ++k) {
            int cnt = sm_cnts[k];
            if (cnt <= 0) continue;
            const Key* sp = split_ptr(s_lo + k);
            int pairs     = cnt >> 1;
#pragma unroll 1
            for (int base_i = 0; base_i < cnt; base_i += threads * 4) {
                int i0 = base_i + tid * 2;
                int i1 = i0 + threads * 2;
                Key v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                if (tid + (base_i >> 1) < pairs) {
                    ulonglong2 p0 = load_l2_u128(sp + i0);
                    v0            = p0.x;
                    v1            = p0.y;
                } else if (i0 < cnt) {
                    v0 = load_l2_u64(sp + i0);
                }
                if (tid + (base_i >> 1) + threads < pairs) {
                    ulonglong2 p1 = load_l2_u128(sp + i1);
                    v2            = p1.x;
                    v3            = p1.y;
                } else if (i1 < cnt) {
                    v2 = load_l2_u64(sp + i1);
                }
                add(smem.top_keys, &top_size, v0, v0 && v0 >= bin_lo);
                add(smem.top_keys, &top_size, v1, v1 && v1 >= bin_lo);
                add(smem.top_keys, &top_size, v2, v2 && v2 >= bin_lo);
                add(smem.top_keys, &top_size, v3, v3 && v3 >= bin_lo);
            }
        }
        __syncthreads();
        if (r_cnt > 1) {
            if (top_size > 0) {
                __shared__ unsigned q_base;
                if (!tid) q_base = atomicAdd(&ctrl->surv_cnt, unsigned(top_size));
                __syncthreads();
                Key* dst      = layout.s2buf_ptr(q, kind, 0) + q_base;
                auto retained = common::l2_retained_policy();
                for (int i = tid; i < top_size; i += threads)
                    store_retained_u64(dst + i, smem.top_keys[i], retained);
                __syncthreads();
            }
            if (!tid) {
                __threadfence();
                unsigned done = atomicAdd(&ctrl->arrived, 1u) + 1u;
                is_last_cta   = (done == unsigned(r_cnt));
            }
            __syncthreads();
            if (!is_last_cta) return;

            int total       = min(work_cap, int(load_l2_u32(&ctrl->surv_cnt)));
            const Key* qsrc = layout.s2buf_ptr(q, kind, 0);
            // Fast 1-pass partition for slots when cut_bin is a regular 19-bit bin:
            //   keys >= bin_hi go straight to final_keys[0..gt_cnt-1] (auto-winners!)
            //   keys in [bin_lo, bin_hi) go to smem.top_keys[0..eq_cnt-1] (only ~300 keys!)
            const bool regular_bin = (cut_bin != 0 && cut_bin != 511 && cut_bin != 1023);
            if (!is_blk && total > out.k && regular_bin) {
                Key* final_keys = smem.top_keys + (kSmemKeys - 512);
                __shared__ int gt_cnt, eq_cnt;
                if (!tid) {
                    gt_cnt = 0;
                    eq_cnt = 0;
                }
                __syncthreads();
                int pairs = total >> 1;
                for (int base = 0; base < pairs; base += threads) {
                    int i = base + tid;
                    Key vs[2]{0, 0};
                    if (i < pairs) {
                        ulonglong2 p = load_l2_u128(qsrc + i * 2);
                        vs[0]        = p.x;
                        vs[1]        = p.y;
                    }
#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        Key v   = vs[m];
                        bool gt = v && v >= bin_hi;
                        bool eq = v && !gt;
                        add(final_keys, &gt_cnt, v, gt);
                        add(smem.top_keys, &eq_cnt, v, eq);
                    }
                }
                __syncthreads();
                if ((total & 1) && !tid) {
                    Key v = load_l2_u64(qsrc + total - 1);
                    if (v) {
                        if (v >= bin_hi) final_keys[gt_cnt++] = v;
                        else smem.top_keys[eq_cnt++] = v;
                    }
                }
                __syncthreads();
                int need_rem = out.k - gt_cnt;
                if (need_rem > 0 && eq_cnt > 0) {
                    // Single 256-bin refinement over known 19-bit [bin_lo_32, bin_hi_32) -> 0 min/max scan!
                    unsigned lo32 = unsigned(bin_lo >> 32);
                    unsigned hi32 = unsigned(bin_hi >> 32) - 1u;
                    int rem_k     = need_rem;
                    int eq_n      = eq_cnt;
                    const auto* eq_u32 = reinterpret_cast<const unsigned*>(smem.top_keys);
                    Key eq_bound       = bin_lo;
                    bool done_eq       = (eq_n <= rem_k);
                    if (!done_eq) {
#pragma unroll 1
                        while (lo32 < hi32) {
                            unsigned range = hi32 - lo32;
                            int msb        = 31 - __clz(range);
                            int shift      = (msb >= 8) ? (msb - 7) : 0;
                            hist.bins[tid] = 0;
                            __syncthreads();
                            for (int i = tid; i < eq_n; i += threads) {
                                unsigned s = eq_u32[i * 2 + 1];
                                if (s >= lo32 && s <= hi32)
                                    atomicAdd(hist.bins + ((s - lo32) >> shift), 1);
                            }
                            __syncthreads();
                            hist.locate(rem_k);
                            int d         = hist.digit;
                            int hits      = hist.hits;
                            int need      = hist.need;
                            lo32          = lo32 + (unsigned(d) << shift);
                            unsigned w_m1 = (1u << shift) - 1u;
                            unsigned cand = lo32 + w_m1;
                            hi32          = (cand >= lo32 && cand < hi32) ? cand : hi32;
                            rem_k         = need;
                            bool exact    = (hits == need);
                            __syncthreads();
                            if (exact) {
                                eq_bound = Key(lo32) << 32;
                                done_eq  = true;
                                break;
                            }
                        }
                        if (!done_eq) {
                            bool vc  = false;
                            eq_bound = fast_threshold_32<256>(smem.top_keys, eq_n, need_rem, 0,
                                                              hist, vc);
                        }
                    }
                    __syncthreads();
                    for (int base = 0; base < eq_n; base += threads) {
                        int i           = base + tid;
                        Key v           = i < eq_n ? smem.top_keys[i] : 0;
                        bool keep       = v && v >= eq_bound;
                        unsigned ballot = __ballot_sync(0xffffffffu, keep);
                        if (ballot) {
                            int off = lane ? 0 : atomicAdd(&gt_cnt, __popc(ballot));
                            off     = __shfl_sync(0xffffffffu, off, 0);
                            int dst = off + __popc(ballot & ((1u << lane) - 1));
                            if (keep && dst < 512) final_keys[dst] = v;
                        }
                    }
                    __syncthreads();
                }
                int n_live = min(gt_cnt, out.k);
                if (!n_live) {
                    clear_selection_n<256>(out);
                    return;
                }
                if (out.keys) {
                    tiny_sort_u64_desc<256>(final_keys, n_live);
                    for (int i = tid; i < out.k; i += threads)
                        out.keys[i] = i < n_live ? final_keys[i] : 0;
                    __syncthreads();
                }
                fast_publish_ids_512<256>(final_keys, n_live, out.k, out);
                return;
            }
            int pairs = total >> 1;
            for (int i = tid; i < pairs; i += threads) {
                ulonglong2 p             = load_l2_u128(qsrc + i * 2);
                smem.top_keys[i * 2]     = p.x;
                smem.top_keys[i * 2 + 1] = p.y;
            }
            if ((total & 1) && !tid) smem.top_keys[total - 1] = load_l2_u64(qsrc + total - 1);
            if (!tid) top_size = total;
            __syncthreads();
        }
    } else {
        // Adversarial Fallback (total_ge > work_cap, e.g. all ties): cap active CTAs to kMaxReduceSlots!
        const int adv_cnt = min(r_cnt, is_blk ? kMaxReduceBlocks : kMaxReduceSlots);
        if (r_idx >= adv_cnt) return;
        r_cnt    = adv_cnt;
        int s_lo = (fan * r_idx) / r_cnt;
        int s_hi = (fan * (r_idx + 1)) / r_cnt;
        int n_s  = s_hi - s_lo;
        if (tid < n_s) sm_cnts[tid] = load_l2_i32(layout.scnt_ptr(q, kind, a.splits) + s_lo + tid);
        if (!tid) top_size = 0;
        __syncthreads();

        Key local_ct = bin_lo;
#pragma unroll 1
        for (int k = 0; k < n_s; ++k) {
            int cnt = sm_cnts[k];
            if (cnt <= 0) continue;
            const Key* sp = split_ptr(s_lo + k);
            int pairs     = cnt >> 1;
#pragma unroll 1
            for (int base_i = 0; base_i < cnt; base_i += threads * 2) {
                if (top_size > work_cap - threads * 2) {
                    bool vc = false;
                    Key bnd = fast_prune_smem_n<256>(smem.top_keys, top_size, out.k, s2_cap, hist,
                                                     vc);
                    if (vc && bnd > local_ct) local_ct = bnd;
                }
                __syncthreads();
                int i  = base_i + tid * 2;
                Key v0 = 0, v1 = 0;
                if (tid + (base_i >> 1) < pairs) {
                    ulonglong2 p = load_l2_u128(sp + i);
                    v0           = p.x;
                    v1           = p.y;
                } else if (i < cnt) {
                    v0 = load_l2_u64(sp + i);
                }
                add(smem.top_keys, &top_size, v0, v0 && v0 >= local_ct);
                add(smem.top_keys, &top_size, v1, v1 && v1 >= local_ct);
                __syncthreads();
            }
        }
        if (r_cnt > 1) {
            Key emit_cut = local_ct;
            if (top_size > s2_cap) {
                bool vc = false;
                Key bnd = fast_threshold_32<256>(smem.top_keys, top_size, out.k, s2_cap, hist, vc);
                if (bnd > emit_cut) emit_cut = bnd;
                if (vc && !tid) atomic_max_key(&ctrl->cut, bnd);
                __syncthreads();
            }
            Key gcut = load_l2_u64(&ctrl->cut);
            if (gcut > emit_cut) emit_cut = gcut;
            emit_filtered_retained<256>(smem.top_keys, top_size, emit_cut,
                                        layout.s2buf_ptr(q, kind, r_idx),
                                        layout.s2cnt_ptr(q, kind) + r_idx);
            __syncthreads();
            if (!tid) {
                __threadfence();
                unsigned done = atomicAdd(&ctrl->arrived, 1u) + 1u;
                is_last_cta   = (done == unsigned(r_cnt));
            }
            __syncthreads();
            if (!is_last_cta) return;

            if (tid < r_cnt) sm_cnts[tid] = load_l2_i32(layout.s2cnt_ptr(q, kind) + tid);
            if (!tid) top_size = 0;
            __syncthreads();
            Key p2_cut = bin_lo;
#pragma unroll 1
            for (int ri = 0; ri < r_cnt; ++ri) {
                int cnt = sm_cnts[ri];
                if (cnt <= 0) continue;
                const Key* sp = layout.s2buf_ptr(q, kind, ri);
                int pairs     = cnt >> 1;
#pragma unroll 1
                for (int base_i = 0; base_i < cnt; base_i += threads * 2) {
                    if (top_size > work_cap - threads * 2) {
                        bool vc = false;
                        Key bnd = fast_prune_smem_n<256>(smem.top_keys, top_size, out.k, s2_cap,
                                                         hist, vc);
                        if (vc && bnd > p2_cut) p2_cut = bnd;
                    }
                    __syncthreads();
                    int i  = base_i + tid * 2;
                    Key v0 = 0, v1 = 0;
                    if (tid + (base_i >> 1) < pairs) {
                        ulonglong2 p = load_l2_u128(sp + i);
                        v0           = p.x;
                        v1           = p.y;
                    } else if (i < cnt) {
                        v0 = load_l2_u64(sp + i);
                    }
                    add(smem.top_keys, &top_size, v0, v0 && v0 >= p2_cut);
                    add(smem.top_keys, &top_size, v1, v1 && v1 >= p2_cut);
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (HasBlocks) {
        if (is_blk) {
            fast_finish_blocks(smem.top_keys, top_size, hist, out);
            return;
        }
    }
    finish_slots_in_smem<256>(smem.top_keys, top_size, smem.top_keys + (kSmemKeys - 512), hist,
                              out);
}

// ============================================================================
// High-RF% Prefill MMA Indexer (16 warps = 512 thr = 4 warps/subcore, KM=2):
//   - FP8  (BQ=16, BK=128): 1Q x 2K x 4H (KSub=4, ~100 regs, 0 spills, 209 TF ceiling)
//   - MX32 (BQ=32, BK=192): 2Q x 2K x 2H (KSub=6, RegSB+RegW unrolled, ~116 regs, 401 TF ceiling)
//   - MX16 (BQ=16, BK=192): 1Q x 2K x 4H (KSub=6, RegSB+RegW unrolled, ~74 regs, 376 TF ceiling)
//   - Zero q_coeff/q_scales SMEM, zero runtime get_sb branches, SMEM double-buffered PT prefetch
//   - 16-warp-parallel slot finish & compact, 8-warp-parallel L20 block finish (zero __syncthreads)
// ============================================================================

constexpr int kPfThreads = 512;

template <int N>
__device__ __forceinline__ void enumerate_n(Selection out, int n) {
    if (!threadIdx.x) *out.count = n;
    for (int i = threadIdx.x; i < out.k; i += N) out.ids[i] = i < n ? i : -1;
}

__device__ __forceinline__ float unpack_score_cut(Key cut) {
    if (cut == 0) return -CUDART_INF_F;
    unsigned o = unsigned(cut >> 32);
    unsigned b = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(b);
}

__device__ __forceinline__ unsigned lanemask_lt_u32() {
    unsigned m;
    asm("mov.u32 %0, %%lanemask_lt;" : "=r"(m));
    return m;
}

struct PrefillLayout {
    unsigned* pool_mask; // 4 words (supports up to 128 concurrent pool CTAs)
    Key* pool_slot_buf;
    Key* pool_blk_buf;

    ReduceCtrl* ctrl;
    int* hist10;
    int* split_cnt;
    int* s2_cnt;
    Key* s2_buf;
    Key* tail_slot_buf;
    Key* tail_blk_buf;

    int bq;
    int pool_ctas;
    int full_qt;
    int tail_qt;
    int tail_sp;
    int max_r;
    int kinds;
    size_t full_scap;
    size_t full_bcap;
    size_t tail_scap;
    size_t tail_bcap;
    size_t s2_q_stride;

    __host__ __device__ static size_t s2_slot_total(int max_r_) {
        if (max_r_ <= 1) return 0;
        size_t a = size_t(max_r_) * kS2SlotCap;
        return a > 3584 ? a : 3584;
    }

    __host__ __device__ static size_t s2_blk_total(int max_r_) {
        if (max_r_ <= 1) return 0;
        size_t a = size_t(max_r_) * kS2BlockCap;
        return a > 4096 ? a : 4096;
    }

    __host__ __device__ static size_t s2_keys_per_q(bool has_blocks, int max_r_) {
        if (max_r_ <= 1) return 0;
        return s2_slot_total(max_r_) + (has_blocks ? s2_blk_total(max_r_) : 0);
    }

    __host__ __device__ static size_t total_keys(int bq_, int pool_ctas_, int tail_qt_, int tail_sp_,
                                                 bool has_blocks, int max_r_, size_t full_scap_,
                                                 size_t full_bcap_, size_t tail_scap_,
                                                 size_t tail_bcap_) {
        size_t tot    = 0;
        size_t pool_q = size_t(pool_ctas_) * size_t(bq_);
        if (pool_q > 0) {
            tot += 32 + pool_q * (full_scap_ + (has_blocks ? full_bcap_ : 0));
        }
        size_t tail_q = size_t(tail_qt_) * size_t(bq_);
        if (tail_q > 0) {
            int kinds      = has_blocks ? 2 : 1;
            size_t ctrl_k  = (tail_q * kinds * (sizeof(ReduceCtrl) / sizeof(Key)) + 31) & ~size_t(31);
            size_t hist_k  = tail_q * kinds * (kHist10Bins / 2);
            size_t scnt_k  = ((tail_q * kinds * tail_sp_ + 1) / 2 + 31) & ~size_t(31);
            size_t s2cnt_k = (max_r_ > 1) ? (((tail_q * kinds * max_r_ + 1) / 2 + 31) & ~size_t(31)) : 0;
            size_t s2buf_k = tail_q * s2_keys_per_q(has_blocks, max_r_);
            size_t buf_k   = tail_q * tail_sp_ * (tail_scap_ + (has_blocks ? tail_bcap_ : 0));
            tot += ctrl_k + hist_k + scnt_k + s2cnt_k + s2buf_k + buf_k;
        }
        return tot;
    }

    __host__ __device__ static PrefillLayout make(Key* base, int bq_, int pool_ctas_, int full_qt_,
                                                  int tail_qt_, int tail_sp_, bool has_blocks,
                                                  int max_r_, size_t full_scap_, size_t full_bcap_,
                                                  size_t tail_scap_, size_t tail_bcap_) {
        PrefillLayout l{};
        l.bq          = bq_;
        l.pool_ctas   = pool_ctas_;
        l.full_qt     = full_qt_;
        l.tail_qt     = tail_qt_;
        l.tail_sp     = tail_sp_;
        l.max_r       = max_r_;
        l.kinds       = has_blocks ? 2 : 1;
        l.full_scap   = full_scap_;
        l.full_bcap   = has_blocks ? full_bcap_ : 0;
        l.tail_scap   = tail_scap_;
        l.tail_bcap   = has_blocks ? tail_bcap_ : 0;
        l.s2_q_stride = s2_keys_per_q(has_blocks, max_r_);
        size_t off    = 0;

        size_t pool_q = size_t(pool_ctas_) * size_t(bq_);
        if (pool_q > 0) {
            l.pool_mask = reinterpret_cast<unsigned*>(base + off);
            off += 32;
            l.pool_slot_buf = base + off;
            off += pool_q * full_scap_;
            l.pool_blk_buf = has_blocks ? (base + off) : nullptr;
            off += has_blocks ? (pool_q * full_bcap_) : 0;
        }
        size_t tail_q = size_t(tail_qt_) * size_t(bq_);
        if (tail_q > 0) {
            size_t ctrl_k  = (tail_q * l.kinds * (sizeof(ReduceCtrl) / sizeof(Key)) + 31) & ~size_t(31);
            size_t hist_k  = tail_q * l.kinds * (kHist10Bins / 2);
            size_t scnt_k  = ((tail_q * l.kinds * tail_sp_ + 1) / 2 + 31) & ~size_t(31);
            size_t s2cnt_k = (max_r_ > 1) ? (((tail_q * l.kinds * max_r_ + 1) / 2 + 31) & ~size_t(31)) : 0;
            size_t s2buf_k = tail_q * l.s2_q_stride;
            l.ctrl         = reinterpret_cast<ReduceCtrl*>(base + off);
            off += ctrl_k;
            l.hist10 = reinterpret_cast<int*>(base + off);
            off += hist_k;
            l.split_cnt = reinterpret_cast<int*>(base + off);
            off += scnt_k;
            l.s2_cnt = (max_r_ > 1) ? reinterpret_cast<int*>(base + off) : nullptr;
            off += s2cnt_k;
            l.s2_buf = (max_r_ > 1) ? (base + off) : nullptr;
            off += s2buf_k;
            l.tail_slot_buf = base + off;
            off += tail_q * tail_sp_ * tail_scap_;
            l.tail_blk_buf = has_blocks ? (base + off) : nullptr;
        }
        return l;
    }

    __device__ Key* pool_sbuf(int slot, int qi) const {
        return pool_slot_buf + (size_t(slot) * size_t(bq) + qi) * full_scap;
    }
    __device__ Key* pool_bbuf(int slot, int qi) const {
        return pool_blk_buf + (size_t(slot) * size_t(bq) + qi) * full_bcap;
    }

    __device__ ReduceCtrl* ctrl_ptr(int tq, int kind) const {
        return ctrl + size_t(tq) * kinds + kind;
    }
    __device__ int* hist10_ptr(int tq, int kind) const {
        return hist10 + (size_t(tq) * kinds + kind) * kHist10Bins;
    }
    __device__ int* scnt_ptr(int tq, int kind) const {
        return split_cnt + (size_t(tq) * kinds + kind) * tail_sp;
    }
    __device__ int* s2cnt_ptr(int tq, int kind) const {
        return s2_cnt + (size_t(tq) * kinds + kind) * max_r;
    }
    __device__ Key* s2buf_ptr(int tq, int kind, int r_idx) const {
        Key* qbase = s2_buf + size_t(tq) * s2_q_stride;
        return kind == 0 ? (qbase + size_t(r_idx) * kS2SlotCap)
                         : (qbase + s2_slot_total(max_r) + size_t(r_idx) * kS2BlockCap);
    }
    __device__ Key* tail_sbuf(int tq, int split) const {
        return tail_slot_buf + (size_t(tq) * tail_sp + split) * tail_scap;
    }
    __device__ Key* tail_bbuf(int tq, int split) const {
        return tail_blk_buf + (size_t(tq) * tail_sp + split) * tail_bcap;
    }
};

struct PrefillPlan {
    int bq;
    int pool_ctas;
    int n_qtiles;
    int per_seq;
    int full_qt;
    int tail_qt;
    int tail_sp;
    int max_r;
    size_t full_scap;
    size_t full_bcap;
    size_t tail_scap;
    size_t tail_bcap;
};

__device__ __forceinline__ int prefill_fanout(int max_n, int max_splits) {
    if (max_splits <= 1 || max_n <= 48) return 1;
    return min(max_splits, max(1, (max_n + 23) / 24));
}

template <Format F, bool Source>
__global__ void prefill_qinit_kernel(Index a, PrefillPlan pl) {
    int q    = blockIdx.x >> 2;
    int sub  = blockIdx.x & 3;
    int head = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    auto layout = PrefillLayout::make(a.partial, pl.bq, pl.pool_ctas, pl.full_qt, pl.tail_qt,
                                      pl.tail_sp, Source, pl.max_r, pl.full_scap, pl.full_bcap,
                                      pl.tail_scap, pl.tail_bcap);
    if (pl.pool_ctas > 0 && blockIdx.x == 0 && threadIdx.x < 4) {
        int bit_lo = int(threadIdx.x) * 32;
        int rem    = pl.pool_ctas - bit_lo;
        unsigned m = (rem <= 0) ? 0u : ((rem >= 32) ? 0xffffffffu : ((1u << rem) - 1u));
        layout.pool_mask[threadIdx.x] = m;
    }
    if (pl.tail_qt > 0) {
        int seq    = a.b.cu ? 0 : (q / a.b.t);
        int t_in_s = a.b.cu ? q : (q % a.b.t);
        int bq_sh  = (pl.bq == 32) ? 5 : 4;
        int qt     = a.b.cu ? (q >> bq_sh) : (seq * pl.per_seq + (t_in_s >> bq_sh));
        if (qt >= pl.full_qt) {
            int tq = (qt - pl.full_qt) * pl.bq + (t_in_s & (pl.bq - 1));
            if (sub == 0 && !threadIdx.x) {
                auto* c0     = layout.ctrl_ptr(tq, 0);
                c0->cut      = 0;
                c0->arrived  = 0;
                c0->surv_cnt = 0;
                if constexpr (Source) {
                    auto* c1     = layout.ctrl_ptr(tq, 1);
                    c1->cut      = 0;
                    c1->arrived  = 0;
                    c1->surv_cnt = 0;
                }
            }
            if (threadIdx.x < 64) {
                int v = sub * 64 + threadIdx.x;
                reinterpret_cast<uint4*>(layout.hist10_ptr(tq, 0))[v] = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (Source) {
                    reinterpret_cast<uint4*>(layout.hist10_ptr(tq, 1))[v] =
                        make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
    }
    if (!a.b.valid || q % a.b.t < a.b.valid[q / a.b.t]) {
        auto input = a.q.raw + size_t(head) * 128 + lane * 4;
        struct alignas(8) Four {
            BF x[4];
        };
        auto v = common::load_vec<Four>(input);
        float x[4], amax = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            x[i] = float(v.x[i]);
            amax = fmaxf(amax, fabsf(x[i]));
        }
        float scale = a.q.scale;
        if constexpr (F == mx) {
            int e     = mx_exponent(common::warp_max<8>(amax));
            auto* dst = a.q.codes + size_t(head) * 64;
            reinterpret_cast<unsigned short*>(dst)[lane] =
                fp4_four(x, __uint_as_float(unsigned(254 - e) << 23));
            if (!(lane & 7)) a.q.codes[size_t(a.b.n) * 32 * 64 + head * 4 + (lane >> 3)] = e;
        } else {
            auto s      = common::fp8_ue8m0_scale(fmaxf(common::warp_max(amax), 1e-4f));
            unsigned lo = common::fp8_quant_code2(x[0], x[1], s.inverse_scale);
            unsigned hi = common::fp8_quant_code2(x[2], x[3], s.inverse_scale);
            reinterpret_cast<unsigned*>(a.q.codes)[size_t(head) * 32 + lane] = lo | (hi << 16);
            scale *= common::ue8m0_to_float(s.scale);
        }
        if (!lane) {
            auto w          = a.q.fp32 ? static_cast<const float*>(a.q.weights)[head]
                                       : float(static_cast<const BF*>(a.q.weights)[head]);
            a.q.coeff[head] = w * scale;
        }
    }
    __syncthreads();
    if (!threadIdx.x) pdl::trigger_dependents();
}

// Compact SMEM layout (0 B static SMEM, <= 101,376 B dynamic SMEM across all 3 variants!).
// MXFP4 q_scales and ALL q_coeff live in warp registers (0 B SMEM, 0 LDS in MMA loop!).
// Metadata sits at the END (offset >= 81,920 B) so 16-warp slot finish (80 KB), 8-warp block
// finish (68 KB), 4-warp block+keys finish (66 KB), and 16-warp tail hist10 (64 KB) never overlap!
struct PfCfg {
    int qt;
    int split;
    int pool_slot;
    int q_cnt;
    int base_q;
    int seq;
    int row;
    int lo;
    int hi;
    int max_vis;
    int s_thr;
    int b_thr;
    int chk_mask;
    int is_tail;
    unsigned dense_mask;
};

template <Format F, bool Source, int BQ>
struct alignas(16) PrefillBuf {
    static constexpr int Bytes      = Tile<F>::bytes;
    static constexpr int ScaleBytes = (F == mx) ? 4 : 1;
    static constexpr int Stages     = (F == mx) ? 3 : 2;
    static constexpr int KSub       = (F == mx) ? 12 : 8;
    static constexpr int BK         = KSub * 32; // 384 for mx, 256 for fp8
    static constexpr int Blks       = BK / 8;    // 48 for mx, 32 for fp8

    alignas(16) Byte k_codes[Stages][BK][Bytes];
    alignas(16) Byte k_scales[Stages][BK * ScaleBytes];
    alignas(16) float w_smem[F == mx ? BQ : 1][F == mx ? 32 : 1];
    alignas(16) unsigned sb_smem[F == mx ? BQ : 1][F == mx ? 32 : 1];
    alignas(16) Byte epilogue_pad[(is_fp8_code(F)) ? (16 * 1024) : 1];
    // Tail metadata (strictly above 81,920 B -> never clobbered by 16-warp epilogue finish!)
    alignas(16) PfCfg cfg;
    alignas(16) Key* sbuf_ptr[BQ];
    alignas(16) Key* bbuf_ptr[Source ? BQ : 1];
    alignas(16) int vis_q[BQ];
    alignas(16) Key cut_sk[BQ];
    alignas(16) Key cut_bk[Source ? BQ : 1];
    alignas(16) int cnt_s_all[BQ];
    alignas(16) int cnt_b_all[Source ? BQ : 1];
    alignas(16) float cut_sf_all[BQ];
    alignas(16) float cut_bf_all[Source ? BQ : 1];
};

__device__ __forceinline__ void cp_async_cg_l2_128b(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                 :
                 : "r"(common::smem_addr(smem_dst)), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_cg_l2_128b_zfill(void* smem_dst, const void* gmem_src,
                                                          int src_bytes) {
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :
                 : "r"(common::smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
}

struct CompactRes {
    Key bnd;
    int cnt;
};

// 1-warp (32-lane) parallel in-place compaction over warp-private L1-cached buf!
// Uses normal cached LDG.128 / STG.64 (no .strong.gpu L1 bypass) so multi-pass stays in L1!
template <int NBins, int ChunkW = 4>
__device__ __forceinline__ CompactRes compact_warp_impl(Key* buf, int n_old, int k, int cap_target,
                                                        int* wbins, Key gcut) {
    const int lane      = threadIdx.x & 31;
    constexpr int BPL   = NBins / 32;
    constexpr int Shift = (NBins == 512) ? 1 : ((NBins == 256) ? 2 : 3);
    constexpr int RBits = (NBins == 512) ? 9 : ((NBins == 256) ? 8 : 7);

#pragma unroll
    for (int j = 0; j < BPL; ++j) wbins[lane + j * 32] = 0;
    __syncwarp();

    const int pairs = n_old >> 1;
#pragma unroll 1
    for (int i = lane; i < pairs; i += 32) {
        ulonglong2 p = *reinterpret_cast<const ulonglong2*>(buf + i * 2);
        if (p.x) atomicAdd(wbins + (map_blk_bin10(unsigned(p.x >> 32)) >> Shift), 1);
        if (p.y) atomicAdd(wbins + (map_blk_bin10(unsigned(p.y >> 32)) >> Shift), 1);
    }
    if ((n_old & 1) && lane == 0) {
        Key v = buf[n_old - 1];
        if (v) atomicAdd(wbins + (map_blk_bin10(unsigned(v >> 32)) >> Shift), 1);
    }
    __syncwarp();

    auto warp_locate = [&](int target_k, int& out_d, int& out_need, int& out_cnt, int& out_tot) {
        int c[BPL], gsum = 0;
#pragma unroll
        for (int j = 0; j < BPL; ++j) {
            c[j] = wbins[NBins - 1 - (lane * BPL + j)];
            gsum += c[j];
        }
        __syncwarp();
        int sum = gsum;
#pragma unroll
        for (int st = 1; st <= 16; st <<= 1) {
            int p = __shfl_up_sync(0xffffffffu, sum, st);
            if (lane >= st) sum += p;
        }
        out_tot    = __shfl_sync(0xffffffffu, sum, 31);
        int before = sum - gsum;
        int hd = -1, hneed = target_k, hcnt = 0;
        if (sum >= target_k && before < target_k) {
            int acc = before;
#pragma unroll
            for (int j = 0; j < BPL; ++j) {
                if (acc + c[j] >= target_k) {
                    hd    = NBins - 1 - (lane * BPL + j);
                    hneed = target_k - acc;
                    hcnt  = c[j];
                    break;
                }
                acc += c[j];
            }
        }
        unsigned hm = __ballot_sync(0xffffffffu, hd >= 0);
        if (hm) {
            int src  = __ffs(int(hm)) - 1;
            out_d    = __shfl_sync(0xffffffffu, hd, src);
            out_need = __shfl_sync(0xffffffffu, hneed, src);
            out_cnt  = __shfl_sync(0xffffffffu, hcnt, src);
        } else {
            out_d    = -1;
            out_need = target_k;
            out_cnt  = 0;
        }
    };

    int d, rem_k, d_cnt, total_nz;
    warp_locate(k, d, rem_k, d_cnt, total_nz);

    Key valid_bnd = 0;
    Key bound     = gcut;
    if (total_nz >= k && d >= 0) {
        unsigned lo32 = bin10_lower_u32(unsigned(d) << Shift);
        if (k - rem_k + d_cnt <= cap_target) {
            valid_bnd = Key(lo32) << 32;
        } else {
            unsigned hi32 = (d + 1 < NBins)
                                ? (bin10_lower_u32(unsigned(d + 1) << Shift) - 1u)
                                : 0xffffffffu;
            bool score_done = false;
#pragma unroll 1
            while (lo32 < hi32) {
                unsigned range = hi32 - lo32;
                int msb        = 31 - __clz(range);
                int sh         = (msb >= RBits) ? (msb - (RBits - 1)) : 0;
#pragma unroll
                for (int j = 0; j < BPL; ++j) wbins[lane + j * 32] = 0;
                __syncwarp();
#pragma unroll 1
                for (int i = lane; i < pairs; i += 32) {
                    ulonglong2 p = *reinterpret_cast<const ulonglong2*>(buf + i * 2);
                    if (p.x) {
                        unsigned sx = unsigned(p.x >> 32);
                        if (sx >= lo32 && sx <= hi32) atomicAdd(wbins + ((sx - lo32) >> sh), 1);
                    }
                    if (p.y) {
                        unsigned sy = unsigned(p.y >> 32);
                        if (sy >= lo32 && sy <= hi32) atomicAdd(wbins + ((sy - lo32) >> sh), 1);
                    }
                }
                if ((n_old & 1) && lane == 0) {
                    Key v = buf[n_old - 1];
                    if (v) {
                        unsigned sv = unsigned(v >> 32);
                        if (sv >= lo32 && sv <= hi32) atomicAdd(wbins + ((sv - lo32) >> sh), 1);
                    }
                }
                __syncwarp();
                int bd, bn, bh, btot;
                warp_locate(rem_k, bd, bn, bh, btot);
                if (bd < 0) break;
                rem_k         = bn;
                unsigned nlo  = lo32 + (unsigned(bd) << sh);
                unsigned wm1  = (1u << sh) - 1u;
                unsigned cand = nlo + wm1;
                hi32          = (cand >= nlo && cand < hi32) ? cand : hi32;
                lo32          = nlo;
                if (bh == rem_k || (k - rem_k + bh) <= cap_target) {
                    valid_bnd  = Key(lo32) << 32;
                    score_done = true;
                    break;
                }
            }
            if (!score_done) {
                unsigned tlo = 0u, thi = 0xffffffffu;
#pragma unroll 1
                while (tlo < thi) {
                    unsigned range = thi - tlo;
                    int msb        = 31 - __clz(range);
                    int sh         = (msb >= RBits) ? (msb - (RBits - 1)) : 0;
#pragma unroll
                    for (int j = 0; j < BPL; ++j) wbins[lane + j * 32] = 0;
                    __syncwarp();
#pragma unroll 1
                    for (int i = lane; i < pairs; i += 32) {
                        ulonglong2 p = *reinterpret_cast<const ulonglong2*>(buf + i * 2);
                        if (p.x && unsigned(p.x >> 32) == lo32) {
                            unsigned lx = unsigned(p.x);
                            if (lx >= tlo && lx <= thi) atomicAdd(wbins + ((lx - tlo) >> sh), 1);
                        }
                        if (p.y && unsigned(p.y >> 32) == lo32) {
                            unsigned ly = unsigned(p.y);
                            if (ly >= tlo && ly <= thi) atomicAdd(wbins + ((ly - tlo) >> sh), 1);
                        }
                    }
                    if ((n_old & 1) && lane == 0) {
                        Key v = buf[n_old - 1];
                        if (v && unsigned(v >> 32) == lo32) {
                            unsigned lv = unsigned(v);
                            if (lv >= tlo && lv <= thi) atomicAdd(wbins + ((lv - tlo) >> sh), 1);
                        }
                    }
                    __syncwarp();
                    int bd, bn, bh, btot;
                    warp_locate(rem_k, bd, bn, bh, btot);
                    if (bd < 0) break;
                    rem_k         = bn;
                    unsigned nlo  = tlo + (unsigned(bd) << sh);
                    unsigned wm1  = (1u << sh) - 1u;
                    unsigned cand = nlo + wm1;
                    thi           = (cand >= nlo && cand < thi) ? cand : thi;
                    tlo           = nlo;
                    if (bh == rem_k || (k - rem_k + bh) <= cap_target) break;
                }
                valid_bnd = (Key(lo32) << 32) | Key(tlo);
            }
        }
    }
    if (valid_bnd > bound) bound = valid_bnd;

    const unsigned lm    = lanemask_lt_u32();
    int out_cnt          = 0;
    constexpr int kChunk = 32 * ChunkW;
#pragma unroll 1
    for (int base = 0; base < n_old; base += kChunk) {
        Key vals[ChunkW];
#pragma unroll
        for (int j = 0; j < ChunkW / 2; ++j) {
            int i = base + (j * 32 + lane) * 2;
            if (i + 1 < n_old) {
                ulonglong2 p    = *reinterpret_cast<const ulonglong2*>(buf + i);
                vals[j * 2]     = p.x;
                vals[j * 2 + 1] = p.y;
            } else {
                vals[j * 2]     = (i < n_old) ? buf[i] : 0;
                vals[j * 2 + 1] = 0;
            }
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < ChunkW; ++j) {
            Key v           = vals[j];
            bool keep       = v && v >= bound;
            unsigned ballot = __ballot_sync(0xffffffffu, keep);
            if (ballot) {
                int off = out_cnt;
                out_cnt += __popc(ballot);
                if (keep) buf[off + __popc(ballot & lm)] = v;
            }
        }
        __syncwarp();
    }
    return {valid_bnd, out_cnt};
}

template <int NBins>
__device__ __noinline__ CompactRes compact_warp_noinline(Key* buf, int n_old, int k, int cap_target,
                                                         int* wbins, Key gcut) {
    return compact_warp_impl<NBins>(buf, n_old, k, cap_target, wbins, gcut);
}

// Warp-parallel tail histogram emit (L1-cached src read, 8 warps in parallel!)
__device__ __noinline__ void prefill_tail_hist_warp_noinline(const Key* src, int cnt, int* my_h10,
                                                             int* g_hist, int* scnt_dst) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        reinterpret_cast<uint4*>(my_h10)[j * 32 + lane] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
    const int pairs = cnt >> 1;
#pragma unroll 1
    for (int i = lane; i < pairs; i += 32) {
        ulonglong2 p = *reinterpret_cast<const ulonglong2*>(src + i * 2);
        if (p.x) atomicAdd(my_h10 + map_blk_bin10(unsigned(p.x >> 32)), 1);
        if (p.y) atomicAdd(my_h10 + map_blk_bin10(unsigned(p.y >> 32)), 1);
    }
    if ((cnt & 1) && lane == 0) {
        Key v = src[cnt - 1];
        if (v) atomicAdd(my_h10 + map_blk_bin10(unsigned(v >> 32)), 1);
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int base = (j * 32 + lane) * 4;
        const uint4 c  = reinterpret_cast<const uint4*>(my_h10)[j * 32 + lane];
        if (c.x) atomicAdd(g_hist + base + 0, static_cast<int>(c.x));
        if (c.y) atomicAdd(g_hist + base + 1, static_cast<int>(c.y));
        if (c.z) atomicAdd(g_hist + base + 2, static_cast<int>(c.z));
        if (c.w) atomicAdd(g_hist + base + 3, static_cast<int>(c.w));
    }
    __syncwarp();
    if (lane == 0) store_retained_u32(scnt_dst, cnt, common::l2_retained_policy());
}

// 1-warp (32-lane) bitonic sort on N elements in SMEM (ZERO __syncthreads(), warp-parallel!)
template <typename T, bool Desc, int N>
__device__ __forceinline__ void warp_bitonic_sort(T* s) {
    const int lane       = threadIdx.x & 31;
    constexpr int kPairs = N / 64;
#pragma unroll 1
    for (int size = 2; size <= N; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride >= 1; stride >>= 1) {
            __syncwarp();
#pragma unroll
            for (int k = 0; k < kPairs; ++k) {
                int idx  = k * 32 + lane;
                int pos  = 2 * idx - (idx & (stride - 1));
                T a      = s[pos];
                T b      = s[pos + stride];
                bool dir = ((pos & size) == 0);
                bool swp = Desc ? (dir ? (a < b) : (a > b)) : (dir ? (a > b) : (a < b));
                if (swp) {
                    s[pos]          = b;
                    s[pos + stride] = a;
                }
            }
        }
    }
    __syncwarp();
}

// 16-warp-parallel full-CTA slot finish (ZERO __syncthreads(), reads L1-hot buf directly!).
// Each warp uses 512 Key (4 KB) + 256 int wbins (1 KB) = 5 KB/warp -> 80 KB total <= 81.9 KB!
__device__ __noinline__ void prefill_finish_slots_warp_noinline(Key* buf, int cnt, Key gcut,
                                                                Key* w_keys, int* wbins,
                                                                Selection out) {
    const int lane = threadIdx.x & 31;
    if (cnt > out.k || (cnt > 0 && gcut != 0)) {
        CompactRes res = compact_warp_noinline<256>(buf, cnt, out.k, out.k, wbins, gcut);
        cnt            = res.cnt;
    }
    int n_live = min(cnt, out.k);
    if (n_live <= 0) {
        if (lane == 0) *out.count = 0;
        for (int i = lane; i < out.k; i += 32) {
            out.ids[i] = -1;
            if (out.keys) out.keys[i] = 0;
        }
        return;
    }
    for (int i = lane; i < 512; i += 32) {
        Key v     = (i < n_live) ? buf[i] : 0;
        w_keys[i] = v;
    }
    __syncwarp();
    if (out.keys) {
        warp_bitonic_sort<Key, true, 512>(w_keys);
        for (int i = lane; i < out.k; i += 32) out.keys[i] = w_keys[i];
        __syncwarp();
    }
    int* w_ids = reinterpret_cast<int*>(w_keys);
    // Extract all 16 IDs per lane into registers BEFORE overwriting w_keys in-place!
    int ids_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        int i      = j * 32 + lane;
        Key v      = w_keys[i];
        ids_reg[j] = v ? int(~unsigned(v)) : 0x7fffffff;
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 16; ++j) w_ids[j * 32 + lane] = ids_reg[j];
    __syncwarp();
    warp_bitonic_sort<int, false, 512>(w_ids);
    if (lane == 0) *out.count = n_live;
    for (int i = lane; i < out.k; i += 32) {
        int id     = w_ids[i];
        out.ids[i] = (id == 0x7fffffff) ? -1 : id;
    }
}

// 2-warp (64-thread, ALL 16 warps active = 8 queries in parallel!) full-CTA L20 block finish (!out.keys):
// Uses hardware named barriers 1..8 (bar.sync (pair_id+1), 64) -> 2x faster 2048-ID bitonic sort!
__device__ __noinline__ void prefill_finish_blocks_ids_2w_noinline(Key* buf, int cnt, Key gcut,
                                                                   int* w_ids, int* wbins,
                                                                   int pair_id, Selection out) {
    const int ltid = threadIdx.x & 63;
    const int bar  = pair_id + 1;
    auto sync64    = [&]() { asm volatile("bar.sync %0, 64;" ::"r"(bar) : "memory"); };

    if (ltid < 32) {
        if (cnt > out.k || (cnt > 0 && gcut != 0)) {
            CompactRes res = compact_warp_noinline<128>(buf, cnt, out.k, out.k, wbins, gcut);
            cnt            = res.cnt;
        }
        if (ltid == 0) wbins[0] = min(cnt, out.k);
    }
    sync64();
    const int n_live = wbins[0];
    if (n_live <= 0) {
        if (ltid == 0) *out.count = 0;
        for (int i = ltid; i < out.k; i += 64) out.ids[i] = -1;
        sync64();
        return;
    }
    for (int i = ltid; i < 2048; i += 64) {
        Key v    = (i < n_live) ? buf[i] : 0;
        w_ids[i] = v ? int(~unsigned(v)) : 0x7fffffff;
    }
    sync64();
#pragma unroll 1
    for (int size = 2; size <= 2048; size <<= 1) {
#pragma unroll 1
        for (int stride = size >> 1; stride >= 1; stride >>= 1) {
            sync64();
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                int idx  = k * 64 + ltid;
                int pos  = 2 * idx - (idx & (stride - 1));
                int a    = w_ids[pos];
                int b    = w_ids[pos + stride];
                bool dir = ((pos & size) == 0);
                if (dir ? (a > b) : (a < b)) {
                    w_ids[pos]          = b;
                    w_ids[pos + stride] = a;
                }
            }
        }
    }
    sync64();
    if (ltid == 0) *out.count = n_live;
    for (int i = ltid; i < out.k; i += 64) {
        int id     = w_ids[i];
        out.ids[i] = (id == 0x7fffffff) ? -1 : id;
    }
    sync64();
}

// 4-warp-parallel full-CTA L20 block finish when out.keys != nullptr (cp>1): 16.5 KB/warp -> 66 KB!
__device__ __noinline__ void prefill_finish_blocks_keys_warp_noinline(Key* buf, int cnt, Key gcut,
                                                                      Key* w_keys, int* wbins,
                                                                      Selection out) {
    const int lane = threadIdx.x & 31;
    if (cnt > out.k || (cnt > 0 && gcut != 0)) {
        CompactRes res = compact_warp_noinline<128>(buf, cnt, out.k, out.k, wbins, gcut);
        cnt            = res.cnt;
    }
    int n_live = min(cnt, out.k);
    if (n_live <= 0) {
        if (lane == 0) *out.count = 0;
        for (int i = lane; i < out.k; i += 32) {
            out.ids[i]  = -1;
            out.keys[i] = 0;
        }
        return;
    }
    for (int i = lane; i < 2048; i += 32) w_keys[i] = (i < n_live) ? buf[i] : 0;
    __syncwarp();
    warp_bitonic_sort<Key, true, 2048>(w_keys);
    for (int i = lane; i < out.k; i += 32) out.keys[i] = w_keys[i];
    __syncwarp();
    int* w_ids = reinterpret_cast<int*>(w_keys);
    for (int i = lane; i < 2048; i += 32) {
        Key v    = (i < n_live) ? buf[i] : 0;
        w_ids[i] = v ? int(~unsigned(v)) : 0x7fffffff;
    }
    __syncwarp();
    warp_bitonic_sort<int, false, 2048>(w_ids);
    if (lane == 0) *out.count = n_live;
    for (int i = lane; i < out.k; i += 32) {
        int id     = w_ids[i];
        out.ids[i] = (id == 0x7fffffff) ? -1 : id;
    }
}

// Out-of-line boundary / cp>1 tail iterations (called ONCE after fast_it main loop -> ZERO reg
// pressure and ZERO CALL clobber inside the hot fast_it MMA loop!).
template <Format F, bool Source, int BQ>
__device__ __noinline__ void prefill_tail_iters_noinline(Index a, PrefillPlan pl,
                                                         PrefillBuf<F, Source, BQ>& smem,
                                                         int start_it, int n_it) {
    constexpr int QM     = BQ / 16;
    constexpr int KSub   = PrefillBuf<F, Source, BQ>::KSub;
    constexpr int Blks   = PrefillBuf<F, Source, BQ>::Blks;
    constexpr int Bytes  = Tile<F>::bytes;
    constexpr int Steps  = Tile<F>::steps;
    constexpr int HM     = (QM == 1) ? 4 : 2;
    constexpr int NHB    = 4 / HM;
    constexpr int kWBins = 256;

    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r_in_b  = lane >> 2;
    const int quad    = lane & 3;
    const int qbase   = warp * QM;
    const int q_cnt   = smem.cfg.q_cnt;
    const int base_q  = smem.cfg.base_q;
    const bool act_w  = (qbase < q_cnt);
    const int nq_w    = act_w ? min(QM, q_cnt - qbase) : 0;
    const unsigned lm = lanemask_lt_u32();

    // Load Q into smem.k_codes temp scratch and pull into q_reg[QM][4][Steps][2]!
    Byte* q_tmp = &smem.k_codes[0][0][0];
    {
        constexpr int chunks_per_q = (32 * Bytes) / 16;
        constexpr int vecs_per_row = Bytes / 16;
        for (int qi = 0; qi < q_cnt; ++qi) {
            const Byte* srcq = a.q.codes + size_t(base_q + qi) * 32 * Bytes;
            Byte* dstq       = q_tmp + qi * 32 * Bytes;
            for (int c = tid; c < chunks_per_q; c += kPfThreads) {
                int h   = c / vecs_per_row;
                int col = (c % vecs_per_row) * 16;
                *reinterpret_cast<uint4*>(dstq + h * Bytes + swizzle_col16<F>(h, col)) =
                    *reinterpret_cast<const uint4*>(srcq + h * Bytes + col);
            }
        }
    }
    __syncthreads();

    unsigned q_reg[QM][4][Steps][2]{};
    if (act_w) {
#pragma unroll
        for (int q = 0; q < QM; ++q) {
            const int qm      = min(qbase + q, q_cnt - 1);
            const unsigned qb = common::smem_addr(q_tmp + qm * 32 * Bytes);
#pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                const int hr      = hh * 8 + (lane & 7);
                const unsigned q0 = unsigned(hr * Bytes + swizzle_col16<F>(hr, ((lane >> 3) & 1) << 4));
#pragma unroll
                for (int z = 0; z < Steps; ++z) {
                    common::ldmatrix_x2(q_reg[q][hh][z][0], q_reg[q][hh][z][1],
                                        qb + (q0 ^ unsigned(z * 32)));
                }
            }
        }
    }
    __syncthreads();

    int cnt_s[QM]{};
    int cnt_b[Source ? QM : 1]{};
    float cut_sf[QM];
    float cut_bf[Source ? QM : 1];
    if (act_w) {
#pragma unroll
        for (int q = 0; q < QM; ++q) {
            int qi    = min(qbase + q, q_cnt - 1);
            cnt_s[q]  = smem.cnt_s_all[qi];
            cut_sf[q] = smem.cut_sf_all[qi];
            if constexpr (Source) {
                cnt_b[q]  = smem.cnt_b_all[qi];
                cut_bf[q] = smem.cut_bf_all[qi];
            }
        }
    }

    float2 w_r[is_fp8_code(F) ? 4 : 1]{};
    if constexpr (is_fp8_code(F)) {
        if (act_w) {
            const float* cq = a.q.coeff + size_t(base_q + min(qbase, q_cnt - 1)) * 32;
#pragma unroll
            for (int h = 0; h < 4; ++h) w_r[h] = *reinterpret_cast<const float2*>(cq + h * 8 + quad * 2);
        }
    }

    const unsigned k_base0 = common::smem_addr(&smem.k_codes[0][0][0]);
    const int kc0          = (lane >> 4) << 4;
    const unsigned k_off0  = unsigned((lane & 15) * Bytes + swizzle_col16<F>(lane & 15, kc0));
    const unsigned k_off1 =
        unsigned((16 + (lane & 15)) * Bytes + swizzle_col16<F>(16 + (lane & 15), kc0));
    const int row = smem.cfg.row;

    auto issue_k_slow = [&](int iter_idx, int buf) {
        const int m_base  = smem.cfg.lo + iter_idx * Blks;
        const int hi_c    = smem.cfg.hi;
        const int max_vis = smem.cfg.max_vis;
        if constexpr (F == mx) {
#pragma unroll
            for (int bi = warp; bi < Blks; bi += 16) {
                const int m       = m_base + bi;
                const int g       = (m < hi_c) ? a.global_block<Source>(0, m) : -1;
                const int r       = bi * 8 + r_in_b;
                const int col     = quad << 4;
                const int j       = g * 8 + r_in_b;
                const bool ok     = (g >= 0 && j < max_vis);
                const size_t pg   = ok ? a.p.offset(row, unsigned(j)) : 0;
                const unsigned sl = ok ? a.p.slot(unsigned(j)) : 0;
                cp_async_cg_l2_128b_zfill(&smem.k_codes[buf][r][swizzle_col16<mx>(r, col)],
                                          a.p.codes + pg + sl * 64 + col, ok ? 16 : 0);
            }
            if (lane < 6) {
                const int idx      = warp * 6 + lane;
                const int s_bi     = idx >> 1;
                const int half     = idx & 1;
                const int m        = m_base + s_bi;
                const int sg       = (m < hi_c) ? a.global_block<Source>(0, m) : -1;
                const int sj       = sg * 8 + half * 4;
                const int vb       = (sg >= 0 && sj < max_vis) ? min(16, 4 * (max_vis - sj)) : 0;
                const size_t spg   = (vb > 0) ? a.p.offset(row, unsigned(sj)) : 0;
                const unsigned ssl = (vb > 0) ? a.p.slot(unsigned(sj)) : 0;
                cp_async_cg_l2_128b_zfill(&smem.k_scales[buf][s_bi * 32 + half * 16],
                                          a.p.scales + spg + ssl * 4, vb);
            }
        } else {
            const int r_in_blk = ((warp & 1) << 2) + (lane >> 3);
            const int col      = (lane & 7) << 4;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int bi      = p * 8 + (warp >> 1);
                const int m       = m_base + bi;
                const int g       = (m < hi_c) ? a.global_block<Source>(0, m) : -1;
                const int r       = bi * 8 + r_in_blk;
                const int j       = g * 8 + r_in_blk;
                const bool ok     = (g >= 0 && j < max_vis);
                const size_t pg   = ok ? a.p.offset(row, unsigned(j)) : 0;
                const unsigned sl = ok ? a.p.slot(unsigned(j)) : 0;
                cp_async_cg_l2_128b_zfill(&smem.k_codes[buf][r][swizzle_col16<fp8>(r, col)],
                                          a.p.codes + pg + sl * 128 + col, ok ? 16 : 0);
            }
            if constexpr (has_fp8_k_scale(F)) {
                if (lane < 4) {
                    const int idx      = warp * 4 + lane;
                    const int sbi      = idx >> 1;
                    const int half     = idx & 1;
                    const int m        = m_base + sbi;
                    const int sg       = (m < hi_c) ? a.global_block<Source>(0, m) : -1;
                    const int sj       = sg * 8 + half * 4;
                    const int vb       = (sg >= 0 && sj < max_vis) ? min(4, max_vis - sj) : 0;
                    const size_t spg   = (vb > 0) ? a.p.offset(row, unsigned(sj)) : 0;
                    const unsigned ssl = (vb > 0) ? a.p.slot(unsigned(sj)) : 0;
                    common::cp_async_zfill<4>(&smem.k_scales[buf][sbi * 8 + half * 4],
                                              a.p.scales + spg + ssl, vb);
                }
            }
        }
        common::cp_commit();
    };

    const int n_rem = n_it - start_it;
    issue_k_slow(start_it, 0);
    common::cp_wait<0>();
    __syncthreads();

    auto make_layout = [&]() {
        return PrefillLayout::make(a.partial, pl.bq, pl.pool_ctas, pl.full_qt, pl.tail_qt,
                                   pl.tail_sp, Source, pl.max_r, pl.full_scap, pl.full_bcap,
                                   pl.tail_scap, pl.tail_bcap);
    };

#pragma unroll 1
    for (int r_it = 0; r_it < n_rem; ++r_it) {
        const int iter = start_it + r_it;
        const int buf  = r_it & 1;
        if (r_it + 1 < n_rem) issue_k_slow(iter + 1, buf ^ 1);

        if (act_w) {
            const unsigned kb_buf = k_base0 + (buf ? unsigned(sizeof(smem.k_codes[0])) : 0u);
#pragma unroll 1
            for (int ks = 0; ks < KSub; ++ks) {
                const unsigned kb = kb_buf + unsigned(ks * 32 * Bytes);
                float sc[QM][4]{};
                unsigned sa0_0 = 0, sa1_0 = 0, sa0_1 = 0, sa1_1 = 0;
                if constexpr (F == mx) {
                    int s_off = ks * 32 + r_in_b + (lane & 1) * 8;
                    sa0_0     = common::load_vec<unsigned>(&smem.k_scales[buf][4 * (0 + s_off)]);
                    sa1_0     = common::load_vec<unsigned>(&smem.k_scales[buf][4 * (16 + s_off)]);
                    sa0_1     = sa0_0 >> 16;
                    sa1_1     = sa1_0 >> 16;
                }
#pragma unroll
                for (int hb = 0; hb < NHB; ++hb) {
                    float acc[HM][QM][2][4]{};
#pragma unroll
                    for (int z = 0; z < Steps; ++z) {
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + (k_off0 ^ unsigned(z * 32)));
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + (k_off1 ^ unsigned(z * 32)));
#pragma unroll
                        for (int hh = 0; hh < HM; ++hh) {
                            const int hg = hb * HM + hh;
                            if constexpr (F == mx) {
                                unsigned s0 = (z == 0) ? sa0_0 : sa0_1;
                                unsigned s1 = (z == 0) ? sa1_0 : sa1_1;
#pragma unroll
                                for (int q = 0; q < QM; ++q) {
                                    int qm       = min(qbase + q, q_cnt - 1);
                                    unsigned sbs = smem.sb_smem[qm][hg * 8 + r_in_b];
                                    if (z == 1) sbs >>= 16;
                                    mma_mx(acc[hh][q][0], make_uint2(k0x, k0u),
                                           make_uint2(k0y, k0v),
                                           make_uint2(q_reg[q][hg][z][0], q_reg[q][hg][z][1]), s0,
                                           sbs);
                                    mma_mx(acc[hh][q][1], make_uint2(k1x, k1u),
                                           make_uint2(k1y, k1v),
                                           make_uint2(q_reg[q][hg][z][0], q_reg[q][hg][z][1]), s1,
                                           sbs);
                                }
                            } else {
                                mma_fp8_e4m3_fast(acc[hh][0][0][0], acc[hh][0][0][1],
                                                  acc[hh][0][0][2], acc[hh][0][0][3], k0x, k0y, k0u,
                                                  k0v, q_reg[0][hg][z][0], q_reg[0][hg][z][1]);
                                mma_fp8_e4m3_fast(acc[hh][0][1][0], acc[hh][0][1][1],
                                                  acc[hh][0][1][2], acc[hh][0][1][3], k1x, k1y, k1u,
                                                  k1v, q_reg[0][hg][z][0], q_reg[0][hg][z][1]);
                            }
                        }
                    }
#pragma unroll
                    for (int hh = 0; hh < HM; ++hh) {
                        const int hg = hb * HM + hh;
#pragma unroll
                        for (int q = 0; q < QM; ++q) {
                            float2 w;
                            if constexpr (is_fp8_code(F)) {
                                w = w_r[hg];
                            } else {
                                int qm = min(qbase + q, q_cnt - 1);
                                w      = *reinterpret_cast<const float2*>(
                                    &smem.w_smem[qm][hg * 8 + quad * 2]);
                            }
#pragma unroll
                            for (int k = 0; k < 2; ++k) {
                                sc[q][k * 2 + 0] = fmaf(w.x, fmaxf(0.f, acc[hh][q][k][0]), sc[q][k * 2 + 0]);
                                sc[q][k * 2 + 0] = fmaf(w.y, fmaxf(0.f, acc[hh][q][k][1]), sc[q][k * 2 + 0]);
                                sc[q][k * 2 + 1] = fmaf(w.x, fmaxf(0.f, acc[hh][q][k][2]), sc[q][k * 2 + 1]);
                                sc[q][k * 2 + 1] = fmaf(w.y, fmaxf(0.f, acc[hh][q][k][3]), sc[q][k * 2 + 1]);
                            }
                        }
                    }
                }
                float ksc = 1.f;
                if constexpr (has_fp8_k_scale(F)) {
                    ksc = common::ue8m0_to_float(smem.k_scales[buf][ks * 32 + quad * 8 + r_in_b]);
                }
                const int m_q    = smem.cfg.lo + iter * Blks + ks * 4 + quad;
                const int blk_q  = (m_q < smem.cfg.hi) ? a.global_block<Source>(0, m_q) : -1;
                const int j_q    = blk_q * 8 + r_in_b;
                const int m_l4   = smem.cfg.lo + iter * Blks + ks * 4 + lane;
                const int blk_l4 = (lane < 4 && m_l4 < smem.cfg.hi) ? a.global_block<Source>(0, m_l4) : -1;
#pragma unroll
                for (int q = 0; q < QM; ++q) {
                    if (q >= nq_w) break;
                    const int qi  = qbase + q;
                    const int vis = smem.vis_q[qi];
                    if (vis <= 0) continue;
                    float e0    = (quad & 1) ? sc[q][0] : sc[q][1];
                    float t0    = __shfl_xor_sync(0xffffffffu, e0, 1);
                    float sum01 = ((quad & 1) ? sc[q][1] : sc[q][0]) + t0;
                    float e2    = (quad & 1) ? sc[q][2] : sc[q][3];
                    float t2    = __shfl_xor_sync(0xffffffffu, e2, 1);
                    float sum23 = ((quad & 1) ? sc[q][3] : sc[q][2]) + t2;
                    float e     = (quad & 2) ? sum01 : sum23;
                    float t     = __shfl_xor_sync(0xffffffffu, e, 2);
                    float s     = (((quad & 2) ? sum23 : sum01) + t) * ksc;
                    const bool ok     = (blk_q >= 0 && j_q < vis);
                    const bool pass   = ok && (s >= cut_sf[q]);
                    const unsigned bm = __ballot_sync(0xffffffffu, pass);
                    if (bm) {
                        const int off = cnt_s[q];
                        cnt_s[q]      = off + __popc(bm);
                        if (pass) smem.sbuf_ptr[qi][off + __popc(bm & lm)] = pack(s, unsigned(j_q));
                    }
                    if constexpr (Source) {
                        if (((smem.cfg.dense_mask >> qi) & 1u) == 0u) {
                            const int pin_b = (vis - 1) >> 3;
                            bool any_cand   = (ok && s >= cut_bf[q]) || ((lane < 4) && blk_l4 == pin_b);
                            if (__any_sync(0xffffffffu, any_cand)) {
                                float v = ok ? s : -CUDART_INF_F;
#pragma unroll
                                for (int d = 4; d <= 16; d <<= 1)
                                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
                                if (blk_l4 == pin_b) v = CUDART_INF_F;
                                bool bpass  = (lane < 4) && (blk_l4 >= 0) && (blk_l4 * 8 < vis) &&
                                              (v >= cut_bf[q]);
                                unsigned bb = __ballot_sync(0xffffffffu, bpass);
                                if (bb) {
                                    int off  = cnt_b[q];
                                    cnt_b[q] = off + __popc(bb);
                                    if (bpass)
                                        smem.bbuf_ptr[qi][off + __popc(bb & lm)] =
                                            pack(v, unsigned(blk_l4));
                                }
                            }
                        }
                    }
                }
            }
        }
        if (r_it + 1 < n_rem) common::cp_wait<0>();
        bool over = false;
        if (r_it + 1 < n_rem && act_w) {
#pragma unroll
            for (int q = 0; q < QM; ++q) {
                if (q >= nq_w) break;
                int qi = qbase + q;
                if (smem.vis_q[qi] > 0) {
                    if (cnt_s[q] > smem.cfg.s_thr) over = true;
                    if constexpr (Source) {
                        if (((smem.cfg.dense_mask >> qi) & 1u) == 0u && cnt_b[q] > smem.cfg.b_thr)
                            over = true;
                    }
                }
            }
        }
        if (__syncthreads_or(over)) {
            int* wbins        = reinterpret_cast<int*>(smem.k_codes[buf]) + warp * kWBins;
            const int s_cap_t = a.slots.k + 64;
            const int s_eager = min(a.slots.k + 160, smem.cfg.s_thr - 1);
            const int b_cap_t = a.blocks.k + 128;
            const int b_eager = min(a.blocks.k + 256, smem.cfg.b_thr - 1);
            auto layout_c     = make_layout();
            if (act_w) {
#pragma unroll
                for (int q = 0; q < QM; ++q) {
                    if (q >= nq_w) break;
                    int qi = qbase + q;
                    if (smem.vis_q[qi] <= 0) continue;
                    if (cnt_s[q] > s_eager) {
                        Key gcut = smem.cut_sk[qi];
                        int tq   = (smem.cfg.qt - pl.full_qt) * BQ + qi;
                        if (smem.cfg.is_tail) {
                            Key gc = load_l2_u64(&layout_c.ctrl_ptr(tq, 0)->cut);
                            if (gc > gcut) gcut = gc;
                        }
                        CompactRes res = compact_warp_noinline<kWBins>(
                            smem.sbuf_ptr[qi], cnt_s[q], a.slots.k, s_cap_t, wbins, gcut);
                        if (res.bnd > gcut) gcut = res.bnd;
                        if (smem.cfg.is_tail && res.bnd != 0 && lane == 0)
                            atomic_max_key(&layout_c.ctrl_ptr(tq, 0)->cut, res.bnd);
                        const Key prev_sk = smem.cut_sk[qi];
                        __syncwarp();
                        if (gcut > prev_sk) {
                            if (lane == 0) smem.cut_sk[qi] = gcut;
                            cut_sf[q] = unpack_score_cut(gcut);
                        }
                        __syncwarp();
                        cnt_s[q] = res.cnt;
                    }
                    if constexpr (Source) {
                        if (((smem.cfg.dense_mask >> qi) & 1u) == 0u && cnt_b[q] > b_eager) {
                            Key gcut = smem.cut_bk[qi];
                            int tq   = (smem.cfg.qt - pl.full_qt) * BQ + qi;
                            if (smem.cfg.is_tail) {
                                Key gc = load_l2_u64(&layout_c.ctrl_ptr(tq, 1)->cut);
                                if (gc > gcut) gcut = gc;
                            }
                            CompactRes res = compact_warp_noinline<kWBins>(
                                smem.bbuf_ptr[qi], cnt_b[q], a.blocks.k, b_cap_t, wbins, gcut);
                            if (res.bnd > gcut) gcut = res.bnd;
                            if (smem.cfg.is_tail && res.bnd != 0 && lane == 0)
                                atomic_max_key(&layout_c.ctrl_ptr(tq, 1)->cut, res.bnd);
                            const Key prev_bk = smem.cut_bk[qi];
                            __syncwarp();
                            if (gcut > prev_bk) {
                                if (lane == 0) smem.cut_bk[qi] = gcut;
                                cut_bf[q] = unpack_score_cut(gcut);
                            }
                            __syncwarp();
                            cnt_b[q] = res.cnt;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    if (act_w && lane == 0) {
#pragma unroll
        for (int q = 0; q < QM; ++q) {
            if (q >= nq_w) break;
            smem.cnt_s_all[qbase + q]  = cnt_s[q];
            smem.cut_sf_all[qbase + q] = cut_sf[q];
            if constexpr (Source) {
                smem.cnt_b_all[qbase + q]  = cnt_b[q];
                smem.cut_bf_all[qbase + q] = cut_bf[q];
            }
        }
    }
}

template <Format F, bool Source, int BQ>
__global__ __launch_bounds__(kPfThreads, 1) void prefill_mma_kernel(Index a, PrefillPlan pl) {
    constexpr int QM     = BQ / 16; // 2 for BQ=32 (MX32), 1 for BQ=16 (FP8 & MX16)
    constexpr int Stages = PrefillBuf<F, Source, BQ>::Stages;
    constexpr int KSub   = PrefillBuf<F, Source, BQ>::KSub;
    constexpr int BK     = PrefillBuf<F, Source, BQ>::BK;
    constexpr int Blks   = PrefillBuf<F, Source, BQ>::Blks;
    constexpr int Bytes  = Tile<F>::bytes;
    constexpr int Steps  = Tile<F>::steps;
    constexpr int kWBins = (is_fp8_code(F) && !Source) ? 512 : 256;
    constexpr int kCW    = (is_fp8_code(F) && !Source) ? 8 : 4;

    using BufT = PrefillBuf<F, Source, BQ>;
    static_assert(sizeof(BufT) <= 101376,
                  "PrefillBuf exceeds sm_121a 101376B opt-in SMEM");
    static_assert(sizeof(BufT::k_codes) >= BQ * 32 * Bytes,
                  "k_codes scratch too small for Q-in-registers prologue");
    static_assert(offsetof(BufT, cfg) >= 16 * 512 * sizeof(Key) + 16 * 256 * sizeof(int),
                  "PrefillBuf metadata overlaps 16-warp slot finish buffer");
    static_assert(offsetof(BufT, cfg) >= 8 * 2048 * sizeof(int) + 8 * 128 * sizeof(int),
                  "PrefillBuf metadata overlaps 8-warp block IDs finish buffer");
    static_assert(offsetof(BufT, cfg) >= 4 * 2048 * sizeof(Key) + 4 * 128 * sizeof(int),
                  "PrefillBuf metadata overlaps 4-warp block keys finish buffer");
    static_assert(offsetof(BufT, cfg) >= 16 * kHist10Bins * sizeof(int),
                  "PrefillBuf metadata overlaps 16-warp tail hist10 buffer");

    extern __shared__ Byte raw_smem[];
    auto& smem = *reinterpret_cast<BufT*>(raw_smem);

    const bool is_tail_init = (int(blockIdx.x) >= pl.full_qt);
    const int qt_init =
        is_tail_init ? (pl.full_qt + ((int(blockIdx.x) - pl.full_qt) % pl.tail_qt)) : int(blockIdx.x);
    const int split_init = is_tail_init ? ((int(blockIdx.x) - pl.full_qt) / pl.tail_qt) : 0;
    if (qt_init >= pl.n_qtiles) return;

    const int seq_init     = a.b.cu ? 0 : (qt_init / pl.per_seq);
    const int t0_init      = a.b.cu ? (qt_init * BQ) : ((qt_init % pl.per_seq) * BQ);
    const int seq_len_init = a.b.cu ? a.b.n : a.b.t;
    const int q_cnt_init   = min(BQ, seq_len_init - t0_init);
    const int base_q_init  = a.b.cu ? t0_init : (seq_init * a.b.t + t0_init);
    const int tid          = threadIdx.x;
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int r_in_b       = lane >> 2;
    const int quad         = lane & 3;

    if (warp == 0) {
        int q       = lane < q_cnt_init ? (base_q_init + lane) : -1;
        int v       = q >= 0 ? a.visible(q) : 0;
        int nq      = v > 0 ? a.length(q, v) : 0;
        bool is_dns = Source && (nq > 0) && a.dense_candidates(nq);
        unsigned dm = __ballot_sync(0xffffffffu, is_dns);
        if (lane < BQ) {
            smem.vis_q[lane]      = nq > 0 ? v : 0;
            smem.cut_sk[lane]     = 0;
            smem.cnt_s_all[lane]  = 0;
            smem.cut_sf_all[lane] = -CUDART_INF_F;
            if constexpr (Source) {
                smem.cut_bk[lane]     = 0;
                smem.cnt_b_all[lane]  = 0;
                smem.cut_bf_all[lane] = -CUDART_INF_F;
            }
        }
        if (lane == 0) {
            smem.cfg.qt         = qt_init;
            smem.cfg.split      = split_init;
            smem.cfg.q_cnt      = q_cnt_init;
            smem.cfg.base_q     = base_q_init;
            smem.cfg.seq        = seq_init;
            smem.cfg.row        = a.b.rows[seq_init];
            smem.cfg.is_tail    = is_tail_init ? 1 : 0;
            smem.cfg.dense_mask = dm;
        }
    }
    __syncthreads();

    int max_vis_init = 0, max_n_init = 0, min_vis_cta = 0x7fffffff;
    for (int qi = 0; qi < q_cnt_init; ++qi) {
        int v = smem.vis_q[qi];
        if (v > max_vis_init) max_vis_init = v;
        if (v < min_vis_cta) min_vis_cta = v;
        if (v > 0) {
            int nq = a.length(base_q_init + qi, v);
            if (nq > max_n_init) max_n_init = nq;
        }
    }
    if (!max_vis_init || !max_n_init) {
        if (!split_init) {
            for (int qi = 0; qi < q_cnt_init; ++qi) {
                clear_selection_n<kPfThreads>(a.slots.row(base_q_init + qi));
                if constexpr (Source) clear_selection_n<kPfThreads>(a.blocks.row(base_q_init + qi));
            }
            if (!tid) pdl::trigger_dependents();
        }
        return;
    }

    const int fan_init = is_tail_init ? prefill_fanout(max_n_init, pl.tail_sp) : 1;
    if (split_init >= fan_init) return;

    if (!split_init) {
        const unsigned dm = smem.cfg.dense_mask;
        for (int qi = 0; qi < q_cnt_init; ++qi) {
            int q = base_q_init + qi;
            int v = smem.vis_q[qi];
            if (!v) {
                clear_selection_n<kPfThreads>(a.slots.row(q));
                if constexpr (Source) clear_selection_n<kPfThreads>(a.blocks.row(q));
            } else if constexpr (Source) {
                if ((dm >> qi) & 1u) enumerate_n<kPfThreads>(a.blocks.row(q), a.length(q, v));
            }
        }
    }

    pdl::wait_for_dependencies();

    auto make_layout = [&]() {
        return PrefillLayout::make(a.partial, pl.bq, pl.pool_ctas, pl.full_qt, pl.tail_qt,
                                   pl.tail_sp, Source, pl.max_r, pl.full_scap, pl.full_bcap,
                                   pl.tail_scap, pl.tail_bcap);
    };

    if (tid == 0) {
        int lo_i   = is_tail_init ? int((std::int64_t(max_n_init) * split_init) / fan_init) : 0;
        int hi_i   = is_tail_init ? int((std::int64_t(max_n_init) * (split_init + 1)) / fan_init)
                                  : max_n_init;
        int scap_i        = int(is_tail_init ? pl.tail_scap : pl.full_scap);
        int bcap_i        = int(is_tail_init ? pl.tail_bcap : pl.full_bcap);
        smem.cfg.lo       = lo_i;
        smem.cfg.hi       = hi_i;
        smem.cfg.max_vis  = max_vis_init;
        smem.cfg.chk_mask = 0;
        smem.cfg.s_thr    = scap_i - BK;
        smem.cfg.b_thr    = bcap_i - Blks;

        if (!is_tail_init) {
            if (pl.pool_ctas >= pl.full_qt) {
                smem.cfg.pool_slot = qt_init;
            } else {
                auto layout_acq = make_layout();
                int got         = -1;
                while (got < 0) {
                    for (int w = 0; w < 4 && got < 0; ++w) {
                        unsigned m = atomicAdd(&layout_acq.pool_mask[w], 0u);
                        while (m) {
                            int bit       = __ffs(int(m)) - 1;
                            unsigned prev = atomicAnd(&layout_acq.pool_mask[w], ~(1u << bit));
                            if (prev & (1u << bit)) {
                                got = w * 32 + bit;
                                break;
                            }
                            m = prev;
                        }
                    }
                }
                smem.cfg.pool_slot = got;
            }
        } else {
            smem.cfg.pool_slot = 0;
        }
    }

    // Load MX w_smem and sb_smem once per CTA (used by both fast_it and tail_iters!)
    if constexpr (F == mx) {
        const unsigned* qs_base =
            reinterpret_cast<const unsigned*>(a.q.codes + size_t(a.b.n) * 32 * 64);
        const int tot_ws = q_cnt_init * 32;
        for (int i = tid; i < tot_ws; i += kPfThreads) {
            int qi              = i >> 5;
            int h               = i & 31;
            smem.w_smem[qi][h]  = a.q.coeff[size_t(base_q_init + qi) * 32 + h];
            smem.sb_smem[qi][h] = qs_base[size_t(base_q_init + qi) * 32 + h];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < BQ) {
        auto layout_init    = make_layout();
        int qm              = min(lane, smem.cfg.q_cnt - 1);
        int tq              = (smem.cfg.qt - pl.full_qt) * BQ + qm;
        smem.sbuf_ptr[lane] = smem.cfg.is_tail ? layout_init.tail_sbuf(tq, smem.cfg.split)
                                               : layout_init.pool_sbuf(smem.cfg.pool_slot, qm);
        if constexpr (Source) {
            smem.bbuf_ptr[lane] = smem.cfg.is_tail ? layout_init.tail_bbuf(tq, smem.cfg.split)
                                                   : layout_init.pool_bbuf(smem.cfg.pool_slot, qm);
        }
    }
    __syncthreads();

    const int n_it     = (smem.cfg.hi - smem.cfg.lo + Blks - 1) / Blks;
    const int fast_lim = [&]() {
        if (min_vis_cta <= 0) return 0;
        const int max_gblk = (min_vis_cta - 1) >> 3;
        if (a.p.cp == 1u) return max_gblk;
        const unsigned bsh = a.p.shift - 3u;
        const unsigned lp  = a.p.cp_is_pow2 ? ((unsigned(max_gblk) >> bsh) >> a.p.cp_shift)
                                            : ((unsigned(max_gblk) >> bsh) / a.p.cp);
        return int(lp << bsh);
    }();
    const int fast_it =
        (smem.cfg.q_cnt == BQ && !a.filter && min_vis_cta > 0)
            ? max(0, (min(smem.cfg.hi, fast_lim) - smem.cfg.lo) / Blks)
            : 0;

    const int qbase = warp * QM;
    int cnt_s[QM]{};
    int cnt_b[Source ? QM : 1]{};
    float cut_sf[QM];
    float cut_bf[Source ? QM : 1];
#pragma unroll
    for (int q = 0; q < QM; ++q) {
        cut_sf[q] = -CUDART_INF_F;
        if constexpr (Source) cut_bf[q] = -CUDART_INF_F;
    }

    if (fast_it > 0) {
        // 1. Load Q into smem.k_codes temp scratch and pull into q_reg[QM][4][Steps][2]!
        Byte* q_tmp = &smem.k_codes[0][0][0];
        {
            constexpr int chunks_per_q = (32 * Bytes) / 16;
            constexpr int vecs_per_row = Bytes / 16;
            const int bq_base          = smem.cfg.base_q;
            for (int qi = 0; qi < BQ; ++qi) {
                const Byte* srcq = a.q.codes + size_t(bq_base + qi) * 32 * Bytes;
                Byte* dstq       = q_tmp + qi * 32 * Bytes;
                for (int c = tid; c < chunks_per_q; c += kPfThreads) {
                    int h   = c / vecs_per_row;
                    int col = (c % vecs_per_row) * 16;
                    *reinterpret_cast<uint4*>(dstq + h * Bytes + swizzle_col16<F>(h, col)) =
                        *reinterpret_cast<const uint4*>(srcq + h * Bytes + col);
                }
            }
        }
        __syncthreads();

        unsigned q_reg[QM][4][Steps][2];
#pragma unroll
        for (int q = 0; q < QM; ++q) {
            const unsigned qb = common::smem_addr(q_tmp + (qbase + q) * 32 * Bytes);
#pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                const int hr      = hh * 8 + (lane & 7);
                const unsigned q0 = unsigned(hr * Bytes + swizzle_col16<F>(hr, ((lane >> 3) & 1) << 4));
#pragma unroll
                for (int z = 0; z < Steps; ++z) {
                    common::ldmatrix_x2(q_reg[q][hh][z][0], q_reg[q][hh][z][1],
                                        qb + (q0 ^ unsigned(z * 32)));
                }
            }
        }
        __syncthreads();

        float2 w_r[is_fp8_code(F) ? 4 : 1]{};
        if constexpr (is_fp8_code(F)) {
            const float* cq = a.q.coeff + size_t(smem.cfg.base_q + qbase) * 32;
#pragma unroll
            for (int h = 0; h < 4; ++h) w_r[h] = *reinterpret_cast<const float2*>(cq + h * 8 + quad * 2);
        }

        const unsigned k_base0    = common::smem_addr(&smem.k_codes[0][0][0]);
        const int kc0             = (lane >> 4) << 4;
        const unsigned k_off0     = unsigned((lane & 15) * Bytes + swizzle_col16<F>(lane & 15, kc0));
        const unsigned k_off1 =
            unsigned((16 + (lane & 15)) * Bytes + swizzle_col16<F>(16 + (lane & 15), kc0));
        const unsigned lm         = lanemask_lt_u32();
        const unsigned* pt_row    = a.p.table + size_t(smem.cfg.row) * a.p.stride;
        Key* const sbuf_0         = (QM == 1) ? smem.sbuf_ptr[qbase] : nullptr;
        Key* const bbuf_0         = (QM == 1 && Source) ? smem.bbuf_ptr[qbase] : nullptr;

        auto issue_k_fast = [&](int iter_idx, int st) {
            const int m_base = smem.cfg.lo + iter_idx * Blks;
            if constexpr (F == mx) {
                unsigned pg0 = pt_row[unsigned((m_base + warp) * 8 + r_in_b) >> a.p.shift];
                unsigned pg1 = pt_row[unsigned((m_base + warp + 16) * 8 + r_in_b) >> a.p.shift];
                unsigned pg2 = pt_row[unsigned((m_base + warp + 32) * 8 + r_in_b) >> a.p.shift];
                const int col = quad << 4;
                {
                    const int bi = warp, j = (m_base + bi) * 8 + r_in_b, r = bi * 8 + r_in_b;
                    cp_async_cg_l2_128b(&smem.k_codes[st][r][swizzle_col16<mx>(r, col)],
                                        a.p.codes + (size_t(pg0) << 8) + a.p.slot(unsigned(j)) * 64 + col);
                }
                {
                    const int bi = warp + 16, j = (m_base + bi) * 8 + r_in_b, r = bi * 8 + r_in_b;
                    cp_async_cg_l2_128b(&smem.k_codes[st][r][swizzle_col16<mx>(r, col)],
                                        a.p.codes + (size_t(pg1) << 8) + a.p.slot(unsigned(j)) * 64 + col);
                }
                {
                    const int bi = warp + 32, j = (m_base + bi) * 8 + r_in_b, r = bi * 8 + r_in_b;
                    cp_async_cg_l2_128b(&smem.k_codes[st][r][swizzle_col16<mx>(r, col)],
                                        a.p.codes + (size_t(pg2) << 8) + a.p.slot(unsigned(j)) * 64 + col);
                }
                // 16-warp-balanced 16B scale loads (6 lanes/warp = 96 transfers = 48 blocks!)
                if (lane < 6) {
                    const int idx      = warp * 6 + lane;
                    const int s_bi     = idx >> 1;
                    const int half     = idx & 1;
                    const int sj       = (m_base + s_bi) * 8 + half * 4;
                    const size_t spg   = size_t(pt_row[unsigned(sj) >> a.p.shift]) << 8;
                    const unsigned ssl = a.p.slot(unsigned(sj));
                    cp_async_cg_l2_128b(&smem.k_scales[st][s_bi * 32 + half * 16],
                                        a.p.scales + spg + ssl * 4);
                }
            } else {
                const int r_in_blk = ((warp & 1) << 2) + (lane >> 3);
                const int col      = (lane & 7) << 4;
                const int b0       = (warp >> 1);
                unsigned pg[4];
#pragma unroll
                for (int p = 0; p < 4; ++p)
                    pg[p] = pt_row[unsigned((m_base + p * 8 + b0) * 8 + r_in_blk) >> a.p.shift];
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int bi      = p * 8 + b0;
                    const int j       = (m_base + bi) * 8 + r_in_blk;
                    const int r       = bi * 8 + r_in_blk;
                    const unsigned sl = a.p.slot(unsigned(j));
                    cp_async_cg_l2_128b(&smem.k_codes[st][r][swizzle_col16<fp8>(r, col)],
                                        a.p.codes + (size_t(pg[p]) << 8) + sl * 128 + col);
                }
                // 16-warp-balanced 8B scale loads (2 lanes/warp = 32 blocks!)
                if constexpr (has_fp8_k_scale(F)) {
                    if (lane < 2) {
                        const int sbi      = warp * 2 + lane;
                        const int sj       = (m_base + sbi) * 8;
                        const size_t spg   = size_t(pt_row[unsigned(sj) >> a.p.shift]) << 8;
                        const unsigned ssl = a.p.slot(unsigned(sj));
                        common::cp_async<8>(&smem.k_scales[st][sbi * 8], a.p.scales + spg + ssl);
                    }
                }
            }
            common::cp_commit();
        };

#pragma unroll
        for (int s = 0; s < Stages - 1; ++s) {
            if (s < fast_it) issue_k_fast(s, s);
        }
        if constexpr (Stages == 3) {
            if (fast_it > 1) common::cp_wait<1>();
            else common::cp_wait<0>();
        } else {
            common::cp_wait<0>();
        }
        __syncthreads();

        auto reduce_scatter4 = [&](float v0, float v1, float v2, float v3) -> float {
            float e0    = (quad & 1) ? v0 : v1;
            float t0    = __shfl_xor_sync(0xffffffffu, e0, 1);
            float sum01 = ((quad & 1) ? v1 : v0) + t0;
            float e2    = (quad & 1) ? v2 : v3;
            float t2    = __shfl_xor_sync(0xffffffffu, e2, 1);
            float sum23 = ((quad & 1) ? v3 : v2) + t2;
            float e     = (quad & 2) ? sum01 : sum23;
            float t     = __shfl_xor_sync(0xffffffffu, e, 2);
            return ((quad & 2) ? sum23 : sum01) + t;
        };

        int st = 0;
#pragma unroll 1
        for (int iter = 0; iter < fast_it; ++iter) {
            const int pf_it = iter + (Stages - 1);
            if (pf_it < fast_it) {
                int pf_st = st + (Stages - 1);
                if (pf_st >= Stages) pf_st -= Stages;
                issue_k_fast(pf_it, pf_st);
            }

            const unsigned kb_buf = k_base0 + unsigned(st * sizeof(smem.k_codes[0]));
            const int iter_blk    = iter * Blks;
            const int m_base_it   = smem.cfg.lo + iter_blk;
            const int j_base_it   = (m_base_it + quad) * 8 + r_in_b;
            const unsigned bsh_f  = a.p.shift - 3u;
            const unsigned bmsk_f = (1u << bsh_f) - 1u;
            auto map_gblk         = [&](int m_loc) -> int {
                if (a.p.cp == 1u) return m_loc;
                const unsigned u = static_cast<unsigned>(m_loc);
                return static_cast<int>((((u >> bsh_f) * a.p.cp + a.p.rank) << bsh_f) |
                                        (u & bmsk_f));
            };
            float prev_s[QM]{};

            auto do_emit_fast = [&](int ks_e, const float (&s_q)[QM]) {
                float ksc = 1.f;
                if constexpr (has_fp8_k_scale(F)) {
                    ksc = common::ue8m0_to_float(
                        smem.k_scales[st][ks_e * 32 + quad * 8 + r_in_b]);
                }
                const int j = (a.p.cp == 1u)
                                  ? (j_base_it + ks_e * 32)
                                  : (map_gblk(m_base_it + ks_e * 4 + quad) * 8 + r_in_b);
#pragma unroll
                for (int q = 0; q < QM; ++q) {
                    const float s     = has_fp8_k_scale(F) ? (s_q[q] * ksc) : s_q[q];
                    const bool pass   = (s >= cut_sf[q]);
                    const unsigned bm = __ballot_sync(0xffffffffu, pass);
                    if (bm) {
                        Key* sbuf     = (QM == 1) ? sbuf_0 : smem.sbuf_ptr[qbase + q];
                        const int off = cnt_s[q];
                        cnt_s[q]      = off + __popc(bm);
                        if (pass) sbuf[off + __popc(bm & lm)] = pack(s, unsigned(j));
                    }
                }
                if constexpr (Source) {
                    if constexpr (QM == 1) {
                        if (((smem.cfg.dense_mask >> qbase) & 1u) == 0u) {
                            const float s = has_fp8_k_scale(F) ? (s_q[0] * ksc) : s_q[0];
                            if (__any_sync(0xffffffffu, s >= cut_bf[0])) {
                                float v = s;
#pragma unroll
                                for (int d = 4; d <= 16; d <<= 1)
                                    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
                                bool bpass  = (lane < 4) && (v >= cut_bf[0]);
                                unsigned bb = __ballot_sync(0xffffffffu, bpass);
                                if (bb) {
                                    int off  = cnt_b[0];
                                    cnt_b[0] = off + __popc(bb);
                                    if (bpass) {
                                        int blk = map_gblk(m_base_it + ks_e * 4 + lane);
                                        bbuf_0[off + __popc(bb & lm)] = pack(v, unsigned(blk));
                                    }
                                }
                            }
                        }
                    } else {
                        const bool nd0  = ((smem.cfg.dense_mask >> (qbase + 0)) & 1u) == 0u;
                        const bool nd1  = ((smem.cfg.dense_mask >> (qbase + 1)) & 1u) == 0u;
                        const bool any0 = nd0 && __any_sync(0xffffffffu, s_q[0] >= cut_bf[0]);
                        const bool any1 = nd1 && __any_sync(0xffffffffu, s_q[1] >= cut_bf[1]);
                        if (any0 | any1) {
                            float v0 = s_q[0], v1 = s_q[1];
#pragma unroll
                            for (int d = 4; d <= 16; d <<= 1) {
                                v0 = fmaxf(v0, __shfl_xor_sync(0xffffffffu, v0, d));
                                v1 = fmaxf(v1, __shfl_xor_sync(0xffffffffu, v1, d));
                            }
                            if (any0) {
                                bool bpass  = (lane < 4) && (v0 >= cut_bf[0]);
                                unsigned bb = __ballot_sync(0xffffffffu, bpass);
                                if (bb) {
                                    int off  = cnt_b[0];
                                    cnt_b[0] = off + __popc(bb);
                                    if (bpass) {
                                        int blk = map_gblk(m_base_it + ks_e * 4 + lane);
                                        smem.bbuf_ptr[qbase + 0][off + __popc(bb & lm)] =
                                            pack(v0, unsigned(blk));
                                    }
                                }
                            }
                            if (any1) {
                                bool bpass  = (lane < 4) && (v1 >= cut_bf[1]);
                                unsigned bb = __ballot_sync(0xffffffffu, bpass);
                                if (bb) {
                                    int off  = cnt_b[1];
                                    cnt_b[1] = off + __popc(bb);
                                    if (bpass) {
                                        int blk = map_gblk(m_base_it + ks_e * 4 + lane);
                                        smem.bbuf_ptr[qbase + 1][off + __popc(bb & lm)] =
                                            pack(v1, unsigned(blk));
                                    }
                                }
                            }
                        }
                    }
                }
            };

#pragma unroll 1
            for (int ks = 0; ks < KSub; ++ks) {
                const unsigned kb = kb_buf + unsigned(ks * 32 * Bytes);
                float sc[QM][4]{};

                if constexpr (QM == 1) {
                    float acc[4][2][4]{};
                    unsigned sa0_0 = 0, sa1_0 = 0, sa0_1 = 0, sa1_1 = 0;
                    if constexpr (F == mx) {
                        int s_off = ks * 32 + r_in_b + (lane & 1) * 8;
                        sa0_0     = common::load_vec<unsigned>(&smem.k_scales[st][4 * (0 + s_off)]);
                        sa1_0     = common::load_vec<unsigned>(&smem.k_scales[st][4 * (16 + s_off)]);
                        sa0_1     = sa0_0 >> 16;
                        sa1_1     = sa1_0 >> 16;
                    }
                    auto accum_h1 = [&](int hh) {
                        float2 w;
                        if constexpr (is_fp8_code(F)) w = w_r[hh];
                        else w = *reinterpret_cast<const float2*>(&smem.w_smem[qbase][hh * 8 + quad * 2]);
                        sc[0][0] = fmaf(w.x, fmaxf(0.f, acc[hh][0][0]), sc[0][0]);
                        sc[0][0] = fmaf(w.y, fmaxf(0.f, acc[hh][0][1]), sc[0][0]);
                        sc[0][1] = fmaf(w.x, fmaxf(0.f, acc[hh][0][2]), sc[0][1]);
                        sc[0][1] = fmaf(w.y, fmaxf(0.f, acc[hh][0][3]), sc[0][1]);
                        sc[0][2] = fmaf(w.x, fmaxf(0.f, acc[hh][1][0]), sc[0][2]);
                        sc[0][2] = fmaf(w.y, fmaxf(0.f, acc[hh][1][1]), sc[0][2]);
                        sc[0][3] = fmaf(w.x, fmaxf(0.f, acc[hh][1][2]), sc[0][3]);
                        sc[0][3] = fmaf(w.y, fmaxf(0.f, acc[hh][1][3]), sc[0][3]);
                    };
#pragma unroll
                    for (int z = 0; z < Steps - 1; ++z) {
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + (k_off0 ^ unsigned(z * 32)));
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + (k_off1 ^ unsigned(z * 32)));
#pragma unroll
                        for (int hh = 0; hh < 4; ++hh) {
                            if constexpr (is_fp8_code(F)) {
                                mma_fp8_e4m3_fast(acc[hh][0][0], acc[hh][0][1], acc[hh][0][2],
                                                  acc[hh][0][3], k0x, k0y, k0u, k0v,
                                                  q_reg[0][hh][z][0], q_reg[0][hh][z][1]);
                                mma_fp8_e4m3_fast(acc[hh][1][0], acc[hh][1][1], acc[hh][1][2],
                                                  acc[hh][1][3], k1x, k1y, k1u, k1v,
                                                  q_reg[0][hh][z][0], q_reg[0][hh][z][1]);
                            } else {
                                unsigned sb0 = smem.sb_smem[qbase][hh * 8 + r_in_b];
                                mma_mx(acc[hh][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                       make_uint2(q_reg[0][hh][0][0], q_reg[0][hh][0][1]), sa0_0,
                                       sb0);
                                mma_mx(acc[hh][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                       make_uint2(q_reg[0][hh][0][0], q_reg[0][hh][0][1]), sa1_0,
                                       sb0);
                            }
                        }
                        if (z == 0 && ks > 0) do_emit_fast(ks - 1, prev_s);
                    }
                    // Final z step: interleave ReLU+FFMA of acc[hh-1] while acc[hh] MMAs execute!
                    {
                        constexpr int z = Steps - 1;
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + (k_off0 ^ unsigned(z * 32)));
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + (k_off1 ^ unsigned(z * 32)));
#pragma unroll
                        for (int hh = 0; hh < 4; ++hh) {
                            if constexpr (is_fp8_code(F)) {
                                mma_fp8_e4m3_fast(acc[hh][0][0], acc[hh][0][1], acc[hh][0][2],
                                                  acc[hh][0][3], k0x, k0y, k0u, k0v,
                                                  q_reg[0][hh][z][0], q_reg[0][hh][z][1]);
                                mma_fp8_e4m3_fast(acc[hh][1][0], acc[hh][1][1], acc[hh][1][2],
                                                  acc[hh][1][3], k1x, k1y, k1u, k1v,
                                                  q_reg[0][hh][z][0], q_reg[0][hh][z][1]);
                            } else {
                                unsigned sb0 = smem.sb_smem[qbase][hh * 8 + r_in_b] >> 16;
                                mma_mx(acc[hh][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                       make_uint2(q_reg[0][hh][1][0], q_reg[0][hh][1][1]), sa0_1,
                                       sb0);
                                mma_mx(acc[hh][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                       make_uint2(q_reg[0][hh][1][0], q_reg[0][hh][1][1]), sa1_1,
                                       sb0);
                            }
                            if (hh > 0) accum_h1(hh - 1);
                        }
                        accum_h1(3);
                    }
                    prev_s[0] = reduce_scatter4(sc[0][0], sc[0][1], sc[0][2], sc[0][3]);
                } else {
                    // MX32 (QM=2, HM=2): ping-pong ReLU+FFMA + overlapped kPipeEmit (0 spills!)
                    int s_off      = ks * 32 + r_in_b + (lane & 1) * 8;
                    unsigned sa0_0 = common::load_vec<unsigned>(&smem.k_scales[st][4 * (0 + s_off)]);
                    unsigned sa1_0 = common::load_vec<unsigned>(&smem.k_scales[st][4 * (16 + s_off)]);
                    unsigned sa0_1 = sa0_0 >> 16;
                    unsigned sa1_1 = sa1_0 >> 16;

                    auto accum_h2 = [&](float (&a2)[2][2][4], int hg) {
                        const float2 w0 =
                            *reinterpret_cast<const float2*>(&smem.w_smem[qbase + 0][hg * 8 + quad * 2]);
                        const float2 w1 =
                            *reinterpret_cast<const float2*>(&smem.w_smem[qbase + 1][hg * 8 + quad * 2]);
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            sc[0][k * 2 + 0] = fmaf(w0.x, fmaxf(0.f, a2[0][k][0]), sc[0][k * 2 + 0]);
                            sc[0][k * 2 + 0] = fmaf(w0.y, fmaxf(0.f, a2[0][k][1]), sc[0][k * 2 + 0]);
                            sc[0][k * 2 + 1] = fmaf(w0.x, fmaxf(0.f, a2[0][k][2]), sc[0][k * 2 + 1]);
                            sc[0][k * 2 + 1] = fmaf(w0.y, fmaxf(0.f, a2[0][k][3]), sc[0][k * 2 + 1]);
                            sc[1][k * 2 + 0] = fmaf(w1.x, fmaxf(0.f, a2[1][k][0]), sc[1][k * 2 + 0]);
                            sc[1][k * 2 + 0] = fmaf(w1.y, fmaxf(0.f, a2[1][k][1]), sc[1][k * 2 + 0]);
                            sc[1][k * 2 + 1] = fmaf(w1.x, fmaxf(0.f, a2[1][k][2]), sc[1][k * 2 + 1]);
                            sc[1][k * 2 + 1] = fmaf(w1.y, fmaxf(0.f, a2[1][k][3]), sc[1][k * 2 + 1]);
                        }
                    };

                    float acc[2][2][2][4]{};
                    // hb = 0, z = 0 (+ overlapped emit(ks-1))
                    {
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + k_off0);
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + k_off1);
#pragma unroll
                        for (int hh = 0; hh < 2; ++hh) {
                            unsigned sb0 = smem.sb_smem[qbase + 0][hh * 8 + r_in_b];
                            unsigned sb1 = smem.sb_smem[qbase + 1][hh * 8 + r_in_b];
                            mma_mx(acc[hh][0][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[0][hh][0][0], q_reg[0][hh][0][1]), sa0_0, sb0);
                            mma_mx(acc[hh][1][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[1][hh][0][0], q_reg[1][hh][0][1]), sa0_0, sb1);
                            mma_mx(acc[hh][0][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[0][hh][0][0], q_reg[0][hh][0][1]), sa1_0, sb0);
                            mma_mx(acc[hh][1][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[1][hh][0][0], q_reg[1][hh][0][1]), sa1_0, sb1);
                        }
                        if (ks > 0) do_emit_fast(ks - 1, prev_s);
                    }
                    // hb = 0, z = 1 (+ overlapped accum_h2(0))
                    {
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + (k_off0 ^ 32u));
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + (k_off1 ^ 32u));
                        {
                            unsigned sb0 = smem.sb_smem[qbase + 0][0 * 8 + r_in_b] >> 16;
                            unsigned sb1 = smem.sb_smem[qbase + 1][0 * 8 + r_in_b] >> 16;
                            mma_mx(acc[0][0][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[0][0][1][0], q_reg[0][0][1][1]), sa0_1, sb0);
                            mma_mx(acc[0][1][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[1][0][1][0], q_reg[1][0][1][1]), sa0_1, sb1);
                            mma_mx(acc[0][0][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[0][0][1][0], q_reg[0][0][1][1]), sa1_1, sb0);
                            mma_mx(acc[0][1][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[1][0][1][0], q_reg[1][0][1][1]), sa1_1, sb1);
                        }
                        {
                            unsigned sb0 = smem.sb_smem[qbase + 0][1 * 8 + r_in_b] >> 16;
                            unsigned sb1 = smem.sb_smem[qbase + 1][1 * 8 + r_in_b] >> 16;
                            mma_mx(acc[1][0][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[0][1][1][0], q_reg[0][1][1][1]), sa0_1, sb0);
                            mma_mx(acc[1][1][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[1][1][1][0], q_reg[1][1][1][1]), sa0_1, sb1);
                            mma_mx(acc[1][0][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[0][1][1][0], q_reg[0][1][1][1]), sa1_1, sb0);
                            mma_mx(acc[1][1][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[1][1][1][0], q_reg[1][1][1][1]), sa1_1, sb1);
                        }
                        accum_h2(acc[0], 0);
                    }
                    // hb = 1, z = 0 (+ overlapped accum_h2(1) while hg=2 runs!)
                    {
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + k_off0);
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + k_off1);
                        {
                            float z0[2][2][4]{};
                            unsigned sb0 = smem.sb_smem[qbase + 0][2 * 8 + r_in_b];
                            unsigned sb1 = smem.sb_smem[qbase + 1][2 * 8 + r_in_b];
                            mma_mx(z0[0][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[0][2][0][0], q_reg[0][2][0][1]), sa0_0, sb0);
                            mma_mx(z0[1][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[1][2][0][0], q_reg[1][2][0][1]), sa0_0, sb1);
                            mma_mx(z0[0][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[0][2][0][0], q_reg[0][2][0][1]), sa1_0, sb0);
                            mma_mx(z0[1][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[1][2][0][0], q_reg[1][2][0][1]), sa1_0, sb1);
                            accum_h2(acc[1], 1);
#pragma unroll
                            for (int q = 0; q < 2; ++q)
                                for (int k = 0; k < 2; ++k)
                                    for (int j = 0; j < 4; ++j) acc[0][q][k][j] = z0[q][k][j];
                        }
                        {
                            float z1[2][2][4]{};
                            unsigned sb0 = smem.sb_smem[qbase + 0][3 * 8 + r_in_b];
                            unsigned sb1 = smem.sb_smem[qbase + 1][3 * 8 + r_in_b];
                            mma_mx(z1[0][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[0][3][0][0], q_reg[0][3][0][1]), sa0_0, sb0);
                            mma_mx(z1[1][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[1][3][0][0], q_reg[1][3][0][1]), sa0_0, sb1);
                            mma_mx(z1[0][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[0][3][0][0], q_reg[0][3][0][1]), sa1_0, sb0);
                            mma_mx(z1[1][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[1][3][0][0], q_reg[1][3][0][1]), sa1_0, sb1);
#pragma unroll
                            for (int q = 0; q < 2; ++q)
                                for (int k = 0; k < 2; ++k)
                                    for (int j = 0; j < 4; ++j) acc[1][q][k][j] = z1[q][k][j];
                        }
                    }
                    // hb = 1, z = 1
                    {
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + (k_off0 ^ 32u));
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + (k_off1 ^ 32u));
                        {
                            unsigned sb0 = smem.sb_smem[qbase + 0][2 * 8 + r_in_b] >> 16;
                            unsigned sb1 = smem.sb_smem[qbase + 1][2 * 8 + r_in_b] >> 16;
                            mma_mx(acc[0][0][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[0][2][1][0], q_reg[0][2][1][1]), sa0_1, sb0);
                            mma_mx(acc[0][1][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[1][2][1][0], q_reg[1][2][1][1]), sa0_1, sb1);
                            mma_mx(acc[0][0][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[0][2][1][0], q_reg[0][2][1][1]), sa1_1, sb0);
                            mma_mx(acc[0][1][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[1][2][1][0], q_reg[1][2][1][1]), sa1_1, sb1);
                        }
                        {
                            unsigned sb0 = smem.sb_smem[qbase + 0][3 * 8 + r_in_b] >> 16;
                            unsigned sb1 = smem.sb_smem[qbase + 1][3 * 8 + r_in_b] >> 16;
                            mma_mx(acc[1][0][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[0][3][1][0], q_reg[0][3][1][1]), sa0_1, sb0);
                            mma_mx(acc[1][1][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                   make_uint2(q_reg[1][3][1][0], q_reg[1][3][1][1]), sa0_1, sb1);
                            mma_mx(acc[1][0][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[0][3][1][0], q_reg[0][3][1][1]), sa1_1, sb0);
                            mma_mx(acc[1][1][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                   make_uint2(q_reg[1][3][1][0], q_reg[1][3][1][1]), sa1_1, sb1);
                        }
                        accum_h2(acc[0], 2);
                        accum_h2(acc[1], 3);
                    }
                    float e0a  = (quad & 1) ? sc[0][0] : sc[0][1];
                    float e2a  = (quad & 1) ? sc[0][2] : sc[0][3];
                    float e0b  = (quad & 1) ? sc[1][0] : sc[1][1];
                    float e2b  = (quad & 1) ? sc[1][2] : sc[1][3];
                    float t0a  = __shfl_xor_sync(0xffffffffu, e0a, 1);
                    float t2a  = __shfl_xor_sync(0xffffffffu, e2a, 1);
                    float t0b  = __shfl_xor_sync(0xffffffffu, e0b, 1);
                    float t2b  = __shfl_xor_sync(0xffffffffu, e2b, 1);
                    float s01a = ((quad & 1) ? sc[0][1] : sc[0][0]) + t0a;
                    float s23a = ((quad & 1) ? sc[0][3] : sc[0][2]) + t2a;
                    float s01b = ((quad & 1) ? sc[1][1] : sc[1][0]) + t0b;
                    float s23b = ((quad & 1) ? sc[1][3] : sc[1][2]) + t2b;
                    float ea   = (quad & 2) ? s01a : s23a;
                    float eb   = (quad & 2) ? s01b : s23b;
                    float ta   = __shfl_xor_sync(0xffffffffu, ea, 2);
                    float tb   = __shfl_xor_sync(0xffffffffu, eb, 2);
                    prev_s[0]  = ((quad & 2) ? s23a : s01a) + ta;
                    prev_s[1]  = ((quad & 2) ? s23b : s01b) + tb;
                }
            }
            do_emit_fast(KSub - 1, prev_s);

            if (smem.cfg.is_tail && (((iter + 1) & 15) == 0) && iter + 1 < fast_it) {
                auto layout_t = make_layout();
#pragma unroll
                for (int q = 0; q < QM; ++q) {
                    int qi = qbase + q;
                    int tq = (smem.cfg.qt - pl.full_qt) * BQ + qi;
                    Key gc            = load_l2_u64(&layout_t.ctrl_ptr(tq, 0)->cut);
                    const Key prev_sk = smem.cut_sk[qi];
                    __syncwarp();
                    if (gc > prev_sk) {
                        if (lane == 0) smem.cut_sk[qi] = gc;
                        cut_sf[q] = unpack_score_cut(gc);
                    }
                    __syncwarp();
                    if constexpr (Source) {
                        if (((smem.cfg.dense_mask >> qi) & 1u) == 0u) {
                            Key gb            = load_l2_u64(&layout_t.ctrl_ptr(tq, 1)->cut);
                            const Key prev_bk = smem.cut_bk[qi];
                            __syncwarp();
                            if (gb > prev_bk) {
                                if (lane == 0) smem.cut_bk[qi] = gb;
                                cut_bf[q] = unpack_score_cut(gb);
                            }
                            __syncwarp();
                        }
                    }
                }
                __syncwarp();
            }

            const int cur_st = st;
            if (++st == Stages) st = 0;
            if (iter + 1 < fast_it) {
                if constexpr (Stages == 3) {
                    if (iter + 2 < fast_it) common::cp_wait<1>();
                    else common::cp_wait<0>();
                } else {
                    common::cp_wait<0>();
                }
            }
            // Every iter already needs a CTA barrier for k_codes reuse; fuse compaction check via
            // __syncthreads_or(over) at ZERO extra barrier cost -> gives +BK headroom in s_thr!
            bool over = false;
            if (iter + 1 < fast_it || fast_it < n_it) {
#pragma unroll
                for (int q = 0; q < QM; ++q) {
                    if (cnt_s[q] > smem.cfg.s_thr) over = true;
                    if constexpr (Source) {
                        if (((smem.cfg.dense_mask >> (qbase + q)) & 1u) == 0u &&
                            cnt_b[q] > smem.cfg.b_thr)
                            over = true;
                    }
                }
            }
            if (__syncthreads_or(over)) {
                static_assert(16 * kWBins * sizeof(int) <= sizeof(smem.k_codes[0]));
                int* wbins        = reinterpret_cast<int*>(smem.k_codes[cur_st]) + warp * kWBins;
                const int s_cap_t = a.slots.k + 64;
                // True lockstep compaction across all 16 warps (always strictly < s_thr so trigger always compacts!)
                const int s_eager = min(a.slots.k + 160, smem.cfg.s_thr - 1);
                const int b_cap_t = a.blocks.k + 128;
                const int b_eager = min(a.blocks.k + 256, smem.cfg.b_thr - 1);
                auto layout_c     = make_layout();
                const int is_t    = smem.cfg.is_tail;
                const int qt_c    = smem.cfg.qt;
                // Single unroll-1 compaction site using scalar select (NEVER dynamic array index!) -> ZERO local spills!
                constexpr int n_jobs = QM * (Source ? 2 : 1);
#pragma unroll 1
                for (int job = 0; job < n_jobs; ++job) {
                    const int q    = Source ? (job >> 1) : job;
                    const int kind = Source ? (job & 1) : 0;
                    const int qi   = qbase + q;
                    int cur_s      = (QM == 1 || q == 0) ? cnt_s[0] : cnt_s[QM - 1];
                    int cur_b      = 0;
                    if constexpr (Source) cur_b = (QM == 1 || q == 0) ? cnt_b[0] : cnt_b[QM - 1];
                    if (kind == 0) {
                        if (cur_s <= s_eager) continue;
                    } else {
                        if (((smem.cfg.dense_mask >> qi) & 1u) != 0u || cur_b <= b_eager)
                            continue;
                    }
                    Key* buf_p = (kind == 0)
                                     ? ((QM == 1) ? sbuf_0 : smem.sbuf_ptr[qi])
                                     : ((QM == 1) ? bbuf_0 : smem.bbuf_ptr[qi]);
                    int cur_n  = (kind == 0) ? cur_s : cur_b;
                    int tgt_k  = (kind == 0) ? a.slots.k : a.blocks.k;
                    int cap_t  = (kind == 0) ? s_cap_t : b_cap_t;
                    Key* cut_p = (kind == 0) ? &smem.cut_sk[qi] : &smem.cut_bk[qi];
                    Key gcut   = *cut_p;
                    int tq     = (qt_c - pl.full_qt) * BQ + qi;
                    if (is_t) {
                        Key gc = load_l2_u64(&layout_c.ctrl_ptr(tq, kind)->cut);
                        if (gc > gcut) gcut = gc;
                    }
                    CompactRes res = compact_warp_impl<kWBins, kCW>(buf_p, cur_n, tgt_k, cap_t, wbins, gcut);
                    if (res.bnd > gcut) gcut = res.bnd;
                    if (is_t && res.bnd != 0 && lane == 0)
                        atomic_max_key(&layout_c.ctrl_ptr(tq, kind)->cut, res.bnd);
                    const Key prev_cut = *cut_p;
                    __syncwarp();
                    if (gcut > prev_cut) {
                        if (lane == 0) *cut_p = gcut;
                        float cf = unpack_score_cut(gcut);
                        if (kind == 0) {
                            if (QM == 1 || q == 0) cut_sf[0] = cf;
                            else cut_sf[QM - 1] = cf;
                        } else if constexpr (Source) {
                            if (QM == 1 || q == 0) cut_bf[0] = cf;
                            else cut_bf[QM - 1] = cf;
                        }
                    }
                    __syncwarp();
                    if (kind == 0) {
                        if (QM == 1 || q == 0) cnt_s[0] = res.cnt;
                        else cnt_s[QM - 1] = res.cnt;
                    } else if constexpr (Source) {
                        if (QM == 1 || q == 0) cnt_b[0] = res.cnt;
                        else cnt_b[QM - 1] = res.cnt;
                    }
                }
                __syncthreads();
            }
        }
    }

    const int q_cnt_e = smem.cfg.q_cnt;
    const bool act_e  = (qbase < q_cnt_e);
    const int nq_w_e  = act_e ? min(QM, q_cnt_e - qbase) : 0;

    if (fast_it < n_it) {
        if (fast_it > 0 && lane == 0) {
#pragma unroll
            for (int q = 0; q < QM; ++q) {
                smem.cnt_s_all[qbase + q]  = cnt_s[q];
                smem.cut_sf_all[qbase + q] = cut_sf[q];
                if constexpr (Source) {
                    smem.cnt_b_all[qbase + q]  = cnt_b[q];
                    smem.cut_bf_all[qbase + q] = cut_bf[q];
                }
            }
        }
        __syncthreads();
        prefill_tail_iters_noinline<F, Source, BQ>(a, pl, smem, fast_it, n_it);
        __syncthreads();
        if (act_e) {
#pragma unroll
            for (int q = 0; q < QM; ++q) {
                if (QM > 1 && q >= nq_w_e) break;
                cnt_s[q] = smem.cnt_s_all[qbase + q];
                if constexpr (Source) cnt_b[q] = smem.cnt_b_all[qbase + q];
            }
        }
    }

    auto layout_ep      = make_layout();
    const int is_tail_e = smem.cfg.is_tail;
    const int base_q_e  = smem.cfg.base_q;
    if (!is_tail_e) {
        if constexpr (Source) {
            if (act_e && lane == 0) {
#pragma unroll
                for (int q = 0; q < QM; ++q) {
                    if (QM > 1 && q >= nq_w_e) break;
                    smem.cnt_b_all[qbase + q] = cnt_b[q];
                }
            }
        }
        Key* fin_sbuf[QM];
        if (act_e) {
#pragma unroll
            for (int q = 0; q < QM; ++q)
                fin_sbuf[q] = (q < nq_w_e) ? smem.sbuf_ptr[qbase + q] : nullptr;
        }
        __syncthreads();
        Key* w_keys = reinterpret_cast<Key*>(raw_smem) + warp * 512;
        int* wbins  = reinterpret_cast<int*>(raw_smem + 16 * 512 * sizeof(Key)) + warp * 256;
        if (act_e) {
#pragma unroll
            for (int q = 0; q < QM; ++q) {
                if (QM > 1 && q >= nq_w_e) break;
                const int qi = qbase + q;
                if (smem.vis_q[qi] > 0) {
                    prefill_finish_slots_warp_noinline(fin_sbuf[q], cnt_s[q], smem.cut_sk[qi],
                                                       w_keys, wbins, a.slots.row(base_q_e + qi));
                }
            }
        }
        if constexpr (Source) {
            __syncthreads();
            const int ps      = smem.cfg.pool_slot;
            const unsigned dm = smem.cfg.dense_mask;
            if (!a.blocks.keys) {
                const int pair_id = warp >> 1;
                int* b_ids        = reinterpret_cast<int*>(raw_smem) + pair_id * 2048;
                int* b_wbins      = reinterpret_cast<int*>(raw_smem + 8 * 2048 * sizeof(int)) +
                                    pair_id * 128;
                for (int qi = pair_id; qi < q_cnt_e; qi += 8) {
                    if (smem.vis_q[qi] <= 0 || ((dm >> qi) & 1u) != 0u) continue;
                    prefill_finish_blocks_ids_2w_noinline(
                        layout_ep.pool_bbuf(ps, qi), smem.cnt_b_all[qi], smem.cut_bk[qi], b_ids,
                        b_wbins, pair_id, a.blocks.row(base_q_e + qi));
                }
            } else {
                if (warp < 4) {
                    Key* b_keys  = reinterpret_cast<Key*>(raw_smem) + warp * 2048;
                    int* b_wbins = reinterpret_cast<int*>(raw_smem + 4 * 2048 * sizeof(Key)) +
                                   warp * 128;
                    for (int qi = warp; qi < q_cnt_e; qi += 4) {
                        if (smem.vis_q[qi] <= 0 || ((dm >> qi) & 1u) != 0u) continue;
                        prefill_finish_blocks_keys_warp_noinline(
                            layout_ep.pool_bbuf(ps, qi), smem.cnt_b_all[qi], smem.cut_bk[qi],
                            b_keys, b_wbins, a.blocks.row(base_q_e + qi));
                    }
                }
            }
        }
        if (pl.pool_ctas < pl.full_qt) {
            __syncthreads();
            if (tid == 0) {
                const int ps = smem.cfg.pool_slot;
                __threadfence();
                atomicOr(&layout_ep.pool_mask[ps >> 5], 1u << (ps & 31));
            }
        }
    } else {
        Key* fin_sbuf[QM];
        Key* fin_bbuf[Source ? QM : 1]{};
        if (act_e) {
#pragma unroll
            for (int q = 0; q < QM; ++q) {
                fin_sbuf[q] = (q < nq_w_e) ? smem.sbuf_ptr[qbase + q] : nullptr;
                if constexpr (Source)
                    fin_bbuf[q] = (q < nq_w_e) ? smem.bbuf_ptr[qbase + q] : nullptr;
            }
        }
        __syncthreads();
        int* my_h10       = reinterpret_cast<int*>(raw_smem) + warp * kHist10Bins;
        const int qt_e    = smem.cfg.qt;
        const int sp_e    = smem.cfg.split;
        const unsigned dm = smem.cfg.dense_mask;
        if (act_e) {
#pragma unroll
            for (int q = 0; q < QM; ++q) {
                if (QM > 1 && q >= nq_w_e) break;
                const int qi = qbase + q;
                if (smem.vis_q[qi] <= 0) continue;
                const int tq = (qt_e - pl.full_qt) * BQ + qi;
                prefill_tail_hist_warp_noinline(fin_sbuf[q], cnt_s[q], my_h10,
                                                layout_ep.hist10_ptr(tq, 0),
                                                layout_ep.scnt_ptr(tq, 0) + sp_e);
                if constexpr (Source) {
                    if (((dm >> qi) & 1u) == 0u)
                        prefill_tail_hist_warp_noinline(fin_bbuf[q], cnt_b[q], my_h10,
                                                        layout_ep.hist10_ptr(tq, 1),
                                                        layout_ep.scnt_ptr(tq, 1) + sp_e);
                }
            }
        }
    }
    __syncthreads();
    if (!tid) pdl::trigger_dependents();
}

// ============================================================================
// Filtered Level-2 (L24/28/32/36) Union-Tile K-Sharing MMA Indexer (BQ=16, 512 thr):
//   - On-the-fly 16-way sorted merge in Warp 0 -> loads each unique K block ONCE!
//   - 3-buffered union descriptors (u_blk/u_mask) + 2-stage cp.async.cg.L2::128B
//   - Q-in-registers ping-pong MMA (identical compute core to FP8/MX16 prefill!)
//   - Exact binary-search SplitK partition on sorted lists + safe unsorted fallback
//   - Full CP (cp=1,2,4) ownership filtering inside merge (zero wasted K loads!)
// ============================================================================

template <Format F>
struct alignas(16) L24Buf {
    static constexpr int Bytes      = Tile<F>::bytes;
    static constexpr int ScaleBytes = (F == mx) ? 4 : 1;
    static constexpr int BK         = 256;
    static constexpr int Blks       = 32;

    alignas(16) Byte k_codes[2][BK][Bytes];
    alignas(16) Byte k_scales[2][BK * ScaleBytes];
    alignas(16) float w_smem[F == mx ? 16 : 1][F == mx ? 32 : 1];
    alignas(16) unsigned sb_smem[F == mx ? 16 : 1][F == mx ? 32 : 1];
    alignas(16) int u_blk[16][Blks];
    alignas(16) std::uint16_t u_mask[16][Blks];
    alignas(16) int u_cnt[16];
    alignas(16) int m_pos_s[16][16];
    alignas(16) int m_end_s[16][16];
    alignas(16) int b_list_s[16];
    alignas(16) Byte epilogue_pad[(is_fp8_code(F)) ? (11 * 1024) : (38 * 1024)];
    // Tail metadata strictly above 81,920 B (never clobbered by 16-warp finish / hist10!)
    alignas(16) PfCfg cfg;
    alignas(16) Key* sbuf_ptr[16];
    alignas(16) int vis_q[16];
    alignas(16) int q_len[16];
    alignas(16) int q_lo[16];
    alignas(16) int q_hi[16];
    alignas(16) Key cut_sk[16];
    alignas(16) int is_sorted;
};

template <Format F>
__global__ __launch_bounds__(kPfThreads, 1) void prefill_l24_mma_kernel(Index a, PrefillPlan pl) {
    constexpr int BQ     = 16;
    constexpr int BK     = L24Buf<F>::BK;
    constexpr int Blks   = L24Buf<F>::Blks;
    constexpr int Bytes  = Tile<F>::bytes;
    constexpr int Steps  = Tile<F>::steps;
    constexpr int kWBins = (is_fp8_code(F)) ? 512 : 256;
    constexpr int kCW    = (is_fp8_code(F)) ? 8 : 4;

    using BufT = L24Buf<F>;
    static_assert(sizeof(BufT) <= 101376, "L24Buf exceeds sm_121a 101376B opt-in SMEM");
    static_assert(sizeof(BufT::k_codes) >= BQ * 32 * Bytes,
                  "L24 k_codes scratch too small for Q-in-registers prologue");
    static_assert(offsetof(BufT, cfg) >= 16 * 512 * sizeof(Key) + 16 * 256 * sizeof(int),
                  "L24Buf metadata overlaps 16-warp slot finish buffer");
    static_assert(offsetof(BufT, cfg) >= 16 * kHist10Bins * sizeof(int),
                  "L24Buf metadata overlaps 16-warp tail hist10 buffer");

    extern __shared__ Byte raw_smem[];
    auto& smem = *reinterpret_cast<BufT*>(raw_smem);

    const bool is_tail_init = (int(blockIdx.x) >= pl.full_qt);
    const int qt_init =
        is_tail_init ? (pl.full_qt + ((int(blockIdx.x) - pl.full_qt) % pl.tail_qt)) : int(blockIdx.x);
    const int split_init = is_tail_init ? ((int(blockIdx.x) - pl.full_qt) / pl.tail_qt) : 0;
    if (qt_init >= pl.n_qtiles) return;

    const int seq_init     = a.b.cu ? 0 : (qt_init / pl.per_seq);
    const int t0_init      = a.b.cu ? (qt_init * BQ) : ((qt_init % pl.per_seq) * BQ);
    const int seq_len_init = a.b.cu ? a.b.n : a.b.t;
    const int q_cnt_init   = min(BQ, seq_len_init - t0_init);
    const int base_q_init  = a.b.cu ? t0_init : (seq_init * a.b.t + t0_init);
    const int tid          = threadIdx.x;
    const int warp         = tid >> 5;
    const int lane         = tid & 31;
    const int r_in_b       = lane >> 2;
    const int quad         = lane & 3;
    const bool act_w       = (warp < q_cnt_init);

    if (warp == 0) {
        if (lane < BQ) {
            int q  = lane < q_cnt_init ? (base_q_init + lane) : -1;
            int v  = q >= 0 ? a.visible(q) : 0;
            int nq = v > 0 ? a.length(q, v) : 0;
            smem.vis_q[lane]  = nq > 0 ? v : 0;
            smem.q_len[lane]  = nq > 0 ? min(nq, a.blocks.k) : 0;
            smem.q_lo[lane]   = 0;
            smem.q_hi[lane]   = 0;
            smem.cut_sk[lane] = 0;
        }
        if (lane == 0) {
            smem.cfg.qt      = qt_init;
            smem.cfg.split   = split_init;
            smem.cfg.q_cnt   = q_cnt_init;
            smem.cfg.base_q  = base_q_init;
            smem.cfg.seq     = seq_init;
            smem.cfg.row     = a.b.rows[seq_init];
            smem.cfg.is_tail = is_tail_init ? 1 : 0;
        }
    }
    __syncthreads();

    int max_vis_init = 0, max_n_init = 0, ref_qi = 0, ref_len = 0;
    for (int qi = 0; qi < q_cnt_init; ++qi) {
        int v = smem.vis_q[qi];
        if (v > max_vis_init) max_vis_init = v;
        if (v > 0) {
            int nq = a.length(base_q_init + qi, v);
            if (nq > max_n_init) max_n_init = nq;
            int cl = smem.q_len[qi];
            if (cl > ref_len) {
                ref_len = cl;
                ref_qi  = qi;
            }
        }
    }
    if (!max_vis_init || !max_n_init || !ref_len) {
        if (!split_init) {
            for (int qi = 0; qi < q_cnt_init; ++qi)
                clear_selection_n<kPfThreads>(a.slots.row(base_q_init + qi));
            if (!tid) pdl::trigger_dependents();
        }
        return;
    }

    const int fan_init = is_tail_init ? prefill_fanout(max_n_init, pl.tail_sp) : 1;
    if (split_init >= fan_init) return;

    if (!split_init) {
        for (int qi = 0; qi < q_cnt_init; ++qi) {
            if (!smem.vis_q[qi] || !smem.q_len[qi])
                clear_selection_n<kPfThreads>(a.slots.row(base_q_init + qi));
        }
    }

    pdl::wait_for_dependencies();

    auto make_layout = [&]() {
        return PrefillLayout::make(a.partial, pl.bq, pl.pool_ctas, pl.full_qt, pl.tail_qt,
                                   pl.tail_sp, false, pl.max_r, pl.full_scap, pl.full_bcap,
                                   pl.tail_scap, pl.tail_bcap);
    };

    // Parallel strictly-ascending sorted check across all active warps (<0.2 us!)
    bool bad_sort = false;
    if (act_w) {
        const int len_w  = smem.q_len[warp];
        const int* fq_w  = a.filter + size_t(base_q_init + warp) * a.blocks.k;
        for (int i = lane; i < len_w; i += 32) {
            int g = fq_w[i];
            if (g < 0 || (i + 1 < len_w && g >= fq_w[i + 1])) bad_sort = true;
        }
    }
    const bool sorted = !__syncthreads_or(bad_sort);
    if (tid == 0) smem.is_sorted = sorted ? 1 : 0;

    // If unsorted and split > 0, emit scnt=0 (if tail) and return cleanly!
    if (!sorted && split_init > 0) {
        if (is_tail_init && act_w && lane == 0 && smem.vis_q[warp] > 0) {
            auto layout_z = make_layout();
            int tq        = (qt_init - pl.full_qt) * BQ + warp;
            store_retained_u32(layout_z.scnt_ptr(tq, 0) + split_init, 0,
                               common::l2_retained_policy());
        }
        __syncthreads();
        if (!tid) pdl::trigger_dependents();
        return;
    }

    // Partition CTA's [lo_g, hi_g) into 16 disjoint sub-ranges -> ALL 16 WARPS MERGE IN PARALLEL!
    // Each warp w owns sub-range w; lanes 0..15 of warp w each binary-search 1 query in parallel!
    {
        const int* ref_f = a.filter + size_t(base_q_init + ref_qi) * a.blocks.k;
        const int lo_g =
            (!sorted || fan_init <= 1 || split_init == 0)
                ? 0
                : ref_f[(size_t(ref_len) * split_init) / fan_init];
        const int hi_g =
            (!sorted || fan_init <= 1 || split_init + 1 == fan_init)
                ? 0x7fffffff
                : ref_f[(size_t(ref_len) * (split_init + 1)) / fan_init];
        const int q_lo_ref =
            (!sorted || fan_init <= 1) ? 0 : int((size_t(ref_len) * split_init) / fan_init);
        const int q_hi_ref =
            (!sorted || fan_init <= 1) ? ref_len : int((size_t(ref_len) * (split_init + 1)) / fan_init);
        const int sub_span = q_hi_ref - q_lo_ref;

        if (lane < 16) {
            if (sorted) {
                int sub_lo_g, sub_hi_g;
                if (sub_span <= 0) {
                    sub_lo_g = (warp == 0) ? lo_g : hi_g;
                    sub_hi_g = hi_g;
                } else {
                    sub_lo_g = (warp == 0) ? lo_g : ref_f[q_lo_ref + (sub_span * warp) / 16];
                    sub_hi_g = (warp == 15) ? hi_g : ref_f[q_lo_ref + (sub_span * (warp + 1)) / 16];
                }
                if (lane < q_cnt_init && sub_lo_g < sub_hi_g) {
                    const int len_l = smem.q_len[lane];
                    const int* fq_l = a.filter + size_t(base_q_init + lane) * a.blocks.k;
                    auto lb         = [&](int target) {
                        int lo = 0, hi = len_l;
                        while (lo < hi) {
                            int mid = (lo + hi) >> 1;
                            if (fq_l[mid] < target) lo = mid + 1;
                            else hi = mid;
                        }
                        return lo;
                    };
                    smem.m_pos_s[warp][lane] = lb(sub_lo_g);
                    smem.m_end_s[warp][lane] = lb(sub_hi_g);
                } else {
                    smem.m_pos_s[warp][lane] = 0;
                    smem.m_end_s[warp][lane] = 0;
                }
            } else {
                // Unsorted fallback: warp w scans query w directly (16-warp parallel!)
                smem.m_pos_s[warp][lane] = 0;
                smem.m_end_s[warp][lane] = (lane == 0 && warp < q_cnt_init) ? smem.q_len[warp] : 0;
            }
        }
    }

    if (tid == 0) {
        int scap_i       = int(is_tail_init ? pl.tail_scap : pl.full_scap);
        smem.cfg.max_vis = max_vis_init;
        smem.cfg.s_thr   = scap_i - BK;
        if (!is_tail_init) {
            if (pl.pool_ctas >= pl.full_qt) {
                smem.cfg.pool_slot = qt_init;
            } else {
                auto layout_acq = make_layout();
                int got         = -1;
                while (got < 0) {
                    for (int w = 0; w < 4 && got < 0; ++w) {
                        unsigned m = atomicAdd(&layout_acq.pool_mask[w], 0u);
                        while (m) {
                            int bit       = __ffs(int(m)) - 1;
                            unsigned prev = atomicAnd(&layout_acq.pool_mask[w], ~(1u << bit));
                            if (prev & (1u << bit)) {
                                got = w * 32 + bit;
                                break;
                            }
                            m = prev;
                        }
                    }
                }
                smem.cfg.pool_slot = got;
            }
        } else {
            smem.cfg.pool_slot = 0;
        }
    }

    if constexpr (F == mx) {
        const unsigned* qs_base =
            reinterpret_cast<const unsigned*>(a.q.codes + size_t(a.b.n) * 32 * 64);
        const int tot_ws = q_cnt_init * 32;
        for (int i = tid; i < tot_ws; i += kPfThreads) {
            int qi              = i >> 5;
            int h               = i & 31;
            smem.w_smem[qi][h]  = a.q.coeff[size_t(base_q_init + qi) * 32 + h];
            smem.sb_smem[qi][h] = qs_base[size_t(base_q_init + qi) * 32 + h];
        }
    }
    __syncthreads();

    if (warp == 0 && lane < BQ) {
        auto layout_init    = make_layout();
        int qm              = min(lane, smem.cfg.q_cnt - 1);
        int tq              = (smem.cfg.qt - pl.full_qt) * BQ + qm;
        smem.sbuf_ptr[lane] = smem.cfg.is_tail ? layout_init.tail_sbuf(tq, smem.cfg.split)
                                               : layout_init.pool_sbuf(smem.cfg.pool_slot, qm);
    }

    // Load Q into smem.k_codes temp scratch and pull into q_reg[4][Steps][2]!
    Byte* q_tmp = &smem.k_codes[0][0][0];
    {
        constexpr int chunks_per_q = (32 * Bytes) / 16;
        constexpr int vecs_per_row = Bytes / 16;
        for (int qi = 0; qi < q_cnt_init; ++qi) {
            const Byte* srcq = a.q.codes + size_t(base_q_init + qi) * 32 * Bytes;
            Byte* dstq       = q_tmp + qi * 32 * Bytes;
            for (int c = tid; c < chunks_per_q; c += kPfThreads) {
                int h   = c / vecs_per_row;
                int col = (c % vecs_per_row) * 16;
                *reinterpret_cast<uint4*>(dstq + h * Bytes + swizzle_col16<F>(h, col)) =
                    *reinterpret_cast<const uint4*>(srcq + h * Bytes + col);
            }
        }
    }
    __syncthreads();

    unsigned q_reg[4][Steps][2]{};
    if (act_w) {
        const unsigned qb = common::smem_addr(q_tmp + warp * 32 * Bytes);
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const int hr      = hh * 8 + (lane & 7);
            const unsigned q0 = unsigned(hr * Bytes + swizzle_col16<F>(hr, ((lane >> 3) & 1) << 4));
#pragma unroll
            for (int z = 0; z < Steps; ++z) {
                common::ldmatrix_x2(q_reg[hh][z][0], q_reg[hh][z][1], qb + (q0 ^ unsigned(z * 32)));
            }
        }
    }
    __syncthreads();

    float2 w_r[is_fp8_code(F) ? 4 : 1]{};
    if constexpr (is_fp8_code(F)) {
        if (act_w) {
            const float* cq = a.q.coeff + size_t(base_q_init + warp) * 32;
#pragma unroll
            for (int h = 0; h < 4; ++h) w_r[h] = *reinterpret_cast<const float2*>(cq + h * 8 + quad * 2);
        }
    }

    // 16-warp-parallel union batch builder: each warp merges its own sub-range into u_blk[warp][0..31]
    // producing up to 512 union blocks (16 full K-tiles!) per parallel sync (<1 us -> 0 merge in MMA loop!)
    auto fill_all_unions = [&]() {
        if (sorted) {
            int cnt = 0;
            if (lane < 16) {
                int pos         = smem.m_pos_s[warp][lane];
                const int end   = smem.m_end_s[warp][lane];
                const int* fq_l = (lane < q_cnt_init)
                                      ? (a.filter + size_t(base_q_init + lane) * a.blocks.k)
                                      : nullptr;
                int cur         = 0x7fffffff;
                auto adv        = [&]() {
                    while (pos < end) {
                        int g = fq_l[pos++];
                        if (g >= 0 && a.p.owned(unsigned(g) * 8)) {
                            cur = g;
                            return;
                        }
                    }
                    cur = 0x7fffffff;
                };
                if (pos < end) adv();
#pragma unroll 1
                for (int bi = 0; bi < Blks; ++bi) {
                    int mg = cur;
#pragma unroll
                    for (int d = 1; d <= 8; d <<= 1) mg = min(mg, __shfl_xor_sync(0xffffu, mg, d));
                    if (mg == 0x7fffffff) break;
                    unsigned mask = __ballot_sync(0xffffu, cur == mg);
                    if (lane == 0) {
                        smem.u_blk[warp][bi]  = mg;
                        smem.u_mask[warp][bi] = static_cast<std::uint16_t>(mask);
                    }
                    cnt = bi + 1;
                    if (cur == mg) adv();
                }
                // Roll back 1 if `cur` is unconsumed (cur != 0x7fffffff -> pos already incremented past cur!)
                smem.m_pos_s[warp][lane] = (cur != 0x7fffffff) ? (pos - 1) : end;
            }
            if (lane == 0) smem.u_cnt[warp] = cnt;
        } else if (lane == 0) {
            int cnt = 0;
            if (warp < q_cnt_init) {
                int pos         = smem.m_pos_s[warp][0];
                const int end   = smem.m_end_s[warp][0];
                const int* fq_u = a.filter + size_t(base_q_init + warp) * a.blocks.k;
                while (cnt < Blks && pos < end) {
                    int g = fq_u[pos++];
                    if (g >= 0 && a.p.owned(unsigned(g) * 8)) {
                        smem.u_blk[warp][cnt]  = g;
                        smem.u_mask[warp][cnt] = static_cast<std::uint16_t>(1u << warp);
                        ++cnt;
                    }
                }
                smem.m_pos_s[warp][0] = pos;
            }
            smem.u_cnt[warp] = cnt;
        }
    };

    const int row     = smem.cfg.row;
    const int max_vis = smem.cfg.max_vis;

    auto issue_k_l24 = [&](int kbuf, int ub) {
        const int cnt = smem.u_cnt[ub];
        if constexpr (F == mx) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int bi      = p * 16 + warp;
                const int g       = (bi < cnt) ? smem.u_blk[ub][bi] : -1;
                const int r       = bi * 8 + r_in_b;
                const int col     = quad << 4;
                const int j       = g * 8 + r_in_b;
                const bool ok     = (g >= 0 && j < max_vis);
                const size_t pg   = ok ? a.p.offset(row, unsigned(j)) : 0;
                const unsigned sl = ok ? a.p.slot(unsigned(j)) : 0;
                cp_async_cg_l2_128b_zfill(&smem.k_codes[kbuf][r][swizzle_col16<mx>(r, col)],
                                          a.p.codes + pg + sl * 64 + col, ok ? 16 : 0);
            }
            if (lane < 4) {
                const int idx      = warp * 4 + lane;
                const int s_bi     = idx >> 1;
                const int half     = idx & 1;
                const int sg       = (s_bi < cnt) ? smem.u_blk[ub][s_bi] : -1;
                const int sj       = sg * 8 + half * 4;
                const int vb       = (sg >= 0 && sj < max_vis) ? min(16, 4 * (max_vis - sj)) : 0;
                const size_t spg   = (vb > 0) ? a.p.offset(row, unsigned(sj)) : 0;
                const unsigned ssl = (vb > 0) ? a.p.slot(unsigned(sj)) : 0;
                cp_async_cg_l2_128b_zfill(&smem.k_scales[kbuf][s_bi * 32 + half * 16],
                                          a.p.scales + spg + ssl * 4, vb);
            }
        } else {
            const int r_in_blk = ((warp & 1) << 2) + (lane >> 3);
            const int col      = (lane & 7) << 4;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int bi      = p * 8 + (warp >> 1);
                const int g       = (bi < cnt) ? smem.u_blk[ub][bi] : -1;
                const int r       = bi * 8 + r_in_blk;
                const int j       = g * 8 + r_in_blk;
                const bool ok     = (g >= 0 && j < max_vis);
                const size_t pg   = ok ? a.p.offset(row, unsigned(j)) : 0;
                const unsigned sl = ok ? a.p.slot(unsigned(j)) : 0;
                cp_async_cg_l2_128b_zfill(&smem.k_codes[kbuf][r][swizzle_col16<fp8>(r, col)],
                                          a.p.codes + pg + sl * 128 + col, ok ? 16 : 0);
            }
            if constexpr (has_fp8_k_scale(F)) {
                if (lane < 4) {
                    const int idx      = warp * 4 + lane;
                    const int sbi      = idx >> 1;
                    const int half     = idx & 1;
                    const int sg       = (sbi < cnt) ? smem.u_blk[ub][sbi] : -1;
                    const int sj       = sg * 8 + half * 4;
                    const int vb       = (sg >= 0 && sj < max_vis) ? min(4, max_vis - sj) : 0;
                    const size_t spg   = (vb > 0) ? a.p.offset(row, unsigned(sj)) : 0;
                    const unsigned ssl = (vb > 0) ? a.p.slot(unsigned(sj)) : 0;
                    common::cp_async_zfill<4>(&smem.k_scales[kbuf][sbi * 8 + half * 4],
                                              a.p.scales + spg + ssl, vb);
                }
            }
        }
        common::cp_commit();
    };

    const unsigned k_base0 = common::smem_addr(&smem.k_codes[0][0][0]);
    const int kc0          = (lane >> 4) << 4;
    const unsigned k_off0  = unsigned((lane & 15) * Bytes + swizzle_col16<F>(lane & 15, kc0));
    const unsigned k_off1 =
        unsigned((16 + (lane & 15)) * Bytes + swizzle_col16<F>(16 + (lane & 15), kc0));
    const unsigned lm = lanemask_lt_u32();
    Key* const sbuf_0 = act_w ? smem.sbuf_ptr[warp] : nullptr;
    const int vis_w   = act_w ? smem.vis_q[warp] : 0;
    int cnt_s         = 0;
    float cut_sf      = -CUDART_INF_F;

    auto reduce_scatter4 = [&](float v0, float v1, float v2, float v3) -> float {
        float e0    = (quad & 1) ? v0 : v1;
        float t0    = __shfl_xor_sync(0xffffffffu, e0, 1);
        float sum01 = ((quad & 1) ? v1 : v0) + t0;
        float e2    = (quad & 1) ? v2 : v3;
        float t2    = __shfl_xor_sync(0xffffffffu, e2, 1);
        float sum23 = ((quad & 1) ? v3 : v2) + t2;
        float e     = (quad & 2) ? sum01 : sum23;
        float t     = __shfl_xor_sync(0xffffffffu, e, 2);
        return ((quad & 2) ? sum23 : sum01) + t;
    };

    int iter_idx = 0;
#pragma unroll 1
    for (;;) {
        fill_all_unions();
        __syncthreads();

        if (tid == 0) {
            int nb_i = 0;
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                if (smem.u_cnt[b] > 0) smem.b_list_s[nb_i++] = b;
            }
            smem.cfg.hi = nb_i;
        }
        __syncthreads();
        const int nb = smem.cfg.hi;
        if (nb == 0) break;

        issue_k_l24(0, smem.b_list_s[0]);
        common::cp_wait<0>();
        __syncthreads();

        int kbuf = 0;
#pragma unroll 1
        for (int bi = 0; bi < nb; ++bi) {
            const int ub      = smem.b_list_s[bi];
            const int cur_cnt = smem.u_cnt[ub];
            const bool has_nx = (bi + 1 < nb);
            if (has_nx) issue_k_l24(kbuf ^ 1, smem.b_list_s[bi + 1]);

            if (act_w && vis_w > 0) {
                const unsigned kb_buf = k_base0 + unsigned(kbuf * sizeof(smem.k_codes[0]));
                const int n_ks        = (cur_cnt + 3) >> 2;
                float prev_s          = 0.f;

                auto do_emit_l24 = [&](int ks_e, float s_val) {
                    const int b_idx = ks_e * 4 + quad;
                    float s         = s_val;
                    if constexpr (has_fp8_k_scale(F)) {
                        s *= common::ue8m0_to_float(
                            smem.k_scales[kbuf][ks_e * 32 + quad * 8 + r_in_b]);
                    }
                    const bool want =
                        (b_idx < cur_cnt) && (((smem.u_mask[ub][b_idx] >> warp) & 1u) != 0u);
                    const int j       = want ? (smem.u_blk[ub][b_idx] * 8 + r_in_b) : vis_w;
                    const bool pass   = want && (j < vis_w) && (s >= cut_sf);
                    const unsigned bm = __ballot_sync(0xffffffffu, pass);
                    if (bm) {
                        const int off = cnt_s;
                        cnt_s         = off + __popc(bm);
                        if (pass) sbuf_0[off + __popc(bm & lm)] = pack(s, unsigned(j));
                    }
                };

#pragma unroll 1
                for (int ks = 0; ks < n_ks; ++ks) {
                    const unsigned kb = kb_buf + unsigned(ks * 32 * Bytes);
                    float acc[4][2][4]{};
                    float sc[4]{};
                    unsigned sa0_0 = 0, sa1_0 = 0, sa0_1 = 0, sa1_1 = 0;
                    if constexpr (F == mx) {
                        int s_off = ks * 32 + r_in_b + (lane & 1) * 8;
                        sa0_0     = common::load_vec<unsigned>(&smem.k_scales[kbuf][4 * (0 + s_off)]);
                        sa1_0     = common::load_vec<unsigned>(&smem.k_scales[kbuf][4 * (16 + s_off)]);
                        sa0_1     = sa0_0 >> 16;
                        sa1_1     = sa1_0 >> 16;
                    }
                    auto accum_h1 = [&](int hh) {
                        float2 w;
                        if constexpr (is_fp8_code(F)) w = w_r[hh];
                        else w = *reinterpret_cast<const float2*>(&smem.w_smem[warp][hh * 8 + quad * 2]);
                        sc[0] = fmaf(w.x, fmaxf(0.f, acc[hh][0][0]), sc[0]);
                        sc[0] = fmaf(w.y, fmaxf(0.f, acc[hh][0][1]), sc[0]);
                        sc[1] = fmaf(w.x, fmaxf(0.f, acc[hh][0][2]), sc[1]);
                        sc[1] = fmaf(w.y, fmaxf(0.f, acc[hh][0][3]), sc[1]);
                        sc[2] = fmaf(w.x, fmaxf(0.f, acc[hh][1][0]), sc[2]);
                        sc[2] = fmaf(w.y, fmaxf(0.f, acc[hh][1][1]), sc[2]);
                        sc[3] = fmaf(w.x, fmaxf(0.f, acc[hh][1][2]), sc[3]);
                        sc[3] = fmaf(w.y, fmaxf(0.f, acc[hh][1][3]), sc[3]);
                    };
#pragma unroll
                    for (int z = 0; z < Steps - 1; ++z) {
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + (k_off0 ^ unsigned(z * 32)));
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + (k_off1 ^ unsigned(z * 32)));
#pragma unroll
                        for (int hh = 0; hh < 4; ++hh) {
                            if constexpr (is_fp8_code(F)) {
                                mma_fp8_e4m3_fast(acc[hh][0][0], acc[hh][0][1], acc[hh][0][2],
                                                  acc[hh][0][3], k0x, k0y, k0u, k0v,
                                                  q_reg[hh][z][0], q_reg[hh][z][1]);
                                mma_fp8_e4m3_fast(acc[hh][1][0], acc[hh][1][1], acc[hh][1][2],
                                                  acc[hh][1][3], k1x, k1y, k1u, k1v,
                                                  q_reg[hh][z][0], q_reg[hh][z][1]);
                            } else {
                                unsigned sb0 = smem.sb_smem[warp][hh * 8 + r_in_b];
                                mma_mx(acc[hh][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                       make_uint2(q_reg[hh][0][0], q_reg[hh][0][1]), sa0_0, sb0);
                                mma_mx(acc[hh][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                       make_uint2(q_reg[hh][0][0], q_reg[hh][0][1]), sa1_0, sb0);
                            }
                        }
                        if (z == 0 && ks > 0) do_emit_l24(ks - 1, prev_s);
                    }
                    {
                        constexpr int z = Steps - 1;
                        unsigned k0x, k0y, k0u, k0v, k1x, k1y, k1u, k1v;
                        common::ldmatrix_x4(k0x, k0y, k0u, k0v, kb + (k_off0 ^ unsigned(z * 32)));
                        common::ldmatrix_x4(k1x, k1y, k1u, k1v, kb + (k_off1 ^ unsigned(z * 32)));
#pragma unroll
                        for (int hh = 0; hh < 4; ++hh) {
                            if constexpr (is_fp8_code(F)) {
                                mma_fp8_e4m3_fast(acc[hh][0][0], acc[hh][0][1], acc[hh][0][2],
                                                  acc[hh][0][3], k0x, k0y, k0u, k0v,
                                                  q_reg[hh][z][0], q_reg[hh][z][1]);
                                mma_fp8_e4m3_fast(acc[hh][1][0], acc[hh][1][1], acc[hh][1][2],
                                                  acc[hh][1][3], k1x, k1y, k1u, k1v,
                                                  q_reg[hh][z][0], q_reg[hh][z][1]);
                            } else {
                                unsigned sb0 = smem.sb_smem[warp][hh * 8 + r_in_b] >> 16;
                                mma_mx(acc[hh][0], make_uint2(k0x, k0u), make_uint2(k0y, k0v),
                                       make_uint2(q_reg[hh][1][0], q_reg[hh][1][1]), sa0_1, sb0);
                                mma_mx(acc[hh][1], make_uint2(k1x, k1u), make_uint2(k1y, k1v),
                                       make_uint2(q_reg[hh][1][0], q_reg[hh][1][1]), sa1_1, sb0);
                            }
                            if (hh > 0) accum_h1(hh - 1);
                        }
                        accum_h1(3);
                    }
                    prev_s = reduce_scatter4(sc[0], sc[1], sc[2], sc[3]);
                }
                do_emit_l24(n_ks - 1, prev_s);
            }

            if (smem.cfg.is_tail && (((iter_idx + 1) & 15) == 0) && act_w && vis_w > 0) {
                auto layout_t = make_layout();
                int tq        = (smem.cfg.qt - pl.full_qt) * BQ + warp;
                Key gc            = load_l2_u64(&layout_t.ctrl_ptr(tq, 0)->cut);
                const Key prev_sk = smem.cut_sk[warp];
                __syncwarp();
                if (gc > prev_sk) {
                    if (lane == 0) smem.cut_sk[warp] = gc;
                    cut_sf = unpack_score_cut(gc);
                }
                __syncwarp();
            }
            if (has_nx) common::cp_wait<0>();
            bool over = (act_w && vis_w > 0 && cnt_s > smem.cfg.s_thr);
            if (__syncthreads_or(over)) {
                int* wbins        = reinterpret_cast<int*>(smem.k_codes[kbuf]) + warp * kWBins;
                const int s_cap_t = a.slots.k + 64;
                const int s_eager = min(a.slots.k + 160, smem.cfg.s_thr - 1);
                auto layout_c     = make_layout();
                const int is_t    = smem.cfg.is_tail;
                const int qt_c    = smem.cfg.qt;
                if (act_w && vis_w > 0 && cnt_s > s_eager) {
                    Key gcut = smem.cut_sk[warp];
                    int tq   = (qt_c - pl.full_qt) * BQ + warp;
                    if (is_t) {
                        Key gc = load_l2_u64(&layout_c.ctrl_ptr(tq, 0)->cut);
                        if (gc > gcut) gcut = gc;
                    }
                    CompactRes res = compact_warp_impl<kWBins, kCW>(sbuf_0, cnt_s, a.slots.k,
                                                                    s_cap_t, wbins, gcut);
                    if (res.bnd > gcut) gcut = res.bnd;
                    if (is_t && res.bnd != 0 && lane == 0)
                        atomic_max_key(&layout_c.ctrl_ptr(tq, 0)->cut, res.bnd);
                    const Key prev_sk = smem.cut_sk[warp];
                    __syncwarp();
                    if (gcut > prev_sk) {
                        if (lane == 0) smem.cut_sk[warp] = gcut;
                        cut_sf = unpack_score_cut(gcut);
                    }
                    __syncwarp();
                    cnt_s = res.cnt;
                }
                __syncthreads();
            }
            kbuf ^= 1;
            ++iter_idx;
        }
    }

    auto layout_ep      = make_layout();
    const int is_tail_e = smem.cfg.is_tail;
    const int base_q_e  = smem.cfg.base_q;
    __syncthreads();
    if (!is_tail_e) {
        Key* w_keys = reinterpret_cast<Key*>(raw_smem) + warp * 512;
        int* wbins  = reinterpret_cast<int*>(raw_smem + 16 * 512 * sizeof(Key)) + warp * 256;
        if (act_w && vis_w > 0 && smem.q_len[warp] > 0) {
            prefill_finish_slots_warp_noinline(sbuf_0, cnt_s, smem.cut_sk[warp], w_keys, wbins,
                                               a.slots.row(base_q_e + warp));
        }
        if (pl.pool_ctas < pl.full_qt) {
            __syncthreads();
            if (tid == 0) {
                const int ps = smem.cfg.pool_slot;
                __threadfence();
                atomicOr(&layout_ep.pool_mask[ps >> 5], 1u << (ps & 31));
            }
        }
    } else {
        int* my_h10    = reinterpret_cast<int*>(raw_smem) + warp * kHist10Bins;
        const int qt_e = smem.cfg.qt;
        const int sp_e = smem.cfg.split;
        if (act_w && vis_w > 0 && smem.q_len[warp] > 0) {
            const int tq = (qt_e - pl.full_qt) * BQ + warp;
            prefill_tail_hist_warp_noinline(sbuf_0, cnt_s, my_h10, layout_ep.hist10_ptr(tq, 0),
                                            layout_ep.scnt_ptr(tq, 0) + sp_e);
        }
    }
    __syncthreads();
    if (!tid) pdl::trigger_dependents();
}

// Fast 4-warp-parallel (128-thread, 36 KB static SMEM, 2 CTAs/SM = 8 queries/SM!) slot reduction
// kernel for prefill tail tiles when !HasBlocks && pl.max_r == 1 (ZERO __syncthreads()!).
__global__ __launch_bounds__(128, 2) void prefill_reduce_slots_4w_kernel(Index a, PrefillPlan pl) {
    constexpr int kWCap = 1024;
    __shared__ alignas(16) Key w_keys_all[4][kWCap]; // 32 KB
    __shared__ alignas(16) int w_bins_all[4][256];   //  4 KB

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tq   = int(blockIdx.x) * 4 + warp;
    if (tq >= pl.tail_qt * pl.bq) return;

    const int bq      = pl.bq;
    const int bq_sh   = (bq == 32) ? 5 : 4;
    const int qt      = pl.full_qt + (tq >> bq_sh);
    const int qi      = tq & (bq - 1);
    const int seq     = a.b.cu ? 0 : (qt / pl.per_seq);
    const int t0      = a.b.cu ? (qt * bq) : ((qt % pl.per_seq) * bq);
    const int seq_len = a.b.cu ? a.b.n : a.b.t;
    if (t0 + qi >= seq_len) return;
    const int q      = a.b.cu ? (t0 + qi) : (seq * a.b.t + t0 + qi);
    const int q_cnt  = min(bq, seq_len - t0);
    const int base_q = a.b.cu ? t0 : (seq * a.b.t + t0);

    const int vis = a.visible(q);
    const int n   = vis > 0 ? a.length(q, vis) : 0;
    if (!vis || !n) return;

    auto layout = PrefillLayout::make(a.partial, pl.bq, pl.pool_ctas, pl.full_qt, pl.tail_qt,
                                      pl.tail_sp, false, pl.max_r, pl.full_scap, pl.full_bcap,
                                      pl.tail_scap, pl.tail_bcap);
    int max_n = 0;
    for (int i = 0; i < q_cnt; ++i) {
        int vq = a.visible(base_q + i);
        if (vq > 0) max_n = max(max_n, a.length(base_q + i, vq));
    }
    const int fan = prefill_fanout(max_n, pl.tail_sp);

    pdl::wait_for_dependencies();

    Selection out = a.slots.row(q);
    Key* w_keys   = w_keys_all[warp];
    int* wbins    = w_bins_all[warp];
    Key bin_lo    = 0;

    if (fan > 1) {
        // 1-warp scan of 1024-bin global histogram (8 int4 loads/lane -> ~20 cycles!)
        const int* g_hist = layout.hist10_ptr(tq, 0);
        int c[32];
        int gsum = 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            int idx4 = 255 - (lane * 8 + g);
            int4 hv  = load_l2_i32x4(g_hist + idx4 * 4);
            c[g * 4 + 0] = hv.w;
            c[g * 4 + 1] = hv.z;
            c[g * 4 + 2] = hv.y;
            c[g * 4 + 3] = hv.x;
            gsum += hv.w + hv.z + hv.y + hv.x;
        }
        int sum = gsum;
#pragma unroll
        for (int d = 1; d <= 16; d <<= 1) {
            int p = __shfl_up_sync(0xffffffffu, sum, d);
            if (lane >= d) sum += p;
        }
        int before = sum - gsum;
        int hit_b  = -1;
        if (sum >= out.k && before < out.k) {
            int acc = before;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                acc += c[j];
                if (acc >= out.k) {
                    hit_b = 1023 - (lane * 32 + j);
                    break;
                }
            }
        }
        unsigned hm = __ballot_sync(0xffffffffu, hit_b >= 0);
        int cut_bin = hm ? __shfl_sync(0xffffffffu, hit_b, __ffs(int(hm)) - 1) : 0;
        bin_lo      = Key(bin10_lower_u32(unsigned(cut_bin))) << 32;
    }

    const unsigned lm = lanemask_lt_u32();
    Key cur_cut       = bin_lo;
    int top_cnt       = 0;
    for (int s = 0; s < fan; ++s) {
        int cnt = load_l2_i32(layout.scnt_ptr(tq, 0) + s);
        if (cnt <= 0) continue;
        const Key* sp = layout.tail_sbuf(tq, s);
        int pairs     = cnt >> 1;
        for (int base_i = 0; base_i < cnt; base_i += 64) {
            if (top_cnt > kWCap - 64) {
                CompactRes res =
                    compact_warp_noinline<256>(w_keys, top_cnt, out.k, out.k + 64, wbins, cur_cut);
                if (res.bnd > cur_cut) cur_cut = res.bnd;
                top_cnt = res.cnt;
            }
            int i0 = base_i + lane * 2;
            Key v0 = 0, v1 = 0;
            if (lane + (base_i >> 1) < pairs) {
                ulonglong2 p = load_l2_u128(sp + i0);
                v0           = p.x;
                v1           = p.y;
            } else if (i0 < cnt) {
                v0 = load_l2_u64(sp + i0);
            }
            bool k0     = v0 && v0 >= cur_cut;
            bool k1     = v1 && v1 >= cur_cut;
            unsigned b0 = __ballot_sync(0xffffffffu, k0);
            unsigned b1 = __ballot_sync(0xffffffffu, k1);
            int off0    = top_cnt;
            int off1    = off0 + __popc(b0);
            top_cnt     = off1 + __popc(b1);
            if (k0) w_keys[off0 + __popc(b0 & lm)] = v0;
            if (k1) w_keys[off1 + __popc(b1 & lm)] = v1;
            __syncwarp();
        }
    }
    prefill_finish_slots_warp_noinline(w_keys, top_cnt, cur_cut, w_keys, wbins, out);
}

template <bool HasBlocks>
__global__ void prefill_reduce_kernel(Index a, PrefillPlan pl) {
    constexpr int kSmemKeys = 4096;
    __shared__ alignas(16) Key top_keys[kSmemKeys];
    __shared__ Histogram hist;
    __shared__ int sm_cnts[128];
    __shared__ int top_size;
    __shared__ int cut_bin_s;
    __shared__ int total_ge_s;
    __shared__ bool is_last_cta;

    const int kinds   = HasBlocks ? 2 : 1;
    const int tid     = threadIdx.x;
    const int bq      = pl.bq;
    const int bq_sh   = (bq == 32) ? 5 : 4;
    const int per_q   = pl.max_r * kinds;
    const int tq      = int(blockIdx.x) / per_q;
    const int local_r = int(blockIdx.x) % per_q;
    const bool is_blk = HasBlocks && (local_r >= pl.max_r);
    const int r_idx   = is_blk ? (local_r - pl.max_r) : local_r;
    const int kind    = is_blk ? 1 : 0;

    const int qt      = pl.full_qt + (tq >> bq_sh);
    const int qi      = tq & (bq - 1);
    const int seq     = a.b.cu ? 0 : (qt / pl.per_seq);
    const int t0      = a.b.cu ? (qt * bq) : ((qt % pl.per_seq) * bq);
    const int seq_len = a.b.cu ? a.b.n : a.b.t;
    if (t0 + qi >= seq_len) return;
    const int q      = a.b.cu ? (t0 + qi) : (seq * a.b.t + t0 + qi);
    const int q_cnt  = min(bq, seq_len - t0);
    const int base_q = a.b.cu ? t0 : (seq * a.b.t + t0);

    const int vis = a.visible(q);
    const int n   = vis > 0 ? a.length(q, vis) : 0;
    if (!vis || !n) return;
    if (is_blk && a.dense_candidates(n)) return;

    auto layout = PrefillLayout::make(a.partial, pl.bq, pl.pool_ctas, pl.full_qt, pl.tail_qt,
                                      pl.tail_sp, HasBlocks, pl.max_r, pl.full_scap, pl.full_bcap,
                                      pl.tail_scap, pl.tail_bcap);

    int max_n = 0;
    for (int i = 0; i < q_cnt; ++i) {
        int vq = a.visible(base_q + i);
        if (vq > 0) max_n = max(max_n, a.length(base_q + i, vq));
    }
    const int fan = prefill_fanout(max_n, pl.tail_sp);
    if (fan <= 1) {
        if (r_idx > 0) return;
        pdl::wait_for_dependencies();
        int cnt        = load_l2_i32(layout.scnt_ptr(tq, kind));
        const Key* src = is_blk ? layout.tail_bbuf(tq, 0) : layout.tail_sbuf(tq, 0);
        if (!tid) top_size = cnt;
        int pairs = cnt >> 1;
        for (int i = tid; i < pairs; i += threads) {
            ulonglong2 p        = load_l2_u128(src + i * 2);
            top_keys[i * 2]     = p.x;
            top_keys[i * 2 + 1] = p.y;
        }
        if ((cnt & 1) && !tid) top_keys[cnt - 1] = load_l2_u64(src + cnt - 1);
        __syncthreads();
        Selection out = (is_blk ? a.blocks : a.slots).row(q);
        if constexpr (HasBlocks) {
            if (is_blk) {
                fast_finish_blocks(top_keys, top_size, hist, out);
                return;
            }
        }
        finish_slots_in_smem<256>(top_keys, top_size, top_keys + (kSmemKeys - 512), hist, out);
        return;
    }

    int r_cnt = min(pl.max_r, fan);
    if (r_idx >= r_cnt) return;

    Selection out      = (is_blk ? a.blocks : a.slots).row(q);
    ReduceCtrl* ctrl   = layout.ctrl_ptr(tq, kind);
    const int work_cap = is_blk ? kSmemKeys : (kSmemKeys - 512);
    const int s2_cap   = is_blk ? kS2BlockCap : kS2SlotCap;

    pdl::wait_for_dependencies();

    const int* g_hist = layout.hist10_ptr(tq, kind);
    int lane          = tid & 31;
    int warp          = tid >> 5;
    int b0            = 1023 - tid * 4;
    int4 hv           = load_l2_i32x4(g_hist + (255 - tid) * 4);
    int c0 = hv.w, c1 = hv.z, c2 = hv.y, c3 = hv.x;
    int gsum = c0 + c1 + c2 + c3;
    int sum  = gsum;
#pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        int p = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += p;
    }
    if (lane == 31) hist.above[warp] = sum;
    __syncthreads();
    int wv = lane < 8 ? hist.above[lane] : 0;
#pragma unroll
    for (int d = 1; d <= 4; d <<= 1) {
        int p = __shfl_up_sync(0xffffffffu, wv, d);
        if (lane >= d) wv += p;
    }
    int wprev = __shfl_sync(0xffffffffu, wv, (warp + 7) & 7);
    int wtot  = __shfl_sync(0xffffffffu, wv, 7);
    sum += warp ? wprev : 0;
    int before = sum - gsum;
    if (!tid) {
        cut_bin_s  = 0;
        total_ge_s = wtot;
    }
    __syncthreads();
    if (sum >= out.k && before < out.k) {
        int acc = before + c0, bin = b0;
        if (acc < out.k) {
            acc += c1;
            bin = b0 - 1;
            if (acc < out.k) {
                acc += c2;
                bin = b0 - 2;
                if (acc < out.k) {
                    acc += c3;
                    bin = b0 - 3;
                }
            }
        }
        cut_bin_s  = bin;
        total_ge_s = acc;
    }
    __syncthreads();
    int cut_bin  = cut_bin_s;
    int total_ge = total_ge_s;
    Key bin_lo   = Key(bin10_lower_u32(unsigned(cut_bin))) << 32;

    int s_lo = (fan * r_idx) / r_cnt;
    int s_hi = (fan * (r_idx + 1)) / r_cnt;
    int n_s  = s_hi - s_lo;
    if (tid < n_s) sm_cnts[tid] = load_l2_i32(layout.scnt_ptr(tq, kind) + s_lo + tid);
    if (!tid) top_size = 0;
    __syncthreads();

    auto split_ptr = [&](int sp_idx) -> const Key* {
        return is_blk ? layout.tail_bbuf(tq, sp_idx) : layout.tail_sbuf(tq, sp_idx);
    };

    if (total_ge <= work_cap) {
#pragma unroll 1
        for (int k = 0; k < n_s; ++k) {
            int cnt = sm_cnts[k];
            if (cnt <= 0) continue;
            const Key* sp = split_ptr(s_lo + k);
            int pairs     = cnt >> 1;
#pragma unroll 1
            for (int base_i = 0; base_i < cnt; base_i += threads * 4) {
                int i0 = base_i + tid * 2;
                int i1 = i0 + threads * 2;
                Key v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                if (tid + (base_i >> 1) < pairs) {
                    ulonglong2 p0 = load_l2_u128(sp + i0);
                    v0            = p0.x;
                    v1            = p0.y;
                } else if (i0 < cnt) {
                    v0 = load_l2_u64(sp + i0);
                }
                if (tid + (base_i >> 1) + threads < pairs) {
                    ulonglong2 p1 = load_l2_u128(sp + i1);
                    v2            = p1.x;
                    v3            = p1.y;
                } else if (i1 < cnt) {
                    v2 = load_l2_u64(sp + i1);
                }
                add(top_keys, &top_size, v0, v0 && v0 >= bin_lo);
                add(top_keys, &top_size, v1, v1 && v1 >= bin_lo);
                add(top_keys, &top_size, v2, v2 && v2 >= bin_lo);
                add(top_keys, &top_size, v3, v3 && v3 >= bin_lo);
            }
        }
        __syncthreads();
        if (r_cnt > 1) {
            if (top_size > 0) {
                __shared__ unsigned q_base;
                if (!tid) q_base = atomicAdd(&ctrl->surv_cnt, unsigned(top_size));
                __syncthreads();
                Key* dst      = layout.s2buf_ptr(tq, kind, 0) + q_base;
                auto retained = common::l2_retained_policy();
                for (int i = tid; i < top_size; i += threads)
                    store_retained_u64(dst + i, top_keys[i], retained);
                __syncthreads();
            }
            if (!tid) {
                __threadfence();
                unsigned done = atomicAdd(&ctrl->arrived, 1u) + 1u;
                is_last_cta   = (done == unsigned(r_cnt));
            }
            __syncthreads();
            if (!is_last_cta) return;

            int total       = min(work_cap, int(load_l2_u32(&ctrl->surv_cnt)));
            const Key* qsrc = layout.s2buf_ptr(tq, kind, 0);
            int pairs       = total >> 1;
            for (int i = tid; i < pairs; i += threads) {
                ulonglong2 p        = load_l2_u128(qsrc + i * 2);
                top_keys[i * 2]     = p.x;
                top_keys[i * 2 + 1] = p.y;
            }
            if ((total & 1) && !tid) top_keys[total - 1] = load_l2_u64(qsrc + total - 1);
            if (!tid) top_size = total;
            __syncthreads();
        }
    } else {
        Key local_ct = bin_lo;
#pragma unroll 1
        for (int k = 0; k < n_s; ++k) {
            int cnt = sm_cnts[k];
            if (cnt <= 0) continue;
            const Key* sp = split_ptr(s_lo + k);
            int pairs     = cnt >> 1;
#pragma unroll 1
            for (int base_i = 0; base_i < cnt; base_i += threads * 2) {
                if (top_size > work_cap - threads * 2) {
                    bool vc = false;
                    Key bnd = fast_prune_smem_n<256>(top_keys, top_size, out.k, s2_cap, hist, vc);
                    if (vc && bnd > local_ct) local_ct = bnd;
                }
                __syncthreads();
                int i  = base_i + tid * 2;
                Key v0 = 0, v1 = 0;
                if (tid + (base_i >> 1) < pairs) {
                    ulonglong2 p = load_l2_u128(sp + i);
                    v0           = p.x;
                    v1           = p.y;
                } else if (i < cnt) {
                    v0 = load_l2_u64(sp + i);
                }
                add(top_keys, &top_size, v0, v0 && v0 >= local_ct);
                add(top_keys, &top_size, v1, v1 && v1 >= local_ct);
                __syncthreads();
            }
        }
        if (r_cnt > 1) {
            Key emit_cut = local_ct;
            if (top_size > s2_cap) {
                bool vc = false;
                Key bnd = fast_threshold_32<256>(top_keys, top_size, out.k, s2_cap, hist, vc);
                if (bnd > emit_cut) emit_cut = bnd;
                if (vc && !tid) atomic_max_key(&ctrl->cut, bnd);
                __syncthreads();
            }
            Key gcut = load_l2_u64(&ctrl->cut);
            if (gcut > emit_cut) emit_cut = gcut;
            emit_filtered_retained<256>(top_keys, top_size, emit_cut,
                                        layout.s2buf_ptr(tq, kind, r_idx),
                                        layout.s2cnt_ptr(tq, kind) + r_idx);
            __syncthreads();
            if (!tid) {
                __threadfence();
                unsigned done = atomicAdd(&ctrl->arrived, 1u) + 1u;
                is_last_cta   = (done == unsigned(r_cnt));
            }
            __syncthreads();
            if (!is_last_cta) return;

            if (tid < r_cnt) sm_cnts[tid] = load_l2_i32(layout.s2cnt_ptr(tq, kind) + tid);
            if (!tid) top_size = 0;
            __syncthreads();
            Key p2_cut = bin_lo;
#pragma unroll 1
            for (int ri = 0; ri < r_cnt; ++ri) {
                int cnt = sm_cnts[ri];
                if (cnt <= 0) continue;
                const Key* sp = layout.s2buf_ptr(tq, kind, ri);
                int pairs     = cnt >> 1;
#pragma unroll 1
                for (int base_i = 0; base_i < cnt; base_i += threads * 2) {
                    if (top_size > work_cap - threads * 2) {
                        bool vc = false;
                        Key bnd = fast_prune_smem_n<256>(top_keys, top_size, out.k, s2_cap, hist, vc);
                        if (vc && bnd > p2_cut) p2_cut = bnd;
                    }
                    __syncthreads();
                    int i  = base_i + tid * 2;
                    Key v0 = 0, v1 = 0;
                    if (tid + (base_i >> 1) < pairs) {
                        ulonglong2 p = load_l2_u128(sp + i);
                        v0           = p.x;
                        v1           = p.y;
                    } else if (i < cnt) {
                        v0 = load_l2_u64(sp + i);
                    }
                    add(top_keys, &top_size, v0, v0 && v0 >= p2_cut);
                    add(top_keys, &top_size, v1, v1 && v1 >= p2_cut);
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (HasBlocks) {
        if (is_blk) {
            fast_finish_blocks(top_keys, top_size, hist, out);
            return;
        }
    }
    finish_slots_in_smem<256>(top_keys, top_size, top_keys + (kSmemKeys - 512), hist, out);
}

template <Format F>
void launch(Index a, cudaStream_t stream, bool use_stream_q1, bool use_stream_q8,
            bool use_prefill_mma, const PrefillPlan& pl) {
    if constexpr (F != bf) {
        if (use_prefill_mma) {
            const bool has_blk = (a.blocks.ids != nullptr);
            const int mma_ctas = pl.full_qt + pl.tail_qt * pl.tail_sp;
            const int kinds    = has_blk ? 2 : 1;
            const int red_ctas = pl.tail_qt * pl.bq * pl.max_r * kinds;
            auto launch_pf     = [&](auto qinit_fn, auto mma_fn, auto red_fn, size_t smem_b) {
                if (smem_b > 48 * 1024) {
                    CUDA_CHECK(cudaFuncSetAttribute(
                        mma_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_b)));
                }
                qinit_fn<<<a.b.n * 4, threads, 0, stream>>>(a, pl);
                CUDA_CHECK(pdl::launch_dependent({dim3(mma_ctas), dim3(kPfThreads), smem_b, stream},
                                                 mma_fn, a, pl));
                if (red_ctas > 0) {
                    if (!has_blk && pl.max_r == 1) {
                        const int ctas_4w = (pl.tail_qt * pl.bq + 3) / 4;
                        CUDA_CHECK(pdl::launch_dependent({dim3(ctas_4w), dim3(128), 0, stream},
                                                         prefill_reduce_slots_4w_kernel, a, pl));
                    } else {
                        CUDA_CHECK(pdl::launch_dependent({dim3(red_ctas), dim3(threads), 0, stream},
                                                         red_fn, a, pl));
                    }
                }
            };
            if (a.filter) {
                launch_pf(prefill_qinit_kernel<F, false>, prefill_l24_mma_kernel<F>,
                          prefill_reduce_kernel<false>, sizeof(L24Buf<F>));
            } else if constexpr (F == mx) {
                if (pl.bq == 32) {
                    if (has_blk) {
                        launch_pf(prefill_qinit_kernel<mx, true>, prefill_mma_kernel<mx, true, 32>,
                                  prefill_reduce_kernel<true>, sizeof(PrefillBuf<mx, true, 32>));
                    } else {
                        launch_pf(prefill_qinit_kernel<mx, false>,
                                  prefill_mma_kernel<mx, false, 32>, prefill_reduce_kernel<false>,
                                  sizeof(PrefillBuf<mx, false, 32>));
                    }
                } else {
                    if (has_blk) {
                        launch_pf(prefill_qinit_kernel<mx, true>, prefill_mma_kernel<mx, true, 16>,
                                  prefill_reduce_kernel<true>, sizeof(PrefillBuf<mx, true, 16>));
                    } else {
                        launch_pf(prefill_qinit_kernel<mx, false>,
                                  prefill_mma_kernel<mx, false, 16>, prefill_reduce_kernel<false>,
                                  sizeof(PrefillBuf<mx, false, 16>));
                    }
                }
            } else {
                if (has_blk) {
                    launch_pf(prefill_qinit_kernel<F, true>, prefill_mma_kernel<F, true, 16>,
                              prefill_reduce_kernel<true>, sizeof(PrefillBuf<F, true, 16>));
                } else {
                    launch_pf(prefill_qinit_kernel<F, false>, prefill_mma_kernel<F, false, 16>,
                              prefill_reduce_kernel<false>, sizeof(PrefillBuf<F, false, 16>));
                }
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (use_stream_q1) {
            const bool has_blk = (a.blocks.ids != nullptr);
            const int target_r = has_blk ? std::max(1, 24 / a.b.n) : std::max(1, 48 / a.b.n);
            const int max_rs   = reduce_slot_ctas_for(a.splits, target_r);
            const int max_rb   = has_blk ? reduce_blk_ctas_for(a.splits, target_r) : 0;
            if (has_blk) {
                query_init_kernel<F, true><<<a.b.n * 4, threads, 0, stream>>>(
                    a, size_t(kQ1SlotCap), size_t(kVerifyBlockCap));
                CUDA_CHECK(pdl::launch_dependent({dim3(a.b.n * a.splits), dim3(threads), 0, stream},
                                                 stream_decode_q1_kernel<F, true>, a));
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(a.b.n * (max_rs + max_rb)), dim3(threads), 0, stream},
                    reduce_hist_kernel<false, true>, a, size_t(kQ1SlotCap), size_t(kVerifyBlockCap),
                    max_rs, max_rb));
            } else {
                query_init_kernel<F, false><<<a.b.n * 4, threads, 0, stream>>>(
                    a, size_t(kQ1SlotCap), size_t(kVerifyBlockCap));
                CUDA_CHECK(pdl::launch_dependent({dim3(a.b.n * a.splits), dim3(threads), 0, stream},
                                                 stream_decode_q1_kernel<F, false>, a));
                CUDA_CHECK(pdl::launch_dependent({dim3(a.b.n * max_rs), dim3(threads), 0, stream},
                                                 reduce_hist_kernel<false, false>, a,
                                                 size_t(kQ1SlotCap), size_t(kVerifyBlockCap),
                                                 max_rs, 0));
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (use_stream_q8) {
            const bool has_blk  = (a.blocks.ids != nullptr);
            const int q_cnt     = std::min(8, a.b.t);
            const size_t smem_b = verify_q8_smem_bytes<F>(q_cnt);
            const int target_r  = has_blk ? std::max(1, std::min(16, 24 / a.b.n))
                                          : std::max(1, std::min(16, 48 / a.b.n));
            const int max_rs    = reduce_slot_ctas_for(a.splits, target_r);
            const int max_rb    = has_blk ? reduce_blk_ctas_for(a.splits, target_r) : 0;
            auto launch_q8      = [&](auto fn) {
                if (smem_b > 48 * 1024) {
                    CUDA_CHECK(cudaFuncSetAttribute(
                        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_b)));
                }
                CUDA_CHECK(pdl::launch_dependent({dim3(a.b.b * a.splits), dim3(512), smem_b, stream},
                                                 fn, a));
            };
            if (has_blk) {
                query_init_kernel<F, true><<<a.b.n * 4, threads, 0, stream>>>(
                    a, size_t(kVerifySlotCap), size_t(kVerifyBlockCap));
                launch_q8(stream_verify_q8_kernel<F, true>);
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(a.b.n * (max_rs + max_rb)), dim3(threads), 0, stream},
                    reduce_hist_kernel<true, true>, a, size_t(kVerifySlotCap),
                    size_t(kVerifyBlockCap), max_rs, max_rb));
            } else {
                query_init_kernel<F, false><<<a.b.n * 4, threads, 0, stream>>>(
                    a, size_t(kVerifySlotCap), size_t(kVerifyBlockCap));
                launch_q8(stream_verify_q8_kernel<F, false>);
                CUDA_CHECK(pdl::launch_dependent({dim3(a.b.n * max_rs), dim3(threads), 0, stream},
                                                 reduce_hist_kernel<true, false>, a,
                                                 size_t(kVerifySlotCap), size_t(kVerifyBlockCap),
                                                 max_rs, 0));
            }
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if constexpr (F != bf) query_kernel<F><<<a.b.n * 4, threads, 0, stream>>>(a.q, a.b);
    if constexpr (F != bf) {
        if (a.parents) {
            if (a.shared)
                pipeline_kernel<F, 4><<<a.b.b*((a.b.t + 3) / 4) * a.splits, 128, 0, stream>>>(a);
            else
                pipeline_kernel<F, 1><<<(a.b.n * a.splits + 1) / 2, 64, 0, stream>>>(a);
            // Even a padded final leaf adds fewer than one leaf of
            // extra blocks. Tighten the launch using the host-visible
            // local page or filter bound, without reading device lengths.
            size_t max_blocks =
                a.filter ? size_t(a.blocks.k) : size_t(a.p.stride) << (a.p.shift - 3);
            auto parent_count = [&](int units, int cap) {
                size_t bound = std::min(size_t(a.splits) * cap, max_blocks * units + cap - 1);
                return int((bound + parent_keys - 1) / parent_keys);
            };
            int slot_parents  = parent_count(8, leaf_slots);
            int block_parents = a.blocks.ids ? parent_count(1, 2048) : 0;
            int parents       = slot_parents + block_parents;
            CUDA_CHECK(pdl::launch_dependent({dim3(a.b.n * parents), dim3(threads), 0, stream},
                                             parent_kernel, a, slot_parents, parents));
            if (slot_parents > 1 || block_parents > 1)
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(a.b.n, a.blocks.ids ? 2 : 1), dim3(threads), 0, stream},
                    finish_kernel<true>, a, slot_parents, parents));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (a.blocks.ids)
        score_kernel<F, true><<<a.b.n * a.splits, threads, 0, stream>>>(a);
    else
        score_kernel<F, false><<<a.b.n * a.splits, threads, 0, stream>>>(a);
    if (a.splits > 1)
        finish_kernel<false><<<dim3(a.b.n, a.blocks.ids ? 2 : 1), threads, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
}

void index(const Tensor& q, const Tensor& weights, const Csa2CompressedTrackBinding& binding,
           Batch b, Csa2IndexerGeometry g, WorkspaceArena& ws, Csa2IndexerSelection& out,
           const ExecutionView& exec) {
    int dev = exec.device_id();
    require(g.valid() && g.head_dim == 128 && g.index_heads == 32 &&
                g.candidate_topk_blocks <= max_k && !(out.candidates_in && out.candidates_out),
            "csa2: invalid index geometry");
    require(binding.plane_base + 3 <= kMaxPagedTrackPlanes, "csa2: invalid plane base");
    const auto& tr = binding.track;
    Csa2KvFormat fmt{};
    fmt.page_tokens         = tr.block_tokens;
    fmt.compressed_kv_quant = tr.planes[binding.plane_base].quant;
    fmt.index_k_quant       = tr.planes[binding.plane_base + 2].quant;
    require(binding.plane_base + fmt.planes_per_group() <= tr.num_planes,
            "csa2: invalid plane base");
    require(common::is_valid_csa2_kv_format(fmt, 512, 128) &&
                tr.block_tokens >= 8u * g.compress_ratio,
            "csa2: index format or page size");
    auto p = pages(binding, fmt, g.compress_ratio, dev, true);
    check(q, DType::BF16, 4096LL * b.n, dev, "query");
    bool fp32 = weights.dtype == DType::FP32;
    check(weights, fp32 ? DType::FP32 : DType::BF16, 32LL * b.n, dev, "head_weights");
    require(q.ne[0] == 128 && q.ne[1] == 32 && weights.ne[0] == 32, "csa2: expected [128,32,Q]");
    Index a{};
    a.b     = b;
    a.p     = p;
    a.ratio = g.compress_ratio;
    a.slots = output(out.slot_ids, out.slot_counts, out.slot_keys, g.top_k, b.n, dev, p.cp > 1);
    if (out.candidates_out || out.candidates_in) {
        require(g.candidate_block_size == 8 && g.candidate_topk_blocks > 0,
                "csa2: expected candidate blocks of 8");
        if (auto* c = out.candidates_out)
            a.blocks = output(c->block_ids, c->block_counts, c->block_keys, g.candidate_topk_blocks,
                              b.n, dev, p.cp > 1);
        else {
            const auto& src = *out.candidates_in;
            auto input      = output(src.block_ids, src.block_counts, src.block_keys,
                                     g.candidate_topk_blocks, b.n, dev, false);
            a.filter        = input.ids;
            a.counts        = input.count;
            a.blocks.k      = input.k;
        }
    }
    auto scope    = ws.scope();
    auto bytes    = csa2_sparse_indexer_workspace_capacity_bytes(g, fmt.index_k_quant, 1, b.n, b.n,
                                                                 exec.multiprocessor_count());
    auto* base    = reinterpret_cast<Byte*>(ws.alloc_bytes(bytes).data);
    a.q           = {ptr<BF>(q),
                     weights.data,
                     base,
                     reinterpret_cast<float*>(base + size_t(b.n) * 4096),
                     fp32,
                     g.score_scale > 0
                         ? g.score_scale
                         : 1.0f / std::sqrt(static_cast<float>(g.head_dim) *
                                            static_cast<float>(g.index_heads))};
    size_t qbytes = (size_t(b.n) * 32 * 132 + 255) & ~size_t(255);
    a.partial     = reinterpret_cast<Key*>(base + qbytes);
    auto stride   = sizeof(Key) * (a.slots.k + extra + (a.blocks.ids ? a.blocks.k + extra : 0));
    int budget    = (bytes - qbytes) / stride;
    a.splits      = std::max(1, std::min(budget, exec.multiprocessor_count() * 2) / b.n);
    const int sms           = exec.multiprocessor_count();
    const size_t avail_keys = (bytes - qbytes) / sizeof(Key);
    bool use_stream_q1   = false;
    bool use_stream_q8   = false;
    bool use_prefill_mma = false;
    PrefillPlan pf_plan{};

    if (g.top_k == 512 && (!a.blocks.ids || a.blocks.k == 2048) && fmt.index_k_quant != bf) {
        const bool has_blk = (a.blocks.ids != nullptr);
        if ((!b.cu && b.t == 1) || (a.filter && b.n <= 8)) {
            const size_t per_split = size_t(kQ1SlotCap) + (has_blk ? kVerifyBlockCap : 0);
            const int cta_mult     = (fmt.index_k_quant == mx) ? 3 : 2;
            int want_sp            = std::min(144, std::max(1, (sms * cta_mult) / b.n));
            while (want_sp > 1 &&
                   StreamLayout::header_keys(b.n, want_sp, has_blk) +
                           size_t(b.n) * want_sp * per_split >
                       avail_keys) {
                --want_sp;
            }
            if (StreamLayout::header_keys(b.n, want_sp, has_blk) +
                    size_t(b.n) * want_sp * per_split <=
                avail_keys) {
                use_stream_q1 = true;
                a.splits      = want_sp;
            }
        } else if (!b.cu && b.t >= 2 && b.t <= 8 && !a.filter) {
            const size_t per_split = size_t(kVerifySlotCap) + (has_blk ? kVerifyBlockCap : 0);
            int want_sp            = std::min(48, std::max(1, sms / b.b));
            while (want_sp > 1 &&
                   StreamLayout::header_keys(b.n, want_sp, has_blk) +
                           size_t(b.n) * want_sp * per_split >
                       avail_keys) {
                --want_sp;
            }
            if (StreamLayout::header_keys(b.n, want_sp, has_blk) +
                    size_t(b.n) * want_sp * per_split <=
                avail_keys) {
                use_stream_q8 = true;
                a.splits      = want_sp;
            }
        } else if ((!a.filter || a.blocks.k <= 2048) &&
                   ((!b.cu && b.t >= 9) || (b.cu && b.b == 1 && b.n >= 9))) {
            const int per_seq_t = b.cu ? b.n : b.t;

            auto fits = [&](const PrefillPlan& pl) {
                return PrefillLayout::total_keys(pl.bq, pl.pool_ctas, pl.tail_qt, pl.tail_sp,
                                                 has_blk, pl.max_r, pl.full_scap, pl.full_bcap,
                                                 pl.tail_scap, pl.tail_bcap) <= avail_keys;
            };

            auto assign_caps = [&](PrefillPlan& pl) -> bool {
                pl.pool_ctas = (pl.full_qt > 0) ? std::min(pl.full_qt, std::min(sms, 128)) : 0;
                if (!has_blk) {
                    static constexpr size_t kCaps32[][2] = {
                        {1920, 1536}, {1536, 1536}, {1536, 1280}, {1280, 1024}, {1024, 1024},
                    };
                    static constexpr size_t kCaps16[][2] = {
                        {2560, 1792}, {2048, 1536}, {1792, 1280}, {1536, 1024}, {1024, 1024},
                    };
                    if (pl.bq == 32) {
                        for (const auto& c : kCaps32) {
                            pl.full_scap = c[0];
                            pl.full_bcap = 0;
                            pl.tail_scap = c[1];
                            pl.tail_bcap = 0;
                            if (fits(pl)) return true;
                        }
                    } else {
                        for (const auto& c : kCaps16) {
                            pl.full_scap = c[0];
                            pl.full_bcap = 0;
                            pl.tail_scap = c[1];
                            pl.tail_bcap = 0;
                            if (fits(pl)) return true;
                        }
                    }
                    return false;
                }
                static constexpr size_t kBlkCaps[][4] = {
                    {1536, 3072, 1280, 2816},
                    {1280, 2816, 1280, 2688},
                    {1280, 2688, 1280, 2560},
                    {1280, 2560, 1280, 2432},
                    {1024, 2560, 1024, 2432},
                };
                for (const auto& c : kBlkCaps) {
                    pl.full_scap = c[0];
                    pl.full_bcap = c[1];
                    pl.tail_scap = c[2];
                    pl.tail_bcap = c[3];
                    if (fits(pl)) return true;
                }
                return false;
            };

            auto build_plan = [&](int chosen_bq, PrefillPlan& out_pl) -> bool {
                out_pl          = PrefillPlan{};
                out_pl.bq       = chosen_bq;
                out_pl.per_seq  = (per_seq_t + chosen_bq - 1) / chosen_bq;
                out_pl.n_qtiles = b.cu ? out_pl.per_seq : (b.b * out_pl.per_seq);
                if (out_pl.n_qtiles < sms) {
                    int want_sp = std::max(1, sms / out_pl.n_qtiles);
                    if ((out_pl.n_qtiles * want_sp) % sms != 0) {
                        for (int sp = want_sp + 1; sp <= std::min(48, want_sp + 4); ++sp) {
                            if ((out_pl.n_qtiles * sp) % sms == 0) {
                                want_sp = sp;
                                break;
                            }
                        }
                    }
                    want_sp        = std::min(48, want_sp);
                    out_pl.full_qt = 0;
                    out_pl.tail_qt = out_pl.n_qtiles;
                    out_pl.tail_sp = want_sp;
                    out_pl.max_r   = (want_sp == 1)
                                         ? 1
                                         : std::max(1, std::min(4, (has_blk ? 24 : 48) / std::max(1, b.n)));
                    while (out_pl.tail_sp > 1 && !assign_caps(out_pl)) --out_pl.tail_sp;
                    if (out_pl.tail_sp == 1) {
                        out_pl.full_qt = out_pl.n_qtiles;
                        out_pl.tail_qt = 0;
                        out_pl.max_r   = 1;
                    }
                    return assign_caps(out_pl);
                }
                const int rem = out_pl.n_qtiles % sms;
                if (rem == 0) {
                    out_pl.full_qt = out_pl.n_qtiles;
                    out_pl.tail_qt = 0;
                    out_pl.tail_sp = 1;
                    out_pl.max_r   = 1;
                    return assign_caps(out_pl);
                }
                int want_sp = std::min(4, std::max(2, (sms + rem - 1) / rem));
                for (int sp : {2, 3, 4, 6}) {
                    if ((rem * sp) % sms == 0) {
                        want_sp = sp;
                        break;
                    }
                }
                out_pl.full_qt = out_pl.n_qtiles - rem;
                out_pl.tail_qt = rem;
                out_pl.tail_sp = want_sp;
                out_pl.max_r   = 1;
                while (out_pl.tail_sp > 1 && !assign_caps(out_pl)) --out_pl.tail_sp;
                if (out_pl.tail_sp == 1) {
                    out_pl.full_qt = out_pl.n_qtiles;
                    out_pl.tail_qt = 0;
                }
                return assign_caps(out_pl);
            };

            bool plan_ok = false;
            if (!a.filter && fmt.index_k_quant == mx && per_seq_t >= 32 && !has_blk) {
                PrefillPlan pl32{};
                if (build_plan(32, pl32)) {
                    const int ctas32 = pl32.full_qt + pl32.tail_qt * pl32.tail_sp;
                    if (ctas32 >= sms) {
                        pf_plan = pl32;
                        plan_ok = true;
                    }
                }
            }
            if (!plan_ok) plan_ok = build_plan(16, pf_plan);
            if (plan_ok) {
                use_prefill_mma = true;
                a.splits        = pf_plan.tail_sp;
            }
        }
    }

    constexpr int query_tile = 4;
    const bool short_tile    = !b.cu && b.t >= query_tile && b.t < 2 * query_tile;
    const bool gather_pipeline =
        fmt.index_k_quant == mx && p.cp == 1 && b.n >= sms && b.n < sms * 2;
    const bool independent = a.filter && b.t >= query_tile && !gather_pipeline;
    const bool verify = short_tile && ((!a.blocks.ids && b.n < 2 * query_tile) ||
                                       (a.blocks.ids && p.cp == 1 && b.n >= sms));
    const bool direct = independent || verify ||
                        (b.n >= sms * 2 && fmt.index_k_quant == mx &&
                         (!a.blocks.ids || p.cp == 1 || b.n < sms * 16));
    if (!use_stream_q1 && !use_stream_q8 && !use_prefill_mma && !direct && g.top_k == 512 &&
        (!a.blocks.ids || a.blocks.k == 2048) && fmt.index_k_quant != bf) {
        a.shared = !b.cu && b.t >= 4 && !a.filter;
        a.splits = std::max(1, sms * 6 / b.n);
        const bool batched_dense = !b.cu && b.t == 1 && b.n > 1 && !a.blocks.ids && !a.filter;
        if (batched_dense && is_fp8_code(fmt.index_k_quant)) a.splits = std::max(1, sms * 4 / b.n);
        a.parents = a.partial + size_t(b.n) * a.splits * leaf_stride;
    }
    auto stream = cuda_stream_of(exec);
    switch (fmt.index_k_quant) {
    case mx:
        return launch<mx>(a, stream, use_stream_q1, use_stream_q8, use_prefill_mma, pf_plan);
    case fp8:
        return launch<fp8>(a, stream, use_stream_q1, use_stream_q8, use_prefill_mma, pf_plan);
    case fp8_static:
        return launch<fp8_static>(a, stream, use_stream_q1, use_stream_q8, use_prefill_mma, pf_plan);
    case bf:
        return launch<bf>(a, stream, false, false, false, PrefillPlan{});
    default:
        throw std::invalid_argument("csa2: unsupported index format");
    }
}
} // namespace
} // namespace sm12x_attn::csa2

void csa2_sparse_indexer(const Tensor& q, const Tensor& w,
                         const Csa2CompressedTrackBinding& binding, const Tensor& p,
                         const Tensor& valid, const Tensor& rows, Csa2IndexerGeometry g,
                         WorkspaceArena& ws, Csa2IndexerSelection& out, const ExecutionView& exec) {
    using namespace sm12x_attn::csa2;
    index(q, w, binding, batch_view(p, valid, rows, nullptr, exec.device_id()), g, ws, out, exec);
}

void csa2_sparse_indexer(const Tensor& q, const Tensor& w,
                         const Csa2CompressedTrackBinding& binding, const RaggedBatchView& b,
                         Csa2IndexerGeometry g, WorkspaceArena& ws, Csa2IndexerSelection& out,
                         const ExecutionView& exec) {
    using namespace sm12x_attn::csa2;
    index(q, w, binding, batch_view(b.positions, {}, b.table_rows, &b, exec.device_id()), g, ws,
          out, exec);
}
} // namespace ninfer::ops
