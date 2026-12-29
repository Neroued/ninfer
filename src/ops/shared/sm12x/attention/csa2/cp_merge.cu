#include "indexer_select.cuh"

namespace ninfer::ops {
namespace sm12x_attn::csa2 {
namespace {
// Gathered streams are consumed once. Give dirty ID lines priority in L2.
__device__ __forceinline__ ulonglong2 load_pair(const Key* p, std::uint64_t policy) {
    ulonglong2 value;
    asm("ld.global.L2::cache_hint.v2.u64 {%0,%1}, [%2], %3;"
        : "=l"(value.x), "=l"(value.y)
        : "l"(p), "l"(policy));
    return value;
}

__device__ __forceinline__ void store_id_u32(int* p, int v, std::uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;" ::"l"(p), "r"(v), "l"(policy)
                 : "memory");
}

__device__ __forceinline__ void store_id_u128(int* p, int v0, int v1, int v2, int v3,
                                              std::uint64_t policy) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "r"(v0),
                 "r"(v1), "r"(v2), "r"(v3), "l"(policy)
                 : "memory");
}

// Vectorized L2-retained write of sorted IDs[0..k-1] from SMEM (16B stores when aligned!)
__device__ __forceinline__ void write_sorted_ids(const int* smem_ids, int live, Selection out) {
    int t         = threadIdx.x;
    auto retained = common::l2_retained_policy();
    if (!t) *out.count = live;
    if ((out.k & 3) == 0 && !(reinterpret_cast<uintptr_t>(out.ids) & 15)) {
        int vecs = out.k >> 2;
        for (int v = t; v < vecs; v += threads) {
            int i0 = v * 4;
            store_id_u128(out.ids + i0, i0 < live ? smem_ids[i0] : -1,
                          i0 + 1 < live ? smem_ids[i0 + 1] : -1,
                          i0 + 2 < live ? smem_ids[i0 + 2] : -1,
                          i0 + 3 < live ? smem_ids[i0 + 3] : -1, retained);
        }
    } else {
        for (int i = t; i < out.k; i += threads)
            store_id_u32(out.ids + i, i < live ? smem_ids[i] : -1, retained);
    }
}

// Register-pre-sorted bitonic ascending sort for k == 512 u32 IDs (~0.8 us, 3x faster than 31b radix!)
template <bool CheckDuplicates>
__device__ bool publish_ids_bitonic_512(Key* keys, Selection out) {
    int tid = threadIdx.x;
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
    unsigned a = keys[tid] ? ~unsigned(keys[tid]) : 0x7fffffffu;
    unsigned b = keys[tid + 256] ? ~unsigned(keys[tid + 256]) : 0x7fffffffu;
    warp_bitonic_32(a, tid);
    warp_bitonic_32(b, tid + 256);
    __syncthreads();
    auto* ids      = reinterpret_cast<unsigned*>(keys);
    ids[tid]       = a;
    ids[tid + 256] = b;
    __syncthreads();
#pragma unroll
    for (int width = 64; width <= 512; width <<= 1) {
#pragma unroll
        for (int step = width >> 1; step >= 32; step >>= 1) {
            int j         = tid + (tid & -step);
            unsigned x    = ids[j];
            unsigned y    = ids[j + step];
            bool flip     = (j & width) ? (x < y) : (x > y);
            ids[j]        = flip ? y : x;
            ids[j + step] = flip ? x : y;
            __syncthreads();
        }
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
        __syncthreads();
    }
    if constexpr (CheckDuplicates) {
        bool dup = (tid > 0 && ids[tid] != 0x7fffffffu && ids[tid] == ids[tid - 1]) ||
                   (ids[tid + 256] != 0x7fffffffu && ids[tid + 256] == ids[tid + 255]);
        if (__syncthreads_or(dup)) return false;
    }
    int* live_s = reinterpret_cast<int*>(keys + 512);
    if (!tid) *live_s = (ids[0] == 0x7fffffffu) ? 0 : 512;
    __syncthreads();
    if (tid > 0 && ids[tid] == 0x7fffffffu && ids[tid - 1] != 0x7fffffffu) *live_s = tid;
    if (ids[tid + 256] == 0x7fffffffu && ids[tid + 255] != 0x7fffffffu) *live_s = tid + 256;
    __syncthreads();
    write_sorted_ids(reinterpret_cast<const int*>(ids), *live_s, out);
    return true;
}

// Exact-bitwidth 4-bit CUB radix sort for k == 2048 wide IDs (uses <= 16KB TempStorage!)
// Uses ZERO static SMEM (scratch lives in keys[0..4095]) so 2 CTAs/SM fit in default 64KB carveout!
template <bool CheckDuplicates>
__device__ bool publish_ids_radix_2048(Key* keys, Selection out) {
    using Radix = cub::BlockRadixSort<unsigned, threads, 8>;
    static_assert(sizeof(typename Radix::TempStorage) <= max_k * sizeof(Key));
    unsigned ids[8];
    unsigned lmax = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i      = j * threads + threadIdx.x;
        unsigned v = keys[i] ? ~unsigned(keys[i]) : 0x7fffffffu;
        ids[j]     = v;
        if (v != 0x7fffffffu && v > lmax) lmax = v;
    }
    unsigned gmax  = common::warp_max(lmax);
    unsigned* wmax = reinterpret_cast<unsigned*>(keys + 2048);
    if ((threadIdx.x & 31) == 0) wmax[threadIdx.x >> 5] = gmax;
    __syncthreads();
    gmax = (threadIdx.x < 8) ? wmax[threadIdx.x] : 0;
    gmax = common::warp_max(gmax);
    if (!threadIdx.x) wmax[0] = gmax;
    __syncthreads();
    unsigned max_id = wmax[0];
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
    auto& scratch = *reinterpret_cast<typename Radix::TempStorage*>(keys);
    Radix(scratch).SortBlockedToStriped(ids, 0, bits);
    __syncthreads();
    auto* sorted = reinterpret_cast<unsigned*>(keys);
#pragma unroll
    for (int j = 0; j < 8; ++j) sorted[j * threads + threadIdx.x] = ids[j];
    __syncthreads();
    if constexpr (CheckDuplicates) {
        bool dup = false;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int i = j * threads + threadIdx.x;
            if (i && ids[j] != sent && ids[j] == sorted[i - 1]) dup = true;
        }
        if (__syncthreads_or(dup)) return false;
    }
    int* live_s = reinterpret_cast<int*>(keys + 2048);
    if (!threadIdx.x) *live_s = (sorted[0] == sent) ? 0 : out.k;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = j * threads + threadIdx.x;
        if (i > 0 && ids[j] == sent && sorted[i - 1] != sent) *live_s = i;
    }
    __syncthreads();
    write_sorted_ids(reinterpret_cast<const int*>(sorted), *live_s, out);
    return true;
}

template <bool Candidates, int FixedK>
__device__ bool publish_fast_wide(Key* keys, Selection out) {
    if constexpr (FixedK == 512) return publish_ids_bitonic_512<Candidates>(keys, out);
    else return publish_ids_radix_2048<Candidates>(keys, out);
}

// Fused dual bitonic half-cleaner: sorts A descending AND B ascending in lockstep!
// Cuts __syncthreads() count in HALF (7 barriers vs 14 for k=2048) and doubles SMEM ILP!
__device__ void bitonic_merge_half_dual(Key* A, Key* B, int k) {
    int tid = threadIdx.x;
    for (int step = k >> 1; step >= 32; step >>= 1) {
        for (int i = tid; i < (k >> 1); i += threads) {
            int j       = i + (i & -step);
            Key ax      = A[j];
            Key ay      = A[j + step];
            Key bx      = B[j];
            Key by      = B[j + step];
            bool fa     = ax < ay;
            bool fb     = bx > by;
            A[j]        = fa ? ay : ax;
            A[j + step] = fa ? ax : ay;
            B[j]        = fb ? by : bx;
            B[j + step] = fb ? bx : by;
        }
        __syncthreads();
    }
    for (int i = tid; i < k; i += threads) {
        Key ax = A[i];
        Key bx = B[i];
#pragma unroll
        for (int step = 16; step >= 1; step >>= 1) {
            Key oa  = __shfl_xor_sync(0xffffffffu, ax, step);
            Key ob  = __shfl_xor_sync(0xffffffffu, bx, step);
            bool hi = (i & step) != 0;
            if (hi ? (ax > oa) : (ax < oa)) ax = oa;
            if (hi ? (bx < ob) : (bx > ob)) bx = ob;
        }
        A[i] = ax;
        B[i] = bx;
    }
    __syncthreads();
}

// Bitmask prefix-sum publish for short IDs (< 8192) + vectorized 16B stores (ZERO static SMEM!)
__device__ void publish_short_mask(unsigned* mask, int* sums, Key* scratch_keys, Selection out) {
    int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    unsigned bits = mask[t];
    int n = __popc(bits), sum = n;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += y;
    }
    if (lane == 31) sums[warp] = sum;
    __syncthreads();
    int prefix = lane < threads / 32 ? sums[lane] : 0;
#pragma unroll
    for (int d = 1; d < threads / 32; d <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += y;
    }
    int before = __shfl_sync(0xffffffffu, prefix, (warp + 7) & 7);
    int live   = __shfl_sync(0xffffffffu, prefix, 7);
    int off    = sum - n + (warp ? before : 0);
    auto* ids  = reinterpret_cast<int*>(scratch_keys);
    for (; bits; bits &= bits - 1) ids[off++] = 32 * t + __ffs(bits) - 1;
    __syncthreads();
    write_sorted_ids(ids, live, out);
}

// Fast 2-way merge (ranks == 2, FixedK in {512, 2048}, ZERO static SMEM -> 2 CTAs/SM for k=2048!)
template <bool Candidates, bool FilterRank, int FixedK>
__device__ bool merge_pair(const Key* left, const Key* right, Selection out, Key* keys,
                           unsigned page, unsigned rank) {
    unsigned* mask = reinterpret_cast<unsigned*>(keys + FixedK);
    int* sums      = reinterpret_cast<int*>(mask + threads);
    int t = threadIdx.x, lane = t & 31;
    mask[t] = 0;
    __syncthreads();
    auto policy    = common::l2_streaming_policy();
    bool unordered = false, wide = false, duplicate = false;
    for (int i = t * 2; i < FixedK; i += threads * 2) {
        int j    = FixedK - 2 - i;
        auto a   = load_pair(left + i, policy);
        auto b   = load_pair(right + j, policy);
        Key prev = __shfl_up_sync(0xffffffffu, a.y, 1);
        Key next = __shfl_up_sync(0xffffffffu, b.x, 1);
        if (!lane && i) {
            prev = left[i - 1];
            next = right[j + 2];
        }
        unordered |= a.x < a.y || b.x < b.y || (i && (a.x > prev || b.y < next));
        Key winners[2]{a.x > b.y ? a.x : b.y, a.y > b.x ? a.y : b.x};
#pragma unroll
        for (int v = 0; v < 2; v++) {
            Key x       = winners[v];
            unsigned id = ~unsigned(x);
            if constexpr (FilterRank)
                if (((id / page) & 1u) != rank) x = 0;
            keys[i + v] = x;
            if (x) {
                if (id < threads * 32) {
                    unsigned bit = 1u << (id & 31);
                    duplicate |= (atomicOr(mask + (id >> 5), bit) & bit) != 0;
                } else
                    wide = true;
            }
        }
    }
    if (__syncthreads_or(unordered || duplicate)) return false;
    if (__syncthreads_or(wide)) return publish_fast_wide<Candidates, FixedK>(keys, out);
    publish_short_mask(mask, sums, keys, out);
    return true;
}

// Fast 4-way bitonic merge (ranks == 4, FixedK in {512, 2048}, ZERO static SMEM!):
//   A = max(r0, rev(r1)), B = max(r2, rev(r3)) -> fused dual bitonic half-cleaner -> W = max(A, B)
template <bool Candidates, bool FilterRank, int FixedK>
__device__ bool merge_quad(const Key* r0, const Key* r1, const Key* r2, const Key* r3,
                           Selection out, Key* keys, unsigned page, unsigned rank) {
    int t  = threadIdx.x;
    int lane = t & 31;
    Key* A = keys;
    Key* B = keys + FixedK;

    auto policy    = common::l2_streaming_policy();
    bool unordered = false;
    for (int i = t * 2; i < FixedK; i += threads * 2) {
        int j    = FixedK - 2 - i;
        auto a0  = load_pair(r0 + i, policy);
        auto a1  = load_pair(r1 + j, policy);
        auto b0  = load_pair(r2 + i, policy);
        auto b1  = load_pair(r3 + j, policy);
        Key p0 = __shfl_up_sync(0xffffffffu, a0.y, 1);
        Key n1 = __shfl_up_sync(0xffffffffu, a1.x, 1);
        Key p2 = __shfl_up_sync(0xffffffffu, b0.y, 1);
        Key n3 = __shfl_up_sync(0xffffffffu, b1.x, 1);
        if (!lane && i) {
            p0 = r0[i - 1];
            n1 = r1[j + 2];
            p2 = r2[i - 1];
            n3 = r3[j + 2];
        }
        unordered |= a0.x < a0.y || a1.x < a1.y || b0.x < b0.y || b1.x < b1.y ||
                     (i && (a0.x > p0 || a1.y < n1 || b0.x > p2 || b1.y < n3));
        A[i]     = a0.x > a1.y ? a0.x : a1.y;
        A[i + 1] = a0.y > a1.x ? a0.y : a1.x;
        B[i]     = b0.x > b1.y ? b0.x : b1.y;
        B[i + 1] = b0.y > b1.x ? b0.y : b1.x;
    }
    if (__syncthreads_or(unordered)) return false;

    bitonic_merge_half_dual(A, B, FixedK);

    // Combine winners into A[0..FixedK-1] first, then recycle B (keys + FixedK) for mask + sums!
    bool wide = false;
    for (int i = t; i < FixedK; i += threads) {
        Key x       = A[i] > B[i] ? A[i] : B[i];
        unsigned id = ~unsigned(x);
        if constexpr (FilterRank)
            if (((id / page) & 3u) != rank) x = 0;
        A[i] = x;
        if (x && id >= threads * 32) wide = true;
    }
    if (__syncthreads_or(wide)) return publish_fast_wide<Candidates, FixedK>(A, out);

    unsigned* mask = reinterpret_cast<unsigned*>(keys + FixedK);
    int* sums      = reinterpret_cast<int*>(mask + threads);
    mask[t]        = 0;
    __syncthreads();
    bool duplicate = false;
    for (int i = t; i < FixedK; i += threads) {
        Key x = A[i];
        if (x) {
            unsigned id  = ~unsigned(x);
            unsigned bit = 1u << (id & 31);
            duplicate |= (atomicOr(mask + (id >> 5), bit) & bit) != 0;
        }
    }
    if (__syncthreads_or(duplicate)) return false;
    publish_short_mask(mask, sums, A, out);
    return true;
}

template <bool Candidates, bool FilterRank>
__device__ __noinline__ void merge_fallback(const Key* gathered, Selection out, Key* keys,
                                            unsigned ranks, unsigned page, unsigned rank) {
    int k = out.k;
    for (int i = threadIdx.x; i < k; i += threads) keys[i] = gathered[size_t(blockIdx.x) * k + i];
    __syncthreads();
    for (unsigned r = 1; r < ranks; r++) {
        size_t start = (size_t(r) * gridDim.x + blockIdx.x) * k;
        for (int i = threadIdx.x; i < k; i += threads) keys[k + i] = gathered[start + i];
        __syncthreads();
        if constexpr (Candidates) {
            sort_keys<true>(keys, 2 * k);
            unsigned mask = 0;
            for (int i = threadIdx.x; i < 2 * k; i += threads)
                if (i && unsigned(keys[i]) == unsigned(keys[i - 1])) mask |= 1u << (i / threads);
            __syncthreads();
            for (int i = threadIdx.x; i < 2 * k; i += threads)
                if ((mask >> (i / threads)) & 1) keys[i] = 0;
            __syncthreads();
        }
        sort_keys<false>(keys, 2 * k);
    }
    publish_selection(keys, out, page, rank, FilterRank ? ranks : 1, ranks > 1);
}

constexpr size_t merge_storage(int k) {
    if (k <= 512)
        return std::max(1024 * sizeof(Key),
                        sizeof(cub::BlockRadixSort<unsigned, threads, 2>::TempStorage));
    return 2 * max_k * sizeof(Key);
}

template <bool Candidates, bool FilterRank, int FixedK, int FixedRanks>
__global__ __launch_bounds__(threads, FixedK == 512 ? 4 : 2) void merge_fast_kernel(
    const Key* gathered, Selection result, unsigned page, unsigned rank) {
    extern __shared__ Key keys[];
    Selection out = result.row(blockIdx.x);
    size_t stride = size_t(gridDim.x) * FixedK;
    auto* r0      = gathered + size_t(blockIdx.x) * FixedK;
    if constexpr (FixedRanks == 2) {
        if (merge_pair<Candidates, FilterRank, FixedK>(r0, r0 + stride, out, keys, page, rank))
            return;
    } else {
        if (merge_quad<Candidates, FilterRank, FixedK>(r0, r0 + stride, r0 + 2 * stride,
                                                       r0 + 3 * stride, out, keys, page, rank))
            return;
    }
    merge_fallback<Candidates, FilterRank>(gathered, out, keys, FixedRanks, page, rank);
}

template <bool Candidates, bool FilterRank>
__global__ void merge_generic_kernel(const Key* gathered, Selection result, unsigned ranks,
                                     unsigned page, unsigned rank) {
    extern __shared__ Key keys[];
    merge_fallback<Candidates, FilterRank>(gathered, result.row(blockIdx.x), keys, ranks, page,
                                           rank);
}

template <bool Candidates, bool FilterRank>
void launch_merge(const Key* gathered, Selection result, int n, int k, unsigned ranks,
                  unsigned page, unsigned rank, cudaStream_t stream) {
    size_t smem  = merge_storage(k);
    bool fast_ok = !result.keys && !(reinterpret_cast<uintptr_t>(gathered) & 15);
    if (fast_ok && k == 512 && ranks == 2) {
        merge_fast_kernel<Candidates, FilterRank, 512, 2>
            <<<n, threads, smem, stream>>>(gathered, result, page, rank);
    } else if (fast_ok && k == 512 && ranks == 4) {
        merge_fast_kernel<Candidates, FilterRank, 512, 4>
            <<<n, threads, smem, stream>>>(gathered, result, page, rank);
    } else if (fast_ok && k == 2048 && ranks == 2) {
        merge_fast_kernel<Candidates, FilterRank, 2048, 2>
            <<<n, threads, smem, stream>>>(gathered, result, page, rank);
    } else if (fast_ok && k == 2048 && ranks == 4) {
        merge_fast_kernel<Candidates, FilterRank, 2048, 4>
            <<<n, threads, smem, stream>>>(gathered, result, page, rank);
    } else {
        merge_generic_kernel<Candidates, FilterRank>
            <<<n, threads, smem, stream>>>(gathered, result, ranks, page, rank);
    }
    CUDA_CHECK(cudaGetLastError());
}
} // namespace
} // namespace sm12x_attn::csa2

void csa2_candidate_block_merge(const Tensor& gathered, Csa2CandidateBlockSelection& out,
                                const ExecutionView& exec) {
    using namespace sm12x_attn::csa2;
    int dev = exec.device_id(), n = out.block_counts.numel(), k = out.block_ids.ne[0];
    auto result = output(out.block_ids, out.block_counts, out.block_keys, k, n, dev, false);
    int ranks   = gathered.numel() / (std::int64_t(n) * k);
    require(ranks > 0, "csa2: missing candidate ranks");
    check(gathered, DType::U64, std::int64_t(ranks) * n * k, dev, "gathered block keys");
    launch_merge<true, false>(ptr<Key>(gathered), result, n, k, ranks, 1, 0, cuda_stream_of(exec));
}

void csa2_index_topk_merge(const Tensor& gathered, unsigned page, unsigned rank, unsigned cp,
                           Csa2IndexerSelection& out, const ExecutionView& exec,
                           bool filter_local_rank) {
    using namespace sm12x_attn::csa2;
    int dev = exec.device_id(), n = out.slot_counts.numel(), k = out.slot_ids.ne[0];
    auto result = output(out.slot_ids, out.slot_counts, out.slot_keys, k, n, dev, false);
    require(rank < cp && page > 0, "csa2: invalid CP geometry");
    check(gathered, DType::U64, std::int64_t(cp) * n * k, dev, "gathered slot keys");
    if (filter_local_rank) {
        launch_merge<false, true>(ptr<Key>(gathered), result, n, k, cp, page, rank,
                                  cuda_stream_of(exec));
    } else {
        launch_merge<false, false>(ptr<Key>(gathered), result, n, k, cp, page, rank,
                                   cuda_stream_of(exec));
    }
}
} // namespace ninfer::ops
