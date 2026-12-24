#include "indexer_select.cuh"

namespace ninfer::ops {
namespace sm12x_attn::csa2 {
namespace {
// Gathered streams are consumed once. Give dirty ID lines priority in L2.
__device__ ulonglong2 load_pair(const Key* p, std::uint64_t policy) {
    ulonglong2 value;
    asm("ld.global.L2::cache_hint.v2.u64 {%0,%1}, [%2], %3;"
        : "=l"(value.x), "=l"(value.y)
        : "l"(p), "l"(policy));
    return value;
}

// For short ID ranges, a word per thread replaces the full-width radix
// sort. The bit test also detects candidate duplicates that require refill.
template <bool Candidates>
__device__ bool merge_pair(const Key* left, const Key* right, Selection out, Key* keys,
                           unsigned page, unsigned rank) {
    __shared__ unsigned mask[threads];
    __shared__ int sums[threads / 32];
    int t = threadIdx.x, lane = t % 32, warp = t / 32;
    mask[t] = 0;
    __syncthreads();
    auto policy    = common::l2_streaming_policy();
    bool unordered = false, wide = false, duplicate = false;
    for (int i = t * 2; i < out.k; i += threads * 2) {
        int j    = out.k - 2 - i;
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
            if constexpr (!Candidates)
                if (((id / page) & 1) != rank) x = 0;
            keys[i + v] = x;
            if (x) {
                if (id < threads * 32) {
                    unsigned bit = 1u << (id & 31);
                    duplicate |= (atomicOr(mask + id / 32, bit) & bit) != 0;
                } else
                    wide = true;
            }
        }
    }
    if (__syncthreads_or(unordered || duplicate)) return false;
    if (__syncthreads_or(wide))
        return out.k <= 512 ? publish_ids<2, Candidates>(keys, out)
                            : publish_ids<8, Candidates>(keys, out);
    unsigned bits = mask[t];
    int n = __popc(bits), sum = n;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffffu, sum, d);
        if (lane >= d) sum += y;
    }
    if (lane == 31) sums[warp] = sum;
    __syncthreads();
    int prefix = lane < threads / 32 ? sums[lane] : 0;
#pragma unroll
    for (int d = 1; d < threads / 32; d *= 2) {
        int y = __shfl_up_sync(0xffffffffu, prefix, d);
        if (lane >= d) prefix += y;
    }
    int before = __shfl_sync(0xffffffffu, prefix, (warp + 7) % 8);
    int live   = __shfl_sync(0xffffffffu, prefix, 7);
    int off    = sum - n + (warp ? before : 0);
    auto* ids  = reinterpret_cast<int*>(keys);
    for (; bits; bits &= bits - 1) ids[off++] = 32 * t + __ffs(bits) - 1;
    __syncthreads();
    if (!t) *out.count = live;
    auto retained = common::l2_retained_policy();
    for (int i = t; i < out.k; i += threads) {
        int value = i < live ? ids[i] : -1;
        asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;" ::"l"(out.ids + i), "r"(value),
                     "l"(retained)
                     : "memory");
    }
    return true;
}

constexpr size_t merge_storage(int k) {
    // Scratch also covers the rounded-up bitonic merge for arbitrary k.
    if (k <= 512)
        return std::max(1024 * sizeof(Key),
                        sizeof(cub::BlockRadixSort<unsigned, threads, 2>::TempStorage));
    return 2 * max_k * sizeof(Key);
}

template <bool Candidates>
__global__ void merge_kernel(const Key* gathered, Selection result, unsigned ranks, unsigned page,
                             unsigned rank) {
    extern __shared__ Key keys[];
    Selection out = result.row(blockIdx.x);
    int k         = out.k;
    // Descending rank lists form a bitonic sequence when the second is
    // reversed. One compare-exchange stage retains the global best half.
    // Duplicate winners require refilling from below the cut.
    if (ranks == 2 && !out.keys && (k == 512 || k == 2048) &&
        !(reinterpret_cast<uintptr_t>(gathered) & 15)) {
        auto* left  = gathered + size_t(blockIdx.x) * k;
        auto* right = left + size_t(gridDim.x) * k;
        if (merge_pair<Candidates>(left, right, out, keys, page, rank)) return;
    }
    for (int i = threadIdx.x; i < k; i += threads) keys[i] = gathered[size_t(blockIdx.x) * k + i];
    __syncthreads();
    for (unsigned r = 1; r < ranks; r++) {
        size_t start = (size_t(r) * gridDim.x + blockIdx.x) * k;
        for (int i = threadIdx.x; i < k; i += threads) keys[k + i] = gathered[start + i];
        __syncthreads();
        if constexpr (Candidates) {
            sort_keys<true>(keys, 2 * k);
            // Inputs are unique per rank. The earlier duplicate has the higher score.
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
    publish_selection(keys, out, page, rank, Candidates ? 1 : ranks, ranks > 1);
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
    merge_kernel<true><<<n, threads, merge_storage(k), cuda_stream_of(exec)>>>(ptr<Key>(gathered),
                                                                               result, ranks, 1, 0);
    CUDA_CHECK(cudaGetLastError());
}

void csa2_index_topk_merge(const Tensor& gathered, unsigned page, unsigned rank, unsigned cp,
                           Csa2IndexerSelection& out, const ExecutionView& exec) {
    using namespace sm12x_attn::csa2;
    int dev = exec.device_id(), n = out.slot_counts.numel(), k = out.slot_ids.ne[0];
    auto result = output(out.slot_ids, out.slot_counts, out.slot_keys, k, n, dev, false);
    require(rank < cp && page > 0, "csa2: invalid CP geometry");
    check(gathered, DType::U64, std::int64_t(cp) * n * k, dev, "gathered slot keys");
    merge_kernel<false><<<n, threads, merge_storage(k), cuda_stream_of(exec)>>>(
        ptr<Key>(gathered), result, cp, page, rank);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
