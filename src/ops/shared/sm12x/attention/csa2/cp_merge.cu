#include "indexer_select.cuh"

namespace ninfer::ops {
namespace sm12x_attn::csa {
namespace {
template <bool Candidates>
__global__ void merge_kernel(const Key* gathered, Selection result, unsigned ranks, unsigned page,
                             unsigned rank) {
    __shared__ Key keys[2 * max_k];
    Selection out = result.row(blockIdx.x);
    int k         = out.k;
    // Descending rank lists form a bitonic sequence when the second is
    // reversed. One compare-exchange stage retains the global best half.
    // Duplicate winners require refilling from below the cut.
    if (ranks == 2 && !out.keys) {
        auto* left     = gathered + size_t(blockIdx.x) * k;
        auto* right    = left + size_t(gridDim.x) * k;
        bool unordered = false;
        for (int i = threadIdx.x; i < k; i += threads) {
            if (i && (left[i] > left[i - 1] || right[i] > right[i - 1])) unordered = true;
            Key a = left[i], b = right[k - 1 - i], key = a > b ? a : b;
            if constexpr (!Candidates)
                if (((~unsigned(key)) / page) % ranks != rank) key = 0;
            keys[i] = key;
        }
        if (!__syncthreads_or(unordered)) {
            bool complete = k <= 512 ? publish_ids<2, Candidates>(keys, out)
                                     : publish_ids<8, Candidates>(keys, out);
            if (complete) return;
        }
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
} // namespace sm12x_attn::csa

void csa2_candidate_block_merge(const Tensor& gathered, Csa2CandidateBlockSelection& out,
                                const ExecutionView& exec) {
    using namespace sm12x_attn::csa;
    int dev = exec.device_id(), n = out.block_counts.numel(), k = out.block_ids.ne[0];
    auto result = output(out.block_ids, out.block_counts, out.block_keys, k, n, dev, false);
    int ranks   = gathered.numel() / (std::int64_t(n) * k);
    require(ranks > 0, "csa2: missing candidate ranks");
    check(gathered, DType::U64, std::int64_t(ranks) * n * k, dev, "gathered block keys");
    merge_kernel<true>
        <<<n, threads, 0, cuda_stream_of(exec)>>>(ptr<Key>(gathered), result, ranks, 1, 0);
    CUDA_CHECK(cudaGetLastError());
}

void csa2_index_topk_merge(const Tensor& gathered, unsigned page, unsigned rank, unsigned cp,
                           Csa2IndexerSelection& out, const ExecutionView& exec) {
    using namespace sm12x_attn::csa;
    int dev = exec.device_id(), n = out.slot_counts.numel(), k = out.slot_ids.ne[0];
    auto result = output(out.slot_ids, out.slot_counts, out.slot_keys, k, n, dev, false);
    require(rank < cp && page > 0, "csa2: invalid CP geometry");
    check(gathered, DType::U64, std::int64_t(cp) * n * k, dev, "gathered slot keys");
    merge_kernel<false>
        <<<n, threads, 0, cuda_stream_of(exec)>>>(ptr<Key>(gathered), result, cp, page, rank);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace ninfer::ops
