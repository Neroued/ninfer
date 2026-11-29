#include "ops/moe/kernels/cuda/block_scaled/grouping.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/fp8/launch.h"
#include "ops/moe/kernels/cuda/block_scaled/output.cuh"
#include "ops/moe/kernels/cuda/block_scaled/pool_down.cuh"

#include <algorithm>
#include <climits>
#include <stdexcept>

namespace ninfer::ops::detail::moe_cuda::block_scaled {
namespace {

__device__ __forceinline__ int resolve_live_tokens(const std::uint32_t* active_tokens_dev,
                                                   int max_tokens) {
    if (!active_tokens_dev) return max_tokens;
    const std::uint32_t v = *active_tokens_dev;
    return v < static_cast<std::uint32_t>(max_tokens) ? static_cast<int>(v) : max_tokens;
}

__global__ void count_assignments(const int* ids, ExpertSubsetKind kind, const int* mask,
                                  int* counts, int max_tokens,
                                  const std::uint32_t* active_tokens_dev) {
    __shared__ int histogram[kExperts];
    for (int e = threadIdx.x; e < kExperts; e += blockDim.x) { histogram[e] = 0; }
    __syncthreads();
    const int live_assignments = resolve_live_tokens(active_tokens_dev, max_tokens) * kTopK;
    const int a                = blockIdx.x * blockDim.x + threadIdx.x;
    if (a < live_assignments) {
        const int e = ids[a];
        if (expert_in_subset(kind, mask, e)) { atomicAdd(histogram + e, 1); }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < kExperts; e += blockDim.x) {
        if (histogram[e]) { atomicAdd(counts + e, histogram[e]); }
    }
}

__global__ void scan_assignments(Groups g, int columns) {
    __shared__ int scan[kExperts];
    const int e     = threadIdx.x;
    const int count = g.counts[e];
    publish_load_range<kExperts>(g.load_range, count);
    scan[e] = count;
    __syncthreads();
#pragma unroll
    for (int delta = 1; delta < kExperts; delta *= 2) {
        const int preceding = e >= delta ? scan[e - delta] : 0;
        __syncthreads();
        scan[e] += preceding;
        __syncthreads();
    }
    g.offsets[e] = e ? scan[e - 1] : 0;
    g.cursors[e] = g.offsets[e];
    if (e == kExperts - 1) { g.offsets[kExperts] = scan[e]; }
    __syncthreads();
    const int jobs = (count + columns - 1) / columns;
    scan[e]        = jobs;
    __syncthreads();
#pragma unroll
    for (int delta = 1; delta < kExperts; delta *= 2) {
        const int preceding = e >= delta ? scan[e - delta] : 0;
        __syncthreads();
        scan[e] += preceding;
        __syncthreads();
    }
    const int first = e ? scan[e - 1] : 0;
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[first + j] = e;
        g.job_columns[first + j] = j * columns;
    }
    if (e == kExperts - 1) { *g.jobs = scan[e]; }
}

__device__ __forceinline__ bool fully_covered_groups(Groups groups, int assignments) {
    const int tokens = assignments / kTopK;
    return groups.load_range && groups.load_range[0] == tokens && groups.load_range[1] == tokens;
}

__global__ void index_assignments(const int* ids, ExpertSubsetKind kind, const int* mask, Groups g,
                                  int max_tokens, const std::uint32_t* active_tokens_dev,
                                  float* output, int minimum_experts, int expert_limit,
                                  int token_threshold) {
    const int live_tokens      = resolve_live_tokens(active_tokens_dev, max_tokens);
    const int live_assignments = live_tokens * kTopK;
    const int a                = blockIdx.x * blockDim.x + threadIdx.x;
    if (output &&
        !pool_writes_output(g.load_range, minimum_experts, expert_limit, token_threshold)) {
        const int elements = live_tokens * kHidden;
        for (int i = a * 4; i < elements; i += gridDim.x * blockDim.x * 4)
            common::store_vec(output + i, make_float4(0, 0, 0, 0));
    }
    if (a >= live_assignments) { return; }
    const int expert = ids[a];
    if (!expert_in_subset(kind, mask, expert)) {
        if (g.inverse) { g.inverse[a] = -1; }
        return;
    }
    const int packed      = fully_covered_groups(g, live_assignments)
                                ? g.offsets[expert] + a / kTopK
                                : atomicAdd(g.cursors + expert, 1);
    g.assignments[packed] = a;
    if (g.inverse) { g.inverse[a] = packed; }
}

__global__ void group_small(const int* ids, ExpertSubsetKind kind, const int* mask, Groups g,
                            int max_tokens, const std::uint32_t* active_tokens_dev, int columns) {
    __shared__ int counts[kExperts], ranks[640], scan[kExperts];
    const int live_assignments = resolve_live_tokens(active_tokens_dev, max_tokens) * kTopK;
    const int tid              = threadIdx.x;
    counts[tid]                = 0;
    __syncthreads();
    for (int a = tid; a < live_assignments; a += kExperts) {
        const int e = ids[a];
        ranks[a]    = expert_in_subset(kind, mask, e) ? atomicAdd(counts + e, 1) : -1;
    }
    __syncthreads();
    const int count = counts[tid];
    publish_load_range<kExperts>(g.load_range, count);
    scan[tid] = count;
    __syncthreads();
#pragma unroll
    for (int delta = 1; delta < kExperts; delta *= 2) {
        const int preceding = tid >= delta ? scan[tid - delta] : 0;
        __syncthreads();
        scan[tid] += preceding;
        __syncthreads();
    }
    const int begin = tid ? scan[tid - 1] : 0;
    g.offsets[tid]  = begin;
    if (tid == kExperts - 1) { g.offsets[kExperts] = scan[tid]; }
    const int jobs = (count + columns - 1) / columns;
    __syncthreads();
    scan[tid] = jobs;
    __syncthreads();
#pragma unroll
    for (int delta = 1; delta < kExperts; delta *= 2) {
        const int preceding = tid >= delta ? scan[tid - delta] : 0;
        __syncthreads();
        scan[tid] += preceding;
        __syncthreads();
    }
    const int first = tid ? scan[tid - 1] : 0;
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[first + j] = tid;
        g.job_columns[first + j] = j * columns;
    }
    if (tid == kExperts - 1) { *g.jobs = scan[tid]; }
    const bool ordered = fully_covered_groups(g, live_assignments);
    for (int a = tid; a < live_assignments; a += kExperts) {
        const int packed =
            ranks[a] >= 0 ? g.offsets[ids[a]] + (ordered ? a / kTopK : ranks[a]) : -1;
        if (g.inverse) { g.inverse[a] = packed; }
        if (packed >= 0) { g.assignments[packed] = a; }
    }
}

template <class Output>
__global__ void reduce(Storage storage, const float* coefficients, Output output, int max_tokens,
                       const std::uint32_t* active_tokens_dev) {
    const int live_elements = resolve_live_tokens(active_tokens_dev, max_tokens) * kHidden;
    const int i             = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < live_elements) {
        const int token = i / kHidden;
        const bool live = output.is_live(token);
        output.store(
            i, output.initial(i, live) + routed_value(token, i % kHidden, storage, coefficients),
            live);
    }
}

// One 512-thread CTA emits column layer j across all experts. Its first output
// index is sum_e min(j, jobs_e), followed by the prefix of experts with jobs_e > j.
// Only the job metadata changes; packed assignments and GU products keep their offsets.
template <bool PreserveBalanced>
__global__ void order_jobs(Groups g, int columns) {
    __shared__ int warp_offsets[16], warp_before[16], base;
    const int e = threadIdx.x, lane = e & 31, warp = e >> 5;
    const int jobs = (g.counts[e] + columns - 1) / columns;
    const int j    = blockIdx.x;
    if constexpr (PreserveBalanced) {
        int maximum = jobs;
#pragma unroll
        for (int d = 16; d; d /= 2)
            maximum = max(maximum, __shfl_down_sync(0xffffffff, maximum, d));
        if (!lane) warp_before[warp] = maximum;
        __syncthreads();
        if (!warp) {
            int total = lane < 16 ? warp_before[lane] : 0;
#pragma unroll
            for (int d = 16; d; d /= 2) total = max(total, __shfl_down_sync(0xffffffff, total, d));
            if (!lane) base = total;
        }
        __syncthreads();
        // GU consumed expert-major jobs. Keeping adjacent pairs reuses their
        // weights; larger hotspot groups retain column ordering for scheduling.
        // The predicate is uniform and derived solely from Device group counts.
        if (base <= 2) return;
    }
    const int value = int(jobs > j);
    int prefix = value, before = min(j, jobs);
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int preceding = __shfl_up_sync(0xffffffff, prefix, d);
        if (lane >= d) { prefix += preceding; }
    }
#pragma unroll
    for (int d = 16; d; d /= 2) { before += __shfl_down_sync(0xffffffff, before, d); }
    if (lane == 31) { warp_offsets[warp] = prefix; }
    if (!lane) { warp_before[warp] = before; }
    __syncthreads();
    if (!warp) {
        int total     = lane < 16 ? warp_offsets[lane] : 0;
        const int own = total;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int preceding = __shfl_up_sync(0xffffffff, total, d);
            if (lane >= d) { total += preceding; }
        }
        if (lane < 16) { warp_offsets[lane] = total - own; }
        int sum = lane < 16 ? warp_before[lane] : 0;
#pragma unroll
        for (int d = 16; d; d /= 2) { sum += __shfl_down_sync(0xffffffff, sum, d); }
        if (!lane) { base = sum; }
    }
    __syncthreads();
    if (value) {
        const int index      = base + warp_offsets[warp] + prefix - 1;
        g.job_experts[index] = e;
        g.job_columns[index] = j * columns;
    }
}

} // namespace

void launch_column_jobs(Groups groups, int tokens, int columns, bool preserve_balanced,
                        CudaExecutionView execution) {
    // Stream ordering is the lifetime boundary: GU must finish reading the
    // expert-major metadata before this launch overwrites it for down.
    if (tokens <= columns) { return; }
    if (!groups.counts) { throw std::logic_error("job ordering requires counted groups"); }
    if (preserve_balanced)
        order_jobs<true><<<(tokens + columns - 1) / columns, kExperts, 0, execution.stream()>>>(
            groups, columns);
    else
        order_jobs<false><<<(tokens + columns - 1) / columns, kExperts, 0, execution.stream()>>>(
            groups, columns);
    CUDA_CHECK(cudaGetLastError());
}

void launch(const Tensor& x, const CudaSwiGLUExperts& experts, const ExpertRoutes& routes,
            ExpertSubset subset, const ScaledSwiGLUTerm* shared, MoeEpilogue mode,
            Tensor& destination, const Plan& plan, const Storage& s, CudaExecutionView execution,
            Preparation prepared) {
    const auto stream = execution.stream();
    if (subset.kind != ExpertSubsetKind::None && plan.vector) {
        if (plan.format == QType::NVFP4) {
            nvfp4::launch_vector(x, experts, routes, subset, shared != nullptr, mode, destination,
                                 s, plan, execution);
        } else {
            fp8::launch_vector(x, experts, routes, subset, shared != nullptr, mode, destination, s,
                               plan, execution);
        }
        if (!shared) { return; }
    } else if (subset.kind != ExpertSubsetKind::None) {
        const int assignments = x.ne[1] * kTopK;
        const auto* ids       = static_cast<const int*>(routes.ids.data);
        const auto* mask      = static_cast<const int*>(subset.mask.data);
        // Pool contraction owns every output element before other experts add.
        // Decide whether clearing is needed after grouping publishes its load range.
        const bool deferred_clear =
            s.routed_sum && plan.pool_expert_limit && !plan.single_block_grouping;
        auto input_storage = s;
        if (deferred_clear) input_storage.routed_sum = nullptr;
        if (plan.format == QType::NVFP4) {
            nvfp4::launch_input(x, experts, input_storage, execution, !prepared.route_counts);
        } else {
            fp8::launch_input(x, experts, input_storage, execution, !prepared.route_counts);
        }
        if (plan.single_block_grouping) {
            group_small<<<1, kExperts, 0, stream>>>(ids, subset.kind, mask, s.groups, x.ne[1],
                                                    prepared.active_tokens_dev, plan.job_columns());
            CUDA_CHECK(cudaGetLastError());
        } else {
            if (!prepared.route_counts) {
                count_assignments<<<(assignments + 255) / 256, 256, 0, stream>>>(
                    ids, subset.kind, mask, s.groups.counts, x.ne[1], prepared.active_tokens_dev);
                CUDA_CHECK(cudaGetLastError());
            }
            scan_assignments<<<1, kExperts, 0, stream>>>(s.groups, plan.job_columns());
            CUDA_CHECK(cudaGetLastError());
            const int index_blocks = (assignments + 255) / 256;
            const int blocks       = deferred_clear
                                         ? std::max(index_blocks, 2 * execution.multiprocessor_count())
                                         : index_blocks;
            index_assignments<<<blocks, 256, 0, stream>>>(
                ids, subset.kind, mask, s.groups, x.ne[1], prepared.active_tokens_dev,
                deferred_clear ? s.routed_sum : nullptr, plan.pool_min_experts,
                plan.pool_expert_limit, plan.pool_token_threshold);
            CUDA_CHECK(cudaGetLastError());
        }
        if (plan.format == QType::NVFP4) {
            nvfp4::launch_experts(x, experts, routes, plan, s, execution);
        } else {
            fp8::launch_experts(x, experts, routes, plan, s, execution);
        }
    }
    if (shared) {
        launch_shared(x, *shared, routes, mode, destination, s, plan, execution,
                      prepared.shared_activation);
    } else {
        with_output(destination, mode, [&](auto output) {
            const int elements = x.ne[1] * kHidden;
            reduce<<<(elements + 255) / 256, 256, 0, stream>>>(
                s, static_cast<const float*>(routes.coefficients.data), output, x.ne[1],
                prepared.active_tokens_dev);
        });
        CUDA_CHECK(cudaGetLastError());
    }
}
} // namespace ninfer::ops::detail::moe_cuda::block_scaled
