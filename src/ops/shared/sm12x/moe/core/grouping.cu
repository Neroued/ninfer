#include "cuda_bridge.h"
#include "shared/sm12x/moe/core/grouping.cuh"

#include "pdl.cuh"
#include "shared/cuda/primitives/launch.h"

#include <climits>

namespace ninfer::ops::sm12x::moe {
namespace {

// Fast single-CTA grouping + prefix-sum + scatter + job build for moderate E/A (covers all
// decode/medium batches and E <= 1024 cleanly in ONE kernel launch!).
__global__ void clear_counts_and_meta_kernel(std::int32_t* counts, std::int32_t* cursors,
                                             std::int32_t* meta, std::int32_t experts) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= experts) {
        counts[idx]  = 0;
        cursors[idx] = 0;
    }
    if (idx < 8) {
        meta[idx] = 0;
    }
}

__global__ void count_routes_kernel(const std::int32_t* __restrict__ route_ids,
                                    std::int32_t tokens, std::int32_t top_k,
                                    DeviceSubset subset, DeviceValidity validity,
                                    MoeHitCounter hit_counter, std::int32_t* __restrict__ counts) {
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    const std::int32_t live = validity.live_tokens(tokens);
    const std::int32_t total = live * top_k;
    std::uint32_t* hits = nullptr;
    if (hit_counter.base) {
        const std::uint32_t bank = hit_counter.bank_dev ? (*hit_counter.bank_dev & 1U) : 0U;
        hits                     = hit_counter.base + static_cast<std::size_t>(bank) * hit_counter.bank_stride;
    }
    for (int a = blockIdx.x * blockDim.x + threadIdx.x; a < total; a += gridDim.x * blockDim.x) {
        const std::int32_t t = a / top_k;
        if (!validity.column_valid(t)) { continue; }
        const std::int32_t e = route_ids[a];
        if (!subset.valid_route(e)) { continue; }
        if (hits) { atomicAdd(&hits[e], 1U); }
        if (!subset.selects_valid(e, t)) { continue; }
        atomicAdd(&counts[e], 1);
    }
}

// Single-CTA parallel exclusive scan over E experts + dynamic tile_n job generation.
// Supports arbitrary E (loops in chunks of 256 threads, zero E <= 512 ceiling!).
__global__ void scan_and_build_jobs_kernel(const std::int32_t* __restrict__ counts,
                                           std::int32_t* __restrict__ offsets,
                                           std::int32_t* __restrict__ job_experts,
                                           std::int32_t* __restrict__ job_starts,
                                           std::int32_t* __restrict__ job_counts,
                                           std::int32_t* __restrict__ meta,
                                           std::int32_t experts, std::int32_t tile_n) {
    constexpr int kThreads = 256;
    __shared__ std::int32_t s_cnt[kThreads];
    __shared__ std::int32_t s_job[kThreads];
    __shared__ std::int32_t s_warp_cnt[8];
    __shared__ std::int32_t s_warp_job[8];
    __shared__ std::int32_t s_carry_off;
    __shared__ std::int32_t s_carry_job;
    __shared__ std::int32_t s_active;
    __shared__ std::int32_t s_max_load;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        s_carry_off = 0;
        s_carry_job = 0;
        s_active    = 0;
        s_max_load  = 0;
    }
    __syncthreads();

    for (int base = 0; base < experts; base += kThreads) {
        const int e          = base + tid;
        const std::int32_t c = (e < experts) ? counts[e] : 0;
        const std::int32_t j = (tile_n > 0) ? ((c + tile_n - 1) / tile_n) : 0;

        // Intra-warp inclusive scan
        std::int32_t wc = c;
        std::int32_t wj = j;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, wc, d);
            const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, wj, d);
            if (lane >= d) {
                wc += pc;
                wj += pj;
            }
        }
        s_cnt[tid] = wc;
        s_job[tid] = wj;
        if (lane == 31) {
            s_warp_cnt[warp] = wc;
            s_warp_job[warp] = wj;
        }
        __syncthreads();

        // Scan 8 warp totals in warp 0
        if (warp == 0) {
            std::int32_t vc = (lane < 8) ? s_warp_cnt[lane] : 0;
            std::int32_t vj = (lane < 8) ? s_warp_job[lane] : 0;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, vc, d);
                const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, vj, d);
                if (lane >= d) {
                    vc += pc;
                    vj += pj;
                }
            }
            if (lane < 8) {
                s_warp_cnt[lane] = vc;
                s_warp_job[lane] = vj;
            }
        }
        __syncthreads();

        const std::int32_t warp_c_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
        const std::int32_t warp_j_off = (warp > 0) ? s_warp_job[warp - 1] : 0;
        const std::int32_t ex_off     = s_carry_off + warp_c_off + (s_cnt[tid] - c);
        const std::int32_t ex_job     = s_carry_job + warp_j_off + (s_job[tid] - j);

        if (e < experts) {
            offsets[e] = ex_off;
            for (int k = 0; k < j; ++k) {
                const std::int32_t jb  = ex_job + k;
                const std::int32_t rem = c - k * tile_n;
                job_experts[jb]        = e;
                job_starts[jb]         = ex_off + k * tile_n;
                job_counts[jb]         = rem < tile_n ? rem : tile_n;
            }
            if (c > 0) {
                atomicAdd(&s_active, 1);
                atomicMax(&s_max_load, c);
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_carry_off += s_warp_cnt[7];
            s_carry_job += s_warp_job[7];
        }
        __syncthreads();
    }

    if (tid == 0) {
        offsets[experts] = s_carry_off;
        meta[0]          = s_carry_job; // num_jobs
        meta[1]          = s_carry_off; // total_assignments
        meta[2]          = s_active;    // active_experts
        meta[3]          = s_max_load;  // max_load
    }
}

__global__ void scatter_routes_kernel(const std::int32_t* __restrict__ route_ids,
                                      const float* __restrict__ route_weights,
                                      std::int32_t tokens, std::int32_t top_k,
                                      DeviceSubset subset, DeviceValidity validity,
                                      const std::int32_t* __restrict__ offsets,
                                      std::int32_t* __restrict__ cursors,
                                      std::int32_t* __restrict__ sorted_assign,
                                      std::int32_t* __restrict__ sorted_tokens,
                                      float* __restrict__ sorted_weights,
                                      std::int32_t* __restrict__ assign_to_packed) {
    const std::int32_t live  = validity.live_tokens(tokens);
    const std::int32_t total = live * top_k;
    for (int a = blockIdx.x * blockDim.x + threadIdx.x; a < total; a += gridDim.x * blockDim.x) {
        const std::int32_t t = a / top_k;
        if (!validity.column_valid(t)) {
            if (assign_to_packed) { assign_to_packed[a] = -1; }
            continue;
        }
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) {
            if (assign_to_packed) { assign_to_packed[a] = -1; }
            continue;
        }
        // Route IDs are distinct within a token. An expert covering the
        // entire live prefix can use token order directly, even in a skewed batch.
        const int rank = offsets[e+1] - offsets[e] == live ? t : atomicAdd(&cursors[e], 1);
        const std::int32_t pos = offsets[e] + rank;
        sorted_assign[pos]     = a;
        sorted_tokens[pos]     = t;
        sorted_weights[pos]    = route_weights[a];
        if (assign_to_packed) { assign_to_packed[a] = pos; }
    }
    if (assign_to_packed) {
        for (int a = total + blockIdx.x * blockDim.x + threadIdx.x; a < tokens * top_k;
             a += gridDim.x * blockDim.x) {
            assign_to_packed[a] = -1;
        }
    }
}


// Single-CTA fused grouping (clear + count + scan + build_jobs + scatter) in SMEM:
// Replaces 4 serial kernel launches and eliminates all global count/cursor atomics.
// Dynamic SMEM layout: [s_counts: experts] [s_offsets: experts] [s_ranks: total_a]
__global__ void moe_group_single_block_kernel(const std::int32_t* route_ids,
                                              const float* route_weights, std::int32_t tokens,
                                              std::int32_t experts, std::int32_t top_k,
                                              std::int32_t tile_n, DeviceSubset subset,
                                              DeviceValidity validity, MoeHitCounter hit_counter,
                                              GroupedRoutingBuffers buf, bool pdl_wait,
                                              bool pdl_trigger, int split) {
    constexpr int kThreads = 256;
    extern __shared__ std::int32_t s_dyn[];
    std::int32_t* s_counts  = s_dyn;
    std::int32_t* s_offsets = s_counts + experts;
    std::int32_t* s_ranks   = s_offsets + experts;

    __shared__ std::int32_t s_cnt[kThreads];
    __shared__ std::int32_t s_job[kThreads];
    __shared__ std::int32_t s_warp_cnt[8];
    __shared__ std::int32_t s_warp_job[8];
    __shared__ std::int32_t s_carry_off;
    __shared__ std::int32_t s_carry_job;
    __shared__ std::int32_t s_active;
    __shared__ std::int32_t s_max_load;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (pdl_trigger && tid == 0) { pdl::trigger_dependents(); }

    for (int e = tid; e < experts; e += kThreads) { s_counts[e] = 0; }
    if (tid == 0) {
        s_carry_off = 0;
        s_carry_job = 0;
        s_active    = 0;
        s_max_load  = 0;
    }
    __syncthreads();
    if (pdl_wait) { pdl::wait_for_dependencies(); }

    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    const std::int32_t live  = validity.live_tokens(tokens);
    const std::int32_t total = live * top_k;
    std::uint32_t* hits      = nullptr;
    if (hit_counter.base) {
        const std::uint32_t bank = hit_counter.bank_dev ? (*hit_counter.bank_dev & 1U) : 0U;
        hits                     = hit_counter.base +
               static_cast<std::size_t>(bank) * hit_counter.bank_stride;
    }

    // 1. Count + assign per-expert intra-group rank in SMEM (0 global count atomics)
    for (int a = tid; a < total; a += kThreads) {
        const std::int32_t t = a / top_k;
        std::int32_t rk      = -1;
        if (validity.column_valid(t)) {
            const std::int32_t e = route_ids[a];
            if (subset.valid_route(e)) {
                if (hits) { atomicAdd(&hits[e], 1U); }
                if (subset.selects_valid(e, t)) { rk = atomicAdd(&s_counts[e], 1); }
            }
        }
        s_ranks[a] = rk;
    }
    __syncthreads();

    // 2. Exclusive scan over experts + emit job descriptors + publish counts/offsets
    for (int base = 0; base < experts; base += kThreads) {
        const int e          = base + tid;
        const std::int32_t c = (e < experts) ? s_counts[e] : 0;
        // The single-CTA scratch bounds both counts below 2^15. Scan the
        // two job counts together and grow the lists from opposite ends
        // of the expert domain. There is at most one job per expert here.
        const int j = split ? (c > split ? 1 << 16 : int(c > 0))
                            : (tile_n > 0 ? (c + tile_n - 1) / tile_n : 0);

        std::int32_t wc = c;
        std::int32_t wj = j;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, wc, d);
            const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, wj, d);
            if (lane >= d) {
                wc += pc;
                wj += pj;
            }
        }
        s_cnt[tid] = wc;
        s_job[tid] = wj;
        if (lane == 31) {
            s_warp_cnt[warp] = wc;
            s_warp_job[warp] = wj;
        }
        __syncthreads();

        if (warp == 0) {
            std::int32_t vc = (lane < 8) ? s_warp_cnt[lane] : 0;
            std::int32_t vj = (lane < 8) ? s_warp_job[lane] : 0;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const std::int32_t pc = __shfl_up_sync(0xFFFFFFFFU, vc, d);
                const std::int32_t pj = __shfl_up_sync(0xFFFFFFFFU, vj, d);
                if (lane >= d) {
                    vc += pc;
                    vj += pj;
                }
            }
            if (lane < 8) {
                s_warp_cnt[lane] = vc;
                s_warp_job[lane] = vj;
            }
        }
        __syncthreads();

        const std::int32_t warp_c_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0;
        const std::int32_t warp_j_off = (warp > 0) ? s_warp_job[warp - 1] : 0;
        const std::int32_t ex_off     = s_carry_off + warp_c_off + (s_cnt[tid] - c);
        const std::int32_t ex_job     = s_carry_job + warp_j_off + (s_job[tid] - j);

        if (e < experts) {
            s_offsets[e]   = ex_off;
            buf.counts[e]  = c;
            buf.offsets[e] = ex_off;
            if (split && c) {
                const int jb        = c > split ? experts - 1 - (ex_job >> 16) : ex_job & 65535;
                buf.job_experts[jb] = e;
                buf.job_starts[jb]  = ex_off;
                buf.job_counts[jb]  = c;
            }
            for (int k = 0; k < (split ? 0 : j); ++k) {
                const std::int32_t jb  = ex_job + k;
                const std::int32_t rem = c - k * tile_n;
                buf.job_experts[jb]    = e;
                buf.job_starts[jb]     = ex_off + k * tile_n;
                buf.job_counts[jb]     = rem < tile_n ? rem : tile_n;
            }
            if (c > 0) {
                atomicAdd(&s_active, 1);
                atomicMax(&s_max_load, c);
            }
        }
        __syncthreads();

        if (tid == 0) {
            s_carry_off += s_warp_cnt[7];
            s_carry_job += s_warp_job[7];
        }
        __syncthreads();
    }

    if (tid == 0) {
        buf.counts[experts]  = 0;
        buf.offsets[experts] = s_carry_off;
        if (split) {
            buf.meta[4] = 0;
            buf.meta[5] = s_carry_job & 65535;
            buf.meta[6] = experts - (s_carry_job >> 16);
            buf.meta[7] = s_carry_job >> 16;
        }
        buf.meta[0]          = split ? s_active : s_carry_job;
        buf.meta[1]          = s_carry_off;
        buf.meta[2]          = s_active;
        buf.meta[3]          = s_max_load;
    }

    // 3. Direct lock-free scatter using SMEM offsets + ranks
    for (int a = tid; a < total; a += kThreads) {
        const std::int32_t rk = s_ranks[a];
        if (rk >= 0) {
            const std::int32_t e    = route_ids[a];
            const std::int32_t pos  = s_offsets[e] + (s_counts[e] == live ? a / top_k : rk);
            buf.sorted_assign[pos]  = a;
            buf.sorted_tokens[pos]  = a / top_k;
            buf.sorted_weights[pos] = route_weights[a];
            if (buf.assign_to_packed) { buf.assign_to_packed[a] = pos; }
        } else if (buf.assign_to_packed) {
            buf.assign_to_packed[a] = -1;
        }
    }
    if (buf.assign_to_packed) {
        for (int a = total + tid; a < tokens * top_k; a += kThreads) {
            buf.assign_to_packed[a] = -1;
        }
    }
}

// A short group fits a single job. All other jobs cover at least
// eight assignments except for the final tile of each expert, so the
// existing E + floor(A/8) job capacity suffices even for mixed loads.
__global__ void partition_expert_tiles(GroupedRoutingBuffers buf, int experts,
                                       ExpertTiles tiles, bool column_major) {
    // A short, balanced population benefits from retaining adjacent
    // jobs for the same weights. No regrouping is needed in that case.
    if (column_major && buf.meta[3] <= 512 && buf.meta[2] > 16) { return; }
    constexpr int buckets = ExpertTiles::count;
    __shared__ int size[buckets], cursor[buckets], rounds;
    const int tid = threadIdx.x;
    if (tid < buckets) { size[tid] = 0; }
    if (tid == 0) { rounds = 1; }
    __syncthreads();
    for (int e = tid; e < experts; e += blockDim.x) {
        const int n = buf.counts[e];
        if (!n) { continue; }
        int b = 0;
#pragma unroll
        for (int i = 0; i < buckets - 1; ++i) { b += n > tiles.upper[i]; }
        const int jobs = (n + tiles.columns[b] - 1) / tiles.columns[b];
        buf.cursors[e] = b;
        atomicAdd(&size[b], jobs);
        if (column_major) { atomicMax(&rounds, jobs); }
    }
    __syncthreads();
    if (tid < buckets) {
        int start = 0;
        for (int i = 0; i < tid; ++i) { start += size[i]; }
        cursor[tid]           = start;
        buf.meta[4 + 2 * tid] = start;
        buf.meta[5 + 2 * tid] = size[tid];
    }
    for (int round = 0; round < rounds; ++round) {
        __syncthreads();
        for (int e = tid; e < experts; e += blockDim.x) {
            const int n = buf.counts[e];
            if (!n) { continue; }
            const int b = buf.cursors[e], width = tiles.columns[b];
            if (round * width >= n) { continue; }
            const int jobs = column_major ? 1 : (n + width - 1) / width;
            int j          = atomicAdd(&cursor[b], jobs);
            for (int i = 0; i < jobs; ++i, ++j) {
                const int col      = (round + i) * width;
                buf.job_experts[j] = e;
                buf.job_starts[j]  = buf.offsets[e] + col;
                buf.job_counts[j]  = min(width, n - col);
            }
        }
    }
}

} // namespace

void launch_expert_tiles(GroupedRoutingBuffers buf, int experts, ExpertTiles tiles,
                         cudaStream_t stream, bool column_major) {
    partition_expert_tiles<<<1, 256, 0, stream>>>(buf, experts, tiles, column_major);
    CUDA_CHECK(cudaGetLastError());
}

bool launch_moe_grouping(const std::int32_t* route_ids, const float* route_weights,
                         std::int32_t tokens, std::int32_t experts, std::int32_t top_k,
                         std::int32_t tile_n, DeviceSubset subset, DeviceValidity validity,
                         MoeHitCounter hit_counter, GroupedRoutingBuffers buf, cudaStream_t stream,
                         bool pdl_wait, bool pdl_trigger, const ExpertTiles* two_buckets) {
    const int split       = two_buckets ? two_buckets->upper[0] : 0;
    constexpr int kThr    = 256;
    const int total_a     = tokens * top_k;
    const std::size_t dyn_smem =
        (static_cast<std::size_t>(experts) * 2U + static_cast<std::size_t>(total_a)) *
        sizeof(std::int32_t);
    if (experts > 0 && dyn_smem <= 44U * 1024U) {
        if (pdl_wait) {
            CUDA_CHECK(pdl::launch_dependent(
                pdl::LaunchConfig{dim3(1), dim3(kThr), dyn_smem, stream},
                moe_group_single_block_kernel, route_ids, route_weights, tokens, experts, top_k,
                tile_n, subset, validity, hit_counter, buf, true, pdl_trigger, split));
        } else {
            moe_group_single_block_kernel<<<1, kThr, dyn_smem, stream>>>(
                route_ids, route_weights, tokens, experts, top_k, tile_n, subset, validity,
                hit_counter, buf, false, pdl_trigger, split);
            CUDA_CHECK(cudaGetLastError());
        }
        return pdl_trigger;
    }
    const int clear_blocks = (experts + 1 + kThr - 1) / kThr;
    clear_counts_and_meta_kernel<<<clear_blocks, kThr, 0, stream>>>(buf.counts, buf.cursors,
                                                                    buf.meta, experts);
    CUDA_CHECK(cudaGetLastError());

    const int route_blocks = (total_a + kThr - 1) / kThr;
    if (route_blocks > 0) {
        count_routes_kernel<<<route_blocks, kThr, 0, stream>>>(
            route_ids, tokens, top_k, subset, validity, hit_counter, buf.counts);
        CUDA_CHECK(cudaGetLastError());
    }

    scan_and_build_jobs_kernel<<<1, kThr, 0, stream>>>(buf.counts, buf.offsets, buf.job_experts,
                                                       buf.job_starts, buf.job_counts, buf.meta,
                                                       experts, tile_n);
    CUDA_CHECK(cudaGetLastError());

    if (route_blocks > 0) {
        scatter_routes_kernel<<<route_blocks, kThr, 0, stream>>>(
            route_ids, route_weights, tokens, top_k, subset, validity, buf.offsets,
            buf.cursors, buf.sorted_assign, buf.sorted_tokens, buf.sorted_weights,
            buf.assign_to_packed);
        CUDA_CHECK(cudaGetLastError());
    }
    if (two_buckets) { launch_expert_tiles(buf, experts, *two_buckets, stream); }
    return false;
}

} // namespace ninfer::ops::sm12x::moe
