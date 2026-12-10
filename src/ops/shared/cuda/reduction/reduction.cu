#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/reduction.h"
#include "common/base/operands.h"
#include "common/numeric/math.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kStatsTile   = 8192;
constexpr int kStatsBlock  = 256;
constexpr int kColumnSlab  = 65535;

constexpr int num_partials(int rows) noexcept { return (rows - 1) / kStatsTile + 1; }

template <bool Fp32Logits>
__device__ __forceinline__ float load_logit(const void* ptr, std::int64_t idx) {
    if constexpr (Fp32Logits) {
        return static_cast<const float*>(ptr)[idx];
    } else {
        return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[idx]);
    }
}

// Single-column target_logprobs: uses vectorized 128-bit loads when aligned and valid_rows is large.
template <bool Fp32Logits, int BlockSize>
__launch_bounds__(BlockSize) __global__
    void target_logprobs_kernel(const void* __restrict__ logits,
                                const std::int32_t* __restrict__ target_ids,
                                float* __restrict__ output, std::int32_t valid_rows,
                                std::int32_t physical_rows) {
    const std::int32_t col  = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(col) * physical_rows;
    const int tid           = static_cast<int>(threadIdx.x);

    float local_max = -CUDART_INF_F;
    if constexpr (!Fp32Logits) {
        const auto* row_ptr = static_cast<const __nv_bfloat16*>(logits) + base;
        const bool aligned  = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15U) == 0U;
        const int vec_n     = aligned ? (valid_rows >> 3) : 0;
        for (int v = tid; v < vec_n; v += BlockSize) {
            const uint4 raw = common::load_vec<uint4>(row_ptr + v * 8);
            const auto* h2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(h2[k]);
                local_max      = fmaxf(local_max, fmaxf(f.x, f.y));
            }
        }
        for (int r = vec_n * 8 + tid; r < valid_rows; r += BlockSize) {
            local_max = fmaxf(local_max, __bfloat162float(row_ptr[r]));
        }
    } else {
        const auto* row_ptr = static_cast<const float*>(logits) + base;
        const bool aligned  = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15U) == 0U;
        const int vec_n     = aligned ? (valid_rows >> 2) : 0;
        for (int v = tid; v < vec_n; v += BlockSize) {
            const float4 f = common::load_vec<float4>(row_ptr + v * 4);
            local_max      = fmaxf(local_max, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w)));
        }
        for (int r = vec_n * 4 + tid; r < valid_rows; r += BlockSize) {
            local_max = fmaxf(local_max, row_ptr[r]);
        }
    }

    const float maximum = common::block_max_broadcast<BlockSize>(local_max);

    float local_sum = 0.0F;
    if constexpr (!Fp32Logits) {
        const auto* row_ptr = static_cast<const __nv_bfloat16*>(logits) + base;
        const bool aligned  = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15U) == 0U;
        const int vec_n     = aligned ? (valid_rows >> 3) : 0;
        for (int v = tid; v < vec_n; v += BlockSize) {
            const uint4 raw = common::load_vec<uint4>(row_ptr + v * 8);
            const auto* h2  = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(h2[k]);
                local_sum += __expf(f.x - maximum) + __expf(f.y - maximum);
            }
        }
        for (int r = vec_n * 8 + tid; r < valid_rows; r += BlockSize) {
            local_sum += __expf(__bfloat162float(row_ptr[r]) - maximum);
        }
    } else {
        const auto* row_ptr = static_cast<const float*>(logits) + base;
        const bool aligned  = (reinterpret_cast<std::uintptr_t>(row_ptr) & 15U) == 0U;
        const int vec_n     = aligned ? (valid_rows >> 2) : 0;
        for (int v = tid; v < vec_n; v += BlockSize) {
            const float4 f = common::load_vec<float4>(row_ptr + v * 4);
            local_sum += __expf(f.x - maximum) + __expf(f.y - maximum) + __expf(f.z - maximum) +
                         __expf(f.w - maximum);
        }
        for (int r = vec_n * 4 + tid; r < valid_rows; r += BlockSize) {
            local_sum += __expf(row_ptr[r] - maximum);
        }
    }

    __shared__ float warp_sums[BlockSize / 32];
    const float sum = common::block_reduce_sum<BlockSize>(local_sum, warp_sums);
    if (tid == 0) {
        const float target = load_logit<Fp32Logits>(logits, base + target_ids[col]);
        output[col]        = target - maximum - logf(sum);
    }
}

template <bool Fp32Logits>
__launch_bounds__(kStatsBlock) __global__
    void vocab_stats_partial_kernel(const void* __restrict__ logits,
                                    const std::int32_t* __restrict__ targets, int rows, int live,
                                    int token_begin, int pieces, float* __restrict__ stats) {
    const int col   = static_cast<int>(blockIdx.y);
    const int tile  = static_cast<int>(blockIdx.x);
    const int start = tile * kStatsTile;
    const int end   = min(start + kStatsTile, live);
    const int tid   = static_cast<int>(threadIdx.x);
    float* out      = stats + (static_cast<std::int64_t>(col) * pieces + tile) * 3;

    if (start >= end) {
        if (tid == 0) {
            out[0] = -CUDART_INF_F;
            out[1] = 0.0F;
            out[2] = 0.0F;
        }
        return;
    }

    const std::int64_t base = static_cast<std::int64_t>(col) * rows;
    float local_max         = -CUDART_INF_F;
    for (int r = start + tid; r < end; r += kStatsBlock) {
        local_max = fmaxf(local_max, load_logit<Fp32Logits>(logits, base + r));
    }
    const float maximum = common::block_max_broadcast<kStatsBlock>(local_max);

    float local_sum = 0.0F;
    for (int r = start + tid; r < end; r += kStatsBlock) {
        local_sum += __expf(load_logit<Fp32Logits>(logits, base + r) - maximum);
    }
    __shared__ float warp_sums[kStatsBlock / 32];
    const float sum = common::block_reduce_sum<kStatsBlock>(local_sum, warp_sums);
    if (tid == 0) {
        const int target_local = targets[col] - token_begin;
        const float target_val =
            (target_local >= start && target_local < end)
                ? load_logit<Fp32Logits>(logits, base + target_local)
                : 0.0F;
        out[0] = maximum;
        out[1] = sum;
        out[2] = target_val;
    }
}

template <bool Final>
__global__ void merge_logprob_stats_kernel(const float* __restrict__ input,
                                           float* __restrict__ output, int pieces,
                                           std::int64_t piece_stride, std::int64_t column_stride,
                                           int columns) {
    const int col  = static_cast<int>(blockIdx.x) * 4 + (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (col >= columns) { return; }
    const float* in = input + static_cast<std::int64_t>(col) * column_stride;

    float maximum = -CUDART_INF_F;
    for (int i = lane; i < pieces; i += 32) {
        maximum = fmaxf(maximum, in[static_cast<std::int64_t>(i) * piece_stride]);
    }
    maximum = common::warp_max(maximum);

    float sum = 0.0F, target = 0.0F;
    for (int i = lane; i < pieces; i += 32) {
        const float* part = in + static_cast<std::int64_t>(i) * piece_stride;
        if (part[1] > 0.0F) { sum += part[1] * __expf(part[0] - maximum); }
        target += part[2];
    }
    sum    = common::warp_reduce_sum(sum);
    target = common::warp_reduce_sum(target);

    if (lane == 0) {
        if constexpr (Final) {
            output[col] = target - maximum - logf(sum);
        } else {
            output[static_cast<std::int64_t>(col) * 3]     = maximum;
            output[static_cast<std::int64_t>(col) * 3 + 1] = sum;
            output[static_cast<std::int64_t>(col) * 3 + 2] = target;
        }
    }
}

} // namespace

void target_logprobs(const Tensor& logits, const Tensor& target_ids, std::int32_t valid_rows,
                     Tensor& output, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("target_logprobs: invalid ExecutionView"); }
    if (logits.dtype != DType::BF16 && logits.dtype != DType::FP32) {
        throw std::invalid_argument("target_logprobs: logits must be BF16 or FP32");
    }
    common::check_device_tensor(logits, "logits", exec.device_id(), "target_logprobs", false);
    if (!logits.is_contiguous() || logits.ne[0] <= 0 || logits.ne[1] <= 0 || logits.ne[2] != 1 ||
        logits.ne[3] != 1 || valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("target_logprobs: invalid logits shape or valid_rows");
    }
    const int cols = logits.ne[1];
    common::check_contiguous_dtype(target_ids, DType::I32, "target_ids", exec.device_id(),
                                   "target_logprobs", false);
    common::check_contiguous_dtype(output, DType::FP32, "output", exec.device_id(),
                                   "target_logprobs", false);
    if (target_ids.ne[0] != cols || target_ids.ne[1] != 1 || output.ne[0] != cols ||
        output.ne[1] != 1) {
        throw std::invalid_argument("target_logprobs: target_ids/output shape mismatch");
    }
    common::check_disjoint(output, logits, "output and logits", "target_logprobs");
    common::check_disjoint(output, target_ids, "output and target_ids", "target_logprobs");

    const bool fp32 = logits.dtype == DType::FP32;
    const bool wide = valid_rows >= 65536;
    if (fp32) {
        if (wide) {
            target_logprobs_kernel<true, 1024><<<static_cast<unsigned>(cols), 1024, 0, cuda_stream_of(exec)>>>(
                logits.data, static_cast<const std::int32_t*>(target_ids.data),
                static_cast<float*>(output.data), valid_rows, logits.ne[0]);
        } else {
            target_logprobs_kernel<true, 256><<<static_cast<unsigned>(cols), 256, 0, cuda_stream_of(exec)>>>(
                logits.data, static_cast<const std::int32_t*>(target_ids.data),
                static_cast<float*>(output.data), valid_rows, logits.ne[0]);
        }
    } else {
        if (wide) {
            target_logprobs_kernel<false, 1024><<<static_cast<unsigned>(cols), 1024, 0, cuda_stream_of(exec)>>>(
                logits.data, static_cast<const std::int32_t*>(target_ids.data),
                static_cast<float*>(output.data), valid_rows, logits.ne[0]);
        } else {
            target_logprobs_kernel<false, 256><<<static_cast<unsigned>(cols), 256, 0, cuda_stream_of(exec)>>>(
                logits.data, static_cast<const std::int32_t*>(target_ids.data),
                static_cast<float*>(output.data), valid_rows, logits.ne[0]);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t vocabulary_logprob_stats_workspace_capacity_bytes(std::int32_t physical_rows,
                                                              std::int32_t max_columns) {
    if (physical_rows <= 0 || max_columns <= 0) {
        throw std::invalid_argument("vocabulary_logprob_stats: invalid profile");
    }
    if (physical_rows <= kStatsTile) { return 0; }
    return static_cast<std::size_t>(num_partials(physical_rows)) *
           static_cast<std::size_t>(std::min(max_columns, kColumnSlab)) * 3ULL * sizeof(float);
}

void vocabulary_logprob_stats(const Tensor& logits, const Tensor& target_ids,
                              std::int32_t token_begin, std::int32_t token_domain, Tensor& stats,
                              WorkspaceArena& workspace, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("vocabulary_logprob_stats: invalid ExecutionView");
    }
    if (logits.dtype != DType::BF16 && logits.dtype != DType::FP32) {
        throw std::invalid_argument("vocabulary_logprob_stats: logits must be BF16 or FP32");
    }
    common::check_device_tensor(logits, "logits", exec.device_id(), "vocabulary_logprob_stats",
                                false);
    if (!logits.is_contiguous() || logits.ne[0] <= 0 || logits.ne[1] <= 0 || logits.ne[2] != 1 ||
        logits.ne[3] != 1 || token_begin < 0 || token_domain <= 0) {
        throw std::invalid_argument("vocabulary_logprob_stats: invalid logits or token domain");
    }
    const int rows = logits.ne[0];
    const int cols = logits.ne[1];
    common::check_contiguous_dtype(target_ids, DType::I32, "target_ids", exec.device_id(),
                                   "vocabulary_logprob_stats", false);
    common::check_contiguous_dtype(stats, DType::FP32, "stats", exec.device_id(),
                                   "vocabulary_logprob_stats", false);
    if (target_ids.ne[0] != cols || target_ids.ne[1] != 1 || stats.ne[0] != 3 ||
        stats.ne[1] != cols || stats.ne[2] != 1) {
        throw std::invalid_argument("vocabulary_logprob_stats: shape mismatch");
    }
    common::check_disjoint(stats, logits, "stats and logits", "vocabulary_logprob_stats");
    common::check_disjoint(stats, target_ids, "stats and target_ids", "vocabulary_logprob_stats");

    const std::size_t bytes = vocabulary_logprob_stats_workspace_capacity_bytes(rows, cols);
    auto scope              = workspace.scope();
    float* output           = static_cast<float*>(stats.data);
    float* partial          = output;
    if (bytes > 0) {
        const auto scratch = workspace.alloc_bytes(bytes);
        if (!is_device_memory(scratch.kind) || scratch.device_id != exec.device_id()) {
            throw std::invalid_argument("vocabulary_logprob_stats: workspace on wrong device");
        }
        partial = reinterpret_cast<float*>(scratch.data);
    }

    const int pieces      = num_partials(rows);
    const int live        = std::max(0, std::min(rows, token_domain - token_begin));
    const bool fp32       = logits.dtype == DType::FP32;
    const std::size_t esz = fp32 ? sizeof(float) : sizeof(__nv_bfloat16);
    for (int first = 0; first < cols; first += kColumnSlab) {
        const int width   = std::min(cols - first, kColumnSlab);
        float* result     = output + static_cast<std::int64_t>(first) * 3;
        float* tiles      = (pieces == 1) ? result : partial;
        const void* l_ptr = static_cast<const std::uint8_t*>(logits.data) +
                            static_cast<std::size_t>(first) * static_cast<std::size_t>(rows) * esz;
        const auto* t_ptr = static_cast<const std::int32_t*>(target_ids.data) + first;
        if (fp32) {
            vocab_stats_partial_kernel<true>
                <<<dim3(static_cast<unsigned>(pieces), static_cast<unsigned>(width)), kStatsBlock, 0,
                   cuda_stream_of(exec)>>>(l_ptr, t_ptr, rows, live, token_begin, pieces, tiles);
        } else {
            vocab_stats_partial_kernel<false>
                <<<dim3(static_cast<unsigned>(pieces), static_cast<unsigned>(width)), kStatsBlock, 0,
                   cuda_stream_of(exec)>>>(l_ptr, t_ptr, rows, live, token_begin, pieces, tiles);
        }
        if (pieces > 1) {
            merge_logprob_stats_kernel<false>
                <<<static_cast<unsigned>((width + 3) / 4), 128, 0, cuda_stream_of(exec)>>>(
                    tiles, result, pieces, 3, static_cast<std::int64_t>(pieces) * 3, width);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

void reduce_vocabulary_logprobs(const Tensor& stats, Tensor& output, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("reduce_vocabulary_logprobs: invalid ExecutionView");
    }
    common::check_contiguous_dtype(stats, DType::FP32, "stats", exec.device_id(),
                                   "reduce_vocabulary_logprobs", false);
    common::check_contiguous_dtype(output, DType::FP32, "output", exec.device_id(),
                                   "reduce_vocabulary_logprobs", false);
    const int cols  = stats.ne[1];
    const int ranks = stats.ne[2];
    if (stats.ne[0] != 3 || cols <= 0 || ranks < 1 || ranks > 16 || stats.ne[3] != 1 ||
        output.ne[0] != cols || output.ne[1] != 1) {
        throw std::invalid_argument("reduce_vocabulary_logprobs: invalid stats/output shape");
    }
    common::check_disjoint(stats, output, "stats and output", "reduce_vocabulary_logprobs");
    merge_logprob_stats_kernel<true>
        <<<static_cast<unsigned>((cols + 3) / 4), 128, 0, cuda_stream_of(exec)>>>(
            static_cast<const float*>(stats.data), static_cast<float*>(output.data), ranks,
            static_cast<std::int64_t>(cols) * 3, 3, cols);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
