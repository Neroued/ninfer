#pragma once

#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/common/linear/split_plan.h"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninfer::ops::sm12x {

struct ContiguousBf16Output {
    __nv_bfloat16* data = nullptr;
    std::int32_t ld     = 0;

    __device__ __forceinline__ __nv_bfloat16* at(int row, int token) const {
        return data + static_cast<std::int64_t>(token) * ld + row;
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        *at(row, token) = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const {
        common::store_vec(at(row, token), values);
    }

    __device__ __forceinline__ bool can_vector_store(int row_begin, int block_rows, int rows) const {
        return (ld % 8 == 0) && (row_begin + block_rows <= rows);
    }
};

struct SplitBf16Output {
    common::LinearSplitPlan plan{};

    __device__ __forceinline__ int find_segment(int row) const {
#pragma unroll
        for (int i = 0; i < common::kMaxLinearSplitSegments; ++i) {
            if (i < plan.count && row < plan.segments[i].parent_begin + plan.segments[i].rows) {
                return i;
            }
        }
        return plan.count - 1;
    }

    __device__ __forceinline__ __nv_bfloat16* at(int row, int token) const {
        const int seg = find_segment(row);
        const auto& s = plan.segments[seg];
        const int local_row = s.row_offset + (row - s.parent_begin);
        return static_cast<__nv_bfloat16*>(s.data) +
               static_cast<std::int64_t>(token) * s.dst_ld + local_row;
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        *at(row, token) = __float2bfloat16_rn(value);
    }

    // Fast path: if [row_begin, row_begin + block_rows) lies entirely within one segment
    // and is 8-BF16 aligned, resolve it to a ContiguousBf16Output pointer once per CTA.
    __device__ __forceinline__ bool try_resolve_contiguous(int row_begin, int block_rows,
                                                           ContiguousBf16Output& out,
                                                           int& local_row_begin) const {
        const int seg = find_segment(row_begin);
        const auto& s = plan.segments[seg];
        const int end = row_begin + block_rows;
        if (end <= s.parent_begin + s.rows) {
            const int lrb = s.row_offset + (row_begin - s.parent_begin);
            if ((s.dst_ld % 8 == 0) && (lrb % 8 == 0)) {
                out.data        = static_cast<__nv_bfloat16*>(s.data);
                out.ld          = s.dst_ld;
                local_row_begin = lrb;
                return true;
            }
        }
        return false;
    }
};

struct UniformSplitKPartialOutput {
    float* data        = nullptr;
    std::int32_t rows  = 0;
    std::int32_t tokens = 0;
    std::int32_t split = 0;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        data[(static_cast<std::int64_t>(split) * tokens + token) * rows + row] = value;
    }
};

struct TailWavePartialOutput {
    float* data           = nullptr;
    std::int32_t slot     = 0;
    std::int32_t bm       = 0;
    std::int32_t bn       = 0;
    std::int32_t row0     = 0;
    std::int32_t token0   = 0;

    __device__ __forceinline__ void store(int row, int token, float value) const {
        const int lr = row - row0;
        const int lt = token - token0;
        data[(static_cast<std::int64_t>(slot) * bn + lt) * bm + lr] = value;
    }
};

} // namespace ninfer::ops::sm12x
