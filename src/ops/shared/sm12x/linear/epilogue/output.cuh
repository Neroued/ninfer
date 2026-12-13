#pragma once

#include "shared/cuda/primitives/memory.cuh"
#include "common/linear/split_plan.h"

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

struct ShiftedContiguousBf16Output {
    __nv_bfloat16* data    = nullptr;
    std::int32_t ld        = 0;
    std::int32_t row_delta = 0;

    __device__ __forceinline__ __nv_bfloat16* at(int row, int token) const {
        return data + static_cast<std::int64_t>(token) * ld + (row + row_delta);
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        *at(row, token) = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(int row, int token, uint4 values) const {
        common::store_vec(at(row, token), values);
    }
};

struct SplitTileBinding {
    __nv_bfloat16* data    = nullptr;
    std::int32_t ld        = 0;
    std::int32_t row_delta = 0;
    bool single_seg        = false;
    bool vec8_ok           = false;
    bool pair2_ok          = false;

    __device__ __forceinline__ ShiftedContiguousBf16Output as_shifted() const {
        return ShiftedContiguousBf16Output{data, ld, row_delta};
    }
};

struct SplitBf16Output {
    common::LinearSplitPlan plan{};

    // Compile-time unrolled constant-bank scan: avoids runtime indexing into plan.segments[]
    // so NVCC never allocates a 200B local-memory frame (STACK:0 across all split kernels).
    __device__ __forceinline__ void resolve_segment_fields(int row, __nv_bfloat16*& out_data,
                                                           std::int32_t& out_ld,
                                                           std::int32_t& out_parent_begin,
                                                           std::int32_t& out_row_offset,
                                                           std::int32_t& out_rows) const {
        bool found       = false;
        out_data         = static_cast<__nv_bfloat16*>(plan.segments[0].data);
        out_ld           = plan.segments[0].dst_ld;
        out_parent_begin = plan.segments[0].parent_begin;
        out_row_offset   = plan.segments[0].row_offset;
        out_rows         = plan.segments[0].rows;
#pragma unroll
        for (int i = 0; i < common::kMaxLinearSplitSegments; ++i) {
            if (i < plan.count && !found) {
                out_data         = static_cast<__nv_bfloat16*>(plan.segments[i].data);
                out_ld           = plan.segments[i].dst_ld;
                out_parent_begin = plan.segments[i].parent_begin;
                out_row_offset   = plan.segments[i].row_offset;
                out_rows         = plan.segments[i].rows;
                if (row < plan.segments[i].parent_begin + plan.segments[i].rows) {
                    found = true;
                }
            }
        }
    }

    __device__ __forceinline__ __nv_bfloat16* at(int row, int token) const {
        __nv_bfloat16* seg_data = nullptr;
        std::int32_t seg_ld = 0, seg_parent_begin = 0, seg_row_offset = 0, seg_rows = 0;
        resolve_segment_fields(row, seg_data, seg_ld, seg_parent_begin, seg_row_offset, seg_rows);
        const int local_row = seg_row_offset + (row - seg_parent_begin);
        return seg_data + static_cast<std::int64_t>(token) * seg_ld + local_row;
    }

    __device__ __forceinline__ void store(int row, int token, float value) const {
        *at(row, token) = __float2bfloat16_rn(value);
    }

    // Hoistable per-CTA register-only binding (24B, never stores &plan).
    __device__ __forceinline__ SplitTileBinding bind_tile(int row_begin, int tile_rows) const {
        __nv_bfloat16* seg_data = nullptr;
        std::int32_t seg_ld = 0, seg_parent_begin = 0, seg_row_offset = 0, seg_rows = 0;
        resolve_segment_fields(row_begin, seg_data, seg_ld, seg_parent_begin, seg_row_offset,
                               seg_rows);
        SplitTileBinding b{};
        const bool single =
            (row_begin >= seg_parent_begin) && (row_begin + tile_rows <= seg_parent_begin + seg_rows);
        if (single) {
            const std::int32_t delta = seg_row_offset - seg_parent_begin;
            const std::uintptr_t addr =
                reinterpret_cast<std::uintptr_t>(seg_data + (row_begin + delta));
            b.data       = seg_data;
            b.ld         = seg_ld;
            b.row_delta  = delta;
            b.single_seg = true;
            b.vec8_ok    = ((seg_ld & 7) == 0) && ((addr & 15U) == 0U);
            b.pair2_ok   = ((seg_ld & 1) == 0) && ((addr & 3U) == 0U);
        }
        return b;
    }

    // Fast path: if [row_begin, row_begin + block_rows) lies entirely within one segment
    // and is 16-byte aligned, resolve it to a ContiguousBf16Output pointer once per CTA.
    __device__ __forceinline__ bool try_resolve_contiguous(int row_begin, int block_rows,
                                                           ContiguousBf16Output& out,
                                                           int& local_row_begin) const {
        const SplitTileBinding b = bind_tile(row_begin, block_rows);
        if (b.vec8_ok) {
            out.data        = b.data;
            out.ld          = b.ld;
            local_row_begin = row_begin + b.row_delta;
            return true;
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
