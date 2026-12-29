#include "cuda_bridge.h"
#include "ninfer/ops/indexing.h"
#include "common/base/operands.h"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

inline unsigned grid_for_1d(std::int64_t items, int block = 256) noexcept {
    const std::int64_t raw = (items + block - 1) / block;
    return static_cast<unsigned>(std::min<std::int64_t>(raw, 65535));
}

// Fast block-cooperative byte copy (16B -> 4B -> 1B)
__device__ __forceinline__ void copy_row_bytes(std::uint8_t* __restrict__ dst,
                                               const std::uint8_t* __restrict__ src,
                                               std::size_t bytes) {
    const bool align16 = ((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) &&
                         ((reinterpret_cast<std::uintptr_t>(src) & 15U) == 0U) &&
                         ((bytes & 15U) == 0U);
    if (align16) {
        const std::size_t n16 = bytes >> 4;
        auto* d16             = reinterpret_cast<uint4*>(dst);
        const auto* s16       = reinterpret_cast<const uint4*>(src);
        for (std::size_t i = threadIdx.x; i < n16; i += blockDim.x) { d16[i] = s16[i]; }
        return;
    }
    const bool align4 = ((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U) &&
                        ((reinterpret_cast<std::uintptr_t>(src) & 3U) == 0U) &&
                        ((bytes & 3U) == 0U);
    if (align4) {
        const std::size_t n4 = bytes >> 2;
        auto* d4             = reinterpret_cast<std::uint32_t*>(dst);
        const auto* s4       = reinterpret_cast<const std::uint32_t*>(src);
        for (std::size_t i = threadIdx.x; i < n4; i += blockDim.x) { d4[i] = s4[i]; }
        return;
    }
    for (std::size_t i = threadIdx.x; i < bytes; i += blockDim.x) { dst[i] = src[i]; }
}

__device__ __forceinline__ void zero_row_bytes(std::uint8_t* __restrict__ dst, std::size_t bytes) {
    if (((reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) && ((bytes & 15U) == 0U)) {
        const std::size_t n16 = bytes >> 4;
        auto* d16             = reinterpret_cast<uint4*>(dst);
        for (std::size_t i = threadIdx.x; i < n16; i += blockDim.x) {
            d16[i] = make_uint4(0, 0, 0, 0);
        }
        return;
    }
    if (((reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U) && ((bytes & 3U) == 0U)) {
        const std::size_t n4 = bytes >> 2;
        auto* d4             = reinterpret_cast<std::uint32_t*>(dst);
        for (std::size_t i = threadIdx.x; i < n4; i += blockDim.x) { d4[i] = 0; }
        return;
    }
    for (std::size_t i = threadIdx.x; i < bytes; i += blockDim.x) { dst[i] = 0; }
}

__global__ void scatter_rows_kernel(const std::uint8_t* __restrict__ src, std::size_t src_stride,
                                    const std::int32_t* __restrict__ indices,
                                    std::uint8_t* __restrict__ dst, std::size_t dst_stride,
                                    std::size_t row_bytes, int count) {
    for (int col = static_cast<int>(blockIdx.x); col < count; col += static_cast<int>(gridDim.x)) {
        const int dst_col = indices[col];
        copy_row_bytes(dst + static_cast<std::size_t>(dst_col) * dst_stride,
                       src + static_cast<std::size_t>(col) * src_stride, row_bytes);
    }
}

__global__ void scatter_batch_kernel(const std::uint8_t* __restrict__ src, std::size_t src_s1,
                                     std::size_t src_s2, const std::int32_t* __restrict__ lanes,
                                     const std::int32_t* __restrict__ valid_cols,
                                     std::uint8_t* __restrict__ dst, std::size_t dst_s1,
                                     std::size_t dst_s2, std::size_t row_bytes, int width,
                                     int batch) {
    const int total = batch * width;
    for (int idx = static_cast<int>(blockIdx.x); idx < total; idx += static_cast<int>(gridDim.x)) {
        const int b = idx / width;
        const int j = idx - b * width;
        if (j >= valid_cols[b]) { continue; }
        const int lane = lanes[b];
        copy_row_bytes(dst + static_cast<std::size_t>(lane) * dst_s2 +
                           static_cast<std::size_t>(j) * dst_s1,
                       src + static_cast<std::size_t>(b) * src_s2 +
                           static_cast<std::size_t>(j) * src_s1,
                       row_bytes);
    }
}

__global__ void extract_features_kernel(const std::uint8_t* __restrict__ src, std::size_t src_stride,
                                        std::size_t byte_offset, std::uint8_t* __restrict__ dst,
                                        std::size_t dst_bytes, int tokens) {
    for (int t = static_cast<int>(blockIdx.x); t < tokens; t += static_cast<int>(gridDim.x)) {
        copy_row_bytes(dst + static_cast<std::size_t>(t) * dst_bytes,
                       src + static_cast<std::size_t>(t) * src_stride + byte_offset, dst_bytes);
    }
}

__global__ void concat_features_kernel(const std::uint8_t* __restrict__ first, std::size_t b1,
                                       const std::uint8_t* __restrict__ second, std::size_t b2,
                                       std::uint8_t* __restrict__ out, int tokens) {
    const std::size_t out_stride = b1 + b2;
    for (int t = static_cast<int>(blockIdx.x); t < tokens; t += static_cast<int>(gridDim.x)) {
        std::uint8_t* dst = out + static_cast<std::size_t>(t) * out_stride;
        copy_row_bytes(dst, first + static_cast<std::size_t>(t) * b1, b1);
        copy_row_bytes(dst + b1, second + static_cast<std::size_t>(t) * b2, b2);
    }
}

struct SplitOutputDesc {
    std::uint8_t* dst[8]{};
    std::size_t offset_bytes[8]{};
    std::size_t row_bytes[8]{};
    int count = 0;
};

__global__ void split_features_kernel(const std::uint8_t* __restrict__ src, std::size_t src_stride,
                                      SplitOutputDesc desc, int tokens) {
    for (int t = static_cast<int>(blockIdx.x); t < tokens; t += static_cast<int>(gridDim.x)) {
        const std::uint8_t* srow = src + static_cast<std::size_t>(t) * src_stride;
        for (int k = 0; k < desc.count; ++k) {
            copy_row_bytes(desc.dst[k] + static_cast<std::size_t>(t) * desc.row_bytes[k],
                           srow + desc.offset_bytes[k], desc.row_bytes[k]);
        }
    }
}

__global__ void gather_batch_columns_kernel(const std::uint8_t* __restrict__ src,
                                            std::size_t src_s1, std::size_t src_s2,
                                            const std::int32_t* __restrict__ selectors,
                                            std::uint8_t* __restrict__ out, std::size_t row_bytes,
                                            int batch) {
    for (int b = static_cast<int>(blockIdx.x); b < batch; b += static_cast<int>(gridDim.x)) {
        const int col = selectors[b];
        copy_row_bytes(out + static_cast<std::size_t>(b) * row_bytes,
                       src + static_cast<std::size_t>(b) * src_s2 +
                           static_cast<std::size_t>(col) * src_s1,
                       row_bytes);
    }
}

__global__ void gather_batch_rows_kernel(const std::uint8_t* __restrict__ src,
                                         std::size_t slice_bytes,
                                         const std::int32_t* __restrict__ rows,
                                         std::uint8_t* __restrict__ out, int batch) {
    for (int b = static_cast<int>(blockIdx.x); b < batch; b += static_cast<int>(gridDim.x)) {
        const int r       = rows[b];
        std::uint8_t* dst = out + static_cast<std::size_t>(b) * slice_bytes;
        if (r < 0) {
            zero_row_bytes(dst, slice_bytes);
        } else {
            copy_row_bytes(dst, src + static_cast<std::size_t>(r) * slice_bytes, slice_bytes);
        }
    }
}

__global__ void remap_ids_inplace_kernel(std::int32_t* __restrict__ ids,
                                         const std::int32_t* __restrict__ id_map, int n) {
    for (int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += static_cast<int>(gridDim.x) * blockDim.x) {
        ids[i] = id_map[ids[i]];
    }
}

// L3 StateImageBatchView kernels
struct StateGatherEntry {
    const std::uint8_t* arena_base = nullptr;
    const std::int64_t* src_offs   = nullptr;
    const std::int32_t* active     = nullptr;
    std::uint8_t* out              = nullptr;
    std::size_t field_off          = 0;
    std::size_t row_bytes          = 0;
    std::size_t out_stride         = 0;
    int batch                      = 0;
};

struct StateGatherPack {
    StateGatherEntry entries[kMaxBatchedStateFields]{};
    int count = 0;
};

__global__ void copy_state_region_if_cow_kernel(std::uint8_t* arena_base,
                                                const std::int64_t* src_offs,
                                                const std::int64_t* dst_offs,
                                                std::size_t region_off, std::size_t region_bytes,
                                                int batch) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= batch) { return; }
    const std::uint64_t src_off = static_cast<std::uint64_t>(src_offs[b]);
    const std::uint64_t dst_off = static_cast<std::uint64_t>(dst_offs[b]);
    if (src_off == context::kInvalidByteOffset || dst_off == context::kInvalidByteOffset ||
        src_off == dst_off) {
        return;
    }
    const std::uint8_t* src = arena_base + src_off + region_off;
    std::uint8_t* dst       = arena_base + dst_off + region_off;
    const std::size_t tid    = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    const bool aligned16 =
        ((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) & 15U) == 0U;
    if (aligned16) {
        const std::size_t n16 = region_bytes / sizeof(uint4);
        const auto* s4        = reinterpret_cast<const uint4*>(src);
        auto* d4              = reinterpret_cast<uint4*>(dst);
        for (std::size_t i = tid; i < n16; i += stride) {
            d4[i] = s4[i];
        }
        const std::size_t tail = n16 * sizeof(uint4);
        for (std::size_t i = tail + tid; i < region_bytes; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (std::size_t i = tid; i < region_bytes; i += stride) {
            dst[i] = src[i];
        }
    }
}

__global__ void gather_state_fields_kernel(StateGatherPack pack) {
    const int e_idx = static_cast<int>(blockIdx.y);
    const int b     = static_cast<int>(blockIdx.x);
    if (e_idx >= pack.count || b >= pack.entries[e_idx].batch) { return; }
    const auto& e     = pack.entries[e_idx];
    std::uint8_t* dst = e.out + static_cast<std::size_t>(b) * e.out_stride;
    if (e.active[b] <= 0) {
        zero_row_bytes(dst, e.row_bytes);
        return;
    }
    const std::uint64_t rec_off = static_cast<std::uint64_t>(e.src_offs[b]);
    if (rec_off == context::kInvalidByteOffset) {
        zero_row_bytes(dst, e.row_bytes);
        return;
    }
    copy_row_bytes(dst, e.arena_base + rec_off + e.field_off, e.row_bytes);
}

struct StateScatterEntry {
    const std::uint8_t* src      = nullptr;
    const std::int32_t* columns  = nullptr; // nullptr for dense scatter_state_field
    const std::int32_t* live     = nullptr; // optional for scatter_state_field
    std::uint8_t* arena_base     = nullptr;
    const std::int64_t* dst_offs = nullptr;
    std::size_t field_off        = 0;
    std::size_t row_bytes        = 0;
    std::size_t src_s1           = 0;
    std::size_t src_s2           = 0;
    int batch                    = 0;
};

struct StateScatterPack {
    StateScatterEntry entries[kMaxBatchedStateFields]{};
    int count = 0;
};

__global__ void scatter_state_fields_kernel(StateScatterPack pack) {
    const int e_idx = static_cast<int>(blockIdx.y);
    const int b     = static_cast<int>(blockIdx.x);
    if (e_idx >= pack.count || b >= pack.entries[e_idx].batch) { return; }
    const auto& e = pack.entries[e_idx];
    const std::uint8_t* src_ptr = nullptr;
    if (e.columns != nullptr) {
        const int col = e.columns[b];
        if (col < 0) { return; }
        src_ptr = e.src + static_cast<std::size_t>(b) * e.src_s2 +
                  static_cast<std::size_t>(col) * e.src_s1;
    } else {
        if (e.live != nullptr && e.live[b] == 0) { return; }
        src_ptr = e.src + static_cast<std::size_t>(b) * e.src_s1;
    }
    const std::uint64_t rec_off = static_cast<std::uint64_t>(e.dst_offs[b]);
    if (rec_off == context::kInvalidByteOffset) { return; }
    copy_row_bytes(e.arena_base + rec_off + e.field_off, src_ptr, e.row_bytes);
}

__global__ void scatter_ragged_last_columns_kernel(const std::uint8_t* __restrict__ src,
                                                   std::size_t src_stride,
                                                   const std::int32_t* __restrict__ cu_seqlens,
                                                   std::uint8_t* __restrict__ arena_base,
                                                   const std::int64_t* __restrict__ dst_offs,
                                                   std::size_t field_off, std::size_t row_bytes,
                                                   int num_seqs) {
    for (int s = static_cast<int>(blockIdx.x); s < num_seqs; s += static_cast<int>(gridDim.x)) {
        const int seg_beg           = cu_seqlens[s];
        const int seg_end           = cu_seqlens[s + 1];
        const std::uint64_t rec_off = static_cast<std::uint64_t>(dst_offs[s]);
        if (seg_end <= seg_beg || rec_off == context::kInvalidByteOffset) { continue; }
        copy_row_bytes(arena_base + rec_off + field_off,
                       src + static_cast<std::size_t>(seg_end - 1) * src_stride, row_bytes);
    }
}

__global__ void concat_outer_to_inner_kernel(const std::uint8_t* __restrict__ src,
                                             std::uint8_t* __restrict__ dst,
                                             std::size_t chunk_bytes, int tokens, int ranks) {
    const std::int64_t total_jobs = static_cast<std::int64_t>(tokens) * ranks;
    const std::size_t full_bytes  = chunk_bytes * static_cast<std::size_t>(ranks);
    const std::size_t rank_bytes  = chunk_bytes * static_cast<std::size_t>(tokens);
    for (std::int64_t job = blockIdx.x; job < total_jobs; job += gridDim.x) {
        const int r = static_cast<int>(job / tokens);
        const int t = static_cast<int>(job - static_cast<std::int64_t>(r) * tokens);
        copy_row_bytes(
            dst + static_cast<std::size_t>(t) * full_bytes + static_cast<std::size_t>(r) * chunk_bytes,
            src + static_cast<std::size_t>(r) * rank_bytes + static_cast<std::size_t>(t) * chunk_bytes,
            chunk_bytes);
    }
}

__global__ void extract_inner_slice_kernel(const std::uint8_t* __restrict__ src,
                                           std::uint8_t* __restrict__ dst,
                                           std::size_t src_stride, std::size_t dst_stride,
                                           std::size_t off_bytes, std::int64_t total_cols) {
    for (std::int64_t col = blockIdx.x; col < total_cols; col += gridDim.x) {
        copy_row_bytes(dst + static_cast<std::size_t>(col) * dst_stride,
                       src + static_cast<std::size_t>(col) * src_stride + off_bytes, dst_stride);
    }
}

__device__ __forceinline__ void decode_vision_unfold_patches(const std::int32_t* __restrict__ grid_hw,
                                                             int num_images, int out_tok,
                                                             std::int64_t* __restrict__ s_patch) {
    std::int64_t in_base  = 0;
    std::int64_t out_base = 0;
    int gh = 0, gw = 0, oh = 0, ow = 0;
    bool found = false;
    for (int img = 0; img < num_images; ++img) {
        const int h              = grid_hw[img * 2];
        const int w              = grid_hw[img * 2 + 1];
        const int oh_n           = (h + 2) / 3;
        const int ow_n           = (w + 2) / 3;
        const std::int64_t out_n = static_cast<std::int64_t>(oh_n) * ow_n;
        if (out_tok < out_base + out_n) {
            const int local = static_cast<int>(out_tok - out_base);
            oh              = local / ow_n;
            ow              = local - oh * ow_n;
            gh              = h;
            gw              = w;
            found           = true;
            break;
        }
        in_base += static_cast<std::int64_t>(h) * w;
        out_base += out_n;
    }
#pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int ih = oh * 3 + (k / 3);
        const int iw = ow * 3 + (k % 3);
        s_patch[k]   = (found && ih < gh && iw < gw)
                           ? (in_base + static_cast<std::int64_t>(ih) * gw + iw)
                           : -1LL;
    }
}

// Fast vectorized 3x3 unfold for C % 8 == 0 & 16-byte aligned pointers:
//   9 warps (288 threads) load 9 neighbor slices of up to 256 BF16 via coalesced 128-bit loads,
//   transpose into [chunk_c, 9] in SMEM, and emit 100% coalesced 128-bit stores to out.
__launch_bounds__(288, 5) __global__
    void vision_unfold_3x3_vec8_kernel(const std::uint16_t* __restrict__ patch_hidden,
                                       const std::int32_t* __restrict__ grid_hw,
                                       std::uint16_t* __restrict__ out, int C, int num_images,
                                       int c_tiles) {
    constexpr int kChunkC = 256;
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int out_tok     = static_cast<int>(blockIdx.x) / c_tiles;
    const int c_tile      = static_cast<int>(blockIdx.x) - out_tok * c_tiles;
    const int c_base      = c_tile * kChunkC;
    const int rem_c       = min(kChunkC, C - c_base);

    __shared__ std::int64_t s_patch[9];
    __shared__ __align__(16) std::uint16_t smem[kChunkC * 9];

    if (tid == 0) { decode_vision_unfold_patches(grid_hw, num_images, out_tok, s_patch); }
    __syncthreads();

    const int c_off = lane * 8;
    if (c_off < rem_c) {
        const std::int64_t p = s_patch[warp];
        uint4 v              = make_uint4(0U, 0U, 0U, 0U);
        if (p >= 0) {
            const auto* src_ptr =
                patch_hidden + p * static_cast<std::int64_t>(C) + c_base + c_off;
            v = *reinterpret_cast<const uint4*>(src_ptr);
        }
        std::uint16_t* dst_sm = smem + c_off * 9 + warp;
        dst_sm[0 * 9]         = static_cast<std::uint16_t>(v.x & 0xFFFFU);
        dst_sm[1 * 9]         = static_cast<std::uint16_t>(v.x >> 16);
        dst_sm[2 * 9]         = static_cast<std::uint16_t>(v.y & 0xFFFFU);
        dst_sm[3 * 9]         = static_cast<std::uint16_t>(v.y >> 16);
        dst_sm[4 * 9]         = static_cast<std::uint16_t>(v.z & 0xFFFFU);
        dst_sm[5 * 9]         = static_cast<std::uint16_t>(v.z >> 16);
        dst_sm[6 * 9]         = static_cast<std::uint16_t>(v.w & 0xFFFFU);
        dst_sm[7 * 9]         = static_cast<std::uint16_t>(v.w >> 16);
    }
    __syncthreads();

    const int out_vecs = (rem_c * 9) >> 3;
    if (tid < out_vecs) {
        const uint4 v = reinterpret_cast<const uint4*>(smem)[tid];
        std::uint16_t* dst_ptr =
            out + static_cast<std::int64_t>(out_tok) * (static_cast<std::int64_t>(C) * 9) +
            static_cast<std::int64_t>(c_base) * 9 + static_cast<std::int64_t>(tid) * 8;
        *reinterpret_cast<uint4*>(dst_ptr) = v;
    }
}

__global__ void vision_unfold_3x3_scalar_kernel(const std::uint16_t* __restrict__ patch_hidden,
                                                const std::int32_t* __restrict__ grid_hw,
                                                std::uint16_t* __restrict__ out, int C,
                                                int num_images) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int out_tok = static_cast<int>(blockIdx.x);

    __shared__ std::int64_t s_patch[9];
    if (tid == 0) { decode_vision_unfold_patches(grid_hw, num_images, out_tok, s_patch); }
    __syncthreads();

    const std::int64_t total_elems = static_cast<std::int64_t>(C) * 9;
    std::uint16_t* dst             = out + static_cast<std::int64_t>(out_tok) * total_elems;
    for (std::int64_t idx = tid; idx < total_elems; idx += static_cast<std::int64_t>(blockDim.x)) {
        const std::int64_t c = idx / 9;
        const int k          = static_cast<int>(idx - c * 9);
        const std::int64_t p = s_patch[k];
        dst[idx]             = (p >= 0) ? patch_hidden[p * static_cast<std::int64_t>(C) + c]
                                        : static_cast<std::uint16_t>(0U);
    }
}

__global__ void mean_pool_columns_kernel(const __nv_bfloat16* __restrict__ source,
                                         __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                         std::int32_t groups, std::int32_t group_size) {
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const float inv_group = 1.0F / static_cast<float>(group_size);
    for (std::int32_t group = static_cast<std::int32_t>(blockIdx.y); group < groups;
         group += static_cast<std::int32_t>(gridDim.y)) {
        float acc               = 0.0F;
        const std::int64_t base = static_cast<std::int64_t>(group) * group_size;
        for (std::int32_t g = 0; g < group_size; ++g) {
            acc += __bfloat162float(source[(base + g) * rows + row]);
        }
        out[static_cast<std::int64_t>(group) * rows + row] = __float2bfloat16_rn(acc * inv_group);
    }
}

} // namespace

void scatter(const Tensor& source, const Tensor& indices, Tensor& destination,
             const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("scatter: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(source.dtype) || source.dtype != destination.dtype) {
        throw std::invalid_argument("scatter: unsupported or mismatched dtype");
    }
    common::check_device_tensor(source, "source", exec.device_id(), "scatter");
    common::check_device_tensor(destination, "destination", exec.device_id(), "scatter");
    common::check_contiguous_dtype(indices, DType::I32, "indices", exec.device_id(), "scatter");
    if (source.ne[2] != 1 || source.ne[3] != 1 || destination.ne[2] != 1 || destination.ne[3] != 1 ||
        indices.ne[1] != 1 || indices.ne[2] != 1 || indices.ne[3] != 1 ||
        source.ne[0] != destination.ne[0] || indices.ne[0] != source.ne[1]) {
        throw std::invalid_argument("scatter: invalid operand shapes");
    }
    const std::size_t es = dtype_size(source.dtype);
    if (common::tensor_numel(source) == 0) { return; }
    if (source.nb[0] != static_cast<std::int64_t>(es) || destination.nb[0] != static_cast<std::int64_t>(es)) {
        throw std::invalid_argument("scatter: features (ne[0]) must be contiguous");
    }
    common::check_disjoint(source, destination, "source and destination", "scatter");
    common::check_disjoint(indices, destination, "indices and destination", "scatter");
    const std::size_t row_bytes = static_cast<std::size_t>(source.ne[0]) * es;
    const unsigned blocks       = static_cast<unsigned>(std::min<int>(source.ne[1], 65535));
    scatter_rows_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), source.nb[1],
        static_cast<const std::int32_t*>(indices.data),
        static_cast<std::uint8_t*>(destination.data), destination.nb[1], row_bytes, source.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void scatter_batch(const Tensor& source, const Tensor& lanes, const Tensor& valid_columns,
                   Tensor& destination, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("scatter_batch: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(source.dtype) || source.dtype != destination.dtype) {
        throw std::invalid_argument("scatter_batch: unsupported or mismatched dtype");
    }
    common::check_contiguous_dtype(source, source.dtype, "source", exec.device_id(), "scatter_batch");
    common::check_contiguous_dtype(lanes, DType::I32, "lanes", exec.device_id(), "scatter_batch");
    common::check_contiguous_dtype(valid_columns, DType::I32, "valid_columns", exec.device_id(),
                                   "scatter_batch");
    common::check_device_tensor(destination, "destination", exec.device_id(), "scatter_batch");
    if (source.ne[3] != 1 || destination.ne[3] != 1 || source.ne[0] != destination.ne[0] ||
        source.ne[1] != destination.ne[1] || lanes.ne[0] != source.ne[2] ||
        valid_columns.ne[0] != source.ne[2] || lanes.ne[1] != 1 || valid_columns.ne[1] != 1) {
        throw std::invalid_argument("scatter_batch: shape mismatch");
    }
    if (common::tensor_numel(source) == 0) { return; }
    const std::size_t es = dtype_size(source.dtype);
    if (destination.nb[0] != static_cast<std::int64_t>(es)) {
        throw std::invalid_argument("scatter_batch: destination features must be contiguous");
    }
    common::check_disjoint(source, destination, "source and destination", "scatter_batch");
    common::check_disjoint(lanes, destination, "lanes and destination", "scatter_batch");
    common::check_disjoint(valid_columns, destination, "valid_columns and destination",
                           "scatter_batch");
    const std::size_t row_bytes = static_cast<std::size_t>(source.ne[0]) * es;
    const int total             = source.ne[1] * source.ne[2];
    const unsigned blocks       = static_cast<unsigned>(std::min<int>(total, 65535));
    scatter_batch_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), source.nb[1], source.nb[2],
        static_cast<const std::int32_t*>(lanes.data),
        static_cast<const std::int32_t*>(valid_columns.data),
        static_cast<std::uint8_t*>(destination.data), destination.nb[1], destination.nb[2],
        row_bytes, source.ne[1], source.ne[2]);
    CUDA_CHECK(cudaGetLastError());
}

void extract_features(const Tensor& source, std::int32_t feature_offset, Tensor& destination,
                      const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("extract_features: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(source.dtype) || source.dtype != destination.dtype) {
        throw std::invalid_argument("extract_features: unsupported or mismatched dtype");
    }
    common::check_contiguous_dtype(source, source.dtype, "source", exec.device_id(),
                                   "extract_features", false);
    common::check_contiguous_dtype(destination, destination.dtype, "destination", exec.device_id(),
                                   "extract_features", false);
    if (source.ne[2] != 1 || source.ne[3] != 1 || destination.ne[2] != 1 ||
        destination.ne[3] != 1 || source.ne[1] != destination.ne[1] || feature_offset < 0 ||
        feature_offset + destination.ne[0] > source.ne[0]) {
        throw std::invalid_argument("extract_features: invalid geometry or feature_offset");
    }
    common::check_disjoint(source, destination, "source and destination", "extract_features");
    const std::size_t es = dtype_size(source.dtype);
    const unsigned blocks = static_cast<unsigned>(std::min<int>(source.ne[1], 65535));
    extract_features_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), static_cast<std::size_t>(source.ne[0]) * es,
        static_cast<std::size_t>(feature_offset) * es,
        static_cast<std::uint8_t*>(destination.data),
        static_cast<std::size_t>(destination.ne[0]) * es, source.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void concat_features(const Tensor& first, const Tensor& second, Tensor& out,
                     const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("concat_features: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(first.dtype) || first.dtype != second.dtype ||
        first.dtype != out.dtype) {
        throw std::invalid_argument("concat_features: unsupported or mismatched dtype");
    }
    common::check_contiguous_dtype(first, first.dtype, "first", exec.device_id(), "concat_features",
                                   false);
    common::check_contiguous_dtype(second, second.dtype, "second", exec.device_id(),
                                   "concat_features", false);
    common::check_contiguous_dtype(out, out.dtype, "out", exec.device_id(), "concat_features", false);
    if (first.ne[2] != 1 || first.ne[3] != 1 || second.ne[2] != 1 || second.ne[3] != 1 ||
        out.ne[2] != 1 || out.ne[3] != 1 || first.ne[1] != second.ne[1] ||
        first.ne[1] != out.ne[1] || first.ne[0] + second.ne[0] != out.ne[0]) {
        throw std::invalid_argument("concat_features: shape mismatch");
    }
    common::check_disjoint(first, out, "first and out", "concat_features");
    common::check_disjoint(second, out, "second and out", "concat_features");
    const std::size_t es  = dtype_size(first.dtype);
    const unsigned blocks = static_cast<unsigned>(std::min<int>(first.ne[1], 65535));
    concat_features_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(first.data), static_cast<std::size_t>(first.ne[0]) * es,
        static_cast<const std::uint8_t*>(second.data), static_cast<std::size_t>(second.ne[0]) * es,
        static_cast<std::uint8_t*>(out.data), first.ne[1]);
    CUDA_CHECK(cudaGetLastError());
}

void split_features(const Tensor& source, std::span<const Tensor> outputs,
                    const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("split_features: invalid ExecutionView"); }
    if (outputs.empty() || outputs.size() > 8) {
        throw std::invalid_argument("split_features: requires 1..8 outputs");
    }
    if (!common::is_indexing_dtype(source.dtype)) {
        throw std::invalid_argument("split_features: unsupported dtype");
    }
    common::check_contiguous_dtype(source, source.dtype, "source", exec.device_id(),
                                   "split_features", false);
    if (source.ne[2] != 1 || source.ne[3] != 1) {
        throw std::invalid_argument("split_features: source must be 2D [D, T]");
    }
    const std::size_t es = dtype_size(source.dtype);
    const int tokens     = source.ne[1];
    SplitOutputDesc desc{};
    desc.count          = static_cast<int>(outputs.size());
    std::int32_t sum_d  = 0;
    std::size_t cur_off = 0;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& o = outputs[i];
        if (o.dtype != source.dtype) {
            throw std::invalid_argument("split_features: output dtype mismatch");
        }
        common::check_contiguous_dtype(o, o.dtype, "output", exec.device_id(), "split_features",
                                       false);
        // Allow [Di, T] or reshaped [a, b, T] whose inner product equals Di and outer extent == T
        const std::int64_t total_elems = common::tensor_numel(o);
        if ((total_elems % tokens) != 0) {
            throw std::invalid_argument("split_features: output total elements not divisible by T");
        }
        const auto di = static_cast<std::int32_t>(total_elems / tokens);
        common::check_disjoint(source, o, "source and output", "split_features");
        for (std::size_t j = 0; j < i; ++j) {
            common::check_disjoint(outputs[j], o, "outputs", "split_features");
        }
        desc.dst[i]          = static_cast<std::uint8_t*>(o.data);
        desc.offset_bytes[i] = cur_off;
        desc.row_bytes[i]    = static_cast<std::size_t>(di) * es;
        cur_off += desc.row_bytes[i];
        sum_d += di;
    }
    if (sum_d != source.ne[0]) {
        throw std::invalid_argument("split_features: sum of output widths must equal source.ne[0]");
    }
    const unsigned blocks = static_cast<unsigned>(std::min<int>(tokens, 65535));
    split_features_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), static_cast<std::size_t>(source.ne[0]) * es,
        desc, tokens);
    CUDA_CHECK(cudaGetLastError());
}

void gather_batch_columns(const Tensor& source, const Tensor& selectors, Tensor& out,
                          const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("gather_batch_columns: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(source.dtype) || source.dtype != out.dtype) {
        throw std::invalid_argument("gather_batch_columns: unsupported or mismatched dtype");
    }
    common::check_contiguous_dtype(source, source.dtype, "source", exec.device_id(),
                                   "gather_batch_columns", false);
    common::check_contiguous_dtype(selectors, DType::I32, "selectors", exec.device_id(),
                                   "gather_batch_columns", false);
    common::check_contiguous_dtype(out, out.dtype, "out", exec.device_id(), "gather_batch_columns",
                                   false);
    if (source.ne[3] != 1 || out.ne[2] != 1 || out.ne[3] != 1 || selectors.ne[1] != 1 ||
        source.ne[0] != out.ne[0] || source.ne[2] != out.ne[1] || selectors.ne[0] != source.ne[2]) {
        throw std::invalid_argument("gather_batch_columns: shape mismatch");
    }
    common::check_disjoint(source, out, "source and out", "gather_batch_columns");
    common::check_disjoint(selectors, out, "selectors and out", "gather_batch_columns");
    const std::size_t es  = dtype_size(source.dtype);
    const unsigned blocks = static_cast<unsigned>(std::min<int>(source.ne[2], 65535));
    gather_batch_columns_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), source.nb[1], source.nb[2],
        static_cast<const std::int32_t*>(selectors.data), static_cast<std::uint8_t*>(out.data),
        static_cast<std::size_t>(source.ne[0]) * es, source.ne[2]);
    CUDA_CHECK(cudaGetLastError());
}

void gather_batch_rows(const Tensor& source, const Tensor& rows, Tensor& out,
                       const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("gather_batch_rows: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(source.dtype) || source.dtype != out.dtype) {
        throw std::invalid_argument("gather_batch_rows: unsupported or mismatched dtype");
    }
    common::check_contiguous_dtype(source, source.dtype, "source", exec.device_id(),
                                   "gather_batch_rows", false);
    common::check_contiguous_dtype(rows, DType::I32, "rows", exec.device_id(), "gather_batch_rows",
                                   false);
    common::check_contiguous_dtype(out, out.dtype, "out", exec.device_id(), "gather_batch_rows",
                                   false);
    if (source.ne[3] != 1 || out.ne[3] != 1 || rows.ne[1] != 1 || source.ne[0] != out.ne[0] ||
        source.ne[1] != out.ne[1] || rows.ne[0] != out.ne[2]) {
        throw std::invalid_argument("gather_batch_rows: shape mismatch");
    }
    common::check_disjoint(source, out, "source and out", "gather_batch_rows");
    common::check_disjoint(rows, out, "rows and out", "gather_batch_rows");
    const std::size_t slice_bytes = static_cast<std::size_t>(source.ne[0]) *
                                    static_cast<std::size_t>(source.ne[1]) *
                                    dtype_size(source.dtype);
    const unsigned blocks = static_cast<unsigned>(std::min<int>(out.ne[2], 65535));
    gather_batch_rows_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), slice_bytes,
        static_cast<const std::int32_t*>(rows.data), static_cast<std::uint8_t*>(out.data),
        out.ne[2]);
    CUDA_CHECK(cudaGetLastError());
}

void remap_ids_inplace(Tensor& ids, const Tensor& id_map, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("remap_ids_inplace: invalid ExecutionView"); }
    common::check_contiguous_dtype(ids, DType::I32, "ids", exec.device_id(), "remap_ids_inplace",
                                   false);
    common::check_contiguous_dtype(id_map, DType::I32, "id_map", exec.device_id(),
                                   "remap_ids_inplace", false);
    if (ids.ne[1] != 1 || ids.ne[2] != 1 || ids.ne[3] != 1 || id_map.ne[1] != 1 ||
        id_map.ne[2] != 1 || id_map.ne[3] != 1) {
        throw std::invalid_argument("remap_ids_inplace: ids and id_map must be 1D");
    }
    common::check_disjoint(ids, id_map, "ids and id_map", "remap_ids_inplace");
    remap_ids_inplace_kernel<<<grid_for_1d(ids.ne[0]), 256, 0, cuda_stream_of(exec)>>>(
        static_cast<std::int32_t*>(ids.data), static_cast<const std::int32_t*>(id_map.data),
        ids.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void gather_state_field(const StateImageBatchView& state, const StateFieldSlice& field,
                        std::uint32_t layer, const Tensor& active, Tensor& out,
                        const ExecutionView& exec) {
    const StateFieldGatherDesc desc{state, field, layer, active, out};
    gather_state_fields(std::span(&desc, 1), exec);
}

void gather_state_fields(std::span<const StateFieldGatherDesc> fields, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("gather_state_fields: invalid ExecutionView"); }
    if (fields.empty()) { return; }
    if (fields.size() > kMaxBatchedStateFields) {
        throw std::invalid_argument("gather_state_fields: exceeds kMaxBatchedStateFields");
    }
    StateGatherPack pack{};
    pack.count    = static_cast<int>(fields.size());
    int max_batch = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& f = fields[i];
        if (!common::is_indexing_dtype(f.output.dtype)) {
            throw std::invalid_argument("gather_state_fields: unsupported output dtype");
        }
        common::check_device_tensor(f.output, "output", exec.device_id(), "gather_state_fields",
                                    false);
        common::check_contiguous_dtype(f.active, DType::I32, "active", exec.device_id(),
                                       "gather_state_fields", false);
        common::check_contiguous_dtype(f.state.src_offsets, DType::I64, "state.src_offsets",
                                       exec.device_id(), "gather_state_fields", false);
        const std::size_t es        = dtype_size(f.output.dtype);
        const std::size_t row_bytes = static_cast<std::size_t>(f.output.ne[0]) * es;
        const int batch             = f.output.ne[1];
        if (f.output.ne[2] != 1 || f.output.ne[3] != 1 || f.output.nb[0] != static_cast<std::int64_t>(es) ||
            f.active.ne[0] != batch || f.active.ne[1] != 1 ||
            f.state.src_offsets.ne[0] != batch || f.state.src_offsets.ne[1] != 1) {
            throw std::invalid_argument("gather_state_fields: shape or stride mismatch");
        }
        common::validate_state_image_batch(f.state, f.field, f.layer, batch, row_bytes,
                                           exec.device_id(), "gather_state_fields");
        pack.entries[i] = StateGatherEntry{
            .arena_base = reinterpret_cast<const std::uint8_t*>(f.state.arena_base.data),
            .src_offs   = static_cast<const std::int64_t*>(f.state.src_offsets.data),
            .active     = static_cast<const std::int32_t*>(f.active.data),
            .out        = static_cast<std::uint8_t*>(f.output.data),
            .field_off  = f.field.offset_bytes +
                          static_cast<std::size_t>(f.layer) * f.field.layer_stride_bytes,
            .row_bytes  = row_bytes,
            .out_stride = static_cast<std::size_t>(f.output.nb[1]),
            .batch      = batch,
        };
        max_batch = std::max(max_batch, batch);
    }
    const dim3 grid(static_cast<unsigned>(max_batch), static_cast<unsigned>(pack.count));
    gather_state_fields_kernel<<<grid, 256, 0, cuda_stream_of(exec)>>>(pack);
    CUDA_CHECK(cudaGetLastError());
}

void scatter_state_field(const Tensor& source, const StateImageBatchView& state,
                         const StateFieldSlice& field, std::uint32_t layer,
                         const Tensor& live_rows, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("scatter_state_field: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(source.dtype)) {
        throw std::invalid_argument("scatter_state_field: unsupported source dtype");
    }
    common::check_device_tensor(source, "source", exec.device_id(), "scatter_state_field", false);
    common::check_contiguous_dtype(state.dst_offsets, DType::I64, "state.dst_offsets",
                                   exec.device_id(), "scatter_state_field", false);
    const std::size_t es        = dtype_size(source.dtype);
    const std::size_t row_bytes = static_cast<std::size_t>(source.ne[0]) * es;
    const int batch             = source.ne[1];
    if (source.ne[2] != 1 || source.ne[3] != 1 || source.nb[0] != static_cast<std::int64_t>(es) ||
        state.dst_offsets.ne[0] != batch || state.dst_offsets.ne[1] != 1) {
        throw std::invalid_argument("scatter_state_field: shape mismatch");
    }
    const std::int32_t* live_ptr = nullptr;
    if (live_rows.data != nullptr && common::tensor_numel(live_rows) > 0) {
        common::check_contiguous_dtype(live_rows, DType::I32, "live_rows", exec.device_id(),
                                       "scatter_state_field", false);
        if (live_rows.ne[0] != batch || live_rows.ne[1] != 1) {
            throw std::invalid_argument("scatter_state_field: live_rows shape mismatch");
        }
        live_ptr = static_cast<const std::int32_t*>(live_rows.data);
    }
    common::validate_state_image_batch(state, field, layer, batch, row_bytes, exec.device_id(),
                                       "scatter_state_field");
    StateScatterPack pack{};
    pack.count      = 1;
    pack.entries[0] = StateScatterEntry{
        .src        = static_cast<const std::uint8_t*>(source.data),
        .columns    = nullptr,
        .live       = live_ptr,
        .arena_base = reinterpret_cast<std::uint8_t*>(state.arena_base.data),
        .dst_offs   = static_cast<const std::int64_t*>(state.dst_offsets.data),
        .field_off  = field.offset_bytes +
                      static_cast<std::size_t>(layer) * field.layer_stride_bytes,
        .row_bytes  = row_bytes,
        .src_s1     = static_cast<std::size_t>(source.nb[1]),
        .src_s2     = 0,
        .batch      = batch,
    };
    const dim3 grid(static_cast<unsigned>(batch), 1);
    scatter_state_fields_kernel<<<grid, 256, 0, cuda_stream_of(exec)>>>(pack);
    CUDA_CHECK(cudaGetLastError());
}

void scatter_state_batch_columns(const Tensor& source, const Tensor& columns,
                                 const StateImageBatchView& state, const StateFieldSlice& field,
                                 std::uint32_t layer, const ExecutionView& exec) {
    const StateFieldScatterDesc desc{source, columns, state, field, layer};
    scatter_state_fields(std::span(&desc, 1), exec);
}

void scatter_state_fields(std::span<const StateFieldScatterDesc> fields, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("scatter_state_fields: invalid ExecutionView"); }
    if (fields.empty()) { return; }
    if (fields.size() > kMaxBatchedStateFields) {
        throw std::invalid_argument("scatter_state_fields: exceeds kMaxBatchedStateFields");
    }
    StateScatterPack pack{};
    pack.count    = static_cast<int>(fields.size());
    int max_batch = 0;
    for (std::size_t i = 0; i < fields.size(); ++i) {
        const auto& f = fields[i];
        if (!common::is_indexing_dtype(f.source.dtype)) {
            throw std::invalid_argument("scatter_state_fields: unsupported source dtype");
        }
        common::check_device_tensor(f.source, "source", exec.device_id(), "scatter_state_fields",
                                    false);
        common::check_contiguous_dtype(f.columns, DType::I32, "columns", exec.device_id(),
                                       "scatter_state_fields", false);
        common::check_contiguous_dtype(f.state.dst_offsets, DType::I64, "state.dst_offsets",
                                       exec.device_id(), "scatter_state_fields", false);
        const std::size_t es        = dtype_size(f.source.dtype);
        const std::size_t row_bytes = static_cast<std::size_t>(f.source.ne[0]) * es;
        const int batch             = f.source.ne[2];
        if (f.source.ne[3] != 1 || f.source.nb[0] != static_cast<std::int64_t>(es) || f.columns.ne[0] != batch ||
            f.columns.ne[1] != 1 || f.state.dst_offsets.ne[0] != batch ||
            f.state.dst_offsets.ne[1] != 1) {
            throw std::invalid_argument("scatter_state_fields: shape mismatch");
        }
        common::validate_state_image_batch(f.state, f.field, f.layer, batch, row_bytes,
                                           exec.device_id(), "scatter_state_fields");
        pack.entries[i] = StateScatterEntry{
            .src        = static_cast<const std::uint8_t*>(f.source.data),
            .columns    = static_cast<const std::int32_t*>(f.columns.data),
            .live       = nullptr,
            .arena_base = reinterpret_cast<std::uint8_t*>(f.state.arena_base.data),
            .dst_offs   = static_cast<const std::int64_t*>(f.state.dst_offsets.data),
            .field_off  = f.field.offset_bytes +
                          static_cast<std::size_t>(f.layer) * f.field.layer_stride_bytes,
            .row_bytes  = row_bytes,
            .src_s1     = static_cast<std::size_t>(f.source.nb[1]),
            .src_s2     = static_cast<std::size_t>(f.source.nb[2]),
            .batch      = batch,
        };
        max_batch = std::max(max_batch, batch);
    }
    const dim3 grid(static_cast<unsigned>(max_batch), static_cast<unsigned>(pack.count));
    scatter_state_fields_kernel<<<grid, 256, 0, cuda_stream_of(exec)>>>(pack);
    CUDA_CHECK(cudaGetLastError());
}

void scatter_ragged_last_columns(const Tensor& source, const RaggedBatchView& ragged,
                                 const StateImageBatchView& state, const StateFieldSlice& field,
                                 std::uint32_t layer, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("scatter_ragged_last_columns: invalid ExecutionView");
    }
    if (!common::is_indexing_dtype(source.dtype)) {
        throw std::invalid_argument("scatter_ragged_last_columns: unsupported source dtype");
    }
    common::check_contiguous_dtype(source, source.dtype, "source", exec.device_id(),
                                   "scatter_ragged_last_columns", false);
    common::check_contiguous_dtype(ragged.cu_seqlens, DType::I32, "ragged.cu_seqlens",
                                   exec.device_id(), "scatter_ragged_last_columns", false);
    common::check_contiguous_dtype(state.dst_offsets, DType::I64, "state.dst_offsets",
                                   exec.device_id(), "scatter_ragged_last_columns", false);
    if (source.ne[2] != 1 || source.ne[3] != 1 || ragged.num_seqs <= 0 ||
        source.ne[1] != ragged.total_tokens || ragged.cu_seqlens.ne[0] != ragged.num_seqs + 1 ||
        state.dst_offsets.ne[0] != ragged.num_seqs) {
        throw std::invalid_argument("scatter_ragged_last_columns: shape mismatch");
    }
    const std::size_t es        = dtype_size(source.dtype);
    const std::size_t row_bytes = static_cast<std::size_t>(source.ne[0]) * es;
    common::validate_state_image_batch(state, field, layer, ragged.num_seqs, row_bytes,
                                       exec.device_id(), "scatter_ragged_last_columns");
    const std::size_t field_off =
        field.offset_bytes + static_cast<std::size_t>(layer) * field.layer_stride_bytes;
    const unsigned blocks = static_cast<unsigned>(std::min<int>(ragged.num_seqs, 65535));
    scatter_ragged_last_columns_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), source.nb[1],
        static_cast<const std::int32_t*>(ragged.cu_seqlens.data),
        reinterpret_cast<std::uint8_t*>(state.arena_base.data),
        static_cast<const std::int64_t*>(state.dst_offsets.data), field_off, row_bytes,
        ragged.num_seqs);
    CUDA_CHECK(cudaGetLastError());
}

void concat_outer_to_inner(const Tensor& source, Tensor& destination, const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("concat_outer_to_inner: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(source.dtype) || source.dtype != destination.dtype) {
        throw std::invalid_argument("concat_outer_to_inner: unsupported or mismatched dtype");
    }
    common::check_contiguous_dtype(source, source.dtype, "source", exec.device_id(),
                                   "concat_outer_to_inner", false);
    common::check_contiguous_dtype(destination, destination.dtype, "destination", exec.device_id(),
                                   "concat_outer_to_inner", false);
    const int chunk  = source.ne[0];
    const int tokens = source.ne[1];
    const int ranks  = source.ne[2];
    if (source.ne[3] != 1 || destination.ne[2] != 1 || destination.ne[3] != 1 || chunk < 1 ||
        tokens < 1 || ranks < 1 || destination.ne[0] != chunk * ranks ||
        destination.ne[1] != tokens) {
        throw std::invalid_argument("concat_outer_to_inner: shape mismatch");
    }
    common::check_disjoint(source, destination, "source and destination", "concat_outer_to_inner");
    const std::size_t chunk_bytes = static_cast<std::size_t>(chunk) * dtype_size(source.dtype);
    const std::int64_t jobs       = static_cast<std::int64_t>(tokens) * ranks;
    const unsigned blocks         = static_cast<unsigned>(std::min<std::int64_t>(jobs, 65535));
    concat_outer_to_inner_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), static_cast<std::uint8_t*>(destination.data),
        chunk_bytes, tokens, ranks);
    CUDA_CHECK(cudaGetLastError());
}

void extract_inner_slice(const Tensor& source, std::int32_t inner_offset, Tensor& destination,
                         const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("extract_inner_slice: invalid ExecutionView"); }
    if (!common::is_indexing_dtype(source.dtype) || source.dtype != destination.dtype) {
        throw std::invalid_argument("extract_inner_slice: unsupported or mismatched dtype");
    }
    common::check_contiguous_dtype(source, source.dtype, "source", exec.device_id(),
                                   "extract_inner_slice", false);
    common::check_contiguous_dtype(destination, destination.dtype, "destination", exec.device_id(),
                                   "extract_inner_slice", false);
    if (source.ne[3] != 1 || destination.ne[3] != 1 || source.ne[1] != destination.ne[1] ||
        source.ne[2] != destination.ne[2] || inner_offset < 0 || destination.ne[0] < 1 ||
        inner_offset + destination.ne[0] > source.ne[0]) {
        throw std::invalid_argument("extract_inner_slice: invalid geometry or inner_offset");
    }
    common::check_disjoint(source, destination, "source and destination", "extract_inner_slice");
    const std::size_t es         = dtype_size(source.dtype);
    const std::size_t src_stride = static_cast<std::size_t>(source.ne[0]) * es;
    const std::size_t dst_stride = static_cast<std::size_t>(destination.ne[0]) * es;
    const std::size_t off_bytes  = static_cast<std::size_t>(inner_offset) * es;
    const std::int64_t total_cols =
        static_cast<std::int64_t>(destination.ne[1]) * destination.ne[2];
    const unsigned blocks = static_cast<unsigned>(std::min<std::int64_t>(total_cols, 65535));
    extract_inner_slice_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
        static_cast<const std::uint8_t*>(source.data), static_cast<std::uint8_t*>(destination.data),
        src_stride, dst_stride, off_bytes, total_cols);
    CUDA_CHECK(cudaGetLastError());
}

void copy_state_region_if_cow(const StateImageBatchView& state, std::size_t region_offset_bytes,
                              std::size_t region_bytes, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("copy_state_region_if_cow: invalid ExecutionView");
    }
    if (state.num_seqs <= 0 || region_bytes == 0U) { return; }
    if (state.arena_base.data == nullptr || state.src_offsets.data == nullptr ||
        state.dst_offsets.data == nullptr) {
        throw std::invalid_argument("copy_state_region_if_cow: null arena or offsets");
    }
    common::check_contiguous_dtype(state.src_offsets, DType::I64, "state.src_offsets",
                                   exec.device_id(), "copy_state_region_if_cow", false);
    common::check_contiguous_dtype(state.dst_offsets, DType::I64, "state.dst_offsets",
                                   exec.device_id(), "copy_state_region_if_cow", false);
    if (state.src_offsets.ne[0] != state.num_seqs || state.dst_offsets.ne[0] != state.num_seqs) {
        throw std::invalid_argument("copy_state_region_if_cow: offset vector length mismatch");
    }
    if (region_offset_bytes + region_bytes > state.image_bytes) {
        throw std::invalid_argument("copy_state_region_if_cow: region exceeds image_bytes");
    }
    const unsigned blocks_x = static_cast<unsigned>(
        std::min<std::size_t>(64U, std::max<std::size_t>(1U, (region_bytes + 65535U) / 65536U)));
    const dim3 grid(blocks_x, static_cast<unsigned>(state.num_seqs));
    copy_state_region_if_cow_kernel<<<grid, 256, 0, cuda_stream_of(exec)>>>(
        reinterpret_cast<std::uint8_t*>(state.arena_base.data),
        static_cast<const std::int64_t*>(state.src_offsets.data),
        static_cast<const std::int64_t*>(state.dst_offsets.data), region_offset_bytes, region_bytes,
        state.num_seqs);
    CUDA_CHECK(cudaGetLastError());
}

void vision_unfold_3x3(const Tensor& patch_hidden, const Tensor& grid_hw, Tensor& out,
                       const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("vision_unfold_3x3: invalid ExecutionView"); }
    common::validate_vision_unfold_3x3(patch_hidden, grid_hw, out, exec.device_id());
    if (grid_hw.data == nullptr) { return; }
    const int C                = patch_hidden.ne[0];
    const int num_images       = grid_hw.ne[1];
    const int total_out_tokens = out.ne[1];
    const auto* src_ptr        = static_cast<const std::uint16_t*>(patch_hidden.data);
    const auto* hw_ptr         = static_cast<const std::int32_t*>(grid_hw.data);
    auto* out_ptr              = static_cast<std::uint16_t*>(out.data);
    const auto stream          = cuda_stream_of(exec);

    const bool vec8_ok = (C % 8 == 0) && common::is_aligned_ptr(src_ptr, 16) &&
                         common::is_aligned_ptr(out_ptr, 16);
    if (vec8_ok) {
        const int c_tiles             = (C + 255) / 256;
        const std::int64_t total_ctas = static_cast<std::int64_t>(total_out_tokens) * c_tiles;
        vision_unfold_3x3_vec8_kernel<<<static_cast<unsigned>(total_ctas), 288, 0, stream>>>(
            src_ptr, hw_ptr, out_ptr, C, num_images, c_tiles);
    } else {
        vision_unfold_3x3_scalar_kernel<<<static_cast<unsigned>(total_out_tokens), 256, 0, stream>>>(
            src_ptr, hw_ptr, out_ptr, C, num_images);
    }
    CUDA_CHECK(cudaGetLastError());
}

void mean_pool_columns(const Tensor& source, std::int32_t group_size, Tensor& out,
                       const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("mean_pool_columns: invalid ExecutionView"); }
    common::validate_mean_pool_columns(source, group_size, out, exec.device_id());
    const std::int32_t rows   = source.ne[0];
    const std::int32_t groups = out.ne[1];
    constexpr int kBlock      = 256;
    const dim3 grid(static_cast<unsigned>((rows + kBlock - 1) / kBlock),
                    static_cast<unsigned>(std::min<std::int32_t>(groups, 65535)));
    mean_pool_columns_kernel<<<grid, kBlock, 0, cuda_stream_of(exec)>>>(
        static_cast<const __nv_bfloat16*>(source.data), static_cast<__nv_bfloat16*>(out.data), rows,
        groups, group_size);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
