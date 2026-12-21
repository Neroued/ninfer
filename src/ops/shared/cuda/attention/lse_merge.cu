#include "cuda_bridge.h"
#include "ninfer/ops/attention/dense.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

bool is_ptr_aligned(const void* ptr, std::size_t alignment) noexcept {
    return (reinterpret_cast<std::uintptr_t>(ptr) & (alignment - 1U)) == 0U;
}

std::int64_t checked_numel_nonneg(const Tensor& t, const char* op_name, const char* arg_name) {
    std::int64_t n = 1;
    for (int i = 0; i < 4; ++i) {
        if (t.ne[i] < 0) {
            throw std::invalid_argument(std::string(op_name) + ": " + arg_name +
                                        " has negative extent");
        }
        if (t.ne[i] == 0) {
            n = 0;
        } else if (n != 0) {
            if (__builtin_mul_overflow(n, static_cast<std::int64_t>(t.ne[i]), &n)) {
                throw std::overflow_error(std::string(op_name) + ": " + arg_name +
                                          " element count overflow");
            }
        }
    }
    return n;
}

// One warp (32 lanes) per (peer, local_head, local_token) row; 8 warps (256 threads) per CTA.
// gridDim.y = peers eliminates 64-bit divisions on the hot pack path.
template <bool SplitHeads>
__global__ void attention_cp_pack_o_lse_kernel(
    const __nv_bfloat16* __restrict__ partial_out, const float* __restrict__ partial_lse,
    std::uint8_t* __restrict__ packed_send, std::int32_t head_dim, std::int32_t local_heads,
    std::int32_t local_tokens, std::int32_t peers, std::size_t o_bytes_per_peer,
    std::size_t lse_offset_bytes, std::size_t lse_bytes_per_peer, std::size_t peer_stride_bytes,
    bool vec_aligned) {
    const std::int32_t r = static_cast<std::int32_t>(blockIdx.y);
    std::uint8_t* slot   = packed_send + static_cast<std::size_t>(r) * peer_stride_bytes;

    // Zero the <= 30B alignment gaps in blockIdx.x == 0 (clean RDMA + initcheck).
    if (blockIdx.x == 0U) {
        const std::uint32_t o_pad =
            static_cast<std::uint32_t>(lse_offset_bytes - o_bytes_per_peer);
        const std::uint32_t lse_pad =
            static_cast<std::uint32_t>(peer_stride_bytes - (lse_offset_bytes + lse_bytes_per_peer));
        const std::uint32_t tid = threadIdx.x;
        if (tid < o_pad) {
            slot[o_bytes_per_peer + tid] = 0U;
        } else if (tid < o_pad + lse_pad) {
            slot[lse_offset_bytes + lse_bytes_per_peer + (tid - o_pad)] = 0U;
        }
    }

    const int lane                 = static_cast<int>(threadIdx.x & 31U);
    const int warp                 = static_cast<int>(threadIdx.x >> 5);
    const std::int64_t rows_peer   = static_cast<std::int64_t>(local_heads) * local_tokens;
    const std::int64_t row_stride  = static_cast<std::int64_t>(gridDim.x) * (blockDim.x >> 5);
    const std::int64_t total_heads = static_cast<std::int64_t>(local_heads) * peers;
    auto* dst_o_base               = reinterpret_cast<__nv_bfloat16*>(slot);
    auto* dst_lse_base             = reinterpret_cast<float*>(slot + lse_offset_bytes);

    for (std::int64_t row_loc = static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + warp;
         row_loc < rows_peer; row_loc += row_stride) {
        std::int64_t src_row = static_cast<std::int64_t>(r) * rows_peer + row_loc;
        if constexpr (SplitHeads) {
            const std::int32_t row32 = static_cast<std::int32_t>(row_loc);
            const std::int32_t t_loc = row32 / local_heads;
            const std::int32_t h_loc = row32 - t_loc * local_heads;
            src_row = static_cast<std::int64_t>(t_loc) * total_heads +
                      static_cast<std::int64_t>(r) * local_heads + h_loc;
        }
        const __nv_bfloat16* src_o = partial_out + src_row * head_dim;
        __nv_bfloat16* dst_o       = dst_o_base + row_loc * head_dim;
        if (vec_aligned && head_dim == 256) {
            common::store_vec(dst_o + lane * 8, common::load_vec<uint4>(src_o + lane * 8));
        } else if (vec_aligned && head_dim == 128) {
            *reinterpret_cast<uint2*>(dst_o + lane * 4) =
                *reinterpret_cast<const uint2*>(src_o + lane * 4);
        } else if (vec_aligned && head_dim == 64) {
            *reinterpret_cast<std::uint32_t*>(dst_o + lane * 2) =
                *reinterpret_cast<const std::uint32_t*>(src_o + lane * 2);
        } else if (vec_aligned && (head_dim & 7) == 0) {
            for (std::int32_t d = lane * 8; d < head_dim; d += 256) {
                common::store_vec(dst_o + d, common::load_vec<uint4>(src_o + d));
            }
        } else {
            for (std::int32_t d = lane; d < head_dim; d += 32) { dst_o[d] = src_o[d]; }
        }
        if (lane == 0) { dst_lse_base[row_loc] = partial_lse[src_row]; }
    }
}

// One warp (32 lanes) per (q_head, token) pair.
// 8 warps (256 threads) per CTA along token/head rows for high SM occupancy across small and large T.
__global__ void attention_lse_merge_kernel(const std::uint8_t* __restrict__ partial_outs_bytes,
                                           const std::uint8_t* __restrict__ partial_lses_bytes,
                                           const __nv_bfloat16* __restrict__ output_gate,
                                           __nv_bfloat16* __restrict__ out,
                                           float* __restrict__ lse_out, std::int32_t head_dim,
                                           std::int32_t query_heads, std::int32_t tokens,
                                           std::int32_t ranks, std::int64_t rank_o_byte_stride,
                                           std::int64_t rank_lse_byte_stride, bool vec_aligned) {
    const std::int64_t total_rows = static_cast<std::int64_t>(query_heads) * tokens;
    const std::int64_t row =
        static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= total_rows) { return; }

    const int lane = static_cast<int>(threadIdx.x & 31U);
    const std::uint8_t* lse_row_base =
        partial_lses_bytes + row * static_cast<std::int64_t>(sizeof(float));
    const std::uint8_t* out_row_base =
        partial_outs_bytes + row * static_cast<std::int64_t>(head_dim) * sizeof(__nv_bfloat16);
    __nv_bfloat16* dst        = out + row * head_dim;
    const __nv_bfloat16* gptr = output_gate != nullptr ? (output_gate + row * head_dim) : nullptr;

    auto load_lse = [&](std::int32_t r) -> float {
        return *reinterpret_cast<const float*>(lse_row_base +
                                               static_cast<std::int64_t>(r) * rank_lse_byte_stride);
    };
    auto rank_out_ptr = [&](std::int32_t r) -> const __nv_bfloat16* {
        return reinterpret_cast<const __nv_bfloat16*>(
            out_row_base + static_cast<std::int64_t>(r) * rank_o_byte_stride);
    };

    // 1. Find global max LSE across all ranks (skipping non-finite / -inf empty ranks).
    float local_max = -INFINITY;
    for (std::int32_t r = lane; r < ranks; r += 32) {
        const float v = load_lse(r);
        if (isfinite(v) && v > local_max) { local_max = v; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffU, local_max, off));
    }
    const float m_global = local_max;

    // All ranks empty (e.g., inert tail column or zero attended keys).
    if (!isfinite(m_global)) {
        if (vec_aligned && head_dim == 256) {
            common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
        } else if (vec_aligned && head_dim == 128) {
            *reinterpret_cast<uint2*>(dst + lane * 4) = make_uint2(0U, 0U);
        } else if (vec_aligned && head_dim == 64) {
            *reinterpret_cast<std::uint32_t*>(dst + lane * 2) = 0U;
        } else if (vec_aligned && (head_dim & 7) == 0) {
            for (std::int32_t d = lane * 8; d < head_dim; d += 256) {
                common::store_vec(dst + d, make_uint4(0U, 0U, 0U, 0U));
            }
        } else {
            const __nv_bfloat16 z = __float2bfloat16_rn(0.0F);
            for (std::int32_t d = lane; d < head_dim; d += 32) { dst[d] = z; }
        }
        if (lse_out != nullptr && lane == 0) { lse_out[row] = -INFINITY; }
        return;
    }

    // 2. Compute sum of weights across all ranks; cache w_lane in registers for fast ranks <= 32 path.
    float local_sum = 0.0F;
    float w_lane    = 0.0F;
    if (ranks <= 32) {
        if (lane < ranks) {
            const float v = load_lse(lane);
            w_lane        = isfinite(v) ? __expf(v - m_global) : 0.0F;
            local_sum     = w_lane;
        }
    } else {
        for (std::int32_t r = lane; r < ranks; r += 32) {
            const float v = load_lse(r);
            if (isfinite(v)) { local_sum += __expf(v - m_global); }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffU, local_sum, off);
    }
    const float l_global = local_sum;
    const float inv_l    = 1.0F / l_global;

    // 3. Weighted FP32 accumulation across ranks + optional in-register sigmoid(output_gate).
    auto rank_weight = [&](std::int32_t r) -> float {
        if (ranks <= 32) { return __shfl_sync(0xffffffffU, w_lane, r); }
        const float v = load_lse(r);
        return isfinite(v) ? __expf(v - m_global) : 0.0F;
    };

    if (vec_aligned && head_dim == 256) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (std::int32_t r = 0; r < ranks; ++r) {
            const float wr = rank_weight(r);
            if (wr == 0.0F) { continue; }
            const uint4 raw = common::load_vec<uint4>(rank_out_ptr(r) + lane * 8);
            const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
            const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
            const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
            acc[0] = __fmaf_rn(f0.x, wr, acc[0]); acc[1] = __fmaf_rn(f0.y, wr, acc[1]);
            acc[2] = __fmaf_rn(f1.x, wr, acc[2]); acc[3] = __fmaf_rn(f1.y, wr, acc[3]);
            acc[4] = __fmaf_rn(f2.x, wr, acc[4]); acc[5] = __fmaf_rn(f2.y, wr, acc[5]);
            acc[6] = __fmaf_rn(f3.x, wr, acc[6]); acc[7] = __fmaf_rn(f3.y, wr, acc[7]);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[i] *= inv_l; }
        if (gptr != nullptr) {
            const uint4 graw = common::load_vec<uint4>(gptr + lane * 8);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
            const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
            acc[0] *= common::sigmoid(g0.x); acc[1] *= common::sigmoid(g0.y);
            acc[2] *= common::sigmoid(g1.x); acc[3] *= common::sigmoid(g1.y);
            acc[4] *= common::sigmoid(g2.x); acc[5] *= common::sigmoid(g2.y);
            acc[6] *= common::sigmoid(g3.x); acc[7] *= common::sigmoid(g3.y);
        }
        common::store_vec(dst + lane * 8,
                          make_uint4(common::pack_bf16x2(acc[0], acc[1]),
                                     common::pack_bf16x2(acc[2], acc[3]),
                                     common::pack_bf16x2(acc[4], acc[5]),
                                     common::pack_bf16x2(acc[6], acc[7])));
    } else if (vec_aligned && head_dim == 128) {
        float acc[4] = {0, 0, 0, 0};
        for (std::int32_t r = 0; r < ranks; ++r) {
            const float wr = rank_weight(r);
            if (wr == 0.0F) { continue; }
            const uint2 raw = *reinterpret_cast<const uint2*>(rank_out_ptr(r) + lane * 4);
            const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
            const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
            acc[0] = __fmaf_rn(f0.x, wr, acc[0]); acc[1] = __fmaf_rn(f0.y, wr, acc[1]);
            acc[2] = __fmaf_rn(f1.x, wr, acc[2]); acc[3] = __fmaf_rn(f1.y, wr, acc[3]);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[i] *= inv_l; }
        if (gptr != nullptr) {
            const uint2 graw = *reinterpret_cast<const uint2*>(gptr + lane * 4);
            const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
            const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
            acc[0] *= common::sigmoid(g0.x); acc[1] *= common::sigmoid(g0.y);
            acc[2] *= common::sigmoid(g1.x); acc[3] *= common::sigmoid(g1.y);
        }
        *reinterpret_cast<uint2*>(dst + lane * 4) =
            make_uint2(common::pack_bf16x2(acc[0], acc[1]), common::pack_bf16x2(acc[2], acc[3]));
    } else if (vec_aligned && head_dim == 64) {
        float acc0 = 0.0F;
        float acc1 = 0.0F;
        for (std::int32_t r = 0; r < ranks; ++r) {
            const float wr = rank_weight(r);
            if (wr == 0.0F) { continue; }
            const std::uint32_t raw =
                *reinterpret_cast<const std::uint32_t*>(rank_out_ptr(r) + lane * 2);
            const float2 f0 = common::bf16x2_bits_to_float2(raw);
            acc0 = __fmaf_rn(f0.x, wr, acc0);
            acc1 = __fmaf_rn(f0.y, wr, acc1);
        }
        acc0 *= inv_l;
        acc1 *= inv_l;
        if (gptr != nullptr) {
            const std::uint32_t graw = *reinterpret_cast<const std::uint32_t*>(gptr + lane * 2);
            const float2 g0          = common::bf16x2_bits_to_float2(graw);
            acc0 *= common::sigmoid(g0.x);
            acc1 *= common::sigmoid(g0.y);
        }
        *reinterpret_cast<std::uint32_t*>(dst + lane * 2) = common::pack_bf16x2(acc0, acc1);
    } else if (vec_aligned && (head_dim & 7) == 0) {
        // Iterate full warp chunks so all 32 lanes participate in rank_weight's __shfl_sync.
        for (std::int32_t base = 0; base < head_dim; base += 256) {
            const std::int32_t d = base + lane * 8;
            const bool active    = (d < head_dim);
            float acc[8]         = {0, 0, 0, 0, 0, 0, 0, 0};
            for (std::int32_t r = 0; r < ranks; ++r) {
                const float wr = rank_weight(r);
                if (!active || wr == 0.0F) { continue; }
                const uint4 raw = common::load_vec<uint4>(rank_out_ptr(r) + d);
                const float2 f0 = common::bf16x2_bits_to_float2(raw.x);
                const float2 f1 = common::bf16x2_bits_to_float2(raw.y);
                const float2 f2 = common::bf16x2_bits_to_float2(raw.z);
                const float2 f3 = common::bf16x2_bits_to_float2(raw.w);
                acc[0] = __fmaf_rn(f0.x, wr, acc[0]); acc[1] = __fmaf_rn(f0.y, wr, acc[1]);
                acc[2] = __fmaf_rn(f1.x, wr, acc[2]); acc[3] = __fmaf_rn(f1.y, wr, acc[3]);
                acc[4] = __fmaf_rn(f2.x, wr, acc[4]); acc[5] = __fmaf_rn(f2.y, wr, acc[5]);
                acc[6] = __fmaf_rn(f3.x, wr, acc[6]); acc[7] = __fmaf_rn(f3.y, wr, acc[7]);
            }
            if (active) {
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[i] *= inv_l; }
                if (gptr != nullptr) {
                    const uint4 graw = common::load_vec<uint4>(gptr + d);
                    const float2 g0  = common::bf16x2_bits_to_float2(graw.x);
                    const float2 g1  = common::bf16x2_bits_to_float2(graw.y);
                    const float2 g2  = common::bf16x2_bits_to_float2(graw.z);
                    const float2 g3  = common::bf16x2_bits_to_float2(graw.w);
                    acc[0] *= common::sigmoid(g0.x); acc[1] *= common::sigmoid(g0.y);
                    acc[2] *= common::sigmoid(g1.x); acc[3] *= common::sigmoid(g1.y);
                    acc[4] *= common::sigmoid(g2.x); acc[5] *= common::sigmoid(g2.y);
                    acc[6] *= common::sigmoid(g3.x); acc[7] *= common::sigmoid(g3.y);
                }
                common::store_vec(dst + d,
                                  make_uint4(common::pack_bf16x2(acc[0], acc[1]),
                                             common::pack_bf16x2(acc[2], acc[3]),
                                             common::pack_bf16x2(acc[4], acc[5]),
                                             common::pack_bf16x2(acc[6], acc[7])));
            }
        }
    } else {
        for (std::int32_t base = 0; base < head_dim; base += 32) {
            const std::int32_t d = base + lane;
            const bool active    = (d < head_dim);
            float acc            = 0.0F;
            for (std::int32_t r = 0; r < ranks; ++r) {
                const float wr = rank_weight(r);
                if (!active || wr == 0.0F) { continue; }
                acc = __fmaf_rn(__bfloat162float(rank_out_ptr(r)[d]), wr, acc);
            }
            if (active) {
                float val = acc * inv_l;
                if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
                dst[d] = __float2bfloat16_rn(val);
            }
        }
    }

    if (lse_out != nullptr && lane == 0) {
        lse_out[row] = m_global + logf(l_global);
    }
}

void launch_lse_merge(const std::uint8_t* partial_outs_bytes,
                      const std::uint8_t* partial_lses_bytes, const __nv_bfloat16* gate_ptr,
                      __nv_bfloat16* out_ptr, float* lse_out_ptr, std::int32_t D, std::int32_t Hq,
                      std::int32_t T, std::int32_t R, std::int64_t rank_o_byte_stride,
                      std::int64_t rank_lse_byte_stride, const ExecutionView& exec) {
    const std::size_t vec_align =
        (D == 256 || (D > 128 && (D & 7) == 0)) ? 16U : ((D == 128) ? 8U : ((D == 64) ? 4U : 1U));
    const bool vec_aligned =
        vec_align > 1U && is_ptr_aligned(partial_outs_bytes, vec_align) &&
        is_ptr_aligned(out_ptr, vec_align) &&
        (gate_ptr == nullptr || is_ptr_aligned(gate_ptr, vec_align)) &&
        ((rank_o_byte_stride & static_cast<std::int64_t>(vec_align - 1U)) == 0);

    constexpr int kWarpsPerBlock  = 8;
    const std::int64_t total_rows = static_cast<std::int64_t>(Hq) * T;
    const unsigned grid_x =
        static_cast<unsigned>((total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    attention_lse_merge_kernel<<<grid_x, kWarpsPerBlock * 32, 0, cuda_stream_of(exec)>>>(
        partial_outs_bytes, partial_lses_bytes, gate_ptr, out_ptr, lse_out_ptr, D, Hq, T, R,
        rank_o_byte_stride, rank_lse_byte_stride, vec_aligned);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void attention_lse_merge(const Tensor& partial_outs, const Tensor& partial_lses, Tensor& out,
                         const ExecutionView& exec, const Tensor* output_gate, Tensor* lse_out) {
    if (!exec.valid()) {
        throw std::invalid_argument("attention_lse_merge: invalid ExecutionView");
    }
    if (partial_outs.dtype != DType::BF16 || partial_lses.dtype != DType::FP32 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "attention_lse_merge: expected BF16 partial_outs/out and FP32 partial_lses");
    }
    if (!partial_outs.is_contiguous() || !partial_lses.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("attention_lse_merge: inputs and output must be contiguous");
    }
    if (!is_device_memory(partial_outs.memory_kind) ||
        !is_device_memory(partial_lses.memory_kind) ||
        !is_device_memory(out.memory_kind)) {
        throw std::invalid_argument("attention_lse_merge: tensors must reside on Device");
    }

    const std::int32_t D  = partial_outs.ne[0];
    const std::int32_t Hq = partial_outs.ne[1];
    const std::int32_t T  = partial_outs.ne[2];
    const std::int32_t R  = partial_outs.ne[3];
    if (D <= 0 || Hq <= 0 || T < 0 || R <= 0) {
        throw std::invalid_argument("attention_lse_merge: invalid partial_outs dimensions");
    }
    if (partial_lses.ne[0] != Hq || partial_lses.ne[1] != T || partial_lses.ne[2] != R ||
        partial_lses.ne[3] != 1) {
        throw std::invalid_argument("attention_lse_merge: partial_lses shape must be [Hq, T, R]");
    }
    if (out.ne[0] != D || out.ne[1] != Hq ||
        static_cast<std::int64_t>(out.ne[2]) * out.ne[3] != T) {
        throw std::invalid_argument(
            "attention_lse_merge: out shape must be [D, Hq, T] or [D, Hq, W, B] with W*B == T");
    }

    const __nv_bfloat16* gate_ptr = nullptr;
    if (output_gate != nullptr && output_gate->data != nullptr) {
        if (output_gate->dtype != DType::BF16 || !output_gate->is_contiguous() ||
            !is_device_memory(output_gate->memory_kind) || output_gate->ne[0] != D ||
            output_gate->ne[1] != Hq ||
            static_cast<std::int64_t>(output_gate->ne[2]) * output_gate->ne[3] != T) {
            throw std::invalid_argument(
                "attention_lse_merge: output_gate must be contiguous Device BF16 [D, Hq, T]");
        }
        gate_ptr = static_cast<const __nv_bfloat16*>(output_gate->data);
    }

    float* lse_out_ptr = nullptr;
    if (lse_out != nullptr && lse_out->data != nullptr) {
        if (lse_out->dtype != DType::FP32 || !lse_out->is_contiguous() ||
            !is_device_memory(lse_out->memory_kind) || lse_out->ne[0] != Hq ||
            static_cast<std::int64_t>(lse_out->ne[1]) * lse_out->ne[2] * lse_out->ne[3] != T) {
            throw std::invalid_argument(
                "attention_lse_merge: lse_out must be contiguous Device FP32 [Hq, T]");
        }
        lse_out_ptr = static_cast<float*>(lse_out->data);
    }

    if (T == 0) { return; }
    if (partial_outs.data == nullptr || partial_lses.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("attention_lse_merge: null tensor data pointer");
    }

    const std::int64_t total_rows = static_cast<std::int64_t>(Hq) * T;
    launch_lse_merge(static_cast<const std::uint8_t*>(partial_outs.data),
                     static_cast<const std::uint8_t*>(partial_lses.data), gate_ptr,
                     static_cast<__nv_bfloat16*>(out.data), lse_out_ptr, D, Hq, T, R,
                     total_rows * static_cast<std::int64_t>(D) * sizeof(__nv_bfloat16),
                     total_rows * static_cast<std::int64_t>(sizeof(float)), exec);
}

void attention_cp_pack_o_lse(const Tensor& partial_out, const Tensor& partial_lse,
                             AttentionCpSplitAxis split_axis, std::int32_t peers,
                             Tensor& packed_send, const ExecutionView& exec) {
    if (!exec.valid()) {
        throw std::invalid_argument("attention_cp_pack_o_lse: invalid ExecutionView");
    }
    if (peers <= 0) {
        throw std::invalid_argument("attention_cp_pack_o_lse: peers must be >= 1");
    }
    if (split_axis != AttentionCpSplitAxis::Heads && split_axis != AttentionCpSplitAxis::Tokens) {
        throw std::invalid_argument("attention_cp_pack_o_lse: invalid AttentionCpSplitAxis");
    }
    if (partial_out.dtype != DType::BF16 || partial_lse.dtype != DType::FP32 ||
        packed_send.dtype != DType::U8) {
        throw std::invalid_argument(
            "attention_cp_pack_o_lse: expected BF16 partial_out, FP32 partial_lse, U8 packed_send");
    }
    if (!is_device_memory(partial_out.memory_kind) || !is_device_memory(partial_lse.memory_kind) ||
        !is_device_memory(packed_send.memory_kind)) {
        throw std::invalid_argument("attention_cp_pack_o_lse: tensors must reside on Device");
    }

    const std::int64_t po_numel   = checked_numel_nonneg(partial_out, "attention_cp_pack_o_lse", "partial_out");
    const std::int64_t pl_numel   = checked_numel_nonneg(partial_lse, "attention_cp_pack_o_lse", "partial_lse");
    const std::int64_t pack_numel = checked_numel_nonneg(packed_send, "attention_cp_pack_o_lse", "packed_send");

    const std::int32_t D     = partial_out.ne[0];
    const std::int32_t Hq_in = partial_out.ne[1];
    if (D <= 0 || Hq_in <= 0) {
        throw std::invalid_argument("attention_cp_pack_o_lse: D and Hq must be > 0");
    }

    std::int32_t local_heads  = 0;
    std::int32_t local_tokens = 0;
    if (split_axis == AttentionCpSplitAxis::Heads) {
        if ((Hq_in % peers) != 0) {
            throw std::invalid_argument(
                "attention_cp_pack_o_lse: Heads split requires Hq_in divisible by peers");
        }
        const std::int64_t T_in =
            static_cast<std::int64_t>(partial_out.ne[2]) * partial_out.ne[3];
        if (T_in > std::numeric_limits<std::int32_t>::max()) {
            throw std::invalid_argument("attention_cp_pack_o_lse: token count exceeds INT32_MAX");
        }
        if (partial_lse.ne[0] != Hq_in ||
            static_cast<std::int64_t>(partial_lse.ne[1]) * partial_lse.ne[2] != T_in ||
            partial_lse.ne[3] != 1) {
            throw std::invalid_argument(
                "attention_cp_pack_o_lse: Heads split expects partial_lse [Hq_in, T] or [Hq_in, W, B]");
        }
        local_heads  = Hq_in / peers;
        local_tokens = static_cast<std::int32_t>(T_in);
    } else {
        if (partial_out.ne[3] != 1) {
            throw std::invalid_argument(
                "attention_cp_pack_o_lse: Tokens split expects 3D partial_out [D, Hq, T_in]");
        }
        const std::int32_t T_in = partial_out.ne[2];
        if ((T_in % peers) != 0) {
            throw std::invalid_argument(
                "attention_cp_pack_o_lse: Tokens split requires T_in divisible by peers");
        }
        if (partial_lse.ne[0] != Hq_in || partial_lse.ne[1] != T_in || partial_lse.ne[2] != 1 ||
            partial_lse.ne[3] != 1) {
            throw std::invalid_argument(
                "attention_cp_pack_o_lse: Tokens split expects 2D partial_lse [Hq, T_in]");
        }
        local_heads  = Hq_in;
        local_tokens = T_in / peers;
    }

    const auto layout = plan_attention_cp_packed_layout(D, local_heads, local_tokens, peers);
    if (static_cast<std::size_t>(pack_numel) != layout.total_bytes) {
        throw std::invalid_argument(
            "attention_cp_pack_o_lse: packed_send byte size must equal layout.total_bytes");
    }

    if (local_tokens == 0) { return; }

    if (po_numel <= 0 || pl_numel <= 0 || !partial_out.is_contiguous() ||
        !partial_lse.is_contiguous() || !packed_send.is_contiguous()) {
        throw std::invalid_argument("attention_cp_pack_o_lse: tensors must be contiguous");
    }
    if (partial_out.data == nullptr || partial_lse.data == nullptr || packed_send.data == nullptr) {
        throw std::invalid_argument("attention_cp_pack_o_lse: null tensor data pointer");
    }
    if (!is_ptr_aligned(packed_send.data, 4U)) {
        throw std::invalid_argument(
            "attention_cp_pack_o_lse: packed_send must be at least 4-byte aligned");
    }

    const bool split_heads    = (split_axis == AttentionCpSplitAxis::Heads && peers > 1);
    const std::size_t v_align =
        (D == 256 || (D > 128 && (D & 7) == 0)) ? 16U : ((D == 128) ? 8U : ((D == 64) ? 4U : 1U));
    const bool vec_aligned    = v_align > 1U && is_ptr_aligned(partial_out.data, v_align) &&
                             is_ptr_aligned(packed_send.data, v_align);

    constexpr std::int64_t kWarpsPerBlock = 8;
    const std::int64_t rows_per_peer      = static_cast<std::int64_t>(local_heads) * local_tokens;
    const std::int64_t blocks_x           = (rows_per_peer + kWarpsPerBlock - 1) / kWarpsPerBlock;
    const dim3 grid(static_cast<unsigned>(std::min<std::int64_t>(blocks_x, 65535)),
                    static_cast<unsigned>(peers));
    auto stream = cuda_stream_of(exec);

    const auto* po_ptr = static_cast<const __nv_bfloat16*>(partial_out.data);
    const auto* pl_ptr = static_cast<const float*>(partial_lse.data);
    auto* pack_ptr     = static_cast<std::uint8_t*>(packed_send.data);

    if (split_heads) {
        attention_cp_pack_o_lse_kernel<true><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            po_ptr, pl_ptr, pack_ptr, D, local_heads, local_tokens, peers,
            layout.o_bytes_per_peer, layout.lse_offset_bytes, layout.lse_bytes_per_peer,
            layout.peer_stride_bytes, vec_aligned);
    } else {
        attention_cp_pack_o_lse_kernel<false><<<grid, kWarpsPerBlock * 32, 0, stream>>>(
            po_ptr, pl_ptr, pack_ptr, D, local_heads, local_tokens, peers,
            layout.o_bytes_per_peer, layout.lse_offset_bytes, layout.lse_bytes_per_peer,
            layout.peer_stride_bytes, vec_aligned);
    }
    CUDA_CHECK(cudaGetLastError());
}

void attention_lse_merge_packed(const Tensor& packed_recv, std::int32_t peers, Tensor& out,
                                const ExecutionView& exec, const Tensor* output_gate,
                                Tensor* lse_out) {
    if (!exec.valid()) {
        throw std::invalid_argument("attention_lse_merge_packed: invalid ExecutionView");
    }
    if (peers <= 0) {
        throw std::invalid_argument("attention_lse_merge_packed: peers must be >= 1");
    }
    if (packed_recv.dtype != DType::U8 || out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "attention_lse_merge_packed: expected U8 packed_recv and BF16 out");
    }
    if (!is_device_memory(packed_recv.memory_kind) || !is_device_memory(out.memory_kind)) {
        throw std::invalid_argument("attention_lse_merge_packed: tensors must reside on Device");
    }

    const std::int64_t pack_numel =
        checked_numel_nonneg(packed_recv, "attention_lse_merge_packed", "packed_recv");
    (void)checked_numel_nonneg(out, "attention_lse_merge_packed", "out");

    const std::int32_t D   = out.ne[0];
    const std::int32_t Hq  = out.ne[1];
    const std::int64_t T64 = static_cast<std::int64_t>(out.ne[2]) * out.ne[3];
    if (D <= 0 || Hq <= 0 || T64 > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("attention_lse_merge_packed: invalid out dimensions");
    }
    const std::int32_t T = static_cast<std::int32_t>(T64);

    const auto layout = plan_attention_cp_packed_layout(D, Hq, T, peers);
    if (static_cast<std::size_t>(pack_numel) != layout.total_bytes) {
        throw std::invalid_argument(
            "attention_lse_merge_packed: packed_recv byte size must equal layout.total_bytes");
    }

    const __nv_bfloat16* gate_ptr = nullptr;
    if (output_gate != nullptr && output_gate->data != nullptr) {
        const std::int64_t g_numel =
            checked_numel_nonneg(*output_gate, "attention_lse_merge_packed", "output_gate");
        if (output_gate->dtype != DType::BF16 || !is_device_memory(output_gate->memory_kind) ||
            output_gate->ne[0] != D || output_gate->ne[1] != Hq ||
            static_cast<std::int64_t>(output_gate->ne[2]) * output_gate->ne[3] != T64 ||
            (g_numel > 0 && !output_gate->is_contiguous())) {
            throw std::invalid_argument(
                "attention_lse_merge_packed: output_gate must be contiguous Device BF16 [D, Hq, T]");
        }
        gate_ptr = static_cast<const __nv_bfloat16*>(output_gate->data);
    }

    float* lse_out_ptr = nullptr;
    if (lse_out != nullptr && lse_out->data != nullptr) {
        const std::int64_t l_numel =
            checked_numel_nonneg(*lse_out, "attention_lse_merge_packed", "lse_out");
        if (lse_out->dtype != DType::FP32 || !is_device_memory(lse_out->memory_kind) ||
            lse_out->ne[0] != Hq ||
            static_cast<std::int64_t>(lse_out->ne[1]) * lse_out->ne[2] * lse_out->ne[3] != T64 ||
            (l_numel > 0 && !lse_out->is_contiguous())) {
            throw std::invalid_argument(
                "attention_lse_merge_packed: lse_out must be contiguous Device FP32 [Hq, T]");
        }
        lse_out_ptr = static_cast<float*>(lse_out->data);
    }

    if (T == 0) { return; }

    if (!packed_recv.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("attention_lse_merge_packed: tensors must be contiguous");
    }
    if (packed_recv.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("attention_lse_merge_packed: null tensor data pointer");
    }
    if (!is_ptr_aligned(packed_recv.data, 4U)) {
        throw std::invalid_argument(
            "attention_lse_merge_packed: packed_recv must be at least 4-byte aligned");
    }

    const auto* recv_bytes = static_cast<const std::uint8_t*>(packed_recv.data);
    launch_lse_merge(recv_bytes, recv_bytes + layout.lse_offset_bytes, gate_ptr,
                     static_cast<__nv_bfloat16*>(out.data), lse_out_ptr, D, Hq, T, peers,
                     static_cast<std::int64_t>(layout.peer_stride_bytes),
                     static_cast<std::int64_t>(layout.peer_stride_bytes), exec);
}

} // namespace ninfer::ops
