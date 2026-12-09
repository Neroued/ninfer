#include "ninfer/core/device.h"
#include "ninfer/ops/attention/dense.h"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/math.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

// One warp (32 lanes) per (q_head, token) pair.
// 8 warps (256 threads) per CTA along token/head rows for high SM occupancy across small and large T.
__global__ void attention_lse_merge_kernel(const __nv_bfloat16* __restrict__ partial_outs,
                                           const float* __restrict__ partial_lses,
                                           const __nv_bfloat16* __restrict__ output_gate,
                                           __nv_bfloat16* __restrict__ out,
                                           float* __restrict__ lse_out, std::int32_t head_dim,
                                           std::int32_t query_heads, std::int32_t tokens,
                                           std::int32_t ranks) {
    const std::int64_t total_rows = static_cast<std::int64_t>(query_heads) * tokens;
    const std::int64_t row =
        static_cast<std::int64_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= total_rows) { return; }

    const int lane                = static_cast<int>(threadIdx.x & 31U);
    const std::int64_t rank_o_el  = total_rows * head_dim;
    const std::int64_t rank_l_el  = total_rows;
    const float* lse_base         = partial_lses + row;
    const __nv_bfloat16* out_base = partial_outs + row * head_dim;
    __nv_bfloat16* dst            = out + row * head_dim;
    const __nv_bfloat16* gptr     = output_gate != nullptr ? (output_gate + row * head_dim) : nullptr;

    // 1. Find global max LSE across all ranks (skipping non-finite / -inf empty ranks).
    float local_max = -INFINITY;
    for (std::int32_t r = lane; r < ranks; r += 32) {
        const float v = lse_base[static_cast<std::int64_t>(r) * rank_l_el];
        if (isfinite(v) && v > local_max) { local_max = v; }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffU, local_max, off));
    }
    const float m_global = local_max;

    // All ranks empty (e.g., inert tail column or zero attended keys).
    if (!isfinite(m_global)) {
        if (head_dim == 256) {
            common::store_vec(dst + lane * 8, make_uint4(0U, 0U, 0U, 0U));
        } else if (head_dim == 128) {
            *reinterpret_cast<uint2*>(dst + lane * 4) = make_uint2(0U, 0U);
        } else if (head_dim == 64) {
            *reinterpret_cast<std::uint32_t*>(dst + lane * 2) = 0U;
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
            const float v = lse_base[static_cast<std::int64_t>(lane) * rank_l_el];
            w_lane        = isfinite(v) ? __expf(v - m_global) : 0.0F;
            local_sum     = w_lane;
        }
    } else {
        for (std::int32_t r = lane; r < ranks; r += 32) {
            const float v = lse_base[static_cast<std::int64_t>(r) * rank_l_el];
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
        const float v = lse_base[static_cast<std::int64_t>(r) * rank_l_el];
        return isfinite(v) ? __expf(v - m_global) : 0.0F;
    };

    if (head_dim == 256) {
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (std::int32_t r = 0; r < ranks; ++r) {
            const float wr = rank_weight(r);
            if (wr == 0.0F) { continue; }
            const uint4 raw = common::load_vec<uint4>(
                out_base + static_cast<std::int64_t>(r) * rank_o_el + lane * 8);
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
    } else if (head_dim == 128) {
        float acc[4] = {0, 0, 0, 0};
        for (std::int32_t r = 0; r < ranks; ++r) {
            const float wr = rank_weight(r);
            if (wr == 0.0F) { continue; }
            const uint2 raw = *reinterpret_cast<const uint2*>(
                out_base + static_cast<std::int64_t>(r) * rank_o_el + lane * 4);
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
    } else if (head_dim == 64) {
        float acc0 = 0.0F;
        float acc1 = 0.0F;
        for (std::int32_t r = 0; r < ranks; ++r) {
            const float wr = rank_weight(r);
            if (wr == 0.0F) { continue; }
            const std::uint32_t raw = *reinterpret_cast<const std::uint32_t*>(
                out_base + static_cast<std::int64_t>(r) * rank_o_el + lane * 2);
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
    } else {
        for (std::int32_t d = lane; d < head_dim; d += 32) {
            float acc = 0.0F;
            for (std::int32_t r = 0; r < ranks; ++r) {
                const float wr = rank_weight(r);
                if (wr == 0.0F) { continue; }
                acc = __fmaf_rn(__bfloat162float(
                                    out_base[static_cast<std::int64_t>(r) * rank_o_el + d]),
                                wr, acc);
            }
            float val = acc * inv_l;
            if (gptr != nullptr) { val *= common::sigmoid(__bfloat162float(gptr[d])); }
            dst[d] = __float2bfloat16_rn(val);
        }
    }

    if (lse_out != nullptr && lane == 0) {
        lse_out[row] = m_global + logf(l_global);
    }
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

    constexpr int kWarpsPerBlock  = 8;
    const std::int64_t total_rows = static_cast<std::int64_t>(Hq) * T;
    const unsigned grid_x =
        static_cast<unsigned>((total_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    attention_lse_merge_kernel<<<grid_x, kWarpsPerBlock * 32, 0, exec.stream()>>>(
        static_cast<const __nv_bfloat16*>(partial_outs.data),
        static_cast<const float*>(partial_lses.data), gate_ptr,
        static_cast<__nv_bfloat16*>(out.data), lse_out_ptr, D, Hq, T, R);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
