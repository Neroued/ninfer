#include "ninfer/ops/residual/dynamic_grouped_conv.h"

#include "cuda_bridge.h"
#include "pdl.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

template <bool PdlDependent, bool HasResidual, bool Group16>
__global__ __launch_bounds__(256) void dynamic_grouped_conv_vec8_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ base_side, const __nv_bfloat16* delta,
    const __nv_bfloat16* residual, const std::int32_t* __restrict__ valid_columns,
    __nv_bfloat16* out, std::int32_t H, std::int32_t W, std::int32_t B, std::int32_t G,
    std::int32_t group_size, std::int32_t delta_stride, std::int32_t delta_side_off) {
    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    if (col >= W * B) { return; }
    const std::int32_t b        = col / W;
    const std::int32_t i        = col - b * W;
    const std::int32_t vecs     = H >> 3;
    const std::int32_t tid      = static_cast<std::int32_t>(threadIdx.x);
    const __nv_bfloat16* b0_ptr = base_side;
    const __nv_bfloat16* b1_ptr = base_side + H;

    // Stripe a column across CTAs so even short drafts can use multiple SMs.
    const int first  = blockIdx.y * blockDim.x + tid;
    const int stride = blockDim.x * gridDim.y;
    // Prefetch first iteration of static base_side weights BEFORE PDL wait!
    uint4 b0_pref{};
    uint4 b1_pref{};
    if (first < vecs) {
        b0_pref = reinterpret_cast<const uint4*>(b0_ptr)[first];
        if (i > 0) { b1_pref = reinterpret_cast<const uint4*>(b1_ptr)[first]; }
    }
    if constexpr (PdlDependent) { pdl::wait_for_dependencies(); }

    const std::int64_t col_off = static_cast<std::int64_t>(col) * H;
    if (valid_columns != nullptr && i >= valid_columns[b]) {
        const uint4 zero4 = make_uint4(0U, 0U, 0U, 0U);
        for (std::int32_t v = first; v < vecs; v += stride) {
            if constexpr (HasResidual) {
                reinterpret_cast<uint4*>(out + col_off)[v] =
                    reinterpret_cast<const uint4*>(residual + col_off)[v];
            } else {
                reinterpret_cast<uint4*>(out + col_off)[v] = zero4;
            }
        }
        return;
    }

    const __nv_bfloat16* x_cur  = x + col_off;
    const __nv_bfloat16* x_prev = (i > 0) ? (x + static_cast<std::int64_t>(col - 1) * H) : nullptr;
    const __nv_bfloat16* d_col  = delta + static_cast<std::int64_t>(col) * delta_stride + delta_side_off;
    const __nv_bfloat16* d0_ptr = d_col;
    const __nv_bfloat16* d1_ptr = d_col + G;

    for (std::int32_t v = first; v < vecs; v += stride) {
        const std::int32_t h0 = v << 3;
        const uint4 xv        = reinterpret_cast<const uint4*>(x_cur)[v];
        const uint4 b0v       = (v == first) ? b0_pref : reinterpret_cast<const uint4*>(b0_ptr)[v];
        uint4 xpv{};
        uint4 b1v{};
        if (i > 0) {
            xpv = reinterpret_cast<const uint4*>(x_prev)[v];
            b1v = (v == first) ? b1_pref : reinterpret_cast<const uint4*>(b1_ptr)[v];
        }
        uint4 resv{};
        if constexpr (HasResidual) { resv = reinterpret_cast<const uint4*>(residual + col_off)[v]; }

        const auto* xb  = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const auto* b0b = reinterpret_cast<const __nv_bfloat16*>(&b0v);
        const auto* xpb = reinterpret_cast<const __nv_bfloat16*>(&xpv);
        const auto* b1b = reinterpret_cast<const __nv_bfloat16*>(&b1v);
        const auto* rb  = reinterpret_cast<const __nv_bfloat16*>(&resv);

        uint4 outv;
        auto* ob = reinterpret_cast<__nv_bfloat16*>(&outv);

        // Fast path when all 8 channels belong to the same group (standard group_size=16, H%16==0).
        if (Group16 || (group_size & 7) == 0) {
            const std::int32_t g = Group16 ? v / 2 : h0 / group_size;
            const float d0       = __bfloat162float(d0_ptr[g]);
            const float d1       = (i > 0) ? __bfloat162float(d1_ptr[g]) : 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float acc = (__bfloat162float(b0b[j]) + d0) * __bfloat162float(xb[j]);
                if (i > 0) {
                    acc = fmaf(__bfloat162float(b1b[j]) + d1, __bfloat162float(xpb[j]), acc);
                }
                if constexpr (HasResidual) { acc += __bfloat162float(rb[j]); }
                ob[j] = __float2bfloat16_rn(acc);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const std::int32_t g = (h0 + j) / group_size;
                const float d0       = __bfloat162float(d0_ptr[g]);
                float acc            = (__bfloat162float(b0b[j]) + d0) * __bfloat162float(xb[j]);
                if (i > 0) {
                    const float d1 = __bfloat162float(d1_ptr[g]);
                    acc = fmaf(__bfloat162float(b1b[j]) + d1, __bfloat162float(xpb[j]), acc);
                }
                if constexpr (HasResidual) { acc += __bfloat162float(rb[j]); }
                ob[j] = __float2bfloat16_rn(acc);
            }
        }
        reinterpret_cast<uint4*>(out + col_off)[v] = outv;
    }
}

template <bool PdlDependent, bool HasResidual>
__global__ __launch_bounds__(256) void dynamic_grouped_conv_scalar_kernel(
    const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ base_side,
    const __nv_bfloat16* delta, const __nv_bfloat16* residual,
    const std::int32_t* __restrict__ valid_columns, __nv_bfloat16* out,
    std::int32_t H, std::int32_t W, std::int32_t B, std::int32_t G, std::int32_t group_size,
    std::int32_t delta_stride, std::int32_t delta_side_off) {
    if constexpr (PdlDependent) { pdl::wait_for_dependencies(); }

    const std::int32_t col = static_cast<std::int32_t>(blockIdx.x);
    if (col >= W * B) { return; }
    const std::int32_t b = col / W;
    const std::int32_t i = col - b * W;

    const std::int64_t col_off = static_cast<std::int64_t>(col) * H;
    if (valid_columns != nullptr && i >= valid_columns[b]) {
        for (std::int32_t h = static_cast<std::int32_t>(threadIdx.x); h < H; h += 256) {
            out[col_off + h] = HasResidual ? residual[col_off + h] : __float2bfloat16_rn(0.0F);
        }
        return;
    }

    const __nv_bfloat16* x_cur  = x + col_off;
    const __nv_bfloat16* x_prev = (i > 0) ? (x + static_cast<std::int64_t>(col - 1) * H) : nullptr;
    const __nv_bfloat16* b0_ptr = base_side;
    const __nv_bfloat16* b1_ptr = base_side + H;
    const __nv_bfloat16* d_col  = delta + static_cast<std::int64_t>(col) * delta_stride + delta_side_off;
    const __nv_bfloat16* d0_ptr = d_col;
    const __nv_bfloat16* d1_ptr = d_col + G;

    for (std::int32_t h = static_cast<std::int32_t>(threadIdx.x); h < H; h += 256) {
        const std::int32_t g = h / group_size;
        float acc = (__bfloat162float(b0_ptr[h]) + __bfloat162float(d0_ptr[g])) *
                    __bfloat162float(x_cur[h]);
        if (i > 0) {
            acc = fmaf(__bfloat162float(b1_ptr[h]) + __bfloat162float(d1_ptr[g]),
                       __bfloat162float(x_prev[h]), acc);
        }
        if constexpr (HasResidual) { acc += __bfloat162float(residual[col_off + h]); }
        out[col_off + h] = __float2bfloat16_rn(acc);
    }
}

} // namespace

void dynamic_grouped_conv(const Tensor& x, const Tensor& base_kernel, const Tensor& delta,
                          Tensor& out, const ExecutionView& exec, DynamicGroupedConvOptions opts) {
    if (!exec.valid()) { throw std::invalid_argument("dynamic_grouped_conv: invalid ExecutionView"); }
    if (x.dtype != DType::BF16 || base_kernel.dtype != DType::BF16 || delta.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || !x.is_contiguous() || !base_kernel.is_contiguous() ||
        !delta.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("dynamic_grouped_conv: x, base_kernel, delta, out must be contiguous BF16");
    }
    if (opts.group_size <= 0 || (opts.side != 0 && opts.side != 1)) {
        throw std::invalid_argument("dynamic_grouped_conv: invalid group_size or side");
    }

    const std::int32_t H = x.ne[0];
    const std::int32_t W = x.ne[1];
    const std::int32_t B = x.ne[2];
    if (H <= 0 || W <= 0 || B <= 0 || x.ne[3] != 1 || (H % opts.group_size) != 0) {
        throw std::invalid_argument("dynamic_grouped_conv: invalid x shape [H, W, B]");
    }
    if (out.ne[0] != H || out.ne[1] != W || out.ne[2] != B || out.ne[3] != 1) {
        throw std::invalid_argument("dynamic_grouped_conv: out shape mismatch");
    }
    if (out.data == x.data) {
        throw std::invalid_argument("dynamic_grouped_conv: out must be disjoint from x");
    }

    const std::int32_t G = H / opts.group_size;
    // base_kernel: [H, 2, 2] (both sides) or [H, 2, 1] (single side already sliced).
    const bool base_both = (base_kernel.ne[0] == H && base_kernel.ne[1] == 2 && base_kernel.ne[2] == 2);
    const bool base_one  = (base_kernel.ne[0] == H && base_kernel.ne[1] == 2 && base_kernel.ne[2] == 1);
    if (!base_both && !base_one) {
        throw std::invalid_argument("dynamic_grouped_conv: base_kernel must be [H, 2, 2] or [H, 2]");
    }
    const auto* base_side = static_cast<const __nv_bfloat16*>(base_kernel.data) +
                            (base_both ? static_cast<std::int64_t>(opts.side) * 2 * H : 0LL);

    // delta: combined [4*G, W*B] (or [4*G, W, B]) OR pre-sliced [2*G, W*B] (or [G, 2, W, B]).
    const std::int64_t total_cols = static_cast<std::int64_t>(W) * B;
    std::int32_t delta_stride     = 0;
    std::int32_t delta_side_off   = 0;
    if (delta.ne[0] == 4 * G && static_cast<std::int64_t>(delta.ne[1]) * delta.ne[2] == total_cols) {
        delta_stride   = 4 * G;
        delta_side_off = opts.side * 2 * G;
    } else if (delta.ne[0] == 2 * G &&
               static_cast<std::int64_t>(delta.ne[1]) * delta.ne[2] == total_cols) {
        delta_stride   = 2 * G;
        delta_side_off = 0;
    } else if (delta.ne[0] == G && delta.ne[1] == 2 &&
               static_cast<std::int64_t>(delta.ne[2]) * delta.ne[3] == total_cols) {
        delta_stride   = 2 * G;
        delta_side_off = 0;
    } else {
        throw std::invalid_argument("dynamic_grouped_conv: invalid delta shape");
    }

    const __nv_bfloat16* res_ptr = nullptr;
    if (opts.residual != nullptr) {
        if (opts.residual->dtype != DType::BF16 || !opts.residual->is_contiguous() ||
            opts.residual->ne[0] != H || opts.residual->ne[1] != W || opts.residual->ne[2] != B) {
            throw std::invalid_argument("dynamic_grouped_conv: residual shape/dtype mismatch");
        }
        res_ptr = static_cast<const __nv_bfloat16*>(opts.residual->data);
    }

    const std::int32_t* val_ptr = nullptr;
    if (opts.valid_columns != nullptr && opts.valid_columns->data != nullptr) {
        if (opts.valid_columns->dtype != DType::I32 || !opts.valid_columns->is_contiguous() ||
            opts.valid_columns->ne[0] != B) {
            throw std::invalid_argument("dynamic_grouped_conv: valid_columns must be I32 [B]");
        }
        val_ptr = static_cast<const std::int32_t*>(opts.valid_columns->data);
    }

    const bool aligned16 = ((H & 7) == 0) &&
                           (((reinterpret_cast<std::uintptr_t>(x.data) |
                              reinterpret_cast<std::uintptr_t>(base_side) |
                              reinterpret_cast<std::uintptr_t>(out.data) |
                              (res_ptr ? reinterpret_cast<std::uintptr_t>(res_ptr) : 0U)) &
                             15U) == 0U);

    const unsigned grid = static_cast<unsigned>(total_cols);
    auto launch_one = [&]<bool Pdl, bool HasRes>() {
        if (aligned16) {
            const unsigned threads = grid <= 16 ? 64U : 128U;
            const dim3 stripes(grid, std::min(65535U, (unsigned(H / 8) + threads - 1) / threads));
            auto submit = [&]<bool Group16>() {
                constexpr auto kernel = dynamic_grouped_conv_vec8_kernel<Pdl, HasRes, Group16>;
                if constexpr (Pdl) {
                    CUDA_CHECK(pdl::launch_dependent(
                        {stripes, dim3(threads), 0, cuda_stream_of(exec)}, kernel,
                        static_cast<const __nv_bfloat16*>(x.data), base_side,
                        static_cast<const __nv_bfloat16*>(delta.data), res_ptr, val_ptr,
                        static_cast<__nv_bfloat16*>(out.data), H, W, B, G, opts.group_size,
                        delta_stride, delta_side_off));
                } else {
                    kernel<<<stripes, threads, 0, cuda_stream_of(exec)>>>(
                        static_cast<const __nv_bfloat16*>(x.data), base_side,
                        static_cast<const __nv_bfloat16*>(delta.data), res_ptr, val_ptr,
                        static_cast<__nv_bfloat16*>(out.data), H, W, B, G, opts.group_size,
                        delta_stride, delta_side_off);
                    CUDA_CHECK(cudaGetLastError());
                }
            };
            if (opts.group_size == 16) {
                submit.template operator()<true>();
            } else {
                submit.template operator()<false>();
            }
        } else {
            if constexpr (Pdl) {
                CUDA_CHECK(pdl::launch_dependent(
                    {dim3(grid), dim3(256U), 0, cuda_stream_of(exec)},
                    dynamic_grouped_conv_scalar_kernel<true, HasRes>,
                    static_cast<const __nv_bfloat16*>(x.data), base_side,
                    static_cast<const __nv_bfloat16*>(delta.data), res_ptr, val_ptr,
                    static_cast<__nv_bfloat16*>(out.data), H, W, B, G, opts.group_size,
                    delta_stride, delta_side_off));
            } else {
                dynamic_grouped_conv_scalar_kernel<false, HasRes><<<grid, 256U, 0, cuda_stream_of(exec)>>>(
                    static_cast<const __nv_bfloat16*>(x.data), base_side,
                    static_cast<const __nv_bfloat16*>(delta.data), res_ptr, val_ptr,
                    static_cast<__nv_bfloat16*>(out.data), H, W, B, G, opts.group_size,
                    delta_stride, delta_side_off);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    };

    if (opts.pdl_dependent) {
        if (res_ptr != nullptr) launch_one.template operator()<true, true>();
        else launch_one.template operator()<true, false>();
    } else {
        if (res_ptr != nullptr) launch_one.template operator()<false, true>();
        else launch_one.template operator()<false, false>();
    }
}

} // namespace ninfer::ops
