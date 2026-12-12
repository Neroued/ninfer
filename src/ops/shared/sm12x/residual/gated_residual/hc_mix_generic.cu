#include "shared/sm12x/residual/gated_residual/hc_common.cuh"
#include "shared/sm12x/residual/gated_residual/launch.h"

#include "cuda_bridge.h"
#include "ninfer/ops/linear/linear.h"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

namespace ninfer::ops::sm12x::residual::hc {
namespace {

__global__ __launch_bounds__(256) void hc_silu_quarter_inplace_kernel(
    __nv_bfloat16* __restrict__ u, std::int64_t total) {
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        u[idx] = __float2bfloat16_rn(common::silu(__bfloat162float(u[idx]) * 0.25F));
    }
}

__global__ __launch_bounds__(256) void hc_stream_mix_epilogue_kernel(
    const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ g_raw,
    __nv_bfloat16* __restrict__ x_out, int H, int M) {
    const std::int64_t total = static_cast<std::int64_t>(M) * H;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const std::int64_t m = idx / H;
        const int d          = static_cast<int>(idx % H);
        float acc            = 0.0F;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const std::int64_t off = (m * kStreams + s) * H + d;
            const float zv         = __bfloat162float(z[off]);
            const float gv         = common::sigmoid(__bfloat162float(g_raw[off]));
            acc                    = fmaf(zv, gv, acc);
        }
        x_out[idx] = __float2bfloat16_rn(acc * 0.25F);
    }
}

__global__ __launch_bounds__(256) void hc_inject_activate_kernel(
    const __nv_bfloat16* __restrict__ raw, float* __restrict__ out, std::int64_t total) {
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        out[idx] = 2.0F * common::sigmoid(__bfloat162float(raw[idx]) * 0.25F);
    }
}

std::size_t generic_workspace_bytes(bool combine, const common::HcMixWeightView& weights, std::int32_t H,
                                    std::int32_t min_m, std::int32_t max_m, HcMixOptions opts) {
    if (max_m <= 0) { return 0; }
    const std::int32_t R = weights.down.shape[0];
    const std::int32_t D = H * kStreams;
    const auto ws_of = [&](const Weight& w) {
        return linear_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, opts.policy, min_m, max_m);
    };
    const std::size_t ws_down = ws_of(weights.down);
    const std::size_t ws_up   = ws_of(weights.up);
    const std::size_t ws_inj  = weights.inject ? ws_of(*weights.inject) : 0;
    const std::size_t lin_ws = std::max({ws_down, ws_up, ws_inj});

    std::size_t persistent =
        common::align_up<256U>(static_cast<std::size_t>(R) * max_m * 2U) +
        common::align_up<256U>(static_cast<std::size_t>(D) * max_m * 2U) +
        (weights.inject ? common::align_up<256U>(static_cast<std::size_t>(kStreams) * max_m * 2U) : 0);
    if (combine) {
        persistent += common::align_up<256U>(static_cast<std::size_t>(D) * max_m * 2U);
    }
    return persistent + common::align_up<256U>(lin_ws);
}

void run_generic(bool combine, const Tensor& input_or_res, const Tensor* block_output,
                 const Tensor* injection, const Tensor* next_norm_weight, float epsilon,
                 const common::HcMixWeightView& weights, WorkspaceArena& workspace, Tensor* updated_residual,
                 Tensor& x_out, float* next_injection_out,
                 const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                 const common::ChipHardwareProfile& hw, const ExecutionView& exec) {
    const int H          = v.hidden_size;
    const int D          = H * kStreams;
    const int R          = v.bottleneck;
    const int M          = v.tokens;
    const auto stream    = cuda_stream_of(exec);
    auto scope           = workspace.scope();

    Tensor norm_owned{};
    const Tensor* z_3d = &input_or_res;
    if (combine) {
        norm_owned = workspace.alloc_tensor(DType::BF16, {H, kStreams, M});
        const common::ValidatedHcGeometry gv{H, M};
        launch_hc_combine_norm(input_or_res, *block_output, injection, *next_norm_weight, epsilon,
                               *updated_residual, norm_owned, gv, hw, stream);
        z_3d = &norm_owned;
    }
    const Tensor z_2d(MemorySpan{static_cast<std::byte*>(z_3d->data), z_3d->bytes(),
                                 z_3d->memory_kind, z_3d->device_id},
                      DType::BF16, {D, M});

    Tensor u_buf   = workspace.alloc_tensor(DType::BF16, {R, M});
    Tensor g_buf   = workspace.alloc_tensor(DType::BF16, {D, M});
    Tensor inj_buf{};
    if (weights.inject) { inj_buf = workspace.alloc_tensor(DType::BF16, {kStreams, M}); }

    linear(z_2d, weights.down, u_buf, opts.policy, workspace, exec);

    {
        const std::int64_t total = static_cast<std::int64_t>(R) * M;
        const int blocks         = static_cast<int>(
            std::min<std::int64_t>((total + 255) / 256, static_cast<std::int64_t>(hw.sm_count) * 16));
        hc_silu_quarter_inplace_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<__nv_bfloat16*>(u_buf.data), total);
        CUDA_CHECK(cudaGetLastError());
    }

    linear(u_buf, weights.up, g_buf, opts.policy, workspace, exec);
    if (weights.inject) { linear(z_2d, *weights.inject, inj_buf, opts.policy, workspace, exec); }

    {
        const std::int64_t total = static_cast<std::int64_t>(M) * H;
        const int blocks         = static_cast<int>(
            std::min<std::int64_t>((total + 255) / 256, static_cast<std::int64_t>(hw.sm_count) * 16));
        hc_stream_mix_epilogue_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(z_2d.data),
            static_cast<const __nv_bfloat16*>(g_buf.data),
            static_cast<__nv_bfloat16*>(x_out.data), H, M);
        CUDA_CHECK(cudaGetLastError());
    }
    if (weights.inject) {
        const std::int64_t total = static_cast<std::int64_t>(M) * kStreams;
        const int blocks         = static_cast<int>((total + 255) / 256);
        hc_inject_activate_kernel<<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(inj_buf.data),
            next_injection_out, total);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace

std::size_t hc_mix_workspace_bytes(const common::HcMixWeightView& weights, std::int32_t hidden_size,
                                   std::int32_t min_tokens, std::int32_t max_tokens,
                                   HcMixOptions opts, const common::ChipHardwareProfile& hw) {
    common::validate_hc_weight_shapes(weights, hidden_size, "HC workspace");
    const std::int32_t R = weights.down.shape[0];
    if (is_fp8_fast_hc(weights, hidden_size, R)) {
        return hc_fp8_workspace_bytes(false, weights.inject != nullptr, hidden_size, R, min_tokens, max_tokens, opts, hw);
    }
    if (is_bf16_fast_hc(weights, hidden_size, R)) {
        return hc_bf16_workspace_bytes(false, weights.inject != nullptr, hidden_size, R, min_tokens, max_tokens, opts, hw);
    }
    return generic_workspace_bytes(false, weights, hidden_size, min_tokens, max_tokens, opts);
}

void launch_hc_mix(const Tensor& normalized, const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                   Tensor& x_out, float* injection_out, const common::ValidatedHcMixOperands& v,
                   HcMixOptions opts, const common::ChipHardwareProfile& hw,
                   const ExecutionView& exec) {
    if (is_fp8_fast_hc(weights, v.hidden_size, v.bottleneck)) {
        launch_hc_fp8(false, normalized, nullptr, nullptr, nullptr, 0.0F, weights, workspace,
                      nullptr, x_out, injection_out, v, opts, hw, cuda_stream_of(exec));
        return;
    }
    if (is_bf16_fast_hc(weights, v.hidden_size, v.bottleneck)) {
        launch_hc_bf16(false, normalized, nullptr, nullptr, nullptr, 0.0F, weights, workspace,
                       nullptr, x_out, injection_out, v, opts, hw, cuda_stream_of(exec));
        return;
    }
    run_generic(false, normalized, nullptr, nullptr, nullptr, 0.0F, weights, workspace, nullptr,
                x_out, injection_out, v, opts, hw, exec);
}

std::size_t hc_combine_mix_workspace_bytes(const common::HcMixWeightView& weights, std::int32_t hidden_size,
                                           std::int32_t min_tokens, std::int32_t max_tokens,
                                           HcMixOptions opts,
                                           const common::ChipHardwareProfile& hw) {
    common::validate_hc_weight_shapes(weights, hidden_size, "HC workspace");
    const std::int32_t R = weights.down.shape[0];
    if (is_fp8_fast_hc(weights, hidden_size, R)) {
        return hc_fp8_workspace_bytes(true, weights.inject != nullptr, hidden_size, R, min_tokens, max_tokens, opts, hw);
    }
    if (is_bf16_fast_hc(weights, hidden_size, R)) {
        return hc_bf16_workspace_bytes(true, weights.inject != nullptr, hidden_size, R, min_tokens, max_tokens, opts, hw);
    }
    return generic_workspace_bytes(true, weights, hidden_size, min_tokens, max_tokens, opts);
}

void launch_hc_combine_mix(const Tensor& residual, const Tensor& block_output,
                           const Tensor& injection, const Tensor& next_norm_weight, float epsilon,
                           const common::HcMixWeightView& weights, WorkspaceArena& workspace,
                           Tensor& updated_residual, Tensor& x_out, float* next_injection_out,
                           const common::ValidatedHcMixOperands& v, HcMixOptions opts,
                           const common::ChipHardwareProfile& hw, const ExecutionView& exec) {
    if (is_fp8_fast_hc(weights, v.hidden_size, v.bottleneck)) {
        launch_hc_fp8(true, residual, &block_output, &injection, &next_norm_weight, epsilon,
                      weights, workspace, &updated_residual, x_out, next_injection_out, v, opts, hw,
                      cuda_stream_of(exec));
        return;
    }
    if (is_bf16_fast_hc(weights, v.hidden_size, v.bottleneck)) {
        launch_hc_bf16(true, residual, &block_output, &injection, &next_norm_weight, epsilon,
                       weights, workspace, &updated_residual, x_out, next_injection_out, v, opts,
                       hw, cuda_stream_of(exec));
        return;
    }
    run_generic(true, residual, &block_output, &injection, &next_norm_weight, epsilon, weights,
                workspace, &updated_residual, x_out, next_injection_out, v, opts, hw, exec);
}

} // namespace ninfer::ops::sm12x::residual::hc
