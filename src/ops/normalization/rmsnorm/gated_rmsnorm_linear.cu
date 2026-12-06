#include "ninfer/ops/gated_rmsnorm_linear.h"
#include "ninfer/ops/rmsnorm.h"
#include "core/layout.h"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/host/operands.h"
#include "ops/linear/projection/fp8/fp8_dispatch.h"
#include "ops/normalization/rmsnorm/kernel/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {
using namespace detail::rmsnorm;

__device__ float token_max(float value, float* maxima) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = common::warp_max(value);
    if (lane == 0) maxima[warp] = value;
    __syncthreads();
    return common::warp_max(lane < 8 ? maxima[lane] : 0.F);
}

template <Epilogue Gate, bool Rescale, int MaxPerWarp>
__device__ float gated_values_cached(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                     const __nv_bfloat16* gate, int heads, float eps,
                                     float (&values)[MaxPerWarp][4]) {
    constexpr int warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto base = std::int64_t(blockIdx.x) * heads * 128;
    const auto gain = common::load_vec<uint2>(weight + lane * 4);
    const auto* w   = reinterpret_cast<const __nv_bfloat16*>(&gain);
    float maximum   = 0.F;
#pragma unroll
    for (int slot = 0; slot < MaxPerWarp; ++slot) {
        const int head = slot * warps + warp;
        if (head >= heads) break;
        const int feature = head * 128 + lane * 4;
        const auto xp     = common::load_vec<uint2>(x + base + feature);
        const auto zp     = common::load_vec<uint2>(gate + base + feature);
        const auto* xv    = reinterpret_cast<const __nv_bfloat16*>(&xp);
        const auto* zv    = reinterpret_cast<const __nv_bfloat16*>(&zp);
        float sum         = 0.F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = __bfloat162float(xv[i]);
            sum           = fmaf(a, a, sum);
        }
        const float inverse = rsqrtf(common::warp_sum(sum) * (1.F / 128.F) + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float input = __bfloat162float(xv[i]), z = __bfloat162float(zv[i]);
            const float weight_value = __bfloat162float(w[i]);
            float value;
            if constexpr (Rescale) {
                const float gated = apply_epilogue<Gate>(input, inverse, 1.F, z);
                value = static_cast<float>(static_cast<double>(gated) * weight_value * 0x1p64);
            } else {
                value = apply_epilogue<Gate>(input, inverse, weight_value, z);
            }
            values[slot][i] = value;
            maximum         = fmaxf(maximum, fabsf(value));
        }
    }
    return maximum;
}

template <Epilogue Gate, int MaxPerWarp>
__global__ void gated_fp8_cached_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                        const __nv_bfloat16* gate, int heads, float eps,
                                        unsigned char* codes, float* scales) {
    constexpr int warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto base = std::int64_t(blockIdx.x) * heads * 128;
    __shared__ float maxima[warps];
    float values[MaxPerWarp][4];
    const float maximum =
        token_max(gated_values_cached<Gate, false, MaxPerWarp>(x, weight, gate, heads, eps, values),
                  maxima);
    float scale = maximum / 448.F;
    float inv   = scale > 0.F ? 1.F / scale : 0.F;
    if (isinf(inv)) {
        __syncthreads();
        const float lifted = token_max(
            gated_values_cached<Gate, true, MaxPerWarp>(x, weight, gate, heads, eps, values),
            maxima);
        scale = (lifted / 448.F) * 0x1p-64F;
        inv   = scale > 0.F ? 1.F / (scale * 0x1p64F) : 0.F;
    }
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
#pragma unroll
    for (int slot = 0; slot < MaxPerWarp; ++slot) {
        const int head = slot * warps + warp;
        if (head >= heads) break;
        const auto* v     = values[slot];
        const unsigned lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv),
                                                     __NV_SATFINITE, __NV_E4M3);
        const unsigned hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv),
                                                     __NV_SATFINITE, __NV_E4M3);
        common::store_vec(codes + base + head * 128 + lane * 4, lo | (hi << 16));
    }
}

template <Epilogue Gate, bool Rescale>
__device__ float gated_scan_max(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                const __nv_bfloat16* gate, int heads, float eps) {
    constexpr int warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto base = std::int64_t(blockIdx.x) * heads * 128;
    const auto gain = common::load_vec<uint2>(weight + lane * 4);
    const auto* w   = reinterpret_cast<const __nv_bfloat16*>(&gain);
    float maximum   = 0.F;
    for (int head = warp; head < heads; head += warps) {
        const int feature = head * 128 + lane * 4;
        const auto xp     = common::load_vec<uint2>(x + base + feature);
        const auto zp     = common::load_vec<uint2>(gate + base + feature);
        const auto* xv    = reinterpret_cast<const __nv_bfloat16*>(&xp);
        const auto* zv    = reinterpret_cast<const __nv_bfloat16*>(&zp);
        float sum         = 0.F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = __bfloat162float(xv[i]);
            sum           = fmaf(a, a, sum);
        }
        const float inverse = rsqrtf(common::warp_sum(sum) * (1.F / 128.F) + eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float input = __bfloat162float(xv[i]), z = __bfloat162float(zv[i]);
            const float weight_value = __bfloat162float(w[i]);
            float value;
            if constexpr (Rescale) {
                const float gated = apply_epilogue<Gate>(input, inverse, 1.F, z);
                value = static_cast<float>(static_cast<double>(gated) * weight_value * 0x1p64);
            } else {
                value = apply_epilogue<Gate>(input, inverse, weight_value, z);
            }
            maximum = fmaxf(maximum, fabsf(value));
        }
    }
    return maximum;
}

template <Epilogue Gate>
__global__ void gated_fp8_general_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                         const __nv_bfloat16* gate, int heads, float eps,
                                         unsigned char* codes, float* scales) {
    constexpr int warps = 8;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const auto base = std::int64_t(blockIdx.x) * heads * 128;
    __shared__ float maxima[warps];
    const float maximum = token_max(gated_scan_max<Gate, false>(x, weight, gate, heads, eps), maxima);
    float scale         = maximum / 448.F;
    float inv           = scale > 0.F ? 1.F / scale : 0.F;
    bool rescaled       = false;
    if (isinf(inv)) {
        __syncthreads();
        const float lifted =
            token_max(gated_scan_max<Gate, true>(x, weight, gate, heads, eps), maxima);
        scale    = (lifted / 448.F) * 0x1p-64F;
        inv      = scale > 0.F ? 1.F / (scale * 0x1p64F) : 0.F;
        rescaled = true;
    }
    if (threadIdx.x == 0) scales[blockIdx.x] = scale;
    const auto gain = common::load_vec<uint2>(weight + lane * 4);
    const auto* w   = reinterpret_cast<const __nv_bfloat16*>(&gain);
    for (int head = warp; head < heads; head += warps) {
        const int feature = head * 128 + lane * 4;
        const auto xp     = common::load_vec<uint2>(x + base + feature);
        const auto zp     = common::load_vec<uint2>(gate + base + feature);
        const auto* xv    = reinterpret_cast<const __nv_bfloat16*>(&xp);
        const auto* zv    = reinterpret_cast<const __nv_bfloat16*>(&zp);
        float sum         = 0.F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = __bfloat162float(xv[i]);
            sum           = fmaf(a, a, sum);
        }
        const float inverse = rsqrtf(common::warp_sum(sum) * (1.F / 128.F) + eps);
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float input = __bfloat162float(xv[i]), z = __bfloat162float(zv[i]);
            const float weight_value = __bfloat162float(w[i]);
            if (rescaled) {
                const float gated = apply_epilogue<Gate>(input, inverse, 1.F, z);
                v[i] = static_cast<float>(static_cast<double>(gated) * weight_value * 0x1p64);
            } else {
                v[i] = apply_epilogue<Gate>(input, inverse, weight_value, z);
            }
        }
        const unsigned lo = __nv_cvt_float2_to_fp8x2(make_float2(v[0] * inv, v[1] * inv),
                                                     __NV_SATFINITE, __NV_E4M3);
        const unsigned hi = __nv_cvt_float2_to_fp8x2(make_float2(v[2] * inv, v[3] * inv),
                                                     __NV_SATFINITE, __NV_E4M3);
        common::store_vec(codes + base + head * 128 + lane * 4, lo | (hi << 16));
    }
}

template <Epilogue Gate>
void launch_gated_fp8(const Tensor& x, const Tensor& norm_weight, const Tensor& gate, float eps,
                      detail::Fp8A8Workspace scratch, cudaStream_t stream) {
    const int heads = x.ne[1], m = x.ne[2];
    const auto* xp = static_cast<const __nv_bfloat16*>(x.data);
    const auto* wp = static_cast<const __nv_bfloat16*>(norm_weight.data);
    const auto* gp = static_cast<const __nv_bfloat16*>(gate.data);
    if (heads <= 32) {
        gated_fp8_cached_kernel<Gate, 4>
            <<<m, 256, 0, stream>>>(xp, wp, gp, heads, eps, scratch.codes, scratch.scales);
    } else if (heads <= 48) {
        gated_fp8_cached_kernel<Gate, 6>
            <<<m, 256, 0, stream>>>(xp, wp, gp, heads, eps, scratch.codes, scratch.scales);
    } else if (heads <= 64) {
        gated_fp8_cached_kernel<Gate, 8>
            <<<m, 256, 0, stream>>>(xp, wp, gp, heads, eps, scratch.codes, scratch.scales);
    } else {
        gated_fp8_general_kernel<Gate>
            <<<m, 256, 0, stream>>>(xp, wp, gp, heads, eps, scratch.codes, scratch.scales);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool valid_gate(GatedRmsNormGate gate_type) noexcept {
    return gate_type == GatedRmsNormGate::SiLU || gate_type == GatedRmsNormGate::Sigmoid;
}

std::size_t composed_capacity(QType qtype, std::int32_t output_rows, std::int32_t input_rows,
                              LinearPolicy policy, std::int32_t min_tokens,
                              std::int32_t max_tokens) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {input_rows, max_tokens});
    const auto linear_bytes =
        linear_workspace_capacity_bytes(qtype, output_rows, input_rows, policy, min_tokens,
                                        max_tokens);
    if (linear_bytes) (void)layout.alloc_bytes(linear_bytes);
    return layout.peak_bytes(1);
}

} // namespace

std::size_t gated_rmsnorm_linear_workspace_capacity_bytes(
    QType qtype, std::int32_t output_rows, std::int32_t input_rows, std::int32_t head_dim,
    LinearPolicy policy, std::int32_t min_tokens, std::int32_t max_tokens) {
    if (head_dim <= 0 || input_rows <= 0 || input_rows % head_dim != 0)
        throw std::invalid_argument("gated_rmsnorm_linear: invalid head_dim/input_rows");
    // Validate the target linear profile, policy, and token interval authoritatively.
    const auto linear_bytes =
        linear_workspace_capacity_bytes(qtype, output_rows, input_rows, policy, min_tokens,
                                        max_tokens);
    if (qtype == QType::FP8_E4M3FN_ROW_BF16 && head_dim == 128 &&
        detail::fp8_linear_uses_a8(output_rows, input_rows, policy, min_tokens, max_tokens)) {
        // Find the first token extent in [min_tokens, max_tokens] that enters A8.
        std::int32_t lo = min_tokens, hi = max_tokens;
        while (lo < hi) {
            const auto mid = lo + (hi - lo) / 2;
            if (detail::fp8_linear_uses_a8(output_rows, input_rows, policy, mid, mid))
                hi = mid;
            else
                lo = mid + 1;
        }
        std::size_t peak =
            detail::fp8_linear_workspace_capacity_bytes(output_rows, input_rows, policy, lo,
                                                        max_tokens);
        if (lo > min_tokens) {
            peak = std::max(
                peak, composed_capacity(qtype, output_rows, input_rows, LinearPolicy::A16Only,
                                        min_tokens, lo - 1));
        }
        return peak;
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {input_rows, max_tokens});
    if (linear_bytes) (void)layout.alloc_bytes(linear_bytes);
    return layout.peak_bytes(1);
}

void gated_rmsnorm_linear(const Tensor& x, const Tensor& norm_weight, const Tensor& gate, float eps,
                          GatedRmsNormGate gate_type, const Weight& weight, Tensor& out,
                          LinearPolicy policy, MemoryArena& workspace, CudaExecutionView execution) {
    namespace operand        = common::operand;
    constexpr const char* op = "gated_rmsnorm_linear";
    if (!valid_gate(gate_type))
        throw std::invalid_argument("gated_rmsnorm_linear: unsupported gate type");
    if (!valid_linear_policy(policy))
        throw std::invalid_argument("gated_rmsnorm_linear: unsupported policy");
    if (!(eps > 0.F && std::isfinite(eps)))
        throw std::invalid_argument("gated_rmsnorm_linear: epsilon must be positive and finite");
    if (workspace.device() != execution.device())
        throw std::invalid_argument("gated_rmsnorm_linear: workspace device mismatch");
    if (x.ne[0] <= 0 || x.ne[1] <= 0 || x.ne[2] <= 0 || x.ne[3] != 1)
        throw std::invalid_argument("gated_rmsnorm_linear: expected 3D [D,H,M] input");
    const std::int32_t head_dim = x.ne[0], heads = x.ne[1], tokens = x.ne[2];
    const auto k64 = std::int64_t(head_dim) * heads;
    if (k64 > std::numeric_limits<std::int32_t>::max() || k64 != weight.k || weight.n <= 0)
        throw std::invalid_argument("gated_rmsnorm_linear: input/weight K mismatch");
    const auto k = static_cast<std::int32_t>(k64);
    operand::tensor(x, DType::BF16, {head_dim, heads, tokens}, 16, op, "x", execution.device());
    operand::tensor(norm_weight, DType::BF16, {head_dim}, 16, op, "norm_weight",
                    execution.device());
    operand::tensor(gate, DType::BF16, {head_dim, heads, tokens}, 16, op, "gate",
                    execution.device());
    operand::tensor(out, DType::BF16, {weight.n, tokens}, 16, op, "out", execution.device());
    const auto out_range = operand::range(out, op);
    for (const Tensor* in : {&x, &norm_weight, &gate})
        operand::disjoint(operand::range(*in, op), out_range, op);

    if (weight.qtype == QType::FP8_E4M3FN_ROW_BF16 && head_dim == 128 &&
        detail::fp8_linear_uses_a8(weight.n, weight.k, policy, tokens, tokens)) {
        common::validate_fp8_weight(weight, op);
        if (weight.device != execution.device())
            throw std::invalid_argument("gated_rmsnorm_linear: weight device mismatch");
        const auto qdata_bytes = static_cast<std::size_t>(weight.n) * weight.k;
        const auto scale_bytes = static_cast<std::size_t>(weight.n) * sizeof(__nv_bfloat16);
        operand::disjoint(operand::range(weight.qdata, qdata_bytes, op), out_range, op);
        operand::disjoint(operand::range(weight.scales, scale_bytes, op), out_range, op);
        auto scope          = workspace.scope();
        const auto partials = detail::fp8_linear_partial_capacity_bytes(weight.n, weight.k, policy,
                                                                        tokens, tokens);
        const auto used_before = workspace.used();
        const auto scratch     = detail::allocate_fp8_a8_workspace(workspace, tokens, weight.k,
                                                                   partials);
        const auto scratch_bytes = workspace.used() - used_before;
        if (scratch_bytes) {
            const auto scratch_range = operand::range(scratch.codes, scratch_bytes, op);
            operand::disjoint(scratch_range, out_range, op);
            for (const Tensor* in : {&x, &norm_weight, &gate})
                operand::disjoint(scratch_range, operand::range(*in, op), op);
            operand::disjoint(scratch_range, operand::range(weight.qdata, qdata_bytes, op), op);
            operand::disjoint(scratch_range, operand::range(weight.scales, scale_bytes, op), op);
        }
        if (gate_type == GatedRmsNormGate::SiLU)
            launch_gated_fp8<Epilogue::SiluGated>(x, norm_weight, gate, eps, scratch,
                                                  execution.stream());
        else
            launch_gated_fp8<Epilogue::SigmoidGated>(x, norm_weight, gate, eps, scratch,
                                                     execution.stream());
        detail::fp8_dispatch_prequantized(tokens, weight, out, policy, scratch, execution.stream());
        return;
    }

    auto scope      = workspace.scope();
    auto normalized = workspace.alloc(DType::BF16, {head_dim, heads, tokens});
    if (gate_type == GatedRmsNormGate::SiLU)
        silu_gated_rmsnorm(x, norm_weight, gate, eps, normalized, execution);
    else
        sigmoid_gated_rmsnorm(x, norm_weight, gate, eps, normalized, execution);
    linear(normalized.view({k, tokens}), weight, out, policy, workspace, execution);
}

} // namespace ninfer::ops
