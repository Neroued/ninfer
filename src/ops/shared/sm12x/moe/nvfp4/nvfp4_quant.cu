#include "shared/sm12x/moe/nvfp4/launch.h"

#include "cuda_bridge.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {

__device__ __forceinline__ void zero_sum(float* zero_routed_sum, int tokens, int hidden,
                                          std::int64_t tid, std::int64_t stride) {
    if (zero_routed_sum) {
        const std::int64_t total_f32 = static_cast<std::int64_t>(tokens) * hidden;
        const std::int64_t total_v4  = total_f32 >> 2;
        auto* dst4                   = reinterpret_cast<float4*>(zero_routed_sum);
        for (std::int64_t i = tid; i < total_v4; i += stride) {
            dst4[i] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
    }
}

__global__ void nvfp4_quantize_input_kernel(const __nv_bfloat16* __restrict__ x,
                                            std::int32_t tokens, std::int32_t hidden,
                                            float explicit_divisor, ExpertActivationCalibration cal,
                                            DeviceValidity validity,
                                            std::uint8_t* __restrict__ out_codes,
                                            std::uint8_t* __restrict__ out_scales,
                                            std::int32_t scale_stride,
                                            float* __restrict__ zero_routed_sum) {
    const float input_divisor = resolve_gate_up_input_divisor(explicit_divisor, cal, 0);
    const std::int64_t tid    = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    zero_sum(zero_routed_sum, tokens, hidden, tid, stride);

    const std::int32_t groups_per_tok = hidden >> 4;
    const std::int64_t total_groups   = static_cast<std::int64_t>(tokens) * groups_per_tok;
    for (std::int64_t idx = tid; idx < total_groups; idx += stride) {
        const auto t = static_cast<std::int32_t>(idx / groups_per_tok);
        const auto g = static_cast<std::int32_t>(idx - static_cast<std::int64_t>(t) * groups_per_tok);
        auto* code_dst  = out_codes + static_cast<std::int64_t>(t) * (hidden >> 1) + (g << 3);
        auto* scale_row = out_scales + static_cast<std::int64_t>(t) * scale_stride;

        if (validity.is_valid(t, tokens)) {
            const auto q = common::quantize_nvfp4_k16(
                x + static_cast<std::int64_t>(t) * hidden + (g << 4), input_divisor);
            *reinterpret_cast<uint2*>(code_dst) = make_uint2(q.codes_lo, q.codes_hi);
            scale_row[g]                        = q.scale;
        } else {
            *reinterpret_cast<uint2*>(code_dst) = make_uint2(0U, 0U);
            scale_row[g]                        = 0U;
        }
        if (g == groups_per_tok - 1) {
            for (std::int32_t p = groups_per_tok; p < scale_stride; ++p) { scale_row[p] = 0U; }
        }
    }
}

__global__ void nvfp4_quantize_assignments_kernel(
    const __nv_bfloat16* __restrict__ x, int tokens, int hidden,
    const std::int32_t* __restrict__ route_ids, ExpertActivationCalibration cal,
    GroupedRoutingBuffers grp, std::uint8_t* __restrict__ out_codes,
    std::uint8_t* __restrict__ out_scales, int scale_stride, float* __restrict__ zero_routed_sum) {
    const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    zero_sum(zero_routed_sum, tokens, hidden, tid, stride);

    // Grouping already filtered invalid tokens and excluded experts. The
    // original assignment recovers the logical ID independently of bank slots.
    const int groups = hidden / 16;
    const auto total = static_cast<std::int64_t>(grp.meta[1]) * groups;
    for (auto i = tid; i < total; i += stride) {
        const auto p = i / groups;
        const auto g = i % groups;
        const int tok = grp.sorted_tokens[p];
        const int expert = route_ids[grp.sorted_assign[p]];
        const auto q = common::quantize_nvfp4_k16(
            x + static_cast<std::int64_t>(tok) * hidden + g * 16,
            resolve_activation_divisor(cal, false, expert));
        reinterpret_cast<uint2*>(out_codes)[i] = make_uint2(q.codes_lo, q.codes_hi);
        auto* row = out_scales + p * scale_stride;
        row[g] = q.scale;
        if (g == groups - 1) {
            for (int j = groups; j < scale_stride; ++j) { row[j] = 0; }
        }
    }
}

} // namespace

void launch_nvfp4_quantize_assignments(const __nv_bfloat16* x, int tokens, int hidden, int top_k,
                                       const std::int32_t* route_ids, ExpertActivationCalibration cal,
                                       const Nvfp4MoeScratch& scratch, int scale_stride,
                                       bool zero_routed_sum, cudaStream_t stream) {
    const auto elements = static_cast<std::int64_t>(tokens) * hidden;
    const auto work = std::max(elements / 16 * top_k, zero_routed_sum ? elements / 4 : 0);
    const int blocks = static_cast<int>(std::min<std::int64_t>((work + 255) / 256, 65535));
    nvfp4_quantize_assignments_kernel<<<blocks, 256, 0, stream>>>(
        x, tokens, hidden, route_ids, cal, scratch.grp, scratch.gathered_codes,
        scratch.gathered_scales, scale_stride, zero_routed_sum ? scratch.routed_sum : nullptr);
    CUDA_CHECK(cudaGetLastError());
}

void launch_nvfp4_quantize_input(const __nv_bfloat16* x, std::int32_t tokens, std::int32_t hidden,
                                 float input_divisor, ExpertActivationCalibration calibration,
                                 DeviceValidity validity, std::uint8_t* out_codes,
                                 std::uint8_t* out_scales, std::int32_t scale_stride,
                                 float* zero_routed_sum, cudaStream_t stream) {
    const std::int64_t groups = static_cast<std::int64_t>(tokens) * (hidden >> 4);
    const std::int64_t work   = zero_routed_sum
                                    ? std::max(groups, (static_cast<std::int64_t>(tokens) * hidden) >> 2)
                                    : groups;
    const int threads         = 256;
    const int blocks = static_cast<int>(std::min<std::int64_t>((work + threads - 1) / threads, 65535));
    nvfp4_quantize_input_kernel<<<std::max(blocks, 1), threads, 0, stream>>>(
        x, tokens, hidden, input_divisor, calibration, validity, out_codes, out_scales,
        scale_stride, zero_routed_sum);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::moe
