#include "shared/sm12x/moe/nvfp4/launch.h"

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_fp8.h>

namespace ninfer::ops::sm12x::moe {
namespace {

__device__ __forceinline__ void zero_sum(float* zero_routed_sum, int tokens, int hidden,
                                          std::int64_t tid, std::int64_t stride) {
    if (zero_routed_sum) {
        const std::int64_t total_f32 = static_cast<std::int64_t>(tokens) * hidden;
        const std::int64_t total_v4  = total_f32 >> 2;
        auto* dst4                   = reinterpret_cast<float4*>(zero_routed_sum);
        for (std::int64_t i = tid; i < total_v4; i += stride) {
            // Streaming zero store prevents clearing routed_sum from evicting hot inputs/codes from L2.
            asm volatile("st.global.cs.v4.b32 [%0], {0,0,0,0};" ::"l"(dst4 + i) : "memory");
        }
    }
}

// Single-sweep fused dual quantizer: reads BF16 x once per token, clears routed_sum with streaming
// stores, and emits both row-wise FP8 E4M3 activations (for shared expert) and G16 NVFP4 activations.
// Requires hidden in [512, 4096], hidden % 512 == 0 (threads = hidden / 16 is a multiple of 32).
__global__ void nvfp4_quantize_input_dual_kernel(
    const __nv_bfloat16* __restrict__ x, std::int32_t tokens, std::int32_t hidden,
    float explicit_divisor, ExpertActivationCalibration cal, DeviceValidity validity,
    std::uint8_t* __restrict__ out_codes, std::uint8_t* __restrict__ out_scales,
    std::int32_t scale_stride, float* __restrict__ zero_routed_sum,
    std::uint8_t* __restrict__ aux_fp8_codes, float* __restrict__ aux_fp8_scales) {
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.x);
    if (t >= tokens) { return; }
    const int groups    = hidden >> 4;
    const int g         = static_cast<int>(threadIdx.x);
    const int warp      = g >> 5;
    const int lane      = g & 31;
    const int num_warps = groups >> 5;

    if (zero_routed_sum) {
        auto* sums =
            reinterpret_cast<float4*>(zero_routed_sum + static_cast<std::int64_t>(t) * hidden);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            auto* dst = sums + g + i * groups;
            asm volatile("st.global.cs.v4.b32 [%0], {0,0,0,0};" ::"l"(dst) : "memory");
        }
    }

    auto* code_dst   = out_codes + static_cast<std::int64_t>(t) * (hidden >> 1) + (g << 3);
    auto* scale_row  = out_scales + static_cast<std::int64_t>(t) * scale_stride;
    auto* fp8_dst    = aux_fp8_codes + static_cast<std::int64_t>(t) * hidden + (g << 4);
    if (!validity.is_valid(t, tokens)) {
        common::store_vec(code_dst, make_uint2(0U, 0U));
        scale_row[g] = 0U;
        if (g == groups - 1) {
            for (std::int32_t p = groups; p < scale_stride; ++p) { scale_row[p] = 0U; }
        }
        common::store_vec(fp8_dst, make_uint4(0U, 0U, 0U, 0U));
        if (g == 0) { aux_fp8_scales[t] = 0.0F; }
        return;
    }

    const auto* src = x + static_cast<std::int64_t>(t) * hidden + (g << 4);
    const uint4 lo  = common::load_vec<uint4>(src);
    const uint4 hi  = common::load_vec<uint4>(src + 8);
    const std::uint32_t words[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    float2 vals[8];
    float group_max = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vals[i]   = common::bf16x2_bits_to_float2(words[i]);
        group_max = fmaxf(group_max, fmaxf(fabsf(vals[i].x), fabsf(vals[i].y)));
    }

    __shared__ float smax[8];
    __shared__ float inv_s;
    const float wmax = common::warp_max(group_max);
    if (lane == 0) { smax[warp] = wmax; }
    __syncthreads();
    if (warp == 0) {
        const float top = common::warp_max(lane < num_warps ? smax[lane] : 0.0F);
        if (lane == 0) {
            const float sc    = top > 0.0F ? (top / 448.0F) : 0.0F;
            aux_fp8_scales[t] = sc;
            inv_s             = sc > 0.0F ? (1.0F / sc) : 0.0F;
        }
    }
    __syncthreads();

    const float inv = inv_s;
    alignas(16) std::uint16_t packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        packed[i] = __nv_cvt_float2_to_fp8x2(make_float2(vals[i].x * inv, vals[i].y * inv),
                                             __NV_SATFINITE, __NV_E4M3);
    }
    common::store_vec(fp8_dst, common::load_vec<uint4>(packed));

    const float input_divisor = resolve_gate_up_input_divisor(explicit_divisor, cal, 0);
    const std::uint8_t qscale = common::nvfp4_activation_scale(group_max, input_divisor);
    std::uint32_t clo         = 0U;
    std::uint32_t chi         = 0U;
    if (qscale != 0U) {
        const float dec = common::decode_e4m3(qscale);
        float2 qv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qv[i] = common::nvfp4_activation_values(vals[i], input_divisor, dec);
        }
        common::pack_nvfp4_e2m1x16(qv, clo, chi);
    }
    common::store_vec(code_dst, make_uint2(clo, chi));
    scale_row[g] = qscale;
    if (g == groups - 1) {
        for (std::int32_t p = groups; p < scale_stride; ++p) { scale_row[p] = 0U; }
    }
}

template <bool PdlWait>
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
    // Wait for upstream moe_group before exiting so downstream grouped MMA never outruns grouping
    // under CUDA Graph programmatic edges, while still overlapping 100% of quantization work.
    if constexpr (PdlWait) { pdl::wait_for_dependencies(); }
}

// With an inverse permutation a CTA can stream the original token once,
// preserving the logical calibration divisor for each packed destination.
__global__ void
quantize_token_routes(const __nv_bfloat16* __restrict__ x, int hidden, int top_k,
                      const int* __restrict__ ids, const int* __restrict__ positions,
                      ExpertActivationCalibration cal, std::uint8_t* __restrict__ codes,
                      std::uint8_t* __restrict__ scales, int stride, float* __restrict__ sum) {
    const int token = blockIdx.x, groups = hidden / 16;
    if (sum) {
        auto* dst = reinterpret_cast<float4*>(sum + std::int64_t(token) * hidden);
        for (int v = threadIdx.x; v < hidden / 4; v += blockDim.x) {
            asm volatile("st.global.cs.v4.b32 [%0], {0,0,0,0};" ::"l"(dst + v) : "memory");
        }
    }
    const int first = token * top_k;
    int start       = 0;
    while (start < top_k && positions[first + start] < 0) ++start;
    if (start == top_k) return;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        const auto* src = x + std::int64_t(token) * hidden + g * 16;
        const auto a    = common::load_vec<uint4>(src);
        const auto b    = common::load_vec<uint4>(src + 8);
        const unsigned bits[]{a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float2 values[8];
        float maximum = 0.F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            values[i] = common::bf16x2_bits_to_float2(bits[i]);
            maximum   = fmaxf(maximum, fmaxf(fabsf(values[i].x), fabsf(values[i].y)));
        }
        for (int j = start; j < top_k; ++j) {
            const int slot = positions[first + j];
            if (slot < 0) continue;
            const float divisor = resolve_activation_divisor(cal, false, ids[first + j]);
            // Both E4M3 and E2M1 decision midpoints multiplied by
            // their denominators are exactly representable. One FMA
            // correction keeps ties intact while reusing a reciprocal
            // across the sixteen elements that share a scale.
            const auto divide = [](float value, float denominator, float inv) {
                const float y = fminf(6.F * 448.F, fmaxf(-6.F * 448.F, value));
                const float q = y * inv;
                return fmaf(fmaf(-q, denominator, y), inv, q);
            };
            const auto sc = __nv_cvt_float_to_fp8(divide(maximum * divisor, 6.F, 1.F / 6.F),
                                                  __NV_SATFINITE, __NV_E4M3);
            unsigned lo = 0, hi = 0;
            if (sc) {
                const auto decoded = common::decode_e4m3(sc);
                const float inv    = common::rcp_approx_ftz(decoded);
                float2 v[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = make_float2(divide(values[i].x * divisor, decoded, inv),
                                       divide(values[i].y * divisor, decoded, inv));
                }
                common::pack_nvfp4_e2m1x16(v, lo, hi);
            }
            reinterpret_cast<uint2*>(codes)[std::int64_t(slot) * groups + g] = make_uint2(lo, hi);
            auto* row = scales + std::int64_t(slot) * stride;
            row[g]    = sc;
            if (g == groups - 1)
                for (int q = groups; q < stride; ++q) row[q] = 0;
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
    if (scratch.grp.assign_to_packed) {
        quantize_token_routes<<<tokens, 256, 0, stream>>>(
            x, hidden, top_k, route_ids, scratch.grp.assign_to_packed, cal,
            scratch.gathered_codes, scratch.gathered_scales, scale_stride,
            zero_routed_sum ? scratch.routed_sum : nullptr);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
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
                                 float* zero_routed_sum, cudaStream_t stream, bool pdl_overlap,
                                 std::uint8_t* aux_fp8_codes, float* aux_fp8_scales) {
    if (aux_fp8_codes && aux_fp8_scales && hidden >= 512 && hidden <= 4096 &&
        (hidden % 512) == 0 && tokens > 0) {
        const int threads = hidden >> 4;
        nvfp4_quantize_input_dual_kernel<<<static_cast<unsigned>(tokens), threads, 0, stream>>>(
            x, tokens, hidden, input_divisor, calibration, validity, out_codes, out_scales,
            scale_stride, zero_routed_sum, aux_fp8_codes, aux_fp8_scales);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int64_t groups = static_cast<std::int64_t>(tokens) * (hidden >> 4);
    const std::int64_t work   = zero_routed_sum
                                    ? std::max(groups, (static_cast<std::int64_t>(tokens) * hidden) >> 2)
                                    : groups;
    const int threads         = 256;
    const int blocks = static_cast<int>(std::min<std::int64_t>((work + threads - 1) / threads, 65535));
    if (pdl_overlap) {
        CUDA_CHECK(pdl::launch_dependent(
            pdl::LaunchConfig{dim3(static_cast<unsigned>(std::max(blocks, 1))), dim3(threads), 0,
                              stream},
            nvfp4_quantize_input_kernel<true>, x, tokens, hidden, input_divisor, calibration,
            validity, out_codes, out_scales, scale_stride, zero_routed_sum));
    } else {
        nvfp4_quantize_input_kernel<false><<<std::max(blocks, 1), threads, 0, stream>>>(
            x, tokens, hidden, input_divisor, calibration, validity, out_codes, out_scales,
            scale_stride, zero_routed_sum);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninfer::ops::sm12x::moe
