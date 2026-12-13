#include "cuda_bridge.h"
#include "shared/sm12x/moe/groupwise_int/launch.h"

#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/launch.h"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/integer.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/core/activation.cuh"

#include <cuda_fp16.h>

namespace ninfer::ops::sm12x::moe {
namespace {

template <QType Q>
struct IntCodecTraits;

template <>
struct IntCodecTraits<QType::Q4_G64_FP16> {
    static constexpr int kGroupK     = 64;
    static constexpr int kCodeBytes  = 32;
    static constexpr int kScaleBytes = 2;
    static constexpr int kLanesPerG  = 8;
};

template <>
struct IntCodecTraits<QType::Q5_G64_FP16> {
    static constexpr int kGroupK     = 64;
    static constexpr int kCodeBytes  = 32;
    static constexpr int kHighBytes  = 8;
    static constexpr int kScaleBytes = 2;
    static constexpr int kLanesPerG  = 8;
};

template <>
struct IntCodecTraits<QType::Q6_G64_FP16> {
    static constexpr int kGroupK     = 64;
    static constexpr int kCodeBytes  = 32;
    static constexpr int kHighBytes  = 16;
    static constexpr int kScaleBytes = 2;
    static constexpr int kLanesPerG  = 8;
};

template <>
struct IntCodecTraits<QType::Q8_G32_FP16> {
    static constexpr int kGroupK     = 32;
    static constexpr int kCodeBytes  = 32;
    static constexpr int kScaleBytes = 2;
    static constexpr int kLanesPerG  = 4;
};

template <QType Q>
__device__ __forceinline__ float dot8_scaled(const std::uint8_t* codes, const std::uint8_t* high,
                                             const std::uint8_t* scales, std::int64_t gidx,
                                             int lane_in_g, const float (&xv)[8], float acc) {
    using T = IntCodecTraits<Q>;
    const float sc = __half2float(__ushort_as_half(
        *reinterpret_cast<const std::uint16_t*>(scales + gidx * T::kScaleBytes)));
    float w[8];
    if constexpr (Q == QType::Q4_G64_FP16) {
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(codes + gidx * T::kCodeBytes + lane_in_g * 4);
        common::Q4SimtDecodeAtom::decode_eight_unscaled(packed, w);
    } else if constexpr (Q == QType::Q5_G64_FP16) {
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(codes + gidx * T::kCodeBytes + lane_in_g * 4);
        const std::uint8_t hb = high[gidx * T::kHighBytes + lane_in_g];
        common::Q5SimtDecodeAtom::decode_eight_unscaled(packed, hb, w);
    } else if constexpr (Q == QType::Q6_G64_FP16) {
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(codes + gidx * T::kCodeBytes + lane_in_g * 4);
        const std::uint16_t hb =
            *reinterpret_cast<const std::uint16_t*>(high + gidx * T::kHighBytes + lane_in_g * 2);
        common::Q6SimtDecodeAtom::decode_eight_unscaled(packed, hb, w);
    } else {
        const uint2 raw =
            *reinterpret_cast<const uint2*>(codes + gidx * T::kCodeBytes + lane_in_g * 8);
        const auto* c = reinterpret_cast<const std::int8_t*>(&raw);
#pragma unroll
        for (int i = 0; i < 8; ++i) { w[i] = static_cast<float>(c[i]); }
    }
    float d = w[0] * xv[0];
    d       = fmaf(w[1], xv[1], d);
    d       = fmaf(w[2], xv[2], d);
    d       = fmaf(w[3], xv[3], d);
    d       = fmaf(w[4], xv[4], d);
    d       = fmaf(w[5], xv[5], d);
    d       = fmaf(w[6], xv[6], d);
    d       = fmaf(w[7], xv[7], d);
    return fmaf(sc, d, acc);
}

// SMEM-x Direct-Route GateUp + Activation (+ optional fused Q8 shared expert as path top_k):
template <QType Q, int Paths, bool UsePdl, bool HasFusedQ8, class Act>
__global__ __launch_bounds__(Paths * 32, (Paths >= 9) ? 5 : ((Paths >= 8) ? 6 : 12)) void int_direct_gate_up_smemx_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gate_up_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k,
    const std::uint8_t* __restrict__ sh_codes, const std::uint8_t* __restrict__ sh_scales,
    bool wait_route_pdl) {
    using T = IntCodecTraits<Q>;
    extern __shared__ __align__(16) __nv_bfloat16 s_x[];

    if constexpr (UsePdl) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    const std::int32_t t  = blockIdx.z;
    const std::int32_t jb = blockIdx.y * Paths;
    const std::int32_t i  = blockIdx.x;
    const int tid         = threadIdx.x;
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    if (t >= tokens || i >= intermediate) { return; }
    if (!validity.is_valid(t, tokens)) { return; }

    const __nv_bfloat16* x_row = x + static_cast<std::int64_t>(t) * hidden;
    for (int v = tid; v < hidden / 8; v += Paths * 32) {
        common::store_vec(s_x + v * 8, common::load_vec<uint4>(x_row + v * 8));
    }
    __syncthreads();

    const std::int32_t total_paths = top_k + (HasFusedQ8 ? 1 : 0);
    const std::int32_t j           = jb + warp;
    if (j >= total_paths) { return; }

    const std::int64_t mid_slot = static_cast<std::int64_t>(t) * total_paths + j;
    if constexpr (HasFusedQ8) {
        if (j == top_k) {
            using TSh                        = IntCodecTraits<QType::Q8_G32_FP16>;
            const std::int32_t active_groups = hidden / TSh::kGroupK;
            const std::int32_t stride_groups = ((hidden + 127) & ~127) / TSh::kGroupK;
            const std::int64_t g_row_base    = static_cast<std::int64_t>(i) * stride_groups;
            const std::int64_t u_row_base =
                static_cast<std::int64_t>(intermediate + i) * stride_groups;
            constexpr int kGroupsPerWarp = 32 / TSh::kLanesPerG;
            const int lane_g             = lane / TSh::kLanesPerG;
            const int lane_in_g          = lane % TSh::kLanesPerG;

            float g_acc = 0.0F;
            float u_acc = 0.0F;
            for (std::int32_t g0 = 0; g0 < active_groups; g0 += kGroupsPerWarp) {
                const std::int32_t g = g0 + lane_g;
                if (g < active_groups) {
                    const uint4 xv = common::load_vec<uint4>(s_x + g * TSh::kGroupK + lane_in_g * 8);
                    const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                    const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                    const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                    const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                    const float xvals[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
                    g_acc = dot8_scaled<QType::Q8_G32_FP16>(sh_codes, nullptr, sh_scales,
                                                            g_row_base + g, lane_in_g, xvals, g_acc);
                    u_acc = dot8_scaled<QType::Q8_G32_FP16>(sh_codes, nullptr, sh_scales,
                                                            u_row_base + g, lane_in_g, xvals, u_acc);
                }
            }
            g_acc = common::warp_reduce_sum(g_acc);
            u_acc = common::warp_reduce_sum(u_acc);
            if (lane == 0) { mid_fp32[mid_slot * intermediate + i] = act(g_acc, u_acc); }
            return;
        }
    }

    if (wait_route_pdl) { pdl::wait_for_dependencies(); }
    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (hit_counter.base && blockIdx.x == 0 && lane == 0 && e >= 0) {
        const std::uint32_t bank_idx = hit_counter.bank_dev ? (*hit_counter.bank_dev & 1U) : 0U;
        atomicAdd(
            hit_counter.base + static_cast<std::size_t>(bank_idx) * hit_counter.bank_stride + e,
            1U);
    }
    if (!subset.selects(e, t)) { return; }
    const auto mat = resolve_expert_matrix(gate_up_bank, e);
    if (!mat.valid) {
        if (lane == 0) { mid_fp32[mid_slot * intermediate + i] = 0.0F; }
        return;
    }

    const auto* codes                = reinterpret_cast<const std::uint8_t*>(mat.codes);
    const auto* high                 = reinterpret_cast<const std::uint8_t*>(mat.high);
    const auto* scales               = reinterpret_cast<const std::uint8_t*>(mat.scales);
    const std::int32_t active_groups = hidden / T::kGroupK;
    const std::int32_t stride_groups = ((hidden + 127) & ~127) / T::kGroupK;
    const std::int64_t g_row_base    = static_cast<std::int64_t>(i) * stride_groups;
    const std::int64_t u_row_base    = static_cast<std::int64_t>(intermediate + i) * stride_groups;

    constexpr int kGroupsPerWarp = 32 / T::kLanesPerG;
    const int lane_g             = lane / T::kLanesPerG;
    const int lane_in_g          = lane % T::kLanesPerG;

    float g_acc = 0.0F;
    float u_acc = 0.0F;
    if ((active_groups & (kGroupsPerWarp - 1)) == 0) {
        for (std::int32_t g0 = 0; g0 < active_groups; g0 += kGroupsPerWarp) {
            const std::int32_t g = g0 + lane_g;
            const uint4 xv       = common::load_vec<uint4>(s_x + g * T::kGroupK + lane_in_g * 8);
            const float2 x0      = common::bf16x2_bits_to_float2(xv.x);
            const float2 x1      = common::bf16x2_bits_to_float2(xv.y);
            const float2 x2      = common::bf16x2_bits_to_float2(xv.z);
            const float2 x3      = common::bf16x2_bits_to_float2(xv.w);
            const float xvals[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
            g_acc = dot8_scaled<Q>(codes, high, scales, g_row_base + g, lane_in_g, xvals, g_acc);
            u_acc = dot8_scaled<Q>(codes, high, scales, u_row_base + g, lane_in_g, xvals, u_acc);
        }
    } else {
        for (std::int32_t g0 = 0; g0 < active_groups; g0 += kGroupsPerWarp) {
            const std::int32_t g = g0 + lane_g;
            if (g < active_groups) {
                const uint4 xv  = common::load_vec<uint4>(s_x + g * T::kGroupK + lane_in_g * 8);
                const float2 x0 = common::bf16x2_bits_to_float2(xv.x);
                const float2 x1 = common::bf16x2_bits_to_float2(xv.y);
                const float2 x2 = common::bf16x2_bits_to_float2(xv.z);
                const float2 x3 = common::bf16x2_bits_to_float2(xv.w);
                const float xvals[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
                g_acc =
                    dot8_scaled<Q>(codes, high, scales, g_row_base + g, lane_in_g, xvals, g_acc);
                u_acc =
                    dot8_scaled<Q>(codes, high, scales, u_row_base + g, lane_in_g, xvals, u_acc);
            }
        }
    }
    g_acc = common::warp_reduce_sum(g_acc);
    u_acc = common::warp_reduce_sum(u_acc);
    if (lane == 0) {
        mid_fp32[mid_slot * intermediate + i] = act(g_acc, u_acc);
    }
}

// Direct-Route Fused Down + Combine + Shared + Residual + Output (+ optional fused Q8 shared path)
template <QType Q, int Rows, int kWarps, bool UsePdl, bool HasFusedQ8>
__global__ __launch_bounds__(kWarps * 32, (kWarps > 8) ? 3 : 4) void int_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView down_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k,
    const std::uint8_t* __restrict__ sh_codes, const std::uint8_t* __restrict__ sh_scales) {
    using T = IntCodecTraits<Q>;
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    __shared__ float s_partial[kWarps][Rows];

    const std::int32_t t    = blockIdx.y;
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * Rows;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    if (t >= tokens) { return; }

    if (!validity.is_valid(t, tokens)) {
        if (threadIdx.x < Rows) {
            const std::int32_t h = row0 + threadIdx.x;
            if (h < hidden) {
                const std::size_t idx = static_cast<std::size_t>(t) * hidden + h;
                float val             = 0.0F;
                if (epilogue == MoeEpilogue::AddResidual) {
                    const void* rsrc = residual ? residual : out;
                    val = (out_dtype == DType::BF16)
                              ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(rsrc)[idx])
                              : reinterpret_cast<const float*>(rsrc)[idx];
                }
                if (out_dtype == DType::BF16) {
                    reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(val);
                } else {
                    reinterpret_cast<float*>(out)[idx] = val;
                }
            }
        }
        return;
    }

    const std::int32_t total_paths   = top_k + (HasFusedQ8 ? 1 : 0);
    const std::int32_t active_groups = intermediate / T::kGroupK;
    const std::int32_t stride_groups = ((intermediate + 127) & ~127) / T::kGroupK;
    constexpr int kGroupsPerWarp     = 32 / T::kLanesPerG;
    const int lane_g                 = lane / T::kLanesPerG;
    const int lane_in_g              = lane % T::kLanesPerG;

    float total[Rows] = {};
    for (std::int32_t j = warp; j < total_paths; j += kWarps) {
        const std::int64_t mid_slot = static_cast<std::int64_t>(t) * total_paths + j;
        const float* mrow           = mid_fp32 + mid_slot * intermediate;
        if constexpr (HasFusedQ8) {
            if (j == top_k) {
                using TSh                  = IntCodecTraits<QType::Q8_G32_FP16>;
                const std::int32_t sh_act  = intermediate / TSh::kGroupK;
                const std::int32_t sh_str  = ((intermediate + 127) & ~127) / TSh::kGroupK;
                constexpr int kShGPerWarp  = 32 / TSh::kLanesPerG;
                const int sh_lg            = lane / TSh::kLanesPerG;
                const int sh_lig           = lane % TSh::kLanesPerG;
                const float w_coeff        = shared_coeff ? shared_coeff[t] : 1.0F;
                float dot[Rows]            = {};
                for (std::int32_t g0 = 0; g0 < sh_act; g0 += kShGPerWarp) {
                    const std::int32_t g = g0 + sh_lg;
                    if (g < sh_act) {
                        const int k0      = g * TSh::kGroupK + sh_lig * 8;
                        const float4 a0   = common::load_vec<float4>(mrow + k0);
                        const float4 a1   = common::load_vec<float4>(mrow + k0 + 4);
                        const float mv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            const std::int32_t h  = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                            const std::int64_t gi = static_cast<std::int64_t>(h) * sh_str + g;
                            dot[r] = dot8_scaled<QType::Q8_G32_FP16>(sh_codes, nullptr, sh_scales,
                                                                     gi, sh_lig, mv, dot[r]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const float sum = common::warp_reduce_sum(dot[r]);
                    if (lane == 0) { total[r] = fmaf(w_coeff, sum, total[r]); }
                }
                continue;
            }
        }
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(down_bank, e);
        if (!mat.valid) { continue; }

        const float w_coeff = route_weights[a];
        const auto* codes   = reinterpret_cast<const std::uint8_t*>(mat.codes);
        const auto* high    = reinterpret_cast<const std::uint8_t*>(mat.high);
        const auto* scales  = reinterpret_cast<const std::uint8_t*>(mat.scales);

        float dot[Rows] = {};
        if (row0 + Rows <= hidden && ((active_groups & (kGroupsPerWarp - 1)) == 0)) {
            for (std::int32_t g0 = 0; g0 < active_groups; g0 += kGroupsPerWarp) {
                const std::int32_t g = g0 + lane_g;
                const int k0         = g * T::kGroupK + lane_in_g * 8;
                const float4 a0      = common::load_vec<float4>(mrow + k0);
                const float4 a1      = common::load_vec<float4>(mrow + k0 + 4);
                const float mv[8]    = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const std::int64_t gi =
                        static_cast<std::int64_t>(row0 + r) * stride_groups + g;
                    dot[r] = dot8_scaled<Q>(codes, high, scales, gi, lane_in_g, mv, dot[r]);
                }
            }
        } else {
            for (std::int32_t g0 = 0; g0 < active_groups; g0 += kGroupsPerWarp) {
                const std::int32_t g = g0 + lane_g;
                if (g < active_groups) {
                    const int k0      = g * T::kGroupK + lane_in_g * 8;
                    const float4 a0   = common::load_vec<float4>(mrow + k0);
                    const float4 a1   = common::load_vec<float4>(mrow + k0 + 4);
                    const float mv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const std::int32_t h  = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                        const std::int64_t gi = static_cast<std::int64_t>(h) * stride_groups + g;
                        dot[r] = dot8_scaled<Q>(codes, high, scales, gi, lane_in_g, mv, dot[r]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float sum = common::warp_reduce_sum(dot[r]);
            if (lane == 0) { total[r] = fmaf(w_coeff, sum, total[r]); }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) { s_partial[warp][r] = total[r]; }
    }
    __syncthreads();

    if (threadIdx.x < Rows) {
        const std::int32_t h = row0 + threadIdx.x;
        if (h < hidden) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += s_partial[w][threadIdx.x]; }
            const std::size_t idx = static_cast<std::size_t>(t) * hidden + h;
            if constexpr (!HasFusedQ8) {
                if (shared_out != nullptr) {
                    const float sc = shared_coeff ? shared_coeff[t] : 1.0F;
                    sum            = fmaf(sc, __bfloat162float(shared_out[idx]), sum);
                }
            }
            if (epilogue == MoeEpilogue::AddResidual) {
                const void* rsrc = residual ? residual : out;
                const float rv =
                    (out_dtype == DType::BF16)
                        ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(rsrc)[idx])
                        : reinterpret_cast<const float*>(rsrc)[idx];
                sum += rv;
            }
            if (out_dtype == DType::BF16) {
                reinterpret_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(sum);
            } else {
                reinterpret_cast<float*>(out)[idx] = sum;
            }
        }
    }
}

template <QType Q, class Act>
__global__ __launch_bounds__(128, 8) void int_shared_gate_up_decode_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales, Act act,
    DeviceValidity validity, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens) {
    using T              = IntCodecTraits<Q>;
    const std::int32_t t = blockIdx.y;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (t >= tokens || i >= intermediate) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(t) * intermediate + i] = 0.0F; }
        return;
    }

    const __nv_bfloat16* x_row       = x + static_cast<std::int64_t>(t) * hidden;
    const std::int32_t active_groups = hidden / T::kGroupK;
    const std::int32_t stride_groups = ((hidden + 127) & ~127) / T::kGroupK;
    const std::int64_t g_base        = static_cast<std::int64_t>(i) * stride_groups;
    const std::int64_t u_base        = static_cast<std::int64_t>(intermediate + i) * stride_groups;

    constexpr int kGroupsPerWarp = 32 / T::kLanesPerG;
    const int lane_g             = lane / T::kLanesPerG;
    const int lane_in_g          = lane % T::kLanesPerG;

    float g_acc = 0.0F;
    float u_acc = 0.0F;
    for (std::int32_t g0 = 0; g0 < active_groups; g0 += kGroupsPerWarp) {
        const std::int32_t g = g0 + lane_g;
        if (g < active_groups) {
            const uint4 xv       = common::load_vec<uint4>(x_row + g * T::kGroupK + lane_in_g * 8);
            const float2 x0      = common::bf16x2_bits_to_float2(xv.x);
            const float2 x1      = common::bf16x2_bits_to_float2(xv.y);
            const float2 x2      = common::bf16x2_bits_to_float2(xv.z);
            const float2 x3      = common::bf16x2_bits_to_float2(xv.w);
            const float xvals[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
            g_acc = dot8_scaled<Q>(codes, high, scales, g_base + g, lane_in_g, xvals, g_acc);
            u_acc = dot8_scaled<Q>(codes, high, scales, u_base + g, lane_in_g, xvals, u_acc);
        }
    }
    g_acc = common::warp_reduce_sum(g_acc);
    u_acc = common::warp_reduce_sum(u_acc);
    if (lane == 0) { mid_fp32[static_cast<std::int64_t>(t) * intermediate + i] = act(g_acc, u_acc); }
}

template <QType Q>
__global__ __launch_bounds__(128, 8) void int_shared_down_decode_kernel(
    const float* __restrict__ mid_fp32, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    DeviceValidity validity, __nv_bfloat16* __restrict__ out_bf16, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens) {
    using T              = IntCodecTraits<Q>;
    const std::int32_t t = blockIdx.y;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const std::int32_t h = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (t >= tokens || h >= hidden) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (lane == 0) {
            out_bf16[static_cast<std::int64_t>(t) * hidden + h] = __float2bfloat16_rn(0.0F);
        }
        return;
    }

    const float* mrow                = mid_fp32 + static_cast<std::int64_t>(t) * intermediate;
    const std::int32_t active_groups = intermediate / T::kGroupK;
    const std::int32_t stride_groups = ((intermediate + 127) & ~127) / T::kGroupK;
    const std::int64_t rbase         = static_cast<std::int64_t>(h) * stride_groups;

    constexpr int kGroupsPerWarp = 32 / T::kLanesPerG;
    const int lane_g             = lane / T::kLanesPerG;
    const int lane_in_g          = lane % T::kLanesPerG;

    float acc = 0.0F;
    for (std::int32_t g0 = 0; g0 < active_groups; g0 += kGroupsPerWarp) {
        const std::int32_t g = g0 + lane_g;
        if (g < active_groups) {
            const int k0      = g * T::kGroupK + lane_in_g * 8;
            const float4 a0   = common::load_vec<float4>(mrow + k0);
            const float4 a1   = common::load_vec<float4>(mrow + k0 + 4);
            const float mv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            acc = dot8_scaled<Q>(codes, high, scales, rbase + g, lane_in_g, mv, acc);
        }
    }
    acc = common::warp_reduce_sum(acc);
    if (lane == 0) { out_bf16[static_cast<std::int64_t>(t) * hidden + h] = __float2bfloat16_rn(acc); }
}

template <class Fn>
void dispatch_int_qtype(QType q, Fn&& fn) {
    if (q == QType::Q4_G64_FP16) { fn.template operator()<QType::Q4_G64_FP16>(); }
    else if (q == QType::Q5_G64_FP16) { fn.template operator()<QType::Q5_G64_FP16>(); }
    else if (q == QType::Q6_G64_FP16) { fn.template operator()<QType::Q6_G64_FP16>(); }
    else { fn.template operator()<QType::Q8_G32_FP16>(); }
}

} // namespace

void launch_int_direct_decode(const __nv_bfloat16* x, std::int32_t tokens,
                              const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                              const std::int32_t* route_ids, const float* route_weights,
                              DeviceSubset subset, DeviceValidity validity,
                              MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                              const float* shared_coeff, const void* residual, void* out,
                              DType out_dtype, MoeEpilogue epilogue, float* mid_fp32,
                              cudaStream_t stream, const SharedExpertWeights* fused_q8_shared,
                              bool wait_route_pdl) {
    const std::int32_t H     = spec.ffn.hidden;
    const std::int32_t I     = spec.ffn.intermediate;
    const std::int32_t K     = spec.top_k;
    const std::size_t smem_x = static_cast<std::size_t>(H) * sizeof(__nv_bfloat16);
    const bool has_fused     = (fused_q8_shared != nullptr);
    const auto* sh_gu_c =
        has_fused ? reinterpret_cast<const std::uint8_t*>(fused_q8_shared->gate_up.qdata) : nullptr;
    const auto* sh_gu_s =
        has_fused ? reinterpret_cast<const std::uint8_t*>(fused_q8_shared->gate_up.scales) : nullptr;
    const auto* sh_dn_c =
        has_fused ? reinterpret_cast<const std::uint8_t*>(fused_q8_shared->down.qdata) : nullptr;
    const auto* sh_dn_s =
        has_fused ? reinterpret_cast<const std::uint8_t*>(fused_q8_shared->down.scales) : nullptr;
    const std::int32_t total_paths = K + (has_fused ? 1 : 0);

    auto run_all = [&]<bool HasFusedQ8>() {
        auto launch_gu = [&]<int Paths, bool UsePdl>() {
            const dim3 gu_grid(I, (total_paths + Paths - 1) / Paths, tokens);
            dispatch_int_qtype(spec.ffn.gate_up_qtype, [&]<QType Q>() {
                dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                    using ActT        = decltype(act);
                    constexpr auto kGu = int_direct_gate_up_smemx_kernel<Q, Paths, UsePdl, HasFusedQ8, ActT>;
                    if (wait_route_pdl) {
                        CUDA_CHECK(pdl::launch_dependent(
                            pdl::LaunchConfig{gu_grid, dim3(Paths * 32), smem_x, stream}, kGu, x,
                            bank.gate_up, route_ids, subset, validity, hit_counter, act, mid_fp32,
                            H, I, tokens, K, sh_gu_c, sh_gu_s, true));
                    } else {
                        kGu<<<gu_grid, Paths * 32, smem_x, stream>>>(
                            x, bank.gate_up, route_ids, subset, validity, hit_counter, act,
                            mid_fp32, H, I, tokens, K, sh_gu_c, sh_gu_s, false);
                        CUDA_CHECK(cudaGetLastError());
                    }
                });
            });
        };
        auto launch_dn = [&]<int Rows, int kWarps, bool UsePdl>() {
            const dim3 dn_grid((H + Rows - 1) / Rows, tokens);
            dispatch_int_qtype(spec.ffn.down_qtype, [&]<QType Q>() {
                constexpr auto kDn = int_direct_down_fused_kernel<Q, Rows, kWarps, UsePdl, HasFusedQ8>;
                if constexpr (UsePdl) {
                    CUDA_CHECK(pdl::launch_dependent(
                        pdl::LaunchConfig{dn_grid, dim3(kWarps * 32), 0, stream}, kDn, mid_fp32,
                        bank.down, route_ids, route_weights, subset, validity, shared_out,
                        shared_coeff, residual, out, out_dtype, epilogue, H, I, tokens, K, sh_dn_c,
                        sh_dn_s));
                } else {
                    kDn<<<dn_grid, kWarps * 32, 0, stream>>>(
                        mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
                        shared_coeff, residual, out, out_dtype, epilogue, H, I, tokens, K, sh_dn_c,
                        sh_dn_s);
                    CUDA_CHECK(cudaGetLastError());
                }
            });
        };

        if (tokens == 1) {
            if constexpr (HasFusedQ8) {
                if (total_paths == 9) { launch_gu.template operator()<9, true>(); }
                else if (total_paths >= 6) { launch_gu.template operator()<8, true>(); }
                else { launch_gu.template operator()<4, true>(); }
                if (total_paths == 9) { launch_dn.template operator()<1, 9, true>(); }
                else { launch_dn.template operator()<1, 8, true>(); }
            } else {
                if (total_paths >= 6) { launch_gu.template operator()<8, true>(); }
                else { launch_gu.template operator()<4, true>(); }
                launch_dn.template operator()<1, 8, true>();
            }
            return;
        }

        if constexpr (HasFusedQ8) {
            if ((total_paths % 3) == 0) { launch_gu.template operator()<3, false>(); }
            else { launch_gu.template operator()<4, false>(); }
            if (tokens <= 2) {
                if (total_paths == 9) { launch_dn.template operator()<1, 9, false>(); }
                else { launch_dn.template operator()<1, 8, false>(); }
            } else {
                if (total_paths == 9) { launch_dn.template operator()<2, 9, false>(); }
                else { launch_dn.template operator()<2, 8, false>(); }
            }
        } else {
            launch_gu.template operator()<4, false>();
            if (tokens <= 2) { launch_dn.template operator()<1, 8, false>(); }
            else { launch_dn.template operator()<2, 8, false>(); }
        }
    };

    if (has_fused) { run_all.template operator()<true>(); }
    else { run_all.template operator()<false>(); }
}

void launch_int_shared_decode_internal(const __nv_bfloat16* x, std::int32_t tokens,
                                       const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                       DeviceValidity validity, float* mid_fp32,
                                       __nv_bfloat16* out_bf16, cudaStream_t stream) {
    const auto* gu_c = reinterpret_cast<const std::uint8_t*>(weights.gate_up.qdata);
    const auto* gu_h = reinterpret_cast<const std::uint8_t*>(weights.gate_up.qhigh);
    const auto* gu_s = reinterpret_cast<const std::uint8_t*>(weights.gate_up.scales);
    const dim3 gu_grid((spec.intermediate + 3) / 4, tokens);
    dispatch_int_qtype(spec.gate_up_qtype, [&]<QType Q>() {
        dispatch_moe_activation(spec.activation, [&](auto act) {
            int_shared_gate_up_decode_kernel<Q><<<gu_grid, 128, 0, stream>>>(
                x, gu_c, gu_h, gu_s, act, validity, mid_fp32, spec.hidden, spec.intermediate,
                tokens);
        });
    });
    CUDA_CHECK(cudaGetLastError());

    const auto* dn_c = reinterpret_cast<const std::uint8_t*>(weights.down.qdata);
    const auto* dn_h = reinterpret_cast<const std::uint8_t*>(weights.down.qhigh);
    const auto* dn_s = reinterpret_cast<const std::uint8_t*>(weights.down.scales);
    const dim3 dn_grid((spec.hidden + 3) / 4, tokens);
    dispatch_int_qtype(spec.down_qtype, [&]<QType Q>() {
        int_shared_down_decode_kernel<Q><<<dn_grid, 128, 0, stream>>>(
            mid_fp32, dn_c, dn_h, dn_s, validity, out_bf16, spec.hidden, spec.intermediate, tokens);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::moe
