#include "ops/shared/sm12x/moe/fp8/launch.h"

#include "ninfer/core/device.h"
#include "ninfer/core/pdl.cuh"
#include "ops/shared/cuda/primitives/convert.cuh"
#include "ops/shared/cuda/primitives/memory.cuh"
#include "ops/shared/cuda/primitives/quant/fp8.cuh"
#include "ops/shared/cuda/primitives/reduce.cuh"
#include "ops/shared/sm12x/moe/core/activation.cuh"
#include "ops/shared/sm12x/moe/core/expert_access.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {

__device__ __forceinline__ float dot4_fp8_f32(std::uint32_t packed, float x0, float x1, float x2,
                                              float x3) {
    const float2 p0 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(packed & 0xFFFFU));
    const float2 p1 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(packed >> 16));
    return fmaf(p1.y, x3, fmaf(p1.x, x2, fmaf(p0.y, x1, p0.x * x0)));
}

__device__ __forceinline__ float dot4_fp8_f32_f4(std::uint32_t packed, float4 xv) {
    return dot4_fp8_f32(packed, xv.x, xv.y, xv.z, xv.w);
}

__device__ __forceinline__ float dot16_fp8_f32_arr(uint4 c, const float (&xv)[16]) {
    float s = dot4_fp8_f32(c.x, xv[0], xv[1], xv[2], xv[3]);
    s += dot4_fp8_f32(c.y, xv[4], xv[5], xv[6], xv[7]);
    s += dot4_fp8_f32(c.z, xv[8], xv[9], xv[10], xv[11]);
    s += dot4_fp8_f32(c.w, xv[12], xv[13], xv[14], xv[15]);
    return s;
}

__device__ __forceinline__ void load_f32x16(const float* src, float (&xv)[16]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = common::load_vec<float4>(src + i * 4);
        xv[i * 4 + 0]  = v.x;
        xv[i * 4 + 1]  = v.y;
        xv[i * 4 + 2]  = v.z;
        xv[i * 4 + 3]  = v.w;
    }
}

template <Fp8ScaleMode Mode>
__device__ __forceinline__ float load_fp8_scale_g16(const std::byte* scales, std::int32_t row,
                                                    std::int32_t g16, std::int32_t k_dim) {
    if constexpr (Mode == Fp8ScaleMode::Block128Bf16) {
        const std::int32_t k_blks = (k_dim + 127) >> 7;
        const std::int64_t idx    = static_cast<std::int64_t>(row >> 7) * k_blks + (g16 >> 3);
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[idx]);
    } else if constexpr (Mode == Fp8ScaleMode::Block128Fp32) {
        const std::int32_t k_blks = (k_dim + 127) >> 7;
        const std::int64_t idx    = static_cast<std::int64_t>(row >> 7) * k_blks + (g16 >> 3);
        return reinterpret_cast<const float*>(scales)[idx];
    } else if constexpr (Mode == Fp8ScaleMode::Block64Bf16) {
        const std::int32_t k_blks = (k_dim + 63) >> 6;
        const std::int64_t idx    = static_cast<std::int64_t>(row >> 6) * k_blks + (g16 >> 2);
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[idx]);
    } else if constexpr (Mode == Fp8ScaleMode::RowBf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[row]);
    } else {
        const std::int32_t grps = k_dim >> 5;
        const std::int64_t idx  = static_cast<std::int64_t>(row) * grps + (g16 >> 1);
        return common::ue8m0_to_float(static_cast<std::uint8_t>(scales[idx]));
    }
}

// Warp dot product over 128-element blocks (each lane owns 4 contiguous elements -> 128B warp coalesced load!
// For Block128: ONE scale per 128 elements shared by all 32 lanes!
// For Block64:  TWO scales per 128 elements (lane < 16 vs lane >= 16)!
// For Mxfp8:    FOUR UE8M0 scales per 128 elements (1 per 8 lanes)!
// For RowBf16:  ONE scale applied ONCE at the end!)
template <Fp8ScaleMode Mode>
__device__ __forceinline__ void dot_two_rows_bf16_smem(const std::byte* codes,
                                                       const std::byte* scales, std::int32_t row0,
                                                       std::int32_t row1,
                                                       const __nv_bfloat16* s_x,
                                                       std::int32_t hidden, float& out0,
                                                       float& out1) {
    const int lane          = threadIdx.x & 31;
    const std::int32_t b128 = hidden >> 7;
    const auto* c0          = codes + static_cast<std::int64_t>(row0) * hidden;
    const auto* c1          = codes + static_cast<std::int64_t>(row1) * hidden;

    float a0 = 0.0F;
    float a1 = 0.0F;
    for (std::int32_t blk = 0; blk < b128; ++blk) {
        const std::int32_t k = (blk << 7) + (lane << 2);
        const uint2 xb       = common::load_vec<uint2>(s_x + k);
        const float2 f0      = common::bf16x2_bits_to_float2(xb.x);
        const float2 f1      = common::bf16x2_bits_to_float2(xb.y);
        const float4 xv      = make_float4(f0.x, f0.y, f1.x, f1.y);
        const unsigned w0    = common::load_vec<unsigned>(c0 + k);
        const unsigned w1    = common::load_vec<unsigned>(c1 + k);
        if constexpr (Mode == Fp8ScaleMode::Block128Bf16) {
            const float s0 = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(scales)[static_cast<std::int64_t>(row0 >> 7) * b128 + blk]);
            const float s1 = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(scales)[static_cast<std::int64_t>(row1 >> 7) * b128 + blk]);
            a0 = fmaf(dot4_fp8_f32_f4(w0, xv), s0, a0);
            a1 = fmaf(dot4_fp8_f32_f4(w1, xv), s1, a1);
        } else if constexpr (Mode == Fp8ScaleMode::Block128Fp32) {
            const float s0 =
                reinterpret_cast<const float*>(scales)[static_cast<std::int64_t>(row0 >> 7) * b128 + blk];
            const float s1 =
                reinterpret_cast<const float*>(scales)[static_cast<std::int64_t>(row1 >> 7) * b128 + blk];
            a0 = fmaf(dot4_fp8_f32_f4(w0, xv), s0, a0);
            a1 = fmaf(dot4_fp8_f32_f4(w1, xv), s1, a1);
        } else if constexpr (Mode == Fp8ScaleMode::Block64Bf16) {
            const std::int32_t k64 = (hidden + 63) >> 6;
            const std::int32_t g64 = (blk << 1) + (lane >> 4);
            const float s0 = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(scales)[static_cast<std::int64_t>(row0 >> 6) * k64 + g64]);
            const float s1 = __bfloat162float(
                reinterpret_cast<const __nv_bfloat16*>(scales)[static_cast<std::int64_t>(row1 >> 6) * k64 + g64]);
            a0 = fmaf(dot4_fp8_f32_f4(w0, xv), s0, a0);
            a1 = fmaf(dot4_fp8_f32_f4(w1, xv), s1, a1);
        } else if constexpr (Mode == Fp8ScaleMode::RowBf16) {
            a0 += dot4_fp8_f32_f4(w0, xv);
            a1 += dot4_fp8_f32_f4(w1, xv);
        } else {
            const std::int32_t grps = hidden >> 5;
            const std::int32_t g32  = (blk << 2) + (lane >> 3);
            const float s0 = common::ue8m0_to_float(
                static_cast<std::uint8_t>(scales[static_cast<std::int64_t>(row0) * grps + g32]));
            const float s1 = common::ue8m0_to_float(
                static_cast<std::uint8_t>(scales[static_cast<std::int64_t>(row1) * grps + g32]));
            a0 = fmaf(dot4_fp8_f32_f4(w0, xv), s0, a0);
            a1 = fmaf(dot4_fp8_f32_f4(w1, xv), s1, a1);
        }
    }
    // Tail when hidden % 128 != 0 (e.g., hidden % 64 == 0)
    const std::int32_t tail_k0 = b128 << 7;
    if (tail_k0 < hidden) {
        const std::int32_t k = tail_k0 + (lane << 2);
        if (k < hidden) {
            const uint2 xb    = common::load_vec<uint2>(s_x + k);
            const float2 f0   = common::bf16x2_bits_to_float2(xb.x);
            const float2 f1   = common::bf16x2_bits_to_float2(xb.y);
            const float4 xv   = make_float4(f0.x, f0.y, f1.x, f1.y);
            const unsigned w0 = common::load_vec<unsigned>(c0 + k);
            const unsigned w1 = common::load_vec<unsigned>(c1 + k);
            const float s0    = (Mode == Fp8ScaleMode::RowBf16)
                                    ? 1.0F
                                    : load_fp8_scale_g16<Mode>(scales, row0, k >> 4, hidden);
            const float s1    = (Mode == Fp8ScaleMode::RowBf16)
                                    ? 1.0F
                                    : load_fp8_scale_g16<Mode>(scales, row1, k >> 4, hidden);
            a0                = fmaf(dot4_fp8_f32_f4(w0, xv), s0, a0);
            a1                = fmaf(dot4_fp8_f32_f4(w1, xv), s1, a1);
        }
    }
    a0 = common::warp_reduce_sum(a0);
    a1 = common::warp_reduce_sum(a1);
    if constexpr (Mode == Fp8ScaleMode::RowBf16) {
        a0 *= __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[row0]);
        a1 *= __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[row1]);
    }
    out0 = a0;
    out1 = a1;
}

__device__ __forceinline__ void store_epilogue_elem(std::int64_t idx, float val,
                                                    const __nv_bfloat16* shared_out,
                                                    const float* shared_coeff, std::int32_t t,
                                                    const void* residual, void* out,
                                                    DType out_dtype, MoeEpilogue epilogue) {
    if (shared_out) {
        const float sh = __bfloat162float(shared_out[idx]);
        val += shared_coeff ? (sh * shared_coeff[t]) : sh;
    }
    if (epilogue == MoeEpilogue::AddResidual) {
        const void* rptr = residual ? residual : out;
        if (out_dtype == DType::BF16) {
            val += __bfloat162float(static_cast<const __nv_bfloat16*>(rptr)[idx]);
        } else {
            val += static_cast<const float*>(rptr)[idx];
        }
    }
    if (out_dtype == DType::BF16) {
        static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(val);
    } else {
        static_cast<float*>(out)[idx] = val;
    }
}

template <Fp8ScaleMode Mode, class Act>
__global__ __launch_bounds__(128, 10) void fp8_direct_gate_up_t1_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t top_k) {
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    const std::int32_t j = blockIdx.y;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (j >= top_k || i >= intermediate) { return; }
    if (!validity.is_valid(0, 1)) { return; }

    const std::int32_t e = route_ids[j];
    if (hit_counter.base && blockIdx.x == 0 && threadIdx.x == 0 && e >= 0) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects(e, 0)) { return; }
    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) {
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(j) * intermediate + i] = 0.0F; }
        return;
    }

    float g_acc = 0.0F, u_acc = 0.0F;
    dot_two_rows_bf16_smem<Mode>(mat.codes, mat.scales, i, intermediate + i, x, hidden, g_acc,
                                 u_acc);
    if (lane == 0) { mid_fp32[static_cast<std::int64_t>(j) * intermediate + i] = act(g_acc, u_acc); }
}

// SMEM-x Direct-Route FP8/MXFP8 GateUp:
// Caches x[t] ONCE in SMEM across `Paths` routes (8 at T=1, 4 at T>=2), 128B warp coalesced loads!
template <Fp8ScaleMode Mode, int Paths, bool UsePdl, class Act>
__global__ __launch_bounds__(Paths * 32, Paths == 8 ? 6 : 10) void fp8_direct_gate_up_smemx_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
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

    const __nv_bfloat16* xt = x + static_cast<std::int64_t>(t) * hidden;
    for (int v = tid; v < (hidden >> 3); v += Paths * 32) {
        common::store_vec(s_x + (v << 3), common::load_vec<uint4>(xt + (v << 3)));
    }
    __syncthreads();

    const std::int32_t j = jb + warp;
    if (j >= top_k) { return; }
    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (hit_counter.base && blockIdx.x == 0 && lane == 0 && e >= 0) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects(e, t)) { return; }
    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) {
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + i] = 0.0F; }
        return;
    }

    float g_acc = 0.0F, u_acc = 0.0F;
    dot_two_rows_bf16_smem<Mode>(mat.codes, mat.scales, i, intermediate + i, s_x, hidden, g_acc,
                                 u_acc);
    if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + i] = act(g_acc, u_acc); }
}

// Direct-Route Fused FP8/MXFP8 Down + Combine + Shared + Residual + Output:
// 128B warp coalesced loads (4 elems/lane), templated Fp8ScaleMode, optimal Rows!
template <Fp8ScaleMode Mode, int Rows, int kWarps, bool UsePdl>
__global__ __launch_bounds__(kWarps * 32, 4) void fp8_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView down_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    __shared__ float s_partial[kWarps][Rows];

    const std::int32_t t    = blockIdx.y;
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * Rows;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    if (t >= tokens) { return; }

    if (!validity.is_valid(t, tokens)) {
        if (threadIdx.x < Rows) {
            const std::int32_t hr = row0 + threadIdx.x;
            if (hr < hidden) {
                const std::int64_t idx = static_cast<std::int64_t>(t) * hidden + hr;
                float val              = 0.0F;
                if (epilogue == MoeEpilogue::AddResidual) {
                    const void* rptr = residual ? residual : out;
                    val              = (out_dtype == DType::BF16)
                                           ? __bfloat162float(static_cast<const __nv_bfloat16*>(rptr)[idx])
                                           : static_cast<const float*>(rptr)[idx];
                }
                if (out_dtype == DType::BF16) {
                    static_cast<__nv_bfloat16*>(out)[idx] = __float2bfloat16_rn(val);
                } else {
                    static_cast<float*>(out)[idx] = val;
                }
            }
        }
        return;
    }

    const std::int32_t b128 = intermediate >> 7;
    const std::int32_t k64  = (intermediate + 63) >> 6;
    const std::int32_t grps = intermediate >> 5;
    float total[Rows]       = {};

    for (std::int32_t j = warp; j < top_k; j += kWarps) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(down_bank, e);
        if (!mat.valid) { continue; }

        const float* mt   = mid_fp32 + static_cast<std::int64_t>(a) * intermediate;
        const float coeff = route_weights[a];
        float acc[Rows]   = {};

        for (std::int32_t blk = 0; blk < b128; ++blk) {
            const std::int32_t k = (blk << 7) + (lane << 2);
            const float4 xv      = common::load_vec<float4>(mt + k);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                const unsigned wc =
                    common::load_vec<unsigned>(mat.codes + static_cast<std::int64_t>(hr) * intermediate + k);
                if constexpr (Mode == Fp8ScaleMode::Block128Bf16) {
                    const float ws = __bfloat162float(
                        reinterpret_cast<const __nv_bfloat16*>(mat.scales)[static_cast<std::int64_t>(hr >> 7) * b128 + blk]);
                    acc[r] = fmaf(dot4_fp8_f32_f4(wc, xv), ws, acc[r]);
                } else if constexpr (Mode == Fp8ScaleMode::Block128Fp32) {
                    const float ws =
                        reinterpret_cast<const float*>(mat.scales)[static_cast<std::int64_t>(hr >> 7) * b128 + blk];
                    acc[r] = fmaf(dot4_fp8_f32_f4(wc, xv), ws, acc[r]);
                } else if constexpr (Mode == Fp8ScaleMode::Block64Bf16) {
                    const std::int32_t g64 = (blk << 1) + (lane >> 4);
                    const float ws = __bfloat162float(
                        reinterpret_cast<const __nv_bfloat16*>(mat.scales)[static_cast<std::int64_t>(hr >> 6) * k64 + g64]);
                    acc[r] = fmaf(dot4_fp8_f32_f4(wc, xv), ws, acc[r]);
                } else if constexpr (Mode == Fp8ScaleMode::RowBf16) {
                    acc[r] += dot4_fp8_f32_f4(wc, xv);
                } else {
                    const std::int32_t g32 = (blk << 2) + (lane >> 3);
                    const float ws = common::ue8m0_to_float(
                        static_cast<std::uint8_t>(mat.scales[static_cast<std::int64_t>(hr) * grps + g32]));
                    acc[r] = fmaf(dot4_fp8_f32_f4(wc, xv), ws, acc[r]);
                }
            }
        }
        const std::int32_t tail_k0 = b128 << 7;
        if (tail_k0 < intermediate) {
            const std::int32_t k = tail_k0 + (lane << 2);
            if (k < intermediate) {
                const float4 xv = common::load_vec<float4>(mt + k);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                    const unsigned wc =
                        common::load_vec<unsigned>(mat.codes + static_cast<std::int64_t>(hr) * intermediate + k);
                    const float ws = (Mode == Fp8ScaleMode::RowBf16)
                                         ? 1.0F
                                         : load_fp8_scale_g16<Mode>(mat.scales, hr, k >> 4, intermediate);
                    acc[r] = fmaf(dot4_fp8_f32_f4(wc, xv), ws, acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float dot = common::warp_reduce_sum(acc[r]);
            if constexpr (Mode == Fp8ScaleMode::RowBf16) {
                const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                dot *= __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[hr]);
            }
            if (lane == 0) { total[r] = fmaf(dot, coeff, total[r]); }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) { s_partial[warp][r] = total[r]; }
    }
    __syncthreads();

    if (threadIdx.x < Rows) {
        const std::int32_t hr = row0 + threadIdx.x;
        if (hr < hidden) {
            float sum = 0.0F;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) { sum += s_partial[w][threadIdx.x]; }
            const std::int64_t idx = static_cast<std::int64_t>(t) * hidden + hr;
            store_epilogue_elem(idx, sum, shared_out, shared_coeff, t, residual, out, out_dtype,
                                epilogue);
        }
    }
}

template <Fp8ScaleMode Mode, class Act>
__global__ __launch_bounds__(128, 8) void fp8_shared_decode_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_single, DeviceValidity validity,
    Act act, float* __restrict__ mid_fp32, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    const std::int32_t t = blockIdx.y;
    if (t >= tokens || !validity.is_valid(t, tokens)) { return; }
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row0 >= intermediate) { return; }

    const auto mat = resolve_expert_matrix(gu_single, 0);
    const auto* xt = x + static_cast<std::int64_t>(t) * hidden;
    float ga = 0.0F, ua = 0.0F;
    dot_two_rows_bf16_smem<Mode>(mat.codes, mat.scales, row0, intermediate + row0, xt, hidden, ga,
                                 ua);
    if (lane == 0) { mid_fp32[static_cast<std::int64_t>(t) * intermediate + row0] = act(ga, ua); }
}

template <Fp8ScaleMode Mode>
__global__ __launch_bounds__(128, 8) void fp8_shared_decode_down_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_single, DeviceValidity validity,
    __nv_bfloat16* __restrict__ out_bf16, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    const std::int32_t t  = blockIdx.y;
    const int warp        = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const std::int32_t hr = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (t >= tokens || hr >= hidden) { return; }
    if (!validity.is_valid(t, tokens)) {
        if (lane == 0) {
            out_bf16[static_cast<std::int64_t>(t) * hidden + hr] = __float2bfloat16_rn(0.0F);
        }
        return;
    }

    const auto mat          = resolve_expert_matrix(dn_single, 0);
    const float* mt         = mid_fp32 + static_cast<std::int64_t>(t) * intermediate;
    const std::int32_t g16s = intermediate >> 4;
    float acc               = 0.0F;
    for (std::int32_t g = lane; g < g16s; g += 32) {
        float xv[16];
        load_f32x16(mt + (g << 4), xv);
        const uint4 wc = common::load_vec<uint4>(
            mat.codes + static_cast<std::int64_t>(hr) * intermediate + (g << 4));
        const float ws = (Mode == Fp8ScaleMode::RowBf16)
                             ? 1.0F
                             : load_fp8_scale_g16<Mode>(mat.scales, hr, g, intermediate);
        acc            = fmaf(ws, dot16_fp8_f32_arr(wc, xv), acc);
    }
    acc = common::warp_reduce_sum(acc);
    if constexpr (Mode == Fp8ScaleMode::RowBf16) {
        acc *= __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[hr]);
    }
    if (lane == 0) { out_bf16[static_cast<std::int64_t>(t) * hidden + hr] = __float2bfloat16_rn(acc); }
}

template <class Fn>
void dispatch_fp8_mode(Fp8ScaleMode m, Fn&& fn) {
    switch (m) {
    case Fp8ScaleMode::Block128Bf16: fn.template operator()<Fp8ScaleMode::Block128Bf16>(); break;
    case Fp8ScaleMode::Block128Fp32: fn.template operator()<Fp8ScaleMode::Block128Fp32>(); break;
    case Fp8ScaleMode::Block64Bf16: fn.template operator()<Fp8ScaleMode::Block64Bf16>(); break;
    case Fp8ScaleMode::RowBf16: fn.template operator()<Fp8ScaleMode::RowBf16>(); break;
    case Fp8ScaleMode::Mxfp8: fn.template operator()<Fp8ScaleMode::Mxfp8>(); break;
    }
}

} // namespace

void launch_fp8_direct_decode(const __nv_bfloat16* x, std::int32_t tokens,
                              const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                              const std::int32_t* route_ids, const float* route_weights,
                              DeviceSubset subset, DeviceValidity validity,
                              MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                              const float* shared_coeff, const void* residual, void* out,
                              DType out_dtype, MoeEpilogue epilogue, float* mid_fp32,
                              cudaStream_t stream) {
    const std::int32_t H     = spec.ffn.hidden;
    const std::int32_t I     = spec.ffn.intermediate;
    const std::int32_t K     = spec.top_k;
    const Fp8ScaleMode gu_m  = fp8_scale_mode_from_qtype(spec.ffn.gate_up_qtype);
    const Fp8ScaleMode dn_m  = fp8_scale_mode_from_qtype(spec.ffn.down_qtype);
    const std::size_t smem_x = static_cast<std::size_t>(H) * sizeof(__nv_bfloat16);

    if (tokens == 1) {
        const dim3 gu_grid((I + 3) / 4, K, 1);
        dispatch_fp8_mode(gu_m, [&]<Fp8ScaleMode M>() {
            dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
                fp8_direct_gate_up_t1_kernel<M><<<gu_grid, 128, 0, stream>>>(
                    x, bank.gate_up, route_ids, subset, validity, hit_counter, act, mid_fp32, H, I,
                    K);
            });
        });
        CUDA_CHECK(cudaGetLastError());

        const dim3 dn_grid(H, 1);
        dispatch_fp8_mode(dn_m, [&]<Fp8ScaleMode M>() {
            if (K > 8 && K <= 10) {
                CUDA_CHECK(pdl::launch_dependent(
                    pdl::LaunchConfig{dn_grid, dim3(320), 0, stream},
                    fp8_direct_down_fused_kernel<M, 1, 10, true>, mid_fp32, bank.down, route_ids,
                    route_weights, subset, validity, shared_out, shared_coeff, residual, out,
                    out_dtype, epilogue, H, I, tokens, K));
            } else {
                CUDA_CHECK(pdl::launch_dependent(
                    pdl::LaunchConfig{dn_grid, dim3(256), 0, stream},
                    fp8_direct_down_fused_kernel<M, 1, 8, true>, mid_fp32, bank.down, route_ids,
                    route_weights, subset, validity, shared_out, shared_coeff, residual, out,
                    out_dtype, epilogue, H, I, tokens, K));
            }
        });
        return;
    }

    const dim3 gu_grid(I, (K + 3) / 4, tokens);
    dispatch_fp8_mode(gu_m, [&]<Fp8ScaleMode M>() {
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            fp8_direct_gate_up_smemx_kernel<M, 4, false><<<gu_grid, 128, smem_x, stream>>>(
                x, bank.gate_up, route_ids, subset, validity, hit_counter, act, mid_fp32, H, I,
                tokens, K);
        });
    });
    CUDA_CHECK(cudaGetLastError());

    auto launch_dn = [&]<int Rows>() {
        const dim3 dn_grid((H + Rows - 1) / Rows, tokens);
        dispatch_fp8_mode(dn_m, [&]<Fp8ScaleMode M>() {
            if (K > 8 && K <= 10) {
                fp8_direct_down_fused_kernel<M, Rows, 10, false><<<dn_grid, 320, 0, stream>>>(
                    mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
                    shared_coeff, residual, out, out_dtype, epilogue, H, I, tokens, K);
            } else {
                fp8_direct_down_fused_kernel<M, Rows, 8, false><<<dn_grid, 256, 0, stream>>>(
                    mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
                    shared_coeff, residual, out, out_dtype, epilogue, H, I, tokens, K);
            }
        });
        CUDA_CHECK(cudaGetLastError());
    };
    if (tokens <= 2) { launch_dn.template operator()<2>(); }
    else { launch_dn.template operator()<4>(); }
}

void launch_fp8_shared_decode_internal(const __nv_bfloat16* x, std::int32_t tokens,
                                       const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                       DeviceValidity validity, float* mid_fp32,
                                       __nv_bfloat16* out_bf16, cudaStream_t stream) {
    const std::int32_t H    = spec.hidden;
    const std::int32_t I    = spec.intermediate;
    const auto gu_view      = single_weight_as_expert_view(weights.gate_up);
    const auto dn_view      = single_weight_as_expert_view(weights.down);
    const Fp8ScaleMode gu_m = fp8_scale_mode_from_qtype(spec.gate_up_qtype);
    const Fp8ScaleMode dn_m = fp8_scale_mode_from_qtype(spec.down_qtype);

    const dim3 gu_grid((I + 3) / 4, tokens);
    dispatch_fp8_mode(gu_m, [&]<Fp8ScaleMode M>() {
        dispatch_moe_activation(spec.activation, [&](auto act) {
            fp8_shared_decode_gate_up_kernel<M><<<gu_grid, 128, 0, stream>>>(
                x, gu_view, validity, act, mid_fp32, H, I, tokens);
        });
    });
    CUDA_CHECK(cudaGetLastError());

    const dim3 dn_grid((H + 3) / 4, tokens);
    dispatch_fp8_mode(dn_m, [&]<Fp8ScaleMode M>() {
        fp8_shared_decode_down_kernel<M><<<dn_grid, 128, 0, stream>>>(
            mid_fp32, dn_view, validity, out_bf16, H, I, tokens);
    });
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::sm12x::moe
