#include "shared/sm12x/moe/fp8/launch.h"

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/moe/core/expert_access.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {

__device__ __forceinline__ unsigned ld_cg_u32(const void* ptr) {
    unsigned v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float dot4_fp8_f32(std::uint32_t packed, float x0, float x1, float x2,
                                              float x3) {
    const float2 p0 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(packed & 0xFFFFU));
    const float2 p1 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(packed >> 16));
    return fmaf(p1.y, x3, fmaf(p1.x, x2, fmaf(p0.y, x1, p0.x * x0)));
}

__device__ __forceinline__ float dot4_fp8_f32_f4(std::uint32_t packed, float4 xv) {
    return dot4_fp8_f32(packed, xv.x, xv.y, xv.z, xv.w);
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
        const unsigned w0    = ld_cg_u32(c0 + k);
        const unsigned w1    = ld_cg_u32(c1 + k);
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

template <Fp8ScaleMode Mode, bool UsePdl, class Act>
__global__ __launch_bounds__(128, 10) void fp8_direct_gate_up_direct_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    const std::int32_t t = blockIdx.z;
    const std::int32_t j = blockIdx.y;
    const int warp       = threadIdx.x >> 5;
    const int lane       = threadIdx.x & 31;
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    observe_route_tokens(route_ids, tokens, top_k, validity, hit_counter);
    if (t >= tokens || j >= top_k || i >= intermediate) { return; }
    if (!validity.is_valid(t, tokens)) { return; }

    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (hit_counter.base && blockIdx.x == 0 && threadIdx.x == 0) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects_valid(e, t)) { return; }
    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) {
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + i] = 0.0F; }
        return;
    }

    const __nv_bfloat16* xt = x + static_cast<std::int64_t>(t) * hidden;
    float g_acc = 0.0F, u_acc = 0.0F;
    dot_two_rows_bf16_smem<Mode>(mat.codes, mat.scales, i, intermediate + i, xt, hidden, g_acc,
                                 u_acc);
    if (lane == 0) { mid_fp32[static_cast<std::int64_t>(a) * intermediate + i] = act(g_acc, u_acc); }
    if constexpr (UsePdl) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
}

// Direct-Route Fused FP8/MXFP8 Down + Combine + Shared + Residual + Output:
// 128B warp coalesced loads (4 elems/lane), PDL weight prefetch, burst-loaded Rows=4, hoisted block scale!
template <Fp8ScaleMode Mode, int Rows, int kWarps, bool UsePdl>
__global__ __launch_bounds__(kWarps * 32, (kWarps > 8) ? 2 : 4) void fp8_direct_down_fused_kernel(
    const float* mid_fp32, ExpertMatrixDeviceView down_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual,
    void* __restrict__ out, DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden,
    std::int32_t intermediate, std::int32_t tokens, std::int32_t top_k) {
    __shared__ float s_partial[kWarps][Rows];

    const std::int32_t t    = blockIdx.y;
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * Rows;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    if (t >= tokens) { return; }

    const std::int32_t b128 = intermediate >> 7;
    const std::int32_t k64  = (intermediate + 63) >> 6;
    const std::int32_t grps = intermediate >> 5;

    // Prefetch first expert's initial blk=0 down-weight burst BEFORE waiting on GateUp PDL!
    unsigned wc_pref[Rows]{};
    bool has_pref = false;
    if constexpr (UsePdl) {
        if (validity.is_valid(t, tokens) && warp < top_k && b128 > 0) {
            const std::int32_t a0 = t * top_k + warp;
            const std::int32_t e0 = route_ids[a0];
            if (subset.selects(e0, t)) {
                const auto m0 = resolve_expert_matrix(down_bank, e0);
                if (m0.valid) {
                    const std::int32_t k0 = lane << 2;
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                        wc_pref[r] =
                            ld_cg_u32(m0.codes + static_cast<std::int64_t>(hr) * intermediate + k0);
                    }
                    has_pref = true;
                }
            }
        }
        pdl::wait_for_dependencies();
    }

    if (!validity.is_valid(t, tokens)) {
        store_inactive_tile<Rows>(t, hidden, residual, out, out_dtype, epilogue);
        return;
    }

    const bool same_b128 = ((row0 >> 7) == ((min(row0 + Rows - 1, hidden - 1)) >> 7));
    const bool same_b64  = ((row0 >> 6) == ((min(row0 + Rows - 1, hidden - 1)) >> 6));
    float total[Rows]    = {};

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
            unsigned wc[Rows];
            if constexpr (UsePdl) {
                if (has_pref && j == warp && blk == 0) {
#pragma unroll
                    for (int r = 0; r < Rows; ++r) { wc[r] = wc_pref[r]; }
                } else {
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                        wc[r] = ld_cg_u32(mat.codes + static_cast<std::int64_t>(hr) * intermediate + k);
                    }
                }
            } else {
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                    wc[r] = ld_cg_u32(mat.codes + static_cast<std::int64_t>(hr) * intermediate + k);
                }
            }

            if constexpr (Mode == Fp8ScaleMode::Block128Bf16) {
                if (same_b128) {
                    const float ws = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                        mat.scales)[static_cast<std::int64_t>(row0 >> 7) * b128 + blk]);
#pragma unroll
                    for (int r = 0; r < Rows; ++r) { acc[r] = fmaf(dot4_fp8_f32_f4(wc[r], xv), ws, acc[r]); }
                } else {
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                        const float ws = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                            mat.scales)[static_cast<std::int64_t>(hr >> 7) * b128 + blk]);
                        acc[r] = fmaf(dot4_fp8_f32_f4(wc[r], xv), ws, acc[r]);
                    }
                }
            } else if constexpr (Mode == Fp8ScaleMode::Block128Fp32) {
                if (same_b128) {
                    const float ws = reinterpret_cast<const float*>(
                        mat.scales)[static_cast<std::int64_t>(row0 >> 7) * b128 + blk];
#pragma unroll
                    for (int r = 0; r < Rows; ++r) { acc[r] = fmaf(dot4_fp8_f32_f4(wc[r], xv), ws, acc[r]); }
                } else {
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                        const float ws = reinterpret_cast<const float*>(
                            mat.scales)[static_cast<std::int64_t>(hr >> 7) * b128 + blk];
                        acc[r] = fmaf(dot4_fp8_f32_f4(wc[r], xv), ws, acc[r]);
                    }
                }
            } else if constexpr (Mode == Fp8ScaleMode::Block64Bf16) {
                const std::int32_t g64 = (blk << 1) + (lane >> 4);
                if (same_b64) {
                    const float ws = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                        mat.scales)[static_cast<std::int64_t>(row0 >> 6) * k64 + g64]);
#pragma unroll
                    for (int r = 0; r < Rows; ++r) { acc[r] = fmaf(dot4_fp8_f32_f4(wc[r], xv), ws, acc[r]); }
                } else {
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                        const float ws = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                            mat.scales)[static_cast<std::int64_t>(hr >> 6) * k64 + g64]);
                        acc[r] = fmaf(dot4_fp8_f32_f4(wc[r], xv), ws, acc[r]);
                    }
                }
            } else if constexpr (Mode == Fp8ScaleMode::RowBf16) {
#pragma unroll
                for (int r = 0; r < Rows; ++r) { acc[r] += dot4_fp8_f32_f4(wc[r], xv); }
            } else {
                const std::int32_t g32 = (blk << 2) + (lane >> 3);
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const std::int32_t hr = (row0 + r < hidden) ? (row0 + r) : (hidden - 1);
                    const float ws = common::ue8m0_to_float(static_cast<std::uint8_t>(
                        mat.scales[static_cast<std::int64_t>(hr) * grps + g32]));
                    acc[r] = fmaf(dot4_fp8_f32_f4(wc[r], xv), ws, acc[r]);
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
                        ld_cg_u32(mat.codes + static_cast<std::int64_t>(hr) * intermediate + k);
                    const float ws = (Mode == Fp8ScaleMode::RowBf16)
                                         ? 1.0F
                                         : load_fp8_scale_g16<Mode>(mat.scales, hr, k >> 4,
                                                                    intermediate);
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

template <Fp8ScaleMode Mode, int MaxT, class Act>
__global__ __launch_bounds__(128, (MaxT >= 8) ? 4 : 8) void fp8_shared_decode_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_single, DeviceValidity validity,
    Act act, float* __restrict__ mid_fp32, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    const std::int32_t t0    = static_cast<std::int32_t>(blockIdx.y) * MaxT;
    const std::int32_t count = min(MaxT, tokens - t0);
    if (count <= 0) { return; }
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row0 >= intermediate) { return; }

    const auto mat = resolve_expert_matrix(gu_single, 0);
    if constexpr (MaxT == 1) {
        if (!validity.is_valid(t0, tokens)) { return; }
        const auto* xt = x + static_cast<std::int64_t>(t0) * hidden;
        float ga = 0.0F, ua = 0.0F;
        dot_two_rows_bf16_smem<Mode>(mat.codes, mat.scales, row0, intermediate + row0, xt, hidden,
                                     ga, ua);
        if (lane == 0) { mid_fp32[static_cast<std::int64_t>(t0) * intermediate + row0] = act(ga, ua); }
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    } else {
        bool tok_ok[MaxT];
#pragma unroll
        for (int c = 0; c < MaxT; ++c) { tok_ok[c] = (c < count) && validity.is_valid(t0 + c, tokens); }

        const std::int32_t b128 = hidden >> 7;
        const auto* c0          = mat.codes + static_cast<std::int64_t>(row0) * hidden;
        const auto* c1          = mat.codes + static_cast<std::int64_t>(row0 + intermediate) * hidden;
        float ga[MaxT]{}, ua[MaxT]{};

        for (std::int32_t blk = 0; blk < b128; ++blk) {
            const std::int32_t k = (blk << 7) + (lane << 2);
            const unsigned w0    = ld_cg_u32(c0 + k);
            const unsigned w1    = ld_cg_u32(c1 + k);
            const float2 g0      = common::fp8_code2_to_float2(static_cast<std::uint16_t>(w0 & 0xFFFFU));
            const float2 g1      = common::fp8_code2_to_float2(static_cast<std::uint16_t>(w0 >> 16));
            const float2 u0      = common::fp8_code2_to_float2(static_cast<std::uint16_t>(w1 & 0xFFFFU));
            const float2 u1      = common::fp8_code2_to_float2(static_cast<std::uint16_t>(w1 >> 16));
            float s0 = 1.0F, s1 = 1.0F;
            if constexpr (Mode == Fp8ScaleMode::Block128Bf16) {
                s0 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                    mat.scales)[static_cast<std::int64_t>(row0 >> 7) * b128 + blk]);
                s1 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                    mat.scales)[static_cast<std::int64_t>((row0 + intermediate) >> 7) * b128 + blk]);
            } else if constexpr (Mode == Fp8ScaleMode::Block128Fp32) {
                s0 = reinterpret_cast<const float*>(
                    mat.scales)[static_cast<std::int64_t>(row0 >> 7) * b128 + blk];
                s1 = reinterpret_cast<const float*>(
                    mat.scales)[static_cast<std::int64_t>((row0 + intermediate) >> 7) * b128 + blk];
            } else if constexpr (Mode == Fp8ScaleMode::Block64Bf16) {
                const std::int32_t k64 = (hidden + 63) >> 6;
                const std::int32_t g64 = (blk << 1) + (lane >> 4);
                s0 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                    mat.scales)[static_cast<std::int64_t>(row0 >> 6) * k64 + g64]);
                s1 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(
                    mat.scales)[static_cast<std::int64_t>((row0 + intermediate) >> 6) * k64 + g64]);
            } else if constexpr (Mode == Fp8ScaleMode::Mxfp8) {
                const std::int32_t grps = hidden >> 5;
                const std::int32_t g32  = (blk << 2) + (lane >> 3);
                s0 = common::ue8m0_to_float(
                    static_cast<std::uint8_t>(mat.scales[static_cast<std::int64_t>(row0) * grps + g32]));
                s1 = common::ue8m0_to_float(static_cast<std::uint8_t>(
                    mat.scales[static_cast<std::int64_t>(row0 + intermediate) * grps + g32]));
            }
#pragma unroll
            for (int c = 0; c < MaxT; ++c) {
                if (tok_ok[c]) {
                    const uint2 xb  = common::load_vec<uint2>(x + static_cast<std::int64_t>(t0 + c) * hidden + k);
                    const float2 f0 = common::bf16x2_bits_to_float2(xb.x);
                    const float2 f1 = common::bf16x2_bits_to_float2(xb.y);
                    const float dg  = fmaf(g1.y, f1.y, fmaf(g1.x, f1.x, fmaf(g0.y, f0.y, g0.x * f0.x)));
                    const float du  = fmaf(u1.y, f1.y, fmaf(u1.x, f1.x, fmaf(u0.y, f0.y, u0.x * f0.x)));
                    if constexpr (Mode == Fp8ScaleMode::RowBf16) {
                        ga[c] += dg;
                        ua[c] += du;
                    } else {
                        ga[c] = fmaf(dg, s0, ga[c]);
                        ua[c] = fmaf(du, s1, ua[c]);
                    }
                }
            }
        }
        const std::int32_t tail_k0 = b128 << 7;
        if (tail_k0 < hidden) {
            const std::int32_t k = tail_k0 + (lane << 2);
            if (k < hidden) {
                const unsigned w0 = common::load_vec<unsigned>(c0 + k);
                const unsigned w1 = common::load_vec<unsigned>(c1 + k);
                const float s0    = (Mode == Fp8ScaleMode::RowBf16)
                                        ? 1.0F
                                        : load_fp8_scale_g16<Mode>(mat.scales, row0, k >> 4, hidden);
                const float s1    = (Mode == Fp8ScaleMode::RowBf16)
                                        ? 1.0F
                                        : load_fp8_scale_g16<Mode>(mat.scales, row0 + intermediate, k >> 4, hidden);
#pragma unroll
                for (int c = 0; c < MaxT; ++c) {
                    if (tok_ok[c]) {
                        const uint2 xb  = common::load_vec<uint2>(x + static_cast<std::int64_t>(t0 + c) * hidden + k);
                        const float2 f0 = common::bf16x2_bits_to_float2(xb.x);
                        const float2 f1 = common::bf16x2_bits_to_float2(xb.y);
                        const float4 xv = make_float4(f0.x, f0.y, f1.x, f1.y);
                        ga[c]           = fmaf(dot4_fp8_f32_f4(w0, xv), s0, ga[c]);
                        ua[c]           = fmaf(dot4_fp8_f32_f4(w1, xv), s1, ua[c]);
                    }
                }
            }
        }
        float rs0 = 1.0F, rs1 = 1.0F;
        if constexpr (Mode == Fp8ScaleMode::RowBf16) {
            rs0 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[row0]);
            rs1 = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[row0 + intermediate]);
        }
#pragma unroll
        for (int c = 0; c < MaxT; ++c) {
            if (tok_ok[c]) {
                const float gs = common::warp_reduce_sum(ga[c]) * rs0;
                const float us = common::warp_reduce_sum(ua[c]) * rs1;
                if (lane == 0) {
                    mid_fp32[static_cast<std::int64_t>(t0 + c) * intermediate + row0] = act(gs, us);
                }
            }
        }
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
}

template <Fp8ScaleMode Mode, int MaxT>
__global__ __launch_bounds__(128, (MaxT >= 8) ? 4 : 8) void fp8_shared_decode_down_kernel(
    const float* mid_fp32, ExpertMatrixDeviceView dn_single, DeviceValidity validity,
    __nv_bfloat16* __restrict__ out_bf16, std::int32_t hidden, std::int32_t intermediate,
    std::int32_t tokens) {
    const std::int32_t t0    = static_cast<std::int32_t>(blockIdx.y) * MaxT;
    const std::int32_t count = min(MaxT, tokens - t0);
    if (count <= 0) { return; }
    const int warp        = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const std::int32_t hr = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (hr >= hidden) { return; }

    const auto mat          = resolve_expert_matrix(dn_single, 0);
    const std::int32_t g16s = intermediate >> 4;
    uint4 wc_pref{};
    if (lane < g16s) {
        wc_pref = common::load_vec<uint4>(
            mat.codes + static_cast<std::int64_t>(hr) * intermediate + (lane << 4));
    }
    pdl::wait_for_dependencies();

    bool tok_ok[MaxT];
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        tok_ok[c] = (c < count) && validity.is_valid(t0 + c, tokens);
        if (c < count && !tok_ok[c] && lane == 0) {
            out_bf16[static_cast<std::int64_t>(t0 + c) * hidden + hr] = __float2bfloat16_rn(0.0F);
        }
    }

    float acc[MaxT]{};
    for (std::int32_t g = lane; g < g16s; g += 32) {
        const uint4 wc = (g == lane)
                             ? wc_pref
                             : common::load_vec<uint4>(
                                   mat.codes + static_cast<std::int64_t>(hr) * intermediate + (g << 4));
        const float ws = (Mode == Fp8ScaleMode::RowBf16)
                             ? 1.0F
                             : load_fp8_scale_g16<Mode>(mat.scales, hr, g, intermediate);
        const unsigned cw[4] = {wc.x, wc.y, wc.z, wc.w};
        float wf[16];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 p0 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(cw[i] & 0xFFFFU));
            const float2 p1 = common::fp8_code2_to_float2(static_cast<std::uint16_t>(cw[i] >> 16));
            wf[i * 4 + 0]   = p0.x;
            wf[i * 4 + 1]   = p0.y;
            wf[i * 4 + 2]   = p1.x;
            wf[i * 4 + 3]   = p1.y;
        }
#pragma unroll
        for (int c = 0; c < MaxT; ++c) {
            if (tok_ok[c]) {
                float xv[16];
                load_f32x16(mid_fp32 + static_cast<std::int64_t>(t0 + c) * intermediate + (g << 4), xv);
                float d = 0.0F;
#pragma unroll
                for (int i = 0; i < 16; ++i) { d = fmaf(wf[i], xv[i], d); }
                if constexpr (Mode == Fp8ScaleMode::RowBf16) { acc[c] += d; }
                else { acc[c] = fmaf(ws, d, acc[c]); }
            }
        }
    }
    const float rscale = (Mode == Fp8ScaleMode::RowBf16)
                             ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(mat.scales)[hr])
                             : 1.0F;
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        if (tok_ok[c]) {
            const float s = common::warp_reduce_sum(acc[c]) * rscale;
            if (lane == 0) {
                out_bf16[static_cast<std::int64_t>(t0 + c) * hidden + hr] = __float2bfloat16_rn(s);
            }
        }
    }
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

// A route is unique within its token. A match across the two tokens
// can therefore share a single pass over an expert's weights.
struct PairJob {
    int expert, slot, mate;
};

struct PairRoutes {
    PairJob jobs[32];
    int size;

    __device__ void collect(const int* ids, int k, DeviceSubset subset, DeviceValidity valid,
                            MoeHitCounter hits = {}) {
        const int a = threadIdx.x;
        if (a >= 32) return;
        const int token = a >= k;
        const int e     = a < 2 * k && valid.is_valid(token, 2) ? ids[a] : -1;
        const bool live = subset.valid_route(e);
        if (hits.base && !blockIdx.x && live) {
            const auto offset = hits.bank_dev ? (*hits.bank_dev & 1U) * hits.bank_stride : 0U;
            atomicAdd(hits.base + offset + e, 1U);
        }
        const bool selected   = live && subset.selects_valid(e, token);
        const unsigned group  = __match_any_sync(0xffffffffU, selected ? e : -1);
        const bool owner      = selected && __ffs(group) == a + 1;
        const unsigned owners = __ballot_sync(0xffffffffU, owner);
        if (!a) size = __popc(owners);
        if (owner) {
            const unsigned bit               = 1U << a;
            jobs[__popc(owners & (bit - 1))] = {e, a, __ffs(group ^ bit) - 1};
        }
    }
};

__device__ __forceinline__ float4 load_pair_input(const __nv_bfloat16* x) {
    const auto bits = common::load_vec<uint2>(x);
    const float2 a  = common::bf16x2_bits_to_float2(bits.x);
    const float2 b  = common::bf16x2_bits_to_float2(bits.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

template <bool Paired, class Act>
__device__ __forceinline__ void pair_gate_rows(const __nv_bfloat16* x, ExpertMatrixDeviceView bank,
                                               PairJob job, Act act, float* mid, int h, int i,
                                               int k, int row) {
    const int lane = threadIdx.x % 32;
    const auto w   = resolve_expert_matrix(bank, job.expert);
    if (!w.valid) {
        if (!lane) {
            mid[std::int64_t(job.slot) * i + row] = 0.F;
            if constexpr (Paired) mid[std::int64_t(job.mate) * i + row] = 0.F;
        }
        return;
    }
    const auto* first = x + (job.slot >= k ? h : 0);
    const auto* gate  = w.codes + std::int64_t(row) * h;
    const auto* up    = gate + std::int64_t(i) * h;
    const int blocks  = h / 128;
    const auto* gs    = reinterpret_cast<const __nv_bfloat16*>(w.scales) + (row / 128) * blocks;
    const auto* us    = gs + (i / 128) * blocks;
    float g = 0.F, u = 0.F, mg = 0.F, mu = 0.F;
#pragma unroll 4
    for (int b = 0; b < blocks; ++b) {
        const int col  = b * 128 + 4 * lane;
        const auto a   = load_pair_input(first + col);
        const auto gw  = common::load_vec<unsigned>(gate + col);
        const auto uw  = common::load_vec<unsigned>(up + col);
        const float sg = __bfloat162float(gs[b]), su = __bfloat162float(us[b]);
        g = fmaf(dot4_fp8_f32_f4(gw, a), sg, g);
        u = fmaf(dot4_fp8_f32_f4(uw, a), su, u);
        if constexpr (Paired) {
            const auto other = load_pair_input(x + h + col);
            mg               = fmaf(dot4_fp8_f32_f4(gw, other), sg, mg);
            mu               = fmaf(dot4_fp8_f32_f4(uw, other), su, mu);
        }
    }
    auto emit = [&](int slot, float gate_sum, float up_sum) {
        const auto a = common::warp_reduce_sum(gate_sum);
        const auto b = common::warp_reduce_sum(up_sum);
        if (!lane) mid[std::int64_t(slot) * i + row] = act(a, b);
    };
    emit(job.slot, g, u);
    if constexpr (Paired) emit(job.mate, mg, mu);
}

template <class Act>
__global__ __launch_bounds__(128) void pair_gate(const __nv_bfloat16* x,
                                                 ExpertMatrixDeviceView bank, const int* ids,
                                                 DeviceSubset subset, DeviceValidity valid,
                                                 MoeHitCounter hits, Act act, float* mid, int h,
                                                 int i, int k) {
    __shared__ PairRoutes routes;
    observe_route_tokens(ids, 2, k, valid, hits);
    routes.collect(ids, k, subset, valid, hits);
    __syncthreads();
    const int tiles = i / 4;
    for (int task = blockIdx.x; task < routes.size * tiles; task += gridDim.x) {
        const int row  = task % tiles * 4 + threadIdx.x / 32;
        const auto job = routes.jobs[task / tiles];
        if (job.mate >= 0)
            pair_gate_rows<true>(x, bank, job, act, mid, h, i, k, row);
        else
            pair_gate_rows<false>(x, bank, job, act, mid, h, i, k, row);
    }
}

template <bool Paired>
__device__ __forceinline__ void pair_down_rows(const float* mid, ExpertMatrixDeviceView bank,
                                               PairJob job, const float* coeff, float (*values)[4],
                                               int row, int i) {
    const auto w = resolve_expert_matrix(bank, job.expert);
    if (!w.valid) return;
    const auto* codes = w.codes + std::int64_t(row) * i;
    // All four rows are inside the same scale block.
    const auto* scales = reinterpret_cast<const __nv_bfloat16*>(w.scales) + (row / 128) * (i / 128);
    const int lane     = threadIdx.x % 32;
    float sum[4]{}, other[4]{};
#pragma unroll 2
    for (int b = 0; b < i / 128; ++b) {
        const int col = b * 128 + 4 * lane;
        const auto x  = common::load_vec<float4>(mid + std::int64_t(job.slot) * i + col);
        float4 y{};
        if constexpr (Paired) y = common::load_vec<float4>(mid + std::int64_t(job.mate) * i + col);
        const float scale = __bfloat162float(scales[b]);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const auto word = common::load_vec<unsigned>(codes + r * i + col);
            sum[r]          = fmaf(dot4_fp8_f32_f4(word, x), scale, sum[r]);
            if constexpr (Paired) other[r] = fmaf(dot4_fp8_f32_f4(word, y), scale, other[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const auto first = common::warp_reduce_sum(sum[r]);
        if (!lane) values[job.slot][r] = first * coeff[job.slot];
        if constexpr (Paired) {
            const auto second = common::warp_reduce_sum(other[r]);
            if (!lane) values[job.mate][r] = second * coeff[job.mate];
        }
    }
}

__global__ __launch_bounds__(256) void pair_down(const float* mid, ExpertMatrixDeviceView bank,
                                                 const int* ids, const float* coeff,
                                                 DeviceSubset subset, DeviceValidity valid,
                                                 const __nv_bfloat16* shared_out,
                                                 const float* shared_coeff, const void* residual,
                                                 void* out, DType dtype, MoeEpilogue epilogue,
                                                 int h, int i, int k) {
    __shared__ PairRoutes routes;
    __shared__ __align__(16) float values[32][4];
    const int tid = threadIdx.x, row = 4 * blockIdx.x;
    routes.collect(ids, k, subset, valid);
    if (tid < 2 * k) common::store_vec(values[tid], float4{});
    __syncthreads();
    for (int j = tid / 32; j < routes.size; j += 8) {
        const auto job = routes.jobs[j];
        if (job.mate >= 0)
            pair_down_rows<true>(mid, bank, job, coeff, values, row, i);
        else
            pair_down_rows<false>(mid, bank, job, coeff, values, row, i);
    }
    __syncthreads();
    if (tid < 8) {
        const int token = tid / 4, r = tid % 4;
        const auto idx = std::int64_t(token) * h + row + r;
        if (!valid.is_valid(token, 2)) {
            store_inactive(idx, residual, out, dtype, epilogue);
            return;
        }
        float sum = 0.F;
        for (int rank = 0; rank < k; ++rank) sum += values[token * k + rank][r];
        store_epilogue_elem(idx, sum, shared_out, shared_coeff, token, residual, out, dtype,
                            epilogue);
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
                              bool enable_decode_pdl, int pair_sms, cudaEvent_t shared_ready,
                              cudaStream_t stream) {
    const std::int32_t H    = spec.ffn.hidden;
    const std::int32_t I    = spec.ffn.intermediate;
    const std::int32_t K    = spec.top_k;
    const Fp8ScaleMode gu_m = fp8_scale_mode_from_qtype(spec.ffn.gate_up_qtype);
    const Fp8ScaleMode dn_m = fp8_scale_mode_from_qtype(spec.ffn.down_qtype);
    if (tokens == 2 && pair_sms && K <= 16 && H % 128 == 0 && I % 128 == 0 &&
        gu_m == Fp8ScaleMode::Block128Bf16 && dn_m == Fp8ScaleMode::Block128Bf16) {
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            pair_gate<<<8 * pair_sms, 128, 0, stream>>>(
                x, bank.gate_up, route_ids, subset, validity, hit_counter, act, mid_fp32, H, I, K);
        });
        CUDA_CHECK(cudaGetLastError());
        if (shared_ready) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
        pair_down<<<H / 4, 256, 0, stream>>>(mid_fp32, bank.down, route_ids, route_weights, subset,
                                             validity, shared_out, shared_coeff, residual, out,
                                             out_dtype, epilogue, H, I, K);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool use_pdl = enable_decode_pdl && !shared_ready;

    const dim3 gu_grid((I + 3) / 4, K, tokens);
    dispatch_fp8_mode(gu_m, [&]<Fp8ScaleMode M>() {
        dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
            if (use_pdl) {
                fp8_direct_gate_up_direct_kernel<M, true><<<gu_grid, 128, 0, stream>>>(
                    x, bank.gate_up, route_ids, subset, validity, hit_counter, act, mid_fp32, H, I,
                    tokens, K);
            } else {
                fp8_direct_gate_up_direct_kernel<M, false><<<gu_grid, 128, 0, stream>>>(
                    x, bank.gate_up, route_ids, subset, validity, hit_counter, act, mid_fp32, H, I,
                    tokens, K);
            }
        });
    });
    CUDA_CHECK(cudaGetLastError());

    if (shared_ready) { CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready, 0)); }
    const dim3 dn_grid((H + 3) / 4, tokens);
    dispatch_fp8_mode(dn_m, [&]<Fp8ScaleMode M>() {
        auto run_dn = [&]<int W>() {
            if (use_pdl) {
                CUDA_CHECK(pdl::launch_dependent(
                    pdl::LaunchConfig{dn_grid, dim3(W * 32), 0, stream},
                    fp8_direct_down_fused_kernel<M, 4, W, true>, mid_fp32, bank.down, route_ids,
                    route_weights, subset, validity, shared_out, shared_coeff, residual, out,
                    out_dtype, epilogue, H, I, tokens, K));
            } else {
                fp8_direct_down_fused_kernel<M, 4, W, false><<<dn_grid, W * 32, 0, stream>>>(
                    mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
                    shared_coeff, residual, out, out_dtype, epilogue, H, I, tokens, K);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (K > 8 && K <= 10) { run_dn.template operator()<10>(); }
        else { run_dn.template operator()<8>(); }
    });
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

    auto run_mt = [&]<int MaxT>() {
        const dim3 gu_grid((I + 3) / 4, (tokens + MaxT - 1) / MaxT);
        dispatch_fp8_mode(gu_m, [&]<Fp8ScaleMode M>() {
            dispatch_moe_activation(spec.activation, [&](auto act) {
                fp8_shared_decode_gate_up_kernel<M, MaxT><<<gu_grid, 128, 0, stream>>>(
                    x, gu_view, validity, act, mid_fp32, H, I, tokens);
            });
        });
        CUDA_CHECK(cudaGetLastError());

        const dim3 dn_grid((H + 3) / 4, (tokens + MaxT - 1) / MaxT);
        dispatch_fp8_mode(dn_m, [&]<Fp8ScaleMode M>() {
            CUDA_CHECK(pdl::launch_dependent(
                pdl::LaunchConfig{dn_grid, dim3(128), 0, stream},
                fp8_shared_decode_down_kernel<M, MaxT>, mid_fp32, dn_view, validity, out_bf16, H, I,
                tokens));
        });
    };
    if (tokens <= 1) { run_mt.template operator()<1>(); }
    else if (tokens <= 4) { run_mt.template operator()<4>(); }
    else { run_mt.template operator()<8>(); }
}

} // namespace ninfer::ops::sm12x::moe
