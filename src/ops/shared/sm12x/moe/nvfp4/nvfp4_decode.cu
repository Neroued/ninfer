#include "shared/sm12x/moe/nvfp4/launch.h"

#include "cuda_bridge.h"
#include "pdl.cuh"
#include "common/quant/nvfp4.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/csf32.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/core/activation.cuh"
#include "shared/sm12x/moe/core/epilogue.cuh"
#include "shared/sm12x/moe/core/expert_access.cuh"

namespace ninfer::ops::sm12x::moe {
namespace {

__device__ __forceinline__ int2 ld_cg_int2(const void* ptr) {
    int2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void decode_nvfp4_group_bf16(int2 codes, unsigned scale_code,
                                                        unsigned (&w)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
    const unsigned short scale_pair = static_cast<unsigned short>(scale_code * 257U);
    unsigned scale;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(scale_pair));
    const unsigned words[2]{static_cast<unsigned>(codes.x), static_cast<unsigned>(codes.y)};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned code = (words[p >> 2] >> ((p & 3) * 8)) & 255U;
        asm("{ .reg .b8 c;\n"
            "  cvt.u8.u32 c, %1;\n"
            "  cvt.rn.bf16x2.e2m1x2 %0, c;\n"
            "  mul.rn.bf16x2 %0, %0, %2; }"
            : "=r"(w[p])
            : "r"(code), "r"(scale));
    }
#else
    const auto dec     = common::nvfp4_dequant_f16x16(codes, static_cast<std::uint8_t>(scale_code));
    const int words[8] = {dec.lo.x, dec.lo.y, dec.lo.z, dec.lo.w,
                          dec.hi.x, dec.hi.y, dec.hi.z, dec.hi.w};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[p]));
        w[p]           = common::pack_bf16x2(f.x, f.y);
    }
#endif
}

__device__ __forceinline__ void dot_nvfp4_bf16_dual(const unsigned (&w)[8], uint4 x0, uint4 x1,
                                                    float& even, float& odd) {
    const unsigned xv[8]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        asm("{ .reg .b16 a0,a1,b0,b1;\n"
            "  mov.b32 {a0,a1}, %2;\n"
            "  mov.b32 {b0,b1}, %3;\n"
            "  fma.rn.f32.bf16 %0, a0, b0, %0;\n"
            "  fma.rn.f32.bf16 %1, a1, b1, %1; }"
            : "+f"(even), "+f"(odd)
            : "r"(xv[p]), "r"(w[p]));
    }
#else
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const float2 a = common::bf16x2_bits_to_float2(xv[p]);
        const float2 b = common::bf16x2_bits_to_float2(w[p]);
        even           = fmaf(a.x, b.x, even);
        odd            = fmaf(a.y, b.y, odd);
    }
#endif
}

__device__ __forceinline__ float2 decode_e4m3x2_f32(std::uint16_t packed) {
    unsigned h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float dot16_nvfp4_bf16(uint2 packed_codes, const float2 (&xv)[8]) {
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto c =
            common::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(packed_codes.x >> (i * 8)));
        sum = fmaf(c.x, xv[i].x, sum);
        sum = fmaf(c.y, xv[i].y, sum);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto c =
            common::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(packed_codes.y >> (i * 8)));
        sum = fmaf(c.x, xv[i + 4].x, sum);
        sum = fmaf(c.y, xv[i + 4].y, sum);
    }
    return sum;
}

__device__ __forceinline__ float dot16_nvfp4_f32_scaled(int2 packed_codes,
                                                        std::uint8_t scale_code,
                                                        const float (&xv)[16], float acc) {
    const unsigned w0 = static_cast<unsigned>(packed_codes.x);
    const unsigned w1 = static_cast<unsigned>(packed_codes.y);
    float s0          = 0.0F;
    float s1          = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 c = common::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(w0 >> (i * 8)));
        s0             = fmaf(c.x, xv[2 * i], s0);
        s1             = fmaf(c.y, xv[2 * i + 1], s1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 c = common::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(w1 >> (i * 8)));
        s0             = fmaf(c.x, xv[8 + 2 * i], s0);
        s1             = fmaf(c.y, xv[8 + 2 * i + 1], s1);
    }
    __nv_fp8_e4m3 enc_s;
    enc_s.__x         = scale_code;
    const float scale = static_cast<float>(enc_s);
    return fmaf(scale, s0 + s1, acc);
}

__device__ __forceinline__ float dot16_nvfp4_f32(uint2 packed_codes, const float (&xv)[16]) {
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto c =
            common::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(packed_codes.x >> (i * 8)));
        sum = fmaf(c.x, xv[2 * i], sum);
        sum = fmaf(c.y, xv[2 * i + 1], sum);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto c =
            common::decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(packed_codes.y >> (i * 8)));
        sum = fmaf(c.x, xv[8 + 2 * i], sum);
        sum = fmaf(c.y, xv[8 + 2 * i + 1], sum);
    }
    return sum;
}

__device__ __forceinline__ float dot32_nvfp4_bf16(uint4 codes, std::uint16_t scales2,
                                                  const float2 (&xv0)[8], const float2 (&xv1)[8],
                                                  float acc) {
    const float2 s = decode_e4m3x2_f32(scales2);
    acc            = fmaf(s.x, dot16_nvfp4_bf16(make_uint2(codes.x, codes.y), xv0), acc);
    acc            = fmaf(s.y, dot16_nvfp4_bf16(make_uint2(codes.z, codes.w), xv1), acc);
    return acc;
}

__device__ __forceinline__ float dot32_nvfp4_f32(uint4 codes, std::uint16_t scales2,
                                                 const float (&xv0)[16], const float (&xv1)[16],
                                                 float acc) {
    const float2 s = decode_e4m3x2_f32(scales2);
    acc            = fmaf(s.x, dot16_nvfp4_f32(make_uint2(codes.x, codes.y), xv0), acc);
    acc            = fmaf(s.y, dot16_nvfp4_f32(make_uint2(codes.z, codes.w), xv1), acc);
    return acc;
}

__device__ __forceinline__ void load_bf16x16_f32(const __nv_bfloat16* src, float2 (&xv)[8]) {
    const uint4 a = common::load_vec<uint4>(src);
    const uint4 b = common::load_vec<uint4>(src + 8);
    xv[0]         = common::bf16x2_bits_to_float2(a.x);
    xv[1]         = common::bf16x2_bits_to_float2(a.y);
    xv[2]         = common::bf16x2_bits_to_float2(a.z);
    xv[3]         = common::bf16x2_bits_to_float2(a.w);
    xv[4]         = common::bf16x2_bits_to_float2(b.x);
    xv[5]         = common::bf16x2_bits_to_float2(b.y);
    xv[6]         = common::bf16x2_bits_to_float2(b.z);
    xv[7]         = common::bf16x2_bits_to_float2(b.w);
}

// ============================================================================
// Swizzled Direct-Route GateUp: 4 warps = 128 threads, 4 rows/CTA (1 row/warp)
// 16 elements/lane (uint2 = 8B) -> 100% active warp lanes on H=2560 (160=5*32)!
// ============================================================================
template <bool UsePdl, class Act>
__global__ __launch_bounds__(128, 8) void nvfp4_swizzled_direct_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul, std::int32_t tokens, std::int32_t top_k,
    bool wait_route_pdl) {
    const std::int32_t t = blockIdx.z;
    const std::int32_t j = blockIdx.y;
    if (t >= tokens || !validity.is_valid(t, tokens)) { return; }

    if (wait_route_pdl) { pdl::wait_for_dependencies(); }
    if constexpr (UsePdl) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects_valid(e, t)) { return; }

    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) { return; }

    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const std::int32_t row  = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row >= intermediate) { return; }

    const std::int32_t urow = row + intermediate;
    const auto* xt          = x + static_cast<std::int64_t>(t) * hidden;
    const std::int32_t grps = hidden >> 4;
    const std::int64_t rstr = hidden >> 1;
    const float alpha       = is_mul ? mat.matrix_scale : (1.0F / mat.matrix_scale);

    const std::byte* g_codes = mat.codes + static_cast<std::int64_t>(row) * rstr;
    const std::byte* u_codes = mat.codes + static_cast<std::int64_t>(urow) * rstr;

    float g_e = 0.0F, g_o = 0.0F;
    float u_e = 0.0F, u_o = 0.0F;
    std::int32_t g = lane;
    for (; g + 32 < grps; g += 64) {
        // Issue 2x contiguous K-bursts for gate & up together for high DRAM MLP!
        const int2 gc0 = ld_cg_int2(g_codes + (g << 3));
        const int2 uc0 = ld_cg_int2(u_codes + (g << 3));
        const auto gs0 = static_cast<unsigned>(
            static_cast<std::uint8_t>(mat.scales[common::nvfp4_scale_byte_offset(row, g, hidden)]));
        const auto us0 = static_cast<unsigned>(
            static_cast<std::uint8_t>(mat.scales[common::nvfp4_scale_byte_offset(urow, g, hidden)]));
        const std::int32_t g1 = g + 32;
        const int2 gc1 = ld_cg_int2(g_codes + (g1 << 3));
        const int2 uc1 = ld_cg_int2(u_codes + (g1 << 3));
        const auto gs1 = static_cast<unsigned>(
            static_cast<std::uint8_t>(mat.scales[common::nvfp4_scale_byte_offset(row, g1, hidden)]));
        const auto us1 = static_cast<unsigned>(
            static_cast<std::uint8_t>(mat.scales[common::nvfp4_scale_byte_offset(urow, g1, hidden)]));

        const uint4 x0a = common::load_vec<uint4>(xt + (g << 4));
        const uint4 x0b = common::load_vec<uint4>(xt + (g << 4) + 8);
        unsigned wg[8], wu[8];
        decode_nvfp4_group_bf16(gc0, gs0, wg);
        dot_nvfp4_bf16_dual(wg, x0a, x0b, g_e, g_o);
        decode_nvfp4_group_bf16(uc0, us0, wu);
        dot_nvfp4_bf16_dual(wu, x0a, x0b, u_e, u_o);

        const uint4 x1a = common::load_vec<uint4>(xt + (g1 << 4));
        const uint4 x1b = common::load_vec<uint4>(xt + (g1 << 4) + 8);
        decode_nvfp4_group_bf16(gc1, gs1, wg);
        dot_nvfp4_bf16_dual(wg, x1a, x1b, g_e, g_o);
        decode_nvfp4_group_bf16(uc1, us1, wu);
        dot_nvfp4_bf16_dual(wu, x1a, x1b, u_e, u_o);
    }
    if (g < grps) {
        const int2 gc = ld_cg_int2(g_codes + (g << 3));
        const int2 uc = ld_cg_int2(u_codes + (g << 3));
        const auto gs = static_cast<unsigned>(
            static_cast<std::uint8_t>(mat.scales[common::nvfp4_scale_byte_offset(row, g, hidden)]));
        const auto us = static_cast<unsigned>(
            static_cast<std::uint8_t>(mat.scales[common::nvfp4_scale_byte_offset(urow, g, hidden)]));
        const uint4 xa = common::load_vec<uint4>(xt + (g << 4));
        const uint4 xb = common::load_vec<uint4>(xt + (g << 4) + 8);
        unsigned wg[8], wu[8];
        decode_nvfp4_group_bf16(gc, gs, wg);
        dot_nvfp4_bf16_dual(wg, xa, xb, g_e, g_o);
        decode_nvfp4_group_bf16(uc, us, wu);
        dot_nvfp4_bf16_dual(wu, xa, xb, u_e, u_o);
    }

    float g_acc = common::warp_reduce_sum(g_e + g_o);
    float u_acc = common::warp_reduce_sum(u_e + u_o);
    if (lane == 0) {
        const float gv = g_acc * alpha;
        const float uv = u_acc * alpha;
        mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] = act(gv, uv);
    }
}

// ============================================================================
// Csf32 Direct-Route GateUp: 4 warps = 128 threads, 32 rows/CTA, 128-group chunks
// ============================================================================
template <bool UsePdl, class Act>
__global__ __launch_bounds__(128, 4) void nvfp4_csf32_direct_gate_up_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_bank,
    const std::int32_t* __restrict__ route_ids, DeviceSubset subset, DeviceValidity validity,
    MoeHitCounter hit_counter, Act act, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, bool is_mul, std::int32_t tokens, std::int32_t top_k,
    bool wait_route_pdl) {
    constexpr int kChunkGroups = 128;
    __shared__ std::uint8_t s_g_scales[32][kChunkGroups];
    __shared__ std::uint8_t s_u_scales[32][kChunkGroups];

    const std::int32_t t = blockIdx.z;
    const std::int32_t j = blockIdx.y;
    if (t >= tokens || !validity.is_valid(t, tokens)) { return; }

    if (wait_route_pdl) { pdl::wait_for_dependencies(); }
    if constexpr (UsePdl) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
    const std::int32_t a = t * top_k + j;
    const std::int32_t e = route_ids[a];
    if (!subset.valid_route(e)) { return; }
    if (blockIdx.x == 0 && threadIdx.x == 0 && hit_counter.base) {
        const std::uint32_t off =
            hit_counter.bank_dev ? ((*hit_counter.bank_dev & 1U) * hit_counter.bank_stride) : 0U;
        atomicAdd(hit_counter.base + off + e, 1U);
    }
    if (!subset.selects_valid(e, t)) { return; }

    const auto mat = resolve_expert_matrix(gu_bank, e);
    if (!mat.valid) { return; }

    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const std::int32_t base = static_cast<std::int32_t>(blockIdx.x) * 32;
    const auto* xt          = x + static_cast<std::int64_t>(t) * hidden;
    const std::int32_t grps = hidden >> 4;
    const std::int64_t rstr = hidden >> 1;
    const float alpha       = is_mul ? mat.matrix_scale : (1.0F / mat.matrix_scale);

    float g_acc[8] = {};
    float u_acc[8] = {};

    for (std::int32_t g0 = 0; g0 < grps; g0 += kChunkGroups) {
        const std::int32_t chunk = min(kChunkGroups, grps - g0);
        const std::int32_t pairs = (chunk + 1) >> 1;
        for (std::int32_t p = warp; p < pairs; p += 4) {
            common::csf32_dev::decode_block_32x2_to_linear(
                mat.csf, static_cast<unsigned>(base), static_cast<unsigned>(g0 + p * 2),
                &s_g_scales[0][p * 2], kChunkGroups);
            common::csf32_dev::decode_block_32x2_to_linear(
                mat.csf, static_cast<unsigned>(base + intermediate),
                static_cast<unsigned>(g0 + p * 2), &s_u_scales[0][p * 2], kChunkGroups);
        }
        __syncthreads();

        for (std::int32_t lp = lane; lp < pairs; lp += 32) {
            const std::int32_t lg = lp << 1;
            const std::int32_t g  = g0 + lg;
            float2 xv0[8], xv1[8];
            load_bf16x16_f32(xt + (g << 4), xv0);
            load_bf16x16_f32(xt + ((g + 1) << 4), xv1);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lr           = warp * 8 + r;
                const std::int32_t row = base + lr;
                if (row < intermediate) {
                    const uint4 gc = common::load_vec<uint4>(
                        mat.codes + static_cast<std::int64_t>(row) * rstr + (g << 3));
                    const std::uint16_t gs =
                        static_cast<std::uint16_t>(s_g_scales[lr][lg]) |
                        (static_cast<std::uint16_t>(s_g_scales[lr][lg + 1]) << 8);
                    g_acc[r] = dot32_nvfp4_bf16(gc, gs, xv0, xv1, g_acc[r]);

                    const std::int32_t ur = row + intermediate;
                    const uint4 uc        = common::load_vec<uint4>(
                        mat.codes + static_cast<std::int64_t>(ur) * rstr + (g << 3));
                    const std::uint16_t us =
                        static_cast<std::uint16_t>(s_u_scales[lr][lg]) |
                        (static_cast<std::uint16_t>(s_u_scales[lr][lg + 1]) << 8);
                    u_acc[r] = dot32_nvfp4_bf16(uc, us, xv0, xv1, u_acc[r]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float gs = common::warp_reduce_sum(g_acc[r]);
        const float us = common::warp_reduce_sum(u_acc[r]);
        if (lane == 0) {
            const std::int32_t row = base + warp * 8 + r;
            if (row < intermediate) {
                mid_fp32[static_cast<std::int64_t>(a) * intermediate + row] =
                    act(gs * alpha, us * alpha);
            }
        }
    }
    if constexpr (UsePdl) {
        if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    }
}

// ============================================================================
// Swizzled Direct-Route Fused Down + Epilogue:
// kWarps = 10 for K=9..10 (ZERO 2nd-pass warp tail!), 8 otherwise.
// Rows = 4 with 16 elements/lane (uint2 = 8B -> full 32-lane warp on I=640 + 4x mid reuse!).
// ============================================================================
template <int kWarps, int Rows, bool UsePdl>
__global__ __launch_bounds__(kWarps * 32, (kWarps >= 8) ? 2 : 4) void
nvfp4_swizzled_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual, void* __restrict__ out,
    DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden, std::int32_t intermediate,
    bool is_mul, std::int32_t tokens, std::int32_t top_k) {
    __shared__ float s_partial[kWarps][Rows];

    const std::int32_t t = blockIdx.y;
    if (t >= tokens) { return; }
    if (!validity.is_valid(t, tokens)) {
        store_inactive_tile<Rows>(t, hidden, residual, out, out_dtype, epilogue);
        return;
    }

    const std::int32_t row0 = static_cast<std::int32_t>(blockIdx.x) * Rows;
    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const std::int32_t grps = intermediate >> 4;
    const std::int64_t rstr = intermediate >> 1;

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) { s_partial[warp][r] = 0.0F; }
    }
    const int valid_rows = min(Rows, hidden - row0);
    static_assert((32 % Rows) == 0);

    // Prefetch first expert's initial down-weight burst BEFORE waiting on GateUp PDL (Rows < 8 only to avoid spills)!
    constexpr bool kDoPrefetch = UsePdl && (Rows < 8);
    int2 wc_pref[kDoPrefetch ? Rows : 1]{};
    std::uint8_t ws_pref[kDoPrefetch ? Rows : 1]{};
    bool has_pref = false;
    if constexpr (UsePdl) {
        if constexpr (kDoPrefetch) {
            if (warp < top_k && lane < grps) {
                const std::int32_t a0 = t * top_k + warp;
                const std::int32_t e0 = route_ids[a0];
                if (subset.selects(e0, t)) {
                    const auto m0 = resolve_expert_matrix(dn_bank, e0);
                    if (m0.valid) {
                        const std::byte* c0 = m0.codes + static_cast<std::int64_t>(row0) * rstr + (lane << 3);
                        const std::byte* s0 = m0.scales +
                                              common::nvfp4_scale_byte_offset(row0, 0, intermediate) +
                                              (static_cast<std::int64_t>(lane >> 2) << 9) + (lane & 3);
#pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            if (r < valid_rows) {
                                wc_pref[r] = ld_cg_int2(c0 + static_cast<std::int64_t>(r) * rstr);
                                ws_pref[r] = static_cast<std::uint8_t>(s0[r * 16]);
                            }
                        }
                        has_pref = true;
                    }
                }
            }
        }
        pdl::wait_for_dependencies();
    }

    for (std::int32_t j = warp; j < top_k; j += kWarps) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(dn_bank, e);
        if (!mat.valid) { continue; }

        const float* mt   = mid_fp32 + static_cast<std::int64_t>(a) * intermediate;
        const float coeff = route_weights[a];
        const float alpha = is_mul ? mat.matrix_scale : (1.0F / mat.matrix_scale);
        const float scale = alpha * coeff;

        const std::byte* code_row0 = mat.codes + static_cast<std::int64_t>(row0) * rstr;
        const std::byte* scale_row0 =
            mat.scales + common::nvfp4_scale_byte_offset(row0, 0, intermediate);

        float acc[Rows] = {};
        for (std::int32_t g = lane; g < grps; g += 32) {
            float xv[16];
            load_f32x16(mt + (g << 4), xv);
            if constexpr (kDoPrefetch) {
                if (has_pref && j == warp && g == lane) {
#pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        if (r < valid_rows) {
                            acc[r] = dot16_nvfp4_f32_scaled(wc_pref[r], ws_pref[r], xv, acc[r]);
                        }
                    }
                    continue;
                }
            }
            const std::byte* c_ptr = code_row0 + (g << 3);
            const std::byte* s_ptr = scale_row0 + (static_cast<std::int64_t>(g >> 2) << 9) + (g & 3);
            int2 wc_burst[Rows];
            std::uint8_t ws_burst[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (r < valid_rows) {
                    wc_burst[r] = ld_cg_int2(c_ptr + static_cast<std::int64_t>(r) * rstr);
                    ws_burst[r] = static_cast<std::uint8_t>(s_ptr[r * 16]);
                }
            }
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (r < valid_rows) {
                    acc[r] = dot16_nvfp4_f32_scaled(wc_burst[r], ws_burst[r], xv, acc[r]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float dot = common::warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_partial[warp][r] += dot * scale;
            }
        }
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

// ============================================================================
// Csf32 Direct-Route Fused Down + Epilogue:
// Per-warp independent Csf32 decode (ZERO __syncthreads inside expert/K loop!)
// AND 4 rows at a time in registers (ZERO register spilling!)!
// ============================================================================
template <int kWarps, bool UsePdl>
__global__ __launch_bounds__(kWarps * 32, 2) void nvfp4_csf32_direct_down_fused_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_bank,
    const std::int32_t* __restrict__ route_ids, const float* __restrict__ route_weights,
    DeviceSubset subset, DeviceValidity validity, const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ shared_coeff, const void* __restrict__ residual, void* __restrict__ out,
    DType out_dtype, MoeEpilogue epilogue, std::int32_t hidden, std::int32_t intermediate,
    bool is_mul, std::int32_t tokens, std::int32_t top_k) {
    constexpr int kChunkGroups = 64;
    __shared__ std::uint8_t s_scales[kWarps][32][kChunkGroups];
    __shared__ float s_partial[kWarps][32];

    const std::int32_t t = blockIdx.y;
    if (t >= tokens) { return; }
    if (!validity.is_valid(t, tokens)) {
        store_inactive_tile<32>(t, hidden, residual, out, out_dtype, epilogue);
        return;
    }

    const int warp          = threadIdx.x >> 5;
    const int lane          = threadIdx.x & 31;
    const std::int32_t base = static_cast<std::int32_t>(blockIdx.x) * 32;
    const std::int32_t grps = intermediate >> 4;
    const std::int64_t rstr = intermediate >> 1;

    s_partial[warp][lane] = 0.0F;
    if constexpr (UsePdl) { pdl::wait_for_dependencies(); }

    for (std::int32_t j = warp; j < top_k; j += kWarps) {
        const std::int32_t a = t * top_k + j;
        const std::int32_t e = route_ids[a];
        if (!subset.selects(e, t)) { continue; }
        const auto mat = resolve_expert_matrix(dn_bank, e);
        if (!mat.valid) { continue; }

        const float* mt   = mid_fp32 + static_cast<std::int64_t>(a) * intermediate;
        const float coeff = route_weights[a];
        const float alpha = is_mul ? mat.matrix_scale : (1.0F / mat.matrix_scale);

        for (std::int32_t g0 = 0; g0 < grps; g0 += kChunkGroups) {
            const std::int32_t chunk = min(kChunkGroups, grps - g0);
            const std::int32_t pairs = (chunk + 1) >> 1;
            for (std::int32_t p = 0; p < pairs; ++p) {
                common::csf32_dev::decode_block_32x2_to_linear(
                    mat.csf, static_cast<unsigned>(base), static_cast<unsigned>(g0 + p * 2),
                    &s_scales[warp][0][p * 2], kChunkGroups);
            }
            __syncwarp(0xFFFFFFFFU);

            // Process 4 rows at a time so only 4 float accumulators live in registers -> 0 spills!
            for (int r0 = 0; r0 < 32; r0 += 4) {
                float acc[4] = {};
                for (std::int32_t lp = lane; lp < pairs; lp += 32) {
                    const std::int32_t lg = lp << 1;
                    const std::int32_t g  = g0 + lg;
                    float xv0[16], xv1[16];
                    load_f32x16(mt + (g << 4), xv0);
                    load_f32x16(mt + ((g + 1) << 4), xv1);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const std::int32_t hr = base + r0 + r;
                        if (hr < hidden) {
                            const uint4 wc = common::load_vec<uint4>(
                                mat.codes + static_cast<std::int64_t>(hr) * rstr + (g << 3));
                            const std::uint16_t ws =
                                static_cast<std::uint16_t>(s_scales[warp][r0 + r][lg]) |
                                (static_cast<std::uint16_t>(s_scales[warp][r0 + r][lg + 1]) << 8);
                            acc[r] = dot32_nvfp4_f32(wc, ws, xv0, xv1, acc[r]);
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float dot = common::warp_reduce_sum(acc[r]);
                    if (lane == 0) { s_partial[warp][r0 + r] += dot * (alpha * coeff); }
                }
            }
            __syncwarp(0xFFFFFFFFU);
        }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const std::int32_t hr = base + threadIdx.x;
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

// ============================================================================
// Shared Expert Direct Multi-Token Decode (T <= 8, Swizzled & Csf32, PDL)
// Reads shared weights ONCE across up to 8 tokens!
// ============================================================================
template <int MaxT, class Act>
__global__ __launch_bounds__(128, (MaxT >= 8) ? 4 : 8) void nvfp4_shared_gate_up_decode_kernel(
    const __nv_bfloat16* __restrict__ x, ExpertMatrixDeviceView gu_view, Act act,
    DeviceValidity validity, float* __restrict__ mid_fp32, std::int32_t hidden,
    std::int32_t intermediate, float w_scale, bool is_mul, std::int32_t tokens) {
    const std::int32_t t0    = static_cast<std::int32_t>(blockIdx.y) * MaxT;
    const std::int32_t count = min(MaxT, tokens - t0);
    if (count <= 0) { return; }

    const int warp         = threadIdx.x >> 5;
    const int lane         = threadIdx.x & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row >= intermediate) { return; }

    const auto mat          = resolve_expert_matrix(gu_view, 0);
    const std::int32_t grps = hidden >> 4;
    const std::int64_t rstr = hidden >> 1;
    const float alpha       = is_mul ? w_scale : (1.0F / w_scale);
    const bool is_csf       = (gu_view.layout == QuantLayout::Csf32);

    bool tok_ok[MaxT];
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        tok_ok[c] = (c < count) && validity.is_valid(t0 + c, tokens);
    }

    float g_e[MaxT]{}, g_o[MaxT]{};
    float u_e[MaxT]{}, u_o[MaxT]{};
    for (std::int32_t g = lane; g < grps; g += 32) {
        const int2 gc =
            common::load_vec<int2>(mat.codes + static_cast<std::int64_t>(row) * rstr + (g << 3));
        const int2 uc = common::load_vec<int2>(
            mat.codes + static_cast<std::int64_t>(row + intermediate) * rstr + (g << 3));
        const unsigned gs = static_cast<unsigned>(
            is_csf ? common::csf32_dev::decode_single_scale(mat.csf, row, g)
                   : static_cast<std::uint8_t>(
                         mat.scales[common::nvfp4_scale_byte_offset(row, g, hidden)]));
        const unsigned us = static_cast<unsigned>(
            is_csf ? common::csf32_dev::decode_single_scale(mat.csf, row + intermediate, g)
                   : static_cast<std::uint8_t>(mat.scales[common::nvfp4_scale_byte_offset(
                         row + intermediate, g, hidden)]));
        unsigned wg[8], wu[8];
        decode_nvfp4_group_bf16(gc, gs, wg);
        decode_nvfp4_group_bf16(uc, us, wu);
#pragma unroll
        for (int c = 0; c < MaxT; ++c) {
            if (tok_ok[c]) {
                const auto* xt = x + static_cast<std::int64_t>(t0 + c) * hidden + (g << 4);
                const uint4 xa = common::load_vec<uint4>(xt);
                const uint4 xb = common::load_vec<uint4>(xt + 8);
                dot_nvfp4_bf16_dual(wg, xa, xb, g_e[c], g_o[c]);
                dot_nvfp4_bf16_dual(wu, xa, xb, u_e[c], u_o[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        if (tok_ok[c]) {
            const float ga = common::warp_reduce_sum(g_e[c] + g_o[c]);
            const float ua = common::warp_reduce_sum(u_e[c] + u_o[c]);
            if (lane == 0) {
                mid_fp32[static_cast<std::int64_t>(t0 + c) * intermediate + row] =
                    act(ga * alpha, ua * alpha);
            }
        }
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}

template <int MaxT>
__global__ __launch_bounds__(128, 8) void nvfp4_shared_down_decode_kernel(
    const float* __restrict__ mid_fp32, ExpertMatrixDeviceView dn_view, DeviceValidity validity,
    __nv_bfloat16* __restrict__ out_bf16, std::int32_t hidden, std::int32_t intermediate,
    float w_scale, bool is_mul, std::int32_t tokens) {
    const std::int32_t t0    = static_cast<std::int32_t>(blockIdx.y) * MaxT;
    const std::int32_t count = min(MaxT, tokens - t0);
    if (count <= 0) { return; }

    const int warp         = threadIdx.x >> 5;
    const int lane         = threadIdx.x & 31;
    const std::int32_t row = static_cast<std::int32_t>(blockIdx.x) * 4 + warp;
    if (row >= hidden) { return; }

    const auto mat          = resolve_expert_matrix(dn_view, 0);
    const std::int32_t grps = intermediate >> 4;
    const std::int64_t rstr = intermediate >> 1;
    const float alpha       = is_mul ? w_scale : (1.0F / w_scale);
    const bool is_csf       = (dn_view.layout == QuantLayout::Csf32);

    bool tok_ok[MaxT];
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        tok_ok[c] = (c < count) && validity.is_valid(t0 + c, tokens);
    }

    // Prefetch first weight group BEFORE PDL wait!
    int2 wc_pref{};
    std::uint8_t ws_pref = 0;
    if (lane < grps) {
        wc_pref = common::load_vec<int2>(mat.codes + static_cast<std::int64_t>(row) * rstr + (lane << 3));
        ws_pref = is_csf ? common::csf32_dev::decode_single_scale(mat.csf, row, lane)
                         : static_cast<std::uint8_t>(
                               mat.scales[common::nvfp4_scale_byte_offset(row, lane, intermediate)]);
    }
    pdl::wait_for_dependencies();

    float acc[MaxT]{};
    for (std::int32_t g = lane; g < grps; g += 32) {
        const int2 wc =
            (g == lane)
                ? wc_pref
                : common::load_vec<int2>(mat.codes + static_cast<std::int64_t>(row) * rstr + (g << 3));
        const std::uint8_t ws =
            (g == lane)
                ? ws_pref
                : (is_csf ? common::csf32_dev::decode_single_scale(mat.csf, row, g)
                          : static_cast<std::uint8_t>(
                                mat.scales[common::nvfp4_scale_byte_offset(row, g, intermediate)]));
        const auto dec     = common::nvfp4_dequant_f16x16(wc, ws);
        const int words[8] = {dec.lo.x, dec.lo.y, dec.lo.z, dec.lo.w,
                              dec.hi.x, dec.hi.y, dec.hi.z, dec.hi.w};
        float wf[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&words[i]));
            wf[2 * i]      = f.x;
            wf[2 * i + 1]  = f.y;
        }
#pragma unroll
        for (int c = 0; c < MaxT; ++c) {
            if (tok_ok[c]) {
                float xv[16];
                load_f32x16(mid_fp32 + static_cast<std::int64_t>(t0 + c) * intermediate + (g << 4), xv);
#pragma unroll
                for (int i = 0; i < 16; ++i) { acc[c] = fmaf(wf[i], xv[i], acc[c]); }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MaxT; ++c) {
        if (tok_ok[c]) {
            const float sum = common::warp_reduce_sum(acc[c]);
            if (lane == 0) {
                out_bf16[static_cast<std::int64_t>(t0 + c) * hidden + row] =
                    __float2bfloat16_rn(sum * alpha);
            }
        }
    }
}

} // namespace

void launch_nvfp4_direct_decode(const __nv_bfloat16* x, std::int32_t tokens,
                                const RoutedMoeSpec& spec, const ExpertBankDeviceView& bank,
                                const std::int32_t* route_ids, const float* route_weights,
                                DeviceSubset subset, DeviceValidity validity,
                                MoeHitCounter hit_counter, const __nv_bfloat16* shared_out,
                                const float* shared_coeff, const void* residual, void* out,
                                DType out_dtype, MoeEpilogue epilogue, float* mid_fp32,
                                bool enable_decode_pdl, bool compact_sm_schedule,
                                cudaStream_t stream, bool wait_route_pdl,
                                cudaEvent_t shared_ready_event) {
    const std::int32_t H    = spec.ffn.hidden;
    const std::int32_t I    = spec.ffn.intermediate;
    const std::int32_t K    = spec.top_k;
    const bool gu_mul       = (spec.ffn.gate_up_qtype == QType::NVFP4_MUL);
    const bool dn_mul       = (spec.ffn.down_qtype == QType::NVFP4_MUL);
    const bool gu_csf       = (bank.gate_up.layout == QuantLayout::Csf32);
    const bool dn_csf       = (bank.down.layout == QuantLayout::Csf32);
    const bool use_down_pdl = enable_decode_pdl && (shared_ready_event == nullptr);
    const bool use_rt_pdl   = enable_decode_pdl && wait_route_pdl;

    dispatch_moe_activation(spec.ffn.activation, [&](auto act) {
        using ActT = decltype(act);
        auto go_gu = [&]<bool DownPdl>() {
            if (gu_csf) {
                const dim3 grid((I + 31) / 32, K, tokens);
                constexpr auto kGu = nvfp4_csf32_direct_gate_up_kernel<DownPdl, ActT>;
                if (use_rt_pdl) {
                    CUDA_CHECK(pdl::launch_dependent(
                        pdl::LaunchConfig{grid, dim3(128), 0, stream}, kGu, x, bank.gate_up,
                        route_ids, subset, validity, hit_counter, act, mid_fp32, H, I, gu_mul,
                        tokens, K, true));
                } else {
                    kGu<<<grid, 128, 0, stream>>>(x, bank.gate_up, route_ids, subset, validity,
                                                  hit_counter, act, mid_fp32, H, I, gu_mul, tokens,
                                                  K, false);
                    CUDA_CHECK(cudaGetLastError());
                }
            } else {
                const dim3 grid((I + 3) / 4, K, tokens);
                constexpr auto kGu = nvfp4_swizzled_direct_gate_up_kernel<DownPdl, ActT>;
                if (use_rt_pdl) {
                    CUDA_CHECK(pdl::launch_dependent(
                        pdl::LaunchConfig{grid, dim3(128), 0, stream}, kGu, x, bank.gate_up,
                        route_ids, subset, validity, hit_counter, act, mid_fp32, H, I, gu_mul,
                        tokens, K, true));
                } else {
                    kGu<<<grid, 128, 0, stream>>>(x, bank.gate_up, route_ids, subset, validity,
                                                  hit_counter, act, mid_fp32, H, I, gu_mul, tokens,
                                                  K, false);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
        };
        if (use_down_pdl) {
            go_gu.template operator()<true>();
        } else {
            go_gu.template operator()<false>();
        }
    });

    if (shared_ready_event != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, shared_ready_event, 0));
    }

    const bool use_10w = (K == 9 || K == 10);
    if (dn_csf) {
        const dim3 grid((H + 31) / 32, tokens);
        auto run_csf_dn = [&]<int W>() {
            if (use_down_pdl) {
                CUDA_CHECK(pdl::launch_dependent(
                    pdl::LaunchConfig{grid, dim3(W * 32), 0, stream},
                    nvfp4_csf32_direct_down_fused_kernel<W, true>, mid_fp32, bank.down, route_ids,
                    route_weights, subset, validity, shared_out, shared_coeff, residual, out,
                    out_dtype, epilogue, H, I, dn_mul, tokens, K));
            } else {
                nvfp4_csf32_direct_down_fused_kernel<W, false><<<grid, W * 32, 0, stream>>>(
                    mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
                    shared_coeff, residual, out, out_dtype, epilogue, H, I, dn_mul, tokens, K);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (use_10w) { run_csf_dn.template operator()<10>(); }
        else { run_csf_dn.template operator()<8>(); }
    } else {
        auto run_swz_dn = [&]<int W, int R>() {
            const dim3 grid((H + R - 1) / R, tokens);
            if (use_down_pdl) {
                CUDA_CHECK(pdl::launch_dependent(
                    pdl::LaunchConfig{grid, dim3(W * 32), 0, stream},
                    nvfp4_swizzled_direct_down_fused_kernel<W, R, true>, mid_fp32, bank.down,
                    route_ids, route_weights, subset, validity, shared_out, shared_coeff, residual,
                    out, out_dtype, epilogue, H, I, dn_mul, tokens, K));
            } else {
                nvfp4_swizzled_direct_down_fused_kernel<W, R, false><<<grid, W * 32, 0, stream>>>(
                    mid_fp32, bank.down, route_ids, route_weights, subset, validity, shared_out,
                    shared_coeff, residual, out, out_dtype, epilogue, H, I, dn_mul, tokens, K);
                CUDA_CHECK(cudaGetLastError());
            }
        };
        if (compact_sm_schedule) {
            run_swz_dn.template operator()<2, 8>();
        } else if (use_10w) {
            run_swz_dn.template operator()<10, 4>();
        } else {
            run_swz_dn.template operator()<8, 4>();
        }
    }
}

void launch_nvfp4_shared_decode_internal(const __nv_bfloat16* x, std::int32_t tokens,
                                         const MoeFfnSpec& spec, const SharedExpertWeights& weights,
                                         DeviceValidity validity, float* mid_fp32,
                                         __nv_bfloat16* out_bf16, cudaStream_t stream) {
    const auto gu_view = single_weight_as_expert_view(weights.gate_up);
    const auto dn_view = single_weight_as_expert_view(weights.down);
    const bool gu_mul  = (spec.gate_up_qtype == QType::NVFP4_MUL);
    const bool dn_mul  = (spec.down_qtype == QType::NVFP4_MUL);
    const float gu_ws  = weights.gate_up.weight_scale > 0.0F ? weights.gate_up.weight_scale : 1.0F;
    const float dn_ws  = weights.down.weight_scale > 0.0F ? weights.down.weight_scale : 1.0F;

    auto go = [&]<int MaxT>() {
        const dim3 gu_grid((spec.intermediate + 3) / 4, (tokens + MaxT - 1) / MaxT);
        dispatch_moe_activation(spec.activation, [&](auto act) {
            nvfp4_shared_gate_up_decode_kernel<MaxT><<<gu_grid, 128, 0, stream>>>(
                x, gu_view, act, validity, mid_fp32, spec.hidden, spec.intermediate, gu_ws, gu_mul,
                tokens);
        });
        CUDA_CHECK(cudaGetLastError());
        const dim3 dn_grid((spec.hidden + 3) / 4, (tokens + MaxT - 1) / MaxT);
        CUDA_CHECK(pdl::launch_dependent(
            pdl::LaunchConfig{dn_grid, dim3(128), 0, stream},
            nvfp4_shared_down_decode_kernel<MaxT>, mid_fp32, dn_view, validity, out_bf16,
            spec.hidden, spec.intermediate, dn_ws, dn_mul, tokens));
    };
    if (tokens <= 1) go.template operator()<1>();
    else if (tokens <= 4) go.template operator()<4>();
    else go.template operator()<8>();
}

} // namespace ninfer::ops::sm12x::moe
