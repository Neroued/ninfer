#include "shared/sm12x/attention/csa2/swa_launch.h"

#include "common/attention/csa2_operands.h"
#include "common/base/operands.h"
#include "cuda_bridge.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/quant/fp8.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninfer::ops::sm12x_attn::csa2 {
namespace {

using BF = __nv_bfloat16;

constexpr float kCsa2Fp8MinAmax = 1e-4F; // Matches inference/kernel.py:76 & csa2_reference.cpp:70
constexpr int kMaxHostFreqPairs = 64;    // Covers rotary_dim <= 128 (DeepSeek-V4.1 uses 64 => 32 pairs)
constexpr float kTwoPiF         = 6.2831853071795864769F;
constexpr float kInvTwoPiHiF    = 0.15915493667125701904F; // static_cast<float>(1 / (2*pi))
constexpr float kInvTwoPiLoF    = 6.420638316725852e-9F;   // 1/(2*pi) - kInvTwoPiHiF

struct FastDiv32Prep {
    std::uint32_t d     = 1;
    std::uint32_t mult  = 0;
    std::uint32_t shift = 0;

    static FastDiv32Prep make(std::uint32_t divisor) {
        FastDiv32Prep f{};
        f.d = divisor;
        if (divisor <= 1U) { return f; }
        const unsigned p      = static_cast<unsigned>(std::bit_width(divisor - 1U));
        const std::uint64_t m = ((std::uint64_t{1} << (32U + p)) + divisor - 1U) / divisor;
        f.mult                = static_cast<std::uint32_t>(m);
        f.shift               = p;
        return f;
    }

    __device__ __forceinline__ std::uint32_t div(std::uint32_t x) const {
        if (d == 1U) { return x; }
        const std::uint32_t hi = __umulhi(x, mult);
        return (hi + ((x - hi) >> 1)) >> (shift - 1U);
    }
};

struct SwaPrepareArgs {
    const BF* kv_raw             = nullptr;
    const void* kv_norm          = nullptr;
    const std::int32_t* positions = nullptr;
    const std::int32_t* valid_cols = nullptr; // nullptr in ragged or when all columns live
    const float* inv_freq        = nullptr;
    std::uint8_t* temp_swa       = nullptr;
    float* temp_swa_scales       = nullptr;
    // Host-precomputed double-word powers pow[k] = theta^(-2^k / half_r) for k = 0..5.
    // Uniform LDC broadcast across all 32 lanes (ZERO constant-bank serialization, 48-bit exact!).
    float pow_hi[6]{};
    float pow_lo[6]{};
    float log_theta_f            = 0.0F;
    float norm_epsilon           = 1e-20F;
    float attention_scale        = 1.0F;
    std::int32_t head_dim        = 512;
    std::int32_t rotary_dim      = 64;
    std::int32_t rotary_offset   = 448;
    std::int32_t tokens_per_seq  = 1; // T in batched; unused when valid_cols == nullptr
    std::int32_t num_seqs        = 1;
    std::int32_t total_tokens    = 0; // T * B or N
    std::int32_t slot_bytes      = 0;
    FastDiv32Prep t_div{};
    bool use_host_freq           = false;
    bool interleaved             = true;
    bool inverse                 = false;
};

__device__ __forceinline__ void dw_mul(float a_hi, float a_lo, float b_hi, float b_lo,
                                       float& c_hi, float& c_lo) {
    const float p = a_hi * b_hi;
    const float e = fmaf(a_hi, b_hi, -p);
    const float t = fmaf(a_hi, b_lo, fmaf(a_lo, b_hi, e));
    c_hi          = p + t;
    c_lo          = (p - c_hi) + t;
}

// Zero-FP64 exact phase reduction using uniform-broadcast double-word binary exponentiation
// of theta^(-pair / half_r) * (1 / (2*pi)). 48-bit precision up to 16M with ZERO LDC replays.
template <int Bits = 6>
__device__ __forceinline__ void compute_rope_cs(const SwaPrepareArgs& a, int pos, int pair,
                                                float& cos_v, float& sin_v) {
    const float fp = static_cast<float>(pos);
    float reduced  = 0.0F;
    if (a.use_host_freq) {
        float hi = kInvTwoPiHiF;
        float lo = kInvTwoPiLoF;
#pragma unroll
        for (int k = 0; k < Bits; ++k) {
            float nh, nl;
            dw_mul(hi, lo, a.pow_hi[k], a.pow_lo[k], nh, nl);
            const bool take = (pair & (1 << k)) != 0;
            hi              = take ? nh : hi;
            lo              = take ? nl : lo;
        }
        const float cyc  = fp * hi;
        const float frac = fmaf(fp, lo, fmaf(fp, hi, -rintf(cyc)));
        reduced          = frac * kTwoPiF;
    } else {
        const float freq =
            a.inv_freq != nullptr
                ? a.inv_freq[pair]
                : __expf(-a.log_theta_f *
                         (2.0F * static_cast<float>(pair) / static_cast<float>(a.rotary_dim)));
        const float hi   = freq * kInvTwoPiHiF;
        const float lo   = fmaf(freq, kInvTwoPiLoF, fmaf(freq, kInvTwoPiHiF, -hi));
        const float cyc  = fp * hi;
        const float frac = fmaf(fp, lo, fmaf(fp, hi, -rintf(cyc)));
        reduced          = frac * kTwoPiF;
    }
    float s = 0.0F, c = 1.0F;
    __sincosf(reduced, &s, &c);
    cos_v = c * a.attention_scale;
    sin_v = (a.inverse ? -s : s) * a.attention_scale;
}

template <bool Fp32W>
__device__ __forceinline__ void load_gain4(const void* w, int d0, float (&g)[4]) {
    if constexpr (Fp32W) {
        const float4 v = common::load_vec<float4>(static_cast<const float*>(w) + d0);
        g[0]           = v.x;
        g[1]           = v.y;
        g[2]           = v.z;
        g[3]           = v.w;
    } else {
        common::load_bf16x4(g, static_cast<const BF*>(w) + d0);
    }
}

__device__ __forceinline__ void zero_slot_32t(std::uint8_t* dst, int slot_bytes, int lane) {
    if ((slot_bytes & 15) == 0 && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
        const int n16 = slot_bytes >> 4;
        auto* dst16   = reinterpret_cast<uint4*>(dst);
        for (int i = lane; i < n16; i += 32) { dst16[i] = make_uint4(0U, 0U, 0U, 0U); }
    } else if ((slot_bytes & 3) == 0 && (reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U) {
        const int n4 = slot_bytes >> 2;
        auto* dst4   = reinterpret_cast<std::uint32_t*>(dst);
        for (int i = lane; i < n4; i += 32) { dst4[i] = 0U; }
    } else {
        for (int i = lane; i < slot_bytes; i += 32) { dst[i] = 0U; }
    }
}

__device__ __forceinline__ void unpack_bf16x8(float (&dst)[8], const uint4 v) {
    const auto p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const auto p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const auto p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const auto p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    dst[0]        = p0.x;
    dst[1]        = p0.y;
    dst[2]        = p1.x;
    dst[3]        = p1.y;
    dst[4]        = p2.x;
    dst[5]        = p2.y;
    dst[6]        = p3.x;
    dst[7]        = p3.y;
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&src)[8]) {
    uint4 v;
    *reinterpret_cast<__nv_bfloat162*>(&v.x) = __floats2bfloat162_rn(src[0], src[1]);
    *reinterpret_cast<__nv_bfloat162*>(&v.y) = __floats2bfloat162_rn(src[2], src[3]);
    *reinterpret_cast<__nv_bfloat162*>(&v.z) = __floats2bfloat162_rn(src[4], src[5]);
    *reinterpret_cast<__nv_bfloat162*>(&v.w) = __floats2bfloat162_rn(src[6], src[7]);
    return v;
}

template <bool Fp32W>
__device__ __forceinline__ void load_gain8(const void* w, int d0, float (&g)[8]) {
    if constexpr (Fp32W) {
        const float4 v0 = common::load_vec<float4>(static_cast<const float*>(w) + d0);
        const float4 v1 = common::load_vec<float4>(static_cast<const float*>(w) + d0 + 4);
        g[0]            = v0.x;
        g[1]            = v0.y;
        g[2]            = v0.z;
        g[3]            = v0.w;
        g[4]            = v1.x;
        g[5]            = v1.y;
        g[6]            = v1.z;
        g[7]            = v1.w;
    } else {
        const uint4 v = common::load_vec<uint4>(static_cast<const BF*>(w) + d0);
        unpack_bf16x8(g, v);
    }
}

__device__ __forceinline__ uint4 load_u4_cs(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}

__device__ __forceinline__ float sum_sq_bf16x8(const uint4 v) {
    const auto p0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    const auto p1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    const auto p2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    const auto p3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    return fmaf(p0.x, p0.x,
                fmaf(p0.y, p0.y,
                     fmaf(p1.x, p1.x,
                          fmaf(p1.y, p1.y,
                               fmaf(p2.x, p2.x,
                                    fmaf(p2.y, p2.y, fmaf(p3.x, p3.x, p3.y * p3.y)))))));
}

// Warp-specialized zero-barrier, zero-SMEM fast path for DeepSeek-V4.1:
// head_dim == 512, Interleaved tail-64 RoPE (rotary_offset == 448, rotary_dim == 64), 16B-aligned.
// 1 warp (32 lanes) per token, 16 features/lane (2 x 16B loads), 5-bit uniform-broadcast RoPE,
// low register pressure (~44 regs) by keeping BF16 raw/gain packed until each half is processed.
template <context::KvQuantFormat Quant, bool Fp32W, int WarpsPerBlock>
__global__ __launch_bounds__(WarpsPerBlock * 32) void csa2_swa_prepare_d512_warp_kernel(
    const __grid_constant__ SwaPrepareArgs a) {
    constexpr int D = 512;
    const int warp  = (WarpsPerBlock == 1) ? 0 : static_cast<int>(threadIdx.x >> 5);
    const int lane  = static_cast<int>(threadIdx.x & 31U);
    const int d0    = lane * 8;
    const int d1    = 256 + lane * 8;

    uint4 g0_bf{}, g1_bf{};
    float g0_f[8], g1_f[8];
    if constexpr (Fp32W) {
        load_gain8<true>(a.kv_norm, d0, g0_f);
        load_gain8<true>(a.kv_norm, d1, g1_f);
    } else {
        g0_bf = __ldg(reinterpret_cast<const uint4*>(static_cast<const BF*>(a.kv_norm) + d0));
        g1_bf = __ldg(reinterpret_cast<const uint4*>(static_cast<const BF*>(a.kv_norm) + d1));
    }

    const int stride = static_cast<int>(gridDim.x) * WarpsPerBlock;
    for (int m = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp; m < a.total_tokens;
         m += stride) {
        std::uint8_t* dst = a.temp_swa + static_cast<std::size_t>(m) * a.slot_bytes;
        const auto* src16 =
            reinterpret_cast<const uint4*>(a.kv_raw + static_cast<std::size_t>(m) * D);

        // Speculatively issue both 16B streaming loads of kv_raw in parallel with valid_cols & positions!
        const uint4 raw0 = load_u4_cs(src16 + lane);
        const uint4 raw1 = load_u4_cs(src16 + 32 + lane);

        bool live = true;
        int pos   = a.positions[m];
        if (a.valid_cols != nullptr) {
            const int b = (a.num_seqs == 1)
                              ? 0
                              : static_cast<int>(a.t_div.div(static_cast<std::uint32_t>(m)));
            const int t = m - b * a.tokens_per_seq;
            if (t >= a.valid_cols[b]) { live = false; }
        }
        if (pos < 0) { live = false; }

        if (!live) {
            zero_slot_32t(dst, a.slot_bytes, lane);
            continue;
        }

        float sq        = sum_sq_bf16x8(raw0) + sum_sq_bf16x8(raw1);
        sq              = common::warp_sum<32>(sq);
        const float inv = rsqrtf(fmaf(sq, 1.0F / static_cast<float>(D), a.norm_epsilon));

        // Process half 0 ([0..255]) first to keep live register footprint minimal!
        float x0[8];
        unpack_bf16x8(x0, raw0);
        if constexpr (Fp32W) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { x0[j] = x0[j] * inv * g0_f[j]; }
        } else {
            float g0[8];
            unpack_bf16x8(g0, g0_bf);
#pragma unroll
            for (int j = 0; j < 8; ++j) { x0[j] = x0[j] * inv * g0[j]; }
        }

        unsigned sc0_u = 0U;
        if constexpr (Quant == context::KvQuantFormat::None) {
            reinterpret_cast<uint4*>(dst)[lane] = pack_bf16x8(x0);
        } else if constexpr (Quant == context::KvQuantFormat::Fp8Group32Ue8m0) {
            float amax0 = 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax0 = fmaxf(amax0, fabsf(x0[j])); }
            amax0          = fmaxf(common::warp_max<4>(amax0), kCsa2Fp8MinAmax);
            const auto sc0 = common::fp8_ue8m0_scale(amax0);
            sc0_u          = static_cast<unsigned>(sc0.scale);
            const std::uint32_t w00 =
                common::fp8_quant_code2(x0[0], x0[1], sc0.inverse_scale) |
                (common::fp8_quant_code2(x0[2], x0[3], sc0.inverse_scale) << 16);
            const std::uint32_t w01 =
                common::fp8_quant_code2(x0[4], x0[5], sc0.inverse_scale) |
                (common::fp8_quant_code2(x0[6], x0[7], sc0.inverse_scale) << 16);
            *reinterpret_cast<uint2*>(dst + d0) = make_uint2(w00, w01);
        } else {
            float amax0 = 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax0 = fmaxf(amax0, fabsf(x0[j])); }
            amax0          = fmaxf(common::warp_max<16>(amax0), kCsa2Fp8MinAmax);
            const auto sc0 = common::fp8_ue8m0_scale(amax0);
            sc0_u          = static_cast<unsigned>(sc0.scale);
            const std::uint32_t w00 =
                common::fp8_quant_code2(x0[0], x0[1], sc0.inverse_scale) |
                (common::fp8_quant_code2(x0[2], x0[3], sc0.inverse_scale) << 16);
            const std::uint32_t w01 =
                common::fp8_quant_code2(x0[4], x0[5], sc0.inverse_scale) |
                (common::fp8_quant_code2(x0[6], x0[7], sc0.inverse_scale) << 16);
            if ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U) {
                *reinterpret_cast<uint2*>(dst + d0) = make_uint2(w00, w01);
            } else {
                auto* d4         = reinterpret_cast<std::uint32_t*>(dst);
                d4[lane * 2]     = w00;
                d4[lane * 2 + 1] = w01;
            }
        }

        // Process half 1 ([256..511]) + tail-64 RoPE ([448..511]) + packed scale store!
        float x1[8];
        unpack_bf16x8(x1, raw1);
        if constexpr (Fp32W) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { x1[j] = x1[j] * inv * g1_f[j]; }
        } else {
            float g1[8];
            unpack_bf16x8(g1, g1_bf);
#pragma unroll
            for (int j = 0; j < 8; ++j) { x1[j] = x1[j] * inv * g1[j]; }
        }

        float c_lane, s_lane;
        compute_rope_cs<5>(a, pos, lane, c_lane, s_lane);
        const int base_p = (lane >= 24) ? ((lane - 24) * 4) : 0;
        const float c0   = __shfl_sync(0xffffffffU, c_lane, base_p + 0);
        const float s0   = __shfl_sync(0xffffffffU, s_lane, base_p + 0);
        const float c1   = __shfl_sync(0xffffffffU, c_lane, base_p + 1);
        const float s1   = __shfl_sync(0xffffffffU, s_lane, base_p + 1);
        const float c2   = __shfl_sync(0xffffffffU, c_lane, base_p + 2);
        const float s2   = __shfl_sync(0xffffffffU, s_lane, base_p + 2);
        const float c3   = __shfl_sync(0xffffffffU, c_lane, base_p + 3);
        const float s3   = __shfl_sync(0xffffffffU, s_lane, base_p + 3);
        if (lane >= 24) {
            const float r0 = fmaf(x1[0], c0, -x1[1] * s0);
            const float r1 = fmaf(x1[1], c0, x1[0] * s0);
            const float r2 = fmaf(x1[2], c1, -x1[3] * s1);
            const float r3 = fmaf(x1[3], c1, x1[2] * s1);
            const float r4 = fmaf(x1[4], c2, -x1[5] * s2);
            const float r5 = fmaf(x1[5], c2, x1[4] * s2);
            const float r6 = fmaf(x1[6], c3, -x1[7] * s3);
            const float r7 = fmaf(x1[7], c3, x1[6] * s3);
            x1[0]          = r0;
            x1[1]          = r1;
            x1[2]          = r2;
            x1[3]          = r3;
            x1[4]          = r4;
            x1[5]          = r5;
            x1[6]          = r6;
            x1[7]          = r7;
        }

        if constexpr (Quant == context::KvQuantFormat::None) {
            reinterpret_cast<uint4*>(dst)[32 + lane] = pack_bf16x8(x1);
        } else if constexpr (Quant == context::KvQuantFormat::Fp8Group32Ue8m0) {
            float amax1 = 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax1 = fmaxf(amax1, fabsf(x1[j])); }
            amax1          = fmaxf(common::warp_max<4>(amax1), kCsa2Fp8MinAmax);
            const auto sc1 = common::fp8_ue8m0_scale(amax1);
            const std::uint32_t w10 =
                common::fp8_quant_code2(x1[0], x1[1], sc1.inverse_scale) |
                (common::fp8_quant_code2(x1[2], x1[3], sc1.inverse_scale) << 16);
            const std::uint32_t w11 =
                common::fp8_quant_code2(x1[4], x1[5], sc1.inverse_scale) |
                (common::fp8_quant_code2(x1[6], x1[7], sc1.inverse_scale) << 16);
            *reinterpret_cast<uint2*>(dst + d1) = make_uint2(w10, w11);

            const unsigned sc1_u = static_cast<unsigned>(sc1.scale);
            const int src_base   = (lane & 1) * 16;
            const unsigned s0_a  = __shfl_sync(0xffffffffU, sc0_u, src_base);
            const unsigned s0_b  = __shfl_sync(0xffffffffU, sc0_u, src_base + 4);
            const unsigned s0_c  = __shfl_sync(0xffffffffU, sc0_u, src_base + 8);
            const unsigned s0_d  = __shfl_sync(0xffffffffU, sc0_u, src_base + 12);
            const unsigned s1_a  = __shfl_sync(0xffffffffU, sc1_u, src_base);
            const unsigned s1_b  = __shfl_sync(0xffffffffU, sc1_u, src_base + 4);
            const unsigned s1_c  = __shfl_sync(0xffffffffU, sc1_u, src_base + 8);
            const unsigned s1_d  = __shfl_sync(0xffffffffU, sc1_u, src_base + 12);
            if (lane < 4) {
                const unsigned s_a = (lane < 2) ? s0_a : s1_a;
                const unsigned s_b = (lane < 2) ? s0_b : s1_b;
                const unsigned s_c = (lane < 2) ? s0_c : s1_c;
                const unsigned s_d = (lane < 2) ? s0_d : s1_d;
                reinterpret_cast<std::uint32_t*>(dst + D)[lane] =
                    s_a | (s_b << 8) | (s_c << 16) | (s_d << 24);
            }
        } else {
            float amax1 = 0.0F;
#pragma unroll
            for (int j = 0; j < 8; ++j) { amax1 = fmaxf(amax1, fabsf(x1[j])); }
            amax1          = fmaxf(common::warp_max<16>(amax1), kCsa2Fp8MinAmax);
            const auto sc1 = common::fp8_ue8m0_scale(amax1);
            const std::uint32_t w10 =
                common::fp8_quant_code2(x1[0], x1[1], sc1.inverse_scale) |
                (common::fp8_quant_code2(x1[2], x1[3], sc1.inverse_scale) << 16);
            const std::uint32_t w11 =
                common::fp8_quant_code2(x1[4], x1[5], sc1.inverse_scale) |
                (common::fp8_quant_code2(x1[6], x1[7], sc1.inverse_scale) << 16);
            if ((reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U) {
                *reinterpret_cast<uint2*>(dst + d1) = make_uint2(w10, w11);
            } else {
                auto* d4              = reinterpret_cast<std::uint32_t*>(dst);
                d4[64 + lane * 2]     = w10;
                d4[64 + lane * 2 + 1] = w11;
            }
            const unsigned s0 = __shfl_sync(0xffffffffU, sc0_u, 0);
            const unsigned s1 = __shfl_sync(0xffffffffU, sc0_u, 16);
            const unsigned s2 = __shfl_sync(0xffffffffU, static_cast<unsigned>(sc1.scale), 0);
            const unsigned s3 = __shfl_sync(0xffffffffU, static_cast<unsigned>(sc1.scale), 16);
            if (lane == 0) {
                *reinterpret_cast<std::uint32_t*>(dst + D) =
                    s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
        }
    }
}

__device__ __forceinline__ void zero_slot_128t(std::uint8_t* dst, int slot_bytes, int tid) {
    if ((slot_bytes & 15) == 0 && (reinterpret_cast<std::uintptr_t>(dst) & 15U) == 0U) {
        const int n16 = slot_bytes >> 4;
        auto* dst16   = reinterpret_cast<uint4*>(dst);
        for (int i = tid; i < n16; i += 128) { dst16[i] = make_uint4(0U, 0U, 0U, 0U); }
    } else if ((slot_bytes & 3) == 0 && (reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U) {
        const int n4 = slot_bytes >> 2;
        auto* dst4   = reinterpret_cast<std::uint32_t*>(dst);
        for (int i = tid; i < n4; i += 128) { dst4[i] = 0U; }
    } else {
        for (int i = tid; i < slot_bytes; i += 128) { dst[i] = 0U; }
    }
}

// Fast-path specialized kernel for DeepSeek-V4.1 head_dim == 512, Interleaved RoPE, rotary_offset % 4 == 0:
// 1 CTA (128 threads = 4 warps) per token; 4 features per thread -> 100% coalesced loads/stores,
// single-barrier RMS reduction, zero FP64 instructions, and warp-shuffle group quantization.
template <context::KvQuantFormat Quant, bool Fp32W>
__global__ __launch_bounds__(128) void csa2_swa_prepare_d512_interleaved_kernel(
    const __grid_constant__ SwaPrepareArgs a) {
    constexpr int D = 512;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int d0    = tid * 4;

    __shared__ float warp_sums[4];

    // Gain vector is identical across all tokens handled by this CTA.
    float g[4];
    load_gain4<Fp32W>(a.kv_norm, d0, g);

    for (int m = static_cast<int>(blockIdx.x); m < a.total_tokens;
         m += static_cast<int>(gridDim.x)) {
        std::uint8_t* dst = a.temp_swa + static_cast<std::size_t>(m) * a.slot_bytes;

        bool live = true;
        int pos   = 0;
        if (a.valid_cols != nullptr) {
            const int b = m / a.tokens_per_seq;
            const int t = m - b * a.tokens_per_seq;
            const int v = a.valid_cols[b];
            if (t >= v) { live = false; }
        }
        if (live) {
            pos = a.positions[m];
            if (pos < 0) { live = false; }
        }

        if (!live) {
            zero_slot_128t(dst, a.slot_bytes, tid);
            if constexpr (Quant == context::KvQuantFormat::Fp8PerTokenFp32) {
                if (tid == 0) { a.temp_swa_scales[m] = 0.0F; }
            }
            continue;
        }

        float x[4];
        common::load_bf16x4(x, a.kv_raw + static_cast<std::size_t>(m) * D + d0);

        float wsum = fmaf(x[0], x[0], fmaf(x[1], x[1], fmaf(x[2], x[2], x[3] * x[3])));
        wsum       = common::warp_sum<32>(wsum);
        if (lane == 0) { warp_sums[warp] = wsum; }
        __syncthreads();
        const float sum_sq = (warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3]);
        const float inv    = rsqrtf(fmaf(sum_sq, 1.0F / static_cast<float>(D), a.norm_epsilon));

#pragma unroll
        for (int j = 0; j < 4; ++j) { x[j] = x[j] * inv * g[j]; }

        // Tail Interleaved RoPE: only threads covering [rotary_offset, rotary_offset + rotary_dim)
        if (d0 >= a.rotary_offset && d0 < a.rotary_offset + a.rotary_dim) {
            const int pair0 = (d0 - a.rotary_offset) >> 1;
            float c0, s0, c1, s1;
            compute_rope_cs(a, pos, pair0, c0, s0);
            compute_rope_cs(a, pos, pair0 + 1, c1, s1);
            const float r0 = fmaf(x[0], c0, -x[1] * s0);
            const float r1 = fmaf(x[1], c0, x[0] * s0);
            const float r2 = fmaf(x[2], c1, -x[3] * s1);
            const float r3 = fmaf(x[3], c1, x[2] * s1);
            x[0]           = r0;
            x[1]           = r1;
            x[2]           = r2;
            x[3]           = r3;
        }

        if constexpr (Quant == context::KvQuantFormat::None) {
            auto* dst_bf = reinterpret_cast<BF*>(dst);
            common::store_bf16x4(dst_bf + d0, x);
        } else if constexpr (Quant == context::KvQuantFormat::Fp8Group32Ue8m0) {
            float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
            amax       = fmaxf(common::warp_max<8>(amax), kCsa2Fp8MinAmax);
            const auto sc = common::fp8_ue8m0_scale(amax);
            const std::uint32_t lo = common::fp8_quant_code2(x[0], x[1], sc.inverse_scale);
            const std::uint32_t hi = common::fp8_quant_code2(x[2], x[3], sc.inverse_scale);
            *reinterpret_cast<std::uint32_t*>(dst + d0) = lo | (hi << 16);
            if ((tid & 7) == 0) { dst[D + (tid >> 3)] = sc.scale; }
        } else if constexpr (Quant == context::KvQuantFormat::Fp8PerTokenFp32) {
            float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
            amax       = common::warp_max<32>(amax);
            __syncthreads();
            if (lane == 0) { warp_sums[warp] = amax; }
            __syncthreads();
            const float blk_amax =
                fmaxf(fmaxf(fmaxf(warp_sums[0], warp_sums[1]), fmaxf(warp_sums[2], warp_sums[3])),
                      kCsa2Fp8MinAmax);
            const float sc    = blk_amax * (1.0F / 448.0F);
            const float inv_s = 1.0F / sc;
            const std::uint32_t lo = common::fp8_quant_code2(x[0], x[1], inv_s);
            const std::uint32_t hi = common::fp8_quant_code2(x[2], x[3], inv_s);
            *reinterpret_cast<std::uint32_t*>(dst + d0) = lo | (hi << 16);
            if (tid == 0) { a.temp_swa_scales[m] = sc; }
        } else { // Fp8Group128Ue8m0
            float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
            amax       = fmaxf(common::warp_max<32>(amax), kCsa2Fp8MinAmax);
            const auto sc = common::fp8_ue8m0_scale(amax);
            const std::uint32_t lo = common::fp8_quant_code2(x[0], x[1], sc.inverse_scale);
            const std::uint32_t hi = common::fp8_quant_code2(x[2], x[3], sc.inverse_scale);
            *reinterpret_cast<std::uint32_t*>(dst + d0) = lo | (hi << 16);
            if ((tid & 31) == 0) { dst[D + (tid >> 5)] = sc.scale; }
        }

        if (m + static_cast<int>(gridDim.x) < a.total_tokens) { __syncthreads(); }
    }
}

// General kernel for arbitrary head_dim (% 32 == 0), SplitHalf or arbitrary rotary_offset.
template <context::KvQuantFormat Quant, bool Fp32W>
__global__ __launch_bounds__(128) void csa2_swa_prepare_general_kernel(
    const __grid_constant__ SwaPrepareArgs a) {
    extern __shared__ float s_y[];
    __shared__ float warp_sums[4];
    __shared__ float inv_rms_s;

    const int tid    = static_cast<int>(threadIdx.x);
    const int D      = a.head_dim;
    const int half_r = a.rotary_dim >> 1;

    for (int m = static_cast<int>(blockIdx.x); m < a.total_tokens;
         m += static_cast<int>(gridDim.x)) {
        std::uint8_t* dst = a.temp_swa + static_cast<std::size_t>(m) * a.slot_bytes;

        bool live = true;
        int pos   = 0;
        if (a.valid_cols != nullptr) {
            const int b = m / a.tokens_per_seq;
            const int t = m - b * a.tokens_per_seq;
            const int v = a.valid_cols[b];
            if (t >= v) { live = false; }
        }
        if (live) {
            pos = a.positions[m];
            if (pos < 0) { live = false; }
        }

        if (!live) {
            zero_slot_128t(dst, a.slot_bytes, tid);
            if constexpr (Quant == context::KvQuantFormat::Fp8PerTokenFp32) {
                if (tid == 0) { a.temp_swa_scales[m] = 0.0F; }
            }
            continue;
        }

        const BF* src = a.kv_raw + static_cast<std::size_t>(m) * D;
        float sum_sq  = 0.0F;
        for (int d = tid; d < D; d += 128) {
            const float v = __bfloat162float(src[d]);
            s_y[d]        = v;
            sum_sq        = fmaf(v, v, sum_sq);
        }
        sum_sq = common::block_reduce_sum<128>(sum_sq, warp_sums);
        if (tid == 0) { inv_rms_s = rsqrtf(sum_sq / static_cast<float>(D) + a.norm_epsilon); }
        __syncthreads();
        const float inv = inv_rms_s;

        for (int d = tid; d < D; d += 128) {
            const float g = Fp32W ? static_cast<const float*>(a.kv_norm)[d]
                                  : __bfloat162float(static_cast<const BF*>(a.kv_norm)[d]);
            s_y[d]        = s_y[d] * inv * g;
        }
        __syncthreads();

        for (int pair = tid; pair < half_r; pair += 128) {
            float cs, sn;
            compute_rope_cs(a, pos, pair, cs, sn);
            const int i0   = a.rotary_offset + (a.interleaved ? (2 * pair) : pair);
            const int i1   = a.rotary_offset + (a.interleaved ? (2 * pair + 1) : (pair + half_r));
            const float x0 = s_y[i0];
            const float x1 = s_y[i1];
            s_y[i0]        = x0 * cs - x1 * sn;
            s_y[i1]        = x1 * cs + x0 * sn;
        }
        __syncthreads();

        if constexpr (Quant == context::KvQuantFormat::None) {
            auto* dst_bf = reinterpret_cast<BF*>(dst);
            for (int d = tid; d < D; d += 128) { dst_bf[d] = __float2bfloat16_rn(s_y[d]); }
        } else if constexpr (Quant == context::KvQuantFormat::Fp8PerTokenFp32) {
            float amax = kCsa2Fp8MinAmax;
            for (int d = tid; d < D; d += 128) { amax = fmaxf(amax, fabsf(s_y[d])); }
            amax = common::warp_max<32>(amax);
            if ((tid & 31) == 0) { warp_sums[tid >> 5] = amax; }
            __syncthreads();
            const float blk_amax =
                fmaxf(fmaxf(warp_sums[0], warp_sums[1]), fmaxf(warp_sums[2], warp_sums[3]));
            const float sc    = blk_amax * (1.0F / 448.0F);
            const float inv_s = 1.0F / sc;
            if (tid == 0) { a.temp_swa_scales[m] = sc; }
            for (int d = tid; d < D; d += 128) { dst[d] = common::fp8_quant_code(s_y[d], inv_s); }
        } else {
            constexpr int kGroup =
                (Quant == context::KvQuantFormat::Fp8Group32Ue8m0) ? 32 : 128;
            const int num_groups = D / kGroup;
            const int warp       = tid >> 5;
            const int lane       = tid & 31;
            for (int g = warp; g < num_groups; g += 4) {
                const int base = g * kGroup;
                float amax     = kCsa2Fp8MinAmax;
                for (int j = lane; j < kGroup; j += 32) { amax = fmaxf(amax, fabsf(s_y[base + j])); }
                amax          = common::warp_max<32>(amax);
                const auto sc = common::fp8_ue8m0_scale(amax);
                if (lane == 0) { dst[D + g] = sc.scale; }
                for (int j = lane; j < kGroup; j += 32) {
                    dst[base + j] = common::fp8_quant_code(s_y[base + j], sc.inverse_scale);
                }
            }
        }
        __syncthreads();
    }
}

void launch_swa_prepare(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                        const RopeSpec& rope_spec, const Tensor& positions,
                        const Tensor* valid_columns, bool is_ragged, std::int32_t tokens_or_t,
                        std::int32_t batch_or_1, Csa2TempSwaBuffer& temp_swa,
                        const ExecutionView& exec, const char* op_name) {
    if (!exec.valid()) { throw std::invalid_argument(std::string(op_name) + ": invalid ExecutionView"); }
    const int dev = exec.device_id();
    common::check_positive_finite(norm_epsilon, "norm_epsilon", op_name);
    common::check_contiguous_dtype(kv_raw, DType::BF16, "kv_raw", dev, op_name, true);
    if (kv_norm.dtype != DType::BF16 && kv_norm.dtype != DType::FP32) {
        throw std::invalid_argument(std::string(op_name) + ": kv_norm must be BF16 or FP32");
    }
    common::check_device_tensor(kv_norm, "kv_norm", dev, op_name, false);
    if (!kv_norm.is_contiguous() || kv_norm.ne[1] != 1 || kv_norm.ne[2] != 1 || kv_norm.ne[3] != 1) {
        throw std::invalid_argument(std::string(op_name) + ": kv_norm must be contiguous 1D [head_dim]");
    }
    const std::int32_t D = temp_swa.head_dim;
    if (D <= 0 || (D % 32) != 0 || kv_norm.ne[0] != D) {
        throw std::invalid_argument(std::string(op_name) + ": head_dim mismatch or not multiple of 32");
    }
    common::validate_csa2_rope_spec(rope_spec, D, op_name);
    const std::int32_t rdim = rope_spec.rotary_dim == 0 ? D : rope_spec.rotary_dim;
    const float* inv_freq   = nullptr;
    if (rope_spec.inv_freq != nullptr) {
        common::check_contiguous_dtype(*rope_spec.inv_freq, DType::FP32, "rope_spec.inv_freq", dev,
                                       op_name, false);
        if (rope_spec.inv_freq->ne[0] != rdim / 2 || rope_spec.inv_freq->ne[1] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": inv_freq shape mismatch");
        }
        inv_freq = static_cast<const float*>(rope_spec.inv_freq->data);
    }

    common::validate_csa2_temp_swa_buffer(temp_swa, is_ragged, tokens_or_t, batch_or_1, dev, op_name);
    if (is_ragged) {
        if (kv_raw.ne[0] != D || kv_raw.ne[1] != tokens_or_t || kv_raw.ne[2] != 1 ||
            kv_raw.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": kv_raw ragged shape must be [D, N]");
        }
    } else {
        if (kv_raw.ne[0] != D || kv_raw.ne[1] != tokens_or_t || kv_raw.ne[2] != batch_or_1 ||
            kv_raw.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": kv_raw batched shape must be [D, T, B]");
        }
    }
    common::check_disjoint(kv_raw, temp_swa.data, "kv_raw and temp_swa", op_name);

    const std::int32_t total_tokens = is_ragged ? tokens_or_t : (tokens_or_t * batch_or_1);
    common::check_contiguous_dtype(positions, DType::I32, "positions", dev, op_name, true);
    if (is_ragged) {
        if (positions.ne[0] != total_tokens || positions.ne[1] != 1 || positions.ne[2] != 1 ||
            positions.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": ragged positions must be I32 [N]");
        }
    } else {
        if (positions.ne[0] != tokens_or_t || positions.ne[1] != batch_or_1 ||
            positions.ne[2] != 1 || positions.ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": batched positions must be I32 [T, B]");
        }
    }

    const std::int32_t* valid_ptr = nullptr;
    if (valid_columns != nullptr && valid_columns->data != nullptr &&
        common::tensor_numel(*valid_columns) > 0) {
        common::check_contiguous_dtype(*valid_columns, DType::I32, "valid_columns", dev, op_name,
                                       false);
        if (valid_columns->ne[0] != batch_or_1 || valid_columns->ne[1] != 1 ||
            valid_columns->ne[2] != 1 || valid_columns->ne[3] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": valid_columns must be I32 [B]");
        }
        valid_ptr = static_cast<const std::int32_t*>(valid_columns->data);
    }

    if (total_tokens <= 0) { return; }

    Csa2KvFormat fmt{};
    fmt.swa_kv_quant              = temp_swa.quant;
    const std::int32_t slot_bytes = static_cast<std::int32_t>(fmt.swa_code_row_bytes(D));
    const double log_theta        = std::log(static_cast<double>(rope_spec.theta));
    const int half_r              = rdim / 2;

    SwaPrepareArgs args{};
    args.kv_raw          = static_cast<const BF*>(kv_raw.data);
    args.kv_norm         = kv_norm.data;
    args.positions       = static_cast<const std::int32_t*>(positions.data);
    args.valid_cols      = valid_ptr;
    args.inv_freq        = inv_freq;
    args.temp_swa        = static_cast<std::uint8_t*>(temp_swa.data.data);
    args.temp_swa_scales = Csa2KvFormat::swa_is_planar(temp_swa.quant)
                               ? static_cast<float*>(temp_swa.scales.data)
                               : nullptr;
    args.log_theta_f     = static_cast<float>(log_theta);
    args.norm_epsilon    = norm_epsilon;
    args.attention_scale = rope_spec.attention_scale;
    args.head_dim        = D;
    args.rotary_dim      = rdim;
    args.rotary_offset   = rope_spec.rotary_offset;
    args.tokens_per_seq  = tokens_or_t;
    args.num_seqs        = batch_or_1;
    args.total_tokens    = total_tokens;
    args.slot_bytes      = slot_bytes;
    args.t_div           = FastDiv32Prep::make(static_cast<std::uint32_t>(std::max(1, tokens_or_t)));
    args.interleaved     = (rope_spec.layout == RopeLayout::Interleaved);
    args.inverse         = rope_spec.inverse;
    args.use_host_freq   = (inv_freq == nullptr && half_r <= kMaxHostFreqPairs);
    if (args.use_host_freq) {
        for (int k = 0; k < 6; ++k) {
            const double pw =
                std::exp(-log_theta * (static_cast<double>(1 << k) / static_cast<double>(half_r)));
            const float hi = static_cast<float>(pw);
            args.pow_hi[k] = hi;
            args.pow_lo[k] = static_cast<float>(pw - static_cast<double>(hi));
        }
    }

    const unsigned grid = static_cast<unsigned>(std::min<std::int32_t>(total_tokens, 65535));
    auto stream         = cuda_stream_of(exec);
    const bool fp32_w   = (kv_norm.dtype == DType::FP32);
    const std::size_t dst_align_req =
        (temp_swa.quant == context::KvQuantFormat::None)
            ? 16U
            : (temp_swa.quant == context::KvQuantFormat::Fp8Group32Ue8m0 ? 8U : 4U);
    const bool fast_512_warp =
        (temp_swa.quant != context::KvQuantFormat::Fp8PerTokenFp32) && (D == 512) &&
        args.interleaved && (args.rotary_offset == 448) && (args.rotary_dim == 64) &&
        common::is_aligned_ptr(kv_raw.data, 16) && common::is_aligned_ptr(kv_norm.data, 16) &&
        common::is_aligned_ptr(temp_swa.data.data, dst_align_req);
    const bool fast_512 = (D == 512 && args.interleaved && (args.rotary_offset & 3) == 0 &&
                           (args.rotary_dim & 3) == 0 &&
                           common::is_aligned_ptr(kv_raw.data, 8) &&
                           common::is_aligned_ptr(kv_norm.data, fp32_w ? 16 : 8) &&
                           common::is_aligned_ptr(temp_swa.data.data, 4));

    auto dispatch = [&]<context::KvQuantFormat Q, bool FW>() {
        if constexpr (Q != context::KvQuantFormat::Fp8PerTokenFp32) {
            if (fast_512_warp) {
                if (total_tokens <= 512) {
                    csa2_swa_prepare_d512_warp_kernel<Q, FW, 1>
                        <<<static_cast<unsigned>(total_tokens), 32, 0, stream>>>(args);
                } else {
                    const unsigned blk_grid = static_cast<unsigned>(
                        std::min<std::int32_t>((total_tokens + 3) / 4, 65535));
                    csa2_swa_prepare_d512_warp_kernel<Q, FW, 4>
                        <<<blk_grid, 128, 0, stream>>>(args);
                }
                return;
            }
        }
        if (fast_512) {
            csa2_swa_prepare_d512_interleaved_kernel<Q, FW><<<grid, 128, 0, stream>>>(args);
        } else {
            const std::size_t smem = static_cast<std::size_t>(D) * sizeof(float);
            csa2_swa_prepare_general_kernel<Q, FW><<<grid, 128, smem, stream>>>(args);
        }
    };

    switch (temp_swa.quant) {
    case context::KvQuantFormat::None:
        if (fp32_w) dispatch.template operator()<context::KvQuantFormat::None, true>();
        else dispatch.template operator()<context::KvQuantFormat::None, false>();
        break;
    case context::KvQuantFormat::Fp8Group32Ue8m0:
        if (fp32_w) dispatch.template operator()<context::KvQuantFormat::Fp8Group32Ue8m0, true>();
        else dispatch.template operator()<context::KvQuantFormat::Fp8Group32Ue8m0, false>();
        break;
    case context::KvQuantFormat::Fp8Group128Ue8m0:
        if (fp32_w) dispatch.template operator()<context::KvQuantFormat::Fp8Group128Ue8m0, true>();
        else dispatch.template operator()<context::KvQuantFormat::Fp8Group128Ue8m0, false>();
        break;
    case context::KvQuantFormat::Fp8PerTokenFp32:
        if (fp32_w) dispatch.template operator()<context::KvQuantFormat::Fp8PerTokenFp32, true>();
        else dispatch.template operator()<context::KvQuantFormat::Fp8PerTokenFp32, false>();
        break;
    default:
        throw std::invalid_argument(std::string(op_name) + ": unsupported SWA KvQuantFormat");
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void run_swa_prepare_batched(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                             const RopeSpec& rope_spec, const Tensor& positions,
                             const Tensor& valid_columns, Csa2TempSwaBuffer& temp_swa,
                             const ExecutionView& exec) {
    const std::int32_t T = temp_swa.data.ne[1];
    const std::int32_t B = temp_swa.data.ne[2];
    launch_swa_prepare(kv_raw, kv_norm, norm_epsilon, rope_spec, positions, &valid_columns, false,
                       T, B, temp_swa, exec, "csa2_swa_prepare(batched)");
}

void run_swa_prepare_ragged(const Tensor& kv_raw, const Tensor& kv_norm, float norm_epsilon,
                            const RopeSpec& rope_spec, const RaggedBatchView& batch,
                            Csa2TempSwaBuffer& temp_swa, const ExecutionView& exec) {
    if (batch.num_seqs < 1 || batch.total_tokens < 0) {
        throw std::invalid_argument("csa2_swa_prepare(ragged): invalid RaggedBatchView");
    }
    launch_swa_prepare(kv_raw, kv_norm, norm_epsilon, rope_spec, batch.positions, nullptr, true,
                       batch.total_tokens, 1, temp_swa, exec, "csa2_swa_prepare(ragged)");
}

} // namespace ninfer::ops::sm12x_attn::csa2
