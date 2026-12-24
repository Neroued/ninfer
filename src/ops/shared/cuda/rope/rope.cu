#include "cuda_bridge.h"
#include "ninfer/ops/rope.h"
#include "common/base/operands.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

enum class PosMode : int {
    Text1D   = 0, // positions [T]
    Vision2D = 1, // positions [T, 2]
    MRope3D  = 2, // positions [T, 3]
};

struct RopeDeviceParams {
    const std::int32_t* positions = nullptr;
    const float* inv_freq         = nullptr;
    float log_theta               = 0.0F;
    float attention_scale         = 1.0F;
    int head_dim                  = 0;
    int rotary_dim                = 0;
    int half_r                    = 0;
    int tokens                    = 0;
    int pos_mode                  = 0;
    int mrope_sec[3]              = {0, 0, 0};
    bool mrope_sectioned          = false;
    bool mrope_interleaved        = false;
    bool vision_2d_swap           = false;
    bool interleaved              = false;
};

__device__ __forceinline__ int resolve_mrope_axis(const RopeDeviceParams& p, int pair) {
    if (p.mrope_sectioned && p.mrope_interleaved) {
        const int candidate = pair % 3;
        return pair / 3 < p.mrope_sec[candidate] ? candidate : 0;
    }
    if (p.mrope_sectioned) {
        if (pair < p.mrope_sec[0]) return 0;
        if (pair < p.mrope_sec[0] + p.mrope_sec[1]) return 1;
        return 2;
    }
    return pair % 3;
}

__device__ __forceinline__ float compute_rope_angle(const RopeDeviceParams& p, int pair, int tok) {
    float freq = 0.0F;
    int pos    = 0;
    if (p.pos_mode == static_cast<int>(PosMode::Text1D)) {
        pos  = p.positions[tok];
        freq = p.inv_freq ? p.inv_freq[pair]
                          : __expf(-p.log_theta * (2.0F * static_cast<float>(pair) /
                                                   static_cast<float>(p.rotary_dim)));
    } else if (p.pos_mode == static_cast<int>(PosMode::Vision2D)) {
        const int half_pairs = p.half_r >> 1;
        const bool second    = pair >= half_pairs;
        const int axis       = p.vision_2d_swap ? (second ? 0 : 1) : (second ? 1 : 0);
        const int local_pair = second ? (pair - half_pairs) : pair;
        pos                  = p.positions[static_cast<std::int64_t>(axis) * p.tokens + tok];
        freq                 = p.inv_freq ? p.inv_freq[pair]
                                          : __expf(-p.log_theta * (static_cast<float>(local_pair) /
                                                                   static_cast<float>(half_pairs)));
    } else {
        const int axis = resolve_mrope_axis(p, pair);
        pos            = p.positions[static_cast<std::int64_t>(axis) * p.tokens + tok];
        freq           = p.inv_freq ? p.inv_freq[pair]
                                    : __expf(-p.log_theta * (2.0F * static_cast<float>(pair) /
                                                             static_cast<float>(p.rotary_dim)));
    }
    // Range-reduce in FP64 so large positions (>100K) retain exact phase accuracy
    const double angle = static_cast<double>(pos) * static_cast<double>(freq);
    return static_cast<float>(
        angle - nearbyint(angle * 0.159154943091895336) * 6.28318530717958648);
}

template <int HalfR>
struct RopeFreqTable {
    double value[HalfR];
};

template <int HalfR>
RopeFreqTable<HalfR> make_rope_freq_table(float theta) {
    RopeFreqTable<HalfR> table{};
    for (int i = 0; i < HalfR; ++i) {
        table.value[i] = std::pow(static_cast<double>(theta), -static_cast<double>(i) / HalfR);
    }
    return table;
}

template <int HalfR>
const RopeFreqTable<HalfR>& cached_rope_freq_table(float theta, RopeFreqTable<HalfR>& scratch) {
    static const auto t_1e7 = make_rope_freq_table<HalfR>(1.0e7F);
    static const auto t_1e6 = make_rope_freq_table<HalfR>(1.0e6F);
    static const auto t_5e5 = make_rope_freq_table<HalfR>(5.0e5F);
    static const auto t_1e5 = make_rope_freq_table<HalfR>(1.0e5F);
    static const auto t_1e4 = make_rope_freq_table<HalfR>(1.0e4F);
    if (theta == 1.0e7F) return t_1e7;
    if (theta == 1.0e6F) return t_1e6;
    if (theta == 5.0e5F) return t_5e5;
    if (theta == 1.0e5F) return t_1e5;
    if (theta == 1.0e4F) return t_1e4;
    scratch = make_rope_freq_table<HalfR>(theta);
    return scratch;
}

template <int HalfR>
__device__ __forceinline__ void compute_pair_sincos(const RopeDeviceParams& p,
                                                    const RopeFreqTable<HalfR>& freqs, int pair,
                                                    int tok, float& sn, float& cs) {
    const int pos =
        (p.pos_mode == static_cast<int>(PosMode::Text1D))
            ? p.positions[tok]
            : p.positions[static_cast<std::int64_t>(resolve_mrope_axis(p, pair)) * p.tokens + tok];
    const double freq  = p.inv_freq ? static_cast<double>(p.inv_freq[pair]) : freqs.value[pair];
    const double angle = static_cast<double>(pos) * freq;
    if (fabs(angle) <= 2147483648.0) {
        const float reduced = static_cast<float>(
            fma(-nearbyint(angle * 0.159154943091895336), 6.28318530717958648, angle));
        sincosf(reduced, &sn, &cs);
    } else {
        double ds = 0.0, dc = 1.0;
        sincos(angle, &ds, &dc);
        sn = static_cast<float>(ds);
        cs = static_cast<float>(dc);
    }
    cs *= p.attention_scale;
    sn *= p.attention_scale;
}

template <bool BypassL1>
__device__ __forceinline__ uint4 load_bf16x8_raw(const __nv_bfloat16* ptr) {
    if constexpr (BypassL1) {
        return __ldcg(reinterpret_cast<const uint4*>(ptr));
    } else {
        return common::load_vec<uint4>(ptr);
    }
}

__device__ __forceinline__ void unpack_bf16x8(uint4 raw, float (&vals)[8]) {
    unsigned lo, hi;
    common::unpack_bf16x2_to_fp32_bits(raw.x, lo, hi);
    vals[0] = __uint_as_float(lo);
    vals[1] = __uint_as_float(hi);
    common::unpack_bf16x2_to_fp32_bits(raw.y, lo, hi);
    vals[2] = __uint_as_float(lo);
    vals[3] = __uint_as_float(hi);
    common::unpack_bf16x2_to_fp32_bits(raw.z, lo, hi);
    vals[4] = __uint_as_float(lo);
    vals[5] = __uint_as_float(hi);
    common::unpack_bf16x2_to_fp32_bits(raw.w, lo, hi);
    vals[6] = __uint_as_float(lo);
    vals[7] = __uint_as_float(hi);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&vals)[8]) {
    return uint4{
        common::pack_bf16x2(vals[0], vals[1]),
        common::pack_bf16x2(vals[2], vals[3]),
        common::pack_bf16x2(vals[4], vals[5]),
        common::pack_bf16x2(vals[6], vals[7]),
    };
}

__device__ __forceinline__ std::uint32_t pack_bf16x2_f64(double lo, double hi) {
    const __nv_bfloat162 packed = __halves2bfloat162(__double2bfloat16(lo), __double2bfloat16(hi));
    return common::load_vec<std::uint32_t>(&packed);
}

__device__ __forceinline__ uint4 pack_bf16x8_f64(const double (&vals)[8]) {
    return uint4{
        pack_bf16x2_f64(vals[0], vals[1]),
        pack_bf16x2_f64(vals[2], vals[3]),
        pack_bf16x2_f64(vals[4], vals[5]),
        pack_bf16x2_f64(vals[6], vals[7]),
    };
}

__device__ __forceinline__ double shfl_xor_f64(unsigned mask, double val, int lane_mask,
                                               int width = 32) {
    const int lo = __shfl_xor_sync(mask, __double2loint(val), lane_mask, width);
    const int hi = __shfl_xor_sync(mask, __double2hiint(val), lane_mask, width);
    return __hiloint2double(hi, lo);
}

template <int Lanes, int HeadDim>
__device__ __forceinline__ float compute_head_inv(const float (&vals)[8], float eps,
                                                  unsigned sub_mask) {
    float s0 = 0.0F, s1 = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
        s0 = fmaf(vals[j], vals[j], s0);
        s1 = fmaf(vals[j + 1], vals[j + 1], s1);
    }
    const float sum  = common::warp_sum<Lanes>(s0 + s1, sub_mask);
    const float mean = sum * (1.0F / static_cast<float>(HeadDim)) + eps;
    if (mean >= FLT_MIN && mean <= FLT_MAX) { return rsqrtf(mean); }

    double wide_sum = 0.0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const double d = static_cast<double>(vals[j]);
        wide_sum       = fma(d, d, wide_sum);
    }
    wide_sum = common::warp_sum<Lanes>(wide_sum, sub_mask);
    return static_cast<float>(
        rsqrt(wide_sum * (1.0 / static_cast<double>(HeadDim)) + static_cast<double>(eps)));
}

// ============================================================================
// Specialized 128-bit vectorized fused RMSNorm + SplitHalf RoPE kernels:
//   1. D=256, R=64 (Qwen3.5/3.8 full-attention & MTP, 1D or 3D M-RoPE)
//      - 1 warp (32 lanes) owns 1 head; each lane loads/stores 1 uint4 (8 BF16).
//      - Rotary dims [0..63] sit in lanes 0..7; partner (i, i+32) is lane ^ 4.
//      - Non-rotary dims [64..255] sit in lanes 8..31 (no rotation, 128-bit store).
//      - Small-T uses 1 head/CTA WarpLocal (0 SMEM, 0 __syncthreads, L1 bypass).
//      - Large-T uses 8 heads/CTA with SMEM phase sharing overlapped with loads+norm.
//   2. D=128, R=128 (DFlash/DFlash2/DSpark/Inkling2/GLM, 1D or 3D M-RoPE)
//      - 1 half-warp (16 lanes) owns 1 head; each lane loads/stores 1 uint4 (8 BF16).
//      - Partner (i, i+64) is lane ^ 8 within each 16-lane half-warp.
//      - 8 heads/CTA (4 warps) with stride-9 bank-conflict-free SMEM beats 1-warp
//        WarpLocal across the entire T=1..4096 range on RTX 5090 (half SFU latency).
// ============================================================================

__device__ __forceinline__ void apply_d256_r64_epilogue(__nv_bfloat16* head_ptr, int lane,
                                                        const float (&x)[8], const float (&w)[8],
                                                        float inv, bool large_gain,
                                                        const float (&c)[8], const float (&s)[8]) {
    const bool is_rot = lane < 8;
    const bool is_hi  = (lane & 4) != 0;
    if (!large_gain) {
        float n[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { n[j] = x[j] * inv * w[j]; }
        float out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float partner = __shfl_xor_sync(common::kFullWarpMask, n[j], 4);
            if (is_rot) {
                out[j] = is_hi ? fmaf(partner, s[j], n[j] * c[j])
                               : fmaf(-partner, s[j], n[j] * c[j]);
            } else {
                out[j] = n[j];
            }
        }
        common::store_vec(head_ptr + lane * 8, pack_bf16x8(out));
        return;
    }

    double n[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        n[j] = static_cast<double>(x[j]) * static_cast<double>(inv) * static_cast<double>(w[j]);
    }
    double out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const double partner = shfl_xor_f64(common::kFullWarpMask, n[j], 4);
        if (is_rot) {
            const double cd = static_cast<double>(c[j]);
            const double sd = static_cast<double>(s[j]);
            out[j]          = is_hi ? (n[j] * cd + partner * sd) : (n[j] * cd - partner * sd);
        } else {
            out[j] = n[j];
        }
    }
    common::store_vec(head_ptr + lane * 8, pack_bf16x8_f64(out));
}

template <bool BypassL1>
__launch_bounds__(32) __global__ void rmsnorm_rope_d256_r64_warplocal_kernel(
    __nv_bfloat16* __restrict__ q, std::size_t q_tok_stride, int hq,
    const __nv_bfloat16* __restrict__ qw, __nv_bfloat16* __restrict__ k, std::size_t k_tok_stride,
    int hk, const __nv_bfloat16* __restrict__ kw, int tok_offset, float eps, bool unit_offset,
    RopeDeviceParams p, const __grid_constant__ RopeFreqTable<32> freqs) {
    const int lane        = static_cast<int>(threadIdx.x);
    const int total_heads = hq + hk;
    const int tok         = tok_offset + static_cast<int>(blockIdx.x) / total_heads;
    const int head_all    = static_cast<int>(blockIdx.x) % total_heads;
    const bool is_k       = head_all >= hq;
    const int h           = is_k ? (head_all - hq) : head_all;

    __nv_bfloat16* head_ptr = reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<std::uint8_t*>(is_k ? k : q) +
        static_cast<std::size_t>(tok) * (is_k ? k_tok_stride : q_tok_stride) +
        static_cast<std::size_t>(h) * 512ULL);
    const __nv_bfloat16* wptr = is_k ? kw : qw;

    // Issue 128-bit loads before SFU phase evaluation to hide global memory latency.
    const uint4 raw_x = load_bf16x8_raw<BypassL1>(head_ptr + lane * 8);
    const uint4 raw_w = common::load_ldg<uint4>(wptr + lane * 8);

    float lane_sn = 0.0F, lane_cs = 1.0F;
    compute_pair_sincos<32>(p, freqs, lane, tok, lane_sn, lane_cs);

    float x[8], w[8];
    unpack_bf16x8(raw_x, x);
    unpack_bf16x8(raw_w, w);
    if (unit_offset) {
#pragma unroll
        for (int j = 0; j < 8; ++j) { w[j] += 1.0F; }
    }
    const float inv = compute_head_inv<32, 256>(x, eps, common::kFullWarpMask);

    constexpr float kMaxF32Gain = 0x1p14F;
    float max_w                 = 0.0F;
#pragma unroll
    for (int j = 0; j < 8; ++j) { max_w = fmaxf(max_w, fabsf(w[j])); }
    const bool large_gain = __any_sync(common::kFullWarpMask, max_w > kMaxF32Gain);

    const bool is_rot = lane < 8;
    const int base_p  = (lane & 3) * 8;
    float c[8], s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int src = is_rot ? (base_p + j) : 0;
        c[j]          = __shfl_sync(common::kFullWarpMask, lane_cs, src);
        s[j]          = __shfl_sync(common::kFullWarpMask, lane_sn, src);
    }
    apply_d256_r64_epilogue(head_ptr, lane, x, w, inv, large_gain, c, s);
}

template <int HeadsPerBlock>
__launch_bounds__(HeadsPerBlock * 32) __global__ void rmsnorm_rope_d256_r64_shared_kernel(
    __nv_bfloat16* __restrict__ q, std::size_t q_tok_stride, int hq,
    const __nv_bfloat16* __restrict__ qw, __nv_bfloat16* __restrict__ k, std::size_t k_tok_stride,
    int hk, const __nv_bfloat16* __restrict__ kw, int groups_per_tok, int tok_offset, float eps,
    bool unit_offset, RopeDeviceParams p, const __grid_constant__ RopeFreqTable<32> freqs) {
    __shared__ float cos_s[32];
    __shared__ float sin_s[32];

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int tok         = tok_offset + static_cast<int>(blockIdx.x) / groups_per_tok;
    const int group       = static_cast<int>(blockIdx.x) % groups_per_tok;
    const int head_all    = group * HeadsPerBlock + warp;
    const bool valid      = head_all < (hq + hk);

    __nv_bfloat16* head_ptr = nullptr;
    uint4 raw_x{}, raw_w{};
    if (valid) {
        const bool is_k = head_all >= hq;
        const int h     = is_k ? (head_all - hq) : head_all;
        head_ptr        = reinterpret_cast<__nv_bfloat16*>(
            reinterpret_cast<std::uint8_t*>(is_k ? k : q) +
            static_cast<std::size_t>(tok) * (is_k ? k_tok_stride : q_tok_stride) +
            static_cast<std::size_t>(h) * 512ULL);
        const __nv_bfloat16* wptr = is_k ? kw : qw;
        raw_x = common::load_vec<uint4>(head_ptr + lane * 8);
        raw_w = common::load_ldg<uint4>(wptr + lane * 8);
    }

    // Overlap Warp 0's 32-pair phase computation with all warps' loads and RMSNorm reduction.
    if (tid < 32) {
        float sn = 0.0F, cs = 1.0F;
        compute_pair_sincos<32>(p, freqs, tid, tok, sn, cs);
        cos_s[tid] = cs;
        sin_s[tid] = sn;
    }

    float x[8], w[8];
    float inv       = 0.0F;
    bool large_gain = false;
    if (valid) {
        unpack_bf16x8(raw_x, x);
        unpack_bf16x8(raw_w, w);
        if (unit_offset) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { w[j] += 1.0F; }
        }
        inv                         = compute_head_inv<32, 256>(x, eps, common::kFullWarpMask);
        constexpr float kMaxF32Gain = 0x1p14F;
        float max_w                 = 0.0F;
#pragma unroll
        for (int j = 0; j < 8; ++j) { max_w = fmaxf(max_w, fabsf(w[j])); }
        large_gain = __any_sync(common::kFullWarpMask, max_w > kMaxF32Gain);
    }

    __syncthreads();
    if (!valid) { return; }

    const bool is_rot = lane < 8;
    const int base_p  = (lane & 3) * 8;
    float c[8], s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (is_rot) {
            c[j] = cos_s[base_p + j];
            s[j] = sin_s[base_p + j];
        } else {
            c[j] = 1.0F;
            s[j] = 0.0F;
        }
    }
    apply_d256_r64_epilogue(head_ptr, lane, x, w, inv, large_gain, c, s);
}

__device__ __forceinline__ void apply_d128_r128_epilogue(__nv_bfloat16* head_ptr, int hlane,
                                                         bool valid, unsigned sub_mask,
                                                         const float (&x)[8], const float (&w)[8],
                                                         float inv, bool large_gain,
                                                         const float (&c)[8],
                                                         const float (&s)[8]) {
    const bool is_hi = (hlane & 8) != 0;
    if (!large_gain) {
        float n[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) { n[j] = x[j] * inv * w[j]; }
        float out[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float partner = __shfl_xor_sync(sub_mask, n[j], 8, 16);
            out[j]              = is_hi ? fmaf(partner, s[j], n[j] * c[j])
                                        : fmaf(-partner, s[j], n[j] * c[j]);
        }
        if (valid) { common::store_vec(head_ptr + hlane * 8, pack_bf16x8(out)); }
        return;
    }

    double n[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        n[j] = static_cast<double>(x[j]) * static_cast<double>(inv) * static_cast<double>(w[j]);
    }
    double out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const double partner = shfl_xor_f64(sub_mask, n[j], 8, 16);
        const double cd      = static_cast<double>(c[j]);
        const double sd      = static_cast<double>(s[j]);
        out[j]               = is_hi ? (n[j] * cd + partner * sd) : (n[j] * cd - partner * sd);
    }
    if (valid) { common::store_vec(head_ptr + hlane * 8, pack_bf16x8_f64(out)); }
}

template <int HeadsPerBlock>
__launch_bounds__(HeadsPerBlock * 16) __global__ void rmsnorm_rope_d128_r128_shared_kernel(
    __nv_bfloat16* __restrict__ q, std::size_t q_tok_stride, int hq,
    const __nv_bfloat16* __restrict__ qw, __nv_bfloat16* __restrict__ k, std::size_t k_tok_stride,
    int hk, const __nv_bfloat16* __restrict__ kw, int groups_per_tok, int tok_offset, float eps,
    bool unit_offset, RopeDeviceParams p, const __grid_constant__ RopeFreqTable<64> freqs) {
    static_assert(HeadsPerBlock >= 4 && (HeadsPerBlock % 2) == 0);
    // Pad each 8-element group to stride 9 so all 8 half-warp groups hit distinct SMEM banks.
    __shared__ float cos_s[72];
    __shared__ float sin_s[72];

    const int tid        = static_cast<int>(threadIdx.x);
    const int hlane      = tid & 15;
    const int half_warp  = (tid & 31) >> 4;
    const unsigned hmask = half_warp == 0 ? 0x0000ffffu : 0xffff0000u;
    const int tok        = tok_offset + static_cast<int>(blockIdx.x) / groups_per_tok;
    const int group      = static_cast<int>(blockIdx.x) % groups_per_tok;
    const int head_all   = group * HeadsPerBlock + (tid >> 4);
    const bool valid     = head_all < (hq + hk);

    __nv_bfloat16* head_ptr = nullptr;
    uint4 raw_x{}, raw_w{};
    if (valid) {
        const bool is_k = head_all >= hq;
        const int h     = is_k ? (head_all - hq) : head_all;
        head_ptr        = reinterpret_cast<__nv_bfloat16*>(
            reinterpret_cast<std::uint8_t*>(is_k ? k : q) +
            static_cast<std::size_t>(tok) * (is_k ? k_tok_stride : q_tok_stride) +
            static_cast<std::size_t>(h) * 256ULL);
        const __nv_bfloat16* wptr = is_k ? kw : qw;
        raw_x = common::load_vec<uint4>(head_ptr + hlane * 8);
        raw_w = common::load_ldg<uint4>(wptr + hlane * 8);
    }

    if (tid < 64) {
        float sn = 0.0F, cs = 1.0F;
        compute_pair_sincos<64>(p, freqs, tid, tok, sn, cs);
        const int slot = (tid >> 3) * 9 + (tid & 7);
        cos_s[slot]    = cs;
        sin_s[slot]    = sn;
    }

    float x[8]{}, w[8]{};
    float inv       = 0.0F;
    bool large_gain = false;
    if (valid) {
        unpack_bf16x8(raw_x, x);
        unpack_bf16x8(raw_w, w);
        if (unit_offset) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { w[j] += 1.0F; }
        }
        inv                         = compute_head_inv<16, 128>(x, eps, hmask);
        constexpr float kMaxF32Gain = 0x1p14F;
        float max_w                 = 0.0F;
#pragma unroll
        for (int j = 0; j < 8; ++j) { max_w = fmaxf(max_w, fabsf(w[j])); }
        large_gain = __any_sync(hmask, max_w > kMaxF32Gain);
    }

    __syncthreads();
    if (!valid) { return; }

    const int smem_base = (hlane & 7) * 9;
    float c[8], s[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = cos_s[smem_base + j];
        s[j] = sin_s[smem_base + j];
    }
    apply_d128_r128_epilogue(head_ptr, hlane, true, hmask, x, w, inv, large_gain, c, s);
}

// Fast token-shared SMEM RoPE kernel for half_r <= 128 (head_dim <= 256):
// Each CTA processes up to 8 heads of ONE token, computing cos/sin ONCE per token in SMEM
// (8x less SFU math!) and using coalesced bf16x2 32-bit loads/stores when aligned.
__launch_bounds__(256) __global__ void rope_shared_phase_kernel(
    __nv_bfloat16* __restrict__ q, std::size_t q_tok_stride, int hq,
    __nv_bfloat16* __restrict__ k, std::size_t k_tok_stride, int hk, int groups_per_tok,
    RopeDeviceParams p) {
    __shared__ float cos_s[128];
    __shared__ float sin_s[128];

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int tok         = static_cast<int>(blockIdx.x) / groups_per_tok;
    const int group       = static_cast<int>(blockIdx.x) - tok * groups_per_tok;
    const int total_heads = hq + hk;

    if (tid < p.half_r) {
        const float angle = compute_rope_angle(p, tid, tok);
        float sn = 0.0F, cs = 1.0F;
        sincosf(angle, &sn, &cs);
        cos_s[tid] = cs * p.attention_scale;
        sin_s[tid] = sn * p.attention_scale;
    }
    __syncthreads();

    const int head_all = group * 8 + warp;
    if (head_all >= total_heads) { return; }

    const bool is_k    = head_all >= hq;
    const int h        = is_k ? (head_all - hq) : head_all;
    __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<std::uint8_t*>(is_k ? k : q) +
        static_cast<std::size_t>(tok) * (is_k ? k_tok_stride : q_tok_stride) +
        static_cast<std::size_t>(h) * static_cast<std::size_t>(p.head_dim) * 2ULL);

    if (!p.interleaved && (p.half_r & 1) == 0 &&
        (reinterpret_cast<std::uintptr_t>(ptr) & 3U) == 0U) {
        auto* ptr2       = reinterpret_cast<__nv_bfloat162*>(ptr);
        const int half2  = p.half_r >> 1;
        for (int i = lane; i < half2; i += 32) {
            const float2 a  = __bfloat1622float2(ptr2[i]);
            const float2 b  = __bfloat1622float2(ptr2[i + half2]);
            const float c0  = cos_s[2 * i];
            const float s0  = sin_s[2 * i];
            const float c1  = cos_s[2 * i + 1];
            const float s1  = sin_s[2 * i + 1];
            ptr2[i]         = __floats2bfloat162_rn(a.x * c0 - b.x * s0, a.y * c1 - b.y * s1);
            ptr2[i + half2] = __floats2bfloat162_rn(b.x * c0 + a.x * s0, b.y * c1 + a.y * s1);
        }
    } else if (p.interleaved && (reinterpret_cast<std::uintptr_t>(ptr) & 3U) == 0U) {
        auto* ptr2 = reinterpret_cast<__nv_bfloat162*>(ptr);
        for (int pair = lane; pair < p.half_r; pair += 32) {
            const float2 v = __bfloat1622float2(ptr2[pair]);
            const float c  = cos_s[pair];
            const float s  = sin_s[pair];
            ptr2[pair]     = __floats2bfloat162_rn(v.x * c - v.y * s, v.y * c + v.x * s);
        }
    } else {
        for (int pair = lane; pair < p.half_r; pair += 32) {
            const int i0   = p.interleaved ? (2 * pair) : pair;
            const int i1   = p.interleaved ? (2 * pair + 1) : (pair + p.half_r);
            const float x0 = __bfloat162float(ptr[i0]);
            const float x1 = __bfloat162float(ptr[i1]);
            const float c  = cos_s[pair];
            const float s  = sin_s[pair];
            ptr[i0]        = __float2bfloat16_rn(x0 * c - x1 * s);
            ptr[i1]        = __float2bfloat16_rn(x1 * c + x0 * s);
        }
    }
}

__global__ void rope_generic_kernel(__nv_bfloat16* __restrict__ q, std::size_t q_tok_stride, int hq,
                                    __nv_bfloat16* __restrict__ k, std::size_t k_tok_stride, int hk,
                                    RopeDeviceParams p) {
    const int total_heads = hq + hk;
    const std::int64_t total_pairs =
        static_cast<std::int64_t>(p.tokens) * total_heads * p.half_r;
    for (std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_pairs; idx += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
        const int pair        = static_cast<int>(idx % p.half_r);
        const std::int64_t ht = idx / p.half_r;
        const int head_all    = static_cast<int>(ht % total_heads);
        const int tok         = static_cast<int>(ht / total_heads);

        const bool is_k    = head_all >= hq;
        const int h        = is_k ? (head_all - hq) : head_all;
        __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(
            reinterpret_cast<std::uint8_t*>(is_k ? k : q) +
            static_cast<std::size_t>(tok) * (is_k ? k_tok_stride : q_tok_stride) +
            static_cast<std::size_t>(h) * static_cast<std::size_t>(p.head_dim) * 2ULL);

        const float angle = compute_rope_angle(p, pair, tok);
        float s = 0.0F, c = 1.0F;
        sincosf(angle, &s, &c);
        c *= p.attention_scale;
        s *= p.attention_scale;

        const int i0   = p.interleaved ? (2 * pair) : pair;
        const int i1   = p.interleaved ? (2 * pair + 1) : (pair + p.half_r);
        const float x0 = __bfloat162float(ptr[i0]);
        const float x1 = __bfloat162float(ptr[i1]);
        ptr[i0]        = __float2bfloat16_rn(x0 * c - x1 * s);
        ptr[i1]        = __float2bfloat16_rn(x1 * c + x0 * s);
    }
}

template <bool Fp32W>
__device__ __forceinline__ float load_norm_w(const void* w, int idx, bool unit_offset) {
    const float v = Fp32W ? static_cast<const float*>(w)[idx]
                          : __bfloat162float(static_cast<const __nv_bfloat16*>(w)[idx]);
    return unit_offset ? (1.0F + v) : v;
}

template <bool Fp32W>
__device__ __forceinline__ float2 load_norm_w2(const void* w, int pair_idx, bool unit_offset) {
    float2 v = Fp32W ? reinterpret_cast<const float2*>(w)[pair_idx]
                     : __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(w)[pair_idx]);
    if (unit_offset) {
        v.x += 1.0F;
        v.y += 1.0F;
    }
    return v;
}

// One half warp owns the two BF16 pairs per lane of a split-half D64 head.
// Overlap Q/K and gain loads with the first warp's axial phase calculation.
__launch_bounds__(128) __global__
    void rmsnorm_rope_axial64_kernel(__nv_bfloat162* q, std::size_t q_stride, int hq,
                                     const __nv_bfloat162* qw, __nv_bfloat162* k,
                                     std::size_t k_stride, const __nv_bfloat162* kw,
                                     const std::int32_t* positions, int tokens, int groups,
                                     float exponent, float eps) {
    __shared__ float sine[32], cosine[32];
    const int tok    = static_cast<int>(blockIdx.x) / groups;
    const int head   = (static_cast<int>(blockIdx.x) - tok * groups) * 8 + threadIdx.x / 16;
    const int lane   = threadIdx.x % 16;
    const bool key   = head >= hq;
    auto* data       = key ? k + tok * k_stride + (head - hq) * 32 : q + tok * q_stride + head * 32;
    const auto* gain = key ? kw : qw;
    float2 a         = __bfloat1622float2(data[lane]);
    float2 b         = __bfloat1622float2(data[lane + 16]);
    const float2 wa  = __bfloat1622float2(gain[lane]);
    const float2 wb  = __bfloat1622float2(gain[lane + 16]);

    if (threadIdx.x < 32) {
        const int pos = positions[tok + (threadIdx.x / 16) * tokens];
        sincosf(static_cast<float>(pos) * exp2f(exponent * lane), &sine[threadIdx.x],
                &cosine[threadIdx.x]);
    }
    const float ss  = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
    const float inv = rsqrtf(common::warp_sum<16>(ss) * (1.0F / 64.0F) + eps);
    a.x *= inv * wa.x;
    a.y *= inv * wa.y;
    b.x *= inv * wb.x;
    b.y *= inv * wb.y;
    __syncthreads();
    const float c0 = cosine[2 * lane], s0 = sine[2 * lane];
    const float c1 = cosine[2 * lane + 1], s1 = sine[2 * lane + 1];
    data[lane]      = __floats2bfloat162_rn(a.x * c0 - b.x * s0, a.y * c1 - b.y * s1);
    data[lane + 16] = __floats2bfloat162_rn(b.x * c0 + a.x * s0, b.y * c1 + a.y * s1);
}

// Fast token-shared SMEM fused RMSNorm + RoPE for head_dim <= 256:
// 1 CTA (256 threads = 8 warps) processes 8 heads of ONE token:
//   - computes cos/sin[0..half_r) ONCE in SMEM (8x less SFU math!)
//   - each warp register-caches 1 complete head (up to 4 pairs = 8 elems per lane)
//   - coalesced bf16x2 loads/stores when aligned!
template <bool Fp32W>
__launch_bounds__(256) __global__ void rmsnorm_rope_shared_kernel(
    __nv_bfloat16* __restrict__ q, std::size_t q_tok_stride, int hq, const void* __restrict__ qw,
    __nv_bfloat16* __restrict__ k, std::size_t k_tok_stride, int hk, const void* __restrict__ kw,
    int groups_per_tok, float eps, bool unit_offset, RopeDeviceParams p) {
    __shared__ float cos_s[128];
    __shared__ float sin_s[128];

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int tok         = static_cast<int>(blockIdx.x) / groups_per_tok;
    const int group       = static_cast<int>(blockIdx.x) - tok * groups_per_tok;
    const int total_heads = hq + hk;

    if (tid < p.half_r) {
        const float angle = compute_rope_angle(p, tid, tok);
        float sn = 0.0F, cs = 1.0F;
        sincosf(angle, &sn, &cs);
        cos_s[tid] = cs * p.attention_scale;
        sin_s[tid] = sn * p.attention_scale;
    }
    __syncthreads();

    const int head_all = group * 8 + warp;
    if (head_all >= total_heads) { return; }

    const bool is_k    = head_all >= hq;
    const int h        = is_k ? (head_all - hq) : head_all;
    const void* wptr   = is_k ? kw : qw;
    __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(
        reinterpret_cast<std::uint8_t*>(is_k ? k : q) +
        static_cast<std::size_t>(tok) * (is_k ? k_tok_stride : q_tok_stride) +
        static_cast<std::size_t>(h) * static_cast<std::size_t>(p.head_dim) * 2ULL);

    const bool aligned_vec2 =
        !p.interleaved && (p.half_r & 1) == 0 && (p.head_dim & 3) == 0 &&
        (reinterpret_cast<std::uintptr_t>(ptr) & 3U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(wptr) & (Fp32W ? 7U : 3U)) == 0U;

    if (aligned_vec2) {
        auto* ptr2             = reinterpret_cast<__nv_bfloat162*>(ptr);
        const int half2        = p.half_r >> 1;
        const int total_pairs2 = p.head_dim >> 2; // pairs of bf16x2 (4 elements per unit)
        float2 a[2]{}, b[2]{};
        float sum_sq = 0.0F;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int u = lane + s * 32;
            if (u < total_pairs2) {
                const bool in_rot = u < half2;
                const int i0      = in_rot ? u : (2 * half2 + 2 * (u - half2));
                const int i1      = in_rot ? (u + half2) : (i0 + 1);
                a[s]              = __bfloat1622float2(ptr2[i0]);
                b[s]              = __bfloat1622float2(ptr2[i1]);
                sum_sq = fmaf(a[s].x, a[s].x, fmaf(a[s].y, a[s].y, sum_sq));
                sum_sq = fmaf(b[s].x, b[s].x, fmaf(b[s].y, b[s].y, sum_sq));
            }
        }
        sum_sq    = common::warp_reduce_sum(sum_sq);
        float inv = lane == 0 ? rsqrtf(sum_sq / static_cast<float>(p.head_dim) + eps) : 0.0F;
        inv       = __shfl_sync(common::kFullWarpMask, inv, 0);

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int u = lane + s * 32;
            if (u < total_pairs2) {
                const bool in_rot = u < half2;
                const int i0      = in_rot ? u : (2 * half2 + 2 * (u - half2));
                const int i1      = in_rot ? (u + half2) : (i0 + 1);
                const float2 w0   = load_norm_w2<Fp32W>(wptr, i0, unit_offset);
                const float2 w1   = load_norm_w2<Fp32W>(wptr, i1, unit_offset);
                const float ax    = a[s].x * inv * w0.x;
                const float ay    = a[s].y * inv * w0.y;
                const float bx    = b[s].x * inv * w1.x;
                const float by    = b[s].y * inv * w1.y;
                if (in_rot) {
                    const float c0 = cos_s[2 * u];
                    const float s0 = sin_s[2 * u];
                    const float c1 = cos_s[2 * u + 1];
                    const float s1 = sin_s[2 * u + 1];
                    ptr2[i0]       = __floats2bfloat162_rn(ax * c0 - bx * s0, ay * c1 - by * s1);
                    ptr2[i1]       = __floats2bfloat162_rn(bx * c0 + ax * s0, by * c1 + ay * s1);
                } else {
                    ptr2[i0] = __floats2bfloat162_rn(ax, ay);
                    ptr2[i1] = __floats2bfloat162_rn(bx, by);
                }
            }
        }
        return;
    }

    // General head_dim <= 256 (Interleaved or odd half_r)
    float v0[4]{}, v1[4]{};
    float sum_sq          = 0.0F;
    const int pairs_total = p.head_dim >> 1;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int pair = lane + s * 32;
        if (pair < pairs_total) {
            const bool in_rot = pair < p.half_r;
            const int i0      = (in_rot && p.interleaved) ? (2 * pair)
                                : (in_rot ? pair : (p.rotary_dim + 2 * (pair - p.half_r)));
            const int i1      = (in_rot && p.interleaved) ? (2 * pair + 1)
                                : (in_rot ? (pair + p.half_r) : (i0 + 1));
            const float x0    = __bfloat162float(ptr[i0]);
            const float x1    = __bfloat162float(ptr[i1]);
            v0[s]             = x0;
            v1[s]             = x1;
            sum_sq            = fmaf(x0, x0, fmaf(x1, x1, sum_sq));
        }
    }
    sum_sq    = common::warp_reduce_sum(sum_sq);
    float inv = lane == 0 ? rsqrtf(sum_sq / static_cast<float>(p.head_dim) + eps) : 0.0F;
    inv       = __shfl_sync(common::kFullWarpMask, inv, 0);

#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int pair = lane + s * 32;
        if (pair < pairs_total) {
            const bool in_rot = pair < p.half_r;
            const int i0      = (in_rot && p.interleaved) ? (2 * pair)
                                : (in_rot ? pair : (p.rotary_dim + 2 * (pair - p.half_r)));
            const int i1      = (in_rot && p.interleaved) ? (2 * pair + 1)
                                : (in_rot ? (pair + p.half_r) : (i0 + 1));
            const float n0    = v0[s] * inv * load_norm_w<Fp32W>(wptr, i0, unit_offset);
            const float n1    = v1[s] * inv * load_norm_w<Fp32W>(wptr, i1, unit_offset);
            if (in_rot) {
                const float cs = cos_s[pair];
                const float sn = sin_s[pair];
                ptr[i0]        = __float2bfloat16_rn(n0 * cs - n1 * sn);
                ptr[i1]        = __float2bfloat16_rn(n1 * cs + n0 * sn);
            } else {
                ptr[i0] = __float2bfloat16_rn(n0);
                ptr[i1] = __float2bfloat16_rn(n1);
            }
        }
    }
}

// Generic CTA-per-head fused RMSNorm + RoPE for head_dim > 256
template <bool Fp32W>
__global__ void rmsnorm_rope_generic_kernel(__nv_bfloat16* __restrict__ q, std::size_t q_tok_stride,
                                            int hq, const void* __restrict__ qw,
                                            __nv_bfloat16* __restrict__ k, std::size_t k_tok_stride,
                                            int hk, const void* __restrict__ kw, float eps,
                                            bool unit_offset, RopeDeviceParams p) {
    __shared__ float warp_sums[8];
    __shared__ float inv_s;
    const int total_heads         = hq + hk;
    const std::int64_t total_rows = static_cast<std::int64_t>(p.tokens) * total_heads;
    const int pairs_total         = p.head_dim >> 1;

    for (std::int64_t row = blockIdx.x; row < total_rows; row += gridDim.x) {
        const int head_all = static_cast<int>(row % total_heads);
        const int tok      = static_cast<int>(row / total_heads);
        const bool is_k    = head_all >= hq;
        const int h        = is_k ? (head_all - hq) : head_all;
        const void* wptr   = is_k ? kw : qw;
        __nv_bfloat16* ptr = reinterpret_cast<__nv_bfloat16*>(
            reinterpret_cast<std::uint8_t*>(is_k ? k : q) +
            static_cast<std::size_t>(tok) * (is_k ? k_tok_stride : q_tok_stride) +
            static_cast<std::size_t>(h) * static_cast<std::size_t>(p.head_dim) * 2ULL);

        float sum_sq = 0.0F;
        for (int i = static_cast<int>(threadIdx.x); i < p.head_dim; i += 256) {
            const float x = __bfloat162float(ptr[i]);
            sum_sq        = fmaf(x, x, sum_sq);
        }
        const float total = common::block_reduce_sum<256>(sum_sq, warp_sums);
        if (threadIdx.x == 0) { inv_s = rsqrtf(total / static_cast<float>(p.head_dim) + eps); }
        __syncthreads();
        const float inv = inv_s;

        for (int pair = static_cast<int>(threadIdx.x); pair < pairs_total; pair += 256) {
            const bool in_rot = pair < p.half_r;
            const int i0      = (in_rot && p.interleaved) ? (2 * pair)
                                : (in_rot ? pair : (p.rotary_dim + 2 * (pair - p.half_r)));
            const int i1      = (in_rot && p.interleaved) ? (2 * pair + 1)
                                : (in_rot ? (pair + p.half_r) : (i0 + 1));
            const float n0    = __bfloat162float(ptr[i0]) * inv * load_norm_w<Fp32W>(wptr, i0, unit_offset);
            const float n1    = __bfloat162float(ptr[i1]) * inv * load_norm_w<Fp32W>(wptr, i1, unit_offset);
            if (in_rot) {
                const float angle = compute_rope_angle(p, pair, tok);
                float sn = 0.0F, cs = 1.0F;
                sincosf(angle, &sn, &cs);
                cs *= p.attention_scale;
                sn *= p.attention_scale;
                ptr[i0] = __float2bfloat16_rn(n0 * cs - n1 * sn);
                ptr[i1] = __float2bfloat16_rn(n1 * cs + n0 * sn);
            } else {
                ptr[i0] = __float2bfloat16_rn(n0);
                ptr[i1] = __float2bfloat16_rn(n1);
            }
        }
        if (row + gridDim.x < total_rows) { __syncthreads(); }
    }
}

RopeDeviceParams validate_and_build_rope_params(const Tensor& positions, const RopeSpec& spec,
                                                const Tensor& q, const Tensor* k,
                                                std::int32_t exec_device, const char* op_name,
                                                int& out_hq, int& out_hk, std::size_t& q_tok_stride,
                                                std::size_t& k_tok_stride) {
    common::check_positive_finite(spec.theta, "theta", op_name);
    common::check_positive_finite(spec.attention_scale, "attention_scale", op_name);
    if (q.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op_name) + ": q/x must be BF16");
    }
    common::check_device_tensor(q, "q", exec_device, op_name);
    common::check_contiguous_dtype(positions, DType::I32, "positions", exec_device, op_name);

    const int head_dim = q.ne[0];
    const int hq       = q.ne[1];
    const int tokens   = q.ne[2] * q.ne[3];
    if (head_dim <= 0 || (head_dim & 1) != 0 || hq <= 0) {
        throw std::invalid_argument(std::string(op_name) + ": head_dim must be even > 0 and heads > 0");
    }
    if (tokens > 0 && (q.nb[0] != 2 || q.nb[1] != static_cast<std::int64_t>(head_dim) * 2)) {
        throw std::invalid_argument(std::string(op_name) + ": q features and heads must be contiguous");
    }
    if (q.ne[3] > 1 && !q.is_contiguous()) {
        throw std::invalid_argument(std::string(op_name) + ": 4D q must be contiguous");
    }
    const int rotary_dim = spec.rotary_dim == 0 ? head_dim : spec.rotary_dim;
    if (rotary_dim <= 0 || (rotary_dim & 1) != 0 || rotary_dim > head_dim) {
        throw std::invalid_argument(std::string(op_name) + ": invalid rotary_dim");
    }

    int hk       = 0;
    q_tok_stride = tokens > 0 ? static_cast<std::size_t>(q.nb[2]) : 0ULL;
    k_tok_stride = 0ULL;
    if (k != nullptr) {
        if (k->dtype != DType::BF16) {
            throw std::invalid_argument(std::string(op_name) + ": k must be BF16");
        }
        common::check_device_tensor(*k, "k", exec_device, op_name);
        if (k->ne[0] != head_dim || k->ne[1] <= 0 || k->ne[2] != q.ne[2] || k->ne[3] != q.ne[3]) {
            throw std::invalid_argument(std::string(op_name) + ": k shape mismatch with q");
        }
        if (tokens > 0 && (k->nb[0] != 2 || k->nb[1] != static_cast<std::int64_t>(head_dim) * 2)) {
            throw std::invalid_argument(std::string(op_name) + ": k features and heads must be contiguous");
        }
        if (k->ne[3] > 1 && !k->is_contiguous()) {
            throw std::invalid_argument(std::string(op_name) + ": 4D k must be contiguous");
        }
        common::check_disjoint(q, *k, "q and k", op_name);
        common::check_disjoint(*k, positions, "k and positions", op_name);
        hk           = k->ne[1];
        k_tok_stride = tokens > 0 ? static_cast<std::size_t>(k->nb[2]) : 0ULL;
    }
    common::check_disjoint(q, positions, "q and positions", op_name);

    PosMode pm = PosMode::Text1D;
    if (tokens > 0) {
        if (positions.ne[0] == tokens && positions.ne[1] == 2 && positions.ne[2] == 1 &&
            positions.ne[3] == 1) {
            pm = PosMode::Vision2D;
            if ((rotary_dim % 4) != 0) {
                throw std::invalid_argument(std::string(op_name) + ": 2D RoPE requires rotary_dim % 4 == 0");
            }
        } else if (positions.ne[0] == tokens && positions.ne[1] == 3 && positions.ne[2] == 1 &&
                   positions.ne[3] == 1) {
            pm = PosMode::MRope3D;
        } else if (common::tensor_numel(positions) == tokens) {
            pm = PosMode::Text1D;
        } else {
            throw std::invalid_argument(std::string(op_name) + ": positions shape does not match token count");
        }
    }

    const float* inv_freq_ptr = nullptr;
    if (spec.inv_freq != nullptr) {
        common::check_contiguous_dtype(*spec.inv_freq, DType::FP32, "inv_freq", exec_device, op_name,
                                       false);
        if (spec.inv_freq->ne[0] != rotary_dim / 2 || spec.inv_freq->ne[1] != 1) {
            throw std::invalid_argument(std::string(op_name) + ": inv_freq must be FP32 [rotary_dim / 2]");
        }
        inv_freq_ptr = static_cast<const float*>(spec.inv_freq->data);
    }

    const auto [time, height, width] = spec.mrope_sections;
    const bool sectioned = (time | height | width) != 0;

    out_hq = hq;
    out_hk = hk;
    return RopeDeviceParams{
        .positions       = static_cast<const std::int32_t*>(positions.data),
        .inv_freq        = inv_freq_ptr,
        .log_theta       = std::log(spec.theta),
        .attention_scale = spec.attention_scale,
        .head_dim        = head_dim,
        .rotary_dim      = rotary_dim,
        .half_r          = rotary_dim / 2,
        .tokens          = tokens,
        .pos_mode        = static_cast<int>(pm),
        .mrope_sec       = {time, height, width},
        .mrope_sectioned = sectioned,
        .mrope_interleaved = spec.mrope_interleaved,
        .vision_2d_swap  = spec.vision_2d_swap_axes,
        .interleaved     = (spec.layout == RopeLayout::Interleaved),
    };
}

void rope_impl(const Tensor& positions, const RopeSpec& spec, Tensor& q, Tensor* k,
               const ExecutionView& exec) {
    if (!exec.valid()) { throw std::invalid_argument("rope: invalid ExecutionView"); }
    int hq = 0, hk = 0;
    std::size_t q_str = 0, k_str = 0;
    const auto p = validate_and_build_rope_params(positions, spec, q, k, exec.device_id(), "rope",
                                                  hq, hk, q_str, k_str);
    if (p.tokens == 0) { return; }
    if (p.half_r <= 128) {
        const int groups = (hq + hk + 7) / 8;
        const unsigned blocks = static_cast<unsigned>(p.tokens * groups);
        rope_shared_phase_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<__nv_bfloat16*>(q.data), q_str, hq,
            k ? static_cast<__nv_bfloat16*>(k->data) : nullptr, k_str, hk, groups, p);
    } else {
        const std::int64_t total_pairs =
            static_cast<std::int64_t>(p.tokens) * (hq + hk) * p.half_r;
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((total_pairs + 255) / 256, 65535));
        rope_generic_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
            static_cast<__nv_bfloat16*>(q.data), q_str, hq,
            k ? static_cast<__nv_bfloat16*>(k->data) : nullptr, k_str, hk, p);
    }
    CUDA_CHECK(cudaGetLastError());
}

void rmsnorm_rope_impl(const Tensor& positions, const Tensor& qw, const Tensor* kw, float epsilon,
                       const RopeSpec& spec, Tensor& q, Tensor* k, const ExecutionView& exec,
                       bool unit_offset) {
    if (!exec.valid()) { throw std::invalid_argument("rmsnorm_rope: invalid ExecutionView"); }
    common::check_positive_finite(epsilon, "epsilon", "rmsnorm_rope");
    int hq = 0, hk = 0;
    std::size_t q_str = 0, k_str = 0;
    const auto p = validate_and_build_rope_params(positions, spec, q, k, exec.device_id(),
                                                  "rmsnorm_rope", hq, hk, q_str, k_str);
    if (qw.dtype != DType::BF16 && qw.dtype != DType::FP32) {
        throw std::invalid_argument("rmsnorm_rope: q_norm_weight must be BF16 or FP32");
    }
    common::check_device_tensor(qw, "q_norm_weight", exec.device_id(), "rmsnorm_rope", false);
    if (!qw.is_contiguous() || qw.ne[0] != p.head_dim || qw.ne[1] != 1) {
        throw std::invalid_argument("rmsnorm_rope: q_norm_weight shape mismatch");
    }
    common::check_disjoint(q, qw, "q and q_norm_weight", "rmsnorm_rope");
    if (k != nullptr) {
        if (!kw || kw->dtype != qw.dtype) {
            throw std::invalid_argument("rmsnorm_rope: k_norm_weight must match q_norm_weight dtype");
        }
        common::check_device_tensor(*kw, "k_norm_weight", exec.device_id(), "rmsnorm_rope", false);
        if (!kw->is_contiguous() || kw->ne[0] != p.head_dim || kw->ne[1] != 1) {
            throw std::invalid_argument("rmsnorm_rope: k_norm_weight shape mismatch");
        }
        common::check_disjoint(*k, *kw, "k and k_norm_weight", "rmsnorm_rope");
    }
    if (p.tokens == 0) { return; }

    if (p.pos_mode == static_cast<int>(PosMode::Vision2D) && p.head_dim == 64 &&
        p.rotary_dim == 64 && !p.interleaved && !p.vision_2d_swap && !p.inv_freq &&
        p.attention_scale == 1.0F && !unit_offset && qw.dtype == DType::BF16 &&
        (hq + hk) % 8 == 0 && (q_str | k_str) % 4 == 0 && common::is_aligned_ptr(q.data, 4) &&
        common::is_aligned_ptr(qw.data, 4) &&
        (!k || (common::is_aligned_ptr(k->data, 4) && common::is_aligned_ptr(kw->data, 4)))) {
        const int groups = (hq + hk) / 8;
        rmsnorm_rope_axial64_kernel<<<p.tokens * groups, 128, 0, cuda_stream_of(exec)>>>(
            static_cast<__nv_bfloat162*>(q.data), q_str / 4, hq,
            static_cast<const __nv_bfloat162*>(qw.data),
            k ? static_cast<__nv_bfloat162*>(k->data) : nullptr, k_str / 4,
            kw ? static_cast<const __nv_bfloat162*>(kw->data) : nullptr, p.positions, p.tokens,
            groups, -std::log2(spec.theta) / 16.0F, epsilon);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool fast_split_bf16 =
        !p.interleaved && p.pos_mode != static_cast<int>(PosMode::Vision2D) &&
        qw.dtype == DType::BF16 && (q_str % 16 == 0) && common::is_aligned_ptr(q.data, 16) &&
        common::is_aligned_ptr(qw.data, 16) &&
        (!k || ((k_str % 16 == 0) && common::is_aligned_ptr(k->data, 16) &&
                common::is_aligned_ptr(kw->data, 16)));

    if (fast_split_bf16 && p.head_dim == 256 && p.rotary_dim == 64) {
        const auto stream         = cuda_stream_of(exec);
        const int total_heads     = hq + hk;
        const int groups8         = (total_heads + 7) / 8;
        const int sms             = std::max(1, exec.multiprocessor_count());
        // Measured RTX 5090 crossover for both (24,4) and (16,2): WarpLocal (1 head/CTA)
        // wins while the grid fits in <= 1 CTA/SM; beyond one wave, Shared<8> wins.
        const bool use_warplocal  = static_cast<std::int64_t>(p.tokens) * total_heads <= sms;
        RopeFreqTable<32> scratch{};
        const auto& freqs =
            p.inv_freq ? scratch : cached_rope_freq_table<32>(spec.theta, scratch);
        auto* q_ptr       = static_cast<__nv_bfloat16*>(q.data);
        const auto* qw_ptr = static_cast<const __nv_bfloat16*>(qw.data);
        auto* k_ptr       = k ? static_cast<__nv_bfloat16*>(k->data) : nullptr;
        const auto* kw_ptr = kw ? static_cast<const __nv_bfloat16*>(kw->data) : nullptr;

        if (use_warplocal) {
            const int max_chunk = std::max(1, std::numeric_limits<int>::max() / total_heads);
            for (int tok_offset = 0; tok_offset < p.tokens; tok_offset += max_chunk) {
                const int chunk = std::min(p.tokens - tok_offset, max_chunk);
                rmsnorm_rope_d256_r64_warplocal_kernel<true>
                    <<<static_cast<unsigned>(chunk * total_heads), 32, 0, stream>>>(
                        q_ptr, q_str, hq, qw_ptr, k_ptr, k_str, hk, kw_ptr, tok_offset, epsilon,
                        unit_offset, p, freqs);
            }
        } else {
            const int max_chunk = std::max(1, std::numeric_limits<int>::max() / groups8);
            for (int tok_offset = 0; tok_offset < p.tokens; tok_offset += max_chunk) {
                const int chunk = std::min(p.tokens - tok_offset, max_chunk);
                rmsnorm_rope_d256_r64_shared_kernel<8>
                    <<<static_cast<unsigned>(chunk * groups8), 256, 0, stream>>>(
                        q_ptr, q_str, hq, qw_ptr, k_ptr, k_str, hk, kw_ptr, groups8, tok_offset,
                        epsilon, unit_offset, p, freqs);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (fast_split_bf16 && p.head_dim == 128 && p.rotary_dim == 128) {
        const auto stream      = cuda_stream_of(exec);
        const int total_heads  = hq + hk;
        const int groups8      = (total_heads + 7) / 8;
        RopeFreqTable<64> scratch{};
        const auto& freqs =
            p.inv_freq ? scratch : cached_rope_freq_table<64>(spec.theta, scratch);
        auto* q_ptr        = static_cast<__nv_bfloat16*>(q.data);
        const auto* qw_ptr = static_cast<const __nv_bfloat16*>(qw.data);
        auto* k_ptr        = k ? static_cast<__nv_bfloat16*>(k->data) : nullptr;
        const auto* kw_ptr = kw ? static_cast<const __nv_bfloat16*>(kw->data) : nullptr;

        const int max_chunk = std::max(1, std::numeric_limits<int>::max() / groups8);
        for (int tok_offset = 0; tok_offset < p.tokens; tok_offset += max_chunk) {
            const int chunk = std::min(p.tokens - tok_offset, max_chunk);
            rmsnorm_rope_d128_r128_shared_kernel<8>
                <<<static_cast<unsigned>(chunk * groups8), 128, 0, stream>>>(
                    q_ptr, q_str, hq, qw_ptr, k_ptr, k_str, hk, kw_ptr, groups8, tok_offset,
                    epsilon, unit_offset, p, freqs);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const std::int64_t total_rows = static_cast<std::int64_t>(p.tokens) * (hq + hk);
    auto launch                   = [&]<bool FW>() {
        if (p.head_dim <= 256) {
            const int groups      = (hq + hk + 7) / 8;
            const unsigned blocks = static_cast<unsigned>(p.tokens * groups);
            rmsnorm_rope_shared_kernel<FW><<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                static_cast<__nv_bfloat16*>(q.data), q_str, hq, qw.data,
                k ? static_cast<__nv_bfloat16*>(k->data) : nullptr, k_str, hk,
                kw ? kw->data : nullptr, groups, epsilon, unit_offset, p);
        } else {
            const unsigned blocks = static_cast<unsigned>(std::min<std::int64_t>(total_rows, 65535));
            rmsnorm_rope_generic_kernel<FW><<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                static_cast<__nv_bfloat16*>(q.data), q_str, hq, qw.data,
                k ? static_cast<__nv_bfloat16*>(k->data) : nullptr, k_str, hk,
                kw ? kw->data : nullptr, epsilon, unit_offset, p);
        }
    };
    if (qw.dtype == DType::FP32) launch.template operator()<true>();
    else launch.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void rope(const Tensor& positions, const RopeSpec& spec, Tensor& q, Tensor& k,
          const ExecutionView& exec) {
    rope_impl(positions, spec, q, &k, exec);
}

void rope(const Tensor& positions, const RopeSpec& spec, Tensor& x, const ExecutionView& exec) {
    rope_impl(positions, spec, x, nullptr, exec);
}

void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight,
                  const Tensor& k_norm_weight, float epsilon, const RopeSpec& spec, Tensor& q,
                  Tensor& k, const ExecutionView& exec, bool unit_offset) {
    rmsnorm_rope_impl(positions, q_norm_weight, &k_norm_weight, epsilon, spec, q, &k, exec,
                      unit_offset);
}

void rmsnorm_rope(const Tensor& positions, const Tensor& norm_weight, float epsilon,
                  const RopeSpec& spec, Tensor& x, const ExecutionView& exec, bool unit_offset) {
    rmsnorm_rope_impl(positions, norm_weight, nullptr, epsilon, spec, x, nullptr, exec,
                      unit_offset);
}

} // namespace ninfer::ops
