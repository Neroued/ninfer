#include "cuda_bridge.h"
#include "ninfer/ops/rope.h"
#include "common/base/operands.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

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
    double log_step               = 0.0;
    float sin_scale               = 1.0F;
    int offset                    = 0;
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

__device__ __forceinline__ float2 compute_rope_phase(const RopeDeviceParams& p, int pair, int tok) {
    double freq = 0.0;
    int pos     = 0;
    if (p.pos_mode == static_cast<int>(PosMode::Text1D)) {
        pos  = p.positions[tok];
        freq = p.inv_freq ? p.inv_freq[pair] : exp(p.log_step * pair);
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
        int axis = 0;
        if (p.mrope_sectioned && p.mrope_interleaved) {
            const int candidate = pair % 3;
            // Candidate zero maps to axis zero regardless of its section length.
            // Static indexing keeps section bounds in parameter space.
            const int limit = candidate == 1 ? p.mrope_sec[1] : p.mrope_sec[2];
            axis            = pair / 3 < limit ? candidate : 0;
        } else if (p.mrope_sectioned) {
            if (pair < p.mrope_sec[0])
                axis = 0;
            else if (pair < p.mrope_sec[0] + p.mrope_sec[1])
                axis = 1;
            else
                axis = 2;
        } else {
            axis = pair % 3;
        }
        pos  = p.positions[static_cast<std::int64_t>(axis) * p.tokens + tok];
        freq = p.inv_freq ? p.inv_freq[pair] : exp(p.log_step * pair);
    }
    // Limit the argument of the hardware sin/cos instructions to [-pi, pi].
    // Reducing in FP64 keeps phase accuracy for million-token positions.
    const double angle = static_cast<double>(pos) * freq;
    const float reduced =
        static_cast<float>(angle - nearbyint(angle * 0.159154943091895336) * 6.28318530717958648);
    float c, s;
    __sincosf(reduced, &s, &c);
    return make_float2(c * p.attention_scale, s * p.sin_scale);
}

__device__ __forceinline__ __nv_bfloat162 rotate_pair(float2 v, float2 cs) {
    return __floats2bfloat162_rn(v.x * cs.x - v.y * cs.y, v.y * cs.x + v.x * cs.y);
}

// Four heads per warp. Eight lanes cover one entire 128 B window, so each
// CTA can reuse a single set of 32 phases over as many as 32 heads.
__launch_bounds__(256) __global__
    void rope_512_kernel(__nv_bfloat16* q, std::size_t q_stride, int hq, __nv_bfloat16* k,
                         std::size_t k_stride, int hk, RopeDeviceParams p) {
    __shared__ float2 phase[32];
    const int tok    = blockIdx.x;
    const int head   = blockIdx.y * 32 + threadIdx.x / 8;
    const int lane   = threadIdx.x % 8;
    const bool valid = head < hq + hk;
    auto* row        = head < hq ? q + tok * q_stride + head * 512
                                 : (valid ? k + tok * k_stride + (head - hq) * 512 : nullptr);
    common::Bf16x8Bits data;
    if (valid) data.raw = common::load_vec<uint4>(row + 8 * lane);
    if (threadIdx.x < 32) phase[threadIdx.x] = compute_rope_phase(p, threadIdx.x, tok);
    __syncthreads();
    if (!valid) return;
    if (p.interleaved) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            data.pair[j] = rotate_pair(__bfloat1622float2(data.pair[j]), phase[4 * lane + j]);
    } else {
        const unsigned mask = 0xffU << (threadIdx.x & 24);
        const float sign    = lane < 4 ? -1.F : 1.F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = __bfloat1622float2(data.pair[j]);
            const float x  = __shfl_xor_sync(mask, v.x, 4);
            const float y  = __shfl_xor_sync(mask, v.y, 4);
            const int i    = 8 * (lane % 4) + 2 * j;
            const float2 a = phase[i], b = phase[i + 1];
            data.pair[j] =
                __floats2bfloat162_rn(v.x * a.x + sign * x * a.y, v.y * b.x + sign * y * b.y);
        }
    }
    common::store_vec(row + 8 * lane, data.raw);
}

// Two contiguous vector transactions per lane, with the rotary window in
// the last 64 elements of the second stripe (swap stripes for a D128 prefix).
template <int D, bool Fp32W>
__launch_bounds__(256) __global__
    void rmsnorm_rope_64_kernel(__nv_bfloat16* q, std::size_t q_stride, int hq,
                                const void* __restrict__ qw, __nv_bfloat16* k, std::size_t k_stride,
                                int hk, const void* __restrict__ kw, int groups, float eps,
                                bool unit_offset, RopeDeviceParams p) {
    constexpr int Width = D / 64;
    using Bits          = std::conditional_t<D == 512, uint4, unsigned>;

    union Pack {
        Bits raw;
        __nv_bfloat162 pair[Width / 2];
    };

    __shared__ float2 phase[32];
    const int tok       = blockIdx.x / groups;
    const int head      = (blockIdx.x - tok * groups) * 8 + threadIdx.x / 32;
    const int lane      = threadIdx.x % 32;
    const bool valid    = head < hq + hk;
    auto* row           = head < hq ? q + tok * q_stride + head * D
                                    : (valid ? k + tok * k_stride + (head - hq) * D : nullptr);
    const void* weights = head < hq ? qw : kw;
    const int start     = D == 128 ? 64 - p.offset : 0;
    const int index[2]  = {start + lane * Width, D / 2 - start + lane * Width};
    Pack data[2];
    if (valid) {
#pragma unroll
        for (int i = 0; i < 2; ++i) data[i].raw = common::load_vec<Bits>(row + index[i]);
    }
    if (threadIdx.x < 32) phase[threadIdx.x] = compute_rope_phase(p, threadIdx.x, tok);
    __syncthreads();
    if (!valid) return;

    float values[2][Width];
    float ss = 0.F;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < Width / 2; ++j) {
            const float2 v       = __bfloat1622float2(data[i].pair[j]);
            values[i][2 * j]     = v.x;
            values[i][2 * j + 1] = v.y;
            ss                   = fmaf(v.x, v.x, fmaf(v.y, v.y, ss));
        }
    }
    const float inv = rsqrtf(common::warp_sum(ss) * (1.F / D) + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        // Read-only vector loads share the tiny gain vector through L1.
        if constexpr (Fp32W) {
            const auto w =
                common::F32Vector<Width>::load(static_cast<const float*>(weights) + index[i]);
#pragma unroll
            for (int j = 0; j < Width; ++j)
                values[i][j] *= inv * (unit_offset ? 1.F + w.word[j] : w.word[j]);
        } else {
            const Pack w{
                common::load_ldg<Bits>(static_cast<const __nv_bfloat16*>(weights) + index[i])};
#pragma unroll
            for (int j = 0; j < Width / 2; ++j) {
                const float2 gain = __bfloat1622float2(w.pair[j]);
                values[i][2 * j] *= inv * (unit_offset ? 1.F + gain.x : gain.x);
                values[i][2 * j + 1] *= inv * (unit_offset ? 1.F + gain.y : gain.y);
            }
        }
    }
    const int local = lane * Width - (D / 2 - 64);
    if (local >= 0) {
        if (p.interleaved) {
#pragma unroll
            for (int j = 0; j < Width; j += 2) {
                const float2 cs = phase[(local + j) / 2];
                const float x = values[1][j], y = values[1][j + 1];
                values[1][j]     = x * cs.x - y * cs.y;
                values[1][j + 1] = y * cs.x + x * cs.y;
            }
        } else {
            constexpr unsigned mask = common::kFullWarpMask << (32 - 64 / Width);
            const float sign        = local < 32 ? -1.F : 1.F;
#pragma unroll
            for (int j = 0; j < Width; ++j) {
                const float2 cs   = phase[local % 32 + j];
                const float other = __shfl_xor_sync(mask, values[1][j], 32 / Width);
                values[1][j]      = values[1][j] * cs.x + sign * other * cs.y;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < Width / 2; ++j)
            data[i].pair[j] = __floats2bfloat162_rn(values[i][2 * j], values[i][2 * j + 1]);
        common::store_vec(row + index[i], data[i].raw);
    }
}

// Share phases across up to eight heads, using BF16x2 when aligned.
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
        const float2 phase = compute_rope_phase(p, tid, tok);
        cos_s[tid] = phase.x;
        sin_s[tid] = phase.y;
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

        const auto [c, s] = compute_rope_phase(p, pair, tok);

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

// Enumerate rotary pairs first, then the prefix and suffix as one compact sequence.
// A pair can straddle the gap for odd offsets, so map its two elements independently.
template <bool Offset, int Width = 1>
__device__ __forceinline__ int2 norm_indices(const RopeDeviceParams& p, int pair) {
    const int half = p.half_r / Width;
    const int off  = Offset ? p.offset / Width : 0;
    if (pair < half) {
        if (Width == 1 && p.interleaved) return make_int2(off + 2 * pair, off + 2 * pair + 1);
        return make_int2(off + pair, off + pair + half);
    }
    if constexpr (!Offset) return make_int2(2 * pair, 2 * pair + 1);
    const int i = 2 * (pair - half);
    return make_int2(i + (i < off ? 0 : 2 * half), i + 1 + (i + 1 < off ? 0 : 2 * half));
}

// One warp caches a complete head and shares phases with up to seven other warps.
template <bool Fp32W, int MaxDim, bool Offset>
__launch_bounds__(256) __global__ void rmsnorm_rope_shared_kernel(
    __nv_bfloat16* __restrict__ q, std::size_t q_tok_stride, int hq, const void* __restrict__ qw,
    __nv_bfloat16* __restrict__ k, std::size_t k_tok_stride, int hk, const void* __restrict__ kw,
    int groups_per_tok, float eps, bool unit_offset, RopeDeviceParams p) {
    __shared__ float cos_s[MaxDim / 2];
    __shared__ float sin_s[MaxDim / 2];

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int tok         = static_cast<int>(blockIdx.x) / groups_per_tok;
    const int group       = static_cast<int>(blockIdx.x) - tok * groups_per_tok;
    const int total_heads = hq + hk;

    if (tid < p.half_r) {
        const float2 phase = compute_rope_phase(p, tid, tok);
        cos_s[tid] = phase.x;
        sin_s[tid] = phase.y;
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
        (!Offset || !(p.offset & 1)) && (p.half_r & 1) == 0 && (p.head_dim & 3) == 0 &&
        (reinterpret_cast<std::uintptr_t>(ptr) & 3U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(wptr) & (Fp32W ? 7U : 3U)) == 0U;

    if (aligned_vec2) {
        auto* ptr2             = reinterpret_cast<__nv_bfloat162*>(ptr);
        const int half2        = p.half_r >> 1;
        const int total_pairs2 = p.head_dim >> 2; // pairs of bf16x2 (4 elements per unit)
        float2 a[MaxDim / 128]{}, b[MaxDim / 128]{};
        float sum_sq = 0.0F;
#pragma unroll
        for (int s = 0; s < MaxDim / 128; ++s) {
            const int u = lane + s * 32;
            if (u < total_pairs2) {
                const auto [i0, i1] = norm_indices<Offset, 2>(p, u);
                a[s]                = __bfloat1622float2(ptr2[i0]);
                b[s]                = __bfloat1622float2(ptr2[i1]);
                sum_sq              = fmaf(a[s].x, a[s].x, fmaf(a[s].y, a[s].y, sum_sq));
                sum_sq              = fmaf(b[s].x, b[s].x, fmaf(b[s].y, b[s].y, sum_sq));
            }
        }
        sum_sq    = common::warp_reduce_sum(sum_sq);
        float inv = lane == 0 ? rsqrtf(sum_sq / static_cast<float>(p.head_dim) + eps) : 0.0F;
        inv       = __shfl_sync(common::kFullWarpMask, inv, 0);

#pragma unroll
        for (int s = 0; s < MaxDim / 128; ++s) {
            const int u = lane + s * 32;
            if (u < total_pairs2) {
                const auto [i0, i1] = norm_indices<Offset, 2>(p, u);
                const float2 w0     = load_norm_w2<Fp32W>(wptr, i0, unit_offset);
                const float2 w1     = load_norm_w2<Fp32W>(wptr, i1, unit_offset);
                const float ax      = a[s].x * inv * w0.x;
                const float ay      = a[s].y * inv * w0.y;
                const float bx      = b[s].x * inv * w1.x;
                const float by      = b[s].y * inv * w1.y;
                if (u < half2 && p.interleaved) {
                    // Each BF16x2 is a complete adjacent pair. Their phase
                    // indices follow the same two coalesced stripes as the loads.
                    ptr2[i0] = rotate_pair({ax, ay}, {cos_s[u], sin_s[u]});
                    ptr2[i1] = rotate_pair({bx, by}, {cos_s[u + half2], sin_s[u + half2]});
                } else if (u < half2) {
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

    // Odd half_r or unaligned
    float v0[MaxDim / 64]{}, v1[MaxDim / 64]{};
    float sum_sq          = 0.0F;
    const int pairs_total = p.head_dim >> 1;
#pragma unroll
    for (int s = 0; s < MaxDim / 64; ++s) {
        const int pair = lane + s * 32;
        if (pair < pairs_total) {
            const auto [i0, i1] = norm_indices<Offset>(p, pair);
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
    for (int s = 0; s < MaxDim / 64; ++s) {
        const int pair = lane + s * 32;
        if (pair < pairs_total) {
            const auto [i0, i1] = norm_indices<Offset>(p, pair);
            const float n0    = v0[s] * inv * load_norm_w<Fp32W>(wptr, i0, unit_offset);
            const float n1    = v1[s] * inv * load_norm_w<Fp32W>(wptr, i1, unit_offset);
            if (pair < p.half_r) {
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

// Generic CTA-per-head fused RMSNorm + RoPE for head_dim > 512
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
            const auto [i0, i1] = norm_indices<true>(p, pair);
            const float n0    = __bfloat162float(ptr[i0]) * inv * load_norm_w<Fp32W>(wptr, i0, unit_offset);
            const float n1    = __bfloat162float(ptr[i1]) * inv * load_norm_w<Fp32W>(wptr, i1, unit_offset);
            if (pair < p.half_r) {
                const auto [cs, sn] = compute_rope_phase(p, pair, tok);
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
    if (spec.rotary_offset < 0 || spec.rotary_offset > head_dim - rotary_dim) {
        throw std::invalid_argument(std::string(op_name) + ": invalid rotary_offset");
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
        .log_step        = -std::log(static_cast<double>(spec.theta)) / (rotary_dim / 2),
        .sin_scale       = spec.inverse ? -spec.attention_scale : spec.attention_scale,
        .offset          = spec.rotary_offset,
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
    // Keep the head stride, but expose only the rotary subrange to pure RoPE.
    auto* q_rot = static_cast<__nv_bfloat16*>(q.data) + p.offset;
    auto* k_rot = k ? static_cast<__nv_bfloat16*>(k->data) + p.offset : nullptr;
    if (p.head_dim == 512 && p.rotary_dim == 64 && (q_str | k_str) % 16 == 0 &&
        common::is_aligned_ptr(q_rot, 16) && (!k || common::is_aligned_ptr(k_rot, 16))) {
        const int groups = (hq + hk + 31) / 32;
        rope_512_kernel<<<dim3(p.tokens, groups), 256, 0, cuda_stream_of(exec)>>>(
            q_rot, q_str / 2, hq, k_rot, k_str / 2, hk, p);
    } else if (p.half_r <= 128) {
        const int groups = (hq + hk + 7) / 8;
        const unsigned blocks = static_cast<unsigned>(p.tokens * groups);
        rope_shared_phase_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
            q_rot, q_str, hq, k_rot, k_str, hk, groups, p);
    } else {
        const std::int64_t total_pairs =
            static_cast<std::int64_t>(p.tokens) * (hq + hk) * p.half_r;
        const unsigned blocks =
            static_cast<unsigned>(std::min<std::int64_t>((total_pairs + 255) / 256, 65535));
        rope_generic_kernel<<<blocks, 256, 0, cuda_stream_of(exec)>>>(
            q_rot, q_str, hq, k_rot, k_str, hk, p);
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
        p.sin_scale == 1.0F && !unit_offset && qw.dtype == DType::BF16 &&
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

    const std::int64_t total_rows = static_cast<std::int64_t>(p.tokens) * (hq + hk);
    auto launch                   = [&]<bool FW>() {
        const int groups      = (hq + hk + 7) / 8;
        const unsigned blocks = static_cast<unsigned>(p.tokens * groups);
        auto shared           = [&]<int MaxDim, bool Offset>() {
            rmsnorm_rope_shared_kernel<FW, MaxDim, Offset>
                <<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                    static_cast<__nv_bfloat16*>(q.data), q_str, hq, qw.data,
                    k ? static_cast<__nv_bfloat16*>(k->data) : nullptr, k_str, hk,
                    kw ? kw->data : nullptr, groups, epsilon, unit_offset, p);
        };
        auto window = [&]<int D>() {
            constexpr int alignment      = D / 32;
            constexpr int gain_alignment = FW ? std::min(16, alignment * 2) : alignment;
            if ((q_str | k_str) % alignment != 0 || !common::is_aligned_ptr(q.data, alignment) ||
                !common::is_aligned_ptr(qw.data, gain_alignment) ||
                (k && (!common::is_aligned_ptr(k->data, alignment) ||
                       !common::is_aligned_ptr(kw->data, gain_alignment))))
                return false;
            rmsnorm_rope_64_kernel<D, FW><<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                static_cast<__nv_bfloat16*>(q.data), q_str / 2, hq, qw.data,
                k ? static_cast<__nv_bfloat16*>(k->data) : nullptr, k_str / 2, hk,
                kw ? kw->data : nullptr, groups, epsilon, unit_offset, p);
            return true;
        };
        if (p.rotary_dim == 64) {
            if (p.head_dim == 512 && p.offset == 448 && window.template operator()<512>()) return;
            if (p.head_dim == 128 && p.offset % 64 == 0 && window.template operator()<128>())
                return;
        }
        if (p.head_dim <= 256 && !p.offset) {
            shared.template operator()<256, false>();
        } else if (p.head_dim <= 256) {
            shared.template operator()<256, true>();
        } else if (p.head_dim <= 512) {
            shared.template operator()<512, true>();
        } else {
            const unsigned blocks =
                static_cast<unsigned>(std::min<std::int64_t>(total_rows, 65535));
            rmsnorm_rope_generic_kernel<FW><<<blocks, 256, 0, cuda_stream_of(exec)>>>(
                static_cast<__nv_bfloat16*>(q.data), q_str, hq, qw.data,
                k ? static_cast<__nv_bfloat16*>(k->data) : nullptr, k_str, hk,
                kw ? kw->data : nullptr, epsilon, unit_offset, p);
        }
    };
    if (qw.dtype == DType::FP32)
        launch.template operator()<true>();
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
