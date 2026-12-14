#pragma once

#include "ninfer/core/weight.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "common/numeric/math.h"
#include "common/target_hardware.h"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/math.cuh"
#include "shared/cuda/primitives/memory.cuh"

#include <cuda_bf16.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ninfer::ops::sm12x::residual::hc {

constexpr int kStreams = kHcStreams;

inline const __nv_bfloat16* bf16_weight_ptr(const Weight& w) noexcept {
    return static_cast<const __nv_bfloat16*>(w.qdata ? w.qdata : w.payload);
}

inline const std::uint8_t* fp8_codes_ptr(const Weight& w) noexcept {
    return static_cast<const std::uint8_t*>(w.qdata);
}

inline const __nv_bfloat16* fp8_scales_ptr(const Weight& w) noexcept {
    return static_cast<const __nv_bfloat16*>(w.scales);
}

// Compute L2-resident slab height from physical L2 capacity and net HBM traffic inequality:
//   Slabbing saves activation spills ONLY when weights + slab activations fit jointly in L2
//   AND amortized weight re-reads per token (w_total / slab) stay below saved activation bytes.
//   Otherwise return INT_MAX (no slabbing) so W_down/W_up are streamed once with 2D L2 swizzle.
inline int compute_hc_l2_slab(const common::ChipHardwareProfile& hw, int H, int R,
                              bool fp8_a8) noexcept {
    constexpr int kNoSlab = std::numeric_limits<int>::max();
    // True L2 footprint per token across k1->k2->k3: input(8H) + retained(8H FP8 / 16H BF16).
    const std::size_t l2_per_tok =
        static_cast<std::size_t>(fp8_a8 ? 16 : 26) * static_cast<std::size_t>(H);
    const std::size_t saved_per_tok =
        static_cast<std::size_t>(fp8_a8 ? 12 : 16) * static_cast<std::size_t>(H);
    const std::size_t w_total =
        2ULL * static_cast<std::size_t>(kStreams) * static_cast<std::size_t>(H) *
        static_cast<std::size_t>(R) * (fp8_a8 ? 1ULL : 2ULL);
    const std::size_t l2_cap = (hw.l2_bytes * 75ULL) / 100ULL;
    if (w_total + 128ULL * l2_per_tok > l2_cap) { return kNoSlab; }
    const std::size_t avail = l2_cap - w_total;
    const std::size_t raw =
        std::min<std::size_t>(4096U, avail / std::max<std::size_t>(l2_per_tok, 1U));
    // Snap to wave-friendly slab height (4096/2048/1024/512/384/256/128) so M avoids tiny slabs
    // on 24 MiB L2 (GB10: raw=448 -> 384 = 8 full waves on 48 SMs instead of 256).
    const int slab = (raw >= 3584U)   ? 4096
                     : (raw >= 1792U) ? 2048
                     : (raw >= 896U)  ? 1024
                     : (raw >= 512U)  ? 512
                     : (raw >= 384U)  ? 384
                     : (raw >= 256U)  ? 256
                     : (raw >= 128U)  ? 128
                                      : 0;
    if (slab < 128 || w_total > static_cast<std::size_t>(slab) * saved_per_tok) { return kNoSlab; }
    return slab;
}

#if defined(__CUDACC__)

__device__ __forceinline__ __nv_bfloat162 hc_normalize_pair(__nv_bfloat162 value,
                                                            __nv_bfloat162 gain, float inverse) {
    const float2 x = __bfloat1622float2(value);
    const float2 w = __bfloat1622float2(gain);
    return __floats2bfloat162_rn(x.x * inverse * (1.0F + w.x), x.y * inverse * (1.0F + w.y));
}

template <bool Unit>
__device__ __forceinline__ __nv_bfloat162 hc_update_pair(__nv_bfloat162 res, __nv_bfloat162 blk,
                                                         float coeff) {
    const float2 r = __bfloat1622float2(res);
    const float2 b = __bfloat1622float2(blk);
    if constexpr (Unit) {
        return __floats2bfloat162_rn(r.x + b.x, r.y + b.y);
    } else {
        return __floats2bfloat162_rn(fmaf(coeff, b.x, r.x), fmaf(coeff, b.y, r.y));
    }
}

__device__ __forceinline__ void store_uint4_retained(void* dst, uint4 packed) {
    asm volatile("st.global.wb.L2::cache_hint.v4.b32 [%0], {%1,%2,%3,%4}, %5;"
                 :
                 : "l"(dst), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w),
                   "l"(common::l2_retained_policy())
                 : "memory");
}

__device__ __forceinline__ void store_uint4_streaming(void* dst, uint4 packed) {
    asm volatile("st.global.cs.v4.b32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(dst), "r"(packed.x), "r"(packed.y), "r"(packed.z), "r"(packed.w)
                 : "memory");
}

#endif // defined(__CUDACC__)

} // namespace ninfer::ops::sm12x::residual::hc
