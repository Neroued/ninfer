#pragma once
#include <cuda_bf16.h>

namespace ninfer::ops::detail::hc {
__device__ __forceinline__ __nv_bfloat162 normalize_pair(__nv_bfloat162 value, __nv_bfloat162 gain,
                                                         float inverse) {
    const auto x = __bfloat1622float2(value), w = __bfloat1622float2(gain);
    return __floats2bfloat162_rn(x.x * inverse * (1.F + w.x), x.y * inverse * (1.F + w.y));
}
} // namespace ninfer::ops::detail::hc
