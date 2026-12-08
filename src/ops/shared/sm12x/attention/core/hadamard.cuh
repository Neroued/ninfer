#pragma once

#include <cuda_runtime.h>

namespace ninfer::ops::sm12x_attn {

// Exact normalized Sylvester D=256 Hadamard transform across 32 lanes (8 contiguous floats/lane).
// Bit-exact butterfly ordering with Wave 1 kv_cache.cu and pure-CPU reference_hadamard_d256_f64.
__device__ __forceinline__ void hadamard_d256_warp_contiguous(float (&values)[8], int lane) {
    constexpr unsigned kFull = 0xffffffffU;
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int i = 0; i < span; ++i) {
                const float lo = values[base + i];
                const float hi = values[base + i + span];
                values[base + i]        = __fadd_rn(lo, hi);
                values[base + i + span] = __fsub_rn(lo, hi);
            }
        }
    }
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int col = 0; col < 8; ++col) {
            const float val  = values[col];
            const float peer = __shfl_xor_sync(kFull, val, stride);
            values[col]      = (lane & stride) == 0 ? __fadd_rn(val, peer) : __fsub_rn(peer, val);
        }
    }
#pragma unroll
    for (float& x : values) { x = __fmul_rn(x, 0x1p-4F); }
}

} // namespace ninfer::ops::sm12x_attn
