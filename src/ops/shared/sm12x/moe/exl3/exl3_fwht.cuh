#pragma once

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/sm12x/moe/exl3/exl3_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace ninfer::ops::sm12x::moe::exl3 {

// In-place unnormalized 128-point Walsh-Hadamard transform (H_128_unnorm) in warp registers.
// Lane l in [0..31] owns 4 contiguous elements: idx = 4 * l + {0, 1, 2, 3}.
// Caller applies kInvSqrt128 (folded into suh / svh) to obtain normalized H_128.
__device__ __forceinline__ void fwht_128_contig_unnorm(float (&v)[4], int lane) {
    // Stage 0 (stride 1) & Stage 1 (stride 2): intra-thread
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0]           = a0 + a2;
    v[1]           = a1 + a3;
    v[2]           = a0 - a2;
    v[3]           = a1 - a3;

    // Stages 2..6 (stride 4, 8, 16, 32, 64 -> lane XOR 1, 2, 4, 8, 16)
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = (lane & mask) ? -1.0F : 1.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFU, v[i], mask);
            v[i]                = fmaf(sign, v[i], partner);
        }
    }
}

// In-place unnormalized 128-point Walsh-Hadamard transform (H_128_unnorm) in warp registers.
// Lane l in [0..31] owns 4 strided elements: idx = l + 32 * {0, 1, 2, 3} (0 SMEM bank conflicts!).
__device__ __forceinline__ void fwht_128_strided_unnorm(float (&v)[4], int lane) {
    // Stages 0..4 (stride 1, 2, 4, 8, 16 -> lane XOR 1, 2, 4, 8, 16)
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sign = (lane & mask) ? -1.0F : 1.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFU, v[i], mask);
            v[i]                = fmaf(sign, v[i], partner);
        }
    }
    // Stage 5 (stride 32) & Stage 6 (stride 64): intra-thread
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0]           = a0 + a2;
    v[1]           = a1 + a3;
    v[2]           = a0 - a2;
    v[3]           = a1 - a3;
}

// Load 128 BF16 elements x[k0..k0+127], multiply by FP16 suh[k0..k0+127] * kInvSqrt128,
// run H_128 in warp registers, store swizzled FP16 to sX_row[128], and return the EXACT
// sum of the stored FP16 values across this 128-element block (broadcast to all lanes).
__device__ __forceinline__ float transform_x_block_to_f16_swizzled(
    const __nv_bfloat16* x_block, const __half* suh_block, __half* sX_row, int row_idx, int lane) {
    // Coalesced 8-byte loads per lane: 4 BF16 x + 4 FP16 suh = 256B across warp
    const uint2 xb = common::load_vec<uint2>(x_block + lane * 4);
    const uint2 sb = common::load_vec<uint2>(suh_block + lane * 4);
    const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
    const float2 x23 = common::bf16x2_bits_to_float2(xb.y);
    const float2 s01 = __half22float2(common::half2_from_bits(sb.x));
    const float2 s23 = __half22float2(common::half2_from_bits(sb.y));

    float v[4];
    v[0] = x01.x * (s01.x * kInvSqrt128);
    v[1] = x01.y * (s01.y * kInvSqrt128);
    v[2] = x23.x * (s23.x * kInvSqrt128);
    v[3] = x23.y * (s23.y * kInvSqrt128);

    fwht_128_contig_unnorm(v, lane);

    const __half2 h01 = __floats2half2_rn(v[0], v[1]);
    const __half2 h23 = __floats2half2_rn(v[2], v[3]);
    uint2 packed;
    packed.x = *reinterpret_cast<const unsigned*>(&h01);
    packed.y = *reinterpret_cast<const unsigned*>(&h23);
    common::store_vec(sX_row + common::swizzle_xor_64(row_idx, lane * 4), packed);

    // Sum exact FP16-rounded elements that actually enter mma.f16!
    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    return common::warp_sum((f01.x + f01.y) + (f23.x + f23.y));
}

// Same transform, but uses pre-loaded suh_scaled[4] = suh[4*lane + 0..3] * kInvSqrt128 in registers
// so multiple tokens in the same K-block reuse suh with ZERO extra loads.
__device__ __forceinline__ float transform_x_block_cached_suh_to_f16(
    const __nv_bfloat16* x_block, const float (&suh_scaled)[4], __half* sX_row, int row_idx,
    int lane) {
    const uint2 xb   = common::load_vec<uint2>(x_block + lane * 4);
    const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
    const float2 x23 = common::bf16x2_bits_to_float2(xb.y);

    float v[4];
    v[0] = x01.x * suh_scaled[0];
    v[1] = x01.y * suh_scaled[1];
    v[2] = x23.x * suh_scaled[2];
    v[3] = x23.y * suh_scaled[3];

    fwht_128_contig_unnorm(v, lane);

    const __half2 h01 = __floats2half2_rn(v[0], v[1]);
    const __half2 h23 = __floats2half2_rn(v[2], v[3]);
    uint2 packed;
    packed.x = *reinterpret_cast<const unsigned*>(&h01);
    packed.y = *reinterpret_cast<const unsigned*>(&h23);
    common::store_vec(sX_row + common::swizzle_xor_64(row_idx, lane * 4), packed);

    const float2 f01 = __half22float2(h01);
    const float2 f23 = __half22float2(h23);
    return common::warp_sum((f01.x + f01.y) + (f23.x + f23.y));
}

// Load 128 FP16 pre-transformed mid_had values into swizzled SMEM and compute exact sum.
__device__ __forceinline__ float stage_f16_block_swizzled(const __half* src_block, __half* sX_row,
                                                          int row_idx, int lane) {
    const uint2 packed = common::load_vec<uint2>(src_block + lane * 4);
    common::store_vec(sX_row + common::swizzle_xor_64(row_idx, lane * 4), packed);
    const float2 f01 = __half22float2(common::half2_from_bits(packed.x));
    const float2 f23 = __half22float2(common::half2_from_bits(packed.y));
    return common::warp_sum((f01.x + f01.y) + (f23.x + f23.y));
}

// Quantize 4 float values per lane (128 values across warp) to symmetric signed int8 in
// swizzled SMEM sX_s8_row[128]. Returns block scale (amax / 127) and sets exact quantized sum
// out_qsum = scale * sum(q_i) (or float sum) for deferred mul1 int8 bias correction.
__device__ __forceinline__ float quantize_128_to_s8_swizzled(const float (&v)[4],
                                                             std::int8_t* sX_s8_row, int row_idx,
                                                             int lane, float& out_xsum) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax       = common::warp_max(amax);
    const float scale     = amax * (1.0F / 127.0F);
    const float inv_scale = (amax > 0.0F) ? (127.0F / amax) : 0.0F;

    const int q0 = __float2int_rn(v[0] * inv_scale);
    const int q1 = __float2int_rn(v[1] * inv_scale);
    const int q2 = __float2int_rn(v[2] * inv_scale);
    const int q3 = __float2int_rn(v[3] * inv_scale);

    const std::uint32_t packed =
        (static_cast<std::uint32_t>(q0) & 0xFFU) |
        ((static_cast<std::uint32_t>(q1) & 0xFFU) << 8) |
        ((static_cast<std::uint32_t>(q2) & 0xFFU) << 16) |
        ((static_cast<std::uint32_t>(q3) & 0xFFU) << 24);
    common::store_vec(sX_s8_row + common::swizzle_xor_128(row_idx, lane * 4), packed);

    const int qsum = common::warp_sum((q0 + q1) + (q2 + q3));
    out_xsum       = static_cast<float>(qsum) * scale;
    return scale;
}

// Transform 128 BF16 x * suh_scaled -> H_128 -> symmetric INT8 in swizzled SMEM.
__device__ __forceinline__ float transform_x_block_to_s8_swizzled(
    const __nv_bfloat16* x_block, const float (&suh_scaled)[4], std::int8_t* sX_s8_row, int row_idx,
    int lane, float& out_xsum) {
    const uint2 xb   = common::load_vec<uint2>(x_block + lane * 4);
    const float2 x01 = common::bf16x2_bits_to_float2(xb.x);
    const float2 x23 = common::bf16x2_bits_to_float2(xb.y);

    float v[4];
    v[0] = x01.x * suh_scaled[0];
    v[1] = x01.y * suh_scaled[1];
    v[2] = x23.x * suh_scaled[2];
    v[3] = x23.y * suh_scaled[3];

    fwht_128_contig_unnorm(v, lane);
    return quantize_128_to_s8_swizzled(v, sX_s8_row, row_idx, lane, out_xsum);
}

// Quantize 128 pre-transformed FP16 mid_had values -> symmetric INT8 in swizzled SMEM.
__device__ __forceinline__ float stage_f16_block_to_s8_swizzled(const __half* src_block,
                                                                std::int8_t* sX_s8_row, int row_idx,
                                                                int lane, float& out_xsum) {
    const uint2 packed = common::load_vec<uint2>(src_block + lane * 4);
    const float2 f01   = __half22float2(common::half2_from_bits(packed.x));
    const float2 f23   = __half22float2(common::half2_from_bits(packed.y));
    float v[4]         = {f01.x, f01.y, f23.x, f23.y};
    return quantize_128_to_s8_swizzled(v, sX_s8_row, row_idx, lane, out_xsum);
}

// Load 4 suh FP16 values * kInvSqrt128 for lane in [0..31] (idx = 4*lane + 0..3).
__device__ __forceinline__ void load_suh_scaled4(const __half* suh_block, int lane,
                                                 float (&suh_scaled)[4]) {
    const uint2 sb   = common::load_vec<uint2>(suh_block + lane * 4);
    const float2 s01 = __half22float2(common::half2_from_bits(sb.x));
    const float2 s23 = __half22float2(common::half2_from_bits(sb.y));
    suh_scaled[0]    = s01.x * kInvSqrt128;
    suh_scaled[1]    = s01.y * kInvSqrt128;
    suh_scaled[2]    = s23.x * kInvSqrt128;
    suh_scaled[3]    = s23.y * kInvSqrt128;
}

} // namespace ninfer::ops::sm12x::moe::exl3
