#pragma once

#include "shared/cuda/primitives/convert.cuh"
#include "shared/cuda/primitives/quant/nvfp4.cuh"

namespace ninfer::ops::sm12x::moe {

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

} // namespace ninfer::ops::sm12x::moe
