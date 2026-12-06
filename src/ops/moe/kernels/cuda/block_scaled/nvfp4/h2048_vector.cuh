#pragma once

#include "ops/common/cuda/memory.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/resolve.cuh"

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::decode {

namespace nvfp4 = block_scaled::nvfp4;

struct GroupPair {
    int4 codes;
    std::uint16_t scales;
};

template <int Features>
__device__ __forceinline__ GroupPair load_pairs(nvfp4::Matrix weight, int row, int group) {
    GroupPair packed;
    const auto* address = weight.codes + row * (Features / 2) + group * 8;
    asm("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(packed.codes.x), "=r"(packed.codes.y), "=r"(packed.codes.z), "=r"(packed.codes.w)
        : "l"(address));
    packed.scales = common::load_vec<std::uint16_t>(
        weight.scales + common::nvfp4_scale_byte_offset(row, group, Features));
    return packed;
}

template <int Part>
__device__ __forceinline__ void dot_group(GroupPair packed, uint4 x0, uint4 x1, float& even,
                                          float& odd) {
    const unsigned x[]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const int2 codes          = Part == 0 ? make_int2(packed.codes.x, packed.codes.y)
                                          : make_int2(packed.codes.z, packed.codes.w);
    const unsigned scale_code = (packed.scales >> (8 * Part)) & 255;
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    // An E2M1 times E4M3 product is exactly representable in BF16.
    const unsigned short scale_pair = scale_code * 257;
    unsigned scale;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(scale_pair));
    const unsigned words[]{unsigned(codes.x), unsigned(codes.y)};
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned code = (words[p / 4] >> (p % 4 * 8)) & 255;
        asm("{ .reg .b8 c; .reg .b16 x0,x1,w0,w1; .reg .b32 w;\n"
            "  cvt.u8.u32 c, %3;\n"
            "  cvt.rn.bf16x2.e2m1x2 w, c;\n"
            "  mul.rn.bf16x2 w, w, %4;\n"
            "  mov.b32 {x0,x1}, %2;\n"
            "  mov.b32 {w0,w1}, w;\n"
            "  fma.rn.f32.bf16 %0, x0, w0, %0;\n"
            "  fma.rn.f32.bf16 %1, x1, w1, %1; }"
            : "+f"(even), "+f"(odd)
            : "r"(x[p]), "r"(code), "r"(scale));
    }
#else
    const auto w = common::nvfp4_dequant_f16x16(codes, scale_code);
    const int halves[]{w.lo.x, w.lo.y, w.lo.z, w.lo.w, w.hi.x, w.hi.y, w.hi.z, w.hi.w};
#    pragma unroll
    for (int p = 0; p < 8; ++p) {
        const auto a = common::bf16x2_bits_to_float2(x[p]);
        const auto b = __half22float2(*reinterpret_cast<const __half2*>(halves + p));
        even         = fmaf(a.x, b.x, even);
        odd          = fmaf(a.y, b.y, odd);
    }
#endif
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::decode
