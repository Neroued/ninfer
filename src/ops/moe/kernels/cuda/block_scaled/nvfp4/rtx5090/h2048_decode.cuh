#pragma once

#include "ops/moe/kernels/cuda/block_scaled/nvfp4/resolve.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_i512_e256_k8.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/numeric/math.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "core/pdl.cuh"

#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::decode {

namespace nvfp4        = block_scaled::nvfp4;
inline constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;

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

struct NoShared {};

template <int Rows, class Output, class Shared>
__global__ __launch_bounds__((K + !std::is_same_v<Shared, NoShared>)*32,
                             2) void vector_down(const __nv_bfloat16* product,
                                                 ExpertMatrixDeviceView bank, const int* ids,
                                                 const float* coefficients, ExpertSubsetKind subset,
                                                 const int* mask, Output output, Shared shared) {
    constexpr bool has_shared = !std::is_same_v<Shared, NoShared>;
    __shared__ float partials[K + has_shared][Rows];
    const int lane = threadIdx.x % 32, route = threadIdx.x / 32, half = lane / 16;
    const int group = 2 * (lane % 16);
    pdl::wait_for_dependencies();
    nvfp4::Matrix weight{};
    if (route < K && expert_in_subset(subset, mask, ids[route]))
        weight = nvfp4::resolve<true>(bank, ids[route]);
    const auto* x = product + (route % K) * I + group * 16;
    uint4 x0{}, x1{}, x2{}, x3{};
    float coefficient = 0;
    if (weight.codes) {
        x0          = common::load_vec<uint4>(x);
        x1          = common::load_vec<uint4>(x + 8);
        x2          = common::load_vec<uint4>(x + 16);
        x3          = common::load_vec<uint4>(x + 24);
        coefficient = coefficients[route] / weight.divisor;
    }
    for (int tile = blockIdx.x; tile < H / Rows; tile += gridDim.x) {
        const int first_row = tile * Rows;
        if (route < K) {
#pragma unroll
            for (int r = 0; r < Rows; r += 2) {
                float value = 0;
                if (weight.codes) {
                    const auto encoded = load_pairs<I>(weight, first_row + r + half, group);
                    float even = 0, odd = 0;
                    dot_group<0>(encoded, x0, x1, even, odd);
                    dot_group<1>(encoded, x2, x3, even, odd);
                    value = even + odd;
#pragma unroll
                    for (int delta = 8; delta > 0; delta /= 2)
                        value += __shfl_xor_sync(0xffffffff, value, delta);
                    value *= coefficient;
                }
                if (lane % 16 == 0) partials[route][r + half] = value;
            }
        }
        if constexpr (has_shared) {
            if (route == K) {
                float tail[Rows]{};
                shared.template accumulate<Rows>(0, first_row, tail);
                if (!lane) {
#pragma unroll
                    for (int r = 0; r < Rows; ++r) partials[K][r] = tail[r];
                }
            }
        }
        __syncthreads();
        if (threadIdx.x < Rows) {
            const int index = first_row + threadIdx.x;
            const bool live = output.is_live(0);
            float value     = 0;
#pragma unroll
            for (int j = 0; j < K + has_shared; ++j) value += partials[j][threadIdx.x];
            output.store(index, output.initial(index, live) + value, live);
        }
        __syncthreads();
    }
}

template <class Output, class Shared = NoShared>
void launch_down(const __nv_bfloat16* product, const ExpertMatrixDeviceView& bank, const int* ids,
                 const float* coefficients, ExpertSubsetKind subset, const int* mask, Output output,
                 CudaExecutionView execution, Shared shared = {}) {
    constexpr bool has_shared = !std::is_same_v<Shared, NoShared>;
    constexpr int rows        = has_shared ? 8 : 2;
    constexpr int blocks      = H / rows;
    const int sms             = execution.multiprocessor_count();
    // Routed-only decode folds four leftover CTAs into the aligned grid.
    const int grid = has_shared || blocks < sms ? blocks : (blocks / sms) * sms;
    CUDA_CHECK(pdl::launch_dependent({grid, (K + has_shared) * 32, 0, execution.stream()},
                                     vector_down<rows, Output, Shared>, product, bank, ids,
                                     coefficients, subset, mask, output, shared));
}

} // namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::decode
