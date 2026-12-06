#pragma once

#include "ops/moe/kernels/cuda/block_scaled/nvfp4/h2048_vector.cuh"
#include "ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_i512_e256_k8.h"
#include "ops/common/cuda/reduce.cuh"
#include "ops/common/cuda/memory.cuh"
#include "ops/common/quant/nvfp4.cuh"
#include "core/pdl.cuh"

#include <type_traits>

namespace ninfer::ops::detail::moe_cuda::nvfp4_h2048::decode {

inline constexpr int H = Shape::hidden, I = Shape::intermediate, K = Shape::top_k;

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
                    value = common::warp_sum<16>(even + odd) * coefficient;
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
