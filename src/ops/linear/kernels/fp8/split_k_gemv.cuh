#pragma once

#include "ops/linear/kernels/fp8/fp8_a16_gemv.cuh"
#include "ops/common/host/launch.h"

namespace ninfer::ops::detail {

template <int K, int Rows, int KWarps, int Values, class Output>
__global__ __launch_bounds__(Rows* KWarps * 32) void fp8_a16_split_k_gemv_kernel(Fp8A16Operands p,
                                                                                 Output output) {
    static_assert(Values == 8 || Values == 16);
    constexpr int kWarpTile = 32 * Values;
    static_assert(K % (KWarps * kWarpTile) == 0);
    __shared__ float partials[Rows][KWarps];

    const int lane         = threadIdx.x % 32;
    const int warp         = threadIdx.x / 32;
    const int local_row    = warp / KWarps;
    const int part         = warp % KWarps;
    const int row          = blockIdx.x * Rows + local_row;
    const int token        = blockIdx.y;
    const auto* codes      = p.codes + std::int64_t{row} * K;
    const auto* activation = reinterpret_cast<const std::uint32_t*>(p.x + std::int64_t{token} * K);
    float sums[1][4]{};

#pragma unroll
    for (int phase = 0; phase < K / (KWarps * kWarpTile); ++phase) {
        const int k = (phase * KWarps + part) * kWarpTile + lane * Values;
        const Fp8CodePack<Values> packed[1]{common::load_vec<Fp8CodePack<Values>>(codes + k)};
        accumulate_rows(packed, activation + k / 2, sums);
    }

    const float total =
        common::warp_reduce_sum((sums[0][0] + sums[0][1]) + (sums[0][2] + sums[0][3]));
    if (lane == 0) partials[local_row][part] = total;
    __syncthreads();
    if (lane == 0 && part == 0) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < KWarps; ++i) sum += partials[local_row][i];
        const auto dst = linear_output_tile<Rows>(output, blockIdx.x * Rows);
        dst.store(row, token, sum * __bfloat162float(p.scales[row]));
    }
}

template <int K, int Rows, int KWarps, int Values, class Output>
void launch_fp8_a16_split_k_gemv(const Fp8A16Operands& p, Output output, cudaStream_t stream) {
    using Schedule =
        Fp8ScheduleInstance<Fp8A16GemvSchedule<1, 1, Values, 4, Fp8CodeCache::Default, 1, 1>, K>;
    static_assert(Rows * KWarps * 32 <= 1024);
    validate_fp8_operands<Schedule>(p);
    if (p.rows % Rows != 0 || p.tokens > common::kCudaGridYLimit)
        throw std::invalid_argument(
            "FP8 split-K GEMV requires complete row tiles and a valid token grid");
    const dim3 grid(p.rows / Rows, p.tokens);
    fp8_a16_split_k_gemv_kernel<K, Rows, KWarps, Values>
        <<<grid, Rows * KWarps * 32, 0, stream>>>(p, output);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail
