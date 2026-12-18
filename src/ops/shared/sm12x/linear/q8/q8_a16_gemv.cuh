#pragma once

#include "shared/cuda/primitives/memory.cuh"
#include "shared/cuda/primitives/reduce.cuh"
#include "shared/cuda/primitives/convert.cuh"
#include "shared/sm12x/linear/epilogue/compat.cuh"
#include "shared/sm12x/linear/q8/q8_schedule.cuh"
#include "pdl.cuh"
#include "shared/sm12x/linear/q8/q8_operands.cuh"

namespace ninfer::ops::sm12x::q8 {
template <class Schedule, bool FullRows, class Output, class Epilogue, bool Paired = false>
__global__ __launch_bounds__(Schedule::kThreads, Schedule::kMinBlocksPerSm) void q8_a16_gemv_kernel(
    Q8LinearOperands operands, const __grid_constant__ Output output, Epilogue epilogue) {
    constexpr int R = Schedule::kBlockRows, W = Schedule::kWarpsPerRow;
    static_assert(!Paired || (R % 2 == 0));
    constexpr int kHalfR = R / 2;
    const int k          = Schedule::kStaticK > 0 ? Schedule::kStaticK : operands.k;
    const int padded_k   = Schedule::kStaticK > 0 ? Schedule::kStaticK : operands.padded_k;
    const int half_rows  = operands.rows >> 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int local_row = warp / W, split = warp % W;
    const int out_row = Paired ? (static_cast<int>(blockIdx.x) * kHalfR +
                                  (local_row < kHalfR ? local_row : local_row - kHalfR))
                               : (static_cast<int>(blockIdx.x) * R + local_row);
    const int row = Paired ? (out_row + (local_row >= kHalfR ? half_rows : 0)) : out_row;
    float acc     = 0.0f;
    if (FullRows || (Paired ? (out_row < half_rows) : (row < operands.rows))) {
        const auto* code_row = operands.codes + static_cast<std::int64_t>(row) * padded_k;
        const auto* scale_row =
            operands.scales + static_cast<std::int64_t>(row) * (padded_k / 32) * 2;
#pragma unroll Schedule::kUnroll
        for (int phase = split; phase < (k + 255) / 256; phase += W) {
            unsigned bits = 0;
            if (lane < 8 && (Schedule::kStaticK > 0 || phase * 256 + lane * 32 < k))
                bits = common::load_ldg<std::uint16_t>(scale_row + (phase * 8 + lane) * 2);
            bits              = __shfl_sync(0xffffffffu, bits, lane >> 2);
            const float scale = __half2float(__ushort_as_half(bits));
            const int kk      = phase * 256 + lane * 8;
            if (Schedule::kStaticK > 0 || kk < k) {
                const uint2 codes  = common::load_ldg<uint2>(code_row + kk);
                const uint4 values = common::load_ldg<uint4>(operands.x + kk);
                const float2 xv[]{common::bf16x2_bits_to_float2(values.x),
                                  common::bf16x2_bits_to_float2(values.y),
                                  common::bf16x2_bits_to_float2(values.z),
                                  common::bf16x2_bits_to_float2(values.w)};
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned word = i < 4 ? codes.x : codes.y;
                    const float weight =
                        static_cast<float>(static_cast<std::int8_t>(word >> ((i & 3) * 8))) * scale;
                    acc = fmaf(weight, (i & 1) ? xv[i / 2].y : xv[i / 2].x, acc);
                }
            }
        }
    }
    acc = common::warp_reduce_sum(acc);
    if constexpr (Paired) {
        __shared__ float partial[R][W];
        if (lane == 0) partial[local_row][split] = acc;
        __syncthreads();
        if (lane == 0 && split == 0 && local_row < kHalfR && (FullRows || out_row < half_rows)) {
            float g = partial[local_row][0];
            float u = partial[local_row + kHalfR][0];
#pragma unroll
            for (int i = 1; i < W; ++i) {
                g += partial[local_row][i];
                u += partial[local_row + kHalfR][i];
            }
            epilogue.apply_pair(output, out_row, 0, g, u);
        }
    } else if constexpr (W > 1) {
        __shared__ float partial[R][W];
        if (lane == 0) partial[local_row][split] = acc;
        __syncthreads();
        if (lane == 0 && split == 0 && (FullRows || row < operands.rows)) {
            float values[1]{partial[local_row][0]};
#pragma unroll
            for (int i = 1; i < W; ++i) values[0] += partial[local_row][i];
            linear_finish_row(q8_bind_output(output, static_cast<int>(blockIdx.x) * R), epilogue,
                              row, 0, values, 1);
        }
    } else if (lane == 0 && (FullRows || row < operands.rows)) {
        const float values[1]{acc};
        linear_finish_row(q8_bind_output(output, static_cast<int>(blockIdx.x) * R), epilogue, row,
                          0, values, 1);
    }
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
}
} // namespace ninfer::ops::sm12x::q8
