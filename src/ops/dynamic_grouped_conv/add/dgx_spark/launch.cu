#include "ops/dynamic_grouped_conv/add/launch.h"
#include "ops/dynamic_grouped_conv/add/finish.cuh"
#include "ops/linear/kernels/q8/q8_a16_tma_k32.cuh"
#include "ops/linear/kernels/q8/q8_sliced_k_launch.cuh"

namespace ninfer::ops::detail::dynamic_grouped_conv::add {
namespace {
struct SparkConvolution {
    const __nv_bfloat16 *base, *delta;
    __nv_bfloat16* residual;
    int width;

    template <int Rows, int Capacity>
    __device__ void apply_tile(LinearBf16Output, int row0, int token0, const float* z, int stride,
                               int tokens, int) const {
        for (int i = threadIdx.x; i < Rows * tokens; i += blockDim.x) {
            const int row = i % Rows, col = i / Rows, token = token0 + col;
            const auto* projection = z + row * stride + col;
            // The convolution consumes the represented BF16 projection in both routes.
            const float current = __bfloat162float(__float2bfloat16_rn(projection[0]));
            const float previous =
                token % width ? __bfloat162float(__float2bfloat16_rn(projection[-1])) : 0.0f;
            finish_value<2048>(row0 + row, token, width, current, previous, base, delta, residual);
        }
    }
};

template <int Columns>
void spark_fused(Q8LinearOperands operands, SparkConvolution convolution, cudaStream_t stream) {
    using Schedule = Q8A16SlicedKMmaSchedule<Columns, 8, 1, 2, Q8ScaleAccess::Shared, Cache::ca,
                                             Cache::cg, Q8ActivationStage::ActiveOnly, 2048>;
    // The single column tile covers complete requests, including the previous tap.
    launch_q8_a16_sliced_k_mma<Schedule>(operands, LinearBf16Output{convolution.residual, 2048},
                                         convolution, stream);
}

void launch_spark_fused(Q8LinearOperands operands, SparkConvolution convolution,
                        cudaStream_t stream) {
    if (operands.tokens <= 8) return spark_fused<8>(operands, convolution, stream);
    spark_fused<16>(operands, convolution, stream);
}

template <int K>
void launch_spark_tma(Q8LinearOperands operands, Tensor& result, cudaStream_t stream) {
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(result.data), 2048};
    if (operands.tokens <= 192) {
        using Schedule = Q8A16TmaMmaSchedule<32, 64, 32, 16, 2, 8, K, 64, true, true, true>;
        return launch_q8_a16_tma_mma<Schedule>(operands, output, LinearIdentityEpilogue{}, stream);
    }
    launch_q8_a16_tma_k32<Q8A16TmaK32Schedule<16, K, true>>(operands, output,
                                                            LinearIdentityEpilogue{}, stream);
}
} // namespace

void launch_spark(Plan plan, const Tensor& x, const Weight& weight, const Tensor& base,
                  const Tensor& delta, Tensor& residual, Tensor& projected, cudaStream_t stream) {
    const int tokens    = x.ne[1] * x.ne[2];
    const auto operands = q8_linear_operands(x.view({x.ne[0], tokens}), weight);
    if (plan.projection == Projection::SparkFused) {
        const SparkConvolution convolution{static_cast<const __nv_bfloat16*>(base.data),
                                           static_cast<const __nv_bfloat16*>(delta.data),
                                           static_cast<__nv_bfloat16*>(residual.data), x.ne[1]};
        return launch_spark_fused(operands, convolution, stream);
    }
    auto result = projected.view({residual.ne[0], tokens});
    if (x.ne[0] == 2048)
        launch_spark_tma<2048>(operands, result, stream);
    else
        launch_spark_tma<6144>(operands, result, stream);
    launch_h2048_finish(projected, base, delta, residual, stream);
}
} // namespace ninfer::ops::detail::dynamic_grouped_conv::add
