#include "ninfer/ops/gated_residual.h"
#include "core/platform.h"
#include "ops/common/host/launch.h"
#include "ops/common/host/operands.h"
#include "ops/common/numeric/convert.cuh"
#include "ops/gated_residual/operands.h"

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr char kOp[]          = "hc_stream_mean";
constexpr int kVectorElements = 8;
constexpr int kStreams        = detail::hc::kStreams;

template <int Threads, bool Streaming = false>
__global__ __launch_bounds__(Threads) void stream_mean_kernel(const uint4* __restrict__ residual,
                                                              uint4* __restrict__ output,
                                                              int vectors,
                                                              std::size_t output_stride) {
    const int d = blockIdx.x * Threads + threadIdx.x;
    if (d >= vectors) return;
    const auto* column = residual + std::size_t(blockIdx.y) * kStreams * vectors + d;
    const auto load    = [](const uint4* address) {
        if constexpr (Streaming) return common::streaming_load(address);
        return *address;
    };
    const uint4 x0 = load(column), x1 = load(column + vectors);
    const uint4 x2 = load(column + 2 * vectors), x3 = load(column + 3 * vectors);
    const auto s0 = common::load_vec<common::Bf16x8Pack>(&x0);
    const auto s1 = common::load_vec<common::Bf16x8Pack>(&x1);
    const auto s2 = common::load_vec<common::Bf16x8Pack>(&x2);
    const auto s3 = common::load_vec<common::Bf16x8Pack>(&x3);
    common::Bf16x8Pack result;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(s0.pair[i]), b = __bfloat1622float2(s1.pair[i]);
        const float2 c = __bfloat1622float2(s2.pair[i]), e = __bfloat1622float2(s3.pair[i]);
        result.pair[i] =
            __floats2bfloat162_rn((a.x + b.x + c.x + e.x) * 0.25F, (a.y + b.y + c.y + e.y) * 0.25F);
    }
    output[blockIdx.y * output_stride + d] = common::load_vec<uint4>(&result);
}

template <int Threads, bool Streaming = false>
void launch(const Tensor& residual, Tensor& output, cudaStream_t stream) {
    const int vectors        = residual.ne[0] / kVectorElements;
    const auto output_stride = std::size_t(output.nb[1]) / sizeof(uint4);
    const auto* input        = static_cast<const uint4*>(residual.data);
    auto* destination        = static_cast<uint4*>(output.data);
    common::for_each_token_slice(residual.ne[2], 1, [&](int offset, int count) {
        const dim3 grid((vectors + Threads - 1) / Threads, count);
        const auto first = std::size_t(offset);
        stream_mean_kernel<Threads, Streaming><<<grid, Threads, 0, stream>>>(
            input + first * kStreams * vectors, destination + first * output_stride, vectors,
            output_stride);
    });
}

} // namespace

void hc_stream_mean(const Tensor& residual, Tensor& output, CudaExecutionView execution) {
    namespace operand = common::operand;
    const int width = residual.ne[0], columns = residual.ne[2];
    if (width <= 0 || width % kVectorElements || columns < 1)
        throw std::invalid_argument(
            "hc_stream_mean: H must be a positive multiple of 8 and M positive");
    operand::tensor(residual, DType::BF16, {width, kStreams, columns}, sizeof(uint4), kOp,
                    "residual", execution.device());

    operand::device(output.device, execution.device(), kOp, "output");
    operand::shape(output, {width, columns, 1, 1}, kOp, "output");
    const auto row_bytes = std::int64_t(width) * sizeof(__nv_bfloat16);
    if (output.dtype != DType::BF16 || !operand::aligned(output.data, sizeof(uint4)) ||
        output.nb[0] != sizeof(__nv_bfloat16) ||
        output.nb[1] < static_cast<std::int64_t>(row_bytes) || output.nb[1] % sizeof(uint4))
        throw std::invalid_argument("hc_stream_mean: invalid output dtype, alignment or strides");

    const auto last_column = operand::bytes(columns - 1, output.nb[1], kOp);
    if (row_bytes > std::numeric_limits<std::size_t>::max() - last_column)
        throw std::overflow_error("hc_stream_mean: output byte extent overflows");
    operand::disjoint(operand::range(residual, kOp),
                      operand::range(output.data, last_column + row_bytes, kOp), kOp);

    // Split narrow batches across more SMs and use larger CTAs for throughput.
    const auto stream = execution.stream();
#if NINFER_TARGET_SPARK
    if (width == 2048 && columns >= 2048)
        launch<128, true>(residual, output, stream);
    else
#endif
        if (columns <= 8)
        launch<32>(residual, output, stream);
    else if (columns <= 64)
        launch<64>(residual, output, stream);
    else
        launch<256>(residual, output, stream);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops
