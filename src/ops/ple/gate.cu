#include "ops/ple/composition.h"

#include "core/platform.h"
#include "ops/common/host/launch.h"
#include "ops/ple/operands.h"
#include "ops/ple/gate_kernel.cuh"

namespace ninfer::ops::detail::ple {
namespace {

template <int Features, int Block, int Width, bool Scale = false>
__global__ void gate_kernel(const __grid_constant__ GateArguments a) {
    constexpr int items     = (Features + Block * Width - 1) / (Block * Width);
    const std::int64_t work = std::int64_t(a.tokens) * kStreams;
    for (std::int64_t job = blockIdx.x; job < work; job += gridDim.x) {
        const int s = job % kStreams, t = job / kStreams, b = blockIdx.y;
        const auto column = std::int64_t(b) * a.tokens + t;
        const auto base   = column * (Features * kStreams) + s * Features;
        if (t >= a.valid[b]) {
            if constexpr (!Scale) {
#pragma unroll
                for (int i = 0; i < items; ++i) {
                    const int d = (threadIdx.x + i * Block) * Width;
                    if (d < Features) common::Bf16Vector<Width>{}.store(a.gated + base + d);
                }
            }
            continue;
        }
        gate_column<Features, Block, Width, !Scale, Scale>(
            a, b, t, s, base, [&](int, int d, auto, auto n) {
                const int start = Scale && !a.offsets ? 0 : a.offsets[b];
                auto* record    = a.records + b * a.record_batch +
                               (std::int64_t(start) + t) * a.record_token + s * Features;
                n.store(record + d);
            });
        __syncthreads();
    }
}

template <int Features, int Block, int Width, bool Scale = false>
void launch_gate(const GateArguments& args, cudaStream_t stream) {
    const auto groups = std::int64_t(args.tokens) * kStreams;
    const auto grid   = static_cast<unsigned>(groups < 65535 ? groups : 65535);
    common::for_each_token_slice(args.batch, 1, [&](int offset, int count) {
        auto slice = args;
        slice.key += std::int64_t(offset) * args.key_batch;
        slice.value += std::int64_t(offset) * args.value_batch;
        slice.residual += std::int64_t(offset) * args.tokens * (Features * kStreams);
        if constexpr (Scale)
            slice.scales += std::int64_t(offset) * args.tokens * kStreams;
        else
            slice.gated += std::int64_t(offset) * args.tokens * (Features * kStreams);
        slice.records += std::int64_t(offset) * args.record_batch;
        slice.valid += offset;
        if (slice.offsets) slice.offsets += offset;
        slice.batch = count;
        gate_kernel<Features, Block, Width, Scale><<<dim3(grid, count), Block, 0, stream>>>(slice);
    });
    CUDA_CHECK(cudaGetLastError());
}

using GateLaunch = void (*)(const GateArguments&, cudaStream_t);

template <int Features, bool Scale = false>
GateLaunch select_gate(const GateArguments& a, bool paired) {
    if (!paired) return launch_gate<Features, 256, 1, Scale>;
    bool wide = true;
    for (const auto* p : {a.key, a.value, a.norm_key, a.norm_query, a.norm_conv,
                          static_cast<const __nv_bfloat16*>(a.records)})
        wide &= reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
    for (auto stride :
         {a.key_token, a.key_batch, a.value_token, a.value_batch, a.record_token, a.record_batch})
        wide &= stride % 8 == 0;
    // A stream fits exactly one 16-byte vector per thread in the aligned route.
    return wide ? launch_gate<Features, Features / 8, 8, Scale>
                : launch_gate<Features, 256, 2, Scale>;
}

bool paired_gate(const PleProjectionView& projected, const PleGateParameters& parameters,
                 const PleConvRecordWindowView& records) {
    return vector_aligned(projected.key, 4) && vector_aligned(projected.value, 4) &&
           vector_aligned(parameters.norm_key, 4) && vector_aligned(parameters.norm_query, 4) &&
           vector_aligned(parameters.norm_conv, 4) && vector_aligned(records.values, 4);
}

} // namespace

void gate_for_conv(const PleProjectionView& projected, const Tensor& residual,
                   const PleGateParameters& parameters, const PleBatchView& batch,
                   const PleConvRecordWindowView& records, const Tensor& scales,
                   CudaExecutionView execution) {
    auto a   = gate_arguments(projected, residual, parameters, batch, &records, nullptr);
    a.scales = static_cast<float*>(scales.data);
    select_gate<kFeatures128, true>(a, paired_gate(projected, parameters, records))(
        a, execution.stream());
}

} // namespace ninfer::ops::detail::ple

namespace ninfer::ops {

void ple_gate(const PleProjectionView& projected, const Tensor& residual,
              const PleGateParameters& parameters, const PleBatchView& batch,
              PleConvRecordWindowView records, Tensor& gated_value, CudaExecutionView execution) {
    using namespace detail::ple;
    validate_gate(projected, residual, parameters, batch, records, gated_value, execution);
    const auto args =
        gate_arguments(projected, residual, parameters, batch, &records, &gated_value);
    const bool paired = paired_gate(projected, parameters, records);
    const auto launch = residual.ne[0] == kFeatures128 ? select_gate<kFeatures128>(args, paired)
                                                       : select_gate<kFeatures160>(args, paired);
    launch(args, execution.stream());
}

} // namespace ninfer::ops
