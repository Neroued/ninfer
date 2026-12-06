#pragma once

#include "ops/gated_residual/mix/fp8/operands.h"
#include "ops/gated_residual/operands.h"

namespace ninfer::ops::detail::hc::mix::fp8 {

template <int Width, int Rank>
struct Geometry {
    static constexpr int kWidth = Width, kRank = Rank, kStreams = hc::kStreams;
    static constexpr int kTotal = Width * kStreams;
};

using Hc2048 = Geometry<2048, 256>;
using Hc5120 = Geometry<5120, 640>;

extern const FusedImplementation fused_h2048;

inline std::size_t h2048_stream_partial_bytes(int m) {
    return std::size_t(m) * Hc2048::kStreams * (Hc2048::kRank + Hc2048::kStreams) * sizeof(float);
}

void launch_h2048_stream_mix(Weights, const Tensor&, Tensor&, Tensor*, Workspace,
                             CudaExecutionView);
std::size_t capacity_h2048(LinearPolicy, LinearPolicy, bool, int, int);
std::size_t capacity_h5120(LinearPolicy, LinearPolicy, bool, int, int);
void launch_h2048(Weights, const Tensor&, Tensor&, Tensor*, Workspace, CudaExecutionView);
void launch_h5120(Weights, const Tensor&, Tensor&, Tensor*, Workspace, CudaExecutionView);

} // namespace ninfer::ops::detail::hc::mix::fp8
