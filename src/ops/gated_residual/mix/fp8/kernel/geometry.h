#pragma once

#include "ops/gated_residual/operands.h"

namespace ninfer::ops::detail::hc::mix::fp8 {
template <int Width, int Rank>
struct Geometry {
    static constexpr int kWidth = Width, kRank = Rank, kStreams = hc::kStreams;
    static constexpr int kTotal = Width * kStreams;
};

using Hc2048 = Geometry<2048, 256>;
using Hc5120 = Geometry<5120, 640>;

} // namespace ninfer::ops::detail::hc::mix::fp8
