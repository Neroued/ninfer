#include "ops/gated_residual/mix/fp8/rtx5090/dispatch.h"

#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
constexpr Implementation kImplementations[] = {
    {Hc2048::kWidth, Hc2048::kRank, capacity_h2048, launch_h2048, &fused_h2048},
    {Hc5120::kWidth, Hc5120::kRank, capacity_h5120, launch_h5120},
};
} // namespace

const Implementation& implementation(LinearProfile down, LinearProfile up) {
    for (const auto& entry : kImplementations) {
        const int total = entry.width * hc::kStreams;
        if (down.n == entry.rank && down.k == total && up.n == total && up.k == entry.rank)
            return entry;
    }
    throw std::invalid_argument("hc_mix FP8: unsupported down/up geometry");
}
} // namespace ninfer::ops::detail::hc::mix::fp8
