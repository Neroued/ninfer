#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/weight_input.h"

#include <array>

namespace ninfer::ops {
namespace {
LinearProfile describe(const WeightInput& input) { return describe_linear_weight({&input, 1}); }

bool fp8_mix(const LinearProfile& down, const LinearProfile& up) {
    if (down.qtype == QType::BF16 && up.qtype == QType::BF16) return false;
    if (down.qtype == QType::FP8_E4M3FN_ROW_BF16 && up.qtype == down.qtype) return true;
    throw std::invalid_argument("hc_mix: unsupported down/up representation");
}
} // namespace

HcFinalMixProfile describe_hc_mix(const WeightInput& down, const WeightInput& up) {
    const auto d = describe(down), u = describe(up);
    if (fp8_mix(d, u)) return HcFp8FinalMixProfile{d, u};
    return HcBf16FinalMixProfile{d, u};
}

HcMixProfile describe_hc_mix(const WeightInput& down, const WeightInput& up,
                             const WeightInput& injection) {
    const auto d = describe(down), u = describe(up);
    auto i = describe(injection);
    if (i.qtype != QType::BF16)
        throw std::invalid_argument("hc_mix: injection requires BF16 weights");
    if (fp8_mix(d, u)) {
        i.policy = LinearPolicy::A16Only;
        return HcFp8MixProfile{d, u, i};
    }
    const std::array rows{down, injection};
    return HcBf16MixProfile{describe_linear_weight(rows), u};
}

HcFinalMixWeights prepare_hc_mix(const WeightInput& down, const WeightInput& up) {
    const auto p = describe_hc_mix(down, up);
    const auto d = prepare_linear_weight(down), u = prepare_linear_weight(up);
    if (std::holds_alternative<HcFp8FinalMixProfile>(p)) return HcFp8FinalMixWeights{d, u};
    return HcBf16FinalMixWeights{d.weight, u.weight};
}

HcMixWeights prepare_hc_mix(const WeightInput& down, const WeightInput& up,
                            const WeightInput& injection) {
    const auto p = describe_hc_mix(down, up, injection);
    const auto u = prepare_linear_weight(up);
    if (std::holds_alternative<HcFp8MixProfile>(p))
        return HcFp8MixWeights{prepare_linear_weight(down), u,
                               prepare_linear_weight(injection).weight};
    const std::array rows{down, injection};
    return HcBf16MixWeights{prepare_linear_weight(rows).weight, u.weight};
}

void hc_mix(const Tensor& z, const HcMixWeights& weights, MemoryArena& arena, Tensor& output,
            Tensor& injection, CudaExecutionView execution) {
    std::visit([&](const auto& w) { hc_mix(z, w, arena, output, injection, execution); }, weights);
}

void hc_mix(const Tensor& z, const HcFinalMixWeights& weights, MemoryArena& arena, Tensor& output,
            CudaExecutionView execution) {
    std::visit([&](const auto& w) { hc_mix(z, w, arena, output, execution); }, weights);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcMixProfile& profile, std::int32_t first,
                                            std::int32_t last) {
    return std::visit(
        [&](const auto& p) { return hc_mix_workspace_capacity_bytes(p, first, last); }, profile);
}

std::size_t hc_mix_workspace_capacity_bytes(const HcFinalMixProfile& profile, std::int32_t first,
                                            std::int32_t last) {
    return std::visit(
        [&](const auto& p) { return hc_mix_workspace_capacity_bytes(p, first, last); }, profile);
}
} // namespace ninfer::ops
