#pragma once

#include "models/common/parallel_weights.h"
#include "models/qwen4/parallel/plan.h"

namespace ninfer::models::qwen4 {

struct WeightSelection {
    SelectedWeights weights;
    std::vector<std::size_t> ple;
};

[[nodiscard]] WeightSelection select_weights(const artifact::Reader&, const ModelDefinition&,
                                             const RankPlan&, Device, bool include_ple = true);

} // namespace ninfer::models::qwen4
