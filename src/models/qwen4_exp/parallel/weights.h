#pragma once

#include "models/common/parallel_weights.h"
#include "models/qwen4_exp/parallel/plan.h"

namespace ninfer::models::qwen4_exp {

struct WeightSelection {
    SelectedWeights weights;
    std::vector<std::size_t> ple;
    // Maps each selected expert bank index in `weights.experts` back to its global ExpertBankId.
    std::vector<std::size_t> expert_bank_ids;
};

[[nodiscard]] WeightSelection select_weights(const artifact::Reader&, const ModelDefinition&,
                                             const RankPlan&, Device);

} // namespace ninfer::models::qwen4_exp
