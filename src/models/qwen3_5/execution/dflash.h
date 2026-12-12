#pragma once

#include "common/dflash/executor.h"
#include "qwen3_5/execution/text.h"

namespace ninfer::models::qwen3_5 {

using common::dflash::DFlashProposeInput;
using common::dflash::DFlashProposeOutputs;

[[nodiscard]] common::dflash::DFlashBindings bind_dflash(const Qwen35Config& config,
                                                         const Qwen35ContextLayout& layout,
                                                         const Qwen35Weights& weights,
                                                         const model::RankIdentity& rank,
                                                         const ParallelCommBindings& comm);

} // namespace ninfer::models::qwen3_5
