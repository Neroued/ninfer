#pragma once

#include "models/common/batch.h"

#include "models/common/moe/schedule.h"
#include "models/common/graph_preparation.h"
#include "models/qwen4/execution/parameters.h"

namespace ninfer::models::qwen4 {

struct GraphPreparationPlan {
    bool enabled = false, offload = false;
    std::uint32_t max_context = 0, max_concurrency = 0, draft_tokens = 0, prefill_chunk = 0;
    SpeculativeBackend speculative = SpeculativeBackend::None;
    bool narrow_dflash             = false;
    KvCacheStorage kv_cache{};
    LinearStateDType linear_state_dtype{};
    BatchExecutionSpec batches;
    bool vision = false;
    std::optional<ple::Placement> ple_placement;
    std::vector<moe::GraphPlan> ordinary, verify;
    friend bool operator==(const GraphPreparationPlan&, const GraphPreparationPlan&) = default;
};

struct GraphCalibration {
    GraphPreparationPlan plan;
    GraphMemorySummary memory;
};

[[nodiscard]] GraphPreparationPlan describe_graph_preparation(const EngineOptions&,
                                                              const BatchExecutionPlan&,
                                                              const moe::Plan*,
                                                              std::optional<ple::Placement>);
[[nodiscard]] GraphCalibration calibrate_graphs(const execution::Parameters&, DeviceContext&,
                                                const EngineOptions&,
                                                std::shared_ptr<const BatchExecutionPlan>,
                                                std::shared_ptr<const moe::Plan>);

} // namespace ninfer::models::qwen4
