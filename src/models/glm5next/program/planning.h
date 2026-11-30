#pragma once

#include "models/common/context/directory.h"
#include "models/common/moe/distributed_moe.h"
#include "models/common/speculative/round_plan.h"
#include "models/common/vocabulary.h"
#include "models/glm5next/execution/workspace.h"
#include "models/glm5next/program/frame.h"
#include "models/glm5next/state/context.h"
#include "runtime/engine/context_capacity.h"

namespace ninfer::models::glm5next {

struct ExecutionPlan {
    std::shared_ptr<const execution::ModelProfile> profile;
    ExecutionShape shape;
    std::shared_ptr<const BatchExecutionPlan> batches;
    std::shared_ptr<const speculative::DecodeGraphRoutes> decode_routes;
    StateLayout state;
    CacheLayout main;
    std::optional<CacheLayout> mtp;
    FrameLayout frame;
    execution::WorkspacePlan workspace;
    std::optional<moe::DistributedMoeConfig> distributed_moe;
    moe::DistributedMoeMemory distributed_moe_memory{};
    std::optional<CoupledVocabConfig> coupled_vocab;
    std::size_t coupled_vocab_device_bytes = 0;
    std::array<LayoutRegion, 2> peer_staging;
    std::size_t fixed_bytes         = 0;
    std::size_t mapping_elements    = 0;
    std::size_t pinned_output_bytes = 0;
    runtime::ContextCapacityResolution capacity;
    bool use_cuda_graph = false;

    [[nodiscard]] std::size_t pinned_bytes() const;
    [[nodiscard]] std::size_t pinned_context_counts_bytes() const;
    [[nodiscard]] std::size_t device_bytes() const;
    [[nodiscard]] std::size_t reservation_bytes() const;
};

// Plans eager execution resources. The Program's graph preparation accounts its own storage.
[[nodiscard]] ExecutionPlan plan_execution(
    std::shared_ptr<const execution::ModelProfile>, const EngineOptions&,
    KvCacheVectorFormat index_format, std::int32_t sm_count, BatchExecutionSpec,
    const distributed::GroupFabricProfile& expert_fabric = {});
[[nodiscard]] runtime::ContextCapacityPlan describe_execution_capacity(const ExecutionPlan&);
// Local parts only; the group preparation assembles the complete directory before construction.
[[nodiscard]] context::ContextDirectorySpec describe_context(const ExecutionPlan&);

} // namespace ninfer::models::glm5next
