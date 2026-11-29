#pragma once

#include "distributed/topology.h"
#include "models/common/parallel.h"
#include "models/glm5next/definition.h"

namespace ninfer::models::glm5next {

struct DraftPartition {
    IndexRange features, query_heads, key_value_heads, intermediate;
};

struct RankPlan {
    std::uint32_t rank        = 0;
    std::uint32_t world_size  = 1;
    std::uint32_t size        = 1; // TP size
    std::uint32_t tp_rank     = 0;
    std::uint32_t ep_rank     = 0;
    std::uint32_t ep_size     = 1;
    std::uint32_t dp_rank     = 0;
    std::uint32_t dp_size     = 1;
    std::uint32_t pp_rank     = 0;
    std::uint32_t pp_size     = 1;
    std::uint32_t adp_rank    = 0;
    std::uint32_t adp_size    = 1;
    std::uint32_t vocab_tp_rank = 0;
    std::uint32_t vocab_tp_size = 1;
    std::uint32_t mtp_ep_rank = 0;
    std::uint32_t mtp_ep_size = 1;
    std::uint32_t replica_id  = 0;
    std::uint32_t domain_id   = 0;
    std::uint32_t layer_begin = 0;
    std::uint32_t layer_end   = 0;
    bool owns_embedding       = true;
    bool owns_head            = true;
    bool owns_vision          = false;
    bool owns_mtp             = false;
    bool owns_draft           = false;
    IndexRange kda_heads, vocabulary, dense_intermediate, shared_intermediate;
    std::optional<DraftPartition> draft;
    std::vector<ParameterAssembly> assemblies;
    std::vector<ExpertPartition> experts;
};

struct ParallelPlan {
    distributed::ExecutionTopology topology;
    std::vector<RankPlan> ranks;
};

[[nodiscard]] ExpertPlacementTable expert_placement_for_layer(const TextConfig&,
                                                              std::uint32_t ep_size,
                                                              std::uint32_t tp_size,
                                                              std::uint32_t tp_rank);

[[nodiscard]] RankPlan plan_single_rank(const ModelDefinition&);
[[nodiscard]] ParallelPlan plan_parallel(const ModelDefinition&, const DeploymentOptions&);

} // namespace ninfer::models::glm5next
