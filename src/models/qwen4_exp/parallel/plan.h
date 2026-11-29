#pragma once

#include "models/common/parallel.h"
#include "models/qwen4_exp/definition.h"
#include "distributed/topology.h"
#include "ninfer/types.h"

namespace ninfer::models::qwen4_exp {

struct RankPlan {
    std::uint32_t rank        = 0;
    std::uint32_t world_size  = 1;
    std::uint32_t size        = 1; // TP size within stage
    std::uint32_t tp_rank     = 0;
    std::uint32_t ep_rank     = 0, ep_size = 1;
    std::uint32_t dp_rank     = 0, dp_size = 1;
    std::uint32_t pp_rank     = 0, pp_size = 1;
    std::uint32_t vocab_tp_rank = 0, vocab_tp_size = 1;
    std::uint32_t mtp_ep_rank   = 0, mtp_ep_size = 1;
    std::uint32_t replica_id  = 0, domain_id = 0;
    std::uint32_t layer_begin = 0, layer_end = 0;
    bool owns_embedding       = true;
    bool owns_ple             = true;
    bool owns_head            = true;
    bool owns_mtp             = false;
    bool owns_vision          = false;
    ple::Placement ple_placement = ple::Placement::Disk;
    bool ple_sharded             = false;
    IndexRange gdn_keys, gdn_values, qsa_queries, qsa_kv, vocabulary, ple_shards;
    std::uint32_t shared_intermediate = 0;
    std::vector<ParameterAssembly> assemblies;
    std::vector<ExpertPartition> experts;
};

struct ParallelPlan {
    distributed::ExecutionTopology topology;
    std::vector<RankPlan> ranks;
};

[[nodiscard]] ParallelPlan
plan_parallel(const ModelDefinition&, const DeploymentOptions&,
              PlePlacementPolicy ple_policy = PlePlacementPolicy::Auto);
[[nodiscard]] RankPlan plan_single_rank(const ModelDefinition&,
                                        PlePlacementPolicy ple_policy = PlePlacementPolicy::Auto);
[[nodiscard]] std::span<const std::uint32_t> default_expert_priority(const TextConfig&,
                                                                     std::size_t layer);
[[nodiscard]] ExpertPlacementTable
expert_placement_for_layer(const TextConfig&, std::uint32_t global_layer, std::uint32_t ep_size,
                           std::uint32_t tp_size = 1, std::uint32_t tp_rank = 0);

} // namespace ninfer::models::qwen4_exp
