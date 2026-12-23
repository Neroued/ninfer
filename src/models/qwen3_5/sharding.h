#pragma once

#include "qwen3_5/config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5 {

struct TiedOutputHead {
    Weight weight;
    std::int32_t begin;
};

// Borrow the local output rows from the full input table on the final stage.
[[nodiscard]] TiedOutputHead bind_tied_output_head(const WeightParent& embedding,
                                                    const model::ExecutionTopology& topo,
                                                    model::RankId rank);

struct LayerProjectionLayout {
    // GDN: 1 parent (qkvz) OR 2 parents (qk + vz); a+b combined OR separate
    bool gdn_single_parent  = true;
    bool gdn_ab_combined    = true;
    // Full GQA: 1 parent (qkgv) OR 2 parents (qk + gv)
    bool attn_single_parent = true;
};

struct Qwen35LoadOptions {
    bool load_vision         = true;
    bool load_mtp            = true;
    bool load_dflash         = true;
    bool load_proposal       = true;
    bool offload_moe_experts = false; // True => keep MoE experts host-resident for local_offload
};

struct Qwen35ShardingPlan {
    std::vector<model::WeightParamSpec> device_specs;
    artifact::CompositeBindingMap device_composites;
    // Populated only when offload_moe_experts == true (CPU-resident 3D expert banks)
    std::vector<model::WeightParamSpec> host_expert_specs;
    artifact::CompositeBindingMap host_expert_composites;
    std::vector<LayerProjectionLayout> text_layer_layouts;
    LayerProjectionLayout mtp_layout{};
};

[[nodiscard]] Qwen35ShardingPlan build_sharding_plan(const artifact::Reader& reader,
                                                     const Qwen35Config& cfg,
                                                     const model::ExecutionTopology& topo,
                                                     const Qwen35LoadOptions& opts = {});

} // namespace ninfer::models::qwen3_5
