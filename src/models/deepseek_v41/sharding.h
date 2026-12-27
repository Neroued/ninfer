#pragma once

#include "deepseek_v41/config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
#include "ninfer/types.h"

#include <cstdint>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct DeepSeekV41LoadOptions {
    ServingRole serving_role             = ServingRole::Unified;
    model::PdHandoffMode pd_handoff_mode = model::PdHandoffMode::FullState;
    bool load_vision                     = true;
    bool load_dspark_full                = true;
    bool load_dspark_light_swa           = false;
    bool load_proposal_head              = false;
    bool load_device_engram              = false;
    bool offload_moe_experts             = false;
    std::uint32_t eplb_extra_slots       = 0;
};

struct MainLayerWeightLayout {
    bool loaded              = false;
    bool kv_bridge_only      = false; // True for L20 on Form II Encoder-Only PrefillOnly
    bool wq_a_wkv_fused      = false;
    bool wq_a_before_wkv     = true;
    bool comp_fused          = false; // True when compressor wkv+wgate share one physical object
    bool comp_wkv_before_gate = true;
    bool experts_split_gate_up = false; // True for EXL3 independent w1/w3/w2 banks
    bool has_bias_vl         = false;
    bool has_engram          = false;
    bool engram_device_table = false;
};

struct DsparkLayerWeightLayout {
    bool loaded                = false;
    bool light_swa_only        = false; // True for Form I PrefillOnly 82.6 MiB light DSpark
    bool experts_split_gate_up = false;
};

struct DeepSeekV41ShardingPlan {
    std::vector<model::WeightParamSpec> device_specs;
    artifact::CompositeBindingMap device_composites;

    std::vector<model::WeightParamSpec> host_expert_specs;
    artifact::CompositeBindingMap host_expert_composites;

    std::vector<MainLayerWeightLayout> main_layers;
    std::vector<DsparkLayerWeightLayout> dspark_layers;
    bool encoder_only_prefill = false;
    bool loads_output_head    = true;
    bool loads_proposal_head  = false;
    bool loads_vision         = false;
    bool loads_dspark_full    = false;
    bool loads_dspark_light   = false;
    bool has_confidence_head  = false;
};

[[nodiscard]] DeepSeekV41ShardingPlan
build_sharding_plan(const artifact::Reader& reader, const DeepSeekV41Config& cfg,
                    const model::ExecutionTopology& topo, const DeepSeekV41LoadOptions& opts = {});

} // namespace ninfer::models::deepseek_v41
