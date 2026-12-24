#pragma once

#include "glm5next/config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::common {
struct EplbLoadPlan;
}

namespace ninfer::models::glm5next {

enum class KdaControlSlot : std::uint8_t {
    Beta    = 0, // [heads, H]       (TP row-sharded)
    ForgetA = 1, // [gate_lowrank, H] (Replicated)
    GateA   = 2, // [gate_lowrank, H] (Replicated)
};

enum class MlaPrepareSlot : std::uint8_t {
    Latent      = 0, // [latent_dim, H]
    IndexKey    = 1, // [index_dim, H]
    PoolGate    = 2, // [index_dim, H]
    QueryA      = 3, // [query_lowrank, H]
    IndexWeight = 4, // [index_heads, H]
};

inline constexpr std::size_t kMlaPrepareSlotCount = 5U;

[[nodiscard]] constexpr std::string_view mla_prepare_slot_suffix(MlaPrepareSlot slot) noexcept {
    switch (slot) {
    case MlaPrepareSlot::Latent: return "latent";
    case MlaPrepareSlot::IndexKey: return "index_key";
    case MlaPrepareSlot::PoolGate: return "pool_gate";
    case MlaPrepareSlot::QueryA: return "query_a";
    case MlaPrepareSlot::IndexWeight: return "index_weight";
    }
    return "";
}

struct MlaPrepareSlotPlacement {
    MlaPrepareSlot slot     = MlaPrepareSlot::Latent;
    std::uint64_t row_begin = 0; // Row offset inside this physical group
    std::uint64_t rows      = 0;
};

struct MlaPrepareGroupPlan {
    std::string param_name; // Registered spec name (original binding or composite prepare_group_*)
    std::uint64_t total_rows = 0;
    std::vector<MlaPrepareSlotPlacement> members; // Contiguous physical row order
};

struct MlaLayerPacking {
    std::vector<MlaPrepareGroupPlan> prepare_groups; // 1..5 groups covering all 5 slots
    bool query_index_fused  = false;                 // query_b + index_query share one physical object
    bool query_before_index = true;                  // Physical order inside shared query_index object
};

struct LayerProjectionLayout {
    // KDA control {beta, forget_a, gate_a} physical packing
    bool kda_control_fused = false;
    std::array<KdaControlSlot, 3> kda_control_order{
        KdaControlSlot::Beta, KdaControlSlot::ForgetA, KdaControlSlot::GateA};
    // MLA prepare + query_b/index_query physical packing
    MlaLayerPacking mla{};
};

struct Glm5NextLoadOptions {
    bool load_vision         = true;
    bool load_mtp            = true;
    bool load_dflash         = true;
    bool load_proposal       = true;
    common::EplbLoadPlan* eplb = nullptr;
    bool offload_moe_experts = false; // Unsupported on GLM5Next; throws if true
};

struct Glm5NextShardingPlan {
    std::vector<model::WeightParamSpec> device_specs;
    artifact::CompositeBindingMap device_composites;

    std::vector<LayerProjectionLayout> text_layer_layouts;
    MlaLayerPacking mtp_mla_layout{};
    bool has_draft_token_embedding = false;
};

[[nodiscard]] Glm5NextShardingPlan build_sharding_plan(const artifact::Reader& reader,
                                                       const Glm5NextConfig& cfg,
                                                       const model::ExecutionTopology& topo,
                                                       const Glm5NextLoadOptions& opts = {});

} // namespace ninfer::models::glm5next
