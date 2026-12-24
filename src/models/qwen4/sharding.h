#pragma once

#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
#include "qwen4/config.h"
#include "qwen4/ple/parameters.h"

#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::models::common {
struct EplbLoadPlan;
}

namespace ninfer::models::qwen4 {

enum class QsaProjPacking : std::uint8_t {
    Fused6Way = 0,  // Single object: [key, value, index_key, query, output_gate, index_query]
    Split2And4 = 1, // proj0: [query, output_gate]; proj1: [key, value, index_query, index_key]
    Individual = 2, // 6 individual projections (e.g. DCP > 1 or non-packed synthetic artifacts)
};

struct LayerProjectionLayout {
    // HC packing: true when down + inject share one physical object [R+4, 4*H]
    bool attn_hc_fused = false;
    bool ffn_hc_fused  = false;
    // GDN: 1-parent (qkvz) vs 2-parent (qk + vz); a+b combined vs separate
    bool gdn_single_parent = true;
    bool gdn_ab_combined   = true;
    // QSA packing mode
    QsaProjPacking qsa_packing = QsaProjPacking::Fused6Way;
};

struct Qwen4LoadOptions {
    bool load_vision         = true;
    bool load_mtp            = true;
    bool load_dflash         = true;
    bool load_proposal       = true;
    common::EplbLoadPlan* eplb = nullptr;
    bool offload_moe_experts = false; // Keep MoE experts host-resident for local_offload
    bool load_device_ple     = false; // Materialize local PLE table shards onto Device VRAM
    ple::PleDeviceShardAssignment ple_device_shards{};
    std::uint32_t ple_total_shards = 0;
};

struct Qwen4ShardingPlan {
    std::vector<model::WeightParamSpec> device_specs;
    artifact::CompositeBindingMap device_composites;
    // Populated only when offload_moe_experts == true (CPU-resident 3D expert banks)
    std::vector<model::WeightParamSpec> host_expert_specs;
    artifact::CompositeBindingMap host_expert_composites;

    std::vector<LayerProjectionLayout> text_layer_layouts;
    LayerProjectionLayout mtp_layout{};
    bool ple_kv_fused = false;
};

struct PleDeviceShardingPlan {
    std::vector<model::WeightParamSpec> device_specs;
    artifact::CompositeBindingMap device_composites;
};

[[nodiscard]] Qwen4ShardingPlan build_sharding_plan(const artifact::Reader& reader,
                                                    const Qwen4Config& cfg,
                                                    const model::ExecutionTopology& topo,
                                                    const Qwen4LoadOptions& opts = {});

[[nodiscard]] PleDeviceShardingPlan
build_ple_device_sharding_plan(const artifact::Reader& ngram_reader, const Qwen4Config& cfg,
                               const Qwen4LoadOptions& opts);

} // namespace ninfer::models::qwen4
