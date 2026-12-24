#include "common/qwen/vision/sharding.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen::vision {

void register_vision_weight_specs(const artifact::Reader& reader, const VisionConfig& cfg,
                                  std::vector<model::WeightParamSpec>& out_specs,
                                  artifact::CompositeBindingMap& out_composites) {
    const auto H   = static_cast<std::uint64_t>(cfg.hidden_size);
    const auto I   = static_cast<std::uint64_t>(cfg.intermediate_size);
    const auto PW  = cfg.patch_width();
    const auto MW  = cfg.merger_width();
    const auto OH  = static_cast<std::uint64_t>(cfg.output_hidden_size);
    const auto NPE = static_cast<std::uint64_t>(cfg.num_position_embeddings);

    auto add = [&](std::string name, std::vector<std::uint64_t> shape,
                   WeightUsage usage = WeightUsage::DirectTensor) {
        model::WeightParamSpec spec{};
        spec.param_id     = static_cast<std::uint32_t>(out_specs.size());
        spec.name         = std::move(name);
        spec.global_shape = std::move(shape);
        spec.rule         = model::ShardingRule{.kind       = model::ShardingKind::StageOwned,
                                                .inner_kind = model::ShardingKind::Replicated,
                                                .stage_role = model::StageRole::Vision};
        spec.usage        = usage;
        out_specs.push_back(std::move(spec));
    };

    add("vision/patch_embedding", {H, PW}, WeightUsage::LinearMatrix);
    add("vision/patch_embedding_bias", {H});
    add("vision/position_embedding", {NPE, H});

    for (std::uint32_t l = 0; l < cfg.depth; ++l) {
        const std::string p = vision_layer_prefix(l);
        add(p + "norm1_weight", {H});
        add(p + "norm1_bias", {H});
        add(p + "norm2_weight", {H});
        add(p + "norm2_bias", {H});

        const std::string qkv_name      = p + "attention/qkv";
        const std::string qkv_bias_name = p + "attention/qkv_bias";
        const std::string q_s = p + "attention/query", k_s = p + "attention/key",
                          v_s  = p + "attention/value";
        const std::string qb_s = p + "attention/query_bias", kb_s = p + "attention/key_bias",
                          vb_s = p + "attention/value_bias";
        const std::array<std::string_view, 3> qkv_parts{q_s, k_s, v_s};
        const std::array<std::string_view, 3> qkvb_parts{qb_s, kb_s, vb_s};
        out_composites.emplace(qkv_name, artifact::concat_bindings(reader, qkv_parts));
        out_composites.emplace(qkv_bias_name, artifact::concat_bindings(reader, qkvb_parts));
        add(qkv_name, {3 * H, H}, WeightUsage::LinearMatrix);
        add(qkv_bias_name, {3 * H});

        add(p + "attention/output", {H, H}, WeightUsage::LinearMatrix);
        add(p + "attention/output_bias", {H});
        add(p + "mlp/fc1", {I, H}, WeightUsage::LinearMatrix);
        add(p + "mlp/fc1_bias", {I});
        add(p + "mlp/fc2", {H, I}, WeightUsage::LinearMatrix);
        add(p + "mlp/fc2_bias", {H});
    }

    add("vision/merger/norm_weight", {H});
    add("vision/merger/norm_bias", {H});
    add("vision/merger/fc1", {MW, MW}, WeightUsage::LinearMatrix);
    add("vision/merger/fc1_bias", {MW});
    add("vision/merger/fc2", {OH, MW}, WeightUsage::LinearMatrix);
    add("vision/merger/fc2_bias", {OH});
}

} // namespace ninfer::models::qwen::vision
