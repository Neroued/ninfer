#include "common/qwen/audio/sharding.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::models::qwen::audio {

void register_audio_weight_specs(const artifact::Reader& reader, const WhisperAudioConfig& cfg,
                                 std::vector<model::WeightParamSpec>& out_specs,
                                 artifact::CompositeBindingMap& out_composites) {
    const auto M   = static_cast<std::uint64_t>(cfg.num_mel_bins);
    const auto H   = static_cast<std::uint64_t>(cfg.hidden_size);
    const auto I   = static_cast<std::uint64_t>(cfg.ffn_dim);
    const auto POS = static_cast<std::uint64_t>(cfg.max_source_positions);
    const auto OH  = static_cast<std::uint64_t>(cfg.output_hidden_size);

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

    // Whisper conv stem + learned positional embeddings
    add("audio/conv1/weight", {H, M, 3U});
    add("audio/conv1/bias", {H});
    add("audio/conv2/weight", {H, H, 3U});
    add("audio/conv2/bias", {H});
    add("audio/position_embedding", {POS, H});

    for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        const std::string p = audio_layer_prefix(l);
        add(p + "self_attn_norm_weight", {H});
        add(p + "self_attn_norm_bias", {H});
        add(p + "final_norm_weight", {H});
        add(p + "final_norm_bias", {H});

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

    add("audio/post_norm_weight", {H});
    add("audio/post_norm_bias", {H});

    // MultiModalProjector: Linear(H -> OH) + ReLU + Linear(OH -> OH)
    add("audio/projector/linear1", {OH, H}, WeightUsage::LinearMatrix);
    add("audio/projector/linear1_bias", {OH});
    add("audio/projector/linear2", {OH, OH}, WeightUsage::LinearMatrix);
    add("audio/projector/linear2_bias", {OH});
}

} // namespace ninfer::models::qwen::audio
