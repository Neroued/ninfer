#include "models/qwen4/config.h"

#include "artifact/schema.h"
#include "models/registry.h"

#include <cmath>
#include <algorithm>

namespace ninfer::models::qwen4 {
namespace {
using artifact::ArtifactError;
using artifact::Json;

std::uint32_t integer(const Json& value, std::string_view name) {
    const auto n = artifact::require_u64(value, name, true);
    if (n > UINT32_MAX) throw ArtifactError(std::string(name) + ": dimension exceeds uint32");
    return static_cast<std::uint32_t>(n);
}

std::uint32_t dimension(const Json& value, const char* name) {
    return integer(value.at(name), name);
}

float positive(const Json& value, const char* name) {
    if (!value.at(name).is_number()) throw ArtifactError(std::string(name) + ": expected number");
    const float result = value.at(name).get<float>();
    if (!(result > 0) || !std::isfinite(result))
        throw ArtifactError(std::string(name) + ": expected positive finite value");
    return result;
}

void expect(const Json& value, const char* key, const Json& expected) {
    if (value.at(key) != expected)
        throw ArtifactError(std::string("Qwen4 ") + key + ": unsupported value");
}

const Json& companion(const artifact::Directory& directory, const char* name) {
    const auto& component = directory.component(name);
    if (component.target != "text")
        throw ArtifactError(std::string(name) + ": target must be text");
    return component.config;
}

TextConfig text_config(const Json& c) {
    const bool dense = c.at("model_type") == "qwen4_text" || c.at("model_type") == "qwen4";
    expect(c, "hidden_act", "silu");
    expect(c, "tie_word_embeddings", false);
    expect(c, "attention_bias", false);
    expect(c, "mamba_ssm_dtype", "float32");

    TextConfig out{};
    out.hidden       = dimension(c, "hidden_size");
    out.vocabulary   = dimension(c, "vocab_size");
    out.max_context  = dimension(c, "max_position_embeddings");
    out.norm_epsilon = positive(c, "rms_norm_eps");
    out.hc           = {dimension(c, "hc_count"), dimension(c, "hc_lowrank")};
    out.gdn = {dimension(c, "linear_num_key_heads"), dimension(c, "linear_num_value_heads"),
               dimension(c, "linear_key_head_dim"), dimension(c, "linear_value_head_dim"),
               dimension(c, "linear_conv_kernel_dim")};
    const auto& gate = c.contains("output_gate_type") && !c.at("output_gate_type").is_null()
                           ? c.at("output_gate_type")
                           : c.at("hidden_act");
    if (gate == "sigmoid")
        out.gdn.output_gate_type = GdnOutputGate::Sigmoid;
    else if (gate == "silu")
        out.gdn.output_gate_type = GdnOutputGate::Silu;
    else
        throw ArtifactError("unsupported Qwen4 GDN output_gate_type");
    const auto& rope = c.at("rope_parameters");
    expect(rope, "rope_type", "default");
    const auto compression = dimension(c, "indexer_compress_ratio");
    const auto budget      = dimension(c, "indexer_budget");
    if (budget % compression)
        throw ArtifactError("QSA token budget must contain whole compressed blocks");
    out.qsa = {dimension(c, "num_attention_heads"),
               dimension(c, "num_key_value_heads"),
               dimension(c, "head_dim"),
               dimension(c, "indexer_n_heads"),
               dimension(c, "indexer_head_dim"),
               compression,
               budget / compression,
               positive(rope, "rope_theta")};
    if (dense)
        out.ffn = DenseFfnConfig{dimension(c, "intermediate_size")};
    else {
        expect(c, "norm_topk_prob", true);
        out.ffn = MoeConfig{dimension(c, "num_experts"), dimension(c, "num_experts_per_tok"),
                            dimension(c, "moe_intermediate_size"),
                            dimension(c, "shared_expert_intermediate_size")};
        if (out.moe_ffn().top_k > out.moe_ffn().experts)
            throw ArtifactError("selected experts exceed expert count");
    }
    if (out.gdn.value_heads % out.gdn.key_heads || out.qsa.query_heads % out.qsa.kv_heads)
        throw ArtifactError("attention head counts must be divisible");
    auto& q          = out.qsa;
    q.index_kv_heads = dimension(c, "indexer_kv_heads");
    if (q.index_heads % q.index_kv_heads)
        throw ArtifactError("index query heads must be divisible by key heads");
    const auto fraction = positive(rope, "partial_rotary_factor");
    if (fraction > 1) throw ArtifactError("partial_rotary_factor exceeds one");
    q.rotary_dim = static_cast<std::uint32_t>(double(q.head_dim) * fraction);
    if (!q.rotary_dim || q.rotary_dim % 2 || q.rotary_dim > q.index_dim)
        throw ArtifactError("rotary dimension must be even and fit both attention and index heads");
    if (!rope.at("mrope_interleaved").is_boolean())
        throw ArtifactError("mrope_interleaved must be boolean");
    q.rope_interleaved   = rope.at("mrope_interleaved").get<bool>();
    const auto& sections = rope.at("mrope_section");
    if (!sections.is_array() || sections.size() != q.rope_sections.size())
        throw ArtifactError("MRoPE requires three sections");
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < q.rope_sections.size(); ++i) {
        const auto n = artifact::require_u64(sections[i], "MRoPE section", false);
        if (n > UINT32_MAX) throw ArtifactError("MRoPE section exceeds uint32");
        q.rope_sections[i] = static_cast<std::uint32_t>(n);
        sum += n;
    }
    if (sum != q.rotary_dim / 2) throw ArtifactError("MRoPE sections differ from the rotary width");
    const auto layers = dimension(c, "num_hidden_layers");
    const auto& kinds = c.at("layer_types");
    if (!kinds.is_array() || kinds.size() != layers)
        throw ArtifactError("Qwen4 layer_types must cover every layer");
    for (const auto& kind : kinds) {
        if (kind == "linear_attention")
            out.layers.push_back({MixerKind::Gdn, out.gdn_layers++});
        else if (kind == "indexed_attention" || kind == "full_attention")
            out.layers.push_back({MixerKind::Qsa, out.qsa_layers++});
        else
            throw ArtifactError("unknown Qwen4 mixer");
    }
    const auto positions = c.contains("ple_layer_ids") && !c.at("ple_layer_ids").is_null()
                               ? c.at("ple_layer_ids")
                               : Json::array();
    const auto eos_field = c.find("eos_token_id");
    if (eos_field != c.end() && !eos_field->is_null() &&
        !(eos_field->is_array() && eos_field->empty())) {
        const auto eos = artifact::require_u64(
            eos_field->is_array() ? eos_field->at(0) : *eos_field, "EOS", false);
        if (eos >= out.vocabulary || eos > INT32_MAX)
            throw ArtifactError("EOS is outside vocabulary");
        out.eos = static_cast<std::int32_t>(eos);
    } else if (!positions.empty())
        throw ArtifactError("PLE requires eos_token_id");
    if (positions.is_array() && positions.empty()) return out;
    if (!positions.is_array() || positions.size() != 1)
        throw ArtifactError("Qwen4 supports at most one PLE layer");
    const auto layer  = artifact::require_u64(positions[0], "PLE layer", false);
    const auto& shard = c.at("ple_shard_shape");
    if (layer >= layers || !shard.is_array() || shard.size() != 2)
        throw ArtifactError("invalid Qwen4 PLE geometry");
    out.ple         = {static_cast<std::uint32_t>(layer),   dimension(c, "split_ngram_parts"),
                       integer(shard[0], "PLE shard rows"), dimension(c, "ple_embed_dim"),
                       dimension(c, "ngram_size"),          dimension(c, "heads_per_ngram"),
                       integer(shard[1], "PLE row width"),  dimension(c, "ple_conv_kernel_size"),
                       dimension(c, "ple_conv_dilation")};
    const auto& ple = *out.ple;
    if (ple.ngram_size < 2 ||
        (ple.embedding % ple.row_width ||
         std::uint64_t(ple.ngram_size - 1) * ple.heads_per_ngram != ple.embedding / ple.row_width))
        throw ArtifactError("PLE head geometry differs from its embedding width");
    return out;
}

qwen::VisionConfig vision_config(const Json& c, std::uint32_t hidden) {
    const auto& kind = c.at("model_type");
    if (kind != "qwen4_vision" && kind != "qwen4" && kind != "qwen4_moe" &&
        kind != "qwen4_moe_vision" && kind != "qwen4_exp_vision")
        throw ArtifactError("Qwen4 model_type: unsupported vision value");
    expect(c, "hidden_act", "gelu_pytorch_tanh");
    expect(c, "in_channels", 3);
    expect(c, "out_hidden_size", hidden);
    expect(c, "deepstack_visual_indexes", Json::array());
    qwen::VisionConfig out{dimension(c, "depth"),
                           dimension(c, "hidden_size"),
                           dimension(c, "intermediate_size"),
                           dimension(c, "num_heads"),
                           dimension(c, "patch_size"),
                           dimension(c, "temporal_patch_size"),
                           dimension(c, "spatial_merge_size"),
                           dimension(c, "num_position_embeddings")};
    out.position_grid_side = static_cast<std::uint32_t>(std::sqrt(out.num_position_embeddings));
    if (out.hidden_size % out.num_heads || (out.hidden_size / out.num_heads) % 4 ||
        std::uint64_t(out.position_grid_side) * out.position_grid_side !=
            out.num_position_embeddings)
        throw ArtifactError("invalid Vision head or square position geometry");
    return out;
}
} // namespace

std::uint64_t GdnConfig::conv_channels() const {
    return artifact::checked_add(artifact::checked_mul(2, key_width(), "GDN Q/K width"),
                                 value_width(), "GDN convolution channels");
}

Config parse_config(const artifact::Directory& directory, const LoadOptions& options) {
    if (options.speculative != SpeculativeBackend::None && !options.mtp() && !options.dflash2())
        throw ArtifactError("Qwen4 supports MTP and DFlash2 speculation");
    try {
        if (resolve_architecture(directory) != Architecture::Qwen4)
            throw ArtifactError("expected Qwen4 text architecture");
    } catch (const std::invalid_argument& e) { throw ArtifactError(e.what()); }
    Config out{text_config(directory.component("text").config), {}, options.mtp()};
    if (options.vision) out.vision = vision_config(companion(directory, "vision"), out.text.hidden);
    if (options.dflash2()) {
        out.draft = dflash::parse_config(directory.component("dflash2"),
                                         {out.text.hidden, out.text.vocabulary,
                                          static_cast<std::uint32_t>(out.text.layers.size())},
                                         true);
        if (!out.draft->dflash2 || out.draft->full_layer_count() || !out.draft->sliding_window)
            throw ArtifactError("Qwen4 DFlash2 requires only sliding-window layers");
        for (const auto layer : out.draft->target_layer_ids)
            if (layer + 1 >= out.text.layers.size())
                throw ArtifactError(
                    "Qwen4 DFlash2 feature capture requires a following attention_hc boundary");
    }
    if (out.mtp) {
        const auto& m     = companion(directory, "mtp");
        const auto type   = directory.component("text").config.at("model_type");
        const bool legacy = type == "qwen4_exp_text" || type == "qwen4_exp";
        const auto family = out.text.is_moe() ? (legacy ? "Qwen4Exp" : "Qwen4Moe") : "Qwen4";
        const auto kind   = out.text.is_moe() ? (legacy ? "qwen4_exp" : "qwen4_moe") : "qwen4";
        expect(m, "architectures", Json::array({std::string(family) + "MTP"}));
        expect(m, "model_type", std::string(kind) + "_mtp");
        constexpr const char* mtp_counts[]{"num_mtp_layers", "mtp_num_hidden_layers",
                                           "num_hidden_layers"};
        const auto count =
            std::find_if(std::begin(mtp_counts), std::end(mtp_counts), [&](const char* field) {
                return m.contains(field) && !m.at(field).is_null();
            });
        if (count == std::end(mtp_counts)) throw ArtifactError("MTP requires a layer count");
        expect(m, *count, 1);
        if (m.contains("hybrid")) expect(m, "hybrid", true);
        const auto kinds = m.contains("mtp_layer_types") && !m.at("mtp_layer_types").is_null()
                               ? m.at("mtp_layer_types")
                               : m.value("layer_types", Json::array({"indexed_attention"}));
        if (kinds != Json::array({"indexed_attention"}) && kinds != Json::array({"full_attention"}))
            throw ArtifactError("MTP requires one indexed attention layer");
        if (m.contains("mtp_use_hidden_state_from_layer"))
            expect(m, "mtp_use_hidden_state_from_layer", nullptr);
        if (m.contains("rope_theta") && positive(m, "rope_theta") != out.text.qsa.rope_theta)
            throw ArtifactError("MTP RoPE differs from Main");
    }
    return out;
}
} // namespace ninfer::models::qwen4
