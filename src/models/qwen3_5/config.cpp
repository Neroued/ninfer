#include "qwen3_5/config.h"

#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5 {
namespace {

std::uint32_t req_u32(json::Val obj, std::string_view key, std::string_view label,
                      bool positive = true) {
    const auto n =
        artifact::require_u64(obj.at(key), std::string(label) + "." + std::string(key), positive);
    if (n > UINT32_MAX) { throw std::invalid_argument("qwen3_5: oversized " + std::string(key)); }
    return static_cast<std::uint32_t>(n);
}

float opt_f32(json::Val obj, std::string_view key, float fallback) {
    if (auto v = obj.find(key); v.valid() && v.is_number()) {
        return static_cast<float>(v.as_f64());
    }
    return fallback;
}

std::vector<TokenId> parse_eos(const artifact::Reader& reader, const artifact::Component& text) {
    std::vector<TokenId> eos;
    const auto add = [&](json::Val value) {
        if (!value.is_uint() || value.as_u64() > std::numeric_limits<TokenId>::max()) {
            throw std::invalid_argument("qwen3_5: invalid EOS token ID");
        }
        eos.push_back(static_cast<TokenId>(value.as_u64()));
    };
    const auto read = [&](json::Val config) {
        const auto ev = config.find("eos_token_id");
        if (!ev.valid() || ev.is_null()) { return; }
        if (ev.is_array()) {
            for (const auto item : ev.array()) { add(item); }
        } else {
            add(ev);
        }
    };
    const auto it = text.resources.find("generation_config.json");
    if (it != text.resources.end()) {
        const auto bytes = reader.read_object(it->second);
        std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        auto doc = artifact::parse_json(sv, "generation_config.json");
        read(doc.root());
    }
    if (eos.empty()) { read(text.config); }
    if (eos.empty()) { throw std::invalid_argument("qwen3_5: missing EOS token ID"); }
    return eos;
}

} // namespace

model::ArtifactMatcher qwen3_5_artifact_matcher() noexcept {
    static constexpr std::string_view types[]         = {"qwen3_5_text", "qwen3_5_moe_text"};
    static constexpr std::string_view architectures[] = {"Qwen3_5ForCausalLM",
                                                         "Qwen3_5MoeForCausalLM"};
    return {types, architectures};
}

bool is_qwen3_5_artifact(const artifact::Reader& reader) noexcept {
    try {
        const auto& dir = reader.directory();
        auto it         = dir.components.find("text");
        if (it == dir.components.end()) { return false; }
        return qwen3_5_artifact_matcher().match_priority(it->second.config).has_value();
    } catch (...) {
    }
    return false;
}

Qwen35Config parse_config(const artifact::Reader& reader) {
    const auto& dir  = reader.directory();
    const auto& tcomp = dir.component("text");
    const json::Val tc = tcomp.config;

    Qwen35Config out{};
    auto& t = out.text;
    if (auto mt = tc.find("model_type"); mt.valid() && mt.is_string()) {
        t.model_type = std::string(mt.as_string());
    }
    if (auto archs = tc.find("architectures"); archs.valid() && archs.is_array() && !archs.empty()) {
        t.architecture = std::string(archs.at(0).as_string());
    }
    t.is_moe = (t.model_type == "qwen3_5_moe_text" || t.architecture == "Qwen3_5MoeForCausalLM" ||
                tc.contains("num_experts"));

    t.hidden_size       = req_u32(tc, "hidden_size", "text");
    t.vocab_size        = req_u32(tc, "vocab_size", "text");
    t.num_hidden_layers = req_u32(tc, "num_hidden_layers", "text");
    if (auto mp = tc.find("max_position_embeddings"); mp.valid() && mp.is_uint()) {
        t.max_position_embeddings = static_cast<std::uint32_t>(mp.as_u64());
    }
    if (auto tw = tc.find("tie_word_embeddings"); tw.valid() && tw.is_bool()) {
        t.tie_word_embeddings = tw.as_bool();
    }
    t.rms_norm_eps = opt_f32(tc, "rms_norm_eps", 1.0e-6F);

    t.num_attention_heads = req_u32(tc, "num_attention_heads", "text");
    t.num_key_value_heads = req_u32(tc, "num_key_value_heads", "text");
    t.head_dim            = req_u32(tc, "head_dim", "text");

    if (auto rp = tc.find("rope_parameters"); rp.valid()) {
        if (!rp.is_object()) { throw std::invalid_argument("qwen3_5: invalid rope_parameters"); }
        t.rope_theta            = opt_f32(rp, "rope_theta", 10'000'000.0F);
        t.partial_rotary_factor = opt_f32(rp, "partial_rotary_factor", 0.25F);
        if (auto interleave = rp.find("mrope_interleaved"); interleave.valid()) {
            t.mrope_interleaved = interleave.as_bool();
        }
        if (auto ms = rp.find("mrope_section"); ms.valid()) {
            if (!ms.is_array() || ms.size() != 3U) {
                throw std::invalid_argument("qwen3_5: mrope_section must have three axes");
            }
            for (std::size_t i = 0; i < 3U; ++i) {
                if (!ms.at(i).is_uint() || ms.at(i).as_u64() > INT32_MAX) {
                    throw std::invalid_argument("qwen3_5: invalid mrope_section axis length");
                }
                t.mrope_section[i] = static_cast<std::int32_t>(ms.at(i).as_u64());
            }
        }
    }
    if (!(t.partial_rotary_factor > 0 && t.partial_rotary_factor <= 1)) {
        throw std::invalid_argument("qwen3_5: invalid partial_rotary_factor");
    }
    t.rotary_dim = static_cast<std::uint32_t>(static_cast<double>(t.head_dim) *
                                              static_cast<double>(t.partial_rotary_factor));
    if (t.rotary_dim == 0 || (t.rotary_dim & 1U) != 0U || t.rotary_dim > t.head_dim) {
        throw std::invalid_argument("qwen3_5: invalid rotary_dim");
    }

    const auto& axes = t.mrope_section;
    if (static_cast<std::int64_t>(axes[0]) + axes[1] + axes[2] != t.rotary_dim / 2U) {
        throw std::invalid_argument("qwen3_5: mrope_section must sum to rotary_dim / 2");
    }

    if (t.mrope_interleaved) {
        std::array<std::int32_t, 3> counts{};
        for (std::uint32_t pair = 0; pair < t.rotary_dim / 2U; ++pair) {
            const auto lane = pair % 3U;
            const auto axis = pair / 3U < static_cast<std::uint32_t>(axes[lane]) ? lane : 0U;
            ++counts[axis];
        }
        if (counts != axes) {
            throw std::invalid_argument("qwen3_5: mrope_section exceeds interleaved axis ranges");
        }
    }

    t.linear_num_key_heads   = req_u32(tc, "linear_num_key_heads", "text");
    t.linear_key_head_dim    = req_u32(tc, "linear_key_head_dim", "text");
    t.linear_num_value_heads = req_u32(tc, "linear_num_value_heads", "text");
    t.linear_value_head_dim  = req_u32(tc, "linear_value_head_dim", "text");
    t.linear_conv_kernel_dim = req_u32(tc, "linear_conv_kernel_dim", "text");

    const auto lt = tc.at("layer_types");
    if (!lt.is_array() || lt.size() != t.num_hidden_layers) {
        throw std::invalid_argument("qwen3_5: text.layer_types length mismatch");
    }
    t.layer_types.reserve(t.num_hidden_layers);
    t.gdn_layer_index.assign(t.num_hidden_layers, UINT32_MAX);
    t.full_attn_layer_index.assign(t.num_hidden_layers, UINT32_MAX);
    for (std::uint32_t l = 0; l < t.num_hidden_layers; ++l) {
        const auto s = lt.at(l).as_string();
        if (s == "linear_attention") {
            t.layer_types.push_back(LayerKind::Gdn);
            t.gdn_layer_index[l] = t.num_gdn_layers++;
        } else if (s == "full_attention") {
            t.layer_types.push_back(LayerKind::FullAttention);
            t.full_attn_layer_index[l] = t.num_full_attn_layers++;
        } else {
            throw std::invalid_argument("qwen3_5: unknown layer_type: " + std::string(s));
        }
    }

    if (t.is_moe) {
        t.num_experts                     = req_u32(tc, "num_experts", "text");
        t.num_experts_per_tok             = req_u32(tc, "num_experts_per_tok", "text");
        t.moe_intermediate_size           = req_u32(tc, "moe_intermediate_size", "text");
        t.shared_expert_intermediate_size = req_u32(tc, "shared_expert_intermediate_size", "text");
    } else {
        t.intermediate_size = req_u32(tc, "intermediate_size", "text");
    }

    if (tcomp.proposal) {
        if (tcomp.proposal->rows > t.vocab_size) {
            throw std::invalid_argument("qwen3_5: proposal exceeds physical vocabulary");
        }
        t.has_indexed_proposal = tcomp.proposal->indexed;
        t.proposal_rows = t.has_indexed_proposal ? static_cast<std::uint32_t>(tcomp.proposal->rows)
                                                 : t.vocab_size;
    } else if (dir.bindings.contains("proposal/head") &&
               dir.bindings.contains("proposal/token_ids")) {
        t.has_indexed_proposal = true;
        const auto& b          = dir.bindings.at("proposal/token_ids");
        t.proposal_rows        = static_cast<std::uint32_t>(b.elements);
    }

    // Optional Vision component
    if (dir.components.contains("vision")) {
        out.vision              = qwen::vision::parse_vision_config(reader, t.hidden_size);
        out.vision_preprocessor = qwen::vision::parse_vision_preprocessor_options(reader);
    }

    // Optional Audio component (Whisper-medium encoder + ReLU projector)
    if (dir.components.contains("audio")) {
        out.audio = qwen::audio::parse_audio_config(reader);
        if (out.audio.has_value()) {
            out.vision_preprocessor.enable_audio       = true;
            out.vision_preprocessor.audio_stream_input = out.audio->stream_input;
            out.vision_preprocessor.audio_pool_step    = out.audio->pool_step;
            const auto tpc                             = out.audio->tokens_per_chunk();
            if (tpc > 0U) { out.vision_preprocessor.audio_chunk_tokens = tpc; }
        }
    }

    // Optional TTS component (MiniCPM-o 20L Llama + Flow DiT + HiFT vocoder)
    if (dir.components.contains("tts")) { out.tts = qwen::tts::parse_tts_config(reader); }

    // Optional MTP component
    if (dir.components.contains("mtp")) {
        // Converted artifacts may inherit all geometry from text and declare only the architecture.
        const auto mtp   = dir.component("mtp").config;
        const auto match = [&](std::string_view name, std::uint32_t expected) {
            if (mtp.contains(name) && req_u32(mtp, name, "mtp") != expected) {
                throw std::invalid_argument("qwen3_5: MTP " + std::string(name) +
                                            " differs from text");
            }
        };
        match("hidden_size", t.hidden_size);
        match("num_attention_heads", t.num_attention_heads);
        match("num_key_value_heads", t.num_key_value_heads);
        match("head_dim", t.head_dim);
        out.mtp.present = true;
        out.mtp.is_moe  = t.is_moe;
    }

    out.dflash = common::dflash::parse_dflash_config(reader, t.num_hidden_layers, t.vocab_size);

    out.eos_token_ids = parse_eos(reader, tcomp);
    return out;
}

} // namespace ninfer::models::qwen3_5
