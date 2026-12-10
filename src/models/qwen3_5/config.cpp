#include "models/qwen3_5/config.h"

#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5 {
namespace {

std::uint32_t req_u32(json::Val obj, std::string_view key, std::string_view label,
                      bool positive = true) {
    return static_cast<std::uint32_t>(
        artifact::require_u64(obj.at(key), std::string(label) + "." + std::string(key), positive));
}

float opt_f32(json::Val obj, std::string_view key, float fallback) {
    if (auto v = obj.find(key); v.valid() && v.is_number()) {
        return static_cast<float>(v.as_f64());
    }
    return fallback;
}

std::vector<TokenId> parse_eos_from_generation_config(const artifact::Reader& reader) {
    std::vector<TokenId> eos;
    const auto& dir = reader.directory();
    auto cit        = dir.components.find("text");
    if (cit == dir.components.end()) { return eos; }
    auto rit = cit->second.resources.find("generation_config.json");
    if (rit == cit->second.resources.end()) { return eos; }
    const auto bytes = reader.read_object(rit->second);
    std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    auto doc = artifact::parse_json(sv, "generation_config.json");
    if (auto ev = doc.root().find("eos_token_id"); ev.valid()) {
        if (ev.is_int()) {
            eos.push_back(static_cast<TokenId>(ev.as_i64()));
        } else if (ev.is_array()) {
            for (const auto item : ev.array()) {
                if (item.is_int()) { eos.push_back(static_cast<TokenId>(item.as_i64())); }
            }
        }
    }
    return eos;
}

} // namespace

bool is_qwen3_5_artifact(const artifact::Reader& reader) noexcept {
    try {
        const auto& dir = reader.directory();
        auto it         = dir.components.find("text");
        if (it == dir.components.end()) { return false; }
        const auto cfg = it->second.config;
        if (auto mt = cfg.find("model_type"); mt.valid() && mt.is_string()) {
            const auto s = mt.as_string();
            if (s == "qwen3_5_text" || s == "qwen3_5_moe_text") { return true; }
        }
        if (auto archs = cfg.find("architectures"); archs.valid() && archs.is_array()) {
            for (const auto a : archs.array()) {
                if (a.is_string()) {
                    const auto s = a.as_string();
                    if (s == "Qwen3_5ForCausalLM" || s == "Qwen3_5MoeForCausalLM") { return true; }
                }
            }
        }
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

    if (auto rp = tc.find("rope_parameters"); rp.valid() && rp.is_object()) {
        t.rope_theta            = opt_f32(rp, "rope_theta", 10'000'000.0F);
        t.partial_rotary_factor = opt_f32(rp, "partial_rotary_factor", 0.25F);
        if (auto ms = rp.find("mrope_section"); ms.valid() && ms.is_array() && ms.size() == 3U) {
            for (std::size_t i = 0; i < 3U; ++i) {
                t.mrope_section[i] = static_cast<std::int32_t>(ms.at(i).as_i64());
            }
        }
    }
    t.rotary_dim = static_cast<std::uint32_t>(
        std::llround(static_cast<double>(t.head_dim) * static_cast<double>(t.partial_rotary_factor)));
    if (t.rotary_dim == 0 || (t.rotary_dim & 1U) != 0U || t.rotary_dim > t.head_dim) {
        throw std::invalid_argument("qwen3_5: invalid rotary_dim");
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

    if (tcomp.proposal.has_value() && tcomp.proposal->indexed) {
        t.has_indexed_proposal = true;
        t.proposal_rows        = static_cast<std::uint32_t>(tcomp.proposal->rows);
    } else if (dir.bindings.contains("proposal/head") && dir.bindings.contains("proposal/token_ids")) {
        t.has_indexed_proposal = true;
        const auto& b          = dir.bindings.at("proposal/token_ids");
        t.proposal_rows        = static_cast<std::uint32_t>(b.elements);
    }

    // Optional Vision component
    if (dir.components.contains("vision")) {
        out.vision              = qwen::vision::parse_vision_config(reader, t.hidden_size);
        out.vision_preprocessor = qwen::vision::parse_vision_preprocessor_options(reader);
    }

    // Optional MTP component
    if (dir.components.contains("mtp")) {
        out.mtp.present = true;
        out.mtp.is_moe  = t.is_moe;
    }

    // Optional DFlash1 ("dflash") or DFlash2 ("dflash2") component
    const bool has_df2 = dir.components.contains("dflash2");
    const bool has_df1 = dir.components.contains("dflash");
    if (has_df2 || has_df1) {
        auto& df          = out.dflash;
        df.present        = true;
        df.is_v2          = has_df2;
        df.binding_prefix = has_df2 ? "dflash2" : "dflash";
        const auto& dcomp = dir.component(df.binding_prefix);
        const json::Val dc = dcomp.config;
        df.num_hidden_layers   = req_u32(dc, "num_hidden_layers", df.binding_prefix);
        df.intermediate_size   = req_u32(dc, "intermediate_size", df.binding_prefix);
        df.num_attention_heads = req_u32(dc, "num_attention_heads", df.binding_prefix);
        df.num_key_value_heads = req_u32(dc, "num_key_value_heads", df.binding_prefix);
        df.head_dim            = req_u32(dc, "head_dim", df.binding_prefix);
        df.sliding_window      = req_u32(dc, "sliding_window", df.binding_prefix);
        df.rms_norm_eps        = opt_f32(dc, "rms_norm_eps", 1.0e-6F);
        if (auto rp = dc.find("rope_parameters"); rp.valid() && rp.is_object()) {
            df.rope_theta = opt_f32(rp, "rope_theta", 10'000'000.0F);
        }
        const auto dlt = dc.at("layer_types");
        if (!dlt.is_array() || dlt.size() != df.num_hidden_layers) {
            throw std::invalid_argument("qwen3_5: dflash layer_types length mismatch");
        }
        for (std::uint32_t l = 0; l < df.num_hidden_layers; ++l) {
            const auto s = dlt.at(l).as_string();
            if (s == "sliding_attention") {
                df.layer_types.push_back(DraftLayerKind::SlidingAttention);
            } else if (s == "full_attention") {
                df.layer_types.push_back(DraftLayerKind::FullAttention);
            } else {
                throw std::invalid_argument("qwen3_5: unknown dflash layer_type: " + std::string(s));
            }
        }
        const auto dfc = dc.at("dflash_config");
        const auto tids = dfc.at("target_layer_ids");
        for (const auto item : tids.array()) {
            df.target_layer_ids.push_back(static_cast<std::uint32_t>(item.as_u64()));
        }
        df.mask_token_id = static_cast<TokenId>(dfc.at("mask_token_id").as_i64());
        if (df.is_v2) {
            df.conv_kernel_size = req_u32(dfc, "conv_kernel_size", "dflash2");
            df.conv_group_size  = req_u32(dfc, "conv_group_size", "dflash2");
            df.selector_rank    = req_u32(dfc, "selector_rank", "dflash2");
            df.selector_top_k   = req_u32(dfc, "selector_top_k", "dflash2");
        }
    }

    out.eos_token_ids = parse_eos_from_generation_config(reader);
    if (out.eos_token_ids.empty()) {
        // Default Qwen3.5 EOS tokens (<|im_end|> = 248046, <|endoftext|> = 248044)
        out.eos_token_ids = {248046, 248044};
    }
    return out;
}

} // namespace ninfer::models::qwen3_5
