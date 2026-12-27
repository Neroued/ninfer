#include "deepseek_v41/config.h"

#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::deepseek_v41 {
namespace {

using artifact::ArtifactError;

std::pair<std::string_view, json::Val>
find_first(json::Val obj, std::initializer_list<std::string_view> keys) {
    for (const std::string_view k : keys) {
        if (const auto v = obj.find(k); v.valid() && !v.is_null()) { return {k, v}; }
    }
    return {{}, {}};
}

std::uint32_t req_u32_from_val(json::Val v, std::string_view key, std::string_view label,
                               bool positive = true) {
    const auto n = artifact::require_u64(v, std::string(label) + "." + std::string(key), positive);
    if (n > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + "." + std::string(key) + ": exceeds uint32");
    }
    return static_cast<std::uint32_t>(n);
}

std::uint32_t req_u32(json::Val obj, std::string_view key, std::string_view label,
                      bool positive = true) {
    return req_u32_from_val(obj.at(key), key, label, positive);
}

std::uint32_t req_u32_alias(json::Val obj, std::initializer_list<std::string_view> keys,
                            std::string_view label, bool positive = true) {
    const auto [k, v] = find_first(obj, keys);
    if (v.valid()) { return req_u32_from_val(v, k, label, positive); }
    return req_u32(obj, *keys.begin(), label, positive);
}

std::uint32_t opt_u32(json::Val obj, std::string_view key, std::uint32_t fallback,
                      std::string_view label, bool positive = true) {
    const auto v = obj.find(key);
    if (!v.valid() || v.is_null()) { return fallback; }
    return req_u32_from_val(v, key, label, positive);
}

std::uint32_t opt_u32_alias(json::Val obj, std::initializer_list<std::string_view> keys,
                            std::uint32_t fallback, std::string_view label, bool positive = true) {
    const auto [k, v] = find_first(obj, keys);
    if (!v.valid()) { return fallback; }
    return req_u32_from_val(v, k, label, positive);
}

float req_f32(json::Val obj, std::string_view key, std::string_view label) {
    const auto v = obj.at(key);
    if (!v.is_number()) {
        throw ArtifactError(std::string(label) + "." + std::string(key) +
                            ": expected finite number");
    }
    const float f = static_cast<float>(v.as_f64());
    if (!std::isfinite(f)) {
        throw ArtifactError(std::string(label) + "." + std::string(key) +
                            ": expected finite number");
    }
    return f;
}

float req_pos_f32(json::Val obj, std::string_view key, std::string_view label) {
    const float f = req_f32(obj, key, label);
    if (!(f > 0.0F)) {
        throw ArtifactError(std::string(label) + "." + std::string(key) +
                            ": expected positive finite number");
    }
    return f;
}

float opt_pos_f32_from_val(json::Val v, std::string_view key, std::string_view label) {
    if (!v.is_number()) {
        throw ArtifactError(std::string(label) + "." + std::string(key) +
                            ": expected positive finite number");
    }
    const float f = static_cast<float>(v.as_f64());
    if (!(f > 0.0F) || !std::isfinite(f)) {
        throw ArtifactError(std::string(label) + "." + std::string(key) +
                            ": expected positive finite number");
    }
    return f;
}

float opt_pos_f32(json::Val obj, std::string_view key, float fallback, std::string_view label) {
    const auto v = obj.find(key);
    if (!v.valid() || v.is_null()) { return fallback; }
    return opt_pos_f32_from_val(v, key, label);
}

float opt_pos_f32_alias(json::Val obj, std::initializer_list<std::string_view> keys, float fallback,
                        std::string_view label) {
    const auto [k, v] = find_first(obj, keys);
    if (!v.valid()) { return fallback; }
    return opt_pos_f32_from_val(v, k, label);
}

std::vector<std::uint32_t> req_u32_array(json::Val obj, std::string_view key,
                                         std::string_view label, bool positive = false) {
    const auto arr = obj.at(key);
    if (!arr.is_array()) {
        throw ArtifactError(std::string(label) + "." + std::string(key) + ": expected array");
    }
    std::vector<std::uint32_t> out;
    out.reserve(arr.size());
    for (const auto item : arr.array()) {
        const auto v =
            artifact::require_u64(item, std::string(label) + "." + std::string(key), positive);
        if (v > std::numeric_limits<std::uint32_t>::max()) {
            throw ArtifactError(std::string(label) + "." + std::string(key) + ": exceeds uint32");
        }
        out.push_back(static_cast<std::uint32_t>(v));
    }
    return out;
}

void append_eos_values(json::Val val, std::uint32_t vocab_size, std::string_view label,
                       std::vector<TokenId>& out) {
    auto push_one = [&](json::Val item) {
        const auto id = artifact::require_u64(item, label, false);
        if (id >= vocab_size ||
            id > static_cast<std::uint64_t>(std::numeric_limits<TokenId>::max())) {
            throw ArtifactError(std::string(label) + ": eos_token_id out of vocab range");
        }
        const auto tok = static_cast<TokenId>(id);
        if (std::ranges::find(out, tok) == out.end()) { out.push_back(tok); }
    };
    if (val.is_array()) {
        for (const auto item : val.array()) { push_one(item); }
    } else {
        push_one(val);
    }
}

const json::Val& companion_config(const artifact::Directory& dir, std::string_view name) {
    const auto& comp = dir.component(name);
    if (!comp.target.has_value() || *comp.target != "text") {
        throw ArtifactError("deepseek_v41." + std::string(name) +
                            ": component target must be text");
    }
    return comp.config;
}

bool match_text_identity(json::Val tc) noexcept {
    try {
        if (const auto mt = tc.find("model_type"); mt.valid() && mt.is_string()) {
            const auto s = mt.as_string();
            if (s == "deepseek_v41_text" || s == "deepseek_v41") { return true; }
        }
        if (const auto archs = tc.find("architectures"); archs.valid() && archs.is_array()) {
            for (const auto a : archs.array()) {
                if (a.is_string() && a.as_string() == "DeepseekV41ForCausalLM") { return true; }
            }
        }
    } catch (...) {}
    return false;
}

TextConfig parse_text_config(const artifact::Directory& dir, std::uint32_t& out_draft_layers) {
    const auto& tcomp             = dir.component("text");
    const json::Val tc            = tcomp.config;
    constexpr std::string_view kL = "deepseek_v41.text";

    if (!match_text_identity(tc)) {
        throw ArtifactError("deepseek_v41.text: incompatible model_type/architectures");
    }
    if (const auto [sf_key, sf] = find_first(tc, {"scoring_func", "score_func"}); sf.valid()) {
        if (!sf.is_string() || sf.as_string() != "sqrtsoftplus") {
            throw ArtifactError("deepseek_v41.text." + std::string(sf_key) +
                                ": expected \"sqrtsoftplus\"");
        }
    }
    if (const auto nt = tc.find("norm_topk_prob"); nt.valid() && !nt.is_null()) {
        if (!nt.is_bool() || !nt.as_bool()) {
            throw ArtifactError("deepseek_v41.text.norm_topk_prob: expected true");
        }
    }

    TextConfig out{};
    out.hidden_size       = req_u32(tc, "hidden_size", kL);
    out.vocab_size        = req_u32(tc, "vocab_size", kL);
    out.num_hidden_layers = req_u32(tc, "num_hidden_layers", kL);
    out_draft_layers      = opt_u32(tc, "num_nextn_predict_layers", 0U, kL, false);

    if ((out.hidden_size % 16U) != 0U) {
        throw ArtifactError("deepseek_v41.text.hidden_size: must be divisible by 16");
    }

    // Support both rms_norm_eps and norm_eps (official config uses rms_norm_eps or norm_eps).
    if (const auto v = tc.find("rms_norm_eps"); v.valid() && !v.is_null()) {
        out.norm_epsilon = req_pos_f32(tc, "rms_norm_eps", kL);
    } else if (const auto alt = tc.find("norm_eps"); alt.valid() && !alt.is_null()) {
        out.norm_epsilon = req_pos_f32(tc, "norm_eps", kL);
    } else {
        out.norm_epsilon = 1e-20F;
    }
    out.swiglu_limit = opt_pos_f32(tc, "swiglu_limit", 10.0F, kL);

    out.mhc.streams             = opt_u32(tc, "hc_mult", 4U, kL);
    out.mhc.sinkhorn_iterations = opt_u32(tc, "hc_sinkhorn_iters", 20U, kL);
    out.mhc.epsilon             = opt_pos_f32(tc, "hc_eps", 1e-6F, kL);
    if (out.mhc.streams < 2U) {
        throw ArtifactError("deepseek_v41.text.hc_mult: must be >= 2");
    }

    // RoPE configuration: prefer canonical HF nested `rope_scaling`, falling back to flat aliases.
    out.rope.rope_theta          = opt_pos_f32(tc, "rope_theta", 10000.0F, kL);
    out.rope.compress_rope_theta = opt_pos_f32(tc, "compress_rope_theta", 160000.0F, kL);
    out.rope.original_seq_len    = opt_u32(tc, "original_seq_len", 65536U, kL);
    out.rope.rope_factor         = opt_pos_f32(tc, "rope_factor", 16.0F, kL);
    out.rope.beta_fast           = opt_pos_f32(tc, "beta_fast", 32.0F, kL);
    out.rope.beta_slow           = opt_pos_f32(tc, "beta_slow", 1.0F, kL);
    if (const auto rs = tc.find("rope_scaling"); rs.valid() && !rs.is_null()) {
        if (!rs.is_object()) {
            throw ArtifactError("deepseek_v41.text.rope_scaling: expected JSON object");
        }
        constexpr std::string_view kRS = "deepseek_v41.text.rope_scaling";
        if (const auto [rt_key, rt] = find_first(rs, {"rope_type", "type"}); rt.valid()) {
            if (!rt.is_string() || (rt.as_string() != "yarn" && rt.as_string() != "default")) {
                throw ArtifactError(std::string(kRS) + "." + std::string(rt_key) +
                                    ": expected \"yarn\"");
            }
        }
        out.rope.original_seq_len = opt_u32_alias(
            rs, {"original_max_position_embeddings", "original_seq_len"}, out.rope.original_seq_len,
            kRS);
        out.rope.rope_factor = opt_pos_f32_alias(rs, {"factor", "rope_factor"},
                                                 out.rope.rope_factor, kRS);
        out.rope.beta_fast   = opt_pos_f32(rs, "beta_fast", out.rope.beta_fast, kRS);
        out.rope.beta_slow   = opt_pos_f32(rs, "beta_slow", out.rope.beta_slow, kRS);
        (void)opt_pos_f32(rs, "mscale", 1.0F, kRS);
        (void)opt_pos_f32(rs, "mscale_all_dim", 1.0F, kRS);
    }
    const std::uint32_t default_max_pos = static_cast<std::uint32_t>(std::min<double>(
        static_cast<double>(out.rope.original_seq_len) * static_cast<double>(out.rope.rope_factor),
        static_cast<double>(std::numeric_limits<std::uint32_t>::max())));
    out.max_position_embeddings = opt_u32(tc, "max_position_embeddings", default_max_pos, kL);

    // CSA2 configuration (canonical HF keys first, inference-script aliases as fallback).
    auto& c                 = out.csa2;
    c.num_attention_heads   = req_u32(tc, "num_attention_heads", kL);
    c.head_dim              = req_u32(tc, "head_dim", kL);
    c.rope_head_dim         = req_u32_alias(tc, {"qk_rope_head_dim", "rope_head_dim"}, kL);
    c.q_lora_rank           = req_u32(tc, "q_lora_rank", kL);
    c.o_lora_rank           = req_u32(tc, "o_lora_rank", kL);
    c.o_groups              = req_u32(tc, "o_groups", kL);
    c.window_size           = req_u32_alias(tc, {"sliding_window", "window_size"}, kL);
    c.index_n_heads         = req_u32(tc, "index_n_heads", kL);
    c.index_head_dim        = req_u32(tc, "index_head_dim", kL);
    c.index_topk            = req_u32(tc, "index_topk", kL);
    c.candidate_source_layer = opt_u32_alias(
        tc, {"candidate_source_layer_id", "candidate_source_layer"}, out.num_hidden_layers / 2U, kL,
        false);
    c.candidate_topk_blocks = opt_u32(tc, "candidate_topk_blocks", 2048U, kL, false);
    c.candidate_block_size  = opt_u32(tc, "candidate_block_size", 8U, kL, false);

    if ((c.head_dim % 32U) != 0U || (c.rope_head_dim % 2U) != 0U || c.rope_head_dim > c.head_dim) {
        throw ArtifactError("deepseek_v41.text: invalid head_dim / rope_head_dim");
    }
    if ((c.index_head_dim % 32U) != 0U || c.rope_head_dim > c.index_head_dim) {
        throw ArtifactError("deepseek_v41.text: invalid index_head_dim");
    }
    if ((c.num_attention_heads % c.o_groups) != 0U) {
        throw ArtifactError("deepseek_v41.text: o_groups must divide num_attention_heads");
    }
    if ((c.candidate_topk_blocks == 0U) != (c.candidate_block_size == 0U)) {
        throw ArtifactError(
            "deepseek_v41.text: candidate_topk_blocks and candidate_block_size must both be 0 or > 0");
    }

    c.compress_ratios        = req_u32_array(tc, "compress_ratios", kL, false);
    c.kv_source_layer_ids    = req_u32_array(tc, "kv_source_layer_ids", kL, false);
    c.index_source_layer_ids = req_u32_array(tc, "index_source_layer_ids", kL, false);

    if (c.compress_ratios.size() != out.num_hidden_layers &&
        c.compress_ratios.size() != out.num_hidden_layers + out_draft_layers) {
        throw ArtifactError(
            "deepseek_v41.text.compress_ratios: length must equal num_hidden_layers (+ draft)");
    }
    for (std::uint32_t l = 0U; l < out.num_hidden_layers; ++l) {
        if (c.compress_ratios[l] > 2U) {
            throw ArtifactError("deepseek_v41.text.compress_ratios: entries must be 0, 1, or 2");
        }
    }
    for (std::uint32_t d = out.num_hidden_layers; d < c.compress_ratios.size(); ++d) {
        if (c.compress_ratios[d] != 0U) {
            throw ArtifactError("deepseek_v41.text.compress_ratios: draft layers must have ratio 0");
        }
    }

    c.is_kv_source.assign(out.num_hidden_layers, false);
    c.is_index_source.assign(out.num_hidden_layers, false);
    c.kv_source_for_layer.assign(out.num_hidden_layers, UINT32_MAX);
    c.index_source_for_layer.assign(out.num_hidden_layers, UINT32_MAX);
    c.compressed_plane_layer_idx.assign(out.num_hidden_layers, UINT32_MAX);
    c.ca_state_layer_idx.assign(out.num_hidden_layers, UINT32_MAX);

    std::uint32_t prev = 0U;
    bool first_kv      = true;
    for (const std::uint32_t lid : c.kv_source_layer_ids) {
        if (lid >= out.num_hidden_layers || (!first_kv && lid <= prev)) {
            throw ArtifactError(
                "deepseek_v41.text.kv_source_layer_ids: must be strictly increasing in [0, L)");
        }
        first_kv = false;
        prev     = lid;
        const std::uint32_t r = c.compress_ratios[lid];
        if (r != 1U && r != 2U) {
            throw ArtifactError(
                "deepseek_v41.text.kv_source_layer_ids: KV source layer must have compress_ratio 1 or 2");
        }
        c.is_kv_source[lid] = true;
        if (r == 2U) {
            c.compressed_plane_layer_idx[lid] = static_cast<std::uint32_t>(c.c2_kv_source_layers.size());
            c.ca_state_layer_idx[lid]         = c.compressed_plane_layer_idx[lid];
            c.c2_kv_source_layers.push_back(lid);
        } else {
            c.compressed_plane_layer_idx[lid] = static_cast<std::uint32_t>(c.c1_kv_source_layers.size());
            c.c1_kv_source_layers.push_back(lid);
        }
    }

    bool first_idx = true;
    prev           = 0U;
    for (const std::uint32_t lid : c.index_source_layer_ids) {
        if (lid >= out.num_hidden_layers || (!first_idx && lid <= prev)) {
            throw ArtifactError(
                "deepseek_v41.text.index_source_layer_ids: must be strictly increasing in [0, L)");
        }
        first_idx = false;
        prev      = lid;
        if (c.compress_ratios[lid] == 0U) {
            throw ArtifactError(
                "deepseek_v41.text.index_source_layer_ids: index source layer must have compress_ratio > 0");
        }
        c.is_index_source[lid] = true;
    }

    std::uint32_t active_kv  = UINT32_MAX;
    std::uint32_t active_idx = UINT32_MAX;
    for (std::uint32_t l = 0U; l < out.num_hidden_layers; ++l) {
        if (c.is_kv_source[l]) { active_kv = l; }
        if (c.is_index_source[l]) { active_idx = l; }
        if (c.compress_ratios[l] > 0U) {
            if (active_kv == UINT32_MAX || active_idx == UINT32_MAX) {
                throw ArtifactError(
                    "deepseek_v41.text: compressed layer precedes first KV or index source");
            }
            if (c.compress_ratios[active_kv] != c.compress_ratios[l]) {
                throw ArtifactError(
                    "deepseek_v41.text: layer compress_ratio disagrees with its active KV source");
            }
            c.kv_source_for_layer[l]        = active_kv;
            c.index_source_for_layer[l]     = active_idx;
            c.compressed_plane_layer_idx[l] = c.compressed_plane_layer_idx[active_kv];
        }
    }
    if (!c.c1_kv_source_layers.empty()) {
        c.decoder_start_layer = c.c1_kv_source_layers.front();
        // Verify clean CED split: all layers before decoder_start_layer have ratio != 1,
        // and all layers at or after decoder_start_layer have ratio == 1.
        for (std::uint32_t l = 0U; l < c.decoder_start_layer; ++l) {
            if (c.compress_ratios[l] == 1U) {
                throw ArtifactError(
                    "deepseek_v41.text: ratio-1 layer precedes first c1 KV source");
            }
        }
        for (std::uint32_t l = c.decoder_start_layer; l < out.num_hidden_layers; ++l) {
            if (c.compress_ratios[l] != 1U) {
                throw ArtifactError(
                    "deepseek_v41.text: decoder region must uniformly use compress_ratio == 1");
            }
        }
    } else {
        c.decoder_start_layer = out.num_hidden_layers / 2U;
    }
    if (c.candidate_topk_blocks > 0U && c.candidate_source_layer < out.num_hidden_layers &&
        !c.is_index_source[c.candidate_source_layer]) {
        throw ArtifactError(
            "deepseek_v41.text: candidate_source_layer must be in index_source_layer_ids");
    }

    // MoE configuration (canonical HF keys first, inference-script aliases as fallback).
    out.moe.n_routed_experts    = req_u32(tc, "n_routed_experts", kL);
    out.moe.n_shared_experts    = opt_u32(tc, "n_shared_experts", 1U, kL);
    out.moe.n_activated_experts = req_u32_alias(tc, {"num_experts_per_tok", "n_activated_experts"},
                                                kL);
    out.moe.moe_intermediate    = req_u32(tc, "moe_intermediate_size", kL);
    out.moe.gate_temp           = opt_pos_f32(tc, "gate_temp", 1.0F, kL);
    out.moe.route_scale = opt_pos_f32_alias(tc, {"routed_scaling_factor", "route_scale"}, 1.5F, kL);
    if (out.moe.n_shared_experts != 1U) {
        throw ArtifactError("deepseek_v41.text.n_shared_experts: expected 1");
    }
    if (out.moe.n_activated_experts > out.moe.n_routed_experts) {
        throw ArtifactError(
            "deepseek_v41.text: n_activated_experts exceeds n_routed_experts");
    }

    // Engram configuration (canonical HF keys first, inference-script aliases as fallback).
    if (const auto [el_key, el] = find_first(tc, {"engram_layer_ids", "engram_layers"});
        el.valid()) {
        out.engram.layer_ids = req_u32_array(tc, el_key, kL, false);
        if (!out.engram.layer_ids.empty()) {
            out.engram.present        = true;
            out.engram.num_embeddings = req_u32_array(tc, "engram_num_embeddings", kL, true);
            out.engram.max_ngram_size = req_u32(tc, "engram_max_ngram_size", kL);
            out.engram.vocab_size     = req_u32(tc, "engram_vocab_size", kL);
            out.engram.compressed_vocab_size =
                opt_u32(tc, "engram_compressed_vocab_size", out.vocab_size, kL);
            out.engram.n_heads  = req_u32(tc, "engram_n_heads", kL);
            out.engram.head_dim = req_u32(tc, "engram_head_dim", kL);
            out.engram.pad_id   = static_cast<TokenId>(
                req_u32_alias(tc, {"engram_pad_token_id", "engram_pad_id"}, kL, false));
            if (out.engram.num_embeddings.size() != out.engram.layer_ids.size()) {
                throw ArtifactError(
                    "deepseek_v41.text: engram_num_embeddings size must match engram_layer_ids");
            }
            if (out.engram.max_ngram_size < 2U || out.engram.head_dim != 256U) {
                throw ArtifactError(
                    "deepseek_v41.text: engram requires max_ngram_size >= 2 and head_dim == 256");
            }
            if (static_cast<std::uint32_t>(out.engram.pad_id) >= out.vocab_size) {
                throw ArtifactError("deepseek_v41.text: engram_pad_id out of vocab range");
            }
            for (std::size_t i = 0U; i < out.engram.layer_ids.size(); ++i) {
                const std::uint32_t lid = out.engram.layer_ids[i];
                if (lid >= out.num_hidden_layers ||
                    (i > 0U && lid <= out.engram.layer_ids[i - 1U])) {
                    throw ArtifactError(
                        "deepseek_v41.text.engram_layer_ids: must be strictly increasing in [0, L)");
                }
            }
        }
    }

    const std::uint32_t default_img_tok = std::min<std::uint32_t>(129264U, out.vocab_size - 1U);
    out.image_token_id =
        static_cast<TokenId>(opt_u32(tc, "image_token_id", default_img_tok, kL, false));
    if (static_cast<std::uint32_t>(out.image_token_id) >= out.vocab_size) {
        throw ArtifactError("deepseek_v41.text.image_token_id: out of vocab range");
    }

    if (tcomp.proposal.has_value()) {
        if (tcomp.proposal->indexed) {
            throw ArtifactError(
                "deepseek_v41.text: indexed proposal head is unsupported (requires full-vocab)");
        }
        if (!dir.bindings.contains("proposal/head")) {
            throw ArtifactError(
                "deepseek_v41.text: proposal descriptor declared but proposal/head binding missing");
        }
        out.has_proposal_head = true;
    } else if (dir.bindings.contains("proposal/head")) {
        out.has_proposal_head = true;
    }

    out.has_bias_vl = dir.bindings.contains("text/layers/0/ffn/gate/bias_vl");

    return out;
}

DsparkConfig parse_dspark_config(const artifact::Directory& dir, const TextConfig& text,
                                 std::uint32_t text_draft_layers) {
    DsparkConfig out{};
    if (!dir.components.contains("dspark")) { return out; }

    const json::Val dc            = companion_config(dir, "dspark");
    const json::Val tc            = dir.component("text").config;
    constexpr std::string_view kD = "deepseek_v41.dspark";

    if (const auto mt = dc.find("model_type"); mt.valid() && mt.is_string()) {
        if (mt.as_string() != "deepseek_v41_dspark") {
            throw ArtifactError("deepseek_v41.dspark.model_type: expected \"deepseek_v41_dspark\"");
        }
    }
    const std::uint32_t d_layers = opt_u32_alias(
        dc, {"num_hidden_layers", "dspark_num_hidden_layers", "dspark_num_layers"},
        opt_u32_alias(tc, {"dspark_num_hidden_layers", "dspark_num_layers"}, text_draft_layers,
                      "deepseek_v41.text"),
        kD);
    if (text_draft_layers > 0U && d_layers != text_draft_layers) {
        throw ArtifactError(
            "deepseek_v41.dspark: num_hidden_layers disagrees with text.num_nextn_predict_layers");
    }
    out.present    = true;
    out.num_layers = d_layers;

    // DSpark fields may reside on dspark config or text config (canonical HF keys first).
    auto pick_u32_alias = [&](std::initializer_list<std::string_view> keys, std::uint32_t fallback,
                              bool positive = true) {
        if (const auto [k, v] = find_first(dc, keys); v.valid()) {
            return req_u32_from_val(v, k, kD, positive);
        }
        return opt_u32_alias(tc, keys, fallback, "deepseek_v41.text", positive);
    };

    out.block_size       = pick_u32_alias({"dspark_block_size"}, 5U);
    out.noise_token_id   = static_cast<TokenId>(pick_u32_alias({"dspark_noise_token_id"}, 0U, false));
    out.markov_rank      = pick_u32_alias({"dspark_markov_rank"}, 256U);
    out.n_routed_experts = pick_u32_alias({"dspark_n_routed_experts"}, 128U);
    out.n_activated_experts =
        pick_u32_alias({"dspark_num_experts_per_tok", "dspark_n_activated_experts"}, 3U);

    if (const auto v = dc.find("dspark_target_layer_ids"); v.valid() && !v.is_null()) {
        out.target_layer_ids = req_u32_array(dc, "dspark_target_layer_ids", kD, false);
    } else if (const auto alt = tc.find("dspark_target_layer_ids"); alt.valid() && !alt.is_null()) {
        out.target_layer_ids =
            req_u32_array(tc, "dspark_target_layer_ids", "deepseek_v41.text", false);
    } else {
        throw ArtifactError("deepseek_v41.dspark: missing dspark_target_layer_ids");
    }

    if (out.block_size < 2U) {
        throw ArtifactError("deepseek_v41.dspark: dspark_block_size must be >= 2");
    }
    if (static_cast<std::uint32_t>(out.noise_token_id) >= text.vocab_size) {
        throw ArtifactError("deepseek_v41.dspark: dspark_noise_token_id out of vocab range");
    }
    if (out.n_activated_experts > out.n_routed_experts) {
        throw ArtifactError(
            "deepseek_v41.dspark: dspark_n_activated_experts exceeds dspark_n_routed_experts");
    }
    if (out.target_layer_ids.empty()) {
        throw ArtifactError("deepseek_v41.dspark: dspark_target_layer_ids cannot be empty");
    }
    for (std::size_t i = 0U; i < out.target_layer_ids.size(); ++i) {
        const std::uint32_t lid = out.target_layer_ids[i];
        if (lid >= text.num_hidden_layers ||
            (i > 0U && lid <= out.target_layer_ids[i - 1U])) {
            throw ArtifactError(
                "deepseek_v41.dspark: dspark_target_layer_ids must be strictly increasing in [0, L)");
        }
    }
    return out;
}

VisionConfig parse_vision_config(json::Val vc, std::uint32_t text_hidden) {
    constexpr std::string_view kV = "deepseek_v41.vision";
    VisionConfig out{};
    out.num_hidden_layers   = req_u32(vc, "num_hidden_layers", kV);
    out.hidden_size         = req_u32(vc, "hidden_size", kV);
    out.num_attention_heads = req_u32(vc, "num_attention_heads", kV);
    out.intermediate_size   = req_u32(vc, "intermediate_size", kV);
    out.patch_size          = req_u32(vc, "patch_size", kV);
    out.downsample_ratio    = req_u32(vc, "downsample_ratio", kV);
    out.rope_theta          = opt_pos_f32(vc, "rope_theta", 10000.0F, kV);
    if (const auto v = vc.find("norm_eps"); v.valid() && !v.is_null()) {
        out.norm_epsilon = req_pos_f32(vc, "norm_eps", kV);
    } else if (const auto alt = vc.find("rms_norm_eps"); alt.valid() && !alt.is_null()) {
        out.norm_epsilon = req_pos_f32(vc, "rms_norm_eps", kV);
    } else {
        out.norm_epsilon = 1e-6F;
    }
    out.output_hidden = text_hidden;

    if ((out.hidden_size % out.num_attention_heads) != 0U || (out.head_dim() % 4U) != 0U) {
        throw ArtifactError(
            "deepseek_v41.vision: num_attention_heads must divide hidden_size and head_dim % 4 == 0");
    }
    if (out.downsample_ratio != 3U) {
        throw ArtifactError("deepseek_v41.vision: aligner requires downsample_ratio == 3");
    }
    return out;
}

std::vector<std::byte> read_text_resource(const artifact::Reader& reader, std::string_view role) {
    const auto& tcomp = reader.directory().component("text");
    const auto it     = tcomp.resources.find(role);
    if (it == tcomp.resources.end()) {
        throw ArtifactError("deepseek_v41: missing required text resource \"" + std::string(role) +
                            "\"");
    }
    return reader.read_object(it->second);
}

} // namespace

model::ArtifactMatcher deepseek_v41_artifact_matcher() noexcept {
    static constexpr std::string_view kTypes[]         = {"deepseek_v41_text", "deepseek_v41"};
    static constexpr std::string_view kArchitectures[] = {"DeepseekV41ForCausalLM"};
    return {kTypes, kArchitectures};
}

bool is_deepseek_v41_artifact(const artifact::Reader& reader) noexcept {
    try {
        const auto& dir = reader.directory();
        const auto it   = dir.components.find("text");
        if (it == dir.components.end()) { return false; }
        return match_text_identity(it->second.config);
    } catch (...) {
        return false;
    }
}

DeepSeekV41Config parse_config(const artifact::Reader& reader) {
    if (!is_deepseek_v41_artifact(reader)) {
        throw ArtifactError("deepseek_v41: artifact is not a DeepSeek-V4.1 model");
    }
    const auto& dir = reader.directory();
    DeepSeekV41Config out{};
    std::uint32_t draft_layers = 0U;
    out.text                   = parse_text_config(dir, draft_layers);
    out.dspark                 = parse_dspark_config(dir, out.text, draft_layers);

    if (dir.components.contains("vision")) {
        const json::Val vc   = companion_config(dir, "vision");
        out.vision           = parse_vision_config(vc, out.text.hidden_size);
        out.vision_processor = vision::parse_processor_config(vc, out.text.image_token_id);
        if (static_cast<std::uint32_t>(out.vision_processor.patch_size) != out.vision->patch_size ||
            static_cast<std::uint32_t>(out.vision_processor.downsample_ratio) !=
                out.vision->downsample_ratio) {
            throw ArtifactError("deepseek_v41.vision: processor geometry disagrees with vision config");
        }
    }

    const auto& tcomp = dir.component("text");
    if (const auto ev = tcomp.config.find("eos_token_id"); ev.valid() && !ev.is_null()) {
        append_eos_values(ev, out.text.vocab_size, "deepseek_v41.text.eos_token_id",
                          out.eos_token_ids);
    }
    if (const auto rit = tcomp.resources.find("generation_config.json");
        rit != tcomp.resources.end()) {
        const auto bytes = reader.read_object(rit->second);
        const std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        const auto doc = artifact::parse_json(sv, "generation_config.json");
        if (const auto ev = doc.root().find("eos_token_id"); ev.valid() && !ev.is_null()) {
            append_eos_values(ev, out.text.vocab_size, "generation_config.json.eos_token_id",
                              out.eos_token_ids);
        }
    }
    return out;
}

BakedEngramResources load_engram_resources(const artifact::Reader& reader,
                                           const DeepSeekV41Config& cfg) {
    if (!cfg.text.engram.present) { return {}; }
    const auto& eng             = cfg.text.engram;
    const std::size_t n_layers  = eng.layer_ids.size();
    const std::size_t n_cols    = eng.num_hash_cols();
    const std::size_t max_ng    = eng.max_ngram_size;

    const auto map_bytes  = read_text_resource(reader, "compressed_token_map");
    const auto mult_bytes = read_text_resource(reader, "engram_multipliers");
    const auto prm_bytes  = read_text_resource(reader, "engram_primes");

    if (map_bytes.size() != static_cast<std::size_t>(cfg.text.vocab_size) * sizeof(std::int32_t)) {
        throw ArtifactError("deepseek_v41: compressed_token_map byte size mismatch");
    }
    if (mult_bytes.size() != n_layers * max_ng * sizeof(std::int64_t)) {
        throw ArtifactError("deepseek_v41: engram_multipliers byte size mismatch");
    }
    if (prm_bytes.size() != n_layers * n_cols * sizeof(std::int64_t)) {
        throw ArtifactError("deepseek_v41: engram_primes byte size mismatch");
    }

    BakedEngramResources out{};
    out.compressed_token_map.resize(cfg.text.vocab_size);
    out.multipliers.resize(n_layers * max_ng);
    out.primes.resize(n_layers * n_cols);
    std::memcpy(out.compressed_token_map.data(), map_bytes.data(), map_bytes.size());
    std::memcpy(out.multipliers.data(), mult_bytes.data(), mult_bytes.size());
    std::memcpy(out.primes.data(), prm_bytes.data(), prm_bytes.size());
    return out;
}

std::vector<model::StageLayerRange>
plan_deepseek_v41_stage_layers(const DeepSeekV41Config& cfg, std::uint32_t pp_size) {
    const std::uint32_t L = cfg.text.num_hidden_layers;
    if (pp_size == 0U || pp_size > L) {
        throw std::invalid_argument("deepseek_v41: pp_size must be in [1, num_hidden_layers]");
    }
    if (pp_size == 1U) { return {{0U, L}}; }
    // For PP2, align the pipeline boundary exactly on the CED Encoder/Decoder split (L=20)
    // so Stage 0 owns Encoder [0, decoder_start_layer) and Stage 1 owns Decoder [decoder_start_layer, L).
    if (pp_size == 2U && cfg.text.csa2.decoder_start_layer > 0U &&
        cfg.text.csa2.decoder_start_layer < L) {
        return {{0U, cfg.text.csa2.decoder_start_layer}, {cfg.text.csa2.decoder_start_layer, L}};
    }
    std::vector<double> costs(L, 1.0);
    return model::plan_balanced_stage_layers(costs, /*embed_cost=*/0.0, /*head_cost=*/0.15, pp_size);
}

void normalize_deepseek_v41_parallel_config(const std::string& artifact_path,
                                            model::ParallelConfig& parallel) {
    if (artifact_path.empty()) { return; }
    if (parallel.pp_size <= 1U && parallel.stage_layers.empty()) { return; }

    artifact::Reader reader(artifact_path);
    const auto cfg        = parse_config(reader);
    const std::uint32_t L = cfg.text.num_hidden_layers;
    if (!parallel.stage_layers.empty()) {
        model::validate_stage_layers(parallel.stage_layers, parallel.pp_size, L);
        return;
    }
    parallel.stage_layers = plan_deepseek_v41_stage_layers(cfg, parallel.pp_size);
}

} // namespace ninfer::models::deepseek_v41
