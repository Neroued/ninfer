#include "qwen4/config.h"

#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::qwen4 {
namespace {

using artifact::ArtifactError;

std::uint32_t req_u32(json::Val obj, std::string_view key, std::string_view label,
                      bool positive = true) {
    const auto v = artifact::require_u64(obj.at(key), std::string(label) + "." + std::string(key),
                                         positive);
    if (v > std::numeric_limits<std::uint32_t>::max()) {
        throw ArtifactError(std::string(label) + "." + std::string(key) + ": exceeds uint32");
    }
    return static_cast<std::uint32_t>(v);
}

float req_pos_f32(json::Val obj, std::string_view key, std::string_view label) {
    const auto v = obj.at(key);
    if (!v.is_number()) {
        throw ArtifactError(std::string(label) + "." + std::string(key) + ": expected number");
    }
    const float f = static_cast<float>(v.as_f64());
    if (!(f > 0.0F) || !std::isfinite(f)) {
        throw ArtifactError(std::string(label) + "." + std::string(key) +
                            ": expected positive finite number");
    }
    return f;
}

void expect_string(json::Val obj, std::string_view key, std::string_view expected,
                   std::string_view label) {
    const auto v = obj.at(key);
    if (!v.is_string() || v.as_string() != expected) {
        throw ArtifactError(std::string(label) + "." + std::string(key) + ": expected \"" +
                            std::string(expected) + "\"");
    }
}

void expect_bool(json::Val obj, std::string_view key, bool expected, std::string_view label) {
    const auto v = obj.at(key);
    if (!v.is_bool() || v.as_bool() != expected) {
        throw ArtifactError(std::string(label) + "." + std::string(key) + ": unsupported boolean");
    }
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

bool is_qwen4_model_type(std::string_view s) noexcept {
    return s == "qwen4_text" || s == "qwen4" || s == "qwen4_moe_text" || s == "qwen4_moe" ||
           s == "qwen4_exp_text" || s == "qwen4_exp";
}

bool is_qwen4_arch_name(std::string_view s) noexcept {
    return s == "Qwen4ForCausalLM" || s == "Qwen4ForConditionalGeneration" ||
           s == "Qwen4MoeForCausalLM" || s == "Qwen4MoeForConditionalGeneration" ||
           s == "Qwen4ExpForCausalLM" || s == "Qwen4ExpForConditionalGeneration";
}

} // namespace

bool is_qwen4_artifact(const artifact::Reader& reader) noexcept {
    try {
        const auto& dir = reader.directory();
        auto it         = dir.components.find("text");
        if (it == dir.components.end()) { return false; }
        const auto cfg = it->second.config;
        if (auto mt = cfg.find("model_type"); mt.valid() && mt.is_string()) {
            if (is_qwen4_model_type(mt.as_string())) { return true; }
        }
        if (auto archs = cfg.find("architectures"); archs.valid() && archs.is_array()) {
            for (const auto a : archs.array()) {
                if (a.is_string() && is_qwen4_arch_name(a.as_string())) { return true; }
            }
        }
    } catch (...) {
    }
    return false;
}

Qwen4Config parse_config(const artifact::Reader& reader) {
    if (!is_qwen4_artifact(reader)) {
        throw ArtifactError("qwen4: artifact is not a Qwen4 / Qwen4Moe / Qwen4Exp model");
    }

    const auto& dir   = reader.directory();
    const auto& tcomp = dir.component("text");
    const json::Val tc = tcomp.config;

    Qwen4Config out{};
    auto& t = out.text;
    if (auto mt = tc.find("model_type"); mt.valid() && mt.is_string()) {
        t.model_type = std::string(mt.as_string());
    }
    if (auto archs = tc.find("architectures"); archs.valid() && archs.is_array() && !archs.empty()) {
        t.architecture = std::string(archs.at(0).as_string());
    }

    const bool is_dense = (t.model_type == "qwen4_text" || t.model_type == "qwen4" ||
                           t.architecture == "Qwen4ForCausalLM" ||
                           t.architecture == "Qwen4ForConditionalGeneration");
    t.is_moe            = !is_dense;
    t.is_exp_family     = (t.model_type == "qwen4_exp_text" || t.model_type == "qwen4_exp" ||
                           t.architecture == "Qwen4ExpForCausalLM" ||
                           t.architecture == "Qwen4ExpForConditionalGeneration");

    expect_string(tc, "hidden_act", "silu", "qwen4.text");
    expect_bool(tc, "tie_word_embeddings", false, "qwen4.text");
    expect_bool(tc, "attention_bias", false, "qwen4.text");
    expect_string(tc, "mamba_ssm_dtype", "float32", "qwen4.text");

    t.hidden_size             = req_u32(tc, "hidden_size", "qwen4.text");
    t.vocab_size              = req_u32(tc, "vocab_size", "qwen4.text");
    t.num_hidden_layers       = req_u32(tc, "num_hidden_layers", "qwen4.text");
    t.max_position_embeddings = req_u32(tc, "max_position_embeddings", "qwen4.text");
    t.rms_norm_eps            = req_pos_f32(tc, "rms_norm_eps", "qwen4.text");
    t.tie_word_embeddings     = false;

    t.hc.streams = req_u32(tc, "hc_count", "qwen4.text");
    t.hc.lowrank = req_u32(tc, "hc_lowrank", "qwen4.text");
    if (t.hc.streams != 4U) {
        throw ArtifactError("qwen4.text: only hc_count == 4 is supported");
    }

    t.gdn.key_heads   = req_u32(tc, "linear_num_key_heads", "qwen4.text");
    t.gdn.value_heads = req_u32(tc, "linear_num_value_heads", "qwen4.text");
    t.gdn.key_dim     = req_u32(tc, "linear_key_head_dim", "qwen4.text");
    t.gdn.value_dim   = req_u32(tc, "linear_value_head_dim", "qwen4.text");
    t.gdn.conv_width  = req_u32(tc, "linear_conv_kernel_dim", "qwen4.text");
    if (t.gdn.value_heads % t.gdn.key_heads != 0U) {
        throw ArtifactError("qwen4.text: linear_num_value_heads must be divisible by key heads");
    }

    const auto gate_v = [&]() -> json::Val {
        if (auto og = tc.find("output_gate_type"); og.valid() && !og.is_null()) { return og; }
        return tc.at("hidden_act");
    }();
    if (!gate_v.is_string()) {
        throw ArtifactError("qwen4.text: output_gate_type must be a string");
    }
    if (gate_v.as_string() == "sigmoid") {
        t.gdn.output_gate_kind = ops::NormGateKind::Sigmoid;
    } else if (gate_v.as_string() == "silu") {
        t.gdn.output_gate_kind = ops::NormGateKind::SiLU;
    } else {
        throw ArtifactError("qwen4.text: unsupported output_gate_type: " +
                            std::string(gate_v.as_string()));
    }

    // QSA geometry & M-RoPE
    const auto rope        = tc.at("rope_parameters");
    expect_string(rope, "rope_type", "default", "qwen4.rope");
    const auto compression = req_u32(tc, "indexer_compress_ratio", "qwen4.text");
    const auto budget      = req_u32(tc, "indexer_budget", "qwen4.text");
    if (budget % compression != 0U) {
        throw ArtifactError("qwen4.text: indexer_budget must be divisible by indexer_compress_ratio");
    }
    t.qsa.query_heads    = req_u32(tc, "num_attention_heads", "qwen4.text");
    t.qsa.kv_heads       = req_u32(tc, "num_key_value_heads", "qwen4.text");
    t.qsa.head_dim       = req_u32(tc, "head_dim", "qwen4.text");
    t.qsa.index_heads    = req_u32(tc, "indexer_n_heads", "qwen4.text");
    t.qsa.index_kv_heads = req_u32(tc, "indexer_kv_heads", "qwen4.text");
    t.qsa.index_dim      = req_u32(tc, "indexer_head_dim", "qwen4.text");
    t.qsa.compression    = compression;
    t.qsa.block_budget   = budget / compression;
    t.qsa.rope_theta     = req_pos_f32(rope, "rope_theta", "qwen4.rope");
    if (t.qsa.query_heads % t.qsa.kv_heads != 0U ||
        t.qsa.index_heads % t.qsa.index_kv_heads != 0U) {
        throw ArtifactError("qwen4.text: QSA query/index heads must be divisible by KV heads");
    }

    t.qsa.partial_rotary_factor = req_pos_f32(rope, "partial_rotary_factor", "qwen4.rope");
    if (t.qsa.partial_rotary_factor > 1.0F) {
        throw ArtifactError("qwen4.rope: partial_rotary_factor exceeds 1.0");
    }
    t.qsa.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(t.qsa.head_dim) * static_cast<double>(t.qsa.partial_rotary_factor));
    if (t.qsa.rotary_dim == 0U || (t.qsa.rotary_dim & 1U) != 0U ||
        t.qsa.rotary_dim > t.qsa.index_dim) {
        throw ArtifactError("qwen4.rope: rotary_dim must be even and <= index_dim");
    }
    const auto mi = rope.at("mrope_interleaved");
    if (!mi.is_bool()) { throw ArtifactError("qwen4.rope: mrope_interleaved must be boolean"); }
    t.qsa.rope_interleaved = mi.as_bool();
    const auto ms          = rope.at("mrope_section");
    if (!ms.is_array() || ms.size() != 3U) {
        throw ArtifactError("qwen4.rope: mrope_section requires 3 entries");
    }
    std::uint64_t sec_sum = 0;
    for (std::size_t i = 0; i < 3U; ++i) {
        const auto s = artifact::require_u64(ms.at(i), "qwen4.rope.mrope_section", false);
        if (s > std::numeric_limits<std::uint32_t>::max()) {
            throw ArtifactError("qwen4.rope: mrope_section exceeds uint32");
        }
        t.qsa.rope_sections[i] = static_cast<std::uint32_t>(s);
        sec_sum += s;
    }
    if (sec_sum != t.qsa.rotary_dim / 2U) {
        throw ArtifactError("qwen4.rope: sum(mrope_section) != rotary_dim / 2");
    }

    // FFN geometry
    if (t.is_moe) {
        expect_bool(tc, "norm_topk_prob", true, "qwen4.text");
        t.num_experts                     = req_u32(tc, "num_experts", "qwen4.text");
        t.num_experts_per_tok             = req_u32(tc, "num_experts_per_tok", "qwen4.text");
        t.moe_intermediate_size           = req_u32(tc, "moe_intermediate_size", "qwen4.text");
        t.shared_expert_intermediate_size = req_u32(tc, "shared_expert_intermediate_size", "qwen4.text");
        if (t.num_experts_per_tok > t.num_experts) {
            throw ArtifactError("qwen4.text: num_experts_per_tok exceeds num_experts");
        }
    } else {
        t.intermediate_size = req_u32(tc, "intermediate_size", "qwen4.text");
    }

    // Layer types
    const auto lt = tc.at("layer_types");
    if (!lt.is_array() || lt.size() != t.num_hidden_layers) {
        throw ArtifactError("qwen4.text: layer_types length must equal num_hidden_layers");
    }
    t.layer_types.reserve(t.num_hidden_layers);
    t.gdn_layer_index.assign(t.num_hidden_layers, UINT32_MAX);
    t.qsa_layer_index.assign(t.num_hidden_layers, UINT32_MAX);
    for (std::uint32_t l = 0; l < t.num_hidden_layers; ++l) {
        const auto s = lt.at(l).as_string();
        if (s == "linear_attention") {
            t.layer_types.push_back(MixerKind::Gdn);
            t.gdn_layer_index[l] = t.num_gdn_layers++;
        } else if (s == "indexed_attention" || s == "full_attention") {
            t.layer_types.push_back(MixerKind::Qsa);
            t.qsa_layer_index[l] = t.num_qsa_layers++;
        } else {
            throw ArtifactError("qwen4.text: unknown layer_type: " + std::string(s));
        }
    }

    // EOS & optional PLE geometry
    bool has_ple_pos = false;
    std::uint32_t ple_layer_idx = 0;
    if (auto pv = tc.find("ple_layer_ids"); pv.valid() && !pv.is_null()) {
        if (!pv.is_array()) { throw ArtifactError("qwen4.text: ple_layer_ids must be an array"); }
        if (pv.size() > 1U) {
            throw ArtifactError("qwen4.text: at most one PLE layer is supported");
        }
        if (pv.size() == 1U) {
            const auto lid = artifact::require_u64(pv.at(0), "qwen4.text.ple_layer_ids", false);
            if (lid >= t.num_hidden_layers) {
                throw ArtifactError("qwen4.text: ple_layer_ids out of layer range");
            }
            ple_layer_idx = static_cast<std::uint32_t>(lid);
            has_ple_pos   = true;
        }
    }

    bool has_config_eos = false;
    if (auto ev = tc.find("eos_token_id"); ev.valid() && !ev.is_null()) {
        if (ev.is_array()) {
            if (!ev.empty()) {
                const auto eos = artifact::require_u64(ev.at(0), "qwen4.text.eos_token_id", false);
                if (eos >= t.vocab_size || eos > std::numeric_limits<std::int32_t>::max()) {
                    throw ArtifactError("qwen4.text: eos_token_id out of vocab range");
                }
                t.eos          = static_cast<std::int32_t>(eos);
                has_config_eos = true;
            }
        } else {
            const auto eos = artifact::require_u64(ev, "qwen4.text.eos_token_id", false);
            if (eos >= t.vocab_size || eos > std::numeric_limits<std::int32_t>::max()) {
                throw ArtifactError("qwen4.text: eos_token_id out of vocab range");
            }
            t.eos          = static_cast<std::int32_t>(eos);
            has_config_eos = true;
        }
    }
    if (has_ple_pos) {
        if (!has_config_eos) { throw ArtifactError("qwen4.text: PLE requires eos_token_id"); }
        const auto shard = tc.at("ple_shard_shape");
        if (!shard.is_array() || shard.size() != 2U) {
            throw ArtifactError("qwen4.text: invalid ple_shard_shape");
        }
        PleConfig ple{};
        ple.layer           = ple_layer_idx;
        ple.shards          = req_u32(tc, "split_ngram_parts", "qwen4.text");
        ple.rows_per_shard  = static_cast<std::uint32_t>(
            artifact::require_u64(shard.at(0), "qwen4.text.ple_shard_shape[0]", true));
        ple.embedding       = req_u32(tc, "ple_embed_dim", "qwen4.text");
        ple.ngram_size      = req_u32(tc, "ngram_size", "qwen4.text");
        ple.heads_per_ngram = req_u32(tc, "heads_per_ngram", "qwen4.text");
        ple.row_width       = static_cast<std::uint32_t>(
            artifact::require_u64(shard.at(1), "qwen4.text.ple_shard_shape[1]", true));
        ple.conv_width      = req_u32(tc, "ple_conv_kernel_size", "qwen4.text");
        ple.dilation        = req_u32(tc, "ple_conv_dilation", "qwen4.text");
        if (ple.ngram_size < 2U || (ple.embedding % ple.row_width) != 0U ||
            static_cast<std::uint64_t>(ple.ngram_size - 1U) * ple.heads_per_ngram !=
                ple.embedding / ple.row_width) {
            throw ArtifactError("qwen4.text: PLE head geometry inconsistent with ple_embed_dim");
        }
        t.ple = ple;
    }

    // Proposal head (Qwen4 requires explicit v3 text.proposal descriptor; full-vocab only)
    if (tcomp.proposal.has_value()) {
        if (tcomp.proposal->indexed) {
            throw ArtifactError("qwen4.text: indexed proposal head is unsupported (requires full-vocab)");
        }
        if (!dir.bindings.contains("proposal/head")) {
            throw ArtifactError("qwen4.text: proposal descriptor declared but proposal/head binding is missing");
        }
        t.has_proposal_head = true;
        t.proposal_indexed  = false;
    }

    // Optional Vision component
    if (dir.components.contains("vision")) {
        out.vision              = qwen::vision::parse_vision_config(reader, t.hidden_size);
        out.vision_preprocessor = qwen::vision::parse_vision_preprocessor_options(reader);
    }

    // Optional MTP component
    if (dir.components.contains("mtp")) {
        const auto& mcomp = dir.component("mtp");
        if (mcomp.target.has_value() && *mcomp.target != "text") {
            throw ArtifactError("qwen4.mtp: component target must be text");
        }
        const json::Val mc = mcomp.config;
        std::uint32_t mtp_layers = 0;
        for (const char* k : {"num_mtp_layers", "mtp_num_hidden_layers", "num_hidden_layers"}) {
            if (auto v = mc.find(k); v.valid() && !v.is_null()) {
                mtp_layers = static_cast<std::uint32_t>(
                    artifact::require_u64(v, std::string("qwen4.mtp.") + k, true));
                break;
            }
        }
        if (mtp_layers != 1U) {
            throw ArtifactError("qwen4.mtp: requires exactly 1 MTP layer");
        }
        if (auto hyb = mc.find("hybrid"); hyb.valid() && !hyb.is_null()) {
            expect_bool(mc, "hybrid", true, "qwen4.mtp");
        }
        auto check_mtp_layer_types = [&](std::string_view key) {
            if (auto lt_v = mc.find(key); lt_v.valid() && !lt_v.is_null()) {
                if (!lt_v.is_array() || lt_v.size() != 1U || !lt_v.at(0).is_string()) {
                    throw ArtifactError("qwen4.mtp: " + std::string(key) + " must be a 1-element string array");
                }
                const auto kind = lt_v.at(0).as_string();
                if (kind != "indexed_attention" && kind != "full_attention") {
                    throw ArtifactError("qwen4.mtp: requires an indexed_attention/full_attention layer, got " +
                                        std::string(kind));
                }
            }
        };
        check_mtp_layer_types("mtp_layer_types");
        check_mtp_layer_types("layer_types");
        if (auto src_l = mc.find("mtp_use_hidden_state_from_layer");
            src_l.valid() && !src_l.is_null()) {
            throw ArtifactError(
                "qwen4.mtp: mtp_use_hidden_state_from_layer must be null (final pre-collapse residual)");
        }
        if (auto rt = mc.find("rope_theta"); rt.valid() && !rt.is_null()) {
            if (req_pos_f32(mc, "rope_theta", "qwen4.mtp") != t.qsa.rope_theta) {
                throw ArtifactError("qwen4.mtp: rope_theta differs from main QSA");
            }
        }
        out.mtp.present = true;
        out.mtp.is_moe  = t.is_moe;
    }

    // Optional DFlash2 component (causal, SWA-only, target_layer_ids + 1 < num_hidden_layers)
    out.dflash = common::dflash::parse_dflash_config(reader, t.num_hidden_layers, t.vocab_size);
    if (out.dflash.present) {
        if (!out.dflash.is_v2 || out.dflash.num_full_layers() > 0U ||
            out.dflash.sliding_window == 0U) {
            throw ArtifactError("qwen4.dflash2: requires DFlash2 with sliding-window layers only");
        }
        if (!out.dflash.is_causal || t.hidden_size % out.dflash.conv_group_size != 0U) {
            throw ArtifactError("qwen4.dflash2: requires causal attention and a convolution group "
                                "dividing hidden size");
        }
        for (const std::uint32_t lid : out.dflash.target_layer_ids) {
            if (lid + 1U >= t.num_hidden_layers) {
                throw ArtifactError(
                    "qwen4.dflash2: target_layer_ids requires a following attention_hc boundary");
            }
        }
    }

    // EOS tokens for generation termination
    out.eos_token_ids = parse_eos_from_generation_config(reader);
    if (out.eos_token_ids.empty()) {
        if (has_config_eos) {
            out.eos_token_ids.push_back(t.eos);
        } else {
            out.eos_token_ids = {248046, 248044};
        }
    }
    return out;
}

} // namespace ninfer::models::qwen4
