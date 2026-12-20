#include "glm5next/config.h"

#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::glm5next {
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
        throw ArtifactError(std::string(label) + "." + std::string(key) +
                            ": unsupported model semantics");
    }
}

void expect_u64(json::Val obj, std::string_view key, std::uint64_t expected,
                std::string_view label) {
    const auto v = artifact::require_u64(obj.at(key), std::string(label) + "." + std::string(key),
                                         false);
    if (v != expected) {
        throw ArtifactError(std::string(label) + "." + std::string(key) +
                            ": unsupported model semantics");
    }
}

void expect_single_string_array(json::Val obj, std::string_view key, std::string_view expected,
                                std::string_view label) {
    const auto v = obj.at(key);
    if (!v.is_array() || v.size() != 1U || !v.at(0).is_string() ||
        v.at(0).as_string() != expected) {
        throw ArtifactError(std::string(label) + "." + std::string(key) + ": expected [\"" +
                            std::string(expected) + "\"]");
    }
}

const json::Val& companion_config(const artifact::Directory& dir, std::string_view name) {
    const auto& comp = dir.component(name);
    if (!comp.target.has_value() || *comp.target != "text") {
        throw ArtifactError("glm5next." + std::string(name) + ": component target must be text");
    }
    return comp.config;
}

void append_eos_values(json::Val val, std::uint32_t vocab_size, std::string_view label,
                       std::vector<TokenId>& out) {
    auto push_one = [&](json::Val item) {
        const auto id = artifact::require_u64(item, label, false);
        if (id >= vocab_size || id > static_cast<std::uint64_t>(std::numeric_limits<TokenId>::max())) {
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

TextConfig parse_text_config(const artifact::Directory& dir) {
    const auto& tcomp  = dir.component("text");
    const json::Val tc = tcomp.config;
    constexpr std::string_view kL = "glm5next.text";

    // 14 invariant semantic checks matching GLM5Next ground truth.
    expect_single_string_array(tc, "architectures", "Glm5NextForCausalLM", kL);
    expect_string(tc, "model_type", "glm5next_text", kL);
    expect_string(tc, "hidden_act", "silu", kL);
    expect_bool(tc, "tie_word_embeddings", false, kL);
    expect_bool(tc, "attention_bias", false, kL);
    expect_bool(tc, "mhc", true, kL);
    expect_bool(tc, "mla_use_nope", true, kL);
    expect_u64(tc, "qk_rope_head_dim", 0U, kL);
    expect_string(tc, "scoring_func", "sigmoid", kL);
    expect_string(tc, "topk_method", "noaux_tc", kL);
    expect_string(tc, "moe_router_dtype", "float32", kL);
    expect_bool(tc, "norm_topk_prob", true, kL);
    expect_bool(tc, "index_kpool_compress", true, kL);
    expect_bool(tc, "index_kpool_always_select_tail", true, kL);

    TextConfig out{};
    out.hidden_size             = req_u32(tc, "hidden_size", kL);
    out.vocab_size              = req_u32(tc, "vocab_size", kL);
    out.max_position_embeddings = req_u32(tc, "max_position_embeddings", kL);
    out.dense_intermediate      = req_u32(tc, "intermediate_size", kL);
    out.norm_epsilon            = req_pos_f32(tc, "rms_norm_eps", kL);
    out.swiglu_limit            = req_pos_f32(tc, "swiglu_limit", kL);

    out.mhc.streams             = req_u32(tc, "hc_mult", kL);
    out.mhc.sinkhorn_iterations = req_u32(tc, "hc_sinkhorn_iters", kL);
    out.mhc.epsilon             = req_pos_f32(tc, "hc_eps", kL);
    if (out.mhc.streams < 2U) {
        throw ArtifactError("glm5next.text: hc_mult must be >= 2");
    }

    out.kda.heads            = req_u32(tc, "linear_num_heads", kL);
    out.kda.head_dim         = req_u32(tc, "linear_head_dim", kL);
    out.kda.conv_width       = req_u32(tc, "linear_conv_kernel_dim", kL);
    out.kda.gate_lowrank     = req_u32(tc, "linear_gate_lowrank", kL);
    out.kda.gate_lower_bound = req_f32(tc, "linear_lower_bound", kL);
    if (!(out.kda.gate_lower_bound < 0.0F)) {
        throw ArtifactError("glm5next.text: linear_lower_bound must be negative");
    }

    const std::uint32_t pool_size = req_u32(tc, "index_kpool", kL);
    const std::uint32_t budget    = req_u32(tc, "index_topk", kL);
    if ((budget % pool_size) != 0U) {
        throw ArtifactError("glm5next.text: index_topk must be divisible by index_kpool");
    }
    const auto share_v = tc.at("index_share_for_mtp_iteration");
    if (!share_v.is_bool()) {
        throw ArtifactError("glm5next.text: index_share_for_mtp_iteration must be boolean");
    }
    out.mla.heads               = req_u32(tc, "num_attention_heads", kL);
    out.mla.query_dim           = req_u32(tc, "qk_head_dim", kL);
    out.mla.value_dim           = req_u32(tc, "v_head_dim", kL);
    out.mla.query_lowrank       = req_u32(tc, "q_lora_rank", kL);
    out.mla.latent_dim          = req_u32(tc, "kv_lora_rank", kL);
    out.mla.index_heads         = req_u32(tc, "index_n_heads", kL);
    out.mla.index_dim           = req_u32(tc, "index_head_dim", kL);
    out.mla.pool_size           = pool_size;
    out.mla.pool_budget         = budget / pool_size;
    out.mla.share_mtp_selection = share_v.as_bool();

    if (req_u32(tc, "qk_nope_head_dim", kL) != out.mla.query_dim ||
        req_u32(tc, "num_key_value_heads", kL) != out.mla.heads) {
        throw ArtifactError(
            "glm5next.text: MLA qk_nope_head_dim/num_key_value_heads disagree with no-RoPE factorization");
    }

    out.moe.experts               = req_u32(tc, "n_routed_experts", kL);
    out.moe.top_k                 = req_u32(tc, "num_experts_per_tok", kL);
    out.moe.intermediate          = req_u32(tc, "moe_intermediate_size", kL);
    out.moe.shared_experts        = req_u32(tc, "n_shared_experts", kL);
    out.moe.groups                = req_u32(tc, "n_group", kL);
    out.moe.selected_groups       = req_u32(tc, "topk_group", kL);
    out.moe.routed_scaling_factor = req_pos_f32(tc, "routed_scaling_factor", kL);
    if ((out.moe.experts % out.moe.groups) != 0U ||
        out.moe.selected_groups > out.moe.groups ||
        out.moe.top_k > std::uint64_t{out.moe.experts / out.moe.groups} * out.moe.selected_groups) {
        throw ArtifactError("glm5next.text: routed expert and group counts are inconsistent");
    }

    const std::uint32_t num_layers = req_u32(tc, "num_hidden_layers", kL);
    const auto mixers              = tc.at("layer_types");
    const auto ffns                = tc.at("mlp_layer_types");
    const auto indexers            = tc.at("indexer_types");
    if (!mixers.is_array() || mixers.size() != num_layers ||
        !ffns.is_array() || ffns.size() != num_layers ||
        !indexers.is_array() || indexers.size() != num_layers) {
        throw ArtifactError(
            "glm5next.text: layer_types/mlp_layer_types/indexer_types must cover every layer");
    }
    out.layers.reserve(num_layers);
    for (std::uint32_t l = 0; l < num_layers; ++l) {
        LayerConfig lc{};
        const auto mv = mixers.at(l);
        if (!mv.is_string()) {
            throw ArtifactError("glm5next.text: layer_types entry must be string");
        }
        const auto ms = mv.as_string();
        if (ms == "linear_attention") {
            lc.mixer           = MixerKind::Kda;
            lc.mixer_state_idx = out.kda_layers++;
        } else if (ms == "deepseek_sparse_attention") {
            lc.mixer           = MixerKind::Mla;
            lc.mixer_state_idx = out.mla_layers++;
        } else {
            throw ArtifactError("glm5next.text: unknown layer_types entry: " + std::string(ms));
        }

        const auto iv = indexers.at(l);
        if (!iv.is_string() || iv.as_string() != "full") {
            throw ArtifactError("glm5next.text: indexer_types requires \"full\" for every layer");
        }

        const auto fv = ffns.at(l);
        if (!fv.is_string()) {
            throw ArtifactError("glm5next.text: mlp_layer_types entry must be string");
        }
        const auto fs = fv.as_string();
        if (fs == "dense") {
            lc.ffn           = FfnKind::Dense;
            lc.moe_layer_idx = UINT32_MAX;
        } else if (fs == "sparse") {
            lc.ffn           = FfnKind::Moe;
            lc.moe_layer_idx = out.moe_layers++;
        } else {
            throw ArtifactError("glm5next.text: unknown mlp_layer_types entry: " + std::string(fs));
        }
        out.layers.push_back(lc);
    }

    if (tcomp.proposal.has_value()) {
        if (tcomp.proposal->indexed) {
            throw ArtifactError(
                "glm5next.text: indexed proposal head is unsupported (requires full-vocab)");
        }
        if (!dir.bindings.contains("proposal/head")) {
            throw ArtifactError(
                "glm5next.text: proposal descriptor declared but proposal/head binding is missing");
        }
        out.has_proposal_head = true;
    }

    return out;
}

VisionConfig parse_vision_config(const json::Val vc, std::uint32_t text_hidden) {
    constexpr std::string_view kL = "glm5next.vision";
    expect_string(vc, "model_type", "glm5next_vision", kL);
    expect_string(vc, "hidden_act", "silu", kL);
    expect_bool(vc, "attention_bias", true, kL);

    VisionConfig out{};
    out.depth               = req_u32(vc, "depth", kL);
    out.hidden              = req_u32(vc, "hidden_size", kL);
    out.heads               = req_u32(vc, "num_heads", kL);
    out.intermediate        = req_u32(vc, "intermediate_size", kL);
    out.channels            = req_u32(vc, "in_channels", kL);
    out.patch_size          = req_u32(vc, "patch_size", kL);
    out.temporal_patch_size = req_u32(vc, "temporal_patch_size", kL);
    out.merge_size          = req_u32(vc, "spatial_merge_size", kL);
    out.output_hidden       = req_u32(vc, "out_hidden_size", kL);
    out.merger_intermediate = req_u32(vc, "projection_intermediate_size", kL);
    out.norm_epsilon        = req_pos_f32(vc, "rms_norm_eps", kL);
    out.swiglu_limit        = req_pos_f32(vc, "swiglu_limit", kL);

    if ((out.hidden % out.heads) != 0U || (out.head_dim() % 4U) != 0U) {
        throw ArtifactError(
            "glm5next.vision: head dimensions must divide hidden_size and be divisible by 4");
    }
    if (out.output_hidden != text_hidden) {
        throw ArtifactError("glm5next.vision: out_hidden_size differs from text.hidden_size");
    }
    return out;
}

} // namespace

std::uint64_t VisionConfig::patch_width() const {
    const auto spatial = artifact::checked_mul(patch_size, patch_size, "Vision patch area");
    const auto temporal =
        artifact::checked_mul(spatial, temporal_patch_size, "Vision patch volume");
    return artifact::checked_mul(temporal, channels, "Vision patch features");
}

std::uint64_t VisionConfig::merge_width() const {
    return artifact::checked_mul(
        artifact::checked_mul(merge_size, merge_size, "Vision merge area"), hidden,
        "Vision merge features");
}

model::ArtifactMatcher glm5next_artifact_matcher() noexcept {
    static constexpr std::string_view types[]         = {"glm5next_text"};
    static constexpr std::string_view architectures[] = {"Glm5NextForCausalLM"};
    return {types, architectures};
}

bool is_glm5next_artifact(const artifact::Reader& reader) noexcept {
    try {
        const auto& dir = reader.directory();
        const auto it   = dir.components.find("text");
        if (it == dir.components.end()) { return false; }
        const json::Val tc = it->second.config;
        const auto mt      = tc.find("model_type");
        const auto archs   = tc.find("architectures");
        return mt.is_string() && mt.as_string() == "glm5next_text" &&
               archs.is_array() && archs.size() == 1U && archs.at(0).is_string() &&
               archs.at(0).as_string() == "Glm5NextForCausalLM";
    } catch (...) {
        return false;
    }
}

Glm5NextConfig parse_config(const artifact::Reader& reader) {
    if (!is_glm5next_artifact(reader)) {
        throw ArtifactError("glm5next: artifact is not a GLM5Next model");
    }

    const auto& dir = reader.directory();
    Glm5NextConfig out{};
    out.text = parse_text_config(dir);

    // Optional MTP component
    if (dir.components.contains("mtp")) {
        const auto mc = companion_config(dir, "mtp");
        constexpr std::string_view kM = "glm5next.mtp";
        expect_single_string_array(mc, "architectures", "Glm5NextMTP", kM);
        expect_string(mc, "model_type", "glm5next_mtp", kM);
        expect_u64(mc, "num_hidden_layers", 1U, kM);
        expect_single_string_array(mc, "layer_types", "deepseek_sparse_attention", kM);
        expect_u64(dir.component("text").config, "num_nextn_predict_layers", 1U, "glm5next.text");
        out.mtp.present = true;
    }

    // Optional DFlash2 component
    out.dflash =
        common::dflash::parse_dflash_config(reader, out.text.num_hidden_layers(), out.text.vocab_size);
    if (out.dflash.present) {
        if (!out.dflash.is_v2) {
            throw ArtifactError("glm5next.dflash2: only DFlash2 (dflash2 component) is supported");
        }
        if (out.dflash.num_full_layers() > 0U || out.dflash.sliding_window == 0U) {
            throw ArtifactError("glm5next.dflash2: requires sliding-window layers only");
        }
        if ((out.text.hidden_size % out.dflash.conv_group_size) != 0U) {
            throw ArtifactError(
                "glm5next.dflash2: conv_group_size must divide text.hidden_size");
        }
        for (const std::uint32_t lid : out.dflash.target_layer_ids) {
            if (lid + 1U >= out.text.num_hidden_layers()) {
                throw ArtifactError(
                    "glm5next.dflash2: target_layer_ids requires a following mHC layer boundary");
            }
        }
    }

    // Optional Vision component + processor_config.json geometry consistency
    if (dir.components.contains("vision")) {
        const auto vc        = companion_config(dir, "vision");
        out.vision           = parse_vision_config(vc, out.text.hidden_size);
        out.vision_processor = vision::parse_glm_processor_config(reader);
        const auto& img      = out.vision_processor.image;
        if (img.patch_size != out.vision->patch_size ||
            img.temporal_patch_size != out.vision->temporal_patch_size ||
            img.merge_size != out.vision->merge_size ||
            static_cast<std::uint64_t>(img.features_per_patch()) != out.vision->patch_width()) {
            throw ArtifactError(
                "glm5next.vision: processor_config.json patch/merge geometry disagrees with vision config");
        }
    }

    // EOS token IDs from text config (and optional generation_config.json), deduplicated and bounds-checked.
    const auto& tcomp = dir.component("text");
    if (const auto ev = tcomp.config.find("eos_token_id"); ev.valid() && !ev.is_null()) {
        append_eos_values(ev, out.text.vocab_size, "glm5next.text.eos_token_id", out.eos_token_ids);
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

std::vector<model::StageLayerRange>
plan_glm5next_stage_layers(const artifact::Reader& reader, const Glm5NextConfig& cfg,
                           std::uint32_t pp_size) {
    const std::uint32_t L = cfg.text.num_hidden_layers();
    if (pp_size <= 1U) { return {{0U, L}}; }

    const auto& dir = reader.directory();
    std::vector<std::vector<std::uint32_t>> layer_obj_ids(L);
    std::vector<std::uint32_t> first_stage_obj_ids;
    std::vector<std::uint32_t> last_stage_obj_ids;

    constexpr std::string_view kLayerPrefix = "text/layers/";
    auto add_binding_objects = [](const artifact::Binding& b, std::vector<std::uint32_t>& dst) {
        for (const auto& part : b.parts) { dst.push_back(part.object.index); }
    };

    for (const auto& [name, binding] : dir.bindings) {
        if (name.starts_with(kLayerPrefix)) {
            const std::size_t slash = name.find('/', kLayerPrefix.size());
            if (slash != std::string::npos && slash > kLayerPrefix.size()) {
                std::uint32_t lid = 0U;
                bool ok           = true;
                for (std::size_t i = kLayerPrefix.size(); i < slash; ++i) {
                    const char ch = name[i];
                    if (ch < '0' || ch > '9') {
                        ok = false;
                        break;
                    }
                    lid = lid * 10U + static_cast<std::uint32_t>(ch - '0');
                }
                if (ok && lid < L) { add_binding_objects(binding, layer_obj_ids[lid]); }
            }
        } else if (name == "text/token_embedding" || name.starts_with("vision/")) {
            add_binding_objects(binding, first_stage_obj_ids);
        } else if (name == "text/output_head" || name == "text/final_norm" ||
                   name == "proposal/head" || name.starts_with("mtp/") ||
                   name.starts_with("dflash2/")) {
            add_binding_objects(binding, last_stage_obj_ids);
        }
    }

    const auto dedup_bytes = [&](std::vector<std::uint32_t>& ids) -> double {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        double total = 0.0;
        for (std::uint32_t idx : ids) {
            if (idx < dir.objects.size()) {
                total += static_cast<double>(artifact::object_bytes(dir.objects[idx]));
            }
        }
        return total;
    };

    std::vector<double> layer_costs(L, 0.0);
    for (std::uint32_t l = 0U; l < L; ++l) { layer_costs[l] = dedup_bytes(layer_obj_ids[l]); }
    const double first_overhead = dedup_bytes(first_stage_obj_ids);
    const double last_overhead  = dedup_bytes(last_stage_obj_ids);

    return model::plan_balanced_stage_layers(layer_costs, first_overhead, last_overhead, pp_size);
}

void normalize_glm5next_parallel_config(const std::string& artifact_path,
                                        model::ParallelConfig& parallel) {
    if (artifact_path.empty()) { return; }
    if (parallel.pp_size <= 1U && parallel.stage_layers.empty()) { return; }

    artifact::Reader reader(artifact_path);
    const auto cfg        = parse_config(reader);
    const std::uint32_t L = cfg.text.num_hidden_layers();
    if (!parallel.stage_layers.empty()) {
        model::validate_stage_layers(parallel.stage_layers, parallel.pp_size, L);
        return;
    }
    parallel.stage_layers = plan_glm5next_stage_layers(reader, cfg, parallel.pp_size);
}

} // namespace ninfer::models::glm5next
