#include "qwen3_5/weights.h"

#include "ninfer/artifact/binder.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5 {
namespace {

inline model::StageLayerRange resolve_stage_range(const model::ExecutionTopology& topo,
                                                  std::uint32_t pp_rank,
                                                  std::uint32_t num_layers) {
    if (pp_rank < topo.config.stage_layers.size()) { return topo.config.stage_layers[pp_rank]; }
    const std::uint32_t pp  = std::max<std::uint32_t>(1U, topo.config.pp_size);
    const std::uint32_t q   = num_layers / pp;
    const std::uint32_t rem = num_layers % pp;
    const std::uint32_t beg = pp_rank * q + std::min(pp_rank, rem);
    const std::uint32_t cnt = q + (pp_rank < rem ? 1U : 0U);
    return model::StageLayerRange{beg, beg + cnt};
}

struct UseMeta {
    ops::ActivationPolicy policy = ops::ActivationPolicy::A16Only;
    float input_scale            = 0.0F;
};

UseMeta resolve_use_meta(const artifact::Reader& reader, artifact::Binder& binder,
                         std::string_view param_name) {
    UseMeta out{};
    const auto& uses = reader.directory().uses;
    for (const auto& [key, use] : uses) {
        if (key.first != param_name) { continue; }
        if (use.activation_policy.has_value()) {
            switch (*use.activation_policy) {
            case artifact::ActivationPolicy::A16Only:
                out.policy = ops::ActivationPolicy::A16Only;
                break;
            case artifact::ActivationPolicy::AllowA8:
                out.policy = ops::ActivationPolicy::AllowA8;
                break;
            case artifact::ActivationPolicy::AllowA4:
                out.policy = ops::ActivationPolicy::AllowA4;
                break;
            }
        }
        for (const auto& [role, binding] : use.auxiliaries) {
            if (role == "activation_input_divisor" || role == "activation_input_multiplier") {
                const auto vals = binder.values(binding, QType::FP32);
                if (vals.elements >= 1U) {
                    const float raw = vals.scalar_f32();
                    if (!std::isfinite(raw) || raw <= 0.0F) {
                        throw std::invalid_argument(std::string(param_name) +
                                                    ": activation scale must be finite and positive");
                    }
                    const float div = (role == "activation_input_multiplier") ? (1.0F / raw) : raw;
                    if (!std::isfinite(div) || div <= 0.0F) {
                        throw std::invalid_argument(
                            std::string(param_name) +
                            ": inverted activation scale must be finite and positive");
                    }
                    out.input_scale = div;
                }
            }
        }
        break;
    }
    return out;
}

ProjWeight bind_proj(const artifact::Reader& reader, artifact::Binder& binder,
                     const common::ParallelWeightLoader& loader, std::string_view weight_name,
                     std::string_view use_param_name) {
    const auto meta = resolve_use_meta(reader, binder, use_param_name);
    const auto& p   = loader.parent(weight_name);
    float scale     = meta.input_scale;
    if ((p.geometry.format == QType::NVFP4 || p.geometry.format == QType::NVFP4_MUL) &&
        scale == 0.0F) {
        scale = 1.0F;
    }
    ProjWeight out{};
    out.weight = loader.bind_weight(weight_name, scale);
    out.policy = meta.policy;
    return out;
}

FullAttnLayerWeights bind_full_attn(const artifact::Reader& reader, artifact::Binder& binder,
                                    const common::ParallelWeightLoader& loader,
                                    const std::string& p, const LayerProjectionLayout& lay,
                                    bool split_4) {
    FullAttnLayerWeights a{};
    a.single_parent = lay.attn_single_parent;
    a.split_4_proj  = split_4;
    if (split_4) {
        a.q_proj = bind_proj(reader, binder, loader, p + "attention/query", p + "attention/query");
        a.k_proj = bind_proj(reader, binder, loader, p + "attention/key", p + "attention/key");
        a.g_proj = bind_proj(reader, binder, loader, p + "attention/gate", p + "attention/gate");
        a.v_proj = bind_proj(reader, binder, loader, p + "attention/value", p + "attention/value");
    } else if (lay.attn_single_parent) {
        a.proj0 = bind_proj(reader, binder, loader, p + "attention/qkgv", p + "attention/query");
    } else {
        a.proj0 = bind_proj(reader, binder, loader, p + "attention/qk", p + "attention/query");
        a.proj1 = bind_proj(reader, binder, loader, p + "attention/gv", p + "attention/gate");
    }
    a.query_norm = loader.bind_tensor(p + "attention/query_norm");
    a.key_norm   = loader.bind_tensor(p + "attention/key_norm");
    a.output     = bind_proj(reader, binder, loader, p + "attention/output", p + "attention/output");
    return a;
}

DenseMlpWeights bind_dense_mlp(const artifact::Reader& reader, artifact::Binder& binder,
                               const common::ParallelWeightLoader& loader, const std::string& p) {
    DenseMlpWeights m{};
    m.gate_up = bind_proj(reader, binder, loader, p + "mlp/gate_up", p + "mlp/gate");
    m.down    = bind_proj(reader, binder, loader, p + "mlp/down", p + "mlp/down");
    return m;
}

MoeFfnWeights bind_moe_ffn(const artifact::Reader& reader, artifact::Binder& binder,
                           common::ParallelWeightLoader& dev_loader,
                           common::ParallelWeightLoader& host_loader, const std::string& p,
                           bool offload_experts) {
    MoeFfnWeights m{};
    m.control        = dev_loader.bind_weight(p + "moe/control");
    m.shared_gate_up = bind_proj(reader, binder, dev_loader, p + "moe/shared/gate_up",
                                 p + "moe/shared/gate");
    m.shared_down =
        bind_proj(reader, binder, dev_loader, p + "moe/shared/down", p + "moe/shared/down");

    const auto gu_meta = resolve_use_meta(reader, binder, p + "moe/experts/0/gate");
    const auto dn_meta = resolve_use_meta(reader, binder, p + "moe/experts/0/down");
    m.calibration.gate_up_scalar = gu_meta.input_scale > 0.0F ? gu_meta.input_scale : 1.0F;
    m.calibration.down_scalar    = dn_meta.input_scale > 0.0F ? dn_meta.input_scale : 1.0F;

    if (!offload_experts) {
        m.device_experts = dev_loader.bind_expert_bank(p + "moe/experts/gate_up",
                                                       p + "moe/experts/down");
    } else {
        const auto& gu_p   = host_loader.parent(p + "moe/experts/gate_up");
        const auto& dn_p   = host_loader.parent(p + "moe/experts/down");
        const auto& gu_lsh = host_loader.assignment(p + "moe/experts/gate_up").local_shape;
        const auto& dn_lsh = host_loader.assignment(p + "moe/experts/down").local_shape;
        const auto l_cnt   = static_cast<std::uint32_t>(gu_lsh[0]);
        const auto gu_lay  = describe_weight_bank(gu_p.geometry, WeightBankRegion{0U, l_cnt, gu_lsh[1], gu_lsh[1]});
        const auto dn_lay  = describe_weight_bank(dn_p.geometry, WeightBankRegion{0U, l_cnt, dn_lsh[1], dn_lsh[1]});
        m.host_experts     = ops::CpuMoeExpertsView{bind_weight_bank(gu_p, gu_lay),
                                                    bind_weight_bank(dn_p, dn_lay)};
        // Populate geometry/format metadata on device_experts for backend pool deduplication.
        m.device_experts.count          = l_cnt;
        m.device_experts.gate_up.format = gu_p.geometry.format;
        m.device_experts.gate_up.layout = gu_p.geometry.layout;
        m.device_experts.down.format    = dn_p.geometry.format;
        m.device_experts.down.layout    = dn_p.geometry.layout;
    }
    return m;
}

std::string read_resource_string(const artifact::Reader& reader, std::string_view comp,
                                 std::string_view role) {
    const auto& dir = reader.directory();
    auto cit        = dir.components.find(comp);
    if (cit == dir.components.end()) { return {}; }
    auto rit = cit->second.resources.find(role);
    if (rit == cit->second.resources.end()) { return {}; }
    const auto bytes = reader.read_object(rit->second);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

} // namespace

EmbeddedResources load_embedded_resources(const artifact::Reader& reader) {
    EmbeddedResources r{};
    r.tokenizer_json        = read_resource_string(reader, "text", "tokenizer.json");
    r.tokenizer_config_json = read_resource_string(reader, "text", "tokenizer_config.json");
    r.chat_template_jinja   = read_resource_string(reader, "text", "chat_template.jinja");
    r.generation_config_json = read_resource_string(reader, "text", "generation_config.json");
    return r;
}

Qwen35Weights load_weights(const artifact::Reader& reader, const Qwen35Config& cfg,
                           const model::ExecutionTopology& topo, model::RankId rank,
                           std::int32_t device_id, const ExecutionView& upload_exec,
                           const Qwen35LoadOptions& opts) {
    const auto& tc   = cfg.text;
    const auto& c    = topo.rank(rank);
    const auto range = resolve_stage_range(topo, c.pp.rank, tc.num_hidden_layers);

    Qwen35ShardingPlan plan = build_sharding_plan(reader, cfg, topo, opts);

    Qwen35Weights out{};
    out.stage_layer_begin = range.begin;
    out.stage_layer_end   = range.end;
    out.resources         = load_embedded_resources(reader);
    out.tokenizer         = std::make_shared<text::Tokenizer>(text::TokenizerResources{
        out.resources.tokenizer_json, out.resources.tokenizer_config_json});
    const auto domain     = out.tokenizer->vocab_size();
    if (!domain || domain > tc.vocab_size || tc.vocab_size > INT32_MAX ||
        !out.tokenizer->has_exact_token_domain(domain)) {
        throw std::invalid_argument(
            "Qwen35: tokenizer must cover a contiguous domain within physical vocabulary");
    }
    // Check all ranks against the last shard so no peer starts a vocabulary
    // collective with a shard that contains only padding.
    if (domain <= tc.vocab_size - tc.vocab_size / c.vocab_tp.size) {
        throw std::invalid_argument("Qwen35: VTP shard contains no public tokens");
    }
    for (const auto eos : cfg.eos_token_ids) {
        if (!out.tokenizer->is_valid_token(eos)) {
            throw std::invalid_argument("Qwen35: EOS outside tokenizer domain");
        }
    }
    if (opts.load_dflash && cfg.dflash.present &&
        !out.tokenizer->is_valid_token(cfg.dflash.mask_token_id)) {
        throw std::invalid_argument("Qwen35: DFlash mask outside tokenizer domain");
    }

    out.device_loader.load(reader, topo, rank, plan.device_specs, MemoryKind::Device, device_id,
                           &upload_exec, artifact::HostAccess::CpuOnly, {},
                           &plan.device_composites);

    if (opts.offload_moe_experts && !plan.host_expert_specs.empty()) {
        out.host_expert_loader.load(reader, topo, rank, plan.host_expert_specs,
                                    MemoryKind::Cpu, -1, &upload_exec,
                                    artifact::HostAccess::DeviceTransfer, {},
                                    &plan.host_expert_composites);
    }

    artifact::Binder binder(reader);

    // 1. Embedding & LM head
    if (out.device_loader.owns("text/token_embedding")) {
        out.owns_embedding      = c.pp.rank == 0U;
        out.token_embedding     = out.device_loader.bind_weight("text/token_embedding");
        out.mtp_token_embedding = out.token_embedding;
        const auto& a       = out.device_loader.assignment("text/token_embedding");
        if (!a.axis_slices.empty()) {
            out.vocab_shard_begin = static_cast<std::int32_t>(a.axis_slices[0].begin);
            out.vocab_shard_rows  = static_cast<std::int32_t>(a.axis_slices[0].size());
        } else {
            out.vocab_shard_begin = 0;
            out.vocab_shard_rows  = static_cast<std::int32_t>(tc.vocab_size);
        }
    }
    if (out.device_loader.owns("text/final_norm")) {
        out.owns_lm_head = true;
        out.final_norm   = out.device_loader.bind_tensor("text/final_norm");
        if (tc.tie_word_embeddings) {
            out.output_head.weight = out.token_embedding;
            out.output_head.policy = ops::ActivationPolicy::A16Only;
        } else {
            out.output_head = bind_proj(reader, binder, out.device_loader, "text/output_head",
                                        "text/output_head");
            const auto& a   = out.device_loader.assignment("text/output_head");
            if (!a.axis_slices.empty()) {
                out.vocab_shard_begin = static_cast<std::int32_t>(a.axis_slices[0].begin);
                out.vocab_shard_rows  = static_cast<std::int32_t>(a.axis_slices[0].size());
            } else {
                out.vocab_shard_begin = 0;
                out.vocab_shard_rows  = static_cast<std::int32_t>(tc.vocab_size);
            }
        }
    }

    // 2. Local Stage Layers
    const std::uint32_t attn_tp = topo.config.resolved_attn_tp();
    const bool shard_attn       = (attn_tp > 1U);
    const std::uint32_t kv_tp   = attn_tp / topo.config.dcp_size;
    const bool kv_needs_rep     = (shard_attn && (tc.num_key_value_heads < kv_tp)) ||
                                  (topo.config.dcp_size > 1U);

    out.layers.resize(range.end - range.begin);
    for (std::uint32_t l = range.begin; l < range.end; ++l) {
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        auto& lw            = out.layers[l - range.begin];
        lw.global_layer_idx = l;
        lw.kind             = tc.layer_types[l];
        lw.input_norm       = out.device_loader.bind_tensor(p + "input_norm");
        lw.post_attention_norm = out.device_loader.bind_tensor(p + "post_attention_norm");

        const auto& lay = plan.text_layer_layouts[l];
        if (lw.kind == LayerKind::Gdn) {
            lw.gdn.single_parent = lay.gdn_single_parent;
            lw.gdn.ab_combined   = lay.gdn_ab_combined;
            if (lay.gdn_single_parent) {
                lw.gdn.proj0 = bind_proj(reader, binder, out.device_loader, p + "gdn/qkvz",
                                         p + "gdn/query");
            } else {
                lw.gdn.proj0 =
                    bind_proj(reader, binder, out.device_loader, p + "gdn/qk", p + "gdn/query");
                lw.gdn.proj1 =
                    bind_proj(reader, binder, out.device_loader, p + "gdn/vz", p + "gdn/value");
            }
            if (lay.gdn_ab_combined) {
                lw.gdn.a_proj = out.device_loader.bind_tensor(p + "gdn/ab");
            } else {
                lw.gdn.a_proj = out.device_loader.bind_tensor(p + "gdn/a_projection");
                lw.gdn.b_proj = out.device_loader.bind_tensor(p + "gdn/b_projection");
            }
            lw.gdn.a_log       = out.device_loader.bind_tensor(p + "gdn/a_log");
            lw.gdn.dt_bias     = out.device_loader.bind_tensor(p + "gdn/dt_bias");
            lw.gdn.convolution = out.device_loader.bind_tensor(p + "gdn/convolution");
            lw.gdn.norm        = out.device_loader.bind_tensor(p + "gdn/norm");
            lw.gdn.output =
                bind_proj(reader, binder, out.device_loader, p + "gdn/output", p + "gdn/output");
        } else {
            lw.attn = bind_full_attn(reader, binder, out.device_loader, p, lay, kv_needs_rep);
        }

        if (!tc.is_moe) {
            lw.dense = bind_dense_mlp(reader, binder, out.device_loader, p);
        } else {
            lw.moe = bind_moe_ffn(reader, binder, out.device_loader, out.host_expert_loader, p,
                                  opts.offload_moe_experts);
        }
    }

    // 3. Optional Vision
    if (opts.load_vision && cfg.vision.has_value() &&
        out.device_loader.owns("vision/patch_embedding")) {
        out.vision = qwen::vision::bind_vision_weights(reader, out.device_loader, *cfg.vision);
    }

    // 4. Optional Indexed Proposal Head
    if (opts.load_proposal && out.device_loader.owns("proposal/head")) {
        out.proposal.loaded = true;
        out.proposal.head =
            bind_proj(reader, binder, out.device_loader, "proposal/head", "proposal/head");
        if (tc.has_indexed_proposal) {
            out.proposal.token_ids = out.device_loader.bind_tensor("proposal/token_ids");
            out.proposal.indexed   = true;
        }
    }

    // 5. Optional MTP
    if (opts.load_mtp && cfg.mtp.present && out.device_loader.owns("mtp/embedding_norm")) {
        auto& m          = out.mtp;
        m.loaded         = true;
        m.embedding_norm = out.device_loader.bind_tensor("mtp/embedding_norm");
        m.hidden_norm    = out.device_loader.bind_tensor("mtp/hidden_norm");
        m.input_projection =
            bind_proj(reader, binder, out.device_loader, "mtp/input_projection",
                      "mtp/input_projection");
        m.final_norm          = out.device_loader.bind_tensor("mtp/final_norm");
        m.input_norm          = out.device_loader.bind_tensor("mtp/layers/0/input_norm");
        m.post_attention_norm = out.device_loader.bind_tensor("mtp/layers/0/post_attention_norm");
        m.attn = bind_full_attn(reader, binder, out.device_loader, "mtp/layers/0/", plan.mtp_layout,
                                kv_needs_rep);
        if (!tc.is_moe) {
            m.dense = bind_dense_mlp(reader, binder, out.device_loader, "mtp/layers/0/");
        } else {
            m.moe = bind_moe_ffn(reader, binder, out.device_loader, out.host_expert_loader,
                                 "mtp/layers/0/", /*offload_experts=*/false);
        }
    }

    // 6. Optional DFlash1 / DFlash2
    if (opts.load_dflash && cfg.dflash.present &&
        out.device_loader.owns(cfg.dflash.binding_prefix + "/feature_projection")) {
        const auto& df          = cfg.dflash;
        const std::string& pref = df.binding_prefix;
        auto& dw                = out.dflash;
        dw.loaded               = true;
        dw.is_v2                = df.is_v2;
        dw.feature_projection =
            bind_proj(reader, binder, out.device_loader, pref + "/feature_projection",
                      pref + "/feature_projection");
        dw.context_norm = out.device_loader.bind_tensor(pref + "/context_norm");
        dw.final_norm   = out.device_loader.bind_tensor(pref + "/final_norm");

        const std::uint64_t l_hq = (df.num_attention_heads / topo.config.tp_size) * df.head_dim;
        const std::uint64_t l_hk = (df.num_key_value_heads / topo.config.tp_size) * df.head_dim;

        dw.layers.resize(df.num_hidden_layers);
        for (std::uint32_t l = 0; l < df.num_hidden_layers; ++l) {
            const std::string lp = pref + "/layers/" + std::to_string(l) + "/";
            auto& dl             = dw.layers[l];
            dl.kind              = df.layer_types[l];
            dl.input_norm        = out.device_loader.bind_tensor(lp + "input_norm");
            dl.post_attention_norm = out.device_loader.bind_tensor(lp + "post_attention_norm");
            dl.qkv =
                bind_proj(reader, binder, out.device_loader, lp + "attention/qkv",
                          lp + "attention/query");
            dl.context_k =
                out.device_loader.bind_weight_row_slice(lp + "attention/qkv", l_hq, l_hk);
            dl.context_v =
                out.device_loader.bind_weight_row_slice(lp + "attention/qkv", l_hq + l_hk, l_hk);
            dl.query_norm = out.device_loader.bind_tensor(lp + "attention/query_norm");
            dl.key_norm   = out.device_loader.bind_tensor(lp + "attention/key_norm");
            dl.output     = bind_proj(reader, binder, out.device_loader, lp + "attention/output",
                                      lp + "attention/output");
            dl.mlp        = bind_dense_mlp(reader, binder, out.device_loader, lp);

            if (df.is_v2) {
                dl.attn_conv_base = out.device_loader.bind_tensor(lp + "attention_conv/base_kernel");
                dl.attn_conv_proj = bind_proj(reader, binder, out.device_loader,
                                              lp + "attention_conv/kernel_projection",
                                              lp + "attention_conv/kernel_projection");
                dl.mlp_conv_base  = out.device_loader.bind_tensor(lp + "mlp_conv/base_kernel");
                dl.mlp_conv_proj  = bind_proj(reader, binder, out.device_loader,
                                              lp + "mlp_conv/kernel_projection",
                                              lp + "mlp_conv/kernel_projection");
            }
        }
        if (df.is_v2) {
            dw.selector_hidden_proj =
                bind_proj(reader, binder, out.device_loader,
                          pref + "/candidate_selector/hidden_projection",
                          pref + "/candidate_selector/hidden_projection");
            dw.selector_pred_codebook =
                out.device_loader.bind_weight(pref + "/candidate_selector/predecessor_codebook");
            dw.selector_succ_codebook =
                out.device_loader.bind_weight(pref + "/candidate_selector/successor_codebook");
        }
    }

    return out;
}

} // namespace ninfer::models::qwen3_5
