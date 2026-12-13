#include "qwen3_5/weights.h"

#include "ninfer/artifact/binder.h"
#include "ninfer/core/transfer.h"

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
    bool multiplier              = false;

    bool operator==(const UseMeta&) const = default;
};

UseMeta resolve_use(artifact::Binder& binder, const std::string& parameter,
                    const std::string& input) {
    const auto& use  = binder.use(parameter, input);
    const auto label = parameter + "@" + input;
    if (!use.activation_policy) {
        throw std::invalid_argument(label + ": missing activation policy");
    }
    UseMeta meta{};
    switch (*use.activation_policy) {
    case artifact::ActivationPolicy::A16Only:
        break;
    case artifact::ActivationPolicy::AllowA8:
        meta.policy = ops::ActivationPolicy::AllowA8;
        break;
    case artifact::ActivationPolicy::AllowA4:
        meta.policy = ops::ActivationPolicy::AllowA4;
        break;
    }
    const auto& reader = binder.reader();
    const auto format =
        reader.geometry(reader.directory().bindings.at(parameter).parts.front().object).format;
    for (const auto& [role, binding] : use.auxiliaries) {
        meta.multiplier = role == "activation_input_multiplier";
        if ((!meta.multiplier && role != "activation_input_divisor") ||
            (format == QType::NVFP4 && meta.multiplier) ||
            (format == QType::NVFP4_MUL && !meta.multiplier) || binding.elements != 1 ||
            meta.input_scale != 0.F) {
            throw std::invalid_argument(label + ": invalid activation calibration");
        }
        const float raw = binder.values(binding, QType::FP32).scalar_f32();
        if (!std::isfinite(raw) || raw <= 0.F) {
            throw std::invalid_argument(label + ": activation scale must be finite and positive");
        }
        meta.input_scale = meta.multiplier ? 1.F / raw : raw;
        if (!std::isfinite(meta.input_scale) || meta.input_scale <= 0.F) {
            throw std::invalid_argument(label + ": invalid inverted activation scale");
        }
    }
    if (meta.policy == ops::ActivationPolicy::AllowA4 && meta.input_scale == 0.F &&
        (format == QType::NVFP4 || format == QType::NVFP4_MUL)) {
        throw std::invalid_argument(label + ": missing A4 calibration");
    }
    return meta;
}

UseMeta fused_use(artifact::Binder& binder, std::initializer_list<std::string> members,
                  const std::string& input) {
    auto it         = members.begin();
    const auto meta = resolve_use(binder, *it++, input);
    for (; it != members.end(); ++it) {
        if (resolve_use(binder, *it, input) != meta) {
            throw std::invalid_argument(*it + "@" + input +
                                        ": inconsistent fused policy or calibration");
        }
    }
    return meta;
}

ProjWeight projection(const common::ParallelWeightLoader& loader, const std::string& name,
                      UseMeta meta) {
    return {loader.bind_weight(name, meta.input_scale), meta.policy};
}

ProjWeight bind_proj(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                     const std::string& parameter, const std::string& input) {
    return projection(loader, parameter, resolve_use(binder, parameter, input));
}

FullAttnLayerWeights bind_full_attn(artifact::Binder& binder,
                                    const common::ParallelWeightLoader& loader,
                                    const std::string& p, const LayerProjectionLayout& lay,
                                    bool split_4) {
    FullAttnLayerWeights a{};
    a.single_parent = lay.attn_single_parent;
    a.split_4_proj  = split_4;
    const auto attn = p + "attention/", input = p + "mixer_input";
    const auto q = attn + "query", k = attn + "key", g = attn + "gate", v = attn + "value";
    if (split_4) {
        a.q_proj = bind_proj(binder, loader, q, input);
        a.k_proj = bind_proj(binder, loader, k, input);
        a.g_proj = bind_proj(binder, loader, g, input);
        a.v_proj = bind_proj(binder, loader, v, input);
    } else if (lay.attn_single_parent) {
        a.proj0 = projection(loader, attn + "qkgv", fused_use(binder, {q, k, g, v}, input));
    } else {
        a.proj0 = projection(loader, attn + "qk", fused_use(binder, {q, k}, input));
        a.proj1 = projection(loader, attn + "gv", fused_use(binder, {g, v}, input));
    }
    a.query_norm = loader.bind_tensor(attn + "query_norm");
    a.key_norm   = loader.bind_tensor(attn + "key_norm");
    a.output     = bind_proj(binder, loader, attn + "output", attn + "gated_output");
    return a;
}

DenseMlpWeights bind_dense_mlp(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                               const std::string& p, bool draft = false) {
    const auto input   = p + (draft ? "mlp_input" : "ffn_input");
    const auto product = p + (draft ? "mlp_product" : "mlp/product");
    return {projection(loader, p + "mlp/gate_up",
                       fused_use(binder, {p + "mlp/gate", p + "mlp/up"}, input)),
            bind_proj(binder, loader, p + "mlp/down", product)};
}

MoeFfnWeights bind_moe_ffn(artifact::Binder& binder, Qwen35Weights& weights, const std::string& p,
                           std::uint32_t experts, const ExecutionView& exec, bool offload_experts) {
    auto& dev_loader  = weights.device_loader;
    auto& host_loader = weights.host_expert_loader;
    const auto input = p + "ffn_input", shared = p + "moe/shared/";
    MoeFfnWeights m{};
    const auto control = fused_use(binder, {p + "moe/router", p + "moe/shared_score"}, input);
    m.control          = dev_loader.bind_weight(p + "moe/control", control.input_scale);
    m.shared_gate_up   = projection(dev_loader, shared + "gate_up",
                                    fused_use(binder, {shared + "gate", shared + "up"}, input));
    m.shared_down      = bind_proj(binder, dev_loader, shared + "down", shared + "product");

    // Calibration is addressed by logical expert ID, independent of EP placement and cache slots.
    std::vector<float> gate, down;
    gate.reserve(experts);
    down.reserve(experts);
    for (std::uint32_t i = 0; i < experts; ++i) {
        const auto ep = p + "moe/experts/" + std::to_string(i) + "/";
        const auto gu = fused_use(binder, {ep + "gate", ep + "up"}, input);
        const auto dn = resolve_use(binder, ep + "down", ep + "product");
        if (i && (m.gate_up_policy != gu.policy || m.down_policy != dn.policy)) {
            throw std::invalid_argument(ep + ": inconsistent expert activation policy");
        }
        m.gate_up_policy = gu.policy;
        m.down_policy    = dn.policy;
        gate.push_back(gu.input_scale);
        down.push_back(dn.input_scale);
    }
    const auto upload = [&](const std::vector<float>& scales, float& scalar, const float*& values,
                            std::uint32_t& count) {
        // Required A4 entries were checked per Use. An optional, incomplete set
        // cannot form a logical-expert table and is not consumed on higher precision paths.
        if (std::ranges::find(scales, 0.F) != scales.end()) { return; }
        if (std::ranges::all_of(scales, [&](float v) { return v == scales.front(); })) {
            scalar = scales.front();
            return;
        }
        scalar = 0.F;
        auto& storage =
            weights.expert_scales.emplace_back(exec.device_id(), scales.size() * sizeof(float));
        copy_bytes(
            storage.span(),
            {reinterpret_cast<const std::byte*>(scales.data()), storage.size(), MemoryKind::Cpu},
            exec);
        values = reinterpret_cast<const float*>(storage.data());
        count  = experts;
    };
    auto& cal = m.calibration;
    upload(gate, cal.gate_up_scalar, cal.gate_up_scales, cal.gate_up_count);
    upload(down, cal.down_scalar, cal.down_scales, cal.down_count);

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
            out.output_head =
                bind_proj(binder, out.device_loader, "text/output_head", "text/final_hidden");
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
            const auto input = p + "mixer_input", g = p + "gdn/";
            const auto q = g + "query", k = g + "key", v = g + "value", z = g + "z";
            if (lay.gdn_single_parent) {
                lw.gdn.proj0 = projection(out.device_loader, g + "qkvz",
                                          fused_use(binder, {q, k, v, z}, input));
            } else {
                lw.gdn.proj0 =
                    projection(out.device_loader, g + "qk", fused_use(binder, {q, k}, input));
                lw.gdn.proj1 =
                    projection(out.device_loader, g + "vz", fused_use(binder, {v, z}, input));
            }
            if (lay.gdn_ab_combined) {
                (void)fused_use(binder, {g + "a_projection", g + "b_projection"}, input);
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
                bind_proj(binder, out.device_loader, p + "gdn/output", p + "gdn/gated_output");
        } else {
            lw.attn = bind_full_attn(binder, out.device_loader, p, lay, kv_needs_rep);
        }

        if (!tc.is_moe) {
            lw.dense = bind_dense_mlp(binder, out.device_loader, p);
        } else {
            lw.moe =
                bind_moe_ffn(binder, out, p, tc.num_experts, upload_exec, opts.offload_moe_experts);
        }
    }

    // 3. Optional Vision
    if (opts.load_vision && cfg.vision.has_value() &&
        out.device_loader.owns("vision/patch_embedding")) {
        out.vision = qwen::vision::bind_vision_weights(reader, out.device_loader, *cfg.vision);
    }

    const auto draft_head = [&](const std::string& prefix) {
        return tc.tie_word_embeddings ? out.output_head
                                      : bind_proj(binder, out.device_loader, "text/output_head",
                                                  prefix + "/final_hidden");
    };
    // A shared physical head has independent Uses for each input domain.
    const auto proposal = [&](const std::string& prefix) {
        ProposalHeadView result{};
        if (opts.load_proposal && out.device_loader.owns("proposal/head")) {
            result.head =
                bind_proj(binder, out.device_loader, "proposal/head", prefix + "/final_hidden");
            result.loaded  = true;
            result.indexed = tc.has_indexed_proposal;
            if (result.indexed) {
                result.token_ids = out.device_loader.bind_tensor("proposal/token_ids");
            }
        }
        return result;
    };

    // 5. Optional MTP
    if (opts.load_mtp && cfg.mtp.present && out.device_loader.owns("mtp/embedding_norm")) {
        out.mtp_output_head = draft_head("mtp");
        out.mtp_proposal    = proposal("mtp");
        auto& m          = out.mtp;
        m.loaded         = true;
        m.embedding_norm = out.device_loader.bind_tensor("mtp/embedding_norm");
        m.hidden_norm    = out.device_loader.bind_tensor("mtp/hidden_norm");
        m.input_projection =
            bind_proj(binder, out.device_loader, "mtp/input_projection", "mtp/stem_input");
        m.final_norm          = out.device_loader.bind_tensor("mtp/final_norm");
        m.input_norm          = out.device_loader.bind_tensor("mtp/layers/0/input_norm");
        m.post_attention_norm = out.device_loader.bind_tensor("mtp/layers/0/post_attention_norm");
        m.attn = bind_full_attn(binder, out.device_loader, "mtp/layers/0/", plan.mtp_layout,
                                kv_needs_rep);
        if (!tc.is_moe) {
            m.dense = bind_dense_mlp(binder, out.device_loader, "mtp/layers/0/");
        } else {
            m.moe = bind_moe_ffn(binder, out, "mtp/layers/0/", tc.num_experts, upload_exec, false);
        }
    }

    // 6. Optional DFlash1 / DFlash2
    if (opts.load_dflash && cfg.dflash.present &&
        out.device_loader.owns(cfg.dflash.binding_prefix + "/feature_projection")) {
        const auto& df          = cfg.dflash;
        const std::string& pref = df.binding_prefix;
        auto& dw                = out.dflash;
        out.dflash_output_head  = draft_head(pref);
        out.dflash_proposal     = proposal(pref);
        dw.loaded               = true;
        dw.is_v2                = df.is_v2;
        dw.feature_projection   = bind_proj(binder, out.device_loader, pref + "/feature_projection",
                                            pref + "/target_features");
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
            const auto a           = lp + "attention/";
            dl.qkv                 = projection(out.device_loader, a + "qkv",
                                                fused_use(binder, {a + "query", a + "key", a + "value"},
                                                          lp + "query_projection_input"));
            const auto context     = [&](const std::string& role) {
                const auto& bindings = reader.directory().bindings;
                const auto alias     = a + "context_" + role;
                const auto& parts    = bindings.at(alias).parts;
                if (!std::ranges::equal(
                        parts, bindings.at(a + role).parts, [](const auto& x, const auto& y) {
                            return x.object == y.object && x.begin == y.begin && x.end == y.end;
                        })) {
                    throw std::invalid_argument(alias +
                                                    ": context and query weights must share storage");
                }
                return resolve_use(binder, alias, pref + "/context_input");
            };
            const auto key = context("key"), value = context("value");
            dl.context_k =
                out.device_loader.bind_weight_row_slice(a + "qkv", l_hq, l_hk, key.input_scale);
            dl.context_v = out.device_loader.bind_weight_row_slice(a + "qkv", l_hq + l_hk, l_hk,
                                                                   value.input_scale);
            out.dflash_context_policies.push_back({key.policy, value.policy});
            dl.query_norm = out.device_loader.bind_tensor(lp + "attention/query_norm");
            dl.key_norm   = out.device_loader.bind_tensor(lp + "attention/key_norm");
            dl.output     = bind_proj(binder, out.device_loader, lp + "attention/output",
                                      lp + "attention_output");
            dl.mlp        = bind_dense_mlp(binder, out.device_loader, lp, true);

            if (df.is_v2) {
                dl.attn_conv_base = out.device_loader.bind_tensor(lp + "attention_conv/base_kernel");
                dl.attn_conv_proj =
                    bind_proj(binder, out.device_loader, lp + "attention_conv/kernel_projection",
                              lp + "attention_conv_input");
                dl.mlp_conv_base  = out.device_loader.bind_tensor(lp + "mlp_conv/base_kernel");
                dl.mlp_conv_proj =
                    bind_proj(binder, out.device_loader, lp + "mlp_conv/kernel_projection",
                              lp + "mlp_conv_input");
            }
        }
        if (df.is_v2) {
            dw.selector_hidden_proj =
                bind_proj(binder, out.device_loader, pref + "/candidate_selector/hidden_projection",
                          pref + "/final_hidden");
            dw.selector_pred_codebook =
                out.device_loader.bind_weight(pref + "/candidate_selector/predecessor_codebook");
            dw.selector_succ_codebook =
                out.device_loader.bind_weight(pref + "/candidate_selector/successor_codebook");
        }
    }

    return out;
}

} // namespace ninfer::models::qwen3_5
