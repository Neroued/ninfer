#include "qwen4/weights.h"

#include "ninfer/artifact/binder.h"
#include "ninfer/core/nf4.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen4 {
namespace {

inline model::StageLayerRange resolve_stage_range(const model::ExecutionTopology& topo,
                                                  std::uint32_t pp_rank, std::uint32_t num_layers) {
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
    bool found                   = false;
};

UseMeta resolve_use_meta(const artifact::Reader& reader, artifact::Binder& binder,
                         std::string_view param_name, std::string_view input_filter = {}) {
    UseMeta out{};
    const auto& uses = reader.directory().uses;
    for (const auto& [key, use] : uses) {
        if (key.first != param_name) { continue; }
        if (!input_filter.empty() && key.second != input_filter) { continue; }
        out.found = true;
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
                if (vals.elements >= 1U) { out.input_scale = vals.scalar_f32(); }
            }
        }
        break;
    }
    return out;
}

ops::ActivationPolicy stricter_policy(ops::ActivationPolicy a, ops::ActivationPolicy b) noexcept {
    if (a == ops::ActivationPolicy::A16Only || b == ops::ActivationPolicy::A16Only) {
        return ops::ActivationPolicy::A16Only;
    }
    if (a == ops::ActivationPolicy::AllowA8 || b == ops::ActivationPolicy::AllowA8) {
        return ops::ActivationPolicy::AllowA8;
    }
    return ops::ActivationPolicy::AllowA4;
}

UseMeta resolve_fused_use_meta(const artifact::Reader& reader, artifact::Binder& binder,
                               std::initializer_list<std::string_view> param_names,
                               std::string_view input_filter = {}) {
    UseMeta out{};
    bool any = false;
    for (const auto p : param_names) {
        auto m = resolve_use_meta(reader, binder, p, input_filter);
        if (!m.found && !input_filter.empty()) { m = resolve_use_meta(reader, binder, p); }
        if (!m.found) { continue; }
        if (!any) {
            out = m;
            any = true;
        } else {
            out.policy = stricter_policy(out.policy, m.policy);
            if (out.input_scale == 0.0F && m.input_scale != 0.0F) {
                out.input_scale = m.input_scale;
            }
        }
    }
    return out;
}

ProjWeight bind_proj(const artifact::Reader& reader, artifact::Binder& binder,
                     const common::ParallelWeightLoader& loader, std::string_view weight_name,
                     std::string_view use_param_name, std::string_view input_filter = {}) {
    auto meta = resolve_use_meta(reader, binder, use_param_name, input_filter);
    if (!meta.found && !input_filter.empty()) {
        meta = resolve_use_meta(reader, binder, use_param_name);
    }
    const auto& p = loader.parent(weight_name);
    float scale   = meta.input_scale;
    if ((p.geometry.format == QType::NVFP4 || p.geometry.format == QType::NVFP4_MUL) &&
        scale == 0.0F) {
        scale = 1.0F;
    }
    ProjWeight out{};
    out.weight = loader.bind_weight(weight_name, scale);
    out.policy = meta.policy;
    return out;
}

ProjWeight bind_fused_proj(const artifact::Reader& reader, artifact::Binder& binder,
                           const common::ParallelWeightLoader& loader, std::string_view weight_name,
                           std::initializer_list<std::string_view> use_param_names,
                           std::string_view input_filter = {}) {
    const auto meta = resolve_fused_use_meta(reader, binder, use_param_names, input_filter);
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

HcWeights bind_hc(const artifact::Reader& reader, artifact::Binder& binder,
                  const common::ParallelWeightLoader& loader, const TextConfig& tc,
                  const std::string& hc_prefix, bool fused) {
    HcWeights out{};
    out.norm = loader.bind_tensor(hc_prefix + "norm");
    const auto dn_meta = resolve_use_meta(reader, binder, hc_prefix + "down");
    const auto up_meta = resolve_use_meta(reader, binder, hc_prefix + "up");
    out.policy         = (dn_meta.policy == ops::ActivationPolicy::AllowA8 &&
                          up_meta.policy == ops::ActivationPolicy::AllowA8)
                             ? ops::ActivationPolicy::AllowA8
                             : ops::ActivationPolicy::A16Only;
    if (fused) {
        const std::string di = hc_prefix + "down_inject";
        out.mix.down =
            loader.bind_weight_row_slice(di, 0U, tc.hc.lowrank, dn_meta.input_scale);
        out.mix.inject = loader.bind_weight_row_slice(di, tc.hc.lowrank, tc.hc.streams);
    } else {
        out.mix.down   = loader.bind_weight(hc_prefix + "down", dn_meta.input_scale);
        out.mix.inject = loader.bind_weight(hc_prefix + "inject");
    }
    out.mix.up = loader.bind_weight(hc_prefix + "up", up_meta.input_scale);
    return out;
}

HcFinalWeights bind_final_hc(const artifact::Reader& reader, artifact::Binder& binder,
                             const common::ParallelWeightLoader& loader,
                             const std::string& hc_prefix) {
    HcFinalWeights out{};
    out.norm           = loader.bind_tensor(hc_prefix + "norm");
    const auto dn_meta = resolve_use_meta(reader, binder, hc_prefix + "down");
    const auto up_meta = resolve_use_meta(reader, binder, hc_prefix + "up");
    out.policy         = (dn_meta.policy == ops::ActivationPolicy::AllowA8 &&
                          up_meta.policy == ops::ActivationPolicy::AllowA8)
                             ? ops::ActivationPolicy::AllowA8
                             : ops::ActivationPolicy::A16Only;
    out.mix.down       = loader.bind_weight(hc_prefix + "down", dn_meta.input_scale);
    out.mix.up         = loader.bind_weight(hc_prefix + "up", up_meta.input_scale);
    return out;
}

QsaLayerWeights bind_qsa(const artifact::Reader& reader, artifact::Binder& binder,
                         const common::ParallelWeightLoader& loader, const TextConfig& tc,
                         const model::ExecutionTopology& topo, const std::string& p,
                         const LayerProjectionLayout& lay) {
    QsaLayerWeights q{};
    q.packing = lay.qsa_packing;

    const std::uint32_t attn_tp = topo.config.resolved_attn_tp();
    const std::uint32_t dcp_sz  = std::max<std::uint32_t>(1U, topo.config.dcp_size);
    const std::uint32_t kv_tp   = std::max<std::uint32_t>(1U, attn_tp / dcp_sz);
    const std::uint64_t l_hk    = ((tc.qsa.kv_heads >= kv_tp) ? (tc.qsa.kv_heads / kv_tp) : 1U) *
                                  static_cast<std::uint64_t>(tc.qsa.head_dim);
    const std::uint64_t IK = tc.qsa.index_key_width();

    if (lay.qsa_packing == QsaProjPacking::Fused6Way) {
        const std::string f6 = p + "attention/qsa_fused6";
        const std::string s_k = p + "attention/key", s_v = p + "attention/value",
                          s_ik = p + "attention/index_key", s_q = p + "attention/query",
                          s_g = p + "attention/output_gate", s_iq = p + "attention/index_query";
        q.proj0 = bind_fused_proj(reader, binder, loader, f6, {s_k, s_v, s_ik, s_q, s_g, s_iq});
        // First 3 contiguous segments are [key, value, index_key] -> zero-copy view for mtp_history!
        const auto hist_meta = resolve_fused_use_meta(reader, binder, {s_k, s_v, s_ik});
        float hist_scale     = hist_meta.input_scale != 0.0F ? hist_meta.input_scale
                                                             : q.proj0.weight.input_scale;
        q.history_kv_proj.weight =
            loader.bind_weight_row_slice(f6, 0U, 2U * l_hk + IK, hist_scale);
        q.history_kv_proj.policy = hist_meta.found ? hist_meta.policy : q.proj0.policy;
    } else if (lay.qsa_packing == QsaProjPacking::Split2And4) {
        const std::string s_q = p + "attention/query", s_g = p + "attention/output_gate",
                          s_k = p + "attention/key", s_v = p + "attention/value",
                          s_ik = p + "attention/index_key", s_iq = p + "attention/index_query";
        q.proj0 = bind_fused_proj(reader, binder, loader, p + "attention/q_gate", {s_q, s_g});
        q.proj1 =
            bind_fused_proj(reader, binder, loader, p + "attention/kv_index", {s_k, s_v, s_ik, s_iq});
        q.history_kv_proj = q.proj1;
    } else {
        q.q_proj  = bind_proj(reader, binder, loader, p + "attention/query", p + "attention/query");
        q.g_proj  = bind_proj(reader, binder, loader, p + "attention/output_gate",
                              p + "attention/output_gate");
        q.k_proj  = bind_proj(reader, binder, loader, p + "attention/key", p + "attention/key");
        q.v_proj  = bind_proj(reader, binder, loader, p + "attention/value", p + "attention/value");
        q.iq_proj = bind_proj(reader, binder, loader, p + "attention/index_query",
                              p + "attention/index_query");
        q.ik_proj = bind_proj(reader, binder, loader, p + "attention/index_key",
                              p + "attention/index_key");
    }

    q.query_norm       = loader.bind_tensor(p + "attention/query_norm");
    q.key_norm         = loader.bind_tensor(p + "attention/key_norm");
    q.index_query_norm = loader.bind_tensor(p + "attention/index_query_norm");
    q.index_key_norm   = loader.bind_tensor(p + "attention/index_key_norm");
    q.output = bind_proj(reader, binder, loader, p + "attention/output", p + "attention/output");
    return q;
}

DenseMlpWeights bind_dense_ffn(const artifact::Reader& reader, artifact::Binder& binder,
                               const common::ParallelWeightLoader& loader, const std::string& p) {
    DenseMlpWeights m{};
    const std::string sg = p + "ffn/gate", su = p + "ffn/up";
    m.gate_up = bind_fused_proj(reader, binder, loader, p + "ffn/gate_up", {sg, su});
    m.down    = bind_proj(reader, binder, loader, p + "ffn/down", p + "ffn/down");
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

    // Bank-level Use calibration (gate/up <- moe_input, down <- moe/experts/product)
    const auto g_meta  = resolve_use_meta(reader, binder, p + "moe/experts/gate", p + "moe_input");
    const auto u_meta  = resolve_use_meta(reader, binder, p + "moe/experts/up", p + "moe_input");
    const auto dn_meta =
        resolve_use_meta(reader, binder, p + "moe/experts/down", p + "moe/experts/product");
    m.calibration.gate_up_scalar = g_meta.input_scale > 0.0F ? g_meta.input_scale : 1.0F;
    m.calibration.down_scalar    = dn_meta.input_scale > 0.0F ? dn_meta.input_scale : 1.0F;
    if (g_meta.found && u_meta.found) {
        const auto stricter = (g_meta.policy == ops::ActivationPolicy::A16Only ||
                               u_meta.policy == ops::ActivationPolicy::A16Only)
                                  ? ops::ActivationPolicy::A16Only
                                  : ((g_meta.policy == ops::ActivationPolicy::AllowA8 ||
                                      u_meta.policy == ops::ActivationPolicy::AllowA8)
                                         ? ops::ActivationPolicy::AllowA8
                                         : ops::ActivationPolicy::AllowA4);
        m.gate_up_policy = stricter;
    } else if (g_meta.found) {
        m.gate_up_policy = g_meta.policy;
    }
    if (dn_meta.found) { m.down_policy = dn_meta.policy; }

    if (!offload_experts) {
        m.device_experts = dev_loader.bind_expert_bank(p + "moe/experts/gate_up",
                                                       p + "moe/experts/down");
    } else {
        const auto& gu_p   = host_loader.parent(p + "moe/experts/gate_up");
        const auto& dn_p   = host_loader.parent(p + "moe/experts/down");
        const auto& gu_lsh = host_loader.assignment(p + "moe/experts/gate_up").local_shape;
        const auto& dn_lsh = host_loader.assignment(p + "moe/experts/down").local_shape;
        const auto l_cnt   = static_cast<std::uint32_t>(gu_lsh[0]);
        const auto gu_lay =
            describe_weight_bank(gu_p.geometry, WeightBankRegion{0U, l_cnt, gu_lsh[1], gu_lsh[1]});
        const auto dn_lay =
            describe_weight_bank(dn_p.geometry, WeightBankRegion{0U, l_cnt, dn_lsh[1], dn_lsh[1]});
        m.host_experts =
            ops::CpuMoeExpertsView{bind_weight_bank(gu_p, gu_lay), bind_weight_bank(dn_p, dn_lay)};
        m.device_experts.count          = l_cnt;
        m.device_experts.gate_up.format = gu_p.geometry.format;
        m.device_experts.gate_up.layout = gu_p.geometry.layout;
        m.device_experts.down.format    = dn_p.geometry.format;
        m.device_experts.down.layout    = dn_p.geometry.layout;
    }
    return m;
}

std::vector<std::byte> read_resource_bytes(const artifact::Reader& reader, std::string_view comp,
                                           std::string_view role) {
    const auto& dir = reader.directory();
    auto cit        = dir.components.find(comp);
    if (cit == dir.components.end()) { return {}; }
    auto rit = cit->second.resources.find(role);
    if (rit == cit->second.resources.end()) { return {}; }
    return reader.read_object(rit->second);
}

std::string read_resource_string(const artifact::Reader& reader, std::string_view comp,
                                 std::string_view role) {
    const auto bytes = read_resource_bytes(reader, comp, role);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

} // namespace

EmbeddedResources load_embedded_resources(const artifact::Reader& reader) {
    EmbeddedResources r{};
    r.tokenizer_json         = read_resource_string(reader, "text", "tokenizer.json");
    r.tokenizer_config_json  = read_resource_string(reader, "text", "tokenizer_config.json");
    r.chat_template_jinja    = read_resource_string(reader, "text", "chat_template.jinja");
    r.generation_config_json = read_resource_string(reader, "text", "generation_config.json");
    r.ple_hash_controls      = read_resource_bytes(reader, "text", "ple_hash_controls");
    return r;
}

Qwen4Weights load_weights(const artifact::Reader& reader, const Qwen4Config& cfg,
                          const model::ExecutionTopology& topo, model::RankId rank,
                          std::int32_t device_id, const ExecutionView& upload_exec,
                          const Qwen4LoadOptions& opts, const ple::LookupParameters* ple_params,
                          const artifact::MaterializeOptions& mat_opts) {
    const auto& tc   = cfg.text;
    const auto& c    = topo.rank(rank);
    const auto range = resolve_stage_range(topo, c.pp.rank, tc.num_hidden_layers);

    Qwen4ShardingPlan plan = build_sharding_plan(reader, cfg, topo, opts);

    Qwen4Weights out{};
    out.stage_layer_begin = range.begin;
    out.stage_layer_end   = range.end;
    out.owns_ple_layer    = tc.ple.has_value() && range.contains(tc.ple->layer);
    out.resources         = load_embedded_resources(reader);

    out.device_loader.load(reader, topo, rank, plan.device_specs, MemoryKind::Device, device_id,
                           &upload_exec, artifact::HostAccess::CpuOnly, mat_opts,
                           &plan.device_composites);

    if (opts.offload_moe_experts && !plan.host_expert_specs.empty()) {
        out.host_expert_loader.load(reader, topo, rank, plan.host_expert_specs, MemoryKind::Cpu, -1,
                                    &upload_exec, artifact::HostAccess::DeviceTransfer, {},
                                    &plan.host_expert_composites);
    }

    artifact::Binder binder(reader);

    // 1. Token Embedding & Terminal HC + Output Head
    if (out.device_loader.owns("text/token_embedding")) {
        out.owns_embedding        = true;
        out.token_embedding       = out.device_loader.bind_weight("text/token_embedding");
        out.draft_token_embedding = out.token_embedding;
        const auto& a             = out.device_loader.assignment("text/token_embedding");
        if (!a.axis_slices.empty()) {
            out.vocab_shard_begin = static_cast<std::int32_t>(a.axis_slices[0].begin);
            out.vocab_shard_rows  = static_cast<std::int32_t>(a.axis_slices[0].size());
        } else {
            out.vocab_shard_begin = 0;
            out.vocab_shard_rows  = static_cast<std::int32_t>(tc.vocab_size);
        }
    }
    if (out.device_loader.owns("text/final_hc/norm")) {
        out.owns_lm_head = true;
        out.final_hc     = bind_final_hc(reader, binder, out.device_loader, "text/final_hc/");
        out.output_head  = bind_proj(reader, binder, out.device_loader, "text/output_head",
                                     "text/output_head", "text/final_hidden");
        const auto& a    = out.device_loader.assignment("text/output_head");
        if (!a.axis_slices.empty()) {
            out.vocab_shard_begin = static_cast<std::int32_t>(a.axis_slices[0].begin);
            out.vocab_shard_rows  = static_cast<std::int32_t>(a.axis_slices[0].size());
        } else {
            out.vocab_shard_begin = 0;
            out.vocab_shard_rows  = static_cast<std::int32_t>(tc.vocab_size);
        }
    }
    if (!out.owns_embedding && out.device_loader.owns("draft/token_embedding")) {
        out.draft_token_embedding = out.device_loader.bind_weight("draft/token_embedding");
    }

    // 2. Local Stage Backbone Layers
    out.layers.resize(range.end - range.begin);
    for (std::uint32_t l = range.begin; l < range.end; ++l) {
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        auto& lw            = out.layers[l - range.begin];
        const auto& lay     = plan.text_layer_layouts[l];
        lw.global_layer_idx = l;
        lw.kind             = tc.layer_types[l];
        lw.attention_hc =
            bind_hc(reader, binder, out.device_loader, tc, p + "attention_hc/", lay.attn_hc_fused);

        if (lw.kind == MixerKind::Gdn) {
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
            lw.qsa = bind_qsa(reader, binder, out.device_loader, tc, topo, p, lay);
        }

        // PLE layer projection/conv/norm weights (+ Device PLE table shards if active)
        if (tc.ple.has_value() && tc.ple->layer == l) {
            const std::string pp = p + "ple/";
            auto& pw             = out.ple;
            pw.loaded            = true;
            pw.kv_fused          = plan.ple_kv_fused;
            pw.layer_idx         = l;
            if (plan.ple_kv_fused) {
                const std::string sk = pp + "key", sv = pp + "value";
                pw.key_value = bind_fused_proj(reader, binder, out.device_loader, pp + "key_value",
                                               {sk, sv});
                const auto km = resolve_use_meta(reader, binder, sk);
                const auto vm = resolve_use_meta(reader, binder, sv);
                pw.key.weight = out.device_loader.bind_weight_row_slice(
                    pp + "key_value", 0U, tc.residual_width(),
                    km.input_scale != 0.0F ? km.input_scale : pw.key_value.weight.input_scale);
                pw.key.policy   = km.found ? km.policy : pw.key_value.policy;
                pw.value.weight = out.device_loader.bind_weight_row_slice(
                    pp + "key_value", tc.residual_width(), tc.hidden_size,
                    vm.input_scale != 0.0F ? vm.input_scale : pw.key_value.weight.input_scale);
                pw.value.policy = vm.found ? vm.policy : pw.key_value.policy;
            } else {
                pw.key   = bind_proj(reader, binder, out.device_loader, pp + "key", pp + "key");
                pw.value = bind_proj(reader, binder, out.device_loader, pp + "value", pp + "value");
            }
            pw.norm_key    = out.device_loader.bind_tensor(pp + "norm_key");
            pw.norm_query  = out.device_loader.bind_tensor(pp + "norm_query");
            pw.norm_conv   = out.device_loader.bind_tensor(pp + "norm_conv");
            pw.convolution = out.device_loader.bind_tensor(pp + "convolution");

            if (opts.load_device_ple && opts.ple_device_shards.owns_ple_layer) {
                if (ple_params == nullptr) {
                    throw std::invalid_argument(
                        "qwen4::load_weights: ple_params required when load_device_ple == true");
                }
                const std::uint32_t s_beg = opts.ple_device_shards.shard_begin;
                const std::uint32_t s_end = opts.ple_device_shards.shard_end;
                if (s_beg > s_end || s_end > ple_params->shards.size()) {
                    throw std::out_of_range(
                        "qwen4::load_weights: PLE device shard range exceeds table shard count");
                }
                const std::uint32_t count = s_end - s_beg;
                pw.device_shards.reserve(count);

                std::vector<Nf4Bf16Lut> host_luts;
                const bool is_nf4 = (ple_params->format == QType::NF4_G16_E4M3FN);
                if (is_nf4 && count > 0U) {
                    host_luts.reserve(count);
                    for (std::uint32_t s = s_beg; s < s_end; ++s) {
                        host_luts.push_back(make_nf4_bf16_lut(ple_params->shards[s].divisor));
                    }
                    const std::size_t lut_bytes = host_luts.size() * sizeof(Nf4Bf16Lut);
                    pw.nf4_luts_dev             = DeviceBuffer(device_id, lut_bytes);
                    copy_bytes(pw.nf4_luts_dev.span(),
                               ConstMemorySpan(reinterpret_cast<const std::byte*>(host_luts.data()),
                                               lut_bytes, MemoryKind::Cpu),
                               upload_exec);
                }

                for (std::uint32_t idx = 0; idx < count; ++idx) {
                    const std::uint32_t s  = s_beg + idx;
                    const std::string skey = pp + "table/" + std::to_string(s);
                    const auto& meta       = ple_params->shards[s];
                    const auto& parent     = out.device_loader.parent(skey);

                    Tensor lut_tensor{};
                    if (is_nf4) {
                        const auto lut_span = pw.nf4_luts_dev.span().subspan(
                            static_cast<std::size_t>(idx) * sizeof(Nf4Bf16Lut), sizeof(Nf4Bf16Lut));
                        lut_tensor = Tensor(lut_span, DType::BF16, {16, 128});
                    }

                    pw.device_shards.push_back(ops::PleTableShard{
                        .format         = meta.geometry.format,
                        .layout         = meta.geometry.layout,
                        .data           = MemorySpan(const_cast<std::byte*>(parent.data),
                                                     static_cast<std::size_t>(parent.geometry.bytes),
                                                     parent.memory_kind, parent.device_id),
                        .nf4_decode_lut = lut_tensor,
                        .row_begin      = meta.row_begin,
                        .rows           = meta.rows,
                        .width          = ple_params->row_width,
                    });
                }
            }
        }

        lw.ffn_hc = bind_hc(reader, binder, out.device_loader, tc,
                            p + (tc.is_moe ? "moe_hc/" : "ffn_hc/"), lay.ffn_hc_fused);
        if (!tc.is_moe) {
            lw.dense = bind_dense_ffn(reader, binder, out.device_loader, p);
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

    // 4. Optional Full-Vocab Proposal Head (indexed == false)
    if (opts.load_proposal && tc.has_proposal_head && out.device_loader.owns("proposal/head")) {
        out.proposal.loaded  = true;
        out.proposal.indexed = false;
        out.proposal.head =
            bind_proj(reader, binder, out.device_loader, "proposal/head", "proposal/head");
    }

    // 5. Optional MTP
    if (opts.load_mtp && cfg.mtp.present && out.device_loader.owns("mtp/pre_fc_embedding_norm")) {
        auto& m                  = out.mtp;
        m.loaded                 = true;
        m.pre_fc_embedding_norm  = out.device_loader.bind_tensor("mtp/pre_fc_embedding_norm");
        m.pre_fc_hidden_norm     = out.device_loader.bind_tensor("mtp/pre_fc_hidden_norm");
        m.fc_embedding =
            bind_proj(reader, binder, out.device_loader, "mtp/fc_embedding", "mtp/fc_embedding");
        m.fc_hidden =
            bind_proj(reader, binder, out.device_loader, "mtp/fc_hidden", "mtp/fc_hidden");
        const std::string mp = "mtp/layers/0/";
        m.attention_hc       = bind_hc(reader, binder, out.device_loader, tc, mp + "attention_hc/",
                                       plan.mtp_layout.attn_hc_fused);
        m.qsa      = bind_qsa(reader, binder, out.device_loader, tc, topo, mp, plan.mtp_layout);
        m.ffn_hc   = bind_hc(reader, binder, out.device_loader, tc,
                             mp + (tc.is_moe ? "moe_hc/" : "ffn_hc/"), plan.mtp_layout.ffn_hc_fused);
        if (!tc.is_moe) {
            m.dense = bind_dense_ffn(reader, binder, out.device_loader, mp);
        } else {
            m.moe = bind_moe_ffn(reader, binder, out.device_loader, out.host_expert_loader, mp,
                                 /*offload_experts=*/false);
        }
        m.final_hc = bind_final_hc(reader, binder, out.device_loader, "mtp/final_hc/");
    }

    // 6. Optional Causal DFlash2
    if (opts.load_dflash && cfg.dflash.present &&
        out.device_loader.owns(cfg.dflash.binding_prefix + "/feature_projection")) {
        const auto& df          = cfg.dflash;
        const std::string& pref = df.binding_prefix;
        auto& dw                = out.dflash;
        dw.loaded               = true;
        dw.is_v2                = df.is_v2;
        dw.feature_projection   = bind_proj(reader, binder, out.device_loader,
                                            pref + "/feature_projection",
                                            pref + "/feature_projection");
        dw.context_norm = out.device_loader.bind_tensor(pref + "/context_norm");
        dw.final_norm   = out.device_loader.bind_tensor(pref + "/final_norm");

        const std::uint64_t l_hq = (df.num_attention_heads / topo.config.tp_size) * df.head_dim;
        const std::uint64_t l_hk = (df.num_key_value_heads / topo.config.tp_size) * df.head_dim;

        dw.layers.resize(df.num_hidden_layers);
        for (std::uint32_t l = 0; l < df.num_hidden_layers; ++l) {
            const std::string lp   = pref + "/layers/" + std::to_string(l) + "/";
            auto& dl               = dw.layers[l];
            dl.kind                = df.layer_types[l];
            dl.input_norm          = out.device_loader.bind_tensor(lp + "input_norm");
            dl.post_attention_norm = out.device_loader.bind_tensor(lp + "post_attention_norm");
            const std::string dq = lp + "attention/query", dk = lp + "attention/key",
                              dv = lp + "attention/value";
            dl.qkv = bind_fused_proj(reader, binder, out.device_loader, lp + "attention/qkv",
                                     {dq, dk, dv});
            const auto ck_meta = resolve_use_meta(reader, binder, lp + "attention/context_key",
                                                  pref + "/context_input");
            const auto cv_meta = resolve_use_meta(reader, binder, lp + "attention/context_value",
                                                  pref + "/context_input");
            const float ck_scale =
                ck_meta.input_scale != 0.0F ? ck_meta.input_scale : dl.qkv.weight.input_scale;
            const float cv_scale =
                cv_meta.input_scale != 0.0F ? cv_meta.input_scale : dl.qkv.weight.input_scale;
            dl.context_k =
                out.device_loader.bind_weight_row_slice(lp + "attention/qkv", l_hq, l_hk, ck_scale);
            dl.context_v = out.device_loader.bind_weight_row_slice(
                lp + "attention/qkv", l_hq + l_hk, l_hk, cv_scale);
            if (ck_meta.found) { dl.qkv.policy = stricter_policy(dl.qkv.policy, ck_meta.policy); }
            if (cv_meta.found) { dl.qkv.policy = stricter_policy(dl.qkv.policy, cv_meta.policy); }
            dl.query_norm = out.device_loader.bind_tensor(lp + "attention/query_norm");
            dl.key_norm   = out.device_loader.bind_tensor(lp + "attention/key_norm");
            dl.output     = bind_proj(reader, binder, out.device_loader, lp + "attention/output",
                                      lp + "attention/output");
            const std::string dmg = lp + "mlp/gate", dmu = lp + "mlp/up";
            dl.mlp.gate_up = bind_fused_proj(reader, binder, out.device_loader, lp + "mlp/gate_up",
                                             {dmg, dmu});
            dl.mlp.down =
                bind_proj(reader, binder, out.device_loader, lp + "mlp/down", lp + "mlp/down");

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

} // namespace ninfer::models::qwen4
