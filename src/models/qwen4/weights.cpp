#include "qwen4/weights.h"

#include "common/qwen/tokenizer.h"
#include "ninfer/artifact/binder.h"
#include "ninfer/core/device.h"
#include "ninfer/core/nf4.h"
#include "ninfer/core/transfer.h"
#include "ninfer/text/tokenizer.h"

#include <algorithm>
#include <bit>
#include <cmath>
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

enum class ScaleOp { None, Divide, Multiply };

struct UseMeta {
    ops::ActivationPolicy policy;
    ScaleOp op = ScaleOp::None;
    std::vector<float> scales;

    float scalar() const { return scales.size() == 1 ? scales.front() : 0.F; }
};

UseMeta resolve_use(artifact::Binder& binder, const std::string& parameter,
                    const std::string& input, std::uint32_t matrices = 1) {
    const auto& use  = binder.use(parameter, input);
    const auto label = parameter + "@" + input;
    if (!use.activation_policy) throw std::invalid_argument(label + ": missing activation policy");

    UseMeta meta{};
    switch (*use.activation_policy) {
    case artifact::ActivationPolicy::A16Only:
        meta.policy = ops::ActivationPolicy::A16Only;
        break;
    case artifact::ActivationPolicy::AllowA8:
        meta.policy = ops::ActivationPolicy::AllowA8;
        break;
    case artifact::ActivationPolicy::AllowA4:
        meta.policy = ops::ActivationPolicy::AllowA4;
        break;
    }
    for (const auto& [role, binding] : use.auxiliaries) {
        if (meta.op != ScaleOp::None)
            throw std::invalid_argument(label + ": duplicate calibration");
        if (role == "activation_input_multiplier")
            meta.op = ScaleOp::Multiply;
        else if (role == "activation_input_divisor")
            meta.op = ScaleOp::Divide;
        else
            throw std::invalid_argument(label + ": unknown auxiliary " + role);
        if (binding.elements != 1 && binding.elements != matrices)
            throw std::invalid_argument(label +
                                        ": expected a scalar or one scale per logical matrix");
        const auto words = binder.values(binding, QType::FP32);
        for (std::size_t i = 0; i < words.elements; ++i) {
            const float raw =
                std::bit_cast<float>(artifact::read_u32_le(words.data.data() + 4 * i));
            if (!std::isfinite(raw) || raw <= 0.0F)
                throw std::invalid_argument(label +
                                            ": activation scale must be finite and positive");
            // L1 NVFP4/NVFP4_MUL kernels consume activation quantization divisors uniformly.
            const float value = (meta.op == ScaleOp::Multiply) ? (1.0F / raw) : raw;
            if (!std::isfinite(value) || value <= 0.0F)
                throw std::invalid_argument(label +
                                            ": inverted activation scale must be finite and positive");
            meta.scales.push_back(value);
        }
    }
    const auto& reader = binder.reader();
    const auto format =
        reader.geometry(reader.directory().bindings.at(parameter).parts.front().object).format;
    if (meta.op == ScaleOp::None && meta.policy == ops::ActivationPolicy::AllowA4)
        throw std::invalid_argument(label + ": missing A4 calibration");
    if ((format == QType::NVFP4 && meta.op == ScaleOp::Multiply) ||
        (format == QType::NVFP4_MUL && meta.op == ScaleOp::Divide))
        throw std::invalid_argument(label + ": calibration operation differs from weight format");
    return meta;
}

// A single activation packet must obey all consumers. Compare broadcast values
// before retaining the most specific representation in logical expert order.
UseMeta fused_use(artifact::Binder& binder, std::initializer_list<std::string> parameters,
                  const std::string& input, std::uint32_t matrices = 1) {
    auto it     = parameters.begin();
    auto result = resolve_use(binder, *it++, input, matrices);
    for (; it != parameters.end(); ++it) {
        auto next     = resolve_use(binder, *it, input, matrices);
        result.policy = std::min(result.policy, next.policy);
        if (result.op != next.op)
            throw std::invalid_argument(*it + "@" + input + ": incompatible fused calibration");
        if (next.scales.size() > result.scales.size()) result.scales.swap(next.scales);
        for (std::size_t i = 0; i < result.scales.size(); ++i) {
            if (result.scales[i] != next.scales[next.scales.size() == 1 ? 0 : i])
                throw std::invalid_argument(*it + "@" + input +
                                            ": unequal fused activation scales");
        }
    }
    return result;
}

ProjWeight projection(const common::ParallelWeightLoader& loader, const std::string& name,
                      const UseMeta& meta) {
    return {loader.bind_weight(name, meta.scalar()), meta.policy};
}

ProjWeight bind_proj(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                     const std::string& parameter, const std::string& input) {
    return projection(loader, parameter, resolve_use(binder, parameter, input));
}

void require_shared(const artifact::Reader& reader, const std::string& alias,
                    const std::string& source) {
    const auto& bindings = reader.directory().bindings;
    const auto it        = bindings.find(alias);
    if (it == bindings.end() || !std::ranges::equal(it->second.parts, bindings.at(source).parts,
                                                    [](const auto& a, const auto& b) {
                                                        return a.object == b.object &&
                                                               a.begin == b.begin && a.end == b.end;
                                                    })) {
        throw std::invalid_argument(alias + " must share storage with " + source);
    }
}

ProjWeight bind_draft_head(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                           const std::string& component, bool dedicated) {
    const auto alias = component + "/output_head";
    const auto input = component + "/final_hidden";
    require_shared(binder.reader(), alias, "text/output_head");
    if (dedicated) return bind_proj(binder, loader, "proposal/head", input);
    return projection(loader, "text/output_head", resolve_use(binder, alias, input));
}

HcWeights bind_hc(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                  const TextConfig& tc, const std::string& p, bool fused) {
    HcWeights out{};
    out.norm          = loader.bind_tensor(p + "norm");
    const auto down   = resolve_use(binder, p + "down", p + "normalized_streams");
    const auto inject = resolve_use(binder, p + "inject", p + "normalized_streams");
    const auto up     = resolve_use(binder, p + "up", p + "lowrank_activation");
    if (fused) {
        const auto di = p + "down_inject";
        out.mix.down  = loader.bind_weight_row_slice(di, 0U, tc.hc.lowrank, down.scalar());
        out.mix.inject =
            loader.bind_weight_row_slice(di, tc.hc.lowrank, tc.hc.streams, inject.scalar());
    } else {
        out.mix.down   = loader.bind_weight(p + "down", down.scalar());
        out.mix.inject = loader.bind_weight(p + "inject", inject.scalar());
    }
    out.mix.up = loader.bind_weight(p + "up", up.scalar());
    // BF16 inject always consumes unquantized BF16 activations (before FP8 A8 encoding in
    // hc_mix_fp8), so its A16Only use must not downgrade FP8 down/up from AllowA8.
    const bool fp8_down_up = (out.mix.down.qtype == QType::FP8_E4M3FN_ROW_BF16 &&
                              out.mix.up.qtype == QType::FP8_E4M3FN_ROW_BF16);
    out.policy = (fp8_down_up && out.mix.inject.qtype == QType::BF16)
                     ? std::min(down.policy, up.policy)
                     : std::min({down.policy, up.policy, inject.policy});
    return out;
}

HcFinalWeights bind_final_hc(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                             const std::string& p) {
    HcFinalWeights out{};
    out.norm        = loader.bind_tensor(p + "norm");
    const auto down = bind_proj(binder, loader, p + "down", p + "normalized_streams");
    const auto up   = bind_proj(binder, loader, p + "up", p + "lowrank_activation");
    out.policy      = std::min(down.policy, up.policy);
    out.mix.down    = down.weight;
    out.mix.up      = up.weight;
    return out;
}

QsaLayerWeights bind_qsa(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                         const TextConfig& tc, const model::ExecutionTopology& topo,
                         const std::string& p, const LayerProjectionLayout& lay) {
    QsaLayerWeights q{};
    q.packing = lay.qsa_packing;
    const auto input = p + "attention_input", a = p + "attention/";
    const auto k = a + "key", v = a + "value", ik = a + "index_key", query = a + "query",
               gate = a + "output_gate", iq = a + "index_query";
    if (q.packing == QsaProjPacking::Fused6Way) {
        const auto kv_tp =
            std::max(1U, topo.config.resolved_attn_tp() / std::max(1U, topo.config.dcp_size));
        const auto kv   = std::max(1U, tc.qsa.kv_heads / kv_tp) * std::uint64_t{tc.qsa.head_dim};
        const auto name = a + "qsa_fused6";
        q.proj0 = projection(loader, name, fused_use(binder, {k, v, ik, query, gate, iq}, input));
        const auto hist   = fused_use(binder, {k, v, ik}, input);
        q.history_kv_proj = {loader.bind_weight_row_slice(
                                 name, 0U, 2 * kv + tc.qsa.index_key_width(), hist.scalar()),
                             hist.policy};
    } else if (q.packing == QsaProjPacking::Split2And4) {
        q.proj0 = projection(loader, a + "q_gate", fused_use(binder, {query, gate}, input));
        q.proj1 = projection(loader, a + "kv_index", fused_use(binder, {k, v, ik, iq}, input));
        q.history_kv_proj = q.proj1;
    } else {
        q.q_proj  = bind_proj(binder, loader, query, input);
        q.g_proj  = bind_proj(binder, loader, gate, input);
        q.k_proj  = bind_proj(binder, loader, k, input);
        q.v_proj  = bind_proj(binder, loader, v, input);
        q.iq_proj = bind_proj(binder, loader, iq, input);
        q.ik_proj = bind_proj(binder, loader, ik, input);
    }
    q.query_norm       = loader.bind_tensor(a + "query_norm");
    q.key_norm         = loader.bind_tensor(a + "key_norm");
    q.index_query_norm = loader.bind_tensor(a + "index_query_norm");
    q.index_key_norm   = loader.bind_tensor(a + "index_key_norm");
    q.output           = bind_proj(binder, loader, a + "output", a + "gated_output");
    return q;
}

DenseMlpWeights bind_dense_ffn(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                               const std::string& p) {
    DenseMlpWeights m{};
    m.gate_up = projection(loader, p + "ffn/gate_up",
                           fused_use(binder, {p + "ffn/gate", p + "ffn/up"}, p + "ffn_input"));
    m.down    = bind_proj(binder, loader, p + "ffn/down", p + "ffn/product");
    return m;
}

MoeFfnWeights bind_moe_ffn(artifact::Binder& binder, Qwen4Weights& weights, const std::string& p,
                           bool offload_experts, std::uint32_t experts, const ExecutionView& exec) {
    auto& dev_loader  = weights.device_loader;
    auto& host_loader = weights.host_expert_loader;
    const auto input = p + "moe_input", shared = p + "moe/shared/", bank = p + "moe/experts/";
    MoeFfnWeights m{};
    const auto control = fused_use(binder, {p + "moe/router", p + "moe/shared_score"}, input);
    m.control          = dev_loader.bind_weight(p + "moe/control", control.scalar());
    m.shared_gate_up   = projection(dev_loader, shared + "gate_up",
                                    fused_use(binder, {shared + "gate", shared + "up"}, input));
    m.shared_down      = bind_proj(binder, dev_loader, shared + "down", shared + "product");

    const auto gu    = fused_use(binder, {bank + "gate", bank + "up"}, input, experts);
    const auto dn    = resolve_use(binder, bank + "down", bank + "product", experts);
    m.gate_up_policy = gu.policy;
    m.down_policy    = dn.policy;
    // The cache and EP remap weights to slots. Calibration stays indexed by
    // global logical expert id and is owned by the model for every dispatch.
    const auto bind_scales = [&](const UseMeta& meta, float& scalar, const float*& values,
                                 std::uint32_t& count) {
        scalar = meta.scalar();
        values = nullptr;
        count  = 0;
        if (meta.scales.size() <= 1) { return; }
        if (std::ranges::all_of(meta.scales,
                                [&](float value) { return value == meta.scales.front(); })) {
            scalar = meta.scales.front();
            return;
        }
        auto& storage = weights.expert_scales.emplace_back(exec.device_id(),
                                                           meta.scales.size() * sizeof(float));
        copy_bytes(storage.span(),
                   {reinterpret_cast<const std::byte*>(meta.scales.data()), storage.size(),
                    MemoryKind::Cpu},
                   exec);
        values = reinterpret_cast<const float*>(storage.data());
        count  = experts;
    };
    auto& cal = m.calibration;
    bind_scales(gu, cal.gate_up_scalar, cal.gate_up_scales, cal.gate_up_count);
    bind_scales(dn, cal.down_scalar, cal.down_scales, cal.down_count);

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

std::shared_ptr<const text::Tokenizer> make_qwen4_tokenizer(const Qwen4Config& cfg,
                                                            const EmbeddedResources& resources) {
    const auto& config = resources.tokenizer_config_json;
    text::TokenizerResources input{resources.tokenizer_json, config};
    if (!cfg.text.is_exp_family || qwen::is_qwen4_protocol(config))
        input.visible_added_tokens = qwen::kVisibleMarkers;
    return std::make_shared<const text::Tokenizer>(input);
}

Qwen4Weights load_weights(const artifact::Reader& reader, const Qwen4Config& cfg,
                          const model::ExecutionTopology& topo, model::RankId rank,
                          std::int32_t device_id, const ExecutionView& upload_exec,
                          const Qwen4LoadOptions& opts, const ple::LookupParameters* ple_params,
                          const artifact::MaterializeOptions& mat_opts,
                          const artifact::Reader* ngram_reader) {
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

    if (opts.load_device_ple && opts.ple_device_shards.owns_ple_layer) {
        const artifact::Reader& effective_ngram_reader = ngram_reader ? *ngram_reader : reader;
        const auto ple_plan =
            build_ple_device_sharding_plan(effective_ngram_reader, cfg, opts);
        if (!ple_plan.device_specs.empty()) {
            out.ple_device_loader.load(effective_ngram_reader, topo, rank, ple_plan.device_specs,
                                       MemoryKind::Device, device_id, &upload_exec,
                                       artifact::HostAccess::CpuOnly, mat_opts,
                                       &ple_plan.device_composites);
        }
    }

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
        out.final_hc     = bind_final_hc(binder, out.device_loader, "text/final_hc/");
        out.output_head =
            bind_proj(binder, out.device_loader, "text/output_head", "text/final_hidden");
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
            bind_hc(binder, out.device_loader, tc, p + "attention_hc/", lay.attn_hc_fused);

        if (lw.kind == MixerKind::Gdn) {
            lw.gdn.single_parent = lay.gdn_single_parent;
            lw.gdn.ab_combined   = lay.gdn_ab_combined;
            const auto g = p + "gdn/", input = p + "attention_input";
            if (lay.gdn_single_parent) {
                lw.gdn.proj0 = projection(
                    out.device_loader, g + "qkvz",
                    fused_use(binder, {g + "query", g + "key", g + "value", g + "z"}, input));
            } else {
                lw.gdn.proj0 = projection(out.device_loader, g + "qk",
                                          fused_use(binder, {g + "query", g + "key"}, input));
                lw.gdn.proj1 = projection(out.device_loader, g + "vz",
                                          fused_use(binder, {g + "value", g + "z"}, input));
            }
            (void)resolve_use(binder, g + "a_projection", input);
            (void)resolve_use(binder, g + "b_projection", input);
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
                bind_proj(binder, out.device_loader, p + "gdn/output", g + "gated_output");
        } else {
            lw.qsa = bind_qsa(binder, out.device_loader, tc, topo, p, lay);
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
                const auto meta = fused_use(binder, {sk, sv}, pp + "embedding");
                pw.key_value    = projection(out.device_loader, pp + "key_value", meta);
                pw.key          = {out.device_loader.bind_weight_row_slice(
                              pp + "key_value", 0U, tc.residual_width(), meta.scalar()),
                                   meta.policy};
                pw.value        = {out.device_loader.bind_weight_row_slice(pp + "key_value",
                                                                           tc.residual_width(),
                                                                           tc.hidden_size, meta.scalar()),
                                   meta.policy};
            } else {
                pw.key   = bind_proj(binder, out.device_loader, pp + "key", pp + "embedding");
                pw.value = bind_proj(binder, out.device_loader, pp + "value", pp + "embedding");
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
                    const auto& parent     = out.ple_device_loader.parent(skey);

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

        lw.ffn_hc = bind_hc(binder, out.device_loader, tc, p + (tc.is_moe ? "moe_hc/" : "ffn_hc/"),
                            lay.ffn_hc_fused);
        if (!tc.is_moe) {
            lw.dense = bind_dense_ffn(binder, out.device_loader, p);
        } else {
            lw.moe =
                bind_moe_ffn(binder, out, p, opts.offload_moe_experts, tc.num_experts, upload_exec);
        }
    }

    // 3. Optional Vision
    if (opts.load_vision && cfg.vision.has_value() &&
        out.device_loader.owns("vision/patch_embedding")) {
        out.vision = qwen::vision::bind_vision_weights(reader, out.device_loader, *cfg.vision);
    }

    const bool dedicated = opts.load_proposal && tc.has_proposal_head;
    if (dedicated && out.owns_lm_head && !out.device_loader.owns("proposal/head")) {
        throw std::invalid_argument("Qwen4: missing dedicated proposal head");
    }

    // 5. Optional MTP
    if (opts.load_mtp && cfg.mtp.present && out.device_loader.owns("mtp/pre_fc_embedding_norm")) {
        auto& m                  = out.mtp;
        m.loaded                 = true;
        m.output_head            = bind_draft_head(binder, out.device_loader, "mtp", false);
        if (dedicated) {
            m.proposal.head   = bind_draft_head(binder, out.device_loader, "mtp", true);
            m.proposal.loaded = true;
        }
        m.pre_fc_embedding_norm  = out.device_loader.bind_tensor("mtp/pre_fc_embedding_norm");
        m.pre_fc_hidden_norm     = out.device_loader.bind_tensor("mtp/pre_fc_hidden_norm");
        m.fc_embedding =
            bind_proj(binder, out.device_loader, "mtp/fc_embedding", "mtp/normalized_embedding");
        m.fc_hidden =
            bind_proj(binder, out.device_loader, "mtp/fc_hidden", "mtp/normalized_hidden_streams");
        const std::string mp = "mtp/layers/0/";
        m.attention_hc       = bind_hc(binder, out.device_loader, tc, mp + "attention_hc/",
                                       plan.mtp_layout.attn_hc_fused);
        m.qsa                = bind_qsa(binder, out.device_loader, tc, topo, mp, plan.mtp_layout);
        m.ffn_hc = bind_hc(binder, out.device_loader, tc, mp + (tc.is_moe ? "moe_hc/" : "ffn_hc/"),
                           plan.mtp_layout.ffn_hc_fused);
        if (!tc.is_moe) {
            m.dense = bind_dense_ffn(binder, out.device_loader, mp);
        } else {
            m.moe = bind_moe_ffn(binder, out, mp, /*offload_experts=*/false, tc.num_experts,
                                 upload_exec);
        }
        m.final_hc = bind_final_hc(binder, out.device_loader, "mtp/final_hc/");
    }

    // 6. Optional Causal DFlash2
    if (opts.load_dflash && cfg.dflash.present &&
        out.device_loader.owns(cfg.dflash.binding_prefix + "/feature_projection")) {
        const auto& df          = cfg.dflash;
        const std::string& pref = df.binding_prefix;
        auto& dw                = out.dflash;
        dw.loaded               = true;
        dw.is_v2                = df.is_v2;
        if (dedicated) {
            out.dflash_proposal.head   = bind_draft_head(binder, out.device_loader, pref, true);
            out.dflash_proposal.loaded = true;
        } else {
            out.dflash_output_head = bind_draft_head(binder, out.device_loader, pref, false);
        }
        dw.feature_projection = bind_proj(binder, out.device_loader, pref + "/feature_projection",
                                          pref + "/target_features");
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
            dl.qkv               = projection(out.device_loader, lp + "attention/qkv",
                                              fused_use(binder, {dq, dk, dv}, lp + "query_projection_input"));
            const auto ck = lp + "attention/context_key", cv = lp + "attention/context_value";
            require_shared(reader, ck, dk);
            require_shared(reader, cv, dv);
            const auto key   = resolve_use(binder, ck, pref + "/context_input");
            const auto value = resolve_use(binder, cv, pref + "/context_input");
            dl.context_k = out.device_loader.bind_weight_row_slice(lp + "attention/qkv", l_hq, l_hk,
                                                                   key.scalar());
            dl.context_v = out.device_loader.bind_weight_row_slice(
                lp + "attention/qkv", l_hq + l_hk, l_hk, value.scalar());
            out.dflash_context_policies.push_back({key.policy, value.policy});
            dl.query_norm = out.device_loader.bind_tensor(lp + "attention/query_norm");
            dl.key_norm   = out.device_loader.bind_tensor(lp + "attention/key_norm");
            dl.output     = bind_proj(binder, out.device_loader, lp + "attention/output",
                                      lp + "attention_output");
            dl.mlp.gate_up =
                projection(out.device_loader, lp + "mlp/gate_up",
                           fused_use(binder, {lp + "mlp/gate", lp + "mlp/up"}, lp + "mlp_input"));
            dl.mlp.down = bind_proj(binder, out.device_loader, lp + "mlp/down", lp + "mlp_product");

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

} // namespace ninfer::models::qwen4
