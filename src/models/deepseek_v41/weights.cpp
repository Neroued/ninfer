#include "deepseek_v41/weights.h"

#include "ninfer/artifact/binder.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight_view.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::deepseek_v41 {
namespace {

std::vector<float> compute_layer_index_k_static_scales(const artifact::Reader& reader,
                                                       const DeepSeekV41Config& cfg) {
    const auto& dir  = reader.directory();
    const auto& csa2 = cfg.text.csa2;
    std::vector<float> per_layer(cfg.text.num_hidden_layers, 1.0F);
    std::vector<float> src_scales(cfg.text.num_hidden_layers, 1.0F);
    const double sqrt_di_sqrt2 =
        std::sqrt(static_cast<double>(csa2.index_head_dim)) * std::numbers::sqrt2;

    for (const std::uint32_t src_l : csa2.kv_source_layer_ids) {
        if (src_l >= cfg.text.num_hidden_layers) { continue; }
        const std::string param = "text/layers/" + std::to_string(src_l) + "/attn/indexer/k_norm";
        const auto it           = dir.bindings.find(param);
        if (it == dir.bindings.end() || it->second.parts.empty()) { continue; }
        const auto handle = it->second.parts.front().object;
        const auto& geom  = reader.geometry(handle);
        const auto bytes  = reader.read_object(handle);

        double max_gamma = 0.0;
        if (geom.format == QType::BF16) {
            const std::size_t n = bytes.size() / sizeof(std::uint16_t);
            for (std::size_t i = 0U; i < n; ++i) {
                std::uint16_t bits = 0U;
                std::memcpy(&bits, bytes.data() + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
                const float v = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
                if (std::isfinite(v)) { max_gamma = std::max(max_gamma, std::abs(static_cast<double>(v))); }
            }
        } else if (geom.format == QType::FP32) {
            const std::size_t n = bytes.size() / sizeof(float);
            for (std::size_t i = 0U; i < n; ++i) {
                float v = 0.0F;
                std::memcpy(&v, bytes.data() + i * sizeof(float), sizeof(float));
                if (std::isfinite(v)) { max_gamma = std::max(max_gamma, std::abs(static_cast<double>(v))); }
            }
        }
        // Strict upper bound |k_rot| <= max(|gamma|) * sqrt(Di) * sqrt(2) after RMSNorm + RoPE.
        // Pick smallest power-of-two s_L >= worst_abs / 448.0 so |k_rot / s_L| <= 448.0 ALWAYS
        // with zero mantissa rounding error in val / s_L.
        const double worst_abs = max_gamma * sqrt_di_sqrt2;
        const double needed    = std::max(worst_abs / 448.0, 1.0 / 1024.0);
        int exp                = 0;
        const double mant      = std::frexp(needed, &exp);
        const float s_l = (mant == 0.5) ? std::ldexp(1.0F, exp - 1) : std::ldexp(1.0F, exp);
        src_scales[src_l] = s_l;
    }

    for (std::uint32_t l = 0U; l < cfg.text.num_hidden_layers; ++l) {
        const std::uint32_t src_l =
            l < csa2.kv_source_for_layer.size() ? csa2.kv_source_for_layer[l] : UINT32_MAX;
        if (src_l != UINT32_MAX && src_l < src_scales.size()) {
            per_layer[l] = src_scales[src_l];
        }
    }
    return per_layer;
}

std::string read_optional_resource_text(const artifact::Reader& reader, std::string_view key) {
    const auto& dir = reader.directory();
    const auto cit  = dir.components.find("text");
    if (cit == dir.components.end()) { return {}; }
    const auto& refs = cit->second.resources;
    const auto it    = refs.find(std::string(key));
    if (it == refs.end()) { return {}; }
    const auto bytes = reader.read_object(it->second);
    return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

enum class ScaleOp : std::uint8_t { None, Divide, Multiply };

struct UseMeta {
    ops::ActivationPolicy policy = ops::ActivationPolicy::A16Only;
    ScaleOp op                   = ScaleOp::None;
    std::vector<float> scales;

    [[nodiscard]] float scalar() const noexcept { return scales.size() == 1U ? scales.front() : 0.0F; }
};

UseMeta resolve_use_optional(artifact::Binder& binder, const std::string& parameter,
                             const std::string& input, std::uint32_t matrices = 1U) {
    const auto& reader  = binder.reader();
    const auto& dir     = reader.directory();
    const bool declared = dir.uses.contains(std::pair{parameter, input});
    const auto format =
        reader.geometry(dir.bindings.at(parameter).parts.front().object).format;

    if (!declared) {
        // Fallback: if parameter has exactly one declared use under any input name, use it.
        const artifact::Use* sole = nullptr;
        std::size_t hits          = 0U;
        for (const auto& [k, u] : dir.uses) {
            (void)k;
            if (u.parameter == parameter) {
                sole = &u;
                ++hits;
            }
        }
        if (hits == 1U && sole != nullptr) {
            return resolve_use_optional(binder, parameter, sole->input, matrices);
        }
        if (format == QType::BF16 || format == QType::FP32 ||
            format == QType::EXL3_MUL1_B2 || format == QType::EXL3_MUL1_B3 ||
            format == QType::EXL3_MUL1_B4) {
            return {};
        }
        throw std::invalid_argument("deepseek_v41: missing activation policy use for " + parameter +
                                    "@" + input);
    }

    const auto& use  = binder.use(parameter, input);
    const auto label = parameter + "@" + input;
    UseMeta meta{};
    if (use.activation_policy) {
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
    }

    for (const auto& [role, binding] : use.auxiliaries) {
        if (meta.op != ScaleOp::None) {
            throw std::invalid_argument(label + ": duplicate activation calibration");
        }
        if (role == "activation_input_multiplier") {
            meta.op = ScaleOp::Multiply;
        } else if (role == "activation_input_divisor") {
            meta.op = ScaleOp::Divide;
        } else {
            throw std::invalid_argument(label + ": unknown auxiliary " + role);
        }
        if (binding.elements != 1U && binding.elements != matrices) {
            throw std::invalid_argument(label + ": invalid calibration element count");
        }
        const auto words = binder.values(binding, QType::FP32);
        meta.scales.reserve(words.elements);
        for (std::size_t i = 0; i < words.elements; ++i) {
            const float raw =
                std::bit_cast<float>(artifact::read_u32_le(words.data.data() + 4U * i));
            const float value = (meta.op == ScaleOp::Multiply) ? (1.0F / raw) : raw;
            if (!std::isfinite(value) || value <= 0.0F) {
                throw std::invalid_argument(label + ": non-positive/non-finite activation scale");
            }
            meta.scales.push_back(value);
        }
    }
    return meta;
}

UseMeta fused_use(artifact::Binder& binder, std::initializer_list<std::string> params,
                  std::uint32_t matrices = 1U) {
    UseMeta result{};
    bool first = true;
    for (const auto& p : params) {
        auto next = resolve_use_optional(binder, p, p + "/input", matrices);
        if (first) {
            result = std::move(next);
            first  = false;
        } else {
            result.policy = std::min(result.policy, next.policy);
        }
    }
    return result;
}

ProjWeight bind_proj(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                     const std::string& name, const std::string& input) {
    const auto meta = resolve_use_optional(binder, name, input);
    return {loader.bind_weight(name, meta.scalar()), meta.policy};
}

ProjWeight bind_proj(artifact::Binder& binder, const common::ParallelWeightLoader& loader,
                     const std::string& name) {
    return bind_proj(binder, loader, name, name + "/input");
}

MhcBlockWeights bind_mhc(const common::ParallelWeightLoader& loader, const std::string& p,
                         std::string_view kind) {
    const std::string hc = p + "hc_" + std::string(kind) + "_";
    MhcBlockWeights out{};
    out.pre.projection = loader.bind_weight(hc + "fn");
    out.pre.base       = loader.bind_tensor(hc + "base");
    out.pre.scale      = loader.bind_tensor(hc + "scale");
    out.pre.gamma      = loader.bind_tensor(p + std::string(kind) + "_norm");
    return out;
}

CompressorWeights bind_compressor(artifact::Binder& binder,
                                  const common::ParallelWeightLoader& loader,
                                  const std::string& p, std::uint32_t ratio, bool fused,
                                  bool wkv_before_gate) {
    CompressorWeights out{};
    out.present         = true;
    out.fused           = fused;
    out.wkv_before_gate = wkv_before_gate;
    const std::string cp = p + "attn/compressor/";
    if (ratio > 1U) {
        if (fused) {
            const auto meta = fused_use(binder, {cp + "wkv", cp + "wgate"});
            out.wkv_wgate   = {loader.bind_weight(cp + "wkv_wgate", meta.scalar()), meta.policy};
        } else {
            out.wkv   = bind_proj(binder, loader, cp + "wkv");
            out.wgate = bind_proj(binder, loader, cp + "wgate");
        }
    } else {
        out.wkv = bind_proj(binder, loader, cp + "wkv");
    }
    out.norm           = loader.bind_tensor(cp + "norm");
    out.indexer_wk     = bind_proj(binder, loader, p + "attn/indexer/wk");
    out.indexer_k_norm = loader.bind_tensor(p + "attn/indexer/k_norm");
    return out;
}

MoeFfnWeights bind_moe(artifact::Binder& binder, common::ParallelWeightLoader& dev_loader,
                       common::ParallelWeightLoader& host_loader, const std::string& p,
                       std::uint32_t num_experts, std::uint32_t top_k, bool has_bias_vl,
                       bool split_gate_up_experts, bool offloaded, common::EplbLoadPlan* eplb) {
    const std::string f = p + "ffn/";
    MoeFfnWeights out{};
    out.gate      = dev_loader.bind_weight(f + "gate");
    out.gate_bias = dev_loader.bind_tensor(f + "gate/bias");
    if (has_bias_vl) { out.gate_bias_vl = dev_loader.bind_tensor(f + "gate/bias_vl"); }

    // Shared expert
    const std::string sw1 = f + "shared_experts/w1";
    const std::string sw3 = f + "shared_experts/w3";
    const std::string sw2 = f + "shared_experts/w2";
    const auto sgu_meta   = fused_use(binder, {sw1, sw3});
    out.shared.gate_up    = {dev_loader.bind_weight(f + "shared_experts/gate_up", sgu_meta.scalar()),
                             sgu_meta.policy};
    out.shared.down       = bind_proj(binder, dev_loader, sw2);

    // Routed experts
    const std::string rw1 = f + "experts/w1";
    const std::string rw3 = f + "experts/w3";
    const std::string rw2 = f + "experts/w2";
    const std::string rgu = f + "experts/gate_up";
    const auto gu_meta    = fused_use(binder, {rw1, rw3}, num_experts);
    const auto dn_meta    = resolve_use_optional(binder, rw2, rw2 + "/input", num_experts);
    out.expert_gate_up_policy = gu_meta.policy;
    out.expert_down_policy    = dn_meta.policy;
    out.calibration.gate_up_scalar = gu_meta.scalar();
    out.calibration.down_scalar    = dn_meta.scalar();
    out.split_gate_up_experts = split_gate_up_experts;
    out.host_offloaded        = offloaded;

    if (offloaded) {
        if (split_gate_up_experts) {
            throw std::invalid_argument(
                "deepseek_v41: CPU host MoE offload is unsupported for 3-bank EXL3 experts");
        }
        const auto& gu_p = host_loader.parent(rgu);
        const auto& dn_p = host_loader.parent(rw2);
        const auto& gu_a = host_loader.assignment(rgu);
        const auto& dn_a = host_loader.assignment(rw2);
        out.host_experts.gate_up = bind_weight_bank(
            gu_p, describe_weight_bank(
                      gu_p.geometry,
                      {0U, static_cast<std::uint32_t>(gu_a.local_shape.at(0)),
                       gu_a.local_shape.at(1), gu_a.local_shape.at(1)}));
        out.host_experts.down = bind_weight_bank(
            dn_p, describe_weight_bank(
                      dn_p.geometry,
                      {0U, static_cast<std::uint32_t>(dn_a.local_shape.at(0)),
                       dn_a.local_shape.at(1), dn_a.local_shape.at(1)}));
        return out;
    }

    const std::optional<std::uint32_t> top_k_override =
        (eplb != nullptr && top_k != eplb->top_k) ? std::optional<std::uint32_t>{top_k}
                                                  : std::nullopt;
    if (split_gate_up_experts) {
        if (eplb != nullptr) {
            auto bank = dev_loader.bind_expert_bank_for_eplb(rw1, rw3, rw2, top_k);
            out.eplb.host                   = &eplb->host;
            out.eplb.layer_id               = static_cast<std::uint32_t>(eplb->layers.size());
            auto& reg                       = eplb->layers.emplace_back();
            reg.layer_id                    = out.eplb.layer_id;
            reg.top_k_override              = top_k_override;
            reg.signature                   = bank.signature;
            reg.slot_payload                = bank.slot_payload;
            reg.bank_view                   = bank.bank;
            reg.logical_to_physical_dev     = bank.logical_to_physical_dev;
            reg.initial_logical_to_physical = std::move(bank.initial_logical_to_physical);
            reg.ffn_spec.gate_up_policy     = out.expert_gate_up_policy;
            reg.ffn_spec.down_policy        = out.expert_down_policy;
            reg.ffn_spec.activation         = eplb->activation;
            reg.calibration                 = out.calibration;
            out.device_experts              = bank.bank;
        } else {
            out.device_experts = dev_loader.bind_expert_bank(rw1, rw3, rw2);
        }
    } else {
        out.device_experts = out.eplb.bind(eplb, dev_loader, rgu, rw2, out.expert_gate_up_policy,
                                           out.expert_down_policy, out.calibration, top_k_override);
    }
    return out;
}

} // namespace

std::vector<float> compute_yarn_inv_freq(const DeepSeekV41Config& cfg) {
    const auto& r           = cfg.text.rope;
    const std::int32_t dim  = static_cast<std::int32_t>(cfg.text.csa2.rope_head_dim);
    const std::int32_t half = dim / 2;
    const double base       = static_cast<double>(r.compress_rope_theta);
    const double orig       = static_cast<double>(r.original_seq_len);
    const double factor     = static_cast<double>(r.rope_factor);
    const double beta_fast  = static_cast<double>(r.beta_fast);
    const double beta_slow  = static_cast<double>(r.beta_slow);

    auto corrected_dim = [&](double rotations) {
        return static_cast<double>(dim) *
               std::log(orig / (rotations * 2.0 * std::numbers::pi_v<double>)) /
               (2.0 * std::log(base));
    };
    const double low   = std::max(std::floor(corrected_dim(beta_fast)), 0.0);
    const double high  = std::min(std::ceil(corrected_dim(beta_slow)), static_cast<double>(dim - 1));
    const double denom = std::max(high - low, 1e-3);

    std::vector<float> out(static_cast<std::size_t>(half), 0.0F);
    for (std::int32_t i = 0; i < half; ++i) {
        double freq = 1.0 / std::pow(base, static_cast<double>(2 * i) / static_cast<double>(dim));
        if (orig > 0.0 && factor > 1.0) {
            const double ramp   = std::clamp((static_cast<double>(i) - low) / denom, 0.0, 1.0);
            const double smooth = 1.0 - ramp;
            freq                = (freq / factor) * (1.0 - smooth) + freq * smooth;
        }
        out[static_cast<std::size_t>(i)] = static_cast<float>(freq);
    }
    return out;
}

std::unique_ptr<DeepSeekV41Weights>
load_weights(const artifact::Reader& reader, const DeepSeekV41Config& cfg,
             const model::ExecutionTopology& topo, model::RankId rank, std::int32_t device_id,
             const DeepSeekV41LoadOptions& opts, common::EplbLoadPlan* eplb,
             const ExecutionView* upload_exec) {
    auto plan = build_sharding_plan(reader, cfg, topo, opts);
    auto w    = std::make_unique<DeepSeekV41Weights>();

    const std::uint32_t extra_slots =
        eplb != nullptr ? eplb->extra_slots : opts.eplb_extra_slots;

    w->device_loader.load(reader, topo, rank, plan.device_specs, MemoryKind::Device, device_id,
                          upload_exec, artifact::HostAccess::CpuOnly, {}, &plan.device_composites,
                          extra_slots);
    if (!plan.host_expert_specs.empty()) {
        w->host_expert_loader.load(reader, topo, rank, plan.host_expert_specs, MemoryKind::Cpu, -1,
                                   nullptr, artifact::HostAccess::DeviceTransfer, {},
                                   &plan.host_expert_composites, 0U);
    }

    w->device_weight_bytes = w->device_loader.materialized().stats().device_capacity_bytes;
    w->host_weight_bytes   = plan.host_expert_specs.empty()
                                 ? 0U
                                 : w->host_expert_loader.materialized().stats().host_capacity_bytes;

    artifact::Binder binder(reader);
    const auto& rid          = topo.rank(rank);
    const std::int32_t hq_loc =
        static_cast<std::int32_t>(cfg.text.csa2.num_attention_heads / rid.tp.size);
    const std::int32_t dcp_size =
        static_cast<std::int32_t>(std::max<std::uint32_t>(1U, rid.dcp.size));
    const std::int32_t sink_loc_begin = static_cast<std::int32_t>(rid.tp.rank) * hq_loc;
    const std::int32_t sink_dcp_begin =
        static_cast<std::int32_t>(rid.tp.rank - rid.dcp.rank) * hq_loc;
    const std::int32_t hq_dcp = hq_loc * dcp_size;

    // 1. Root text weights
    if (w->device_loader.owns("text/token_embedding")) {
        w->owns_embedding  = true;
        w->token_embedding = w->device_loader.bind_weight("text/token_embedding");
    }
    if (plan.loads_output_head && w->device_loader.owns("text/output_head")) {
        w->owns_output_head = true;
        w->final_norm       = w->device_loader.bind_tensor("text/final_norm");
        w->output_head      = bind_proj(binder, w->device_loader, "text/output_head",
                                        "text/final_hidden");
        const auto& oa      = w->device_loader.assignment("text/output_head");
        if (!oa.axis_slices.empty()) {
            w->vocab_shard_begin = static_cast<std::int32_t>(oa.axis_slices.front().begin);
            w->vocab_shard_rows  = static_cast<std::int32_t>(oa.local_shape.at(0));
        } else {
            w->vocab_shard_begin = 0;
            w->vocab_shard_rows  = static_cast<std::int32_t>(cfg.text.vocab_size);
        }
    }
    if (plan.loads_proposal_head && w->device_loader.owns("proposal/head")) {
        w->proposal_head.loaded  = true;
        w->proposal_head.indexed = false;
        w->proposal_head.head =
            bind_proj(binder, w->device_loader, "proposal/head", "dspark/final_hidden");
    }

    // Stage-0 vision separator vectors
    if (plan.loads_vision && w->device_loader.owns("vision/image_start")) {
        w->vision_image_start   = w->device_loader.bind_tensor("vision/image_start");
        w->vision_image_newline = w->device_loader.bind_tensor("vision/image_newline");
        w->vision_image_end     = w->device_loader.bind_tensor("vision/image_end");
    }

    // 2. Main layers
    w->layers.resize(cfg.text.num_hidden_layers);
    for (std::uint32_t l = 0U; l < cfg.text.num_hidden_layers; ++l) {
        const auto& ml      = plan.main_layers[l];
        if (!ml.loaded) { continue; }
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        if (!w->device_loader.owns(p + "hc_attn_fn")) { continue; }

        auto& lw          = w->layers[l];
        lw.loaded         = true;
        lw.kv_bridge_only = ml.kv_bridge_only;
        lw.attn_mhc       = bind_mhc(w->device_loader, p, "attn");

        if (ml.kv_bridge_only) {
            lw.compressor = bind_compressor(binder, w->device_loader, p, cfg.text.csa2.ratio_for(l),
                                            ml.comp_fused, ml.comp_wkv_before_gate);
            continue;
        }

        lw.ffn_mhc         = bind_mhc(w->device_loader, p, "ffn");
        lw.wq_a_wkv_fused  = ml.wq_a_wkv_fused;
        lw.wq_a_before_wkv = ml.wq_a_before_wkv;
        if (ml.wq_a_wkv_fused) {
            const auto meta = fused_use(binder, {p + "attn/wq_a", p + "attn/wkv"});
            lw.wq_a_wkv     = {w->device_loader.bind_weight(p + "attn/wq_a_wkv", meta.scalar()),
                               meta.policy};
        } else {
            lw.wq_a = bind_proj(binder, w->device_loader, p + "attn/wq_a");
            lw.wkv  = bind_proj(binder, w->device_loader, p + "attn/wkv");
        }
        lw.q_norm    = w->device_loader.bind_tensor(p + "attn/q_norm");
        lw.kv_norm   = w->device_loader.bind_tensor(p + "attn/kv_norm");
        lw.wq_b          = bind_proj(binder, w->device_loader, p + "attn/wq_b");
        const Tensor full_sink = w->device_loader.bind_tensor(p + "attn/attn_sink");
        lw.attn_sink     = full_sink.slice(0, sink_loc_begin, hq_loc);
        lw.attn_sink_dcp = full_sink.slice(0, sink_dcp_begin, hq_dcp);
        lw.wo_a          = bind_proj(binder, w->device_loader, p + "attn/wo_a");
        lw.wo_b      = bind_proj(binder, w->device_loader, p + "attn/wo_b");

        if (cfg.text.csa2.is_kv_source[l]) {
            lw.compressor = bind_compressor(binder, w->device_loader, p, cfg.text.csa2.ratio_for(l),
                                            ml.comp_fused, ml.comp_wkv_before_gate);
        }
        if (cfg.text.csa2.is_index_source[l]) {
            lw.indexer.present      = true;
            lw.indexer.wq_b         = bind_proj(binder, w->device_loader, p + "attn/indexer/wq_b");
            lw.indexer.weights_proj =
                bind_proj(binder, w->device_loader, p + "attn/indexer/weights_proj");
        }
        if (ml.has_engram) {
            lw.engram.present     = true;
            lw.engram.engram_slot = *cfg.text.engram.slot_for_layer(l);
            lw.engram.wkv         = bind_proj(binder, w->device_loader, p + "engram/wkv");
            lw.engram.qk_weight   = w->device_loader.bind_tensor(p + "engram/qk_weight");
            if (ml.engram_device_table && w->device_loader.owns(p + "engram/embed")) {
                const auto& ep  = w->device_loader.parent(p + "engram/embed");
                const auto rows = static_cast<std::int32_t>(ep.geometry.shape.at(0));
                const auto rb   = static_cast<std::int32_t>(ep.geometry.row_bytes);
                lw.engram.device_embed = Tensor(const_cast<std::byte*>(ep.data), ep.memory_kind,
                                                ep.device_id, DType::U8, {rb, rows});
                w->device_engram_tables.push_back(lw.engram.device_embed);
            }
        }

        lw.moe = bind_moe(binder, w->device_loader, w->host_expert_loader, p,
                          cfg.text.moe.n_routed_experts, cfg.text.moe.n_activated_experts,
                          ml.has_bias_vl, ml.experts_split_gate_up, opts.offload_moe_experts, eplb);
    }

    // 3. DSpark layers
    if ((plan.loads_dspark_full || plan.loads_dspark_light) &&
        w->device_loader.owns("dspark/layers/0/main_proj")) {
        w->dspark.loaded         = true;
        w->dspark.light_swa_only = plan.loads_dspark_light;
        w->dspark.main_proj      = bind_proj(binder, w->device_loader, "dspark/layers/0/main_proj");
        w->dspark.main_norm      = w->device_loader.bind_tensor("dspark/layers/0/main_norm");
        w->dspark.layers.resize(cfg.dspark.num_layers);

        for (std::uint32_t d = 0U; d < cfg.dspark.num_layers; ++d) {
            const auto& dl      = plan.dspark_layers[d];
            auto& dw            = w->dspark.layers[d];
            const std::string p = "dspark/layers/" + std::to_string(d) + "/";
            dw.loaded           = true;
            dw.light_swa_only   = dl.light_swa_only;
            dw.attn_mhc         = bind_mhc(w->device_loader, p, "attn");
            dw.wkv              = bind_proj(binder, w->device_loader, p + "attn/wkv");
            dw.kv_norm          = w->device_loader.bind_tensor(p + "attn/kv_norm");

            if (!dl.light_swa_only) {
                dw.wq_a      = bind_proj(binder, w->device_loader, p + "attn/wq_a");
                dw.q_norm    = w->device_loader.bind_tensor(p + "attn/q_norm");
                dw.wq_b      = bind_proj(binder, w->device_loader, p + "attn/wq_b");
                dw.attn_sink = w->device_loader.bind_tensor(p + "attn/attn_sink")
                                   .slice(0, sink_loc_begin, hq_loc);
                dw.wo_a      = bind_proj(binder, w->device_loader, p + "attn/wo_a");
                dw.wo_b      = bind_proj(binder, w->device_loader, p + "attn/wo_b");
                dw.ffn_mhc   = bind_mhc(w->device_loader, p, "ffn");
                dw.moe       = bind_moe(binder, w->device_loader, w->host_expert_loader, p,
                                        cfg.dspark.n_routed_experts, cfg.dspark.n_activated_experts,
                                        false, dl.experts_split_gate_up, opts.offload_moe_experts,
                                        eplb);
            }
        }

        if (plan.loads_dspark_full) {
            const std::string plast =
                "dspark/layers/" + std::to_string(cfg.dspark.num_layers - 1U) + "/";
            w->dspark.final_norm   = w->device_loader.bind_tensor(plast + "norm");
            w->dspark.markov_embed = w->device_loader.bind_weight(plast + "markov_head/embed");
            w->dspark.markov_head  = w->device_loader.bind_weight(plast + "markov_head/head");
            if (plan.has_confidence_head && w->device_loader.owns(plast + "confidence_head/proj")) {
                w->dspark.confidence_proj =
                    w->device_loader.bind_tensor(plast + "confidence_head/proj");
            }
            if (w->proposal_head.loaded) {
                w->dspark.dspark_head = w->proposal_head.head;
            } else {
                w->dspark.dspark_head = w->output_head;
            }
        }
    }

    // 4. Vision encoder weights (producer (pp=0, tp=0, pcp=0) only)
    if (plan.loads_vision && w->device_loader.owns("vision/patch_embed/proj")) {
        DeepSeekVisionWeights vw{};
        vw.patch_embed      = bind_proj(binder, w->device_loader, "vision/patch_embed/proj");
        vw.patch_embed_bias = w->device_loader.bind_tensor("vision/patch_embed/proj/bias");
        vw.norm             = w->device_loader.bind_tensor("vision/norm");
        vw.blocks.resize(cfg.vision->num_hidden_layers);
        for (std::uint32_t i = 0U; i < cfg.vision->num_hidden_layers; ++i) {
            const std::string b = "vision/blocks/" + std::to_string(i) + "/";
            auto& blk           = vw.blocks[i];
            blk.norm1           = w->device_loader.bind_tensor(b + "norm1");
            blk.norm2           = w->device_loader.bind_tensor(b + "norm2");
            blk.wqkv            = bind_proj(binder, w->device_loader, b + "attn/wqkv");
            blk.wqkv_bias       = w->device_loader.bind_tensor(b + "attn/wqkv/bias");
            blk.wo              = bind_proj(binder, w->device_loader, b + "attn/wo");
            blk.wo_bias         = w->device_loader.bind_tensor(b + "attn/wo/bias");
            blk.mlp_w1          = bind_proj(binder, w->device_loader, b + "mlp/w1");
            blk.mlp_w2          = bind_proj(binder, w->device_loader, b + "mlp/w2");
        }
        vw.aligner_w1      = bind_proj(binder, w->device_loader, "vision/aligner/w1");
        vw.aligner_w1_bias = w->device_loader.bind_tensor("vision/aligner/w1/bias");
        vw.aligner_w2      = bind_proj(binder, w->device_loader, "vision/aligner/w2");
        vw.aligner_w2_bias = w->device_loader.bind_tensor("vision/aligner/w2/bias");
        w->vision          = std::move(vw);
    }

    // 5. Upload precomputed YaRN inv_freq FP32 [rope_head_dim / 2] to device and compute
    //    deterministic per-layer Fp8Static Indexer K scales from artifact k_norm weights.
    w->layer_index_k_static_scale = compute_layer_index_k_static_scales(reader, cfg);
    const auto inv_freq = compute_yarn_inv_freq(cfg);
    w->compress_rope_inv_freq_buf = DeviceBuffer(device_id, inv_freq.size() * sizeof(float));
    w->compress_rope_inv_freq_buf.copy_from_host(inv_freq.data(),
                                                 w->compress_rope_inv_freq_buf.size());
    w->compress_rope_inv_freq =
        Tensor(w->compress_rope_inv_freq_buf.span(), DType::FP32,
               {static_cast<std::int32_t>(inv_freq.size())});

    // 6. Optional embedded text resources (tokenizer, chat template, generation config)
    w->resources.tokenizer_json        = read_optional_resource_text(reader, "tokenizer.json");
    w->resources.tokenizer_config_json = read_optional_resource_text(reader, "tokenizer_config.json");
    w->resources.chat_template_jinja   = read_optional_resource_text(reader, "chat_template.jinja");
    // The upstream HF chat_template.jinja (ported from encoding/encoding.py) uses Python kwargs
    // unpacking (`**{...}`) and raw-message dict transforms incompatible with llama-jinja and
    // deepseek_frontend's preprocessed block layout; fall back cleanly to NInfer's built-in
    // tools/chat_templates/deepseek_v41.jinja when detected.
    if (w->resources.chat_template_jinja.find("**{") != std::string::npos) {
        w->resources.chat_template_jinja.clear();
    }
    w->resources.generation_config_json =
        read_optional_resource_text(reader, "generation_config.json");

    return w;
}

std::shared_ptr<const text::Tokenizer>
make_deepseek_v41_tokenizer(const EmbeddedTextResources& resources) {
    if (resources.tokenizer_json.empty()) { return nullptr; }
    static constexpr std::array<std::string_view, 2> kVisibleAddedTokens{
        "<think>",
        "</think>",
    };
    text::TokenizerResources tr{};
    tr.tokenizer_json        = resources.tokenizer_json;
    tr.tokenizer_config_json = resources.tokenizer_config_json;
    tr.visible_added_tokens  = kVisibleAddedTokens;
    return std::make_shared<text::Tokenizer>(tr);
}

} // namespace ninfer::models::deepseek_v41
