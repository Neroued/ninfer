#include "deepseek_v41/sharding.h"

#include "ninfer/core/weight_view.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::deepseek_v41 {
namespace {

bool has_binding(const artifact::Reader& reader, std::string_view name) {
    return reader.directory().bindings.contains(name);
}

const artifact::Binding& require_binding(const artifact::Reader& reader, std::string_view name) {
    const auto& bs = reader.directory().bindings;
    const auto it  = bs.find(name);
    if (it == bs.end() || it->second.parts.empty()) {
        throw artifact::ArtifactError("deepseek_v41: missing or empty binding " +
                                      std::string(name));
    }
    return it->second;
}

bool is_exl3_binding(const artifact::Reader& reader, std::string_view name) {
    const auto& b = require_binding(reader, name);
    const auto& g = reader.geometry(b.parts.front().object);
    return g.layout == QuantLayout::Exl3TileNMajor || g.layout == QuantLayout::Exl3TileKMajor;
}

model::ShardingRule stage_replicated(model::StageRole role, std::uint32_t layer = 0) {
    return model::ShardingRule{
        .kind       = model::ShardingKind::StageOwned,
        .inner_kind = model::ShardingKind::Replicated,
        .stage_role = role,
        .layer_idx  = layer,
    };
}

model::ShardingRule stage_row_sharded(model::StageRole role, model::ParallelAxis axis,
                                      std::uint32_t layer = 0, bool allow_uneven = false) {
    return model::ShardingRule{
        .kind              = model::ShardingKind::StageOwned,
        .axis              = axis,
        .inner_kind        = model::ShardingKind::RowSharded,
        .stage_role        = role,
        .layer_idx         = layer,
        .allow_uneven_tail = allow_uneven,
    };
}

model::ShardingRule stage_col_sharded(model::StageRole role, model::ParallelAxis axis,
                                      std::uint32_t layer = 0, bool allow_uneven = false) {
    return model::ShardingRule{
        .kind              = model::ShardingKind::StageOwned,
        .axis              = axis,
        .inner_kind        = model::ShardingKind::ColSharded,
        .stage_role        = role,
        .layer_idx         = layer,
        .allow_uneven_tail = allow_uneven,
    };
}

model::ShardingRule stage_fused_row_sharded(model::StageRole role, model::ParallelAxis axis,
                                            std::vector<std::uint64_t> segs,
                                            std::uint32_t layer = 0) {
    return model::ShardingRule{
        .kind           = model::ShardingKind::StageOwned,
        .axis           = axis,
        .inner_kind     = model::ShardingKind::FusedRowSharded,
        .stage_role     = role,
        .layer_idx      = layer,
        .fused_segments = std::move(segs),
    };
}

void add_spec(std::vector<model::WeightParamSpec>& list, std::string name,
              std::vector<std::uint64_t> shape, model::ShardingRule rule,
              WeightUsage usage = WeightUsage::DirectTensor,
              std::uint32_t row_slice_alignment = 0U) {
    model::WeightParamSpec s{};
    s.param_id            = static_cast<std::uint32_t>(list.size());
    s.name                = std::move(name);
    s.global_shape        = std::move(shape);
    s.rule                = std::move(rule);
    s.usage               = usage;
    s.row_slice_alignment = row_slice_alignment;
    list.push_back(std::move(s));
}

void coalesce_append_part(artifact::Binding& dst, const artifact::Part& p) {
    if (!dst.parts.empty() && dst.parts.back().object == p.object &&
        dst.parts.back().end == p.begin) {
        dst.parts.back().end = p.end;
    } else {
        dst.parts.push_back(p);
    }
    dst.elements += (p.end - p.begin);
}

void finalize_whole_object(const artifact::Reader& reader, artifact::Binding& b) {
    if (b.parts.size() == 1U) {
        const auto& g          = reader.geometry(b.parts[0].object);
        const auto total_elems = weight_element_count(g.shape);
        if (b.parts[0].begin == 0U && b.parts[0].end == total_elems) { b.whole_object = true; }
    }
}

bool detect_contiguous_pair(const artifact::Reader& reader, std::string_view a_name,
                            std::string_view b_name, bool& a_before_b) {
    const auto& ba = require_binding(reader, a_name);
    const auto& bb = require_binding(reader, b_name);
    if (ba.parts.size() != 1U || bb.parts.size() != 1U) { return false; }
    if (ba.parts[0].object != bb.parts[0].object) { return false; }
    if (ba.parts[0].end == bb.parts[0].begin) {
        a_before_b = true;
        return true;
    }
    if (bb.parts[0].end == ba.parts[0].begin) {
        a_before_b = false;
        return true;
    }
    return false;
}

artifact::Binding build_interleaved_expert_gate_up_binding(const artifact::Reader& reader,
                                                           std::string_view gate_name,
                                                           std::string_view up_name,
                                                           std::uint64_t E, std::uint64_t Ir,
                                                           std::uint64_t H) {
    const auto& gb                       = require_binding(reader, gate_name);
    const auto& ub                       = require_binding(reader, up_name);
    const std::uint64_t per_expert_elems = Ir * H;
    artifact::Binding merged{};

    if (gb.parts.size() == E && ub.parts.size() == E) {
        for (std::uint64_t e = 0; e < E; ++e) {
            if (gb.parts[e].end - gb.parts[e].begin != per_expert_elems ||
                ub.parts[e].end - ub.parts[e].begin != per_expert_elems) {
                throw artifact::ArtifactError("deepseek_v41: invalid gate/up matrix extent for " +
                                              std::string(gate_name) + " expert " +
                                              std::to_string(e));
            }
            coalesce_append_part(merged, gb.parts[e]);
            coalesce_append_part(merged, ub.parts[e]);
        }
    } else if (gb.parts.size() == 1U && ub.parts.size() == 1U &&
               gb.elements == E * per_expert_elems && ub.elements == E * per_expert_elems) {
        for (std::uint64_t e = 0; e < E; ++e) {
            coalesce_append_part(merged,
                                 artifact::Part{gb.parts[0].object,
                                                gb.parts[0].begin + e * per_expert_elems,
                                                gb.parts[0].begin + (e + 1U) * per_expert_elems});
            coalesce_append_part(merged,
                                 artifact::Part{ub.parts[0].object,
                                                ub.parts[0].begin + e * per_expert_elems,
                                                ub.parts[0].begin + (e + 1U) * per_expert_elems});
        }
    } else {
        throw artifact::ArtifactError("deepseek_v41: unsupported MoE gate/up part layout on " +
                                      std::string(gate_name));
    }

    finalize_whole_object(reader, merged);
    return merged;
}

void register_mhc_subblock(const TextConfig& tc, const std::string& p, std::string_view kind,
                           model::StageRole role, std::uint32_t layer_idx,
                           std::vector<model::WeightParamSpec>& dev_specs) {
    const std::uint64_t S    = tc.mhc.streams;
    const std::uint64_t H    = tc.hidden_size;
    const std::uint64_t rows = S * (S + 2U);
    const std::uint64_t cols = S * H;
    const std::string hc     = p + "hc_" + std::string(kind) + "_";
    add_spec(dev_specs, hc + "fn", {rows, cols}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, hc + "base", {rows}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, hc + "scale", {3U}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, p + std::string(kind) + "_norm", {H}, stage_replicated(role, layer_idx));
}

void register_moe_ffn(const artifact::Reader& reader, const TextConfig& tc,
                      const model::ExecutionTopology& topo, const std::string& prefix,
                      model::StageRole role, std::uint32_t layer_idx, std::uint32_t num_experts,
                      bool check_bias_vl, bool offload_experts,
                      bool& out_experts_split_gate_up, bool& out_has_bias_vl,
                      std::vector<model::WeightParamSpec>& dev_specs,
                      artifact::CompositeBindingMap& dev_comp,
                      std::vector<model::WeightParamSpec>& host_specs,
                      artifact::CompositeBindingMap& host_comp) {
    const std::uint64_t H       = tc.hidden_size;
    const std::uint64_t I       = tc.moe.moe_intermediate;
    const std::uint64_t E       = num_experts;
    const std::uint32_t ep_sz   = std::max<std::uint32_t>(1U, topo.config.ep_size);
    const std::uint32_t etp_sz  = std::max<std::uint32_t>(1U, topo.config.resolved_etp());
    const bool shard_etp        = (etp_sz > 1U);
    if ((I % etp_sz) != 0U) {
        throw std::invalid_argument(
            "deepseek_v41: moe_intermediate_size must be divisible by resolved_etp");
    }

    const std::string f = prefix + "ffn/";
    add_spec(dev_specs, f + "gate", {E, H}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, f + "gate/bias", {E}, stage_replicated(role, layer_idx));
    out_has_bias_vl = check_bias_vl && has_binding(reader, f + "gate/bias_vl");
    if (out_has_bias_vl) {
        add_spec(dev_specs, f + "gate/bias_vl", {E}, stage_replicated(role, layer_idx));
    }

    // Shared expert: fuse w1 + w3 into gate_up [2*I, H]; shard along ETP when etp > 1.
    const std::string sw1 = f + "shared_experts/w1";
    const std::string sw3 = f + "shared_experts/w3";
    const std::string sw2 = f + "shared_experts/w2";
    const std::string sgu = f + "shared_experts/gate_up";
    const std::array<std::string_view, 2> s_parts{sw1, sw3};
    dev_comp.emplace(sgu, artifact::concat_bindings(reader, s_parts));
    add_spec(dev_specs, sgu, {2U * I, H},
             shard_etp ? stage_fused_row_sharded(role, model::ParallelAxis::Etp, {I, I}, layer_idx)
                       : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, sw2, {H, I},
             shard_etp ? stage_col_sharded(role, model::ParallelAxis::Etp, layer_idx)
                       : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);

    // Routed experts: detect EXL3 independent 3-bank (w1/w3/w2) vs interleaved 2-bank (gate_up/down).
    const std::string rw1 = f + "experts/w1";
    const std::string rw3 = f + "experts/w3";
    const std::string rw2 = f + "experts/w2";
    const bool split_exl3 = is_exl3_binding(reader, rw1) || is_exl3_binding(reader, rw3);
    out_experts_split_gate_up = split_exl3;

    auto& target_specs = offload_experts ? host_specs : dev_specs;
    auto& target_comp  = offload_experts ? host_comp : dev_comp;

    auto make_expert_rule = [&](model::ShardingKind inner_kind,
                                std::vector<std::uint64_t> fused_segs = {}) {
        model::ShardingRule r{};
        r.kind              = model::ShardingKind::StageOwned;
        r.inner_kind        = model::ShardingKind::ExpertSharded;
        r.stage_role        = role;
        r.layer_idx         = layer_idx;
        r.num_experts       = num_experts;
        r.expert_inner_kind = shard_etp ? inner_kind : model::ShardingKind::Replicated;
        r.expert_inner_axis = model::ParallelAxis::Etp;
        r.fused_segments    = std::move(fused_segs);
        r.allow_uneven_tail = (ep_sz > 1U);
        return r;
    };

    if (split_exl3) {
        add_spec(target_specs, rw1, {E, I, H}, make_expert_rule(model::ShardingKind::RowSharded),
                 WeightUsage::ExpertBank);
        add_spec(target_specs, rw3, {E, I, H}, make_expert_rule(model::ShardingKind::RowSharded),
                 WeightUsage::ExpertBank);
        add_spec(target_specs, rw2, {E, H, I}, make_expert_rule(model::ShardingKind::ColSharded),
                 WeightUsage::ExpertBank);
    } else {
        const std::string rgu = f + "experts/gate_up";
        target_comp.emplace(rgu, build_interleaved_expert_gate_up_binding(reader, rw1, rw3, E, I, H));
        add_spec(target_specs, rgu, {E, 2U * I, H},
                 make_expert_rule(model::ShardingKind::FusedRowSharded, {I, I}),
                 WeightUsage::ExpertBank);
        add_spec(target_specs, rw2, {E, H, I}, make_expert_rule(model::ShardingKind::ColSharded),
                 WeightUsage::ExpertBank);
    }
}

void register_compressor_and_index_k(const artifact::Reader& reader, const TextConfig& tc,
                                     const std::string& p, std::uint32_t ratio,
                                     model::StageRole role, std::uint32_t layer_idx,
                                     bool& out_comp_fused, bool& out_wkv_before_gate,
                                     std::vector<model::WeightParamSpec>& dev_specs,
                                     artifact::CompositeBindingMap& dev_comp) {
    const std::uint64_t H  = tc.hidden_size;
    const std::uint64_t D  = tc.csa2.head_dim;
    const std::uint64_t Di = tc.csa2.index_head_dim;
    const std::string cp   = p + "attn/compressor/";

    if (ratio > 1U) {
        const std::string wkv_s   = cp + "wkv";
        const std::string wgate_s = cp + "wgate";
        bool wkv_first            = true;
        if (detect_contiguous_pair(reader, wkv_s, wgate_s, wkv_first)) {
            out_comp_fused      = true;
            out_wkv_before_gate = wkv_first;
            const std::string fused_s = cp + "wkv_wgate";
            const std::array<std::string_view, 2> parts =
                wkv_first ? std::array<std::string_view, 2>{wkv_s, wgate_s}
                          : std::array<std::string_view, 2>{wgate_s, wkv_s};
            dev_comp.emplace(fused_s, artifact::concat_bindings(reader, parts));
            add_spec(dev_specs, fused_s, {2U * D, H}, stage_replicated(role, layer_idx),
                     WeightUsage::LinearMatrix);
        } else {
            out_comp_fused = false;
            add_spec(dev_specs, wkv_s, {D, H}, stage_replicated(role, layer_idx),
                     WeightUsage::LinearMatrix);
            add_spec(dev_specs, wgate_s, {D, H}, stage_replicated(role, layer_idx),
                     WeightUsage::LinearMatrix);
        }
    } else {
        out_comp_fused = false;
        add_spec(dev_specs, cp + "wkv", {D, H}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    }
    add_spec(dev_specs, cp + "norm", {D}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, p + "attn/indexer/wk", {Di, D}, stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, p + "attn/indexer/k_norm", {Di}, stage_replicated(role, layer_idx));
}

void register_vision_weights(const VisionConfig& vc, const TextConfig& tc,
                             std::vector<model::WeightParamSpec>& dev_specs) {
    const auto vrole        = model::StageRole::Vision; // (pp=0, tp=0, pcp=0) single producer
    const auto erole        = model::StageRole::Embedding; // All Stage-0 ranks for L0 overwrite
    const std::uint64_t Hv  = vc.hidden_size;
    const std::uint64_t Iv  = vc.intermediate_size;
    const std::uint64_t Pw  = vc.patch_width();
    const std::uint64_t Aw  = vc.aligner_input_width();
    const std::uint64_t Ht  = tc.hidden_size;

    add_spec(dev_specs, "vision/patch_embed/proj", {Hv, Pw}, stage_replicated(vrole),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, "vision/patch_embed/proj/bias", {Hv}, stage_replicated(vrole));
    add_spec(dev_specs, "vision/norm", {Hv}, stage_replicated(vrole));

    for (std::uint32_t i = 0U; i < vc.num_hidden_layers; ++i) {
        const std::string b = "vision/blocks/" + std::to_string(i) + "/";
        add_spec(dev_specs, b + "norm1", {Hv}, stage_replicated(vrole));
        add_spec(dev_specs, b + "norm2", {Hv}, stage_replicated(vrole));
        add_spec(dev_specs, b + "attn/wqkv", {3U * Hv, Hv}, stage_replicated(vrole),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, b + "attn/wqkv/bias", {3U * Hv}, stage_replicated(vrole));
        add_spec(dev_specs, b + "attn/wo", {Hv, Hv}, stage_replicated(vrole),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, b + "attn/wo/bias", {Hv}, stage_replicated(vrole));
        add_spec(dev_specs, b + "mlp/w1", {2U * Iv, Hv}, stage_replicated(vrole),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, b + "mlp/w2", {Hv, Iv}, stage_replicated(vrole),
                 WeightUsage::LinearMatrix);
    }

    add_spec(dev_specs, "vision/aligner/w1", {Ht, Aw}, stage_replicated(vrole),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, "vision/aligner/w1/bias", {Ht}, stage_replicated(vrole));
    add_spec(dev_specs, "vision/aligner/w2", {Ht, Ht}, stage_replicated(vrole),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, "vision/aligner/w2/bias", {Ht}, stage_replicated(vrole));

    // Tiny 3 separator vectors (30 KiB total) replicated on Stage 0 for L0 4-type overwrite.
    add_spec(dev_specs, "vision/image_start", {Ht}, stage_replicated(erole));
    add_spec(dev_specs, "vision/image_newline", {Ht}, stage_replicated(erole));
    add_spec(dev_specs, "vision/image_end", {Ht}, stage_replicated(erole));
}

} // namespace

DeepSeekV41ShardingPlan build_sharding_plan(const artifact::Reader& reader,
                                            const DeepSeekV41Config& cfg,
                                            const model::ExecutionTopology& topo,
                                            const DeepSeekV41LoadOptions& opts) {
    if (opts.serving_role == ServingRole::Unified &&
        opts.pd_handoff_mode == model::PdHandoffMode::EncoderBridge) {
        throw std::invalid_argument(
            "deepseek_v41: EncoderBridge is invalid under ServingRole::Unified");
    }

    const auto& tc             = cfg.text;
    const auto& csa2           = tc.csa2;
    const std::uint32_t tp_sz  = std::max<std::uint32_t>(1U, topo.config.tp_size);
    const std::uint32_t vtp_sz = std::max<std::uint32_t>(1U, topo.config.resolved_vocab_tp());
    const bool shard_tp        = (tp_sz > 1U);
    const bool shard_vtp       = (vtp_sz > 1U);

    if ((csa2.num_attention_heads % tp_sz) != 0U) {
        throw std::invalid_argument(
            "deepseek_v41: num_attention_heads must be divisible by tp_size");
    }
    if ((csa2.o_groups % tp_sz) != 0U) {
        throw std::invalid_argument("deepseek_v41: o_groups must be divisible by tp_size");
    }

    const bool enc_only = (opts.serving_role == ServingRole::PrefillOnly &&
                           opts.pd_handoff_mode == model::PdHandoffMode::EncoderBridge);
    if (enc_only && topo.config.pp_size > 1U) {
        throw std::invalid_argument(
            "deepseek_v41: Form II Encoder-Only PrefillOnly requires pp_size == 1");
    }

    const bool load_vision =
        opts.load_vision && cfg.vision.has_value() && (opts.serving_role != ServingRole::DecodeOnly);
    const bool load_dspark_full =
        !enc_only && opts.load_dspark_full && cfg.dspark.present &&
        opts.serving_role != ServingRole::PrefillOnly;
    const bool load_dspark_light =
        !enc_only && !load_dspark_full && opts.load_dspark_light_swa && cfg.dspark.present &&
        opts.serving_role == ServingRole::PrefillOnly;
    const bool load_output_head   = !enc_only;
    const bool load_proposal_head =
        load_dspark_full && opts.load_proposal_head && tc.has_proposal_head;

    DeepSeekV41ShardingPlan plan{};
    plan.encoder_only_prefill = enc_only;
    plan.loads_output_head    = load_output_head;
    plan.loads_proposal_head  = load_proposal_head;
    plan.loads_vision         = load_vision;
    plan.loads_dspark_full    = load_dspark_full;
    plan.loads_dspark_light   = load_dspark_light;
    plan.main_layers.resize(tc.num_hidden_layers);
    plan.dspark_layers.resize(cfg.dspark.num_layers);

    const std::uint64_t H      = tc.hidden_size;
    const std::uint64_t V      = tc.vocab_size;
    const std::uint64_t Hq     = csa2.num_attention_heads;
    const std::uint64_t D      = csa2.head_dim;
    const std::uint64_t Qr     = csa2.q_lora_rank;
    const std::uint64_t Or     = csa2.o_lora_rank;
    const std::uint64_t G      = csa2.o_groups;
    const std::uint64_t Kg     = csa2.group_head_dim();
    const std::uint64_t Hi     = csa2.index_n_heads;
    const std::uint64_t Di     = csa2.index_head_dim;

    // 1. Root text embeddings & heads
    add_spec(plan.device_specs, "text/token_embedding", {V, H},
             stage_replicated(model::StageRole::Embedding), WeightUsage::DirectTensor);

    if (load_output_head) {
        add_spec(plan.device_specs, "text/final_norm", {H},
                 stage_replicated(model::StageRole::LmHead));
        add_spec(plan.device_specs, "text/output_head", {V, H},
                 shard_vtp ? stage_row_sharded(model::StageRole::LmHead,
                                               model::ParallelAxis::VocabTp, 0U, true)
                           : stage_replicated(model::StageRole::LmHead),
                 WeightUsage::LinearMatrix);
    }
    if (load_proposal_head) {
        add_spec(plan.device_specs, "proposal/head", {V, H},
                 shard_vtp ? stage_row_sharded(model::StageRole::LmHead,
                                               model::ParallelAxis::VocabTp, 0U, true)
                           : stage_replicated(model::StageRole::LmHead),
                 WeightUsage::LinearMatrix);
    }

    // 2. Main 40 layers (or L0..19 + L20.kv_bridge for Form II Encoder-Only PrefillOnly)
    const std::uint32_t active_main_end =
        enc_only ? csa2.decoder_start_layer : tc.num_hidden_layers;
    for (std::uint32_t l = 0U; l < active_main_end; ++l) {
        auto& ml           = plan.main_layers[l];
        ml.loaded          = true;
        const auto role    = model::StageRole::Layer;
        const std::string p = "text/layers/" + std::to_string(l) + "/";

        // mHC attn & ffn
        register_mhc_subblock(tc, p, "attn", role, l, plan.device_specs);
        register_mhc_subblock(tc, p, "ffn", role, l, plan.device_specs);

        // CSA2 Attention: auto-detect fused wq_a + wkv
        const std::string wqa_s = p + "attn/wq_a";
        const std::string wkv_s = p + "attn/wkv";
        bool wqa_first          = true;
        if (detect_contiguous_pair(reader, wqa_s, wkv_s, wqa_first)) {
            ml.wq_a_wkv_fused  = true;
            ml.wq_a_before_wkv = wqa_first;
            const std::string fused_s = p + "attn/wq_a_wkv";
            const std::array<std::string_view, 2> parts =
                wqa_first ? std::array<std::string_view, 2>{wqa_s, wkv_s}
                          : std::array<std::string_view, 2>{wkv_s, wqa_s};
            plan.device_composites.emplace(fused_s, artifact::concat_bindings(reader, parts));
            add_spec(plan.device_specs, fused_s, {Qr + D, H}, stage_replicated(role, l),
                     WeightUsage::LinearMatrix);
        } else {
            add_spec(plan.device_specs, wqa_s, {Qr, H}, stage_replicated(role, l),
                     WeightUsage::LinearMatrix);
            add_spec(plan.device_specs, wkv_s, {D, H}, stage_replicated(role, l),
                     WeightUsage::LinearMatrix);
        }
        add_spec(plan.device_specs, p + "attn/q_norm", {Qr}, stage_replicated(role, l));
        add_spec(plan.device_specs, p + "attn/kv_norm", {D}, stage_replicated(role, l));
        add_spec(plan.device_specs, p + "attn/wq_b", {Hq * D, Qr},
                 shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, l)
                          : stage_replicated(role, l),
                 WeightUsage::LinearMatrix);
        add_spec(plan.device_specs, p + "attn/attn_sink", {Hq},
                 shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, l)
                          : stage_replicated(role, l),
                 WeightUsage::DirectTensor);
        // Raw 3D wo_a [G, o_lora, Hq*D/G], sharded along G (axis 0) on TP, DirectTensor so raw!
        add_spec(plan.device_specs, p + "attn/wo_a", {G, Or, Kg},
                 shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, l)
                          : stage_replicated(role, l),
                 WeightUsage::DirectTensor);
        add_spec(plan.device_specs, p + "attn/wo_b", {H, G * Or},
                 shard_tp ? stage_col_sharded(role, model::ParallelAxis::Tp, l)
                          : stage_replicated(role, l),
                 WeightUsage::LinearMatrix);

        // KV Source (L2/8/14/20)
        if (csa2.is_kv_source[l]) {
            register_compressor_and_index_k(reader, tc, p, csa2.ratio_for(l), role, l,
                                            ml.comp_fused, ml.comp_wkv_before_gate,
                                            plan.device_specs, plan.device_composites);
        }

        // Index Source (L2/8/14/20/24/28/32/36): ALWAYS REPLICATED across dcp_group & tp_group!
        if (csa2.is_index_source[l]) {
            add_spec(plan.device_specs, p + "attn/indexer/wq_b", {Hi * Di, Qr},
                     stage_replicated(role, l), WeightUsage::LinearMatrix);
            add_spec(plan.device_specs, p + "attn/indexer/weights_proj", {Hi, H},
                     stage_replicated(role, l), WeightUsage::LinearMatrix);
        }

        // Engram (L1 / L14)
        if (const auto slot = tc.engram.slot_for_layer(l); slot.has_value()) {
            ml.has_engram            = true;
            const std::uint64_t cols = tc.engram.num_hash_cols();
            const std::uint64_t dim  = tc.engram.head_dim;
            const std::uint64_t S    = tc.mhc.streams;
            add_spec(plan.device_specs, p + "engram/wkv", {(S + 1U) * H, cols * dim},
                     stage_replicated(role, l), WeightUsage::LinearMatrix);
            add_spec(plan.device_specs, p + "engram/qk_weight", {S, H}, stage_replicated(role, l),
                     WeightUsage::DirectTensor);
            if (opts.load_device_engram) {
                ml.engram_device_table = true;
                const std::uint64_t rows = tc.engram.num_embeddings[*slot];
                add_spec(plan.device_specs, p + "engram/embed", {rows, dim},
                         shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, l, true)
                                  : stage_replicated(role, l),
                         WeightUsage::DirectTensor);
            }
        }

        // MoE FFN
        register_moe_ffn(reader, tc, topo, p, role, l, tc.moe.n_routed_experts, true,
                         opts.offload_moe_experts, ml.experts_split_gate_up, ml.has_bias_vl,
                         plan.device_specs, plan.device_composites, plan.host_expert_specs,
                         plan.host_expert_composites);
    }

    // Form II Encoder-Only P: additionally load L20.kv_bridge (hc_attn + attn_norm + compressor + indexer_k)
    if (enc_only && csa2.decoder_start_layer < tc.num_hidden_layers &&
        csa2.is_kv_source[csa2.decoder_start_layer]) {
        const std::uint32_t l20 = csa2.decoder_start_layer;
        auto& ml                = plan.main_layers[l20];
        ml.loaded               = true;
        ml.kv_bridge_only       = true;
        const std::string p     = "text/layers/" + std::to_string(l20) + "/";
        // On Form II (pp_size == 1), StageRole::Embedding owns all ranks on stage 0.
        const auto bridge_role = model::StageRole::Embedding;
        register_mhc_subblock(tc, p, "attn", bridge_role, l20, plan.device_specs);
        register_compressor_and_index_k(reader, tc, p, csa2.ratio_for(l20), bridge_role, l20,
                                        ml.comp_fused, ml.comp_wkv_before_gate, plan.device_specs,
                                        plan.device_composites);
    }

    // 3. DSpark 3 layers (Full on Decode/Unified, or Light 82.6 MiB SWA-only on Form I PrefillOnly)
    if ((load_dspark_full || load_dspark_light) && cfg.dspark.num_layers > 0U) {
        const auto drole = model::StageRole::Draft;
        const std::uint64_t n_targets = cfg.dspark.target_layer_ids.size();
        add_spec(plan.device_specs, "dspark/layers/0/main_proj", {H, H * n_targets},
                 stage_replicated(drole), WeightUsage::LinearMatrix);
        add_spec(plan.device_specs, "dspark/layers/0/main_norm", {H}, stage_replicated(drole));

        for (std::uint32_t d = 0U; d < cfg.dspark.num_layers; ++d) {
            auto& dl            = plan.dspark_layers[d];
            dl.loaded           = true;
            dl.light_swa_only   = load_dspark_light;
            const std::string p = "dspark/layers/" + std::to_string(d) + "/";

            // Always needed for SWA seeding (both Light and Full DSpark)
            register_mhc_subblock(tc, p, "attn", drole, d, plan.device_specs);
            add_spec(plan.device_specs, p + "attn/wkv", {D, H}, stage_replicated(drole),
                     WeightUsage::LinearMatrix);
            add_spec(plan.device_specs, p + "attn/kv_norm", {D}, stage_replicated(drole));

            if (load_dspark_full) {
                // DSpark keeps wq_a and wkv strictly separate (never fused)
                add_spec(plan.device_specs, p + "attn/wq_a", {Qr, H}, stage_replicated(drole),
                         WeightUsage::LinearMatrix);
                add_spec(plan.device_specs, p + "attn/q_norm", {Qr}, stage_replicated(drole));
                add_spec(plan.device_specs, p + "attn/wq_b", {Hq * D, Qr},
                         shard_tp ? stage_row_sharded(drole, model::ParallelAxis::Tp)
                                  : stage_replicated(drole),
                         WeightUsage::LinearMatrix);
                add_spec(plan.device_specs, p + "attn/attn_sink", {Hq},
                         shard_tp ? stage_row_sharded(drole, model::ParallelAxis::Tp)
                                  : stage_replicated(drole),
                         WeightUsage::DirectTensor);
                add_spec(plan.device_specs, p + "attn/wo_a", {G, Or, Kg},
                         shard_tp ? stage_row_sharded(drole, model::ParallelAxis::Tp)
                                  : stage_replicated(drole),
                         WeightUsage::DirectTensor);
                add_spec(plan.device_specs, p + "attn/wo_b", {H, G * Or},
                         shard_tp ? stage_col_sharded(drole, model::ParallelAxis::Tp)
                                  : stage_replicated(drole),
                         WeightUsage::LinearMatrix);

                register_mhc_subblock(tc, p, "ffn", drole, d, plan.device_specs);
                bool unused_bias_vl = false;
                register_moe_ffn(reader, tc, topo, p, drole, d, cfg.dspark.n_routed_experts, false,
                                 opts.offload_moe_experts, dl.experts_split_gate_up, unused_bias_vl,
                                 plan.device_specs, plan.device_composites, plan.host_expert_specs,
                                 plan.host_expert_composites);
            }
        }

        if (load_dspark_full) {
            const std::uint32_t d_last = cfg.dspark.num_layers - 1U;
            const std::string plast    = "dspark/layers/" + std::to_string(d_last) + "/";
            const std::uint64_t R      = cfg.dspark.markov_rank;
            add_spec(plan.device_specs, plast + "norm", {H}, stage_replicated(drole));
            // markov_embed is FULL-REPLICATED across VTP (eliminates 5 AllReduces per step).
            add_spec(plan.device_specs, plast + "markov_head/embed", {V, R},
                     stage_replicated(drole), WeightUsage::DirectTensor);
            // markov_head is VTP row-sharded (matches output_head / proposal/head shard).
            add_spec(plan.device_specs, plast + "markov_head/head", {V, R},
                     shard_vtp ? stage_row_sharded(drole, model::ParallelAxis::VocabTp, 0U, true)
                               : stage_replicated(drole),
                     WeightUsage::DirectTensor);
            if (has_binding(reader, plast + "confidence_head/proj")) {
                plan.has_confidence_head = true;
                add_spec(plan.device_specs, plast + "confidence_head/proj", {1U, H + R},
                         stage_replicated(drole), WeightUsage::DirectTensor);
            }
        }
    }

    // 4. Vision (single producer (pp=0, tp=0, pcp=0); omitted on DecodeOnly)
    if (load_vision) {
        register_vision_weights(*cfg.vision, tc, plan.device_specs);
    }

    return plan;
}

} // namespace ninfer::models::deepseek_v41
