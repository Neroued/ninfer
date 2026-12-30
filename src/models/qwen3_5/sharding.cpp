#include "qwen3_5/sharding.h"

#include "common/qwen/audio/sharding.h"
#include "common/qwen/vision/sharding.h"

#include <array>
#include <numeric>
#include <stdexcept>
#include <string>

namespace ninfer::models::qwen3_5 {
namespace {

bool same_physical_object(const artifact::Reader& reader, std::string_view a, std::string_view b) {
    const auto& bs = reader.directory().bindings;
    auto ia        = bs.find(a);
    auto ib        = bs.find(b);
    if (ia == bs.end() || ib == bs.end()) { return false; }
    if (ia->second.parts.empty() || ib->second.parts.empty()) { return false; }
    return ia->second.parts[0].object == ib->second.parts[0].object;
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
                                      std::uint32_t layer = 0) {
    return model::ShardingRule{
        .kind       = model::ShardingKind::StageOwned,
        .axis       = axis,
        .inner_kind = model::ShardingKind::RowSharded,
        .stage_role = role,
        .layer_idx  = layer,
    };
}

model::ShardingRule stage_col_sharded(model::StageRole role, model::ParallelAxis axis,
                                      std::uint32_t layer = 0) {
    return model::ShardingRule{
        .kind       = model::ShardingKind::StageOwned,
        .axis       = axis,
        .inner_kind = model::ShardingKind::ColSharded,
        .stage_role = role,
        .layer_idx  = layer,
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

model::ShardingRule stage_gqa_head_rep(model::StageRole role, model::ParallelAxis axis,
                                       std::uint32_t global_kv_heads, std::uint32_t layer = 0) {
    return model::ShardingRule{
        .kind            = model::ShardingKind::StageOwned,
        .axis            = axis,
        .inner_kind      = model::ShardingKind::GqaHeadReplicated,
        .stage_role      = role,
        .layer_idx       = layer,
        .global_kv_heads = global_kv_heads,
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

void register_moe_block(const artifact::Reader& reader, const TextConfig& tc,
                        const model::ExecutionTopology& topo, const std::string& prefix,
                        model::StageRole role, std::uint32_t layer_idx, bool offload_experts,
                        std::vector<model::WeightParamSpec>& dev_specs,
                        artifact::CompositeBindingMap& dev_comp,
                        std::vector<model::WeightParamSpec>& host_specs,
                        artifact::CompositeBindingMap& host_comp) {
    const std::uint64_t H   = tc.hidden_size;
    const std::uint64_t E   = tc.num_experts;
    const std::uint64_t Ir  = tc.moe_intermediate_size;
    const std::uint64_t Is  = tc.shared_expert_intermediate_size;
    const bool use_etp      = topo.config.resolved_etp() > 1U;
    const bool use_ep       = topo.config.ep_size > 1U;

    // Router + Shared score combined into single [E+1, H] BF16 control matrix (zero copy!)
    const std::string r_name = prefix + "moe/router";
    const std::string s_name = prefix + "moe/shared_score";
    const std::string c_name = prefix + "moe/control";
    const std::array<std::string_view, 2> ctrl_parts{r_name, s_name};
    dev_comp.emplace(c_name, artifact::concat_bindings(reader, ctrl_parts));
    add_spec(dev_specs, c_name, {E + 1U, H}, stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);

    // Shared expert: gate+up composite [2*Is, H], down [H, Is]
    // Under TP/ETP (when EP==1 and TP>1), shard shared expert along TP or replicate if EP>1.
    const model::ParallelAxis shared_axis =
        (use_ep ? model::ParallelAxis::Etp : model::ParallelAxis::Tp);
    const std::string sg_name  = prefix + "moe/shared/gate";
    const std::string su_name  = prefix + "moe/shared/up";
    const std::string sgu_name = prefix + "moe/shared/gate_up";
    const std::array<std::string_view, 2> sgu_parts{sg_name, su_name};
    dev_comp.emplace(sgu_name, artifact::concat_bindings(reader, sgu_parts));
    add_spec(dev_specs, sgu_name, {2 * Is, H},
             stage_fused_row_sharded(role, shared_axis, {Is, Is}, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, prefix + "moe/shared/down", {H, Is},
             stage_col_sharded(role, shared_axis, layer_idx), WeightUsage::LinearMatrix);

    // Routed experts: build 3D composite bindings [E, 2*Ir, H] (gate_up) and [E, H, Ir] (down)
    std::vector<std::string> gu_names;
    std::vector<std::string> dn_names;
    gu_names.reserve(E * 2U);
    dn_names.reserve(E);
    for (std::uint64_t e = 0; e < E; ++e) {
        const std::string ep = prefix + "moe/experts/" + std::to_string(e) + "/";
        gu_names.push_back(ep + "gate");
        gu_names.push_back(ep + "up");
        dn_names.push_back(ep + "down");
    }
    std::vector<std::string_view> gu_views(gu_names.begin(), gu_names.end());
    std::vector<std::string_view> dn_views(dn_names.begin(), dn_names.end());

    const std::string egu_name = prefix + "moe/experts/gate_up";
    const std::string edn_name = prefix + "moe/experts/down";

    auto& dst_specs = offload_experts ? host_specs : dev_specs;
    auto& dst_comp  = offload_experts ? host_comp : dev_comp;
    dst_comp.emplace(egu_name, artifact::concat_bindings(reader, gu_views));
    dst_comp.emplace(edn_name, artifact::concat_bindings(reader, dn_views));

    // Expert rule: ExpertSharded across EP with optional 2D ETP inner slicing!
    model::ShardingRule gu_rule{};
    gu_rule.kind       = model::ShardingKind::StageOwned;
    gu_rule.stage_role = role;
    gu_rule.layer_idx  = layer_idx;
    if (use_ep || use_etp || role == model::StageRole::Draft) {
        gu_rule.inner_kind     = model::ShardingKind::ExpertSharded;
        gu_rule.axis           = model::ParallelAxis::Ep;
        gu_rule.num_experts = static_cast<std::uint32_t>(E);
        if (use_etp) {
            gu_rule.expert_inner_kind = model::ShardingKind::FusedRowSharded;
            gu_rule.expert_inner_axis = model::ParallelAxis::Etp;
            gu_rule.fused_segments    = {Ir, Ir};
        }
    } else {
        gu_rule.inner_kind = model::ShardingKind::Replicated;
    }

    model::ShardingRule dn_rule{};
    dn_rule.kind       = model::ShardingKind::StageOwned;
    dn_rule.stage_role = role;
    dn_rule.layer_idx  = layer_idx;
    if (use_ep || use_etp || role == model::StageRole::Draft) {
        dn_rule.inner_kind     = model::ShardingKind::ExpertSharded;
        dn_rule.axis           = model::ParallelAxis::Ep;
        dn_rule.num_experts = static_cast<std::uint32_t>(E);
        if (use_etp) {
            dn_rule.expert_inner_kind = model::ShardingKind::ColSharded;
            dn_rule.expert_inner_axis = model::ParallelAxis::Etp;
        }
    } else {
        dn_rule.inner_kind = model::ShardingKind::Replicated;
    }

    add_spec(dst_specs, egu_name, {E, 2 * Ir, H}, std::move(gu_rule), WeightUsage::ExpertBank);
    add_spec(dst_specs, edn_name, {E, H, Ir}, std::move(dn_rule), WeightUsage::ExpertBank);
}

void register_full_attn_block(const artifact::Reader& reader, const TextConfig& tc,
                              const model::ExecutionTopology& topo, const std::string& prefix,
                              model::StageRole role, std::uint32_t layer_idx,
                              LayerProjectionLayout& layout,
                              std::vector<model::WeightParamSpec>& dev_specs,
                              artifact::CompositeBindingMap& dev_comp) {
    const std::uint64_t H   = tc.hidden_size;
    const std::uint64_t HqD = tc.attn_q_width();
    const std::uint64_t HkD = tc.attn_kv_width();
    const std::uint64_t D   = tc.head_dim;
    const std::uint32_t tp_sz          = topo.config.tp_size;
    const std::uint32_t dcp_sz         = topo.config.dcp_size;
    const model::ParallelAxis attn_axis = model::ParallelAxis::Tp;
    const bool shard_attn              = (tp_sz > 1U);

    const std::string q_s = prefix + "attention/query";
    const std::string k_s = prefix + "attention/key";
    const std::string g_s = prefix + "attention/gate";
    const std::string v_s = prefix + "attention/value";
    layout.attn_single_parent = same_physical_object(reader, q_s, g_s);

    // Split 4 projections individually when GQA heads replicate across TP OR when DCP > 1
    // replicates KV heads across the dcp subgroup while sharding Q/G/O across full TP!
    const std::uint32_t kv_head_tp = tp_sz / dcp_sz;
    const bool kv_needs_rep        = shard_attn && (tc.num_key_value_heads < kv_head_tp);
    const bool split_4             = kv_needs_rep || (dcp_sz > 1U);

    if (split_4) {
        add_spec(dev_specs, q_s, {HqD, H},
                 shard_attn ? stage_row_sharded(role, attn_axis, layer_idx)
                            : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, g_s, {HqD, H},
                 shard_attn ? stage_row_sharded(role, attn_axis, layer_idx)
                            : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        auto make_kv_rule = [&]() -> model::ShardingRule {
            if (kv_head_tp <= 1U) { return stage_replicated(role, layer_idx); }
            if (dcp_sz <= 1U) {
                return stage_gqa_head_rep(role, attn_axis, tc.num_key_value_heads, layer_idx);
            }
            model::ShardingRule r{};
            r.kind       = model::ShardingKind::StageOwned;
            r.axis       = attn_axis;
            r.inner_kind = model::ShardingKind::CustomAssembly;
            r.stage_role = role;
            r.layer_idx  = layer_idx;
            r.custom = [HkD, H, kv_head_tp, dcp_sz,
                        hkv = tc.num_key_value_heads](const model::WeightParamSpec& ps,
                                                      const model::ExecutionTopology& tp,
                                                      model::RankId rid) {
                const auto& c   = tp.rank(rid);
                const auto lane = c.tp.rank / dcp_sz;
                const auto l_hk = (hkv >= kv_head_tp) ? (HkD / kv_head_tp) : (HkD / hkv);
                const auto grp  = (hkv >= kv_head_tp) ? lane : (lane * hkv / kv_head_tp);
                model::RankWeightAssignment a{};
                a.param_id    = ps.param_id;
                a.name        = ps.name;
                a.ownership   = model::WeightOwnership::Sliced;
                a.slice_axis  = 0;
                a.local_shape = {l_hk, H};
                a.axis_slices = {{grp * l_hk, (grp + 1U) * l_hk}};
                return a;
            };
            return r;
        };
        add_spec(dev_specs, k_s, {HkD, H}, make_kv_rule(), WeightUsage::LinearMatrix);
        add_spec(dev_specs, v_s, {HkD, H}, make_kv_rule(), WeightUsage::LinearMatrix);
    } else if (layout.attn_single_parent) {
        const std::string qkgv = prefix + "attention/qkgv";
        const std::array<std::string_view, 4> parts{q_s, k_s, g_s, v_s};
        dev_comp.emplace(qkgv, artifact::concat_bindings(reader, parts));
        add_spec(dev_specs, qkgv, {2 * HqD + 2 * HkD, H},
                 shard_attn
                     ? stage_fused_row_sharded(role, attn_axis, {HqD, HkD, HqD, HkD}, layer_idx)
                     : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    } else {
        const std::string qk = prefix + "attention/qk";
        const std::string gv = prefix + "attention/gv";
        const std::array<std::string_view, 2> p0{q_s, k_s};
        const std::array<std::string_view, 2> p1{g_s, v_s};
        dev_comp.emplace(qk, artifact::concat_bindings(reader, p0));
        dev_comp.emplace(gv, artifact::concat_bindings(reader, p1));
        add_spec(dev_specs, qk, {HqD + HkD, H},
                 shard_attn ? stage_fused_row_sharded(role, attn_axis, {HqD, HkD}, layer_idx)
                            : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, gv, {HqD + HkD, H},
                 shard_attn ? stage_fused_row_sharded(role, attn_axis, {HqD, HkD}, layer_idx)
                            : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    }

    add_spec(dev_specs, prefix + "attention/query_norm", {D}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, prefix + "attention/key_norm", {D}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, prefix + "attention/output", {H, HqD},
             shard_attn ? stage_col_sharded(role, attn_axis, layer_idx)
                        : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
}

} // namespace

Qwen35ShardingPlan build_sharding_plan(const artifact::Reader& reader, const Qwen35Config& cfg,
                                       const model::ExecutionTopology& topo,
                                       const Qwen35LoadOptions& opts) {
    Qwen35ShardingPlan plan{};
    const auto& tc = cfg.text;
    const std::uint64_t H = tc.hidden_size;
    const std::uint64_t V = tc.vocab_size;

    const std::uint32_t tp_sz = topo.config.tp_size;
    const bool shard_attn     = (tp_sz > 1U);
    const bool shard_gdn_pcp  = (!shard_attn && topo.config.pcp_size > 1U);
    const bool shard_gdn      = shard_attn || shard_gdn_pcp;
    const auto gdn_axis       = shard_attn ? model::ParallelAxis::Tp : model::ParallelAxis::Pcp;
    const bool shard_vtp        = (topo.config.resolved_vocab_tp() > 1U);
    const auto vtp_axis         = model::ParallelAxis::VocabTp;

    // 1. Text Stem & Head
    // Draft models consume the replicated embedding table on the last stage; output_head is always
    // planned as an explicit LinearMatrix so targets may repack it independently of LookupTable
    // while targets with storage_tag==0 automatically deduplicate tied storage.
    const auto role = ((opts.load_mtp && cfg.mtp.present) || (opts.load_dflash && cfg.dflash.present))
                          ? model::StageRole::TiedEmbeddingLmHead
                          : model::StageRole::Embedding;
    add_spec(plan.device_specs, "text/token_embedding", {V, H}, stage_replicated(role),
             WeightUsage::LookupTable);
    add_spec(plan.device_specs, "text/final_norm", {H},
             stage_replicated(model::StageRole::LmHead));
    if (tc.tie_word_embeddings) {
        const std::array<std::string_view, 1> emb_ref{"text/token_embedding"};
        plan.device_composites.emplace("text/output_head",
                                       artifact::concat_bindings(reader, emb_ref));
    }
    add_spec(plan.device_specs, "text/output_head", {V, H},
             shard_vtp ? stage_row_sharded(model::StageRole::LmHead, vtp_axis)
                       : stage_replicated(model::StageRole::LmHead),
             WeightUsage::LinearMatrix);

    // 2. Text Backbone Layers
    plan.text_layer_layouts.resize(tc.num_hidden_layers);
    for (std::uint32_t l = 0; l < tc.num_hidden_layers; ++l) {
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        auto& lay           = plan.text_layer_layouts[l];

        add_spec(plan.device_specs, p + "input_norm", {H},
                 stage_replicated(model::StageRole::Layer, l));
        add_spec(plan.device_specs, p + "post_attention_norm", {H},
                 stage_replicated(model::StageRole::Layer, l));

        if (tc.layer_types[l] == LayerKind::Gdn) {
            const std::uint64_t Kq = tc.gdn_key_width();
            const std::uint64_t Kv = tc.gdn_value_width();
            const std::uint64_t Hv = tc.linear_num_value_heads;
            const std::uint64_t Dv = tc.linear_value_head_dim;
            const std::uint64_t Kc = tc.linear_conv_kernel_dim;
            const std::uint64_t Cc = tc.gdn_conv_channels();

            const std::string q_s = p + "gdn/query";
            const std::string k_s = p + "gdn/key";
            const std::string v_s = p + "gdn/value";
            const std::string z_s = p + "gdn/z";
            const std::string a_s = p + "gdn/a_projection";
            const std::string b_s = p + "gdn/b_projection";
            lay.gdn_single_parent = same_physical_object(reader, q_s, v_s);
            lay.gdn_ab_combined   = same_physical_object(reader, a_s, b_s);

            if (lay.gdn_single_parent) {
                const std::string qkvz = p + "gdn/qkvz";
                const std::array<std::string_view, 4> parts{q_s, k_s, v_s, z_s};
                plan.device_composites.emplace(qkvz, artifact::concat_bindings(reader, parts));
                add_spec(plan.device_specs, qkvz, {2 * Kq + 2 * Kv, H},
                         shard_gdn ? stage_fused_row_sharded(model::StageRole::Layer, gdn_axis,
                                                             {Kq, Kq, Kv, Kv}, l)
                                   : stage_replicated(model::StageRole::Layer, l),
                         WeightUsage::LinearMatrix);
            } else {
                const std::string qk = p + "gdn/qk";
                const std::string vz = p + "gdn/vz";
                const std::array<std::string_view, 2> p0{q_s, k_s};
                const std::array<std::string_view, 2> p1{v_s, z_s};
                plan.device_composites.emplace(qk, artifact::concat_bindings(reader, p0));
                plan.device_composites.emplace(vz, artifact::concat_bindings(reader, p1));
                add_spec(plan.device_specs, qk, {2 * Kq, H},
                         shard_gdn ? stage_fused_row_sharded(model::StageRole::Layer, gdn_axis,
                                                             {Kq, Kq}, l)
                                   : stage_replicated(model::StageRole::Layer, l),
                         WeightUsage::LinearMatrix);
                add_spec(plan.device_specs, vz, {2 * Kv, H},
                         shard_gdn ? stage_fused_row_sharded(model::StageRole::Layer, gdn_axis,
                                                             {Kv, Kv}, l)
                                   : stage_replicated(model::StageRole::Layer, l),
                         WeightUsage::LinearMatrix);
            }

            if (lay.gdn_ab_combined) {
                const std::string ab = p + "gdn/ab";
                const std::array<std::string_view, 2> parts{a_s, b_s};
                plan.device_composites.emplace(ab, artifact::concat_bindings(reader, parts));
                add_spec(plan.device_specs, ab, {2 * Hv, H},
                         shard_gdn ? stage_fused_row_sharded(model::StageRole::Layer, gdn_axis,
                                                             {Hv, Hv}, l)
                                   : stage_replicated(model::StageRole::Layer, l));
            } else {
                add_spec(plan.device_specs, a_s, {Hv, H},
                         shard_gdn ? stage_row_sharded(model::StageRole::Layer, gdn_axis, l)
                                   : stage_replicated(model::StageRole::Layer, l));
                add_spec(plan.device_specs, b_s, {Hv, H},
                         shard_gdn ? stage_row_sharded(model::StageRole::Layer, gdn_axis, l)
                                   : stage_replicated(model::StageRole::Layer, l));
            }

            add_spec(plan.device_specs, p + "gdn/a_log", {Hv},
                     shard_gdn ? stage_row_sharded(model::StageRole::Layer, gdn_axis, l)
                               : stage_replicated(model::StageRole::Layer, l));
            add_spec(plan.device_specs, p + "gdn/dt_bias", {Hv},
                     shard_gdn ? stage_row_sharded(model::StageRole::Layer, gdn_axis, l)
                               : stage_replicated(model::StageRole::Layer, l));

            // gdn/convolution has physical shape [4, C_conv] (last axis = C_conv = Q|K|V channels).
            // Under tp > 1 or pcp > 1, we shard Q, K, V blocks identically along axis 1!
            if (shard_gdn) {
                model::ShardingRule conv_rule{};
                conv_rule.kind       = model::ShardingKind::StageOwned;
                conv_rule.axis       = gdn_axis;
                conv_rule.inner_kind = model::ShardingKind::CustomAssembly;
                conv_rule.stage_role = model::StageRole::Layer;
                conv_rule.layer_idx  = l;
                conv_rule.custom     = [Kq, Kv, Kc, shard_attn](const model::WeightParamSpec& ps,
                                                                const model::ExecutionTopology& tp,
                                                                model::RankId rid) {
                    const auto& c   = tp.rank(rid);
                    const auto crd  = shard_attn ? c.tp : c.pcp;
                    const auto tpsz = crd.size;
                    const auto tpr  = crd.rank;
                    const auto l_kq = Kq / tpsz;
                    const auto l_kv = Kv / tpsz;
                    model::RankWeightAssignment a{};
                    a.param_id    = ps.param_id;
                    a.name        = ps.name;
                    a.ownership   = model::WeightOwnership::Sliced;
                    a.slice_axis  = 1;
                    a.local_shape = {Kc, 2 * l_kq + l_kv};
                    a.axis_slices = {
                        {tpr * l_kq, (tpr + 1) * l_kq},
                        {Kq + tpr * l_kq, Kq + (tpr + 1) * l_kq},
                        {2 * Kq + tpr * l_kv, 2 * Kq + (tpr + 1) * l_kv},
                    };
                    return a;
                };
                add_spec(plan.device_specs, p + "gdn/convolution", {Kc, Cc}, std::move(conv_rule));
            } else {
                add_spec(plan.device_specs, p + "gdn/convolution", {Kc, Cc},
                         stage_replicated(model::StageRole::Layer, l));
            }

            add_spec(plan.device_specs, p + "gdn/norm", {Dv},
                     stage_replicated(model::StageRole::Layer, l));
            add_spec(plan.device_specs, p + "gdn/output", {H, Kv},
                     shard_gdn ? stage_col_sharded(model::StageRole::Layer, gdn_axis, l)
                               : stage_replicated(model::StageRole::Layer, l),
                     WeightUsage::LinearMatrix);
        } else {
            register_full_attn_block(reader, tc, topo, p, model::StageRole::Layer, l, lay,
                                     plan.device_specs, plan.device_composites);
        }

        // FFN: Dense or MoE
        if (!tc.is_moe) {
            const std::uint64_t I = tc.intermediate_size;
            const std::string g_s = p + "mlp/gate";
            const std::string u_s = p + "mlp/up";
            const std::string gu  = p + "mlp/gate_up";
            const std::array<std::string_view, 2> parts{g_s, u_s};
            plan.device_composites.emplace(gu, artifact::concat_bindings(reader, parts));
            add_spec(plan.device_specs, gu, {2 * I, H},
                     topo.config.tp_size > 1U
                         ? stage_fused_row_sharded(model::StageRole::Layer,
                                                   model::ParallelAxis::Tp, {I, I}, l)
                         : stage_replicated(model::StageRole::Layer, l),
                     WeightUsage::LinearMatrix);
            add_spec(plan.device_specs, p + "mlp/down", {H, I},
                     topo.config.tp_size > 1U
                         ? stage_col_sharded(model::StageRole::Layer, model::ParallelAxis::Tp, l)
                         : stage_replicated(model::StageRole::Layer, l),
                     WeightUsage::LinearMatrix);
        } else {
            register_moe_block(reader, tc, topo, p, model::StageRole::Layer, l,
                               opts.offload_moe_experts, plan.device_specs, plan.device_composites,
                               plan.host_expert_specs, plan.host_expert_composites);
        }
    }

    // 3. Optional Vision & Audio components (StageOwned on Stage 0)
    if (opts.load_vision && cfg.vision.has_value()) {
        qwen::vision::register_vision_weight_specs(reader, *cfg.vision, plan.device_specs,
                                                   plan.device_composites);
    }
    if (opts.load_audio && cfg.audio.has_value()) {
        qwen::audio::register_audio_weight_specs(reader, *cfg.audio, plan.device_specs,
                                                 plan.device_composites);
    }

    // 4. Optional Proposal Head (StageOwned on LmHead stage)
    if (opts.load_proposal && tc.proposal_rows > 0) {
        const std::uint64_t PR = tc.proposal_rows;
        add_spec(plan.device_specs, "proposal/head", {PR, H},
                 shard_vtp ? stage_row_sharded(model::StageRole::LmHead, vtp_axis)
                           : stage_replicated(model::StageRole::LmHead),
                 WeightUsage::LinearMatrix);
        if (tc.has_indexed_proposal) {
            add_spec(plan.device_specs, "proposal/token_ids", {PR},
                     shard_vtp ? stage_row_sharded(model::StageRole::LmHead, vtp_axis)
                               : stage_replicated(model::StageRole::LmHead));
        }
    }

    // 5. Optional MTP component (StageOwned on Mtp / last stage)
    if (opts.load_mtp && cfg.mtp.present) {
        add_spec(plan.device_specs, "mtp/embedding_norm", {H},
                 stage_replicated(model::StageRole::Draft));
        add_spec(plan.device_specs, "mtp/hidden_norm", {H},
                 stage_replicated(model::StageRole::Draft));
        add_spec(plan.device_specs, "mtp/input_projection", {H, 2 * H},
                 stage_replicated(model::StageRole::Draft), WeightUsage::LinearMatrix);
        add_spec(plan.device_specs, "mtp/final_norm", {H},
                 stage_replicated(model::StageRole::Draft));

        const std::string p = "mtp/layers/0/";
        add_spec(plan.device_specs, p + "input_norm", {H},
                 stage_replicated(model::StageRole::Draft));
        add_spec(plan.device_specs, p + "post_attention_norm", {H},
                 stage_replicated(model::StageRole::Draft));
        register_full_attn_block(reader, tc, topo, p, model::StageRole::Draft, 0, plan.mtp_layout,
                                 plan.device_specs, plan.device_composites);
        if (!tc.is_moe) {
            const std::uint64_t I = tc.intermediate_size;
            const std::string g_s = p + "mlp/gate";
            const std::string u_s = p + "mlp/up";
            const std::string gu  = p + "mlp/gate_up";
            const std::array<std::string_view, 2> parts{g_s, u_s};
            plan.device_composites.emplace(gu, artifact::concat_bindings(reader, parts));
            add_spec(plan.device_specs, gu, {2 * I, H},
                     topo.config.tp_size > 1U
                         ? stage_fused_row_sharded(model::StageRole::Draft, model::ParallelAxis::Tp,
                                                   {I, I})
                         : stage_replicated(model::StageRole::Draft),
                     WeightUsage::LinearMatrix);
            add_spec(plan.device_specs, p + "mlp/down", {H, I},
                     topo.config.tp_size > 1U
                         ? stage_col_sharded(model::StageRole::Draft, model::ParallelAxis::Tp)
                         : stage_replicated(model::StageRole::Draft),
                     WeightUsage::LinearMatrix);
        } else {
            // Keep MTP experts GPU-resident so speculative draft steps never stall on CPU offload.
            register_moe_block(reader, tc, topo, p, model::StageRole::Draft, 0,
                               /*offload_experts=*/false, plan.device_specs, plan.device_composites,
                               plan.host_expert_specs, plan.host_expert_composites);
        }
    }

    // 6. Optional DFlash1 / DFlash2 component (StageOwned on Draft / last stage)
    if (opts.load_dflash && cfg.dflash.present) {
        const auto& df          = cfg.dflash;
        const std::string& pref = df.binding_prefix;
        const std::uint64_t NT  = df.target_layer_ids.size();
        const std::uint64_t DI  = df.intermediate_size;
        const std::uint64_t DHq = static_cast<std::uint64_t>(df.num_attention_heads) * df.head_dim;
        const std::uint64_t DHk = static_cast<std::uint64_t>(df.num_key_value_heads) * df.head_dim;
        const std::uint64_t DD  = df.head_dim;
        const bool shard_df_tp  = (topo.config.tp_size > 1U);

        const std::string fp_name = pref + "/feature_projection";
        const bool shard_fp = common::dflash::can_tp_row_shard_feature_projection(
            reader, fp_name, H, topo.config.tp_size);
        add_spec(plan.device_specs, fp_name, {H, NT * H},
                 shard_fp ? stage_row_sharded(model::StageRole::Draft, model::ParallelAxis::Tp)
                          : stage_replicated(model::StageRole::Draft),
                 WeightUsage::LinearMatrix);
        add_spec(plan.device_specs, pref + "/context_norm", {H},
                 stage_replicated(model::StageRole::Draft));
        add_spec(plan.device_specs, pref + "/final_norm", {H},
                 stage_replicated(model::StageRole::Draft));

        for (std::uint32_t l = 0; l < df.num_hidden_layers; ++l) {
            const std::string lp = pref + "/layers/" + std::to_string(l) + "/";
            add_spec(plan.device_specs, lp + "input_norm", {H},
                     stage_replicated(model::StageRole::Draft));
            add_spec(plan.device_specs, lp + "post_attention_norm", {H},
                     stage_replicated(model::StageRole::Draft));

            const std::string q_s = lp + "attention/query";
            const std::string k_s = lp + "attention/key";
            const std::string v_s = lp + "attention/value";
            const std::string qkv = lp + "attention/qkv";
            const std::array<std::string_view, 3> qkv_parts{q_s, k_s, v_s};
            plan.device_composites.emplace(qkv, artifact::concat_bindings(reader, qkv_parts));
            const std::uint64_t df_tp_div = shard_df_tp ? topo.config.tp_size : 1U;
            add_spec(plan.device_specs, qkv, {DHq + 2 * DHk, H},
                     shard_df_tp ? stage_fused_row_sharded(model::StageRole::Draft,
                                                           model::ParallelAxis::Tp,
                                                           {DHq, DHk, DHk})
                                 : stage_replicated(model::StageRole::Draft),
                     WeightUsage::LinearMatrix,
                     static_cast<std::uint32_t>(std::gcd(DHq / df_tp_div, DHk / df_tp_div)));
            add_spec(plan.device_specs, lp + "attention/query_norm", {DD},
                     stage_replicated(model::StageRole::Draft));
            add_spec(plan.device_specs, lp + "attention/key_norm", {DD},
                     stage_replicated(model::StageRole::Draft));
            add_spec(plan.device_specs, lp + "attention/output", {H, DHq},
                     shard_df_tp ? stage_col_sharded(model::StageRole::Draft,
                                                     model::ParallelAxis::Tp)
                                 : stage_replicated(model::StageRole::Draft),
                     WeightUsage::LinearMatrix);

            const std::string mg_s = lp + "mlp/gate";
            const std::string mu_s = lp + "mlp/up";
            const std::string mgu  = lp + "mlp/gate_up";
            const std::array<std::string_view, 2> mgu_parts{mg_s, mu_s};
            plan.device_composites.emplace(mgu, artifact::concat_bindings(reader, mgu_parts));
            add_spec(plan.device_specs, mgu, {2 * DI, H},
                     shard_df_tp ? stage_fused_row_sharded(model::StageRole::Draft,
                                                           model::ParallelAxis::Tp, {DI, DI})
                                 : stage_replicated(model::StageRole::Draft),
                     WeightUsage::LinearMatrix);
            add_spec(plan.device_specs, lp + "mlp/down", {H, DI},
                     shard_df_tp ? stage_col_sharded(model::StageRole::Draft,
                                                     model::ParallelAxis::Tp)
                                 : stage_replicated(model::StageRole::Draft),
                     WeightUsage::LinearMatrix);

            if (df.is_v2) {
                const std::uint64_t G = H / df.conv_group_size;
                add_spec(plan.device_specs, lp + "attention_conv/base_kernel", {2, 2, H},
                         stage_replicated(model::StageRole::Draft));
                add_spec(plan.device_specs, lp + "attention_conv/kernel_projection", {4 * G, H},
                         stage_replicated(model::StageRole::Draft), WeightUsage::LinearMatrix);
                add_spec(plan.device_specs, lp + "mlp_conv/base_kernel", {2, 2, H},
                         stage_replicated(model::StageRole::Draft));
                add_spec(plan.device_specs, lp + "mlp_conv/kernel_projection", {4 * G, H},
                         stage_replicated(model::StageRole::Draft), WeightUsage::LinearMatrix);
            }
        }

        if (df.is_v2) {
            const std::uint64_t R = df.selector_rank;
            add_spec(plan.device_specs, pref + "/candidate_selector/hidden_projection", {R, H},
                     stage_replicated(model::StageRole::Draft), WeightUsage::LinearMatrix);
            add_spec(plan.device_specs, pref + "/candidate_selector/predecessor_codebook", {V, R},
                     stage_replicated(model::StageRole::Draft), WeightUsage::LookupTable);
            add_spec(plan.device_specs, pref + "/candidate_selector/successor_codebook", {V, R},
                     stage_replicated(model::StageRole::Draft), WeightUsage::LookupTable);
        }
    }

    return plan;
}

} // namespace ninfer::models::qwen3_5
