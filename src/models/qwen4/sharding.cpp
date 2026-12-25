#include "qwen4/sharding.h"

#include "common/qwen/vision/sharding.h"

#include <array>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::qwen4 {
namespace {

bool same_physical_object(const artifact::Reader& reader, std::string_view a, std::string_view b) {
    const auto& bs = reader.directory().bindings;
    auto ia        = bs.find(a);
    auto ib        = bs.find(b);
    if (ia == bs.end() || ib == bs.end()) { return false; }
    if (ia->second.parts.empty() || ib->second.parts.empty()) { return false; }
    return ia->second.parts[0].object == ib->second.parts[0].object;
}

bool has_binding(const artifact::Reader& reader, std::string_view name) {
    return reader.directory().bindings.contains(name);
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

model::ShardingRule stage_mixed_segments(model::StageRole role,
                                         std::vector<model::SegmentSpec> segs,
                                         std::uint32_t layer = 0) {
    return model::ShardingRule{
        .kind           = model::ShardingKind::StageOwned,
        .inner_kind     = model::ShardingKind::MixedSegmentSharded,
        .stage_role     = role,
        .layer_idx      = layer,
        .mixed_segments = std::move(segs),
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

// Builds bank-level interleaved [E, 2*Ir, H] binding from Qwen4's bank bindings
// `moe/experts/gate` (E parts) and `moe/experts/up` (E parts).
artifact::Binding build_interleaved_expert_gate_up_binding(const artifact::Reader& reader,
                                                           std::string_view gate_name,
                                                           std::string_view up_name,
                                                           std::uint64_t E, std::uint64_t Ir,
                                                           std::uint64_t H) {
    const auto& bs = reader.directory().bindings;
    const auto ig  = bs.find(gate_name);
    const auto iu  = bs.find(up_name);
    if (ig == bs.end() || iu == bs.end()) {
        throw artifact::ArtifactError("qwen4: missing MoE bank binding " + std::string(gate_name) +
                                      " or " + std::string(up_name));
    }
    const auto& gb = ig->second;
    const auto& ub = iu->second;
    const std::uint64_t per_expert_elems = Ir * H;
    artifact::Binding merged{};

    if (gb.parts.size() == E && ub.parts.size() == E) {
        for (std::uint64_t e = 0; e < E; ++e) {
            if (gb.parts[e].end - gb.parts[e].begin != per_expert_elems ||
                ub.parts[e].end - ub.parts[e].begin != per_expert_elems) {
                throw artifact::ArtifactError("qwen4: invalid gate/up matrix extent for " +
                                              std::string(gate_name) + " expert " +
                                              std::to_string(e));
            }
            coalesce_append_part(merged, gb.parts[e]);
            coalesce_append_part(merged, ub.parts[e]);
        }
    } else if (gb.parts.size() == 1U && ub.parts.size() == 1U &&
               gb.elements == E * per_expert_elems && ub.elements == E * per_expert_elems) {
        // Synthetic contiguous bank where gate is [E, Ir, H] in one object and up is [E, Ir, H] in another.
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
        throw artifact::ArtifactError("qwen4: unsupported MoE gate/up part layout on " +
                                      std::string(gate_name));
    }

    finalize_whole_object(reader, merged);
    return merged;
}

void register_hc_block(const artifact::Reader& reader, const TextConfig& tc,
                       const std::string& hc_prefix, bool is_final, model::StageRole role,
                       std::uint32_t layer_idx, bool& fused_out,
                       std::vector<model::WeightParamSpec>& dev_specs,
                       artifact::CompositeBindingMap& dev_comp) {
    const std::uint64_t W = tc.residual_width();
    const std::uint64_t R = tc.hc.lowrank;
    const std::uint64_t S = tc.hc.streams;

    add_spec(dev_specs, hc_prefix + "norm", {W}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, hc_prefix + "up", {W, R}, stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    if (is_final) {
        fused_out = false;
        add_spec(dev_specs, hc_prefix + "down", {R, W}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        return;
    }

    const std::string d_s = hc_prefix + "down";
    const std::string i_s = hc_prefix + "inject";
    // Keep down and inject separate whenever their row boundary is not panel-aligned
    // so targets with panel-major weight preparation never split across a panel boundary.
    fused_out = same_physical_object(reader, d_s, i_s) && ((R % 128U) == 0U) && ((S % 128U) == 0U);
    if (fused_out) {
        const std::string di = hc_prefix + "down_inject";
        const std::array<std::string_view, 2> parts{d_s, i_s};
        dev_comp.emplace(di, artifact::concat_bindings(reader, parts));
        add_spec(dev_specs, di, {R + S, W}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix, static_cast<std::uint32_t>(std::gcd(R, S)));
    } else {
        add_spec(dev_specs, d_s, {R, W}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, i_s, {S, W}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    }
}

void register_dense_ffn_block(const artifact::Reader& reader, const TextConfig& tc,
                              const model::ExecutionTopology& topo, const std::string& prefix,
                              model::StageRole role, std::uint32_t layer_idx,
                              std::vector<model::WeightParamSpec>& dev_specs,
                              artifact::CompositeBindingMap& dev_comp) {
    const std::uint64_t H   = tc.hidden_size;
    const std::uint64_t I   = tc.intermediate_size;
    const bool shard_tp     = topo.config.tp_size > 1U;
    const std::string g_s   = prefix + "ffn/gate";
    const std::string u_s   = prefix + "ffn/up";
    const std::string gu_s  = prefix + "ffn/gate_up";
    const std::array<std::string_view, 2> parts{g_s, u_s};
    dev_comp.emplace(gu_s, artifact::concat_bindings(reader, parts));
    add_spec(dev_specs, gu_s, {2 * I, H},
             shard_tp ? stage_fused_row_sharded(role, model::ParallelAxis::Tp, {I, I}, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, prefix + "ffn/down", {H, I},
             shard_tp ? stage_col_sharded(role, model::ParallelAxis::Tp, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
}

void register_moe_block(const artifact::Reader& reader, const TextConfig& tc,
                        const model::ExecutionTopology& topo, const std::string& prefix,
                        model::StageRole role, std::uint32_t layer_idx, bool offload_experts,
                        std::vector<model::WeightParamSpec>& dev_specs,
                        artifact::CompositeBindingMap& dev_comp,
                        std::vector<model::WeightParamSpec>& host_specs,
                        artifact::CompositeBindingMap& host_comp) {
    const std::uint64_t H  = tc.hidden_size;
    const std::uint64_t E  = tc.num_experts;
    const std::uint64_t Ir = tc.moe_intermediate_size;
    const std::uint64_t Is = tc.shared_expert_intermediate_size;
    const bool use_etp     = topo.config.resolved_etp() > 1U;
    const bool use_ep      = topo.config.ep_size > 1U;

    // Router + Shared score combined into [E+1, H] BF16 control matrix
    const std::string r_name = prefix + "moe/router";
    const std::string s_name = prefix + "moe/shared_score";
    const std::string c_name = prefix + "moe/control";
    const std::array<std::string_view, 2> ctrl_parts{r_name, s_name};
    dev_comp.emplace(c_name, artifact::concat_bindings(reader, ctrl_parts));
    add_spec(dev_specs, c_name, {E + 1U, H}, stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);

    // Shared expert: gate_up [2*Is, H], down [H, Is].
    // Always shard over ETP to match the fused MoE backend's reduction domain for all (TP, EP, ETP).
    const model::ParallelAxis shared_axis = model::ParallelAxis::Etp;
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

    // Routed experts: bank-level interleaved [E, 2*Ir, H] and [E, H, Ir]
    const std::string egu_name = prefix + "moe/experts/gate_up";
    const std::string edn_name = prefix + "moe/experts/down";
    const std::array<std::string_view, 1> dn_parts{edn_name};

    auto& dst_specs = offload_experts ? host_specs : dev_specs;
    auto& dst_comp  = offload_experts ? host_comp : dev_comp;
    dst_comp.emplace(egu_name, build_interleaved_expert_gate_up_binding(
                                   reader, prefix + "moe/experts/gate", prefix + "moe/experts/up",
                                   E, Ir, H));
    dst_comp.emplace(edn_name, artifact::concat_bindings(reader, dn_parts));

    model::ShardingRule gu_rule{};
    gu_rule.kind       = model::ShardingKind::StageOwned;
    gu_rule.stage_role = role;
    gu_rule.layer_idx  = layer_idx;
    if (use_ep || use_etp || role == model::StageRole::Draft) {
        gu_rule.inner_kind  = model::ShardingKind::ExpertSharded;
        gu_rule.axis        = model::ParallelAxis::Ep;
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
        dn_rule.inner_kind  = model::ShardingKind::ExpertSharded;
        dn_rule.axis        = model::ParallelAxis::Ep;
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

void register_qsa_block(const artifact::Reader& reader, const TextConfig& tc,
                        const model::ExecutionTopology& topo, const std::string& prefix,
                        model::StageRole role, std::uint32_t layer_idx,
                        LayerProjectionLayout& layout,
                        std::vector<model::WeightParamSpec>& dev_specs,
                        artifact::CompositeBindingMap& dev_comp) {
    const std::uint64_t H   = tc.hidden_size;
    const std::uint64_t HqD = tc.qsa.query_width();
    const std::uint64_t HkD = tc.qsa.kv_width();
    const std::uint64_t IQ  = tc.qsa.index_query_width();
    const std::uint64_t IK  = tc.qsa.index_key_width();
    const std::uint64_t D   = tc.qsa.head_dim;
    const std::uint64_t Di  = tc.qsa.index_dim;

    const std::uint32_t tp_sz = topo.config.tp_size;
    const std::uint32_t dcp_sz = topo.config.dcp_size;
    const bool shard_attn      = (tp_sz > 1U);
    const auto attn_axis       = model::ParallelAxis::Tp;

    const std::string k_s  = prefix + "attention/key";
    const std::string v_s  = prefix + "attention/value";
    const std::string ik_s = prefix + "attention/index_key";
    const std::string q_s  = prefix + "attention/query";
    const std::string g_s  = prefix + "attention/output_gate";
    const std::string iq_s = prefix + "attention/index_query";

    const bool is_fused6 =
        (dcp_sz <= 1U) && same_physical_object(reader, q_s, k_s) &&
        same_physical_object(reader, q_s, g_s) && same_physical_object(reader, q_s, iq_s) &&
        same_physical_object(reader, q_s, ik_s) && same_physical_object(reader, q_s, v_s);
    const bool is_split24 =
        !is_fused6 && (dcp_sz <= 1U) && same_physical_object(reader, q_s, g_s) &&
        same_physical_object(reader, k_s, v_s) && same_physical_object(reader, k_s, iq_s) &&
        same_physical_object(reader, k_s, ik_s);

    auto kv_seg = [&](std::uint64_t ext) -> model::SegmentSpec {
        return model::SegmentSpec{
            .extent          = ext,
            .kind            = shard_attn ? model::ShardingKind::GqaHeadReplicated
                                          : model::ShardingKind::Replicated,
            .parallel_axis   = attn_axis,
            .global_kv_heads = tc.qsa.kv_heads,
        };
    };
    auto q_seg = [&](std::uint64_t ext) -> model::SegmentSpec {
        return model::SegmentSpec{
            .extent        = ext,
            .kind          = shard_attn ? model::ShardingKind::RowSharded
                                        : model::ShardingKind::Replicated,
            .parallel_axis = attn_axis,
        };
    };
    auto rep_seg = [](std::uint64_t ext) -> model::SegmentSpec {
        return model::SegmentSpec{
            .extent        = ext,
            .kind          = model::ShardingKind::Replicated,
            .parallel_axis = model::ParallelAxis::Tp,
        };
    };

    if (is_fused6) {
        layout.qsa_packing   = QsaProjPacking::Fused6Way;
        const std::string f6 = prefix + "attention/qsa_fused6";
        const std::array<std::string_view, 6> parts{k_s, v_s, ik_s, q_s, g_s, iq_s};
        dev_comp.emplace(f6, artifact::concat_bindings(reader, parts));
        add_spec(dev_specs, f6, {2 * HkD + IK + 2 * HqD + IQ, H},
                 shard_attn
                     ? stage_mixed_segments(role,
                                            {kv_seg(HkD), kv_seg(HkD), rep_seg(IK), q_seg(HqD),
                                             q_seg(HqD), rep_seg(IQ)},
                                            layer_idx)
                     : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    } else if (is_split24) {
        layout.qsa_packing   = QsaProjPacking::Split2And4;
        const std::string p0 = prefix + "attention/q_gate";
        const std::string p1 = prefix + "attention/kv_index";
        const std::array<std::string_view, 2> qg_parts{q_s, g_s};
        const std::array<std::string_view, 4> kvi_parts{k_s, v_s, iq_s, ik_s};
        dev_comp.emplace(p0, artifact::concat_bindings(reader, qg_parts));
        dev_comp.emplace(p1, artifact::concat_bindings(reader, kvi_parts));
        add_spec(dev_specs, p0, {2 * HqD, H},
                 shard_attn ? stage_fused_row_sharded(role, attn_axis, {HqD, HqD}, layer_idx)
                            : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, p1, {2 * HkD + IQ + IK, H},
                 shard_attn
                     ? stage_mixed_segments(role,
                                            {kv_seg(HkD), kv_seg(HkD), rep_seg(IQ), rep_seg(IK)},
                                            layer_idx)
                     : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    } else {
        layout.qsa_packing = QsaProjPacking::Individual;
        const std::uint32_t kv_head_tp = tp_sz / std::max<std::uint32_t>(1U, dcp_sz);
        auto make_kv_rule = [&]() -> model::ShardingRule {
            if (kv_head_tp <= 1U) { return stage_replicated(role, layer_idx); }
            if (dcp_sz <= 1U) {
                return stage_gqa_head_rep(role, attn_axis, tc.qsa.kv_heads, layer_idx);
            }
            model::ShardingRule r{};
            r.kind       = model::ShardingKind::StageOwned;
            r.axis       = attn_axis;
            r.inner_kind = model::ShardingKind::CustomAssembly;
            r.stage_role = role;
            r.layer_idx  = layer_idx;
            r.custom     = [HkD, H, kv_head_tp, dcp_sz,
                            hkv = tc.qsa.kv_heads](const model::WeightParamSpec& ps,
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
        add_spec(dev_specs, q_s, {HqD, H},
                 shard_attn ? stage_row_sharded(role, attn_axis, layer_idx)
                            : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, g_s, {HqD, H},
                 shard_attn ? stage_row_sharded(role, attn_axis, layer_idx)
                            : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, k_s, {HkD, H}, make_kv_rule(), WeightUsage::LinearMatrix);
        add_spec(dev_specs, v_s, {HkD, H}, make_kv_rule(), WeightUsage::LinearMatrix);
        add_spec(dev_specs, iq_s, {IQ, H}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, ik_s, {IK, H}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    }

    add_spec(dev_specs, prefix + "attention/query_norm", {D}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, prefix + "attention/key_norm", {D}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, prefix + "attention/index_query_norm", {Di},
             stage_replicated(role, layer_idx));
    add_spec(dev_specs, prefix + "attention/index_key_norm", {Di},
             stage_replicated(role, layer_idx));
    add_spec(dev_specs, prefix + "attention/output", {H, HqD},
             shard_attn ? stage_col_sharded(role, attn_axis, layer_idx)
                        : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
}

void register_dflash_block(const artifact::Reader& reader, const TextConfig& tc,
                           const DFlashConfig& df, const model::ExecutionTopology& topo,
                           std::vector<model::WeightParamSpec>& dev_specs,
                           artifact::CompositeBindingMap& dev_comp) {
    const std::uint64_t H   = tc.hidden_size;
    const std::uint64_t V   = tc.vocab_size;
    const std::uint64_t I   = df.intermediate_size;
    const std::uint64_t D   = df.head_dim;
    const std::uint64_t HqD = static_cast<std::uint64_t>(df.num_attention_heads) * D;
    const std::uint64_t HkD = static_cast<std::uint64_t>(df.num_key_value_heads) * D;
    const std::uint64_t Ft  = static_cast<std::uint64_t>(df.target_layer_ids.size()) * H;
    const bool shard_tp     = topo.config.tp_size > 1U;
    const auto tp_axis      = model::ParallelAxis::Tp;
    const auto role         = model::StageRole::Draft;
    const std::string& pref = df.binding_prefix;

    const std::string fp_name = pref + "/feature_projection";
    const bool shard_fp = common::dflash::can_tp_row_shard_feature_projection(
        reader, fp_name, H, topo.config.tp_size);
    add_spec(dev_specs, fp_name, {H, Ft},
             shard_fp ? stage_row_sharded(role, tp_axis) : stage_replicated(role),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, pref + "/context_norm", {H}, stage_replicated(role));
    add_spec(dev_specs, pref + "/final_norm", {H}, stage_replicated(role));

    for (std::uint32_t l = 0; l < df.num_hidden_layers; ++l) {
        const std::string lp = pref + "/layers/" + std::to_string(l) + "/";
        add_spec(dev_specs, lp + "input_norm", {H}, stage_replicated(role));
        add_spec(dev_specs, lp + "post_attention_norm", {H}, stage_replicated(role));

        const std::string q_s = lp + "attention/query";
        const std::string k_s = lp + "attention/key";
        const std::string v_s = lp + "attention/value";
        const std::string qkv = lp + "attention/qkv";
        const std::array<std::string_view, 3> qkv_parts{q_s, k_s, v_s};
        dev_comp.emplace(qkv, artifact::concat_bindings(reader, qkv_parts));
        const std::uint64_t tp_div = shard_tp ? topo.config.tp_size : 1U;
        add_spec(dev_specs, qkv, {HqD + 2 * HkD, H},
                 shard_tp ? stage_fused_row_sharded(role, tp_axis, {HqD, HkD, HkD})
                          : stage_replicated(role),
                 WeightUsage::LinearMatrix,
                 static_cast<std::uint32_t>(std::gcd(HqD / tp_div, HkD / tp_div)));
        add_spec(dev_specs, lp + "attention/query_norm", {D}, stage_replicated(role));
        add_spec(dev_specs, lp + "attention/key_norm", {D}, stage_replicated(role));
        add_spec(dev_specs, lp + "attention/output", {H, HqD},
                 shard_tp ? stage_col_sharded(role, tp_axis) : stage_replicated(role),
                 WeightUsage::LinearMatrix);

        const std::string g_s  = lp + "mlp/gate";
        const std::string u_s  = lp + "mlp/up";
        const std::string gu_s = lp + "mlp/gate_up";
        const std::array<std::string_view, 2> gu_parts{g_s, u_s};
        dev_comp.emplace(gu_s, artifact::concat_bindings(reader, gu_parts));
        add_spec(dev_specs, gu_s, {2 * I, H},
                 shard_tp ? stage_fused_row_sharded(role, tp_axis, {I, I}) : stage_replicated(role),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, lp + "mlp/down", {H, I},
                 shard_tp ? stage_col_sharded(role, tp_axis) : stage_replicated(role),
                 WeightUsage::LinearMatrix);

        if (df.is_v2) {
            const std::uint64_t Kconv  = df.conv_kernel_size;
            const std::uint64_t Groups = H / df.conv_group_size;
            add_spec(dev_specs, lp + "attention_conv/base_kernel", {2, Kconv, H},
                     stage_replicated(role));
            add_spec(dev_specs, lp + "attention_conv/kernel_projection", {2 * Kconv * Groups, H},
                     stage_replicated(role), WeightUsage::LinearMatrix);
            add_spec(dev_specs, lp + "mlp_conv/base_kernel", {2, Kconv, H},
                     stage_replicated(role));
            add_spec(dev_specs, lp + "mlp_conv/kernel_projection", {2 * Kconv * Groups, H},
                     stage_replicated(role), WeightUsage::LinearMatrix);
        }
    }

    if (df.is_v2) {
        add_spec(dev_specs, pref + "/candidate_selector/hidden_projection", {df.selector_rank, H},
                 stage_replicated(role), WeightUsage::LinearMatrix);
        add_spec(dev_specs, pref + "/candidate_selector/predecessor_codebook",
                 {V, df.selector_rank}, stage_replicated(role), WeightUsage::LookupTable);
        add_spec(dev_specs, pref + "/candidate_selector/successor_codebook", {V, df.selector_rank},
                 stage_replicated(role), WeightUsage::LookupTable);
    }
}

} // namespace

Qwen4ShardingPlan build_sharding_plan(const artifact::Reader& reader, const Qwen4Config& cfg,
                                      const model::ExecutionTopology& topo,
                                      const Qwen4LoadOptions& opts) {
    Qwen4ShardingPlan plan{};
    const auto& tc        = cfg.text;
    const std::uint64_t H = tc.hidden_size;
    const std::uint64_t V = tc.vocab_size;

    const std::uint32_t tp_sz = topo.config.tp_size;
    const bool shard_attn     = (tp_sz > 1U);
    const bool shard_gdn_pcp  = (!shard_attn && topo.config.pcp_size > 1U);
    const bool shard_gdn      = shard_attn || shard_gdn_pcp;
    const auto gdn_axis       = shard_attn ? model::ParallelAxis::Tp : model::ParallelAxis::Pcp;
    const bool shard_vtp        = (topo.config.resolved_vocab_tp() > 1U);
    const auto vtp_axis         = model::ParallelAxis::VocabTp;

    // 1. Text Stem & Terminal HC + Output Head (no text/final_norm in Qwen4)
    add_spec(plan.device_specs, "text/token_embedding", {V, H},
             stage_replicated(model::StageRole::Embedding), WeightUsage::LookupTable);
    const bool want_mtp    = opts.load_mtp && cfg.mtp.present;
    const bool want_dflash = opts.load_dflash && cfg.dflash.present;
    if (topo.config.pp_size > 1U && (want_mtp || want_dflash)) {
        const std::string emb_src =
            want_mtp && has_binding(reader, "mtp/token_embedding") ? "mtp/token_embedding"
                                                                   : "text/token_embedding";
        const std::array<std::string_view, 1> emb_ref{emb_src};
        plan.device_composites.emplace("draft/token_embedding",
                                       artifact::concat_bindings(reader, emb_ref));
        add_spec(plan.device_specs, "draft/token_embedding", {V, H},
                 stage_replicated(model::StageRole::LmHead), WeightUsage::LookupTable);
    }

    bool dummy_final_fused = false;
    register_hc_block(reader, tc, "text/final_hc/", /*is_final=*/true, model::StageRole::LmHead, 0,
                      dummy_final_fused, plan.device_specs, plan.device_composites);

    add_spec(plan.device_specs, "text/output_head", {V, H},
             shard_vtp ? stage_row_sharded(model::StageRole::LmHead, vtp_axis)
                       : stage_replicated(model::StageRole::LmHead),
             WeightUsage::LinearMatrix);

    // 2. Text Backbone Layers
    plan.text_layer_layouts.resize(tc.num_hidden_layers);
    for (std::uint32_t l = 0; l < tc.num_hidden_layers; ++l) {
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        auto& lay           = plan.text_layer_layouts[l];

        // Attention HC
        register_hc_block(reader, tc, p + "attention_hc/", /*is_final=*/false,
                          model::StageRole::Layer, l, lay.attn_hc_fused, plan.device_specs,
                          plan.device_composites);

        // Mixer (GDN or QSA)
        if (tc.layer_types[l] == MixerKind::Gdn) {
            const std::uint64_t Kq = tc.gdn.key_width();
            const std::uint64_t Kv = tc.gdn.value_width();
            const std::uint64_t Hv = tc.gdn.value_heads;
            const std::uint64_t Dv = tc.gdn.value_dim;
            const std::uint64_t Kc = tc.gdn.conv_width;
            const std::uint64_t Cc = tc.gdn.conv_channels();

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
                        {tpr * l_kq, (tpr + 1U) * l_kq},
                        {Kq + tpr * l_kq, Kq + (tpr + 1U) * l_kq},
                        {2 * Kq + tpr * l_kv, 2 * Kq + (tpr + 1U) * l_kv},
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
            register_qsa_block(reader, tc, topo, p, model::StageRole::Layer, l, lay,
                               plan.device_specs, plan.device_composites);
        }

        // Optional PLE layer weights (small gate/conv/proj weights always device-resident on owning PP stage)
        if (tc.ple.has_value() && tc.ple->layer == l) {
            const std::string pp_ple = p + "ple/";
            const std::uint64_t W    = tc.residual_width();
            const std::uint64_t Hple = tc.ple->embedding;
            const std::uint64_t Kc   = tc.ple->conv_width;

            const std::string pk = pp_ple + "key";
            const std::string pv = pp_ple + "value";
            plan.ple_kv_fused    = same_physical_object(reader, pk, pv);
            if (plan.ple_kv_fused) {
                const std::string pkv = pp_ple + "key_value";
                const std::array<std::string_view, 2> parts{pk, pv};
                plan.device_composites.emplace(pkv, artifact::concat_bindings(reader, parts));
                add_spec(plan.device_specs, pkv, {W + H, Hple},
                         stage_replicated(model::StageRole::Layer, l), WeightUsage::LinearMatrix,
                         static_cast<std::uint32_t>(std::gcd(W, H)));
            } else {
                add_spec(plan.device_specs, pk, {W, Hple},
                         stage_replicated(model::StageRole::Layer, l), WeightUsage::LinearMatrix);
                add_spec(plan.device_specs, pv, {H, Hple},
                         stage_replicated(model::StageRole::Layer, l), WeightUsage::LinearMatrix);
            }

            add_spec(plan.device_specs, pp_ple + "norm_key", {W},
                     stage_replicated(model::StageRole::Layer, l));
            add_spec(plan.device_specs, pp_ple + "norm_query", {W},
                     stage_replicated(model::StageRole::Layer, l));
            add_spec(plan.device_specs, pp_ple + "norm_conv", {W},
                     stage_replicated(model::StageRole::Layer, l));
            add_spec(plan.device_specs, pp_ple + "convolution", {Kc, W},
                     stage_replicated(model::StageRole::Layer, l));
        }

        // FFN HC + Dense or MoE FFN
        register_hc_block(reader, tc, p + (tc.is_moe ? "moe_hc/" : "ffn_hc/"), /*is_final=*/false,
                          model::StageRole::Layer, l, lay.ffn_hc_fused, plan.device_specs,
                          plan.device_composites);
        if (!tc.is_moe) {
            register_dense_ffn_block(reader, tc, topo, p, model::StageRole::Layer, l,
                                     plan.device_specs, plan.device_composites);
        } else {
            register_moe_block(reader, tc, topo, p, model::StageRole::Layer, l,
                               opts.offload_moe_experts, plan.device_specs, plan.device_composites,
                               plan.host_expert_specs, plan.host_expert_composites);
        }
    }

    // 3. Optional Vision
    if (opts.load_vision && cfg.vision.has_value()) {
        qwen::vision::register_vision_weight_specs(reader, *cfg.vision, plan.device_specs,
                                                   plan.device_composites);
    }

    // 4. Optional Full-Vocab Proposal Head
    if (opts.load_proposal && tc.has_proposal_head && has_binding(reader, "proposal/head")) {
        add_spec(plan.device_specs, "proposal/head", {V, H},
                 shard_vtp ? stage_row_sharded(model::StageRole::LmHead, vtp_axis)
                           : stage_replicated(model::StageRole::LmHead),
                 WeightUsage::LinearMatrix);
    }

    // 5. Optional MTP (4H conditioning + 1L QSA + Dense/MoE + final_hc)
    if (want_mtp) {
        const auto mrole      = model::StageRole::Draft;
        const std::uint64_t W = tc.residual_width();
        add_spec(plan.device_specs, "mtp/pre_fc_embedding_norm", {H}, stage_replicated(mrole));
        add_spec(plan.device_specs, "mtp/pre_fc_hidden_norm", {W}, stage_replicated(mrole));
        add_spec(plan.device_specs, "mtp/fc_embedding", {H, H}, stage_replicated(mrole),
                 WeightUsage::LinearMatrix);
        add_spec(plan.device_specs, "mtp/fc_hidden", {H, H}, stage_replicated(mrole),
                 WeightUsage::LinearMatrix);

        const std::string mp = "mtp/layers/0/";
        register_hc_block(reader, tc, mp + "attention_hc/", /*is_final=*/false, mrole, 0,
                          plan.mtp_layout.attn_hc_fused, plan.device_specs, plan.device_composites);
        register_qsa_block(reader, tc, topo, mp, mrole, 0, plan.mtp_layout, plan.device_specs,
                           plan.device_composites);
        register_hc_block(reader, tc, mp + (tc.is_moe ? "moe_hc/" : "ffn_hc/"), /*is_final=*/false,
                          mrole, 0, plan.mtp_layout.ffn_hc_fused, plan.device_specs,
                          plan.device_composites);
        if (!tc.is_moe) {
            register_dense_ffn_block(reader, tc, topo, mp, mrole, 0, plan.device_specs,
                                     plan.device_composites);
        } else {
            // Keep MTP experts GPU-resident so speculative draft steps never stall on CPU offload.
            register_moe_block(reader, tc, topo, mp, mrole, 0, /*offload_experts=*/false,
                               plan.device_specs, plan.device_composites, plan.host_expert_specs,
                               plan.host_expert_composites);
        }
        bool dummy_mtp_final = false;
        register_hc_block(reader, tc, "mtp/final_hc/", /*is_final=*/true, mrole, 0, dummy_mtp_final,
                          plan.device_specs, plan.device_composites);
    }

    // 6. Optional Causal DFlash2
    if (want_dflash) {
        register_dflash_block(reader, tc, cfg.dflash, topo, plan.device_specs,
                              plan.device_composites);
    }

    return plan;
}

PleDeviceShardingPlan build_ple_device_sharding_plan(const artifact::Reader& ngram_reader,
                                                     const Qwen4Config& cfg,
                                                     const Qwen4LoadOptions& opts) {
    PleDeviceShardingPlan plan{};
    if (!cfg.text.ple.has_value() || !opts.load_device_ple ||
        !opts.ple_device_shards.owns_ple_layer) {
        return plan;
    }
    const std::uint32_t l      = cfg.text.ple->layer;
    const std::string pp_ple   = "text/layers/" + std::to_string(l) + "/ple/";
    const auto& tb             = ngram_reader.directory().bindings.at(pp_ple + "table");
    const auto n_shards        = static_cast<std::uint32_t>(tb.parts.size());
    std::uint32_t next_id      = 0U;

    // Device PLE table shards are loaded as whole-tensor objects (never row-sliced on 4 KiB paged layouts).
    for (std::uint32_t s = 0; s < n_shards; ++s) {
        const auto& part = tb.parts[s];
        const auto& g    = ngram_reader.geometry(part.object);
        artifact::Binding sb{};
        sb.parts.push_back(part);
        sb.elements     = g.elements;
        sb.whole_object = true;
        const std::string skey = pp_ple + "table/" + std::to_string(s);
        plan.device_composites.emplace(skey, std::move(sb));

        const bool keep =
            (s >= opts.ple_device_shards.shard_begin && s < opts.ple_device_shards.shard_end);
        model::ShardingRule sr{};
        sr.kind       = model::ShardingKind::StageOwned;
        sr.inner_kind = model::ShardingKind::CustomAssembly;
        sr.stage_role = model::StageRole::Layer;
        sr.layer_idx  = l;
        sr.custom     = [keep](const model::WeightParamSpec& ps, const model::ExecutionTopology&,
                               model::RankId) {
            model::RankWeightAssignment a{};
            a.param_id    = ps.param_id;
            a.name        = ps.name;
            a.ownership   = keep ? model::WeightOwnership::Whole : model::WeightOwnership::Omitted;
            a.local_shape = keep ? ps.global_shape : std::vector<std::uint64_t>{};
            return a;
        };
        plan.device_specs.push_back(model::WeightParamSpec{
            next_id++, skey, g.shape, std::move(sr), WeightUsage::LookupTable});
    }
    return plan;
}

} // namespace ninfer::models::qwen4
