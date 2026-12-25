#include "glm5next/sharding.h"

#include "ninfer/core/weight_view.h"

#include <algorithm>
#include <array>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::glm5next {
namespace {

bool has_binding(const artifact::Reader& reader, std::string_view name) {
    return reader.directory().bindings.contains(name);
}

const artifact::Binding& require_binding(const artifact::Reader& reader, std::string_view name) {
    const auto& bs = reader.directory().bindings;
    const auto it  = bs.find(name);
    if (it == bs.end() || it->second.parts.empty()) {
        throw artifact::ArtifactError("glm5next: missing or empty binding " + std::string(name));
    }
    return it->second;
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
                throw artifact::ArtifactError("glm5next: invalid gate/up matrix extent for " +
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
        throw artifact::ArtifactError("glm5next: unsupported MoE gate/up part layout on " +
                                      std::string(gate_name));
    }

    finalize_whole_object(reader, merged);
    return merged;
}

void register_mhc_block(const TextConfig& tc, const std::string& p, model::StageRole role,
                        std::uint32_t layer_idx,
                        std::vector<model::WeightParamSpec>& dev_specs) {
    const std::uint64_t rows = tc.mhc.coefficient_width();
    const std::uint64_t cols = tc.residual_width();
    add_spec(dev_specs, p + "projection", {rows, cols}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, p + "base", {rows}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, p + "scale", {3U}, stage_replicated(role, layer_idx));
}

void register_kda_block(const artifact::Reader& reader, const TextConfig& tc,
                        const model::ExecutionTopology& topo, const std::string& prefix,
                        std::uint32_t layer_idx, LayerProjectionLayout& layout,
                        std::vector<model::WeightParamSpec>& dev_specs,
                        artifact::CompositeBindingMap& dev_comp) {
    const auto role           = model::StageRole::Layer;
    const std::uint64_t H     = tc.hidden_size;
    const std::uint64_t Hk    = tc.kda.heads;
    const std::uint64_t D     = tc.kda.head_dim;
    const std::uint64_t W     = tc.kda.width();
    const std::uint64_t R     = tc.kda.gate_lowrank;
    const std::uint64_t Kc    = tc.kda.conv_width;
    const std::uint64_t Cc    = tc.kda.conv_channels();
    const std::uint32_t tp_sz = topo.config.tp_size;
    const bool shard_tp       = (tp_sz > 1U);
    if ((Hk % tp_sz) != 0U) {
        throw std::invalid_argument("glm5next: KDA heads must be divisible by tp_size");
    }

    const std::string k = prefix + "kda/";

    // Q/K/V fused along row axis -> 3 equal segments of W = heads * head_dim
    const std::string q_s   = k + "query";
    const std::string k_s   = k + "key";
    const std::string v_s   = k + "value";
    const std::string qkv_s = k + "qkv";
    const std::array<std::string_view, 3> qkv_parts{q_s, k_s, v_s};
    dev_comp.emplace(qkv_s, artifact::concat_bindings(reader, qkv_parts));
    add_spec(dev_specs, qkv_s, {3U * W, H},
             shard_tp ? stage_fused_row_sharded(role, model::ParallelAxis::Tp, {W, W, W}, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);

    // Control {beta, forget_a, gate_a}: detect shared physical contiguous object + format
    struct CtrlEntry {
        KdaControlSlot slot;
        std::string name;
        std::uint64_t rows;
        artifact::Part part;
        bool single_part;
    };
    const std::string beta_s = k + "beta";
    const std::string fa_s   = k + "forget_a";
    const std::string ga_s   = k + "gate_a";
    const auto& b_beta       = require_binding(reader, beta_s);
    const auto& b_fa         = require_binding(reader, fa_s);
    const auto& b_ga         = require_binding(reader, ga_s);

    std::array<CtrlEntry, 3> ctrl_entries{{
        {KdaControlSlot::Beta, beta_s, Hk, b_beta.parts[0], b_beta.parts.size() == 1U},
        {KdaControlSlot::ForgetA, fa_s, R, b_fa.parts[0], b_fa.parts.size() == 1U},
        {KdaControlSlot::GateA, ga_s, R, b_ga.parts[0], b_ga.parts.size() == 1U},
    }};

    bool can_fuse_ctrl = ctrl_entries[0].single_part && ctrl_entries[1].single_part &&
                         ctrl_entries[2].single_part &&
                         ctrl_entries[0].part.object == ctrl_entries[1].part.object &&
                         ctrl_entries[0].part.object == ctrl_entries[2].part.object;
    if (can_fuse_ctrl) {
        std::sort(ctrl_entries.begin(), ctrl_entries.end(),
                  [](const CtrlEntry& a, const CtrlEntry& b) {
                      return a.part.begin < b.part.begin;
                  });
        can_fuse_ctrl = (ctrl_entries[0].part.end == ctrl_entries[1].part.begin) &&
                        (ctrl_entries[1].part.end == ctrl_entries[2].part.begin);
    }

    layout.kda_control_fused = can_fuse_ctrl;
    if (can_fuse_ctrl) {
        const std::string ctrl_s = k + "control";
        const std::array<std::string_view, 3> ctrl_names{
            ctrl_entries[0].name, ctrl_entries[1].name, ctrl_entries[2].name};
        dev_comp.emplace(ctrl_s, artifact::concat_bindings(reader, ctrl_names));
        std::vector<model::SegmentSpec> segs;
        segs.reserve(3U);
        for (std::size_t i = 0; i < 3U; ++i) {
            layout.kda_control_order[i] = ctrl_entries[i].slot;
            const bool split_seg        = shard_tp && (ctrl_entries[i].slot == KdaControlSlot::Beta);
            segs.push_back(model::SegmentSpec{
                .extent        = ctrl_entries[i].rows,
                .kind          = split_seg ? model::ShardingKind::RowSharded
                                           : model::ShardingKind::Replicated,
                .parallel_axis = model::ParallelAxis::Tp,
            });
        }
        add_spec(dev_specs, ctrl_s, {Hk + 2U * R, H},
                 shard_tp ? stage_mixed_segments(role, std::move(segs), layer_idx)
                          : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    } else {
        layout.kda_control_order = {KdaControlSlot::Beta, KdaControlSlot::ForgetA,
                                    KdaControlSlot::GateA};
        add_spec(dev_specs, beta_s, {Hk, H},
                 shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, layer_idx)
                          : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, fa_s, {R, H}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, ga_s, {R, H}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    }

    add_spec(dev_specs, k + "forget_b", {W, R},
             shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, k + "gate_b", {W, R},
             shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, k + "a_log", {Hk},
             shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, layer_idx)
                      : stage_replicated(role, layer_idx));
    add_spec(dev_specs, k + "dt_bias", {W},
             shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, layer_idx)
                      : stage_replicated(role, layer_idx));

    // Verify kda/convolution geometry is [conv_width, 3*width] (row-major; binds as [3*local_width, conv_width]).
    const std::string conv_s = k + "convolution";
    const auto& conv_b       = require_binding(reader, conv_s);
    if (conv_b.whole_object) {
        const auto& cg = reader.geometry(conv_b.parts[0].object);
        if (cg.shape.size() != 2U || cg.shape[0] != Kc || cg.shape[1] != Cc) {
            throw artifact::ArtifactError("glm5next: " + conv_s +
                                          " must have physical shape [conv_width, 3*width]");
        }
    } else if (conv_b.elements != Kc * Cc) {
        throw artifact::ArtifactError("glm5next: " + conv_s + " element count mismatch");
    }
    if (shard_tp) {
        model::ShardingRule conv_rule{};
        conv_rule.kind       = model::ShardingKind::StageOwned;
        conv_rule.axis       = model::ParallelAxis::Tp;
        conv_rule.inner_kind = model::ShardingKind::CustomAssembly;
        conv_rule.stage_role = role;
        conv_rule.layer_idx  = layer_idx;
        conv_rule.custom     = [W, Kc](const model::WeightParamSpec& ps,
                                       const model::ExecutionTopology& tp, model::RankId rid) {
            const auto& c   = tp.rank(rid);
            const auto tpsz = c.tp.size;
            const auto tpr  = c.tp.rank;
            const auto l_w  = W / tpsz;
            model::RankWeightAssignment a{};
            a.param_id    = ps.param_id;
            a.name        = ps.name;
            a.ownership   = model::WeightOwnership::Sliced;
            a.slice_axis  = 1;
            a.local_shape = {Kc, 3U * l_w};
            a.axis_slices = {
                {tpr * l_w, (tpr + 1U) * l_w},
                {W + tpr * l_w, W + (tpr + 1U) * l_w},
                {2U * W + tpr * l_w, 2U * W + (tpr + 1U) * l_w},
            };
            return a;
        };
        add_spec(dev_specs, conv_s, {Kc, Cc}, std::move(conv_rule));
    } else {
        add_spec(dev_specs, conv_s, {Kc, Cc}, stage_replicated(role, layer_idx));
    }

    add_spec(dev_specs, k + "norm", {D}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, k + "output", {H, W},
             shard_tp ? stage_col_sharded(role, model::ParallelAxis::Tp, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
}

void register_mla_block(const artifact::Reader& reader, const TextConfig& tc,
                        const model::ExecutionTopology& topo, const std::string& prefix,
                        model::StageRole role, std::uint32_t layer_idx, MlaLayerPacking& packing,
                        std::vector<model::WeightParamSpec>& dev_specs,
                        artifact::CompositeBindingMap& dev_comp) {
    const auto& m              = tc.mla;
    const std::uint64_t H      = tc.hidden_size;
    const std::uint64_t Hq     = m.heads;
    const std::uint64_t Dq     = m.query_dim;
    const std::uint64_t Dv     = m.value_dim;
    const std::uint64_t Rq     = m.query_lowrank;
    const std::uint64_t Dc     = m.latent_dim;
    const std::uint64_t Hi     = m.index_heads;
    const std::uint64_t Di     = m.index_dim;
    const std::uint64_t HqD    = m.query_width();
    const std::uint64_t HqDv   = m.output_width();
    const std::uint64_t HiDi   = m.index_query_width();
    const std::uint32_t tp_sz  = topo.config.tp_size;
    const std::uint32_t dcp_sz = std::max<std::uint32_t>(1U, topo.config.dcp_size);
    const bool shard_tp        = (tp_sz > 1U);
    if ((tp_sz % dcp_sz) != 0U) {
        throw std::invalid_argument("glm5next: tp_size must be divisible by dcp_size");
    }
    const std::uint32_t mla_head_tp = tp_sz / dcp_sz;
    if ((Hq % tp_sz) != 0U || (Hq % mla_head_tp) != 0U) {
        throw std::invalid_argument("glm5next: MLA query heads must be divisible by tp_size");
    }

    const std::string a = prefix + "attention/";

    // 1. Auto-detect physical object grouping for the 5-way prepare projections
    //    (covers Fused5Way, Split2And3, Split4And1, or arbitrary 1..5 physical groupings).
    struct PrepEntry {
        MlaPrepareSlot slot;
        std::string name;
        std::uint64_t rows;
        bool single_part;
        std::uint32_t obj_index;
        std::uint64_t elem_begin;
        std::uint64_t elem_end;
        std::size_t first_obj_order;
    };
    const std::array<std::pair<MlaPrepareSlot, std::uint64_t>, kMlaPrepareSlotCount> slot_defs{{
        {MlaPrepareSlot::Latent, Dc},
        {MlaPrepareSlot::IndexKey, Di},
        {MlaPrepareSlot::PoolGate, Di},
        {MlaPrepareSlot::QueryA, Rq},
        {MlaPrepareSlot::IndexWeight, Hi},
    }};

    std::vector<PrepEntry> entries;
    entries.reserve(kMlaPrepareSlotCount);
    std::vector<std::uint32_t> seen_objects;
    for (const auto& [slot, rows] : slot_defs) {
        std::string name  = a + std::string(mla_prepare_slot_suffix(slot));
        const auto& b     = require_binding(reader, name);
        const bool single = (b.parts.size() == 1U);
        const std::uint32_t oid = b.parts[0].object.index;
        std::size_t order       = seen_objects.size();
        if (single) {
            const auto it = std::ranges::find(seen_objects, oid);
            if (it == seen_objects.end()) {
                seen_objects.push_back(oid);
            } else {
                order = static_cast<std::size_t>(it - seen_objects.begin());
            }
        } else {
            // Keep multi-part bindings in their own isolated group.
            order = seen_objects.size() + entries.size() + 1U;
        }
        entries.push_back(PrepEntry{
            .slot            = slot,
            .name            = std::move(name),
            .rows            = rows,
            .single_part     = single,
            .obj_index       = oid,
            .elem_begin      = b.parts[0].begin,
            .elem_end        = b.parts[0].end,
            .first_obj_order = order,
        });
    }

    std::stable_sort(entries.begin(), entries.end(), [](const PrepEntry& x, const PrepEntry& y) {
        if (x.first_obj_order != y.first_obj_order) {
            return x.first_obj_order < y.first_obj_order;
        }
        return x.elem_begin < y.elem_begin;
    });

    packing.prepare_groups.clear();
    std::size_t idx = 0;
    while (idx < entries.size()) {
        std::size_t end = idx + 1U;
        if (entries[idx].single_part) {
            while (end < entries.size() && entries[end].single_part &&
                   entries[end].obj_index == entries[idx].obj_index &&
                   entries[end - 1U].elem_end == entries[end].elem_begin) {
                ++end;
            }
        }

        MlaPrepareGroupPlan grp{};
        std::uint64_t row_cursor = 0U;
        if (end - idx == 1U) {
            grp.param_name = entries[idx].name;
            grp.total_rows = entries[idx].rows;
            grp.members.push_back(
                MlaPrepareSlotPlacement{entries[idx].slot, 0U, entries[idx].rows});
        } else {
            grp.param_name = a + "prepare_group_" + std::to_string(packing.prepare_groups.size());
            std::vector<std::string_view> part_names;
            part_names.reserve(end - idx);
            for (std::size_t j = idx; j < end; ++j) {
                part_names.push_back(entries[j].name);
                grp.members.push_back(
                    MlaPrepareSlotPlacement{entries[j].slot, row_cursor, entries[j].rows});
                row_cursor += entries[j].rows;
            }
            grp.total_rows = row_cursor;
            dev_comp.emplace(grp.param_name, artifact::concat_bindings(reader, part_names));
        }

        add_spec(dev_specs, grp.param_name, {grp.total_rows, H},
                 stage_replicated(role, layer_idx), WeightUsage::LinearMatrix);
        packing.prepare_groups.push_back(std::move(grp));
        idx = end;
    }

    // 2. query_b + index_query: fuse into MixedSegmentSharded when physically contiguous in one object
    const std::string qb_s = a + "query_b";
    const std::string iq_s = a + "index_query";
    const auto& b_qb       = require_binding(reader, qb_s);
    const auto& b_iq       = require_binding(reader, iq_s);
    bool qb_iq_fused       = false;
    bool qb_before_iq      = true;
    if (b_qb.parts.size() == 1U && b_iq.parts.size() == 1U &&
        b_qb.parts[0].object == b_iq.parts[0].object) {
        if (b_qb.parts[0].end == b_iq.parts[0].begin) {
            qb_iq_fused  = true;
            qb_before_iq = true;
        } else if (b_iq.parts[0].end == b_qb.parts[0].begin) {
            qb_iq_fused  = true;
            qb_before_iq = false;
        }
    }
    packing.query_index_fused  = qb_iq_fused;
    packing.query_before_index = qb_before_iq;

    if (qb_iq_fused) {
        const std::string qi_s = a + "query_index";
        const std::array<std::string_view, 2> qi_parts =
            qb_before_iq ? std::array<std::string_view, 2>{qb_s, iq_s}
                         : std::array<std::string_view, 2>{iq_s, qb_s};
        dev_comp.emplace(qi_s, artifact::concat_bindings(reader, qi_parts));
        const model::SegmentSpec qb_seg{
            .extent        = HqD,
            .kind          = shard_tp ? model::ShardingKind::RowSharded
                                      : model::ShardingKind::Replicated,
            .parallel_axis = model::ParallelAxis::Tp,
        };
        const model::SegmentSpec iq_seg{
            .extent        = HiDi,
            .kind          = model::ShardingKind::Replicated,
            .parallel_axis = model::ParallelAxis::Tp,
        };
        std::vector<model::SegmentSpec> segs =
            qb_before_iq ? std::vector<model::SegmentSpec>{qb_seg, iq_seg}
                         : std::vector<model::SegmentSpec>{iq_seg, qb_seg};
        const std::uint64_t local_hqd = shard_tp ? (HqD / topo.config.tp_size) : HqD;
        add_spec(dev_specs, qi_s, {HqD + HiDi, Rq},
                 shard_tp ? stage_mixed_segments(role, std::move(segs), layer_idx)
                          : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix,
                 static_cast<std::uint32_t>(std::gcd(local_hqd, HiDi)));
    } else {
        add_spec(dev_specs, qb_s, {HqD, Rq},
                 shard_tp ? stage_row_sharded(role, model::ParallelAxis::Tp, layer_idx)
                          : stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, iq_s, {HiDi, Rq}, stage_replicated(role, layer_idx),
                 WeightUsage::LinearMatrix);
    }

    // 3. key_up / value_up: sharded over mla_head_tp = tp / dcp (replicated within each DCP group).
    //    When dcp == tp (mla_head_tp == 1), every rank retains all Hq=64 heads.
    auto make_factor_rule = [&](std::uint64_t head_dim) -> model::ShardingRule {
        if (mla_head_tp <= 1U) { return stage_replicated(role, layer_idx); }
        if (dcp_sz <= 1U) { return stage_row_sharded(role, model::ParallelAxis::Tp, layer_idx); }
        model::ShardingRule r{};
        r.kind       = model::ShardingKind::StageOwned;
        r.axis       = model::ParallelAxis::Tp;
        r.inner_kind = model::ShardingKind::CustomAssembly;
        r.stage_role = role;
        r.layer_idx  = layer_idx;
        r.custom     = [Hq, head_dim, Dc, mla_head_tp, dcp_sz](
                           const model::WeightParamSpec& ps, const model::ExecutionTopology& tp,
                           model::RankId rid) {
            const auto& c       = tp.rank(rid);
            const auto lane     = c.tp.rank / dcp_sz;
            const auto local_hq = Hq / mla_head_tp;
            model::RankWeightAssignment asg{};
            asg.param_id    = ps.param_id;
            asg.name        = ps.name;
            asg.ownership   = model::WeightOwnership::Sliced;
            asg.slice_axis  = 0;
            asg.local_shape = {local_hq, head_dim, Dc};
            asg.axis_slices = {{lane * local_hq, (lane + 1U) * local_hq}};
            return asg;
        };
        return r;
    };
    add_spec(dev_specs, a + "key_up", {Hq, Dq, Dc}, make_factor_rule(Dq));
    add_spec(dev_specs, a + "value_up", {Hq, Dv, Dc}, make_factor_rule(Dv));

    // 4. Output projection & norms / pool_ape
    add_spec(dev_specs, a + "output", {H, HqDv},
             shard_tp ? stage_col_sharded(role, model::ParallelAxis::Tp, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, a + "query_norm", {Rq}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, a + "latent_norm", {Dc}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, a + "index_norm", {Di}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, a + "index_bias", {Di}, stage_replicated(role, layer_idx));
    add_spec(dev_specs, a + "pool_ape", {m.pool_size, Di}, stage_replicated(role, layer_idx));
}

void register_dense_mlp_block(const artifact::Reader& reader, const TextConfig& tc,
                              const model::ExecutionTopology& topo, const std::string& prefix,
                              model::StageRole role, std::uint32_t layer_idx,
                              std::vector<model::WeightParamSpec>& dev_specs,
                              artifact::CompositeBindingMap& dev_comp) {
    const std::uint64_t H   = tc.hidden_size;
    const std::uint64_t Id  = tc.dense_intermediate;
    const std::uint32_t tp  = topo.config.tp_size;
    const bool shard_tp     = (tp > 1U);
    if ((Id % tp) != 0U) {
        throw std::invalid_argument("glm5next: dense_intermediate must be divisible by tp_size");
    }
    const std::string g_s  = prefix + "mlp/gate";
    const std::string u_s  = prefix + "mlp/up";
    const std::string gu_s = prefix + "mlp/gate_up";
    const std::array<std::string_view, 2> parts{g_s, u_s};
    dev_comp.emplace(gu_s, artifact::concat_bindings(reader, parts));
    add_spec(dev_specs, gu_s, {2U * Id, H},
             shard_tp ? stage_fused_row_sharded(role, model::ParallelAxis::Tp, {Id, Id}, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, prefix + "mlp/down", {H, Id},
             shard_tp ? stage_col_sharded(role, model::ParallelAxis::Tp, layer_idx)
                      : stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
}

void register_moe_block(const artifact::Reader& reader, const TextConfig& tc,
                        const model::ExecutionTopology& topo, const std::string& prefix,
                        model::StageRole role, std::uint32_t layer_idx,
                        std::vector<model::WeightParamSpec>& dev_specs,
                        artifact::CompositeBindingMap& dev_comp) {
    const std::uint64_t H   = tc.hidden_size;
    const std::uint64_t E   = tc.moe.experts;
    const std::uint64_t Ir  = tc.moe.intermediate;
    const std::uint64_t Is  = tc.moe.shared_intermediate();
    const std::uint32_t ep  = topo.config.ep_size;
    const std::uint32_t etp = topo.config.resolved_etp();
    const bool use_ep       = (ep > 1U);
    const bool use_etp      = (etp > 1U);
    if ((E % ep) != 0U || (Ir % etp) != 0U || (Is % etp) != 0U) {
        throw std::invalid_argument(
            "glm5next: MoE experts/intermediate/shared must be divisible by ep/etp");
    }

    add_spec(dev_specs, prefix + "moe/router", {E, H}, stage_replicated(role, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, prefix + "moe/correction_bias", {E}, stage_replicated(role, layer_idx));

    // Shared expert sharded over ETP to fuse cleanly into the MoE backend's reduction domain.
    const model::ParallelAxis shared_axis = model::ParallelAxis::Etp;
    const std::string sg_name             = prefix + "moe/shared/gate";
    const std::string su_name             = prefix + "moe/shared/up";
    const std::string sgu_name            = prefix + "moe/shared/gate_up";
    const std::array<std::string_view, 2> sgu_parts{sg_name, su_name};
    dev_comp.emplace(sgu_name, artifact::concat_bindings(reader, sgu_parts));
    add_spec(dev_specs, sgu_name, {2U * Is, H},
             stage_fused_row_sharded(role, shared_axis, {Is, Is}, layer_idx),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, prefix + "moe/shared/down", {H, Is},
             stage_col_sharded(role, shared_axis, layer_idx), WeightUsage::LinearMatrix);

    // Routed experts: bank-level interleaved [E, 2*Ir, H] and [E, H, Ir]
    const std::string egu_name = prefix + "moe/experts/gate_up";
    const std::string edn_name = prefix + "moe/experts/down";
    const std::array<std::string_view, 1> dn_parts{edn_name};
    dev_comp.emplace(egu_name,
                     build_interleaved_expert_gate_up_binding(
                         reader, prefix + "moe/experts/gate", prefix + "moe/experts/up", E, Ir, H));
    dev_comp.emplace(edn_name, artifact::concat_bindings(reader, dn_parts));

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

    add_spec(dev_specs, egu_name, {E, 2U * Ir, H}, std::move(gu_rule), WeightUsage::ExpertBank);
    add_spec(dev_specs, edn_name, {E, H, Ir}, std::move(dn_rule), WeightUsage::ExpertBank);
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
    const std::uint32_t tp  = topo.config.tp_size;
    const bool shard_tp     = (tp > 1U);
    if ((df.num_attention_heads % tp) != 0U || (df.num_key_value_heads % tp) != 0U ||
        (I % tp) != 0U) {
        throw std::invalid_argument("glm5next: DFlash2 heads/intermediate must divide by tp_size");
    }
    const auto tp_axis      = model::ParallelAxis::Tp;
    const auto role         = model::StageRole::Draft;
    const std::string& pref = df.binding_prefix;

    const std::string fp_name = pref + "/feature_projection";
    const bool shard_fp =
        common::dflash::can_tp_row_shard_feature_projection(reader, fp_name, H, tp);
    add_spec(dev_specs, fp_name, {H, Ft},
             shard_fp ? stage_row_sharded(role, tp_axis) : stage_replicated(role),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, pref + "/context_norm", {H}, stage_replicated(role));
    add_spec(dev_specs, pref + "/final_norm", {H}, stage_replicated(role));

    for (std::uint32_t l = 0; l < df.num_hidden_layers; ++l) {
        const std::string lp = pref + "/layers/" + std::to_string(l) + "/";
        add_spec(dev_specs, lp + "input_norm", {H}, stage_replicated(role));
        add_spec(dev_specs, lp + "post_attention_norm", {H}, stage_replicated(role));

        // Reorders physical (key, value, query) into logical [Q, K, V] via concat_bindings.
        const std::string q_s = lp + "attention/query";
        const std::string k_s = lp + "attention/key";
        const std::string v_s = lp + "attention/value";
        const std::string qkv = lp + "attention/qkv";
        const std::array<std::string_view, 3> qkv_parts{q_s, k_s, v_s};
        dev_comp.emplace(qkv, artifact::concat_bindings(reader, qkv_parts));
        const std::uint64_t df_tp_div = shard_tp ? tp : 1U;
        add_spec(dev_specs, qkv, {HqD + 2U * HkD, H},
                 shard_tp ? stage_fused_row_sharded(role, tp_axis, {HqD, HkD, HkD})
                          : stage_replicated(role),
                 WeightUsage::LinearMatrix,
                 static_cast<std::uint32_t>(std::gcd(HqD / df_tp_div, HkD / df_tp_div)));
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
        add_spec(dev_specs, gu_s, {2U * I, H},
                 shard_tp ? stage_fused_row_sharded(role, tp_axis, {I, I}) : stage_replicated(role),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, lp + "mlp/down", {H, I},
                 shard_tp ? stage_col_sharded(role, tp_axis) : stage_replicated(role),
                 WeightUsage::LinearMatrix);

        const std::uint64_t Kconv  = df.conv_kernel_size;
        const std::uint64_t Groups = H / df.conv_group_size;
        add_spec(dev_specs, lp + "attention_conv/base_kernel", {2U, Kconv, H},
                 stage_replicated(role));
        add_spec(dev_specs, lp + "attention_conv/kernel_projection", {2U * Kconv * Groups, H},
                 stage_replicated(role), WeightUsage::LinearMatrix);
        add_spec(dev_specs, lp + "mlp_conv/base_kernel", {2U, Kconv, H}, stage_replicated(role));
        add_spec(dev_specs, lp + "mlp_conv/kernel_projection", {2U * Kconv * Groups, H},
                 stage_replicated(role), WeightUsage::LinearMatrix);
    }

    add_spec(dev_specs, pref + "/candidate_selector/hidden_projection", {df.selector_rank, H},
             stage_replicated(role), WeightUsage::LinearMatrix);
    add_spec(dev_specs, pref + "/candidate_selector/predecessor_codebook", {V, df.selector_rank},
             stage_replicated(role), WeightUsage::LookupTable);
    add_spec(dev_specs, pref + "/candidate_selector/successor_codebook", {V, df.selector_rank},
             stage_replicated(role), WeightUsage::LookupTable);
}

void register_vision_block(const artifact::Reader& reader, const VisionConfig& vc,
                           std::vector<model::WeightParamSpec>& dev_specs,
                           artifact::CompositeBindingMap& dev_comp) {
    const auto role        = model::StageRole::Vision; // Stage-0 (pp=0, tp=0, pcp=0) only
    const std::uint64_t H  = vc.hidden;
    const std::uint64_t D  = vc.head_dim();
    const std::uint64_t I  = vc.intermediate;
    const std::uint64_t PW = vc.patch_width();
    const std::uint64_t MW = vc.merge_width();
    const std::uint64_t OH = vc.output_hidden;
    const std::uint64_t MI = vc.merger_intermediate;

    add_spec(dev_specs, "vision/patch_embedding", {H, PW}, stage_replicated(role),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, "vision/patch_embedding_bias", {H}, stage_replicated(role));
    add_spec(dev_specs, "vision/post_norm", {H}, stage_replicated(role));

    for (std::uint32_t l = 0; l < vc.depth; ++l) {
        const std::string p = "vision/layers/" + std::to_string(l) + "/";
        add_spec(dev_specs, p + "input_norm", {H}, stage_replicated(role));
        add_spec(dev_specs, p + "post_attention_norm", {H}, stage_replicated(role));

        const std::string q_s  = p + "attention/query";
        const std::string k_s  = p + "attention/key";
        const std::string v_s  = p + "attention/value";
        const std::string qkv  = p + "attention/qkv";
        const std::string qb_s = p + "attention/query_bias";
        const std::string kb_s = p + "attention/key_bias";
        const std::string vb_s = p + "attention/value_bias";
        const std::string qkvb = p + "attention/qkv_bias";
        const std::array<std::string_view, 3> qkv_parts{q_s, k_s, v_s};
        const std::array<std::string_view, 3> qkvb_parts{qb_s, kb_s, vb_s};
        dev_comp.emplace(qkv, artifact::concat_bindings(reader, qkv_parts));
        auto qkvb_binding = artifact::concat_bindings(reader, qkvb_parts);
        const bool qkvb_whole = qkvb_binding.whole_object;
        dev_comp.emplace(qkvb, std::move(qkvb_binding));
        add_spec(dev_specs, qkv, {3U * H, H}, stage_replicated(role), WeightUsage::LinearMatrix);
        add_spec(dev_specs, qkvb,
                 qkvb_whole ? std::vector<std::uint64_t>{3U * H}
                            : std::vector<std::uint64_t>{3U, H},
                 stage_replicated(role));

        add_spec(dev_specs, p + "attention/query_norm", {D}, stage_replicated(role));
        add_spec(dev_specs, p + "attention/key_norm", {D}, stage_replicated(role));
        add_spec(dev_specs, p + "attention/output", {H, H}, stage_replicated(role),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, p + "attention/output_bias", {H}, stage_replicated(role));

        const std::string g_s   = p + "mlp/gate";
        const std::string u_s   = p + "mlp/up";
        const std::string gu_s  = p + "mlp/gate_up";
        const std::string gb_s  = p + "mlp/gate_bias";
        const std::string ub_s  = p + "mlp/up_bias";
        const std::string gub_s = p + "mlp/gate_up_bias";
        const std::array<std::string_view, 2> gu_parts{g_s, u_s};
        const std::array<std::string_view, 2> gub_parts{gb_s, ub_s};
        dev_comp.emplace(gu_s, artifact::concat_bindings(reader, gu_parts));
        auto gub_binding = artifact::concat_bindings(reader, gub_parts);
        const bool gub_whole = gub_binding.whole_object;
        dev_comp.emplace(gub_s, std::move(gub_binding));
        add_spec(dev_specs, gu_s, {2U * I, H}, stage_replicated(role), WeightUsage::LinearMatrix);
        add_spec(dev_specs, gub_s,
                 gub_whole ? std::vector<std::uint64_t>{2U * I}
                           : std::vector<std::uint64_t>{2U, I},
                 stage_replicated(role));
        add_spec(dev_specs, p + "mlp/down", {H, I}, stage_replicated(role),
                 WeightUsage::LinearMatrix);
        add_spec(dev_specs, p + "mlp/down_bias", {H}, stage_replicated(role));
    }

    add_spec(dev_specs, "vision/downsample", {OH, MW}, stage_replicated(role),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, "vision/downsample_bias", {OH}, stage_replicated(role));
    add_spec(dev_specs, "vision/merger/projection", {OH, OH}, stage_replicated(role),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, "vision/merger/norm_weight", {OH}, stage_replicated(role));
    add_spec(dev_specs, "vision/merger/norm_bias", {OH}, stage_replicated(role));

    const std::array<std::string_view, 2> mg_parts{"vision/merger/gate", "vision/merger/up"};
    dev_comp.emplace("vision/merger/gate_up", artifact::concat_bindings(reader, mg_parts));
    add_spec(dev_specs, "vision/merger/gate_up", {2U * MI, OH}, stage_replicated(role),
             WeightUsage::LinearMatrix);
    add_spec(dev_specs, "vision/merger/down", {OH, MI}, stage_replicated(role),
             WeightUsage::LinearMatrix);
}

} // namespace

Glm5NextShardingPlan build_sharding_plan(const artifact::Reader& reader, const Glm5NextConfig& cfg,
                                         const model::ExecutionTopology& topo,
                                         const Glm5NextLoadOptions& opts) {
    if (opts.offload_moe_experts) {
        throw std::invalid_argument("glm5next: host MoE expert offload is unsupported");
    }

    Glm5NextShardingPlan plan{};
    const auto& tc        = cfg.text;
    const std::uint64_t H = tc.hidden_size;
    const std::uint64_t V = tc.vocab_size;
    const bool shard_vtp  = (topo.config.resolved_vocab_tp() > 1U);
    const auto vtp_axis   = model::ParallelAxis::VocabTp;

    // 1. Embeddings, Final Norm, Output Head, Proposal Head
    add_spec(plan.device_specs, "text/token_embedding", {V, H},
             stage_replicated(model::StageRole::Embedding), WeightUsage::LookupTable);

    const bool want_mtp    = opts.load_mtp && cfg.mtp.present;
    const bool want_dflash = opts.load_dflash && cfg.dflash.present;
    if (topo.config.pp_size > 1U && (want_mtp || want_dflash)) {
        const std::string emb_src =
            (want_mtp && has_binding(reader, "mtp/token_embedding"))
                ? "mtp/token_embedding"
                : ((want_dflash && has_binding(reader, "dflash2/token_embedding"))
                       ? "dflash2/token_embedding"
                       : "text/token_embedding");
        const std::array<std::string_view, 1> emb_ref{emb_src};
        plan.device_composites.emplace("draft/token_embedding",
                                       artifact::concat_bindings(reader, emb_ref));
        add_spec(plan.device_specs, "draft/token_embedding", {V, H},
                 stage_replicated(model::StageRole::LmHead), WeightUsage::LookupTable);
        plan.has_draft_token_embedding = true;
    }

    add_spec(plan.device_specs, "text/final_norm", {H},
             stage_replicated(model::StageRole::LmHead));
    add_spec(plan.device_specs, "text/output_head", {V, H},
             shard_vtp ? stage_row_sharded(model::StageRole::LmHead, vtp_axis)
                       : stage_replicated(model::StageRole::LmHead),
             WeightUsage::LinearMatrix);

    if (opts.load_proposal && tc.has_proposal_head && has_binding(reader, "proposal/head")) {
        add_spec(plan.device_specs, "proposal/head", {V, H},
                 shard_vtp ? stage_row_sharded(model::StageRole::LmHead, vtp_axis)
                           : stage_replicated(model::StageRole::LmHead),
                 WeightUsage::LinearMatrix);
    }

    // 2. Text Backbone Layers
    const std::uint32_t L = tc.num_hidden_layers();
    plan.text_layer_layouts.resize(L);
    for (std::uint32_t l = 0; l < L; ++l) {
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        auto& lay           = plan.text_layer_layouts[l];

        add_spec(plan.device_specs, p + "input_norm", {H},
                 stage_replicated(model::StageRole::Layer, l));
        add_spec(plan.device_specs, p + "post_attention_norm", {H},
                 stage_replicated(model::StageRole::Layer, l));
        register_mhc_block(tc, p + "attention_hc/", model::StageRole::Layer, l, plan.device_specs);
        register_mhc_block(tc, p + "mlp_hc/", model::StageRole::Layer, l, plan.device_specs);

        if (tc.layers[l].mixer == MixerKind::Kda) {
            register_kda_block(reader, tc, topo, p, l, lay, plan.device_specs,
                               plan.device_composites);
        } else {
            register_mla_block(reader, tc, topo, p, model::StageRole::Layer, l, lay.mla,
                               plan.device_specs, plan.device_composites);
        }

        if (tc.layers[l].ffn == FfnKind::Dense) {
            register_dense_mlp_block(reader, tc, topo, p, model::StageRole::Layer, l,
                                     plan.device_specs, plan.device_composites);
        } else {
            register_moe_block(reader, tc, topo, p, model::StageRole::Layer, l, plan.device_specs,
                               plan.device_composites);
        }
    }

    // 3. Optional Vision (Producer-only on Stage-0 rank pp=0, tp=0, pcp=0)
    if (opts.load_vision && cfg.vision.has_value()) {
        register_vision_block(reader, *cfg.vision, plan.device_specs, plan.device_composites);
    }

    // 4. Optional MTP (1-layer MLA + MoE on Last Stage)
    if (want_mtp) {
        const auto mrole = model::StageRole::Draft;
        add_spec(plan.device_specs, "mtp/pre_fc_embedding_norm", {H}, stage_replicated(mrole));
        add_spec(plan.device_specs, "mtp/pre_fc_hidden_norm", {H}, stage_replicated(mrole));
        add_spec(plan.device_specs, "mtp/fc", {H, 2U * H}, stage_replicated(mrole),
                 WeightUsage::LinearMatrix);
        add_spec(plan.device_specs, "mtp/final_norm", {H}, stage_replicated(mrole));

        const std::string mp = "mtp/layers/0/";
        add_spec(plan.device_specs, mp + "input_norm", {H}, stage_replicated(mrole));
        add_spec(plan.device_specs, mp + "post_attention_norm", {H}, stage_replicated(mrole));
        register_mla_block(reader, tc, topo, mp, mrole, 0, plan.mtp_mla_layout, plan.device_specs,
                           plan.device_composites);
        register_moe_block(reader, tc, topo, mp, mrole, 0, plan.device_specs,
                           plan.device_composites);
    }

    // 5. Optional DFlash2 (5 SWA layers on Last Stage)
    if (want_dflash) {
        register_dflash_block(reader, tc, cfg.dflash, topo, plan.device_specs,
                              plan.device_composites);
    }

    return plan;
}

} // namespace ninfer::models::glm5next
