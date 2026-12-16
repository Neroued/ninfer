#include "ninfer/model/sharding.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace ninfer::model {
namespace {

std::uint64_t effective_align(std::uint64_t align_multiple, std::uint32_t quant_group_size,
                              const std::string& name) {
    if (align_multiple == 0) {
        throw std::invalid_argument("ShardingRule align_multiple must be positive: " + name);
    }
    if (quant_group_size == 0) return align_multiple;
    return std::lcm<std::uint64_t>(align_multiple, quant_group_size);
}

SliceRange shard_extent(std::uint64_t extent, ParallelCoordinate coord, std::uint64_t align,
                        bool allow_uneven, const std::string& name) {
    if (align == 0)
        throw std::invalid_argument("ShardingRule align_multiple must be positive: " + name);
    if (coord.size == 1) return SliceRange{0, extent};

    if (!allow_uneven) {
        if ((extent % coord.size) != 0) {
            throw std::invalid_argument("ShardingRule extent not divisible by shard size: " + name);
        }
        const std::uint64_t part = extent / coord.size;
        if ((part % align) != 0) {
            throw std::invalid_argument("ShardingRule per-rank shard violates alignment: " + name);
        }
        return SliceRange{part * coord.rank, part * (coord.rank + 1)};
    }

    if ((extent % align) != 0) {
        throw std::invalid_argument("ShardingRule total extent violates alignment: " + name);
    }
    const std::uint64_t units     = extent / align;
    const std::uint64_t base      = units / coord.size;
    const std::uint64_t remainder = units % coord.size;
    const std::uint64_t begin_u =
        coord.rank * base + std::min<std::uint64_t>(coord.rank, remainder);
    const std::uint64_t count_u = base + (coord.rank < remainder ? 1 : 0);
    return SliceRange{begin_u * align, (begin_u + count_u) * align};
}

SliceRange shard_gqa_extent(std::uint64_t extent, std::uint32_t global_kv_heads,
                            ParallelCoordinate coord, std::uint64_t align,
                            const std::string& name) {
    if (global_kv_heads == 0) {
        throw std::invalid_argument("GqaHeadReplicated requires global_kv_heads > 0: " + name);
    }
    if ((extent % global_kv_heads) != 0) {
        throw std::invalid_argument("GqaHeadReplicated extent not divisible by global_kv_heads: " +
                                    name);
    }
    if (coord.size == 1) return SliceRange{0, extent};

    const std::uint64_t head_stride = extent / global_kv_heads;
    std::uint32_t head_begin        = 0;
    std::uint32_t head_count        = 0;
    if (global_kv_heads >= coord.size) {
        if ((global_kv_heads % coord.size) != 0) {
            throw std::invalid_argument(
                "GqaHeadReplicated global_kv_heads not divisible by shard size: " + name);
        }
        head_count = global_kv_heads / coord.size;
        head_begin = coord.rank * head_count;
    } else {
        if ((coord.size % global_kv_heads) != 0) {
            throw std::invalid_argument(
                "GqaHeadReplicated shard size not divisible by global_kv_heads: " + name);
        }
        const std::uint32_t rep_factor = coord.size / global_kv_heads;
        head_begin                     = coord.rank / rep_factor;
        head_count                     = 1;
    }

    const SliceRange range{head_begin * head_stride, (head_begin + head_count) * head_stride};
    if ((range.size() % align) != 0 || (range.begin % align) != 0) {
        throw std::invalid_argument("GqaHeadReplicated slice violates alignment: " + name);
    }
    return range;
}

std::vector<SliceRange> build_scale_slices(std::span<const SliceRange> slices,
                                           std::uint32_t quant_group_size) {
    if (quant_group_size == 0) return {};
    std::vector<SliceRange> out;
    out.reserve(slices.size());
    for (const auto& r : slices) {
        out.push_back(SliceRange{r.begin / quant_group_size, r.end / quant_group_size});
    }
    return out;
}

bool rank_owns_stage(const ExecutionTopology& topo, const RankIdentity& id, StageRole role,
                     std::uint32_t layer_idx) {
    const auto pp_rank = id.pp.rank;
    const auto pp_size = id.pp.size;
    switch (role) {
    case StageRole::Embedding:
        return pp_rank == 0;
    case StageRole::Vision:
        return pp_rank == 0 && id.tp.rank == 0 && id.pcp.rank == 0;
    case StageRole::LmHead:
    case StageRole::Draft:
        return pp_rank + 1 == pp_size;
    case StageRole::TiedEmbeddingLmHead:
        return pp_rank == 0 || (pp_rank + 1 == pp_size);
    case StageRole::Mtp:
        if (topo.config.mtp_expert_policy == MtpExpertPolicy::ReplicatedAcrossDomain) return true;
        return pp_rank + 1 == pp_size;
    case StageRole::Ple: {
        const auto& rep = topo.replica(id.dp.rank);
        if (rep.stage_layers.empty()) return pp_rank == 0 || pp_size == 1;
        return rep.stage_layers.at(pp_rank).contains(layer_idx);
    }
    case StageRole::Layer: {
        const auto& rep = topo.replica(id.dp.rank);
        if (rep.stage_layers.empty()) {
            if (pp_size > 1) {
                throw std::invalid_argument(
                    "StageOwned(Layer) requires non-empty stage_layers when pp_size > 1");
            }
            return true;
        }
        return rep.stage_layers.at(pp_rank).contains(layer_idx);
    }
    }
    return false;
}

RankWeightAssignment apply_core_rule(const WeightParamSpec& param, ShardingKind kind,
                                     const ExecutionTopology& topo, const RankIdentity& id) {
    RankWeightAssignment out;
    out.param_id         = param.param_id;
    out.name             = param.name;
    out.qtype            = param.rule.qtype;
    out.quant_group_size = param.rule.quant_group_size;

    const auto& rule  = param.rule;
    const auto& shape = param.global_shape;
    if (shape.empty()) {
        throw std::invalid_argument("WeightParamSpec global_shape cannot be empty: " + param.name);
    }
    const std::uint64_t align =
        effective_align(rule.align_multiple, rule.quant_group_size, param.name);

    switch (kind) {
    case ShardingKind::Replicated:
        out.ownership   = WeightOwnership::Whole;
        out.local_shape = shape;
        return out;

    case ShardingKind::RowSharded: {
        const auto coord = id.coordinate(rule.axis);
        const auto range = shard_extent(shape[0], coord, align, rule.allow_uneven_tail, param.name);
        out.ownership      = coord.size == 1 ? WeightOwnership::Whole : WeightOwnership::Sliced;
        out.local_shape    = shape;
        out.local_shape[0] = range.size();
        out.slice_axis     = 0;
        out.axis_slices    = {range};
        out.scale_slices   = build_scale_slices(out.axis_slices, rule.quant_group_size);
        return out;
    }

    case ShardingKind::ColSharded: {
        if (shape.size() < 2) {
            throw std::invalid_argument("ColSharded requires rank >= 2 tensor: " + param.name);
        }
        const auto coord = id.coordinate(rule.axis);
        const auto range = shard_extent(shape[1], coord, align, rule.allow_uneven_tail, param.name);
        out.ownership      = coord.size == 1 ? WeightOwnership::Whole : WeightOwnership::Sliced;
        out.local_shape    = shape;
        out.local_shape[1] = range.size();
        out.slice_axis     = 1;
        out.axis_slices    = {range};
        out.scale_slices   = build_scale_slices(out.axis_slices, rule.quant_group_size);
        return out;
    }

    case ShardingKind::FusedRowSharded: {
        if (rule.fused_segments.empty()) {
            throw std::invalid_argument("FusedRowSharded requires fused_segments: " + param.name);
        }
        std::uint64_t sum = 0;
        for (std::uint64_t seg : rule.fused_segments) {
            if (seg == 0) {
                throw std::invalid_argument("FusedRowSharded segment must be positive: " +
                                            param.name);
            }
            sum += seg;
        }
        if (sum != shape[0]) {
            throw std::invalid_argument("FusedRowSharded segments do not sum to global_shape[0]: " +
                                        param.name);
        }
        const auto coord         = id.coordinate(rule.axis);
        out.ownership            = coord.size == 1 ? WeightOwnership::Whole : WeightOwnership::Sliced;
        out.slice_axis           = 0;
        out.local_shape          = shape;
        std::uint64_t offset     = 0;
        std::uint64_t local_rows = 0;
        for (std::uint64_t seg : rule.fused_segments) {
            const auto local = shard_extent(seg, coord, align, rule.allow_uneven_tail, param.name);
            out.axis_slices.push_back(SliceRange{offset + local.begin, offset + local.end});
            local_rows += local.size();
            offset += seg;
        }
        out.local_shape[0] = local_rows;
        out.scale_slices   = build_scale_slices(out.axis_slices, rule.quant_group_size);
        return out;
    }

    case ShardingKind::GqaHeadReplicated: {
        if (rule.slice_dim >= shape.size()) {
            throw std::invalid_argument("GqaHeadReplicated slice_dim out of range: " + param.name);
        }
        const auto coord = id.coordinate(rule.axis);
        const auto range = shard_gqa_extent(shape[rule.slice_dim], rule.global_kv_heads, coord,
                                            align, param.name);
        out.ownership = (range.begin == 0 && range.end == shape[rule.slice_dim])
                            ? WeightOwnership::Whole
                            : WeightOwnership::Sliced;
        out.local_shape                 = shape;
        out.local_shape[rule.slice_dim] = range.size();
        out.slice_axis                  = rule.slice_dim;
        out.axis_slices                 = {range};
        out.scale_slices                = build_scale_slices(out.axis_slices, rule.quant_group_size);
        return out;
    }

    case ShardingKind::MixedSegmentSharded: {
        if (rule.mixed_segments.empty()) {
            throw std::invalid_argument("MixedSegmentSharded requires mixed_segments: " +
                                        param.name);
        }
        if (rule.slice_dim >= shape.size()) {
            throw std::invalid_argument("MixedSegmentSharded slice_dim out of range: " +
                                        param.name);
        }
        std::uint64_t sum = 0;
        for (const auto& seg : rule.mixed_segments) {
            if (seg.extent == 0) {
                throw std::invalid_argument("MixedSegmentSharded segment extent must be positive: " +
                                            param.name);
            }
            sum += seg.extent;
        }
        if (sum != shape[rule.slice_dim]) {
            throw std::invalid_argument(
                "MixedSegmentSharded segments do not sum to global_shape[slice_dim]: " +
                param.name);
        }

        out.slice_axis            = rule.slice_dim;
        out.local_shape           = shape;
        std::uint64_t offset      = 0;
        std::uint64_t local_total = 0;
        bool any_sliced           = false;

        for (const auto& seg : rule.mixed_segments) {
            const std::uint64_t seg_align =
                effective_align(std::lcm<std::uint64_t>(rule.align_multiple, seg.align_multiple),
                                rule.quant_group_size, param.name);
            const auto coord = id.coordinate(seg.parallel_axis);
            SliceRange local{0, seg.extent};
            switch (seg.kind) {
            case ShardingKind::Replicated:
                local = SliceRange{0, seg.extent};
                break;
            case ShardingKind::RowSharded:
            case ShardingKind::ColSharded:
                local = shard_extent(seg.extent, coord, seg_align, rule.allow_uneven_tail,
                                     param.name);
                break;
            case ShardingKind::GqaHeadReplicated:
                local = shard_gqa_extent(seg.extent, seg.global_kv_heads, coord, seg_align,
                                         param.name);
                break;
            default:
                throw std::invalid_argument(
                    "MixedSegmentSharded unsupported segment ShardingKind: " + param.name);
            }
            if (local.begin != 0 || local.end != seg.extent) any_sliced = true;
            out.axis_slices.push_back(SliceRange{offset + local.begin, offset + local.end});
            local_total += local.size();
            offset += seg.extent;
        }

        out.ownership                   = any_sliced ? WeightOwnership::Sliced : WeightOwnership::Whole;
        out.local_shape[rule.slice_dim] = local_total;
        out.scale_slices                = build_scale_slices(out.axis_slices, rule.quant_group_size);
        return out;
    }

    case ShardingKind::ExpertSharded: {
        if (rule.num_experts == 0) {
            throw std::invalid_argument("ExpertSharded requires num_experts > 0: " + param.name);
        }
        if (shape[0] != rule.num_experts) {
            throw std::invalid_argument("ExpertSharded global_shape[0] != num_experts: " +
                                        param.name);
        }
        const auto ep                = id.ep;
        out.ownership                = WeightOwnership::Expert;
        const bool is_2d_expert      = (rule.expert_inner_kind != ShardingKind::Replicated);
        const bool orthogonal_etp    = (rule.expert_inner_axis == ParallelAxis::Etp);
        const auto inner_coord0      = id.coordinate(rule.expert_inner_axis);
        const std::uint32_t inner_sz = is_2d_expert ? inner_coord0.size : 1U;
        const bool coupled_2d_inner  = is_2d_expert && !orthogonal_etp && inner_sz > 1U;

        std::vector<std::uint32_t> ep_to_inner;
        if (coupled_2d_inner) {
            ep_to_inner.assign(ep.size, std::numeric_limits<std::uint32_t>::max());
            for (const auto& peer : topo.ranks) {
                if (peer.pp.rank == id.pp.rank &&
                    peer.locality.domain_id == id.locality.domain_id) {
                    const auto peer_inner = peer.coordinate(rule.expert_inner_axis).rank;
                    if (peer.ep.rank < ep.size) { ep_to_inner[peer.ep.rank] = peer_inner; }
                }
            }
        }

        if (!rule.expert_replicas.empty()) {
            if (rule.expert_replicas.size() != rule.num_experts) {
                throw std::invalid_argument(
                    "ExpertSharded expert_replicas size must match num_experts: " + param.name);
            }
            for (std::uint32_t e = 0; e < rule.num_experts; ++e) {
                const auto& ranks = rule.expert_replicas[e];
                if (ranks.empty()) {
                    throw std::invalid_argument(
                        "ExpertSharded expert_replicas entry must not be empty: " + param.name);
                }
                std::unordered_set<std::uint32_t> seen;
                std::vector<std::uint32_t> inner_coverage(inner_sz, 0);
                for (std::uint32_t ep_rank : ranks) {
                    if (ep_rank >= ep.size) {
                        throw std::invalid_argument(
                            "ExpertSharded expert_replicas rank out of range: " + param.name);
                    }
                    if (!seen.insert(ep_rank).second) {
                        throw std::invalid_argument(
                            "ExpertSharded duplicate ep_rank in expert_replicas: " + param.name);
                    }
                    if (coupled_2d_inner) {
                        const std::uint32_t ic = ep_to_inner[ep_rank];
                        if (ic < inner_sz) ++inner_coverage[ic];
                    }
                    if (ep_rank == ep.rank) out.expert_ids.push_back(e);
                }
                if (coupled_2d_inner) {
                    const std::uint32_t mult = inner_coverage[0];
                    if (mult == 0) {
                        throw std::invalid_argument(
                            "2D ExpertSharded expert_replicas missing inner TP slices: " +
                            param.name);
                    }
                    for (std::uint32_t c = 1; c < inner_sz; ++c) {
                        if (inner_coverage[c] != mult) {
                            throw std::invalid_argument(
                                "2D ExpertSharded expert_replicas incomplete inner TP group: " +
                                param.name);
                        }
                    }
                }
            }
        } else if (coupled_2d_inner) {
            if ((ep.size % inner_sz) != 0) {
                throw std::invalid_argument(
                    "2D ExpertSharded requires ep_size divisible by inner axis size: " +
                    param.name);
            }
            const std::uint32_t num_groups = ep.size / inner_sz;
            if ((rule.num_experts % num_groups) != 0 && !rule.allow_uneven_tail) {
                throw std::invalid_argument(
                    "2D ExpertSharded num_experts not divisible by EP/TP groups: " + param.name);
            }
            const decltype(ep) group_coord{ep.rank / inner_sz, num_groups};
            const auto range =
                shard_extent(rule.num_experts, group_coord, 1, rule.allow_uneven_tail, param.name);
            for (std::uint64_t e = range.begin; e < range.end; ++e) {
                out.expert_ids.push_back(static_cast<std::uint32_t>(e));
            }
        } else {
            if ((rule.num_experts % ep.size) != 0 && !rule.allow_uneven_tail) {
                throw std::invalid_argument("ExpertSharded num_experts not divisible by ep_size: " +
                                            param.name);
            }
            const auto range =
                shard_extent(rule.num_experts, ep, 1, rule.allow_uneven_tail, param.name);
            for (std::uint64_t e = range.begin; e < range.end; ++e) {
                out.expert_ids.push_back(static_cast<std::uint32_t>(e));
            }
        }

        if (out.expert_ids.empty()) {
            out.ownership = WeightOwnership::Omitted;
            return out;
        }

        out.local_shape    = shape;
        out.local_shape[0] = out.expert_ids.size();

        // Optional 2D EP x TP inner sharding along expert dimensions [1..].
        if (rule.expert_inner_kind != ShardingKind::Replicated) {
            const auto inner_coord = id.coordinate(rule.expert_inner_axis);
            switch (rule.expert_inner_kind) {
            case ShardingKind::RowSharded: {
                if (shape.size() < 2) {
                    throw std::invalid_argument("2D ExpertSharded RowSharded needs rank >= 2: " +
                                                param.name);
                }
                const auto r = shard_extent(shape[1], inner_coord, align, rule.allow_uneven_tail,
                                            param.name);
                out.local_shape[1]    = r.size();
                out.inner_slice_axis  = 1;
                out.inner_axis_slices = {r};
                out.scale_slices = build_scale_slices(out.inner_axis_slices, rule.quant_group_size);
                break;
            }
            case ShardingKind::ColSharded: {
                if (shape.size() < 3) {
                    throw std::invalid_argument("2D ExpertSharded ColSharded needs rank >= 3: " +
                                                param.name);
                }
                const auto r = shard_extent(shape[2], inner_coord, align, rule.allow_uneven_tail,
                                            param.name);
                out.local_shape[2]    = r.size();
                out.inner_slice_axis  = 2;
                out.inner_axis_slices = {r};
                out.scale_slices = build_scale_slices(out.inner_axis_slices, rule.quant_group_size);
                break;
            }
            case ShardingKind::FusedRowSharded: {
                if (shape.size() < 2 || rule.fused_segments.empty()) {
                    throw std::invalid_argument(
                        "2D ExpertSharded FusedRowSharded needs rank >= 2 and fused_segments: " +
                        param.name);
                }
                std::uint64_t sum = 0;
                for (std::uint64_t seg : rule.fused_segments) sum += seg;
                if (sum != shape[1]) {
                    throw std::invalid_argument(
                        "2D ExpertSharded fused_segments sum != global_shape[1]: " + param.name);
                }
                std::uint64_t offset     = 0;
                std::uint64_t local_rows = 0;
                for (std::uint64_t seg : rule.fused_segments) {
                    const auto local =
                        shard_extent(seg, inner_coord, align, rule.allow_uneven_tail, param.name);
                    out.inner_axis_slices.push_back(
                        SliceRange{offset + local.begin, offset + local.end});
                    local_rows += local.size();
                    offset += seg;
                }
                out.local_shape[1]   = local_rows;
                out.inner_slice_axis = 1;
                out.scale_slices = build_scale_slices(out.inner_axis_slices, rule.quant_group_size);
                break;
            }
            default:
                throw std::invalid_argument("Unsupported expert_inner_kind: " + param.name);
            }
        }
        return out;
    }

    case ShardingKind::CustomAssembly: {
        if (!rule.custom) {
            throw std::invalid_argument("CustomAssembly requires custom callback: " + param.name);
        }
        auto custom_out     = rule.custom(param, topo, id.rank);
        custom_out.param_id = param.param_id;
        custom_out.name     = param.name;
        return custom_out;
    }

    case ShardingKind::StageOwned:
        throw std::invalid_argument("Nested StageOwned rule is not allowed: " + param.name);
    }
    throw std::invalid_argument("Unknown ShardingKind");
}

} // namespace

RankWeightPlan plan_rank_weights(std::span<const WeightParamSpec> params,
                                 const ExecutionTopology& topology, RankId rank) {
    const auto& id = topology.rank(rank);

    std::unordered_set<std::uint32_t> seen_ids;
    std::unordered_set<std::string_view> seen_names;
    seen_ids.reserve(params.size());
    seen_names.reserve(params.size());

    RankWeightPlan plan;
    plan.rank = rank;
    plan.assignments.reserve(params.size());

    for (std::size_t idx = 0; idx < params.size(); ++idx) {
        const auto& param = params[idx];
        if (param.param_id != idx) {
            throw std::invalid_argument(
                "plan_rank_weights requires contiguous param_id 0..N-1 in order");
        }
        if (param.name.empty() || !seen_names.insert(param.name).second) {
            throw std::invalid_argument("plan_rank_weights empty or duplicate parameter name");
        }
        if (!seen_ids.insert(param.param_id).second) {
            throw std::invalid_argument("plan_rank_weights duplicate param_id");
        }

        RankWeightAssignment assigned;
        if (param.rule.kind == ShardingKind::StageOwned) {
            if (!rank_owns_stage(topology, id, param.rule.stage_role, param.rule.layer_idx)) {
                assigned.param_id  = param.param_id;
                assigned.name      = param.name;
                assigned.ownership = WeightOwnership::Omitted;
            } else {
                assigned = apply_core_rule(param, param.rule.inner_kind, topology, id);
            }
        } else {
            assigned = apply_core_rule(param, param.rule.kind, topology, id);
        }

        switch (assigned.ownership) {
        case WeightOwnership::Whole:
            ++plan.whole_count;
            break;
        case WeightOwnership::Sliced:
            ++plan.sliced_count;
            break;
        case WeightOwnership::Expert:
            ++plan.expert_count;
            break;
        case WeightOwnership::Omitted:
            ++plan.omitted_count;
            break;
        }
        plan.assignments.push_back(std::move(assigned));
    }

    return plan;
}

} // namespace ninfer::model
