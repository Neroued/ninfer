#include "ninfer/model/sharding.h"

#include <numeric>
#include <stdexcept>
#include <unordered_set>

namespace ninfer::model {
namespace {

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

    // Uneven tail partitioning in aligned units.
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

bool rank_owns_stage(const ExecutionTopology& topo, const RankIdentity& id, StageRole role,
                     std::uint32_t layer_idx) {
    const auto pp_rank = id.pp.rank;
    const auto pp_size = id.pp.size;
    switch (role) {
    case StageRole::Embedding:
        return pp_rank == 0;
    case StageRole::LmHead:
    case StageRole::Draft:
        return pp_rank + 1 == pp_size;
    case StageRole::Layer: {
        const auto& rep = topo.replica(id.dp.rank);
        if (rep.stage_layers.empty()) { return pp_size == 1; }
        return rep.stage_layers.at(pp_rank).contains(layer_idx);
    }
    }
    return false;
}

RankWeightAssignment apply_core_rule(const WeightParamSpec& param, ShardingKind kind,
                                     const ExecutionTopology& topo, const RankIdentity& id) {
    RankWeightAssignment out;
    out.param_id = param.param_id;
    out.name     = param.name;

    const auto& rule  = param.rule;
    const auto& shape = param.global_shape;
    if (shape.empty()) {
        throw std::invalid_argument("WeightParamSpec global_shape cannot be empty: " + param.name);
    }

    switch (kind) {
    case ShardingKind::Replicated:
        out.ownership   = WeightOwnership::Whole;
        out.local_shape = shape;
        return out;

    case ShardingKind::RowSharded: {
        const auto coord = id.coordinate(rule.axis);
        const auto range =
            shard_extent(shape[0], coord, rule.align_multiple, rule.allow_uneven_tail, param.name);
        out.ownership      = coord.size == 1 ? WeightOwnership::Whole : WeightOwnership::Sliced;
        out.local_shape    = shape;
        out.local_shape[0] = range.size();
        out.slice_axis     = 0;
        out.axis_slices    = {range};
        return out;
    }

    case ShardingKind::ColSharded: {
        if (shape.size() < 2) {
            throw std::invalid_argument("ColSharded requires rank >= 2 tensor: " + param.name);
        }
        const auto coord = id.coordinate(rule.axis);
        const auto range =
            shard_extent(shape[1], coord, rule.align_multiple, rule.allow_uneven_tail, param.name);
        out.ownership      = coord.size == 1 ? WeightOwnership::Whole : WeightOwnership::Sliced;
        out.local_shape    = shape;
        out.local_shape[1] = range.size();
        out.slice_axis     = 1;
        out.axis_slices    = {range};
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
        const auto coord     = id.coordinate(rule.axis);
        out.ownership        = coord.size == 1 ? WeightOwnership::Whole : WeightOwnership::Sliced;
        out.slice_axis       = 0;
        out.local_shape      = shape;
        std::uint64_t offset = 0;
        std::uint64_t local_rows = 0;
        for (std::uint64_t seg : rule.fused_segments) {
            const auto local =
                shard_extent(seg, coord, rule.align_multiple, rule.allow_uneven_tail, param.name);
            out.axis_slices.push_back(SliceRange{offset + local.begin, offset + local.end});
            local_rows += local.size();
            offset += seg;
        }
        out.local_shape[0] = local_rows;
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
        const auto ep = id.ep;
        out.ownership = WeightOwnership::Expert;
        if (!rule.expert_placement.empty()) {
            if (rule.expert_placement.size() != rule.num_experts) {
                throw std::invalid_argument("ExpertSharded placement length != num_experts: " +
                                            param.name);
            }
            for (std::uint32_t e = 0; e < rule.num_experts; ++e) {
                if (rule.expert_placement[e] >= ep.size) {
                    throw std::invalid_argument("ExpertSharded placement rank out of range: " +
                                                param.name);
                }
                if (rule.expert_placement[e] == ep.rank) out.expert_ids.push_back(e);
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
