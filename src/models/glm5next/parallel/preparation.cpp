#include "models/glm5next/parallel/preparation.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::glm5next {
namespace {

std::vector<const RankResourceDescription*>
replica_descriptions(const ParallelPlan& parallel, std::span<const RankResourceDescription> ranks,
                     std::uint32_t replica_id) {
    if (ranks.empty() || ranks.size() != parallel.ranks.size())
        throw std::invalid_argument("GLM5Next prepared rank count differs from its parallel plan");
    std::vector<distributed::RankId> target_ranks;
    if (!parallel.topology.replicas.empty()) {
        const auto& rep = parallel.topology.replica(replica_id);
        target_ranks    = rep.ranks;
    } else {
        if (replica_id != 0)
            throw std::out_of_range("GLM5Next single-rank plan has no secondary replica");
        for (const auto& r : parallel.ranks) target_ranks.push_back(r.rank);
    }
    std::vector<const RankResourceDescription*> selected;
    selected.reserve(target_ranks.size());
    for (auto global_rank : target_ranks) {
        const RankResourceDescription* found = nullptr;
        for (const auto& entry : ranks) {
            if (entry.rank == global_rank) {
                found = &entry;
                break;
            }
        }
        if (!found)
            throw std::invalid_argument("GLM5Next prepared rank description missing for replica");
        selected.push_back(found);
    }
    return selected;
}

} // namespace

context::ContextDirectorySpec plan_group_context(const ParallelPlan& parallel,
                                                 std::span<const RankResourceDescription> ranks,
                                                 std::uint32_t replica_id) {
    const auto selected = replica_descriptions(parallel, ranks, replica_id);
    const auto local_n  = selected.size();
    const auto& first   = *selected.front();
    context::ContextDirectorySpec out;
    out.state.logical_capacity = UINT32_MAX;
    out.state.layouts.resize(local_n);
    for (std::size_t owner = 0; owner < local_n; ++owner)
        out.state.layouts[owner].variant = static_cast<std::uint32_t>(owner);
    out.pools.resize(first.context.pools.size());
    for (std::size_t local = 0; local < local_n; ++local) {
        const auto& r = *selected[local];
        const auto& c = r.context;
        if (r.shape != first.shape || r.batches != first.batches || c.ranks.size() != 1 ||
            c.ranks.front().rank != local || c.state.layouts.size() != local_n ||
            c.pools.size() != out.pools.size() || r.caches != first.caches ||
            r.caches.size() != out.pools.size())
            throw std::invalid_argument("GLM5Next rank resources disagree with the group layout");
        out.ranks.push_back(c.ranks.front());
        out.metadata_budget_bytes += c.metadata_budget_bytes;
        out.state.logical_capacity = std::min(out.state.logical_capacity, c.state.logical_capacity);
        for (std::size_t owner = 0; owner < local_n; ++owner) {
            const auto& layout = c.state.layouts[owner];
            if (layout.variant != owner || layout.parts.size() != 1 ||
                layout.parts[0].rank != local)
                throw std::invalid_argument("GLM5Next State variant has inconsistent rank parts");
            const auto& expected = owner == local ? r.state.owner : r.state.common;
            if (layout.parts[0].image_bytes != expected.bytes ||
                layout.parts[0].alignment != expected.alignment)
                throw std::invalid_argument("GLM5Next State part differs from its field layout");
            out.state.layouts[owner].parts.push_back(layout.parts[0]);
        }
        for (std::size_t pool = 0; pool < out.pools.size(); ++pool) {
            const auto& source = c.pools[pool];
            auto& target       = out.pools[pool];
            if (local == 0) {
                target               = source;
                target.logical_pages = 0;
                target.parts.clear();
            }
            if (source.pool_id != pool || source.table_rows != target.table_rows ||
                source.page_capacity != target.page_capacity || source.parts.size() != 1 ||
                source.parts[0].rank != local ||
                source.parts[0].record != first.context.pools[pool].parts[0].record)
                throw std::invalid_argument("GLM5Next history layouts differ between ranks");
            if (source.logical_pages > UINT32_MAX - target.logical_pages)
                throw std::overflow_error("GLM5Next logical page capacity exceeds uint32");
            target.logical_pages += source.logical_pages;
            target.parts.push_back(source.parts[0]);
        }
    }
    for (auto& pool : out.pools)
        pool.histories =
            context::HistoryDirectory::capacity_for_metadata(out.metadata_budget_bytes);
    return out;
}

PreparedContext prepare_context(const ParallelPlan& parallel,
                                std::span<const RankResourceDescription> ranks,
                                std::uint32_t replica_id) {
    const auto selected = replica_descriptions(parallel, ranks, replica_id);
    const auto& first   = *selected.front();
    auto spec           = plan_group_context(parallel, ranks, replica_id);
    PreparedContext out{first.shape,
                        std::make_shared<const BatchExecutionPlan>(first.batches),
                        {},
                        first.vision_max_features,
                        std::make_unique<context::ContextDirectory>(spec),
                        std::move(spec),
                        first.caches};
    for (const auto* rank : selected) {
        out.states.push_back(rank->state);
        out.vision_max_features = std::min(out.vision_max_features, rank->vision_max_features);
    }
    return out;
}

} // namespace ninfer::models::glm5next
