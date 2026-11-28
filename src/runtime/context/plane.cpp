#include "runtime/context/plane.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::runtime::context_plane {

void LogicalPrefixCatalog::insert(const PrefixKey& key, StorageTier tier) {
    auto [it, inserted] = entries_.emplace(key, tier);
    if (inserted) {
        ++frontier_counts_[key.frontier];
        ++revision_;
        return;
    }
    // Promote Host -> Device if upgraded; keep revision monotonic on any visible tier change.
    if (tier == StorageTier::Device && it->second != StorageTier::Device) {
        it->second = StorageTier::Device;
        ++revision_;
    }
}

void LogicalPrefixCatalog::erase(const PrefixKey& key) {
    const auto it = entries_.find(key);
    if (it == entries_.end()) return;
    entries_.erase(it);
    auto fit = frontier_counts_.find(key.frontier);
    if (fit != frontier_counts_.end()) {
        if (--fit->second == 0) frontier_counts_.erase(fit);
    }
    ++revision_;
}

void LogicalPrefixCatalog::clear() {
    if (entries_.empty()) return;
    entries_.clear();
    frontier_counts_.clear();
    ++revision_;
}

ReplicaPrefixSummary LogicalPrefixCatalog::export_summary() const {
    ReplicaPrefixSummary summary;
    summary.replica_id       = replica_id_;
    summary.catalog_revision = revision_;
    summary.entries          = entries_;
    summary.active_frontiers.reserve(frontier_counts_.size());
    for (const auto& [frontier, count] : frontier_counts_)
        if (count > 0) summary.active_frontiers.push_back(frontier);
    std::sort(summary.active_frontiers.begin(), summary.active_frontiers.end());
    return summary;
}

std::uint64_t NullKvTransferPlane::submit(const KvBlockTransferRequest&) {
    throw std::logic_error("KV transfer plane is not enabled for cross-replica PD transfer");
}

KvTransferStatus NullKvTransferPlane::query(std::uint64_t transfer_id) const {
    return {transfer_id, KvTransferState::Failed, 0, "KV transfer plane is not enabled"};
}

} // namespace ninfer::runtime::context_plane
