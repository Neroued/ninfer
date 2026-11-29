#pragma once

#include "runtime/contract/recovery.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime::context_plane {

// Decoupled KV/Context Plane boundaries (R7.3):
//   1. LogicalPrefixCatalog — replica-local prefix index & read-only routing summary
//   2. PhysicalPoolBacking  — Device tier + optional Host tier storage accounting

enum class StorageTier : std::uint8_t { Device = 0, Host = 1 };

struct TierBackingStats {
    std::size_t capacity_bytes = 0;
    std::size_t used_bytes     = 0;
    std::size_t pinned_bytes   = 0;
    std::uint64_t capacity_tokens = 0;
    std::uint64_t used_tokens     = 0;
    std::uint64_t evictable_tokens = 0;

    [[nodiscard]] double utilization() const noexcept {
        if (!capacity_bytes) return 0.0;
        return static_cast<double>(used_bytes) / static_cast<double>(capacity_bytes);
    }

    [[nodiscard]] std::uint64_t free_tokens() const noexcept {
        return capacity_tokens > used_tokens ? capacity_tokens - used_tokens : 0;
    }

    [[nodiscard]] std::uint64_t reclaimable_tokens() const noexcept {
        return free_tokens() + evictable_tokens;
    }
};

struct PhysicalPoolBacking {
    TierBackingStats device;
    TierBackingStats host;

    [[nodiscard]] bool has_host_tier() const noexcept { return host.capacity_bytes > 0; }

    [[nodiscard]] std::uint64_t total_free_tokens() const noexcept {
        return device.free_tokens() + host.free_tokens();
    }

    [[nodiscard]] std::uint64_t total_reclaimable_tokens() const noexcept {
        return device.reclaimable_tokens() + host.reclaimable_tokens();
    }

    // Combined KV pressure in [0, 1], weighted primarily by Device tier (since Device eviction
    // or Host spill incurs latency), moderated slightly when a healthy Host tier is available.
    [[nodiscard]] double kv_pressure() const noexcept {
        const double dev = device.utilization();
        if (!has_host_tier()) return dev;
        const double host_u = host.utilization();
        return 0.8 * dev + 0.2 * host_u;
    }
};

// Hash functor for runtime::PrefixKey so catalog lookups are O(1) inside ClusterRouter.
struct PrefixKeyHash {
    [[nodiscard]] std::size_t operator()(const PrefixKey& key) const noexcept {
        std::size_t h = static_cast<std::size_t>(key.digests[0]);
        h ^= static_cast<std::size_t>(key.digests[1]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= (static_cast<std::size_t>(key.frontier) << 16) ^ key.domain;
        return h;
    }
};

struct PrefixCatalogEntry {
    PrefixKey key;
    StorageTier tier        = StorageTier::Device;
    std::uint32_t ref_count = 0;
};

// Immutable, replica-local prefix catalog snapshot exported to ClusterRouter.
// Contains zero pointers into mutable Session or physical pools.
struct ReplicaPrefixSummary {
    std::uint32_t replica_id       = 0;
    std::uint64_t catalog_revision = 0;
    // Sorted, deduplicated active frontier token lengths present on this replica.
    std::vector<std::uint32_t> active_frontiers;
    // Fast O(1) lookup of cached prefix keys -> highest tier holding that prefix.
    std::unordered_map<PrefixKey, StorageTier, PrefixKeyHash> entries;
};

// Replica-local logical prefix catalog manager producing immutable snapshots for ClusterRouter.
class LogicalPrefixCatalog {
public:
    explicit LogicalPrefixCatalog(std::uint32_t replica_id = 0) : replica_id_(replica_id) {}

    void insert(const PrefixKey& key, StorageTier tier = StorageTier::Device);
    void erase(const PrefixKey& key);
    void clear();

    [[nodiscard]] std::uint64_t revision() const noexcept { return revision_; }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool contains(const PrefixKey& key) const noexcept {
        return entries_.contains(key);
    }

    [[nodiscard]] ReplicaPrefixSummary export_summary() const;

private:
    std::uint32_t replica_id_ = 0;
    std::uint64_t revision_   = 1;
    std::unordered_map<PrefixKey, StorageTier, PrefixKeyHash> entries_;
    std::unordered_map<std::uint32_t, std::uint32_t> frontier_counts_;
};

} // namespace ninfer::runtime::context_plane
