#pragma once

#include "runtime/contract/recovery.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Immutable, versioned snapshot of all distinct active prefix frontier lengths cached across all
// healthy replicas. Published by ClusterRouter via atomic shared_ptr swap so submitting threads
// compute prompt prefix hashes completely OFF-LOCK before entering ClusterRouter's critical path.
struct ActiveFrontierSnapshot {
    std::uint64_t version = 0;
    // Sorted ascending, deduplicated token frontier lengths (> 0).
    std::vector<std::uint32_t> frontiers;
};

struct PrecomputedPrefixKeys {
    std::uint64_t snapshot_version = 0;
    // Sorted ascending by frontier length (longest match scanned from back in O(K)).
    std::vector<std::pair<std::uint32_t, PrefixKey>> keys;

    [[nodiscard]] bool empty() const noexcept { return keys.empty(); }
};

// Evaluates `key_at(frontier)` strictly in ascending frontier order (matching PrefixFingerprints
// incremental hashing) outside any router mutex, skipping frontiers beyond `prompt_tokens`.
template <class KeyAtFn>
[[nodiscard]] PrecomputedPrefixKeys
compute_prefix_keys_off_lock(const ActiveFrontierSnapshot& snapshot, std::uint32_t prompt_tokens,
                             KeyAtFn&& key_at) {
    PrecomputedPrefixKeys out;
    out.snapshot_version = snapshot.version;
    if (!prompt_tokens || snapshot.frontiers.empty()) return out;
    out.keys.reserve(snapshot.frontiers.size());
    for (const auto frontier : snapshot.frontiers) {
        if (!frontier || frontier > prompt_tokens) break;
        out.keys.emplace_back(frontier, key_at(frontier));
    }
    return out;
}

} // namespace ninfer::runtime
