#pragma once

#include "models/common/context/directory.h"
#include "models/common/context/release_inventory.h"
#include "models/common/context/directory/state.h"
#include "models/common/context/work.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ninfer::models::context {

// Page-ownership scratch shared by the PhysicalReclaim constructor, raised from a
// function-local struct: MSVC's std::construct_at rejects local classes in vectors.
struct ReclaimPageOwners {
    static constexpr auto none = std::numeric_limits<std::uint32_t>::max();
    PageId handle;
    std::uint32_t holders = none, position = 0, last_owner = 0;
};

struct ReclaimPool {
    const HistoryDirectory* histories = nullptr;
    const PageDirectory* pages        = nullptr;
};

// Shared store facts for both Native implementations. Model code supplies actual snapshot
// prefixes (including its backend frontier), pool layouts, and state-image size.
struct PhysicalReclaim {
    struct Page {
        PageId handle;
        std::uint32_t position = 0;
        bool releasable        = false;
    };

    struct Group {
        std::vector<CheckpointHandle> sources;
        std::vector<StateId> states;
        std::vector<std::vector<Page>> pages;
        ContextReleaseSet released;
    };

    std::vector<Group> groups;
    std::shared_ptr<ReleaseInventory<ContextReleaseSet>> inventory;

    template <class Store>
    PhysicalReclaim(const Store& checkpoints, const ContextDirectory& directory,
                    std::span<const ReclaimPool> pools, std::span<const CheckpointHandle> allowed,
                    std::span<const CheckpointHandle> excluded)
        : inventory(std::make_shared<ReleaseInventory<ContextReleaseSet>>(checkpoints.size())) {
        const auto& states = directory.states();
        std::vector<bool> eligible(checkpoints.size());
        for (const auto h : allowed)
            if (checkpoints.erasable(h)) eligible[h.index] = true;
        for (const auto h : excluded)
            if (checkpoints.valid(h)) eligible[h.index] = false;
        for (std::uint32_t i = 0; i < checkpoints.size(); ++i)
            if (checkpoints.valid(checkpoints.handle(i))) inventory->include(checkpoints.handle(i));

        std::map<std::vector<std::uint32_t>, Group> cohorts;
        const auto permitted = [&](const auto& holders) {
            return std::all_of(holders.begin(), holders.end(), [&](auto i) { return eligible[i]; });
        };
        for (std::uint32_t i = 0; i < eligible.size(); ++i)
            if (eligible[i])
                cohorts[std::vector{i}].released.catalog.push_back(
                    checkpoints.retirement(checkpoints.handle(i)));

        {
            struct Image {
                StateId handle;
                std::vector<std::uint32_t> holders;
            };

            std::vector<Image> images;
            for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
                const auto& slot = checkpoints[i];
                if (!slot.value) continue;
                const auto image = slot.value->snapshot.continuation().image;
                const auto index = states.descriptor_index(image);
                if (images.size() <= index) images.resize(std::size_t(index) + 1);
                auto& entry  = images[index];
                entry.handle = image;
                entry.holders.push_back(i);
            }
            for (const auto& image : images) {
                if (image.holders.empty() || !permitted(image.holders)) continue;
                auto& group = cohorts[image.holders];
                if (states.device_resident(image.handle)) group.states.push_back(image.handle);
                if (image.holders.size() != states.checkpoint_references(image.handle) ||
                    !states.can_release_after_checkpoint_references(image.handle,
                                                                    image.holders.size()))
                    continue;
                group.released.append(directory.state_release(image.handle));
            }
        }

        constexpr auto none = std::numeric_limits<std::uint32_t>::max();
        for (std::uint16_t pool = 0; pool < pools.size(); ++pool) {
            const auto& storage = pools[pool];
            if (!storage.histories) continue;
            const auto& histories = *storage.histories;
            const auto& pages     = *storage.pages;

            struct History {
                HistoryId handle;
                std::vector<std::uint32_t> holders;
            };

            std::vector<History> histories_by_id;
            std::vector<const HistoryPrefix*> prefixes;
            for (std::uint32_t i = 0; i < checkpoints.size(); ++i) {
                const auto& slot = checkpoints[i];
                if (!slot.value || pool >= slot.value->snapshot.prefixes().size()) continue;
                const auto& prefix = slot.value->snapshot.prefix(pool);
                prefixes.push_back(&prefix);
                const auto index = histories.descriptor_index(prefix.history());
                if (histories_by_id.size() <= index) histories_by_id.resize(std::size_t(index) + 1);
                auto& entry  = histories_by_id[index];
                entry.handle = prefix.history();
                entry.holders.push_back(i);
            }
            const auto retired_histories = histories.released_histories(prefixes);
            for (const auto handle : retired_histories) {
                const auto& holders = histories_by_id[handle.index].holders;
                if (permitted(holders)) cohorts[holders].released.histories.push_back(handle);
            }
            // Store proof includes owners outside the checkpoint catalog, active histories,
            // unfinished bindings, and source pins. They never become fictitious free bytes.
            std::vector<bool> releasable;
            for (const auto page : histories.released_pages(prefixes)) {
                const auto index = pages.descriptor_index(page);
                if (releasable.size() <= index) releasable.resize(std::size_t(index) + 1);
                releasable[index] = true;
            }

            std::vector<ReclaimPageOwners> owners;
            std::vector<std::vector<std::uint32_t>> holder_sets;
            std::unordered_map<std::uint64_t, std::uint32_t> merged_sets;
            for (const auto& history : histories_by_id) {
                if (history.holders.empty()) continue;
                std::vector<std::uint32_t> boundaries{0};
                for (const auto i : history.holders)
                    boundaries.push_back(kv_pages_for_frontier(
                        checkpoints[i].value->snapshot.prefix(pool).frontier()));
                std::sort(boundaries.begin(), boundaries.end());
                boundaries.erase(std::unique(boundaries.begin(), boundaries.end()),
                                 boundaries.end());
                for (std::size_t interval = 1; interval < boundaries.size(); ++interval) {
                    const auto begin = boundaries[interval - 1], end = boundaries[interval];
                    std::vector<std::uint32_t> holders;
                    for (const auto i : history.holders)
                        if (kv_pages_for_frontier(
                                checkpoints[i].value->snapshot.prefix(pool).frontier()) > begin)
                            holders.push_back(i);
                    const auto last_owner = holders.back();
                    const auto set        = static_cast<std::uint32_t>(holder_sets.size());
                    holder_sets.push_back(std::move(holders));
                    for (auto position = begin; position < end; ++position) {
                        const auto page  = histories.logical_page(history.handle, position);
                        const auto index = pages.descriptor_index(page);
                        if (owners.size() <= index) owners.resize(std::size_t(index) + 1);
                        auto& entry  = owners[index];
                        entry.handle = page;
                        if (entry.holders == none)
                            entry.holders = set;
                        else {
                            const auto key       = (std::uint64_t(entry.holders) << 32) | set;
                            auto [merged, added] = merged_sets.try_emplace(key, holder_sets.size());
                            if (added) {
                                std::vector<std::uint32_t> joined;
                                const auto& left  = holder_sets[entry.holders];
                                const auto& right = holder_sets[set];
                                std::set_union(left.begin(), left.end(), right.begin(), right.end(),
                                               std::back_inserter(joined));
                                holder_sets.push_back(std::move(joined));
                            }
                            entry.holders = merged->second;
                        }
                        if (last_owner >= entry.last_owner) {
                            entry.last_owner = last_owner;
                            entry.position   = position;
                        }
                    }
                }
            }
            std::vector<Group*> cohort_for_set(holder_sets.size(), nullptr);
            for (std::size_t s = 0; s < holder_sets.size(); ++s) {
                if (!permitted(holder_sets[s])) continue;
                auto& group = cohorts[holder_sets[s]];
                if (group.pages.size() < pools.size()) group.pages.resize(pools.size());
                cohort_for_set[s] = &group;
            }
            for (std::uint32_t i = 0; i < owners.size(); ++i) {
                const auto& entry = owners[i];
                if (entry.holders == none) continue;
                auto* group = cohort_for_set[entry.holders];
                if (!group) continue;
                const bool released = i < releasable.size() && releasable[i];
                group->pages[pool].push_back({entry.handle, entry.position, released});
                if (released) directory.append_page_release(entry.handle, group->released);
            }
        }
        for (auto& [indices, group] : cohorts) {
            group.released.normalize();
            for (const auto i : indices) group.sources.push_back(checkpoints.handle(i));
            for (auto& pages : group.pages)
                std::sort(pages.begin(), pages.end(),
                          [](const auto& a, const auto& b) { return a.position > b.position; });
            if (group.pages.size() < pools.size()) group.pages.resize(pools.size());
            inventory->add(group.sources, group.released);
            groups.push_back(std::move(group));
        }
    }
};

// Direct release proof for a specific checkpoint subset without building the full store inventory.
template <class Store>
std::optional<ContextReleaseSet> checkpoint_release_set(const Store& checkpoints,
                                                        const ContextDirectory& directory,
                                                        std::span<const ReclaimPool> pools,
                                                        std::span<const CheckpointHandle> input) {
    ContextReleaseSet result;
    if (input.empty()) return result;

    struct ImageOwners {
        StateId image;
        std::uint32_t references = 0;
    };

    std::unordered_map<std::uint32_t, ImageOwners> images;
    images.reserve(input.size());
    std::vector<std::vector<const HistoryPrefix*>> prefixes(pools.size());
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(input.size());
    for (const auto handle : input) {
        if (!checkpoints.erasable(handle)) return std::nullopt;
        if (!seen.insert(handle.index).second) continue;
        result.catalog.push_back(checkpoints.retirement(handle));
        const auto& snapshot = checkpoints.at(handle).snapshot;
        const auto image     = snapshot.continuation().image;
        auto [it, inserted]  = images.emplace(image.index, ImageOwners{image, 0});
        ++it->second.references;
        for (std::size_t pool = 0; pool < pools.size(); ++pool) {
            if (!pools[pool].histories || pool >= snapshot.prefixes().size()) continue;
            prefixes[pool].push_back(&snapshot.prefix(pool));
        }
    }

    const auto& states = directory.states();
    for (const auto& [_, entry] : images) {
        if (entry.references == states.checkpoint_references(entry.image) &&
            states.can_release_after_checkpoint_references(entry.image, entry.references))
            result.append(directory.state_release(entry.image));
    }

    for (std::size_t pool = 0; pool < pools.size(); ++pool) {
        if (!pools[pool].histories || prefixes[pool].empty()) continue;
        const auto& histories = *pools[pool].histories;
        const auto retired    = histories.released_histories(prefixes[pool]);
        result.histories.insert(result.histories.end(), retired.begin(), retired.end());
        for (const auto page : histories.released_pages(prefixes[pool]))
            directory.append_page_release(page, result);
    }

    result.normalize();
    return result;
}

inline std::vector<std::vector<CheckpointHandle>> release_groups(const PhysicalReclaim& facts) {
    struct ReleaseCount {
        std::uint32_t value = 0;
        void merge(ReleaseCount other) noexcept { value += other.value; }
        void subtract(ReleaseCount other) noexcept { value -= other.value; }
    };

    std::vector<ReleaseCount> counts;
    counts.reserve(facts.inventory->objects().size());
    for (const auto& object : facts.inventory->objects())
        counts.push_back({object.released.empty() ? 0U : 1U});
    auto selected = facts.inventory->select(std::span<const ReleaseCount>(counts));
    std::vector<std::vector<CheckpointHandle>> result;
    result.reserve(facts.groups.size());
    for (const auto& group : facts.groups) {
        if (!group.released.empty()) {
            result.push_back(group.sources);
            continue;
        }
        auto probe = selected.probe(group.sources);
        if (selected.released().value != 0) result.push_back(group.sources);
    }
    return result;
}

} // namespace ninfer::models::context
