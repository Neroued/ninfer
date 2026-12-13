#pragma once

#include "ninfer/core/small_vector.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <span>
#include <type_traits>
#include <vector>

namespace ninfer::comm::detail {

// Registrations change at setup/teardown. Cache only value descriptors, never
// pointers into the mutable table. The owner drains outstanding transfers before
// unregistering their buffers, including any captured graph using these windows.
template <typename Entry>
class WindowTable {
    static_assert(std::is_trivially_copyable_v<Entry>);

    // Unique across group lifetimes, including reuse of the same group address.
    static std::uint64_t new_version() noexcept {
        static std::atomic<std::uint64_t> next{1};
        return next.fetch_add(1, std::memory_order_relaxed);
    }

    struct Snapshot {
        std::uint64_t version = 0;
        SmallVector<Entry, 8> entries;
    };

    mutable std::mutex mu_;
    std::vector<Entry> entries_;
    std::atomic<std::uint64_t> version_{new_version()};

public:
    void add(const Entry& entry) {
        std::lock_guard lock(mu_);
        entries_.push_back(entry);
        version_.store(new_version(), std::memory_order_release);
    }

    template <typename Release>
    void remove(std::uint64_t id, Release release) noexcept {
        std::lock_guard lock(mu_);
        const auto it = std::find_if(entries_.begin(), entries_.end(),
                                     [id](const Entry& entry) { return entry.id == id; });
        if (it == entries_.end()) return;
        version_.store(new_version(), std::memory_order_release);
        release(*it);
        entries_.erase(it);
    }

    template <typename Release>
    void clear(Release release) noexcept {
        std::lock_guard lock(mu_);
        version_.store(new_version(), std::memory_order_release);
        for (auto& entry : entries_) release(entry);
        entries_.clear();
    }

    template <typename Query>
    auto read(Query query) const {
        static thread_local Snapshot cache;
        if (cache.version != version_.load(std::memory_order_acquire)) {
            std::lock_guard lock(mu_);
            cache.entries.resize(entries_.size());
            std::copy(entries_.begin(), entries_.end(), cache.entries.begin());
            cache.version = version_.load(std::memory_order_relaxed);
        }
        return query(std::span<const Entry>(cache.entries.data(), cache.entries.size()));
    }
};

} // namespace ninfer::comm::detail
