#include "common/decode_graph_suite.h"

#include "ninfer/core/device.h"

#include <algorithm>
#include <array>

namespace ninfer::models::common {

bool DecodeGraphSuite::run_phase(const DecodeGraphKey& key, const ExecutionView& exec,
                                 const std::function<void()>& fn) {
    const bool is_body  = is_body_phase(key.phase);
    const bool count_it = (key.segment_index <= 0);
    auto it             = graphs_.find(key);
    if (it != graphs_.end() && it->second.graph.ready()) {
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        if (count_it) {
            if (is_body) {
                ++body_hits_;
            } else {
                ++head_hits_;
            }
        }
        it->second.graph.launch(exec);
        return false;
    }

    if (it == graphs_.end()) {
        if (max_entries_ > 0U && graphs_.size() >= max_entries_) {
            device_synchronize(exec.device_id());
            while (graphs_.size() >= max_entries_ && !lru_.empty()) {
                const DecodeGraphKey victim = lru_.back();
                lru_.pop_back();
                graphs_.erase(victim);
                ++evictions_;
            }
        }
        lru_.push_front(key);
        auto [ins_it, inserted] = graphs_.emplace(key, CacheEntry{ExecutionGraph{}, lru_.begin()});
        (void)inserted;
        it = ins_it;
    } else {
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
    }

    try {
        it->second.graph.capture(exec, fn);
    } catch (...) {
        lru_.erase(it->second.lru_it);
        graphs_.erase(it);
        throw;
    }
    if (count_it) {
        if (is_body) {
            ++body_misses_;
        } else {
            ++head_misses_;
        }
    }
    it->second.graph.launch(exec);
    return true;
}

bool DecodeGraphSuite::has_phase(const DecodeGraphKey& key) const noexcept {
    const auto it = graphs_.find(key);
    return it != graphs_.end() && it->second.graph.ready();
}

void DecodeGraphSuite::invalidate_all() noexcept {
    graphs_.clear();
    lru_.clear();
}

} // namespace ninfer::models::common
