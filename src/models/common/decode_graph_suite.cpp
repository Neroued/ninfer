#include "common/decode_graph_suite.h"

#include <algorithm>
#include <array>

namespace ninfer::models::common {

std::vector<std::uint32_t> make_fine_graph_buckets(std::uint32_t max_batch) {
    std::vector<std::uint32_t> buckets;
    if (max_batch == 0U) { return buckets; }
    const std::uint32_t exact_hi = std::min<std::uint32_t>(8U, max_batch);
    for (std::uint32_t b = 1U; b <= exact_hi; ++b) {
        buckets.push_back(b);
    }
    std::uint32_t base = 8U;
    while (base < max_batch) {
        const std::uint32_t step = base / 4U;
        for (std::uint32_t k = 1U; k <= 4U; ++k) {
            const std::uint32_t v = base + k * step;
            if (v <= max_batch) { buckets.push_back(v); }
        }
        base *= 2U;
    }
    if (buckets.empty() || buckets.back() < max_batch) {
        buckets.push_back(max_batch);
    }
    return buckets;
}

std::vector<std::uint32_t> make_offload_graph_buckets(std::uint32_t max_batch) {
    std::vector<std::uint32_t> buckets;
    if (max_batch == 0U) { return buckets; }
    for (std::uint32_t b = 1U; b <= max_batch; b <<= 1U) {
        buckets.push_back(b);
        if (b > (UINT32_MAX >> 1U)) { break; }
    }
    if (buckets.empty() || buckets.back() < max_batch) {
        buckets.push_back(max_batch);
    }
    return buckets;
}

std::vector<std::uint32_t> make_ragged_token_buckets(std::uint32_t max_prefill_tokens) {
    constexpr std::array<std::uint32_t, 5> kBase{64U, 128U, 256U, 512U, 1024U};
    std::vector<std::uint32_t> out;
    for (const std::uint32_t b : kBase) {
        if (b <= max_prefill_tokens) { out.push_back(b); }
    }
    return out;
}

std::uint32_t select_ragged_token_bucket(std::uint32_t tokens,
                                         std::uint32_t max_prefill_tokens) noexcept {
    if (tokens == 0U || tokens > 1024U) { return 0U; }
    constexpr std::array<std::uint32_t, 5> kBase{64U, 128U, 256U, 512U, 1024U};
    for (const std::uint32_t b : kBase) {
        if (b >= tokens && b <= max_prefill_tokens) { return b; }
    }
    return 0U;
}

bool DecodeGraphSuite::run_phase(const DecodeGraphKey& key, const ExecutionView& exec,
                                 const std::function<void()>& fn) {
    auto& g             = graphs_[key];
    const bool is_body  = is_body_phase(key.phase);
    const bool count_it = (key.segment_index <= 0);
    bool captured       = false;
    if (!g.ready()) {
        g.capture(exec, fn);
        captured = true;
        if (count_it) {
            if (is_body) {
                ++body_misses_;
            } else {
                ++head_misses_;
            }
        }
    } else if (count_it) {
        if (is_body) {
            ++body_hits_;
        } else {
            ++head_hits_;
        }
    }
    g.launch(exec);
    return captured;
}

bool DecodeGraphSuite::has_phase(const DecodeGraphKey& key) const noexcept {
    const auto it = graphs_.find(key);
    return it != graphs_.end() && it->second.ready();
}

void DecodeGraphSuite::invalidate_all() noexcept { graphs_.clear(); }

} // namespace ninfer::models::common
