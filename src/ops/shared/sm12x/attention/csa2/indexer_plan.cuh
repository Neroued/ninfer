#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops::sm12x_attn::csa2 {
// Bounded by the machine and query batch, never by the context. A leaf
// holds up to 864 pending slot keys and an optional 2048 block frontier plus staging.
constexpr int leaf_slots    = 864;
constexpr int block_queue   = 4096;
constexpr int parent_keys   = 4096;
constexpr int parent_bins   = 128;
constexpr int leaf_stride   = leaf_slots + block_queue;
constexpr int parent_stride = 2048 + parent_bins;

inline std::size_t pipeline_bytes(std::size_t rows, int sms) {
    // Above one leaf per query the parent kernel publishes directly.
    // Intermediate nodes are bounded by the split budget even when the
    // query count is unbounded.
    const auto budget  = std::size_t(sms) * 6;
    const auto leaves  = std::max(rows, budget);
    const auto parents = 2 * budget;
    return (leaves * leaf_stride + parents * parent_stride) * sizeof(std::uint64_t);
}
} // namespace ninfer::ops::sm12x_attn::csa2
