#pragma once

#include "ninfer/hash.h"

#include <ankerl/unordered_dense.h>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace ninfer {

// Avalanching hasher for Hash128 (already XXH3_128bits output; skips redundant mixing).
struct Hash128FlatHasher {
    using is_avalanching = void;

    [[nodiscard]] std::size_t operator()(const Hash128& h) const noexcept {
        return static_cast<std::size_t>(h.lo ^ (h.hi * 0x9E3779B97F4A7C15ULL));
    }
};

template <class Key, class Value, class Hash = ankerl::unordered_dense::hash<Key>,
          class KeyEqual = std::equal_to<Key>>
using FlatMap = ankerl::unordered_dense::map<Key, Value, Hash, KeyEqual>;

template <class Key, class Hash = ankerl::unordered_dense::hash<Key>,
          class KeyEqual = std::equal_to<Key>>
using FlatSet = ankerl::unordered_dense::set<Key, Hash, KeyEqual>;

} // namespace ninfer
