#pragma once

#include "core/platform.h"

#include <array>
#include <stdexcept>
#include <utility>

namespace ninfer::ops::detail::qsa {

struct HeadCounts {
    int query, kv;
    constexpr bool operator==(const HeadCounts&) const = default;
};

inline constexpr std::array kRegisteredHeadCounts{
    HeadCounts{12, 1},
    HeadCounts{24, 2},
#if NINFER_TARGET_RTX5090
    HeadCounts{24, 4},
    HeadCounts{16, 2},
#endif
};

constexpr bool is_registered_head_geometry(HeadCounts heads) {
    for (const auto registered : kRegisteredHeadCounts)
        if (heads == registered) return true;
    return false;
}

constexpr bool is_registered_kv_heads(int kv_heads) {
    for (const auto registered : kRegisteredHeadCounts)
        if (kv_heads == registered.kv) return true;
    return false;
}

template <int QueryHeads, int KvHeads>
struct HeadGeometry {
    static_assert(QueryHeads > 0 && KvHeads > 0 && QueryHeads % KvHeads == 0);
    static constexpr int query_heads = QueryHeads;
    static constexpr int kv_heads    = KvHeads;
    static constexpr int ratio       = QueryHeads / KvHeads;
    static constexpr HeadCounts counts{QueryHeads, KvHeads};
};

template <class Launch>
void dispatch_head_geometry(HeadCounts heads, const Launch& launch) {
    const bool matched = [&]<std::size_t... I>(std::index_sequence<I...>) {
        return ((heads == kRegisteredHeadCounts[I] &&
                 (launch.template operator()<
                      HeadGeometry<kRegisteredHeadCounts[I].query, kRegisteredHeadCounts[I].kv>>(),
                  true)) ||
                ...);
    }(std::make_index_sequence<kRegisteredHeadCounts.size()>{});
    if (!matched) throw std::invalid_argument("QSA: unsupported query/KV heads");
}

} // namespace ninfer::ops::detail::qsa
