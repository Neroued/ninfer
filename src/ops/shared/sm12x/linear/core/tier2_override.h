#pragma once

#include "shared/sm12x/linear/core/cost_model.h"

#include <array>

namespace ninfer::ops::sm12x::cost {
struct Tier2Key {
    std::uint32_t sku;
    QType dtype;
    QuantLayout layout;
    std::int32_t rows, k, tokens;
    ActivationPolicy policy;
    ScaleLayout packet;
    EpilogueMask epilogue;
    bool operator==(const Tier2Key&) const = default;
};

struct Override {
    Tier2Key key;
    std::uint32_t kernel_id;
    Plan plan;
    std::uint32_t evidence;
};

template <std::size_t N>
class Overrides {
    static_assert(N <= 3);
    std::array<Override, N> entries_;
public:
    consteval explicit Overrides(std::array<Override, N> entries) : entries_(entries) {
        for (std::size_t i = 0; i < N; ++i) {
            if (!entries[i].evidence) throw "missing evidence";
            for (std::size_t j = 0; j < i; ++j)
                if (entries[i].key == entries[j].key) throw "duplicate override";
        }
    }

    constexpr const Override* lookup(Tier2Key key) const {
        for (const auto& entry : entries_)
            if (entry.key == key) return &entry;
        return nullptr;
    }
};
} // namespace ninfer::ops::sm12x::cost
