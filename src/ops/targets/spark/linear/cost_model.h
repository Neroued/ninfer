#pragma once

#include "shared/sm12x/linear/core/cost_model.h"

#include <array>
#include <cstdint>
#include <span>

namespace ninfer::ops::target_linear {

// Only evaluated on host route selection. Leaf nodes reuse the two child
// indices for kernel ID and split count. A split mode of zero is unsplit.
struct ColdNode {
    std::int64_t cut;
    std::uint16_t left, right;
    std::int8_t feature;
    sm12x::SplitKMode mode;
};

constexpr ColdNode branch(std::int8_t feature, std::int64_t cut, std::uint16_t left,
                          std::uint16_t right) {
    return {cut, left, right, feature, sm12x::SplitKMode::None};
}

constexpr ColdNode leaf(std::uint16_t id, int mode, std::uint16_t splits) {
    return {0, id, splits, -1, static_cast<sm12x::SplitKMode>(mode)};
}

struct ColdTable {
    QType qtype;
    ActivationPolicy policy;
    int min_rows, max_rows;
    int min_tokens, max_tokens;
    int min_k, max_k;
    std::span<const ColdNode> nodes;
    common::ProjectionKind kind = common::ProjectionKind::Linear;
};

inline sm12x::SchedulePreference cold_schedule(std::span<const ColdTable> tables,
                                               const sm12x::ProblemDesc& p) noexcept {
    const ColdTable* selected = nullptr;
    for (const auto& table : tables) {
        if (p.qtype != table.qtype || p.policy != table.policy ||
            p.m < table.min_rows || p.m > table.max_rows ||
            p.n < table.min_tokens || p.n > table.max_tokens ||
            p.k < table.min_k || p.k > table.max_k) {
            continue;
        }
        if (table.kind == p.kind) {
            selected = &table;
            break;
        }
        // Uncalibrated epilogues reuse the plain ranking if legal.
        if (table.kind == common::ProjectionKind::Linear) { selected = &table; }
    }
    if (!selected) { return {}; }
    // Match cold_features in the fitter. Footprints distinguish L2
    // pressure, and partial tiles have different wave and store costs.
    const std::int64_t rows = p.m, t = p.n, k = p.k;
    const std::array features{t, rows, k, rows * k, t * k, rows * t,
                              rows % 128, t % 128, k % 256};
    auto* node = selected->nodes.data();
    while (node->feature >= 0) {
        const bool left = features[node->feature] <= node->cut;
        node = &selected->nodes[left ? node->left : node->right];
    }
    return {node->left, node->mode, node->right};
}

} // namespace ninfer::ops::target_linear
