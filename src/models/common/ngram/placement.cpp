#include "common/ngram/placement.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::common::ngram {
namespace {
using model::NgramPlacement;

PlacementDecision reservation(const NgramHasher& h, const PlacementBudget& b, NgramPlacement kind) {
    const std::size_t n = b.max_tokens;
    const auto cols     = kind == NgramPlacement::Disk && b.disk.column_shard_count
                              ? b.disk.column_shard_count
                              : h.columns();
    const auto entries  = n * cols * h.layer_count();
    const auto output   = entries * h.row_bytes();
    // AllGather scratch and the merged operand are reused on the reader stream.
    const auto merge     = cols == h.columns() ? 0 : 2 * n * h.columns() * h.row_bytes();
    const auto selectors = kind == NgramPlacement::Device ? entries * sizeof(std::int32_t) : 0;
    const auto pinned    = n * sizeof(TokenId) + (selectors ? selectors : output);
    const auto hash      = n * (sizeof(std::int64_t) * h.columns() * h.layer_count() +
                           h.history_tokens() * sizeof(TokenId) + 2 * sizeof(std::uint8_t));
    const auto io =
        kind == NgramPlacement::Disk ? b.disk.cache_bytes + b.disk.io_depth * kPageBytes : 0;
    return {kind, kind == NgramPlacement::Device ? b.local_weight_bytes : 0,
            kFlightSlots * (output + selectors) + merge,
            kind == NgramPlacement::Host ? b.shared_table_bytes : 0,
            kFlightSlots * (pinned + hash) + io};
}
} // namespace

PlacementDecision resolve_ngram_placement(const NgramHasher& h, model::NgramPlacement requested,
                                          std::span<const PlacementBudget> stage,
                                          std::uint32_t rank) {
    if (rank >= stage.size()) throw std::invalid_argument("invalid ngram placement rank");
    for (const auto kind : {NgramPlacement::Device, NgramPlacement::Host, NgramPlacement::Disk}) {
        if (requested != NgramPlacement::Auto && requested != kind) continue;
        const auto fits = [&](const auto& b) {
            if (!b.node_ranks || !b.max_tokens) return false;
            if (kind == NgramPlacement::Device &&
                (!b.local_weight_bytes ||
                 (requested == NgramPlacement::Auto && b.offload_moe_experts)))
                return false;
            if (kind == NgramPlacement::Host && (b.shared_physical_memory || !b.shared_table_bytes))
                return false;
            const auto r = reservation(h, b, kind);
            if (r.device_weight_bytes > b.device_bytes ||
                r.device_staging_bytes > b.device_bytes - r.device_weight_bytes ||
                r.per_rank_host_aux_bytes > b.per_rank_host_bytes ||
                r.node_shared_host_bytes > b.node_host_bytes ||
                r.per_rank_host_aux_bytes >
                    (b.node_host_bytes - r.node_shared_host_bytes) / b.node_ranks)
                return false;
            return !b.shared_physical_memory ||
                   r.per_rank_host_aux_bytes <=
                       b.device_bytes - r.device_staging_bytes - r.device_weight_bytes;
        };
        if (std::ranges::all_of(stage, fits)) return reservation(h, stage[rank], kind);
    }
    throw std::invalid_argument("ngram placement exceeds stage memory budget");
}
} // namespace ninfer::models::common::ngram
