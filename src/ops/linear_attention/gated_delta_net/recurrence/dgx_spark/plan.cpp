#include "ops/linear_attention/gated_delta_net/recurrence/plan.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace ninfer::ops::detail::gated_delta_net {
namespace {
int select_value_tile_by_waves(int value_heads, int longest, int segments, int total_chunks,
                               int sm_count) {
    // Narrow stripes fill a small grid. Wider stripes reduce replicated packet reads when
    // enough segments run concurrently. Also score the longest segment's wave separately
    // so short CTAs cannot justify a wide tile for the long tail of a skewed batch.
    const auto head_groups = static_cast<std::int64_t>(segments) * value_heads;
    if (head_groups <= sm_count / 16) return 8;
    const int longest_chunks = chunked::chunk_count(longest);
    int best                 = 64;
    double best_work         = std::numeric_limits<double>::infinity();

    struct Choice {
        int tile, cost;
    };

    for (const auto [tile, cost] : {Choice{64, 34}, Choice{32, 20}, Choice{16, 13}}) {
        const int stripes       = kStateDim / tile;
        const double blocks     = static_cast<double>(head_groups) * stripes;
        const double waves      = std::ceil(blocks / sm_count);
        const double tail_waves = std::ceil(static_cast<double>(value_heads) * stripes / sm_count);
        const double work =
            std::max(waves * total_chunks / segments, tail_waves * longest_chunks) * cost;
        if (work < best_work) {
            best      = tile;
            best_work = work;
        }
    }
    return best;
}
} // namespace

bool uses_register_direct(int qk_heads, int value_heads) {
    return qk_heads == 16 && value_heads == 32;
}

int first_chunked_tokens(int qk_heads, int value_heads) {
    return qk_heads == 8 && value_heads == 24 ? 11 : 16;
}

int first_solo_chunk_tokens(int qk_heads, int value_heads, int /*batch*/) {
    return first_chunked_tokens(qk_heads, value_heads);
}

int max_packed_window_chunks(int qk_heads, int value_heads) {
    // Bound packet traffic within the 24 MiB L2 and leave room for inputs and state.
    constexpr int default_chunks = 64;
    static_assert(default_chunks <= chunked::kInlineSeqs);
    if (qk_heads == 16 && value_heads == 32) return 48;
    if (qk_heads == 16 && value_heads == 48) return 32;
    if (qk_heads == 8 && value_heads == 24) return 40;
    return default_chunks;
}

int select_ragged_value_tile(int qk_heads, int value_heads, int tokens, int segments,
                             int total_chunks, int multiprocessor_count) {
    if (segments == 1) {
        if (qk_heads == 8 && value_heads == 24) return tokens <= 128 ? 32 : 64;
        if (uses_register_direct(qk_heads, value_heads)) {
            if (tokens <= 32) return 16;
            return tokens < 2048 ? 32 : 64;
        }
        if (value_heads == 32 || value_heads == 48) {
            if (tokens <= 128) return 16;
            return value_heads == 48 ? 64 : 32;
        }
    }
    return select_value_tile_by_waves(value_heads, tokens, segments, total_chunks,
                                      multiprocessor_count);
}

} // namespace ninfer::ops::detail::gated_delta_net
