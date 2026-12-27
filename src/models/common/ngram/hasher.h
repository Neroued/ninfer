#pragma once

#include "ninfer/types.h"

#include <span>
#include <vector>

namespace ninfer::models::common::ngram {

// Contiguous [width, rows] or packed ragged ids with cumulative offsets. History
// is chronological, left padded with -1, with history_tokens entries per row.
struct TokenBatch {
    std::span<const TokenId> ids;
    std::span<const TokenId> history;
    std::span<const std::uint32_t> offsets;
    std::span<const std::uint32_t> valid_columns;
    std::span<const std::uint8_t> active_mask;
    std::uint32_t rows;
};

struct LookupBatch {
    std::size_t tokens = 0;
    std::vector<std::int64_t> rows;        // [layer][token][column], -1 gathers zero
    std::vector<std::uint8_t> active_mask; // [token], empty means all active
};

class NgramHasher {
public:
    virtual ~NgramHasher()                                                           = default;
    [[nodiscard]] virtual std::uint32_t layer_count() const noexcept                 = 0;
    [[nodiscard]] virtual std::uint32_t columns() const noexcept                     = 0;
    [[nodiscard]] virtual std::uint32_t row_bytes() const noexcept                   = 0;
    [[nodiscard]] virtual std::span<const std::uint32_t> table_rows() const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t history_tokens() const noexcept              = 0;

    // The model handles history boundaries and padding in its hash policy.
    // Storage applies the input mask, valid_columns and any additional output mask.
    virtual void hash(const TokenBatch&, LookupBatch&) const = 0;
};

} // namespace ninfer::models::common::ngram
