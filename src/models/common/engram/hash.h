#pragma once

#include "common/engram/types.h"

#include <array>

namespace ninfer::model {
struct NgramLookaheadRange;
}

namespace ninfer::models::common::engram {

using History = std::array<std::int32_t, kHistory>;

struct TokenSequence {
    std::span<const TokenId> ids; // Raw IDs. An explicit DEAD acts like mask=0.
    std::span<const std::uint8_t> active_mask{};
    // Chronological compressed IDs or DEAD. Empty denotes the sequence start.
    std::span<const std::int32_t> history_in{};
    std::span<std::int32_t> history_out{}; // Optional. May alias history_in.
};

class HashPlan {
public:
    // Own the baked controls. The two I64 arrays are flattened in layer order.
    HashPlan(std::span<const std::int32_t> compressed_token_map,
             std::span<const std::int64_t> multipliers, std::span<const std::int64_t> primes,
             TokenId pad_token_id = 2);

    [[nodiscard]] std::uint32_t table_rows(std::size_t layer) const;
    // Convert the model contract's left-padded raw history. -1 and masked
    // image positions both block access to earlier history.
    [[nodiscard]] History history(std::span<const TokenId> raw,
                                  std::span<const std::uint8_t> active_mask = {}) const;
    // Ragged sequences are concatenated, never hashed across a row boundary.
    [[nodiscard]] LookupBatch hash(std::span<const TokenSequence> sequences) const;
    // The optional mask covers the full hint, including all three history IDs.
    [[nodiscard]] LookupBatch lookahead(const model::NgramLookaheadRange&,
                                        std::span<const std::uint8_t> active_mask = {}) const;

private:
    struct Layer {
        std::array<std::int64_t, kHistory + 1> multipliers;
        std::array<std::int64_t, kColumns> primes, offsets;
        std::uint32_t rows;
    };

    std::vector<std::int32_t> map_;
    std::int32_t pad_, max_compressed_id_;
    std::vector<Layer> layers_;
};

} // namespace ninfer::models::common::engram
