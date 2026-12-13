#pragma once

#include "qwen4/ple/parameters.h"

namespace ninfer::models::qwen4::ple {

using TokenTail = std::array<TokenId, 2>; // Oldest first. Missing IDs are -1.
using HeadRows  = std::array<std::uint32_t, kHeads>;

// Borrowed [T,B] with T contiguous, or packed [N] with cumulative offsets [B+1].
// An absent valid_columns means every column is active.
struct TokenBatch {
    std::span<const TokenId> ids;
    std::span<const TokenTail> tails;
    std::span<const std::uint32_t> offsets{};
    std::span<const std::uint32_t> valid_columns{};

    void validate() const;
};

class TokenHasher {
public:
    TokenHasher(const HashControls& hash, TokenId eos);

    // On a validated batch returns false for padding, whose embedding is exact +0.
    [[nodiscard]] bool rows(const TokenBatch& batch, std::size_t column, HeadRows& output) const;

private:
    ops::NgramHashParameters hash_;
    TokenId eos_;
};

} // namespace ninfer::models::qwen4::ple
