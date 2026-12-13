#include "qwen4/ple/hash.h"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace ninfer::models::qwen4::ple {

void TokenBatch::validate() const {
    if (ids.empty() || tails.empty()) throw std::invalid_argument("empty PLE batch");
    if (!offsets.empty()) {
        if (offsets.size() != tails.size() + 1 || offsets.front() != 0 ||
            offsets.back() != ids.size() || !std::ranges::is_sorted(offsets) ||
            !valid_columns.empty())
            throw std::invalid_argument("invalid PLE packed sequence offsets");
    } else if (ids.size() % tails.size() ||
               (!valid_columns.empty() &&
                (valid_columns.size() != tails.size() ||
                 std::ranges::max(valid_columns) > ids.size() / tails.size()))) {
        throw std::invalid_argument("invalid PLE batch extents");
    }
    for (const auto& tail : tails)
        if (tail[0] < -1 || tail[1] < -1) throw std::invalid_argument("invalid PLE token tail");
}

TokenHasher::TokenHasher(const HashControls& hash, TokenId eos) : hash_(hash.to_ops()), eos_(eos) {
    if (eos < 0 || std::ranges::min(hash_.vocab_sizes) == 0)
        throw std::invalid_argument("invalid PLE EOS or hash modulus");
}

bool TokenHasher::rows(const TokenBatch& batch, std::size_t column, HeadRows& output) const {
    std::size_t b, t;
    if (batch.offsets.empty()) {
        const auto stride = batch.ids.size() / batch.tails.size();
        b                 = column / stride;
        t                 = column % stride;
        if (!batch.valid_columns.empty() && t >= batch.valid_columns[b]) return false;
    } else {
        const auto it = std::ranges::upper_bound(batch.offsets, column);
        b             = static_cast<std::size_t>(it - batch.offsets.begin() - 1);
        t             = column - batch.offsets[b];
    }
    const auto tail  = batch.tails[b];
    const auto prior = [&](std::size_t i) { return tail[i] == -1 ? eos_ : tail[i]; };
    const auto x     = batch.ids[column];
    const auto p     = t ? batch.ids[column - 1] : prior(1);
    const auto o     = p == eos_ ? eos_ : (t >= 2 ? batch.ids[column - 2] : prior(t));
    const auto& m    = hash_.multipliers;
    // Multiply modulo 2^64 before interpreting the XOR as a signed dividend.
    const auto pair   = std::uint64_t(x) * m[0] ^ std::uint64_t(p) * m[1];
    const auto triple = pair ^ std::uint64_t(o) * m[2];
    for (std::size_t h = 0; h < kHeads; ++h) {
        const std::int64_t vocab = hash_.vocab_sizes[h];
        const auto rem = std::bit_cast<std::int64_t>(h < kHeads / 2 ? pair : triple) % vocab;
        output[h]      = hash_.offsets[h] + static_cast<std::uint32_t>(rem < 0 ? rem + vocab : rem);
    }
    return true;
}

} // namespace ninfer::models::qwen4::ple
