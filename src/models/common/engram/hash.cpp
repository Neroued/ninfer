#include "common/engram/hash.h"

#include "ninfer/model/contract.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::common::engram {

void LookupBatch::validate(std::span<const std::uint32_t> table_rows,
                           std::span<std::byte> output) const {
    if (rows.size() % kColumns || rows.size() / kColumns != tokens * table_rows.size() ||
        (!active_mask.empty() && active_mask.size() != tokens) || output.size() != bytes())
        throw std::invalid_argument("inconsistent Engram lookup extents");
    const auto stride = tokens * kColumns;
    for (std::size_t l = 0; l < table_rows.size(); ++l)
        for (auto id : std::span(rows).subspan(l * stride, stride))
            if (id < 0 || id >= table_rows[l]) throw std::out_of_range("Engram row outside table");
}

HashPlan::HashPlan(std::span<const std::int32_t> compressed_token_map,
                   std::span<const std::int64_t> multipliers, std::span<const std::int64_t> primes,
                   TokenId pad_token_id)
    : map_(compressed_token_map.begin(), compressed_token_map.end()) {
    if (pad_token_id < 0 || static_cast<std::size_t>(pad_token_id) >= map_.size() ||
        primes.empty() || primes.size() % kColumns ||
        multipliers.size() != primes.size() / kColumns * (kHistory + 1))
        throw std::invalid_argument("invalid Engram resource dimensions");
    pad_                = map_[pad_token_id];
    const auto [lo, hi] = std::ranges::minmax(map_);
    if (lo < 0) throw std::invalid_argument("negative compressed Engram token");
    max_compressed_id_ = hi;
    for (auto m : multipliers)
        if (m <= 0 || !(m & 1) || (hi && m > INT64_MAX / hi))
            throw std::invalid_argument("invalid or overflowing Engram multiplier");

    layers_.resize(primes.size() / kColumns);
    for (auto& layer : layers_) {
        std::ranges::copy(multipliers.first(kHistory + 1), layer.multipliers.begin());
        multipliers = multipliers.subspan(kHistory + 1);
        std::ranges::copy(primes.first(kColumns), layer.primes.begin());
        primes     = primes.subspan(kColumns);
        layer.rows = 0;
        for (std::size_t c = 0; c < kColumns; ++c) {
            const auto p = layer.primes[c];
            if (p < 2 || p > UINT32_MAX - layer.rows)
                throw std::invalid_argument("invalid Engram bucket range");
            layer.offsets[c] = layer.rows;
            layer.rows += static_cast<std::uint32_t>(p);
        }
    }
}

std::uint32_t HashPlan::table_rows(std::size_t layer) const { return layers_.at(layer).rows; }

History HashPlan::history(std::span<const TokenId> raw,
                          std::span<const std::uint8_t> active_mask) const {
    if (raw.size() != kHistory || (!active_mask.empty() && active_mask.size() != kHistory))
        throw std::invalid_argument("invalid Engram raw history extent");
    History result;
    for (std::size_t i = 0; i < kHistory; ++i)
        result[i] = raw[i] == ops::kEngramDeadToken || (!active_mask.empty() && !active_mask[i])
                        ? ops::kEngramDeadToken
                        : map_.at(static_cast<std::size_t>(raw[i]));
    return result;
}

LookupBatch HashPlan::hash(std::span<const TokenSequence> sequences) const {
    LookupBatch batch;
    for (const auto& seq : sequences) batch.tokens += seq.ids.size();
    batch.rows.resize(layers_.size() * batch.tokens * kColumns);
    std::size_t cursor = 0;
    std::vector<TokenId> normalized;
    for (auto seq : sequences) {
        for (auto id : seq.history_in)
            if (id < ops::kEngramDeadToken || id > max_compressed_id_)
                throw std::out_of_range("invalid compressed Engram history");
        const bool has_dead = std::ranges::find(seq.ids, ops::kEngramDeadToken) != seq.ids.end();
        if (has_dead || !seq.active_mask.empty()) {
            if (!seq.active_mask.empty() && seq.active_mask.size() != seq.ids.size())
                throw std::invalid_argument("invalid Engram mask length");
            if (batch.active_mask.empty()) batch.active_mask.resize(batch.tokens, 1);
            auto mask = std::span(batch.active_mask).subspan(cursor, seq.ids.size());
            std::ranges::copy(seq.active_mask, mask.begin());
            if (has_dead) {
                // L1 requires an in-vocabulary raw ID even for inactive rows.
                normalized.assign(seq.ids.begin(), seq.ids.end());
                for (std::size_t i = 0; i < normalized.size(); ++i) {
                    if (normalized[i] != ops::kEngramDeadToken) continue;
                    normalized[i] = 0;
                    mask[i]       = 0;
                }
                seq.ids = normalized;
            }
            seq.active_mask = mask;
        }
        for (std::size_t l = 0; l < layers_.size(); ++l) {
            const auto& layer = layers_[l];
            const ops::EngramHashSpec spec{kHistory + 1,      kHeads,       pad_,         map_,
                                           layer.multipliers, layer.primes, layer.offsets};
            const auto dst =
                std::span(batch.rows)
                    .subspan((l * batch.tokens + cursor) * kColumns, seq.ids.size() * kColumns);
            // Commit an aliased history only after every layer has read it.
            ops::compute_engram_hashes_cpu(spec, seq.history_in, seq.ids, seq.active_mask, dst,
                                           l + 1 == layers_.size() ? seq.history_out
                                                                   : std::span<std::int32_t>{});
        }
        cursor += seq.ids.size();
    }
    return batch;
}

LookupBatch HashPlan::lookahead(const model::NgramLookaheadRange& hint,
                                std::span<const std::uint8_t> active_mask) const {
    const std::span ids(hint.token_ids);
    if (!hint.token_count || ids.size() != kHistory + hint.token_count ||
        (!active_mask.empty() && active_mask.size() != ids.size()))
        throw std::invalid_argument("invalid Engram lookahead window");
    auto tail = history(ids.first(kHistory),
                        active_mask.empty() ? active_mask : active_mask.first(kHistory));
    const TokenSequence seq{ids.subspan(kHistory),
                            active_mask.empty() ? active_mask : active_mask.subspan(kHistory),
                            tail};
    return hash({&seq, 1});
}

} // namespace ninfer::models::common::engram
