#include "deepseek_v41/engram_hasher.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::deepseek_v41 {

DeepSeekEngramHasher::DeepSeekEngramHasher(const DeepSeekV41Config& cfg,
                                           BakedEngramResources resources,
                                           std::span<const std::uint32_t> owned_slots)
    : resources_(std::move(resources)),
      columns_(cfg.text.engram.num_hash_cols()),
      history_tokens_(cfg.text.engram.history_tokens()),
      image_token_id_(cfg.text.image_token_id) {
    const auto& eng = cfg.text.engram;
    if (!eng.present || eng.num_embeddings.empty() || columns_ == 0U || history_tokens_ == 0U) {
        throw std::invalid_argument("DeepSeekEngramHasher: model config has no Engram layers");
    }
    const std::size_t n_total = eng.num_embeddings.size();
    const std::size_t max_ng  = eng.max_ngram_size;
    if (resources_.compressed_token_map.size() != cfg.text.vocab_size ||
        resources_.multipliers.size() != n_total * max_ng ||
        resources_.primes.size() != n_total * columns_) {
        throw std::invalid_argument("DeepSeekEngramHasher: baked resource dimensions mismatch");
    }

    std::vector<std::uint32_t> slots;
    if (owned_slots.empty()) {
        slots.resize(n_total);
        for (std::size_t i = 0U; i < n_total; ++i) { slots[i] = static_cast<std::uint32_t>(i); }
    } else {
        slots.assign(owned_slots.begin(), owned_slots.end());
        for (std::size_t i = 0U; i < slots.size(); ++i) {
            if (slots[i] >= n_total || (i > 0U && slots[i] <= slots[i - 1U])) {
                throw std::invalid_argument(
                    "DeepSeekEngramHasher: owned_slots must be strictly increasing within [0, N)");
            }
        }
    }

    const std::int32_t pad_compressed =
        resources_.compressed_token_map.at(static_cast<std::size_t>(eng.pad_id));

    const std::size_t n_layers = slots.size();
    table_rows_.resize(n_layers);
    offsets_.resize(n_layers * columns_, 0);
    layer_specs_.resize(n_layers);
    for (std::size_t l = 0U; l < n_layers; ++l) {
        const std::size_t slot = slots[l];
        table_rows_[l]         = eng.num_embeddings[slot];
        std::int64_t cursor    = 0;
        for (std::size_t c = 0U; c < columns_; ++c) {
            const std::int64_t p = resources_.primes[slot * columns_ + c];
            if (p <= 0) {
                throw std::invalid_argument("DeepSeekEngramHasher: non-positive engram prime");
            }
            offsets_[l * columns_ + c] = cursor;
            cursor += p;
        }
        if (cursor != static_cast<std::int64_t>(table_rows_[l])) {
            throw std::invalid_argument("DeepSeekEngramHasher: sum of engram primes (" +
                                        std::to_string(cursor) + ") disagrees with num_embeddings (" +
                                        std::to_string(table_rows_[l]) + ")");
        }
        auto& sp                = layer_specs_[l];
        sp.max_ngram_size       = static_cast<std::int32_t>(eng.max_ngram_size);
        sp.num_heads            = static_cast<std::int32_t>(eng.n_heads);
        sp.pad_compressed_id    = pad_compressed;
        sp.compressed_token_map = resources_.compressed_token_map;
        sp.multipliers          = std::span<const std::int64_t>(
            resources_.multipliers.data() + slot * max_ng, max_ng);
        sp.primes =
            std::span<const std::int64_t>(resources_.primes.data() + slot * columns_, columns_);
        sp.offsets = std::span<const std::int64_t>(offsets_.data() + l * columns_, columns_);
    }
}

const ops::EngramHashSpec& DeepSeekEngramHasher::layer_spec(std::size_t layer) const {
    if (layer >= layer_specs_.size()) {
        throw std::out_of_range("DeepSeekEngramHasher::layer_spec out of range");
    }
    return layer_specs_[layer];
}

void DeepSeekEngramHasher::hash(const common::ngram::TokenBatch& batch,
                                common::ngram::LookupBatch& out) const {
    if (batch.rows == 0U) {
        throw std::invalid_argument("DeepSeekEngramHasher::hash: rows must be > 0");
    }
    const bool ragged = !batch.offsets.empty();
    std::size_t total_tokens = 0U;
    std::uint32_t width      = 0U;
    if (ragged) {
        if (batch.offsets.size() != static_cast<std::size_t>(batch.rows) + 1U ||
            batch.offsets.front() != 0U || batch.offsets.back() != batch.ids.size()) {
            throw std::invalid_argument("DeepSeekEngramHasher::hash: invalid ragged offsets");
        }
        total_tokens = batch.ids.size();
    } else {
        if (batch.ids.empty() || (batch.ids.size() % batch.rows) != 0U) {
            throw std::invalid_argument("DeepSeekEngramHasher::hash: invalid batched ids size");
        }
        width        = static_cast<std::uint32_t>(batch.ids.size() / batch.rows);
        total_tokens = batch.ids.size();
        if (!batch.valid_columns.empty() && batch.valid_columns.size() != batch.rows) {
            throw std::invalid_argument("DeepSeekEngramHasher::hash: valid_columns size mismatch");
        }
    }
    if (!batch.history.empty() &&
        batch.history.size() != static_cast<std::size_t>(batch.rows) * history_tokens_) {
        throw std::invalid_argument("DeepSeekEngramHasher::hash: history size mismatch");
    }
    if (!batch.active_mask.empty() && batch.active_mask.size() != total_tokens) {
        throw std::invalid_argument("DeepSeekEngramHasher::hash: active_mask size mismatch");
    }

    const std::size_t n_layers = layer_specs_.size();
    const std::size_t n_cols   = columns_;
    const std::int64_t vocab   = static_cast<std::int64_t>(resources_.compressed_token_map.size());

    out.tokens = total_tokens;
    out.rows.assign(n_layers * total_tokens * n_cols, -1);
    out.active_mask.assign(total_tokens, 0U);
    if (total_tokens == 0U) { return; }

    std::vector<std::int32_t> hist_compressed(history_tokens_, ops::kEngramDeadToken);
    std::vector<std::int32_t> row_ids;
    std::vector<std::uint8_t> row_active;

    for (std::uint32_t r = 0U; r < batch.rows; ++r) {
        const std::size_t row_begin =
            ragged ? static_cast<std::size_t>(batch.offsets[r]) : static_cast<std::size_t>(r) * width;
        const std::size_t row_end =
            ragged ? static_cast<std::size_t>(batch.offsets[r + 1U]) : row_begin + width;
        if (row_end < row_begin || row_end > total_tokens) {
            throw std::invalid_argument("DeepSeekEngramHasher::hash: non-monotonic ragged offsets");
        }
        const std::size_t row_len = row_end - row_begin;
        if (row_len == 0U) { continue; }

        const std::size_t valid_len =
            (!ragged && !batch.valid_columns.empty())
                ? std::min<std::size_t>(row_len, batch.valid_columns[r])
                : row_len;

        // Convert raw history IDs to compressed IDs; negative or image tokens break n-gram lookback.
        std::fill(hist_compressed.begin(), hist_compressed.end(), ops::kEngramDeadToken);
        if (!batch.history.empty()) {
            const std::size_t hbase = static_cast<std::size_t>(r) * history_tokens_;
            for (std::size_t h = 0U; h < history_tokens_; ++h) {
                const TokenId raw = batch.history[hbase + h];
                if (raw < 0 || raw == image_token_id_ || static_cast<std::int64_t>(raw) >= vocab) {
                    hist_compressed[h] = ops::kEngramDeadToken;
                } else {
                    hist_compressed[h] =
                        resources_.compressed_token_map[static_cast<std::size_t>(raw)];
                }
            }
        }

        row_ids.resize(row_len);
        row_active.resize(row_len);
        for (std::size_t j = 0U; j < row_len; ++j) {
            const std::size_t t     = row_begin + j;
            const TokenId raw       = batch.ids[t];
            const bool mask_active  = batch.active_mask.empty() || batch.active_mask[t] != 0U;
            const bool slot_live    = (j < valid_len) && mask_active && raw >= 0 &&
                                      raw != image_token_id_;
            if (slot_live) {
                if (static_cast<std::int64_t>(raw) >= vocab) {
                    throw std::out_of_range("DeepSeekEngramHasher::hash: token ID out of vocab range");
                }
                row_ids[j]         = raw;
                row_active[j]      = 1U;
                out.active_mask[t] = 1U;
            } else {
                row_ids[j]         = 0;
                row_active[j]      = 0U;
                out.active_mask[t] = 0U;
            }
        }

        for (std::size_t l = 0U; l < n_layers; ++l) {
            std::span<std::int64_t> dst(out.rows.data() + (l * total_tokens + row_begin) * n_cols,
                                        row_len * n_cols);
            ops::compute_engram_hashes_cpu(layer_specs_[l], hist_compressed, row_ids, row_active,
                                           dst);
            for (std::size_t j = 0U; j < row_len; ++j) {
                if (row_active[j] == 0U) {
                    std::fill_n(dst.data() + j * n_cols, n_cols, std::int64_t{-1});
                }
            }
        }
    }
}

} // namespace ninfer::models::deepseek_v41
