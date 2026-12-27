#pragma once

#include "common/ngram/hasher.h"
#include "deepseek_v41/config.h"
#include "ninfer/ops/residual/engram.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::deepseek_v41 {

// Thin DeepSeek-V4.1 Engram N-gram policy adapter over unified common::ngram::NgramHasher.
// Consumes the baked resources from .ninfer (compressed_token_map, multipliers, primes) and
// delegates exact hash math to ops::compute_engram_hashes_cpu (zero runtime Unicode/PCG64).
class DeepSeekEngramHasher final : public common::ngram::NgramHasher {
public:
    DeepSeekEngramHasher(const DeepSeekV41Config& cfg, BakedEngramResources resources,
                         std::span<const std::uint32_t> owned_slots = {});

    [[nodiscard]] std::uint32_t layer_count() const noexcept override {
        return static_cast<std::uint32_t>(table_rows_.size());
    }
    [[nodiscard]] std::uint32_t columns() const noexcept override { return columns_; }
    [[nodiscard]] std::uint32_t row_bytes() const noexcept override {
        return static_cast<std::uint32_t>(ops::kEngramMxfp8RowBytes);
    }
    [[nodiscard]] std::span<const std::uint32_t> table_rows() const noexcept override {
        return table_rows_;
    }
    [[nodiscard]] std::uint32_t history_tokens() const noexcept override { return history_tokens_; }

    void hash(const common::ngram::TokenBatch& batch,
              common::ngram::LookupBatch& out) const override;

    [[nodiscard]] const ops::EngramHashSpec& layer_spec(std::size_t layer) const;
    [[nodiscard]] TokenId image_token_id() const noexcept { return image_token_id_; }

private:
    BakedEngramResources resources_;
    std::vector<std::int64_t> offsets_; // [num_layers * columns]
    std::vector<ops::EngramHashSpec> layer_specs_;
    std::vector<std::uint32_t> table_rows_;
    std::uint32_t columns_        = 0;
    std::uint32_t history_tokens_ = 0;
    TokenId image_token_id_       = -1;
};

} // namespace ninfer::models::deepseek_v41
