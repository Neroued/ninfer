#pragma once

#include "ninfer/artifact/reader.h"
#include "ninfer/types.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::common::dflash {

enum class DraftLayerKind : std::uint8_t {
    SlidingAttention = 0,
    FullAttention    = 1,
};

struct DFlashConfig {
    bool present   = false;
    bool is_v2     = false; // false = DFlash1 ("dflash"), true = DFlash2 ("dflash2")
    bool is_causal = false;
    std::string binding_prefix; // "dflash" or "dflash2"
    std::uint32_t num_hidden_layers   = 0;
    std::uint32_t intermediate_size   = 0;
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 128;
    std::uint32_t sliding_window      = 4096;
    float rms_norm_eps                = 1.0e-6F;
    float rope_theta                  = 10'000'000.0F;
    std::vector<DraftLayerKind> layer_types;
    std::vector<std::uint32_t> target_layer_ids;
    TokenId mask_token_id = 0;

    // DFlash2 extras (conv + candidate selector)
    std::uint32_t conv_kernel_size = 0;
    std::uint32_t conv_group_size  = 0;
    std::uint32_t selector_rank    = 0;
    std::uint32_t selector_top_k   = 0;

    [[nodiscard]] std::uint32_t num_sliding_layers() const noexcept {
        std::uint32_t c = 0;
        for (auto k : layer_types) {
            if (k == DraftLayerKind::SlidingAttention) { ++c; }
        }
        return c;
    }

    [[nodiscard]] std::uint32_t num_full_layers() const noexcept {
        std::uint32_t c = 0;
        for (auto k : layer_types) {
            if (k == DraftLayerKind::FullAttention) { ++c; }
        }
        return c;
    }
};

[[nodiscard]] DFlashConfig parse_dflash_config(const artifact::Reader& reader,
                                               std::uint32_t target_layers,
                                               std::uint32_t vocab_size);

// Returns true iff `feature_projection` can be TP-row-sharded across `tp_size`
// ranks while satisfying every quantization block alignment requirement of its
// underlying artifact storage.
[[nodiscard]] bool can_tp_row_shard_feature_projection(const artifact::Reader& reader,
                                                       std::string_view name,
                                                       std::uint64_t hidden_size,
                                                       std::uint32_t tp_size);

} // namespace ninfer::models::common::dflash
