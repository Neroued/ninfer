#pragma once

#include "models/common/qwen/vision/config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5 {

enum class LayerKind : std::uint8_t {
    Gdn           = 0, // linear_attention (Gated DeltaNet)
    FullAttention = 1, // full_attention (GQA + output_gate + Partial M-RoPE)
};

enum class DraftLayerKind : std::uint8_t {
    SlidingAttention = 0,
    FullAttention    = 1,
};

struct TextConfig {
    std::string architecture;
    std::string model_type;
    bool is_moe = false;

    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 262144;
    bool tie_word_embeddings              = false;
    float rms_norm_eps                    = 1.0e-6F;

    std::vector<LayerKind> layer_types;
    std::vector<std::uint32_t> gdn_layer_index;       // layer -> local GDN ordinal (UINT32_MAX if Full)
    std::vector<std::uint32_t> full_attn_layer_index; // layer -> local Full ordinal (UINT32_MAX if GDN)
    std::uint32_t num_gdn_layers       = 0;
    std::uint32_t num_full_attn_layers = 0;

    // Full GQA geometry
    std::uint32_t num_attention_heads = 0;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t head_dim            = 256;
    float rope_theta                  = 10'000'000.0F;
    float partial_rotary_factor       = 0.25F;
    std::uint32_t rotary_dim          = 64;
    std::array<std::int32_t, 3> mrope_section{11, 11, 10};
    bool mrope_interleaved = true;

    // GDN linear attention geometry
    std::uint32_t linear_num_key_heads    = 0;
    std::uint32_t linear_key_head_dim     = 128;
    std::uint32_t linear_num_value_heads  = 0;
    std::uint32_t linear_value_head_dim   = 128;
    std::uint32_t linear_conv_kernel_dim  = 4;

    // Dense MLP geometry (when !is_moe)
    std::uint32_t intermediate_size = 0;

    // MoE geometry (when is_moe)
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;

    // Indexed proposal head (optional)
    bool has_indexed_proposal       = false;
    std::uint32_t proposal_rows     = 0;

    [[nodiscard]] std::uint32_t gdn_key_width() const noexcept {
        return linear_num_key_heads * linear_key_head_dim;
    }
    [[nodiscard]] std::uint32_t gdn_value_width() const noexcept {
        return linear_num_value_heads * linear_value_head_dim;
    }
    [[nodiscard]] std::uint32_t gdn_conv_channels() const noexcept {
        return 2U * gdn_key_width() + gdn_value_width();
    }
    [[nodiscard]] std::uint32_t attn_q_width() const noexcept {
        return num_attention_heads * head_dim;
    }
    [[nodiscard]] std::uint32_t attn_kv_width() const noexcept {
        return num_key_value_heads * head_dim;
    }
};

struct MtpConfig {
    bool present = false;
    bool is_moe  = false;
};

struct DFlashConfig {
    bool present               = false;
    bool is_v2                 = false; // false = DFlash1 ("dflash"), true = DFlash2 ("dflash2")
    std::string binding_prefix;         // "dflash" or "dflash2"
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
    TokenId mask_token_id             = 0;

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

struct Qwen35Config {
    TextConfig text;
    std::optional<qwen::vision::VisionConfig> vision;
    qwen::vision::VisionPreprocessorOptions vision_preprocessor;
    MtpConfig mtp;
    DFlashConfig dflash;
    std::vector<TokenId> eos_token_ids;
};

[[nodiscard]] bool is_qwen3_5_artifact(const artifact::Reader& reader) noexcept;
[[nodiscard]] Qwen35Config parse_config(const artifact::Reader& reader);

} // namespace ninfer::models::qwen3_5
