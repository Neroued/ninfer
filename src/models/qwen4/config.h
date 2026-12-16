#pragma once

#include "common/dflash/config.h"
#include "common/qwen/vision/config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/model/registry.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::qwen4 {

enum class MixerKind : std::uint8_t {
    Gdn = 0, // linear_attention (Gated DeltaNet)
    Qsa = 1, // indexed_attention (Query-Sparse Attention)
};

using common::dflash::DFlashConfig;
using common::dflash::DraftLayerKind;

struct HcConfig {
    std::uint32_t streams = 4;
    std::uint32_t lowrank = 256;
};

struct GdnConfig {
    std::uint32_t key_heads             = 0;
    std::uint32_t value_heads           = 0;
    std::uint32_t key_dim               = 128;
    std::uint32_t value_dim             = 128;
    std::uint32_t conv_width            = 4;
    ops::NormGateKind output_gate_kind  = ops::NormGateKind::Sigmoid;

    [[nodiscard]] std::uint32_t key_width() const noexcept { return key_heads * key_dim; }
    [[nodiscard]] std::uint32_t value_width() const noexcept { return value_heads * value_dim; }
    [[nodiscard]] std::uint32_t conv_channels() const noexcept {
        return 2U * key_width() + value_width();
    }
};

struct QsaConfig {
    std::uint32_t query_heads      = 0;
    std::uint32_t kv_heads         = 0;
    std::uint32_t head_dim         = 256;
    std::uint32_t index_heads      = 4;
    std::uint32_t index_kv_heads   = 1;
    std::uint32_t index_dim        = 128;
    std::uint32_t compression      = 4;
    std::uint32_t block_budget     = 512; // indexer_budget / compression
    float rope_theta               = 10'000'000.0F;
    float partial_rotary_factor    = 0.25F;
    std::uint32_t rotary_dim       = 64;
    std::array<std::uint32_t, 3> rope_sections{11, 11, 10};
    bool rope_interleaved          = true;

    [[nodiscard]] std::uint32_t query_width() const noexcept { return query_heads * head_dim; }
    [[nodiscard]] std::uint32_t kv_width() const noexcept { return kv_heads * head_dim; }
    [[nodiscard]] std::uint32_t index_query_width() const noexcept {
        return index_heads * index_dim;
    }
    [[nodiscard]] std::uint32_t index_key_width() const noexcept {
        return index_kv_heads * index_dim;
    }
};

struct PleConfig {
    TokenId eos_token_id          = 0; // Sentinel for n-gram hashing and token history.
    std::uint32_t layer           = 0;
    std::uint32_t shards          = 0;
    std::uint32_t rows_per_shard  = 0;
    std::uint32_t embedding       = 0;
    std::uint32_t ngram_size      = 3;
    std::uint32_t heads_per_ngram = 8;
    std::uint32_t row_width       = 128;
    std::uint32_t conv_width      = 4;
    std::uint32_t dilation        = 3;

    [[nodiscard]] std::uint32_t history_columns() const noexcept {
        return (conv_width - 1U) * dilation;
    }
};

struct TextConfig {
    std::string architecture;
    std::string model_type;
    bool is_moe        = false;
    bool is_exp_family = false; // qwen4_exp_text / Qwen4Exp (Flash Next)

    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t num_hidden_layers       = 0;
    std::uint32_t max_position_embeddings = 1048576;
    bool tie_word_embeddings              = false;
    float rms_norm_eps                    = 1.0e-6F;
    std::optional<TokenId> config_eos_token_id; // First text-config EOS, before generation overrides.

    HcConfig hc{};
    GdnConfig gdn{};
    QsaConfig qsa{};
    std::optional<PleConfig> ple;

    std::vector<MixerKind> layer_types;
    std::vector<std::uint32_t> gdn_layer_index; // layer -> local GDN ordinal (UINT32_MAX if QSA)
    std::vector<std::uint32_t> qsa_layer_index; // layer -> local QSA ordinal (UINT32_MAX if GDN)
    std::uint32_t num_gdn_layers = 0;
    std::uint32_t num_qsa_layers = 0;

    // Dense FFN geometry (when !is_moe)
    std::uint32_t intermediate_size = 0;

    // MoE FFN geometry (when is_moe)
    std::uint32_t num_experts                     = 0;
    std::uint32_t num_experts_per_tok             = 0;
    std::uint32_t moe_intermediate_size           = 0;
    std::uint32_t shared_expert_intermediate_size = 0;

    // Proposal head (Qwen4 uses full-vocab quantized proposal/head, indexed == false)
    bool has_proposal_head = false;
    bool proposal_indexed  = false;

    [[nodiscard]] std::uint32_t residual_width() const noexcept { return hidden_size * hc.streams; }
    [[nodiscard]] std::uint32_t sp_start_layer() const noexcept { return ple ? ple->layer : 0U; }
};

struct MtpConfig {
    bool present = false;
    bool is_moe  = false;
};

struct Qwen4Config {
    TextConfig text;
    std::optional<qwen::vision::VisionConfig> vision;
    qwen::vision::VisionPreprocessorOptions vision_preprocessor;
    MtpConfig mtp;
    DFlashConfig dflash;
    std::vector<TokenId> eos_token_ids;
};

[[nodiscard]] model::ArtifactMatcher qwen4_artifact_matcher() noexcept;
[[nodiscard]] bool is_qwen4_artifact(const artifact::Reader& reader) noexcept;
[[nodiscard]] Qwen4Config parse_config(const artifact::Reader& reader);

} // namespace ninfer::models::qwen4
