#pragma once

#include "deepseek_v41/vision/preprocessor_config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/types.h"

#include <climits>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {

struct MhcConfig {
    std::uint32_t streams             = 4;
    std::uint32_t sinkhorn_iterations = 20;
    float epsilon                     = 1e-6F;
};

struct RopeConfig {
    float rope_theta               = 10000.0F;
    float compress_rope_theta      = 160000.0F;
    std::uint32_t original_seq_len = 65536;
    float rope_factor              = 16.0F;
    float beta_fast                = 32.0F;
    float beta_slow                = 1.0F;
};

struct Csa2Config {
    std::uint32_t num_attention_heads   = 64;
    std::uint32_t head_dim              = 512;
    std::uint32_t rope_head_dim         = 64;
    std::uint32_t q_lora_rank           = 1280;
    std::uint32_t o_lora_rank           = 1024;
    std::uint32_t o_groups              = 8;
    std::uint32_t window_size           = 128;
    std::uint32_t index_n_heads         = 32;
    std::uint32_t index_head_dim        = 128;
    std::uint32_t index_topk            = 512;
    std::uint32_t candidate_source_layer = 20;
    std::uint32_t candidate_topk_blocks = 2048;
    std::uint32_t candidate_block_size  = 8;

    std::vector<std::uint32_t> compress_ratios;
    std::vector<std::uint32_t> kv_source_layer_ids;
    std::vector<std::uint32_t> index_source_layer_ids;

    // Precomputed per-main-layer mappings (size == num_hidden_layers).
    std::vector<bool> is_kv_source;
    std::vector<bool> is_index_source;
    std::vector<std::uint32_t> kv_source_for_layer;    // UINT32_MAX when ratio == 0
    std::vector<std::uint32_t> index_source_for_layer; // UINT32_MAX when ratio == 0
    std::vector<std::uint32_t> c2_kv_source_layers;    // Ordered KV sources with ratio == 2 (e.g. 2,8,14)
    std::vector<std::uint32_t> c1_kv_source_layers;    // Ordered KV sources with ratio == 1 (e.g. 20)
    std::vector<std::uint32_t> compressed_plane_layer_idx; // Local layer idx within c2 or c1 group
    std::vector<std::uint32_t> ca_state_layer_idx;     // Index in [0, c2_kv_source_layers.size()) or UINT32_MAX

    // CED Encoder/Decoder boundary (first ratio==1 KV source layer, 20 in production).
    std::uint32_t decoder_start_layer = 20;

    [[nodiscard]] std::uint32_t group_head_dim() const noexcept {
        return o_groups > 0U ? (num_attention_heads * head_dim) / o_groups : 0U;
    }

    [[nodiscard]] std::uint32_t heads_per_group() const noexcept {
        return o_groups > 0U ? num_attention_heads / o_groups : 0U;
    }

    [[nodiscard]] std::uint32_t ratio_for(std::uint32_t layer) const noexcept {
        return layer < compress_ratios.size() ? compress_ratios[layer] : 0U;
    }

    [[nodiscard]] bool uses_compressed_rope(std::uint32_t layer) const noexcept {
        return ratio_for(layer) > 0U;
    }
};

struct MoeConfig {
    std::uint32_t n_routed_experts    = 384;
    std::uint32_t n_shared_experts    = 1;
    std::uint32_t n_activated_experts = 6;
    std::uint32_t moe_intermediate    = 2304;
    float gate_temp                   = 1.0F;
    float route_scale                 = 1.5F;
    bool norm_topk_prob               = true;
};

struct EngramConfig {
    bool present                        = false;
    std::vector<std::uint32_t> layer_ids;
    std::vector<std::uint32_t> num_embeddings;
    std::uint32_t max_ngram_size        = 4;
    std::uint32_t vocab_size            = 0;
    std::uint32_t compressed_vocab_size = 0;
    std::uint32_t n_heads               = 8;
    std::uint32_t head_dim              = 256;
    TokenId pad_id                      = 2;

    [[nodiscard]] std::uint32_t num_hash_cols() const noexcept {
        return present && max_ngram_size > 1U ? (max_ngram_size - 1U) * n_heads : 0U;
    }

    [[nodiscard]] std::uint32_t history_tokens() const noexcept {
        return present && max_ngram_size > 1U ? (max_ngram_size - 1U) : 0U;
    }

    [[nodiscard]] std::optional<std::uint32_t> slot_for_layer(std::uint32_t layer) const noexcept {
        for (std::uint32_t i = 0U; i < layer_ids.size(); ++i) {
            if (layer_ids[i] == layer) return i;
        }
        return std::nullopt;
    }
};

struct TextConfig {
    std::uint32_t hidden_size             = 5120;
    std::uint32_t vocab_size              = 129280;
    std::uint32_t num_hidden_layers       = 40;
    std::uint32_t max_position_embeddings = 1048576;
    float norm_epsilon                    = 1e-20F;
    float swiglu_limit                    = 10.0F;
    TokenId image_token_id                = 129264;
    bool has_proposal_head                = false;
    bool has_bias_vl                      = false;

    MhcConfig mhc{};
    RopeConfig rope{};
    Csa2Config csa2{};
    MoeConfig moe{};
    EngramConfig engram{};
};

struct DsparkConfig {
    bool present                      = false;
    std::uint32_t num_layers          = 0;
    std::uint32_t block_size          = 5;
    TokenId noise_token_id            = 128799;
    std::vector<std::uint32_t> target_layer_ids;
    std::uint32_t markov_rank         = 256;
    std::uint32_t n_routed_experts    = 128;
    std::uint32_t n_activated_experts = 3;
};

struct VisionConfig {
    std::uint32_t num_hidden_layers   = 32;
    std::uint32_t hidden_size         = 1024;
    std::uint32_t num_attention_heads = 16;
    std::uint32_t intermediate_size   = 2816;
    std::uint32_t patch_size          = 14;
    std::uint32_t downsample_ratio    = 3;
    float rope_theta                  = 10000.0F;
    float norm_epsilon                = 1e-6F;
    std::uint32_t output_hidden       = 5120;

    [[nodiscard]] std::uint32_t head_dim() const noexcept {
        return num_attention_heads > 0U ? hidden_size / num_attention_heads : 0U;
    }
    [[nodiscard]] std::uint64_t patch_width() const noexcept {
        return 3ULL * patch_size * patch_size;
    }
    [[nodiscard]] std::uint64_t aligner_input_width() const noexcept {
        return static_cast<std::uint64_t>(downsample_ratio) * downsample_ratio * hidden_size;
    }
};

struct BakedEngramResources {
    std::vector<std::int32_t> compressed_token_map; // [vocab_size]
    std::vector<std::int64_t> multipliers;          // [num_engram_layers * max_ngram_size]
    std::vector<std::int64_t> primes;               // [num_engram_layers * num_hash_cols]
};

struct DeepSeekV41Config {
    TextConfig text{};
    DsparkConfig dspark{};
    std::optional<VisionConfig> vision;
    vision::ProcessorConfig vision_processor{};
    std::vector<TokenId> eos_token_ids;
};

[[nodiscard]] model::ArtifactMatcher deepseek_v41_artifact_matcher() noexcept;
[[nodiscard]] bool is_deepseek_v41_artifact(const artifact::Reader& reader) noexcept;
[[nodiscard]] DeepSeekV41Config parse_config(const artifact::Reader& reader);
[[nodiscard]] BakedEngramResources load_engram_resources(const artifact::Reader& reader,
                                                         const DeepSeekV41Config& cfg);

[[nodiscard]] std::vector<model::StageLayerRange>
plan_deepseek_v41_stage_layers(const DeepSeekV41Config& cfg, std::uint32_t pp_size);

void normalize_deepseek_v41_parallel_config(const std::string& artifact_path,
                                            model::ParallelConfig& parallel);

} // namespace ninfer::models::deepseek_v41
