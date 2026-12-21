#pragma once

#include "common/dflash/config.h"
#include "glm5next/vision/preprocessor_config.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/types.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::glm5next {

enum class MixerKind : std::uint8_t {
    Kda = 0, // linear_attention (Kimi Delta Attention)
    Mla = 1, // deepseek_sparse_attention (KPool Sparse MLA)
};

enum class FfnKind : std::uint8_t {
    Dense = 0,
    Moe   = 1,
};

using common::dflash::DFlashConfig;
using common::dflash::DraftLayerKind;

struct LayerConfig {
    MixerKind mixer             = MixerKind::Kda;
    FfnKind ffn                 = FfnKind::Dense;
    std::uint32_t mixer_state_idx = 0;          // Local KDA or MLA ordinal
    std::uint32_t moe_layer_idx   = UINT32_MAX; // Local MoE ordinal (UINT32_MAX if Dense)
};

struct MhcConfig {
    std::uint32_t streams             = 4;
    std::uint32_t sinkhorn_iterations = 20;
    float epsilon                     = 1.0e-6F;

    [[nodiscard]] std::uint64_t coefficient_width() const noexcept {
        return std::uint64_t{streams} * (std::uint64_t{streams} + 2ULL);
    }
};

struct KdaConfig {
    std::uint32_t heads        = 0;
    std::uint32_t head_dim     = 128;
    std::uint32_t conv_width   = 4;
    std::uint32_t gate_lowrank = 0;
    float gate_lower_bound     = -5.0F;

    [[nodiscard]] std::uint64_t width() const noexcept {
        return std::uint64_t{heads} * head_dim;
    }

    [[nodiscard]] std::uint64_t conv_channels() const noexcept { return 3ULL * width(); }
};

struct MlaConfig {
    std::uint32_t heads           = 0;
    std::uint32_t query_dim       = 256;
    std::uint32_t value_dim       = 256;
    std::uint32_t query_lowrank   = 1536;
    std::uint32_t latent_dim      = 512;
    std::uint32_t index_heads     = 32;
    std::uint32_t index_dim       = 128;
    std::uint32_t pool_size       = 4;
    std::uint32_t pool_budget     = 512; // index_topk / index_kpool
    bool share_mtp_selection      = false;

    [[nodiscard]] std::uint64_t query_width() const noexcept {
        return std::uint64_t{heads} * query_dim;
    }

    [[nodiscard]] std::uint64_t output_width() const noexcept {
        return std::uint64_t{heads} * value_dim;
    }

    [[nodiscard]] std::uint64_t index_query_width() const noexcept {
        return std::uint64_t{index_heads} * index_dim;
    }
};

struct MoeConfig {
    std::uint32_t experts         = 0;
    std::uint32_t top_k           = 0;
    std::uint32_t intermediate    = 0;
    std::uint32_t shared_experts  = 1;
    std::uint32_t groups          = 1;
    std::uint32_t selected_groups = 1;
    float routed_scaling_factor   = 1.0F;

    [[nodiscard]] std::uint64_t shared_intermediate() const noexcept {
        return std::uint64_t{shared_experts} * intermediate;
    }
};

struct TextConfig {
    std::uint32_t hidden_size             = 0;
    std::uint32_t vocab_size              = 0;
    std::uint32_t max_position_embeddings = 1048576;
    std::uint32_t dense_intermediate      = 0;
    float norm_epsilon                    = 1.0e-5F;
    float swiglu_limit                    = 7.0F;

    MhcConfig mhc{};
    KdaConfig kda{};
    MlaConfig mla{};
    MoeConfig moe{};

    std::vector<LayerConfig> layers;
    std::uint32_t kda_layers = 0;
    std::uint32_t mla_layers = 0;
    std::uint32_t moe_layers = 0;

    bool has_proposal_head = false; // Full-vocab proposal/head (!indexed)

    [[nodiscard]] std::uint32_t num_hidden_layers() const noexcept {
        return static_cast<std::uint32_t>(layers.size());
    }

    [[nodiscard]] std::uint64_t residual_width() const noexcept {
        return std::uint64_t{hidden_size} * mhc.streams;
    }
};

struct MtpConfig {
    bool present = false;
};

struct VisionConfig {
    std::uint32_t depth               = 0;
    std::uint32_t hidden              = 0;
    std::uint32_t heads               = 0;
    std::uint32_t intermediate        = 0;
    std::uint32_t channels            = 3;
    std::uint32_t patch_size          = 14;
    std::uint32_t temporal_patch_size = 2;
    std::uint32_t merge_size          = 2;
    std::uint32_t output_hidden       = 0;
    std::uint32_t merger_intermediate = 0;
    float norm_epsilon                = 1.0e-5F;
    float swiglu_limit                = 7.0F;

    [[nodiscard]] std::uint32_t head_dim() const noexcept { return heads ? (hidden / heads) : 0U; }
    [[nodiscard]] std::uint64_t patch_width() const;
    [[nodiscard]] std::uint64_t merge_width() const;
};

struct Glm5NextConfig {
    TextConfig text;
    MtpConfig mtp;
    DFlashConfig dflash;
    std::optional<VisionConfig> vision;
    vision::GlmProcessorConfig vision_processor;
    std::vector<TokenId> eos_token_ids;
};

[[nodiscard]] model::ArtifactMatcher glm5next_artifact_matcher() noexcept;
[[nodiscard]] bool is_glm5next_artifact(const artifact::Reader& reader) noexcept;
[[nodiscard]] Glm5NextConfig parse_config(const artifact::Reader& reader);

// Byte-weighted PP stage partitioner over text/layers/* plus a light output_head tie-breaker
// (matching qwen3_5/qwen4; excludes optional vision/MTP/DFlash2 weights so PP stays balanced).
[[nodiscard]] std::vector<model::StageLayerRange>
plan_glm5next_stage_layers(const artifact::Reader& reader, const Glm5NextConfig& cfg,
                           std::uint32_t pp_size);

void normalize_glm5next_parallel_config(const std::string& artifact_path,
                                        model::ParallelConfig& parallel);

} // namespace ninfer::models::glm5next
