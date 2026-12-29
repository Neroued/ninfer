#pragma once

#include "common/dflash/weights.h"
#include "common/proposal_head.h"
#include "common/eplb_host.h"
#include "common/parallel_weights.h"
#include "common/qwen/audio/encoder.h"
#include "common/qwen/vision/encoder.h"
#include "qwen3_5/config.h"
#include "qwen3_5/sharding.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/expert_cache.h"
#include "ninfer/core/memory_planner.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/moe/types.h"
#include "ninfer/text/tokenizer.h"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::models::qwen3_5 {

using common::ProjWeight;
using common::DenseMlpWeights;
using common::dflash::DFlashWeights;
using common::ProposalHeadView;

struct GdnLayerWeights {
    bool single_parent = true;
    bool ab_combined   = true;
    // 1-parent: proj0 = [q, k, v, z]; 2-parent: proj0 = [q, k], proj1 = [v, z]
    ProjWeight proj0;
    ProjWeight proj1;
    // ab_combined: a_proj = [a, b]; separate: a_proj = a, b_proj = b
    Tensor a_proj;
    Tensor b_proj;
    Tensor a_log;
    Tensor dt_bias;
    Tensor convolution; // [local_C_conv, 4] BF16
    Tensor norm;        // [Dv] BF16 (standard RMSNorm, unit_offset=false)
    ProjWeight output;
};

struct FullAttnLayerWeights {
    bool single_parent  = true;
    bool split_4_proj   = false; // True only when GqaHeadReplicated (Hkv < tp) or DCP > 1
    // 1-parent: proj0 = [q, k, g, v]; 2-parent: proj0 = [q, k], proj1 = [g, v]
    ProjWeight proj0;
    ProjWeight proj1;
    ProjWeight q_proj, k_proj, g_proj, v_proj; // Used only if split_4_proj
    Tensor query_norm; // [D] BF16 (unit_offset=true)
    Tensor key_norm;   // [D] BF16 (unit_offset=true)
    ProjWeight output;
};

struct MoeFfnWeights {
    Weight control;       // [E+1, H] BF16 (router[0..E-1] + shared_score[E])
    ProjWeight shared_gate_up;
    ProjWeight shared_down;
    common::EplbLayerBinding eplb;
    ExpertBankDeviceView device_experts{};
    // Populated only when offload_moe_experts == true
    std::optional<ops::CpuMoeExpertsView> host_experts;
    ExpertBankId offload_bank{};
    ops::ActivationPolicy gate_up_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy down_policy    = ops::ActivationPolicy::A16Only;
    ops::ExpertActivationCalibration calibration{};
};

struct TextLayerWeights {
    std::uint32_t global_layer_idx = 0;
    LayerKind kind                 = LayerKind::Gdn;
    Tensor input_norm;
    Tensor post_attention_norm;
    GdnLayerWeights gdn;
    FullAttnLayerWeights attn;
    DenseMlpWeights dense;
    MoeFfnWeights moe;
};

struct MtpWeights {
    bool loaded = false;
    Tensor embedding_norm;
    Tensor hidden_norm;
    ProjWeight input_projection;
    Tensor final_norm;
    Tensor input_norm;
    Tensor post_attention_norm;
    FullAttnLayerWeights attn;
    DenseMlpWeights dense;
    MoeFfnWeights moe;
};

struct EmbeddedResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
};

struct Qwen35Weights {
    common::ParallelWeightLoader device_loader;
    common::ParallelWeightLoader host_expert_loader;

    bool owns_embedding = false;
    bool owns_lm_head   = false;
    std::int32_t vocab_shard_begin = 0;
    std::int32_t vocab_shard_rows  = 0;

    Weight token_embedding{};
    Weight mtp_token_embedding{}; // Equals token_embedding when pp==1, or stage-(pp-1) alias under PP>1
    Tensor final_norm;
    ProjWeight output_head;

    std::uint32_t stage_layer_begin = 0;
    std::uint32_t stage_layer_end   = 0;
    std::vector<TextLayerWeights> layers; // Indexed by local layer [0 .. stage_layer_end - stage_layer_begin)

    std::optional<qwen::vision::VisionWeights> vision;
    std::optional<qwen::audio::WhisperAudioWeights> audio;
    MtpWeights mtp;
    DFlashWeights dflash;
    ProposalHeadView mtp_proposal;
    ProposalHeadView dflash_proposal;
    ProjWeight mtp_output_head;
    ProjWeight dflash_output_head;
    std::vector<std::array<ops::ActivationPolicy, 2>> dflash_context_policies;
    std::vector<DeviceBuffer> expert_scales;
    EmbeddedResources resources;
    std::shared_ptr<const text::Tokenizer> tokenizer;

    [[nodiscard]] std::uint32_t token_domain() const noexcept {
        return static_cast<std::uint32_t>(tokenizer->vocab_size());
    }

    [[nodiscard]] std::size_t device_weight_bytes() const noexcept {
        auto bytes = static_cast<std::size_t>(device_loader.stats().device_capacity_bytes) +
                     device_loader.aux_device_bytes();
        for (const auto& buffer : expert_scales) { bytes += buffer.size(); }
        return bytes;
    }
    [[nodiscard]] std::size_t host_weight_bytes() const noexcept {
        return static_cast<std::size_t>(host_expert_loader.stats().host_capacity_bytes);
    }
};

// Bank IDs, transfer views and placements belong to one local stage.
class StageExpertCache {
public:
    StageExpertCache(Qwen35Weights& weights, const DeviceContext& device,
                     StartupMemoryPlanner& planner, std::size_t capacity_bytes);

    [[nodiscard]] ExpertCache& cache() const noexcept { return *cache_; }

private:
    std::vector<ExpertBankSource> sources_;
    std::unique_ptr<ExpertCache> cache_;
};

[[nodiscard]] EmbeddedResources load_embedded_resources(const artifact::Reader& reader);

[[nodiscard]] Qwen35Weights load_weights(const artifact::Reader& reader, const Qwen35Config& cfg,
                                         const model::ExecutionTopology& topo, model::RankId rank,
                                         std::int32_t device_id, const ExecutionView& upload_exec,
                                         const Qwen35LoadOptions& opts = {});

} // namespace ninfer::models::qwen3_5
