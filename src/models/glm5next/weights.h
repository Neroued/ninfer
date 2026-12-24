#pragma once

#include "common/dflash/weights.h"
#include "common/eplb_host.h"
#include "common/parallel_weights.h"
#include "common/proposal_head.h"
#include "glm5next/config.h"
#include "glm5next/sharding.h"
#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/attention/kpool_mla.h"
#include "ninfer/ops/moe/types.h"
#include "ninfer/ops/residual/mhc.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::text {
class Tokenizer;
} // namespace ninfer::text

namespace ninfer::models::glm5next {

using common::DenseMlpWeights;
using common::ProjWeight;
using common::ProposalHeadView;
using common::dflash::DFlashWeights;

struct MhcLayerWeights {
    ops::MhcPreWeights pre{}; // projection, base, scale, gamma (input_norm / post_attention_norm)
};

struct KdaLayerWeights {
    bool control_fused = false;
    std::array<KdaControlSlot, 3> control_order{
        KdaControlSlot::Beta, KdaControlSlot::ForgetA, KdaControlSlot::GateA};

    ProjWeight qkv;      // [3 * local_W, H]
    ProjWeight control;  // [local_heads + 2*R, H] when control_fused
    ProjWeight beta;     // [local_heads, H]       when !control_fused
    ProjWeight forget_a; // [R, H]                 when !control_fused
    ProjWeight gate_a;   // [R, H]                 when !control_fused
    ProjWeight forget_b; // [local_W, R]
    ProjWeight gate_b;   // [local_W, R]

    Tensor convolution; // [3 * local_W, conv_width] BF16 or FP32
    Tensor a_log;       // [local_heads] FP32
    Tensor dt_bias;     // [head_dim, local_heads] FP32
    Tensor norm;        // [head_dim] BF16 or FP32
    ProjWeight output;  // [H, local_W]
};

enum class MlaPrepareMode : std::uint8_t {
    Full            = 0, // latent, index_key, pool_gate, query_a, index_weight
    QueryAndHistory = 1, // latent, index_key, pool_gate, query_a (MTP index_share reuse)
    History         = 2, // latent, index_key, pool_gate (MTP history materialization)
};

struct MlaPrepareOutputSlice {
    MlaPrepareSlot slot     = MlaPrepareSlot::Latent;
    std::uint64_t row_offset = 0; // Offset inside this sub-projection's output rows
    std::uint64_t rows       = 0;
    bool used                = true; // false only if scale-tile alignment forced including a neighbor
};

struct MlaPrepareSubProj {
    ProjWeight proj;
    std::vector<MlaPrepareOutputSlice> slices;
};

struct MlaPrepareWeights {
    std::vector<MlaPrepareSubProj> projs; // 1..5 zero-copy linear_split projections
};

struct MlaLayerWeights {
    std::array<MlaPrepareWeights, 3> prepare; // Indexed by MlaPrepareMode

    bool query_index_fused  = false;
    bool query_before_index = true;
    ProjWeight query_index; // Populated when query_index_fused
    ProjWeight query_b;     // Always bound (row-sliced when fused) for MTP index_share reuse
    ProjWeight index_query; // Bound standalone or row-sliced when fused

    ops::KpoolMlaFactors factors{}; // Flattened 2D [local_Hq * Dq/Dv, Dc]
    Tensor query_norm;              // [Rq]
    Tensor latent_norm;             // [Dc]
    Tensor index_norm;              // [Di]
    Tensor index_bias;              // [Di]
    Tensor pool_ape;                // [Di, pool_size]
    ProjWeight output;              // [H, local_Hq * Dv]
};

struct MoeFfnWeights {
    Weight router{};                                 // [E, H] BF16
    Tensor correction_bias;                          // [E] FP32
    DenseMlpWeights shared;                          // gate_up [2*local_Is, H], down [H, local_Is]
    common::EplbLayerBinding eplb;
    ExpertBankDeviceView device_experts{};           // [local_E, ...]
    ops::ExpertActivationCalibration calibration{};  // Logical expert activation scales
    ops::ActivationPolicy gate_up_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy down_policy    = ops::ActivationPolicy::A16Only;
    bool has_calibrated_gate_up          = false;    // Feeds MoeTopologySpec::calibrated_gate_up
};

struct TextLayerWeights {
    std::uint32_t global_layer_idx = 0;
    MixerKind mixer_kind           = MixerKind::Kda;
    FfnKind ffn_kind               = FfnKind::Dense;
    MhcLayerWeights attention_hc;
    MhcLayerWeights mlp_hc;
    KdaLayerWeights kda;
    MlaLayerWeights mla;
    DenseMlpWeights dense;
    MoeFfnWeights moe;
};

struct MtpWeights {
    bool loaded = false;
    ProjWeight output_head;
    ProposalHeadView proposal; // indexed == false
    Tensor pre_fc_embedding_norm;
    Tensor pre_fc_hidden_norm;
    ProjWeight fc; // [H, 2*H]
    Tensor input_norm;
    Tensor post_attention_norm;
    Tensor final_norm;
    MlaLayerWeights mla;
    MoeFfnWeights moe;
};

struct Glm5NextVisionLayerWeights {
    Tensor input_norm;
    Tensor post_attention_norm;
    ProjWeight qkv;
    Tensor qkv_bias;
    Tensor query_norm;
    Tensor key_norm;
    ProjWeight output;
    Tensor output_bias;
    DenseMlpWeights mlp;
    Tensor gate_up_bias;
    Tensor down_bias;
};

struct Glm5NextVisionWeights {
    ProjWeight patch_embedding;
    Tensor patch_embedding_bias;
    Tensor post_norm;
    std::vector<Glm5NextVisionLayerWeights> layers;
    ProjWeight downsample;
    Tensor downsample_bias;
    ProjWeight merger_projection;
    Tensor merger_norm_weight;
    Tensor merger_norm_bias;
    DenseMlpWeights merger;
};

struct EmbeddedResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    std::string preprocessor_config_json;
};

struct Glm5NextWeights {
    common::ParallelWeightLoader device_loader;

    bool owns_embedding            = false;
    bool owns_lm_head              = false;
    std::int32_t vocab_shard_begin = 0;
    std::int32_t vocab_shard_rows  = 0;

    Weight token_embedding{};
    Weight draft_token_embedding{}; // Equals token_embedding on PP==1, else Last Stage copy
    Tensor final_norm;
    ProjWeight output_head;

    std::uint32_t stage_layer_begin = 0;
    std::uint32_t stage_layer_end   = 0;
    std::vector<TextLayerWeights> layers; // Local layers [0 .. stage_layer_end - stage_layer_begin)

    std::optional<Glm5NextVisionWeights> vision;
    MtpWeights mtp;
    DFlashWeights dflash;
    ProjWeight dflash_output_head;
    ProposalHeadView dflash_proposal;
    std::vector<std::array<ops::ActivationPolicy, 2>> dflash_context_policies;
    std::vector<DeviceBuffer> expert_scales;
    EmbeddedResources resources;

    [[nodiscard]] std::size_t device_weight_bytes() const noexcept {
        auto bytes = static_cast<std::size_t>(device_loader.stats().device_capacity_bytes) +
                     device_loader.aux_device_bytes();
        for (const auto& buffer : expert_scales) { bytes += buffer.size(); }
        return bytes;
    }
};

[[nodiscard]] EmbeddedResources load_embedded_resources(const artifact::Reader& reader);

[[nodiscard]] std::shared_ptr<const text::Tokenizer>
make_glm5next_tokenizer(const EmbeddedResources& resources);

[[nodiscard]] Glm5NextWeights
load_weights(const artifact::Reader& reader, const Glm5NextConfig& cfg,
             const model::ExecutionTopology& topo, model::RankId rank, std::int32_t device_id,
             const ExecutionView& upload_exec, const Glm5NextLoadOptions& opts = {},
             const artifact::MaterializeOptions& mat_opts = {});

} // namespace ninfer::models::glm5next
