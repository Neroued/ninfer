#pragma once

#include "common/dflash/weights.h"
#include "common/proposal_head.h"
#include "common/eplb_host.h"
#include "common/parallel_weights.h"
#include "common/qwen/vision/encoder.h"
#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/moe/types.h"
#include "ninfer/ops/residual/gated_residual.h"
#include "ninfer/ops/residual/ple.h"
#include "qwen4/config.h"
#include "qwen4/ple/parameters.h"
#include "qwen4/sharding.h"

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

namespace ninfer::models::qwen4 {

using common::DenseMlpWeights;
using common::ProjWeight;
using common::dflash::DFlashWeights;
using common::ProposalHeadView;

struct HcWeights {
    Tensor norm; // BF16 [4*H], unit-offset gain
    ops::HcMixWeights mix{};
    ops::ActivationPolicy policy = ops::ActivationPolicy::A16Only;
};

struct HcFinalWeights {
    Tensor norm; // BF16 [4*H], unit-offset gain
    ops::HcFinalMixWeights mix{};
    ops::ActivationPolicy policy = ops::ActivationPolicy::A16Only;
};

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
    Tensor convolution; // [4, local_C_conv] BF16
    Tensor norm;        // [Dv] BF16 (standard RMSNorm, unit_offset=false)
    ProjWeight output;
};

struct QsaLayerWeights {
    QsaProjPacking packing = QsaProjPacking::Fused6Way;
    // Fused6Way:  proj0 = [key, value, index_key, query, output_gate, index_query]
    // Split2And4: proj0 = [query, output_gate], proj1 = [key, value, index_query, index_key]
    // Individual: q_proj, g_proj, k_proj, v_proj, iq_proj, ik_proj
    ProjWeight proj0;
    ProjWeight proj1;
    ProjWeight q_proj, g_proj, k_proj, v_proj, iq_proj, ik_proj;
    // Optional fast sub-projection for mtp_history (K, V, IK only on Fused6Way; proj1 on Split2And4)
    ProjWeight history_kv_proj;

    Tensor query_norm;       // [D]  BF16 (unit-offset)
    Tensor key_norm;         // [D]  BF16 (unit-offset)
    Tensor index_query_norm; // [Di] BF16 (unit-offset)
    Tensor index_key_norm;   // [Di] BF16 (unit-offset)
    ProjWeight output;
};

struct MoeFfnWeights {
    Weight control; // [E+1, H] BF16 (router[0..E-1] + shared_score[E])
    ProjWeight shared_gate_up;
    ProjWeight shared_down;
    common::EplbLayerBinding eplb;
    ExpertBankDeviceView device_experts{};
    std::optional<ops::CpuMoeExpertsView> host_experts;
    ops::ExpertActivationCalibration calibration{};
    ops::ActivationPolicy gate_up_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy down_policy    = ops::ActivationPolicy::A16Only;
};

struct PleLayerWeights {
    bool loaded       = false;
    bool kv_fused     = false;
    std::uint32_t layer_idx = 0;
    // kv_fused: key_value = [4*H + H, H_ple]; separate: key [4*H, H_ple] & value [H, H_ple]
    ProjWeight key_value;
    ProjWeight key;
    ProjWeight value;
    Tensor norm_key;    // [4*H] BF16
    Tensor norm_query;  // [4*H] BF16
    Tensor norm_conv;   // [4*H] BF16
    Tensor convolution; // [4, 4*H] BF16

    // Populated only when Device PLE is active on this rank
    std::vector<ops::PleTableShard> device_shards;
    DeviceBuffer nf4_luts_dev; // Contiguous [local_shards, 16, 128] BF16 LUT storage
};

struct TextLayerWeights {
    std::uint32_t global_layer_idx = 0;
    MixerKind kind                 = MixerKind::Gdn;
    HcWeights attention_hc;
    GdnLayerWeights gdn;
    QsaLayerWeights qsa;
    HcWeights ffn_hc;
    DenseMlpWeights dense;
    MoeFfnWeights moe;
};

struct MtpWeights {
    bool loaded = false;
    ProjWeight output_head;
    ProposalHeadView proposal;
    Tensor pre_fc_embedding_norm; // [H] BF16
    Tensor pre_fc_hidden_norm;    // [4*H] BF16
    ProjWeight fc_embedding;      // [H, H]
    ProjWeight fc_hidden;         // [H, H] (applied to each of 4 streams [H, 4*M])
    HcWeights attention_hc;
    QsaLayerWeights qsa;
    HcWeights ffn_hc;
    DenseMlpWeights dense;
    MoeFfnWeights moe;
    HcFinalWeights final_hc;
};

struct EmbeddedResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    std::vector<std::byte> ple_hash_controls;
};

struct Qwen4Weights {
    common::ParallelWeightLoader device_loader;
    common::ParallelWeightLoader ple_device_loader;
    common::ParallelWeightLoader host_expert_loader;

    bool owns_embedding = false;
    bool owns_lm_head   = false;
    bool owns_ple_layer = false;
    std::int32_t vocab_shard_begin = 0;
    std::int32_t vocab_shard_rows  = 0;

    Weight token_embedding{};
    Weight draft_token_embedding{}; // Equals token_embedding when pp==1, else stage-(pp-1) copy
    HcFinalWeights final_hc;
    ProjWeight output_head;

    std::uint32_t stage_layer_begin = 0;
    std::uint32_t stage_layer_end   = 0;
    std::vector<TextLayerWeights> layers; // Local layers [0 .. stage_layer_end - stage_layer_begin)

    PleLayerWeights ple;
    std::optional<qwen::vision::VisionWeights> vision;
    MtpWeights mtp;
    DFlashWeights dflash;
    ProjWeight dflash_output_head;
    ProposalHeadView dflash_proposal;
    std::vector<std::array<ops::ActivationPolicy, 2>> dflash_context_policies;
    std::vector<DeviceBuffer> expert_scales;
    EmbeddedResources resources;

    [[nodiscard]] std::size_t device_weight_bytes() const noexcept {
        auto bytes = static_cast<std::size_t>(device_loader.stats().device_capacity_bytes) +
                     device_loader.aux_device_bytes() +
                     static_cast<std::size_t>(ple_device_loader.stats().device_capacity_bytes) +
                     ple_device_loader.aux_device_bytes() +
                     ple.nf4_luts_dev.size();
        for (const auto& buffer : expert_scales) bytes += buffer.size();
        return bytes;
    }
    [[nodiscard]] std::size_t host_weight_bytes() const noexcept {
        return static_cast<std::size_t>(host_expert_loader.stats().host_capacity_bytes);
    }
};

[[nodiscard]] EmbeddedResources load_embedded_resources(const artifact::Reader& reader);

[[nodiscard]] std::shared_ptr<const text::Tokenizer>
make_qwen4_tokenizer(const Qwen4Config& cfg, const EmbeddedResources& resources);

[[nodiscard]] Qwen4Weights
load_weights(const artifact::Reader& reader, const Qwen4Config& cfg,
             const model::ExecutionTopology& topo, model::RankId rank, std::int32_t device_id,
             const ExecutionView& upload_exec, const Qwen4LoadOptions& opts = {},
             const ple::LookupParameters* ple_params      = nullptr,
             const artifact::MaterializeOptions& mat_opts = {},
             const artifact::Reader* ngram_reader         = nullptr);

} // namespace ninfer::models::qwen4
