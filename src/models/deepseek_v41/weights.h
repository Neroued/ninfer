#pragma once

#include "common/eplb_host.h"
#include "common/parallel_weights.h"
#include "common/proposal_head.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/sharding.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/weight.h"
#include "ninfer/core/weight_bank.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/moe/types.h"
#include "ninfer/ops/residual/mhc.h"
#include "ninfer/text/tokenizer.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::deepseek_v41 {

using common::DenseMlpWeights;
using common::ProjWeight;

struct MhcBlockWeights {
    ops::MhcPreWeights pre{};
};

struct CompressorWeights {
    bool present         = false;
    bool fused           = false;
    bool wkv_before_gate = true;
    ProjWeight wkv_wgate{}; // [2*D, H] when ratio==2 && fused
    ProjWeight wkv{};       // [D, H] when !fused or ratio==1
    ProjWeight wgate{};     // [D, H] when ratio==2 && !fused
    Tensor norm{};          // BF16 [D]
    ProjWeight indexer_wk{}; // [Di, D]
    Tensor indexer_k_norm{}; // BF16 [Di]
};

struct IndexerQueryWeights {
    bool present = false;
    ProjWeight wq_b{};         // [Hi * Di, Qr] (replicated across dcp/tp)
    ProjWeight weights_proj{}; // [Hi, H] (replicated across dcp/tp)
};

struct EngramLayerWeights {
    bool present = false;
    std::uint32_t engram_slot = 0;
    ProjWeight wkv{};        // [(hc+1)*H, cols*256]
    Tensor qk_weight{};      // FP32 [H, hc]
    Tensor device_embed{};   // Optional Device U8 [264, local_rows] when Device placement
};

struct MoeFfnWeights {
    Weight gate{};              // BF16 [E, H]
    Tensor gate_bias{};         // FP32 [E]
    Tensor gate_bias_vl{};      // Optional FP32 [E]
    DenseMlpWeights shared{};   // gate_up [2*I_loc, H], down [H, I_loc]
    bool split_gate_up_experts = false;
    ExpertBankDeviceView device_experts{};
    ops::ExpertActivationCalibration calibration{};
    ops::ActivationPolicy expert_gate_up_policy = ops::ActivationPolicy::A16Only;
    ops::ActivationPolicy expert_down_policy    = ops::ActivationPolicy::A16Only;
    common::EplbLayerBinding eplb{};
    bool host_offloaded = false;
    ops::CpuMoeExpertsView host_experts{};
};

struct MainLayerWeights {
    bool loaded         = false;
    bool kv_bridge_only = false;

    MhcBlockWeights attn_mhc{};
    MhcBlockWeights ffn_mhc{};

    bool wq_a_wkv_fused  = false;
    bool wq_a_before_wkv = true;
    ProjWeight wq_a_wkv{}; // [Qr + D, H] when fused
    ProjWeight wq_a{};     // [Qr, H] when !fused
    ProjWeight wkv{};      // [D, H] when !fused
    Tensor q_norm{};       // BF16 [Qr]
    Tensor kv_norm{};      // BF16 [D]
    ProjWeight wq_b{};     // [Hq_loc * D, Qr]
    Tensor attn_sink{};    // FP32 [Hq_loc] (local TP slice of replicated attn_sink)
    Tensor attn_sink_dcp{}; // FP32 [Hq_loc * dcp] (dcp_group head slice for DCP > 1 Q/O exchange)
    ProjWeight wo_a{};     // Raw 3D [G_loc, Or, Kg]
    ProjWeight wo_b{};     // [H, G_loc * Or]

    CompressorWeights compressor{};
    IndexerQueryWeights indexer{};
    EngramLayerWeights engram{};
    MoeFfnWeights moe{};
};

struct DsparkLayerWeights {
    bool loaded         = false;
    bool light_swa_only = false;

    MhcBlockWeights attn_mhc{};
    ProjWeight wkv{}; // [D, H] (never fused with wq_a)
    Tensor kv_norm{}; // BF16 [D]

    // Present only when !light_swa_only:
    ProjWeight wq_a{};  // [Qr, H]
    Tensor q_norm{};    // BF16 [Qr]
    ProjWeight wq_b{};  // [Hq_loc * D, Qr]
    Tensor attn_sink{}; // FP32 [Hq_loc]
    ProjWeight wo_a{};  // Raw 3D [G_loc, Or, Kg]
    ProjWeight wo_b{};  // [H, G_loc * Or]

    MhcBlockWeights ffn_mhc{};
    MoeFfnWeights moe{};
};

struct DsparkWeights {
    bool loaded         = false;
    bool light_swa_only = false;
    ProjWeight main_proj{}; // [H, H * num_targets]
    Tensor main_norm{};     // BF16 [H]
    std::vector<DsparkLayerWeights> layers;

    // Present only when !light_swa_only:
    Tensor final_norm{};       // BF16 [H] (mtp.last.norm)
    Weight markov_embed{};     // BF16 [V, rank] (full-replicated across VTP)
    Weight markov_head{};      // BF16 [V_local, rank] (VTP row-sharded)
    Tensor confidence_proj{};  // Optional BF16 [H + rank]
    ProjWeight dspark_head{};  // Bound output head (dedicated proposal/head or shared text/output_head)
};

struct VisionBlockWeights {
    Tensor norm1{};
    Tensor norm2{};
    ProjWeight wqkv{};
    Tensor wqkv_bias{};
    ProjWeight wo{};
    Tensor wo_bias{};
    ProjWeight mlp_w1{};
    ProjWeight mlp_w2{};
};

struct DeepSeekVisionWeights {
    ProjWeight patch_embed{};
    Tensor patch_embed_bias{};
    Tensor norm{};
    std::vector<VisionBlockWeights> blocks;
    ProjWeight aligner_w1{};
    Tensor aligner_w1_bias{};
    ProjWeight aligner_w2{};
    Tensor aligner_w2_bias{};
};

struct EmbeddedTextResources {
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
};

struct DeepSeekV41Weights {
    common::ParallelWeightLoader device_loader;
    common::ParallelWeightLoader host_expert_loader;
    EmbeddedTextResources resources{};

    bool owns_embedding   = false;
    bool owns_output_head = false;
    std::int32_t vocab_shard_begin = 0;
    std::int32_t vocab_shard_rows  = 0;

    Weight token_embedding{};
    Tensor final_norm{};
    ProjWeight output_head{};
    common::ProposalHeadView proposal_head{};

    // Stage-0 replicated vision separator embeddings (30 KiB total).
    Tensor vision_image_start{};
    Tensor vision_image_newline{};
    Tensor vision_image_end{};

    std::vector<MainLayerWeights> layers;
    DsparkWeights dspark{};
    std::optional<DeepSeekVisionWeights> vision;

    // Precomputed YaRN inv_freq FP32 [rope_head_dim / 2] for L2..39 compressed RoPE.
    DeviceBuffer compress_rope_inv_freq_buf;
    Tensor compress_rope_inv_freq{};

    // Deterministic per-layer power-of-two static scale for Fp8Static Indexer K (derived from
    // each KV source layer's indexer/k_norm weight so |k_rot / s_L| <= 448 mathematically).
    std::vector<float> layer_index_k_static_scale;

    [[nodiscard]] float index_k_static_scale(std::uint32_t layer_idx) const noexcept {
        return layer_idx < layer_index_k_static_scale.size()
                   ? layer_index_k_static_scale[layer_idx]
                   : 1.0F;
    }

    // Device-resident Engram table shards (ordered by engram_layer_ids) when Device placement.
    std::vector<Tensor> device_engram_tables;

    std::size_t device_weight_bytes = 0;
    std::size_t host_weight_bytes   = 0;
};

[[nodiscard]] std::vector<float> compute_yarn_inv_freq(const DeepSeekV41Config& cfg);

[[nodiscard]] std::shared_ptr<const text::Tokenizer>
make_deepseek_v41_tokenizer(const EmbeddedTextResources& resources);

[[nodiscard]] std::unique_ptr<DeepSeekV41Weights>
load_weights(const artifact::Reader& reader, const DeepSeekV41Config& cfg,
             const model::ExecutionTopology& topo, model::RankId rank, std::int32_t device_id,
             const DeepSeekV41LoadOptions& opts = {}, common::EplbLoadPlan* eplb = nullptr,
             const ExecutionView* upload_exec = nullptr);

} // namespace ninfer::models::deepseek_v41
