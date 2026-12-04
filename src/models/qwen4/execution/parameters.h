#pragma once

#include "models/qwen4/execution/profile.h"
#include "models/qwen4/model.h"
#include "models/common/moe/execution.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/ple.h"

namespace ninfer::models::qwen4::execution {
using LinearParameters = ops::SingleProjectionWeight;

struct HcParameters {
    Tensor norm;
    ops::HcMixWeights mix;
};

struct FinalHcParameters {
    Tensor norm;
    ops::HcFinalMixWeights mix;
};

struct GdnParameters {
    ops::ProjectionWeights input, control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
};

struct SplitQsaProjection {
    LinearParameters query_gate, kv_index;
};

struct QsaParameters {
    std::variant<SplitQsaProjection, LinearParameters> input;
    ops::QsaPrepareParameters prepare;
    LinearParameters output;
};

struct QsaHistoryParameters {
    LinearParameters input;
    ops::QsaKvPrepareParameters prepare;
};

struct MtpHistoryParameters {
    ops::HcFinalMixWeights mix;
    QsaHistoryParameters attention;
};

struct BlockParameters {
    HcParameters attention_hc, ffn_hc;
    std::variant<GdnParameters, QsaParameters> mixer;
    std::variant<ops::SwiGLUWeights, moe::Parameters> ffn;
};

struct PleParameters {
    LinearParameters projection;
    ops::PleGateParameters gate;
    Tensor convolution;
};

struct TextParameters {
    Weight embedding;
    LinearParameters head;
    FinalHcParameters final_hc;
    std::vector<BlockParameters> layers;
    std::optional<PleParameters> ple;
};

struct MtpParameters {
    Weight embedding;
    LinearParameters head, fc_embedding, fc_hidden;
    Tensor embedding_norm, hidden_norm;
    BlockParameters layer;
    FinalHcParameters final_hc;
    MtpHistoryParameters history;
};

struct DynamicConvParameters {
    Tensor base;
    LinearParameters projection;
};

struct DraftLayerParameters {
    Tensor input_norm, post_attention_norm, query_norm, key_norm;
    LinearParameters query_key_value, output, gate_up, down;
    Weight context_key, context_value;
    DynamicConvParameters attention_conv, mlp_conv;
};

struct DraftParameters {
    Weight embedding;
    LinearParameters feature_projection, head, selector;
    Tensor context_norm, final_norm;
    Weight predecessor_codebook, successor_codebook;
    std::vector<DraftLayerParameters> layers;
};

class Parameters {
public:
    explicit Parameters(const ModelShard&, std::shared_ptr<const ModelProfile>);
    Parameters(const Parameters&)            = delete;
    Parameters& operator=(const Parameters&) = delete;
    const ModelShard& model;
    const std::shared_ptr<const ModelProfile> profile;
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<DraftParameters> draft;
    std::optional<qwen::VisionParameters> vision;
};
} // namespace ninfer::models::qwen4::execution
