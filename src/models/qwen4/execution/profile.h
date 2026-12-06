#pragma once

#include "models/qwen4/config.h"
#include "models/common/weights.h"
#include "models/qwen4/ple/parameters.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/attention_geometry.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/gated_residual.h"
#include "models/common/moe/weights.h"

#include <memory>
#include <variant>

namespace ninfer::models::qwen4 {
class ModelDefinition;
struct RankPlan;

namespace execution {
struct GdnProfile {
    ops::ProjectionProfile input, control;
    std::array<std::int32_t, 2> input_rows;
    ops::LinearProfile output;
};

struct SplitQsaProjectionProfile {
    ops::LinearProfile query_gate, kv_index;
    std::array<std::int32_t, 2> query_gate_rows;
    std::array<std::int32_t, 4> kv_index_rows;
};

struct QsaProfile {
    std::variant<SplitQsaProjectionProfile, ops::LinearProfile> input;
    std::array<std::int32_t, 6> output_rows;
    ops::LinearProfile output;
};

struct DenseFfnProfile {
    ops::LinearProfile gate_up, down;
};

struct MoeProfile {
    ops::MoeProfile math;
    ExpertBankId bank;
    ops::ExpertActivationCalibration activation_calibration;
    ops::ExpertSubsetKind subset = ops::ExpertSubsetKind::All;
};

struct BlockProfile {
    ops::HcMixProfile attention_hc, ffn_hc;
    std::variant<GdnProfile, QsaProfile> mixer;
    std::variant<DenseFfnProfile, MoeProfile> ffn;
};

struct TextProfile {
    std::vector<BlockProfile> layers;
    std::vector<int> feature_slots;
    ops::HcFinalMixProfile final_hc;
    std::optional<ops::LinearProfile> ple;
    ops::LinearProfile head;
};

struct MtpHistoryProfile {
    ops::HcFinalMixProfile mix;
    ops::LinearProfile input;
    std::array<std::int32_t, 3> output_rows;
};

struct MtpProfile {
    ops::LinearProfile fc_embedding, fc_hidden, head;
    BlockProfile layer;
    ops::HcFinalMixProfile final_hc;
    MtpHistoryProfile history;
};

struct DraftLayerProfile {
    ops::LinearProfile query_key_value, output, gate_up, down;
    ops::LinearProfile attention_conv, mlp_conv;
};

struct DraftProfile {
    ops::LinearProfile feature_projection, head, selector;
    ops::AttentionHeadGeometry attention;
    ops::ContextKVMaterializeProfile context;
    std::vector<DraftLayerProfile> layers;
};

// Immutable, address-free descriptions of the selected actual representations.
struct BankLayout {
    WeightBankLayout gate_up, down;
};

struct ModelProfile {
    Config config;
    std::optional<ple::Placement> ple_placement;

    struct LocalGeometry {
        GdnConfig gdn;
        QsaConfig qsa;
        std::uint32_t vocabulary_begin = 0, vocabulary = 0;
        std::uint32_t rank = 0, size = 1;
    } local;

    LoadOptions options;
    std::uint32_t public_tokens;
    std::uint32_t control_token_limit = 0;
    TextProfile text;
    std::optional<MtpProfile> mtp;
    std::optional<DraftProfile> draft;
    std::optional<qwen::VisionProfile> vision;
    std::vector<BankLayout> banks;
};

[[nodiscard]] std::shared_ptr<const ModelProfile> describe_model(const ModelDefinition&);
[[nodiscard]] std::shared_ptr<const ModelProfile>
describe_model(const ModelDefinition&, std::span<const BoundWeight>,
               std::span<const moe::ExpertDescription>, const RankPlan&);
[[nodiscard]] std::size_t qsa_projection_workspace_bytes(const QsaProfile&, std::int32_t first,
                                                         std::int32_t last);
} // namespace execution
} // namespace ninfer::models::qwen4
