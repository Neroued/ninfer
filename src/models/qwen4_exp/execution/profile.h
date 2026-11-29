#pragma once

#include "models/qwen4_exp/config.h"
#include "models/common/weights.h"
#include "models/qwen4_exp/ple/parameters.h"
#include "ninfer/ops/moe.h"
#include "ninfer/ops/gated_residual.h"
#include "models/common/moe/weights.h"

#include <memory>
#include <variant>

namespace ninfer::models::qwen4_exp {
class ModelDefinition;
struct RankPlan;

namespace execution {
struct GdnProfile {
    ops::ProjectionProfile input, control;
    std::array<std::int32_t, 2> input_rows;
    ops::LinearProfile output;
};

struct MainQsaProjectionProfile {
    ops::LinearProfile query_gate, kv_index;
    std::array<std::int32_t, 2> query_gate_rows;
    std::array<std::int32_t, 4> kv_index_rows;
};

struct QsaProfile {
    std::variant<MainQsaProjectionProfile, ops::LinearProfile> input;
    std::array<std::int32_t, 6> output_rows;
    ops::LinearProfile output;
};

struct MoeProfile {
    ops::MoeProfile math;
    ExpertBankId bank;
    ops::ExpertActivationCalibration activation_calibration;
    ops::ExpertSubsetKind subset = ops::ExpertSubsetKind::All;
};

struct BlockProfile {
    ops::HcBf16MixProfile attention_hc, moe_hc;
    std::variant<GdnProfile, QsaProfile> mixer;
    MoeProfile moe;
};

struct TextProfile {
    std::vector<BlockProfile> layers;
    std::optional<ops::HcBf16FinalMixProfile> final_hc;
    std::optional<ops::LinearProfile> ple, head;
};

struct MtpHistoryProfile {
    ops::HcBf16FinalMixProfile mix;
    ops::LinearProfile input;
    std::array<std::int32_t, 3> output_rows;
};

struct MtpProfile {
    ops::LinearProfile fc_embedding, fc_hidden, head;
    BlockProfile layer;
    ops::HcBf16FinalMixProfile final_hc;
    MtpHistoryProfile history;
};

// Immutable, address-free descriptions of the selected actual representations.
struct BankLayout {
    WeightBankLayout gate_up, down;
};

struct ModelProfile {
    Config config;
    ple::Placement ple_placement = ple::Placement::Disk;

    struct LocalGeometry {
        GdnConfig gdn;
        QsaConfig qsa;
        std::uint32_t vocabulary_begin = 0, vocabulary = 0;
        std::uint32_t rank = 0, size = 1; // global rank, TP size
        std::uint32_t world_size      = 1;
        std::uint32_t tp_rank         = 0;
        std::uint32_t ep_rank = 0, ep_size = 1;
        std::uint32_t dp_rank = 0, dp_size = 1;
        std::uint32_t pp_rank = 0, pp_size = 1;
        std::uint32_t vocab_tp_rank = 0, vocab_tp_size = 1;
        std::uint32_t mtp_ep_rank = 0, mtp_ep_size = 1;
        std::uint32_t layer_begin = 0, layer_end = 0;
        std::uint32_t gdn_layer_begin = 0, gdn_layers = 0;
        std::uint32_t qsa_layer_begin = 0, qsa_layers = 0;
        bool owns_embedding = true;
        bool owns_ple       = true;
        bool owns_head      = true;
        bool owns_mtp       = false;
        bool owns_vision    = false;
        bool ple_sharded    = false;
    } local;

    LoadOptions options;
    std::uint32_t public_tokens;
    std::uint32_t control_token_limit = 0;
    TextProfile text;
    std::optional<MtpProfile> mtp;
    std::optional<qwen::VisionProfile> vision;
    std::vector<BankLayout> banks;
};

[[nodiscard]] std::shared_ptr<const ModelProfile> describe_model(const ModelDefinition&);
[[nodiscard]] std::shared_ptr<const ModelProfile>
describe_model(const ModelDefinition&, std::span<const BoundWeight>,
               std::span<const std::optional<moe::ExpertDescription>>, const RankPlan&);
[[nodiscard]] std::size_t qsa_projection_workspace_bytes(const QsaProfile&, std::int32_t first,
                                                         std::int32_t last);
} // namespace execution
} // namespace ninfer::models::qwen4_exp
