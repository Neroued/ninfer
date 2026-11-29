#pragma once

#include "models/glm5next/definition.h"
#include "models/glm5next/parallel/plan.h"
#include "ninfer/ops/kpool_mla.h"
#include "ninfer/ops/context_kv_materialize.h"
#include "ninfer/ops/attention_geometry.h"
#include "ninfer/ops/mhc.h"
#include "ninfer/ops/moe.h"

#include <array>

namespace ninfer::models::glm5next::execution {

struct KdaProfile {
    ops::LinearProfile qkv, control, forget, gate, output;
    std::array<std::int32_t, 3> control_rows;
};

struct MlaProfile {
    std::array<ops::KpoolMlaPrepareProfile, 3> prepare;
    ops::ProjectionProfile query_index;
    ops::LinearProfile query, output;
    std::array<std::int32_t, 2> query_rows;
    ops::KpoolIndexerProfile indexer;
    ops::KpoolSparseMlaProfile attention;
};

struct DenseProfile {
    ops::SwiGLUProfile math;
};

struct MoeProfile {
    ops::SigmoidMoeProfile math;
    ExpertBankId bank;
    ops::ExpertSubsetKind subset = ops::ExpertSubsetKind::All;
};

// Preserve native contiguous parents while mapping MLA's semantic projection roles.
struct MlaProjectionInputs {
    std::vector<ops::WeightInput> weights;
    ops::KpoolMlaProjectionLayout rows;
};

[[nodiscard]] MlaProjectionInputs mla_projection_inputs(std::span<const BoundWeight>,
                                                        const MlaWeights&,
                                                        ops::KpoolMlaPrepareProjection);

struct BlockProfile {
    std::variant<KdaProfile, MlaProfile> mixer;
    std::variant<DenseProfile, MoeProfile> ffn;
};

struct TextProfile {
    ops::MhcGeometry mhc;
    ops::MhcPreParameters mhc_parameters;
    ops::LinearProfile head;
    std::vector<BlockProfile> layers;
    std::vector<int> feature_slots;
};

struct MtpProfile {
    ops::LinearProfile stem, head;
    MlaProfile attention;
    MoeProfile moe;
};

struct DraftBlockProfile {
    ops::LinearProfile kvq, gate_up, down;
};

struct DraftProfile {
    ops::LinearProfile feature_projection, head, selector;
    ops::AttentionHeadGeometry attention;
    ops::ContextKVMaterializeProfile context;
    std::vector<DraftBlockProfile> layers;
};

struct VisionBlockProfile {
    ops::LinearProfile qkv, output, gate_up, down;
};

struct VisionProfile {
    ops::LinearProfile patch, downsample, merger_projection, merger_gate_up, merger_down;
    std::vector<VisionBlockProfile> layers;
};

// Describes selected rank-local weights without retaining their addresses or source Reader.
struct ModelProfile {
    Config config;
    LoadOptions options;

    struct LocalGeometry {
        std::uint32_t rank        = 0; // replica-local TP/ADP rank [0, size)
        std::uint32_t size        = 1; // TP size
        IndexRange kda_heads, vocabulary, dense_intermediate, shared_intermediate;
        std::uint32_t global_rank = 0;
        std::uint32_t world_size  = 1;
        std::uint32_t tp_rank     = 0;
        std::uint32_t ep_rank     = 0;
        std::uint32_t ep_size     = 1;
        std::uint32_t dp_rank     = 0;
        std::uint32_t dp_size     = 1;
        std::uint32_t pp_rank     = 0;
        std::uint32_t pp_size     = 1;
        std::uint32_t adp_rank    = 0;
        std::uint32_t adp_size    = 1;
        std::uint32_t vocab_tp_rank = 0;
        std::uint32_t vocab_tp_size = 1;
        std::uint32_t mtp_ep_rank   = 0;
        std::uint32_t mtp_ep_size   = 1;
    } local;

    std::uint32_t public_tokens;
    std::uint32_t control_token_limit = 0;
    TextProfile text;
    std::optional<MtpProfile> mtp;
    std::optional<DraftProfile> draft;
    std::optional<VisionProfile> vision;
};

[[nodiscard]] std::shared_ptr<const ModelProfile>
describe_model(const ModelDefinition&, std::span<const BoundWeight>,
               std::span<const moe::ExpertDescription>, const RankPlan&);

} // namespace ninfer::models::glm5next::execution
