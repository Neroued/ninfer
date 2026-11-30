#pragma once

#include "models/common/work.h"
#include "models/glm5next/execution_shape.h"
#include "models/glm5next/vision/control.h"

namespace ninfer::models::glm5next {

using models::BatchPlan;
using models::Commit;
using models::CommitRow;
using models::ComputeResult;
using models::ContextActions;
using models::ContextResult;
using models::ForwardKind;
using models::local_actions;
using models::Result;
using models::RowResult;
using models::SampleKind;
using models::ScoreResult;
using models::StateBindings;

struct WorkRow {
    runtime::ExecutionMember member;
    std::uint32_t attention_rank = 0;
    StateBindings states;
    context::TableRow main_table, mtp_table;
    std::uint32_t main_frontier = 0, mtp_frontier = 0;
    std::vector<TokenId> ids;
    std::optional<TokenId> control_last_token;
    ResolvedSamplingParameters sampling;
    std::uint32_t sampling_position = 0;
    bool constrained                = false;
    bool sample                     = false;
};

[[nodiscard]] BatchPlan plan_batch(std::span<const WorkRow>, const BatchExecutionPlan&,
                                   bool decode, std::uint32_t bucket_rows = 0);

[[nodiscard]] std::shared_ptr<const speculative::DecodeGraphRoutes>
make_decode_routes(const ExecutionShape&, const BatchExecutionPlan&);

struct ForwardWork {
    ForwardKind kind  = ForwardKind::Prefill;
    SampleKind sample = SampleKind::None;
    std::vector<WorkRow> rows;
    std::optional<vision::Work> visual;
    BatchPlan batch;
    std::shared_ptr<const SpeculativeExecutionGeometry> speculative;
    bool allow_graph                = true;
    std::uint32_t domain_max_tokens = 0;
    std::uint32_t mtp_rounds        = 0;
    std::uint32_t mtp_max_tokens    = 0;
    std::uint32_t vocab_slot_cols   = 0;
    std::uint8_t vocab_mode         = 0;
};

struct SpeculativeWork {
    std::vector<WorkRow> rows;
    std::vector<std::uint32_t> draft_extents;
    BatchPlan batch;
    std::shared_ptr<const SpeculativeExecutionGeometry> speculative;
    bool allow_graph                = true;
    std::uint32_t domain_max_tokens = 0;
    std::uint32_t mtp_rounds        = 0;
    std::uint32_t mtp_max_tokens    = 0;
    std::uint32_t vocab_slot_cols   = 0;
    std::uint8_t vocab_mode         = 0;
};

struct ResidencyBinding {
    runtime::ExecutionMember member;
    TokenCounts counts;
};

struct ContextWork {
    std::vector<ResidencyBinding> bindings;
    std::vector<runtime::ResidencyId> releases;
};

struct ScoreWork {
    WorkRow row;
    std::vector<TokenId> targets;
    std::uint32_t first_target_column = 0;
    BatchPlan batch;
};

struct ZeroSourceWork {
    bool auto_retire                = true;
    BatchPlan batch;
    std::uint32_t domain_max_tokens = 0;
    std::uint32_t rounds            = 1;
    std::uint32_t mtp_rounds        = 0;
    std::uint32_t mtp_max_tokens    = 0;
    std::uint32_t vocab_slot_cols   = 0;
    std::uint8_t vocab_mode         = 0;
};

struct Work {
    ContextActions actions;
    std::variant<ForwardWork, SpeculativeWork, ContextWork, ScoreWork, ZeroSourceWork> operation;
};

struct ExecutionTypes {
    using Work   = glm5next::Work;
    using Result = glm5next::Result;
    using Commit = glm5next::Commit;
    [[nodiscard]] static ExecutionWork describe_work(const Work&);
};

struct WorkContract {
    ExecutionShape shape;
    std::shared_ptr<const BatchExecutionPlan> batches;
    std::uint32_t vocabulary, public_tokens, ranks;
    std::uint32_t vision_max_features = 0;
    std::uint32_t control_token_limit = 0;
    std::shared_ptr<const speculative::DecodeGraphRoutes> decode_routes;
    [[nodiscard]] runtime::WorkPayloadCapacity payload_capacity(std::uint32_t rank_count) const;
    void validate(const Work&, runtime::FrameKind) const;
    void validate(const Work&, const Result&, const Commit&) const;
    void validate_commit(const Work&, std::span<const RowResult>, const Commit&) const;
    void validate(const Work&, const runtime::DecisionRequest&,
                  const runtime::DecisionInput&) const;
};

[[nodiscard]] std::span<const WorkRow> work_rows(const Work&);
[[nodiscard]] const BatchPlan& work_batch(const Work&);
void prepare_batch(Work&, const BatchExecutionPlan&);

} // namespace ninfer::models::glm5next
