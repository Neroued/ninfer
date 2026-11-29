#pragma once

#include "models/common/work.h"
#include "models/inkling2/execution_shape.h"
#include "models/inkling2/vision/control.h"

namespace ninfer::models::inkling2 {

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
    context::TableRow main_table;
    context::TableRow dspark_table;
    std::uint32_t main_frontier = 0;
    std::optional<std::uint32_t> dspark_frontier;
    std::vector<TokenId> ids;
    std::optional<TokenId> control_last_token;
    ResolvedSamplingParameters sampling;
    std::uint32_t sampling_position = 0;
    bool constrained                = false;
    bool sample                     = false;
};

[[nodiscard]] BatchPlan plan_batch(std::span<const WorkRow>, const BatchExecutionPlan&,
                                   bool decode);

[[nodiscard]] std::shared_ptr<const speculative::DecodeGraphRoutes>
make_decode_routes(const ExecutionShape&, const BatchExecutionPlan&);

struct ForwardWork {
    ForwardKind kind  = ForwardKind::Prefill;
    SampleKind sample = SampleKind::None;
    bool allow_graph  = true;
    std::vector<WorkRow> rows;
    BatchPlan batch;
    std::optional<vision::Work> visual;
    std::shared_ptr<const SpeculativeExecutionGeometry> speculative;
};

struct SpeculativeWork {
    std::vector<WorkRow> rows;
    std::vector<std::uint32_t> draft_extents;
    BatchPlan batch;
    std::shared_ptr<const SpeculativeExecutionGeometry> speculative;
    bool allow_graph = true;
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

struct Work {
    ContextActions actions;
    std::variant<ForwardWork, SpeculativeWork, ContextWork, ScoreWork> operation;
};

struct ExecutionTypes {
    using Work   = inkling2::Work;
    using Result = inkling2::Result;
    using Commit = inkling2::Commit;
    [[nodiscard]] static ExecutionWork describe_work(const Work&);
};

struct WorkContract {
    ExecutionShape shape;
    std::shared_ptr<const BatchExecutionPlan> batches;
    std::uint32_t vocabulary = 0, public_tokens = 0, ranks = 1;
    std::uint32_t vision_max_features  = 0;
    std::uint32_t control_token_limit = 0;
    std::shared_ptr<const speculative::DecodeGraphRoutes> decode_routes;
    void validate(const Work&, runtime::FrameKind) const;
    void validate(const Work&, const Result&, const Commit&) const;
    void validate_commit(const Work&, std::span<const RowResult>, const Commit&) const;
    void validate(const Work&, const runtime::DecisionRequest&,
                  const runtime::DecisionInput&) const;
};

[[nodiscard]] std::span<const WorkRow> work_rows(const Work&);
[[nodiscard]] const BatchPlan& work_batch(const Work&);
void prepare_batch(Work&, const BatchExecutionPlan&);

} // namespace ninfer::models::inkling2
