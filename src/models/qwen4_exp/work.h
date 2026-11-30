#pragma once

#include "models/common/qwen/vision/control.h"
#include "models/common/work.h"
#include "models/qwen4_exp/execution_shape.h"

#include <array>

namespace ninfer::models::qwen {
struct VisionExecutionInput;
}

namespace ninfer::models::qwen4_exp {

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
    StateBindings states;
    context::TableRow main_table, mtp_table;
    std::uint32_t main_frontier = 0;
    std::uint32_t mtp_frontier  = 0;
    std::int32_t rope_delta     = 0;
    std::array<TokenId, 2> ple_raw_tail{};
    std::vector<TokenId> ids;
    std::optional<TokenId> control_last_token;
    // Axis-major [3,T], where T is ids.size().
    std::vector<std::int32_t> rope_positions;
    std::array<std::int32_t, 3> previous_rope{};
    ResolvedSamplingParameters sampling;
    std::uint32_t sampling_position = 0;
    bool constrained                = false;
    bool sample                     = false;
};

struct PlePrefetch {
    runtime::ExecutionMember member;
    std::uint32_t frontier = 0;
    std::array<TokenId, 2> raw_tail{};
    std::vector<TokenId> ids;
};

struct ForwardWork {
    ForwardKind kind  = ForwardKind::Prefill;
    SampleKind sample = SampleKind::None;
    std::vector<WorkRow> rows;
    std::optional<PlePrefetch> prefetch;
    std::optional<qwen::VisionWork> visual;
    PhysicalBatchShape shape;
    std::shared_ptr<const SpeculativeExecutionGeometry> speculative;
    bool allow_graph                = true;
    std::uint32_t domain_max_tokens = 0;
    std::uint32_t mtp_rounds        = 0;
    std::uint32_t mtp_max_tokens    = 0;
    std::uint32_t vocab_slot_cols   = 0;
    std::uint8_t vocab_mode         = 0;
};

struct MtpWork {
    std::vector<WorkRow> rows;
    std::vector<std::uint32_t> draft_extents;
    PhysicalBatchShape shape;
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
    ResolvedSamplingParameters sampling;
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
    PhysicalBatchShape shape;
};

struct ZeroSourceWork {
    bool auto_retire                = true;
    PhysicalBatchShape shape{};
    std::uint32_t domain_max_tokens = 0;
    std::uint32_t rounds            = 1;
    std::uint32_t mtp_rounds        = 0;
    std::uint32_t mtp_max_tokens    = 0;
    std::uint32_t vocab_slot_cols   = 0;
    std::uint8_t vocab_mode         = 0;
};

struct Work {
    ContextActions actions;
    std::variant<ForwardWork, MtpWork, ContextWork, ScoreWork, ZeroSourceWork> operation;
};

struct ExecutionTypes {
    [[nodiscard]] static ExecutionWork describe_work(const qwen4_exp::Work&);
    using Work   = qwen4_exp::Work;
    using Result = qwen4_exp::Result;
    using Commit = qwen4_exp::Commit;
};

// Value-level execution requirements shared by the coordinator and rank. Residency ownership,
// physical ranges and current device stages are checked by RankProgram.
struct WorkContract {
    ExecutionShape shape;
    std::uint32_t vocabulary, public_tokens;
    bool mtp, vision;
    std::uint32_t control_token_limit = 0;
    std::shared_ptr<const BatchExecutionPlan> batches;

    std::shared_ptr<const speculative::DecodeGraphRoutes> decode_routes;
    [[nodiscard]] runtime::WorkPayloadCapacity payload_capacity(std::uint32_t rank_count) const;
    void validate(const Work&, runtime::FrameKind) const;
    void validate(const Work&, const Result&, const Commit&) const;
    void validate_commit(const Work&, std::span<const RowResult>, const Commit&) const;
    void validate(const Work&, const runtime::DecisionRequest&,
                  const runtime::DecisionInput&) const;
};

[[nodiscard]] std::span<const WorkRow> work_rows(const Work&);
[[nodiscard]] const PhysicalBatchShape& work_shape(const Work&);
void plan_work_batch(Work&, const BatchExecutionPlan&);
void validate_decision_rows(const runtime::DecisionInput&, std::uint32_t stage,
                            std::uint32_t vocabulary, std::span<const std::uint32_t> positions);

} // namespace ninfer::models::qwen4_exp
