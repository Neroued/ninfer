#pragma once

#include "models/common/token_input.h"
#include "models/common/speculative/controller.h"

#include "models/common/context/contract.h"
#include "models/common/context/directory/state.h"
#include "models/common/context/directory/history.h"
#include "models/common/qwen/frontend/prepared_prompt.h"
#include "models/common/qwen/vision/control.h"
#include "runtime/contract/resources.h"
#include "runtime/executor/contract.h"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <variant>
#include <vector>

namespace ninfer::models::qwen {
struct VisionExecutionInput;
}

namespace ninfer::models::qwen3_5 {

struct ExecutionRow {
    runtime::ExecutionMember member;
    context::StateId source_state;
    context::StateId destination_state;
    context::StateSelectors state_offsets;
    context::TableRow main_table;
    std::optional<context::TableRow> backend_table;
    std::uint32_t main_frontier    = 0;
    std::uint32_t backend_frontier = 0;
    std::int32_t rope_delta        = 0;
    std::array<std::int32_t, 3> tail_rope_position{};
};

struct SamplingInput {
    ResolvedSamplingParameters parameters;
    bool constrained = false;
    bool sample      = false;
};

struct InputWindow {
    std::vector<TokenId> tokens;
    // Axis-major positions for the exact input window.
    std::vector<std::int32_t> rope_positions;
    std::optional<qwen::VisionWork> visual;
    std::uint32_t prompt_begin = 0;
};

enum class ForwardPurpose : std::uint8_t { Prefill, Replay, Control };
enum class SamplePurpose : std::uint8_t { None, FirstToken, NextToken };

struct ForwardWork {
    ForwardPurpose purpose = ForwardPurpose::Prefill;
    std::vector<ExecutionRow> rows;
    std::vector<InputWindow> inputs;
    std::vector<TokenId> control_last_tokens;
    SamplePurpose sample = SamplePurpose::None;
    std::vector<SamplingInput> sampling;
    PhysicalBatchShape shape;
};

struct DecodeRow {
    ExecutionRow binding;
    TokenId anchor = 0;
    SamplingInput sampling;
};

struct SplitProposalNarrowingInput {
    struct Row {
        speculative::RoundMember member;
        std::uint32_t frontier;
        speculative::SequenceSpeculativeState state;
    };

    speculative::SpeculativeCostModel cost;
    std::vector<Row> rows;
    std::uint32_t max_context;
};

struct DecodeWork {
    DecodeWork(speculative::DecodeRoundPlan, ExecutionPath);
    std::shared_ptr<const speculative::DecodeRoundPlan> plan;
    std::shared_ptr<const SpeculativeExecutionGeometry> geometry;
    std::vector<DecodeRow> rows;
    std::optional<SplitProposalNarrowingInput> narrowing;
};

// DFlash target features occupy a residency's persistent plane until this range is appended.
struct NormalizeWork {
    std::vector<ExecutionRow> rows;
    PhysicalBatchShape shape;
};

struct ResidencyBinding {
    runtime::ExecutionMember member;
    ResolvedSamplingParameters sampling;
    TokenCounts counts;
};

struct ContextWork {
    std::vector<ResidencyBinding> bindings;
    std::vector<runtime::ResidencyId> releases;
    bool branch_tables = false;
    std::uint64_t release_vision = 0;
};

struct ScoreWork {
    ExecutionRow row;
    InputWindow input;
    std::vector<TokenId> targets;
    std::uint32_t first_column = 0;
    PhysicalBatchShape shape;
};

struct BranchRow {
    context::StateId state;
    context::StateSelectors offsets;
    context::TableRow table;
    std::uint32_t frontier = 0;
    std::vector<TokenId> tokens;
    std::vector<TokenId> candidates;
    std::vector<std::int32_t> rope_positions;
    std::int32_t rope_delta = 0;
};

struct BranchWork {
    std::vector<BranchRow> rows;
    bool prefill = false;
    std::optional<qwen::VisionWork> visual;
};

struct Work {
    context::ContextActions context;
    std::variant<ForwardWork, DecodeWork, NormalizeWork, ContextWork, ScoreWork, BranchWork>
        operation;
};

struct GeneratedResult {
    std::vector<TokenId> tokens;
    std::vector<std::uint32_t> counts;
    std::vector<std::uint32_t> dead_positions;
    std::uint32_t row_stride = 1;
    std::vector<float> draft_confidences, target_top1_probabilities;
    std::uint32_t draft_stride = 0;
    std::optional<speculative::NarrowedTargetPlan> executed;
};

struct ForwardResult {
    std::vector<std::uint32_t> processed_tokens;
    std::optional<GeneratedResult> generated;
};

struct ContextResult {
    std::vector<runtime::ContextTransferObservation> transfers;
};

struct NormalizeResult {};

struct ScoreResult {
    std::uint32_t processed_tokens = 0;
    std::vector<float> logprobs;
};

struct BranchResult {
    std::vector<std::vector<float>> logits;
};

struct Result {
    std::variant<ForwardResult, GeneratedResult, NormalizeResult, ContextResult, ScoreResult,
                 BranchResult>
        output;
};

struct CommitRow {
    std::uint32_t accepted_tokens = 0;
    bool terminal                 = false;
    bool discarded                = false;
};

struct Commit {
    std::vector<CommitRow> rows;
    context::ContextActions context;
};

// Freezes physical geometry while preserving the logical member order.
void plan_work_batch(Work&, const BatchExecutionPlan&);

struct ExecutionTypes {
    [[nodiscard]] static ExecutionWork describe_work(const qwen3_5::Work&);
    using Work   = qwen3_5::Work;
    using Result = qwen3_5::Result;
    using Commit = qwen3_5::Commit;
};

} // namespace ninfer::models::qwen3_5
