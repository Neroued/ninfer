#pragma once

#include "runtime/observability/gpu_timing.h"
#include "runtime/stage/stage_runtime.h"

#include "ninfer/ops/kv_cache_append.h"

#include "models/common/context/transfer.h"
#include "models/common/graph/suite.h"
#include "models/common/qwen/vision/vision.h"
#include "models/qwen3_5/program/program.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/draft.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/program/resources.h"
#include "models/qwen3_5/program/planning/startup.h"

#include <array>
#include <chrono>
#include <deque>
#include <memory>
#include <optional>

namespace ninfer::models::qwen3_5::execution {
class TextRun;
}

namespace ninfer::models::qwen3_5::detail {

struct Residency {
    runtime::ResidencyId id;
    runtime::SequenceId sequence;
    bool installed = false;
    bool penalties = false;
};

enum class ComputeStage : std::uint8_t {
    Inputs,
    Proposal,
    Forward,
    History,
    AwaitDecision,
    Readback,
    AwaitCommit,
    Commit,
    Retiring,
};

struct PackedPrefill {
    ops::RaggedSequenceView ragged, mtp_ragged, dflash_local_ragged;
    std::int32_t sampled_count = 0;
};

void validate_prefill_work(const ForwardWork&, std::uint32_t prefill_chunk);
void validate_prefill_commit(const ForwardWork&, std::span<const CommitRow>);

struct ComputeOperation {
    runtime::ExecutionRequest<ExecutionTypes> request;
    runtime::CommandSequence last_command;
    std::vector<ExecutionRow> rows;
    std::vector<SamplingInput> sampling;
    std::uint32_t width          = 0;
    std::uint32_t batch          = 0;
    std::uint32_t forward_row    = 0;
    std::uint32_t forward_offset = 0;
    std::uint32_t score_cursor   = 0;
    std::uint32_t score_count    = 0;
    ComputeStage stage           = ComputeStage::Inputs;
    std::uint32_t decision_stage = 0;
    bool read_drafts_for_masks   = false;
    bool decision_requested      = false;
    bool decision_supplied       = false;
    bool result_published        = false;
    bool cancelled               = false;
    bool row_finished            = false;
    bool graph_started           = false;
    bool projected               = false;
    bool retire_immediate        = false;
    std::vector<std::uint32_t> dead_positions;
    PhysicalBatchShape shape;
    std::optional<runtime::DecisionInput> decision;
    std::optional<Commit> commit;
    std::optional<Result> result;
    std::vector<float> scores;
    GpuExecutionObservation gpu;
    AttentionWorkCounters attention;
    std::optional<Tensor> input_embeddings;
    std::optional<PackedPrefill> packed_prefill;
    std::unique_ptr<execution::TextRun> text;
    TargetGraphBody* graph_target = nullptr;
    std::optional<speculative::NarrowedTargetPlan> narrowed;

    [[nodiscard]] bool verifies_drafts() const noexcept {
        return width > 1 && std::holds_alternative<DecodeWork>(request.work.operation);
    }

    [[nodiscard]] const speculative::RoundRoute& decode_route() const {
        return narrowed ? narrowed->target_route : proposal_route();
    }

    [[nodiscard]] const speculative::RoundRoute& proposal_route() const {
        return std::get<DecodeWork>(request.work.operation).plan->route();
    }

    ComputeOperation(runtime::ExecutionRequest<ExecutionTypes>&&);
    ~ComputeOperation();
};

struct ContextOperation {
    runtime::ExecutionRequest<ExecutionTypes> request;
    runtime::CommandSequence last_command;
};

struct ProposalBuckets {
    std::array<ops::ContextBucket, kMtpDecodeMaximumDrafts> values{};
    std::size_t count = 0;

    [[nodiscard]] std::span<const ops::ContextBucket> span() const {
        return std::span(values).first(count);
    }
};

class RankProgramImpl;

struct EventsGuard {
    std::deque<runtime::ExecutionEvent<ExecutionTypes>>*& ref;
    std::deque<runtime::ExecutionEvent<ExecutionTypes>>* prev;

    EventsGuard(std::deque<runtime::ExecutionEvent<ExecutionTypes>>*& slot,
                std::deque<runtime::ExecutionEvent<ExecutionTypes>>* next) noexcept
        : ref(slot), prev(slot) {
        ref = next;
    }

    ~EventsGuard() noexcept { ref = prev; }
};

class Qwen35StageKernel {
public:
    using SlotState    = std::unique_ptr<ComputeOperation>;
    using ContextState = std::unique_ptr<ContextOperation>;

    explicit Qwen35StageKernel(RankProgramImpl& owner) noexcept : owner_(owner) {}

    void validate_work(const Work&, runtime::FrameKind) const;
    [[nodiscard]] bool is_auto_retire(const Work&) const noexcept { return false; }
    [[nodiscard]] SlotState begin_compute(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] runtime::stage::ForwardStepOutcome
    advance_forward(SlotState&, std::deque<runtime::ExecutionEvent<ExecutionTypes>>& out);
    void validate_decision(const SlotState&, const runtime::DecisionInput&) const;
    void supply_decision(SlotState&, runtime::CommandSequence, runtime::DecisionInput&&,
                         std::deque<runtime::ExecutionEvent<ExecutionTypes>>& out);
    [[nodiscard]] bool result_ready(const SlotState&) const;
    [[nodiscard]] Result collect_result(SlotState&);
    void prepare_commit(const SlotState&, Commit&) const;
    void begin_commit(SlotState&, runtime::CommandSequence, Commit&&);
    [[nodiscard]] bool can_discard(const SlotState&, runtime::stage::FlightPhase) const;
    void begin_discard(SlotState&, runtime::CommandSequence);
    [[nodiscard]] bool retire_ready(const SlotState&) const;
    [[nodiscard]] RankExecutionObservation finish_retire(SlotState&);
    [[nodiscard]] ContextState begin_context(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] bool context_ready(const ContextState&) const;
    [[nodiscard]] std::pair<Result, RankExecutionObservation> finish_context(ContextState&);
    void drain_device();
    [[nodiscard]] RankMemoryUsage observe_resources() const;
    void reset_measurement_peaks() noexcept;

private:
    RankProgramImpl& owner_;
};

class RankProgramImpl {
public:
    RankProgramImpl(const execution::Parameters&, const SequencePlanImpl&, DeviceContext&,
                    const StartupObserver&);
    ~RankProgramImpl();

    void validate_work(const Work&, runtime::FrameKind) const;
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    [[nodiscard]] bool can_commit(runtime::ExecutionTicket) const noexcept;
    void prepare_commit(runtime::ExecutionTicket, Commit&) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, Commit&&);
    [[nodiscard]] bool can_discard(runtime::ExecutionTicket) const;
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    [[nodiscard]] std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void drain();

    // StageKernel hooks:
    void validate_work_impl(const Work&, runtime::FrameKind) const;
    void validate_decision_op(const ComputeOperation&, const runtime::DecisionInput&) const;
    void prepare_commit_op(const ComputeOperation&, Commit&) const;
    [[nodiscard]] std::unique_ptr<ComputeOperation>
    begin_compute_op(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] runtime::stage::ForwardStepOutcome advance_compute_op(ComputeOperation&);
    [[nodiscard]] Result collect_compute_result(ComputeOperation&);
    void begin_commit_op(ComputeOperation&, runtime::CommandSequence, Commit&&);
    void begin_discard_op(ComputeOperation&, runtime::CommandSequence);
    [[nodiscard]] RankExecutionObservation finish_retire_op(ComputeOperation&);
    [[nodiscard]] std::unique_ptr<ContextOperation>
    begin_context_op(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] std::pair<Result, RankExecutionObservation> finish_context_op(ContextOperation&);
    void drain_device_impl();
    [[nodiscard]] RankMemoryUsage observe_resources() const;
    [[nodiscard]] RankExecutionObservation retirement_observation() const noexcept;
    void reset_measurement_peaks() noexcept;

    void validate_row(const ExecutionRow&) const;
    std::uint64_t next_validation_mark() const;
    void install_residencies(const ContextWork&);
    void initialize_inputs(ComputeOperation&);
    void initialize_decode(ComputeOperation&, const DecodeWork&);
    void initialize_forward(ComputeOperation&, const ForwardWork&);
    void initialize_packed_prefill(ComputeOperation&, const ForwardWork&);
    void initialize_score(ComputeOperation&, const ScoreWork&);
    void upload_input(std::uint32_t width, std::uint32_t batch);
    void upload_positions(std::uint32_t width, std::uint32_t batch);
    void upload_ingress();
    void begin_target(ComputeOperation&);
    void begin_packed_target(ComputeOperation&);
    void finish_packed_prefill(ComputeOperation&);
    bool advance_target(ComputeOperation&);
    void begin_draft(ComputeOperation&);
    void narrow_target(ComputeOperation&);
    void prepare_target_ingress(const ComputeOperation&, std::span<const std::uint32_t>);
    Tensor draft_tokens(const speculative::RoundRoute&) const;
    void readback_drafts(const speculative::RoundRoute&);
    void prepare_verification(const speculative::RoundRoute& target,
                              const speculative::RoundRoute& proposal);
    void prepare_mtp_draft(ComputeOperation&);
    [[nodiscard]] ProposalBuckets proposal_buckets(const speculative::RoundRoute&) const;
    [[nodiscard]] ops::ContextBucket target_bucket() const;
    void gather_mtp_conditioning(std::uint32_t batch);
    void bind_mtp_draft_step(std::uint32_t batch, std::uint32_t step,
                             const execution::CausalAttentionSubmit&);
    void run_mtp_draft_step(std::uint32_t batch, std::uint32_t step, ops::ContextBucket,
                            const execution::CausalAttentionSubmit& = {});
    void bind_dflash_draft(const speculative::RoundRoute&, const execution::DraftReadoutSubmit&);
    void run_dflash_draft(const speculative::RoundRoute&, std::span<const ops::ContextBucket>,
                          const execution::DraftReadoutSubmit& = {});
    void project_decode(std::uint32_t batch, std::uint32_t width);
    void decide_decode(const speculative::RoundRoute& target,
                       const speculative::RoundRoute& proposal);
    void readback_result(std::uint32_t batch, const speculative::RoundRoute* route = nullptr);
    GraphPreparationSample initialize_graphs(GraphPreparationMode = GraphPreparationMode::Complete);
    void release_graphs();
    void append_draft_history(ComputeOperation&);
    void append_draft_history(std::uint32_t batch, ops::KVCacheAppendPrefixExecutionEnvelope);
    void commit_draft_history(ComputeOperation&);
    void align_mtp_history(ComputeOperation&);
    void align_packed_mtp_history(const ComputeOperation&);
    void rebuild_mtp_history(std::uint32_t batch, std::uint32_t width);
    void execute_decode_commit(std::uint32_t batch, std::uint32_t width, bool repair, bool counts,
                               const SectionRecorder& repair_section = {},
                               const SectionRecorder& counts_section = {});
    void request_decision(ComputeOperation&);
    void launch_decision(ComputeOperation&);
    void launch_commit(ComputeOperation&);
    void launch_score(ComputeOperation&);
    [[nodiscard]] Result build_result(ComputeOperation&);
    [[nodiscard]] RankExecutionObservation finalize_retire(ComputeOperation&);
    [[nodiscard]] ComputeOperation& require_compute(runtime::ExecutionTicket);
    [[nodiscard]] const ComputeOperation& require_compute(runtime::ExecutionTicket) const;
    [[nodiscard]] ops::SamplingConfig sampling_config(const ExecutionRow&, const SamplingInput&,
                                                      std::size_t compact_row) const;

    const execution::Parameters& parameters;
    DeviceContext& device;
    const std::uint32_t capacity;
    const std::uint32_t max_concurrency;
    const std::shared_ptr<const BatchExecutionPlan> batch_execution;
    const std::shared_ptr<const speculative::DecodeGraphRoutes> decode_routes;
    const std::uint32_t prefill_chunk;
    const std::uint32_t draft_window;
    const SpeculativeBackend backend;
    const ProposalHead proposal_head;
    const bool use_cuda_graph;
    const KvCacheStorage kv_storage;
    const WorkspaceSpec workspace_plan;
    Resources resources;
    std::unique_ptr<context::ContextStorage> storage;
    std::unique_ptr<context::ContextMigration> compute_actions;
    std::unique_ptr<context::ContextMigration> context_actions;
    PinnedHostBuffer context_counts;
    std::vector<Residency> residencies;
    mutable std::vector<std::uint64_t> validation_marks;
    mutable std::uint64_t validation_generation = 0;
    std::size_t workspace_peak                  = 0;
    ComputeOperation* compute                   = nullptr;
    std::deque<runtime::ExecutionEvent<ExecutionTypes>>* active_events = nullptr;
    CudaCompletionEvent result_ready;
    CudaCompletionEvent drafts_ready;
    CudaCompletionEvent compute_retired;
    CudaCompletionEvent context_ready;
    CudaEventTimer prefill_timer;
    runtime::ExecutionGpuTimer gpu_timer;
    std::unique_ptr<models::DecodeGraphSuite> graphs;
    std::optional<GraphMemorySummary> graph_memory;
    std::size_t workspace_lifetime_peak = 0;
    std::unique_ptr<runtime::stage::StageProgramRuntime<ExecutionTypes, Qwen35StageKernel>>
        runtime_;
};

} // namespace ninfer::models::qwen3_5::detail
