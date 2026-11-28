#pragma once

#include "models/common/graph/suite.h"
#include "models/inkling2/execution/text.h"
#include "models/inkling2/execution/dspark.h"
#include "models/inkling2/program/program.h"
#include "ninfer/ops/sampling.h"
#include "runtime/observability/gpu_timing.h"
#include "runtime/stage/stage_runtime.h"

#include <deque>
#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::inkling2::detail {
class GraphInputs;

enum class ComputePhase {
    Forward,
    AwaitForward,
    Decision,
    AwaitResult,
    Score,
    AwaitScore,
    PendingCommit,
    Retiring
};

struct PackedPrefill {
    execution::PackedPrefillUpdate update;
    std::vector<std::uint32_t> sampled_members;
};

struct ComputeFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    runtime::CommandSequence retirement;
    ComputePhase phase = ComputePhase::Forward;
    ComputeResult result;
    std::optional<runtime::DecisionRequest> requested;
    std::optional<runtime::DecisionInput> decision;
    std::optional<WorkRow> window;
    std::optional<PackedPrefill> packed;
    ops::RaggedSequenceView sequence_ragged;
    BatchPlan physical;
    std::optional<speculative::RoundRoute> graph_route;
    std::uint32_t control_row = 0, control_offset = 0, tokens = 0;
    std::uint32_t score_at = 0, score_count = 0;
    std::vector<float> logprobs;
    execution::BatchView batch;
    Tensor hidden;
    Tensor sampled_hidden;
    GpuExecutionObservation gpu;
    AttentionWorkCounters attention;
    bool sequence = false, timed_prefill = false, counts_pending = false;
    bool head_ready      = false;
    bool release_vision  = false;
    bool score_ready     = false;
    bool decision_primed = false;

    [[nodiscard]] std::span<const std::uint32_t> sampling_members() const noexcept {
        return packed ? packed->sampled_members : physical.members;
    }
};

struct ContextFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    bool submitted = false;
};

class RankProgramImpl;

struct FrameGuard {
    ComputeFrame*& slot_ref;
    ComputeFrame* prev_slot;
    std::deque<runtime::ExecutionEvent<ExecutionTypes>>*& events_ref;
    std::deque<runtime::ExecutionEvent<ExecutionTypes>>* prev_events;

    FrameGuard(ComputeFrame*& slot, ComputeFrame* next,
               std::deque<runtime::ExecutionEvent<ExecutionTypes>>*& ev,
               std::deque<runtime::ExecutionEvent<ExecutionTypes>>* next_ev) noexcept
        : slot_ref(slot), prev_slot(slot), events_ref(ev), prev_events(ev) {
        slot_ref   = next;
        events_ref = next_ev;
    }

    ~FrameGuard() noexcept {
        slot_ref   = prev_slot;
        events_ref = prev_events;
    }
};

class Inkling2StageKernel {
public:
    using SlotState    = std::unique_ptr<ComputeFrame>;
    using ContextState = std::unique_ptr<ContextFrame>;

    explicit Inkling2StageKernel(RankProgramImpl& owner) noexcept : owner_(owner) {}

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
    void prepare_commit(const SlotState&, const Commit&) const;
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
    RankProgramImpl(const execution::Parameters&, std::unique_ptr<Resources>, DeviceContext&);
    ~RankProgramImpl();

    void validate_work(const Work&, runtime::FrameKind) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    [[nodiscard]] bool can_commit(runtime::ExecutionTicket) const noexcept;
    void prepare_commit(runtime::ExecutionTicket, Commit&) const;
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, Commit&&);
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    [[nodiscard]] bool can_discard(runtime::ExecutionTicket) const;
    [[nodiscard]] std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void drain();

    // StageKernel hooks:
    void validate_work_impl(const Work&, runtime::FrameKind) const;
    [[nodiscard]] std::unique_ptr<ComputeFrame>
    begin_compute_frame(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] runtime::stage::ForwardStepOutcome advance_compute_frame();
    void validate_decision_frame(const ComputeFrame&, const runtime::DecisionInput&) const;
    [[nodiscard]] Result collect_frame_result();
    void prepare_commit_frame(const ComputeFrame&, const Commit&) const;
    void begin_commit_frame(runtime::CommandSequence, Commit&&);
    void begin_discard_frame(runtime::CommandSequence);
    [[nodiscard]] RankExecutionObservation finish_retire_frame();
    [[nodiscard]] std::unique_ptr<ContextFrame>
    begin_context_frame(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] std::pair<Result, RankExecutionObservation> finish_context_frame(ContextFrame&);
    void drain_device_impl();
    void forward();
    void forward_packed_prefill(const ForwardWork&);
    [[nodiscard]] std::optional<models::vision::EmbeddingView>
    prepare_vision(const std::optional<vision::Work>&, std::uint32_t begin, std::uint32_t tokens);
    void collect_vision_timing();
    void retire_vision(runtime::ResidencyId) noexcept;
    GraphPreparationSample prepare_graphs(GraphPreparationMode);
    void release_graphs();

    void execute_target(const execution::BatchView&, bool head);
    void begin_target(const execution::BatchView&, bool capture);
    [[nodiscard]] Tensor target_hidden(const execution::BatchView&);
    void target_forward(const execution::BatchView&, Tensor hidden,
                        const execution::FullAttentionSubmit& = {});
    [[nodiscard]] execution::TextRun text_run(const execution::BatchView&, execution::StateUpdate);
    void main_forward(const execution::BatchView&, execution::StateUpdate, Tensor hidden,
                      const execution::FullAttentionSubmit&        = {},
                      std::optional<models::vision::EmbeddingView> = {});
    void project_head(Tensor hidden);

    [[nodiscard]] execution::StateUpdate target_update(const execution::BatchView&);
    [[nodiscard]] Tensor target_aux(const execution::BatchView&, bool prefill);
    [[nodiscard]] execution::DSparkExecution dspark_execution();
    [[nodiscard]] execution::DSparkProposal proposal(const execution::BatchView&, int steps);
    [[nodiscard]] execution::DSparkRaggedContext
    prepare_dspark_ragged(const ops::RaggedSequenceView&);
    void prepare_speculative(const SpeculativeWork&);
    void prepare_verify(const execution::BatchView&, int steps);
    void execute_proposal(const execution::BatchView&, int steps, ops::ContextBucket,
                          bool readback);
    void readback_proposal(int rows, int steps, bool ids);
    void accept_dspark(int rows, int width, int steps);
    void commit_speculative(const Commit&);
    void execute_speculative_commit(const execution::BatchView&, bool count_tokens,
                                    const SectionRecorder& record_counts = {});

    void copy_result(std::int32_t rows, int width, SampleKind kind = SampleKind::NextToken);
    [[nodiscard]] MemorySpan host_output(const TensorRegion&);
    void finish_forward();
    void await_result();
    void request_decision();
    void decide();
    void sample(std::int32_t rows, SampleKind);
    void score();
    void result();
    void control_counts();

    void prepare_inputs(std::span<const WorkRow>, const BatchPlan&, std::uint32_t tokens,
                        std::span<const std::uint32_t> drafts = {}, int steps = 0);
    void prepare_packed_inputs(const ForwardWork&);
    [[nodiscard]] ops::RaggedSequenceView upload_ragged(const RaggedLayout&, std::int32_t segments);
    void set_sampling_config(const WorkRow&, std::int32_t slot);
    void upload_sampling();
    [[nodiscard]] execution::BatchView decode_batch(std::int32_t tokens, std::int32_t rows,
                                                    std::uint32_t visible);
    void select_frame(PhysicalBatchShape);
    [[nodiscard]] Tensor row(const TensorRegion&, std::int32_t rows);
    [[nodiscard]] MemorySpan host_region(const LayoutRegion&);
    [[nodiscard]] Tensor host(const TensorRegion&);
    void upload_region(const LayoutRegion&, std::size_t bytes);

    [[nodiscard]] WorkContract contract() const;
    [[nodiscard]] RankExecutionObservation observation() const;
    [[nodiscard]] RankMemoryUsage memory() const;
    [[nodiscard]] RankMemoryBudget budget() const;
    void reset_peaks();

    const execution::Parameters& parameters;
    DeviceContext& device;
    CudaExecutionView cuda;
    std::unique_ptr<Resources> owner;
    Resources& resources;
    const ExecutionShape shape;
    FrameLayout frame;
    std::unique_ptr<GraphInputs> graph_inputs;
    std::unique_ptr<models::DecodeGraphSuite> graphs;
    GraphMemorySummary graph_memory;
    ComputeFrame* compute                                           = nullptr;
    std::deque<runtime::ExecutionEvent<ExecutionTypes>>* active_events = nullptr;
    ComputeFrame* live_compute                                      = nullptr;
    std::vector<std::optional<runtime::ExecutionMember>> bindings;
    runtime::ExecutionGpuTimer timer;
    std::optional<CudaEventTimer> prefill_timer;
    CudaCompletionEvent compute_done, context_done, drafts_done;
    std::size_t lifetime_peak = 0;
    bool drained              = false;
    std::unique_ptr<runtime::stage::StageProgramRuntime<ExecutionTypes, Inkling2StageKernel>>
        runtime_;
};

} // namespace ninfer::models::inkling2::detail
