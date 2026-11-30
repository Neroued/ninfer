#pragma once
#include "models/common/graph/suite.h"
#include "models/common/vocabulary.h"
#include "models/glm5next/execution/mtp.h"
#include "models/glm5next/execution/dflash.h"
#include "models/glm5next/execution/text.h"
#include "models/glm5next/program/program.h"
#include "ninfer/ops/sampling.h"
#include "runtime/observability/gpu_timing.h"
#include "runtime/stage/stage_runtime.h"

#include <deque>

namespace ninfer::models::glm5next::detail {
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
    ops::RaggedSequenceView mtp_ragged, dflash_ragged;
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
    BatchPlan physical;
    std::optional<speculative::RoundRoute> graph_route;
    std::vector<std::uint32_t> draft_visible;
    std::uint32_t control_row = 0, control_offset = 0, tokens = 0;
    std::uint32_t score_at = 0, score_count = 0;
    std::uint32_t domain_max_tokens  = 0;
    std::uint32_t mtp_rounds         = 0;
    std::uint32_t mtp_max_tokens     = 0;
    std::uint32_t vocab_slot_cols    = 0;
    std::uint8_t vocab_mode          = 0;
    std::vector<float> logprobs;
    execution::BatchView batch;
    Tensor hidden;
    Tensor sampled_hidden;
    Tensor slow_full_logits;
    GpuExecutionObservation gpu;
    AttentionWorkCounters attention;
    bool sequence = false, timed_prefill = false, counts_pending = false;
    bool head_ready     = false;
    bool release_vision = false;
    bool zero_source                 = false;
    std::uint32_t zero_source_rounds = 1;
    bool score_ready    = false;
    bool decision_primed = false;

    [[nodiscard]] std::span<const std::uint32_t> sampling_members() const noexcept {
        return packed ? packed->sampled_members : physical.members;
    }
};

struct ContextFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    bool submitted = false;
};

class RankProgramImpl {
public:
    using ExecutionTypes = glm5next::ExecutionTypes;
    using SlotState      = std::unique_ptr<ComputeFrame>;
    using ContextState   = ContextFrame;
    using EventQueue     = std::deque<runtime::ExecutionEvent<ExecutionTypes>>;

    RankProgramImpl(const execution::Parameters&, std::unique_ptr<Resources>, DeviceContext&,
                    ParallelBinding, const distributed::Group* expert = nullptr,
                    ParallelBinding vocab = {});
    ~RankProgramImpl();
    void validate_work(const Work&, runtime::FrameKind) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    [[nodiscard]] bool can_commit(runtime::ExecutionTicket) const noexcept;
    void prepare_commit(runtime::ExecutionTicket, Commit&) const;
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, Commit&&);
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    bool can_discard(runtime::ExecutionTicket) const;
    std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void drain();

    // StageKernelRef hooks:
    void validate_work_impl(const Work&, runtime::FrameKind) const;
    [[nodiscard]] bool is_auto_retire(const Work&) const noexcept;
    [[nodiscard]] std::unique_ptr<ComputeFrame>
    begin_compute_frame(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] runtime::stage::ForwardStepOutcome advance_compute_frame(ComputeFrame&,
                                                                           EventQueue&);
    void validate_decision_frame(const ComputeFrame&, const runtime::DecisionInput&) const;
    void supply_frame_decision(ComputeFrame&, runtime::CommandSequence, runtime::DecisionInput&&,
                               EventQueue&);
    [[nodiscard]] bool frame_result_ready(const ComputeFrame&) const;
    [[nodiscard]] Result collect_frame_result(ComputeFrame&);
    void prepare_commit_frame(const ComputeFrame&, const Commit&) const;
    void begin_commit_frame(ComputeFrame&, runtime::CommandSequence, Commit&&);
    [[nodiscard]] bool can_discard_frame(const ComputeFrame&, runtime::stage::FlightPhase) const;
    void begin_discard_frame(ComputeFrame&, runtime::CommandSequence);
    [[nodiscard]] bool frame_retire_ready(const ComputeFrame&) const;
    [[nodiscard]] RankExecutionObservation finish_retire_frame(ComputeFrame&);
    [[nodiscard]] ContextFrame
    begin_context_frame(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] bool context_frame_ready(const ContextFrame&) const;
    [[nodiscard]] std::pair<Result, RankExecutionObservation> finish_context_frame(ContextFrame&);
    void drain_device_impl();
    [[nodiscard]] RankMemoryUsage observe_resources() const { return memory(); }
    void reset_measurement_peaks() noexcept { reset_peaks(); }

    [[nodiscard]] std::optional<models::vision::EmbeddingView>
    prepare_vision(const std::optional<vision::Work>&, std::uint32_t begin, std::uint32_t tokens);
    void collect_vision_timing(ComputeFrame&);
    void retire_vision(runtime::ResidencyId) noexcept;
    void forward(ComputeFrame&, EventQueue&);
    void forward_packed_prefill(ComputeFrame&, const ForwardWork&, EventQueue&);
    void run_distributed_moe_zero_source(std::uint32_t max_peer_tokens);
    void run_mtp_zero_source(std::uint32_t rounds, std::uint32_t max_peer_tokens);
    void run_vocab_zero_source(std::uint32_t slot_cols, std::uint8_t mode);
    void project_head_coupled(Tensor hidden, int width, int rows, std::uint32_t slot_cols,
                              std::uint8_t mode, Tensor* slow_full_logits_out = nullptr);
    GraphPreparationSample prepare_graphs(GraphPreparationMode);
    void release_graphs();
    void execute_proposal(const execution::BatchView&, std::span<const std::uint32_t> draft_bounds,
                          int head_columns, bool read_drafts, std::uint32_t mtp_rounds = 0,
                          std::uint32_t mtp_max_tokens = 0);
    void begin_proposal(const execution::BatchView&, bool capture);
    void readback_drafts(const Tensor& drafts);
    void prepare_verify_inputs(const execution::BatchView&, const Tensor& drafts);
    void execute_target(const execution::BatchView&, bool head, bool forced_control = false,
                        std::optional<std::uint32_t> domain_max_tokens = {},
                        std::uint32_t vocab_slot_cols = 0, std::uint8_t vocab_mode = 0,
                        Tensor* slow_full_logits_out = nullptr);
    void begin_target(const execution::BatchView&, bool capture);
    [[nodiscard]] Tensor target_hidden(const execution::BatchView&);
    [[nodiscard]] execution::StateUpdate target_update(int width);
    void target_forward(const execution::BatchView&, Tensor hidden, bool forced_control,
                        const execution::MlaSubmit&                  = {},
                        std::optional<std::uint32_t> domain_max_tokens = {});
    [[nodiscard]] execution::TextRun text_run(const execution::BatchView&, execution::StateUpdate,
                                              std::optional<std::uint32_t> domain_max_tokens = {});
    [[nodiscard]] execution::MtpRun mtp_run(std::uint32_t step, const execution::BatchView&,
                                            std::uint32_t max_peer_tokens = 0);
    [[nodiscard]] execution::MlaSelection mtp_selection(std::uint32_t step, int local);
    void copy_result(int rows, bool verify, SampleKind kind = SampleKind::NextToken);
    void prepare_speculative(ComputeFrame&, EventQueue&);
    void mtp_forward(std::uint32_t step, const execution::BatchView&,
                     const execution::MlaSubmit& = {}, std::uint32_t max_peer_tokens = 0);
    void main_forward(const execution::BatchView&, execution::StateUpdate, Tensor hidden,
                      std::optional<models::vision::EmbeddingView> = {},
                      const execution::MlaSubmit&                  = {},
                      std::optional<std::uint32_t> domain_max_tokens = {});
    void project_head(Tensor hidden);
    void accept_mtp(int rows, int width, const Tensor* slow_full_logits = nullptr);
    void accept_dflash(int rows, int width, int head_columns);
    void accept_speculative(int rows, int width, int head_columns,
                            const Tensor* slow_full_logits = nullptr);
    [[nodiscard]] execution::DFlashRun dflash_run(int rows, ops::ContextBucket, int head_columns);
    void dflash_forward(int rows, ops::ContextBucket, int head_columns,
                        const execution::DraftSubmit& = {});
    [[nodiscard]] Tensor draft_features(const execution::BatchView&, bool packed = false);
    void append_dflash_context(const execution::BatchView&, const Tensor& counts,
                               ops::ContextKVMaterializeExecutionEnvelope);
    void append_packed_dflash_context(const execution::BatchView&, const PackedPrefill&);
    void execute_speculative_commit(const execution::BatchView&, bool repair_history,
                                    bool count_tokens, const SectionRecorder& repair = {},
                                    const SectionRecorder& counts = {});
    [[nodiscard]] Vocabulary vocabulary();
    void commit_speculative(ComputeFrame&, const Commit&);
    void repair_mtp_history(const execution::BatchView&, bool repair,
                            const SectionRecorder& record_repair = {});
    void stage_conditioning(std::int32_t rows);
    void gather_decode_state(const execution::BatchView&);
    execution::BatchView decode_batch(int tokens, int rows, int local_rows, std::uint32_t visible);
    void fill_local_metadata(const BatchLayout&, int tokens, int rows);
    [[nodiscard]] Tensor draft_proposals(int batch, int columns);
    [[nodiscard]] Tensor mtp_output_ids(int step, int batch);
    void align_history(const execution::BatchView&, Tensor hidden, std::int32_t width);
    void align_packed_history(const execution::BatchView&, const PackedPrefill&, const Tensor&);
    void prepare_history_metadata(const ComputeFrame&, std::span<const WorkRow>);
    [[nodiscard]] execution::BatchView batch(const BatchLayout&, int tokens, int rows,
                                             int attention_rows, std::uint32_t visible,
                                             std::optional<std::uint32_t> sequence_owner = {});
    void select_frame(PhysicalBatchShape);
    [[nodiscard]] Tensor row(const TensorRegion&, int rows);
    [[nodiscard]] MemorySpan output(const TensorRegion&);
    void finish_forward(ComputeFrame&);
    void request_decision(ComputeFrame&, EventQueue&);
    void decide(ComputeFrame&, EventQueue&);
    void sample(std::int32_t rows, SampleKind, std::uint8_t vocab_mode = 0,
                const Tensor* slow_full_logits = nullptr);
    void score(ComputeFrame&);
    void result(ComputeFrame&);
    void prepare_inputs(ComputeFrame&, std::span<const WorkRow>, const BatchPlan&,
                        std::uint32_t tokens, std::span<const std::uint32_t> valid_columns = {});
    void prepare_packed_inputs(ComputeFrame&, const ForwardWork&);
    [[nodiscard]] ops::RaggedSequenceView upload_ragged(const RaggedLayout&, int segments);
    void set_sampling_config(const WorkRow&, int slot);
    void upload_sampling(ComputeFrame&, EventQueue&);
    void control_counts(ComputeFrame&);
    [[nodiscard]] MemorySpan host_region(const LayoutRegion&);
    [[nodiscard]] Tensor host(const TensorRegion&);
    void upload_region(const LayoutRegion&, std::size_t bytes);
    [[nodiscard]] WorkContract contract() const;
    [[nodiscard]] RankExecutionObservation observation() const;
    [[nodiscard]] RankMemoryUsage memory() const;
    [[nodiscard]] RankMemoryBudget budget() const;
    void reset_peaks() noexcept;

    const execution::Parameters& parameters;
    DeviceContext& device;
    CudaExecutionView cuda;
    std::unique_ptr<Resources> owner;
    Resources& resources;
    const ExecutionShape shape;
    FrameLayout frame;
    std::optional<ParallelExecution> parallel;
    std::optional<ParallelExecution> vocab_parallel;
    std::optional<ParallelExecution> expert_parallel;
    std::unique_ptr<GraphInputs> graph_inputs;
    std::unique_ptr<models::DecodeGraphSuite> graphs;
    GraphMemorySummary graph_memory;
    ComputeFrame* live_compute = nullptr;
    std::vector<std::optional<runtime::ExecutionMember>> bindings;
    runtime::ExecutionGpuTimer timer;
    std::optional<CudaEventTimer> prefill_timer;
    CudaCompletionEvent compute_done, context_done, drafts_done;
    std::size_t lifetime_peak = 0;
    bool drained              = false;
    std::unique_ptr<runtime::stage::StageProgramRuntime<
        ExecutionTypes, runtime::stage::StageKernelRef<RankProgramImpl>>>
        runtime_;
};
} // namespace ninfer::models::glm5next::detail
