#pragma once

#include "runtime/observability/gpu_timing.h"
#include "runtime/stage/stage_runtime.h"

#include "models/qwen4_exp/program/program.h"
#include "models/qwen4_exp/program/resources.h"
#include "models/qwen4_exp/program/ple_pipeline.h"
#include "models/qwen4_exp/program/graph_inputs.h"
#include "models/qwen4_exp/execution/text.h"
#include "models/qwen4_exp/execution/mtp.h"
#include "models/common/graph/suite.h"
#include "models/common/qwen/vision/vision.h"
#include "models/common/vocabulary.h"
#include "ninfer/ops/sampling.h"

#include <deque>
#include <memory>

namespace ninfer::models::qwen4_exp::detail {

struct ResidentBinding {
    runtime::ExecutionMember member;
};

struct MtpInputRow {
    std::uint32_t base = 0;
    std::span<const TokenId> ids;
};

struct VerifyRound {
    std::uint32_t width = 0;
    std::span<const std::uint32_t> extents;
};

enum class ComputePhase : std::uint8_t {
    Prepare,
    ControlIngressWait,
    PpRecv,
    Prefix,
    AwaitPle,
    Suffix,
    PpSend,
    AfterMain,
    Decision,
    AwaitResult,
    Score,
    AwaitScore,
    ControlStepWait,
    ControlCounts,
    AwaitControl,
    PendingCommit,
    Retiring,
};

struct PackedPrefill {
    std::vector<std::uint32_t> segments, sampled_members;
    std::vector<std::int32_t> last_columns;
    ops::RaggedSequenceView ragged;
};

struct ComputeFrame {
    explicit ComputeFrame(DeviceContext& d) : compute_done(d), ingress_done(d), prefill_timer(d) {}

    runtime::ExecutionRequest<ExecutionTypes> request;
    std::uint32_t frame_slot         = 0;
    bool zero_source                 = false;
    bool actions_submitted           = false;
    std::uint32_t domain_max_tokens  = 0;
    std::uint32_t zero_source_rounds = 1;
    std::uint32_t mtp_rounds         = 0;
    std::uint32_t mtp_max_tokens     = 0;
    std::uint32_t vocab_slot_cols    = 0;
    std::uint8_t vocab_mode          = 0;
    bool head_ready                  = false;
    Tensor slow_full_logits;
    std::uint64_t pp_sequence = 0;
    std::optional<distributed::PpStageLink::Transfer> pp_recv_transfer;
    std::optional<distributed::PpStageLink::Transfer> pp_send_transfer;
    CudaCompletionEvent compute_done;
    CudaCompletionEvent ingress_done;
    CudaEventTimer prefill_timer;
    ComputePhase phase = ComputePhase::Prepare;
    std::span<const WorkRow> rows;
    PhysicalBatchShape physical;
    std::optional<ple::Ticket> ple;
    std::optional<VerifyRound> verify;
    std::optional<PackedPrefill> packed;
    std::unique_ptr<execution::TextRun> run;
    models::TargetGraphBody* graph = nullptr;
    std::optional<speculative::RoundRoute> graph_route;
    TargetReplay target_replay;
    execution::BatchView batch;
    Tensor sample, conditioning, previous_conditioning;
    std::optional<models::vision::EmbeddingView> visual;
    std::optional<runtime::DecisionInput> decision;
    bool decision_requested = false, sequence = false;
    bool release_vision = false;
    bool first_sample = false, timer_started = false;
    bool graph_main = false;
    std::vector<ops::ContextBucket> draft_buckets;
    std::uint32_t tokens = 0, visible = 0, layer = 0;
    std::uint32_t score_at = 0, score_count = 0;
    std::vector<float> logprobs;
    std::uint32_t control_row    = 0;
    std::uint32_t control_offset = 0;
    std::optional<WorkRow> control_window;
    std::vector<std::uint32_t> dead_positions;
    std::vector<TokenId> commit_sampled_tokens;
    runtime::CommandSequence retirement;
    GpuExecutionObservation gpu;
    AttentionWorkCounters attention;
    ComputeResult result;
    std::optional<Result> collected_result;
};

struct ContextFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    bool submitted = false;
};

class RankProgramImpl {
public:
    using ExecutionTypes = qwen4_exp::ExecutionTypes;
    using SlotState      = std::unique_ptr<ComputeFrame>;
    using ContextState   = ContextFrame;
    using EventQueue     = std::deque<runtime::ExecutionEvent<ExecutionTypes>>;

    RankProgramImpl(const execution::Parameters&, ExecutionPlan, DeviceContext&,
                    const StartupObserver& observer = {}, StageParallelBindings = {});
    ~RankProgramImpl();

    GraphPreparationSample initialize_graphs(GraphPreparationMode = GraphPreparationMode::Complete);
    void release_graphs();

    [[nodiscard]] runtime::ExecutionCapacity capacity() const noexcept {
        return runtime_->capacity();
    }

    void validate_work(const Work&, runtime::FrameKind) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    [[nodiscard]] bool can_commit(runtime::ExecutionTicket) const noexcept;
    void prepare_commit(runtime::ExecutionTicket, Commit&) const;
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, Commit&&);
    [[nodiscard]] bool can_discard(runtime::ExecutionTicket) const;
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    [[nodiscard]] std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void drain();

    // StageKernelRef hooks:
    void validate_work_impl(const Work&, runtime::FrameKind) const;
    [[nodiscard]] bool is_auto_retire(const Work&) const noexcept;
    std::unique_ptr<ComputeFrame>
    begin_compute_frame(const runtime::ExecutionRequest<ExecutionTypes>&);
    runtime::stage::ForwardStepOutcome advance_compute_frame(ComputeFrame&, EventQueue&);
    void validate_decision_frame(const ComputeFrame&, const runtime::DecisionInput&) const;
    void supply_frame_decision(ComputeFrame&, runtime::CommandSequence, runtime::DecisionInput&&,
                               EventQueue&);
    [[nodiscard]] bool frame_result_ready(const ComputeFrame&) const;
    void prepare_commit_frame(const ComputeFrame&, const Commit&) const;
    void begin_commit_frame(ComputeFrame&, runtime::CommandSequence, Commit&&);
    [[nodiscard]] bool can_discard_frame(const ComputeFrame&, runtime::stage::FlightPhase) const;
    void begin_discard_frame(ComputeFrame&, runtime::CommandSequence);
    [[nodiscard]] bool frame_retire_ready(const ComputeFrame&) const;
    [[nodiscard]] RankExecutionObservation finish_retire_frame(ComputeFrame&);
    [[nodiscard]] Result collect_frame_result(ComputeFrame&);
    ContextFrame begin_context_frame(const runtime::ExecutionRequest<ExecutionTypes>&);
    [[nodiscard]] bool context_frame_ready(const ContextFrame&) const;
    [[nodiscard]] std::pair<Result, RankExecutionObservation> finish_context_frame(ContextFrame&);
    void drain_device_impl();
    [[nodiscard]] MemorySpan input_storage() {
        return resources.vision ? resources.vision->staging() : MemorySpan{};
    }

    void prepare_forward(ComputeFrame&, EventQueue&);
    void prepare_mtp(ComputeFrame&, EventQueue&);
    void prepare_main(ComputeFrame&, EventQueue&);
    void prepare_device_ple(const execution::BatchView&, bool read_drafts = false,
                            const StreamSectionRecorder& readback = {});
    [[nodiscard]] Tensor device_embedding(std::int32_t tokens, std::int32_t batch);
    void after_main(ComputeFrame&);
    void prepare_decision(ComputeFrame&, EventQueue&);
    void finish_result(ComputeFrame&);
    void score_next(ComputeFrame&);
    void prepare_control_window(ComputeFrame&);
    void finish_control_window(ComputeFrame&);
    void enqueue_control_counts(ComputeFrame&);
    [[nodiscard]] bool advance_layers(ComputeFrame&, std::uint32_t end);
    void request_decision(ComputeFrame&, EventQueue&);
    void install_sampling(ComputeFrame&, bool speculative, EventQueue&);
    void prepare_main_inputs(ComputeFrame&, std::span<const WorkRow>, std::uint32_t tokens);
    void prepare_packed_prefill(ComputeFrame&, EventQueue&);
    [[nodiscard]] execution::BatchView prepare_packed_inputs(const ComputeFrame&,
                                                             const PackedInputLayout&,
                                                             std::span<const std::uint32_t> members,
                                                             std::int32_t tokens, bool history,
                                                             ops::RaggedSequenceView&);
    void prepare_packed_device_ple(const ComputeFrame&, const PackedInputLayout&);
    void align_packed_mtp(const ComputeFrame&);
    void align_mtp(const ComputeFrame&, std::span<const WorkRow>, std::uint32_t tokens,
                   const Tensor& previous, const Tensor& conditioning,
                   std::optional<models::vision::EmbeddingView>);
    [[nodiscard]] bool commit_mtp(const ComputeFrame&, const Commit&);
    void execute_mtp_commit(std::int32_t batch, std::int32_t width, bool rebuild_history,
                            bool count_tokens, const SectionRecorder& repair = {},
                            const SectionRecorder& counts = {});
    [[nodiscard]] execution::MtpRun draft_run(std::uint32_t step, std::int32_t batch,
                                              std::uint32_t visible,
                                              std::uint32_t max_peer_tokens = 0);
    void draft_forward(std::uint32_t step, std::int32_t batch, std::uint32_t visible,
                       const execution::QsaSubmit& = {}, std::uint32_t max_peer_tokens = 0);
    void run_mtp_zero_source(std::uint32_t rounds, std::uint32_t max_peer_tokens);
    void run_vocab_zero_source(std::uint32_t slot_cols, std::uint8_t mode);
    void project_head_coupled(Tensor hidden, std::int32_t width, std::int32_t rows,
                              std::uint32_t slot_cols, std::uint8_t mode,
                              Tensor* slow_full_logits_out = nullptr);
    void project_prefill_coupled(ComputeFrame&);
    void install_decode(std::int32_t batch, std::uint32_t frame_slot = 0U);
    [[nodiscard]] Tensor draft_proposals(std::int32_t batch);
    [[nodiscard]] Tensor draft_output_ids(std::uint32_t step, std::int32_t batch);
    void sample_forward(std::int32_t batch, bool first_token, std::uint8_t vocab_mode = 0,
                        const Tensor* slow_full_logits = nullptr);
    void accept_forward(std::int32_t batch, std::int32_t width,
                        const Tensor* slow_full_logits = nullptr);
    [[nodiscard]] Vocabulary vocabulary();
    void copy_sample_result(std::int32_t batch, bool verify, bool first_token = false,
                            std::uint32_t frame_slot = 0U);
    [[nodiscard]] execution::BatchView mtp_inputs(const ComputeFrame&, const MtpBatchLayout&,
                                                  std::span<const WorkRow>, std::uint32_t tokens,
                                                  std::span<const MtpInputRow>, bool history);
    [[nodiscard]] ops::QsaTailStateView mtp_working_tail(std::uint32_t slot, std::uint32_t batch);
    [[nodiscard]] Tensor device_tensor(const TensorRegion&);
    [[nodiscard]] Tensor host_tensor(const TensorRegion&, std::uint32_t frame_slot = 0U);
    [[nodiscard]] Tensor packed_tensor(const TensorRegion&, std::initializer_list<std::int32_t>);
    [[nodiscard]] ResidentBinding& binding(runtime::ResidencyId);
    [[nodiscard]] std::optional<models::vision::EmbeddingView>
    prepare_vision(const std::optional<qwen::VisionWork>&, std::uint32_t begin,
                   std::uint32_t tokens, std::uint32_t frame_slot);
    [[nodiscard]] std::optional<models::vision::EmbeddingView>
    visual_view(const vision::WindowPlan&, std::uint32_t begin, std::uint32_t tokens,
                const TensorRegion& indices, MemorySpan host);
    std::optional<std::uint64_t> collect_vision_timing(const ResidentBinding&);
    void retire_vision(ResidentBinding&) noexcept;
    [[nodiscard]] RankMemoryUsage observe_resources() const;
    [[nodiscard]] RankExecutionObservation retirement_observation() const noexcept;
    void reset_measurement_peaks() noexcept;

    const execution::Parameters& parameters;
    DeviceContext& device;
    CudaExecutionView cuda;
    std::optional<ParallelExecution> parallel;
    std::optional<ParallelExecution> ple_parallel;
    std::optional<ParallelExecution> vocab_parallel;
    std::optional<ParallelExecution> expert_parallel;
    Resources resources;
    std::unique_ptr<PlePipeline> host_ple;
    CudaCompletionEvent ple_inputs, ple_ready, draft_copied;
    PinnedHostBuffer draft_output;
    const ExecutionShape& shape;
    std::unique_ptr<models::DecodeGraphSuite> graphs;
    std::unique_ptr<GraphInputs> graph_inputs;
    std::optional<GraphMemorySummary> graph_memory;
    std::size_t workspace_lifetime_peak = 0;
    runtime::ExecutionGpuTimer gpu_timer;
    CudaCompletionEvent context_done;
    std::vector<std::optional<ResidentBinding>> bindings;
    std::vector<ple::InputRow> input_rows;
    std::vector<MtpInputRow> mtp_rows;
    std::vector<std::uint32_t> valid_rows;
    std::vector<const ComputeFrame*> live_frames;
    std::uint64_t next_pp_sequence = 0;
    std::unique_ptr<runtime::stage::StageProgramRuntime<
        ExecutionTypes, runtime::stage::StageKernelRef<RankProgramImpl>>>
        runtime_;
    bool drained = false;
};

[[nodiscard]] ops::SamplingConfig sampling_config(const ResolvedSamplingParameters&);

} // namespace ninfer::models::qwen4_exp::detail
