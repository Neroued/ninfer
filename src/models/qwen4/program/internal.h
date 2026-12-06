#pragma once

#include "runtime/observability/gpu_timing.h"

#include "models/qwen4/program/program.h"
#include "models/qwen4/program/resources.h"
#include "models/qwen4/program/ple_driver.h"
#include "models/qwen4/program/graph_inputs.h"
#include "models/qwen4/execution/text.h"
#include "models/qwen4/execution/mtp.h"
#include "models/qwen4/execution/dflash.h"
#include "models/common/graph/suite.h"
#include "models/common/qwen/vision/vision.h"
#include "models/common/vocabulary.h"
#include "ninfer/ops/sampling.h"

#include <deque>

namespace ninfer::models::qwen4::detail {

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
    AwaitPle,
    Prefix,
    Suffix,
    AfterMain,
    Decision,
    AwaitResult,
    Score,
    AwaitScore,
    ControlCounts,
    AwaitControl,
    PendingCommit,
    Retiring,
};

struct PackedPrefill {
    std::vector<std::uint32_t> segments, sampled_members;
    std::vector<std::int32_t> sample_columns;
    ops::RaggedSequenceView ragged;
};

struct ComputeFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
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
    Tensor sample, conditioning, previous_conditioning, features;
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
    runtime::CommandSequence retirement;
    GpuExecutionObservation gpu;
    AttentionWorkCounters attention;
    ComputeResult result;
};

struct ContextFrame {
    runtime::ExecutionRequest<ExecutionTypes> request;
    bool submitted = false;
};

class RankProgramImpl {
public:
    RankProgramImpl(const execution::Parameters&, ExecutionPlan, DeviceContext&,
                    const StartupObserver& observer = {}, ParallelBinding = {});
    ~RankProgramImpl();

    GraphPreparationSample initialize_graphs(GraphPreparationMode = GraphPreparationMode::Complete);
    void release_graphs();
    void validate_work(const Work&, runtime::FrameKind) const;
    void start(runtime::ExecutionRequest<ExecutionTypes>&&);
    void validate_decision(runtime::ExecutionTicket, const runtime::DecisionInput&) const;
    void supply(runtime::ExecutionTicket, runtime::CommandSequence, runtime::DecisionInput&&);
    void prepare_commit(runtime::ExecutionTicket, const Commit&) const;
    [[nodiscard]] bool can_discard(runtime::ExecutionTicket) const;
    void commit(runtime::ExecutionTicket, runtime::CommandSequence, Commit&&);
    void discard(runtime::ExecutionTicket, runtime::CommandSequence);
    [[nodiscard]] std::optional<runtime::ExecutionEvent<ExecutionTypes>> poll();
    void drain();
    void advance_compute();
    void advance_context();
    void prepare_forward();
    void prepare_mtp();
    void prepare_dflash();
    [[nodiscard]] execution::DFlashRun dflash_run(int batch, ops::ContextBucket, int steps);
    void dflash_forward(int batch, ops::ContextBucket, int steps,
                        const execution::DraftSubmit& = {});
    void accept_dflash(int batch, int width, int steps);
    [[nodiscard]] Tensor draft_features(const execution::BatchView&);
    void append_dflash_context(const execution::BatchView&, const Tensor& counts,
                               ops::ContextKVMaterializeExecutionEnvelope);
    void append_packed_dflash_context(const PackedPrefill&);
    void prepare_verify_ids(const execution::BatchView&, int proposal_columns);
    void commit_dflash(const Commit&);
    void execute_dflash_commit(int batch, int width, bool count_tokens,
                               const SectionRecorder& count_record = {});
    void fold_main(int width, int batch, const execution::BatchView&, const Tensor& accepted);
    void update_decode_counts(int width, int batch, const SectionRecorder&, bool count_tokens);
    void prepare_main();
    void read_drafts(const execution::BatchView&, const StreamSectionRecorder& readback = {},
                     bool captured = false);
    void after_main();
    void prepare_decision();
    void finish_result();
    void score_next();
    void prepare_control_window();
    void finish_control_window();
    void enqueue_control_counts();
    void retire_compute();
    [[nodiscard]] bool advance_layers(std::uint32_t end);
    void request_decision();
    void install_sampling(bool speculative);
    void prepare_main_inputs(std::span<const WorkRow>, std::uint32_t tokens);
    void prepare_packed_prefill();
    [[nodiscard]] execution::BatchView prepare_packed_inputs(const PackedInputLayout&,
                                                             std::span<const std::uint32_t> members,
                                                             std::int32_t tokens, bool history,
                                                             ops::RaggedSequenceView&);
    void align_packed_mtp();
    void align_mtp(std::span<const WorkRow>, std::uint32_t tokens, const Tensor& previous,
                   const Tensor& conditioning, std::optional<models::vision::EmbeddingView>);
    void commit_mtp(const Commit&);
    void execute_mtp_commit(std::int32_t batch, std::int32_t width, bool rebuild_history,
                            bool count_tokens, const SectionRecorder& repair = {},
                            const SectionRecorder& counts = {});
    [[nodiscard]] execution::MtpRun draft_run(std::uint32_t step, std::int32_t batch,
                                              std::uint32_t visible);
    void draft_forward(std::uint32_t step, std::int32_t batch, std::uint32_t visible,
                       const execution::QsaSubmit& = {});
    void install_decode(std::int32_t batch);
    [[nodiscard]] Tensor draft_proposals(int batch, int columns);
    [[nodiscard]] Tensor draft_output_ids(std::uint32_t step, std::int32_t batch);
    void sample_forward(std::int32_t batch, bool first_token);
    void accept_forward(int batch, int width, int proposal_columns);
    void accept_mtp(int batch, int width);
    [[nodiscard]] Vocabulary vocabulary();
    void copy_sample_result(std::int32_t batch, bool verify, bool first_token = false);
    [[nodiscard]] execution::BatchView mtp_inputs(const MtpBatchLayout&, std::span<const WorkRow>,
                                                  std::uint32_t tokens,
                                                  std::span<const MtpInputRow>, bool history);
    [[nodiscard]] ops::QsaTailStateView mtp_working_tail(std::uint32_t slot, std::uint32_t batch);
    [[nodiscard]] Tensor device_tensor(const TensorRegion&);
    [[nodiscard]] Tensor host_tensor(const TensorRegion&);
    [[nodiscard]] Tensor packed_tensor(const TensorRegion&, std::initializer_list<std::int32_t>);
    [[nodiscard]] ResidentBinding& binding(runtime::ResidencyId);
    [[nodiscard]] std::optional<models::vision::EmbeddingView>
    prepare_vision(const std::optional<qwen::VisionWork>&, std::uint32_t begin,
                   std::uint32_t tokens);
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
    Resources resources;
    PleDriver ple_driver;
    CudaCompletionEvent draft_copied;
    PinnedHostBuffer draft_output;
    const ExecutionShape& shape;
    std::unique_ptr<models::DecodeGraphSuite> graphs;
    std::unique_ptr<GraphInputs> graph_inputs;
    std::optional<GraphMemorySummary> graph_memory;
    std::size_t workspace_lifetime_peak = 0;
    CudaEventTimer prefill_timer;
    runtime::ExecutionGpuTimer gpu_timer;
    CudaCompletionEvent compute_done, context_done;
    std::vector<std::optional<ResidentBinding>> bindings;
    std::vector<MtpInputRow> mtp_rows;
    std::optional<ComputeFrame> compute;
    std::optional<ContextFrame> context;
    std::deque<runtime::ExecutionEvent<ExecutionTypes>> events;
    bool drained = false;
};

[[nodiscard]] ops::SamplingConfig sampling_config(const ResolvedSamplingParameters&);

} // namespace ninfer::models::qwen4::detail
