#pragma once

#include "common/coupled_vocab.h"
#include "common/decode_graph_suite.h"
#include "common/dflash/executor.h"
#include "common/dflash/pp_relay.h"
#include "common/memory_setup.h"
#include "common/stage_program.h"
#include "common/step_meta.h"
#include "common/vision/output_pool.h"
#include "glm5next/config.h"
#include "glm5next/context_schema.h"
#include "glm5next/execution/comm_bindings.h"
#include "glm5next/execution/ffn.h"
#include "glm5next/execution/mtp.h"
#include "glm5next/execution/text.h"
#include "glm5next/program/step_meta.h"
#include "glm5next/vision/encoder.h"
#include "glm5next/vision/runner.h"
#include "glm5next/weights.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/comm/pipeline_link.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/text/tokenizer.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::glm5next {

using common::align_up;
using common::analyze_envelope_sync;
using common::EnvelopeSyncInfo;
using common::is_ragged_step;
using common::kMaxGraphWidth;
using common::kMaxTopLogprobs;
using common::OutputStagingLayout;

struct Glm5NextInstanceState;

struct BatchedStepBinding {
    bool is_zero_src                    = false;
    bool is_spec                        = false;
    bool any_pen                        = false;
    bool any_ms                         = false;
    bool any_lp                         = false;
    std::int32_t max_top_lp_k           = 0;
    bool any_spec_grammar               = false;
    bool split_head_decision            = false;
    bool use_graph                      = false;
    bool inline_decision                = false;
    std::int32_t B_act                  = 0;
    std::int32_t B                      = 1;
    std::int32_t B_slot                 = 1;
    std::int32_t W                      = 1;
    std::int32_t H                      = 0;
    std::int32_t T                      = 1;
    std::int32_t collective_slot_tokens = 0;
    comm::MoeRegime moe_regime          = comm::MoeRegime::Decode;
    common::SamplingPathKind spath      = common::SamplingPathKind::FastGreedy;
    common::SamplingConfigScope config_scope = common::SamplingConfigScope::Portable;

    Glm5NextStepView view{};
    Glm5NextContextViews ctx_views{};
    Tensor ltok_t;
    Tensor tcnt_t;
};

struct PendingDecisionState {
    bool active                = false;
    model::StepId step_id      = 0;
    model::DecisionStage stage = model::DecisionStage::HeadSampling;
    BatchedStepBinding binding{};
    EnvelopeSyncInfo sync_info{};
};

struct Glm5NextStepExecutor final : public GpuStepExecutor {
    Glm5NextInstanceState& st;

    // Fixed CUDA-Graph-safe device tensors backed by st.graph_scratch_dev.
    Tensor g_resolved_tok;
    Tensor g_norm_h;
    Tensor g_mtp_cond;     // BF16 [H, T] (1*H post-final_norm conditioning)
    Tensor g_dflash_cap;   // BF16 [nt*H, T]
    Tensor g_dflash_relay; // BF16 [H, T, outgoing_slots]
    Tensor g_pp_in;        // BF16 [4*H, T]
    Tensor g_pp_out;       // BF16 [4*H, T]
    Tensor g_out_tokens;
    Tensor g_sampled_logprobs;
    Tensor g_top_token_ids;
    Tensor g_top_logprobs;
    Tensor g_drafts;
    Tensor g_verify_ids;
    Tensor g_verify_pos;
    Tensor g_licensed_tokens;
    Tensor g_licensed_counts;
    Tensor g_commit_col;
    Tensor g_accept_cnt;
    Tensor g_df2_cids;
    Tensor g_df2_pq;
    Tensor g_df2_conf;

    std::uint32_t local_cp_rank  = 0;
    std::uint32_t local_cp_size  = 1;
    std::uint32_t vtp_replicas   = 1;
    std::int32_t max_active_seqs = 0;
    CompletionEvent pp_ctrl_ev_a;
    CompletionEvent pp_ctrl_ev_b;
    std::vector<bool> slot_had_output;
    std::vector<OutputStagingLayout> slot_output_layout;
    std::vector<PendingDecisionState> pending_decisions;
    std::vector<PinnedHostBuffer> slot_draft_readback_pinned;
    std::vector<PinnedHostBuffer> slot_ragged_samp_pinned;
    std::vector<CompletionEvent> proposal_ready_events;
    bool warmup_capture_extra_heads = false;

    // The next target joins the shared replay arena. Fold inputs belong to their flight.
    // A stream wait consumes the dependency without retiring the older flight.
    struct FoldFlight {
        CompletionEvent done;
        MemorySpan metadata;
        mutable bool outstanding = false;
    };
    std::optional<DeviceStream> kda_fold_stream_;
    std::int32_t fold_rows_per_launch_ = 0;
    CompletionEvent kda_fold_ready_event_;
    std::vector<FoldFlight> fold_flights_;
    FoldFlight* pending_fold_ = nullptr;
    DeviceBuffer fold_metadata_;
    mutable GpuStepFailure fold_failure_{};
    static constexpr std::size_t fold_row_bytes =
        2 * sizeof(std::int64_t) + sizeof(std::int32_t);

    explicit Glm5NextStepExecutor(Glm5NextInstanceState& state);
    ~Glm5NextStepExecutor() override;
    void sync_background_state_work(const ExecutionView& compute_stream) override;
    [[nodiscard]] bool is_step_retired(std::uint32_t flight_slot) const noexcept override;

    [[nodiscard]] static std::size_t
    required_graph_scratch_bytes(const Glm5NextConfig& cfg, std::int32_t max_graph_b,
                                 std::int32_t max_w, bool enable_mtp, bool enable_dflash,
                                 bool enable_pp,
                                 const common::dflash::DFlashPpRelayPlan& dflash_relay);

    void bind_graph_scratch();
    [[nodiscard]] MemorySpan arena_span(const ArenaBacking& a) const noexcept;
    [[nodiscard]] bool is_token_authority() const noexcept;
    [[nodiscard]] EnvelopeSyncInfo analyze_envelope(const GpuStepContext& ctx) const noexcept;
    void pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec);
    void prepare_penalty_rows(std::span<const model::SequenceStepWork> rows, WorkspaceArena& ws,
                              const ExecutionView& exec);
    [[nodiscard]] ops::LogprobOutputs
    make_batched_logprob_outputs(std::int32_t B, std::int32_t W, bool enabled,
                                 std::int32_t top_lp_k = kMaxTopLogprobs) const;
    void enqueue_batched_output_d2h(std::uint32_t flight_slot, const BatchedStepBinding& b,
                                    MemorySpan staging, const ExecutionView& exec);

    // Prefill / MixedPacked (prefill.cpp)
    void execute_zero_source_non_spec(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    StepSubmitStatus execute_ragged(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);

    // Batched Decode (decode.cpp)
    [[nodiscard]] BatchedStepBinding pack_batched_step(const GpuStepContext& ctx,
                                                       const EnvelopeSyncInfo& si, bool is_spec);
    void run_decode_post_trunk_state(const EnvelopeSyncInfo& si, const BatchedStepBinding& b,
                                     const Tensor& tok_b, const Tensor& norm_b,
                                     const Tensor& mtp_cond, const Tensor& dflash_cap,
                                     WorkspaceArena& ws, const ExecutionView& exec);
    void run_decode_split_head(const EnvelopeSyncInfo& si, const BatchedStepBinding& b,
                               WorkspaceArena& ws, const ExecutionView& exec);
    StepSubmitStatus finish_decode_after_body(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                              const BatchedStepBinding& b);
    StepSubmitStatus execute_batched_step(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);

    // Speculative Verify (MTP + DFlash2) & 64-Token Checkpoint Folding (speculative.cpp)
    void run_spec_proposal_stage(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                 WorkspaceArena& ws, const ExecutionView& exec);
    void run_spec_prepare_inputs(const BatchedStepBinding& b, const ExecutionView& exec);
    void run_spec_target_stage(const model::StepCommand& cmd, const BatchedStepBinding& b,
                               WorkspaceArena& ws, const ExecutionView& exec);
    void run_spec_decision_stage(const BatchedStepBinding& b, WorkspaceArena& ws,
                                 const ExecutionView& exec, std::uint32_t flight_slot,
                                 bool capture_verify_head_only = false);
    StepSubmitStatus finish_spec_after_target(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                              const BatchedStepBinding& b);

    // GpuStepExecutor overrides
    mutable GpuStepFailure comm_failure{UINT32_MAX, {}};
    [[nodiscard]] const GpuStepFailure* unrecoverable_error() const noexcept override;
    StepSubmitStatus execute_step(const GpuStepContext& ctx) override;
    void on_cancel_step(std::uint32_t flight_slot) noexcept override;
    [[nodiscard]] std::optional<model::DecisionNeeded>
    poll_decision(const model::StepCommand& command, std::uint64_t now_ns) override;
    StepSubmitStatus on_decision_batch(const GpuDecisionContext& ctx) override;
    std::vector<model::SequenceStepOutput> decode_outputs(const model::StepCommand& cmd,
                                                          ConstMemorySpan staging) override;
};

struct Glm5NextInstanceState {
    model::ModelLoadOptions config;
    comm::CommSelectionPolicy comm_policy = comm::CommSelectionPolicy::auto_select();
    ops::EpWireFormat ep_wire_format      = ops::EpWireFormat::Bf16;
    std::int32_t max_active_seqs          = 0;
    std::int32_t max_graph_batch          = 1;
    std::int32_t max_step_tokens          = 1;
    std::uint32_t public_vocab_size       = 0;
    Glm5NextConfig model_cfg;
    model::ExecutionTopology topo;
    DeviceContext dev_ctx;
    Glm5NextContextLayout ctx_layout;
    Glm5NextWeights weights;
    std::shared_ptr<const text::Tokenizer> tok;

    std::shared_ptr<std::atomic<bool>> comm_stop = std::make_shared<std::atomic<bool>>(false);
    std::vector<std::unique_ptr<comm::CollectiveGroup>> comm_groups;
    comm::CollectiveGroup* pp_prev_group = nullptr;
    comm::CollectiveGroup* pp_next_group = nullptr;
    std::unique_ptr<comm::PpStageLink> pp_prev_link;
    std::unique_ptr<comm::PpStageLink> pp_next_link;
    std::unique_ptr<common::StageProgramRuntime> stage_rt;
    std::optional<ExecutionView> pipeline_exec_storage;

    std::vector<std::unique_ptr<comm::MoeBackend>> moe_pool;
    common::EplbModelHost eplb_host;
    ParallelCommBindings comm_bindings{};

    std::unique_ptr<Glm5NextTextExecutor> text_exec;
    std::unique_ptr<Glm5NextMtpExecutor> mtp_exec;
    std::unique_ptr<common::dflash::DFlashExecutor> dflash_exec;
    common::dflash::DFlashPpRelayPlan dflash_relay{};
    std::unique_ptr<common::CoupledVocabExecutor> vocab_exec;
    GlmVisionItemStore vision_store;
    models::vision::VisionPoolPlan vision_pool_plan{};
    DeviceBuffer vision_output_dev;
    std::optional<models::vision::VisionOutputPool> vision_output_pool;
    std::optional<GlmVisionStagingRing> vision_staging_ring;
    std::unique_ptr<Glm5NextVisionRunner> vision_runner;
    std::vector<PinnedHostBuffer> slot_vision_cols_pinned;
    common::DecodeGraphSuite graph_suite;
    common::GraphCapturePlan graph_capture_plan;

    std::uint32_t max_flight_slots = 4U;
    DeviceBuffer aux_dev;
    FixedAuxPool aux_pool;
    DeviceBuffer ws_dev;
    DeviceBuffer pp_alternate_ws;
    WorkspaceArena pp_alternate_arena;
    WorkspaceArena pp_seed_arena;
    bool direct_prefill = false;
    std::uint32_t next_pp_slot = 0;
    bool shared_ws_used = false;
    WorkspaceArena ws_arena;
    Glm5NextReplayRecordLayout replay_layout{};
    DeviceBuffer replay_backing;
    DeviceBuffer last_tokens_dev;
    DeviceBuffer token_counts_dev;
    std::optional<common::PenaltySeedStaging> penalty_seeds;
    std::vector<bool> row_penalties_zeroed;
    std::unique_ptr<Glm5NextStepMeta> step_meta;
    DeviceBuffer graph_scratch_dev;
    ArenaBacking zone3_device_arena;
    std::optional<ArenaBacking> zone3_host_arena;
    std::optional<StartupMemoryPlanner> mem_planner;
    DeviceMemorySnapshot post_zone3_snap{};
    std::size_t warmup_scratch_bytes           = 0;
    std::uint32_t model_max_pos                = 0;
    common::ContextCapacitySummary capacity_summary{};
    std::uint32_t effective_max_context_tokens = 0;

    std::unique_ptr<Glm5NextStepExecutor> step_executor;
    std::unique_ptr<comm::PdTransferHub> pd_hub;
    std::unique_ptr<GpuExecutionBackend> gpu_backend;
    std::shared_ptr<model::MultimodalPreprocessor> mm_preprocessor;
    model::ModelRuntimeDescriptor runtime_desc{};

    [[nodiscard]] bool inline_spec_decision() const noexcept {
        return dev_ctx.properties().prefer_eager_light_heads &&
               config.speculative != model::SpeculativeKind::None &&
               topo.rank(config.rank).pp.size == 1U;
    }

    explicit Glm5NextInstanceState(model::ModelLoadOptions opt);
    ~Glm5NextInstanceState();

    void init_comm_groups();
    void init_moe_backends(std::int32_t max_tok);
    void build_runtime_descriptor(std::uint32_t max_seqs);
    [[nodiscard]] model::ModelWarmupReport warmup_once(const model::ModelWarmupOptions& opts,
                                                       const common::GraphCapturePlan& graphs);
    [[nodiscard]] model::ModelWarmupReport warmup(const model::ModelWarmupOptions& opts);
};

} // namespace ninfer::models::glm5next
