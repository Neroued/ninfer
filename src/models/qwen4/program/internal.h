#pragma once

#include "common/coupled_vocab.h"
#include "common/decode_graph_suite.h"
#include "common/dflash/executor.h"
#include "common/memory_setup.h"
#include "common/stage_program.h"
#include "common/step_meta.h"
#include "common/vision/output_pool.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/comm/pipeline_link.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/expert_cache.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/text/tokenizer.h"
#include "qwen4/config.h"
#include "qwen4/context_schema.h"
#include "qwen4/execution/ffn.h"
#include "qwen4/execution/mtp.h"
#include "qwen4/execution/text.h"
#include "qwen4/ple/disk_table.h"
#include "qwen4/ple/host_table.h"
#include "qwen4/ple/parameters.h"
#include "qwen4/ple/pipeline.h"
#include "qwen4/program/step_meta.h"
#include "qwen4/program/vision.h"
#include "qwen4/weights.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::qwen4 {

using common::align_up;
using common::analyze_envelope_sync;
using common::EnvelopeSyncInfo;
using common::is_ragged_step;
using common::kMaxGraphWidth;
using common::kMaxTopLogprobs;
using common::OutputStagingLayout;

struct Qwen4InstanceState;

struct BatchedStepBinding {
    bool is_zero_src            = false;
    bool is_spec                = false;
    bool any_pen                = false;
    bool any_ms                 = false;
    bool any_lp                 = false;
    std::int32_t max_top_lp_k   = 0;
    bool any_spec_grammar       = false;
    bool split_head_decision    = false;
    bool use_graph              = false;
    std::int32_t B_act          = 0;
    std::int32_t B              = 1;
    std::int32_t B_slot         = 1;
    std::int32_t W              = 1;
    std::int32_t H              = 0;
    std::int32_t T              = 1;
    std::int32_t collective_slot_tokens = 0;
    comm::MoeRegime moe_regime  = comm::MoeRegime::Decode;
    common::SamplingPathKind spath = common::SamplingPathKind::FastGreedy;
    common::SamplingConfigScope config_scope = common::SamplingConfigScope::Portable;

    Qwen4StepView view{};
    Qwen4ContextViews ctx_views{};
    Tensor ltok_t;
    Tensor tcnt_t;
};

enum class PendingPlePhase : std::uint8_t {
    None              = 0,
    RaggedSuffix      = 1,
    DecodeSuffix      = 2,
    SpecTargetSuffix  = 3,
    WaitingSlotRagged = 4,
    WaitingSlotDecode = 5,
    WaitingSlotSpec   = 6,
};

struct PendingPleState {
    PendingPlePhase phase  = PendingPlePhase::None;
    model::StepId step_id  = 0;
    EnvelopeSyncInfo si{};
    // Ragged fields:
    Qwen4StepView ragged_view{};
    Qwen4ContextViews ragged_ctx{};
    std::int32_t ragged_n             = 0;
    std::int32_t ragged_slot_tokens   = 0;
    bool ragged_has_vis_main          = false;
    std::int32_t ragged_vis_main_cols = 0;
    bool ragged_has_vis_history       = false;
    std::int32_t ragged_vis_hist_cols = 0;
    bool ragged_has_dflash_cap        = false;
    common::dflash::DFlashRaggedRelayWindow ragged_relay_win{};
    // Deferred PLE submission fields (used when WaitingSlot* backpressure defers acquisition):
    std::vector<std::uint32_t> ple_seg_offsets;
    std::vector<ple::TokenTail> ple_tails;
    std::vector<TokenId> ple_flat_ids;
    std::vector<std::uint32_t> ple_valid_cols;
    bool ple_any_gpu_prev = false;
    // Batched / Spec fields:
    BatchedStepBinding binding{};
    ResidualContinuation cont{};
};

struct PendingDecisionState {
    bool active                = false;
    model::StepId step_id      = 0;
    model::DecisionStage stage = model::DecisionStage::HeadSampling;
    BatchedStepBinding binding{};
    EnvelopeSyncInfo sync_info{};
};

struct Qwen4StepExecutor final : public GpuStepExecutor {
    Qwen4InstanceState& st;

    // Fixed CUDA-Graph-safe device tensors backed by st.graph_scratch_dev.
    Tensor g_resolved_tok;
    Tensor g_norm_h;
    Tensor g_mtp_cond;
    Tensor g_dflash_cap;
    Tensor g_dflash_relay;
    Tensor g_pp_in;
    Tensor g_pp_out;
    Tensor g_out_tokens;
    Tensor g_sampled_logprobs;
    Tensor g_top_token_ids;
    Tensor g_top_logprobs;
    Tensor g_drafts;
    Tensor g_verify_ids;
    Tensor g_verify_pos;
    Tensor g_verify_rpos;
    Tensor g_licensed_tokens;
    Tensor g_licensed_counts;
    Tensor g_commit_col;
    Tensor g_accept_cnt;
    Tensor g_df2_cids;
    Tensor g_df2_pq;
    Tensor g_df2_conf;

    // Persistent Host/Disk PLE continuation frame (survives across execute_step -> poll_step_progress).
    DeviceBuffer ple_cont_dev;
    DeviceBuffer ple_dflash_cap_dev;
    DeviceBuffer ple_vis_main_dev;
    DeviceBuffer ple_vis_main_cols_dev;
    DeviceBuffer ple_vis_hist_dev;
    DeviceBuffer ple_vis_cols_dev;

    std::uint32_t local_cp_rank  = 0;
    std::uint32_t local_cp_size  = 1;
    std::uint32_t vtp_replicas   = 1;
    std::int32_t max_active_seqs = 0;
    CompletionEvent pp_ctrl_ev_a;
    CompletionEvent pp_ctrl_ev_b;
    std::vector<bool> slot_had_output;
    std::vector<OutputStagingLayout> slot_output_layout;
    std::vector<PendingPleState> pending_ple;
    std::vector<PendingDecisionState> pending_decisions;
    std::vector<PinnedHostBuffer> slot_draft_readback_pinned;
    std::vector<PinnedHostBuffer> slot_ragged_samp_pinned;
    std::vector<CompletionEvent> proposal_ready_events;
    bool warmup_capture_extra_heads = false;

    explicit Qwen4StepExecutor(Qwen4InstanceState& state);

    [[nodiscard]] static std::size_t
    required_graph_scratch_bytes(const Qwen4Config& cfg, std::int32_t max_graph_b,
                                 std::int32_t max_w, bool enable_mtp, bool enable_dflash,
                                 bool enable_pp,
                                 const common::dflash::DFlashPpRelayPlan& dflash_relay);

    void bind_graph_scratch();
    [[nodiscard]] ResidualContinuation bind_ple_continuation(std::int32_t tokens) const;
    [[nodiscard]] MemorySpan arena_span(const ArenaBacking& a) const noexcept;
    [[nodiscard]] bool is_token_authority() const noexcept;
    [[nodiscard]] EnvelopeSyncInfo analyze_envelope(const GpuStepContext& ctx) const noexcept;
    void pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec);
    void prepare_penalty_rows(std::span<const model::SequenceStepWork> rows,
                              WorkspaceArena& ws, const ExecutionView& exec);
    [[nodiscard]] ops::LogprobOutputs
    make_batched_logprob_outputs(std::int32_t B, std::int32_t W, bool enabled,
                                 std::int32_t top_lp_k = kMaxTopLogprobs) const;
    void enqueue_batched_output_d2h(std::uint32_t flight_slot, const BatchedStepBinding& b,
                                    MemorySpan staging, const ExecutionView& exec);

    // Prefill / MixedPacked (prefill.cpp)
    void execute_zero_source_non_spec(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    StepSubmitStatus execute_ragged(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    StepSubmitStatus finish_ragged_after_trunk(
        const GpuStepContext& ctx, const EnvelopeSyncInfo& si, const Qwen4StepView& view,
        const Qwen4ContextViews& ctx_views, const Tensor& norm_h, const Tensor& mtp_cond,
        const Tensor& dflash_cap, const VisionEmbeddings* vis_hist,
        const ops::RaggedBatchView* dflash_batch_override = nullptr,
        std::span<const std::int32_t> dflash_cu_override  = {});

    // Batched Decode (decode.cpp)
    [[nodiscard]] BatchedStepBinding pack_batched_step(const GpuStepContext& ctx,
                                                       const EnvelopeSyncInfo& si, bool is_spec);
    void run_decode_post_trunk_state(const BatchedStepBinding& b,
                                     const Tensor& tok_b, const Tensor& norm_b,
                                     const Tensor& mtp_cond, const Tensor& dflash_cap,
                                     WorkspaceArena& ws, const ExecutionView& exec);
    void run_decode_split_head(const EnvelopeSyncInfo& si, const BatchedStepBinding& b,
                               WorkspaceArena& ws, const ExecutionView& exec);
    StepSubmitStatus finish_decode_after_body(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                              const BatchedStepBinding& b);
    StepSubmitStatus execute_batched_step(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);

    // Speculative Verify + 4/64 Dual-Boundary Checkpoints (speculative.cpp)
    void run_spec_proposal_stage(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                 WorkspaceArena& ws, const ExecutionView& exec);
    void run_spec_prepare_inputs(const BatchedStepBinding& b, const ExecutionView& exec);
    void run_spec_target_unified(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                 WorkspaceArena& ws, const ExecutionView& exec);
    void run_spec_target_prefix(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                ResidualContinuation& cont, WorkspaceArena& ws,
                                const ExecutionView& exec);
    void run_spec_target_suffix(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                ResidualContinuation& cont, const Tensor& embedding,
                                WorkspaceArena& ws, const ExecutionView& exec);
    void run_spec_decision_stage(const BatchedStepBinding& b, WorkspaceArena& ws,
                                 const ExecutionView& exec, bool capture_verify_head_only = false);
    StepSubmitStatus finish_spec_after_target(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                              const BatchedStepBinding& b);

    // GpuStepExecutor overrides
    mutable GpuStepFailure comm_failure{UINT32_MAX, {}};
    [[nodiscard]] const GpuStepFailure* unrecoverable_error() const noexcept override;
    StepSubmitStatus execute_step(const GpuStepContext& ctx) override;
    StepSubmitStatus poll_step_progress(const GpuStepContext& ctx) override;
    void on_cancel_step(std::uint32_t flight_slot) noexcept override;
    [[nodiscard]] bool is_step_retired(std::uint32_t flight_slot) const noexcept override;
    [[nodiscard]] std::optional<model::DecisionNeeded>
    poll_decision(const model::StepCommand& command, std::uint64_t now_ns) override;
    StepSubmitStatus on_decision_batch(const GpuDecisionContext& ctx) override;
    std::vector<model::SequenceStepOutput> decode_outputs(const model::StepCommand& cmd,
                                                          ConstMemorySpan staging) override;
    void on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) override;
};

struct Qwen4InstanceState {
    model::ModelLoadOptions config;
    comm::CommSelectionPolicy comm_policy = comm::CommSelectionPolicy::auto_select();
    ops::EpWireFormat ep_wire_format      = ops::EpWireFormat::Bf16;
    bool offload_moe                      = false;
    std::int32_t max_active_seqs          = 0;
    std::int32_t max_graph_batch          = 1;
    std::int32_t max_step_tokens          = 1;
    std::uint32_t public_vocab_size       = 0;
    Qwen4Config model_cfg;
    model::ExecutionTopology topo;
    DeviceContext dev_ctx;
    Qwen4ContextLayout ctx_layout;
    Qwen4Weights weights;
    std::shared_ptr<const text::Tokenizer> tok;

    // 3-Tier PLE state
    std::optional<ple::LookupParameters> ple_params;
    ple::PleDeviceShardAssignment ple_device_assignment{};
    ple::PleNodeSharingInfo ple_node_sharing{};
    ple::ResolvedPlacement ple_placement = ple::ResolvedPlacement::Device;
    std::unique_ptr<ple::HostTable> ple_host_table;
    std::unique_ptr<ple::DiskTable> ple_disk_table;
    std::unique_ptr<ple::PleDriver> ple_driver;

    std::shared_ptr<std::atomic<bool>> comm_stop = std::make_shared<std::atomic<bool>>(false);
    std::vector<std::unique_ptr<comm::CollectiveGroup>> comm_groups;
    std::vector<std::vector<model::RankId>> comm_group_members;
    comm::CollectiveGroup* pp_prev_group = nullptr;
    comm::CollectiveGroup* pp_next_group = nullptr;
    std::unique_ptr<comm::PpStageLink> pp_prev_link;
    std::unique_ptr<comm::PpStageLink> pp_next_link;
    std::unique_ptr<common::StageProgramRuntime> stage_rt;
    std::optional<ExecutionView> pipeline_exec_storage;

    std::vector<ExpertBankSource> offload_sources;
    std::unique_ptr<ExpertCache> expert_cache;
    std::vector<std::unique_ptr<comm::MoeBackend>> moe_pool;
    common::EplbModelHost eplb_host;
    ParallelCommBindings comm_bindings{};

    std::unique_ptr<Qwen4TextExecutor> text_exec;
    std::unique_ptr<Qwen4MtpExecutor> mtp_exec;
    std::unique_ptr<common::dflash::DFlashExecutor> dflash_exec;
    common::dflash::DFlashPpRelayPlan dflash_relay{};
    std::unique_ptr<common::CoupledVocabExecutor> vocab_exec;
    VisionItemStore vision_store;
    vision::VisionPoolPlan vision_pool_plan{};
    DeviceBuffer vision_output_dev;
    std::optional<vision::VisionOutputPool> vision_output_pool;
    std::optional<qwen::vision::VisionStagingRing> vision_staging_ring;
    std::unique_ptr<Qwen4VisionRunner> vision_runner;
    std::vector<PinnedHostBuffer> slot_vision_cols_pinned;
    common::DecodeGraphSuite graph_suite;

    std::uint32_t max_flight_slots = 4U;
    DeviceBuffer aux_dev;
    FixedAuxPool aux_pool;
    DeviceBuffer ws_dev;
    WorkspaceArena ws_arena;
    Qwen4ReplayLayout replay_layout{};
    DeviceBuffer replay_backing;
    DeviceBuffer last_tokens_dev;
    DeviceBuffer token_counts_dev;
    std::optional<common::PenaltySeedStaging> penalty_seeds;
    std::vector<bool> row_penalties_zeroed;
    std::unique_ptr<Qwen4StepMeta> step_meta;
    DeviceBuffer graph_scratch_dev;
    ArenaBacking zone3_device_arena;
    std::optional<ArenaBacking> zone3_host_arena;
    std::optional<StartupMemoryPlanner> mem_planner;
    DeviceMemorySnapshot post_zone3_snap{};
    std::size_t warmup_scratch_bytes = 0;
    std::uint32_t model_max_pos      = 0;
    common::ContextCapacitySummary capacity_summary{};
    std::uint32_t effective_max_context_tokens = 0;

    std::unique_ptr<Qwen4StepExecutor> step_executor;
    std::unique_ptr<comm::PdTransferHub> pd_hub;
    std::unique_ptr<GpuExecutionBackend> gpu_backend;
    std::shared_ptr<model::MultimodalPreprocessor> mm_preprocessor;
    model::ModelRuntimeDescriptor runtime_desc{};

    [[nodiscard]] common::GraphCapturePolicy graph_policy(model::NgramPlacement placement) const {
        return {
            .zero_source_dflash_proposal = true,
            .ngram_placement             = placement,
            .has_ngram_table             = model_cfg.text.ple.has_value(),
        };
    }

    [[nodiscard]] std::size_t ple_dflash_buffer_bytes(bool split_ple) const noexcept;

    explicit Qwen4InstanceState(model::ModelLoadOptions opt);
    ~Qwen4InstanceState();

    void init_comm_groups();
    void init_ple_device_group();
    void init_expert_cache(std::size_t capacity_bytes);
    void init_moe_backends(std::int32_t max_tok, bool offload_moe_flag);
    void build_runtime_descriptor(std::uint32_t max_seqs);
    [[nodiscard]] model::ModelWarmupReport warmup_once(const model::ModelWarmupOptions& opts,
                                                       const common::GraphCapturePlan& graphs);
    [[nodiscard]] model::ModelWarmupReport warmup(const model::ModelWarmupOptions& opts);
};

} // namespace ninfer::models::qwen4
