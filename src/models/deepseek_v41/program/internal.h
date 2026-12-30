#pragma once

#include "common/coupled_vocab.h"
#include "common/decode_graph_suite.h"
#include "common/eplb_host.h"
#include "common/memory_setup.h"
#include "common/ngram/device_staging.h"
#include "common/ngram/driver.h"
#include "common/ngram/placement.h"
#include "common/ngram/table.h"
#include "common/stage_program.h"
#include "common/step_meta.h"
#include "common/vision/output_pool.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/context_schema.h"
#include "deepseek_v41/engram_hasher.h"
#include "deepseek_v41/execution/comm_bindings.h"
#include "deepseek_v41/execution/dspark.h"
#include "deepseek_v41/execution/text.h"
#include "deepseek_v41/program/step_meta.h"
#include "deepseek_v41/vision/encoder.h"
#include "deepseek_v41/vision/runner.h"
#include "deepseek_v41/weights.h"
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
#include "ninfer/ops/attention/csa2.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/text/tokenizer.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::models::deepseek_v41 {

using common::align_up;
using common::analyze_envelope_sync;
using common::EnvelopeSyncInfo;
using common::is_ragged_step;
using common::kMaxTopLogprobs;
using common::OutputStagingLayout;

struct DeepSeekV41InstanceState;

struct BatchedStepBinding {
    common::SamplingStage sampling_stage{};
    common::SamplingDecisions decisions{};
    bool is_zero_src                         = false;
    bool is_spec                             = false;
    bool any_lp                              = false;
    std::int32_t max_top_lp_k                = 0;
    bool any_spec_grammar                    = false;
    bool split_head_decision                 = false;
    bool use_graph                           = false;
    bool inline_decision                     = false;
    std::int32_t B_act                       = 0;
    std::int32_t B                           = 1;
    std::int32_t W                           = 1;
    std::int32_t H                           = 0;
    std::int32_t T                         = 1;
    std::int32_t collective_slot_tokens    = 0;
    std::int32_t encoder_domain_max_tokens = 0;
    std::int32_t decoder_domain_max_tokens = 0;
    comm::MoeRegime moe_regime             = comm::MoeRegime::Decode;

    DeepSeekV41StepView view{};
    DeepSeekV41ContextViews ctx_views{};
    Tensor ltok_t;
};

struct PendingDecisionState {
    bool active                = false;
    model::StepId step_id      = 0;
    model::DecisionStage stage = model::DecisionStage::HeadSampling;
    BatchedStepBinding binding{};
    EnvelopeSyncInfo sync_info{};
};

enum class PendingEngramPhase : std::uint8_t {
    None = 0,
    WaitingSlotRagged,
    RaggedNextSeg,
    WaitingSlotDecode,
    WaitingBothDecode,
    DecodeNextSeg,
    WaitingSlotSpec,
    WaitingBothSpec,
    SpecNextSeg,
};

struct PendingEngramState {
    PendingEngramPhase phase = PendingEngramPhase::None;
    model::StepId step_id    = 0;
    EnvelopeSyncInfo si{};

    // Saved inputs for retrying begin_* after slot backpressure
    std::vector<std::uint32_t> seg_offsets;
    std::vector<TokenId> history;
    std::vector<TokenId> flat_ids;
    std::vector<std::uint32_t> valid_cols;
    std::vector<std::uint8_t> active_mask;
    bool any_gpu_prev  = false;
    bool single_graph  = false;

    // Ragged continuation context
    DeepSeekV41StepView ragged_view{};
    DeepSeekV41ContextViews ragged_ctx{};
    std::int32_t ragged_n           = 0;
    std::int32_t ragged_slot_tokens = 0;
    std::int32_t ragged_enc_dom_max = 0;
    std::int32_t ragged_dec_dom_max = 0;
    bool ragged_pcp_split           = false;
    bool ragged_has_vision          = false;
    DeepSeekVisionChunk ragged_vision_saved{};

    // Batched continuation context
    BatchedStepBinding binding{};
    ResidualContinuation cont{};
    std::array<Tensor, 2> staged_layers{};
    std::size_t next_seg = 0;
    bool layer0_consumed = false;
    bool layer1_consumed = false;
};

struct DeepSeekV41StepExecutor final : public GpuStepExecutor {
    DeepSeekV41InstanceState& st;

    // Fixed CUDA-Graph-safe device tensors backed by st.graph_scratch_dev.
    Tensor g_resolved_tok;
    Tensor g_norm_h;
    Tensor g_dspark_cap; // BF16 [nt * H, T]
    Tensor g_pp_res_in;  // BF16 [S * H, T]
    Tensor g_pp_pre_in;  // FP32 [S, T]
    Tensor g_pp_res_out; // BF16 [S * H, T]
    Tensor g_pp_pre_out; // FP32 [S, T]
    Tensor g_out_tokens;
    Tensor g_sampled_logprobs;
    Tensor g_top_token_ids;
    Tensor g_top_logprobs;
    Tensor g_drafts;           // I32 [5, B]
    Tensor g_proposal_ids;     // I32 [20, 5, B]
    Tensor g_proposal_probs;   // FP32 [20, 5, B]
    Tensor g_verify_ids;       // I32 [W, B]
    Tensor g_verify_pos;       // I32 [W, B]
    Tensor g_licensed_tokens;  // I32 [W, B]
    Tensor g_licensed_counts;  // I32 [B]
    Tensor g_commit_col;       // I32 [B]
    Tensor g_accept_cnt;       // I32 [B]

    // Fixed-address Engram staged views (backed by st.engram_staged_dev, Graph-safe across flight slots).
    std::array<Tensor, 2> g_engram_staged{};

    std::uint32_t local_cp_rank  = 0;
    std::uint32_t local_cp_size  = 1;
    std::uint32_t vtp_replicas   = 1;
    std::int32_t max_active_seqs = 0;
    CompletionEvent pp_ctrl_ev_a;
    CompletionEvent pp_ctrl_ev_b;
    std::vector<bool> slot_had_output;
    std::vector<OutputStagingLayout> slot_output_layout;
    std::vector<PendingDecisionState> pending_decisions;
    std::vector<PendingEngramState> pending_engram;
    std::vector<PinnedHostBuffer> slot_draft_readback_pinned;
    std::vector<PinnedHostBuffer> slot_ragged_samp_pinned;
    std::vector<CompletionEvent> proposal_ready_events;
    mutable GpuStepFailure async_failure_{UINT32_MAX, {}};

    explicit DeepSeekV41StepExecutor(DeepSeekV41InstanceState& state);
    ~DeepSeekV41StepExecutor() override = default;

    [[nodiscard]] static std::size_t
    required_graph_scratch_bytes(const DeepSeekV41Config& cfg, std::int32_t max_graph_b,
                                 std::int32_t max_w, bool enable_dspark, bool enable_pp);

    void bind_graph_scratch();
    [[nodiscard]] ResidualContinuation bind_engram_continuation(std::int32_t tokens) const;
    [[nodiscard]] Tensor stage_engram_layer(std::size_t layer_slot,
                                            const common::ngram::LayerView& view,
                                            std::int32_t tokens, const ExecutionView& exec);
    [[nodiscard]] std::vector<ops::Csa2TempSwaBuffer> bind_verify_swa_bank(std::int32_t width,
                                                                           std::int32_t batch) const;
    [[nodiscard]] MemorySpan arena_span(const ArenaBacking& a) const noexcept;
    [[nodiscard]] bool is_token_authority() const noexcept;
    [[nodiscard]] EnvelopeSyncInfo analyze_envelope(const GpuStepContext& ctx) const noexcept;
    [[nodiscard]] bool use_single_engram_graph(std::int32_t tokens) const noexcept;
    void pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec);
    [[nodiscard]] ops::LogprobOutputs
    make_batched_logprob_outputs(std::int32_t B, std::int32_t W, bool enabled,
                                 std::int32_t top_lp_k = kMaxTopLogprobs) const;
    void enqueue_batched_output_d2h(std::uint32_t flight_slot, const BatchedStepBinding& b,
                                    MemorySpan staging, const ExecutionView& exec);

    // Prefill / MixedPacked (prefill.cpp)
    void execute_zero_source_non_spec(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    StepSubmitStatus execute_ragged(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    StepSubmitStatus finish_ragged_after_trunk(const GpuStepContext& ctx,
                                               const EnvelopeSyncInfo& si,
                                               const DeepSeekV41StepView& view,
                                               const DeepSeekV41ContextViews& ctx_views,
                                               const Tensor& norm_h, const Tensor& dspark_cap);

    // Batched Decode (decode.cpp)
    [[nodiscard]] BatchedStepBinding pack_batched_step(const GpuStepContext& ctx,
                                                       const EnvelopeSyncInfo& si, bool is_spec);
    void run_decode_post_trunk_state(const BatchedStepBinding& b, const Tensor& dspark_cap,
                                     WorkspaceArena& ws, const ExecutionView& exec);
    void run_decode_split_head(const EnvelopeSyncInfo& si, const BatchedStepBinding& b,
                               WorkspaceArena& ws, const ExecutionView& exec);
    StepSubmitStatus finish_decode_after_body(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                              const BatchedStepBinding& b);
    StepSubmitStatus execute_batched_step(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);

    // Speculative Verify (DSpark 3L + 5-step Markov + Exact accept) (speculative.cpp)
    void run_spec_proposal_stage(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                 WorkspaceArena& ws, const ExecutionView& exec);
    void run_spec_prepare_inputs(const BatchedStepBinding& b, const ExecutionView& exec);
    void run_spec_target_unified(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                 const std::array<Tensor, 2>& engram_staged, WorkspaceArena& ws,
                                 const ExecutionView& exec);
    void run_spec_target_segment(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                 std::size_t seg_idx, std::uint32_t engram_slot,
                                 const Tensor& engram_staged, const ResidualContinuation* cont_in,
                                 ResidualContinuation* cont_out, WorkspaceArena& ws,
                                 const ExecutionView& exec);
    void run_spec_decision_stage(const BatchedStepBinding& b, WorkspaceArena& ws,
                                 const ExecutionView& exec, bool inline_head = false);
    StepSubmitStatus finish_spec_after_target(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                              const BatchedStepBinding& b);

    // GpuStepExecutor overrides
    [[nodiscard]] const GpuStepFailure* unrecoverable_error() const noexcept override;
    [[nodiscard]] bool is_step_retired(std::uint32_t flight_slot) const noexcept override;
    StepSubmitStatus execute_step(const GpuStepContext& ctx) override;
    StepSubmitStatus poll_step_progress(const GpuStepContext& ctx) override;
    void on_cancel_step(std::uint32_t flight_slot) noexcept override;
    [[nodiscard]] std::optional<model::DecisionNeeded>
    poll_decision(const model::StepCommand& command, std::uint64_t now_ns) override;
    StepSubmitStatus on_decision_batch(const GpuDecisionContext& ctx) override;
    std::vector<model::SequenceStepOutput> decode_outputs(const model::StepCommand& cmd,
                                                          ConstMemorySpan staging) override;
};

struct DeepSeekV41InstanceState {
    model::ModelLoadOptions config;
    comm::CommSelectionPolicy comm_policy = comm::CommSelectionPolicy::auto_select();
    ops::EpWireFormat ep_wire_format      = ops::EpWireFormat::Bf16;
    std::int32_t max_active_seqs          = 0;
    std::int32_t max_graph_batch          = 1;
    std::int32_t max_step_tokens          = 1;
    std::uint32_t public_vocab_size       = 0;
    DeepSeekV41Config model_cfg;
    model::ExecutionTopology topo;
    DeviceContext dev_ctx;
    DeepSeekV41ContextLayout ctx_layout;
    std::unique_ptr<DeepSeekV41Weights> weights;
    std::shared_ptr<const text::Tokenizer> tok;

    // Unified common/ngram Engram pipeline (Device / Host / Disk).
    bool owns_engram_layers                         = false;
    std::vector<std::uint32_t> owned_engram_slots;
    model::NgramPlacement resolved_engram_placement = model::NgramPlacement::Auto;
    std::string engram_format_name                  = "none";
    std::size_t engram_table_bytes                  = 0;
    bool engram_column_sharded                      = false;
    bool has_full_dspark                            = false;
    std::unique_ptr<DeepSeekEngramHasher> engram_hasher;
    std::unique_ptr<common::ngram::RowTable> engram_table;
    std::unique_ptr<common::ngram::DeviceStaging> engram_staging;
    std::unique_ptr<common::ngram::NgramDriver> engram_driver;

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

    std::unique_ptr<DeepSeekV41TextExecutor> text_exec;
    std::unique_ptr<DeepSeekV41DsparkExecutor> dspark_exec;
    std::unique_ptr<common::CoupledVocabExecutor> vocab_exec;
    std::unique_ptr<common::CoupledVocabExecutor> proposal_vocab_exec;

    // Vision producer + pool + runner (only (pp=0, tp=0, pcp=0) owns ViT+Aligner & pool).
    vision::VisionItemStore vision_store;
    models::vision::VisionPoolPlan vision_pool_plan{};
    DeviceBuffer vision_output_dev;
    std::optional<models::vision::VisionOutputPool> vision_output_pool;
    std::optional<VisionStagingRing> vision_staging_ring;
    std::unique_ptr<DeepSeekVisionRunner> vision_runner;
    std::vector<PinnedHostBuffer> slot_vision_cols_pinned;

    common::DecodeGraphSuite graph_suite;
    common::GraphCapturePlan graph_capture_plan;

    std::uint32_t max_flight_slots = 4U;
    DeviceBuffer aux_dev;
    FixedAuxPool aux_pool;
    DeviceBuffer ws_dev;
    WorkspaceArena ws_arena;
    DeviceBuffer last_tokens_dev;
    common::VtpPeerTopology vtp_peers;
    std::optional<common::ShardedPenaltyState> penalties;
    std::unique_ptr<DeepSeekV41StepMeta> step_meta;
    DeviceBuffer graph_scratch_dev;
    // Fixed-address Zone-2 step-executor buffers accounted BEFORE Zone 3 planning (F-09 / F-15).
    DeviceBuffer engram_cont_dev;
    DeviceBuffer engram_staged_dev;
    DeviceBuffer engram_ag_scratch_dev;
    DeviceBuffer verify_temp_swa_dev;
    DeviceBuffer pcp_skip_swa_floor_dev;
    ArenaBacking zone3_device_arena;
    std::optional<ArenaBacking> zone3_host_arena;
    std::optional<StartupMemoryPlanner> mem_planner;
    DeviceMemorySnapshot post_zone3_snap{};
    std::size_t warmup_scratch_bytes           = 0;
    std::uint32_t model_max_pos                = 0;
    common::ContextCapacitySummary capacity_summary{};
    std::uint32_t effective_max_context_tokens = 0;

    std::unique_ptr<DeepSeekV41StepExecutor> step_executor;
    std::unique_ptr<comm::PdTransferHub> pd_hub;
    std::unique_ptr<GpuExecutionBackend> gpu_backend;
    std::shared_ptr<model::MultimodalPreprocessor> mm_preprocessor;
    model::ModelRuntimeDescriptor runtime_desc{};

    [[nodiscard]] bool inline_spec_decision() const noexcept {
        return (dev_ctx.properties().prefer_eager_light_heads ||
                vtp_peers.distinct_dp_ranks.size() > 1U) &&
               config.speculative == model::SpeculativeKind::DSpark &&
               topo.rank(config.rank).pp.size == 1U;
    }

    [[nodiscard]] std::uint32_t engram_segments(model::StageLayerRange stage) const noexcept {
        std::uint32_t segments = 1U;
        for (const auto lid : model_cfg.text.engram.layer_ids) {
            if (stage.begin < lid && lid < stage.end) ++segments;
        }
        return segments;
    }

    [[nodiscard]] common::GraphCapturePolicy
    graph_policy(model::NgramPlacement placement) const noexcept {
        // Use the same worst-case split on every rank when selecting the bucket grid.
        const auto& stages = topo.config.stage_layers;
        auto split_segs =
            stages.empty() ? engram_segments({0U, model_cfg.text.num_hidden_layers}) : 1U;
        for (const auto stage : stages) {
            split_segs = std::max(split_segs, engram_segments(stage));
        }
        return common::GraphCapturePolicy{
            .segmented_offload         = false,
            .zero_source_vocab_verify  = true,
            .zero_source_ep_mtp_head   = false,
            .zero_source_vtp_proposal  = has_full_dspark,
            .zero_source_ep_proposal   = has_full_dspark,
            .inline_spec_decision      = inline_spec_decision(),
            .proposal_requires_head    = true,
            .pipeline_unified_decision = true,
            .inline_host_verify        = true,
            .ngram_placement           = placement,
            .has_ngram_table           = model_cfg.text.engram.present,
            .ngram_split_segments      = split_segs,
        };
    }

    explicit DeepSeekV41InstanceState(model::ModelLoadOptions opt);
    ~DeepSeekV41InstanceState();

    void init_comm_groups();
    void init_moe_backends(std::int32_t max_tok);
    void build_runtime_descriptor(std::uint32_t max_seqs);
    [[nodiscard]] model::ModelWarmupReport warmup_once(const model::ModelWarmupOptions& opts,
                                                       const common::GraphCapturePlan& graphs);
    [[nodiscard]] model::ModelWarmupReport warmup(const model::ModelWarmupOptions& opts);
};

} // namespace ninfer::models::deepseek_v41
