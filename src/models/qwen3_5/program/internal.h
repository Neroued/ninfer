#pragma once

#include "common/coupled_vocab.h"
#include "common/decode_graph_suite.h"
#include "common/qwen/vision/encoder.h"
#include "common/qwen/vision/preprocessor.h"
#include "common/stage_program.h"
#include "common/step_meta.h"
#include "common/memory_setup.h"
#include "common/vision/output_pool.h"
#include "qwen3_5/config.h"
#include "qwen3_5/context_schema.h"
#include "qwen3_5/execution/dflash.h"
#include "qwen3_5/execution/mtp.h"
#include "qwen3_5/execution/text.h"
#include "qwen3_5/weights.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/comm/moe.h"
#include "ninfer/comm/pipeline_link.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/expert_cache.h"
#include "ninfer/model/contract.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/model/registry.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/text/tokenizer.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::models::qwen3_5 {

using common::AdpSlotPlan;
using common::align_up;
using common::analyze_envelope_sync;
using common::compute_adp_slot_plan;
using common::EnvelopeSyncInfo;
using common::is_ragged_step;
using common::kMaxGraphWidth;
using common::kMaxTopLogprobs;
using common::OutputStagingLayout;
using common::RaggedGraphMetaLayout;
using common::StepMetaLayout;

// Local token partitions must agree on the column order before an expert reduction.
// The same layout drives backend preparation, workspace sizing and both FFN callers.
struct MoeTokenLayout {
    explicit MoeTokenLayout(const model::RankIdentity& rank, const ParallelCommBindings& comm);

    [[nodiscard]] int capacity(int max_tokens) const;
    [[nodiscard]] std::size_t workspace_bytes(int hidden, int max_tokens,
                                              std::size_t backend_bytes) const;
    void forward(const MoeFfnWeights& weights, ExpertBankId bank, const Tensor& norm, float epsilon,
                 comm::MoeBackend& backend, std::size_t backend_bytes, Tensor residual, int tokens,
                 int slot_tokens, ops::MoeTokenValidity validity, bool sp_active, bool replicated,
                 bool graph_capture, WorkspaceArena& ws, const ExecutionView& exec,
                 const std::uint32_t* active_tokens_dev = nullptr) const;

private:
    const model::RankIdentity& rank_;
    const ParallelCommBindings& comm_;
    bool gather_adp_;
    bool gather_sp_;
};

struct Qwen35InstanceState;

struct VisionHostEntry {
    std::shared_ptr<const qwen::vision::PreparedVisionItem> item;
    std::vector<std::int32_t> mrope_positions; // Axis-major [3, seq_len] (attached to first handle)
    std::uint32_t seq_len = 0;
};

class VisionItemStore {
public:
    VisionItemStore();

    // Inserts a batch of entries and returns an opaque RAII guard that erases all allocated
    // handles upon destruction (zero leak across prefix hits, cancellations, and rejections).
    std::shared_ptr<void> insert_batch(std::vector<VisionHostEntry> entries,
                                       std::vector<std::uint64_t>& out_handles);
    [[nodiscard]] std::shared_ptr<const VisionHostEntry> find(std::uint64_t handle) const;
    [[nodiscard]] std::size_t size() const;

private:
    struct State {
        mutable std::mutex mu;
        std::uint64_t next_handle = 1;
        std::unordered_map<std::uint64_t, std::shared_ptr<const VisionHostEntry>> entries;
    };
    std::shared_ptr<State> state_;
};

struct VisionPrefillArtifacts {
    std::vector<std::int32_t> h_pos_3d;
    Tensor vis_feats_t{};
    std::vector<std::int32_t> h_vis_cols;
};

// These outputs outlive the trunk and share the arena with each later prefill phase.
struct PrefillOutputs {
    Tensor norm, raw, captures;

    template <class Arena>
    static PrefillOutputs allocate(Arena& arena, std::int32_t hidden, std::int32_t tokens,
                                   bool sample, bool mtp, std::int32_t capture_layers) {
        PrefillOutputs out{};
        if (sample) { out.norm = arena.alloc_tensor(DType::BF16, {hidden, tokens}); }
        if (mtp) { out.raw = arena.alloc_tensor(DType::BF16, {hidden, tokens}); }
        if (capture_layers) {
            out.captures = arena.alloc_tensor(DType::BF16, {capture_layers * hidden, tokens});
        }
        return out;
    }
};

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
    std::int32_t B              = 1; // Non-ADP: padded batch; ADP: B_all_pad (= A * B_slot)
    std::int32_t B_slot         = 1; // Non-ADP: B; ADP: per-lane bucket
    std::int32_t W              = 1;
    std::int32_t H              = 0;
    std::int32_t T              = 1; // W * B
    std::int32_t collective_slot_tokens = 0;
    comm::MoeRegime moe_regime  = comm::MoeRegime::Decode;
    common::SamplingPathKind spath = common::SamplingPathKind::FastGreedy;
    const AdpSlotPlan* adp_plan         = nullptr; // borrowed from slot_adp_plan[flight_slot]

    Tensor d_host_tok;
    Tensor d_pos;
    Tensor d_ppos;
    Tensor d_rpos;
    Tensor d_prpos;
    Tensor d_rows;
    Tensor d_live;
    Tensor d_gpuprev;
    Tensor d_ext;
    Tensor d_vcol;
    Tensor d_sst;
    Tensor d_dst;
    Tensor d_emben;
    const ops::SamplingConfig* d_scfg = nullptr;
    ops::StateImageBatchView state_view{};
    ops::PagedKvTrackView main_kv{};
    ops::PagedKvTrackView mtp_kv{};
    std::optional<ops::PagedKvTrackView> df_full_kv;
    Tensor ltok_t;
    Tensor tcnt_t;

    // ADP local-lane zero-copy subviews ([adp_rank * B_slot .. +B_slot]):
    Tensor d_ltok;
    Tensor d_lpos;
    Tensor d_lppos;
    Tensor d_lrpos;
    Tensor d_lprpos;
    Tensor d_lrows;
    Tensor d_llive;
    Tensor d_lgpuprev;
    Tensor d_lext;
    Tensor d_lvcol;
    Tensor d_lsst;
    Tensor d_ldst;
    Tensor d_lemben;
    ops::StateImageBatchView state_view_loc{};
    std::span<const model::SpecCaptureTarget> spec_capture_targets{};
};

struct PendingDecisionState {
    bool active                 = false;
    model::StepId step_id       = 0;
    model::DecisionStage stage  = model::DecisionStage::HeadSampling;
    BatchedStepBinding binding{};
    EnvelopeSyncInfo sync_info{};
};

struct Qwen35StepExecutor final : public GpuStepExecutor {
    Qwen35InstanceState& st;

    Tensor g_resolved_tok;
    Tensor g_norm_h;
    Tensor g_raw_h;
    Tensor g_dflash_cap;
    Tensor g_dflash_cap_loc;
    Tensor g_adp_norm_loc;
    Tensor g_adp_mtp_norm_loc;
    Tensor g_pp_in;
    Tensor g_pp_out;
    Tensor g_out_tokens;
    Tensor g_sampled_logprobs;
    Tensor g_top_token_ids;
    Tensor g_top_logprobs;
    Tensor g_drafts;
    Tensor g_draft_step;
    Tensor g_verify_ids;
    Tensor g_verify_pos;
    Tensor g_verify_rpos;
    Tensor g_licensed_tokens;
    Tensor g_licensed_counts;
    Tensor g_commit_col;
    Tensor g_accept_cnt;
    Tensor g_mtp_prev_h;
    Tensor g_mtp_raw_a;
    Tensor g_mtp_raw_b;
    Tensor g_mtp_norm;
    Tensor g_mtp_pos_cur;
    Tensor g_mtp_rpos_cur;
    Tensor g_df2_cids;
    Tensor g_df2_pq;
    Tensor g_df2_conf;

    // RaggedBodyGraph fixed device tensors (only allocated when max_ragged_graph_tokens > 0)
    Tensor g_ragged_embed;
    Tensor g_ragged_norm;
    Tensor g_ragged_raw;
    Tensor g_ragged_dflash_cap;
    Tensor g_ragged_pp_in;
    Tensor g_ragged_pp_out;

    std::uint32_t local_cp_rank  = 0;
    std::uint32_t local_cp_size  = 1;
    std::uint32_t vtp_replicas   = 1;
    std::int32_t max_active_seqs = 0;
    CompletionEvent pp_ctrl_ev_a;
    CompletionEvent pp_ctrl_ev_b;
    std::vector<common::PenaltyRowRebuild> rebuilds_;
    std::vector<bool> slot_had_output;
    std::vector<OutputStagingLayout> slot_output_layout;
    std::vector<AdpSlotPlan> slot_adp_plan;
    std::vector<std::int32_t> adp_lane_counts;
    std::vector<PendingDecisionState> pending_decisions;
    std::unordered_map<common::DecodeGraphKey, comm::MoeBackend::OffloadStageState,
                       common::DecodeGraphKeyHash>
        offload_stages;
    bool suppress_ragged_graph       = false;
    bool warmup_capture_extra_heads  = false;
    std::uint32_t forced_adp_b_slot  = 0U;

    // P1-1: Reusable host scratch buffers for execute_ragged (0 heap allocs per steady-state step).
    struct RaggedHostScratch {
        std::vector<std::size_t> active_indices;
        std::vector<std::int32_t> adp_per_lane_n;
        std::vector<std::int32_t> per_lane_s;
        std::vector<std::int32_t> per_lane_mtp;
        std::vector<std::size_t> global_samp_work_idx;
        std::vector<std::int32_t> global_samp_owner;
        std::vector<std::int32_t> global_samp_local_ord;
        std::vector<std::int32_t> adp_gather_src_cols;
        std::vector<std::int32_t> h_tokens;
        std::vector<std::int32_t> h_pos_1d;
        std::vector<std::int32_t> h_cu;
        std::vector<std::int32_t> h_rows;
        std::vector<std::int64_t> h_src_st;
        std::vector<std::int64_t> h_dst_st;
        std::vector<std::int32_t> h_sample_cols;
        std::vector<std::int32_t> h_sample_rows;
        std::vector<std::int32_t> h_sample_pos;
        std::vector<std::int32_t> h_sample_live;
        std::vector<std::size_t> h_sample_work_idx;
        std::vector<std::int32_t> h_skip_first;
        std::vector<std::int32_t> h_prev_active;
        std::vector<std::int32_t> h_pair_cu;
        std::vector<std::int32_t> h_mtp_ones;
        std::vector<MtpVisionEmbeddings> mtp_vision;
        std::vector<std::int32_t> g_rows;
        std::vector<std::int32_t> g_pos;
        std::vector<std::int32_t> g_live;
        std::vector<std::int32_t> l_cu;
        std::vector<std::int32_t> l_rows;
        std::vector<std::int32_t> l_pos;
        std::vector<std::int64_t> l_sst;
        std::vector<std::int64_t> l_dst;
    } ragged_scratch;

    explicit Qwen35StepExecutor(Qwen35InstanceState& state);

    [[nodiscard]] static std::size_t
    required_graph_scratch_bytes(const Qwen35Config& cfg, std::int32_t max_graph_b,
                                 std::int32_t max_local_b, std::int32_t max_w, bool enable_mtp,
                                 bool enable_dflash, bool enable_pp, bool enable_adp,
                                 std::int32_t max_ragged_graph_tokens);

    void bind_graph_scratch();
    [[nodiscard]] MemorySpan arena_span(const ArenaBacking& a) const noexcept;
    [[nodiscard]] Tensor meta_tensor(std::size_t off, DType dt,
                                     std::initializer_list<std::int32_t> dims) const;
    [[nodiscard]] bool is_token_authority() const noexcept;
    [[nodiscard]] EnvelopeSyncInfo analyze_envelope(const GpuStepContext& ctx) noexcept;
    [[nodiscard]] const AdpSlotPlan& plan_adp_step(const model::StepCommand& cmd,
                                                   const EnvelopeSyncInfo& si);
    void pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec);

    void prepare_penalty_rows(std::span<const model::SequenceStepWork> rows,
                              std::uint32_t flight_slot, const ExecutionView& exec);

    // Builds per-row SamplingConfig (excluding compact grammar mask pointer, bound via pack_compact_grammar_masks).
    [[nodiscard]] ops::SamplingConfig build_row_sampling(const model::SequenceStepWork& w,
                                                         bool& any_pen, bool& any_ms, bool& any_lp,
                                                         std::int32_t& max_top_lp_k,
                                                         const ExecutionView& exec);

    // G-02: Compact shard-local grammar mask packer.
    // Packs ONLY active columns (cols_per_row) of constrained rows sliced to [shard_word_begin, shard_word_end)
    // contiguously into dst_pinned_words and sets scfg.mask.{words, stride, vocab_begin}.
    // Returns total uint32_t words written to dst_pinned_words (so H2D uploads ONLY words * 4 bytes!).
    [[nodiscard]] std::size_t pack_compact_grammar_mask_row(
        ops::SamplingConfig& scfg, std::span<const std::uint32_t> full_mask, std::int32_t active_cols,
        std::uint32_t* dst_pinned_words, std::size_t& compact_words_cursor,
        std::uint32_t mask_word_begin = 0U) const;

    [[nodiscard]] ops::LogprobOutputs make_batched_logprob_outputs(
        std::int32_t B, std::int32_t W, bool enabled,
        std::int32_t top_lp_k = kMaxTopLogprobs) const;
    void enqueue_batched_output_d2h(std::uint32_t flight_slot, const BatchedStepBinding& b,
                                    MemorySpan staging, const ExecutionView& exec);

    void execute_zero_source_non_spec(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    [[nodiscard]] VisionPrefillArtifacts prepare_vision_and_mrope(
        const GpuStepContext& ctx, const std::vector<std::size_t>& active_indices,
        const std::vector<std::int32_t>& h_cu, std::int32_t S, std::int32_t N, std::int32_t H,
        bool any_mrope, bool adp_zero_local, bool use_adp, std::int32_t graph_vision_capacity);
    StepSubmitStatus execute_ragged(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);

    [[nodiscard]] BatchedStepBinding pack_batched_step(const GpuStepContext& ctx,
                                                       const EnvelopeSyncInfo& si, bool is_spec);
    void run_decode_split_body(const model::StepCommand& cmd, const EnvelopeSyncInfo& si,
                               const BatchedStepBinding& b, WorkspaceArena& ws,
                               const ExecutionView& exec);
    void run_decode_split_head(const EnvelopeSyncInfo& si, const BatchedStepBinding& b,
                               WorkspaceArena& ws, const ExecutionView& exec);

    void run_spec_proposal_stage(const model::StepCommand& cmd, const BatchedStepBinding& b,
                                 WorkspaceArena& ws, const ExecutionView& exec);
    void run_spec_target_stage(const model::StepCommand& cmd, const BatchedStepBinding& b,
                               WorkspaceArena& ws, const ExecutionView& exec);
    [[nodiscard]] std::span<const model::SpecCaptureTarget>
    bind_capture_targets(const model::StepCommand& cmd);
    void capture_speculative_checkpoints(const BatchedStepBinding& b,
                                         const ops::LinearReplayRecordView* replay,
                                         const Tensor& raw, const Tensor& features,
                                         const Tensor& positions, WorkspaceArena& ws,
                                         const ExecutionView& exec);
    void run_spec_decision_stage(const BatchedStepBinding& b, WorkspaceArena& ws,
                                 const ExecutionView& exec, bool capture_verify_head_only = false);

    StepSubmitStatus run_batched_step_pipeline(const GpuStepContext& ctx,
                                               const EnvelopeSyncInfo& si,
                                               const BatchedStepBinding& b);
    StepSubmitStatus execute_batched_step(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);

    // Slot-aligned zero-alloc ADP > 1 execution (Decode, SplitHead, MTP, DFlash, 4-stage Grammar, Graph).
    [[nodiscard]] BatchedStepBinding pack_adp_batched_step(const GpuStepContext& ctx,
                                                           const EnvelopeSyncInfo& si,
                                                           bool is_spec);
    void run_adp_decode_body(const model::StepCommand& cmd, const EnvelopeSyncInfo& si,
                             const BatchedStepBinding& b, WorkspaceArena& ws,
                             const ExecutionView& exec);
    void run_adp_decode_head(const BatchedStepBinding& b, WorkspaceArena& ws,
                             const ExecutionView& exec);
    void run_adp_spec_proposal(const BatchedStepBinding& b, WorkspaceArena& ws,
                               const ExecutionView& exec);
    void run_adp_spec_target(const model::StepCommand& cmd, const BatchedStepBinding& b,
                             WorkspaceArena& ws, const ExecutionView& exec);
    void run_adp_spec_decision(const BatchedStepBinding& b, WorkspaceArena& ws,
                               const ExecutionView& exec, bool capture_verify_head_only = false);
    StepSubmitStatus execute_adp_batched_step(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                              bool is_spec);

    mutable GpuStepFailure comm_failure{UINT32_MAX, {}};
    [[nodiscard]] const GpuStepFailure* unrecoverable_error() const noexcept override;
    StepSubmitStatus execute_step(const GpuStepContext& ctx) override;
    [[nodiscard]] std::optional<model::DecisionNeeded>
    poll_decision(const model::StepCommand& command, std::uint64_t now_ns) override;
    StepSubmitStatus on_decision_batch(const GpuDecisionContext& ctx) override;
    std::vector<model::SequenceStepOutput> decode_outputs(const model::StepCommand& cmd,
                                                          ConstMemorySpan staging) override;
    void on_release_vision_keys(std::span<const Hash128> keys) override;
    void on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) override;
};

struct Qwen35InstanceState {
    model::ModelLoadOptions config;
    KvQuantMode kv_quant                  = KvQuantMode::Int8G64;
    comm::CommSelectionPolicy comm_policy = comm::CommSelectionPolicy::auto_select();
    ops::EpWireFormat ep_wire_format      = ops::EpWireFormat::Bf16;
    bool offload_moe                      = false;
    std::int32_t max_active_seqs          = 0;
    std::int32_t max_graph_batch          = 1;
    std::int32_t max_ragged_graph_tokens  = 0;
    Qwen35Config model_cfg;
    model::ExecutionTopology topo;
    DeviceContext dev_ctx;
    Qwen35ContextLayout ctx_layout;
    Qwen35Weights weights;
    std::shared_ptr<const text::Tokenizer> tok;

    std::shared_ptr<std::atomic<bool>> comm_stop = std::make_shared<std::atomic<bool>>(false);
    std::vector<std::unique_ptr<comm::CollectiveGroup>> comm_groups;
    std::unique_ptr<comm::PpStageLink> pp_prev_link;
    std::unique_ptr<comm::PpStageLink> pp_next_link;
    std::unique_ptr<common::StageProgramRuntime> stage_rt;
    std::optional<ExecutionView> pipeline_exec_storage;

    std::optional<StageExpertCache> expert_cache;
    std::vector<std::unique_ptr<comm::MoeBackend>> moe_pool;
    ParallelCommBindings comm_bindings{};

    std::unique_ptr<Qwen35TextExecutor> text_exec;
    std::unique_ptr<Qwen35MtpExecutor> mtp_exec;
    std::unique_ptr<common::dflash::DFlashExecutor> dflash_exec;
    std::unique_ptr<common::CoupledVocabExecutor> vocab_exec;
    std::unique_ptr<qwen::vision::QwenVisionEncoder> vision_encoder;
    VisionItemStore vision_store;
    vision::VisionPoolPlan vision_pool_plan{};
    DeviceBuffer vision_output_dev;
    std::optional<vision::VisionOutputPool> vision_output_pool;
    std::vector<PinnedHostBuffer> slot_vision_staging_pinned;
    common::DecodeGraphSuite graph_suite;

    std::uint32_t max_flight_slots = 4U;
    DeviceBuffer aux_dev;
    FixedAuxPool aux_pool;
    DeviceBuffer ws_dev;
    WorkspaceArena ws_arena;
    ops::LinearReplayRecordLayout replay_layout{};
    DeviceBuffer replay_backing;
    DeviceBuffer last_tokens_dev;
    DeviceBuffer token_counts_dev;
    std::vector<PinnedHostBuffer> slot_penalty_seed_pinned;
    std::vector<DeviceBuffer> slot_penalty_seed_dev;
    std::vector<bool> row_penalties_zeroed;
    StepMetaLayout meta_layout{};
    RaggedGraphMetaLayout ragged_graph_layout{};
    std::vector<PinnedHostBuffer> slot_meta_pinned;
    std::vector<PinnedHostBuffer> slot_decision_pinned;
    std::vector<PinnedHostBuffer> slot_draft_readback_pinned;
    std::vector<CompletionEvent> proposal_ready_events;
    DeviceBuffer fixed_meta_dev;
    DeviceBuffer graph_scratch_dev;
    DeviceBuffer ragged_meta_dev;
    DeviceBuffer ragged_mtp_previous_hidden; // Live across the captured text trunk
    std::vector<PinnedHostBuffer> slot_ragged_meta_pinned;
    ArenaBacking zone3_device_arena;
    std::optional<ArenaBacking> zone3_host_arena;
    std::optional<StartupMemoryPlanner> mem_planner;
    DeviceMemorySnapshot post_zone3_snap{};
    common::ContextCapacitySummary capacity_summary{};
    std::uint32_t effective_max_context_tokens = 0;

    std::unique_ptr<Qwen35StepExecutor> step_executor;
    std::unique_ptr<comm::PdTransferHub> pd_hub;
    std::unique_ptr<GpuExecutionBackend> gpu_backend;
    std::unique_ptr<model::MultimodalPreprocessor> mm_preprocessor;
    model::ModelRuntimeDescriptor runtime_desc{};

    explicit Qwen35InstanceState(model::ModelLoadOptions opt);
    ~Qwen35InstanceState();

    void init_comm_groups();
    void init_moe_backends(std::int32_t max_tok, bool offload_moe_flag);
    void build_runtime_descriptor(std::uint32_t max_seqs);
    [[nodiscard]] model::ModelWarmupReport warmup(const model::ModelWarmupOptions& opts);
};

[[nodiscard]] std::unique_ptr<model::MultimodalPreprocessor>
make_qwen35_multimodal_preprocessor(const Qwen35Config& model_cfg,
                                    const Qwen35ContextLayout& ctx_layout,
                                    std::shared_ptr<const text::Tokenizer> tok,
                                    VisionItemStore& vision_store,
                                    std::size_t media_cache_bytes        = std::size_t{512} << 20,
                                    std::uint32_t max_vision_unit_tokens = 0U);

} // namespace ninfer::models::qwen3_5
