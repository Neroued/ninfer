#pragma once

#include "common/coupled_vocab.h"
#include "common/decode_graph_suite.h"
#include "common/qwen/vision/encoder.h"
#include "common/qwen/vision/preprocessor.h"
#include "common/stage_program.h"
#include "common/vision/output_pool.h"
#include "qwen3_5/config.h"
#include "qwen3_5/context_schema.h"
#include "qwen3_5/execution/dflash.h"
#include "qwen3_5/execution/mtp.h"
#include "qwen3_5/execution/text.h"
#include "qwen3_5/weights.h"
#include "ninfer/comm/collective.h"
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

inline constexpr std::size_t align_up(std::size_t n, std::size_t a) noexcept {
    return (n + a - 1U) & ~(a - 1U);
}

inline constexpr std::int32_t kMaxGraphWidth    = 8;
inline constexpr std::int32_t kMaxTopLogprobs   = ops::kSamplerCandidateCap; // 20
inline constexpr std::int32_t kMaxAdpStackBatch = 512;

struct Qwen35InstanceState;

struct VisionHostEntry {
    std::shared_ptr<const qwen::vision::PreparedVisionItem> item;
    std::vector<std::int32_t> mrope_positions; // Axis-major [3, seq_len] (attached to first handle)
    std::uint32_t seq_len = 0;
};

class VisionItemStore {
public:
    std::uint64_t insert(VisionHostEntry entry);
    VisionHostEntry* find(std::uint64_t handle);
    void associate_sequence(context::SequenceId seq_id, std::uint64_t handle);
    void release_sequence(context::SequenceId seq_id);

private:
    std::mutex mu_;
    std::uint64_t next_handle_ = 1;
    std::unordered_map<std::uint64_t, VisionHostEntry> entries_;
    std::unordered_map<context::SequenceId, std::vector<std::uint64_t>> seq_handles_;
};

// Fixed per-step Device metadata layout.
// Body-immutable fields precede `decision_begin_off`; decision-mutable fields
// (live_rows, extents, valid_cols, sampling_cfgs, compact grammar_masks) sit contiguously
// from `decision_begin_off` so Phase 2 (`on_decision_batch`) updates everything in 1 async DMA.
struct StepMetaLayout {
    std::size_t tokens_off          = 0;
    std::size_t positions_off       = 0;
    std::size_t prev_pos_off        = 0;
    std::size_t table_rows_off      = 0;
    std::size_t use_gpu_prev_off    = 0;
    std::size_t state_src_off       = 0;
    std::size_t state_dst_off       = 0;
    std::size_t emb_enabled_off     = 0;
    std::size_t decision_begin_off  = 0;
    std::size_t live_rows_off       = 0;
    std::size_t extents_off         = 0;
    std::size_t valid_cols_off      = 0;
    std::size_t sampling_cfgs_off   = 0;
    std::size_t header_bytes        = 0;
    std::size_t grammar_masks_off   = 0;
    std::size_t total_bytes         = 0;
    std::size_t decision_bytes      = 0; // total_bytes - decision_begin_off
    std::int32_t max_batch          = 0;
    std::int32_t max_w              = 0;
    std::int32_t mask_words         = 0; // Full-vocab words: ceil(vocab / 32)
    std::int32_t shard_word_begin   = 0; // vocab_shard_begin / 32
    std::int32_t shard_mask_words   = 0; // Words covering local VTP shard
    std::int32_t shard_vocab_origin = 0; // shard_word_begin * 32

    static StepMetaLayout build(std::int32_t max_b, std::int32_t max_width,
                                std::int32_t vocab_size, std::int32_t vocab_shard_begin,
                                std::int32_t vocab_shard_rows);
};

// Fixed-offset region at offset 0 of `ragged_meta_dev` for RaggedBodyGraph captures.
struct RaggedGraphMetaLayout {
    std::int32_t max_tokens = 0;
    std::int32_t max_seqs   = 2; // Always >= 2 so causal_paged_attention enters general ragged path
    std::size_t p1d_off     = 0;
    std::size_t p3d_off     = 0;
    std::size_t cu_off      = 0;
    std::size_t row_off     = 0;
    std::size_t sst_off     = 0;
    std::size_t dst_off     = 0;
    std::size_t total_bytes = 0;

    static RaggedGraphMetaLayout build(std::int32_t max_graph_tokens, std::int32_t max_b);
};

// Deterministic binary layout inside `output_staging` shared by execute_* and decode_outputs.
struct OutputStagingLayout {
    std::int32_t rows       = 0;
    std::int32_t width      = 1;
    std::int32_t top_lp_k   = 0;
    bool has_counts         = false;
    bool has_logprobs       = false;
    std::size_t tok_off     = 0;
    std::size_t tok_bytes   = 0;
    std::size_t cnt_off     = 0;
    std::size_t cnt_bytes   = 0;
    std::size_t slp_off     = 0;
    std::size_t slp_bytes   = 0;
    std::size_t tid_off     = 0;
    std::size_t tid_bytes   = 0;
    std::size_t tlp_off     = 0;
    std::size_t tlp_bytes   = 0;
    std::size_t total_bytes = 0;

    static OutputStagingLayout compute(std::int32_t rows, std::int32_t width, bool has_counts,
                                       bool has_logprobs, std::int32_t top_lp_k) noexcept;
};

struct AdpSlotPlan {
    std::int32_t adp_size  = 1;
    std::int32_t adp_rank  = 0;
    std::int32_t B_all     = 0;
    std::int32_t B_slot    = 1;
    std::int32_t B_all_pad = 1;
    std::int32_t B_loc     = 0;
    std::array<std::int32_t, 64> per_lane{};
    std::array<std::int32_t, kMaxAdpStackBatch> work_to_slot{};
};

[[nodiscard]] bool is_ragged_step(const model::StepCommand& cmd) noexcept;

[[nodiscard]] AdpSlotPlan compute_adp_slot_plan(const model::StepCommand& cmd,
                                                std::uint32_t adp_size, std::uint32_t adp_rank,
                                                bool use_graph,
                                                std::span<const std::uint32_t> graph_buckets,
                                                std::uint32_t forced_b_slot = 0U) noexcept;

struct EnvelopeSyncInfo {
    bool coupled               = false;
    bool domain_is_spec        = false;
    bool domain_any_ms         = false;
    bool domain_any_lp         = false;
    std::int32_t max_tokens    = 0;
    std::int32_t max_batch     = 0;
    std::int32_t verify_w      = 1;
    std::int32_t max_samp      = 0;
    std::int32_t max_mtp_pairs = 0;
};

struct VisionPrefillArtifacts {
    std::vector<std::int32_t> h_pos_3d;
    Tensor vis_feats_t{};
    std::vector<std::int32_t> h_vis_cols;
};

struct BatchedStepBinding {
    bool is_zero_src            = false;
    bool is_spec                = false;
    bool any_pen                = false;
    bool any_ms                 = false;
    bool any_lp                 = false;
    bool any_spec_grammar       = false;
    bool split_head_decision    = false;
    bool use_graph              = false;
    bool is_adp                 = false;
    std::int32_t B_act          = 0;
    std::int32_t B              = 1; // Non-ADP: padded batch; ADP: B_all_pad (= A * B_slot)
    std::int32_t B_slot         = 1; // Non-ADP: B; ADP: per-lane bucket
    std::int32_t W              = 1;
    std::int32_t H              = 0;
    std::int32_t T              = 1; // W * B
    common::SamplingPathKind spath = common::SamplingPathKind::FastGreedy;
    AdpSlotPlan adp_plan{};

    Tensor d_host_tok;
    Tensor d_pos;
    Tensor d_ppos;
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
    ops::PagedKvTrackView df_full_kv{};
    const ops::PagedKvTrackView* df_full_ptr = nullptr;
    Tensor ltok_t;
    Tensor tcnt_t;

    // ADP local-lane zero-copy subviews ([adp_rank * B_slot .. +B_slot]):
    Tensor d_ltok;
    Tensor d_lpos;
    Tensor d_lppos;
    Tensor d_lrows;
    Tensor d_llive;
    Tensor d_lgpuprev;
    Tensor d_lext;
    Tensor d_lvcol;
    Tensor d_lsst;
    Tensor d_ldst;
    Tensor d_lemben;
    ops::StateImageBatchView state_view_loc{};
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
    Tensor g_licensed_tokens;
    Tensor g_licensed_counts;
    Tensor g_commit_col;
    Tensor g_accept_cnt;
    Tensor g_mtp_prev_h;
    Tensor g_mtp_raw_a;
    Tensor g_mtp_raw_b;
    Tensor g_mtp_norm;
    Tensor g_mtp_pos_cur;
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
    std::vector<bool> slot_had_output;
    std::vector<PendingDecisionState> pending_decisions;
    std::unordered_map<common::DecodeGraphKey, comm::MoeBackend::OffloadStageState,
                       common::DecodeGraphKeyHash>
        offload_stages;
    bool suppress_ragged_graph     = false;
    std::uint32_t forced_adp_b_slot = 0U;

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
    [[nodiscard]] EnvelopeSyncInfo analyze_envelope(const GpuStepContext& ctx) const noexcept;
    void pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec);
    void pp_ctrl_broadcast_forward(Tensor& t, const ExecutionView& compute_exec);

    // Builds per-row SamplingConfig (excluding compact grammar mask pointer, bound via pack_compact_grammar_masks).
    [[nodiscard]] ops::SamplingConfig build_row_sampling(const model::SequenceStepWork& w,
                                                         bool& any_pen, bool& any_ms, bool& any_lp,
                                                         const ExecutionView& exec);

    // G-02: Compact shard-local grammar mask packer.
    // Packs ONLY active columns (cols_per_row) of constrained rows sliced to [shard_word_begin, shard_word_end)
    // contiguously into dst_pinned_words and sets scfg.mask.{words, stride, vocab_begin}.
    // Returns total uint32_t words written to dst_pinned_words (so H2D uploads ONLY words * 4 bytes!).
    [[nodiscard]] std::size_t pack_compact_grammar_mask_row(
        ops::SamplingConfig& scfg, std::span<const std::uint32_t> full_mask, std::int32_t active_cols,
        std::uint32_t* dst_pinned_words, std::size_t& compact_words_cursor) const noexcept;

    [[nodiscard]] ops::LogprobOutputs make_batched_logprob_outputs(std::int32_t B, std::int32_t W,
                                                                   bool enabled) const;
    void enqueue_batched_output_d2h(const BatchedStepBinding& b, MemorySpan staging,
                                    const ExecutionView& exec) const;

    void execute_zero_source_non_spec(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    [[nodiscard]] VisionPrefillArtifacts
    prepare_vision_and_mrope(const GpuStepContext& ctx,
                             const std::vector<std::size_t>& active_indices,
                             const std::vector<std::int32_t>& h_cu, std::int32_t S, std::int32_t N,
                             std::int32_t H, bool any_mrope, bool adp_zero_local, bool use_adp);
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
    void run_spec_decision_stage(const BatchedStepBinding& b, WorkspaceArena& ws,
                                 const ExecutionView& exec);

    StepSubmitStatus execute_batched_step(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);

    // Slot-aligned zero-alloc ADP > 1 execution (Decode, SplitHead, MTP, DFlash, 4-stage Grammar, Graph).
    [[nodiscard]] BatchedStepBinding pack_adp_batched_step(const GpuStepContext& ctx, bool is_spec);
    void run_adp_decode_body(const model::StepCommand& cmd, const BatchedStepBinding& b,
                             WorkspaceArena& ws, const ExecutionView& exec);
    void run_adp_decode_head(const BatchedStepBinding& b, WorkspaceArena& ws,
                             const ExecutionView& exec);
    void run_adp_spec_proposal(const model::StepCommand& cmd, const BatchedStepBinding& b,
                               WorkspaceArena& ws, const ExecutionView& exec);
    void run_adp_spec_target(const model::StepCommand& cmd, const BatchedStepBinding& b,
                             WorkspaceArena& ws, const ExecutionView& exec);
    void run_adp_spec_decision(const BatchedStepBinding& b, WorkspaceArena& ws,
                               const ExecutionView& exec);
    StepSubmitStatus execute_adp_batched_step(const GpuStepContext& ctx, bool is_spec);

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

    std::vector<ExpertBankSource> offload_sources;
    std::unique_ptr<ExpertCache> expert_cache;
    std::vector<std::unique_ptr<comm::MoeBackend>> moe_pool;
    ParallelCommBindings comm_bindings{};

    std::unique_ptr<Qwen35TextExecutor> text_exec;
    std::unique_ptr<Qwen35MtpExecutor> mtp_exec;
    std::unique_ptr<Qwen35DFlashExecutor> dflash_exec;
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
    std::vector<PinnedHostBuffer> slot_ragged_meta_pinned;
    ArenaBacking zone3_device_arena;
    ThreeZoneMemoryBudget mem_budget{};

    std::unique_ptr<Qwen35StepExecutor> step_executor;
    std::unique_ptr<GpuExecutionBackend> gpu_backend;
    std::unique_ptr<model::MultimodalPreprocessor> mm_preprocessor;
    model::ModelRuntimeDescriptor runtime_desc{};
    std::uint32_t actual_kv_capacity_tokens = 0;

    explicit Qwen35InstanceState(model::ModelLoadOptions opt);
    ~Qwen35InstanceState();

    void init_comm_groups();
    void init_expert_cache();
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
