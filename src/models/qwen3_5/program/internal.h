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

inline constexpr std::int32_t kMaxGraphWidth = 8;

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

struct StepMetaLayout {
    std::size_t tokens_off          = 0;
    std::size_t positions_off       = 0;
    std::size_t prev_pos_off        = 0;
    std::size_t table_rows_off      = 0;
    std::size_t live_rows_off       = 0;
    std::size_t use_gpu_prev_off    = 0;
    std::size_t extents_off         = 0;
    std::size_t valid_cols_off      = 0;
    std::size_t state_src_off       = 0;
    std::size_t state_dst_off       = 0;
    std::size_t emb_enabled_off     = 0;
    std::size_t sampling_cfgs_off   = 0;
    std::size_t grammar_masks_off   = 0;
    std::size_t total_bytes         = 0;
    std::size_t header_bytes        = 0;
    std::int32_t max_batch          = 0;
    std::int32_t max_w              = 0;
    std::int32_t mask_words         = 0;

    static StepMetaLayout build(std::int32_t max_b, std::int32_t max_width,
                                std::int32_t vocab_size);
};

struct EnvelopeSyncInfo {
    bool coupled               = false;
    bool domain_is_spec        = false;
    bool domain_any_ms         = false;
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
    bool is_zero_src   = false;
    bool is_spec       = false;
    bool any_ms        = false;
    bool use_graph     = false;
    std::int32_t B_act = 0;
    std::int32_t B     = 1;
    std::int32_t W     = 1;
    std::int32_t H     = 0;
    std::int32_t T     = 1;
    common::DecodeGraphKey gkey{};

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
};

struct Qwen35StepExecutor final : public GpuStepExecutor {
    Qwen35InstanceState& st;

    Tensor g_resolved_tok;
    Tensor g_norm_h;
    Tensor g_raw_h;
    Tensor g_dflash_cap;
    Tensor g_out_tokens;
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

    std::uint32_t local_cp_rank  = 0;
    std::uint32_t local_cp_size  = 1;
    std::uint32_t vtp_replicas   = 1;
    std::int32_t max_active_seqs = 0;
    CompletionEvent pp_ctrl_ev_a;
    CompletionEvent pp_ctrl_ev_b;
    std::vector<bool> slot_had_output;

    explicit Qwen35StepExecutor(Qwen35InstanceState& state);

    [[nodiscard]] static std::size_t
    required_graph_scratch_bytes(const Qwen35Config& cfg, std::int32_t max_b, std::int32_t max_w,
                                 bool enable_mtp, bool enable_dflash);

    void bind_graph_scratch();
    [[nodiscard]] MemorySpan arena_span(const ArenaBacking& a) const noexcept;
    [[nodiscard]] Tensor meta_tensor(std::size_t off, DType dt,
                                     std::initializer_list<std::int32_t> dims) const;
    [[nodiscard]] EnvelopeSyncInfo analyze_envelope(const GpuStepContext& ctx) const noexcept;
    void pp_ctrl_broadcast_backward(Tensor& t, const ExecutionView& compute_exec);
    void pp_ctrl_broadcast_forward(Tensor& t, const ExecutionView& compute_exec);
    [[nodiscard]] ops::SamplingConfig build_row_sampling(const model::SequenceStepWork& w,
                                                         std::int32_t batch_idx,
                                                         std::int32_t width, bool& any_pen,
                                                         bool& any_ms, const ExecutionView& exec);

    void execute_zero_source_non_spec(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    [[nodiscard]] VisionPrefillArtifacts
    prepare_vision_and_mrope(const GpuStepContext& ctx,
                             const std::vector<std::size_t>& active_indices,
                             const std::vector<std::int32_t>& h_cu, std::int32_t S, std::int32_t N,
                             std::int32_t H, bool any_mrope, bool adp_zero_local, bool use_adp);
    bool execute_prefill(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);
    bool execute_adp_decode(const GpuStepContext& ctx);
    bool execute_adp_spec_decode(const GpuStepContext& ctx);
    [[nodiscard]] BatchedStepBinding pack_batched_step(const GpuStepContext& ctx,
                                                       const EnvelopeSyncInfo& si, bool is_spec);
    void run_decode_body(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                         const BatchedStepBinding& b);
    void run_speculative_verify_body(const GpuStepContext& ctx, const EnvelopeSyncInfo& si,
                                     const BatchedStepBinding& b);
    bool execute_batched_step(const GpuStepContext& ctx, const EnvelopeSyncInfo& si);

    bool execute_step(const GpuStepContext& ctx) override;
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
    std::int32_t max_active_seqs          = 0;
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
    std::vector<PinnedHostBuffer> slot_meta_pinned;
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
    void init_moe_backends(std::int32_t max_tok, bool offload_moe);
    void build_runtime_descriptor(std::uint32_t max_seqs);
    [[nodiscard]] model::ModelWarmupReport warmup(const model::ModelWarmupOptions& opts);
};

[[nodiscard]] std::unique_ptr<model::MultimodalPreprocessor>
make_qwen35_multimodal_preprocessor(const Qwen35Config& model_cfg,
                                    const Qwen35ContextLayout& ctx_layout,
                                    std::shared_ptr<const text::Tokenizer> tok,
                                    VisionItemStore& vision_store,
                                    std::size_t media_cache_bytes       = std::size_t{512} << 20,
                                    std::uint32_t max_vision_unit_tokens = 0U);

} // namespace ninfer::models::qwen3_5
