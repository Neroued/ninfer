#pragma once

#include "common/dflash/executor.h"
#include "common/stage_program.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/ops/attention/qsa.h"
#include "ninfer/ops/linear_attention/types.h"
#include "qwen4/context_schema.h"
#include "qwen4/weights.h"

#include <optional>
#include <vector>

namespace ninfer::models::qwen4 {

struct ParallelCommBindings {
    comm::CollectiveGroup* tp_group       = nullptr;
    comm::CollectiveGroup* pcp_group      = nullptr;
    comm::CollectiveGroup* sp_group       = nullptr;
    comm::CollectiveGroup* ep_group       = nullptr;
    comm::CollectiveGroup* etp_group      = nullptr;
    comm::CollectiveGroup* vtp_group      = nullptr;
    comm::CollectiveGroup* ple_group      = nullptr;
    common::StageProgramRuntime* stage_rt = nullptr;
    const ExecutionView* pipeline_exec    = nullptr;
    comm::MoeBackend* moe_backend         = nullptr;
    comm::MoeBackend* mtp_moe_backend     = nullptr;
    std::vector<comm::MoeBackend*> layer_moe_backends;
    std::vector<comm::MoeBackend*> layer_moe_decode_backends;
    std::vector<comm::MoeBackend*> layer_moe_prefill_backends;
    std::optional<ops::NgramHashParameters> ple_hash;

    [[nodiscard]] comm::MoeBackend* moe_backend_for_layer(std::size_t local_idx,
                                                          comm::MoeRegime regime) const;
};

// Borrowed from a slot that survives the asynchronous PLE handoff. No workspace
// view is kept across calls. Prefix publishes the combined, pre-PLE residual.
struct ResidualContinuation {
    Tensor residual;     // BF16 [H,4,M]
    Tensor prev_out;     // BF16 [H,M]
    Tensor prev_inj;     // FP32 [4,M]
    Tensor next_norm_in; // BF16 [H,4,M]

    [[nodiscard]] static std::size_t bytes(int hidden, int tokens);
    [[nodiscard]] static ResidualContinuation allocate(WorkspaceArena&, int hidden, int tokens);
};

// All planes (including fold metadata) live in the verify slot until the last
// checkpoint/commit reader retires. Columns start at zero in every row.
struct Qwen4ReplayRecords {
    ops::LinearReplayRecordView gdn;
    Tensor raw_keys, rope_positions; // [Di,W,B,Lq], [3,W,B,Lq]
    ops::PleConvRecordWindowView ple;
    Tensor base_positions, valid_columns, token_ids, offsets;

    [[nodiscard]] ops::QsaRawRecordWriteView qsa_layer(std::uint32_t layer) const;
};

struct Qwen4ReplayLayout {
    ops::LinearReplayRecordLayout gdn;
    LayoutRegion gdn_storage;
    TensorRegion raw_keys, rope_positions, ple_values;
    TensorRegion base_positions, valid_columns, token_ids, offsets;
    std::size_t total_bytes = 0;

    [[nodiscard]] Qwen4ReplayRecords bind(MemorySpan storage, int width, int batch) const;
};

[[nodiscard]] Qwen4ReplayLayout plan_qwen4_replay_records(const TextConfig& cfg,
                                                          const Qwen4ContextLayout& ctx,
                                                          int max_width, int max_batch);

struct RaggedTextStepInput {
    Tensor token_ids; // I32 [N]
    Tensor positions; // Optional RoPE [N] or [N,3], defaults to batch.positions
    Tensor previous_rope; // [3,B] for MTP pairs spanning a chunk boundary
    ops::RaggedBatchView batch{};
    ops::PagedKvTrackView main_kv{}, main_qsa_index{};
    ops::StateImageBatchView state{};
    Tensor vision_features, vision_dst_cols, external_embed_in;
    Tensor external_hidden_in, external_hidden_out; // PP [4H,N]
    Tensor ple_embedding;                           // optional precomputed lookup [Hple,N]
    Tensor mtp_conditioning_out;                    // [4H,N]
    Tensor dflash_features_out;                     // [H * num_targets, T_eff]
    Tensor dflash_relay_buf;                        // [H, T_eff, outgoing_slots]
    const common::dflash::DFlashRaggedRelayDeviceWindow* dflash_relay_window = nullptr;
    std::uint64_t microbatch_id = 0;
    int slot_tokens             = 0;
    comm::MoeRegime moe_regime  = comm::MoeRegime::Prefill;
    bool graph_capture_mode     = false;
    bool zero_source            = false;
};

struct BatchedTextStepInput {
    Tensor token_ids, positions;      // I32 [W,B]
    Tensor rope_positions;            // optional [W,A,B], A=1 or 3
    Tensor valid_columns, table_rows; // [B], valid_columns defaults to W
    ops::PagedKvTrackView main_kv{}, main_qsa_index{};
    ops::StateImageBatchView state{};
    const Qwen4ReplayRecords* replay_records = nullptr;
    Tensor external_hidden_in, external_hidden_out;
    Tensor ple_embedding;
    Tensor mtp_conditioning_out, dflash_features_out;
    Tensor dflash_relay_buf; // [H, W * B, outgoing_slots]
    std::uint64_t microbatch_id = 0;
    int slot_tokens             = 0;
    comm::MoeRegime moe_regime  = comm::MoeRegime::Decode;
    bool graph_capture_mode     = false;
    bool zero_source            = false;
};

class Qwen4TextExecutor {
public:
    Qwen4TextExecutor(const Qwen4Config&, const Qwen4ContextLayout&, const Qwen4Weights&,
                      const model::ExecutionTopology&, model::RankId, ParallelCommBindings,
                      int max_tokens, int max_batch,
                      common::dflash::DFlashPpRelayPlan dflash_relay = {});

    // max_tokens bounds the flattened tokens N or W*B, including collective padding.
    [[nodiscard]] std::size_t workspace_bytes(int max_tokens, int max_batch) const;
    void forward_ragged(const RaggedTextStepInput&, Tensor& hidden_out, WorkspaceArena&,
                        const ExecutionView&) const;
    void forward_batched(const BatchedTextStepInput&, Tensor& hidden_out, WorkspaceArena&,
                         const ExecutionView&) const;

    void forward_ragged_prefix(const RaggedTextStepInput&, ResidualContinuation&, WorkspaceArena&,
                               const ExecutionView&) const;
    void forward_ragged_suffix(const RaggedTextStepInput&, ResidualContinuation&,
                               const Tensor& ple_embedding, Tensor& hidden_out, WorkspaceArena&,
                               const ExecutionView&) const;
    void forward_batched_prefix(const BatchedTextStepInput&, ResidualContinuation&, WorkspaceArena&,
                                const ExecutionView&) const;
    void forward_batched_suffix(const BatchedTextStepInput&, ResidualContinuation&,
                                const Tensor& ple_embedding, Tensor& hidden_out, WorkspaceArena&,
                                const ExecutionView&) const;

    // commit_columns[b] in [0, valid_columns[b]]. Zero leaves the destination untouched.
    void fold_speculative_state(const Qwen4ReplayRecords&, const ops::StateImageBatchView&,
                                const Tensor& commit_columns, const ExecutionView&) const;

    // Folds a single verify batch row into an arbitrary checkpoint StateImage destination
    // (GDN recurrence/conv + Main QSA index tails + PLE conv/raw-token tails) for cap_cols columns
    // BEFORE live state mutation overwrites src_state_offset.
    void fold_speculative_checkpoint_row(const Qwen4ReplayRecords& records, MemorySpan arena_base,
                                         std::size_t state_image_bytes, std::int32_t row,
                                         std::int64_t src_state_offset,
                                         std::int64_t dst_state_offset, std::int32_t cap_cols,
                                         const Tensor& single_src_off, const Tensor& single_dst_off,
                                         const Tensor& single_cap_cols,
                                         const ExecutionView& exec) const;

private:
    enum class Range { Full, Prefix, Suffix };
    template <typename Step>
    void run(const Step&, Range, ResidualContinuation*, const Tensor& ple_embedding, Tensor hidden,
             WorkspaceArena&, const ExecutionView&) const;

    const Qwen4Config& cfg_;
    const Qwen4ContextLayout& ctx_;
    const Qwen4Weights& w_;
    model::RankIdentity rank_;
    model::EpInputSharing sharing_;
    ParallelCommBindings comm_;
    std::vector<std::uint32_t> feature_slot_for_layer_;
    common::dflash::DFlashPpRelayPlan dflash_relay_{};
    std::vector<std::size_t> moe_workspace_;
};

// Shared ragged / rectangular metadata for text sub-blocks and the MTP QSA block.
// For ragged, width=N, batch=1 and ragged points at the actual segment metadata.
struct TextBatch {
    int width = 0, batch = 0;
    const ops::RaggedBatchView* ragged = nullptr;
    Tensor positions, rope_positions, table_rows, valid_columns, base_positions, offsets;

    [[nodiscard]] int tokens() const { return width * batch; }
};

void group_all_reduce_sum(comm::CollectiveGroup*, Tensor&, const ExecutionView&);
void vtp_embed_tokens(const Tensor& ids, const Weight&, int vocab_begin, Tensor& out,
                      std::uint32_t vtp_size, bool distinct, comm::CollectiveGroup*,
                      WorkspaceArena&, const ExecutionView&);

} // namespace ninfer::models::qwen4
