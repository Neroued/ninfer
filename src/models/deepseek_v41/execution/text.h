#pragma once

#include "common/ngram/staging.h"
#include "deepseek_v41/config.h"
#include "deepseek_v41/context_schema.h"
#include "deepseek_v41/execution/comm_bindings.h"
#include "deepseek_v41/execution/csa2.h"
#include "deepseek_v41/vision/runner.h"
#include "deepseek_v41/weights.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/attention/csa2.h"
#include "ninfer/ops/views.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::deepseek_v41 {

// Survives asynchronous Engram L14 handoff between Segment 0 (L0..13) and Segment 1 (L14..39).
struct ResidualContinuation {
    Tensor residual{}; // Device BF16 [H, S, T]
    Tensor pre_mix{};  // Device FP32 [S, T]

    [[nodiscard]] static std::size_t bytes(std::int32_t hidden, std::int32_t streams,
                                           std::int32_t tokens) noexcept;
    [[nodiscard]] static ResidualContinuation allocate(WorkspaceArena& ws, std::int32_t hidden,
                                                       std::int32_t streams, std::int32_t tokens);
};

// Per-sequence BridgePool slice descriptor for Form II (EncoderBridge) export/import.
struct BridgeSeqRange {
    std::uint64_t bridge_arena_offset = context::kInvalidByteOffset;
    std::int32_t src_tok_begin        = 0; // First token in encoder ragged batch to export (or dst tok on import)
    std::int32_t dst_row_offset       = 0; // Row offset inside the BridgePool slot [0, decoder_tail_tokens)
    std::int32_t bridge_rows          = 0; // Number of rows exported (P) or imported (D)
};

// Decoder-side compaction descriptor for YoCo Prefill (L19 -> L20).
struct DecoderCompactionPlan {
    bool active                            = false;
    std::int32_t dec_tokens                = 0;
    std::int32_t decoder_domain_max_tokens = 0; // From CollectiveGeometry (coupled EP sync)
    Tensor keep_cols{};                         // Device I32 [dec_tokens] indices into [0, T_enc)
    ops::RaggedBatchView dec_batch{};           // Compacted ragged batch for L20..39
    Tensor dec_src_state_offsets{};             // Device I64 [dec_batch.num_seqs]
    Tensor dec_dst_state_offsets{};             // Device I64 [dec_batch.num_seqs]
    Tensor dec_image_mask{};                    // Optional Device U8 [dec_tokens]
    Tensor decoder_swa_valid_floor{};           // Optional Device I32 [dec_batch.num_seqs]
    Tensor dec_seq_end_positions{};             // Device I32 [dec_batch.num_seqs]
    std::vector<std::int32_t> dec_seq_end_positions_host;
};

struct EngramStepBindings {
    // Up to 2 Engram layers (L1 -> slot 0, L14 -> slot 1):
    // Already staged on device (ready_event waited + TP AllGather/AllReduce resolved via
    // stage_for_compute OUTSIDE graph capture) with shape U8 [row_bytes, total_cols, T].
    std::array<Tensor, 2> staged_rows{};
    Tensor active_mask{}; // Optional Device U8 [T]: 1=active text token, 0=image/masked
};

struct RaggedTextStepInput {
    Tensor token_ids{}; // Device I32 [T_enc] (unused when start_layer == decoder_start_layer)
    ops::RaggedBatchView batch{};
    const DeepSeekV41ContextViews* ctx = nullptr;
    ops::StateImageBatchView state{};

    // Optional L0 4-type vision overwrite + dual-consumer image_mask [T_enc].
    const DeepSeekVisionChunk* vision_chunk = nullptr;
    Tensor image_mask{}; // Optional Device U8 [T_enc] (1=vision, 0=text)

    // Request-level per-domain SWA floors (Device I32 [num_seqs]).
    Tensor encoder_swa_valid_floor{};
    Tensor decoder_swa_valid_floor{};
    Tensor seq_end_positions{}; // Optional Device I32 [num_seqs] for DCP > 1 KV-gather
    std::span<const std::int32_t> seq_end_positions_host{};

    // CED / YoCo / Form II controls:
    std::uint32_t start_layer            = 0; // 0 for normal, 20 for Form II D first step
    bool is_kv_readonly_replay           = false;
    bool pcp_split_active                = false;
    const DecoderCompactionPlan* compact = nullptr;
    std::span<const BridgeSeqRange> bridge_ranges{};
    MemorySpan bridge_arena{}; // zone3_device_arena span for BridgePool read/write

    // Engram L1 / L14 staged views.
    EngramStepBindings engram{};

    // Optional PP relay buffers: BF16 [S*H, T] + FP32 [S, T].
    Tensor external_residual_in{};
    Tensor external_pre_mix_in{};
    Tensor external_residual_out{};
    Tensor external_pre_mix_out{};

    // Optional DSpark L37..39 mean_tap capture: BF16 [nt * H, T_dec].
    Tensor dspark_features_out{};

    std::uint64_t microbatch_id            = 0;
    std::int32_t slot_tokens               = 0;
    std::int32_t encoder_domain_max_tokens = 0;
    std::int32_t decoder_domain_max_tokens = 0;
    comm::MoeRegime moe_regime             = comm::MoeRegime::Prefill;
    bool graph_capture_mode                = false;
    bool zero_source                       = false;
};

struct BatchedTextStepInput {
    Tensor token_ids{};     // Device I32 [W, B]
    Tensor positions{};     // Device I32 [W, B]
    Tensor valid_columns{}; // Device I32 [B]
    Tensor table_rows{};    // Device I32 [B]
    const DeepSeekV41ContextViews* ctx = nullptr;
    ops::StateImageBatchView state{};

    Tensor encoder_swa_valid_floor{}; // Optional Device I32 [B]
    Tensor decoder_swa_valid_floor{}; // Optional Device I32 [B]

    EngramStepBindings engram{};

    // Optional deferred SWA buffers for SpeculativeVerify W > 1 (one per local main layer).
    std::span<ops::Csa2TempSwaBuffer> verify_temp_swa_bank{};

    // Optional PP relay buffers.
    Tensor external_residual_in{};
    Tensor external_pre_mix_in{};
    Tensor external_residual_out{};
    Tensor external_pre_mix_out{};

    // Optional DSpark L37..39 mean_tap capture: BF16 [nt * H, W * B].
    Tensor dspark_features_out{};

    std::uint64_t microbatch_id            = 0;
    std::int32_t slot_tokens               = 0;
    std::int32_t encoder_domain_max_tokens = 0;
    std::int32_t decoder_domain_max_tokens = 0;
    comm::MoeRegime moe_regime             = comm::MoeRegime::Decode;
    bool graph_capture_mode                = false;
    bool zero_source                       = false;
};

class DeepSeekV41TextExecutor {
public:
    DeepSeekV41TextExecutor(const DeepSeekV41Config& cfg, const DeepSeekV41ContextLayout& ctx,
                            const DeepSeekV41Weights& weights,
                            const model::ExecutionTopology& topo, model::RankId rank,
                            ParallelCommBindings comm, std::int32_t max_tokens,
                            std::int32_t max_batch, std::int32_t device_id);

    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens, std::int32_t max_batch,
                                              std::int32_t max_batched_w = 1) const;

    // Unified single-pass execution (Device Engram, Host inline T<=64, Form II D start_layer=20, PP Stage 1).
    void forward_ragged(const RaggedTextStepInput& in, Tensor& hidden_out, WorkspaceArena& ws,
                        const ExecutionView& exec) const;

    void forward_batched(const BatchedTextStepInput& in, Tensor& hidden_out, WorkspaceArena& ws,
                         const ExecutionView& exec) const;

    // Multi-segment Engram split (e.g., PP=1: Seg 0 [L0], Seg 1 [L1..13], Seg 2 [L14..39]):
    // overlaps each Engram layer's async NVMe/Host lookup behind the preceding layers' GPU compute.
    struct EngramSegment {
        std::uint32_t begin_layer         = 0;
        std::uint32_t end_layer           = 0;
        std::uint32_t required_engram_idx = UINT32_MAX; // Index into owned_engram_slots, or UINT32_MAX
    };

    [[nodiscard]] bool has_engram_split() const noexcept { return engram_segments_.size() > 1U; }
    [[nodiscard]] std::size_t engram_segment_count() const noexcept { return engram_segments_.size(); }
    [[nodiscard]] const EngramSegment& engram_segment(std::size_t seg_idx) const {
        return engram_segments_.at(seg_idx);
    }

    void forward_ragged_segment(std::size_t seg_idx, const RaggedTextStepInput& in,
                                const ResidualContinuation* cont_in, ResidualContinuation* cont_out,
                                Tensor& hidden_out, WorkspaceArena& ws,
                                const ExecutionView& exec) const;

    void forward_batched_segment(std::size_t seg_idx, const BatchedTextStepInput& in,
                                 const ResidualContinuation* cont_in,
                                 ResidualContinuation* cont_out, Tensor& hidden_out,
                                 WorkspaceArena& ws, const ExecutionView& exec) const;

    // SpeculativeVerify Decision stage: commits surviving accepted_columns[b] from verify_temp_swa_bank
    // into after_swa for all local main layers (100% Graph-safe).
    void commit_verify_swa(std::span<const ops::Csa2TempSwaBuffer> verify_temp_swa_bank,
                           const Tensor& positions, const Tensor& accepted_columns,
                           const Tensor& live_rows, const DeepSeekV41ContextViews& ctx,
                           const ops::StateImageBatchView& state, const ExecutionView& exec) const;

private:
    void run_ragged_layers(const RaggedTextStepInput& in, std::uint32_t begin_layer,
                           std::uint32_t end_layer, ResidualContinuation* cont_out,
                           const ResidualContinuation* cont_in, Tensor& hidden_out,
                           WorkspaceArena& ws, const ExecutionView& exec) const;

    void run_batched_layers(const BatchedTextStepInput& in, std::uint32_t begin_layer,
                            std::uint32_t end_layer, ResidualContinuation* cont_out,
                            const ResidualContinuation* cont_in, Tensor& hidden_out,
                            WorkspaceArena& ws, const ExecutionView& exec) const;

    const DeepSeekV41Config& cfg_;
    const DeepSeekV41ContextLayout& ctx_;
    const DeepSeekV41Weights& w_;
    model::RankIdentity rank_;
    model::EpInputSharing sharing_;
    ParallelCommBindings comm_;
    std::vector<EngramSegment> engram_segments_;
    std::vector<std::uint32_t> feature_slot_for_layer_;
    std::vector<std::size_t> moe_ws_decode_;
    std::vector<std::size_t> moe_ws_prefill_;

    // Precomputed constant Device FP32 [hc_mult, max_tokens] with [1, 0, ..., 0] per column.
    DeviceBuffer init_pre_mix_buf_;
    Tensor init_pre_mix_{};
};

} // namespace ninfer::models::deepseek_v41
