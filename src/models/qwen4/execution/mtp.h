#pragma once

#include "common/coupled_vocab.h"
#include "ninfer/comm/moe.h"
#include "ninfer/ops/attention/qsa.h"
#include "qwen4/context_schema.h"
#include "qwen4/weights.h"

namespace ninfer::models::qwen4 {

struct Qwen4ContextViews;
struct Qwen4StepView;
struct VisionEmbeddings;

inline constexpr std::int64_t mtp_history_frontier(std::int64_t frontier) noexcept {
    return frontier > 0 ? frontier - 1 : 0;
}

inline constexpr std::size_t mtp_tail_key_bytes =
    ops::kQsaIndexHeadDim * ops::kQsaTailTokens * sizeof(std::uint16_t);
inline constexpr std::size_t mtp_tail_rope_bytes = 3 * sizeof(std::int32_t);
inline constexpr std::size_t mtp_tail_stride     = mtp_tail_key_bytes + mtp_tail_rope_bytes;

struct MtpCommBindings {
    comm::CollectiveGroup* attn_tp       = nullptr;
    comm::CollectiveGroup* tp            = nullptr;
    comm::CollectiveGroup* adp           = nullptr;
    comm::CollectiveGroup* vocab_tp      = nullptr;
    comm::CollectiveGroup* ep            = nullptr;
    comm::CollectiveGroup* etp           = nullptr;
    ExpertCache* expert_cache            = nullptr;
    const DeviceContext* device_context  = nullptr;
    std::atomic<bool>* host_offload_busy = nullptr;
    ops::CpuExecutionView cpu_exec{};
    ops::EpWireFormat ep_wire_format = ops::EpWireFormat::Bf16;
};

struct MtpHistoryInput {
    Tensor conditioning; // Main BF16 [4*H,N] or [4*H,W,B] before the terminal HC mix
    const VisionEmbeddings* vision = nullptr; // Features in causal-pair column order
    Tensor
        accepted_columns{};  // Batched only, Main count including anchor. Empty uses valid_columns.
    Tensor commit_columns{}; // Matching zero-based Main selectors, -1 for inactive rows
    std::int32_t slot_tokens = 0; // Uniform pair slots for cross-replica vocabulary collectives
};

class Qwen4MtpExecutor {
public:
    Qwen4MtpExecutor(const Qwen4Config& cfg, const Qwen4ContextLayout& layout,
                     const Qwen4Weights& weights, const model::ExecutionTopology& topology,
                     model::RankId rank, MtpCommBindings comm, std::int32_t max_batch,
                     std::int32_t public_vocab_size = 0);

    // max_tokens bounds the total physical columns of a history step including padding.
    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens,
                                              std::int32_t max_batch) const;

    void materialize_history_ragged(const Qwen4StepView& step, const Qwen4ContextViews& ctx,
                                    const MtpHistoryInput& input, WorkspaceArena& ws,
                                    const ExecutionView& exec) const;
    void materialize_history_batched(const Qwen4StepView& step, const Qwen4ContextViews& ctx,
                                     const MtpHistoryInput& input, WorkspaceArena& ws,
                                     const ExecutionView& exec) const;

    void materialize_history_zero_source(std::int32_t slot_tokens, WorkspaceArena& ws,
                                         const ExecutionView& exec) const;

    // anchors [B] may be resolved on device. drafts [K,B] can feed prepare_verify_ids directly.
    // Working state is private to this call. Only history materialization advances durable state.
    void propose_chain(const Qwen4StepView& step, const Qwen4ContextViews& ctx,
                       const Tensor& anchors, model::ProposalHeadMode proposal_head, Tensor& drafts,
                       WorkspaceArena& ws, const ExecutionView& exec,
                       bool graph_capture = false) const;
    void propose_chain_zero_source(std::int32_t batch, std::int32_t draft_steps,
                                   model::ProposalHeadMode proposal_head, WorkspaceArena& ws,
                                   const ExecutionView& exec, bool graph_capture = false) const;

private:
    void materialize(const Qwen4StepView&, const Qwen4ContextViews&, const MtpHistoryInput&,
                     WorkspaceArena&, const ExecutionView&) const;
    void stem(const Tensor& ids, const Tensor& conditioning, const VisionEmbeddings* vision,
              std::int32_t slot_tokens, Tensor& residual, Tensor& input, Tensor& injection,
              WorkspaceArena& ws, const ExecutionView& exec) const;
    void feed_forward(const Tensor& hidden, const Tensor& valid, Tensor& output, WorkspaceArena&,
                      const ExecutionView&, bool graph_capture) const;
    const TextConfig& text_;
    const Qwen4Weights& w_;
    MtpCommBindings comm_;
    model::RankIdentity rank_;
    ops::AttentionHeadGeometry geometry_;
    ops::AttentionKvFormat kv_format_;
    ops::SparseBlockIndexerGeometry index_;
    ops::QsaPrepareParameters params_;
    common::CoupledVocabExecutor full_vocab_, proposal_vocab_;
    ops::FusedMoeSpec moe_{};
    std::unique_ptr<comm::MoeBackend> backend_;
    std::size_t moe_bytes_ = 0;
    std::int32_t max_batch_;
    bool replicated_ = false;
};

} // namespace ninfer::models::qwen4
