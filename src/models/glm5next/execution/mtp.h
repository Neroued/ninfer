#pragma once

#include "common/coupled_vocab.h"
#include "glm5next/config.h"
#include "glm5next/context_schema.h"
#include "glm5next/execution/comm_bindings.h"
#include "glm5next/weights.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/attention/kpool_mla.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ninfer {
struct DeviceContext;
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::glm5next {

struct Glm5NextStepView;

struct MtpCommBindings {
    comm::CollectiveGroup* tp           = nullptr;
    comm::CollectiveGroup* pcp          = nullptr;
    comm::CollectiveGroup* dcp          = nullptr;
    comm::CollectiveGroup* kv_cp        = nullptr;
    comm::CollectiveGroup* vocab_tp     = nullptr;
    comm::CollectiveGroup* ep           = nullptr;
    comm::CollectiveGroup* etp          = nullptr;
    const DeviceContext* device_context = nullptr;
    ops::EpWireFormat ep_wire_format    = ops::EpWireFormat::Bf16;
    std::string moe_decode_backend{};
};

struct MtpHistoryInput {
    Tensor conditioning{};     // Main post-final_norm BF16 [H, N] or [H, W, B]
    Tensor vision_features{};  // Optional BF16 [H, V] in causal-pair column order
    Tensor vision_columns{};   // Optional I32 [V] destination columns in causal pairs
    Tensor accepted_columns{}; // Batched only, Main count including anchor. Empty uses valid_columns.
    Tensor commit_columns{};   // Batched only, matching zero-based Main selectors (-1 inactive).
    std::int32_t slot_tokens = 0; // Scheduling extent. History uses only local pairs.
};

class Glm5NextMtpExecutor {
public:
    Glm5NextMtpExecutor(const Glm5NextConfig& cfg, const Glm5NextContextLayout& layout,
                        const Glm5NextWeights& weights, const model::ExecutionTopology& topo,
                        model::RankId rank, MtpCommBindings comm, std::int32_t max_batch,
                        std::int32_t public_vocab_size = 0);

    // max_tokens bounds total physical columns of a history step including padding.
    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens,
                                              std::int32_t max_batch) const;

    void materialize_history_ragged(const Glm5NextStepView& step, const Glm5NextContextViews& ctx,
                                    const MtpHistoryInput& input, WorkspaceArena& ws,
                                    const ExecutionView& exec) const;

    void materialize_history_batched(const Glm5NextStepView& step, const Glm5NextContextViews& ctx,
                                     const MtpHistoryInput& input, WorkspaceArena& ws,
                                     const ExecutionView& exec) const;

    // History only writes local KV and conditioning. An idle stage has no work.
    void materialize_history_zero_source(std::int32_t, WorkspaceArena&,
                                         const ExecutionView&) const noexcept {}

    // Graph-safe K-step autoregressive MTP proposal chain.
    // anchors [B] may be device-resolved. drafts [K, B] feed prepare_verify_ids directly.
    // Durable StateImage is strictly read-only; scratch ping-pong tails live in workspace.
    void propose_chain(const Glm5NextStepView& step, const Glm5NextContextViews& ctx,
                       const Tensor& anchors, model::ProposalHeadMode proposal_head, Tensor& drafts,
                       WorkspaceArena& ws, const ExecutionView& exec,
                       bool graph_capture = false) const;

    void propose_chain_zero_source(std::int32_t batch, std::int32_t draft_steps,
                                   model::ProposalHeadMode proposal_head, WorkspaceArena& ws,
                                   const ExecutionView& exec, bool graph_capture = false) const;

private:
    void materialize(const Glm5NextStepView& step, const Glm5NextContextViews& ctx,
                     const MtpHistoryInput& input, WorkspaceArena& ws,
                     const ExecutionView& exec) const;

    void run_stem(const Tensor& ids, const Tensor& positions_1d, const Tensor& conditioning,
                  const Tensor& vision_features, const Tensor& vision_columns,
                  Tensor& residual, Tensor& input_normed,
                  WorkspaceArena& ws, const ExecutionView& exec) const;

    void run_moe(const Tensor& hidden, const Tensor& valid_columns, Tensor& output,
                 WorkspaceArena& ws, const ExecutionView& exec, bool graph_capture,
                 bool zero_source) const;

    const Glm5NextConfig& cfg_;
    const TextConfig& text_;
    const Glm5NextWeights& w_;
    MtpCommBindings comm_;
    ParallelCommBindings parallel_comm_{};
    model::RankIdentity rank_;
    ops::KpoolMlaKvFormat kv_format_{};
    common::CoupledVocabExecutor full_vocab_;
    common::CoupledVocabExecutor proposal_vocab_;
    std::unique_ptr<comm::MoeBackend> backend_;
    comm::MoeAdditiveOutputPlan moe_output_{};
    std::size_t moe_bytes_  = 0;
    std::int32_t max_batch_ = 0;
    bool replicated_        = false;
};

} // namespace ninfer::models::glm5next
