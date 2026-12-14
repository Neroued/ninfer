#pragma once

#include "common/decode_graph_suite.h"
#include "common/stage_program.h"
#include "qwen3_5/config.h"
#include "qwen3_5/context_schema.h"
#include "qwen3_5/weights.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/core/transfer.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/views.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

namespace ninfer {
class ExecutionView;
} // namespace ninfer

namespace ninfer::models::qwen3_5 {

inline void group_all_reduce_sum(comm::CollectiveGroup* group, Tensor& tensor,
                                 const ExecutionView& exec) {
    if (group == nullptr || tensor.numel() <= 0) { return; }
    group->enqueue({comm::Collective::AllReduce, tensor.dtype,
                    static_cast<std::size_t>(tensor.numel()), comm::Reduction::Sum, 0},
                   tensor.const_memory_span(), tensor.memory_span(), &exec);
}

inline void group_all_gather(comm::CollectiveGroup* group, const Tensor& src, Tensor& dst,
                             const ExecutionView& exec) {
    if (group == nullptr || src.numel() <= 0) { return; }
    group->enqueue({comm::Collective::AllGather, src.dtype,
                    static_cast<std::size_t>(src.numel()), comm::Reduction::Sum, 0},
                   src.const_memory_span(), dst.memory_span(), &exec);
}

inline void group_reduce_scatter_sum(comm::CollectiveGroup* group, const Tensor& src, Tensor& dst,
                                     const ExecutionView& exec) {
    if (group == nullptr || dst.numel() <= 0) { return; }
    group->enqueue({comm::Collective::ReduceScatter, dst.dtype,
                    static_cast<std::size_t>(dst.numel()), comm::Reduction::Sum, 0},
                   src.const_memory_span(), dst.memory_span(), &exec);
}

inline void group_all_to_all(comm::CollectiveGroup* group, const Tensor& src, Tensor& dst,
                             std::size_t elems_per_peer, const ExecutionView& exec) {
    if (group == nullptr || elems_per_peer == 0U) { return; }
    group->enqueue({comm::Collective::AllToAll, src.dtype, elems_per_peer, comm::Reduction::Sum, 0},
                   src.const_memory_span(), dst.memory_span(), &exec);
}

inline void group_broadcast(comm::CollectiveGroup* group, Tensor& tensor, std::uint32_t root,
                            const ExecutionView& exec) {
    if (group == nullptr || tensor.numel() <= 0) { return; }
    group->enqueue({comm::Collective::Broadcast, tensor.dtype,
                    static_cast<std::size_t>(tensor.numel()), comm::Reduction::Sum, root},
                   tensor.const_memory_span(), tensor.memory_span(), &exec);
}

// Unified VTP-aware token embedding supporting:
// - single-rank (vtp_size == 1): direct ops::embedding
// - replicated tokens across VTP (vtp_size > 1 && !distinct_across_vtp): local embed + AllReduce
// - distinct tokens across VTP (DP2 x VTP2 or ADP2 x VTP2): AllGather(ids) + embed + ReduceScatter
inline void vtp_embed_tokens(const Tensor& tok_ids_1d, const Weight& emb_weight,
                             std::int32_t vocab_shard_begin, Tensor& out_h_t,
                             std::uint32_t vtp_size, bool distinct_across_vtp,
                             comm::CollectiveGroup* vtp_group, WorkspaceArena& ws,
                             const ExecutionView& exec) {
    if (vtp_size <= 1U || vtp_group == nullptr) {
        ops::embedding(tok_ids_1d, emb_weight, out_h_t, exec,
                       ops::EmbeddingOptions{.vocab_begin = vocab_shard_begin});
        return;
    }
    if (!distinct_across_vtp) {
        ops::embedding(tok_ids_1d, emb_weight, out_h_t, exec,
                       ops::EmbeddingOptions{.vocab_begin = vocab_shard_begin});
        group_all_reduce_sum(vtp_group, out_h_t, exec);
        return;
    }
    auto sc                = ws.scope();
    const std::int32_t T   = tok_ids_1d.ne[0];
    const std::int32_t H   = out_h_t.ne[0];
    const std::int32_t G   = static_cast<std::int32_t>(vtp_size);
    Tensor all_ids         = ws.alloc_tensor(DType::I32, {T * G});
    group_all_gather(vtp_group, tok_ids_1d, all_ids, exec);
    Tensor all_emb = ws.alloc_tensor(DType::BF16, {H, T * G});
    ops::embedding(all_ids, emb_weight, all_emb, exec,
                   ops::EmbeddingOptions{.vocab_begin = vocab_shard_begin});
    group_reduce_scatter_sum(vtp_group, all_emb, out_h_t, exec);
}

struct ParallelCommBindings {
    comm::CollectiveGroup* tp_group      = nullptr;
    comm::CollectiveGroup* attn_tp_group = nullptr;
    comm::CollectiveGroup* adp_group     = nullptr;
    comm::CollectiveGroup* pcp_group     = nullptr;
    comm::CollectiveGroup* dcp_group     = nullptr;
    comm::CollectiveGroup* kv_cp_group   = nullptr;
    comm::CollectiveGroup* sp_group      = nullptr;
    comm::CollectiveGroup* ep_group      = nullptr;
    comm::CollectiveGroup* etp_group     = nullptr;
    comm::CollectiveGroup* vtp_group     = nullptr;
    comm::CollectiveGroup* pp_prev_group = nullptr;
    comm::CollectiveGroup* pp_next_group = nullptr;
    comm::MoeBackend* moe_backend        = nullptr;
    std::vector<comm::MoeBackend*> layer_moe_backends;
    std::vector<comm::MoeBackend*> layer_moe_decode_backends;
    std::vector<comm::MoeBackend*> layer_moe_prefill_backends;
    comm::MoeBackend* mtp_moe_decode_backend  = nullptr;
    comm::MoeBackend* mtp_moe_prefill_backend = nullptr;

    [[nodiscard]] comm::MoeBackend* mtp_backend(comm::MoeRegime regime) const noexcept {
        auto* backend =
            regime == comm::MoeRegime::Prefill ? mtp_moe_prefill_backend : mtp_moe_decode_backend;
        return backend ? backend : moe_backend;
    }

    [[nodiscard]] comm::MoeBackend*
    moe_backend_for_layer(std::size_t local_idx,
                          comm::MoeRegime regime = comm::MoeRegime::Unified) const noexcept {
        if (regime == comm::MoeRegime::Decode && local_idx < layer_moe_decode_backends.size() &&
            layer_moe_decode_backends[local_idx] != nullptr) {
            return layer_moe_decode_backends[local_idx];
        }
        if (regime == comm::MoeRegime::Prefill && local_idx < layer_moe_prefill_backends.size() &&
            layer_moe_prefill_backends[local_idx] != nullptr) {
            return layer_moe_prefill_backends[local_idx];
        }
        if (local_idx < layer_moe_backends.size() && layer_moe_backends[local_idx] != nullptr) {
            return layer_moe_backends[local_idx];
        }
        return moe_backend;
    }
    common::StageProgramRuntime* stage_rt = nullptr;
    const ExecutionView* pipeline_exec    = nullptr;
};

using model::EpInputSharing;
using model::compute_ep_input_sharing;

inline comm::MoeTopologySpec make_qwen35_moe_topology_spec(
    const Qwen35Config& cfg, const MoeFfnWeights& moe, const model::RankIdentity& rid,
    const ParallelCommBindings& comm, std::int32_t max_tokens,
    bool host_offload = false, const DeviceContext* dev_ctx = nullptr,
    ExpertCache* expert_cache = nullptr,
    ops::EpWireFormat wire_fmt = ops::EpWireFormat::Bf16,
    std::atomic<bool>* host_offload_busy = nullptr,
    bool ep_input_replicated = false,
    comm::MoeRegime regime = comm::MoeRegime::Unified) {
    comm::MoeTopologySpec mspec{};
    mspec.num_global_experts   = cfg.text.num_experts;
    mspec.top_k                = cfg.text.num_experts_per_tok;
    mspec.hidden_size          = cfg.text.hidden_size;
    mspec.intermediate_size    = cfg.text.moe_intermediate_size / rid.etp.size;
    mspec.ep_rank              = rid.ep.rank;
    mspec.ep_size              = rid.ep.size;
    mspec.etp_rank             = rid.etp.rank;
    mspec.etp_size             = rid.etp.size;
    mspec.host_offload_enabled = host_offload;
    mspec.max_tokens_per_step  = static_cast<std::uint32_t>(max_tokens);
    mspec.min_tokens_per_step  = 1U;
    mspec.weight_qtype         = moe.device_experts.gate_up.format;
    mspec.down_weight_qtype    = moe.device_experts.down.format;
    mspec.weight_layout        = moe.device_experts.gate_up.layout;
    mspec.down_weight_layout   = moe.device_experts.down.layout;
    mspec.gate_up_policy       = moe.gate_up_policy;
    mspec.down_policy          = moe.down_policy;
    mspec.epilogue             = ops::MoeEpilogue::AddResidual;
    mspec.ep_wire_format       = wire_fmt;
    mspec.ep_group             = comm.ep_group;
    mspec.etp_group            = comm.etp_group;
    mspec.shared_tp_group      = (rid.ep.size > 1U ? comm.etp_group : comm.tp_group);
    mspec.device_context       = dev_ctx;
    mspec.expert_cache         = expert_cache;
    mspec.host_offload_busy    = host_offload_busy;
    mspec.regime               = regime;
    mspec.ep_input_replicated  = ep_input_replicated;
    mspec.calibrated_gate_up   = (moe.calibration.gate_up_scales != nullptr ||
                                  (moe.calibration.gate_up_scalar != 0.0F &&
                                   moe.calibration.gate_up_scalar != 1.0F));

    mspec.routing.kind            = ops::MoeRoutingKind::TopKSoftmax;
    mspec.routing.experts         = static_cast<std::int32_t>(cfg.text.num_experts);
    mspec.routing.top_k           = static_cast<std::int32_t>(cfg.text.num_experts_per_tok);
    mspec.routing.renormalize     = true;
    mspec.routing.has_shared_gate = (cfg.text.shared_expert_intermediate_size > 0U);

    if (cfg.text.shared_expert_intermediate_size > 0U) {
        mspec.shared.kind               = ops::SharedExpertKind::Scaled;
        mspec.shared.ffn.hidden         = static_cast<std::int32_t>(cfg.text.hidden_size);
        mspec.shared.ffn.intermediate   = static_cast<std::int32_t>(
            cfg.text.shared_expert_intermediate_size /
            (rid.ep.size > 1U ? rid.etp.size : rid.tp.size));
        mspec.shared.ffn.gate_up_qtype  = moe.shared_gate_up.weight.qtype;
        mspec.shared.ffn.down_qtype     = moe.shared_down.weight.qtype;
        mspec.shared.ffn.gate_up_layout = moe.shared_gate_up.weight.layout;
        mspec.shared.ffn.down_layout    = moe.shared_down.weight.layout;
        mspec.shared.ffn.gate_up_policy = moe.shared_gate_up.policy;
        mspec.shared.ffn.down_policy    = moe.shared_down.policy;
    }
    return mspec;
}

// Scratch for the input projection(s) and the output projection used by both main and MTP.
std::size_t attention_projection_workspace_bytes(const FullAttnLayerWeights& attn, int query_width,
                                                 int kv_width, int max_tokens, bool add_residual);

struct RaggedTextStepInput {
    Tensor token_ids;       // Device I32 [N] (or [embed_pad_tokens] when padded for DP2/ADP2 VTP)
    Tensor positions;       // Device I32 [N] or 3D M-RoPE [N, 3]
    Tensor previous_rope;   // Device I32 [3, S] for the continuation at the final PP stage
    ops::RaggedBatchView batch{};
    ops::PagedKvTrackView main_kv{};
    ops::StateImageBatchView state{};
    // Optional multimodal vision feature injection (scattered after embedding):
    Tensor vision_features; // Empty or Device BF16 [H, V_feat]
    Tensor vision_dst_cols; // Empty or Device I32 [V_feat]
    // Optional pre-computed embeddings (Device BF16 [H, N]) for RaggedBodyGraph (Embed+Vision Pre-Graph):
    Tensor external_embed_in;
    // Optional PP > 1 Graph-boundary I/O buffers (PpStageLink stays outside CUDA Graph capture):
    Tensor external_hidden_in;
    Tensor external_hidden_out;
    bool external_pp_io = false;
    // Optional DFlash target-layer feature capture (Device BF16 [NT * H, N]):
    Tensor dflash_captures;
    std::uint64_t microbatch_id = 0;
    std::int32_t slot_tokens    = 0; // Cross-rank padded token count for DP2/ADP2 collectives (0 = N)
    comm::MoeRegime moe_regime  = comm::MoeRegime::Prefill;
    bool graph_capture_mode     = false;
    bool zero_source            = false;
};

struct BatchedTextStepInput {
    Tensor token_ids;       // Device I32 [W, B]
    Tensor positions;       // Device I32 [W, B] (logical KV-cache sequence index)
    Tensor rope_positions;  // Optional Device I32 [W, B] (M-RoPE phase index; empty => positions)
    Tensor valid_columns;   // Empty or Device I32 [B]
    Tensor table_rows;      // Device I32 [B]
    ops::PagedKvTrackView main_kv{};
    ops::StateImageBatchView state{};
    // Optional ReplaySSM records (non-null when W > 1 SpecVerify -> read-only state + record!)
    const ops::LinearReplayRecordView* replay_records = nullptr;
    // Optional DFlash target-layer feature capture (Device BF16 [NT * H, W * B]):
    Tensor dflash_captures;
    // Optional PP > 1 Graph-boundary I/O buffers (PpStageLink stays outside CUDA Graph capture):
    Tensor external_hidden_in;
    Tensor external_hidden_out;
    bool external_pp_io = false;
    // Optional pre-norm final residual output (BF16 [H, W * B], for MTP/DFlash conditioning):
    Tensor residual_out;
    std::uint64_t microbatch_id = 0;
    std::int32_t slot_tokens    = 0; // Cross-rank padded token count for DP2/ADP2 collectives (0 = W*B)
    comm::MoeRegime moe_regime  = comm::MoeRegime::Decode;
    bool graph_capture_mode     = false;
    bool zero_source            = false;
};

class Qwen35TextExecutor {
public:
    Qwen35TextExecutor(const Qwen35Config& cfg, const Qwen35ContextLayout& ctx_layout,
                       const Qwen35Weights& weights, const model::ExecutionTopology& topo,
                       model::RankId rank, ParallelCommBindings comm, std::int32_t max_tokens,
                       std::int32_t max_batch);

    [[nodiscard]] std::size_t workspace_bytes(std::int32_t max_tokens,
                                              std::int32_t max_batch) const;

    void forward_ragged(const RaggedTextStepInput& in, Tensor& norm_hidden_out,
                        Tensor* raw_hidden_out, WorkspaceArena& workspace,
                        const ExecutionView& exec) const;

    void forward_batched(const BatchedTextStepInput& in, Tensor& norm_hidden_out,
                         WorkspaceArena& workspace, const ExecutionView& exec) const;

    void forward_batched_offload_segmented(
        const BatchedTextStepInput& in, Tensor& norm_hidden_out,
        common::DecodeGraphSuite& graph_suite, const common::DecodeGraphKey& base_key,
        std::unordered_map<common::DecodeGraphKey, comm::MoeBackend::OffloadStageState,
                           common::DecodeGraphKeyHash>& offload_stages,
        WorkspaceArena& workspace, const ExecutionView& exec) const;

    void fold_speculative_state(const ops::LinearReplayRecordView& records,
                                const ops::StateImageBatchView& state, const Tensor& commit_columns,
                                const ExecutionView& exec) const;

    void fold_speculative_state_rows(const ops::LinearReplayRecordView& records,
                                     MemorySpan arena_base,
                                     std::span<const ops::LinearReplayFoldRow> rows,
                                     const ExecutionView& exec,
                                     std::int32_t record_row_begin) const;

    [[nodiscard]] std::int32_t local_attn_q_heads() const noexcept {
        return static_cast<std::int32_t>(cfg_.text.num_attention_heads / attn_tp_);
    }
    [[nodiscard]] std::int32_t local_attn_kv_heads() const noexcept {
        return static_cast<std::int32_t>(ctx_.local_attn_kv_heads);
    }
    [[nodiscard]] std::int32_t local_gdn_key_width() const noexcept {
        return static_cast<std::int32_t>(ctx_.local_gdn_key_heads * cfg_.text.linear_key_head_dim);
    }
    [[nodiscard]] std::int32_t local_gdn_val_width() const noexcept {
        return static_cast<std::int32_t>(ctx_.local_gdn_value_heads *
                                         cfg_.text.linear_value_head_dim);
    }

private:
    void run_layer_gdn_ragged(std::size_t local_idx, std::uint32_t gdn_ord, Tensor& residual,
                              const RaggedTextStepInput& in, bool sp_active, bool pcp_split_active,
                              std::int32_t n_pad, WorkspaceArena& ws,
                              const ExecutionView& exec) const;
    void run_layer_gdn_batched(std::size_t local_idx, std::uint32_t gdn_ord, Tensor& residual,
                               std::int32_t W, std::int32_t B, const BatchedTextStepInput& in,
                               bool sp_active, WorkspaceArena& ws, const ExecutionView& exec) const;
    void run_layer_attn_ragged(std::size_t local_idx, std::uint32_t full_ord, Tensor& residual,
                               const RaggedTextStepInput& in, bool sp_active, bool pcp_split_active,
                               std::int32_t n_pad, WorkspaceArena& ws,
                               const ExecutionView& exec) const;
    void run_layer_attn_batched(std::size_t local_idx, std::uint32_t full_ord, Tensor& residual,
                                std::int32_t W, std::int32_t B, const BatchedTextStepInput& in,
                                bool sp_active, WorkspaceArena& ws,
                                const ExecutionView& exec) const;
    void run_layer_ffn(std::size_t local_idx, Tensor& residual, std::int32_t tokens,
                       std::int32_t slot_tokens, const Tensor& valid_columns,
                       std::int32_t tokens_per_row, bool sp_active, bool graph_capture,
                       bool zero_source, comm::MoeRegime regime, WorkspaceArena& ws,
                       const ExecutionView& exec,
                       const std::uint32_t* active_tokens_dev = nullptr) const;
    void finish_layer(std::size_t local_idx, const Tensor& active, Tensor& residual,
                      const Tensor& captures, std::int32_t padded_tokens,
                      comm::CollectiveGroup* partition, WorkspaceArena& workspace,
                      const ExecutionView& exec) const;
    void maybe_capture_dflash(std::uint32_t global_layer, const Tensor& residual,
                              const Tensor& captures, std::int32_t tokens,
                              const ExecutionView& exec) const;

    const Qwen35Config& cfg_;
    const Qwen35ContextLayout& ctx_;
    const Qwen35Weights& w_;
    const model::ExecutionTopology& topo_;
    model::RankId rank_ = 0;
    ParallelCommBindings comm_{};

    std::uint32_t attn_tp_      = 1;
    std::uint32_t tp_size_      = 1;
    std::uint32_t vtp_size_     = 1;
    std::uint32_t vtp_replicas_ = 1;
    std::uint32_t pcp_size_     = 1;
    std::uint32_t pcp_rank_     = 0;
    std::uint32_t dcp_size_     = 1;
    std::uint32_t dcp_rank_     = 0;
    std::uint32_t kv_cp_        = 1;
    std::uint32_t sp_size_      = 1;
    std::uint32_t sp_rank_      = 0;
    std::uint32_t ep_size_      = 1;
    EpInputSharing ep_sharing_{};
    std::uint32_t etp_size_     = 1;
    std::uint32_t adp_size_     = 1;
    std::uint32_t adp_rank_     = 0;
    std::uint32_t gdn_shard_sz_ = 1;
    comm::CollectiveGroup* gdn_group_ = nullptr;
    std::size_t moe_ws_bytes_   = 0;

    std::vector<std::uint32_t> local_gdn_ordinals_;
    std::vector<std::uint32_t> local_full_ordinals_;
    std::vector<std::int32_t> layer_to_dflash_slot_;
};

} // namespace ninfer::models::qwen3_5
