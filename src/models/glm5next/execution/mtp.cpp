#include "glm5next/execution/mtp.h"

#include "common/step_meta.h"
#include "glm5next/execution/ffn.h"
#include "glm5next/execution/mla.h"
#include "glm5next/execution/text.h"
#include "glm5next/program/step_meta.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/attention/indexer.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>

namespace ninfer::models::glm5next {
namespace {

std::size_t linear_scratch_bytes(const ProjWeight& p, std::int32_t tokens) {
    const auto& w = p.weight;
    return ops::linear_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, p.policy, 1, tokens);
}

ops::ActivationPacketPlan draft_input_plan(const MlaLayerWeights& mla, MlaPrepareMode mode,
                                           std::int32_t rows) {
    const auto& prep = mla.prepare[static_cast<std::size_t>(mode)];
    std::array<ops::ActivationConsumerDesc, kMlaPrepareSlotCount> consumers;
    std::size_t count = 0;
    for (const auto& sub : prep.projs) {
        const auto& w = sub.proj.weight;
        consumers[count++] = {w.qtype, w.layout, sub.proj.policy, w.k, w.input_scale, w.n};
    }
    return ops::plan_activation_packet({consumers.data(), count}, rows, rows);
}

ops::KpoolTailStateView make_scratch_tail(MemorySpan span, const Tensor& working_offsets,
                                          std::int32_t batch) noexcept {
    return ops::KpoolTailStateView{
        .state           = ops::StateImageBatchView{span, working_offsets, working_offsets,
                                                    kMtpTailStride, batch},
        .raw_keys_field  = ops::StateFieldSlice{0U, kMtpTailKeysBytes, kMtpTailKeysBytes,
                                                DType::BF16, 1U},
        .raw_gates_field = ops::StateFieldSlice{kMtpTailKeysBytes, kMtpTailGatesBytes,
                                                kMtpTailGatesBytes, DType::BF16, 1U},
        .layer_idx       = 0U,
    };
}

} // namespace

Glm5NextMtpExecutor::Glm5NextMtpExecutor(const Glm5NextConfig& cfg,
                                         const Glm5NextContextLayout& layout,
                                         const Glm5NextWeights& weights,
                                         const model::ExecutionTopology& topo, model::RankId rank,
                                         MtpCommBindings comm, std::int32_t max_batch,
                                         std::int32_t public_vocab_size)
    : cfg_(cfg), text_(cfg.text), w_(weights), comm_(comm), rank_(topo.rank(rank)),
      kv_format_(layout.kv_format), max_batch_(max_batch) {
    if (!w_.mtp.loaded || layout.mtp_latent_track_id == UINT32_MAX ||
        layout.mtp_index_track_id == UINT32_MAX || max_batch <= 0) {
        throw std::invalid_argument("glm5next MTP: requires loaded weights and MTP history tracks");
    }

    auto require_group = [](model::ParallelCoordinate axis, comm::CollectiveGroup* group,
                            const char* name) {
        if (axis.size > 1U &&
            (group == nullptr || group->size() != axis.size || group->rank() != axis.rank)) {
            throw std::invalid_argument(std::string("glm5next MTP: missing or mismatched group ") +
                                        name);
        }
    };
    require_group(rank_.tp, comm_.tp, "TP");
    require_group(rank_.pcp, comm_.pcp, "PCP");
    require_group(rank_.dcp, comm_.dcp, "DCP");
    require_group(rank_.kv_cp, comm_.kv_cp, "KV_CP");
    require_group(rank_.vocab_tp, comm_.vocab_tp, "VocabTP");
    require_group(rank_.ep, comm_.ep, "EP");
    require_group(rank_.etp, comm_.etp, "ETP");

    parallel_comm_.tp_group    = comm_.tp;
    parallel_comm_.pcp_group   = comm_.pcp;
    parallel_comm_.dcp_group   = comm_.dcp;
    parallel_comm_.kv_cp_group = comm_.kv_cp;
    parallel_comm_.vtp_group   = comm_.vocab_tp;
    parallel_comm_.ep_group    = comm_.ep;
    parallel_comm_.etp_group   = comm_.etp;

    const std::int32_t eff_vocab =
        (public_vocab_size > 0 &&
         static_cast<std::uint32_t>(public_vocab_size) <= text_.vocab_size)
            ? public_vocab_size
            : static_cast<std::int32_t>(text_.vocab_size);

    const std::uint32_t replicas =
        common::resolve_vtp_peer_replicas(topo, rank).distinct_dp_ranks.size();
    const auto make_vocab = [&](const ProjWeight& head) {
        return common::CoupledVocabExecutor(common::CoupledVocabConfig{
            .vocab_size     = eff_vocab,
            .shard_begin    = w_.vocab_shard_begin,
            .shard_rows     = w_.vocab_shard_rows,
            .vtp_rank       = rank_.vocab_tp.rank,
            .vtp_size       = rank_.vocab_tp.size,
            .vtp_replicas   = replicas,
            .hidden_size    = static_cast<std::int32_t>(text_.hidden_size),
            .max_batch      = max_batch,
            .max_width      = 1,
            .lm_head_qtype  = head.weight.qtype,
            .lm_head_layout = head.weight.layout,
            .policy         = head.policy,
            .vtp_group      = comm_.vocab_tp,
        });
    };

    full_vocab_ = make_vocab(w_.mtp.output_head);
    if (w_.mtp.proposal.loaded) {
        if (w_.mtp.proposal.indexed) {
            throw std::invalid_argument("glm5next MTP: requires a full-vocabulary proposal head");
        }
        proposal_vocab_ = make_vocab(w_.mtp.proposal.head);
    }

    // Create an independent MoE backend for MTP so any weight/quant difference from main MoE
    // is handled cleanly without sharing main's MoeBackend instance.
    replicated_     = model::compute_ep_input_sharing_unsplit(topo, rank, true, true).fully_replicated;
    const auto spec = make_glm5next_moe_topology_spec(
        cfg_, w_.mtp.moe, rank_, parallel_comm_, max_batch, comm_.device_context,
        comm_.ep_wire_format, replicated_, comm::MoeRegime::Decode);
    if (spec.ep_size == 1U && spec.etp_size == 1U) {
        moe_bytes_ = moe_backend_workspace_bytes(cfg_, w_.mtp.moe, rank_, parallel_comm_, nullptr,
                                                 max_batch, replicated_, comm::MoeRegime::Decode);
    } else {
        auto plugin =
            comm::MoeBackendRegistry::instance().resolve(spec, comm_.moe_decode_backend);
        if (!plugin) { throw std::runtime_error("glm5next MTP: no matching MoE backend"); }
        backend_ = plugin->create(spec);
        backend_->prepare(spec);
        moe_bytes_  = backend_->workspace_bytes(spec);
        moe_output_ = backend_->plan_additive_output();
    }
}

void Glm5NextMtpExecutor::run_stem(const Tensor& ids, const Tensor& positions_1d,
                                   const Tensor& conditioning, const Tensor& vision_features,
                                   const Tensor& vision_columns,
                                   Tensor& residual, Tensor& input_normed, WorkspaceArena& ws,
                                   const ExecutionView& exec) const {
    const auto& m       = w_.mtp;
    const auto h        = static_cast<std::int32_t>(text_.hidden_size);
    const std::int32_t n = residual.ne[1];
    auto scope          = ws.scope();

    Tensor concat_buf = ws.alloc_tensor(DType::BF16, {2 * h, n});
    if (vision_features.data && vision_columns.data && vision_columns.numel() > 0) {
        auto inner = ws.scope();
        Tensor emb = ws.alloc_tensor(DType::BF16, {h, n});
        ops::embedding(ids.view({n}), w_.draft_token_embedding, emb, exec);
        ops::scatter(vision_features, vision_columns, emb, exec);
        ops::paired_rmsnorm_concat(emb, conditioning.view({h, n}), m.pre_fc_embedding_norm,
                                   m.pre_fc_hidden_norm, positions_1d.view({n}), text_.norm_epsilon,
                                   concat_buf, exec);
    } else {
        ops::embedding_paired_rmsnorm_concat(
            ids.view({n}), w_.draft_token_embedding, conditioning.view({h, n}),
            m.pre_fc_embedding_norm, m.pre_fc_hidden_norm, positions_1d.view({n}),
            text_.norm_epsilon, concat_buf, exec);
    }
    ops::linear(concat_buf, m.fc.weight, residual, m.fc.policy, ws, exec);
    if (input_normed.data) {
        ops::rmsnorm(residual, m.input_norm, input_normed, exec,
                     ops::RmsNormOptions{.epsilon = text_.norm_epsilon, .unit_offset = false});
    }
}

void Glm5NextMtpExecutor::run_moe(const Tensor& hidden, const Tensor& valid_columns, Tensor& output,
                                  WorkspaceArena& ws, const ExecutionView& exec, bool graph_capture,
                                  bool zero_source) const {
    const std::int32_t b = hidden.ne[1];
    auto scope = ws.scope();
    const bool split = !zero_source && moe_output_.shared_width;
    Tensor shared = split ? ws.alloc_tensor(DType::BF16, {static_cast<int>(moe_output_.shared_width), b}) : Tensor{};
    const MoeDispatchParams dp{
        .rank                = rank_,
        .comm                = parallel_comm_,
        .backend             = backend_.get(),
        .backend_bytes       = moe_bytes_,
        .slot_tokens         = b,
        .owned_begin         = 0U,
        .owned_count         = zero_source ? 0U : UINT32_MAX,
        .ep_input_replicated = replicated_,
        .graph_capture_mode  = graph_capture,
        .zero_source         = zero_source,
        .split_shared_output = split ? &shared : nullptr,
    };
    const ops::TokenValidity val = zero_source ? ops::TokenValidity{}
                                               : ops::TokenValidity{valid_columns, 1};
    run_moe_ffn(text_, w_.mtp.moe, dp, hidden, val, output, ws, exec);
    // The routed collective writes directly to output. Keep the BF16 rounding
    // boundary before the residual RMSNorm. Inactive draft rows are discarded
    // by the validity-aware vocabulary projection.
    if (split) ops::residual_add(shared, output, exec);
}

void Glm5NextMtpExecutor::materialize_history_ragged(const Glm5NextStepView& step,
                                                     const Glm5NextContextViews& ctx,
                                                     const MtpHistoryInput& input,
                                                     WorkspaceArena& ws,
                                                     const ExecutionView& exec) const {
    if (step.width != 0 || input.accepted_columns.data != nullptr ||
        input.commit_columns.data != nullptr) {
        throw std::invalid_argument("glm5next MTP: ragged history requires complete segments");
    }
    materialize(step, ctx, input, ws, exec);
}

void Glm5NextMtpExecutor::materialize_history_batched(const Glm5NextStepView& step,
                                                      const Glm5NextContextViews& ctx,
                                                      const MtpHistoryInput& input,
                                                      WorkspaceArena& ws,
                                                      const ExecutionView& exec) const {
    if (step.width == 0 ||
        (input.accepted_columns.data != nullptr) != (input.commit_columns.data != nullptr)) {
        throw std::invalid_argument(
            "glm5next MTP: batched history requires matching accepted_columns and commit_columns");
    }
    materialize(step, ctx, input, ws, exec);
}

void Glm5NextMtpExecutor::materialize(const Glm5NextStepView& s, const Glm5NextContextViews& ctx,
                                      const MtpHistoryInput& in, WorkspaceArena& ws,
                                      const ExecutionView& exec) const {
    auto scope            = ws.scope();
    const std::int32_t b  = s.batch;
    const auto h          = static_cast<std::int32_t>(text_.hidden_size);
    const auto di         = static_cast<std::int32_t>(text_.mla.index_dim);
    const bool ragged     = (s.width == 0);
    const std::int32_t w  = ragged ? s.pairs : s.width;
    const std::int32_t nb = ragged ? 1 : b;
    const std::int32_t n  = w * nb;
    const Tensor main     = in.conditioning.view({h, s.tokens});
    const auto state      = s.state(ctx);
    const auto tail       = ctx.mtp_kpool_tail(state);
    const bool has_caps   = !s.captures.empty();

    ops::RaggedBatchView pairs{};
    Tensor valid{};
    ops::KpoolRawRecordWriteView rec{};
    if (has_caps) {
        const std::int32_t rec_w = (n > 0) ? w : 1;
        const std::int32_t rec_b = (n > 0) ? nb : b;
        rec.raw_keys             = ragged ? ws.alloc_tensor(DType::BF16, {di, rec_w})
                                          : ws.alloc_tensor(DType::BF16, {di, rec_w, rec_b});
        rec.raw_gates            = ragged ? ws.alloc_tensor(DType::BF16, {di, rec_w})
                                          : ws.alloc_tensor(DType::BF16, {di, rec_w, rec_b});
        if (!ragged) {
            rec.offsets = ws.alloc_tensor(DType::I32, {rec_b});
            zero_device_bytes_kernel_async(rec.offsets.memory_span(), exec);
        }
    }

    if (n > 0) {
        Tensor ids    = ws.alloc_tensor(DType::I32, {w, nb});
        Tensor pos    = ws.alloc_tensor(DType::I32, {w, nb});
        Tensor paired = ws.alloc_tensor(DType::BF16, {h, w, nb});
        valid         = ws.alloc_tensor(DType::I32, {b});
        {
            auto pair_sc = ws.scope();
            Tensor prev  = ws.alloc_tensor(DType::BF16, {h, b});
            ops::gather_state_field(state, ctx.mtp_conditioning, 0U, s.live_rows, prev, exec);
            if (ragged) {
                pairs = ops::RaggedBatchView{s.pair_cu_seqlens, s.table_rows, pos.view({n}),
                                             b,                 n,            s.max_pairs};
                ops::prepare_causal_pairs(
                    ops::RaggedCausalPairInputs{
                        .ragged          = s.ragged(),
                        .hidden          = main,
                        .previous_hidden = prev,
                        .ids             = s.token_ids,
                        .positions       = s.positions,
                        .rope            = {},
                        .previous_rope   = {},
                        .input_segments  = {},
                        .previous_rows   = {},
                        .skip_first      = s.skip_first,
                    },
                    ops::RaggedCausalPairOutputs{
                        .ragged    = pairs,
                        .hidden    = paired.view({h, n}),
                        .ids       = ids.view({n}),
                        .positions = pos.view({n}),
                        .rope      = {},
                    },
                    exec);
            } else {
                const Tensor& prefix =
                    (in.accepted_columns.data != nullptr) ? in.accepted_columns : s.valid_columns;
                ops::prepare_causal_pairs(
                    ops::CausalPairInputs{
                        .hidden          = main.view({h, w, b}),
                        .previous_hidden = prev,
                        .ids             = s.token_ids,
                        .positions       = s.positions,
                        .rope            = {},
                        .previous_rope   = {},
                        .prefix          = prefix,
                        .skip_first      = s.skip_first,
                        .rows            = {},
                    },
                    ops::CausalPairOutputs{
                        .hidden    = paired,
                        .ids       = ids,
                        .positions = pos,
                        .lengths   = valid,
                        .rope      = {},
                    },
                    exec);
            }
        }

        Tensor x = ws.alloc_tensor(DType::BF16, {h, n});
        {
            auto stem_sc    = ws.scope();
            Tensor residual = ws.alloc_tensor(DType::BF16, {h, n});
            run_stem(ids.view({n}), pos.view({n}), paired, in.vision_features, in.vision_columns,
                     residual, x, ws, exec);
        }

        TextBatch hstep{};
        hstep.width         = w;
        hstep.batch         = nb;
        hstep.ragged        = ragged ? &pairs : nullptr;
        hstep.positions     = ragged ? pos.view({n}) : pos;
        hstep.table_rows    = s.table_rows;
        hstep.valid_columns = ragged ? Tensor{} : valid;
        const MlaCache cache{ctx.mtp_latent, ctx.mtp_index, tail, tail, 0U};
        // Without captures: rec is empty -> kpool_mla_prepare updates tail directly in-place.
        // With captures: rec is non-empty -> before_tail stays strictly read-only until extracted.
        run_mla_history(text_, w_.mtp.mla, kv_format_, x, hstep, cache, rec, ws, exec);
    }

    if (has_caps) {
        for (const auto& cap : s.captures) {
            const Tensor src        = s.src_state_offsets.slice(0, cap.row, 1);
            const auto dst          = ctx.state(src, cap.destination);
            const auto prefix_tail  = ctx.mtp_kpool_tail(dst);
            Tensor cap_keys{};
            Tensor cap_gates{};
            if (ragged) {
                const std::int32_t start = (cap.pair_count > 0) ? cap.pair_begin : 0;
                const std::int32_t count = std::max<std::int32_t>(1, cap.pair_count);
                cap_keys  = rec.raw_keys.slice(1, start, count);
                cap_gates = rec.raw_gates.slice(1, start, count);
            } else {
                cap_keys  = rec.raw_keys.slice(2, cap.row, 1);
                cap_gates = rec.raw_gates.slice(2, cap.row, 1);
            }
            const Tensor available = ragged ? cap.cap_cols : valid.slice(0, cap.row, 1);
            const ops::KpoolRawRecordReadView prefix_read{
                cap_keys,
                cap_gates,
                s.history_base.slice(0, cap.row, 1),
                available,
            };
            ops::kpool_tail_extract(prefix_tail, prefix_read, cap.cap_cols, prefix_tail, Tensor{},
                                    exec);
            ops::scatter_state_field(main.slice(1, cap.conditioning_column, 1), dst,
                                     ctx.mtp_conditioning, 0U, Tensor{}, exec);
        }
        // Now advance the live MTP tail from the recorded raw keys/gates.
        if (ragged) {
            if (n > 0) {
                ops::kpool_tail_extract(tail, rec.raw_keys, rec.raw_gates, pairs, tail, exec);
            }
        } else if (n > 0) {
            const ops::KpoolRawRecordReadView raw_read{rec.raw_keys, rec.raw_gates, s.history_base,
                                                       valid};
            ops::kpool_tail_extract(tail, raw_read, valid, tail, s.live_rows, exec);
        }
    }

    // Advance durable StateImage::mtp_conditioning (BF16 [H]).
    if (ragged) {
        ops::scatter_ragged_last_columns(main, s.ragged(), state, ctx.mtp_conditioning, 0U, exec);
    } else {
        const Tensor& columns =
            (in.commit_columns.data != nullptr) ? in.commit_columns : s.last_columns;
        ops::scatter_state_batch_columns(main.view({h, w, b}), columns, state, ctx.mtp_conditioning,
                                         0U, exec);
    }
}

void Glm5NextMtpExecutor::propose_chain_zero_source(std::int32_t batch, std::int32_t draft_steps,
                                                    model::ProposalHeadMode proposal_head,
                                                    WorkspaceArena& ws, const ExecutionView& exec,
                                                    bool graph_capture) const {
    if (batch <= 0 || draft_steps <= 0) { return; }
    const bool has_vtp = (full_vocab_.config().vtp_replicas > 1U);
    const bool has_ep  = (rank_.ep.size > 1U && backend_ != nullptr);
    if (!has_vtp && !has_ep) { return; }

    const bool dedicated = (proposal_head == model::ProposalHeadMode::Dedicated);
    if (dedicated && !w_.mtp.proposal.loaded) {
        throw std::invalid_argument("glm5next MTP: missing dedicated proposal head");
    }
    const auto& vocab = dedicated ? proposal_vocab_ : full_vocab_;
    const auto& head  = dedicated ? w_.mtp.proposal.head : w_.mtp.output_head;
    const auto h      = static_cast<std::int32_t>(text_.hidden_size);

    auto sc       = ws.scope();
    Tensor z_x    = ws.alloc_tensor(DType::BF16, {h, batch});
    Tensor z_y    = ws.alloc_tensor(DType::BF16, {h, batch});
    Tensor z_val  = ws.alloc_tensor(DType::I32, {batch});
    Tensor z_pos  = ws.alloc_tensor(DType::I32, {batch});
    Tensor z_out  = ws.alloc_tensor(DType::I32, {batch});
    zero_device_bytes_kernel_async(z_x.memory_span(), exec);
    zero_device_bytes_kernel_async(z_val.memory_span(), exec);
    zero_device_bytes_kernel_async(z_pos.memory_span(), exec);
    for (std::int32_t j = 0; j < draft_steps; ++j) {
        if (has_ep) { run_moe(z_x, z_val, z_y, ws, exec, graph_capture, /*zero_source=*/true); }
        if (has_vtp) { vocab.propose_top1(z_x, head.weight, z_pos, z_val, z_out, ws, exec); }
    }
}

void Glm5NextMtpExecutor::propose_chain(const Glm5NextStepView& s, const Glm5NextContextViews& ctx,
                                        const Tensor& anchors,
                                        model::ProposalHeadMode proposal_head, Tensor& drafts,
                                        WorkspaceArena& ws, const ExecutionView& exec,
                                        bool graph_capture) const {
    const std::int32_t b = s.batch;
    const std::int32_t k = s.width - 1;
    const auto h         = static_cast<std::int32_t>(text_.hidden_size);
    const auto top_k     = static_cast<std::int32_t>(text_.mla.pool_budget);
    if (b <= 0 || b > max_batch_ || k <= 0 || drafts.dtype != DType::I32 || drafts.ne[0] != k ||
        drafts.ne[1] != b || !drafts.is_contiguous()) {
        throw std::invalid_argument("glm5next MTP: invalid draft output shape");
    }
    const bool dedicated = (proposal_head == model::ProposalHeadMode::Dedicated);
    if (dedicated && !w_.mtp.proposal.loaded) {
        throw std::invalid_argument("glm5next MTP: missing dedicated proposal head");
    }
    const auto& vocab = dedicated ? proposal_vocab_ : full_vocab_;
    const auto& head  = dedicated ? w_.mtp.proposal.head : w_.mtp.output_head;
    const auto& m     = w_.mtp;

    auto scope      = ws.scope();
    Tensor previous = ws.alloc_tensor(DType::BF16, {h, b});
    ops::gather_state_field(s.state(ctx), ctx.mtp_conditioning, 0U, s.live_rows, previous, exec);

    Tensor rec_h0   = ws.alloc_tensor(DType::BF16, {h, b});
    Tensor rec_h1   = ws.alloc_tensor(DType::BF16, {h, b});
    Tensor residual = ws.alloc_tensor(DType::BF16, {h, b});
    Tensor x        = ws.alloc_tensor(DType::BF16, {h, b});
    Tensor y        = ws.alloc_tensor(DType::BF16, {h, b});
    Tensor sampled  = ws.alloc_tensor(DType::I32, {b});

    // Two disjoint scratch KPool tail slabs keep durable StateImage strictly read-only.
    const std::size_t slab_bytes = static_cast<std::size_t>(b) * kMtpTailStride;
    const auto scratch_tail_0 =
        make_scratch_tail(ws.alloc_bytes(slab_bytes, 256U), s.working_offsets, b);
    const auto scratch_tail_1 =
        make_scratch_tail(ws.alloc_bytes(slab_bytes, 256U), s.working_offsets, b);
    const auto durable_tail = ctx.mtp_kpool_tail(s.state(ctx));

    // Frozen sparse block selection reused across steps 1..K-1 when share_mtp_selection is enabled.
    const bool share_sel = text_.mla.share_mtp_selection && (k > 1);
    ops::SparseBlockSelection shared_sel{};
    if (share_sel) {
        shared_sel.block_ids     = ws.alloc_tensor(DType::I32, {top_k, 1, b});
        shared_sel.block_counts  = ws.alloc_tensor(DType::I32, {1, b});
        shared_sel.selection_end = ws.alloc_tensor(DType::I32, {1, b});
    }

    const auto full_plan = draft_input_plan(m.mla, MlaPrepareMode::Full, b);
    const auto reuse_plan = share_sel
                                ? draft_input_plan(m.mla, MlaPrepareMode::QueryAndHistory, b)
                                : full_plan;

    for (std::int32_t j = 0; j < k; ++j) {
        const Tensor pos        = s.draft_positions.slice(1, j, 1).view({1, b});
        const Tensor pos_1d     = pos.view({b});
        const Tensor valid      = s.draft_valid.slice(1, j, 1).view({b});
        const Tensor& cond_in   = (j == 0) ? previous : (((j - 1) & 1) == 0 ? rec_h0 : rec_h1);
        Tensor& cond_out        = ((j & 1) == 0) ? rec_h0 : rec_h1;

        const auto& plan = (share_sel && j > 0) ? reuse_plan : full_plan;
        Tensor stem_output = plan.packet_bytes ? Tensor{} : x;
        run_stem(j == 0 ? anchors.view({b}) : sampled, pos_1d, cond_in, Tensor{}, Tensor{},
                 residual, stem_output, ws, exec);

        const auto& before_tail =
            (j == 0) ? durable_tail : (((j & 1) == 1) ? scratch_tail_0 : scratch_tail_1);
        const auto& after_tail = ((j & 1) == 0) ? scratch_tail_0 : scratch_tail_1;

        TextBatch mstep{};
        mstep.width          = 1;
        mstep.batch          = b;
        mstep.positions      = pos;
        mstep.table_rows     = s.table_rows;
        mstep.valid_columns  = valid;
        mstep.base_positions = pos_1d;
        const MlaCache cache{ctx.mtp_latent, ctx.mtp_index, before_tail, after_tail, 0U};
        const MlaSelectionReuse reuse_sel =
            share_sel ? MlaSelectionReuse{&shared_sel, j > 0, Tensor{}} : MlaSelectionReuse{};

        {
            auto mla_scope = ws.scope();
            ops::ActivationPacket packet{};
            if (plan.packet_bytes) {
                packet.opaque_storage = ws.alloc_bytes(plan.packet_bytes, 256U);
                if (plan.requires_bf16) packet.bf16_view = x;
                ops::rmsnorm_to_packet(residual, m.input_norm, plan, packet, exec,
                                       {.epsilon = text_.norm_epsilon});
            }
            run_mla(text_, m.mla, kv_format_, rank_, parallel_comm_, x, mstep, cache,
                    ops::KpoolRawRecordWriteView{}, /*pcp_split=*/false, reuse_sel, y, ws, exec,
                    plan.packet_bytes ? &packet : nullptr);
        }
        group_all_reduce_sum(comm_.tp, y, exec);

        ops::rmsnorm(y, m.post_attention_norm, x, exec,
                     ops::RmsNormOptions{
                         .epsilon      = text_.norm_epsilon,
                         .unit_offset  = false,
                         .residual     = &residual,
                         .residual_out = &residual,
                     });

        run_moe(x, valid, y, ws, exec, graph_capture, /*zero_source=*/false);

        ops::rmsnorm(y, m.final_norm, cond_out, exec,
                     ops::RmsNormOptions{
                         .epsilon      = text_.norm_epsilon,
                         .unit_offset  = false,
                         .residual     = &residual,
                         .residual_out = &residual,
                     });

        vocab.propose_top1(cond_out, head.weight, pos_1d, valid, sampled, ws, exec);
        copy_rows_async(drafts.memory_span().subspan(
                            static_cast<std::size_t>(j) * sizeof(TokenId),
                            drafts.bytes() - static_cast<std::size_t>(j) * sizeof(TokenId)),
                        static_cast<std::size_t>(k) * sizeof(TokenId), sampled.const_memory_span(),
                        sizeof(TokenId), sizeof(TokenId), static_cast<std::size_t>(b), exec);
    }
}

std::size_t Glm5NextMtpExecutor::workspace_bytes(std::int32_t max_tokens,
                                                 std::int32_t max_batch) const {
    if (max_batch <= 0 || max_batch > max_batch_ || max_tokens <= 0) {
        throw std::invalid_argument("glm5next MTP: invalid workspace geometry");
    }
    const auto h       = static_cast<std::int32_t>(text_.hidden_size);
    const auto di      = static_cast<std::int32_t>(text_.mla.index_dim);
    const auto top_k   = static_cast<std::int32_t>(text_.mla.pool_budget);
    const std::int32_t b = max_batch;
    const std::int32_t n = std::max(max_tokens, max_batch);
    const auto& m      = w_.mtp;

    SizingArena ws;
    const auto reserve = [&](std::size_t bytes) {
        auto sc = ws.scope();
        (void)ws.alloc_bytes(bytes);
    };
    const auto stem_space = [&](std::int32_t cols, bool history) {
        auto sc = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {2 * h, cols});
        if (history) {
            auto inner = ws.scope();
            (void)ws.alloc_tensor(DType::BF16, {h, cols});
        }
        reserve(linear_scratch_bytes(m.fc, cols));
    };

    // 1. materialize_history (ragged / batched + optional prefix captures)
    {
        auto hist = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {di, n}); // rec.raw_keys
        (void)ws.alloc_tensor(DType::BF16, {di, n}); // rec.raw_gates
        (void)ws.alloc_tensor(DType::I32, {b});      // rec.offsets
        (void)ws.alloc_tensor(DType::I32, {n});      // ids
        (void)ws.alloc_tensor(DType::I32, {n});      // pos
        (void)ws.alloc_tensor(DType::BF16, {h, n});  // paired
        (void)ws.alloc_tensor(DType::I32, {b});      // valid
        {
            auto prev = ws.scope();
            (void)ws.alloc_tensor(DType::BF16, {h, b});
        }
        (void)ws.alloc_tensor(DType::BF16, {h, n}); // x
        {
            auto st = ws.scope();
            (void)ws.alloc_tensor(DType::BF16, {h, n}); // residual
            stem_space(n, true);
        }
        reserve(mla_workspace_bytes(text_, m.mla, kv_format_, rank_, n, b));
    }

    // 2. propose_chain (batched K steps with ping-pong scratch tails + optional shared selection)
    {
        auto prop = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {h, b}); // previous
        (void)ws.alloc_tensor(DType::BF16, {h, b}); // rec_h0
        (void)ws.alloc_tensor(DType::BF16, {h, b}); // rec_h1
        (void)ws.alloc_tensor(DType::BF16, {h, b}); // residual
        (void)ws.alloc_tensor(DType::BF16, {h, b}); // x
        (void)ws.alloc_tensor(DType::BF16, {h, b}); // y
        (void)ws.alloc_tensor(DType::I32, {b});     // sampled
        const std::size_t slab = static_cast<std::size_t>(b) * kMtpTailStride;
        (void)ws.alloc_bytes(slab, 256U);
        (void)ws.alloc_bytes(slab, 256U);
        if (text_.mla.share_mtp_selection) {
            (void)ws.alloc_tensor(DType::I32, {top_k, 1, b});
            (void)ws.alloc_tensor(DType::I32, {1, b});
            (void)ws.alloc_tensor(DType::I32, {1, b});
        }
        stem_space(b, false);
        {
            auto mla_scope = ws.scope();
            // Packet eligibility may change with the batch. Size the exact
            // single-batch plans used below each graph bucket.
            std::size_t bytes = 0;
            for (int rows = 1; rows <= b; ++rows) {
                bytes = std::max(bytes, draft_input_plan(
                    m.mla, MlaPrepareMode::Full, rows).packet_bytes);
                if (text_.mla.share_mtp_selection) {
                    bytes = std::max(bytes, draft_input_plan(
                        m.mla, MlaPrepareMode::QueryAndHistory, rows).packet_bytes);
                }
            }
            if (bytes) (void)ws.alloc_bytes(bytes, 256U);
            reserve(mla_workspace_bytes(text_, m.mla, kv_format_, rank_, b, b));
        }
        {
            auto moe_scope = ws.scope();
            if (moe_output_.shared_width)
                (void)ws.alloc_tensor(DType::BF16, {static_cast<int>(moe_output_.shared_width), b});
            reserve(moe_ffn_workspace_bytes(moe_bytes_));
        }
        reserve(common::CoupledVocabExecutor::workspace_bytes(full_vocab_.config()));
        if (w_.mtp.proposal.loaded) {
            reserve(common::CoupledVocabExecutor::workspace_bytes(proposal_vocab_.config()));
        }
    }

    // 3. propose_chain_zero_source
    {
        auto zs = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {h, b});
        (void)ws.alloc_tensor(DType::BF16, {h, b});
        (void)ws.alloc_tensor(DType::I32, {b});
        (void)ws.alloc_tensor(DType::I32, {b});
        (void)ws.alloc_tensor(DType::I32, {b});
        reserve(moe_ffn_workspace_bytes(moe_bytes_));
        reserve(common::CoupledVocabExecutor::workspace_bytes(full_vocab_.config()));
        if (w_.mtp.proposal.loaded) {
            reserve(common::CoupledVocabExecutor::workspace_bytes(proposal_vocab_.config()));
        }
    }

    return ws.peak_bytes();
}

} // namespace ninfer::models::glm5next
