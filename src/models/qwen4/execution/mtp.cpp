#include "qwen4/execution/mtp.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/sequence.h"
#include "qwen4/program/step_meta.h"
#include "qwen4/program/vision.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <type_traits>

namespace ninfer::models::qwen4 {
namespace {

void collective(comm::CollectiveGroup* group, comm::Collective op, const Tensor& src, Tensor& dst,
                const ExecutionView& exec) {
    const auto elements = op == comm::Collective::ReduceScatter ? dst.numel() : src.numel();
    group->enqueue({op, src.dtype, static_cast<std::size_t>(elements), comm::Reduction::Sum, 0},
                   src.const_memory_span(), dst.memory_span(), &exec);
}

std::size_t linear_bytes(const ProjWeight& p, int tokens) {
    const auto& w = p.weight;
    return ops::linear_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, p.policy, 1, tokens);
}

void project(const Tensor& x, const ProjWeight& p, Tensor& y, WorkspaceArena& ws,
             const ExecutionView& exec) {
    auto scope = ws.scope();
    ops::linear(x, p.weight, y, p.policy, ws, exec);
}

struct Projections {
    ops::QsaProjectionView qsa;
    Tensor gate;
};

// Keep physical segment order and the corresponding capacity query in one place.
template <class Arena>
Projections project_qsa(const QsaLayerWeights& weights, ops::AttentionHeadGeometry geometry,
                        const Tensor& x, int width, int batch, bool history, Arena& ws,
                        const ExecutionView* exec) {
    const int m = width * batch;
    const int d = geometry.head_dim, hq = geometry.query_heads, hk = geometry.kv_heads;
    const auto alloc = [&](int rows) { return ws.alloc_tensor(DType::BF16, {rows, m}); };
    auto k = alloc(d * hk), v = alloc(d * hk), ik = alloc(ops::kQsaIndexHeadDim);
    Tensor q, gate, iq;
    if (!history) {
        q    = alloc(d * hq);
        gate = alloc(d * hq);
    }
    if (!history || weights.packing == QsaProjPacking::Split2And4)
        iq = alloc(ops::kQsaIndexHeadDim * ops::kQsaIndexHeads);
    const auto split = [&](const ProjWeight& p, const auto&... outputs) {
        auto scope = ws.scope();
        if constexpr (std::is_same_v<Arena, SizingArena>) {
            const auto& w = p.weight;
            const std::array segments{outputs.ne[0]...};
            (void)ws.alloc_bytes(ops::linear_split_workspace_capacity_bytes(
                w.qtype, w.layout, segments, w.k, p.policy, 1, m));
        } else {
            const std::array slices{ops::SplitOutputSlice{outputs, 0, outputs.ne[0]}...};
            ops::linear_split(x, p.weight, slices, p.policy, ws, *exec);
        }
    };
    const auto individual = [&](const ProjWeight& p, Tensor& out) {
        if constexpr (std::is_same_v<Arena, SizingArena>) {
            auto scope = ws.scope();
            (void)ws.alloc_bytes(linear_bytes(p, m));
        } else {
            project(x, p, out, ws, *exec);
        }
    };
    switch (weights.packing) {
    case QsaProjPacking::Fused6Way:
        if (history)
            split(weights.history_kv_proj, k, v, ik);
        else
            split(weights.proj0, k, v, ik, q, gate, iq);
        break;
    case QsaProjPacking::Split2And4:
        if (!history) split(weights.proj0, q, gate);
        split(history ? weights.history_kv_proj : weights.proj1, k, v, iq, ik);
        break;
    case QsaProjPacking::Individual:
        individual(weights.k_proj, k);
        individual(weights.v_proj, v);
        individual(weights.ik_proj, ik);
        if (!history) {
            individual(weights.q_proj, q);
            individual(weights.g_proj, gate);
            individual(weights.iq_proj, iq);
        }
        break;
    }
    Projections out{};
    out.qsa.key       = k.view({d, hk, width, batch});
    out.qsa.value     = v.view({d, hk, width, batch});
    out.qsa.index_key = ik.view({ops::kQsaIndexHeadDim, width, batch});
    if (!history) {
        out.qsa.query       = q.view({d, hq, width, batch});
        out.qsa.index_query = iq.view({ops::kQsaIndexHeadDim, ops::kQsaIndexHeads, width, batch});
        out.gate            = gate.view({d, hq, width, batch});
    }
    return out;
}

ops::QsaRawRecordWriteView records(int width, int batch, WorkspaceArena& ws,
                                   const ExecutionView& exec, bool ragged = false) {
    Tensor offsets;
    if (!ragged) {
        offsets = ws.alloc_tensor(DType::I32, {batch});
        zero_device_bytes_kernel_async(offsets.memory_span(), exec);
    }
    return {ws.alloc_tensor(DType::BF16, {ops::kQsaIndexHeadDim, width, batch}),
            ws.alloc_tensor(DType::I32, {3, width, batch}), offsets};
}

ops::HcFinalMixWeights history_mix(const HcWeights& hc) { return {hc.mix.down, hc.mix.up}; }

comm::MoeTopologySpec make_moe_spec(const TextConfig& text, const MoeFfnWeights& m,
                                    const model::RankIdentity& rank,
                                    const MtpCommBindings& bindings, int max_batch,
                                    bool replicated) {
    comm::MoeTopologySpec spec{};
    spec.num_global_experts   = text.num_experts;
    spec.top_k                = text.num_experts_per_tok;
    spec.hidden_size          = text.hidden_size;
    spec.intermediate_size    = text.moe_intermediate_size / rank.etp.size;
    spec.ep_rank              = rank.ep.rank;
    spec.ep_size              = rank.ep.size;
    spec.etp_rank             = rank.etp.rank;
    spec.etp_size             = rank.etp.size;
    spec.host_offload_enabled = m.host_experts.has_value();
    spec.max_tokens_per_step  = max_batch;
    spec.weight_qtype         = m.device_experts.gate_up.format;
    spec.down_weight_qtype    = m.device_experts.down.format;
    spec.weight_layout        = m.device_experts.gate_up.layout;
    spec.down_weight_layout   = m.device_experts.down.layout;
    spec.gate_up_policy       = m.gate_up_policy;
    spec.down_policy          = m.down_policy;
    spec.ep_wire_format       = bindings.ep_wire_format;
    spec.ep_group             = bindings.ep;
    spec.etp_group            = bindings.etp;
    spec.shared_tp_group      = rank.ep.size > 1 ? bindings.etp : bindings.tp;
    spec.expert_cache         = bindings.expert_cache;
    spec.device_context       = bindings.device_context;
    spec.host_offload_busy    = bindings.host_offload_busy;
    spec.cpu_exec             = bindings.cpu_exec;
    spec.ep_input_replicated  = replicated;
    spec.calibrated_gate_up   = (m.calibration.gate_up_scales != nullptr ||
                                 (m.calibration.gate_up_scalar != 0.0F &&
                                  m.calibration.gate_up_scalar != 1.0F));
    spec.routing = {static_cast<int>(text.hidden_size),         static_cast<int>(text.num_experts),
                    static_cast<int>(text.num_experts_per_tok), ops::MoeRoutingKind::TopKSoftmax,
                    text.shared_expert_intermediate_size != 0,  true};
    if (spec.routing.has_shared_gate) {
        const auto& g = m.shared_gate_up;
        const auto& d = m.shared_down;
        spec.shared   = {ops::SharedExpertKind::Scaled,
                         {static_cast<int>(text.hidden_size), d.weight.k, g.weight.qtype,
                          d.weight.qtype, g.weight.layout, d.weight.layout, g.policy, d.policy}};
    }
    return spec;
}

} // namespace

Qwen4MtpExecutor::Qwen4MtpExecutor(const Qwen4Config& cfg, const Qwen4ContextLayout& layout,
                                   const Qwen4Weights& weights,
                                   const model::ExecutionTopology& topo, model::RankId rank,
                                   MtpCommBindings bindings, int max_batch, int public_vocab_size)
    : text_(cfg.text), w_(weights), comm_(bindings), rank_(topo.rank(rank)),
      kv_format_(layout.mtp_kv_format), max_batch_(max_batch) {
    if (!w_.mtp.loaded || layout.mtp_kv_track_id == UINT32_MAX || max_batch <= 0)
        throw std::invalid_argument("Qwen4 MTP requires loaded weights and history tracks");
    if ((rank_.attn_tp.size > 1 && !comm_.attn_tp) || (rank_.tp.size > 1 && !comm_.tp) ||
        (rank_.adp.size > 1 && !comm_.adp))
        throw std::invalid_argument("Missing Qwen4 MTP collective group");
    const int eff_vocab = (public_vocab_size > 0 &&
                           static_cast<std::uint32_t>(public_vocab_size) <= text_.vocab_size)
                              ? public_vocab_size
                              : static_cast<int>(text_.vocab_size);
    const auto& q = text_.qsa;
    const auto& a = w_.mtp.qsa;
    geometry_ = {static_cast<int>(q.head_dim), static_cast<int>(q.query_heads / rank_.attn_tp.size),
                 static_cast<int>(layout.local_qsa_kv_heads)};
    index_    = {static_cast<int>(q.index_dim), static_cast<int>(q.index_heads),
                 static_cast<int>(q.compression), static_cast<int>(q.block_budget), false};
    params_   = {{a.key_norm, a.index_key_norm, text_.rms_norm_eps, q.rope_theta, q.rotary_dim,
                  q.rope_sections, q.rope_interleaved},
                 a.query_norm,
                 a.index_query_norm};
    const auto make_vocab = [&](const ProjWeight& head) {
        const auto replicas =
            std::max(1U, rank_.vocab_tp.size / (rank_.attn_tp.size * rank_.pcp.size));
        return common::CoupledVocabExecutor({.vocab_size     = eff_vocab,
                                             .shard_begin    = w_.vocab_shard_begin,
                                             .shard_rows     = w_.vocab_shard_rows,
                                             .vtp_rank       = rank_.vocab_tp.rank,
                                             .vtp_size       = rank_.vocab_tp.size,
                                             .vtp_replicas   = replicas,
                                             .hidden_size    = static_cast<int>(text_.hidden_size),
                                             .max_batch      = max_batch,
                                             .lm_head_qtype  = head.weight.qtype,
                                             .lm_head_layout = head.weight.layout,
                                             .policy         = head.policy,
                                             .vtp_group      = comm_.vocab_tp});
    };
    full_vocab_ = make_vocab(w_.mtp.output_head);
    if (w_.mtp.proposal.loaded) {
        if (w_.mtp.proposal.indexed)
            throw std::invalid_argument("Qwen4 requires a full-vocabulary proposal head");
        proposal_vocab_ = make_vocab(w_.mtp.proposal.head);
    }
    if (!text_.is_moe) return;
    replicated_     = model::compute_ep_input_sharing(topo, rank).fully_replicated;
    const auto spec = make_moe_spec(text_, w_.mtp.moe, rank_, comm_, max_batch, replicated_);
    if (spec.ep_size == 1 && spec.etp_size == 1 && !spec.host_offload_enabled) {
        moe_.routing = spec.routing;
        moe_.shared  = spec.shared;
        moe_.routed  = {{spec.routing.hidden, static_cast<int>(spec.intermediate_size),
                         spec.weight_qtype, spec.down_weight_qtype, spec.weight_layout,
                         spec.down_weight_layout, spec.gate_up_policy, spec.down_policy},
                        spec.routing.experts,
                        spec.routing.top_k};
        moe_bytes_   = ops::fused_moe_workspace_capacity_bytes(
            moe_, ops::ExpertSubsetKind::All, DType::BF16, ops::MoeEpilogue::Write, 1, max_batch);
    } else {
        auto plugin = comm::MoeBackendRegistry::instance().select(spec);
        if (!plugin) throw std::runtime_error("No matching Qwen4 MTP MoE backend");
        backend_ = plugin->create(spec);
        backend_->prepare(spec);
        moe_bytes_ = backend_->workspace_bytes(spec);
    }
}

void Qwen4MtpExecutor::stem(const Tensor& ids, const Tensor& conditioning,
                            const VisionEmbeddings* vision, int slot_tokens, Tensor& residual,
                            Tensor& input, Tensor& injection, WorkspaceArena& ws,
                            const ExecutionView& exec) const {
    const auto& m = w_.mtp;
    const int h = text_.hidden_size, n = input.ne[1], channels = text_.residual_width();
    auto scope    = ws.scope();
    auto emb_proj = ws.alloc_tensor(DType::BF16, {h, n});
    {
        auto inner = ws.scope();
        auto emb   = ws.alloc_tensor(DType::BF16, {h, n});
        const ops::EmbeddingOptions opts{.vocab_begin = w_.vocab_shard_begin};
        if (full_vocab_.config().vtp_replicas > 1) {
            auto gather    = ws.scope();
            const int slot = std::max(n, slot_tokens);
            const int all  = slot * static_cast<int>(rank_.vocab_tp.size);
            auto local_ids = ids;
            auto local_emb = emb;
            if (slot > n) {
                local_ids = ws.alloc_tensor(DType::I32, {slot});
                local_emb = ws.alloc_tensor(DType::BF16, {h, slot});
                copy_bytes_async(local_ids.slice(0, 0, n).memory_span(), ids.const_memory_span(),
                                 exec);
                zero_device_bytes_kernel_async(local_ids.slice(0, n, slot - n).memory_span(), exec);
            }
            auto all_ids = ws.alloc_tensor(DType::I32, {all});
            auto all_emb = ws.alloc_tensor(DType::BF16, {h, all});
            collective(comm_.vocab_tp, comm::Collective::AllGather, local_ids, all_ids, exec);
            ops::embedding(all_ids, w_.draft_token_embedding, all_emb, exec, opts);
            collective(comm_.vocab_tp, comm::Collective::ReduceScatter, all_emb, local_emb, exec);
            if (slot > n)
                copy_bytes_async(emb.memory_span(), local_emb.slice(1, 0, n).const_memory_span(),
                                 exec);
        } else {
            ops::embedding(ids, w_.draft_token_embedding, emb, exec, opts);
            if (rank_.vocab_tp.size > 1)
                collective(comm_.vocab_tp, comm::Collective::AllReduce, emb, emb, exec);
        }
        if (vision) vision->inject(emb, exec);
        auto norm_emb = ws.alloc_tensor(DType::BF16, {h, n});
        ops::rmsnorm(emb, m.pre_fc_embedding_norm, norm_emb, exec,
                     {.epsilon = text_.rms_norm_eps, .unit_offset = true});
        project(norm_emb, m.fc_embedding, emb_proj, ws, exec);
    }
    {
        auto inner = ws.scope();
        // The pre-FC RMS is shared across all 4H values. The following FC shares
        // weights across streams. Per-stream RMS only begins inside the HC mix.
        auto norm = ws.alloc_tensor(DType::BF16, {channels, n});
        ops::rmsnorm(conditioning.view({channels, n}), m.pre_fc_hidden_norm, norm, exec,
                     {.epsilon = text_.rms_norm_eps, .unit_offset = true});
        auto flat = residual.view({h, ops::kHcStreams * n});
        project(norm.view({h, ops::kHcStreams * n}), m.fc_hidden, flat, ws, exec);
    }
    const auto& hc = m.attention_hc;
    if (injection.data) {
        ops::hc_combine_mix(residual, emb_proj, {}, hc.norm.view({h, ops::kHcStreams}),
                            text_.rms_norm_eps, hc.mix, ws, residual, input, injection, exec,
                            {hc.policy});
    } else {
        ops::hc_combine_mix(residual, emb_proj, {}, hc.norm.view({h, ops::kHcStreams}),
                            text_.rms_norm_eps, history_mix(hc), ws, residual, input, exec,
                            {hc.policy});
    }
}

void Qwen4MtpExecutor::materialize_history_ragged(const Qwen4StepView& step,
                                                  const Qwen4ContextViews& ctx,
                                                  const MtpHistoryInput& input, WorkspaceArena& ws,
                                                  const ExecutionView& exec) const {
    if (step.width || input.accepted_columns.data || input.commit_columns.data)
        throw std::invalid_argument("Qwen4 ragged history requires complete segments");
    materialize(step, ctx, input, ws, exec);
}

void Qwen4MtpExecutor::materialize_history_batched(const Qwen4StepView& step,
                                                   const Qwen4ContextViews& ctx,
                                                   const MtpHistoryInput& input, WorkspaceArena& ws,
                                                   const ExecutionView& exec) const {
    if (!step.width ||
        (input.accepted_columns.data != nullptr) != (input.commit_columns.data != nullptr))
        throw std::invalid_argument(
            "Qwen4 batched history needs matching prefix counts and selectors");
    materialize(step, ctx, input, ws, exec);
}

void Qwen4MtpExecutor::materialize(const Qwen4StepView& s, const Qwen4ContextViews& ctx,
                                   const MtpHistoryInput& in, WorkspaceArena& ws,
                                   const ExecutionView& exec) const {
    auto scope  = ws.scope();
    const int b = s.batch, h = text_.hidden_size, channels = text_.residual_width();
    const bool ragged = s.width == 0;
    const int width = ragged ? s.pairs : s.width, batch = ragged ? 1 : b;
    const int n     = width * batch;
    const auto main = in.conditioning.view({channels, s.tokens});
    auto state      = s.state(ctx);
    const auto tail = ctx.mtp_tail(state);
    ops::RaggedBatchView pairs{};
    Tensor valid;
    auto rec = n ? records(width, batch, ws, exec, ragged) : records(1, b, ws, exec);
    if (n) {
        auto ids    = ws.alloc_tensor(DType::I32, {width, batch});
        auto pos    = ws.alloc_tensor(DType::I32, {width, batch});
        auto rope   = ws.alloc_tensor(DType::I32, {width, 3, batch});
        auto paired = ws.alloc_tensor(DType::BF16, {channels, width, batch});
        valid       = ws.alloc_tensor(DType::I32, {b});
        {
            auto pair_scope = ws.scope();
            auto prev       = ws.alloc_tensor(DType::BF16, {channels, b});
            ops::gather_state_field(state, ctx.mtp_conditioning, 0, s.live_rows, prev, exec);
            if (ragged) {
                pairs = {s.pair_cu_seqlens, s.table_rows, pos, b, n, s.max_pairs};
                ops::prepare_causal_pairs(
                    ops::RaggedCausalPairInputs{s.ragged(),
                                                main,
                                                prev,
                                                s.token_ids,
                                                s.positions,
                                                s.rope_positions,
                                                s.previous_rope,
                                                {},
                                                {},
                                                s.skip_first},
                    ops::RaggedCausalPairOutputs{pairs, paired, ids, pos, rope}, exec);
            } else {
                const auto& prefix =
                    in.accepted_columns.data ? in.accepted_columns : s.valid_columns;
                ops::prepare_causal_pairs(ops::CausalPairInputs{main.view({channels, width, b}),
                                                                prev,
                                                                s.token_ids,
                                                                s.positions,
                                                                s.rope_positions,
                                                                s.previous_rope,
                                                                prefix,
                                                                s.skip_first,
                                                                {}},
                                          ops::CausalPairOutputs{paired, ids, pos, valid, rope},
                                          exec);
            }
        }
        auto x = ws.alloc_tensor(DType::BF16, {h, n});
        {
            auto stem_scope = ws.scope();
            auto residual   = ws.alloc_tensor(DType::BF16, {h, ops::kHcStreams, n});
            Tensor no_injection;
            stem(ids.view({n}), paired, in.vision, in.slot_tokens, residual, x, no_injection, ws,
                 exec);
        }
        const auto proj = project_qsa(w_.mtp.qsa, geometry_, x, width, batch, true, ws, &exec);
        const ops::QsaKvProjectionView kv{proj.qsa.key, proj.qsa.value, proj.qsa.index_key};
        if (ragged) {
            ops::qsa_prepare_kv(kv, params_.kv, pairs, rope, tail, ctx.mtp_kv, ctx.mtp_qsa_index, 0,
                                rec, exec);
        } else {
            ops::qsa_prepare_kv(kv, params_.kv, pos, valid, s.table_rows, rope, tail, ctx.mtp_kv,
                                ctx.mtp_qsa_index, 0, rec, exec);
        }
    } else if (in.slot_tokens > 0 && full_vocab_.config().vtp_replicas > 1) {
        // A rank with only initial single-token prompts still joins the coupled embedding.
        auto scratch   = ws.scope();
        const int slot = in.slot_tokens, all = slot * static_cast<int>(rank_.vocab_tp.size);
        auto ids     = ws.alloc_tensor(DType::I32, {slot});
        auto emb     = ws.alloc_tensor(DType::BF16, {h, slot});
        auto all_ids = ws.alloc_tensor(DType::I32, {all});
        auto all_emb = ws.alloc_tensor(DType::BF16, {h, all});
        zero_device_bytes_kernel_async(ids.memory_span(), exec);
        collective(comm_.vocab_tp, comm::Collective::AllGather, ids, all_ids, exec);
        ops::embedding(all_ids, w_.draft_token_embedding, all_emb, exec,
                       {.vocab_begin = w_.vocab_shard_begin});
        collective(comm_.vocab_tp, comm::Collective::ReduceScatter, all_emb, emb, exec);
    }

    // Extract every requested prefix before an in-place live update can consume the source.
    for (const auto& cap : s.captures) {
        const auto src         = s.src_state_offsets.slice(0, cap.row, 1);
        const auto dst         = ctx.state(src, cap.destination);
        const auto prefix_tail = ctx.mtp_tail(dst);
        const int start        = cap.pair_count ? cap.pair_begin : 0;
        const int count        = std::max(1, cap.pair_count);
        const auto slice       = [&](const Tensor& t) {
            return t.view({t.ne[0], n ? n : b}).slice(1, start, count);
        };
        // A planned checkpoint can lie beyond this round's acceptance. Such slots are
        // discarded by the caller. Never read unwritten raw records from the rejected suffix.
        const auto available = ragged ? cap.cap_cols : valid.slice(0, cap.row, 1);
        const ops::QsaRawRecordReadView prefix{slice(rec.raw_keys), slice(rec.rope_positions),
                                               s.history_base.slice(0, cap.row, 1), available};
        ops::qsa_tail_extract(prefix_tail, prefix, cap.cap_cols, prefix_tail, {}, exec);
        ops::scatter_state_field(main.slice(1, cap.conditioning_column, 1), dst,
                                 ctx.mtp_conditioning, 0, {}, exec);
    }
    if (ragged) {
        if (n) {
            ops::qsa_tail_extract(tail, rec.raw_keys, rec.rope_positions, pairs, tail, exec);
        } else {
            const ops::QsaRawRecordReadView empty{rec.raw_keys, rec.rope_positions, s.history_base,
                                                  rec.offsets};
            ops::qsa_tail_extract(tail, empty, rec.offsets, tail, s.live_rows, exec);
        }
        ops::scatter_ragged_last_columns(main, s.ragged(), state, ctx.mtp_conditioning, 0, exec);
    } else {
        const ops::QsaRawRecordReadView raw{rec.raw_keys, rec.rope_positions, s.history_base,
                                            valid};
        ops::qsa_tail_extract(tail, raw, valid, tail, s.live_rows, exec);
        const auto& columns = in.commit_columns.data ? in.commit_columns : s.last_columns;
        ops::scatter_state_batch_columns(main.view({channels, width, b}), columns, state,
                                         ctx.mtp_conditioning, 0, exec);
    }
}

void Qwen4MtpExecutor::feed_forward(const Tensor& x, const Tensor& valid, Tensor& output,
                                    WorkspaceArena& ws, const ExecutionView& exec,
                                    bool graph_capture) const {
    auto scope  = ws.scope();
    const int b = x.ne[1], h = x.ne[0];
    if (!text_.is_moe) {
        const auto& dense = w_.mtp.dense;
        auto input        = x;
        auto result       = output;
        const int tokens  = b * static_cast<int>(rank_.adp.size);
        if (rank_.adp.size > 1) {
            input  = ws.alloc_tensor(DType::BF16, {h, tokens});
            result = ws.alloc_tensor(DType::BF16, {h, tokens});
            collective(comm_.adp, comm::Collective::AllGather, x, input, exec);
        }
        auto mid = ws.alloc_tensor(DType::BF16, {dense.down.weight.k, tokens});
        {
            auto inner = ws.scope();
            ops::linear_swiglu(input, dense.gate_up.weight, mid, dense.gate_up.policy, ws, exec);
        }
        project(mid, dense.down, result, ws, exec);
        if (rank_.tp.size > 1)
            collective(comm_.tp, comm::Collective::AllReduce, result, result, exec);
        if (rank_.adp.size > 1)
            copy_bytes_async(output.memory_span(),
                             result.slice(1, rank_.adp.rank * b, b).const_memory_span(), exec);
        return;
    }
    const auto& moe = w_.mtp.moe;
    const ops::MoeRoutingInputs routing{moe.control, {}};
    const ops::SharedExpertWeights shared{moe.shared_gate_up.weight, moe.shared_down.weight};
    const ops::MoeExecOptions opts{.validity = {valid, 1}};
    if (!backend_) {
        const ops::FusedMoeWeights weights{routing, {moe.device_experts, moe.calibration}, shared};
        ops::fused_moe(x, moe_, weights, {}, ops::MoeEpilogue::Write, output, ws, exec, opts);
        return;
    }
    comm::MoeDispatchInput input{};
    input.hidden              = x;
    input.routing_weights     = routing;
    input.shared_weights      = shared;
    input.calibration         = moe.calibration;
    input.exec_options        = opts;
    input.active_tokens       = b;
    input.slot_tokens         = b;
    input.ep_input_replicated = replicated_;
    input.graph_capture_mode  = graph_capture;
    input.host_experts        = moe.host_experts;
    // The MTP expert bank follows the local pipeline stage's Main banks.
    input.offload_bank = ExpertBankId{static_cast<std::uint32_t>(w_.layers.size())};
    const auto result  = backend_->dispatch_and_compute(input, moe.device_experts, output,
                                                        ws.alloc_bytes(moe_bytes_), exec);
    if (result.overflowed) throw std::runtime_error("Qwen4 MTP expert dispatch overflow");
}

void Qwen4MtpExecutor::materialize_history_zero_source(int slot_tokens, WorkspaceArena& ws,
                                                     const ExecutionView& exec) const {
    if (slot_tokens <= 0 || full_vocab_.config().vtp_replicas <= 1U) { return; }
    auto scratch   = ws.scope();
    const int h    = static_cast<int>(text_.hidden_size);
    const int slot = slot_tokens;
    const int all  = slot * static_cast<int>(rank_.vocab_tp.size);
    auto ids       = ws.alloc_tensor(DType::I32, {slot});
    auto emb       = ws.alloc_tensor(DType::BF16, {h, slot});
    auto all_ids   = ws.alloc_tensor(DType::I32, {all});
    auto all_emb   = ws.alloc_tensor(DType::BF16, {h, all});
    zero_device_bytes_kernel_async(ids.memory_span(), exec);
    collective(comm_.vocab_tp, comm::Collective::AllGather, ids, all_ids, exec);
    ops::embedding(all_ids, w_.draft_token_embedding, all_emb, exec,
                   {.vocab_begin = w_.vocab_shard_begin});
    collective(comm_.vocab_tp, comm::Collective::ReduceScatter, all_emb, emb, exec);
}

void Qwen4MtpExecutor::propose_chain_zero_source(int batch, int draft_steps,
                                                 model::ProposalHeadMode mode, WorkspaceArena& ws,
                                                 const ExecutionView& exec,
                                                 bool graph_capture) const {
    if (batch <= 0 || draft_steps <= 0) { return; }
    const bool has_vtp = (full_vocab_.config().vtp_replicas > 1U);
    const bool has_ep  = (text_.is_moe && rank_.ep.size > 1U && backend_ != nullptr);
    if (!has_vtp && !has_ep) { return; }
    const int h          = static_cast<int>(text_.hidden_size);
    const bool dedicated = mode == model::ProposalHeadMode::Dedicated;
    if (dedicated && !w_.mtp.proposal.loaded)
        throw std::invalid_argument("Qwen4 MTP missing dedicated proposal head");
    const auto& vocab    = dedicated ? proposal_vocab_ : full_vocab_;
    const auto& head     = dedicated ? w_.mtp.proposal.head : w_.mtp.output_head;
    auto scope           = ws.scope();
    Tensor z_x           = ws.alloc_tensor(DType::BF16, {h, batch});
    Tensor z_y           = ws.alloc_tensor(DType::BF16, {h, batch});
    Tensor z_valid       = ws.alloc_tensor(DType::I32, {batch});
    Tensor z_pos         = ws.alloc_tensor(DType::I32, {batch});
    Tensor z_out         = ws.alloc_tensor(DType::I32, {batch});
    zero_device_bytes_kernel_async(z_x.memory_span(), exec);
    zero_device_bytes_kernel_async(z_valid.memory_span(), exec);
    zero_device_bytes_kernel_async(z_pos.memory_span(), exec);
    for (int j = 0; j < draft_steps; ++j) {
        if (has_vtp) { materialize_history_zero_source(batch, ws, exec); }
        if (has_ep) { feed_forward(z_x, z_valid, z_y, ws, exec, graph_capture); }
        if (has_vtp) {
            vocab.propose_top1(z_x, head.weight, z_pos, z_valid, z_out, ws, exec);
        }
    }
}

void Qwen4MtpExecutor::propose_chain(const Qwen4StepView& s, const Qwen4ContextViews& ctx,
                                     const Tensor& anchors, model::ProposalHeadMode mode,
                                     Tensor& drafts, WorkspaceArena& ws, const ExecutionView& exec,
                                     bool graph_capture) const {
    const int b = s.batch, k = s.width - 1, h = text_.hidden_size;
    if (b <= 0 || b > max_batch_ || k <= 0 || drafts.dtype != DType::I32 || drafts.ne[0] != k ||
        drafts.ne[1] != b || !drafts.is_contiguous())
        throw std::invalid_argument("Invalid Qwen4 draft shape");
    const bool dedicated = mode == model::ProposalHeadMode::Dedicated;
    if (dedicated && !w_.mtp.proposal.loaded)
        throw std::invalid_argument("Qwen4 MTP missing dedicated proposal head");
    const auto& vocab    = dedicated ? proposal_vocab_ : full_vocab_;
    const auto& head     = dedicated ? w_.mtp.proposal.head : w_.mtp.output_head;
    const auto& m        = w_.mtp;
    auto scope           = ws.scope();
    auto residual        = ws.alloc_tensor(DType::BF16, {h, ops::kHcStreams, b});
    auto previous        = residual.view({static_cast<int>(text_.residual_width()), b});
    ops::gather_state_field(s.state(ctx), ctx.mtp_conditioning, 0, s.live_rows, previous, exec);
    auto x        = ws.alloc_tensor(DType::BF16, {h, b});
    auto y        = ws.alloc_tensor(DType::BF16, {h, b});
    auto attn_inj = ws.alloc_tensor(DType::FP32, {ops::kHcStreams, b});
    auto ffn_inj  = ws.alloc_tensor(DType::FP32, {ops::kHcStreams, b});
    auto sampled  = ws.alloc_tensor(DType::I32, {b});
    auto rec      = records(1, b, ws, exec);
    const ops::QsaTailStateView working{
        {ws.alloc_bytes(b * mtp_tail_stride), s.working_offsets, s.working_offsets, mtp_tail_stride,
         b},
        {0, mtp_tail_key_bytes, mtp_tail_key_bytes, DType::BF16, 1},
        {mtp_tail_key_bytes, mtp_tail_rope_bytes, mtp_tail_rope_bytes, DType::I32, 1},
        0};
    auto tail = ctx.mtp_tail(s.state(ctx));
    for (int j = 0; j < k; ++j) {
        const auto pos   = s.draft_positions.slice(1, j, 1).view({1, b});
        const auto valid = s.draft_valid.slice(1, j, 1).view({b});
        const auto rope  = s.draft_rope.slice(2, j, 1).view({1, 3, b});
        stem(j == 0 ? anchors.view({b}) : sampled, previous, nullptr, b, residual, x, attn_inj, ws,
             exec);
        {
            auto scratch = ws.scope();
            auto proj    = project_qsa(m.qsa, geometry_, x, 1, b, false, ws, &exec);
            auto& p      = proj.qsa;
            ops::qsa_prepare(p, params_, pos, valid, s.table_rows, rope, tail, ctx.mtp_kv,
                             ctx.mtp_qsa_index, 0, rec, p.query, p.index_query, exec);
            ops::SparseBlockSelection selected{ws.alloc_tensor(DType::I32, {index_.top_k, 1, b}),
                                               ws.alloc_tensor(DType::I32, {1, b})};
            {
                auto inner = ws.scope();
                ops::sparse_block_indexer(p.index_query, {}, ctx.mtp_qsa_index, 0, pos, valid,
                                          s.table_rows, index_, ws, selected, exec);
            }
            auto attn =
                ws.alloc_tensor(DType::BF16, {geometry_.head_dim, geometry_.query_heads, 1, b});
            {
                auto inner = ws.scope();
                ops::qsa_sparse_gqa(p.query, proj.gate, ctx.mtp_kv, 0, pos, valid, s.table_rows,
                                    selected, geometry_, ws, attn, exec);
            }
            ops::qsa_tail_extract(tail, {rec.raw_keys, rec.rope_positions, pos.view({b}), valid},
                                  valid, working, valid, exec);
            tail = working;
            project(attn.view({geometry_.head_dim * geometry_.query_heads, b}), m.qsa.output, y, ws,
                    exec);
            if (rank_.attn_tp.size > 1)
                collective(comm_.attn_tp, comm::Collective::AllReduce, y, y, exec);
        }
        {
            auto scratch = ws.scope();
            ops::hc_combine_mix(residual, y, attn_inj, m.ffn_hc.norm.view({h, ops::kHcStreams}),
                                text_.rms_norm_eps, m.ffn_hc.mix, ws, residual, x, ffn_inj, exec,
                                {m.ffn_hc.policy});
        }
        feed_forward(x, valid, y, ws, exec, graph_capture);
        {
            auto scratch = ws.scope();
            ops::hc_combine_mix(residual, y, ffn_inj, m.final_hc.norm.view({h, ops::kHcStreams}),
                                text_.rms_norm_eps, m.final_hc.mix, ws, residual, x, exec,
                                {m.final_hc.policy});
        }
        vocab.propose_top1(x, head.weight, pos.view({b}), valid, sampled, ws, exec);
        copy_rows_async(
            drafts.memory_span().subspan(j * sizeof(TokenId), drafts.bytes() - j * sizeof(TokenId)),
            k * sizeof(TokenId), sampled.const_memory_span(), sizeof(TokenId), sizeof(TokenId), b,
            exec);
    }
}

std::size_t Qwen4MtpExecutor::workspace_bytes(int max_tokens, int max_batch) const {
    if (max_batch <= 0 || max_batch > max_batch_ || max_tokens <= 0)
        throw std::invalid_argument("Invalid Qwen4 MTP workspace geometry");
    const int h = text_.hidden_size, streams = ops::kHcStreams;
    const int b = max_batch, n = std::max(max_tokens, max_batch);
    const auto& m  = w_.mtp;
    const auto& hc = m.attention_hc;
    SizingArena ws;
    const auto reserve = [&](std::size_t bytes) {
        auto scope = ws.scope();
        (void)ws.alloc_bytes(bytes);
    };
    const auto record_space = [&](int cols) {
        (void)ws.alloc_tensor(DType::I32, {b});
        (void)ws.alloc_tensor(DType::BF16, {ops::kQsaIndexHeadDim, cols});
        (void)ws.alloc_tensor(DType::I32, {3, cols});
    };
    const auto stem_space = [&](int cols, bool history) {
        auto scope = ws.scope();
        (void)ws.alloc_tensor(DType::BF16, {h, cols});
        {
            auto inner = ws.scope();
            (void)ws.alloc_tensor(DType::BF16, {h, cols});
            if (full_vocab_.config().vtp_replicas > 1) {
                auto gather   = ws.scope();
                const int all = cols * static_cast<int>(rank_.vocab_tp.size);
                (void)ws.alloc_tensor(DType::I32, {cols});
                (void)ws.alloc_tensor(DType::BF16, {h, cols});
                (void)ws.alloc_tensor(DType::I32, {all});
                (void)ws.alloc_tensor(DType::BF16, {h, all});
            }
            (void)ws.alloc_tensor(DType::BF16, {h, cols});
            reserve(linear_bytes(m.fc_embedding, cols));
        }
        {
            auto inner = ws.scope();
            (void)ws.alloc_tensor(DType::BF16, {h * streams, cols});
            reserve(linear_bytes(m.fc_hidden, streams * cols));
        }
        reserve(history ? ops::hc_combine_mix_workspace_capacity_bytes(history_mix(hc), h, 1, cols,
                                                                       {hc.policy})
                        : ops::hc_combine_mix_workspace_capacity_bytes(hc.mix, h, 1, cols,
                                                                       {hc.policy}));
    };
    {
        auto history = ws.scope();
        record_space(n);
        (void)ws.alloc_tensor(DType::I32, {n});
        (void)ws.alloc_tensor(DType::I32, {n});
        (void)ws.alloc_tensor(DType::I32, {3, n});
        (void)ws.alloc_tensor(DType::BF16, {h * streams, n});
        (void)ws.alloc_tensor(DType::I32, {b});
        {
            auto previous = ws.scope();
            (void)ws.alloc_tensor(DType::BF16, {h * streams, b});
        }
        auto x = ws.alloc_tensor(DType::BF16, {h, n});
        {
            auto inner = ws.scope();
            (void)ws.alloc_tensor(DType::BF16, {h, streams, n});
            stem_space(n, true);
        }
        (void)project_qsa(m.qsa, geometry_, x, n, 1, true, ws, nullptr);
    }
    (void)ws.alloc_tensor(DType::BF16, {h, streams, b});
    auto x = ws.alloc_tensor(DType::BF16, {h, b});
    (void)ws.alloc_tensor(DType::BF16, {h, b});
    (void)ws.alloc_tensor(DType::FP32, {streams, b});
    (void)ws.alloc_tensor(DType::FP32, {streams, b});
    (void)ws.alloc_tensor(DType::I32, {b});
    record_space(b);
    (void)ws.alloc_bytes(b * mtp_tail_stride);
    stem_space(b, false);
    {
        auto attention = ws.scope();
        (void)project_qsa(m.qsa, geometry_, x, 1, b, false, ws, nullptr);
        (void)ws.alloc_tensor(DType::I32, {index_.top_k, b});
        (void)ws.alloc_tensor(DType::I32, {b});
        reserve(ops::sparse_block_indexer_workspace_capacity_bytes(index_, b, 1, 1));
        (void)ws.alloc_tensor(DType::BF16, {geometry_.head_dim, geometry_.query_heads, b});
        reserve(ops::qsa_sparse_gqa_workspace_capacity_bytes(geometry_, kv_format_, 1, 1, b));
        reserve(linear_bytes(m.qsa.output, b));
    }
    reserve(ops::hc_combine_mix_workspace_capacity_bytes(m.ffn_hc.mix, h, 1, b, {m.ffn_hc.policy}));
    if (text_.is_moe) {
        reserve(moe_bytes_);
    } else {
        auto dense       = ws.scope();
        const auto& gu   = m.dense.gate_up;
        const auto& down = m.dense.down;
        const int tokens = b * static_cast<int>(rank_.adp.size);
        if (rank_.adp.size > 1) {
            (void)ws.alloc_tensor(DType::BF16, {h, tokens});
            (void)ws.alloc_tensor(DType::BF16, {h, tokens});
        }
        (void)ws.alloc_tensor(DType::BF16, {down.weight.k, tokens});
        reserve(ops::linear_swiglu_workspace_capacity_bytes(
            gu.weight.qtype, gu.weight.layout, gu.weight.n, gu.weight.k, gu.policy, 1, tokens));
        reserve(linear_bytes(down, tokens));
    }
    reserve(
        ops::hc_combine_mix_workspace_capacity_bytes(m.final_hc.mix, h, 1, b, {m.final_hc.policy}));
    reserve(common::CoupledVocabExecutor::workspace_bytes(full_vocab_.config()));
    if (w_.mtp.proposal.loaded)
        reserve(common::CoupledVocabExecutor::workspace_bytes(proposal_vocab_.config()));
    return ws.peak_bytes();
}

} // namespace ninfer::models::qwen4
