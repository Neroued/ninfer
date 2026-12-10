#include "models/qwen3_5/execution/mtp.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::models::qwen3_5 {
namespace {

Tensor mtp_dcp_gather_q(comm::CollectiveGroup* dcp_group, const Tensor& q_loc, std::int32_t Hq,
                        std::int32_t D, std::int32_t T, std::uint32_t dcp_size, WorkspaceArena& ws,
                        const ExecutionView& exec) {
    const std::int32_t dcp    = static_cast<std::int32_t>(dcp_size);
    const std::int32_t Hq_dcp = Hq * dcp;
    Tensor q_ag               = ws.alloc_tensor(DType::BF16, {Hq * D, T, dcp});
    group_all_gather(dcp_group, q_loc, q_ag, exec);
    if (T == 1) { return q_ag.view({D, Hq_dcp, 1}); }
    Tensor q_out = ws.alloc_tensor(DType::BF16, {D, Hq_dcp, T});
    const std::size_t cw = static_cast<std::size_t>(Hq) * static_cast<std::size_t>(D) * 2U;
    const std::size_t fw = static_cast<std::size_t>(Hq_dcp) * static_cast<std::size_t>(D) * 2U;
    const std::size_t rb = cw * static_cast<std::size_t>(T);
    for (std::int32_t r = 0; r < dcp; ++r) {
        copy_rows_async(q_out.memory_span().subspan(static_cast<std::size_t>(r) * cw,
                                                    q_out.bytes() - static_cast<std::size_t>(r) * cw),
                        fw, q_ag.const_memory_span().subspan(static_cast<std::size_t>(r) * rb, rb),
                        cw, cw, static_cast<std::size_t>(T), exec);
    }
    return q_out;
}

void mtp_dcp_extract(const Tensor& g_outs_dcp, const Tensor& g_lses_dcp, Tensor& g_outs_loc,
                     Tensor& g_lses_loc, std::int32_t Hq, std::int32_t D, std::int32_t T,
                     std::uint32_t dcp_rank, std::uint32_t dcp_size, std::uint32_t kv_cp,
                     const ExecutionView& exec) {
    const std::int32_t Hq_dcp = Hq * static_cast<std::int32_t>(dcp_size);
    const std::size_t low     = static_cast<std::size_t>(Hq) * static_cast<std::size_t>(D) * 2U;
    const std::size_t fow     = static_cast<std::size_t>(Hq_dcp) * static_cast<std::size_t>(D) * 2U;
    const std::size_t llw     = static_cast<std::size_t>(Hq) * 4U;
    const std::size_t flw     = static_cast<std::size_t>(Hq_dcp) * 4U;
    for (std::uint32_t c = 0; c < kv_cp; ++c) {
        const std::size_t so =
            static_cast<std::size_t>(c) * fow * T + static_cast<std::size_t>(dcp_rank) * low;
        const std::size_t doff = static_cast<std::size_t>(c) * low * T;
        copy_rows_async(g_outs_loc.memory_span().subspan(doff, low * T), low,
                        g_outs_dcp.const_memory_span().subspan(so, g_outs_dcp.bytes() - so), fow,
                        low, static_cast<std::size_t>(T), exec);
        const std::size_t sl =
            static_cast<std::size_t>(c) * flw * T + static_cast<std::size_t>(dcp_rank) * llw;
        const std::size_t dloff = static_cast<std::size_t>(c) * llw * T;
        copy_rows_async(g_lses_loc.memory_span().subspan(dloff, llw * T), llw,
                        g_lses_dcp.const_memory_span().subspan(sl, g_lses_dcp.bytes() - sl), flw,
                        llw, static_cast<std::size_t>(T), exec);
    }
}

} // namespace

Qwen35MtpExecutor::Qwen35MtpExecutor(const Qwen35Config& cfg, const Qwen35ContextLayout& ctx_layout,
                                     const Qwen35Weights& weights,
                                     const model::ExecutionTopology& topo, model::RankId rank,
                                     ParallelCommBindings comm, std::int32_t max_tokens,
                                     std::int32_t max_batch)
    : cfg_(cfg), ctx_(ctx_layout), w_(weights), topo_(topo), rank_(rank), comm_(comm) {
    const auto& rid = topo.rank(rank);
    attn_tp_        = rid.attn_tp.size;
    tp_size_        = rid.tp.size;
    vtp_size_       = rid.vocab_tp.size;
    dcp_size_       = rid.dcp.size;
    dcp_rank_       = rid.dcp.rank;
    kv_cp_          = rid.kv_cp.size;
    ep_size_        = rid.ep.size;
    etp_size_       = rid.etp.size;
    adp_size_       = rid.adp.size;
    sp_size_        = rid.sp.size;

    const std::uint32_t rep_stage = std::max(1U, tp_size_ * rid.pcp.size);
    vtp_replicas_                 = (vtp_size_ > rep_stage) ? (vtp_size_ / rep_stage) : 1U;

    (void)max_batch;
    if (cfg_.text.is_moe && w_.mtp.loaded &&
        (comm_.mtp_moe_backend ? comm_.mtp_moe_backend : comm_.moe_backend) != nullptr) {
        const auto mspec = make_qwen35_moe_topology_spec(cfg_, w_.mtp.moe, rid, comm_, max_tokens,
                                                         w_.mtp.moe.host_experts.has_value());
        moe_ws_bytes_ =
            (comm_.mtp_moe_backend ? comm_.mtp_moe_backend : comm_.moe_backend)->workspace_bytes(mspec);
    }
}

std::size_t Qwen35MtpExecutor::workspace_bytes(std::int32_t max_tokens,
                                               std::int32_t max_batch) const {
    if (!w_.mtp.loaded) { return 0; }
    const auto& tc        = cfg_.text;
    const std::int32_t H  = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D  = static_cast<std::int32_t>(tc.head_dim);
    const std::int32_t Hq = static_cast<std::int32_t>(tc.num_attention_heads / attn_tp_);
    const std::int32_t HqD = Hq * static_cast<std::int32_t>(dcp_size_);
    const std::int32_t Hk = static_cast<std::int32_t>(ctx_.local_attn_kv_heads);

    SizingArena s;
    (void)s.alloc_tensor(DType::BF16, {H, max_tokens});
    (void)s.alloc_tensor(DType::BF16, {H, max_tokens});
    (void)s.alloc_tensor(DType::BF16, {2 * H, max_tokens});
    (void)s.alloc_tensor(DType::BF16, {HqD * D, max_tokens});
    (void)s.alloc_tensor(DType::BF16, {Hk * D, max_tokens});
    (void)s.alloc_tensor(DType::BF16, {Hq * D, max_tokens});
    (void)s.alloc_tensor(DType::BF16, {Hk * D, max_tokens});
    (void)s.alloc_tensor(DType::BF16, {HqD * D, max_tokens});
    (void)s.alloc_tensor(DType::BF16, {H, max_tokens});
    if (vtp_size_ > 1U && vtp_replicas_ > 1U) {
        (void)s.alloc_tensor(DType::BF16, {H, max_tokens * static_cast<std::int32_t>(vtp_size_)});
        (void)s.alloc_tensor(DType::I32, {max_tokens * static_cast<std::int32_t>(vtp_size_)});
    }
    const ops::AttentionHeadGeometry geom{D, HqD, Hk};
    std::size_t aux = std::max(
        ops::causal_paged_attention_workspace_capacity_bytes(geom, ctx_.mtp_kv_format, max_batch, 1,
                                                             max_tokens),
        ops::causal_paged_attention_ragged_workspace_capacity_bytes(geom, ctx_.mtp_kv_format, 1,
                                                                    max_tokens, 1, max_batch));
    aux = std::max(aux, moe_ws_bytes_);
    aux = std::max(aux, ops::linear_workspace_capacity_bytes(
                            w_.mtp.input_projection.weight.qtype,
                            w_.mtp.input_projection.weight.layout, w_.mtp.input_projection.weight.n,
                            w_.mtp.input_projection.weight.k, w_.mtp.input_projection.policy, 1,
                            max_tokens));
    if (!tc.is_moe) {
        const std::int32_t local_I = static_cast<std::int32_t>(tc.intermediate_size / tp_size_);
        (void)s.alloc_tensor(DType::BF16, {local_I, max_tokens});
        aux = std::max(aux, ops::linear_swiglu_workspace_capacity_bytes(
                                w_.mtp.dense.gate_up.weight.qtype,
                                w_.mtp.dense.gate_up.weight.layout, w_.mtp.dense.gate_up.weight.n,
                                w_.mtp.dense.gate_up.weight.k, w_.mtp.dense.gate_up.policy, 1,
                                max_tokens));
    }
    if (w_.proposal.loaded) {
        const ops::CandidateSpec cspec{ops::CandidateKind::Top1, 1, 0,
                                       static_cast<std::int32_t>(tc.vocab_size),
                                       &w_.proposal.token_ids};
        aux = std::max(aux, ops::linear_candidates_workspace_capacity_bytes(
                                w_.proposal.head.weight.qtype, w_.proposal.head.weight.layout,
                                w_.proposal.head.weight.n, w_.proposal.head.weight.k, cspec,
                                w_.proposal.head.policy, 1,
                                max_batch * static_cast<std::int32_t>(vtp_size_)));
    }
    (void)s.alloc_bytes(aux);
    return s.peak_bytes(256) + (std::size_t{2} << 20);
}

void Qwen35MtpExecutor::run_mtp_core(const Tensor& token_ids_flat, const Tensor& conditioning,
                                     const Tensor& embedding_enabled, const Tensor& positions,
                                     const Tensor& valid_columns, const Tensor& table_rows,
                                     const ops::RaggedBatchView* ragged,
                                     const ops::PagedKvTrackView& mtp_kv, std::int32_t W,
                                     std::int32_t B, std::int32_t slot_tokens, bool graph_capture,
                                     bool zero_source, Tensor& norm_out, Tensor* raw_out,
                                     WorkspaceArena& ws, const ExecutionView& exec) const {
    if (!w_.mtp.loaded) { return; }
    const auto& tc        = cfg_.text;
    const auto& m         = w_.mtp;
    const std::int32_t T  = zero_source ? 0 : (ragged != nullptr ? ragged->total_tokens : (W * B));
    const std::int32_t T_slot = (slot_tokens > 0) ? slot_tokens : T;
    if (T <= 0 && !zero_source) { return; }

    const std::int32_t H  = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D  = static_cast<std::int32_t>(tc.head_dim);
    const std::int32_t Hq = static_cast<std::int32_t>(tc.num_attention_heads / attn_tp_);
    const std::int32_t Hk = static_cast<std::int32_t>(ctx_.local_attn_kv_heads);

    auto scope = ws.scope();

    // ZeroSource under coupled DP2: participate in VTP embedding + EP MoE collectives only!
    if (zero_source) {
        const std::int32_t pad = std::max(1, T_slot);
        if (vtp_size_ > 1U && (vtp_replicas_ > 1U || adp_size_ > 1U) && comm_.vtp_group != nullptr) {
            Tensor z_ids = ws.alloc_tensor(DType::I32, {pad});
            Tensor z_emb = ws.alloc_tensor(DType::BF16, {H, pad});
            zero_device_bytes_kernel_async(z_ids.memory_span(), exec);
            vtp_embed_tokens(z_ids, w_.mtp_token_embedding, w_.vocab_shard_begin, z_emb, vtp_size_,
                             true, comm_.vtp_group, ws, exec);
        }
        if (tc.is_moe && ep_size_ > 1U) {
            Tensor z_h   = ws.alloc_tensor(DType::BF16, {H, pad});
            Tensor z_out = ws.alloc_tensor(DType::BF16, {H, pad});
            zero_device_bytes_kernel_async(z_h.memory_span(), exec);
            comm::MoeDispatchInput din{};
            din.hidden          = z_h;
            din.routing_weights = ops::MoeRoutingInputs{m.moe.control, Tensor{}};
            din.shared_weights =
                ops::SharedExpertWeights{m.moe.shared_gate_up.weight, m.moe.shared_down.weight};
            din.calibration         = m.moe.calibration;
            din.epilogue            = ops::MoeEpilogue::AddResidual;
            din.active_tokens       = 0U;
            din.host_experts        = m.moe.host_experts;
            din.offload_bank        = ExpertBankId{cfg_.text.num_hidden_layers};
            din.owned_count         = 0U;
            din.ep_input_replicated = false;
            din.graph_capture_mode  = graph_capture;
            const MemorySpan mws    = ws.alloc_bytes(std::max<std::size_t>(256, moe_ws_bytes_));
            (void)(comm_.mtp_moe_backend ? comm_.mtp_moe_backend : comm_.moe_backend)
                ->dispatch_and_compute(din, m.moe.device_experts, z_out, mws, exec);
        }
        return;
    }

    Tensor residual = (raw_out != nullptr && raw_out->data != nullptr)
                          ? *raw_out
                          : ws.alloc_tensor(DType::BF16, {H, T});

    // U7: Embedding + paired_rmsnorm_concat(..., unit_offset=true) + input_projection
    {
        auto ssc   = ws.scope();
        Tensor emb = ws.alloc_tensor(DType::BF16, {H, T});
        const bool distinct_vtp = (vtp_replicas_ > 1U || adp_size_ > 1U);
        if (distinct_vtp && vtp_size_ > 1U && comm_.vtp_group != nullptr && T_slot > T) {
            Tensor pad_ids = ws.alloc_tensor(DType::I32, {T_slot});
            copy_bytes_async(pad_ids.memory_span().subspan(0, static_cast<std::size_t>(T) * 4U),
                             token_ids_flat.const_memory_span().subspan(0, static_cast<std::size_t>(T) * 4U),
                             exec);
            zero_device_bytes_kernel_async(
                pad_ids.memory_span().subspan(static_cast<std::size_t>(T) * 4U,
                                              static_cast<std::size_t>(T_slot - T) * 4U),
                exec);
            Tensor pad_emb = ws.alloc_tensor(DType::BF16, {H, T_slot});
            vtp_embed_tokens(pad_ids, w_.mtp_token_embedding, w_.vocab_shard_begin, pad_emb,
                             vtp_size_, true, comm_.vtp_group, ws, exec);
            copy_bytes_async(emb.memory_span(),
                             pad_emb.const_memory_span().subspan(0, static_cast<std::size_t>(H) * T * 2U),
                             exec);
        } else {
            vtp_embed_tokens(token_ids_flat, w_.mtp_token_embedding, w_.vocab_shard_begin, emb,
                             vtp_size_, distinct_vtp, comm_.vtp_group, ws, exec);
        }

        Tensor packed = ws.alloc_tensor(DType::BF16, {2 * H, T});
        ops::paired_rmsnorm_concat(emb, conditioning, m.embedding_norm, m.hidden_norm,
                                   embedding_enabled, tc.rms_norm_eps, packed, exec,
                                   /*unit_offset=*/true);
        ops::linear(packed, m.input_projection.weight, residual, m.input_projection.policy, ws,
                    exec);
    }

    // Layer 0 Full GQA (unit_offset=true)
    {
        auto asc = ws.scope();
        Tensor h = ws.alloc_tensor(DType::BF16, {H, T});
        Tensor q = ws.alloc_tensor(DType::BF16, {Hq * D, T});
        Tensor k = ws.alloc_tensor(DType::BF16, {Hk * D, T});
        Tensor g = ws.alloc_tensor(DType::BF16, {Hq * D, T});
        Tensor v = ws.alloc_tensor(DType::BF16, {Hk * D, T});
        ops::rmsnorm(residual, m.input_norm, h, exec,
                     ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
        if (m.attn.split_4_proj) {
            ops::linear(h, m.attn.q_proj.weight, q, m.attn.q_proj.policy, ws, exec);
            ops::linear(h, m.attn.k_proj.weight, k, m.attn.k_proj.policy, ws, exec);
            ops::linear(h, m.attn.g_proj.weight, g, m.attn.g_proj.policy, ws, exec);
            ops::linear(h, m.attn.v_proj.weight, v, m.attn.v_proj.policy, ws, exec);
        } else if (m.attn.single_parent) {
            const std::array<ops::SplitOutputSlice, 4> outs{
                {{q, 0, Hq * D}, {k, 0, Hk * D}, {g, 0, Hq * D}, {v, 0, Hk * D}}};
            ops::linear_split(h, m.attn.proj0.weight, outs, m.attn.proj0.policy, ws, exec);
        } else {
            const std::array<ops::SplitOutputSlice, 2> o0{{{q, 0, Hq * D}, {k, 0, Hk * D}}};
            ops::linear_split(h, m.attn.proj0.weight, o0, m.attn.proj0.policy, ws, exec);
            const std::array<ops::SplitOutputSlice, 2> o1{{{g, 0, Hq * D}, {v, 0, Hk * D}}};
            ops::linear_split(h, m.attn.proj1.weight, o1, m.attn.proj1.policy, ws, exec);
        }

        const ops::RopeSpec rspec{
            .layout         = ops::RopeLayout::SplitHalf,
            .rotary_dim     = static_cast<std::int32_t>(tc.rotary_dim),
            .theta          = tc.rope_theta,
            .mrope_sections = tc.mrope_interleaved ? std::array<std::int32_t, 3>{0, 0, 0} : tc.mrope_section,
        };
        ops::AttentionMathOptions aopts{};
        aopts.hadamard_k = ctx_.mtp_kv_format.hadamard_k;
        aopts.hadamard_v = ctx_.mtp_kv_format.hadamard_v;

        Tensor attn_out = ws.alloc_tensor(DType::BF16, {Hq * D, T});
        if (ragged != nullptr) {
            Tensor q3 = q.view({D, Hq, T}), k3 = k.view({D, Hk, T}), v3 = v.view({D, Hk, T});
            Tensor g3 = g.view({D, Hq, T}), o3 = attn_out.view({D, Hq, T});
            ops::rmsnorm_rope(positions, m.attn.query_norm, m.attn.key_norm, tc.rms_norm_eps, rspec,
                              q3, k3, exec, true);
            if (kv_cp_ == 1U) {
                aopts.output_gate = &g3;
                ops::causal_paged_attention(q3, k3, v3, *ragged, {D, Hq, Hk}, mtp_kv, 0, ws, o3,
                                            exec, aopts);
            } else if (dcp_size_ > 1U && comm_.dcp_group != nullptr) {
                const std::int32_t HqD = Hq * static_cast<std::int32_t>(dcp_size_);
                Tensor q_dcp   = mtp_dcp_gather_q(comm_.dcp_group, q, Hq, D, T, dcp_size_, ws, exec);
                Tensor o_dcp   = ws.alloc_tensor(DType::BF16, {D, HqD, T});
                Tensor lse_dcp = ws.alloc_tensor(DType::FP32, {HqD, T});
                aopts.lse_out  = &lse_dcp;
                ops::causal_paged_attention(q_dcp, k3, v3, *ragged, {D, HqD, Hk}, mtp_kv, 0, ws,
                                            o_dcp, exec, aopts);
                const std::int32_t cp = static_cast<std::int32_t>(kv_cp_);
                Tensor go_d = ws.alloc_tensor(DType::BF16, {D, HqD, T, cp});
                Tensor gl_d = ws.alloc_tensor(DType::FP32, {HqD, T, cp});
                group_all_gather(comm_.kv_cp_group, o_dcp, go_d, exec);
                group_all_gather(comm_.kv_cp_group, lse_dcp, gl_d, exec);
                Tensor go_l = ws.alloc_tensor(DType::BF16, {D, Hq, T, cp});
                Tensor gl_l = ws.alloc_tensor(DType::FP32, {Hq, T, cp});
                mtp_dcp_extract(go_d, gl_d, go_l, gl_l, Hq, D, T, dcp_rank_, dcp_size_, kv_cp_, exec);
                ops::attention_lse_merge(go_l, gl_l, o3, exec, &g3);
            } else {
                Tensor lse_loc = ws.alloc_tensor(DType::FP32, {Hq, T});
                aopts.lse_out  = &lse_loc;
                ops::causal_paged_attention(q3, k3, v3, *ragged, {D, Hq, Hk}, mtp_kv, 0, ws, o3,
                                            exec, aopts);
                Tensor g_outs = ws.alloc_tensor(DType::BF16, {D, Hq, T, static_cast<std::int32_t>(kv_cp_)});
                Tensor g_lses = ws.alloc_tensor(DType::FP32, {Hq, T, static_cast<std::int32_t>(kv_cp_)});
                group_all_gather(comm_.kv_cp_group, o3, g_outs, exec);
                group_all_gather(comm_.kv_cp_group, lse_loc, g_lses, exec);
                ops::attention_lse_merge(g_outs, g_lses, o3, exec, &g3);
            }
        } else {
            Tensor q4 = q.view({D, Hq, W, B}), k4 = k.view({D, Hk, W, B}), v4 = v.view({D, Hk, W, B});
            Tensor g4 = g.view({D, Hq, W, B}), o4 = attn_out.view({D, Hq, W, B});
            ops::rmsnorm_rope(positions, m.attn.query_norm, m.attn.key_norm, tc.rms_norm_eps, rspec,
                              q4, k4, exec, true);
            if (kv_cp_ == 1U) {
                aopts.output_gate = &g4;
                ops::causal_paged_attention(q4, k4, v4, positions, valid_columns, table_rows,
                                            {D, Hq, Hk}, mtp_kv, 0, ws, o4, exec, aopts);
            } else if (dcp_size_ > 1U && comm_.dcp_group != nullptr) {
                const std::int32_t HqD = Hq * static_cast<std::int32_t>(dcp_size_);
                Tensor q_dcp   = mtp_dcp_gather_q(comm_.dcp_group, q, Hq, D, T, dcp_size_, ws, exec);
                Tensor o_dcp   = ws.alloc_tensor(DType::BF16, {D, HqD, W, B});
                Tensor lse_dcp = ws.alloc_tensor(DType::FP32, {HqD, W, B});
                aopts.lse_out  = &lse_dcp;
                ops::causal_paged_attention(q_dcp.view({D, HqD, W, B}), k4, v4, positions,
                                            valid_columns, table_rows, {D, HqD, Hk}, mtp_kv, 0, ws,
                                            o_dcp, exec, aopts);
                const std::int32_t cp = static_cast<std::int32_t>(kv_cp_);
                Tensor go_d = ws.alloc_tensor(DType::BF16, {D, HqD, T, cp});
                Tensor gl_d = ws.alloc_tensor(DType::FP32, {HqD, T, cp});
                group_all_gather(comm_.kv_cp_group, o_dcp.view({D, HqD, T}), go_d, exec);
                group_all_gather(comm_.kv_cp_group, lse_dcp.view({HqD, T}), gl_d, exec);
                Tensor go_l = ws.alloc_tensor(DType::BF16, {D, Hq, T, cp});
                Tensor gl_l = ws.alloc_tensor(DType::FP32, {Hq, T, cp});
                mtp_dcp_extract(go_d, gl_d, go_l, gl_l, Hq, D, T, dcp_rank_, dcp_size_, kv_cp_, exec);
                Tensor g_flat = g4.view({D, Hq, T});
                ops::attention_lse_merge(go_l, gl_l, o4, exec, &g_flat);
            } else {
                Tensor lse_loc = ws.alloc_tensor(DType::FP32, {Hq, W, B});
                aopts.lse_out  = &lse_loc;
                ops::causal_paged_attention(q4, k4, v4, positions, valid_columns, table_rows,
                                            {D, Hq, Hk}, mtp_kv, 0, ws, o4, exec, aopts);
                Tensor g_outs = ws.alloc_tensor(DType::BF16, {D, Hq, T, static_cast<std::int32_t>(kv_cp_)});
                Tensor g_lses = ws.alloc_tensor(DType::FP32, {Hq, T, static_cast<std::int32_t>(kv_cp_)});
                group_all_gather(comm_.kv_cp_group, o4.view({D, Hq, T}), g_outs, exec);
                group_all_gather(comm_.kv_cp_group, lse_loc.view({Hq, T}), g_lses, exec);
                Tensor g_flat = g4.view({D, Hq, T});
                ops::attention_lse_merge(g_outs, g_lses, o4, exec, &g_flat);
            }
        }

        if (attn_tp_ == 1U) {
            ops::linear(attn_out, m.attn.output.weight, residual, m.attn.output.policy, ws, exec,
                        ops::LinearEpilogue{.residual = &residual});
        } else {
            Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T});
            ops::linear(attn_out, m.attn.output.weight, proj_out, m.attn.output.policy, ws, exec);
            if (comm_.attn_tp_group != nullptr) {
                group_all_reduce_sum(comm_.attn_tp_group, proj_out, exec);
            }
            ops::residual_add(proj_out, residual, exec);
        }
    }

    // Layer 0 FFN (Dense or MoE)
    {
        auto fsc = ws.scope();
        Tensor h = ws.alloc_tensor(DType::BF16, {H, T});
        ops::rmsnorm(residual, m.post_attention_norm, h, exec,
                     ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
        if (!tc.is_moe) {
            const std::int32_t local_I = static_cast<std::int32_t>(tc.intermediate_size / tp_size_);
            Tensor mid                 = ws.alloc_tensor(DType::BF16, {local_I, T});
            ops::linear_swiglu(h, m.dense.gate_up.weight, mid, m.dense.gate_up.policy, ws, exec);
            if (tp_size_ == 1U) {
                ops::linear(mid, m.dense.down.weight, residual, m.dense.down.policy, ws, exec,
                            ops::LinearEpilogue{.residual = &residual});
            } else {
                Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T});
                ops::linear(mid, m.dense.down.weight, proj_out, m.dense.down.policy, ws, exec);
                if (comm_.tp_group != nullptr) {
                    group_all_reduce_sum(comm_.tp_group, proj_out, exec);
                }
                ops::residual_add(proj_out, residual, exec);
            }
        } else {
            comm::MoeDispatchInput din{};
            din.hidden          = h;
            din.routing_weights = ops::MoeRoutingInputs{m.moe.control, Tensor{}};
            din.shared_weights =
                ops::SharedExpertWeights{m.moe.shared_gate_up.weight, m.moe.shared_down.weight};
            din.calibration = m.moe.calibration;
            din.epilogue    = ops::MoeEpilogue::AddResidual;
            if (valid_columns.data != nullptr) {
                din.exec_options.validity.valid_columns  = valid_columns;
                din.exec_options.validity.tokens_per_row = W;
            }
            din.active_tokens       = static_cast<std::uint32_t>(T);
            din.host_experts        = m.moe.host_experts;
            din.offload_bank        = ExpertBankId{cfg_.text.num_hidden_layers};
            din.owned_count         = UINT32_MAX;
            din.ep_input_replicated = (ep_size_ > 1U && tp_size_ > 1U && adp_size_ == 1U && sp_size_ == 1U);
            din.graph_capture_mode  = graph_capture;
            const MemorySpan mws    = ws.alloc_bytes(std::max<std::size_t>(256, moe_ws_bytes_));
            (void)(comm_.mtp_moe_backend ? comm_.mtp_moe_backend : comm_.moe_backend)
                ->dispatch_and_compute(din, m.moe.device_experts, residual, mws, exec);
        }
    }

    if (norm_out.data != nullptr) {
        ops::rmsnorm(residual, m.final_norm, norm_out, exec,
                     ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
    }
}

void Qwen35MtpExecutor::forward_batched(const MtpStepInput& in, Tensor& norm_out, Tensor* raw_out,
                                        WorkspaceArena& workspace,
                                        const ExecutionView& exec) const {
    const std::int32_t W = in.zero_source ? 1 : in.token_ids.ne[0];
    const std::int32_t B = in.zero_source ? 0 : in.token_ids.ne[1];
    run_mtp_core(in.zero_source ? Tensor{} : in.token_ids.view({W * B}), in.conditioning,
                 in.embedding_enabled, in.positions, in.valid_columns, in.table_rows, nullptr,
                 in.mtp_kv, W, B, in.slot_tokens, in.graph_capture_mode, in.zero_source, norm_out,
                 raw_out, workspace, exec);
}

void Qwen35MtpExecutor::forward_ragged_history(const Tensor& token_ids, const Tensor& conditioning,
                                               const Tensor& embedding_enabled,
                                               const Tensor& positions,
                                               const ops::RaggedBatchView& batch,
                                               const ops::PagedKvTrackView& mtp_kv,
                                               WorkspaceArena& workspace, const ExecutionView& exec,
                                               std::int32_t slot_tokens, bool zero_source) const {
    Tensor empty_norm{};
    run_mtp_core(token_ids, conditioning, embedding_enabled, positions, Tensor{}, Tensor{}, &batch,
                 mtp_kv, 1, batch.num_seqs, slot_tokens, false, zero_source, empty_norm, nullptr,
                 workspace, exec);
}

void Qwen35MtpExecutor::propose_top1(const Tensor& norm_hidden,
                                     const common::CoupledVocabExecutor& vocab,
                                     const Tensor& logical_positions, const Tensor& live_rows,
                                     bool use_indexed_proposal, Tensor& out_tokens,
                                     WorkspaceArena& workspace, const ExecutionView& exec) const {
    if (!use_indexed_proposal || !w_.proposal.loaded) {
        vocab.propose_top1(norm_hidden, w_.output_head.weight, logical_positions, live_rows,
                           out_tokens, workspace, exec);
        return;
    }

    const std::int32_t B = norm_hidden.ne[1];
    const std::int32_t H = norm_hidden.ne[0];
    const std::int32_t G = static_cast<std::int32_t>(vtp_size_);
    auto scope           = workspace.scope();
    const ops::CandidateSpec cspec{
        .kind              = ops::CandidateKind::Top1,
        .k                 = 1,
        .token_begin       = 0,
        .token_domain      = static_cast<std::int32_t>(cfg_.text.vocab_size),
        .row_to_global_ids = &w_.proposal.token_ids,
    };
    Tensor gathered_4d{};
    if (vtp_size_ > 1U && vtp_replicas_ > 1U && comm_.vtp_group != nullptr) {
        Tensor h_all = workspace.alloc_tensor(DType::BF16, {H, B * G});
        group_all_gather(comm_.vtp_group, norm_hidden, h_all, exec);
        Tensor local_keys = workspace.alloc_tensor(DType::I64, {1, B * G});
        ops::linear_candidates(h_all, w_.proposal.head.weight, local_keys, cspec,
                               w_.proposal.head.policy, workspace, exec);
        gathered_4d = workspace.alloc_tensor(DType::I64, {1, 1, B, G});
        group_all_to_all(comm_.vtp_group, local_keys, gathered_4d, static_cast<std::size_t>(B),
                         exec);
    } else {
        Tensor local_keys = workspace.alloc_tensor(DType::I64, {1, B});
        ops::linear_candidates(norm_hidden, w_.proposal.head.weight, local_keys, cspec,
                               w_.proposal.head.policy, workspace, exec);
        if (vtp_size_ > 1U && comm_.vtp_group != nullptr) {
            gathered_4d = workspace.alloc_tensor(DType::I64, {1, 1, B, G});
            group_all_gather(comm_.vtp_group, local_keys, gathered_4d, exec);
        } else {
            gathered_4d = local_keys.reshape({1, 1, B, 1});
        }
    }
    ops::sample_vocabulary_candidates(gathered_4d, nullptr, logical_positions,
                                      ops::kSamplePurposeDecode, out_tokens, Tensor{}, live_rows,
                                      exec);
}

} // namespace ninfer::models::qwen3_5
