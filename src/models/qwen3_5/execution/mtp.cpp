#include "qwen3_5/execution/mtp.h"
#include "qwen3_5/program/internal.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/kv_cache.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_candidates.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sampling.h"

#include <algorithm>
#include <array>
#include <limits>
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
    Tensor q_out_flat = ws.alloc_tensor(DType::BF16, {Hq_dcp * D, T});
    ops::concat_outer_to_inner(q_ag, q_out_flat, exec);
    return q_out_flat.view({D, Hq_dcp, T});
}

template <class Arena>
Tensor alloc_packed_cp_buffer(Arena& arena, const ops::AttentionCpPackedLayout& layout,
                              std::int32_t peers) {
    constexpr std::size_t kMaxI32 =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    if (layout.peer_stride_bytes <= kMaxI32) {
        return arena.alloc_tensor(
            DType::U8, {static_cast<std::int32_t>(layout.peer_stride_bytes), peers});
    }
    return arena.alloc_tensor(
        DType::U8, {16, static_cast<std::int32_t>(layout.peer_stride_bytes / 16U), peers});
}

inline constexpr std::size_t kPackedCpTokensMaxOBytes = 64U * 1024U;

void run_mtp_pcp_allgather_packed_merge(const Tensor& o_loc_3d, const Tensor& lse_loc_2d,
                                        const Tensor& gate, Tensor& out, std::int32_t D,
                                        std::int32_t Hq, std::int32_t T, std::uint32_t kv_cp,
                                        comm::CollectiveGroup* kv_cp_group, WorkspaceArena& ws,
                                        const ExecutionView& exec) {
    auto csc              = ws.scope();
    const std::int32_t cp = static_cast<std::int32_t>(kv_cp);
    const auto layout_1   = ops::plan_attention_cp_packed_layout(D, Hq, T, 1);
    if (layout_1.o_bytes_per_peer <= kPackedCpTokensMaxOBytes) {
        Tensor packed_send = alloc_packed_cp_buffer(ws, layout_1, 1);
        Tensor packed_recv = alloc_packed_cp_buffer(ws, layout_1, cp);
        ops::attention_cp_pack_o_lse(o_loc_3d, lse_loc_2d, ops::AttentionCpSplitAxis::Tokens, 1,
                                     packed_send, exec);
        group_all_gather(kv_cp_group, packed_send, packed_recv, exec);
        ops::attention_lse_merge_packed(packed_recv, cp, out, exec, &gate);
    } else {
        Tensor g_outs = ws.alloc_tensor(DType::BF16, {D, Hq, T, cp});
        Tensor g_lses = ws.alloc_tensor(DType::FP32, {Hq, T, cp});
        group_all_gather(kv_cp_group, o_loc_3d, g_outs, exec);
        group_all_gather(kv_cp_group, lse_loc_2d, g_lses, exec);
        ops::attention_lse_merge(g_outs, g_lses, out, exec, &gate);
    }
}

void run_mtp_dcp_or_hybrid_packed_merge(const Tensor& o_dcp, const Tensor& lse_dcp,
                                        const Tensor& gate, Tensor& out, std::int32_t D,
                                        std::int32_t Hq, std::int32_t T, std::uint32_t dcp_size,
                                        std::uint32_t pcp_size, const ParallelCommBindings& comm,
                                        WorkspaceArena& ws, const ExecutionView& exec) {
    auto csc               = ws.scope();
    const std::int32_t dcp = static_cast<std::int32_t>(dcp_size);
    const auto layout_d    = ops::plan_attention_cp_packed_layout(D, Hq, T, dcp);
    if (pcp_size == 1U) {
        Tensor packed_send = alloc_packed_cp_buffer(ws, layout_d, dcp);
        Tensor packed_recv = alloc_packed_cp_buffer(ws, layout_d, dcp);
        ops::attention_cp_pack_o_lse(o_dcp, lse_dcp, ops::AttentionCpSplitAxis::Heads, dcp,
                                     packed_send, exec);
        group_all_to_all(comm.dcp_group, packed_send, packed_recv, layout_d.peer_stride_bytes, exec);
        ops::attention_lse_merge_packed(packed_recv, dcp, out, exec, &gate);
        return;
    }
    if (comm.pcp_group == nullptr) {
        throw std::logic_error("Qwen35MtpExecutor: hybrid PCP x DCP attention requires pcp_group");
    }
    Tensor o_mid   = ws.alloc_tensor(DType::BF16, {D, Hq, T});
    Tensor lse_mid = ws.alloc_tensor(DType::FP32, {Hq, T});
    {
        auto s1         = ws.scope();
        Tensor send_dcp = alloc_packed_cp_buffer(ws, layout_d, dcp);
        Tensor recv_dcp = alloc_packed_cp_buffer(ws, layout_d, dcp);
        ops::attention_cp_pack_o_lse(o_dcp, lse_dcp, ops::AttentionCpSplitAxis::Heads, dcp,
                                     send_dcp, exec);
        group_all_to_all(comm.dcp_group, send_dcp, recv_dcp, layout_d.peer_stride_bytes, exec);
        ops::attention_lse_merge_packed(recv_dcp, dcp, o_mid, exec, nullptr, &lse_mid);
    }
    run_mtp_pcp_allgather_packed_merge(o_mid, lse_mid, gate, out, D, Hq, T, pcp_size,
                                       comm.pcp_group, ws, exec);
}

} // namespace

Qwen35MtpExecutor::Qwen35MtpExecutor(const Qwen35Config& cfg, const Qwen35ContextLayout& ctx_layout,
                                     const Qwen35Weights& weights,
                                     const model::ExecutionTopology& topo, model::RankId rank,
                                     ParallelCommBindings comm, std::int32_t max_tokens,
                                     std::int32_t max_batch)
    : cfg_(cfg), ctx_(ctx_layout), w_(weights), topo_(topo), rank_(rank), comm_(comm) {
    const auto& rid = topo.rank(rank);
    tp_size_        = rid.tp.size;
    vtp_size_       = rid.vocab_tp.size;
    dcp_size_       = rid.dcp.size;
    dcp_rank_       = rid.dcp.rank;
    kv_cp_          = rid.kv_cp.size;
    ep_size_        = rid.ep.size;
    etp_size_       = rid.etp.size;
    ep_sharing_     = compute_ep_input_sharing(topo, rank);
    sp_size_        = rid.sp.size;

    const std::uint32_t rep_stage = std::max(1U, tp_size_ * rid.pcp.size);
    vtp_replicas_                 = (vtp_size_ > rep_stage) ? (vtp_size_ / rep_stage) : 1U;

    (void)max_batch;
    if (cfg_.text.is_moe && w_.mtp.loaded) {
        auto spec = make_qwen35_moe_topology_spec(
            cfg_, w_.mtp.moe, rid, comm_, MoeTokenLayout(rid, comm_).capacity(max_tokens),
            w_.mtp.moe.host_experts.has_value(), nullptr, nullptr, ops::EpWireFormat::Bf16, nullptr,
            ep_sharing_.fully_replicated);
        for (auto regime : {comm::MoeRegime::Decode, comm::MoeRegime::Prefill}) {
            if (auto* backend = comm_.mtp_backend(regime)) {
                spec.regime   = regime;
                moe_ws_bytes_ = std::max(moe_ws_bytes_, backend->workspace_bytes(spec));
            }
        }
    }
}

std::size_t Qwen35MtpExecutor::workspace_bytes(std::int32_t max_tokens,
                                               std::int32_t max_batch) const {
    if (!w_.mtp.loaded) { return 0; }
    const auto& tc        = cfg_.text;
    const std::int32_t H  = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D  = static_cast<std::int32_t>(tc.head_dim);
    const std::int32_t Hq = static_cast<std::int32_t>(tc.num_attention_heads / tp_size_);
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
    if (kv_cp_ > 1U) {
        const std::uint32_t pcp_size = topo_.rank(rank_).pcp.size;
        (void)s.alloc_tensor(DType::FP32, {HqD, max_tokens});
        if (dcp_size_ > 1U) {
            const std::int32_t dcp = static_cast<std::int32_t>(dcp_size_);
            (void)s.alloc_tensor(DType::BF16, {Hq * D, max_tokens, dcp}); // q_ag
            (void)s.alloc_tensor(DType::BF16, {D, Hq, max_tokens});       // q_loc
            (void)s.alloc_tensor(DType::BF16, {D, Hq, max_tokens});       // attn_out
            const auto layout_d = ops::plan_attention_cp_packed_layout(D, Hq, max_tokens, dcp);
            if (pcp_size > 1U) {
                const std::int32_t pcp = static_cast<std::int32_t>(pcp_size);
                (void)s.alloc_tensor(DType::BF16, {D, Hq, max_tokens}); // o_mid
                (void)s.alloc_tensor(DType::FP32, {Hq, max_tokens});    // lse_mid
                {
                    auto s1 = s.scope();
                    (void)alloc_packed_cp_buffer(s, layout_d, dcp);
                    (void)alloc_packed_cp_buffer(s, layout_d, dcp);
                }
                {
                    auto s2 = s.scope();
                    const auto layout_1 = ops::plan_attention_cp_packed_layout(D, Hq, max_tokens, 1);
                    (void)alloc_packed_cp_buffer(s, layout_1, 1);
                    (void)alloc_packed_cp_buffer(s, layout_1, pcp);
                }
            } else {
                auto csc = s.scope();
                (void)alloc_packed_cp_buffer(s, layout_d, dcp);
                (void)alloc_packed_cp_buffer(s, layout_d, dcp);
            }
        } else {
            auto csc              = s.scope();
            const std::int32_t cp = static_cast<std::int32_t>(kv_cp_);
            const auto layout_1   = ops::plan_attention_cp_packed_layout(D, Hq, max_tokens, 1);
            (void)alloc_packed_cp_buffer(s, layout_1, 1);
            (void)alloc_packed_cp_buffer(s, layout_1, cp);
        }
    }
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

    aux = std::max(aux, attention_projection_workspace_bytes(w_.mtp.attn, Hq * D, Hk * D,
                                                             max_tokens, tp_size_ == 1U));
    aux = std::max(aux, ops::linear_workspace_capacity_bytes(
                            w_.mtp.input_projection.weight.qtype,
                            w_.mtp.input_projection.weight.layout, w_.mtp.input_projection.weight.n,
                            w_.mtp.input_projection.weight.k, w_.mtp.input_projection.policy, 1,
                            max_tokens));
    if (!tc.is_moe) {
        const std::int32_t local_I = static_cast<std::int32_t>(tc.intermediate_size / tp_size_);
        (void)s.alloc_tensor(DType::BF16, {local_I, max_tokens});
        const auto& down = w_.mtp.dense.down;
        aux              = std::max(aux, ops::linear_workspace_capacity_bytes(
                                down.weight.qtype, down.weight.layout, down.weight.n, down.weight.k,
                                down.policy, 1, max_tokens, false, tp_size_ == 1U));
        aux = std::max(aux, ops::linear_swiglu_workspace_capacity_bytes(
                                w_.mtp.dense.gate_up.weight.qtype,
                                w_.mtp.dense.gate_up.weight.layout, w_.mtp.dense.gate_up.weight.n,
                                w_.mtp.dense.gate_up.weight.k, w_.mtp.dense.gate_up.policy, 1,
                                max_tokens));
    }
    if (w_.mtp_proposal.loaded) {
        const ops::CandidateSpec cspec{
            ops::CandidateKind::Top1, 1, w_.mtp_proposal.indexed ? 0 : w_.vocab_shard_begin,
            static_cast<std::int32_t>(w_.token_domain()),
            w_.mtp_proposal.indexed ? &w_.mtp_proposal.token_ids : nullptr};
        aux = std::max(aux, ops::linear_candidates_workspace_capacity_bytes(
                                w_.mtp_proposal.head.weight.qtype,
                                w_.mtp_proposal.head.weight.layout, w_.mtp_proposal.head.weight.n,
                                w_.mtp_proposal.head.weight.k, cspec, w_.mtp_proposal.head.policy,
                                1, max_batch * static_cast<std::int32_t>(vtp_size_)));
    }
    (void)s.alloc_bytes(aux);
    if (tc.is_moe) {
        SizingArena ffn;
        (void)ffn.alloc_tensor(DType::BF16, {H, max_tokens}); // residual
        const MoeTokenLayout layout(topo_.rank(rank_), comm_);
        (void)ffn.alloc_bytes(layout.workspace_bytes(H, max_tokens, moe_ws_bytes_));
        return std::max(ffn.peak_bytes(), s.peak_bytes());
    }
    return s.peak_bytes(256);
}

void Qwen35MtpExecutor::run_mtp_core(const Tensor& token_ids_flat, const Tensor& conditioning,
                                     const Tensor& embedding_enabled, const Tensor& positions,
                                     const Tensor& rope_positions, const Tensor& valid_columns,
                                     const Tensor& table_rows, const ops::RaggedBatchView* ragged,
                                     const ops::PagedKvTrackView& mtp_kv, std::int32_t W,
                                     std::int32_t B, std::int32_t slot_tokens, bool graph_capture,
                                     bool zero_source, bool kv_only, comm::MoeRegime moe_regime,
                                     Tensor& norm_out, Tensor* raw_out, WorkspaceArena& ws,
                                     const ExecutionView& exec,
                                     std::span<const MtpVisionEmbeddings> vision) const {
    if (!w_.mtp.loaded) { return; }
    const auto& tc        = cfg_.text;
    const auto& m         = w_.mtp;
    const std::int32_t T  = zero_source ? 0 : (ragged != nullptr ? ragged->total_tokens : (W * B));
    const std::int32_t T_slot = (slot_tokens > 0) ? slot_tokens : T;
    if (T <= 0 && !zero_source) { return; }

    const std::int32_t H  = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D  = static_cast<std::int32_t>(tc.head_dim);
    const std::int32_t Hq = static_cast<std::int32_t>(tc.num_attention_heads / tp_size_);
    const std::int32_t Hk = static_cast<std::int32_t>(ctx_.local_attn_kv_heads);

    auto scope = ws.scope();

    const auto regime = (moe_regime != comm::MoeRegime::Unified)
                            ? moe_regime
                            : (ragged ? comm::MoeRegime::Prefill : comm::MoeRegime::Decode);

    const auto run_moe = [&](Tensor residual) {
        MoeTokenLayout(topo_.rank(rank_), comm_)
            .forward(m.moe, ExpertBankId{tc.num_hidden_layers}, m.post_attention_norm,
                     tc.rms_norm_eps, *comm_.mtp_backend(regime), moe_ws_bytes_, residual, T,
                     T_slot, {valid_columns, W}, false, ep_sharing_.fully_replicated, graph_capture,
                     ws, exec);
    };

    // ZeroSource under coupled DP2: participate in VTP embedding + EP MoE!
    if (zero_source) {
        const std::int32_t pad = std::max(1, T_slot);
        if (vtp_size_ > 1U && vtp_replicas_ > 1U && comm_.vtp_group != nullptr) {
            auto embedding = ws.scope();
            Tensor z_ids = ws.alloc_tensor(DType::I32, {pad});
            Tensor z_emb = ws.alloc_tensor(DType::BF16, {H, pad});
            zero_device_bytes_kernel_async(z_ids.memory_span(), exec);
            vtp_embed_tokens(z_ids, w_.mtp_token_embedding, w_.vocab_shard_begin, z_emb, vtp_size_,
                             true, comm_.vtp_group, ws, exec);
        }
        if (!kv_only && tc.is_moe) {
            run_moe({});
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
        const bool distinct_vtp = (vtp_replicas_ > 1U);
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

        for (const auto& v : vision) { ops::scatter(v.features, v.columns, emb, exec); }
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
        ops::rmsnorm(residual, m.input_norm, h, exec,
                     ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});

        const ops::RopeSpec rspec{
            .layout            = ops::RopeLayout::SplitHalf,
            .rotary_dim        = static_cast<std::int32_t>(tc.rotary_dim),
            .theta             = tc.rope_theta,
            .mrope_sections    = tc.mrope_section,
            .mrope_interleaved = tc.mrope_interleaved,
        };
        const Tensor& rope_pos = rope_positions.data ? rope_positions : positions;

        if (kv_only) {
            Tensor k = ws.alloc_tensor(DType::BF16, {Hk * D, T});
            Tensor v = ws.alloc_tensor(DType::BF16, {Hk * D, T});
            if (m.attn.split_4_proj) {
                ops::linear(h, m.attn.k_proj.weight, k, m.attn.k_proj.policy, ws, exec);
                ops::linear(h, m.attn.v_proj.weight, v, m.attn.v_proj.policy, ws, exec);
            } else if (m.attn.single_parent) {
                Tensor q = ws.alloc_tensor(DType::BF16, {Hq * D, T});
                Tensor g = ws.alloc_tensor(DType::BF16, {Hq * D, T});
                const std::array<ops::SplitOutputSlice, 4> outs{
                    {{q, 0, Hq * D}, {k, 0, Hk * D}, {g, 0, Hq * D}, {v, 0, Hk * D}}};
                ops::linear_split(h, m.attn.proj0.weight, outs, m.attn.proj0.policy, ws, exec);
            } else {
                Tensor q = ws.alloc_tensor(DType::BF16, {Hq * D, T});
                Tensor g = ws.alloc_tensor(DType::BF16, {Hq * D, T});
                const std::array<ops::SplitOutputSlice, 2> o0{{{q, 0, Hq * D}, {k, 0, Hk * D}}};
                ops::linear_split(h, m.attn.proj0.weight, o0, m.attn.proj0.policy, ws, exec);
                const std::array<ops::SplitOutputSlice, 2> o1{{{g, 0, Hq * D}, {v, 0, Hk * D}}};
                ops::linear_split(h, m.attn.proj1.weight, o1, m.attn.proj1.policy, ws, exec);
            }
            const ops::KvAppendOptions kv_opts{
                .hadamard_k     = ctx_.mtp_kv_format.hadamard_k,
                .hadamard_v     = ctx_.mtp_kv_format.hadamard_v,
                .store_v_as_f16 = (mtp_kv.num_planes >= 2U && mtp_kv.planes[1].dtype == DType::FP16),
            };
            if (ragged != nullptr) {
                Tensor k3 = k.view({D, Hk, T});
                Tensor v3 = v.view({D, Hk, T});
                ops::rmsnorm_rope(rope_pos, m.attn.key_norm, tc.rms_norm_eps, rspec, k3, exec, true);
                ops::kv_cache_append(k3, v3, mtp_kv, 0, *ragged, exec, kv_opts);
            } else {
                Tensor k4 = k.view({D, Hk, W, B});
                Tensor v4 = v.view({D, Hk, W, B});
                ops::rmsnorm_rope(rope_pos, m.attn.key_norm, tc.rms_norm_eps, rspec, k4, exec, true);
                ops::kv_cache_append_prefix(
                    k4, v4, positions, valid_columns, table_rows,
                    ops::KvPrefixEnvelope{0U, static_cast<std::uint32_t>(W)}, mtp_kv, 0, exec,
                    kv_opts);
            }
            return;
        }

        Tensor q = ws.alloc_tensor(DType::BF16, {Hq * D, T});
        Tensor k = ws.alloc_tensor(DType::BF16, {Hk * D, T});
        Tensor g = ws.alloc_tensor(DType::BF16, {Hq * D, T});
        Tensor v = ws.alloc_tensor(DType::BF16, {Hk * D, T});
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

        ops::AttentionMathOptions aopts{};
        aopts.hadamard_k = ctx_.mtp_kv_format.hadamard_k;
        aopts.hadamard_v = ctx_.mtp_kv_format.hadamard_v;

        const std::uint32_t pcp_size = topo_.rank(rank_).pcp.size;
        Tensor attn_out              = ws.alloc_tensor(DType::BF16, {Hq * D, T});
        if (ragged != nullptr) {
            Tensor q3 = q.view({D, Hq, T}), k3 = k.view({D, Hk, T}), v3 = v.view({D, Hk, T});
            Tensor g3 = g.view({D, Hq, T}), o3 = attn_out.view({D, Hq, T});
            ops::rmsnorm_rope(rope_pos, m.attn.query_norm, m.attn.key_norm, tc.rms_norm_eps, rspec,
                              q3, k3, exec, true);
            if (kv_cp_ == 1U) {
                aopts.output_gate = &g3;
                auto pa_sc        = ws.scope();
                ops::causal_paged_attention(q3, k3, v3, *ragged, {D, Hq, Hk}, mtp_kv, 0, ws, o3,
                                            exec, aopts);
            } else if (dcp_size_ > 1U && comm_.dcp_group != nullptr) {
                auto cp_sc             = ws.scope();
                const std::int32_t HqD = Hq * static_cast<std::int32_t>(dcp_size_);
                Tensor q_dcp   = mtp_dcp_gather_q(comm_.dcp_group, q, Hq, D, T, dcp_size_, ws, exec);
                Tensor o_dcp   = ws.alloc_tensor(DType::BF16, {D, HqD, T});
                Tensor lse_dcp = ws.alloc_tensor(DType::FP32, {HqD, T});
                aopts.lse_out  = &lse_dcp;
                {
                    auto pa_sc = ws.scope();
                    ops::causal_paged_attention(q_dcp, k3, v3, *ragged, {D, HqD, Hk}, mtp_kv, 0, ws,
                                                o_dcp, exec, aopts);
                }
                run_mtp_dcp_or_hybrid_packed_merge(o_dcp, lse_dcp, g3, o3, D, Hq, T, dcp_size_,
                                                   pcp_size, comm_, ws, exec);
            } else {
                auto cp_sc     = ws.scope();
                Tensor lse_loc = ws.alloc_tensor(DType::FP32, {Hq, T});
                aopts.lse_out  = &lse_loc;
                {
                    auto pa_sc = ws.scope();
                    ops::causal_paged_attention(q3, k3, v3, *ragged, {D, Hq, Hk}, mtp_kv, 0, ws, o3,
                                                exec, aopts);
                }
                run_mtp_pcp_allgather_packed_merge(o3, lse_loc, g3, o3, D, Hq, T, kv_cp_,
                                                   comm_.kv_cp_group, ws, exec);
            }
        } else {
            Tensor q4 = q.view({D, Hq, W, B}), k4 = k.view({D, Hk, W, B}), v4 = v.view({D, Hk, W, B});
            Tensor g4 = g.view({D, Hq, W, B}), o4 = attn_out.view({D, Hq, W, B});
            ops::rmsnorm_rope(rope_pos, m.attn.query_norm, m.attn.key_norm, tc.rms_norm_eps, rspec,
                              q4, k4, exec, true);
            if (kv_cp_ == 1U) {
                aopts.output_gate = &g4;
                auto pa_sc        = ws.scope();
                ops::causal_paged_attention(q4, k4, v4, positions, valid_columns, table_rows,
                                            {D, Hq, Hk}, mtp_kv, 0, ws, o4, exec, aopts);
            } else if (dcp_size_ > 1U && comm_.dcp_group != nullptr) {
                auto cp_sc             = ws.scope();
                const std::int32_t HqD = Hq * static_cast<std::int32_t>(dcp_size_);
                Tensor q_dcp   = mtp_dcp_gather_q(comm_.dcp_group, q, Hq, D, T, dcp_size_, ws, exec);
                Tensor o_dcp   = ws.alloc_tensor(DType::BF16, {D, HqD, W, B});
                Tensor lse_dcp = ws.alloc_tensor(DType::FP32, {HqD, W, B});
                aopts.lse_out  = &lse_dcp;
                {
                    auto pa_sc = ws.scope();
                    ops::causal_paged_attention(q_dcp.view({D, HqD, W, B}), k4, v4, positions,
                                                valid_columns, table_rows, {D, HqD, Hk}, mtp_kv, 0,
                                                ws, o_dcp, exec, aopts);
                }
                Tensor g_flat = g4.view({D, Hq, T});
                run_mtp_dcp_or_hybrid_packed_merge(o_dcp, lse_dcp, g_flat, o4, D, Hq, T, dcp_size_,
                                                   pcp_size, comm_, ws, exec);
            } else {
                auto cp_sc     = ws.scope();
                Tensor lse_loc = ws.alloc_tensor(DType::FP32, {Hq, W, B});
                aopts.lse_out  = &lse_loc;
                {
                    auto pa_sc = ws.scope();
                    ops::causal_paged_attention(q4, k4, v4, positions, valid_columns, table_rows,
                                                {D, Hq, Hk}, mtp_kv, 0, ws, o4, exec, aopts);
                }
                Tensor g_flat = g4.view({D, Hq, T});
                run_mtp_pcp_allgather_packed_merge(o4.view({D, Hq, T}), lse_loc.view({Hq, T}),
                                                   g_flat, o4, D, Hq, T, kv_cp_, comm_.kv_cp_group,
                                                   ws, exec);
            }
        }

        if (tp_size_ == 1U) {
            ops::linear(attn_out, m.attn.output.weight, residual, m.attn.output.policy, ws, exec,
                        ops::LinearEpilogue{.residual = &residual});
        } else {
            Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T});
            ops::linear(attn_out, m.attn.output.weight, proj_out, m.attn.output.policy, ws, exec);
            if (comm_.tp_group != nullptr) {
                group_all_reduce_sum(comm_.tp_group, proj_out, exec);
            }
            ops::residual_add(proj_out, residual, exec);
        }
    }

    // Layer 0 FFN (Dense or MoE)
    if (tc.is_moe) {
        run_moe(residual);
    } else {
        auto fsc = ws.scope();
        Tensor h = ws.alloc_tensor(DType::BF16, {H, T});
        ops::rmsnorm(residual, m.post_attention_norm, h, exec,
                     ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
        const std::int32_t local_I = static_cast<std::int32_t>(tc.intermediate_size / tp_size_);
        Tensor mid                 = ws.alloc_tensor(DType::BF16, {local_I, T});
        ops::linear_swiglu(h, m.dense.gate_up.weight, mid, m.dense.gate_up.policy, ws, exec);
        if (tp_size_ == 1U) {
            ops::linear(mid, m.dense.down.weight, residual, m.dense.down.policy, ws, exec,
                        ops::LinearEpilogue{.residual = &residual});
        } else {
            Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T});
            ops::linear(mid, m.dense.down.weight, proj_out, m.dense.down.policy, ws, exec);
            if (comm_.tp_group != nullptr) { group_all_reduce_sum(comm_.tp_group, proj_out, exec); }
            ops::residual_add(proj_out, residual, exec);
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
                 in.embedding_enabled, in.positions, in.rope_positions, in.valid_columns,
                 in.table_rows, nullptr, in.mtp_kv, W, B, in.slot_tokens, in.graph_capture_mode,
                 in.zero_source, in.kv_only, in.moe_regime, norm_out, raw_out, workspace, exec, {});
}

void Qwen35MtpExecutor::forward_ragged_history(
    const Tensor& token_ids, const Tensor& conditioning, const Tensor& embedding_enabled,
    const Tensor& rope_positions, const ops::RaggedBatchView& batch,
    const ops::PagedKvTrackView& mtp_kv, WorkspaceArena& workspace, const ExecutionView& exec,
    std::int32_t slot_tokens, bool zero_source, comm::MoeRegime moe_regime,
    std::span<const MtpVisionEmbeddings> vision) const {
    Tensor empty_norm{};
    run_mtp_core(token_ids, conditioning, embedding_enabled, batch.positions, rope_positions,
                 Tensor{}, Tensor{}, &batch, mtp_kv, 1, batch.num_seqs, slot_tokens, false,
                 zero_source, /*kv_only=*/true, moe_regime, empty_norm, nullptr, workspace, exec,
                 vision);
}

void Qwen35MtpExecutor::propose_top1(const Tensor& norm_hidden,
                                     const common::CoupledVocabExecutor& vocab,
                                     const Tensor& logical_positions, const Tensor& live_rows,
                                     model::ProposalHeadMode proposal_head, Tensor& out_tokens,
                                     WorkspaceArena& workspace, const ExecutionView& exec) const {
    if (proposal_head == model::ProposalHeadMode::Main) {
        auto cfg   = vocab.config();
        cfg.policy = w_.mtp_output_head.policy;
        common::CoupledVocabExecutor(cfg).propose_top1(norm_hidden, w_.mtp_output_head.weight,
                                                       logical_positions, live_rows, out_tokens,
                                                       workspace, exec);
        return;
    }

    if (!w_.mtp_proposal.loaded) {
        throw std::invalid_argument("Qwen35: dedicated MTP proposal head is missing");
    }
    const std::int32_t B = norm_hidden.ne[1];
    const std::int32_t H = norm_hidden.ne[0];
    const std::int32_t G = static_cast<std::int32_t>(vtp_size_);
    auto scope           = workspace.scope();
    const ops::CandidateSpec cspec{
        .kind              = ops::CandidateKind::Top1,
        .k                 = 1,
        .token_begin       = w_.mtp_proposal.indexed ? 0 : w_.vocab_shard_begin,
        .token_domain      = static_cast<std::int32_t>(w_.token_domain()),
        .row_to_global_ids = w_.mtp_proposal.indexed ? &w_.mtp_proposal.token_ids : nullptr,
    };
    Tensor gathered_4d{};
    if (vtp_size_ > 1U && vtp_replicas_ > 1U && comm_.vtp_group != nullptr) {
        Tensor h_all = workspace.alloc_tensor(DType::BF16, {H, B * G});
        group_all_gather(comm_.vtp_group, norm_hidden, h_all, exec);
        Tensor local_keys = workspace.alloc_tensor(DType::I64, {1, B * G});
        ops::linear_candidates(h_all, w_.mtp_proposal.head.weight, local_keys, cspec,
                               w_.mtp_proposal.head.policy, workspace, exec);
        gathered_4d = workspace.alloc_tensor(DType::I64, {1, 1, B, G});
        group_all_to_all(comm_.vtp_group, local_keys, gathered_4d, static_cast<std::size_t>(B),
                         exec);
    } else {
        Tensor local_keys = workspace.alloc_tensor(DType::I64, {1, B});
        ops::linear_candidates(norm_hidden, w_.mtp_proposal.head.weight, local_keys, cspec,
                               w_.mtp_proposal.head.policy, workspace, exec);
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
