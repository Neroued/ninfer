#include "qwen3_5/execution/text.h"
#include "qwen3_5/program/internal.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear/linear_swiglu.h"
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/rope.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen3_5 {
namespace {

constexpr std::int32_t align_up_i32(std::int32_t n, std::uint32_t a) noexcept {
    const std::int32_t m = static_cast<std::int32_t>(a);
    return (m <= 1) ? n : (((n + m - 1) / m) * m);
}

void zero_tail_cols(Tensor& mat_h_n, std::int32_t valid_cols, std::int32_t total_cols,
                    const ExecutionView& exec) {
    if (valid_cols >= total_cols) { return; }
    const std::size_t col_bytes = static_cast<std::size_t>(mat_h_n.ne[0]) * dtype_size(mat_h_n.dtype);
    const std::size_t off       = static_cast<std::size_t>(valid_cols) * col_bytes;
    const std::size_t len       = static_cast<std::size_t>(total_cols - valid_cols) * col_bytes;
    zero_device_bytes_kernel_async(mat_h_n.memory_span().subspan(off, len), exec);
}

// Gather Q heads across dcp_group: [Hq*D, T] -> [D, Hq*dcp, T] (single L1 layout kernel).
Tensor dcp_all_gather_q(comm::CollectiveGroup* dcp_group, const Tensor& q_loc, std::int32_t Hq,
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

// For peer-contiguous Tokens/AllGather collectives, packing O+LSE saves 1 RDMA RTT when O fits in
// the small-message link (<= 64 KiB); above that, zero-copy 2x collective avoids megabyte HBM copies.
inline constexpr std::size_t kPackedCpTokensMaxOBytes = 64U * 1024U;

void run_pcp_allgather_packed_merge(const Tensor& attn_loc_3d, const Tensor& lse_loc_2d,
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
        ops::attention_cp_pack_o_lse(attn_loc_3d, lse_loc_2d, ops::AttentionCpSplitAxis::Tokens, 1,
                                     packed_send, exec);
        group_all_gather(kv_cp_group, packed_send, packed_recv, exec);
        ops::attention_lse_merge_packed(packed_recv, cp, out, exec, &gate);
    } else {
        Tensor g_outs = ws.alloc_tensor(DType::BF16, {D, Hq, T, cp});
        Tensor g_lses = ws.alloc_tensor(DType::FP32, {Hq, T, cp});
        group_all_gather(kv_cp_group, attn_loc_3d, g_outs, exec);
        group_all_gather(kv_cp_group, lse_loc_2d, g_lses, exec);
        ops::attention_lse_merge(g_outs, g_lses, out, exec, &gate);
    }
}

void run_dcp_or_hybrid_packed_merge(const Tensor& attn_dcp, const Tensor& lse_dcp,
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
        ops::attention_cp_pack_o_lse(attn_dcp, lse_dcp, ops::AttentionCpSplitAxis::Heads, dcp,
                                     packed_send, exec);
        group_all_to_all(comm.dcp_group, packed_send, packed_recv, layout_d.peer_stride_bytes, exec);
        ops::attention_lse_merge_packed(packed_recv, dcp, out, exec, &gate);
        return;
    }
    if (comm.pcp_group == nullptr) {
        throw std::logic_error("Qwen35TextExecutor: hybrid PCP x DCP attention requires pcp_group");
    }
    Tensor o_mid   = ws.alloc_tensor(DType::BF16, {D, Hq, T});
    Tensor lse_mid = ws.alloc_tensor(DType::FP32, {Hq, T});
    {
        auto s1         = ws.scope();
        Tensor send_dcp = alloc_packed_cp_buffer(ws, layout_d, dcp);
        Tensor recv_dcp = alloc_packed_cp_buffer(ws, layout_d, dcp);
        ops::attention_cp_pack_o_lse(attn_dcp, lse_dcp, ops::AttentionCpSplitAxis::Heads, dcp,
                                     send_dcp, exec);
        group_all_to_all(comm.dcp_group, send_dcp, recv_dcp, layout_d.peer_stride_bytes, exec);
        ops::attention_lse_merge_packed(recv_dcp, dcp, o_mid, exec, nullptr, &lse_mid);
    }
    run_pcp_allgather_packed_merge(o_mid, lse_mid, gate, out, D, Hq, T, pcp_size, comm.pcp_group,
                                   ws, exec);
}

std::size_t linear_scratch(const ProjWeight& proj, int tokens, bool residual = false) {
    const auto& w = proj.weight;
    return ops::linear_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, proj.policy, 1, tokens,
                                                false, residual);
}

std::size_t split_scratch(const ProjWeight& proj, std::initializer_list<int> widths, int tokens) {
    const auto& w = proj.weight;
    return ops::linear_split_workspace_capacity_bytes(w.qtype, w.layout, widths, w.k, proj.policy,
                                                      1, tokens);
}

} // namespace

std::size_t attention_projection_workspace_bytes(const FullAttnLayerWeights& attn, int q, int kv,
                                                 int tokens, bool add_residual) {
    const auto output = linear_scratch(attn.output, tokens, add_residual);
    if (attn.split_4_proj) {
        return std::max({output, linear_scratch(attn.q_proj, tokens),
                         linear_scratch(attn.k_proj, tokens), linear_scratch(attn.g_proj, tokens),
                         linear_scratch(attn.v_proj, tokens)});
    }
    if (attn.single_parent) {
        return std::max(output, split_scratch(attn.proj0, {q, kv, q, kv}, tokens));
    }
    return std::max({output, split_scratch(attn.proj0, {q, kv}, tokens),
                     split_scratch(attn.proj1, {q, kv}, tokens)});
}

namespace {
bool full_sp(const model::RankIdentity& rank) {
    // A lone ReduceScatter has to include every attention and FFN projection shard.
    return rank.sp.size > 1 && rank.sp.size == rank.tp.size;
}

} // namespace

MoeTokenLayout::MoeTokenLayout(const model::RankIdentity& rank, const ParallelCommBindings& comm)
    : rank_(rank), comm_(comm),
      gather_sp_(full_sp(rank) && rank.etp.size > 1 && comm.sp_group) {
    // EP=1 fuses the TP-sharded shared expert with the routed ETP shards.
    if (rank.ep.size == 1 && rank.etp.size != rank.tp.size) {
        throw std::invalid_argument("Qwen35: local shared and routed experts require ETP = TP");
    }
    if (rank.etp.size > 1 && !comm.etp_group) {
        throw std::invalid_argument(
            "Qwen35: missing group for expert token alignment or reduction");
    }
}

int MoeTokenLayout::capacity(int max_tokens) const {
    return gather_sp_ ? align_up_i32(max_tokens, rank_.sp.size) : max_tokens;
}

std::size_t MoeTokenLayout::workspace_bytes(int hidden, int max_tokens,
                                            std::size_t backend_bytes) const {
    SizingArena plan;
    const int cols = capacity(max_tokens);
    if (!gather_sp_ && full_sp(rank_)) {
        (void)plan.alloc_tensor(DType::I32, {max_tokens}); // sliced per-token SP validity mask
    }
    if (gather_sp_ || rank_.ep.size > 1) {
        (void)plan.alloc_tensor(DType::BF16, {hidden, cols}); // gathered or empty residual
    }
    (void)plan.alloc_tensor(DType::BF16, {hidden, cols}); // normalized input
    (void)plan.alloc_bytes(std::max<std::size_t>(256, backend_bytes));
    return plan.peak_bytes();
}

void MoeTokenLayout::forward(const MoeFfnWeights& weights, ExpertBankId bank, const Tensor& norm,
                             float epsilon, comm::MoeBackend& backend, std::size_t backend_bytes,
                             Tensor residual, int tokens, int slot_tokens,
                             ops::TokenValidity validity, bool sp_active, bool replicated,
                             bool graph_capture, WorkspaceArena& ws,
                             const ExecutionView& exec) const {
    if (!tokens && rank_.ep.size == 1) return;
    auto scope       = ws.scope();
    const int hidden = norm.ne[0];
    int slots        = std::max({1, tokens, slot_tokens});
    int active       = tokens;
    int offset       = 0;
    if (gather_sp_ && rank_.ep.size > 1U) {
        // Every EP peer (active SP, short non-SP, or ZeroSource) must derive the same
        // aligned communication width from the domain slot count.
        slots = align_up_i32(slots, rank_.sp.size);
    }
    Tensor output = residual;
    if (gather_sp_ && sp_active) {
        offset = tokens * static_cast<int>(rank_.sp.rank);
        active = tokens * static_cast<int>(rank_.sp.size);
        slots  = std::max(slots, active);
        output = ws.alloc_tensor(DType::BF16, {hidden, active});
        common::TokenPartition::all_gather_uniform(residual, output, *comm_.sp_group, exec);
    } else if (!tokens) {
        output = ws.alloc_tensor(DType::BF16, {hidden, slots});
    }

    auto hnorm = ws.alloc_tensor(DType::BF16, {hidden, active ? active : slots});
    if (active) {
        ops::rmsnorm(output, norm, hnorm, exec,
                     ops::RmsNormOptions{.epsilon = epsilon, .unit_offset = true});
    } else {
        zero_device_bytes_kernel_async(hnorm.memory_span(), exec);
    }
    comm::MoeDispatchInput din{};
    din.hidden          = hnorm;
    din.routing_weights = ops::MoeRoutingInputs{weights.control, Tensor{}};
    din.shared_weights =
        ops::SharedExpertWeights{weights.shared_gate_up.weight, weights.shared_down.weight};
    din.calibration = weights.calibration;
    din.epilogue    = ops::MoeEpilogue::AddResidual;
    if (active) {
        if (!gather_sp_ && sp_active && !validity.empty()) {
            din.exec_options.validity = ops::slice_token_validity(
                validity, static_cast<std::uint32_t>(tokens * static_cast<int>(rank_.sp.rank)),
                static_cast<std::uint32_t>(tokens), ws, exec);
        } else {
            din.exec_options.validity = validity;
        }
    }
    din.active_tokens       = static_cast<std::uint32_t>(active);
    din.host_experts        = weights.host_experts;
    din.offload_bank        = bank;
    din.owned_count         = active ? UINT32_MAX : 0U;
    din.slot_tokens         = static_cast<std::uint32_t>(slots);
    din.ep_input_replicated = replicated;
    din.graph_capture_mode  = graph_capture;
    auto scratch            = ws.alloc_bytes(std::max<std::size_t>(256, backend_bytes));
    (void)backend.dispatch_and_compute(din, weights.device_experts, output, scratch, exec);
    if (tokens && gather_sp_ && sp_active) {
        copy_bytes_async(residual.memory_span(), output.slice(1, offset, tokens).const_memory_span(),
                         exec);
    }
}

Qwen35TextExecutor::Qwen35TextExecutor(const Qwen35Config& cfg,
                                       const Qwen35ContextLayout& ctx_layout,
                                       const Qwen35Weights& weights,
                                       const model::ExecutionTopology& topo, model::RankId rank,
                                       ParallelCommBindings comm, std::int32_t max_tokens,
                                       std::int32_t max_batch,
                                       common::dflash::DFlashPpRelayPlan dflash_relay)
    : cfg_(cfg), ctx_(ctx_layout), w_(weights), topo_(topo), rank_(rank), comm_(comm),
      dflash_relay_(std::move(dflash_relay)) {
    const auto& rid = topo.rank(rank);
    tp_size_        = rid.tp.size;
    vtp_size_       = rid.vocab_tp.size;
    pcp_size_       = rid.pcp.size;
    pcp_rank_       = rid.pcp.rank;
    dcp_size_       = rid.dcp.size;
    dcp_rank_       = rid.dcp.rank;
    kv_cp_          = rid.kv_cp.size;
    sp_size_        = full_sp(rid) ? rid.sp.size : 1U;
    sp_rank_        = rid.sp.rank;
    ep_size_        = rid.ep.size;
    etp_size_       = rid.etp.size;
    ep_sharing_     = compute_ep_input_sharing(topo, rank);
    if (cfg_.text.is_moe && ep_sharing_.partially_replicated &&
        (etp_size_ > 1U || comm_.tp_group == nullptr || ep_sharing_.shared_lanes != tp_size_)) {
        throw std::invalid_argument(
            "Qwen35TextExecutor: partially-replicated DP x TP x EP with ETP > 1 requires "
            "explicit SP partitioning across TP lanes");
    }

    const std::uint32_t rep_stage = std::max(1U, tp_size_ * pcp_size_);
    vtp_replicas_                 = (vtp_size_ > rep_stage) ? (vtp_size_ / rep_stage) : 1U;
    if (tp_size_ > 1U) {
        gdn_shard_sz_ = tp_size_;
        gdn_group_    = comm_.tp_group;
    } else if (pcp_size_ > 1U) {
        gdn_shard_sz_ = pcp_size_;
        gdn_group_    = comm_.pcp_group;
    } else {
        gdn_shard_sz_ = 1U;
        gdn_group_    = nullptr;
    }

    layer_to_dflash_slot_.assign(cfg_.text.num_hidden_layers, -1);
    if (cfg_.dflash.present) {
        for (std::size_t i = 0; i < cfg_.dflash.target_layer_ids.size(); ++i) {
            const auto lid = cfg_.dflash.target_layer_ids[i];
            if (lid < layer_to_dflash_slot_.size()) {
                layer_to_dflash_slot_[lid] = static_cast<std::int32_t>(i);
            }
        }
    }

    const std::size_t L = w_.layers.size();
    local_gdn_ordinals_.assign(L, UINT32_MAX);
    local_full_ordinals_.assign(L, UINT32_MAX);
    std::uint32_t g_ord = 0, f_ord = 0;
    for (std::size_t i = 0; i < L; ++i) {
        if (w_.layers[i].kind == LayerKind::Gdn) {
            local_gdn_ordinals_[i] = g_ord++;
        } else {
            local_full_ordinals_[i] = f_ord++;
        }
    }

    if (cfg_.text.is_moe && !w_.layers.empty() && comm_.moe_backend != nullptr) {
        const auto moe_tokens = MoeTokenLayout(rid, comm_).capacity(max_tokens);
        for (std::size_t i = 0; i < w_.layers.size(); ++i) {
            auto mspec = make_qwen35_moe_topology_spec(
                cfg_, w_.layers[i].moe, rid, comm_, moe_tokens,
                w_.layers[i].moe.host_experts.has_value(), nullptr, nullptr,
                ops::EpWireFormat::Bf16, nullptr, ep_sharing_.fully_replicated);
            for (const auto regime : {comm::MoeRegime::Decode, comm::MoeRegime::Prefill}) {
                mspec.regime = regime;
                auto* mb = comm_.moe_backend_for_layer(i, regime);
                if (mb != nullptr) {
                    moe_ws_bytes_ = std::max(moe_ws_bytes_, mb->workspace_bytes(mspec));
                }
            }
        }
    }
    (void)max_batch;
}

std::size_t Qwen35TextExecutor::workspace_bytes(std::int32_t max_tokens,
                                                std::int32_t max_batch) const {
    const auto& tc         = cfg_.text;
    const std::int32_t H   = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D   = static_cast<std::int32_t>(tc.head_dim);
    const std::int32_t Hq  = local_attn_q_heads();
    const std::int32_t HqD = Hq * static_cast<std::int32_t>(dcp_size_);
    const std::int32_t Hk  = local_attn_kv_heads();
    const std::int32_t Kq  = local_gdn_key_width();
    const std::int32_t Kv  = local_gdn_val_width();
    const std::int32_t Cc  = static_cast<std::int32_t>(ctx_.local_gdn_conv_ch);
    const std::int32_t Hv  = static_cast<std::int32_t>(ctx_.local_gdn_value_heads);
    const std::int32_t HkG = static_cast<std::int32_t>(ctx_.local_gdn_key_heads);
    const std::int32_t Dk  = static_cast<std::int32_t>(tc.linear_key_head_dim);
    const std::int32_t Dv  = static_cast<std::int32_t>(tc.linear_value_head_dim);

    const auto max_t_pad =
        std::max(align_up_i32(max_tokens, pcp_size_), align_up_i32(max_tokens, sp_size_));
    const auto ffn_cols = max_t_pad;

    SizingArena s;
    (void)s.alloc_tensor(DType::BF16, {H, max_t_pad}); // outer residual
    const bool partitioned = pcp_size_ > 1U || sp_size_ > 1U;
    const auto local_cols  = [&](std::uint32_t lanes) {
        return 1 + (max_tokens - 1) / static_cast<std::int32_t>(lanes);
    };
    const auto max_local = std::max(pcp_size_ > 1 ? local_cols(pcp_size_) : 0,
                                    sp_size_ > 1 ? local_cols(sp_size_) : 0);
    if (partitioned) {
        (void)s.alloc_tensor(DType::BF16, {H, max_local}); // active_res
        auto gather = s.scope();
        (void)s.alloc_tensor(DType::BF16, {H, max_t_pad}); // target capture or final gather
    }
    if (vtp_size_ > 1U && vtp_replicas_ > 1U) {
        auto embed = s.scope();
        (void)s.alloc_tensor(DType::I32, {max_tokens});
        (void)s.alloc_tensor(DType::BF16, {H, max_tokens});
        (void)s.alloc_tensor(DType::BF16, {H, max_t_pad * static_cast<std::int32_t>(vtp_size_)});
        (void)s.alloc_tensor(DType::I32, {max_t_pad * static_cast<std::int32_t>(vtp_size_)});
    }

    std::size_t gdn_linear = 0, attn_linear = 0, ffn_linear = 0;
    for (const auto& lw : w_.layers) {
        if (lw.kind == LayerKind::Gdn) {
            const auto& g = lw.gdn;
            gdn_linear =
                std::max(gdn_linear, linear_scratch(g.output, max_tokens, gdn_shard_sz_ == 1));
            if (g.single_parent) {
                gdn_linear = std::max(gdn_linear, split_scratch(g.proj0, {Cc, Kv}, max_tokens));
            } else {
                gdn_linear = std::max({gdn_linear, split_scratch(g.proj0, {Kq, Kq}, max_tokens),
                                       split_scratch(g.proj1, {Kv, Kv}, max_tokens)});
            }
        } else {
            attn_linear =
                std::max(attn_linear, attention_projection_workspace_bytes(
                                          lw.attn, Hq * D, Hk * D, max_tokens, tp_size_ == 1U));
        }
        if (!tc.is_moe) {
            const auto& gu = lw.dense.gate_up;
            ffn_linear =
                std::max({ffn_linear, linear_scratch(lw.dense.down, ffn_cols, tp_size_ == 1U),
                          ops::linear_swiglu_workspace_capacity_bytes(
                              gu.weight.qtype, gu.weight.layout, gu.weight.n, gu.weight.k,
                              gu.policy, 1, ffn_cols)});
        }
    }

    // GDN peak scope
    {
        auto gsc = s.scope();
        if (partitioned) {
            (void)s.alloc_tensor(DType::BF16, {H, max_t_pad}); // x_pad
            (void)s.alloc_tensor(DType::BF16, {H, max_local}); // proj_loc
        }
        (void)s.alloc_tensor(DType::BF16, {H, max_t_pad});
        (void)s.alloc_tensor(DType::FP32, {Hv, max_t_pad});
        (void)s.alloc_tensor(DType::FP32, {Hv, max_t_pad});
        (void)s.alloc_tensor(DType::BF16, {Cc, max_t_pad});
        (void)s.alloc_tensor(DType::BF16, {Kv, max_t_pad});
        (void)s.alloc_tensor(DType::BF16, {Kq, max_t_pad});
        (void)s.alloc_tensor(DType::BF16, {Kq, max_t_pad});
        (void)s.alloc_tensor(DType::BF16, {Kv, max_t_pad});
        (void)s.alloc_tensor(DType::BF16, {Dv, Hv, max_t_pad});
        (void)s.alloc_tensor(DType::BF16, {Kv, max_t_pad});
        (void)s.alloc_tensor(DType::BF16, {H, max_t_pad});
        const ops::LinearAttentionGeometry ggeom{Dk, Dv, HkG, Hv};
        const std::size_t gdn_ws = std::max(
            ops::gdn_workspace_capacity_bytes(ggeom, 1, max_t_pad),
            ops::gdn_ragged_workspace_capacity_bytes(ggeom, 1, max_t_pad, 1, max_batch));
        const auto control = ops::gdn_control_proj_workspace_capacity_bytes(Hv, H, 1, max_tokens);
        (void)s.alloc_bytes(std::max({gdn_linear, control, gdn_ws}));
    }

    // Full Attention peak scope
    {
        const ops::AttentionHeadGeometry ageom{D, HqD, Hk};
        const std::size_t attn_ws = std::max(
            ops::causal_paged_attention_workspace_capacity_bytes(ageom, ctx_.main_kv_format,
                                                                 max_batch, 1, max_t_pad),
            ops::causal_paged_attention_ragged_workspace_capacity_bytes(
                ageom, ctx_.main_kv_format, 1, max_t_pad, 1, max_batch));

        if (pcp_size_ > 1U && tp_size_ == 1U) {
            auto psc              = s.scope();
            const auto n_loc      = local_cols(pcp_size_);
            const auto n_pad_pcp  = n_loc * static_cast<std::int32_t>(pcp_size_);
            const std::int32_t cp = static_cast<std::int32_t>(kv_cp_);
            (void)s.alloc_tensor(DType::BF16, {Hq * D, n_loc}); // q_loc
            (void)s.alloc_tensor(DType::BF16, {Hk * D, n_loc}); // k_loc
            (void)s.alloc_tensor(DType::BF16, {Hq * D, n_loc}); // g_loc
            (void)s.alloc_tensor(DType::BF16, {Hk * D, n_loc}); // v_loc
            {
                auto proj_sc = s.scope();
                (void)s.alloc_tensor(DType::BF16, {H, n_loc}); // hnorm
                (void)s.alloc_bytes(attn_linear);
            }
            (void)s.alloc_tensor(DType::BF16, {Hq * D, n_pad_pcp}); // q_pad
            (void)s.alloc_tensor(DType::BF16, {Hk * D, n_pad_pcp}); // k_pad
            (void)s.alloc_tensor(DType::BF16, {Hk * D, n_pad_pcp}); // v_pad
            (void)s.alloc_tensor(DType::BF16, {D * Hq, n_pad_pcp}); // attn_pad
            (void)s.alloc_tensor(DType::FP32, {Hq, n_pad_pcp});     // lse_pad
            {
                auto pa_sc = s.scope();
                (void)s.alloc_bytes(attn_ws);
            }
            (void)s.alloc_tensor(DType::BF16, {D, Hq, n_loc}); // merged_loc
            {
                auto csc          = s.scope();
                const auto layout = ops::plan_attention_cp_packed_layout(D, Hq, n_loc, cp);
                (void)alloc_packed_cp_buffer(s, layout, cp); // packed_send
                (void)alloc_packed_cp_buffer(s, layout, cp); // packed_recv
            }
            (void)s.alloc_bytes(attn_linear);
        }

        auto asc = s.scope();
        if (sp_size_ > 1U) {
            (void)s.alloc_tensor(DType::BF16, {H, max_t_pad}); // x_pad
        }
        (void)s.alloc_tensor(DType::BF16, {Hq * D, max_t_pad}); // q
        (void)s.alloc_tensor(DType::BF16, {Hk * D, max_t_pad}); // k
        (void)s.alloc_tensor(DType::BF16, {Hq * D, max_t_pad}); // g
        (void)s.alloc_tensor(DType::BF16, {Hk * D, max_t_pad}); // v
        {
            auto proj_sc = s.scope();
            (void)s.alloc_tensor(DType::BF16, {H, max_t_pad}); // hnorm
            (void)s.alloc_bytes(attn_linear);
        }
        (void)s.alloc_tensor(DType::BF16, {D, Hq, max_t_pad}); // attn_out
        {
            auto cp_sc = s.scope();
            if (kv_cp_ == 1U) {
                (void)s.alloc_bytes(attn_ws);
            } else if (dcp_size_ > 1U) {
                const std::int32_t dcp = static_cast<std::int32_t>(dcp_size_);
                (void)s.alloc_tensor(DType::BF16, {Hq * D, max_t_pad, dcp}); // q_ag
                (void)s.alloc_tensor(DType::BF16, {HqD * D, max_t_pad});     // q_out_flat
                (void)s.alloc_tensor(DType::BF16, {D, HqD, max_t_pad});      // attn_dcp
                (void)s.alloc_tensor(DType::FP32, {HqD, max_t_pad});         // lse_dcp
                {
                    auto pa_sc = s.scope();
                    (void)s.alloc_bytes(attn_ws);
                }
                {
                    auto csc = s.scope();
                    const auto layout_d =
                        ops::plan_attention_cp_packed_layout(D, Hq, max_t_pad, dcp);
                    if (pcp_size_ == 1U) {
                        (void)alloc_packed_cp_buffer(s, layout_d, dcp);
                        (void)alloc_packed_cp_buffer(s, layout_d, dcp);
                    } else {
                        const std::int32_t pcp = static_cast<std::int32_t>(pcp_size_);
                        (void)s.alloc_tensor(DType::BF16, {D, Hq, max_t_pad}); // o_mid
                        (void)s.alloc_tensor(DType::FP32, {Hq, max_t_pad});    // lse_mid
                        {
                            auto s1 = s.scope();
                            (void)alloc_packed_cp_buffer(s, layout_d, dcp);
                            (void)alloc_packed_cp_buffer(s, layout_d, dcp);
                        }
                        {
                            auto s2 = s.scope();
                            const auto layout_1 =
                                ops::plan_attention_cp_packed_layout(D, Hq, max_t_pad, 1);
                            (void)alloc_packed_cp_buffer(s, layout_1, 1);
                            (void)alloc_packed_cp_buffer(s, layout_1, pcp);
                        }
                    }
                }
            } else {
                const std::int32_t cp = static_cast<std::int32_t>(kv_cp_);
                (void)s.alloc_tensor(DType::FP32, {Hq, max_t_pad}); // lse_loc
                {
                    auto pa_sc = s.scope();
                    (void)s.alloc_bytes(attn_ws);
                }
                {
                    auto csc = s.scope();
                    const auto layout_1 =
                        ops::plan_attention_cp_packed_layout(D, Hq, max_t_pad, 1);
                    (void)alloc_packed_cp_buffer(s, layout_1, 1);
                    (void)alloc_packed_cp_buffer(s, layout_1, cp);
                }
            }
        }
        if (sp_size_ > 1U) {
            (void)s.alloc_tensor(DType::BF16, {H, max_t_pad});            // proj_pad
            (void)s.alloc_tensor(DType::BF16, {H, local_cols(sp_size_)}); // proj_loc
        } else if (tp_size_ > 1U) {
            (void)s.alloc_tensor(DType::BF16, {H, max_t_pad}); // proj_out
        }
        (void)s.alloc_bytes(attn_linear);
    }

    // FFN / MoE peak scope
    {
        auto fsc = s.scope();
        if (!tc.is_moe) {
            const auto local_I = static_cast<std::int32_t>(tc.intermediate_size / tp_size_);
            const auto cols    = ffn_cols;
            if (sp_size_ > 1U) {
                (void)s.alloc_tensor(DType::BF16, {H, cols}); // gathered residual
            }
            if (tp_size_ > 1U || sp_size_ > 1U) {
                (void)s.alloc_tensor(DType::BF16, {H, cols}); // projection before reduction
            }
            (void)s.alloc_tensor(DType::BF16, {local_I, cols});
            (void)s.alloc_tensor(DType::BF16, {H, cols}); // hnorm
            (void)s.alloc_bytes(ffn_linear);
        } else {
            if (ep_sharing_.partially_replicated) {
                (void)s.alloc_bytes(std::max<std::size_t>(256, moe_ws_bytes_));
                const auto lanes = ep_sharing_.shared_lanes;
                const auto cols  = local_cols(lanes);
                (void)s.alloc_tensor(DType::BF16, {H, cols}); // slice_out
                (void)s.alloc_tensor(DType::BF16, {H, cols}); // hnorm
                (void)s.alloc_tensor(DType::I32, {cols});     // sliced validity mask
                (void)s.alloc_tensor(DType::BF16, {H, cols * static_cast<int>(lanes)});
            } else {
                const MoeTokenLayout layout(topo_.rank(rank_), comm_);
                (void)s.alloc_bytes(layout.workspace_bytes(H, max_tokens, moe_ws_bytes_));
            }
        }
    }

    return s.peak_bytes(256);
}

void Qwen35TextExecutor::finish_layer(
    std::size_t local_idx, const Tensor& active, Tensor& residual, const Tensor& captures,
    Tensor& relay_buf, const common::dflash::DFlashRaggedRelayDeviceWindow* relay_window,
    std::int32_t padded_tokens, comm::CollectiveGroup* partition, WorkspaceArena& workspace,
    const ExecutionView& exec) const {
    const auto layer = w_.layers[local_idx].global_layer_idx;
    const auto n     = residual.ne[1];
    if (!partition) {
        maybe_capture_dflash(layer, active, captures, relay_buf, relay_window, n, exec);
        return;
    }
    const bool last            = local_idx + 1 == w_.layers.size();
    const bool need_dflash_tap = dflash_relay_.active
                                     ? (relay_buf.data != nullptr &&
                                        layer < dflash_relay_.layer_to_relay_slot.size() &&
                                        dflash_relay_.layer_to_relay_slot[layer] >= 0)
                                     : (captures.data != nullptr &&
                                        layer < layer_to_dflash_slot_.size() &&
                                        layer_to_dflash_slot_[layer] >= 0);
    if (!last && !need_dflash_tap) { return; }

    // A target tap and the final residual can share one gather. Keep the
    // intermediate buffer scoped to this layer and never capture the padding.
    auto scope      = workspace.scope();
    Tensor gathered = padded_tokens == n
                          ? residual
                          : workspace.alloc_tensor(DType::BF16, {residual.ne[0], padded_tokens});
    common::TokenPartition::all_gather_uniform(active, gathered, *partition, exec);
    const Tensor live_gathered = gathered.ne[1] == n ? gathered : gathered.slice(1, 0, n);
    maybe_capture_dflash(layer, live_gathered, captures, relay_buf, relay_window, n, exec);
    if (last && padded_tokens != n) {
        copy_bytes_async(residual.memory_span(),
                         gathered.const_memory_span().subspan(0, residual.bytes()), exec);
    }
}

void Qwen35TextExecutor::maybe_capture_dflash(
    std::uint32_t global_layer, const Tensor& residual, const Tensor& captures, Tensor& relay_buf,
    const common::dflash::DFlashRaggedRelayDeviceWindow* relay_window, std::int32_t tokens,
    const ExecutionView& exec) const {
    if (dflash_relay_.active) {
        if (relay_buf.data == nullptr || global_layer >= dflash_relay_.layer_to_relay_slot.size()) {
            return;
        }
        const std::int32_t plane = dflash_relay_.layer_to_relay_slot[global_layer];
        if (plane < 0) { return; }
        common::dflash::capture_dflash_relay_plane(residual, relay_buf, plane, relay_window, exec);
        return;
    }
    if (captures.data == nullptr || global_layer >= layer_to_dflash_slot_.size()) { return; }
    const std::int32_t slot = layer_to_dflash_slot_[global_layer];
    if (slot < 0) { return; }
    const std::int32_t H  = static_cast<std::int32_t>(cfg_.text.hidden_size);
    const std::int32_t nt = static_cast<std::int32_t>(cfg_.dflash.target_layer_ids.size());
    const std::size_t dst_pitch = static_cast<std::size_t>(nt) * H * 2U;
    const std::size_t src_pitch = static_cast<std::size_t>(H) * 2U;
    auto* dst_base =
        static_cast<std::byte*>(captures.data) + static_cast<std::size_t>(slot) * H * 2U;
    copy_rows_async(MemorySpan{dst_base, captures.bytes() - static_cast<std::size_t>(slot) * H * 2U,
                               MemoryKind::Device, exec.device_id()},
                    dst_pitch,
                    ConstMemorySpan{static_cast<const std::byte*>(residual.data), residual.bytes(),
                                    MemoryKind::Device, exec.device_id()},
                    src_pitch, src_pitch, static_cast<std::size_t>(tokens), exec);
}

void Qwen35TextExecutor::run_layer_gdn_ragged(std::size_t local_idx, std::uint32_t gdn_ord,
                                              Tensor& residual, const RaggedTextStepInput& in,
                                              bool sp_active, bool pcp_split_active,
                                              std::int32_t n_pad, WorkspaceArena& ws,
                                              const ExecutionView& exec) const {
    const auto& tc        = cfg_.text;
    const auto& lw        = w_.layers[local_idx];
    const std::int32_t N  = in.batch.total_tokens;
    const std::int32_t H  = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t Kq = local_gdn_key_width();
    const std::int32_t Kv = local_gdn_val_width();
    const std::int32_t Cc = static_cast<std::int32_t>(ctx_.local_gdn_conv_ch);
    const std::int32_t Hv = static_cast<std::int32_t>(ctx_.local_gdn_value_heads);
    const std::int32_t Hk = static_cast<std::int32_t>(ctx_.local_gdn_key_heads);
    const std::int32_t Dk = static_cast<std::int32_t>(tc.linear_key_head_dim);
    const std::int32_t Dv = static_cast<std::int32_t>(tc.linear_value_head_dim);

    auto scope = ws.scope();

    // If token-partitioned (PCP2 or SP2), gather full [H, N] input from local residual slice!
    const bool tok_part = pcp_split_active || sp_active;
    comm::CollectiveGroup* part_grp = pcp_split_active ? comm_.pcp_group : comm_.sp_group;
    Tensor x_full = residual;
    if (tok_part) {
        Tensor x_pad = ws.alloc_tensor(DType::BF16, {H, n_pad});
        common::TokenPartition::all_gather_uniform(residual, x_pad, *part_grp, exec);
        x_full = Tensor(x_pad.memory_span().subspan(0, static_cast<std::size_t>(H) * N * 2U),
                        DType::BF16, {H, N});
    }

    Tensor hnorm = ws.alloc_tensor(DType::BF16, {H, N});
    Tensor g     = ws.alloc_tensor(DType::FP32, {Hv, N});
    Tensor beta  = ws.alloc_tensor(DType::FP32, {Hv, N});

    if (lw.gdn.ab_combined) {
        ops::gdn_norm_control_proj(x_full, lw.input_norm, tc.rms_norm_eps, lw.gdn.a_proj,
                                   lw.gdn.a_log, lw.gdn.dt_bias, hnorm, {g, beta}, ws, exec, true);
    } else {
        ops::gdn_norm_control_proj(x_full, lw.input_norm, tc.rms_norm_eps, lw.gdn.a_proj,
                                   lw.gdn.b_proj, lw.gdn.a_log, lw.gdn.dt_bias, hnorm, {g, beta},
                                   ws, exec, true);
    }

    Tensor qkv_raw = ws.alloc_tensor(DType::BF16, {Cc, N});
    Tensor z       = ws.alloc_tensor(DType::BF16, {Kv, N});
    {
        auto psc = ws.scope();
        if (lw.gdn.single_parent) {
            const std::array<ops::SplitOutputSlice, 2> outs{{{qkv_raw, 0, Cc}, {z, 0, Kv}}};
            ops::linear_split(hnorm, lw.gdn.proj0.weight, outs, lw.gdn.proj0.policy, ws, exec);
        } else {
            const std::array<ops::SplitOutputSlice, 2> o0{{{qkv_raw, 0, Kq}, {qkv_raw, Kq, Kq}}};
            ops::linear_split(hnorm, lw.gdn.proj0.weight, o0, lw.gdn.proj0.policy, ws, exec);
            const std::array<ops::SplitOutputSlice, 2> o1{{{qkv_raw, 2 * Kq, Kv}, {z, 0, Kv}}};
            ops::linear_split(hnorm, lw.gdn.proj1.weight, o1, lw.gdn.proj1.policy, ws, exec);
        }
    }

    Tensor q = ws.alloc_tensor(DType::BF16, {Kq, N});
    Tensor k = ws.alloc_tensor(DType::BF16, {Kq, N});
    Tensor v = ws.alloc_tensor(DType::BF16, {Kv, N});
    const ops::LinearStateView conv_st{in.state, ctx_.state_field(ctx_.gdn_conv_field_idx), gdn_ord};
    ops::causal_conv1d_silu(qkv_raw, lw.gdn.convolution, in.batch, conv_st,
                            ops::CausalConvSplitOutputs{q, k, v}, exec,
                            ops::CausalConvOptions{.width = 4, .apply_silu = true});

    Tensor gdn_out = ws.alloc_tensor(DType::BF16, {Dv, Hv, N});
    const ops::LinearAttentionGeometry ggeom{Dk, Dv, Hk, Hv};
    const ops::LinearStateView rec_st{in.state, ctx_.state_field(ctx_.gdn_recurrent_field_idx), gdn_ord};
    {
        auto rsc = ws.scope();
        ops::gated_delta_net(q.view({Dk, Hk, N}), k.view({Dk, Hk, N}), v.view({Dv, Hv, N}), g, beta,
                             in.batch, ggeom, rec_st, ws, gdn_out, exec,
                             ops::GdnOptions{.scale = 0.0F, .normalize_qk = true});
    }

    const Tensor gdn_flat = gdn_out.view({Dv, Hv * N});
    const Tensor z_flat   = z.view({Dv, Hv * N});
    auto run_gdn_out_proj = [&](Tensor& dst, const Tensor* inline_res) {
        ops::LinearEpilogue epi{};
        epi.residual = inline_res;
        Tensor gated = ws.alloc_tensor(DType::BF16, {Dv, Hv * N});
        ops::gated_rmsnorm(gdn_flat, lw.gdn.norm, z_flat, gated, ops::NormGateKind::SiLU, exec,
                           ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = false});
        ops::linear(gated.view({Kv, N}), lw.gdn.output.weight, dst, lw.gdn.output.policy, ws, exec,
                    epi);
    };

    if (tok_part) {
        Tensor proj_pad = ws.alloc_tensor(DType::BF16, {H, n_pad});
        Tensor proj_n(proj_pad.memory_span().subspan(0, static_cast<std::size_t>(H) * N * 2U),
                      DType::BF16, {H, N});
        run_gdn_out_proj(proj_n, nullptr);
        zero_tail_cols(proj_pad, N, n_pad, exec);
        Tensor proj_loc = ws.alloc_tensor(DType::BF16, {H, residual.ne[1]});
        common::TokenPartition::reduce_scatter_uniform(proj_pad, proj_loc, *part_grp, exec);
        ops::residual_add(proj_loc, residual, exec);
    } else if (gdn_shard_sz_ == 1U) {
        run_gdn_out_proj(residual, &residual);
    } else {
        Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, N});
        run_gdn_out_proj(proj_out, nullptr);
        if (gdn_group_ != nullptr) { group_all_reduce_sum(gdn_group_, proj_out, exec); }
        ops::residual_add(proj_out, residual, exec);
    }
}

void Qwen35TextExecutor::run_layer_gdn_batched(std::size_t local_idx, std::uint32_t gdn_ord,
                                               Tensor& residual, std::int32_t W, std::int32_t B,
                                               const BatchedTextStepInput& in, bool sp_active,
                                               WorkspaceArena& ws,
                                               const ExecutionView& exec) const {
    const auto& tc        = cfg_.text;
    const auto& lw        = w_.layers[local_idx];
    const std::int32_t T  = W * B;
    const std::int32_t H  = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t Kq = local_gdn_key_width();
    const std::int32_t Kv = local_gdn_val_width();
    const std::int32_t Cc = static_cast<std::int32_t>(ctx_.local_gdn_conv_ch);
    const std::int32_t Hv = static_cast<std::int32_t>(ctx_.local_gdn_value_heads);
    const std::int32_t Hk = static_cast<std::int32_t>(ctx_.local_gdn_key_heads);
    const std::int32_t Dk = static_cast<std::int32_t>(tc.linear_key_head_dim);
    const std::int32_t Dv = static_cast<std::int32_t>(tc.linear_value_head_dim);

    auto scope   = ws.scope();
    Tensor x_in  = residual;
    if (sp_active) {
        x_in = ws.alloc_tensor(DType::BF16, {H, T});
        common::TokenPartition::all_gather_uniform(residual, x_in, *comm_.sp_group, exec);
    }

    Tensor hnorm = ws.alloc_tensor(DType::BF16, {H, T});
    Tensor g     = ws.alloc_tensor(DType::FP32, {Hv, T});
    Tensor beta  = ws.alloc_tensor(DType::FP32, {Hv, T});

    if (lw.gdn.ab_combined) {
        ops::gdn_norm_control_proj(x_in, lw.input_norm, tc.rms_norm_eps, lw.gdn.a_proj,
                                   lw.gdn.a_log, lw.gdn.dt_bias, hnorm, {g, beta}, ws, exec, true);
    } else {
        ops::gdn_norm_control_proj(x_in, lw.input_norm, tc.rms_norm_eps, lw.gdn.a_proj,
                                   lw.gdn.b_proj, lw.gdn.a_log, lw.gdn.dt_bias, hnorm, {g, beta},
                                   ws, exec, true);
    }

    Tensor qkv_raw = ws.alloc_tensor(DType::BF16, {Cc, T});
    Tensor z       = ws.alloc_tensor(DType::BF16, {Kv, T});
    {
        auto psc = ws.scope();
        if (lw.gdn.single_parent) {
            const std::array<ops::SplitOutputSlice, 2> outs{{{qkv_raw, 0, Cc}, {z, 0, Kv}}};
            ops::linear_split(hnorm, lw.gdn.proj0.weight, outs, lw.gdn.proj0.policy, ws, exec);
        } else {
            const std::array<ops::SplitOutputSlice, 2> o0{{{qkv_raw, 0, Kq}, {qkv_raw, Kq, Kq}}};
            ops::linear_split(hnorm, lw.gdn.proj0.weight, o0, lw.gdn.proj0.policy, ws, exec);
            const std::array<ops::SplitOutputSlice, 2> o1{{{qkv_raw, 2 * Kq, Kv}, {z, 0, Kv}}};
            ops::linear_split(hnorm, lw.gdn.proj1.weight, o1, lw.gdn.proj1.policy, ws, exec);
        }
    }

    Tensor q = ws.alloc_tensor(DType::BF16, {Kq, W, B});
    Tensor k = ws.alloc_tensor(DType::BF16, {Kq, W, B});
    Tensor v = ws.alloc_tensor(DType::BF16, {Kv, W, B});
    const ops::LinearStateView conv_st{in.state, ctx_.state_field(ctx_.gdn_conv_field_idx), gdn_ord};
    ops::CausalConvOptions copts{.width = 4, .apply_silu = true};
    if (in.replay_records != nullptr) {
        auto lv = in.replay_records->layer(static_cast<std::int32_t>(gdn_ord), B);
        ops::causal_conv1d_silu_record(qkv_raw.view({Cc, W, B}), lw.gdn.convolution, conv_st,
                                       in.valid_columns, lv.conv,
                                       ops::CausalConvSplitOutputs{q, k, v}, exec, copts);
    } else {
        ops::causal_conv1d_silu(qkv_raw.view({Cc, W, B}), lw.gdn.convolution, conv_st,
                                in.valid_columns, ops::CausalConvSplitOutputs{q, k, v}, exec, copts);
    }

    Tensor gdn_out = ws.alloc_tensor(DType::BF16, {Dv, Hv, W, B});
    const ops::LinearAttentionGeometry ggeom{Dk, Dv, Hk, Hv};
    const ops::LinearStateView rec_st{in.state, ctx_.state_field(ctx_.gdn_recurrent_field_idx), gdn_ord};
    ops::GdnOptions gopts{.scale = 0.0F, .normalize_qk = true};
    {
        auto rsc = ws.scope();
        if (in.replay_records != nullptr) {
            auto lv = in.replay_records->layer(static_cast<std::int32_t>(gdn_ord), B);
            ops::gated_delta_net_replay_record(q.view({Dk, Hk, W, B}), k.view({Dk, Hk, W, B}),
                                               v.view({Dv, Hv, W, B}), g.view({Hv, W, B}),
                                               beta.view({Hv, W, B}), in.valid_columns, ggeom,
                                               rec_st, lv.recurrence, gdn_out, exec, gopts);
        } else {
            ops::gated_delta_net(q.view({Dk, Hk, W, B}), k.view({Dk, Hk, W, B}),
                                 v.view({Dv, Hv, W, B}), g.view({Hv, W, B}), beta.view({Hv, W, B}),
                                 in.valid_columns, ggeom, rec_st, ws, gdn_out, exec, gopts);
        }
    }

    const Tensor gdn_flat = gdn_out.view({Dv, Hv * T});
    const Tensor z_flat   = z.view({Dv, Hv * T});
    auto run_gdn_out_proj = [&](Tensor& dst, const Tensor* inline_res) {
        ops::LinearEpilogue epi{};
        epi.residual = inline_res;
        Tensor gated = ws.alloc_tensor(DType::BF16, {Dv, Hv * T});
        ops::gated_rmsnorm(gdn_flat, lw.gdn.norm, z_flat, gated, ops::NormGateKind::SiLU, exec,
                           ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = false});
        ops::linear(gated.view({Kv, T}), lw.gdn.output.weight, dst, lw.gdn.output.policy, ws, exec,
                    epi);
    };

    if (sp_active) {
        Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T});
        run_gdn_out_proj(proj_out, nullptr);
        Tensor proj_loc = ws.alloc_tensor(DType::BF16, {H, residual.ne[1]});
        common::TokenPartition::reduce_scatter_uniform(proj_out, proj_loc, *comm_.sp_group, exec);
        ops::residual_add(proj_loc, residual, exec);
    } else if (gdn_shard_sz_ == 1U) {
        run_gdn_out_proj(residual, &residual);
    } else {
        Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T});
        run_gdn_out_proj(proj_out, nullptr);
        if (gdn_group_ != nullptr) { group_all_reduce_sum(gdn_group_, proj_out, exec); }
        ops::residual_add(proj_out, residual, exec);
    }
}

void Qwen35TextExecutor::run_layer_attn_ragged(std::size_t local_idx, std::uint32_t full_ord,
                                               Tensor& residual, const RaggedTextStepInput& in,
                                               bool sp_active, bool pcp_split_active,
                                               std::int32_t n_pad, WorkspaceArena& ws,
                                               const ExecutionView& exec) const {
    const auto& tc        = cfg_.text;
    const auto& lw        = w_.layers[local_idx];
    const std::int32_t N  = in.batch.total_tokens;
    const std::int32_t H  = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D  = static_cast<std::int32_t>(tc.head_dim);
    const std::int32_t Hq = local_attn_q_heads();
    const std::int32_t Hk = local_attn_kv_heads();

    auto scope = ws.scope();

    const ops::RopeSpec rspec{
        .layout            = ops::RopeLayout::SplitHalf,
        .rotary_dim        = static_cast<std::int32_t>(tc.rotary_dim),
        .theta             = tc.rope_theta,
        .mrope_sections    = tc.mrope_section,
        .mrope_interleaved = tc.mrope_interleaved,
    };

    auto project_qkgv = [&](const Tensor& x_in, std::int32_t cols, Tensor& q, Tensor& k, Tensor& g,
                            Tensor& v) {
        auto psc = ws.scope();
        Tensor hnorm = ws.alloc_tensor(DType::BF16, {H, cols});
        ops::rmsnorm(x_in, lw.input_norm, hnorm, exec,
                     ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
        if (lw.attn.split_4_proj) {
            ops::linear(hnorm, lw.attn.q_proj.weight, q, lw.attn.q_proj.policy, ws, exec);
            ops::linear(hnorm, lw.attn.k_proj.weight, k, lw.attn.k_proj.policy, ws, exec);
            ops::linear(hnorm, lw.attn.g_proj.weight, g, lw.attn.g_proj.policy, ws, exec);
            ops::linear(hnorm, lw.attn.v_proj.weight, v, lw.attn.v_proj.policy, ws, exec);
        } else if (lw.attn.single_parent) {
            const std::array<ops::SplitOutputSlice, 4> outs{
                {{q, 0, Hq * D}, {k, 0, Hk * D}, {g, 0, Hq * D}, {v, 0, Hk * D}}};
            ops::linear_split(hnorm, lw.attn.proj0.weight, outs, lw.attn.proj0.policy, ws, exec);
        } else {
            const std::array<ops::SplitOutputSlice, 2> o0{{{q, 0, Hq * D}, {k, 0, Hk * D}}};
            ops::linear_split(hnorm, lw.attn.proj0.weight, o0, lw.attn.proj0.policy, ws, exec);
            const std::array<ops::SplitOutputSlice, 2> o1{{{g, 0, Hq * D}, {v, 0, Hk * D}}};
            ops::linear_split(hnorm, lw.attn.proj1.weight, o1, lw.attn.proj1.policy, ws, exec);
        }
    };

    // PCP2 × TP1 Prefill path: QKV/O computed on local N_loc slice (2x GEMM speedup),
    // AllGather(q,k,v) -> striped kv_cp paged attention -> AllToAll(attn, lse) -> LSE merge!
    if (pcp_split_active) {
        const std::int32_t n_loc = residual.ne[1];
        Tensor q_loc = ws.alloc_tensor(DType::BF16, {Hq * D, n_loc});
        Tensor k_loc = ws.alloc_tensor(DType::BF16, {Hk * D, n_loc});
        Tensor g_loc = ws.alloc_tensor(DType::BF16, {Hq * D, n_loc});
        Tensor v_loc = ws.alloc_tensor(DType::BF16, {Hk * D, n_loc});
        project_qkgv(residual, n_loc, q_loc, k_loc, g_loc, v_loc);

        Tensor q_pad = ws.alloc_tensor(DType::BF16, {Hq * D, n_pad});
        Tensor k_pad = ws.alloc_tensor(DType::BF16, {Hk * D, n_pad});
        Tensor v_pad = ws.alloc_tensor(DType::BF16, {Hk * D, n_pad});
        group_all_gather(comm_.pcp_group, q_loc, q_pad, exec);
        group_all_gather(comm_.pcp_group, k_loc, k_pad, exec);
        group_all_gather(comm_.pcp_group, v_loc, v_pad, exec);

        Tensor q3(q_pad.memory_span().subspan(0, static_cast<std::size_t>(Hq * D) * N * 2U),
                  DType::BF16, {D, Hq, N});
        Tensor k3(k_pad.memory_span().subspan(0, static_cast<std::size_t>(Hk * D) * N * 2U),
                  DType::BF16, {D, Hk, N});
        Tensor v3(v_pad.memory_span().subspan(0, static_cast<std::size_t>(Hk * D) * N * 2U),
                  DType::BF16, {D, Hk, N});
        ops::rmsnorm_rope(in.positions, lw.attn.query_norm, lw.attn.key_norm, tc.rms_norm_eps, rspec,
                          q3, k3, exec, /*unit_offset=*/true);

        Tensor attn_pad = ws.alloc_tensor(DType::BF16, {D * Hq, n_pad});
        Tensor lse_pad  = ws.alloc_tensor(DType::FP32, {Hq, n_pad});
        Tensor attn_n(attn_pad.memory_span().subspan(0, static_cast<std::size_t>(D * Hq) * N * 2U),
                      DType::BF16, {D, Hq, N});
        Tensor lse_n(lse_pad.memory_span().subspan(0, static_cast<std::size_t>(Hq) * N * 4U),
                     DType::FP32, {Hq, N});
        const ops::AttentionHeadGeometry geom{D, Hq, Hk};
        ops::AttentionMathOptions aopts{};
        aopts.hadamard_k = ctx_.main_kv_format.hadamard_k;
        aopts.hadamard_v = ctx_.main_kv_format.hadamard_v;
        aopts.lse_out    = &lse_n;
        {
            auto asc = ws.scope();
            ops::causal_paged_attention(q3, k3, v3, in.batch, geom, in.main_kv, full_ord, ws,
                                        attn_n, exec, aopts);
        }
        zero_tail_cols(attn_pad, N, n_pad, exec);
        zero_tail_cols(lse_pad, N, n_pad, exec);

        const std::int32_t cp = static_cast<std::int32_t>(kv_cp_);
        Tensor merged_loc     = ws.alloc_tensor(DType::BF16, {D, Hq, n_loc});
        Tensor g_loc3         = g_loc.view({D, Hq, n_loc});
        {
            auto csc          = ws.scope();
            const auto layout = ops::plan_attention_cp_packed_layout(D, Hq, n_loc, cp);
            if (layout.o_bytes_per_peer <= kPackedCpTokensMaxOBytes) {
                Tensor packed_send = alloc_packed_cp_buffer(ws, layout, cp);
                Tensor packed_recv = alloc_packed_cp_buffer(ws, layout, cp);
                ops::attention_cp_pack_o_lse(attn_pad.view({D, Hq, n_pad}), lse_pad,
                                             ops::AttentionCpSplitAxis::Tokens, cp, packed_send,
                                             exec);
                group_all_to_all(comm_.kv_cp_group, packed_send, packed_recv,
                                 layout.peer_stride_bytes, exec);
                ops::attention_lse_merge_packed(packed_recv, cp, merged_loc, exec, &g_loc3);
            } else {
                Tensor recv_outs = ws.alloc_tensor(DType::BF16, {D, Hq, n_loc, cp});
                Tensor recv_lses = ws.alloc_tensor(DType::FP32, {Hq, n_loc, cp});
                group_all_to_all(comm_.kv_cp_group, attn_pad, recv_outs,
                                 static_cast<std::size_t>(D * Hq) * static_cast<std::size_t>(n_loc),
                                 exec);
                group_all_to_all(comm_.kv_cp_group, lse_pad, recv_lses,
                                 static_cast<std::size_t>(Hq) * static_cast<std::size_t>(n_loc),
                                 exec);
                ops::attention_lse_merge(recv_outs, recv_lses, merged_loc, exec, &g_loc3);
            }
        }
        ops::linear(merged_loc.view({Hq * D, n_loc}), lw.attn.output.weight, residual,
                    lw.attn.output.policy, ws, exec, ops::LinearEpilogue{.residual = &residual});
        return;
    }

    Tensor x_full = residual;
    if (sp_active) {
        Tensor x_pad = ws.alloc_tensor(DType::BF16, {H, n_pad});
        common::TokenPartition::all_gather_uniform(residual, x_pad, *comm_.sp_group, exec);
        x_full = Tensor(x_pad.memory_span().subspan(0, static_cast<std::size_t>(H) * N * 2U),
                        DType::BF16, {H, N});
    }

    Tensor q = ws.alloc_tensor(DType::BF16, {Hq * D, N});
    Tensor k = ws.alloc_tensor(DType::BF16, {Hk * D, N});
    Tensor g = ws.alloc_tensor(DType::BF16, {Hq * D, N});
    Tensor v = ws.alloc_tensor(DType::BF16, {Hk * D, N});
    project_qkgv(x_full, N, q, k, g, v);

    Tensor q3 = q.view({D, Hq, N});
    Tensor k3 = k.view({D, Hk, N});
    Tensor v3 = v.view({D, Hk, N});
    Tensor g3 = g.view({D, Hq, N});
    ops::rmsnorm_rope(in.positions, lw.attn.query_norm, lw.attn.key_norm, tc.rms_norm_eps, rspec,
                      q3, k3, exec, /*unit_offset=*/true);

    Tensor attn_out = ws.alloc_tensor(DType::BF16, {D, Hq, N});
    ops::AttentionMathOptions aopts{};
    aopts.hadamard_k = ctx_.main_kv_format.hadamard_k;
    aopts.hadamard_v = ctx_.main_kv_format.hadamard_v;

    if (kv_cp_ == 1U) {
        aopts.output_gate = &g3;
        const ops::AttentionHeadGeometry geom{D, Hq, Hk};
        auto asc = ws.scope();
        ops::causal_paged_attention(q3, k3, v3, in.batch, geom, in.main_kv, full_ord, ws, attn_out,
                                    exec, aopts);
    } else if (dcp_size_ > 1U && comm_.dcp_group != nullptr) {
        auto cp_sc                = ws.scope();
        const std::int32_t Hq_dcp = Hq * static_cast<std::int32_t>(dcp_size_);
        Tensor q_dcp = dcp_all_gather_q(comm_.dcp_group, q, Hq, D, N, dcp_size_, ws, exec);
        Tensor attn_dcp = ws.alloc_tensor(DType::BF16, {D, Hq_dcp, N});
        Tensor lse_dcp  = ws.alloc_tensor(DType::FP32, {Hq_dcp, N});
        aopts.lse_out   = &lse_dcp;
        const ops::AttentionHeadGeometry geom{D, Hq_dcp, Hk};
        {
            auto asc = ws.scope();
            ops::causal_paged_attention(q_dcp, k3, v3, in.batch, geom, in.main_kv, full_ord, ws,
                                        attn_dcp, exec, aopts);
        }
        run_dcp_or_hybrid_packed_merge(attn_dcp, lse_dcp, g3, attn_out, D, Hq, N, dcp_size_,
                                       pcp_size_, comm_, ws, exec);
    } else {
        auto cp_sc     = ws.scope();
        Tensor lse_loc = ws.alloc_tensor(DType::FP32, {Hq, N});
        aopts.lse_out  = &lse_loc;
        const ops::AttentionHeadGeometry geom{D, Hq, Hk};
        {
            auto asc = ws.scope();
            ops::causal_paged_attention(q3, k3, v3, in.batch, geom, in.main_kv, full_ord, ws,
                                        attn_out, exec, aopts);
        }
        run_pcp_allgather_packed_merge(attn_out, lse_loc, g3, attn_out, D, Hq, N, kv_cp_,
                                       comm_.kv_cp_group, ws, exec);
    }

    if (sp_active) {
        Tensor proj_pad = ws.alloc_tensor(DType::BF16, {H, n_pad});
        Tensor proj_n(proj_pad.memory_span().subspan(0, static_cast<std::size_t>(H) * N * 2U),
                      DType::BF16, {H, N});
        ops::linear(attn_out.view({Hq * D, N}), lw.attn.output.weight, proj_n,
                    lw.attn.output.policy, ws, exec);
        zero_tail_cols(proj_pad, N, n_pad, exec);
        Tensor proj_loc = ws.alloc_tensor(DType::BF16, {H, residual.ne[1]});
        common::TokenPartition::reduce_scatter_uniform(proj_pad, proj_loc, *comm_.sp_group, exec);
        ops::residual_add(proj_loc, residual, exec);
    } else if (tp_size_ == 1U) {
        ops::linear(attn_out.view({Hq * D, N}), lw.attn.output.weight, residual,
                    lw.attn.output.policy, ws, exec, ops::LinearEpilogue{.residual = &residual});
    } else {
        Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, N});
        ops::linear(attn_out.view({Hq * D, N}), lw.attn.output.weight, proj_out,
                    lw.attn.output.policy, ws, exec);
        if (comm_.tp_group != nullptr) {
            group_all_reduce_sum(comm_.tp_group, proj_out, exec);
        }
        ops::residual_add(proj_out, residual, exec);
    }
}

void Qwen35TextExecutor::run_layer_attn_batched(std::size_t local_idx, std::uint32_t full_ord,
                                                Tensor& residual, std::int32_t W, std::int32_t B,
                                                const BatchedTextStepInput& in, bool sp_active,
                                                WorkspaceArena& ws,
                                                const ExecutionView& exec) const {
    const auto& tc        = cfg_.text;
    const auto& lw        = w_.layers[local_idx];
    const std::int32_t T  = W * B;
    const std::int32_t H  = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D  = static_cast<std::int32_t>(tc.head_dim);
    const std::int32_t Hq = local_attn_q_heads();
    const std::int32_t Hk = local_attn_kv_heads();

    auto scope = ws.scope();
    Tensor x_in = residual;
    if (sp_active) {
        x_in = ws.alloc_tensor(DType::BF16, {H, T});
        common::TokenPartition::all_gather_uniform(residual, x_in, *comm_.sp_group, exec);
    }

    Tensor q = ws.alloc_tensor(DType::BF16, {Hq * D, T});
    Tensor k = ws.alloc_tensor(DType::BF16, {Hk * D, T});
    Tensor g = ws.alloc_tensor(DType::BF16, {Hq * D, T});
    Tensor v = ws.alloc_tensor(DType::BF16, {Hk * D, T});

    {
        auto psc = ws.scope();
        Tensor hnorm = ws.alloc_tensor(DType::BF16, {H, T});
        ops::rmsnorm(x_in, lw.input_norm, hnorm, exec,
                     ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
        if (lw.attn.split_4_proj) {
            ops::linear(hnorm, lw.attn.q_proj.weight, q, lw.attn.q_proj.policy, ws, exec);
            ops::linear(hnorm, lw.attn.k_proj.weight, k, lw.attn.k_proj.policy, ws, exec);
            ops::linear(hnorm, lw.attn.g_proj.weight, g, lw.attn.g_proj.policy, ws, exec);
            ops::linear(hnorm, lw.attn.v_proj.weight, v, lw.attn.v_proj.policy, ws, exec);
        } else if (lw.attn.single_parent) {
            const std::array<ops::SplitOutputSlice, 4> outs{
                {{q, 0, Hq * D}, {k, 0, Hk * D}, {g, 0, Hq * D}, {v, 0, Hk * D}}};
            ops::linear_split(hnorm, lw.attn.proj0.weight, outs, lw.attn.proj0.policy, ws, exec);
        } else {
            const std::array<ops::SplitOutputSlice, 2> o0{{{q, 0, Hq * D}, {k, 0, Hk * D}}};
            ops::linear_split(hnorm, lw.attn.proj0.weight, o0, lw.attn.proj0.policy, ws, exec);
            const std::array<ops::SplitOutputSlice, 2> o1{{{g, 0, Hq * D}, {v, 0, Hk * D}}};
            ops::linear_split(hnorm, lw.attn.proj1.weight, o1, lw.attn.proj1.policy, ws, exec);
        }
    }

    Tensor q4 = q.view({D, Hq, W, B});
    Tensor k4 = k.view({D, Hk, W, B});
    Tensor v4 = v.view({D, Hk, W, B});
    Tensor g4 = g.view({D, Hq, W, B});
    const ops::RopeSpec rspec{
        .layout            = ops::RopeLayout::SplitHalf,
        .rotary_dim        = static_cast<std::int32_t>(tc.rotary_dim),
        .theta             = tc.rope_theta,
        .mrope_sections    = tc.mrope_section,
        .mrope_interleaved = tc.mrope_interleaved,
    };
    const Tensor& rope_pos = (in.rope_positions.data != nullptr) ? in.rope_positions : in.positions;
    ops::rmsnorm_rope(rope_pos, lw.attn.query_norm, lw.attn.key_norm, tc.rms_norm_eps, rspec,
                      q4, k4, exec, /*unit_offset=*/true);

    Tensor attn_out = ws.alloc_tensor(DType::BF16, {D, Hq, W, B});
    ops::AttentionMathOptions aopts{};
    aopts.hadamard_k = ctx_.main_kv_format.hadamard_k;
    aopts.hadamard_v = ctx_.main_kv_format.hadamard_v;

    if (kv_cp_ == 1U) {
        aopts.output_gate = &g4;
        const ops::AttentionHeadGeometry geom{D, Hq, Hk};
        auto asc = ws.scope();
        ops::causal_paged_attention(q4, k4, v4, in.positions, in.valid_columns, in.table_rows, geom,
                                    in.main_kv, full_ord, ws, attn_out, exec, aopts);
    } else if (dcp_size_ > 1U && comm_.dcp_group != nullptr) {
        auto cp_sc                = ws.scope();
        const std::int32_t Hq_dcp = Hq * static_cast<std::int32_t>(dcp_size_);
        Tensor q_dcp_3d = dcp_all_gather_q(comm_.dcp_group, q, Hq, D, T, dcp_size_, ws, exec);
        Tensor q_dcp_4d = q_dcp_3d.view({D, Hq_dcp, W, B});
        Tensor attn_dcp = ws.alloc_tensor(DType::BF16, {D, Hq_dcp, W, B});
        Tensor lse_dcp  = ws.alloc_tensor(DType::FP32, {Hq_dcp, W, B});
        aopts.lse_out   = &lse_dcp;
        const ops::AttentionHeadGeometry geom{D, Hq_dcp, Hk};
        {
            auto asc = ws.scope();
            ops::causal_paged_attention(q_dcp_4d, k4, v4, in.positions, in.valid_columns,
                                        in.table_rows, geom, in.main_kv, full_ord, ws, attn_dcp,
                                        exec, aopts);
        }
        Tensor g_flat = g4.view({D, Hq, T});
        run_dcp_or_hybrid_packed_merge(attn_dcp, lse_dcp, g_flat, attn_out, D, Hq, T, dcp_size_,
                                       pcp_size_, comm_, ws, exec);
    } else {
        auto cp_sc     = ws.scope();
        Tensor lse_loc = ws.alloc_tensor(DType::FP32, {Hq, W, B});
        aopts.lse_out  = &lse_loc;
        const ops::AttentionHeadGeometry geom{D, Hq, Hk};
        {
            auto asc = ws.scope();
            ops::causal_paged_attention(q4, k4, v4, in.positions, in.valid_columns, in.table_rows,
                                        geom, in.main_kv, full_ord, ws, attn_out, exec, aopts);
        }
        Tensor g_flat = g4.view({D, Hq, T});
        run_pcp_allgather_packed_merge(attn_out.view({D, Hq, T}), lse_loc.view({Hq, T}), g_flat,
                                       attn_out, D, Hq, T, kv_cp_, comm_.kv_cp_group, ws, exec);
    }

    if (sp_active) {
        Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T});
        ops::linear(attn_out.view({Hq * D, T}), lw.attn.output.weight, proj_out,
                    lw.attn.output.policy, ws, exec);
        Tensor proj_loc = ws.alloc_tensor(DType::BF16, {H, residual.ne[1]});
        common::TokenPartition::reduce_scatter_uniform(proj_out, proj_loc, *comm_.sp_group, exec);
        ops::residual_add(proj_loc, residual, exec);
    } else if (tp_size_ == 1U) {
        ops::linear(attn_out.view({Hq * D, T}), lw.attn.output.weight, residual,
                    lw.attn.output.policy, ws, exec, ops::LinearEpilogue{.residual = &residual});
    } else {
        Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T});
        ops::linear(attn_out.view({Hq * D, T}), lw.attn.output.weight, proj_out,
                    lw.attn.output.policy, ws, exec);
        if (comm_.tp_group != nullptr) {
            group_all_reduce_sum(comm_.tp_group, proj_out, exec);
        }
        ops::residual_add(proj_out, residual, exec);
    }
}

void Qwen35TextExecutor::run_layer_ffn(std::size_t local_idx, Tensor& residual, std::int32_t tokens,
                                       std::int32_t slot_tokens, ops::TokenValidity validity,
                                       bool sp_active, bool graph_capture, bool zero_source,
                                       comm::MoeRegime regime, WorkspaceArena& ws,
                                       const ExecutionView& exec) const {
    const auto& tc       = cfg_.text;
    const auto& lw       = w_.layers[local_idx];
    const std::int32_t H = static_cast<std::int32_t>(tc.hidden_size);

    auto scope = ws.scope();
    if (!tc.is_moe) {
        const std::int32_t local_I = static_cast<std::int32_t>(tc.intermediate_size / tp_size_);
        auto run_dense_mlp         = [&](const Tensor& mlp_in, std::int32_t T_in, Tensor& down_dst,
                                 const Tensor* inline_res) {
            auto msc   = ws.scope();
            Tensor mid = ws.alloc_tensor(DType::BF16, {local_I, T_in});
            {
                auto psc     = ws.scope();
                Tensor hnorm = ws.alloc_tensor(DType::BF16, {H, T_in});
                ops::rmsnorm(mlp_in, lw.post_attention_norm, hnorm, exec,
                                     ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
                ops::linear_swiglu(hnorm, lw.dense.gate_up.weight, mid, lw.dense.gate_up.policy, ws,
                                           exec);
            }
            ops::linear(mid, lw.dense.down.weight, down_dst, lw.dense.down.policy, ws, exec,
                                ops::LinearEpilogue{.residual = inline_res});
        };

        if (zero_source) { return; }

        const std::int32_t T_ffn = sp_active ? (residual.ne[1] * static_cast<std::int32_t>(sp_size_)) : tokens;
        Tensor x_in = residual;
        if (sp_active) {
            x_in = ws.alloc_tensor(DType::BF16, {H, T_ffn});
            common::TokenPartition::all_gather_uniform(residual, x_in, *comm_.sp_group, exec);
        }

        if (sp_active) {
            Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T_ffn});
            run_dense_mlp(x_in, T_ffn, proj_out, nullptr);
            Tensor proj_loc = ws.alloc_tensor(DType::BF16, {H, residual.ne[1]});
            common::TokenPartition::reduce_scatter_uniform(proj_out, proj_loc, *comm_.sp_group, exec);
            ops::residual_add(proj_loc, residual, exec);
        } else if (tp_size_ == 1U) {
            run_dense_mlp(x_in, T_ffn, residual, &residual);
        } else {
            Tensor proj_out = ws.alloc_tensor(DType::BF16, {H, T_ffn});
            run_dense_mlp(x_in, T_ffn, proj_out, nullptr);
            if (comm_.tp_group != nullptr) { group_all_reduce_sum(comm_.tp_group, proj_out, exec); }
            ops::residual_add(proj_out, residual, exec);
        }
    } else {
        if (comm_.moe_backend == nullptr) {
            throw std::logic_error("Qwen35TextExecutor: MoE model requires comm::MoeBackend");
        }

        const std::int32_t T_loc = sp_active ? residual.ne[1] : tokens;
        const std::int32_t T_slot_eff =
            std::max<std::int32_t>(1, slot_tokens > 0 ? slot_tokens : T_loc);
        auto* mb = comm_.moe_backend_for_layer(local_idx, regime);
        if (ep_sharing_.partially_replicated && !sp_active) {
            const auto moe_ws         = ws.alloc_bytes(std::max<std::size_t>(256, moe_ws_bytes_));
            const std::uint32_t lanes = ep_sharing_.shared_lanes;
            const std::uint32_t lane  = ep_sharing_.my_shared_lane;
            const std::int32_t slice_slot =
                std::max<std::int32_t>(1, (T_slot_eff + static_cast<std::int32_t>(lanes) - 1) /
                                              static_cast<std::int32_t>(lanes));
            const std::int32_t slice_begin = static_cast<std::int32_t>(lane) * slice_slot;
            const std::int32_t slice_len =
                (!zero_source && T_loc > slice_begin)
                    ? std::min<std::int32_t>(slice_slot, T_loc - slice_begin)
                    : 0;
            const std::size_t col_b = static_cast<std::size_t>(H) * sizeof(std::uint16_t);
            Tensor slice_out = ws.alloc_tensor(DType::BF16, {H, slice_slot});
            Tensor hnorm{};
            if (slice_len > 0) {
                Tensor res_slice(
                    residual.memory_span().subspan(static_cast<std::size_t>(slice_begin) * col_b,
                                                   static_cast<std::size_t>(slice_len) * col_b),
                    DType::BF16, {H, slice_len});
                hnorm = ws.alloc_tensor(DType::BF16, {H, slice_len});
                ops::rmsnorm(res_slice, lw.post_attention_norm, hnorm, exec,
                             ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
                Tensor out_live(slice_out.memory_span().subspan(
                                    0U, static_cast<std::size_t>(slice_len) * col_b),
                                DType::BF16, {H, slice_len});
                comm::MoeDispatchInput din{};
                din.hidden              = hnorm;
                din.routing_weights     = ops::MoeRoutingInputs{lw.moe.control, Tensor{}};
                din.shared_weights      = ops::SharedExpertWeights{lw.moe.shared_gate_up.weight,
                                                                   lw.moe.shared_down.weight};
                din.calibration         = lw.moe.calibration;
                din.epilogue            = ops::MoeEpilogue::Write;
                if (!validity.empty()) {
                    din.exec_options.validity = ops::slice_token_validity(
                        validity, static_cast<std::uint32_t>(slice_begin),
                        static_cast<std::uint32_t>(slice_len), ws, exec);
                }
                din.active_tokens       = static_cast<std::uint32_t>(slice_len);
                din.host_experts        = lw.moe.host_experts;
                din.offload_bank        = lw.moe.offload_bank;
                din.owned_begin         = 0U;
                din.owned_count         = static_cast<std::uint32_t>(slice_len);
                din.slot_tokens         = static_cast<std::uint32_t>(slice_slot);
                din.ep_input_replicated = false;
                din.graph_capture_mode  = graph_capture;
                (void)mb->dispatch_and_compute(din, lw.moe.device_experts, out_live, moe_ws, exec);
            } else {
                hnorm = ws.alloc_tensor(DType::BF16, {H, slice_slot});
                comm::MoeDispatchInput din{};
                din.hidden              = hnorm;
                din.routing_weights     = ops::MoeRoutingInputs{lw.moe.control, Tensor{}};
                din.shared_weights      = ops::SharedExpertWeights{lw.moe.shared_gate_up.weight,
                                                                   lw.moe.shared_down.weight};
                din.calibration         = lw.moe.calibration;
                din.epilogue            = ops::MoeEpilogue::Write;
                din.active_tokens       = 0U;
                din.host_experts        = lw.moe.host_experts;
                din.offload_bank        = lw.moe.offload_bank;
                din.owned_begin         = 0U;
                din.owned_count         = 0U;
                din.slot_tokens         = static_cast<std::uint32_t>(slice_slot);
                din.ep_input_replicated = false;
                din.graph_capture_mode  = graph_capture;
                (void)mb->dispatch_and_compute(din, lw.moe.device_experts, slice_out, moe_ws, exec);
            }
            if (!zero_source && T_loc > 0) {
                // The gather is a copy. Only the contiguous T_loc prefix is consumed.
                Tensor full_out =
                    ws.alloc_tensor(DType::BF16, {H, slice_slot * static_cast<std::int32_t>(lanes)});
                group_all_gather(comm_.tp_group, slice_out, full_out, exec);
                Tensor live_full(full_out.memory_span().subspan(
                                     0U, static_cast<std::size_t>(T_loc) * col_b),
                                 DType::BF16, {H, T_loc});
                ops::residual_add(live_full, residual, exec);
            }
            return;
        }

        MoeTokenLayout(topo_.rank(rank_), comm_)
            .forward(lw.moe, lw.moe.offload_bank, lw.post_attention_norm, tc.rms_norm_eps, *mb,
                     moe_ws_bytes_, residual, zero_source ? 0 : T_loc, T_slot_eff,
                     zero_source ? ops::TokenValidity{} : validity, sp_active,
                     ep_sharing_.fully_replicated, graph_capture, ws, exec);
    }
}

void Qwen35TextExecutor::forward_ragged(const RaggedTextStepInput& in, Tensor& norm_hidden_out,
                                        Tensor* raw_hidden_out, WorkspaceArena& workspace,
                                        const ExecutionView& exec) const {
    const std::int32_t N = in.zero_source ? 0 : in.batch.total_tokens;
    const std::int32_t H = static_cast<std::int32_t>(cfg_.text.hidden_size);
    const std::int32_t T_slot = (in.slot_tokens > 0) ? in.slot_tokens : N;
    if (N <= 0 && !in.zero_source) { return; }

    auto outer = workspace.scope();

    // ZeroSource path (coupled DP2 rank with 0 owned tokens): participate in VTP/EP collectives!
    if (in.zero_source) {
        const std::int32_t pad = std::max(1, T_slot);
        if (w_.owns_embedding && vtp_size_ > 1U && vtp_replicas_ > 1U &&
            comm_.vtp_group != nullptr) {
            auto embedding = workspace.scope();
            Tensor z_ids = workspace.alloc_tensor(DType::I32, {pad});
            Tensor z_emb = workspace.alloc_tensor(DType::BF16, {H, pad});
            zero_device_bytes_kernel_async(z_ids.memory_span(), exec);
            vtp_embed_tokens(z_ids, w_.token_embedding, w_.vocab_shard_begin, z_emb, vtp_size_,
                             true, comm_.vtp_group, workspace, exec);
        }
        Tensor dummy_res = workspace.alloc_tensor(DType::BF16, {H, pad});
        for (std::size_t i = 0; i < w_.layers.size(); ++i) {
            run_layer_ffn(i, dummy_res, 0, pad, ops::TokenValidity{}, false, false, true,
                          in.moe_regime, workspace, exec);
        }
        return;
    }

    const bool pcp_split_active = (pcp_size_ > 1U && tp_size_ == 1U && comm_.pcp_group != nullptr &&
                                   N >= static_cast<std::int32_t>(pcp_size_));
    const bool sp_active = (!pcp_split_active && sp_size_ > 1U && comm_.sp_group != nullptr &&
                            N >= static_cast<std::int32_t>(sp_size_));
    const std::uint32_t part_sz = pcp_split_active ? pcp_size_ : (sp_active ? sp_size_ : 1U);
    const std::uint32_t part_rk = pcp_split_active ? pcp_rank_ : (sp_active ? sp_rank_ : 0U);
    const std::int32_t n_pad    = align_up_i32(N, part_sz);
    const std::int32_t n_loc    = n_pad / static_cast<std::int32_t>(part_sz);

    Tensor residual = (raw_hidden_out != nullptr && raw_hidden_out->data != nullptr)
                          ? *raw_hidden_out
                          : workspace.alloc_tensor(DType::BF16, {H, N});

    // Stage 0: Embedding (+ VTP + optional Vision feature column scatter) or PP recv
    if (w_.owns_embedding) {
        auto embedding          = workspace.scope();
        const bool distinct_vtp = (vtp_replicas_ > 1U);
        if (distinct_vtp && vtp_size_ > 1U && comm_.vtp_group != nullptr && T_slot > N) {
            Tensor pad_ids = workspace.alloc_tensor(DType::I32, {T_slot});
            copy_bytes_async(pad_ids.memory_span().subspan(0, static_cast<std::size_t>(N) * 4U),
                             in.token_ids.const_memory_span().subspan(0, static_cast<std::size_t>(N) * 4U),
                             exec);
            zero_device_bytes_kernel_async(
                pad_ids.memory_span().subspan(static_cast<std::size_t>(N) * 4U,
                                              static_cast<std::size_t>(T_slot - N) * 4U),
                exec);
            Tensor pad_emb = workspace.alloc_tensor(DType::BF16, {H, T_slot});
            vtp_embed_tokens(pad_ids, w_.token_embedding, w_.vocab_shard_begin, pad_emb, vtp_size_,
                             true, comm_.vtp_group, workspace, exec);
            copy_bytes_async(residual.memory_span(),
                             pad_emb.const_memory_span().subspan(0, static_cast<std::size_t>(H) * N * 2U),
                             exec);
        } else {
            vtp_embed_tokens(in.token_ids, w_.token_embedding, w_.vocab_shard_begin, residual,
                             vtp_size_, distinct_vtp, comm_.vtp_group, workspace, exec);
        }
        if (in.vision_features.data != nullptr && in.vision_dst_cols.data != nullptr &&
            in.vision_dst_cols.ne[0] > 0) {
            ops::scatter(in.vision_features, in.vision_dst_cols, residual, exec);
        }
    } else if (comm_.stage_rt != nullptr && !comm_.stage_rt->is_first_stage()) {
        const ExecutionView& p_exec = comm_.pipeline_exec ? *comm_.pipeline_exec : exec;
        std::array<MemorySpan, 4> fields{};
        std::size_t n_fields = 0U;
        fields[n_fields++]   = residual.memory_span();
        if (in.positions.data != nullptr && in.positions.ne[1] == 3) {
            fields[n_fields++] = in.positions.memory_span();
            fields[n_fields++] = in.previous_rope.memory_span();
        }
        if (dflash_relay_.receives_from_prev()) {
            if (in.dflash_relay_buf.data == nullptr) {
                throw std::invalid_argument("Qwen35TextExecutor: missing DFlash relay buffer");
            }
            const std::size_t in_bytes =
                dflash_relay_.incoming_bytes(static_cast<std::size_t>(in.dflash_relay_buf.ne[1]));
            fields[n_fields++] = in.dflash_relay_buf.memory_span().subspan(0U, in_bytes);
        }
        if (n_fields == 1U) {
            comm_.stage_rt->recv_from_prev_stage(in.microbatch_id, residual, p_exec, exec);
        } else {
            comm_.stage_rt->recv_from_prev_stage_multi(
                in.microbatch_id, std::span<const MemorySpan>(fields.data(), n_fields), p_exec,
                exec);
        }
    }

    // For PCP2 or SP2, maintain token-partitioned residual_loc [H, n_loc] across the layer loop!
    Tensor active_res = residual;
    if (pcp_split_active || sp_active) {
        active_res              = workspace.alloc_tensor(DType::BF16, {H, n_loc});
        const std::int32_t beg  = static_cast<std::int32_t>(part_rk) * n_loc;
        const std::int32_t avail = std::max(0, std::min(n_loc, N - beg));
        if (avail > 0) {
            copy_bytes_async(
                active_res.memory_span().subspan(0, static_cast<std::size_t>(H) * avail * 2U),
                residual.const_memory_span().subspan(static_cast<std::size_t>(beg) * H * 2U,
                                                     static_cast<std::size_t>(H) * avail * 2U),
                exec);
        }
        zero_tail_cols(active_res, avail, n_loc, exec);
    }

    Tensor relay_buf = in.dflash_relay_buf;
    for (std::size_t i = 0; i < w_.layers.size(); ++i) {
        const auto& lw = w_.layers[i];
        if (lw.kind == LayerKind::Gdn) {
            run_layer_gdn_ragged(i, local_gdn_ordinals_[i], active_res, in, sp_active,
                                 pcp_split_active, n_pad, workspace, exec);
        } else {
            run_layer_attn_ragged(i, local_full_ordinals_[i], active_res, in, sp_active,
                                  pcp_split_active, n_pad, workspace, exec);
        }
        const std::int32_t ffn_toks = (pcp_split_active || sp_active) ? n_loc : N;
        run_layer_ffn(i, active_res, ffn_toks, T_slot, ops::TokenValidity{}, sp_active, false,
                      false, in.moe_regime, workspace, exec);
        auto* partition =
            pcp_split_active ? comm_.pcp_group : (sp_active ? comm_.sp_group : nullptr);
        finish_layer(i, active_res, residual, in.dflash_captures, relay_buf, in.dflash_relay_window,
                     n_pad, partition, workspace, exec);
    }

    if (comm_.stage_rt != nullptr && !comm_.stage_rt->is_last_stage()) {
        const ExecutionView& p_exec = comm_.pipeline_exec ? *comm_.pipeline_exec : exec;
        std::array<ConstMemorySpan, 4> fields{};
        std::size_t n_fields = 0U;
        fields[n_fields++]   = residual.const_memory_span();
        if (in.positions.data != nullptr && in.positions.ne[1] == 3) {
            fields[n_fields++] = in.positions.const_memory_span();
            fields[n_fields++] = in.previous_rope.const_memory_span();
        }
        if (dflash_relay_.sends_to_next()) {
            if (relay_buf.data == nullptr) {
                throw std::invalid_argument("Qwen35TextExecutor: missing DFlash relay buffer");
            }
            const std::size_t out_bytes =
                dflash_relay_.outgoing_bytes(static_cast<std::size_t>(relay_buf.ne[1]));
            fields[n_fields++] = relay_buf.const_memory_span().subspan(0U, out_bytes);
        }
        if (n_fields == 1U) {
            comm_.stage_rt->send_to_next_stage(in.microbatch_id, residual, exec, p_exec);
        } else {
            comm_.stage_rt->send_to_next_stage_multi(
                in.microbatch_id, std::span<const ConstMemorySpan>(fields.data(), n_fields), exec,
                p_exec);
        }
    }
    if (w_.owns_lm_head) {
        if (dflash_relay_.active && relay_buf.data != nullptr && in.dflash_captures.data != nullptr) {
            Tensor captures_mut = in.dflash_captures;
            common::dflash::materialize_dflash_relay_features(dflash_relay_, relay_buf,
                                                              captures_mut, exec);
        }
        if (in.state.arena_base.data != nullptr && ctx_.continuation_field_idx != UINT32_MAX) {
            ops::scatter_ragged_last_columns(
                residual, in.batch, in.state, ctx_.state_field(ctx_.continuation_field_idx), 0, exec);
        }
        if (norm_hidden_out.data != nullptr) {
            ops::rmsnorm(residual, w_.final_norm, norm_hidden_out, exec,
                         ops::RmsNormOptions{.epsilon = cfg_.text.rms_norm_eps, .unit_offset = true});
        }
    }
}

void Qwen35TextExecutor::forward_batched(const BatchedTextStepInput& in, Tensor& norm_hidden_out,
                                         WorkspaceArena& workspace,
                                         const ExecutionView& exec) const {
    const std::int32_t W = in.zero_source ? 1 : in.token_ids.ne[0];
    const std::int32_t B = in.zero_source ? 0 : in.token_ids.ne[1];
    const std::int32_t T = W * B;
    const std::int32_t H = static_cast<std::int32_t>(cfg_.text.hidden_size);
    const std::int32_t T_slot = (in.slot_tokens > 0) ? in.slot_tokens : T;
    if (T <= 0 && !in.zero_source) { return; }

    auto outer = workspace.scope();

    // ZeroSource path (coupled DP2 rank with 0 owned sequences)
    if (in.zero_source) {
        const std::int32_t pad = std::max(1, T_slot);
        if (w_.owns_embedding && vtp_size_ > 1U && vtp_replicas_ > 1U &&
            comm_.vtp_group != nullptr) {
            auto embedding = workspace.scope();
            Tensor z_ids = workspace.alloc_tensor(DType::I32, {pad});
            Tensor z_emb = workspace.alloc_tensor(DType::BF16, {H, pad});
            zero_device_bytes_kernel_async(z_ids.memory_span(), exec);
            vtp_embed_tokens(z_ids, w_.token_embedding, w_.vocab_shard_begin, z_emb, vtp_size_,
                             true, comm_.vtp_group, workspace, exec);
        }
        Tensor dummy_res = workspace.alloc_tensor(DType::BF16, {H, pad});
        for (std::size_t i = 0; i < w_.layers.size(); ++i) {
            run_layer_ffn(i, dummy_res, 0, pad, ops::TokenValidity{}, false, in.graph_capture_mode,
                          true, in.moe_regime, workspace, exec);
        }
        return;
    }

    const bool sp_active = (sp_size_ > 1U && comm_.sp_group != nullptr &&
                            T >= static_cast<std::int32_t>(sp_size_) &&
                            (T % static_cast<std::int32_t>(sp_size_)) == 0);

    Tensor residual = (in.residual_out.data != nullptr)
                          ? in.residual_out
                          : workspace.alloc_tensor(DType::BF16, {H, T});

    if (w_.owns_embedding) {
        auto embedding          = workspace.scope();
        const bool distinct_vtp = (vtp_replicas_ > 1U);
        if (distinct_vtp && vtp_size_ > 1U && comm_.vtp_group != nullptr && T_slot > T) {
            Tensor pad_ids = workspace.alloc_tensor(DType::I32, {T_slot});
            copy_bytes_async(pad_ids.memory_span().subspan(0, static_cast<std::size_t>(T) * 4U),
                             in.token_ids.const_memory_span().subspan(0, static_cast<std::size_t>(T) * 4U),
                             exec);
            zero_device_bytes_kernel_async(
                pad_ids.memory_span().subspan(static_cast<std::size_t>(T) * 4U,
                                              static_cast<std::size_t>(T_slot - T) * 4U),
                exec);
            Tensor pad_emb = workspace.alloc_tensor(DType::BF16, {H, T_slot});
            vtp_embed_tokens(pad_ids, w_.token_embedding, w_.vocab_shard_begin, pad_emb, vtp_size_,
                             true, comm_.vtp_group, workspace, exec);
            copy_bytes_async(residual.memory_span(),
                             pad_emb.const_memory_span().subspan(0, static_cast<std::size_t>(H) * T * 2U),
                             exec);
        } else {
            vtp_embed_tokens(in.token_ids.view({T}), w_.token_embedding, w_.vocab_shard_begin,
                             residual, vtp_size_, distinct_vtp, comm_.vtp_group, workspace, exec);
        }
    } else if (in.external_pp_io && in.external_hidden_in.data != nullptr) {
        copy_bytes_async(residual.memory_span(),
                         in.external_hidden_in.const_memory_span().subspan(0, residual.bytes()),
                         exec);
    } else if (!in.external_pp_io && comm_.stage_rt != nullptr && !comm_.stage_rt->is_first_stage()) {
        const ExecutionView& p_exec = comm_.pipeline_exec ? *comm_.pipeline_exec : exec;
        if (dflash_relay_.receives_from_prev()) {
            if (in.dflash_relay_buf.data == nullptr) {
                throw std::invalid_argument("Qwen35TextExecutor: missing DFlash relay buffer");
            }
            const std::array<MemorySpan, 2> fields{
                residual.memory_span(),
                in.dflash_relay_buf.memory_span().subspan(
                    0U, dflash_relay_.incoming_bytes(static_cast<std::size_t>(T))),
            };
            comm_.stage_rt->recv_from_prev_stage_multi(in.microbatch_id, fields, p_exec, exec);
        } else {
            comm_.stage_rt->recv_from_prev_stage(in.microbatch_id, residual, p_exec, exec);
        }
    }

    Tensor active_res = residual;
    if (sp_active) {
        const std::int32_t t_loc = T / static_cast<std::int32_t>(sp_size_);
        active_res               = workspace.alloc_tensor(DType::BF16, {H, t_loc});
        copy_bytes_async(active_res.memory_span(),
                         residual.const_memory_span().subspan(
                             static_cast<std::size_t>(sp_rank_) * static_cast<std::size_t>(t_loc) * H * 2U,
                             static_cast<std::size_t>(t_loc) * H * 2U),
                         exec);
    }

    Tensor relay_buf = in.dflash_relay_buf;
    for (std::size_t i = 0; i < w_.layers.size(); ++i) {
        const auto& lw = w_.layers[i];
        if (lw.kind == LayerKind::Gdn) {
            run_layer_gdn_batched(i, local_gdn_ordinals_[i], active_res, W, B, in, sp_active,
                                  workspace, exec);
        } else {
            run_layer_attn_batched(i, local_full_ordinals_[i], active_res, W, B, in, sp_active,
                                   workspace, exec);
        }
        run_layer_ffn(i, active_res, sp_active ? active_res.ne[1] : T, T_slot,
                      ops::TokenValidity{in.valid_columns, W}, sp_active, in.graph_capture_mode,
                      false, in.moe_regime, workspace, exec);
        finish_layer(i, active_res, residual, in.dflash_captures, relay_buf, nullptr, T,
                     sp_active ? comm_.sp_group : nullptr, workspace, exec);
    }

    if (in.external_pp_io && in.external_hidden_out.data != nullptr) {
        copy_bytes_async(in.external_hidden_out.memory_span().subspan(0, residual.bytes()),
                         residual.const_memory_span(), exec);
    } else if (!in.external_pp_io && comm_.stage_rt != nullptr && !comm_.stage_rt->is_last_stage()) {
        const ExecutionView& p_exec = comm_.pipeline_exec ? *comm_.pipeline_exec : exec;
        if (dflash_relay_.sends_to_next()) {
            if (relay_buf.data == nullptr) {
                throw std::invalid_argument("Qwen35TextExecutor: missing DFlash relay buffer");
            }
            const std::array<ConstMemorySpan, 2> fields{
                residual.const_memory_span(),
                relay_buf.const_memory_span().subspan(
                    0U, dflash_relay_.outgoing_bytes(static_cast<std::size_t>(T))),
            };
            comm_.stage_rt->send_to_next_stage_multi(in.microbatch_id, fields, exec, p_exec);
        } else {
            comm_.stage_rt->send_to_next_stage(in.microbatch_id, residual, exec, p_exec);
        }
    }
    if (w_.owns_lm_head) {
        if (dflash_relay_.active && relay_buf.data != nullptr && in.dflash_captures.data != nullptr) {
            Tensor captures_mut = in.dflash_captures;
            common::dflash::materialize_dflash_relay_features(dflash_relay_, relay_buf,
                                                              captures_mut, exec);
        }
        ops::rmsnorm(residual, w_.final_norm, norm_hidden_out, exec,
                     ops::RmsNormOptions{.epsilon = cfg_.text.rms_norm_eps, .unit_offset = true});
    }
}

void Qwen35TextExecutor::forward_batched_offload_segmented(
    const BatchedTextStepInput& in, Tensor& norm_hidden_out,
    common::DecodeGraphSuite& graph_suite, const common::DecodeGraphKey& base_key,
    std::unordered_map<common::DecodeGraphKey, comm::MoeBackend::OffloadStageState,
                       common::DecodeGraphKeyHash>& offload_stages,
    WorkspaceArena& workspace, const ExecutionView& exec) const {
    if (!cfg_.text.is_moe || ep_size_ > 1U || sp_size_ > 1U || in.zero_source) {
        BatchedTextStepInput eager_in = in;
        eager_in.graph_capture_mode   = false;
        forward_batched(eager_in, norm_hidden_out, workspace, exec);
        return;
    }
    const std::int32_t W = in.token_ids.ne[0];
    const std::int32_t B = in.token_ids.ne[1];
    const std::int32_t T = W * B;
    const std::int32_t H = static_cast<std::int32_t>(cfg_.text.hidden_size);
    if (T <= 0) { return; }

    auto outer      = workspace.scope();
    Tensor residual = (in.residual_out.data != nullptr)
                          ? in.residual_out
                          : workspace.alloc_tensor(DType::BF16, {H, T});
    if (w_.owns_embedding) {
        vtp_embed_tokens(in.token_ids.view({T}), w_.token_embedding, w_.vocab_shard_begin,
                         residual, vtp_size_, (vtp_replicas_ > 1U), comm_.vtp_group, workspace,
                         exec);
    } else if (in.external_pp_io && in.external_hidden_in.data != nullptr) {
        copy_bytes_async(residual.memory_span(),
                         in.external_hidden_in.const_memory_span().subspan(0, residual.bytes()),
                         exec);
    } else if (!in.external_pp_io && comm_.stage_rt != nullptr && !comm_.stage_rt->is_first_stage()) {
        const ExecutionView& p_exec = comm_.pipeline_exec ? *comm_.pipeline_exec : exec;
        if (dflash_relay_.receives_from_prev()) {
            if (in.dflash_relay_buf.data == nullptr) {
                throw std::invalid_argument("Qwen35TextExecutor: missing DFlash relay buffer");
            }
            const std::array<MemorySpan, 2> fields{
                residual.memory_span(),
                in.dflash_relay_buf.memory_span().subspan(
                    0U, dflash_relay_.incoming_bytes(static_cast<std::size_t>(T))),
            };
            comm_.stage_rt->recv_from_prev_stage_multi(in.microbatch_id, fields, p_exec, exec);
        } else {
            comm_.stage_rt->recv_from_prev_stage(in.microbatch_id, residual, p_exec, exec);
        }
    }

    const auto& tc   = cfg_.text;
    Tensor relay_buf = in.dflash_relay_buf;
    for (std::size_t i = 0; i < w_.layers.size(); ++i) {
        const auto& lw = w_.layers[i];
        auto* mb       = comm_.moe_backend_for_layer(i, in.moe_regime);
        auto lsc       = workspace.scope();
        // Fixed deterministic workspace offsets before capture so graph replay matches Phase 2!
        Tensor hnorm            = workspace.alloc_tensor(DType::BF16, {H, T});
        const MemorySpan moe_ws = workspace.alloc_bytes(std::max<std::size_t>(256, moe_ws_bytes_));

        comm::MoeDispatchInput din{};
        din.hidden          = hnorm;
        din.routing_weights = ops::MoeRoutingInputs{lw.moe.control, Tensor{}};
        din.shared_weights =
            ops::SharedExpertWeights{lw.moe.shared_gate_up.weight, lw.moe.shared_down.weight};
        din.calibration = lw.moe.calibration;
        din.epilogue    = ops::MoeEpilogue::AddResidual;
        if (in.valid_columns.data != nullptr) {
            din.exec_options.validity.valid_columns  = in.valid_columns;
            din.exec_options.validity.stride_per_row = W;
        }
        din.active_tokens       = static_cast<std::uint32_t>(T);
        din.host_experts        = lw.moe.host_experts;
        din.offload_bank        = lw.moe.offload_bank;
        din.owned_begin         = 0U;
        din.owned_count         = UINT32_MAX;
        din.ep_input_replicated = false;
        din.graph_capture_mode  = false;

        common::DecodeGraphKey lkey = base_key;
        lkey.segment_index          = static_cast<std::int32_t>(i);
        comm::MoeBackend::OffloadStageState stage{};
        bool replayed = true;
        const bool captured = graph_suite.run_phase(lkey, exec, [&]() {
            replayed = false;
            if (lw.kind == LayerKind::Gdn) {
                run_layer_gdn_batched(i, local_gdn_ordinals_[i], residual, W, B, in, false,
                                      workspace, exec);
            } else {
                run_layer_attn_batched(i, local_full_ordinals_[i], residual, W, B, in, false,
                                       workspace, exec);
            }
            ops::rmsnorm(residual, lw.post_attention_norm, hnorm, exec,
                         ops::RmsNormOptions{.epsilon = tc.rms_norm_eps, .unit_offset = true});
            stage = mb->enqueue_route_and_stage(din, moe_ws, exec);
        });
        if (captured) {
            offload_stages[lkey] = stage;
        } else if (replayed) {
            stage = offload_stages.at(lkey);
        }
        (void)mb->execute_routed_after_sync(din, stage, residual, moe_ws, exec);
        maybe_capture_dflash(lw.global_layer_idx, residual, in.dflash_captures, relay_buf, nullptr,
                             T, exec);
    }

    if (in.external_pp_io && in.external_hidden_out.data != nullptr) {
        copy_bytes_async(in.external_hidden_out.memory_span().subspan(0, residual.bytes()),
                         residual.const_memory_span(), exec);
    } else if (!in.external_pp_io && comm_.stage_rt != nullptr && !comm_.stage_rt->is_last_stage()) {
        const ExecutionView& p_exec = comm_.pipeline_exec ? *comm_.pipeline_exec : exec;
        if (dflash_relay_.sends_to_next()) {
            if (relay_buf.data == nullptr) {
                throw std::invalid_argument("Qwen35TextExecutor: missing DFlash relay buffer");
            }
            const std::array<ConstMemorySpan, 2> fields{
                residual.const_memory_span(),
                relay_buf.const_memory_span().subspan(
                    0U, dflash_relay_.outgoing_bytes(static_cast<std::size_t>(T))),
            };
            comm_.stage_rt->send_to_next_stage_multi(in.microbatch_id, fields, exec, p_exec);
        } else {
            comm_.stage_rt->send_to_next_stage(in.microbatch_id, residual, exec, p_exec);
        }
    }
    if (w_.owns_lm_head) {
        if (dflash_relay_.active && relay_buf.data != nullptr && in.dflash_captures.data != nullptr) {
            Tensor captures_mut = in.dflash_captures;
            common::dflash::materialize_dflash_relay_features(dflash_relay_, relay_buf,
                                                              captures_mut, exec);
        }
        ops::rmsnorm(residual, w_.final_norm, norm_hidden_out, exec,
                     ops::RmsNormOptions{.epsilon = cfg_.text.rms_norm_eps, .unit_offset = true});
    }
}

void Qwen35TextExecutor::fold_speculative_state(const ops::LinearReplayRecordView& records,
                                                const ops::StateImageBatchView& state,
                                                const Tensor& commit_columns,
                                                const ExecutionView& exec) const {
    if (ctx_.local_gdn_layers == 0U) { return; }
    const ops::LinearStateAllLayersView all_st{
        state,
        ctx_.state_field(ctx_.gdn_conv_field_idx),
        ctx_.state_field(ctx_.gdn_recurrent_field_idx),
    };
    ops::gated_delta_net_replay_fold(records, all_st, commit_columns, exec);
}

void Qwen35TextExecutor::fold_speculative_state_rows(
    const ops::LinearReplayRecordView& records, MemorySpan arena_base,
    std::span<const ops::LinearReplayFoldRow> rows, const ExecutionView& exec,
    std::int32_t record_row_begin) const {
    if (ctx_.local_gdn_layers == 0U || rows.empty()) { return; }
    ops::StateImageBatchView st_view{};
    st_view.arena_base  = arena_base;
    st_view.image_bytes = ctx_.compiled.device_state_bytes;
    st_view.num_seqs    = static_cast<std::int32_t>(rows.size());
    const ops::LinearStateAllLayersView all_st{
        st_view,
        ctx_.state_field(ctx_.gdn_conv_field_idx),
        ctx_.state_field(ctx_.gdn_recurrent_field_idx),
    };
    ops::gated_delta_net_replay_fold(records, all_st, rows, exec, record_row_begin);
}

} // namespace ninfer::models::qwen3_5
