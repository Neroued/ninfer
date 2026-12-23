#include "glm5next/execution/mla.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/normalization.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninfer::models::glm5next {
namespace {

inline constexpr float kIndexLayerNormEps             = 1.0e-6F;
inline constexpr std::size_t kPackedCpTokensMaxOBytes = 64U * 1024U;

constexpr std::int32_t align_up_i32(std::int32_t n, std::uint32_t a) noexcept {
    const auto m = static_cast<std::int32_t>(a);
    return (m <= 1) ? n : (((n + m - 1) / m) * m);
}

void zero_tail_cols(Tensor& mat, std::int32_t valid_cols, std::int32_t total_cols,
                    const ExecutionView& exec) {
    if (valid_cols >= total_cols) { return; }
    const std::size_t col_bytes = static_cast<std::size_t>(mat.ne[0]) * dtype_size(mat.dtype);
    const std::size_t off       = static_cast<std::size_t>(valid_cols) * col_bytes;
    const std::size_t len       = static_cast<std::size_t>(total_cols - valid_cols) * col_bytes;
    zero_device_bytes_kernel_async(mat.memory_span().subspan(off, len), exec);
}

Tensor prefix_cols_2d(Tensor& mat, std::int32_t rows, std::int32_t valid_cols) {
    const std::size_t bytes =
        static_cast<std::size_t>(rows) * static_cast<std::size_t>(valid_cols) *
        dtype_size(mat.dtype);
    return Tensor(mat.memory_span().subspan(0, bytes), mat.dtype, {rows, valid_cols});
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

// Gather Q heads across dcp_group: [Hq_local * Dq, T] -> [Dq, Hq_local * dcp, T].
Tensor dcp_all_gather_q(comm::CollectiveGroup* dcp_group, const Tensor& q_loc,
                        std::int32_t hq_local, std::int32_t dq, std::int32_t tokens,
                        std::uint32_t dcp_size, WorkspaceArena& ws, const ExecutionView& exec) {
    const auto dcp    = static_cast<std::int32_t>(dcp_size);
    const auto hq_dcp = hq_local * dcp;
    Tensor q_ag       = ws.alloc_tensor(DType::BF16, {hq_local * dq, tokens, dcp});
    group_all_gather(dcp_group, q_loc, q_ag, exec);
    if (tokens == 1) { return q_ag.view({dq, hq_dcp, 1}); }
    Tensor q_out_flat = ws.alloc_tensor(DType::BF16, {hq_dcp * dq, tokens});
    ops::concat_outer_to_inner(q_ag, q_out_flat, exec);
    return q_out_flat.view({dq, hq_dcp, tokens});
}

void run_pcp_allgather_merge(const Tensor& attn_3d, const Tensor& lse_2d, Tensor& out_3d,
                             std::int32_t dv, std::int32_t hq_local, std::int32_t tokens,
                             std::uint32_t pcp_size, comm::CollectiveGroup* group,
                             WorkspaceArena& ws, const ExecutionView& exec) {
    if (group == nullptr) {
        throw std::logic_error("glm5next mla: PCP AllGather merge requires pcp_group/kv_cp_group");
    }
    auto csc            = ws.scope();
    const auto cp       = static_cast<std::int32_t>(pcp_size);
    const auto layout_1 = ops::plan_attention_cp_packed_layout(dv, hq_local, tokens, 1);
    if (layout_1.o_bytes_per_peer <= kPackedCpTokensMaxOBytes) {
        Tensor packed_send = alloc_packed_cp_buffer(ws, layout_1, 1);
        Tensor packed_recv = alloc_packed_cp_buffer(ws, layout_1, cp);
        ops::attention_cp_pack_o_lse(attn_3d, lse_2d, ops::AttentionCpSplitAxis::Tokens, 1,
                                     packed_send, exec);
        group_all_gather(group, packed_send, packed_recv, exec);
        ops::attention_lse_merge_packed(packed_recv, cp, out_3d, exec);
    } else {
        Tensor g_outs = ws.alloc_tensor(DType::BF16, {dv, hq_local, tokens, cp});
        Tensor g_lses = ws.alloc_tensor(DType::FP32, {hq_local, tokens, cp});
        group_all_gather(group, attn_3d, g_outs, exec);
        group_all_gather(group, lse_2d, g_lses, exec);
        ops::attention_lse_merge(g_outs, g_lses, out_3d, exec);
    }
}

void run_pcp_alltoall_merge(const Tensor& attn_pad_3d, const Tensor& lse_pad_2d, Tensor& out_loc_3d,
                            std::int32_t dv, std::int32_t hq_local, std::int32_t n_loc,
                            std::uint32_t pcp_size, comm::CollectiveGroup* pcp_group,
                            WorkspaceArena& ws, const ExecutionView& exec) {
    if (pcp_group == nullptr) {
        throw std::logic_error("glm5next mla: PCP AllToAll merge requires pcp_group");
    }
    auto csc          = ws.scope();
    const auto cp     = static_cast<std::int32_t>(pcp_size);
    const auto layout = ops::plan_attention_cp_packed_layout(dv, hq_local, n_loc, cp);
    if (layout.o_bytes_per_peer <= kPackedCpTokensMaxOBytes) {
        Tensor packed_send = alloc_packed_cp_buffer(ws, layout, cp);
        Tensor packed_recv = alloc_packed_cp_buffer(ws, layout, cp);
        ops::attention_cp_pack_o_lse(attn_pad_3d, lse_pad_2d, ops::AttentionCpSplitAxis::Tokens, cp,
                                     packed_send, exec);
        group_all_to_all(pcp_group, packed_send, packed_recv, layout.peer_stride_bytes, exec);
        ops::attention_lse_merge_packed(packed_recv, cp, out_loc_3d, exec);
    } else {
        Tensor recv_outs = ws.alloc_tensor(DType::BF16, {dv, hq_local, n_loc, cp});
        Tensor recv_lses = ws.alloc_tensor(DType::FP32, {hq_local, n_loc, cp});
        group_all_to_all(pcp_group, attn_pad_3d, recv_outs,
                         static_cast<std::size_t>(dv) * static_cast<std::size_t>(hq_local) *
                             static_cast<std::size_t>(n_loc),
                         exec);
        group_all_to_all(pcp_group, lse_pad_2d, recv_lses,
                         static_cast<std::size_t>(hq_local) * static_cast<std::size_t>(n_loc),
                         exec);
        ops::attention_lse_merge(recv_outs, recv_lses, out_loc_3d, exec);
    }
}

void run_dcp_stage_merge(const Tensor& attn_dcp_3d, const Tensor& lse_dcp_2d, Tensor& out_3d,
                         Tensor* lse_out_2d, std::int32_t dv, std::int32_t hq_local,
                         std::int32_t tokens, std::uint32_t dcp_size,
                         comm::CollectiveGroup* dcp_group, WorkspaceArena& ws,
                         const ExecutionView& exec) {
    if (dcp_group == nullptr) {
        throw std::logic_error("glm5next mla: DCP attention merge requires dcp_group");
    }
    auto csc            = ws.scope();
    const auto dcp      = static_cast<std::int32_t>(dcp_size);
    const auto layout_d = ops::plan_attention_cp_packed_layout(dv, hq_local, tokens, dcp);
    Tensor packed_send  = alloc_packed_cp_buffer(ws, layout_d, dcp);
    Tensor packed_recv  = alloc_packed_cp_buffer(ws, layout_d, dcp);
    ops::attention_cp_pack_o_lse(attn_dcp_3d, lse_dcp_2d, ops::AttentionCpSplitAxis::Heads, dcp,
                                 packed_send, exec);
    group_all_to_all(dcp_group, packed_send, packed_recv, layout_d.peer_stride_bytes, exec);
    ops::attention_lse_merge_packed(packed_recv, dcp, out_3d, exec, nullptr, lse_out_2d);
}

struct PrepareBuffers {
    Tensor latent{};
    Tensor index_key{};
    Tensor pool_gate{};
    Tensor query{};
    Tensor index_weight{};

    Tensor& slot(MlaPrepareSlot s) {
        switch (s) {
        case MlaPrepareSlot::Latent: return latent;
        case MlaPrepareSlot::IndexKey: return index_key;
        case MlaPrepareSlot::PoolGate: return pool_gate;
        case MlaPrepareSlot::QueryA: return query;
        case MlaPrepareSlot::IndexWeight: return index_weight;
        }
        throw std::invalid_argument("glm5next mla: unknown MlaPrepareSlot");
    }
};

template <class Arena>
PrepareBuffers alloc_prepare_buffers(Arena& arena, const MlaConfig& m, std::int32_t cols,
                                     MlaPrepareMode mode) {
    PrepareBuffers b{};
    b.latent    = arena.alloc_tensor(DType::BF16, {static_cast<std::int32_t>(m.latent_dim), cols});
    b.index_key = arena.alloc_tensor(DType::BF16, {static_cast<std::int32_t>(m.index_dim), cols});
    b.pool_gate = arena.alloc_tensor(DType::BF16, {static_cast<std::int32_t>(m.index_dim), cols});
    if (mode != MlaPrepareMode::History) {
        b.query =
            arena.alloc_tensor(DType::BF16, {static_cast<std::int32_t>(m.query_lowrank), cols});
    }
    if (mode == MlaPrepareMode::Full) {
        b.index_weight =
            arena.alloc_tensor(DType::BF16, {static_cast<std::int32_t>(m.index_heads), cols});
    }
    return b;
}

void run_prepare_projs(const MlaPrepareWeights& prep, const Tensor& input, PrepareBuffers& dsts,
                       WorkspaceArena& ws, const ExecutionView& exec,
                       const ops::ActivationPacket* input_packet = nullptr) {
    const std::int32_t cols = input_packet ? input_packet->tokens : input.ne[1];
    for (const auto& sub : prep.projs) {
        if (sub.slices.empty()) { continue; }
        auto sc = ws.scope();
        const bool use_packet = input_packet && sub.proj.policy != ops::ActivationPolicy::A16Only;
        if (sub.slices.size() == 1U) {
            const auto& s = sub.slices[0];
            Tensor dst    = s.used ? dsts.slot(s.slot)
                                   : ws.alloc_tensor(DType::BF16,
                                                     {static_cast<std::int32_t>(s.rows), cols});
            if (use_packet) {
                ops::linear(*input_packet, sub.proj.weight, dst, sub.proj.policy, ws, exec);
            } else {
                ops::linear(input, sub.proj.weight, dst, sub.proj.policy, ws, exec);
            }
        } else {
            std::array<ops::SplitOutputSlice, kMlaPrepareSlotCount> slices{};
            std::size_t n = 0;
            for (const auto& s : sub.slices) {
                Tensor dst = s.used ? dsts.slot(s.slot)
                                    : ws.alloc_tensor(DType::BF16,
                                                      {static_cast<std::int32_t>(s.rows), cols});
                slices[n++] = ops::SplitOutputSlice{dst, 0, 0};
            }
            if (use_packet) {
                ops::linear_split(*input_packet, sub.proj.weight, {slices.data(), n},
                                  sub.proj.policy, ws, exec);
            } else {
                ops::linear_split(input, sub.proj.weight, {slices.data(), n}, sub.proj.policy, ws,
                                  exec);
            }
        }
    }
}

void size_prepare_projs(SizingArena& a, const MlaPrepareWeights& prep, std::int32_t cols) {
    for (const auto& sub : prep.projs) {
        if (sub.slices.empty()) { continue; }
        auto sc       = a.scope();
        const auto& w = sub.proj.weight;
        if (sub.slices.size() == 1U) {
            if (!sub.slices[0].used) {
                (void)a.alloc_tensor(DType::BF16,
                                     {static_cast<std::int32_t>(sub.slices[0].rows), cols});
            }
            (void)a.alloc_bytes(ops::linear_workspace_capacity_bytes(
                w.qtype, w.layout, w.n, w.k, sub.proj.policy, 1, cols));
        } else {
            std::array<std::int32_t, kMlaPrepareSlotCount> widths{};
            std::size_t n = 0;
            for (const auto& s : sub.slices) {
                const auto r = static_cast<std::int32_t>(s.rows);
                if (!s.used) { (void)a.alloc_tensor(DType::BF16, {r, cols}); }
                widths[n++] = r;
            }
            (void)a.alloc_bytes(ops::linear_split_workspace_capacity_bytes(
                w.qtype, w.layout, {widths.data(), n}, w.k, sub.proj.policy, 1, cols));
        }
    }
}

void run_query_index_projs(const MlaLayerWeights& w, const Tensor& query_lowrank_2d,
                           bool reuse_selection, Tensor& q_loc, Tensor& iq_loc, WorkspaceArena& ws,
                           const ExecutionView& exec) {
    auto sc = ws.scope();
    if (reuse_selection) {
        ops::linear(query_lowrank_2d, w.query_b.weight, q_loc, w.query_b.policy, ws, exec);
        return;
    }
    if (w.query_index_fused) {
        const std::array<ops::SplitOutputSlice, 2> outs =
            w.query_before_index
                ? std::array<ops::SplitOutputSlice, 2>{{{q_loc, 0, 0}, {iq_loc, 0, 0}}}
                : std::array<ops::SplitOutputSlice, 2>{{{iq_loc, 0, 0}, {q_loc, 0, 0}}};
        ops::linear_split(query_lowrank_2d, w.query_index.weight, outs, w.query_index.policy, ws,
                          exec);
    } else {
        ops::linear(query_lowrank_2d, w.query_b.weight, q_loc, w.query_b.policy, ws, exec);
        ops::linear(query_lowrank_2d, w.index_query.weight, iq_loc, w.index_query.policy, ws, exec);
    }
}

void size_query_index_projs(SizingArena& a, const MlaLayerWeights& w, std::int32_t cols) {
    auto sc = a.scope();
    std::size_t peak = ops::linear_workspace_capacity_bytes(
        w.query_b.weight.qtype, w.query_b.weight.layout, w.query_b.weight.n, w.query_b.weight.k,
        w.query_b.policy, 1, cols);
    if (w.query_index_fused) {
        const std::array<std::int32_t, 2> widths =
            w.query_before_index
                ? std::array<std::int32_t, 2>{w.query_b.weight.n, w.index_query.weight.n}
                : std::array<std::int32_t, 2>{w.index_query.weight.n, w.query_b.weight.n};
        peak = std::max(
            peak, ops::linear_split_workspace_capacity_bytes(
                      w.query_index.weight.qtype, w.query_index.weight.layout, widths,
                      w.query_index.weight.k, w.query_index.policy, 1, cols));
    } else {
        peak = std::max(
            peak, ops::linear_workspace_capacity_bytes(
                      w.index_query.weight.qtype, w.index_query.weight.layout,
                      w.index_query.weight.n, w.index_query.weight.k, w.index_query.policy, 1,
                      cols));
    }
    (void)a.alloc_bytes(peak);
}

void run_indexer_selection(const TextConfig& cfg, const ops::KpoolMlaKvFormat& kv_format,
                           const model::RankIdentity& rank, const ParallelCommBindings& comm,
                           const Tensor& iq_view, const Tensor& head_coeff_view,
                           const TextBatch& step, const MlaCache& cache,
                           ops::SparseBlockSelection& sel, WorkspaceArena& ws,
                           const ExecutionView& exec) {
    const auto idx_geom      = mla_indexer_geometry(cfg, kv_format);
    const std::uint32_t kvcp = std::max<std::uint32_t>(1U, rank.kv_cp.size);
    const auto top_k         = static_cast<std::int32_t>(cfg.mla.pool_budget);

    if (kvcp == 1U) {
        auto isc = ws.scope();
        if (step.ragged != nullptr) {
            ops::sparse_block_indexer(iq_view, head_coeff_view, cache.index, cache.layer_idx,
                                      *step.ragged, idx_geom, ws, sel, exec);
        } else {
            ops::sparse_block_indexer(iq_view, head_coeff_view, cache.index, cache.layer_idx,
                                      step.positions, step.valid_columns, step.table_rows, idx_geom,
                                      ws, sel, exec);
        }
        return;
    }

    if (comm.kv_cp_group == nullptr) {
        throw std::logic_error("glm5next mla: kv_cp > 1 requires kv_cp_group for sparse indexer");
    }
    auto isc = ws.scope();
    Tensor local_keys =
        step.ragged != nullptr
            ? ws.alloc_tensor(DType::U64, {top_k, step.ragged->total_tokens})
            : ws.alloc_tensor(DType::U64, {top_k, step.width, step.batch});
    ops::SparseBlockSelection idx_out{};
    idx_out.selection_end = sel.selection_end;
    idx_out.block_keys    = local_keys;
    {
        auto ksc = ws.scope();
        if (step.ragged != nullptr) {
            ops::sparse_block_indexer(iq_view, head_coeff_view, cache.index, cache.layer_idx,
                                      *step.ragged, idx_geom, ws, idx_out, exec);
        } else {
            ops::sparse_block_indexer(iq_view, head_coeff_view, cache.index, cache.layer_idx,
                                      step.positions, step.valid_columns, step.table_rows, idx_geom,
                                      ws, idx_out, exec);
        }
    }
    const std::int32_t total_q = step.tokens();
    Tensor gathered_keys       = ws.alloc_tensor(
        DType::U64, {top_k, total_q, static_cast<std::int32_t>(kvcp)});
    group_all_gather(comm.kv_cp_group, local_keys, gathered_keys, exec);
    const std::uint32_t blocks_per_page =
        cache.index.block_tokens / static_cast<std::uint32_t>(cfg.mla.pool_size);
    ops::sparse_block_topk_merge(gathered_keys, blocks_per_page, rank.kv_cp.rank, kvcp, sel, exec);
}

void size_cp_merge_allgather(SizingArena& a, std::int32_t dv, std::int32_t hq_local,
                             std::int32_t tokens, std::uint32_t pcp_size) {
    auto sc             = a.scope();
    const auto cp       = static_cast<std::int32_t>(pcp_size);
    const auto layout_1 = ops::plan_attention_cp_packed_layout(dv, hq_local, tokens, 1);
    {
        auto psc = a.scope();
        (void)alloc_packed_cp_buffer(a, layout_1, 1);
        (void)alloc_packed_cp_buffer(a, layout_1, cp);
    }
    {
        auto zsc = a.scope();
        (void)a.alloc_tensor(DType::BF16, {dv, hq_local, tokens, cp});
        (void)a.alloc_tensor(DType::FP32, {hq_local, tokens, cp});
    }
}

void size_cp_merge_alltoall(SizingArena& a, std::int32_t dv, std::int32_t hq_local,
                            std::int32_t n_loc, std::uint32_t pcp_size) {
    auto sc           = a.scope();
    const auto cp     = static_cast<std::int32_t>(pcp_size);
    const auto layout = ops::plan_attention_cp_packed_layout(dv, hq_local, n_loc, cp);
    {
        auto psc = a.scope();
        (void)alloc_packed_cp_buffer(a, layout, cp);
        (void)alloc_packed_cp_buffer(a, layout, cp);
    }
    {
        auto zsc = a.scope();
        (void)a.alloc_tensor(DType::BF16, {dv, hq_local, n_loc, cp});
        (void)a.alloc_tensor(DType::FP32, {hq_local, n_loc, cp});
    }
}

void size_dcp_stage(SizingArena& a, std::int32_t dv, std::int32_t hq_local, std::int32_t tokens,
                    std::uint32_t dcp_size) {
    auto sc             = a.scope();
    const auto dcp      = static_cast<std::int32_t>(dcp_size);
    const auto layout_d = ops::plan_attention_cp_packed_layout(dv, hq_local, tokens, dcp);
    (void)alloc_packed_cp_buffer(a, layout_d, dcp);
    (void)alloc_packed_cp_buffer(a, layout_d, dcp);
}

std::size_t sparse_and_indexer_peak(ops::KpoolMlaGeometry geom,
                                    ops::SparseBlockIndexerGeometry idx_geom,
                                    const ops::KpoolMlaKvFormat& kv_format,
                                    const ops::KpoolMlaFactors& factors, std::int32_t max_tokens,
                                    std::int32_t max_batch) {
    std::size_t peak = std::max(
        ops::sparse_block_indexer_ragged_workspace_capacity_bytes(idx_geom, 1, max_tokens, 1,
                                                                  max_batch),
        ops::kpool_sparse_mla_ragged_workspace_capacity_bytes(
            geom, kv_format, factors.key_up.qtype, factors.value_up.qtype, 1, max_tokens, 1,
            max_batch));
    const std::int32_t limit_b = std::min(max_batch, max_tokens);
    for (std::int32_t b = 1; b <= limit_b; ++b) {
        const std::int32_t max_t = std::max(1, max_tokens / b);
        peak = std::max({
            peak,
            ops::sparse_block_indexer_workspace_capacity_bytes(idx_geom, b, 1, max_t),
            ops::kpool_sparse_mla_workspace_capacity_bytes(
                geom, kv_format, factors.key_up.qtype, factors.value_up.qtype, b, 1, max_t),
        });
    }
    return peak;
}

void run_mla_pcp_split(const TextConfig& cfg, const MlaLayerWeights& w,
                       const ops::KpoolMlaKvFormat& kv_format, const model::RankIdentity& rank,
                       const ParallelCommBindings& comm, const Tensor& input, const TextBatch& step,
                       const MlaCache& cache, ops::KpoolRawRecordWriteView records,
                       MlaSelectionReuse reuse_sel, Tensor output, WorkspaceArena& ws,
                       const ExecutionView& exec, const ops::ActivationPacket* input_packet) {
    if (step.ragged == nullptr || comm.pcp_group == nullptr || rank.pcp.size <= 1U) {
        throw std::invalid_argument(
            "glm5next mla: pcp_split requires ragged batch, pcp_size > 1, and pcp_group");
    }
    const auto& m              = cfg.mla;
    const std::uint32_t tp     = std::max<std::uint32_t>(1U, rank.tp.size);
    const std::uint32_t pcp    = rank.pcp.size;
    const std::uint32_t dcp    = std::max<std::uint32_t>(1U, rank.dcp.size);
    const std::int32_t N       = step.ragged->total_tokens;
    const std::int32_t n_loc   = input_packet ? input_packet->tokens : input.ne[1];
    const std::int32_t n_pad   = n_loc * static_cast<std::int32_t>(pcp);
    const std::int32_t dc      = static_cast<std::int32_t>(m.latent_dim);
    const std::int32_t di      = static_cast<std::int32_t>(m.index_dim);
    const std::int32_t rq      = static_cast<std::int32_t>(m.query_lowrank);
    const std::int32_t hi      = static_cast<std::int32_t>(m.index_heads);
    const std::int32_t dq      = static_cast<std::int32_t>(m.query_dim);
    const std::int32_t dv      = static_cast<std::int32_t>(m.value_dim);
    const std::int32_t hq_loc  = static_cast<std::int32_t>(m.heads / tp);
    const std::int32_t hq_attn = hq_loc * static_cast<std::int32_t>(dcp);
    const std::int32_t top_k   = static_cast<std::int32_t>(m.pool_budget);
    const bool reuse           = (reuse_sel.selection != nullptr && reuse_sel.reuse);
    const auto mode            = reuse ? MlaPrepareMode::QueryAndHistory : MlaPrepareMode::Full;

    auto scope = ws.scope();

    Tensor head_coeff_full = reuse ? Tensor{} : ws.alloc_tensor(DType::FP32, {hi, N});
    Tensor q_full          = ws.alloc_tensor(DType::BF16, {hq_loc * dq, N});
    Tensor iq_full         = reuse ? Tensor{} : ws.alloc_tensor(DType::BF16, {hi * di, N});

    {
        auto psc  = ws.scope();
        auto prep = alloc_prepare_buffers(ws, m, n_loc, mode);
        run_prepare_projs(w.prepare[static_cast<std::size_t>(mode)], input, prep, ws, exec,
                          input_packet);

        // Pack KV prepare inputs (+ BF16 head_coeff_raw when !reuse) into a single PCP AllGather.
        {
            auto kv_sc              = ws.scope();
            const std::int32_t kv_d = dc + 2 * di + (reuse ? 0 : hi);
            Tensor pack_loc         = ws.alloc_tensor(DType::BF16, {kv_d, n_loc});
            {
                auto cat_sc    = ws.scope();
                Tensor kg_loc  = ws.alloc_tensor(DType::BF16, {2 * di, n_loc});
                ops::concat_features(prep.index_key, prep.pool_gate, kg_loc, exec);
                if (reuse) {
                    ops::concat_features(prep.latent, kg_loc, pack_loc, exec);
                } else {
                    Tensor ckg_loc = ws.alloc_tensor(DType::BF16, {dc + 2 * di, n_loc});
                    ops::concat_features(prep.latent, kg_loc, ckg_loc, exec);
                    ops::concat_features(ckg_loc, prep.index_weight, pack_loc, exec);
                }
            }
            Tensor pack_ag = ws.alloc_tensor(DType::BF16, {kv_d, n_pad});
            group_all_gather(comm.pcp_group, pack_loc, pack_ag, exec);

            Tensor latent_full = ws.alloc_tensor(DType::BF16, {dc, N});
            Tensor ik_full     = ws.alloc_tensor(DType::BF16, {di, N});
            Tensor pg_full     = ws.alloc_tensor(DType::BF16, {di, N});
            Tensor hc_raw_full = reuse ? Tensor{} : ws.alloc_tensor(DType::BF16, {hi, N});
            if (reuse) {
                const std::array<Tensor, 3> outs{latent_full, ik_full, pg_full};
                ops::split_features(prefix_cols_2d(pack_ag, kv_d, N), outs, exec);
            } else {
                const std::array<Tensor, 4> outs{latent_full, ik_full, pg_full, hc_raw_full};
                ops::split_features(prefix_cols_2d(pack_ag, kv_d, N), outs, exec);
            }

            ops::KpoolMlaPrepareInput pin{};
            pin.latent_raw     = latent_full;
            pin.index_key_raw  = ik_full;
            pin.pool_gate_raw  = pg_full;
            pin.head_coeff_raw = hc_raw_full;

            ops::KpoolMlaPrepareParams pparams{};
            pparams.latent_norm    = w.latent_norm;
            pparams.index_norm     = w.index_norm;
            pparams.index_bias     = w.index_bias;
            pparams.pool_ape       = w.pool_ape;
            pparams.rms_epsilon    = cfg.norm_epsilon;
            pparams.index_epsilon  = kIndexLayerNormEps;
            pparams.index_hadamard = kv_format.index_hadamard;

            ops::KpoolMlaPrepareOutput pout{};
            pout.head_coeff = head_coeff_full;
            ops::kpool_mla_prepare(pin, pparams, *step.ragged, cache.before_tail, cache.after_tail,
                                   cache.latent, cache.index, cache.layer_idx, records, pout, exec);
        }

        // Local query norm + query_b/index_query on n_loc tokens, then 1 PCP AllGather -> [0, N).
        {
            auto q_sc  = ws.scope();
            Tensor qlr = ws.alloc_tensor(DType::BF16, {rq, n_loc});
            ops::rmsnorm(prep.query, w.query_norm, qlr, exec,
                         ops::RmsNormOptions{.epsilon = cfg.norm_epsilon, .unit_offset = false});
            if (reuse) {
                Tensor q_loc = ws.alloc_tensor(DType::BF16, {hq_loc * dq, n_loc});
                Tensor iq_unused{};
                run_query_index_projs(w, qlr, true, q_loc, iq_unused, ws, exec);
                Tensor q_pad = ws.alloc_tensor(DType::BF16, {hq_loc * dq, n_pad});
                group_all_gather(comm.pcp_group, q_loc, q_pad, exec);
                copy_bytes_async(q_full.memory_span(),
                                 prefix_cols_2d(q_pad, hq_loc * dq, N).const_memory_span(), exec);
            } else {
                const std::int32_t q_d  = hq_loc * dq;
                const std::int32_t iq_d = hi * di;
                Tensor qiq_loc          = ws.alloc_tensor(DType::BF16, {q_d + iq_d, n_loc});
                if (w.query_index_fused) {
                    auto lsc = ws.scope();
                    ops::linear(qlr, w.query_index.weight, qiq_loc, w.query_index.policy, ws, exec);
                } else {
                    auto lsc     = ws.scope();
                    Tensor q_loc = ws.alloc_tensor(DType::BF16, {q_d, n_loc});
                    Tensor iq_l  = ws.alloc_tensor(DType::BF16, {iq_d, n_loc});
                    ops::linear(qlr, w.query_b.weight, q_loc, w.query_b.policy, ws, exec);
                    ops::linear(qlr, w.index_query.weight, iq_l, w.index_query.policy, ws, exec);
                    ops::concat_features(q_loc, iq_l, qiq_loc, exec);
                }
                Tensor qiq_pad = ws.alloc_tensor(DType::BF16, {q_d + iq_d, n_pad});
                group_all_gather(comm.pcp_group, qiq_loc, qiq_pad, exec);
                const std::array<Tensor, 2> split_outs =
                    (!w.query_index_fused || w.query_before_index)
                        ? std::array<Tensor, 2>{q_full, iq_full}
                        : std::array<Tensor, 2>{iq_full, q_full};
                ops::split_features(prefix_cols_2d(qiq_pad, q_d + iq_d, N), split_outs, exec);
            }
        }
    }

    Tensor merged_loc = ws.alloc_tensor(DType::BF16, {dv, hq_loc, n_loc});
    {
        auto asc = ws.scope();
        ops::SparseBlockSelection local_sel{};
        if (reuse_sel.selection == nullptr) {
            local_sel.block_ids    = ws.alloc_tensor(DType::I32, {top_k, N});
            local_sel.block_counts = ws.alloc_tensor(DType::I32, {N});
        }
        ops::SparseBlockSelection& sel =
            (reuse_sel.selection != nullptr) ? *reuse_sel.selection : local_sel;

        if (!reuse) {
            run_indexer_selection(cfg, kv_format, rank, comm, iq_full.view({di, hi, N}),
                                  head_coeff_full, step, cache, sel, ws, exec);
        }

        Tensor q_attn = (dcp > 1U)
                            ? dcp_all_gather_q(comm.dcp_group, q_full, hq_loc, dq, N, dcp, ws, exec)
                            : q_full.view({dq, hq_attn, N});

        Tensor attn_pad = ws.alloc_tensor(DType::BF16, {dv * hq_attn, n_pad});
        Tensor lse_pad  = ws.alloc_tensor(DType::FP32, {hq_attn, n_pad});
        Tensor attn_n   = prefix_cols_2d(attn_pad, dv * hq_attn, N).view({dv, hq_attn, N});
        Tensor lse_n    = prefix_cols_2d(lse_pad, hq_attn, N);

        const auto geom = mla_geometry(cfg, rank);
        ops::KpoolSparseMlaOptions aopts{};
        aopts.scale   = 1.0F / std::sqrt(static_cast<float>(dq));
        aopts.lse_out = &lse_n;
        {
            auto ksc = ws.scope();
            ops::kpool_sparse_mla(q_attn, w.factors, cache.latent, cache.layer_idx, *step.ragged,
                                  sel, reuse_sel.selection_rows, geom, ws, attn_n, exec, aopts);
        }
        zero_tail_cols(attn_pad, N, n_pad, exec);
        zero_tail_cols(lse_pad, N, n_pad, exec);

        if (dcp == 1U) {
            run_pcp_alltoall_merge(attn_pad.view({dv, hq_loc, n_pad}), lse_pad, merged_loc, dv,
                                   hq_loc, n_loc, pcp, comm.pcp_group, ws, exec);
        } else {
            Tensor o_mid_pad   = ws.alloc_tensor(DType::BF16, {dv, hq_loc, n_pad});
            Tensor lse_mid_pad = ws.alloc_tensor(DType::FP32, {hq_loc, n_pad});
            run_dcp_stage_merge(attn_pad.view({dv, hq_attn, n_pad}), lse_pad, o_mid_pad,
                                &lse_mid_pad, dv, hq_loc, n_pad, dcp, comm.dcp_group, ws, exec);
            run_pcp_alltoall_merge(o_mid_pad, lse_mid_pad, merged_loc, dv, hq_loc, n_loc, pcp,
                                   comm.pcp_group, ws, exec);
        }
    }

    ops::linear(merged_loc.view({hq_loc * dv, n_loc}), w.output.weight, output, w.output.policy, ws,
                exec);
}

} // namespace

ops::KpoolMlaGeometry mla_geometry(const TextConfig& cfg, const model::RankIdentity& rank) {
    const std::uint32_t tp     = std::max<std::uint32_t>(1U, rank.tp.size);
    const std::uint32_t dcp    = std::max<std::uint32_t>(1U, rank.dcp.size);
    const std::int32_t hq_attn = static_cast<std::int32_t>((cfg.mla.heads / tp) * dcp);
    return ops::KpoolMlaGeometry{
        .query_heads     = hq_attn,
        .query_dim       = static_cast<std::int32_t>(cfg.mla.query_dim),
        .value_dim       = static_cast<std::int32_t>(cfg.mla.value_dim),
        .latent_dim      = static_cast<std::int32_t>(cfg.mla.latent_dim),
        .query_rank      = static_cast<std::int32_t>(cfg.mla.query_lowrank),
        .index_heads     = static_cast<std::int32_t>(cfg.mla.index_heads),
        .index_dim       = static_cast<std::int32_t>(cfg.mla.index_dim),
        .block_tokens    = static_cast<std::int32_t>(cfg.mla.pool_size),
        .selected_blocks = static_cast<std::int32_t>(cfg.mla.pool_budget),
    };
}

ops::SparseBlockIndexerGeometry mla_indexer_geometry(const TextConfig& cfg,
                                                     const ops::KpoolMlaKvFormat& kv_format) {
    return ops::SparseBlockIndexerGeometry{
        .head_dim      = static_cast<std::int32_t>(cfg.mla.index_dim),
        .index_heads   = static_cast<std::int32_t>(cfg.mla.index_heads),
        .block_tokens  = static_cast<std::int32_t>(cfg.mla.pool_size),
        .top_k         = static_cast<std::int32_t>(cfg.mla.pool_budget),
        .weighted      = true,
        .hadamard_keys = kv_format.index_hadamard,
    };
}

std::size_t mla_workspace_bytes(const TextConfig& cfg, const MlaLayerWeights& w,
                                const ops::KpoolMlaKvFormat& kv_format,
                                const model::RankIdentity& rank, std::int32_t max_tokens,
                                std::int32_t max_batch) {
    const std::int32_t m_tok  = std::max(1, max_tokens);
    const std::int32_t m_bat  = std::max(1, max_batch);
    const auto& m             = cfg.mla;
    const std::uint32_t tp    = std::max<std::uint32_t>(1U, rank.tp.size);
    const std::uint32_t pcp   = std::max<std::uint32_t>(1U, rank.pcp.size);
    const std::uint32_t dcp   = std::max<std::uint32_t>(1U, rank.dcp.size);
    const std::uint32_t kvcp  = std::max<std::uint32_t>(1U, rank.kv_cp.size);
    const auto dc             = static_cast<std::int32_t>(m.latent_dim);
    const auto di             = static_cast<std::int32_t>(m.index_dim);
    const auto rq             = static_cast<std::int32_t>(m.query_lowrank);
    const auto hi             = static_cast<std::int32_t>(m.index_heads);
    const auto dq             = static_cast<std::int32_t>(m.query_dim);
    const auto dv             = static_cast<std::int32_t>(m.value_dim);
    const auto hq_loc         = static_cast<std::int32_t>(m.heads / tp);
    const auto hq_attn        = hq_loc * static_cast<std::int32_t>(dcp);
    const auto top_k          = static_cast<std::int32_t>(m.pool_budget);
    const auto geom           = mla_geometry(cfg, rank);
    const auto idx_geom       = mla_indexer_geometry(cfg, kv_format);
    const std::size_t op_peak =
        sparse_and_indexer_peak(geom, idx_geom, kv_format, w.factors, m_tok, m_bat);

    SizingArena a;

    // 1. Non-split path (ragged/batched decode/MTP/SP/DCP/PCP-AllGather)
    {
        auto sc = a.scope();
        (void)a.alloc_tensor(DType::FP32, {hi, m_tok});        // head_coeff
        (void)a.alloc_tensor(DType::BF16, {hq_loc * dq, m_tok}); // q_loc
        (void)a.alloc_tensor(DType::BF16, {hi * di, m_tok});   // iq_loc
        {
            auto psc = a.scope();
            (void)alloc_prepare_buffers(a, m, m_tok, MlaPrepareMode::Full);
            size_prepare_projs(a, w.prepare[static_cast<std::size_t>(MlaPrepareMode::Full)], m_tok);
            size_prepare_projs(
                a, w.prepare[static_cast<std::size_t>(MlaPrepareMode::QueryAndHistory)], m_tok);
            size_prepare_projs(a, w.prepare[static_cast<std::size_t>(MlaPrepareMode::History)],
                               m_tok);
            size_query_index_projs(a, w, m_tok);
        }
        (void)a.alloc_tensor(DType::BF16, {dv, hq_loc, m_tok}); // attn_merged
        {
            auto asc = a.scope();
            (void)a.alloc_tensor(DType::I32, {top_k, m_tok}); // block_ids
            (void)a.alloc_tensor(DType::I32, {m_tok});        // block_counts
            if (kvcp > 1U) {
                auto isc = a.scope();
                (void)a.alloc_tensor(DType::U64, {top_k, m_tok});
                {
                    auto ksc = a.scope();
                    (void)a.alloc_bytes(op_peak);
                }
                (void)a.alloc_tensor(DType::U64, {top_k, m_tok, static_cast<std::int32_t>(kvcp)});
            } else {
                auto isc = a.scope();
                (void)a.alloc_bytes(op_peak);
            }
            if (dcp > 1U) {
                (void)a.alloc_tensor(DType::BF16,
                                     {hq_loc * dq, m_tok, static_cast<std::int32_t>(dcp)});
                (void)a.alloc_tensor(DType::BF16, {hq_attn * dq, m_tok});
            }
            if (kvcp > 1U) {
                (void)a.alloc_tensor(DType::BF16, {dv, hq_attn, m_tok});
                (void)a.alloc_tensor(DType::FP32, {hq_attn, m_tok});
            }
            {
                auto ksc = a.scope();
                (void)a.alloc_bytes(op_peak);
            }
            if (kvcp > 1U) {
                if (dcp > 1U && pcp == 1U) {
                    size_dcp_stage(a, dv, hq_loc, m_tok, dcp);
                } else if (dcp == 1U && pcp > 1U) {
                    size_cp_merge_allgather(a, dv, hq_loc, m_tok, pcp);
                } else if (dcp > 1U && pcp > 1U) {
                    (void)a.alloc_tensor(DType::BF16, {dv, hq_loc, m_tok});
                    (void)a.alloc_tensor(DType::FP32, {hq_loc, m_tok});
                    size_dcp_stage(a, dv, hq_loc, m_tok, dcp);
                    size_cp_merge_allgather(a, dv, hq_loc, m_tok, pcp);
                }
            }
        }
        (void)a.alloc_bytes(ops::linear_workspace_capacity_bytes(
            w.output.weight.qtype, w.output.weight.layout, w.output.weight.n, w.output.weight.k,
            w.output.policy, 1, m_tok));
    }

    // 2. PCP token-split ragged prefill path (when pcp > 1)
    if (pcp > 1U) {
        auto sc                  = a.scope();
        const std::int32_t n_pad = align_up_i32(m_tok, pcp);
        const std::int32_t n_loc = n_pad / static_cast<std::int32_t>(pcp);
        (void)a.alloc_tensor(DType::FP32, {hi, m_tok});
        (void)a.alloc_tensor(DType::BF16, {hq_loc * dq, m_tok});
        (void)a.alloc_tensor(DType::BF16, {hi * di, m_tok});
        {
            auto psc = a.scope();
            (void)alloc_prepare_buffers(a, m, n_loc, MlaPrepareMode::Full);
            size_prepare_projs(a, w.prepare[static_cast<std::size_t>(MlaPrepareMode::Full)], n_loc);
            size_prepare_projs(
                a, w.prepare[static_cast<std::size_t>(MlaPrepareMode::QueryAndHistory)], n_loc);
            {
                auto kv_sc              = a.scope();
                const std::int32_t kv_d = dc + 2 * di + hi;
                (void)a.alloc_tensor(DType::BF16, {kv_d, n_loc});
                {
                    auto cat_sc = a.scope();
                    (void)a.alloc_tensor(DType::BF16, {2 * di, n_loc});
                    (void)a.alloc_tensor(DType::BF16, {dc + 2 * di, n_loc});
                }
                (void)a.alloc_tensor(DType::BF16, {kv_d, n_pad});
                (void)a.alloc_tensor(DType::BF16, {dc, m_tok});
                (void)a.alloc_tensor(DType::BF16, {di, m_tok});
                (void)a.alloc_tensor(DType::BF16, {di, m_tok});
                (void)a.alloc_tensor(DType::BF16, {hi, m_tok});
            }
            {
                auto q_sc               = a.scope();
                const std::int32_t q_d  = hq_loc * dq;
                const std::int32_t iq_d = hi * di;
                (void)a.alloc_tensor(DType::BF16, {rq, n_loc});
                (void)a.alloc_tensor(DType::BF16, {q_d + iq_d, n_loc});
                {
                    auto lsc = a.scope();
                    if (w.query_index_fused) {
                        (void)a.alloc_bytes(ops::linear_workspace_capacity_bytes(
                            w.query_index.weight.qtype, w.query_index.weight.layout,
                            w.query_index.weight.n, w.query_index.weight.k, w.query_index.policy, 1,
                            n_loc));
                    } else {
                        (void)a.alloc_tensor(DType::BF16, {q_d, n_loc});
                        (void)a.alloc_tensor(DType::BF16, {iq_d, n_loc});
                        size_query_index_projs(a, w, n_loc);
                    }
                }
                (void)a.alloc_tensor(DType::BF16, {q_d + iq_d, n_pad});
            }
        }
        (void)a.alloc_tensor(DType::BF16, {dv, hq_loc, n_loc});
        {
            auto asc = a.scope();
            (void)a.alloc_tensor(DType::I32, {top_k, m_tok});
            (void)a.alloc_tensor(DType::I32, {m_tok});
            {
                auto isc = a.scope();
                (void)a.alloc_tensor(DType::U64, {top_k, m_tok});
                {
                    auto ksc = a.scope();
                    (void)a.alloc_bytes(op_peak);
                }
                (void)a.alloc_tensor(DType::U64, {top_k, m_tok, static_cast<std::int32_t>(kvcp)});
            }
            if (dcp > 1U) {
                (void)a.alloc_tensor(DType::BF16,
                                     {hq_loc * dq, m_tok, static_cast<std::int32_t>(dcp)});
                (void)a.alloc_tensor(DType::BF16, {hq_attn * dq, m_tok});
            }
            (void)a.alloc_tensor(DType::BF16, {dv * hq_attn, n_pad});
            (void)a.alloc_tensor(DType::FP32, {hq_attn, n_pad});
            {
                auto ksc = a.scope();
                (void)a.alloc_bytes(op_peak);
            }
            if (dcp == 1U) {
                size_cp_merge_alltoall(a, dv, hq_loc, n_loc, pcp);
            } else {
                (void)a.alloc_tensor(DType::BF16, {dv, hq_loc, n_pad});
                (void)a.alloc_tensor(DType::FP32, {hq_loc, n_pad});
                size_dcp_stage(a, dv, hq_loc, n_pad, dcp);
                size_cp_merge_alltoall(a, dv, hq_loc, n_loc, pcp);
            }
        }
        (void)a.alloc_bytes(ops::linear_workspace_capacity_bytes(
            w.output.weight.qtype, w.output.weight.layout, w.output.weight.n, w.output.weight.k,
            w.output.policy, 1, n_loc));
    }

    return a.peak_bytes();
}

void run_mla(const TextConfig& cfg, const MlaLayerWeights& w,
             const ops::KpoolMlaKvFormat& kv_format, const model::RankIdentity& rank,
             const ParallelCommBindings& comm, const Tensor& input, const TextBatch& step,
             const MlaCache& cache, ops::KpoolRawRecordWriteView records, bool pcp_split,
             MlaSelectionReuse reuse_sel, Tensor output, WorkspaceArena& ws,
             const ExecutionView& exec, const ops::ActivationPacket* input_packet) {
    if (pcp_split) {
        run_mla_pcp_split(cfg, w, kv_format, rank, comm, input, step, cache, records, reuse_sel,
                          output, ws, exec, input_packet);
        return;
    }

    const auto& m              = cfg.mla;
    const std::uint32_t tp     = std::max<std::uint32_t>(1U, rank.tp.size);
    const std::uint32_t pcp    = std::max<std::uint32_t>(1U, rank.pcp.size);
    const std::uint32_t dcp    = std::max<std::uint32_t>(1U, rank.dcp.size);
    const std::uint32_t kvcp   = std::max<std::uint32_t>(1U, rank.kv_cp.size);
    const std::int32_t tokens  = step.tokens();
    const std::int32_t dc      = static_cast<std::int32_t>(m.latent_dim);
    const std::int32_t di      = static_cast<std::int32_t>(m.index_dim);
    const std::int32_t rq      = static_cast<std::int32_t>(m.query_lowrank);
    const std::int32_t hi      = static_cast<std::int32_t>(m.index_heads);
    const std::int32_t dq      = static_cast<std::int32_t>(m.query_dim);
    const std::int32_t dv      = static_cast<std::int32_t>(m.value_dim);
    const std::int32_t hq_loc  = static_cast<std::int32_t>(m.heads / tp);
    const std::int32_t hq_attn = hq_loc * static_cast<std::int32_t>(dcp);
    const std::int32_t top_k   = static_cast<std::int32_t>(m.pool_budget);
    const bool ragged          = (step.ragged != nullptr);
    const std::int32_t t       = step.width;
    const std::int32_t b       = step.batch;
    const bool reuse           = (reuse_sel.selection != nullptr && reuse_sel.reuse);
    const auto mode            = reuse ? MlaPrepareMode::QueryAndHistory : MlaPrepareMode::Full;

    auto shape_d = [&](Tensor& mat, std::int32_t d) {
        return ragged ? mat.view({d, tokens}) : mat.view({d, t, b});
    };

    auto scope = ws.scope();

    Tensor head_coeff = reuse ? Tensor{} : ws.alloc_tensor(DType::FP32, {hi, tokens});
    Tensor q_loc      = ws.alloc_tensor(DType::BF16, {hq_loc * dq, tokens});
    Tensor iq_loc     = reuse ? Tensor{} : ws.alloc_tensor(DType::BF16, {hi * di, tokens});

    {
        auto psc  = ws.scope();
        auto prep = alloc_prepare_buffers(ws, m, tokens, mode);
        run_prepare_projs(w.prepare[static_cast<std::size_t>(mode)], input, prep, ws, exec,
                          input_packet);

        ops::KpoolMlaPrepareInput pin{};
        pin.latent_raw     = shape_d(prep.latent, dc);
        pin.index_key_raw  = shape_d(prep.index_key, di);
        pin.pool_gate_raw  = shape_d(prep.pool_gate, di);
        pin.query_raw      = shape_d(prep.query, rq);
        pin.head_coeff_raw = reuse ? Tensor{} : shape_d(prep.index_weight, hi);

        ops::KpoolMlaPrepareParams pparams{};
        pparams.latent_norm    = w.latent_norm;
        pparams.query_norm     = w.query_norm;
        pparams.index_norm     = w.index_norm;
        pparams.index_bias     = w.index_bias;
        pparams.pool_ape       = w.pool_ape;
        pparams.rms_epsilon    = cfg.norm_epsilon;
        pparams.index_epsilon  = kIndexLayerNormEps;
        pparams.index_hadamard = kv_format.index_hadamard;

        // Exact in-place alias of query_raw for normalized query_lowrank.
        ops::KpoolMlaPrepareOutput pout{};
        pout.query_lowrank = pin.query_raw;
        pout.head_coeff    = reuse ? Tensor{} : shape_d(head_coeff, hi);

        if (ragged) {
            ops::kpool_mla_prepare(pin, pparams, *step.ragged, cache.before_tail, cache.after_tail,
                                   cache.latent, cache.index, cache.layer_idx, records, pout, exec);
        } else {
            ops::kpool_mla_prepare(pin, pparams, step.positions, step.valid_columns,
                                   step.table_rows, cache.before_tail, cache.after_tail,
                                   cache.latent, cache.index, cache.layer_idx, records, pout, exec);
        }

        run_query_index_projs(w, prep.query, reuse, q_loc, iq_loc, ws, exec);
    }

    Tensor attn_merged = ws.alloc_tensor(DType::BF16, {dv, hq_loc, tokens});
    {
        auto asc = ws.scope();
        ops::SparseBlockSelection local_sel{};
        if (reuse_sel.selection == nullptr) {
            local_sel.block_ids = ragged ? ws.alloc_tensor(DType::I32, {top_k, tokens})
                                         : ws.alloc_tensor(DType::I32, {top_k, t, b});
            local_sel.block_counts =
                ragged ? ws.alloc_tensor(DType::I32, {tokens})
                       : ws.alloc_tensor(DType::I32, {t, b});
        }
        ops::SparseBlockSelection& sel =
            (reuse_sel.selection != nullptr) ? *reuse_sel.selection : local_sel;

        if (!reuse) {
            Tensor iq_view = ragged ? iq_loc.view({di, hi, tokens}) : iq_loc.view({di, hi, t, b});
            Tensor hc_view = shape_d(head_coeff, hi);
            run_indexer_selection(cfg, kv_format, rank, comm, iq_view, hc_view, step, cache, sel,
                                  ws, exec);
        }

        Tensor q_attn_3d = (dcp > 1U)
                               ? dcp_all_gather_q(comm.dcp_group, q_loc, hq_loc, dq, tokens, dcp,
                                                  ws, exec)
                               : q_loc.view({dq, hq_attn, tokens});
        Tensor q_attn    = ragged ? q_attn_3d : q_attn_3d.view({dq, hq_attn, t, b});

        const auto geom = mla_geometry(cfg, rank);
        ops::KpoolSparseMlaOptions aopts{};
        aopts.scale = 1.0F / std::sqrt(static_cast<float>(dq));

        if (kvcp == 1U) {
            Tensor attn_view = ragged ? attn_merged : attn_merged.view({dv, hq_attn, t, b});
            auto ksc         = ws.scope();
            if (ragged) {
                ops::kpool_sparse_mla(q_attn, w.factors, cache.latent, cache.layer_idx,
                                      *step.ragged, sel, reuse_sel.selection_rows, geom, ws,
                                      attn_view, exec, aopts);
            } else {
                ops::kpool_sparse_mla(q_attn, w.factors, cache.latent, cache.layer_idx,
                                      step.positions, step.valid_columns, step.table_rows, sel,
                                      reuse_sel.selection_rows, geom, ws, attn_view, exec, aopts);
            }
        } else {
            Tensor attn_cp_3d = ws.alloc_tensor(DType::BF16, {dv, hq_attn, tokens});
            Tensor lse_cp_2d  = ws.alloc_tensor(DType::FP32, {hq_attn, tokens});
            Tensor attn_view  = ragged ? attn_cp_3d : attn_cp_3d.view({dv, hq_attn, t, b});
            Tensor lse_view   = ragged ? lse_cp_2d : lse_cp_2d.view({hq_attn, t, b});
            aopts.lse_out     = &lse_view;
            {
                auto ksc = ws.scope();
                if (ragged) {
                    ops::kpool_sparse_mla(q_attn, w.factors, cache.latent, cache.layer_idx,
                                          *step.ragged, sel, reuse_sel.selection_rows, geom, ws,
                                          attn_view, exec, aopts);
                } else {
                    ops::kpool_sparse_mla(q_attn, w.factors, cache.latent, cache.layer_idx,
                                          step.positions, step.valid_columns, step.table_rows, sel,
                                          reuse_sel.selection_rows, geom, ws, attn_view, exec,
                                          aopts);
                }
            }

            if (dcp > 1U && pcp == 1U) {
                run_dcp_stage_merge(attn_cp_3d, lse_cp_2d, attn_merged, nullptr, dv, hq_loc, tokens,
                                    dcp, comm.dcp_group, ws, exec);
            } else if (dcp == 1U && pcp > 1U) {
                comm::CollectiveGroup* grp =
                    (comm.pcp_group != nullptr) ? comm.pcp_group : comm.kv_cp_group;
                run_pcp_allgather_merge(attn_cp_3d, lse_cp_2d, attn_merged, dv, hq_loc, tokens, pcp,
                                        grp, ws, exec);
            } else {
                Tensor o_mid   = ws.alloc_tensor(DType::BF16, {dv, hq_loc, tokens});
                Tensor lse_mid = ws.alloc_tensor(DType::FP32, {hq_loc, tokens});
                run_dcp_stage_merge(attn_cp_3d, lse_cp_2d, o_mid, &lse_mid, dv, hq_loc, tokens, dcp,
                                    comm.dcp_group, ws, exec);
                run_pcp_allgather_merge(o_mid, lse_mid, attn_merged, dv, hq_loc, tokens, pcp,
                                        comm.pcp_group, ws, exec);
            }
        }
    }

    ops::linear(attn_merged.view({hq_loc * dv, tokens}), w.output.weight, output, w.output.policy,
                ws, exec);
}

void run_mla_history(const TextConfig& cfg, const MlaLayerWeights& w,
                     const ops::KpoolMlaKvFormat& kv_format, const Tensor& input,
                     const TextBatch& step, const MlaCache& cache,
                     ops::KpoolRawRecordWriteView records, WorkspaceArena& ws,
                     const ExecutionView& exec) {
    const auto& m             = cfg.mla;
    const bool ragged         = (step.ragged != nullptr);
    const std::int32_t tokens = step.tokens();
    const std::int32_t dc     = static_cast<std::int32_t>(m.latent_dim);
    const std::int32_t di     = static_cast<std::int32_t>(m.index_dim);
    const std::int32_t t      = step.width;
    const std::int32_t b      = step.batch;

    auto shape_d = [&](Tensor& mat, std::int32_t d) {
        return ragged ? mat.view({d, tokens}) : mat.view({d, t, b});
    };

    auto sc   = ws.scope();
    auto prep = alloc_prepare_buffers(ws, m, tokens, MlaPrepareMode::History);
    run_prepare_projs(w.prepare[static_cast<std::size_t>(MlaPrepareMode::History)], input, prep, ws,
                      exec);

    ops::KpoolMlaPrepareInput pin{};
    pin.latent_raw    = shape_d(prep.latent, dc);
    pin.index_key_raw = shape_d(prep.index_key, di);
    pin.pool_gate_raw = shape_d(prep.pool_gate, di);

    ops::KpoolMlaPrepareParams pparams{};
    pparams.latent_norm    = w.latent_norm;
    pparams.index_norm     = w.index_norm;
    pparams.index_bias     = w.index_bias;
    pparams.pool_ape       = w.pool_ape;
    pparams.rms_epsilon    = cfg.norm_epsilon;
    pparams.index_epsilon  = kIndexLayerNormEps;
    pparams.index_hadamard = kv_format.index_hadamard;

    ops::KpoolMlaPrepareOutput pout{};
    if (ragged) {
        ops::kpool_mla_prepare(pin, pparams, *step.ragged, cache.before_tail, cache.after_tail,
                               cache.latent, cache.index, cache.layer_idx, records, pout, exec);
    } else {
        ops::kpool_mla_prepare(pin, pparams, step.positions, step.valid_columns, step.table_rows,
                               cache.before_tail, cache.after_tail, cache.latent, cache.index,
                               cache.layer_idx, records, pout, exec);
    }
}

} // namespace ninfer::models::glm5next
