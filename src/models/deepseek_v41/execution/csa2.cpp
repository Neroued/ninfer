#include "deepseek_v41/execution/csa2.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/grouped_linear.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/normalization.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

[[nodiscard]] ops::ActivationConsumerDesc make_consumer(const ProjWeight& p) noexcept {
    const auto& w = p.weight;
    return ops::ActivationConsumerDesc{
        .weight_qtype     = w.qtype,
        .weight_layout    = w.layout,
        .policy           = p.policy,
        .k                = w.k,
        .activation_scale = w.input_scale,
        .n                = w.n,
    };
}

void run_proj_linear(const Tensor& x_bf16, const ops::ActivationPacket* pkt, const ProjWeight& pw,
                     Tensor& dst, WorkspaceArena& ws, const ExecutionView& exec) {
    if (pkt != nullptr && pkt->opaque_storage.data != nullptr &&
        pw.policy != ops::ActivationPolicy::A16Only) {
        ops::linear(*pkt, pw.weight, dst, pw.policy, ws, exec);
    } else {
        ops::linear(x_bf16, pw.weight, dst, pw.policy, ws, exec);
    }
}

void run_proj_linear_split(const Tensor& x_bf16, const ops::ActivationPacket* pkt,
                           const ProjWeight& pw, std::span<const ops::SplitOutputSlice> slices,
                           WorkspaceArena& ws, const ExecutionView& exec) {
    if (pkt != nullptr && pkt->opaque_storage.data != nullptr &&
        pw.policy != ops::ActivationPolicy::A16Only) {
        ops::linear_split(*pkt, pw.weight, slices, pw.policy, ws, exec);
    } else {
        ops::linear_split(x_bf16, pw.weight, slices, pw.policy, ws, exec);
    }
}

[[nodiscard]] ops::ActivationPacketPlan plan_q_norm_packet(const MainLayerWeights& lw,
                                                           std::int32_t min_tokens,
                                                           std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens <= 0 || !lw.loaded || lw.kv_bridge_only ||
        lw.wq_b.weight.qdata == nullptr) {
        return {};
    }
    std::array<ops::ActivationConsumerDesc, 2> consumers{};
    std::size_t n = 0U;
    consumers[n++] = make_consumer(lw.wq_b);
    if (lw.indexer.present && lw.indexer.wq_b.weight.qdata != nullptr) {
        consumers[n++] = make_consumer(lw.indexer.wq_b);
    }
    return ops::plan_activation_packet({consumers.data(), n}, min_tokens, max_tokens);
}

[[nodiscard]] std::int32_t max_compressed_groups(std::int32_t tokens, std::int32_t batch,
                                                 std::int32_t ratio, bool is_ragged) noexcept {
    if (ratio <= 0 || tokens <= 0 || batch <= 0) { return 0; }
    if (ratio == 1) { return tokens; }
    if (is_ragged) {
        return std::min(tokens, (tokens + batch * (ratio - 1)) / ratio);
    }
    const std::int32_t w = tokens / batch;
    return batch * ((w + ratio - 1) / ratio);
}

void run_compressor_and_index_keys_impl(
    const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
    const CompressorWeights& comp, std::uint32_t layer_idx, const Tensor& x,
    const ops::ActivationPacket* x_packet, const ops::RaggedBatchView* ragged,
    const Tensor* positions, const Tensor* valid_columns, const Tensor* table_rows,
    std::int32_t batch_size, std::int32_t width, const DeepSeekV41ContextViews& ctx,
    const ops::StateImageBatchView& state, bool is_kv_readonly_replay, WorkspaceArena& ws,
    const ExecutionView& exec) {
    if (!comp.present || is_kv_readonly_replay) { return; }
    const auto& tc         = cfg.text;
    const auto& csa2       = tc.csa2;
    const std::int32_t D   = static_cast<std::int32_t>(csa2.head_dim);
    const std::int32_t Di  = static_cast<std::int32_t>(csa2.index_head_dim);
    const std::int32_t T   = (x_packet != nullptr && x_packet->tokens > 0) ? x_packet->tokens : x.ne[1];
    const std::int32_t ratio = static_cast<std::int32_t>(csa2.ratio_for(layer_idx));
    if (T <= 0 || ratio <= 0) { return; }

    auto sc = ws.scope();
    const std::int32_t cap = max_compressed_groups(T, batch_size, ratio, ragged != nullptr);
    if (cap <= 0) { return; }

    Tensor wkv_raw{};
    Tensor wgate_raw{};
    if (ratio == 2) {
        Tensor wkv_bf16   = ws.alloc_tensor(DType::BF16, {D, T});
        Tensor wgate_bf16 = ws.alloc_tensor(DType::BF16, {D, T});
        if (comp.fused) {
            const std::array<ops::SplitOutputSlice, 2> slices =
                comp.wkv_before_gate
                    ? std::array<ops::SplitOutputSlice, 2>{ops::SplitOutputSlice{wkv_bf16, 0, 0},
                                                           ops::SplitOutputSlice{wgate_bf16, 0, 0}}
                    : std::array<ops::SplitOutputSlice, 2>{ops::SplitOutputSlice{wgate_bf16, 0, 0},
                                                           ops::SplitOutputSlice{wkv_bf16, 0, 0}};
            run_proj_linear_split(x, x_packet, comp.wkv_wgate, slices, ws, exec);
        } else {
            run_proj_linear(x, x_packet, comp.wkv, wkv_bf16, ws, exec);
            run_proj_linear(x, x_packet, comp.wgate, wgate_bf16, ws, exec);
        }
        wkv_raw   = ws.alloc_tensor(DType::FP32, {D, T});
        wgate_raw = ws.alloc_tensor(DType::FP32, {D, T});
        ops::cast(wkv_bf16, wkv_raw, exec);
        ops::cast(wgate_bf16, wgate_raw, exec);
    } else {
        wkv_raw = ws.alloc_tensor(DType::BF16, {D, T});
        run_proj_linear(x, x_packet, comp.wkv, wkv_raw, ws, exec);
    }

    if (ragged == nullptr) {
        wkv_raw = wkv_raw.view({D, width, batch_size});
        if (wgate_raw.data != nullptr) { wgate_raw = wgate_raw.view({D, width, batch_size}); }
    }

    ops::Csa2CompressPrepareInput cin{};
    cin.wkv_raw               = wkv_raw;
    cin.wgate_raw             = wgate_raw;
    cin.latent_norm           = comp.norm;
    cin.norm_epsilon          = tc.norm_epsilon;
    cin.compress_ratio        = ratio;
    cin.is_kv_readonly_replay = false;

    ops::Csa2CompressPrepareOutput cout{};
    cout.unrotated_latent = ws.alloc_tensor(DType::BF16, {D, cap});
    cout.group_positions  = ws.alloc_tensor(DType::I32, {cap});
    cout.group_table_rows = ws.alloc_tensor(DType::I32, {cap});
    cout.group_count      = ws.alloc_tensor(DType::I32, {1});

    const auto comp_rope = make_csa2_rope_spec(cfg, weights, layer_idx, D, false);
    const auto track     = ctx.compressed_binding(cfg, layer_idx);
    const auto ca_view = (ratio == 2) ? ctx.ca_view(cfg, layer_idx, state) : ops::Csa2CaStateView{};

    if (ragged != nullptr) {
        ops::csa2_compress_prepare(cin, comp_rope, *ragged, ca_view, ca_view, track,
                                   ctx.layout->kv_format, cout, exec);
    } else {
        ops::csa2_compress_prepare(cin, comp_rope, *positions, *valid_columns, *table_rows, ca_view,
                                   ca_view, track, ctx.layout->kv_format, cout, exec);
    }

    // Derive compressed index keys from the pre-RoPE unrotated_latent (model.py:537-547).
    Tensor index_k_raw = ws.alloc_tensor(DType::BF16, {Di, cap});
    ops::linear(cout.unrotated_latent, comp.indexer_wk.weight, index_k_raw, comp.indexer_wk.policy,
                ws, exec);
    const auto idx_rope = make_csa2_rope_spec(cfg, weights, layer_idx, Di, false);
    ops::csa2_index_key_prepare(index_k_raw, comp.indexer_k_norm, tc.norm_epsilon, idx_rope,
                                cout.group_positions, cout.group_table_rows, cout.group_count,
                                ratio, false, track, ctx.layout->kv_format, exec,
                                weights.index_k_static_scale(layer_idx));
}

void run_indexer_impl(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                      const IndexerQueryWeights& idx_w, std::uint32_t layer_idx,
                      const model::RankIdentity& rank, const ParallelCommBindings& comm,
                      const Tensor& x, const ops::ActivationPacket* x_packet, const Tensor& qr,
                      const ops::ActivationPacket* qr_packet, const ops::RaggedBatchView* ragged,
                      const Tensor* positions, const Tensor* valid_columns,
                      const Tensor* table_rows, std::int32_t batch_size, std::int32_t width,
                      const DeepSeekV41ContextViews& ctx, bool keep_global_topk,
                      Csa2StepSharedState& shared, WorkspaceArena& ws, const ExecutionView& exec) {
    if (!idx_w.present) { return; }
    const auto& csa2        = cfg.text.csa2;
    const std::int32_t Hi   = static_cast<std::int32_t>(csa2.index_n_heads);
    const std::int32_t Di   = static_cast<std::int32_t>(csa2.index_head_dim);
    const std::int32_t T    = (x_packet != nullptr && x_packet->tokens > 0) ? x_packet->tokens : x.ne[1];
    const std::int32_t ratio = static_cast<std::int32_t>(csa2.ratio_for(layer_idx));
    if (T <= 0 || ratio <= 0) { return; }

    auto sc = ws.scope();

    Tensor idx_q_flat = ws.alloc_tensor(DType::BF16, {Hi * Di, T});
    run_proj_linear(qr, qr_packet, idx_w.wq_b, idx_q_flat, ws, exec);
    Tensor idx_q = idx_q_flat.view({Di, Hi, T});

    const Tensor pos_1d = ragged != nullptr ? ragged->positions : positions->view({T});
    const auto idx_rope = make_csa2_rope_spec(cfg, weights, layer_idx, Di, false);
    ops::rope(pos_1d, idx_rope, idx_q, exec);

    Tensor head_w = ws.alloc_tensor(DType::BF16, {Hi, T});
    run_proj_linear(x, x_packet, idx_w.weights_proj, head_w, ws, exec);

    if (ragged == nullptr) {
        idx_q  = idx_q.view({Di, Hi, width, batch_size});
        head_w = head_w.view({Hi, width, batch_size});
    }

    const bool is_cand_source = (layer_idx == csa2.candidate_source_layer);
    const bool uses_cands =
        (csa2.candidate_topk_blocks > 0U && csa2.candidate_block_size > 0U &&
         layer_idx > csa2.candidate_source_layer && shared.has_cand_blocks);

    ops::Csa2IndexerGeometry geom{};
    geom.head_dim              = Di;
    geom.index_heads           = Hi;
    geom.compress_ratio        = ratio;
    geom.top_k                 = static_cast<std::int32_t>(csa2.index_topk);
    geom.candidate_topk_blocks = (is_cand_source || uses_cands)
                                     ? static_cast<std::int32_t>(csa2.candidate_topk_blocks)
                                     : 0;
    geom.candidate_block_size  = (is_cand_source || uses_cands)
                                     ? static_cast<std::int32_t>(csa2.candidate_block_size)
                                     : 0;
    geom.score_scale = (ctx.layout->kv_format.index_k_quant == context::KvQuantFormat::Fp8Static)
                           ? (weights.index_k_static_scale(layer_idx) /
                              std::sqrt(static_cast<float>(Di * Hi)))
                           : 0.0F; // L1 default: 1 / sqrt(Di * Hi)

    shared.index_sel.candidates_out = is_cand_source ? &shared.cand_blocks : nullptr;
    shared.index_sel.candidates_in  = uses_cands ? &shared.cand_blocks : nullptr;

    const auto track = ctx.compressed_binding(cfg, layer_idx);
    if (ragged != nullptr) {
        ops::csa2_sparse_indexer(idx_q, head_w, track, *ragged, geom, ws, shared.index_sel, exec);
    } else {
        ops::csa2_sparse_indexer(idx_q, head_w, track, *positions, *valid_columns, *table_rows,
                                 geom, ws, shared.index_sel, exec);
    }

    // When kv_cp > 1 (DCP > 1 or PCP > 1), merge local top-K keys globally across kv_cp_group.
    if (rank.kv_cp.size > 1U && comm.kv_cp_group != nullptr) {
        const std::int32_t cp = static_cast<std::int32_t>(rank.kv_cp.size);
        if (is_cand_source && shared.cand_blocks.block_keys.data != nullptr) {
            const std::int32_t kb = static_cast<std::int32_t>(csa2.candidate_topk_blocks);
            Tensor gathered_bkeys =
                (ragged != nullptr)
                    ? ws.alloc_tensor(DType::U64, {kb, T, cp})
                    : ws.alloc_tensor(DType::U64, {kb, width, batch_size, cp});
            group_all_gather(comm.kv_cp_group, shared.cand_blocks.block_keys, gathered_bkeys, exec);
            ops::csa2_candidate_block_merge(gathered_bkeys, shared.cand_blocks, exec);
        }
        if (shared.index_sel.slot_keys.data != nullptr) {
            const std::int32_t ks = static_cast<std::int32_t>(csa2.index_topk);
            Tensor gathered_skeys =
                (ragged != nullptr)
                    ? ws.alloc_tensor(DType::U64, {ks, T, cp})
                    : ws.alloc_tensor(DType::U64, {ks, width, batch_size, cp});
            group_all_gather(comm.kv_cp_group, shared.index_sel.slot_keys, gathered_skeys, exec);
            const std::uint32_t slots_per_page =
                ctx.main_compressed.block_tokens / static_cast<std::uint32_t>(ratio);
            ops::csa2_index_topk_merge(gathered_skeys, slots_per_page, rank.kv_cp.rank,
                                       rank.kv_cp.size, shared.index_sel, exec,
                                       /*filter_local_rank=*/!keep_global_topk);
        }
    }

    shared.has_index_sel = true;
    if (is_cand_source) { shared.has_cand_blocks = true; }
}

void run_csa2_attention_impl(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                             const MainLayerWeights& lw, std::uint32_t layer_idx,
                             const model::RankIdentity& rank, const ParallelCommBindings& comm,
                             const Tensor& x, const ops::ActivationPacket* x_packet,
                             const ops::RaggedBatchView* ragged, const Tensor* positions,
                             const Tensor* valid_columns, const Tensor* table_rows,
                             std::int32_t batch_size, std::int32_t width,
                             const DeepSeekV41ContextViews& ctx,
                             const ops::StateImageBatchView& state, const Tensor* swa_valid_floor,
                             bool is_kv_readonly_replay, bool skip_compressor,
                             bool pcp_split_active, bool skip_swa_commit,
                             ops::Csa2TempSwaBuffer* deferred_temp_swa_out,
                             Csa2StepSharedState& shared, Tensor& out, WorkspaceArena& ws,
                             const ExecutionView& exec) {
    const auto& tc             = cfg.text;
    const auto& csa2           = tc.csa2;
    const std::int32_t T       = (x_packet != nullptr && x_packet->tokens > 0) ? x_packet->tokens : x.ne[1];
    const std::int32_t D       = static_cast<std::int32_t>(csa2.head_dim);
    const std::int32_t Qr      = static_cast<std::int32_t>(csa2.q_lora_rank);
    const std::int32_t Or      = static_cast<std::int32_t>(csa2.o_lora_rank);
    const std::int32_t Hq_loc  = static_cast<std::int32_t>(csa2.num_attention_heads / rank.tp.size);
    const std::int32_t G_loc   = static_cast<std::int32_t>(csa2.o_groups / rank.tp.size);
    const std::int32_t Kg      = static_cast<std::int32_t>(csa2.group_head_dim());
    const std::uint32_t ratio  = csa2.ratio_for(layer_idx);
    if (T <= 0) { return; }

    auto sc = ws.scope();

    // 1. Q_a + KV projection (fused linear_split or separate), q_norm (-> packet), wq_b, tail-64 RoPE.
    Tensor qr_raw = ws.alloc_tensor(DType::BF16, {Qr, T});
    Tensor kv_raw = ws.alloc_tensor(DType::BF16, {D, T});
    if (lw.wq_a_wkv_fused) {
        const std::array<ops::SplitOutputSlice, 2> slices =
            lw.wq_a_before_wkv
                ? std::array<ops::SplitOutputSlice, 2>{ops::SplitOutputSlice{qr_raw, 0, 0},
                                                       ops::SplitOutputSlice{kv_raw, 0, 0}}
                : std::array<ops::SplitOutputSlice, 2>{ops::SplitOutputSlice{kv_raw, 0, 0},
                                                       ops::SplitOutputSlice{qr_raw, 0, 0}};
        run_proj_linear_split(x, x_packet, lw.wq_a_wkv, slices, ws, exec);
    } else {
        run_proj_linear(x, x_packet, lw.wq_a, qr_raw, ws, exec);
        run_proj_linear(x, x_packet, lw.wkv, kv_raw, ws, exec);
    }

    const auto qr_plan = plan_q_norm_packet(lw, T, T);
    Tensor qr{};
    ops::ActivationPacket qr_pkt{};
    const ops::ActivationPacket* qr_pkt_ptr = nullptr;
    if (qr_plan.packet_bytes > 0U) {
        qr_pkt.opaque_storage = ws.alloc_bytes(qr_plan.packet_bytes, 256U);
        qr_pkt.k              = Qr;
        qr_pkt.tokens         = T;
        if (qr_plan.requires_bf16) {
            qr               = ws.alloc_tensor(DType::BF16, {Qr, T});
            qr_pkt.bf16_view = qr;
        }
        ops::rmsnorm_to_packet(qr_raw, lw.q_norm, qr_plan, qr_pkt, exec,
                               ops::RmsNormOptions{.epsilon = tc.norm_epsilon});
        qr_pkt_ptr = &qr_pkt;
    } else {
        qr = ws.alloc_tensor(DType::BF16, {Qr, T});
        ops::rmsnorm(qr_raw, lw.q_norm, qr, exec, ops::RmsNormOptions{.epsilon = tc.norm_epsilon});
    }

    Tensor q_flat = ws.alloc_tensor(DType::BF16, {Hq_loc * D, T});
    run_proj_linear(qr, qr_pkt_ptr, lw.wq_b, q_flat, ws, exec);
    Tensor q = q_flat.view({D, Hq_loc, T});

    const Tensor pos_1d  = ragged != nullptr ? ragged->positions : positions->view({T});
    const auto rope_spec = make_csa2_rope_spec(cfg, weights, layer_idx, D, false);
    ops::rope(pos_1d, rope_spec, q, exec);

    // 2. SWA Zone-2 prepare: RMSNorm(kv_raw) -> tail-64 RoPE -> quantize into temp_swa.
    const auto& kv_fmt = ctx.layout->kv_format;
    const std::int32_t swa_row_bytes = static_cast<std::int32_t>(kv_fmt.swa_code_row_bytes(D));
    ops::Csa2TempSwaBuffer temp_swa{};
    if (deferred_temp_swa_out != nullptr && deferred_temp_swa_out->data.data != nullptr) {
        temp_swa = *deferred_temp_swa_out;
    } else {
        temp_swa.head_dim = D;
        temp_swa.quant    = kv_fmt.swa_kv_quant;
        temp_swa.data =
            (ragged != nullptr)
                ? ws.alloc_tensor(DType::U8, {swa_row_bytes, T})
                : ws.alloc_tensor(DType::U8, {swa_row_bytes, width, batch_size});
        if (ops::Csa2KvFormat::swa_is_planar(temp_swa.quant)) {
            temp_swa.scales = (ragged != nullptr)
                                  ? ws.alloc_tensor(DType::FP32, {T})
                                  : ws.alloc_tensor(DType::FP32, {width, batch_size});
        }
    }

    if (ragged != nullptr) {
        ops::csa2_swa_prepare(kv_raw, lw.kv_norm, tc.norm_epsilon, rope_spec, *ragged, temp_swa,
                              exec);
    } else {
        ops::csa2_swa_prepare(kv_raw.view({D, width, batch_size}), lw.kv_norm, tc.norm_epsilon,
                              rope_spec, *positions, *valid_columns, temp_swa, exec);
    }

    // 3. Compressor + index key prepare (KV source layers only, skipped on readonly replay or L20 YoCo post-compact).
    // Every PCP rank holds full T tokens, maintaining identical replicated ca_state and contiguous SWA rings.
    if (lw.compressor.present && !skip_compressor && !is_kv_readonly_replay) {
        run_compressor_and_index_keys_impl(cfg, weights, lw.compressor, layer_idx, x, x_packet,
                                           ragged, positions, valid_columns, table_rows, batch_size,
                                           width, ctx, state, is_kv_readonly_replay, ws, exec);
    }
    (void)pcp_split_active;

    // 3b. DCP > 1 Compressed KV-Gather: once per KV source track (L2/L8/L14/L20), gather local
    //     compressed KV pages (codes + scales ONLY) across dcp_group into the reusable zero-copy
    //     unsharded workspace track. Zone-3 main_compressed remains 100% DCP-sharded.
    const bool use_kv_gather =
        (ragged != nullptr && ratio > 0U && rank.dcp.size > 1U && rank.pcp.size == 1U &&
         shared.gathered_kv.enabled && shared.gathered_kv.ratio == static_cast<std::int32_t>(ratio));
    if (use_kv_gather) {
        const std::uint32_t src_layer =
            (layer_idx < csa2.kv_source_for_layer.size())
                ? csa2.kv_source_for_layer[layer_idx]
                : layer_idx;
        if (shared.gathered_kv.active_source != src_layer) {
            auto& gkv             = shared.gathered_kv;
            const auto orig_track = ctx.compressed_binding(cfg, layer_idx);
            {
                auto gsc = ws.scope();
                Tensor packed_send = ws.alloc_tensor(
                    DType::U8,
                    {static_cast<std::int32_t>(gkv.page_kv_stride), gkv.total_local_pages});
                ops::csa2_comp_kv_pack(orig_track, kv_fmt, D, static_cast<std::int32_t>(ratio),
                                       ragged->table_rows, gkv.seq_end_positions, packed_send,
                                       exec);
                group_all_gather(comm.dcp_group, packed_send, gkv.gathered_recv, exec);
            }
            ops::csa2_comp_kv_build_page_table(
                gkv.seq_end_positions, static_cast<std::int32_t>(ratio), kv_fmt.page_tokens,
                gkv.page_kv_stride, gkv.total_local_pages, rank.dcp.size, gkv.gathered_page_table,
                gkv.gathered_table_rows, exec);

            const auto& orig_tr = orig_track.track;
            ops::PagedKvTrackView tr{};
            tr.arena_base            = gkv.gathered_recv.memory_span();
            tr.page_table            = gkv.gathered_page_table;
            tr.residency             = context::TrackResidency::DeviceResident;
            tr.block_tokens          = kv_fmt.page_tokens;
            tr.max_pages_per_seq     = static_cast<std::uint32_t>(gkv.max_full_pages);
            tr.sliding_window_blocks = 0U;
            tr.cp_rank               = 0U;
            tr.cp_size               = 1U;
            tr.num_planes            = kv_fmt.planes_per_group();
            for (std::uint32_t p = 0U; p < tr.num_planes; ++p) {
                tr.planes[p]                    = orig_tr.planes[orig_track.plane_base + p];
                tr.planes[p].layers             = 1U;
                tr.planes[p].layer_stride_bytes = 0U;
                tr.planes[p].offset_bytes       = 0U;
            }
            tr.planes[1].offset_bytes =
                kv_fmt.compressed_kv_only_scale_offset(D, static_cast<std::int32_t>(ratio));
            gkv.binding       = ops::Csa2CompressedTrackBinding{tr, 0U, 0U};
            gkv.active_source = src_layer;
        }
    }

    // 3c. DCP > 1 Sparse Selected-Slot KV-Gather (batched decode, O(top_k) in context length L):
    //     Runs after run_indexer_impl once per index source group (L2/L8/L14/L20/L24/L28/L32/L36).
    const bool use_sparse_kv_gather =
        (ragged == nullptr && ratio > 0U && rank.dcp.size > 1U && rank.pcp.size == 1U &&
         shared.sparse_kv.enabled && layer_idx < 64U &&
         ((shared.sparse_kv.layer_mask >> layer_idx) & 1ULL) != 0ULL);

    // 4. Sparse Indexer (8 index source layers; reuse shared.index_sel on non-source compressed layers).
    if (lw.indexer.present) {
        run_indexer_impl(cfg, weights, lw.indexer, layer_idx, rank, comm, x, x_packet, qr,
                         qr_pkt_ptr, ragged, positions, valid_columns, table_rows, batch_size,
                         width, ctx, /*keep_global_topk=*/(use_kv_gather || use_sparse_kv_gather),
                         shared, ws, exec);
    }

    if (use_sparse_kv_gather && shared.has_index_sel) {
        const std::uint32_t idx_src =
            (layer_idx < csa2.index_source_for_layer.size())
                ? csa2.index_source_for_layer[layer_idx]
                : layer_idx;
        if (shared.sparse_kv.active_index_source != idx_src) {
            auto& gskv                 = shared.sparse_kv;
            const auto orig_track      = ctx.compressed_binding(cfg, layer_idx);
            const std::uint32_t spp    = kv_fmt.page_tokens / static_cast<std::uint32_t>(ratio);
            const std::int32_t p_tok   = gskv.top_k / static_cast<std::int32_t>(spp);
            const std::size_t stride   =
                kv_fmt.compressed_kv_only_page_stride(D, static_cast<std::int32_t>(ratio));
            const std::int32_t tot_p   = T * p_tok;
            const std::size_t packed_b = static_cast<std::size_t>(tot_p) * stride;
            auto packed_span           = gskv.packed_kv_raw.memory_span().subspan(0U, packed_b);
            Tensor packed_u8(packed_span, DType::U8, {static_cast<std::int32_t>(stride), tot_p});
            Tensor packed_i32(packed_span, DType::I32,
                              {static_cast<std::int32_t>(packed_b / sizeof(std::int32_t))});
            const std::int32_t seq_p   = width * p_tok;
            Tensor pt_view(
                gskv.gathered_page_table.memory_span().subspan(
                    0U, static_cast<std::size_t>(seq_p) * static_cast<std::size_t>(batch_size) *
                            sizeof(std::int32_t)),
                DType::I32, {seq_p, batch_size});

            ops::csa2_comp_kv_pack_sparse(orig_track, kv_fmt, D, static_cast<std::int32_t>(ratio),
                                          *table_rows, shared.index_sel.slot_ids,
                                          shared.index_sel.slot_counts, batch_size, width,
                                          packed_u8, gskv.remapped_slot_ids, pt_view,
                                          gskv.gathered_table_rows, exec);
            group_all_reduce_sum(comm.dcp_group, packed_i32, exec);

            const auto& orig_tr = orig_track.track;
            ops::PagedKvTrackView tr{};
            tr.arena_base            = packed_span;
            tr.page_table            = pt_view;
            tr.residency             = context::TrackResidency::DeviceResident;
            tr.block_tokens          = kv_fmt.page_tokens;
            tr.max_pages_per_seq     = static_cast<std::uint32_t>(seq_p);
            tr.sliding_window_blocks = 0U;
            tr.cp_rank               = 0U;
            tr.cp_size               = 1U;
            tr.num_planes            = kv_fmt.planes_per_group();
            for (std::uint32_t p = 0U; p < tr.num_planes; ++p) {
                tr.planes[p]                    = orig_tr.planes[orig_track.plane_base + p];
                tr.planes[p].layers             = 1U;
                tr.planes[p].layer_stride_bytes = 0U;
                tr.planes[p].offset_bytes       = 0U;
            }
            tr.planes[1].offset_bytes =
                kv_fmt.compressed_kv_only_scale_offset(D, static_cast<std::int32_t>(ratio));
            gskv.binding               = ops::Csa2CompressedTrackBinding{tr, 0U, 0U};
            gskv.remapped_sel          = shared.index_sel;
            gskv.remapped_sel.slot_ids = gskv.remapped_slot_ids;
            gskv.active_index_source   = idx_src;
        }
    }

    // 5. CSA2 Attention (SWA + Compressed Top-K + attn_sink + epilogue inverse RoPE).
    const auto before_swa = ctx.swa_view(cfg, layer_idx, state);
    ops::Csa2CompressedTrackBinding comp_track{};
    const ops::Csa2CompressedTrackBinding* comp_track_ptr = nullptr;
    const ops::Csa2IndexerSelection* sel_ptr              = nullptr;
    if (ratio > 0U) {
        if (use_kv_gather) {
            comp_track = shared.gathered_kv.binding;
            sel_ptr    = &shared.index_sel;
        } else if (use_sparse_kv_gather && shared.has_index_sel) {
            comp_track = shared.sparse_kv.binding;
            sel_ptr    = &shared.sparse_kv.remapped_sel;
        } else {
            comp_track = ctx.compressed_binding(cfg, layer_idx);
            sel_ptr    = &shared.index_sel;
        }
        comp_track_ptr = &comp_track;
    }

    const auto inv_rope_spec = make_csa2_rope_spec(cfg, weights, layer_idx, D, true);
    const auto wo_a_plan =
        plan_wo_a_packet(cfg, lw.wo_a, static_cast<std::uint32_t>(G_loc), T, T);

    Tensor o_grouped_in{};
    ops::ActivationPacket wo_a_pkt{};
    bool use_fused_wo_a_pkt = false;

    const bool use_local_q_sparse = (use_sparse_kv_gather && shared.has_index_sel);
    if (comp_track_ptr == nullptr || use_kv_gather || use_local_q_sparse ||
        (rank.dcp.size == 1U && rank.pcp.size == 1U)) {
        ops::Csa2SwaRingStateView effective_swa = before_swa;
        if (rank.dcp.size > 1U) {
            if (shared.gathered_swa_enc.enabled &&
                layer_idx >= shared.gathered_swa_enc.layer_begin &&
                layer_idx < shared.gathered_swa_enc.layer_end) {
                effective_swa           = shared.gathered_swa_enc.view;
                effective_swa.layer_idx = layer_idx - shared.gathered_swa_enc.layer_begin;
            } else if (shared.gathered_swa_dec.enabled &&
                       layer_idx >= shared.gathered_swa_dec.layer_begin &&
                       layer_idx < shared.gathered_swa_dec.layer_end) {
                effective_swa           = shared.gathered_swa_dec.view;
                effective_swa.layer_idx = layer_idx - shared.gathered_swa_dec.layer_begin;
            } else {
                effective_swa = gather_dcp_swa_ring(before_swa, kv_fmt, comm.dcp_group, ws, exec);
            }
        }
        const auto geom = make_csa2_geometry(
            cfg, layer_idx, static_cast<std::uint32_t>(Hq_loc),
            static_cast<std::uint32_t>(effective_swa.swa_ring_slots));
        ops::Csa2AttentionOptions aopts{};
        aopts.attn_sink       = &lw.attn_sink;
        aopts.swa_valid_floor = swa_valid_floor;
        aopts.inverse_rope    = &inv_rope_spec;

        Tensor o_buf{};
        if (wo_a_plan.packet_bytes > 0U && !wo_a_plan.requires_bf16) {
            wo_a_pkt.opaque_storage      = ws.alloc_bytes(wo_a_plan.packet_bytes);
            wo_a_pkt.opaque_encoding_tag = wo_a_plan.opaque_encoding_tag;
            wo_a_pkt.k                   = Kg;
            wo_a_pkt.tokens              = G_loc * T;
            aopts.out_plan               = &wo_a_plan;
            aopts.out_packet             = &wo_a_pkt;
            use_fused_wo_a_pkt           = true;
        } else {
            o_buf = (ragged != nullptr)
                        ? ws.alloc_tensor(DType::BF16, {D, Hq_loc, T})
                        : ws.alloc_tensor(DType::BF16, {D, Hq_loc, width, batch_size});
        }

        if (ragged != nullptr) {
            ops::RaggedBatchView attn_batch = *ragged;
            if (use_kv_gather) { attn_batch.table_rows = shared.gathered_kv.gathered_table_rows; }
            ops::csa2_attention(q, effective_swa, temp_swa, comp_track_ptr, sel_ptr, attn_batch,
                                geom, ctx.layout->kv_format, ws, o_buf, exec, aopts);
        } else {
            const Tensor& eff_rows =
                use_local_q_sparse ? shared.sparse_kv.gathered_table_rows : *table_rows;
            ops::csa2_attention(q.view({D, Hq_loc, width, batch_size}), effective_swa, temp_swa,
                                comp_track_ptr, sel_ptr, *positions, *valid_columns, eff_rows,
                                geom, ctx.layout->kv_format, ws, o_buf, exec, aopts);
        }
        if (!use_fused_wo_a_pkt) { o_grouped_in = o_buf.view({Kg, G_loc, T}); }
    } else if (rank.dcp.size > 1U) {
        // DCP > 1 compressed layers (L2..39):
        //   AllGather Q across dcp_group -> CSA2 attn with lse_out + inverse_rope
        //   -> pack O+LSE -> AllToAll -> attention_lse_merge_packed -> [Kg, G_loc, T].
        const std::int32_t dcp = static_cast<std::int32_t>(rank.dcp.size);
        const std::int32_t Hq_dcp = Hq_loc * dcp;
        const auto geom = make_csa2_geometry(cfg, layer_idx, static_cast<std::uint32_t>(Hq_dcp),
                                             ctx.layout->swa_ring_slots);

        Tensor q_gathered = ws.alloc_tensor(DType::BF16, {Hq_loc * D, T, dcp});
        group_all_gather(comm.dcp_group, q_flat, q_gathered, exec);
        Tensor q_dcp_flat = ws.alloc_tensor(DType::BF16, {Hq_dcp * D, T});
        ops::concat_outer_to_inner(q_gathered, q_dcp_flat, exec);

        Tensor o_partial =
            (ragged != nullptr)
                ? ws.alloc_tensor(DType::BF16, {D, Hq_dcp, T})
                : ws.alloc_tensor(DType::BF16, {D, Hq_dcp, width, batch_size});
        Tensor lse_partial =
            (ragged != nullptr)
                ? ws.alloc_tensor(DType::FP32, {Hq_dcp, T})
                : ws.alloc_tensor(DType::FP32, {Hq_dcp, width, batch_size});

        ops::Csa2AttentionOptions aopts{};
        aopts.attn_sink       = (rank.kv_cp.rank == 0U) ? &lw.attn_sink_dcp : nullptr;
        aopts.swa_valid_floor = swa_valid_floor;
        aopts.lse_out         = &lse_partial;
        aopts.inverse_rope    = &inv_rope_spec;

        if (ragged != nullptr) {
            ops::csa2_attention(q_dcp_flat.view({D, Hq_dcp, T}), before_swa, temp_swa,
                                comp_track_ptr, sel_ptr, *ragged, geom, ctx.layout->kv_format, ws,
                                o_partial, exec, aopts);
        } else {
            ops::csa2_attention(q_dcp_flat.view({D, Hq_dcp, width, batch_size}), before_swa,
                                temp_swa, comp_track_ptr, sel_ptr, *positions, *valid_columns,
                                *table_rows, geom, ctx.layout->kv_format, ws, o_partial, exec,
                                aopts);
        }

        const auto packed_layout = ops::plan_attention_cp_packed_layout(D, Hq_loc, T, dcp);
        Tensor packed_send =
            ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(packed_layout.total_bytes)});
        Tensor packed_recv =
            ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(packed_layout.total_bytes)});
        ops::attention_cp_pack_o_lse(o_partial.view({D, Hq_dcp, T}), lse_partial.view({Hq_dcp, T}),
                                     ops::AttentionCpSplitAxis::Heads, dcp, packed_send, exec);
        group_all_to_all(comm.dcp_group, packed_send, packed_recv, packed_layout.peer_stride_bytes,
                         exec);

        Tensor o_merged = ws.alloc_tensor(DType::BF16, {D, Hq_loc, T});
        ops::attention_lse_merge_packed(packed_recv, dcp, o_merged, exec);
        o_grouped_in = o_merged.view({Kg, G_loc, T});
    } else {
        // PCP > 1, DCP == 1, compressed layer (L2..39):
        //   - pcp.rank == 0 attends full contiguous SWA + attn_sink + local compressed pages.
        //   - pcp.rank > 0 skips SWA (swa_valid_floor = 0x3fffffff) and attn_sink (= nullptr),
        //     attending ONLY its disjoint compressed pages.
        //   - AllGather packed O+LSE across pcp_group -> attention_lse_merge_packed counts every
        //     SWA key, compressed page, and sink EXACTLY ONCE.
        const std::int32_t pcp = static_cast<std::int32_t>(rank.pcp.size);
        const auto geom = make_csa2_geometry(cfg, layer_idx, static_cast<std::uint32_t>(Hq_loc),
                                             ctx.layout->swa_ring_slots);
        Tensor o_partial =
            (ragged != nullptr)
                ? ws.alloc_tensor(DType::BF16, {D, Hq_loc, T})
                : ws.alloc_tensor(DType::BF16, {D, Hq_loc, width, batch_size});
        Tensor lse_partial =
            (ragged != nullptr)
                ? ws.alloc_tensor(DType::FP32, {Hq_loc, T})
                : ws.alloc_tensor(DType::FP32, {Hq_loc, width, batch_size});

        const std::int32_t num_seqs = ragged != nullptr ? ragged->num_seqs : batch_size;
        Tensor skip_floor{};
        ops::Csa2AttentionOptions aopts{};
        if (rank.pcp.rank == 0U) {
            aopts.attn_sink       = &lw.attn_sink;
            aopts.swa_valid_floor = swa_valid_floor;
        } else {
            if (comm.pcp_skip_swa_floor.data == nullptr || comm.pcp_skip_swa_floor.ne[0] < num_seqs) {
                throw std::logic_error(
                    "deepseek_v41: PCP > 1 rank > 0 requires resident pcp_skip_swa_floor buffer");
            }
            skip_floor            = comm.pcp_skip_swa_floor.slice(0, 0, num_seqs);
            aopts.attn_sink       = nullptr;
            aopts.swa_valid_floor = &skip_floor;
        }
        aopts.lse_out      = &lse_partial;
        aopts.inverse_rope = &inv_rope_spec;

        if (ragged != nullptr) {
            ops::csa2_attention(q, before_swa, temp_swa, comp_track_ptr, sel_ptr, *ragged, geom,
                                ctx.layout->kv_format, ws, o_partial, exec, aopts);
        } else {
            ops::csa2_attention(q.view({D, Hq_loc, width, batch_size}), before_swa, temp_swa,
                                comp_track_ptr, sel_ptr, *positions, *valid_columns, *table_rows,
                                geom, ctx.layout->kv_format, ws, o_partial, exec, aopts);
        }

        const auto packed_layout = ops::plan_attention_cp_packed_layout(D, Hq_loc, T, 1);
        Tensor packed_send =
            ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(packed_layout.peer_stride_bytes)});
        Tensor packed_recv = ws.alloc_tensor(
            DType::U8, {static_cast<std::int32_t>(packed_layout.peer_stride_bytes *
                                                  static_cast<std::size_t>(pcp))});
        ops::attention_cp_pack_o_lse(o_partial.view({D, Hq_loc, T}), lse_partial.view({Hq_loc, T}),
                                     ops::AttentionCpSplitAxis::Tokens, 1, packed_send, exec);
        group_all_gather(comm.pcp_group, packed_send, packed_recv, exec);

        Tensor o_merged = ws.alloc_tensor(DType::BF16, {D, Hq_loc, T});
        ops::attention_lse_merge_packed(packed_recv, pcp, o_merged, exec);
        o_grouped_in = o_merged.view({Kg, G_loc, T});
    }

    // 6. SWA Zone-3 commit (skipped on SpeculativeVerify W > 1 where deferred_temp_swa_out is set).
    if (deferred_temp_swa_out == nullptr && !skip_swa_commit) {
        if (ragged != nullptr) {
            ops::csa2_swa_commit(before_swa, temp_swa, *ragged, before_swa, exec);
        } else {
            ops::csa2_swa_commit(before_swa, temp_swa, *positions, *valid_columns, Tensor{},
                                 before_swa, exec);
        }
    }

    // 7. Block-diagonal wo_a [G_loc, Or, Kg] -> wo_b [H, G_loc * Or] -> TP AllReduce.
    Tensor o_mid = ws.alloc_tensor(DType::BF16, {Or, G_loc, T});
    if (use_fused_wo_a_pkt) {
        ops::grouped_linear(wo_a_pkt, lw.wo_a.weight, o_mid, lw.wo_a.policy, ws, exec);
    } else {
        ops::grouped_linear(o_grouped_in, lw.wo_a.weight, o_mid, lw.wo_a.policy, ws, exec);
    }

    ops::linear(o_mid.view({G_loc * Or, T}), lw.wo_b.weight, out, lw.wo_b.policy, ws, exec);
    group_all_reduce_sum(comm.tp_group, out, exec);
}

} // namespace

ops::RopeSpec make_csa2_rope_spec(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                                  std::uint32_t layer_idx, std::int32_t dim,
                                  bool inverse) noexcept {
    const auto& tc        = cfg.text;
    const std::int32_t rd = static_cast<std::int32_t>(tc.csa2.rope_head_dim);
    ops::RopeSpec spec{};
    spec.layout        = ops::RopeLayout::Interleaved;
    spec.rotary_dim    = rd;
    spec.rotary_offset = dim - rd;
    spec.inverse       = inverse;
    if (tc.csa2.uses_compressed_rope(layer_idx)) {
        spec.theta    = tc.rope.compress_rope_theta;
        spec.inv_freq = &weights.compress_rope_inv_freq;
    } else {
        spec.theta    = tc.rope.rope_theta;
        spec.inv_freq = nullptr;
    }
    return spec;
}

ops::RopeSpec make_dspark_rope_spec(const DeepSeekV41Config& cfg, std::int32_t dim,
                                    bool inverse) noexcept {
    const std::int32_t rd = static_cast<std::int32_t>(cfg.text.csa2.rope_head_dim);
    ops::RopeSpec spec{};
    spec.layout        = ops::RopeLayout::Interleaved;
    spec.rotary_dim    = rd;
    spec.rotary_offset = dim - rd;
    spec.theta         = cfg.text.rope.rope_theta;
    spec.inv_freq      = nullptr;
    spec.inverse       = inverse;
    return spec;
}

ops::Csa2Geometry make_csa2_geometry(const DeepSeekV41Config& cfg, std::uint32_t layer_idx,
                                     std::uint32_t local_heads,
                                     std::uint32_t swa_ring_slots) noexcept {
    const auto& csa2      = cfg.text.csa2;
    const std::uint32_t r = csa2.ratio_for(layer_idx);
    const bool has_cands  = (r > 0U && csa2.candidate_topk_blocks > 0U &&
                             csa2.candidate_block_size > 0U &&
                             layer_idx >= csa2.candidate_source_layer);
    ops::Csa2Geometry geom{};
    geom.query_heads           = static_cast<std::int32_t>(local_heads);
    geom.head_dim              = static_cast<std::int32_t>(csa2.head_dim);
    geom.rope_dim              = static_cast<std::int32_t>(csa2.rope_head_dim);
    geom.window_size           = static_cast<std::int32_t>(csa2.window_size);
    geom.swa_ring_slots        = static_cast<std::int32_t>(swa_ring_slots);
    geom.compress_ratio        = static_cast<std::int32_t>(r);
    geom.index_heads           = static_cast<std::int32_t>(csa2.index_n_heads);
    geom.index_dim             = static_cast<std::int32_t>(csa2.index_head_dim);
    geom.index_topk            = static_cast<std::int32_t>(csa2.index_topk);
    geom.candidate_topk_blocks = has_cands ? static_cast<std::int32_t>(csa2.candidate_topk_blocks) : 0;
    geom.candidate_block_size  = has_cands ? static_cast<std::int32_t>(csa2.candidate_block_size) : 0;
    return geom;
}

ops::Csa2Geometry make_dspark_geometry(const DeepSeekV41Config& cfg, std::uint32_t local_heads,
                                       std::uint32_t swa_ring_slots) noexcept {
    const auto& csa2 = cfg.text.csa2;
    ops::Csa2Geometry geom{};
    geom.query_heads           = static_cast<std::int32_t>(local_heads);
    geom.head_dim              = static_cast<std::int32_t>(csa2.head_dim);
    geom.rope_dim              = static_cast<std::int32_t>(csa2.rope_head_dim);
    geom.window_size           = static_cast<std::int32_t>(csa2.window_size);
    geom.swa_ring_slots        = static_cast<std::int32_t>(swa_ring_slots);
    geom.compress_ratio        = 0;
    geom.index_heads           = 0;
    geom.index_dim             = 0;
    geom.index_topk            = 0;
    geom.candidate_topk_blocks = 0;
    geom.candidate_block_size  = 0;
    return geom;
}

ops::Csa2SwaRingStateView gather_dcp_swa_ring(const ops::Csa2SwaRingStateView& before_swa,
                                              const ops::Csa2KvFormat& kv_fmt,
                                              comm::CollectiveGroup* dcp_group, WorkspaceArena& ws,
                                              const ExecutionView& exec) {
    if (before_swa.cp_size <= 1U) { return before_swa; }
    const std::int32_t dcp = static_cast<std::int32_t>(before_swa.cp_size);
    const std::int32_t B   = before_swa.state.num_seqs;
    const std::int32_t local_slots = static_cast<std::int32_t>(
        (static_cast<std::uint64_t>(before_swa.swa_ring_slots) + before_swa.cp_size - 1U) /
        before_swa.cp_size);
    const std::int32_t full_slots = dcp * local_slots;
    const std::size_t local_bytes = kv_fmt.swa_layer_bytes(before_swa.head_dim, local_slots);
    const std::size_t full_bytes  = kv_fmt.swa_layer_bytes(before_swa.head_dim, full_slots);
    const std::size_t seq_stride  = (full_bytes + 255ULL) & ~255ULL;

    Tensor unpacked_rings =
        ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(seq_stride), B});
    Tensor unpacked_offsets = ws.alloc_tensor(DType::I64, {B});
    {
        auto gsc = ws.scope();
        Tensor packed_send =
            ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B});
        Tensor packed_recv =
            ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B, dcp});
        ops::csa2_swa_ring_pack(before_swa, packed_send, exec);
        group_all_gather(dcp_group, packed_send, packed_recv, exec);
        ops::csa2_swa_ring_unpack_interleave(packed_recv, before_swa, seq_stride, unpacked_rings,
                                             unpacked_offsets, exec);
    }

    ops::Csa2SwaRingStateView gathered{};
    gathered.state.arena_base  = unpacked_rings.memory_span();
    gathered.state.src_offsets = unpacked_offsets;
    gathered.state.dst_offsets = unpacked_offsets;
    gathered.state.image_bytes = seq_stride;
    gathered.state.num_seqs    = B;
    gathered.swa_field         = ops::StateFieldSlice{
        .offset_bytes       = 0U,
        .layer_stride_bytes = seq_stride,
        .per_layer_bytes    = full_bytes,
        .layers             = 1U,
    };
    gathered.layer_idx      = 0U;
    gathered.cp_rank        = 0U;
    gathered.cp_size        = 1U;
    gathered.swa_ring_slots = full_slots;
    gathered.head_dim       = before_swa.head_dim;
    gathered.quant          = before_swa.quant;
    return gathered;
}

void reserve_dcp_swa_ring_gather(SizingArena& sa, const ops::Csa2KvFormat& kv_fmt,
                                 std::int32_t head_dim, std::uint32_t swa_ring_slots,
                                 std::uint32_t dcp_size, std::int32_t max_batch) {
    if (dcp_size <= 1U) { return; }
    const std::int32_t dcp = static_cast<std::int32_t>(dcp_size);
    const std::int32_t B   = std::max(1, max_batch);
    const std::int32_t local_slots =
        static_cast<std::int32_t>((static_cast<std::uint64_t>(swa_ring_slots) + dcp_size - 1U) /
                                  dcp_size);
    const std::int32_t full_slots = dcp * local_slots;
    const std::size_t local_bytes = kv_fmt.swa_layer_bytes(head_dim, local_slots);
    const std::size_t full_bytes  = kv_fmt.swa_layer_bytes(head_dim, full_slots);
    const std::size_t seq_stride  = (full_bytes + 255ULL) & ~255ULL;

    (void)sa.alloc_tensor(DType::U8, {static_cast<std::int32_t>(seq_stride), B});
    (void)sa.alloc_tensor(DType::I64, {B});
    {
        auto gsc = sa.scope();
        (void)sa.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B});
        (void)sa.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B, dcp});
    }
}

Csa2GatheredSwaWorkspace gather_dcp_swa_ring_view_range(
    const ops::Csa2SwaRingStateView& before_swa, std::uint32_t layer_begin,
    std::uint32_t num_layers, const ops::Csa2KvFormat& kv_fmt, comm::CollectiveGroup* dcp_group,
    WorkspaceArena& ws, const ExecutionView& exec) {
    Csa2GatheredSwaWorkspace out{};
    if (dcp_group == nullptr || before_swa.cp_size <= 1U || before_swa.state.num_seqs <= 0 ||
        num_layers == 0U) {
        return out;
    }

    const std::int32_t dcp         = static_cast<std::int32_t>(before_swa.cp_size);
    const std::int32_t B           = before_swa.state.num_seqs;
    const std::int32_t local_slots = static_cast<std::int32_t>(
        (static_cast<std::uint64_t>(before_swa.swa_ring_slots) + before_swa.cp_size - 1U) /
        before_swa.cp_size);
    const std::int32_t full_slots = dcp * local_slots;
    const std::size_t local_bytes = kv_fmt.swa_layer_bytes(before_swa.head_dim, local_slots);
    const std::size_t full_bytes  = kv_fmt.swa_layer_bytes(before_swa.head_dim, full_slots);
    const std::size_t seq_stride  = (full_bytes + 255ULL) & ~255ULL;

    out.unpacked_rings =
        (num_layers == 1U)
            ? ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(seq_stride), B})
            : ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(seq_stride),
                                          static_cast<std::int32_t>(num_layers), B});
    out.unpacked_offsets = ws.alloc_tensor(DType::I64, {B});
    {
        auto gsc = ws.scope();
        Tensor packed_send =
            (num_layers == 1U)
                ? ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B})
                : ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B,
                                              static_cast<std::int32_t>(num_layers)});
        Tensor packed_recv =
            (num_layers == 1U)
                ? ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B, dcp})
                : ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B,
                                              static_cast<std::int32_t>(num_layers), dcp});
        ops::csa2_swa_ring_pack(before_swa, packed_send, exec, num_layers);
        group_all_gather(dcp_group, packed_send, packed_recv, exec);
        ops::csa2_swa_ring_unpack_interleave(packed_recv, before_swa, seq_stride,
                                             out.unpacked_rings, out.unpacked_offsets, exec,
                                             num_layers);
    }

    ops::Csa2SwaRingStateView gathered{};
    gathered.state.arena_base  = out.unpacked_rings.memory_span();
    gathered.state.src_offsets = out.unpacked_offsets;
    gathered.state.dst_offsets = out.unpacked_offsets;
    gathered.state.image_bytes = static_cast<std::size_t>(num_layers) * seq_stride;
    gathered.state.num_seqs    = B;
    gathered.swa_field         = ops::StateFieldSlice{
        .offset_bytes       = 0U,
        .layer_stride_bytes = seq_stride,
        .per_layer_bytes    = full_bytes,
        .layers             = num_layers,
    };
    gathered.layer_idx      = 0U;
    gathered.cp_rank        = 0U;
    gathered.cp_size        = 1U;
    gathered.swa_ring_slots = full_slots;
    gathered.head_dim       = before_swa.head_dim;
    gathered.quant          = before_swa.quant;

    out.enabled     = true;
    out.layer_begin = layer_begin;
    out.layer_end   = layer_begin + num_layers;
    out.view        = gathered;
    return out;
}

Csa2GatheredSwaWorkspace gather_dcp_swa_ring_range(
    const DeepSeekV41Config& cfg, const DeepSeekV41ContextViews& ctx,
    const ops::StateImageBatchView& state, std::uint32_t begin_layer, std::uint32_t end_layer,
    comm::CollectiveGroup* dcp_group, WorkspaceArena& ws, const ExecutionView& exec) {
    Csa2GatheredSwaWorkspace out{};
    if (ctx.layout == nullptr || dcp_group == nullptr || ctx.layout->dcp_size <= 1U ||
        state.num_seqs <= 0 || begin_layer >= end_layer) {
        return out;
    }
    const auto& layout            = *ctx.layout;
    const std::uint32_t dec_start = cfg.text.csa2.decoder_start_layer;
    const bool is_enc             = (begin_layer < dec_start);
    if (is_enc && end_layer > dec_start) { return out; }
    const std::uint32_t field_idx =
        is_enc ? layout.encoder_swa_field_idx : layout.decoder_swa_field_idx;
    if (field_idx == UINT32_MAX) { return out; }
    const std::uint32_t field_beg = is_enc ? layout.encoder_layer_begin : layout.decoder_layer_begin;
    const std::uint32_t field_end = is_enc ? layout.encoder_layer_end : layout.decoder_layer_end;
    const std::uint32_t lb        = std::max(begin_layer, field_beg);
    const std::uint32_t le        = std::min(end_layer, field_end);
    if (lb >= le) { return out; }

    const std::uint32_t num_layers = le - lb;
    const auto before_swa          = ctx.swa_view(cfg, lb, state);
    return gather_dcp_swa_ring_view_range(before_swa, lb, num_layers, layout.kv_format, dcp_group,
                                          ws, exec);
}

void reserve_dcp_swa_ring_range(SizingArena& sa, const ops::Csa2KvFormat& kv_fmt,
                                std::int32_t head_dim, std::uint32_t swa_ring_slots,
                                std::uint32_t dcp_size, std::uint32_t num_layers,
                                std::int32_t max_batch) {
    if (dcp_size <= 1U || num_layers == 0U) { return; }
    const std::int32_t dcp = static_cast<std::int32_t>(dcp_size);
    const std::int32_t B   = std::max(1, max_batch);
    const std::int32_t local_slots =
        static_cast<std::int32_t>((static_cast<std::uint64_t>(swa_ring_slots) + dcp_size - 1U) /
                                  dcp_size);
    const std::int32_t full_slots = dcp * local_slots;
    const std::size_t local_bytes = kv_fmt.swa_layer_bytes(head_dim, local_slots);
    const std::size_t full_bytes  = kv_fmt.swa_layer_bytes(head_dim, full_slots);
    const std::size_t seq_stride  = (full_bytes + 255ULL) & ~255ULL;

    (void)sa.alloc_tensor(DType::U8, {static_cast<std::int32_t>(seq_stride),
                                      static_cast<std::int32_t>(num_layers), B});
    (void)sa.alloc_tensor(DType::I64, {B});
    {
        auto gsc = sa.scope();
        (void)sa.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B,
                                          static_cast<std::int32_t>(num_layers)});
        (void)sa.alloc_tensor(DType::U8, {static_cast<std::int32_t>(local_bytes), B,
                                          static_cast<std::int32_t>(num_layers), dcp});
    }
}

void plan_dcp_sparse_kv_gather_batched(const DeepSeekV41Config& cfg,
                                       const DeepSeekV41ContextLayout& ctx_layout,
                                       const DeepSeekV41Weights& weights,
                                       const model::RankIdentity& rank, std::uint32_t begin_layer,
                                       std::uint32_t end_layer, std::int32_t batch_size,
                                       std::int32_t width, Csa2SparseGatheredKvWorkspace& out,
                                       WorkspaceArena& ws) {
    out = {};
    if (rank.dcp.size <= 1U || rank.pcp.size != 1U || batch_size <= 0 || width <= 0 ||
        begin_layer >= end_layer) {
        return;
    }
    const auto& csa2      = cfg.text.csa2;
    const auto& kv_fmt    = ctx_layout.kv_format;
    const std::int32_t D  = static_cast<std::int32_t>(csa2.head_dim);
    const std::int32_t K  = static_cast<std::int32_t>(csa2.index_topk);
    const std::int32_t T  = batch_size * width;
    const std::uint32_t dcp = rank.dcp.size;
    if (K <= 0 || kv_fmt.page_tokens == 0U) { return; }

    const std::int32_t Hq_loc =
        static_cast<std::int32_t>(csa2.num_attention_heads / rank.tp.size);
    const std::int32_t local_swa_slots =
        static_cast<std::int32_t>((static_cast<std::uint64_t>(ctx_layout.swa_ring_slots) + dcp - 1U) /
                                  dcp);
    const std::size_t local_swa_bytes = kv_fmt.swa_layer_bytes(D, local_swa_slots);

    std::uint64_t mask             = 0ULL;
    std::size_t max_packed_bytes   = 0U;
    std::int32_t max_pages_per_tok = 0;

    // Evaluate wire-volume crossover per index source group inside [begin_layer, end_layer).
    const std::uint32_t limit =
        std::min<std::uint32_t>(end_layer, std::min<std::uint32_t>(64U, weights.layers.size()));
    for (std::uint32_t l = begin_layer; l < limit; ++l) {
        const auto& lw = weights.layers[l];
        if (!lw.loaded || lw.kv_bridge_only) { continue; }
        const std::uint32_t r = csa2.ratio_for(l);
        if (r == 0U || (kv_fmt.page_tokens % r) != 0U) { continue; }
        const std::uint32_t spp = kv_fmt.page_tokens / r;
        if (!std::has_single_bit(spp) || (static_cast<std::uint32_t>(K) % spp) != 0U) { continue; }

        const std::uint32_t idx_src =
            (l < csa2.index_source_for_layer.size()) ? csa2.index_source_for_layer[l] : l;
        // Require the index source itself to execute inside this segment so index_sel is fresh.
        if (idx_src < begin_layer || idx_src >= limit || !weights.layers[idx_src].indexer.present) {
            continue;
        }
        // Only evaluate each index source group once.
        if (l != idx_src) { continue; }

        std::uint64_t group_bits = 0ULL;
        std::size_t consumers    = 0U;
        for (std::uint32_t ll = idx_src; ll < limit; ++ll) {
            const auto& clw = weights.layers[ll];
            if (!clw.loaded || clw.kv_bridge_only) { continue; }
            if (csa2.ratio_for(ll) != r) { continue; }
            const std::uint32_t csrc =
                (ll < csa2.index_source_for_layer.size()) ? csa2.index_source_for_layer[ll] : ll;
            if (csrc == idx_src) {
                group_bits |= (1ULL << ll);
                ++consumers;
            }
        }
        if (consumers == 0U) { continue; }

        const std::int32_t pages_per_tok = K / static_cast<std::int32_t>(spp);
        const std::size_t stride =
            kv_fmt.compressed_kv_only_page_stride(D, static_cast<std::int32_t>(r));
        if (stride == 0U || (stride & 255U) != 0U) { continue; }
        const std::size_t packed_bytes =
            static_cast<std::size_t>(T) * static_cast<std::size_t>(pages_per_tok) * stride;

        // Per-rank RoCE wire volume:
        //   Sparse KV: 1x AllReduce(I32, packed_bytes) + consumers x SWA AllGather share
        //   Q/O exch:  consumers x (AllGather(Q) + AllToAll(O+LSE))
        const std::size_t ar_wire_bytes =
            (packed_bytes * static_cast<std::size_t>(2U * (dcp - 1U))) /
            static_cast<std::size_t>(dcp);
        const std::size_t swa_wire_bytes =
            consumers * static_cast<std::size_t>(batch_size) * local_swa_bytes *
            static_cast<std::size_t>(dcp - 1U);
        const std::size_t qo_wire_bytes =
            consumers * static_cast<std::size_t>(T) * static_cast<std::size_t>(Hq_loc) *
            (static_cast<std::size_t>(D) * 4U + sizeof(float)) *
            static_cast<std::size_t>(dcp - 1U);

        if (ar_wire_bytes + swa_wire_bytes < qo_wire_bytes) {
            mask |= group_bits;
            max_packed_bytes  = std::max(max_packed_bytes, packed_bytes);
            max_pages_per_tok = std::max(max_pages_per_tok, pages_per_tok);
        }
    }

    if (mask == 0ULL || max_packed_bytes == 0U || max_pages_per_tok <= 0) { return; }

    out.enabled             = true;
    out.layer_mask          = mask;
    out.active_index_source = UINT32_MAX;
    out.batch_size          = batch_size;
    out.width               = width;
    out.top_k               = K;
    out.max_pages_per_tok   = max_pages_per_tok;
    out.packed_kv_raw =
        Tensor(ws.alloc_bytes(max_packed_bytes, 256U), DType::U8,
               {static_cast<std::int32_t>(max_packed_bytes)});
    out.remapped_slot_ids   = ws.alloc_tensor(DType::I32, {K, width, batch_size});
    out.gathered_page_table = ws.alloc_tensor(DType::I32, {width * max_pages_per_tok, batch_size});
    out.gathered_table_rows = ws.alloc_tensor(DType::I32, {batch_size});
}

void reserve_dcp_sparse_kv_gather_batched(SizingArena& sa, const DeepSeekV41Config& cfg,
                                          const DeepSeekV41ContextLayout& ctx_layout,
                                          const model::RankIdentity& rank, std::int32_t max_batch,
                                          std::int32_t max_batched_w) {
    if (rank.dcp.size <= 1U || rank.pcp.size != 1U || max_batch <= 0 || max_batched_w <= 0) {
        return;
    }
    const auto& csa2      = cfg.text.csa2;
    const auto& kv_fmt    = ctx_layout.kv_format;
    const std::int32_t D  = static_cast<std::int32_t>(csa2.head_dim);
    const std::int32_t K  = static_cast<std::int32_t>(csa2.index_topk);
    const std::int32_t T  = max_batch * max_batched_w;
    if (K <= 0 || kv_fmt.page_tokens == 0U) { return; }

    std::size_t max_packed_bytes   = 0U;
    std::int32_t max_pages_per_tok = 0;
    for (const std::int32_t r : {1, 2}) {
        if ((kv_fmt.page_tokens % static_cast<std::uint32_t>(r)) != 0U) { continue; }
        const std::uint32_t spp = kv_fmt.page_tokens / static_cast<std::uint32_t>(r);
        if (spp == 0U || (static_cast<std::uint32_t>(K) % spp) != 0U) { continue; }
        const std::int32_t p_tok = K / static_cast<std::int32_t>(spp);
        const std::size_t stride = kv_fmt.compressed_kv_only_page_stride(D, r);
        max_packed_bytes  = std::max(max_packed_bytes,
                                     static_cast<std::size_t>(T) * static_cast<std::size_t>(p_tok) *
                                         stride);
        max_pages_per_tok = std::max(max_pages_per_tok, p_tok);
    }
    if (max_packed_bytes == 0U || max_pages_per_tok <= 0) { return; }

    (void)sa.alloc_bytes(max_packed_bytes, 256U);
    (void)sa.alloc_tensor(DType::I32, {K, max_batched_w, max_batch});
    (void)sa.alloc_tensor(DType::I32, {max_batched_w * max_pages_per_tok, max_batch});
    (void)sa.alloc_tensor(DType::I32, {max_batch});
}

void plan_dcp_compressed_kv_gather(const DeepSeekV41Config& cfg,
                                   const DeepSeekV41ContextLayout& ctx_layout,
                                   const model::RankIdentity& rank,
                                   std::span<const std::int32_t> seq_end_positions_host,
                                   const Tensor& seq_end_positions_dev, std::int32_t tokens,
                                   std::int32_t ratio, std::int32_t num_consumers,
                                   std::size_t ws_cap_bytes, Csa2GatheredKvWorkspace& out,
                                   WorkspaceArena& ws) {
    out = {};
    if (rank.dcp.size <= 1U || rank.pcp.size != 1U || ratio <= 0 || num_consumers <= 0 ||
        tokens <= 0 || seq_end_positions_host.empty() || seq_end_positions_dev.data == nullptr) {
        return;
    }
    const auto& csa2         = cfg.text.csa2;
    const auto& kv_fmt       = ctx_layout.kv_format;
    const std::int32_t D     = static_cast<std::int32_t>(csa2.head_dim);
    const std::int32_t dcp   = static_cast<std::int32_t>(rank.dcp.size);
    const std::int32_t B     = static_cast<std::int32_t>(seq_end_positions_host.size());
    const std::uint32_t spp  = kv_fmt.page_tokens / static_cast<std::uint32_t>(ratio);
    const std::size_t stride = kv_fmt.compressed_kv_only_page_stride(D, ratio);
    if (spp == 0U || stride == 0U) { return; }

    std::int64_t total_local_pages = 0;
    std::int32_t max_full_pages    = 0;
    for (const std::int32_t end_pos : seq_end_positions_host) {
        if (end_pos <= 0) { continue; }
        const std::uint32_t slots =
            static_cast<std::uint32_t>(end_pos) / static_cast<std::uint32_t>(ratio);
        const std::int32_t gp_b = static_cast<std::int32_t>((slots + spp - 1U) / spp);
        const std::int32_t lp_b = (gp_b + dcp - 1) / dcp;
        total_local_pages += lp_b;
        max_full_pages = std::max(max_full_pages, gp_b);
    }
    if (total_local_pages <= 0 || max_full_pages <= 0 ||
        total_local_pages > std::numeric_limits<std::int32_t>::max()) {
        return;
    }

    const std::int32_t Hq_loc =
        static_cast<std::int32_t>(csa2.num_attention_heads / rank.tp.size);
    const std::int32_t local_swa_slots =
        static_cast<std::int32_t>((static_cast<std::uint64_t>(ctx_layout.swa_ring_slots) +
                                   rank.dcp.size - 1U) /
                                  rank.dcp.size);
    const std::size_t local_swa_bytes = kv_fmt.swa_layer_bytes(D, local_swa_slots);

    // Physical wire-volume crossover (per rank, across all consumer layers sharing one KV source):
    //   KV-gather: 1x AllGather(compressed KV) + num_consumers x AllGather(before_swa)
    //   Q/O exch:  num_consumers x (AllGather(Q) + AllToAll(O+LSE))
    const std::size_t kv_send_bytes =
        static_cast<std::size_t>(total_local_pages) * stride;
    const std::size_t bytes_kv_gather =
        kv_send_bytes +
        static_cast<std::size_t>(num_consumers) * static_cast<std::size_t>(B) * local_swa_bytes;
    const std::size_t bytes_qo =
        static_cast<std::size_t>(num_consumers) * static_cast<std::size_t>(tokens) *
        static_cast<std::size_t>(Hq_loc) *
        (static_cast<std::size_t>(D) * 4U + sizeof(float));
    if (bytes_kv_gather >= bytes_qo) { return; }

    const std::size_t pt_bytes =
        static_cast<std::size_t>(max_full_pages) * static_cast<std::size_t>(B) * sizeof(std::int32_t);
    const std::size_t needed_ws =
        static_cast<std::size_t>(dcp + 1) * kv_send_bytes + pt_bytes +
        static_cast<std::size_t>(B) * sizeof(std::int32_t) + 4096U;
    if (needed_ws > ws_cap_bytes) { return; }

    out.enabled           = true;
    out.active_source     = UINT32_MAX;
    out.ratio             = ratio;
    out.total_local_pages = static_cast<std::int32_t>(total_local_pages);
    out.max_full_pages    = max_full_pages;
    out.page_kv_stride    = stride;
    out.seq_end_positions = seq_end_positions_dev;
    out.gathered_recv =
        ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(stride), out.total_local_pages, dcp});
    out.gathered_page_table = ws.alloc_tensor(DType::I32, {max_full_pages, B});
    out.gathered_table_rows = ws.alloc_tensor(DType::I32, {B});
}

ops::ActivationPacketPlan plan_wo_a_packet(const DeepSeekV41Config& cfg, const ProjWeight& wo_a,
                                           std::uint32_t local_groups, std::int32_t min_tokens,
                                           std::int32_t max_tokens) {
    if (local_groups == 0U || min_tokens <= 0 || max_tokens < min_tokens ||
        wo_a.weight.qtype == QType::BF16 || wo_a.policy == ops::ActivationPolicy::A16Only) {
        return {};
    }
    const std::int32_t Kg = static_cast<std::int32_t>(cfg.text.csa2.group_head_dim());
    const std::int32_t Or = static_cast<std::int32_t>(cfg.text.csa2.o_lora_rank);
    const std::array<ops::ActivationConsumerDesc, 1> desc{{
        ops::ActivationConsumerDesc{
            .weight_qtype     = wo_a.weight.qtype,
            .weight_layout    = wo_a.weight.layout,
            .policy           = wo_a.policy,
            .k                = Kg,
            .activation_scale = 1.0F,
            .n                = static_cast<std::int32_t>(local_groups) * Or,
        },
    }};
    const auto per_group = ops::plan_activation_packet(
        desc, min_tokens, max_tokens,
        ops::ActivationPacketPlanOptions{.allow_alias_bf16 = false, .require_bf16 = false});
    if (per_group.packet_bytes == 0U || per_group.requires_bf16) { return per_group; }
    const std::int32_t total_rows = static_cast<std::int32_t>(local_groups) * max_tokens;
    return ops::plan_activation_packet(
        desc, total_rows, total_rows,
        ops::ActivationPacketPlanOptions{.allow_alias_bf16 = false, .require_bf16 = false});
}

ops::ActivationPacketPlan plan_csa2_input_packet(const DeepSeekV41Config& cfg,
                                                 const MainLayerWeights& lw,
                                                 std::uint32_t layer_idx, bool skip_compressor,
                                                 std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens <= 0 || !lw.loaded || lw.kv_bridge_only) { return {}; }
    std::array<ops::ActivationConsumerDesc, 5> consumers{};
    std::size_t n = 0U;
    if (lw.wq_a_wkv_fused) {
        if (lw.wq_a_wkv.weight.qdata != nullptr) { consumers[n++] = make_consumer(lw.wq_a_wkv); }
    } else {
        if (lw.wq_a.weight.qdata != nullptr) { consumers[n++] = make_consumer(lw.wq_a); }
        if (lw.wkv.weight.qdata != nullptr) { consumers[n++] = make_consumer(lw.wkv); }
    }
    const std::uint32_t ratio = cfg.text.csa2.ratio_for(layer_idx);
    if (lw.compressor.present && !skip_compressor && ratio > 0U) {
        if (ratio == 2U && lw.compressor.fused) {
            if (lw.compressor.wkv_wgate.weight.qdata != nullptr) {
                consumers[n++] = make_consumer(lw.compressor.wkv_wgate);
            }
        } else if (ratio == 2U) {
            if (lw.compressor.wkv.weight.qdata != nullptr) {
                consumers[n++] = make_consumer(lw.compressor.wkv);
            }
            if (lw.compressor.wgate.weight.qdata != nullptr) {
                consumers[n++] = make_consumer(lw.compressor.wgate);
            }
        } else if (lw.compressor.wkv.weight.qdata != nullptr) {
            consumers[n++] = make_consumer(lw.compressor.wkv);
        }
    }
    if (lw.indexer.present && lw.indexer.weights_proj.weight.qdata != nullptr) {
        consumers[n++] = make_consumer(lw.indexer.weights_proj);
    }
    if (n == 0U) { return {}; }
    return ops::plan_activation_packet({consumers.data(), n}, min_tokens, max_tokens);
}

ops::ActivationPacketPlan plan_l20_bridge_input_packet(const DeepSeekV41Config& cfg,
                                                       const MainLayerWeights& l20,
                                                       std::uint32_t l20_idx,
                                                       std::int32_t min_tokens,
                                                       std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens <= 0 || !l20.loaded || !l20.compressor.present) { return {}; }
    const std::uint32_t ratio = cfg.text.csa2.ratio_for(l20_idx);
    if (ratio == 0U) { return {}; }
    std::array<ops::ActivationConsumerDesc, 2> consumers{};
    std::size_t n = 0U;
    if (ratio == 2U && l20.compressor.fused) {
        if (l20.compressor.wkv_wgate.weight.qdata != nullptr) {
            consumers[n++] = make_consumer(l20.compressor.wkv_wgate);
        }
    } else if (ratio == 2U) {
        if (l20.compressor.wkv.weight.qdata != nullptr) {
            consumers[n++] = make_consumer(l20.compressor.wkv);
        }
        if (l20.compressor.wgate.weight.qdata != nullptr) {
            consumers[n++] = make_consumer(l20.compressor.wgate);
        }
    } else if (l20.compressor.wkv.weight.qdata != nullptr) {
        consumers[n++] = make_consumer(l20.compressor.wkv);
    }
    if (n == 0U) { return {}; }
    return ops::plan_activation_packet({consumers.data(), n}, min_tokens, max_tokens);
}

std::size_t csa2_shared_state_workspace_bytes(const DeepSeekV41Config& cfg, std::int32_t max_tokens,
                                              bool needs_cp_keys) {
    const auto& csa2      = cfg.text.csa2;
    const std::int32_t ks = static_cast<std::int32_t>(csa2.index_topk);
    const std::int32_t kb = static_cast<std::int32_t>(csa2.candidate_topk_blocks);
    SizingArena sa;
    (void)sa.alloc_tensor(DType::I32, {ks, max_tokens});
    (void)sa.alloc_tensor(DType::I32, {max_tokens});
    if (needs_cp_keys) { (void)sa.alloc_tensor(DType::U64, {ks, max_tokens}); }
    if (kb > 0) {
        (void)sa.alloc_tensor(DType::I32, {kb, max_tokens});
        (void)sa.alloc_tensor(DType::I32, {max_tokens});
        if (needs_cp_keys) { (void)sa.alloc_tensor(DType::U64, {kb, max_tokens}); }
    }
    return sa.peak_bytes();
}

Csa2StepSharedState allocate_csa2_shared_state(const DeepSeekV41Config& cfg, std::int32_t tokens,
                                               std::int32_t batch, std::int32_t width,
                                               bool needs_cp_keys, WorkspaceArena& ws) {
    const auto& csa2      = cfg.text.csa2;
    const std::int32_t ks = static_cast<std::int32_t>(csa2.index_topk);
    const std::int32_t kb = static_cast<std::int32_t>(csa2.candidate_topk_blocks);
    const bool ragged     = (width <= 0);
    Csa2StepSharedState st{};
    if (ragged) {
        st.index_sel.slot_ids    = ws.alloc_tensor(DType::I32, {ks, tokens});
        st.index_sel.slot_counts = ws.alloc_tensor(DType::I32, {tokens});
        if (needs_cp_keys) { st.index_sel.slot_keys = ws.alloc_tensor(DType::U64, {ks, tokens}); }
        if (kb > 0) {
            st.cand_blocks.block_ids    = ws.alloc_tensor(DType::I32, {kb, tokens});
            st.cand_blocks.block_counts = ws.alloc_tensor(DType::I32, {tokens});
            if (needs_cp_keys) {
                st.cand_blocks.block_keys = ws.alloc_tensor(DType::U64, {kb, tokens});
            }
        }
    } else {
        st.index_sel.slot_ids    = ws.alloc_tensor(DType::I32, {ks, width, batch});
        st.index_sel.slot_counts = ws.alloc_tensor(DType::I32, {width, batch});
        if (needs_cp_keys) {
            st.index_sel.slot_keys = ws.alloc_tensor(DType::U64, {ks, width, batch});
        }
        if (kb > 0) {
            st.cand_blocks.block_ids    = ws.alloc_tensor(DType::I32, {kb, width, batch});
            st.cand_blocks.block_counts = ws.alloc_tensor(DType::I32, {width, batch});
            if (needs_cp_keys) {
                st.cand_blocks.block_keys = ws.alloc_tensor(DType::U64, {kb, width, batch});
            }
        }
    }
    return st;
}

std::size_t csa2_layer_workspace_bytes(const DeepSeekV41Config& cfg,
                                       const DeepSeekV41ContextLayout& ctx,
                                       const MainLayerWeights& lw, std::uint32_t layer_idx,
                                       const model::RankIdentity& rank, std::int32_t max_tokens,
                                       std::int32_t max_batch, std::int32_t max_batched_w) {
    if (max_tokens <= 0) { return 0U; }
    const std::int32_t batched_w = std::max<std::int32_t>(1, max_batched_w);
    const auto& tc            = cfg.text;
    const auto& csa2          = tc.csa2;
    const std::int32_t H      = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D      = static_cast<std::int32_t>(csa2.head_dim);
    const std::int32_t Qr     = static_cast<std::int32_t>(csa2.q_lora_rank);
    const std::int32_t Or     = static_cast<std::int32_t>(csa2.o_lora_rank);
    const std::int32_t Hi     = static_cast<std::int32_t>(csa2.index_n_heads);
    const std::int32_t Di     = static_cast<std::int32_t>(csa2.index_head_dim);
    const std::int32_t Hq_loc = static_cast<std::int32_t>(csa2.num_attention_heads / rank.tp.size);
    const std::int32_t G_loc  = static_cast<std::int32_t>(csa2.o_groups / rank.tp.size);
    const std::int32_t Kg     = static_cast<std::int32_t>(csa2.group_head_dim());
    const std::int32_t ratio  = static_cast<std::int32_t>(csa2.ratio_for(layer_idx));
    const std::int32_t swa_row_b = static_cast<std::int32_t>(ctx.kv_format.swa_code_row_bytes(D));
    const bool swa_planar        = ops::Csa2KvFormat::swa_is_planar(ctx.kv_format.swa_kv_quant);

    SizingArena sa;
    (void)sa.alloc_tensor(DType::BF16, {Qr, max_tokens});
    (void)sa.alloc_tensor(DType::BF16, {D, max_tokens});
    if (lw.wq_a_wkv_fused) {
        auto s = sa.scope();
        const std::array<std::int32_t, 2> segs =
            lw.wq_a_before_wkv ? std::array<std::int32_t, 2>{Qr, D}
                               : std::array<std::int32_t, 2>{D, Qr};
        (void)sa.alloc_bytes(ops::linear_split_workspace_capacity_bytes(
            lw.wq_a_wkv.weight.qtype, lw.wq_a_wkv.weight.layout, segs, H, lw.wq_a_wkv.policy, 1,
            max_tokens));
    } else if (lw.loaded && !lw.kv_bridge_only) {
        auto s = sa.scope();
        (void)sa.alloc_bytes(std::max(
            ops::linear_workspace_capacity_bytes(lw.wq_a.weight.qtype, lw.wq_a.weight.layout, Qr, H,
                                                 lw.wq_a.policy, 1, max_tokens),
            ops::linear_workspace_capacity_bytes(lw.wkv.weight.qtype, lw.wkv.weight.layout, D, H,
                                                 lw.wkv.policy, 1, max_tokens)));
    }
    if (const auto qp = plan_q_norm_packet(lw, 1, max_tokens); qp.packet_bytes > 0U) {
        (void)sa.alloc_bytes(qp.packet_bytes, 256U);
    }
    (void)sa.alloc_tensor(DType::BF16, {Qr, max_tokens});
    (void)sa.alloc_tensor(DType::BF16, {Hq_loc * D, max_tokens});
    if (lw.loaded && !lw.kv_bridge_only) {
        auto s = sa.scope();
        (void)sa.alloc_bytes(ops::linear_workspace_capacity_bytes(
            lw.wq_b.weight.qtype, lw.wq_b.weight.layout, Hq_loc * D, Qr, lw.wq_b.policy, 1,
            max_tokens));
    }
    (void)sa.alloc_tensor(DType::U8, {swa_row_b, max_tokens});
    if (swa_planar) { (void)sa.alloc_tensor(DType::FP32, {max_tokens}); }

    // Compressor + indexer.wk peak
    if (lw.compressor.present && ratio > 0) {
        auto s               = sa.scope();
        const std::int32_t g = max_tokens;
        if (ratio == 2) {
            (void)sa.alloc_tensor(DType::BF16, {D, max_tokens});
            (void)sa.alloc_tensor(DType::BF16, {D, max_tokens});
            if (lw.compressor.fused) {
                const std::array<std::int32_t, 2> segs{D, D};
                (void)sa.alloc_bytes(ops::linear_split_workspace_capacity_bytes(
                    lw.compressor.wkv_wgate.weight.qtype, lw.compressor.wkv_wgate.weight.layout,
                    segs, H, lw.compressor.wkv_wgate.policy, 1, max_tokens));
            }
            (void)sa.alloc_tensor(DType::FP32, {D, max_tokens});
            (void)sa.alloc_tensor(DType::FP32, {D, max_tokens});
        } else {
            (void)sa.alloc_tensor(DType::BF16, {D, max_tokens});
            (void)sa.alloc_bytes(ops::linear_workspace_capacity_bytes(
                lw.compressor.wkv.weight.qtype, lw.compressor.wkv.weight.layout, D, H,
                lw.compressor.wkv.policy, 1, max_tokens));
        }
        (void)sa.alloc_tensor(DType::BF16, {D, g});
        (void)sa.alloc_tensor(DType::I32, {g});
        (void)sa.alloc_tensor(DType::I32, {g});
        (void)sa.alloc_tensor(DType::I32, {1});
        (void)sa.alloc_tensor(DType::BF16, {Di, g});
        (void)sa.alloc_bytes(ops::linear_workspace_capacity_bytes(
            lw.compressor.indexer_wk.weight.qtype, lw.compressor.indexer_wk.weight.layout, Di, D,
            lw.compressor.indexer_wk.policy, 1, g));
    }

    // Indexer peak
    if (lw.indexer.present && ratio > 0) {
        auto s = sa.scope();
        (void)sa.alloc_tensor(DType::BF16, {Hi * Di, max_tokens});
        (void)sa.alloc_tensor(DType::BF16, {Hi, max_tokens});
        const bool is_cand_src = (layer_idx == csa2.candidate_source_layer);
        const bool uses_cands =
            (csa2.candidate_topk_blocks > 0U && layer_idx > csa2.candidate_source_layer);
        ops::Csa2IndexerGeometry ig{};
        ig.head_dim              = Di;
        ig.index_heads           = Hi;
        ig.compress_ratio        = ratio;
        ig.top_k                 = static_cast<std::int32_t>(csa2.index_topk);
        ig.candidate_topk_blocks = (is_cand_src || uses_cands)
                                       ? static_cast<std::int32_t>(csa2.candidate_topk_blocks)
                                       : 0;
        ig.candidate_block_size  = (is_cand_src || uses_cands)
                                       ? static_cast<std::int32_t>(csa2.candidate_block_size)
                                       : 0;
        const std::size_t idx_ws = std::max(
            ops::csa2_sparse_indexer_workspace_capacity_bytes(ig, ctx.kv_format.index_k_quant,
                                                              std::max(1, max_batch), 1, batched_w),
            ops::csa2_sparse_indexer_ragged_workspace_capacity_bytes(
                ig, ctx.kv_format.index_k_quant, 1, max_tokens, 1, std::max(1, max_batch)));
        (void)sa.alloc_bytes(idx_ws);
        if (rank.kv_cp.size > 1U) {
            const std::int32_t cp = static_cast<std::int32_t>(rank.kv_cp.size);
            (void)sa.alloc_tensor(DType::U64, {ig.top_k, max_tokens, cp});
            if (is_cand_src && ig.candidate_topk_blocks > 0) {
                (void)sa.alloc_tensor(DType::U64, {ig.candidate_topk_blocks, max_tokens, cp});
            }
        }
    }

    // CSA2 Attention + CP merge + wo_a + wo_b
    if (lw.loaded && !lw.kv_bridge_only) {
        const bool pure_swa_dcp_gather = (rank.dcp.size > 1U && ratio == 0);
        const std::int32_t Hq_eff =
            (rank.dcp.size > 1U && ratio > 0)
                ? (Hq_loc * static_cast<std::int32_t>(rank.dcp.size))
                : Hq_loc;
        const std::uint32_t swa_slots_eff =
            pure_swa_dcp_gather
                ? (rank.dcp.size *
                   ((ctx.swa_ring_slots + rank.dcp.size - 1U) / rank.dcp.size))
                : ctx.swa_ring_slots;
        const auto geom = make_csa2_geometry(cfg, layer_idx, static_cast<std::uint32_t>(Hq_eff),
                                             swa_slots_eff);
        if (rank.dcp.size > 1U && ratio > 0) {
            const std::int32_t dcp = static_cast<std::int32_t>(rank.dcp.size);
            (void)sa.alloc_tensor(DType::BF16, {Hq_loc * D, max_tokens, dcp});
            (void)sa.alloc_tensor(DType::BF16, {Hq_eff * D, max_tokens});
            (void)sa.alloc_tensor(DType::BF16, {D, Hq_eff, max_tokens});
            (void)sa.alloc_tensor(DType::FP32, {Hq_eff, max_tokens});
            const auto pl = ops::plan_attention_cp_packed_layout(D, Hq_loc, max_tokens, dcp);
            (void)sa.alloc_bytes(pl.total_bytes);
            (void)sa.alloc_bytes(pl.total_bytes);
            (void)sa.alloc_tensor(DType::BF16, {D, Hq_loc, max_tokens});
        } else if (rank.pcp.size > 1U && ratio > 0) {
            const std::int32_t pcp = static_cast<std::int32_t>(rank.pcp.size);
            (void)sa.alloc_tensor(DType::BF16, {D, Hq_loc, max_tokens});
            (void)sa.alloc_tensor(DType::FP32, {Hq_loc, max_tokens});
            const auto pl = ops::plan_attention_cp_packed_layout(D, Hq_loc, max_tokens, 1);
            (void)sa.alloc_bytes(pl.peer_stride_bytes);
            (void)sa.alloc_bytes(pl.peer_stride_bytes * static_cast<std::size_t>(pcp));
            (void)sa.alloc_tensor(DType::BF16, {D, Hq_loc, max_tokens});
        } else {
            if (pure_swa_dcp_gather) {
                reserve_dcp_swa_ring_gather(sa, ctx.kv_format, D, ctx.swa_ring_slots,
                                            rank.dcp.size, std::max(1, max_batch));
            }
            const auto wp = plan_wo_a_packet(cfg, lw.wo_a, static_cast<std::uint32_t>(G_loc),
                                             max_tokens, max_tokens);
            const std::size_t bf16_o_bytes =
                static_cast<std::size_t>(D) * static_cast<std::size_t>(Hq_loc) *
                static_cast<std::size_t>(max_tokens) * sizeof(std::uint16_t);
            const std::size_t pkt_o_bytes =
                (wp.packet_bytes > 0U && !wp.requires_bf16) ? wp.packet_bytes : 0U;
            (void)sa.alloc_bytes(std::max(bf16_o_bytes, pkt_o_bytes));
        }
        {
            auto s = sa.scope();
            const std::size_t attn_ws = std::max(
                ops::csa2_attention_workspace_capacity_bytes(geom, ctx.kv_format,
                                                             std::max(1, max_batch), 1, batched_w),
                ops::csa2_attention_ragged_workspace_capacity_bytes(
                    geom, ctx.kv_format, 1, max_tokens, 1, std::max(1, max_batch)));
            (void)sa.alloc_bytes(attn_ws);
        }
        (void)sa.alloc_tensor(DType::BF16, {Or, G_loc, max_tokens});
        {
            auto s = sa.scope();
            (void)sa.alloc_bytes(std::max(
                ops::grouped_linear_workspace_capacity_bytes(lw.wo_a.weight.qtype,
                                                             lw.wo_a.weight.layout, G_loc, Or, Kg,
                                                             lw.wo_a.policy, 1, max_tokens),
                ops::linear_workspace_capacity_bytes(lw.wo_b.weight.qtype, lw.wo_b.weight.layout, H,
                                                     G_loc * Or, lw.wo_b.policy, 1, max_tokens)));
        }
    }

    return sa.peak_bytes();
}

void run_csa2_attention_ragged(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                               const MainLayerWeights& lw, std::uint32_t layer_idx,
                               const model::RankIdentity& rank, const ParallelCommBindings& comm,
                               const Tensor& x, const Csa2RaggedStepArgs& args,
                               Csa2StepSharedState& shared, Tensor& out, WorkspaceArena& ws,
                               const ExecutionView& exec) {
    run_csa2_attention_impl(cfg, weights, lw, layer_idx, rank, comm, x, args.x_packet, args.batch,
                            nullptr, nullptr, nullptr, args.batch->num_seqs, 0, *args.ctx,
                            *args.state, args.swa_valid_floor, args.is_kv_readonly_replay,
                            args.skip_compressor, args.pcp_split_active, args.skip_swa_commit,
                            nullptr, shared, out, ws, exec);
}

void run_csa2_attention_batched(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                                const MainLayerWeights& lw, std::uint32_t layer_idx,
                                const model::RankIdentity& rank, const ParallelCommBindings& comm,
                                const Tensor& x, const Csa2BatchedStepArgs& args,
                                Csa2StepSharedState& shared, Tensor& out, WorkspaceArena& ws,
                                const ExecutionView& exec) {
    const std::int32_t width      = args.positions.ne[0];
    const std::int32_t batch_size = args.positions.ne[1];
    run_csa2_attention_impl(cfg, weights, lw, layer_idx, rank, comm, x, args.x_packet, nullptr,
                            &args.positions, &args.valid_columns, &args.table_rows, batch_size,
                            width, *args.ctx, *args.state, args.swa_valid_floor,
                            args.is_kv_readonly_replay, false, false, false,
                            args.deferred_temp_swa_out, shared, out, ws, exec);
}

void run_l20_kv_bridge_ragged(const DeepSeekV41Config& cfg, const DeepSeekV41Weights& weights,
                              const MainLayerWeights& l20, std::uint32_t l20_idx,
                              const Tensor& x_l20_normed, const ops::RaggedBatchView& batch,
                              const DeepSeekV41ContextViews& ctx,
                              const ops::StateImageBatchView& state, bool is_kv_readonly_replay,
                              WorkspaceArena& ws, const ExecutionView& exec,
                              const ops::ActivationPacket* x_packet) {
    run_compressor_and_index_keys_impl(cfg, weights, l20.compressor, l20_idx, x_l20_normed,
                                       x_packet, &batch, nullptr, nullptr, nullptr, batch.num_seqs,
                                       0, ctx, state, is_kv_readonly_replay, ws, exec);
}

} // namespace ninfer::models::deepseek_v41
