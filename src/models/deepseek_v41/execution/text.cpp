#include "deepseek_v41/execution/text.h"

#include "deepseek_v41/execution/engram.h"
#include "deepseek_v41/execution/ffn.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/residual/mhc.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

ops::ActivationPacketPlan plan_ffn_input_packet(const MoeFfnWeights& mw, std::int32_t min_tokens,
                                                std::int32_t max_tokens) {
    const auto& gu = mw.shared.gate_up;
    if (min_tokens <= 0 || max_tokens <= 0 || gu.weight.qdata == nullptr) { return {}; }
    const std::array<ops::ActivationConsumerDesc, 1> consumers{{
        ops::ActivationConsumerDesc{
            .weight_qtype     = gu.weight.qtype,
            .weight_layout    = gu.weight.layout,
            .policy           = gu.policy,
            .k                = gu.weight.k,
            .activation_scale = gu.weight.input_scale,
            .n                = gu.weight.n,
        },
    }};
    return ops::plan_activation_packet(consumers, min_tokens, max_tokens, {.require_bf16 = true});
}

// One packet is live from an mHC pre/post_pre operation through its matching sub-block.
// Bind at the persistent frame boundary, outside any sub-block scratch scope.
struct BlockActivation {
    std::optional<WorkspaceArena::Scope> storage;
    ops::ActivationPacketPlan plan{};
    ops::ActivationPacket packet{};

    void reset() {
        storage.reset();
        plan   = {};
        packet = {};
    }

    ops::MhcPreOutputs bind(WorkspaceArena& ws, const Tensor& bf16,
                            const ops::MhcCoefficients& coeffs, ops::ActivationPacketPlan next) {
        storage.reset();
        plan   = next;
        packet = {};
        if (!plan.packet_bytes) { return {bf16, coeffs, nullptr, nullptr}; }
        storage.emplace(ws.scope());
        packet.opaque_storage = ws.alloc_bytes(plan.packet_bytes, 256U);
        return {plan.requires_bf16 ? bf16 : Tensor{}, coeffs, &packet, &plan};
    }

    const ops::ActivationPacket* get() const noexcept { return storage ? &packet : nullptr; }
};

ops::MhcParams make_text_mhc_params(const DeepSeekV41Config& cfg) noexcept {
    const auto& tc = cfg.text;
    return ops::MhcParams{
        .coeff_epsilon    = tc.norm_epsilon,
        .branch_epsilon   = tc.norm_epsilon,
        .pre_epsilon      = tc.mhc.epsilon,
        .sinkhorn_epsilon = tc.mhc.epsilon,
        .post_multiplier  = 2.0F,
        .sinkhorn_iters   = static_cast<std::int32_t>(tc.mhc.sinkhorn_iterations),
    };
}

void export_bridge_rows(const DeepSeekV41Config& cfg, std::size_t bridge_row_bytes,
                        const Tensor& residual, const Tensor& pre_mix,
                        std::span<const BridgeSeqRange> ranges, MemorySpan bridge_arena,
                        const ExecutionView& exec) {
    if (ranges.empty() || bridge_arena.data == nullptr || bridge_row_bytes == 0U) { return; }
    const std::size_t S         = cfg.text.mhc.streams;
    const std::size_t H         = cfg.text.hidden_size;
    const std::size_t res_bytes = S * H * 2U;
    const std::size_t pre_bytes = S * sizeof(float);
    const auto res_span         = residual.const_memory_span();
    const auto pre_span         = pre_mix.const_memory_span();

    for (const auto& r : ranges) {
        if (r.bridge_arena_offset == context::kInvalidByteOffset || r.bridge_rows <= 0) {
            continue;
        }
        const std::int32_t start_tok = r.src_tok_begin;
        const std::size_t dst_off =
            r.bridge_arena_offset + static_cast<std::size_t>(r.dst_row_offset) * bridge_row_bytes;
        const std::size_t dst_bytes = static_cast<std::size_t>(r.bridge_rows) * bridge_row_bytes;
        if (dst_off + dst_bytes > bridge_arena.bytes) {
            throw std::out_of_range("deepseek_v41: bridge_arena_offset exceeds arena capacity");
        }
        auto dst = bridge_arena.subspan(dst_off, dst_bytes);
        copy_rows_async(dst, bridge_row_bytes,
                        res_span.subspan(static_cast<std::size_t>(start_tok) * res_bytes,
                                         static_cast<std::size_t>(r.bridge_rows) * res_bytes),
                        res_bytes, res_bytes, static_cast<std::uint32_t>(r.bridge_rows), exec);
        copy_rows_async(dst.subspan(res_bytes, dst_bytes - res_bytes), bridge_row_bytes,
                        pre_span.subspan(static_cast<std::size_t>(start_tok) * pre_bytes,
                                         static_cast<std::size_t>(r.bridge_rows) * pre_bytes),
                        pre_bytes, pre_bytes, static_cast<std::uint32_t>(r.bridge_rows), exec);
    }
}

void import_bridge_rows(const DeepSeekV41Config& cfg, std::size_t bridge_row_bytes,
                        std::span<const BridgeSeqRange> ranges, MemorySpan bridge_arena,
                        Tensor& residual, Tensor& pre_mix, const ExecutionView& exec) {
    if (ranges.empty() || bridge_arena.data == nullptr || bridge_row_bytes == 0U) {
        throw std::invalid_argument("deepseek_v41: Form II D start_layer=20 missing bridge_ranges");
    }
    const std::size_t S         = cfg.text.mhc.streams;
    const std::size_t H         = cfg.text.hidden_size;
    const std::size_t res_bytes = S * H * 2U;
    const std::size_t pre_bytes = S * sizeof(float);
    auto res_span               = residual.memory_span();
    auto pre_span               = pre_mix.memory_span();
    std::int32_t dst_tok        = 0;

    for (const auto& r : ranges) {
        if (r.bridge_rows <= 0) { continue; }
        if (r.bridge_arena_offset == context::kInvalidByteOffset) {
            throw std::invalid_argument("deepseek_v41: invalid bridge_arena_offset on import");
        }
        const std::size_t src_off =
            r.bridge_arena_offset + static_cast<std::size_t>(r.dst_row_offset) * bridge_row_bytes;
        const std::size_t src_bytes = static_cast<std::size_t>(r.bridge_rows) * bridge_row_bytes;
        if (src_off + src_bytes > bridge_arena.bytes) {
            throw std::out_of_range("deepseek_v41: bridge import exceeds arena capacity");
        }
        const auto src = bridge_arena.subspan(src_off, src_bytes);
        copy_rows_async(res_span.subspan(static_cast<std::size_t>(dst_tok) * res_bytes,
                                         static_cast<std::size_t>(r.bridge_rows) * res_bytes),
                        res_bytes, src, bridge_row_bytes, res_bytes,
                        static_cast<std::uint32_t>(r.bridge_rows), exec);
        copy_rows_async(pre_span.subspan(static_cast<std::size_t>(dst_tok) * pre_bytes,
                                         static_cast<std::size_t>(r.bridge_rows) * pre_bytes),
                        pre_bytes, src.subspan(res_bytes, src_bytes - res_bytes), bridge_row_bytes,
                        pre_bytes, static_cast<std::uint32_t>(r.bridge_rows), exec);
        dst_tok += r.bridge_rows;
    }
}

} // namespace

std::size_t ResidualContinuation::bytes(std::int32_t hidden, std::int32_t streams,
                                        std::int32_t tokens) noexcept {
    SizingArena sa;
    (void)sa.alloc_tensor(DType::BF16, {hidden, streams, tokens});
    (void)sa.alloc_tensor(DType::FP32, {streams, tokens});
    return sa.peak_bytes();
}

ResidualContinuation ResidualContinuation::allocate(WorkspaceArena& ws, std::int32_t hidden,
                                                    std::int32_t streams, std::int32_t tokens) {
    ResidualContinuation c{};
    c.residual = ws.alloc_tensor(DType::BF16, {hidden, streams, tokens});
    c.pre_mix  = ws.alloc_tensor(DType::FP32, {streams, tokens});
    return c;
}

DeepSeekV41TextExecutor::DeepSeekV41TextExecutor(const DeepSeekV41Config& cfg,
                                                 const DeepSeekV41ContextLayout& ctx,
                                                 const DeepSeekV41Weights& weights,
                                                 const model::ExecutionTopology& topo,
                                                 model::RankId rank, ParallelCommBindings comm,
                                                 std::int32_t max_tokens, std::int32_t max_batch,
                                                 std::int32_t device_id)
    : cfg_(cfg),
      ctx_(ctx),
      w_(weights),
      rank_(topo.rank(rank)),
      sharing_(model::compute_ep_input_sharing(topo, rank)),
      comm_(comm) {
    const std::int32_t S = static_cast<std::int32_t>(cfg_.text.mhc.streams);
    const std::int32_t cap = std::max<std::int32_t>(1, max_tokens);
    std::vector<float> h_init(static_cast<std::size_t>(S) * static_cast<std::size_t>(cap), 0.0F);
    for (std::int32_t c = 0; c < cap; ++c) { h_init[static_cast<std::size_t>(c) * S] = 1.0F; }
    init_pre_mix_buf_ = DeviceBuffer(device_id, h_init.size() * sizeof(float));
    init_pre_mix_buf_.copy_from_host(h_init.data(), init_pre_mix_buf_.size());
    init_pre_mix_ = Tensor(init_pre_mix_buf_.span(), DType::FP32, {S, cap});

    // Map target layer ID -> mean_tap slot index (e.g., L37->0, L38->1, L39->2).
    feature_slot_for_layer_.assign(cfg_.text.num_hidden_layers, UINT32_MAX);
    if (cfg_.dspark.present) {
        for (std::uint32_t s = 0U; s < cfg_.dspark.target_layer_ids.size(); ++s) {
            const std::uint32_t lid = cfg_.dspark.target_layer_ids[s];
            if (lid < feature_slot_for_layer_.size()) { feature_slot_for_layer_[lid] = s; }
        }
    }

    // Multi-segment Engram split boundaries: split immediately before every owned Engram layer
    // strictly inside (stage_layer_begin, stage_layer_end) so preceding layers (e.g., L0 before
    // L1, and L1..L13 before L14) overlap async Engram NVMe/Host I/O on GPU.
    {
        std::vector<std::uint32_t> owned_lids;
        if (cfg_.text.engram.present) {
            for (const std::uint32_t lid : cfg_.text.engram.layer_ids) {
                if (lid >= ctx_.stage_layer_begin && lid < ctx_.stage_layer_end) {
                    owned_lids.push_back(lid);
                }
            }
            std::sort(owned_lids.begin(), owned_lids.end());
        }
        std::uint32_t cur_begin = ctx_.stage_layer_begin;
        std::uint32_t cur_req   = UINT32_MAX;
        for (std::uint32_t idx = 0U; idx < owned_lids.size(); ++idx) {
            const std::uint32_t lid = owned_lids[idx];
            if (lid == cur_begin) {
                cur_req = idx;
            } else {
                engram_segments_.push_back(EngramSegment{cur_begin, lid, cur_req});
                cur_begin = lid;
                cur_req   = idx;
            }
        }
        engram_segments_.push_back(EngramSegment{cur_begin, ctx_.stage_layer_end, cur_req});
    }

    // Precompute per-layer MoE workspace budgets for both Decode and Prefill regimes.
    const std::size_t n_layers = cfg_.text.num_hidden_layers;
    moe_ws_decode_.assign(n_layers, 0U);
    moe_ws_prefill_.assign(n_layers, 0U);
    for (std::uint32_t l = ctx_.stage_layer_begin; l < ctx_.stage_layer_end; ++l) {
        const auto& lw = w_.layers[l];
        if (!lw.loaded || lw.kv_bridge_only) { continue; }
        moe_ws_decode_[l] = moe_backend_workspace_bytes(
            cfg_, lw.moe, cfg_.text.moe.n_routed_experts, cfg_.text.moe.n_activated_experts, rank_,
            comm_, comm_.main_moe_for(l, comm::MoeRegime::Decode), max_tokens,
            sharing_.fully_replicated, comm::MoeRegime::Decode);
        moe_ws_prefill_[l] = moe_backend_workspace_bytes(
            cfg_, lw.moe, cfg_.text.moe.n_routed_experts, cfg_.text.moe.n_activated_experts, rank_,
            comm_, comm_.main_moe_for(l, comm::MoeRegime::Prefill), max_tokens,
            sharing_.fully_replicated, comm::MoeRegime::Prefill);
    }
    (void)max_batch;
}

std::size_t DeepSeekV41TextExecutor::workspace_bytes(std::int32_t max_tokens,
                                                     std::int32_t max_batch,
                                                     std::int32_t max_batched_w) const {
    const auto& tc       = cfg_.text;
    const std::int32_t H = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t S = static_cast<std::int32_t>(tc.mhc.streams);
    const ops::MhcGeometry mg{H, S};

    SizingArena sa;
    // Persistent step-level buffers (residual, compacted residual, block_in/out, shared_out, 2x coeffs, CSA2 shared state)
    (void)sa.alloc_tensor(DType::BF16, {H, S, max_tokens});
    (void)sa.alloc_tensor(DType::BF16, {H, S, max_tokens}); // YoCo compacted residual
    (void)sa.alloc_tensor(DType::FP32, {S, max_tokens});    // YoCo compacted pre_mix
    (void)sa.alloc_tensor(DType::BF16, {H, max_tokens});    // embedding / block_in
    (void)sa.alloc_tensor(DType::BF16, {H, max_tokens});    // block_out
    (void)sa.alloc_tensor(DType::BF16, {H, max_tokens});    // split_shared_output
    for (int c = 0; c < 2; ++c) {
        (void)sa.alloc_tensor(DType::FP32, {S, max_tokens});
        (void)sa.alloc_tensor(DType::FP32, {S, S, max_tokens});
        (void)sa.alloc_tensor(DType::FP32, {S, max_tokens});
    }
    (void)sa.alloc_bytes(
        csa2_shared_state_workspace_bytes(cfg_, max_tokens, rank_.kv_cp.size > 1U));
    if (rank_.dcp.size > 1U && rank_.pcp.size == 1U) {
        const std::uint32_t enc_l =
            (ctx_.encoder_layer_end > ctx_.encoder_layer_begin)
                ? (ctx_.encoder_layer_end - ctx_.encoder_layer_begin)
                : 0U;
        const std::uint32_t dec_l =
            (ctx_.decoder_layer_end > ctx_.decoder_layer_begin)
                ? (ctx_.decoder_layer_end - ctx_.decoder_layer_begin)
                : 0U;
        reserve_dcp_swa_ring_range(sa, ctx_.kv_format, static_cast<std::int32_t>(tc.csa2.head_dim),
                                   ctx_.swa_ring_slots, rank_.dcp.size, enc_l, max_batch);
        reserve_dcp_swa_ring_range(sa, ctx_.kv_format, static_cast<std::int32_t>(tc.csa2.head_dim),
                                   ctx_.swa_ring_slots, rank_.dcp.size, dec_l, max_batch);
        reserve_dcp_sparse_kv_gather_batched(sa, cfg_, ctx_, rank_, max_batch, max_batched_w);
    }

    // Per-sublayer peaks (disjoint scopes)
    std::size_t sub_peak = std::max({
        ops::mhc_expand_pre_workspace_capacity_bytes(mg, 1, max_tokens),
        ops::mhc_pre_workspace_capacity_bytes(mg, 1, max_tokens),
        ops::mhc_post_pre_workspace_capacity_bytes(mg, 1, max_tokens),
        ops::mhc_post_mean_norm_workspace_capacity_bytes(mg, 1, max_tokens),
    });

    std::size_t pkt_peak = 0U;
    for (std::uint32_t l = ctx_.stage_layer_begin; l < ctx_.stage_layer_end; ++l) {
        const auto& lw = w_.layers[l];
        if (!lw.loaded) { continue; }
        pkt_peak = std::max(pkt_peak, plan_csa2_input_packet(cfg_, lw, l, false, 1, max_tokens).packet_bytes);
        pkt_peak = std::max(pkt_peak, plan_ffn_input_packet(lw.moe, 1, max_tokens).packet_bytes);
        sub_peak = std::max(sub_peak, csa2_layer_workspace_bytes(cfg_, ctx_, lw, l, rank_,
                                                                 max_tokens, max_batch,
                                                                 max_batched_w));
        sub_peak = std::max(sub_peak, std::max(moe_ws_decode_[l], moe_ws_prefill_[l]));
        if (lw.engram.present) {
            sub_peak = std::max(
                sub_peak,
                engram_injection_workspace_bytes(cfg_, lw.engram, max_tokens, rank_.tp.size > 1U));
        }
    }
    if (ctx_.owns_l20_kv_bridge && cfg_.text.csa2.decoder_start_layer < w_.layers.size()) {
        const std::uint32_t l20 = cfg_.text.csa2.decoder_start_layer;
        pkt_peak = std::max(pkt_peak,
                            plan_l20_bridge_input_packet(cfg_, w_.layers[l20], l20, 1, max_tokens)
                                .packet_bytes);
        sub_peak = std::max(sub_peak,
                            csa2_layer_workspace_bytes(cfg_, ctx_, w_.layers[l20], l20, rank_,
                                                       max_tokens, max_batch, max_batched_w));
    }
    if (pkt_peak > 0U) { (void)sa.alloc_bytes(pkt_peak, 256U); }
    (void)sa.alloc_bytes(sub_peak);
    return sa.peak_bytes();
}

void DeepSeekV41TextExecutor::run_ragged_layers(
    const RaggedTextStepInput& in, std::uint32_t begin_layer, std::uint32_t end_layer,
    ResidualContinuation* cont_out, const ResidualContinuation* cont_in, Tensor& hidden_out,
    WorkspaceArena& ws, const ExecutionView& exec) const {
    const auto& tc                = cfg_.text;
    const std::int32_t H          = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t S          = static_cast<std::int32_t>(tc.mhc.streams);
    const auto mhc_params         = make_text_mhc_params(cfg_);
    const std::uint32_t dec_start = tc.csa2.decoder_start_layer;
    const bool has_cont_in        = (cont_in != nullptr);
    const bool has_cont_out       = (cont_out != nullptr);
    const bool form2_d_entry      = (!has_cont_in && in.start_layer == dec_start);
    const std::uint32_t loop_begin = form2_d_entry ? std::max(begin_layer, dec_start) : begin_layer;

    // Two-domain collective geometry: encoder_domain_max_tokens governs L0..19 and
    // decoder_domain_max_tokens governs L20..39 identically across all active and zero-source ranks.
    const bool has_split_domain =
        (in.encoder_domain_max_tokens > 0 || in.decoder_domain_max_tokens > 0);
    const std::int32_t enc_dom_max =
        has_split_domain ? in.encoder_domain_max_tokens : in.slot_tokens;
    const std::int32_t dec_dom_max =
        has_split_domain ? in.decoder_domain_max_tokens
                         : (ctx_.encoder_only_prefill ? 0 : in.slot_tokens);

    auto run_zero_source_range = [&](std::uint32_t l_begin, std::uint32_t l_end) {
        if (l_begin >= l_end || rank_.ep.size <= 1U) { return; }
        auto zsc     = ws.scope();
        Tensor z_in  = ws.alloc_tensor(DType::BF16, {H, 1});
        Tensor z_out = ws.alloc_tensor(DType::BF16, {H, 1});
        for (std::uint32_t l = l_begin; l < l_end; ++l) {
            const auto& lw = w_.layers[l];
            if (!lw.loaded || lw.kv_bridge_only) { continue; }
            const std::int32_t dom_slot = (l < dec_start) ? enc_dom_max : dec_dom_max;
            if (dom_slot <= 0) { continue; }
            MoeDispatchParams mdisp{};
            mdisp.rank                = rank_;
            mdisp.comm                = comm_;
            mdisp.backend             = comm_.main_moe_for(l, in.moe_regime);
            mdisp.backend_bytes       = (in.moe_regime == comm::MoeRegime::Prefill)
                                            ? moe_ws_prefill_[l]
                                            : moe_ws_decode_[l];
            mdisp.num_experts         = tc.moe.n_routed_experts;
            mdisp.top_k               = tc.moe.n_activated_experts;
            mdisp.slot_tokens         = dom_slot;
            mdisp.ep_input_replicated = sharing_.fully_replicated;
            mdisp.graph_capture_mode  = in.graph_capture_mode;
            mdisp.zero_source         = true;
            run_moe_ffn(cfg_, lw.moe, mdisp, z_in, {}, z_out, ws, exec);
        }
    };

    // Zero-source participation (coupled DP peer is idle on this step).
    if (in.zero_source) {
        run_zero_source_range(begin_layer, end_layer);
        return;
    }

    // Form II D entry (start_layer == 20) coupled with encoder-active peers: participate as
    // zero-source in L0..19 before running L20..39.
    if (form2_d_entry && enc_dom_max > 0 && begin_layer < dec_start) {
        run_zero_source_range(begin_layer, std::min(end_layer, dec_start));
    }

    auto sc = ws.scope();

    const bool stage_starts_past_compact =
        (!has_cont_in && !form2_d_entry && loop_begin > dec_start && in.compact != nullptr &&
         in.compact->active);
    const bool stage_compacts_at_entry =
        (!has_cont_in && !form2_d_entry && loop_begin == dec_start && in.compact != nullptr &&
         in.compact->active);

    if (stage_starts_past_compact && in.compact->dec_tokens <= 0) {
        run_zero_source_range(loop_begin, end_layer);
        return;
    }

    ops::RaggedBatchView cur_batch =
        stage_starts_past_compact ? in.compact->dec_batch : in.batch;
    ops::StateImageBatchView cur_state =
        stage_starts_past_compact
            ? in.ctx->state(in.compact->dec_src_state_offsets, in.compact->dec_dst_state_offsets)
            : in.state;
    std::int32_t cur_T = cur_batch.total_tokens;
    if (cur_T <= 0) { return; }

    Tensor residual   = ws.alloc_tensor(DType::BF16, {H, S, cur_T});
    Tensor block_in   = ws.alloc_tensor(DType::BF16, {H, cur_T});
    Tensor block_out  = ws.alloc_tensor(DType::BF16, {H, cur_T});
    Tensor shared_out = ws.alloc_tensor(DType::BF16, {H, cur_T});

    ops::MhcCoefficients attn_coeff{
        .post = ws.alloc_tensor(DType::FP32, {S, cur_T}),
        .mix  = ws.alloc_tensor(DType::FP32, {S, S, cur_T}),
        .pre  = ws.alloc_tensor(DType::FP32, {S, cur_T}),
    };
    ops::MhcCoefficients ffn_coeff{
        .post = ws.alloc_tensor(DType::FP32, {S, cur_T}),
        .mix  = ws.alloc_tensor(DType::FP32, {S, S, cur_T}),
        .pre  = ws.alloc_tensor(DType::FP32, {S, cur_T}),
    };

    Tensor cur_image_mask =
        stage_starts_past_compact ? in.compact->dec_image_mask : in.image_mask;
    Tensor cur_dec_floor =
        (stage_starts_past_compact && in.compact->decoder_swa_valid_floor.data != nullptr)
            ? in.compact->decoder_swa_valid_floor
            : in.decoder_swa_valid_floor;
    auto csa2_shared =
        allocate_csa2_shared_state(cfg_, cur_T, cur_batch.num_seqs, 0, rank_.kv_cp.size > 1U, ws);

    std::span<const std::int32_t> cur_seq_end_host =
        stage_starts_past_compact ? std::span<const std::int32_t>(in.compact->dec_seq_end_positions_host)
                                  : in.seq_end_positions_host;
    Tensor cur_seq_end_dev =
        stage_starts_past_compact ? in.compact->dec_seq_end_positions : in.seq_end_positions;

    // Deterministic DCP > 1 KV-gather workspace ceiling (strictly bounded below existing Q/O peak).
    const std::size_t kv_gather_ws_cap = [&]() -> std::size_t {
        if (rank_.dcp.size <= 1U || rank_.pcp.size != 1U) { return 0U; }
        const std::size_t t_cap  = static_cast<std::size_t>(std::max<std::int32_t>(1, init_pre_mix_.ne[1]));
        const std::size_t hq_loc = tc.csa2.num_attention_heads / rank_.tp.size;
        const std::size_t d_dim  = tc.csa2.head_dim;
        const std::size_t dcp    = rank_.dcp.size;
        // Conservative lower bound of existing Q/O peak: q_gathered + q_dcp + o_partial + 2*packed.
        const std::size_t qo_est = t_cap * hq_loc * d_dim * 2U * (3U * dcp + 2U);
        return std::min<std::size_t>(std::size_t{256} << 20, qo_est / 2U);
    }();

    std::optional<WorkspaceArena::Scope> kv_gather_scope;
    // Track whether `block_in` and `attn_coeff` are already prepared for the current layer `l`.
    bool attn_pre_ready = false;
    BlockActivation block_act;

    auto plan_phase_kv_gather = [&](std::uint32_t phase_begin, std::uint32_t phase_end) {
        block_act.reset();
        kv_gather_scope.reset();
        csa2_shared.gathered_kv      = {};
        csa2_shared.gathered_swa_enc = {};
        csa2_shared.gathered_swa_dec = {};
        if (kv_gather_ws_cap == 0U || phase_begin >= phase_end) { return; }
        const bool is_dec_phase = (phase_begin >= dec_start);
        const std::int32_t ratio = is_dec_phase ? 1 : 2;
        std::uint32_t first_src  = UINT32_MAX;
        std::int32_t consumers   = 0;
        for (std::uint32_t ll = phase_begin; ll < phase_end; ++ll) {
            if (!w_.layers[ll].loaded || w_.layers[ll].kv_bridge_only) { continue; }
            if (static_cast<std::int32_t>(tc.csa2.ratio_for(ll)) != ratio) { continue; }
            const std::uint32_t src = tc.csa2.kv_source_for_layer[ll];
            if (first_src == UINT32_MAX) { first_src = src; }
            if (src == first_src) { ++consumers; }
        }
        if (consumers <= 0) { return; }
        kv_gather_scope.emplace(ws.scope());
        plan_dcp_compressed_kv_gather(cfg_, ctx_, rank_, cur_seq_end_host, cur_seq_end_dev, cur_T,
                                      ratio, consumers, kv_gather_ws_cap, csa2_shared.gathered_kv,
                                      ws);
        if (csa2_shared.gathered_kv.enabled && in.ctx != nullptr && cur_state.num_seqs > 0) {
            auto swa_g = gather_dcp_swa_ring_range(cfg_, *in.ctx, cur_state, phase_begin, phase_end,
                                                   comm_.dcp_group, ws, exec);
            if (is_dec_phase) {
                csa2_shared.gathered_swa_dec = std::move(swa_g);
            } else {
                csa2_shared.gathered_swa_enc = std::move(swa_g);
            }
        }
        if (!csa2_shared.gathered_kv.enabled) { kv_gather_scope.reset(); }
    };

    if (loop_begin < dec_start && !stage_compacts_at_entry) {
        plan_phase_kv_gather(loop_begin, std::min(end_layer, dec_start));
    } else if (loop_begin >= dec_start && !stage_compacts_at_entry) {
        plan_phase_kv_gather(loop_begin, end_layer);
    }

    // 1. Entry initialization: continuation resume, OR Form II D bridge import,
    //    OR L0 embedding + 4-type Vision overwrite, OR PP stage > 0 receive.
    if (has_cont_in) {
        copy_bytes_async(residual.memory_span(), cont_in->residual.const_memory_span(), exec);
        copy_bytes_async(ffn_coeff.pre.memory_span(), cont_in->pre_mix.const_memory_span(), exec);
        attn_pre_ready = false;
    } else if (form2_d_entry) {
        import_bridge_rows(cfg_, ctx_.bridge_row_bytes, in.bridge_ranges, in.bridge_arena, residual,
                           ffn_coeff.pre, exec);
        attn_pre_ready = false;
    } else if (loop_begin == 0U && w_.owns_embedding) {
        Tensor init_pre = init_pre_mix_.slice(1, 0, cur_T);
        auto pre_out = block_act.bind(
            ws, block_in, attn_coeff,
            plan_csa2_input_packet(cfg_, w_.layers[0], 0U, in.is_kv_readonly_replay, cur_T, cur_T));
        {
            auto s_emb = ws.scope();
            Tensor emb = ws.alloc_tensor(DType::BF16, {H, cur_T});
            ops::embedding(in.token_ids, w_.token_embedding, emb, exec);
            if (in.vision_chunk != nullptr && in.vision_chunk->has_vision_tokens()) {
                in.vision_chunk->inject(emb, w_.vision_image_start, w_.vision_image_newline,
                                        w_.vision_image_end, ws, exec);
            }
            ops::mhc_expand_pre(emb, w_.layers[0].attn_mhc.pre, mhc_params, residual, pre_out, ws,
                                exec, &init_pre);
        }
        attn_pre_ready = true;
    } else if (in.external_residual_in.data != nullptr && in.external_pre_mix_in.data != nullptr) {
        copy_bytes_async(residual.memory_span(), in.external_residual_in.const_memory_span(), exec);
        copy_bytes_async(ffn_coeff.pre.memory_span(), in.external_pre_mix_in.const_memory_span(),
                         exec);
        attn_pre_ready = false;
    }

    bool skip_l20_compressor = form2_d_entry;

    // Helper: run L20 kv_bridge on full encoder tokens T_enc, then compact residual/pre_mix to T_dec.
    // Returns false if dec_T == 0 (after participating in L20..39 as zero-source when needed).
    auto apply_yoco_compaction = [&]() -> bool {
        block_act.reset();
        if (!in.is_kv_readonly_replay && dec_start < w_.layers.size() &&
            w_.layers[dec_start].loaded) {
            auto s_br = ws.scope();
            BlockActivation br_act;
            auto l20_pre = br_act.bind(
                ws, block_in, attn_coeff,
                plan_l20_bridge_input_packet(cfg_, w_.layers[dec_start], dec_start, cur_T, cur_T));
            ops::mhc_pre(residual, w_.layers[dec_start].attn_mhc.pre, mhc_params, l20_pre, ws, exec,
                         &ffn_coeff.pre);
            run_l20_kv_bridge_ragged(cfg_, w_, w_.layers[dec_start], dec_start, block_in, cur_batch,
                                     *in.ctx, cur_state, false, ws, exec, br_act.get());
        }
        skip_l20_compressor = true;

        const std::int32_t dec_T = in.compact->dec_tokens;
        if (dec_T <= 0) {
            if (dec_dom_max > 0) { run_zero_source_range(dec_start, end_layer); }
            return false;
        }

        Tensor dec_res = ws.alloc_tensor(DType::BF16, {H, S, dec_T});
        Tensor dec_pre = ws.alloc_tensor(DType::FP32, {S, dec_T});
        Tensor res_3d(residual.memory_span(), DType::BF16, {H * S, 1, cur_T});
        Tensor dec_res_3d(dec_res.memory_span(), DType::BF16, {H * S, 1, dec_T});
        ops::gather_batch_rows(res_3d, in.compact->keep_cols, dec_res_3d, exec);

        Tensor pre_3d(ffn_coeff.pre.memory_span(), DType::FP32, {S, 1, cur_T});
        Tensor dec_pre_3d(dec_pre.memory_span(), DType::FP32, {S, 1, dec_T});
        ops::gather_batch_rows(pre_3d, in.compact->keep_cols, dec_pre_3d, exec);

        residual       = dec_res;
        cur_T          = dec_T;
        cur_batch      = in.compact->dec_batch;
        cur_state      = in.ctx->state(in.compact->dec_src_state_offsets,
                                       in.compact->dec_dst_state_offsets);
        cur_image_mask = in.compact->dec_image_mask;
        if (in.compact->decoder_swa_valid_floor.data != nullptr) {
            cur_dec_floor = in.compact->decoder_swa_valid_floor;
        }
        block_in        = block_in.slice(1, 0, dec_T);
        block_out       = block_out.slice(1, 0, dec_T);
        shared_out      = shared_out.slice(1, 0, dec_T);
        attn_coeff.post = attn_coeff.post.slice(1, 0, dec_T);
        attn_coeff.mix  = attn_coeff.mix.slice(2, 0, dec_T);
        attn_coeff.pre  = attn_coeff.pre.slice(1, 0, dec_T);
        ffn_coeff.post  = ffn_coeff.post.slice(1, 0, dec_T);
        ffn_coeff.mix   = ffn_coeff.mix.slice(2, 0, dec_T);
        ffn_coeff.pre   = dec_pre;
        csa2_shared     = allocate_csa2_shared_state(cfg_, dec_T, cur_batch.num_seqs, 0,
                                                     rank_.kv_cp.size > 1U, ws);
        cur_seq_end_host = in.compact->dec_seq_end_positions_host;
        cur_seq_end_dev  = in.compact->dec_seq_end_positions;
        attn_pre_ready   = false;
        plan_phase_kv_gather(dec_start, end_layer);
        return true;
    };

    // PP stage starting directly at L20 (e.g., PP2 Stage 1 / PP4 Stage 2) receives uncompacted N
    // tokens from L19 and performs L20 kv_bridge + YoCo compaction before running L20..end_layer.
    if (stage_compacts_at_entry) {
        if (!apply_yoco_compaction()) { return; }
    }

    for (std::uint32_t l = loop_begin; l < end_layer; ++l) {
        const auto& lw = w_.layers[l];
        if (!lw.loaded || lw.kv_bridge_only) { continue; }

        // 2a. Engram injection (L1 / L14): strictly breaks mhc_post_pre fusion!
        if (lw.engram.present) {
            block_act.reset();
            const auto slot = lw.engram.engram_slot;
            if (slot < in.engram.staged_rows.size() &&
                in.engram.staged_rows[slot].data != nullptr) {
                run_engram_injection_staged(cfg_, lw.engram, in.engram.staged_rows[slot],
                                            in.engram.active_mask, residual, ws, exec);
            }
            attn_pre_ready = false;
        }

        // 2b. If mhc_pre was not fused from previous layer's mhc_post_pre, run it now.
        const bool skip_comp_l = (l == dec_start && skip_l20_compressor) || in.is_kv_readonly_replay;
        if (!attn_pre_ready) {
            auto pre_out = block_act.bind(
                ws, block_in, attn_coeff,
                plan_csa2_input_packet(cfg_, lw, l, skip_comp_l, cur_T, cur_T));
            ops::mhc_pre(residual, lw.attn_mhc.pre, mhc_params, pre_out, ws, exec, &ffn_coeff.pre);
            attn_pre_ready = true;
        }

        // 2c. CSA2 Attention
        const bool is_decoder_layer = (l >= dec_start);
        const Tensor* floor_ptr =
            is_decoder_layer
                ? (cur_dec_floor.data != nullptr ? &cur_dec_floor : nullptr)
                : (in.encoder_swa_valid_floor.data != nullptr ? &in.encoder_swa_valid_floor
                                                              : nullptr);

        Csa2RaggedStepArgs csa_args{};
        csa_args.batch                 = &cur_batch;
        csa_args.ctx                   = in.ctx;
        csa_args.state                 = &cur_state;
        csa_args.swa_valid_floor       = floor_ptr;
        csa_args.is_kv_readonly_replay = in.is_kv_readonly_replay;
        csa_args.skip_compressor       = (l == dec_start && skip_l20_compressor);
        csa_args.pcp_split_active      = in.pcp_split_active && !is_decoder_layer;
        csa_args.x_packet              = block_act.get();
        run_csa2_attention_ragged(cfg_, w_, lw, l, rank_, comm_, block_in, csa_args, csa2_shared,
                                  block_out, ws, exec);

        // 2d. Attention -> FFN mhc_post_pre (interleaved pre_mix = &attn_coeff.pre)
        auto* moe_backend = comm_.main_moe_for(l, in.moe_regime);
        const bool use_split_shared =
            (moe_backend != nullptr && moe_backend->plan_additive_output().shared_width > 0U);
        const bool want_ffn_packet =
            (moe_backend != nullptr &&
             moe_backend->accepts_hidden_packet(static_cast<std::uint32_t>(cur_T)));
        {
            auto ffn_pre_out = block_act.bind(
                ws, block_in, ffn_coeff,
                want_ffn_packet ? plan_ffn_input_packet(lw.moe, cur_T, cur_T)
                                : ops::ActivationPacketPlan{});
            ops::MhcPostPreOptions mopts{};
            mopts.external_pre_mix = &attn_coeff.pre;
            ops::mhc_post_pre(residual, block_out, attn_coeff, lw.ffn_mhc.pre, mhc_params, residual,
                              ffn_pre_out, ws, exec, mopts);
        }

        // 2e. MoE FFN (384E top-6 + 1 shared expert, with image_mask for bias_vl)
        const std::int32_t layer_dom_max = is_decoder_layer ? dec_dom_max : enc_dom_max;
        MoeDispatchParams mdisp{};
        mdisp.rank                = rank_;
        mdisp.comm                = comm_;
        mdisp.backend             = moe_backend;
        mdisp.backend_bytes       = (in.moe_regime == comm::MoeRegime::Prefill)
                                        ? moe_ws_prefill_[l]
                                        : moe_ws_decode_[l];
        mdisp.num_experts         = tc.moe.n_routed_experts;
        mdisp.top_k               = tc.moe.n_activated_experts;
        mdisp.slot_tokens         = std::max(cur_T, layer_dom_max);
        mdisp.ep_input_replicated = sharing_.fully_replicated;
        mdisp.graph_capture_mode  = in.graph_capture_mode;
        mdisp.zero_source         = false;
        mdisp.hidden_packet       = block_act.get();
        mdisp.split_shared_output = use_split_shared ? &shared_out : nullptr;
        mdisp.image_token_mask    = cur_image_mask;
        run_moe_ffn(cfg_, lw.moe, mdisp, block_in, {}, block_out, ws, exec);

        const Tensor* aux_shared = use_split_shared ? &shared_out : nullptr;

        // 2f. Post-FFN transition: check boundaries!
        const bool is_last_in_loop = (l + 1U >= end_layer);
        const bool is_ced_boundary = (l + 1U == dec_start);
        const bool next_has_engram =
            (!is_last_in_loop && (l + 1U) < w_.layers.size() && w_.layers[l + 1U].engram.present);

        if (is_last_in_loop) {
            block_act.reset();
            if (has_cont_out) {
                // Save (residual, ffn_coeff.pre) into ResidualContinuation for the next segment.
                ops::mhc_post(residual, block_out, ffn_coeff, cont_out->residual, exec, aux_shared);
                copy_bytes_async(cont_out->pre_mix.memory_span(),
                                 ffn_coeff.pre.const_memory_span(), exec);
                return;
            }
            if (ctx_.encoder_only_prefill) {
                // Form II Encoder-Only P (L0..19 + L20.kv_bridge + BridgePool export).
                ops::mhc_post(residual, block_out, ffn_coeff, residual, exec, aux_shared);
                if (ctx_.owns_l20_kv_bridge && dec_start < w_.layers.size() &&
                    w_.layers[dec_start].loaded && !in.is_kv_readonly_replay) {
                    auto s_br = ws.scope();
                    BlockActivation br_act;
                    auto l20_pre = br_act.bind(
                        ws, block_in, attn_coeff,
                        plan_l20_bridge_input_packet(cfg_, w_.layers[dec_start], dec_start, cur_T,
                                                     cur_T));
                    ops::mhc_pre(residual, w_.layers[dec_start].attn_mhc.pre, mhc_params, l20_pre,
                                 ws, exec, &ffn_coeff.pre);
                    run_l20_kv_bridge_ragged(cfg_, w_, w_.layers[dec_start], dec_start, block_in,
                                             cur_batch, *in.ctx, cur_state, false, ws, exec,
                                             br_act.get());
                }
                export_bridge_rows(cfg_, ctx_.bridge_row_bytes, residual, ffn_coeff.pre,
                                   in.bridge_ranges, in.bridge_arena, exec);
                return;
            }
            if (w_.owns_output_head && hidden_out.data != nullptr) {
                // L39 exit: collapse with ffn_coeff.pre + final_norm (model.py:1271-1272)!
                ops::MhcPostMeanNormOptions fn_opts{};
                fn_opts.aux_block_output = aux_shared;
                fn_opts.collapse_pre_mix = &ffn_coeff.pre;
                ops::mhc_post_mean_norm(residual, block_out, ffn_coeff, w_.final_norm,
                                        tc.norm_epsilon, hidden_out, ws, exec, fn_opts);
            } else if (in.external_residual_out.data != nullptr &&
                       in.external_pre_mix_out.data != nullptr) {
                // PP Stage < last: export (residual, ffn_coeff.pre) to next stage.
                Tensor ext_res = in.external_residual_out;
                ops::mhc_post(residual, block_out, ffn_coeff, ext_res, exec, aux_shared);
                copy_bytes_async(in.external_pre_mix_out.memory_span(),
                                 ffn_coeff.pre.const_memory_span(), exec);
            } else {
                ops::mhc_post(residual, block_out, ffn_coeff, residual, exec, aux_shared);
            }
            return;
        }

        // Not last in loop: check CED L19 -> L20 YoCo compaction or DCP KV-gather phase switch!
        if (is_ced_boundary) {
            if (in.compact != nullptr && in.compact->active) {
                block_act.reset();
                kv_gather_scope.reset();
                csa2_shared.gathered_kv      = {};
                csa2_shared.gathered_swa_enc = {};
                csa2_shared.gathered_swa_dec = {};
                ops::mhc_post(residual, block_out, ffn_coeff, residual, exec, aux_shared);
                if (!apply_yoco_compaction()) { return; }
                continue;
            }
            if (kv_gather_ws_cap > 0U) {
                block_act.reset();
                ops::mhc_post(residual, block_out, ffn_coeff, residual, exec, aux_shared);
                attn_pre_ready = false;
                plan_phase_kv_gather(dec_start, end_layer);
                continue;
            }
        }

        // Standard transition l -> l + 1:
        if (next_has_engram) {
            // Break mhc_post_pre before Engram layers (L1, L14).
            block_act.reset();
            ops::mhc_post(residual, block_out, ffn_coeff, residual, exec, aux_shared);
            attn_pre_ready = false;
        } else {
            // Fused mhc_post_pre (+ DSpark mean_tap when l + 1 is a target layer, i.e., L37/38/39).
            const std::uint32_t next_l = l + 1U;
            const std::uint32_t tap_slot =
                (in.dspark_features_out.data != nullptr && next_l < feature_slot_for_layer_.size())
                    ? feature_slot_for_layer_[next_l]
                    : UINT32_MAX;
            Tensor tap_view{};
            if (tap_slot != UINT32_MAX && in.dspark_features_out.ne[1] == cur_T) {
                tap_view = in.dspark_features_out.slice(0, static_cast<std::int32_t>(tap_slot) * H,
                                                        H);
            }
            const bool next_skip_comp =
                (next_l == dec_start && skip_l20_compressor) || in.is_kv_readonly_replay;
            auto next_pre_out = block_act.bind(
                ws, block_in, attn_coeff,
                plan_csa2_input_packet(cfg_, w_.layers[next_l], next_l, next_skip_comp, cur_T,
                                       cur_T));
            ops::MhcPostPreOptions mopts{};
            mopts.mean_tap         = (tap_view.data != nullptr) ? &tap_view : nullptr;
            mopts.aux_block_output = aux_shared;
            mopts.external_pre_mix = &ffn_coeff.pre;
            ops::mhc_post_pre(residual, block_out, ffn_coeff, w_.layers[next_l].attn_mhc.pre,
                              mhc_params, residual, next_pre_out, ws, exec, mopts);
            attn_pre_ready = true;
        }
    }
}

void DeepSeekV41TextExecutor::run_batched_layers(
    const BatchedTextStepInput& in, std::uint32_t begin_layer, std::uint32_t end_layer,
    ResidualContinuation* cont_out, const ResidualContinuation* cont_in, Tensor& hidden_out,
    WorkspaceArena& ws, const ExecutionView& exec) const {
    const auto& tc         = cfg_.text;
    const std::int32_t H   = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t S   = static_cast<std::int32_t>(tc.mhc.streams);
    const auto mhc_params  = make_text_mhc_params(cfg_);
    const std::uint32_t dec_start = tc.csa2.decoder_start_layer;
    const bool has_cont_in        = (cont_in != nullptr);
    const bool has_cont_out       = (cont_out != nullptr);

    const bool has_split_domain =
        (in.encoder_domain_max_tokens > 0 || in.decoder_domain_max_tokens > 0);
    const std::int32_t enc_dom_max =
        has_split_domain ? in.encoder_domain_max_tokens : in.slot_tokens;
    const std::int32_t dec_dom_max =
        has_split_domain ? in.decoder_domain_max_tokens : in.slot_tokens;

    // Zero-source participation (coupled DP peer idle on this decode/verify step).
    if (in.zero_source) {
        if (rank_.ep.size <= 1U) { return; }
        auto sc      = ws.scope();
        Tensor z_in  = ws.alloc_tensor(DType::BF16, {H, 1});
        Tensor z_out = ws.alloc_tensor(DType::BF16, {H, 1});
        for (std::uint32_t l = begin_layer; l < end_layer; ++l) {
            const auto& lw = w_.layers[l];
            if (!lw.loaded || lw.kv_bridge_only) { continue; }
            const std::int32_t dom_slot = (l < dec_start) ? enc_dom_max : dec_dom_max;
            if (dom_slot <= 0) { continue; }
            MoeDispatchParams mdisp{};
            mdisp.rank                = rank_;
            mdisp.comm                = comm_;
            mdisp.backend             = comm_.main_moe_for(l, in.moe_regime);
            mdisp.backend_bytes       = (in.moe_regime == comm::MoeRegime::Prefill)
                                            ? moe_ws_prefill_[l]
                                            : moe_ws_decode_[l];
            mdisp.num_experts         = tc.moe.n_routed_experts;
            mdisp.top_k               = tc.moe.n_activated_experts;
            mdisp.slot_tokens         = dom_slot;
            mdisp.ep_input_replicated = sharing_.fully_replicated;
            mdisp.graph_capture_mode  = in.graph_capture_mode;
            mdisp.zero_source         = true;
            run_moe_ffn(cfg_, lw.moe, mdisp, z_in, {}, z_out, ws, exec);
        }
        return;
    }

    const std::int32_t W = in.positions.ne[0];
    const std::int32_t B = in.positions.ne[1];
    const std::int32_t T = W * B;
    if (T <= 0) { return; }

    auto sc = ws.scope();

    Tensor residual   = ws.alloc_tensor(DType::BF16, {H, S, T});
    Tensor block_in   = ws.alloc_tensor(DType::BF16, {H, T});
    Tensor block_out  = ws.alloc_tensor(DType::BF16, {H, T});
    Tensor shared_out = ws.alloc_tensor(DType::BF16, {H, T});

    ops::MhcCoefficients attn_coeff{
        .post = ws.alloc_tensor(DType::FP32, {S, T}),
        .mix  = ws.alloc_tensor(DType::FP32, {S, S, T}),
        .pre  = ws.alloc_tensor(DType::FP32, {S, T}),
    };
    ops::MhcCoefficients ffn_coeff{
        .post = ws.alloc_tensor(DType::FP32, {S, T}),
        .mix  = ws.alloc_tensor(DType::FP32, {S, S, T}),
        .pre  = ws.alloc_tensor(DType::FP32, {S, T}),
    };

    auto csa2_shared =
        allocate_csa2_shared_state(cfg_, T, B, W, rank_.kv_cp.size > 1U, ws);

    // DCP > 1 batched decode: plan O(top_k) sparse selected-slot KV gather and batch-gather
    // Zone-3 SWA rings once per SWA field (encoder L0..19 / decoder L20..39) in a single AllGather
    // each, while keeping Zone-3 KV Cache 100% DCP-sharded.
    if (rank_.dcp.size > 1U && rank_.pcp.size == 1U && in.ctx != nullptr && in.state.num_seqs == B) {
        plan_dcp_sparse_kv_gather_batched(cfg_, ctx_, w_, rank_, begin_layer, end_layer, B, W,
                                          csa2_shared.sparse_kv, ws);
        auto slice_needs_swa = [&](std::uint32_t lb, std::uint32_t le) -> bool {
            for (std::uint32_t ll = lb; ll < le && ll < w_.layers.size(); ++ll) {
                if (!w_.layers[ll].loaded || w_.layers[ll].kv_bridge_only) { continue; }
                if (tc.csa2.ratio_for(ll) == 0U) { return true; }
                if (csa2_shared.sparse_kv.enabled && ll < 64U &&
                    ((csa2_shared.sparse_kv.layer_mask >> ll) & 1ULL) != 0ULL) {
                    return true;
                }
            }
            return false;
        };
        const std::uint32_t enc_end = std::min(end_layer, dec_start);
        if (begin_layer < enc_end && slice_needs_swa(begin_layer, enc_end)) {
            csa2_shared.gathered_swa_enc = gather_dcp_swa_ring_range(
                cfg_, *in.ctx, in.state, begin_layer, enc_end, comm_.dcp_group, ws, exec);
        }
        const std::uint32_t dec_beg = std::max(begin_layer, dec_start);
        if (dec_beg < end_layer && slice_needs_swa(dec_beg, end_layer)) {
            csa2_shared.gathered_swa_dec = gather_dcp_swa_ring_range(
                cfg_, *in.ctx, in.state, dec_beg, end_layer, comm_.dcp_group, ws, exec);
        }
    }

    bool attn_pre_ready = false;
    BlockActivation block_act;

    if (has_cont_in) {
        copy_bytes_async(residual.memory_span(), cont_in->residual.const_memory_span(), exec);
        copy_bytes_async(ffn_coeff.pre.memory_span(), cont_in->pre_mix.const_memory_span(), exec);
        attn_pre_ready = false;
    } else if (begin_layer == 0U && w_.owns_embedding) {
        Tensor init_pre = init_pre_mix_.slice(1, 0, T);
        auto pre_out    = block_act.bind(
            ws, block_in, attn_coeff, plan_csa2_input_packet(cfg_, w_.layers[0], 0U, false, T, T));
        {
            auto s_emb = ws.scope();
            Tensor emb = ws.alloc_tensor(DType::BF16, {H, T});
            ops::embedding(in.token_ids.view({T}), w_.token_embedding, emb, exec);
            ops::mhc_expand_pre(emb, w_.layers[0].attn_mhc.pre, mhc_params, residual, pre_out, ws,
                                exec, &init_pre);
        }
        attn_pre_ready = true;
    } else if (in.external_residual_in.data != nullptr && in.external_pre_mix_in.data != nullptr) {
        copy_bytes_async(residual.memory_span(), in.external_residual_in.const_memory_span(), exec);
        copy_bytes_async(ffn_coeff.pre.memory_span(), in.external_pre_mix_in.const_memory_span(),
                         exec);
        attn_pre_ready = false;
    }

    const ops::TokenValidity validity =
        in.valid_columns.data != nullptr ? ops::TokenValidity{in.valid_columns, W}
                                         : ops::TokenValidity{};

    for (std::uint32_t l = begin_layer; l < end_layer; ++l) {
        const auto& lw = w_.layers[l];
        if (!lw.loaded || lw.kv_bridge_only) { continue; }

        if (lw.engram.present) {
            block_act.reset();
            const auto slot = lw.engram.engram_slot;
            if (slot < in.engram.staged_rows.size() &&
                in.engram.staged_rows[slot].data != nullptr) {
                run_engram_injection_staged(cfg_, lw.engram, in.engram.staged_rows[slot],
                                            in.engram.active_mask, residual, ws, exec);
            }
            attn_pre_ready = false;
        }

        if (!attn_pre_ready) {
            auto pre_out = block_act.bind(
                ws, block_in, attn_coeff, plan_csa2_input_packet(cfg_, lw, l, false, T, T));
            ops::mhc_pre(residual, lw.attn_mhc.pre, mhc_params, pre_out, ws, exec, &ffn_coeff.pre);
            attn_pre_ready = true;
        }

        const bool is_decoder_layer = (l >= dec_start);
        const Tensor* floor_ptr =
            is_decoder_layer
                ? (in.decoder_swa_valid_floor.data != nullptr ? &in.decoder_swa_valid_floor
                                                              : nullptr)
                : (in.encoder_swa_valid_floor.data != nullptr ? &in.encoder_swa_valid_floor
                                                              : nullptr);

        const std::uint32_t local_idx = l - ctx_.stage_layer_begin;
        ops::Csa2TempSwaBuffer* deferred_swa =
            (local_idx < in.verify_temp_swa_bank.size() &&
             in.verify_temp_swa_bank[local_idx].data.data != nullptr)
                ? &in.verify_temp_swa_bank[local_idx]
                : nullptr;

        Csa2BatchedStepArgs csa_args{};
        csa_args.positions             = in.positions;
        csa_args.valid_columns         = in.valid_columns;
        csa_args.table_rows            = in.table_rows;
        csa_args.ctx                   = in.ctx;
        csa_args.state                 = &in.state;
        csa_args.swa_valid_floor       = floor_ptr;
        csa_args.is_kv_readonly_replay = false;
        csa_args.deferred_temp_swa_out = deferred_swa;
        csa_args.x_packet              = block_act.get();
        run_csa2_attention_batched(cfg_, w_, lw, l, rank_, comm_, block_in, csa_args, csa2_shared,
                                   block_out, ws, exec);

        auto* moe_backend = comm_.main_moe_for(l, in.moe_regime);
        const bool use_split_shared =
            (moe_backend != nullptr && moe_backend->plan_additive_output().shared_width > 0U);
        const bool want_ffn_packet =
            (moe_backend != nullptr &&
             moe_backend->accepts_hidden_packet(static_cast<std::uint32_t>(T)));
        {
            auto ffn_pre_out = block_act.bind(
                ws, block_in, ffn_coeff,
                want_ffn_packet ? plan_ffn_input_packet(lw.moe, T, T)
                                : ops::ActivationPacketPlan{});
            ops::MhcPostPreOptions mopts{};
            mopts.external_pre_mix = &attn_coeff.pre;
            ops::mhc_post_pre(residual, block_out, attn_coeff, lw.ffn_mhc.pre, mhc_params, residual,
                              ffn_pre_out, ws, exec, mopts);
        }

        // Decode / Verify tokens are never vision tokens (empty image_token_mask -> text bias).
        const std::int32_t layer_dom_max = is_decoder_layer ? dec_dom_max : enc_dom_max;
        MoeDispatchParams mdisp{};
        mdisp.rank                = rank_;
        mdisp.comm                = comm_;
        mdisp.backend             = moe_backend;
        mdisp.backend_bytes       = (in.moe_regime == comm::MoeRegime::Prefill)
                                        ? moe_ws_prefill_[l]
                                        : moe_ws_decode_[l];
        mdisp.num_experts         = tc.moe.n_routed_experts;
        mdisp.top_k               = tc.moe.n_activated_experts;
        mdisp.slot_tokens         = std::max(T, layer_dom_max);
        mdisp.ep_input_replicated = sharing_.fully_replicated;
        mdisp.graph_capture_mode  = in.graph_capture_mode;
        mdisp.zero_source         = false;
        mdisp.hidden_packet       = block_act.get();
        mdisp.split_shared_output = use_split_shared ? &shared_out : nullptr;
        run_moe_ffn(cfg_, lw.moe, mdisp, block_in, validity, block_out, ws, exec);

        const Tensor* aux_shared   = use_split_shared ? &shared_out : nullptr;
        const bool is_last_in_loop = (l + 1U >= end_layer);
        const bool next_has_engram =
            (!is_last_in_loop && (l + 1U) < w_.layers.size() && w_.layers[l + 1U].engram.present);

        if (is_last_in_loop) {
            block_act.reset();
            if (has_cont_out) {
                ops::mhc_post(residual, block_out, ffn_coeff, cont_out->residual, exec, aux_shared);
                copy_bytes_async(cont_out->pre_mix.memory_span(),
                                 ffn_coeff.pre.const_memory_span(), exec);
                return;
            }
            if (w_.owns_output_head && hidden_out.data != nullptr) {
                ops::MhcPostMeanNormOptions fn_opts{};
                fn_opts.aux_block_output = aux_shared;
                fn_opts.collapse_pre_mix = &ffn_coeff.pre;
                ops::mhc_post_mean_norm(residual, block_out, ffn_coeff, w_.final_norm,
                                        tc.norm_epsilon, hidden_out, ws, exec, fn_opts);
            } else if (in.external_residual_out.data != nullptr &&
                       in.external_pre_mix_out.data != nullptr) {
                Tensor ext_res = in.external_residual_out;
                ops::mhc_post(residual, block_out, ffn_coeff, ext_res, exec, aux_shared);
                copy_bytes_async(in.external_pre_mix_out.memory_span(),
                                 ffn_coeff.pre.const_memory_span(), exec);
            } else {
                ops::mhc_post(residual, block_out, ffn_coeff, residual, exec, aux_shared);
            }
            return;
        }

        if (next_has_engram) {
            block_act.reset();
            ops::mhc_post(residual, block_out, ffn_coeff, residual, exec, aux_shared);
            attn_pre_ready = false;
        } else {
            const std::uint32_t next_l = l + 1U;
            const std::uint32_t tap_slot =
                (in.dspark_features_out.data != nullptr && next_l < feature_slot_for_layer_.size())
                    ? feature_slot_for_layer_[next_l]
                    : UINT32_MAX;
            Tensor tap_view{};
            if (tap_slot != UINT32_MAX && in.dspark_features_out.ne[1] == T) {
                tap_view = in.dspark_features_out.slice(0, static_cast<std::int32_t>(tap_slot) * H,
                                                        H);
            }
            auto next_pre_out = block_act.bind(
                ws, block_in, attn_coeff,
                plan_csa2_input_packet(cfg_, w_.layers[next_l], next_l, false, T, T));
            ops::MhcPostPreOptions mopts{};
            mopts.mean_tap         = (tap_view.data != nullptr) ? &tap_view : nullptr;
            mopts.aux_block_output = aux_shared;
            mopts.external_pre_mix = &ffn_coeff.pre;
            ops::mhc_post_pre(residual, block_out, ffn_coeff, w_.layers[next_l].attn_mhc.pre,
                              mhc_params, residual, next_pre_out, ws, exec, mopts);
            attn_pre_ready = true;
        }
    }
}

void DeepSeekV41TextExecutor::forward_ragged(const RaggedTextStepInput& in, Tensor& hidden_out,
                                             WorkspaceArena& ws, const ExecutionView& exec) const {
    run_ragged_layers(in, ctx_.stage_layer_begin, ctx_.stage_layer_end, nullptr, nullptr,
                      hidden_out, ws, exec);
}

void DeepSeekV41TextExecutor::forward_batched(const BatchedTextStepInput& in, Tensor& hidden_out,
                                              WorkspaceArena& ws, const ExecutionView& exec) const {
    run_batched_layers(in, ctx_.stage_layer_begin, ctx_.stage_layer_end, nullptr, nullptr,
                       hidden_out, ws, exec);
}

void DeepSeekV41TextExecutor::forward_ragged_segment(std::size_t seg_idx,
                                                     const RaggedTextStepInput& in,
                                                     const ResidualContinuation* cont_in,
                                                     ResidualContinuation* cont_out,
                                                     Tensor& hidden_out, WorkspaceArena& ws,
                                                     const ExecutionView& exec) const {
    const auto& seg = engram_segments_.at(seg_idx);
    run_ragged_layers(in, seg.begin_layer, seg.end_layer, cont_out, cont_in, hidden_out, ws, exec);
}

void DeepSeekV41TextExecutor::forward_batched_segment(std::size_t seg_idx,
                                                      const BatchedTextStepInput& in,
                                                      const ResidualContinuation* cont_in,
                                                      ResidualContinuation* cont_out,
                                                      Tensor& hidden_out, WorkspaceArena& ws,
                                                      const ExecutionView& exec) const {
    const auto& seg = engram_segments_.at(seg_idx);
    run_batched_layers(in, seg.begin_layer, seg.end_layer, cont_out, cont_in, hidden_out, ws, exec);
}

void DeepSeekV41TextExecutor::commit_verify_swa(
    std::span<const ops::Csa2TempSwaBuffer> verify_temp_swa_bank, const Tensor& positions,
    const Tensor& accepted_columns, const Tensor& live_rows, const DeepSeekV41ContextViews& ctx,
    const ops::StateImageBatchView& state, const ExecutionView& exec) const {
    for (std::uint32_t l = ctx_.stage_layer_begin; l < ctx_.stage_layer_end; ++l) {
        const std::uint32_t local_idx = l - ctx_.stage_layer_begin;
        if (local_idx >= verify_temp_swa_bank.size()) { break; }
        const auto& temp_swa = verify_temp_swa_bank[local_idx];
        if (temp_swa.data.data == nullptr) { continue; }
        const auto swa_v = ctx.swa_view(cfg_, l, state);
        ops::csa2_swa_commit(swa_v, temp_swa, positions, accepted_columns, live_rows, swa_v, exec);
    }
}

} // namespace ninfer::models::deepseek_v41
