#include "deepseek_v41/execution/dspark.h"

#include "deepseek_v41/execution/csa2.h"
#include "deepseek_v41/execution/ffn.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/attention/dense.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear/grouped_linear.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/normalization.h"
#include "ninfer/ops/residual/mhc.h"
#include "ninfer/ops/rope.h"
#include "ninfer/ops/sequence.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::models::deepseek_v41 {
namespace {

[[nodiscard]] ops::ActivationConsumerDesc make_dspark_consumer(const ProjWeight& p) noexcept {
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

void run_dspark_linear(const Tensor& x_bf16, const ops::ActivationPacket* pkt, const ProjWeight& pw,
                       Tensor& dst, WorkspaceArena& ws, const ExecutionView& exec) {
    if (pkt != nullptr && pkt->opaque_storage.data != nullptr &&
        pw.policy != ops::ActivationPolicy::A16Only) {
        ops::linear(*pkt, pw.weight, dst, pw.policy, ws, exec);
    } else {
        ops::linear(x_bf16, pw.weight, dst, pw.policy, ws, exec);
    }
}

ops::ActivationPacketPlan plan_dspark_main_wkv_packet(const DsparkWeights& dw,
                                                      std::int32_t min_tokens,
                                                      std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens <= 0 || dw.layers.empty()) { return {}; }
    std::vector<ops::ActivationConsumerDesc> consumers;
    consumers.reserve(dw.layers.size());
    for (const auto& dl : dw.layers) {
        if (dl.loaded && dl.wkv.weight.qdata != nullptr) {
            consumers.push_back(make_dspark_consumer(dl.wkv));
        }
    }
    if (consumers.empty()) { return {}; }
    return ops::plan_activation_packet(consumers, min_tokens, max_tokens);
}

ops::ActivationPacketPlan plan_dspark_attn_packet(const DsparkLayerWeights& dl,
                                                  std::int32_t min_tokens,
                                                  std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens <= 0 || !dl.loaded || dl.light_swa_only) { return {}; }
    std::array<ops::ActivationConsumerDesc, 2> consumers{};
    std::size_t n = 0U;
    if (dl.wq_a.weight.qdata != nullptr) { consumers[n++] = make_dspark_consumer(dl.wq_a); }
    if (dl.wkv.weight.qdata != nullptr) { consumers[n++] = make_dspark_consumer(dl.wkv); }
    if (n == 0U) { return {}; }
    return ops::plan_activation_packet({consumers.data(), n}, min_tokens, max_tokens);
}

ops::ActivationPacketPlan plan_dspark_q_packet(const DsparkLayerWeights& dl,
                                               std::int32_t min_tokens, std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens <= 0 || !dl.loaded || dl.light_swa_only ||
        dl.wq_b.weight.qdata == nullptr) {
        return {};
    }
    const std::array<ops::ActivationConsumerDesc, 1> consumers{{make_dspark_consumer(dl.wq_b)}};
    return ops::plan_activation_packet(consumers, min_tokens, max_tokens);
}

ops::ActivationPacketPlan plan_dspark_ffn_packet(const DsparkLayerWeights& dl,
                                                 std::int32_t min_tokens,
                                                 std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens <= 0 || !dl.loaded || dl.light_swa_only ||
        dl.moe.shared.gate_up.weight.qdata == nullptr) {
        return {};
    }
    const std::array<ops::ActivationConsumerDesc, 1> consumers{
        {make_dspark_consumer(dl.moe.shared.gate_up)}};
    return ops::plan_activation_packet(consumers, min_tokens, max_tokens, {.require_bf16 = true});
}

struct DsparkBlockActivation {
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

ops::MhcParams make_dspark_mhc_params(const DeepSeekV41Config& cfg) noexcept {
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

} // namespace

DeepSeekV41DsparkExecutor::DeepSeekV41DsparkExecutor(const DeepSeekV41Config& cfg,
                                                     const DeepSeekV41ContextLayout& ctx,
                                                     const DeepSeekV41Weights& weights,
                                                     const model::ExecutionTopology& topo,
                                                     model::RankId rank, ParallelCommBindings comm,
                                                     std::int32_t max_tokens,
                                                     std::int32_t max_batch, std::int32_t device_id)
    : cfg_(cfg),
      ctx_(ctx),
      w_(weights),
      rank_(topo.rank(rank)),
      sharing_(model::compute_ep_input_sharing(topo, rank)),
      comm_(comm),
      max_tokens_(std::max<std::int32_t>(
          max_tokens, max_batch * static_cast<std::int32_t>(
                                      std::max<std::uint32_t>(1U, cfg.dspark.block_size)))) {
    if (!w_.dspark.loaded) { return; }

    // Pre-initialize constant [1, 0, ..., 0] pre_mix buffer for DSpark L0 entry (zero runtime H2D).
    const std::int32_t S = static_cast<std::int32_t>(cfg_.text.mhc.streams);
    const std::int32_t cap =
        std::max<std::int32_t>(1, max_batch * static_cast<std::int32_t>(cfg_.dspark.block_size));
    std::vector<float> h_init(static_cast<std::size_t>(S) * static_cast<std::size_t>(cap), 0.0F);
    for (std::int32_t c = 0; c < cap; ++c) { h_init[static_cast<std::size_t>(c) * S] = 1.0F; }
    init_pre_mix_buf_ = DeviceBuffer(device_id, h_init.size() * sizeof(float));
    init_pre_mix_buf_.copy_from_host(h_init.data(), init_pre_mix_buf_.size());
    init_pre_mix_ = Tensor(init_pre_mix_buf_.span(), DType::FP32, {S, cap});

    // Compute per-layer MoE workspace when Full DSpark is loaded.
    moe_workspace_.resize(w_.dspark.layers.size(), 0U);
    if (!w_.dspark.light_swa_only) {
        const std::int32_t draft_tok = cap;
        for (std::size_t d = 0U; d < w_.dspark.layers.size(); ++d) {
            const auto& dl = w_.dspark.layers[d];
            if (!dl.loaded || dl.light_swa_only) { continue; }
            moe_workspace_[d] = moe_backend_workspace_bytes(
                cfg_, dl.moe, cfg_.dspark.n_routed_experts, cfg_.dspark.n_activated_experts, rank_,
                comm_, comm_.dspark_moe_for(static_cast<std::uint32_t>(d)), draft_tok,
                sharing_.fully_replicated, comm::MoeRegime::Decode);
        }
    }
}

std::size_t DeepSeekV41DsparkExecutor::workspace_bytes(
    std::int32_t max_tokens, std::int32_t max_batch,
    const common::CoupledVocabConfig& proposal_vcfg) const {
    if (!w_.dspark.loaded) { return 0U; }
    const auto& tc            = cfg_.text;
    const auto& csa2          = tc.csa2;
    const std::int32_t H      = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t S      = static_cast<std::int32_t>(tc.mhc.streams);
    const std::int32_t D      = static_cast<std::int32_t>(csa2.head_dim);
    const std::int32_t Qr     = static_cast<std::int32_t>(csa2.q_lora_rank);
    const std::int32_t Or     = static_cast<std::int32_t>(csa2.o_lora_rank);
    const std::int32_t Hq_loc = static_cast<std::int32_t>(csa2.num_attention_heads / rank_.tp.size);
    const std::int32_t G_loc  = static_cast<std::int32_t>(csa2.o_groups / rank_.tp.size);
    const std::int32_t Kg     = static_cast<std::int32_t>(csa2.group_head_dim());
    const std::int32_t nt        = static_cast<std::int32_t>(cfg_.dspark.target_layer_ids.size());
    const std::int32_t swa_row_b = static_cast<std::int32_t>(ctx_.kv_format.swa_code_row_bytes(D));
    const bool swa_planar        = ops::Csa2KvFormat::swa_is_planar(ctx_.kv_format.swa_kv_quant);
    const std::int32_t K         = static_cast<std::int32_t>(cfg_.dspark.block_size);
    const std::int32_t B      = std::max<std::int32_t>(1, max_batch);
    const std::int32_t T_prop = B * K;

    std::size_t peak = 0U;

    // 1. Seed / Commit SWA peak (main_proj + main_norm + wkv + temp_swa)
    {
        SizingArena sa;
        (void)sa.alloc_tensor(DType::BF16, {H, max_tokens});
        (void)sa.alloc_tensor(DType::BF16, {H, max_tokens});
        if (const auto mp = plan_dspark_main_wkv_packet(w_.dspark, 1, max_tokens);
            mp.packet_bytes > 0U) {
            (void)sa.alloc_bytes(mp.packet_bytes, 256U);
        }
        (void)sa.alloc_bytes(ops::linear_workspace_capacity_bytes(
            w_.dspark.main_proj.weight.qtype, w_.dspark.main_proj.weight.layout, H, nt * H,
            w_.dspark.main_proj.policy, 1, max_tokens));
        (void)sa.alloc_tensor(DType::BF16, {D, max_tokens});
        (void)sa.alloc_tensor(DType::U8, {swa_row_b, max_tokens});
        if (swa_planar) { (void)sa.alloc_tensor(DType::FP32, {max_tokens}); }
        if (!w_.dspark.layers.empty()) {
            const auto& dl = w_.dspark.layers.front();
            (void)sa.alloc_bytes(ops::linear_workspace_capacity_bytes(
                dl.wkv.weight.qtype, dl.wkv.weight.layout, D, H, dl.wkv.policy, 1, max_tokens));
        }
        peak = std::max(peak, sa.peak_bytes());
    }

    // 2. Full propose_block peak (including concurrent cross-VTP dout scratch if vtp_replicas > 1)
    if (!w_.dspark.light_swa_only && !w_.dspark.layers.empty()) {
        SizingArena sa;
        if (proposal_vcfg.vtp_replicas > 1U && proposal_vcfg.vtp_size > 1U) {
            const std::int32_t B_eff = B * static_cast<std::int32_t>(proposal_vcfg.vtp_size);
            (void)sa.alloc_tensor(DType::I32, {K, B_eff});
            (void)sa.alloc_tensor(DType::I32, {ops::kMarkovProposalCandidates, K, B_eff});
            (void)sa.alloc_tensor(DType::FP32, {ops::kMarkovProposalCandidates, K, B_eff});
        }
        const ops::MhcGeometry mg{H, S};
        (void)sa.alloc_tensor(DType::I32, {K, B});
        (void)sa.alloc_tensor(DType::I32, {K, B});
        (void)sa.alloc_tensor(DType::BF16, {H, T_prop});
        (void)sa.alloc_tensor(DType::BF16, {H, S, T_prop});
        (void)sa.alloc_tensor(DType::BF16, {H, T_prop});
        (void)sa.alloc_tensor(DType::BF16, {H, T_prop});
        (void)sa.alloc_tensor(DType::BF16, {H, T_prop});
        // Two sets of mHC coefficients (attn + ffn: post, mix, pre)
        for (int c = 0; c < 2; ++c) {
            (void)sa.alloc_tensor(DType::FP32, {S, T_prop});
            (void)sa.alloc_tensor(DType::FP32, {S, S, T_prop});
            (void)sa.alloc_tensor(DType::FP32, {S, T_prop});
        }
        std::size_t dspark_pkt_peak = 0U;
        for (const auto& dl : w_.dspark.layers) {
            dspark_pkt_peak =
                std::max(dspark_pkt_peak, plan_dspark_attn_packet(dl, 1, T_prop).packet_bytes);
            dspark_pkt_peak =
                std::max(dspark_pkt_peak, plan_dspark_ffn_packet(dl, 1, T_prop).packet_bytes);
        }
        if (dspark_pkt_peak > 0U) { (void)sa.alloc_bytes(dspark_pkt_peak, 256U); }
        // Layer sub-peaks
        {
            auto s = sa.scope();
            const std::size_t mhc_ws = std::max({
                ops::mhc_expand_pre_workspace_capacity_bytes(mg, 1, T_prop),
                ops::mhc_post_pre_workspace_capacity_bytes(mg, 1, T_prop),
                ops::mhc_post_mean_norm_workspace_capacity_bytes(mg, 1, T_prop),
            });
            (void)sa.alloc_bytes(mhc_ws);
        }
        {
            auto s         = sa.scope();
            const auto& dl = w_.dspark.layers.front();
            (void)sa.alloc_tensor(DType::BF16, {Qr, T_prop});
            if (const auto qp = plan_dspark_q_packet(dl, 1, T_prop); qp.packet_bytes > 0U) {
                (void)sa.alloc_bytes(qp.packet_bytes, 256U);
            }
            (void)sa.alloc_tensor(DType::BF16, {Qr, T_prop});
            (void)sa.alloc_tensor(DType::BF16, {D, T_prop});
            (void)sa.alloc_tensor(DType::BF16, {Hq_loc * D, T_prop});
            (void)sa.alloc_tensor(DType::U8, {swa_row_b, T_prop});
            if (swa_planar) { (void)sa.alloc_tensor(DType::FP32, {T_prop}); }
            const std::int32_t Hq_eff =
                Hq_loc * static_cast<std::int32_t>(std::max<std::uint32_t>(1U, rank_.dcp.size));
            const auto geom = make_dspark_geometry(cfg_, static_cast<std::uint32_t>(Hq_eff),
                                                   ctx_.swa_ring_slots);
            if (rank_.dcp.size > 1U) {
                const std::int32_t dcp = static_cast<std::int32_t>(rank_.dcp.size);
                (void)sa.alloc_tensor(DType::BF16, {Hq_loc * D, T_prop, dcp});
                (void)sa.alloc_tensor(DType::BF16, {Hq_eff * D, T_prop});
                (void)sa.alloc_tensor(DType::FP32, {Hq_eff});
                (void)sa.alloc_tensor(DType::BF16, {D, Hq_eff, T_prop});
                (void)sa.alloc_tensor(DType::FP32, {Hq_eff, T_prop});
                const auto pl = ops::plan_attention_cp_packed_layout(D, Hq_loc, T_prop, dcp);
                (void)sa.alloc_bytes(pl.total_bytes * 2U);
                (void)sa.alloc_tensor(DType::BF16, {D, Hq_loc, T_prop});
            } else {
                (void)sa.alloc_tensor(DType::BF16, {D, Hq_loc, T_prop});
            }
            (void)sa.alloc_bytes(ops::csa2_attention_workspace_capacity_bytes(
                geom, ctx_.kv_format, B, 1, K));
            (void)sa.alloc_tensor(DType::BF16, {Or, G_loc, T_prop});
            (void)sa.alloc_bytes(std::max({
                ops::linear_workspace_capacity_bytes(dl.wq_a.weight.qtype, dl.wq_a.weight.layout,
                                                     Qr, H, dl.wq_a.policy, 1, T_prop),
                ops::linear_workspace_capacity_bytes(dl.wq_b.weight.qtype, dl.wq_b.weight.layout,
                                                     Hq_loc * D, Qr, dl.wq_b.policy, 1, T_prop),
                ops::grouped_linear_workspace_capacity_bytes(
                    dl.wo_a.weight.qtype, dl.wo_a.weight.layout, G_loc, Or, Kg, dl.wo_a.policy, 1,
                    T_prop),
                ops::linear_workspace_capacity_bytes(dl.wo_b.weight.qtype, dl.wo_b.weight.layout,
                                                     H, G_loc * Or, dl.wo_b.policy, 1, T_prop),
            }));
        }
        {
            auto s = sa.scope();
            std::size_t max_moe = 0U;
            for (const std::size_t b_ws : moe_workspace_) { max_moe = std::max(max_moe, b_ws); }
            (void)sa.alloc_bytes(max_moe);
        }
        {
            auto s = sa.scope();
            (void)sa.alloc_tensor(DType::BF16, {H, B, K});
            (void)sa.alloc_bytes(common::CoupledVocabExecutor::markov_workspace_bytes(proposal_vcfg));
        }
        peak = std::max(peak, sa.peak_bytes());
    }

    return peak;
}

void DeepSeekV41DsparkExecutor::seed_prefill_swa(const Tensor& dspark_features,
                                                 const ops::RaggedBatchView& batch,
                                                 const DeepSeekV41ContextViews& ctx,
                                                 const ops::StateImageBatchView& state,
                                                 WorkspaceArena& ws,
                                                 const ExecutionView& exec) const {
    if (!w_.dspark.loaded || !ctx_.owns_dspark_swa || batch.total_tokens <= 0) { return; }
    const auto& tc         = cfg_.text;
    const std::int32_t H   = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D   = static_cast<std::int32_t>(tc.csa2.head_dim);
    const std::int32_t N   = batch.total_tokens;
    const std::int32_t swa = static_cast<std::int32_t>(ctx_.kv_format.swa_code_row_bytes(D));

    auto sc = ws.scope();
    Tensor main_proj_out = ws.alloc_tensor(DType::BF16, {H, N});
    ops::linear(dspark_features, w_.dspark.main_proj.weight, main_proj_out,
                w_.dspark.main_proj.policy, ws, exec);
    const auto main_plan = plan_dspark_main_wkv_packet(w_.dspark, N, N);
    Tensor main_x{};
    ops::ActivationPacket main_pkt{};
    const ops::ActivationPacket* main_pkt_ptr = nullptr;
    if (main_plan.packet_bytes > 0U) {
        main_pkt.opaque_storage = ws.alloc_bytes(main_plan.packet_bytes, 256U);
        main_pkt.k              = H;
        main_pkt.tokens         = N;
        if (main_plan.requires_bf16) {
            main_x             = ws.alloc_tensor(DType::BF16, {H, N});
            main_pkt.bf16_view = main_x;
        }
        ops::rmsnorm_to_packet(main_proj_out, w_.dspark.main_norm, main_plan, main_pkt, exec,
                               ops::RmsNormOptions{.epsilon = tc.norm_epsilon});
        main_pkt_ptr = &main_pkt;
    } else {
        main_x = ws.alloc_tensor(DType::BF16, {H, N});
        ops::rmsnorm(main_proj_out, w_.dspark.main_norm, main_x, exec,
                     ops::RmsNormOptions{.epsilon = tc.norm_epsilon});
    }

    Tensor kv_raw = ws.alloc_tensor(DType::BF16, {D, N});
    ops::Csa2TempSwaBuffer temp_swa{};
    temp_swa.head_dim = D;
    temp_swa.quant    = ctx_.kv_format.swa_kv_quant;
    temp_swa.data     = ws.alloc_tensor(DType::U8, {swa, N});
    if (ops::Csa2KvFormat::swa_is_planar(temp_swa.quant)) {
        temp_swa.scales = ws.alloc_tensor(DType::FP32, {N});
    }
    const auto rope   = make_dspark_rope_spec(cfg_, D, false);

    for (std::uint32_t d = 0U; d < w_.dspark.layers.size(); ++d) {
        const auto& dl = w_.dspark.layers[d];
        if (!dl.loaded) { continue; }
        run_dspark_linear(main_x, main_pkt_ptr, dl.wkv, kv_raw, ws, exec);
        ops::csa2_swa_prepare(kv_raw, dl.kv_norm, tc.norm_epsilon, rope, batch, temp_swa, exec);
        const auto swa_v = ctx.dspark_swa_view(cfg_, d, state);
        ops::csa2_swa_commit(swa_v, temp_swa, batch, swa_v, exec);
    }
}

void DeepSeekV41DsparkExecutor::commit_batched_swa(
    const Tensor& dspark_features, const Tensor& positions, const Tensor& valid_columns,
    const Tensor& accepted_columns, const Tensor& live_rows, const DeepSeekV41ContextViews& ctx,
    const ops::StateImageBatchView& state, WorkspaceArena& ws, const ExecutionView& exec) const {
    if (!w_.dspark.loaded || !ctx_.owns_dspark_swa || positions.numel() <= 0) { return; }
    const auto& tc         = cfg_.text;
    const std::int32_t H   = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t D   = static_cast<std::int32_t>(tc.csa2.head_dim);
    const std::int32_t W   = positions.ne[0];
    const std::int32_t B   = positions.ne[1];
    const std::int32_t T   = W * B;
    const std::int32_t swa = static_cast<std::int32_t>(ctx_.kv_format.swa_code_row_bytes(D));

    auto sc = ws.scope();
    Tensor main_proj_out = ws.alloc_tensor(DType::BF16, {H, T});
    ops::linear(dspark_features, w_.dspark.main_proj.weight, main_proj_out,
                w_.dspark.main_proj.policy, ws, exec);
    const auto main_plan = plan_dspark_main_wkv_packet(w_.dspark, T, T);
    Tensor main_x{};
    ops::ActivationPacket main_pkt{};
    const ops::ActivationPacket* main_pkt_ptr = nullptr;
    if (main_plan.packet_bytes > 0U) {
        main_pkt.opaque_storage = ws.alloc_bytes(main_plan.packet_bytes, 256U);
        main_pkt.k              = H;
        main_pkt.tokens         = T;
        if (main_plan.requires_bf16) {
            main_x             = ws.alloc_tensor(DType::BF16, {H, T});
            main_pkt.bf16_view = main_x;
        }
        ops::rmsnorm_to_packet(main_proj_out, w_.dspark.main_norm, main_plan, main_pkt, exec,
                               ops::RmsNormOptions{.epsilon = tc.norm_epsilon});
        main_pkt_ptr = &main_pkt;
    } else {
        main_x = ws.alloc_tensor(DType::BF16, {H, T});
        ops::rmsnorm(main_proj_out, w_.dspark.main_norm, main_x, exec,
                     ops::RmsNormOptions{.epsilon = tc.norm_epsilon});
    }

    Tensor kv_raw = ws.alloc_tensor(DType::BF16, {D, T});
    ops::Csa2TempSwaBuffer temp_swa{};
    temp_swa.head_dim = D;
    temp_swa.quant    = ctx_.kv_format.swa_kv_quant;
    temp_swa.data     = ws.alloc_tensor(DType::U8, {swa, W, B});
    if (ops::Csa2KvFormat::swa_is_planar(temp_swa.quant)) {
        temp_swa.scales = ws.alloc_tensor(DType::FP32, {W, B});
    }
    const auto rope   = make_dspark_rope_spec(cfg_, D, false);

    for (std::uint32_t d = 0U; d < w_.dspark.layers.size(); ++d) {
        const auto& dl = w_.dspark.layers[d];
        if (!dl.loaded) { continue; }
        run_dspark_linear(main_x, main_pkt_ptr, dl.wkv, kv_raw, ws, exec);
        ops::csa2_swa_prepare(kv_raw.view({D, W, B}), dl.kv_norm, tc.norm_epsilon, rope, positions,
                              valid_columns, temp_swa, exec);
        const auto swa_v = ctx.dspark_swa_view(cfg_, d, state);
        ops::csa2_swa_commit(swa_v, temp_swa, positions, accepted_columns, live_rows, swa_v, exec);
    }
}

void DeepSeekV41DsparkExecutor::propose_block(
    const DsparkProposeInput& in, const common::CoupledVocabExecutor& proposal_vocab,
    DsparkProposeOutputs& out, WorkspaceArena& ws, const ExecutionView& exec) const {
    if (!w_.dspark.loaded || w_.dspark.light_swa_only) {
        throw std::logic_error("DeepSeekV41DsparkExecutor::propose_block requires full DSpark weights");
    }
    const auto& tc            = cfg_.text;
    const auto& csa2          = tc.csa2;
    const std::int32_t H      = static_cast<std::int32_t>(tc.hidden_size);
    const std::int32_t S      = static_cast<std::int32_t>(tc.mhc.streams);
    const std::int32_t D      = static_cast<std::int32_t>(csa2.head_dim);
    const std::int32_t Qr     = static_cast<std::int32_t>(csa2.q_lora_rank);
    const std::int32_t Or     = static_cast<std::int32_t>(csa2.o_lora_rank);
    const std::int32_t Hq_loc = static_cast<std::int32_t>(csa2.num_attention_heads / rank_.tp.size);
    const std::int32_t G_loc  = static_cast<std::int32_t>(csa2.o_groups / rank_.tp.size);
    const std::int32_t Kg     = static_cast<std::int32_t>(csa2.group_head_dim());
    const std::int32_t K      = static_cast<std::int32_t>(cfg_.dspark.block_size);
    const std::int32_t B      = in.anchors.ne[0];
    const std::int32_t T         = K * B;
    const std::int32_t swa_row_b = static_cast<std::int32_t>(ctx_.kv_format.swa_code_row_bytes(D));
    const auto mhc_params        = make_dspark_mhc_params(cfg_);

    auto sc = ws.scope();

    // 1. Prepare 5-token masked block: [anchor, noise_id, noise_id, noise_id, noise_id]
    //    at positions [base_pos, base_pos+1, ..., base_pos+4].
    Tensor block_ids = ws.alloc_tensor(DType::I32, {K, B});
    Tensor block_pos = ws.alloc_tensor(DType::I32, {K, B});
    if (!in.zero_source) {
        ops::prepare_masked_block(in.anchors, in.sampling.positions_local, in.valid_columns,
                                  cfg_.dspark.noise_token_id, block_ids, block_pos, exec);
    } else {
        zero_device_bytes_kernel_async(block_ids.memory_span(), exec);
        zero_device_bytes_kernel_async(block_pos.memory_span(), exec);
    }

    // 2. Embed 5-token block using replicated token_embedding -> mhc_expand_pre with [1,0,0,0].
    Tensor emb = ws.alloc_tensor(DType::BF16, {H, T});
    if (!in.zero_source) {
        ops::embedding(block_ids.view({T}), w_.token_embedding, emb, exec);
    } else {
        zero_device_bytes_kernel_async(emb.memory_span(), exec);
    }

    Tensor residual  = ws.alloc_tensor(DType::BF16, {H, S, T});
    Tensor block_in  = ws.alloc_tensor(DType::BF16, {H, T});
    Tensor block_out = ws.alloc_tensor(DType::BF16, {H, T});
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

    Tensor init_pre = init_pre_mix_.slice(1, 0, T);
    DsparkBlockActivation block_act;
    if (!in.zero_source) {
        auto pre_out = block_act.bind(ws, block_in, attn_coeff,
                                      plan_dspark_attn_packet(w_.dspark.layers[0], T, T));
        ops::mhc_expand_pre(emb, w_.dspark.layers[0].attn_mhc.pre, mhc_params, residual, pre_out,
                            ws, exec, &init_pre);
    }

    const auto rope_spec     = make_dspark_rope_spec(cfg_, D, false);
    const auto inv_rope_spec = make_dspark_rope_spec(cfg_, D, true);
    bool last_split_shared   = false;

    for (std::uint32_t d = 0U; d < w_.dspark.layers.size(); ++d) {
        const auto& dl         = w_.dspark.layers[d];
        auto* dspark_moe       = comm_.dspark_moe_for(d);
        const bool use_split_shared =
            (dspark_moe != nullptr && dspark_moe->plan_additive_output().shared_width > 0U);
        last_split_shared = use_split_shared;

        // 3a. DSpark Attention (separate wq_a & wkv, bidirectional_temp_kv=true, NO swa_commit!)
        if (!in.zero_source) {
            {
                auto sa = ws.scope();
                Tensor qr_raw = ws.alloc_tensor(DType::BF16, {Qr, T});
                Tensor kv_raw = ws.alloc_tensor(DType::BF16, {D, T});
                run_dspark_linear(block_in, block_act.get(), dl.wq_a, qr_raw, ws, exec);
                run_dspark_linear(block_in, block_act.get(), dl.wkv, kv_raw, ws, exec);

                const auto qr_plan = plan_dspark_q_packet(dl, T, T);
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
                    ops::rmsnorm_to_packet(qr_raw, dl.q_norm, qr_plan, qr_pkt, exec,
                                           ops::RmsNormOptions{.epsilon = tc.norm_epsilon});
                    qr_pkt_ptr = &qr_pkt;
                } else {
                    qr = ws.alloc_tensor(DType::BF16, {Qr, T});
                    ops::rmsnorm(qr_raw, dl.q_norm, qr, exec,
                                 ops::RmsNormOptions{.epsilon = tc.norm_epsilon});
                }

                Tensor q_flat = ws.alloc_tensor(DType::BF16, {Hq_loc * D, T});
                run_dspark_linear(qr, qr_pkt_ptr, dl.wq_b, q_flat, ws, exec);
                Tensor q = q_flat.view({D, Hq_loc, T});
                ops::rope(block_pos.view({T}), rope_spec, q, exec);

                ops::Csa2TempSwaBuffer temp_swa{};
                temp_swa.head_dim = D;
                temp_swa.quant    = ctx_.kv_format.swa_kv_quant;
                temp_swa.data     = ws.alloc_tensor(DType::U8, {swa_row_b, K, B});
                if (ops::Csa2KvFormat::swa_is_planar(temp_swa.quant)) {
                    temp_swa.scales = ws.alloc_tensor(DType::FP32, {K, B});
                }
                ops::csa2_swa_prepare(kv_raw.view({D, K, B}), dl.kv_norm, tc.norm_epsilon,
                                      rope_spec, block_pos, in.valid_columns, temp_swa, exec);

                const auto before_swa = in.ctx->dspark_swa_view(cfg_, d, in.state);
                const Tensor* floor_ptr =
                    in.swa_valid_floor.data != nullptr ? &in.swa_valid_floor : nullptr;

                Tensor o_grouped_in{};
                ops::ActivationPacket wo_a_pkt{};
                bool use_fused_wo_a_pkt = false;
                const auto wo_a_plan =
                    plan_wo_a_packet(cfg_, dl.wo_a, static_cast<std::uint32_t>(G_loc), T);

                if (rank_.dcp.size == 1U) {
                    const auto geom = make_dspark_geometry(cfg_, static_cast<std::uint32_t>(Hq_loc),
                                                           ctx_.swa_ring_slots);
                    ops::Csa2AttentionOptions aopts{};
                    aopts.attn_sink             = &dl.attn_sink;
                    aopts.swa_valid_floor       = floor_ptr;
                    aopts.bidirectional_temp_kv = true;
                    aopts.inverse_rope          = &inv_rope_spec;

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
                        o_buf = ws.alloc_tensor(DType::BF16, {D, Hq_loc, K, B});
                    }

                    ops::csa2_attention(q.view({D, Hq_loc, K, B}), before_swa, temp_swa, nullptr,
                                        nullptr, block_pos, in.valid_columns, Tensor{}, geom,
                                        ctx_.kv_format, ws, o_buf, exec, aopts);
                    if (!use_fused_wo_a_pkt) { o_grouped_in = o_buf.view({Kg, G_loc, T}); }
                } else {
                    const std::int32_t dcp    = static_cast<std::int32_t>(rank_.dcp.size);
                    const std::int32_t Hq_dcp = Hq_loc * dcp;
                    const auto geom = make_dspark_geometry(cfg_, static_cast<std::uint32_t>(Hq_dcp),
                                                           ctx_.swa_ring_slots);

                    Tensor q_gathered = ws.alloc_tensor(DType::BF16, {Hq_loc * D, T, dcp});
                    group_all_gather(comm_.dcp_group, q_flat, q_gathered, exec);
                    Tensor q_dcp_flat = ws.alloc_tensor(DType::BF16, {Hq_dcp * D, T});
                    ops::concat_outer_to_inner(q_gathered, q_dcp_flat, exec);

                    Tensor sink_dcp = ws.alloc_tensor(DType::FP32, {Hq_dcp});
                    group_all_gather(comm_.dcp_group, dl.attn_sink, sink_dcp, exec);

                    Tensor o_partial   = ws.alloc_tensor(DType::BF16, {D, Hq_dcp, K, B});
                    Tensor lse_partial = ws.alloc_tensor(DType::FP32, {Hq_dcp, K, B});
                    ops::Csa2AttentionOptions aopts{};
                    aopts.attn_sink             = (rank_.kv_cp.rank == 0U) ? &sink_dcp : nullptr;
                    aopts.swa_valid_floor       = floor_ptr;
                    aopts.bidirectional_temp_kv = true;
                    aopts.lse_out               = &lse_partial;
                    aopts.inverse_rope          = &inv_rope_spec;

                    ops::csa2_attention(q_dcp_flat.view({D, Hq_dcp, K, B}), before_swa, temp_swa,
                                        nullptr, nullptr, block_pos, in.valid_columns, Tensor{},
                                        geom, ctx_.kv_format, ws, o_partial, exec, aopts);

                    const auto pl      = ops::plan_attention_cp_packed_layout(D, Hq_loc, T, dcp);
                    Tensor packed_send = ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(pl.total_bytes)});
                    Tensor packed_recv = ws.alloc_tensor(DType::U8, {static_cast<std::int32_t>(pl.total_bytes)});
                    ops::attention_cp_pack_o_lse(o_partial.view({D, Hq_dcp, T}),
                                                 lse_partial.view({Hq_dcp, T}),
                                                 ops::AttentionCpSplitAxis::Heads, dcp, packed_send,
                                                 exec);
                    group_all_to_all(comm_.dcp_group, packed_send, packed_recv,
                                     pl.peer_stride_bytes, exec);
                    Tensor o_merged = ws.alloc_tensor(DType::BF16, {D, Hq_loc, T});
                    ops::attention_lse_merge_packed(packed_recv, dcp, o_merged, exec);
                    o_grouped_in = o_merged.view({Kg, G_loc, T});
                }

                Tensor o_mid = ws.alloc_tensor(DType::BF16, {Or, G_loc, T});
                if (use_fused_wo_a_pkt) {
                    ops::grouped_linear(wo_a_pkt, dl.wo_a.weight, o_mid, dl.wo_a.policy, ws, exec);
                } else {
                    ops::grouped_linear(o_grouped_in, dl.wo_a.weight, o_mid, dl.wo_a.policy, ws,
                                        exec);
                }
                ops::linear(o_mid.view({G_loc * Or, T}), dl.wo_b.weight, block_out, dl.wo_b.policy,
                            ws, exec);
                group_all_reduce_sum(comm_.tp_group, block_out, exec);
            }

            // Attention -> FFN mhc_post_pre (interleaved pre_mix = &attn_coeff.pre)
            auto ffn_pre_out =
                block_act.bind(ws, block_in, ffn_coeff, plan_dspark_ffn_packet(dl, T, T));
            ops::MhcPostPreOptions mopts{};
            mopts.external_pre_mix = &attn_coeff.pre;
            ops::mhc_post_pre(residual, block_out, attn_coeff, dl.ffn_mhc.pre, mhc_params, residual,
                              ffn_pre_out, ws, exec, mopts);
        }

        // 3b. DSpark MoE (128E top-3, NO image_mask / NO bias_vl!)
        MoeDispatchParams mdisp{};
        mdisp.rank                = rank_;
        mdisp.comm                = comm_;
        mdisp.backend             = dspark_moe;
        mdisp.backend_bytes       = moe_workspace_[d];
        mdisp.num_experts         = cfg_.dspark.n_routed_experts;
        mdisp.top_k               = cfg_.dspark.n_activated_experts;
        mdisp.slot_tokens         = T;
        mdisp.ep_input_replicated = sharing_.fully_replicated;
        mdisp.graph_capture_mode  = in.graph_capture_mode;
        mdisp.zero_source         = in.zero_source;
        mdisp.hidden_packet       = block_act.get();
        mdisp.split_shared_output = use_split_shared ? &shared_out : nullptr;

        const ops::TokenValidity validity =
            in.zero_source ? ops::TokenValidity{}
                           : ops::TokenValidity{in.valid_columns, K};
        run_moe_ffn(cfg_, dl.moe, mdisp, block_in, validity, block_out, ws, exec);

        // 3c. FFN -> next DSpark layer (or mtp.2 exit collapse with ffn_coeff.pre)
        if (!in.zero_source && d + 1U < w_.dspark.layers.size()) {
            auto next_pre_out = block_act.bind(
                ws, block_in, attn_coeff,
                plan_dspark_attn_packet(w_.dspark.layers[d + 1U], T, T));
            ops::MhcPostPreOptions mopts{};
            mopts.aux_block_output = use_split_shared ? &shared_out : nullptr;
            mopts.external_pre_mix = &ffn_coeff.pre;
            ops::mhc_post_pre(residual, block_out, ffn_coeff, w_.dspark.layers[d + 1U].attn_mhc.pre,
                              mhc_params, residual, next_pre_out, ws, exec, mopts);
        }
    }
    block_act.reset();

    // 4. Final collapse at mtp.2 exit with ffn_coeff.pre + final_norm (model.py:1147-1148).
    Tensor norm_x = ws.alloc_tensor(DType::BF16, {H, T});
    if (!in.zero_source) {
        ops::MhcPostMeanNormOptions fn_opts{};
        fn_opts.aux_block_output = last_split_shared ? &shared_out : nullptr;
        fn_opts.collapse_pre_mix = &ffn_coeff.pre;
        ops::mhc_post_mean_norm(residual, block_out, ffn_coeff, w_.dspark.final_norm,
                                tc.norm_epsilon, norm_x, ws, exec, fn_opts);
    } else {
        zero_device_bytes_kernel_async(norm_x.memory_span(), exec);
    }

    // 5. Transpose [H, K=5, B] -> step-major [H, B, K=5] for CoupledVocabExecutor::propose_markov_block.
    Tensor step_major{};
    if (B == 1) {
        step_major = norm_x.view({H, 1, K});
    } else {
        step_major = ws.alloc_tensor(DType::BF16, {H, B, K});
        const std::size_t col_bytes = static_cast<std::size_t>(H) * 2U;
        const std::size_t src_pitch = static_cast<std::size_t>(K) * col_bytes;
        const std::size_t step_span = static_cast<std::size_t>(B) * col_bytes;
        const auto src_span         = norm_x.const_memory_span();
        const auto dst_span         = step_major.memory_span();
        for (std::int32_t s = 0; s < K; ++s) {
            const std::size_t src_off = static_cast<std::size_t>(s) * col_bytes;
            copy_rows_async(dst_span.subspan(static_cast<std::size_t>(s) * step_span, step_span),
                            col_bytes, src_span.subspan(src_off, src_span.bytes - src_off),
                            src_pitch, col_bytes, static_cast<std::uint32_t>(B), exec);
        }
    }

    // 6. 5-step Markov proposal via CoupledVocabExecutor (prefers FP8_ROW proposal/head when loaded).
    proposal_vocab.propose_markov_block(
        step_major, w_.dspark.dspark_head.weight, w_.dspark.markov_embed, w_.dspark.markov_head,
        in.sampling.rows_all_dev, in.sampling.masks, in.anchors, in.sampling.positions_all,
        in.sampling.nonces_all, in.sampling.live_rows_all, out.drafts, out.proposal_ids,
        out.proposal_probs, ws, exec);
}

} // namespace ninfer::models::deepseek_v41
