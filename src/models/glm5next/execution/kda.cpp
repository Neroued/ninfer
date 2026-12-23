#include "glm5next/execution/kda.h"

#include "ninfer/core/transfer.h"
#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/kda.h"
#include "ninfer/ops/normalization.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::models::glm5next {
namespace {

bool can_use_linear_pair(const ProjWeight& a, const ProjWeight& b) noexcept {
    return a.weight.n == b.weight.n && a.weight.k == b.weight.k &&
           a.weight.qtype == b.weight.qtype && a.weight.layout == b.weight.layout &&
           a.policy == b.policy;
}

std::int32_t control_slot_rows(KdaControlSlot slot, std::int32_t local_heads,
                               std::int32_t lowrank) noexcept {
    return slot == KdaControlSlot::Beta ? local_heads : lowrank;
}

bool can_use_control_linear_split(const KdaLayerWeights& w, std::int32_t local_heads,
                                  std::int32_t lowrank) noexcept {
    if (!w.control_fused) { return false; }
    const auto& cw     = w.control.weight;
    std::int32_t align = 128;
    switch (cw.layout) {
    case QuantLayout::Contiguous:
    case QuantLayout::RowSplit:
    case QuantLayout::RowGroupScale:
        align = 16;
        break;
    case QuantLayout::RowScale:
        align = (cw.k % 128 == 0) ? 16 : 32;
        break;
    case QuantLayout::BlockScaleM64K64:
        align = 64;
        break;
    case QuantLayout::BlockScaleM128K128:
    default:
        align = 128;
        break;
    }
    return (local_heads % align) == 0 && (lowrank % align) == 0;
}

std::size_t linear_ws(const ProjWeight& p, std::int32_t max_tokens) {
    const auto& w = p.weight;
    return ops::linear_workspace_capacity_bytes(w.qtype, w.layout, w.n, w.k, p.policy, 1,
                                                max_tokens);
}

} // namespace

ops::LinearAttentionGeometry kda_geometry(const TextConfig& cfg,
                                          const Glm5NextContextLayout& ctx) noexcept {
    return ops::LinearAttentionGeometry{
        .key_dim     = static_cast<std::int32_t>(cfg.kda.head_dim),
        .value_dim   = static_cast<std::int32_t>(cfg.kda.head_dim),
        .qk_heads    = static_cast<std::int32_t>(ctx.local_kda_heads),
        .value_heads = static_cast<std::int32_t>(ctx.local_kda_heads),
    };
}

std::size_t kda_workspace_bytes(const TextConfig& cfg, const Glm5NextContextLayout& ctx,
                                const KdaLayerWeights& w, std::int32_t max_tokens,
                                std::int32_t max_batch) {
    if (max_tokens <= 0 || max_batch <= 0) {
        throw std::invalid_argument("glm5next: KDA workspace requires positive extents");
    }
    const auto geom     = kda_geometry(cfg, ctx);
    const auto d        = geom.key_dim;
    const auto h_loc    = geom.value_heads;
    const auto w_loc    = static_cast<std::int32_t>(ctx.local_kda_width);
    const auto conv_ch  = static_cast<std::int32_t>(ctx.local_kda_conv_ch);
    const auto lowrank  = static_cast<std::int32_t>(cfg.kda.gate_lowrank);
    const auto st_dtype = ctx.state_field(ctx.kda_recurrent_field_idx).dtype;

    SizingArena arena;
    (void)arena.alloc_tensor(DType::BF16, {w_loc, max_tokens}); // gate
    (void)arena.alloc_tensor(DType::BF16, {w_loc, max_tokens}); // rec_out

    {
        auto body = arena.scope();
        (void)arena.alloc_tensor(DType::BF16, {w_loc, max_tokens}); // q_flat
        (void)arena.alloc_tensor(DType::BF16, {w_loc, max_tokens}); // k_flat
        (void)arena.alloc_tensor(DType::BF16, {w_loc, max_tokens}); // v_flat
        {
            auto conv_sc = arena.scope();
            (void)arena.alloc_tensor(DType::BF16, {conv_ch, max_tokens}); // qkv_buf
            (void)arena.alloc_bytes(linear_ws(w.qkv, max_tokens));
        }
        (void)arena.alloc_tensor(DType::BF16, {h_loc, max_tokens}); // beta
        (void)arena.alloc_tensor(DType::BF16, {w_loc, max_tokens}); // forget
        {
            auto ctrl_sc = arena.scope();
            (void)arena.alloc_tensor(DType::BF16, {lowrank, max_tokens}); // forget_lr
            (void)arena.alloc_tensor(DType::BF16, {lowrank, max_tokens}); // gate_lr
            std::size_t ctrl_ws = 0U;
            if (can_use_control_linear_split(w, h_loc, lowrank)) {
                const std::array<std::int32_t, 3> segs{
                    control_slot_rows(w.control_order[0], h_loc, lowrank),
                    control_slot_rows(w.control_order[1], h_loc, lowrank),
                    control_slot_rows(w.control_order[2], h_loc, lowrank),
                };
                const auto& cw = w.control.weight;
                ctrl_ws        = ops::linear_split_workspace_capacity_bytes(
                    cw.qtype, cw.layout, segs, cw.k, w.control.policy, 1, max_tokens);
            } else if (w.control_fused) {
                SizingArena fused_a;
                (void)fused_a.alloc_tensor(DType::BF16, {h_loc + 2 * lowrank, max_tokens});
                (void)fused_a.alloc_bytes(linear_ws(w.control, max_tokens));
                ctrl_ws = fused_a.peak_bytes();
            } else {
                ctrl_ws = std::max({linear_ws(w.beta, max_tokens),
                                    linear_ws(w.forget_a, max_tokens),
                                    linear_ws(w.gate_a, max_tokens)});
            }
            std::size_t pair_ws = 0U;
            if (can_use_linear_pair(w.forget_b, w.gate_b)) {
                const auto& fw = w.forget_b.weight;
                pair_ws        = ops::linear_pair_workspace_capacity_bytes(
                    fw.qtype, fw.layout, fw.n, fw.k, w.forget_b.policy, 1, max_tokens);
            } else {
                pair_ws = std::max(linear_ws(w.forget_b, max_tokens),
                                   linear_ws(w.gate_b, max_tokens));
            }
            (void)arena.alloc_bytes(std::max(ctrl_ws, pair_ws));
        }
        {
            auto rec_sc = arena.scope();
            const std::size_t rec_ws = std::max(
                ops::kda_workspace_capacity_bytes(geom, 1, max_tokens, st_dtype),
                ops::kda_ragged_workspace_capacity_bytes(geom, 1, max_tokens, 1, max_batch,
                                                         st_dtype));
            (void)arena.alloc_bytes(rec_ws);
        }
    }

    {
        auto out_sc               = arena.scope();
        const auto& out_w         = w.output.weight;
        const std::size_t lin_ws  = linear_ws(w.output, max_tokens);
        {
            auto bf_sc = arena.scope();
            (void)arena.alloc_tensor(DType::BF16, {w_loc, max_tokens}); // normed
            (void)arena.alloc_bytes(lin_ws);
        }
        if (d == 64 || d == 128 || d == 256) {
            const std::array<ops::ActivationConsumerDesc, 1> cons{{
                {out_w.qtype, out_w.layout, w.output.policy, out_w.k, out_w.input_scale, out_w.n},
            }};
            const auto pkt_plan = ops::plan_activation_packet(cons, 1, max_tokens);
            if (pkt_plan.packet_bytes > 0U) {
                auto pkt_sc = arena.scope();
                (void)arena.alloc_bytes(pkt_plan.packet_bytes, 256U);
                (void)arena.alloc_bytes(lin_ws);
            }
        }
    }

    return arena.peak_bytes();
}

void run_kda(const TextConfig& cfg, const Glm5NextContextLayout& ctx, const KdaLayerWeights& w,
             const Tensor& input, const TextBatch& step, const ops::StateImageBatchView& state,
             std::uint32_t local_kda_ord, const ops::LinearReplayRecordView* records,
             Tensor& output, WorkspaceArena& ws, const ExecutionView& exec,
             const ops::ActivationPacket* input_packet) {
    auto scope       = ws.scope();
    const auto geom  = kda_geometry(cfg, ctx);
    const auto d     = geom.key_dim;
    const auto h_loc = geom.value_heads;
    const auto w_loc = static_cast<std::int32_t>(ctx.local_kda_width);
    const auto c_ch  = static_cast<std::int32_t>(ctx.local_kda_conv_ch);
    const auto r_dim = static_cast<std::int32_t>(cfg.kda.gate_lowrank);
    const auto t     = step.width;
    const auto b     = step.batch;
    const auto m     = step.tokens();

    Tensor gate    = ws.alloc_tensor(DType::BF16, {w_loc, m});
    Tensor rec_out = ws.alloc_tensor(DType::BF16, {w_loc, m});

    {
        auto body     = ws.scope();
        Tensor q_flat = ws.alloc_tensor(DType::BF16, {w_loc, m});
        Tensor k_flat = ws.alloc_tensor(DType::BF16, {w_loc, m});
        Tensor v_flat = ws.alloc_tensor(DType::BF16, {w_loc, m});

        {
            auto conv_sc   = ws.scope();
            Tensor qkv_buf = ws.alloc_tensor(DType::BF16, {c_ch, m});
            {
                auto lin_sc = ws.scope();
                if (input_packet) {
                    ops::linear(*input_packet, w.qkv.weight, qkv_buf, w.qkv.policy, ws, exec);
                } else {
                    ops::linear(input, w.qkv.weight, qkv_buf, w.qkv.policy, ws, exec);
                }
            }
            const ops::LinearStateView conv_state{state, ctx.state_field(ctx.kda_conv_field_idx),
                                                  local_kda_ord};
            const ops::CausalConvOptions conv_opts{
                .width         = static_cast<std::int32_t>(cfg.kda.conv_width),
                .apply_silu    = true,
                .pdl_dependent = true,
            };
            if (step.ragged != nullptr) {
                ops::causal_conv1d_silu(qkv_buf, w.convolution, *step.ragged, conv_state,
                                        ops::CausalConvSplitOutputs{q_flat, k_flat, v_flat}, exec,
                                        conv_opts);
            } else if (records != nullptr) {
                auto lv = records->layer(static_cast<std::int32_t>(local_kda_ord), b);
                ops::causal_conv1d_silu_record(
                    qkv_buf.view({c_ch, t, b}), w.convolution, conv_state, step.valid_columns,
                    lv.conv,
                    ops::CausalConvSplitOutputs{q_flat.view({w_loc, t, b}),
                                                k_flat.view({w_loc, t, b}),
                                                v_flat.view({w_loc, t, b})},
                    exec, conv_opts);
            } else {
                ops::causal_conv1d_silu(qkv_buf.view({c_ch, t, b}), w.convolution, conv_state,
                                        step.valid_columns,
                                        ops::CausalConvSplitOutputs{q_flat.view({w_loc, t, b}),
                                                                    k_flat.view({w_loc, t, b}),
                                                                    v_flat.view({w_loc, t, b})},
                                        exec, conv_opts);
            }
        }

        Tensor beta   = ws.alloc_tensor(DType::BF16, {h_loc, m});
        Tensor forget = ws.alloc_tensor(DType::BF16, {w_loc, m});
        {
            auto ctrl_sc     = ws.scope();
            Tensor forget_lr = ws.alloc_tensor(DType::BF16, {r_dim, m});
            Tensor gate_lr   = ws.alloc_tensor(DType::BF16, {r_dim, m});
            auto slot_tensor = [&](KdaControlSlot slot) -> Tensor {
                switch (slot) {
                case KdaControlSlot::Beta: return beta;
                case KdaControlSlot::ForgetA: return forget_lr;
                case KdaControlSlot::GateA: return gate_lr;
                }
                return beta;
            };
            {
                auto lin_sc = ws.scope();
                if (can_use_control_linear_split(w, h_loc, r_dim)) {
                    const std::array<ops::SplitOutputSlice, 3> slices{{
                        {slot_tensor(w.control_order[0]), 0, 0},
                        {slot_tensor(w.control_order[1]), 0, 0},
                        {slot_tensor(w.control_order[2]), 0, 0},
                    }};
                    ops::linear_split(input, w.control.weight, slices, w.control.policy, ws, exec);
                } else if (w.control_fused) {
                    const std::int32_t total_rows = h_loc + 2 * r_dim;
                    Tensor ctrl_buf               = ws.alloc_tensor(DType::BF16, {total_rows, m});
                    {
                        auto gemm_sc = ws.scope();
                        ops::linear(input, w.control.weight, ctrl_buf, w.control.policy, ws, exec);
                    }
                    const std::size_t src_pitch = static_cast<std::size_t>(total_rows) * 2U;
                    std::size_t row_off         = 0U;
                    for (const KdaControlSlot slot : w.control_order) {
                        Tensor dst                 = slot_tensor(slot);
                        const std::size_t seg_rows = static_cast<std::size_t>(dst.ne[0]);
                        const std::size_t width    = seg_rows * 2U;
                        const std::size_t byte_off = row_off * 2U;
                        copy_rows_async(
                            dst.memory_span(), width,
                            ctrl_buf.const_memory_span().subspan(byte_off,
                                                                 ctrl_buf.bytes() - byte_off),
                            src_pitch, width, static_cast<std::size_t>(m), exec);
                        row_off += seg_rows;
                    }
                } else {
                    ops::linear(input, w.beta.weight, beta, w.beta.policy, ws, exec);
                    ops::linear(input, w.forget_a.weight, forget_lr, w.forget_a.policy, ws, exec);
                    ops::linear(input, w.gate_a.weight, gate_lr, w.gate_a.policy, ws, exec);
                }
            }
            {
                auto pair_sc = ws.scope();
                if (can_use_linear_pair(w.forget_b, w.gate_b)) {
                    ops::linear_pair(forget_lr, gate_lr, w.forget_b.weight, w.gate_b.weight, forget,
                                     gate, w.forget_b.policy, ws, exec);
                } else {
                    ops::linear(forget_lr, w.forget_b.weight, forget, w.forget_b.policy, ws, exec);
                    ops::linear(gate_lr, w.gate_b.weight, gate, w.gate_b.policy, ws, exec);
                }
            }
        }

        const ops::LinearStateView rec_state{state, ctx.state_field(ctx.kda_recurrent_field_idx),
                                             local_kda_ord};
        const ops::KdaOptions kda_opts{
            .lower_bound  = cfg.kda.gate_lower_bound,
            .scale        = 0.0F,
            .normalize_qk = true,
        };
        {
            auto rec_sc = ws.scope();
            if (step.ragged != nullptr) {
                Tensor out_3d = rec_out.view({d, h_loc, m});
                ops::kimi_delta_attention(q_flat.view({d, h_loc, m}), k_flat.view({d, h_loc, m}),
                                          v_flat.view({d, h_loc, m}), forget.view({d, h_loc, m}),
                                          beta.view({h_loc, m}), w.a_log, w.dt_bias, *step.ragged,
                                          geom, rec_state, ws, out_3d, exec, kda_opts);
            } else if (records != nullptr) {
                auto lv       = records->layer(static_cast<std::int32_t>(local_kda_ord), b);
                Tensor out_4d = rec_out.view({d, h_loc, t, b});
                ops::kimi_delta_attention_replay_record(
                    q_flat.view({d, h_loc, t, b}), k_flat.view({d, h_loc, t, b}),
                    v_flat.view({d, h_loc, t, b}), forget.view({d, h_loc, t, b}),
                    beta.view({h_loc, t, b}), w.a_log, w.dt_bias, step.valid_columns, geom,
                    rec_state, lv.recurrence, out_4d, exec, kda_opts);
            } else {
                Tensor out_4d = rec_out.view({d, h_loc, t, b});
                ops::kimi_delta_attention(
                    q_flat.view({d, h_loc, t, b}), k_flat.view({d, h_loc, t, b}),
                    v_flat.view({d, h_loc, t, b}), forget.view({d, h_loc, t, b}),
                    beta.view({h_loc, t, b}), w.a_log, w.dt_bias, step.valid_columns, geom,
                    rec_state, ws, out_4d, exec, kda_opts);
            }
        }
    }

    const auto& out_w   = w.output.weight;
    const bool can_pkt  = (d == 64 || d == 128 || d == 256);
    ops::ActivationPacketPlan pkt_plan{};
    if (can_pkt) {
        const std::array<ops::ActivationConsumerDesc, 1> cons{{
            {out_w.qtype, out_w.layout, w.output.policy, out_w.k, out_w.input_scale, out_w.n},
        }};
        pkt_plan = ops::plan_activation_packet(cons, m, m);
    }

    const ops::RmsNormOptions norm_opts{.epsilon = cfg.norm_epsilon, .unit_offset = false};
    if (can_pkt && pkt_plan.packet_bytes > 0U && !pkt_plan.requires_bf16) {
        auto out_sc = ws.scope();
        ops::ActivationPacket pkt{};
        pkt.opaque_storage = ws.alloc_bytes(pkt_plan.packet_bytes, 256U);
        pkt.k              = out_w.k;
        pkt.tokens         = m;
        ops::gated_rmsnorm_to_packet(rec_out.view({d, h_loc, m}), w.norm, gate.view({d, h_loc, m}),
                                     ops::NormGateKind::Sigmoid, pkt_plan, pkt, exec, norm_opts);
        ops::linear(pkt, out_w, output, w.output.policy, ws, exec);
    } else {
        auto out_sc   = ws.scope();
        Tensor normed = ws.alloc_tensor(DType::BF16, {w_loc, m});
        Tensor n_3d   = normed.view({d, h_loc, m});
        ops::gated_rmsnorm(rec_out.view({d, h_loc, m}), w.norm, gate.view({d, h_loc, m}), n_3d,
                           ops::NormGateKind::Sigmoid, exec, norm_opts);
        ops::linear(normed, out_w, output, w.output.policy, ws, exec);
    }
}

void fold_kda(const Glm5NextContextLayout& ctx, const ops::LinearReplayRecordView& records,
              const ops::StateImageBatchView& state, const Tensor& commit_columns,
              const ExecutionView& exec) {
    ops::kimi_delta_attention_replay_fold(
        records,
        ops::LinearStateAllLayersView{state, ctx.state_field(ctx.kda_conv_field_idx),
                                      ctx.state_field(ctx.kda_recurrent_field_idx)},
        commit_columns, exec);
}

} // namespace ninfer::models::glm5next
