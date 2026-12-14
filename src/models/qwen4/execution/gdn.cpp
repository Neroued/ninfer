#include "qwen4/execution/gdn.h"

#include "ninfer/ops/activation_packet.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "ninfer/ops/normalization.h"

#include <algorithm>
#include <array>

namespace ninfer::models::qwen4 {

ops::LinearAttentionGeometry gdn_geometry(const TextConfig& cfg, const Qwen4ContextLayout& ctx) {
    return {int(cfg.gdn.key_dim), int(cfg.gdn.value_dim), int(ctx.local_gdn_key_heads),
            int(ctx.local_gdn_value_heads)};
}

namespace {
struct GdnBuffers {
    Tensor qkv, z, q, k, v, recurrent, gated;
    ops::GdnControlOutputs control;
};

template <class Arena>
GdnBuffers buffers(Arena& a, ops::LinearAttentionGeometry geo, int m) {
    const int kw = geo.key_dim * geo.qk_heads, vw = geo.value_dim * geo.value_heads;
    auto bf      = [&](int rows) { return a.alloc_tensor(DType::BF16, {rows, m}); };
    auto control = [&] { return a.alloc_tensor(DType::FP32, {geo.value_heads, m}); };
    return {bf(2 * kw + vw), bf(vw), bf(kw), bf(kw),
            bf(vw),          bf(vw), bf(vw), {control(), control()}};
}
} // namespace

std::size_t gdn_workspace_bytes(const TextConfig& cfg, const Qwen4ContextLayout& ctx,
                                const GdnLayerWeights& w, int m, int batch) {
    SizingArena a;
    const auto geo   = gdn_geometry(cfg, ctx);
    const auto b     = buffers(a, geo, m);
    const auto dtype = ctx.state_field(ctx.gdn_recurrent_field_idx).dtype;
    const auto& out  = w.output.weight;
    auto split       = [&](const ProjWeight& p, std::initializer_list<int> rows) {
        return ops::linear_split_workspace_capacity_bytes(p.weight.qtype, p.weight.layout, rows,
                                                                p.weight.k, p.policy, 1, m);
    };
    const int vw    = b.z.ne[0];
    const auto proj = w.single_parent
                          ? split(w.proj0, {b.qkv.ne[0], vw})
                          : std::max(split(w.proj0, {2 * b.q.ne[0]}), split(w.proj1, {vw, vw}));
    std::size_t out_proj_bytes =
        ops::linear_workspace_capacity_bytes(out.qtype, out.layout, out.n, out.k, w.output.policy,
                                             1, m);
    if (geo.value_dim == 64 || geo.value_dim == 128 || geo.value_dim == 256) {
        const std::array<ops::ActivationConsumerDesc, 1> cons{{
            {out.qtype, out.layout, w.output.policy, out.k, out.input_scale, out.n},
        }};
        const auto pkt_plan = ops::plan_activation_packet(cons, 1, m);
        if (pkt_plan.packet_bytes > 0) {
            SizingArena pkt_a;
            (void)pkt_a.alloc_bytes(pkt_plan.packet_bytes, 256);
            (void)pkt_a.alloc_bytes(out_proj_bytes, 256);
            out_proj_bytes = std::max(out_proj_bytes, pkt_a.peak_bytes());
        }
    }
    (void)a.alloc_bytes(std::max(
        {proj, ops::gdn_control_proj_workspace_capacity_bytes(geo.value_heads, out.n, 1, m),
         ops::gdn_ragged_workspace_capacity_bytes(geo, 1, m, 1, batch, dtype),
         ops::gdn_workspace_capacity_bytes(geo, 1, m, dtype), out_proj_bytes}));
    return a.peak_bytes();
}

void run_gdn(const TextConfig& cfg, const Qwen4ContextLayout& ctx, const GdnLayerWeights& w,
             const Tensor& input, const TextBatch& step, const ops::StateImageBatchView& state,
             std::uint32_t layer, const ops::LinearReplayRecordView* records,
             comm::CollectiveGroup* group, Tensor output, WorkspaceArena& ws,
             const ExecutionView& exec) {
    auto scope     = ws.scope();
    const auto geo = gdn_geometry(cfg, ctx);
    const int t = step.width, batch = step.batch;
    auto b = buffers(ws, geo, step.tokens());
    {
        auto scratch = ws.scope();
        if (w.ab_combined) {
            ops::gdn_control_proj(input, w.a_proj, w.a_log, w.dt_bias, b.control, ws, exec);
        } else {
            ops::gdn_control_proj(input, w.a_proj, w.b_proj, w.a_log, w.dt_bias, b.control, ws,
                                  exec);
        }
    }
    auto split = [&](const ProjWeight& p, std::initializer_list<ops::SplitOutputSlice> dst) {
        auto scratch = ws.scope();
        ops::linear_split(input, p.weight, dst, p.policy, ws, exec);
    };
    if (w.single_parent) {
        split(w.proj0, {{b.qkv}, {b.z}});
    } else {
        const int qk = 2 * b.q.ne[0];
        split(w.proj0, {{b.qkv, 0, qk}});
        split(w.proj1, {{b.qkv, qk, b.v.ne[0]}, {b.z}});
    }

    const ops::LinearStateView conv{state, ctx.state_field(ctx.gdn_conv_field_idx), layer};
    const ops::LinearStateView rec{state, ctx.state_field(ctx.gdn_recurrent_field_idx), layer};
    auto columns = [&](const Tensor& x) { return x.view({x.ne[0], t, batch}); };
    const ops::CausalConvSplitOutputs dst{columns(b.q), columns(b.k), columns(b.v)};
    const auto q = b.q.view({geo.key_dim, geo.qk_heads, t, batch});
    const auto k = b.k.view({geo.key_dim, geo.qk_heads, t, batch});
    auto heads   = [&](const Tensor& x) {
        return x.view({geo.value_dim, geo.value_heads, t, batch});
    };
    const auto v = heads(b.v);
    auto out     = heads(b.recurrent);
    const auto g = columns(b.control.g), beta = columns(b.control.beta);
    const ops::CausalConvOptions opts{.width = int(cfg.gdn.conv_width)};
    {
        auto scratch = ws.scope();
        if (step.ragged) {
            ops::causal_conv1d_silu(b.qkv, w.convolution, *step.ragged, conv, dst, exec, opts);
            ops::gated_delta_net(q, k, v, g, beta, *step.ragged, geo, rec, ws, out, exec);
        } else if (records) {
            auto row = records->layer(int(layer), batch);
            ops::causal_conv1d_silu_record(columns(b.qkv), w.convolution, conv, step.valid_columns,
                                           row.conv, dst, exec, opts);
            ops::gated_delta_net_replay_record(q, k, v, g, beta, step.valid_columns, geo, rec,
                                               row.recurrence, out, exec);
        } else {
            ops::causal_conv1d_silu(columns(b.qkv), w.convolution, conv, step.valid_columns, dst,
                                    exec, opts);
            ops::gated_delta_net(q, k, v, g, beta, step.valid_columns, geo, rec, ws, out, exec);
        }
    }
    const auto& out_w = w.output.weight;
    const int n_tok   = step.tokens();
    const bool can_pkt =
        (geo.value_dim == 64 || geo.value_dim == 128 || geo.value_dim == 256);
    ops::ActivationPacketPlan pkt_plan{};
    if (can_pkt) {
        const std::array<ops::ActivationConsumerDesc, 1> cons{{
            {out_w.qtype, out_w.layout, w.output.policy, out_w.k, out_w.input_scale, out_w.n},
        }};
        pkt_plan = ops::plan_activation_packet(cons, n_tok, n_tok);
    }
    if (can_pkt && pkt_plan.packet_bytes > 0 && !pkt_plan.requires_bf16) {
        auto scratch       = ws.scope();
        const auto out_3d  = b.recurrent.view({geo.value_dim, geo.value_heads, n_tok});
        const auto z_3d    = b.z.view({geo.value_dim, geo.value_heads, n_tok});
        ops::ActivationPacket pkt{};
        pkt.opaque_storage = ws.alloc_bytes(pkt_plan.packet_bytes, 256);
        pkt.k              = out_w.k;
        pkt.tokens         = n_tok;
        ops::gated_rmsnorm_to_packet(out_3d, w.norm, z_3d, cfg.gdn.output_gate_kind, pkt_plan, pkt,
                                     exec, {.epsilon = cfg.rms_norm_eps});
        ops::linear(pkt, out_w, output, w.output.policy, ws, exec);
    } else {
        auto gated = heads(b.gated);
        ops::gated_rmsnorm(out, w.norm, heads(b.z), gated, cfg.gdn.output_gate_kind, exec,
                           {.epsilon = cfg.rms_norm_eps});
        ops::linear(b.gated, out_w, output, w.output.policy, ws, exec);
    }
    group_all_reduce_sum(group, output, exec);
}

void fold_gdn(const Qwen4ContextLayout& ctx, const ops::LinearReplayRecordView& records,
              const ops::StateImageBatchView& state, const Tensor& commit,
              const ExecutionView& exec) {
    ops::gated_delta_net_replay_fold(records,
                                     {state, ctx.state_field(ctx.gdn_conv_field_idx),
                                      ctx.state_field(ctx.gdn_recurrent_field_idx)},
                                     commit, exec);
}

} // namespace ninfer::models::qwen4
