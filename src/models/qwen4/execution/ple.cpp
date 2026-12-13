#include "qwen4/execution/ple.h"

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::qwen4 {
namespace {
ops::PleTokenTailView tokens(const Qwen4ContextLayout& ctx, const ops::StateImageBatchView& state) {
    return {state, ctx.state_field(ctx.ple_raw_tail_field_idx)};
}

ops::PleConvStateView history(const Qwen4ContextLayout& ctx,
                              const ops::StateImageBatchView& state) {
    return {state, ctx.state_field(ctx.ple_conv_history_field_idx)};
}

void lookup(const TextConfig& cfg, const PleLayerWeights& w, const TextBatch& step,
            const ops::PleTokenTailView& tail, const Tensor& ids, const ParallelCommBindings& comm,
            Tensor embedding, const ExecutionView& exec) {
    if (!comm.ple_hash) throw std::invalid_argument("Qwen4 Device PLE requires hash parameters");
    if (w.device_shards.empty()) {
        if (!comm.ple_group) throw std::invalid_argument("Qwen4 missing PLE table or embedding");
        zero_device_bytes_kernel_async(embedding.memory_span(), exec);
    } else if (step.ragged) {
        ops::ngram_embedding_lookup(ids, *step.ragged, tail, *comm.ple_hash, cfg.eos,
                                    w.device_shards, embedding, exec);
    } else {
        auto dst = embedding.view({embedding.ne[0], step.width, step.batch});
        ops::ngram_embedding_lookup(ids, step.valid_columns, tail, *comm.ple_hash, cfg.eos,
                                    w.device_shards, dst, exec);
    }
    group_all_reduce_sum(comm.ple_group, embedding, exec);
}
} // namespace

std::size_t ple_workspace_bytes(const TextConfig& cfg, const PleLayerWeights& w, int m, int batch) {
    SizingArena a;
    const int h = int(cfg.hidden_size), d = int(cfg.residual_width());
    (void)a.alloc_tensor(DType::BF16, {d, m});
    (void)a.alloc_tensor(DType::BF16, {h, m});
    {
        auto scratch = a.scope();
        (void)a.alloc_tensor(DType::BF16, {int(cfg.ple->embedding), m});
        const auto linear = [&](const ProjWeight& p) {
            return ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.layout, p.weight.n,
                                                        p.weight.k, p.policy, 1, m);
        };
        const auto& p = w.key_value;
        (void)a.alloc_bytes(w.kv_fused ? ops::linear_split_workspace_capacity_bytes(
                                             p.weight.qtype, p.weight.layout, std::array{d, h},
                                             p.weight.k, p.policy, 1, m)
                                       : std::max(linear(w.key), linear(w.value)));
    }
    {
        auto scratch = a.scope();
        (void)a.alloc_tensor(DType::BF16, {d, m});
        (void)a.alloc_tensor(DType::BF16, {d, m});
    }
    std::size_t peak = 0;
    for (int b = 1; b <= std::min(m, batch); ++b) {
        for (bool update : {false, true}) {
            peak = std::max(peak,
                            ops::ple_gate_conv_add_workspace_capacity_bytes(h, m / b, b, update));
        }
    }
    (void)a.alloc_bytes(peak);
    return a.peak_bytes();
}

void run_ple(const TextConfig& cfg, const Qwen4ContextLayout& ctx, const PleLayerWeights& w,
             const HcWeights& next, const TextBatch& step, const ops::StateImageBatchView& state,
             const Tensor& ids, const Tensor& embedding, const ParallelCommBindings& comm,
             const ops::PleConvRecordWindowView* records, ResidualContinuation& frame,
             WorkspaceArena& ws, const ExecutionView& exec) {
    auto scope  = ws.scope();
    const int h = int(cfg.hidden_size), d = int(cfg.residual_width()), s = int(cfg.hc.streams);
    const int m = step.tokens(), t = step.width, b = step.batch;
    const auto tail = tokens(ctx, state);
    const auto conv = history(ctx, state);
    auto key        = ws.alloc_tensor(DType::BF16, {d, m});
    auto value      = ws.alloc_tensor(DType::BF16, {h, m});
    {
        auto scratch = ws.scope();
        const int e  = int(cfg.ple->embedding);
        auto x = embedding.data ? embedding.view({e, m}) : ws.alloc_tensor(DType::BF16, {e, m});
        if (!embedding.data) lookup(cfg, w, step, tail, ids, comm, x, exec);
        if (w.kv_fused) {
            const std::array parts{ops::SplitOutputSlice{key}, ops::SplitOutputSlice{value}};
            ops::linear_split(x, w.key_value.weight, parts, w.key_value.policy, ws, exec);
        } else {
            {
                auto tmp = ws.scope();
                ops::linear(x, w.key.weight, key, w.key.policy, ws, exec);
            }
            ops::linear(x, w.value.weight, value, w.value.policy, ws, exec);
        }
    }
    const ops::PleProjectionView proj{key.view({h, s, t, b}), value.view({h, t, b})};
    const ops::PleGateParameters gate{w.norm_key.view({h, s}), w.norm_query.view({h, s}),
                                      w.norm_conv.view({h, s}), cfg.rms_norm_eps};
    const ops::PleConvNormOutput norm{next.norm.view({h, s}), cfg.rms_norm_eps,
                                      frame.next_norm_in.view({h, s, t, b})};
    auto residual = frame.residual.view({h, s, t, b});
    if (step.ragged) {
        auto gated  = ws.alloc_tensor(DType::BF16, {h, s, m});
        auto values = ws.alloc_tensor(DType::BF16, {d, m});
        ops::ple_gate(proj, residual, gate, *step.ragged, values, gated, exec);
        ops::ple_conv_add(residual, gated, w.convolution, *step.ragged, conv, values, residual,
                          exec, &norm);
        ops::ple_state_extract(conv, values, *step.ragged, conv, exec);
        ops::ple_token_tail_extract(ids, *step.ragged, tail, cfg.eos, tail, exec);
    } else {
        ops::ple_gate_conv_add(proj, residual, gate, w.convolution, step.valid_columns, conv,
                               records, records ? nullptr : &conv, &step.valid_columns, residual,
                               &norm, ws, exec);
        if (!records) {
            ops::ple_token_tail_extract(ids, step.valid_columns, tail, cfg.eos, tail,
                                        &step.valid_columns, exec);
        }
    }
}

void fold_ple(const TextConfig& cfg, const Qwen4ContextLayout& ctx,
              const ops::StateImageBatchView& state, const Qwen4ReplayRecords& records,
              const Tensor& commit, const ExecutionView& exec) {
    const auto conv = history(ctx, state);
    const auto tail = tokens(ctx, state);
    ops::ple_state_extract(conv, {records.ple.values, records.valid_columns}, commit, conv, commit,
                           exec);
    ops::ple_token_tail_extract(records.token_ids, commit, tail, cfg.eos, tail, &commit, exec);
}

} // namespace ninfer::models::qwen4
