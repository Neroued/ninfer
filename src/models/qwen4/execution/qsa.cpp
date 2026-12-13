#include "qwen4/execution/qsa.h"

#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"

#include <algorithm>

namespace ninfer::models::qwen4 {
namespace {
ops::AttentionHeadGeometry geometry(const QsaConfig& c, const QsaLayerWeights& w) {
    const int d = int(c.head_dim);
    const int kv =
        w.packing == QsaProjPacking::Individual
            ? w.k_proj.weight.n
            : (w.history_kv_proj.weight.n - int(c.index_key_width()) -
               (w.packing == QsaProjPacking::Split2And4 ? int(c.index_query_width()) : 0)) /
                  2;
    return {d, w.output.weight.k / d, kv / d};
}

ops::SparseBlockIndexerGeometry index_geometry(const QsaConfig& c) {
    return {int(c.index_dim), int(c.index_heads), int(c.compression), int(c.block_budget)};
}

struct Projections {
    Tensor q, gate, k, v, iq, ik;
};

template <class Arena>
Projections buffers(Arena& a, const QsaConfig& c, const QsaLayerWeights& w, int m, bool history) {
    const auto g = geometry(c, w);
    auto bf      = [&](int n) { return a.alloc_tensor(DType::BF16, {n, m}); };
    const int q = g.query_heads * g.head_dim, kv = g.kv_heads * g.head_dim;
    const bool iq = !history || w.packing == QsaProjPacking::Split2And4;
    return {history ? Tensor{} : bf(q),
            history ? Tensor{} : bf(q),
            bf(kv),
            bf(kv),
            iq ? bf(int(c.index_query_width())) : Tensor{},
            bf(int(c.index_key_width()))};
}

// Share the physical segment ordering between the planner and both execution paths.
template <class Project>
void project(const QsaLayerWeights& w, const Projections& p, bool history, Project apply) {
    switch (w.packing) {
    case QsaProjPacking::Fused6Way:
        if (history)
            apply(w.history_kv_proj, {p.k, p.v, p.ik});
        else
            apply(w.proj0, {p.k, p.v, p.ik, p.q, p.gate, p.iq});
        break;
    case QsaProjPacking::Split2And4:
        if (!history) apply(w.proj0, {p.q, p.gate});
        apply(w.proj1, {p.k, p.v, p.iq, p.ik});
        break;
    case QsaProjPacking::Individual:
        if (!history) {
            apply(w.q_proj, {p.q});
            apply(w.g_proj, {p.gate});
            apply(w.iq_proj, {p.iq});
        }
        apply(w.k_proj, {p.k});
        apply(w.v_proj, {p.v});
        apply(w.ik_proj, {p.ik});
        break;
    }
}

template <class Arena>
ops::QsaRawRecordWriteView tail_buffers(Arena& a, const QsaConfig& c, int t, int b,
                                        Tensor offsets) {
    return {a.alloc_tensor(DType::BF16, {int(c.index_dim), t, b}),
            a.alloc_tensor(DType::I32, {3, t, b}), offsets};
}

template <class Arena>
ops::SparseBlockSelection selection(Arena& a, const QsaConfig& c, int t, int b) {
    return {a.alloc_tensor(DType::I32, {int(c.block_budget), t, b}),
            a.alloc_tensor(DType::I32, {t, b})};
}

void execute(const TextConfig& cfg, const QsaLayerWeights& w, const Tensor& x,
             const TextBatch& step, const QsaCache& cache, ops::QsaRawRecordWriteView records,
             bool history, comm::CollectiveGroup* group, Tensor output, WorkspaceArena& ws,
             const ExecutionView& exec) {
    auto scope    = ws.scope();
    const auto& c = cfg.qsa;
    const auto g  = geometry(c, w);
    const int t = step.width, b = step.batch;
    const auto p = buffers(ws, c, w, step.tokens(), history);
    project(w, p, history, [&](const ProjWeight& proj, std::initializer_list<Tensor> parts) {
        auto scratch = ws.scope();
        if (parts.size() == 1) {
            auto dst = *parts.begin();
            ops::linear(x, proj.weight, dst, proj.policy, ws, exec);
        } else {
            std::array<ops::SplitOutputSlice, 6> slices{};
            std::size_t i = 0;
            for (const auto& part : parts) slices[i++].dst = part;
            ops::linear_split(x, proj.weight, {slices.data(), i}, proj.policy, ws, exec);
        }
    });
    auto heads = [&](Tensor part, int n) { return part.view({g.head_dim, n, t, b}); };
    const ops::QsaKvProjectionView kv{heads(p.k, g.kv_heads), heads(p.v, g.kv_heads),
                                      p.ik.view({int(c.index_dim), t, b})};
    const ops::QsaKvPrepareParameters params{w.key_norm,        w.index_key_norm, cfg.rms_norm_eps,
                                             c.rope_theta,      c.rotary_dim,     c.rope_sections,
                                             c.rope_interleaved};
    Tensor q, iq;
    {
        auto scratch       = ws.scope();
        const bool publish = !records.raw_keys.data;
        if (publish) records = tail_buffers(ws, c, t, b, step.offsets);
        const auto& rope = step.rope_positions;
        if (history) {
            if (step.ragged) {
                ops::qsa_prepare_kv(kv, params, *step.ragged, rope, cache.tail, cache.kv,
                                    cache.index, cache.layer, records, exec);
            } else {
                ops::qsa_prepare_kv(kv, params, step.positions, step.valid_columns, step.table_rows,
                                    rope, cache.tail, cache.kv, cache.index, cache.layer, records,
                                    exec);
            }
        } else {
            q  = heads(p.q, g.query_heads);
            iq = p.iq.view({int(c.index_dim), int(c.index_heads), t, b});
            const ops::QsaProjectionView proj{q, kv.key, kv.value, iq, kv.index_key};
            const ops::QsaPrepareParameters prepare{params, w.query_norm, w.index_query_norm};
            if (step.ragged) {
                ops::qsa_prepare(proj, prepare, *step.ragged, rope, cache.tail, cache.kv,
                                 cache.index, cache.layer, records, q, iq, exec);
            } else {
                ops::qsa_prepare(proj, prepare, step.positions, step.valid_columns, step.table_rows,
                                 rope, cache.tail, cache.kv, cache.index, cache.layer, records, q,
                                 iq, exec);
            }
        }
        if (publish) {
            if (step.ragged) {
                ops::qsa_tail_extract(cache.tail, records.raw_keys, records.rope_positions,
                                      *step.ragged, cache.tail, exec);
            } else {
                fold_qsa(cache.tail, records, step.base_positions, step.valid_columns,
                         step.valid_columns, exec);
            }
        }
    }
    if (history) return;
    auto out = ws.alloc_tensor(DType::BF16, {w.output.weight.k, step.tokens()});
    {
        auto scratch  = ws.scope();
        auto selected = selection(ws, c, t, b);
        auto gate     = heads(p.gate, g.query_heads);
        auto attn     = heads(out, g.query_heads);
        if (step.ragged) {
            {
                auto index = ws.scope();
                ops::sparse_block_indexer(iq, {}, cache.index, cache.layer, *step.ragged,
                                          index_geometry(c), ws, selected, exec);
            }
            ops::qsa_sparse_gqa(q, gate, cache.kv, cache.layer, *step.ragged, selected, g, ws, attn,
                                exec);
        } else {
            {
                auto index = ws.scope();
                ops::sparse_block_indexer(iq, {}, cache.index, cache.layer, step.positions,
                                          step.valid_columns, step.table_rows, index_geometry(c),
                                          ws, selected, exec);
            }
            ops::qsa_sparse_gqa(q, gate, cache.kv, cache.layer, step.positions, step.valid_columns,
                                step.table_rows, selected, g, ws, attn, exec);
        }
    }
    ops::linear(out, w.output.weight, output, w.output.policy, ws, exec);
    group_all_reduce_sum(group, output, exec);
}
} // namespace

std::size_t qsa_workspace_bytes(const TextConfig& cfg, const QsaLayerWeights& w,
                                ops::AttentionKvFormat format, int m, int batch) {
    SizingArena a;
    const auto& c  = cfg.qsa;
    const auto g   = geometry(c, w);
    const auto idx = index_geometry(c);
    const auto p   = buffers(a, c, w, m, false);
    auto plan      = [&](const ProjWeight& proj, std::initializer_list<Tensor> parts) {
        auto scratch       = a.scope();
        const auto& weight = proj.weight;
        if (parts.size() == 1) {
            (void)a.alloc_bytes(ops::linear_workspace_capacity_bytes(
                weight.qtype, weight.layout, weight.n, weight.k, proj.policy, 1, m));
        } else {
            std::array<int, 6> rows{};
            std::size_t i = 0;
            for (const auto& part : parts) rows[i++] = part.ne[0];
            (void)a.alloc_bytes(ops::linear_split_workspace_capacity_bytes(
                weight.qtype, weight.layout, {rows.data(), i}, weight.k, proj.policy, 1, m));
        }
    };
    project(w, p, false, plan);
    if (w.packing == QsaProjPacking::Fused6Way) project(w, p, true, plan);
    {
        auto scratch = a.scope();
        (void)tail_buffers(a, c, m, 1, {});
    }
    (void)a.alloc_tensor(DType::BF16, {w.output.weight.k, m});
    plan(w.output, {p.q});
    (void)selection(a, c, m, 1);
    std::size_t peak =
        std::max(ops::sparse_block_indexer_ragged_workspace_capacity_bytes(idx, 1, m, 1, batch),
                 ops::qsa_sparse_gqa_ragged_workspace_capacity_bytes(g, format, 1, m, 1, batch));
    for (int b = 1; b <= std::min(batch, m); ++b) {
        peak = std::max({peak, ops::sparse_block_indexer_workspace_capacity_bytes(idx, b, 1, m / b),
                         ops::qsa_sparse_gqa_workspace_capacity_bytes(g, format, b, 1, m / b)});
    }
    (void)a.alloc_bytes(peak);
    return a.peak_bytes();
}

void run_qsa(const TextConfig& cfg, const QsaLayerWeights& w, const Tensor& input,
             const TextBatch& step, const QsaCache& cache, ops::QsaRawRecordWriteView records,
             comm::CollectiveGroup* group, Tensor output, WorkspaceArena& ws,
             const ExecutionView& exec) {
    execute(cfg, w, input, step, cache, records, false, group, output, ws, exec);
}

void run_qsa_history(const TextConfig& cfg, const QsaLayerWeights& w, const Tensor& input,
                     const TextBatch& step, const QsaCache& cache,
                     ops::QsaRawRecordWriteView records, WorkspaceArena& ws,
                     const ExecutionView& exec) {
    execute(cfg, w, input, step, cache, records, true, nullptr, {}, ws, exec);
}

void fold_qsa(const ops::QsaTailStateView& tail, const ops::QsaRawRecordWriteView& records,
              const Tensor& base, const Tensor& valid, const Tensor& commit,
              const ExecutionView& exec) {
    ops::qsa_tail_extract(tail, {records.raw_keys, records.rope_positions, base, valid}, commit,
                          tail, commit, exec);
}

} // namespace ninfer::models::qwen4
