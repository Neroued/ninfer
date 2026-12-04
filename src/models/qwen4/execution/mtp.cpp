#include "models/qwen4/execution/mtp.h"
#include "models/qwen4/execution/ffn.h"
#include "models/qwen4/execution/qsa.h"
#include "models/qwen4/execution/workspace.h"
#include "core/transfer.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/rmsnorm.h"

namespace ninfer::models::qwen4::execution {
namespace {
Tensor mtp_stem_project(const TextConfig& c, const MtpParameters& p, const Tensor& conditioning,
                        const BatchView& batch, std::optional<models::vision::EmbeddingView> visual,
                        const TokenPartition& columns, Tensor& residual, MemoryArena& arena,
                        CudaExecutionView cuda) {
    const auto m = columns.count;
    const auto h = dimension(c.hidden), streams = dimension(c.hc.streams);
    auto b = workspace::mtp_stem(arena, c, m, columns.columns);
    ops::embedding(batch.ids.view({columns.columns}), p.embedding, b.embedding, cuda);
    if (visual)
        for (const auto& slice : visual->slices)
            ops::scatter(slice.features, slice.columns, b.embedding, cuda);
    const auto embedding = columns.local(b.embedding, 1);
    ops::rmsnorm(embedding, p.embedding_norm, c.norm_epsilon, true, b.normalized_embedding, cuda);
    auto normalized_hidden = b.normalized_hidden.view({h, streams, m});
    ops::hc_grouped_rmsnorm(conditioning.view({h, streams, m}), p.hidden_norm.view({h, streams}),
                            c.norm_epsilon, normalized_hidden, cuda);
    {
        auto scratch = arena.scope();
        ops::linear(b.normalized_embedding, p.fc_embedding.weight, b.projected_embedding,
                    p.fc_embedding.policy, arena, cuda);
    }
    {
        auto scratch   = arena.scope();
        auto projected = residual.view({h, streams * m});
        ops::linear(b.normalized_hidden.view({h, streams * m}), p.fc_hidden.weight, projected,
                    p.fc_hidden.policy, arena, cuda);
    }
    return b.projected_embedding;
}
} // namespace

MtpRun::MtpRun(const TextConfig& config, const QsaConfig& qsa, const MtpParameters& parameters,
               const Tensor& conditioning, BatchView batch, ops::QsaTailStateView before,
               ops::QsaTailStateView after, ops::QsaCacheView cache, MemoryArena& arena,
               CudaExecutionView cuda, ParallelExecution* parallel)
    : config_(config), qsa_(qsa), parameters_(parameters), conditioning_(conditioning),
      batch_(batch), before_(before), after_(after), cache_(cache), arena_(arena), cuda_(cuda),
      parallel_(parallel), scope_(arena.scope()),
      roots_(workspace::roots(arena, config, batch.tokens * batch.batch)) {}

void MtpRun::stem() {
    auto scope           = arena_.scope();
    const auto projected = mtp_stem_project(config_, parameters_, conditioning_, batch_, {},
                                            TokenPartition(batch_.tokens * batch_.batch),
                                            roots_.residual, arena_, cuda_);
    ops::hc_combine_norm_mix(roots_.residual, projected, parameters_.layer.attention_hc.norm,
                             config_.norm_epsilon, parameters_.layer.attention_hc.mix, arena_,
                             roots_.residual, roots_.input, roots_.attention_injection, cuda_);
}

QsaRun MtpRun::local_qsa() {
    return QsaRun(roots_.input, qsa_, std::get<QsaParameters>(parameters_.layer.mixer), batch_,
                  before_, after_, cache_, {}, roots_.output, arena_, cuda_);
}

void MtpRun::mixer(const QsaSubmit& submit) {
    local_qsa().execute(submit);
    if (parallel_) parallel_->sum(roots_.output, cuda_);
    auto scratch = arena_.scope();
    ops::hc_combine_norm_mix(roots_.residual, roots_.output, roots_.attention_injection,
                             parameters_.layer.ffn_hc.norm, config_.norm_epsilon,
                             parameters_.layer.ffn_hc.mix, arena_, roots_.residual, roots_.input,
                             roots_.ffn_injection, cuda_);
}

void MtpRun::finish(TextOutputs output) {
    feed_forward(roots_.input, parameters_.layer, roots_.output,
                 {batch_.valid_columns, batch_.tokens}, arena_, cuda_);
    if (parallel_) parallel_->sum(roots_.output, cuda_);
    auto dest = output.conditioning.view(
        {roots_.residual.ne[0], roots_.residual.ne[1], roots_.residual.ne[2]});
    auto sample  = output.sample.view({dimension(config_.hidden), batch_.tokens * batch_.batch});
    auto scratch = arena_.scope();
    ops::hc_combine_norm_mix(roots_.residual, roots_.output, roots_.ffn_injection,
                             parameters_.final_hc.norm, config_.norm_epsilon,
                             parameters_.final_hc.mix, arena_, dest, sample, cuda_);
}

void mtp_forward(const TextConfig& c, const QsaConfig& qsa_config, const MtpParameters& p,
                 const Tensor& conditioning, const BatchView& batch,
                 const ops::QsaTailStateView& before, ops::QsaTailStateView after,
                 ops::QsaCacheView cache, TextOutputs output, MemoryArena& arena,
                 CudaExecutionView cuda, ParallelExecution* parallel) {
    MtpRun run(c, qsa_config, p, conditioning, batch, before, after, cache, arena, cuda, parallel);
    run.stem();
    run.mixer();
    run.finish(output);
}

void mtp_history(const TextConfig& c, const QsaConfig& qsa_config, const MtpParameters& p,
                 MtpHistoryInput input, const BatchView& batch, const ops::QsaTailStateView& before,
                 ops::QsaTailStateView after, ops::QsaCacheView cache,
                 std::optional<models::vision::EmbeddingView> visual, MemoryArena& arena,
                 CudaExecutionView cuda, ParallelExecution* parallel) {
    const auto& columns = input.columns;
    if (columns.columns != batch.tokens * batch.batch ||
        (columns.split() && (!parallel || batch.batch != 1)))
        throw std::invalid_argument("Qwen4 MTP history partition differs from its sequence");
    auto scope = arena.scope();
    auto roots = workspace::history_roots(arena, c, columns.count, columns.padded);
    columns.clear_padding(roots.input, 1, cuda);
    {
        auto stem_scope      = arena.scope();
        const auto projected = mtp_stem_project(c, p, input.conditioning, batch, visual, columns,
                                                roots.residual, arena, cuda);
        auto local           = columns.local(roots.input, 1);
        ops::hc_combine_norm_mix(roots.residual, projected, p.layer.attention_hc.norm,
                                 c.norm_epsilon, p.history.mix, arena, roots.residual, local, cuda);
    }
    if (columns.split()) parallel->gather(columns.exchange(roots.input, 1), roots.input, cuda);
    const auto gathered = roots.input.slice(1, 0, columns.columns);
    qsa_history(gathered, qsa_config, p.history.attention, batch, before, after, cache, arena, cuda,
                input.ragged);
}

} // namespace ninfer::models::qwen4::execution
