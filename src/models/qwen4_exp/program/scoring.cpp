#include "models/qwen4_exp/program/internal.h"
#include "core/transfer.h"
#include "ninfer/ops/target_logprobs.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp::detail {

void RankProgramImpl::score_next(ComputeFrame& f) {
    const auto& work = std::get<ScoreWork>(f.request.work.operation);
    if (f.score_at == work.targets.size()) {
        if (!f.compute_done.ready()) return;
        ScoreResult result;
        result.processed = work.row.ids.size();
        result.logprobs  = std::move(f.logprobs);

        if (f.timer_started)
            f.gpu.add_prefill(
                static_cast<std::uint64_t>(double(f.prefill_timer.elapsed_ms()) * 1.0e6 + 0.5));
        if (parameters.profile->local.pp_size == 1) gpu_timer.observe_result(f.gpu);
        f.collected_result.emplace(Result(std::move(result)));
        f.phase = ComputePhase::AwaitResult;
        return;
    }
    const auto n = std::min<std::size_t>(1024, work.targets.size() - f.score_at);
    auto scope   = resources.workspace.scope();
    auto buffers =
        execution::workspace::score(resources.workspace, parameters.profile->local.vocabulary, n);
    auto* host = static_cast<TokenId*>(resources.compute_aux_slot(f.frame_slot).data);
    std::copy_n(work.targets.begin() + f.score_at, n, host);
    copy_bytes_async({buffers.targets.data, n * sizeof(TokenId), cuda.device()},
                     {host, n * sizeof(TokenId), Device::cpu(), true}, cuda);
    execution::project_head(f.sample.slice(1, work.first_target_column + f.score_at, n),
                            *parameters.text.head, buffers.logits, resources.workspace, cuda);
    if (vocab_parallel &&
        parameters.profile->local.vocab_tp_size <= parameters.profile->local.size) {
        auto stats    = resources.workspace.alloc(DType::FP32, {3, static_cast<int>(n)});
        auto gathered = resources.workspace.alloc(
            DType::FP32, {3, static_cast<int>(n), dimension(vocab_parallel->size())});
        ops::vocabulary_logprob_stats(
            buffers.logits, buffers.targets, parameters.profile->local.vocabulary_begin,
            parameters.profile->public_tokens, stats, resources.workspace, cuda);
        vocab_parallel->gather(stats, gathered, cuda);
        ops::target_logprobs_from_stats(gathered, buffers.logprobs, cuda);
    } else
        ops::target_logprobs(buffers.logits, buffers.targets, parameters.profile->public_tokens,
                             buffers.logprobs, cuda);
    copy_bytes_async(resources.egress_slot(f.frame_slot).subspan(0, n * sizeof(float)),
                     {buffers.logprobs.data, n * sizeof(float), cuda.device()}, cuda);
    f.score_count = n;
    if (parameters.profile->local.pp_size == 1) gpu_timer.record_result();
    f.compute_done.record(cuda.stream());
    f.phase = ComputePhase::AwaitScore;
}

} // namespace ninfer::models::qwen4_exp::detail
