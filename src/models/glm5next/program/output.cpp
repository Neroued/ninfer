#include "models/glm5next/program/internal.h"

#include "core/transfer.h"
#include "ninfer/ops/target_logprobs.h"

#include <algorithm>

namespace ninfer::models::glm5next::detail {

void RankProgramImpl::copy_result(int rows, bool verify, SampleKind kind) {
    const auto& io = frame;
    if (verify)
        copy_bytes_async(resources.egress().subspan(0, io.result_egress.bytes),
                         io.result_egress.bind(resources.fixed()), cuda);
    else {
        const auto begin = io.sampled_ids->region.offset;
        auto bytes       = std::size_t(rows) * sizeof(TokenId);
        if (kind == SampleKind::NextToken && io.top1_probabilities) {
            const auto& last = io.top1_probabilities->region;
            bytes            = last.offset + last.bytes - begin;
        }
        copy_bytes_async(resources.egress().subspan(0, bytes),
                         resources.fixed().subspan(begin, bytes), cuda);
    }
}

Vocabulary RankProgramImpl::vocabulary() {
    const auto& io = frame;
    const bool intra_vocab =
        vocab_parallel &&
        parameters.profile->local.vocab_tp_size <= parameters.profile->local.size;
    return {parameters.profile->local.vocabulary.begin,
            parameters.profile->public_tokens,
            resources.workspace,
            cuda,
            intra_vocab ? &*vocab_parallel : nullptr,
            intra_vocab ? io.candidates->region.bind(resources.fixed()) : MemorySpan{},
            intra_vocab ? io.gathered_candidates->region.bind(resources.fixed()) : MemorySpan{}};
}

void RankProgramImpl::sample(int b, SampleKind kind, std::uint8_t vocab_mode,
                             const Tensor* slow_full_logits) {
    const auto& io    = frame;
    const auto& local = parameters.profile->local;
    auto ids          = resources.packed(*io.sampled_ids, {b});
    auto positions    = resources.tensor(io.rows.sampling_positions).slice(0, 0, b);
    const auto* configs =
        static_cast<const ops::SamplingConfig*>(resources.tensor(*io.sampling).data);
    const int purpose =
        kind == SampleKind::FirstToken ? ops::kSamplePurposePrefill : ops::kSamplePurposeDecode;
    const auto live  = row(io.rows.live_rows, b);
    const auto valid = row(io.rows.sampling_columns, b);
    if (resources.coupled_vocab) {
        if (slow_full_logits && slow_full_logits->data) {
            Tensor probabilities =
                kind == SampleKind::NextToken && io.top1_probabilities
                    ? resources.packed(*io.top1_probabilities, {b})
                    : Tensor{};
            const Vocabulary full_vocab{0, parameters.profile->public_tokens, resources.workspace,
                                        cuda};
            full_vocab.sample(
                slow_full_logits->view({dimension(parameters.profile->config.text.vocabulary), 1, b}),
                configs, valid, live, positions, purpose, ids, probabilities);
            return;
        }
        const bool use_lse =
            kind == SampleKind::NextToken && io.top1_probabilities &&
            (!vocab_mode ||
             vocab_mode == static_cast<std::uint8_t>(CoupledVocabMode::KeysWithLse));
        const int cand_w = use_lse ? Vocabulary::candidates_with_lse : Vocabulary::candidates;
        auto gathered    = resources.packed(*io.gathered_candidates,
                                            {cand_w, 1, b, dimension(local.vocab_tp_size)});
        Tensor probabilities =
            use_lse ? resources.packed(*io.top1_probabilities, {b}) : Tensor{};
        ops::sample_vocabulary_candidates(gathered, configs, positions, purpose, ids,
                                          probabilities, live, cuda);
        return;
    }
    auto logits = resources.packed(*io.logits, {dimension(local.vocabulary.size), 1, b});
    Tensor probabilities =
        kind == SampleKind::NextToken && io.top1_probabilities
            ? resources.packed(*io.top1_probabilities, {b})
            : Tensor{};
    vocabulary().sample(logits, configs, valid, live, positions, purpose, ids, probabilities);
}

void RankProgramImpl::score(ComputeFrame& f) {
    const auto& work = std::get<ScoreWork>(f.request.work.operation);
    if (f.score_at == work.targets.size()) {
        f.score_ready = true;
        return;
    }
    const int n       = std::min<std::size_t>(1024, work.targets.size() - f.score_at);
    const auto& local = parameters.profile->local;
    auto scope        = resources.workspace.scope();
    auto logits  = resources.workspace.alloc(DType::BF16, {dimension(local.vocabulary.size), n});
    auto targets = resources.workspace.alloc(DType::I32, {n});
    auto output  = resources.workspace.alloc(DType::FP32, {n});
    auto* input  = static_cast<TokenId*>(host(frame.main.ids).data);
    std::copy_n(work.targets.begin() + f.score_at, n, input);
    copy_bytes_async({targets.data, targets.bytes(), cuda.device()},
                     {input, targets.bytes(), Device::cpu(), true}, cuda);
    const auto hidden = f.hidden.slice(1, work.first_target_column + f.score_at, n);
    ops::linear(hidden, parameters.text.head.weight, logits, parameters.text.head.policy,
                resources.workspace, cuda);
    if (vocab_parallel && local.vocab_tp_size <= local.size) {
        auto stats    = resources.workspace.alloc(DType::FP32, {3, n});
        auto gathered = resources.workspace.alloc(DType::FP32, {3, n, dimension(local.vocab_tp_size)});
        ops::vocabulary_logprob_stats(logits, targets, local.vocabulary.begin,
                                      parameters.profile->public_tokens, stats, resources.workspace,
                                      cuda);
        vocab_parallel->gather(stats, gathered, cuda);
        ops::target_logprobs_from_stats(gathered, output, cuda);
    } else
        ops::target_logprobs(logits, targets, parameters.profile->public_tokens, output, cuda);
    copy_bytes_async(resources.egress().subspan(0, output.bytes()),
                     {output.data, output.bytes(), cuda.device()}, cuda);
    f.score_count = n;
    timer.record_result();
    compute_done.record(cuda.stream());
    f.phase = ComputePhase::AwaitScore;
}

} // namespace ninfer::models::glm5next::detail
