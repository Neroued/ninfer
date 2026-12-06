#include "models/common/vocabulary.h"

#include "core/layout.h"

namespace ninfer::models {

std::size_t Vocabulary::workspace_bytes(std::int32_t physical_rows, std::int64_t max_columns,
                                        std::int32_t k, ops::CandidateFormat format,
                                        bool distributed) {
    const auto stage1 =
        ops::vocabulary_candidates_workspace_capacity_bytes(physical_rows, max_columns, k, format);
    if (distributed) return stage1;
    WorkspaceLayoutBuilder layout;
    const int width = k + (format == ops::CandidateFormat::KeysWithLse ? 1 : 0);
    (void)layout.alloc_bytes(
        static_cast<std::size_t>(width) * static_cast<std::size_t>(max_columns) *
            sizeof(std::int64_t),
        256);
    if (stage1) {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(stage1);
    }
    return layout.peak_bytes();
}

Tensor Vocabulary::collect(const Tensor& logits, const ops::SamplingConfig* configs,
                           const Tensor& valid, const Tensor& drafts, int k,
                           ops::CandidateFormat format) const {
    const int t     = logits.ne[1];
    const int b     = logits.ne[2];
    const int width = k + (format == ops::CandidateFormat::KeysWithLse ? 1 : 0);
    if (peer) {
        Tensor keys(local, DType::I64, {width, t, b});
        Tensor combined(gathered, DType::I64, {width, t, b, static_cast<int>(peer->size())});
        ops::vocabulary_candidates(logits, static_cast<std::int32_t>(begin),
                                   static_cast<std::int32_t>(domain), configs, valid, drafts,
                                   format, keys, workspace, cuda);
        if (format == ops::CandidateFormat::KeysWithLse)
            peer->gather_unsigned_words(keys, combined, cuda);
        else
            peer->gather(keys, combined, cuda);
        return combined;
    }
    Tensor keys = workspace.alloc(DType::I64, {width, t, b});
    ops::vocabulary_candidates(logits, static_cast<std::int32_t>(begin),
                               static_cast<std::int32_t>(domain), configs, valid, drafts, format,
                               keys, workspace, cuda);
    return keys.view({width, t, b, 1});
}

void Vocabulary::sample(const Tensor& logits, const ops::SamplingConfig* configs,
                        const Tensor& valid, const Tensor& live_rows, const Tensor& positions,
                        int purpose, Tensor& ids, Tensor top1_probabilities) const {
    auto scope        = workspace.scope();
    const auto format = top1_probabilities.data ? ops::CandidateFormat::KeysWithLse
                                                : ops::CandidateFormat::Keys;
    const auto combined = collect(logits, configs, valid, {}, candidates, format);
    ops::sample_vocabulary_candidates(combined, configs, positions, purpose, ids,
                                      top1_probabilities, live_rows, cuda);
}

void Vocabulary::propose_greedy(const Tensor& logits, const Tensor& valid, Tensor& ids,
                                Tensor& confidences) const {
    auto scope          = workspace.scope();
    const auto combined = collect(logits, nullptr, valid, {}, greedy_candidates,
                                  ops::CandidateFormat::KeysWithLse);
    ops::sample_vocabulary_candidates(combined, nullptr, {}, 0, ids, confidences, valid, cuda);
}

void Vocabulary::accept(const Tensor& logits, const ops::SamplingConfig* configs,
                        const Tensor& valid, const Tensor& live_rows, const Tensor& drafts,
                        const Tensor& extents, const Tensor& positions, Tensor& licensed,
                        Tensor& counts) const {
    auto scope = workspace.scope();
    const auto combined =
        collect(logits, configs, valid, drafts, candidates, ops::CandidateFormat::Keys);
    ops::accept_vocabulary_candidates(combined, configs, drafts, extents, positions, licensed,
                                      counts, live_rows, cuda);
}

void Vocabulary::accept_sparse(const Tensor& logits, const ops::SamplingConfig* configs,
                               const Tensor& valid, const Tensor& live_rows, const Tensor& drafts,
                               const Tensor& candidate_ids, const Tensor& q, const Tensor& extents,
                               const Tensor& positions, Tensor& licensed, Tensor& counts) const {
    auto scope = workspace.scope();
    const auto combined =
        collect(logits, configs, valid, drafts, candidates, ops::CandidateFormat::Keys);
    ops::accept_vocabulary_candidates_sparse(combined, configs, drafts, candidate_ids, q, extents,
                                             positions, licensed, counts, live_rows, cuda);
}

} // namespace ninfer::models
