#include "models/qwen4_exp/program/internal.h"

namespace ninfer::models::qwen4_exp::detail {

Vocabulary RankProgramImpl::vocabulary() {
    const auto& io = resources.buffers();
    const bool intra_vocab =
        vocab_parallel &&
        parameters.profile->local.vocab_tp_size <= parameters.profile->local.size;
    return {parameters.profile->local.vocabulary_begin,
            parameters.profile->public_tokens,
            resources.workspace,
            cuda,
            intra_vocab ? &*vocab_parallel : nullptr,
            intra_vocab ? io.vocabulary_local->region.bind(resources.persistent()) : MemorySpan{},
            intra_vocab ? io.vocabulary_gathered->region.bind(resources.persistent())
                        : MemorySpan{}};
}

} // namespace ninfer::models::qwen4_exp::detail
