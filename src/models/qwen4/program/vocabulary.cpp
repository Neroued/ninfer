#include "models/qwen4/program/internal.h"

namespace ninfer::models::qwen4::detail {

Vocabulary RankProgramImpl::vocabulary() {
    const auto& io = resources.buffers();
    return {parameters.profile->local.vocabulary_begin,
            parameters.profile->public_tokens,
            resources.workspace,
            cuda,
            parallel ? &*parallel : nullptr,
            parallel ? io.vocabulary_local->region.bind(resources.persistent()) : MemorySpan{},
            parallel ? io.vocabulary_gathered->region.bind(resources.persistent()) : MemorySpan{}};
}

} // namespace ninfer::models::qwen4::detail
