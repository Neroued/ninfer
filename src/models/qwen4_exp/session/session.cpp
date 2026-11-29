#include "models/qwen4_exp/session/internal.h"

#include "models/common/session/facade_impl.inl"

namespace ninfer::models::session {
template class PreparedSessionFacade<qwen4_exp::detail::SessionImpl>;
template class SessionFacade<qwen4_exp::ExecutionTypes, qwen::PreparedPrompt,
                             qwen4_exp::detail::SessionImpl>;
} // namespace ninfer::models::session

namespace ninfer::models::qwen4_exp {

PreparedSession prepare_session(std::shared_ptr<const ModelDefinition> definition,
                                SessionPlan plan) {
    return PreparedSession(
        std::make_unique<detail::SessionImpl>(std::move(definition), std::move(plan)));
}

} // namespace ninfer::models::qwen4_exp
