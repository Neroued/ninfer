#pragma once

#include "models/common/session/facade.h"
#include "models/inkling2/frontend/prepared_prompt.h"
#include "models/inkling2/session/planning.h"
#include "models/inkling2/work.h"

namespace ninfer::models::inkling2 {

class ModelDefinition;
struct PreparedContext;

namespace detail {
class SessionImpl;
} // namespace detail

using session::AbortResult;
using session::BindingEvaluation;
using session::BindingReservation;
using session::CapturePreparation;
using session::CheckpointHandle;
using session::CheckpointMetadata;
using session::CheckpointSummary;
using session::CommitResult;
using session::CommitRowResult;
using session::ContextAssessment;
using session::ContextDemand;
using session::ContextDemotion;
using session::ContextOperationKind;
using session::ContextProgress;
using session::ContextReclaimPlan;
using session::ContextRelease;
using session::ContextReleaseSet;
using session::ControlComplete;
using session::DiscardResult;
using session::ExecutionUnit;
using session::ExecutionUnitKind;
using session::FinishResult;
using session::PauseOption;
using session::PendingBatch;
using session::PhysicalUsageSnapshot;
using session::PrefillProgress;
using session::PrefillRowProgress;
using session::PrefixKey;
using session::ReplayProgress;
using session::RequestBasePlan;
using session::ResourceReservation;
using session::ResumeState;
using session::ScoreComplete;
using session::SequenceHandle;
using session::SessionEvent;
using session::SourceCandidate;

using PreparedSession = session::PreparedSessionFacade<detail::SessionImpl>;
using Session = session::SessionFacade<ExecutionTypes, PreparedPrompt, detail::SessionImpl>;

[[nodiscard]] PreparedSession prepare_session(SessionPlan,
                                              std::unique_ptr<context::ContextDirectory>);
[[nodiscard]] PreparedSession prepare_session(std::shared_ptr<const ModelDefinition>,
                                              PreparedContext, std::uint32_t checkpoint_interval,
                                              std::uint32_t vision_max_features);

} // namespace ninfer::models::inkling2

namespace ninfer::models::session {
extern template class PreparedSessionFacade<inkling2::detail::SessionImpl>;
extern template class SessionFacade<inkling2::ExecutionTypes, inkling2::PreparedPrompt,
                                    inkling2::detail::SessionImpl>;
} // namespace ninfer::models::session
