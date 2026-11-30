#pragma once

#include "models/common/session/core.h"
#include "models/common/session/facade.h"

namespace ninfer::models::session {

template <class Impl>
PreparedSessionFacade<Impl>::PreparedSessionFacade(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

template <class Impl>
PreparedSessionFacade<Impl>::~PreparedSessionFacade() = default;

template <class Impl>
PreparedSessionFacade<Impl>::PreparedSessionFacade(PreparedSessionFacade&&) noexcept = default;

template <class Impl>
PreparedSessionFacade<Impl>&
PreparedSessionFacade<Impl>::operator=(PreparedSessionFacade&&) noexcept = default;

template <class E, class P, class Impl>
SessionFacade<E, P, Impl>::SessionFacade(PreparedSessionFacade<Impl>&& prepared,
                                         runtime::Executor<E>& executor)
    : impl_(std::move(prepared.impl_)) {
    if (!impl_) throw std::invalid_argument("invalid prepared Session");
    impl_->attach_executor(executor);
}

template <class E, class P, class Impl>
SessionFacade<E, P, Impl>::~SessionFacade() = default;

template <class E, class P, class Impl>
context::MetadataBudget& SessionFacade<E, P, Impl>::recovery_budget() const {
    return impl_->recovery_budget();
}

template <class E, class P, class Impl>
runtime::CaptureCostQuote SessionFacade<E, P, Impl>::capture_cost(SequenceHandle h, std::uint32_t f,
                                                                  runtime::CaptureStorage s) const {
    return impl_->capture_cost(h, f, s);
}

template <class E, class P, class Impl>
std::vector<runtime::ContextTransferRequirement>
SessionFacade<E, P, Impl>::maintenance_work(const ContextAssessment& a) const {
    return impl_->maintenance_work(a);
}

template <class E, class P, class Impl>
std::vector<runtime::ContextTransferRequirement>
SessionFacade<E, P, Impl>::demotion_work(const ContextDemotion& d,
                                         std::span<const CheckpointHandle> v) const {
    return impl_->demotion_work(d, v);
}

template <class E, class P, class Impl>
std::vector<typename SessionFacade<E, P, Impl>::RecoveryPoint>
SessionFacade<E, P, Impl>::recovery_points(const ContextReleaseSet& r,
                                           std::span<const CheckpointHandle> s) const {
    return impl_->recovery_points(r, s);
}

template <class E, class P, class Impl>
std::shared_ptr<const runtime::RecoveryDescription>
SessionFacade<E, P, Impl>::recovery_target(const RequestBasePlan& b, std::uint32_t f,
                                           runtime::PlacementId p,
                                           runtime::CaptureStorage s) const {
    return impl_->recovery_target(b, f, p, s);
}

template <class E, class P, class Impl>
runtime::PrefillBudgetPolicy SessionFacade<E, P, Impl>::prefill_budget_policy() const noexcept {
    return impl_->prefill_budget_policy();
}

template <class E, class P, class Impl>
runtime::PrefillCandidateInfo
SessionFacade<E, P, Impl>::prefill_candidate(SequenceHandle h) const {
    return impl_->prefill_candidate(h);
}

template <class E, class P, class Impl>
std::optional<SequenceHandle> SessionFacade<E, P, Impl>::prefill_continuation() const {
    return impl_->prefill_continuation();
}

template <class E, class P, class Impl>
void SessionFacade<E, P, Impl>::yield_prefill(SequenceHandle h) {
    impl_->yield_prefill(h);
}

template <class E, class P, class Impl>
ContextAssessment SessionFacade<E, P, Impl>::assess(const ContextDemand& d,
                                                    const ContextReleaseSet& r) const {
    return impl_->assess(d, r);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::releases_metadata(const ContextReleaseSet& r,
                                                  const ContextAssessment& a) const {
    return impl_->releases_metadata(r, a);
}

template <class E, class P, class Impl>
std::uint64_t SessionFacade<E, P, Impl>::released_bytes(const ContextReleaseSet& r,
                                                        const ContextAssessment& a) const {
    return impl_->released_bytes(r, a);
}

template <class E, class P, class Impl>
std::uint64_t SessionFacade<E, P, Impl>::useful_release_bytes(const ContextReleaseSet& r,
                                                              const ContextAssessment& a) const {
    return impl_->useful_release_bytes(r, a);
}

template <class E, class P, class Impl>
std::vector<std::uint64_t>
SessionFacade<E, P, Impl>::release_limits(const ContextAssessment& a) const {
    return impl_->release_limits(a);
}

template <class E, class P, class Impl>
runtime::ContextReleaseMeasure
SessionFacade<E, P, Impl>::release_measure(const ContextReleaseSet& r,
                                           const ContextAssessment& a) const {
    return impl_->release_measure(r, a);
}

template <class E, class P, class Impl>
runtime::ContextStart SessionFacade<E, P, Impl>::start_maintenance(const ContextAssessment& a) {
    return impl_->start_maintenance(a);
}

template <class E, class P, class Impl>
std::span<const runtime::KvPoolDescriptor> SessionFacade<E, P, Impl>::kv_pools() const noexcept {
    return impl_->kv_pools();
}

template <class E, class P, class Impl>
RequestBasePlan SessionFacade<E, P, Impl>::plan_request(P&& prompt,
                                                        const runtime::ResolvedExecutionOptions& o) {
    return impl_->plan_request(std::move(prompt), o);
}

template <class E, class P, class Impl>
std::vector<PlacementDescriptor> SessionFacade<E, P, Impl>::placement_descriptions() const {
    return impl_->placement_descriptions();
}

template <class E, class P, class Impl>
std::span<const runtime::PlacementId>
SessionFacade<E, P, Impl>::placements(const RequestBasePlan& b) const {
    return impl_->placements(b);
}

template <class E, class P, class Impl>
runtime::PlacementId SessionFacade<E, P, Impl>::placement(SequenceHandle h) const {
    return impl_->placement(h);
}

template <class E, class P, class Impl>
std::uint64_t SessionFacade<E, P, Impl>::load_tokens(SequenceHandle h) const {
    return impl_->load_tokens(h);
}

template <class E, class P, class Impl>
std::optional<SourceCandidate>
SessionFacade<E, P, Impl>::inspect_source(const RequestBasePlan& b,
                                          std::optional<CheckpointHandle> h, bool consume,
                                          std::span<const CheckpointHandle> carried,
                                          std::span<const CheckpointHandle> retired,
                                          runtime::PlacementId placement,
                                          const ResumeState* resume) const {
    return impl_->inspect_source(b, h, consume, carried, retired, placement, resume);
}

template <class E, class P, class Impl>
BindingEvaluation SessionFacade<E, P, Impl>::assess_binding(const RequestBasePlan& b,
                                                            runtime::LaneId lane,
                                                            const SourceCandidate& c,
                                                            const ResumeState* resume,
                                                            ExecutionUnitKind kind,
                                                            std::uint32_t tokens) const {
    return impl_->assess_binding(b, lane, c, resume, kind, tokens);
}

template <class E, class P, class Impl>
BindingReservation SessionFacade<E, P, Impl>::start_binding(const RequestBasePlan& b,
                                                            runtime::LaneId lane,
                                                            const SourceCandidate& c,
                                                            ResumeState* resume,
                                                            ExecutionUnitKind kind,
                                                            std::uint32_t tokens) {
    return impl_->start_binding(b, lane, c, resume, kind, tokens);
}

template <class E, class P, class Impl>
runtime::PrefixId SessionFacade<E, P, Impl>::checkpoint_prefix(CheckpointHandle h) const {
    return impl_->checkpoint_prefix(h);
}

template <class E, class P, class Impl>
std::vector<runtime::PrefixId>
SessionFacade<E, P, Impl>::matching_prefixes(const RequestBasePlan& b) const {
    return impl_->matching_prefixes(b);
}

template <class E, class P, class Impl>
std::vector<runtime::PrefixRelation>
SessionFacade<E, P, Impl>::recovery_relations(std::span<const runtime::PrefixId> ids) const {
    return impl_->recovery_relations(ids);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::recovery_precedes(runtime::PrefixId a, std::uint32_t af,
                                                  runtime::PrefixId b, std::uint32_t bf) const {
    return impl_->recovery_precedes(a, af, b, bf);
}

template <class E, class P, class Impl>
PrefixKey SessionFacade<E, P, Impl>::checkpoint_key(CheckpointHandle h) const {
    return impl_->checkpoint_key(h);
}

template <class E, class P, class Impl>
std::uint32_t SessionFacade<E, P, Impl>::prefix_domain() const noexcept {
    return impl_->prefix_domain();
}

template <class E, class P, class Impl>
CheckpointSummary SessionFacade<E, P, Impl>::checkpoint_summary(CheckpointHandle h) const {
    return impl_->checkpoint_summary(h);
}

template <class E, class P, class Impl>
CheckpointMetadata SessionFacade<E, P, Impl>::checkpoint_metadata(CheckpointHandle h) const {
    return impl_->checkpoint_metadata(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::checkpoint_matches(CheckpointHandle h,
                                                   const RequestBasePlan& b) const {
    return impl_->checkpoint_matches(h, b);
}

template <class E, class P, class Impl>
std::uint32_t SessionFacade<E, P, Impl>::checkpoint_recovery_frontier(CheckpointHandle h,
                                                                      const RequestBasePlan& b,
                                                                      std::uint32_t t) const {
    return impl_->checkpoint_recovery_frontier(h, b, t);
}

template <class E, class P, class Impl>
context::RecoveryEvaluation<>
SessionFacade<E, P, Impl>::evaluate_recovery(std::span<const CheckpointHandle> a) const {
    return impl_->evaluate_recovery(a);
}

template <class E, class P, class Impl>
std::size_t SessionFacade<E, P, Impl>::checkpoint_extent() const noexcept {
    return impl_->checkpoint_extent();
}

template <class E, class P, class Impl>
std::uint64_t SessionFacade<E, P, Impl>::checkpoint_catalog_revision() const noexcept {
    return impl_->checkpoint_catalog_revision();
}

template <class E, class P, class Impl>
std::vector<runtime::ContextTransferRequirement>
SessionFacade<E, P, Impl>::checkpoint_restore_requirements(CheckpointHandle h) const {
    return impl_->checkpoint_restore_requirements(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::valid_checkpoint(CheckpointHandle h) const noexcept {
    return impl_->valid_checkpoint(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::release_checkpoint(CheckpointHandle h) noexcept {
    return impl_->release_checkpoint(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::revoke_snapshot(ResumeState& s) noexcept {
    return impl_->revoke_snapshot(s);
}

template <class E, class P, class Impl>
std::size_t
SessionFacade<E, P, Impl>::host_bytes_released(std::span<const CheckpointHandle> r) const {
    return impl_->host_bytes_released(r);
}

template <class E, class P, class Impl>
runtime::PauseCostQuote
SessionFacade<E, P, Impl>::pause_cost(SequenceHandle h, const PauseOption& o,
                                      std::span<const CheckpointHandle> s,
                                      std::span<const CheckpointHandle> v) const {
    return impl_->pause_cost(h, o, s, v);
}

template <class E, class P, class Impl>
std::vector<PauseOption> SessionFacade<E, P, Impl>::pause_options(SequenceHandle h) const {
    return impl_->pause_options(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::pause_contributes(SequenceHandle h, const PauseOption& o,
                                                  const ContextAssessment& a) const {
    return impl_->pause_contributes(h, o, a);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::prepare_pause(SequenceHandle h, runtime::PauseAction a,
                                              std::span<const CheckpointHandle> v) {
    return impl_->prepare_pause(h, a, v);
}

template <class E, class P, class Impl>
HostRequirement
SessionFacade<E, P, Impl>::demotion_host_requirements(const ContextDemotion& d) const {
    return impl_->demotion_host_requirements(d);
}

template <class E, class P, class Impl>
ContextDemotion
SessionFacade<E, P, Impl>::combine_demotions(std::span<const ContextDemotion> q) const {
    return impl_->combine_demotions(q);
}

template <class E, class P, class Impl>
std::size_t SessionFacade<E, P, Impl>::host_write_bytes(const HostRequirement& w) const {
    return impl_->host_write_bytes(w);
}

template <class E, class P, class Impl>
ContextDemand SessionFacade<E, P, Impl>::host_demand(const HostRequirement& w) const {
    return impl_->host_demand(w);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::can_place_host(const HostRequirement& w,
                                               const ContextReleaseSet& r) const {
    return impl_->can_place_host(w, r);
}

template <class E, class P, class Impl>
std::size_t SessionFacade<E, P, Impl>::release_redundant_host(std::span<const CheckpointHandle> e,
                                                              std::optional<SequenceHandle> k) {
    return impl_->release_redundant_host(e, k);
}

template <class E, class P, class Impl>
context::ReleasePlan<ContextRelease, ContextReleaseSet>
SessionFacade<E, P, Impl>::plan_releases(std::span<const CheckpointHandle> a,
                                         std::span<const CheckpointHandle> e,
                                         const ContextDemand& d) const {
    return impl_->plan_releases(a, e, d);
}

template <class E, class P, class Impl>
ContextReclaimPlan SessionFacade<E, P, Impl>::plan_reclaim(std::span<const CheckpointHandle> a,
                                                           std::span<const CheckpointHandle> e,
                                                           const ContextDemand& d) const {
    return impl_->plan_reclaim(a, e, d);
}

template <class E, class P, class Impl>
runtime::ContextStart
SessionFacade<E, P, Impl>::start_demote(const ContextDemotion& d,
                                        std::span<const CheckpointHandle> v) {
    return impl_->start_demote(d, v);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::start_pause(SequenceHandle h, runtime::PauseAction a) {
    return impl_->start_pause(h, a);
}

template <class E, class P, class Impl>
std::optional<CapturePreparation>
SessionFacade<E, P, Impl>::prepare_capture(SequenceHandle h, std::span<const CheckpointHandle> v,
                                           runtime::CaptureStorage s) {
    return impl_->prepare_capture(h, v, s);
}

template <class E, class P, class Impl>
std::vector<std::uint32_t> SessionFacade<E, P, Impl>::capture_frontiers(SequenceHandle h,
                                                                        std::uint32_t b,
                                                                        std::uint32_t e) const {
    return impl_->capture_frontiers(h, b, e);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::capture_is_shared(SequenceHandle h) const {
    return impl_->capture_is_shared(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::capture_is_input(SequenceHandle h) const {
    return impl_->capture_is_input(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::retry_capture(SequenceHandle h) {
    return impl_->retry_capture(h);
}

template <class E, class P, class Impl>
std::vector<CheckpointHandle> SessionFacade<E, P, Impl>::share_capture(SequenceHandle h,
                                                                       CheckpointHandle s) {
    return impl_->share_capture(h, s);
}

template <class E, class P, class Impl>
void SessionFacade<E, P, Impl>::skip_capture(SequenceHandle h, runtime::CaptureSkip r) {
    impl_->skip_capture(h, r);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::reclaim_capture_reservation(const ContextAssessment& a) {
    return impl_->reclaim_capture_reservation(a);
}

template <class E, class P, class Impl>
runtime::ContextStart SessionFacade<E, P, Impl>::start_capture(SequenceHandle h) {
    return impl_->start_capture(h);
}

template <class E, class P, class Impl>
void SessionFacade<E, P, Impl>::cancel_context() {
    impl_->cancel_context();
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::has_context_operation() const noexcept {
    return impl_->has_context_operation();
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::execution_pending(SequenceHandle h) const noexcept {
    return impl_->execution_pending(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::context_blocks(SequenceHandle h) const noexcept {
    return impl_->context_blocks(h);
}

template <class E, class P, class Impl>
bool SessionFacade<E, P, Impl>::recovery_pending(SequenceHandle h) const noexcept {
    return impl_->recovery_pending(h);
}

template <class E, class P, class Impl>
PhysicalUsageSnapshot SessionFacade<E, P, Impl>::physical_usage() const noexcept {
    return impl_->usage();
}

template <class E, class P, class Impl>
ResourceReservation
SessionFacade<E, P, Impl>::reserve_units(std::span<const ExecutionUnit> units) {
    return impl_->reserve_units(units);
}

template <class E, class P, class Impl>
void SessionFacade<E, P, Impl>::release_units(std::span<const SequenceHandle> handles) noexcept {
    impl_->release_units(handles);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_prefill(SequenceHandle h, bool constrained) {
    return impl_->start_prefill(h, constrained);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_prefill(std::span<const SequenceHandle> m,
                                         std::span<const runtime::PrefillGrant> g,
                                         runtime::PrefillStepHints h) {
    return impl_->start_prefill(m, g, h);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket> SessionFacade<E, P, Impl>::start_replay(SequenceHandle h) {
    return impl_->start_replay(h);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_decode(std::span<const SequenceHandle> m,
                                        std::span<const runtime::RoundBudget> b,
                                        std::span<const std::uint8_t> c,
                                        runtime::DecodeStepHints h) {
    return impl_->start_decode(m, b, c, h);
}

template <class E, class P, class Impl>
std::span<const std::uint32_t> SessionFacade<E, P, Impl>::decode_graph_rows() const noexcept {
    return impl_->decode_graph_rows();
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_decode_extents(std::span<const SequenceHandle> m,
                                                std::span<const std::uint32_t> e,
                                                std::span<const std::uint8_t> c) {
    return impl_->start_decode_extents(m, e, c);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_decode_round(std::span<const SequenceHandle> m,
                                              speculative::DecodeRoundRequest r,
                                              std::span<const std::uint8_t> c) {
    return impl_->start_decode_round(m, r, c);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_decode_probe(std::span<const SequenceHandle> m,
                                              const speculative::RoundRoute& r,
                                              std::span<const std::uint32_t> e,
                                              std::span<const std::uint8_t> c, bool rec) {
    return impl_->start_decode_probe(m, r, e, c, rec);
}

template <class E, class P, class Impl>
speculative::CostModelSummary SessionFacade<E, P, Impl>::speculative_cost_summary() const noexcept {
    return impl_->speculative_cost_summary();
}

template <class E, class P, class Impl>
std::vector<std::uint32_t> SessionFacade<E, P, Impl>::decode_target_widths() const {
    return impl_->decode_target_widths();
}

template <class E, class P, class Impl>
speculative::CalibrationConstraints SessionFacade<E, P, Impl>::calibration_constraints() const {
    return impl_->calibration_constraints();
}

template <class E, class P, class Impl>
std::optional<speculative::CostQuery>
SessionFacade<E, P, Impl>::decode_cost_query(runtime::ExecutionTicket t) const noexcept {
    return impl_->decode_cost_query(t);
}

template <class E, class P, class Impl>
void SessionFacade<E, P, Impl>::fit_speculative_cost_model(
    std::span<const speculative::TimedCostAnchor> a, double ms) {
    impl_->fit_speculative_cost_model(a, ms);
}

template <class E, class P, class Impl>
std::uint32_t SessionFacade<E, P, Impl>::decode_frontier(SequenceHandle h) const {
    return impl_->decode_frontier(h);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_control(std::span<const SequenceHandle> m,
                                         std::span<const TokenId> t, std::uint32_t stride) {
    return impl_->start_control(m, t, stride);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_zero_source(bool auto_retire, std::uint32_t domain_max_tokens,
                                             std::uint32_t rounds, std::uint32_t mtp_rounds,
                                             std::uint32_t mtp_max_tokens,
                                             std::uint32_t vocab_slot_cols,
                                             std::uint8_t vocab_mode) {
    return impl_->start_zero_source(auto_retire, domain_max_tokens, rounds, mtp_rounds,
                                    mtp_max_tokens, vocab_slot_cols, vocab_mode);
}

template <class E, class P, class Impl>
std::optional<runtime::ExecutionTicket>
SessionFacade<E, P, Impl>::start_score(P&& prompt, std::uint32_t first_target) {
    return impl_->start_score(std::move(prompt), first_target);
}

template <class E, class P, class Impl>
std::optional<SessionEvent> SessionFacade<E, P, Impl>::poll() {
    return impl_->poll();
}

template <class E, class P, class Impl>
void SessionFacade<E, P, Impl>::supply(runtime::ExecutionTicket t, runtime::DecisionInput&& i) {
    impl_->supply(t, std::move(i));
}

template <class E, class P, class Impl>
CommitResult SessionFacade<E, P, Impl>::commit(PendingBatch&& b,
                                               std::span<const runtime::CommitDecision> d) {
    return impl_->commit(std::move(b), d);
}

template <class E, class P, class Impl>
DiscardResult SessionFacade<E, P, Impl>::discard(PendingBatch&& b) noexcept {
    return impl_->discard(std::move(b));
}

template <class E, class P, class Impl>
FinishResult SessionFacade<E, P, Impl>::finish(SequenceHandle h) {
    return impl_->finish(h);
}

template <class E, class P, class Impl>
AbortResult SessionFacade<E, P, Impl>::abort(SequenceHandle h) {
    return impl_->abort(h);
}

template <class E, class P, class Impl>
void SessionFacade<E, P, Impl>::fail_all_cleanup() noexcept {
    impl_->fail_all_cleanup();
}

} // namespace ninfer::models::session
