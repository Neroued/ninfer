#pragma once

#include "models/common/session/types.h"
#include "runtime/executor/executor.h"

namespace ninfer::models::session {

template <class ExecutionTypes, class PreparedPrompt, class Impl>
class SessionFacade;

template <class Impl>
class PreparedSessionFacade {
public:
    explicit PreparedSessionFacade(std::unique_ptr<Impl>);
    ~PreparedSessionFacade();
    PreparedSessionFacade(PreparedSessionFacade&&) noexcept;
    PreparedSessionFacade& operator=(PreparedSessionFacade&&) noexcept;
    PreparedSessionFacade(const PreparedSessionFacade&)            = delete;
    PreparedSessionFacade& operator=(const PreparedSessionFacade&) = delete;

private:
    std::unique_ptr<Impl> impl_;

    template <class, class, class>
    friend class SessionFacade;
};

template <class ExecutionTypes, class PreparedPrompt, class Impl>
class SessionFacade {
public:
    using RecoveryPoint     = runtime::RecoveryPoint<CheckpointHandle>;
    using RecoveryAccount   = context::MetadataAccount;
    using RecoveryTopology  = context::RecoveryIndex<runtime::RecoveryHandle>;
    using ContextDemand     = session::ContextDemand;
    using ContextAssessment = session::ContextAssessment;
    using ContextReleaseSet = session::ContextReleaseSet;
    using HostRequirement   = session::HostRequirement;

    SessionFacade(PreparedSessionFacade<Impl>&&, runtime::Executor<ExecutionTypes>&);
    ~SessionFacade();
    SessionFacade(const SessionFacade&)            = delete;
    SessionFacade& operator=(const SessionFacade&) = delete;

    [[nodiscard]] context::MetadataBudget& recovery_budget() const;
    [[nodiscard]] runtime::CaptureCostQuote
    capture_cost(SequenceHandle, std::uint32_t,
                 runtime::CaptureStorage = runtime::CaptureStorage::Automatic) const;
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    maintenance_work(const ContextAssessment&) const;
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    demotion_work(const ContextDemotion&, std::span<const CheckpointHandle> victims = {}) const;
    [[nodiscard]] std::vector<RecoveryPoint>
    recovery_points(const ContextReleaseSet& removed_device    = {},
                    std::span<const CheckpointHandle> selected = {}) const;
    [[nodiscard]] std::shared_ptr<const runtime::RecoveryDescription>
    recovery_target(const RequestBasePlan&, std::uint32_t, runtime::PlacementId,
                    runtime::CaptureStorage = runtime::CaptureStorage::Device) const;
    [[nodiscard]] runtime::PrefillBudgetPolicy prefill_budget_policy() const noexcept;
    [[nodiscard]] runtime::PrefillCandidateInfo prefill_candidate(SequenceHandle) const;
    [[nodiscard]] std::optional<SequenceHandle> prefill_continuation() const;
    void yield_prefill(SequenceHandle);

    [[nodiscard]] ContextAssessment assess(const ContextDemand&,
                                           const ContextReleaseSet& = {}) const;
    [[nodiscard]] bool releases_metadata(const ContextReleaseSet&, const ContextAssessment&) const;
    [[nodiscard]] std::uint64_t released_bytes(const ContextReleaseSet&,
                                               const ContextAssessment&) const;
    [[nodiscard]] std::uint64_t useful_release_bytes(const ContextReleaseSet&,
                                                     const ContextAssessment&) const;
    [[nodiscard]] std::vector<std::uint64_t> release_limits(const ContextAssessment&) const;
    [[nodiscard]] runtime::ContextReleaseMeasure release_measure(const ContextReleaseSet&,
                                                                 const ContextAssessment&) const;
    [[nodiscard]] runtime::ContextStart start_maintenance(const ContextAssessment&);

    [[nodiscard]] std::span<const runtime::KvPoolDescriptor> kv_pools() const noexcept;
    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&&,
                                               const runtime::ResolvedExecutionOptions&);
    [[nodiscard]] std::vector<PlacementDescriptor> placement_descriptions() const;
    [[nodiscard]] std::span<const runtime::PlacementId> placements(const RequestBasePlan&) const;
    [[nodiscard]] runtime::PlacementId placement(SequenceHandle) const;
    [[nodiscard]] std::uint64_t load_tokens(SequenceHandle) const;
    [[nodiscard]] std::optional<SourceCandidate>
    inspect_source(const RequestBasePlan&, std::optional<CheckpointHandle>, bool consume = false,
                   std::span<const CheckpointHandle> carried = {},
                   std::span<const CheckpointHandle> retired = {},
                   runtime::PlacementId placement            = {},
                   const ResumeState*                        = nullptr) const;
    [[nodiscard]] BindingEvaluation
    assess_binding(const RequestBasePlan&, runtime::LaneId, const SourceCandidate&,
                   const ResumeState* = nullptr, ExecutionUnitKind = ExecutionUnitKind::Decode,
                   std::uint32_t tokens = 1) const;
    [[nodiscard]] BindingReservation
    start_binding(const RequestBasePlan&, runtime::LaneId, const SourceCandidate&,
                  ResumeState* = nullptr, ExecutionUnitKind = ExecutionUnitKind::Decode,
                  std::uint32_t tokens = 1);

    [[nodiscard]] runtime::PrefixId checkpoint_prefix(CheckpointHandle) const;
    [[nodiscard]] std::vector<runtime::PrefixId> matching_prefixes(const RequestBasePlan&) const;
    [[nodiscard]] std::vector<runtime::PrefixRelation>
    recovery_relations(std::span<const runtime::PrefixId>) const;
    [[nodiscard]] bool recovery_precedes(runtime::PrefixId, std::uint32_t, runtime::PrefixId,
                                         std::uint32_t) const;
    [[nodiscard]] PrefixKey checkpoint_key(CheckpointHandle) const;
    [[nodiscard]] std::uint32_t prefix_domain() const noexcept;
    [[nodiscard]] CheckpointSummary checkpoint_summary(CheckpointHandle) const;
    [[nodiscard]] CheckpointMetadata checkpoint_metadata(CheckpointHandle) const;
    [[nodiscard]] bool checkpoint_matches(CheckpointHandle, const RequestBasePlan&) const;
    [[nodiscard]] std::uint32_t checkpoint_recovery_frontier(CheckpointHandle,
                                                             const RequestBasePlan&,
                                                             std::uint32_t) const;
    [[nodiscard]] context::RecoveryEvaluation<>
    evaluate_recovery(std::span<const CheckpointHandle>) const;
    [[nodiscard]] std::size_t checkpoint_extent() const noexcept;
    [[nodiscard]] std::uint64_t checkpoint_catalog_revision() const noexcept;
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    checkpoint_restore_requirements(CheckpointHandle) const;
    [[nodiscard]] bool valid_checkpoint(CheckpointHandle) const noexcept;
    [[nodiscard]] bool release_checkpoint(CheckpointHandle) noexcept;
    [[nodiscard]] bool revoke_snapshot(ResumeState&) noexcept;
    [[nodiscard]] std::size_t host_bytes_released(std::span<const CheckpointHandle>) const;
    [[nodiscard]] runtime::PauseCostQuote
    pause_cost(SequenceHandle, const PauseOption&, std::span<const CheckpointHandle> sources,
               std::span<const CheckpointHandle> victims = {}) const;
    [[nodiscard]] std::vector<PauseOption> pause_options(SequenceHandle) const;
    [[nodiscard]] bool pause_contributes(SequenceHandle, const PauseOption&,
                                         const ContextAssessment&) const;
    [[nodiscard]] bool prepare_pause(SequenceHandle, runtime::PauseAction,
                                     std::span<const CheckpointHandle> victims = {});
    [[nodiscard]] HostRequirement demotion_host_requirements(const ContextDemotion&) const;
    [[nodiscard]] ContextDemotion combine_demotions(std::span<const ContextDemotion>) const;
    [[nodiscard]] std::size_t host_write_bytes(const HostRequirement&) const;
    [[nodiscard]] ContextDemand host_demand(const HostRequirement&) const;
    [[nodiscard]] bool can_place_host(const HostRequirement&,
                                      const ContextReleaseSet& released = {}) const;
    [[nodiscard]] std::size_t
    release_redundant_host(std::span<const CheckpointHandle> excluded = {},
                           std::optional<SequenceHandle> keep         = {});
    [[nodiscard]] context::ReleasePlan<ContextRelease, ContextReleaseSet>
    plan_releases(std::span<const CheckpointHandle> allowed,
                  std::span<const CheckpointHandle> excluded, const ContextDemand&) const;
    [[nodiscard]] ContextReclaimPlan plan_reclaim(std::span<const CheckpointHandle> allowed,
                                                  std::span<const CheckpointHandle> excluded,
                                                  const ContextDemand&) const;
    [[nodiscard]] runtime::ContextStart
    start_demote(const ContextDemotion&, std::span<const CheckpointHandle> host_victims = {});
    [[nodiscard]] bool start_pause(SequenceHandle, runtime::PauseAction);
    [[nodiscard]] std::optional<CapturePreparation>
    prepare_capture(SequenceHandle, std::span<const CheckpointHandle> victims = {},
                    runtime::CaptureStorage storage = runtime::CaptureStorage::Automatic);
    [[nodiscard]] std::vector<std::uint32_t>
    capture_frontiers(SequenceHandle, std::uint32_t begin, std::uint32_t end) const;
    [[nodiscard]] bool capture_is_shared(SequenceHandle) const;
    [[nodiscard]] bool capture_is_input(SequenceHandle) const;
    [[nodiscard]] bool retry_capture(SequenceHandle);
    [[nodiscard]] std::vector<CheckpointHandle> share_capture(SequenceHandle, CheckpointHandle);
    void skip_capture(SequenceHandle, runtime::CaptureSkip = runtime::CaptureSkip::Unavailable);
    [[nodiscard]] bool reclaim_capture_reservation(const ContextAssessment&);
    [[nodiscard]] runtime::ContextStart start_capture(SequenceHandle);
    void cancel_context();
    [[nodiscard]] bool has_context_operation() const noexcept;
    [[nodiscard]] bool execution_pending(SequenceHandle) const noexcept;
    [[nodiscard]] bool context_blocks(SequenceHandle) const noexcept;
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept;

    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] ResourceReservation reserve_units(std::span<const ExecutionUnit>);
    void release_units(std::span<const SequenceHandle>) noexcept;
    [[nodiscard]] std::optional<runtime::ExecutionTicket> start_prefill(SequenceHandle,
                                                                        bool constrained = false);
    [[nodiscard]] std::optional<runtime::ExecutionTicket>
    start_prefill(std::span<const SequenceHandle>, std::span<const runtime::PrefillGrant>,
                  runtime::PrefillStepHints = {});
    [[nodiscard]] std::optional<runtime::ExecutionTicket> start_replay(SequenceHandle);
    [[nodiscard]] std::optional<runtime::ExecutionTicket>
    start_decode(std::span<const SequenceHandle>, std::span<const runtime::RoundBudget>,
                 std::span<const std::uint8_t> constrained = {},
                 runtime::DecodeStepHints                  = {});
    [[nodiscard]] std::span<const std::uint32_t> decode_graph_rows() const noexcept;
    [[nodiscard]] std::optional<runtime::ExecutionTicket>
    start_decode_extents(std::span<const SequenceHandle>, std::span<const std::uint32_t> extents,
                         std::span<const std::uint8_t> constrained = {});
    [[nodiscard]] std::optional<runtime::ExecutionTicket>
    start_decode_round(std::span<const SequenceHandle>, speculative::DecodeRoundRequest,
                       std::span<const std::uint8_t> constrained = {});
    [[nodiscard]] std::optional<runtime::ExecutionTicket>
    start_decode_probe(std::span<const SequenceHandle>, const speculative::RoundRoute&,
                       std::span<const std::uint32_t> extents,
                       std::span<const std::uint8_t> constrained = {},
                       bool record_online_cost                   = false);
    [[nodiscard]] speculative::CostModelSummary speculative_cost_summary() const noexcept;
    [[nodiscard]] std::vector<std::uint32_t> decode_target_widths() const;
    [[nodiscard]] speculative::CalibrationConstraints calibration_constraints() const;
    [[nodiscard]] std::optional<speculative::CostQuery>
    decode_cost_query(runtime::ExecutionTicket) const noexcept;
    void fit_speculative_cost_model(std::span<const speculative::TimedCostAnchor>,
                                    double elapsed_ms);
    [[nodiscard]] std::uint32_t decode_frontier(SequenceHandle) const;
    [[nodiscard]] std::optional<runtime::ExecutionTicket>
    start_control(std::span<const SequenceHandle>, std::span<const TokenId>, std::uint32_t stride);
    [[nodiscard]] std::optional<runtime::ExecutionTicket>
    start_zero_source(bool auto_retire = true, std::uint32_t domain_max_tokens = 0,
                      std::uint32_t rounds = 1, std::uint32_t mtp_rounds = 0,
                      std::uint32_t mtp_max_tokens = 0, std::uint32_t vocab_slot_cols = 0,
                      std::uint8_t vocab_mode = 0);
    [[nodiscard]] std::optional<runtime::ExecutionTicket> start_score(PreparedPrompt&&,
                                                                      std::uint32_t first_target);
    [[nodiscard]] std::optional<SessionEvent> poll();
    void supply(runtime::ExecutionTicket, runtime::DecisionInput&&);
    [[nodiscard]] CommitResult commit(PendingBatch&&, std::span<const runtime::CommitDecision>);
    [[nodiscard]] DiscardResult discard(PendingBatch&&) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle);
    [[nodiscard]] AbortResult abort(SequenceHandle);
    void fail_all_cleanup() noexcept;

private:
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::session
