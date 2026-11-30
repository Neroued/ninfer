#pragma once

#include "core/paged_kv_geometry.h"
#include "models/common/context/physical_reclaim.h"
#include "models/common/context/prefix.h"
#include "models/common/context/recovery_store.h"
#include "models/common/context/snapshot.h"
#include "models/common/context/work.h"
#include "models/common/session/checkpoint_record.h"
#include "models/common/session/types.h"
#include "models/common/speculative/growth.h"
#include "models/common/vision/window.h"
#include "models/common/work.h"
#include "runtime/engine/context_cache/capture_policy.h"
#include "runtime/executor/executor.h"

#include <algorithm>
#include <array>
#include <deque>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::models::session {

template <class Traits>
class SessionCore {
public:
    using ExecutionTypes       = typename Traits::ExecutionTypes;
    using Work                 = typename Traits::Work;
    using WorkRow              = typename Traits::WorkRow;
    using ForwardWork          = typename Traits::ForwardWork;
    using ContextWork          = typename Traits::ContextWork;
    using ResidencyBinding     = typename Traits::ResidencyBinding;
    using ScoreWork            = typename Traits::ScoreWork;
    using SessionPlan          = typename Traits::SessionPlan;
    using ExecutionShape       = typename Traits::ExecutionShape;
    using ContinuationMetadata = typename Traits::ContinuationMetadata;
    using RequestPlan          = typename Traits::RequestPlan;
    using PreparedPrompt       = typename Traits::PreparedPrompt;
    using ModelContext         = typename Traits::ModelContext;

    using Image        = context::StateId;
    using Continuation = context::Continuation<ContinuationMetadata>;
    using Snapshot     = context::ContextSnapshot<ContinuationMetadata>;

    using RecoveryPoint    = runtime::RecoveryPoint<CheckpointHandle>;
    using RecoveryAccount  = context::MetadataAccount;
    using RecoveryTopology = context::RecoveryIndex<runtime::RecoveryHandle>;

    using Checkpoint  = CheckpointRecord<ContinuationMetadata>;
    using Checkpoints = CheckpointStoreFor<ContinuationMetadata>;

    struct PreparedCheckpoint {
        typename Checkpoints::Reservation record;
        context::PrefixRef identity;
    };

    enum class Phase { Prefill, Replay, Active, Pending, Finished };

    struct CaptureReservation {
        context::StateDirectory* states = nullptr;
        Checkpoints* checkpoints        = nullptr;
        Image destination;
        std::optional<context::RecordReservation> host;
        context::PrefixRef identity;
        std::vector<std::pair<CheckpointHandle, runtime::CheckpointRole>> records;

        ~CaptureReservation() {
            if (destination.valid() && !states->release(destination)) std::terminate();
            for (const auto& [record, role] : records) {
                if (checkpoints->valid(record)) {
                    if (!checkpoints->erase(record)) std::terminate();
                } else {
                    checkpoints->cancel(record);
                }
            }
        }
    };

    struct Sequence {
        std::uint64_t id = 0, epoch = 1;
        std::uint32_t lane               = 0;
        std::uint64_t binding_generation = 0;
        std::shared_ptr<const RequestPlan> request;
        context::RequestLedger ledger;
        context::PrefixBuilder prefix;
        Continuation continuation;
        Image write_destination;
        std::array<context::HistoryOwner, 2> histories;
        Phase phase = Phase::Prefill, resume_phase = Phase::Active;
        std::uint32_t reused = 0, replay_target = 0, recovery_peak = 0;
        std::optional<ExecutionUnit> permit;
        std::uint32_t permitted_frontier = 0;
        std::size_t next_capture         = 0;
        std::vector<CapturePoint> captures;
        std::uint32_t last_saved = 0, last_intermediate_attempt = 0;
        std::optional<std::uint32_t> retry_frontier;
        std::unique_ptr<CaptureReservation> capture;
        bool capture_pending          = false;
        std::uint64_t membership_mark = 0;
        bool computing                = false;
        SpeculativeStats speculative;
        speculative::SequenceSpeculativeState speculative_state;
    };

    struct Suspended final : SuspendedBase {
        SessionCore* core = nullptr;
        std::unique_ptr<Sequence> sequence;

        ~Suspended() override {
            if (snapshot && core && core->checkpoints.valid(*snapshot) &&
                !core->checkpoints.erase(*snapshot))
                std::terminate();
        }
    };

    enum class StateBindingAction { Root, Move, Fork, Convert, Restore, Split };

    struct BindOperation {
        static constexpr auto kind = ContextOperationKind::Bind;
        std::uint32_t lane = 0, frontier = 0, target = 0, peak = 0;
        runtime::PlacementId placement;
        std::shared_ptr<const RequestPlan> request;
        ResumeState* resume = nullptr;
        std::unique_ptr<Sequence> binding;
        std::optional<CheckpointHandle> source;
        std::optional<typename Checkpoints::Lease> source_lease;
        std::vector<typename Checkpoints::Lease> carried_leases;
        std::vector<CheckpointHandle> carried, retired;
        std::vector<std::pair<CheckpointHandle, CheckpointHandle>> clones;
        Image source_image;
        StateBindingAction state_action = StateBindingAction::Root;
        bool consume_source             = false;
        context::ContextDemandId state_target;
        std::array<context::ContextDemandId, 2> history_targets;
    };

    struct BindingPlan {
        BindingEvaluation evaluation;
        BindOperation action;
        ContextDemand demand;
        std::vector<CheckpointHandle> retired;
    };

    struct CaptureOperation {
        static constexpr auto kind = ContextOperationKind::Capture;
        std::uint32_t lane         = 0;
        std::unique_ptr<CaptureReservation> reservation;
        std::optional<Snapshot> snapshot;
    };

    struct RelocationTargets {
        context::ContextDemandId state;
        std::array<context::ContextDemandId, 2> histories;
    };

    struct PauseOperation {
        static constexpr auto kind = ContextOperationKind::Pause;
        std::uint32_t lane         = 0;
        std::unique_ptr<Suspended> paused;
        runtime::PauseAction action;
        PreparedCheckpoint checkpoint;
        RelocationTargets relocation;
        context::HostDemandIds host_targets;
    };

    struct DemoteOperation {
        static constexpr auto kind = ContextOperationKind::Demote;
        std::shared_ptr<const DemotionPlan> plan;
        std::vector<typename Checkpoints::Lease> sources;
        context::HostDemandIds targets;
    };

    struct MaintenanceOperation {
        static constexpr auto kind = ContextOperationKind::Maintenance;
    };

    struct ContextOperation {
        using Action = std::variant<BindOperation, CaptureOperation, PauseOperation,
                                    DemoteOperation, MaintenanceOperation>;
        context::ContextTransaction migration;
        Action action;
        runtime::ExecutionReservation reservation;
        std::optional<runtime::ExecutionTicket> ticket;
        std::optional<ContextResult> result;
        bool preparing_resources = false;
        bool actions_prepared    = false;
        bool final_batch         = false;
        std::map<std::uint32_t, context::ContextActionCursor> cursors;
        ContextWork residency;
        std::vector<runtime::ContextTransferObservation> previous_transfers;

        ContextOperation(context::ContextDirectory& directory, Action value,
                         runtime::ExecutionReservation reserved)
            : migration(directory), action(std::move(value)), reservation(std::move(reserved)) {}

        ContextOperation(context::ContextTransaction&& transaction, Action value,
                         runtime::ExecutionReservation reserved)
            : migration(std::move(transaction)), action(std::move(value)),
              reservation(std::move(reserved)) {}

        [[nodiscard]] ContextOperationKind kind() const {
            return std::visit([](const auto& value) { return value.kind; }, action);
        }
    };

    struct ComputeTransaction {
        enum class Kind { Prefill, Replay, Ordinary, Speculative, Control, Score };

        Kind kind;
        context::ContextTransaction context;
        runtime::ExecutionTicket ticket;
        std::uint64_t vision_id = 0;
        std::vector<SequenceHandle> members;
        std::vector<WorkRow> rows;
        std::optional<speculative::DecodeRoundPlan> round;
        std::vector<std::uint8_t> could_speculate;
        std::optional<speculative::CostQuery> cost_query;
        bool record_online_cost = true;
        std::optional<ComputeResult> result;
        ExecutionSample observed_result;
        std::vector<runtime::CommitDecision> decisions;
        std::unique_ptr<context::ContextTransaction> completion;
        bool committed = false;
        bool discarded = false;
        std::optional<SessionEvent> event;

        ComputeTransaction(Kind k, context::ContextDirectory& directory)
            : kind(k), context(directory) {}
    };

    struct Scoring {
        std::uint32_t first_target = 1;
        std::optional<SequenceHandle> sequence;
        runtime::ExecutionTicket ticket;
        std::vector<float> logprobs;
        bool finishing = false;
    };

    struct PauseReservation {
        SequenceHandle sequence;
        runtime::PauseAction action;
        ContextDemand demand;
        RelocationTargets relocation;
        context::HostDemandIds host_targets;
        runtime::ExecutionReservation execution;
        PreparedCheckpoint checkpoint;
    };

    SessionCore(ModelContext model_context, SessionPlan prepared,
                std::unique_ptr<context::ContextDirectory> prepared_directory);
    SessionCore(ModelContext model_context, SessionPlan prepared);
    ~SessionCore();

    void attach_executor(runtime::Executor<ExecutionTypes>& exec);

    // Core helpers & multi-flight compute tracking
    [[nodiscard]] std::uint32_t pool_count() const noexcept {
        return static_cast<std::uint32_t>(plan.context.pools.size());
    }

    [[nodiscard]] bool any_compute_active() const noexcept {
        for (const auto& c : computes)
            if (c) return true;
        return !zero_source_tickets.empty();
    }

    [[nodiscard]] ComputeTransaction* find_compute(runtime::ExecutionTicket ticket) const noexcept {
        for (const auto& c : computes)
            if (c && c->ticket == ticket) return c.get();
        return nullptr;
    }

    ComputeTransaction& store_compute(std::unique_ptr<ComputeTransaction> tx) {
        if (find_compute(tx->ticket))
            throw std::logic_error("duplicate active compute transaction ticket");
        computes.push_back(std::move(tx));
        return *computes.back();
    }

    void clear_compute(runtime::ExecutionTicket ticket) noexcept {
        for (auto it = computes.begin(); it != computes.end(); ++it) {
            if (*it && (*it)->ticket == ticket) {
                computes.erase(it);
                return;
            }
        }
    }

    std::uint64_t next_membership_mark() {
        if (!++membership_clock) {
            for (auto& s : sequences)
                if (s) s->membership_mark = 0;
            ++membership_clock;
        }
        return membership_clock;
    }

    [[nodiscard]] bool valid(SequenceHandle) const noexcept;
    [[nodiscard]] Sequence& sequence(SequenceHandle) const;
    [[nodiscard]] SequenceHandle handle(const Sequence&) const;
    [[nodiscard]] runtime::ExecutionMember member(const Sequence&) const;
    [[nodiscard]] StateBindings selectors(const Sequence&) const;
    [[nodiscard]] ContextActions actions(const context::ContextTransaction&) const;
    void complete_write(Sequence&);
    void clear(Sequence&) noexcept;
    void settle(Sequence&);
    void settle(Sequence&, context::ContextTransaction&);
    void release_residency(runtime::ResidencyId);
    void submit_releases();
    void cleanup() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot usage() const noexcept { return directory.usage(); }

    // Public Session API surface (1-to-1 delegation from model::Session)
    [[nodiscard]] context::MetadataBudget& recovery_budget() const;
    [[nodiscard]] runtime::CaptureCostQuote
    capture_cost(SequenceHandle, std::uint32_t,
                 runtime::CaptureStorage = runtime::CaptureStorage::Device) const;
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

    [[nodiscard]] std::span<const runtime::KvPoolDescriptor> kv_pools() const noexcept {
        return pools;
    }
    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&&,
                                               const runtime::ResolvedExecutionOptions&);
    [[nodiscard]] std::vector<PlacementDescriptor> placement_descriptions() const;
    [[nodiscard]] std::span<const runtime::PlacementId> placements(const RequestBasePlan&) const {
        return placements_;
    }
    [[nodiscard]] runtime::PlacementId placement(SequenceHandle) const;
    [[nodiscard]] std::uint64_t load_tokens(SequenceHandle) const;
    [[nodiscard]] std::optional<SourceCandidate>
    inspect_source(const RequestBasePlan&, std::optional<CheckpointHandle>, bool consume,
                   std::span<const CheckpointHandle> carried,
                   std::span<const CheckpointHandle> retired, runtime::PlacementId placement,
                   const ResumeState* = nullptr) const;
    [[nodiscard]] BindingEvaluation
    assess_binding(const RequestBasePlan&, runtime::LaneId, const SourceCandidate&,
                   const ResumeState* = nullptr, ExecutionUnitKind = ExecutionUnitKind::Prefill,
                   std::uint32_t tokens = 0) const;
    [[nodiscard]] BindingReservation
    start_binding(const RequestBasePlan&, runtime::LaneId, const SourceCandidate&,
                  ResumeState* = nullptr, ExecutionUnitKind = ExecutionUnitKind::Prefill,
                  std::uint32_t tokens = 0);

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
                    runtime::CaptureStorage storage = runtime::CaptureStorage::Device);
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
                       bool record_online_cost                   = true);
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
    void fail_all_cleanup() noexcept { cleanup(); }

    // Internal implementation helpers
    [[nodiscard]] std::uint32_t window_end(const Sequence&, std::uint32_t begin,
                                           std::uint32_t end) const;
    [[nodiscard]] std::uint32_t unit_end(const Sequence&, ExecutionUnitKind, std::uint32_t) const;
    [[nodiscard]] BindingPlan plan_binding(const RequestBasePlan&, runtime::LaneId,
                                           const SourceCandidate&, const ResumeState*,
                                           ExecutionUnitKind, std::uint32_t) const;
    [[nodiscard]] bool source_matches(const RequestBasePlan&, CheckpointHandle,
                                      const ResumeState*) const;
    void prepare_write(Sequence&, std::uint32_t end, context::ContextTransaction&);
    [[nodiscard]] ContinuationMetadata prepare_commit(Sequence&, const WorkRow&,
                                                      std::span<const TokenId> inputs,
                                                      bool retain_recovery,
                                                      context::ContextTransaction&);
    void adopt_commit(Sequence&, const ContinuationMetadata&, bool state_written,
                      bool retain_recovery) noexcept;
    void retire_compute(const runtime::DeviceRetired&);
    void finish_result(runtime::ExecutionTicket, ComputeResult);
    void finish_score(runtime::ExecutionTicket, ScoreResult);
    [[nodiscard]] bool submit_score();
    void submit_compute(std::unique_ptr<ComputeTransaction>, runtime::ExecutionReservation, Work);

    void prepare_binding_resources(context::ContextReservation&);
    void prepare_pause_resources(context::ContextReservation&);
    void resume_context(context::ContextReservation);
    [[nodiscard]] runtime::ContextStart try_pending_maintenance();
    void submit_context();
    [[nodiscard]] ContextProgress complete_context();
    void cancel_operation() noexcept;
    [[nodiscard]] ResidencyBinding context_binding(BindOperation&);

    [[nodiscard]] PreparedCheckpoint prepare_checkpoint(Sequence&);
    [[nodiscard]] std::optional<CheckpointHandle> detach(Sequence&, runtime::CheckpointRole,
                                                         PreparedCheckpoint = {});
    [[nodiscard]] std::vector<context::PageId> checkpoint_pages(std::span<const CheckpointHandle>,
                                                                std::uint32_t pool) const;
    [[nodiscard]] std::vector<Image> checkpoint_images(std::span<const CheckpointHandle>) const;
    [[nodiscard]] ContextReleaseSet footprint(std::span<const CheckpointHandle>,
                                              bool released) const;

    // Host-demotion & conversion internal helpers
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    conversion_requirements(const Snapshot&, std::uint32_t to) const;
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    conversion_requirements(std::uint32_t from, std::uint32_t to,
                            std::span<const std::uint32_t> frontiers) const;
    [[nodiscard]] bool has_host() const noexcept;
    void seal_demotion(DemotionPlan&) const;
    [[nodiscard]] bool valid_demotion(const DemotionPlan&) const;
    [[nodiscard]] std::shared_ptr<DemotionPlan>
    demotion_for_group(const context::PhysicalReclaim::Group&, const ContextDemand&) const;
    [[nodiscard]] std::shared_ptr<DemotionPlan>
    demotion(std::span<const CheckpointHandle>) const;
    [[nodiscard]] ContextDemotion describe_demotion(std::shared_ptr<const DemotionPlan>) const;
    [[nodiscard]] context::HostWriteRequirements host_requirements(const DemotionPlan&) const;
    bool prepare_demotion(context::ContextTransaction&, const DemotionPlan&,
                          context::ContextReservation&, const context::HostDemandIds&);
    void append_host_pause_option(const Sequence&, const ContextReleaseSet& preparation_release,
                                  bool abort_writer, std::vector<PauseOption>& result) const;

    static const RequestPlan& req_plan(const RequestBasePlan& base) {
        const auto* ptr = dynamic_cast<const RequestPlan*>(base.raw().get());
        if (!ptr)
            throw std::invalid_argument(std::string(Traits::kModelName) +
                                        " request plan belongs to another model");
        return *ptr;
    }

    static std::shared_ptr<const RequestPlan> req_plan_ptr(const RequestBasePlan& base) {
        auto ptr = std::dynamic_pointer_cast<const RequestPlan>(base.raw());
        if (!ptr)
            throw std::invalid_argument(std::string(Traits::kModelName) +
                                        " request plan belongs to another model");
        return ptr;
    }

    static Suspended* suspended_of(ResumeState* r) {
        if (!r) return nullptr;
        auto* ptr = dynamic_cast<Suspended*>(r->raw());
        if (r->raw() && !ptr)
            throw std::invalid_argument(std::string(Traits::kModelName) +
                                        " resume state belongs to another model");
        return ptr;
    }

    static const Suspended* suspended_of(const ResumeState* r) {
        if (!r) return nullptr;
        const auto* ptr = dynamic_cast<const Suspended*>(r->raw());
        if (r->raw() && !ptr)
            throw std::invalid_argument(std::string(Traits::kModelName) +
                                        " resume state belongs to another model");
        return ptr;
    }

    ModelContext model;
    const SessionPlan plan;
    speculative::SpeculativeCostModel cost_model;
    const ExecutionShape& shape;
    runtime::Executor<ExecutionTypes>* executor = nullptr;
    std::unique_ptr<context::ContextDirectory> directory_owner;
    context::ContextDirectory& directory;
    context::PrefixStore prefixes{directory.metadata_budget()};
    std::vector<runtime::PlacementId> placements_;
    context::RecoveryMetadata recovery_metadata;
    mutable context::RecoveryIndex<> recovery_index{directory.metadata_budget(),
                                                    &recovery_metadata};
    Checkpoints checkpoints;
    context::MetadataAccount count_storage{directory.metadata_budget()};
    TokenCountBuilder count_builder;
    std::vector<std::unique_ptr<Sequence>> sequences;
    std::unordered_map<std::uint64_t, Sequence*> resident_sequences;
    std::uint64_t membership_clock = 0;
    std::vector<std::uint64_t> epochs;
    std::vector<runtime::KvPoolDescriptor> pools;
    std::unique_ptr<ContextOperation> operation;
    std::optional<ContextAssessment> pending_maintenance;
    std::optional<PauseReservation> pause_reservation;
    models::vision::Window vision_window;
    std::vector<std::unique_ptr<ComputeTransaction>> computes;
    std::vector<runtime::ExecutionTicket> zero_source_tickets;
    std::unique_ptr<Scoring> scoring;
    std::deque<SessionEvent> events;
    std::vector<runtime::ResidencyId> releases;
    std::optional<runtime::ExecutionTicket> release_ticket;
    std::uint64_t next_sequence       = 1;
    std::uint64_t identity_generation = 0;
};

} // namespace ninfer::models::session

#include "models/common/session/core_binding.inl"
#include "models/common/session/core_checkpoints.inl"
#include "models/common/session/core_commit.inl"
#include "models/common/session/core_context.inl"
#include "models/common/session/core_execution.inl"
#include "models/common/session/core_host_demotion.inl"
#include "models/common/session/core_lifecycle.inl"
#include "models/common/session/core_pause.inl"
#include "models/common/session/core_reclaim.inl"
