#pragma once

#include "models/common/context/checkpoint_store.h"
#include "models/common/context/directory.h"
#include "models/common/context/prefix.h"
#include "models/common/context/recovery.h"
#include "models/common/context/recovery_value.h"
#include "models/common/context/release_inventory.h"
#include "models/common/frontend/prompt.h"
#include "models/common/speculative/calibration.h"
#include "models/common/speculative/controller.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/placement.h"
#include "runtime/executor/contract.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <variant>
#include <vector>

namespace ninfer::models::session {

using ContextDemand         = context::ContextDemand;
using ContextAssessment     = context::ContextAssessment;
using ContextReleaseSet     = context::ContextReleaseSet;
using CheckpointHandle      = context::CheckpointHandle;
using PrefixKey             = runtime::PrefixKey;
using SequenceHandle        = runtime::SequenceId;
using PhysicalUsageSnapshot = context::ContextUsage;
using HostRequirement       = context::HostWriteRequirements;

struct ResourceReservation {
    runtime::UnitReservationStatus status = runtime::UnitReservationStatus::ContextUnavailable;
    ContextAssessment assessment;

    explicit operator bool() const noexcept {
        return status == runtime::UnitReservationStatus::Granted;
    }
};

struct CapturePoint {
    std::uint32_t frontier = 0;
    std::vector<runtime::CheckpointRole> roles;
    runtime::CheckpointOrigin origin = runtime::CheckpointOrigin::Semantic;
    SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
};

// Base request plan shared across modern models behind RequestBasePlan.
struct RequestPlanBase {
    runtime::RequestPlanSummary summary;
    context::PrefixQuery query;
    std::uint32_t domain = 0;
    std::vector<context::MediaIdentityView> media;
    std::vector<CapturePoint> captures;
    ResolvedSamplingParameters sampling;
    bool reuse = true;

    virtual ~RequestPlanBase() = default;

    [[nodiscard]] virtual const models::frontend::PreparedContextCache&
    context_cache() const noexcept = 0;
    [[nodiscard]] virtual std::span<const TokenId> prompt_token_ids() const noexcept = 0;
    [[nodiscard]] virtual bool can_checkpoint(std::uint32_t frontier) const          = 0;
    [[nodiscard]] virtual context::InputIdentityView
    identity_view(context::TokenView tokens) const = 0;
    [[nodiscard]] virtual runtime::PrefillWork
    remaining_work(std::uint32_t begin, std::uint32_t end, std::uint32_t prefill_chunk,
                   std::uint32_t vision_max_features) const = 0;

    [[nodiscard]] context::InputIdentityView identity_view() const {
        return identity_view(context::TokenView(prompt_token_ids()));
    }
};

class RequestBasePlan {
public:
    RequestBasePlan() = default;
    explicit RequestBasePlan(std::shared_ptr<const RequestPlanBase> p) noexcept
        : plan_(std::move(p)) {}

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept {
        return plan_->summary;
    }

    [[nodiscard]] const models::frontend::PreparedContextCache& context_cache() const noexcept {
        return plan_->context_cache();
    }

    [[nodiscard]] std::optional<PrefixKey> prefix_key(std::uint32_t f) const {
        if (!plan_->reuse || !f || f > plan_->summary.prompt_tokens) return {};
        return plan_->query.key(f);
    }

    [[nodiscard]] const std::shared_ptr<const RequestPlanBase>& raw() const noexcept {
        return plan_;
    }

private:
    std::shared_ptr<const RequestPlanBase> plan_;
};

struct CheckpointMetadata {
    std::uint32_t frontier           = 0;
    runtime::CheckpointRole role     = runtime::CheckpointRole::Continuation;
    bool leased                      = false;
    runtime::CheckpointOrigin origin = runtime::CheckpointOrigin::Semantic;
    SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
    runtime::PlacementId placement;
};

struct CheckpointSummary : CheckpointMetadata {
    PrefixKey key;
};

struct SourceCandidate {
    std::optional<CheckpointHandle> checkpoint;
    std::uint32_t reused_tokens = 0;
    runtime::PrefillWork remaining_work;
    std::vector<runtime::ContextTransferRequirement> transfers;
    bool consume_source = false, take_private = false;
    std::vector<CheckpointHandle> private_points, retired_points;
    runtime::PlacementId placement;
    bool local_device = false;
};

struct BindingEvaluation {
    bool source_valid = true, capacity_possible = true;
    ContextAssessment assessment;
};

struct BindingReservation {
    bool reserved = false, source_valid = true, capacity_possible = true;
    ContextAssessment assessment;
    std::vector<CheckpointHandle> retired_points;
    std::optional<CheckpointHandle> consumed_source;

    explicit operator bool() const noexcept { return reserved; }
};

struct DemotionPlan {
    struct PageVersion {
        std::uint64_t epoch   = 0;
        std::uint32_t columns = 0;
    };

    const void* owner = nullptr;
    std::vector<context::StateId> images;
    std::vector<std::uint64_t> image_epochs;
    std::array<std::vector<context::PageId>, 2> pages;
    std::array<std::vector<PageVersion>, 2> page_versions;
    std::vector<CheckpointHandle> records;

    [[nodiscard]] bool empty() const noexcept {
        return images.empty() && pages[0].empty() && pages[1].empty();
    }
};

struct ContextDemotion {
    std::vector<CheckpointHandle> sources;
    std::size_t host_bytes = 0;
    ContextReleaseSet released;
    std::shared_ptr<const DemotionPlan> impl;
};

struct ContextRelease {
    std::vector<CheckpointHandle> sources;
    ContextReleaseSet released;
};

struct PauseOption {
    runtime::PauseAction action;
    ContextDemand demand;
    ContextReleaseSet released;
    std::optional<context::HostWriteRequirements> host_write;
    std::vector<CheckpointHandle> sources;
};

struct ContextReclaimPlan {
    std::vector<ContextDemotion> demotions;
    std::vector<ContextRelease> releases;
    std::shared_ptr<const context::ReleaseInventory<ContextReleaseSet>> inventory;
};

struct SuspendedBase {
    const void* owner = nullptr;
    std::optional<CheckpointHandle> snapshot;
    std::uint32_t frontier = 0;
    context::PrefixQuery query;

    virtual ~SuspendedBase() = default;
};

class ResumeState {
public:
    explicit ResumeState(std::unique_ptr<SuspendedBase> state) noexcept : state_(std::move(state)) {}
    ResumeState(ResumeState&&) noexcept            = default;
    ResumeState& operator=(ResumeState&&) noexcept = default;
    ~ResumeState()                                 = default;

    [[nodiscard]] bool has_snapshot() const noexcept { return state_ && state_->snapshot.has_value(); }

    [[nodiscard]] std::optional<CheckpointHandle> snapshot_handle() const noexcept {
        return state_ ? state_->snapshot : std::nullopt;
    }

    [[nodiscard]] std::uint32_t frontier() const noexcept { return state_ ? state_->frontier : 0; }

    [[nodiscard]] SuspendedBase* raw() noexcept { return state_.get(); }
    [[nodiscard]] const SuspendedBase* raw() const noexcept { return state_.get(); }
    void reset_raw() noexcept { state_.reset(); }

private:
    std::unique_ptr<SuspendedBase> state_;
};

enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    std::uint32_t tokens   = 0;
};

struct PendingBatchAccess;

class PendingBatch {
public:
    PendingBatch(PendingBatch&&) noexcept = default;
    PendingBatch(const PendingBatch&)     = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return members_.size(); }
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return counts_; }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return stride_; }

    [[nodiscard]] bool row_sampled(std::size_t row) const {
        return sampled_.empty() ? counts_.at(row) > 0 : sampled_.at(row);
    }

    [[nodiscard]] bool constraint_failed(std::size_t row) const { return failed_.at(row); }
    [[nodiscard]] const ExecutionSample& execution_sample() const noexcept { return execution_; }

private:
    PendingBatch() = default;
    runtime::ExecutionTicket ticket_;
    std::vector<SequenceHandle> members_;
    std::vector<TokenId> tokens_;
    std::vector<std::int32_t> counts_;
    std::uint32_t stride_ = 1;
    bool decode_          = false;
    std::vector<std::uint8_t> failed_, sampled_;
    ExecutionSample execution_;
    friend struct PendingBatchAccess;
};

struct PendingBatchAccess {
    static PendingBatch make() { return {}; }
    static runtime::ExecutionTicket& ticket(PendingBatch& b) noexcept { return b.ticket_; }
    static const runtime::ExecutionTicket& ticket(const PendingBatch& b) noexcept {
        return b.ticket_;
    }
    static std::vector<SequenceHandle>& members(PendingBatch& b) noexcept { return b.members_; }
    static const std::vector<SequenceHandle>& members(const PendingBatch& b) noexcept {
        return b.members_;
    }
    static std::vector<TokenId>& tokens(PendingBatch& b) noexcept { return b.tokens_; }
    static std::vector<std::int32_t>& counts(PendingBatch& b) noexcept { return b.counts_; }
    static std::uint32_t& stride(PendingBatch& b) noexcept { return b.stride_; }
    static bool& decode(PendingBatch& b) noexcept { return b.decode_; }
    static std::vector<std::uint8_t>& failed(PendingBatch& b) noexcept { return b.failed_; }
    static std::vector<std::uint8_t>& sampled(PendingBatch& b) noexcept { return b.sampled_; }
    static ExecutionSample& execution(PendingBatch& b) noexcept { return b.execution_; }
};

struct PrefillRowProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    bool capture_ready                    = false;
};

struct PrefillProgress {
    std::vector<PrefillRowProgress> rows;
    std::optional<PendingBatch> pending;
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    SpeculativeStats speculative;
    bool capture_ready = false;
};

struct CommitResult {
    std::vector<CommitRowResult> rows;
};

struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count         = 0;
};

struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    SpeculativeStats speculative;
    std::optional<CheckpointHandle> checkpoint;
};

struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    SpeculativeStats speculative;
};

struct ReplayProgress {
    bool capture_ready             = false;
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    std::uint32_t frontier         = 0;
};

struct CapturePreparation {
    std::uint32_t frontier = 0;
    bool reserved          = false;
    ContextAssessment assessment;
    context::HostWriteRequirements host;
    runtime::CheckpointOrigin origin = runtime::CheckpointOrigin::Semantic;
    SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
    std::vector<CheckpointHandle> retired_points;
};

enum class ContextOperationKind : std::uint8_t { Bind, Capture, Demote, Pause, Maintenance };

struct ContextProgress {
    ContextOperationKind kind = ContextOperationKind::Bind;
    bool complete = false, published = false;
    std::optional<SequenceHandle> sequence;
    std::optional<runtime::ResidencyId> residency;
    std::optional<ResumeState> paused;
    RecoveryProgress recovery;
    std::vector<CheckpointHandle> private_points, retired_checkpoints, captured_checkpoints;
    std::vector<runtime::ContextTransferObservation> transfers;
    runtime::ContextOperationCounts operations;
    SpeculativeStats request_speculative;
};

struct ControlComplete {};

struct ScoreComplete {
    std::vector<float> logprobs;
};

struct SessionEvent {
    runtime::ExecutionTicket ticket;
    std::vector<SequenceHandle> members;
    std::variant<PrefillProgress, PendingBatch, ReplayProgress, ControlComplete, ScoreComplete,
                 ContextProgress, runtime::DecisionRequest, runtime::DecisionConsumed,
                 runtime::ExecutionComplete>
        result;
};

} // namespace ninfer::models::session
