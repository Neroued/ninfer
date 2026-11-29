#include "runtime/engine/cluster_engine.h"
#include "models/common/context/checkpoint_store.h"
#include "models/common/context/contract.h"
#include "models/common/context/directory.h"
#include "models/common/context/recovery.h"
#include "models/common/context/release_inventory.h"
#include "models/common/speculative/calibration.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <sys/eventfd.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::runtime;
using Clock = std::chrono::steady_clock;

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(msg);
}

// --- Minimal self-contained Mock ModelContract for Tier 0 EngineCore & ClusterEngineCore tests ---
struct MockWork {
    ExecutionKind kind = ExecutionKind::Decode;
    std::vector<SequenceId> members;
    std::uint32_t rows = 1;
    bool sample        = true;
    bool auto_retire   = false;
};

struct MockResult {
    std::vector<TokenId> tokens;
    std::uint32_t processed = 1;
};

struct MockCommit {
    std::vector<CommitDecision> decisions;
};

struct MockExecutionTypes {
    using Work   = MockWork;
    using Result = MockResult;
    using Commit = MockCommit;

    [[nodiscard]] static ExecutionWork describe_work(const Work& w) {
        return {w.kind, w.rows, w.rows};
    }
};

struct MockDefinition {};

PrefixKey make_mock_prefix_key(std::span<const TokenId> tokens, std::uint32_t frontier,
                               std::uint32_t domain = 0) noexcept {
    if (frontier == 0 || frontier > tokens.size()) return {};
    std::uint64_t h0 = 14695981039346656037ULL;
    std::uint64_t h1 = 0x9e3779b97f4a7c15ULL;
    for (std::uint32_t i = 0; i < frontier; ++i) {
        const auto v = static_cast<std::uint64_t>(static_cast<std::uint32_t>(tokens[i]));
        h0 ^= v;
        h0 *= 1099511628211ULL;
        h1 ^= v + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
    }
    return PrefixKey{.digests = {h0, h1}, .frontier = frontier, .domain = domain};
}

struct MockPrompt {
    std::vector<TokenId> tokens;

    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept { return tokens; }
    [[nodiscard]] PrefixKey prefix_key(std::uint32_t frontier,
                                       std::uint32_t domain = 0) const noexcept {
        return make_mock_prefix_key(tokens, frontier, domain);
    }
};

struct MockOutputSession {
    void validate_generation_capacity(std::uint32_t) const {}
    void observe_constraint(bool, double) {}
    [[nodiscard]] bool constrained() const noexcept { return false; }
    [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t rem) const noexcept {
        return rem;
    }
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept { return {}; }
    [[nodiscard]] OutputDecision preview_model(std::span<const TokenId> tokens,
                                               std::uint32_t remaining,
                                               FinishReason limit_reason) {
        const auto accepted =
            std::min<std::uint32_t>(static_cast<std::uint32_t>(tokens.size()), remaining);
        OutputDecision d;
        d.accepted_tokens = accepted;
        if (accepted >= remaining) {
            d.finish_reason = limit_reason;
            d.continuation  = ContinuationAction::Decode;
        }
        return d;
    }
    [[nodiscard]] OutputDecision preview_control(std::span<const TokenId> tokens, std::uint32_t) {
        return {.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
    }
    [[nodiscard]] OutputDecision preview_terminal(FinishReason reason) {
        return {.accepted_tokens = 0, .finish_reason = reason};
    }
    [[nodiscard]] std::vector<OutputEvent> commit_preview() { return {}; }
    void discard_preview() noexcept {}
    struct MockOutputError {
        [[nodiscard]] std::exception_ptr exception() const { return {}; }
    };
    [[nodiscard]] std::optional<MockOutputError> output_error() const noexcept {
        return std::nullopt;
    }
    [[nodiscard]] std::uint32_t grammar_masks(std::span<const TokenId>,
                                              std::span<std::uint32_t>) const {
        return 0;
    }
    void constraint_uploaded(std::size_t) {}
    [[nodiscard]] ConstraintObservation constraint_observation() const { return {}; }
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() { return {}; }
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const { return {}; }
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept { return 0; }
    [[nodiscard]] std::string matched_stop_string() const { return {}; }
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const { return {}; }
};

struct MockFrontend {
    MockOutputSession make_output_session(const MockPrompt&, const StopPolicy&,
                                          const OutputOptions&, const ThinkingControlOptions&,
                                          const std::optional<OutputConstraint>&,
                                          const ToolChoice&) const {
        return {};
    }
    [[nodiscard]] MockPrompt prepare_tokens(std::vector<TokenId> ids, bool = false) const {
        return {std::move(ids)};
    }
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view) const { return {1, 2}; }
};

struct MockCacheAdvice {
    bool update_session_index = false;
    std::optional<std::uint64_t> session_key;
};

struct MockBasePlan {
    std::vector<TokenId> tokens;
    std::uint32_t domain = 0;
    RequestPlanSummary sum;
    MockCacheAdvice advice;

    [[nodiscard]] const RequestPlanSummary& summary() const noexcept { return sum; }
    [[nodiscard]] const MockCacheAdvice& context_cache() const noexcept { return advice; }
    [[nodiscard]] std::optional<PrefixKey> prefix_key(std::uint32_t frontier) const {
        if (frontier == 0 || frontier > tokens.size()) return std::nullopt;
        return make_mock_prefix_key(tokens, frontier, domain);
    }
};

using MockCheckpoint = models::context::CheckpointHandle;

struct MockUsage {
    std::size_t device_bytes = 0, host_bytes = 0;
    void merge(const MockUsage& o) {
        device_bytes += o.device_bytes;
        host_bytes += o.host_bytes;
    }
    void subtract(const MockUsage& o) {
        device_bytes -= o.device_bytes;
        host_bytes -= o.host_bytes;
    }
    [[nodiscard]] bool empty() const noexcept { return !device_bytes && !host_bytes; }
};

struct MockDemand {
    std::size_t device_bytes = 0, host_bytes = 0;
};

struct MockAssessment {
    MockDemand demand;
    [[nodiscard]] bool ready() const noexcept { return true; }
    [[nodiscard]] bool feasible() const noexcept { return true; }
    [[nodiscard]] bool requires_maintenance() const noexcept { return false; }
    [[nodiscard]] bool waiting() const noexcept { return false; }
    [[nodiscard]] bool impossible() const noexcept { return false; }
};

struct MockSourceCandidate {
    std::optional<MockCheckpoint> checkpoint;
    PlacementId placement{0};
    std::uint32_t reused_tokens = 0;
    PrefillWork remaining_work;
    std::vector<ContextTransferRequirement> transfers;
    bool local_device   = true;
    bool consume_source = false;
    bool take_private   = false;
    std::vector<MockCheckpoint> retired_points;
    std::vector<MockCheckpoint> private_points;
};

struct MockResumeState {
    [[nodiscard]] bool has_snapshot() const noexcept { return false; }
    [[nodiscard]] std::optional<MockCheckpoint> snapshot_handle() const noexcept { return {}; }
    [[nodiscard]] std::uint32_t frontier() const noexcept { return 0; }
};

enum class MockUnitKind : std::uint8_t { Prefill, Replay, Decode, Control };

struct MockExecutionUnit {
    SequenceId sequence;
    MockUnitKind kind    = MockUnitKind::Decode;
    std::uint32_t tokens = 1;
};

struct MockUnitReservation {
    UnitReservationStatus status = UnitReservationStatus::Granted;
    MockAssessment assessment;
    explicit operator bool() const noexcept { return status == UnitReservationStatus::Granted; }
};

struct MockBindReservation {
    bool ok                = true;
    bool source_valid      = true;
    bool capacity_possible = true;
    MockAssessment assessment;
    std::vector<MockCheckpoint> retired_points;
    std::optional<MockCheckpoint> consumed_source;
    explicit operator bool() const noexcept { return ok; }
};

struct MockPendingBatch {
    ExecutionTicket ticket;
    std::vector<SequenceId> members;
    std::vector<TokenId> toks;
    std::vector<std::int32_t> counts;
    std::vector<std::uint8_t> sampled;
    ExecutionSample sample_obs;

    [[nodiscard]] std::size_t row_count() const noexcept { return members.size(); }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return 1; }
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return toks; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return counts; }
    [[nodiscard]] bool row_sampled(std::size_t i) const noexcept {
        return sampled.empty() ? true : sampled[i] != 0;
    }
    [[nodiscard]] bool constraint_failed(std::size_t) const noexcept { return false; }
    [[nodiscard]] ExecutionSample execution_sample() const noexcept { return sample_obs; }
};

struct MockPrefillStep {
    BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    bool capture_ready                    = false;
};

struct MockPrefillProgress {
    std::vector<MockPrefillStep> rows;
    std::optional<MockPendingBatch> pending;
};

struct MockReplayProgress {
    bool capture_ready             = false;
    std::uint32_t processed_tokens = 0;
    bool complete                  = true;
    std::uint32_t frontier         = 0;
};

struct MockControlComplete {};
struct MockScoreComplete {
    std::vector<float> logprobs;
};

struct MockContextProgress {
    enum class Kind { Bind, Capture, Pause, Demote, Maintenance };
    Kind kind      = Kind::Bind;
    bool complete  = true;
    bool published = true;
    std::optional<SequenceId> sequence;
    std::optional<ResidencyId> residency;
    std::optional<MockResumeState> paused;
    RecoveryProgress recovery;
    std::vector<MockCheckpoint> private_points;
    std::vector<MockCheckpoint> retired_checkpoints;
    std::vector<MockCheckpoint> captured_checkpoints;
    ContextOperationCounts operations;
    std::vector<ContextTransferObservation> transfers;
    SpeculativeStats request_speculative;
};

struct MockCommitRow {
    CommitDisposition disposition = CommitDisposition::Active;
    bool capture_ready            = false;
    SpeculativeStats speculative;
};

struct MockCommitResult {
    std::vector<MockCommitRow> rows;
};

struct MockDiscardResult {
    ConsumeStatus status = ConsumeStatus::Consumed;
};

struct MockFinishResult {
    ConsumeStatus status = ConsumeStatus::Consumed;
    SpeculativeStats speculative;
    std::optional<MockCheckpoint> checkpoint;
};

struct MockAbortResult {
    ConsumeStatus status = ConsumeStatus::Consumed;
    SpeculativeStats speculative;
};

struct MockSessionEvent {
    ExecutionTicket ticket;
    std::vector<SequenceId> members;
    std::variant<DecisionRequest, DecisionConsumed, MockContextProgress, ExecutionComplete,
                 MockPendingBatch, MockPrefillProgress, MockReplayProgress, MockControlComplete,
                 MockScoreComplete>
        result;
};

struct MockExecutor final : Executor<MockExecutionTypes> {
    struct Flight {
        ExecutionTicket ticket;
        MockWork work;
        Clock::time_point ready_at;
        std::uint64_t started_ns = 0;
        bool active      = false;
        bool result_sent = false;
        bool committed   = false;
        bool notified    = false;
    };

    explicit MockExecutor(std::uint32_t compute_frames, std::uint32_t max_rows,
                          std::chrono::milliseconds step_delay)
        : Executor<MockExecutionTypes>(max_rows), pool_({compute_frames, 1}),
          step_delay_(step_delay), flights_(compute_frames) {
        efd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (efd_ < 0) throw std::runtime_error("eventfd failed");
        this->observations_.resize(1);
        this->rank_descriptions_.push_back(
            {0, 0, 0, "MockGPU", false, {0, 1}, {0, 1}, {0, 1}, {0, 1}, {0, 1}});
        timer_thread_ = std::thread([this] { timer_loop(); });
    }

    ~MockExecutor() override {
        {
            std::lock_guard lock(mu_);
            stop_timer_ = true;
        }
        timer_cv_.notify_all();
        if (timer_thread_.joinable()) timer_thread_.join();
        if (efd_ >= 0) ::close(efd_);
    }

    void bind_to_current_thread() override {}
    [[nodiscard]] SessionEpoch epoch() const noexcept override { return {1}; }
    [[nodiscard]] ExecutionCapacity capacity() const noexcept override { return pool_.capacity(); }
    [[nodiscard]] int poll_fd() const noexcept override { return efd_; }

    void wait_for_activity(std::chrono::milliseconds timeout) const override {
        if (step_delay_.count() > 0) {
            std::this_thread::sleep_for(std::min(timeout, std::chrono::milliseconds(1)));
        }
    }

    [[nodiscard]] std::optional<ExecutionReservation> try_reserve(FrameKind kind) override {
        std::lock_guard lock(mu_);
        if (failed_) throw std::runtime_error("executor failed");
        return pool_.try_reserve(kind);
    }

    [[nodiscard]] ExecutionTicket submit(ExecutionReservation res, MockWork work) override {
        ExecutionTicket ticket;
        {
            std::lock_guard lock(mu_);
            if (failed_) throw std::runtime_error("executor failed");
            const auto frame = res.frame();
            (void)pool_.accept(std::move(res));
            ticket = ExecutionTicket{epoch(), ++next_id_, frame};
            if (frame.kind == FrameKind::Compute) {
                ++total_compute_submits_;
                if (work.auto_retire && work.rows == 0) ++zero_source_submits_;
                auto& f       = flights_.at(frame.index);
                f.ticket      = ticket;
                f.work        = std::move(work);
                f.ready_at    = Clock::now() + step_delay_;
                f.started_ns  = observation_time_ns();
                f.active      = true;
                f.result_sent = false;
                f.committed   = false;
                f.notified    = false;
                std::uint32_t live = 0;
                for (const auto& fl : flights_)
                    if (fl.active) ++live;
                if (live > max_concurrent_in_flight_) max_concurrent_in_flight_ = live;
            }
        }
        timer_cv_.notify_one();
        return ticket;
    }

    void supply(ExecutionTicket, DecisionInput) override {}

    [[nodiscard]] CommitReceipt commit(ExecutionTicket id, MockCommit) override {
        std::lock_guard lock(mu_);
        auto& f     = flights_.at(id.frame.index);
        f.committed = true;
        signal_fd();
        return {id, {++next_cmd_}};
    }

    void discard(ExecutionTicket id) override {
        std::lock_guard lock(mu_);
        auto& f     = flights_.at(id.frame.index);
        f.committed = true;
        signal_fd();
    }

    [[nodiscard]] std::optional<ExecutionEvent<MockExecutionTypes>> poll() override {
        std::lock_guard lock(mu_);
        drain_fd();
        if (pending_fail_) {
            auto ev = std::move(*pending_fail_);
            pending_fail_.reset();
            return ev;
        }
        if (failed_) return {};
        const auto now = Clock::now();
        for (auto& f : flights_) {
            if (!f.active) continue;
            if (f.work.auto_retire) {
                if (now < f.ready_at) continue;
                const auto ticket = f.ticket;
                f                 = {};
                pool_.retire(ticket.frame);
                ExecutionSample sample;
                sample.work = {ExecutionKind::Decode, 0, 0};
                return DeviceRetired{ticket, {++next_cmd_}, {}, sample};
            }
            if (!f.result_sent && now >= f.ready_at) {
                f.result_sent = true;
                MockResult res;
                res.processed = 1;
                if (f.work.sample) res.tokens.assign(f.work.rows, 42);
                ExecutionSample sample;
                sample.work = {f.work.kind, f.work.rows, f.work.rows};
                return ResultReady<MockExecutionTypes>{f.ticket, std::move(res), sample};
            }
            if (f.result_sent && f.committed) {
                const auto ticket     = f.ticket;
                const auto kind       = f.work.kind;
                const auto rows       = f.work.rows;
                const auto started_ns = f.started_ns;
                f                     = {};
                pool_.retire(ticket.frame);
                const auto now_ns = observation_time_ns();
                ExecutionSample sample;
                sample.work             = {kind, rows, rows};
                sample.latency.total_ns = now_ns > started_ns ? now_ns - started_ns : 1'000'000;
                this->observe_execution(sample);
                return DeviceRetired{ticket, {++next_cmd_}, {}, sample};
            }
        }
        return {};
    }

    void flush() override {}
    void drain() override {
        std::lock_guard lock(mu_);
        for (auto& f : flights_) {
            if (f.active) {
                pool_.retire(f.ticket.frame);
                f = {};
            }
        }
    }
    void fail(std::string message) override {
        std::lock_guard lock(mu_);
        if (failed_) return;
        failed_       = true;
        pending_fail_ = ExecutionFailed{{}, std::move(message)};
        signal_fd();
    }
    [[nodiscard]] bool failed() const noexcept override {
        std::lock_guard lock(mu_);
        return failed_;
    }
    [[nodiscard]] bool has_pending_work() const noexcept override {
        std::lock_guard lock(mu_);
        return pool_.busy();
    }
    void observe_in_flight(std::vector<ExecutionProgress>&) const override {}
    void measure(MeasurementCommand) override {
        std::lock_guard lock(mu_);
        ++measure_calls_;
    }

    [[nodiscard]] std::uint32_t max_concurrent_in_flight() const {
        std::lock_guard lock(mu_);
        return max_concurrent_in_flight_;
    }
    [[nodiscard]] std::uint64_t total_compute_submits() const {
        std::lock_guard lock(mu_);
        return total_compute_submits_;
    }
    [[nodiscard]] std::uint64_t zero_source_submits() const {
        std::lock_guard lock(mu_);
        return zero_source_submits_;
    }
    [[nodiscard]] std::uint32_t measure_calls() const {
        std::lock_guard lock(mu_);
        return measure_calls_;
    }

private:
    void timer_loop() noexcept {
        std::unique_lock lock(mu_);
        while (!stop_timer_) {
            Clock::time_point earliest = Clock::time_point::max();
            const auto now             = Clock::now();
            bool should_signal         = false;
            for (auto& f : flights_) {
                if (!f.active || f.result_sent || f.notified) continue;
                if (now >= f.ready_at) {
                    f.notified    = true;
                    should_signal = true;
                } else if (f.ready_at < earliest) {
                    earliest = f.ready_at;
                }
            }
            if (should_signal) signal_fd();
            if (earliest == Clock::time_point::max()) {
                timer_cv_.wait(lock);
            } else {
                timer_cv_.wait_until(lock, earliest);
            }
        }
    }

    void signal_fd() const noexcept {
        std::uint64_t v = 1;
        const auto rc   = ::write(efd_, &v, sizeof(v));
        (void)rc;
    }
    void drain_fd() const noexcept {
        std::uint64_t v = 0;
        while (::read(efd_, &v, sizeof(v)) > 0) {}
    }

    mutable std::mutex mu_;
    std::condition_variable timer_cv_;
    bool stop_timer_ = false;
    std::thread timer_thread_;
    ExecutionPool pool_;
    std::chrono::milliseconds step_delay_;
    std::vector<Flight> flights_;
    int efd_                                = -1;
    std::uint64_t next_id_                  = 0;
    std::uint64_t next_cmd_                 = 0;
    std::uint32_t max_concurrent_in_flight_ = 0;
    std::uint64_t total_compute_submits_    = 0;
    std::uint64_t zero_source_submits_      = 0;
    std::uint32_t measure_calls_            = 0;
    bool failed_                            = false;
    std::optional<ExecutionFailed> pending_fail_;
};

struct MockPreparedSession {
    std::uint32_t max_concurrency = 4;
    bool enable_prefix_cache      = false;
    std::uint32_t prefix_domain   = 0;
    std::shared_ptr<std::atomic<bool>> force_evict_flag;
};

struct MockDemotion {
    std::vector<MockCheckpoint> sources;
    MockUsage released;
    std::size_t host_bytes = 0;
};

struct MockRelease {
    std::vector<MockCheckpoint> sources;
    MockUsage released;
};

struct MockSession {
    using ContextDemand     = MockDemand;
    using ContextAssessment = MockAssessment;
    using ContextReleaseSet = MockUsage;
    using HostRequirement   = models::context::HostWriteRequirements;
    using RecoveryAccount   = models::context::MetadataAccount;
    using RecoveryTopology  = models::context::RecoveryIndex<RecoveryHandle>;
    using RecoveryPoint     = runtime::RecoveryPoint<MockCheckpoint>;
    using ReleaseInventory  = models::context::ReleaseInventory<MockUsage, MockCheckpoint>;

    MockSession(MockPreparedSession spec, Executor<MockExecutionTypes>& exec)
        : max_concurrency_(spec.max_concurrency), enable_prefix_cache_(spec.enable_prefix_cache),
          prefix_domain_(spec.prefix_domain),
          force_evict_flag_(std::move(spec.force_evict_flag)), exec_(&exec) {
        kv_pools_.push_back({{0}, "main"});
        placements_.push_back({0, {0}});
    }

    [[nodiscard]] std::uint32_t prefix_domain() const noexcept { return prefix_domain_; }

    [[nodiscard]] models::context::MetadataBudget& recovery_budget() const { return metadata_; }
    [[nodiscard]] std::vector<RecoveryPoint>
    recovery_points(const MockUsage& = {}, std::span<const MockCheckpoint> = {}) const {
        return {};
    }
    [[nodiscard]] std::shared_ptr<const RecoveryDescription>
    recovery_target(const MockBasePlan&, std::uint32_t, PlacementId,
                    CaptureStorage = CaptureStorage::Device) const {
        return std::make_shared<RecoveryDescription>();
    }
    [[nodiscard]] std::vector<ContextTransferRequirement>
    maintenance_work(const MockAssessment&) const {
        return {};
    }
    [[nodiscard]] std::vector<ContextTransferRequirement>
    demotion_work(const MockDemotion&, std::span<const MockCheckpoint> = {}) const {
        return {};
    }

    [[nodiscard]] std::span<const KvPoolDescriptor> kv_pools() const noexcept { return kv_pools_; }
    [[nodiscard]] std::vector<PlacementDescriptor> placement_descriptions() const {
        return placements_;
    }
    [[nodiscard]] std::vector<PlacementId> placements(const MockBasePlan&) const { return {{0}}; }
    [[nodiscard]] models::context::ContextUsage physical_usage() const noexcept {
        models::context::ContextUsage u;
        u.pools.push_back({0, ContextMemoryDomain::Device, 1ULL << 30, 4096, 0, 0});
        u.kv_page_groups.push_back(0);
        return u;
    }
    [[nodiscard]] std::vector<std::uint32_t> decode_target_widths() const { return {}; }
    [[nodiscard]] models::speculative::CalibrationConstraints calibration_constraints() const {
        return {};
    }
    [[nodiscard]] std::optional<models::speculative::CostQuery>
    decode_cost_query(ExecutionTicket) const noexcept {
        return {};
    }
    void fit_speculative_cost_model(std::span<const models::speculative::TimedCostAnchor>, double) {}
    [[nodiscard]] std::uint32_t decode_frontier(SequenceId) const { return 0; }
    [[nodiscard]] std::optional<ExecutionTicket>
    start_decode_probe(std::span<const SequenceId>, const models::speculative::RoundRoute&,
                       std::span<const std::uint32_t>, std::span<const std::uint8_t> = {},
                       bool = false) {
        return {};
    }

    [[nodiscard]] bool has_context_operation() const noexcept { return pending_bind_.has_value(); }
    void cancel_context() {}

    [[nodiscard]] MockBasePlan plan_request(MockPrompt prompt,
                                            const ResolvedExecutionOptions& opt) const {
        MockBasePlan plan;
        plan.tokens                      = std::move(prompt.tokens);
        plan.domain                      = prefix_domain_;
        plan.sum.prompt_tokens           = static_cast<std::uint32_t>(plan.tokens.size());
        plan.sum.effective_output_tokens = opt.requested_output_tokens;
        plan.sum.effective_limit_reason  = FinishReason::OutputLimit;
        plan.sum.publish_continuation    = enable_prefix_cache_;
        return plan;
    }

    [[nodiscard]] std::vector<MockSourceCandidate>
    root_candidates(const MockBasePlan& plan) const {
        MockSourceCandidate c;
        c.placement      = {0};
        c.reused_tokens  = 0;
        c.local_device   = true;
        c.remaining_work = {1, plan.sum.prompt_tokens, 0, 0, 0};
        return {c};
    }

    [[nodiscard]] std::optional<MockSourceCandidate>
    inspect_source(const MockBasePlan& plan, std::optional<MockCheckpoint> ckpt, bool = false,
                   std::span<const MockCheckpoint> = {}, std::span<const MockCheckpoint> = {},
                   PlacementId placement = {}, const MockResumeState* = nullptr) const {
        if (ckpt) {
            if (!valid_checkpoint(*ckpt)) return std::nullopt;
            const auto& entry = ckpts_[ckpt->index];
            if (entry.frontier == 0 || entry.frontier >= plan.sum.prompt_tokens) return std::nullopt;
            if (plan.prefix_key(entry.frontier) != entry.key) return std::nullopt;
            MockSourceCandidate c;
            c.checkpoint     = ckpt;
            c.placement      = placement;
            c.reused_tokens  = entry.frontier;
            c.local_device   = true;
            c.remaining_work = {1, plan.sum.prompt_tokens - entry.frontier, 0, 0, 0};
            return c;
        }
        MockSourceCandidate c;
        c.placement      = placement;
        c.reused_tokens  = 0;
        c.local_device   = true;
        c.remaining_work = {1, plan.sum.prompt_tokens, 0, 0, 0};
        return c;
    }
    struct CheckpointMetadata {
        std::uint32_t frontier           = 0;
        CheckpointRole role              = CheckpointRole::SharedPrefix;
        bool leased                      = false;
        CheckpointOrigin origin          = CheckpointOrigin::Semantic;
        SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
        PlacementId placement{0};
    };
    [[nodiscard]] CheckpointMetadata checkpoint_metadata(MockCheckpoint h) const {
        if (!valid_checkpoint(h)) return {};
        return CheckpointMetadata{.frontier  = ckpts_[h.index].frontier,
                                  .role      = CheckpointRole::SharedPrefix,
                                  .placement = {0}};
    }
    [[nodiscard]] CheckpointMetadata checkpoint_summary(MockCheckpoint h) const {
        return checkpoint_metadata(h);
    }
    [[nodiscard]] std::uint32_t checkpoint_recovery_frontier(MockCheckpoint h, const MockBasePlan&,
                                                             std::uint32_t f) const {
        if (!valid_checkpoint(h)) return 0;
        return std::min(f, ckpts_[h.index].frontier);
    }
    [[nodiscard]] PrefixKey checkpoint_key(MockCheckpoint h) const {
        if (!valid_checkpoint(h)) return {};
        return ckpts_[h.index].key;
    }
    [[nodiscard]] std::vector<ContextTransferRequirement>
    checkpoint_restore_requirements(MockCheckpoint) const {
        return {};
    }
    [[nodiscard]] std::size_t checkpoint_extent() const noexcept { return ckpts_.size(); }
    [[nodiscard]] std::vector<PrefixId> matching_prefixes(const MockBasePlan& plan) const {
        std::vector<PrefixId> out;
        for (const auto& entry : ckpts_) {
            if (!entry.valid || is_evicted()) continue;
            if (entry.frontier > 0 && entry.frontier < plan.sum.prompt_tokens &&
                plan.prefix_key(entry.frontier) == entry.key) {
                out.push_back(entry.prefix_id);
            }
        }
        return out;
    }
    [[nodiscard]] std::vector<PrefixRelation> recovery_relations(std::span<const PrefixId>) const {
        return {};
    }
    [[nodiscard]] bool recovery_precedes(PrefixId, std::uint32_t, PrefixId, std::uint32_t) const {
        return false;
    }
    [[nodiscard]] PrefixId checkpoint_prefix(MockCheckpoint h) const {
        if (h.index >= ckpts_.size()) return {};
        return ckpts_[h.index].prefix_id;
    }
    [[nodiscard]] bool valid_checkpoint(MockCheckpoint h) const noexcept {
        if (is_evicted()) return false;
        return h.index < ckpts_.size() && ckpts_[h.index].valid &&
               ckpts_[h.index].generation == h.generation;
    }
    [[nodiscard]] bool release_checkpoint(MockCheckpoint h) noexcept {
        if (h.index >= ckpts_.size() || !ckpts_[h.index].valid ||
            ckpts_[h.index].generation != h.generation) {
            return false;
        }
        ckpts_[h.index].valid = false;
        ++catalog_rev_;
        return true;
    }
    [[nodiscard]] std::uint64_t checkpoint_catalog_revision() const noexcept {
        return catalog_rev_ + (is_evicted() ? 1000000ULL : 0ULL);
    }
    [[nodiscard]] std::size_t host_bytes_released(std::span<const MockCheckpoint>) const {
        return 0;
    }
    [[nodiscard]] HostRequirement demotion_host_requirements(const MockDemotion&) const {
        return {};
    }
    [[nodiscard]] MockDemotion combine_demotions(std::span<const MockDemotion>) const { return {}; }
    [[nodiscard]] std::size_t host_write_bytes(const HostRequirement&) const { return 0; }
    [[nodiscard]] MockDemand host_demand(const HostRequirement&) const { return {}; }
    [[nodiscard]] bool can_place_host(const HostRequirement&, const MockUsage& = {}) const {
        return false;
    }
    [[nodiscard]] std::size_t release_redundant_host(std::span<const MockCheckpoint>,
                                                     std::optional<SequenceId> = {}) {
        return 0;
    }
    [[nodiscard]] ContextStart start_demote(const MockDemotion&,
                                            std::span<const MockCheckpoint> = {}) {
        return ContextStart::Stale;
    }

    struct BindingEval {
        bool source_valid      = true;
        bool capacity_possible = true;
        MockAssessment assessment;
    };

    [[nodiscard]] BindingEval assess_binding(const MockBasePlan&, LaneId,
                                             const MockSourceCandidate&, const MockResumeState*,
                                             MockUnitKind, std::uint32_t) const {
        return {};
    }

    [[nodiscard]] MockBindReservation start_binding(const MockBasePlan& plan, LaneId lane,
                                                    const MockSourceCandidate& source,
                                                    const MockResumeState* = nullptr,
                                                    MockUnitKind           = MockUnitKind::Decode,
                                                    std::uint32_t          = 1) {
        if (pending_bind_) return {.ok = false};
        const SequenceId seq{++next_seq_, 1};
        const ResidencyId res{lane, ++next_gen_};
        seqs_[seq.value] = SeqState{seq, res, plan.tokens, plan.sum.prompt_tokens,
                                    source.reused_tokens, source.reused_tokens, false};
        MockContextProgress prog;
        prog.kind      = MockContextProgress::Kind::Bind;
        prog.complete  = true;
        prog.published = true;
        prog.sequence  = seq;
        prog.residency = res;
        pending_bind_  = std::move(prog);
        return {};
    }

    [[nodiscard]] MockUnitReservation reserve_units(std::span<const MockExecutionUnit>) {
        return {};
    }
    void release_units(std::span<const SequenceId>) {}
    [[nodiscard]] PrefillBudgetPolicy prefill_budget_policy() const noexcept {
        return {4096, 4096, max_concurrency_, max_concurrency_, 64};
    }
    [[nodiscard]] std::optional<SequenceId> prefill_continuation() const noexcept { return {}; }
    void yield_prefill(SequenceId) {}
    [[nodiscard]] PrefillCandidateInfo prefill_candidate(SequenceId s) const {
        const auto& st = seqs_.at(s.value);
        const auto rem = st.prompt_tokens - st.prefilled;
        return {.placement = {0}, .remaining_tokens = rem, .unit_max_tokens = rem};
    }

    [[nodiscard]] std::optional<ExecutionTicket>
    start_prefill(std::span<const SequenceId> members, std::span<const PrefillGrant>,
                  PrefillStepHints = {}) {
        auto res = exec_->try_reserve(FrameKind::Compute);
        if (!res) return std::nullopt;
        MockWork w;
        w.kind = ExecutionKind::Prefill;
        w.members.assign(members.begin(), members.end());
        w.rows            = static_cast<std::uint32_t>(members.size());
        w.sample          = true;
        const auto ticket = exec_->submit(std::move(*res), std::move(w));
        for (auto m : members) seqs_.at(m.value).in_flight = true;
        txs_[ticket.id] = Tx{ticket, ExecutionKind::Prefill,
                             std::vector<SequenceId>(members.begin(), members.end()), false};
        return ticket;
    }

    [[nodiscard]] std::optional<ExecutionTicket> start_prefill(SequenceId s, bool = false) {
        const PrefillGrant g{prefill_candidate(s).unit_max_tokens, false};
        return start_prefill({&s, 1}, {&g, 1});
    }

    [[nodiscard]] std::optional<ExecutionTicket> start_replay(SequenceId) { return std::nullopt; }

    [[nodiscard]] std::optional<ExecutionTicket>
    start_decode(std::span<const SequenceId> members, std::span<const RoundBudget>,
                 std::span<const std::uint8_t> = {}, DecodeStepHints = {}) {
        auto res = exec_->try_reserve(FrameKind::Compute);
        if (!res) return std::nullopt;
        MockWork w;
        w.kind = ExecutionKind::Decode;
        w.members.assign(members.begin(), members.end());
        w.rows            = static_cast<std::uint32_t>(members.size());
        w.sample          = true;
        const auto ticket = exec_->submit(std::move(*res), std::move(w));
        for (auto m : members) seqs_.at(m.value).in_flight = true;
        txs_[ticket.id] = Tx{ticket, ExecutionKind::Decode,
                             std::vector<SequenceId>(members.begin(), members.end()), false};
        return ticket;
    }

    [[nodiscard]] std::span<const std::uint32_t> decode_graph_rows() const noexcept { return {}; }

    [[nodiscard]] std::optional<ExecutionTicket>
    start_control(std::span<const SequenceId>, std::span<const TokenId>, std::uint32_t) {
        return std::nullopt;
    }

    [[nodiscard]] std::optional<ExecutionTicket>
    start_zero_source(bool auto_retire = true, std::uint32_t = 0, std::uint32_t = 1) {
        auto res = exec_->try_reserve(FrameKind::Compute);
        if (!res) return std::nullopt;
        MockWork w;
        w.kind        = ExecutionKind::Decode;
        w.rows        = 0;
        w.sample      = false;
        w.auto_retire = auto_retire;
        return exec_->submit(std::move(*res), std::move(w));
    }

    void supply(ExecutionTicket t, DecisionInput&& in) { exec_->supply(t, std::move(in)); }

    [[nodiscard]] std::optional<MockSessionEvent> poll() {
        if (pending_bind_) {
            auto prog = std::move(*pending_bind_);
            pending_bind_.reset();
            return MockSessionEvent{{}, {}, std::move(prog)};
        }
        auto ev = exec_->poll();
        if (!ev) return std::nullopt;
        if (auto* failed = std::get_if<ExecutionFailed>(&*ev)) {
            throw std::runtime_error(failed->message);
        }
        if (auto* rr = std::get_if<ResultReady<MockExecutionTypes>>(&*ev)) {
            auto& tx = txs_.at(rr->ticket.id);
            MockPendingBatch batch;
            batch.ticket  = rr->ticket;
            batch.members = tx.members;
            batch.toks    = rr->result.tokens;
            batch.counts.assign(tx.members.size(), 1);
            batch.sampled.assign(tx.members.size(), 1);
            batch.sample_obs = rr->execution;
            if (tx.kind == ExecutionKind::Prefill) {
                MockPrefillProgress p;
                for (auto m : tx.members) {
                    auto& st         = seqs_.at(m.value);
                    const auto delta = st.prompt_tokens - st.prefilled;
                    st.prefilled     = st.prompt_tokens;
                    p.rows.push_back(
                        {{st.prompt_tokens, st.reused_tokens,
                          st.reused_tokens ? PrefixReusePath::Checkpoint : PrefixReusePath::Root},
                         delta, true, false});
                }
                p.pending = std::move(batch);
                return MockSessionEvent{rr->ticket, tx.members, std::move(p)};
            }
            return MockSessionEvent{rr->ticket, tx.members, std::move(batch)};
        }
        if (auto* ret = std::get_if<DeviceRetired>(&*ev)) {
            auto it = txs_.find(ret->ticket.id);
            if (it == txs_.end()) {
                return MockSessionEvent{ret->ticket, {}, ExecutionComplete{ret->execution, 0}};
            }
            auto tx = std::move(it->second);
            txs_.erase(it);
            for (auto m : tx.members) {
                if (auto s = seqs_.find(m.value); s != seqs_.end()) s->second.in_flight = false;
            }
            return MockSessionEvent{ret->ticket, tx.members,
                                    ExecutionComplete{ret->execution, tx.members.size()}};
        }
        return std::nullopt;
    }

    [[nodiscard]] MockCommitResult commit(MockPendingBatch&& batch,
                                          std::span<const CommitDecision> decisions) {
        MockCommitResult res;
        res.rows.resize(decisions.size());
        for (std::size_t i = 0; i < decisions.size(); ++i) {
            if (decisions[i].failed)
                res.rows[i].disposition = CommitDisposition::FailedReleased;
            else if (decisions[i].cancelled)
                res.rows[i].disposition = CommitDisposition::CancelledReleased;
            else if (decisions[i].terminal)
                res.rows[i].disposition = CommitDisposition::Finishable;
            else
                res.rows[i].disposition = CommitDisposition::Active;
        }
        (void)exec_->commit(batch.ticket, MockCommit{{decisions.begin(), decisions.end()}});
        return res;
    }

    [[nodiscard]] MockDiscardResult discard(MockPendingBatch&& batch) noexcept {
        try {
            exec_->discard(batch.ticket);
        } catch (...) {}
        return {ConsumeStatus::Consumed};
    }

    [[nodiscard]] MockFinishResult finish(SequenceId s) {
        MockFinishResult res{ConsumeStatus::Consumed};
        if (auto it = seqs_.find(s.value); it != seqs_.end()) {
            if (enable_prefix_cache_ && !is_evicted() && it->second.tokens.size() >= 2) {
                const auto frontier =
                    static_cast<std::uint32_t>(it->second.tokens.size() - 1);
                const auto key =
                    make_mock_prefix_key(it->second.tokens, frontier, prefix_domain_);
                bool exists = false;
                for (const auto& entry : ckpts_) {
                    if (entry.valid && entry.key == key) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    const auto idx = static_cast<std::uint32_t>(ckpts_.size());
                    const auto gen = ++next_ckpt_gen_;
                    ckpts_.push_back(
                        MockCkptEntry{true, gen, frontier, PrefixId{this, idx + 1, 1}, key});
                    ++catalog_rev_;
                    res.checkpoint = MockCheckpoint{this, idx, gen};
                }
            }
            seqs_.erase(it);
        }
        return res;
    }
    [[nodiscard]] MockAbortResult abort(SequenceId s) {
        seqs_.erase(s.value);
        return {ConsumeStatus::Consumed};
    }

    [[nodiscard]] bool execution_pending(SequenceId s) const noexcept {
        auto it = seqs_.find(s.value);
        return it != seqs_.end() && it->second.in_flight;
    }
    [[nodiscard]] bool context_blocks(SequenceId) const noexcept { return false; }
    [[nodiscard]] bool recovery_pending(SequenceId) const noexcept { return false; }
    [[nodiscard]] std::uint64_t load_tokens(SequenceId s) const noexcept {
        auto it = seqs_.find(s.value);
        return it == seqs_.end() ? 0 : it->second.prompt_tokens;
    }
    [[nodiscard]] PlacementId placement(SequenceId) const noexcept { return {0}; }
    [[nodiscard]] std::vector<std::uint32_t> capture_frontiers(SequenceId, std::uint32_t,
                                                               std::uint32_t) const {
        return {};
    }
    [[nodiscard]] bool retry_capture(SequenceId) const noexcept { return false; }
    void skip_capture(SequenceId, CaptureSkip = CaptureSkip::Unavailable) {}
    [[nodiscard]] bool capture_is_shared(SequenceId) const noexcept { return false; }
    [[nodiscard]] bool capture_is_input(SequenceId) const noexcept { return false; }
    struct CapturePrep {
        std::uint32_t frontier = 0;
        bool reserved          = true;
        MockAssessment assessment;
        std::vector<MockCheckpoint> retired_points;
        HostRequirement host;
        SharedCandidateEvidence evidence{};
    };
    [[nodiscard]] std::optional<CapturePrep>
    prepare_capture(SequenceId, std::span<const MockCheckpoint> = {},
                    CaptureStorage = CaptureStorage::Device) {
        return std::nullopt;
    }
    [[nodiscard]] ContextStart start_capture(SequenceId) { return ContextStart::Stale; }
    [[nodiscard]] std::vector<MockCheckpoint> share_capture(SequenceId, MockCheckpoint) {
        return {};
    }
    [[nodiscard]] CaptureCostQuote capture_cost(SequenceId, std::uint32_t,
                                                CaptureStorage = CaptureStorage::Device) const {
        return {};
    }
    [[nodiscard]] bool reclaim_capture_reservation(const MockAssessment&) { return false; }
    [[nodiscard]] models::context::ReleasePlan<MockRelease, MockUsage>
    plan_releases(std::span<const MockCheckpoint>, std::span<const MockCheckpoint>,
                  const MockDemand&) const {
        return {};
    }
    [[nodiscard]] std::uint64_t released_bytes(const MockUsage&, const MockAssessment&) const {
        return 0;
    }
    [[nodiscard]] std::uint64_t useful_release_bytes(const MockUsage&, const MockAssessment&) const {
        return 0;
    }
    [[nodiscard]] std::vector<std::uint64_t> release_limits(const MockAssessment&) const {
        return {};
    }
    [[nodiscard]] ContextReleaseMeasure release_measure(const MockUsage&,
                                                        const MockAssessment&) const {
        return {};
    }
    [[nodiscard]] bool releases_metadata(const MockUsage&, const MockAssessment&) const {
        return false;
    }
    struct ReclaimPlan {
        std::vector<MockRelease> releases;
        std::vector<MockDemotion> demotions;
        std::shared_ptr<const ReleaseInventory> inventory;
    };
    [[nodiscard]] ReclaimPlan plan_reclaim(std::span<const MockCheckpoint>,
                                           std::span<const MockCheckpoint>,
                                           const MockDemand&) const {
        return {};
    }
    [[nodiscard]] ContextStart start_maintenance(const MockAssessment&) {
        return ContextStart::Stale;
    }
    [[nodiscard]] bool revoke_snapshot(MockResumeState&) { return false; }
    struct PauseOption {
        PauseAction action;
        MockDemand demand;
        MockUsage released;
        std::optional<HostRequirement> host_write;
        std::vector<MockCheckpoint> sources;
    };
    [[nodiscard]] std::vector<PauseOption> pause_options(SequenceId) const { return {}; }
    [[nodiscard]] bool pause_contributes(SequenceId, const PauseOption&,
                                         const MockAssessment&) const {
        return false;
    }
    [[nodiscard]] MockAssessment assess(const MockDemand&, const MockUsage& = {}) const {
        return {};
    }
    [[nodiscard]] PauseCostQuote pause_cost(SequenceId, const PauseOption&,
                                            std::span<const MockCheckpoint>,
                                            std::span<const MockCheckpoint>) const {
        return {};
    }
    [[nodiscard]] bool prepare_pause(SequenceId, PauseAction, std::span<const MockCheckpoint>) {
        return false;
    }
    [[nodiscard]] bool start_pause(SequenceId, PauseAction) { return false; }
    void fail_all_cleanup() noexcept {
        pending_bind_.reset();
        txs_.clear();
        seqs_.clear();
        exec_->drain();
    }

private:
    struct MockCkptEntry {
        bool valid               = false;
        std::uint64_t generation = 0;
        std::uint32_t frontier   = 0;
        PrefixId prefix_id{};
        PrefixKey key{};
    };
    struct SeqState {
        SequenceId id;
        ResidencyId res;
        std::vector<TokenId> tokens;
        std::uint32_t prompt_tokens = 0;
        std::uint32_t reused_tokens = 0;
        std::uint32_t prefilled     = 0;
        bool in_flight              = false;
    };
    struct Tx {
        ExecutionTicket ticket;
        ExecutionKind kind = ExecutionKind::Decode;
        std::vector<SequenceId> members;
        bool committed = false;
    };

    [[nodiscard]] bool is_evicted() const noexcept {
        return force_evict_flag_ && force_evict_flag_->load(std::memory_order_acquire);
    }

    mutable models::context::MetadataBudget metadata_{4ULL << 20};
    std::uint32_t max_concurrency_ = 4;
    bool enable_prefix_cache_      = false;
    std::uint32_t prefix_domain_   = 0;
    std::shared_ptr<std::atomic<bool>> force_evict_flag_;
    Executor<MockExecutionTypes>* exec_;
    std::vector<KvPoolDescriptor> kv_pools_;
    std::vector<PlacementDescriptor> placements_;
    std::optional<MockContextProgress> pending_bind_;
    std::vector<MockCkptEntry> ckpts_;
    std::uint64_t catalog_rev_   = 1;
    std::uint64_t next_ckpt_gen_ = 0;
    std::unordered_map<std::uint64_t, SeqState> seqs_;
    std::unordered_map<std::uint64_t, Tx> txs_;
    std::uint64_t next_seq_ = 0;
    std::uint64_t next_gen_ = 0;
};

struct MockContract {
    using ModelDefinition   = MockDefinition;
    using Frontend          = MockFrontend;
    using ExecutionTypes    = MockExecutionTypes;
    using Session           = MockSession;
    using PreparedSession   = MockPreparedSession;
    using PreparedPrompt    = MockPrompt;
    using OutputSession     = MockOutputSession;
    using PublishedOutput   = std::vector<OutputEvent>;
    using RequestBasePlan   = MockBasePlan;
    using SequenceHandle    = SequenceId;
    using CheckpointHandle  = MockCheckpoint;
    using SourceCandidate   = MockSourceCandidate;
    using ResumeState       = MockResumeState;
    using ExecutionUnit     = MockExecutionUnit;
    using ExecutionUnitKind = MockUnitKind;
    using PendingBatch      = MockPendingBatch;
    using PrefillProgress   = MockPrefillProgress;
    using ReplayProgress    = MockReplayProgress;
    using ControlComplete   = MockControlComplete;
    using ScoreComplete     = MockScoreComplete;
    using ContextProgress   = MockContextProgress;
    using CommitResult      = MockCommitResult;
    using DiscardResult     = MockDiscardResult;
    using FinishResult      = MockFinishResult;
    using AbortResult       = MockAbortResult;
    using CacheSessionKey   = std::uint64_t;
};

EngineOptions make_options(std::uint32_t max_concurrency, std::uint32_t max_pending = 16) {
    EngineOptions opts;
    opts.max_context           = 1024;
    opts.max_concurrency       = max_concurrency;
    opts.max_pending_requests  = max_pending;
    opts.pending_timeout_ms    = 10000;
    opts.context_cache.enabled = false;
    opts.speculative.backend   = SpeculativeBackend::None;
    return opts;
}

ResolvedRequestOptions make_req_options(std::uint32_t out_tokens) {
    ResolvedRequestOptions opt;
    opt.execution.requested_output_tokens = out_tokens;
    opt.execution.allow_prefix_reuse      = false;
    return opt;
}

void test_multiflight_pp4_engine_core() {
    auto exec_ptr = std::make_unique<MockExecutor>(4, 4, std::chrono::milliseconds(15));
    auto* exec    = exec_ptr.get();
    InferenceInstance<MockContract> inst(std::make_shared<MockDefinition>(), MockFrontend{},
                                         std::move(exec_ptr), MockPreparedSession{4},
                                         StartupMemorySummary{});
    auto opts = make_options(4, 16);
    EngineCore<InferenceInstance<MockContract>> core(inst, opts, ContextMachineCostModel{});

    const auto t0 = Clock::now();
    std::vector<decltype(core)::Submission> subs;
    for (int i = 0; i < 4; ++i) {
        MockPrompt prompt{{1, 2, 3, 4}};
        PromptSummary sum{.prompt_tokens = 4};
        subs.push_back(core.submit(std::move(prompt), sum, 0.0, make_req_options(3),
                                   OutputConsumerMode::Aggregate, {}));
    }
    CancellationView no_cancel;
    for (auto& s : subs) {
        const auto res = s.wait(nullptr, no_cancel);
        require(res.finish_reason == FinishReason::OutputLimit, "PP4 request finish reason wrong");
        require(res.generated_token_ids.size() == 3, "PP4 request token count wrong");
    }
    const double wall_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    const auto max_conc  = exec->max_concurrent_in_flight();
    std::cout << "[PASS] multiflight_pp4: max_concurrent_in_flight=" << max_conc
              << " submits=" << exec->total_compute_submits() << " wall_ms=" << wall_ms << "\n";
    require(max_conc >= 4, "PP4 EngineCore did not fill all 4 compute frames concurrently!");
}

void test_decoupled_dp2_cluster_engine() {
    std::vector<ReplicaInstanceSpec<MockContract>> specs;
    std::vector<MockExecutor*> execs;
    for (std::uint32_t r = 0; r < 2; ++r) {
        auto ex = std::make_unique<MockExecutor>(1, 2, std::chrono::milliseconds(5));
        execs.push_back(ex.get());
        specs.push_back(ReplicaInstanceSpec<MockContract>{
            .replica_id        = r,
            .domain_id         = r,
            .failure_domain_id = r,
            .coupled_ep        = false,
            .pp_size           = 1,
            .executor          = std::move(ex),
            .prepared_session  = MockPreparedSession{2}});
    }
    InferenceInstance<MockContract> inst(std::make_shared<MockDefinition>(), MockFrontend{},
                                         std::move(specs), StartupMemorySummary{});
    auto opts = make_options(2, 16);
    ClusterEngineCore<InferenceInstance<MockContract>> cluster(inst, opts,
                                                               ContextMachineCostModel{});

    std::vector<decltype(cluster)::Submission> subs;
    for (int i = 0; i < 8; ++i) {
        MockPrompt prompt{{10, 20, 30, 40}};
        PromptSummary sum{.prompt_tokens = 4};
        subs.push_back(cluster.submit(std::move(prompt), sum, 0.0, make_req_options(2),
                                      OutputConsumerMode::Aggregate, {}));
    }
    CancellationView no_cancel;
    for (auto& s : subs) {
        const auto res = s.wait(nullptr, no_cancel);
        require(res.finish_reason == FinishReason::OutputLimit, "DP2 request failed");
        require(res.generated_token_ids.size() == 2, "DP2 generated tokens wrong");
    }
    require(execs[0]->total_compute_submits() > 0 && execs[1]->total_compute_submits() > 0,
            "DP2 did not balance requests across both replicas");

    (void)cluster.measure({MeasurementAction::Begin});
    (void)cluster.measure({MeasurementAction::End});
    require(execs[0]->measure_calls() == 2 && execs[1]->measure_calls() == 2,
            "DP2 measurement did not reach both replicas");

    execs[0]->fail("simulated node 0 crash");
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    require(cluster.is_available(),
            "cluster must remain available after 1 of 2 decoupled domains fails");
    for (int i = 0; i < 2; ++i) {
        MockPrompt prompt{{5, 6, 7, 8}};
        PromptSummary sum{.prompt_tokens = 4};
        auto sub       = cluster.submit(std::move(prompt), sum, 0.0, make_req_options(2),
                                        OutputConsumerMode::Aggregate, {});
        const auto res = sub.wait(nullptr, no_cancel);
        require(res.finish_reason == FinishReason::OutputLimit &&
                    res.generated_token_ids.size() == 2,
                "surviving Domain 1 failed to serve after Domain 0 fault");
    }
    std::cout << "[PASS] decoupled_dp2: rep0_submits=" << execs[0]->total_compute_submits()
              << " rep1_submits=" << execs[1]->total_compute_submits()
              << " isolated_domain0_survived=true\n";
}

void test_coupled_ep2_cluster_engine() {
    std::vector<ReplicaInstanceSpec<MockContract>> specs;
    std::vector<MockExecutor*> execs;
    for (std::uint32_t r = 0; r < 2; ++r) {
        auto ex = std::make_unique<MockExecutor>(1, 4, std::chrono::milliseconds(3));
        execs.push_back(ex.get());
        specs.push_back(ReplicaInstanceSpec<MockContract>{
            .replica_id        = r,
            .domain_id         = 0,
            .failure_domain_id = 0,
            .coupled_ep        = true,
            .pp_size           = 1,
            .executor          = std::move(ex),
            .prepared_session  = MockPreparedSession{4}});
    }
    InferenceInstance<MockContract> inst(std::make_shared<MockDefinition>(), MockFrontend{},
                                         std::move(specs), StartupMemorySummary{});
    auto opts = make_options(4, 16);
    ClusterEngineCore<InferenceInstance<MockContract>> cluster(inst, opts,
                                                               ContextMachineCostModel{});
    CancellationView no_cancel;

    {
        MockPrompt prompt{{1, 2, 3}};
        PromptSummary sum{.prompt_tokens = 3};
        auto sub       = cluster.submit(std::move(prompt), sum, 0.0, make_req_options(3),
                                        OutputConsumerMode::Aggregate, {});
        const auto res = sub.wait(nullptr, no_cancel);
        require(res.finish_reason == FinishReason::OutputLimit &&
                    res.generated_token_ids.size() == 3,
                "coupled EP2 asymmetric request failed");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    const auto s0_after_one = execs[0]->total_compute_submits();
    const auto s1_after_one = execs[1]->total_compute_submits();
    const auto z_after_one  = execs[0]->zero_source_submits() + execs[1]->zero_source_submits();
    require(s0_after_one == s1_after_one && s0_after_one > 0,
            "coupled EP2 collective step counts diverged on asymmetric load!");
    require(z_after_one == s0_after_one,
            "idle EP peer did not issue matching auto_retire ZeroSource steps!");

    const auto before_burst = cluster.snapshot();
    std::vector<decltype(cluster)::Submission> subs;
    for (int i = 0; i < 4; ++i) {
        MockPrompt prompt{{7, 8, 9, 10}};
        PromptSummary sum{.prompt_tokens = 4};
        subs.push_back(cluster.submit(std::move(prompt), sum, 0.0, make_req_options(4),
                                      OutputConsumerMode::Aggregate, {}));
    }
    for (auto& s : subs) {
        const auto res = s.wait(nullptr, no_cancel);
        require(res.finish_reason == FinishReason::OutputLimit &&
                    res.generated_token_ids.size() == 4,
                "coupled EP2 concurrent request failed");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(execs[0]->total_compute_submits() == execs[1]->total_compute_submits(),
            "coupled EP2 collective step counts diverged after concurrent load!");
    const auto after_burst = cluster.snapshot();
    const auto decode_idx  = static_cast<std::size_t>(ExecutionKind::Decode);
    const auto wall_delta =
        after_burst.executions[decode_idx].active_wall_ns -
        before_burst.executions[decode_idx].active_wall_ns;
    const auto exposure_delta =
        after_burst.executions[decode_idx].exposure.total.total_ns -
        before_burst.executions[decode_idx].exposure.total.total_ns;
    require(after_burst.runtime.requests.completed == 5 &&
                after_burst.runtime.generated_tokens == 19,
            "ClusterEngineCore::snapshot request/token totals mismatch");
    require(after_burst.runtime.host_work.engine_boundary_ns > 0,
            "ClusterEngineCore::snapshot dropped host_work timings");
    require(wall_delta > 0 && exposure_delta > 0 && wall_delta < exposure_delta,
            "ClusterEngineCore::snapshot parallel DP active_wall_ns did not deduplicate overlap");
    std::cout << "[PASS] coupled_ep2: collective_steps=" << execs[0]->total_compute_submits()
              << " (exact parity on both replicas), auto_retire_zero_sources="
              << (execs[0]->zero_source_submits() + execs[1]->zero_source_submits())
              << " decode_wall_ms=" << (wall_delta * 1e-6)
              << " decode_exposure_ms=" << (exposure_delta * 1e-6) << "\n";
}

void test_dp2_real_prefix_affinity_and_eviction() {
    constexpr std::uint32_t kPrefixDomain = 7;
    std::vector<ReplicaInstanceSpec<MockContract>> specs;
    std::vector<MockExecutor*> execs;
    std::vector<std::shared_ptr<std::atomic<bool>>> evict_flags;
    StartupMemorySummary memory;
    for (std::uint32_t r = 0; r < 2; ++r) {
        auto ex = std::make_unique<MockExecutor>(1, 4, std::chrono::milliseconds(3));
        execs.push_back(ex.get());
        auto evict = std::make_shared<std::atomic<bool>>(false);
        evict_flags.push_back(evict);
        specs.push_back(ReplicaInstanceSpec<MockContract>{
            .replica_id        = r,
            .domain_id         = r,
            .failure_domain_id = r,
            .coupled_ep        = false,
            .pp_size           = 1,
            .executor          = std::move(ex),
            .prepared_session =
                MockPreparedSession{4, /*enable_prefix_cache=*/true, kPrefixDomain, evict}});
        ContextCapacityResolution cap;
        cap.device_bytes                 = 1ULL << 30;
        cap.block_bytes                  = 4096;
        cap.reference.device_bytes       = 1ULL << 20;
        cap.reference.request_count      = 1;
        cap.reference.tokens_per_request = 1024;
        memory.context_capacities.push_back(cap);
    }

    InferenceInstance<MockContract> inst(std::make_shared<MockDefinition>(), MockFrontend{},
                                         std::move(specs), std::move(memory));
    auto opts                  = make_options(4, 16);
    opts.context_cache.enabled = true;
    ClusterEngineCore<InferenceInstance<MockContract>> cluster(inst, opts,
                                                               ContextMachineCostModel{});
    CancellationView no_cancel;

    std::vector<TokenId> shared_prompt;
    shared_prompt.reserve(129);
    for (std::uint32_t i = 0; i < 129; ++i) shared_prompt.push_back(static_cast<TokenId>(100 + i));

    auto req_opts                        = make_req_options(1);
    req_opts.execution.allow_prefix_reuse = true;

    // 1. Seed prefix cache with Request 1 (lands on one replica, publishes frontier=128 checkpoint).
    {
        auto sub = cluster.submit(MockPrompt{shared_prompt}, PromptSummary{.prompt_tokens = 129},
                                  0.0, req_opts, OutputConsumerMode::Aggregate, {});
        const auto res = sub.wait(nullptr, no_cancel);
        require(res.finish_reason == FinishReason::OutputLimit, "seed request failed");
        require(res.stats.reused_prompt_tokens == 0, "seed request should start cold");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    const std::size_t warm_replica =
        execs[0]->total_compute_submits() > execs[1]->total_compute_submits() ? 0 : 1;
    const std::size_t cold_replica = 1 - warm_replica;
    const auto warm_before         = execs[warm_replica]->total_compute_submits();
    const auto cold_before         = execs[cold_replica]->total_compute_submits();

    // 2. Subsequent requests with matching prefix must route deterministically to warm_replica
    //    (even while cold_replica is completely idle) and hit the cached prefix!
    for (int i = 0; i < 3; ++i) {
        auto prompt_variant   = shared_prompt;
        prompt_variant.back() = static_cast<TokenId>(500 + i);
        auto sub = cluster.submit(MockPrompt{std::move(prompt_variant)},
                                  PromptSummary{.prompt_tokens = 129}, 0.0, req_opts,
                                  OutputConsumerMode::Aggregate, {});
        const auto res = sub.wait(nullptr, no_cancel);
        require(res.finish_reason == FinishReason::OutputLimit, "warm prefix request failed");
        require(res.stats.reused_prompt_tokens == 128 &&
                    res.stats.prefix_reuse_path == PrefixReusePath::Checkpoint,
                "warm prefix request did not route to and reuse the cached prefix!");
    }
    require(execs[warm_replica]->total_compute_submits() > warm_before &&
                execs[cold_replica]->total_compute_submits() == cold_before,
            "prefix-affinity requests leaked onto the cold replica!");

    // 3. Evict warm_replica's checkpoints and trigger telemetry export via a 1-token probe.
    //    The empty ReplicaPrefixSummary must clear ClusterRouter's stale entry!
    evict_flags[warm_replica]->store(true, std::memory_order_release);
    {
        auto no_reuse_opts                        = make_req_options(1);
        no_reuse_opts.execution.allow_prefix_reuse = false;
        std::vector<decltype(cluster)::Submission> probes;
        for (int i = 0; i < 2; ++i) {
            probes.push_back(cluster.submit(MockPrompt{{999}}, PromptSummary{.prompt_tokens = 1},
                                            0.0, no_reuse_opts, OutputConsumerMode::Aggregate, {}));
        }
        for (auto& p : probes) (void)p.wait(nullptr, no_cancel);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));

    // After eviction, submitting shared_prompt with allow_prefix_reuse=true must NOT reuse
    // stale entries and bursting 2 concurrent requests must balance across both replicas.
    const auto cold_before_burst = execs[cold_replica]->total_compute_submits();
    {
        std::vector<decltype(cluster)::Submission> burst;
        for (int i = 0; i < 2; ++i) {
            burst.push_back(cluster.submit(MockPrompt{shared_prompt},
                                           PromptSummary{.prompt_tokens = 129}, 0.0, req_opts,
                                           OutputConsumerMode::Aggregate, {}));
        }
        for (auto& b : burst) {
            const auto res = b.wait(nullptr, no_cancel);
            require(res.stats.reused_prompt_tokens == 0,
                    "evicted prefix should not report reuse after catalog clear");
        }
    }
    require(execs[cold_replica]->total_compute_submits() > cold_before_burst,
            "router failed to balance onto cold_replica after warm_replica prefix eviction");
    std::cout << "[PASS] dp2_real_prefix_affinity_and_eviction: warm_replica=" << warm_replica
              << " verified 3/3 affinity hits (128 tok reused) + empty-summary eviction clear\n";
}

void test_dp2_central_queue_deadline_expiry() {
    std::vector<ReplicaInstanceSpec<MockContract>> specs;
    for (std::uint32_t r = 0; r < 2; ++r) {
        specs.push_back(ReplicaInstanceSpec<MockContract>{
            .replica_id        = r,
            .domain_id         = r,
            .failure_domain_id = r,
            .coupled_ep        = false,
            .pp_size           = 1,
            .executor          = std::make_unique<MockExecutor>(1, 1, std::chrono::milliseconds(40)),
            .prepared_session  = MockPreparedSession{1}});
    }
    InferenceInstance<MockContract> inst(std::make_shared<MockDefinition>(), MockFrontend{},
                                         std::move(specs), StartupMemorySummary{});
    auto opts = make_options(1, 4);
    ClusterEngineCore<InferenceInstance<MockContract>> cluster(inst, opts,
                                                               ContextMachineCostModel{});
    CancellationView no_cancel;

    // Occupy both DP replicas for ~240ms (1 prefill + 5 decode steps * 40ms each).
    std::vector<decltype(cluster)::Submission> busy;
    for (int i = 0; i < 2; ++i) {
        busy.push_back(cluster.submit(MockPrompt{{1, 2, 3, 4}}, PromptSummary{.prompt_tokens = 4},
                                      0.0, make_req_options(5), OutputConsumerMode::Aggregate, {}));
    }

    // Submit a 3rd request into the central pending queue with a 35ms deadline. It must expire
    // promptly via ExecutionDomain's external deadline hook without needing measure().
    const auto t0 = Clock::now();
    auto queued = cluster.submit(MockPrompt{{9, 8, 7, 6}}, PromptSummary{.prompt_tokens = 4}, 0.0,
                                 make_req_options(1), OutputConsumerMode::Aggregate, {},
                                 t0 + std::chrono::milliseconds(35));
    bool timed_out = false;
    try {
        (void)queued.wait(nullptr, no_cancel);
    } catch (const RequestError& err) {
        timed_out = (err.kind() == RequestErrorKind::QueueTimeout);
    }
    const auto elapsed_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    require(timed_out, "centrally queued request did not fail with QueueTimeout");
    require(elapsed_ms < 180.0,
            "centrally queued request waited for slot release instead of expiring at deadline");

    for (auto& s : busy) {
        const auto res = s.wait(nullptr, no_cancel);
        require(res.finish_reason == FinishReason::OutputLimit &&
                    res.generated_token_ids.size() == 5,
                "active DP2 request failed after queued request timed out");
    }
    std::cout << "[PASS] dp2_central_queue_deadline_expiry: expired_ms=" << elapsed_ms << "\n";
}

} // namespace

int main() {
    try {
        test_multiflight_pp4_engine_core();
        test_decoupled_dp2_cluster_engine();
        test_coupled_ep2_cluster_engine();
        test_dp2_real_prefix_affinity_and_eviction();
        test_dp2_central_queue_deadline_expiry();
        std::cout << "ALL CLUSTER ENGINE TESTS PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED: " << e.what() << "\n";
        return 1;
    }
}
