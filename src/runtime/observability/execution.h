#pragma once

#include "ninfer/observability/execution.h"
#include "runtime/observability/snapshot.h"

#include <array>
#include <memory>
#include <mutex>
#include <utility>

namespace ninfer::runtime {

struct ContextTransferObservation;

enum class CoordinatorCall : std::uint8_t { Session, Poll, Flush, Yield };

// Coordinator-local timestamps. The existing execution protocol defines these boundaries;
// observing them neither advances a frame nor changes its publication policy.
class ExecutionClock {
public:
    void start(ExecutionWork work, std::uint64_t now) noexcept;
    void result(std::uint64_t now) noexcept;
    void resolve(std::uint64_t now) noexcept;
    [[nodiscard]] ExecutionSample finish(std::uint64_t now) const noexcept;

    [[nodiscard]] ExecutionProgress progress(std::uint64_t id,
                                             ExecutionStage stage) const noexcept {
        return {id, started_, work_, stage};
    }
private:
    ExecutionWork work_;
    std::uint64_t started_ = 0;
    std::optional<std::uint64_t> result_, resolved_;
};

void accumulate(ExecutionStatistics&, const ExecutionSample&) noexcept;
void merge_gpu_intervals(GpuExecutionObservation&, const GpuExecutionObservation&) noexcept;
void accumulate_gpu(GpuIntervalCounters&, const GpuExecutionObservation&) noexcept;
void merge_host_observations(RankHostStatistics&, const RankHostStatistics&) noexcept;
void accumulate_context_transfer(GenerationTransferTiming&,
                                 const ContextTransferObservation&) noexcept;

template <class Call>
decltype(auto) observe_host_call(std::uint64_t& counter, Call&& call) {
    struct Charge {
        std::uint64_t& total;
        std::uint64_t start = observation_time_ns();

        ~Charge() { total += observation_time_ns() - start; }
    } charge{counter};

    return std::forward<Call>(call)();
}

// Tracks monotonic union-of-intervals active wall time per ExecutionKind across concurrent
// replicas (DP) and overlapped pipeline flights (PP).
class ExecutionWallTracker {
public:
    void begin(ExecutionKind kind, std::uint64_t now_ns) noexcept {
        std::lock_guard lock(mutex_);
        auto& state = kinds_[static_cast<std::size_t>(kind)];
        if (state.active++ == 0) state.active_since_ns = now_ns;
    }

    void end(ExecutionKind kind, std::uint64_t now_ns) noexcept {
        std::lock_guard lock(mutex_);
        auto& state = kinds_[static_cast<std::size_t>(kind)];
        if (state.active == 0) return;
        if (--state.active == 0 && now_ns > state.active_since_ns) {
            state.accumulated_ns += now_ns - state.active_since_ns;
        }
    }

    [[nodiscard]] std::uint64_t elapsed_ns(ExecutionKind kind, std::uint64_t now_ns) const noexcept {
        std::lock_guard lock(mutex_);
        const auto& state = kinds_[static_cast<std::size_t>(kind)];
        std::uint64_t ns  = state.accumulated_ns;
        if (state.active > 0 && now_ns > state.active_since_ns) ns += now_ns - state.active_since_ns;
        return ns;
    }

    void reset() noexcept {
        std::lock_guard lock(mutex_);
        const auto now = observation_time_ns();
        for (auto& state : kinds_) {
            state.accumulated_ns  = 0;
            state.active_since_ns = state.active > 0 ? now : 0;
        }
    }

private:
    struct KindState {
        std::uint32_t active          = 0;
        std::uint64_t active_since_ns = 0;
        std::uint64_t accumulated_ns  = 0;
    };

    mutable std::mutex mutex_;
    std::array<KindState, static_cast<std::size_t>(ExecutionKind::Count)> kinds_{};
};

class ExecutionWallGuard {
public:
    ExecutionWallGuard() noexcept = default;

    ExecutionWallGuard(std::shared_ptr<ExecutionWallTracker> tracker, ExecutionKind kind) noexcept
        : tracker_(std::move(tracker)), kind_(kind) {
        if (tracker_) tracker_->begin(kind_, observation_time_ns());
    }

    ~ExecutionWallGuard() noexcept { reset(); }

    ExecutionWallGuard(ExecutionWallGuard&& other) noexcept
        : tracker_(std::move(other.tracker_)), kind_(other.kind_) {}

    ExecutionWallGuard& operator=(ExecutionWallGuard&& other) noexcept {
        if (this != &other) {
            reset();
            tracker_ = std::move(other.tracker_);
            kind_    = other.kind_;
        }
        return *this;
    }

    ExecutionWallGuard(const ExecutionWallGuard&)            = delete;
    ExecutionWallGuard& operator=(const ExecutionWallGuard&) = delete;

    void reset() noexcept {
        if (tracker_) {
            tracker_->end(kind_, observation_time_ns());
            tracker_.reset();
        }
    }

private:
    std::shared_ptr<ExecutionWallTracker> tracker_;
    ExecutionKind kind_ = ExecutionKind::Prefill;
};

} // namespace ninfer::runtime
