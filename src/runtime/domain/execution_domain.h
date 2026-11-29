#pragma once

#include "runtime/domain/reactor.h"
#include "runtime/domain/step_planner.h"
#include "runtime/router/cluster_router.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::runtime::domain {

// Single-Reactor-Thread ExecutionDomain (R2, R4.2):
//  - Decoupled DP: 1 Replica = 1 ExecutionDomain = 1 Reactor thread (zero overhead, isolated failure).
//  - Coupled EP:   M Replicas sharing an EP group = 1 ExecutionDomain = 1 Reactor thread multiplexing
//                  `wake_eventfd` + all M `ReplicaGroup::poll_fd()` via a single Linux `epoll`!
//  - Eliminates cross-replica mutex ping-pong, dual-sleep tearing (cv 100ms vs transport 1ms),
//    and `Executor::flush(PeerService)` layering violations.
//
// `ReplicaOwner` concept required by `ExecutionDomain<ReplicaOwner>`:
//   - `std::uint32_t replica_id() const noexcept`
//   - `int poll_fd() const noexcept` (< 0 if local/in-process without fd)
//   - `bool poll_and_process()` (returns true if any progress occurred)
//   - `bool failed() const noexcept` and `std::string failure_reason() const`
//   - `ReplicaStepOffer collect_step_offer() const`
//   - `void materialize_and_submit(const ReplicaStepDecision&)`
//   - `void on_dispatch(DispatchCommand&&)`
//   - `void on_cancel(std::uint64_t request_id)`
//   - `void on_measurement(std::uint64_t id, std::function<void()> on_done)` (or sync `drain_and_measure`)
//   - `void on_domain_failed(std::string_view reason)`
//   - `std::optional<std::chrono::steady_clock::time_point> next_deadline() const`
template <class ReplicaOwner, class DispatchPayload>
class ExecutionDomain {
public:
    using Clock = std::chrono::steady_clock;

    struct Config {
        std::uint32_t domain_id         = 0;
        std::uint32_t failure_domain_id = 0;
        DomainPlannerConfig planner;
        std::chrono::milliseconds fallback_poll_interval{50};
        std::function<void(const FailureDomainIsolationResult&)> on_isolated;
        std::function<void(DispatchPayload&)> on_drop_dispatch;
        std::function<void(std::span<std::unique_ptr<ReplicaOwner>>)> on_stop;
        std::function<std::optional<Clock::time_point>()> next_external_deadline;
        std::function<void()> on_external_tick;
    };

    ExecutionDomain(Config config, std::vector<std::unique_ptr<ReplicaOwner>> replicas,
                    ClusterRouter* router = nullptr)
        : config_(config), planner_(config.planner), router_(router),
          replicas_(std::move(replicas)) {
        if (replicas_.size() != config_.planner.replica_count)
            throw std::invalid_argument("ExecutionDomain replica count differs from planner");
        for (std::size_t i = 0; i < replicas_.size(); ++i) {
            if (!replicas_[i])
                throw std::invalid_argument("ExecutionDomain replica cannot be null");
            const int fd = replicas_[i]->poll_fd();
            if (fd >= 0) {
                reactor_.add_fd(fd, static_cast<std::uint64_t>(i) + 1);
                watched_fds_.push_back(fd);
            }
        }
        worker_ = std::thread([this] { run_loop(); });
    }

    ~ExecutionDomain() noexcept { stop_and_join(); }

    void stop_and_join() noexcept {
        request_stop();
        if (worker_.joinable()) worker_.join();
        for (int fd : watched_fds_) reactor_.remove_fd(fd);
        watched_fds_.clear();
    }

    ExecutionDomain(const ExecutionDomain&)            = delete;
    ExecutionDomain& operator=(const ExecutionDomain&) = delete;

    [[nodiscard]] std::uint32_t domain_id() const noexcept { return config_.domain_id; }
    [[nodiscard]] std::uint32_t failure_domain_id() const noexcept {
        return config_.failure_domain_id;
    }

    void dispatch(std::uint32_t target_replica_id, DispatchPayload payload) {
        enqueue(DispatchCmd{target_replica_id, std::move(payload)});
    }

    void cancel(std::uint32_t target_replica_id, std::uint64_t request_id) {
        enqueue(CancelCmd{target_replica_id, request_id});
    }

    void wake() noexcept { reactor_.wake(); }

    void inject_failure(std::string reason) { enqueue(FailCmd{std::move(reason)}); }

    // Synchronously executes a barrier callback on the domain reactor thread (e.g., for
    // measurement snapshots or deterministic test inspection).
    void run_on_reactor(std::function<void(std::span<std::unique_ptr<ReplicaOwner>>,
                                           const DomainPlannerStats&)>
                            fn) {
        auto done = std::make_shared<std::promise<void>>();
        auto fut  = done->get_future();
        enqueue(BarrierCmd{std::move(fn), std::move(done)});
        fut.get();
    }

    void request_stop() noexcept {
        stopping_.store(true, std::memory_order_release);
        reactor_.wake();
    }

    [[nodiscard]] bool failed() const noexcept {
        return failed_.load(std::memory_order_acquire);
    }

    [[nodiscard]] DomainPlannerStats planner_stats() const {
        std::lock_guard lock(stats_mutex_);
        return published_stats_;
    }

private:
    struct DispatchCmd {
        std::uint32_t replica_id = 0;
        DispatchPayload payload;
    };

    struct CancelCmd {
        std::uint32_t replica_id = 0;
        std::uint64_t request_id = 0;
    };

    struct FailCmd {
        std::string reason;
    };

    struct BarrierCmd {
        std::function<void(std::span<std::unique_ptr<ReplicaOwner>>, const DomainPlannerStats&)> fn;
        std::shared_ptr<std::promise<void>> done;
    };

    using Command = std::variant<DispatchCmd, CancelCmd, FailCmd, BarrierCmd>;

    void reject_command(Command& cmd) noexcept {
        std::visit(
            [&](auto& c) {
                using T = std::decay_t<decltype(c)>;
                if constexpr (std::is_same_v<T, DispatchCmd>) {
                    if (config_.on_drop_dispatch) {
                        try {
                            config_.on_drop_dispatch(c.payload);
                        } catch (...) {}
                    }
                } else if constexpr (std::is_same_v<T, BarrierCmd>) {
                    try {
                        c.done->set_exception(std::make_exception_ptr(
                            std::runtime_error("execution domain is shutting down")));
                    } catch (...) {}
                }
            },
            cmd);
    }

    void enqueue(Command cmd) {
        {
            std::lock_guard lock(inbox_mutex_);
            if (inbox_closed_) {
                reject_command(cmd);
                return;
            }
            inbox_.push_back(std::move(cmd));
        }
        reactor_.wake();
    }

    ReplicaOwner* find_replica(std::uint32_t replica_id) noexcept {
        for (auto& r : replicas_)
            if (r->replica_id() == replica_id) return r.get();
        return nullptr;
    }

    void fail_domain(std::string reason) {
        if (failed_.exchange(true, std::memory_order_acq_rel)) return;
        for (int fd : watched_fds_) reactor_.remove_fd(fd);
        watched_fds_.clear();
        std::optional<FailureDomainIsolationResult> isolated;
        if (router_) isolated = router_->isolate_failure_domain(config_.failure_domain_id, reason);
        for (auto& r : replicas_) r->on_domain_failed(reason);
        if (isolated && config_.on_isolated) config_.on_isolated(*isolated);
    }

    bool drain_inbox() {
        std::deque<Command> local;
        {
            std::lock_guard lock(inbox_mutex_);
            if (inbox_.empty()) return false;
            local.swap(inbox_);
        }
        for (auto& cmd : local) {
            std::visit(
                [&](auto& c) {
                    using T = std::decay_t<decltype(c)>;
                    if constexpr (std::is_same_v<T, DispatchCmd>) {
                        if (!failed_.load(std::memory_order_acquire)) {
                            if (auto* rep = find_replica(c.replica_id))
                                rep->on_dispatch(std::move(c.payload));
                        }
                    } else if constexpr (std::is_same_v<T, CancelCmd>) {
                        if (auto* rep = find_replica(c.replica_id)) rep->on_cancel(c.request_id);
                    } else if constexpr (std::is_same_v<T, FailCmd>) {
                        fail_domain(std::move(c.reason));
                    } else if constexpr (std::is_same_v<T, BarrierCmd>) {
                        try {
                            c.fn(replicas_, planner_.stats());
                            c.done->set_value();
                        } catch (...) { c.done->set_exception(std::current_exception()); }
                    }
                },
                cmd);
        }
        return true;
    }

    void publish_stats() {
        std::lock_guard lock(stats_mutex_);
        published_stats_ = planner_.stats();
    }

    void run_loop() noexcept {
        std::vector<ReplicaStepOffer> offers(replicas_.size());
        try {
            while (!stopping_.load(std::memory_order_acquire)) {
                bool progressed = drain_inbox();
                if (config_.on_external_tick) config_.on_external_tick();

                if (!failed_.load(std::memory_order_acquire)) {
                    for (auto& r : replicas_) {
                        if (r->poll_and_process()) progressed = true;
                        if (r->failed()) {
                            fail_domain(r->failure_reason());
                            break;
                        }
                    }
                }

                if (!failed_.load(std::memory_order_acquire)) {
                    for (std::size_t i = 0; i < replicas_.size(); ++i)
                        offers[i] = replicas_[i]->collect_step_offer();
                    if (const auto plan = planner_.plan_step(offers)) {
                        for (std::size_t i = 0; i < replicas_.size(); ++i) {
                            replicas_[i]->materialize_and_submit(plan->decisions[i]);
                            if (replicas_[i]->failed()) {
                                fail_domain(replicas_[i]->failure_reason());
                                break;
                            }
                        }
                        publish_stats();
                        progressed = true;
                    }
                }

                if (progressed) continue;

                // Compute exact nearest deadline across all replicas; sleep cleanly in epoll.
                std::optional<Clock::time_point> nearest;
                for (const auto& r : replicas_) {
                    if (const auto dl = r->next_deadline()) {
                        if (!nearest || *dl < *nearest) nearest = *dl;
                    }
                }
                if (config_.next_external_deadline) {
                    if (const auto dl = config_.next_external_deadline()) {
                        if (!nearest || *dl < *nearest) nearest = *dl;
                    }
                }
                if (!failed_.load(std::memory_order_acquire) && watched_fds_.empty() && !nearest) {
                    // Local in-process replicas without poll_fd use bounded wakeable wait.
                    nearest = Clock::now() + config_.fallback_poll_interval;
                }
                (void)reactor_.wait(nearest);
            }
        } catch (const std::exception& e) {
            fail_domain(e.what());
        } catch (...) {
            fail_domain("unhandled exception in ExecutionDomain reactor");
        }
        // Atomically close inbox and fail any remaining pending barriers/dispatches on shutdown.
        std::deque<Command> remaining;
        {
            std::lock_guard lock(inbox_mutex_);
            inbox_closed_ = true;
            remaining.swap(inbox_);
        }
        for (auto& cmd : remaining) reject_command(cmd);
        if (!failed_.load(std::memory_order_acquire) && config_.on_stop) {
            try {
                config_.on_stop(replicas_);
            } catch (...) {}
        }
        publish_stats();
        if (router_ && failed_.load(std::memory_order_acquire))
            router_->finalize_domain_teardown(config_.failure_domain_id);
    }

    Config config_;
    DomainStepPlanner planner_;
    ClusterRouter* router_ = nullptr;
    EventReactor reactor_;
    std::vector<int> watched_fds_;
    std::vector<std::unique_ptr<ReplicaOwner>> replicas_;

    mutable std::mutex inbox_mutex_;
    std::deque<Command> inbox_;
    bool inbox_closed_ = false;

    mutable std::mutex stats_mutex_;
    DomainPlannerStats published_stats_;

    std::atomic<bool> stopping_{false};
    std::atomic<bool> failed_{false};
    std::thread worker_;
};

} // namespace ninfer::runtime::domain
