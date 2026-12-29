#pragma once

#include "ninfer/core/log.h"
#include "ninfer/obs/types.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace ninfer::obs {

// All mutations (including clear) belong to the engine thread. Readers retry
// under a sequence counter. Payloads are atomic even during a failed read.
class StepMetricsTable {
public:
    explicit StepMetricsTable(std::uint32_t max_batch_capacity = 256);
    ~StepMetricsTable();
    StepMetricsTable(const StepMetricsTable&)            = delete;
    StepMetricsTable& operator=(const StepMetricsTable&) = delete;

    void record_commit(const StepCommitRecord& record) noexcept;
    void notify_preemption() noexcept;
    void notify_idle() noexcept;
    void clear_timing_window() noexcept;
    [[nodiscard]] StepMetricsSnapshot snapshot() const;

private:
    struct Storage;
    std::unique_ptr<Storage> storage_;
};

// Sample and read on one thread or under the service's window mutex.
class RollingWindow {
public:
    explicit RollingWindow(std::size_t capacity = 64);
    void record(const WindowSample& sample) noexcept;
    [[nodiscard]] WindowRates rates(std::uint32_t horizon_seconds = 10) const noexcept;

    [[nodiscard]] std::size_t size() const noexcept { return count_; }
private:
    std::vector<WindowSample> ring_;
    std::size_t head_  = 0;
    std::size_t count_ = 0;
};

inline constexpr std::array kTtftBoundsSec{0.005, 0.01, 0.025, 0.05, 0.1,  0.25, 0.5,
                                           1.0,   2.5,  5.0,   10.0, 30.0, 60.0};
inline constexpr std::array kTpotBoundsSec{0.0005, 0.001, 0.002, 0.004, 0.006, 0.01,
                                           0.015,  0.025, 0.05,  0.1,   0.25,  0.5};
inline constexpr std::array kE2eBoundsSec{0.02, 0.05, 0.1,  0.25, 0.5,   1.0,   2.5,
                                          5.0,  10.0, 30.0, 60.0, 120.0, 300.0, 600.0};
inline constexpr std::array kQueueBoundsSec{0.001, 0.005, 0.01, 0.05, 0.1,  0.5,
                                            1.0,   5.0,   15.0, 60.0, 120.0};
inline constexpr std::array kPdTransferBoundsSec{0.0005, 0.002, 0.005, 0.01, 0.025, 0.05,
                                                 0.1,    0.25,  0.5,   1.0,  5.0,   15.0};

struct HistogramSnapshot {
    std::vector<double> bounds_sec;
    std::vector<std::uint64_t> bucket_counts; // cumulative, includes a final +Inf
    std::uint64_t count = 0;
    double sum_seconds  = 0.0;
};

// Only the selected bin changes on observe. Accumulating at read time keeps
// bucket counts monotone and +Inf equal to count even during a concurrent scrape.
template <std::size_t N, const std::array<double, N>* Defaults = nullptr>
class AtomicLatencyHistogram {
public:
    AtomicLatencyHistogram()
        requires(Defaults != nullptr)
        : bounds_(*Defaults) {}

    explicit AtomicLatencyHistogram(std::array<double, N> bounds) : bounds_(bounds) {}

    void observe(double seconds) noexcept {
        if (!std::isfinite(seconds) || seconds < 0.0) return;
        const auto it = std::lower_bound(bounds_.begin(), bounds_.end(), seconds);
        bins_[static_cast<std::size_t>(it - bounds_.begin())].fetch_add(1,
                                                                        std::memory_order_relaxed);
        sum_.fetch_add(seconds, std::memory_order_relaxed);
    }

    void observe_ns(std::uint64_t ns) noexcept { observe(static_cast<double>(ns) / 1.e9); }

    [[nodiscard]] HistogramSnapshot snapshot() const {
        HistogramSnapshot out;
        out.bounds_sec.assign(bounds_.begin(), bounds_.end());
        out.bucket_counts.reserve(N + 1);
        for (const auto& bin : bins_) {
            out.count += bin.load(std::memory_order_relaxed);
            out.bucket_counts.push_back(out.count);
        }
        out.sum_seconds = sum_.load(std::memory_order_relaxed);
        return out;
    }
private:
    static_assert(std::atomic<double>::is_always_lock_free &&
                  std::atomic<std::uint64_t>::is_always_lock_free);
    const std::array<double, N> bounds_;
    std::array<std::atomic<std::uint64_t>, N + 1> bins_{};
    std::atomic<double> sum_{0.0};
};

using TtftHistogram  = AtomicLatencyHistogram<kTtftBoundsSec.size(), &kTtftBoundsSec>;
using TpotHistogram  = AtomicLatencyHistogram<kTpotBoundsSec.size(), &kTpotBoundsSec>;
using E2eHistogram   = AtomicLatencyHistogram<kE2eBoundsSec.size(), &kE2eBoundsSec>;
using QueueHistogram = AtomicLatencyHistogram<kQueueBoundsSec.size(), &kQueueBoundsSec>;
using PdTransferHistogram =
    AtomicLatencyHistogram<kPdTransferBoundsSec.size(), &kPdTransferBoundsSec>;

class RequestLedger {
public:
    // Set max_active to the admission limit. Zero leaves the bound to the caller's admission queue.
    explicit RequestLedger(std::size_t history_capacity = 512, std::size_t max_active = 0);
    bool upsert_active(RequestRecord record);
    bool update_active(std::uint64_t request_id, const std::function<void(RequestRecord&)>& update);
    void complete_request(RequestRecord record);
    bool complete_request(std::uint64_t request_id,
                          const std::function<void(RequestRecord&)>& finish);

    // Newest first. Limit applies independently to active and recent records.
    [[nodiscard]] RequestLedgerQueryResult query(std::string_view state_filter   = "all",
                                                 std::size_t limit               = 512,
                                                 std::string_view ingress_filter = {}) const;
private:
    void append_finished(RequestRecord record);
    mutable std::mutex mutex_;
    const std::size_t max_active_;
    std::unordered_map<std::uint64_t, RequestRecord> active_;
    std::vector<RequestRecord> recent_;
    std::size_t head_ = 0, count_ = 0;
};

struct RecentEvents {
    std::vector<ObsEvent> events;
    std::uint64_t latest_seq = 0;
};

class EventHub {
    struct Journal;
public:
    static constexpr std::size_t kCapacity       = 512;
    static constexpr std::size_t kMaxSubscribers = 8;
    static constexpr std::size_t kQueueFrames    = 64;
    static constexpr std::size_t kQueueBytes     = 64 * 1024;

    EventHub();

    // Each HTTP writer owns a read cursor. All queues share immutable SSE
    // frames. A cursor more than 64 frames or 64 KiB behind is disconnected.
    class Subscription {
    public:
        [[nodiscard]] bool closed() const noexcept;

        void close() noexcept { closed_.store(true, std::memory_order_release); }

        bool try_pop(std::string& frame);
    private:
        friend class EventHub;
        std::weak_ptr<const Journal> journal_;
        std::atomic<std::uint64_t> consumed_{0};
        mutable std::atomic<bool> closed_{false};
    };

    // With a resume ID and no explicit limit, replay up to one queue of newer events.
    [[nodiscard]] std::shared_ptr<Subscription> subscribe(std::uint64_t last_event_id = 0,
                                                          std::size_t replay_limit    = 0);
    [[nodiscard]] RecentEvents recent_snapshot(std::size_t limit, std::uint64_t since = 0) const;

    [[nodiscard]] std::vector<ObsEvent> recent(std::size_t limit       = 64,
                                               std::uint64_t since_seq = 0) const {
        return recent_snapshot(limit, since_seq).events;
    }

    [[nodiscard]] std::uint64_t latest_seq() const noexcept;

    std::uint64_t publish(ObsEvent event);
    std::uint64_t publish_and_log(log::Level level, std::string_view component,
                                  std::string_view event, std::string_view pretty_msg,
                                  std::span<const log::Field> fields = {},
                                  const log::Context& ctx            = {});
private:
    std::shared_ptr<Journal> journal_;
    // Only attaching a new subscriber needs this lock. Publishers and
    // existing subscribers never consult the registry.
    std::mutex subscribe_mutex_;
    std::array<std::weak_ptr<Subscription>, kMaxSubscribers> subscribers_{};
};

} // namespace ninfer::obs
