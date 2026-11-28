#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

namespace ninfer::runtime {

// Unified level-triggered Linux epoll reactor for ExecutionDomain and event-driven loops.
// Multiplexes thread-safe internal wakeups (submit/cancel/stop/measure via eventfd),
// arbitrary external readiness fds (ReplicaGroup::poll_fd, supervisor exit_poll_fd),
// and exact nearest deadline timeouts with zero split-sleep blind spots and ~0% idle CPU.
class EventReactor {
public:
    struct WaitResult {
        bool woken_internal = false;
        std::vector<std::uint64_t> ready_tags;
    };

    EventReactor();
    ~EventReactor();
    EventReactor(const EventReactor&)            = delete;
    EventReactor& operator=(const EventReactor&) = delete;

    void add_fd(int fd, std::uint64_t tag);
    void remove_fd(int fd) noexcept;

    // Thread-safe wakeup from any thread; coalesces concurrent wakes to avoid syscall storms.
    void wake() noexcept;

    // Drains pending internal wakeups. Call before scanning external/shared queues so any
    // concurrent wake() arriving afterward re-arms the eventfd cleanly (zero lost wakeups).
    bool consume_wake() noexcept;

    [[nodiscard]] WaitResult
    wait(std::optional<std::chrono::steady_clock::time_point> deadline = std::nullopt);

    [[nodiscard]] int wake_fd() const noexcept { return wake_fd_; }

private:
    static constexpr std::uint64_t kInternalWakeTag = UINT64_MAX;

    int epoll_fd_ = -1;
    int wake_fd_  = -1;
    std::atomic<bool> wake_pending_{false};
    std::map<int, std::uint64_t> watched_;
};

} // namespace ninfer::runtime
