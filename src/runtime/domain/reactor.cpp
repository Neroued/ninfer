#include "runtime/domain/reactor.h"

#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <stdexcept>
#include <system_error>

namespace ninfer::runtime {
namespace {

[[noreturn]] void sys_error(const char* op) {
    throw std::system_error(errno, std::generic_category(), op);
}

} // namespace

EventReactor::EventReactor() {
    epoll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
    if (epoll_fd_ < 0) sys_error("epoll_create1");
    wake_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (wake_fd_ < 0) {
        const int err = errno;
        ::close(epoll_fd_);
        epoll_fd_ = -1;
        throw std::system_error(err, std::generic_category(), "eventfd");
    }
    epoll_event ev{};
    ev.events   = EPOLLIN;
    ev.data.u64 = kInternalWakeTag;
    if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, wake_fd_, &ev) < 0) {
        const int err = errno;
        ::close(wake_fd_);
        ::close(epoll_fd_);
        wake_fd_ = epoll_fd_ = -1;
        throw std::system_error(err, std::generic_category(), "epoll_ctl add wake_fd");
    }
}

EventReactor::~EventReactor() {
    if (wake_fd_ >= 0) ::close(wake_fd_);
    if (epoll_fd_ >= 0) ::close(epoll_fd_);
}

void EventReactor::add_fd(int fd, std::uint64_t tag) {
    if (fd < 0) throw std::invalid_argument("reactor cannot watch an invalid file descriptor");
    if (tag == kInternalWakeTag)
        throw std::invalid_argument("reactor tag collides with internal wake tag");
    if (watched_.contains(fd))
        throw std::invalid_argument("reactor file descriptor is already registered");
    epoll_event ev{};
    ev.events   = EPOLLIN;
    ev.data.u64 = tag;
    if (::epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, fd, &ev) < 0) sys_error("epoll_ctl add");
    watched_.emplace(fd, tag);
}

void EventReactor::remove_fd(int fd) noexcept {
    if (fd < 0 || !watched_.erase(fd)) return;
    (void)::epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, fd, nullptr);
}

void EventReactor::wake() noexcept {
    if (!wake_pending_.exchange(true, std::memory_order_acq_rel)) {
        const std::uint64_t one = 1;
        while (::write(wake_fd_, &one, sizeof(one)) < 0 && errno == EINTR) {}
    }
}

bool EventReactor::consume_wake() noexcept {
    std::uint64_t count = 0;
    bool drained        = false;
    for (;;) {
        const auto n = ::read(wake_fd_, &count, sizeof(count));
        if (n > 0) {
            drained = true;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    const bool was_pending = wake_pending_.exchange(false, std::memory_order_acq_rel);
    return drained || was_pending;
}

EventReactor::WaitResult
EventReactor::wait(std::optional<std::chrono::steady_clock::time_point> deadline) {
    int timeout_ms = -1;
    if (deadline) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= *deadline) {
            timeout_ms = 0;
        } else {
            const auto rem =
                std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - now).count();
            // Round up sub-millisecond remainders to 1ms so callers never spin tightly.
            const auto rounded = rem == 0 ? 1 : rem;
            timeout_ms         = static_cast<int>(std::min<std::int64_t>(rounded, INT_MAX));
        }
    }
    std::array<epoll_event, 32> events{};
    int count = 0;
    for (;;) {
        count = ::epoll_wait(epoll_fd_, events.data(), static_cast<int>(events.size()), timeout_ms);
        if (count >= 0) break;
        if (errno == EINTR) {
            if (!deadline) continue;
            const auto now = std::chrono::steady_clock::now();
            if (now >= *deadline) {
                count = 0;
                break;
            }
            const auto rem =
                std::chrono::duration_cast<std::chrono::milliseconds>(*deadline - now).count();
            timeout_ms = static_cast<int>(std::min<std::int64_t>(std::max<std::int64_t>(1, rem), INT_MAX));
            continue;
        }
        sys_error("epoll_wait");
    }
    WaitResult result;
    result.ready_tags.reserve(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
        if (events[i].data.u64 == kInternalWakeTag) {
            result.woken_internal = true;
            (void)consume_wake();
        } else {
            result.ready_tags.push_back(events[i].data.u64);
        }
    }
    return result;
}

} // namespace ninfer::runtime
