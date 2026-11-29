#pragma once

#include <sys/eventfd.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <system_error>

namespace ninfer::posix {

[[nodiscard]] inline int create_eventfd(const char* operation = "eventfd") {
    const int fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), operation);
    return fd;
}

inline void signal_eventfd(int fd) noexcept {
    const std::uint64_t one = 1;
    while (::write(fd, &one, sizeof(one)) < 0 && errno == EINTR) {}
}

inline bool drain_eventfd(int fd) noexcept {
    std::uint64_t value = 0;
    bool drained        = false;
    for (;;) {
        const auto n = ::read(fd, &value, sizeof(value));
        if (n > 0) {
            drained = true;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    return drained;
}

} // namespace ninfer::posix
