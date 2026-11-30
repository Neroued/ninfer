#pragma once

#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace ninfer::distributed::detail {

inline constexpr std::uint32_t kShmRingMagic    = 0x4E53484DU; // "NSHM"
inline constexpr std::uint32_t kShmSlabMagic    = 0x4E534C42U; // "NSLB"
inline constexpr std::uint32_t kShmVersion      = 1U;
inline constexpr std::uint32_t kWrapSentinel       = 0xFFFFFFFFU;
inline constexpr std::uint8_t kFlagBroadcastRef    = 0x01U;
inline constexpr std::uint8_t kFlagBroadcastDirect = 0x02U;

[[noreturn]] inline void throw_shm_sys(const char* op) {
    throw std::system_error(errno, std::generic_category(), op);
}

[[nodiscard]] inline std::size_t round_up_pow2(std::size_t n) noexcept {
    if (n < 4096U) return 4096U;
    std::size_t p = 4096U;
    while (p < n && p < (std::size_t(1) << 30)) p <<= 1;
    return p;
}

[[nodiscard]] constexpr std::size_t align16(std::size_t n) noexcept {
    return (n + 15U) & ~std::size_t(15U);
}

[[nodiscard]] constexpr std::size_t align64(std::size_t n) noexcept {
    return (n + 63U) & ~std::size_t(63U);
}

struct alignas(64) ShmRingHeader {
    std::uint32_t magic    = kShmRingMagic;
    std::uint32_t version  = kShmVersion;
    std::uint64_t capacity = 0;
    std::atomic<std::int32_t> coord_pid{0};
    std::atomic<std::int32_t> worker_pid{0};
    std::atomic<std::uint32_t> closed_flags{0}; // bit 0 = coord closed, bit 1 = worker closed

    alignas(64) std::atomic<std::uint64_t> c2w_write{0};
    alignas(64) std::atomic<std::uint64_t> c2w_read{0};
    alignas(64) std::atomic<std::uint32_t> worker_sleeping{0};

    alignas(64) std::atomic<std::uint64_t> w2c_write{0};
    alignas(64) std::atomic<std::uint64_t> w2c_read{0};
    alignas(64) std::atomic<std::uint32_t> coord_sleeping{0};

    // Process-shared robust mutex held by the worker's main thread while attached.
    // On SIGKILL, Linux kernel mm_release() -> exit_robust_list() wakes waiters with EOWNERDEAD
    // immediately (<0.1ms) BEFORE mmput()/GPU driver VRAM unmap and exit_files().
    alignas(64) pthread_mutex_t worker_liveness_mutex{};
    std::atomic<std::uint32_t> robust_liveness_ready{0};
};
static_assert(alignof(ShmRingHeader) == 64);

struct alignas(16) RingRecordHeader {
    std::uint32_t payload_len = 0;
    std::uint8_t kind         = 0;
    std::uint8_t flags        = 0;
    std::uint16_t reserved    = 0;
    std::uint64_t epoch       = 0;
};
static_assert(sizeof(RingRecordHeader) == 16);

struct BroadcastRefPayload {
    std::uint64_t step_seq   = 0;
    std::uint32_t slab_slot  = 0;
    std::uint32_t shared_len = 0;
};
static_assert(sizeof(BroadcastRefPayload) == 16);

struct alignas(64) BroadcastSlabHeader {
    std::uint32_t magic               = kShmSlabMagic;
    std::uint32_t version             = kShmVersion;
    std::uint32_t slot_count          = 0;
    std::uint32_t max_broadcast_bytes = 0;
    std::uint64_t slot_stride         = 0;
};

struct alignas(64) BroadcastSlotHeader {
    std::atomic<std::uint64_t> seq{0};
    std::uint32_t len      = 0;
    std::uint32_t reserved = 0;
};

[[nodiscard]] constexpr std::size_t total_ring_shm_bytes(std::size_t ring_cap) noexcept {
    return align64(sizeof(ShmRingHeader)) + 2U * ring_cap;
}

[[nodiscard]] constexpr std::size_t total_slab_shm_bytes(std::uint32_t slots,
                                                         std::uint32_t max_bytes) noexcept {
    const std::size_t stride = align64(sizeof(BroadcastSlotHeader) + max_bytes);
    return align64(sizeof(BroadcastSlabHeader)) + std::size_t(slots) * stride;
}

[[nodiscard]] inline int create_memfd(const char* name, std::size_t bytes) {
    const int fd = ::memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) throw_shm_sys("memfd_create");
    if (::ftruncate(fd, static_cast<off_t>(bytes)) < 0) {
        const int err = errno;
        ::close(fd);
        throw std::system_error(err, std::generic_category(), "ftruncate memfd");
    }
    return fd;
}

[[nodiscard]] inline std::string normalize_shm_name(std::string_view name) {
    if (name.empty()) throw std::invalid_argument("SHM name must not be empty");
    if (name.front() == '/') return std::string(name);
    return "/" + std::string(name);
}

[[nodiscard]] inline bool fd_is_hup(int fd) noexcept {
    if (fd < 0) return false;
    pollfd pfd{};
    pfd.fd       = fd;
    pfd.events   = POLLHUP | POLLERR | POLLRDHUP;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    return (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP | POLLNVAL)) != 0;
}

} // namespace ninfer::distributed::detail
