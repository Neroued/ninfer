#include "ninfer/engine/control_bus.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

namespace ninfer::engine {
namespace {

inline constexpr std::uint32_t kRingMagic    = 0x4E53484DU; // "NSHM"
inline constexpr std::uint32_t kSlabMagic    = 0x4E534C42U; // "NSLB"
inline constexpr std::uint32_t kWrapSentinel = 0xFFFFFFFFU;
inline constexpr std::uint32_t kClosedLeader = 1U << 0;
inline constexpr std::uint32_t kClosedWorker = 1U << 1;

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

[[noreturn]] void throw_sys(const char* op) {
    throw std::system_error(errno, std::generic_category(), op);
}

constexpr std::size_t align16(std::size_t n) noexcept { return (n + 15U) & ~std::size_t(15U); }

constexpr std::size_t align64(std::size_t n) noexcept { return (n + 63U) & ~std::size_t(63U); }

std::size_t round_up_pow2(std::size_t n) noexcept {
    std::size_t p = 4096U;
    while (p < n && p < (std::size_t(1) << 28)) p <<= 1;
    return p;
}

struct alignas(64) ShmRingHeader {
    std::uint32_t magic    = kRingMagic;
    std::uint64_t capacity = 0;
    std::atomic<std::uint32_t> closed_flags{0};

    alignas(64) std::atomic<std::uint64_t> c2w_write{0};
    alignas(64) std::atomic<std::uint64_t> c2w_read{0};
    alignas(64) std::atomic<std::uint64_t> c2w_last_slot_gen{0};
    alignas(64) std::atomic<std::uint32_t> worker_sleeping{0};

    alignas(64) std::atomic<std::uint64_t> w2c_write{0};
    alignas(64) std::atomic<std::uint64_t> w2c_read{0};
    alignas(64) std::atomic<std::uint32_t> leader_sleeping{0};
};

static_assert(alignof(ShmRingHeader) == 64);

struct alignas(16) BroadcastRecordHeader {
    std::uint32_t delta_len   = 0;
    std::uint32_t slab_slot   = 0;
    std::uint32_t shared_len  = 0;
    std::uint16_t chunk_index = 0;
    std::uint16_t chunk_count = 1;
    std::uint64_t step_seq    = 0;
};

static_assert(sizeof(BroadcastRecordHeader) == 32);

struct alignas(16) AckRecordHeader {
    std::uint32_t payload_len = 0;
    std::int32_t status       = 0;
    std::uint64_t step_seq    = 0;
};

static_assert(sizeof(AckRecordHeader) == 16);

struct alignas(64) BroadcastSlabHeader {
    std::uint32_t magic               = kSlabMagic;
    std::uint32_t slot_count          = 0;
    std::uint32_t max_broadcast_bytes = 0;
    std::uint64_t slot_stride         = 0;
};

struct alignas(64) BroadcastSlotHeader {
    std::atomic<std::uint64_t> seqlock{0};
    std::uint64_t slot_gen = 0;
    std::uint32_t len      = 0;
    std::uint32_t reserved = 0;
};

constexpr std::size_t total_ring_bytes(std::size_t cap) noexcept {
    return align64(sizeof(ShmRingHeader)) + 2U * cap;
}

constexpr std::size_t total_slab_bytes(std::uint32_t slots, std::uint32_t max_bytes) noexcept {
    const std::size_t stride = align64(sizeof(BroadcastSlotHeader) + max_bytes);
    return align64(sizeof(BroadcastSlabHeader)) + std::size_t(slots) * stride;
}

int create_memfd(const char* name, std::size_t bytes) {
    const int fd = ::memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) throw_sys("memfd_create");
    if (::ftruncate(fd, static_cast<off_t>(bytes)) < 0) {
        const int err = errno;
        ::close(fd);
        throw std::system_error(err, std::generic_category(), "ftruncate(memfd)");
    }
    return fd;
}

int create_efd() {
    const int fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (fd < 0) throw_sys("eventfd");
    return fd;
}

int dup_cloexec(int fd) {
    const int d = ::fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (d < 0) throw_sys("fcntl(F_DUPFD_CLOEXEC)");
    return d;
}

void ring_doorbell(int efd) noexcept {
    const std::uint64_t one = 1;
    const ssize_t rc        = ::write(efd, &one, sizeof(one));
    (void)rc;
}

void drain_doorbell(int efd) noexcept {
    std::uint64_t val = 0;
    while (::read(efd, &val, sizeof(val)) > 0) {}
}

bool fd_is_hup(int fd) noexcept {
    if (fd < 0) return true;
    pollfd pfd{};
    pfd.fd       = fd;
    pfd.events   = POLLHUP | POLLERR | POLLRDHUP;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    return (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP | POLLNVAL)) != 0;
}

void wait_socket_ready(int fd, short events, std::chrono::steady_clock::time_point deadline,
                       const char* op) {
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) throw std::runtime_error(std::string(op) + ": timed out");
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        pollfd pfd{fd, events, 0};
        const int rc = ::poll(&pfd, 1, static_cast<int>(std::max<std::int64_t>(1, rem.count())));
        if (rc > 0) return;
        if (rc == 0) continue;
        if (errno == EINTR) continue;
        throw_sys(op);
    }
}

struct ScmMeta {
    std::uint32_t rank                = 0;
    std::uint32_t broadcast_slots     = 0;
    std::uint32_t max_broadcast_bytes = 0;
    std::uint32_t reserved            = 0;
    std::size_t ring_capacity_bytes   = 0;
};

// SPSC variable-length record push into byte ring of power-of-two capacity.
template <typename HeaderT>
bool ring_try_write(std::byte* base, std::size_t cap, std::atomic<std::uint64_t>& w_pos,
                    const std::atomic<std::uint64_t>& r_pos, const HeaderT& hdr,
                    std::span<const std::byte> payload) noexcept {
    const std::size_t rec_size = align16(sizeof(HeaderT) + payload.size());
    if (rec_size >= cap) return false;

    std::uint64_t w        = w_pos.load(std::memory_order_relaxed);
    std::uint64_t r        = r_pos.load(std::memory_order_acquire);
    const std::size_t mask = cap - 1;
    std::size_t off        = static_cast<std::size_t>(w & mask);
    std::size_t pad        = 0;

    if (off + rec_size > cap) {
        // Need wrap sentinel at tail of ring. Always publish the wrap sentinel once pad fits
        // so the reader can advance past tail padding even when the ring is otherwise empty!
        pad = cap - off;
        if ((w - r) + pad > cap) return false;
        const std::uint32_t sentinel = kWrapSentinel;
        std::memcpy(base + off, &sentinel, sizeof(sentinel));
        w += pad;
        w_pos.store(w, std::memory_order_seq_cst);
        off = 0;
        r   = r_pos.load(std::memory_order_acquire);
        if ((w - r) + rec_size > cap) return false;
    } else if ((w - r) + rec_size > cap) {
        return false;
    }

    std::memcpy(base + off, &hdr, sizeof(HeaderT));
    if (!payload.empty()) {
        std::memcpy(base + off + sizeof(HeaderT), payload.data(), payload.size());
    }
    w_pos.store(w + rec_size, std::memory_order_seq_cst);
    return true;
}

template <typename HeaderT>
bool ring_try_read(const std::byte* base, std::size_t cap, const std::atomic<std::uint64_t>& w_pos,
                   std::atomic<std::uint64_t>& r_pos, HeaderT& hdr_out,
                   std::vector<std::byte>& payload_out, std::size_t payload_len_offset) {
    const std::size_t mask = cap - 1;
    std::uint64_t r        = r_pos.load(std::memory_order_relaxed);
    const std::uint64_t w  = w_pos.load(std::memory_order_seq_cst);
    if (r == w) return false;

    std::size_t off          = static_cast<std::size_t>(r & mask);
    std::uint32_t first_word = 0;
    std::memcpy(&first_word, base + off, sizeof(first_word));
    if (first_word == kWrapSentinel) {
        r += (cap - off);
        if (r == w) {
            r_pos.store(r, std::memory_order_release);
            return false;
        }
        off = 0;
    }

    std::memcpy(&hdr_out, base + off, sizeof(HeaderT));
    std::uint32_t plen = 0;
    std::memcpy(&plen, reinterpret_cast<const std::byte*>(&hdr_out) + payload_len_offset,
                sizeof(plen));

    payload_out.resize(plen);
    if (plen > 0) { std::memcpy(payload_out.data(), base + off + sizeof(HeaderT), plen); }
    const std::size_t rec_size = align16(sizeof(HeaderT) + plen);
    r_pos.store(r + rec_size, std::memory_order_release);
    return true;
}

} // namespace

void close_shm_rank_fds(ShmRankFds& fds) noexcept {
    const auto close_one = [](int& fd) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    };
    close_one(fds.ring_fd);
    close_one(fds.slab_fd);
    close_one(fds.c2w_efd);
    close_one(fds.w2c_efd);
    close_one(fds.liveness_fd);
}

void send_shm_rank_fds(int unix_sock_fd, const ShmRankFds& fds, int timeout_ms) {
    if (unix_sock_fd < 0 || fds.ring_fd < 0 || fds.slab_fd < 0 || fds.c2w_efd < 0 ||
        fds.w2c_efd < 0 || fds.liveness_fd < 0) {
        throw std::invalid_argument("send_shm_rank_fds: invalid fd");
    }

    ScmMeta meta{};
    meta.rank                = fds.rank;
    meta.broadcast_slots     = fds.broadcast_slots;
    meta.max_broadcast_bytes = fds.max_broadcast_bytes;
    meta.ring_capacity_bytes = fds.ring_capacity_bytes;

    std::array<int, 5> send_list{fds.ring_fd, fds.slab_fd, fds.c2w_efd, fds.w2c_efd,
                                 fds.liveness_fd};
    iovec iov{&meta, sizeof(meta)};
    alignas(cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * 5)]{};

    msghdr msg{};
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);

    cmsghdr* cmsg    = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type  = SCM_RIGHTS;
    cmsg->cmsg_len   = CMSG_LEN(sizeof(int) * 5);
    std::memcpy(CMSG_DATA(cmsg), send_list.data(), sizeof(int) * 5);

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    for (;;) {
        const ssize_t rc = ::sendmsg(unix_sock_fd, &msg, MSG_NOSIGNAL);
        if (rc == static_cast<ssize_t>(sizeof(meta))) return;
        if (rc < 0 && errno == EINTR) continue;
        if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            wait_socket_ready(unix_sock_fd, POLLOUT, deadline, "sendmsg(SCM_RIGHTS)");
            continue;
        }
        throw_sys("sendmsg(SCM_RIGHTS)");
    }
}

ShmRankFds recv_shm_rank_fds(int unix_sock_fd, int timeout_ms) {
    if (unix_sock_fd < 0) throw std::invalid_argument("recv_shm_rank_fds: invalid socket");
    ScmMeta meta{};
    iovec iov{&meta, sizeof(meta)};
    alignas(cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * 5)]{};

    msghdr msg{};
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    for (;;) {
        const ssize_t rc = ::recvmsg(unix_sock_fd, &msg, MSG_CMSG_CLOEXEC);
        if (rc == static_cast<ssize_t>(sizeof(meta))) break;
        if (rc == 0) throw std::runtime_error("recvmsg(SCM_RIGHTS): peer closed socket");
        if (rc < 0 && errno == EINTR) continue;
        if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            wait_socket_ready(unix_sock_fd, POLLIN, deadline, "recvmsg(SCM_RIGHTS)");
            continue;
        }
        throw_sys("recvmsg(SCM_RIGHTS)");
    }

    std::array<int, 5> got{-1, -1, -1, -1, -1};
    int found = 0;
    for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            const std::size_t data_len = cmsg->cmsg_len - CMSG_LEN(0);
            const int n                = static_cast<int>(data_len / sizeof(int));
            for (int i = 0; i < n && found < 5; ++i) {
                std::memcpy(&got[found++], CMSG_DATA(cmsg) + i * sizeof(int), sizeof(int));
            }
        }
    }
    if (found != 5) {
        for (int fd : got) {
            if (fd >= 0) ::close(fd);
        }
        throw std::runtime_error("recvmsg(SCM_RIGHTS): incomplete descriptor set");
    }

    ShmRankFds out;
    out.rank                = meta.rank;
    out.ring_fd             = got[0];
    out.slab_fd             = got[1];
    out.c2w_efd             = got[2];
    out.w2c_efd             = got[3];
    out.liveness_fd         = got[4];
    out.ring_capacity_bytes = meta.ring_capacity_bytes;
    out.broadcast_slots     = meta.broadcast_slots;
    out.max_broadcast_bytes = meta.max_broadcast_bytes;
    return out;
}

// ---------- ShmControlWorker ----------

struct ShmControlWorker::Impl {
    ShmRankFds fds{};
    int epoll_fd                        = -1;
    std::uint32_t spin_iters            = 2000;
    std::size_t ring_bytes              = 0;
    std::size_t slab_bytes              = 0;
    std::byte* ring_map                 = nullptr;
    const std::byte* slab_map           = nullptr;
    ShmRingHeader* ring_hdr             = nullptr;
    const BroadcastSlabHeader* slab_hdr = nullptr;
    std::byte* c2w_buf                  = nullptr;
    std::byte* w2c_buf                  = nullptr;

    Impl(ShmRankFds in_fds, std::uint32_t spin) : fds(in_fds), spin_iters(spin) {
        ring_bytes = total_ring_bytes(fds.ring_capacity_bytes);
        slab_bytes = total_slab_bytes(fds.broadcast_slots, fds.max_broadcast_bytes);

        void* rm = ::mmap(nullptr, ring_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fds.ring_fd, 0);
        if (rm == MAP_FAILED) {
            close_shm_rank_fds(fds);
            throw_sys("mmap(worker ring)");
        }
        void* sm = ::mmap(nullptr, slab_bytes, PROT_READ, MAP_SHARED, fds.slab_fd, 0);
        if (sm == MAP_FAILED) {
            ::munmap(rm, ring_bytes);
            close_shm_rank_fds(fds);
            throw_sys("mmap(worker slab)");
        }

        ring_map = static_cast<std::byte*>(rm);
        slab_map = static_cast<const std::byte*>(sm);
        ring_hdr = reinterpret_cast<ShmRingHeader*>(ring_map);
        slab_hdr = reinterpret_cast<const BroadcastSlabHeader*>(slab_map);
        c2w_buf  = ring_map + align64(sizeof(ShmRingHeader));
        w2c_buf  = c2w_buf + fds.ring_capacity_bytes;

        if (ring_hdr->magic != kRingMagic || slab_hdr->magic != kSlabMagic) {
            cleanup();
            throw std::runtime_error("ShmControlWorker: invalid SHM magic");
        }

        epoll_fd = ::epoll_create1(EPOLL_CLOEXEC);
        if (epoll_fd < 0) {
            cleanup();
            throw_sys("epoll_create1(worker)");
        }
        epoll_event ev{};
        ev.events  = EPOLLIN;
        ev.data.fd = fds.c2w_efd;
        if (::epoll_ctl(epoll_fd, EPOLL_CTL_ADD, fds.c2w_efd, &ev) != 0) {
            cleanup();
            throw_sys("epoll_ctl(c2w_efd)");
        }
        ev.events  = EPOLLHUP | EPOLLERR | EPOLLRDHUP;
        ev.data.fd = fds.liveness_fd;
        if (::epoll_ctl(epoll_fd, EPOLL_CTL_ADD, fds.liveness_fd, &ev) != 0) {
            cleanup();
            throw_sys("epoll_ctl(liveness_fd)");
        }
    }

    ~Impl() {
        if (ring_hdr) { ring_hdr->closed_flags.fetch_or(kClosedWorker, std::memory_order_release); }
        cleanup();
    }

    [[nodiscard]] bool has_pending_input() const noexcept {
        return ring_hdr->c2w_write.load(std::memory_order_acquire) !=
               ring_hdr->c2w_read.load(std::memory_order_relaxed);
    }

    std::uint64_t reasm_step_seq    = 0;
    std::uint16_t reasm_next_chunk  = 0;
    std::uint16_t reasm_total_chunks = 0;
    std::vector<std::byte> reasm_shared;
    std::vector<std::byte> reasm_delta;

    void cleanup() noexcept {
        if (epoll_fd >= 0) {
            ::close(epoll_fd);
            epoll_fd = -1;
        }
        if (slab_map) {
            ::munmap(const_cast<std::byte*>(slab_map), slab_bytes);
            slab_map = nullptr;
        }
        if (ring_map) {
            ::munmap(ring_map, ring_bytes);
            ring_map = nullptr;
        }
        close_shm_rank_fds(fds);
    }
};

ShmControlWorker::ShmControlWorker(ShmRankFds fds, std::uint32_t spin_iters)
    : impl_(std::make_unique<Impl>(fds, spin_iters)) {}

ShmControlWorker::~ShmControlWorker()                                      = default;
ShmControlWorker::ShmControlWorker(ShmControlWorker&&) noexcept            = default;
ShmControlWorker& ShmControlWorker::operator=(ShmControlWorker&&) noexcept = default;

std::uint32_t ShmControlWorker::rank() const noexcept { return impl_->fds.rank; }

int ShmControlWorker::poll_fd() const noexcept { return impl_->epoll_fd; }

std::optional<BroadcastMessage> ShmControlWorker::poll_broadcast() {
    for (;;) {
        BroadcastRecordHeader hdr{};
        std::vector<std::byte> delta;
        if (!ring_try_read(impl_->c2w_buf, impl_->fds.ring_capacity_bytes,
                           impl_->ring_hdr->c2w_write, impl_->ring_hdr->c2w_read, hdr, delta,
                           offsetof(BroadcastRecordHeader, delta_len))) {
            return std::nullopt;
        }

        std::vector<std::byte> chunk_shared;
        std::uint64_t observed_gen = 0;
        if (hdr.shared_len > 0) {
            if (hdr.slab_slot >= impl_->slab_hdr->slot_count ||
                hdr.shared_len > impl_->slab_hdr->max_broadcast_bytes) {
                throw std::runtime_error("ShmControlWorker: corrupt broadcast slab slot header");
            }
            const std::size_t slot_off =
                align64(sizeof(BroadcastSlabHeader)) +
                static_cast<std::size_t>(hdr.slab_slot) * impl_->slab_hdr->slot_stride;
            const auto* slot_hdr =
                reinterpret_cast<const BroadcastSlotHeader*>(impl_->slab_map + slot_off);
            const std::byte* data_ptr = impl_->slab_map + slot_off + sizeof(BroadcastSlotHeader);

            chunk_shared.resize(hdr.shared_len);
            // True seqlock read protocol: verify even version before & after copy.
            const std::uint64_t before_copy = slot_hdr->seqlock.load(std::memory_order_acquire);
            if ((before_copy & 1ULL) != 0) {
                throw std::runtime_error("ShmControlWorker: slab slot torn during write");
            }
            observed_gen = slot_hdr->slot_gen;
            std::memcpy(chunk_shared.data(), data_ptr, hdr.shared_len);
            const std::uint64_t after_copy = slot_hdr->seqlock.load(std::memory_order_acquire);
            if (before_copy != after_copy) {
                throw std::runtime_error("ShmControlWorker: slab slot overwritten before read");
            }
            if (observed_gen > 0) {
                impl_->ring_hdr->c2w_last_slot_gen.store(observed_gen, std::memory_order_release);
            }
        }

        const std::uint16_t total_chunks = hdr.chunk_count == 0 ? 1U : hdr.chunk_count;
        if (total_chunks == 1U) {
            BroadcastMessage msg;
            msg.step_seq       = hdr.step_seq;
            msg.shared_payload = std::move(chunk_shared);
            msg.rank_delta     = std::move(delta);
            return msg;
        }

        if (hdr.chunk_index == 0) {
            impl_->reasm_step_seq     = hdr.step_seq;
            impl_->reasm_next_chunk   = 0;
            impl_->reasm_total_chunks = total_chunks;
            impl_->reasm_shared.clear();
            impl_->reasm_delta = std::move(delta);
        }
        if (hdr.step_seq != impl_->reasm_step_seq || hdr.chunk_index != impl_->reasm_next_chunk) {
            throw std::runtime_error("ShmControlWorker: out-of-order broadcast chunk sequence");
        }
        impl_->reasm_shared.insert(impl_->reasm_shared.end(), chunk_shared.begin(),
                                   chunk_shared.end());
        ++impl_->reasm_next_chunk;
        if (impl_->reasm_next_chunk == impl_->reasm_total_chunks) {
            BroadcastMessage msg;
            msg.step_seq       = impl_->reasm_step_seq;
            msg.shared_payload = std::move(impl_->reasm_shared);
            msg.rank_delta     = std::move(impl_->reasm_delta);
            impl_->reasm_next_chunk   = 0;
            impl_->reasm_total_chunks = 0;
            return msg;
        }
    }
}

std::optional<BroadcastMessage> ShmControlWorker::wait_broadcast(int timeout_ms) {
    const auto bounded = std::chrono::milliseconds(std::max(0, timeout_ms));
    return wait_broadcast_with_fds(std::chrono::duration_cast<std::chrono::microseconds>(bounded),
                                   {});
}

std::optional<BroadcastMessage>
ShmControlWorker::wait_broadcast_with_fds(std::chrono::microseconds timeout,
                                          std::span<const int> extra_fds) {
    for (std::uint32_t i = 0; i < impl_->spin_iters; ++i) {
        if (auto msg = poll_broadcast()) return msg;
        cpu_relax();
    }

    const auto deadline =
        std::chrono::steady_clock::now() + std::max(timeout, std::chrono::microseconds::zero());
    std::array<pollfd, 8> local_pfds{};
    std::vector<pollfd> overflow_pfds;
    const std::size_t nfds = 1 + extra_fds.size();
    pollfd* pfds           = local_pfds.data();
    if (nfds > local_pfds.size()) {
        overflow_pfds.resize(nfds);
        pfds = overflow_pfds.data();
    }

    for (;;) {
        drain_doorbell(impl_->fds.c2w_efd);
        impl_->ring_hdr->worker_sleeping.store(1U, std::memory_order_seq_cst);

        if (impl_->has_pending_input()) {
            impl_->ring_hdr->worker_sleeping.store(0U, std::memory_order_release);
            if (auto msg = poll_broadcast()) return msg;
            continue;
        }
        if (!leader_alive()) {
            impl_->ring_hdr->worker_sleeping.store(0U, std::memory_order_release);
            return std::nullopt;
        }

        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            impl_->ring_hdr->worker_sleeping.store(0U, std::memory_order_release);
            return std::nullopt;
        }

        const auto rem = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now);
        const auto sec = std::chrono::duration_cast<std::chrono::seconds>(rem);
        const auto ns  = std::chrono::duration_cast<std::chrono::nanoseconds>(rem - sec);
        const timespec ts{static_cast<time_t>(sec.count()), static_cast<long>(ns.count())};

        pfds[0] = {impl_->epoll_fd, POLLIN, 0};
        for (std::size_t i = 0; i < extra_fds.size(); ++i) {
            pfds[i + 1] = {extra_fds[i], POLLIN, 0};
        }
        const int rc = ::ppoll(pfds, static_cast<nfds_t>(nfds), &ts, nullptr);
        impl_->ring_hdr->worker_sleeping.store(0U, std::memory_order_release);

        if (rc > 0 && (pfds[0].revents & POLLIN)) drain_doorbell(impl_->fds.c2w_efd);
        if (auto msg = poll_broadcast()) return msg;
        if (!leader_alive()) return std::nullopt;
        // If an external fd woke ppoll, let caller handle it without blocking further.
        if (rc > 0 && !(pfds[0].revents & POLLIN)) {
            for (std::size_t i = 1; i < nfds; ++i) {
                if (pfds[i].revents != 0) return std::nullopt;
            }
        }
    }
}

void ShmControlWorker::send_ack(std::uint64_t step_seq, std::int32_t status,
                                std::span<const std::byte> payload) {
    if (align16(sizeof(AckRecordHeader) + payload.size()) >= impl_->fds.ring_capacity_bytes) {
        throw std::invalid_argument("ShmControlWorker::send_ack payload exceeds ring capacity");
    }
    AckRecordHeader hdr{};
    hdr.payload_len = static_cast<std::uint32_t>(payload.size());
    hdr.status      = status;
    hdr.step_seq    = step_seq;

    while (!ring_try_write(impl_->w2c_buf, impl_->fds.ring_capacity_bytes,
                           impl_->ring_hdr->w2c_write, impl_->ring_hdr->w2c_read, hdr, payload)) {
        if (!leader_alive()) return;
        cpu_relax();
    }
    if (impl_->ring_hdr->leader_sleeping.load(std::memory_order_seq_cst) != 0) {
        ring_doorbell(impl_->fds.w2c_efd);
    }
}

bool ShmControlWorker::leader_alive() const noexcept {
    if ((impl_->ring_hdr->closed_flags.load(std::memory_order_acquire) & kClosedLeader) != 0) {
        return false;
    }
    return !fd_is_hup(impl_->fds.liveness_fd);
}

// ---------- ShmControlBus (Leader) ----------

struct ShmControlBus::Impl {
    struct RankChannel {
        std::uint32_t rank     = 0;
        int ring_fd            = -1;
        int c2w_efd            = -1;
        int w2c_efd            = -1;
        int leader_liveness_fd = -1;
        int worker_liveness_fd = -1; // Closed once transferred or attached to worker
        std::byte* ring_map    = nullptr;
        ShmRingHeader* hdr     = nullptr;
        std::byte* c2w_buf     = nullptr;
        std::byte* w2c_buf     = nullptr;
    };

    ShmControlConfig cfg{};
    std::size_t ring_cap          = 0;
    std::size_t ring_bytes        = 0;
    std::size_t slab_bytes        = 0;
    int slab_fd                   = -1;
    std::byte* slab_map           = nullptr;
    BroadcastSlabHeader* slab_hdr = nullptr;
    std::uint64_t next_slab_gen = 1;
    std::vector<std::uint64_t> slot_gens;
    std::vector<RankChannel> channels;
    std::unordered_map<std::uint64_t, std::vector<WorkerAck>> buffered_acks;

    explicit Impl(ShmControlConfig config) : cfg(config) {
        if (cfg.rank_count == 0) {
            throw std::invalid_argument("ShmControlBus rank_count must be positive");
        }
        ring_cap   = round_up_pow2(cfg.ring_capacity_bytes);
        ring_bytes = total_ring_bytes(ring_cap);
        slab_bytes = total_slab_bytes(cfg.broadcast_slots, cfg.max_broadcast_bytes);

        slab_fd  = create_memfd("ninfer_bcast_slab", slab_bytes);
        void* sm = ::mmap(nullptr, slab_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, slab_fd, 0);
        if (sm == MAP_FAILED) {
            ::close(slab_fd);
            throw_sys("mmap(leader slab)");
        }
        slab_map                      = static_cast<std::byte*>(sm);
        slab_hdr                      = new (slab_map) BroadcastSlabHeader();
        slab_hdr->slot_count          = cfg.broadcast_slots;
        slab_hdr->max_broadcast_bytes = cfg.max_broadcast_bytes;
        slab_hdr->slot_stride = align64(sizeof(BroadcastSlotHeader) + cfg.max_broadcast_bytes);
        slot_gens.assign(cfg.broadcast_slots, 0ULL);
        for (std::uint32_t s = 0; s < cfg.broadcast_slots; ++s) {
            const std::size_t off =
                align64(sizeof(BroadcastSlabHeader)) + s * slab_hdr->slot_stride;
            new (slab_map + off) BroadcastSlotHeader();
        }

        channels.resize(cfg.rank_count);
        for (std::uint32_t r = 0; r < cfg.rank_count; ++r) {
            auto& ch   = channels[r];
            ch.rank    = r;
            ch.ring_fd = create_memfd("ninfer_ctrl_ring", ring_bytes);
            ch.c2w_efd = create_efd();
            ch.w2c_efd = create_efd();

            int sp[2]{-1, -1};
            if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0, sp) != 0) {
                throw_sys("socketpair(liveness)");
            }
            ch.leader_liveness_fd = sp[0];
            ch.worker_liveness_fd = sp[1];

            void* rm =
                ::mmap(nullptr, ring_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ch.ring_fd, 0);
            if (rm == MAP_FAILED) throw_sys("mmap(leader ring)");
            ch.ring_map      = static_cast<std::byte*>(rm);
            ch.hdr           = new (ch.ring_map) ShmRingHeader();
            ch.hdr->capacity = ring_cap;
            ch.c2w_buf       = ch.ring_map + align64(sizeof(ShmRingHeader));
            ch.w2c_buf       = ch.c2w_buf + ring_cap;
        }
    }

    ~Impl() {
        for (auto& ch : channels) {
            if (ch.hdr) { ch.hdr->closed_flags.fetch_or(kClosedLeader, std::memory_order_release); }
            if (ch.ring_map) ::munmap(ch.ring_map, ring_bytes);
            if (ch.ring_fd >= 0) ::close(ch.ring_fd);
            if (ch.c2w_efd >= 0) ::close(ch.c2w_efd);
            if (ch.w2c_efd >= 0) ::close(ch.w2c_efd);
            if (ch.leader_liveness_fd >= 0) ::close(ch.leader_liveness_fd);
            if (ch.worker_liveness_fd >= 0) ::close(ch.worker_liveness_fd);
        }
        if (slab_map) ::munmap(slab_map, slab_bytes);
        if (slab_fd >= 0) ::close(slab_fd);
    }
};

ShmControlConfig recommended_shm_control_config(std::uint32_t rank_count,
                                                std::uint32_t max_batch_size,
                                                std::uint32_t max_verify_width,
                                                std::uint32_t vocab_size,
                                                std::uint32_t vtp_shard_divisor) noexcept {
    ShmControlConfig cfg{};
    cfg.rank_count               = std::max<std::uint32_t>(1U, rank_count);
    const std::size_t b          = std::max<std::size_t>(1U, max_batch_size);
    const std::size_t w          = std::max<std::size_t>(1U, max_verify_width);
    const std::size_t div        = std::max<std::size_t>(1U, vtp_shard_divisor);
    const std::size_t vocab_w    = (static_cast<std::size_t>(std::max<std::uint32_t>(vocab_size, 32768U)) + 31U) / 32U;
    const std::size_t shard_w    = (vocab_w + div - 1U) / div + 2U;
    const std::size_t max_delta  = b * w * shard_w * sizeof(std::uint32_t) + (std::size_t{512} << 10);
    const std::size_t min_ring   = std::size_t{4} << 20;
    const std::size_t max_ring   = std::size_t{256} << 20;
    cfg.ring_capacity_bytes      = std::clamp(round_up_pow2(max_delta * 2U), min_ring, max_ring);
    const std::size_t min_bcast  = std::size_t{4} << 20;
    const std::size_t max_bcast  = std::size_t{64} << 20;
    cfg.max_broadcast_bytes =
        static_cast<std::uint32_t>(std::clamp(round_up_pow2(max_delta), min_bcast, max_bcast));
    return cfg;
}

ShmControlBus::ShmControlBus(ShmControlConfig config) : impl_(std::make_unique<Impl>(config)) {}

ShmControlBus::~ShmControlBus() = default;

ShmRankFds ShmControlBus::take_worker_fds(std::uint32_t rank) {
    if (rank >= impl_->channels.size()) {
        throw std::out_of_range("ShmControlBus::take_worker_fds rank out of range");
    }
    auto& ch = impl_->channels[rank];
    if (ch.worker_liveness_fd < 0) {
        throw std::logic_error("ShmControlBus::take_worker_fds already taken for rank");
    }
    ShmRankFds out;
    out.rank                = rank;
    out.ring_fd             = dup_cloexec(ch.ring_fd);
    out.slab_fd             = dup_cloexec(impl_->slab_fd);
    out.c2w_efd             = dup_cloexec(ch.c2w_efd);
    out.w2c_efd             = dup_cloexec(ch.w2c_efd);
    out.liveness_fd         = ch.worker_liveness_fd; // Ownership transfers exclusively to worker!
    ch.worker_liveness_fd   = -1;
    out.ring_capacity_bytes = impl_->ring_cap;
    out.broadcast_slots     = impl_->cfg.broadcast_slots;
    out.max_broadcast_bytes = impl_->cfg.max_broadcast_bytes;
    return out;
}

void ShmControlBus::broadcast_step(std::uint64_t step_seq,
                                   std::span<const std::byte> shared_payload,
                                   std::span<const RankDelta> deltas) {
    // Index and validate per-rank deltas up front so oversized deltas fail fast (zero infinite spin).
    std::vector<std::span<const std::byte>> per_rank(impl_->channels.size());
    for (const auto& d : deltas) {
        if (d.rank < per_rank.size()) {
            if (align16(sizeof(BroadcastRecordHeader) + d.payload.size()) >= impl_->ring_cap) {
                throw std::invalid_argument(
                    "ShmControlBus rank delta payload exceeds ring_capacity_bytes");
            }
            per_rank[d.rank] = d.payload;
        }
    }

    const std::size_t max_chunk = impl_->cfg.max_broadcast_bytes;
    const std::size_t num_chunks =
        shared_payload.empty() ? 1U : ((shared_payload.size() + max_chunk - 1U) / max_chunk);
    if (num_chunks > 65535U) {
        throw std::invalid_argument("ShmControlBus shared_payload exceeds max chunk count");
    }

    for (std::size_t ci = 0; ci < num_chunks; ++ci) {
        const std::size_t off_bytes = ci * max_chunk;
        const std::size_t len_bytes =
            shared_payload.empty()
                ? 0U
                : std::min<std::size_t>(max_chunk, shared_payload.size() - off_bytes);

        std::uint32_t slot = 0;
        if (len_bytes > 0) {
            const std::uint64_t gen = impl_->next_slab_gen++;
            slot                    = static_cast<std::uint32_t>((gen - 1U) % impl_->cfg.broadcast_slots);
            const std::uint64_t prev_gen = impl_->slot_gens[slot];

            // Backpressure: ensure no alive rank is still reading prev_gen from this slab slot.
            if (prev_gen > 0) {
                for (std::uint32_t r = 0; r < impl_->channels.size(); ++r) {
                    auto& ch = impl_->channels[r];
                    std::uint32_t spins = 0;
                    while (ch.hdr->c2w_last_slot_gen.load(std::memory_order_acquire) < prev_gen) {
                        if ((ch.hdr->closed_flags.load(std::memory_order_acquire) & kClosedWorker) != 0) {
                            break;
                        }
                        if (++spins >= 64) {
                            if (!peer_alive(r)) break;
                            std::this_thread::yield();
                            spins = 0;
                        } else {
                            cpu_relax();
                        }
                    }
                }
            }

            const std::size_t slab_off = align64(sizeof(BroadcastSlabHeader)) +
                                         static_cast<std::size_t>(slot) * impl_->slab_hdr->slot_stride;
            auto* slot_hdr = reinterpret_cast<BroadcastSlotHeader*>(impl_->slab_map + slab_off);
            const std::uint64_t v = slot_hdr->seqlock.load(std::memory_order_relaxed);
            slot_hdr->seqlock.store(v + 1U, std::memory_order_release); // Odd = writing
            slot_hdr->slot_gen = gen;
            slot_hdr->len      = static_cast<std::uint32_t>(len_bytes);
            std::memcpy(impl_->slab_map + slab_off + sizeof(BroadcastSlotHeader),
                        shared_payload.data() + off_bytes, len_bytes);
            slot_hdr->seqlock.store(v + 2U, std::memory_order_release); // Even = committed
            impl_->slot_gens[slot] = gen;
        }

        // Push compact BroadcastRecordHeader (+ rank delta on chunk 0) into each rank's SPSC ring.
        // Fast path avoids any ::poll() syscall; falls back to peer_alive() only on backpressure.
        for (std::uint32_t r = 0; r < impl_->channels.size(); ++r) {
            auto& ch = impl_->channels[r];
            if ((ch.hdr->closed_flags.load(std::memory_order_acquire) & kClosedWorker) != 0) {
                continue;
            }
            const auto delta_span = (ci == 0) ? per_rank[r] : std::span<const std::byte>{};

            BroadcastRecordHeader hdr{};
            hdr.delta_len   = static_cast<std::uint32_t>(delta_span.size());
            hdr.slab_slot   = slot;
            hdr.shared_len  = static_cast<std::uint32_t>(len_bytes);
            hdr.chunk_index = static_cast<std::uint16_t>(ci);
            hdr.chunk_count = static_cast<std::uint16_t>(num_chunks);
            hdr.step_seq    = step_seq;

            std::uint32_t spins = 0;
            while (!ring_try_write(ch.c2w_buf, impl_->ring_cap, ch.hdr->c2w_write, ch.hdr->c2w_read,
                                   hdr, delta_span)) {
                if (++spins >= 64) {
                    if (!peer_alive(r)) break;
                    std::this_thread::yield();
                    spins = 0;
                } else {
                    cpu_relax();
                }
            }
            if (ch.hdr->worker_sleeping.load(std::memory_order_seq_cst) != 0) {
                ring_doorbell(ch.c2w_efd);
            }
        }
    }
}

std::vector<WorkerAck> ShmControlBus::poll_acks() {
    std::vector<WorkerAck> out;
    if (!impl_->buffered_acks.empty()) {
        for (auto& [seq, vec] : impl_->buffered_acks) {
            (void)seq;
            out.insert(out.end(), std::make_move_iterator(vec.begin()),
                       std::make_move_iterator(vec.end()));
        }
        impl_->buffered_acks.clear();
    }
    for (std::uint32_t r = 0; r < impl_->channels.size(); ++r) {
        auto& ch = impl_->channels[r];
        AckRecordHeader hdr{};
        std::vector<std::byte> payload;
        while (ring_try_read(ch.w2c_buf, impl_->ring_cap, ch.hdr->w2c_write, ch.hdr->w2c_read, hdr,
                             payload, offsetof(AckRecordHeader, payload_len))) {
            out.push_back(WorkerAck{r, hdr.step_seq, hdr.status, std::move(payload)});
            payload.clear();
        }
    }
    return out;
}

std::vector<WorkerAck> ShmControlBus::wait_acks(std::uint64_t step_seq, std::size_t expected_count,
                                                int timeout_ms) {
    // Drain raw ring ACKs into per-step_seq buffer so pipelined future-step ACKs are NEVER dropped!
    const auto drain_rings = [&]() {
        for (std::uint32_t r = 0; r < impl_->channels.size(); ++r) {
            auto& ch = impl_->channels[r];
            AckRecordHeader hdr{};
            std::vector<std::byte> payload;
            while (ring_try_read(ch.w2c_buf, impl_->ring_cap, ch.hdr->w2c_write, ch.hdr->w2c_read,
                                 hdr, payload, offsetof(AckRecordHeader, payload_len))) {
                impl_->buffered_acks[hdr.step_seq].push_back(
                    WorkerAck{r, hdr.step_seq, hdr.status, std::move(payload)});
                payload.clear();
            }
        }
    };

    const auto take_target = [&]() -> std::vector<WorkerAck> {
        auto it = impl_->buffered_acks.find(step_seq);
        if (it == impl_->buffered_acks.end()) return {};
        auto res = std::move(it->second);
        impl_->buffered_acks.erase(it);
        return res;
    };

    const auto cur_count = [&]() -> std::size_t {
        const auto it = impl_->buffered_acks.find(step_seq);
        return it == impl_->buffered_acks.end() ? 0U : it->second.size();
    };

    for (std::uint32_t i = 0; i < impl_->cfg.spin_iters; ++i) {
        drain_rings();
        if (cur_count() >= expected_count) return take_target();
        cpu_relax();
    }

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    std::vector<pollfd> pfds(impl_->channels.size() * 2);

    while (cur_count() < expected_count) {
        for (auto& ch : impl_->channels) {
            ch.hdr->leader_sleeping.store(1U, std::memory_order_seq_cst);
        }
        drain_rings();
        if (cur_count() >= expected_count) {
            for (auto& ch : impl_->channels) {
                ch.hdr->leader_sleeping.store(0U, std::memory_order_release);
            }
            return take_target();
        }

        std::size_t alive_n = 0;
        for (std::uint32_t r = 0; r < impl_->channels.size(); ++r) {
            if (peer_alive(r)) ++alive_n;
            pfds[r * 2]     = {impl_->channels[r].w2c_efd, POLLIN, 0};
            pfds[r * 2 + 1] = {impl_->channels[r].leader_liveness_fd, POLLHUP | POLLERR | POLLRDHUP,
                               0};
        }
        if (alive_n < expected_count && cur_count() >= alive_n) {
            for (auto& ch : impl_->channels) {
                ch.hdr->leader_sleeping.store(0U, std::memory_order_release);
            }
            return take_target();
        }

        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            for (auto& ch : impl_->channels) {
                ch.hdr->leader_sleeping.store(0U, std::memory_order_release);
            }
            return take_target();
        }
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        const int rc   = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()),
                                static_cast<int>(std::max<std::int64_t>(1, rem.count())));
        for (auto& ch : impl_->channels) {
            ch.hdr->leader_sleeping.store(0U, std::memory_order_release);
        }
        if (rc > 0) {
            for (std::uint32_t r = 0; r < impl_->channels.size(); ++r) {
                if (pfds[r * 2].revents & POLLIN) drain_doorbell(impl_->channels[r].w2c_efd);
            }
        }
        drain_rings();
    }
    return take_target();
}

bool ShmControlBus::wait_any_ack_or_wake(int extra_wake_fd, int timeout_ms) {
    if (!impl_->buffered_acks.empty()) return true;
    const auto has_ring_ack = [&]() noexcept {
        for (const auto& ch : impl_->channels) {
            if (ch.hdr->w2c_write.load(std::memory_order_acquire) !=
                ch.hdr->w2c_read.load(std::memory_order_relaxed)) {
                return true;
            }
        }
        return false;
    };
    if (has_ring_ack()) return true;

    for (auto& ch : impl_->channels) {
        ch.hdr->leader_sleeping.store(1U, std::memory_order_seq_cst);
    }
    if (has_ring_ack()) {
        for (auto& ch : impl_->channels) {
            ch.hdr->leader_sleeping.store(0U, std::memory_order_release);
        }
        return true;
    }

    const std::size_t n_ch = impl_->channels.size();
    std::vector<pollfd> pfds;
    pfds.reserve(n_ch * 2U + (extra_wake_fd >= 0 ? 1U : 0U));
    for (std::uint32_t r = 0; r < n_ch; ++r) {
        pfds.push_back({impl_->channels[r].w2c_efd, POLLIN, 0});
        pfds.push_back({impl_->channels[r].leader_liveness_fd, POLLHUP | POLLERR | POLLRDHUP, 0});
    }
    if (extra_wake_fd >= 0) { pfds.push_back({extra_wake_fd, POLLIN, 0}); }

    const int rc = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), std::max(1, timeout_ms));
    for (auto& ch : impl_->channels) {
        ch.hdr->leader_sleeping.store(0U, std::memory_order_release);
    }
    if (rc > 0) {
        for (std::uint32_t r = 0; r < n_ch; ++r) {
            if (pfds[r * 2U].revents & POLLIN) drain_doorbell(impl_->channels[r].w2c_efd);
        }
    }
    return rc > 0 || has_ring_ack();
}

bool ShmControlBus::peer_alive(std::uint32_t rank) const noexcept {
    if (rank >= impl_->channels.size()) return false;
    const auto& ch = impl_->channels[rank];
    if (ch.hdr && (ch.hdr->closed_flags.load(std::memory_order_acquire) & kClosedWorker) != 0) {
        return false;
    }
    return !fd_is_hup(ch.leader_liveness_fd);
}

std::uint32_t ShmControlBus::rank_count() const noexcept {
    return static_cast<std::uint32_t>(impl_->channels.size());
}

// ---------- Two-Tier NodeProxy / LoopbackRemoteTransport / HierarchicalControlBus ----------

NodeProxy::NodeProxy(std::uint32_t node_id, std::vector<std::uint32_t> global_ranks,
                     ShmControlBus& local_shm)
    : node_id_(node_id), global_ranks_(std::move(global_ranks)), local_shm_(local_shm) {
    if (global_ranks_.size() != local_shm_.rank_count()) {
        throw std::invalid_argument("NodeProxy global_ranks size must match local_shm rank_count");
    }
}

void NodeProxy::on_node_envelope(const NodeEnvelope& env) {
    std::vector<RankDelta> local_deltas;
    local_deltas.reserve(env.rank_deltas.size());
    for (const auto& d : env.rank_deltas) {
        for (std::uint32_t local_idx = 0; local_idx < global_ranks_.size(); ++local_idx) {
            if (global_ranks_[local_idx] == d.rank) {
                local_deltas.push_back(RankDelta{local_idx, d.payload});
                break;
            }
        }
    }
    local_shm_.broadcast_step(env.step_seq, env.shared_payload, local_deltas);
}

std::vector<WorkerAck> NodeProxy::poll_relayed_acks() {
    auto acks = local_shm_.poll_acks();
    for (auto& a : acks) {
        if (a.rank < global_ranks_.size()) a.rank = global_ranks_[a.rank];
    }
    return acks;
}

bool NodeProxy::wait_relayed_ack_or_wake(int extra_wake_fd, int timeout_ms) {
    return local_shm_.wait_any_ack_or_wake(extra_wake_fd, timeout_ms);
}

bool NodeProxy::all_local_peers_alive() const noexcept {
    for (std::uint32_t i = 0; i < local_shm_.rank_count(); ++i) {
        if (!local_shm_.peer_alive(i)) return false;
    }
    return true;
}

void LoopbackRemoteTransport::attach_proxy(NodeProxy* proxy) {
    if (!proxy) throw std::invalid_argument("LoopbackRemoteTransport null proxy");
    const std::uint32_t nid = proxy->node_id();
    if (nid >= nodes_.size()) nodes_.resize(nid + 1);
    nodes_[nid] = NodeSlot{proxy, true, 0};
}

void LoopbackRemoteTransport::mark_node_dead(std::uint32_t node_id) {
    if (node_id < nodes_.size()) nodes_[node_id].alive = false;
}

void LoopbackRemoteTransport::send_to_node(std::uint32_t node_id, std::uint64_t step_seq,
                                           std::span<const std::byte> shared_payload,
                                           std::span<const RankDelta> rank_deltas) {
    if (node_id >= nodes_.size() || !nodes_[node_id].proxy || !nodes_[node_id].alive) return;
    NodeEnvelope env;
    env.node_id  = node_id;
    env.step_seq = step_seq;
    env.shared_payload.assign(shared_payload.begin(), shared_payload.end());
    env.rank_deltas.assign(rank_deltas.begin(), rank_deltas.end());
    ++nodes_[node_id].sent;
    nodes_[node_id].proxy->on_node_envelope(env);
}

std::vector<WorkerAck> LoopbackRemoteTransport::poll_acks_from_nodes() {
    std::vector<WorkerAck> out;
    for (auto& slot : nodes_) {
        if (!slot.proxy || !slot.alive) continue;
        auto acks = slot.proxy->poll_relayed_acks();
        out.insert(out.end(), std::make_move_iterator(acks.begin()),
                   std::make_move_iterator(acks.end()));
    }
    return out;
}

bool LoopbackRemoteTransport::node_alive(std::uint32_t node_id) const noexcept {
    if (node_id >= nodes_.size() || !nodes_[node_id].proxy) return false;
    return nodes_[node_id].alive && nodes_[node_id].proxy->all_local_peers_alive();
}

std::uint64_t LoopbackRemoteTransport::node_sends(std::uint32_t node_id) const noexcept {
    return node_id < nodes_.size() ? nodes_[node_id].sent : 0;
}

HierarchicalControlBus::HierarchicalControlBus(std::uint32_t total_ranks, ShmControlBus* local_shm,
                                               std::vector<std::uint32_t> local_global_ranks,
                                               RemoteControlTransport* remote_transport,
                                               std::vector<RemoteNodeBinding> remote_nodes)
    : total_ranks_(total_ranks), local_shm_(local_shm), local_ranks_(std::move(local_global_ranks)),
      remote_transport_(remote_transport), remote_nodes_(std::move(remote_nodes)),
      rank_routing_(total_ranks, {false, 0xFFFFFFFFU}) {
    for (std::uint32_t i = 0; i < local_ranks_.size(); ++i) {
        if (local_ranks_[i] < total_ranks_) rank_routing_[local_ranks_[i]] = {true, i};
    }
    for (const auto& rn : remote_nodes_) {
        for (std::uint32_t gr : rn.global_ranks) {
            if (gr < total_ranks_) rank_routing_[gr] = {false, rn.node_id};
        }
    }
}

void HierarchicalControlBus::broadcast_step(std::uint64_t step_seq,
                                            std::span<const std::byte> shared_payload,
                                            std::span<const RankDelta> deltas) {
    // 1. Local node fan-out via ShmControlBus.
    if (local_shm_) {
        std::vector<RankDelta> local_deltas;
        for (const auto& d : deltas) {
            if (d.rank < rank_routing_.size() && rank_routing_[d.rank].first) {
                local_deltas.push_back(RankDelta{rank_routing_[d.rank].second, d.payload});
            }
        }
        local_shm_->broadcast_step(step_seq, shared_payload, local_deltas);
    }

    // 2. One single send per remote node (never per remote rank!).
    if (remote_transport_) {
        for (const auto& rn : remote_nodes_) {
            if (!remote_transport_->node_alive(rn.node_id)) continue;
            std::vector<RankDelta> node_deltas;
            for (const auto& d : deltas) {
                if (d.rank < rank_routing_.size() && !rank_routing_[d.rank].first &&
                    rank_routing_[d.rank].second == rn.node_id) {
                    node_deltas.push_back(d);
                }
            }
            remote_transport_->send_to_node(rn.node_id, step_seq, shared_payload, node_deltas);
        }
    }
}

std::vector<WorkerAck> HierarchicalControlBus::poll_acks() {
    std::vector<WorkerAck> out;
    if (!buffered_acks_.empty()) {
        for (auto& [seq, vec] : buffered_acks_) {
            (void)seq;
            out.insert(out.end(), std::make_move_iterator(vec.begin()),
                       std::make_move_iterator(vec.end()));
        }
        buffered_acks_.clear();
    }
    if (local_shm_) {
        auto local_acks = local_shm_->poll_acks();
        for (auto& a : local_acks) {
            if (a.rank < local_ranks_.size()) a.rank = local_ranks_[a.rank];
            out.push_back(std::move(a));
        }
    }
    if (remote_transport_) {
        auto remote_acks = remote_transport_->poll_acks_from_nodes();
        out.insert(out.end(), std::make_move_iterator(remote_acks.begin()),
                   std::make_move_iterator(remote_acks.end()));
    }
    return out;
}

std::vector<WorkerAck> HierarchicalControlBus::wait_acks(std::uint64_t step_seq,
                                                         std::size_t expected_count,
                                                         int timeout_ms) {
    const auto drain_into_buf = [&]() {
        if (local_shm_) {
            for (auto& a : local_shm_->poll_acks()) {
                if (a.rank < local_ranks_.size()) a.rank = local_ranks_[a.rank];
                buffered_acks_[a.step_seq].push_back(std::move(a));
            }
        }
        if (remote_transport_) {
            for (auto& a : remote_transport_->poll_acks_from_nodes()) {
                buffered_acks_[a.step_seq].push_back(std::move(a));
            }
        }
    };

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    for (;;) {
        drain_into_buf();
        const auto it = buffered_acks_.find(step_seq);
        if (it != buffered_acks_.end() && it->second.size() >= expected_count) {
            auto res = std::move(it->second);
            buffered_acks_.erase(it);
            return res;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            if (it == buffered_acks_.end()) return {};
            auto res = std::move(it->second);
            buffered_acks_.erase(it);
            return res;
        }
        std::this_thread::yield();
    }
}

bool HierarchicalControlBus::peer_alive(std::uint32_t rank) const noexcept {
    if (rank >= rank_routing_.size()) return false;
    const auto [is_local, target] = rank_routing_[rank];
    if (is_local) { return local_shm_ && local_shm_->peer_alive(target); }
    return remote_transport_ && remote_transport_->node_alive(target);
}

} // namespace ninfer::engine
