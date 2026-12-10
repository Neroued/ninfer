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
            const std::uint64_t v1 = slot_hdr->seqlock.load(std::memory_order_acquire);
            if ((v1 & 1ULL) != 0) {
                throw std::runtime_error("ShmControlWorker: slab slot torn during write");
            }
            observed_gen = slot_hdr->slot_gen;
            std::memcpy(chunk_shared.data(), data_ptr, hdr.shared_len);
            const std::uint64_t v2 = slot_hdr->seqlock.load(std::memory_order_acquire);
            if (v1 != v2) {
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

// ---------- Binary Wire Codec for CollectiveEnvelope & StepOutcome ----------

namespace {

constexpr std::uint32_t kCtrlWireMagic   = 0x4E43544CU; // "NCTL"

struct WireWriter {
    std::vector<std::byte> buf;

    void u8(std::uint8_t v) { buf.push_back(static_cast<std::byte>(v)); }
    void u32(std::uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
    }
    void i32(std::int32_t v) { u32(static_cast<std::uint32_t>(v)); }
    void u64(std::uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<std::byte>((v >> (i * 8)) & 0xFFU));
    }
    void f32(float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void str(std::string_view s) {
        u32(static_cast<std::uint32_t>(s.size()));
        const auto* p = reinterpret_cast<const std::byte*>(s.data());
        buf.insert(buf.end(), p, p + s.size());
    }
};

struct WireReader {
    std::span<const std::byte> data;
    std::size_t off = 0;

    void require(std::size_t n) const {
        if (n > data.size() || off > data.size() - n) {
            throw std::runtime_error("ControlBus wire decode truncated");
        }
    }
    std::uint8_t u8() {
        require(1);
        return static_cast<std::uint8_t>(data[off++]);
    }
    std::uint32_t u32() {
        require(4);
        std::uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            v |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(data[off++])) << (i * 8);
        }
        return v;
    }
    std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
    std::uint64_t u64() {
        require(8);
        std::uint64_t v = 0;
        for (int i = 0; i < 8; ++i) {
            v |= static_cast<std::uint64_t>(static_cast<std::uint8_t>(data[off++])) << (i * 8);
        }
        return v;
    }
    float f32() {
        const std::uint32_t bits = u32();
        float v                  = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    std::string str() {
        const std::uint32_t n = u32();
        require(n);
        std::string s(reinterpret_cast<const char*>(data.data() + off), n);
        off += n;
        return s;
    }
};

} // namespace

std::vector<std::byte> encode_collective_envelope(const model::CollectiveEnvelope& env) {
    WireWriter w;
    w.u32(kCtrlWireMagic);
    w.u64(env.step_id);
    w.u32(env.flight_slot);
    w.u8(env.is_hybrid_step ? 1U : 0U);
    w.u32(static_cast<std::uint32_t>(env.replica_commands.size()));
    for (const auto& cmd : env.replica_commands) {
        w.u64(cmd.step_id);
        w.u32(cmd.flight_slot);
        w.u32(cmd.replica_id);
        w.u32(cmd.microbatch_id);
        w.u32(cmd.pp_stage);
        w.u8(static_cast<std::uint8_t>(cmd.mode));
        w.u8(cmd.is_decode_step ? 1U : 0U);
        w.u8(cmd.use_graph ? 1U : 0U);
        w.u32(cmd.graph_bucket_rows);
        w.u8(cmd.split_head_decision ? 1U : 0U);
        w.u32(cmd.verify_width);
        w.u32(cmd.collective.domain_max_tokens);
        w.u32(cmd.collective.verify_width);
        w.u32(cmd.collective.mtp_rounds);
        w.u32(cmd.collective.mtp_max_tokens);
        w.u32(cmd.collective.vocab_slot_cols);
        w.u8(static_cast<std::uint8_t>(cmd.collective.vocab_mode));
        w.u64(cmd.eplb_epoch);
        w.u64(cmd.weight_epoch);
        w.u32(static_cast<std::uint32_t>(cmd.work.size()));
        for (const auto& sw : cmd.work) {
            w.u64(sw.request_id);
            w.u64(sw.seq_id);
            w.u8(static_cast<std::uint8_t>(sw.kind));
            w.u32(sw.token_offset);
            w.u32(sw.token_count);
            w.u32(sw.draft_budget);
            w.u32(sw.table_row);
            w.u64(sw.src_state_offset);
            w.u64(sw.dst_state_offset);
            w.u8(sw.zero_init_state ? 1U : 0U);
            w.u8(sw.sample ? 1U : 0U);
            w.u8(sw.use_gpu_prev_token ? 1U : 0U);
            w.u8(sw.has_grammar_mask ? 1U : 0U);
            w.f32(sw.sampling.temperature);
            w.i32(sw.sampling.top_k);
            w.f32(sw.sampling.top_p);
            w.f32(sw.sampling.min_p);
            w.f32(sw.sampling.presence_penalty);
            w.f32(sw.sampling.frequency_penalty);
            w.f32(sw.sampling.repetition_penalty);
            w.u64(sw.sampling.seed);
            w.u32(sw.sampling.sampling_position);
            w.u8(sw.sampling.ignore_eos ? 1U : 0U);
            w.u32(sw.sampling.min_tokens);
            w.u8(sw.sampling.return_logprobs ? 1U : 0U);
            w.u32(sw.sampling.top_logprobs);
            w.u64(sw.lora_id);
            w.u32(static_cast<std::uint32_t>(sw.input_tokens.size()));
            for (TokenId t : sw.input_tokens) w.i32(t);
            w.u32(static_cast<std::uint32_t>(sw.draft_tokens.size()));
            for (TokenId t : sw.draft_tokens) w.i32(t);
            w.u32(static_cast<std::uint32_t>(sw.grammar_mask.size()));
            for (std::uint32_t m : sw.grammar_mask) w.u32(m);
            w.u32(static_cast<std::uint32_t>(sw.sampling.stop_token_ids.size()));
            for (TokenId st : sw.sampling.stop_token_ids) w.i32(st);
            w.u32(static_cast<std::uint32_t>(sw.multimodal_slices.size()));
            for (const auto& mm : sw.multimodal_slices) {
                w.u64(mm.media_handle);
                w.u64(mm.cache_key.lo);
                w.u64(mm.cache_key.hi);
                w.u32(mm.temporal_index);
                w.u32(mm.token_position);
                w.u32(mm.token_count);
                w.u32(mm.grid_t);
                w.u32(mm.grid_h);
                w.u32(mm.grid_w);
            }
            w.u8(sw.mrope.enabled ? 1U : 0U);
            w.i32(sw.mrope.t_delta);
            w.i32(sw.mrope.h_delta);
            w.i32(sw.mrope.w_delta);
            w.u32(static_cast<std::uint32_t>(sw.ple_token_ids.size()));
            for (TokenId pt : sw.ple_token_ids) w.i32(pt);
        }
        const auto write_patch = [&](const context::ContextStepPatch& cp) {
            w.u32(static_cast<std::uint32_t>(cp.device_page_writes.size()));
            for (const auto& pw : cp.device_page_writes) {
                w.u32(pw.track_id);
                w.u32(pw.table_row);
                w.u32(pw.logical_page);
                w.u32(pw.offset.raw);
            }
            w.u32(static_cast<std::uint32_t>(cp.host_page_writes.size()));
            for (const auto& hw : cp.host_page_writes) {
                w.u32(hw.track_id);
                w.u32(hw.table_row);
                w.u32(hw.logical_page);
                w.u64(hw.host_byte_offset);
            }
            w.u32(static_cast<std::uint32_t>(cp.state_bindings.size()));
            for (const auto& sb : cp.state_bindings) {
                w.u64(sb.seq_id);
                w.u32(sb.table_row);
                w.u64(sb.src_byte_offset);
                w.u64(sb.dst_byte_offset);
                w.u8(sb.zero_init_src ? 1U : 0U);
            }
            w.u32(static_cast<std::uint32_t>(cp.record_ops.size()));
            for (const auto& op : cp.record_ops) {
                w.u8(static_cast<std::uint8_t>(op.kind));
                w.u8(static_cast<std::uint8_t>(op.src_tier));
                w.u8(static_cast<std::uint8_t>(op.dst_tier));
                w.u32(op.track_id);
                w.u64(op.src_byte_offset);
                w.u64(op.dst_byte_offset);
                w.u64(static_cast<std::uint64_t>(op.bytes));
            }
        };
        write_patch(cmd.context_patch);
        w.u32(static_cast<std::uint32_t>(cmd.cp_context_patches.size()));
        for (const auto& ccp : cmd.cp_context_patches) write_patch(ccp);
        w.u32(static_cast<std::uint32_t>(cmd.released_vision_keys.size()));
        for (const auto& vk : cmd.released_vision_keys) {
            w.u64(vk.lo);
            w.u64(vk.hi);
        }
    }
    return std::move(w.buf);
}

model::CollectiveEnvelope decode_collective_envelope(std::span<const std::byte> bytes) {
    WireReader r{bytes, 0};
    if (r.u32() != kCtrlWireMagic) {
        throw std::runtime_error("decode_collective_envelope invalid header");
    }
    model::CollectiveEnvelope env;
    env.step_id        = r.u64();
    env.flight_slot    = r.u32();
    env.is_hybrid_step = r.u8() != 0;
    const std::uint32_t n_cmds = r.u32();
    r.require(n_cmds); // Lower bound sanity before reserve
    env.replica_commands.reserve(n_cmds);
    for (std::uint32_t i = 0; i < n_cmds; ++i) {
        model::StepCommand cmd;
        cmd.step_id                      = r.u64();
        cmd.flight_slot                  = r.u32();
        cmd.replica_id                   = r.u32();
        cmd.microbatch_id                = r.u32();
        cmd.pp_stage                     = r.u32();
        cmd.mode                         = static_cast<model::StepMode>(r.u8());
        cmd.is_decode_step               = r.u8() != 0;
        cmd.use_graph                    = r.u8() != 0;
        cmd.graph_bucket_rows            = r.u32();
        cmd.split_head_decision          = r.u8() != 0;
        cmd.verify_width                 = r.u32();
        cmd.collective.domain_max_tokens = r.u32();
        cmd.collective.verify_width      = r.u32();
        cmd.collective.mtp_rounds        = r.u32();
        cmd.collective.mtp_max_tokens    = r.u32();
        cmd.collective.vocab_slot_cols   = r.u32();
        cmd.collective.vocab_mode        = static_cast<model::VocabMode>(r.u8());
        cmd.eplb_epoch                   = r.u64();
        cmd.weight_epoch                 = r.u64();
        const std::uint32_t n_work       = r.u32();
        r.require(n_work);
        cmd.work.reserve(n_work);
        for (std::uint32_t wi = 0; wi < n_work; ++wi) {
            model::SequenceStepWork sw;
            sw.request_id                  = r.u64();
            sw.seq_id                      = r.u64();
            sw.kind                        = static_cast<model::SequenceWorkKind>(r.u8());
            sw.token_offset                = r.u32();
            sw.token_count                 = r.u32();
            sw.draft_budget                = r.u32();
            sw.table_row                   = r.u32();
            sw.src_state_offset            = r.u64();
            sw.dst_state_offset            = r.u64();
            sw.zero_init_state             = r.u8() != 0;
            sw.sample                      = r.u8() != 0;
            sw.use_gpu_prev_token          = r.u8() != 0;
            sw.has_grammar_mask            = r.u8() != 0;
            sw.sampling.temperature        = r.f32();
            sw.sampling.top_k              = r.i32();
            sw.sampling.top_p              = r.f32();
            sw.sampling.min_p              = r.f32();
            sw.sampling.presence_penalty   = r.f32();
            sw.sampling.frequency_penalty  = r.f32();
            sw.sampling.repetition_penalty = r.f32();
            sw.sampling.seed               = r.u64();
            sw.sampling.sampling_position  = r.u32();
            sw.sampling.ignore_eos         = r.u8() != 0;
            sw.sampling.min_tokens         = r.u32();
            sw.sampling.return_logprobs    = r.u8() != 0;
            sw.sampling.top_logprobs       = r.u32();
            sw.lora_id                     = r.u64();
            const std::uint32_t nin        = r.u32();
            r.require(static_cast<std::size_t>(nin) * 4U);
            sw.input_tokens.resize(nin);
            for (std::uint32_t k = 0; k < nin; ++k) sw.input_tokens[k] = r.i32();
            const std::uint32_t ndraft = r.u32();
            r.require(static_cast<std::size_t>(ndraft) * 4U);
            sw.draft_tokens.resize(ndraft);
            for (std::uint32_t k = 0; k < ndraft; ++k) sw.draft_tokens[k] = r.i32();
            const std::uint32_t nmask = r.u32();
            r.require(static_cast<std::size_t>(nmask) * 4U);
            sw.grammar_mask.resize(nmask);
            for (std::uint32_t k = 0; k < nmask; ++k) sw.grammar_mask[k] = r.u32();
            const std::uint32_t nstop = r.u32();
            r.require(static_cast<std::size_t>(nstop) * 4U);
            sw.sampling.stop_token_ids.resize(nstop);
            for (std::uint32_t k = 0; k < nstop; ++k) sw.sampling.stop_token_ids[k] = r.i32();
            const std::uint32_t nmm = r.u32();
            r.require(static_cast<std::size_t>(nmm) * 48U);
            sw.multimodal_slices.resize(nmm);
            for (std::uint32_t k = 0; k < nmm; ++k) {
                auto& mm          = sw.multimodal_slices[k];
                mm.media_handle   = r.u64();
                mm.cache_key.lo   = r.u64();
                mm.cache_key.hi   = r.u64();
                mm.temporal_index = r.u32();
                mm.token_position = r.u32();
                mm.token_count    = r.u32();
                mm.grid_t         = r.u32();
                mm.grid_h         = r.u32();
                mm.grid_w         = r.u32();
            }
            sw.mrope.enabled = r.u8() != 0;
            sw.mrope.t_delta = r.i32();
            sw.mrope.h_delta = r.i32();
            sw.mrope.w_delta = r.i32();
            const std::uint32_t nple = r.u32();
            r.require(static_cast<std::size_t>(nple) * 4U);
            sw.ple_token_ids.resize(nple);
            for (std::uint32_t k = 0; k < nple; ++k) sw.ple_token_ids[k] = r.i32();
            cmd.work.push_back(std::move(sw));
        }
        const auto read_patch = [&](context::ContextStepPatch& cp) {
            const std::uint32_t ndpw = r.u32();
            r.require(static_cast<std::size_t>(ndpw) * 16U);
            cp.device_page_writes.resize(ndpw);
            for (std::uint32_t k = 0; k < ndpw; ++k) {
                cp.device_page_writes[k].track_id     = r.u32();
                cp.device_page_writes[k].table_row    = r.u32();
                cp.device_page_writes[k].logical_page = r.u32();
                cp.device_page_writes[k].offset.raw   = r.u32();
            }
            const std::uint32_t nhpw = r.u32();
            r.require(static_cast<std::size_t>(nhpw) * 20U);
            cp.host_page_writes.resize(nhpw);
            for (std::uint32_t k = 0; k < nhpw; ++k) {
                cp.host_page_writes[k].track_id         = r.u32();
                cp.host_page_writes[k].table_row        = r.u32();
                cp.host_page_writes[k].logical_page     = r.u32();
                cp.host_page_writes[k].host_byte_offset = r.u64();
            }
            const std::uint32_t nsb = r.u32();
            r.require(static_cast<std::size_t>(nsb) * 29U);
            cp.state_bindings.resize(nsb);
            for (std::uint32_t k = 0; k < nsb; ++k) {
                cp.state_bindings[k].seq_id          = r.u64();
                cp.state_bindings[k].table_row       = r.u32();
                cp.state_bindings[k].src_byte_offset = r.u64();
                cp.state_bindings[k].dst_byte_offset = r.u64();
                cp.state_bindings[k].zero_init_src   = r.u8() != 0;
            }
            const std::uint32_t nop = r.u32();
            r.require(static_cast<std::size_t>(nop) * 31U);
            cp.record_ops.resize(nop);
            for (std::uint32_t k = 0; k < nop; ++k) {
                cp.record_ops[k].kind            = static_cast<context::RecordOp::Kind>(r.u8());
                cp.record_ops[k].src_tier        = static_cast<context::StorageTier>(r.u8());
                cp.record_ops[k].dst_tier        = static_cast<context::StorageTier>(r.u8());
                cp.record_ops[k].track_id        = r.u32();
                cp.record_ops[k].src_byte_offset = r.u64();
                cp.record_ops[k].dst_byte_offset = r.u64();
                cp.record_ops[k].bytes           = static_cast<std::size_t>(r.u64());
            }
        };
        read_patch(cmd.context_patch);
        const std::uint32_t nccp = r.u32();
        r.require(static_cast<std::size_t>(nccp) * 16U);
        cmd.cp_context_patches.resize(nccp);
        for (std::uint32_t k = 0; k < nccp; ++k) read_patch(cmd.cp_context_patches[k]);
        const std::uint32_t nrvk = r.u32();
        r.require(static_cast<std::size_t>(nrvk) * 16U);
        cmd.released_vision_keys.resize(nrvk);
        for (std::uint32_t k = 0; k < nrvk; ++k) {
            cmd.released_vision_keys[k].lo = r.u64();
            cmd.released_vision_keys[k].hi = r.u64();
        }
        env.replica_commands.push_back(std::move(cmd));
    }
    return env;
}

std::vector<std::byte> encode_step_outcome(const model::StepOutcome& outcome) {
    WireWriter w;
    w.u32(kCtrlWireMagic);
    w.u64(outcome.step_id);
    w.u32(outcome.flight_slot);
    w.u32(outcome.replica_id);
    w.u64(outcome.completed_ns);
    w.u8(outcome.tokens_ready ? 1U : 0U);
    w.u8(outcome.device_retired ? 1U : 0U);
    w.u64(outcome.completed_epochs.compute_epoch);
    w.u64(outcome.completed_epochs.pipeline_epoch);
    w.u64(outcome.completed_epochs.transfer_epoch);
    w.str(outcome.error);
    w.u32(static_cast<std::uint32_t>(outcome.outputs.size()));
    for (const auto& so : outcome.outputs) {
        w.u64(so.request_id);
        w.u64(so.seq_id);
        w.u32(so.proposed_drafts);
        w.u32(so.accepted_drafts);
        w.u8(so.hit_eos ? 1U : 0U);
        w.u8(so.sampled_logprob.has_value() ? 1U : 0U);
        if (so.sampled_logprob) w.f32(*so.sampled_logprob);
        w.u8(so.target_top1_prob.has_value() ? 1U : 0U);
        if (so.target_top1_prob) w.f32(*so.target_top1_prob);
        w.u32(static_cast<std::uint32_t>(so.generated_tokens.size()));
        for (TokenId t : so.generated_tokens) w.i32(t);
        w.u32(static_cast<std::uint32_t>(so.top_logprobs.size()));
        for (const auto& [tid, lp] : so.top_logprobs) {
            w.i32(tid);
            w.f32(lp);
        }
        w.u32(static_cast<std::uint32_t>(so.token_logprobs.size()));
        for (const auto& tl : so.token_logprobs) {
            w.i32(tl.token_id);
            w.f32(tl.logprob);
            w.u32(static_cast<std::uint32_t>(tl.top_logprobs.size()));
            for (const auto& [tid, lp] : tl.top_logprobs) {
                w.i32(tid);
                w.f32(lp);
            }
        }
    }
    return std::move(w.buf);
}

model::StepOutcome decode_step_outcome(std::span<const std::byte> bytes) {
    WireReader r{bytes, 0};
    if (r.u32() != kCtrlWireMagic) {
        throw std::runtime_error("decode_step_outcome invalid header");
    }
    model::StepOutcome out;
    out.step_id                         = r.u64();
    out.flight_slot                     = r.u32();
    out.replica_id                      = r.u32();
    out.completed_ns                    = r.u64();
    out.tokens_ready                    = r.u8() != 0;
    out.device_retired                  = r.u8() != 0;
    out.completed_epochs.compute_epoch  = r.u64();
    out.completed_epochs.pipeline_epoch = r.u64();
    out.completed_epochs.transfer_epoch = r.u64();
    out.error                           = r.str();
    const std::uint32_t n_out           = r.u32();
    r.require(n_out);
    out.outputs.reserve(n_out);
    for (std::uint32_t i = 0; i < n_out; ++i) {
        model::SequenceStepOutput so;
        so.request_id      = r.u64();
        so.seq_id          = r.u64();
        so.proposed_drafts = r.u32();
        so.accepted_drafts = r.u32();
        so.hit_eos         = r.u8() != 0;
        if (r.u8() != 0) so.sampled_logprob = r.f32();
        if (r.u8() != 0) so.target_top1_prob = r.f32();
        const std::uint32_t ntok = r.u32();
        r.require(static_cast<std::size_t>(ntok) * 4U);
        so.generated_tokens.resize(ntok);
        for (std::uint32_t k = 0; k < ntok; ++k) so.generated_tokens[k] = r.i32();
        const std::uint32_t ntlp = r.u32();
        r.require(static_cast<std::size_t>(ntlp) * 8U);
        so.top_logprobs.resize(ntlp);
        for (std::uint32_t k = 0; k < ntlp; ++k) {
            const TokenId tid  = r.i32();
            const float lp     = r.f32();
            so.top_logprobs[k] = {tid, lp};
        }
        const std::uint32_t ntl = r.u32();
        r.require(static_cast<std::size_t>(ntl) * 12U);
        so.token_logprobs.resize(ntl);
        for (std::uint32_t j = 0; j < ntl; ++j) {
            auto& tl     = so.token_logprobs[j];
            tl.token_id  = r.i32();
            tl.logprob   = r.f32();
            const std::uint32_t ntop = r.u32();
            r.require(static_cast<std::size_t>(ntop) * 8U);
            tl.top_logprobs.resize(ntop);
            for (std::uint32_t k = 0; k < ntop; ++k) {
                const TokenId tid  = r.i32();
                const float lp     = r.f32();
                tl.top_logprobs[k] = {tid, lp};
            }
        }
        out.outputs.push_back(std::move(so));
    }
    return out;
}

std::vector<std::byte> encode_decision_needed(const model::DecisionNeeded& dn) {
    WireWriter w;
    w.u32(kCtrlWireMagic);
    w.u64(dn.step_id);
    w.u32(dn.flight_slot);
    w.u32(dn.replica_id);
    w.u8(static_cast<std::uint8_t>(dn.stage));
    w.u32(static_cast<std::uint32_t>(dn.requests.size()));
    for (const auto& req : dn.requests) {
        w.u64(req.request_id);
        w.u64(req.seq_id);
        w.u32(static_cast<std::uint32_t>(req.proposed_drafts.size()));
        for (TokenId t : req.proposed_drafts) w.i32(t);
    }
    return std::move(w.buf);
}

model::DecisionNeeded decode_decision_needed(std::span<const std::byte> bytes) {
    WireReader r{bytes, 0};
    if (r.u32() != kCtrlWireMagic) {
        throw std::runtime_error("decode_decision_needed invalid header");
    }
    model::DecisionNeeded dn{};
    dn.step_id     = r.u64();
    dn.flight_slot = r.u32();
    dn.replica_id  = r.u32();
    dn.stage       = static_cast<model::DecisionStage>(r.u8());
    const std::uint32_t n_req = r.u32();
    r.require(static_cast<std::size_t>(n_req) * 20U);
    dn.requests.reserve(n_req);
    for (std::uint32_t i = 0; i < n_req; ++i) {
        model::SequenceDecisionRequest req{};
        req.request_id = r.u64();
        req.seq_id     = r.u64();
        const std::uint32_t n_d = r.u32();
        r.require(static_cast<std::size_t>(n_d) * 4U);
        req.proposed_drafts.resize(n_d);
        for (std::uint32_t k = 0; k < n_d; ++k) req.proposed_drafts[k] = r.i32();
        dn.requests.push_back(std::move(req));
    }
    return dn;
}

std::vector<std::byte> encode_decision_batch(const model::DecisionBatch& batch) {
    WireWriter w;
    w.u32(kCtrlWireMagic);
    w.u64(batch.step_id);
    w.u32(batch.flight_slot);
    w.u32(batch.replica_id);
    w.u8(static_cast<std::uint8_t>(batch.stage));
    w.u8(batch.abort_discard ? 1U : 0U);
    w.u32(static_cast<std::uint32_t>(batch.inputs.size()));
    for (const auto& inp : batch.inputs) {
        w.u64(inp.request_id);
        w.u64(inp.seq_id);
        w.u8(inp.mask_active ? 1U : 0U);
        w.u8(inp.dead_end ? 1U : 0U);
        w.u32(static_cast<std::uint32_t>(inp.approved_drafts.size()));
        for (TokenId t : inp.approved_drafts) w.i32(t);
        w.u32(static_cast<std::uint32_t>(inp.grammar_mask.size()));
        for (std::uint32_t m : inp.grammar_mask) w.u32(m);
    }
    return std::move(w.buf);
}

model::DecisionBatch decode_decision_batch(std::span<const std::byte> bytes) {
    WireReader r{bytes, 0};
    if (r.u32() != kCtrlWireMagic) {
        throw std::runtime_error("decode_decision_batch invalid header");
    }
    model::DecisionBatch batch{};
    batch.step_id     = r.u64();
    batch.flight_slot = r.u32();
    batch.replica_id  = r.u32();
    batch.stage         = static_cast<model::DecisionStage>(r.u8());
    batch.abort_discard = r.u8() != 0;
    const std::uint32_t n_inp = r.u32();
    r.require(static_cast<std::size_t>(n_inp) * 26U);
    batch.inputs.reserve(n_inp);
    for (std::uint32_t i = 0; i < n_inp; ++i) {
        model::SequenceDecisionInput inp{};
        inp.request_id  = r.u64();
        inp.seq_id      = r.u64();
        inp.mask_active = r.u8() != 0;
        inp.dead_end    = r.u8() != 0;
        const std::uint32_t n_ad = r.u32();
        r.require(static_cast<std::size_t>(n_ad) * 4U);
        inp.approved_drafts.resize(n_ad);
        for (std::uint32_t k = 0; k < n_ad; ++k) inp.approved_drafts[k] = r.i32();
        const std::uint32_t n_gm = r.u32();
        r.require(static_cast<std::size_t>(n_gm) * 4U);
        inp.grammar_mask.resize(n_gm);
        for (std::uint32_t k = 0; k < n_gm; ++k) inp.grammar_mask[k] = r.u32();
        batch.inputs.push_back(std::move(inp));
    }
    return batch;
}

} // namespace ninfer::engine
