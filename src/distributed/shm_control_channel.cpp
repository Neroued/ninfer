#include "distributed/shm_control_channel.h"

#include "core/posix_eventfd.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace ninfer::distributed {
namespace {

constexpr std::uint32_t kShmRingMagic     = 0x4E53484DU; // "NSHM"
constexpr std::uint32_t kShmSlabMagic     = 0x4E534C42U; // "NSLB"
constexpr std::uint32_t kShmVersion       = 1U;
constexpr std::uint32_t kWrapSentinel     = 0xFFFFFFFFU;
constexpr std::uint8_t kFlagBroadcastRef  = 0x01U;

[[noreturn]] void throw_sys(const char* op) {
    throw std::system_error(errno, std::generic_category(), op);
}

std::size_t round_up_pow2(std::size_t n) {
    if (n < 4096U) return 4096U;
    std::size_t p = 4096U;
    while (p < n && p < (std::size_t(1) << 30)) p <<= 1;
    return p;
}

constexpr std::size_t align16(std::size_t n) noexcept { return (n + 15U) & ~std::size_t(15U); }
constexpr std::size_t align64(std::size_t n) noexcept { return (n + 63U) & ~std::size_t(63U); }

struct alignas(64) ShmRingHeader {
    std::uint32_t magic   = kShmRingMagic;
    std::uint32_t version = kShmVersion;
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

std::size_t total_ring_shm_bytes(std::size_t ring_cap) noexcept {
    return align64(sizeof(ShmRingHeader)) + 2U * ring_cap;
}

std::size_t total_slab_shm_bytes(std::uint32_t slots, std::uint32_t max_bytes) noexcept {
    const std::size_t stride = align64(sizeof(BroadcastSlotHeader) + max_bytes);
    return align64(sizeof(BroadcastSlabHeader)) + std::size_t(slots) * stride;
}

int create_memfd(const char* name, std::size_t bytes) {
    const int fd = ::memfd_create(name, MFD_CLOEXEC);
    if (fd < 0) throw_sys("memfd_create");
    if (::ftruncate(fd, static_cast<off_t>(bytes)) < 0) {
        const int err = errno;
        ::close(fd);
        throw std::system_error(err, std::generic_category(), "ftruncate memfd");
    }
    return fd;
}

std::string normalize_shm_name(std::string_view name) {
    if (name.empty()) throw std::invalid_argument("SHM name must not be empty");
    if (name.front() == '/') return std::string(name);
    return "/" + std::string(name);
}

bool fd_is_hup(int fd) noexcept {
    if (fd < 0) return false;
    pollfd pfd{};
    pfd.fd     = fd;
    pfd.events = POLLHUP | POLLERR | POLLRDHUP;
    const int rc = ::poll(&pfd, 1, 0);
    if (rc <= 0) return false;
    return (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP | POLLNVAL)) != 0;
}

struct ScmMetaPayload {
    std::size_t ring_capacity_bytes   = 0;
    std::uint32_t broadcast_slots     = 0;
    std::uint32_t max_broadcast_bytes = 0;
    std::uint8_t has_slab             = 0;
};

} // namespace

void close_shm_transfer_fds(ShmTransferFds& fds) noexcept {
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

void send_shm_transfer_fds(int unix_sock_fd, const ShmTransferFds& fds) {
    if (unix_sock_fd < 0 || fds.ring_fd < 0 || fds.c2w_efd < 0 || fds.w2c_efd < 0 ||
        fds.liveness_fd < 0)
        throw std::invalid_argument("send_shm_transfer_fds: invalid descriptor");
    ScmMetaPayload meta{fds.ring_capacity_bytes, fds.broadcast_slots, fds.max_broadcast_bytes,
                        fds.slab_fd >= 0 ? std::uint8_t(1) : std::uint8_t(0)};
    std::array<int, 5> send_list{};
    int count = 0;
    send_list[count++] = fds.ring_fd;
    send_list[count++] = fds.c2w_efd;
    send_list[count++] = fds.w2c_efd;
    send_list[count++] = fds.liveness_fd;
    if (fds.slab_fd >= 0) send_list[count++] = fds.slab_fd;

    iovec iov{};
    iov.iov_base = &meta;
    iov.iov_len  = sizeof(meta);

    alignas(cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * 5)]{};
    msghdr msg{};
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = cmsg_buf;
    msg.msg_controllen = CMSG_SPACE(sizeof(int) * static_cast<std::size_t>(count));

    cmsghdr* cmsg    = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type  = SCM_RIGHTS;
    cmsg->cmsg_len   = CMSG_LEN(sizeof(int) * static_cast<std::size_t>(count));
    std::memcpy(CMSG_DATA(cmsg), send_list.data(), sizeof(int) * static_cast<std::size_t>(count));

    for (;;) {
        const ssize_t rc = ::sendmsg(unix_sock_fd, &msg, MSG_NOSIGNAL);
        if (rc == static_cast<ssize_t>(sizeof(meta))) return;
        if (rc < 0 && errno == EINTR) continue;
        throw_sys("sendmsg(SCM_RIGHTS)");
    }
}

ShmTransferFds recv_shm_transfer_fds(int unix_sock_fd) {
    if (unix_sock_fd < 0) throw std::invalid_argument("recv_shm_transfer_fds: invalid socket");
    ScmMetaPayload meta{};
    iovec iov{};
    iov.iov_base = &meta;
    iov.iov_len  = sizeof(meta);

    alignas(cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * 5)]{};
    msghdr msg{};
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);

    for (;;) {
        const ssize_t rc = ::recvmsg(unix_sock_fd, &msg, MSG_CMSG_CLOEXEC);
        if (rc == static_cast<ssize_t>(sizeof(meta))) break;
        if (rc == 0) throw std::runtime_error("recvmsg(SCM_RIGHTS): peer closed socket");
        if (rc < 0 && errno == EINTR) continue;
        throw_sys("recvmsg(SCM_RIGHTS)");
    }

    const int expected = meta.has_slab ? 5 : 4;
    std::array<int, 5> got{-1, -1, -1, -1, -1};
    int found = 0;
    for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            const std::size_t data_bytes = cmsg->cmsg_len - CMSG_LEN(0);
            const int n                  = static_cast<int>(data_bytes / sizeof(int));
            const int copy_n             = std::min(n, 5 - found);
            std::memcpy(got.data() + found, CMSG_DATA(cmsg),
                        sizeof(int) * static_cast<std::size_t>(copy_n));
            found += copy_n;
        }
    }
    if (found < expected) {
        for (int i = 0; i < found; ++i)
            if (got[i] >= 0) ::close(got[i]);
        throw std::runtime_error("recvmsg(SCM_RIGHTS): received fewer descriptors than expected");
    }

    ShmTransferFds out;
    out.ring_fd             = got[0];
    out.c2w_efd             = got[1];
    out.w2c_efd             = got[2];
    out.liveness_fd         = got[3];
    out.slab_fd             = meta.has_slab ? got[4] : -1;
    out.ring_capacity_bytes = meta.ring_capacity_bytes;
    out.broadcast_slots     = meta.broadcast_slots;
    out.max_broadcast_bytes = meta.max_broadcast_bytes;
    return out;
}

struct ShmControlChannel::Impl {
    ShmEndpointRole role = ShmEndpointRole::Coordinator;
    int ring_fd          = -1;
    int slab_fd          = -1;
    int send_efd         = -1;
    int recv_efd         = -1;
    int liveness_fd      = -1;
    int epoll_fd         = -1;

    void* ring_map       = MAP_FAILED;
    std::size_t ring_map_bytes = 0;
    void* slab_map       = MAP_FAILED;
    std::size_t slab_map_bytes = 0;

    ShmRingHeader* hdr        = nullptr;
    std::byte* out_ring       = nullptr;
    std::byte* in_ring        = nullptr;
    std::atomic<std::uint64_t>* out_write = nullptr;
    std::atomic<std::uint64_t>* out_read  = nullptr;
    std::atomic<std::uint32_t>* peer_sleeping = nullptr;
    std::atomic<std::uint64_t>* in_write  = nullptr;
    std::atomic<std::uint64_t>* in_read   = nullptr;
    std::atomic<std::uint32_t>* my_sleeping = nullptr;

    std::string named_shm_unlink;
    mutable bool peer_dead = false;
    mutable std::string peer_error_str;
    std::atomic<std::uint64_t> doorbell_writes_count{0};
    bool closed = false;

    void init_pointers() {
        hdr = static_cast<ShmRingHeader*>(ring_map);
        if (hdr->magic != kShmRingMagic || hdr->version != kShmVersion || hdr->capacity < 4096U)
            throw std::runtime_error("ShmControlChannel: corrupt shared ring header");
        const std::size_t cap = static_cast<std::size_t>(hdr->capacity);
        auto* base            = static_cast<std::byte*>(ring_map) + align64(sizeof(ShmRingHeader));
        auto* c2w_base        = base;
        auto* w2c_base        = base + cap;
        if (role == ShmEndpointRole::Coordinator) {
            out_ring      = c2w_base;
            in_ring       = w2c_base;
            out_write     = &hdr->c2w_write;
            out_read      = &hdr->c2w_read;
            peer_sleeping = &hdr->worker_sleeping;
            in_write      = &hdr->w2c_write;
            in_read       = &hdr->w2c_read;
            my_sleeping   = &hdr->coord_sleeping;
            hdr->coord_pid.store(::getpid(), std::memory_order_release);
        } else {
            out_ring      = w2c_base;
            in_ring       = c2w_base;
            out_write     = &hdr->w2c_write;
            out_read      = &hdr->w2c_read;
            peer_sleeping = &hdr->coord_sleeping;
            in_write      = &hdr->c2w_write;
            in_read       = &hdr->c2w_read;
            my_sleeping   = &hdr->worker_sleeping;
            hdr->worker_pid.store(::getpid(), std::memory_order_release);
        }
    }

    void init_epoll() {
        epoll_fd = ::epoll_create1(EPOLL_CLOEXEC);
        if (epoll_fd < 0) throw_sys("epoll_create1(shm)");
        if (recv_efd >= 0) {
            epoll_event ev{};
            ev.events   = EPOLLIN;
            ev.data.u64 = 1;
            if (::epoll_ctl(epoll_fd, EPOLL_CTL_ADD, recv_efd, &ev) < 0)
                throw_sys("epoll_ctl add recv_efd");
        }
        if (liveness_fd >= 0) {
            epoll_event ev{};
            ev.events   = EPOLLIN | EPOLLHUP | EPOLLRDHUP | EPOLLERR;
            ev.data.u64 = 2;
            if (::epoll_ctl(epoll_fd, EPOLL_CTL_ADD, liveness_fd, &ev) < 0)
                throw_sys("epoll_ctl add liveness_fd");
        }
    }

    void check_liveness_nonblocking() const noexcept {
        if (peer_dead) return;
        const std::uint32_t peer_bit = (role == ShmEndpointRole::Coordinator) ? 2U : 1U;
        if (hdr && (hdr->closed_flags.load(std::memory_order_acquire) & peer_bit)) {
            peer_dead      = true;
            peer_error_str = "peer closed SHM control channel";
            return;
        }
        if (liveness_fd >= 0 && fd_is_hup(liveness_fd)) {
            peer_dead      = true;
            peer_error_str = "peer process disconnected (SIGKILL/exit detected via liveness fd)";
            return;
        }
        if (liveness_fd < 0 && hdr) {
            const std::int32_t pid =
                (role == ShmEndpointRole::Coordinator)
                    ? hdr->worker_pid.load(std::memory_order_acquire)
                    : hdr->coord_pid.load(std::memory_order_acquire);
            if (pid > 0 && ::kill(pid, 0) < 0 && errno == ESRCH) {
                peer_dead      = true;
                peer_error_str = "peer process exited (ESRCH)";
            }
        }
    }

    bool write_record(std::uint8_t kind, std::uint8_t flags, std::uint64_t epoch,
                      std::span<const std::byte> head_bytes,
                      std::span<const std::byte> tail_bytes,
                      bool defer_doorbell = false) {
        if (closed || !hdr || peer_dead) return false;
        const std::uint32_t peer_bit = (role == ShmEndpointRole::Coordinator) ? 2U : 1U;
        if (hdr->closed_flags.load(std::memory_order_relaxed) & peer_bit) {
            peer_dead      = true;
            peer_error_str = "peer closed SHM control channel";
            return false;
        }

        const std::size_t payload_len = head_bytes.size() + tail_bytes.size();
        const std::size_t cap         = static_cast<std::size_t>(hdr->capacity);
        const std::size_t rec_bytes   = align16(sizeof(RingRecordHeader) + payload_len);
        if (rec_bytes > cap - 16U)
            throw std::invalid_argument("ShmControlChannel message exceeds ring capacity");

        const std::uint64_t w = out_write->load(std::memory_order_relaxed);
        const std::uint64_t r = out_read->load(std::memory_order_acquire);
        const std::size_t avail = cap - static_cast<std::size_t>(w - r);
        const std::size_t off   = static_cast<std::size_t>(w & (cap - 1U));
        const std::size_t tail  = cap - off;

        const bool wrap           = tail < rec_bytes;
        const std::size_t advance = wrap ? (tail + rec_bytes) : rec_bytes;
        if (avail < advance) return false;

        std::size_t dst_off = off;
        if (wrap) {
            RingRecordHeader sentinel{};
            sentinel.payload_len = kWrapSentinel;
            std::memcpy(out_ring + off, &sentinel, sizeof(sentinel));
            dst_off = 0;
        }

        RingRecordHeader rh{};
        rh.payload_len = static_cast<std::uint32_t>(payload_len);
        rh.kind        = kind;
        rh.flags       = flags;
        rh.epoch       = epoch;
        std::memcpy(out_ring + dst_off, &rh, sizeof(rh));
        std::size_t p_off = dst_off + sizeof(rh);
        if (!head_bytes.empty()) {
            std::memcpy(out_ring + p_off, head_bytes.data(), head_bytes.size());
            p_off += head_bytes.size();
        }
        if (!tail_bytes.empty()) {
            std::memcpy(out_ring + p_off, tail_bytes.data(), tail_bytes.size());
        }

        out_write->store(w + advance, std::memory_order_release);
        if (!defer_doorbell) {
            // Dekker/futex fence: only ring eventfd if peer has entered or is entering sleep!
            std::atomic_thread_fence(std::memory_order_seq_cst);
            if (send_efd >= 0 && peer_sleeping->load(std::memory_order_relaxed) != 0U) {
                posix::signal_eventfd(send_efd);
                doorbell_writes_count.fetch_add(1U, std::memory_order_relaxed);
            }
        }
        return true;
    }

    struct RawRecord {
        std::uint8_t kind   = 0;
        std::uint8_t flags  = 0;
        std::uint64_t epoch = 0;
        wire::Bytes payload;
    };

    std::optional<RawRecord> read_record() {
        if (closed || !hdr) return std::nullopt;
        const std::size_t cap = static_cast<std::size_t>(hdr->capacity);
        std::uint64_t r       = in_read->load(std::memory_order_relaxed);
        const std::uint64_t w = in_write->load(std::memory_order_acquire);
        if (r == w) {
            return std::nullopt;
        }
        std::size_t off = static_cast<std::size_t>(r & (cap - 1U));
        RingRecordHeader rh{};
        std::memcpy(&rh, in_ring + off, sizeof(rh));
        if (rh.payload_len == kWrapSentinel) {
            r += (cap - off);
            in_read->store(r, std::memory_order_release);
            if (r == w) return std::nullopt;
            off = 0;
            std::memcpy(&rh, in_ring, sizeof(rh));
        }
        RawRecord out;
        out.kind  = rh.kind;
        out.flags = rh.flags;
        out.epoch = rh.epoch;
        out.payload.resize(rh.payload_len);
        if (rh.payload_len > 0)
            std::memcpy(out.payload.data(), in_ring + off + sizeof(rh), rh.payload_len);
        const std::size_t rec_bytes = align16(sizeof(RingRecordHeader) + rh.payload_len);
        in_read->store(r + rec_bytes, std::memory_order_release);
        return out;
    }

    void cleanup() noexcept {
        if (!closed && hdr) {
            const std::uint32_t my_bit = (role == ShmEndpointRole::Coordinator) ? 1U : 2U;
            hdr->closed_flags.fetch_or(my_bit, std::memory_order_release);
            if (send_efd >= 0) posix::signal_eventfd(send_efd);
        }
        closed = true;
        if (ring_map != MAP_FAILED) {
            ::munmap(ring_map, ring_map_bytes);
            ring_map = MAP_FAILED;
        }
        if (slab_map != MAP_FAILED) {
            ::munmap(slab_map, slab_map_bytes);
            slab_map = MAP_FAILED;
        }
        hdr = nullptr;
        const auto close_one = [](int& fd) {
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
        };
        close_one(epoll_fd);
        close_one(ring_fd);
        close_one(slab_fd);
        close_one(send_efd);
        close_one(recv_efd);
        close_one(liveness_fd);
        if (!named_shm_unlink.empty()) {
            (void)::shm_unlink(named_shm_unlink.c_str());
            named_shm_unlink.clear();
        }
    }

    ~Impl() { cleanup(); }
};

ShmControlChannel::ShmControlChannel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ShmControlChannel::~ShmControlChannel() = default;

std::pair<std::unique_ptr<ShmControlChannel>, ShmTransferFds>
ShmControlChannel::create_coordinator_endpoint(ShmChannelOptions options, int shared_slab_fd) {
    const std::size_t cap   = round_up_pow2(options.ring_capacity_bytes);
    const std::size_t bytes = total_ring_shm_bytes(cap);

    int ring_fd  = -1;
    int c2w_efd  = -1;
    int w2c_efd  = -1;
    int sp[2]    = {-1, -1};
    int slab_dup = -1;

    try {
        ring_fd = create_memfd("ninfer_ctrl_ring", bytes);
        c2w_efd = posix::create_eventfd("shm_c2w_efd");
        w2c_efd = posix::create_eventfd("shm_w2c_efd");
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, sp) < 0)
            throw_sys("socketpair(shm_liveness)");
        if (shared_slab_fd >= 0) {
            slab_dup = ::fcntl(shared_slab_fd, F_DUPFD_CLOEXEC, 0);
            if (slab_dup < 0) throw_sys("fcntl(F_DUPFD_CLOEXEC slab)");
        }

        void* map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd, 0);
        if (map == MAP_FAILED) throw_sys("mmap(shm_ring)");
        std::memset(map, 0, align64(sizeof(ShmRingHeader)));
        auto* hdr     = new (map) ShmRingHeader();
        hdr->capacity = cap;

        auto impl            = std::make_unique<Impl>();
        impl->role           = ShmEndpointRole::Coordinator;
        impl->ring_fd        = ring_fd;
        impl->ring_map       = map;
        impl->ring_map_bytes = bytes;
        impl->send_efd       = c2w_efd;
        impl->recv_efd       = w2c_efd;
        impl->liveness_fd    = sp[0];
        impl->init_pointers();
        impl->init_epoll();

        // Duplicate descriptors for the worker side so Coordinator keeps independent ownership.
        ShmTransferFds peer;
        peer.ring_fd = ::fcntl(ring_fd, F_DUPFD_CLOEXEC, 0);
        peer.c2w_efd = ::fcntl(c2w_efd, F_DUPFD_CLOEXEC, 0);
        peer.w2c_efd = ::fcntl(w2c_efd, F_DUPFD_CLOEXEC, 0);
        if (peer.ring_fd < 0 || peer.c2w_efd < 0 || peer.w2c_efd < 0) {
            close_shm_transfer_fds(peer);
            if (sp[1] >= 0) ::close(sp[1]);
            if (slab_dup >= 0) ::close(slab_dup);
            throw_sys("fcntl(F_DUPFD_CLOEXEC peer)");
        }
        peer.liveness_fd         = sp[1];
        peer.slab_fd             = slab_dup;
        peer.ring_capacity_bytes = cap;
        peer.broadcast_slots     = options.broadcast_slots;
        peer.max_broadcast_bytes = options.max_broadcast_bytes;

        return {std::unique_ptr<ShmControlChannel>(new ShmControlChannel(std::move(impl))), peer};
    } catch (...) {
        if (ring_fd >= 0) ::close(ring_fd);
        if (c2w_efd >= 0) ::close(c2w_efd);
        if (w2c_efd >= 0) ::close(w2c_efd);
        if (sp[0] >= 0) ::close(sp[0]);
        if (sp[1] >= 0) ::close(sp[1]);
        if (slab_dup >= 0) ::close(slab_dup);
        throw;
    }
}

std::unique_ptr<ShmControlChannel> ShmControlChannel::attach_worker_endpoint(ShmTransferFds fds) {
    if (fds.ring_fd < 0) throw std::invalid_argument("attach_worker_endpoint: invalid ring_fd");
    auto impl = std::make_unique<Impl>();
    try {
        struct stat st{};
        if (::fstat(fds.ring_fd, &st) < 0) throw_sys("fstat(shm_ring)");
        const std::size_t ring_bytes = static_cast<std::size_t>(st.st_size);
        void* ring_map =
            ::mmap(nullptr, ring_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fds.ring_fd, 0);
        if (ring_map == MAP_FAILED) throw_sys("mmap(worker shm_ring)");

        impl->role           = ShmEndpointRole::Worker;
        impl->ring_fd        = fds.ring_fd;
        fds.ring_fd          = -1;
        impl->ring_map       = ring_map;
        impl->ring_map_bytes = ring_bytes;
        impl->send_efd       = fds.w2c_efd;
        fds.w2c_efd          = -1;
        impl->recv_efd       = fds.c2w_efd;
        fds.c2w_efd          = -1;
        impl->liveness_fd    = fds.liveness_fd;
        fds.liveness_fd      = -1;

        if (fds.slab_fd >= 0) {
            struct stat sst{};
            if (::fstat(fds.slab_fd, &sst) < 0) throw_sys("fstat(shm_slab)");
            const std::size_t slab_bytes = static_cast<std::size_t>(sst.st_size);
            void* smap = ::mmap(nullptr, slab_bytes, PROT_READ, MAP_SHARED, fds.slab_fd, 0);
            if (smap == MAP_FAILED) throw_sys("mmap(worker shm_slab)");
            impl->slab_fd        = fds.slab_fd;
            fds.slab_fd          = -1;
            impl->slab_map       = smap;
            impl->slab_map_bytes = slab_bytes;
        }
        impl->init_pointers();
        impl->init_epoll();
        return std::unique_ptr<ShmControlChannel>(new ShmControlChannel(std::move(impl)));
    } catch (...) {
        close_shm_transfer_fds(fds);
        throw;
    }
}

ShmControlChannel::Pair ShmControlChannel::create_pair(ShmChannelOptions options) {
    auto [coord, fds] = create_coordinator_endpoint(options, -1);
    auto worker       = attach_worker_endpoint(fds);
    return {std::move(coord), std::move(worker)};
}

std::unique_ptr<ShmControlChannel>
ShmControlChannel::create_named_coordinator(std::string_view shm_name, ShmChannelOptions options) {
    const std::string norm  = normalize_shm_name(shm_name);
    const std::size_t cap   = round_up_pow2(options.ring_capacity_bytes);
    const std::size_t bytes = total_ring_shm_bytes(cap);
    (void)::shm_unlink(norm.c_str());
    const int fd = ::shm_open(norm.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) throw_sys("shm_open(create)");
    try {
        if (::ftruncate(fd, static_cast<off_t>(bytes)) < 0) throw_sys("ftruncate(named shm)");
        void* map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) throw_sys("mmap(named shm)");
        std::memset(map, 0, align64(sizeof(ShmRingHeader)));
        auto* hdr     = new (map) ShmRingHeader();
        hdr->capacity = cap;

        auto impl              = std::make_unique<Impl>();
        impl->role             = ShmEndpointRole::Coordinator;
        impl->ring_fd          = fd;
        impl->ring_map         = map;
        impl->ring_map_bytes   = bytes;
        impl->named_shm_unlink = norm;
        impl->init_pointers();
        impl->init_epoll();
        return std::unique_ptr<ShmControlChannel>(new ShmControlChannel(std::move(impl)));
    } catch (...) {
        ::close(fd);
        (void)::shm_unlink(norm.c_str());
        throw;
    }
}

std::unique_ptr<ShmControlChannel>
ShmControlChannel::attach_named_worker(std::string_view shm_name, bool unlink_on_attach) {
    const std::string norm = normalize_shm_name(shm_name);
    const int fd           = ::shm_open(norm.c_str(), O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) throw_sys("shm_open(attach)");
    try {
        struct stat st{};
        if (::fstat(fd, &st) < 0) throw_sys("fstat(named shm)");
        const std::size_t bytes = static_cast<std::size_t>(st.st_size);
        void* map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) throw_sys("mmap(named shm worker)");
        if (unlink_on_attach) (void)::shm_unlink(norm.c_str());

        auto impl            = std::make_unique<Impl>();
        impl->role           = ShmEndpointRole::Worker;
        impl->ring_fd        = fd;
        impl->ring_map       = map;
        impl->ring_map_bytes = bytes;
        impl->init_pointers();
        impl->init_epoll();
        return std::unique_ptr<ShmControlChannel>(new ShmControlChannel(std::move(impl)));
    } catch (...) {
        ::close(fd);
        throw;
    }
}

bool ShmControlChannel::try_send(wire::Kind kind, std::uint64_t epoch,
                                 std::span<const std::byte> payload, Traffic) {
    return impl_->write_record(static_cast<std::uint8_t>(kind), 0U, epoch, payload, {});
}

bool ShmControlChannel::try_send_broadcast_ref(std::uint64_t epoch, std::uint64_t step_seq,
                                               std::uint32_t slab_slot, std::uint32_t shared_len,
                                               std::span<const std::byte> rank_delta,
                                               bool defer_doorbell) {
    const BroadcastRefPayload ref{step_seq, slab_slot, shared_len};
    const auto ref_span =
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(&ref), sizeof(ref));
    return impl_->write_record(static_cast<std::uint8_t>(wire::Kind::Submit), kFlagBroadcastRef,
                               epoch, ref_span, rank_delta, defer_doorbell);
}

void ShmControlChannel::ring_doorbell_if_sleeping() noexcept {
    if (impl_->closed || !impl_->hdr) return;
    if (impl_->send_efd >= 0 && impl_->peer_sleeping->load(std::memory_order_relaxed) != 0U) {
        posix::signal_eventfd(impl_->send_efd);
        impl_->doorbell_writes_count.fetch_add(1U, std::memory_order_relaxed);
    }
}

std::optional<wire::Message> ShmControlChannel::poll() {
    auto rec = impl_->read_record();
    if (!rec) return std::nullopt;
    if ((rec->flags & kFlagBroadcastRef) && impl_->slab_map != MAP_FAILED &&
        rec->payload.size() >= sizeof(BroadcastRefPayload)) {
        BroadcastRefPayload ref{};
        std::memcpy(&ref, rec->payload.data(), sizeof(ref));
        const auto* shdr = static_cast<const BroadcastSlabHeader*>(impl_->slab_map);
        if (shdr->magic == kShmSlabMagic && ref.slab_slot < shdr->slot_count) {
            const auto* slot_base = static_cast<const std::byte*>(impl_->slab_map) +
                                    align64(sizeof(BroadcastSlabHeader)) +
                                    std::size_t(ref.slab_slot) * shdr->slot_stride;
            const auto* slot_hdr = reinterpret_cast<const BroadcastSlotHeader*>(slot_base);
            if (slot_hdr->seq.load(std::memory_order_acquire) != ref.step_seq ||
                ref.shared_len > shdr->max_broadcast_bytes) {
                throw std::runtime_error("ShmControlChannel broadcast slab sequence overrun");
            }
            const auto shared_span =
                std::span<const std::byte>(slot_base + sizeof(BroadcastSlotHeader), ref.shared_len);
            const auto delta_span = std::span<const std::byte>(
                rec->payload.data() + sizeof(BroadcastRefPayload),
                rec->payload.size() - sizeof(BroadcastRefPayload));
            return wire::Message{static_cast<wire::Kind>(rec->kind), rec->epoch,
                                 broadcast_delta::encode(ref.step_seq, shared_span, delta_span)};
        }
    }
    return wire::Message{static_cast<wire::Kind>(rec->kind), rec->epoch, std::move(rec->payload)};
}

std::optional<BroadcastDeltaFrame> ShmControlChannel::poll_broadcast_delta() {
    auto rec = impl_->read_record();
    if (!rec) return std::nullopt;
    BroadcastDeltaFrame out;
    if ((rec->flags & kFlagBroadcastRef) && impl_->slab_map != MAP_FAILED &&
        rec->payload.size() >= sizeof(BroadcastRefPayload)) {
        BroadcastRefPayload ref{};
        std::memcpy(&ref, rec->payload.data(), sizeof(ref));
        const auto* shdr = static_cast<const BroadcastSlabHeader*>(impl_->slab_map);
        if (shdr->magic != kShmSlabMagic || ref.slab_slot >= shdr->slot_count)
            throw std::runtime_error("ShmControlChannel invalid broadcast slab header");
        const auto* slot_base = static_cast<const std::byte*>(impl_->slab_map) +
                                align64(sizeof(BroadcastSlabHeader)) +
                                std::size_t(ref.slab_slot) * shdr->slot_stride;
        const auto* slot_hdr = reinterpret_cast<const BroadcastSlotHeader*>(slot_base);
        if (slot_hdr->seq.load(std::memory_order_acquire) != ref.step_seq ||
            ref.shared_len > shdr->max_broadcast_bytes)
            throw std::runtime_error("ShmControlChannel broadcast slab sequence overrun");
        out.step_seq = ref.step_seq;
        out.shared_broadcast.resize(ref.shared_len);
        if (ref.shared_len > 0)
            std::memcpy(out.shared_broadcast.data(), slot_base + sizeof(BroadcastSlotHeader),
                        ref.shared_len);
        const std::size_t dlen = rec->payload.size() - sizeof(BroadcastRefPayload);
        out.rank_delta.resize(dlen);
        if (dlen > 0)
            std::memcpy(out.rank_delta.data(), rec->payload.data() + sizeof(BroadcastRefPayload),
                        dlen);
        return out;
    }
    const auto view = broadcast_delta::decode(rec->payload);
    out.step_seq    = view.step_seq;
    out.shared_broadcast.assign(view.shared_broadcast.begin(), view.shared_broadcast.end());
    out.rank_delta.assign(view.rank_delta.begin(), view.rank_delta.end());
    return out;
}

int ShmControlChannel::poll_fd() const noexcept { return impl_->epoll_fd; }

void ShmControlChannel::wait(std::chrono::milliseconds timeout) const {
    if (impl_->closed || !impl_->hdr) return;
    impl_->check_liveness_nonblocking();
    if (impl_->peer_dead) return;

    if (impl_->recv_efd >= 0) posix::drain_eventfd(impl_->recv_efd);
    impl_->my_sleeping->store(1U, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    // Dekker re-check: if a record arrived before we published sleeping=1, return immediately!
    if (impl_->in_write->load(std::memory_order_acquire) !=
        impl_->in_read->load(std::memory_order_relaxed)) {
        impl_->my_sleeping->store(0U, std::memory_order_relaxed);
        return;
    }

    const int ms = static_cast<int>(
        std::clamp<std::int64_t>(timeout.count(), 0, static_cast<std::int64_t>(INT_MAX)));
    if (impl_->recv_efd >= 0 || impl_->liveness_fd >= 0) {
        std::array<epoll_event, 4> events{};
        (void)::epoll_wait(impl_->epoll_fd, events.data(), static_cast<int>(events.size()), ms);
        if (impl_->recv_efd >= 0) posix::drain_eventfd(impl_->recv_efd);
    } else if (ms > 0) {
        // Named-SHM fallback (no eventfd): bounded sub-ms poll sleep.
        const auto wait_us = std::min<std::int64_t>(std::int64_t(ms) * 1000, 1000);
        timespec ts{0, static_cast<long>(wait_us * 1000)};
        (void)::nanosleep(&ts, nullptr);
    }
    impl_->my_sleeping->store(0U, std::memory_order_relaxed);
    impl_->check_liveness_nonblocking();
}

bool ShmControlChannel::peer_alive() const noexcept {
    impl_->check_liveness_nonblocking();
    return !impl_->peer_dead && !impl_->closed;
}

std::string ShmControlChannel::peer_error() const {
    impl_->check_liveness_nonblocking();
    return impl_->peer_error_str;
}

void ShmControlChannel::close() noexcept { impl_->cleanup(); }
ShmEndpointRole ShmControlChannel::role() const noexcept { return impl_->role; }
std::uint64_t ShmControlChannel::doorbell_writes() const noexcept {
    return impl_->doorbell_writes_count.load(std::memory_order_relaxed);
}
bool ShmControlChannel::has_pending_input() const noexcept {
    if (impl_->closed || !impl_->hdr) return false;
    return impl_->in_write->load(std::memory_order_acquire) !=
           impl_->in_read->load(std::memory_order_relaxed);
}
void ShmControlChannel::arm_sleep() const noexcept {
    if (impl_->closed || !impl_->hdr) return;
    if (impl_->recv_efd >= 0) posix::drain_eventfd(impl_->recv_efd);
    impl_->my_sleeping->store(1U, std::memory_order_relaxed);
}
void ShmControlChannel::disarm_sleep() const noexcept {
    if (impl_->closed || !impl_->hdr) return;
    impl_->my_sleeping->store(0U, std::memory_order_relaxed);
    if (impl_->recv_efd >= 0) posix::drain_eventfd(impl_->recv_efd);
}

// === ShmControlHub ===

struct ShmControlHub::Impl {
    ShmChannelOptions options;
    int slab_fd            = -1;
    void* slab_map         = MAP_FAILED;
    std::size_t slab_bytes = 0;
    int epoll_fd           = -1;
    std::uint64_t seq      = 0;

    struct Entry {
        RankId rank = 0;
        std::unique_ptr<ShmControlChannel> channel;
    };
    std::vector<Entry> workers;
    std::size_t poll_cursor = 0;

    ~Impl() {
        workers.clear();
        if (epoll_fd >= 0) ::close(epoll_fd);
        if (slab_map != MAP_FAILED) ::munmap(slab_map, slab_bytes);
        if (slab_fd >= 0) ::close(slab_fd);
    }
};

ShmControlHub::ShmControlHub(std::size_t worker_count, ShmChannelOptions options)
    : impl_(std::make_unique<Impl>()) {
    if (!worker_count) throw std::invalid_argument("ShmControlHub requires worker_count >= 1");
    if (!options.broadcast_slots || !options.max_broadcast_bytes)
        throw std::invalid_argument("ShmControlHub requires positive broadcast slab geometry");
    impl_->options = options;
    impl_->workers.reserve(worker_count);

    impl_->slab_bytes = total_slab_shm_bytes(options.broadcast_slots, options.max_broadcast_bytes);
    impl_->slab_fd    = create_memfd("ninfer_ctrl_slab", impl_->slab_bytes);
    impl_->slab_map =
        ::mmap(nullptr, impl_->slab_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, impl_->slab_fd, 0);
    if (impl_->slab_map == MAP_FAILED) throw_sys("mmap(shm_hub_slab)");
    std::memset(impl_->slab_map, 0, impl_->slab_bytes);
    auto* shdr                = new (impl_->slab_map) BroadcastSlabHeader();
    shdr->slot_count          = options.broadcast_slots;
    shdr->max_broadcast_bytes = options.max_broadcast_bytes;
    shdr->slot_stride         = align64(sizeof(BroadcastSlotHeader) + options.max_broadcast_bytes);

    impl_->epoll_fd = ::epoll_create1(EPOLL_CLOEXEC);
    if (impl_->epoll_fd < 0) throw_sys("epoll_create1(shm_hub)");
}

ShmControlHub::~ShmControlHub() = default;

ShmTransferFds ShmControlHub::add_worker(RankId rank) {
    auto [ch, peer_fds] =
        ShmControlChannel::create_coordinator_endpoint(impl_->options, impl_->slab_fd);
    const std::size_t idx = impl_->workers.size();
    epoll_event ev{};
    ev.events   = EPOLLIN | EPOLLHUP | EPOLLERR;
    ev.data.u64 = idx;
    if (::epoll_ctl(impl_->epoll_fd, EPOLL_CTL_ADD, ch->poll_fd(), &ev) < 0) {
        close_shm_transfer_fds(peer_fds);
        throw_sys("epoll_ctl(shm_hub add_worker)");
    }
    impl_->workers.push_back({rank, std::move(ch)});
    return peer_fds;
}

bool ShmControlHub::broadcast_step(std::uint64_t epoch, std::uint64_t step_seq,
                                   std::span<const std::byte> shared_broadcast,
                                   std::span<const std::span<const std::byte>> per_rank_deltas) {
    if (per_rank_deltas.size() != impl_->workers.size())
        throw std::invalid_argument("ShmControlHub::broadcast_step delta count differs from workers");
    if (shared_broadcast.size() > impl_->options.max_broadcast_bytes)
        throw std::invalid_argument("ShmControlHub shared broadcast exceeds slab slot size");

    const auto* shdr         = static_cast<const BroadcastSlabHeader*>(impl_->slab_map);
    const std::uint32_t slot = static_cast<std::uint32_t>(step_seq % shdr->slot_count);
    auto* slot_base          = static_cast<std::byte*>(impl_->slab_map) +
                               align64(sizeof(BroadcastSlabHeader)) +
                               std::size_t(slot) * shdr->slot_stride;
    auto* slot_hdr = reinterpret_cast<BroadcastSlotHeader*>(slot_base);

    // 1. Copy shared broadcast payload ONCE into shared memory slab.
    if (!shared_broadcast.empty())
        std::memcpy(slot_base + sizeof(BroadcastSlotHeader), shared_broadcast.data(),
                    shared_broadcast.size());
    slot_hdr->len = static_cast<std::uint32_t>(shared_broadcast.size());
    slot_hdr->seq.store(step_seq, std::memory_order_release);

    // 2. Phase 1 (zero-syscall ring fill): write compact BroadcastRef + per-rank delta to ALL
    //    workers before issuing any kernel doorbell syscall (prevents mid-fanout preemption!).
    bool all_ok = true;
    for (std::size_t i = 0; i < impl_->workers.size(); ++i) {
        if (!impl_->workers[i].channel->try_send_broadcast_ref(
                epoch, step_seq, slot, static_cast<std::uint32_t>(shared_broadcast.size()),
                per_rank_deltas[i], /*defer_doorbell=*/true)) {
            all_ok = false;
        }
    }
    // 3. Phase 2 (batched adaptive doorbell): one seq_cst fence, then wake only sleeping workers.
    std::atomic_thread_fence(std::memory_order_seq_cst);
    for (auto& w : impl_->workers) w.channel->ring_doorbell_if_sleeping();
    return all_ok;
}

std::optional<IncomingMessage> ShmControlHub::poll_any() {
    const std::size_t n = impl_->workers.size();
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t idx = (impl_->poll_cursor + k) % n;
        if (auto msg = impl_->workers[idx].channel->poll()) {
            impl_->poll_cursor = (idx + 1U) % n;
            return IncomingMessage{impl_->workers[idx].rank, std::move(*msg)};
        }
    }
    return std::nullopt;
}

std::vector<RankId> ShmControlHub::dead_workers() const {
    std::vector<RankId> dead;
    for (const auto& w : impl_->workers)
        if (!w.channel->peer_alive()) dead.push_back(w.rank);
    return dead;
}

int ShmControlHub::poll_fd() const noexcept { return impl_->epoll_fd; }

void ShmControlHub::wait(std::chrono::milliseconds timeout) const {
    if (impl_->workers.empty()) return;
    for (const auto& w : impl_->workers) w.channel->arm_sleep();
    std::atomic_thread_fence(std::memory_order_seq_cst);

    bool ready_now = false;
    for (const auto& w : impl_->workers) {
        if (w.channel->has_pending_input() || !w.channel->peer_alive()) {
            ready_now = true;
            break;
        }
    }
    if (!ready_now) {
        std::array<epoll_event, 32> events{};
        const int ms = static_cast<int>(
            std::clamp<std::int64_t>(timeout.count(), 0, static_cast<std::int64_t>(INT_MAX)));
        (void)::epoll_wait(impl_->epoll_fd, events.data(), static_cast<int>(events.size()), ms);
    }
    for (const auto& w : impl_->workers) w.channel->disarm_sleep();
}

std::size_t ShmControlHub::worker_count() const noexcept { return impl_->workers.size(); }
ShmControlChannel& ShmControlHub::worker_channel(std::size_t index) {
    return *impl_->workers.at(index).channel;
}

} // namespace ninfer::distributed
