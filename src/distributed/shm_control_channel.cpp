#include "distributed/shm_control_channel.h"
#include "distributed/shm_ring_layout.h"

#include "core/posix_eventfd.h"

#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace ninfer::distributed {

struct ShmControlChannel::Impl {
    ShmEndpointRole role = ShmEndpointRole::Coordinator;
    int ring_fd          = -1;
    int slab_fd          = -1;
    int send_efd         = -1;
    int recv_efd         = -1;
    int liveness_fd      = -1;
    int dead_efd         = -1;
    int watcher_stop_efd = -1;
    int epoll_fd         = -1;

    void* ring_map             = MAP_FAILED;
    std::size_t ring_map_bytes = 0;
    void* slab_map             = MAP_FAILED;
    std::size_t slab_map_bytes = 0;

    detail::ShmRingHeader* hdr                = nullptr;
    std::byte* out_ring                       = nullptr;
    std::byte* in_ring                        = nullptr;
    std::atomic<std::uint64_t>* out_write     = nullptr;
    std::atomic<std::uint64_t>* out_read      = nullptr;
    std::atomic<std::uint32_t>* peer_sleeping = nullptr;
    std::atomic<std::uint64_t>* in_write      = nullptr;
    std::atomic<std::uint64_t>* in_read       = nullptr;
    std::atomic<std::uint32_t>* my_sleeping   = nullptr;

    std::string named_shm_unlink;
    std::atomic<bool> robust_peer_dead{false};
    std::atomic<bool> watcher_stop{false};
    std::thread liveness_watcher;
    bool liveness_mutex_locked    = false;
    pthread_t liveness_mutex_owner{};
    mutable bool peer_dead        = false;
    mutable std::string peer_error_str;
    std::atomic<std::uint64_t> doorbell_writes_count{0};
    bool auto_arm_doorbell = false;
    bool closed            = false;

    void init_pointers() {
        hdr = static_cast<detail::ShmRingHeader*>(ring_map);
        if (hdr->magic != detail::kShmRingMagic || hdr->version != detail::kShmVersion ||
            hdr->capacity < 4096U)
            throw std::runtime_error("ShmControlChannel: corrupt shared ring header");
        const std::size_t cap = static_cast<std::size_t>(hdr->capacity);
        auto* base = static_cast<std::byte*>(ring_map) + detail::align64(sizeof(*hdr));
        auto* c2w_base = base;
        auto* w2c_base = base + cap;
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
        if (epoll_fd < 0) detail::throw_shm_sys("epoll_create1(shm)");
        if (recv_efd >= 0) {
            epoll_event ev{};
            ev.events   = EPOLLIN;
            ev.data.u64 = 1;
            if (::epoll_ctl(epoll_fd, EPOLL_CTL_ADD, recv_efd, &ev) < 0)
                detail::throw_shm_sys("epoll_ctl add recv_efd");
        }
        if (liveness_fd >= 0) {
            epoll_event ev{};
            ev.events   = EPOLLHUP | EPOLLRDHUP | EPOLLERR;
            ev.data.u64 = 2;
            if (::epoll_ctl(epoll_fd, EPOLL_CTL_ADD, liveness_fd, &ev) < 0)
                detail::throw_shm_sys("epoll_ctl add liveness_fd");
        }
        if (dead_efd >= 0) {
            epoll_event ev{};
            ev.events   = EPOLLIN;
            ev.data.u64 = 3;
            if (::epoll_ctl(epoll_fd, EPOLL_CTL_ADD, dead_efd, &ev) < 0)
                detail::throw_shm_sys("epoll_ctl add dead_efd");
        }
    }

    void start_liveness_watcher() {
        if (role != ShmEndpointRole::Coordinator || liveness_fd < 0 || !hdr ||
            hdr->robust_liveness_ready.load(std::memory_order_acquire) == 0U)
            return;
        watcher_stop_efd = posix::create_eventfd("shm_watch_stop");
        liveness_watcher = std::thread([this] {
            bool armed = false;
            while (!watcher_stop.load(std::memory_order_acquire)) {
                std::array<pollfd, 2> pfds{
                    {{liveness_fd, POLLIN | POLLHUP | POLLRDHUP | POLLERR, 0},
                     {watcher_stop_efd, POLLIN, 0}}};
                const int rc = ::poll(pfds.data(), pfds.size(), -1);
                if (rc < 0) {
                    if (errno == EINTR) continue;
                    break;
                }
                if (pfds[1].revents & POLLIN) break;
                if (pfds[0].revents & POLLIN) {
                    char buf[16];
                    const auto n = ::read(liveness_fd, buf, sizeof(buf));
                    if (n > 0) {
                        armed = true;
                        break;
                    }
                    if (n == 0) {
                        robust_peer_dead.store(true, std::memory_order_release);
                        if (dead_efd >= 0) posix::signal_eventfd(dead_efd);
                        return;
                    }
                }
                if (pfds[0].revents & (POLLHUP | POLLRDHUP | POLLERR | POLLNVAL)) {
                    robust_peer_dead.store(true, std::memory_order_release);
                    if (dead_efd >= 0) posix::signal_eventfd(dead_efd);
                    return;
                }
            }
            if (!armed || watcher_stop.load(std::memory_order_acquire)) return;

            while (!watcher_stop.load(std::memory_order_acquire)) {
                timespec ts{};
                ::clock_gettime(CLOCK_MONOTONIC, &ts);
                ts.tv_nsec += 10'000'000L; // 10ms wake to check watcher_stop on Coordinator close
                if (ts.tv_nsec >= 1'000'000'000L) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1'000'000'000L;
                }
                const int rc =
                    ::pthread_mutex_clocklock(&hdr->worker_liveness_mutex, CLOCK_MONOTONIC, &ts);
                if (rc == ETIMEDOUT) continue;
                if (rc == EOWNERDEAD) {
                    (void)::pthread_mutex_consistent(&hdr->worker_liveness_mutex);
                    (void)::pthread_mutex_unlock(&hdr->worker_liveness_mutex);
                    robust_peer_dead.store(true, std::memory_order_release);
                    if (dead_efd >= 0) posix::signal_eventfd(dead_efd);
                    return;
                }
                if (rc == 0) {
                    (void)::pthread_mutex_unlock(&hdr->worker_liveness_mutex);
                    if ((hdr->closed_flags.load(std::memory_order_acquire) & 2U) != 0U) {
                        if (dead_efd >= 0) posix::signal_eventfd(dead_efd);
                    }
                    return;
                }
                robust_peer_dead.store(true, std::memory_order_release);
                if (dead_efd >= 0) posix::signal_eventfd(dead_efd);
                return;
            }
        });
    }

    void check_liveness_nonblocking() const noexcept {
        if (peer_dead) return;
        const std::uint32_t peer_bit = (role == ShmEndpointRole::Coordinator) ? 2U : 1U;
        if (hdr && (hdr->closed_flags.load(std::memory_order_acquire) & peer_bit)) {
            peer_dead      = true;
            peer_error_str = "peer closed SHM control channel";
            return;
        }
        if (robust_peer_dead.load(std::memory_order_acquire)) {
            peer_dead      = true;
            peer_error_str = "peer process disconnected (SIGKILL/exit detected via robust SHM liveness)";
            return;
        }
        if (liveness_fd >= 0 && detail::fd_is_hup(liveness_fd)) {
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
                      std::span<const std::byte> tail_bytes, bool defer_doorbell = false) {
        if (closed || !hdr || peer_dead) return false;
        const std::uint32_t peer_bit = (role == ShmEndpointRole::Coordinator) ? 2U : 1U;
        if (hdr->closed_flags.load(std::memory_order_relaxed) & peer_bit) {
            peer_dead      = true;
            peer_error_str = "peer closed SHM control channel";
            return false;
        }

        const std::size_t payload_len = head_bytes.size() + tail_bytes.size();
        const std::size_t cap         = static_cast<std::size_t>(hdr->capacity);
        const std::size_t rec_bytes =
            detail::align16(sizeof(detail::RingRecordHeader) + payload_len);
        if (rec_bytes > cap - 16U)
            throw std::invalid_argument("ShmControlChannel message exceeds ring capacity");

        const std::uint64_t w   = out_write->load(std::memory_order_relaxed);
        const std::uint64_t r   = out_read->load(std::memory_order_acquire);
        const std::size_t avail = cap - static_cast<std::size_t>(w - r);
        const std::size_t off   = static_cast<std::size_t>(w & (cap - 1U));
        const std::size_t tail  = cap - off;

        const bool wrap           = tail < rec_bytes;
        const std::size_t advance = wrap ? (tail + rec_bytes) : rec_bytes;
        if (avail < advance) return false;

        std::size_t dst_off = off;
        if (wrap) {
            detail::RingRecordHeader sentinel{};
            sentinel.payload_len = detail::kWrapSentinel;
            std::memcpy(out_ring + off, &sentinel, sizeof(sentinel));
            dst_off = 0;
        }

        detail::RingRecordHeader rh{};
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

    bool can_write_bytes(std::size_t payload_len) const noexcept {
        if (closed || !hdr || peer_dead) return false;
        const std::uint32_t peer_bit = (role == ShmEndpointRole::Coordinator) ? 2U : 1U;
        if (hdr->closed_flags.load(std::memory_order_relaxed) & peer_bit) return false;
        const std::size_t cap = static_cast<std::size_t>(hdr->capacity);
        const std::size_t rec_bytes =
            detail::align16(sizeof(detail::RingRecordHeader) + payload_len);
        if (rec_bytes > cap - 16U) return false;
        const std::uint64_t w     = out_write->load(std::memory_order_relaxed);
        const std::uint64_t r     = out_read->load(std::memory_order_acquire);
        const std::size_t avail   = cap - static_cast<std::size_t>(w - r);
        const std::size_t off     = static_cast<std::size_t>(w & (cap - 1U));
        const std::size_t tail    = cap - off;
        const bool wrap           = tail < rec_bytes;
        const std::size_t advance = wrap ? (tail + rec_bytes) : rec_bytes;
        return avail >= advance;
    }

    std::optional<RawRecord> read_record() {
        if (closed || !hdr) return std::nullopt;
        const std::size_t cap = static_cast<std::size_t>(hdr->capacity);
        std::uint64_t r       = in_read->load(std::memory_order_relaxed);
        std::uint64_t w       = in_write->load(std::memory_order_acquire);
        if (r == w) {
            if (auto_arm_doorbell && my_sleeping->load(std::memory_order_relaxed) == 0U) {
                if (recv_efd >= 0) posix::drain_eventfd(recv_efd);
                my_sleeping->store(1U, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_seq_cst);
                w = in_write->load(std::memory_order_acquire);
                if (r == w) return std::nullopt;
                my_sleeping->store(0U, std::memory_order_relaxed);
            } else {
                return std::nullopt;
            }
        } else if (auto_arm_doorbell && my_sleeping->load(std::memory_order_relaxed) != 0U) {
            my_sleeping->store(0U, std::memory_order_relaxed);
        }
        std::size_t off = static_cast<std::size_t>(r & (cap - 1U));
        detail::RingRecordHeader rh{};
        std::memcpy(&rh, in_ring + off, sizeof(rh));
        if (rh.payload_len == detail::kWrapSentinel) {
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
        const std::size_t rec_bytes =
            detail::align16(sizeof(detail::RingRecordHeader) + rh.payload_len);
        in_read->store(r + rec_bytes, std::memory_order_release);
        return out;
    }

    // Resolves a kFlagBroadcastRef or kFlagBroadcastDirect payload against the mapped Broadcast Slab.
    // Returns nullopt if this record does not reference a slab slot.
    std::optional<BroadcastDeltaView> try_resolve_broadcast_ref(const RawRecord& rec,
                                                                bool require_valid_header) const {
        if (!(rec.flags & (detail::kFlagBroadcastRef | detail::kFlagBroadcastDirect)) ||
            slab_map == MAP_FAILED ||
            rec.payload.size() < sizeof(detail::BroadcastRefPayload)) {
            return std::nullopt;
        }
        detail::BroadcastRefPayload ref{};
        std::memcpy(&ref, rec.payload.data(), sizeof(ref));
        const auto* shdr = static_cast<const detail::BroadcastSlabHeader*>(slab_map);
        if (shdr->magic != detail::kShmSlabMagic || ref.slab_slot >= shdr->slot_count) {
            if (require_valid_header)
                throw std::runtime_error("ShmControlChannel invalid broadcast slab header");
            return std::nullopt;
        }
        const auto* slot_base = static_cast<const std::byte*>(slab_map) +
                                detail::align64(sizeof(detail::BroadcastSlabHeader)) +
                                std::size_t(ref.slab_slot) * shdr->slot_stride;
        const auto* slot_hdr = reinterpret_cast<const detail::BroadcastSlotHeader*>(slot_base);
        if (slot_hdr->seq.load(std::memory_order_acquire) != ref.step_seq ||
            ref.shared_len > shdr->max_broadcast_bytes) {
            throw std::runtime_error("ShmControlChannel broadcast slab sequence overrun");
        }
        return BroadcastDeltaView{
            ref.step_seq,
            std::span<const std::byte>(slot_base + sizeof(detail::BroadcastSlotHeader),
                                       ref.shared_len),
            std::span<const std::byte>(rec.payload.data() + sizeof(detail::BroadcastRefPayload),
                                       rec.payload.size() - sizeof(detail::BroadcastRefPayload))};
    }

    void cleanup() noexcept {
        watcher_stop.store(true, std::memory_order_release);
        if (watcher_stop_efd >= 0) posix::signal_eventfd(watcher_stop_efd);
        if (liveness_watcher.joinable()) liveness_watcher.join();

        if (!closed && hdr) {
            const std::uint32_t my_bit = (role == ShmEndpointRole::Coordinator) ? 1U : 2U;
            hdr->closed_flags.fetch_or(my_bit, std::memory_order_release);
            if (liveness_mutex_locked && ::pthread_equal(liveness_mutex_owner, ::pthread_self())) {
                (void)::pthread_mutex_unlock(&hdr->worker_liveness_mutex);
                liveness_mutex_locked = false;
            }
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
        hdr                  = nullptr;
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
        close_one(dead_efd);
        close_one(watcher_stop_efd);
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
    const std::size_t cap   = detail::round_up_pow2(options.ring_capacity_bytes);
    const std::size_t bytes = detail::total_ring_shm_bytes(cap);

    int ring_fd  = -1;
    int c2w_efd  = -1;
    int w2c_efd  = -1;
    int dead_efd = -1;
    int sp[2]    = {-1, -1};
    int slab_dup = -1;

    try {
        ring_fd  = detail::create_memfd("ninfer_ctrl_ring", bytes);
        c2w_efd  = posix::create_eventfd("shm_c2w_efd");
        w2c_efd  = posix::create_eventfd("shm_w2c_efd");
        dead_efd = posix::create_eventfd("shm_dead_efd");
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, sp) < 0)
            detail::throw_shm_sys("socketpair(shm_liveness)");
        if (shared_slab_fd >= 0) {
            slab_dup = ::fcntl(shared_slab_fd, F_DUPFD_CLOEXEC, 0);
            if (slab_dup < 0) detail::throw_shm_sys("fcntl(F_DUPFD_CLOEXEC slab)");
        }

        void* map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, ring_fd, 0);
        if (map == MAP_FAILED) detail::throw_shm_sys("mmap(shm_ring)");
        std::memset(map, 0, detail::align64(sizeof(detail::ShmRingHeader)));
        auto* hdr     = new (map) detail::ShmRingHeader();
        hdr->capacity = cap;
        {
            pthread_mutexattr_t mattr;
            ::pthread_mutexattr_init(&mattr);
            ::pthread_mutexattr_setpshared(&mattr, PTHREAD_PROCESS_SHARED);
            ::pthread_mutexattr_setrobust(&mattr, PTHREAD_MUTEX_ROBUST);
            const int mrc = ::pthread_mutex_init(&hdr->worker_liveness_mutex, &mattr);
            ::pthread_mutexattr_destroy(&mattr);
            if (mrc != 0)
                throw std::system_error(mrc, std::generic_category(), "pthread_mutex_init(robust)");
            hdr->robust_liveness_ready.store(1U, std::memory_order_release);
        }

        auto impl               = std::make_unique<Impl>();
        impl->role              = ShmEndpointRole::Coordinator;
        impl->ring_fd           = ring_fd;
        ring_fd                 = -1;
        impl->ring_map          = map;
        impl->ring_map_bytes    = bytes;
        impl->send_efd          = c2w_efd;
        c2w_efd                 = -1;
        impl->recv_efd          = w2c_efd;
        w2c_efd                 = -1;
        impl->dead_efd          = dead_efd;
        dead_efd                = -1;
        impl->liveness_fd       = sp[0];
        sp[0]                   = -1;
        impl->auto_arm_doorbell = options.auto_arm_doorbell;
        impl->init_pointers();
        impl->init_epoll();

        ShmTransferFds peer;
        peer.ring_fd = ::fcntl(impl->ring_fd, F_DUPFD_CLOEXEC, 0);
        peer.c2w_efd = ::fcntl(impl->send_efd, F_DUPFD_CLOEXEC, 0);
        peer.w2c_efd = ::fcntl(impl->recv_efd, F_DUPFD_CLOEXEC, 0);
        if (peer.ring_fd < 0 || peer.c2w_efd < 0 || peer.w2c_efd < 0) {
            close_shm_transfer_fds(peer);
            detail::throw_shm_sys("fcntl(F_DUPFD_CLOEXEC peer)");
        }
        peer.liveness_fd         = sp[1];
        sp[1]                    = -1;
        peer.slab_fd             = slab_dup;
        slab_dup                 = -1;
        peer.ring_capacity_bytes = cap;
        peer.broadcast_slots     = options.broadcast_slots;
        peer.max_broadcast_bytes = options.max_broadcast_bytes;

        impl->start_liveness_watcher();
        return {std::unique_ptr<ShmControlChannel>(new ShmControlChannel(std::move(impl))), peer};
    } catch (...) {
        if (ring_fd >= 0) ::close(ring_fd);
        if (c2w_efd >= 0) ::close(c2w_efd);
        if (w2c_efd >= 0) ::close(w2c_efd);
        if (dead_efd >= 0) ::close(dead_efd);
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
        if (::fstat(fds.ring_fd, &st) < 0) detail::throw_shm_sys("fstat(shm_ring)");
        const std::size_t ring_bytes = static_cast<std::size_t>(st.st_size);
        void* ring_map =
            ::mmap(nullptr, ring_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fds.ring_fd, 0);
        if (ring_map == MAP_FAILED) detail::throw_shm_sys("mmap(worker shm_ring)");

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
            if (::fstat(fds.slab_fd, &sst) < 0) detail::throw_shm_sys("fstat(shm_slab)");
            const std::size_t slab_bytes = static_cast<std::size_t>(sst.st_size);
            void* smap = ::mmap(nullptr, slab_bytes, PROT_READ, MAP_SHARED, fds.slab_fd, 0);
            if (smap == MAP_FAILED) detail::throw_shm_sys("mmap(worker shm_slab)");
            impl->slab_fd        = fds.slab_fd;
            fds.slab_fd          = -1;
            impl->slab_map       = smap;
            impl->slab_map_bytes = slab_bytes;
        }
        impl->init_pointers();
        impl->init_epoll();
        if (impl->hdr->robust_liveness_ready.load(std::memory_order_acquire) != 0U) {
            const int mrc = ::pthread_mutex_lock(&impl->hdr->worker_liveness_mutex);
            if (mrc == 0 || mrc == EOWNERDEAD) {
                if (mrc == EOWNERDEAD)
                    (void)::pthread_mutex_consistent(&impl->hdr->worker_liveness_mutex);
                impl->liveness_mutex_locked = true;
                impl->liveness_mutex_owner  = ::pthread_self();
                if (impl->liveness_fd >= 0) {
                    const char ready_byte = 'A';
                    while (::write(impl->liveness_fd, &ready_byte, 1) < 0 && errno == EINTR) {}
                }
            }
        }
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
    const std::string norm  = detail::normalize_shm_name(shm_name);
    const std::size_t cap   = detail::round_up_pow2(options.ring_capacity_bytes);
    const std::size_t bytes = detail::total_ring_shm_bytes(cap);
    (void)::shm_unlink(norm.c_str());
    const int fd = ::shm_open(norm.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) detail::throw_shm_sys("shm_open(create)");
    try {
        if (::ftruncate(fd, static_cast<off_t>(bytes)) < 0)
            detail::throw_shm_sys("ftruncate(named shm)");
        void* map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) detail::throw_shm_sys("mmap(named shm)");
        std::memset(map, 0, detail::align64(sizeof(detail::ShmRingHeader)));
        auto* hdr     = new (map) detail::ShmRingHeader();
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
    const std::string norm = detail::normalize_shm_name(shm_name);
    const int fd           = ::shm_open(norm.c_str(), O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) detail::throw_shm_sys("shm_open(attach)");
    try {
        struct stat st{};
        if (::fstat(fd, &st) < 0) detail::throw_shm_sys("fstat(named shm)");
        const std::size_t bytes = static_cast<std::size_t>(st.st_size);
        void* map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (map == MAP_FAILED) detail::throw_shm_sys("mmap(named shm worker)");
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
    const detail::BroadcastRefPayload ref{step_seq, slab_slot, shared_len};
    const auto ref_span =
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(&ref), sizeof(ref));
    return impl_->write_record(static_cast<std::uint8_t>(wire::Kind::Submit),
                               detail::kFlagBroadcastRef, epoch, ref_span, rank_delta,
                               defer_doorbell);
}

bool ShmControlChannel::try_send_broadcast_direct(wire::Kind kind, std::uint64_t epoch,
                                                  std::uint64_t step_seq, std::uint32_t slab_slot,
                                                  std::uint32_t shared_len,
                                                  std::span<const std::byte> rank_suffix,
                                                  bool defer_doorbell) {
    const detail::BroadcastRefPayload ref{step_seq, slab_slot, shared_len};
    const auto ref_span =
        std::span<const std::byte>(reinterpret_cast<const std::byte*>(&ref), sizeof(ref));
    return impl_->write_record(static_cast<std::uint8_t>(kind), detail::kFlagBroadcastDirect, epoch,
                               ref_span, rank_suffix, defer_doorbell);
}

bool ShmControlChannel::can_send_bytes(std::size_t payload_len) const noexcept {
    return impl_->can_write_bytes(payload_len);
}

void ShmControlChannel::set_auto_arm_doorbell(bool enabled) noexcept {
    impl_->auto_arm_doorbell = enabled;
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
    if (rec->flags & detail::kFlagBroadcastDirect) {
        const auto view = impl_->try_resolve_broadcast_ref(*rec, /*require_valid_header=*/true);
        wire::Bytes combined(view->shared_broadcast.size() + view->rank_delta.size());
        if (!view->shared_broadcast.empty())
            std::memcpy(combined.data(), view->shared_broadcast.data(),
                        view->shared_broadcast.size());
        if (!view->rank_delta.empty())
            std::memcpy(combined.data() + view->shared_broadcast.size(), view->rank_delta.data(),
                        view->rank_delta.size());
        return wire::Message{static_cast<wire::Kind>(rec->kind), rec->epoch, std::move(combined)};
    }
    if (const auto view = impl_->try_resolve_broadcast_ref(*rec, /*require_valid_header=*/false)) {
        return wire::Message{
            static_cast<wire::Kind>(rec->kind), rec->epoch,
            broadcast_delta::encode(view->step_seq, view->shared_broadcast, view->rank_delta)};
    }
    return wire::Message{static_cast<wire::Kind>(rec->kind), rec->epoch, std::move(rec->payload)};
}

std::optional<BroadcastDeltaFrame> ShmControlChannel::poll_broadcast_delta() {
    auto rec = impl_->read_record();
    if (!rec) return std::nullopt;
    const auto ref_view = impl_->try_resolve_broadcast_ref(*rec, /*require_valid_header=*/true);
    const auto resolved = ref_view ? *ref_view : broadcast_delta::decode(rec->payload);
    BroadcastDeltaFrame out;
    out.step_seq = resolved.step_seq;
    out.shared_broadcast.assign(resolved.shared_broadcast.begin(), resolved.shared_broadcast.end());
    out.rank_delta.assign(resolved.rank_delta.begin(), resolved.rank_delta.end());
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

} // namespace ninfer::distributed
