#include "distributed/shm_control_channel.h"
#include "distributed/shm_ring_layout.h"

#include <sys/epoll.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cstring>
#include <stdexcept>

namespace ninfer::distributed {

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

    impl_->slab_bytes =
        detail::total_slab_shm_bytes(options.broadcast_slots, options.max_broadcast_bytes);
    impl_->slab_fd  = detail::create_memfd("ninfer_ctrl_slab", impl_->slab_bytes);
    impl_->slab_map =
        ::mmap(nullptr, impl_->slab_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, impl_->slab_fd, 0);
    if (impl_->slab_map == MAP_FAILED) detail::throw_shm_sys("mmap(shm_hub_slab)");
    std::memset(impl_->slab_map, 0, impl_->slab_bytes);
    auto* shdr                = new (impl_->slab_map) detail::BroadcastSlabHeader();
    shdr->slot_count          = options.broadcast_slots;
    shdr->max_broadcast_bytes = options.max_broadcast_bytes;
    shdr->slot_stride = detail::align64(sizeof(detail::BroadcastSlotHeader) +
                                        options.max_broadcast_bytes);

    impl_->epoll_fd = ::epoll_create1(EPOLL_CLOEXEC);
    if (impl_->epoll_fd < 0) detail::throw_shm_sys("epoll_create1(shm_hub)");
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
        detail::throw_shm_sys("epoll_ctl(shm_hub add_worker)");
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

    const auto* shdr         = static_cast<const detail::BroadcastSlabHeader*>(impl_->slab_map);
    const std::uint32_t slot = static_cast<std::uint32_t>(step_seq % shdr->slot_count);
    auto* slot_base          = static_cast<std::byte*>(impl_->slab_map) +
                               detail::align64(sizeof(detail::BroadcastSlabHeader)) +
                               std::size_t(slot) * shdr->slot_stride;
    auto* slot_hdr = reinterpret_cast<detail::BroadcastSlotHeader*>(slot_base);

    // 1. Copy shared broadcast payload ONCE into shared memory slab.
    if (!shared_broadcast.empty())
        std::memcpy(slot_base + sizeof(detail::BroadcastSlotHeader), shared_broadcast.data(),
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

bool ShmControlHub::broadcast_message(
    wire::Kind kind, std::uint64_t epoch, std::uint64_t step_seq,
    std::span<const std::byte> shared_prefix,
    std::span<const std::span<const std::byte>> per_rank_suffixes) {
    if (per_rank_suffixes.size() != impl_->workers.size())
        throw std::invalid_argument(
            "ShmControlHub::broadcast_message suffix count differs from workers");
    if (shared_prefix.size() > impl_->options.max_broadcast_bytes)
        throw std::invalid_argument("ShmControlHub shared prefix exceeds slab slot size");

    // Atomic pre-check: guarantee all-or-nothing ring enqueue across all workers.
    for (std::size_t i = 0; i < impl_->workers.size(); ++i) {
        const std::size_t ring_payload =
            sizeof(detail::BroadcastRefPayload) + per_rank_suffixes[i].size();
        if (!impl_->workers[i].channel->can_send_bytes(ring_payload)) return false;
    }

    const auto* shdr         = static_cast<const detail::BroadcastSlabHeader*>(impl_->slab_map);
    const std::uint32_t slot = static_cast<std::uint32_t>(step_seq % shdr->slot_count);
    auto* slot_base          = static_cast<std::byte*>(impl_->slab_map) +
                               detail::align64(sizeof(detail::BroadcastSlabHeader)) +
                               std::size_t(slot) * shdr->slot_stride;
    auto* slot_hdr = reinterpret_cast<detail::BroadcastSlotHeader*>(slot_base);

    // 1. Copy shared prefix ONCE into shared Broadcast Slab.
    if (!shared_prefix.empty())
        std::memcpy(slot_base + sizeof(detail::BroadcastSlotHeader), shared_prefix.data(),
                    shared_prefix.size());
    slot_hdr->len = static_cast<std::uint32_t>(shared_prefix.size());
    slot_hdr->seq.store(step_seq, std::memory_order_release);

    // 2. Phase 1 (zero-syscall ring fill): write 16B BroadcastRef + rank delta to ALL workers.
    bool all_ok = true;
    for (std::size_t i = 0; i < impl_->workers.size(); ++i) {
        if (!impl_->workers[i].channel->try_send_broadcast_direct(
                kind, epoch, step_seq, slot, static_cast<std::uint32_t>(shared_prefix.size()),
                per_rank_suffixes[i], /*defer_doorbell=*/true)) {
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

std::uint32_t ShmControlHub::max_broadcast_bytes() const noexcept {
    return impl_->options.max_broadcast_bytes;
}

std::size_t ShmControlHub::ring_capacity_bytes() const noexcept {
    return detail::round_up_pow2(impl_->options.ring_capacity_bytes);
}

void ShmControlHub::close() noexcept {
    for (auto& w : impl_->workers)
        if (w.channel) w.channel->close();
}

} // namespace ninfer::distributed
