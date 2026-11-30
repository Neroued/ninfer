#pragma once

#include "distributed/control_channel.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::distributed {

enum class ShmEndpointRole : std::uint8_t {
    Coordinator = 0,
    Worker      = 1,
};

struct ShmChannelOptions {
    // Power-of-two capacity in bytes for each directional SPSC ring (Coordinator->Worker and
    // Worker->Coordinator).
    std::size_t ring_capacity_bytes = 1ULL << 20; // 1 MiB per direction
    // Optional shared Broadcast Slab slot count & payload size for 1->N zero-copy step broadcast.
    std::uint32_t broadcast_slots      = 64;
    std::uint32_t max_broadcast_bytes  = 65536;
    // Automatically arm sleep doorbell whenever poll() drains the ring to empty, making poll_fd()
    // directly wakeable inside external epoll/ppoll reactors (ExecutionDomain, WorkerLoop).
    bool auto_arm_doorbell             = false;
};

// Raw OS descriptors transferred from Coordinator to a same-node Worker via SCM_RIGHTS over an
// AF_UNIX socket (or inherited across fork). Because memfd_create is used by default, the Linux
// kernel guarantees zero leaked /dev/shm files even on SIGKILL.
struct ShmTransferFds {
    int ring_fd     = -1;
    int slab_fd     = -1; // -1 if no shared broadcast slab is attached
    int c2w_efd     = -1;
    int w2c_efd     = -1;
    int liveness_fd = -1;
    std::size_t ring_capacity_bytes = 0;
    std::uint32_t broadcast_slots   = 0;
    std::uint32_t max_broadcast_bytes = 0;
};

// POSIX SCM_RIGHTS helpers to hand a ShmTransferFds bundle across a local AF_UNIX socket.
// Handles both blocking and O_NONBLOCK AF_UNIX sockets safely up to `timeout_ms`.
void send_shm_transfer_fds(int unix_sock_fd, const ShmTransferFds& fds, int timeout_ms = 30'000);
[[nodiscard]] ShmTransferFds recv_shm_transfer_fds(int unix_sock_fd, int timeout_ms = 30'000);
void close_shm_transfer_fds(ShmTransferFds& fds) noexcept;

// Same-node lock-free SHM SPSC ring + eventfd doorbell + liveness-socketpair ControlChannel.
// Guarantees:
//  - Sub-15us (typically 1-3us) Coordinator <-> Worker step fanout via adaptive doorbell suppression.
//  - ~0% idle CPU when sleeping in epoll_wait / poll.
//  - <50ms (typically <1ms) SIGKILL peer crash detection via kernel POLLHUP on liveness_fd.
//  - Zero leaked /dev/shm files (memfd_create primary path + RAII shm_unlink on named path).
class ShmControlChannel final : public ControlChannel {
public:
    struct Pair {
        std::unique_ptr<ShmControlChannel> coordinator;
        std::unique_ptr<ShmControlChannel> worker;
    };

    // Creates a connected Coordinator + Worker pair backed by anonymous memfd_create (usable
    // across threads or across fork() child processes with zero /dev/shm footprint).
    [[nodiscard]] static Pair create_pair(ShmChannelOptions options = {});

    // Creates Coordinator endpoint and returns raw peer descriptors to pass to a Worker process
    // via `send_shm_transfer_fds` (or fork inheritance). Caller owns closing returned peer fds
    // after transferring them.
    [[nodiscard]] static std::pair<std::unique_ptr<ShmControlChannel>, ShmTransferFds>
    create_coordinator_endpoint(ShmChannelOptions options = {}, int shared_slab_fd = -1);

    // Attaches the Worker side from transferred descriptors (takes ownership of all fds in `fds`).
    [[nodiscard]] static std::unique_ptr<ShmControlChannel>
    attach_worker_endpoint(ShmTransferFds fds);

    // Named POSIX /dev/shm pair (for out-of-band attachment); automatically unlinks the /dev/shm
    // name upon attach AND in the creator destructor so zero /dev/shm files leak.
    [[nodiscard]] static std::unique_ptr<ShmControlChannel>
    create_named_coordinator(std::string_view shm_name, ShmChannelOptions options = {});
    [[nodiscard]] static std::unique_ptr<ShmControlChannel>
    attach_named_worker(std::string_view shm_name, bool unlink_on_attach = true);

    ~ShmControlChannel() override;
    ShmControlChannel(const ShmControlChannel&)            = delete;
    ShmControlChannel& operator=(const ShmControlChannel&) = delete;

    [[nodiscard]] ControlChannelKind kind() const noexcept override {
        return ControlChannelKind::ShmRing;
    }

    [[nodiscard]] bool try_send(wire::Kind kind, std::uint64_t epoch,
                                std::span<const std::byte> payload,
                                Traffic traffic = Traffic::Work) override;

    [[nodiscard]] std::optional<wire::Message> poll() override;

    // Sends a BroadcastRef pointing into the shared Broadcast Slab + compact per-rank delta.
    // Coordinator-side fast path (typically 32-64B written to each worker's SPSC ring!).
    // When `defer_doorbell = true`, caller must issue a seq_cst fence and call
    // `ring_doorbell_if_sleeping()` after writing all peers' rings (two-phase zero-preemption fanout).
    [[nodiscard]] bool try_send_broadcast_ref(std::uint64_t epoch, std::uint64_t step_seq,
                                              std::uint32_t slab_slot, std::uint32_t shared_len,
                                              std::span<const std::byte> rank_delta,
                                              bool defer_doorbell = false);

    // Transparent Broadcast+Delta reference that decodes directly into `wire::Message{kind, epoch,
    // shared_prefix || rank_suffix}` on `poll()`.
    [[nodiscard]] bool try_send_broadcast_direct(wire::Kind kind, std::uint64_t epoch,
                                                 std::uint64_t step_seq, std::uint32_t slab_slot,
                                                 std::uint32_t shared_len,
                                                 std::span<const std::byte> rank_suffix,
                                                 bool defer_doorbell = false);

    // Non-blocking capacity pre-check for atomic multi-peer sends.
    [[nodiscard]] bool can_send_bytes(std::size_t payload_len) const noexcept;

    // Enables automatic doorbell arming when poll() empties the ring (for external epoll/ppoll).
    void set_auto_arm_doorbell(bool enabled) noexcept;

    // Rings peer's eventfd doorbell only if peer has published sleeping=1 (call after seq_cst fence).
    void ring_doorbell_if_sleeping() noexcept;

    // Worker-side zero-copy receive of a Broadcast + Per-Rank Delta frame (if the next message
    // was sent via `try_send_broadcast_ref` or `ShmControlHub::broadcast_step`).
    [[nodiscard]] std::optional<BroadcastDeltaFrame> poll_broadcast_delta();

    [[nodiscard]] int poll_fd() const noexcept override;
    void wait(std::chrono::milliseconds timeout) const override;
    [[nodiscard]] bool peer_alive() const noexcept override;
    [[nodiscard]] std::string peer_error() const override;
    void close() noexcept override;

    [[nodiscard]] ShmEndpointRole role() const noexcept;
    [[nodiscard]] std::uint64_t doorbell_writes() const noexcept;
    [[nodiscard]] bool has_pending_input() const noexcept;
    void arm_sleep() const noexcept;
    void disarm_sleep() const noexcept;

private:
    struct Impl;
    explicit ShmControlChannel(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

// Coordinator-side 1 -> N (8 / 16) same-node SHM hub owning a single shared Broadcast Slab
// and multiplexing all N worker completion/liveness fds onto one epoll fd (`poll_fd()`).
class ShmControlHub {
public:
    struct WorkerHandle {
        RankId rank = 0;
        ShmTransferFds peer_fds;
    };

    explicit ShmControlHub(std::size_t worker_count, ShmChannelOptions options = {});
    ~ShmControlHub();
    ShmControlHub(const ShmControlHub&)            = delete;
    ShmControlHub& operator=(const ShmControlHub&) = delete;

    // Registers a worker rank and returns its raw `ShmTransferFds` bundle to pass over AF_UNIX
    // SCM_RIGHTS or across `fork()`.
    [[nodiscard]] ShmTransferFds add_worker(RankId rank);

    // Writes `shared_broadcast` ONCE into the shared Broadcast Slab and fans out compact per-rank
    // deltas to all registered workers in one tight cache-hot pass.
    [[nodiscard]] bool broadcast_step(std::uint64_t epoch, std::uint64_t step_seq,
                                      std::span<const std::byte> shared_broadcast,
                                      std::span<const std::span<const std::byte>> per_rank_deltas);

    // Atomically writes `shared_prefix` ONCE into the Broadcast Slab and fans out compact
    // per-rank suffixes to ALL registered workers, decoded transparently as `wire::Message` by
    // `ShmControlChannel::poll()`.
    [[nodiscard]] bool broadcast_message(
        wire::Kind kind, std::uint64_t epoch, std::uint64_t step_seq,
        std::span<const std::byte> shared_prefix,
        std::span<const std::span<const std::byte>> per_rank_suffixes);

    // Polls any worker with a ready reply message.
    [[nodiscard]] std::optional<IncomingMessage> poll_any();

    // Returns ranks whose liveness socket has closed (e.g. SIGKILL) since last check.
    [[nodiscard]] std::vector<RankId> dead_workers() const;

    // Unified epoll fd firing whenever ANY worker sends a reply OR exits/crashes.
    [[nodiscard]] int poll_fd() const noexcept;
    void wait(std::chrono::milliseconds timeout) const;

    [[nodiscard]] std::size_t worker_count() const noexcept;
    [[nodiscard]] ShmControlChannel& worker_channel(std::size_t index);
    [[nodiscard]] std::uint32_t max_broadcast_bytes() const noexcept;
    [[nodiscard]] std::size_t ring_capacity_bytes() const noexcept;
    void close() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::distributed
