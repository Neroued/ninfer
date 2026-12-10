#pragma once

#include "ninfer/model/contract.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::engine {

struct RankDelta {
    std::uint32_t rank = 0;
    std::vector<std::byte> payload{};
};

struct BroadcastMessage {
    std::uint64_t step_seq = 0;
    std::vector<std::byte> shared_payload{};
    std::vector<std::byte> rank_delta{};
};

struct WorkerAck {
    std::uint32_t rank     = 0;
    std::uint64_t step_seq = 0;
    std::int32_t status    = 0;
    std::vector<std::byte> payload{};
};

// Platform-agnostic Leader-side control bus interface.
class ControlBus {
public:
    virtual ~ControlBus() = default;

    // Broadcasts one shared payload plus optional per-rank deltas to all managed ranks.
    virtual void broadcast_step(std::uint64_t step_seq, std::span<const std::byte> shared_payload,
                                std::span<const RankDelta> deltas) = 0;

    // Non-blocking poll for worker ACKs.
    [[nodiscard]] virtual std::vector<WorkerAck> poll_acks() = 0;

    // Waits up to timeout_ms until expected_count ACKs for step_seq arrive (or a peer dies).
    [[nodiscard]] virtual std::vector<WorkerAck>
    wait_acks(std::uint64_t step_seq, std::size_t expected_count, int timeout_ms) = 0;

    [[nodiscard]] virtual bool peer_alive(std::uint32_t rank) const noexcept = 0;
    [[nodiscard]] virtual std::uint32_t rank_count() const noexcept          = 0;
};

// Descriptor bundle transferred from Leader to Worker over Unix domain socket (SCM_RIGHTS).
struct ShmRankFds {
    std::uint32_t rank                = 0;
    int ring_fd                       = -1;
    int slab_fd                       = -1;
    int c2w_efd                       = -1;
    int w2c_efd                       = -1;
    int liveness_fd                   = -1;
    std::size_t ring_capacity_bytes   = 0;
    std::uint32_t broadcast_slots     = 0;
    std::uint32_t max_broadcast_bytes = 0;
};

void close_shm_rank_fds(ShmRankFds& fds) noexcept;
void send_shm_rank_fds(int unix_sock_fd, const ShmRankFds& fds, int timeout_ms = 5000);
[[nodiscard]] ShmRankFds recv_shm_rank_fds(int unix_sock_fd, int timeout_ms = 5000);

struct ShmControlConfig {
    std::uint32_t rank_count          = 1;
    std::size_t ring_capacity_bytes   = (std::size_t{2} << 20);
    std::uint32_t broadcast_slots     = 64;
    std::uint32_t max_broadcast_bytes = (std::uint32_t{4} << 20);
    std::uint32_t spin_iters          = 2000;
};

// Sizes SHM SPSC rings and broadcast slab dynamically from batch/verify/vocab geometry so
// high-concurrency constrained decoding never trips hardcoded 2/4 MiB limits.
[[nodiscard]] ShmControlConfig recommended_shm_control_config(
    std::uint32_t rank_count, std::uint32_t max_batch_size, std::uint32_t max_verify_width,
    std::uint32_t vocab_size = 262144U, std::uint32_t vtp_shard_divisor = 1U) noexcept;

// Worker-side attachment to one rank's memfd SPSC ring + read-only Broadcast Slab.
class ShmControlWorker {
public:
    explicit ShmControlWorker(ShmRankFds fds, std::uint32_t spin_iters = 2000);
    ~ShmControlWorker();

    ShmControlWorker(const ShmControlWorker&)            = delete;
    ShmControlWorker& operator=(const ShmControlWorker&) = delete;
    ShmControlWorker(ShmControlWorker&&) noexcept;
    ShmControlWorker& operator=(ShmControlWorker&&) noexcept;

    [[nodiscard]] std::uint32_t rank() const noexcept;
    [[nodiscard]] int poll_fd() const noexcept;
    [[nodiscard]] std::optional<BroadcastMessage> poll_broadcast();
    [[nodiscard]] std::optional<BroadcastMessage> wait_broadcast(int timeout_ms);
    [[nodiscard]] std::optional<BroadcastMessage>
    wait_broadcast_with_fds(std::chrono::microseconds timeout, std::span<const int> extra_fds);
    void send_ack(std::uint64_t step_seq, std::int32_t status = 0,
                  std::span<const std::byte> payload = {});
    [[nodiscard]] bool leader_alive() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Linux intra-node high-speed ControlBus:
// - Anonymous memfd_create (zero /dev/shm leak even on SIGKILL)
// - Shared Broadcast Slab (single write of shared_payload, read-only across local workers)
// - Per-rank 64B-aligned lock-free SPSC rings + eventfd doorbells + adaptive spin-then-sleep
// - Unix socketpair liveness fd for <1 ms POLLHUP SIGKILL detection
class ShmControlBus final : public ControlBus {
public:
    explicit ShmControlBus(ShmControlConfig config);
    ~ShmControlBus() override;

    ShmControlBus(const ShmControlBus&)            = delete;
    ShmControlBus& operator=(const ShmControlBus&) = delete;

    // Extracts a duplicated descriptor set to send to a worker process over SCM_RIGHTS
    // (or pass directly into ShmControlWorker in-process).
    [[nodiscard]] ShmRankFds take_worker_fds(std::uint32_t rank);

    void broadcast_step(std::uint64_t step_seq, std::span<const std::byte> shared_payload,
                        std::span<const RankDelta> deltas) override;
    [[nodiscard]] std::vector<WorkerAck> poll_acks() override;
    [[nodiscard]] std::vector<WorkerAck>
    wait_acks(std::uint64_t step_seq, std::size_t expected_count, int timeout_ms) override;
    // Waits via eventfd/poll until any worker ACK arrives, a peer disconnects, or extra_wake_fd
    // becomes readable (zero busy-spin, <5 us wakeup for multi-ACK split outcomes & decisions).
    [[nodiscard]] bool wait_any_ack_or_wake(int extra_wake_fd, int timeout_ms);

    [[nodiscard]] bool peer_alive(std::uint32_t rank) const noexcept override;
    [[nodiscard]] std::uint32_t rank_count() const noexcept override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Two-tier cross-node transport abstraction (1 message per remote node, fanned out via NodeProxy).
struct NodeEnvelope {
    std::uint32_t node_id  = 0;
    std::uint64_t step_seq = 0;
    std::vector<std::byte> shared_payload{};
    std::vector<RankDelta> rank_deltas{};
};

class RemoteControlTransport {
public:
    virtual ~RemoteControlTransport() = default;

    virtual void send_to_node(std::uint32_t node_id, std::uint64_t step_seq,
                              std::span<const std::byte> shared_payload,
                              std::span<const RankDelta> rank_deltas)           = 0;
    [[nodiscard]] virtual std::vector<WorkerAck> poll_acks_from_nodes()         = 0;
    [[nodiscard]] virtual bool node_alive(std::uint32_t node_id) const noexcept = 0;
};

// Runs on a remote worker node: receives one NodeEnvelope, fans it out over local ShmControlBus,
// and forwards worker ACKs back to the Leader.
class NodeProxy {
public:
    NodeProxy(std::uint32_t node_id, std::vector<std::uint32_t> global_ranks,
              ShmControlBus& local_shm);

    void on_node_envelope(const NodeEnvelope& env);
    [[nodiscard]] std::vector<WorkerAck> poll_relayed_acks();
    [[nodiscard]] bool wait_relayed_ack_or_wake(int extra_wake_fd, int timeout_ms);
    [[nodiscard]] bool all_local_peers_alive() const noexcept;

    [[nodiscard]] std::uint32_t node_id() const noexcept { return node_id_; }

    [[nodiscard]] std::span<const std::uint32_t> global_ranks() const noexcept {
        return global_ranks_;
    }

private:
    std::uint32_t node_id_ = 0;
    std::vector<std::uint32_t> global_ranks_;
    ShmControlBus& local_shm_;
};

// In-memory loopback RemoteControlTransport wiring a Leader directly to local NodeProxy instances
// for deterministic two-tier testing (with fault injection via mark_node_dead).
class LoopbackRemoteTransport final : public RemoteControlTransport {
public:
    void attach_proxy(NodeProxy* proxy);
    void mark_node_dead(std::uint32_t node_id);

    void send_to_node(std::uint32_t node_id, std::uint64_t step_seq,
                      std::span<const std::byte> shared_payload,
                      std::span<const RankDelta> rank_deltas) override;
    [[nodiscard]] std::vector<WorkerAck> poll_acks_from_nodes() override;
    [[nodiscard]] bool node_alive(std::uint32_t node_id) const noexcept override;
    [[nodiscard]] std::uint64_t node_sends(std::uint32_t node_id) const noexcept;

private:
    struct NodeSlot {
        NodeProxy* proxy   = nullptr;
        bool alive         = true;
        std::uint64_t sent = 0;
    };

    std::vector<NodeSlot> nodes_;
};

// Two-tier ControlBus: local node via direct ShmControlBus + remote nodes via 1-per-node
// RemoteControlTransport -> NodeProxy -> local ShmControlBus.
class HierarchicalControlBus final : public ControlBus {
public:
    struct RemoteNodeBinding {
        std::uint32_t node_id = 0;
        std::vector<std::uint32_t> global_ranks;
    };

    HierarchicalControlBus(std::uint32_t total_ranks, ShmControlBus* local_shm,
                           std::vector<std::uint32_t> local_global_ranks,
                           RemoteControlTransport* remote_transport,
                           std::vector<RemoteNodeBinding> remote_nodes);

    void broadcast_step(std::uint64_t step_seq, std::span<const std::byte> shared_payload,
                        std::span<const RankDelta> deltas) override;
    [[nodiscard]] std::vector<WorkerAck> poll_acks() override;
    [[nodiscard]] std::vector<WorkerAck>
    wait_acks(std::uint64_t step_seq, std::size_t expected_count, int timeout_ms) override;
    [[nodiscard]] bool peer_alive(std::uint32_t rank) const noexcept override;

    [[nodiscard]] std::uint32_t rank_count() const noexcept override { return total_ranks_; }

private:
    std::uint32_t total_ranks_ = 0;
    ShmControlBus* local_shm_  = nullptr;
    std::vector<std::uint32_t> local_ranks_;
    RemoteControlTransport* remote_transport_ = nullptr;
    std::vector<RemoteNodeBinding> remote_nodes_;
    // rank -> (is_local, local_idx_or_node_id)
    std::vector<std::pair<bool, std::uint32_t>> rank_routing_;
    std::unordered_map<std::uint64_t, std::vector<WorkerAck>> buffered_acks_;
};

// Bounds-checked binary wire codec for CollectiveEnvelope and StepOutcome over ControlBus.
[[nodiscard]] std::vector<std::byte>
encode_collective_envelope(const model::CollectiveEnvelope& env);
[[nodiscard]] model::CollectiveEnvelope
decode_collective_envelope(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte>
encode_step_outcome(const model::StepOutcome& outcome);
[[nodiscard]] model::StepOutcome
decode_step_outcome(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte>
encode_decision_needed(const model::DecisionNeeded& dn);
[[nodiscard]] model::DecisionNeeded
decode_decision_needed(std::span<const std::byte> bytes);

[[nodiscard]] std::vector<std::byte>
encode_decision_batch(const model::DecisionBatch& batch);
[[nodiscard]] model::DecisionBatch
decode_decision_batch(std::span<const std::byte> bytes);

} // namespace ninfer::engine
