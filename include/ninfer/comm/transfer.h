#pragma once

#include "ninfer/context/types.h"
#include "ninfer/model/remap.h"
#include "ninfer/hash.h"
#include "ninfer/types.h"

#include <chrono>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer {
struct DeviceContext;
} // namespace ninfer

namespace ninfer::comm {

struct TransferWindowHandle {
    std::uint64_t window_id = 0;
    MemorySpan span;
    Hash128 kv_abi_fingerprint{};

    [[nodiscard]] explicit operator bool() const noexcept { return window_id != 0; }
};

// Incarnation-aware peer identity preventing stale connection reuse after instance restarts.
struct TransferPeerKey {
    std::uint64_t instance_id       = 0;
    std::uint64_t incarnation_epoch = 0;
    std::uint32_t global_rank       = 0;

    // Separate windows can be negotiated concurrently for the same pair of ranks.
    context::StorageTier tier = context::StorageTier::Device;

    auto operator<=>(const TransferPeerKey&) const = default;
};

struct TransferQoS {
    std::uint8_t traffic_class     = 0;
    std::size_t max_inflight_bytes = 0;
    bool dedicated_rail            = false;

    friend bool operator==(const TransferQoS&, const TransferQoS&) = default;
};

struct TransferOp {
    std::uint64_t src_offset = 0;
    std::uint64_t dst_offset = 0;
    std::size_t bytes        = 0; // Payload bytes per row
    std::size_t src_pitch    = 0; // 0 means tightly packed
    std::size_t dst_pitch    = 0;
    std::size_t height       = 1;

    friend bool operator==(const TransferOp&, const TransferOp&) = default;
};

enum class TransferDirection : std::uint8_t {
    ReadFromRemote,
    WriteToRemote,
};

struct TransferTicket {
    std::uint64_t id = 0;

    auto operator<=>(const TransferTicket&) const = default;
};

// When ok == false && remote_retired == false, L3 ContextStore must keep affected pages
// Quarantined until peer teardown proves remote DMA/RDMA has stopped.
struct CompletedTransfer {
    TransferTicket ticket;
    bool ok             = true;
    bool remote_retired = true;
    std::size_t bytes   = 0;
    double duration_ms  = 0.0;
    std::string backend;
    std::string error;
};

struct RankWindowDescriptor {
    TransferPeerKey peer;
    MemoryKind memory_kind = MemoryKind::Device;
    std::int32_t device_id = -1;
    Locality locality{};
    Hash128 kv_abi_fingerprint{};
};

// Registration may decline an unsupported MemoryKind while allowing other backends to claim it.
class ArenaUnsupported : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};


using PdTransferConfig = model::PdTransferConfig;

class PdStagingPool;

class TransferBackend {
public:
    virtual ~TransferBackend() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual int priority_for(const RankWindowDescriptor& local,
                                           const RankWindowDescriptor& remote) const noexcept = 0;

    // Supports registering both MemoryKind::Device and MemoryKind::HostPinned windows.
    [[nodiscard]] virtual TransferWindowHandle
    register_arena(MemorySpan span, Hash128 kv_abi_fingerprint)        = 0;
    virtual void unregister_arena(TransferWindowHandle handle) noexcept = 0;

    [[nodiscard]] virtual std::vector<std::byte> export_capability_summary() const { return {}; }
    virtual void abort_pending_offer(const TransferPeerKey&) {}
    virtual void prepare_pools(int, PdStagingPool*) {}
    [[nodiscard]] virtual std::size_t reserved_host_bytes() const noexcept { return 0; }
    virtual void configure(const PdTransferConfig& /*cfg*/) {}

    [[nodiscard]] virtual std::vector<std::byte>
    export_endpoint(TransferWindowHandle handle) const = 0;

    // Client-side 1-RTT offer blob sent to server (e.g. client RC QPs in INIT state).
    [[nodiscard]] virtual std::vector<std::byte>
    prepare_connect_offer(const TransferPeerKey& local, const TransferPeerKey& remote,
                          TransferWindowHandle local_window, TransferQoS qos = {}) {
        (void)local;
        (void)remote;
        (void)qos;
        return local_window ? export_endpoint(local_window) : std::vector<std::byte>{};
    }

    // Server-side 1-RTT accept hook returning server answer blob (e.g. server QPs transitioned
    // INIT->RTR->RTS against client_offer + remote MR keys). Stateless backends return export_endpoint.
    [[nodiscard]] virtual std::vector<std::byte>
    accept_peer(const TransferPeerKey& local, const TransferPeerKey& remote,
                TransferWindowHandle local_window, std::span<const std::byte> client_offer,
                TransferQoS qos = {}) {
        (void)local;
        (void)remote;
        (void)client_offer;
        (void)qos;
        return export_endpoint(local_window);
    }

    virtual void connect_peer(const TransferPeerKey& local, const TransferPeerKey& remote,
                              std::span<const std::byte> remote_endpoint,
                              TransferQoS qos = {}) = 0;
    [[nodiscard]] virtual model::InboundDrainStatus
    disconnect_inbound(std::uint64_t /*instance_id*/, std::uint64_t /*incarnation_epoch*/) {
        return model::InboundDrainStatus::Drained;
    }
    // Bounded teardown so unresponsive remote peers cannot hang the control plane.
    virtual void disconnect_peer(const TransferPeerKey& remote,
                                 std::chrono::steady_clock::time_point deadline) = 0;

    [[nodiscard]] virtual bool needs_reconnect(const TransferPeerKey&) const noexcept {
        return false;
    }

    [[nodiscard]] virtual TransferTicket
    submit_batch(const TransferPeerKey& remote, TransferWindowHandle local_window,
                 TransferDirection dir, std::span<const TransferOp> ops, TransferQoS qos = {},
                 void* stream_handle = nullptr) = 0;

    [[nodiscard]] virtual int poll_fd() const noexcept                       = 0;
    virtual void poll_completions(std::vector<CompletedTransfer>& out)       = 0;
    virtual void abort_ticket(TransferTicket ticket) noexcept                = 0;
};

class TransferBackendPlugin {
public:
    virtual ~TransferBackendPlugin() = default;

    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    [[nodiscard]] virtual int priority_for(const RankWindowDescriptor& local,
                                           const RankWindowDescriptor& remote) const noexcept = 0;
    [[nodiscard]] virtual std::unique_ptr<TransferBackend> create() const = 0;
};

class TransferBackendRegistry {
public:
    TransferBackendRegistry();
    ~TransferBackendRegistry();

    [[nodiscard]] static TransferBackendRegistry& instance();

    void register_plugin(std::shared_ptr<TransferBackendPlugin> plugin);
    [[nodiscard]] std::shared_ptr<TransferBackendPlugin> find(std::string_view name) const;
    [[nodiscard]] std::shared_ptr<TransferBackendPlugin>
    select(const RankWindowDescriptor& local, const RankWindowDescriptor& remote) const;
    [[nodiscard]] std::vector<std::string> list_names() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Single-GPU async Device <-> HostPinned DMA transfer engine operating on DeviceContext's
// Transfer stream using CopyBatch + CompletionEvent (non-blocking poll, zero host sync on submit).
class LocalDmaTransferEngine {
public:
    LocalDmaTransferEngine(DeviceContext& device_ctx, MemorySpan device_arena,
                           MemorySpan host_arena = {}, std::size_t batch_capacity = 256);
    ~LocalDmaTransferEngine();

    LocalDmaTransferEngine(const LocalDmaTransferEngine&)            = delete;
    LocalDmaTransferEngine& operator=(const LocalDmaTransferEngine&) = delete;

    [[nodiscard]] bool submit_copies(std::uint64_t transfer_id,
                                     std::span<const context::TransferCopy> copies);
    [[nodiscard]] std::vector<std::uint64_t> poll_completed();

    void synchronize();

    [[nodiscard]] std::size_t in_flight_count() const noexcept;
    [[nodiscard]] std::uint64_t completed_jobs() const noexcept;
    [[nodiscard]] std::uint64_t completed_bytes() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};


// Multi-backend PD data-plane hub owned per rank (Device + optional HostPinned Zone 3 Arenas).
// Negotiates the highest-priority mutually available backend per peer in 1 RTT without
// upward capability probing or silent fallback when an explicit backend list fails.
class PdTransferHub final : public model::PdTransferPort {
public:
    explicit PdTransferHub(PdTransferConfig config = {});
    ~PdTransferHub() override;

    PdTransferHub(const PdTransferHub&)            = delete;
    PdTransferHub& operator=(const PdTransferHub&) = delete;

    // Registers local Zone 3 Device and/or HostPinned arenas across all active backends.
    // Throws if no configured backend can register the required arenas.
    void prepare_pools(int device_id);
    [[nodiscard]] std::size_t reserved_host_bytes() const noexcept;

    void register_arenas(MemorySpan device_arena, MemorySpan host_arena, Hash128 logical_abi);
    void unregister_arenas() noexcept;

    [[nodiscard]] std::vector<std::string> active_backends(context::StorageTier tier) const;

    [[nodiscard]] std::vector<std::byte> export_transport_caps() const override;
    [[nodiscard]] std::string select_preferred_backend(
        context::StorageTier tier, std::span<const std::byte> caps,
        std::span<const std::string> exclude = {}) const override;
    void abort_pending_offer(const TransferPeerKey& remote, context::StorageTier tier) noexcept;
    void port_abort_pending_offer(const model::PdPeerHandle&, context::StorageTier) override;

    // 1-RTT client offer -> server accept -> client connect handshake.
    [[nodiscard]] std::vector<std::byte>
    prepare_connect_offer(const TransferPeerKey& local, const TransferPeerKey& remote,
                          context::StorageTier tier, TransferQoS qos = {},
                          std::string_view backend_filter = {});

    [[nodiscard]] std::vector<std::byte>
    accept_peer(const TransferPeerKey& local, const TransferPeerKey& remote,
                context::StorageTier tier, std::span<const std::byte> client_offer,
                TransferQoS qos = {});

    // Returns the negotiated backend name (e.g. "direct_ipc", "rdma_gdr", "rdma_staged", "tcp").
    std::string connect_peer(const TransferPeerKey& local, const TransferPeerKey& remote,
                             context::StorageTier tier, std::span<const std::byte> server_answer,
                             TransferQoS qos = {});

    [[nodiscard]] bool is_peer_connected(const TransferPeerKey& remote,
                                         context::StorageTier tier) const noexcept;
    [[nodiscard]] std::string peer_backend_name(const TransferPeerKey& remote,
                                                context::StorageTier tier) const;

    [[nodiscard]] TransferTicket
    submit_batch(const TransferPeerKey& remote, context::StorageTier tier,
                 TransferDirection dir, std::span<const TransferOp> ops, TransferQoS qos = {},
                 void* stream_handle = nullptr);

    void poll_completions(std::vector<CompletedTransfer>& out);
    void abort_ticket(TransferTicket ticket) noexcept;

    void disconnect_peer(const TransferPeerKey& remote,
                         std::chrono::steady_clock::time_point deadline);
    [[nodiscard]] model::InboundDrainStatus
    disconnect_inbound(std::uint64_t instance_id, std::uint64_t incarnation_epoch);

    // model::PdTransferPort overrides (narrow L2/L4 adapter).
    [[nodiscard]] std::vector<std::byte>
    port_prepare_offer(const model::PdPeerHandle& local, const model::PdPeerHandle& remote,
                       context::StorageTier tier, std::string_view backend_filter = {}) override;
    [[nodiscard]] std::vector<std::byte>
    port_accept_peer(const model::PdPeerHandle& local, const model::PdPeerHandle& remote,
                     context::StorageTier tier, std::span<const std::byte> client_offer) override;
    std::string port_connect_peer(const model::PdPeerHandle& local,
                                  const model::PdPeerHandle& remote, context::StorageTier tier,
                                  std::span<const std::byte> server_answer) override;
    [[nodiscard]] bool port_is_peer_connected(const model::PdPeerHandle& remote,
                                              context::StorageTier tier) const noexcept override;
    [[nodiscard]] std::uint64_t port_submit_pull(const model::PdPeerHandle& remote,
                                                 context::StorageTier tier,
                                                 std::span<const model::PdTransferOp> ops) override;
    void port_poll_completions(std::vector<model::PdTransferResult>& out) override;
    void port_disconnect_peer(const model::PdPeerHandle& remote,
                              std::uint32_t deadline_ms) override;
    [[nodiscard]] model::InboundDrainStatus
    port_disconnect_inbound(std::uint64_t instance_id, std::uint64_t incarnation_epoch) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::comm
