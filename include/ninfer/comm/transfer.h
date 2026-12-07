#pragma once

#include "ninfer/context/types.h"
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

    [[nodiscard]] virtual std::vector<std::byte>
    export_endpoint(TransferWindowHandle handle) const = 0;

    virtual void connect_peer(const TransferPeerKey& local, const TransferPeerKey& remote,
                              std::span<const std::byte> remote_endpoint,
                              TransferQoS qos = {}) = 0;
    virtual void disconnect_inbound(std::uint64_t /*instance_id*/,
                                    std::uint64_t /*incarnation_epoch*/) {}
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

} // namespace ninfer::comm
