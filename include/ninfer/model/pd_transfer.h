#pragma once

#include "ninfer/model/remap.h"

#include <compare>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::model {

enum class PdPoolRole : std::uint8_t { Bidirectional = 0, PrefillOnly = 1, DecodeOnly = 2 };

struct PdTransferConfig {
    bool enabled         = false;
    PdPoolRole pool_role = PdPoolRole::Bidirectional;
    // Ordered backend preference when intra/inter not overridden. {"auto"} enables target defaults.
    std::vector<std::string> transfer_backends{"auto"};
    std::vector<std::string> intra_node_backends{};
    std::vector<std::string> inter_node_backends{};
    std::string data_bind_host{};
    std::string advertised_host{};
    std::vector<std::string> rdma_hcas{};
    int rdma_gid_index                        = -1;
    std::uint8_t rdma_traffic_class           = 0;
    std::uint8_t rdma_sl                      = 0;
    std::uint32_t rdma_qps_per_rail           = 2;
    std::uint32_t staging_ring_mb             = 0; // Auto-size for the local memory architecture.
    std::uint32_t staging_chunk_kb            = 2048;
    std::uint32_t max_concurrent_staged_lanes = 0;
    std::uint32_t rdma_ctrl_srq_slots         = 0;
    std::uint32_t rdma_shared_cq_entries      = 16384;
    std::uint32_t rdma_max_inflight_per_peer  = 512;
    std::uint32_t max_inflight_ipc_transfers  = 256;
    std::uint32_t transfer_timeout_ms         = 30000;
    std::uint32_t disconnect_deadline_ms      = 3000;

    friend bool operator==(const PdTransferConfig&, const PdTransferConfig&) = default;
};

struct PdPeerHandle {
    std::uint64_t instance_id       = 0;
    std::uint64_t incarnation_epoch = 0;
    std::uint32_t global_rank       = 0;

    auto operator<=>(const PdPeerHandle&) const = default;
};

struct PdHandshake {
    std::uint32_t local_rank{};
    PdPeerHandle local{}, remote{};
    context::StorageTier tier{};
    std::string backend_filter{};
    std::vector<std::byte> blob{};
};

struct PdRankTransferJob {
    std::uint32_t dst_rank = 0;
    PdPeerHandle remote_peer{};
    context::StorageTier tier = context::StorageTier::Device;
    std::vector<PdTransferOp> ops;
};

struct PdTransferResult {
    std::uint64_t transfer_id = 0;
    bool ok                   = true;
    bool remote_retired       = true;
    std::size_t bytes         = 0;
    double duration_ms        = 0.0;
    std::string backend;
    std::string error;
};

// Definitive inbound reader drain verdict returned when tearing down a disconnected remote peer.
enum class InboundDrainStatus : std::uint8_t {
    Drained,
    Pending,
};

// Pure-virtual port implemented by L1 comm::PdTransferHub and injected into GpuExecutionBackend.
class PdTransferPort {
public:
    virtual ~PdTransferPort()                                                  = default;
    [[nodiscard]] virtual std::vector<std::byte> export_transport_caps() const = 0;
    [[nodiscard]] virtual std::string
    select_preferred_backend(context::StorageTier tier, std::span<const std::byte> caps,
                             std::span<const std::string> exclude = {}) const   = 0;
    virtual void abort_pending_offer(const PdPeerHandle&, context::StorageTier) = 0;

    [[nodiscard]] virtual std::vector<std::byte>
    prepare_connect_offer(const PdPeerHandle& local, const PdPeerHandle& remote,
                          context::StorageTier tier, std::string_view backend_filter = {}) = 0;

    [[nodiscard]] virtual std::vector<std::byte>
    accept_peer(const PdPeerHandle& local, const PdPeerHandle& remote, context::StorageTier tier,
                std::span<const std::byte> client_offer) = 0;

    virtual std::string connect_peer(const PdPeerHandle& local, const PdPeerHandle& remote,
                                     context::StorageTier tier,
                                     std::span<const std::byte> server_answer) = 0;

    [[nodiscard]] virtual bool is_peer_connected(const PdPeerHandle& remote,
                                                 context::StorageTier tier) const noexcept = 0;

    [[nodiscard]] virtual std::uint64_t submit_pull(const PdPeerHandle& remote,
                                                    context::StorageTier tier,
                                                    std::span<const PdTransferOp> ops) = 0;

    virtual void poll_completions(std::vector<PdTransferResult>& out) = 0;

    virtual void disconnect_peer(const PdPeerHandle& remote, std::uint32_t deadline_ms) = 0;

    [[nodiscard]] virtual InboundDrainStatus
    disconnect_inbound(std::uint64_t instance_id, std::uint64_t incarnation_epoch) = 0;
};

} // namespace ninfer::model
