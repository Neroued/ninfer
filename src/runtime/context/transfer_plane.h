#pragma once

#include "core/dtype.h"
#include "ninfer/deployment.h"
#include "ninfer/types.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace ninfer::runtime::context_plane {

// Polymorphic sequence context object categories (AR-5):
// Never assumes sequence state == KV-only; natively covers Qwen4Exp (GDN+Conv+QSA+MTP) and
// GLM5Next (KDA+Conv+MLA+MTP/DFlash) full-state migration!
enum class ContextObjectKind : std::uint8_t {
    KvCachePages    = 0,
    RecurrentState  = 1, // GDN / KDA recurrent state tensors
    ConvState       = 2, // Causal / short convolution rolling tail state
    DraftCachePages = 3, // MTP / DFlash draft cache pages
};

[[nodiscard]] constexpr const char* context_object_kind_name(ContextObjectKind kind) noexcept {
    switch (kind) {
    case ContextObjectKind::KvCachePages:
        return "kv_cache_pages";
    case ContextObjectKind::RecurrentState:
        return "recurrent_state";
    case ContextObjectKind::ConvState:
        return "conv_state";
    case ContextObjectKind::DraftCachePages:
        return "draft_cache_pages";
    }
    return "unknown";
}

// Self-describing layout of one state object slice for heterogeneous P/D topology remapping
// (e.g., P(TP2) -> D(DP8/TP1) or P(TP4) -> D(TP2)).
struct StateTensorLayout {
    std::uint32_t layer_begin          = 0;
    std::uint32_t layer_end            = 0;
    std::uint32_t head_begin           = 0;
    std::uint32_t head_end             = 0;
    std::uint32_t total_heads          = 0;
    std::uint32_t token_begin          = 0;
    std::uint32_t token_end            = 0;
    std::uint32_t page_size_tokens     = 1;
    DType dtype                        = DType::BF16;
    std::uint32_t bytes_per_layer_head = 0; // Byte stride for 1 (layer, head) slice across tokens

    [[nodiscard]] std::uint32_t layer_count() const noexcept {
        return layer_end > layer_begin ? layer_end - layer_begin : 0U;
    }
    [[nodiscard]] std::uint32_t head_count() const noexcept {
        return head_end > head_begin ? head_end - head_begin : 0U;
    }
    [[nodiscard]] std::size_t expected_bytes() const noexcept {
        return std::size_t(layer_count()) * std::size_t(head_count()) *
               std::size_t(bytes_per_layer_head);
    }

    friend bool operator==(const StateTensorLayout&, const StateTensorLayout&) noexcept = default;
};

// Optional pre-registered symmetric DMA window binding (zero-CU Copy Engine IPC/RDMA hook).
struct TransferWindowBinding {
    std::uint64_t window_id   = 0; // Matches distributed::SymmetricWindowHandle::id
    std::uint64_t offset_bytes = 0;
    bool valid() const noexcept { return window_id != 0; }
};

struct StateTransferObject {
    std::uint32_t object_id      = 0;
    ContextObjectKind kind       = ContextObjectKind::KvCachePages;
    StateTensorLayout layout;
    std::uint32_t src_rank       = 0;
    std::size_t payload_bytes    = 0;
    std::uint64_t checksum_fnv64 = 0;
    TransferWindowBinding src_window;
    TransferWindowBinding dst_window;
};

// One exact byte-level remap instruction produced when mapping source objects from P(src_tp)
// onto destination rank buffers in D(dst_tp).
struct HeterogeneousRemapSlice {
    std::uint32_t src_object_id = 0;
    std::uint32_t layer         = 0;
    std::uint32_t head_begin    = 0;
    std::uint32_t head_count    = 0;
    std::uint32_t dst_rank      = 0;
    std::size_t src_byte_offset = 0;
    std::size_t dst_byte_offset = 0;
    std::size_t copy_bytes      = 0;
};

// Computes exact byte-range copy instructions remapping polymorphic state objects from arbitrary
// P(src_tp) head partitions onto arbitrary D(dst_tp) head partitions. Validates 100% coverage with
// zero gaps or overlaps.
[[nodiscard]] std::vector<HeterogeneousRemapSlice>
plan_heterogeneous_state_remap(std::span<const StateTransferObject> src_objects,
                               std::uint32_t dst_tp_size);

// Applies planned remap slices into per-dst-rank contiguous destination buffers.
void apply_heterogeneous_state_remap(
    std::span<const HeterogeneousRemapSlice> plan,
    const std::unordered_map<std::uint32_t, std::span<const std::byte>>& src_buffers,
    std::span<std::span<std::byte>> dst_rank_buffers);

// Deterministic FNV-1a 64-bit checksum for transport integrity verification.
[[nodiscard]] std::uint64_t compute_transfer_checksum(std::span<const std::byte> data) noexcept;

struct SequenceContextTransferRequest {
    std::uint64_t transfer_id          = 0;
    std::uint64_t request_id           = 0;
    std::uint32_t src_replica_id       = 0;
    std::uint32_t dst_replica_id       = 0;
    std::uint32_t prompt_tokens        = 0;
    TokenId handoff_token              = 0;
    std::uint32_t src_tp_size          = 1;
    std::uint32_t dst_tp_size          = 1;
    std::vector<StateTransferObject> objects;

    [[nodiscard]] std::size_t total_payload_bytes() const noexcept {
        std::size_t sum = 0;
        for (const auto& o : objects) sum += o.payload_bytes;
        return sum;
    }
};

struct TransferExecutionHint {
    bool prefer_copy_engine = true; // Route through 0-CU Copy Engine when hardware supports it
    bool allow_rdma         = true;
    std::uint32_t priority  = 0;
};

struct ReceivedTransferObject {
    std::uint64_t transfer_id = 0;
    StateTransferObject meta;
    std::vector<std::byte> payload;
};

// Pluggable P -> D KV/State transfer transport SPI.
// Home/reference implementation: TcpKvTransferTransport (POSIX non-blocking TCP sockets).
// Future Track B implementation: DirectIpcCeTransferTransport (SymmetricWindow + 0-CU CE DMA).
class KvTransferTransport {
public:
    virtual ~KvTransferTransport() = default;

    [[nodiscard]] virtual std::string name() const = 0;
    [[nodiscard]] virtual bool supports_zero_cu_ce() const noexcept { return false; }

    // P-side: asynchronously enqueues/pushes one polymorphic state object to destination endpoint.
    virtual void push_object(std::uint64_t transfer_id, const StateTransferObject& meta,
                             std::span<const std::byte> payload,
                             TransferExecutionHint hint = {}) = 0;

    // D-side: polls one completed incoming state object (non-blocking).
    [[nodiscard]] virtual std::optional<ReceivedTransferObject> poll_received() = 0;

    // Level-triggered readiness fd for reactor/epoll integration (-1 if unavailable).
    [[nodiscard]] virtual int poll_fd() const noexcept { return -1; }

    // Cancels any pending outbound/inbound buffers for `transfer_id`.
    virtual void cancel_transfer(std::uint64_t transfer_id) noexcept = 0;
};

// Production reference TCP transport (POSIX AF_INET loopback/LAN, zero external deps).
class TcpKvTransferTransport final : public KvTransferTransport {
public:
    // Receiver mode: binds TCP listen socket on `bind_host:port` (port=0 picks ephemeral port).
    [[nodiscard]] static std::unique_ptr<TcpKvTransferTransport>
    create_receiver(const std::string& bind_host = "127.0.0.1", std::uint16_t port = 0);

    // Sender mode: connects to receiver at `remote_host:remote_port`.
    [[nodiscard]] static std::unique_ptr<TcpKvTransferTransport>
    create_sender(const std::string& remote_host, std::uint16_t remote_port);

    ~TcpKvTransferTransport() override;
    TcpKvTransferTransport(const TcpKvTransferTransport&)            = delete;
    TcpKvTransferTransport& operator=(const TcpKvTransferTransport&) = delete;

    [[nodiscard]] std::string name() const override { return "tcp_kv_transfer"; }
    [[nodiscard]] std::uint16_t listen_port() const noexcept;
    [[nodiscard]] bool is_connected() const noexcept;

    void push_object(std::uint64_t transfer_id, const StateTransferObject& meta,
                     std::span<const std::byte> payload, TransferExecutionHint hint = {}) override;
    [[nodiscard]] std::optional<ReceivedTransferObject> poll_received() override;
    [[nodiscard]] int poll_fd() const noexcept override;
    void cancel_transfer(std::uint64_t transfer_id) noexcept override;
    void close() noexcept;

private:
    struct Impl;
    explicit TcpKvTransferTransport(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

enum class TransferState : std::uint8_t {
    Reserved     = 0,
    Transferring = 1,
    Ready        = 2,
    Committed    = 3,
    Cancelled    = 4,
    Failed       = 5,
};

struct TransferRecord {
    SequenceContextTransferRequest request;
    TransferState state           = TransferState::Reserved;
    std::size_t reserved_bytes    = 0;
    std::size_t received_objects  = 0;
    std::string error_message;
    std::unordered_map<std::uint32_t, std::vector<std::byte>> received_payloads;
};

// Orchestrates non-blocking PD handoff lifecycle:
//   Reserve D slot -> Async push polymorphic objects (KV+Recurrent+Conv+Draft) ->
//   Checksum & heterogeneous validation -> TransferReady -> Commit Decode handoff & reclaim P!
// Guarantees zero leaked reservations on cancel, checksum mismatch, or peer disconnect.
class KvTransferPlane {
public:
    struct Callbacks {
        std::function<void(std::uint64_t transfer_id, std::uint64_t request_id)> on_prefill_reclaim;
        std::function<void(std::uint64_t transfer_id, std::uint64_t request_id)> on_decode_release;
    };

    explicit KvTransferPlane(std::size_t decode_staging_budget_bytes, Callbacks callbacks = {});

    // Step 1: Reserves destination Decode capacity for an incoming polymorphic transfer.
    // Returns false if D staging budget is currently exhausted (backpressure without crash).
    [[nodiscard]] bool reserve_decode_slot(SequenceContextTransferRequest request);

    // Step 2 (P-side): Pushes all objects through `transport` with Copy-Engine execution hint.
    void push_all(std::uint64_t transfer_id, KvTransferTransport& transport,
                  const std::unordered_map<std::uint32_t, std::span<const std::byte>>& object_data,
                  TransferExecutionHint hint = {});

    // Step 3 (D-side): Drains ready incoming objects from `transport`, verifies checksums, and
    // returns `transfer_id`s that just transitioned to `TransferState::Ready`.
    [[nodiscard]] std::vector<std::uint64_t> poll_receive(KvTransferTransport& transport);

    // Step 4: Atomically hands off a `Ready` transfer to Decode execution and triggers P reclaim!
    // Returns the completed received object map so D materializes into its local pools.
    [[nodiscard]] std::unordered_map<std::uint32_t, std::vector<std::byte>>
    commit_decode_handoff(std::uint64_t transfer_id);

    // Releases Decode staging reservation after Decode finishes materializing or request exits.
    void release_decode_staging(std::uint64_t transfer_id);

    // Cancels an in-flight/reserved transfer and immediately reclaims BOTH P and D resources.
    void cancel(std::uint64_t transfer_id, KvTransferTransport* transport = nullptr,
                std::string reason = "cancelled");

    // Fails and reclaims all non-committed transfers involving a disconnected replica.
    [[nodiscard]] std::vector<std::uint64_t>
    on_replica_disconnected(std::uint32_t replica_id, KvTransferTransport* transport = nullptr);

    [[nodiscard]] std::optional<TransferState> state_of(std::uint64_t transfer_id) const noexcept;
    [[nodiscard]] const TransferRecord* find(std::uint64_t transfer_id) const noexcept;
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    [[nodiscard]] std::size_t active_transfers() const noexcept;

private:
    void fail_and_reclaim(TransferRecord& rec, TransferState terminal, std::string reason,
                          KvTransferTransport* transport);

    std::size_t budget_bytes_   = 0;
    std::size_t reserved_bytes_ = 0;
    Callbacks callbacks_;
    std::unordered_map<std::uint64_t, TransferRecord> records_;
};

} // namespace ninfer::runtime::context_plane
