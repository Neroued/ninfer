#pragma once

#include "ninfer/context/store.h"
#include "ninfer/engine/engine.h"
#include "ninfer/model/contract.h"
#include "ninfer/target_traits.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ninfer::engine {

// Lock-free single-producer / single-consumer fixed-capacity ring buffer.
// Power-of-two capacity with cacheline-separated head and tail indices.
template <typename T>
class SpscRing {
public:
    explicit SpscRing(std::size_t min_capacity) {
        std::size_t cap = 2;
        while (cap < min_capacity) cap <<= 1;
        mask_ = cap - 1;
        buf_.resize(cap);
    }

    [[nodiscard]] std::size_t capacity() const noexcept { return buf_.size() - 1; }

    bool try_push(const T& item) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next = (tail + 1) & mask_;
        if (next == head_.load(std::memory_order_acquire)) return false;
        buf_[tail] = item;
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool try_push(T&& item) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);
        const std::size_t next = (tail + 1) & mask_;
        if (next == head_.load(std::memory_order_acquire)) return false;
        buf_[tail] = std::move(item);
        tail_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T& out) {
        const std::size_t head = head_.load(std::memory_order_relaxed);
        if (head == tail_.load(std::memory_order_acquire)) return false;
        out = std::move(buf_[head]);
        head_.store((head + 1) & mask_, std::memory_order_release);
        return true;
    }

    [[nodiscard]] bool empty() const noexcept {
        return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
    }

    [[nodiscard]] std::size_t size() const noexcept {
        const std::size_t t = tail_.load(std::memory_order_acquire);
        const std::size_t h = head_.load(std::memory_order_acquire);
        return (t - h) & mask_;
    }

private:
    std::size_t mask_ = 0;
    std::vector<T> buf_;
    alignas(64) std::atomic<std::size_t> head_{0};
    alignas(64) std::atomic<std::size_t> tail_{0};
};

// Bandwidth pacer protecting PCIe / unified memory bandwidth when Host offload is enabled.
struct HostTransferPacerConfig {
    bool enabled                    = TargetTraits::kSupportsHostOffload;
    std::size_t max_bytes_per_tick  = std::size_t{4} * 1024 * 1024;
    std::size_t max_in_flight_bytes = std::size_t{16} * 1024 * 1024;
};

class HostTransferPacer {
public:
    explicit HostTransferPacer(HostTransferPacerConfig config = {}) noexcept
        : config_(config), remaining_tick_bytes_(config.max_bytes_per_tick) {}

    [[nodiscard]] bool enabled() const noexcept { return config_.enabled; }

    // Called by real-time loop when L2 offload / hot PCIe compute needs priority.
    void set_l2_offload_busy(bool busy) noexcept {
        l2_offload_busy_.store(busy, std::memory_order_release);
    }

    [[nodiscard]] bool l2_offload_busy() const noexcept {
        return l2_offload_busy_.load(std::memory_order_acquire);
    }

    // Attempts to reserve transfer bytes for background migration.
    [[nodiscard]] bool try_acquire(std::size_t bytes) noexcept;
    void on_complete(std::size_t bytes) noexcept;
    void refill_tick() noexcept;

    [[nodiscard]] std::size_t in_flight_bytes() const noexcept { return in_flight_bytes_; }

    [[nodiscard]] std::size_t remaining_tick_bytes() const noexcept {
        return remaining_tick_bytes_;
    }

    [[nodiscard]] std::uint64_t yielded_count() const noexcept { return yielded_count_; }

    [[nodiscard]] std::uint64_t throttled_count() const noexcept { return throttled_count_; }

private:
    HostTransferPacerConfig config_;
    std::size_t remaining_tick_bytes_ = 0;
    std::size_t in_flight_bytes_      = 0;
    std::uint64_t yielded_count_      = 0;
    std::uint64_t throttled_count_    = 0;
    std::atomic<bool> l2_offload_busy_{false};
};

// Thin abstract transport hook used by PdCoordinator (mocked on CPU in unit tests; wired to
// real DMA / IXLink / RDMA transfer engines in later steps).
class TransferSubmitter {
public:
    virtual ~TransferSubmitter() = default;

    [[nodiscard]] virtual bool submit_copies(std::uint64_t transfer_id,
                                             std::span<const context::TransferCopy> copies) = 0;
    [[nodiscard]] virtual std::vector<std::uint64_t> poll_completed()                       = 0;

    // Requests Prefill peer to release an export lease. Returning false triggers bounded
    // exponential-backoff retry inside PdCoordinator.
    [[nodiscard]] virtual bool request_release_export_lease(context::PeerId prefill_peer,
                                                            std::uint64_t export_lease_id) = 0;
};

struct PdCoordinatorConfig {
    std::uint64_t default_lease_ttl_ns    = 30'000'000'000ULL;
    std::uint64_t release_base_backoff_ns = 100'000'000ULL;     // 100 ms
    std::uint64_t release_max_backoff_ns  = 2'000'000'000ULL;   // 2 s cap
    std::uint64_t release_max_horizon_ns  = 120'000'000'000ULL; // 120 s horizon
    std::uint32_t release_max_retries     = 8;
};

enum class PdImportPhase : std::uint8_t {
    Transferring,
    Imported,
    ReleaseRetrying,
    Completed,
    Failed,
};

struct PdStats {
    std::uint64_t active_export_leases    = 0;
    std::uint64_t expired_export_leases   = 0;
    std::uint64_t quarantined_peers       = 0;
    std::uint64_t imports_started         = 0;
    std::uint64_t imports_ready           = 0;
    std::uint64_t imports_completed       = 0;
    std::uint64_t release_retry_attempts  = 0;
    std::uint64_t release_retry_exhausted = 0;
};

// Pure control-plane PD coordinator:
// - Prefill export leases with (instance_id, incarnation_epoch) + TTL + peer quarantine.
// - Decode AfterImport state machine with bounded exponential-backoff release retry queue.
class PdCoordinator {
public:
    explicit PdCoordinator(TransferSubmitter* submitter = nullptr,
                           PdCoordinatorConfig config   = {}) noexcept;

    // Prefill export side.
    [[nodiscard]] std::uint64_t issue_export_lease(context::ContextStore& store,
                                                   context::PeerId decode_peer,
                                                   std::span<const context::NodeId> node_ids,
                                                   std::uint64_t now_ns, std::uint64_t ttl_ns = 0);
    bool release_export_lease(context::ContextStore& store, std::uint64_t lease_id,
                              context::RetirementFence fence = {});
    std::size_t expire_export_leases(context::ContextStore& store, std::uint64_t now_ns,
                                     context::RetirementFence fence = {});
    std::size_t on_peer_disconnected(context::ContextStore& store, context::PeerId peer);
    std::size_t on_peer_quarantine_reclaimed(context::ContextStore& store, context::PeerId peer,
                                             context::RetirementFence fence = {});

    // Decode AfterImport side.
    [[nodiscard]] std::uint64_t start_import(model::RequestId req_id, context::PeerId prefill_peer,
                                             std::uint64_t remote_export_lease_id,
                                             std::vector<context::TransferCopy> copies,
                                             std::uint64_t now_ns);
    void tick_imports(std::uint64_t now_ns);
    [[nodiscard]] std::vector<model::RequestId> poll_imported_requests();
    [[nodiscard]] std::optional<PdImportPhase> import_phase(std::uint64_t import_id) const noexcept;
    [[nodiscard]] PdStats stats() const noexcept;

private:
    struct ExportLease {
        std::uint64_t lease_id           = 0;
        context::ReaderLeaseId reader_id = context::kInvalidId;
        context::PeerId peer{};
        std::uint64_t expires_at_ns = 0;
        bool quarantined            = false;
    };

    struct ImportRecord {
        std::uint64_t import_id     = 0;
        model::RequestId request_id = 0;
        context::PeerId prefill_peer{};
        std::uint64_t remote_export_lease_id = 0;
        PdImportPhase phase                  = PdImportPhase::Transferring;
        std::uint32_t release_attempts       = 0;
        std::uint64_t release_started_ns     = 0;
        std::uint64_t next_retry_ns          = 0;
        bool ready_notified                  = false;
    };

    TransferSubmitter* submitter_ = nullptr;
    PdCoordinatorConfig config_{};
    std::uint64_t next_export_lease_id_ = 1;
    std::uint64_t next_import_id_       = 1;
    std::unordered_map<std::uint64_t, ExportLease> export_leases_;
    std::unordered_map<std::uint64_t, ImportRecord> imports_;
    std::vector<model::RequestId> newly_imported_;
    PdStats stats_{};
};

enum class BgCommandKind : std::uint8_t {
    DemoteNodeToHost,
    EvictLowWatermark,
    TickPd,
};

struct BgCommand {
    BgCommandKind kind              = BgCommandKind::TickPd;
    std::uint32_t replica_idx       = 0;
    context::NodeId node_id         = context::kInvalidId;
    context::MigrationTarget target = context::MigrationTarget::PagedBlock;
    std::size_t target_bytes        = 0;
    std::uint64_t now_ns            = 0;
};

enum class BgEventKind : std::uint8_t {
    DemotionCompleted,
    DemotionDeferred,
    EvictionCompleted,
    PdTicked,
};

struct BgEvent {
    BgEventKind kind          = BgEventKind::PdTicked;
    std::uint32_t replica_idx = 0;
    context::NodeId node_id   = context::kInvalidId;
    std::size_t bytes_moved   = 0;
};

// Async background lane communicating with real-time plane strictly via lock-free SPSC rings.
class AsyncBackgroundPlane {
public:
    AsyncBackgroundPlane(std::vector<context::ContextStore*> stores,
                         HostTransferPacerConfig pacer_cfg = {}, PdCoordinator* pd = nullptr,
                         std::size_t ring_capacity = 1024);
    ~AsyncBackgroundPlane();

    AsyncBackgroundPlane(const AsyncBackgroundPlane&)            = delete;
    AsyncBackgroundPlane& operator=(const AsyncBackgroundPlane&) = delete;

    // Non-blocking lock-free enqueue from real-time thread.
    [[nodiscard]] bool enqueue(BgCommand cmd);

    // Non-blocking lock-free poll of completed background events from real-time thread.
    [[nodiscard]] bool poll_event(BgEvent& out);

    // Deterministic single pump for CPU unit tests (zero threads / zero sleep).
    std::size_t pump_once(std::uint64_t now_ns);

    // Optional dedicated background thread lifecycle.
    void start();
    void stop();

    [[nodiscard]] HostTransferPacer& pacer() noexcept { return pacer_; }

    [[nodiscard]] const HostTransferPacer& pacer() const noexcept { return pacer_; }

private:
    bool try_execute_demote(const BgCommand& cmd);

    std::vector<context::ContextStore*> stores_;
    HostTransferPacer pacer_;
    PdCoordinator* pd_ = nullptr;
    SpscRing<BgCommand> rt_to_bg_;
    SpscRing<BgEvent> bg_to_rt_;
    std::deque<BgCommand> deferred_demotes_;
    std::atomic<bool> stop_{false};
    std::thread worker_;
};

// Thin two-thread wrapper combining EngineCore (RT lane) and AsyncBackgroundPlane (BG lane).
class EngineRuntime {
public:
    EngineRuntime(EngineCore& core, HostTransferPacerConfig pacer_cfg = {},
                  PdCoordinator* pd = nullptr);
    ~EngineRuntime();

    EngineRuntime(const EngineRuntime&)            = delete;
    EngineRuntime& operator=(const EngineRuntime&) = delete;

    void start();
    void stop();

    [[nodiscard]] bool running() const noexcept { return running_.load(std::memory_order_acquire); }

    [[nodiscard]] AsyncBackgroundPlane& background() noexcept { return *bg_; }

private:
    EngineCore& core_;
    std::unique_ptr<AsyncBackgroundPlane> bg_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> running_{false};
    std::thread rt_thread_;
};

} // namespace ninfer::engine
