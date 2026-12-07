#pragma once

#include "ninfer/context/store.h"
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

    void set_l2_offload_busy(bool busy) noexcept {
        l2_offload_busy_.store(busy, std::memory_order_release);
    }

    [[nodiscard]] bool l2_offload_busy() const noexcept {
        return l2_offload_busy_.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool try_acquire(std::size_t bytes) noexcept;
    void on_complete(std::size_t bytes) noexcept;
    void refill_tick() noexcept;

    [[nodiscard]] std::size_t in_flight_bytes() const noexcept { return in_flight_bytes_; }
    [[nodiscard]] std::size_t remaining_tick_bytes() const noexcept { return remaining_tick_bytes_; }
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

// Abstract DMA / RDMA / IXLink transfer transport hook.
class TransferSubmitter {
public:
    virtual ~TransferSubmitter() = default;

    [[nodiscard]] virtual bool submit_copies(std::uint64_t transfer_id,
                                             std::span<const context::TransferCopy> copies) = 0;
    [[nodiscard]] virtual std::vector<std::uint64_t> poll_completed()                       = 0;

    [[nodiscard]] virtual bool request_release_export_lease(context::PeerId prefill_peer,
                                                            std::uint64_t export_lease_id) = 0;
};

struct RemoteTransferDesc {
    context::PeerId prefill_peer{};
    std::uint64_t remote_export_lease_id = 0;
    std::uint32_t replica_idx            = 0;
    std::vector<context::NodeId> node_ids;
    std::vector<context::TransferCopy> copies;
};

struct PdCoordinatorConfig {
    std::uint64_t default_lease_ttl_ns    = 30'000'000'000ULL;
    std::uint64_t transfer_timeout_ns     = 30'000'000'000ULL;
    std::uint64_t release_base_backoff_ns = 5'000'000ULL;
    std::uint64_t release_max_backoff_ns  = 500'000'000ULL;
    std::uint64_t release_max_horizon_ns  = 10'000'000'000ULL;
    std::uint32_t release_max_retries     = 8;
};

enum class PdImportPhase : std::uint8_t {
    Transferring,
    Imported,
    ReleaseRetrying,
    Completed,
    Failed,
};

struct PdFailedImport {
    std::uint64_t import_id     = 0;
    model::RequestId request_id = 0;
    std::string reason;
};

struct PdStats {
    std::uint64_t active_export_leases    = 0;
    std::uint64_t expired_export_leases   = 0;
    std::uint64_t quarantined_peers       = 0;
    std::uint64_t imports_started         = 0;
    std::uint64_t imports_ready           = 0;
    std::uint64_t imports_completed       = 0;
    std::uint64_t transfer_timeouts       = 0;
    std::uint64_t release_retry_attempts  = 0;
    std::uint64_t release_retry_exhausted = 0;
};

// Coordinates PD disaggregation export leases and AfterImport transfers.
// Owned exclusively by the single RT thread (zero cross-thread ContextStore races).
class PdCoordinator {
public:
    explicit PdCoordinator(TransferSubmitter* submitter = nullptr,
                           PdCoordinatorConfig config   = {}) noexcept;

    // Prefill Export side (records replica_idx for multi-replica domains).
    [[nodiscard]] std::uint64_t issue_export_lease(context::ContextStore& store,
                                                   context::PeerId decode_peer,
                                                   std::span<const context::NodeId> node_ids,
                                                   std::uint64_t now_ns, std::uint64_t ttl_ns = 0,
                                                   std::uint32_t replica_idx = 0);
    [[nodiscard]] bool release_export_lease(context::ContextStore& store, std::uint64_t lease_id,
                                            context::RetirementFence fence = {});
    [[nodiscard]] std::optional<std::uint32_t>
    export_lease_replica(std::uint64_t lease_id) const noexcept;

    std::size_t expire_export_leases(context::ContextStore& store, std::uint64_t now_ns,
                                     context::RetirementFence fence = {},
                                     std::optional<std::uint32_t> replica_filter = std::nullopt);
    std::size_t on_peer_disconnected(context::ContextStore& store, context::PeerId peer,
                                     std::optional<std::uint32_t> replica_filter = std::nullopt);
    std::size_t
    on_peer_quarantine_reclaimed(context::ContextStore& store, context::PeerId peer,
                                 context::RetirementFence fence              = {},
                                 std::optional<std::uint32_t> replica_filter = std::nullopt);

    // Decode AfterImport side.
    [[nodiscard]] std::uint64_t start_import(model::RequestId req_id, context::PeerId prefill_peer,
                                             std::uint64_t remote_export_lease_id,
                                             std::vector<context::TransferCopy> copies,
                                             std::uint64_t now_ns);
    void tick_imports(std::uint64_t now_ns);
    [[nodiscard]] std::vector<model::RequestId> poll_imported_requests();
    [[nodiscard]] std::vector<PdFailedImport> poll_failed_imports();
    [[nodiscard]] std::optional<PdImportPhase> import_phase(std::uint64_t import_id) const noexcept;
    [[nodiscard]] PdStats stats() const noexcept;

private:
    static constexpr std::size_t kMaxImportHistory = 4096;

    struct ExportLease {
        std::uint64_t lease_id           = 0;
        std::uint32_t replica_idx        = 0;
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
        std::uint64_t started_ns             = 0;
        std::uint32_t release_attempts       = 0;
        std::uint64_t release_started_ns     = 0;
        std::uint64_t next_retry_ns          = 0;
        bool ready_notified                  = false;
    };

    void archive_finished_import(std::uint64_t import_id, PdImportPhase final_phase);

    TransferSubmitter* submitter_ = nullptr;
    PdCoordinatorConfig config_{};
    std::uint64_t next_export_lease_id_ = 1;
    std::uint64_t next_import_id_       = 1;
    std::unordered_map<std::uint64_t, ExportLease> export_leases_;
    std::unordered_map<std::uint64_t, ImportRecord> imports_;
    std::deque<std::uint64_t> import_history_order_;
    std::unordered_map<std::uint64_t, PdImportPhase> import_history_;
    std::vector<model::RequestId> newly_imported_;
    std::vector<PdFailedImport> newly_failed_;
    PdStats stats_{};
};

// Pure-value async I/O job sent from RT thread -> BG thread (ZERO ContextStore* sharing!).
enum class BgJobKind : std::uint8_t {
    DemoteCopy,
    PromoteCopy,
};

struct BgTransferJob {
    BgJobKind kind                     = BgJobKind::DemoteCopy;
    std::uint64_t job_id               = 0;
    std::uint32_t replica_idx          = 0;
    context::MigrationId migration_id  = context::kInvalidId;
    context::NodeId node_id            = context::kInvalidId;
    std::vector<context::TransferCopy> copies;
    std::size_t total_bytes = 0;
};

enum class BgEventKind : std::uint8_t {
    TransferCompleted,
    TransferDeferred,
};

struct BgEvent {
    BgEventKind kind                  = BgEventKind::TransferCompleted;
    BgJobKind job_kind                = BgJobKind::DemoteCopy;
    std::uint64_t job_id              = 0;
    std::uint32_t replica_idx         = 0;
    context::MigrationId migration_id = context::kInvalidId;
    context::NodeId node_id           = context::kInvalidId;
    std::size_t bytes_moved           = 0;
    bool ok                           = true;
};

// Pure-value async transfer lane communicating with the RT plane strictly via lock-free SPSC rings.
// Never mutates ContextStore metadata directly 鈥?eliminates all RT/BG data races by construction.
class AsyncBackgroundPlane {
public:
    explicit AsyncBackgroundPlane(HostTransferPacerConfig pacer_cfg = {},
                                  TransferSubmitter* io_submitter   = nullptr,
                                  std::size_t ring_capacity         = 1024);
    ~AsyncBackgroundPlane();

    AsyncBackgroundPlane(const AsyncBackgroundPlane&)            = delete;
    AsyncBackgroundPlane& operator=(const AsyncBackgroundPlane&) = delete;

    [[nodiscard]] bool enqueue(BgTransferJob job);
    [[nodiscard]] bool poll_event(BgEvent& out);

    // Deterministic single pump for CPU unit tests (zero threads / zero sleep).
    std::size_t pump_once(std::uint64_t now_ns);

    void start();
    void stop();

    [[nodiscard]] HostTransferPacer& pacer() noexcept { return pacer_; }
    [[nodiscard]] const HostTransferPacer& pacer() const noexcept { return pacer_; }

private:
    bool try_execute_job(const BgTransferJob& job);

    HostTransferPacer pacer_;
    TransferSubmitter* io_submitter_ = nullptr;
    SpscRing<BgTransferJob> rt_to_bg_;
    SpscRing<BgEvent> bg_to_rt_;
    std::deque<BgTransferJob> deferred_jobs_;
    std::unordered_map<std::uint64_t, BgTransferJob> in_flight_io_;
    std::atomic<bool> stop_{false};
    std::thread worker_;
};

} // namespace ninfer::engine
