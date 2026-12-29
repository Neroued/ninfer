#pragma once

#include "ninfer/context/store.h"
#include "ninfer/core/ring_buffer.h"
#include "ninfer/model/contract.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ninfer::engine {

using ninfer::SpscRing;

struct HostTransferPacerConfig {
    bool enabled                              = false;
    std::size_t max_bytes_per_tick            = std::size_t{4} * 1024 * 1024;
    std::size_t max_in_flight_bytes           = std::size_t{16} * 1024 * 1024;
    std::atomic<bool>* external_l2_offload_busy = nullptr;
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
        return l2_offload_busy_.load(std::memory_order_acquire) ||
               (config_.external_l2_offload_busy != nullptr &&
                config_.external_l2_offload_busy->load(std::memory_order_acquire));
    }

    [[nodiscard]] bool try_acquire(std::size_t bytes) noexcept;
    void on_complete(std::size_t bytes) noexcept;
    void refill_tick() noexcept;

    [[nodiscard]] std::size_t in_flight_bytes() const noexcept {
        return in_flight_bytes_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::size_t remaining_tick_bytes() const noexcept {
        return remaining_tick_bytes_;
    }

    [[nodiscard]] std::uint64_t yielded_count() const noexcept {
        return yielded_count_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] std::uint64_t throttled_count() const noexcept {
        return throttled_count_.load(std::memory_order_relaxed);
    }

private:
    HostTransferPacerConfig config_;
    std::size_t remaining_tick_bytes_           = 0;
    // The background thread is the sole writer. Runtime snapshots sample these counters.
    std::atomic<std::size_t> in_flight_bytes_   = 0;
    std::atomic<std::uint64_t> yielded_count_   = 0;
    std::atomic<std::uint64_t> throttled_count_ = 0;
    std::atomic<bool> l2_offload_busy_{false};
};

// Abstract DMA / RDMA / interconnect transfer transport hook.
class TransferSubmitter {
public:
    virtual ~TransferSubmitter() = default;

    [[nodiscard]] virtual bool submit_copies(std::uint64_t transfer_id,
                                             std::span<const context::TransferCopy> copies) = 0;
    [[nodiscard]] virtual bool
    submit_copies_for_replica(std::uint64_t transfer_id, std::uint32_t /*replica_idx*/,
                              std::span<const context::TransferCopy> copies) {
        return submit_copies(transfer_id, copies);
    }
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
    std::uint64_t active_imports          = 0;
    std::uint64_t imports_started         = 0;
    std::uint64_t imports_ready           = 0;
    std::uint64_t imports_completed       = 0;
    std::uint64_t transfer_timeouts       = 0;
    std::uint64_t release_retry_attempts  = 0;
    std::uint64_t release_retry_exhausted = 0;
    std::uint64_t bytes_imported          = 0;
    double pull_duration_ms_total         = 0.0;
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
    static constexpr std::uint64_t kPdTransferIdBit = (std::uint64_t{1} << 63U);

    void on_transfer_completed(std::uint64_t transfer_id, std::uint64_t now_ns);
    void tick_imports(std::uint64_t now_ns, bool poll_submitter = true);
    [[nodiscard]] std::vector<model::RequestId> poll_imported_requests();
    [[nodiscard]] std::vector<PdFailedImport> poll_failed_imports();
    [[nodiscard]] std::optional<PdImportPhase> import_phase(std::uint64_t import_id) const noexcept;
    [[nodiscard]] PdStats stats() const noexcept;

private:
    static constexpr std::size_t kMaxImportHistory = 4096;

    struct ExportLease {
        std::uint64_t lease_id                = 0;
        std::uint32_t replica_idx             = 0;
        context::ReaderLeaseId reader_id      = context::kInvalidId;
        context::ReaderLeaseId host_reader_id = context::kInvalidId;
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
    std::size_t total_bytes  = 0;
    std::uint64_t started_ns = 0;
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
    std::uint64_t elapsed_ns          = 0;
    bool ok                           = true;
};

// Pure-value async transfer lane communicating with the RT plane strictly via lock-free SPSC rings.
// Never mutates ContextStore metadata directly — eliminates all RT/BG data races by construction.
class AsyncBackgroundPlane {
public:
    explicit AsyncBackgroundPlane(HostTransferPacerConfig pacer_cfg = {},
                                  TransferSubmitter* io_submitter   = nullptr,
                                  std::size_t ring_capacity         = 1024,
                                  bool allow_mock_host_transfers    = false);
    ~AsyncBackgroundPlane();

    AsyncBackgroundPlane(const AsyncBackgroundPlane&)            = delete;
    AsyncBackgroundPlane& operator=(const AsyncBackgroundPlane&) = delete;

    [[nodiscard]] bool enqueue(BgTransferJob job);
    [[nodiscard]] bool poll_event(BgEvent& out);

    // Deterministic single pump for CPU unit tests (zero threads / zero sleep).
    void on_transfer_completed(std::uint64_t job_id, std::uint64_t now_ns = 0);
    std::size_t pump_once(std::uint64_t now_ns, bool poll_submitter = true);

    // Optional callback invoked whenever a non-deferred event is pushed to the RT ring.
    // Must be configured while stopped (before start()).
    void set_event_wakeup(std::function<void()> cb);

    void start();
    void stop();

    [[nodiscard]] HostTransferPacer& pacer() noexcept { return pacer_; }
    [[nodiscard]] const HostTransferPacer& pacer() const noexcept { return pacer_; }

private:
    bool try_execute_job(const BgTransferJob& job, std::uint64_t now_ns);

    HostTransferPacer pacer_;
    TransferSubmitter* io_submitter_ = nullptr;
    bool allow_mock_host_transfers_;
    SpscRing<BgTransferJob> rt_to_bg_;
    SpscRing<BgEvent> bg_to_rt_;
    void push_event(BgEvent ev);
    void flush_pending_events();

    std::deque<BgTransferJob> deferred_promotes_;
    std::deque<BgTransferJob> deferred_demotes_;
    std::deque<BgEvent> pending_events_;
    std::unordered_map<std::uint64_t, BgTransferJob> in_flight_io_;
    std::function<void()> on_event_ready_;
    std::atomic<bool> stop_{false};
    std::thread worker_;
};

} // namespace ninfer::engine
