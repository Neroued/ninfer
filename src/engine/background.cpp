#include "ninfer/engine/background.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace ninfer::engine {

bool HostTransferPacer::try_acquire(std::size_t bytes) noexcept {
    if (!config_.enabled) return true;
    if (l2_offload_busy()) {
        yielded_count_.store(yielded_count() + 1, std::memory_order_relaxed);
        return false;
    }
    // R5: Allow an oversized single transfer (e.g., 64-96 MiB StateImage > 4 MiB tick budget)
    // whenever idle with fresh tick budget so large checkpoints never deadlock permanently!
    const auto active = in_flight_bytes();
    const bool oversized_allowed =
        (active == 0 && remaining_tick_bytes_ > 0 &&
         (bytes > config_.max_bytes_per_tick || bytes > config_.max_in_flight_bytes));
    if (!oversized_allowed &&
        (bytes > remaining_tick_bytes_ || active + bytes > config_.max_in_flight_bytes)) {
        throttled_count_.store(throttled_count() + 1, std::memory_order_relaxed);
        return false;
    }
    remaining_tick_bytes_ = (bytes >= remaining_tick_bytes_) ? 0 : (remaining_tick_bytes_ - bytes);
    in_flight_bytes_.store(active + bytes, std::memory_order_relaxed);
    return true;
}

void HostTransferPacer::on_complete(std::size_t bytes) noexcept {
    if (!config_.enabled) return;
    const auto active = in_flight_bytes();
    in_flight_bytes_.store(active >= bytes ? active - bytes : 0, std::memory_order_relaxed);
}

void HostTransferPacer::refill_tick() noexcept {
    remaining_tick_bytes_ = config_.max_bytes_per_tick;
}

PdCoordinator::PdCoordinator(TransferSubmitter* submitter, PdCoordinatorConfig config) noexcept
    : submitter_(submitter), config_(config) {}

std::uint64_t PdCoordinator::issue_export_lease(context::ContextStore& store,
                                                context::PeerId decode_peer,
                                                std::span<const context::NodeId> node_ids,
                                                std::uint64_t now_ns, std::uint64_t ttl_ns,
                                                std::uint32_t replica_idx) {
    const context::ReaderLeaseId reader_id =
        store.acquire_remote_reader(decode_peer, context::StorageTier::Device, node_ids);
    context::ReaderLeaseId host_reader_id = context::kInvalidId;
    if (store.schema().has_host_direct_tracks) {
        host_reader_id =
            store.acquire_remote_reader(decode_peer, context::StorageTier::Host, node_ids);
    }
    const std::uint64_t lease_id      = next_export_lease_id_++;
    const std::uint64_t effective_ttl = ttl_ns > 0 ? ttl_ns : config_.default_lease_ttl_ns;

    ExportLease lease;
    lease.lease_id       = lease_id;
    lease.replica_idx    = replica_idx;
    lease.reader_id      = reader_id;
    lease.host_reader_id = host_reader_id;
    lease.peer           = decode_peer;
    lease.expires_at_ns  = now_ns + effective_ttl;
    export_leases_.emplace(lease_id, lease);
    ++stats_.active_export_leases;
    return lease_id;
}

std::optional<std::uint32_t>
PdCoordinator::export_lease_replica(std::uint64_t lease_id) const noexcept {
    const auto it = export_leases_.find(lease_id);
    if (it == export_leases_.end()) return std::nullopt;
    return it->second.replica_idx;
}

bool PdCoordinator::release_export_lease(context::ContextStore& store, std::uint64_t lease_id,
                                         context::RetirementFence fence) {
    const auto it = export_leases_.find(lease_id);
    if (it == export_leases_.end() || it->second.quarantined) return false;
    store.release_remote_reader(it->second.reader_id, fence);
    if (it->second.host_reader_id != context::kInvalidId) {
        store.release_remote_reader(it->second.host_reader_id, fence);
    }
    export_leases_.erase(it);
    if (stats_.active_export_leases > 0) --stats_.active_export_leases;
    return true;
}

std::size_t PdCoordinator::expire_export_leases(context::ContextStore& store, std::uint64_t now_ns,
                                                context::RetirementFence fence,
                                                std::optional<std::uint32_t> replica_filter) {
    (void)fence;
    std::vector<std::uint64_t> expired;
    for (const auto& [id, lease] : export_leases_) {
        if (replica_filter.has_value() && lease.replica_idx != *replica_filter) continue;
        if (!lease.quarantined && now_ns >= lease.expires_at_ns) { expired.push_back(id); }
    }
    // R6: Lease expiry alone cannot prove remote RDMA stopped; quarantine peer until teardown!
    for (std::uint64_t id : expired) {
        const auto it = export_leases_.find(id);
        if (it == export_leases_.end() || it->second.quarantined) continue;
        const context::PeerId peer = it->second.peer;
        (void)store.quarantine_peer(peer);
        for (auto& [lid, lrec] : export_leases_) {
            (void)lid;
            if (replica_filter.has_value() && lrec.replica_idx != *replica_filter) continue;
            if (lrec.peer == peer && !lrec.quarantined) { lrec.quarantined = true; }
        }
        ++stats_.expired_export_leases;
        ++stats_.quarantined_peers;
    }
    return expired.size();
}

std::size_t PdCoordinator::on_peer_disconnected(context::ContextStore& store,
                                                context::PeerId peer,
                                                std::optional<std::uint32_t> replica_filter) {
    const std::size_t quarantined_slots = store.quarantine_peer(peer);
    bool any_marked                     = false;
    for (auto& [id, lease] : export_leases_) {
        (void)id;
        if (replica_filter.has_value() && lease.replica_idx != *replica_filter) continue;
        if (lease.peer == peer && !lease.quarantined) {
            lease.quarantined = true;
            any_marked        = true;
        }
    }
    if (any_marked || quarantined_slots > 0) ++stats_.quarantined_peers;
    return quarantined_slots;
}

std::size_t PdCoordinator::on_peer_quarantine_reclaimed(context::ContextStore& store,
                                                        context::PeerId peer,
                                                        context::RetirementFence fence,
                                                        std::optional<std::uint32_t> replica_filter) {
    const std::size_t released = store.release_quarantined_peer(peer, fence);
    const std::size_t removed  = std::erase_if(export_leases_, [&](const auto& kv) {
        if (replica_filter.has_value() && kv.second.replica_idx != *replica_filter) return false;
        return kv.second.peer == peer && kv.second.quarantined;
    });
    if (stats_.active_export_leases >= removed) {
        stats_.active_export_leases -= removed;
    } else {
        stats_.active_export_leases = 0;
    }
    return released;
}

void PdCoordinator::archive_finished_import(std::uint64_t import_id, PdImportPhase final_phase) {
    if (import_history_.emplace(import_id, final_phase).second) {
        import_history_order_.push_back(import_id);
        while (import_history_order_.size() > kMaxImportHistory) {
            import_history_.erase(import_history_order_.front());
            import_history_order_.pop_front();
        }
    } else {
        import_history_[import_id] = final_phase;
    }
}

std::uint64_t PdCoordinator::start_import(model::RequestId req_id, context::PeerId prefill_peer,
                                          std::uint64_t remote_export_lease_id,
                                          std::vector<context::TransferCopy> copies,
                                          std::uint64_t now_ns) {
    if (!submitter_) {
        throw std::logic_error("PdCoordinator::start_import requires a TransferSubmitter");
    }
    const std::uint64_t import_id = (next_import_id_++) | kPdTransferIdBit;
    if (!submitter_->submit_copies(import_id, copies)) {
        throw std::runtime_error("PdCoordinator::start_import TransferSubmitter rejected copies");
    }

    ImportRecord rec;
    rec.import_id              = import_id;
    rec.request_id             = req_id;
    rec.prefill_peer           = prefill_peer;
    rec.remote_export_lease_id = remote_export_lease_id;
    rec.phase                  = PdImportPhase::Transferring;
    rec.started_ns             = now_ns;
    rec.next_retry_ns          = now_ns;
    imports_.emplace(import_id, std::move(rec));
    ++stats_.imports_started;
    return import_id;
}

void PdCoordinator::on_transfer_completed(std::uint64_t done_id, std::uint64_t now_ns) {
    const auto it = imports_.find(done_id);
    if (it == imports_.end()) return;
    auto& rec = it->second;
    if (rec.phase != PdImportPhase::Transferring) return;
    rec.phase              = PdImportPhase::Imported;
    rec.release_started_ns = now_ns;
    rec.next_retry_ns      = now_ns;
    if (!rec.ready_notified) {
        rec.ready_notified = true;
        newly_imported_.push_back(rec.request_id);
        ++stats_.imports_ready;
    }
}

void PdCoordinator::tick_imports(std::uint64_t now_ns, bool poll_submitter) {
    if (!submitter_ || imports_.empty()) return;

    if (poll_submitter) {
        for (std::uint64_t done_id : submitter_->poll_completed()) {
            on_transfer_completed(done_id, now_ns);
        }
    }

    // 2. Check transfer timeouts and drive capped exponential-backoff remote lease release queue.
    std::vector<std::pair<std::uint64_t, PdImportPhase>> to_prune;
    for (auto& [id, rec] : imports_) {
        if (rec.phase == PdImportPhase::Transferring) {
            if (config_.transfer_timeout_ns > 0 && now_ns >= rec.started_ns &&
                (now_ns - rec.started_ns) >= config_.transfer_timeout_ns) {
                rec.phase = PdImportPhase::Failed;
                ++stats_.transfer_timeouts;
                newly_failed_.push_back({rec.import_id, rec.request_id, "PD KV transfer timed out"});
                to_prune.emplace_back(id, PdImportPhase::Failed);
            }
            continue;
        }
        if (rec.phase != PdImportPhase::Imported && rec.phase != PdImportPhase::ReleaseRetrying) {
            continue;
        }
        if (now_ns < rec.next_retry_ns) continue;

        ++rec.release_attempts;
        ++stats_.release_retry_attempts;
        if (submitter_->request_release_export_lease(rec.prefill_peer,
                                                     rec.remote_export_lease_id)) {
            rec.phase = PdImportPhase::Completed;
            ++stats_.imports_completed;
            to_prune.emplace_back(id, PdImportPhase::Completed);
        } else {
            const bool over_retries = rec.release_attempts >= config_.release_max_retries;
            const bool over_horizon =
                config_.release_max_horizon_ns > 0 && now_ns >= rec.release_started_ns &&
                (now_ns - rec.release_started_ns) >= config_.release_max_horizon_ns;
            if (over_retries || over_horizon) {
                rec.phase = PdImportPhase::Failed;
                ++stats_.release_retry_exhausted;
                newly_failed_.push_back(
                    {rec.import_id, rec.request_id, "PD remote lease release retry exhausted"});
                to_prune.emplace_back(id, PdImportPhase::Failed);
            } else {
                rec.phase                 = PdImportPhase::ReleaseRetrying;
                const std::uint32_t shift = std::min<std::uint32_t>(rec.release_attempts - 1U, 20U);
                std::uint64_t backoff     = config_.release_base_backoff_ns << shift;
                if (config_.release_max_backoff_ns > 0) {
                    backoff = std::min(backoff, config_.release_max_backoff_ns);
                }
                rec.next_retry_ns = now_ns + backoff;
            }
        }
    }

    for (const auto& [id, final_phase] : to_prune) {
        archive_finished_import(id, final_phase);
        imports_.erase(id);
    }
}

std::vector<model::RequestId> PdCoordinator::poll_imported_requests() {
    std::vector<model::RequestId> out;
    out.swap(newly_imported_);
    return out;
}

std::vector<PdFailedImport> PdCoordinator::poll_failed_imports() {
    std::vector<PdFailedImport> out;
    out.swap(newly_failed_);
    return out;
}

std::optional<PdImportPhase> PdCoordinator::import_phase(std::uint64_t import_id) const noexcept {
    const auto it = imports_.find(import_id);
    if (it != imports_.end()) return it->second.phase;
    const auto hit = import_history_.find(import_id);
    if (hit != import_history_.end()) return hit->second;
    return std::nullopt;
}

PdStats PdCoordinator::stats() const noexcept {
    PdStats s        = stats_;
    s.active_imports = imports_.size();
    return s;
}

AsyncBackgroundPlane::AsyncBackgroundPlane(HostTransferPacerConfig pacer_cfg,
                                           TransferSubmitter* io_submitter,
                                           std::size_t ring_capacity,
                                           bool allow_mock_host_transfers)
    : pacer_(pacer_cfg), io_submitter_(io_submitter),
      allow_mock_host_transfers_(allow_mock_host_transfers),
      rt_to_bg_(ring_capacity), bg_to_rt_(ring_capacity) {}

AsyncBackgroundPlane::~AsyncBackgroundPlane() { stop(); }

bool AsyncBackgroundPlane::enqueue(BgTransferJob job) { return rt_to_bg_.try_push(std::move(job)); }

bool AsyncBackgroundPlane::poll_event(BgEvent& out) { return bg_to_rt_.try_pop(out); }

void AsyncBackgroundPlane::set_event_wakeup(std::function<void()> cb) {
    if (worker_.joinable()) {
        throw std::logic_error("AsyncBackgroundPlane::set_event_wakeup must be called before start()");
    }
    on_event_ready_ = std::move(cb);
}

void AsyncBackgroundPlane::push_event(BgEvent ev) {
    if (ev.kind == BgEventKind::TransferDeferred) {
        if (pending_events_.empty()) { (void)bg_to_rt_.try_push(ev); }
        return;
    }
    if (pending_events_.empty() && bg_to_rt_.try_push(ev)) {
        if (on_event_ready_) on_event_ready_();
        return;
    }
    pending_events_.push_back(ev);
}

void AsyncBackgroundPlane::flush_pending_events() {
    bool pushed = false;
    while (!pending_events_.empty()) {
        if (!bg_to_rt_.try_push(pending_events_.front())) break;
        pending_events_.pop_front();
        pushed = true;
    }
    if (pushed && on_event_ready_) on_event_ready_();
}

void AsyncBackgroundPlane::on_transfer_completed(std::uint64_t done_id, std::uint64_t now_ns) {
    const auto it = in_flight_io_.find(done_id);
    if (it == in_flight_io_.end()) return;
    const auto job = std::move(it->second);
    in_flight_io_.erase(it);
    pacer_.on_complete(job.total_bytes);
    const std::uint64_t elapsed_ns =
        (now_ns > job.started_ns && job.started_ns > 0U) ? (now_ns - job.started_ns) : 0U;
    push_event(BgEvent{BgEventKind::TransferCompleted, job.kind, job.job_id, job.replica_idx,
                       job.migration_id, job.node_id, job.total_bytes, elapsed_ns, true});
}

bool AsyncBackgroundPlane::try_execute_job(const BgTransferJob& job, std::uint64_t now_ns) {
    std::size_t bytes = job.total_bytes;
    if (bytes == 0) {
        for (const auto& c : job.copies) bytes += c.bytes;
    }
    if (!pacer_.try_acquire(bytes)) {
        push_event(BgEvent{BgEventKind::TransferDeferred, job.kind, job.job_id, job.replica_idx,
                           job.migration_id, job.node_id, 0, 0, true});
        return false;
    }

    if (io_submitter_ != nullptr) {
        if (!io_submitter_->submit_copies_for_replica(job.job_id, job.replica_idx, job.copies)) {
            pacer_.on_complete(bytes);
            push_event(BgEvent{BgEventKind::TransferCompleted, job.kind, job.job_id,
                               job.replica_idx, job.migration_id, job.node_id, 0, 0, false});
            return true;
        }
        auto copy        = job;
        copy.total_bytes = bytes;
        copy.started_ns  = now_ns;
        in_flight_io_.emplace(job.job_id, std::move(copy));
        return true;
    }

    pacer_.on_complete(bytes);
    push_event(BgEvent{BgEventKind::TransferCompleted, job.kind, job.job_id, job.replica_idx,
                       job.migration_id, job.node_id, allow_mock_host_transfers_ ? bytes : 0,
                       0, allow_mock_host_transfers_});
    return true;
}

std::size_t AsyncBackgroundPlane::pump_once(std::uint64_t now_ns, bool poll_submitter) {
    pacer_.refill_tick();
    flush_pending_events();
    std::size_t processed = 0;

    // 1. Poll DMA completions first so pacer releases in-flight budget immediately.
    if (poll_submitter && io_submitter_ != nullptr && !in_flight_io_.empty()) {
        for (std::uint64_t done_id : io_submitter_->poll_completed()) {
            const std::size_t before = in_flight_io_.size();
            on_transfer_completed(done_id, now_ns);
            if (in_flight_io_.size() < before) ++processed;
        }
    }

    // 2. Drain lock-free job ring into strict priority queues (PromoteCopy > DemoteCopy).
    BgTransferJob incoming;
    while (rt_to_bg_.try_pop(incoming)) {
        if (incoming.kind == BgJobKind::PromoteCopy) {
            deferred_promotes_.push_back(std::move(incoming));
        } else {
            deferred_demotes_.push_back(std::move(incoming));
        }
    }

    // 3. Dispatch waiting request PromoteCopy jobs strictly ahead of background DemoteCopy jobs.
    const std::size_t promo_n = deferred_promotes_.size();
    for (std::size_t i = 0; i < promo_n; ++i) {
        BgTransferJob job = std::move(deferred_promotes_.front());
        deferred_promotes_.pop_front();
        if (try_execute_job(job, now_ns)) {
            ++processed;
        } else {
            deferred_promotes_.push_back(std::move(job));
        }
    }

    // 4. Only dispatch cold background DemoteCopy when no PromoteCopy is waiting for budget.
    if (deferred_promotes_.empty()) {
        const std::size_t demo_n = deferred_demotes_.size();
        for (std::size_t i = 0; i < demo_n; ++i) {
            BgTransferJob job = std::move(deferred_demotes_.front());
            deferred_demotes_.pop_front();
            if (try_execute_job(job, now_ns)) {
                ++processed;
            } else {
                deferred_demotes_.push_back(std::move(job));
            }
        }
    }
    return processed;
}

void AsyncBackgroundPlane::start() {
    if (worker_.joinable()) return;
    stop_.store(false, std::memory_order_release);
    worker_ = std::thread([this]() {
        while (!stop_.load(std::memory_order_acquire)) {
            const auto now_ns =
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now().time_since_epoch())
                                               .count());
            if (pump_once(now_ns) == 0) {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
    });
}

void AsyncBackgroundPlane::stop() {
    stop_.store(true, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
}

} // namespace ninfer::engine
