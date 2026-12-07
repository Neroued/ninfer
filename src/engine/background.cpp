#include "ninfer/engine/background.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace ninfer::engine {

bool HostTransferPacer::try_acquire(std::size_t bytes) noexcept {
    if (!config_.enabled) return true;
    if (l2_offload_busy()) {
        ++yielded_count_;
        return false;
    }
    if (bytes > remaining_tick_bytes_ || in_flight_bytes_ + bytes > config_.max_in_flight_bytes) {
        ++throttled_count_;
        return false;
    }
    remaining_tick_bytes_ -= bytes;
    in_flight_bytes_ += bytes;
    return true;
}

void HostTransferPacer::on_complete(std::size_t bytes) noexcept {
    if (!config_.enabled) return;
    in_flight_bytes_ = in_flight_bytes_ >= bytes ? in_flight_bytes_ - bytes : 0;
}

void HostTransferPacer::refill_tick() noexcept {
    remaining_tick_bytes_ = config_.max_bytes_per_tick;
}

PdCoordinator::PdCoordinator(TransferSubmitter* submitter, PdCoordinatorConfig config) noexcept
    : submitter_(submitter), config_(config) {}

std::uint64_t PdCoordinator::issue_export_lease(context::ContextStore& store,
                                                context::PeerId decode_peer,
                                                std::span<const context::NodeId> node_ids,
                                                std::uint64_t now_ns, std::uint64_t ttl_ns) {
    const context::ReaderLeaseId reader_id =
        store.acquire_remote_reader(decode_peer, context::StorageTier::Device, node_ids);
    const std::uint64_t lease_id      = next_export_lease_id_++;
    const std::uint64_t effective_ttl = ttl_ns > 0 ? ttl_ns : config_.default_lease_ttl_ns;

    ExportLease lease;
    lease.lease_id      = lease_id;
    lease.reader_id     = reader_id;
    lease.peer          = decode_peer;
    lease.expires_at_ns = now_ns + effective_ttl;
    export_leases_.emplace(lease_id, lease);
    ++stats_.active_export_leases;
    return lease_id;
}

bool PdCoordinator::release_export_lease(context::ContextStore& store, std::uint64_t lease_id,
                                         context::RetirementFence fence) {
    const auto it = export_leases_.find(lease_id);
    if (it == export_leases_.end()) return false;
    store.release_remote_reader(it->second.reader_id, fence);
    export_leases_.erase(it);
    if (stats_.active_export_leases > 0) --stats_.active_export_leases;
    return true;
}

std::size_t PdCoordinator::expire_export_leases(context::ContextStore& store, std::uint64_t now_ns,
                                                context::RetirementFence fence) {
    std::vector<std::uint64_t> expired;
    for (const auto& [id, lease] : export_leases_) {
        if (!lease.quarantined && now_ns >= lease.expires_at_ns) { expired.push_back(id); }
    }
    for (std::uint64_t id : expired) {
        const auto it = export_leases_.find(id);
        if (it == export_leases_.end()) continue;
        store.release_remote_reader(it->second.reader_id, fence);
        export_leases_.erase(it);
        if (stats_.active_export_leases > 0) --stats_.active_export_leases;
        ++stats_.expired_export_leases;
    }
    return expired.size();
}

std::size_t PdCoordinator::on_peer_disconnected(context::ContextStore& store,
                                                context::PeerId peer) {
    const std::size_t quarantined_slots = store.quarantine_peer(peer);
    bool any_marked                     = false;
    for (auto& [id, lease] : export_leases_) {
        (void)id;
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
                                                        context::RetirementFence fence) {
    const std::size_t released = store.release_quarantined_peer(peer, fence);
    std::erase_if(export_leases_, [&](const auto& kv) {
        if (kv.second.peer == peer && kv.second.quarantined) {
            if (stats_.active_export_leases > 0) --stats_.active_export_leases;
            return true;
        }
        return false;
    });
    return released;
}

std::uint64_t PdCoordinator::start_import(model::RequestId req_id, context::PeerId prefill_peer,
                                          std::uint64_t remote_export_lease_id,
                                          std::vector<context::TransferCopy> copies,
                                          std::uint64_t now_ns) {
    if (!submitter_) {
        throw std::logic_error("PdCoordinator::start_import requires a TransferSubmitter");
    }
    const std::uint64_t import_id = next_import_id_++;
    ImportRecord rec;
    rec.import_id              = import_id;
    rec.request_id             = req_id;
    rec.prefill_peer           = prefill_peer;
    rec.remote_export_lease_id = remote_export_lease_id;
    rec.next_retry_ns          = now_ns;

    if (!submitter_->submit_copies(import_id, copies)) {
        rec.phase = PdImportPhase::Failed;
    } else {
        rec.phase = PdImportPhase::Transferring;
        ++stats_.imports_started;
    }
    imports_.emplace(import_id, std::move(rec));
    return import_id;
}

void PdCoordinator::tick_imports(std::uint64_t now_ns) {
    if (!submitter_) return;

    // 1. Complete finished data transfers -> AfterImport ready!
    for (std::uint64_t done_id : submitter_->poll_completed()) {
        const auto it = imports_.find(done_id);
        if (it == imports_.end()) continue;
        auto& rec = it->second;
        if (rec.phase != PdImportPhase::Transferring) continue;
        rec.phase              = PdImportPhase::Imported;
        rec.release_started_ns = now_ns;
        rec.next_retry_ns      = now_ns;
        if (!rec.ready_notified) {
            rec.ready_notified = true;
            newly_imported_.push_back(rec.request_id);
            ++stats_.imports_ready;
        }
    }

    // 2. Drive capped exponential-backoff remote lease release queue (with horizon bound).
    for (auto& [id, rec] : imports_) {
        (void)id;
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
        } else {
            const bool over_retries = rec.release_attempts >= config_.release_max_retries;
            const bool over_horizon =
                config_.release_max_horizon_ns > 0 && now_ns >= rec.release_started_ns &&
                (now_ns - rec.release_started_ns) >= config_.release_max_horizon_ns;
            if (over_retries || over_horizon) {
                rec.phase = PdImportPhase::Failed;
                ++stats_.release_retry_exhausted;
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
}

std::vector<model::RequestId> PdCoordinator::poll_imported_requests() {
    std::vector<model::RequestId> out;
    out.swap(newly_imported_);
    return out;
}

std::optional<PdImportPhase> PdCoordinator::import_phase(std::uint64_t import_id) const noexcept {
    const auto it = imports_.find(import_id);
    if (it == imports_.end()) return std::nullopt;
    return it->second.phase;
}

PdStats PdCoordinator::stats() const noexcept { return stats_; }

AsyncBackgroundPlane::AsyncBackgroundPlane(std::vector<context::ContextStore*> stores,
                                           HostTransferPacerConfig pacer_cfg, PdCoordinator* pd,
                                           std::size_t ring_capacity)
    : stores_(std::move(stores)), pacer_(pacer_cfg), pd_(pd), rt_to_bg_(ring_capacity),
      bg_to_rt_(ring_capacity) {}

AsyncBackgroundPlane::~AsyncBackgroundPlane() { stop(); }

bool AsyncBackgroundPlane::enqueue(BgCommand cmd) { return rt_to_bg_.try_push(std::move(cmd)); }

bool AsyncBackgroundPlane::poll_event(BgEvent& out) { return bg_to_rt_.try_pop(out); }

bool AsyncBackgroundPlane::try_execute_demote(const BgCommand& cmd) {
    if (cmd.replica_idx >= stores_.size() || stores_[cmd.replica_idx] == nullptr) return true;
    auto* store = stores_[cmd.replica_idx];

    const std::size_t est_bytes   = cmd.target == context::MigrationTarget::PagedBlock
                                        ? store->schema().device_paged_bytes_per_block
                                        : store->schema().device_fixed_bytes_per_state;
    const std::size_t paced_bytes = std::max<std::size_t>(est_bytes, cmd.target_bytes);

    if (!pacer_.try_acquire(paced_bytes)) {
        (void)bg_to_rt_.try_push(
            BgEvent{BgEventKind::DemotionDeferred, cmd.replica_idx, cmd.node_id, 0});
        return false;
    }

    auto plan = store->begin_demote_to_host(cmd.node_id, cmd.target);
    if (!plan.has_value()) {
        pacer_.on_complete(paced_bytes);
        return true;
    }

    std::size_t moved = 0;
    for (const auto& c : plan->copies) moved += c.bytes;
    store->complete_demote_to_host(plan->id, {}, /*drop_device=*/true);
    pacer_.on_complete(paced_bytes);
    (void)bg_to_rt_.try_push(
        BgEvent{BgEventKind::DemotionCompleted, cmd.replica_idx, cmd.node_id, moved});
    return true;
}

std::size_t AsyncBackgroundPlane::pump_once(std::uint64_t now_ns) {
    pacer_.refill_tick();
    std::size_t processed = 0;

    // 1. Retry previously paced/deferred demotions first.
    const std::size_t deferred_n = deferred_demotes_.size();
    for (std::size_t i = 0; i < deferred_n; ++i) {
        BgCommand cmd = deferred_demotes_.front();
        deferred_demotes_.pop_front();
        if (try_execute_demote(cmd)) {
            ++processed;
        } else {
            deferred_demotes_.push_back(cmd);
        }
    }

    // 2. Drain lock-free command ring from real-time plane.
    BgCommand cmd;
    while (rt_to_bg_.try_pop(cmd)) {
        switch (cmd.kind) {
        case BgCommandKind::DemoteNodeToHost:
            if (try_execute_demote(cmd)) {
                ++processed;
            } else {
                deferred_demotes_.push_back(cmd);
            }
            break;
        case BgCommandKind::EvictLowWatermark:
            if (cmd.replica_idx < stores_.size() && stores_[cmd.replica_idx] != nullptr) {
                const std::size_t freed = stores_[cmd.replica_idx]->evict_to_free(
                    context::StorageTier::Device, cmd.target_bytes);
                (void)bg_to_rt_.try_push(
                    BgEvent{BgEventKind::EvictionCompleted, cmd.replica_idx, 0, freed});
            }
            ++processed;
            break;
        case BgCommandKind::TickPd:
            if (pd_) {
                const std::uint64_t ts = cmd.now_ns != 0 ? cmd.now_ns : now_ns;
                pd_->tick_imports(ts);
                for (auto* st : stores_) {
                    if (st) (void)pd_->expire_export_leases(*st, ts);
                }
                (void)bg_to_rt_.try_push(BgEvent{BgEventKind::PdTicked, 0, 0, 0});
            }
            ++processed;
            break;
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

EngineRuntime::EngineRuntime(EngineCore& core, HostTransferPacerConfig pacer_cfg, PdCoordinator* pd)
    : core_(core) {
    std::vector<context::ContextStore*> stores;
    stores.reserve(core_.replica_count());
    for (std::uint32_t i = 0; i < core_.replica_count(); ++i) {
        stores.push_back(&core_.context_store(i));
    }
    bg_ = std::make_unique<AsyncBackgroundPlane>(std::move(stores), pacer_cfg, pd);
}

EngineRuntime::~EngineRuntime() { stop(); }

void EngineRuntime::start() {
    if (rt_thread_.joinable()) return;
    stop_.store(false, std::memory_order_release);
    running_.store(true, std::memory_order_release);
    bg_->start();
    rt_thread_ = std::thread([this]() {
        while (!stop_.load(std::memory_order_acquire)) {
            const auto now_ns =
                static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                               std::chrono::steady_clock::now().time_since_epoch())
                                               .count());
            if (!core_.tick(now_ns)) { std::this_thread::sleep_for(std::chrono::microseconds(50)); }
        }
        running_.store(false, std::memory_order_release);
    });
}

void EngineRuntime::stop() {
    stop_.store(true, std::memory_order_release);
    if (rt_thread_.joinable()) rt_thread_.join();
    if (bg_) bg_->stop();
    running_.store(false, std::memory_order_release);
}

} // namespace ninfer::engine
