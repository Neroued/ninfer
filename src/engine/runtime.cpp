#include "ninfer/core/task_pool.h"
#include "ninfer/engine/runtime.h"
#include "engine_internal.h"

#include "ninfer/core/log.h"
#include "ninfer/model/pd_transfer.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <tuple>
#include <thread>
#include <unordered_map>
#include <utility>

namespace ninfer::engine {
namespace {

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

} // namespace

// Thread-safe single completion dispatcher splitting a shared TransferSubmitter cleanly between
// PdCoordinator (kPdTransferIdBit set) and AsyncBackgroundPlane (R2: zero completion stealing!).
class TransferDispatchMux {
public:
    TransferDispatchMux(TransferSubmitter* inner, DistributedArenaPort* arena) noexcept
        : inner_(inner), arena_(arena) {}

    void set_ranges(std::uint64_t id, std::vector<std::uint32_t> ends) {
        if (!arena_) return;
        std::lock_guard lk(mu_);
        ranges_[id] = std::move(ends);
    }

    std::optional<ArenaTransferResult> take_failure(std::uint64_t id) {
        if (!arena_) return {};
        std::lock_guard lk(mu_);
        ranges_.erase(id);
        auto node = failures_.extract(id);
        if (node.empty()) return {};
        return std::move(node.mapped());
    }

    class View final : public TransferSubmitter {
    public:
        View(TransferDispatchMux& mux, bool is_pd) noexcept : mux_(mux), is_pd_(is_pd) {}

        bool submit_copies(std::uint64_t transfer_id,
                           std::span<const context::TransferCopy> copies) override {
            return mux_.submit_copies(transfer_id, copies);
        }

        bool submit_copies_for_replica(std::uint64_t transfer_id, std::uint32_t replica_idx,
                                       std::span<const context::TransferCopy> copies) override {
            return mux_.submit_copies_for_replica(transfer_id, replica_idx, copies);
        }

        std::vector<std::uint64_t> poll_completed() override {
            return mux_.poll_for(is_pd_);
        }

        bool request_release_export_lease(context::PeerId prefill_peer,
                                          std::uint64_t export_lease_id) override {
            return mux_.request_release_export_lease(prefill_peer, export_lease_id);
        }

    private:
        TransferDispatchMux& mux_;
        bool is_pd_ = false;
    };

    bool submit_copies(std::uint64_t id, std::span<const context::TransferCopy> copies) {
        if (!inner_) return false;
        std::lock_guard lk(mu_);
        return inner_->submit_copies(id, copies);
    }

    bool submit_copies_for_replica(std::uint64_t id, std::uint32_t replica_idx,
                                   std::span<const context::TransferCopy> copies) {
        if (!inner_) return false;
        std::lock_guard lk(mu_);
        if (arena_) {
            auto ranges = ranges_.extract(id);
            if (!ranges.empty())
                return arena_->submit_arena_shards(id, copies, ranges.mapped(), replica_idx);
        }
        return inner_->submit_copies_for_replica(id, replica_idx, copies);
    }

    std::vector<std::uint64_t> poll_for(bool is_pd) {
        if (!inner_) return {};
        std::lock_guard lk(mu_);
        if (arena_) {
            // BG uses job IDs to retire pacing credits. Keep the full failure until the
            // RT owner consumes that job so a failed DMA can never publish its destination.
            for (auto& result : arena_->poll_arena_transfer_results()) {
                bg_done_.push_back(result.transfer_id);
                if (!result.ok) failures_.emplace(result.transfer_id, std::move(result));
            }
        }
        for (std::uint64_t done_id : inner_->poll_completed()) {
            if ((done_id & PdCoordinator::kPdTransferIdBit) != 0) {
                pd_done_.push_back(done_id);
            } else {
                bg_done_.push_back(done_id);
            }
        }
        auto& q = is_pd ? pd_done_ : bg_done_;
        std::vector<std::uint64_t> out;
        out.swap(q);
        return out;
    }

    bool request_release_export_lease(context::PeerId peer, std::uint64_t lease_id) {
        if (!inner_) return false;
        std::lock_guard lk(mu_);
        return inner_->request_release_export_lease(peer, lease_id);
    }

private:
    TransferSubmitter* inner_ = nullptr;
    DistributedArenaPort* arena_;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> ranges_;
    std::unordered_map<std::uint64_t, ArenaTransferResult> failures_;
    std::mutex mu_;
    std::vector<std::uint64_t> pd_done_;
    std::vector<std::uint64_t> bg_done_;
};

struct EngineRuntime::Impl {
    enum class CmdKind : std::uint8_t {
        Submit,
        Cancel,
        RoleSwitch,
        SetStepTiming,
        Refit,
        IssueExportLease,
        ExportPrefixLeaseAsync,
        BindExportLeasePeer,
        ReleaseExportLease,
        PeerDisconnected,
        PeerQuarantineReclaimed,
        StartPdImport,
        StartPdManifestImport,
        DemoteNode,
        QueryStatus,
    };

    struct Command {
        CmdKind kind = CmdKind::Cancel;
        RequestSpec spec{};
        model::RequestId req_id         = 0;
        ServingRole role                = ServingRole::Unified;
        std::uint64_t u64_arg           = 0;
        std::uint64_t lora_id           = 0;
        std::uint64_t ttl_ns            = 0;
        std::uint32_t replica_idx       = 0;
        context::PeerId peer{};
        context::NodeId node_id         = context::kInvalidId;
        context::MigrationTarget target = context::MigrationTarget::PagedBlock;
        context::RetirementFence fence{};
        std::vector<context::NodeId> node_ids;
        std::vector<context::TransferCopy> copies;
        std::vector<std::uint64_t> lease_ids;
        model::PdContextManifest src_manifest{};
        std::optional<std::uint64_t> import_epoch;
        std::vector<TokenId> tokens;
        std::vector<context::MultimodalTag> mm_tags;
        std::function<void(ExportedPrefixLease)> export_cb;
        std::shared_ptr<std::promise<void>> void_promise;
        std::shared_ptr<std::promise<std::uint64_t>> u64_promise;
        std::shared_ptr<std::promise<std::optional<RequestStatusView>>> status_promise;
    };

    struct PendingRefit {
        std::uint64_t epoch = 0;
        std::shared_ptr<std::promise<void>> promise;
    };

    struct PendingPdImport {
        RequestSpec spec;
        std::uint32_t replica_idx     = 0;
        context::SequenceId dst_seq   = context::kInvalidId;
        std::uint32_t reserved_blocks = 0;
        std::uint64_t weight_epoch = 0;
        std::size_t transferred_bytes = 0;
    };

    EngineRuntimeConfig config;
    model::ExecutionBackend& backend_ref;
    text::GrammarCompiler* grammar_compiler = nullptr;
    std::unique_ptr<TaskPool> grammar_pool;
    std::unique_ptr<TransferDispatchMux> dispatch_mux;
    std::unique_ptr<TransferDispatchMux::View> pd_submitter_view;
    std::unique_ptr<TransferDispatchMux::View> bg_submitter_view;
    StepObserver* step_observer;
    EngineCore core;
    PdCoordinator pd;
    AsyncBackgroundPlane bg;
    context::CompiledContextSchema cached_schema;
    std::uint32_t cached_replica_count = 1;

    std::atomic<std::uint64_t> next_req_id{1};
    std::atomic<std::uint64_t> next_bg_job_id{1};
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> running_flag{false};

    // Compilers can outlive the RT thread and a dispatched callback can race
    // shutdown. It only retains the signal, never the runtime or its queues.
    struct Wakeup {
        std::mutex cmd_mu;
        std::condition_variable cmd_cv;
        bool media_ready   = false;
        bool grammar_ready = false;
        bool bg_ready      = false;

        void notify(bool& ready) {
            {
                std::lock_guard lock(cmd_mu);
                ready = true;
            }
            cmd_cv.notify_one();
        }
    };
    std::shared_ptr<Wakeup> wakeup = std::make_shared<Wakeup>();
    bool ingress_closed = false;
    std::vector<Command> cmd_queue;
    std::vector<Command> cmd_drain_buf;

    mutable std::mutex cb_mu;
    DeltaEventCallback event_cb;
    PdImportedCallback pd_imported_cb;
    PrefixDeltaCallback prefix_delta_cb;

    mutable std::mutex snap_mu;
    EngineRuntimeSnapshot latest_snapshot{};
    std::vector<obs::ContextShardSnapshot> shard_scratch;
    static inline thread_local Impl* current_rt = nullptr;

    // RT-exclusive state (zero mutex needed).
    struct ExportedLeaseEntry {
        std::uint32_t replica_idx = 0;
        std::vector<std::uint64_t> cp_lease_ids{};
        context::PeerId peer{};
        std::uint64_t expires_ns = 0;
        bool quarantined = false;
        BridgeSlot bridge{};
    };

    struct RemapCacheKey {
        std::uint64_t peer_instance = 0;
        std::uint64_t peer_epoch    = 0;
        std::uint32_t src_replica   = 0;
        std::uint32_t dst_replica   = 0;
        bool include_draft          = false;
        model::PdHandoffMode mode                    = model::PdHandoffMode::FullState;
        auto operator<=>(const RemapCacheKey&) const = default;
    };

    struct ActivePdPull {
        std::uint64_t transfer_id     = 0;
        model::RequestId req_id       = 0;
        RequestSpec spec{};
        context::PeerId prefill_peer{};
        std::uint64_t remote_lease_id = 0;
        std::uint32_t replica_idx     = 0;
        context::SequenceId dst_seq   = context::kInvalidId;
        SmallVector<context::SequenceId, 4> cp_seq_ids{};
        context::TableRow table_row   = context::kInvalidIndex;
        std::uint32_t matched_blocks  = 0;
        std::vector<context::PrefixKey> full_keys{};
        std::vector<std::uint32_t> publish_blocks_per_track{};
        bool has_draft_context        = false;
        BridgeSlot bridge{};
        std::size_t transfer_bytes            = 0;
        std::uint32_t bridge_tokens           = 0;
        std::uint32_t encoder_swa_valid_floor = 0;
        model::TailImageMask tail_image_mask{};
        bool decoder_truncated = false;
        context::ContextStepPatch admit_patch{};
        std::vector<context::ContextStepPatch> cp_admit_patches{};
        std::vector<model::PdPeerHandle> remote_rank_peers{};
        bool cancelled                = false;
        std::uint64_t weight_epoch = 0;
    };

    mutable std::mutex pd_layout_mu;
    std::map<context::PeerId, model::PdInstanceLayout> remote_pd_layouts;
    std::map<RemapCacheKey, model::PdRemapPlan> remap_plan_cache;
    std::unordered_map<std::uint64_t, ExportedLeaseEntry> active_export_leases;
    std::unordered_map<std::uint64_t, ActivePdPull> active_pd_pulls;
    std::deque<Command> deferred_pulls;
    // Outbound DMA without a retirement verdict remains pinned for the backend lifetime.
    std::vector<std::pair<std::uint32_t, BridgeSlot>> quarantined_bridges;
    std::unordered_map<model::RequestId, std::uint64_t> req_to_pd_pull;
    std::uint64_t next_pd_pull_tid       = 1;
    std::map<context::PeerId, std::size_t> draining_peers;
    std::uint64_t pd_leases_expired_rt   = 0;
    std::uint64_t pd_pulls_completed_rt  = 0;
    std::uint64_t pd_pulls_failed_rt     = 0;
    std::uint64_t pd_bytes_imported_rt   = 0;
    double pd_pull_duration_ms_rt        = 0.0;
    std::uint64_t pd_quarantined_peers_rt = 0;

    FlatMap<model::RequestId, PendingPdImport> pending_pd_imports;
    std::deque<PendingRefit> pending_refits;
    std::optional<PendingRefit> active_refit;
    std::uint64_t last_pd_maint_ns       = 0;
    std::uint64_t export_leases_released = 0;
    std::vector<std::uint64_t> last_prefix_delta_seq;

    struct Presence {
        std::uint32_t any = 0, exact = 0;
    };

    using TierCounts = std::array<Presence, 2>;
    std::unordered_map<context::PrefixKey, TierCounts> prefix_refs;
    // Each pair of bits represents exact and approximate residency in one tier.
    std::vector<std::unordered_map<context::PrefixKey, std::uint8_t>> replica_presence;
    std::uint64_t instance_delta_seq = 0;

    std::thread rt_thread;
    std::vector<RequestDeltaEvent> command_events;
    std::unique_ptr<TaskPool> media_pool;

    Impl(EngineRuntimeConfig cfg, model::ExecutionBackend& backend, text::GrammarCompiler* gc,
         TransferSubmitter* pd_submitter, StepObserver* observer)
        : config(std::move(cfg)),
          backend_ref(backend),
          grammar_compiler(gc),
          grammar_pool(gc ? std::make_unique<TaskPool>(TaskPoolOptions{
                                std::clamp(std::thread::hardware_concurrency() / 4U, 2U, 4U), 64, {}, {}})
                          : nullptr),
          dispatch_mux(pd_submitter ? std::make_unique<TransferDispatchMux>(
                                     pd_submitter, dynamic_cast<DistributedArenaPort*>(&backend)) : nullptr),
          pd_submitter_view(dispatch_mux ? std::make_unique<TransferDispatchMux::View>(*dispatch_mux, true)
                                         : nullptr),
          bg_submitter_view(dispatch_mux ? std::make_unique<TransferDispatchMux::View>(*dispatch_mux, false)
                                         : nullptr),
          step_observer(observer),
          core(config.engine, backend, gc, observer, grammar_pool.get()),
          pd(pd_submitter_view.get(), config.pd),
          bg(config.pacer, bg_submitter_view.get(), 1024, config.allow_mock_host_transfers),
          cached_schema(core.context_store(0).schema()),
          cached_replica_count(core.replica_count()),
          last_prefix_delta_seq(core.replica_count(), 0), replica_presence(core.replica_count()) {
        if (config.engine.vision_materializer) {
            media_pool = std::make_unique<TaskPool>(TaskPoolOptions{
                std::clamp(std::thread::hardware_concurrency() / 4U, 2U, 4U), 64, {}, {}});
            core.bind_media_pool(*media_pool, [signal = wakeup] {
                signal->notify(signal->media_ready);
            });
        }
        core.bind_grammar_wakeup([signal = wakeup] { signal->notify(signal->grammar_ready); });
        bg.set_event_wakeup([signal = wakeup] { signal->notify(signal->bg_ready); });
        if (config.engine.context_config.host_arena_bytes > 0 && !bg_submitter_view &&
            !config.allow_mock_host_transfers) {
            throw std::invalid_argument("EngineRuntime host arena requires a TransferSubmitter");
        }
        if (core.cp_size() > 1 && config.engine.context_config.host_arena_bytes &&
            !config.engine.context_config.shared_physical_memory &&
            !config.allow_mock_host_transfers && !dynamic_cast<DistributedArenaPort*>(&backend)) {
            throw std::invalid_argument("CP host transfers require a distributed arena driver");
        }
        publish_snapshot(steady_now_ns());
    }

    void prepare_grammar(RequestSpec& spec) {
        if (!spec.grammar_session && spec.constraint && grammar_compiler)
            spec.grammar_session = grammar_compiler->compile_async(
                *spec.constraint, spec.reasoning_close, spec.continuation);
    }

    void settle_rejected_cmd(Command& cmd) {
        if (cmd.status_promise) { cmd.status_promise->set_value(std::nullopt); }
        if (cmd.void_promise) {
            cmd.void_promise->set_exception(
                std::make_exception_ptr(std::runtime_error("EngineRuntime stopped")));
        }
        if (cmd.u64_promise) { cmd.u64_promise->set_value(0); }
        if (cmd.export_cb) {
            try {
                cmd.export_cb(ExportedPrefixLease{});
            } catch (...) {}
        }
    }

    bool push_cmd(Command cmd) {
        {
            std::lock_guard lk(wakeup->cmd_mu);
            if (ingress_closed) {
                settle_rejected_cmd(cmd);
                return false;
            }
            cmd_queue.push_back(std::move(cmd));
        }
        wakeup->cmd_cv.notify_one();
        return true;
    }

    void publish_snapshot(std::uint64_t now_ns) {
        EngineRuntimeSnapshot snap;
        snap.running                = running_flag.load(std::memory_order_acquire) &&
                                      !stop_flag.load(std::memory_order_acquire);
        snap.healthy                = core.healthy();
        snap.fatal_error            = core.fatal_error();
        snap.paused                 = active_refit.has_value();
        snap.drained                = core.is_drained();
        snap.role                   = core.serving_role();
        snap.pending_role           = core.pending_role_switch();
        snap.engine_stats           = core.stats();
        snap.step_timing_enabled    = core.step_timing_enabled();
        snap.kv_pressure            = core.kv_pressure(&shard_scratch);
        snap.context_shards.swap(shard_scratch);
        // Only this thread writes latest_snapshot. Retain peaks across samples,
        // never mixing evictable occupancy into pressure.
        const auto& kv = snap.kv_pressure;
        snap.lifetime_max_pressure_ratio =
            std::max(latest_snapshot.lifetime_max_pressure_ratio,
                     obs::context_pressure_ratio(kv.total_usable_bytes, kv.total_avail_bytes));
        snap.lifetime_max_host_pressure_ratio =
            std::max(latest_snapshot.lifetime_max_host_pressure_ratio,
                     obs::context_pressure_ratio(kv.total_host_usable_bytes,
                                                 kv.total_host_avail_bytes));
        for (std::size_t i = 0; i < latest_snapshot.context_shards.size(); ++i) {
            const auto& prev = latest_snapshot.context_shards[i];
            auto& shard      = snap.context_shards[i];
            shard.device.lifetime_max_pressure_ratio =
                std::max(prev.device.lifetime_max_pressure_ratio, shard.device.pressure_ratio());
            shard.host.lifetime_max_pressure_ratio =
                std::max(prev.host.lifetime_max_pressure_ratio, shard.host.pressure_ratio());
        }
        const auto& pacer = bg.pacer();
        snap.pacer_stats  = {pacer.enabled(), pacer.in_flight_bytes(), pacer.yielded_count(),
                             pacer.throttled_count()};
        snap.pd_stats               = pd.stats();
        snap.pd_stats.active_export_leases += active_export_leases.size();
        snap.pd_stats.expired_export_leases += pd_leases_expired_rt;
        snap.pd_stats.active_imports += active_pd_pulls.size();
        snap.pd_stats.imports_started += pd_pulls_completed_rt + pd_pulls_failed_rt + active_pd_pulls.size();
        snap.pd_stats.imports_ready += pd_pulls_completed_rt;
        snap.pd_stats.imports_completed += pd_pulls_completed_rt;
        snap.pd_stats.transfer_timeouts += pd_pulls_failed_rt;
        snap.pd_stats.quarantined_peers += pd_quarantined_peers_rt;
        snap.pd_stats.bytes_imported += pd_bytes_imported_rt;
        snap.pd_stats.pull_duration_ms_total += pd_pull_duration_ms_rt;
        snap.export_leases_released = export_leases_released;
        snap.snapshot_ns            = now_ns;
        std::lock_guard lk(snap_mu);
        shard_scratch.swap(latest_snapshot.context_shards);
        latest_snapshot = std::move(snap);
    }

    void emit_events(std::vector<RequestDeltaEvent> evs) {
        if (evs.empty()) return;
        DeltaEventCallback cb;
        {
            std::lock_guard lk(cb_mu);
            cb = event_cb;
        }
        if (cb) {
            try {
                cb(std::move(evs));
            } catch (const std::exception& ex) {
                ninfer::log::error("engine_runtime",
                                   std::string("event callback threw: ") + ex.what());
            } catch (...) {
                ninfer::log::error("engine_runtime", "event callback threw unknown exception");
            }
        }
    }

    void emit_pd_imported(model::RequestId rid) {
        PdImportedCallback cb;
        {
            std::lock_guard lk(cb_mu);
            cb = pd_imported_cb;
        }
        if (cb) {
            try {
                cb(rid);
            } catch (...) {}
        }
    }

    void poll_and_emit_prefix_deltas() {
        PrefixDeltaCallback cb;
        {
            std::lock_guard lk(cb_mu);
            cb = prefix_delta_cb;
        }
        if (!cb) return;

        using enum context::PrefixDeltaKind;
        using enum context::StorageTier;
        using enum context::KvProvenance;
        std::vector<context::PrefixDelta> batch;
        bool overflowed = false;
        const auto update = [&](std::uint32_t i, context::PrefixKey key, context::StorageTier tier,
                                context::KvProvenance provenance, bool add, bool emit) {
            auto& seen     = replica_presence[i];
            const auto ti  = static_cast<unsigned>(tier);
            const auto bit = 1U << (2U * ti + (provenance != Exact));
            auto& mask     = seen[key];
            if (bool(mask & bit) == add) {
                if (!mask) seen.erase(key);
                return;
            }
            auto& refs        = prefix_refs[key];
            auto& count       = refs[ti];
            const auto old    = count;
            const auto before = mask >> (2U * ti) & 3U;
            if (add)
                mask |= bit;
            else
                mask &= ~bit;
            const auto after = mask >> (2U * ti) & 3U;
            if (!before) ++count.any;
            if (!after) --count.any;
            if (provenance == Exact) {
                if (add)
                    ++count.exact;
                else
                    --count.exact;
            }
            // An Add replaces the tier's provenance when its exact population crosses zero.
            if (emit && (bool(old.any) != bool(count.any) || bool(old.exact) != bool(count.exact)))
                batch.push_back(
                    {++instance_delta_seq, count.any ? Add : Remove, tier, key,
                     (count.any ? count.exact : old.exact) ? Exact : ApproxEncoderReplay});
            if (!mask) seen.erase(key);
            if (!refs[0].any && !refs[1].any) prefix_refs.erase(key);
        };
        for (std::uint32_t i = 0; i < core.replica_count(); ++i) {
            const auto res = core.context_store(i).poll_prefix_deltas(last_prefix_delta_seq[i]);
            last_prefix_delta_seq[i] = res.next_seq_no;
            overflowed |= res.overflowed;
            if (overflowed) continue;
            for (const auto& d : res.deltas) {
                if (d.kind == DemoteToHost) update(i, d.key, Device, d.provenance, false, true);
                update(i, d.key, d.tier, d.provenance, d.kind != Remove, true);
            }
        }
        if (overflowed) {
            batch.clear();
            prefix_refs.clear();
            for (std::uint32_t i = 0; i < core.replica_count(); ++i) {
                replica_presence[i].clear();
                auto& store = core.context_store(i);
                for (const auto tier : {Device, Host}) {
                    std::unordered_map<context::PrefixKey, std::size_t> exact;
                    for (const auto key : store.snapshot_prefix_keys(tier, true)) ++exact[key];
                    for (const auto key : store.snapshot_prefix_keys(tier)) {
                        auto& n = exact[key];
                        update(i, key, tier, n ? Exact : ApproxEncoderReplay, true, false);
                        if (n) --n;
                    }
                }
            }
            for (const auto& [key, refs] : prefix_refs)
                for (const auto tier : {Device, Host}) {
                    const auto& count = refs[static_cast<unsigned>(tier)];
                    if (count.any)
                        batch.push_back({++instance_delta_seq, Add, tier, key,
                                         count.exact ? Exact : ApproxEncoderReplay});
                }
        }
        if (!batch.empty() || overflowed) {
            try {
                cb(std::move(batch), overflowed);
            } catch (...) {}
        }
    }


    template<class Fn>
    void for_each_reader(const ExportedLeaseEntry& lease, Fn fn) {
        for (std::uint32_t c = 0; c < lease.cp_lease_ids.size(); ++c) {
            fn(core.context_store(lease.replica_idx, c), lease.cp_lease_ids[c]);
        }
    }

    std::uint64_t issue_prefix_lease(std::uint32_t replica, context::PeerId peer,
                                     std::span<const context::NodeId> nodes,
                                     std::uint64_t now_ns, std::uint64_t ttl_ns) {
        ExportedLeaseEntry lease{replica, {}, peer,
                                 now_ns + (ttl_ns ? ttl_ns : config.pd.default_lease_ttl_ns)};
        auto& primary = core.context_store(replica);
        const auto keys = core.cp_size() > 1 ? primary.prefix_path_keys(nodes)
                                             : std::vector<context::PrefixKey>{};
        lease.cp_lease_ids.reserve(core.cp_size());
        const auto id = allocate_external_lease_id();
        try {
            for (std::uint32_t c = 0; c < core.cp_size(); ++c) {
                auto& store = core.context_store(replica, c);
                const auto local = c ? store.match_prefix(keys, false) : context::PrefixMatch{};
                if (c && local.matched_blocks != nodes.size()) {
                    throw std::runtime_error("Incomplete CP prefix for export");
                }
                lease.cp_lease_ids.push_back(store.acquire_remote_reader(
                    peer, context::StorageTier::Device, c ? std::span(local.node_ids) : nodes,
                    store.schema().has_host_direct_tracks));
            }
            active_export_leases.emplace(id, std::move(lease));
        } catch (...) {
            for_each_reader(lease, [](auto& store, auto lid) { store.release_remote_reader(lid); });
            throw;
        }
        return id;
    }

    auto release_export(decltype(active_export_leases)::iterator it,
                        context::RetirementFence fence = {}) {
        for_each_reader(it->second, [&](auto& store, auto lid) {
            store.release_remote_reader(lid, fence);
        });
        if (it->second.quarantined) {
            auto peer = draining_peers.find(it->second.peer);
            if (--peer->second == 0) draining_peers.erase(peer);
        }
        core.release_bridge(it->second.replica_idx, it->second.bridge);
        ++export_leases_released;
        return active_export_leases.erase(it);
    }

    void quarantine(ExportedLeaseEntry& lease, context::PeerId peer) {
        if (lease.quarantined) return;
        lease.peer = peer;
        lease.quarantined = true;
        for_each_reader(lease, [&](auto& store, auto lid) { store.quarantine_lease(lid, peer); });
        if (++draining_peers[peer] == 1) ++pd_quarantined_peers_rt;
    }

    void drain_peer(context::PeerId peer, context::RetirementFence fence = {}) {
        try {
            if (backend_ref.pd_disconnect_inbound(peer.instance_id, peer.incarnation_epoch) !=
                model::InboundDrainStatus::Drained) return;
        } catch (const std::exception& ex) {
            ninfer::log::error("engine", std::string("PD drain failed: ") + ex.what());
            return;
        }
        for (auto it = active_export_leases.begin(); it != active_export_leases.end();) {
            if (it->second.quarantined && it->second.peer == peer) it = release_export(it, fence);
            else ++it;
        }
    }

    void maintain_exports(std::uint64_t now_ns) {
        for (auto it = active_export_leases.begin(); it != active_export_leases.end();) {
            auto& lease = it->second;
            if (lease.bridge.valid() && !lease.peer.instance_id) {
                ++it; // An unbound bridge requires explicit release or a named disconnect.
                continue;
            }
            if (!lease.quarantined && now_ns >= lease.expires_ns) {
                ++pd_leases_expired_rt;
                if (!lease.peer.instance_id) {
                    it = release_export(it);
                    continue;
                }
                quarantine(lease, lease.peer);
            }
            ++it;
        }
        for (auto it = draining_peers.begin(); it != draining_peers.end();) drain_peer((it++)->first);
    }

    void quarantine_pull(ActivePdPull& pull) {
        // Ownership of every private destination passes to a non-relocatable lease.
        // A failed rank cannot prove that outbound DMA stopped. Keep the quarantine
        // for the lifetime of this backend, independently of inbound disconnects.
        for (std::uint32_t c = 0; c < core.cp_size(); ++c) {
            auto& store = core.context_store(pull.replica_idx, c);
            auto seq = c ? pull.cp_seq_ids[c - 1] : pull.dst_seq;
            const auto lease = store.export_sequence_context(seq, pull.prefill_peer);
            store.quarantine_lease(lease.lease_id, pull.prefill_peer);
        }
        ++pd_quarantined_peers_rt;
        if (pull.bridge.valid())
            quarantined_bridges.emplace_back(pull.replica_idx, std::exchange(pull.bridge, {}));
        release_pd_pull_sequences(pull);
    }

    void release_pd_pull_sequences(ActivePdPull& pull) {
        if (pull.replica_idx >= core.replica_count()) { return; }
        core.release_bridge(pull.replica_idx, std::exchange(pull.bridge, {}));
        if (pull.dst_seq != context::kInvalidId) {
            auto& st0 = core.context_store(pull.replica_idx, 0U);
            st0.set_sequence_importing(pull.dst_seq, false);
            st0.release_sequence(pull.dst_seq);
            pull.dst_seq = context::kInvalidId;
        }
        const std::uint32_t kv_cp = core.cp_size();
        for (std::uint32_t c = 1; c < kv_cp && (c - 1U) < pull.cp_seq_ids.size(); ++c) {
            if (pull.cp_seq_ids[c - 1U] != context::kInvalidId) {
                auto& stc = core.context_store(pull.replica_idx, c);
                stc.set_sequence_importing(pull.cp_seq_ids[c - 1U], false);
                stc.release_sequence(pull.cp_seq_ids[c - 1U]);
                pull.cp_seq_ids[c - 1U] = context::kInvalidId;
            }
        }
    }

    void finish_pd_pull_success(ActivePdPull pull, std::uint64_t now_ns) {
        if (pull.cancelled) {
            release_pd_pull_sequences(pull);
            RequestDeltaEvent ev;
            ev.request_id    = pull.req_id;
            ev.finished      = true;
            ev.finish_reason = FinishReason::Cancelled;
            command_events.push_back(std::move(ev));
            return;
        }
        try {
            if (pull.weight_epoch != core.stats().weight_epoch)
                throw std::runtime_error("Weight refit invalidated PD import");
            const std::uint32_t kv_cp = core.cp_size();
            auto& st0 = core.context_store(pull.replica_idx, 0U);
            st0.finalize_pd_import_sequence(pull.dst_seq, pull.full_keys,
                                            pull.publish_blocks_per_track, {}, &pull.admit_patch);
            for (std::uint32_t c = 1; c < kv_cp && (c - 1U) < pull.cp_seq_ids.size(); ++c) {
                if (pull.cp_seq_ids[c - 1U] != context::kInvalidId) {
                    auto& stc = core.context_store(pull.replica_idx, c);
                    stc.finalize_pd_import_sequence(pull.cp_seq_ids[c - 1U], pull.full_keys,
                                                    pull.publish_blocks_per_track, {},
                                                    &pull.cp_admit_patches[c]);
                }
            }
            const std::uint32_t bt = st0.schema().block_tokens;
            const std::uint32_t pub_main =
                pull.publish_blocks_per_track.empty() ? 0U : pull.publish_blocks_per_track[0];

            EngineCore::AdoptedPdSequence adopted{};
            adopted.local_replica_idx    = pull.replica_idx;
            adopted.seq_id               = pull.dst_seq;
            adopted.cp_seq_ids           = pull.cp_seq_ids;
            adopted.table_row            = pull.table_row;
            adopted.published_blocks     = pub_main;
            adopted.cached_prompt_tokens = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(pull.spec.prompt_tokens.size()),
                pull.matched_blocks * bt);
            if (pub_main > 0U && pub_main <= pull.full_keys.size()) {
                adopted.last_prefix_key = pull.full_keys[pub_main - 1U];
            }
            adopted.has_draft_context = pull.has_draft_context;
            adopted.bridge                  = pull.bridge;
            adopted.bridge_tokens           = pull.bridge_tokens;
            adopted.encoder_swa_valid_floor = pull.encoder_swa_valid_floor;
            adopted.tail_image_mask         = pull.tail_image_mask;
            adopted.decoder_truncated       = pull.decoder_truncated;
            if (pull.bridge.valid()) adopted.pd_handoff_mode = model::PdHandoffMode::EncoderBridge;
            adopted.admit_patch       = std::move(pull.admit_patch);
            adopted.cp_admit_patches  = std::move(pull.cp_admit_patches);

            const model::RequestId rid = pull.req_id;
            (void)core.adopt_imported_sequence(std::move(pull.spec), std::move(adopted), now_ns);
            emit_pd_imported(rid);
        } catch (const std::exception& ex) {
            release_pd_pull_sequences(pull);
            RequestDeltaEvent ev;
            ev.request_id    = pull.req_id;
            ev.finished      = true;
            ev.finish_reason = FinishReason::Error;
            ev.error         = std::string("decode_import_failed: ") + ex.what();
            if (const auto* e = dynamic_cast<const RequestError*>(&ex)) ev.error_kind = e->kind();
            command_events.push_back(std::move(ev));
        }
    }

    void start_pd_manifest_import_rt(Command& cmd, std::uint64_t now_ns) {
        const model::RequestId rid = cmd.spec.request_id;
        auto emit_fail = [&](std::string msg) {
            RequestDeltaEvent ev;
            ev.request_id    = rid;
            ev.finished      = true;
            ev.finish_reason = FinishReason::Error;
            ev.error         = std::move(msg);
            command_events.push_back(std::move(ev));
        };

        ActivePdPull pull{};
        auto expired = [&] {
            return cmd.spec.pd_lease_deadline_ns && steady_now_ns() >= *cmd.spec.pd_lease_deadline_ns;
        };
        try {
            if (expired()) {
                emit_fail("decode_import_failed: export lease expired");
                return;
            }
            if (!core.healthy()) {
                emit_fail(core.fatal_error());
                return;
            }
            const auto epoch = core.stats().weight_epoch;
            if (cmd.import_epoch && *cmd.import_epoch != epoch) {
                emit_fail("decode_import_failed: weight refit invalidated PD import");
                return;
            }
            cmd.import_epoch = epoch;
            const auto dst_inst_opt = backend_ref.pd_instance_layout();
            if (!dst_inst_opt.has_value()) {
                emit_fail("decode_import_failed: local backend lacks PdInstanceLayout");
                return;
            }
            std::optional<model::PdInstanceLayout> src_inst_opt;
            {
                std::lock_guard lk(pd_layout_mu);
                if (auto it = remote_pd_layouts.find(cmd.peer); it != remote_pd_layouts.end()) {
                    src_inst_opt = it->second;
                }
            }
            if (!src_inst_opt.has_value()) {
                emit_fail("decode_import_failed: remote prefill PdInstanceLayout not registered");
                return;
            }
            const auto& src_inst = *src_inst_opt;
            const auto& dst_inst = *dst_inst_opt;
            const auto& mf       = cmd.src_manifest;

            const bool bridge      = mf.pd_handoff_mode == model::PdHandoffMode::EncoderBridge;
            const auto& model_spec = config.engine.model_spec;
            if (cmd.spec.require_exact_swa &&
                (bridge || mf.decoder_truncated || !model_spec.supports_exact_swa))
                throw std::invalid_argument("Exact SWA unavailable");
            if (bridge &&
                (model_spec.pd_handoff_mode != mf.pd_handoff_mode || cmd.spec.pd_first_token ||
                 mf.has_draft_context ||
                 mf.prompt_tokens_covered != cmd.spec.prompt_tokens.size() ||
                 mf.bridge_tokens != std::min(mf.prompt_tokens_covered, model_spec.tail_tokens())))
                throw std::invalid_argument("Incompatible encoder bridge manifest");
            auto ridx = cmd.spec.target_replica_id.value_or(0);
            if (ridx >= core.replica_count())
                throw std::invalid_argument("target_replica_id out of range");

            const std::uint32_t kv_cp = core.cp_size();
            auto& st0                 = core.context_store(ridx, 0U);
            const auto& sc            = st0.schema();
            const std::uint32_t tc    = sc.track_count();
            const std::uint32_t bt    = sc.block_tokens;
            const std::uint32_t prompt_len =
                static_cast<std::uint32_t>(cmd.spec.prompt_tokens.size());
            const std::uint64_t eff_ns = context::derive_prefix_namespace(
                cmd.spec.namespace_id, core.stats().weight_epoch, cmd.spec.lora_id);
            const auto full_keys =
                (config.engine.enable_prefix_cache && bt > 0U && prompt_len >= bt)
                    ? st0.compute_prefix_keys(eff_ns, cmd.spec.prompt_tokens, cmd.spec.mm_tags)
                    : std::vector<context::PrefixKey>{};

            const bool include_draft =
                mf.has_draft_context && (dst_inst.draft_abi_hash != Hash128{}) &&
                (src_inst.draft_abi_hash == dst_inst.draft_abi_hash) &&
                (mf.draft_abi_hash == dst_inst.draft_abi_hash);

            // Compute target_blocks & publish_blocks per local track from manifest!
            std::vector<std::uint32_t> target_blocks(tc, 0U);
            std::vector<std::uint32_t> publish_blocks(tc, 0U);
            const std::uint32_t default_total =
                (bt > 0U) ? ((prompt_len + bt - 1U) / bt) : 0U;
            const std::uint32_t default_pub = (bt > 0U) ? (prompt_len / bt) : 0U;
            for (std::uint32_t t = 0; t < tc; ++t) {
                const auto& tname = sc.paged_tracks[t].spec.name;
                bool matched_mf   = false;
                // Match track by logical name across all ranks belonging to src_replica_id
                // (supports asymmetric PP layouts where draft tracks live only on the last stage).
                for (model::RankId sr = 0; sr < src_inst.rank_layouts.size() && !matched_mf; ++sr) {
                    if (sr < src_inst.topology.world_size() &&
                        src_inst.topology.rank(sr).dp.rank != mf.src_replica_id) {
                        continue;
                    }
                    for (const auto& strk : src_inst.rank_layouts[sr].tracks) {
                        if (strk.name == tname && strk.track_id < mf.tracks.size()) {
                            target_blocks[t]  = mf.tracks[strk.track_id].total_blocks;
                            publish_blocks[t] = mf.tracks[strk.track_id].published_blocks;
                            matched_mf        = true;
                            break;
                        }
                    }
                }
                if (!matched_mf) {
                    target_blocks[t]  = default_total;
                    publish_blocks[t] = default_pub;
                }
            }
            // Match the remapper's destination contract across all ranks of dst replica,
            // including auxiliary draft tracks declared only on the last PP stage.
            if (!include_draft) {
                for (model::RankId dr = 0; dr < dst_inst.rank_layouts.size(); ++dr) {
                    if (dr < dst_inst.topology.world_size() &&
                        dst_inst.topology.rank(dr).dp.rank != ridx) {
                        continue;
                    }
                    for (const auto& track : dst_inst.rank_layouts[dr].tracks) {
                        if (!track.optional_on_prefill || track.track_id >= tc) continue;
                        target_blocks[track.track_id]  = 0U;
                        publish_blocks[track.track_id] = 0U;
                    }
                }
            }

            SmallVector<std::uint32_t, 4> required_tracks;
            for (std::uint32_t t = 0; t < tc; ++t) {
                if (target_blocks[t]) required_tracks.push_back(t);
            }
            if (!cmd.spec.target_replica_id) {
                std::vector<EngineCore::ImportLoad> loads(core.replica_count());
                for (const auto& [_, in_flight] : active_pd_pulls) {
                    auto& load = loads[in_flight.replica_idx];
                    ++load.active_pulls;
                    load.bytes += in_flight.transfer_bytes;
                }
                const auto selected =
                    core.choose_decode_import_replica(full_keys, required_tracks, loads);
                if (!selected)
                    throw std::runtime_error("No decode replica with available capacity");
                ridx = *selected;
            }
            std::vector<context::ImportKvMatch> matches;
            auto common = full_keys.size();
            for (std::uint32_t c = 0; c < kv_cp; ++c) {
                matches.push_back(core.context_store(ridx, c).match_kv_prefix_for_import(
                    std::span(full_keys).first(common), required_tracks));
                common = matches.back().matched_blocks;
            }
            pull.replica_idx = ridx;
            pull.weight_epoch = epoch;
            pull.cp_admit_patches.resize(kv_cp);
            std::vector<context::PdImportAllocation> cp_allocs;
            cp_allocs.reserve(kv_cp);
            for (std::uint32_t c = 0; c < kv_cp; ++c) {
                auto& match = matches[c];
                match.node_ids.resize(common);
                match.matched_blocks = static_cast<std::uint32_t>(common);
                context::PdImportShortfall need{};
                auto alloc = core.context_store(ridx, c).begin_pd_import_sequence(
                    match, target_blocks, sc.has_state_image(),
                    c ? &pull.cp_admit_patches[c] : &pull.admit_patch,
                    core.replica_retirement_fence(ridx), &need);
                if (!alloc) {
                    release_pd_pull_sequences(pull);
                    if (core.compact_for_pd_import(ridx, c, need, now_ns)) {
                        deferred_pulls.push_back(std::move(cmd));
                    } else {
                        emit_fail("decode_import_busy: insufficient KV/table capacity on decode replica");
                    }
                    return;
                }
                if (c) pull.cp_seq_ids.push_back(alloc->seq_id);
                else pull.dst_seq = alloc->seq_id;
                cp_allocs.push_back(std::move(*alloc));
            }
            const auto& alloc0 = cp_allocs.front();

            // Merge per-CP allocated destination track blocks into global logical block order.
            std::vector<context::ExportedTrackBlocks> merged_dst_tracks(tc);
            for (std::uint32_t t = 0; t < tc; ++t) {
                auto& dt            = merged_dst_tracks[t];
                dt.track_id         = t;
                // Windowed tracks can have different resident lengths. Only expose
                // writable destinations, irrespective of the primary's resident length.
                dt.blocks.resize(target_blocks[t]);
                for (std::uint32_t b = 0; b < target_blocks[t]; ++b) {
                    const std::uint32_t owner_cp = (kv_cp > 1U) ? (b % kv_cp) : 0U;
                    const auto& owner = cp_allocs[owner_cp].tracks[t];
                    if (b >= owner.published_blocks) dt.blocks[b] = owner.blocks[b];
                }
            }

            const std::uint32_t dst_replica_id = ridx;

            const RemapCacheKey rkey{cmd.peer.instance_id, cmd.peer.incarnation_epoch,
                                     mf.src_replica_id,    dst_replica_id,
                                     include_draft,        mf.pd_handoff_mode};
            auto rit = remap_plan_cache.find(rkey);
            if (rit == remap_plan_cache.end()) {
                model::PdRemapCompileOptions copts{};
                copts.src_replica_id = mf.src_replica_id;
                copts.dst_replica_id = dst_replica_id;
                copts.include_draft  = include_draft;
                if (bridge) {
                    copts.state_transfer_mode = model::PdStateTransferMode::EncoderRegion1Only;
                    copts.bridge_row_bytes    = model_spec.bridge_row_bytes;
                }
                auto plan            = model::compile_pd_remap(src_inst, dst_inst, copts);
                rit                  = remap_plan_cache.emplace(rkey, std::move(plan)).first;
            }

            std::vector<context::SlotRef> states;
            if (sc.has_state_image()) {
                for (const auto& alloc : cp_allocs) states.push_back(alloc.state_slot.value());
                if (std::ranges::all_of(rit->second.state_ops,
                                        [](const auto& ops) { return ops.empty(); }))
                    throw std::invalid_argument("PD remap has no required state coverage");
            }
            if (bridge) {
                pull.bridge = core.acquire_bridge(ridx);
                if (!pull.bridge.valid()) throw std::runtime_error("Decode bridge pool exhausted");
            }
            pull.bridge_tokens           = mf.bridge_tokens;
            pull.encoder_swa_valid_floor = mf.encoder_swa_valid_floor;
            pull.tail_image_mask         = mf.tail_image_mask;
            pull.decoder_truncated       = mf.decoder_truncated;
            auto transfers               = model::materialize_pd_transfers(
                rit->second, mf, merged_dst_tracks, std::nullopt, pull.bridge.arena_offset, states);

            pull.transfer_id              = next_pd_pull_tid++;
            pull.req_id                   = rid;
            pull.spec                     = std::move(cmd.spec);
            pull.prefill_peer             = cmd.peer;
            pull.remote_lease_id          = cmd.u64_arg;
            pull.table_row                = alloc0.table_row;
            pull.matched_blocks           = alloc0.matched_blocks;
            pull.full_keys                = full_keys;
            pull.publish_blocks_per_track = std::move(publish_blocks);
            pull.has_draft_context        = include_draft;
            std::vector<model::PdRankTransferJob> jobs;
            jobs.reserve(transfers.size());
            for (const auto& tr : transfers) {
                if (tr.ops.empty()) { continue; }
                model::PdPeerHandle rp{cmd.peer.instance_id, cmd.peer.incarnation_epoch,
                                       tr.src_rank};
                for (const auto& op : tr.ops) pull.transfer_bytes += op.bytes * op.height;
                pull.remote_rank_peers.push_back(rp);
                jobs.push_back(model::PdRankTransferJob{tr.dst_rank, rp, tr.dst_tier, tr.ops});
            }

            if (jobs.empty()) {
                finish_pd_pull_success(std::move(pull), now_ns);
                return;
            }

            const std::uint64_t tid = pull.transfer_id;
            if (pull.spec.pd_lease_deadline_ns && steady_now_ns() >= *pull.spec.pd_lease_deadline_ns) {
                release_pd_pull_sequences(pull);
                emit_fail("decode_import_failed: export lease expired");
                return;
            }
            if (!backend_ref.submit_pd_transfer(tid, jobs)) {
                release_pd_pull_sequences(pull);
                emit_fail("decode_import_failed: backend rejected submit_pd_transfer");
                return;
            }
            req_to_pd_pull[rid] = tid;
            active_pd_pulls.emplace(tid, std::move(pull));
        } catch (const std::exception& ex) {
            release_pd_pull_sequences(pull);
            emit_fail(std::string("decode_import_failed: ") + ex.what());
        }
    }

    bool process_commands(std::uint64_t now_ns) {
        if (cmd_drain_buf.empty()) return false;

        for (auto& cmd : cmd_drain_buf) {
            switch (cmd.kind) {
            case CmdKind::Submit:
                try {
                    (void)core.submit(std::move(cmd.spec));
                } catch (const std::exception& ex) {
                    RequestDeltaEvent ev;
                    ev.request_id    = cmd.req_id;
                    ev.finished      = true;
                    ev.finish_reason = FinishReason::Error;
                    ev.error         = ex.what();
                    if (const auto* e = dynamic_cast<const RequestError*>(&ex)) ev.error_kind = e->kind();
                    command_events.push_back(std::move(ev));
                }
                break;

            case CmdKind::Cancel: {
                (void)core.cancel(cmd.req_id, now_ns);
                if (std::erase_if(deferred_pulls, [&](const Command& queued) {
                        return queued.req_id == cmd.req_id;
                    })) {
                    RequestDeltaEvent ev;
                    ev.request_id = cmd.req_id;
                    ev.finished = true;
                    ev.finish_reason = FinishReason::Cancelled;
                    command_events.push_back(std::move(ev));
                }
                const auto pit = pending_pd_imports.find(cmd.req_id);
                if (pit != pending_pd_imports.end()) {
                    if (pit->second.dst_seq != context::kInvalidId &&
                        pit->second.replica_idx < core.replica_count()) {
                        core.context_store(pit->second.replica_idx)
                            .release_sequence(pit->second.dst_seq);
                    }
                    pending_pd_imports.erase(pit);
                    RequestDeltaEvent ev;
                    ev.request_id    = cmd.req_id;
                    ev.finished      = true;
                    ev.finish_reason = FinishReason::Cancelled;
                    command_events.push_back(std::move(ev));
                }
                if (const auto ait = req_to_pd_pull.find(cmd.req_id); ait != req_to_pd_pull.end()) {
                    if (auto pit2 = active_pd_pulls.find(ait->second);
                        pit2 != active_pd_pulls.end()) {
                        pit2->second.cancelled = true;
                    }
                }
                break;
            }

            case CmdKind::SetStepTiming:
                try {
                    core.set_step_timing_enabled(cmd.u64_arg != 0);
                    publish_snapshot(now_ns);
                    cmd.void_promise->set_value();
                } catch (...) { cmd.void_promise->set_exception(std::current_exception()); }
                break;

            case CmdKind::RoleSwitch:
                core.request_role_switch(cmd.role);
                break;

            case CmdKind::Refit:
                core.pause_drain();
                if (!active_refit.has_value()) {
                    active_refit = PendingRefit{cmd.u64_arg, std::move(cmd.void_promise)};
                } else {
                    pending_refits.push_back(PendingRefit{cmd.u64_arg, std::move(cmd.void_promise)});
                }
                break;

            case CmdKind::IssueExportLease:
                try {
                    const std::uint32_t idx =
                        cmd.replica_idx < core.replica_count() ? cmd.replica_idx : 0U;
                    const std::uint64_t lid =
                        issue_prefix_lease(idx, cmd.peer, cmd.node_ids, now_ns, cmd.ttl_ns);
                    if (cmd.u64_promise) cmd.u64_promise->set_value(lid);
                } catch (...) {
                    if (cmd.u64_promise) cmd.u64_promise->set_exception(std::current_exception());
                }
                break;

            case CmdKind::ExportPrefixLeaseAsync: {
                ExportedPrefixLease res{};
                try {
                    // Find the local replica holding the longest published prefix for this request.
                    std::uint32_t best_r = 0;
                    context::PrefixMatch best_m{};
                    const std::uint64_t effective_ns = context::derive_prefix_namespace(
                        cmd.u64_arg, core.stats().weight_epoch, cmd.lora_id);
                    for (std::uint32_t r = 0; r < core.replica_count(); ++r) {
                        auto& st        = core.context_store(r);
                        const auto keys = st.compute_prefix_keys(effective_ns, cmd.tokens, cmd.mm_tags);
                        if (keys.empty()) continue;
                        auto m = core.match_export_prefix(r, keys);
                        if (m.node_ids.size() > best_m.node_ids.size()) {
                            best_m = std::move(m);
                            best_r = r;
                        }
                    }
                    res.replica_idx = best_r;
                    if (!best_m.node_ids.empty()) {
                        res.lease_id = issue_prefix_lease(best_r, cmd.peer, best_m.node_ids,
                                                          now_ns, cmd.ttl_ns);
                        res.node_ids = std::move(best_m.node_ids);
                    }
                } catch (...) {}
                if (cmd.export_cb) {
                    try {
                        cmd.export_cb(std::move(res));
                    } catch (...) {}
                }
                break;
            }

            case CmdKind::BindExportLeasePeer: {
                auto it = active_export_leases.find(cmd.u64_arg);
                if (it == active_export_leases.end()) break;
                auto& lease = it->second;
                if (lease.quarantined || lease.peer.instance_id || !cmd.peer.instance_id ||
                    steady_now_ns() >= lease.expires_ns) break;
                lease.peer = cmd.peer;
                for_each_reader(lease, [&](auto& store, auto lid) {
                    store.bind_remote_reader_peer(lid, cmd.peer);
                });
                break;
            }

            case CmdKind::ReleaseExportLease:
                if (auto it = active_export_leases.find(cmd.u64_arg);
                    it != active_export_leases.end()) {
                    release_export(it, cmd.fence);
                }
                break;

            case CmdKind::PeerDisconnected:
                for (auto& [lid, lease] : active_export_leases) {
                    if (lease.peer == cmd.peer ||
                        (!lease.peer.instance_id &&
                         std::ranges::find(cmd.lease_ids, lid) != cmd.lease_ids.end())) {
                        quarantine(lease, cmd.peer);
                    }
                }
                drain_peer(cmd.peer);
                break;

            case CmdKind::StartPdManifestImport:
                start_pd_manifest_import_rt(cmd, now_ns);
                break;

            case CmdKind::PeerQuarantineReclaimed:
                drain_peer(cmd.peer, cmd.fence);
                break;

            case CmdKind::StartPdImport:
                try {
                    const model::RequestId rid = cmd.spec.request_id;
                    const std::uint32_t ridx =
                        cmd.replica_idx < core.replica_count() ? cmd.replica_idx : 0U;
                    auto& store    = core.context_store(ridx);
                    const auto& sc = store.schema();
                    PendingPdImport rec;
                    rec.spec        = std::move(cmd.spec);
                    rec.replica_idx = ridx;
                    rec.weight_epoch = core.stats().weight_epoch;
                    if (rec.spec.pd_lease_deadline_ns &&
                        steady_now_ns() >= *rec.spec.pd_lease_deadline_ns)
                        throw std::runtime_error("decode_import_failed: export lease expired");

                    std::vector<context::TransferCopy> copies = std::move(cmd.copies);
                    const std::uint32_t n_blocks =
                        static_cast<std::uint32_t>(rec.spec.pd_imported_nodes.size());
                    if (copies.empty() && n_blocks > 0 && sc.block_tokens > 0 &&
                        sc.track_count() > 0) {
                        const auto dst_seq = store.create_sequence();
                        bool ok            = true;
                        for (std::uint32_t b = 0; b < n_blocks && ok; ++b) {
                            for (std::uint32_t t = 0; t < sc.track_count(); ++t) {
                                auto slot = store.allocate_tail_block(dst_seq, t);
                                if (!slot.has_value()) {
                                    (void)store.evict_to_free(
                                        sc.paged_tracks[t].spec.residency ==
                                                context::TrackResidency::HostDirect
                                            ? context::StorageTier::Host
                                            : context::StorageTier::Device,
                                        context::kChunkBytes * 2);
                                    slot = store.allocate_tail_block(dst_seq, t);
                                }
                                if (!slot.has_value()) {
                                    ok = false;
                                    break;
                                }
                                if (slot->valid()) {
                                    copies.push_back(context::TransferCopy{
                                        slot->tier,
                                        slot->tier,
                                        t,
                                        0,
                                        slot->byte_offset,
                                        slot->bytes,
                                    });
                                }
                            }
                        }
                        if (!ok) {
                            store.release_sequence(dst_seq);
                            throw std::runtime_error(
                                "Decode worker lacks KV capacity for PD import destination");
                        }
                        rec.dst_seq         = dst_seq;
                        rec.reserved_blocks = n_blocks;
                    }
                    for (const auto& c : copies) rec.transferred_bytes += c.bytes;

                    (void)pd.start_import(rid, cmd.peer, cmd.u64_arg, std::move(copies), now_ns);
                    pending_pd_imports.emplace(rid, std::move(rec));
                } catch (const std::exception& ex) {
                    RequestDeltaEvent ev;
                    ev.request_id    = cmd.req_id;
                    ev.finished      = true;
                    ev.finish_reason = FinishReason::Error;
                    ev.error         = ex.what();
                    if (const auto* e = dynamic_cast<const RequestError*>(&ex)) ev.error_kind = e->kind();
                    command_events.push_back(std::move(ev));
                }
                break;

            case CmdKind::DemoteNode: {
                if (cmd.replica_idx < core.replica_count()) {
                    auto& store = core.context_store(cmd.replica_idx);
                    if (auto plan = store.begin_demote_to_host(cmd.node_id, cmd.target)) {
                        BgTransferJob job;
                        job.kind         = BgJobKind::DemoteCopy;
                        job.job_id       = next_bg_job_id.fetch_add(1, std::memory_order_relaxed);
                        job.replica_idx  = cmd.replica_idx;
                        job.migration_id = plan->id;
                        job.node_id      = cmd.node_id;
                        job.copies       = std::move(plan->copies);
                        for (const auto& c : job.copies) job.total_bytes += c.bytes;
                        // The explicit node handle belongs to the primary store only.
                        const auto id = job.job_id;
                        if (dispatch_mux) dispatch_mux->set_ranges(id, std::vector<std::uint32_t>(
                            core.cp_size(), static_cast<std::uint32_t>(job.copies.size())));
                        if (!bg.enqueue(std::move(job))) {
                            if (dispatch_mux) (void)dispatch_mux->take_failure(id);
                            store.abort_demote_to_host(plan->id);
                        }
                    }
                }
                break;
            }

            case CmdKind::QueryStatus:
                if (cmd.status_promise) {
                    cmd.status_promise->set_value(core.request_status(cmd.req_id));
                }
                break;
            }
        }
        return true;
    }

    static constexpr std::uint64_t kCoreTransferIdBit = (std::uint64_t{1} << 62);

    bool dispatch_core_host_transfers() {
        auto pending = core.poll_pending_host_transfers();
        if (pending.empty()) return false;
        for (auto& tx : pending) {
            BgTransferJob job;
            job.kind        = tx.is_promote ? BgJobKind::PromoteCopy : BgJobKind::DemoteCopy;
            job.job_id      = tx.transfer_id | kCoreTransferIdBit;
            job.replica_idx = tx.replica_idx;
            job.copies      = std::move(tx.copies);
            job.total_bytes = tx.total_bytes;
            const auto id = job.job_id;
            if (dispatch_mux) dispatch_mux->set_ranges(id, std::move(tx.cp_ends));
            if (!bg.enqueue(std::move(job))) {
                if (dispatch_mux) (void)dispatch_mux->take_failure(id);
                core.on_host_transfer_completed(tx.transfer_id, false, 0);
            }
        }
        return true;
    }

    bool process_bg_completions() {
        bool any = false;
        BgEvent ev{};
        while (bg.poll_event(ev)) {
            any = true;
            if (ev.kind != BgEventKind::TransferCompleted) continue;
            if (dispatch_mux) {
                if (auto error = dispatch_mux->take_failure(ev.job_id)) {
                    if (!error->remote_retired) {
                        // The driver's fatal outcome closes admission. Retain both migration
                        // pins until backend destruction because DMA may still be in flight.
                        continue;
                    }
                    ev.ok = false;
                }
            }
            if ((ev.job_id & kCoreTransferIdBit) != 0ULL) {
                const std::uint64_t core_tx_id = ev.job_id & ~kCoreTransferIdBit;
                core.on_host_transfer_completed(core_tx_id, ev.ok, ev.elapsed_ns);
                continue;
            }
            if (ev.replica_idx >= core.replica_count()) continue;
            auto& store = core.context_store(ev.replica_idx);
            if (ev.job_kind == BgJobKind::DemoteCopy) {
                if (ev.ok) {
                    store.complete_demote_to_host(ev.migration_id, core.replica_retirement_fence(ev.replica_idx),
                                                  /*drop_device=*/true);
                } else {
                    store.abort_demote_to_host(ev.migration_id);
                }
            } else if (ev.job_kind == BgJobKind::PromoteCopy) {
                if (ev.ok) {
                    store.complete_promote_to_device(ev.migration_id);
                } else {
                    store.abort_promote_to_device(ev.migration_id);
                }
            }
        }
        return any;
    }

    void rt_loop(std::promise<void> started) {
        current_rt = this;
        try {
            backend_ref.on_execution_thread_start();
            started.set_value();
        } catch (...) {
            stop_flag.store(true, std::memory_order_release);
            started.set_exception(std::current_exception());
        }
        while (!stop_flag.load(std::memory_order_acquire)) {
            cmd_drain_buf.clear();
            {
                std::lock_guard lk(wakeup->cmd_mu);
                cmd_drain_buf.swap(cmd_queue);
                wakeup->media_ready   = false;
                wakeup->grammar_ready = false;
                wakeup->bg_ready      = false;
            }
            // Timestamp after dequeue so even submit + cancel in one cycle finish after arrival.
            const std::uint64_t now_ns = steady_now_ns();
            bool progressed            = process_commands(now_ns);
            if (process_bg_completions()) progressed = true;

            // Complete active weight refit once drained, then advance queued refits.
            if (active_refit.has_value() && core.is_drained()) {
                auto refit = std::move(*active_refit);
                active_refit.reset();
                try {
                    core.refit_weights(refit.epoch);
                    if (pending_refits.empty()) core.resume();
                    publish_snapshot(now_ns);
                    if (refit.promise) refit.promise->set_value();
                } catch (...) {
                    if (pending_refits.empty()) core.resume();
                    publish_snapshot(now_ns);
                    if (refit.promise) refit.promise->set_exception(std::current_exception());
                }
                if (!pending_refits.empty()) {
                    active_refit = std::move(pending_refits.front());
                    pending_refits.pop_front();
                    core.pause_drain();
                }
                progressed = true;
            }

            // Give all waiting imports one turn after the drain, before decode can
            // occupy the flight window again. A new relocation starts another drain.
            for (auto count = deferred_pulls.size(); count && (core.is_drained() || !core.healthy());
                 --count) {
                auto retry = std::move(deferred_pulls.front());
                deferred_pulls.pop_front();
                start_pd_manifest_import_rt(retry, now_ns);
                progressed = true;
            }

            // Stage 5 real heterogeneous PD data-plane pull completions (RT-exclusive).
            if (!active_pd_pulls.empty()) {
                for (const auto& res : backend_ref.poll_pd_transfers()) {
                    auto it = active_pd_pulls.find(res.transfer_id);
                    if (it == active_pd_pulls.end()) { continue; }
                    auto pull = std::move(it->second);
                    active_pd_pulls.erase(it);
                    req_to_pd_pull.erase(pull.req_id);
                    if (res.ok && res.remote_retired) {
                        ++pd_pulls_completed_rt;
                        pd_bytes_imported_rt += res.bytes;
                        pd_pull_duration_ms_rt += res.duration_ms;
                        finish_pd_pull_success(std::move(pull), now_ns);
                    } else {
                        ++pd_pulls_failed_rt;
                        if (!res.remote_retired) {
                            for (const auto& rp : pull.remote_rank_peers) {
                                try {
                                    backend_ref.pd_disconnect_peer(rp, 1000U);
                                } catch (const std::exception& ex) {
                                    ninfer::log::error("engine", ex.what());
                                }
                            }
                            quarantine_pull(pull);
                        } else {
                            release_pd_pull_sequences(pull);
                        }
                        RequestDeltaEvent ev;
                        ev.request_id    = pull.req_id;
                        ev.finished      = true;
                        ev.finish_reason = pull.cancelled ? FinishReason::Cancelled
                                                          : FinishReason::Error;
                        if (!pull.cancelled) {
                            ev.error = "decode_import_failed: " + res.error;
                        }
                        command_events.push_back(std::move(ev));
                    }
                    progressed = true;
                }
            }

            // PD AfterImport progression and failure propagation (RT-exclusive).
            pd.tick_imports(now_ns);
            for (model::RequestId rid : pd.poll_imported_requests()) {
                const auto it = pending_pd_imports.find(rid);
                if (it != pending_pd_imports.end()) {
                    PendingPdImport rec = std::move(it->second);
                    pending_pd_imports.erase(it);
                    if (rec.weight_epoch != core.stats().weight_epoch) {
                        if (rec.dst_seq != context::kInvalidId)
                            core.context_store(rec.replica_idx).release_sequence(rec.dst_seq);
                        RequestDeltaEvent ev;
                        ev.request_id = rid;
                        ev.finished = true;
                        ev.finish_reason = FinishReason::Error;
                        ev.error = "Weight refit invalidated PD import";
                        command_events.push_back(std::move(ev));
                        progressed = true;
                        continue;
                    }
                    rec.spec.imported_from_pd = true;

                    if (rec.dst_seq != context::kInvalidId &&
                        rec.replica_idx < core.replica_count()) {
                        auto& store            = core.context_store(rec.replica_idx);
                        const std::uint32_t bt = store.schema().block_tokens;
                        const std::uint64_t ns = context::derive_prefix_namespace(
                            rec.spec.namespace_id, core.stats().weight_epoch, rec.spec.lora_id);
                        const auto keys =
                            store.compute_prefix_keys(ns, rec.spec.prompt_tokens, rec.spec.mm_tags);
                        const std::uint32_t pub_n =
                            std::min<std::uint32_t>(rec.reserved_blocks,
                                                    static_cast<std::uint32_t>(keys.size()));
                        for (std::uint32_t b = 0; b < pub_n; ++b) {
                            (void)store.publish_full_block(rec.dst_seq, b, keys[b]);
                        }
                        store.release_sequence(rec.dst_seq);
                        rec.spec.pd_imported_tokens = std::min<std::uint32_t>(
                            static_cast<std::uint32_t>(rec.spec.prompt_tokens.size()), pub_n * bt);
                    } else if (rec.transferred_bytes > 0) {
                        rec.spec.pd_imported_tokens =
                            static_cast<std::uint32_t>(rec.spec.prompt_tokens.size());
                    }

                    try {
                        (void)core.submit(std::move(rec.spec));
                        emit_pd_imported(rid);
                    } catch (const std::exception& ex) {
                        RequestDeltaEvent ev;
                        ev.request_id    = rid;
                        ev.finished      = true;
                        ev.finish_reason = FinishReason::Error;
                        ev.error         = ex.what();
                        if (const auto* e = dynamic_cast<const RequestError*>(&ex)) ev.error_kind = e->kind();
                        command_events.push_back(std::move(ev));
                    }
                    progressed = true;
                }
            }
            for (const auto& fail : pd.poll_failed_imports()) {
                const auto it = pending_pd_imports.find(fail.request_id);
                if (it != pending_pd_imports.end()) {
                    if (it->second.dst_seq != context::kInvalidId &&
                        it->second.replica_idx < core.replica_count()) {
                        core.context_store(it->second.replica_idx)
                            .release_sequence(it->second.dst_seq);
                    }
                    pending_pd_imports.erase(it);
                    RequestDeltaEvent ev;
                    ev.request_id    = fail.request_id;
                    ev.finished      = true;
                    ev.finish_reason = FinishReason::Error;
                    ev.error         = fail.reason;
                    command_events.push_back(std::move(ev));
                    progressed = true;
                }
            }

            const std::uint64_t maint_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    config.pd_maintenance_interval)
                    .count());
            if (now_ns - last_pd_maint_ns >= maint_ns) {
                last_pd_maint_ns = now_ns;
                maintain_exports(now_ns);
            }

            if (core.tick(now_ns)) progressed = true;
            if (dispatch_core_host_transfers()) progressed = true;
            auto evs = core.poll_events();
            if (!evs.empty()) {
                for (const auto& ev : evs) {
                    if (ev.exported_prefill.has_value() &&
                        ev.exported_prefill->export_lease_id != 0U) {
                        const auto& ep = *ev.exported_prefill;
                        active_export_leases.emplace(ep.export_lease_id, ExportedLeaseEntry{
                            ep.replica_idx, ep.cp_lease_ids, context::PeerId{0, 0},
                            now_ns + ep.ttl_ms * 1'000'000ULL, false, ep.bridge});
                    }
                }
                progressed = true;
            }

            // Only the RT thread writes latest_snapshot. Readers take snap_mu during publication.
            constexpr std::uint64_t kSnapshotIntervalNs = 20'000'000;
            if (progressed || !latest_snapshot.running ||
                now_ns - latest_snapshot.snapshot_ns >= kSnapshotIntervalNs ||
                core.healthy() != latest_snapshot.healthy ||
                core.is_drained() != latest_snapshot.drained ||
                core.serving_role() != latest_snapshot.role ||
                core.pending_role_switch() != latest_snapshot.pending_role ||
                active_refit.has_value() != latest_snapshot.paused) {
                publish_snapshot(now_ns);
            }

            // Command failures and PD completions must observe the same published cycle as
            // ordinary core completions, including any lease accounting above.
            if (!command_events.empty()) {
                emit_events(std::exchange(command_events, {}));
            }
            if (!evs.empty()) emit_events(std::move(evs));
            if (progressed) poll_and_emit_prefix_deltas();

            if (!progressed && !stop_flag.load(std::memory_order_acquire)) {
                if (core.has_in_flight() || !active_pd_pulls.empty()) {
                    // Active GPU step in flight: yield without kernel timer slack (~150 us)
                    // so Overlap=1 and speculative steps launch within microseconds of completion.
                    std::this_thread::yield();
                } else {
                    if (step_observer) step_observer->on_engine_idle();
                    std::unique_lock lk(wakeup->cmd_mu);
                    wakeup->cmd_cv.wait_for(lk, config.idle_wait, [this]() {
                        return stop_flag.load(std::memory_order_acquire) || wakeup->media_ready ||
                               wakeup->grammar_ready || wakeup->bg_ready || !cmd_queue.empty();
                    });
                }
            }
        }

        core.cancel_media_jobs();
        // R7: Atomically close ingress & settle all queued promises on shutdown!
        std::vector<Command> leftover;
        {
            std::lock_guard lk(wakeup->cmd_mu);
            ingress_closed = true;
            leftover.swap(cmd_queue);
        }
        for (auto& c : leftover) settle_rejected_cmd(c);
        if (active_refit.has_value() && active_refit->promise) {
            active_refit->promise->set_exception(
                std::make_exception_ptr(std::runtime_error("EngineRuntime stopped")));
            active_refit.reset();
        }
        while (!pending_refits.empty()) {
            if (pending_refits.front().promise) {
                pending_refits.front().promise->set_exception(
                    std::make_exception_ptr(std::runtime_error("EngineRuntime stopped")));
            }
            pending_refits.pop_front();
        }
        for (auto& [rid, rec] : pending_pd_imports) {
            (void)rid;
            if (rec.dst_seq != context::kInvalidId && rec.replica_idx < core.replica_count()) {
                core.context_store(rec.replica_idx).release_sequence(rec.dst_seq);
            }
        }
        pending_pd_imports.clear();
        for (auto& [tid, pull] : active_pd_pulls) {
            (void)tid;
            quarantine_pull(pull);
        }
        deferred_pulls.clear();
        active_pd_pulls.clear();
        req_to_pd_pull.clear();
        publish_snapshot(steady_now_ns());
    }
};

EngineRuntime::EngineRuntime(EngineRuntimeConfig config, model::ExecutionBackend& backend,
                             text::GrammarCompiler* grammar_compiler,
                             TransferSubmitter* pd_submitter, StepObserver* observer)
    : impl_(std::make_unique<Impl>(std::move(config), backend, grammar_compiler, pd_submitter,
                                   observer)) {}

EngineRuntime::~EngineRuntime() { stop(); }

void EngineRuntime::set_event_callback(DeltaEventCallback cb) {
    std::lock_guard lk(impl_->cb_mu);
    impl_->event_cb = std::move(cb);
}

void EngineRuntime::set_pd_imported_callback(PdImportedCallback cb) {
    std::lock_guard lk(impl_->cb_mu);
    impl_->pd_imported_cb = std::move(cb);
}

void EngineRuntime::set_prefix_delta_callback(PrefixDeltaCallback cb) {
    std::lock_guard lk(impl_->cb_mu);
    impl_->prefix_delta_cb = std::move(cb);
}

void EngineRuntime::start() {
    if (impl_->running_flag.exchange(true, std::memory_order_acq_rel)) return;
    {
        std::lock_guard lk(impl_->wakeup->cmd_mu);
        impl_->ingress_closed = false;
    }
    impl_->stop_flag.store(false, std::memory_order_release);
    std::promise<void> started;
    auto ready = started.get_future();
    try {
        impl_->bg.start();
        impl_->rt_thread = std::thread(&Impl::rt_loop, impl_.get(), std::move(started));
        ready.get();
    } catch (...) {
        stop();
        throw;
    }
}

void EngineRuntime::stop() {
    if (!impl_) return;
    impl_->stop_flag.store(true, std::memory_order_release);
    impl_->wakeup->cmd_cv.notify_all();
    if (impl_->rt_thread.joinable()) impl_->rt_thread.join();
    impl_->bg.stop();
    impl_->running_flag.store(false, std::memory_order_release);
}

bool EngineRuntime::running() const noexcept {
    return impl_->running_flag.load(std::memory_order_acquire);
}

model::RequestId EngineRuntime::submit(RequestSpec spec) {
    impl_->prepare_grammar(spec);
    if (spec.request_id == 0) {
        spec.request_id = impl_->next_req_id.fetch_add(1, std::memory_order_relaxed);
    } else {
        std::uint64_t cur = impl_->next_req_id.load(std::memory_order_relaxed);
        while (cur <= spec.request_id &&
               !impl_->next_req_id.compare_exchange_weak(cur, spec.request_id + 1)) {}
    }
    const model::RequestId id = spec.request_id;
    Impl::Command cmd;
    cmd.kind   = Impl::CmdKind::Submit;
    cmd.req_id = id;
    cmd.spec   = std::move(spec);
    impl_->push_cmd(std::move(cmd));
    return id;
}

void EngineRuntime::cancel(model::RequestId request_id) {
    Impl::Command cmd;
    cmd.kind   = Impl::CmdKind::Cancel;
    cmd.req_id = request_id;
    impl_->push_cmd(std::move(cmd));
}

void EngineRuntime::set_step_timing_enabled(bool enabled) {
    if (Impl::current_rt == impl_.get()) {
        impl_->core.set_step_timing_enabled(enabled);
        impl_->publish_snapshot(steady_now_ns());
        return;
    }
    if (!running()) throw std::runtime_error("EngineRuntime is not running");
    Impl::Command cmd;
    cmd.kind         = Impl::CmdKind::SetStepTiming;
    cmd.u64_arg      = enabled;
    cmd.void_promise = std::make_shared<std::promise<void>>();
    auto done        = cmd.void_promise->get_future();
    impl_->push_cmd(std::move(cmd));
    done.get();
}

void EngineRuntime::request_role_switch(ServingRole new_role) {
    Impl::Command cmd;
    cmd.kind = Impl::CmdKind::RoleSwitch;
    cmd.role = new_role;
    impl_->push_cmd(std::move(cmd));
}

std::future<void> EngineRuntime::request_refit(std::uint64_t new_weight_epoch) {
    auto p   = std::make_shared<std::promise<void>>();
    auto fut = p->get_future();
    Impl::Command cmd;
    cmd.kind         = Impl::CmdKind::Refit;
    cmd.u64_arg      = new_weight_epoch;
    cmd.void_promise = std::move(p);
    impl_->push_cmd(std::move(cmd));
    return fut;
}

std::future<std::uint64_t>
EngineRuntime::issue_export_lease(std::uint32_t replica_idx, context::PeerId decode_peer,
                                  std::vector<context::NodeId> node_ids, std::uint64_t ttl_ns) {
    auto p   = std::make_shared<std::promise<std::uint64_t>>();
    auto fut = p->get_future();
    Impl::Command cmd;
    cmd.kind        = Impl::CmdKind::IssueExportLease;
    cmd.replica_idx = replica_idx;
    cmd.peer        = decode_peer;
    cmd.node_ids    = std::move(node_ids);
    cmd.ttl_ns      = ttl_ns;
    cmd.u64_promise = std::move(p);
    impl_->push_cmd(std::move(cmd));
    return fut;
}

void EngineRuntime::export_prefix_lease_async(std::uint64_t namespace_id,
                                              std::vector<TokenId> tokens,
                                              std::vector<context::MultimodalTag> mm_tags,
                                              context::PeerId decode_peer, std::uint64_t ttl_ns,
                                              std::function<void(ExportedPrefixLease)> on_done,
                                              std::uint64_t lora_id) {
    Impl::Command cmd;
    cmd.kind      = Impl::CmdKind::ExportPrefixLeaseAsync;
    cmd.u64_arg   = namespace_id;
    cmd.lora_id   = lora_id;
    cmd.tokens    = std::move(tokens);
    cmd.mm_tags   = std::move(mm_tags);
    cmd.peer      = decode_peer;
    cmd.ttl_ns    = ttl_ns;
    cmd.export_cb = std::move(on_done);
    impl_->push_cmd(std::move(cmd));
}

void EngineRuntime::release_export_lease(std::uint64_t lease_id, context::RetirementFence fence) {
    Impl::Command cmd;
    cmd.kind    = Impl::CmdKind::ReleaseExportLease;
    cmd.u64_arg = lease_id;
    cmd.fence   = fence;
    impl_->push_cmd(std::move(cmd));
}

void EngineRuntime::bind_export_lease_peer(std::uint64_t lease_id, context::PeerId decode_peer) {
    Impl::Command cmd;
    cmd.kind    = Impl::CmdKind::BindExportLeasePeer;
    cmd.u64_arg = lease_id;
    cmd.peer    = decode_peer;
    impl_->push_cmd(std::move(cmd));
}

void EngineRuntime::on_peer_disconnected(context::PeerId peer,
                                         std::vector<std::uint64_t> explicit_lease_ids) {
    Impl::Command cmd;
    cmd.kind      = Impl::CmdKind::PeerDisconnected;
    cmd.peer      = peer;
    cmd.lease_ids = std::move(explicit_lease_ids);
    impl_->push_cmd(std::move(cmd));
}

void EngineRuntime::register_remote_pd_layout(context::PeerId peer, model::PdInstanceLayout layout) {
    std::lock_guard lk(impl_->pd_layout_mu);
    impl_->remote_pd_layouts[peer] = std::move(layout);
}

bool EngineRuntime::has_remote_pd_layout(context::PeerId peer) const {
    std::lock_guard lk(impl_->pd_layout_mu);
    return impl_->remote_pd_layouts.contains(peer);
}

std::optional<model::PdInstanceLayout>
EngineRuntime::remote_pd_layout(context::PeerId peer) const {
    std::lock_guard lk(impl_->pd_layout_mu);
    auto it = impl_->remote_pd_layouts.find(peer);
    if (it == impl_->remote_pd_layouts.end()) { return std::nullopt; }
    return it->second;
}

void EngineRuntime::on_peer_quarantine_reclaimed(context::PeerId peer,
                                                 context::RetirementFence fence) {
    Impl::Command cmd;
    cmd.kind  = Impl::CmdKind::PeerQuarantineReclaimed;
    cmd.peer  = peer;
    cmd.fence = fence;
    impl_->push_cmd(std::move(cmd));
}

model::RequestId EngineRuntime::start_pd_import(RequestSpec spec, context::PeerId prefill_peer,
                                                std::uint64_t remote_export_lease_id,
                                                std::vector<context::TransferCopy> copies) {
    impl_->prepare_grammar(spec);
    if (spec.request_id == 0) {
        spec.request_id = impl_->next_req_id.fetch_add(1, std::memory_order_relaxed);
    }
    const model::RequestId id = spec.request_id;
    Impl::Command cmd;
    cmd.kind    = Impl::CmdKind::StartPdImport;
    cmd.req_id  = id;
    cmd.spec    = std::move(spec);
    cmd.peer    = prefill_peer;
    cmd.u64_arg = remote_export_lease_id;
    cmd.copies  = std::move(copies);
    impl_->push_cmd(std::move(cmd));
    return id;
}

model::RequestId EngineRuntime::start_pd_manifest_import(RequestSpec spec,
                                                         context::PeerId prefill_peer,
                                                         std::uint64_t remote_export_lease_id,
                                                         model::PdContextManifest src_manifest) {
    impl_->prepare_grammar(spec);
    if (spec.request_id == 0) {
        spec.request_id = impl_->next_req_id.fetch_add(1, std::memory_order_relaxed);
    } else {
        std::uint64_t cur = impl_->next_req_id.load(std::memory_order_relaxed);
        while (cur <= spec.request_id &&
               !impl_->next_req_id.compare_exchange_weak(cur, spec.request_id + 1)) {}
    }
    const model::RequestId id = spec.request_id;
    Impl::Command cmd;
    cmd.kind         = Impl::CmdKind::StartPdManifestImport;
    cmd.req_id       = id;
    cmd.spec         = std::move(spec);
    cmd.peer         = prefill_peer;
    cmd.u64_arg      = remote_export_lease_id;
    cmd.src_manifest = std::move(src_manifest);
    impl_->push_cmd(std::move(cmd));
    return id;
}

void EngineRuntime::request_demote_to_host(std::uint32_t replica_idx, context::NodeId node_id,
                                           context::MigrationTarget target) {
    Impl::Command cmd;
    cmd.kind        = Impl::CmdKind::DemoteNode;
    cmd.replica_idx = replica_idx;
    cmd.node_id     = node_id;
    cmd.target      = target;
    impl_->push_cmd(std::move(cmd));
}

EngineRuntimeSnapshot EngineRuntime::snapshot() const {
    std::lock_guard lk(impl_->snap_mu);
    return impl_->latest_snapshot;
}

const context::CompiledContextSchema& EngineRuntime::context_schema() const noexcept {
    return impl_->cached_schema;
}

std::uint32_t EngineRuntime::replica_count() const noexcept { return impl_->cached_replica_count; }

std::optional<RequestStatusView> EngineRuntime::request_status(model::RequestId id) const {
    if (!running()) return impl_->core.request_status(id);
    auto p   = std::make_shared<std::promise<std::optional<RequestStatusView>>>();
    auto fut = p->get_future();
    Impl::Command cmd;
    cmd.kind           = Impl::CmdKind::QueryStatus;
    cmd.req_id         = id;
    cmd.status_promise = std::move(p);
    impl_->push_cmd(std::move(cmd));
    return fut.get();
}

AsyncBackgroundPlane& EngineRuntime::background() noexcept { return impl_->bg; }

} // namespace ninfer::engine
