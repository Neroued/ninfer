#include "ninfer/core/task_pool.h"
#include "ninfer/engine/runtime.h"
#include "flat_map.h"

#include "ninfer/core/log.h"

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
    explicit TransferDispatchMux(TransferSubmitter* inner) noexcept : inner_(inner) {}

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
        return inner_->submit_copies_for_replica(id, replica_idx, copies);
    }

    std::vector<std::uint64_t> poll_for(bool is_pd) {
        if (!inner_) return {};
        std::lock_guard lk(mu_);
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
    std::mutex mu_;
    std::vector<std::uint64_t> pd_done_;
    std::vector<std::uint64_t> bg_done_;
};

struct EngineRuntime::Impl {
    enum class CmdKind : std::uint8_t {
        Submit,
        Cancel,
        RoleSwitch,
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
        std::size_t transferred_bytes = 0;
    };

    EngineRuntimeConfig config;
    model::ExecutionBackend& backend_ref;
    text::GrammarCompiler* grammar_compiler = nullptr;
    std::unique_ptr<TaskPool> grammar_pool;
    std::unique_ptr<TransferDispatchMux> dispatch_mux;
    std::unique_ptr<TransferDispatchMux::View> pd_submitter_view;
    std::unique_ptr<TransferDispatchMux::View> bg_submitter_view;
    EngineCore core;
    PdCoordinator pd;
    AsyncBackgroundPlane bg;
    context::CompiledContextSchema cached_schema;
    std::uint32_t cached_replica_count = 1;

    std::atomic<std::uint64_t> next_req_id{1};
    std::atomic<std::uint64_t> next_bg_job_id{1};
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> running_flag{false};

    mutable std::mutex cmd_mu;
    std::condition_variable cmd_cv;
    bool ingress_closed = false;
    std::vector<Command> cmd_queue;
    std::vector<Command> cmd_drain_buf;

    mutable std::mutex cb_mu;
    DeltaEventCallback event_cb;
    PdImportedCallback pd_imported_cb;
    PrefixDeltaCallback prefix_delta_cb;

    mutable std::mutex snap_mu;
    EngineRuntimeSnapshot latest_snapshot{};

    // RT-exclusive state (zero mutex needed).
    struct ExportedLeaseEntry {
        std::uint32_t replica_idx = 0;
        std::vector<std::uint64_t> cp_lease_ids{};
        context::PeerId peer{};
        std::uint64_t expires_ns = 0;
    };

    struct RemapCacheKey {
        std::uint64_t peer_instance = 0;
        std::uint64_t peer_epoch    = 0;
        std::uint32_t src_replica   = 0;
        std::uint32_t src_adp       = 0;
        std::uint32_t dst_replica   = 0;
        std::uint32_t dst_adp       = 0;
        bool include_draft          = false;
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
        context::ContextStepPatch admit_patch{};
        std::vector<context::ContextStepPatch> cp_admit_patches{};
        std::vector<model::PdPeerHandle> remote_rank_peers{};
        bool cancelled                = false;
    };

    mutable std::mutex pd_layout_mu;
    std::map<context::PeerId, model::PdInstanceLayout> remote_pd_layouts;
    std::map<RemapCacheKey, model::PdRemapPlan> remap_plan_cache;
    std::unordered_map<std::uint64_t, ExportedLeaseEntry> active_export_leases;
    std::unordered_map<std::uint64_t, ActivePdPull> active_pd_pulls;
    std::unordered_map<model::RequestId, std::uint64_t> req_to_pd_pull;
    std::uint64_t next_pd_pull_tid       = 1;
    std::uint64_t pd_leases_issued_rt    = 0;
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

    std::thread rt_thread;
    std::vector<RequestDeltaEvent> command_events;

    Impl(EngineRuntimeConfig cfg, model::ExecutionBackend& backend, text::GrammarCompiler* gc,
         TransferSubmitter* pd_submitter, StepObserver* observer)
        : config(std::move(cfg)),
          backend_ref(backend),
          grammar_compiler(gc),
          grammar_pool(gc ? std::make_unique<TaskPool>(TaskPoolOptions{
                                std::clamp(std::thread::hardware_concurrency() / 4U, 2U, 4U), 64, {}, {}})
                          : nullptr),
          dispatch_mux(pd_submitter ? std::make_unique<TransferDispatchMux>(pd_submitter) : nullptr),
          pd_submitter_view(dispatch_mux ? std::make_unique<TransferDispatchMux::View>(*dispatch_mux, true)
                                         : nullptr),
          bg_submitter_view(dispatch_mux ? std::make_unique<TransferDispatchMux::View>(*dispatch_mux, false)
                                         : nullptr),
          core(config.engine, backend, gc, observer, grammar_pool.get()),
          pd(pd_submitter_view.get(), config.pd),
          bg(config.pacer, bg_submitter_view.get(), 1024, config.allow_mock_host_transfers),
          cached_schema(core.context_store(0).schema()),
          cached_replica_count(core.replica_count()),
          last_prefix_delta_seq(core.replica_count(), 0) {
        if (config.engine.context_config.host_arena_bytes > 0 && !bg_submitter_view &&
            !config.allow_mock_host_transfers) {
            throw std::invalid_argument("EngineRuntime host arena requires a TransferSubmitter");
        }
        publish_snapshot(steady_now_ns());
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
            std::lock_guard lk(cmd_mu);
            if (ingress_closed) {
                settle_rejected_cmd(cmd);
                return false;
            }
            cmd_queue.push_back(std::move(cmd));
        }
        cmd_cv.notify_one();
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
        snap.kv_pressure            = core.kv_pressure();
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

        std::vector<context::PrefixDelta> batch;
        bool overflowed = false;
        for (std::uint32_t i = 0; i < core.replica_count(); ++i) {
            auto res = core.context_store(i).poll_prefix_deltas(last_prefix_delta_seq[i]);
            if (res.overflowed) {
                overflowed               = true;
                last_prefix_delta_seq[i] = res.next_seq_no;
            } else if (!res.deltas.empty()) {
                last_prefix_delta_seq[i] = res.next_seq_no;
                batch.insert(batch.end(), res.deltas.begin(), res.deltas.end());
            }
        }
        if (!batch.empty() || overflowed) {
            try {
                cb(std::move(batch), overflowed);
            } catch (...) {}
        }
    }


    void release_pd_pull_sequences(ActivePdPull& pull) {
        if (pull.replica_idx >= core.replica_count()) { return; }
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
            adopted.cp_seq_ids           = std::move(pull.cp_seq_ids);
            adopted.table_row            = pull.table_row;
            adopted.published_blocks     = pub_main;
            adopted.cached_prompt_tokens = std::min<std::uint32_t>(
                static_cast<std::uint32_t>(pull.spec.prompt_tokens.size()),
                pull.matched_blocks * bt);
            if (pub_main > 0U && pub_main <= pull.full_keys.size()) {
                adopted.last_prefix_key = pull.full_keys[pub_main - 1U];
            }
            adopted.has_draft_context = pull.has_draft_context;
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

        try {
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

            // Choose destination replica (honoring explicit target_replica_id from Router!).
            std::uint32_t ridx = 0U;
            if (cmd.spec.target_replica_id.has_value()) {
                if (*cmd.spec.target_replica_id < core.replica_count()) {
                    ridx = *cmd.spec.target_replica_id;
                }
            } else if (core.replica_count() > 1U) {
                double best_util = 2.0;
                for (std::uint32_t r = 0; r < core.replica_count(); ++r) {
                    const auto& dev_cap = core.context_store(r).capacity().device;
                    const double u = dev_cap.usable_bytes > 0U ? static_cast<double>(dev_cap.live_bytes) / static_cast<double>(dev_cap.usable_bytes) : 1.0;
                    if (u < best_util) {
                        best_util = u;
                        ridx      = r;
                    }
                }
            }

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
                // Match track by logical name against src_inst's rank 0 track names.
                if (!src_inst.rank_layouts.empty()) {
                    for (const auto& strk : src_inst.rank_layouts[0].tracks) {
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
                if (tname == "mtp_kv" && !include_draft) {
                    target_blocks[t]  = 0U;
                    publish_blocks[t] = 0U;
                }
            }

            const auto match0 = st0.match_kv_prefix_for_import(full_keys);
            const bool need_state = sc.has_state_image();
            context::ContextStepPatch admit_patch;
            std::vector<context::ContextStepPatch> cp_admit_patches(kv_cp);

            auto alloc0 =
                st0.begin_pd_import_sequence(match0, target_blocks, need_state, &admit_patch);
            if (!alloc0.has_value()) {
                emit_fail("decode_import_busy: insufficient KV/table capacity on decode replica");
                return;
            }

            SmallVector<context::SequenceId, 4> cp_seqs;
            std::vector<context::PdImportAllocation> cp_allocs;
            cp_allocs.push_back(*alloc0);
            bool cp_ok = true;
            for (std::uint32_t c = 1; c < kv_cp; ++c) {
                auto& stc        = core.context_store(ridx, c);
                const auto cm    = stc.match_kv_prefix_for_import(
                    std::span<const context::PrefixKey>(full_keys.data(),
                                                        std::min<std::size_t>(full_keys.size(),
                                                                              alloc0->matched_blocks)));
                auto ca = stc.begin_pd_import_sequence(cm, target_blocks, need_state,
                                                       &cp_admit_patches[c]);
                if (!ca.has_value()) {
                    cp_ok = false;
                    break;
                }
                cp_seqs.push_back(ca->seq_id);
                cp_allocs.push_back(*ca);
            }
            if (!cp_ok) {
                st0.set_sequence_importing(alloc0->seq_id, false);
                st0.release_sequence(alloc0->seq_id);
                for (std::uint32_t c = 1; c < cp_allocs.size(); ++c) {
                    auto& stc = core.context_store(ridx, c);
                    stc.set_sequence_importing(cp_allocs[c].seq_id, false);
                    stc.release_sequence(cp_allocs[c].seq_id);
                }
                emit_fail("decode_import_busy: insufficient KV capacity on decode CP rank");
                return;
            }

            // Merge per-CP allocated destination track blocks into global logical block order.
            std::vector<context::ExportedTrackBlocks> merged_dst_tracks(tc);
            for (std::uint32_t t = 0; t < tc; ++t) {
                auto& dt            = merged_dst_tracks[t];
                dt.track_id         = t;
                dt.published_blocks = alloc0->tracks[t].published_blocks;
                dt.blocks.resize(target_blocks[t]);
                for (std::uint32_t b = 0; b < target_blocks[t]; ++b) {
                    const std::uint32_t owner_cp = (kv_cp > 1U) ? (b % kv_cp) : 0U;
                    if (owner_cp < cp_allocs.size() && t < cp_allocs[owner_cp].tracks.size() &&
                        b < cp_allocs[owner_cp].tracks[t].blocks.size()) {
                        dt.blocks[b] = cp_allocs[owner_cp].tracks[t].blocks[b];
                    }
                }
            }

            const std::uint32_t dst_adp_lane =
                (config.engine.adp_size > 1U)
                    ? static_cast<std::uint32_t>(alloc0->seq_id % config.engine.adp_size)
                    : 0U;
            const std::uint32_t dst_replica_id =
                ridx;

            const RemapCacheKey rkey{cmd.peer.instance_id, cmd.peer.incarnation_epoch,
                                     mf.src_replica_id,    mf.src_adp_lane,
                                     dst_replica_id,       dst_adp_lane,
                                     include_draft};
            auto rit = remap_plan_cache.find(rkey);
            if (rit == remap_plan_cache.end()) {
                model::PdRemapCompileOptions copts{};
                copts.src_replica_id = mf.src_replica_id;
                copts.src_adp_lane   = mf.src_adp_lane;
                copts.dst_replica_id = dst_replica_id;
                copts.dst_adp_lane   = dst_adp_lane;
                copts.include_draft  = include_draft;
                auto plan            = model::compile_pd_remap(src_inst, dst_inst, copts);
                rit                  = remap_plan_cache.emplace(rkey, std::move(plan)).first;
            }

            const std::optional<context::SlotRef> dst_state_slot =
                (alloc0->state_slot.has_value() && alloc0->state_slot->valid())
                    ? alloc0->state_slot
                    : std::nullopt;
            const auto transfers = model::materialize_pd_transfers(rit->second, mf,
                                                                   merged_dst_tracks, dst_state_slot);

            ActivePdPull pull{};
            pull.transfer_id              = next_pd_pull_tid++;
            pull.req_id                   = rid;
            pull.spec                     = std::move(cmd.spec);
            pull.prefill_peer             = cmd.peer;
            pull.remote_lease_id          = cmd.u64_arg;
            pull.replica_idx              = ridx;
            pull.dst_seq                  = alloc0->seq_id;
            pull.cp_seq_ids               = std::move(cp_seqs);
            pull.table_row                = alloc0->table_row;
            pull.matched_blocks           = alloc0->matched_blocks;
            pull.full_keys                = full_keys;
            pull.publish_blocks_per_track = std::move(publish_blocks);
            pull.has_draft_context        = include_draft;
            pull.admit_patch              = std::move(admit_patch);
            pull.cp_admit_patches         = std::move(cp_admit_patches);

            std::vector<model::PdRankTransferJob> jobs;
            jobs.reserve(transfers.size());
            for (const auto& tr : transfers) {
                if (tr.ops.empty()) { continue; }
                model::PdPeerHandle rp{cmd.peer.instance_id, cmd.peer.incarnation_epoch,
                                       tr.src_rank};
                pull.remote_rank_peers.push_back(rp);
                jobs.push_back(model::PdRankTransferJob{tr.dst_rank, rp, tr.dst_tier, tr.ops});
            }

            if (jobs.empty()) {
                finish_pd_pull_success(std::move(pull), now_ns);
                return;
            }

            const std::uint64_t tid = pull.transfer_id;
            if (!backend_ref.submit_pd_transfer(tid, jobs)) {
                release_pd_pull_sequences(pull);
                emit_fail("decode_import_failed: backend rejected submit_pd_transfer");
                return;
            }
            req_to_pd_pull[rid] = tid;
            active_pd_pulls.emplace(tid, std::move(pull));
        } catch (const std::exception& ex) {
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
                    command_events.push_back(std::move(ev));
                }
                break;

            case CmdKind::Cancel: {
                (void)core.cancel(cmd.req_id, now_ns);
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
                        pd.issue_export_lease(core.context_store(idx), cmd.peer, cmd.node_ids,
                                              now_ns, cmd.ttl_ns, idx);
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
                        auto m = st.match_prefix(keys, false);
                        if (m.node_ids.size() > best_m.node_ids.size()) {
                            best_m = std::move(m);
                            best_r = r;
                        }
                    }
                    res.replica_idx = best_r;
                    if (!best_m.node_ids.empty()) {
                        res.lease_id = pd.issue_export_lease(core.context_store(best_r), cmd.peer,
                                                             best_m.node_ids, now_ns, cmd.ttl_ns,
                                                             best_r);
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
                if (auto it = active_export_leases.find(cmd.u64_arg);
                    it != active_export_leases.end()) {
                    it->second.peer = cmd.peer;
                    const std::uint32_t ridx = it->second.replica_idx;
                    for (std::uint32_t c = 0;
                         c < it->second.cp_lease_ids.size() && c < core.cp_size(); ++c) {
                        if (it->second.cp_lease_ids[c] != 0U) {
                            (void)core.context_store(ridx, c)
                                .bind_remote_reader_peer(it->second.cp_lease_ids[c], cmd.peer);
                        }
                    }
                }
                break;
            }

            case CmdKind::ReleaseExportLease: {
                bool released = false;
                if (auto it = active_export_leases.find(cmd.u64_arg);
                    it != active_export_leases.end()) {
                    const std::uint32_t ridx = it->second.replica_idx;
                    for (std::uint32_t c = 0;
                         c < it->second.cp_lease_ids.size() && c < core.cp_size(); ++c) {
                        if (it->second.cp_lease_ids[c] != 0U) {
                            core.context_store(ridx, c)
                                .release_remote_reader(it->second.cp_lease_ids[c], cmd.fence);
                        }
                    }
                    active_export_leases.erase(it);
                    ++export_leases_released;
                    released = true;
                }
                if (!released) {
                    const auto ridx = pd.export_lease_replica(cmd.u64_arg);
                    if (ridx.has_value() && *ridx < core.replica_count()) {
                        if (pd.release_export_lease(core.context_store(*ridx), cmd.u64_arg,
                                                    cmd.fence)) {
                            ++export_leases_released;
                        }
                    }
                }
                break;
            }

            case CmdKind::PeerDisconnected: {
                // 1) Quarantine leases bound to peer AND any explicit active leases reported by Router.
                std::vector<std::uint64_t> matched_primary;
                for (const auto& [lid, entry] : active_export_leases) {
                    bool match = (entry.peer == cmd.peer);
                    if (!match) {
                        for (std::uint64_t elid : cmd.lease_ids) {
                            if (elid == lid) { match = true; break; }
                        }
                    }
                    if (match) {
                        matched_primary.push_back(lid);
                        for (std::uint32_t c = 0;
                             c < entry.cp_lease_ids.size() && c < core.cp_size(); ++c) {
                            if (entry.cp_lease_ids[c] != 0U) {
                                (void)core.context_store(entry.replica_idx, c)
                                    .quarantine_lease(entry.cp_lease_ids[c], cmd.peer);
                            }
                        }
                    }
                }
                for (std::uint32_t i = 0; i < core.replica_count(); ++i) {
                    (void)pd.on_peer_disconnected(core.context_store(i), cmd.peer, i);
                }
                if (!matched_primary.empty()) { ++pd_quarantined_peers_rt; }
                // 2) Tear down inbound data-plane sockets/QPs proving remote reads have halted!
                (void)backend_ref.pd_disconnect_inbound(cmd.peer.instance_id,
                                                        cmd.peer.incarnation_epoch);
                // 3) When real PD data plane is active, inbound teardown has already proved DMA halt ->
                //    reclaim quarantined slots immediately so Zone 3 never leaks on D crash!
                if (backend_ref.pd_instance_layout().has_value()) {
                    for (std::uint64_t lid : matched_primary) {
                        auto it = active_export_leases.find(lid);
                        if (it != active_export_leases.end()) {
                            for (std::uint32_t c = 0;
                                 c < it->second.cp_lease_ids.size() && c < core.cp_size(); ++c) {
                                if (it->second.cp_lease_ids[c] != 0U) {
                                    core.context_store(it->second.replica_idx, c)
                                        .release_remote_reader(it->second.cp_lease_ids[c], {});
                                }
                            }
                            active_export_leases.erase(it);
                            ++export_leases_released;
                        }
                    }
                    for (std::uint32_t i = 0; i < core.replica_count(); ++i) {
                        for (std::uint32_t c = 0; c < core.cp_size(); ++c) {
                            (void)core.context_store(i, c).release_quarantined_peer(cmd.peer, {});
                        }
                    }
                }
                break;
            }

            case CmdKind::StartPdManifestImport:
                start_pd_manifest_import_rt(cmd, now_ns);
                break;

            case CmdKind::PeerQuarantineReclaimed:
                for (std::uint32_t i = 0; i < core.replica_count(); ++i) {
                    (void)pd.on_peer_quarantine_reclaimed(core.context_store(i), cmd.peer,
                                                          cmd.fence, i);
                }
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
                        if (!bg.enqueue(std::move(job))) {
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
            if (!bg.enqueue(std::move(job))) {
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
            if ((ev.job_id & kCoreTransferIdBit) != 0ULL) {
                const std::uint64_t core_tx_id = ev.job_id & ~kCoreTransferIdBit;
                core.on_host_transfer_completed(core_tx_id, ev.ok, ev.elapsed_ns);
                continue;
            }
            if (ev.replica_idx >= core.replica_count()) continue;
            auto& store = core.context_store(ev.replica_idx);
            if (ev.job_kind == BgJobKind::DemoteCopy) {
                if (ev.ok) {
                    store.complete_demote_to_host(ev.migration_id, {}, /*drop_device=*/true);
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
                std::lock_guard lk(cmd_mu);
                cmd_drain_buf.swap(cmd_queue);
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

            // Stage 5 real heterogeneous PD data-plane pull completions (RT-exclusive).
            if (!active_pd_pulls.empty()) {
                for (const auto& res : backend_ref.poll_pd_transfers()) {
                    auto it = active_pd_pulls.find(res.transfer_id);
                    if (it == active_pd_pulls.end()) { continue; }
                    auto pull = std::move(it->second);
                    active_pd_pulls.erase(it);
                    req_to_pd_pull.erase(pull.req_id);
                    if (res.ok) {
                        ++pd_pulls_completed_rt;
                        pd_bytes_imported_rt += res.bytes;
                        pd_pull_duration_ms_rt += res.duration_ms;
                        finish_pd_pull_success(std::move(pull), now_ns);
                    } else {
                        ++pd_pulls_failed_rt;
                        if (!res.remote_retired) {
                            for (const auto& rp : pull.remote_rank_peers) {
                                backend_ref.pd_disconnect_peer(rp, 1000U);
                            }
                        }
                        release_pd_pull_sequences(pull);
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
                for (std::uint32_t i = 0; i < core.replica_count(); ++i) {
                    (void)pd.expire_export_leases(core.context_store(i), now_ns, {}, i);
                }
                for (auto it = active_export_leases.begin(); it != active_export_leases.end();) {
                    if (now_ns >= it->second.expires_ns) {
                        for (std::uint32_t c = 0;
                             c < it->second.cp_lease_ids.size() && c < core.cp_size(); ++c) {
                            if (it->second.cp_lease_ids[c] != 0U) {
                                core.context_store(it->second.replica_idx, c)
                                    .release_remote_reader(it->second.cp_lease_ids[c], {});
                            }
                        }
                        it = active_export_leases.erase(it);
                        ++export_leases_released;
                        ++pd_leases_expired_rt;
                    } else {
                        ++it;
                    }
                }
            }

            if (core.tick(now_ns)) progressed = true;
            if (dispatch_core_host_transfers()) progressed = true;
            auto evs = core.poll_events();
            if (!evs.empty()) {
                for (const auto& ev : evs) {
                    if (ev.exported_prefill.has_value() &&
                        ev.exported_prefill->export_lease_id != 0U) {
                        const auto& ep = *ev.exported_prefill;
                        active_export_leases[ep.export_lease_id] = ExportedLeaseEntry{
                            ep.replica_idx, ep.cp_lease_ids, context::PeerId{0, 0},
                            now_ns + ep.ttl_ms * 1'000'000ULL};
                        ++pd_leases_issued_rt;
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
                    std::unique_lock lk(cmd_mu);
                    cmd_cv.wait_for(lk, config.idle_wait, [this]() {
                        return stop_flag.load(std::memory_order_acquire) || !cmd_queue.empty();
                    });
                }
            }
        }

        // R7: Atomically close ingress & settle all queued promises on shutdown!
        std::vector<Command> leftover;
        {
            std::lock_guard lk(cmd_mu);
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
            release_pd_pull_sequences(pull);
        }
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
        std::lock_guard lk(impl_->cmd_mu);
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
    impl_->cmd_cv.notify_all();
    if (impl_->rt_thread.joinable()) impl_->rt_thread.join();
    impl_->bg.stop();
    impl_->running_flag.store(false, std::memory_order_release);
}

bool EngineRuntime::running() const noexcept {
    return impl_->running_flag.load(std::memory_order_acquire);
}

model::RequestId EngineRuntime::submit(RequestSpec spec) {
    // Compile OutputConstraint off the RT thread directly into spec.grammar_session (zero duplicate compile).
    if (spec.grammar_session == nullptr && spec.constraint.has_value() &&
        impl_->grammar_compiler != nullptr) {
        spec.grammar_session =
            impl_->grammar_compiler->compile(*spec.constraint, spec.reasoning_close,
                                             spec.continuation);
    }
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
    if (spec.grammar_session == nullptr && spec.constraint.has_value() &&
        impl_->grammar_compiler != nullptr) {
        spec.grammar_session =
            impl_->grammar_compiler->compile(*spec.constraint, spec.reasoning_close,
                                             spec.continuation);
    }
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
