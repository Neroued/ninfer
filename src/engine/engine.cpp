#include "ninfer/engine/engine.h"
#include "ninfer/error.h"
#include "flat_map.h"

#include "ninfer/core/log.h"
#include "ninfer/hash.h"

#include <algorithm>
#include <deque>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ninfer::engine {
namespace {

constexpr std::size_t kMaxCompletedHistory = 4096;

std::uint32_t ceil_blocks(std::uint32_t tokens, std::uint32_t block_tokens) noexcept {
    if (block_tokens == 0 || tokens == 0) return 0;
    return (tokens + block_tokens - 1U) / block_tokens;
}

std::uint32_t align_vision_tokens(std::uint32_t tokens, std::uint32_t block_tokens) noexcept {
    if (tokens == 0) return 0;
    const std::uint32_t bt = std::max<std::uint32_t>(1U, block_tokens);
    return ((tokens + bt - 1U) / bt) * bt;
}

Hash128 slice_vision_key(const model::MultimodalSliceRef& sl) noexcept {
    if (sl.cache_key.lo != 0 || sl.cache_key.hi != 0) return sl.cache_key;
    return Hash128{sl.media_handle, static_cast<std::uint64_t>(sl.temporal_index)};
}

bool is_eos_token(TokenId tok, const model::ModelSpec& spec,
                  const model::SamplingConfig& sampling) noexcept {
    if (sampling.ignore_eos) return false;
    if (std::ranges::find(spec.eos_token_ids, tok) != spec.eos_token_ids.end()) return true;
    return std::ranges::find(sampling.stop_token_ids, tok) != sampling.stop_token_ids.end();
}

void recompute_collective_geometry(model::CollectiveEnvelope& env, bool coupled_domain) noexcept {
    std::uint32_t domain_verify_width = 1;
    bool any_decode_mode              = false;
    bool any_prefill_mode             = false;
    bool any_stochastic               = false;
    bool any_full_logits              = false;

    // Pass 1: discover per-replica modes, hybrid flag, and negotiated domain_verify_width FIRST.
    for (auto& cmd : env.replica_commands) {
        if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle ||
            cmd.work.empty()) {
            cmd.verify_width = 1U;
            continue;
        }
        std::uint32_t local_max_k = 0;
        bool has_spec             = false;
        for (const auto& w : cmd.work) {
            if (w.kind == model::SequenceWorkKind::Prefill) {
                any_prefill_mode = true;
            } else {
                any_decode_mode = true;
                if (w.kind == model::SequenceWorkKind::SpecVerify && w.draft_budget > 0) {
                    local_max_k = std::max(local_max_k, w.draft_budget);
                    has_spec    = true;
                }
            }
            if (w.sampling.return_logprobs) any_full_logits = true;
            if (w.sampling.temperature > 0.0f) any_stochastic = true;
        }
        if (has_spec) {
            cmd.mode            = model::StepMode::SpeculativeVerify;
            cmd.verify_width    = local_max_k + 1U;
            domain_verify_width = std::max(domain_verify_width, cmd.verify_width);
        } else {
            if (cmd.mode == model::StepMode::SpeculativeVerify) {
                cmd.mode = model::StepMode::Decode;
            }
            cmd.verify_width = 1U;
        }
    }

    env.is_hybrid_step = any_decode_mode && any_prefill_mode;
    if (coupled_domain && env.is_hybrid_step) {
        // Hybrid coupled steps must run eager and non-speculative (W=1) across all coupled peers
        // so Prefill and Decode replicas follow an identical collective sequence without deadlocking.
        domain_verify_width = 1U;
        for (auto& cmd : env.replica_commands) {
            cmd.use_graph         = false;
            cmd.graph_bucket_rows = 0;
            if (cmd.mode == model::StepMode::SpeculativeVerify) {
                cmd.mode         = model::StepMode::Decode;
                cmd.verify_width = 1U;
                for (auto& w : cmd.work) {
                    if (w.kind == model::SequenceWorkKind::SpecVerify) {
                        w.kind         = model::SequenceWorkKind::Decode;
                        w.draft_budget = 0U;
                    }
                }
            }
        }
    }

    // Pass 2: compute final padded token dimensions using the NEGOTIATED domain_verify_width (F5).
    std::uint32_t domain_max_tokens = 0;
    for (auto& cmd : env.replica_commands) {
        if (coupled_domain) { cmd.verify_width = domain_verify_width; }
        if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle ||
            cmd.work.empty()) {
            continue;
        }
        const std::uint32_t eff_w =
            (cmd.mode == model::StepMode::SpeculativeVerify) ? cmd.verify_width : 1U;
        std::uint32_t local_tokens = 0;
        for (const auto& w : cmd.work) {
            local_tokens += (w.kind == model::SequenceWorkKind::Prefill) ? w.token_count : eff_w;
        }
        const std::uint32_t rows = (cmd.use_graph && cmd.graph_bucket_rows > 0)
                                       ? (cmd.graph_bucket_rows * eff_w)
                                       : local_tokens;
        domain_max_tokens = std::max(domain_max_tokens, rows);
    }

    model::CollectiveGeometry geom;
    geom.domain_max_tokens = domain_max_tokens;
    geom.verify_width      = coupled_domain ? domain_verify_width : 1U;
    geom.mtp_rounds        = geom.verify_width > 1 ? (geom.verify_width - 1U) : 0U;
    geom.mtp_max_tokens    = geom.mtp_rounds;
    geom.vocab_slot_cols   = domain_max_tokens;
    geom.vocab_mode        = any_full_logits
                                 ? model::VocabMode::FullLogits
                                 : (any_stochastic ? model::VocabMode::StochasticTopK
                                                   : model::VocabMode::GreedyTop1);

    for (auto& cmd : env.replica_commands) {
        if (coupled_domain) {
            cmd.verify_width   = domain_verify_width;
            cmd.collective     = geom;
            cmd.is_decode_step = any_decode_mode && !any_prefill_mode;
        } else {
            cmd.collective                = geom;
            cmd.collective.verify_width   = cmd.verify_width;
            cmd.collective.mtp_rounds     = cmd.verify_width > 1 ? (cmd.verify_width - 1U) : 0U;
            cmd.collective.mtp_max_tokens = cmd.collective.mtp_rounds;
        }
    }
}

} // namespace

struct EngineCore::Impl {
    struct RequestRecord {
        model::RequestId id             = 0;
        std::uint32_t replica_id        = 0;
        std::uint32_t local_replica_idx = 0;
        context::SequenceId seq_id      = context::kInvalidId;
        SmallVector<context::SequenceId, 4> cp_seq_ids{};
        std::uint64_t namespace_id      = 0;
        std::uint64_t arrival_ns        = 0;
        // Single flat token buffer: [0..prompt_len) = prompt, [prompt_len..size) = generated.
        // Zero per-step all_tokens() copies; O(1) tail access via tokens.back().
        std::vector<TokenId> tokens;
        std::uint32_t prompt_len = 0;
        std::vector<context::MultimodalTag> mm_tags;
        std::vector<model::MultimodalSliceRef> multimodal_slices;
        FlatMap<std::size_t, Hash128> pinned_vision_slices;
        model::MRopeDelta mrope{};
        std::uint32_t max_output_tokens = 0;
        model::SamplingConfig sampling{};
        std::uint64_t lora_id = 0;
        // kv_computed_tokens tracks strictly how many prefix tokens have finished GPU KV compute.
        // Newly sampled tokens live in tokens[] past kv_computed_tokens until the next forward!
        std::uint32_t kv_computed_tokens   = 0;
        std::uint32_t replay_tokens_pending = 0;
        std::uint32_t published_blocks     = 0;
        std::uint32_t pd_imported_tokens   = 0;
        std::optional<TokenId> pd_first_token{};
        context::TableRow table_row        = context::kInvalidIndex;
        context::PrefixKey last_prefix_key{};
        std::uint32_t in_flight_count      = 0;
        std::uint32_t preemption_count     = 0;
        model::StepId deferred_release_fence = 0;
        bool high_priority_recovery        = false;
        bool cancel_requested              = false;
        bool imported_from_pd              = false;
        bool pending_constraint_dead_end   = false;
        RequestPhase phase                 = RequestPhase::Queued;
        FinishReason finish_reason         = FinishReason::None;
        std::unique_ptr<text::GrammarSession> grammar;
        AdaptiveSpecState spec_state;

        [[nodiscard]] std::uint32_t total_tokens() const noexcept {
            return static_cast<std::uint32_t>(tokens.size());
        }

        [[nodiscard]] std::uint32_t generated_count() const noexcept {
            return tokens.size() >= prompt_len ? static_cast<std::uint32_t>(tokens.size() - prompt_len)
                                               : 0U;
        }
    };

    struct ReplicaState {
        ReplicaState()                                   = default;
        ReplicaState(const ReplicaState&)                = delete;
        ReplicaState& operator=(const ReplicaState&)     = delete;
        ReplicaState(ReplicaState&&) noexcept            = default;
        ReplicaState& operator=(ReplicaState&&) noexcept = default;

        std::uint32_t replica_id = 0;
        // Per-CP-rank ContextStores (index 0 == primary store; size == topology.config.cp_size).
        std::vector<std::unique_ptr<context::ContextStore>> cp_stores;
        context::ContextStore* store = nullptr; // Non-owning shortcut to cp_stores[0]
        context::CompletedEpochs completed_epochs{};
        context::ContextStepPatch pending_patch;
        std::vector<context::ContextStepPatch> cp_pending_patches;
        std::deque<model::RequestId> recovery_queue;
        std::deque<model::RequestId> pending_queue;
        std::vector<model::RequestId> active_ids;
        struct ActiveVisionPin {
            std::uint32_t refcount       = 0;
            std::uint32_t aligned_tokens = 0;
        };
        FlatMap<Hash128, ActiveVisionPin> active_vision_pins;
        std::uint32_t active_vision_tokens = 0;
        std::vector<Hash128> pending_vision_releases;
        bool prefill_frozen = false;
    };

    EngineConfig config;
    model::ExecutionBackend& backend;
    text::GrammarCompiler* grammar_compiler = nullptr;
    StepObserver* observer                  = nullptr;
    TaskPool* grammar_pool                  = nullptr;
    StepScheduler scheduler;
    DomainPlanner domain_planner;
    FlightWindow flight_window;
    StallWatchdog watchdog;

    ServingRole role = ServingRole::Unified;
    std::optional<ServingRole> pending_role;
    bool paused                      = false;
    bool coupled_domain              = false;
    std::uint32_t pp_size            = 1;
    std::uint32_t block_tokens       = 0;
    std::uint32_t effective_max_batch = 64;
    bool has_durable_fixed_state     = false;

    model::RequestId next_request_id  = 1;
    model::StepId next_step_id        = 1;
    model::StepId last_submitted_step = 0;
    std::uint64_t eplb_epoch          = 0;
    std::uint64_t weight_epoch        = 0;
    context::CompletedEpochs completed_epochs{};

    std::vector<ReplicaState> replicas;
    FlatMap<std::uint32_t, std::uint32_t> replica_id_to_local;
    FlatMap<model::RequestId, RequestRecord> requests;

    // Bounded history of recently finished requests so completed RequestRecords are freed promptly.
    std::deque<model::RequestId> completed_order;
    FlatMap<model::RequestId, RequestStatusView> completed_history;
    FlatMap<model::RequestId, const model::SequenceStepOutput*> scratch_out_map;

    std::deque<model::DecisionNeeded> pending_head_decisions;
    std::vector<RequestDeltaEvent> events;
    EngineStats stats{};

    Impl(EngineConfig cfg, model::ExecutionBackend& be, text::GrammarCompiler* gc,
         StepObserver* obs, TaskPool* gp)
        : config(std::move(cfg)), backend(be), grammar_compiler(gc), observer(obs),
          grammar_pool(gp),
          scheduler(config.scheduler),
          flight_window(resolve_pp_size(config),
                        config.scheduler.speculative.enabled &&
                            config.scheduler.speculative.max_draft_tokens > 0 &&
                            config.model_spec.max_draft_tokens > 0,
                        config.enable_decode_overlap),
          watchdog(config.stall_timeout_ns), role(config.initial_role) {
        if (config.topology.domains.empty()) {
            config.topology = model::build_topology(model::ParallelConfig{});
        }
        const auto& dom = config.topology.domain(config.domain_id);
        coupled_domain  = dom.coupled_ep || dom.coupled_vocab || (dom.replica_ids.size() > 1);
        pp_size         = config.topology.config.pp_size;
        block_tokens    = config.model_spec.context_schema.block_tokens;
        has_durable_fixed_state = config.model_spec.context_schema.has_durable_state;
        effective_max_batch     = std::min(config.scheduler.max_batch_size,
                                       config.model_spec.max_batch_size > 0
                                           ? config.model_spec.max_batch_size
                                           : config.scheduler.max_batch_size);

        const std::uint32_t cp_sz = std::max(1U, config.topology.config.resolved_kv_cp());
        replicas.reserve(dom.replica_ids.size());
        for (std::uint32_t i = 0; i < dom.replica_ids.size(); ++i) {
            const std::uint32_t rid = dom.replica_ids[i];
            ReplicaState rs;
            rs.replica_id = rid;
            rs.cp_stores.reserve(cp_sz);
            for (std::uint32_t c = 0; c < cp_sz; ++c) {
                auto ccfg   = config.context_config;
                ccfg.cp_size = cp_sz;
                ccfg.cp_rank = c;
                rs.cp_stores.push_back(std::make_unique<context::ContextStore>(
                    config.model_spec.context_schema, ccfg));
            }
            rs.store                 = rs.cp_stores[0].get();
            rs.cp_pending_patches.resize(cp_sz);
            replica_id_to_local[rid] = i;
            replicas.push_back(std::move(rs));
        }
    }

    static std::uint32_t resolve_pp_size(const EngineConfig& cfg) noexcept {
        return std::max(1U, cfg.topology.config.pp_size);
    }

    [[nodiscard]] std::uint32_t choose_replica(std::optional<std::uint32_t> target) const {
        if (target.has_value()) {
            const auto it = replica_id_to_local.find(*target);
            if (it == replica_id_to_local.end()) {
                throw std::invalid_argument("RequestSpec target_replica_id not in engine domain");
            }
            return it->second;
        }
        std::uint32_t best_idx = 0;
        std::size_t best_load  = replicas[0].active_ids.size() + replicas[0].pending_queue.size() +
                                replicas[0].recovery_queue.size();
        for (std::uint32_t i = 1; i < replicas.size(); ++i) {
            const std::size_t load = replicas[i].active_ids.size() +
                                     replicas[i].pending_queue.size() +
                                     replicas[i].recovery_queue.size();
            if (load < best_load) {
                best_load = load;
                best_idx  = i;
            }
        }
        return best_idx;
    }

    void remove_active_id(ReplicaState& rep, model::RequestId id) noexcept {
        const auto it = std::ranges::find(rep.active_ids, id);
        if (it != rep.active_ids.end()) rep.active_ids.erase(it);
    }

    [[nodiscard]] context::RetirementFence
    current_compute_fence(model::StepId step_id) const noexcept {
        context::RetirementFence f;
        f.compute_epoch = step_id;
        return f;
    }

    [[nodiscard]] model::StepId safe_fence_for_replica(std::uint32_t replica_id) const noexcept {
        return std::max(completed_epochs.compute_epoch,
                        flight_window.highest_in_flight_step(replica_id));
    }

    [[nodiscard]] RequestStatusView make_status_view(const RequestRecord& r) const noexcept {
        RequestStatusView view;
        view.request_id             = r.id;
        view.replica_id             = r.replica_id;
        view.phase                  = r.phase;
        view.finish_reason          = r.finish_reason;
        view.prompt_tokens          = r.prompt_len;
        view.computed_tokens        = r.kv_computed_tokens;
        view.generated_tokens       = r.generated_count();
        view.preemption_count       = r.preemption_count;
        view.high_priority_recovery = r.high_priority_recovery;
        return view;
    }

    void record_completed_status(const RequestRecord& r) {
        const RequestStatusView view = make_status_view(r);
        if (completed_history.emplace(r.id, view).second) {
            completed_order.push_back(r.id);
            while (completed_order.size() > kMaxCompletedHistory) {
                completed_history.erase(completed_order.front());
                completed_order.pop_front();
            }
        } else {
            completed_history[r.id] = view;
        }
    }

    void release_req_vision_slice(ReplicaState& rep, RequestRecord& req, std::size_t slice_idx,
                                  bool emit_release) {
        const auto it = req.pinned_vision_slices.find(slice_idx);
        if (it == req.pinned_vision_slices.end()) return;
        const Hash128 key = it->second;
        req.pinned_vision_slices.erase(it);
        const auto pit = rep.active_vision_pins.find(key);
        if (pit == rep.active_vision_pins.end()) return;
        if (pit->second.refcount > 1U) {
            --pit->second.refcount;
            return;
        }
        rep.active_vision_tokens = rep.active_vision_tokens >= pit->second.aligned_tokens
                                       ? (rep.active_vision_tokens - pit->second.aligned_tokens)
                                       : 0U;
        rep.active_vision_pins.erase(pit);
        if (emit_release) { rep.pending_vision_releases.push_back(key); }
    }

    void release_all_req_vision_pins(ReplicaState& rep, RequestRecord& req, bool emit_release = true) {
        if (req.pinned_vision_slices.empty()) return;
        std::vector<std::size_t> idxs;
        idxs.reserve(req.pinned_vision_slices.size());
        for (const auto& [si, key] : req.pinned_vision_slices) {
            (void)key;
            idxs.push_back(si);
        }
        for (std::size_t si : idxs) { release_req_vision_slice(rep, req, si, emit_release); }
    }

    void release_consumed_req_vision_pins(ReplicaState& rep, RequestRecord& req) {
        if (req.pinned_vision_slices.empty()) return;
        std::vector<std::size_t> done;
        for (const auto& [si, key] : req.pinned_vision_slices) {
            (void)key;
            if (si < req.multimodal_slices.size()) {
                const auto& sl = req.multimodal_slices[si];
                if (sl.token_position + sl.token_count <= req.kv_computed_tokens) {
                    done.push_back(si);
                }
            }
        }
        for (std::size_t si : done) { release_req_vision_slice(rep, req, si, /*emit_release=*/true); }
    }

    void finalize_deferred_sequence_release(ReplicaState& rep, RequestRecord& req) {
        const model::StepId fence_step =
            std::max(req.deferred_release_fence, safe_fence_for_replica(rep.replica_id));
        const auto fence = current_compute_fence(fence_step);
        if (req.seq_id != context::kInvalidId) {
            const context::SequenceId old_seq = req.seq_id;
            rep.store->release_sequence(old_seq, fence);
            req.seq_id = context::kInvalidId;
            backend.on_release_sequence(rep.replica_id, old_seq);
        }
        for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
            if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                rep.cp_stores[c]->release_sequence(req.cp_seq_ids[c - 1], fence);
            }
        }
        req.cp_seq_ids.clear();
    }

    void finish_request_by_id(model::RequestId req_id, FinishReason reason,
                              model::StepId release_fence_step, std::string err = {}) {
        const auto it = requests.find(req_id);
        if (it == requests.end()) return;
        auto& req = it->second;
        auto& rep = replicas[req.local_replica_idx];

        const model::StepId safe_fence =
            std::max(release_fence_step, safe_fence_for_replica(rep.replica_id));
        req.deferred_release_fence = std::max(req.deferred_release_fence, safe_fence);

        release_all_req_vision_pins(rep, req, /*emit_release=*/true);
        remove_active_id(rep, req.id);
        std::erase(rep.pending_queue, req.id);
        std::erase(rep.recovery_queue, req.id);

        if (req.grammar) {
            req.grammar->discard();
            req.grammar.reset();
        }

        req.finish_reason = reason;
        if (reason == FinishReason::Cancelled) {
            req.phase = RequestPhase::Cancelled;
        } else if (reason == FinishReason::Error) {
            req.phase = RequestPhase::Failed;
        } else {
            req.phase = RequestPhase::Completed;
        }

        RequestDeltaEvent ev;
        ev.request_id    = req.id;
        ev.finished      = true;
        ev.finish_reason = reason;
        ev.error         = std::move(err);
        events.push_back(std::move(ev));

        record_completed_status(req);
        // Defer sequence/row/backend release until the last referencing flight drains (F2).
        if (req.in_flight_count == 0) {
            finalize_deferred_sequence_release(rep, req);
            requests.erase(it);
        }
    }

    static void advance_all_cp_epochs(ReplicaState& rep) {
        for (auto& st : rep.cp_stores) {
            (void)st->advance_completed_epochs(rep.completed_epochs);
        }
    }

    std::size_t try_evict_cold(ReplicaState& rep, std::size_t target_bytes,
                               std::span<const context::NodeId> excluded_nodes = {},
                               context::StorageTier tier = context::StorageTier::Device) {
        if (target_bytes == 0) target_bytes = context::kChunkBytes;
        const auto fence = current_compute_fence(rep.completed_epochs.compute_epoch);
        const std::size_t freed = rep.store->evict_to_free(tier, target_bytes, excluded_nodes, fence);
        for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
            (void)rep.cp_stores[c]->evict_to_free(tier, target_bytes, {}, fence);
        }
        advance_all_cp_epochs(rep);
        return freed;
    }

    static void append_step_patch(context::ContextStepPatch& dst,
                                  const context::ContextStepPatch& src) {
        dst.device_page_writes.insert(dst.device_page_writes.end(),
                                      src.device_page_writes.begin(),
                                      src.device_page_writes.end());
        dst.host_page_writes.insert(dst.host_page_writes.end(), src.host_page_writes.begin(),
                                    src.host_page_writes.end());
        dst.state_bindings.insert(dst.state_bindings.end(), src.state_bindings.begin(),
                                  src.state_bindings.end());
        dst.record_ops.insert(dst.record_ops.end(), src.record_ops.begin(), src.record_ops.end());
    }

    bool ensure_tail_blocks(
        ReplicaState& rep, RequestRecord& req, std::uint32_t needed_blocks,
        context::ContextStepPatch* patch_override = nullptr,
        std::vector<context::ContextStepPatch>* cp_patches_override = nullptr) {
        if (block_tokens == 0) return true;
        if (req.seq_id == context::kInvalidId) return false;
        auto* dst_patch = patch_override ? patch_override : &rep.pending_patch;
        auto* dst_cp    = cp_patches_override ? cp_patches_override : &rep.cp_pending_patches;
        const auto& schema     = rep.store->schema();
        const std::uint32_t tc = schema.track_count();
        for (std::uint32_t t = 0; t < tc; ++t) {
            const context::StorageTier native_tier =
                (schema.paged_tracks[t].spec.residency == context::TrackResidency::HostDirect)
                    ? context::StorageTier::Host
                    : context::StorageTier::Device;
            while (rep.store->sequence_total_blocks(req.seq_id, t) < needed_blocks) {
                if (rep.store->allocate_tail_block(req.seq_id, t, dst_patch).has_value()) {
                    for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
                        if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                            (void)rep.cp_stores[c]->allocate_tail_block(
                                req.cp_seq_ids[c - 1], t, &(*dst_cp)[c]);
                        }
                    }
                    continue;
                }
                (void)try_evict_cold(rep, context::kChunkBytes * 2, {}, native_tier);
                if (rep.store->allocate_tail_block(req.seq_id, t, dst_patch).has_value()) {
                    for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
                        if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                            (void)rep.cp_stores[c]->allocate_tail_block(
                                req.cp_seq_ids[c - 1], t, &(*dst_cp)[c]);
                        }
                    }
                    continue;
                }
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] static bool patch_has_gpu_ops(const context::ContextStepPatch& p) noexcept {
        return !p.record_ops.empty() || !p.device_page_writes.empty() ||
               !p.host_page_writes.empty();
    }

    [[nodiscard]] static bool patch_has_relocation_ops(const context::ContextStepPatch& p) noexcept {
        for (const auto& op : p.record_ops) {
            if (op.kind == context::RecordOp::Kind::RelocatePage ||
                op.kind == context::RecordOp::Kind::CopyState ||
                op.kind == context::RecordOp::Kind::PromoteH2D) {
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] static bool
    envelope_has_maintenance_ops(const model::CollectiveEnvelope& env) noexcept {
        for (const auto& c : env.replica_commands) {
            if (patch_has_gpu_ops(c.context_patch)) return true;
            for (const auto& cp : c.cp_context_patches) {
                if (patch_has_gpu_ops(cp)) return true;
            }
        }
        return false;
    }

    std::optional<model::RequestId>
    try_preempt_victim(ReplicaState& rep, model::RequestId protected_id,
                       const FlatSet<model::RequestId>* protected_batch = nullptr,
                       model::StepId min_fence_step = 0) {
        RequestRecord* victim = nullptr;
        for (model::RequestId id : rep.active_ids) {
            if (id == protected_id) continue;
            if (protected_batch != nullptr && protected_batch->contains(id)) continue;
            auto& cand = requests.at(id);
            if (cand.in_flight_count > 0) continue;
            if (!victim) {
                victim = &cand;
                continue;
            }
            const bool cand_prefill   = cand.kv_computed_tokens < cand.prompt_len;
            const bool victim_prefill = victim->kv_computed_tokens < victim->prompt_len;
            if (cand_prefill != victim_prefill) {
                if (cand_prefill) victim = &cand;
            } else if (cand.arrival_ns > victim->arrival_ns ||
                       (cand.arrival_ns == victim->arrival_ns && cand.id > victim->id)) {
                victim = &cand;
            }
        }
        if (!victim) return std::nullopt;

        const auto [discard_step, discarded_n] = flight_window.mark_optimistic_discard_for_domain();
        stats.optimistic_rollbacks += discarded_n;
        const model::StepId fence_step =
            std::max({discard_step, safe_fence_for_replica(rep.replica_id), min_fence_step});

        const model::RequestId victim_id = victim->id;
        ++stats.preemptions;
        if (observer) observer->on_preempt(victim_id, rep.replica_id);

        // DecodeOnly cannot recompute prompt KV from scratch -> fail cleanly instead of hanging.
        if (role == ServingRole::DecodeOnly) {
            finish_request_by_id(victim_id, FinishReason::Error, fence_step,
                                 "DecodeOnly KV cache capacity exhausted during preemption");
            advance_all_cp_epochs(rep);
            return victim_id;
        }

        remove_active_id(rep, victim_id);
        const auto rel_fence = current_compute_fence(fence_step);
        release_all_req_vision_pins(rep, *victim, /*emit_release=*/true);
        if (victim->seq_id != context::kInvalidId) {
            const context::SequenceId old_seq = victim->seq_id;
            rep.store->release_sequence(old_seq, rel_fence);
            victim->seq_id = context::kInvalidId;
            backend.on_release_sequence(rep.replica_id, old_seq);
        }
        for (std::size_t c = 1; c < rep.cp_stores.size() && c <= victim->cp_seq_ids.size(); ++c) {
            if (victim->cp_seq_ids[c - 1] != context::kInvalidId) {
                rep.cp_stores[c]->release_sequence(victim->cp_seq_ids[c - 1], rel_fence);
            }
        }
        victim->cp_seq_ids.clear();
        advance_all_cp_epochs(rep);

        // Clear imported_from_pd so recovery properly recomputes prompt+generated prefix KV!
        victim->imported_from_pd       = false;
        victim->kv_computed_tokens     = 0;
        victim->published_blocks       = 0;
        victim->replay_tokens_pending  = 0;
        victim->table_row              = context::kInvalidIndex;
        victim->last_prefix_key        = context::PrefixKey{};
        victim->phase                  = RequestPhase::PreemptedRecovery;
        victim->high_priority_recovery = true;
        ++victim->preemption_count;

        rep.recovery_queue.push_front(victim_id);
        rep.prefill_frozen = true;
        return victim_id;
    }

    void publish_completed_blocks(ReplicaState& rep, RequestRecord& req) {
        if (block_tokens == 0 || req.seq_id == context::kInvalidId) return;

        const auto fence = current_compute_fence(safe_fence_for_replica(rep.replica_id));

        if (config.enable_prefix_cache) {
            const std::uint32_t full_blocks = req.kv_computed_tokens / block_tokens;
            if (full_blocks > req.published_blocks) {
                const std::uint64_t ns = context::derive_prefix_namespace(
                    req.namespace_id, weight_epoch, req.lora_id);
                const Hash128 abi = rep.store->schema().kv_abi_fingerprint;
                const std::size_t limit =
                    std::min<std::size_t>(req.kv_computed_tokens, req.tokens.size());

                while (req.published_blocks < full_blocks) {
                    const std::uint32_t b = req.published_blocks;
                    const std::size_t off = static_cast<std::size_t>(b) * block_tokens;
                    if (off + block_tokens > limit) break;

                    const std::span<const TokenId> blk_span(req.tokens.data() + off, block_tokens);
                    req.last_prefix_key = context::compute_next_prefix_key(
                        req.last_prefix_key, b, blk_span, req.mm_tags, ns, abi);

                    const auto pub = rep.store->publish_full_block(
                        req.seq_id, b, req.last_prefix_key, fence, &rep.pending_patch);
                    const bool exact_state_frontier =
                        ((b + 1U) * block_tokens == req.kv_computed_tokens) &&
                        (req.in_flight_count == 0);
                    const bool interval_hit = config.checkpoint_interval_blocks > 0 &&
                                              ((b + 1U) % config.checkpoint_interval_blocks == 0);
                    const bool do_ckpt = has_durable_fixed_state && exact_state_frontier &&
                                         (interval_hit || pub.wants_checkpoint);
                    if (do_ckpt) {
                        (void)rep.store->publish_state_checkpoint(req.seq_id, pub.node_id, fence);
                    }
                    for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
                        if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                            const auto cpub = rep.cp_stores[c]->publish_full_block(
                                req.cp_seq_ids[c - 1], b, req.last_prefix_key, fence,
                                &rep.cp_pending_patches[c]);
                            if (do_ckpt) {
                                (void)rep.cp_stores[c]->publish_state_checkpoint(
                                    req.cp_seq_ids[c - 1], cpub.node_id, fence);
                            }
                        }
                    }
                    ++req.published_blocks;
                }
            }
        }

        // E10: Always release expired sliding-window prefix blocks regardless of prefix cache flag!
        if (rep.store->schema().has_windowed_tracks) {
            for (const auto& tl : rep.store->schema().paged_tracks) {
                if (tl.spec.sliding_window_blocks > 0) {
                    (void)rep.store->release_prefix_window(req.seq_id, tl.track_id,
                                                           req.kv_computed_tokens, fence);
                    for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
                        if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                            (void)rep.cp_stores[c]->release_prefix_window(
                                req.cp_seq_ids[c - 1], tl.track_id, req.kv_computed_tokens, fence);
                        }
                    }
                }
            }
        }
    }

    bool admit_one_from_queue(ReplicaState& rep, std::deque<model::RequestId>& q) {
        while (!q.empty()) {
            const model::RequestId id = q.front();
            auto req_it               = requests.find(id);
            if (req_it == requests.end()) {
                q.pop_front();
                continue;
            }
            auto& req = req_it->second;
            if (req.cancel_requested) {
                q.pop_front();
                finish_request_by_id(id, FinishReason::Cancelled,
                                     safe_fence_for_replica(rep.replica_id));
                continue;
            }
            if (rep.active_ids.size() >= effective_max_batch) return false;

            const std::uint64_t ns =
                context::derive_prefix_namespace(req.namespace_id, weight_epoch, req.lora_id);
            std::vector<context::PrefixKey> keys;
            auto compute_match = [&]() -> context::PrefixMatch {
                if (!config.enable_prefix_cache || block_tokens == 0 || req.tokens.empty()) {
                    return {};
                }
                const std::span<const TokenId> prompt_span(req.tokens.data(), req.prompt_len);
                keys = rep.store->compute_prefix_keys(ns, prompt_span, req.mm_tags);
                if (keys.empty()) return {};
                std::span<const context::PrefixKey> query = keys;
                if (!req.imported_from_pd &&
                    static_cast<std::size_t>(keys.size()) * block_tokens >= req.prompt_len) {
                    query = query.subspan(0, query.size() - 1);
                }
                return query.empty() ? context::PrefixMatch{}
                                     : rep.store->match_prefix(query, /*allow_host_hit=*/true);
            };

            context::PrefixMatch match = compute_match();
            // E9: Respect L3 admission row & state-slot availability before attaching.
            context::AdmissionDemand demand;
            demand.need_state_slot = rep.store->schema().has_state_image() &&
                                     !match.checkpoint_node.has_value();
            if (!rep.store->can_admit(demand)) {
                (void)try_evict_cold(rep, context::kChunkBytes * 2, match.node_ids);
                if (!rep.store->can_admit(demand)) return false;
            }

            // Stage sequence-local admission ops transactionally so failed admissions NEVER leak
            // zombie ClearState or PageTableWrite ops into rep.pending_patch!
            context::ContextStepPatch admit_patch;
            std::vector<context::ContextStepPatch> cp_admit_patches(rep.cp_stores.size());

            const context::SequenceId seq_id = rep.store->create_sequence();
            auto attach = rep.store->attach_prefix(seq_id, match, &admit_patch);
            if (!attach.has_value()) {
                admit_patch.clear();
                (void)try_evict_cold(rep, context::kChunkBytes * 2, match.node_ids);
                attach = rep.store->attach_prefix(seq_id, match, &admit_patch);
                if (!attach.has_value() && !match.node_ids.empty()) {
                    admit_patch.clear();
                    (void)try_evict_cold(rep, context::kChunkBytes * 2);
                    match  = compute_match();
                    attach = rep.store->attach_prefix(seq_id, match, &admit_patch);
                }
            }
            if (!attach.has_value()) {
                rep.store->release_sequence(
                    seq_id, current_compute_fence(rep.completed_epochs.compute_epoch));
                return false;
            }

            // Shared Radix-node promotions commit their PromoteH2D copies to rep.pending_patch
            // immediately (since the shared node now owns the Device block), while sequence-local
            // PageTableWrites stay in admit_patch until admission succeeds.
            bool promote_ok = true;
            for (context::NodeId nid : attach->blocks_needing_promote) {
                auto plan =
                    rep.store->begin_promote_to_device(nid, context::MigrationTarget::PagedBlock);
                if (plan.has_value()) {
                    for (const auto& cp : plan->copies) {
                        rep.pending_patch.record_ops.push_back(context::RecordOp{
                            context::RecordOp::Kind::PromoteH2D,
                            cp.src_tier,
                            cp.dst_tier,
                            cp.track_id,
                            cp.src_offset,
                            cp.dst_offset,
                            cp.bytes,
                        });
                    }
                    rep.store->complete_promote_to_device(plan->id, {}, &admit_patch);
                } else {
                    promote_ok = false;
                    break;
                }
            }
            if (!promote_ok) {
                rep.store->release_sequence(
                    seq_id, current_compute_fence(rep.completed_epochs.compute_epoch));
                return false;
            }

            q.pop_front();
            req.seq_id                = seq_id;
            req.cp_seq_ids.clear();
            for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
                const auto cseq = rep.cp_stores[c]->create_sequence();
                const auto ckeys =
                    (config.enable_prefix_cache && block_tokens > 0 && !req.tokens.empty())
                        ? rep.cp_stores[c]->compute_prefix_keys(
                              ns, std::span<const TokenId>(req.tokens.data(), req.prompt_len),
                              req.mm_tags)
                        : std::vector<context::PrefixKey>{};
                context::PrefixMatch cm{};
                if (!ckeys.empty()) {
                    const std::size_t qn =
                        std::min<std::size_t>(ckeys.size(), match.matched_blocks);
                    if (qn > 0) {
                        cm = rep.cp_stores[c]->match_prefix(
                            std::span<const context::PrefixKey>(ckeys.data(), qn), false);
                    }
                }
                (void)rep.cp_stores[c]->attach_prefix(cseq, cm, &cp_admit_patches[c]);
                req.cp_seq_ids.push_back(cseq);
            }
            req.table_row             = attach->table_row;
            req.published_blocks      = match.matched_blocks;
            req.replay_tokens_pending = match.exact_replay_tokens;
            req.last_prefix_key =
                (match.matched_blocks > 0 && match.matched_blocks <= keys.size())
                    ? keys[match.matched_blocks - 1]
                    : context::PrefixKey{};
            if (req.imported_from_pd) {
                // D01/R1: Trust ONLY verified imported coverage (published Radix match or explicit
                // transferred token count), never blindly skipping prefill on cold zero-copy imports!
                const std::uint32_t matched_toks = match.matched_blocks * block_tokens;
                req.kv_computed_tokens =
                    std::min<std::uint32_t>(req.prompt_len,
                                            std::max(matched_toks, req.pd_imported_tokens));
                if (req.pd_first_token.has_value() && req.tokens.size() == req.prompt_len) {
                    req.tokens.push_back(*req.pd_first_token);
                    if (req.grammar) {
                        req.grammar->accept(*req.pd_first_token);
                        req.grammar->confirm();
                    }
                }
                req.phase = (req.kv_computed_tokens < req.prompt_len ||
                             req.replay_tokens_pending > 0)
                                ? RequestPhase::Prefilling
                                : RequestPhase::Decoding;
            } else {
                req.kv_computed_tokens = match.matched_blocks * block_tokens;
                stats.reused_prompt_tokens += req.kv_computed_tokens;
                req.phase = (req.kv_computed_tokens < req.total_tokens() ||
                             req.replay_tokens_pending > 0)
                                ? RequestPhase::Prefilling
                                : RequestPhase::Decoding;
            }

            const std::uint32_t init_needed = ceil_blocks(
                std::min<std::uint32_t>(
                    req.total_tokens(),
                    req.kv_computed_tokens + config.scheduler.max_prefill_tokens_per_step),
                block_tokens);
            if (!ensure_tail_blocks(rep, req, init_needed, &admit_patch, &cp_admit_patches)) {
                const auto rel_fence = current_compute_fence(rep.completed_epochs.compute_epoch);
                rep.store->release_sequence(seq_id, rel_fence);
                for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req.cp_seq_ids.size(); ++c) {
                    if (req.cp_seq_ids[c - 1] != context::kInvalidId) {
                        rep.cp_stores[c]->release_sequence(req.cp_seq_ids[c - 1], rel_fence);
                    }
                }
                req.cp_seq_ids.clear();
                req.seq_id             = context::kInvalidId;
                req.kv_computed_tokens = 0;
                req.published_blocks   = 0;
                req.table_row          = context::kInvalidIndex;
                // If zero active requests and nothing in flight, this single request exceeds capacity!
                if (rep.active_ids.empty() && flight_window.empty()) {
                    finish_request_by_id(id, FinishReason::Error,
                                         safe_fence_for_replica(rep.replica_id),
                                         "Request exceeds available KV cache capacity");
                    continue;
                }
                q.push_front(id);
                return false;
            }

            append_step_patch(rep.pending_patch, admit_patch);
            for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
                append_step_patch(rep.cp_pending_patches[c], cp_admit_patches[c]);
            }
            rep.active_ids.push_back(id);
            return true;
        }
        return false;
    }

    void admit_requests() {
        if (paused || pending_role.has_value()) return;
        for (auto& rep : replicas) {
            if (rep.prefill_frozen && rep.recovery_queue.empty()) {
                const auto cap            = rep.store->capacity();
                const std::size_t min_buf = std::max<std::size_t>(
                    config.model_spec.context_schema.device_paged_bytes_per_block * 2,
                    std::size_t{1});
                if (rep.active_ids.empty() || cap.device.avail_bytes >= min_buf) {
                    rep.prefill_frozen = false;
                }
            }

            while (admit_one_from_queue(rep, rep.recovery_queue)) {}

            if (rep.prefill_frozen) continue;

            if (role == ServingRole::DecodeOnly) {
                // E11: Scan past incompatible non-imported prompts so PD imports never strand!
                while (rep.active_ids.size() < effective_max_batch) {
                    std::size_t found_idx = rep.pending_queue.size();
                    for (std::size_t i = 0; i < rep.pending_queue.size(); ++i) {
                        const auto it = requests.find(rep.pending_queue[i]);
                        if (it == requests.end() || it->second.cancel_requested ||
                            it->second.imported_from_pd) {
                            found_idx = i;
                            break;
                        }
                    }
                    if (found_idx == rep.pending_queue.size()) break;
                    if (found_idx > 0) {
                        const model::RequestId rid = rep.pending_queue[found_idx];
                        rep.pending_queue.erase(rep.pending_queue.begin() +
                                                static_cast<std::ptrdiff_t>(found_idx));
                        rep.pending_queue.push_front(rid);
                    }
                    if (!admit_one_from_queue(rep, rep.pending_queue)) break;
                }
                continue;
            }
            while (admit_one_from_queue(rep, rep.pending_queue)) {}
        }
    }

    void dispatch_decision_batch(const model::DecisionNeeded& needed) {
        model::DecisionBatch batch;
        batch.step_id     = needed.step_id;
        batch.flight_slot = needed.flight_slot;
        batch.replica_id  = needed.replica_id;
        batch.stage       = needed.stage;
        batch.inputs.resize(needed.requests.size());

        std::vector<text::GrammarBatchItem> batch_items;
        std::vector<std::size_t> item_indices;
        std::vector<model::RequestId> item_req_ids;
        batch_items.reserve(needed.requests.size());
        item_indices.reserve(needed.requests.size());
        item_req_ids.reserve(needed.requests.size());

        for (std::size_t i = 0; i < needed.requests.size(); ++i) {
            const auto& dreq = needed.requests[i];
            auto& in         = batch.inputs[i];
            in.request_id      = dreq.request_id;
            in.seq_id          = dreq.seq_id;
            in.approved_drafts = dreq.proposed_drafts;

            const auto rit = requests.find(dreq.request_id);
            if (rit != requests.end() && rit->second.grammar) {
                auto& gs              = *rit->second.grammar;
                const std::size_t pos = in.approved_drafts.size() + 1;
                in.grammar_mask.assign(pos * gs.mask_words(), 0U);
                text::GrammarBatchItem gi;
                gi.session = &gs;
                gi.drafts  = in.approved_drafts;
                gi.words   = in.grammar_mask;
                batch_items.push_back(gi);
                item_indices.push_back(i);
                item_req_ids.push_back(dreq.request_id);
            }
        }

        if (!batch_items.empty()) {
            const auto results = text::fill_grammar_masks_batch(batch_items, grammar_pool);
            for (std::size_t k = 0; k < results.size(); ++k) {
                auto& in             = batch.inputs[item_indices[k]];
                const bool base_dead = (results[k].dead_mask & 1U) != 0U;
                if (base_dead) {
                    in.dead_end    = true;
                    in.mask_active = false;
                    in.approved_drafts.clear();
                    in.grammar_mask.clear();
                    if (const auto rit = requests.find(item_req_ids[k]); rit != requests.end()) {
                        rit->second.pending_constraint_dead_end = true;
                    }
                    continue;
                }
                in.dead_end = false;
                // G-01: Clamp approved drafts to longest valid/reachable prefix so GPU never sees
                // an all-zero or unreachable tail column (prevents asm("trap") & trims H2D bytes).
                const std::uint32_t eff_k = std::min<std::uint32_t>(
                    results[k].valid_drafts, static_cast<std::uint32_t>(in.approved_drafts.size()));
                in.approved_drafts.resize(eff_k);
                const std::uint32_t active_bits =
                    (eff_k + 1U >= 32U) ? ~0U : ((1U << (eff_k + 1U)) - 1U);
                in.mask_active = (results[k].active_mask & active_bits) != 0U;
                if (!in.mask_active) {
                    in.grammar_mask.clear();
                } else {
                    const std::size_t mw = batch_items[k].session->mask_words();
                    in.grammar_mask.resize(static_cast<std::size_t>(eff_k + 1U) * mw);
                }
            }
        }
        flight_window.complete_pending_decision(batch.step_id);
        backend.submit_decisions(batch);
    }

    bool flush_pending_head_decisions() {
        bool flushed = false;
        std::deque<model::DecisionNeeded> remaining;
        while (!pending_head_decisions.empty()) {
            auto needed = std::move(pending_head_decisions.front());
            pending_head_decisions.pop_front();
            const auto* fl = flight_window.find(needed.step_id);
            if (!fl) { continue; }
            if (fl->discard_on_complete) {
                model::DecisionBatch abort_batch;
                abort_batch.step_id       = needed.step_id;
                abort_batch.flight_slot   = needed.flight_slot;
                abort_batch.replica_id    = needed.replica_id;
                abort_batch.stage         = needed.stage;
                abort_batch.abort_discard = true;
                flight_window.complete_pending_decision(abort_batch.step_id);
                backend.submit_decisions(abort_batch);
                flushed = true;
                continue;
            }
            if (fl->optimistic) {
                remaining.push_back(std::move(needed));
                continue;
            }
            dispatch_decision_batch(needed);
            flushed = true;
        }
        pending_head_decisions = std::move(remaining);
        return flushed;
    }

    bool poll_and_process_outcomes(std::uint64_t now_ns) {
        bool progressed = flush_pending_head_decisions();

        // 1a. Pump two-phase async CPU decisions (speculative draft masks & split head sampling).
        for (auto& needed : backend.poll_decisions(now_ns)) {
            progressed = true;
            if (needed.stage == model::DecisionStage::HeadSampling) {
                const auto* fl = flight_window.find(needed.step_id);
                if (!fl) { continue; }
                if (fl->discard_on_complete) {
                    model::DecisionBatch abort_batch;
                    abort_batch.step_id       = needed.step_id;
                    abort_batch.flight_slot   = needed.flight_slot;
                    abort_batch.replica_id    = needed.replica_id;
                    abort_batch.stage         = needed.stage;
                    abort_batch.abort_discard = true;
                    flight_window.complete_pending_decision(abort_batch.step_id);
                    backend.submit_decisions(abort_batch);
                    continue;
                }
                if (fl->optimistic) {
                    // Hold until step k commits & promotes this flight (grammar must advance on tok_k first).
                    pending_head_decisions.push_back(std::move(needed));
                    continue;
                }
            }
            dispatch_decision_batch(needed);
        }

        // 1b. Poll completed replica outcomes from ExecutionBackend.
        auto outcomes = backend.poll_outcomes(now_ns);
        if (outcomes.empty()) return progressed;

        for (auto& outcome : outcomes) {
            if (observer) observer->on_step_completed(outcome);

            if (outcome.device_retired) {
                const auto lit = replica_id_to_local.find(outcome.replica_id);
                if (lit != replica_id_to_local.end()) {
                    auto& rce = replicas[lit->second].completed_epochs;
                    rce.compute_epoch =
                        std::max(rce.compute_epoch, outcome.completed_epochs.compute_epoch);
                    rce.pipeline_epoch =
                        std::max(rce.pipeline_epoch, outcome.completed_epochs.pipeline_epoch);
                    rce.transfer_epoch =
                        std::max(rce.transfer_epoch, outcome.completed_epochs.transfer_epoch);
                }
                completed_epochs.compute_epoch =
                    std::max(completed_epochs.compute_epoch, outcome.completed_epochs.compute_epoch);
                completed_epochs.pipeline_epoch = std::max(
                    completed_epochs.pipeline_epoch, outcome.completed_epochs.pipeline_epoch);
                completed_epochs.transfer_epoch = std::max(
                    completed_epochs.transfer_epoch, outcome.completed_epochs.transfer_epoch);
            }

            auto finished_flight = flight_window.record_outcome(std::move(outcome));
            if (!finished_flight.has_value()) continue;

            ++stats.steps_completed;

            for (auto& rep : replicas) {
                advance_all_cp_epochs(rep);
            }

            if (finished_flight->discard_on_complete) {
                handle_discarded_flight(*finished_flight);
                continue;
            }

            handle_committed_flight(*finished_flight);
        }
        return true;
    }

    void handle_discarded_flight(const InFlightStep& flight) {
        for (const auto& cmd : flight.envelope.replica_commands) {
            const auto local_it = replica_id_to_local.find(cmd.replica_id);
            if (local_it == replica_id_to_local.end()) continue;
            auto& rep = replicas[local_it->second];

            std::vector<model::RequestId> deferred_erase;
            std::vector<model::RequestId> deferred_cancels;
            const auto disc_fence = current_compute_fence(safe_fence_for_replica(rep.replica_id));
            for (const auto& w : cmd.work) {
                auto req_it = requests.find(w.request_id);
                if (req_it == requests.end()) continue;
                auto& req = req_it->second;
                if (req.in_flight_count > 0) --req.in_flight_count;
                req.pending_constraint_dead_end = false;

                if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
                    req.phase == RequestPhase::Failed) {
                    if (req.in_flight_count == 0) {
                        finalize_deferred_sequence_release(rep, req);
                        deferred_erase.push_back(req.id);
                    }
                    continue;
                }

                if (req.seq_id != context::kInvalidId) {
                    // E5: Roll back tentative StateImage CoW slot instead of keeping mutated state!
                    (void)rep.store->rollback_step(req.seq_id, disc_fence, flight.step_id);
                    const std::uint32_t keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    (void)rep.store->truncate_sequence(req.seq_id, keep_blocks, disc_fence);
                }

                // F3: Finalize cancel requests that arrived during the discard-only interval!
                if (req.cancel_requested && req.in_flight_count == 0) {
                    deferred_cancels.push_back(req.id);
                }
            }
            for (model::RequestId id : deferred_erase) requests.erase(id);
            for (model::RequestId id : deferred_cancels) {
                finish_request_by_id(id, FinishReason::Cancelled,
                                     safe_fence_for_replica(rep.replica_id));
            }
            advance_all_cp_epochs(rep);
        }
    }

    void handle_committed_flight(const InFlightStep& flight) {
        struct PendingFinish {
            model::RequestId id = 0;
            FinishReason reason = FinishReason::None;
            std::string error;
        };

        // Pass 1: Process ALL replica outcomes across the domain BEFORE deciding whether
        // to promote or discard an optimistic step k+1 (prevents multi-DP premature promote UAF!).
        bool domain_batch_invalidated = false;
        std::vector<PendingFinish> pending_finishes;

        for (const auto& out : flight.collected_outcomes) {
            const auto local_it = replica_id_to_local.find(out.replica_id);
            if (local_it == replica_id_to_local.end()) continue;
            auto& rep = replicas[local_it->second];

            const model::StepCommand* cmd_ptr = nullptr;
            for (const auto& c : flight.envelope.replica_commands) {
                if (c.replica_id == out.replica_id) {
                    cmd_ptr = &c;
                    break;
                }
            }
            if (!cmd_ptr) continue;

            scratch_out_map.clear();
            scratch_out_map.reserve(out.outputs.size());
            for (const auto& so : out.outputs) scratch_out_map[so.request_id] = &so;
            auto& out_map = scratch_out_map;

            if (!out.ok()) domain_batch_invalidated = true;

            for (const auto& w : cmd_ptr->work) {
                auto req_it = requests.find(w.request_id);
                if (req_it == requests.end()) continue;
                auto& req = req_it->second;
                if (req.in_flight_count > 0) --req.in_flight_count;
                if (req.seq_id != context::kInvalidId) {
                    rep.store->commit_step(
                        req.seq_id,
                        current_compute_fence(out.completed_epochs.compute_epoch), flight.step_id);
                }

                if (!out.ok()) {
                    pending_finishes.push_back({req.id, FinishReason::Error, out.error});
                    continue;
                }

                if (req.cancel_requested) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Cancelled, {}});
                    continue;
                }

                const auto so_it = out_map.find(w.request_id);

                // Branch strictly on per-sequence SequenceWorkKind (supports MixedPacked!).
                if (w.kind == model::SequenceWorkKind::Prefill) {
                    stats.computed_prefill_tokens += w.token_count;
                    if (req.replay_tokens_pending > 0) {
                        // E6: ExactBoundedReplay suffix step reconstructs state against bound KV.
                        req.replay_tokens_pending =
                            w.token_count >= req.replay_tokens_pending
                                ? 0U
                                : (req.replay_tokens_pending - w.token_count);
                        if (req.replay_tokens_pending == 0 &&
                            req.kv_computed_tokens >= req.prompt_len) {
                            req.phase = RequestPhase::Decoding;
                        }
                        continue;
                    }
                    const std::uint32_t target_prefill_end =
                        std::min<std::uint32_t>(req.total_tokens(), w.token_offset + w.token_count);
                    req.kv_computed_tokens =
                        std::max(req.kv_computed_tokens, target_prefill_end);
                    release_consumed_req_vision_pins(rep, req);
                    publish_completed_blocks(rep, req);

                    if (req.kv_computed_tokens >= req.total_tokens()) {
                        req.high_priority_recovery = false;
                        if (role == ServingRole::PrefillOnly) {
                            bool hit_eos = false;
                            if (so_it != out_map.end() &&
                                !so_it->second->generated_tokens.empty()) {
                                const TokenId first_tok = so_it->second->generated_tokens.front();
                                if (first_tok < 0) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back(
                                        {req.id, FinishReason::Error, "EmptySamplingSupport"});
                                    continue;
                                }
                                hit_eos = so_it->second->hit_eos ||
                                          is_eos_token(first_tok, config.model_spec, req.sampling);
                                if (req.grammar) {
                                    req.grammar->accept(first_tok);
                                    req.grammar->confirm();
                                }
                                if (!hit_eos) {
                                    req.tokens.push_back(first_tok);
                                    RequestDeltaEvent ev;
                                    ev.request_id = req.id;
                                    ev.new_tokens.push_back(first_tok);
                                    if (!so_it->second->token_logprobs.empty()) {
                                        ev.token_logprobs.push_back(so_it->second->token_logprobs.front());
                                    }
                                    events.push_back(std::move(ev));
                                }
                            }
                            domain_batch_invalidated = true;
                            pending_finishes.push_back(
                                {req.id, hit_eos ? FinishReason::Eos : FinishReason::PrefillExported,
                                 {}});
                        } else {
                            req.phase = RequestPhase::Decoding;
                            if (so_it != out_map.end() &&
                                !so_it->second->generated_tokens.empty()) {
                                const TokenId tok = so_it->second->generated_tokens.front();
                                if (tok < 0) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back(
                                        {req.id, FinishReason::Error, "EmptySamplingSupport"});
                                    continue;
                                }
                                const bool hit_eos =
                                    so_it->second->hit_eos ||
                                    is_eos_token(tok, config.model_spec, req.sampling);
                                if (req.grammar) {
                                    req.grammar->accept(tok);
                                    req.grammar->confirm();
                                }
                                if (!hit_eos) {
                                    req.tokens.push_back(tok);
                                    // Do NOT increment kv_computed_tokens: tok's KV is computed in Decode!
                                }
                                RequestDeltaEvent ev;
                                ev.request_id = req.id;
                                if (!hit_eos) {
                                    ev.new_tokens.push_back(tok);
                                    if (!so_it->second->token_logprobs.empty()) {
                                        ev.token_logprobs.push_back(so_it->second->token_logprobs.front());
                                    }
                                }
                                if (!ev.new_tokens.empty()) events.push_back(std::move(ev));

                                const bool grammar_done =
                                    req.grammar && req.grammar->observation().terminated;
                                const bool hit_ctx =
                                    config.model_spec.max_context_tokens > 0 &&
                                    req.total_tokens() >= config.model_spec.max_context_tokens;
                                if (hit_eos || grammar_done) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back({req.id, FinishReason::Eos, {}});
                                } else if (req.generated_count() >= req.max_output_tokens ||
                                           hit_ctx) {
                                    domain_batch_invalidated = true;
                                    pending_finishes.push_back({req.id, FinishReason::Length, {}});
                                }
                            }
                        }
                    }
                    continue;
                }

                // Decode or SpecVerify completion.
                if (req.pending_constraint_dead_end) {
                    req.pending_constraint_dead_end = false;
                    domain_batch_invalidated        = true;
                    pending_finishes.push_back({req.id, FinishReason::Error, "ConstraintDeadEnd"});
                    continue;
                }
                if (so_it == out_map.end()) continue;
                const auto& so = *so_it->second;
                if (so.generated_tokens.empty()) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Error, "EmptySamplingSupport"});
                    continue;
                }

                stats.decode_rounds += 1;
                const bool had_uncomputed_tail = (req.total_tokens() > req.kv_computed_tokens);
                if (w.kind == model::SequenceWorkKind::SpecVerify) {
                    stats.speculative_drafts_proposed += so.proposed_drafts;
                    stats.speculative_drafts_accepted += so.accepted_drafts;
                    req.spec_state.observe(so.proposed_drafts, so.accepted_drafts,
                                           config.scheduler.speculative);
                }

                // Tokens whose KV was ACTUALLY written on GPU by this forward pass:
                // - If an uncomputed tail token was fed in, its KV is now computed (+1).
                // - For SpecVerify, all accepted draft tokens ALSO had their KV computed in target pass!
                const std::uint32_t newly_kv_computed =
                    (had_uncomputed_tail ? 1U : 0U) +
                    (w.kind == model::SequenceWorkKind::SpecVerify ? so.accepted_drafts : 0U);
                req.kv_computed_tokens =
                    std::min<std::uint32_t>(req.kv_computed_tokens + newly_kv_computed,
                                            req.total_tokens() + so.accepted_drafts);

                SmallVector<TokenId, 8> committed_tokens;
                std::vector<model::TokenLogprob> committed_logprobs;
                if (!so.token_logprobs.empty()) {
                    committed_logprobs.reserve(so.token_logprobs.size());
                }
                bool hit_eos = so.hit_eos;
                bool hit_len = false;

                bool hit_empty_support = false;
                for (std::size_t ti = 0; ti < so.generated_tokens.size(); ++ti) {
                    const TokenId tok = so.generated_tokens[ti];
                    if (tok < 0) {
                        hit_empty_support = true;
                        break;
                    }
                    const bool tok_is_eos = is_eos_token(tok, config.model_spec, req.sampling);
                    if (req.grammar) {
                        req.grammar->accept(tok);
                        req.grammar->confirm();
                    }
                    if (tok_is_eos) {
                        hit_eos = true;
                        break;
                    }
                    req.tokens.push_back(tok);
                    committed_tokens.push_back(tok);
                    if (ti < so.token_logprobs.size()) {
                        committed_logprobs.push_back(so.token_logprobs[ti]);
                    }

                    if (req.grammar && req.grammar->observation().terminated) {
                        hit_eos = true;
                        break;
                    }
                    const bool hit_ctx =
                        config.model_spec.max_context_tokens > 0 &&
                        req.total_tokens() >= config.model_spec.max_context_tokens;
                    if (req.generated_count() >= req.max_output_tokens || hit_ctx) {
                        hit_len = true;
                        break;
                    }
                }

                // Publish ONLY blocks strictly covered by kv_computed_tokens (zero off-by-one!).
                publish_completed_blocks(rep, req);

                if (w.kind == model::SequenceWorkKind::SpecVerify &&
                    req.seq_id != context::kInvalidId && block_tokens > 0) {
                    const std::uint32_t keep_blocks = ceil_blocks(req.total_tokens(), block_tokens);
                    (void)rep.store->truncate_sequence(
                        req.seq_id, keep_blocks,
                        current_compute_fence(safe_fence_for_replica(rep.replica_id)));
                }

                stats.committed_decode_tokens += committed_tokens.size();
                if (!committed_tokens.empty()) {
                    RequestDeltaEvent ev;
                    ev.request_id     = req.id;
                    ev.new_tokens     = std::move(committed_tokens);
                    ev.token_logprobs = std::move(committed_logprobs);
                    events.push_back(std::move(ev));
                }

                if (hit_empty_support) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back(
                        {req.id, FinishReason::Error, "EmptySamplingSupport"});
                } else if (hit_eos) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Eos, {}});
                } else if (hit_len) {
                    domain_batch_invalidated = true;
                    pending_finishes.push_back({req.id, FinishReason::Length, {}});
                }
            }
        }

        // Pass 2: Domain-wide decision for any optimistic step k+1 in flight.
        model::StepId domain_discard_step = 0;
        if (domain_batch_invalidated) {
            const auto [dstep, count] = flight_window.mark_optimistic_discard_for_domain();
            stats.optimistic_rollbacks += count;
            domain_discard_step = dstep;
        } else {
            flight_window.promote_oldest_optimistic_domain();
        }
        // Immediately drain any held SplitHead DecisionNeeded(k+1) in the same tick!
        (void)flush_pending_head_decisions();

        // Pass 3: Execute finishes using max(completed_epoch, domain_discard_step, highest_in_flight).
        for (auto& pf : pending_finishes) {
            finish_request_by_id(pf.id, pf.reason,
                                 std::max(completed_epochs.compute_epoch, domain_discard_step),
                                 std::move(pf.error));
        }

        for (auto& rep : replicas) {
            advance_all_cp_epochs(rep);
        }
    }

    void maybe_complete_role_switch() {
        if (!pending_role.has_value()) return;
        if (!flight_window.empty()) return;
        for (const auto& rep : replicas) {
            if (!rep.active_ids.empty()) return;
        }
        const ServingRole old_role = role;
        role                       = *pending_role;
        pending_role.reset();
        if (observer) observer->on_role_switched(old_role, role);
    }

    bool prepare_and_launch_envelope(model::CollectiveEnvelope env, bool is_overlap_second,
                                     std::uint64_t now_ns) {
        std::vector<model::RequestId> dead_end_ids;
        std::vector<model::RequestId> oom_fail_ids;

        // Collect all grammar mask jobs across the entire domain to run in ONE batched call!
        struct GrammarJobRef {
            std::size_t cmd_idx  = 0;
            std::size_t work_idx = 0;
            model::RequestId req_id = 0;
        };

        // E2: Protect requests already allocated & kept for this envelope; if a later candidate
        // in cmd.work must be preempted under VRAM pressure, immediately prune it from cmd.work!
        FlatSet<model::RequestId> kept_ids;

        for (std::size_t ci = 0; ci < env.replica_commands.size(); ++ci) {
            auto& cmd = env.replica_commands[ci];
            if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle) {
                continue;
            }
            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];

            for (std::size_t wi = 0; wi < cmd.work.size();) {
                const model::RequestId rid = cmd.work[wi].request_id;
                auto req_it                = requests.find(rid);
                if (req_it == requests.end() || req_it->second.seq_id == context::kInvalidId) {
                    cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                    continue;
                }
                auto& req = req_it->second;
                auto& w   = cmd.work[wi];
                w.sampling = req.sampling;
                // E1: Advance RNG sampling_position on optimistic overlap step k+1!
                w.sampling.sampling_position =
                    req.generated_count() + (is_overlap_second ? 1U : 0U);
                w.lora_id = req.lora_id;

                // E10: Reserve strictly through this step's write frontier (not full 1M prompt)!
                std::uint32_t horizon_tokens = w.token_offset + w.token_count;
                if (w.kind == model::SequenceWorkKind::SpecVerify) {
                    horizon_tokens = w.token_offset + w.draft_budget + 1U;
                } else if (w.kind == model::SequenceWorkKind::Decode) {
                    horizon_tokens = w.token_offset + 1U;
                }

                const std::uint32_t needed_blocks = ceil_blocks(horizon_tokens, block_tokens);
                bool alloc_ok                     = ensure_tail_blocks(rep, req, needed_blocks);
                const model::StepId pending_reloc_fence =
                    patch_has_relocation_ops(rep.pending_patch) ? env.step_id : 0;
                while (!alloc_ok) {
                    auto victim = try_preempt_victim(rep, rid, &kept_ids, pending_reloc_fence);
                    if (!victim.has_value()) break;
                    // Prune preempted victim from the remainder of cmd.work (strictly > wi).
                    for (std::size_t j = wi + 1; j < cmd.work.size();) {
                        if (cmd.work[j].request_id == *victim) {
                            cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(j));
                        } else {
                            ++j;
                        }
                    }
                    // Re-fetch req reference (requests map may have erased victim in DecodeOnly).
                    alloc_ok = ensure_tail_blocks(rep, requests.at(rid), needed_blocks);
                }

                auto& req_cur = requests.at(rid);
                auto& w_cur   = cmd.work[wi];
                if (!alloc_ok) {
                    if (rep.active_ids.size() <= 1 && flight_window.empty()) {
                        oom_fail_ids.push_back(rid);
                    }
                    cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                    continue;
                }

                kept_ids.insert(rid);

                // Populate input_tokens strictly based on SequenceWorkKind (zero all_tokens() copy!).
                if (w_cur.kind == model::SequenceWorkKind::Prefill) {
                    const std::uint32_t begin =
                        std::min<std::uint32_t>(w_cur.token_offset, req_cur.total_tokens());
                    std::uint32_t end =
                        std::min<std::uint32_t>(begin + w_cur.token_count, req_cur.total_tokens());

                    // Model-agnostic Stage-0 vision windowing & backpressure (when vision_window_tokens > 0).
                    const std::uint32_t win_cap = config.model_spec.vision_window_tokens;
                    if (win_cap > 0U && !req_cur.multimodal_slices.empty()) {
                        std::vector<std::size_t> newly_pinned;
                        bool backpressured = false;
                        for (std::size_t si = 0; si < req_cur.multimodal_slices.size(); ++si) {
                            const auto& sl             = req_cur.multimodal_slices[si];
                            const std::uint32_t sl_end = sl.token_position + sl.token_count;
                            if (sl_end <= begin) continue;
                            if (sl.token_position >= end) break;
                            if (req_cur.pinned_vision_slices.contains(si)) continue;

                            const Hash128 key = slice_vision_key(sl);
                            const std::uint32_t aligned = align_vision_tokens(
                                sl.token_count, config.model_spec.vision_block_tokens);
                            auto pit = rep.active_vision_pins.find(key);
                            if (pit != rep.active_vision_pins.end()) {
                                ++pit->second.refcount;
                                req_cur.pinned_vision_slices.emplace(si, key);
                                newly_pinned.push_back(si);
                            } else if (rep.active_vision_tokens + aligned <= win_cap) {
                                rep.active_vision_pins.emplace(
                                    key, ReplicaState::ActiveVisionPin{1U, aligned});
                                rep.active_vision_tokens += aligned;
                                req_cur.pinned_vision_slices.emplace(si, key);
                                newly_pinned.push_back(si);
                            } else if (sl.token_position > begin) {
                                // Window truncation: run [begin, sl.token_position) now and stream next unit later.
                                end              = sl.token_position;
                                w_cur.token_count = end - begin;
                                w_cur.sample     = false;
                                break;
                            } else {
                                // First unit at `begin` does not fit yet: rollback and defer this request.
                                for (std::size_t r_si : newly_pinned) {
                                    release_req_vision_slice(rep, req_cur, r_si, /*emit_release=*/false);
                                }
                                backpressured = true;
                                break;
                            }
                        }
                        if (backpressured) {
                            if (rep.active_ids.size() <= 1 && flight_window.empty() &&
                                rep.active_vision_tokens == 0U) {
                                oom_fail_ids.push_back(rid);
                            }
                            cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                            continue;
                        }
                    }

                    w_cur.input_tokens.assign(req_cur.tokens.begin() + begin,
                                              req_cur.tokens.begin() + end);
                    w_cur.multimodal_slices.clear();
                    for (const auto& sl : req_cur.multimodal_slices) {
                        const std::uint32_t sl_end = sl.token_position + sl.token_count;
                        if (sl_end > begin && sl.token_position < end) {
                            w_cur.multimodal_slices.push_back(sl);
                        }
                    }
                    w_cur.use_gpu_prev_token = false;
                } else if (is_overlap_second) {
                    // Overlap Depth=1 step k+1 consumes step k's GPU-resident sampled token!
                    w_cur.input_tokens.clear();
                    w_cur.use_gpu_prev_token = true;
                } else {
                    w_cur.use_gpu_prev_token = false;
                    if (!req_cur.tokens.empty()) w_cur.input_tokens = {req_cur.tokens.back()};
                }
                w_cur.mrope = req_cur.mrope;

                ++wi;
            }

            if (cmd.work.empty()) { cmd.mode = model::StepMode::ZeroSource; }
        }

        // Bind microbatch_id 1-to-1 to active flight_slot so PP P+2 slots never alias across ticks.
        for (auto& cmd : env.replica_commands) {
            cmd.microbatch_id = cmd.flight_slot;
        }

        // Batch-fill XGrammar bitmasks for non-split Decode AND Prefill final chunks (when sample == true).
        // Optimistic Overlap k+1 Decode sets split_head_decision=true (masks computed in HeadSampling
        // after step k commits); SpecVerify masks are computed asynchronously via DraftProposal.
        std::vector<GrammarJobRef> gjobs;
        std::vector<text::GrammarBatchItem> gitems;
        for (std::size_t ci = 0; ci < env.replica_commands.size(); ++ci) {
            auto& cmd = env.replica_commands[ci];
            if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle) {
                cmd.split_head_decision = false;
                continue;
            }
            bool any_decode_grammar = false;
            bool all_decode_work    = (cmd.mode == model::StepMode::Decode && !cmd.work.empty());
            for (const auto& w : cmd.work) {
                if (w.kind != model::SequenceWorkKind::Decode) { all_decode_work = false; }
                const auto& req = requests.at(w.request_id);
                if (req.grammar != nullptr) { any_decode_grammar = true; }
            }
            cmd.split_head_decision =
                (is_overlap_second && all_decode_work && any_decode_grammar &&
                 config.enable_decode_overlap);

            for (std::size_t wi = 0; wi < cmd.work.size(); ++wi) {
                auto& w   = cmd.work[wi];
                auto& req = requests.at(w.request_id);
                if (cmd.split_head_decision || w.kind == model::SequenceWorkKind::SpecVerify) {
                    w.has_grammar_mask = (req.grammar != nullptr);
                    w.grammar_mask.clear();
                    continue;
                }
                const bool needs_sync_mask =
                    (req.grammar != nullptr) &&
                    (w.kind == model::SequenceWorkKind::Decode ||
                     (w.kind == model::SequenceWorkKind::Prefill && w.sample));
                w.has_grammar_mask = false;
                w.grammar_mask.clear();
                if (needs_sync_mask) {
                    w.grammar_mask.assign(req.grammar->mask_words(), 0U);
                    text::GrammarBatchItem item;
                    item.session = req.grammar.get();
                    item.drafts  = {};
                    item.words   = w.grammar_mask;
                    gitems.push_back(item);
                    gjobs.push_back({ci, wi, req.id});
                }
            }
        }

        if (!gitems.empty()) {
            const auto results = text::fill_grammar_masks_batch(gitems, grammar_pool);
            for (std::size_t k = 0; k < results.size(); ++k) {
                auto& w = env.replica_commands[gjobs[k].cmd_idx].work[gjobs[k].work_idx];
                if (results[k].dead_mask != 0) {
                    dead_end_ids.push_back(gjobs[k].req_id);
                    w.grammar_mask.clear();
                    w.has_grammar_mask = false;
                } else if (results[k].active_mask != 0) {
                    w.has_grammar_mask = true;
                } else {
                    // Unconstrained free-text/reasoning phase: skip uploading all-ones mask!
                    w.grammar_mask.clear();
                    w.has_grammar_mask = false;
                }
            }
        }

        // Remove any dead-end requests from commands and fail them cleanly with ConstraintDeadEnd.
        if (!dead_end_ids.empty()) {
            for (auto& cmd : env.replica_commands) {
                std::erase_if(cmd.work, [&](const model::SequenceStepWork& w) {
                    return std::ranges::find(dead_end_ids, w.request_id) != dead_end_ids.end();
                });
                if (cmd.work.empty() && cmd.mode != model::StepMode::Idle) {
                    cmd.mode = model::StepMode::ZeroSource;
                }
            }
            for (model::RequestId id : dead_end_ids) {
                const auto it = requests.find(id);
                if (it != requests.end()) {
                    const std::uint32_t rid = it->second.replica_id;
                    finish_request_by_id(id, FinishReason::Error, safe_fence_for_replica(rid),
                                         "ConstraintDeadEnd");
                }
            }
        }

        for (model::RequestId id : oom_fail_ids) {
            const auto it = requests.find(id);
            if (it != requests.end()) {
                const std::uint32_t rid = it->second.replica_id;
                finish_request_by_id(id, FinishReason::Error, safe_fence_for_replica(rid),
                                     "Request exceeds available KV cache capacity");
            }
        }

        // Realign CollectiveGeometry & verify_width across ALL coupled replicas AFTER pruning!
        recompute_collective_geometry(env, coupled_domain);

        const bool any_real_work =
            std::ranges::any_of(env.replica_commands, [](const model::StepCommand& c) {
                return c.mode != model::StepMode::ZeroSource && c.mode != model::StepMode::Idle &&
                       !c.work.empty();
            });
        const bool any_pending_reloc =
            !is_overlap_second &&
            std::ranges::any_of(replicas, [](const ReplicaState& r) {
                if (patch_has_relocation_ops(r.pending_patch)) return true;
                for (std::size_t c = 1; c < r.cp_pending_patches.size(); ++c) {
                    if (patch_has_relocation_ops(r.cp_pending_patches[c])) return true;
                }
                return false;
            });
        if (!any_real_work && !any_pending_reloc) return false;

        // Commit launch bookkeeping: increment in_flight_count and swap double slot if optimistic.
        bool any_prep_pruned  = false;
        bool launch_as_maint  = false;
        const auto step_fence = current_compute_fence(env.step_id);
        const bool spec_state_cow = is_overlap_second && has_durable_fixed_state;
        FlatSet<model::RequestId> prep_kept_ids;
        std::vector<model::RequestId> prep_oom_fail_ids;

        for (auto& cmd : env.replica_commands) {
            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];
            if (!rep.pending_vision_releases.empty()) {
                cmd.released_vision_keys = std::move(rep.pending_vision_releases);
                rep.pending_vision_releases.clear();
            }
            if (!rep.pending_patch.empty()) {
                cmd.context_patch = std::move(rep.pending_patch);
                rep.pending_patch.clear();
            }
            if (rep.cp_stores.size() > 1) {
                cmd.cp_context_patches.resize(rep.cp_stores.size());
                for (std::size_t c = 1; c < rep.cp_stores.size(); ++c) {
                    if (!rep.cp_pending_patches[c].empty()) {
                        cmd.cp_context_patches[c] = std::move(rep.cp_pending_patches[c]);
                        rep.cp_pending_patches[c].clear();
                    }
                }
            }
            if (cmd.mode == model::StepMode::ZeroSource) {
                if (rep.cp_stores.size() > 1 && !cmd.cp_context_patches.empty()) {
                    cmd.cp_context_patches[0] = cmd.context_patch;
                }
                ++stats.zero_source_commands;
                continue;
            }

            const auto& store_schema = rep.store->schema();
            const std::uint32_t tc   = store_schema.track_count();
            for (std::size_t wi = 0; wi < cmd.work.size();) {
                const model::RequestId rid = cmd.work[wi].request_id;
                auto req_it                = requests.find(rid);
                if (req_it == requests.end()) {
                    cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                    any_prep_pruned = true;
                    continue;
                }

                if (req_it->second.seq_id != context::kInvalidId) {
                    // For speculative Overlap=1 steps, avoid triggering costly waterline relocation
                    // when StatePool has no free chunk: gracefully defer to the non-speculative step.
                    if (is_overlap_second && spec_state_cow && store_schema.has_state_image()) {
                        const auto cap = rep.store->capacity().device;
                        if (cap.state.free_slots == 0 &&
                            cap.waterline_gap_bytes < store_schema.state_image->slab_bytes) {
                            cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                            any_prep_pruned = true;
                            continue;
                        }
                    }

                    // Prefer zero-copy cold LRU eviction before triggering waterline D2D relocation.
                    if (store_schema.has_state_image()) {
                        const auto cap = rep.store->capacity().device;
                        if (cap.state.free_slots == 0 &&
                            cap.waterline_gap_bytes < store_schema.state_image->slab_bytes &&
                            cap.evictable_bytes > 0) {
                            const std::size_t evict_target = std::max(
                                store_schema.state_image->slab_bytes * 2, context::kChunkBytes * 2);
                            (void)try_evict_cold(rep, evict_target);
                        }
                    }

                    SmallVector<std::uint32_t, 4> target_blocks(tc, 0);
                    for (std::uint32_t t = 0; t < tc; ++t) {
                        target_blocks[t] =
                            rep.store->sequence_total_blocks(req_it->second.seq_id, t);
                    }
                    const std::size_t sb_idx     = cmd.context_patch.state_bindings.size();
                    const std::size_t ops_before = cmd.context_patch.record_ops.size();
                    bool ok = rep.store->prepare_step(
                        req_it->second.seq_id,
                        std::span<const std::uint32_t>(target_blocks.data(), target_blocks.size()),
                        /*checkpoint_this_step=*/false, cmd.context_patch, step_fence, env.step_id,
                        spec_state_cow);
                    if (!ok) {
                        (void)try_evict_cold(rep, context::kChunkBytes * 4);
                        ok = rep.store->prepare_step(
                            req_it->second.seq_id,
                            std::span<const std::uint32_t>(target_blocks.data(),
                                                           target_blocks.size()),
                            /*checkpoint_this_step=*/false, cmd.context_patch, step_fence,
                            env.step_id, spec_state_cow);
                    }

                    // If prepare_step still failed (e.g. StateImage CoW exhausted Arena chunks)
                    // and no pending RelocatePage is actively compacting the waterline for this
                    // step, preempt a non-in-flight victim so the replica never livelocks!
                    const bool has_reloc_pending =
                        (cmd.context_patch.record_ops.size() > ops_before) ||
                        patch_has_relocation_ops(cmd.context_patch);
                    if (!ok && !is_overlap_second && !has_reloc_pending) {
                        while (!ok) {
                            auto victim = try_preempt_victim(rep, rid, &prep_kept_ids);
                            if (!victim.has_value()) break;
                            any_prep_pruned = true;
                            for (std::size_t j = wi + 1; j < cmd.work.size();) {
                                if (cmd.work[j].request_id == *victim) {
                                    cmd.work.erase(cmd.work.begin() +
                                                   static_cast<std::ptrdiff_t>(j));
                                } else {
                                    ++j;
                                }
                            }
                            auto& req_cur = requests.at(rid);
                            for (std::uint32_t t = 0; t < tc; ++t) {
                                target_blocks[t] =
                                    rep.store->sequence_total_blocks(req_cur.seq_id, t);
                            }
                            const std::size_t ops_pre_retry = cmd.context_patch.record_ops.size();
                            ok = rep.store->prepare_step(
                                req_cur.seq_id,
                                std::span<const std::uint32_t>(target_blocks.data(),
                                                               target_blocks.size()),
                                /*checkpoint_this_step=*/false, cmd.context_patch, step_fence,
                                env.step_id, spec_state_cow);
                            if (!ok && cmd.context_patch.record_ops.size() > ops_pre_retry) {
                                // Freeing the victim unlocked waterline RelocatePage compaction;
                                // execute that relocation step before preempting any more victims.
                                break;
                            }
                        }
                    }

                    if (!ok) {
                        if (!is_overlap_second && rep.active_ids.size() <= 1 &&
                            flight_window.empty() && !patch_has_gpu_ops(cmd.context_patch) &&
                            rep.store->capacity().device.retiring_bytes == 0) {
                            prep_oom_fail_ids.push_back(rid);
                        }
                        // E3: Never launch work whose state binding failed!
                        cmd.work.erase(cmd.work.begin() + static_cast<std::ptrdiff_t>(wi));
                        any_prep_pruned = true;
                        continue;
                    }

                    auto& req_ok = requests.at(rid);
                    auto& w_ok   = cmd.work[wi];
                    for (std::size_t c = 1; c < rep.cp_stores.size() && c <= req_ok.cp_seq_ids.size(); ++c) {
                        if (req_ok.cp_seq_ids[c - 1] != context::kInvalidId &&
                            c < cmd.cp_context_patches.size()) {
                            (void)rep.cp_stores[c]->prepare_step(
                                req_ok.cp_seq_ids[c - 1],
                                std::span<const std::uint32_t>(target_blocks.data(),
                                                               target_blocks.size()),
                                /*checkpoint_this_step=*/false, cmd.cp_context_patches[c],
                                step_fence, env.step_id, spec_state_cow);
                        }
                    }
                    w_ok.table_row = rep.store->table_row(req_ok.seq_id);
                    if (cmd.context_patch.state_bindings.size() > sb_idx) {
                        const auto& sb        = cmd.context_patch.state_bindings.back();
                        w_ok.src_state_offset = sb.src_byte_offset;
                        w_ok.dst_state_offset = sb.dst_byte_offset;
                        w_ok.zero_init_state  = sb.zero_init_src;
                    }
                    prep_kept_ids.insert(rid);
                    ++req_ok.in_flight_count;
                    ++wi;
                } else {
                    prep_kept_ids.insert(rid);
                    ++req_it->second.in_flight_count;
                    ++wi;
                }
            }
            if (rep.cp_stores.size() > 1 && !cmd.cp_context_patches.empty()) {
                cmd.cp_context_patches[0] = cmd.context_patch;
            }
            if (cmd.work.empty()) {
                cmd.mode = model::StepMode::ZeroSource;
                ++stats.zero_source_commands;
            }
        }

        for (model::RequestId id : prep_oom_fail_ids) {
            const auto it = requests.find(id);
            if (it != requests.end()) {
                const std::uint32_t rid = it->second.replica_id;
                finish_request_by_id(id, FinishReason::Error, safe_fence_for_replica(rid),
                                     "Request exceeds available KV/State cache capacity");
            }
        }

        if (any_prep_pruned || !any_real_work) {
            recompute_collective_geometry(env, coupled_domain);
            const bool still_work =
                std::ranges::any_of(env.replica_commands, [](const model::StepCommand& c) {
                    return c.mode != model::StepMode::ZeroSource &&
                           c.mode != model::StepMode::Idle && !c.work.empty();
                });
            if (!still_work) {
                if (!is_overlap_second && envelope_has_maintenance_ops(env)) {
                    // Submit as a ZeroSource maintenance envelope so RelocatePage D2D copies
                    // execute on GPU and advance compute_epoch to reclaim retracted slabs!
                    launch_as_maint = true;
                } else {
                    // Save any committed relocation maintenance ops back to pending_patch!
                    for (auto& cmd : env.replica_commands) {
                        if (!cmd.context_patch.empty()) {
                            auto& rep = replicas[replica_id_to_local.at(cmd.replica_id)];
                            auto& dst = rep.pending_patch;
                            dst.device_page_writes.insert(
                                dst.device_page_writes.end(),
                                cmd.context_patch.device_page_writes.begin(),
                                cmd.context_patch.device_page_writes.end());
                            dst.host_page_writes.insert(dst.host_page_writes.end(),
                                                        cmd.context_patch.host_page_writes.begin(),
                                                        cmd.context_patch.host_page_writes.end());
                            dst.record_ops.insert(dst.record_ops.end(),
                                                  cmd.context_patch.record_ops.begin(),
                                                  cmd.context_patch.record_ops.end());
                        }
                    }
                    return false;
                }
            }
        }

        if (env.is_hybrid_step) ++stats.hybrid_domain_steps;
        ++next_step_id;
        last_submitted_step = env.step_id;
        ++stats.steps_submitted;

        const SpeculativeStage spec_stage =
            (flight_window.mode() == FlightMode::SpeculativeFourStage)
                ? SpeculativeStage::TargetVerify
                : SpeculativeStage::Idle;

        const std::uint32_t pending_dec_cnt =
            launch_as_maint ? 0U : count_envelope_pending_decisions(env);
        if (observer) observer->on_step_submitted(env);
        backend.submit_envelope(env);
        flight_window.register_submit(std::move(env), now_ns,
                                      launch_as_maint ? false : is_overlap_second,
                                      launch_as_maint ? SpeculativeStage::Idle : spec_stage,
                                      pending_dec_cnt);
        return true;
    }

    [[nodiscard]] std::uint32_t count_envelope_pending_decisions(
        const model::CollectiveEnvelope& env) const noexcept {
        std::uint32_t count = 0U;
        for (const auto& cmd : env.replica_commands) {
            if (cmd.mode == model::StepMode::ZeroSource || cmd.mode == model::StepMode::Idle ||
                cmd.work.empty()) {
                continue;
            }
            if (cmd.split_head_decision) {
                ++count;
                continue;
            }
            if (cmd.mode == model::StepMode::SpeculativeVerify) {
                for (const auto& w : cmd.work) {
                    const auto it = requests.find(w.request_id);
                    if (w.has_grammar_mask || (it != requests.end() && it->second.grammar != nullptr)) {
                        ++count;
                        break;
                    }
                }
            }
        }
        return count;
    }

    [[nodiscard]] bool envelope_will_pause_for_decision(
        const model::CollectiveEnvelope& env) const noexcept {
        return count_envelope_pending_decisions(env) > 0U;
    }

    bool try_submit_next_step(std::uint64_t now_ns) {
        if (paused || !flight_window.has_free_slot()) return false;
        // P0-3: Never overlap a new flight while an in-flight step holds shared GPU scratch/meta
        // awaiting on_decision_batch (prevents PP>1 micro-batch clobbering under 4-stage grammar).
        if (flight_window.has_pending_decision()) return false;

        const bool is_overlap_second = (flight_window.mode() == FlightMode::OverlapDepth1) &&
                                       (flight_window.in_flight_count() == 1);

        if (is_overlap_second) {
            const auto& first = flight_window.active_flights().front();
            if (first.discard_on_complete) return false;
            for (const auto& cmd : first.envelope.replica_commands) {
                if (cmd.mode != model::StepMode::Decode &&
                    cmd.mode != model::StepMode::ZeroSource) {
                    return false;
                }
                for (const auto& w : cmd.work) {
                    if (w.kind != model::SequenceWorkKind::Decode) return false;
                    // P-02 rollback safety: skip optimistic k+1 when token-count penalties are active
                    // so discarding k+1 cannot double-count surviving rows' token_counts_dev.
                    if (w.sampling.presence_penalty != 0.0f ||
                        w.sampling.frequency_penalty != 0.0f) {
                        return false;
                    }
                }
            }
        }

        std::vector<ReplicaOffer> offers;
        offers.reserve(replicas.size());

        const std::uint32_t free_slots = flight_window.free_slots();
        for (auto& rep : replicas) {
            std::vector<SchedulableSeq> candidates;
            candidates.reserve(rep.active_ids.size());

            for (model::RequestId id : rep.active_ids) {
                const auto& req = requests.at(id);
                if (req.cancel_requested) continue;
                const bool needs_prefill = (req.phase == RequestPhase::Prefilling) &&
                                           (req.kv_computed_tokens < req.total_tokens());
                if (is_overlap_second) {
                    if (req.in_flight_count != 1 || needs_prefill) continue;
                } else {
                    if (req.in_flight_count > 0) continue;
                }

                SchedulableSeq s;
                s.request_id    = req.id;
                s.seq_id        = req.seq_id;
                s.arrival_ns    = req.arrival_ns;
                s.replay_tokens = req.replay_tokens_pending;
                if (needs_prefill || req.replay_tokens_pending > 0) {
                    s.is_decode_ready = false;
                    s.computed_tokens = req.kv_computed_tokens;
                    s.total_tokens    = req.total_tokens();
                } else {
                    // E1: computed_tokens is the TRUE 0-based KV write offset for the next token!
                    s.is_decode_ready = true;
                    s.computed_tokens = req.kv_computed_tokens + (is_overlap_second ? 1U : 0U);
                    s.total_tokens    = req.total_tokens();
                }
                s.max_output_tokens      = req.max_output_tokens;
                s.generated_tokens       = req.generated_count();
                s.table_row              = req.table_row;
                s.has_grammar            = (req.grammar != nullptr);
                s.draft_budget           = (s.has_grammar && !config.model_spec.speculative_grammar_decisions)
                                               ? 0U
                                               : req.spec_state.current_budget;
                s.high_priority_recovery = req.high_priority_recovery;
                candidates.push_back(s);
            }

            offers.push_back(scheduler.build_offer(rep.replica_id, free_slots, role,
                                                   is_overlap_second, config.enable_decode_overlap,
                                                   candidates, config.model_spec, now_ns));
        }

        const model::StepId base_step_id = next_step_id;
        const std::uint32_t first_slot   = flight_window.allocate_slot();
        auto env_opt =
            domain_planner.plan_step(base_step_id, first_slot, offers, config.model_spec,
                                     config.scheduler, eplb_epoch, weight_epoch, coupled_domain);
        if (!env_opt.has_value()) {
            if (!is_overlap_second && flight_window.empty()) {
                const bool need_maint_flush =
                    std::ranges::any_of(replicas, [](const ReplicaState& r) {
                        if (patch_has_relocation_ops(r.pending_patch)) return true;
                        for (std::size_t c = 1; c < r.cp_pending_patches.size(); ++c) {
                            if (patch_has_relocation_ops(r.cp_pending_patches[c])) return true;
                        }
                        return false;
                    });
                if (need_maint_flush) {
                    model::CollectiveEnvelope maint_env;
                    maint_env.step_id      = base_step_id;
                    maint_env.flight_slot  = first_slot;
                    maint_env.replica_commands.reserve(replicas.size());
                    for (const auto& r : replicas) {
                        model::StepCommand cmd;
                        cmd.step_id      = base_step_id;
                        cmd.flight_slot  = first_slot;
                        cmd.replica_id   = r.replica_id;
                        cmd.mode         = model::StepMode::ZeroSource;
                        cmd.eplb_epoch   = eplb_epoch;
                        cmd.weight_epoch = weight_epoch;
                        maint_env.replica_commands.push_back(std::move(cmd));
                    }
                    return prepare_and_launch_envelope(std::move(maint_env), false, now_ns);
                }
            }
            return false;
        }

        // PipelineMicroBatch (pp_size > 1): partition work across up to free_slots() micro-batches
        // and submit ALL slices cleanly with incrementing step_id / flight_slot / microbatch_id!
        // When a step requires an async decision pause (e.g. SpecVerify + grammar), serialize to 1
        // slice so concurrent micro-batches cannot alias shared device meta/scratch buffers.
        if (flight_window.mode() == FlightMode::PipelineMicroBatch &&
            !envelope_will_pause_for_decision(*env_opt)) {
            std::uint32_t max_slices = 1;
            for (const auto& cmd : env_opt->replica_commands) {
                if (cmd.work.size() > 1) {
                    const auto s = static_cast<std::uint32_t>(
                        std::min<std::size_t>(cmd.work.size(), flight_window.free_slots()));
                    max_slices = std::max(max_slices, s);
                }
            }
            if (max_slices > 1) {
                std::vector<std::vector<std::vector<model::SequenceStepWork>>> per_cmd_slices(
                    env_opt->replica_commands.size());
                for (std::size_t ci = 0; ci < env_opt->replica_commands.size(); ++ci) {
                    const auto& cmd = env_opt->replica_commands[ci];
                    if (!cmd.work.empty()) {
                        per_cmd_slices[ci] =
                            FlightWindow::split_micro_batches(cmd.work, max_slices);
                    }
                }
                bool any_launched = false;
                for (std::uint32_t mb = 0; mb < max_slices && flight_window.has_free_slot(); ++mb) {
                    model::CollectiveEnvelope mb_env = *env_opt;
                    mb_env.step_id                   = next_step_id;
                    mb_env.flight_slot               = flight_window.allocate_slot();
                    for (std::size_t ci = 0; ci < mb_env.replica_commands.size(); ++ci) {
                        auto& cmd         = mb_env.replica_commands[ci];
                        cmd.step_id       = mb_env.step_id;
                        cmd.flight_slot   = mb_env.flight_slot;
                        cmd.microbatch_id = mb_env.flight_slot;
                        if (mb < per_cmd_slices[ci].size()) {
                            cmd.work = std::move(per_cmd_slices[ci][mb]);
                            if ((cmd.mode == model::StepMode::Decode ||
                                 cmd.mode == model::StepMode::SpeculativeVerify) &&
                                !cmd.work.empty() && !config.model_spec.graph_buckets.empty()) {
                                const std::uint32_t mb_bucket = StepScheduler::select_graph_bucket(
                                    static_cast<std::uint32_t>(cmd.work.size()),
                                    config.model_spec.graph_buckets);
                                cmd.use_graph         = (mb_bucket > 0);
                                cmd.graph_bucket_rows = mb_bucket;
                            }
                        } else {
                            cmd.work.clear();
                            cmd.use_graph         = false;
                            cmd.graph_bucket_rows = 0;
                            if (cmd.mode != model::StepMode::Idle) {
                                cmd.mode = model::StepMode::ZeroSource;
                            }
                        }
                    }
                    if (prepare_and_launch_envelope(std::move(mb_env), false, now_ns)) {
                        any_launched = true;
                    }
                }
                return any_launched;
            }
        }

        return prepare_and_launch_envelope(std::move(*env_opt), is_overlap_second, now_ns);
    }
};

EngineCore::EngineCore(EngineConfig config, model::ExecutionBackend& backend,
                       text::GrammarCompiler* grammar_compiler, StepObserver* observer,
                       TaskPool* grammar_pool)
    : impl_(std::make_unique<Impl>(std::move(config), backend, grammar_compiler, observer,
                                   grammar_pool)) {}

EngineCore::~EngineCore()                                = default;
EngineCore::EngineCore(EngineCore&&) noexcept            = default;
EngineCore& EngineCore::operator=(EngineCore&&) noexcept = default;

model::RequestId EngineCore::submit(RequestSpec spec) {
    if (!spec.imported_from_pd && spec.prompt_tokens.empty()) {
        throw std::invalid_argument("EngineCore::submit prompt_tokens cannot be empty");
    }
    if (impl_->config.model_spec.max_context_tokens > 0 &&
        spec.prompt_tokens.size() > impl_->config.model_spec.max_context_tokens) {
        throw std::invalid_argument("EngineCore::submit prompt_tokens exceeds max_context_tokens");
    }

    const model::RequestId id = spec.request_id != 0 ? spec.request_id : impl_->next_request_id++;
    if (impl_->requests.contains(id)) {
        throw std::invalid_argument("EngineCore::submit duplicate request_id");
    }
    if (id >= impl_->next_request_id) impl_->next_request_id = id + 1;

    const std::uint32_t local_idx = impl_->choose_replica(spec.target_replica_id);
    auto& rep                     = impl_->replicas[local_idx];

    Impl::RequestRecord rec;
    rec.id                = id;
    rec.replica_id        = rep.replica_id;
    rec.local_replica_idx = local_idx;
    rec.namespace_id      = spec.namespace_id;
    rec.arrival_ns        = spec.arrival_ns;
    rec.prompt_len        = static_cast<std::uint32_t>(spec.prompt_tokens.size());
    rec.tokens            = std::move(spec.prompt_tokens);
    if (!spec.multimodal_slices.empty()) {
        const std::uint32_t max_u = impl_->config.model_spec.max_vision_unit_tokens;
        const std::uint32_t win_c = impl_->config.model_spec.vision_window_tokens;
        const std::uint32_t blk_t = impl_->config.model_spec.vision_block_tokens;
        for (const auto& sl : spec.multimodal_slices) {
            if (max_u > 0U && sl.token_count > max_u) {
                throw RequestError(
                    RequestErrorKind::MediaBudgetExceeded,
                    "MediaBudgetExceeded: multimodal unit requires " +
                        std::to_string(sl.token_count) +
                        " tokens, exceeding max_vision_unit_tokens=" + std::to_string(max_u),
                    {}, RequestErrorSource::Engine);
            }
            if (win_c > 0U && align_vision_tokens(sl.token_count, blk_t) > win_c) {
                throw RequestError(
                    RequestErrorKind::MediaBudgetExceeded,
                    "MediaBudgetExceeded: multimodal unit requires " +
                        std::to_string(align_vision_tokens(sl.token_count, blk_t)) +
                        " aligned tokens, exceeding vision_window_tokens=" + std::to_string(win_c),
                    {}, RequestErrorSource::Engine);
            }
        }
    }
    rec.mm_tags           = std::move(spec.mm_tags);
    rec.multimodal_slices = std::move(spec.multimodal_slices);
    rec.mrope             = spec.mrope;
    rec.max_output_tokens = spec.max_output_tokens;
    rec.sampling          = std::move(spec.sampling);
    rec.lora_id           = spec.lora_id;
    rec.imported_from_pd   = spec.imported_from_pd;
    rec.pd_imported_tokens = spec.pd_imported_tokens;
    rec.pd_first_token     = spec.pd_first_token;
    rec.phase             = RequestPhase::Queued;
    rec.spec_state.reset(std::min(impl_->config.scheduler.speculative.max_draft_tokens,
                                  impl_->config.model_spec.max_draft_tokens));

    if (spec.grammar_session != nullptr) {
        rec.grammar = std::move(spec.grammar_session);
    } else if (spec.constraint.has_value()) {
        if (!impl_->grammar_compiler) {
            throw std::invalid_argument(
                "EngineCore::submit request has OutputConstraint but GrammarCompiler is null");
        }
        rec.grammar = impl_->grammar_compiler->compile(*spec.constraint, spec.reasoning_close,
                                                       spec.continuation);
    }

    impl_->requests.emplace(id, std::move(rec));
    rep.pending_queue.push_back(id);
    return id;
}

bool EngineCore::cancel(model::RequestId request_id) {
    const auto it = impl_->requests.find(request_id);
    if (it == impl_->requests.end()) return false;
    auto& req = it->second;
    if (req.phase == RequestPhase::Completed || req.phase == RequestPhase::Cancelled ||
        req.phase == RequestPhase::Failed) {
        return false;
    }

    req.cancel_requested = true;
    auto& rep            = impl_->replicas[req.local_replica_idx];

    if (req.in_flight_count == 0) {
        impl_->finish_request_by_id(request_id, FinishReason::Cancelled,
                                    impl_->safe_fence_for_replica(rep.replica_id));
        Impl::advance_all_cp_epochs(rep);
        return true;
    }

    const auto [discard_step, count] = impl_->flight_window.mark_optimistic_discard_for_domain();
    (void)discard_step;
    impl_->stats.optimistic_rollbacks += count;
    return true;
}

std::vector<RequestDeltaEvent> EngineCore::poll_events() {
    std::vector<RequestDeltaEvent> out;
    out.swap(impl_->events);
    return out;
}

std::optional<RequestStatusView> EngineCore::request_status(model::RequestId id) const {
    const auto it = impl_->requests.find(id);
    if (it != impl_->requests.end()) { return impl_->make_status_view(it->second); }
    const auto hit = impl_->completed_history.find(id);
    if (hit != impl_->completed_history.end()) return hit->second;
    return std::nullopt;
}

bool EngineCore::tick(std::uint64_t now_ns) {
    bool progressed = false;

    if (impl_->poll_and_process_outcomes(now_ns)) progressed = true;

    if (const auto stall = impl_->watchdog.check(impl_->flight_window, now_ns)) {
        impl_->stats.healthy = false;
        ninfer::log::error("engine", "stall detected: oldest_step_id=" + std::to_string(stall->oldest_step_id) + " elapsed_ns=" + std::to_string(stall->elapsed_ns));
        if (impl_->observer) impl_->observer->on_stall(stall->oldest_step_id, stall->elapsed_ns);
    }

    impl_->maybe_complete_role_switch();
    impl_->admit_requests();

    if (impl_->try_submit_next_step(now_ns)) progressed = true;

    return progressed;
}

void EngineCore::request_role_switch(ServingRole new_role) {
    if (new_role == impl_->role && !impl_->pending_role.has_value()) return;
    impl_->pending_role = new_role;
    impl_->maybe_complete_role_switch();
}

ServingRole EngineCore::serving_role() const noexcept { return impl_->role; }

std::optional<ServingRole> EngineCore::pending_role_switch() const noexcept {
    return impl_->pending_role;
}

void EngineCore::pause_drain() { impl_->paused = true; }

bool EngineCore::is_drained() const noexcept { return impl_->flight_window.empty(); }

void EngineCore::refit_weights(std::uint64_t new_weight_epoch) {
    if (!impl_->paused || !impl_->flight_window.empty()) {
        throw std::logic_error("EngineCore::refit_weights requires paused and drained flights");
    }
    // E8: Apply backend refit FIRST; only publish new weight_epoch after backend succeeds!
    impl_->backend.on_refit_weights(new_weight_epoch);
    impl_->weight_epoch       = new_weight_epoch;
    impl_->stats.weight_epoch = new_weight_epoch;

    // Reset any still-active sequences back to recovery so none resume on old-epoch KV/State!
    for (auto& rep : impl_->replicas) {
        const auto active_copy = rep.active_ids;
        rep.active_ids.clear();
        for (model::RequestId id : active_copy) {
            auto it = impl_->requests.find(id);
            if (it == impl_->requests.end()) continue;
            auto& req = it->second;
            if (req.seq_id != context::kInvalidId) {
                const auto old_seq = req.seq_id;
                rep.store->release_sequence(
                    old_seq, impl_->current_compute_fence(rep.completed_epochs.compute_epoch));
                req.seq_id = context::kInvalidId;
                impl_->backend.on_release_sequence(rep.replica_id, old_seq);
            }
            req.kv_computed_tokens     = 0;
            req.published_blocks       = 0;
            req.replay_tokens_pending  = 0;
            req.high_priority_recovery = true;
            req.phase                  = RequestPhase::PreemptedRecovery;
            rep.recovery_queue.push_back(id);
        }
    }
}

void EngineCore::resume() { impl_->paused = false; }

bool EngineCore::healthy() const noexcept { return impl_->watchdog.healthy(); }

EngineStats EngineCore::stats() const noexcept {
    EngineStats s = impl_->stats;
    s.healthy     = impl_->watchdog.healthy();
    return s;
}

KvPressureSummary EngineCore::kv_pressure() const {
    KvPressureSummary out{};
    bool first = true;
    for (const auto& rep : impl_->replicas) {
        const auto tiered = rep.store->capacity();
        const auto& cap   = tiered.device;
        out.total_usable_bytes += cap.usable_bytes;
        out.total_live_bytes += cap.live_bytes;
        out.total_avail_bytes += cap.avail_bytes;
        out.total_evictable_bytes += cap.evictable_bytes;
        out.total_retiring_bytes += cap.retiring_bytes;
        if (rep.store->schema().has_host_direct_tracks) {
            out.total_host_direct_avail_bytes += tiered.host.avail_bytes;
        }

        const double used_ratio =
            cap.usable_bytes > 0
                ? static_cast<double>(cap.usable_bytes -
                                      std::min(cap.usable_bytes, cap.avail_bytes)) /
                      static_cast<double>(cap.usable_bytes)
                : 0.0;
        if (first || used_ratio > out.peak_utilization) {
            out.peak_utilization      = used_ratio;
            out.bottleneck_replica_id = rep.replica_id;
        }
        if (first || cap.avail_tokens < out.min_avail_tokens) {
            out.min_avail_tokens = cap.avail_tokens;
        }
        first = false;
    }
    return out;
}

FlightMode EngineCore::flight_mode() const noexcept { return impl_->flight_window.mode(); }

bool EngineCore::has_in_flight() const noexcept { return !impl_->flight_window.empty(); }

std::uint32_t EngineCore::replica_count() const noexcept {
    return static_cast<std::uint32_t>(impl_->replicas.size());
}

std::uint32_t EngineCore::cp_size() const noexcept {
    return impl_->replicas.empty()
               ? 1U
               : static_cast<std::uint32_t>(impl_->replicas[0].cp_stores.size());
}

const context::ContextStore& EngineCore::context_store(std::uint32_t local_replica_idx,
                                                       std::uint32_t cp_rank) const {
    return *impl_->replicas.at(local_replica_idx).cp_stores.at(cp_rank);
}

context::ContextStore& EngineCore::context_store(std::uint32_t local_replica_idx,
                                                 std::uint32_t cp_rank) {
    return *impl_->replicas.at(local_replica_idx).cp_stores.at(cp_rank);
}

} // namespace ninfer::engine
