#pragma once

#include "common/memory_setup.h"
#include "ninfer/core/log.h"
#include "ninfer/core/transfer.h"

#include <chrono>

namespace ninfer::models::common {

// Initial allocation and the optional startup retry share one schema and capacity contract.
template <class State>
void bind_device_arena(State& st, std::size_t bytes, std::size_t host_bytes) {
    const auto& cfg = st.config;
    const auto cp   = st.topo.rank(cfg.rank).kv_cp.size;
    st.ctx_layout.recompile_for_arena(bytes);
    const auto& schema = st.ctx_layout.compiled;
    const auto minimum = compute_min_viable_zone3_bytes(schema, st.warmup_scratch_bytes);
    st.mem_planner->finalize_zone3(bytes, host_bytes, minimum);
    st.capacity_summary = resolve_context_capacity_and_validate(
        schema, bytes, host_bytes, cp, cfg.max_batch_size, cfg.max_context_tokens, st.model_max_pos,
        cfg.memory.min_kv_tokens);
    st.effective_max_context_tokens = st.capacity_summary.effective_max_context_tokens;
    if (st.capacity_summary.max_context_auto_clamped) {
        log::warn("memory", "auto --max-context clamped from model limit " +
                                std::to_string(st.model_max_pos) +
                                " to physical Zone 3 single-sequence capacity " +
                                std::to_string(st.effective_max_context_tokens) + " tokens");
    }

    const auto backing_kind = st.dev_ctx.properties().memory_profile.shared_physical_memory
                                  ? ArenaBackingKind::VmmReserved
                                  : ArenaBackingKind::DirectMalloc;
    st.zone3_device_arena   = ArenaBacking(MemoryKind::Device, cfg.device_id, bytes, backing_kind);
    zero_device_bytes_kernel_async(st.zone3_device_arena.span(), st.dev_ctx.compute_view());
    st.dev_ctx.synchronize(StreamDomain::Compute);
}

template <class State>
void publish_context_capacity(State& st) {
    auto& desc                           = st.runtime_desc;
    desc.model_spec.context_schema       = st.ctx_layout.compiled;
    desc.model_spec.max_context_tokens   = st.effective_max_context_tokens;
    desc.context_device_bytes              = st.zone3_device_arena.size();
    desc.effective_max_context_tokens    = st.effective_max_context_tokens;
    desc.kv_capacity_tokens_peak         = st.capacity_summary.kv_capacity_tokens_peak;
    desc.kv_capacity_tokens_at_max_batch = st.capacity_summary.kv_capacity_tokens_at_max_batch;
    desc.max_state_slots_peak            = st.capacity_summary.max_state_slots_peak;
    desc.state_slab_bytes                = st.capacity_summary.state_slab_bytes;
}

template <class State>
model::ModelWarmupReport run_graph_warmup(State& st, const model::ModelWarmupOptions& opts,
                                          const GraphCapturePlan& graphs) {
    using Clock         = std::chrono::steady_clock;
    const auto start    = Clock::now();
    auto& suite         = st.graph_suite;
    auto& planner       = *st.mem_planner;
    const auto& ledger  = planner.report();
    const auto& cfg     = st.config;
    const auto initial  = st.zone3_device_arena.size();
    st.eplb_host.begin_warmup();
    auto report = st.warmup_once(opts, graphs);
    auto snap           = device_memory_snapshot(cfg.device_id);
    const auto headroom = ledger.device_headroom_bytes;
    const auto deficit = headroom > snap.available_bytes() ? headroom - snap.available_bytes() : 0U;
    const auto size    = calibrated_zone3_bytes(
        cfg, st.topo, initial,
        compute_min_viable_zone3_bytes(st.ctx_layout.compiled, st.warmup_scratch_bytes), deficit,
        suite.is_frozen());
    if (size != initial) {
        log::info("memory",
                  "warmup Zone 3 rebalance from " + std::to_string(initial >> 20) + " to " +
                      std::to_string(size >> 20) + " MiB, first warmup growth " +
                      std::to_string(device_memory_growth(st.post_zone3_snap, snap) / (1 << 20)) +
                      " MiB");
        // warmup_once has retired all readers. The backend borrows the ArenaBacking
        // object by reference, while registered transfer windows hold its raw address.
        suite.invalidate_all();
        if (st.pd_hub) st.pd_hub->unregister_arenas();
        st.zone3_device_arena = {};
        bind_device_arena(st, size, ledger.zone3_host_bytes);
        if (st.pd_hub) {
            st.pd_hub->register_arenas(st.zone3_device_arena.span(),
                                       st.zone3_host_arena ? st.zone3_host_arena->span()
                                                           : MemorySpan{},
                                       st.ctx_layout.pd_layout.logical_abi_hash);
        }
        publish_context_capacity(st);
        auto retry = st.warmup_once(opts, graphs);
        retry.prefill_ms += report.prefill_ms;
        retry.decode_graph_ms += report.decode_graph_ms;
        retry.vision_ms += report.vision_ms;
        report = retry;
        snap   = device_memory_snapshot(cfg.device_id);
    }
    st.eplb_host.reset_after_warmup(st.dev_ctx.compute_view());
    planner.reconcile_post_warmup(st.post_zone3_snap, snap, initial - size);
    st.runtime_desc.memory_report          = ledger;
    report.warmup_driver_growth_bytes      = ledger.warmup_driver_growth_dev;
    report.device_budget_overage_bytes     = ledger.device_budget_overage;
    report.device_headroom_shortfall_bytes = ledger.device_headroom_shortfall;
    report.host_headroom_shortfall_bytes   = ledger.host_headroom_shortfall;
    if (opts.decode_graphs) suite.freeze();
    log::debug("memory", "post-warmup ledger: " + ledger.format_summary());
    log::debug("model", "planned_graphs=" + std::to_string(total_planned_graphs(graphs.memory)) +
                            " captured_graphs=" + std::to_string(suite.cached_entries()) +
                            " actual_warmup_growth_mib=" +
                            std::to_string(ledger.warmup_driver_growth_dev / (1 << 20)) +
                            " rebalanced=" + std::to_string(size != initial) +
                            " frozen=" + std::to_string(suite.is_frozen()));
    report.total_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return report;
}

} // namespace ninfer::models::common
