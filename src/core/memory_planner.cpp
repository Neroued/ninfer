#include "ninfer/core/memory_planner.h"

#include "ninfer/context/types.h"
#include "ninfer/core/log.h"
#include "ninfer/hash.h"

#include <algorithm>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

namespace ninfer {
namespace {

constexpr std::size_t kMiB = std::size_t{1} << 20;
constexpr std::size_t kGiB = std::size_t{1} << 30;

std::size_t align_up_sz(std::size_t v, std::size_t align) noexcept {
    if (align <= 1U) return v;
    const std::size_t mask = align - 1U;
    if (v > std::numeric_limits<std::size_t>::max() - mask) return v;
    return (v + mask) & ~mask;
}

std::size_t align_down_chunk(std::size_t v) noexcept {
    return (v / context::kChunkBytes) * context::kChunkBytes;
}

std::size_t saturating_add(std::size_t a, std::size_t b) noexcept {
    return (a > std::numeric_limits<std::size_t>::max() - b)
               ? std::numeric_limits<std::size_t>::max()
               : (a + b);
}

std::size_t saturating_sub(std::size_t a, std::size_t b) noexcept { return a > b ? (a - b) : 0U; }

std::string fmt_mib(std::size_t bytes) { return std::to_string(bytes / kMiB) + " MiB"; }

std::string fmt_signed_mib(std::int64_t bytes) {
    const bool neg     = bytes < 0;
    const auto mag_mib = static_cast<std::uint64_t>(neg ? -bytes : bytes) / kMiB;
    return (neg ? "-" : "+") + std::to_string(mag_mib) + " MiB";
}

} // namespace

void MemoryPolicyConfig::validate() const {
    if (host_cache_auto && host_cache_budget > 0U) {
        throw std::invalid_argument(
            "MemoryPolicyConfig: host_cache_auto and explicit host_cache_budget are mutually "
            "exclusive");
    }
    if (expert_cache_auto && expert_cache_budget > 0U) {
        throw std::invalid_argument(
            "MemoryPolicyConfig: expert_cache_auto and explicit expert_cache_budget are mutually "
            "exclusive");
    }
}

std::size_t estimate_graph_driver_reserve(const GraphCaptureMemorySpec& spec,
                                          const GraphMemoryModel& model) noexcept {
    if (!spec.enabled) return 0U;
    const auto per_graph = [&](std::size_t bytes) {
        return std::max(spec.min_graph_executable_bytes, model.exec_base_bytes + bytes);
    };
    const auto total =
        spec.full_trunk_graphs * per_graph(spec.local_layers * model.heavy_bytes_per_layer) +
        spec.zero_source_trunk_graphs * per_graph(spec.local_layers * model.zero_source_per_layer) +
        spec.segmented_layer_graphs * per_graph(model.segmented_layer_bytes) +
        spec.lightweight_head_graphs * per_graph(model.light_head_bytes);
    return align_up_sz(total, context::kChunkBytes);
}

namespace {

constexpr std::size_t kPartsPerMillion = 1'000'000;

std::size_t page_table_bytes(std::size_t bytes, std::uint32_t ppm) noexcept {
    return static_cast<std::size_t>((__uint128_t{bytes} * ppm + kPartsPerMillion - 1U) /
                                    kPartsPerMillion);
}

struct DevicePool {
    std::vector<std::size_t> members;
    std::size_t available = std::numeric_limits<std::size_t>::max();
    std::size_t headroom  = 0;
    std::size_t pending   = 0;
    std::size_t tracked   = 0;
    std::size_t growth    = 0;
    std::uint32_t ppm     = 0;
};

std::size_t pending_device_bytes(const NodeRankMemoryProposal& r) noexcept {
    return r.pending_device + r.graph_reserve + r.runtime_init_reserve;
}

void solve_device_pool(const DevicePool& pool, std::span<const NodeRankMemoryProposal> ranks,
                       std::span<Zone3PlanResult> plans) {
    const auto usable = saturating_sub(saturating_sub(pool.available, pool.headroom), pool.pending);
    auto remaining    = static_cast<std::size_t>(__uint128_t{usable} * kPartsPerMillion /
                                                 (kPartsPerMillion + pool.ppm));
    // Growth is a pool-wide observation. Charge only the residual after all local owners.
    const auto retained = saturating_sub(pool.growth, pool.tracked) / pool.members.size();

    struct Claim {
        std::size_t rank;
        std::size_t limit;
    };

    std::vector<Claim> automatic;
    for (const auto i : pool.members) {
        const auto& r                   = ranks[i];
        auto& plan                      = plans[i];
        plan.device_pool_ranks          = static_cast<std::uint32_t>(pool.members.size());
        plan.graph_driver_reserve_bytes = r.graph_reserve;
        plan.comm_and_retained_device   = retained;
        const auto owned                = r.tracked_device + retained + pending_device_bytes(r);
        const auto limit = r.device_memory_budget ? saturating_sub(r.device_memory_budget, owned)
                                               : std::numeric_limits<std::size_t>::max();
        if (!r.kv_cache_budget) {
            automatic.push_back({i, limit});
            continue;
        }
        if (r.kv_cache_budget > std::min(remaining, limit)) {
            throw std::runtime_error(
                "--kv-cache-budget exceeds available Zone 3 device budget for local rank " +
                std::to_string(i) + ", deficit=" +
                std::to_string(r.kv_cache_budget - std::min(remaining, limit)) + " bytes");
        }
        plan.device_bytes = align_down_chunk(r.kv_cache_budget);
        remaining -= plan.device_bytes;
    }

    // Settle capped ranks first so the unconstrained ranks split the released space.
    std::ranges::sort(automatic, {}, &Claim::limit);
    auto count = automatic.size();
    for (const auto& [i, limit] : automatic) {
        const auto share      = std::min(remaining / count, limit);
        plans[i].device_bytes = align_down_chunk(share);
        remaining -= share;
        --count;
    }
    for (const auto i : pool.members) {
        const auto floor = std::max(context::kChunkBytes, ranks[i].min_zone3_device_bytes);
        if (plans[i].device_bytes < floor) {
            throw std::runtime_error(
                "insufficient GPU memory for Zone 3 on local rank " + std::to_string(i) +
                ", planned=" + fmt_mib(plans[i].device_bytes) + ", minimum=" + fmt_mib(floor) +
                ", deficit=" + std::to_string(floor - plans[i].device_bytes) + " bytes");
        }
    }
}

} // namespace

std::vector<Zone3PlanResult>
solve_node_pool_budgets(std::span<const NodeRankMemoryProposal> ranks) {
    if (ranks.empty())
        throw std::invalid_argument("node memory planning requires at least one rank");
    const bool unified = ranks.front().shared_physical_memory;
    std::vector<Zone3PlanResult> plans(ranks.size());
    std::map<std::uint64_t, DevicePool> pools;
    std::size_t host_available = ranks.front().host_available;
    std::size_t host_headroom = 0, media = 0, shared_host = 0, pending_host = 0;
    std::size_t auto_host_ranks = 0;
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        const auto& r = ranks[i];
        if (r.shared_physical_memory != unified) {
            throw std::invalid_argument("inconsistent physical memory profiles on one node");
        }
        if (unified && (r.host_cache_auto || r.host_cache_budget)) {
            throw std::invalid_argument("--host-cache-budget is unsupported on unified memory");
        }
        host_available = std::min(host_available, r.host_available);
        host_headroom  = std::max(host_headroom, r.host_headroom);
        media          = saturating_add(media, r.node_media_cache);
        shared_host    = std::max(shared_host, r.shared_node_host);
        pending_host += r.pending_host;
        if (r.host_cache_auto) ++auto_host_ranks;

        auto& pool = pools[unified ? 0U : r.device_pool_id];
        pool.members.push_back(i);
        pool.available = std::min(pool.available, unified ? r.host_available : r.device_available);
        pool.headroom  = std::max(pool.headroom, r.device_headroom);
        pool.ppm       = std::max(pool.ppm, r.page_table_overhead_ppm);
        pool.pending += pending_device_bytes(r);
        pool.tracked += r.tracked_device;
        pool.growth = std::max(pool.growth, r.measured_growth);
        if (unified) pool.tracked += r.tracked_host;
    }
    if (unified) {
        auto& pool    = pools.at(0);
        pool.headroom = std::max(pool.headroom, host_headroom);
        pool.pending  = saturating_add(pool.pending + pending_host, media);
        pool.tracked += shared_host;
    }
    for (const auto& entry : pools) solve_device_pool(entry.second, ranks, plans);

    // The live host sample already includes private allocations and the shared table.
    auto remaining = saturating_sub(saturating_sub(host_available, host_headroom), media);
    remaining      = saturating_sub(remaining, pending_host);
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        const auto bytes = ranks[i].host_cache_budget;
        if (!bytes) continue;
        if (bytes < 2U * context::kChunkBytes) {
            throw std::invalid_argument("--host-cache-budget must be zero or at least 4 MiB");
        }
        if (bytes > remaining) {
            throw std::runtime_error(
                "combined --host-cache-budget exceeds available node host memory, "
                "remaining=" +
                fmt_mib(remaining) + ", requested=" + fmt_mib(bytes));
        }
        plans[i].host_bytes = align_down_chunk(bytes);
        remaining -= bytes;
    }
    for (std::size_t i = 0; i < ranks.size(); ++i) {
        auto& plan = plans[i];
        if (ranks[i].host_cache_auto) {
            const auto share = std::min(remaining / auto_host_ranks / 2U, 2U * plan.device_bytes);
            if (share >= 2U * context::kChunkBytes) plan.host_bytes = align_down_chunk(share);
        }
        if (ranks[i].requires_host_direct && !plan.host_bytes) {
            throw std::runtime_error("HostDirect tracks require a nonzero --host-cache-budget");
        }
    }
    return plans;
}

std::size_t MemoryBudgetReport::tracked_device_total() const noexcept {
    return zone1_weights_device + zone1_expert_cache_device + zone2_workspace_device +
           zone2_aux_and_meta_device + zone2_vision_output_device + zone2_backend_staging_dev +
           zone3_device_bytes;
}

std::size_t MemoryBudgetReport::tracked_host_total() const noexcept {
    return zone1_weights_host + zone1_expert_cache_host + zone2_aux_and_meta_host +
           zone2_backend_staging_host + zone3_host_bytes;
}

std::string MemoryBudgetReport::format_summary() const {
    std::ostringstream out;
    out << (shared_physical_memory ? "unified" : "discrete")
        << " device_total=" << fmt_mib(physical_device_total)
        << " device_ceiling=" << fmt_mib(device_ceiling_bytes)
        << " initial_device_available=" << fmt_mib(initial_device_available)
        << " weights=" << fmt_mib(zone1_weights_device)
        << " expert_cache=" << fmt_mib(zone1_expert_cache_device)
        << " workspace=" << fmt_mib(zone2_workspace_device)
        << " auxiliary=" << fmt_mib(zone2_aux_and_meta_device + zone2_backend_staging_dev)
        << " vision_output=" << fmt_mib(zone2_vision_output_device)
        << " communication_and_retained=" << fmt_mib(comm_and_retained_device)
        << " zone3_device=" << fmt_mib(zone3_device_bytes)
        << " graph_reserve=" << fmt_mib(graph_driver_reserve_bytes)
        << " runtime_init_reserve=" << fmt_mib(runtime_init_reserve_bytes)
        << " page_table_overhead=" << fmt_mib(page_table_overhead_bytes)
        << " device_headroom=" << fmt_mib(device_headroom_bytes)
        << " host_headroom=" << fmt_mib(host_headroom_bytes)
        << " local_ranks=" << local_ranks_on_node
        << " media_cache=" << fmt_mib(node_media_cache_bytes)
        << " zone3_host=" << fmt_mib(zone3_host_bytes)
        << " private_host=" << fmt_mib(tracked_host_total() - zone3_host_bytes)
        << " shared_host=" << fmt_mib(shared_node_host_bytes);
    if (post_warmup_reconciled) {
        out << " warmup_growth=" << fmt_signed_mib(warmup_driver_growth_dev)
            << " physical_device_growth=" << fmt_signed_mib(physical_device_growth)
            << " process_device_usage=" << fmt_mib(process_device_usage)
            << " final_device_available=" << fmt_mib(final_device_available)
            << " final_host_available=" << fmt_mib(final_host_available);
    }
    return out.str();
}

StartupMemoryPlanner::StartupMemoryPlanner(DeviceMemorySnapshot initial_snapshot,
                                           const MemoryPolicyConfig& policy,
                                           const DeviceMemoryProfile& profile,
                                           std::uint32_t local_ranks_on_node,
                                           bool owns_node_media_cache)
    : profile_(profile), initial_(initial_snapshot), policy_(policy) {
    policy_.validate();
    if (!local_ranks_on_node) throw std::invalid_argument("local_ranks_on_node must be positive");
    if (initial_.shared_physical_memory != profile.shared_physical_memory) {
        throw std::invalid_argument("device memory profile disagrees with the initial snapshot");
    }

    report_.shared_physical_memory   = profile.shared_physical_memory;
    report_.local_ranks_on_node      = local_ranks_on_node;
    report_.physical_device_total    = profile.shared_physical_memory && initial_.system_total_bytes
                                           ? initial_.system_total_bytes
                                           : initial_.total_bytes;
    report_.physical_host_total      = initial_.system_total_bytes;
    report_.initial_device_available = initial_.available_bytes();
    report_.initial_host_available   = initial_.system_available_bytes;
    const auto default_host =
        initial_.system_total_bytes && initial_.system_total_bytes < 8U * kGiB
            ? std::min(profile.default_host_headroom, initial_.system_total_bytes / 4U)
            : profile.default_host_headroom;
    report_.host_headroom_bytes = policy.host_headroom.value_or(default_host);
    report_.device_headroom_bytes =
        policy.device_headroom.value_or(profile.default_device_headroom);
    if (profile.shared_physical_memory) {
        report_.device_headroom_bytes =
            std::max(report_.host_headroom_bytes, report_.device_headroom_bytes);
    }
    report_.runtime_init_reserve_bytes = profile.runtime_init_reserve_bytes;
    report_.node_media_cache_bytes =
        owns_node_media_cache ? policy.media_cache_bytes.value_or(
                                    profile_.shared_physical_memory ? 0U : 512U * kMiB)
                              : 0U;
    report_.per_rank_host_budget_bytes = host_share(0U);
    const auto available =
        profile.shared_physical_memory
            ? saturating_sub(initial_.system_available_bytes, report_.node_media_cache_bytes) /
                  local_ranks_on_node
            : initial_.available_bytes();
    report_.requested_device_ceiling =
        policy.device_memory_budget ? policy.device_memory_budget : available;
    report_.device_ceiling_bytes         = std::min(available, report_.requested_device_ceiling);
    report_.ceiling_clamped_by_available = report_.requested_device_ceiling > available;
}

void StartupMemoryPlanner::record_device_alloc(MemoryAllocCategory cat,
                                               std::size_t bytes) noexcept {
    switch (cat) {
    case MemoryAllocCategory::Zone1Weights:
        report_.zone1_weights_device += bytes;
        break;
    case MemoryAllocCategory::Zone1ExpertCache:
        report_.zone1_expert_cache_device += bytes;
        break;
    case MemoryAllocCategory::Zone2Workspace:
        report_.zone2_workspace_device += bytes;
        break;
    case MemoryAllocCategory::Zone2AuxAndMeta:
        report_.zone2_aux_and_meta_device += bytes;
        break;
    case MemoryAllocCategory::Zone2VisionOutput:
        report_.zone2_vision_output_device += bytes;
        break;
    case MemoryAllocCategory::Zone2BackendStaging:
        report_.zone2_backend_staging_dev += bytes;
        break;
    case MemoryAllocCategory::Zone3ContextArena:
        report_.zone3_device_bytes = bytes;
        break;
    }
}

void StartupMemoryPlanner::record_host_alloc(MemoryAllocCategory cat, std::size_t bytes) noexcept {
    switch (cat) {
    case MemoryAllocCategory::Zone1Weights:
        report_.zone1_weights_host += bytes;
        break;
    case MemoryAllocCategory::Zone1ExpertCache:
        report_.zone1_expert_cache_host += bytes;
        break;
    case MemoryAllocCategory::Zone2AuxAndMeta:
        report_.zone2_aux_and_meta_host += bytes;
        break;
    case MemoryAllocCategory::Zone2BackendStaging:
        report_.zone2_backend_staging_host += bytes;
        break;
    case MemoryAllocCategory::Zone3ContextArena:
        report_.zone3_host_bytes = bytes;
        break;
    case MemoryAllocCategory::Zone2Workspace:
    case MemoryAllocCategory::Zone2VisionOutput:
        break;
    }
}

void StartupMemoryPlanner::validate_host_alloc(std::string_view label,
                                               std::size_t additional_bytes) const {
    const std::size_t projected = saturating_add(report_.tracked_host_total(), additional_bytes);
    if (projected > report_.per_rank_host_budget_bytes) {
        std::ostringstream oss;
        oss << "Host RAM budget exceeded for " << label << ": rank projected " << fmt_mib(projected)
            << " (tracked=" << fmt_mib(report_.tracked_host_total())
            << " + requested=" << fmt_mib(additional_bytes) << ") > per-rank fair share "
            << fmt_mib(report_.per_rank_host_budget_bytes)
            << " (local_ranks_on_node=" << report_.local_ranks_on_node
            << ", initial_host_available=" << fmt_mib(report_.initial_host_available)
            << ", host_headroom=" << fmt_mib(report_.host_headroom_bytes)
            << ", media_cache=" << fmt_mib(report_.node_media_cache_bytes) << ")";
        throw std::runtime_error(oss.str());
    }
}

std::size_t StartupMemoryPlanner::available_node_host(std::size_t available) const noexcept {
    return saturating_sub(saturating_sub(available, report_.host_headroom_bytes),
                          report_.node_media_cache_bytes);
}

std::size_t StartupMemoryPlanner::host_share(std::size_t shared) const noexcept {
    return saturating_sub(available_node_host(initial_.system_available_bytes), shared) /
           report_.local_ranks_on_node;
}

void StartupMemoryPlanner::validate_shared_node_host_alloc(std::string_view label,
                                                           std::size_t bytes) const {
    const auto shared = saturating_add(report_.shared_node_host_bytes, bytes);
    if (shared > available_node_host(initial_.system_available_bytes) ||
        report_.tracked_host_total() > host_share(shared)) {
        throw std::runtime_error("insufficient node host memory for " + std::string(label) +
                                 ", shared=" + fmt_mib(shared) +
                                 ", private per rank=" + fmt_mib(report_.tracked_host_total()));
    }
}

void StartupMemoryPlanner::record_shared_node_host_alloc(std::size_t bytes) noexcept {
    report_.shared_node_host_bytes += bytes;
    report_.per_rank_host_budget_bytes = host_share(report_.shared_node_host_bytes);
}

std::size_t StartupMemoryPlanner::available_device_for_optional(
    DeviceMemorySnapshot current, std::size_t pending_fixed_device,
    const GraphCaptureMemorySpec& graph_spec, std::size_t min_zone3_device_bytes) const noexcept {
    auto physical = saturating_sub(current.available_bytes(), report_.device_headroom_bytes);
    if (profile_.shared_physical_memory) {
        physical =
            saturating_sub(physical, report_.node_media_cache_bytes) / report_.local_ranks_on_node;
    }
    const auto fixed = pending_fixed_device + report_.runtime_init_reserve_bytes +
                       estimate_graph_driver_reserve(graph_spec, profile_.graph_model);
    auto room = saturating_sub(saturating_sub(physical, fixed), min_zone3_device_bytes);
    room      = saturating_sub(
        room, page_table_bytes(min_zone3_device_bytes, profile_.zone3_page_table_overhead_ppm));
    if (!policy_.device_memory_budget) return room;
    const auto remaining_cap = saturating_sub(policy_.device_memory_budget, report_.tracked_device_total());
    return std::min(room, saturating_sub(saturating_sub(remaining_cap, fixed), min_zone3_device_bytes));
}

std::size_t StartupMemoryPlanner::plan_auto_expert_cache(DeviceMemorySnapshot current,
                                                         std::size_t total_expert_payload_bytes,
                                                         std::size_t pending_fixed_device,
                                                         const GraphCaptureMemorySpec& graph_spec,
                                                         std::size_t min_zone3_device_bytes) const {
    auto keep = std::max(min_zone3_device_bytes, policy_.kv_cache_budget);
    if (!policy_.kv_cache_budget) {
        const auto pool =
            available_device_for_optional(current, pending_fixed_device, graph_spec, 0U);
        keep = std::max(keep, align_up_sz(pool / 4U, context::kChunkBytes));
    }
    const auto room =
        available_device_for_optional(current, pending_fixed_device, graph_spec, keep);
    if (!room) {
        throw std::runtime_error(
            "insufficient GPU memory for --expert-cache auto while preserving Zone 3 budget (" +
            fmt_mib(keep) + ")");
    }
    return std::min(room, total_expert_payload_bytes) / 256U * 256U;
}

NodeRankMemoryProposal
StartupMemoryPlanner::propose_zone3(DeviceMemorySnapshot snapshot,
                                    const Zone3PlanRequest& req) const noexcept {
    return {
        .device_pool_id          = hash64(profile_.device_uuid),
        .shared_physical_memory  = profile_.shared_physical_memory,
        .page_table_overhead_ppm = profile_.zone3_page_table_overhead_ppm,
        .device_available        = snapshot.available_bytes(),
        .host_available          = snapshot.system_available_bytes,
        .device_headroom         = report_.device_headroom_bytes,
        .host_headroom           = report_.host_headroom_bytes,
        .runtime_init_reserve    = profile_.runtime_init_reserve_bytes,
        .node_media_cache        = report_.node_media_cache_bytes,
        .pending_device          = req.pending_backend_staging_device,
        .pending_host            = req.pending_backend_staging_host,
        .graph_reserve   = estimate_graph_driver_reserve(req.graph_spec, profile_.graph_model),
        .measured_growth = static_cast<std::size_t>(
            std::max<std::int64_t>(0, device_memory_growth(initial_, snapshot))),
        .tracked_device         = report_.tracked_device_total() - report_.zone3_device_bytes,
        .tracked_host           = report_.tracked_host_total() - report_.zone3_host_bytes,
        .shared_node_host       = report_.shared_node_host_bytes,
        .device_memory_budget      = policy_.device_memory_budget,
        .kv_cache_budget        = policy_.kv_cache_budget,
        .min_zone3_device_bytes = req.min_zone3_device_bytes,
        .host_cache_budget      = policy_.host_cache_budget,
        .host_cache_auto        = policy_.host_cache_auto,
        .requires_host_direct   = req.requires_host_direct,
    };
}

Zone3PlanResult StartupMemoryPlanner::plan_zone3(DeviceMemorySnapshot snapshot,
                                                 const Zone3PlanRequest& req) {
    const auto proposal = propose_zone3(snapshot, req);
    return plan_zone3(std::span{&proposal, 1U}, 0U);
}

Zone3PlanResult StartupMemoryPlanner::plan_zone3(std::span<const NodeRankMemoryProposal> ranks,
                                                 std::uint32_t local_rank_index) {
    if (ranks.size() != report_.local_ranks_on_node || local_rank_index >= ranks.size()) {
        throw std::invalid_argument("inconsistent local ranks in node memory plan");
    }
    const auto plan                    = solve_node_pool_budgets(ranks)[local_rank_index];
    device_pool_ranks_                 = plan.device_pool_ranks;
    report_.pre_zone3_consumed_device  = ranks[local_rank_index].measured_growth;
    report_.comm_and_retained_device   = plan.comm_and_retained_device;
    report_.graph_driver_reserve_bytes = plan.graph_driver_reserve_bytes;
    finalize_zone3(plan.device_bytes, plan.host_bytes,
                   ranks[local_rank_index].min_zone3_device_bytes);
    return plan;
}

void StartupMemoryPlanner::finalize_zone3(std::size_t synced_device_bytes,
                                          std::size_t synced_host_bytes,
                                          std::size_t min_zone3_device_bytes) {
    const std::size_t min_floor =
        std::max<std::size_t>(min_zone3_device_bytes, context::kChunkBytes);
    if (synced_device_bytes < min_floor) {
        throw std::runtime_error("multi-rank synced Zone 3 GPU arena (" +
                                 fmt_mib(synced_device_bytes) +
                                 ") is below minimum viable floor (" + fmt_mib(min_floor) + ")");
    }
    report_.page_table_overhead_bytes =
        page_table_bytes(synced_device_bytes, profile_.zone3_page_table_overhead_ppm);
    report_.zone3_device_bytes = synced_device_bytes;
    report_.zone3_host_bytes   = synced_host_bytes;
}

void StartupMemoryPlanner::audit_post_init(DeviceMemorySnapshot post_zone3) {
    report_.warmup_driver_growth_dev = 0;
    audit(post_zone3);
}

void StartupMemoryPlanner::reconcile_post_warmup(DeviceMemorySnapshot post_zone3,
                                                 DeviceMemorySnapshot post_warmup,
                                                 std::size_t released_per_rank) {
    // Keep pages retained by the driver after destroying the first set of graphs
    // in the process ledger. Remove only the known change in arena size.
    report_.warmup_driver_growth_dev =
        device_memory_growth(post_zone3, post_warmup) +
        static_cast<std::int64_t>(released_per_rank * device_pool_ranks_);
    audit(post_warmup);
}

void StartupMemoryPlanner::audit(DeviceMemorySnapshot snapshot) {
    report_.post_warmup_reconciled = true;
    report_.physical_device_growth = device_memory_growth(initial_, snapshot);
    report_.final_device_available = snapshot.available_bytes();
    report_.final_host_available   = snapshot.system_available_bytes;
    report_.device_headroom_shortfall =
        saturating_sub(report_.device_headroom_bytes, report_.final_device_available);
    report_.host_headroom_shortfall =
        saturating_sub(report_.host_headroom_bytes, report_.final_host_available);

    const auto growth =
        static_cast<std::size_t>(std::max<std::int64_t>(0, report_.warmup_driver_growth_dev));
    const auto owned = report_.tracked_device_total() + report_.comm_and_retained_device +
                       growth / device_pool_ranks_;
    report_.process_device_usage = owned;
    report_.device_budget_overage =
        policy_.device_memory_budget ? saturating_sub(owned, policy_.device_memory_budget) : 0U;
    if (report_.device_headroom_shortfall) {
        log::warn("memory", "device_headroom_shortfall=" +
                                std::to_string(report_.device_headroom_shortfall) + " bytes");
    }
    if (report_.host_headroom_shortfall) {
        log::warn("memory", "host_headroom_shortfall=" +
                                std::to_string(report_.host_headroom_shortfall) + " bytes");
    }
    if (report_.device_budget_overage) {
        throw std::runtime_error("process GPU memory exceeds --device-memory-budget by " +
                                 std::to_string(report_.device_budget_overage) + " bytes, " +
                                 report_.format_summary());
    }
}

} // namespace ninfer
