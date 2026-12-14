#include "ninfer/core/memory_planner.h"

#include "ninfer/context/types.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace ninfer {
namespace {

constexpr std::size_t kKiB = std::size_t{1} << 10;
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

std::size_t saturating_sub(std::size_t a, std::size_t b) noexcept {
    return a > b ? (a - b) : 0U;
}

std::string fmt_mib(std::size_t bytes) {
    return std::to_string(bytes / kMiB) + " MiB";
}

std::string fmt_signed_mib(std::int64_t bytes) {
    const bool neg     = bytes < 0;
    const auto mag_mib = static_cast<std::uint64_t>(neg ? -bytes : bytes) / kMiB;
    return (neg ? "-" : "+") + std::to_string(mag_mib) + " MiB";
}

} // namespace

void MemoryPolicyConfig::validate() const {
    if (gpu_memory_utilization < 0.0 || gpu_memory_utilization > 1.0 ||
        !std::isfinite(gpu_memory_utilization)) {
        throw std::invalid_argument(
            "MemoryPolicyConfig: gpu_memory_utilization must be 0 (auto) or in (0, 1]");
    }
    if (gpu_memory_utilization > 0.0 && gpu_memory_budget > 0U) {
        throw std::invalid_argument(
            "MemoryPolicyConfig: --gpu-memory-utilization and --gpu-memory-budget are mutually "
            "exclusive");
    }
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

std::size_t estimate_graph_driver_reserve(const GraphCaptureMemorySpec& spec) noexcept {
    if (!spec.enabled) { return 0U; }
    const std::size_t layers = std::max<std::size_t>(1U, spec.local_layers);
    const std::size_t per_full =
        align_up_sz(512U * kKiB + layers * (128U * kKiB), 256U * kKiB);
    const std::size_t per_zero_source =
        align_up_sz(256U * kKiB + layers * (64U * kKiB), 256U * kKiB);
    const std::size_t per_seg  = 256U * kKiB;
    const std::size_t per_head = 512U * kKiB;

    std::size_t total = 0U;
    total = saturating_add(total, static_cast<std::size_t>(spec.full_trunk_graphs) * per_full);
    total = saturating_add(
        total, static_cast<std::size_t>(spec.zero_source_trunk_graphs) * per_zero_source);
    total = saturating_add(total, static_cast<std::size_t>(spec.segmented_layer_graphs) * per_seg);
    total = saturating_add(total, static_cast<std::size_t>(spec.lightweight_head_graphs) * per_head);
    return align_up_sz(total, context::kChunkBytes);
}

std::size_t auto_device_safety_margin(std::size_t physical_device_bytes,
                                      bool shared_physical_memory) noexcept {
    const std::size_t raw     = physical_device_bytes / 64U;
    const std::size_t base    = std::clamp<std::size_t>(raw, 384U * kMiB, 768U * kMiB);
    // On unified-memory SoCs (e.g. DGX Spark GB10), host-side CUDA module/JIT mirrors, cuBLASLt
    // host caches, and SMMU/GPU page tables share the exact same physical DRAM as VRAM.
    const std::size_t total = shared_physical_memory ? saturating_add(base, 1280U * kMiB) : base;
    return align_up_sz(total, context::kChunkBytes);
}

std::size_t auto_host_os_reserve(std::size_t system_total_bytes) noexcept {
    if (system_total_bytes == 0U) { return 0U; }
    const std::size_t pct     = static_cast<std::size_t>(static_cast<double>(system_total_bytes) * 0.03);
    const std::size_t clamped = std::clamp<std::size_t>(pct, 2U * kGiB, 6U * kGiB);
    // Keep synthetic tiny-RAM environments (<8 GiB) viable without underflow.
    const std::size_t capped = std::min<std::size_t>(clamped, system_total_bytes / 4U);
    return align_up_sz(capped, context::kChunkBytes);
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
    std::ostringstream oss;
    oss << (shared_physical_memory ? "UMA" : "discrete")
        << " dev_total=" << fmt_mib(physical_device_total)
        << " ceiling=" << fmt_mib(device_ceiling_bytes)
        << " (init_avail=" << fmt_mib(initial_device_available) << ")"
        << " | Z1_w=" << fmt_mib(zone1_weights_device);
    if (zone1_expert_cache_device > 0U) {
        oss << " Z1_ec=" << fmt_mib(zone1_expert_cache_device);
    }
    oss << " Z2_ws=" << fmt_mib(zone2_workspace_device)
        << " Z2_aux=" << fmt_mib(zone2_aux_and_meta_device + zone2_backend_staging_dev);
    if (zone2_vision_output_device > 0U) {
        oss << " Z2_vis=" << fmt_mib(zone2_vision_output_device);
    }
    oss << " comm_retained=" << fmt_mib(comm_and_retained_device)
        << " Z3_dev=" << fmt_mib(zone3_device_bytes)
        << " | reserve(graph=" << fmt_mib(graph_driver_reserve_bytes)
        << ", safety=" << fmt_mib(safety_margin_bytes) << ")";
    if (post_warmup_reconciled) {
        oss << " | warmup_growth=" << fmt_signed_mib(warmup_driver_growth_dev)
            << " total_consumed=" << fmt_signed_mib(total_consumed_device)
            << " final_dev_avail=" << fmt_mib(final_device_available);
    }
    oss << " | host(local_ranks=" << local_ranks_on_node
        << ", os_res=" << fmt_mib(host_os_reserve_bytes)
        << ", media=" << fmt_mib(node_media_cache_bytes)
        << ", z3_host=" << fmt_mib(zone3_host_bytes)
        << ", pinned=" << fmt_mib(tracked_host_total()) << ")";
    return oss.str();
}

StartupMemoryPlanner::StartupMemoryPlanner(DeviceMemorySnapshot initial_snapshot,
                                           const MemoryPolicyConfig& policy,
                                           std::uint32_t local_ranks_on_node,
                                           bool owns_node_media_cache)
    : initial_(initial_snapshot), policy_(policy) {
    policy_.validate();
    const std::uint32_t n_local = std::max<std::uint32_t>(1U, local_ranks_on_node);

    report_.shared_physical_memory   = initial_.shared_physical_memory;
    report_.local_ranks_on_node      = n_local;
    report_.physical_device_total    = initial_.shared_physical_memory
                                           ? (initial_.system_total_bytes > 0U
                                                  ? initial_.system_total_bytes
                                                  : initial_.total_bytes)
                                           : initial_.total_bytes;
    report_.physical_host_total      = initial_.system_total_bytes;
    report_.initial_device_available = initial_.available_bytes();
    report_.initial_host_available   = initial_.system_available_bytes;
    report_.host_os_reserve_bytes    = (policy_.host_memory_reserve > 0U)
                                           ? policy_.host_memory_reserve
                                           : auto_host_os_reserve(initial_.system_total_bytes);
    report_.node_media_cache_bytes   = owns_node_media_cache ? policy_.media_cache_bytes : 0U;

    // Node-wide Host RAM budget divided fairly across local ranks on this host.
    const std::size_t node_host_reserved =
        saturating_add(report_.host_os_reserve_bytes, report_.node_media_cache_bytes);
    const std::size_t node_host_usable =
        saturating_sub(initial_.system_available_bytes, node_host_reserved);
    report_.per_rank_host_budget_bytes = node_host_usable / n_local;

    // Physical upper bound for this rank's Device memory consumption.
    const std::size_t phys_dev_cap =
        initial_.shared_physical_memory
            ? (saturating_sub(initial_.available_bytes(), node_host_reserved) / n_local)
            : initial_.available_bytes();

    // Requested process Device ceiling.
    std::size_t req_ceiling = phys_dev_cap;
    if (policy_.gpu_memory_budget > 0U) {
        req_ceiling = policy_.gpu_memory_budget;
    } else if (policy_.gpu_memory_utilization > 0.0) {
        req_ceiling = static_cast<std::size_t>(
            std::floor(static_cast<double>(report_.physical_device_total) *
                       policy_.gpu_memory_utilization));
    }
    report_.requested_device_ceiling = req_ceiling;
    if (req_ceiling > phys_dev_cap) {
        report_.device_ceiling_bytes       = phys_dev_cap;
        report_.ceiling_clamped_by_available = true;
    } else {
        report_.device_ceiling_bytes       = req_ceiling;
        report_.ceiling_clamped_by_available = false;
    }

    report_.safety_margin_bytes = auto_device_safety_margin(report_.physical_device_total, initial_.shared_physical_memory);
}

void StartupMemoryPlanner::record_device_alloc(MemoryAllocCategory cat, std::size_t bytes) noexcept {
    switch (cat) {
        case MemoryAllocCategory::Zone1Weights: report_.zone1_weights_device += bytes; break;
        case MemoryAllocCategory::Zone1ExpertCache: report_.zone1_expert_cache_device += bytes; break;
        case MemoryAllocCategory::Zone2Workspace: report_.zone2_workspace_device += bytes; break;
        case MemoryAllocCategory::Zone2AuxAndMeta: report_.zone2_aux_and_meta_device += bytes; break;
        case MemoryAllocCategory::Zone2VisionOutput:
            report_.zone2_vision_output_device += bytes;
            break;
        case MemoryAllocCategory::Zone2BackendStaging:
            report_.zone2_backend_staging_dev += bytes;
            break;
        case MemoryAllocCategory::Zone3ContextArena: report_.zone3_device_bytes = bytes; break;
    }
}

void StartupMemoryPlanner::record_host_alloc(MemoryAllocCategory cat, std::size_t bytes) noexcept {
    switch (cat) {
        case MemoryAllocCategory::Zone1Weights: report_.zone1_weights_host += bytes; break;
        case MemoryAllocCategory::Zone1ExpertCache: report_.zone1_expert_cache_host += bytes; break;
        case MemoryAllocCategory::Zone2AuxAndMeta: report_.zone2_aux_and_meta_host += bytes; break;
        case MemoryAllocCategory::Zone2BackendStaging:
            report_.zone2_backend_staging_host += bytes;
            break;
        case MemoryAllocCategory::Zone3ContextArena: report_.zone3_host_bytes = bytes; break;
        case MemoryAllocCategory::Zone2Workspace:
        case MemoryAllocCategory::Zone2VisionOutput: break;
    }
}

void StartupMemoryPlanner::validate_host_alloc(std::string_view label,
                                               std::size_t additional_bytes) const {
    const std::size_t projected = saturating_add(report_.tracked_host_total(), additional_bytes);
    if (projected > report_.per_rank_host_budget_bytes) {
        std::ostringstream oss;
        oss << "Host RAM budget exceeded for " << label << ": rank projected "
            << fmt_mib(projected) << " (tracked=" << fmt_mib(report_.tracked_host_total())
            << " + requested=" << fmt_mib(additional_bytes) << ") > per-rank fair share "
            << fmt_mib(report_.per_rank_host_budget_bytes)
            << " (local_ranks_on_node=" << report_.local_ranks_on_node
            << ", init_host_avail=" << fmt_mib(report_.initial_host_available)
            << ", host_os_reserve=" << fmt_mib(report_.host_os_reserve_bytes)
            << ", media_cache=" << fmt_mib(report_.node_media_cache_bytes) << ")";
        throw std::runtime_error(oss.str());
    }
}

std::size_t StartupMemoryPlanner::remaining_device_budget(
    DeviceMemorySnapshot current) const noexcept {
    const std::size_t consumed = static_cast<std::size_t>(
        std::max<std::int64_t>(0, device_memory_growth(initial_, current)));
    const std::size_t rem_ceiling = saturating_sub(report_.device_ceiling_bytes, consumed);

    std::size_t phys_avail = current.available_bytes();
    if (initial_.shared_physical_memory) {
        const std::size_t node_res =
            saturating_add(report_.host_os_reserve_bytes, report_.node_media_cache_bytes);
        phys_avail = saturating_sub(phys_avail, node_res);
    }
    return std::min(rem_ceiling, phys_avail);
}

std::size_t StartupMemoryPlanner::available_device_for_optional(
    DeviceMemorySnapshot current, std::size_t pending_fixed_device,
    const GraphCaptureMemorySpec& graph_spec, std::size_t min_zone3_device_bytes) const noexcept {
    const std::size_t rem        = remaining_device_budget(current);
    const std::size_t graph_res  = estimate_graph_driver_reserve(graph_spec);
    const std::size_t reserved   = saturating_add(
        saturating_add(pending_fixed_device, graph_res),
        saturating_add(report_.safety_margin_bytes, min_zone3_device_bytes));
    return saturating_sub(rem, reserved);
}

std::size_t StartupMemoryPlanner::plan_auto_expert_cache(
    DeviceMemorySnapshot current, std::size_t total_expert_payload_bytes,
    std::size_t pending_fixed_device, const GraphCaptureMemorySpec& graph_spec,
    std::size_t min_zone3_device_bytes) const {
    const std::size_t rem       = remaining_device_budget(current);
    const std::size_t graph_res = estimate_graph_driver_reserve(graph_spec);
    const std::size_t base_res =
        saturating_add(pending_fixed_device, saturating_add(graph_res, report_.safety_margin_bytes));
    if (rem <= saturating_add(base_res, min_zone3_device_bytes)) {
        throw std::runtime_error(
            "insufficient GPU memory for --expert-cache auto after weights, Zone 2, reserves, "
            "and minimum Zone 3 floor");
    }
    const std::size_t pool_after_base = rem - base_res;
    std::size_t z3_keep               = min_zone3_device_bytes;
    if (policy_.kv_cache_budget > 0U) {
        z3_keep = std::max(z3_keep, policy_.kv_cache_budget);
    } else {
        // Reserve at least 25% of remaining post-fixed VRAM for Zone 3 KV+State so context stays healthy.
        z3_keep = std::max(z3_keep, align_up_sz(pool_after_base / 4U, context::kChunkBytes));
    }
    if (pool_after_base <= z3_keep) {
        throw std::runtime_error(
            "insufficient GPU memory for --expert-cache auto while preserving Zone 3 budget (" +
            fmt_mib(z3_keep) + ")");
    }
    const std::size_t max_ec = pool_after_base - z3_keep;
    const std::size_t chosen = std::min(max_ec, total_expert_payload_bytes);
    return (chosen / 256U) * 256U;
}

Zone3PlanResult StartupMemoryPlanner::plan_zone3(DeviceMemorySnapshot pre_zone3,
                                                 const Zone3PlanRequest& req) {
    const std::size_t consumed = static_cast<std::size_t>(
        std::max<std::int64_t>(0, device_memory_growth(initial_, pre_zone3)));
    const std::size_t tracked_before = report_.tracked_device_total() - report_.zone3_device_bytes;
    const std::size_t retained       = saturating_sub(consumed, tracked_before);

    const std::size_t graph_res = estimate_graph_driver_reserve(req.graph_spec);
    const std::size_t safety    = report_.safety_margin_bytes;
    const std::size_t rem_dev   = remaining_device_budget(pre_zone3);
    const std::size_t post_req  = saturating_add(
        req.pending_backend_staging_device, saturating_add(graph_res, safety));

    const auto min_floor = std::max(req.min_zone3_device_bytes, context::kChunkBytes);
    if (post_req >= rem_dev) {
        const auto required =
            saturating_add(post_req, std::max(min_floor, policy_.kv_cache_budget));
        std::ostringstream oss;
        oss << "insufficient GPU memory for Zone 3 Context Arena: remaining_within_ceiling="
            << fmt_mib(rem_dev) << " <= post_zone3_required=" << fmt_mib(post_req)
            << " (backend_staging=" << fmt_mib(req.pending_backend_staging_device)
            << ", graph_reserve=" << fmt_mib(graph_res) << ", safety_margin=" << fmt_mib(safety)
            << ", deficit=" << required - rem_dev << " bytes including Zone 3); "
            << report_.format_summary();
        throw std::runtime_error(oss.str());
    }

    const std::size_t raw_zone3_dev = rem_dev - post_req;
    std::size_t target_zone3_dev    = raw_zone3_dev;
    if (policy_.kv_cache_budget > 0U) {
        if (policy_.kv_cache_budget > raw_zone3_dev) {
            std::ostringstream oss;
            oss << "--kv-cache-budget (" << fmt_mib(policy_.kv_cache_budget)
                << ") exceeds available Zone 3 GPU budget (" << fmt_mib(raw_zone3_dev)
                << ", graph_reserve=" << fmt_mib(graph_res)
                << ", deficit=" << policy_.kv_cache_budget - raw_zone3_dev
                << " bytes); reduce --kv-cache-budget or raise "
                   "--gpu-memory-utilization/--gpu-memory-budget";
            throw std::runtime_error(oss.str());
        }
        target_zone3_dev = policy_.kv_cache_budget;
    }

    const std::size_t aligned_dev = align_down_chunk(target_zone3_dev);
    if (aligned_dev < min_floor) {
        std::ostringstream oss;
        oss << "insufficient GPU memory for Zone 3 Context Arena: planned=" << fmt_mib(aligned_dev)
            << " < minimum_viable=" << fmt_mib(min_floor)
            << " (device_ceiling=" << fmt_mib(report_.device_ceiling_bytes)
            << ", fixed_consumed=" << fmt_mib(consumed) << ", graph_reserve=" << fmt_mib(graph_res)
            << ", safety_margin=" << fmt_mib(safety) << ", deficit=" << min_floor - aligned_dev
            << " bytes)";
        throw std::runtime_error(oss.str());
    }

    // Plan Zone 3 Host Tier-2 arena.
    std::size_t aligned_host = 0U;
    if (policy_.host_cache_auto || policy_.host_cache_budget > 0U) {
        if (initial_.shared_physical_memory) {
            throw std::invalid_argument(
                "--host-cache-budget is unsupported on unified-memory devices "
                "(shared_physical_memory=true); GPU and Host share physical DRAM");
        }
        const std::size_t used_host = saturating_add(
            report_.tracked_host_total() - report_.zone3_host_bytes,
            req.pending_backend_staging_host);
        const std::size_t rank_host_rem = saturating_sub(report_.per_rank_host_budget_bytes, used_host);
        const std::size_t node_res =
            saturating_add(report_.host_os_reserve_bytes, report_.node_media_cache_bytes);
        const std::size_t live_host_rem =
            saturating_sub(pre_zone3.system_available_bytes, node_res);
        const std::size_t max_safe_host = std::min(rank_host_rem, live_host_rem);

        if (policy_.host_cache_budget > 0U) {
            if (policy_.host_cache_budget < context::kChunkBytes * 2U) {
                throw std::invalid_argument(
                    "--host-cache-budget must be 0 (disabled) or at least 4 MiB");
            }
            if (policy_.host_cache_budget > max_safe_host) {
                std::ostringstream oss;
                oss << "--host-cache-budget (" << fmt_mib(policy_.host_cache_budget)
                    << "/rank x " << report_.local_ranks_on_node
                    << " local ranks) exceeds safe per-rank Host RAM budget ("
                    << fmt_mib(max_safe_host)
                    << "; host_os_reserve=" << fmt_mib(report_.host_os_reserve_bytes)
                    << ", host_fixed=" << fmt_mib(used_host) << ")";
                throw std::runtime_error(oss.str());
            }
            aligned_host = align_down_chunk(policy_.host_cache_budget);
        } else {
            // host_cache_auto: conservatively take min(50% safe per-rank host RAM, 2x Zone 3 Device).
            const std::size_t desired =
                std::min<std::size_t>(max_safe_host / 2U, saturating_add(aligned_dev, aligned_dev));
            aligned_host = align_down_chunk(desired);
            if (aligned_host < context::kChunkBytes * 2U) { aligned_host = 0U; }
        }
    }
    if (req.requires_host_direct && aligned_host < context::kChunkBytes * 2U) {
        throw std::runtime_error(
            "model ContextSchema contains HostDirect tracks but resolved Zone 3 host arena is 0 "
            "(enable --host-cache-budget <SZ|auto>)");
    }

    report_.pre_zone3_consumed_device  = consumed;
    report_.comm_and_retained_device   = retained;
    report_.graph_driver_reserve_bytes = graph_res;
    report_.zone3_device_bytes         = aligned_dev;
    report_.zone3_host_bytes           = aligned_host;

    Zone3PlanResult out{};
    out.device_bytes               = aligned_dev;
    out.host_bytes                 = aligned_host;
    out.graph_driver_reserve_bytes = graph_res;
    out.safety_margin_bytes        = safety;
    out.pre_zone3_consumed_device  = consumed;
    out.comm_and_retained_device   = retained;
    out.unallocated_tail_device    = saturating_sub(raw_zone3_dev, aligned_dev);
    return out;
}

void StartupMemoryPlanner::finalize_zone3(std::size_t synced_device_bytes,
                                          std::size_t synced_host_bytes,
                                          std::size_t min_zone3_device_bytes) {
    const std::size_t min_floor =
        std::max<std::size_t>(min_zone3_device_bytes, context::kChunkBytes);
    if (synced_device_bytes < min_floor) {
        throw std::runtime_error(
            "multi-rank synced Zone 3 GPU arena (" + fmt_mib(synced_device_bytes) +
            ") is below minimum viable floor (" + fmt_mib(min_floor) + ")");
    }
    report_.zone3_device_bytes = synced_device_bytes;
    report_.zone3_host_bytes   = synced_host_bytes;
}

void StartupMemoryPlanner::reconcile_post_warmup(DeviceMemorySnapshot post_zone3,
                                                 DeviceMemorySnapshot post_warmup) {
    report_.post_warmup_reconciled   = true;
    report_.warmup_driver_growth_dev = device_memory_growth(post_zone3, post_warmup);
    report_.total_consumed_device    = device_memory_growth(initial_, post_warmup);
    report_.final_device_available   = post_warmup.available_bytes();
    report_.final_host_available     = post_warmup.system_available_bytes;

    if (report_.total_consumed_device > 0 &&
        static_cast<std::size_t>(report_.total_consumed_device) > report_.device_ceiling_bytes) {
        report_.device_budget_overage =
            static_cast<std::size_t>(report_.total_consumed_device) - report_.device_ceiling_bytes;
    } else {
        report_.device_budget_overage = 0U;
    }

    if (post_warmup.system_available_bytes < report_.host_os_reserve_bytes) {
        report_.host_os_reserve_shortfall =
            report_.host_os_reserve_bytes - post_warmup.system_available_bytes;
    } else {
        report_.host_os_reserve_shortfall = 0U;
    }
    if (report_.graph_driver_reserve_bytes && report_.device_budget_overage) {
        throw std::runtime_error("post-warmup GPU budget exceeded after graph capture, deficit=" +
                                 std::to_string(report_.device_budget_overage) + " bytes; " +
                                 report_.format_summary());
    }
}

} // namespace ninfer
