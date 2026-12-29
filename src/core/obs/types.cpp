#include "ninfer/obs/types.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace ninfer::obs {
namespace {

// Bootstrap endpoints use little-endian scalars and length-prefixed strings.
// Visit fields in wire order once for both directions. No struct padding on the wire.
template <class Rank, class Visit>
void visit_inventory(Rank& r, Visit visit) {
    visit(r.rank);
    visit(r.local_rank);
    visit(r.node_id);
    visit(r.hostname);
    visit(r.device_id);
    visit(r.device_name);
    visit(r.compute_capability);
    visit(r.pci_bus_id);
    visit(r.numa_node);
    visit(r.unified_memory);
    visit(r.rdma_hca_count);
    visit(r.comm_backend);
    visit(r.coords.dp);
    visit(r.coords.pp);
    visit(r.coords.pcp);
    visit(r.coords.tp);
    visit(r.coords.dcp);
    visit(r.coords.kv_cp);
    visit(r.coords.sp);
    visit(r.coords.ep);
    visit(r.coords.etp);
    visit(r.coords.vocab_tp);
    visit(r.memory.device_total_bytes);
    visit(r.memory.device_ceiling_bytes);
    visit(r.memory.device_weights_bytes);
    visit(r.memory.device_expert_cache_bytes);
    visit(r.memory.device_workspace_bytes);
    visit(r.memory.device_aux_bytes);
    visit(r.memory.device_vision_pool_bytes);
    visit(r.memory.device_comm_retained_bytes);
    visit(r.memory.device_arena_bytes);
    visit(r.memory.device_warmup_growth_bytes);
    visit(r.memory.device_free_post_boot_bytes);
    visit(r.memory.host_total_bytes);
    visit(r.memory.host_arena_bytes);
    visit(r.memory.host_pinned_bytes);
    visit(r.memory.host_free_post_boot_bytes);
    visit(r.warmup_graphs_captured);
    visit(r.model_load_ms);
    visit(r.warmup_total_ms);
}

template <class T>
void append_scalar(std::vector<std::byte>& out, T value) {
    using Bits = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
    Bits bits  = std::bit_cast<Bits>(value);
    for (std::size_t i = 0; i < sizeof(T); ++i) {
        out.push_back(static_cast<std::byte>(bits & 0xffU));
        bits >>= 8;
    }
}

template <class T>
T read_scalar(std::span<const std::byte>& in) {
    if (in.size() < sizeof(T)) throw std::invalid_argument("Truncated rank inventory");
    using Bits = std::conditional_t<sizeof(T) == 8, std::uint64_t, std::uint32_t>;
    Bits bits  = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i) bits |= std::to_integer<Bits>(in[i]) << (8 * i);
    in = in.subspan(sizeof(T));
    return std::bit_cast<T>(bits);
}

double timing_percentile(std::span<const double> sorted_vals, double pct) noexcept {
    if (sorted_vals.empty()) { return 0.0; }
    if (sorted_vals.size() == 1U) { return sorted_vals[0]; }
    const double pos  = static_cast<double>(sorted_vals.size() - 1U) * (pct / 100.0);
    const auto lo     = static_cast<std::size_t>(std::floor(pos));
    const auto hi     = std::min(sorted_vals.size() - 1U, lo + 1U);
    const double frac = pos - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

TimingMetricStats compute_timing_stats(std::vector<double>& vals_ms) {
    TimingMetricStats out{};
    if (vals_ms.empty()) { return out; }
    double sum = 0.0;
    for (double v : vals_ms) { sum += v; }
    std::sort(vals_ms.begin(), vals_ms.end());
    out.mean_ms = sum / static_cast<double>(vals_ms.size());
    out.p50_ms  = timing_percentile(vals_ms, 50.0);
    out.p95_ms  = timing_percentile(vals_ms, 95.0);
    return out;
}

} // namespace

std::vector<std::byte> encode_rank_inventory(const RankInventory& inventory) {
    std::vector<std::byte> out;
    out.reserve(320);
    visit_inventory(inventory, [&](const auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::string>) {
            if (v.size() > UINT32_MAX) throw std::length_error("Rank inventory string too long");
            append_scalar(out, static_cast<std::uint32_t>(v.size()));
            auto bytes = std::as_bytes(std::span(v));
            out.insert(out.end(), bytes.begin(), bytes.end());
        } else if constexpr (std::is_same_v<T, bool>) {
            out.push_back(static_cast<std::byte>(v));
        } else
            append_scalar(out, v);
    });
    return out;
}

RankInventory decode_rank_inventory(std::span<const std::byte> data) {
    RankInventory out;
    visit_inventory(out, [&](auto& v) {
        using T = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<T, std::string>) {
            auto n = read_scalar<std::uint32_t>(data);
            if (n > data.size()) throw std::invalid_argument("Truncated rank inventory string");
            v.assign(reinterpret_cast<const char*>(data.data()), n);
            data = data.subspan(n);
        } else if constexpr (std::is_same_v<T, bool>) {
            if (data.empty() || data.front() > std::byte{1})
                throw std::invalid_argument("Invalid inventory flag");
            v    = data.front() != std::byte{};
            data = data.subspan(1);
        } else
            v = read_scalar<T>(data);
    });
    if (!data.empty()) throw std::invalid_argument("Trailing rank inventory bytes");
    return out;
}

void StepTimingBreakdown::merge_gpu_activity(const StepTimingBreakdown& other) noexcept {
    if (!other.gpu_active_ns) return;
    const auto low = other.min_gpu_active_ns ? other.min_gpu_active_ns : other.gpu_active_ns;
    if (!min_gpu_active_ns) min_gpu_active_ns = gpu_active_ns;
    min_gpu_active_ns = min_gpu_active_ns ? std::min(min_gpu_active_ns, low) : low;
    gpu_active_ns     = std::max(gpu_active_ns, other.gpu_active_ns);
}

StepTimingSummary summarize_step_timings(std::span<const StepCommitRecord> records,
                                         std::uint32_t required_batch) {
    StepTimingSummary out{};
    if (records.empty()) { return out; }

    const std::size_t cap = records.size();
    std::vector<double> cadence_ms;
    std::vector<double> gpu_active_ms, gpu_skew_ms;
    std::vector<double> host_bubble_ms;
    std::vector<double> poll_commit_ms;
    std::vector<double> schedule_prep_ms;
    std::vector<double> control_wire_ms;
    std::vector<double> stage_launch_ms;
    cadence_ms.reserve(cap);
    gpu_active_ms.reserve(cap);
    gpu_skew_ms.reserve(cap);
    host_bubble_ms.reserve(cap);
    poll_commit_ms.reserve(cap);
    schedule_prep_ms.reserve(cap);
    control_wire_ms.reserve(cap);
    stage_launch_ms.reserve(cap);

    bool has_prev                   = false;
    std::uint64_t prev_committed_ns = 0;

    for (const auto& rec : records) {
        if (required_batch > 0U) {
            if (rec.kind == StepKind::Prefill || rec.kind == StepKind::Mixed || !rec.pure_decode ||
                rec.preemption_occurred || rec.active_rows != required_batch) {
                has_prev = false;
                continue;
            }
        }
        if (!rec.timing.present) {
            has_prev = false;
            continue;
        }

        const std::uint64_t cadence_ns =
            (has_prev && !rec.preemption_occurred && rec.committed_ns >= prev_committed_ns)
                ? (rec.committed_ns - prev_committed_ns)
                : ((rec.committed_ns >= rec.submitted_ns) ? (rec.committed_ns - rec.submitted_ns)
                                                          : 0ULL);
        has_prev          = true;
        prev_committed_ns = rec.committed_ns;

        const std::uint64_t gpu_ns    = rec.timing.gpu_active_ns;
        const std::uint64_t bubble_ns = (cadence_ns > gpu_ns) ? (cadence_ns - gpu_ns) : 0ULL;

        out.total_cadence_ns += cadence_ns;
        out.total_gpu_active_ns += gpu_ns;

        cadence_ms.push_back(static_cast<double>(cadence_ns) / 1.0e6);
        const auto min_ns = rec.timing.min_gpu_active_ns;
        if (min_ns && gpu_ns >= min_ns)
            gpu_skew_ms.push_back(static_cast<double>(gpu_ns - min_ns) / 1.0e6);
        gpu_active_ms.push_back(static_cast<double>(gpu_ns) / 1.0e6);
        host_bubble_ms.push_back(static_cast<double>(bubble_ns) / 1.0e6);
        poll_commit_ms.push_back(static_cast<double>(rec.timing.poll_commit_ns) / 1.0e6);
        schedule_prep_ms.push_back(static_cast<double>(rec.timing.schedule_prep_ns) / 1.0e6);
        control_wire_ms.push_back(static_cast<double>(rec.timing.control_wire_ns) / 1.0e6);
        stage_launch_ms.push_back(static_cast<double>(rec.timing.stage_launch_ns) / 1.0e6);
    }

    if (cadence_ms.empty()) { return out; }

    out.samples       = static_cast<std::uint64_t>(cadence_ms.size());
    out.cadence       = compute_timing_stats(cadence_ms);
    out.gpu_skew      = compute_timing_stats(gpu_skew_ms);
    out.gpu_active    = compute_timing_stats(gpu_active_ms);
    out.host_bubble   = compute_timing_stats(host_bubble_ms);
    out.poll_commit   = compute_timing_stats(poll_commit_ms);
    out.schedule_prep = compute_timing_stats(schedule_prep_ms);
    out.control_wire  = compute_timing_stats(control_wire_ms);
    out.stage_launch  = compute_timing_stats(stage_launch_ms);
    if (out.total_cadence_ns > 0ULL) {
        out.gpu_utilization_pct = 100.0 * static_cast<double>(out.total_gpu_active_ns) /
                                  static_cast<double>(out.total_cadence_ns);
    }
    return out;
}

ContextSnapshot summarize_context(std::vector<ContextShardSnapshot> shards,
                                  double lifetime_max_pressure_ratio,
                                  double lifetime_max_host_pressure_ratio) {
    ContextSnapshot result;
    result.shards  = std::move(shards);
    auto aggregate = [&](ContextTierSnapshot ContextShardSnapshot::*tier,
                         ContextTierSnapshot& dst) {
        double worst = -1.0;
        for (const auto& shard : result.shards) {
            const auto& src = shard.*tier;
            if (worst < 0.0 || src.avail_tokens < dst.min_avail_tokens)
                dst.min_avail_tokens = src.avail_tokens;
            if (src.pressure_ratio() > worst) {
                dst.bottleneck_replica_id = shard.replica_id;
                worst                     = src.pressure_ratio();
            }
            dst.total_bytes += src.total_bytes;
            dst.usable_bytes += src.usable_bytes;
            dst.shared_free_chunk_bytes += src.shared_free_chunk_bytes;
            dst.allocated_slab_bytes += src.allocated_slab_bytes;
            dst.slab_free_bytes += src.slab_free_bytes;
            dst.live_bytes += src.live_bytes;
            dst.pinned_bytes += src.pinned_bytes;
            dst.evictable_bytes += src.evictable_bytes;
            dst.retiring_bytes += src.retiring_bytes;
            dst.quarantined_bytes += src.quarantined_bytes;
            dst.avail_bytes += src.avail_bytes;
            dst.avail_tokens += src.avail_tokens;
            dst.waterline_gap_bytes += src.waterline_gap_bytes;
            dst.host_direct_avail_bytes += src.host_direct_avail_bytes;
        }
    };
    aggregate(&ContextShardSnapshot::device, result.device);
    aggregate(&ContextShardSnapshot::host, result.host);
    result.device.lifetime_max_pressure_ratio =
        std::max(result.device.pressure_ratio(), lifetime_max_pressure_ratio);
    result.host.lifetime_max_pressure_ratio =
        std::max(result.host.pressure_ratio(), lifetime_max_host_pressure_ratio);
    return result;
}

std::string_view ingress_name(IngressKind kind) noexcept {
    switch (kind) {
    case IngressKind::Direct:
        return "direct";
    case IngressKind::MuxPrefill:
        return "mux_prefill";
    case IngressKind::MuxDecode:
        return "mux_decode";
    case IngressKind::MuxUnified:
        return "mux_unified";
    case IngressKind::Router:
        return "router";
    }
    return {};
}

std::string_view bounded_error_message(std::string_view message) noexcept {
    if (message.size() <= kMaxErrorMessageBytes) return message;
    auto n = kMaxErrorMessageBytes;
    while (n && (static_cast<unsigned char>(message[n]) & 0xc0U) == 0x80U) --n;
    return message.substr(0, n);
}

} // namespace ninfer::obs
