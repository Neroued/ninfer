#include "common/memory_setup.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ninfer::models::common {
namespace {

constexpr std::size_t kMiB = std::size_t{1} << 20;

std::size_t align_up_chunk(std::size_t bytes) noexcept {
    const std::size_t mask = context::kChunkBytes - 1U;
    if (bytes > std::numeric_limits<std::size_t>::max() - mask) return bytes;
    return (bytes + mask) & ~mask;
}

std::uint32_t clamp_u32(std::uint64_t v) noexcept {
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(v, std::numeric_limits<std::uint32_t>::max()));
}

} // namespace

LocalNodeRankInfo compute_local_node_rank_info(const model::ExecutionTopology& topo,
                                               model::RankId rank) noexcept {
    LocalNodeRankInfo out{};
    const std::uint32_t world = topo.world_size();
    if (world <= 1U || rank >= world) { return out; }

    const std::uint32_t my_node = topo.rank(rank).locality.node_id;
    std::uint32_t count         = 0U;
    bool has_rank0              = false;
    for (std::uint32_t r = 0U; r < world; ++r) {
        if (topo.rank(r).locality.node_id == my_node) {
            ++count;
            if (r == 0U) { has_rank0 = true; }
        }
    }
    out.local_ranks_on_node = std::max<std::uint32_t>(1U, count);
    out.node_contains_rank0 = has_rank0;
    return out;
}

std::size_t compute_min_viable_zone3_bytes(const context::CompiledContextSchema& schema,
                                           std::size_t warmup_scratch_bytes) noexcept {
    // Structural floor: ContextStore must be able to instantiate every DeviceResident track pool
    // plus at least 2 StateImage slabs (active sequence + CoW/overlap slot) on hybrid/SSM models.
    std::size_t struct_min = 0U;
    for (const auto& tl : schema.paged_tracks) {
        if (tl.spec.residency == context::TrackResidency::DeviceResident) {
            struct_min += tl.slab_bytes;
        }
    }
    if (schema.state_image.has_value()) {
        struct_min += schema.state_image->slab_bytes * 2U;
    }
    const std::size_t warm_min = align_up_chunk(warmup_scratch_bytes);
    return std::max<std::size_t>({align_up_chunk(struct_min), warm_min, context::kChunkBytes});
}

void sync_zone3_budgets_across_ranks(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                     const model::ExecutionTopology& topo, model::RankId rank,
                                     std::size_t& zone3_device_bytes,
                                     std::size_t& zone3_host_bytes) {
    if (topo.world_size() <= 1U || !static_cast<bool>(exchange)) { return; }

    std::array<std::uint64_t, 2> local_vals{
        static_cast<std::uint64_t>(zone3_device_bytes),
        static_cast<std::uint64_t>(zone3_host_bytes),
    };
    std::vector<std::byte> payload(sizeof(local_vals));
    std::memcpy(payload.data(), local_vals.data(), sizeof(local_vals));

    constexpr model::GroupId kZone3SyncGroupId = 0xFFFFFFFEU;
    const auto all = exchange(kZone3SyncGroupId, topo.world_size(), rank, payload, 120000);

    std::uint64_t min_dev  = local_vals[0];
    std::uint64_t min_host = local_vals[1];
    for (const auto& b : all) {
        if (b.size() >= sizeof(local_vals)) {
            std::array<std::uint64_t, 2> peer{};
            std::memcpy(peer.data(), b.data(), sizeof(peer));
            min_dev  = std::min(min_dev, peer[0]);
            min_host = std::min(min_host, peer[1]);
        }
    }
    zone3_device_bytes = static_cast<std::size_t>(min_dev);
    zone3_host_bytes   = static_cast<std::size_t>(min_host);
}

std::string ContextCapacitySummary::format_capacity() const {
    std::ostringstream oss;
    oss << "zone3=" << (zone3_device_bytes / kMiB) << " MiB";
    if (zone3_host_bytes > 0U) {
        oss << ", host_zone3=" << (zone3_host_bytes / kMiB) << " MiB";
    }
    if (state_slab_bytes > 0U) {
        oss << " (unified: peak " << kv_capacity_tokens_peak << " KV tok or "
            << max_state_slots_peak << " states; " << kv_capacity_tokens_at_max_batch
            << " KV tok @ " << reference_active_states << " active states, state="
            << (state_slab_bytes / kMiB) << " MiB)";
    } else {
        oss << " (kv_cap=" << kv_capacity_tokens_peak << " tok)";
    }
    oss << ", max_ctx=" << effective_max_context_tokens;
    if (max_context_auto_clamped) { oss << " [auto-clamped to physical Zone 3]"; }
    return oss.str();
}

ContextCapacitySummary resolve_context_capacity_and_validate(
    const context::CompiledContextSchema& schema, std::size_t zone3_device_bytes,
    std::size_t zone3_host_bytes, std::uint32_t cp_size, std::uint32_t max_batch_size,
    std::uint32_t requested_max_context, std::uint32_t model_max_position_embeddings,
    std::uint32_t min_kv_tokens) {
    ContextCapacitySummary out{};
    out.zone3_device_bytes = zone3_device_bytes;
    out.zone3_host_bytes   = zone3_host_bytes;
    out.block_tokens       = std::max<std::uint32_t>(1U, schema.block_tokens);
    out.cp_size            = std::max<std::uint32_t>(1U, cp_size);

    std::size_t per_block = 0U;
    for (const auto& tl : schema.paged_tracks) {
        if (tl.spec.residency == context::TrackResidency::DeviceResident) {
            per_block += tl.stride_bytes;
        }
    }
    out.per_block_device_bytes = per_block;

    if (schema.state_image.has_value()) {
        out.state_slab_bytes = schema.state_image->slab_bytes;
        if (out.state_slab_bytes > 0U) {
            out.max_state_slots_peak = clamp_u32(zone3_device_bytes / out.state_slab_bytes);
        }
    }

    auto bytes_to_tokens = [&](std::size_t bytes) -> std::uint32_t {
        if (per_block == 0U) { return 0U; }
        const std::uint64_t blks = static_cast<std::uint64_t>(bytes / per_block);
        return clamp_u32(blks * out.block_tokens * out.cp_size);
    };

    out.kv_capacity_tokens_peak = bytes_to_tokens(zone3_device_bytes);

    // Single-sequence physical max context reserves 2 state slabs (active + CoW/overlap) on hybrid models.
    const std::size_t single_seq_state_bytes = out.state_slab_bytes * 2U;
    const std::size_t single_seq_kv_bytes =
        zone3_device_bytes > single_seq_state_bytes ? (zone3_device_bytes - single_seq_state_bytes)
                                                    : 0U;
    out.max_physical_context_tokens = bytes_to_tokens(single_seq_kv_bytes);

    // Reference KV capacity when min(max_batch_size, max_state_slots_peak / 2) sequences hold active states.
    if (out.state_slab_bytes > 0U) {
        const std::uint32_t ref_states =
            std::min<std::uint32_t>(std::max<std::uint32_t>(1U, max_batch_size),
                                    std::max<std::uint32_t>(1U, out.max_state_slots_peak / 2U));
        out.reference_active_states = ref_states;
        const std::size_t ref_state_bytes =
            static_cast<std::size_t>(ref_states) * out.state_slab_bytes;
        const std::size_t rem_bytes =
            zone3_device_bytes > ref_state_bytes ? (zone3_device_bytes - ref_state_bytes) : 0U;
        out.kv_capacity_tokens_at_max_batch = bytes_to_tokens(rem_bytes);
    } else {
        out.kv_capacity_tokens_at_max_batch = out.kv_capacity_tokens_peak;
    }

    // 1. Enforce --min-kv-tokens SLA guardrail (using single-sequence usable KV capacity on hybrid models).
    if (min_kv_tokens > 0U && out.max_physical_context_tokens < min_kv_tokens) {
        std::ostringstream oss;
        oss << "--min-kv-tokens (" << min_kv_tokens
            << ") cannot be satisfied by Zone 3 GPU arena (" << (zone3_device_bytes / kMiB)
            << " MiB; max usable KV capacity=" << out.max_physical_context_tokens
            << " tokens after active state reserve, peak=" << out.kv_capacity_tokens_peak
            << " tokens)";
        throw std::runtime_error(oss.str());
    }

    // 2. Align / validate --max-context against physical Zone 3 capacity.
    const std::uint32_t model_cap =
        model_max_position_embeddings > 0U ? model_max_position_embeddings : 131072U;
    if (requested_max_context > 0U) {
        if (per_block > 0U && requested_max_context > out.max_physical_context_tokens) {
            std::ostringstream oss;
            const std::uint64_t req_blks =
                (static_cast<std::uint64_t>(requested_max_context) +
                 static_cast<std::uint64_t>(out.block_tokens) * out.cp_size - 1U) /
                (static_cast<std::uint64_t>(out.block_tokens) * out.cp_size);
            const std::size_t req_bytes =
                static_cast<std::size_t>(req_blks) * per_block + single_seq_state_bytes;
            oss << "explicit --max-context (" << requested_max_context
                << ") exceeds physical Zone 3 single-sequence capacity ("
                << out.max_physical_context_tokens << " tokens; Zone 3="
                << (zone3_device_bytes / kMiB) << " MiB, need >= " << ((req_bytes + kMiB - 1U) / kMiB)
                << " MiB); reduce --max-context or increase GPU memory budget";
            throw std::runtime_error(oss.str());
        }
        out.effective_max_context_tokens = requested_max_context;
    } else {
        if (per_block > 0U) {
            const std::uint32_t raw_ctx = std::min(model_cap, out.max_physical_context_tokens);
            const std::uint32_t aligned =
                std::max<std::uint32_t>(out.block_tokens, (raw_ctx / out.block_tokens) * out.block_tokens);
            out.effective_max_context_tokens = aligned;
            out.max_context_auto_clamped     = (out.max_physical_context_tokens < model_cap);
        } else {
            out.effective_max_context_tokens = model_cap;
        }
    }

    return out;
}

} // namespace ninfer::models::common
