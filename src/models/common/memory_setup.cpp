#include "common/memory_setup.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <numeric>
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

std::size_t zone3_bytes_for_blocks(const context::CompiledContextSchema& schema,
                                   std::uint32_t blocks, std::uint32_t cp_size,
                                   std::uint32_t state_reserve_slabs) noexcept {
    std::size_t bytes =
        schema.state_image ? schema.state_image->slab_bytes * state_reserve_slabs : 0U;
    for (const auto& track : schema.paged_tracks) {
        if (track.spec.residency != context::TrackResidency::DeviceResident) continue;
        const auto window = track.spec.sliding_window_blocks;
        const auto live   = window ? std::min(blocks, window) : blocks;
        // Round-robin ownership puts ceil(live / cp_size) blocks on the busiest rank.
        const auto local = (std::size_t{live} + cp_size - 1U) / cp_size;
        bytes += ((local + track.slots_per_slab - 1U) / track.slots_per_slab) * track.slab_bytes;
    }
    return bytes;
}

std::uint32_t max_feasible_blocks(std::size_t device_arena_bytes,
                                  const context::CompiledContextSchema& schema,
                                  std::uint32_t cp_size,
                                  std::uint32_t state_reserve_slabs) noexcept {
    // Demand is a staircase, possibly flat beyond the last bounded window.
    std::uint32_t lo = 0;
    std::uint32_t hi = std::numeric_limits<std::uint32_t>::max();
    while (lo < hi) {
        const auto blocks = std::midpoint(hi, lo);
        if (zone3_bytes_for_blocks(schema, blocks, cp_size, state_reserve_slabs) <=
            device_arena_bytes) {
            lo = blocks;
        } else {
            hi = blocks - 1U;
        }
    }
    return lo;
}

std::size_t compute_min_viable_zone3_bytes(const context::CompiledContextSchema& schema,
                                           std::size_t warmup_scratch_bytes) noexcept {
    const auto floor = zone3_bytes_for_blocks(schema, 1U, 1U, kSingleSequenceStateSlabs);
    return std::max({floor, align_up_chunk(warmup_scratch_bytes), context::kChunkBytes});
}

std::size_t requested_zone3_bytes(const context::CompiledContextSchema& schema,
                                  std::uint32_t cp_size,
                                  const model::ModelLoadOptions& config) noexcept {
    if (config.memory.kv_cache_budget) return config.memory.kv_cache_budget;
    const auto tokens = std::max(config.memory.min_kv_tokens, config.max_context_tokens);
    if (!tokens || !schema.block_tokens) return 0U;
    return zone3_bytes_for_blocks(schema, 1U + (tokens - 1U) / schema.block_tokens, cp_size,
                                  kSingleSequenceStateSlabs);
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

namespace {

enum class GraphFamily { Qwen35, Qwen4 };

std::uint64_t total_planned_graphs(const GraphCaptureMemorySpec& spec) noexcept {
    return static_cast<std::uint64_t>(spec.full_trunk_graphs) + spec.segmented_layer_graphs +
           spec.lightweight_head_graphs + spec.zero_source_trunk_graphs;
}

void cap_memory_spec_to_budget(GraphCaptureMemorySpec& spec, std::uint32_t budget) noexcept {
    if (budget == 0U) { return; }
    std::uint64_t total = total_planned_graphs(spec);
    if (total <= budget) { return; }
    std::uint64_t excess = total - budget;
    auto trim = [&](std::uint32_t& field) {
        const std::uint64_t cut = std::min<std::uint64_t>(field, excess);
        field -= static_cast<std::uint32_t>(cut);
        excess -= cut;
    };
    trim(spec.zero_source_trunk_graphs);
    trim(spec.lightweight_head_graphs);
    trim(spec.full_trunk_graphs);
    trim(spec.segmented_layer_graphs);
}

GraphCapturePlan plan_batched_graphs(const GraphCaptureInputs& in, GraphFamily family,
                                     model::PlePlacement placement, bool owns_ple,
                                     std::uint32_t upload_slots, bool extra_heads = true) {
    GraphCapturePlan plan{};
    plan.warmup_extra_heads = extra_heads;
    auto& spec              = plan.memory;
    const auto& cfg         = in.config;
    const auto& rank        = in.topology.rank(cfg.rank);
    const auto& domain      = in.topology.domain(in.topology.domain_of_rank(cfg.rank));
    const bool q35          = family == GraphFamily::Qwen35;
    const bool offload      = cfg.memory.offload_moe_requested();
    spec.local_layers       = in.local_layers;
    spec.enabled            = cfg.enable_graph && (q35 || !offload);
    if (!spec.enabled) return plan;

    const bool pipeline = rank.pp.size > 1U;
    const bool coupled  = domain.coupled_ep || domain.coupled_vocab;
    const bool mtp      = cfg.speculative == model::SpeculativeKind::Mtp;
    const bool handoff =
        placement == model::PlePlacement::Host || placement == model::PlePlacement::Disk;
    const bool host                   = placement == model::PlePlacement::Host;
    const auto slots                  = handoff ? upload_slots : 1U;
    const std::uint32_t sampling_paths = extra_heads ? 3U : 1U; // greedy [, masked, logprobs]

    auto add_batch = [&](std::uint32_t bucket, std::uint32_t width) {
        const bool verify = width > 1U;
        // All PP stages must run the same passes. Only the PLE stage owns slot-specific keys.
        // Host decode can consume immediately (unified body), or resume after an async upload.
        if (host && !verify) {
            for (std::uint32_t i = 0; i < slots; ++i) {
                plan.batches.push_back({bucket, width, false, false});
            }
            if (owns_ple) {
                spec.full_trunk_graphs += slots;
                // Two fused-head bodies per upload slot, in addition to the shared body.
                if (!pipeline && !coupled && in.owns_lm_head) spec.full_trunk_graphs += 2U * slots;
            }
        }
        // PP verify has two fold keys (with and without token counting). Extra head
        // captures stop before the backward broadcast, so warm both folds explicitly.
        const auto passes = std::max(slots, pipeline && verify ? 2U : 1U);
        for (std::uint32_t i = 0; i < passes; ++i) {
            plan.batches.push_back({bucket, width, host && !verify, pipeline && verify && i == 1U});
        }

        if (offload) {
            if (rank.sp.size == 1U) spec.segmented_layer_graphs += in.local_layers;
        } else {
            // Handoff retains one prefix and one suffix per slot, sharing the proposal and heads.
            spec.full_trunk_graphs += handoff && owns_ple ? 1U + slots : 1U;
        }
        if (in.owns_lm_head) spec.lightweight_head_graphs += sampling_paths;
        if (verify) {
            // Proposal also resolves the anchor on non-head stages. Offloaded MTP runs it eagerly.
            if (!(offload && mtp)) ++spec.lightweight_head_graphs;
            if (pipeline) spec.lightweight_head_graphs += 2U;
        }

        // Coupled replicas can be idle independently. Reserve these lazy ZeroSource
        // phases even though warmup issues live work to every replica.
        if (coupled) {
            if (!offload) ++spec.zero_source_trunk_graphs;
            if (!in.owns_lm_head) return;
            if (!verify) {
                if (domain.coupled_vocab) spec.lightweight_head_graphs += sampling_paths;
            } else if (mtp && !offload) {
                ++spec.lightweight_head_graphs;
                if (q35) spec.lightweight_head_graphs += domain.coupled_vocab ? sampling_paths : 1U;
            }
        }
    };
    for (const auto bucket : in.decode_buckets) {
        add_batch(bucket, 1U);
        if (cfg.speculative == model::SpeculativeKind::None) continue;
        // Only Qwen4 DFlash pads truncated drafts back to the maximum graph width.
        const auto first = !q35 && !mtp ? cfg.draft_tokens : 1U;
        for (auto draft = first; draft <= cfg.draft_tokens; ++draft) {
            add_batch(bucket, draft + 1U);
        }
    }
    return plan;
}

} // namespace

GraphCapturePlan plan_qwen35_graphs_impl(const GraphCaptureInputs& in,
                                         std::span<const std::uint32_t> ragged_buckets,
                                         bool has_vision, bool extra_heads) {
    auto plan = plan_batched_graphs(in, GraphFamily::Qwen35, model::PlePlacement::Device, false, 0U,
                                    extra_heads);
    const auto& domain = in.topology.domain(in.topology.domain_of_rank(in.config.rank));
    if (plan.memory.enabled && !in.config.memory.offload_moe_requested() &&
        in.topology.rank(in.config.rank).adp.size == 1U && !domain.coupled_ep &&
        !domain.coupled_vocab) {
        // Prefill buckets round up the total across all packed rows. Keep the first
        // bucket large enough for the explicit batch limit, even if only partly filled.
        if (in.config.max_context_tokens) {
            const auto max_tokens =
                std::uint64_t{in.config.max_context_tokens} * in.config.max_batch_size;
            const auto last = std::ranges::lower_bound(ragged_buckets, max_tokens);
            if (last != ragged_buckets.end()) {
                ragged_buckets = ragged_buckets.first(last - ragged_buckets.begin() + 1U);
            }
        }
        for (auto it = ragged_buckets.rbegin(); it != ragged_buckets.rend(); ++it) {
            plan.ragged.push_back({*it, false});
            if (has_vision) plan.ragged.push_back({*it, true});
        }
        plan.memory.full_trunk_graphs += static_cast<std::uint32_t>(plan.ragged.size());
    }
    return plan;
}

std::vector<std::uint32_t> make_fine_graph_buckets(std::uint32_t max_batch) {
    std::vector<std::uint32_t> buckets;
    if (max_batch == 0U) { return buckets; }
    const std::uint32_t exact_hi = std::min<std::uint32_t>(8U, max_batch);
    for (std::uint32_t b = 1U; b <= exact_hi; ++b) {
        buckets.push_back(b);
    }
    std::uint32_t base = 8U;
    while (base < max_batch) {
        const std::uint32_t step = base / 4U;
        for (std::uint32_t k = 1U; k <= 4U; ++k) {
            const std::uint32_t v = base + k * step;
            if (v <= max_batch) { buckets.push_back(v); }
        }
        base *= 2U;
    }
    if (buckets.empty() || buckets.back() < max_batch) {
        buckets.push_back(max_batch);
    }
    return buckets;
}

std::vector<std::uint32_t> make_offload_graph_buckets(std::uint32_t max_batch) {
    std::vector<std::uint32_t> buckets;
    if (max_batch == 0U) { return buckets; }
    for (std::uint32_t b = 1U; b <= max_batch; b <<= 1U) {
        buckets.push_back(b);
        if (b > (UINT32_MAX >> 1U)) { break; }
    }
    if (buckets.empty() || buckets.back() < max_batch) {
        buckets.push_back(max_batch);
    }
    return buckets;
}

std::vector<std::uint32_t> make_ragged_token_buckets(std::uint32_t max_prefill_tokens) {
    constexpr std::array<std::uint32_t, 5> kBase{64U, 128U, 256U, 512U, 1024U};
    std::vector<std::uint32_t> out;
    for (const std::uint32_t b : kBase) {
        if (b <= max_prefill_tokens) { out.push_back(b); }
    }
    return out;
}

std::uint32_t select_ragged_token_bucket(std::uint32_t tokens,
                                         std::uint32_t max_prefill_tokens) noexcept {
    if (tokens == 0U || tokens > 1024U) { return 0U; }
    constexpr std::array<std::uint32_t, 5> kBase{64U, 128U, 256U, 512U, 1024U};
    for (const std::uint32_t b : kBase) {
        if (b >= tokens && b <= max_prefill_tokens) { return b; }
    }
    return 0U;
}

std::vector<std::uint32_t> select_qwen35_graph_buckets(
    const model::ModelLoadOptions& config, const model::ExecutionTopology& topology,
    std::uint32_t local_layers, std::uint32_t max_graph_executables,
    std::span<const std::uint32_t> ragged_buckets, bool has_vision) {
    if (config.memory.offload_moe_requested()) {
        return make_offload_graph_buckets(config.max_batch_size);
    }
    auto fine = make_fine_graph_buckets(config.max_batch_size);
    if (max_graph_executables == 0U || !config.enable_graph) { return fine; }
    // Evaluate worst-case rank (owns_lm_head = true) so all PP/TP/DP ranks pick identical buckets.
    const auto probe = plan_qwen35_graphs_impl(
        {config, topology, local_layers, true, fine, 0U}, ragged_buckets, has_vision, true);
    if (total_planned_graphs(probe.memory) <= max_graph_executables) { return fine; }
    return make_offload_graph_buckets(config.max_batch_size);
}

std::vector<std::uint32_t> select_qwen4_graph_buckets(
    const model::ModelLoadOptions& config, const model::ExecutionTopology& topology,
    std::uint32_t local_layers, std::uint32_t max_graph_executables,
    model::PlePlacement placement, bool has_ple, std::uint32_t upload_slots) {
    auto fine = make_fine_graph_buckets(config.max_batch_size);
    if (max_graph_executables == 0U || !config.enable_graph ||
        config.memory.offload_moe_requested()) {
        return fine;
    }
    const auto probe = plan_batched_graphs(
        {config, topology, local_layers, true, fine, 0U}, GraphFamily::Qwen4, placement, has_ple,
        upload_slots, true);
    if (total_planned_graphs(probe.memory) <= max_graph_executables) { return fine; }
    return make_offload_graph_buckets(config.max_batch_size);
}

GraphCapturePlan plan_qwen35_graphs(const GraphCaptureInputs& in,
                                    std::span<const std::uint32_t> ragged_buckets,
                                    bool has_vision) {
    auto plan = plan_qwen35_graphs_impl(in, ragged_buckets, has_vision, true);
    if (in.max_graph_executables > 0U &&
        total_planned_graphs(plan.memory) > in.max_graph_executables) {
        plan = plan_qwen35_graphs_impl(in, ragged_buckets, has_vision, false);
        cap_memory_spec_to_budget(plan.memory, in.max_graph_executables);
    }
    return plan;
}

GraphCapturePlan plan_qwen4_graphs(const GraphCaptureInputs& in, model::PlePlacement placement,
                                   bool owns_ple, std::uint32_t upload_slots) {
    auto plan = plan_batched_graphs(in, GraphFamily::Qwen4, placement, owns_ple, upload_slots, true);
    if (in.max_graph_executables > 0U &&
        total_planned_graphs(plan.memory) > in.max_graph_executables) {
        plan =
            plan_batched_graphs(in, GraphFamily::Qwen4, placement, owns_ple, upload_slots, false);
        cap_memory_spec_to_budget(plan.memory, in.max_graph_executables);
    }
    return plan;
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

    const bool has_kv = schema.device_paged_bytes_per_block > 0U;
    auto capacity     = [&](std::uint32_t states) {
        if (!has_kv) return 0U;
        const auto blocks = max_feasible_blocks(zone3_device_bytes, schema, out.cp_size, states);
        return clamp_u32(std::uint64_t{blocks} * out.block_tokens);
    };

    out.kv_capacity_tokens_peak = capacity(0U);
    if (schema.state_image) {
        out.state_slab_bytes     = schema.state_image->slab_bytes;
        out.max_state_slots_peak = clamp_u32(zone3_device_bytes / out.state_slab_bytes);
        out.reference_active_states =
            std::min(std::max(1U, max_batch_size), std::max(1U, out.max_state_slots_peak / 2U));
        out.kv_capacity_tokens_at_max_batch = capacity(out.reference_active_states);
        out.max_physical_context_tokens     = capacity(kSingleSequenceStateSlabs);
    } else {
        out.kv_capacity_tokens_at_max_batch = out.kv_capacity_tokens_peak;
        out.max_physical_context_tokens     = out.kv_capacity_tokens_peak;
    }

    auto require_tokens = [&](const char* option, std::uint32_t tokens) {
        if (tokens <= out.max_physical_context_tokens) return;
        if (!has_kv) {
            throw std::runtime_error(std::string(option) + " requires device-resident KV tracks");
        }
        const auto blocks = 1U + (tokens - 1U) / out.block_tokens;
        const auto needed =
            zone3_bytes_for_blocks(schema, blocks, out.cp_size, kSingleSequenceStateSlabs);
        std::ostringstream oss;
        oss << option << " (" << tokens << ") exceeds physical Zone 3 capacity ("
            << out.max_physical_context_tokens << " tokens, arena=" << zone3_device_bytes / kMiB
            << " MiB, need " << needed / kMiB
            << " MiB including state reserve, deficit=" << needed - zone3_device_bytes << " bytes)";
        throw std::runtime_error(oss.str());
    };
    require_tokens("--min-kv-tokens", min_kv_tokens);
    if (requested_max_context > 0U) {
        if (has_kv) require_tokens("--max-context", requested_max_context);
        out.effective_max_context_tokens = requested_max_context;
    } else {
        const auto model_cap =
            model_max_position_embeddings ? model_max_position_embeddings : 131072U;
        out.max_context_auto_clamped = has_kv && out.max_physical_context_tokens < model_cap;
        const auto limit =
            out.max_context_auto_clamped ? out.max_physical_context_tokens : model_cap;
        out.effective_max_context_tokens =
            has_kv && limit >= out.block_tokens ? limit - limit % out.block_tokens : limit;
    }
    return out;
}

} // namespace ninfer::models::common
