#include "common/memory_setup.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ninfer::models::common {
namespace {

constexpr model::GroupId kZone3SyncGroupId = 0xFFFFFFFEU;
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

    const auto& self        = topo.rank(rank);
    out.local_rank_index    = self.local_rank;
    out.node_contains_rank0 = topo.rank(0).locality.node_id == self.locality.node_id;
    out.local_ranks_on_node = 0;
    // Count node leaders in first-appearance order. Physical node IDs need not be dense.
    for (const auto& peer : topo.ranks) {
        if (peer.locality.node_id == self.locality.node_id) {
            ++out.local_ranks_on_node;
        } else if (!out.local_ranks_on_node && peer.local_rank == 0U) {
            ++out.node_ordinal;
        }
    }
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

namespace {

constexpr model::GroupId kNodePreSnapBarrierBase = 0x73000000U;
constexpr model::GroupId kNodeProposalBase       = 0x74000000U;

void append_le(std::vector<std::byte>& bytes, std::uint64_t value, unsigned width = 8U) {
    for (unsigned i = 0; i < width; ++i) {
        bytes.push_back(static_cast<std::byte>((value >> (8U * i)) & 0xffU));
    }
}

std::uint64_t take_le(std::span<const std::byte>& bytes, unsigned width = 8U) {
    if (bytes.size() < width) throw std::runtime_error("truncated memory planning message");
    std::uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i) {
        value |= std::to_integer<std::uint64_t>(bytes[i]) << (8U * i);
    }
    bytes = bytes.subspan(width);
    return value;
}

bool take_flag(std::span<const std::byte>& bytes) {
    const auto value = take_le(bytes, 1U);
    if (value > 1U) throw std::runtime_error("invalid memory proposal flag");
    return value != 0U;
}

} // namespace

std::vector<std::byte> encode_node_memory_proposal(const NodeRankMemoryProposal& p) {
    std::vector<std::byte> bytes;
    bytes.reserve(18U * 8U + 4U + 3U);
    append_le(bytes, p.device_pool_id);
    append_le(bytes, p.shared_physical_memory, 1U);
    append_le(bytes, p.page_table_overhead_ppm, 4U);
    append_le(bytes, p.device_available);
    append_le(bytes, p.host_available);
    append_le(bytes, p.device_headroom);
    append_le(bytes, p.host_headroom);
    append_le(bytes, p.runtime_init_reserve);
    append_le(bytes, p.node_media_cache);
    append_le(bytes, p.pending_device);
    append_le(bytes, p.pending_host);
    append_le(bytes, p.graph_reserve);
    append_le(bytes, p.measured_growth);
    append_le(bytes, p.tracked_device);
    append_le(bytes, p.tracked_host);
    append_le(bytes, p.shared_node_host);
    append_le(bytes, p.gpu_memory_budget);
    append_le(bytes, p.kv_cache_budget);
    append_le(bytes, p.min_zone3_device_bytes);
    append_le(bytes, p.host_cache_budget);
    append_le(bytes, p.host_cache_auto, 1U);
    append_le(bytes, p.requires_host_direct, 1U);
    return bytes;
}

NodeRankMemoryProposal decode_node_memory_proposal(std::span<const std::byte> bytes) {
    NodeRankMemoryProposal p{};
    p.device_pool_id          = take_le(bytes);
    p.shared_physical_memory  = take_flag(bytes);
    p.page_table_overhead_ppm = static_cast<std::uint32_t>(take_le(bytes, 4U));
    p.device_available        = take_le(bytes);
    p.host_available          = take_le(bytes);
    p.device_headroom         = take_le(bytes);
    p.host_headroom           = take_le(bytes);
    p.runtime_init_reserve    = take_le(bytes);
    p.node_media_cache        = take_le(bytes);
    p.pending_device          = take_le(bytes);
    p.pending_host            = take_le(bytes);
    p.graph_reserve           = take_le(bytes);
    p.measured_growth         = take_le(bytes);
    p.tracked_device          = take_le(bytes);
    p.tracked_host            = take_le(bytes);
    p.shared_node_host        = take_le(bytes);
    p.gpu_memory_budget       = take_le(bytes);
    p.kv_cache_budget         = take_le(bytes);
    p.min_zone3_device_bytes  = take_le(bytes);
    p.host_cache_budget       = take_le(bytes);
    p.host_cache_auto         = take_flag(bytes);
    p.requires_host_direct    = take_flag(bytes);
    if (!bytes.empty()) throw std::runtime_error("trailing bytes in memory proposal");
    return p;
}

Zone3PlanResult sync_node_pool_budgets(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                       const LocalNodeRankInfo& local,
                                       StartupMemoryPlanner& planner,
                                       const Zone3PlanRequest& request,
                                       const std::function<DeviceMemorySnapshot()>& sample) {
    if (local.local_ranks_on_node == 1U) return planner.plan_zone3(sample(), request);
    if (!exchange) throw std::invalid_argument("node memory planning requires endpoint exchange");
    const auto gather = [&](model::GroupId base, std::span<const std::byte> payload) {
        auto peers = exchange(base + local.node_ordinal, local.local_ranks_on_node,
                              local.local_rank_index, payload, 120000);
        if (peers.size() != local.local_ranks_on_node) {
            throw std::runtime_error("incomplete node memory exchange");
        }
        return peers;
    };
    const std::array<std::byte, 1> ready{std::byte{1}};
    gather(kNodePreSnapBarrierBase, ready);
    const auto proposal = planner.propose_zone3(sample(), request);
    const auto peers    = gather(kNodeProposalBase, encode_node_memory_proposal(proposal));
    std::vector<NodeRankMemoryProposal> ranks;
    ranks.reserve(peers.size());
    for (const auto& bytes : peers) ranks.push_back(decode_node_memory_proposal(bytes));
    return planner.plan_zone3(ranks, local.local_rank_index);
}

void sync_zone3_budgets_across_ranks(const model::ModelLoadOptions::EndpointExchangeFn& exchange,
                                     const model::ExecutionTopology& topo, model::RankId rank,
                                     std::size_t& zone3_device_bytes,
                                     std::size_t& zone3_host_bytes) {
    if (topo.world_size() <= 1U) return;
    if (!exchange) throw std::invalid_argument("Zone 3 synchronization requires endpoint exchange");
    std::vector<std::byte> payload;
    append_le(payload, zone3_device_bytes);
    append_le(payload, zone3_host_bytes);

    const auto all = exchange(kZone3SyncGroupId, topo.world_size(), rank, payload, 120000);
    if (all.size() != topo.world_size()) throw std::runtime_error("incomplete Zone 3 exchange");
    for (const auto& peer : all) {
        std::span<const std::byte> bytes{peer};
        zone3_device_bytes = std::min<std::size_t>(zone3_device_bytes, take_le(bytes));
        zone3_host_bytes   = std::min<std::size_t>(zone3_host_bytes, take_le(bytes));
    }
}

std::size_t calibrated_zone3_bytes(const model::ModelLoadOptions& config,
                                   const model::ExecutionTopology& topology, std::size_t current,
                                   std::size_t minimum, std::size_t deficit, bool rebalanced) {
    if (config.memory.kv_cache_budget || rebalanced) return current;
    // Every auto-sized rank participates, even when it has no local deficit.
    const auto world = topology.world_size();
    if (world > 1U) {
        std::vector<std::byte> payload;
        append_le(payload, deficit);
        append_le(payload, minimum);
        const auto peers =
            config.endpoint_exchange(kZone3SyncGroupId, world, config.rank, payload, 120000);
        if (peers.size() != world)
            throw std::runtime_error("incomplete Zone 3 calibration exchange");
        for (const auto& peer : peers) {
            std::span<const std::byte> bytes{peer};
            deficit = std::max<std::size_t>(deficit, take_le(bytes));
            minimum = std::max<std::size_t>(minimum, take_le(bytes));
        }
    }

    constexpr std::size_t margin = 64U * kMiB;
    if (deficit <= margin) return current;
    const auto size = current > deficit + margin ? (current - deficit - margin) /
                                                       context::kChunkBytes * context::kChunkBytes
                                                 : 0U;
    if (size < minimum) {
        throw std::runtime_error("warmup headroom deficit of " + std::to_string(deficit) +
                                 " bytes would shrink Zone 3 to " + std::to_string(size) +
                                 " bytes, below minimum " + std::to_string(minimum));
    }
    return size;
}

std::uint64_t total_planned_graphs(const GraphCaptureMemorySpec& spec) noexcept {
    return static_cast<std::uint64_t>(spec.full_trunk_graphs) + spec.segmented_layer_graphs +
           spec.lightweight_head_graphs + spec.zero_source_trunk_graphs;
}

namespace {

enum class GraphFamily { Qwen35, Qwen4 };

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
                                     model::NgramPlacement placement, bool owns_ple,
                                     bool extra_heads = true) {
    GraphCapturePlan plan{};
    plan.warmup_extra_heads         = extra_heads && !in.device.prefer_eager_light_heads;
    auto& spec              = plan.memory;
    const auto& cfg         = in.config;
    const auto& rank        = in.topology.rank(cfg.rank);
    const auto& domain      = in.topology.domain(in.topology.domain_of_rank(cfg.rank));
    const bool q35          = family == GraphFamily::Qwen35;
    const bool offload      = cfg.memory.offload_moe_requested();
    spec.local_layers       = in.local_layers;
    spec.min_graph_executable_bytes = in.device.min_graph_executable_bytes;
    spec.enabled            = cfg.enable_graph && (q35 || !offload);
    if (!spec.enabled) return plan;

    const bool pipeline = rank.pp.size > 1U;
    const bool coupled  = domain.coupled_ep || domain.coupled_vocab;
    const bool mtp      = cfg.speculative == model::SpeculativeKind::Mtp;
    const bool handoff =
        placement == model::NgramPlacement::Host || placement == model::NgramPlacement::Disk;
    const bool host = placement == model::NgramPlacement::Host;
    const std::uint32_t sampling_paths =
        in.device.prefer_eager_light_heads ? 0U : (extra_heads ? 2U : 1U);

    auto add_batch = [&](std::uint32_t bucket, std::uint32_t width) {
        const bool verify = width > 1U;
        const bool inline_ple = host && owns_ple && !verify && bucket <= kInlineHostMaxTokens;
        const bool fused =
            inline_ple && fuse_inline_ple_head(pipeline, coupled, in.owns_lm_head, in.device);
        plan.batches.push_back({bucket, width, false, false});
        if (fused) {
            plan.batches.push_back({bucket, width, true, false});
            // The masked pass also captures a shared body for deferred decisions and logprobs.
            spec.full_trunk_graphs += 3U;
            return;
        }
        if (offload) {
            if (rank.sp.size == 1U) spec.segmented_layer_graphs += in.local_layers;
        } else {
            spec.full_trunk_graphs += handoff && owns_ple && !inline_ple ? 2U : 1U;
        }
        if (in.owns_lm_head) spec.lightweight_head_graphs += sampling_paths;
        if (verify) {
            // Proposal also resolves the anchor on non-head stages. Offloaded MTP runs it eagerly.
            if (!(offload && mtp)) ++spec.lightweight_head_graphs;
            if (pipeline && !in.device.prefer_eager_light_heads) ++spec.lightweight_head_graphs;
        }

        // The decode backend can vary by layer. Only the full (B,W) key is
        // safe for every collective, including fixed-size gather/scatter.
        if (coupled && !offload) {
            plan.batches.push_back({bucket, width, false, true});
            ++spec.zero_source_trunk_graphs;
            if (!in.owns_lm_head) return;
            if (verify && mtp) ++spec.lightweight_head_graphs;
            if (domain.coupled_vocab && (!verify || q35)) {
                spec.lightweight_head_graphs += sampling_paths;
            } else if (verify && q35 && mtp && !in.device.prefer_eager_light_heads) {
                ++spec.lightweight_head_graphs;
            }
        }
    };
    for (const auto bucket : in.decode_buckets) {
        add_batch(bucket, 1U);
        if (cfg.speculative == model::SpeculativeKind::None) continue;
        for (const auto width : planned_spec_verify_widths(bucket, cfg.draft_tokens)) {
            add_batch(bucket, width);
        }
    }
    return plan;
}

std::vector<std::uint32_t>
select_batched_graph_buckets(const model::ModelLoadOptions& config,
                             const model::ExecutionTopology& topology, std::uint32_t local_layers,
                             const DeviceProperties& device, GraphFamily family,
                             model::NgramPlacement placement, bool has_ple) {
    if (family == GraphFamily::Qwen35 && config.memory.offload_moe_requested()) {
        return make_offload_graph_buckets(config.max_batch_size);
    }
    auto fine = make_fine_graph_buckets(config.max_batch_size);
    if (device.max_graph_executables == 0U || !config.enable_graph ||
        config.memory.offload_moe_requested()) {
        return fine;
    }
    // Evaluate worst-case rank (owns_lm_head = true) so all PP/TP/DP ranks pick identical buckets.
    // Tier 1: fine buckets + extra_heads=true; Tier 2: fine buckets + extra_heads=false.
    const GraphCaptureInputs probe_in{config, topology, local_layers, true, fine, device};
    if (total_planned_graphs(
            plan_batched_graphs(probe_in, family, placement, has_ple, true).memory) <=
        device.max_graph_executables) {
        return fine;
    }
    if (total_planned_graphs(
            plan_batched_graphs(probe_in, family, placement, has_ple, false).memory) <=
        device.max_graph_executables) {
        return fine;
    }
    // Tier 3/4: fall back to power-of-two buckets (extra_heads chosen in plan_*_graphs).
    return make_offload_graph_buckets(config.max_batch_size);
}

GraphCapturePlan plan_batched_with_budget(const GraphCaptureInputs& in, GraphFamily family,
                                          model::NgramPlacement placement, bool owns_ple) {
    auto plan = plan_batched_graphs(in, family, placement, owns_ple, true);
    if (in.device.max_graph_executables > 0U &&
        total_planned_graphs(plan.memory) > in.device.max_graph_executables) {
        plan = plan_batched_graphs(in, family, placement, owns_ple, false);
        cap_memory_spec_to_budget(plan.memory, in.device.max_graph_executables);
    }
    return plan;
}

} // namespace

std::uint32_t select_graph_verify_width(std::uint32_t req_width, std::uint32_t bucket,
                                        std::uint32_t max_draft_tokens) noexcept {
    if (req_width <= 1U) return 1U;
    const auto mid = 1U + max_draft_tokens / 2U;
    if (bucket <= 4U && max_draft_tokens >= 3U && req_width <= mid) return mid;
    return max_draft_tokens + 1U;
}

std::vector<std::uint32_t> planned_spec_verify_widths(std::uint32_t bucket,
                                                      std::uint32_t max_draft_tokens) {
    if (!max_draft_tokens) return {};
    const auto first = select_graph_verify_width(2U, bucket, max_draft_tokens);
    if (first == max_draft_tokens + 1U) return {first};
    return {first, max_draft_tokens + 1U};
}

std::vector<std::uint32_t> make_fine_graph_buckets(std::uint32_t max_batch) {
    std::vector<std::uint32_t> buckets;
    for (auto b : {1U, 2U, 4U, 6U, 8U, 12U, 16U, 24U, 32U, 40U, 48U, 56U, 64U}) {
        if (b < max_batch) buckets.push_back(b);
    }
    for (std::uint64_t base = 64U; base < max_batch; base *= 2U) {
        for (auto b : {base + base / 2U, base * 2U}) {
            if (b < max_batch) buckets.push_back(static_cast<std::uint32_t>(b));
        }
    }
    if (max_batch) buckets.push_back(max_batch);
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

std::vector<std::uint32_t> select_qwen35_graph_buckets(const model::ModelLoadOptions& config,
                                                       const model::ExecutionTopology& topology,
                                                       std::uint32_t local_layers,
                                                       const DeviceProperties& device) {
    return select_batched_graph_buckets(config, topology, local_layers, device, GraphFamily::Qwen35,
                                        model::NgramPlacement::Device, false);
}

std::vector<std::uint32_t> select_qwen4_graph_buckets(const model::ModelLoadOptions& config,
                                                      const model::ExecutionTopology& topology,
                                                      std::uint32_t local_layers,
                                                      const DeviceProperties& device,
                                                      model::NgramPlacement placement, bool has_ple) {
    return select_batched_graph_buckets(config, topology, local_layers, device, GraphFamily::Qwen4,
                                        placement, has_ple);
}

GraphCapturePlan plan_qwen35_graphs(const GraphCaptureInputs& in) {
    return plan_batched_with_budget(in, GraphFamily::Qwen35, model::NgramPlacement::Device, false);
}

GraphCapturePlan plan_qwen4_graphs(const GraphCaptureInputs& in, model::NgramPlacement placement,
                                   bool owns_ple) {
    return plan_batched_with_budget(in, GraphFamily::Qwen4, placement, owns_ple);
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
