#include "ninfer/model/remap.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::model {
namespace {

struct LayerHeadSpan {
    std::uint32_t layer_begin        = 0;
    std::uint32_t layer_end          = 0;
    std::uint32_t head_begin         = 0;
    std::uint32_t head_end           = 0;
    std::size_t bytes_per_layer_head = 0;
};

// Computes which logical (layers, kv_heads) a rank holds for a given stream placement.
LayerHeadSpan rank_span_for_stream(const ExecutionTopology& topo, RankId rank,
                                   const context::CompiledStreamLayout& stream,
                                   const StreamPlacementDesc& place) {
    const auto& id  = topo.rank(rank);
    const auto& rep = topo.replica(id.dp.rank);

    std::uint32_t l_begin = place.logical_layer_begin;
    std::uint32_t l_end   = place.logical_layer_end;
    if (l_end > l_begin && !rep.stage_layers.empty()) {
        const auto stage = rep.stage_layers.at(id.pp.rank);
        l_begin          = std::max(l_begin, stage.begin);
        l_end            = std::min(l_end, stage.end);
        if (l_begin >= l_end) return {};
    }

    std::uint32_t h_begin = 0;
    std::uint32_t h_end   = place.global_kv_heads;
    if (place.tp_sharded && id.tp.size > 1) {
        if ((place.global_kv_heads % id.tp.size) != 0) {
            throw std::invalid_argument("TopologyRemapCompiler kv_heads not divisible by tp_size");
        }
        const std::uint32_t per_rank = place.global_kv_heads / id.tp.size;
        h_begin                      = id.tp.rank * per_rank;
        h_end                        = h_begin + per_rank;
    }

    const std::uint32_t local_layers = l_end > l_begin ? (l_end - l_begin) : 1;
    const std::uint32_t local_heads  = h_end - h_begin;
    const std::size_t total_bytes    = stream.spec.record_bytes * stream.spec.slot_groups;
    const std::size_t denom          = static_cast<std::size_t>(local_layers) * local_heads;
    if (denom == 0 || (total_bytes % denom) != 0) {
        throw std::invalid_argument(
            "TopologyRemapCompiler stream bytes not evenly divisible by local layers * heads: " +
            stream.spec.name);
    }

    return {l_begin, l_end, h_begin, h_end, total_bytes / denom};
}

// Locates the (group, sub-offset) inside a stream's slot_groups for a local linear byte offset.
void append_group_slices(std::vector<RemapSlice>& out, RankId src_rank, RankId dst_rank,
                         const context::CompiledStreamLayout& src_stream,
                         const context::CompiledStreamLayout& dst_stream, std::uint64_t src_linear,
                         std::uint64_t dst_linear, std::size_t bytes) {
    const std::size_t src_rec = src_stream.spec.record_bytes;
    const std::size_t dst_rec = dst_stream.spec.record_bytes;
    std::size_t rem           = bytes;
    while (rem > 0) {
        const std::uint32_t sg   = static_cast<std::uint32_t>(src_linear / src_rec);
        const std::uint64_t soff = src_linear % src_rec;
        const std::uint32_t dg   = static_cast<std::uint32_t>(dst_linear / dst_rec);
        const std::uint64_t doff = dst_linear % dst_rec;
        const std::size_t chunk  = std::min({rem, src_rec - soff, dst_rec - doff});
        out.push_back(RemapSlice{
            src_rank,
            dst_rank,
            src_stream.stream_id,
            dst_stream.stream_id,
            sg,
            dg,
            soff,
            doff,
            chunk,
        });
        src_linear += chunk;
        dst_linear += chunk;
        rem -= chunk;
    }
}

} // namespace

std::span<const RemapSlice>
TopologyRemapPlan::paged_slices(RankId dst_rank, std::uint32_t logical_block_index) const {
    if (dst_rank >= dst_world_size()) {
        throw std::out_of_range("TopologyRemapPlan::paged_slices dst_rank out of range");
    }
    const std::size_t idx = static_cast<std::size_t>(dst_rank) * paged_cp_period_ +
                            (logical_block_index % paged_cp_period_);
    return paged_slices_[idx];
}

std::span<const RemapSlice> TopologyRemapPlan::fixed_slices(RankId dst_rank) const {
    if (dst_rank >= dst_world_size()) {
        throw std::out_of_range("TopologyRemapPlan::fixed_slices dst_rank out of range");
    }
    return fixed_slices_[dst_rank];
}

TopologyRemapPlan compile_topology_remap(const EndpointContextDesc& src,
                                         const EndpointContextDesc& dst) {
    if (src.placements.size() != src.schema.streams.size() ||
        dst.placements.size() != dst.schema.streams.size()) {
        throw std::invalid_argument(
            "compile_topology_remap placements size must match schema streams");
    }
    if (src.schema.block_tokens != dst.schema.block_tokens) {
        throw std::invalid_argument("compile_topology_remap block_tokens mismatch");
    }
    if (src.topology.replicas.empty() || dst.topology.replicas.empty()) {
        throw std::invalid_argument("compile_topology_remap requires non-empty replicas");
    }

    // Index source streams by name.
    std::unordered_map<std::string_view, std::uint32_t> src_by_name;
    for (const auto& s : src.schema.streams) src_by_name.emplace(s.spec.name, s.stream_id);

    const auto& src_rep0       = src.topology.replicas.front();
    const std::uint32_t src_cp = src.topology.config.cp_size;
    const std::uint32_t dst_cp = dst.topology.config.cp_size;

    TopologyRemapPlan plan;
    plan.block_tokens_    = dst.schema.block_tokens;
    plan.paged_cp_period_ = std::lcm(src_cp, dst_cp);
    plan.paged_slices_.resize(static_cast<std::size_t>(dst.topology.world_size()) *
                              plan.paged_cp_period_);
    plan.fixed_slices_.resize(dst.topology.world_size());

    for (const auto& dst_stream : dst.schema.streams) {
        // Skip WarmHint (Discardable) and ExactBoundedReplay streams cleanly.
        if (dst_stream.spec.persistence != context::Persistence::DurableCheckpoint) continue;

        const auto sit = src_by_name.find(dst_stream.spec.name);
        if (sit == src_by_name.end()) {
            throw std::invalid_argument("compile_topology_remap missing source stream: " +
                                        dst_stream.spec.name);
        }
        const auto& src_stream = src.schema.streams[sit->second];
        if (src_stream.spec.kind != dst_stream.spec.kind) {
            throw std::invalid_argument("compile_topology_remap stream kind mismatch: " +
                                        dst_stream.spec.name);
        }

        const auto& src_place = src.placements[src_stream.stream_id];
        const auto& dst_place = dst.placements[dst_stream.stream_id];
        if (src_place.global_kv_heads != dst_place.global_kv_heads) {
            throw std::invalid_argument("compile_topology_remap global_kv_heads mismatch: " +
                                        dst_stream.spec.name);
        }

        // For each destination rank, match every (layer, head) against replica 0 of source.
        for (RankId dst_rank = 0; dst_rank < dst.topology.world_size(); ++dst_rank) {
            const auto& dst_id = dst.topology.rank(dst_rank);
            const auto dst_span =
                rank_span_for_stream(dst.topology, dst_rank, dst_stream, dst_place);
            if (dst_span.bytes_per_layer_head == 0) continue;

            const std::uint32_t dst_layers = dst_span.layer_end > dst_span.layer_begin
                                                 ? (dst_span.layer_end - dst_span.layer_begin)
                                                 : 1;
            const std::uint32_t dst_heads  = dst_span.head_end - dst_span.head_begin;

            const auto compile_for_cp_phase = [&](std::uint32_t cp_phase,
                                                  std::vector<RemapSlice>& target_vec) {
                const std::uint32_t needed_src_cp = cp_phase % src_cp;
                std::size_t covered_units         = 0;

                for (std::uint32_t l_off = 0; l_off < dst_layers; ++l_off) {
                    const std::uint32_t logical_l = dst_span.layer_begin + l_off;
                    for (std::uint32_t h_off = 0; h_off < dst_heads; ++h_off) {
                        const std::uint32_t logical_h = dst_span.head_begin + h_off;
                        bool matched                  = false;

                        for (RankId src_rank : src_rep0.ranks) {
                            const auto& src_id = src.topology.rank(src_rank);
                            if (dst_stream.spec.kind == context::StreamKind::PagedHistory &&
                                src_id.cp.rank != needed_src_cp) {
                                continue;
                            }
                            if (dst_stream.spec.kind == context::StreamKind::FixedSlot &&
                                src_id.cp.rank != 0) {
                                continue;
                            }

                            const auto src_span =
                                rank_span_for_stream(src.topology, src_rank, src_stream, src_place);
                            if (src_span.bytes_per_layer_head == 0) continue;

                            const bool layer_ok = (dst_span.layer_end == dst_span.layer_begin &&
                                                   src_span.layer_end == src_span.layer_begin) ||
                                                  (logical_l >= src_span.layer_begin &&
                                                   logical_l < src_span.layer_end);
                            const bool head_ok =
                                logical_h >= src_span.head_begin && logical_h < src_span.head_end;
                            if (!layer_ok || !head_ok) continue;

                            if (src_span.bytes_per_layer_head != dst_span.bytes_per_layer_head) {
                                throw std::invalid_argument(
                                    "compile_topology_remap per-(layer,head) byte size mismatch: " +
                                    dst_stream.spec.name);
                            }

                            const std::uint32_t src_heads = src_span.head_end - src_span.head_begin;
                            const std::uint32_t sl_off = src_span.layer_end > src_span.layer_begin
                                                             ? (logical_l - src_span.layer_begin)
                                                             : 0;
                            const std::uint32_t sh_off = logical_h - src_span.head_begin;

                            const std::uint64_t src_linear =
                                (static_cast<std::uint64_t>(sl_off) * src_heads + sh_off) *
                                src_span.bytes_per_layer_head;
                            const std::uint64_t dst_linear =
                                (static_cast<std::uint64_t>(l_off) * dst_heads + h_off) *
                                dst_span.bytes_per_layer_head;

                            append_group_slices(target_vec, src_rank, dst_rank, src_stream,
                                                dst_stream, src_linear, dst_linear,
                                                dst_span.bytes_per_layer_head);
                            matched = true;
                            ++covered_units;
                            break;
                        }

                        if (!matched) {
                            throw std::invalid_argument(
                                "compile_topology_remap missing source coverage for stream: " +
                                dst_stream.spec.name);
                        }
                    }
                }

                if (covered_units != static_cast<std::size_t>(dst_layers) * dst_heads) {
                    throw std::logic_error("compile_topology_remap incomplete coverage");
                }
            };

            if (dst_stream.spec.kind == context::StreamKind::PagedHistory) {
                for (std::uint32_t phase = 0; phase < plan.paged_cp_period_; ++phase) {
                    if ((phase % dst_cp) != dst_id.cp.rank) continue;
                    compile_for_cp_phase(phase,
                                         plan.paged_slices_[static_cast<std::size_t>(dst_rank) *
                                                                plan.paged_cp_period_ +
                                                            phase]);
                }
            } else {
                compile_for_cp_phase(0, plan.fixed_slices_[dst_rank]);
            }
        }
    }

    // Coalesce adjacent slices targeting the same (src_rank, dst_rank, src_stream, dst_stream,
    // groups).
    const auto coalesce = [](std::vector<RemapSlice>& slices) {
        if (slices.size() < 2) return;
        std::vector<RemapSlice> merged;
        merged.reserve(slices.size());
        for (const auto& s : slices) {
            if (!merged.empty()) {
                auto& prev = merged.back();
                if (prev.src_rank == s.src_rank && prev.dst_rank == s.dst_rank &&
                    prev.src_stream == s.src_stream && prev.dst_stream == s.dst_stream &&
                    prev.src_group == s.src_group && prev.dst_group == s.dst_group &&
                    prev.src_offset + prev.bytes == s.src_offset &&
                    prev.dst_offset + prev.bytes == s.dst_offset) {
                    prev.bytes += s.bytes;
                    continue;
                }
            }
            merged.push_back(s);
        }
        slices = std::move(merged);
    };

    for (auto& vec : plan.paged_slices_) coalesce(vec);
    for (auto& vec : plan.fixed_slices_) coalesce(vec);
    return plan;
}

} // namespace ninfer::model
