#include "ninfer/model/remap.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::model {
namespace {

struct LayerHeadSpan {
    bool model_wide = false;
    std::vector<std::uint32_t> logical_layers;
    std::uint32_t head_begin         = 0;
    std::uint32_t head_end           = 0;
    std::uint32_t plane_count        = 1;
    StreamPlaneLayout plane_layout   = StreamPlaneLayout::Interleaved;
    std::size_t bytes_per_unit       = 0; // bytes per (plane, layer, head)
    bool canonical_head_owner        = true;
};

std::uint64_t unit_linear_offset(const LayerHeadSpan& span, std::uint32_t plane,
                                 std::uint32_t layer_off, std::uint32_t head_off) noexcept {
    const std::uint64_t n_layers = span.model_wide ? 1ULL : span.logical_layers.size();
    const std::uint64_t n_heads  = span.head_end - span.head_begin;
    std::uint64_t unit_index     = 0;
    switch (span.plane_layout) {
    case StreamPlaneLayout::Interleaved:
    case StreamPlaneLayout::PlaneMajor:
        unit_index = (static_cast<std::uint64_t>(plane) * n_layers + layer_off) * n_heads + head_off;
        break;
    case StreamPlaneLayout::LayerPlaneHead:
        unit_index = (static_cast<std::uint64_t>(layer_off) * span.plane_count + plane) * n_heads +
                     head_off;
        break;
    }
    return unit_index * span.bytes_per_unit;
}

LayerHeadSpan rank_span_for_stream(const ExecutionTopology& topo, RankId rank,
                                   const context::CompiledStreamLayout& stream,
                                   const StreamPlacementDesc& place) {
    if (place.plane_count == 0) {
        throw std::invalid_argument("TopologyRemapCompiler plane_count must be positive: " +
                                    stream.spec.name);
    }
    if (place.global_kv_heads == 0) {
        throw std::invalid_argument("TopologyRemapCompiler global_kv_heads must be positive: " +
                                    stream.spec.name);
    }

    const auto& id  = topo.rank(rank);
    const auto& rep = topo.replica(id.dp.rank);

    LayerHeadSpan span;
    span.plane_count  = place.plane_count;
    span.plane_layout = place.plane_layout;

    // Resolve logical layers owned by this PP stage (supports both contiguous and interleaved).
    if (!place.logical_layers.empty()) {
        for (std::size_t i = 1; i < place.logical_layers.size(); ++i) {
            if (place.logical_layers[i] <= place.logical_layers[i - 1]) {
                throw std::invalid_argument(
                    "TopologyRemapCompiler logical_layers must be strictly increasing: " +
                    stream.spec.name);
            }
        }
        if (rep.stage_layers.empty()) {
            span.logical_layers = place.logical_layers;
        } else {
            const auto stage = rep.stage_layers.at(id.pp.rank);
            for (std::uint32_t l : place.logical_layers) {
                if (stage.contains(l)) span.logical_layers.push_back(l);
            }
            if (span.logical_layers.empty()) return {};
        }
    } else if (place.logical_layer_end > place.logical_layer_begin) {
        std::uint32_t l_begin = place.logical_layer_begin;
        std::uint32_t l_end   = place.logical_layer_end;
        if (!rep.stage_layers.empty()) {
            const auto stage = rep.stage_layers.at(id.pp.rank);
            l_begin          = std::max(l_begin, stage.begin);
            l_end            = std::min(l_end, stage.end);
            if (l_begin >= l_end) return {};
        }
        span.logical_layers.reserve(l_end - l_begin);
        for (std::uint32_t l = l_begin; l < l_end; ++l) span.logical_layers.push_back(l);
    } else {
        span.model_wide = true;
    }

    // Resolve TP heads, including GQA replication when tp_size > global_kv_heads.
    std::uint32_t h_begin = 0;
    std::uint32_t h_end   = place.global_kv_heads;
    bool canonical        = true;
    if (place.tp_sharded && id.tp.size > 1) {
        if (place.global_kv_heads >= id.tp.size) {
            if ((place.global_kv_heads % id.tp.size) != 0) {
                throw std::invalid_argument(
                    "TopologyRemapCompiler kv_heads not divisible by tp_size: " +
                    stream.spec.name);
            }
            const std::uint32_t per_rank = place.global_kv_heads / id.tp.size;
            h_begin                      = id.tp.rank * per_rank;
            h_end                        = h_begin + per_rank;
        } else {
            if ((id.tp.size % place.global_kv_heads) != 0) {
                throw std::invalid_argument(
                    "TopologyRemapCompiler tp_size not divisible by kv_heads for GQA replication: " +
                    stream.spec.name);
            }
            const std::uint32_t rep_factor = id.tp.size / place.global_kv_heads;
            const std::uint32_t owned_head = id.tp.rank / rep_factor;
            h_begin                        = owned_head;
            h_end                          = owned_head + 1;
            canonical                      = (id.tp.rank % rep_factor) == 0;
        }
    }
    span.head_begin           = h_begin;
    span.head_end             = h_end;
    span.canonical_head_owner = canonical;

    const std::size_t local_layers = span.model_wide ? 1U : span.logical_layers.size();
    const std::size_t local_heads  = h_end - h_begin;
    const std::size_t total_bytes  = stream.spec.record_bytes * stream.spec.slot_groups;
    const std::size_t denom        = static_cast<std::size_t>(place.plane_count) * local_layers *
                              local_heads;
    if (denom == 0 || (total_bytes % denom) != 0) {
        throw std::invalid_argument(
            "TopologyRemapCompiler stream bytes not evenly divisible by planes * layers * heads: " +
            stream.spec.name);
    }
    span.bytes_per_unit = total_bytes / denom;
    return span;
}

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
                                         const EndpointContextDesc& dst,
                                         RemapCompileOptions options) {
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
    if (options.src_replica_id >= src.topology.replicas.size()) {
        throw std::out_of_range("compile_topology_remap src_replica_id out of range");
    }
    if (options.fixed_src_cp_rank >= src.topology.config.cp_size) {
        throw std::out_of_range("compile_topology_remap fixed_src_cp_rank out of range");
    }
    if (options.dst_replica_id && *options.dst_replica_id >= dst.topology.replicas.size()) {
        throw std::out_of_range("compile_topology_remap dst_replica_id out of range");
    }

    std::unordered_map<std::string_view, std::uint32_t> src_by_name;
    for (const auto& s : src.schema.streams) src_by_name.emplace(s.spec.name, s.stream_id);

    const auto& src_rep        = src.topology.replica(options.src_replica_id);
    const std::uint32_t src_cp = src.topology.config.cp_size;
    const std::uint32_t dst_cp = dst.topology.config.cp_size;

    std::vector<RankId> target_dst_ranks;
    if (options.dst_replica_id) {
        target_dst_ranks = dst.topology.replica(*options.dst_replica_id).ranks;
    } else {
        target_dst_ranks.reserve(dst.topology.world_size());
        for (RankId r = 0; r < dst.topology.world_size(); ++r) target_dst_ranks.push_back(r);
    }

    TopologyRemapPlan plan;
    plan.block_tokens_    = dst.schema.block_tokens;
    plan.paged_cp_period_ = std::lcm(src_cp, dst_cp);
    plan.paged_slices_.resize(static_cast<std::size_t>(dst.topology.world_size()) *
                              plan.paged_cp_period_);
    plan.fixed_slices_.resize(dst.topology.world_size());

    for (const auto& dst_stream : dst.schema.streams) {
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
        if (src_place.plane_count != dst_place.plane_count) {
            throw std::invalid_argument("compile_topology_remap plane_count mismatch: " +
                                        dst_stream.spec.name);
        }

        // Precompute source rank spans for src_rep once per stream.
        std::vector<std::pair<RankId, LayerHeadSpan>> src_spans;
        src_spans.reserve(src_rep.ranks.size());
        for (RankId sr : src_rep.ranks) {
            auto sp = rank_span_for_stream(src.topology, sr, src_stream, src_place);
            if (sp.bytes_per_unit > 0) src_spans.emplace_back(sr, std::move(sp));
        }

        for (RankId dst_rank : target_dst_ranks) {
            const auto& dst_id = dst.topology.rank(dst_rank);
            const auto dst_span =
                rank_span_for_stream(dst.topology, dst_rank, dst_stream, dst_place);
            if (dst_span.bytes_per_unit == 0) continue;

            const std::uint32_t dst_layers =
                dst_span.model_wide ? 1U : static_cast<std::uint32_t>(dst_span.logical_layers.size());
            const std::uint32_t dst_heads  = dst_span.head_end - dst_span.head_begin;
            const std::uint32_t dst_planes = dst_span.plane_count;

            const auto compile_for_cp_phase = [&](std::uint32_t cp_phase,
                                                  std::vector<RemapSlice>& target_vec) {
                const std::uint32_t needed_src_cp =
                    dst_stream.spec.kind == context::StreamKind::PagedHistory
                        ? (cp_phase % src_cp)
                        : options.fixed_src_cp_rank;
                std::size_t covered_units = 0;

                // Iterate in destination layout order so adjacent slices coalesce cleanly.
                const auto emit_unit = [&](std::uint32_t p, std::uint32_t l_off,
                                           std::uint32_t h_off) {
                    const std::uint32_t logical_l =
                        dst_span.model_wide ? 0U : dst_span.logical_layers[l_off];
                    const std::uint32_t logical_h = dst_span.head_begin + h_off;
                    bool matched                  = false;

                    for (const auto& [src_rank, src_span] : src_spans) {
                        const auto& src_id = src.topology.rank(src_rank);
                        if (src_id.cp.rank != needed_src_cp) continue;
                        // Deduplicate replicated GQA source heads by choosing canonical owner.
                        if (!src_span.canonical_head_owner) continue;
                        if (src_span.model_wide != dst_span.model_wide) continue;
                        if (logical_h < src_span.head_begin || logical_h >= src_span.head_end) {
                            continue;
                        }

                        std::uint32_t sl_off = 0;
                        if (!dst_span.model_wide) {
                            const auto it = std::ranges::lower_bound(src_span.logical_layers,
                                                                     logical_l);
                            if (it == src_span.logical_layers.end() || *it != logical_l) continue;
                            sl_off = static_cast<std::uint32_t>(it - src_span.logical_layers.begin());
                        }

                        if (src_span.bytes_per_unit != dst_span.bytes_per_unit) {
                            throw std::invalid_argument(
                                "compile_topology_remap per-(plane,layer,head) byte size mismatch: " +
                                dst_stream.spec.name);
                        }

                        const std::uint32_t sh_off = logical_h - src_span.head_begin;
                        const std::uint64_t src_linear =
                            unit_linear_offset(src_span, p, sl_off, sh_off);
                        const std::uint64_t dst_linear =
                            unit_linear_offset(dst_span, p, l_off, h_off);

                        append_group_slices(target_vec, src_rank, dst_rank, src_stream, dst_stream,
                                            src_linear, dst_linear, dst_span.bytes_per_unit);
                        matched = true;
                        ++covered_units;
                        break;
                    }

                    if (!matched) {
                        throw std::invalid_argument(
                            "compile_topology_remap missing source coverage for stream: " +
                            dst_stream.spec.name);
                    }
                };

                if (dst_span.plane_layout == StreamPlaneLayout::LayerPlaneHead) {
                    for (std::uint32_t l_off = 0; l_off < dst_layers; ++l_off) {
                        for (std::uint32_t p = 0; p < dst_planes; ++p) {
                            for (std::uint32_t h_off = 0; h_off < dst_heads; ++h_off) {
                                emit_unit(p, l_off, h_off);
                            }
                        }
                    }
                } else {
                    for (std::uint32_t p = 0; p < dst_planes; ++p) {
                        for (std::uint32_t l_off = 0; l_off < dst_layers; ++l_off) {
                            for (std::uint32_t h_off = 0; h_off < dst_heads; ++h_off) {
                                emit_unit(p, l_off, h_off);
                            }
                        }
                    }
                }

                const std::size_t expected =
                    static_cast<std::size_t>(dst_planes) * dst_layers * dst_heads;
                if (covered_units != expected) {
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

std::vector<CoalescedTransferRun>
coalesce_transfer_runs(std::span<const context::TransferCopy> copies) {
    if (copies.empty()) return {};

    std::vector<context::TransferCopy> sorted(copies.begin(), copies.end());
    std::ranges::sort(sorted, [](const context::TransferCopy& a, const context::TransferCopy& b) {
        if (a.src_tier != b.src_tier) return a.src_tier < b.src_tier;
        if (a.dst_tier != b.dst_tier) return a.dst_tier < b.dst_tier;
        if (a.stream_id != b.stream_id) return a.stream_id < b.stream_id;
        if (a.group_index != b.group_index) return a.group_index < b.group_index;
        if (a.dst_offset != b.dst_offset) return a.dst_offset < b.dst_offset;
        return a.src_offset < b.src_offset;
    });

    // Pass 1: Strict 1D contiguous merge.
    std::vector<CoalescedTransferRun> pass1;
    pass1.reserve(sorted.size());
    for (const auto& c : sorted) {
        if (c.bytes == 0) continue;
        if (!pass1.empty()) {
            auto& prev = pass1.back();
            if (prev.src_tier == c.src_tier && prev.dst_tier == c.dst_tier &&
                prev.stream_id == c.stream_id && prev.group_index == c.group_index &&
                prev.src_offset + prev.row_bytes == c.src_offset &&
                prev.dst_offset + prev.row_bytes == c.dst_offset) {
                prev.row_bytes += c.bytes;
                continue;
            }
        }
        CoalescedTransferRun run;
        run.src_tier    = c.src_tier;
        run.dst_tier    = c.dst_tier;
        run.stream_id   = c.stream_id;
        run.group_index = c.group_index;
        run.src_offset  = c.src_offset;
        run.dst_offset  = c.dst_offset;
        run.row_bytes   = c.bytes;
        run.count       = 1;
        pass1.push_back(run);
    }

    // Pass 2: Positive, non-overlapping constant-stride 2D merge.
    // Enforce src_stride >= row_bytes and dst_stride >= row_bytes for DMA / 2D copy safety.
    std::vector<CoalescedTransferRun> runs;
    runs.reserve(pass1.size());
    constexpr std::uint64_t kMaxI64 = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

    for (const auto& cur : pass1) {
        if (!runs.empty()) {
            auto& prev = runs.back();
            const bool same_key = prev.src_tier == cur.src_tier && prev.dst_tier == cur.dst_tier &&
                                  prev.stream_id == cur.stream_id &&
                                  prev.group_index == cur.group_index &&
                                  prev.row_bytes == cur.row_bytes;
            if (same_key) {
                const std::uint64_t last_src =
                    prev.src_offset +
                    static_cast<std::uint64_t>(prev.count - 1) *
                        static_cast<std::uint64_t>(prev.src_stride);
                const std::uint64_t last_dst =
                    prev.dst_offset +
                    static_cast<std::uint64_t>(prev.count - 1) *
                        static_cast<std::uint64_t>(prev.dst_stride);

                if (cur.src_offset >= last_src && cur.dst_offset >= last_dst) {
                    const std::uint64_t s_delta = cur.src_offset - last_src;
                    const std::uint64_t d_delta = cur.dst_offset - last_dst;
                    if (s_delta >= prev.row_bytes && d_delta >= prev.row_bytes &&
                        s_delta <= kMaxI64 && d_delta <= kMaxI64) {
                        const auto ss = static_cast<std::int64_t>(s_delta);
                        const auto ds = static_cast<std::int64_t>(d_delta);
                        if (prev.count == 1) {
                            prev.src_stride = ss;
                            prev.dst_stride = ds;
                            prev.count      = 2;
                            continue;
                        }
                        if (ss == prev.src_stride && ds == prev.dst_stride) {
                            ++prev.count;
                            continue;
                        }
                    }
                }
            }
        }
        runs.push_back(cur);
    }
    return runs;
}

} // namespace ninfer::model
