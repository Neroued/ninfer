#include "ninfer/model/remap.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace ninfer::model {
namespace {

struct LayerHeadSpan {
    bool model_wide = false;
    std::vector<std::uint32_t> logical_layers;
    std::uint32_t head_begin       = 0;
    std::uint32_t head_end         = 0;
    std::uint32_t plane_count      = 1;
    RecordPlaneLayout plane_layout = RecordPlaneLayout::Interleaved;
    std::size_t bytes_per_unit     = 0; // bytes per (plane, layer, head)
    bool canonical_head_owner      = true;
};

std::uint64_t unit_linear_offset(const LayerHeadSpan& span, std::uint32_t plane,
                                 std::uint32_t layer_off, std::uint32_t head_off) noexcept {
    const std::uint64_t n_layers = span.model_wide ? 1ULL : span.logical_layers.size();
    const std::uint64_t n_heads  = span.head_end - span.head_begin;
    std::uint64_t unit_index     = 0;
    switch (span.plane_layout) {
    case RecordPlaneLayout::Interleaved:
    case RecordPlaneLayout::PlaneMajor:
        unit_index = (static_cast<std::uint64_t>(plane) * n_layers + layer_off) * n_heads + head_off;
        break;
    case RecordPlaneLayout::LayerPlaneHead:
        unit_index = (static_cast<std::uint64_t>(layer_off) * span.plane_count + plane) * n_heads +
                     head_off;
        break;
    }
    return unit_index * span.bytes_per_unit;
}

LayerHeadSpan rank_span_for_record(const ExecutionTopology& topo, RankId rank,
                                   const std::string& name, std::size_t record_bytes,
                                   const TrackPlacementDesc& place) {
    if (place.plane_count == 0) {
        throw std::invalid_argument("TopologyRemapCompiler plane_count must be positive: " + name);
    }
    if (place.global_kv_heads == 0) {
        throw std::invalid_argument("TopologyRemapCompiler global_kv_heads must be positive: " +
                                    name);
    }

    const auto& id  = topo.rank(rank);
    const auto& rep = topo.replica(id.dp.rank);

    LayerHeadSpan span;
    span.plane_count  = place.plane_count;
    span.plane_layout = place.plane_layout;

    if (!place.logical_layers.empty()) {
        for (std::size_t i = 1; i < place.logical_layers.size(); ++i) {
            if (place.logical_layers[i] <= place.logical_layers[i - 1]) {
                throw std::invalid_argument(
                    "TopologyRemapCompiler logical_layers must be strictly increasing: " + name);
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

    std::uint32_t h_begin = 0;
    std::uint32_t h_end   = place.global_kv_heads;
    bool canonical        = true;
    if (place.tp_sharded && id.tp.size > 1) {
        if (place.global_kv_heads >= id.tp.size) {
            if ((place.global_kv_heads % id.tp.size) != 0) {
                throw std::invalid_argument(
                    "TopologyRemapCompiler kv_heads not divisible by tp_size: " + name);
            }
            const std::uint32_t per_rank = place.global_kv_heads / id.tp.size;
            h_begin                      = id.tp.rank * per_rank;
            h_end                        = h_begin + per_rank;
        } else {
            if ((id.tp.size % place.global_kv_heads) != 0) {
                throw std::invalid_argument(
                    "TopologyRemapCompiler tp_size not divisible by kv_heads for GQA replication: " +
                    name);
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
    const std::size_t denom =
        static_cast<std::size_t>(place.plane_count) * local_layers * local_heads;
    if (denom == 0 || (record_bytes % denom) != 0) {
        throw std::invalid_argument(
            "TopologyRemapCompiler record bytes not evenly divisible by planes * layers * heads: " +
            name);
    }
    span.bytes_per_unit = record_bytes / denom;
    return span;
}

void emit_record_slices(std::vector<RemapSlice>& out, RankId src_rank, RankId dst_rank,
                        context::StorageTier src_tier, context::StorageTier dst_tier,
                        std::uint32_t src_track, std::uint32_t dst_track,
                        const LayerHeadSpan& s_span, const LayerHeadSpan& d_span,
                        const std::string& name) {
    if (s_span.plane_count != d_span.plane_count) {
        throw std::invalid_argument("TopologyRemapCompiler plane_count mismatch: " + name);
    }
    if (s_span.bytes_per_unit != d_span.bytes_per_unit) {
        throw std::invalid_argument("TopologyRemapCompiler unit byte size mismatch: " + name);
    }
    if (!s_span.canonical_head_owner) return;

    const std::uint32_t h_lo = std::max(s_span.head_begin, d_span.head_begin);
    const std::uint32_t h_hi = std::min(s_span.head_end, d_span.head_end);
    if (h_lo >= h_hi) return;

    if (s_span.model_wide || d_span.model_wide) {
        if (s_span.model_wide != d_span.model_wide) return;
        for (std::uint32_t p = 0; p < s_span.plane_count; ++p) {
            for (std::uint32_t h = h_lo; h < h_hi; ++h) {
                out.push_back(RemapSlice{
                    src_rank,
                    dst_rank,
                    src_tier,
                    dst_tier,
                    src_track,
                    dst_track,
                    unit_linear_offset(s_span, p, 0, h - s_span.head_begin),
                    unit_linear_offset(d_span, p, 0, h - d_span.head_begin),
                    s_span.bytes_per_unit,
                });
            }
        }
        return;
    }

    // Intersect sorted logical layers owned by src_rank and dst_rank.
    std::size_t si = 0;
    std::size_t di = 0;
    while (si < s_span.logical_layers.size() && di < d_span.logical_layers.size()) {
        const std::uint32_t sl = s_span.logical_layers[si];
        const std::uint32_t dl = d_span.logical_layers[di];
        if (sl < dl) {
            ++si;
        } else if (dl < sl) {
            ++di;
        } else {
            for (std::uint32_t p = 0; p < s_span.plane_count; ++p) {
                for (std::uint32_t h = h_lo; h < h_hi; ++h) {
                    out.push_back(RemapSlice{
                        src_rank,
                        dst_rank,
                        src_tier,
                        dst_tier,
                        src_track,
                        dst_track,
                        unit_linear_offset(s_span, p, static_cast<std::uint32_t>(si),
                                           h - s_span.head_begin),
                        unit_linear_offset(d_span, p, static_cast<std::uint32_t>(di),
                                           h - d_span.head_begin),
                        s_span.bytes_per_unit,
                    });
                }
            }
            ++si;
            ++di;
        }
    }
}

void coalesce_slice_list(std::vector<RemapSlice>& slices) {
    std::ranges::sort(slices, [](const RemapSlice& a, const RemapSlice& b) {
        if (a.src_rank != b.src_rank) return a.src_rank < b.src_rank;
        if (a.dst_rank != b.dst_rank) return a.dst_rank < b.dst_rank;
        if (a.src_tier != b.src_tier) return a.src_tier < b.src_tier;
        if (a.dst_tier != b.dst_tier) return a.dst_tier < b.dst_tier;
        if (a.src_track != b.src_track) return a.src_track < b.src_track;
        if (a.dst_track != b.dst_track) return a.dst_track < b.dst_track;
        if (a.dst_offset != b.dst_offset) return a.dst_offset < b.dst_offset;
        return a.src_offset < b.src_offset;
    });
    std::vector<RemapSlice> merged;
    merged.reserve(slices.size());
    for (const auto& s : slices) {
        if (!merged.empty()) {
            auto& prev = merged.back();
            if (prev.src_rank == s.src_rank && prev.dst_rank == s.dst_rank &&
                prev.src_tier == s.src_tier && prev.dst_tier == s.dst_tier &&
                prev.src_track == s.src_track && prev.dst_track == s.dst_track &&
                prev.src_offset + prev.bytes == s.src_offset &&
                prev.dst_offset + prev.bytes == s.dst_offset) {
                prev.bytes += s.bytes;
                continue;
            }
        }
        merged.push_back(s);
    }
    slices = std::move(merged);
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
    if (src.schema.block_tokens != dst.schema.block_tokens) {
        throw std::invalid_argument("TopologyRemapCompiler block_tokens mismatch");
    }
    if (src.track_placements.size() != src.schema.paged_tracks.size() ||
        dst.track_placements.size() != dst.schema.paged_tracks.size()) {
        throw std::invalid_argument("TopologyRemapCompiler track_placements size mismatch");
    }
    if (options.src_replica_id >= src.topology.replicas.size()) {
        throw std::out_of_range("TopologyRemapCompiler src_replica_id out of range");
    }
    if (options.dst_replica_id.has_value() &&
        *options.dst_replica_id >= dst.topology.replicas.size()) {
        throw std::out_of_range("TopologyRemapCompiler dst_replica_id out of range");
    }

    const auto& src_rep         = src.topology.replica(options.src_replica_id);
    const std::uint32_t src_cp  = src.topology.config.cp_size;
    const std::uint32_t dst_cp  = dst.topology.config.cp_size;
    if (options.fixed_src_cp_rank >= src_cp) {
        throw std::out_of_range("TopologyRemapCompiler fixed_src_cp_rank out of range");
    }

    TopologyRemapPlan plan;
    plan.block_tokens_    = dst.schema.block_tokens;
    plan.paged_cp_period_ = std::lcm(src_cp, dst_cp);
    const std::uint32_t dst_world = dst.topology.world_size();
    plan.paged_slices_.resize(static_cast<std::size_t>(dst_world) * plan.paged_cp_period_);
    plan.fixed_slices_.resize(dst_world);

    std::unordered_map<std::string, std::uint32_t> src_track_by_name;
    for (const auto& tl : src.schema.paged_tracks) {
        src_track_by_name.emplace(tl.spec.name, tl.track_id);
    }

    // 1. Precompile PagedTrack slices across CP periods.
    for (const auto& dtl : dst.schema.paged_tracks) {
        const auto sit = src_track_by_name.find(dtl.spec.name);
        if (sit == src_track_by_name.end()) {
            throw std::invalid_argument("TopologyRemapCompiler missing source paged track: " +
                                        dtl.spec.name);
        }
        const auto& stl  = src.schema.paged_tracks[sit->second];
        const auto& s_pl = src.track_placements[stl.track_id];
        const auto& d_pl = dst.track_placements[dtl.track_id];

        const context::StorageTier s_tier =
            stl.spec.residency == context::TrackResidency::HostDirect
                ? context::StorageTier::Host
                : context::StorageTier::Device;
        const context::StorageTier d_tier =
            dtl.spec.residency == context::TrackResidency::HostDirect
                ? context::StorageTier::Host
                : context::StorageTier::Device;

        for (RankId dr = 0; dr < dst_world; ++dr) {
            const auto& did = dst.topology.rank(dr);
            if (options.dst_replica_id.has_value() && did.dp.rank != *options.dst_replica_id) {
                continue;
            }
            const auto d_span = rank_span_for_record(dst.topology, dr, dtl.spec.name,
                                                     dtl.record_bytes, d_pl);
            if (d_span.bytes_per_unit == 0) continue;

            for (std::uint32_t phase = 0; phase < plan.paged_cp_period_; ++phase) {
                if ((phase % dst_cp) != did.cp.rank) continue;
                const std::uint32_t wanted_src_cp = phase % src_cp;
                auto& bucket =
                    plan.paged_slices_[static_cast<std::size_t>(dr) * plan.paged_cp_period_ + phase];

                for (RankId sr : src_rep.ranks) {
                    const auto& sid = src.topology.rank(sr);
                    if (sid.cp.rank != wanted_src_cp) continue;
                    const auto s_span = rank_span_for_record(src.topology, sr, stl.spec.name,
                                                             stl.record_bytes, s_pl);
                    if (s_span.bytes_per_unit == 0) continue;
                    emit_record_slices(bucket, sr, dr, s_tier, d_tier, stl.track_id, dtl.track_id,
                                       s_span, d_span, dtl.spec.name);
                }
            }
        }
    }

    // 2. Precompile durable StateImage slices (skip ExactBoundedReplay states).
    if (dst.schema.state_image.has_value() &&
        dst.schema.state_image->spec.persistence == context::StatePersistence::Durable) {
        if (!src.schema.state_image.has_value()) {
            throw std::invalid_argument("TopologyRemapCompiler missing source StateImage");
        }
        if (!src.state_placement.has_value() || !dst.state_placement.has_value()) {
            throw std::invalid_argument("TopologyRemapCompiler missing state_placement descriptor");
        }
        const auto& ssl = *src.schema.state_image;
        const auto& dsl = *dst.schema.state_image;

        for (RankId dr = 0; dr < dst_world; ++dr) {
            const auto& did = dst.topology.rank(dr);
            if (options.dst_replica_id.has_value() && did.dp.rank != *options.dst_replica_id) {
                continue;
            }
            const auto d_span = rank_span_for_record(dst.topology, dr, dsl.spec.name,
                                                     dsl.image_bytes, *dst.state_placement);
            if (d_span.bytes_per_unit == 0) continue;

            for (RankId sr : src_rep.ranks) {
                const auto& sid = src.topology.rank(sr);
                if (sid.cp.rank != options.fixed_src_cp_rank) continue;
                const auto s_span = rank_span_for_record(src.topology, sr, ssl.spec.name,
                                                         ssl.image_bytes, *src.state_placement);
                if (s_span.bytes_per_unit == 0) continue;
                emit_record_slices(plan.fixed_slices_[dr], sr, dr, context::StorageTier::Device,
                                   context::StorageTier::Device, context::kStateTrackId,
                                   context::kStateTrackId, s_span, d_span, dsl.spec.name);
            }
        }
    }

    for (auto& vec : plan.paged_slices_) coalesce_slice_list(vec);
    for (auto& vec : plan.fixed_slices_) coalesce_slice_list(vec);
    return plan;
}

std::vector<CoalescedTransferRun>
coalesce_transfer_runs(std::span<const context::TransferCopy> copies) {
    if (copies.empty()) return {};

    std::vector<context::TransferCopy> sorted(copies.begin(), copies.end());
    std::ranges::sort(sorted, [](const context::TransferCopy& a, const context::TransferCopy& b) {
        if (a.src_tier != b.src_tier) return a.src_tier < b.src_tier;
        if (a.dst_tier != b.dst_tier) return a.dst_tier < b.dst_tier;
        if (a.track_id != b.track_id) return a.track_id < b.track_id;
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
                prev.track_id == c.track_id && prev.src_offset + prev.row_bytes == c.src_offset &&
                prev.dst_offset + prev.row_bytes == c.dst_offset) {
                prev.row_bytes += c.bytes;
                continue;
            }
        }
        CoalescedTransferRun run;
        run.src_tier   = c.src_tier;
        run.dst_tier   = c.dst_tier;
        run.track_id   = c.track_id;
        run.src_offset = c.src_offset;
        run.dst_offset = c.dst_offset;
        run.row_bytes  = c.bytes;
        run.count      = 1;
        pass1.push_back(run);
    }

    // Pass 2: Positive, non-overlapping constant-stride 2D merge.
    std::vector<CoalescedTransferRun> runs;
    runs.reserve(pass1.size());
    constexpr std::uint64_t kMaxI64 =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());

    for (const auto& cur : pass1) {
        if (!runs.empty()) {
            auto& prev = runs.back();
            const bool same_key = prev.src_tier == cur.src_tier && prev.dst_tier == cur.dst_tier &&
                                  prev.track_id == cur.track_id && prev.row_bytes == cur.row_bytes;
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
