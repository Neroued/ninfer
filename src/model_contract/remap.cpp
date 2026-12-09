#include "ninfer/model/remap.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::model {
namespace {

struct UnitSpan {
    std::uint64_t base_offset     = 0;
    std::vector<std::uint32_t> logical_layers;
    std::uint32_t head_begin      = 0;
    std::uint32_t head_end        = 1;
    std::uint32_t plane_count     = 1;
    RecordPlaneLayout layout      = RecordPlaneLayout::Interleaved;
    std::size_t bytes_per_unit    = 0;
    std::size_t layer_stride      = 0; // Optional explicit layer stride (>0 overrides dense pack)
};

std::vector<std::uint32_t> resolve_logical_layers(const ExecutionTopology& topo,
                                                  const RankIdentity& id,
                                                  const TrackPlacementDesc& pl,
                                                  const std::string& label,
                                                  std::uint32_t expected_local_layers = 0) {
    std::vector<std::uint32_t> all_layers;
    if (!pl.logical_layers.empty()) {
        all_layers = pl.logical_layers;
        for (std::size_t i = 1; i < all_layers.size(); ++i) {
            if (all_layers[i] <= all_layers[i - 1]) {
                throw std::invalid_argument(
                    "TrackPlacementDesc logical_layers must be strictly increasing: " + label);
            }
        }
    } else if (pl.logical_layer_end > pl.logical_layer_begin) {
        all_layers.reserve(pl.logical_layer_end - pl.logical_layer_begin);
        for (std::uint32_t l = pl.logical_layer_begin; l < pl.logical_layer_end; ++l) {
            all_layers.push_back(l);
        }
    } else if (expected_local_layers > 0) {
        // Synthetic sequential layers for model-wide or plane-specific fields when placement
        // didn't enumerate individual layer indices.
        all_layers.reserve(expected_local_layers);
        for (std::uint32_t l = 0; l < expected_local_layers; ++l) all_layers.push_back(l);
        return all_layers;
    } else {
        return {0};
    }

    if (topo.config.pp_size == 1) return all_layers;

    if (!topo.config.stage_layers.empty()) {
        const auto& stage = topo.config.stage_layers[id.pp.rank];
        std::vector<std::uint32_t> owned;
        for (std::uint32_t l : all_layers) {
            if (stage.contains(l)) owned.push_back(l);
        }
        return owned;
    }

    const std::size_t n = all_layers.size();
    if ((n % topo.config.pp_size) != 0) {
        throw std::invalid_argument("TrackPlacementDesc layers not divisible by pp_size: " + label);
    }
    const std::size_t per   = n / topo.config.pp_size;
    const std::size_t begin = static_cast<std::size_t>(id.pp.rank) * per;
    return std::vector<std::uint32_t>(
        all_layers.begin() + static_cast<std::ptrdiff_t>(begin),
        all_layers.begin() + static_cast<std::ptrdiff_t>(begin + per));
}

void resolve_head_range(const RankIdentity& id, std::uint32_t global_heads, bool tp_sharded,
                        const std::string& label, std::uint32_t& out_begin,
                        std::uint32_t& out_end) {
    if (global_heads == 0) {
        throw std::invalid_argument("TrackPlacementDesc global_kv_heads must be > 0: " + label);
    }
    if (!tp_sharded || id.tp.size == 1) {
        out_begin = 0;
        out_end   = global_heads;
        return;
    }
    if (global_heads >= id.tp.size) {
        if ((global_heads % id.tp.size) != 0) {
            throw std::invalid_argument(
                "TrackPlacementDesc global_kv_heads not divisible by tp_size: " + label);
        }
        const std::uint32_t per = global_heads / id.tp.size;
        out_begin               = id.tp.rank * per;
        out_end                 = out_begin + per;
    } else {
        if ((id.tp.size % global_heads) != 0) {
            throw std::invalid_argument(
                "TrackPlacementDesc tp_size not divisible by global_kv_heads (GQA replication): " +
                label);
        }
        const std::uint32_t group = id.tp.size / global_heads;
        out_begin                 = id.tp.rank / group;
        out_end                   = out_begin + 1U;
    }
}

bool is_canonical_tp_source(const RankIdentity& sid, std::uint32_t global_heads,
                            bool tp_sharded) noexcept {
    if (!tp_sharded || sid.tp.size == 1) return sid.tp.rank == 0;
    if (global_heads >= sid.tp.size) return true; // Disjoint TP head shards: every rank is unique.
    // GQA head replication: pick the lowest TP rank within each replicated head group.
    const std::uint32_t group = sid.tp.size / global_heads;
    return (sid.tp.rank % group) == 0;
}

UnitSpan rank_span_uniform(const ExecutionTopology& topo, RankId rank, const std::string& label,
                           std::size_t record_bytes, const TrackPlacementDesc& pl) {
    const auto& id = topo.rank(rank);
    UnitSpan span;
    span.base_offset    = 0;
    span.logical_layers = resolve_logical_layers(topo, id, pl, label);
    if (span.logical_layers.empty()) return span;

    resolve_head_range(id, pl.global_kv_heads, pl.tp_sharded, label, span.head_begin,
                       span.head_end);
    span.plane_count = std::max<std::uint32_t>(1U, pl.plane_count);
    span.layout      = pl.plane_layout;

    const std::size_t local_heads = span.head_end - span.head_begin;
    const std::size_t units       = span.logical_layers.size() * local_heads * span.plane_count;
    if (units == 0 || (record_bytes % units) != 0) {
        throw std::invalid_argument(
            "TopologyRemapCompiler record_bytes not divisible by (layers * local_heads * planes): " +
            label);
    }
    span.bytes_per_unit = record_bytes / units;
    return span;
}

std::uint64_t unit_linear_offset(const UnitSpan& span, std::uint32_t plane,
                                 std::uint32_t local_layer_idx,
                                 std::uint32_t local_head_idx) noexcept {
    const std::uint64_t n_layers = span.logical_layers.size();
    const std::uint64_t n_heads  = span.head_end - span.head_begin;
    if (span.layer_stride > 0) {
        // Compiled plane/field with explicit per-layer stride (256B aligned).
        return span.base_offset +
               static_cast<std::uint64_t>(local_layer_idx) * span.layer_stride +
               static_cast<std::uint64_t>(local_head_idx) * span.bytes_per_unit;
    }
    std::uint64_t unit_idx = 0;
    switch (span.layout) {
    case RecordPlaneLayout::Interleaved:
        unit_idx = (static_cast<std::uint64_t>(local_layer_idx) * n_heads + local_head_idx) *
                       span.plane_count +
                   plane;
        break;
    case RecordPlaneLayout::PlaneMajor:
        unit_idx = (static_cast<std::uint64_t>(plane) * n_layers + local_layer_idx) * n_heads +
                   local_head_idx;
        break;
    case RecordPlaneLayout::LayerPlaneHead:
        unit_idx = (static_cast<std::uint64_t>(local_layer_idx) * span.plane_count + plane) *
                       n_heads +
                   local_head_idx;
        break;
    }
    return span.base_offset + unit_idx * span.bytes_per_unit;
}

void emit_unit_slices(std::vector<RemapSlice>& out, RankId src_rank, RankId dst_rank,
                      context::StorageTier src_tier, context::StorageTier dst_tier,
                      std::uint32_t src_track, std::uint32_t dst_track, const UnitSpan& s_span,
                      const UnitSpan& d_span, const std::string& label) {
    if (s_span.logical_layers.empty() || d_span.logical_layers.empty()) return;
    if (s_span.bytes_per_unit != d_span.bytes_per_unit) {
        throw std::invalid_argument("TopologyRemapCompiler unit byte-size mismatch for: " + label);
    }
    if (s_span.plane_count != d_span.plane_count) {
        throw std::invalid_argument("TopologyRemapCompiler plane_count mismatch for: " + label);
    }

    const std::uint32_t h_lo = std::max(s_span.head_begin, d_span.head_begin);
    const std::uint32_t h_hi = std::min(s_span.head_end, d_span.head_end);
    if (h_lo >= h_hi) return;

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

struct ExpectedInterval {
    std::uint64_t begin = 0;
    std::uint64_t end   = 0;
};

void append_expected_intervals(std::vector<ExpectedInterval>& out, const UnitSpan& span) {
    if (span.logical_layers.empty() || span.bytes_per_unit == 0) return;
    const std::uint32_t n_heads = span.head_end - span.head_begin;
    for (std::uint32_t li = 0; li < span.logical_layers.size(); ++li) {
        for (std::uint32_t p = 0; p < span.plane_count; ++p) {
            for (std::uint32_t hi = 0; hi < n_heads; ++hi) {
                const std::uint64_t off = unit_linear_offset(span, p, li, hi);
                out.push_back(ExpectedInterval{off, off + span.bytes_per_unit});
            }
        }
    }
}

std::vector<ExpectedInterval> merge_intervals(std::vector<ExpectedInterval> ivs) {
    std::ranges::sort(ivs, [](const ExpectedInterval& a, const ExpectedInterval& b) {
        return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
    });
    std::vector<ExpectedInterval> merged;
    for (const auto& iv : ivs) {
        if (iv.begin == iv.end) continue;
        if (!merged.empty() && merged.back().end == iv.begin) {
            merged.back().end = iv.end;
        } else {
            merged.push_back(iv);
        }
    }
    return merged;
}

void verify_single_writer_coverage(const std::vector<RemapSlice>& bucket, std::uint32_t dst_track,
                                   const std::vector<ExpectedInterval>& expected_raw,
                                   const std::string& label) {
    std::vector<ExpectedInterval> actual;
    for (const auto& s : bucket) {
        if (s.dst_track == dst_track && s.bytes > 0) {
            actual.push_back(ExpectedInterval{s.dst_offset, s.dst_offset + s.bytes});
        }
    }
    std::ranges::sort(actual, [](const ExpectedInterval& a, const ExpectedInterval& b) {
        return a.begin != b.begin ? a.begin < b.begin : a.end < b.end;
    });
    for (std::size_t i = 1; i < actual.size(); ++i) {
        if (actual[i - 1].end > actual[i].begin) {
            throw std::invalid_argument(
                "TopologyRemapCompiler overlapping duplicate writers detected for: " + label);
        }
    }

    const auto merged_actual   = merge_intervals(std::move(actual));
    const auto merged_expected = merge_intervals(expected_raw);
    if (merged_actual.size() != merged_expected.size()) {
        throw std::invalid_argument(
            "TopologyRemapCompiler incomplete destination coverage (missing source layers/heads): " +
            label);
    }
    for (std::size_t i = 0; i < merged_expected.size(); ++i) {
        if (merged_actual[i].begin != merged_expected[i].begin ||
            merged_actual[i].end != merged_expected[i].end) {
            throw std::invalid_argument(
                "TopologyRemapCompiler destination coverage mismatch (hole or out-of-range): " +
                label);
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

// Resolves a single compiled plane into a UnitSpan for one rank.
UnitSpan rank_span_for_plane(const ExecutionTopology& topo, RankId rank,
                             const context::CompiledPlaneLayout& pl_layout,
                             const TrackPlacementDesc& track_pl, bool plane_tp_sharded,
                             std::uint32_t plane_global_heads) {
    const auto& id = topo.rank(rank);
    UnitSpan span;
    span.base_offset = pl_layout.offset_bytes;

    // If placement layers match this plane's layer count (or PP slice), use placement layers;
    // otherwise fall back to plane's own sequential layer indices (e.g., CSA2 shared/index planes).
    const auto track_layers = resolve_logical_layers(topo, id, track_pl, pl_layout.spec.name,
                                                     pl_layout.spec.layers);
    if (track_layers.size() == pl_layout.spec.layers) {
        span.logical_layers = track_layers;
    } else if (pl_layout.spec.layers > 0 && topo.config.pp_size == 1) {
        span.logical_layers.resize(pl_layout.spec.layers);
        std::iota(span.logical_layers.begin(), span.logical_layers.end(), 0U);
    } else if (pl_layout.spec.layers > 0 && !track_layers.empty()) {
        // Map plane layers proportionally to this PP stage if plane has fewer layers than track.
        span.logical_layers = resolve_logical_layers(topo, id, track_pl, pl_layout.spec.name,
                                                     pl_layout.spec.layers);
        if (span.logical_layers.size() != pl_layout.spec.layers) {
            span.logical_layers.resize(pl_layout.spec.layers);
            std::iota(span.logical_layers.begin(), span.logical_layers.end(), 0U);
        }
    } else {
        return span;
    }

    resolve_head_range(id, plane_global_heads, plane_tp_sharded, pl_layout.spec.name,
                       span.head_begin, span.head_end);
    span.plane_count = 1;
    span.layout      = RecordPlaneLayout::Interleaved;

    const std::size_t local_heads = span.head_end - span.head_begin;
    if (local_heads == 0 || (pl_layout.layer_stride_bytes % local_heads) != 0) {
        throw std::invalid_argument(
            "TopologyRemapCompiler plane layer_stride_bytes not divisible by local_heads: " +
            pl_layout.spec.name);
    }
    span.layer_stride   = pl_layout.layer_stride_bytes;
    span.bytes_per_unit = pl_layout.layer_stride_bytes / local_heads;
    return span;
}

// Resolves a single compiled StateField into a UnitSpan for one rank.
UnitSpan rank_span_for_state_field(const ExecutionTopology& topo, RankId rank,
                                   const context::CompiledStateFieldLayout& fl,
                                   const TrackPlacementDesc& state_pl, bool field_tp_sharded,
                                   std::uint32_t field_global_heads) {
    const auto& id = topo.rank(rank);
    UnitSpan span;
    span.base_offset = fl.offset_bytes;

    const auto state_layers =
        resolve_logical_layers(topo, id, state_pl, fl.spec.name, fl.spec.layers);
    if (state_layers.size() == fl.spec.layers) {
        span.logical_layers = state_layers;
    } else if (fl.spec.layers == 1 && topo.config.pp_size == 1) {
        span.logical_layers = {0};
    } else if (fl.spec.layers > 0) {
        span.logical_layers.resize(fl.spec.layers);
        std::iota(span.logical_layers.begin(), span.logical_layers.end(), 0U);
    } else {
        return span;
    }

    resolve_head_range(id, field_global_heads, field_tp_sharded, fl.spec.name, span.head_begin,
                       span.head_end);
    span.plane_count = 1;
    span.layout      = RecordPlaneLayout::Interleaved;

    const std::size_t local_heads = span.head_end - span.head_begin;
    const std::size_t payload     = fl.spec.per_layer_bytes > 0 ? fl.spec.per_layer_bytes
                                                                : fl.layer_stride_bytes;
    if (local_heads == 0 || (payload % local_heads) != 0) {
        throw std::invalid_argument(
            "TopologyRemapCompiler state field per_layer_bytes not divisible by local_heads: " +
            fl.spec.name);
    }
    span.layer_stride   = fl.layer_stride_bytes;
    span.bytes_per_unit = payload / local_heads;
    return span;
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
    if (!src.schema.model_id.empty() && !dst.schema.model_id.empty() &&
        src.schema.model_id != dst.schema.model_id) {
        throw std::invalid_argument("TopologyRemapCompiler model_id mismatch");
    }
    if (src.schema.kv_abi_tag != dst.schema.kv_abi_tag) {
        throw std::invalid_argument("TopologyRemapCompiler kv_abi_tag mismatch");
    }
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

    const auto& src_rep        = src.topology.replica(options.src_replica_id);
    const std::uint32_t src_cp = src.topology.config.resolved_kv_cp();
    const std::uint32_t dst_cp = dst.topology.config.resolved_kv_cp();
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
            throw std::invalid_argument("TopologyRemapCompiler missing source track: " +
                                        dtl.spec.name);
        }
        const auto& stl = src.schema.paged_tracks[sit->second];
        const auto& s_pl = src.track_placements[stl.track_id];
        const auto& d_pl = dst.track_placements[dtl.track_id];

        if (stl.spec.residency != dtl.spec.residency) {
            throw std::invalid_argument("TopologyRemapCompiler track residency mismatch: " +
                                        dtl.spec.name);
        }
        if (stl.spec.sliding_window_blocks != dtl.spec.sliding_window_blocks) {
            throw std::invalid_argument("TopologyRemapCompiler track sliding_window mismatch: " +
                                        dtl.spec.name);
        }

        const context::StorageTier s_tier =
            stl.spec.residency == context::TrackResidency::HostDirect
                ? context::StorageTier::Host
                : context::StorageTier::Device;
        const context::StorageTier d_tier =
            dtl.spec.residency == context::TrackResidency::HostDirect
                ? context::StorageTier::Host
                : context::StorageTier::Device;

        const bool use_compiled_planes = !stl.planes.empty() || !dtl.planes.empty();
        if (use_compiled_planes && (stl.planes.empty() || dtl.planes.empty())) {
            throw std::invalid_argument(
                "TopologyRemapCompiler plane specification mismatch (explicit vs structured): " +
                dtl.spec.name);
        }

        std::unordered_map<std::string, std::size_t> src_plane_by_name;
        if (use_compiled_planes) {
            for (std::size_t pi = 0; pi < stl.planes.size(); ++pi) {
                src_plane_by_name.emplace(stl.planes[pi].spec.name, pi);
            }
            for (const auto& dp : dtl.planes) {
                const auto pit = src_plane_by_name.find(dp.spec.name);
                if (pit == src_plane_by_name.end()) {
                    throw std::invalid_argument("TopologyRemapCompiler missing source plane: " +
                                                dp.spec.name);
                }
                const auto& sp = stl.planes[pit->second];
                if (sp.spec.dtype != dp.spec.dtype || sp.spec.quant != dp.spec.quant ||
                    sp.spec.tokens_per_row != dp.spec.tokens_per_row) {
                    throw std::invalid_argument(
                        "TopologyRemapCompiler semantic plane ABI mismatch: " + dp.spec.name);
                }
            }
        }

        for (RankId dr = 0; dr < dst_world; ++dr) {
            const auto& did = dst.topology.rank(dr);
            if (options.dst_replica_id.has_value() && did.dp.rank != *options.dst_replica_id) {
                continue;
            }

            for (std::uint32_t phase = 0; phase < plan.paged_cp_period_; ++phase) {
                if ((phase % dst_cp) != did.kv_cp.rank) continue;
                const std::uint32_t wanted_src_cp = phase % src_cp;
                auto& bucket =
                    plan.paged_slices_[static_cast<std::size_t>(dr) * plan.paged_cp_period_ + phase];

                std::vector<ExpectedInterval> expected;

                if (use_compiled_planes) {
                    for (const auto& dp : dtl.planes) {
                        const auto& sp = stl.planes[src_plane_by_name.at(dp.spec.name)];
                        // Derive plane global head count: if track is TP-sharded and plane has
                        // >1 head (or head_extent scales with TP), shard it; a 1-head shared
                        // index plane stays replicated with canonical source tp_rank == 0.
                        const std::uint32_t s_global_h =
                            s_pl.tp_sharded && sp.spec.head_extent > 1
                                ? std::max(s_pl.global_kv_heads,
                                           sp.spec.head_extent * src.topology.config.tp_size)
                                : sp.spec.head_extent;
                        const std::uint32_t d_global_h =
                            d_pl.tp_sharded && dp.spec.head_extent > 1
                                ? std::max(d_pl.global_kv_heads,
                                           dp.spec.head_extent * dst.topology.config.tp_size)
                                : dp.spec.head_extent;
                        const bool s_tp = s_pl.tp_sharded && (s_global_h > 1);
                        const bool d_tp = d_pl.tp_sharded && (d_global_h > 1);
                        if (s_global_h != d_global_h) {
                            throw std::invalid_argument(
                                "TopologyRemapCompiler plane global head mismatch: " +
                                dp.spec.name);
                        }

                        const auto d_span =
                            rank_span_for_plane(dst.topology, dr, dp, d_pl, d_tp, d_global_h);
                        if (d_span.bytes_per_unit == 0) continue;
                        append_expected_intervals(expected, d_span);

                        for (RankId sr : src_rep.ranks) {
                            const auto& sid = src.topology.rank(sr);
                            if (sid.kv_cp.rank != wanted_src_cp) continue;
                            if (!is_canonical_tp_source(sid, s_global_h, s_tp)) continue;
                            const auto s_span =
                                rank_span_for_plane(src.topology, sr, sp, s_pl, s_tp, s_global_h);
                            if (s_span.bytes_per_unit == 0) continue;
                            emit_unit_slices(bucket, sr, dr, s_tier, d_tier, stl.track_id,
                                             dtl.track_id, s_span, d_span, dp.spec.name);
                        }
                    }
                } else {
                    const auto d_span = rank_span_uniform(dst.topology, dr, dtl.spec.name,
                                                          dtl.record_bytes, d_pl);
                    if (d_span.bytes_per_unit == 0) continue;
                    append_expected_intervals(expected, d_span);

                    for (RankId sr : src_rep.ranks) {
                        const auto& sid = src.topology.rank(sr);
                        if (sid.kv_cp.rank != wanted_src_cp) continue;
                        if (!is_canonical_tp_source(sid, s_pl.global_kv_heads, s_pl.tp_sharded)) {
                            continue;
                        }
                        const auto s_span = rank_span_uniform(src.topology, sr, stl.spec.name,
                                                              stl.record_bytes, s_pl);
                        if (s_span.bytes_per_unit == 0) continue;
                        emit_unit_slices(bucket, sr, dr, s_tier, d_tier, stl.track_id, dtl.track_id,
                                         s_span, d_span, dtl.spec.name);
                    }
                }

                verify_single_writer_coverage(bucket, dtl.track_id, expected, dtl.spec.name);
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
        const auto& s_pl = *src.state_placement;
        const auto& d_pl = *dst.state_placement;

        const bool use_compiled_fields = !ssl.fields.empty() || !dsl.fields.empty();
        if (use_compiled_fields && (ssl.fields.empty() || dsl.fields.empty())) {
            throw std::invalid_argument(
                "TopologyRemapCompiler state field specification mismatch (explicit vs structured)");
        }

        std::unordered_map<std::string, std::size_t> src_field_by_name;
        if (use_compiled_fields) {
            for (std::size_t fi = 0; fi < ssl.fields.size(); ++fi) {
                src_field_by_name.emplace(ssl.fields[fi].spec.name, fi);
            }
            for (const auto& df : dsl.fields) {
                const auto fit = src_field_by_name.find(df.spec.name);
                if (fit == src_field_by_name.end()) {
                    throw std::invalid_argument(
                        "TopologyRemapCompiler missing source state field: " + df.spec.name);
                }
                if (ssl.fields[fit->second].spec.dtype != df.spec.dtype) {
                    throw std::invalid_argument(
                        "TopologyRemapCompiler state field dtype mismatch: " + df.spec.name);
                }
            }
        }

        for (RankId dr = 0; dr < dst_world; ++dr) {
            const auto& did = dst.topology.rank(dr);
            if (options.dst_replica_id.has_value() && did.dp.rank != *options.dst_replica_id) {
                continue;
            }
            auto& bucket = plan.fixed_slices_[dr];
            std::vector<ExpectedInterval> expected;

            if (use_compiled_fields) {
                for (const auto& df : dsl.fields) {
                    const auto& sf = ssl.fields[src_field_by_name.at(df.spec.name)];
                    const bool s_tp = s_pl.tp_sharded && (s_pl.global_kv_heads > 1);
                    const bool d_tp = d_pl.tp_sharded && (d_pl.global_kv_heads > 1);
                    const auto d_span = rank_span_for_state_field(
                        dst.topology, dr, df, d_pl, d_tp, d_pl.global_kv_heads);
                    if (d_span.bytes_per_unit == 0) continue;
                    append_expected_intervals(expected, d_span);

                    for (RankId sr : src_rep.ranks) {
                        const auto& sid = src.topology.rank(sr);
                        if (sid.kv_cp.rank != options.fixed_src_cp_rank) continue;
                        if (!is_canonical_tp_source(sid, s_pl.global_kv_heads, s_tp)) continue;
                        const auto s_span = rank_span_for_state_field(
                            src.topology, sr, sf, s_pl, s_tp, s_pl.global_kv_heads);
                        if (s_span.bytes_per_unit == 0) continue;
                        emit_unit_slices(bucket, sr, dr, context::StorageTier::Device,
                                         context::StorageTier::Device, context::kStateTrackId,
                                         context::kStateTrackId, s_span, d_span, df.spec.name);
                    }
                }
            } else {
                const auto d_span = rank_span_uniform(dst.topology, dr, dsl.spec.name,
                                                      dsl.image_bytes, d_pl);
                if (d_span.bytes_per_unit == 0) continue;
                append_expected_intervals(expected, d_span);

                for (RankId sr : src_rep.ranks) {
                    const auto& sid = src.topology.rank(sr);
                    if (sid.kv_cp.rank != options.fixed_src_cp_rank) continue;
                    if (!is_canonical_tp_source(sid, s_pl.global_kv_heads, s_pl.tp_sharded)) {
                        continue;
                    }
                    const auto s_span = rank_span_uniform(src.topology, sr, ssl.spec.name,
                                                          ssl.image_bytes, s_pl);
                    if (s_span.bytes_per_unit == 0) continue;
                    emit_unit_slices(bucket, sr, dr, context::StorageTier::Device,
                                     context::StorageTier::Device, context::kStateTrackId,
                                     context::kStateTrackId, s_span, d_span, dsl.spec.name);
                }
            }

            verify_single_writer_coverage(bucket, context::kStateTrackId, expected, dsl.spec.name);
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
