#include "ninfer/model/remap.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::model {
namespace {

// -----------------------------------------------------------------------------
// Compact binary reader/writer helpers (strict bounds checking, little-endian)
// -----------------------------------------------------------------------------
struct BinWriter {
    std::vector<std::byte> buf;

    void u8(std::uint8_t v) { buf.push_back(static_cast<std::byte>(v)); }
    void u32(std::uint32_t v) {
        const std::size_t off = buf.size();
        buf.resize(off + 4U);
        std::memcpy(buf.data() + off, &v, 4U);
    }
    void u64(std::uint64_t v) {
        const std::size_t off = buf.size();
        buf.resize(off + 8U);
        std::memcpy(buf.data() + off, &v, 8U);
    }
    void hash128(Hash128 h) {
        u64(h.lo);
        u64(h.hi);
    }
    void str(std::string_view s) {
        u32(static_cast<std::uint32_t>(s.size()));
        const std::size_t off = buf.size();
        buf.resize(off + s.size());
        if (!s.empty()) std::memcpy(buf.data() + off, s.data(), s.size());
    }
};

struct BinReader {
    std::span<const std::byte> data;
    std::size_t pos = 0;

    void need(std::size_t n) const {
        if (n > data.size() - pos) {
            throw std::runtime_error("pd_remap binary payload truncated");
        }
    }
    std::uint8_t u8() {
        need(1U);
        return static_cast<std::uint8_t>(data[pos++]);
    }
    std::uint32_t u32() {
        need(4U);
        std::uint32_t v = 0;
        std::memcpy(&v, data.data() + pos, 4U);
        pos += 4U;
        return v;
    }
    std::uint64_t u64() {
        need(8U);
        std::uint64_t v = 0;
        std::memcpy(&v, data.data() + pos, 8U);
        pos += 8U;
        return v;
    }
    Hash128 hash128() {
        Hash128 h{};
        h.lo = u64();
        h.hi = u64();
        return h;
    }
    std::string str() {
        const std::uint32_t n = u32();
        need(n);
        std::string s(reinterpret_cast<const char*>(data.data() + pos), n);
        pos += n;
        return s;
    }
};

// Coalesces 1D contiguous ops (same src/dst rank, track, tier) while preserving 2D strided ops.
std::vector<PdRemapOp> coalesce_remap_ops(std::vector<PdRemapOp> ops) {
    if (ops.size() <= 1U) return ops;
    std::stable_sort(ops.begin(), ops.end(), [](const PdRemapOp& a, const PdRemapOp& b) {
        return std::tie(a.dst_rank, a.src_rank, a.src_tier, a.dst_tier, a.src_track_id,
                        a.dst_track_id, a.op.height, a.op.src_pitch, a.op.dst_pitch,
                        a.op.dst_offset, a.op.src_offset) <
               std::tie(b.dst_rank, b.src_rank, b.src_tier, b.dst_tier, b.src_track_id,
                        b.dst_track_id, b.op.height, b.op.src_pitch, b.op.dst_pitch,
                        b.op.dst_offset, b.op.src_offset);
    });
    std::vector<PdRemapOp> out;
    out.reserve(ops.size());
    for (const auto& cur : ops) {
        if (!out.empty()) {
            auto& prev = out.back();
            const bool same_key =
                prev.src_rank == cur.src_rank && prev.dst_rank == cur.dst_rank &&
                prev.src_kv_cp_rank == cur.src_kv_cp_rank &&
                prev.src_tier == cur.src_tier && prev.dst_tier == cur.dst_tier &&
                prev.src_track_id == cur.src_track_id && prev.dst_track_id == cur.dst_track_id;
            if (same_key && prev.op.height == 1U && cur.op.height == 1U &&
                prev.op.src_offset + prev.op.bytes == cur.op.src_offset &&
                prev.op.dst_offset + prev.op.bytes == cur.op.dst_offset) {
                prev.op.bytes += cur.op.bytes;
                continue;
            }
            // Merge adjacent 2D segments within the same row pitch (e.g. gdn_conv Q+K+V when TP_P == TP_D!)
            if (same_key && prev.op.height > 1U && prev.op.height == cur.op.height &&
                prev.op.src_pitch == cur.op.src_pitch && prev.op.dst_pitch == cur.op.dst_pitch &&
                prev.op.src_offset + prev.op.bytes == cur.op.src_offset &&
                prev.op.dst_offset + prev.op.bytes == cur.op.dst_offset &&
                prev.op.bytes + cur.op.bytes <= prev.op.src_pitch &&
                prev.op.bytes + cur.op.bytes <= prev.op.dst_pitch) {
                prev.op.bytes += cur.op.bytes;
                // Collapse full-row 2D into tight 1D when width == src_pitch == dst_pitch!
                if (prev.op.bytes == prev.op.src_pitch && prev.op.bytes == prev.op.dst_pitch) {
                    prev.op.bytes *= prev.op.height;
                    prev.op.height    = 1U;
                    prev.op.src_pitch = 0U;
                    prev.op.dst_pitch = 0U;
                }
                continue;
            }
        }
        out.push_back(cur);
    }
    // Second pass: newly collapsed 1D ops may now merge across consecutive layers!
    std::vector<PdRemapOp> merged;
    merged.reserve(out.size());
    for (const auto& cur : out) {
        if (!merged.empty()) {
            auto& prev = merged.back();
            if (prev.src_rank == cur.src_rank && prev.dst_rank == cur.dst_rank &&
                prev.src_kv_cp_rank == cur.src_kv_cp_rank &&
                prev.src_tier == cur.src_tier && prev.dst_tier == cur.dst_tier &&
                prev.src_track_id == cur.src_track_id && prev.dst_track_id == cur.dst_track_id &&
                prev.op.height == 1U && cur.op.height == 1U &&
                prev.op.src_offset + prev.op.bytes == cur.op.src_offset &&
                prev.op.dst_offset + prev.op.bytes == cur.op.dst_offset) {
                prev.op.bytes += cur.op.bytes;
                continue;
            }
        }
        merged.push_back(cur);
    }
    return merged;
}

std::vector<PdTransferOp> coalesce_transfer_ops(std::vector<PdTransferOp> ops) {
    if (ops.size() <= 1U) return ops;
    std::stable_sort(ops.begin(), ops.end(), [](const PdTransferOp& a, const PdTransferOp& b) {
        return std::tie(a.height, a.src_pitch, a.dst_pitch, a.dst_offset, a.src_offset) <
               std::tie(b.height, b.src_pitch, b.dst_pitch, b.dst_offset, b.src_offset);
    });
    std::vector<PdTransferOp> out;
    out.reserve(ops.size());
    for (const auto& cur : ops) {
        if (cur.bytes == 0U || cur.height == 0U) continue;
        if (!out.empty()) {
            auto& prev = out.back();
            if (prev.height == 1U && cur.height == 1U &&
                prev.src_offset + prev.bytes == cur.src_offset &&
                prev.dst_offset + prev.bytes == cur.dst_offset) {
                prev.bytes += cur.bytes;
                continue;
            }
        }
        out.push_back(cur);
    }
    return out;
}

context::StorageTier tier_of_residency(context::TrackResidency r) noexcept {
    return (r == context::TrackResidency::HostDirect) ? context::StorageTier::Host
                                                      : context::StorageTier::Device;
}

const TrackPdPlacement* find_track_by_name(const PdEndpointLayout& layout,
                                           std::string_view name) noexcept {
    for (const auto& tr : layout.tracks) {
        if (tr.name == name) return &tr;
    }
    return nullptr;
}

const PlanePlacementDesc* find_plane_by_name(const TrackPdPlacement& tr,
                                             std::string_view name) noexcept {
    for (const auto& pl : tr.planes) {
        if (pl.name == name) return &pl;
    }
    return nullptr;
}

const StateFieldPdPlacement* find_state_field_by_name(const PdEndpointLayout& layout,
                                                      std::string_view name) noexcept {
    for (const auto& sf : layout.state_fields) {
        if (sf.name == name) return &sf;
    }
    return nullptr;
}

const StateSegmentDesc* find_segment_by_name(const StateFieldPdPlacement& sf,
                                             std::string_view name) noexcept {
    for (const auto& seg : sf.segments) {
        if (seg.segment_name == name) return &seg;
    }
    return nullptr;
}

// Finds index of logical_layer inside a strictly sorted logical_layers vector, or SIZE_MAX.
std::size_t find_layer_index(const std::vector<std::uint32_t>& layers, std::uint32_t l) noexcept {
    const auto it = std::lower_bound(layers.begin(), layers.end(), l);
    if (it != layers.end() && *it == l) {
        return static_cast<std::size_t>(it - layers.begin());
    }
    return SIZE_MAX;
}

} // namespace

PdRemapPlan compile_pd_remap(const PdInstanceLayout& src, const PdInstanceLayout& dst,
                             PdRemapCompileOptions opts) {
    if (src.rank_layouts.size() != src.topology.world_size() ||
        dst.rank_layouts.size() != dst.topology.world_size()) {
        throw std::invalid_argument("compile_pd_remap: rank_layouts size != topology world_size");
    }
    if (src.logical_abi_hash != dst.logical_abi_hash) {
        throw std::invalid_argument("compile_pd_remap: logical_abi_hash mismatch between P and D");
    }
    if (src.block_tokens == 0U || src.block_tokens != dst.block_tokens) {
        throw std::invalid_argument("compile_pd_remap: block_tokens mismatch between P and D");
    }
    if (opts.src_replica_id >= src.topology.config.dp_size ||
        opts.dst_replica_id >= dst.topology.config.dp_size) {
        throw std::invalid_argument("compile_pd_remap: replica_id out of range");
    }
    const std::uint32_t src_cp = std::max<std::uint32_t>(1U, src.topology.config.resolved_kv_cp());
    const std::uint32_t dst_cp = std::max<std::uint32_t>(1U, dst.topology.config.resolved_kv_cp());
    const std::uint32_t period = std::lcm(src_cp, dst_cp);

    // Filter participating ranks by replica_id.
    std::vector<RankId> src_ranks;
    for (RankId r = 0; r < src.topology.world_size(); ++r) {
        const auto& id = src.topology.rank(r);
        if (id.dp.rank == opts.src_replica_id) {
            src_ranks.push_back(r);
        }
    }
    std::vector<RankId> dst_ranks;
    for (RankId r = 0; r < dst.topology.world_size(); ++r) {
        const auto& id = dst.topology.rank(r);
        if (id.dp.rank == opts.dst_replica_id) {
            dst_ranks.push_back(r);
        }
    }
    if (src_ranks.empty() || dst_ranks.empty()) {
        throw std::invalid_argument("compile_pd_remap: empty participating rank set");
    }

    const bool use_draft = opts.include_draft && src.draft_abi_hash != Hash128{} &&
                           src.draft_abi_hash == dst.draft_abi_hash;

    PdRemapPlan plan;
    plan.block_tokens   = dst.block_tokens;
    plan.src_kv_cp_size = src_cp;
    plan.dst_kv_cp_size = dst_cp;
    plan.cp_period      = period;
    plan.includes_draft = use_draft;
    plan.dst_ranks      = dst_ranks;
    plan.paged_ops.resize(dst_ranks.size() * period);
    plan.state_ops.resize(dst_ranks.size());
    const bool encoder_only = opts.state_transfer_mode == PdStateTransferMode::EncoderRegion1Only;
    if (encoder_only) {
        if (!opts.bridge_row_bytes) throw std::invalid_argument("Missing bridge row size");
        plan.bridge_row_bytes = opts.bridge_row_bytes;
    }

    // -------------------------------------------------------------------------
    // 1. Paged tracks remap per (dst_rank, cp_phase)
    // -------------------------------------------------------------------------
    for (std::size_t di = 0; di < dst_ranks.size(); ++di) {
        const RankId dr       = dst_ranks[di];
        const auto& did       = dst.topology.rank(dr);
        const auto& d_layout  = dst.rank_layouts[dr];
        plan.dst_cp_ranks.push_back(did.kv_cp.rank);
        if (encoder_only) {
            const auto source = std::ranges::find_if(src_ranks, [&](RankId sr) {
                const auto& id = src.topology.rank(sr);
                return id.pcp.rank + 1 == id.pcp.size && id.pp.rank + 1 == id.pp.size &&
                       id.tp.rank == did.tp.rank % id.tp.size;
            });
            if (source == src_ranks.end()) throw std::invalid_argument("Missing bridge producer");
            plan.bridge_sources.push_back(*source);
        }

        for (std::uint32_t phase = 0; phase < period; ++phase) {
            if ((phase % dst_cp) != did.kv_cp.rank) continue;

            std::vector<PdRemapOp> phase_ops;
            for (const auto& d_tr : d_layout.tracks) {
                if (d_tr.optional_on_prefill && !use_draft) continue;

                // Collect source ranks owning this phase's cp_rank and having this track.
                std::vector<RankId> cp_src_ranks;
                for (RankId sr : src_ranks) {
                    if ((phase % src_cp) != src.topology.rank(sr).kv_cp.rank) continue;
                    if (find_track_by_name(src.rank_layouts[sr], d_tr.name) != nullptr) {
                        cp_src_ranks.push_back(sr);
                    }
                }
                if (cp_src_ranks.empty()) {
                    if (d_tr.optional_on_prefill) continue;
                    throw std::invalid_argument(
                        "compile_pd_remap: source missing required paged track " + d_tr.name);
                }

                const context::StorageTier dst_tier = tier_of_residency(d_tr.residency);

                for (const auto& d_pl : d_tr.planes) {
                    if (d_pl.logical_layers.empty() || d_pl.head_end <= d_pl.head_begin) continue;

                    for (std::size_t d_li = 0; d_li < d_pl.logical_layers.size(); ++d_li) {
                        const std::uint32_t g_layer = d_pl.logical_layers[d_li];
                        // Track coverage of every destination head [d_pl.head_begin, d_pl.head_end).
                        const std::uint32_t d_heads = d_pl.head_end - d_pl.head_begin;
                        std::vector<std::uint8_t> covered(d_heads, 0U);

                        // Gather all candidate source slices covering (g_layer, [hb, he)).
                        for (std::uint32_t h_off = 0; h_off < d_heads;) {
                            const std::uint32_t g_head = d_pl.head_begin + h_off;
                            // Find matching source ranks for (g_layer, g_head).
                            struct Candidate {
                                RankId sr;
                                std::uint32_t src_track_id;
                                context::StorageTier src_tier;
                                std::size_t s_li;
                                const PlanePlacementDesc* s_pl;
                            };
                            std::vector<Candidate> cands;
                            for (RankId sr : cp_src_ranks) {
                                const auto* s_tr =
                                    find_track_by_name(src.rank_layouts[sr], d_tr.name);
                                if (!s_tr) continue;
                                const auto* s_pl = find_plane_by_name(*s_tr, d_pl.name);
                                if (!s_pl) continue;
                                const std::size_t s_li =
                                    find_layer_index(s_pl->logical_layers, g_layer);
                                if (s_li == SIZE_MAX) continue;
                                if (g_head < s_pl->head_begin || g_head >= s_pl->head_end) continue;
                                if (s_pl->dtype != d_pl.dtype || s_pl->quant != d_pl.quant ||
                                    s_pl->hadamard != d_pl.hadamard ||
                                    s_pl->head_stride_bytes != d_pl.head_stride_bytes) {
                                    throw std::invalid_argument(
                                        "compile_pd_remap: plane ABI mismatch on " + d_tr.name +
                                        "." + d_pl.name);
                                }
                                cands.push_back(Candidate{sr, s_tr->track_id,
                                                          tier_of_residency(s_tr->residency), s_li,
                                                          s_pl});
                            }
                            if (cands.empty()) {
                                throw std::invalid_argument(
                                    "compile_pd_remap: uncovered paged slice track=" + d_tr.name +
                                    " plane=" + d_pl.name + " layer=" + std::to_string(g_layer) +
                                    " head=" + std::to_string(g_head));
                            }
                            // Deterministically load-balance replicated sources across (phase, layer).
                            const auto& chosen =
                                cands[(phase + g_layer + di) % cands.size()];
                            const std::uint32_t span_end =
                                std::min(d_pl.head_end, chosen.s_pl->head_end);
                            const std::uint32_t span_heads = span_end - g_head;

                            const std::uint64_t src_off =
                                chosen.s_pl->plane_offset_bytes +
                                chosen.s_li * chosen.s_pl->layer_stride_bytes +
                                static_cast<std::uint64_t>(g_head - chosen.s_pl->head_begin) *
                                    chosen.s_pl->head_stride_bytes;
                            const std::uint64_t dst_off =
                                d_pl.plane_offset_bytes + d_li * d_pl.layer_stride_bytes +
                                static_cast<std::uint64_t>(h_off) * d_pl.head_stride_bytes;
                            const std::size_t copy_bytes =
                                static_cast<std::size_t>(span_heads) * d_pl.head_stride_bytes;

                            phase_ops.push_back(PdRemapOp{
                                chosen.sr,
                                dr,
                                src.topology.rank(chosen.sr).kv_cp.rank,
                                chosen.src_tier,
                                dst_tier,
                                chosen.src_track_id,
                                d_tr.track_id,
                                PdTransferOp{src_off, dst_off, copy_bytes, 0U, 0U, 1U},
                            });
                            for (std::uint32_t k = 0; k < span_heads; ++k) {
                                covered[h_off + k] = 1U;
                            }
                            h_off += span_heads;
                        }
                        for (std::uint8_t c : covered) {
                            if (!c) {
                                throw std::logic_error(
                                    "compile_pd_remap: incomplete head coverage on " + d_tr.name);
                            }
                        }
                    }
                }
            }
            plan.paged_ops[di * period + phase] = coalesce_remap_ops(std::move(phase_ops));
        }

        // ---------------------------------------------------------------------
        // 2. StateImage fields remap per dst_rank (1D contiguous & 2D multi-segment!)
        // ---------------------------------------------------------------------
        if (opts.state_transfer_mode == PdStateTransferMode::None) continue;
        std::vector<PdRemapOp> st_ops;
        for (const auto& d_sf : d_layout.state_fields) {
            if (d_sf.optional_on_prefill && !use_draft) continue;
            if (d_sf.logical_layers.empty()) continue;
            if (encoder_only && std::ranges::none_of(src_ranks, [&](RankId sr) {
                    return find_state_field_by_name(src.rank_layouts[sr], d_sf.name);
                }))
                continue; // Decoder-only region is initialized by the first decode-side prefill.

            // Prefer source ranks matching kv_cp (then pcp) when replicated across CP, while
            // preserving coverage for TP-sharded StateImage fields distributed across DCP ranks
            // (DCP shares the TP axis and does not replicate TP-sharded linear/SWA state).
            const std::uint32_t target_src_cp = did.kv_cp.rank % src_cp;
            const std::uint32_t src_pcp =
                std::max<std::uint32_t>(1U, src.topology.config.pcp_size);
            const std::uint32_t target_src_pcp = did.pcp.rank % src_pcp;

            for (std::size_t d_li = 0; d_li < d_sf.logical_layers.size(); ++d_li) {
                const std::uint32_t g_layer = d_sf.logical_layers[d_li];
                for (const auto& d_seg : d_sf.segments) {
                    if (d_seg.head_end <= d_seg.head_begin) continue;
                    const std::uint32_t d_heads = d_seg.head_end - d_seg.head_begin;

                    for (std::uint32_t h_off = 0; h_off < d_heads;) {
                        const std::uint32_t g_head = d_seg.head_begin + h_off;
                        struct SCand {
                            RankId sr;
                            std::size_t s_li;
                            const StateFieldPdPlacement* s_sf;
                            const StateSegmentDesc* s_seg;
                        };
                        std::vector<SCand> cands;
                        for (RankId sr : src_ranks) {
                            const auto& sid = src.topology.rank(sr);
                            if (encoder_only && sid.pcp.rank + 1 != sid.pcp.size) continue;
                            const auto* s_sf =
                                find_state_field_by_name(src.rank_layouts[sr], d_sf.name);
                            if (!s_sf) continue;
                            const std::size_t s_li =
                                find_layer_index(s_sf->logical_layers, g_layer);
                            if (s_li == SIZE_MAX) continue;
                            const auto* s_seg = find_segment_by_name(*s_sf, d_seg.segment_name);
                            if (!s_seg) continue;
                            if (g_head < s_seg->head_begin || g_head >= s_seg->head_end) continue;
                            if (s_sf->dtype != d_sf.dtype ||
                                s_sf->rows_per_layer != d_sf.rows_per_layer ||
                                s_seg->bytes_per_head != d_seg.bytes_per_head) {
                                throw std::invalid_argument(
                                    "compile_pd_remap: state field ABI mismatch on " + d_sf.name +
                                    "." + d_seg.segment_name);
                            }
                            cands.push_back(SCand{sr, s_li, s_sf, s_seg});
                        }
                        if (cands.empty()) {
                            if (d_sf.optional_on_prefill) break;
                            throw std::invalid_argument(
                                "compile_pd_remap: uncovered state slice field=" + d_sf.name +
                                " seg=" + d_seg.segment_name + " layer=" + std::to_string(g_layer) +
                                " head=" + std::to_string(g_head));
                        }
                        std::vector<SCand> preferred;
                        for (const auto& cand : cands) {
                            if (src.topology.rank(cand.sr).kv_cp.rank == target_src_cp) {
                                preferred.push_back(cand);
                            }
                        }
                        if (preferred.empty() && src_pcp > 1U) {
                            for (const auto& cand : cands) {
                                if (src.topology.rank(cand.sr).pcp.rank == target_src_pcp) {
                                    preferred.push_back(cand);
                                }
                            }
                        }
                        const auto& pool   = preferred.empty() ? cands : preferred;
                        const auto& chosen = pool[encoder_only ? did.tp.rank % pool.size()
                                                               : (g_layer + di) % pool.size()];
                        const std::uint32_t span_end =
                            std::min(d_seg.head_end, chosen.s_seg->head_end);
                        const std::uint32_t span_heads = span_end - g_head;

                        const std::uint64_t src_off =
                            chosen.s_sf->field_offset_bytes +
                            chosen.s_li * chosen.s_sf->layer_stride_bytes +
                            chosen.s_seg->row_offset_bytes +
                            static_cast<std::uint64_t>(g_head - chosen.s_seg->head_begin) *
                                chosen.s_seg->bytes_per_head;
                        const std::uint64_t dst_off =
                            d_sf.field_offset_bytes + d_li * d_sf.layer_stride_bytes +
                            d_seg.row_offset_bytes +
                            static_cast<std::uint64_t>(h_off) * d_seg.bytes_per_head;
                        const std::size_t row_copy_bytes =
                            static_cast<std::size_t>(span_heads) * d_seg.bytes_per_head;

                        PdTransferOp op{};
                        op.src_offset = src_off;
                        op.dst_offset = dst_off;
                        op.bytes      = row_copy_bytes;
                        if (d_sf.rows_per_layer > 1U) {
                            op.height    = d_sf.rows_per_layer;
                            op.src_pitch = chosen.s_sf->row_pitch_bytes;
                            op.dst_pitch = d_sf.row_pitch_bytes;
                            if (op.bytes == op.src_pitch && op.bytes == op.dst_pitch) {
                                op.bytes *= op.height;
                                op.height    = 1U;
                                op.src_pitch = 0U;
                                op.dst_pitch = 0U;
                            }
                        } else {
                            op.height = 1U;
                        }
                        st_ops.push_back(PdRemapOp{
                            chosen.sr,
                            dr,
                            src.topology.rank(chosen.sr).kv_cp.rank,
                            context::StorageTier::Device,
                            context::StorageTier::Device,
                            context::kStateTrackId,
                            context::kStateTrackId,
                            op,
                        });
                        h_off += span_heads;
                    }
                }
            }
        }
        plan.state_ops[di] = coalesce_remap_ops(std::move(st_ops));
        if (encoder_only && plan.state_ops[di].empty())
            throw std::invalid_argument("Missing encoder state coverage");
    }

    return plan;
}

std::vector<PdRankPeerTransfer>
materialize_pd_transfers(const PdRemapPlan& plan, const PdContextManifest& src_manifest,
                         std::span<const context::ExportedTrackBlocks> dst_tracks,
                         std::optional<context::SlotRef> dst_state_slot,
                         std::uint64_t dst_bridge_offset,
                         std::span<const context::SlotRef> dst_cp_states) {
    const bool bridge = src_manifest.pd_handoff_mode == PdHandoffMode::EncoderBridge;
    if (bridge != !plan.bridge_sources.empty() ||
        (bridge && (dst_bridge_offset == context::kInvalidByteOffset ||
                    src_manifest.bridge_arena_offset == context::kInvalidByteOffset ||
                    !src_manifest.bridge_tokens ||
                    src_manifest.bridge_tokens > src_manifest.prompt_tokens_covered ||
                    src_manifest.bridge_tokens > src_manifest.tail_image_mask.size() * 8 ||
                    plan.bridge_row_bytes > SIZE_MAX / src_manifest.bridge_tokens)))
        throw std::invalid_argument("Invalid PD bridge manifest");
    if (!dst_cp_states.empty() && dst_cp_states.size() != plan.dst_kv_cp_size)
        throw std::invalid_argument("Incomplete destination state bases");
    // Map (dst_rank, src_rank, src_tier, dst_tier) -> vector<PdTransferOp>
    using GroupKey = std::tuple<RankId, RankId, context::StorageTier, context::StorageTier>;
    std::map<GroupKey, std::vector<PdTransferOp>> grouped;

    // Build fast lookup from src_track_id -> PdManifestTrackBlocks*
    std::unordered_map<std::uint32_t, const PdManifestTrackBlocks*> src_track_map;
    for (const auto& st : src_manifest.tracks) { src_track_map[st.track_id] = &st; }

    // 1. Paged tracks (skip locally cached prefix blocks < dst_tracks[t].published_blocks!)
    for (std::size_t di = 0; di < plan.dst_ranks.size(); ++di) {
        std::uint32_t max_blocks = 0U;
        for (const auto& dt : dst_tracks) {
            max_blocks = std::max<std::uint32_t>(max_blocks, static_cast<std::uint32_t>(dt.blocks.size()));
        }
        for (std::uint32_t b = 0; b < max_blocks; ++b) {
            const auto ops = plan.paged_ops_for(di, b);
            for (const auto& rop : ops) {
                if (rop.dst_track_id >= dst_tracks.size()) continue;
                const auto& dt = dst_tracks[rop.dst_track_id];
                // Prefix-Delta skip: already resident locally in D's Radix tree!
                if (b < dt.published_blocks || b >= dt.blocks.size()) continue;
                const auto& dst_slot = dt.blocks[b];
                if (!dst_slot.valid()) continue;

                const auto sit = src_track_map.find(rop.src_track_id);
                if (sit == src_track_map.end()) continue;
                const auto& st = *sit->second;
                if (b >= st.page_offsets_256.size()) continue;
                const std::uint32_t raw_src = st.page_offsets_256[b];
                if (raw_src == context::PageOffset256::kInvalidRaw) continue;

                const std::uint64_t src_base = context::PageOffset256{raw_src}.bytes();
                const std::uint64_t dst_base = dst_slot.byte_offset;
                const context::StorageTier src_tier =
                    (b < st.tiers.size() && st.tiers[b] != 0U) ? context::StorageTier::Host
                                                               : rop.src_tier;

                PdTransferOp concrete = rop.op;
                concrete.src_offset += src_base;
                concrete.dst_offset += dst_base;
                grouped[GroupKey{rop.dst_rank, rop.src_rank, src_tier, dst_slot.tier}].push_back(
                    concrete);
            }
        }

        // State and bridge are independent of the paged prefix hit.
        if (!dst_cp_states.empty()) dst_state_slot = dst_cp_states[plan.dst_cp_ranks.at(di)];
        const auto sops = plan.state_ops_for(di);
        if (!sops.empty()) {
            if (!dst_state_slot || !dst_state_slot->valid())
                throw std::invalid_argument("Missing PD destination state");
            for (const auto& rop : sops) {
                const std::uint32_t src_cp_idx = rop.src_kv_cp_rank;
                if (src_cp_idx >= src_manifest.state_byte_offsets.size())
                    throw std::invalid_argument("Missing PD source CP state");
                const std::uint64_t src_st_base = src_manifest.state_byte_offsets[src_cp_idx];
                if (src_st_base == context::kInvalidByteOffset)
                    throw std::invalid_argument("Missing PD source state");

                PdTransferOp concrete = rop.op;
                concrete.src_offset += src_st_base;
                concrete.dst_offset += dst_state_slot->byte_offset;
                grouped[GroupKey{rop.dst_rank, rop.src_rank, rop.src_tier, dst_state_slot->tier}]
                    .push_back(concrete);
            }
        }
        if (bridge) {
            grouped[{plan.dst_ranks[di], plan.bridge_sources[di], context::StorageTier::Device,
                     context::StorageTier::Device}]
                .push_back({src_manifest.bridge_arena_offset, dst_bridge_offset,
                            src_manifest.bridge_tokens * plan.bridge_row_bytes});
        }
    }

    std::vector<PdRankPeerTransfer> result;
    result.reserve(grouped.size());
    for (auto& [key, ops] : grouped) {
        auto merged = coalesce_transfer_ops(std::move(ops));
        if (merged.empty()) continue;
        result.push_back(PdRankPeerTransfer{
            std::get<0>(key),
            std::get<1>(key),
            std::get<2>(key),
            std::get<3>(key),
            std::move(merged),
        });
    }
    return result;
}

// =============================================================================
// Binary Codecs for PdInstanceLayout & PdContextManifest (RLE compressed)
// =============================================================================
namespace {
constexpr std::uint32_t kPdLayoutMagic   = 0x50444C32U; // "PDL2"
constexpr std::uint32_t kPdManifestMagic = 0x50444D33U; // "PDM3"
} // namespace

std::vector<std::byte> encode_pd_instance_layout(const PdInstanceLayout& l) {
    BinWriter w;
    w.u32(kPdLayoutMagic);
    w.hash128(l.logical_abi_hash);
    w.hash128(l.draft_abi_hash);
    w.u32(l.block_tokens);

    const auto& pc = l.topology.config;
    w.u32(pc.dp_size);
    w.u32(pc.pp_size);
    w.u32(pc.pcp_size);
    w.u32(pc.tp_size);
    w.u32(pc.dcp_size);
    w.u32(pc.sp_size);
    w.u32(pc.ep_size);
    w.u32(pc.etp_size);
    w.u32(pc.vocab_tp_size);
    w.u32(pc.ranks_per_node);
    w.u32(pc.ranks_per_clique);
    w.u32(static_cast<std::uint32_t>(pc.stage_layers.size()));
    for (const auto& sl : pc.stage_layers) {
        w.u32(sl.begin);
        w.u32(sl.end);
    }

    w.u32(static_cast<std::uint32_t>(l.rank_layouts.size()));
    for (const auto& rl : l.rank_layouts) {
        w.str(rl.architecture);
        w.str(rl.model_id);
        w.hash128(rl.logical_abi_hash);
        w.hash128(rl.draft_abi_hash);
        w.u32(rl.block_tokens);
        w.u8(static_cast<std::uint8_t>(rl.state_persistence));
        w.u32(rl.exact_receptive_tokens);

        w.u32(static_cast<std::uint32_t>(rl.tracks.size()));
        for (const auto& tr : rl.tracks) {
            w.u32(tr.track_id);
            w.str(tr.name);
            w.u8(tr.optional_on_prefill ? 1U : 0U);
            w.u8(static_cast<std::uint8_t>(tr.residency));
            w.u32(tr.block_tokens);
            w.u32(tr.sliding_window_blocks);
            w.u32(static_cast<std::uint32_t>(tr.planes.size()));
            for (const auto& pl : tr.planes) {
                w.str(pl.name);
                w.u32(static_cast<std::uint32_t>(pl.logical_layers.size()));
                for (std::uint32_t ll : pl.logical_layers) w.u32(ll);
                w.u32(pl.global_heads);
                w.u32(pl.head_begin);
                w.u32(pl.head_end);
                w.u8(pl.head_replicated ? 1U : 0U);
                w.u32(pl.tokens_per_row);
                w.u64(pl.row_bytes);
                w.u64(pl.head_stride_bytes);
                w.u64(pl.layer_stride_bytes);
                w.u64(pl.plane_offset_bytes);
                w.u8(static_cast<std::uint8_t>(pl.dtype));
                w.u8(static_cast<std::uint8_t>(pl.quant));
                w.u8(pl.hadamard ? 1U : 0U);
            }
        }

        w.u32(static_cast<std::uint32_t>(rl.state_fields.size()));
        for (const auto& sf : rl.state_fields) {
            w.u32(sf.field_idx);
            w.str(sf.name);
            w.u8(sf.optional_on_prefill ? 1U : 0U);
            w.u8(static_cast<std::uint8_t>(sf.dtype));
            w.u32(static_cast<std::uint32_t>(sf.logical_layers.size()));
            for (std::uint32_t ll : sf.logical_layers) w.u32(ll);
            w.u64(sf.field_offset_bytes);
            w.u64(sf.layer_stride_bytes);
            w.u32(sf.rows_per_layer);
            w.u64(sf.row_pitch_bytes);
            w.u32(static_cast<std::uint32_t>(sf.segments.size()));
            for (const auto& seg : sf.segments) {
                w.str(seg.segment_name);
                w.u64(seg.row_offset_bytes);
                w.u32(seg.global_heads);
                w.u32(seg.head_begin);
                w.u32(seg.head_end);
                w.u8(seg.head_replicated ? 1U : 0U);
                w.u64(seg.bytes_per_head);
            }
        }
    }
    return std::move(w.buf);
}

PdInstanceLayout decode_pd_instance_layout(std::span<const std::byte> bytes) {
    BinReader r{bytes, 0};
    if (r.u32() != kPdLayoutMagic) {
        throw std::runtime_error("decode_pd_instance_layout: bad magic");
    }
    PdInstanceLayout l;
    l.logical_abi_hash = r.hash128();
    l.draft_abi_hash   = r.hash128();
    l.block_tokens     = r.u32();

    ParallelConfig pc{};
    pc.dp_size          = r.u32();
    pc.pp_size          = r.u32();
    pc.pcp_size         = r.u32();
    pc.tp_size          = r.u32();
    pc.dcp_size         = r.u32();
    pc.sp_size          = r.u32();
    pc.ep_size          = r.u32();
    pc.etp_size         = r.u32();
    pc.vocab_tp_size    = r.u32();
    pc.ranks_per_node   = r.u32();
    pc.ranks_per_clique = r.u32();
    const std::uint32_t sl_n = r.u32();
    pc.stage_layers.resize(sl_n);
    for (std::uint32_t i = 0; i < sl_n; ++i) {
        pc.stage_layers[i].begin = r.u32();
        pc.stage_layers[i].end   = r.u32();
    }
    l.topology = build_topology(pc);

    const std::uint32_t rl_n = r.u32();
    l.rank_layouts.resize(rl_n);
    for (std::uint32_t i = 0; i < rl_n; ++i) {
        auto& rl                  = l.rank_layouts[i];
        rl.architecture           = r.str();
        rl.model_id               = r.str();
        rl.logical_abi_hash       = r.hash128();
        rl.draft_abi_hash         = r.hash128();
        rl.block_tokens           = r.u32();
        rl.state_persistence      = static_cast<context::StatePersistence>(r.u8());
        rl.exact_receptive_tokens = r.u32();

        const std::uint32_t tn = r.u32();
        rl.tracks.resize(tn);
        for (std::uint32_t ti = 0; ti < tn; ++ti) {
            auto& tr                 = rl.tracks[ti];
            tr.track_id              = r.u32();
            tr.name                  = r.str();
            tr.optional_on_prefill   = (r.u8() != 0U);
            tr.residency             = static_cast<context::TrackResidency>(r.u8());
            tr.block_tokens          = r.u32();
            tr.sliding_window_blocks = r.u32();
            const std::uint32_t pn   = r.u32();
            tr.planes.resize(pn);
            for (std::uint32_t pi = 0; pi < pn; ++pi) {
                auto& pl                 = tr.planes[pi];
                pl.name                  = r.str();
                const std::uint32_t ln   = r.u32();
                pl.logical_layers.resize(ln);
                for (std::uint32_t li = 0; li < ln; ++li) pl.logical_layers[li] = r.u32();
                pl.global_heads       = r.u32();
                pl.head_begin         = r.u32();
                pl.head_end           = r.u32();
                pl.head_replicated    = (r.u8() != 0U);
                pl.tokens_per_row     = r.u32();
                pl.row_bytes          = static_cast<std::size_t>(r.u64());
                pl.head_stride_bytes  = static_cast<std::size_t>(r.u64());
                pl.layer_stride_bytes = static_cast<std::size_t>(r.u64());
                pl.plane_offset_bytes = static_cast<std::size_t>(r.u64());
                pl.dtype              = static_cast<DType>(r.u8());
                pl.quant              = static_cast<context::KvQuantFormat>(r.u8());
                pl.hadamard           = (r.u8() != 0U);
            }
        }

        const std::uint32_t sfn = r.u32();
        rl.state_fields.resize(sfn);
        for (std::uint32_t si = 0; si < sfn; ++si) {
            auto& sf                = rl.state_fields[si];
            sf.field_idx            = r.u32();
            sf.name                 = r.str();
            sf.optional_on_prefill  = (r.u8() != 0U);
            sf.dtype                = static_cast<DType>(r.u8());
            const std::uint32_t ln  = r.u32();
            sf.logical_layers.resize(ln);
            for (std::uint32_t li = 0; li < ln; ++li) sf.logical_layers[li] = r.u32();
            sf.field_offset_bytes   = static_cast<std::size_t>(r.u64());
            sf.layer_stride_bytes   = static_cast<std::size_t>(r.u64());
            sf.rows_per_layer       = r.u32();
            sf.row_pitch_bytes      = static_cast<std::size_t>(r.u64());
            const std::uint32_t sgn = r.u32();
            sf.segments.resize(sgn);
            for (std::uint32_t gi = 0; gi < sgn; ++gi) {
                auto& seg            = sf.segments[gi];
                seg.segment_name     = r.str();
                seg.row_offset_bytes = static_cast<std::size_t>(r.u64());
                seg.global_heads     = r.u32();
                seg.head_begin       = r.u32();
                seg.head_end         = r.u32();
                seg.head_replicated  = (r.u8() != 0U);
                seg.bytes_per_head   = static_cast<std::size_t>(r.u64());
            }
        }
    }
    return l;
}

std::vector<std::byte> encode_pd_context_manifest(const PdContextManifest& mf) {
    BinWriter w;
    w.u32(kPdManifestMagic);
    w.u32(mf.prompt_tokens_covered);
    w.u32(mf.src_replica_id);
    w.u32(mf.src_kv_cp_size);
    w.u8(mf.has_draft_context ? 1U : 0U);
    w.u8(static_cast<std::uint8_t>(mf.pd_handoff_mode));
    w.u64(mf.bridge_arena_offset);
    w.u32(mf.bridge_tokens);
    w.u32(mf.encoder_swa_valid_floor);
    for (auto bits : mf.tail_image_mask) w.u8(bits);
    w.u8(mf.decoder_truncated);
    w.hash128(mf.logical_abi_hash);
    w.hash128(mf.draft_abi_hash);

    w.u32(static_cast<std::uint32_t>(mf.tracks.size()));
    for (const auto& tr : mf.tracks) {
        w.u32(tr.track_id);
        w.u32(tr.published_blocks);
        w.u32(tr.total_blocks);
        // Constant-stride RLE compression for page_offsets_256 (collapses sequential slab pages!)
        struct Run {
            std::uint32_t start  = 0;
            std::int32_t stride  = 0;
            std::uint32_t count  = 0;
        };
        std::vector<Run> runs;
        const auto& offs = tr.page_offsets_256;
        std::size_t i    = 0;
        while (i < offs.size()) {
            const std::uint32_t s0 = offs[i];
            if (i + 1U < offs.size() && s0 != context::PageOffset256::kInvalidRaw &&
                offs[i + 1U] != context::PageOffset256::kInvalidRaw) {
                const std::int64_t diff =
                    static_cast<std::int64_t>(offs[i + 1U]) - static_cast<std::int64_t>(s0);
                if (diff >= INT32_MIN && diff <= INT32_MAX) {
                    std::uint32_t cnt = 2U;
                    while (i + cnt < offs.size() &&
                           offs[i + cnt] != context::PageOffset256::kInvalidRaw &&
                           static_cast<std::int64_t>(offs[i + cnt]) -
                                   static_cast<std::int64_t>(offs[i + cnt - 1U]) ==
                               diff) {
                        ++cnt;
                    }
                    runs.push_back(Run{s0, static_cast<std::int32_t>(diff), cnt});
                    i += cnt;
                    continue;
                }
            }
            // Also collapse repeated kInvalidRaw runs.
            std::uint32_t cnt = 1U;
            while (i + cnt < offs.size() && offs[i + cnt] == s0) ++cnt;
            runs.push_back(Run{s0, 0, cnt});
            i += cnt;
        }
        w.u32(static_cast<std::uint32_t>(runs.size()));
        for (const auto& rn : runs) {
            w.u32(rn.start);
            w.u32(static_cast<std::uint32_t>(rn.stride));
            w.u32(rn.count);
        }

        const bool any_host = std::any_of(tr.tiers.begin(), tr.tiers.end(),
                                          [](std::uint8_t v) { return v != 0U; });
        w.u32(any_host ? static_cast<std::uint32_t>(tr.tiers.size()) : 0U);
        if (any_host) {
            for (std::uint8_t v : tr.tiers) w.u8(v);
        }
    }

    w.u32(static_cast<std::uint32_t>(mf.state_byte_offsets.size()));
    for (std::uint64_t off : mf.state_byte_offsets) w.u64(off);
    return std::move(w.buf);
}

PdContextManifest decode_pd_context_manifest(std::span<const std::byte> bytes) {
    BinReader r{bytes, 0};
    if (r.u32() != kPdManifestMagic) {
        throw std::runtime_error("decode_pd_context_manifest: bad magic");
    }
    PdContextManifest mf;
    mf.prompt_tokens_covered = r.u32();
    mf.src_replica_id        = r.u32();
    mf.src_kv_cp_size        = r.u32();
    mf.has_draft_context     = (r.u8() != 0U);
    mf.pd_handoff_mode       = static_cast<PdHandoffMode>(r.u8());
    if (mf.pd_handoff_mode > PdHandoffMode::EncoderBridge)
        throw std::invalid_argument("Invalid PD handoff mode");
    mf.bridge_arena_offset     = r.u64();
    mf.bridge_tokens           = r.u32();
    mf.encoder_swa_valid_floor = r.u32();
    for (auto& bits : mf.tail_image_mask) bits = r.u8();
    mf.decoder_truncated     = r.u8() != 0;
    mf.logical_abi_hash      = r.hash128();
    mf.draft_abi_hash        = r.hash128();

    const std::uint32_t tn = r.u32();
    mf.tracks.resize(tn);
    for (std::uint32_t ti = 0; ti < tn; ++ti) {
        auto& tr            = mf.tracks[ti];
        tr.track_id         = r.u32();
        tr.published_blocks = r.u32();
        tr.total_blocks     = r.u32();
        const std::uint32_t rn = r.u32();
        tr.page_offsets_256.reserve(tr.total_blocks);
        for (std::uint32_t ri = 0; ri < rn; ++ri) {
            const std::uint32_t start  = r.u32();
            const std::int32_t stride  = static_cast<std::int32_t>(r.u32());
            const std::uint32_t count  = r.u32();
            for (std::uint32_t k = 0; k < count; ++k) {
                if (start == context::PageOffset256::kInvalidRaw) {
                    tr.page_offsets_256.push_back(context::PageOffset256::kInvalidRaw);
                } else {
                    const std::int64_t val =
                        static_cast<std::int64_t>(start) + static_cast<std::int64_t>(stride) * k;
                    tr.page_offsets_256.push_back(static_cast<std::uint32_t>(val));
                }
            }
        }
        const std::uint32_t tier_n = r.u32();
        tr.tiers.resize(tier_n);
        for (std::uint32_t i = 0; i < tier_n; ++i) tr.tiers[i] = r.u8();
    }

    const std::uint32_t st_n = r.u32();
    mf.state_byte_offsets.resize(st_n);
    for (std::uint32_t i = 0; i < st_n; ++i) mf.state_byte_offsets[i] = r.u64();
    return mf;
}


std::vector<std::byte> encode_pd_endpoint_layout(const PdEndpointLayout& layout) {
    PdInstanceLayout inst{};
    ParallelConfig pcfg{};
    inst.topology         = build_topology(pcfg);
    inst.logical_abi_hash = layout.logical_abi_hash;
    inst.draft_abi_hash   = layout.draft_abi_hash;
    inst.block_tokens     = layout.block_tokens;
    inst.rank_layouts.push_back(layout);
    return encode_pd_instance_layout(inst);
}

PdEndpointLayout decode_pd_endpoint_layout(std::span<const std::byte> bytes) {
    auto inst = decode_pd_instance_layout(bytes);
    if (inst.rank_layouts.empty()) {
        throw std::runtime_error("decode_pd_endpoint_layout: empty rank_layouts");
    }
    return std::move(inst.rank_layouts[0]);
}

} // namespace ninfer::model
