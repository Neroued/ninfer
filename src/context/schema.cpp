#include "ninfer/context/schema.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace ninfer::context {
namespace {

std::size_t align_up(std::size_t value, std::size_t alignment) {
    const std::size_t mask = alignment - 1;
    if (value > std::numeric_limits<std::size_t>::max() - mask) {
        throw std::overflow_error("ContextSchema alignment overflow");
    }
    return (value + mask) & ~mask;
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
    if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
        throw std::overflow_error(what);
    }
    return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* what) {
    if (a > std::numeric_limits<std::size_t>::max() - b) { throw std::overflow_error(what); }
    return a + b;
}

void hash_u64(Hasher128& hasher, std::uint64_t value) noexcept {
    hasher.update(std::as_bytes(std::span(&value, 1)));
}

void validate_alignment(std::size_t alignment, const std::string& label) {
    if (alignment == 0 || !std::has_single_bit(alignment)) {
        throw std::invalid_argument("ContextSchema alignment must be power of two: " + label);
    }
}

struct SlabChoice {
    std::uint32_t chunks = 1;
    std::size_t bytes    = kChunkBytes;
    std::uint32_t slots  = 1;
    double waste_ratio   = 0.0;
};

SlabChoice choose_paged_slab_layout(std::size_t stride_bytes, std::uint32_t max_k) {
    if (stride_bytes == 0) {
        throw std::invalid_argument("ContextSchema record stride must be positive");
    }
    const std::size_t max_slab_bytes = static_cast<std::size_t>(max_k) * kChunkBytes;
    if (stride_bytes > max_slab_bytes) {
        const std::size_t chunks_sz = (stride_bytes + kChunkBytes - 1) / kChunkBytes;
        if (chunks_sz > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("ContextSchema record exceeds chunk range");
        }
        const auto chunks       = static_cast<std::uint32_t>(chunks_sz);
        const std::size_t bytes = static_cast<std::size_t>(chunks) * kChunkBytes;
        const double waste =
            static_cast<double>(bytes - stride_bytes) / static_cast<double>(bytes);
        return {chunks, bytes, 1, waste};
    }

    SlabChoice best{};
    bool found = false;
    // Pick minimal waste across k in [1..max_k], preferring smaller k when within 0.5% waste
    // so tail slabs remain agile under waterline retraction.
    constexpr double kSmallKPreferBand = 0.005;
    for (std::uint32_t k = 1; k <= max_k; ++k) {
        const std::size_t bytes = static_cast<std::size_t>(k) * kChunkBytes;
        const std::size_t slots = bytes / stride_bytes;
        if (slots == 0) continue;
        if (slots > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("ContextSchema slots_per_slab overflow");
        }
        const std::size_t used = slots * stride_bytes;
        const double waste     = static_cast<double>(bytes - used) / static_cast<double>(bytes);
        if (!found || waste + kSmallKPreferBand < best.waste_ratio) {
            best  = {k, bytes, static_cast<std::uint32_t>(slots), waste};
            found = true;
        }
    }
    return best;
}

std::size_t compute_plane_bytes(const PlaneDesc& p, std::uint32_t block_tokens) {
    if (p.explicit_bytes > 0) return p.explicit_bytes;
    if (p.leading_extent == 0 || p.head_extent == 0 || p.tokens_per_row == 0 || p.layers == 0) {
        throw std::invalid_argument("PlaneDesc requires positive geometry or explicit_bytes: " +
                                    p.name);
    }
    if ((block_tokens % p.tokens_per_row) != 0) {
        throw std::invalid_argument("PlaneDesc tokens_per_row must divide block_tokens: " + p.name);
    }
    const std::size_t rows = block_tokens / p.tokens_per_row;
    const std::size_t bits = dtype_bits(p.dtype);
    if (bits == 0) { throw std::invalid_argument("PlaneDesc has unknown DType: " + p.name); }
    const std::size_t row_bits =
        checked_mul(static_cast<std::size_t>(p.leading_extent), bits, "PlaneDesc row bits");
    if ((row_bits % 8) != 0) {
        throw std::invalid_argument("PlaneDesc row bits must be byte-aligned: " + p.name);
    }
    const std::size_t row_bytes   = row_bits / 8;
    const std::size_t head_bytes  = checked_mul(row_bytes, rows, "PlaneDesc head bytes");
    const std::size_t layer_bytes = checked_mul(head_bytes, p.head_extent, "PlaneDesc layer bytes");
    return checked_mul(layer_bytes, p.layers, "PlaneDesc total bytes");
}

} // namespace

PrefixKey compute_next_prefix_key(PrefixKey prev, std::uint32_t block_index,
                                  std::span<const TokenId> block_tokens,
                                  std::span<const MultimodalTag> block_mm_tags,
                                  std::uint64_t namespace_id, Hash128 kv_abi_fingerprint) {
    Hasher128 h;
    hash_u64(h, 0x4E494E464552504BULL); // "NINFERPK"
    hash_u64(h, namespace_id);
    hash_u64(h, kv_abi_fingerprint.lo);
    hash_u64(h, kv_abi_fingerprint.hi);
    hash_u64(h, prev.lo);
    hash_u64(h, prev.hi);
    hash_u64(h, block_index);
    hash_u64(h, block_tokens.size());
    if (!block_tokens.empty()) {
        h.update(std::as_bytes(block_tokens));
    }
    std::uint64_t mm_count = 0;
    for (const auto& tag : block_mm_tags) {
        if (tag.block_index == block_index) {
            hash_u64(h, tag.mm_hash.lo);
            hash_u64(h, tag.mm_hash.hi);
            ++mm_count;
        }
    }
    hash_u64(h, mm_count);
    return h.finish();
}

std::vector<PrefixKey> compute_prefix_keys(std::uint64_t namespace_id, Hash128 kv_abi_fingerprint,
                                           std::uint32_t block_tokens,
                                           std::span<const TokenId> tokens,
                                           std::span<const MultimodalTag> mm_tags) {
    if (block_tokens == 0 || tokens.size() < block_tokens) return {};
    const std::uint32_t num_blocks = static_cast<std::uint32_t>(tokens.size() / block_tokens);

    std::vector<MultimodalTag> sorted_tags;
    std::span<const MultimodalTag> ordered_tags = mm_tags;
    if (mm_tags.size() > 1) {
        bool already_sorted = true;
        for (std::size_t i = 1; i < mm_tags.size(); ++i) {
            if (mm_tags[i].block_index < mm_tags[i - 1].block_index) {
                already_sorted = false;
                break;
            }
        }
        if (!already_sorted) {
            sorted_tags.assign(mm_tags.begin(), mm_tags.end());
            std::stable_sort(sorted_tags.begin(), sorted_tags.end(),
                             [](const MultimodalTag& a, const MultimodalTag& b) {
                                 return a.block_index < b.block_index;
                             });
            ordered_tags = sorted_tags;
        }
    }

    std::vector<PrefixKey> keys;
    keys.reserve(num_blocks);
    PrefixKey prev{};
    std::size_t tag_pos = 0;

    for (std::uint32_t b = 0; b < num_blocks; ++b) {
        while (tag_pos < ordered_tags.size() && ordered_tags[tag_pos].block_index < b) {
            ++tag_pos;
        }
        const std::size_t tag_begin = tag_pos;
        while (tag_pos < ordered_tags.size() && ordered_tags[tag_pos].block_index == b) {
            ++tag_pos;
        }
        const auto blk_span = tokens.subspan(static_cast<std::size_t>(b) * block_tokens,
                                             block_tokens);
        const auto mm_span  = ordered_tags.subspan(tag_begin, tag_pos - tag_begin);
        prev = compute_next_prefix_key(prev, b, blk_span, mm_span, namespace_id, kv_abi_fingerprint);
        keys.push_back(prev);
    }
    return keys;
}

std::uint32_t max_slab_chunks_for_arena(std::size_t arena_bytes) noexcept {
    if (arena_bytes == 0) return kMinPreferredSlabChunks;
    const std::size_t target_bytes = arena_bytes / 256;
    const std::size_t chunks       = target_bytes / kChunkBytes;
    if (chunks <= kMinPreferredSlabChunks) return kMinPreferredSlabChunks;
    if (chunks >= kMaxPreferredSlabChunks) return kMaxPreferredSlabChunks;
    return static_cast<std::uint32_t>(chunks);
}

CompiledContextSchema compile_schema(const ContextSchema& schema,
                                     std::size_t reference_arena_bytes) {
    if (schema.paged_tracks.empty() && !schema.state_image.has_value()) {
        throw std::invalid_argument(
            "ContextSchema must define at least one paged track or a state image");
    }

    const std::uint32_t max_k = max_slab_chunks_for_arena(reference_arena_bytes);

    CompiledContextSchema compiled;
    compiled.model_id   = schema.model_id;
    compiled.kv_abi_tag = schema.kv_abi_tag;
    compiled.paged_tracks.reserve(schema.paged_tracks.size());

    Hasher128 fp;
    hash_u64(fp, 0x4E494E4645524353ULL); // "NINFERCS"
    hash_u64(fp, schema.model_id.size());
    fp.update(schema.model_id);
    hash_u64(fp, schema.kv_abi_tag);
    hash_u64(fp, schema.paged_tracks.size());

    std::unordered_set<std::string> seen_tracks;
    for (std::uint32_t tid = 0; tid < schema.paged_tracks.size(); ++tid) {
        const auto& spec = schema.paged_tracks[tid];
        if (spec.name.empty()) {
            throw std::invalid_argument("PagedTrackSpec name must not be empty");
        }
        if (!seen_tracks.insert(spec.name).second) {
            throw std::invalid_argument("Duplicate PagedTrackSpec name: " + spec.name);
        }
        if (spec.block_tokens == 0) {
            throw std::invalid_argument("PagedTrackSpec block_tokens must be positive: " +
                                        spec.name);
        }
        if (spec.frontier_lag_tokens >= spec.block_tokens ||
            (spec.frontier_lag_tokens &&
             (spec.sliding_window_blocks || spec.residency != TrackResidency::DeviceResident))) {
            throw std::invalid_argument(
                "Shifted tracks require full device history and sub-block lag: " + spec.name);
        }
        if (compiled.block_tokens == 0) {
            compiled.block_tokens = spec.block_tokens;
        } else if (compiled.block_tokens != spec.block_tokens) {
            throw std::invalid_argument(
                "All paged tracks in a ContextSchema must share block_tokens: " + spec.name);
        }
        validate_alignment(spec.alignment, spec.name);
        const std::size_t track_align = std::max<std::size_t>(spec.alignment, 256);

        CompiledPagedTrackLayout layout;
        layout.track_id = tid;
        layout.spec     = spec;

        std::size_t cursor = 0;
        if (!spec.planes.empty()) {
            layout.planes.reserve(spec.planes.size());
            for (const auto& p : spec.planes) {
                validate_alignment(p.alignment, p.name);
                const std::size_t p_align = std::max<std::size_t>(p.alignment, 256);
                cursor                    = align_up(cursor, p_align);
                const std::size_t p_bytes = compute_plane_bytes(p, spec.block_tokens);
                if (p_bytes == 0) {
                    throw std::invalid_argument("PlaneDesc bytes must be positive: " + p.name);
                }
                const std::size_t per_layer = p.layers > 0 ? (p_bytes / p.layers) : p_bytes;
                layout.planes.push_back(CompiledPlaneLayout{p, cursor, p_bytes, per_layer});
                cursor = checked_add(cursor, p_bytes, "PagedTrack plane layout overflow");
            }
            layout.record_bytes = cursor;
        } else {
            if (spec.explicit_record_bytes == 0) {
                throw std::invalid_argument(
                    "PagedTrackSpec requires planes or positive explicit_record_bytes: " +
                    spec.name);
            }
            layout.record_bytes = spec.explicit_record_bytes;
        }

        layout.stride_bytes         = align_up(layout.record_bytes, track_align);
        const auto choice           = choose_paged_slab_layout(layout.stride_bytes, max_k);
        layout.slab_chunks          = choice.chunks;
        layout.slab_bytes           = choice.bytes;
        layout.slots_per_slab       = choice.slots;
        layout.internal_waste_ratio = choice.waste_ratio;

        if (spec.residency == TrackResidency::DeviceResident) {
            if (spec.sliding_window_blocks > 0) {
                compiled.has_windowed_tracks = true;
                compiled.device_windowed_bytes_per_block = checked_add(
                    compiled.device_windowed_bytes_per_block, layout.stride_bytes,
                    "device windowed bytes overflow");
            } else {
                compiled.device_full_bytes_per_block = checked_add(
                    compiled.device_full_bytes_per_block, layout.stride_bytes,
                    "device full bytes overflow");
            }
            compiled.device_paged_bytes_per_block = checked_add(
                compiled.device_paged_bytes_per_block, layout.stride_bytes,
                "device paged bytes overflow");
        } else {
            compiled.has_host_direct_tracks = true;
            compiled.host_direct_bytes_per_block = checked_add(
                compiled.host_direct_bytes_per_block, layout.stride_bytes,
                "host direct bytes overflow");
        }
        compiled.host_paged_bytes_per_block = checked_add(
            compiled.host_paged_bytes_per_block, layout.stride_bytes, "host paged bytes overflow");

        // Hash full ABI details into kv_abi_fingerprint (including dtypes, quants, shapes).
        hash_u64(fp, spec.name.size());
        fp.update(spec.name);
        hash_u64(fp, static_cast<std::uint64_t>(spec.residency));
        hash_u64(fp, spec.block_tokens);
        hash_u64(fp, spec.sliding_window_blocks);
        hash_u64(fp, spec.frontier_lag_tokens);
        hash_u64(fp, layout.stride_bytes);
        hash_u64(fp, layout.planes.size());
        for (const auto& pl : layout.planes) {
            hash_u64(fp, pl.spec.name.size());
            fp.update(pl.spec.name);
            hash_u64(fp, static_cast<std::uint64_t>(pl.spec.dtype));
            hash_u64(fp, static_cast<std::uint64_t>(pl.spec.quant));
            hash_u64(fp, pl.spec.leading_extent);
            hash_u64(fp, pl.spec.head_extent);
            hash_u64(fp, pl.spec.tokens_per_row);
            hash_u64(fp, pl.spec.layers);
            hash_u64(fp, pl.offset_bytes);
            hash_u64(fp, pl.bytes);
        }

        compiled.paged_tracks.push_back(std::move(layout));
    }

    hash_u64(fp, schema.state_image.has_value() ? 1ULL : 0ULL);
    if (schema.state_image.has_value()) {
        const auto& sspec = *schema.state_image;
        if (sspec.name.empty()) {
            throw std::invalid_argument("StateImageSpec name must not be empty");
        }
        if (sspec.persistence != StatePersistence::Durable && sspec.exact_receptive_tokens == 0) {
            throw std::invalid_argument(
                "Bounded replay StateImage requires positive exact_receptive_tokens: " +
                sspec.name);
        }
        validate_alignment(sspec.alignment, sspec.name);
        const std::size_t state_align = std::max<std::size_t>(sspec.alignment, 256);

        CompiledStateImageLayout sl;
        sl.spec = sspec;

        std::size_t cursor = 0;
        if (!sspec.fields.empty()) {
            sl.fields.reserve(sspec.fields.size());
            for (const auto& f : sspec.fields) {
                if (f.layers == 0 || f.per_layer_bytes == 0) {
                    throw std::invalid_argument(
                        "StateFieldDesc requires positive layers and per_layer_bytes: " + f.name);
                }
                validate_alignment(f.alignment, f.name);
                const std::size_t f_align = std::max<std::size_t>(f.alignment, 256);
                cursor                    = align_up(cursor, f_align);
                const std::size_t stride  = align_up(f.per_layer_bytes, f_align);
                const std::size_t total   = checked_mul(stride, f.layers, "StateField total bytes");
                sl.fields.push_back(CompiledStateFieldLayout{f, cursor, stride, total});
                cursor = checked_add(cursor, total, "StateImage cursor overflow");
            }
            sl.image_bytes = cursor;
        } else {
            if (sspec.explicit_image_bytes == 0) {
                throw std::invalid_argument(
                    "StateImageSpec requires fields or positive explicit_image_bytes: " +
                    sspec.name);
            }
            sl.image_bytes = sspec.explicit_image_bytes;
        }

        sl.stride_bytes = align_up(sl.image_bytes, state_align);
        // At >= 8 MiB two slots cannot improve packing within the eight-chunk cap.
        // On tiny arenas, keep a single multi-slot state slab <= 1/8 of the arena
        // so state packing never starves paged KV tracks.
        constexpr std::uint32_t state_max_k = 8;
        const std::uint32_t arena_state_k =
            reference_arena_bytes > 0
                ? std::max<std::uint32_t>(
                      1U, static_cast<std::uint32_t>((reference_arena_bytes / 8U) / kChunkBytes))
                : state_max_k;
        const auto choice = choose_paged_slab_layout(
            sl.stride_bytes, std::min({max_k, state_max_k, arena_state_k}));
        sl.slab_chunks    = choice.chunks;
        sl.slab_bytes     = choice.bytes;
        sl.slots_per_slab = choice.slots;
        sl.internal_waste_ratio = choice.waste_ratio;

        compiled.device_state_bytes = sl.stride_bytes;
        compiled.has_durable_state  = sspec.persistence == StatePersistence::Durable;
        compiled.has_hybrid_bounded_replay =
            sspec.persistence == StatePersistence::HybridBoundedReplay;
        if (compiled.has_durable_state || compiled.has_hybrid_bounded_replay)
            compiled.host_state_bytes = sl.stride_bytes;
        if (!compiled.has_durable_state)
            compiled.exact_replay_tokens = sspec.exact_receptive_tokens;

        hash_u64(fp, sspec.name.size());
        fp.update(sspec.name);
        hash_u64(fp, static_cast<std::uint64_t>(sspec.persistence));
        hash_u64(fp, sspec.exact_receptive_tokens);
        hash_u64(fp, sl.stride_bytes);
        hash_u64(fp, sl.fields.size());
        for (const auto& fl : sl.fields) {
            hash_u64(fp, fl.spec.name.size());
            fp.update(fl.spec.name);
            hash_u64(fp, static_cast<std::uint64_t>(fl.spec.dtype));
            hash_u64(fp, fl.spec.layers);
            hash_u64(fp, fl.spec.per_layer_bytes);
            hash_u64(fp, fl.offset_bytes);
            hash_u64(fp, fl.layer_stride_bytes);
            hash_u64(fp, fl.total_bytes);
        }

        compiled.state_image = std::move(sl);
    }

    compiled.layer_bindings = schema.layer_bindings;
    hash_u64(fp, compiled.layer_bindings.size());
    for (const auto& b : compiled.layer_bindings) {
        if (b.track_id >= compiled.paged_tracks.size()) {
            throw std::invalid_argument(
                "ContextSchema layer_binding references invalid track_id");
        }
        hash_u64(fp, b.logical_layer);
        hash_u64(fp, b.track_id);
        hash_u64(fp, b.plane_group_index);
    }

    const Hash128 structural_fp    = fp.finish();
    compiled.logical_abi_fingerprint =
        (schema.logical_abi_override != Hash128{}) ? schema.logical_abi_override : structural_fp;
    compiled.kv_abi_fingerprint    = compiled.logical_abi_fingerprint;
    // Logical PD identity is independent of optional draft tracks. Local radix keys must
    // still distinguish which tracks depend on tokens outside the main prefix.
    if (schema.logical_abi_override != Hash128{}) {
        Hasher128 kv;
        kv.update_value(schema.logical_abi_override);
        bool shifted = false;
        for (const auto& tr : schema.paged_tracks) {
            if (!tr.frontier_lag_tokens) continue;
            shifted = true;
            hash_u64(kv, tr.name.size());
            kv.update(tr.name);
            hash_u64(kv, tr.frontier_lag_tokens);
        }
        if (shifted) compiled.kv_abi_fingerprint = kv.finish();
    }
    compiled.draft_abi_fingerprint = schema.draft_abi_fingerprint;
    return compiled;
}

} // namespace ninfer::context
