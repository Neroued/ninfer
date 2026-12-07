#include "ninfer/context/schema.h"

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
        throw std::overflow_error("ContextSchema record alignment overflow");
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

struct SlabChoice {
    std::uint32_t chunks = 0;
    std::size_t bytes    = 0;
    std::uint32_t slots  = 0;
    double waste_ratio   = 0.0;
};

SlabChoice choose_slab_layout(std::size_t stride_bytes) {
    bool found                = false;
    std::uint32_t best_chunks = 0;
    std::size_t best_bytes    = 0;
    std::uint32_t best_slots  = 0;
    std::size_t best_waste    = 0;

    for (std::uint32_t k = 1; k <= kMaxPreferredSlabChunks; ++k) {
        const std::size_t slab_bytes = static_cast<std::size_t>(k) * kChunkBytes;
        if (stride_bytes > slab_bytes) continue;
        const std::size_t slots_sz = slab_bytes / stride_bytes;
        if (slots_sz == 0 || slots_sz > std::numeric_limits<std::uint32_t>::max()) continue;
        const std::size_t waste_bytes = slab_bytes - slots_sz * stride_bytes;
        // Exact integer comparison: waste_bytes / slab_bytes < best_waste / best_bytes.
        // Because slab_bytes <= 16 MiB and waste_bytes <= 16 MiB, the product fits in uint64_t.
        const bool better =
            !found ||
            (static_cast<std::uint64_t>(waste_bytes) * static_cast<std::uint64_t>(best_bytes) <
             static_cast<std::uint64_t>(best_waste) * static_cast<std::uint64_t>(slab_bytes));
        if (better) {
            found       = true;
            best_chunks = k;
            best_bytes  = slab_bytes;
            best_slots  = static_cast<std::uint32_t>(slots_sz);
            best_waste  = waste_bytes;
            if (waste_bytes == 0) break;
        }
    }

    if (!found) {
        // Fallback for records exceeding 16 MiB: round up to exact 2 MiB chunks without hard cap.
        const std::size_t chunks_sz = (stride_bytes + kChunkBytes - 1) / kChunkBytes;
        if (chunks_sz > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("ContextSchema record exceeds addressable chunk count");
        }
        best_chunks = static_cast<std::uint32_t>(chunks_sz);
        best_bytes  = checked_mul(best_chunks, kChunkBytes, "ContextSchema slab size overflow");
        best_slots  = 1;
        best_waste  = best_bytes - stride_bytes;
    }

    return {best_chunks, best_bytes, best_slots,
            static_cast<double>(best_waste) / static_cast<double>(best_bytes)};
}

} // namespace

std::uint32_t CompiledContextSchema::slot_index(std::uint32_t stream_id,
                                                std::uint32_t group) const {
    if (stream_id >= streams.size()) {
        throw std::out_of_range("ContextSchema stream_id out of range");
    }
    const auto& layout = streams[stream_id];
    if (group >= layout.spec.slot_groups) {
        throw std::out_of_range("ContextSchema slot group out of range");
    }
    return layout.category_slot_offset + group;
}

CompiledContextSchema compile_schema(const ContextSchema& schema) {
    if (schema.streams.empty()) {
        throw std::invalid_argument("ContextSchema must declare at least one stream");
    }

    CompiledContextSchema compiled;
    compiled.streams.reserve(schema.streams.size());
    compiled.logical_layer_to_stream = schema.logical_layer_to_stream;

    std::unordered_set<std::string_view> names;
    names.reserve(schema.streams.size());

    Hasher128 fp(0x4e494e4645524b56ULL); // "NINFERKV"
    hash_u64(fp, 1);                     // ABI schema format version
    hash_u64(fp, schema.streams.size());

    for (std::uint32_t id = 0; id < schema.streams.size(); ++id) {
        const auto& spec = schema.streams[id];
        if (spec.name.empty()) {
            throw std::invalid_argument("ContextSchema stream name cannot be empty");
        }
        if (!names.insert(spec.name).second) {
            throw std::invalid_argument("ContextSchema duplicate stream name: " + spec.name);
        }
        if (spec.record_bytes == 0) {
            throw std::invalid_argument("ContextSchema record_bytes must be positive: " +
                                        spec.name);
        }
        if (spec.slot_groups == 0) {
            throw std::invalid_argument("ContextSchema slot_groups must be positive: " + spec.name);
        }
        if (spec.alignment < 16 || !std::has_single_bit(spec.alignment)) {
            throw std::invalid_argument("ContextSchema alignment must be a power of two >= 16: " +
                                        spec.name);
        }

        switch (spec.kind) {
        case StreamKind::PagedHistory:
            if (spec.block_tokens == 0 || !std::has_single_bit(spec.block_tokens)) {
                throw std::invalid_argument(
                    "PagedHistory block_tokens must be a positive power of two: " + spec.name);
            }
            if (spec.persistence == Persistence::Discardable) {
                throw std::invalid_argument("PagedHistory cannot be Discardable: " + spec.name);
            }
            if (compiled.block_tokens == 0) {
                compiled.block_tokens = spec.block_tokens;
            } else if (compiled.block_tokens != spec.block_tokens) {
                throw std::invalid_argument(
                    "All PagedHistory streams must share the same block_tokens");
            }
            break;
        case StreamKind::FixedSlot:
            if (spec.residency != Residency::MustResident) {
                throw std::invalid_argument("FixedSlot residency must be MustResident: " +
                                            spec.name);
            }
            if (spec.persistence == Persistence::Discardable) {
                throw std::invalid_argument("FixedSlot cannot be Discardable: " + spec.name);
            }
            if (spec.persistence == Persistence::ExactBoundedReplay &&
                spec.exact_receptive_tokens == 0) {
                throw std::invalid_argument(
                    "ExactBoundedReplay requires positive exact_receptive_tokens: " + spec.name);
            }
            break;
        case StreamKind::WarmHint:
            if (spec.residency != Residency::MustResident) {
                throw std::invalid_argument("WarmHint residency must be MustResident: " +
                                            spec.name);
            }
            if (spec.persistence != Persistence::Discardable) {
                throw std::invalid_argument("WarmHint persistence must be Discardable: " +
                                            spec.name);
            }
            break;
        }

        const std::size_t stride = align_up(spec.record_bytes, spec.alignment);
        const auto choice        = choose_slab_layout(stride);
        const std::size_t total_stream_bytes =
            checked_mul(stride, spec.slot_groups, "ContextSchema stream bytes overflow");

        CompiledStreamLayout layout;
        layout.stream_id            = id;
        layout.spec                 = spec;
        layout.stride_bytes         = stride;
        layout.slab_chunks          = choice.chunks;
        layout.slab_bytes           = choice.bytes;
        layout.slots_per_slab       = choice.slots;
        layout.internal_waste_ratio = choice.waste_ratio;

        switch (spec.kind) {
        case StreamKind::PagedHistory:
            layout.category_slot_offset = compiled.paged_total_slots;
            compiled.paged_total_slots += spec.slot_groups;
            compiled.paged_stream_ids.push_back(id);
            if (spec.residency == Residency::MustResident) {
                compiled.device_paged_bytes_per_block =
                    checked_add(compiled.device_paged_bytes_per_block, total_stream_bytes,
                                "paged device bytes");
            } else {
                compiled.has_sparse_demand_paged = true;
            }
            if (spec.persistence == Persistence::DurableCheckpoint) {
                compiled.host_paged_bytes_per_block = checked_add(
                    compiled.host_paged_bytes_per_block, total_stream_bytes, "paged host bytes");
            }
            break;
        case StreamKind::FixedSlot:
            layout.category_slot_offset = compiled.fixed_total_slots;
            compiled.fixed_total_slots += spec.slot_groups;
            compiled.fixed_stream_ids.push_back(id);
            compiled.device_fixed_bytes_per_state = checked_add(
                compiled.device_fixed_bytes_per_state, total_stream_bytes, "fixed device bytes");
            if (spec.persistence == Persistence::DurableCheckpoint) {
                compiled.has_durable_fixed_state    = true;
                compiled.host_fixed_bytes_per_state = checked_add(
                    compiled.host_fixed_bytes_per_state, total_stream_bytes, "fixed host bytes");
            } else if (spec.persistence == Persistence::ExactBoundedReplay) {
                if (spec.exact_receptive_tokens > compiled.max_exact_replay_tokens) {
                    compiled.max_exact_replay_tokens = spec.exact_receptive_tokens;
                }
            }
            break;
        case StreamKind::WarmHint:
            layout.category_slot_offset = compiled.warm_hint_total_slots;
            compiled.warm_hint_total_slots += spec.slot_groups;
            compiled.warm_hint_stream_ids.push_back(id);
            compiled.warm_hint_bytes_per_state = checked_add(compiled.warm_hint_bytes_per_state,
                                                             total_stream_bytes, "warm hint bytes");
            break;
        }

        // Hash ABI-relevant fields into kv_abi_fingerprint.
        hash_u64(fp, spec.name.size());
        fp.update(spec.name);
        hash_u64(fp, static_cast<std::uint64_t>(spec.kind));
        hash_u64(fp, static_cast<std::uint64_t>(spec.residency));
        hash_u64(fp, static_cast<std::uint64_t>(spec.persistence));
        hash_u64(fp, spec.kind == StreamKind::PagedHistory ? spec.block_tokens : 0);
        hash_u64(fp, spec.slot_groups);
        hash_u64(fp, spec.record_bytes);
        hash_u64(fp, spec.alignment);
        hash_u64(fp, spec.exact_receptive_tokens);

        compiled.streams.push_back(std::move(layout));
    }

    hash_u64(fp, schema.logical_layer_to_stream.size());
    for (std::uint32_t stream_id : schema.logical_layer_to_stream) {
        if (stream_id >= schema.streams.size()) {
            throw std::invalid_argument(
                "ContextSchema logical_layer_to_stream references invalid stream");
        }
        hash_u64(fp, stream_id);
    }

    compiled.kv_abi_fingerprint = fp.finish();
    return compiled;
}

} // namespace ninfer::context
