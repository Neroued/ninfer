#pragma once

#include "common/qwen/vision/encoder.h"
#include "common/vision/output_pool.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <unordered_map>

namespace ninfer::models::qwen::vision {

struct VisionSlice {
    const model::MultimodalSliceRef* ref;
    std::uint32_t start, count, skip = 0;
};

// The producer orders all feature copies, cache reuse and encoding on one stream.
template <class Store>
void encode_slices(std::span<const VisionSlice> slices, Tensor& features, const Store& store,
                   const QwenVisionEncoder& encoder, models::vision::VisionOutputPool& pool,
                   VisionStagingRing& ring, WorkspaceArena& ws, const ExecutionView& exec) {
    std::unordered_map<Hash128, std::uint32_t> complete;
    std::uint32_t dest = 0;
    for (const auto& slice : slices) {
        const auto& sl = *slice.ref;
        const auto key =
            sl.cache_key == Hash128{} ? Hash128{sl.media_handle, sl.temporal_index} : sl.cache_key;
        auto entry          = store.find(sl.media_handle);
        const bool whole    = slice.count == sl.token_count;
        const auto consumed = slice.start + slice.count;
        bool release        = consumed == sl.token_count;
        auto target         = features.slice(1, dest, slice.count);
        if (auto it = complete.find(key); it != complete.end()) {
            copy_bytes_async(
                target.memory_span(),
                features.slice(1, it->second + slice.start, slice.count).const_memory_span(), exec);
        } else if (auto hit = pool.lookup(key, slice.start, slice.count); !hit.blocks.empty()) {
            release          = true;
            const auto block = pool.block_features();
            const auto bytes = pool.bytes_per_feature();
            for (std::uint32_t col = 0; col < slice.count;) {
                const auto i = slice.start - hit.start_offset + col;
                const auto n = std::min(block - i % block, slice.count - col);
                copy_bytes_async(target.slice(1, col, n).memory_span(),
                                 pool.const_block_span(hit.blocks[i / block])
                                     .subspan((i % block) * bytes, n * bytes),
                                 exec);
                col += n;
            }
        } else {
            if (!entry) throw std::runtime_error("Expired vision handle");
            auto unit        = entry->materialize_unit(sl.temporal_index);
            const auto batch = build_unit_encoder_batch(*unit, 0, encoder.config());
            if (batch.features != sl.token_count)
                throw std::invalid_argument("Feature count differs from media slice");
            auto scope = ws.scope();
            auto out   = whole ? target
                               : ws.alloc_tensor(DType::BF16,
                                                 {features.ne[0], static_cast<int>(sl.token_count)});
            encoder.encode(batch, out, ws, ring, exec);
            if (!whole)
                copy_bytes_async(target.memory_span(),
                                 out.slice(1, slice.start, slice.count).const_memory_span(), exec);
            if (pool.total_blocks()) {
                const bool stored = pool.store(
                    key, sl.token_count, consumed,
                    [&](MemorySpan dst, std::uint32_t start, std::uint32_t count) {
                        copy_bytes_async(dst, out.slice(1, start, count).const_memory_span(), exec);
                    });
                release |= stored;
            }
        }
        if (entry && release) entry->release_unit(sl.temporal_index);
        if (whole) complete.emplace(key, dest);
        dest += slice.count;
    }
}

} // namespace ninfer::models::qwen::vision
