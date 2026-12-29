#pragma once

#include "common/qwen/audio/encoder.h"
#include "common/qwen/vision/encoder.h"
#include "common/vision/output_pool.h"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <stdexcept>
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
                   VisionStagingRing& ring, WorkspaceArena& ws, const ExecutionView& exec,
                   const audio::WhisperAudioEncoder* audio_encoder = nullptr) {
    auto step_scope = ws.scope();
    // Map from unit_key -> full encoded [H, unit_tokens] tensor live within this step_scope.
    std::unordered_map<Hash128, Tensor> complete;
    std::uint32_t dest = 0;
    for (const auto& slice : slices) {
        const auto& sl         = *slice.ref;
        const auto key         = sl.unit_key();
        auto entry             = store.find(sl.media_handle);
        const auto unit_total  = sl.unit_token_count ? sl.unit_token_count : sl.token_count;
        const auto unit_start  = sl.unit_offset + slice.start;
        const bool whole       = (unit_start == 0U && slice.count == unit_total);
        const auto consumed    = unit_start + slice.count;
        bool release           = consumed == unit_total;
        auto target            = features.slice(1, dest, slice.count);
        if (auto it = complete.find(key); it != complete.end()) {
            copy_bytes_async(
                target.memory_span(),
                it->second.slice(1, unit_start, slice.count).const_memory_span(), exec);
        } else if (auto hit = pool.lookup(key, unit_start, slice.count); !hit.blocks.empty()) {
            release          = true;
            const auto block = pool.block_features();
            const auto bytes = pool.bytes_per_feature();
            for (std::uint32_t col = 0; col < slice.count;) {
                const auto i = unit_start - hit.start_offset + col;
                const auto n = std::min(block - i % block, slice.count - col);
                copy_bytes_async(target.slice(1, col, n).memory_span(),
                                 pool.const_block_span(hit.blocks[i / block])
                                     .subspan((i % block) * bytes, n * bytes),
                                 exec);
                col += n;
            }
        } else {
            if (!entry) throw std::runtime_error("Expired vision handle");
            auto unit = entry->materialize_unit(sl.temporal_index);
            const bool keep_for_step = !whole && (unit_total > slice.count);
            Tensor out{};
            if (whole) {
                out = target;
            } else if (keep_for_step) {
                out = ws.alloc_tensor(DType::BF16,
                                      {features.ne[0], static_cast<int>(unit_total)});
            }
            {
                auto encode_scope = ws.scope();
                if (!whole && !keep_for_step) {
                    out = ws.alloc_tensor(DType::BF16,
                                          {features.ne[0], static_cast<int>(unit_total)});
                }
                if (unit->modality == MediaModality::Audio) {
                    if (!audio_encoder) {
                        throw std::runtime_error("Audio slice requested but audio encoder is unavailable");
                    }
                    audio_encoder->encode(unit->audio_mel_bf16, unit->audio_mel_frames, out, ws,
                                          ring, exec);
                } else {
                    const auto batch = build_unit_encoder_batch(*unit, 0, encoder.config());
                    if (batch.features != unit_total) {
                        throw std::invalid_argument("Feature count differs from media slice");
                    }
                    encoder.encode(batch, out, ws, ring, exec);
                }
                if (!whole) {
                    copy_bytes_async(
                        target.memory_span(),
                        out.slice(1, unit_start, slice.count).const_memory_span(), exec);
                }
                if (pool.total_blocks()) {
                    const bool stored = pool.store(
                        key, unit_total, consumed,
                        [&](MemorySpan dst, std::uint32_t start, std::uint32_t count) {
                            copy_bytes_async(dst, out.slice(1, start, count).const_memory_span(),
                                             exec);
                        });
                    release |= stored;
                }
            }
            if (whole || keep_for_step) { complete.emplace(key, out); }
        }
        if (entry && release) entry->release_unit(sl.temporal_index);
        dest += slice.count;
    }
}

} // namespace ninfer::models::qwen::vision
