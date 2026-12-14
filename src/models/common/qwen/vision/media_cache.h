#pragma once

#include "common/qwen/vision/preprocessor.h"
#include "ninfer/hash.h"
#include "ninfer/text/tokenizer.h"

#include <algorithm>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace ninfer::models::qwen::vision {

struct MediaSnapshot {
    std::vector<std::uint8_t> bytes;
    Hash128 content_hash;
};

// One immutable read for both cache identity and decoding, even for mutable local files.
[[nodiscard]] MediaSnapshot read_media_snapshot(std::string_view uri,
                                                const media::MediaAcquirePolicy& policy = {});

struct MediaCacheKey {
    Hash128 content_hash{};
    MediaModality modality = MediaModality::Image;
    Hash128 options_hash{};

    [[nodiscard]] bool operator==(const MediaCacheKey&) const noexcept = default;
};

struct MediaCacheStats {
    std::size_t capacity_bytes    = 0;
    std::size_t retained_bytes    = 0;
    std::size_t entries           = 0;
    std::size_t inflight          = 0;
    std::uint64_t hits            = 0;
    std::uint64_t misses          = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions       = 0;
    std::uint64_t oversize_bypasses = 0;
};

[[nodiscard]] Hash128 hash_vision_options(const VisionConfig& cfg,
                                          const VisionPreprocessorOptions& opts) noexcept;

// Bounded LRU + Singleflight CPU cache for decoded & preprocessed vision patches.
// Concurrent requests referencing the same media build once and share immutable PreparedVisionItem.
class MediaPreprocessCache {
public:
    using Builder = std::function<PreparedVisionItem()>;

    explicit MediaPreprocessCache(std::size_t capacity_bytes = std::size_t{512} << 20);
    ~MediaPreprocessCache();

    MediaPreprocessCache(const MediaPreprocessCache&)            = delete;
    MediaPreprocessCache& operator=(const MediaPreprocessCache&) = delete;

    [[nodiscard]] std::shared_ptr<const PreparedVisionItem>
    get_or_build(const MediaCacheKey& key, const Builder& builder);

    // One snapshot per input. Live model registrations pin cache-owned entries for replay.
    [[nodiscard]] std::shared_ptr<const PreparedVisionItem>
    prepare(std::string_view uri, MediaModality modality, const VisionConfig& config,
            const VisionPreprocessorOptions& options, Hash128 options_hash, Hash128& content_hash);

    [[nodiscard]] MediaCacheStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct PreparedMediaPrompt {
    VisionPrompt prompt;
    text::BoundaryEncodedText encoded;
    std::vector<Hash128> content;
    std::vector<std::shared_ptr<const PreparedVisionItem>> items;
    std::vector<PreparedVisionItem> grids;
};

// Image pads always correspond to one temporal unit. Tokenize those compact prompts
// before decoding the first image. Video timestamps require the decoded grid first.
inline PreparedMediaPrompt prepare_media_prompt(
    const model::MultimodalExpandInput& input, std::span<const model::MediaPlaceholder> pads,
    const text::Tokenizer& tokenizer, MediaPreprocessCache& cache, const VisionConfig& config,
    const VisionPreprocessorOptions& options, Hash128 options_hash, std::uint32_t max_unit) {
    PreparedMediaPrompt result;
    result.content.resize(pads.size());
    result.items.resize(pads.size());
    result.grids.resize(pads.size());
    const auto* prep     = media::VisionPreparation::current();
    const auto limit     = prep ? prep->max_context : 0;
    std::size_t features = 0, text_tokens = 0;
    auto check = [&] {
        if (limit && features + text_tokens > limit)
            throw RequestError(
                RequestErrorKind::ContextLengthExceeded,
                "expanded prompt length >= " + std::to_string(features + text_tokens) +
                    " exceeds max_context_tokens (" + std::to_string(limit) + ")");
    };
    auto encode = [&] {
        auto& prompt = result.prompt;
        prompt       = expand_vision_prompt(input, pads, result.grids);
        for (const auto& ph : prompt.units) {
            prompt.markers.insert(prompt.markers.end(), {ph.byte_begin, ph.byte_end});
            prompt.cuts.insert(prompt.cuts.end(), {ph.byte_begin, ph.byte_end});
        }
        text::EncodeOptions opts;
        if (limit) opts.max_tokens = limit + 1;
        result.encoded = tokenizer.encode_segmented_with_boundaries(
            prompt.text, prompt.markers, prompt.cuts, opts, prompt.literals);
        const auto n = result.encoded.input_ids.size();
        if (limit && n > limit)
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prompt length >= " + std::to_string(n) +
                                   " exceeds max_context_tokens");
        text_tokens = n - prompt.units.size();
        check();
    };
    const bool video = std::ranges::any_of(pads, &model::MediaPlaceholder::is_video);
    if (!video) encode();
    for (const auto& ph : pads) {
        const auto i        = ph.media_index;
        const auto modality = ph.is_video ? MediaModality::Video : MediaModality::Image;
        auto& item          = result.items[i];
        item            = cache.prepare(input.media[i].uri, modality, config, options, options_hash,
                                        result.content[i]);
        const auto unit = item->feature_count / static_cast<std::uint32_t>(item->grid.temporal);
        if (max_unit && unit > max_unit)
            throw RequestError(
                RequestErrorKind::MediaBudgetExceeded,
                "vision unit requires " + std::to_string(unit) +
                    " tokens, exceeding max_vision_unit_tokens=" + std::to_string(max_unit));
        features += item->feature_count;
        check();
        auto& grid              = result.grids[i];
        grid.grid               = item->grid;
        grid.modality           = item->modality;
        grid.patch_count        = item->patch_count;
        grid.feature_count      = item->feature_count;
        grid.features_per_patch = item->features_per_patch;
        grid.timestamps         = item->timestamps;
    }
    if (video) encode();
    return result;
}

} // namespace ninfer::models::qwen::vision
