#pragma once

#include "common/qwen/vision/preprocessor.h"
#include "common/vision/output_pool.h"
#include "ninfer/hash.h"
#include "ninfer/media_placeholder.h"
#include "ninfer/text/tokenizer.h"

#include <algorithm>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace ninfer::models::qwen::vision {

[[nodiscard]] std::shared_ptr<const media::CompressedMedia>
read_media_snapshot(std::string_view uri, const media::MediaAcquirePolicy& policy = {});

struct MediaCacheKey {
    Hash128 content_hash{};
    MediaModality modality = MediaModality::Image;
    Hash128 options_hash{};
    std::uint32_t temporal_index = 0;

    [[nodiscard]] bool operator==(const MediaCacheKey&) const noexcept = default;
};

struct MediaCacheStats {
    std::size_t capacity_bytes       = 0;
    std::size_t retained_bytes       = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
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

    [[nodiscard]] std::shared_ptr<const PreparedVisionItem> get_or_build(const MediaCacheKey& key,
                                                                         const Builder& builder);

    using Unit = std::shared_ptr<const PreparedVisionItem>;
    using RangeBuilder =
        std::function<std::vector<PreparedVisionItem>(std::uint32_t, std::uint32_t)>;
    [[nodiscard]] std::vector<Unit> get_units(MediaCacheKey key, std::uint32_t begin,
                                              std::uint32_t end, const RangeBuilder& builder);

    [[nodiscard]] MediaCacheStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class MediaMetaCache {
public:
    explicit MediaMetaCache(std::size_t capacity = 8192);
    ~MediaMetaCache();
    [[nodiscard]] std::shared_ptr<const InspectedMediaMeta>
    inspect(const media::CompressedMedia& snapshot, MediaModality modality,
            const VisionConfig& config, const VisionPreprocessorOptions& options,
            Hash128 options_hash);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct VisionHostEntry {
    using Unit    = MediaPreprocessCache::Unit;
    using Builder = std::function<std::vector<Unit>(std::uint32_t, std::uint32_t,
                                                    const std::function<bool()>&)>;
    std::vector<std::int32_t> mrope_positions;
    std::uint32_t seq_len = 0;
    VisionHostEntry()     = default;
    VisionHostEntry(std::uint32_t count, Builder build);
    [[nodiscard]] Unit materialize_unit(std::uint32_t index) const;
    void materialize(std::uint32_t begin, std::uint32_t end,
                     const std::function<bool()>& cancelled) const;
    [[nodiscard]] bool ready(std::uint32_t index) const;
    void release_unit(std::uint32_t index) const;
private:
    struct Slots;
    std::shared_ptr<Slots> slots_;
};

class VisionItemStore {
public:
    VisionItemStore();
    [[nodiscard]] std::shared_ptr<void> insert_batch(std::vector<VisionHostEntry> entries,
                                                     std::vector<std::uint64_t>& handles,
                                                     std::span<const std::uint64_t> assigned = {});
    [[nodiscard]] std::shared_ptr<const VisionHostEntry> find(std::uint64_t handle) const;
    [[nodiscard]] std::size_t size() const;
private:
    struct State;
    std::shared_ptr<State> state_;
};

class VisionPreprocessor final : public model::MultimodalPreprocessor {
public:
    VisionPreprocessor(const VisionConfig& config, const VisionPreprocessorOptions& options,
                       std::uint32_t block_tokens, std::shared_ptr<const text::Tokenizer> tok,
                       VisionItemStore store, std::size_t cache_bytes, std::uint32_t max_unit,
                       std::string_view key_domain,
                       const models::vision::VisionOutputPool* pool = nullptr);
    [[nodiscard]] bool is_slice_ready(const model::MultimodalSliceRef& slice, std::uint32_t offset,
                                      std::uint32_t count) const override;
    void materialize_slices(std::span<const model::MultimodalSliceRef> slices,
                            const std::function<bool()>& cancelled) override;
    void release_slices(std::span<const model::MultimodalSliceRef> slices) override;
    std::shared_ptr<void> register_remote(const model::VisionRegistration&) override;
    model::MultimodalExpandResult expand(const model::MultimodalExpandInput& input) override;
private:
    VisionHostEntry make_entry(std::shared_ptr<const media::CompressedMedia> snapshot,
                               std::shared_ptr<const InspectedMediaMeta> meta) const;
    VisionConfig config_;
    VisionPreprocessorOptions options_;
    std::uint32_t block_tokens_;
    std::shared_ptr<const text::Tokenizer> tok_;
    VisionItemStore store_;
    MediaMetaCache metadata_;
    std::shared_ptr<MediaPreprocessCache> cache_;
    Hash128 options_hash_;
    std::uint32_t max_unit_;
    std::string key_domain_;
    const models::vision::VisionOutputPool* pool_;
};

struct PreparedMediaPrompt {
    VisionPrompt prompt;
    text::BoundaryEncodedText encoded;
    std::vector<std::shared_ptr<const media::CompressedMedia>> snapshots;
    std::vector<std::shared_ptr<const InspectedMediaMeta>> items;
    std::vector<PreparedVisionItem> grids;
};

// Image pads always correspond to one temporal unit. Tokenize those compact prompts
// before inspection. Video timestamps require the sampled grid first.
inline PreparedMediaPrompt prepare_media_prompt(const model::MultimodalExpandInput& input,
                                                std::span<const MediaPlaceholder> pads,
                                                const text::Tokenizer& tokenizer,
                                                MediaMetaCache& cache, const VisionConfig& config,
                                                const VisionPreprocessorOptions& options,
                                                Hash128 options_hash, std::uint32_t max_unit) {
    PreparedMediaPrompt result;
    result.snapshots.resize(pads.size());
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
        prompt       = expand_vision_prompt(input, pads, result.grids, &config, &options);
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
    const bool video         = std::ranges::any_of(pads, &MediaPlaceholder::is_video);
    const bool has_audio     = std::ranges::any_of(pads, &MediaPlaceholder::is_audio);
    const bool inspect_first = video || has_audio || config.kind == VisionKind::MiniCpmV4_7;
    if (!inspect_first) encode();
    const auto ratio = static_cast<std::uint32_t>(config.raw_patches_per_token());
    for (const auto& ph : pads) {
        const auto i        = ph.media_index;
        const auto modality = ph.is_audio ? MediaModality::Audio
                                          : (ph.is_video ? MediaModality::Video : MediaModality::Image);
        if (modality == MediaModality::Audio && !options.enable_audio) {
            throw RequestError(RequestErrorKind::InvalidRequest,
                               "audio input is not enabled for this model artifact");
        }
        auto& snapshot      = result.snapshots[i];
        snapshot            = read_media_snapshot(input.media[i].uri,
                                       prep ? prep->policy : media::MediaAcquirePolicy{});
        if (prep && !input.count_only) prep->lease->charge(*snapshot);
        result.items[i]  = cache.inspect(*snapshot, modality, config, options, options_hash);
        const auto& item = result.items[i]->layout;
        std::uint32_t max_u = 0;
        for (std::uint32_t u = 0; u < item.vision_unit_count(); ++u) {
            max_u = std::max(max_u, item.unit_grid(u).patches_per_frame() / ratio);
        }
        for (const auto& seg : item.audio_segments) {
            max_u = std::max(max_u, seg.token_count);
        }
        if (max_unit && max_u > max_unit)
            throw RequestError(
                RequestErrorKind::MediaBudgetExceeded,
                "multimodal unit requires " + std::to_string(max_u) +
                    " tokens, exceeding max_vision_unit_tokens=" + std::to_string(max_unit));
        features += item.feature_count;
        check();
        result.grids[i] = item;
    }
    if (inspect_first) encode();
    return result;
}

} // namespace ninfer::models::qwen::vision
