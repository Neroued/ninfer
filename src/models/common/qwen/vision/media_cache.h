#pragma once

#include "common/qwen/vision/preprocessor.h"
#include "ninfer/hash.h"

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
[[nodiscard]] MediaSnapshot read_media_snapshot(std::string_view uri);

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

    [[nodiscard]] MediaCacheStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen::vision
