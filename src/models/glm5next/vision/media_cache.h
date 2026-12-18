#pragma once

#include "common/vision/output_pool.h"
#include "glm5next/vision/preprocessor.h"
#include "ninfer/hash.h"
#include "ninfer/text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::models::glm5next::vision {

[[nodiscard]] std::shared_ptr<const media::CompressedMedia>
read_glm_media_snapshot(std::string_view uri, const media::MediaAcquirePolicy& policy = {});

struct GlmMediaCacheKey {
    Hash128 content_hash{};
    MediaModality modality = MediaModality::Image;
    Hash128 options_hash{};
    std::uint32_t temporal_index = 0;

    [[nodiscard]] bool operator==(const GlmMediaCacheKey&) const noexcept = default;
};

struct GlmMediaCacheStats {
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

[[nodiscard]] Hash128 hash_glm_vision_options(const GlmProcessorConfig& cfg) noexcept;

class GlmMediaPreprocessCache {
public:
    using Builder      = std::function<PreparedVisionItem()>;
    using Unit         = std::shared_ptr<const PreparedVisionItem>;
    using RangeBuilder = std::function<std::vector<PreparedVisionItem>(std::uint32_t, std::uint32_t)>;

    explicit GlmMediaPreprocessCache(std::size_t capacity_bytes = std::size_t{512} << 20);
    ~GlmMediaPreprocessCache();

    GlmMediaPreprocessCache(const GlmMediaPreprocessCache&)            = delete;
    GlmMediaPreprocessCache& operator=(const GlmMediaPreprocessCache&) = delete;

    [[nodiscard]] Unit get_or_build(const GlmMediaCacheKey& key, const Builder& builder);
    [[nodiscard]] std::vector<Unit> get_units(GlmMediaCacheKey key, std::uint32_t begin,
                                              std::uint32_t end, const RangeBuilder& builder);
    [[nodiscard]] GlmMediaCacheStats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class GlmMediaMetaCache {
public:
    explicit GlmMediaMetaCache(std::size_t capacity = 8192);
    ~GlmMediaMetaCache();

    [[nodiscard]] std::shared_ptr<const InspectedMediaMeta>
    inspect(const media::CompressedMedia& snapshot, MediaModality modality,
            const GlmProcessorConfig& config, Hash128 options_hash);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct GlmVisionHostEntry {
    using Unit    = GlmMediaPreprocessCache::Unit;
    using Builder = std::function<std::vector<Unit>(std::uint32_t, std::uint32_t,
                                                    const std::function<bool()>&)>;
    GlmVisionHostEntry() = default;
    GlmVisionHostEntry(std::uint32_t count, Builder build);
    [[nodiscard]] Unit materialize_unit(std::uint32_t index) const;
    void materialize(std::uint32_t begin, std::uint32_t end,
                     const std::function<bool()>& cancelled) const;
    [[nodiscard]] bool ready(std::uint32_t index) const;
    void release_unit(std::uint32_t index) const;

private:
    struct Slots;
    std::shared_ptr<Slots> slots_;
};

class GlmVisionItemStore {
public:
    GlmVisionItemStore();
    [[nodiscard]] std::shared_ptr<void> insert_batch(std::vector<GlmVisionHostEntry> entries,
                                                     std::vector<std::uint64_t>& handles,
                                                     std::span<const std::uint64_t> assigned = {});
    [[nodiscard]] std::shared_ptr<const GlmVisionHostEntry> find(std::uint64_t handle) const;
    [[nodiscard]] std::size_t size() const;

private:
    struct State;
    std::shared_ptr<State> state_;
};

class GlmVisionPreprocessor final : public model::MultimodalPreprocessor {
public:
    GlmVisionPreprocessor(const GlmProcessorConfig& config, std::uint32_t block_tokens,
                          std::shared_ptr<const text::Tokenizer> tok, GlmVisionItemStore store,
                          std::size_t cache_bytes, std::uint32_t max_unit,
                          std::string_view key_domain = "glm5next.vis.unit.v1",
                          const models::vision::VisionOutputPool* pool = nullptr);

    [[nodiscard]] bool is_slice_ready(const model::MultimodalSliceRef& slice, std::uint32_t offset,
                                      std::uint32_t count) const override;
    void materialize_slices(std::span<const model::MultimodalSliceRef> slices,
                            const std::function<bool()>& cancelled) override;
    void release_slices(std::span<const model::MultimodalSliceRef> slices) override;
    [[nodiscard]] std::shared_ptr<void>
    register_remote(const model::VisionRegistration& registration) override;
    [[nodiscard]] model::MultimodalExpandResult
    expand(const model::MultimodalExpandInput& input) override;

private:
    GlmVisionHostEntry make_entry(std::shared_ptr<const media::CompressedMedia> snapshot,
                                  std::shared_ptr<const InspectedMediaMeta> meta) const;

    GlmProcessorConfig config_;
    std::uint32_t block_tokens_;
    std::shared_ptr<const text::Tokenizer> tok_;
    GlmVisionItemStore store_;
    GlmMediaMetaCache metadata_;
    std::shared_ptr<GlmMediaPreprocessCache> cache_;
    Hash128 options_hash_;
    std::uint32_t max_unit_;
    std::string key_domain_;
    const models::vision::VisionOutputPool* pool_;
};

} // namespace ninfer::models::glm5next::vision
