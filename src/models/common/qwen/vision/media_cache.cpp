#include "common/qwen/vision/media_cache.h"

#include <bit>
#include <condition_variable>
#include <exception>
#include <list>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace ninfer::models::qwen::vision {
namespace {

struct MediaCacheKeyHash {
    std::size_t operator()(const MediaCacheKey& k) const noexcept {
        std::uint64_t h = k.content_hash.lo ^ (k.content_hash.hi * 0x9e3779b97f4a7c15ULL);
        h ^= (k.options_hash.lo * 0xbf58476d1ce4e5b9ULL) ^ (k.options_hash.hi >> 1);
        h ^= static_cast<std::uint64_t>(k.modality) * 0x94d049bb133111ebULL;
        return static_cast<std::size_t>(h);
    }
};

std::size_t approx_item_bytes(const PreparedVisionItem& item) noexcept {
    return sizeof(PreparedVisionItem) + item.patches_bf16.size() * sizeof(std::uint16_t) +
           item.timestamps.size() * sizeof(double);
}

struct Flight {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    std::shared_ptr<const PreparedVisionItem> result;
    std::exception_ptr error;
};

struct CacheNode {
    MediaCacheKey key{};
    std::shared_ptr<const PreparedVisionItem> item;
    std::size_t bytes = 0;
};

} // namespace

MediaSnapshot read_media_snapshot(std::string_view uri, const media::MediaAcquirePolicy& policy) {
    auto bytes        = decode_media_uri(uri, policy);
    const auto digest = hash128(std::as_bytes(std::span(bytes)));
    return {std::move(bytes), digest};
}

Hash128 hash_vision_options(const VisionConfig& cfg,
                            const VisionPreprocessorOptions& opts) noexcept {
    Hasher128 h;
    h.update_value(cfg.patch_size);
    h.update_value(cfg.temporal_patch_size);
    h.update_value(cfg.spatial_merge_size);
    h.update_value(opts.image_min_pixels);
    h.update_value(opts.image_max_pixels);
    h.update_value(opts.video_min_pixels);
    h.update_value(opts.video_max_pixels);
    h.update_value(opts.video_min_frames);
    h.update_value(opts.video_max_frames);
    h.update_value(std::bit_cast<std::uint64_t>(opts.video_fps));
    return h.finish();
}

struct MediaPreprocessCache::Impl {
    explicit Impl(std::size_t cap) : capacity_bytes(cap) {}

    std::size_t capacity_bytes = 0;
    mutable std::mutex mu;
    std::list<CacheNode> lru;
    std::unordered_map<MediaCacheKey, std::list<CacheNode>::iterator, MediaCacheKeyHash> entries;
    std::unordered_map<MediaCacheKey, std::shared_ptr<Flight>, MediaCacheKeyHash> inflight;
    std::size_t retained_bytes        = 0;
    std::uint64_t hits                = 0;
    std::uint64_t misses              = 0;
    std::uint64_t singleflight_waits  = 0;
    std::uint64_t evictions           = 0;
    std::uint64_t oversize_bypasses   = 0;
};

MediaPreprocessCache::MediaPreprocessCache(std::size_t capacity_bytes)
    : impl_(std::make_unique<Impl>(capacity_bytes)) {}

MediaPreprocessCache::~MediaPreprocessCache() = default;

std::shared_ptr<const PreparedVisionItem>
MediaPreprocessCache::get_or_build(const MediaCacheKey& key, const Builder& builder) {
    if (impl_->capacity_bytes == 0) {
        return std::make_shared<const PreparedVisionItem>(builder());
    }

    std::shared_ptr<Flight> wait_flight;
    std::shared_ptr<Flight> own_flight;
    {
        std::lock_guard lk(impl_->mu);
        if (const auto it = impl_->entries.find(key); it != impl_->entries.end()) {
            impl_->lru.splice(impl_->lru.begin(), impl_->lru, it->second);
            ++impl_->hits;
            return it->second->item;
        }
        if (const auto fit = impl_->inflight.find(key); fit != impl_->inflight.end()) {
            wait_flight = fit->second;
            ++impl_->singleflight_waits;
        } else {
            own_flight = std::make_shared<Flight>();
            impl_->inflight.emplace(key, own_flight);
            ++impl_->misses;
        }
    }

    if (wait_flight) {
        std::unique_lock lk(wait_flight->mu);
        wait_flight->cv.wait(lk, [&] { return wait_flight->done; });
        if (wait_flight->error) std::rethrow_exception(wait_flight->error);
        return wait_flight->result;
    }

    std::shared_ptr<const PreparedVisionItem> built;
    std::exception_ptr err;
    try {
        built = std::make_shared<const PreparedVisionItem>(builder());
    } catch (...) {
        err = std::current_exception();
    }

    {
        std::lock_guard lk(impl_->mu);
        impl_->inflight.erase(key);
        if (!err && built) {
            const std::size_t bytes = approx_item_bytes(*built);
            if (bytes > impl_->capacity_bytes) {
                ++impl_->oversize_bypasses;
            } else {
                // Remove stale copy if somehow present, then evict LRU until within budget.
                if (const auto existing = impl_->entries.find(key);
                    existing != impl_->entries.end()) {
                    impl_->retained_bytes -= existing->second->bytes;
                    impl_->lru.erase(existing->second);
                    impl_->entries.erase(existing);
                }
                // Never evict an item still held by a model registration: a later
                // preemption/refit may need those bytes after staging was released.
                auto cursor = impl_->lru.end();
                while (cursor != impl_->lru.begin() &&
                       impl_->retained_bytes + bytes > impl_->capacity_bytes) {
                    --cursor;
                    if (cursor->item.use_count() > 1) continue;
                    impl_->retained_bytes -= cursor->bytes;
                    impl_->entries.erase(cursor->key);
                    cursor = impl_->lru.erase(cursor);
                    ++impl_->evictions;
                }
                if (impl_->retained_bytes + bytes <= impl_->capacity_bytes) {
                    impl_->lru.push_front(CacheNode{key, built, bytes});
                    impl_->entries.emplace(key, impl_->lru.begin());
                    impl_->retained_bytes += bytes;
                }
            }
        }
    }

    {
        std::lock_guard lk(own_flight->mu);
        own_flight->result = built;
        own_flight->error  = err;
        own_flight->done   = true;
    }
    own_flight->cv.notify_all();

    if (err) std::rethrow_exception(err);
    return built;
}

std::shared_ptr<const PreparedVisionItem>
MediaPreprocessCache::prepare(std::string_view uri, MediaModality modality,
                              const VisionConfig& config, const VisionPreprocessorOptions& options,
                              Hash128 options_hash, Hash128& content_hash) {
    auto* prep = media::VisionPreparation::current();
    const auto snapshot =
        read_media_snapshot(uri, prep ? prep->policy : media::MediaAcquirePolicy{});
    content_hash = snapshot.content_hash;
    const MediaCacheKey key{content_hash, modality, options_hash};
    auto item = get_or_build(key, [&] {
        try {
            return modality == MediaModality::Video
                       ? preprocess_video_bytes(snapshot.bytes, config, options)
                       : preprocess_image_bytes(snapshot.bytes, config, options);
        } catch (const media::decode::Error& ex) {
            throw RequestError(ex.kind() == media::decode::ErrorKind::BudgetExceeded
                                   ? RequestErrorKind::MediaBudgetExceeded
                                   : RequestErrorKind::InvalidMedia,
                               ex.what());
        }
    });
    if (prep) {
        bool cached;
        {
            std::lock_guard lk(impl_->mu);
            const auto hit = impl_->entries.find(key);
            cached         = hit != impl_->entries.end() && hit->second->item == item;
        }
        prep->charge(item->patches_bf16.size() * sizeof(std::uint16_t), cached);
    }
    return item;
}

MediaCacheStats MediaPreprocessCache::stats() const {
    std::lock_guard lk(impl_->mu);
    return MediaCacheStats{
        .capacity_bytes     = impl_->capacity_bytes,
        .retained_bytes     = impl_->retained_bytes,
        .entries            = impl_->entries.size(),
        .inflight           = impl_->inflight.size(),
        .hits               = impl_->hits,
        .misses             = impl_->misses,
        .singleflight_waits = impl_->singleflight_waits,
        .evictions          = impl_->evictions,
        .oversize_bypasses  = impl_->oversize_bypasses,
    };
}

} // namespace ninfer::models::qwen::vision
