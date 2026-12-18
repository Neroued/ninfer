#include "glm5next/vision/media_cache.h"

#include "ninfer/error.h"

#include <algorithm>
#include <array>
#include <bit>
#include <exception>
#include <future>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace ninfer::models::glm5next::vision {
namespace {

struct GlmMediaCacheKeyHash {
    std::size_t operator()(const GlmMediaCacheKey& k) const noexcept {
        std::uint64_t h = k.content_hash.lo ^ (k.content_hash.hi * 0x9e3779b97f4a7c15ULL);
        h ^= (k.options_hash.lo * 0xbf58476d1ce4e5b9ULL) ^ (k.options_hash.hi >> 1U);
        h ^= static_cast<std::uint64_t>(k.modality) * 0x94d049bb133111ebULL;
        return static_cast<std::size_t>(h ^ k.temporal_index);
    }
};

std::size_t approx_item_bytes(const PreparedVisionItem& item) noexcept {
    return sizeof(PreparedVisionItem) + item.patches_bf16.size() * sizeof(std::uint16_t) +
           item.timestamps.size() * sizeof(double);
}

class MediaSnapshotStore {
    std::mutex mutex_;
    std::unordered_map<Hash128, std::weak_ptr<const media::CompressedMedia>> live_;

public:
    auto intern(std::vector<std::uint8_t> bytes) {
        const auto hash = hash128(std::as_bytes(std::span(bytes)));
        std::lock_guard lock(mutex_);
        auto& slot = live_[hash];
        if (auto existing = slot.lock()) return existing;
        std::shared_ptr<const media::CompressedMedia> result(
            new media::CompressedMedia{std::move(bytes), hash},
            [this, hash](const media::CompressedMedia* object) {
                delete object;
                std::lock_guard guard(mutex_);
                auto it = live_.find(hash);
                if (it != live_.end() && it->second.expired()) live_.erase(it);
            });
        slot = result;
        return result;
    }
};

struct Cancelled {};

template <typename T>
class MediaCache {
    using Ptr     = std::shared_ptr<const T>;
    using Promise = std::promise<Ptr>;

    struct Node {
        GlmMediaCacheKey key;
        Ptr item;
        std::size_t cost;
    };

    std::mutex mutex_;
    std::list<Node> lru_;
    std::unordered_map<GlmMediaCacheKey, typename std::list<Node>::iterator, GlmMediaCacheKeyHash>
        entries_;
    std::unordered_map<GlmMediaCacheKey, std::shared_future<Ptr>, GlmMediaCacheKeyHash> inflight_;
    GlmMediaCacheStats stats_;

    void retain(GlmMediaCacheKey key, const Ptr& item) {
        const auto cap = stats_.capacity_bytes;
        if (!cap) return;
        std::size_t cost = 1;
        if constexpr (std::is_same_v<T, PreparedVisionItem>) cost = approx_item_bytes(*item);
        if (cost > cap) {
            ++stats_.oversize_bypasses;
            return;
        }
        while (stats_.retained_bytes + cost > cap) {
            const auto& old = lru_.back();
            stats_.retained_bytes -= old.cost;
            entries_.erase(old.key);
            lru_.pop_back();
            ++stats_.evictions;
        }
        lru_.push_front({key, item, cost});
        entries_.emplace(key, lru_.begin());
        stats_.retained_bytes += cost;
    }

public:
    explicit MediaCache(std::size_t capacity) { stats_.capacity_bytes = capacity; }

    GlmMediaCacheStats stats() {
        std::lock_guard lock(mutex_);
        stats_.entries  = entries_.size();
        stats_.inflight = inflight_.size();
        return stats_;
    }

    template <class Build>
    std::vector<Ptr> get(GlmMediaCacheKey key, std::uint32_t begin, std::uint32_t end,
                         const Build& build) {
        struct Claim {
            std::optional<Promise> owner;
            std::shared_future<Ptr> wait;
        };

        std::vector<Claim> claims(end - begin);
        std::vector<Ptr> result(end - begin);
        {
            std::lock_guard lock(mutex_);
            for (auto i = begin; i < end; ++i) {
                key.temporal_index = i;
                auto& claim        = claims[i - begin];
                if (auto hit = entries_.find(key); hit != entries_.end()) {
                    lru_.splice(lru_.begin(), lru_, hit->second);
                    result[i - begin] = hit->second->item;
                    ++stats_.hits;
                } else if (auto flight = inflight_.find(key); flight != inflight_.end()) {
                    claim.wait = flight->second;
                    ++stats_.singleflight_waits;
                } else {
                    inflight_.emplace(key, claim.owner.emplace().get_future().share());
                    ++stats_.misses;
                }
            }
        }
        try {
            for (auto i = begin; i < end;) {
                if (!claims[i - begin].owner) {
                    ++i;
                    continue;
                }
                auto last = i + 1;
                while (last < end && claims[last - begin].owner) ++last;
                auto built       = build(i, last);
                const auto first = i;
                std::lock_guard lock(mutex_);
                for (; i < last; ++i) {
                    key.temporal_index = i;
                    auto& value        = result[i - begin];
                    value              = std::make_shared<const T>(std::move(built[i - first]));
                    retain(key, value);
                    auto& owner = claims[i - begin].owner;
                    owner->set_value(value);
                    owner.reset();
                    inflight_.erase(key);
                }
            }
        } catch (...) {
            std::lock_guard lock(mutex_);
            for (auto i = begin; i < end; ++i) {
                if (auto& owner = claims[i - begin].owner) {
                    key.temporal_index = i;
                    owner->set_exception(std::current_exception());
                    inflight_.erase(key);
                }
            }
            throw;
        }
        for (auto i = begin; i < end; ++i) {
            if (auto& wait = claims[i - begin].wait; wait.valid()) {
                try {
                    result[i - begin] = wait.get();
                } catch (const Cancelled&) {
                    result[i - begin] = get(key, i, i + 1, build).front();
                }
            }
        }
        return result;
    }
};

struct PreparedGlmMediaPrompt {
    VisionPrompt prompt;
    text::BoundaryEncodedText encoded;
    std::vector<std::shared_ptr<const media::CompressedMedia>> snapshots;
    std::vector<std::shared_ptr<const InspectedMediaMeta>> items;
    std::vector<PreparedVisionItem> grids;
};

PreparedGlmMediaPrompt prepare_media_prompt(const model::MultimodalExpandInput& input,
                                            std::span<const MediaPlaceholder> pads,
                                            const text::Tokenizer& tokenizer,
                                            GlmMediaMetaCache& cache,
                                            const GlmProcessorConfig& config, Hash128 options_hash,
                                            std::uint32_t max_unit) {
    PreparedGlmMediaPrompt result;
    result.snapshots.resize(pads.size());
    result.items.resize(pads.size());
    result.grids.resize(pads.size());
    const auto* prep     = media::VisionPreparation::current();
    const auto limit     = prep ? prep->max_context : 0U;
    std::size_t features = 0, text_tokens = 0;

    auto check = [&] {
        if (limit && features + text_tokens > limit) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "expanded prompt length >= " +
                                   std::to_string(features + text_tokens) +
                                   " exceeds max_context_tokens (" + std::to_string(limit) + ")");
        }
    };
    auto encode = [&] {
        auto& prompt = result.prompt;
        prompt       = expand_glm_vision_prompt(input, pads, result.grids);
        for (const auto& ph : prompt.units) {
            prompt.markers.insert(prompt.markers.end(), {ph.byte_begin, ph.byte_end});
            prompt.cuts.insert(prompt.cuts.end(), {ph.byte_begin, ph.byte_end});
        }
        text::EncodeOptions opts;
        if (limit) opts.max_tokens = limit + 1U;
        result.encoded = tokenizer.encode_segmented_with_boundaries(
            prompt.text, prompt.markers, prompt.cuts, opts, prompt.literals);
        const auto n = result.encoded.input_ids.size();
        if (limit && n > limit) {
            throw RequestError(RequestErrorKind::ContextLengthExceeded,
                               "prompt length >= " + std::to_string(n) +
                                   " exceeds max_context_tokens");
        }
        text_tokens = n - prompt.units.size();
        check();
    };

    const bool has_video = std::ranges::any_of(pads, &MediaPlaceholder::is_video);
    if (!has_video) encode();
    for (const auto& ph : pads) {
        const auto i        = ph.media_index;
        const auto modality = ph.is_video ? MediaModality::Video : MediaModality::Image;
        auto& snapshot      = result.snapshots[i];
        snapshot            = read_glm_media_snapshot(
            input.media[i].uri, prep ? prep->policy : media::MediaAcquirePolicy{});
        if (prep && !input.count_only) prep->lease->charge(*snapshot);
        result.items[i]  = cache.inspect(*snapshot, modality, config, options_hash);
        const auto& item = result.items[i]->layout;
        const auto unit  = item.feature_count / static_cast<std::uint32_t>(item.grid.temporal);
        if (max_unit && unit > max_unit) {
            throw RequestError(RequestErrorKind::MediaBudgetExceeded,
                               "GLM vision unit requires " + std::to_string(unit) +
                                   " tokens, exceeding max_vision_unit_tokens=" +
                                   std::to_string(max_unit));
        }
        features += item.feature_count;
        check();
        result.grids[i] = item;
    }
    if (has_video) encode();
    return result;
}

} // namespace

std::shared_ptr<const media::CompressedMedia>
read_glm_media_snapshot(std::string_view uri, const media::MediaAcquirePolicy& policy) {
    static MediaSnapshotStore store;
    return store.intern(decode_media_uri(uri, policy));
}

Hash128 hash_glm_vision_options(const GlmProcessorConfig& cfg) noexcept {
    Hasher128 h;
    auto update_media = [&](const GlmMediaProcessorConfig& m) {
        h.update_value(m.patch_size);
        h.update_value(m.temporal_patch_size);
        h.update_value(m.merge_size);
        h.update_value(m.patch_expand_factor);
        h.update_value(m.min_tokens);
        h.update_value(m.max_tokens);
        for (float v : m.mean) h.update_value(std::bit_cast<std::uint32_t>(v));
        for (float v : m.std) h.update_value(std::bit_cast<std::uint32_t>(v));
    };
    update_media(cfg.image);
    update_media(cfg.video);
    h.update_value(std::bit_cast<std::uint64_t>(cfg.video_fps));
    h.update_value(cfg.max_video_frames);
    return h.finish();
}

struct GlmMediaPreprocessCache::Impl : MediaCache<PreparedVisionItem> {
    using MediaCache::MediaCache;
};

struct GlmMediaMetaCache::Impl : MediaCache<InspectedMediaMeta> {
    using MediaCache::MediaCache;
};

GlmMediaPreprocessCache::GlmMediaPreprocessCache(std::size_t capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

GlmMediaPreprocessCache::~GlmMediaPreprocessCache() = default;

GlmMediaMetaCache::GlmMediaMetaCache(std::size_t capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

GlmMediaMetaCache::~GlmMediaMetaCache() = default;

GlmMediaCacheStats GlmMediaPreprocessCache::stats() const { return impl_->stats(); }

GlmMediaPreprocessCache::Unit
GlmMediaPreprocessCache::get_or_build(const GlmMediaCacheKey& key, const Builder& builder) {
    return impl_
        ->get(key, key.temporal_index, key.temporal_index + 1U,
              [&](auto, auto) { return std::array{builder()}; })
        .front();
}

std::vector<GlmMediaPreprocessCache::Unit>
GlmMediaPreprocessCache::get_units(GlmMediaCacheKey key, std::uint32_t begin, std::uint32_t end,
                                   const RangeBuilder& builder) {
    return impl_->get(key, begin, end, builder);
}

std::shared_ptr<const InspectedMediaMeta>
GlmMediaMetaCache::inspect(const media::CompressedMedia& snapshot, MediaModality modality,
                           const GlmProcessorConfig& config, Hash128 options_hash) {
    try {
        return impl_
            ->get({snapshot.content_hash, modality, options_hash}, 0U, 1U,
                  [&](auto, auto) {
                      return std::array{modality == MediaModality::Image
                                            ? inspect_glm_image_meta(snapshot.bytes, config)
                                            : inspect_glm_video_meta(snapshot.bytes, config)};
                  })
            .front();
    } catch (const media::decode::Error& ex) {
        throw RequestError(ex.kind() == media::decode::ErrorKind::BudgetExceeded
                               ? RequestErrorKind::MediaBudgetExceeded
                               : RequestErrorKind::InvalidMedia,
                           ex.what());
    }
}

struct GlmVisionHostEntry::Slots {
    std::mutex mutex;
    std::vector<Unit> units;
    Builder build;

    Slots(std::uint32_t count, Builder builder) : units(count), build(std::move(builder)) {}
};

GlmVisionHostEntry::GlmVisionHostEntry(std::uint32_t count, Builder builder)
    : slots_(std::make_shared<Slots>(count, std::move(builder))) {}

bool GlmVisionHostEntry::ready(std::uint32_t index) const {
    std::lock_guard lock(slots_->mutex);
    return slots_->units.at(index) != nullptr;
}

void GlmVisionHostEntry::release_unit(std::uint32_t index) const {
    std::lock_guard lock(slots_->mutex);
    slots_->units.at(index).reset();
}

GlmVisionHostEntry::Unit GlmVisionHostEntry::materialize_unit(std::uint32_t index) const {
    {
        std::lock_guard lock(slots_->mutex);
        if (auto item = slots_->units.at(index)) return item;
    }
    auto built = slots_->build(index, index + 1U, {}).front();
    std::lock_guard lock(slots_->mutex);
    auto& slot = slots_->units.at(index);
    if (!slot) slot = std::move(built);
    return slot;
}

void GlmVisionHostEntry::materialize(std::uint32_t begin, std::uint32_t end,
                                     const std::function<bool()>& cancelled) const {
    try {
        auto built = slots_->build(begin, end, cancelled);
        std::lock_guard lock(slots_->mutex);
        if (cancelled && cancelled()) return;
        std::move(built.begin(), built.end(), slots_->units.begin() + begin);
    } catch (const Cancelled&) {}
}

struct GlmVisionItemStore::State {
    std::mutex mutex;
    std::uint64_t next = 1;
    std::unordered_map<std::uint64_t, std::shared_ptr<const GlmVisionHostEntry>> entries;
};

GlmVisionItemStore::GlmVisionItemStore() : state_(std::make_shared<State>()) {}

std::shared_ptr<void> GlmVisionItemStore::insert_batch(std::vector<GlmVisionHostEntry> entries,
                                                       std::vector<std::uint64_t>& handles,
                                                       std::span<const std::uint64_t> assigned) {
    struct Guard {
        std::shared_ptr<State> state;
        std::vector<std::uint64_t> ids;

        ~Guard() {
            std::lock_guard lock(state->mutex);
            for (const auto id : ids) state->entries.erase(id);
        }
    };

    auto guard   = std::make_shared<Guard>();
    guard->state = state_;
    guard->ids.reserve(entries.size());
    std::lock_guard lock(state_->mutex);
    for (auto& entry : entries) {
        const auto id = assigned.empty() ? state_->next++ : assigned[guard->ids.size()];
        if (!id || !state_->entries
                        .emplace(id, std::make_shared<const GlmVisionHostEntry>(std::move(entry)))
                        .second) {
            throw std::invalid_argument("Duplicate or invalid remote GLM vision handle");
        }
        guard->ids.push_back(id);
    }
    handles = guard->ids;
    return guard;
}

std::shared_ptr<const GlmVisionHostEntry> GlmVisionItemStore::find(std::uint64_t handle) const {
    std::lock_guard lock(state_->mutex);
    const auto it = state_->entries.find(handle);
    return it == state_->entries.end() ? nullptr : it->second;
}

std::size_t GlmVisionItemStore::size() const {
    std::lock_guard lock(state_->mutex);
    return state_->entries.size();
}

GlmVisionPreprocessor::GlmVisionPreprocessor(const GlmProcessorConfig& config,
                                             std::uint32_t block_tokens,
                                             std::shared_ptr<const text::Tokenizer> tok,
                                             GlmVisionItemStore store, std::size_t cache_bytes,
                                             std::uint32_t max_unit, std::string_view domain,
                                             const models::vision::VisionOutputPool* pool)
    : config_(config), block_tokens_(block_tokens), tok_(std::move(tok)),
      store_(std::move(store)), cache_(std::make_shared<GlmMediaPreprocessCache>(cache_bytes)),
      options_hash_(hash_glm_vision_options(config)), max_unit_(max_unit), key_domain_(domain),
      pool_(pool) {
    if (!tok_ || !block_tokens_) {
        throw std::invalid_argument("Missing tokenizer or block size for GLM vision preprocessor");
    }
}

bool GlmVisionPreprocessor::is_slice_ready(const model::MultimodalSliceRef& slice,
                                           std::uint32_t offset, std::uint32_t count) const {
    if (pool_ && pool_->has_fragment(slice.unit_key(), offset, count)) return true;
    const auto entry = store_.find(slice.media_handle);
    return entry && entry->ready(slice.temporal_index);
}

void GlmVisionPreprocessor::materialize_slices(std::span<const model::MultimodalSliceRef> slices,
                                               const std::function<bool()>& cancelled) {
    while (!slices.empty() && (!cancelled || !cancelled())) {
        const auto& first = slices.front();
        const auto entry  = store_.find(first.media_handle);
        if (!entry) throw std::runtime_error("Expired GLM vision handle");
        std::size_t count = 1;
        while (count < slices.size() && slices[count].media_handle == first.media_handle &&
               slices[count].temporal_index == first.temporal_index + count) {
            ++count;
        }
        entry->materialize(first.temporal_index,
                           first.temporal_index + static_cast<std::uint32_t>(count), cancelled);
        slices = slices.subspan(count);
    }
}

void GlmVisionPreprocessor::release_slices(std::span<const model::MultimodalSliceRef> slices) {
    for (const auto& slice : slices) {
        if (auto entry = store_.find(slice.media_handle)) {
            entry->release_unit(slice.temporal_index);
        }
    }
}

GlmVisionHostEntry
GlmVisionPreprocessor::make_entry(std::shared_ptr<const media::CompressedMedia> snapshot,
                                  std::shared_ptr<const InspectedMediaMeta> meta) const {
    const auto count = static_cast<std::uint32_t>(meta->layout.grid.temporal);
    return GlmVisionHostEntry(
        count,
        [snapshot = std::move(snapshot), meta = std::move(meta), cache = cache_, config = config_,
         hash = options_hash_](std::uint32_t begin, std::uint32_t end,
                               const std::function<bool()>& cancelled) {
            media::decode::Policy policy;
            if (cancelled) {
                policy.checkpoint = [&] {
                    if (cancelled()) throw Cancelled{};
                };
            }
            return cache->get_units(
                {snapshot->content_hash, meta->layout.modality, hash}, begin, end,
                [&](auto first, auto last) {
                    std::vector<PreparedVisionItem> units;
                    units.reserve(last - first);
                    if (meta->layout.modality == MediaModality::Image) {
                        units.push_back(preprocess_glm_image_bytes(snapshot->bytes, config, policy));
                    } else {
                        stream_glm_video_units(
                            snapshot->bytes, config, *meta, first, last, policy,
                            [&](PreparedVisionItem unit) { units.push_back(std::move(unit)); });
                    }
                    return units;
                });
        });
}

std::shared_ptr<void>
GlmVisionPreprocessor::register_remote(const model::VisionRegistration& reg) {
    if (reg.mrope_handle != 0U) {
        throw std::invalid_argument("GLM5Next does not use M-RoPE handles in VisionRegistration");
    }
    const std::size_t item_count = reg.items.size();
    std::vector<std::shared_ptr<InspectedMediaMeta>> metas;
    metas.reserve(item_count);
    std::vector<std::size_t> expected_temporal(item_count, 0U);
    std::vector<std::size_t> seen_temporal(item_count, 0U);
    std::vector<std::uint64_t> ids;
    ids.reserve(item_count);
    std::unordered_map<std::uint64_t, std::size_t> handle_to_idx;
    handle_to_idx.reserve(item_count);

    for (std::size_t idx = 0; idx < item_count; ++idx) {
        const auto& d = reg.items[idx];
        if (!d.snapshot || d.snapshot->content_hash != d.content_hash ||
            d.options_hash != options_hash_) {
            throw std::invalid_argument(
                "Inconsistent remote GLM media snapshot or preprocessing options");
        }
        if (d.media_handle == 0U || !handle_to_idx.emplace(d.media_handle, idx).second) {
            throw std::invalid_argument("Invalid or duplicate remote GLM media handle");
        }
        auto meta  = std::make_shared<InspectedMediaMeta>();
        auto& item = meta->layout;
        if (d.video) {
            meta->video     = d.video->info;
            item.modality   = MediaModality::Video;
            item.timestamps = d.video->timestamps;
            if (item.timestamps.empty()) {
                throw std::invalid_argument("Remote GLM video media missing timestamps");
            }
            const auto [grid, content] = compute_glm_geometry(
                meta->video.sampled_frames, meta->video.height, meta->video.width, config_.video);
            if (static_cast<std::size_t>(grid.temporal) != item.timestamps.size()) {
                throw std::invalid_argument("Remote GLM video grid disagrees with timestamps");
            }
            item.grid              = grid;
            item.content_size      = content;
            expected_temporal[idx] = item.timestamps.size();
        } else {
            item.modality          = MediaModality::Image;
            expected_temporal[idx] = 1U;
        }
        metas.push_back(std::move(meta));
        ids.push_back(d.media_handle);
    }

    for (const auto& slice : reg.slices) {
        const auto it = handle_to_idx.find(slice.media_handle);
        if (it == handle_to_idx.end()) {
            throw std::invalid_argument("Unbound remote GLM media slices");
        }
        const std::size_t idx = it->second;
        auto& item            = metas[idx]->layout;
        const auto seen       = seen_temporal[idx];
        if (slice.temporal_index != seen || seen >= expected_temporal[idx]) {
            throw std::invalid_argument("Inconsistent remote GLM media slices");
        }
        if (item.modality == MediaModality::Video) {
            if (slice.grid_h != static_cast<std::uint32_t>(item.grid.height) ||
                slice.grid_w != static_cast<std::uint32_t>(item.grid.width)) {
                throw std::invalid_argument("Inconsistent remote GLM video slice grid");
            }
        } else {
            item.grid = {1, static_cast<int>(slice.grid_h), static_cast<int>(slice.grid_w)};
        }
        item.feature_count += slice.token_count;
        ++seen_temporal[idx];
    }

    std::vector<GlmVisionHostEntry> entries;
    entries.reserve(item_count);
    for (std::size_t idx = 0; idx < item_count; ++idx) {
        if (seen_temporal[idx] != expected_temporal[idx]) {
            throw std::invalid_argument("Incomplete remote GLM media slices");
        }
        auto& item              = metas[idx]->layout;
        item.patch_count        = item.grid.total_patches();
        item.features_per_patch = item.modality == MediaModality::Image
                                      ? config_.image.features_per_patch()
                                      : config_.video.features_per_patch();
        entries.push_back(make_entry(reg.items[idx].snapshot, std::move(metas[idx])));
    }

    std::vector<std::uint64_t> handles;
    return store_.insert_batch(std::move(entries), handles, ids);
}

model::MultimodalExpandResult
GlmVisionPreprocessor::expand(const model::MultimodalExpandInput& input) {
    const auto pads = locate_glm_media(input);
    if (input.media.empty()) return {};
    model::MultimodalExpandResult result;
    auto& tokens                                    = result.expanded_tokens;
    auto [prompt, encoded, snapshots, items, grids] = prepare_media_prompt(
        input, pads, *tok_, metadata_, config_, options_hash_, max_unit_);

    const auto semantic_count = input.semantic_byte_boundaries.size();
    std::vector<std::size_t> unit_media_indices;
    unit_media_indices.reserve(prompt.units.size());
    std::vector<std::size_t> expanded_ends;
    expanded_ends.reserve(prompt.units.size());
    std::size_t cursor = 0;

    for (std::size_t i = 0; i < prompt.units.size(); ++i) {
        const auto& ph   = prompt.units[i];
        const auto t     = ph.temporal_index;
        const auto begin = encoded.boundaries[semantic_count + 2U * i].exact_frontier;
        const auto end   = encoded.boundaries[semantic_count + 2U * i + 1U].exact_frontier;
        if (!begin || !end || *end != *begin + 1U) {
            throw std::invalid_argument("GLM media pad <|image|> must encode as one token");
        }
        tokens.insert(tokens.end(), encoded.input_ids.begin() + cursor,
                      encoded.input_ids.begin() + *begin);
        cursor             = *end;
        const auto& item   = grids[ph.media_index];
        const auto count   = item.feature_count / static_cast<std::uint32_t>(item.grid.temporal);
        const auto pos     = static_cast<std::uint32_t>(tokens.size());
        const auto content = snapshots[ph.media_index]->content_hash;
        if (t == 0U) result.mm_tags.push_back({pos / block_tokens_, content});
        tokens.insert(tokens.end(), count, encoded.input_ids[*begin]);
        expanded_ends.push_back(tokens.size());
        Hasher128 hash;
        hash.update(key_domain_);
        hash.update_value(content);
        hash.update_value(static_cast<std::uint32_t>(item.modality));
        hash.update_value(options_hash_);
        hash.update_value(t);
        unit_media_indices.push_back(ph.media_index);
        result.slices.push_back({0U, hash.finish(), t, pos, count, 1U,
                                 static_cast<std::uint32_t>(item.grid.height),
                                 static_cast<std::uint32_t>(item.grid.width)});
    }
    tokens.insert(tokens.end(), encoded.input_ids.begin() + cursor, encoded.input_ids.end());

    for (std::size_t i = 0; i < semantic_count; ++i) {
        const auto& b       = encoded.boundaries[i];
        const auto frontier = b.exact_frontier.value_or(b.stable_frontier);
        auto expanded       = frontier;
        for (std::size_t j = 0; j < prompt.units.size(); ++j) {
            const auto end = *encoded.boundaries[semantic_count + 2U * j + 1U].exact_frontier;
            if (end > frontier) break;
            expanded = expanded_ends[j] + (frontier - end);
        }
        result.semantic_token_boundaries.push_back(static_cast<std::uint32_t>(expanded));
    }

    // GLM5Next text MLA uses 1D positions (no M-RoPE).
    result.mrope = {};
    if (input.count_only) return result;

    std::vector<GlmVisionHostEntry> entries;
    entries.reserve(items.size());
    for (std::size_t i = 0; i < items.size(); ++i) {
        entries.push_back(make_entry(snapshots[i], items[i]));
    }
    std::vector<std::uint64_t> handles;
    result.host_guard = store_.insert_batch(std::move(entries), handles);
    if (auto* prep = media::VisionPreparation::current()) {
        result.host_guard = prep->bind(std::move(result.host_guard));
    }
    for (std::size_t i = 0; i < unit_media_indices.size(); ++i) {
        result.slices[i].media_handle = handles[unit_media_indices[i]];
    }
    if (input.export_media) {
        auto reg          = std::make_shared<model::VisionRegistration>();
        reg->seq_len      = static_cast<std::uint32_t>(tokens.size());
        reg->mrope_handle = 0U;
        reg->slices       = result.slices;
        for (std::size_t i = 0; i < items.size(); ++i) {
            auto& d        = reg->items.emplace_back();
            d.media_handle = handles[i];
            d.snapshot     = std::move(snapshots[i]);
            d.content_hash = d.snapshot->content_hash;
            d.options_hash = options_hash_;
            if (items[i]->layout.modality == MediaModality::Video) {
                d.video = std::make_shared<const model::RemoteMediaDescriptor::Video>(
                    items[i]->video, items[i]->layout.timestamps);
            }
        }
        result.registration = std::move(reg);
    }
    return result;
}

} // namespace ninfer::models::glm5next::vision
