#include "common/qwen/vision/media_cache.h"

#include <bit>
#include <future>
#include <exception>
#include <list>
#include <optional>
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
        return static_cast<std::size_t>(h ^ k.temporal_index);
    }
};

std::size_t approx_item_bytes(const PreparedVisionItem& item) noexcept {
    return sizeof(PreparedVisionItem) + item.patches_bf16.size() * sizeof(std::uint16_t) +
           item.audio_mel_bf16.size() * sizeof(std::uint16_t) +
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
        MediaCacheKey key;
        Ptr item;
        std::size_t cost;
    };

    std::mutex mutex_;
    std::list<Node> lru_;
    std::unordered_map<MediaCacheKey, typename std::list<Node>::iterator, MediaCacheKeyHash>
        entries_;
    std::unordered_map<MediaCacheKey, std::shared_future<Ptr>, MediaCacheKeyHash> inflight_;
    MediaCacheStats stats_;

    void retain(MediaCacheKey key, const Ptr& item) {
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

    MediaCacheStats stats() {
        std::lock_guard lock(mutex_);
        stats_.entries  = entries_.size();
        stats_.inflight = inflight_.size();
        return stats_;
    }

    // Claim all missing units under one lock before decoding, so overlapping
    // windows can join a flight without waiting on each other in a cycle.
    template <class Build>
    std::vector<Ptr> get(MediaCacheKey key, std::uint32_t begin, std::uint32_t end,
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
                    // Cancellation belongs to the builder, never a different request.
                    result[i - begin] = get(key, i, i + 1, build).front();
                }
            }
        }
        return result;
    }
};
} // namespace

std::shared_ptr<const media::CompressedMedia>
read_media_snapshot(std::string_view uri, const media::MediaAcquirePolicy& policy) {
    static MediaSnapshotStore store;
    return store.intern(decode_media_uri(uri, policy));
}

Hash128 hash_vision_options(const VisionConfig& cfg,
                            const VisionPreprocessorOptions& opts) noexcept {
    Hasher128 h;
    h.update_value(static_cast<std::uint32_t>(cfg.kind));
    h.update_value(cfg.patch_size);
    h.update_value(cfg.temporal_patch_size);
    h.update_value(cfg.spatial_merge_size);
    h.update_value(cfg.window_kernel_size);
    h.update_value(cfg.padded_patch_width);
    h.update_value(opts.image_min_pixels);
    h.update_value(opts.image_max_pixels);
    h.update_value(opts.video_min_pixels);
    h.update_value(opts.video_max_pixels);
    h.update_value(opts.video_min_frames);
    h.update_value(opts.video_max_frames);
    h.update_value(std::bit_cast<std::uint64_t>(opts.video_fps));
    if (cfg.kind == VisionKind::MiniCpmV4_7) {
        h.update_value(static_cast<std::uint8_t>(opts.slice_mode ? 1 : 0));
        h.update_value(opts.scale_resolution);
        h.update_value(opts.max_slice_nums);
        h.update_value(static_cast<std::uint8_t>(opts.use_image_id ? 1 : 0));
        h.update_value(static_cast<std::uint8_t>(opts.enable_audio ? 1 : 0));
        h.update_value(static_cast<std::uint8_t>(opts.audio_stream_input ? 1 : 0));
        h.update_value(opts.audio_pool_step);
        h.update_value(opts.audio_chunk_tokens);
    }
    return h.finish();
}

struct MediaPreprocessCache::Impl : MediaCache<PreparedVisionItem> {
    using MediaCache::MediaCache;
};

struct MediaMetaCache::Impl : MediaCache<InspectedMediaMeta> {
    using MediaCache::MediaCache;
};

MediaPreprocessCache::MediaPreprocessCache(std::size_t capacity)
    : impl_(std::make_unique<Impl>(capacity)) {}

MediaPreprocessCache::~MediaPreprocessCache() = default;

MediaMetaCache::MediaMetaCache(std::size_t capacity) : impl_(std::make_unique<Impl>(capacity)) {}

MediaMetaCache::~MediaMetaCache() = default;

MediaCacheStats MediaPreprocessCache::stats() const { return impl_->stats(); }

std::shared_ptr<const PreparedVisionItem>
MediaPreprocessCache::get_or_build(const MediaCacheKey& key, const Builder& builder) {
    return impl_
        ->get(key, key.temporal_index, key.temporal_index + 1,
              [&](auto, auto) { return std::array{builder()}; })
        .front();
}

std::vector<MediaPreprocessCache::Unit>
MediaPreprocessCache::get_units(MediaCacheKey key, std::uint32_t begin, std::uint32_t end,
                                const RangeBuilder& builder) {
    return impl_->get(key, begin, end, builder);
}

std::shared_ptr<const InspectedMediaMeta>
MediaMetaCache::inspect(const media::CompressedMedia& snapshot, MediaModality modality,
                        const VisionConfig& config, const VisionPreprocessorOptions& options,
                        Hash128 options_hash) {
    try {
        return impl_
            ->get({snapshot.content_hash, modality, options_hash}, 0, 1,
                  [&](auto, auto) {
                      if (modality == MediaModality::Audio) {
                          return std::array{inspect_audio_meta(snapshot.bytes, options)};
                      }
                      return std::array{modality == MediaModality::Image
                                            ? inspect_image_meta(snapshot.bytes, config, options)
                                            : inspect_video_meta(snapshot.bytes, config, options)};
                  })
            .front();
    } catch (const media::decode::Error& ex) {
        throw RequestError(ex.kind() == media::decode::ErrorKind::BudgetExceeded
                               ? RequestErrorKind::MediaBudgetExceeded
                               : RequestErrorKind::InvalidMedia,
                           ex.what());
    }
}

struct VisionHostEntry::Slots {
    std::mutex mutex;
    std::vector<Unit> units;
    Builder build;

    Slots(std::uint32_t count, Builder builder) : units(count), build(std::move(builder)) {}
};

VisionHostEntry::VisionHostEntry(std::uint32_t count, Builder builder)
    : slots_(std::make_shared<Slots>(count, std::move(builder))) {}

bool VisionHostEntry::ready(std::uint32_t index) const {
    std::lock_guard lock(slots_->mutex);
    return slots_->units.at(index) != nullptr;
}

void VisionHostEntry::release_unit(std::uint32_t index) const {
    std::lock_guard lock(slots_->mutex);
    slots_->units.at(index).reset();
}

VisionHostEntry::Unit VisionHostEntry::materialize_unit(std::uint32_t index) const {
    {
        std::lock_guard lock(slots_->mutex);
        if (auto item = slots_->units.at(index)) return item;
    }
    auto built = slots_->build(index, index + 1, {}).front();
    std::lock_guard lock(slots_->mutex);
    auto& slot = slots_->units.at(index);
    if (!slot) slot = std::move(built);
    return slot;
}

void VisionHostEntry::materialize(std::uint32_t begin, std::uint32_t end,
                                  const std::function<bool()>& cancelled) const {
    try {
        auto built = slots_->build(begin, end, cancelled);
        std::lock_guard lock(slots_->mutex);
        if (cancelled && cancelled()) return;
        std::move(built.begin(), built.end(), slots_->units.begin() + begin);
    } catch (const Cancelled&) {}
}

struct VisionItemStore::State {
    std::mutex mutex;
    std::uint64_t next = 1;
    std::unordered_map<std::uint64_t, std::shared_ptr<const VisionHostEntry>> entries;
};

VisionItemStore::VisionItemStore() : state_(std::make_shared<State>()) {}

std::shared_ptr<void> VisionItemStore::insert_batch(std::vector<VisionHostEntry> entries,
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
        if (!id || !state_->entries.emplace(id, std::make_shared<const VisionHostEntry>(std::move(entry))).second)
            throw std::invalid_argument("Duplicate or invalid remote vision handle");
        guard->ids.push_back(id);
    }
    handles = guard->ids;
    return guard;
}

std::shared_ptr<const VisionHostEntry> VisionItemStore::find(std::uint64_t handle) const {
    std::lock_guard lock(state_->mutex);
    const auto it = state_->entries.find(handle);
    return it == state_->entries.end() ? nullptr : it->second;
}

std::size_t VisionItemStore::size() const {
    std::lock_guard lock(state_->mutex);
    return state_->entries.size();
}

VisionPreprocessor::VisionPreprocessor(const VisionConfig& config,
                                       const VisionPreprocessorOptions& options,
                                       std::uint32_t block_tokens,
                                       std::shared_ptr<const text::Tokenizer> tok,
                                       VisionItemStore store, std::size_t cache_bytes,
                                       std::uint32_t max_unit, std::string_view domain,
                                       const models::vision::VisionOutputPool* pool)
    : config_(config), options_(options), block_tokens_(block_tokens), tok_(std::move(tok)),
      store_(std::move(store)), cache_(std::make_shared<MediaPreprocessCache>(cache_bytes)),
      options_hash_(hash_vision_options(config, options)), max_unit_(max_unit),
      key_domain_(domain), pool_(pool) {
    if (!tok_ || !block_tokens_) throw std::invalid_argument("Missing tokenizer or block size");
}

bool VisionPreprocessor::is_slice_ready(const model::MultimodalSliceRef& slice,
                                         std::uint32_t offset, std::uint32_t count) const {
    if (pool_ && pool_->has_fragment(slice.unit_key(), slice.unit_offset + offset, count))
        return true;
    const auto entry = store_.find(slice.media_handle);
    return entry && entry->ready(slice.temporal_index);
}

void VisionPreprocessor::materialize_slices(std::span<const model::MultimodalSliceRef> slices,
                                            const std::function<bool()>& cancelled) {
    while (!slices.empty() && !cancelled()) {
        const auto& first = slices.front();
        const auto entry = store_.find(first.media_handle);
        if (!entry) throw std::runtime_error("Expired vision handle");
        std::size_t count = 1;
        while (count < slices.size() && slices[count].media_handle == first.media_handle &&
               slices[count].temporal_index == first.temporal_index + count)
            ++count;
        entry->materialize(first.temporal_index, first.temporal_index + count, cancelled);
        slices = slices.subspan(count);
    }
}

void VisionPreprocessor::release_slices(std::span<const model::MultimodalSliceRef> slices) {
    for (const auto& slice : slices)
        if (auto entry = store_.find(slice.media_handle)) entry->release_unit(slice.temporal_index);
}

VisionHostEntry
VisionPreprocessor::make_entry(std::shared_ptr<const media::CompressedMedia> snapshot,
                               std::shared_ptr<const InspectedMediaMeta> meta) const {
    const auto count = meta->layout.unit_count();
    return VisionHostEntry(count, [snapshot = std::move(snapshot), meta = std::move(meta),
                                   cache = cache_, config = config_, options = options_,
                                   hash = options_hash_](std::uint32_t begin, std::uint32_t end,
                                                         const std::function<bool()>& cancelled) {
        media::decode::Policy policy;
        if (cancelled)
            policy.checkpoint = [&] {
                if (cancelled()) throw Cancelled{};
            };
        return cache->get_units({snapshot->content_hash, meta->layout.modality, hash}, begin, end,
                                [&](auto first, auto last) {
                                    if (meta->layout.modality == MediaModality::Audio) {
                                        return preprocess_audio_units(snapshot->bytes, *meta, first,
                                                                      last, policy);
                                    }
                                    if (meta->layout.modality == MediaModality::Image) {
                                        if (config.kind == VisionKind::MiniCpmV4_7) {
                                            return preprocess_minicpm_image_units(
                                                snapshot->bytes, config, options, first, last,
                                                policy);
                                        }
                                        std::vector<PreparedVisionItem> units;
                                        units.reserve(1);
                                        units.push_back(preprocess_image_bytes(
                                            snapshot->bytes, config, options, policy));
                                        return units;
                                    }
                                    std::vector<PreparedVisionItem> units;
                                    units.reserve(last - first);
                                    const auto v_cnt = meta->layout.vision_unit_count();
                                    if (first < v_cnt) {
                                        const auto v_last = std::min<std::uint32_t>(last, v_cnt);
                                        stream_video_units(snapshot->bytes, config, *meta, first,
                                                           v_last, policy,
                                                           [&](PreparedVisionItem unit) {
                                                               units.push_back(std::move(unit));
                                                           });
                                    }
                                    if (last > v_cnt) {
                                        const auto a_first =
                                            first > v_cnt ? static_cast<std::size_t>(first - v_cnt)
                                                          : 0U;
                                        const auto a_last = static_cast<std::size_t>(last - v_cnt);
                                        auto aunits = preprocess_audio_units(
                                            snapshot->bytes, *meta, a_first, a_last, policy);
                                        for (auto& au : aunits) { units.push_back(std::move(au)); }
                                    }
                                    return units;
                                });
    });
}

std::shared_ptr<void> VisionPreprocessor::register_remote(const model::VisionRegistration& reg) {
    if (reg.mrope_handle == 0U) {
        throw std::invalid_argument("Invalid remote M-RoPE handle");
    }
    const bool minicpm           = config_.kind == VisionKind::MiniCpmV4_7;
    const std::size_t item_count = reg.items.size();
    std::vector<std::shared_ptr<InspectedMediaMeta>> metas;
    metas.reserve(item_count);
    std::vector<std::size_t> expected_temporal(item_count, 0U);
    std::vector<std::size_t> seen_temporal(item_count, 0U);
    std::vector<std::uint64_t> ids;
    ids.reserve(item_count + 1U);
    std::unordered_map<std::uint64_t, std::size_t> handle_to_idx;
    handle_to_idx.reserve(item_count);

    // Pass 1: validate item descriptors and index by media_handle (independent of prompt order).
    for (std::size_t idx = 0; idx < item_count; ++idx) {
        const auto& d = reg.items[idx];
        if (!d.snapshot || d.snapshot->content_hash != d.content_hash ||
            d.options_hash != options_hash_) {
            throw std::invalid_argument(
                "Inconsistent remote media snapshot or preprocessing options");
        }
        if (d.media_handle == 0U || d.media_handle == reg.mrope_handle ||
            !handle_to_idx.emplace(d.media_handle, idx).second) {
            throw std::invalid_argument("Invalid or duplicate remote media handle");
        }
        auto meta  = std::make_shared<InspectedMediaMeta>();
        auto& item = meta->layout;
        if (d.video) {
            meta->video     = d.video->info;
            item.modality   = MediaModality::Video;
            item.timestamps = d.video->timestamps;
            if (item.timestamps.empty()) {
                throw std::invalid_argument("Remote video media missing timestamps");
            }
            expected_temporal[idx] = item.timestamps.size();
        } else if (!minicpm) {
            expected_temporal[idx] = 1U;
        }
        metas.push_back(std::move(meta));
        ids.push_back(d.media_handle);
    }

    if (minicpm) {
        for (const auto& slice : reg.slices) {
            const auto it = handle_to_idx.find(slice.media_handle);
            if (it != handle_to_idx.end() && !reg.items[it->second].video) {
                ++expected_temporal[it->second];
            }
        }
        for (std::size_t idx = 0; idx < item_count; ++idx) {
            if (!reg.items[idx].video && expected_temporal[idx] == 0U) {
                throw std::invalid_argument("Remote MiniCPM image has no slices");
            }
        }
    }

    // Pass 2: join slices by media_handle while preserving rendered prompt order for M-RoPE runs.
    std::vector<MediaTokenRun> runs;
    runs.reserve(reg.slices.size());
    for (const auto& slice : reg.slices) {
        const auto it = handle_to_idx.find(slice.media_handle);
        if (it == handle_to_idx.end()) {
            throw std::invalid_argument("Unbound remote media slices");
        }
        const std::size_t idx = it->second;
        auto& item            = metas[idx]->layout;
        const auto seen       = seen_temporal[idx];
        if (slice.temporal_index != seen || seen >= expected_temporal[idx] ||
            (!minicpm && seen > 0U &&
             (slice.grid_h != static_cast<std::uint32_t>(item.grid.height) ||
              slice.grid_w != static_cast<std::uint32_t>(item.grid.width)))) {
            throw std::invalid_argument("Inconsistent remote media slices");
        }
        if (minicpm) {
            const VisionGrid ug{1, static_cast<int>(slice.grid_h), static_cast<int>(slice.grid_w)};
            item.sub_grids.push_back(ug);
            if (seen == 0U) {
                item.grid = {static_cast<int>(expected_temporal[idx]), ug.height, ug.width};
            }
            item.patch_count += ug.patches_per_frame();
        } else {
            item.grid = {static_cast<int>(expected_temporal[idx]), static_cast<int>(slice.grid_h),
                         static_cast<int>(slice.grid_w)};
        }
        item.feature_count += slice.token_count;
        ++seen_temporal[idx];
        runs.push_back({slice.token_position, slice.token_count,
                        static_cast<std::uint32_t>(idx), slice.temporal_index});
    }

    // Pass 3: finalize layouts after all slices are attached, then compute M-RoPE and insert.
    std::vector<VisionHostEntry> entries;
    entries.reserve(item_count + 1U);
    std::vector<PreparedVisionItem> grids;
    grids.reserve(item_count);
    for (std::size_t idx = 0; idx < item_count; ++idx) {
        if (seen_temporal[idx] != expected_temporal[idx]) {
            throw std::invalid_argument("Inconsistent remote media slices");
        }
        auto& item = metas[idx]->layout;
        if (!minicpm) { item.patch_count = item.grid.total_patches(); }
        item.features_per_patch = static_cast<std::uint32_t>(config_.patch_width());
        grids.push_back(item);
        entries.push_back(make_entry(reg.items[idx].snapshot, std::move(metas[idx])));
    }

    auto& coords   = entries.emplace_back();
    coords.seq_len = reg.seq_len;
    coords.mrope_positions =
        (minicpm ? compute_canvas_mrope_positions_from_runs(reg.seq_len, grids, runs, config_)
                 : compute_mrope_positions(reg.seq_len, grids, runs, config_))
            .positions;
    ids.push_back(reg.mrope_handle);
    std::vector<std::uint64_t> handles;
    return store_.insert_batch(std::move(entries), handles, ids);
}

model::MultimodalExpandResult
VisionPreprocessor::expand(const model::MultimodalExpandInput& input) {
    const auto pads = locate_media(input);
    if (input.media.empty()) return {};
    model::MultimodalExpandResult result;
    auto& tokens                                    = result.expanded_tokens;
    auto [prompt, encoded, snapshots, items, grids] = prepare_media_prompt(
        input, pads, *tok_, metadata_, config_, options_, options_hash_, max_unit_);
    const auto semantic_count = input.semantic_byte_boundaries.size();
    const auto ratio          = static_cast<std::uint32_t>(config_.raw_patches_per_token());
    std::vector<MediaTokenRun> runs;
    std::vector<std::size_t> slice_media_indices;
    std::vector<std::size_t> expanded_ends;
    std::vector<bool> tagged_media(grids.size(), false);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < prompt.units.size(); ++i) {
        const auto& ph   = prompt.units[i];
        const auto t     = ph.temporal_index;
        const auto begin = encoded.boundaries[semantic_count + 2 * i].exact_frontier;
        const auto end   = encoded.boundaries[semantic_count + 2 * i + 1].exact_frontier;
        if (!begin || !end || *end != *begin + 1)
            throw std::invalid_argument("media pad must encode as one token");
        tokens.insert(tokens.end(), encoded.input_ids.begin() + cursor,
                      encoded.input_ids.begin() + *begin);
        cursor             = *end;
        const auto& item   = grids[ph.media_index];
        const auto pos     = static_cast<std::uint32_t>(tokens.size());
        const auto content = snapshots[ph.media_index]->content_hash;
        if (!tagged_media[ph.media_index]) {
            result.mm_tags.push_back({pos / block_tokens_, content});
            tagged_media[ph.media_index] = true;
        }
        std::uint32_t count = 0;
        std::uint32_t gh = 0, gw = 0, gt = 0;
        std::uint32_t u_off = 0, u_total = 0;
        if (ph.is_audio) {
            count   = ph.slice_tokens;
            u_off   = ph.unit_offset;
            u_total = ph.unit_tokens;
        } else {
            const auto ug = item.unit_grid(t);
            count         = ug.patches_per_frame() / ratio;
            gt            = 1U;
            gh            = static_cast<std::uint32_t>(ug.height);
            gw            = static_cast<std::uint32_t>(ug.width);
            runs.push_back({pos, count, static_cast<std::uint32_t>(ph.media_index), t});
        }
        tokens.insert(tokens.end(), count, encoded.input_ids[*begin]);
        expanded_ends.push_back(tokens.size());
        Hasher128 hash;
        hash.update(key_domain_);
        hash.update_value(content);
        hash.update_value(static_cast<std::uint32_t>(ph.is_audio ? MediaModality::Audio
                                                                 : item.modality));
        hash.update_value(options_hash_);
        hash.update_value(t);
        slice_media_indices.push_back(ph.media_index);
        result.slices.push_back({0, hash.finish(), t, pos, count, gt, gh, gw, u_off, u_total});
    }
    tokens.insert(tokens.end(), encoded.input_ids.begin() + cursor, encoded.input_ids.end());
    for (std::size_t i = 0; i < semantic_count; ++i) {
        const auto& b       = encoded.boundaries[i];
        const auto frontier = b.exact_frontier.value_or(b.stable_frontier);
        auto expanded       = frontier;
        for (std::size_t j = 0; j < prompt.units.size(); ++j) {
            const auto end = *encoded.boundaries[semantic_count + 2 * j + 1].exact_frontier;
            if (end > frontier) break;
            expanded = expanded_ends[j] + (frontier - end);
        }
        result.semantic_token_boundaries.push_back(static_cast<std::uint32_t>(expanded));
    }
    auto mrope =
        config_.kind == VisionKind::MiniCpmV4_7
            ? compute_canvas_mrope_positions(tokens, grids, runs, *tok_, config_, options_)
            : compute_mrope_positions(static_cast<std::uint32_t>(tokens.size()), grids, runs,
                                      config_);
    const auto delta = mrope.rope_delta;
    result.mrope     = {delta, delta, delta, true, 0};
    if (input.count_only) return result;
    if (auto* prep = media::VisionPreparation::current())
        prep->lease->charge(mrope.positions.size() * sizeof(std::int32_t));
    std::vector<VisionHostEntry> entries;
    entries.reserve(pads.size() + 1);
    for (std::size_t i = 0; i < items.size(); ++i) {
        entries.push_back(make_entry(snapshots[i], items[i]));
    }
    auto& coords           = entries.emplace_back();
    coords.mrope_positions = std::move(mrope.positions);
    coords.seq_len         = static_cast<std::uint32_t>(tokens.size());
    std::vector<std::uint64_t> handles;
    result.host_guard = store_.insert_batch(std::move(entries), handles);
    if (auto* prep = media::VisionPreparation::current())
        result.host_guard = prep->bind(std::move(result.host_guard));
    for (std::size_t i = 0; i < slice_media_indices.size(); ++i)
        result.slices[i].media_handle = handles[slice_media_indices[i]];
    result.mrope.host_positions_handle = handles.back();
    if (input.export_media) {
        auto reg = std::make_shared<model::VisionRegistration>();
        reg->seq_len = static_cast<std::uint32_t>(tokens.size());
        reg->mrope_handle = handles.back();
        reg->slices = result.slices;
        for (std::size_t i = 0; i < items.size(); ++i) {
            auto& d = reg->items.emplace_back();
            d.media_handle = handles[i];
            d.snapshot = std::move(snapshots[i]);
            d.content_hash = d.snapshot->content_hash;
            d.options_hash = options_hash_;
            if (items[i]->layout.modality == MediaModality::Video)
                d.video = std::make_shared<const model::RemoteMediaDescriptor::Video>(
                    items[i]->video, items[i]->layout.timestamps);
        }
        result.registration = std::move(reg);
    }
    return result;
}

} // namespace ninfer::models::qwen::vision
