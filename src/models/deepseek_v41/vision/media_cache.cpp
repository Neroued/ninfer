#include "deepseek_v41/vision/media_cache.h"

#include "ninfer/error.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <future>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ninfer::models::deepseek_v41::vision {
namespace {

using Snapshot = std::shared_ptr<const media::CompressedMedia>;
using Unit     = std::shared_ptr<const PreparedVisionItem>;
using Cancel   = std::function<bool()>;

struct Cancelled {};

Hash128 image_key(const model::RemoteMediaDescriptor& image, std::uint32_t h, std::uint32_t w) {
    Hasher128 hash;
    hash.update_value(image.content_hash);
    hash.update_value(image.options_hash);
    hash.update_value(h);
    hash.update_value(w);
    return hash.finish();
}

// Caches are private to an immutable processor configuration. Only the content
// hash varies within them. Use bytes for patch retention and entries for grids.
template <typename T>
class ImageCache {
    using Ptr = std::shared_ptr<const T>;

    struct Entry {
        Hash128 key;
        Ptr value;
        std::size_t cost;
    };

    std::mutex mutex_;
    std::list<Entry> lru_;
    std::unordered_map<Hash128, typename std::list<Entry>::iterator> entries_;
    std::unordered_map<Hash128, std::shared_future<Ptr>> pending_;
    std::size_t capacity_, used_ = 0;

    void retain(Hash128 key, const Ptr& value) {
        std::size_t cost = 1;
        if constexpr (std::is_same_v<T, PreparedVisionItem>) {
            cost = sizeof(T) + value->patches_bf16.size() * sizeof(std::uint16_t);
        }
        if (cost > capacity_) return;
        while (cost > capacity_ - used_) {
            used_ -= lru_.back().cost;
            entries_.erase(lru_.back().key);
            lru_.pop_back();
        }
        lru_.push_front({key, value, cost});
        entries_.emplace(key, lru_.begin());
        used_ += cost;
    }

public:
    explicit ImageCache(std::size_t capacity) : capacity_(capacity) {}

    template <class Build>
    Ptr get(Hash128 key, const Build& build) {
        std::unique_lock lock(mutex_);
        for (;;) {
            if (auto it = entries_.find(key); it != entries_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second);
                return it->second->value;
            }
            auto it = pending_.find(key);
            if (it == pending_.end()) break;
            auto future = it->second;
            lock.unlock();
            try {
                return future.get();
            } catch (const Cancelled&) {
                // One request's cancellation must not cancel another request.
                lock.lock();
            }
        }
        std::promise<Ptr> promise;
        pending_.emplace(key, promise.get_future().share());
        lock.unlock();
        try {
            auto value = std::make_shared<const T>(build());
            lock.lock();
            retain(key, value);
            pending_.erase(key);
            promise.set_value(value);
            return value;
        } catch (...) {
            if (!lock.owns_lock()) lock.lock();
            pending_.erase(key);
            promise.set_exception(std::current_exception());
            throw;
        }
    }
};

struct ImagePosition {
    std::size_t token, media_index;
};

struct CompactPrompt {
    text::BoundaryEncodedText encoded;
    std::vector<ImagePosition> images;
};

void check_length(std::size_t n, std::size_t limit) {
    if (n > limit) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "expanded prompt exceeds " + std::to_string(limit) + " tokens");
    }
}

CompactPrompt tokenize(const model::MultimodalExpandInput& input, const text::Tokenizer& tokenizer,
                       TokenId image_token_id, std::size_t limit) {
    for (const auto& media : input.media) {
        if (media.kind != "image") throw std::invalid_argument("expected image media");
    }
    std::vector<MediaPlaceholder> pads;
    auto markers = std::vector<std::size_t>(input.semantic_byte_boundaries.begin(),
                                            input.semantic_byte_boundaries.end());
    auto cuts =
        std::vector<std::size_t>(input.segment_boundaries.begin(), input.segment_boundaries.end());
    std::vector<bool> seen(input.media.size());
    for (const auto& pad : input.placeholders) {
        if (text::overlaps(input.literal_spans, pad.byte_begin, pad.byte_end)) continue;
        if (pad.is_video || pad.byte_begin >= pad.byte_end ||
            pad.byte_end > input.rendered_prompt.size() || pad.media_index >= seen.size() ||
            seen[pad.media_index]) {
            throw std::invalid_argument("invalid image placeholder");
        }
        seen[pad.media_index] = true;
        pads.push_back(pad);
    }
    std::ranges::sort(pads, {}, &MediaPlaceholder::byte_begin);
    for (const auto& pad : pads) {
        markers.insert(markers.end(), {pad.byte_begin, pad.byte_end});
        cuts.insert(cuts.end(), {pad.byte_begin, pad.byte_end});
    }

    CompactPrompt result;
    result.encoded = tokenizer.encode_segmented_with_boundaries(
        input.rendered_prompt, markers, cuts, {.max_tokens = limit + 1}, input.literal_spans);
    const auto& ids = result.encoded.input_ids;
    check_length(ids.size(), limit);
    // Discover placeholders by ID across tokenizer spelling revisions. Explicit
    // template offsets additionally bind a particular input (possibly reordered).
    for (std::size_t t = 0; t < ids.size(); ++t) {
        if (ids[t] != image_token_id) continue;
        const auto i = result.images.size();
        if (input.placeholders.empty()) {
            result.images.push_back({t, i});
        } else {
            const auto marker   = input.semantic_byte_boundaries.size() + i * 2;
            const auto& offsets = result.encoded.boundaries;
            if (i >= pads.size() || offsets[marker].exact_frontier != t ||
                offsets[marker + 1].exact_frontier != t + 1) {
                throw std::invalid_argument("image placeholder must encode as one image token");
            }
            result.images.push_back({t, pads[i].media_index});
        }
    }
    if (result.images.size() != input.media.size() ||
        (!input.placeholders.empty() && pads.size() != input.media.size())) {
        throw std::invalid_argument("image token and media counts differ");
    }
    result.encoded.boundaries.resize(input.semantic_byte_boundaries.size());
    return result;
}

} // namespace

struct VisionPreprocessor::Cache : std::enable_shared_from_this<Cache> {
    const ProcessorConfig config;
    const Hash128 options_hash;
    ImageCache<ImageGrid> grids{8192};
    ImageCache<PreparedVisionItem> patches;
    std::mutex mutex;
    std::unordered_map<Hash128, std::weak_ptr<const media::CompressedMedia>> live;

    Cache(ProcessorConfig cfg, std::size_t bytes)
        : config(cfg), options_hash(hash_vision_options(config)), patches(bytes) {}

    // VisionHostBudget charges concurrent references once. Share the actual
    // compressed storage for exactly as long as the snapshots remain live.
    Snapshot acquire(std::string_view uri, const media::MediaAcquirePolicy& policy) {
        auto bytes     = media::acquire_media(uri, policy);
        const auto key = hash128(std::as_bytes(std::span(bytes)));
        Snapshot candidate(new media::CompressedMedia{std::move(bytes), key},
                           [owner = weak_from_this(), key](const media::CompressedMedia* image) {
                               delete image;
                               if (auto cache = owner.lock()) {
                                   std::lock_guard lock(cache->mutex);
                                   auto it = cache->live.find(key);
                                   if (it != cache->live.end() && it->second.expired())
                                       cache->live.erase(it);
                               }
                           });
        std::lock_guard lock(mutex);
        auto& slot = live[key];
        if (auto hit = slot.lock()) return hit;
        slot = candidate;
        return candidate;
    }

    Unit prepare(const Snapshot& snapshot, const Cancel& cancelled) {
        return patches.get(snapshot->content_hash, [&] {
            media::decode::Policy policy;
            if (cancelled)
                policy.checkpoint = [&] {
                    if (cancelled()) throw Cancelled{};
                };
            return preprocess_image_bytes(snapshot->bytes, config, policy);
        });
    }
};

struct VisionItemStore::State {
    struct Entry {
        std::function<Unit(const Cancel&)> build;
        Unit ready;
    };

    std::mutex mutex;
    std::atomic<std::uint64_t> next{1};
    std::unordered_map<std::uint64_t, std::shared_ptr<Entry>> entries;

    Unit materialize(std::uint64_t id, const Cancel& cancelled) {
        std::unique_lock lock(mutex);
        auto it = entries.find(id);
        if (it == entries.end()) throw std::runtime_error("expired vision handle");
        auto entry = it->second;
        if (entry->ready) return entry->ready;
        lock.unlock();
        auto unit = entry->build(cancelled);
        if (cancelled && cancelled()) throw Cancelled{};
        lock.lock();
        if (!entry->ready) entry->ready = std::move(unit);
        return entry->ready;
    }
};

VisionItemStore::VisionItemStore() : state_(std::make_shared<State>()) {}

Unit VisionItemStore::materialize(std::uint64_t handle) const {
    return state_->materialize(handle, {});
}

std::size_t VisionItemStore::size() const {
    std::lock_guard lock(state_->mutex);
    return state_->entries.size();
}

std::uint64_t VisionItemStore::insert_ready(std::shared_ptr<const PreparedVisionItem> item) {
    if (!item) throw std::invalid_argument("VisionItemStore::insert_ready: null item");
    const auto id = state_->next.fetch_add(1, std::memory_order_relaxed);
    auto entry    = std::make_shared<State::Entry>();
    entry->ready  = std::move(item);
    std::lock_guard lock(state_->mutex);
    state_->entries.emplace(id, std::move(entry));
    return id;
}

void VisionItemStore::erase(std::uint64_t handle) {
    std::lock_guard lock(state_->mutex);
    state_->entries.erase(handle);
}

VisionPreprocessor::VisionPreprocessor(ProcessorConfig config, std::uint32_t block_tokens,
                                       std::shared_ptr<const text::Tokenizer> tokenizer,
                                       VisionItemStore store, std::size_t cache_bytes,
                                       std::uint32_t max_unit_tokens,
                                       const models::vision::VisionOutputPool* pool)
    : cache_(std::make_shared<Cache>(config, cache_bytes)), block_tokens_(block_tokens),
      tokenizer_(std::move(tokenizer)), store_(std::move(store)), max_unit_tokens_(max_unit_tokens),
      pool_(pool) {
    if (!block_tokens_ || !tokenizer_ || !tokenizer_->is_valid_token(config.image_token_id)) {
        throw std::invalid_argument(
            "vision requires a block size and a tokenizer with the image id");
    }
}

bool VisionPreprocessor::is_slice_ready(const model::MultimodalSliceRef& slice,
                                        std::uint32_t offset, std::uint32_t count) const {
    if (pool_ && pool_->has_fragment(slice.unit_key(), offset, count)) return true;
    auto& state = *store_.state_;
    std::lock_guard lock(state.mutex);
    const auto it = state.entries.find(slice.media_handle);
    return it != state.entries.end() && it->second->ready;
}

void VisionPreprocessor::materialize_slices(std::span<const model::MultimodalSliceRef> slices,
                                            const Cancel& cancelled) {
    try {
        for (const auto& slice : slices) {
            if (cancelled && cancelled()) return;
            store_.state_->materialize(slice.media_handle, cancelled);
        }
    } catch (const Cancelled&) {}
}

void VisionPreprocessor::release_slices(std::span<const model::MultimodalSliceRef> slices) {
    auto& state = *store_.state_;
    std::lock_guard lock(state.mutex);
    for (const auto& slice : slices) {
        auto it = state.entries.find(slice.media_handle);
        if (it != state.entries.end()) it->second->ready.reset();
    }
}

std::shared_ptr<void>
VisionPreprocessor::bind(std::span<const model::RemoteMediaDescriptor> items) {
    struct Guard {
        std::shared_ptr<VisionItemStore::State> state;
        std::vector<std::uint64_t> handles;

        ~Guard() {
            std::lock_guard lock(state->mutex);
            for (auto handle : handles) state->entries.erase(handle);
        }
    };

    auto guard   = std::make_shared<Guard>();
    guard->state = store_.state_;
    guard->handles.reserve(items.size());
    std::lock_guard lock(guard->state->mutex);
    for (const auto& item : items) {
        auto entry   = std::make_shared<VisionItemStore::State::Entry>();
        entry->build = [cache = cache_, snapshot = item.snapshot](const Cancel& cancelled) {
            return cache->prepare(snapshot, cancelled);
        };
        if (!guard->state->entries.emplace(item.media_handle, std::move(entry)).second) {
            throw std::invalid_argument("duplicate vision handle");
        }
        guard->handles.push_back(item.media_handle);
    }
    return guard;
}

std::shared_ptr<void> VisionPreprocessor::register_remote(const model::VisionRegistration& reg) {
    if (reg.mrope_handle || reg.slices.size() != reg.items.size()) {
        throw std::invalid_argument("expected one 1D vision span per image");
    }
    std::unordered_map<std::uint64_t, const model::RemoteMediaDescriptor*> unbound;
    for (const auto& item : reg.items) {
        if (!item.media_handle || item.video || !item.snapshot ||
            item.content_hash != item.snapshot->content_hash ||
            item.options_hash != cache_->options_hash ||
            !unbound.emplace(item.media_handle, &item).second) {
            throw std::invalid_argument("inconsistent remote image descriptor");
        }
    }
    std::uint32_t end = 0;
    for (const auto& slice : reg.slices) {
        const auto it = unbound.find(slice.media_handle);
        const auto h = slice.grid_h, w = slice.grid_w;
        if (it == unbound.end() || slice.temporal_index || slice.grid_t != 1 || !h || !w ||
            slice.token_position < end || slice.token_position > reg.seq_len ||
            slice.token_count > reg.seq_len - slice.token_position ||
            slice.token_count > static_cast<std::uint32_t>(cache_->config.max_image_tokens) ||
            (max_unit_tokens_ && slice.token_count > max_unit_tokens_) ||
            slice.token_count != num_image_tokens(h, w) ||
            slice.cache_key != image_key(*it->second, h, w)) {
            throw std::invalid_argument("inconsistent remote image slice");
        }
        end = slice.token_position + slice.token_count;
        unbound.erase(it);
    }
    return bind(reg.items);
}

model::MultimodalExpandResult
VisionPreprocessor::expand(const model::MultimodalExpandInput& input) {
    auto* prep = media::VisionPreparation::current();
    const auto limit =
        prep && prep->max_context ? prep->max_context : std::numeric_limits<std::uint32_t>::max();
    const auto [encoded, images] =
        tokenize(input, *tokenizer_, cache_->config.image_token_id, limit);
    model::MultimodalExpandResult result;
    std::vector<model::RemoteMediaDescriptor> items(input.media.size());
    const media::MediaAcquirePolicy defaults;
    const auto& policy       = prep ? prep->policy : defaults;
    std::size_t extra_tokens = 0;
    for (const auto& image : images) {
        auto& item         = items[image.media_index];
        const auto& source = input.media[image.media_index];
        item.snapshot      = cache_->acquire(source.uri, policy);
        item.content_hash  = item.snapshot->content_hash;
        item.options_hash  = cache_->options_hash;
        if (!input.count_only) {
            if (prep) prep->lease->charge(*item.snapshot);
            item.media_handle = store_.state_->next.fetch_add(1, std::memory_order_relaxed);
        }
        ImageGrid grid;
        try {
            grid = *cache_->grids.get(item.content_hash, [&] {
                return inspect_image_meta(item.snapshot->bytes, cache_->config);
            });
        } catch (const media::decode::Error& ex) {
            throw RequestError(ex.kind() == media::decode::ErrorKind::BudgetExceeded
                                   ? RequestErrorKind::MediaBudgetExceeded
                                   : RequestErrorKind::InvalidMedia,
                               ex.what());
        }
        // Counting needs only the geometry. Do not pin uncharged source bytes.
        if (input.count_only) item.snapshot.reset();
        const auto count = grid.token_count();
        if (max_unit_tokens_ && count > max_unit_tokens_) {
            throw RequestError(
                RequestErrorKind::MediaBudgetExceeded,
                "image span of " + std::to_string(count) +
                    " exceeds max_vision_unit_tokens=" + std::to_string(max_unit_tokens_));
        }
        const auto pos = static_cast<std::uint32_t>(image.token + extra_tokens);
        extra_tokens += count - 1;
        check_length(encoded.input_ids.size() + extra_tokens, limit);
        const auto key = image_key(item, grid.grid_h(), grid.grid_w());
        result.slices.push_back(
            {item.media_handle, key, 0, pos, count, 1, grid.grid_h(), grid.grid_w()});
        // Prefix keys chain from the block containing IMAGE_START.
        result.mm_tags.push_back({pos / block_tokens_, key});
    }

    auto& tokens = result.expanded_tokens;
    tokens.reserve(encoded.input_ids.size() + extra_tokens);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < images.size(); ++i) {
        tokens.insert(tokens.end(), encoded.input_ids.begin() + cursor,
                      encoded.input_ids.begin() + images[i].token);
        tokens.insert(tokens.end(), result.slices[i].token_count, cache_->config.image_token_id);
        cursor = images[i].token + 1;
    }
    tokens.insert(tokens.end(), encoded.input_ids.begin() + cursor, encoded.input_ids.end());

    for (const auto& boundary : encoded.boundaries) {
        auto frontier   = boundary.exact_frontier.value_or(boundary.stable_frontier);
        const auto next = std::ranges::lower_bound(images, frontier, {}, &ImagePosition::token);
        if (next != images.begin()) {
            const auto i     = static_cast<std::size_t>(next - images.begin() - 1);
            const auto& span = result.slices[i];
            frontier = span.token_position + span.token_count + (frontier - images[i].token - 1);
        }
        result.semantic_token_boundaries.push_back(static_cast<std::uint32_t>(frontier));
    }

    if (input.count_only || items.empty()) return result;
    result.host_guard = bind(items);
    if (prep) result.host_guard = prep->bind(std::move(result.host_guard));
    if (input.export_media) {
        auto reg            = std::make_shared<model::VisionRegistration>();
        reg->seq_len        = static_cast<std::uint32_t>(tokens.size());
        reg->slices         = result.slices;
        reg->items          = std::move(items);
        result.registration = std::move(reg);
    }
    return result;
}

} // namespace ninfer::models::deepseek_v41::vision
