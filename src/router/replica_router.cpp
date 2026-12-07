#include "ninfer/router/replica_router.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <utility>

namespace ninfer::router {
namespace {

struct Hash128Hasher {
    std::size_t operator()(const Hash128& h) const noexcept {
        return static_cast<std::size_t>(h.lo ^ (h.hi * 0x9E3779B97F4A7C15ULL));
    }
};

constexpr std::size_t shard_of(Hash128 key) noexcept {
    return static_cast<std::size_t>(key.lo & (kPrefixIndexShards - 1U));
}

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

template <typename T>
void saturating_sub_atomic(std::atomic<T>& target, T delta) noexcept {
    T cur = target.load(std::memory_order_relaxed);
    while (cur > 0) {
        const T next = cur >= delta ? static_cast<T>(cur - delta) : T{0};
        if (target.compare_exchange_weak(cur, next, std::memory_order_relaxed,
                                         std::memory_order_relaxed)) {
            return;
        }
    }
}

// Dynamic word-sliced bitmap entry: grows in multiples of 4 words (256 slots) under shard write lock.
// Readers access bits under shard shared_lock with zero reallocations.
struct DynamicBitmapEntry {
    std::uint32_t word_count = 4;
    std::atomic<std::uint64_t> last_touch{0};
    std::unique_ptr<std::atomic<std::uint64_t>[]> device_bits;
    std::unique_ptr<std::atomic<std::uint64_t>[]> host_bits;

    explicit DynamicBitmapEntry(std::uint32_t words = 4)
        : word_count(std::max(4U, words)),
          device_bits(std::make_unique<std::atomic<std::uint64_t>[]>(word_count)),
          host_bits(std::make_unique<std::atomic<std::uint64_t>[]>(word_count)) {
        for (std::uint32_t i = 0; i < word_count; ++i) {
            device_bits[i].store(0, std::memory_order_relaxed);
            host_bits[i].store(0, std::memory_order_relaxed);
        }
    }

    void grow_locked(std::uint32_t min_words) {
        if (min_words <= word_count) return;
        std::uint32_t new_words = word_count;
        while (new_words < min_words) new_words *= 2U;
        auto nd = std::make_unique<std::atomic<std::uint64_t>[]>(new_words);
        auto nh = std::make_unique<std::atomic<std::uint64_t>[]>(new_words);
        for (std::uint32_t i = 0; i < word_count; ++i) {
            nd[i].store(device_bits[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
            nh[i].store(host_bits[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
        }
        for (std::uint32_t i = word_count; i < new_words; ++i) {
            nd[i].store(0, std::memory_order_relaxed);
            nh[i].store(0, std::memory_order_relaxed);
        }
        device_bits = std::move(nd);
        host_bits   = std::move(nh);
        word_count  = new_words;
    }

    [[nodiscard]] bool all_zero() const noexcept {
        for (std::uint32_t i = 0; i < word_count; ++i) {
            if (device_bits[i].load(std::memory_order_relaxed) != 0) return false;
            if (host_bits[i].load(std::memory_order_relaxed) != 0) return false;
        }
        return true;
    }
};

// Per-slot cache-line-aligned atomic reservations (zero false sharing, zero snapshot clones!).
struct alignas(64) SlotReservation {
    std::atomic<std::uint32_t> prefill_active{0};
    std::atomic<std::uint64_t> prefill_tokens{0};
    std::atomic<std::size_t> decode_reserved_bytes{0};
    std::atomic<std::size_t> importing_bytes{0};
    std::atomic<std::uint32_t> export_leases{0};

    void reset() noexcept {
        prefill_active.store(0, std::memory_order_relaxed);
        prefill_tokens.store(0, std::memory_order_relaxed);
        decode_reserved_bytes.store(0, std::memory_order_relaxed);
        importing_bytes.store(0, std::memory_order_relaxed);
        export_leases.store(0, std::memory_order_relaxed);
    }
};

constexpr std::size_t kResChunkSlots = 64;
constexpr std::size_t kMaxResChunks  = 256; // Up to 16,384 slots lock-free!

struct ReservationChunk {
    std::array<SlotReservation, kResChunkSlots> slots{};
};

// Lock-free flat EWMA bandwidth table (rebuilt only when slot stride grows; existing pairs update
// in-place via atomic CAS on bit-cast double).
struct FlatBwTable {
    std::uint32_t stride = 0;
    std::unique_ptr<std::atomic<std::uint64_t>[]> cells;

    explicit FlatBwTable(std::uint32_t s)
        : stride(s),
          cells(s > 0 ? std::make_unique<std::atomic<std::uint64_t>[]>(
                            static_cast<std::size_t>(s) * s)
                      : nullptr) {
        const std::size_t total = static_cast<std::size_t>(s) * s;
        for (std::size_t i = 0; i < total; ++i) {
            cells[i].store(0, std::memory_order_relaxed);
        }
    }

    static std::uint64_t d2u(double v) noexcept {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        return bits;
    }
    static double u2d(std::uint64_t bits) noexcept {
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }

    [[nodiscard]] double load(std::uint32_t src, std::uint32_t dst) const noexcept {
        if (src >= stride || dst >= stride) return 0.0;
        const std::uint64_t bits =
            cells[static_cast<std::size_t>(src) * stride + dst].load(std::memory_order_relaxed);
        return bits == 0 ? 0.0 : u2d(bits);
    }

    void observe(std::uint32_t src, std::uint32_t dst, double sample, double alpha) const noexcept {
        if (src >= stride || dst >= stride) return;
        auto& cell         = cells[static_cast<std::size_t>(src) * stride + dst];
        std::uint64_t cur  = cell.load(std::memory_order_relaxed);
        for (;;) {
            const double prev = cur == 0 ? 0.0 : u2d(cur);
            const double next = prev <= 0.0 ? sample : (alpha * sample + (1.0 - alpha) * prev);
            const std::uint64_t nb = d2u(next);
            if (cell.compare_exchange_weak(cur, nb, std::memory_order_relaxed,
                                           std::memory_order_relaxed)) {
                return;
            }
        }
    }

    void clear_slot(std::uint32_t slot) const noexcept {
        if (slot >= stride) return;
        for (std::uint32_t i = 0; i < stride; ++i) {
            cells[static_cast<std::size_t>(slot) * stride + i].store(0, std::memory_order_relaxed);
            cells[static_cast<std::size_t>(i) * stride + slot].store(0, std::memory_order_relaxed);
        }
    }
};

} // namespace

// ---------- ShardedPrefixIndex (1,024 shards x dynamic 64-bit word atomic bitmaps) ----------

struct ShardedPrefixIndex::Impl {
    struct Shard {
        mutable std::shared_mutex mu;
        std::unordered_map<Hash128, std::unique_ptr<DynamicBitmapEntry>, Hash128Hasher> map;
        std::size_t evict_probe = 0;
    };

    std::size_t max_per_shard = 16384;
    std::array<Shard, kPrefixIndexShards> shards;
    std::atomic<std::size_t> total_entries{0};
    std::atomic<std::uint64_t> access_clock{1};

    explicit Impl(std::size_t cap) : max_per_shard(cap == 0 ? 1 : cap) {}

    std::uint64_t next_tick() noexcept {
        return access_clock.fetch_add(1, std::memory_order_relaxed);
    }
};

ShardedPrefixIndex::ShardedPrefixIndex(std::size_t max_entries_per_shard)
    : impl_(std::make_unique<Impl>(max_entries_per_shard)) {}

ShardedPrefixIndex::~ShardedPrefixIndex() = default;

void ShardedPrefixIndex::set_present(std::uint32_t slot_id, Hash128 key,
                                     context::StorageTier tier) {
    auto& shard                  = impl_->shards[shard_of(key)];
    const std::uint32_t word     = slot_id / 64U;
    const std::uint64_t mask     = std::uint64_t{1} << (slot_id % 64U);
    const std::uint64_t tick     = impl_->next_tick();

    // Fast path: shared lock + lock-free atomic fetch_or when key exists with sufficient words.
    {
        std::shared_lock slk(shard.mu);
        const auto it = shard.map.find(key);
        if (it != shard.map.end() && word < it->second->word_count) {
            auto& bits = tier == context::StorageTier::Device ? it->second->device_bits
                                                              : it->second->host_bits;
            bits[word].fetch_or(mask, std::memory_order_relaxed);
            it->second->last_touch.store(tick, std::memory_order_relaxed);
            return;
        }
    }

    // Slow path: insert brand-new key or grow bitmap words under unique shard lock.
    std::unique_lock ulk(shard.mu);
    auto it = shard.map.find(key);
    if (it == shard.map.end()) {
        if (shard.map.size() >= impl_->max_per_shard) {
            // Sampled approximate LRU eviction (examine up to 8 candidates, drop oldest last_touch).
            auto victim               = shard.map.end();
            std::uint64_t oldest_tick = std::numeric_limits<std::uint64_t>::max();
            const std::size_t nb      = shard.map.bucket_count();
            const std::size_t start_b = nb > 0 ? (shard.evict_probe++ % nb) : 0;
            std::size_t sampled       = 0;
            for (std::size_t off = 0; off < nb && sampled < 8; ++off) {
                const std::size_t b = (start_b + off) % nb;
                for (auto bit = shard.map.begin(b); bit != shard.map.end(b) && sampled < 8; ++bit) {
                    const std::uint64_t t = bit->second->last_touch.load(std::memory_order_relaxed);
                    if (t < oldest_tick) {
                        oldest_tick = t;
                        victim      = shard.map.find(bit->first);
                    }
                    ++sampled;
                }
            }
            if (victim != shard.map.end()) {
                shard.map.erase(victim);
                impl_->total_entries.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        std::uint32_t init_words = 4;
        while (init_words <= word) init_words *= 2U;
        auto [inserted_it, ok] =
            shard.map.emplace(key, std::make_unique<DynamicBitmapEntry>(init_words));
        if (ok) impl_->total_entries.fetch_add(1, std::memory_order_relaxed);
        it = inserted_it;
    } else if (word >= it->second->word_count) {
        it->second->grow_locked(word + 1U);
    }

    auto& bits =
        tier == context::StorageTier::Device ? it->second->device_bits : it->second->host_bits;
    bits[word].fetch_or(mask, std::memory_order_relaxed);
    it->second->last_touch.store(tick, std::memory_order_relaxed);
}

void ShardedPrefixIndex::clear_present(std::uint32_t slot_id, Hash128 key,
                                       context::StorageTier tier) {
    auto& shard              = impl_->shards[shard_of(key)];
    const std::uint32_t word = slot_id / 64U;
    const std::uint64_t mask = ~(std::uint64_t{1} << (slot_id % 64U));

    bool maybe_empty = false;
    {
        std::shared_lock slk(shard.mu);
        const auto it = shard.map.find(key);
        if (it == shard.map.end() || word >= it->second->word_count) return;
        auto& bits =
            tier == context::StorageTier::Device ? it->second->device_bits : it->second->host_bits;
        bits[word].fetch_and(mask, std::memory_order_relaxed);
        maybe_empty = it->second->all_zero();
    }

    if (maybe_empty) {
        std::unique_lock ulk(shard.mu);
        const auto it = shard.map.find(key);
        if (it != shard.map.end() && it->second->all_zero()) {
            shard.map.erase(it);
            impl_->total_entries.fetch_sub(1, std::memory_order_relaxed);
        }
    }
}

void ShardedPrefixIndex::apply_delta(std::uint32_t slot_id, const context::PrefixDelta& delta) {
    if (delta.op == context::PrefixDeltaOp::Added) {
        set_present(slot_id, delta.key, delta.tier);
    } else {
        clear_present(slot_id, delta.key, delta.tier);
    }
}

void ShardedPrefixIndex::clear_slot_range(std::uint32_t slot_id, std::size_t begin_shard,
                                          std::size_t end_shard) {
    const std::uint32_t word = slot_id / 64U;
    const std::uint64_t mask = ~(std::uint64_t{1} << (slot_id % 64U));
    const std::size_t hi     = std::min(end_shard, kPrefixIndexShards);
    for (std::size_t s = begin_shard; s < hi; ++s) {
        auto& shard = impl_->shards[s];
        std::unique_lock ulk(shard.mu);
        for (auto it = shard.map.begin(); it != shard.map.end();) {
            if (word < it->second->word_count) {
                it->second->device_bits[word].fetch_and(mask, std::memory_order_relaxed);
                it->second->host_bits[word].fetch_and(mask, std::memory_order_relaxed);
                if (it->second->all_zero()) {
                    it = shard.map.erase(it);
                    impl_->total_entries.fetch_sub(1, std::memory_order_relaxed);
                    continue;
                }
            }
            ++it;
        }
    }
}

void ShardedPrefixIndex::clear_slot(std::uint32_t slot_id) {
    clear_slot_range(slot_id, 0, kPrefixIndexShards);
}

void ShardedPrefixIndex::score_keys(std::span<const Hash128> keys,
                                    std::span<std::uint32_t> device_hits,
                                    std::span<std::uint32_t> host_hits) const {
    const std::size_t limit = std::min(device_hits.size(), host_hits.size());
    if (keys.empty() || limit == 0) return;

    const std::size_t max_words = (limit + 63U) / 64U;
    std::vector<std::uint64_t> d_words(max_words, 0);
    std::vector<std::uint64_t> h_words(max_words, 0);

    for (const Hash128& key : keys) {
        const auto& shard      = impl_->shards[shard_of(key)];
        std::size_t read_words = 0;
        {
            std::shared_lock slk(shard.mu);
            const auto it = shard.map.find(key);
            if (it == shard.map.end()) continue;
            it->second->last_touch.store(impl_->next_tick(), std::memory_order_relaxed);
            read_words = std::min<std::size_t>(max_words, it->second->word_count);
            for (std::size_t w = 0; w < read_words; ++w) {
                d_words[w] = it->second->device_bits[w].load(std::memory_order_relaxed);
                h_words[w] = it->second->host_bits[w].load(std::memory_order_relaxed);
            }
        }
        for (std::size_t w = 0; w < read_words; ++w) {
            std::uint64_t dw = d_words[w];
            while (dw != 0) {
                const unsigned bit    = static_cast<unsigned>(__builtin_ctzll(dw));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++device_hits[sid];
                dw &= (dw - 1U);
            }
            std::uint64_t hw = h_words[w] & ~d_words[w];
            while (hw != 0) {
                const unsigned bit    = static_cast<unsigned>(__builtin_ctzll(hw));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++host_hits[sid];
                hw &= (hw - 1U);
            }
        }
    }
}

void ShardedPrefixIndex::score_prefix_keys(std::span<const Hash128> keys,
                                           std::span<std::uint32_t> device_hits,
                                           std::span<std::uint32_t> host_hits) const {
    const std::size_t limit = std::min(device_hits.size(), host_hits.size());
    if (keys.empty() || limit == 0) return;

    const std::size_t max_words = (limit + 63U) / 64U;
    std::vector<std::uint64_t> active(max_words, ~std::uint64_t{0});
    if ((limit % 64U) != 0) {
        active.back() = (std::uint64_t{1} << (limit % 64U)) - 1U;
    }
    std::vector<std::uint64_t> d_words(max_words, 0);
    std::vector<std::uint64_t> h_words(max_words, 0);

    for (const Hash128& key : keys) {
        const auto& shard      = impl_->shards[shard_of(key)];
        std::size_t read_words = 0;
        {
            std::shared_lock slk(shard.mu);
            const auto it = shard.map.find(key);
            if (it == shard.map.end()) break; // Nobody has block k -> contiguous prefix ends!
            it->second->last_touch.store(impl_->next_tick(), std::memory_order_relaxed);
            read_words = std::min<std::size_t>(max_words, it->second->word_count);
            for (std::size_t w = 0; w < read_words; ++w) {
                d_words[w] = it->second->device_bits[w].load(std::memory_order_relaxed);
                h_words[w] = it->second->host_bits[w].load(std::memory_order_relaxed);
            }
        }

        bool any_active = false;
        for (std::size_t w = 0; w < max_words; ++w) {
            if (w >= read_words) {
                active[w] = 0;
                continue;
            }
            const std::uint64_t dw  = d_words[w] & active[w];
            const std::uint64_t hw  = (h_words[w] & ~d_words[w]) & active[w];
            active[w]               = dw | hw;
            if (active[w] != 0) any_active = true;

            std::uint64_t td = dw;
            while (td != 0) {
                const unsigned bit    = static_cast<unsigned>(__builtin_ctzll(td));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++device_hits[sid];
                td &= (td - 1U);
            }
            std::uint64_t th = hw;
            while (th != 0) {
                const unsigned bit    = static_cast<unsigned>(__builtin_ctzll(th));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++host_hits[sid];
                th &= (th - 1U);
            }
        }
        if (!any_active) break; // Early exit once every slot misses!
    }
}

std::size_t ShardedPrefixIndex::total_entries() const noexcept {
    return impl_->total_entries.load(std::memory_order_relaxed);
}

// ---------- StaticDiscoveryProvider ----------

struct StaticDiscoveryProvider::Impl {
    mutable std::mutex mu;
    std::vector<DiscoveredEndpoint> endpoints;
    ChangeCallback on_change;
};

StaticDiscoveryProvider::StaticDiscoveryProvider(std::vector<DiscoveredEndpoint> initial)
    : impl_(std::make_unique<Impl>()) {
    impl_->endpoints = std::move(initial);
}

StaticDiscoveryProvider::~StaticDiscoveryProvider() = default;

void StaticDiscoveryProvider::upsert(DiscoveredEndpoint ep) {
    ChangeCallback cb;
    std::vector<DiscoveredEndpoint> snap;
    {
        std::lock_guard lk(impl_->mu);
        bool found = false;
        for (auto& existing : impl_->endpoints) {
            if (existing.instance_id == ep.instance_id) {
                existing = ep;
                found    = true;
                break;
            }
        }
        if (!found) impl_->endpoints.push_back(std::move(ep));
        cb   = impl_->on_change;
        snap = impl_->endpoints;
    }
    if (cb) cb(std::move(snap));
}

bool StaticDiscoveryProvider::remove(std::string_view instance_id) {
    ChangeCallback cb;
    std::vector<DiscoveredEndpoint> snap;
    bool removed = false;
    {
        std::lock_guard lk(impl_->mu);
        const auto n = std::erase_if(impl_->endpoints, [&](const DiscoveredEndpoint& ep) {
            return ep.instance_id == instance_id;
        });
        removed = n > 0;
        if (removed) {
            cb   = impl_->on_change;
            snap = impl_->endpoints;
        }
    }
    if (removed && cb) cb(std::move(snap));
    return removed;
}

std::vector<DiscoveredEndpoint> StaticDiscoveryProvider::list_endpoints() const {
    std::lock_guard lk(impl_->mu);
    return impl_->endpoints;
}

void StaticDiscoveryProvider::set_on_change(ChangeCallback cb) {
    std::lock_guard lk(impl_->mu);
    impl_->on_change = std::move(cb);
}

// ---------- ReplicaRouter ----------

struct ReplicaRouter::Impl {
    enum class SlotState : std::uint8_t {
        Free,
        Active,
        Clearing,
    };

    struct WarmEntry {
        std::uint32_t refcount     = 0;
        std::uint64_t last_touch_ns = 0;
    };

    ReplicaRouterConfig config;
    ShardedPrefixIndex prefix_index;

    mutable std::mutex write_mu;
    std::uint64_t revision = 0;
    std::vector<SlotState> slot_states;
    std::unordered_map<std::string, std::uint32_t> id_to_slot;
    std::unordered_map<std::uint32_t, ReplicaSnapshotEntry> entries;

    // Lock-free chunked per-slot atomic reservation array (zero mutex, zero snapshot clones!).
    std::array<std::atomic<ReservationChunk*>, kMaxResChunks> res_chunks{};
    std::vector<std::unique_ptr<ReservationChunk>> res_chunk_owners;

    // Lock-free atomic RCU pointer to ClusterSnapshot (only rewritten on membership/telemetry change).
    std::atomic<std::shared_ptr<const ClusterSnapshot>> current_snap;

    // Lock-free flat EWMA bandwidth matrix (rebuilt only when stride grows).
    std::mutex bw_grow_mu;
    std::atomic<std::shared_ptr<const FlatBwTable>> bw_table;

    // Warming dedup with TTL: prefix_key -> (slot_id -> WarmEntry).
    mutable std::mutex warm_mu;
    std::unordered_map<Hash128, std::map<std::uint32_t, WarmEntry>, Hash128Hasher> warming;

    // Background batched slot-clear reaper (keeps remove_instance() non-blocking!).
    std::mutex reaper_mu;
    std::condition_variable reaper_cv;
    std::deque<std::uint32_t> pending_clear_slots;
    bool reaper_stop = false;
    std::thread reaper_thread;

    explicit Impl(ReplicaRouterConfig cfg)
        : config(cfg),
          prefix_index(cfg.max_prefix_entries_per_shard),
          slot_states(std::max<std::uint32_t>(64U, cfg.max_slots), SlotState::Free),
          current_snap(std::make_shared<const ClusterSnapshot>()),
          bw_table(std::make_shared<const FlatBwTable>(64U)) {
        for (auto& p : res_chunks) p.store(nullptr, std::memory_order_relaxed);
        ensure_res_slot_locked(0);
        reaper_thread = std::thread([this]() { reaper_loop(); });
    }

    ~Impl() {
        {
            std::lock_guard lk(reaper_mu);
            reaper_stop = true;
        }
        reaper_cv.notify_all();
        if (reaper_thread.joinable()) reaper_thread.join();
    }

    void reaper_loop() {
        constexpr std::size_t kBatchShards = 64;
        for (;;) {
            std::uint32_t slot = 0;
            {
                std::unique_lock lk(reaper_mu);
                reaper_cv.wait(lk, [&]() { return reaper_stop || !pending_clear_slots.empty(); });
                if (reaper_stop) return;
                slot = pending_clear_slots.front();
                pending_clear_slots.pop_front();
            }
            for (std::size_t b = 0; b < kPrefixIndexShards; b += kBatchShards) {
                {
                    std::lock_guard lk(reaper_mu);
                    if (reaper_stop) return;
                }
                prefix_index.clear_slot_range(slot, b, b + kBatchShards);
            }
            {
                std::lock_guard lk(write_mu);
                if (slot < slot_states.size() && slot_states[slot] == SlotState::Clearing) {
                    slot_states[slot] = SlotState::Free;
                }
            }
        }
    }

    void ensure_res_slot_locked(std::uint32_t slot) {
        const std::size_t chunk_idx = slot / kResChunkSlots;
        if (chunk_idx >= kMaxResChunks) {
            throw std::runtime_error("ReplicaRouter hard reservation chunk ceiling exceeded");
        }
        if (res_chunks[chunk_idx].load(std::memory_order_relaxed) == nullptr) {
            auto chunk = std::make_unique<ReservationChunk>();
            res_chunks[chunk_idx].store(chunk.get(), std::memory_order_release);
            res_chunk_owners.push_back(std::move(chunk));
        }
    }

    [[nodiscard]] SlotReservation* slot_res(std::uint32_t slot) const noexcept {
        const std::size_t chunk_idx = slot / kResChunkSlots;
        if (chunk_idx >= kMaxResChunks) return nullptr;
        ReservationChunk* c = res_chunks[chunk_idx].load(std::memory_order_acquire);
        if (!c) return nullptr;
        return &c->slots[slot % kResChunkSlots];
    }

    void ensure_bw_capacity(std::uint32_t slot) {
        auto tbl = bw_table.load(std::memory_order_acquire);
        if (tbl && slot < tbl->stride) return;
        std::lock_guard lk(bw_grow_mu);
        tbl = bw_table.load(std::memory_order_acquire);
        if (tbl && slot < tbl->stride) return;
        std::uint32_t new_stride = tbl ? std::max(64U, tbl->stride) : 64U;
        while (new_stride <= slot) new_stride *= 2U;
        auto nt = std::make_shared<FlatBwTable>(new_stride);
        if (tbl) {
            for (std::uint32_t r = 0; r < tbl->stride; ++r) {
                for (std::uint32_t c = 0; c < tbl->stride; ++c) {
                    const std::uint64_t v =
                        tbl->cells[static_cast<std::size_t>(r) * tbl->stride + c].load(
                            std::memory_order_relaxed);
                    nt->cells[static_cast<std::size_t>(r) * new_stride + c].store(
                        v, std::memory_order_relaxed);
                }
            }
        }
        bw_table.store(std::move(nt), std::memory_order_release);
    }

    void publish_locked() {
        auto snap      = std::make_shared<ClusterSnapshot>();
        snap->revision = ++revision;
        snap->replicas.reserve(entries.size());
        std::uint32_t mx = 0;
        for (const auto& [slot, e] : entries) {
            mx = std::max(mx, slot + 1U);
            snap->replicas.push_back(e);
        }
        snap->max_slot = mx;
        std::ranges::sort(snap->replicas,
                          [](const ReplicaSnapshotEntry& a, const ReplicaSnapshotEntry& b) {
                              return a.slot_id < b.slot_id;
                          });
        current_snap.store(std::move(snap), std::memory_order_release);
    }

    std::shared_ptr<const ClusterSnapshot> load_snapshot() const noexcept {
        return current_snap.load(std::memory_order_acquire);
    }

    double estimate_bw_bpms(const FlatBwTable* bw, const ReplicaSnapshotEntry& src,
                            const ReplicaSnapshotEntry& dst) const noexcept {
        if (bw) {
            const double learned = bw->load(src.slot_id, dst.slot_id);
            if (learned > 1.0) return learned;
        }
        const bool same_clique =
            (src.endpoint.locality.node_id == dst.endpoint.locality.node_id) &&
            (src.endpoint.locality.clique_id == dst.endpoint.locality.clique_id);
        return same_clique ? config.default_intra_clique_bw_bpms
                           : config.default_inter_node_bw_bpms;
    }

    bool is_warming_on(Hash128 key, std::uint32_t slot_id, std::uint64_t now_ns) const {
        std::lock_guard lk(warm_mu);
        const auto it = warming.find(key);
        if (it == warming.end()) return false;
        const auto sit = it->second.find(slot_id);
        if (sit == it->second.end() || sit->second.refcount == 0) return false;
        const std::uint64_t ttl_ns = config.warming_ttl_ms * 1'000'000ULL;
        if (ttl_ns > 0 && now_ns > sit->second.last_touch_ns &&
            (now_ns - sit->second.last_touch_ns) > ttl_ns) {
            return false;
        }
        return true;
    }
};

ReplicaRouter::ReplicaRouter(ReplicaRouterConfig config) : impl_(std::make_unique<Impl>(config)) {}

ReplicaRouter::~ReplicaRouter() = default;

std::uint32_t ReplicaRouter::register_instance(DiscoveredEndpoint ep, ReplicaTelemetry initial) {
    if (ep.instance_id.empty()) {
        throw std::invalid_argument("ReplicaRouter::register_instance empty instance_id");
    }
    std::uint32_t assigned_slot = 0;
    {
        std::lock_guard lk(impl_->write_mu);
        if (const auto it = impl_->id_to_slot.find(ep.instance_id); it != impl_->id_to_slot.end()) {
            const std::uint32_t slot       = it->second;
            impl_->entries[slot].endpoint  = std::move(ep);
            impl_->entries[slot].telemetry = initial;
            impl_->publish_locked();
            return slot;
        }

        std::optional<std::uint32_t> free_slot;
        for (std::uint32_t i = 0; i < impl_->slot_states.size(); ++i) {
            if (impl_->slot_states[i] == Impl::SlotState::Free) {
                free_slot = i;
                break;
            }
        }
        if (!free_slot.has_value()) {
            const std::uint32_t cap = std::max<std::uint32_t>(
                impl_->config.max_slots, static_cast<std::uint32_t>(impl_->slot_states.size()));
            if (impl_->slot_states.size() >= kResChunkSlots * kMaxResChunks) {
                throw std::runtime_error("ReplicaRouter maximum cluster slot capacity exceeded");
            }
            const std::uint32_t next = static_cast<std::uint32_t>(impl_->slot_states.size());
            const std::size_t new_sz =
                std::min<std::size_t>(std::max<std::size_t>(cap, next + 64U),
                                      kResChunkSlots * kMaxResChunks);
            impl_->slot_states.resize(new_sz, Impl::SlotState::Free);
            free_slot = next;
        }

        assigned_slot                    = *free_slot;
        impl_->slot_states[assigned_slot] = Impl::SlotState::Active;
        impl_->ensure_res_slot_locked(assigned_slot);
        if (auto* sr = impl_->slot_res(assigned_slot)) sr->reset();
        impl_->id_to_slot[ep.instance_id] = assigned_slot;

        ReplicaSnapshotEntry entry;
        entry.slot_id   = assigned_slot;
        entry.endpoint  = std::move(ep);
        entry.telemetry = initial;
        impl_->entries.emplace(assigned_slot, std::move(entry));
        impl_->publish_locked();
    }
    impl_->ensure_bw_capacity(assigned_slot);
    return assigned_slot;
}

void ReplicaRouter::update_telemetry(std::string_view instance_id,
                                     const ReplicaTelemetry& telemetry) {
    std::lock_guard lk(impl_->write_mu);
    const auto it = impl_->id_to_slot.find(std::string(instance_id));
    if (it == impl_->id_to_slot.end()) return;
    impl_->entries.at(it->second).telemetry = telemetry;
    impl_->publish_locked();
}

void ReplicaRouter::apply_prefix_deltas(std::string_view instance_id,
                                        std::span<const context::PrefixDelta> deltas) {
    const auto slot = slot_of(instance_id);
    if (!slot.has_value()) return;
    for (const auto& d : deltas) impl_->prefix_index.apply_delta(*slot, d);
}

void ReplicaRouter::mark_media_present(std::string_view instance_id,
                                       std::span<const Hash128> media_hashes) {
    const auto slot = slot_of(instance_id);
    if (!slot.has_value()) return;
    for (const auto& mh : media_hashes) {
        impl_->prefix_index.set_present(*slot, mh, context::StorageTier::Device);
    }
}

bool ReplicaRouter::set_draining(std::string_view instance_id, bool draining) {
    std::lock_guard lk(impl_->write_mu);
    const auto it = impl_->id_to_slot.find(std::string(instance_id));
    if (it == impl_->id_to_slot.end()) return false;
    impl_->entries.at(it->second).telemetry.draining = draining;
    impl_->publish_locked();
    return true;
}

bool ReplicaRouter::remove_instance(std::string_view instance_id) {
    std::uint32_t removed_slot = 0;
    {
        std::lock_guard lk(impl_->write_mu);
        const auto it = impl_->id_to_slot.find(std::string(instance_id));
        if (it == impl_->id_to_slot.end()) return false;
        removed_slot = it->second;
        impl_->id_to_slot.erase(it);
        impl_->entries.erase(removed_slot);
        // Mark Clearing until background reaper finishes sweeping shards so slot ID is never reused
        // with stale prefix bits!
        impl_->slot_states[removed_slot] = Impl::SlotState::Clearing;
        if (auto* sr = impl_->slot_res(removed_slot)) sr->reset();
        impl_->publish_locked();
    }

    // Clean stale warming entries for removed_slot.
    {
        std::lock_guard lk(impl_->warm_mu);
        for (auto it = impl_->warming.begin(); it != impl_->warming.end();) {
            it->second.erase(removed_slot);
            if (it->second.empty()) {
                it = impl_->warming.erase(it);
            } else {
                ++it;
            }
        }
    }

    // Clean stale EWMA bandwidth cells for removed_slot.
    if (auto bw = impl_->bw_table.load(std::memory_order_acquire)) {
        bw->clear_slot(removed_slot);
    }

    // Enqueue async batched shard sweep (returns immediately!).
    {
        std::lock_guard lk(impl_->reaper_mu);
        impl_->pending_clear_slots.push_back(removed_slot);
    }
    impl_->reaper_cv.notify_one();
    return true;
}

void ReplicaRouter::reserve_prefill(std::uint32_t slot_id, std::uint32_t tokens,
                                    std::optional<Hash128> warming_key) {
    if (auto* sr = impl_->slot_res(slot_id)) {
        sr->prefill_active.fetch_add(1U, std::memory_order_relaxed);
        sr->prefill_tokens.fetch_add(tokens, std::memory_order_relaxed);
    }
    if (warming_key.has_value()) {
        const std::uint64_t now_ns = steady_now_ns();
        std::lock_guard lk(impl_->warm_mu);
        auto& entry         = impl_->warming[*warming_key][slot_id];
        entry.refcount     += 1;
        entry.last_touch_ns = now_ns;
    }
}

void ReplicaRouter::release_prefill(std::uint32_t slot_id, std::uint32_t tokens,
                                    std::optional<Hash128> warming_key) {
    if (auto* sr = impl_->slot_res(slot_id)) {
        saturating_sub_atomic(sr->prefill_active, 1U);
        saturating_sub_atomic(sr->prefill_tokens, static_cast<std::uint64_t>(tokens));
    }
    if (warming_key.has_value()) {
        std::lock_guard lk(impl_->warm_mu);
        if (auto wit = impl_->warming.find(*warming_key); wit != impl_->warming.end()) {
            if (auto sit = wit->second.find(slot_id); sit != wit->second.end()) {
                if (sit->second.refcount <= 1) {
                    wit->second.erase(sit);
                } else {
                    --sit->second.refcount;
                }
            }
            if (wit->second.empty()) impl_->warming.erase(wit);
        }
    }
}

void ReplicaRouter::reserve_decode(std::uint32_t slot_id, std::size_t kv_bytes,
                                   std::size_t importing_bytes) {
    if (auto* sr = impl_->slot_res(slot_id)) {
        sr->decode_reserved_bytes.fetch_add(kv_bytes, std::memory_order_relaxed);
        sr->importing_bytes.fetch_add(importing_bytes, std::memory_order_relaxed);
    }
}

void ReplicaRouter::finish_decode_import(std::uint32_t slot_id, std::size_t importing_bytes) {
    if (auto* sr = impl_->slot_res(slot_id)) {
        saturating_sub_atomic(sr->importing_bytes, importing_bytes);
    }
}

void ReplicaRouter::release_decode(std::uint32_t slot_id, std::size_t kv_bytes) {
    if (auto* sr = impl_->slot_res(slot_id)) {
        saturating_sub_atomic(sr->decode_reserved_bytes, kv_bytes);
    }
}

void ReplicaRouter::reserve_export_lease(std::uint32_t prefill_slot) {
    if (auto* sr = impl_->slot_res(prefill_slot)) {
        sr->export_leases.fetch_add(1U, std::memory_order_relaxed);
    }
}

void ReplicaRouter::release_export_lease(std::uint32_t prefill_slot) {
    if (auto* sr = impl_->slot_res(prefill_slot)) {
        saturating_sub_atomic(sr->export_leases, 1U);
    }
}

void ReplicaRouter::observe_transfer(std::uint32_t src_slot, std::uint32_t dst_slot,
                                     std::size_t bytes, double elapsed_ms) {
    if (bytes == 0 || elapsed_ms <= 0.0) return;
    impl_->ensure_bw_capacity(std::max(src_slot, dst_slot));
    const double sample = static_cast<double>(bytes) / elapsed_ms;
    if (auto bw = impl_->bw_table.load(std::memory_order_acquire)) {
        bw->observe(src_slot, dst_slot, sample, impl_->config.ewma_bw_alpha);
    }
}

RouteDecision ReplicaRouter::route(const RouteRequest& req) const {
    const auto snap = impl_->load_snapshot();
    if (!snap || snap->replicas.empty()) {
        return RouteDecision{RouteMode::Rejected,      0, 0, {}, {}, 0, 0, 0.0,
                             "no registered instances"};
    }

    const std::size_t slot_limit = snap->max_slot;
    if (slot_limit == 0) {
        return RouteDecision{RouteMode::Rejected,      0, 0, {}, {}, 0, 0, 0.0,
                             "no active slots"};
    }

    // Score strict contiguous prefix hits and unordered media hash hits from 1,024-shard bitmap.
    std::vector<std::uint32_t> dev_hits(slot_limit, 0);
    std::vector<std::uint32_t> host_hits(slot_limit, 0);
    std::vector<std::uint32_t> mm_hits(slot_limit, 0);
    std::vector<std::uint32_t> mm_host_dummy(slot_limit, 0);

    if (!req.prefix_keys.empty()) {
        impl_->prefix_index.score_prefix_keys(req.prefix_keys, dev_hits, host_hits);
    }
    if (!req.media_hashes.empty()) {
        impl_->prefix_index.score_keys(req.media_hashes, mm_hits, mm_host_dummy);
    }

    const auto load_res = [&](std::uint32_t slot) noexcept {
        struct ResSnap {
            std::uint32_t prefill_active      = 0;
            std::uint64_t prefill_tokens      = 0;
            std::size_t decode_reserved_bytes = 0;
            std::size_t importing_bytes       = 0;
            std::uint32_t export_leases       = 0;
        } out{};
        if (const auto* sr = impl_->slot_res(slot)) {
            out.prefill_active        = sr->prefill_active.load(std::memory_order_relaxed);
            out.prefill_tokens        = sr->prefill_tokens.load(std::memory_order_relaxed);
            out.decode_reserved_bytes = sr->decode_reserved_bytes.load(std::memory_order_relaxed);
            out.importing_bytes       = sr->importing_bytes.load(std::memory_order_relaxed);
            out.export_leases         = sr->export_leases.load(std::memory_order_relaxed);
        }
        return out;
    };

    // Per-coupled-domain minimum active load for EP skew penalty.
    std::unordered_map<std::uint32_t, std::uint32_t> domain_min_active;
    for (const auto& r : snap->replicas) {
        if (r.endpoint.coupled_ep_domain_id == 0 || !r.telemetry.healthy || r.telemetry.draining) {
            continue;
        }
        const auto rs            = load_res(r.slot_id);
        const std::uint32_t load = r.telemetry.active_requests + rs.prefill_active;
        auto [it, inserted]      = domain_min_active.emplace(r.endpoint.coupled_ep_domain_id, load);
        if (!inserted) it->second = std::min(it->second, load);
    }

    const auto matches_basics = [&](const ReplicaSnapshotEntry& r) -> bool {
        if (!r.telemetry.healthy || r.telemetry.draining) return false;
        if (!req.model_id.empty() && !r.endpoint.model_id.empty() &&
            r.endpoint.model_id != req.model_id) {
            return false;
        }
        if (req.required_kv_abi.has_value() && r.endpoint.kv_abi_fingerprint != Hash128{} &&
            r.endpoint.kv_abi_fingerprint != *req.required_kv_abi) {
            return false;
        }
        if (!req.required_length_pool.empty() && !r.endpoint.length_pool_tag.empty() &&
            r.endpoint.length_pool_tag != req.required_length_pool) {
            return false;
        }
        return true;
    };

    const double budget_scale = std::clamp(impl_->config.optimistic_budget_scale, 0.05, 1.0);

    // Single-instance feasible tiered KV gate (includes device_evictable_bytes; never sums replicas).
    const auto decode_kv_feasible = [&](const ReplicaSnapshotEntry& d) -> bool {
        if (d.telemetry.importing_count >= d.telemetry.max_concurrent_imports) return false;
        const auto rs = load_res(d.slot_id);
        const std::size_t raw_usable =
            d.telemetry.device_avail_bytes + d.telemetry.device_evictable_bytes +
            (d.telemetry.supports_sparse_demand ? d.telemetry.host_avail_bytes : 0);
        const std::size_t scaled =
            static_cast<std::size_t>(static_cast<double>(raw_usable) * budget_scale);
        const std::size_t avail =
            scaled > rs.decode_reserved_bytes ? (scaled - rs.decode_reserved_bytes) : 0;
        return avail >= req.estimated_kv_bytes;
    };

    const std::uint32_t total_blocks =
        req.block_tokens > 0 ? (req.prompt_tokens + req.block_tokens - 1U) / req.block_tokens : 0;

    // Prefill concurrency, export-lease, and Prefill KV capacity feasibility gate.
    const auto prefill_feasible = [&](const ReplicaSnapshotEntry& p,
                                      std::uint32_t p_cached_blocks) -> bool {
        const auto rs = load_res(p.slot_id);
        if (p.telemetry.active_requests + rs.prefill_active >=
            p.telemetry.max_prefill_concurrency) {
            return false;
        }
        if (p.telemetry.active_export_leases + rs.export_leases >= p.telemetry.max_export_leases) {
            return false;
        }
        if (req.estimated_kv_bytes > 0) {
            const std::size_t raw_usable =
                p.telemetry.device_avail_bytes + p.telemetry.device_evictable_bytes +
                (p.telemetry.supports_sparse_demand ? p.telemetry.host_avail_bytes : 0);
            const std::size_t scaled =
                static_cast<std::size_t>(static_cast<double>(raw_usable) * budget_scale);
            std::size_t need_kv = req.estimated_kv_bytes;
            if (req.bytes_per_kv_block > 0 && total_blocks > 0) {
                const std::uint32_t uncached_b =
                    total_blocks > p_cached_blocks ? (total_blocks - p_cached_blocks) : 0;
                need_kv = static_cast<std::size_t>(uncached_b) * req.bytes_per_kv_block;
            }
            if (scaled < need_kv) return false;
        }
        return true;
    };

    const auto ep_skew_penalty = [&](const ReplicaSnapshotEntry& r) -> double {
        if (r.endpoint.coupled_ep_domain_id == 0) return 0.0;
        const auto it = domain_min_active.find(r.endpoint.coupled_ep_domain_id);
        if (it == domain_min_active.end()) return 0.0;
        const auto rs            = load_res(r.slot_id);
        const std::uint32_t load = r.telemetry.active_requests + rs.prefill_active;
        return load > it->second
                   ? static_cast<double>(load - it->second) * impl_->config.ep_skew_penalty_ms
                   : 0.0;
    };

    struct Candidate {
        RouteDecision decision;
        double cost_ms = 0.0;
    };
    std::vector<Candidate> candidates;
    const std::optional<Hash128> last_key =
        req.prefix_keys.empty() ? std::nullopt : std::optional<Hash128>(req.prefix_keys.back());
    const std::uint64_t now_ns = last_key.has_value() ? steady_now_ns() : 0;

    // 1. Evaluate DirectUnified candidates (adaptive bypass when ITL SLO is healthy).
    for (const auto& u : snap->replicas) {
        if (u.endpoint.role != ServingRole::Unified) continue;
        if (!matches_basics(u)) continue;
        const std::uint32_t u_dev    = dev_hits[u.slot_id];
        const std::uint32_t u_host   = host_hits[u.slot_id];
        const std::uint32_t u_cached = u_dev + u_host;
        if (!decode_kv_feasible(u)) continue;
        if (!prefill_feasible(u, u_cached)) continue;
        if (u.telemetry.decode_step_ms > impl_->config.decode_itl_slo_ms) continue;

        const auto rs = load_res(u.slot_id);
        const std::uint32_t cached_toks =
            std::min(req.prompt_tokens, u_cached * req.block_tokens);
        const std::uint32_t uncached = req.prompt_tokens - cached_toks;
        double cost =
            static_cast<double>(uncached) * impl_->config.prefill_ms_per_token +
            static_cast<double>(u.telemetry.queued_prefill_tokens + rs.prefill_tokens) *
                impl_->config.prefill_ms_per_token +
            static_cast<double>(u_host) * impl_->config.host_promote_ms_per_block +
            static_cast<double>(u.telemetry.active_requests) *
                impl_->config.decode_active_load_weight_ms +
            ep_skew_penalty(u) - impl_->config.unified_bypass_bonus_ms;
        if (mm_hits[u.slot_id] > 0) cost -= impl_->config.mm_hash_affinity_bonus_ms;
        cost = std::max(0.0, cost);

        RouteDecision dec;
        dec.mode                  = RouteMode::DirectUnified;
        dec.prefill_slot          = u.slot_id;
        dec.decode_slot           = u.slot_id;
        dec.prefill_instance_id   = u.endpoint.instance_id;
        dec.decode_instance_id    = u.endpoint.instance_id;
        dec.prefill_cached_blocks = u_cached;
        dec.decode_cached_blocks  = u_cached;
        dec.estimated_cost_ms     = cost;
        candidates.push_back(Candidate{std::move(dec), cost});
    }

    // 2. Collect feasible Prefill & Decode candidates separately, apply Top-K pruning, then score P x D.
    struct PrefillCand {
        const ReplicaSnapshotEntry* entry = nullptr;
        std::uint32_t cached_blocks       = 0;
        double base_cost_ms               = 0.0;
    };
    struct DecodeCand {
        const ReplicaSnapshotEntry* entry = nullptr;
        std::uint32_t cached_blocks       = 0;
        std::size_t importing_bytes       = 0;
        double base_cost_ms               = 0.0;
    };

    std::vector<PrefillCand> prefill_cands;
    std::vector<DecodeCand> decode_cands;
    for (const auto& r : snap->replicas) {
        if (!matches_basics(r)) continue;
        if (r.endpoint.role == ServingRole::PrefillOnly) {
            const std::uint32_t p_dev  = dev_hits[r.slot_id];
            const std::uint32_t p_host = host_hits[r.slot_id];
            std::uint32_t p_cached     = p_dev + p_host;
            const bool is_warming =
                last_key.has_value() && impl_->is_warming_on(*last_key, r.slot_id, now_ns);
            if (is_warming && p_cached < req.prefix_keys.size()) {
                p_cached = static_cast<std::uint32_t>(req.prefix_keys.size());
            }
            if (!prefill_feasible(r, p_cached)) continue;

            const auto rs = load_res(r.slot_id);
            const std::uint32_t p_cached_toks =
                std::min(req.prompt_tokens, p_cached * req.block_tokens);
            const std::uint32_t p_uncached = req.prompt_tokens - p_cached_toks;
            double p_cost =
                static_cast<double>(p_uncached) * impl_->config.prefill_ms_per_token +
                static_cast<double>(r.telemetry.queued_prefill_tokens + rs.prefill_tokens) *
                    impl_->config.prefill_ms_per_token +
                static_cast<double>(p_host) * impl_->config.host_promote_ms_per_block;
            if (mm_hits[r.slot_id] > 0) {
                p_cost = std::max(0.0, p_cost - impl_->config.mm_hash_affinity_bonus_ms);
            }
            prefill_cands.push_back(PrefillCand{&r, p_cached, p_cost});
        } else if (r.endpoint.role == ServingRole::DecodeOnly) {
            if (!decode_kv_feasible(r)) continue;
            const auto rs                = load_res(r.slot_id);
            const std::uint32_t d_cached = dev_hits[r.slot_id] + host_hits[r.slot_id];
            const std::size_t imp_bytes  = r.telemetry.importing_bytes + rs.importing_bytes;
            const double d_base =
                static_cast<double>(r.telemetry.active_requests) *
                    impl_->config.decode_active_load_weight_ms +
                ep_skew_penalty(r) +
                static_cast<double>(imp_bytes) / impl_->config.default_intra_clique_bw_bpms;
            decode_cands.push_back(DecodeCand{&r, d_cached, imp_bytes, d_base});
        }
    }

    const std::size_t kp = std::max<std::size_t>(1, impl_->config.top_k_prefill);
    if (prefill_cands.size() > kp) {
        std::nth_element(prefill_cands.begin(), prefill_cands.begin() + kp, prefill_cands.end(),
                         [](const PrefillCand& a, const PrefillCand& b) {
                             return a.base_cost_ms < b.base_cost_ms;
                         });
        prefill_cands.resize(kp);
    }
    const std::size_t kd = std::max<std::size_t>(1, impl_->config.top_k_decode);
    if (decode_cands.size() > kd) {
        // Locality-aware Top-K pruning: preserve the best same-clique Decode peer for every
        // surviving top-K Prefill candidate PLUS the global top-K Decode candidates so Top-K
        // pruning never drops a local-clique match for a prefix-cached Prefill winner.
        std::vector<std::pair<std::uint32_t, std::uint32_t>> p_cliques;
        p_cliques.reserve(prefill_cands.size());
        for (const auto& pc : prefill_cands) {
            p_cliques.emplace_back(pc.entry->endpoint.locality.node_id,
                                   pc.entry->endpoint.locality.clique_id);
        }
        std::sort(p_cliques.begin(), p_cliques.end());
        p_cliques.erase(std::unique(p_cliques.begin(), p_cliques.end()), p_cliques.end());

        std::vector<DecodeCand> pruned_decode;
        pruned_decode.reserve(kd + p_cliques.size());
        std::vector<bool> picked(decode_cands.size(), false);

        // 1. Best Decode candidate in each clique represented by top-K Prefill candidates.
        for (const auto& clq : p_cliques) {
            std::size_t best_idx = decode_cands.size();
            for (std::size_t i = 0; i < decode_cands.size(); ++i) {
                const auto& loc = decode_cands[i].entry->endpoint.locality;
                if (loc.node_id == clq.first && loc.clique_id == clq.second) {
                    if (best_idx == decode_cands.size() ||
                        decode_cands[i].base_cost_ms < decode_cands[best_idx].base_cost_ms) {
                        best_idx = i;
                    }
                }
            }
            if (best_idx < decode_cands.size() && !picked[best_idx]) {
                picked[best_idx] = true;
                pruned_decode.push_back(decode_cands[best_idx]);
            }
        }

        // 2. Global top-K Decode candidates (for cross-clique fallback when local clique is busy).
        std::vector<std::size_t> order(decode_cands.size());
        for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::nth_element(order.begin(), order.begin() + kd, order.end(),
                         [&](std::size_t a, std::size_t b) {
                             return decode_cands[a].base_cost_ms < decode_cands[b].base_cost_ms;
                         });
        for (std::size_t k = 0; k < kd; ++k) {
            const std::size_t idx = order[k];
            if (!picked[idx]) {
                picked[idx] = true;
                pruned_decode.push_back(decode_cands[idx]);
            }
        }
        decode_cands = std::move(pruned_decode);
    }

    const auto bw_snap = impl_->bw_table.load(std::memory_order_acquire);
    for (const auto& pc : prefill_cands) {
        const auto& p = *pc.entry;
        for (const auto& dc : decode_cands) {
            const auto& d = *dc.entry;
            const std::uint32_t transfer_blocks =
                total_blocks > dc.cached_blocks ? (total_blocks - dc.cached_blocks) : 0;
            const std::size_t transfer_bytes =
                req.bytes_per_kv_block > 0
                    ? static_cast<std::size_t>(transfer_blocks) * req.bytes_per_kv_block
                    : req.estimated_kv_bytes;

            const double bw_bpms = impl_->estimate_bw_bpms(bw_snap.get(), p, d);
            const double transfer_ms =
                (static_cast<double>(transfer_bytes) + static_cast<double>(dc.importing_bytes)) /
                bw_bpms;
            const bool same_clique =
                (p.endpoint.locality.node_id == d.endpoint.locality.node_id) &&
                (p.endpoint.locality.clique_id == d.endpoint.locality.clique_id);

            const double total_cost = pc.base_cost_ms + impl_->config.pd_handoff_overhead_ms +
                                      transfer_ms +
                                      (same_clique ? 0.0 : impl_->config.cross_clique_penalty_ms) +
                                      static_cast<double>(d.telemetry.active_requests) *
                                          impl_->config.decode_active_load_weight_ms +
                                      ep_skew_penalty(d);

            RouteDecision dec;
            dec.mode                  = RouteMode::DisaggregatedPd;
            dec.prefill_slot          = p.slot_id;
            dec.decode_slot           = d.slot_id;
            dec.prefill_instance_id   = p.endpoint.instance_id;
            dec.decode_instance_id    = d.endpoint.instance_id;
            dec.prefill_cached_blocks = pc.cached_blocks;
            dec.decode_cached_blocks  = dc.cached_blocks;
            dec.estimated_cost_ms     = total_cost;
            candidates.push_back(Candidate{std::move(dec), total_cost});
        }
    }

    if (candidates.empty()) {
        return RouteDecision{RouteMode::Rejected,
                             0,
                             0,
                             {},
                             {},
                             0,
                             0,
                             0.0,
                             "no single feasible replica satisfies KV/concurrency/model gates"};
    }

    std::ranges::sort(candidates, [](const Candidate& a, const Candidate& b) {
        if (a.cost_ms != b.cost_ms) return a.cost_ms < b.cost_ms;
        if (a.decision.prefill_slot != b.decision.prefill_slot) {
            return a.decision.prefill_slot < b.decision.prefill_slot;
        }
        return a.decision.decode_slot < b.decision.decode_slot;
    });

    if (impl_->config.top2_random_tiebreak && candidates.size() >= 2 &&
        candidates[1].cost_ms <= candidates[0].cost_ms * 1.05 + 0.01) {
        static thread_local std::mt19937_64 rng{std::random_device{}()};
        return candidates[(rng() & 1U)].decision;
    }
    return candidates.front().decision;
}

std::shared_ptr<const ClusterSnapshot> ReplicaRouter::snapshot() const {
    const auto base = impl_->load_snapshot();
    if (!base) return std::make_shared<const ClusterSnapshot>();
    auto enriched = std::make_shared<ClusterSnapshot>(*base);
    for (auto& e : enriched->replicas) {
        if (const auto* sr = impl_->slot_res(e.slot_id)) {
            e.router_prefill_active        = sr->prefill_active.load(std::memory_order_relaxed);
            e.router_prefill_tokens        = sr->prefill_tokens.load(std::memory_order_relaxed);
            e.router_decode_reserved_bytes = sr->decode_reserved_bytes.load(std::memory_order_relaxed);
            e.router_importing_bytes       = sr->importing_bytes.load(std::memory_order_relaxed);
            e.router_leases                = sr->export_leases.load(std::memory_order_relaxed);
        }
    }
    return enriched;
}

std::optional<std::uint32_t> ReplicaRouter::slot_of(std::string_view instance_id) const {
    std::lock_guard lk(impl_->write_mu);
    const auto it = impl_->id_to_slot.find(std::string(instance_id));
    if (it == impl_->id_to_slot.end()) return std::nullopt;
    return it->second;
}

ShardedPrefixIndex& ReplicaRouter::prefix_index() noexcept { return impl_->prefix_index; }

const ShardedPrefixIndex& ReplicaRouter::prefix_index() const noexcept {
    return impl_->prefix_index;
}

} // namespace ninfer::router
