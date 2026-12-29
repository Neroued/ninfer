#include "ninfer/router/replica_router.h"

#include "flat_map.h"
#include "ninfer/core/bitset.h"
#include "ninfer/core/small_vector.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::router {
namespace {

constexpr std::size_t shard_of(Hash128 key) noexcept {
    return static_cast<std::size_t>(key.lo & (kPrefixIndexShards - 1U));
}

std::uint64_t steady_now_ns() noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch())
                                          .count());
}

std::uint64_t next_router_uid() noexcept {
    static std::atomic<std::uint64_t> g_uid{1};
    return g_uid.fetch_add(1, std::memory_order_relaxed);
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

// Single-block / inline atomic bitmap stored BY VALUE inside FlatMap<Hash128, InlineAtomicBitmap>:
// - Up to 256 slots (4 words): 0 heap allocations, 0 pointer chases (inline in dense values()).
// - Above 256 slots: 1 single contiguous 2*W atomic buffer (device[0..W) followed by host[W..2W)).
// Move ctor / move assign execute strictly under unique_lock(shard.mu) during FlatMap rehash/erase,
// establishing a strict happens-before edge with all shared_lock concurrent atomic accesses.
struct InlineAtomicBitmap {
    static constexpr std::uint32_t kInlineWords = 4;

    std::uint32_t word_count = kInlineWords;
    mutable std::atomic<std::uint64_t> last_touch{0};
    std::array<std::atomic<std::uint64_t>, kInlineWords> inline_dev{};
    std::array<std::atomic<std::uint64_t>, kInlineWords> inline_host{};
    std::unique_ptr<std::atomic<std::uint64_t>[]> overflow{};

    InlineAtomicBitmap() noexcept {
        for (std::uint32_t i = 0; i < kInlineWords; ++i) {
            inline_dev[i].store(0, std::memory_order_relaxed);
            inline_host[i].store(0, std::memory_order_relaxed);
        }
    }

    explicit InlineAtomicBitmap(std::uint32_t words) : InlineAtomicBitmap() {
        if (words > kInlineWords) grow_locked(words);
    }

    InlineAtomicBitmap(const InlineAtomicBitmap&)            = delete;
    InlineAtomicBitmap& operator=(const InlineAtomicBitmap&) = delete;

    InlineAtomicBitmap(InlineAtomicBitmap&& other) noexcept
        : word_count(other.word_count),
          last_touch(other.last_touch.load(std::memory_order_relaxed)),
          overflow(std::move(other.overflow)) {
        for (std::uint32_t i = 0; i < kInlineWords; ++i) {
            inline_dev[i].store(other.inline_dev[i].load(std::memory_order_relaxed),
                                std::memory_order_relaxed);
            inline_host[i].store(other.inline_host[i].load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
        }
        other.word_count = kInlineWords;
    }

    InlineAtomicBitmap& operator=(InlineAtomicBitmap&& other) noexcept {
        if (this != &other) {
            word_count = other.word_count;
            last_touch.store(other.last_touch.load(std::memory_order_relaxed),
                             std::memory_order_relaxed);
            for (std::uint32_t i = 0; i < kInlineWords; ++i) {
                inline_dev[i].store(other.inline_dev[i].load(std::memory_order_relaxed),
                                    std::memory_order_relaxed);
                inline_host[i].store(other.inline_host[i].load(std::memory_order_relaxed),
                                     std::memory_order_relaxed);
            }
            overflow         = std::move(other.overflow);
            other.word_count = kInlineWords;
        }
        return *this;
    }

    [[nodiscard]] std::atomic<std::uint64_t>* dev_ptr() noexcept {
        return overflow ? overflow.get() : inline_dev.data();
    }
    [[nodiscard]] const std::atomic<std::uint64_t>* dev_ptr() const noexcept {
        return overflow ? overflow.get() : inline_dev.data();
    }
    [[nodiscard]] std::atomic<std::uint64_t>* host_ptr() noexcept {
        return overflow ? (overflow.get() + word_count) : inline_host.data();
    }
    [[nodiscard]] const std::atomic<std::uint64_t>* host_ptr() const noexcept {
        return overflow ? (overflow.get() + word_count) : inline_host.data();
    }

    void grow_locked(std::uint32_t min_words) {
        if (min_words <= word_count) return;
        std::uint32_t new_words = word_count;
        while (new_words < min_words) new_words *= 2U;
        auto nb              = std::make_unique<std::atomic<std::uint64_t>[]>(new_words * 2U);
        const auto* old_dev  = dev_ptr();
        const auto* old_host = host_ptr();
        for (std::uint32_t i = 0; i < word_count; ++i) {
            nb[i].store(old_dev[i].load(std::memory_order_relaxed), std::memory_order_relaxed);
            nb[new_words + i].store(old_host[i].load(std::memory_order_relaxed),
                                    std::memory_order_relaxed);
        }
        for (std::uint32_t i = word_count; i < new_words; ++i) {
            nb[i].store(0, std::memory_order_relaxed);
            nb[new_words + i].store(0, std::memory_order_relaxed);
        }
        overflow   = std::move(nb);
        word_count = new_words;
    }

    [[nodiscard]] bool all_zero() const noexcept {
        const auto* dp = dev_ptr();
        const auto* hp = host_ptr();
        for (std::uint32_t i = 0; i < word_count; ++i) {
            if (dp[i].load(std::memory_order_relaxed) != 0) return false;
            if (hp[i].load(std::memory_order_relaxed) != 0) return false;
        }
        return true;
    }
};

// Per-slot cache-line-aligned atomic reservations (zero false sharing, zero snapshot clones).
struct alignas(64) SlotReservation {
    std::atomic<std::uint32_t> prefill_active{0};
    std::atomic<std::uint64_t> prefill_tokens{0};
    std::atomic<std::uint32_t> decode_active{0};
    std::atomic<std::size_t> decode_reserved_bytes{0};
    std::atomic<std::size_t> importing_bytes{0};
    std::atomic<std::uint32_t> export_leases{0};
    std::atomic<std::uint64_t> last_delta_seq{0};

    // Writers reconcile tags per slot. Route readers only touch the atomics
    // above, including when an acknowledgement beats a manifest on another link.
    alignas(64) std::mutex mux_mu;

    struct DispatchHash {
        std::size_t operator()(PrefillDispatch tag) const noexcept {
            return Hash128FlatHasher{}({tag.source, tag.seq});
        }
    };

    FlatMap<PrefillDispatch, std::uint32_t, DispatchHash> pending_prefills;
    FlatMap<std::uint64_t, std::uint32_t> pending_exports;
    std::uint64_t acked_export_seq = 0;

    void reconcile(std::span<const PrefillDispatch> acks, std::uint64_t export_seq) {
        std::lock_guard lk(mux_mu);
        for (auto it = pending_prefills.begin(); it != pending_prefills.end();) {
            const auto acknowledged = [&](PrefillDispatch ack) {
                return ack.source == it->first.source && ack.seq >= it->first.seq;
            };
            if (std::ranges::any_of(acks, acknowledged)) {
                prefill_active.fetch_sub(1U, std::memory_order_relaxed);
                prefill_tokens.fetch_sub(it->second, std::memory_order_relaxed);
                it = pending_prefills.erase(it);
            } else {
                ++it;
            }
        }
        acked_export_seq = export_seq;
        for (auto it = pending_exports.begin(); it != pending_exports.end();) {
            if (it->first <= acked_export_seq) {
                export_leases.fetch_sub(it->second, std::memory_order_relaxed);
                it = pending_exports.erase(it);
            } else {
                ++it;
            }
        }
    }

    void reset() noexcept {
        std::lock_guard lk(mux_mu);
        pending_prefills.clear();
        pending_exports.clear();
        acked_export_seq = 0;
        prefill_active.store(0, std::memory_order_relaxed);
        prefill_tokens.store(0, std::memory_order_relaxed);
        decode_active.store(0, std::memory_order_relaxed);
        decode_reserved_bytes.store(0, std::memory_order_relaxed);
        importing_bytes.store(0, std::memory_order_relaxed);
        export_leases.store(0, std::memory_order_relaxed);
        last_delta_seq.store(0, std::memory_order_relaxed);
    }
};

constexpr std::size_t kResChunkSlots = 64;
constexpr std::size_t kMaxResChunks  = 256; // Up to 16,384 slots lock-free.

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

    void observe(std::uint32_t src, std::uint32_t dst, double sample, double alpha,
                 double prior = 0.0) const noexcept {
        if (src >= stride || dst >= stride) return;
        auto& cell        = cells[static_cast<std::size_t>(src) * stride + dst];
        std::uint64_t cur = cell.load(std::memory_order_relaxed);
        for (;;) {
            const double prev      = cur == 0 ? 0.0 : u2d(cur);
            const double base      = prev > 0.0 ? prev : prior;
            const double next      = base <= 0.0 ? sample : (alpha * sample + (1.0 - alpha) * base);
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

// Reusable per-thread scratch buffers eliminating per-request heap allocations inside route().
struct RouteScratch {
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
    struct Candidate {
        RouteDecision decision;
        double cost_ms = 0.0;
    };

    std::vector<std::uint32_t> dev_hits;
    std::vector<std::uint32_t> host_hits;
    std::vector<std::uint32_t> mm_hits;
    std::vector<std::uint32_t> mm_host_dummy;
    FlatMap<std::uint32_t, std::uint32_t> domain_min_active;
    std::vector<PrefillCand> prefill_cands;
    std::vector<DecodeCand> decode_cands;
    std::vector<DecodeCand> pruned_decode;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> p_cliques;
    std::vector<std::size_t> decode_order;
    std::vector<Candidate> candidates;
    SmallBitSet<4> picked;

    void prepare_slots(std::size_t slot_limit) {
        dev_hits.assign(slot_limit, 0);
        host_hits.assign(slot_limit, 0);
        mm_hits.assign(slot_limit, 0);
        mm_host_dummy.assign(slot_limit, 0);
        domain_min_active.clear();
        prefill_cands.clear();
        decode_cands.clear();
        pruned_decode.clear();
        p_cliques.clear();
        decode_order.clear();
        candidates.clear();
    }
};

} // namespace

// ---------- ShardedPrefixIndex (1,024 shards x dense FlatMap<Hash128, InlineAtomicBitmap>) ----------

struct ShardedPrefixIndex::Impl {
    struct Shard {
        mutable std::shared_mutex mu;
        using BitmapMap = FlatMap<Hash128, InlineAtomicBitmap, Hash128FlatHasher>;
        BitmapMap map;
        std::unique_ptr<BitmapMap> approx_only_map;
        std::uint64_t evict_rng = 0x9E3779B97F4A7C15ULL;
    };

    std::size_t max_per_shard = 16384;
    std::array<Shard, kPrefixIndexShards> shards;
    std::atomic<std::size_t> total_entries{0};
    std::atomic<std::size_t> approx_only_entries{0};

    void erase_approx(Shard& shard, Hash128 key) {
        if (!shard.approx_only_map || !shard.approx_only_map->erase(key)) return;
        approx_only_entries.fetch_sub(1, std::memory_order_relaxed);
        if (shard.approx_only_map->empty()) shard.approx_only_map.reset();
    }

    // The primary bitmap and tier exclusions are changed under the same shard lock.
    void update_approx(Shard& shard, Hash128 key, std::uint32_t word, std::uint64_t mask,
                       std::optional<context::StorageTier> tier, bool approx) {
        if (approx && !shard.approx_only_map)
            shard.approx_only_map = std::make_unique<Shard::BitmapMap>();
        if (!shard.approx_only_map) return;
        auto& map = *shard.approx_only_map;
        auto it   = map.find(key);
        if (it == map.end()) {
            if (!approx) return;
            it = map.try_emplace(key, std::max(InlineAtomicBitmap::kInlineWords, word + 1)).first;
            approx_only_entries.fetch_add(1, std::memory_order_relaxed);
        }
        auto& bm = it->second;
        if (word >= bm.word_count) {
            if (!approx) return;
            bm.grow_locked(word + 1);
        }
        const auto change = [&](auto* words) {
            if (approx)
                words[word].fetch_or(mask, std::memory_order_relaxed);
            else
                words[word].fetch_and(~mask, std::memory_order_relaxed);
        };
        if (!tier || *tier == context::StorageTier::Device) change(bm.dev_ptr());
        if (!tier || *tier == context::StorageTier::Host) change(bm.host_ptr());
        if (!approx && bm.all_zero()) erase_approx(shard, key);
    }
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
                                     context::StorageTier tier, context::KvProvenance provenance) {
    const bool approx = provenance != context::KvProvenance::Exact;
    auto& shard              = impl_->shards[shard_of(key)];
    const std::uint32_t word = slot_id / 64U;
    const std::uint64_t mask = std::uint64_t{1} << (slot_id % 64U);
    const std::uint64_t tick = impl_->next_tick();

    // Fast path: shared lock + lock-free atomic fetch_or directly inside FlatMap dense array!
    {
        std::shared_lock slk(shard.mu);
        const auto it = shard.map.find(key);
        if (!approx && !shard.approx_only_map && it != shard.map.end() &&
            word < it->second.word_count) {
            auto* bits =
                tier == context::StorageTier::Device ? it->second.dev_ptr() : it->second.host_ptr();
            bits[word].fetch_or(mask, std::memory_order_relaxed);
            it->second.last_touch.store(tick, std::memory_order_relaxed);
            return;
        }
    }

    // Slow path: insert brand-new key or grow bitmap words under unique shard lock.
    std::unique_lock ulk(shard.mu);
    auto it = shard.map.find(key);
    if (it == shard.map.end()) {
        if (shard.map.size() >= impl_->max_per_shard) {
            // True O(1) uniform random sampled LRU directly on FlatMap's contiguous values()!
            const auto& vals          = shard.map.values();
            const std::size_t n       = vals.size();
            Hash128 victim_key{};
            bool has_victim           = false;
            std::uint64_t oldest_tick = std::numeric_limits<std::uint64_t>::max();
            const std::size_t samples = std::min<std::size_t>(8, n);
            for (std::size_t s = 0; s < samples; ++s) {
                shard.evict_rng ^= shard.evict_rng >> 12;
                shard.evict_rng ^= shard.evict_rng << 25;
                shard.evict_rng ^= shard.evict_rng >> 27;
                const std::size_t idx =
                    static_cast<std::size_t>((shard.evict_rng * 0x2545F4914F6CDD1DULL) % n);
                const std::uint64_t t = vals[idx].second.last_touch.load(std::memory_order_relaxed);
                if (!has_victim || t < oldest_tick) {
                    oldest_tick = t;
                    victim_key  = vals[idx].first;
                    has_victim  = true;
                }
            }
            if (has_victim && shard.map.erase(victim_key) > 0) {
                impl_->erase_approx(shard, victim_key);
                impl_->total_entries.fetch_sub(1, std::memory_order_relaxed);
            }
        }
        std::uint32_t init_words = InlineAtomicBitmap::kInlineWords;
        while (init_words <= word) init_words *= 2U;
        auto [inserted_it, ok] = shard.map.try_emplace(key, init_words);
        if (ok) impl_->total_entries.fetch_add(1, std::memory_order_relaxed);
        it = inserted_it;
    } else if (word >= it->second.word_count) {
        it->second.grow_locked(word + 1U);
    }

    auto* bits =
        tier == context::StorageTier::Device ? it->second.dev_ptr() : it->second.host_ptr();
    impl_->update_approx(shard, key, word, mask, tier, approx);
    bits[word].fetch_or(mask, std::memory_order_relaxed);
    it->second.last_touch.store(tick, std::memory_order_relaxed);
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
        if (it == shard.map.end() || word >= it->second.word_count) return;
        auto* bits =
            tier == context::StorageTier::Device ? it->second.dev_ptr() : it->second.host_ptr();
        bits[word].fetch_and(mask, std::memory_order_relaxed);
        maybe_empty = it->second.all_zero() || shard.approx_only_map != nullptr;
    }

    if (maybe_empty) {
        std::unique_lock ulk(shard.mu);
        const auto it = shard.map.find(key);
        if (it != shard.map.end() && word < it->second.word_count && shard.approx_only_map) {
            const auto* bits =
                tier == context::StorageTier::Device ? it->second.dev_ptr() : it->second.host_ptr();
            if (!(bits[word].load(std::memory_order_relaxed) & ~mask))
                impl_->update_approx(shard, key, word, ~mask, tier, false);
        }
        if (it != shard.map.end() && it->second.all_zero()) {
            shard.map.erase(it);
            impl_->total_entries.fetch_sub(1, std::memory_order_relaxed);
        }
    }
}

void ShardedPrefixIndex::apply_delta(std::uint32_t slot_id, const context::PrefixDelta& delta) {
    switch (delta.kind) {
    case context::PrefixDeltaKind::Add:
        set_present(slot_id, delta.key, delta.tier, delta.provenance);
        break;
    case context::PrefixDeltaKind::Remove:
        clear_present(slot_id, delta.key, delta.tier);
        break;
    case context::PrefixDeltaKind::PromoteToDevice:
        set_present(slot_id, delta.key, context::StorageTier::Device, delta.provenance);
        break;
    case context::PrefixDeltaKind::DemoteToHost:
        clear_present(slot_id, delta.key, context::StorageTier::Device);
        set_present(slot_id, delta.key, context::StorageTier::Host, delta.provenance);
        break;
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
            if (word < it->second.word_count) {
                impl_->update_approx(shard, it->first, word, ~mask, std::nullopt, false);
                it->second.dev_ptr()[word].fetch_and(mask, std::memory_order_relaxed);
                it->second.host_ptr()[word].fetch_and(mask, std::memory_order_relaxed);
                if (it->second.all_zero()) {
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
    SmallVector<std::uint64_t, 8> d_words(max_words, 0);
    SmallVector<std::uint64_t, 8> h_words(max_words, 0);

    for (const Hash128& key : keys) {
        const auto& shard      = impl_->shards[shard_of(key)];
        std::size_t read_words = 0;
        {
            std::shared_lock slk(shard.mu);
            const auto it = shard.map.find(key);
            if (it == shard.map.end()) continue;
            it->second.last_touch.store(impl_->next_tick(), std::memory_order_relaxed);
            read_words      = std::min<std::size_t>(max_words, it->second.word_count);
            const auto* dp  = it->second.dev_ptr();
            const auto* hp  = it->second.host_ptr();
            for (std::size_t w = 0; w < read_words; ++w) {
                d_words[w] = dp[w].load(std::memory_order_relaxed);
                h_words[w] = hp[w].load(std::memory_order_relaxed);
            }
        }
        for (std::size_t w = 0; w < read_words; ++w) {
            std::uint64_t dw = d_words[w];
            while (dw != 0) {
                const unsigned bit    = static_cast<unsigned>(std::countr_zero(dw));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++device_hits[sid];
                dw &= (dw - 1U);
            }
            std::uint64_t hw = h_words[w] & ~d_words[w];
            while (hw != 0) {
                const unsigned bit    = static_cast<unsigned>(std::countr_zero(hw));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++host_hits[sid];
                hw &= (hw - 1U);
            }
        }
    }
}

void ShardedPrefixIndex::score_prefix_keys(std::span<const Hash128> keys,
                                           std::span<std::uint32_t> device_hits,
                                           std::span<std::uint32_t> host_hits,
                                           bool require_exact_swa) const {
    const std::size_t limit = std::min(device_hits.size(), host_hits.size());
    if (keys.empty() || limit == 0) return;

    const std::size_t max_words = (limit + 63U) / 64U;
    SmallVector<std::uint64_t, 8> active(max_words, ~std::uint64_t{0});
    if ((limit % 64U) != 0) {
        active.back() = (std::uint64_t{1} << (limit % 64U)) - 1U;
    }
    SmallVector<std::uint64_t, 8> d_words(max_words, 0);
    SmallVector<std::uint64_t, 8> h_words(max_words, 0);

    for (const Hash128& key : keys) {
        const auto& shard      = impl_->shards[shard_of(key)];
        std::size_t read_words = 0;
        {
            std::shared_lock slk(shard.mu);
            const auto it = shard.map.find(key);
            if (it == shard.map.end()) break;
            it->second.last_touch.store(impl_->next_tick(), std::memory_order_relaxed);
            read_words     = std::min<std::size_t>(max_words, it->second.word_count);
            const auto* dp = it->second.dev_ptr();
            const auto* hp = it->second.host_ptr();
            for (std::size_t w = 0; w < read_words; ++w) {
                d_words[w] = dp[w].load(std::memory_order_relaxed);
                h_words[w] = hp[w].load(std::memory_order_relaxed);
            }
            if (require_exact_swa && shard.approx_only_map) {
                const auto a = shard.approx_only_map->find(key);
                if (a != shard.approx_only_map->end()) {
                    for (std::size_t w = 0;
                         w < std::min<std::size_t>(read_words, a->second.word_count); ++w) {
                        d_words[w] &= ~a->second.dev_ptr()[w].load(std::memory_order_relaxed);
                        h_words[w] &= ~a->second.host_ptr()[w].load(std::memory_order_relaxed);
                    }
                }
            }
        }

        bool any_active = false;
        for (std::size_t w = 0; w < max_words; ++w) {
            if (w >= read_words) {
                active[w] = 0;
                continue;
            }
            const std::uint64_t dw = d_words[w] & active[w];
            const std::uint64_t hw = (h_words[w] & ~d_words[w]) & active[w];
            active[w]              = dw | hw;
            if (active[w] != 0) any_active = true;

            std::uint64_t td = dw;
            while (td != 0) {
                const unsigned bit    = static_cast<unsigned>(std::countr_zero(td));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++device_hits[sid];
                td &= (td - 1U);
            }
            std::uint64_t th = hw;
            while (th != 0) {
                const unsigned bit    = static_cast<unsigned>(std::countr_zero(th));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++host_hits[sid];
                th &= (th - 1U);
            }
        }
        if (!any_active) break;
    }
}

std::size_t ShardedPrefixIndex::approx_only_entries() const noexcept {
    return impl_->approx_only_entries.load(std::memory_order_relaxed);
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
        std::uint32_t refcount      = 0;
        std::uint64_t last_touch_ns = 0;
    };

    std::uint64_t router_uid = next_router_uid();
    ReplicaRouterConfig config;
    ShardedPrefixIndex prefix_index;

    struct alignas(64) RouterCounters {
        static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
        std::atomic<std::uint64_t> direct_unified_total{0};
        std::atomic<std::uint64_t> disaggregated_pd_total{0};
        std::atomic<std::uint64_t> rejected_overload_total{0};
        std::atomic<std::uint64_t> rejected_capability_total{0};
        std::atomic<std::uint64_t> prefix_route_hits_total{0};
        std::atomic<std::uint64_t> prefix_route_misses_total{0};
    } counters;

    mutable std::mutex write_mu;
    std::uint64_t revision = 0;
    std::vector<SlotState> slot_states;
    FlatMap<std::string, std::uint32_t> id_to_slot;
    FlatMap<std::uint32_t, ReplicaSnapshotEntry> entries;

    // Lock-free chunked per-slot atomic reservation array (zero mutex, zero snapshot clones!).
    std::array<std::atomic<ReservationChunk*>, kMaxResChunks> res_chunks{};
    std::vector<std::unique_ptr<ReservationChunk>> res_chunk_owners;

    // Published snapshot + monotonic epoch for thread_local zero-RMW caching on readers!
    alignas(64) std::atomic<std::uint64_t> snapshot_epoch{1};
    std::atomic<std::shared_ptr<const ClusterSnapshot>> current_snap;

    // Lock-free flat EWMA bandwidth matrix (rebuilt only when stride grows).
    std::mutex bw_grow_mu;
    std::atomic<std::shared_ptr<const FlatBwTable>> bw_table;

    // Flat warming dedup with SmallVector (zero nested red-black tree allocations!).
    mutable std::mutex warm_mu;
    FlatMap<Hash128, SmallVector<std::pair<std::uint32_t, WarmEntry>, 4>, Hash128FlatHasher>
        warming;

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
        snapshot_epoch.fetch_add(1, std::memory_order_release);
    }

    // Zero-RMW fast snapshot load: readers hit a thread_local epoch cache (1 acquire uint64_t load,
    // completely bypassing libstdc++ atomic<shared_ptr>'s spinlock & refcount ping-pong!).
    const ClusterSnapshot* load_snapshot_tls() const noexcept {
        struct CacheEntry {
            std::uint64_t uid   = 0;
            std::uint64_t epoch = 0;
            std::shared_ptr<const ClusterSnapshot> snap;
        };
        static thread_local std::array<CacheEntry, 4> tls_cache{};
        static thread_local std::size_t tls_evict = 0;

        const std::uint64_t cur_ep = snapshot_epoch.load(std::memory_order_acquire);
        for (auto& ce : tls_cache) {
            if (ce.uid == router_uid) {
                if (ce.epoch != cur_ep) {
                    ce.snap  = current_snap.load(std::memory_order_acquire);
                    ce.epoch = cur_ep;
                }
                return ce.snap.get();
            }
        }
        auto& dst = tls_cache[tls_evict++ & 3U];
        dst.uid   = router_uid;
        dst.snap  = current_snap.load(std::memory_order_acquire);
        dst.epoch = cur_ep;
        return dst.snap.get();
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
        const std::uint64_t ttl_ns = config.warming_ttl_ms * 1'000'000ULL;
        for (const auto& [sid, entry] : it->second) {
            if (sid == slot_id) {
                if (entry.refcount == 0) return false;
                if (ttl_ns > 0 && now_ns > entry.last_touch_ns &&
                    (now_ns - entry.last_touch_ns) > ttl_ns) {
                    return false;
                }
                return true;
            }
        }
        return false;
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
            const std::size_t new_sz = std::min<std::size_t>(
                std::max<std::size_t>(cap, next + 64U), kResChunkSlots * kMaxResChunks);
            impl_->slot_states.resize(new_sz, Impl::SlotState::Free);
            free_slot = next;
        }

        assigned_slot                     = *free_slot;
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
                                     const ReplicaTelemetry& telemetry,
                                     std::span<const PrefillDispatch> acked_prefill_dispatches) {
    std::lock_guard lk(impl_->write_mu);
    const auto it = impl_->id_to_slot.find(std::string(instance_id));
    if (it == impl_->id_to_slot.end()) return;
    auto& prior = impl_->entries.at(it->second).telemetry;
    // Every connection in a pool carries the same sample, potentially reordered.
    if (prior.sample_seq != 0 && telemetry.sample_seq <= prior.sample_seq) return;
    if (auto* sr = impl_->slot_res(it->second))
        sr->reconcile(acked_prefill_dispatches, telemetry.acked_export_seq);
    prior = telemetry;
    impl_->publish_locked();
}

void ReplicaRouter::update_endpoint_abi(std::string_view instance_id, Hash128 kv_abi_fingerprint) {
    if (kv_abi_fingerprint == Hash128{}) return;
    std::lock_guard lk(impl_->write_mu);
    const auto it = impl_->id_to_slot.find(std::string(instance_id));
    if (it == impl_->id_to_slot.end()) return;
    auto& entry = impl_->entries.at(it->second);
    if (entry.endpoint.kv_abi_fingerprint == kv_abi_fingerprint) return;
    entry.endpoint.kv_abi_fingerprint = kv_abi_fingerprint;
    impl_->publish_locked();
}

void ReplicaRouter::update_endpoint_metadata(std::string_view instance_id,
                                             Hash128 kv_abi_fingerprint, Locality locality,
                                             std::uint32_t coupled_ep_domain_id) {
    std::lock_guard lk(impl_->write_mu);
    const auto it = impl_->id_to_slot.find(std::string(instance_id));
    if (it == impl_->id_to_slot.end()) return;
    auto& entry = impl_->entries.at(it->second);
    bool changed = false;
    if (kv_abi_fingerprint != Hash128{} &&
        entry.endpoint.kv_abi_fingerprint != kv_abi_fingerprint) {
        entry.endpoint.kv_abi_fingerprint = kv_abi_fingerprint;
        changed                           = true;
    }
    if (entry.endpoint.locality != locality) {
        entry.endpoint.locality = locality;
        changed                 = true;
    }
    if (entry.endpoint.coupled_ep_domain_id != coupled_ep_domain_id) {
        entry.endpoint.coupled_ep_domain_id = coupled_ep_domain_id;
        changed                             = true;
    }
    if (changed) impl_->publish_locked();
}

void ReplicaRouter::reset_prefix_cursor(std::string_view instance_id) {
    const auto slot = slot_of(instance_id);
    if (!slot.has_value()) return;
    if (auto* sr = impl_->slot_res(*slot)) {
        sr->last_delta_seq.store(0, std::memory_order_release);
    }
}

void ReplicaRouter::apply_prefix_deltas(std::string_view instance_id,
                                        std::span<const context::PrefixDelta> deltas) {
    const auto slot = slot_of(instance_id);
    if (!slot.has_value()) return;
    auto* sr = impl_->slot_res(*slot);
    for (const auto& d : deltas) {
        if (sr != nullptr && d.seq_no != 0) {
            std::uint64_t cur = sr->last_delta_seq.load(std::memory_order_acquire);
            bool accepted     = false;
            while (d.seq_no > cur) {
                if (sr->last_delta_seq.compare_exchange_weak(cur, d.seq_no,
                                                             std::memory_order_acq_rel,
                                                             std::memory_order_acquire)) {
                    accepted = true;
                    break;
                }
            }
            if (!accepted) continue;
        }
        impl_->prefix_index.apply_delta(*slot, d);
    }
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
        impl_->slot_states[removed_slot] = Impl::SlotState::Clearing;
        if (auto* sr = impl_->slot_res(removed_slot)) sr->reset();
        impl_->publish_locked();
    }

    {
        std::lock_guard lk(impl_->warm_mu);
        for (auto it = impl_->warming.begin(); it != impl_->warming.end();) {
            auto& vec = it->second;
            for (auto vit = vec.begin(); vit != vec.end();) {
                if (vit->first == removed_slot) {
                    vit = vec.erase(vit);
                } else {
                    ++vit;
                }
            }
            if (vec.empty()) {
                it = impl_->warming.erase(it);
            } else {
                ++it;
            }
        }
    }

    if (auto bw = impl_->bw_table.load(std::memory_order_acquire)) {
        bw->clear_slot(removed_slot);
    }

    {
        std::lock_guard lk(impl_->reaper_mu);
        impl_->pending_clear_slots.push_back(removed_slot);
    }
    impl_->reaper_cv.notify_one();
    return true;
}

void ReplicaRouter::reserve_prefill(std::uint32_t slot_id, std::uint32_t tokens,
                                    std::optional<Hash128> warming_key, PrefillDispatch dispatch) {
    if (auto* sr = impl_->slot_res(slot_id)) {
        std::unique_lock lk(sr->mux_mu, std::defer_lock);
        if (dispatch.seq != 0) {
            lk.lock();
            sr->pending_prefills.emplace(dispatch, tokens);
        }
        sr->prefill_active.fetch_add(1U, std::memory_order_relaxed);
        sr->prefill_tokens.fetch_add(tokens, std::memory_order_relaxed);
    }
    if (warming_key.has_value()) {
        const std::uint64_t now_ns = steady_now_ns();
        std::lock_guard lk(impl_->warm_mu);
        auto& vec  = impl_->warming[*warming_key];
        bool found = false;
        for (auto& [sid, entry] : vec) {
            if (sid == slot_id) {
                entry.refcount     += 1;
                entry.last_touch_ns = now_ns;
                found               = true;
                break;
            }
        }
        if (!found) vec.emplace_back(slot_id, Impl::WarmEntry{1, now_ns});
    }
}

void ReplicaRouter::release_prefill(std::uint32_t slot_id, std::uint32_t tokens,
                                    std::optional<Hash128> warming_key, PrefillDispatch dispatch) {
    if (auto* sr = impl_->slot_res(slot_id)) {
        std::unique_lock lk(sr->mux_mu, std::defer_lock);
        if (dispatch.seq != 0) lk.lock();
        if (dispatch.seq == 0 || sr->pending_prefills.erase(dispatch)) {
            saturating_sub_atomic(sr->prefill_active, 1U);
            saturating_sub_atomic(sr->prefill_tokens, static_cast<std::uint64_t>(tokens));
        }
    }
    if (warming_key.has_value()) {
        std::lock_guard lk(impl_->warm_mu);
        if (auto wit = impl_->warming.find(*warming_key); wit != impl_->warming.end()) {
            auto& vec = wit->second;
            for (auto vit = vec.begin(); vit != vec.end(); ++vit) {
                if (vit->first == slot_id) {
                    if (vit->second.refcount <= 1) {
                        vec.erase(vit);
                    } else {
                        --vit->second.refcount;
                    }
                    break;
                }
            }
            if (vec.empty()) impl_->warming.erase(wit);
        }
    }
}

void ReplicaRouter::reserve_decode(std::uint32_t slot_id, std::size_t kv_bytes,
                                   std::size_t importing_bytes) {
    if (auto* sr = impl_->slot_res(slot_id)) {
        sr->decode_active.fetch_add(1U, std::memory_order_relaxed);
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
        saturating_sub_atomic(sr->decode_active, 1U);
        saturating_sub_atomic(sr->decode_reserved_bytes, kv_bytes);
    }
}

void ReplicaRouter::reserve_export_lease(std::uint32_t prefill_slot, std::uint64_t export_seq) {
    if (auto* sr = impl_->slot_res(prefill_slot)) {
        std::unique_lock lk(sr->mux_mu, std::defer_lock);
        if (export_seq != 0) {
            lk.lock();
            if (export_seq <= sr->acked_export_seq) return;
            ++sr->pending_exports[export_seq];
        }
        sr->export_leases.fetch_add(1U, std::memory_order_relaxed);
    }
}

void ReplicaRouter::release_export_lease(std::uint32_t prefill_slot, std::uint64_t export_seq) {
    if (auto* sr = impl_->slot_res(prefill_slot)) {
        std::unique_lock lk(sr->mux_mu, std::defer_lock);
        if (export_seq != 0) {
            lk.lock();
            auto it = sr->pending_exports.find(export_seq);
            if (it == sr->pending_exports.end()) return;
            if (--it->second == 0) sr->pending_exports.erase(it);
        }
        saturating_sub_atomic(sr->export_leases, 1U);
    }
}

void ReplicaRouter::observe_transfer(std::uint32_t src_slot, std::uint32_t dst_slot,
                                     std::size_t bytes, double elapsed_ms) {
    // Small transfers are dominated by fixed control/IPC-handle setup latency rather than link
    // bandwidth; feeding them into the link-bandwidth EWMA causes cold-start peer starvation.
    if (bytes < impl_->config.min_bw_sample_bytes || elapsed_ms <= 0.0) return;
    impl_->ensure_bw_capacity(std::max(src_slot, dst_slot));
    double prior = impl_->config.default_intra_clique_bw_bpms;
    if (const auto* snap = impl_->load_snapshot_tls()) {
        const ReplicaSnapshotEntry* src_e = nullptr;
        const ReplicaSnapshotEntry* dst_e = nullptr;
        for (const auto& r : snap->replicas) {
            if (r.slot_id == src_slot) src_e = &r;
            if (r.slot_id == dst_slot) dst_e = &r;
        }
        if (src_e && dst_e) {
            const bool same_clique =
                (src_e->endpoint.locality.node_id == dst_e->endpoint.locality.node_id) &&
                (src_e->endpoint.locality.clique_id == dst_e->endpoint.locality.clique_id);
            prior = same_clique ? impl_->config.default_intra_clique_bw_bpms
                                : impl_->config.default_inter_node_bw_bpms;
        }
    }
    const double raw_sample = static_cast<double>(bytes) / elapsed_ms;
    const double floor_bw   = prior * std::clamp(impl_->config.min_bw_prior_ratio, 0.01, 1.0);
    const double sample     = std::clamp(raw_sample, floor_bw, prior * 4.0);
    if (auto bw = impl_->bw_table.load(std::memory_order_acquire)) {
        bw->observe(src_slot, dst_slot, sample, impl_->config.ewma_bw_alpha, prior);
    }
}

RouteDecision ReplicaRouter::route(const RouteRequest& req) const {
    auto decision = choose_route(req);
    auto& c       = impl_->counters;
    if (decision.mode == RouteMode::Rejected) {
        auto& rejected = decision.reject_kind == RouteRejectKind::UnsupportedCapability
                             ? c.rejected_capability_total
                             : c.rejected_overload_total;
        rejected.fetch_add(1, std::memory_order_relaxed);
    } else {
        auto& routed = decision.mode == RouteMode::DirectUnified ? c.direct_unified_total
                                                                 : c.disaggregated_pd_total;
        routed.fetch_add(1, std::memory_order_relaxed);
        if (!req.prefix_keys.empty()) {
            const bool hit = decision.prefill_cached_blocks || decision.decode_cached_blocks;
            (hit ? c.prefix_route_hits_total : c.prefix_route_misses_total)
                .fetch_add(1, std::memory_order_relaxed);
        }
    }
    return decision;
}

RouteDecision ReplicaRouter::choose_route(const RouteRequest& req) const {
    const ClusterSnapshot* snap = impl_->load_snapshot_tls();
    if (!snap || snap->replicas.empty()) {
        if (req.require_exact_swa) {
            RouteDecision d;
            d.reject_kind   = RouteRejectKind::UnsupportedCapability;
            d.reject_reason = "No registered pool supports exact SWA";
            return d;
        }
        return RouteDecision{RouteMode::Rejected,      0, 0, {}, {}, 0, 0, 0.0,
                             "no registered instances"};
    }

    const std::size_t slot_limit = snap->max_slot;
    if (slot_limit == 0) {
        return RouteDecision{RouteMode::Rejected,      0, 0, {}, {}, 0, 0, 0.0,
                             "no active slots"};
    }

    // Reuse per-thread scratch buffers -> 0 steady-state heap allocations per route()!
    static thread_local RouteScratch sc;
    sc.prepare_slots(slot_limit);

    if (!req.prefix_keys.empty()) {
        impl_->prefix_index.score_prefix_keys(req.prefix_keys, sc.dev_hits, sc.host_hits,
                                              req.require_exact_swa);
    }
    if (!req.alt_prefix_keys.empty()) {
        impl_->prefix_index.score_prefix_keys(req.alt_prefix_keys, sc.dev_hits, sc.host_hits,
                                              req.require_exact_swa);
    }
    if (!req.media_hashes.empty()) {
        impl_->prefix_index.score_keys(req.media_hashes, sc.mm_hits, sc.mm_host_dummy);
    }

    const auto load_res = [&](std::uint32_t slot) noexcept {
        struct ResSnap {
            std::uint32_t prefill_active      = 0;
            std::uint64_t prefill_tokens      = 0;
            std::uint32_t decode_active       = 0;
            std::size_t decode_reserved_bytes = 0;
            std::size_t importing_bytes       = 0;
            std::uint32_t export_leases       = 0;
        } out{};
        if (const auto* sr = impl_->slot_res(slot)) {
            out.prefill_active        = sr->prefill_active.load(std::memory_order_relaxed);
            out.prefill_tokens        = sr->prefill_tokens.load(std::memory_order_relaxed);
            out.decode_active         = sr->decode_active.load(std::memory_order_relaxed);
            out.decode_reserved_bytes = sr->decode_reserved_bytes.load(std::memory_order_relaxed);
            out.importing_bytes       = sr->importing_bytes.load(std::memory_order_relaxed);
            out.export_leases         = sr->export_leases.load(std::memory_order_relaxed);
        }
        return out;
    };

    // Unified requests stay reserved through first token. A worker snapshot
    // can already include that work. Tagged PD reservations instead represent
    // dispatches not yet reflected in the reconciled snapshot.
    const auto prefill_load = [](const ReplicaSnapshotEntry& r, auto reported, auto reserved) {
        return r.endpoint.role == ServingRole::Unified ? std::max(reported, reserved)
                                                       : reported + reserved;
    };

    for (const auto& r : snap->replicas) {
        if (r.endpoint.coupled_ep_domain_id == 0 || !r.telemetry.healthy || r.telemetry.draining) {
            continue;
        }
        const auto rs            = load_res(r.slot_id);
        const std::uint32_t load = prefill_load(r, r.telemetry.active_requests, rs.prefill_active);
        auto [it, inserted]      = sc.domain_min_active.emplace(r.endpoint.coupled_ep_domain_id, load);
        if (!inserted) it->second = std::min(it->second, load);
    }

    const auto supports_request = [&](const DiscoveredEndpoint& ep) {
        return !req.require_exact_swa ||
               (req.supports_exact_swa &&
                req.pd_handoff_mode != model::PdHandoffMode::EncoderBridge &&
                ep.supports_exact_swa && ep.pd_handoff_mode != model::PdHandoffMode::EncoderBridge);
    };
    const auto matches_basics = [&](const ReplicaSnapshotEntry& r) -> bool {
        if (!supports_request(r.endpoint)) return false;
        if (!r.telemetry.healthy || r.telemetry.draining) return false;
        if (!req.model_id.empty() && !r.endpoint.model_id.empty() &&
            r.endpoint.model_id != req.model_id) {
            return false;
        }
        const auto effective_abi = [](const DiscoveredEndpoint& ep) noexcept {
            return (ep.logical_abi_fingerprint != Hash128{}) ? ep.logical_abi_fingerprint
                                                             : ep.kv_abi_fingerprint;
        };
        if (req.required_kv_abi.has_value()) {
            const Hash128 ep_abi = effective_abi(r.endpoint);
            if (ep_abi != Hash128{} && ep_abi != *req.required_kv_abi &&
                r.endpoint.kv_abi_fingerprint != *req.required_kv_abi) {
                return false;
            }
        }
        if (!req.required_length_pool.empty() && !r.endpoint.length_pool_tag.empty() &&
            r.endpoint.length_pool_tag != req.required_length_pool) {
            return false;
        }
        return true;
    };

    const double budget_scale = std::clamp(impl_->config.optimistic_budget_scale, 0.05, 1.0);

    const std::uint32_t total_blocks =
        req.block_tokens > 0 ? (req.prompt_tokens + req.block_tokens - 1U) / req.block_tokens : 0;

    const auto decode_kv_feasible = [&](const ReplicaSnapshotEntry& d,
                                        std::uint32_t d_cached_blocks) -> bool {
        if (d.telemetry.importing_count >= d.telemetry.max_concurrent_imports) return false;
        const auto rs = load_res(d.slot_id);
        const std::size_t raw_usable =
            d.telemetry.device_avail_bytes + d.telemetry.device_evictable_bytes +
            d.telemetry.host_avail_bytes;
        const std::size_t scaled =
            static_cast<std::size_t>(static_cast<double>(raw_usable) * budget_scale);
        const std::size_t avail =
            scaled > rs.decode_reserved_bytes ? (scaled - rs.decode_reserved_bytes) : 0;
        std::size_t need_kv = req.estimated_kv_bytes;
        if (d.endpoint.kv_bytes_per_block > 0 && total_blocks > 0) {
            const std::uint32_t uncached_b =
                total_blocks > d_cached_blocks ? (total_blocks - d_cached_blocks) : 0;
            need_kv = static_cast<std::size_t>(uncached_b) * d.endpoint.kv_bytes_per_block +
                      d.endpoint.state_bytes;
        }
        return avail >= need_kv;
    };

    const auto prefill_feasible = [&](const ReplicaSnapshotEntry& p,
                                      std::uint32_t p_cached_blocks) -> bool {
        const auto rs = load_res(p.slot_id);
        if (prefill_load(p, p.telemetry.active_requests, rs.prefill_active) >=
            p.telemetry.max_prefill_concurrency) {
            return false;
        }
        if (p.telemetry.active_export_leases + rs.export_leases >= p.telemetry.max_export_leases) {
            return false;
        }
        const std::size_t bpb =
            p.endpoint.kv_bytes_per_block > 0 ? p.endpoint.kv_bytes_per_block : req.bytes_per_kv_block;
        std::size_t need_kv = req.estimated_kv_bytes;
        if (bpb > 0 && total_blocks > 0) {
            const std::uint32_t uncached_b =
                total_blocks > p_cached_blocks ? (total_blocks - p_cached_blocks) : 0;
            need_kv = static_cast<std::size_t>(uncached_b) * bpb + p.endpoint.state_bytes;
        }
        if (need_kv > 0) {
            const std::size_t raw_usable =
                p.telemetry.device_avail_bytes + p.telemetry.device_evictable_bytes +
                p.telemetry.host_avail_bytes;
            const std::size_t scaled =
                static_cast<std::size_t>(static_cast<double>(raw_usable) * budget_scale);
            if (scaled < need_kv) return false;
        }
        return true;
    };

    double fallback_prefill_rate = impl_->config.prefill_ms_per_token;
    {
        SmallVector<double, 16> measured_rates;
        for (const auto& r : snap->replicas) {
            if (matches_basics(r) && r.telemetry.prefill_ms_per_token > 0.0) {
                measured_rates.push_back(r.telemetry.prefill_ms_per_token);
            }
        }
        if (!measured_rates.empty()) {
            const std::size_t mid = measured_rates.size() / 2U;
            std::nth_element(measured_rates.begin(),
                             measured_rates.begin() + static_cast<std::ptrdiff_t>(mid),
                             measured_rates.end());
            fallback_prefill_rate = measured_rates[mid];
        }
    }

    const auto prefill_cost = [&](const ReplicaSnapshotEntry& replica, std::uint32_t uncached,
                                  std::uint64_t reserved) {
        const auto& telemetry = replica.telemetry;
        const auto backlog    = prefill_load(replica, telemetry.queued_prefill_tokens, reserved);
        const double rate     = telemetry.prefill_ms_per_token > 0.0
                                    ? telemetry.prefill_ms_per_token
                                    : fallback_prefill_rate;
        return (static_cast<double>(backlog) + uncached) * rate;
    };

    const auto ep_skew_penalty = [&](const ReplicaSnapshotEntry& r) -> double {
        if (r.endpoint.coupled_ep_domain_id == 0) return 0.0;
        const auto it = sc.domain_min_active.find(r.endpoint.coupled_ep_domain_id);
        if (it == sc.domain_min_active.end()) return 0.0;
        const auto rs            = load_res(r.slot_id);
        const std::uint32_t load = prefill_load(r, r.telemetry.active_requests, rs.prefill_active);
        return load > it->second
                   ? static_cast<double>(load - it->second) * impl_->config.ep_skew_penalty_ms
                   : 0.0;
    };

    const std::optional<Hash128> last_key =
        req.prefix_keys.empty() ? std::nullopt : std::optional<Hash128>(req.prefix_keys.back());
    const std::uint64_t now_ns = last_key.has_value() ? steady_now_ns() : 0;

    auto is_excluded = [](std::span<const std::uint32_t> ex, std::uint32_t slot) noexcept {
        for (std::uint32_t s : ex) {
            if (s == slot) return true;
        }
        return false;
    };

    // 1. Evaluate DirectUnified candidates (adaptive bypass when ITL SLO is healthy).
    if (!req.fixed_prefill_slot.has_value())
    for (const auto& u : snap->replicas) {
        if (u.endpoint.role != ServingRole::Unified) continue;
        if (is_excluded(req.excluded_prefill_slots, u.slot_id) ||
            is_excluded(req.excluded_decode_slots, u.slot_id)) {
            continue;
        }
        if (!matches_basics(u)) continue;
        const std::uint32_t u_dev    = sc.dev_hits[u.slot_id];
        const std::uint32_t u_host   = sc.host_hits[u.slot_id];
        const std::uint32_t u_cached = u_dev + u_host;
        if (!decode_kv_feasible(u, u_cached)) continue;
        if (!prefill_feasible(u, u_cached)) continue;
        if (u.telemetry.decode_step_ms > impl_->config.decode_itl_slo_ms) continue;

        const auto rs = load_res(u.slot_id);
        const std::uint32_t cached_toks =
            std::min(req.prompt_tokens, u_cached * req.block_tokens);
        const std::uint32_t uncached = req.prompt_tokens - cached_toks;
        const std::uint32_t u_active =
            std::max({u.telemetry.active_requests, rs.prefill_active, rs.decode_active});
        const double cost =
            prefill_cost(u, uncached, rs.prefill_tokens) +
            static_cast<double>(u_host) * impl_->config.host_promote_ms_per_block +
            static_cast<double>(u_active) * impl_->config.decode_active_load_weight_ms +
            ep_skew_penalty(u);
        // Bonuses affect ranking only. Clamping the score would tie short cache misses with hits.
        double score = cost - impl_->config.unified_bypass_bonus_ms;
        if (sc.mm_hits[u.slot_id] > 0) score -= impl_->config.mm_hash_affinity_bonus_ms;

        RouteDecision dec;
        dec.mode                  = RouteMode::DirectUnified;
        dec.prefill_slot          = u.slot_id;
        dec.decode_slot           = u.slot_id;
        dec.prefill_instance_id   = u.endpoint.instance_id;
        dec.decode_instance_id    = u.endpoint.instance_id;
        dec.prefill_cached_blocks = u_cached;
        dec.decode_cached_blocks  = u_cached;
        dec.estimated_cost_ms     = cost;
        sc.candidates.push_back(RouteScratch::Candidate{std::move(dec), score});
    }

    // 2. Collect feasible Prefill & Decode candidates, apply locality-aware Top-K pruning, score P x D.
    for (const auto& r : snap->replicas) {
        if (req.fixed_prefill_slot.has_value() && r.slot_id == *req.fixed_prefill_slot) {
            if (!supports_request(r.endpoint)) continue;
            // Phase 2 Late-Bind: P already finished prefill; accept it purely for D transfer scoring!
            sc.prefill_cands.push_back(RouteScratch::PrefillCand{&r, 0U, 0.0});
            continue;
        }
        if (!matches_basics(r)) continue;
        if (r.endpoint.role == ServingRole::PrefillOnly) {
            if (req.fixed_prefill_slot.has_value()) continue;
            if (is_excluded(req.excluded_prefill_slots, r.slot_id)) continue;
            const std::uint32_t p_dev  = sc.dev_hits[r.slot_id];
            const std::uint32_t p_host = sc.host_hits[r.slot_id];
            std::uint32_t p_cached     = p_dev + p_host;
            const bool is_warming =
                last_key.has_value() && impl_->is_warming_on(*last_key, r.slot_id, now_ns);
            if (!req.require_exact_swa && is_warming && p_cached < req.prefix_keys.size()) {
                p_cached = static_cast<std::uint32_t>(req.prefix_keys.size());
            }
            if (!prefill_feasible(r, p_cached)) continue;

            const auto rs = load_res(r.slot_id);
            const std::uint32_t p_cached_toks =
                std::min(req.prompt_tokens, p_cached * req.block_tokens);
            const std::uint32_t p_uncached = req.prompt_tokens - p_cached_toks;
            double p_cost =
                prefill_cost(r, p_uncached, rs.prefill_tokens) +
                static_cast<double>(p_host) * impl_->config.host_promote_ms_per_block;
            if (sc.mm_hits[r.slot_id] > 0) {
                p_cost = std::max(0.0, p_cost - impl_->config.mm_hash_affinity_bonus_ms);
            }
            sc.prefill_cands.push_back(RouteScratch::PrefillCand{&r, p_cached, p_cost});
        } else if (r.endpoint.role == ServingRole::DecodeOnly) {
            if (is_excluded(req.excluded_decode_slots, r.slot_id)) continue;
            const std::uint32_t d_cached = sc.dev_hits[r.slot_id] + sc.host_hits[r.slot_id];
            if (!decode_kv_feasible(r, d_cached)) continue;
            const auto rs                = load_res(r.slot_id);
            const std::size_t imp_bytes  = r.telemetry.importing_bytes + rs.importing_bytes;
            const std::uint32_t d_active = std::max(r.telemetry.active_requests, rs.decode_active);
            const double d_itl_excess =
                std::max(0.0, r.telemetry.decode_step_ms - impl_->config.decode_itl_slo_ms);
            const double d_base =
                static_cast<double>(d_active) * impl_->config.decode_active_load_weight_ms +
                d_itl_excess + ep_skew_penalty(r) +
                static_cast<double>(imp_bytes) / impl_->config.default_intra_clique_bw_bpms;
            sc.decode_cands.push_back(RouteScratch::DecodeCand{&r, d_cached, imp_bytes, d_base});
        }
    }

    const std::size_t kp = std::max<std::size_t>(1, impl_->config.top_k_prefill);
    if (sc.prefill_cands.size() > kp) {
        std::nth_element(sc.prefill_cands.begin(), sc.prefill_cands.begin() + kp,
                         sc.prefill_cands.end(),
                         [](const RouteScratch::PrefillCand& a, const RouteScratch::PrefillCand& b) {
                             return a.base_cost_ms < b.base_cost_ms;
                         });
        sc.prefill_cands.resize(kp);
    }
    const std::size_t kd = std::max<std::size_t>(1, impl_->config.top_k_decode);
    if (sc.decode_cands.size() > kd) {
        for (const auto& pc : sc.prefill_cands) {
            sc.p_cliques.emplace_back(pc.entry->endpoint.locality.node_id,
                                      pc.entry->endpoint.locality.clique_id);
        }
        std::sort(sc.p_cliques.begin(), sc.p_cliques.end());
        sc.p_cliques.erase(std::unique(sc.p_cliques.begin(), sc.p_cliques.end()), sc.p_cliques.end());

        sc.picked.assign(sc.decode_cands.size(), false);
        for (const auto& clq : sc.p_cliques) {
            std::size_t best_idx = sc.decode_cands.size();
            for (std::size_t i = 0; i < sc.decode_cands.size(); ++i) {
                const auto& loc = sc.decode_cands[i].entry->endpoint.locality;
                if (loc.node_id == clq.first && loc.clique_id == clq.second) {
                    if (best_idx == sc.decode_cands.size() ||
                        sc.decode_cands[i].base_cost_ms < sc.decode_cands[best_idx].base_cost_ms) {
                        best_idx = i;
                    }
                }
            }
            if (best_idx < sc.decode_cands.size() && !sc.picked.test(best_idx)) {
                sc.picked.set(best_idx);
                sc.pruned_decode.push_back(sc.decode_cands[best_idx]);
            }
        }

        sc.decode_order.resize(sc.decode_cands.size());
        for (std::size_t i = 0; i < sc.decode_order.size(); ++i) sc.decode_order[i] = i;
        std::nth_element(sc.decode_order.begin(), sc.decode_order.begin() + kd,
                         sc.decode_order.end(), [&](std::size_t a, std::size_t b) {
                             return sc.decode_cands[a].base_cost_ms <
                                    sc.decode_cands[b].base_cost_ms;
                         });
        for (std::size_t k = 0; k < kd; ++k) {
            const std::size_t idx = sc.decode_order[k];
            if (!sc.picked.test(idx)) {
                sc.picked.set(idx);
                sc.pruned_decode.push_back(sc.decode_cands[idx]);
            }
        }
        sc.decode_cands.swap(sc.pruned_decode);
    }

    const auto bw_snap = impl_->bw_table.load(std::memory_order_acquire);
    for (const auto& pc : sc.prefill_cands) {
        const auto& p = *pc.entry;
        for (const auto& dc : sc.decode_cands) {
            const auto& d = *dc.entry;
            if (p.endpoint.pd_handoff_mode != d.endpoint.pd_handoff_mode) continue;
            const Hash128 p_abi = (p.endpoint.logical_abi_fingerprint != Hash128{})
                                      ? p.endpoint.logical_abi_fingerprint
                                      : p.endpoint.kv_abi_fingerprint;
            const Hash128 d_abi = (d.endpoint.logical_abi_fingerprint != Hash128{})
                                      ? d.endpoint.logical_abi_fingerprint
                                      : d.endpoint.kv_abi_fingerprint;
            if (p_abi != Hash128{} && d_abi != Hash128{} && p_abi != d_abi) {
                continue;
            }
            const std::uint32_t transfer_blocks =
                total_blocks > dc.cached_blocks ? (total_blocks - dc.cached_blocks) : 0;
            const std::size_t xfer_bpb = std::max(
                {p.endpoint.kv_bytes_per_block, d.endpoint.kv_bytes_per_block,
                 req.bytes_per_kv_block});
            const std::size_t xfer_state =
                std::max(p.endpoint.state_bytes, d.endpoint.state_bytes);
            const std::size_t transfer_bytes =
                xfer_bpb > 0
                    ? (static_cast<std::size_t>(transfer_blocks) * xfer_bpb + xfer_state)
                    : req.estimated_kv_bytes;

            const double bw_bpms = impl_->estimate_bw_bpms(bw_snap.get(), p, d);
            const double transfer_ms =
                (static_cast<double>(transfer_bytes) + static_cast<double>(dc.importing_bytes)) /
                bw_bpms;
            const bool same_clique =
                (p.endpoint.locality.node_id == d.endpoint.locality.node_id) &&
                (p.endpoint.locality.clique_id == d.endpoint.locality.clique_id);

            const auto d_rs              = load_res(d.slot_id);
            const std::uint32_t d_active = std::max(d.telemetry.active_requests, d_rs.decode_active);
            const double d_itl_excess =
                std::max(0.0, d.telemetry.decode_step_ms - impl_->config.decode_itl_slo_ms);
            const auto extra_tail =
                std::min(req.prompt_tokens, std::max({req.extra_decode_tail_tokens,
                                                      p.endpoint.extra_decode_tail_tokens,
                                                      d.endpoint.extra_decode_tail_tokens}));
            const double tail_ms = extra_tail ? prefill_cost(d, extra_tail, 0) : 0.0;
            const double total_cost = pc.base_cost_ms + tail_ms + impl_->config.pd_handoff_overhead_ms +
                                      transfer_ms +
                                      (same_clique ? 0.0 : impl_->config.cross_clique_penalty_ms) +
                                      static_cast<double>(d_active) *
                                          impl_->config.decode_active_load_weight_ms +
                                      d_itl_excess + ep_skew_penalty(d);

            RouteDecision dec;
            dec.mode                  = RouteMode::DisaggregatedPd;
            dec.prefill_slot          = p.slot_id;
            dec.decode_slot           = d.slot_id;
            dec.prefill_instance_id   = p.endpoint.instance_id;
            dec.decode_instance_id    = d.endpoint.instance_id;
            dec.prefill_cached_blocks = pc.cached_blocks;
            dec.decode_cached_blocks  = dc.cached_blocks;
            dec.estimated_cost_ms     = total_cost;
            sc.candidates.push_back(RouteScratch::Candidate{std::move(dec), total_cost});
        }
    }

    // Fallback for pure-Unified clusters when no P->D pair exists and decode_step_ms > decode_itl_slo_ms
    // (preserves strict SLO backoff to P->D whenever disaggregated pairs are available!).
    if (sc.candidates.empty() && !req.fixed_prefill_slot.has_value()) {
        for (const auto& u : snap->replicas) {
            if (u.endpoint.role != ServingRole::Unified) continue;
            if (is_excluded(req.excluded_prefill_slots, u.slot_id) ||
                is_excluded(req.excluded_decode_slots, u.slot_id)) {
                continue;
            }
            if (!matches_basics(u)) continue;
            const std::uint32_t u_dev    = sc.dev_hits[u.slot_id];
            const std::uint32_t u_host   = sc.host_hits[u.slot_id];
            const std::uint32_t u_cached = u_dev + u_host;
            if (!decode_kv_feasible(u, u_cached)) continue;
            if (!prefill_feasible(u, u_cached)) continue;
            const auto rs = load_res(u.slot_id);
            const std::uint32_t cached_toks =
                std::min(req.prompt_tokens, u_cached * req.block_tokens);
            const std::uint32_t uncached = req.prompt_tokens - cached_toks;
            const std::uint32_t u_active =
                std::max({u.telemetry.active_requests, rs.prefill_active, rs.decode_active});
            double cost =
                prefill_cost(u, uncached, rs.prefill_tokens) +
                static_cast<double>(u_host) * impl_->config.host_promote_ms_per_block +
                static_cast<double>(u_active) *
                    impl_->config.decode_active_load_weight_ms +
                u.telemetry.decode_step_ms + ep_skew_penalty(u);
            if (sc.mm_hits[u.slot_id] > 0) cost -= impl_->config.mm_hash_affinity_bonus_ms;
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
            sc.candidates.push_back(RouteScratch::Candidate{std::move(dec), cost});
        }
    }

    if (sc.candidates.empty()) {
        bool transient = false;
        const auto effective_abi = [](const DiscoveredEndpoint& ep) noexcept {
            return (ep.logical_abi_fingerprint != Hash128{}) ? ep.logical_abi_fingerprint
                                                             : ep.kv_abi_fingerprint;
        };
        if (!req.fixed_prefill_slot.has_value()) {
            for (const auto& u : snap->replicas) {
                if (u.endpoint.role != ServingRole::Unified) continue;
                if (is_excluded(req.excluded_prefill_slots, u.slot_id) ||
                    is_excluded(req.excluded_decode_slots, u.slot_id)) {
                    continue;
                }
                if (matches_basics(u)) {
                    transient = true;
                    break;
                }
            }
        }
        if (!transient) {
            for (const auto& p : snap->replicas) {
                const bool is_fixed =
                    req.fixed_prefill_slot.has_value() && p.slot_id == *req.fixed_prefill_slot;
                if (!is_fixed) {
                    if (req.fixed_prefill_slot.has_value()) continue;
                    if (p.endpoint.role != ServingRole::PrefillOnly) continue;
                    if (is_excluded(req.excluded_prefill_slots, p.slot_id)) continue;
                    if (!matches_basics(p)) continue;
                }
                if (!supports_request(p.endpoint)) continue;
                const Hash128 p_abi = effective_abi(p.endpoint);
                for (const auto& d : snap->replicas) {
                    if (d.endpoint.role != ServingRole::DecodeOnly) continue;
                    if (is_excluded(req.excluded_decode_slots, d.slot_id)) continue;
                    if (!matches_basics(d)) continue;
                    if (p.endpoint.pd_handoff_mode != d.endpoint.pd_handoff_mode) continue;
                    const Hash128 d_abi = effective_abi(d.endpoint);
                    if (p_abi != Hash128{} && d_abi != Hash128{} && p_abi != d_abi) continue;
                    transient = true;
                    break;
                }
                if (transient) break;
            }
        }
        if (req.require_exact_swa && !transient) {
            RouteDecision decision;
            decision.reject_kind   = RouteRejectKind::UnsupportedCapability;
            decision.reject_reason = "No compatible worker pool supports exact SWA";
            return decision;
        }
        return RouteDecision{RouteMode::Rejected,
                             0,
                             0,
                             {},
                             {},
                             0,
                             0,
                             0.0,
                             "no single feasible replica satisfies KV/concurrency/model gates",
                             transient};
    }

    std::ranges::sort(sc.candidates,
                      [](const RouteScratch::Candidate& a, const RouteScratch::Candidate& b) {
                          if (a.cost_ms != b.cost_ms) return a.cost_ms < b.cost_ms;
                          if (a.decision.prefill_slot != b.decision.prefill_slot) {
                              return a.decision.prefill_slot < b.decision.prefill_slot;
                          }
                          return a.decision.decode_slot < b.decision.decode_slot;
                      });

    const double best = sc.candidates.front().cost_ms;
    if (impl_->config.top2_random_tiebreak && sc.candidates.size() >= 2 &&
        sc.candidates[1].cost_ms <= best + std::max(0.0, best) * 0.05 + 0.01) {
        static thread_local std::mt19937_64 rng{std::random_device{}()};
        return sc.candidates[(rng() & 1U)].decision;
    }
    return sc.candidates.front().decision;
}

obs::RouterRoutingStats ReplicaRouter::routing_stats() const noexcept {
    const auto& c = impl_->counters;
    obs::RouterRoutingStats stats;
    stats.direct_unified_total        = c.direct_unified_total.load(std::memory_order_relaxed);
    stats.disaggregated_pd_total      = c.disaggregated_pd_total.load(std::memory_order_relaxed);
    stats.rejected_overload_total     = c.rejected_overload_total.load(std::memory_order_relaxed);
    stats.rejected_capability_total   = c.rejected_capability_total.load(std::memory_order_relaxed);
    stats.prefix_route_hits_total     = c.prefix_route_hits_total.load(std::memory_order_relaxed);
    stats.prefix_route_misses_total   = c.prefix_route_misses_total.load(std::memory_order_relaxed);
    stats.prefix_index_entries        = impl_->prefix_index.total_entries();
    stats.prefix_index_approx_entries = impl_->prefix_index.approx_only_entries();
    return stats;
}

std::vector<obs::PdBandwidthEntry> ReplicaRouter::bandwidth_matrix_snapshot() const {
    std::vector<obs::PdBandwidthEntry> entries;
    const auto snap = impl_->load_snapshot();
    const auto bw   = impl_->bw_table.load(std::memory_order_acquire);
    for (const auto& src : snap->replicas) {
        for (const auto& dst : snap->replicas) {
            const double bytes_per_ms = bw->load(src.slot_id, dst.slot_id);
            if (bytes_per_ms <= 0.0) continue;
            // Decimal Gbit/s = bytes/ms * 1000 ms/s * 8 bits/byte / 1e9 bits/Gbit.
            entries.push_back(
                {src.endpoint.instance_id, dst.endpoint.instance_id, bytes_per_ms * 8.e-6});
        }
    }
    return entries;
}

std::shared_ptr<const ClusterSnapshot> ReplicaRouter::snapshot() const {
    const auto base = impl_->load_snapshot();
    if (!base) return std::make_shared<const ClusterSnapshot>();
    auto enriched = std::make_shared<ClusterSnapshot>(*base);
    for (auto& e : enriched->replicas) {
        if (const auto* sr = impl_->slot_res(e.slot_id)) {
            e.router_prefill_active        = sr->prefill_active.load(std::memory_order_relaxed);
            e.router_prefill_tokens        = sr->prefill_tokens.load(std::memory_order_relaxed);
            e.router_decode_active         = sr->decode_active.load(std::memory_order_relaxed);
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
