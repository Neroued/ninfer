#include "ninfer/router/replica_router.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <stdexcept>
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

bool entry_all_zero(const PrefixBitmapEntry& e) noexcept {
    for (std::size_t i = 0; i < 4; ++i) {
        if (e.device_bits[i].load(std::memory_order_relaxed) != 0) return false;
        if (e.host_bits[i].load(std::memory_order_relaxed) != 0) return false;
    }
    return true;
}

} // namespace

// ---------- ShardedPrefixIndex (1,024 shards x 64B atomic bitmaps) ----------

struct ShardedPrefixIndex::Impl {
    struct Shard {
        mutable std::shared_mutex mu;
        std::unordered_map<Hash128, std::unique_ptr<PrefixBitmapEntry>, Hash128Hasher> map;
    };

    std::size_t max_per_shard = 16384;
    std::array<Shard, kPrefixIndexShards> shards;
    std::atomic<std::size_t> total_entries{0};

    explicit Impl(std::size_t cap) : max_per_shard(cap == 0 ? 1 : cap) {}
};

ShardedPrefixIndex::ShardedPrefixIndex(std::size_t max_entries_per_shard)
    : impl_(std::make_unique<Impl>(max_entries_per_shard)) {}

ShardedPrefixIndex::~ShardedPrefixIndex() = default;

void ShardedPrefixIndex::set_present(std::uint32_t slot_id, Hash128 key,
                                     context::StorageTier tier) {
    if (slot_id >= kMaxRouterSlots) return;
    auto& shard              = impl_->shards[shard_of(key)];
    const std::size_t word   = slot_id / 64U;
    const std::uint64_t mask = std::uint64_t{1} << (slot_id % 64U);

    // Fast path: shared lock + lock-free atomic fetch_or when key already exists!
    {
        std::shared_lock slk(shard.mu);
        const auto it = shard.map.find(key);
        if (it != shard.map.end()) {
            auto& bits = tier == context::StorageTier::Device ? it->second->device_bits
                                                              : it->second->host_bits;
            bits[word].fetch_or(mask, std::memory_order_relaxed);
            return;
        }
    }

    // Slow path: insert brand-new key under unique shard lock.
    std::unique_lock ulk(shard.mu);
    auto& ptr = shard.map[key];
    if (!ptr) {
        if (shard.map.size() > impl_->max_per_shard) {
            // Bounded RSS guard: drop one arbitrary non-key entry from this shard.
            for (auto it = shard.map.begin(); it != shard.map.end(); ++it) {
                if (it->first != key && it->second != nullptr) {
                    shard.map.erase(it);
                    impl_->total_entries.fetch_sub(1, std::memory_order_relaxed);
                    break;
                }
            }
        }
        ptr = std::make_unique<PrefixBitmapEntry>();
        impl_->total_entries.fetch_add(1, std::memory_order_relaxed);
    }
    auto& bits = tier == context::StorageTier::Device ? ptr->device_bits : ptr->host_bits;
    bits[word].fetch_or(mask, std::memory_order_relaxed);
}

void ShardedPrefixIndex::clear_present(std::uint32_t slot_id, Hash128 key,
                                       context::StorageTier tier) {
    if (slot_id >= kMaxRouterSlots) return;
    auto& shard              = impl_->shards[shard_of(key)];
    const std::size_t word   = slot_id / 64U;
    const std::uint64_t mask = ~(std::uint64_t{1} << (slot_id % 64U));

    bool maybe_empty = false;
    {
        std::shared_lock slk(shard.mu);
        const auto it = shard.map.find(key);
        if (it == shard.map.end()) return;
        auto& bits =
            tier == context::StorageTier::Device ? it->second->device_bits : it->second->host_bits;
        bits[word].fetch_and(mask, std::memory_order_relaxed);
        maybe_empty = entry_all_zero(*it->second);
    }

    if (maybe_empty) {
        std::unique_lock ulk(shard.mu);
        const auto it = shard.map.find(key);
        if (it != shard.map.end() && entry_all_zero(*it->second)) {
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

void ShardedPrefixIndex::clear_slot(std::uint32_t slot_id) {
    if (slot_id >= kMaxRouterSlots) return;
    const std::size_t word   = slot_id / 64U;
    const std::uint64_t mask = ~(std::uint64_t{1} << (slot_id % 64U));
    for (auto& shard : impl_->shards) {
        std::unique_lock ulk(shard.mu);
        for (auto it = shard.map.begin(); it != shard.map.end();) {
            it->second->device_bits[word].fetch_and(mask, std::memory_order_relaxed);
            it->second->host_bits[word].fetch_and(mask, std::memory_order_relaxed);
            if (entry_all_zero(*it->second)) {
                it = shard.map.erase(it);
                impl_->total_entries.fetch_sub(1, std::memory_order_relaxed);
            } else {
                ++it;
            }
        }
    }
}

void ShardedPrefixIndex::score_keys(std::span<const Hash128> keys,
                                    std::span<std::uint32_t> device_hits,
                                    std::span<std::uint32_t> host_hits) const {
    const std::size_t limit = std::min(device_hits.size(), host_hits.size());
    if (keys.empty() || limit == 0) return;

    for (const Hash128& key : keys) {
        const auto& shard = impl_->shards[shard_of(key)];
        std::array<std::uint64_t, 4> d_words{};
        std::array<std::uint64_t, 4> h_words{};
        {
            std::shared_lock slk(shard.mu);
            const auto it = shard.map.find(key);
            if (it == shard.map.end()) continue;
            for (std::size_t w = 0; w < 4; ++w) {
                d_words[w] = it->second->device_bits[w].load(std::memory_order_relaxed);
                h_words[w] = it->second->host_bits[w].load(std::memory_order_relaxed);
            }
        }
        for (std::size_t w = 0; w < 4; ++w) {
            std::uint64_t dw = d_words[w];
            while (dw != 0) {
                const unsigned bit    = static_cast<unsigned>(__builtin_ctzll(dw));
                const std::size_t sid = w * 64U + bit;
                if (sid < limit) ++device_hits[sid];
                dw &= (dw - 1U);
            }
            // Only count Host hit when Device doesn't already hold that block.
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
        removed      = n > 0;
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
    ReplicaRouterConfig config;
    ShardedPrefixIndex prefix_index;

    mutable std::mutex write_mu;
    std::uint64_t revision = 0;
    std::array<bool, kMaxRouterSlots> slot_used{};
    std::unordered_map<std::string, std::uint32_t> id_to_slot;
    std::unordered_map<std::uint32_t, ReplicaSnapshotEntry> entries;

    // Warming dedup: prefix_key -> (slot_id -> active warming refcount).
    mutable std::mutex warm_mu;
    std::unordered_map<Hash128, std::map<std::uint32_t, std::uint32_t>, Hash128Hasher> warming;

    // Learned EWMA bandwidth (bytes/ms) per (src_slot, dst_slot).
    mutable std::mutex bw_mu;
    std::map<std::pair<std::uint32_t, std::uint32_t>, double> pair_bw;

    // Atomic RCU pointer to < 16 KB ClusterSnapshot.
    mutable std::mutex snap_mu;
    std::shared_ptr<const ClusterSnapshot> current_snap;

    explicit Impl(ReplicaRouterConfig cfg)
        : config(cfg), prefix_index(cfg.max_prefix_entries_per_shard),
          current_snap(std::make_shared<const ClusterSnapshot>()) {}

    void publish_locked() {
        auto snap      = std::make_shared<ClusterSnapshot>();
        snap->revision = ++revision;
        snap->replicas.reserve(entries.size());
        for (const auto& [slot, e] : entries) {
            (void)slot;
            snap->replicas.push_back(e);
        }
        std::ranges::sort(snap->replicas,
                          [](const ReplicaSnapshotEntry& a, const ReplicaSnapshotEntry& b) {
                              return a.slot_id < b.slot_id;
                          });
        std::lock_guard lk(snap_mu);
        current_snap = std::move(snap);
    }

    std::shared_ptr<const ClusterSnapshot> load_snapshot() const noexcept {
        std::lock_guard lk(snap_mu);
        return current_snap;
    }

    double estimate_bw_bpms(const ReplicaSnapshotEntry& src,
                            const ReplicaSnapshotEntry& dst) const {
        {
            std::lock_guard lk(bw_mu);
            const auto it = pair_bw.find({src.slot_id, dst.slot_id});
            if (it != pair_bw.end() && it->second > 1.0) return it->second;
        }
        const bool same_clique =
            (src.endpoint.locality.node_id == dst.endpoint.locality.node_id) &&
            (src.endpoint.locality.clique_id == dst.endpoint.locality.clique_id);
        return same_clique ? config.default_intra_clique_bw_bpms
                           : config.default_inter_node_bw_bpms;
    }

    bool is_warming_on(Hash128 key, std::uint32_t slot_id) const {
        std::lock_guard lk(warm_mu);
        const auto it = warming.find(key);
        if (it == warming.end()) return false;
        const auto sit = it->second.find(slot_id);
        return sit != it->second.end() && sit->second > 0;
    }
};

ReplicaRouter::ReplicaRouter(ReplicaRouterConfig config) : impl_(std::make_unique<Impl>(config)) {}

ReplicaRouter::~ReplicaRouter() = default;

std::uint32_t ReplicaRouter::register_instance(DiscoveredEndpoint ep, ReplicaTelemetry initial) {
    if (ep.instance_id.empty()) {
        throw std::invalid_argument("ReplicaRouter::register_instance empty instance_id");
    }
    std::lock_guard lk(impl_->write_mu);
    if (const auto it = impl_->id_to_slot.find(ep.instance_id); it != impl_->id_to_slot.end()) {
        const std::uint32_t slot       = it->second;
        impl_->entries[slot].endpoint  = std::move(ep);
        impl_->entries[slot].telemetry = initial;
        impl_->publish_locked();
        return slot;
    }

    std::uint32_t free_slot = kMaxRouterSlots;
    for (std::uint32_t i = 0; i < kMaxRouterSlots; ++i) {
        if (!impl_->slot_used[i]) {
            free_slot = i;
            break;
        }
    }
    if (free_slot == kMaxRouterSlots) {
        throw std::runtime_error("ReplicaRouter max 256 instance slots exceeded");
    }

    impl_->slot_used[free_slot]       = true;
    impl_->id_to_slot[ep.instance_id] = free_slot;
    ReplicaSnapshotEntry entry;
    entry.slot_id   = free_slot;
    entry.endpoint  = std::move(ep);
    entry.telemetry = initial;
    impl_->entries.emplace(free_slot, std::move(entry));
    impl_->publish_locked();
    return free_slot;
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
    std::uint32_t removed_slot = kMaxRouterSlots;
    {
        std::lock_guard lk(impl_->write_mu);
        const auto it = impl_->id_to_slot.find(std::string(instance_id));
        if (it == impl_->id_to_slot.end()) return false;
        removed_slot = it->second;
        impl_->id_to_slot.erase(it);
        impl_->entries.erase(removed_slot);
        impl_->slot_used[removed_slot] = false;
        impl_->publish_locked();
    }
    impl_->prefix_index.clear_slot(removed_slot);
    return true;
}

void ReplicaRouter::reserve_prefill(std::uint32_t slot_id, std::uint32_t tokens,
                                    std::optional<Hash128> warming_key) {
    {
        std::lock_guard lk(impl_->write_mu);
        if (auto it = impl_->entries.find(slot_id); it != impl_->entries.end()) {
            ++it->second.router_prefill_active;
            it->second.router_prefill_tokens += tokens;
            impl_->publish_locked();
        }
    }
    if (warming_key.has_value()) {
        std::lock_guard lk(impl_->warm_mu);
        ++impl_->warming[*warming_key][slot_id];
    }
}

void ReplicaRouter::release_prefill(std::uint32_t slot_id, std::uint32_t tokens,
                                    std::optional<Hash128> warming_key) {
    {
        std::lock_guard lk(impl_->write_mu);
        if (auto it = impl_->entries.find(slot_id); it != impl_->entries.end()) {
            if (it->second.router_prefill_active > 0) --it->second.router_prefill_active;
            it->second.router_prefill_tokens = it->second.router_prefill_tokens >= tokens
                                                   ? it->second.router_prefill_tokens - tokens
                                                   : 0;
            impl_->publish_locked();
        }
    }
    if (warming_key.has_value()) {
        std::lock_guard lk(impl_->warm_mu);
        if (auto wit = impl_->warming.find(*warming_key); wit != impl_->warming.end()) {
            if (auto sit = wit->second.find(slot_id); sit != wit->second.end()) {
                if (sit->second <= 1) {
                    wit->second.erase(sit);
                } else {
                    --sit->second;
                }
            }
            if (wit->second.empty()) impl_->warming.erase(wit);
        }
    }
}

void ReplicaRouter::reserve_decode(std::uint32_t slot_id, std::size_t kv_bytes,
                                   std::size_t importing_bytes) {
    std::lock_guard lk(impl_->write_mu);
    if (auto it = impl_->entries.find(slot_id); it != impl_->entries.end()) {
        it->second.router_decode_reserved_bytes += kv_bytes;
        it->second.router_importing_bytes += importing_bytes;
        impl_->publish_locked();
    }
}

void ReplicaRouter::finish_decode_import(std::uint32_t slot_id, std::size_t importing_bytes) {
    std::lock_guard lk(impl_->write_mu);
    if (auto it = impl_->entries.find(slot_id); it != impl_->entries.end()) {
        it->second.router_importing_bytes =
            it->second.router_importing_bytes >= importing_bytes
                ? it->second.router_importing_bytes - importing_bytes
                : 0;
        impl_->publish_locked();
    }
}

void ReplicaRouter::release_decode(std::uint32_t slot_id, std::size_t kv_bytes) {
    std::lock_guard lk(impl_->write_mu);
    if (auto it = impl_->entries.find(slot_id); it != impl_->entries.end()) {
        it->second.router_decode_reserved_bytes =
            it->second.router_decode_reserved_bytes >= kv_bytes
                ? it->second.router_decode_reserved_bytes - kv_bytes
                : 0;
        impl_->publish_locked();
    }
}

void ReplicaRouter::reserve_export_lease(std::uint32_t prefill_slot) {
    std::lock_guard lk(impl_->write_mu);
    if (auto it = impl_->entries.find(prefill_slot); it != impl_->entries.end()) {
        ++it->second.router_leases;
        impl_->publish_locked();
    }
}

void ReplicaRouter::release_export_lease(std::uint32_t prefill_slot) {
    std::lock_guard lk(impl_->write_mu);
    if (auto it = impl_->entries.find(prefill_slot); it != impl_->entries.end()) {
        if (it->second.router_leases > 0) --it->second.router_leases;
        impl_->publish_locked();
    }
}

void ReplicaRouter::observe_transfer(std::uint32_t src_slot, std::uint32_t dst_slot,
                                     std::size_t bytes, double elapsed_ms) {
    if (bytes == 0 || elapsed_ms <= 0.0) return;
    const double sample = static_cast<double>(bytes) / elapsed_ms;
    std::lock_guard lk(impl_->bw_mu);
    auto& slot = impl_->pair_bw[{src_slot, dst_slot}];
    if (slot <= 0.0) {
        slot = sample;
    } else {
        slot = impl_->config.ewma_bw_alpha * sample + (1.0 - impl_->config.ewma_bw_alpha) * slot;
    }
}

RouteDecision ReplicaRouter::route(const RouteRequest& req) const {
    const auto snap = impl_->load_snapshot();
    if (!snap || snap->replicas.empty()) {
        return RouteDecision{RouteMode::Rejected,      0, 0, {}, {}, 0, 0, 0.0,
                             "no registered instances"};
    }

    // Score prefix and multimodal hash hits from 1,024-shard atomic bitmap.
    std::array<std::uint32_t, kMaxRouterSlots> dev_hits{};
    std::array<std::uint32_t, kMaxRouterSlots> host_hits{};
    std::array<std::uint32_t, kMaxRouterSlots> mm_hits{};
    std::array<std::uint32_t, kMaxRouterSlots> mm_host_dummy{};

    impl_->prefix_index.score_keys(req.prefix_keys, dev_hits, host_hits);
    if (!req.media_hashes.empty()) {
        impl_->prefix_index.score_keys(req.media_hashes, mm_hits, mm_host_dummy);
    }

    // Track per-coupled-domain minimum active load for EP skew penalty.
    std::unordered_map<std::uint32_t, std::uint32_t> domain_min_active;
    for (const auto& r : snap->replicas) {
        if (r.endpoint.coupled_ep_domain_id == 0 || !r.telemetry.healthy || r.telemetry.draining) {
            continue;
        }
        const std::uint32_t load = r.telemetry.active_requests + r.router_prefill_active;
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

    // Single-instance feasible tiered KV gate (never aggregates across replicas!).
    const auto decode_kv_feasible = [&](const ReplicaSnapshotEntry& d) -> bool {
        if (d.telemetry.importing_count >= d.telemetry.max_concurrent_imports) return false;
        const std::size_t raw_usable =
            d.telemetry.device_avail_bytes +
            (d.telemetry.supports_sparse_demand ? d.telemetry.host_avail_bytes : 0);
        const std::size_t scaled =
            static_cast<std::size_t>(static_cast<double>(raw_usable) *
                                     std::clamp(impl_->config.optimistic_budget_scale, 0.05, 1.0));
        const std::size_t avail =
            scaled > d.router_decode_reserved_bytes ? (scaled - d.router_decode_reserved_bytes) : 0;
        return avail >= req.estimated_kv_bytes;
    };

    const auto prefill_feasible = [&](const ReplicaSnapshotEntry& p) -> bool {
        if (p.telemetry.active_requests + p.router_prefill_active >=
            p.telemetry.max_prefill_concurrency) {
            return false;
        }
        if (p.telemetry.active_export_leases + p.router_leases >= p.telemetry.max_export_leases) {
            return false;
        }
        return true;
    };

    const auto ep_skew_penalty = [&](const ReplicaSnapshotEntry& r) -> double {
        if (r.endpoint.coupled_ep_domain_id == 0) return 0.0;
        const auto it = domain_min_active.find(r.endpoint.coupled_ep_domain_id);
        if (it == domain_min_active.end()) return 0.0;
        const std::uint32_t load = r.telemetry.active_requests + r.router_prefill_active;
        return load > it->second ? static_cast<double>(load - it->second) *
                                       impl_->config.coupled_ep_skew_penalty_ms
                                 : 0.0;
    };

    const std::optional<Hash128> last_key =
        req.prefix_keys.empty() ? std::nullopt : std::optional<Hash128>(req.prefix_keys.back());

    struct Candidate {
        RouteDecision decision;
        double cost_ms = std::numeric_limits<double>::infinity();
    };

    std::vector<Candidate> candidates;

    // 1. Evaluate DirectUnified candidates (guarded by single-instance KV + Decode ITL SLO!).
    for (const auto& u : snap->replicas) {
        if (u.endpoint.role != engine::ServingRole::Unified) continue;
        if (!matches_basics(u) || !decode_kv_feasible(u)) continue;
        // ITL SLO guard: protect hot Unified decode from long Prefill interference when P+D exists.
        const bool itl_hot = impl_->config.decode_itl_slo_ms > 0.0 &&
                             u.telemetry.decode_step_ms > impl_->config.decode_itl_slo_ms;

        const std::uint32_t cached_dev  = dev_hits[u.slot_id];
        const std::uint32_t cached_host = host_hits[u.slot_id];
        const std::uint32_t cached_toks =
            std::min(req.prompt_tokens, (cached_dev + cached_host) * req.block_tokens);
        const std::uint32_t uncached = req.prompt_tokens - cached_toks;

        double cost =
            static_cast<double>(uncached) * impl_->config.prefill_ms_per_token +
            static_cast<double>(u.telemetry.queued_prefill_tokens + u.router_prefill_tokens) *
                impl_->config.prefill_ms_per_token +
            static_cast<double>(cached_host) * impl_->config.host_promote_ms_per_block +
            static_cast<double>(u.telemetry.active_requests) *
                impl_->config.decode_active_load_weight_ms +
            ep_skew_penalty(u);
        if (mm_hits[u.slot_id] > 0)
            cost = std::max(0.0, cost - impl_->config.mm_hash_affinity_bonus_ms);
        if (itl_hot) cost += 1000.0; // Strongly prefer P->D offload when ITL is above SLO!

        RouteDecision dec;
        dec.mode                  = RouteMode::DirectUnified;
        dec.prefill_slot          = u.slot_id;
        dec.decode_slot           = u.slot_id;
        dec.prefill_instance_id   = u.endpoint.instance_id;
        dec.decode_instance_id    = u.endpoint.instance_id;
        dec.prefill_cached_blocks = cached_dev + cached_host;
        dec.decode_cached_blocks  = cached_dev + cached_host;
        dec.estimated_cost_ms     = cost;
        candidates.push_back(Candidate{std::move(dec), cost});
    }

    // 2. Evaluate Disaggregated (Prefill, Decode) pairs with joint cost + importing_bytes +
    // Locality.
    for (const auto& p : snap->replicas) {
        if (p.endpoint.role != engine::ServingRole::PrefillOnly) continue;
        if (!matches_basics(p) || !prefill_feasible(p)) continue;

        const std::uint32_t p_dev     = dev_hits[p.slot_id];
        const std::uint32_t p_host    = host_hits[p.slot_id];
        std::uint32_t p_cached_blocks = p_dev + p_host;
        // Warming deduplication: if the exact prefix is already warming on slot p, credit it!
        const bool is_warming = last_key.has_value() && impl_->is_warming_on(*last_key, p.slot_id);
        if (is_warming && p_cached_blocks < req.prefix_keys.size()) {
            p_cached_blocks = static_cast<std::uint32_t>(req.prefix_keys.size());
        }
        const std::uint32_t p_cached_toks =
            std::min(req.prompt_tokens, p_cached_blocks * req.block_tokens);
        const std::uint32_t p_uncached = req.prompt_tokens - p_cached_toks;

        double p_cost =
            static_cast<double>(p_uncached) * impl_->config.prefill_ms_per_token +
            static_cast<double>(p.telemetry.queued_prefill_tokens + p.router_prefill_tokens) *
                impl_->config.prefill_ms_per_token +
            static_cast<double>(p_host) * impl_->config.host_promote_ms_per_block;
        if (mm_hits[p.slot_id] > 0) {
            p_cost = std::max(0.0, p_cost - impl_->config.mm_hash_affinity_bonus_ms);
        }

        for (const auto& d : snap->replicas) {
            if (d.endpoint.role != engine::ServingRole::DecodeOnly) continue;
            if (!matches_basics(d) || !decode_kv_feasible(d)) continue;

            const std::uint32_t d_cached = dev_hits[d.slot_id] + host_hits[d.slot_id];
            const std::uint32_t total_blocks =
                req.block_tokens > 0
                    ? (req.prompt_tokens + req.block_tokens - 1U) / req.block_tokens
                    : 0;
            const std::uint32_t transfer_blocks =
                total_blocks > d_cached ? (total_blocks - d_cached) : 0;
            const std::size_t transfer_bytes =
                req.bytes_per_kv_block > 0
                    ? static_cast<std::size_t>(transfer_blocks) * req.bytes_per_kv_block
                    : req.estimated_kv_bytes;

            const double bw_bpms = impl_->estimate_bw_bpms(p, d);
            const double queued_import_bytes =
                static_cast<double>(d.telemetry.importing_bytes + d.router_importing_bytes);
            const double transfer_ms =
                (static_cast<double>(transfer_bytes) + queued_import_bytes) / bw_bpms;

            const bool same_clique =
                (p.endpoint.locality.node_id == d.endpoint.locality.node_id) &&
                (p.endpoint.locality.clique_id == d.endpoint.locality.clique_id);

            double total_cost = p_cost + impl_->config.pd_handoff_overhead_ms + transfer_ms +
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
            dec.prefill_cached_blocks = p_cached_blocks;
            dec.decode_cached_blocks  = d_cached;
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

std::shared_ptr<const ClusterSnapshot> ReplicaRouter::snapshot() const noexcept {
    return impl_->load_snapshot();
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
