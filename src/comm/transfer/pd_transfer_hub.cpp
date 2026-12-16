#include "ninfer/comm/transfer.h"
#include "comm/transfer/staging_pool.h"
#if NINFER_HAS_GPU
#    include "ninfer/core/device.h"
#endif
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/log.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::comm {
namespace {

TransferPeerKey for_tier(TransferPeerKey peer, context::StorageTier tier) {
    peer.tier = tier;
    return peer;
}

constexpr std::uint32_t kHubOfferMagic  = 0x4E50444FU; // "NPDO"
constexpr std::uint32_t kHubAnswerMagic = 0x4E504441U; // "NPDA"
constexpr std::uint32_t kHubWireVersion = 1U;

struct BinW {
    std::vector<std::byte> buf;

    void u8(std::uint8_t v) { buf.push_back(static_cast<std::byte>(v)); }

    void u32(std::uint32_t v) {
        const std::size_t off = buf.size();
        buf.resize(off + 4U);
        std::memcpy(buf.data() + off, &v, 4U);
    }

    void u64(std::uint64_t v) {
        const std::size_t off = buf.size();
        buf.resize(off + 8U);
        std::memcpy(buf.data() + off, &v, 8U);
    }

    void str(std::string_view s) {
        u32(static_cast<std::uint32_t>(s.size()));
        const std::size_t off = buf.size();
        buf.resize(off + s.size());
        if (!s.empty()) { std::memcpy(buf.data() + off, s.data(), s.size()); }
    }

    void blob(std::span<const std::byte> b) {
        u32(static_cast<std::uint32_t>(b.size()));
        const std::size_t off = buf.size();
        buf.resize(off + b.size());
        if (!b.empty()) { std::memcpy(buf.data() + off, b.data(), b.size()); }
    }
};

struct BinR {
    std::span<const std::byte> data;
    std::size_t pos = 0;

    void need(std::size_t n) const {
        if (n > data.size() - pos) {
            throw std::runtime_error("PdTransferHub wire payload truncated");
        }
    }

    std::uint8_t u8() {
        need(1U);
        return static_cast<std::uint8_t>(data[pos++]);
    }

    std::uint32_t u32() {
        need(4U);
        std::uint32_t v = 0;
        std::memcpy(&v, data.data() + pos, 4U);
        pos += 4U;
        return v;
    }

    std::uint64_t u64() {
        need(8U);
        std::uint64_t v = 0;
        std::memcpy(&v, data.data() + pos, 8U);
        pos += 8U;
        return v;
    }

    std::string str() {
        const auto n = u32();
        need(n);
        std::string s(reinterpret_cast<const char*>(data.data() + pos), n);
        pos += n;
        return s;
    }

    std::vector<std::byte> blob() {
        const auto n = u32();
        need(n);
        std::vector<std::byte> b(data.begin() + static_cast<std::ptrdiff_t>(pos),
                                 data.begin() + static_cast<std::ptrdiff_t>(pos + n));
        pos += n;
        return b;
    }
};

bool is_auto_list(const std::vector<std::string>& v) {
    return v.empty() || (v.size() == 1U && v[0] == "auto");
}

std::vector<std::string> default_auto_order(bool intra_node) {
    if (intra_node) { return {"direct_ipc", "rdma_gdr", "rdma_staged", "tcp"}; }
    return {"rdma_gdr", "rdma_staged", "tcp"};
}

// Encodes backend_idx (upper 8 bits) + backend_ticket (lower 56 bits) for O(1) dispatch.
TransferTicket pack_hub_ticket(std::size_t backend_idx, TransferTicket raw) noexcept {
    constexpr std::uint64_t kLowMask = (std::uint64_t{1} << 56U) - 1U;
    return TransferTicket{(static_cast<std::uint64_t>(backend_idx & 0xFFU) << 56U) |
                          (raw.id & kLowMask)};
}

std::pair<std::size_t, TransferTicket> unpack_hub_ticket(TransferTicket t) noexcept {
    constexpr std::uint64_t kLowMask = (std::uint64_t{1} << 56U) - 1U;
    return {static_cast<std::size_t>(t.id >> 56U), TransferTicket{t.id & kLowMask}};
}

} // namespace

struct PdTransferHub::Impl {
    struct BackendSlot {
        std::string name;
        std::unique_ptr<TransferBackend> backend;
        TransferWindowHandle dev_window{};
        TransferWindowHandle host_window{};
    };

    struct PeerTierKey {
        TransferPeerKey peer{};
        context::StorageTier tier                  = context::StorageTier::Device;
        auto operator<=>(const PeerTierKey&) const = default;
    };

    PdTransferConfig cfg;
    LocalHostIdentity host_id;
    bool explicit_mode = false;
    std::vector<std::string> intra_order;
    std::vector<std::string> inter_order;

    mutable std::mutex mu;
    std::unique_ptr<PdStagingPool> pool;
    bool prepared    = false;
    bool require_gdr = false;
    // Published once at startup. Window teardown requires quiesced users.
    std::vector<BackendSlot> slots;
    std::map<PeerTierKey, std::size_t> peer_backend_idx;
    std::map<PeerTierKey, std::vector<std::size_t>> pending_offer_backends;
    Hash128 registered_abi{};

    explicit Impl(PdTransferConfig c) : cfg(std::move(c)), host_id(query_local_host_identity()) {
        const bool any_explicit = !is_auto_list(cfg.transfer_backends) ||
                                  !is_auto_list(cfg.intra_node_backends) ||
                                  !is_auto_list(cfg.inter_node_backends);
        explicit_mode = any_explicit;

        if (!is_auto_list(cfg.intra_node_backends)) {
            intra_order = cfg.intra_node_backends;
        } else if (!is_auto_list(cfg.transfer_backends)) {
            intra_order = cfg.transfer_backends;
        } else {
            intra_order = default_auto_order(/*intra_node=*/true);
        }

        if (!is_auto_list(cfg.inter_node_backends)) {
            inter_order = cfg.inter_node_backends;
        } else if (!is_auto_list(cfg.transfer_backends)) {
            inter_order = cfg.transfer_backends;
        } else {
            inter_order = default_auto_order(/*intra_node=*/false);
        }

        auto& reg = TransferBackendRegistry::instance();
        std::vector<std::string> wanted;
        auto add_unique = [&](const std::vector<std::string>& list) {
            for (const auto& name : list) {
                if (std::find(wanted.begin(), wanted.end(), name) == wanted.end()) {
                    wanted.push_back(name);
                }
            }
        };
        add_unique(intra_order);
        add_unique(inter_order);

        for (const auto& name : wanted) {
            auto plugin = reg.find(name);
            if (!plugin) {
                const auto requested = [&](const auto& names) {
                    return std::find(names.begin(), names.end(), name) != names.end();
                };
                if (requested(cfg.transfer_backends) || requested(cfg.intra_node_backends) ||
                    requested(cfg.inter_node_backends)) {
                    throw std::invalid_argument("PdTransferHub: requested transfer backend '" +
                                                name + "' is not available on this target");
                }
                continue;
            }
            auto backend = plugin->create();
            backend->configure(cfg);
            slots.push_back(BackendSlot{name, std::move(backend), {}, {}});
        }

        if (slots.empty()) {
            throw std::runtime_error(
                "PdTransferHub: no transfer backends available on this target");
        }
    }

    ~Impl() { unregister_arenas_locked(); }

    void unregister_arenas_locked() noexcept {
        for (auto& s : slots) {
            if (s.dev_window) {
                s.backend->unregister_arena(s.dev_window);
                s.dev_window = {};
            }
            if (s.host_window) {
                s.backend->unregister_arena(s.host_window);
                s.host_window = {};
            }
        }
        peer_backend_idx.clear();
        pending_offer_backends.clear();
    }

    TransferWindowHandle window_of(const BackendSlot& s, context::StorageTier tier) const noexcept {
        return (tier == context::StorageTier::Device) ? s.dev_window : s.host_window;
    }

    std::size_t find_slot_by_name(std::string_view name) const noexcept {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].name == name) { return i; }
        }
        return slots.size();
    }
};

PdTransferHub::PdTransferHub(PdTransferConfig config)
    : impl_(std::make_unique<Impl>(std::move(config))) {}

PdTransferHub::~PdTransferHub() = default;

void PdTransferHub::prepare_pools(int device_id) {
    if (impl_->prepared) return;
    const auto& cfg = impl_->cfg;
    if (!cfg.max_inflight_ipc_transfers || !cfg.rdma_shared_cq_entries ||
        !cfg.rdma_max_inflight_per_peer) {
        throw std::invalid_argument("invalid PD concurrency or credit limit");
    }
    const auto named = [](const auto& names) {
        return std::find(names.begin(), names.end(), "rdma_gdr") != names.end();
    };
    impl_->require_gdr = named(cfg.transfer_backends) || named(cfg.intra_node_backends) ||
                         named(cfg.inter_node_backends);
    bool staging = false;
    for (const auto& s : impl_->slots) { staging |= s.name == "tcp" || s.name == "rdma_staged"; }
    if (staging) {
#if NINFER_HAS_GPU
        const bool uma = device_memory_snapshot(device_id).shared_physical_memory;
#else
        constexpr bool uma = false;
#endif
        impl_->pool = std::make_unique<PdStagingPool>(cfg, device_id, uma);
    }
    bool uses_staging = false;
    for (const auto& s : impl_->slots) {
        s.backend->prepare_pools(device_id, impl_->pool.get());
        uses_staging |=
            s.name == "tcp" || (s.name == "rdma_staged" && s.backend->reserved_host_bytes());
    }
    if (!uses_staging) impl_->pool.reset();
    impl_->prepared = true;
}

std::size_t PdTransferHub::reserved_host_bytes() const noexcept {
    std::size_t total = impl_->pool ? impl_->pool->bytes() : 0;
    for (const auto& s : impl_->slots) total += s.backend->reserved_host_bytes();
    return total;
}

void PdTransferHub::register_arenas(MemorySpan device_arena, MemorySpan host_arena,
                                    Hash128 logical_abi) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    prepare_pools(std::max({0, device_arena.device_id, host_arena.device_id}));
    impl_->unregister_arenas_locked();
    impl_->registered_abi = logical_abi;

    std::size_t dev_ok  = 0;
    std::size_t host_ok = 0;
    std::string last_err;

    for (auto& s : impl_->slots) {
        if (!device_arena.empty()) {
            try {
                s.dev_window = s.backend->register_arena(device_arena, logical_abi);
                ++dev_ok;
            } catch (const ArenaUnsupported& e) {
                if (impl_->require_gdr && s.name == "rdma_gdr") throw;
                last_err = s.name + ": " + e.what();
                log::debug("comm",
                           "PD backend '" + s.name + "' declined device arena (" + e.what() + ")");
            } catch (const std::exception& e) {
                last_err = s.name + ": " + e.what();
                if (impl_->explicit_mode) {
                    log::warn("comm", "explicit PD backend '" + s.name +
                                          "' failed device arena registration: " + e.what());
                } else {
                    log::debug("comm",
                               "PD backend '" + s.name + "' skipped device arena: " + e.what());
                }
            }
        }
        if (!host_arena.empty()) {
            try {
                s.host_window = s.backend->register_arena(host_arena, logical_abi);
                ++host_ok;
            } catch (const ArenaUnsupported& e) {
                if (impl_->require_gdr && s.name == "rdma_gdr") throw;
                last_err = s.name + ": " + e.what();
                log::debug("comm",
                           "PD backend '" + s.name + "' declined host arena (" + e.what() + ")");
            } catch (const std::exception& e) {
                last_err = s.name + ": " + e.what();
                log::warn("comm", "PD backend '" + s.name +
                                      "' failed host arena registration: " + e.what());
            }
        }
    }

    if (!device_arena.empty() && dev_ok == 0U) {
        throw std::runtime_error(
            "PdTransferHub: no configured backend could register Device arena" +
            (last_err.empty() ? std::string{} : (" (last error: " + last_err + ")")));
    }
    if (!host_arena.empty() && host_ok == 0U) {
        throw std::runtime_error(
            "PdTransferHub: no configured backend could register HostPinned arena" +
            (last_err.empty() ? std::string{} : (" (last error: " + last_err + ")")));
    }

    std::string summary;
    for (const auto& s : impl_->slots) {
        if (s.dev_window || s.host_window) {
            if (!summary.empty()) { summary += ", "; }
            summary += s.name + "(";
            if (s.dev_window) { summary += "device"; }
            if (s.dev_window && s.host_window) { summary += "+"; }
            if (s.host_window) { summary += "host"; }
            summary += ")";
        }
    }
    log::debug("comm", "registered PD arenas on backends: [" + summary + "]");
}

void PdTransferHub::unregister_arenas() noexcept {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->unregister_arenas_locked();
}

std::vector<std::string> PdTransferHub::active_backends(context::StorageTier tier) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<std::string> out;
    for (const auto& s : impl_->slots) {
        if (impl_->window_of(s, tier)) { out.push_back(s.name); }
    }
    return out;
}

std::vector<std::byte> PdTransferHub::export_transport_caps() const {
    BinW w;
    w.u32(kHubWireVersion);
    w.str(impl_->host_id.boot_id);
    w.u64(impl_->host_id.ipc_ns_ino);
    for (const auto& s : impl_->slots) {
        if (!s.dev_window && !s.host_window) continue;
        auto listed = [&](const auto& order) {
            return std::find(order.begin(), order.end(), s.name) != order.end();
        };
        w.str(s.name);
        w.u8((s.dev_window ? 1 : 0) | (s.host_window ? 2 : 0) |
             (listed(impl_->intra_order) ? 4 : 0) | (listed(impl_->inter_order) ? 8 : 0));
        w.blob(s.backend->export_capability_summary());
    }
    return std::move(w.buf);
}

std::string PdTransferHub::select_preferred_backend(context::StorageTier tier,
                                                    std::span<const std::byte> caps,
                                                    std::span<const std::string> exclude) const {
    if (caps.empty()) return {};
    BinR r{caps};
    if (r.u32() != kHubWireVersion) throw std::runtime_error("invalid PD capabilities version");
    const auto boot = r.str();
    const auto ns   = r.u64();
    const bool same =
        !boot.empty() && boot == impl_->host_id.boot_id && ns == impl_->host_id.ipc_ns_ino;
    const auto& order   = same ? impl_->intra_order : impl_->inter_order;
    const unsigned mask = (tier == context::StorageTier::Device ? 1 : 2) | (same ? 4 : 8);
    std::map<std::string, std::vector<std::byte>> remote;
    while (r.pos < caps.size()) {
        auto name  = r.str();
        auto flags = r.u8();
        auto blob  = r.blob();
        if ((flags & mask) == mask) remote.emplace(std::move(name), std::move(blob));
    }
    auto rails = [](std::span<const std::byte> blob) {
        std::vector<RdmaRailMatchEndpoint> eps;
        BinR reader{blob};
        while (reader.pos < blob.size())
            eps.push_back({static_cast<std::uint8_t>(reader.u32()), reader.u32()});
        return eps;
    };
    for (const auto& name : order) {
        auto it = remote.find(name);
        if (it == remote.end() || std::find(exclude.begin(), exclude.end(), name) != exclude.end())
            continue;
        auto idx = impl_->find_slot_by_name(name);
        if (idx == impl_->slots.size()) continue;
        auto& s = impl_->slots[idx];
        if (!impl_->window_of(s, tier) || (name == "direct_ipc" && !same)) continue;
        if (name == "rdma_gdr" || name == "rdma_staged") {
            auto local = rails(s.backend->export_capability_summary());
            auto other = rails(it->second);
            if (match_rdma_rail_endpoints(local, other).empty()) continue;
        }
        return name;
    }
    throw std::runtime_error("no mutually compatible PD transfer backend");
}

void PdTransferHub::abort_pending_offer(const TransferPeerKey& remote,
                                        context::StorageTier tier) noexcept {
    std::vector<std::size_t> pending;
    {
        std::lock_guard lock(impl_->mu);
        auto node = impl_->pending_offer_backends.extract(Impl::PeerTierKey{remote, tier});
        if (node) pending = std::move(node.mapped());
    }
    for (auto i : pending) {
        try {
            impl_->slots[i].backend->abort_pending_offer(for_tier(remote, tier));
        } catch (...) {}
    }
}

std::vector<std::byte> PdTransferHub::prepare_connect_offer(const TransferPeerKey& local,
                                                            const TransferPeerKey& remote,
                                                            context::StorageTier tier,
                                                            TransferQoS qos,
                                                            std::string_view backend_filter) {
    abort_pending_offer(remote, tier);
    BinW w;
    w.u32(kHubOfferMagic);
    w.u32(kHubWireVersion);
    w.str(impl_->host_id.boot_id);
    w.u64(impl_->host_id.ipc_ns_ino);
    w.u64(impl_->registered_abi.lo);
    w.u64(impl_->registered_abi.hi);
    w.u8(static_cast<std::uint8_t>(tier));

    std::vector<std::pair<std::string, std::vector<std::byte>>> offers;
    std::vector<std::size_t> offered_indices;
    for (std::size_t i = 0; i < impl_->slots.size(); ++i) {
        auto& s = impl_->slots[i];
        if (!backend_filter.empty() && s.name != backend_filter) continue;
        const auto win = impl_->window_of(s, tier);
        if (!win) { continue; }
        try {
            auto blob = s.backend->prepare_connect_offer(local, for_tier(remote, tier), win, qos);
            offers.emplace_back(s.name, std::move(blob));
            offered_indices.push_back(i);
        } catch (const std::exception& e) {
            log::warn("pd_hub",
                      "prepare_connect_offer skipped backend '" + s.name + "': " + e.what());
        }
    }
    if (offers.empty()) {
        throw std::runtime_error(
            "PdTransferHub::prepare_connect_offer: no backend produced an offer");
    }

    w.u32(static_cast<std::uint32_t>(offers.size()));
    for (const auto& [name, blob] : offers) {
        w.str(name);
        w.blob(blob);
    }
    std::lock_guard lock(impl_->mu);
    impl_->pending_offer_backends[Impl::PeerTierKey{remote, tier}] = std::move(offered_indices);
    return std::move(w.buf);
}

std::vector<std::byte> PdTransferHub::accept_peer(const TransferPeerKey& local,
                                                  const TransferPeerKey& remote,
                                                  context::StorageTier tier,
                                                  std::span<const std::byte> client_offer,
                                                  TransferQoS qos) {
    BinR r{client_offer};
    if (r.u32() != kHubOfferMagic || r.u32() != kHubWireVersion) {
        throw std::invalid_argument("PdTransferHub::accept_peer: invalid offer magic/version");
    }
    const std::string remote_boot_id  = r.str();
    const std::uint64_t remote_ipc_ns = r.u64();
    const Hash128 remote_abi{r.u64(), r.u64()};
    const auto offer_tier = static_cast<context::StorageTier>(r.u8());
    if (offer_tier != tier) {
        throw std::invalid_argument("PdTransferHub::accept_peer: storage tier mismatch");
    }
    const std::uint32_t count = r.u32();
    std::map<std::string, std::vector<std::byte>> offered;
    for (std::uint32_t i = 0; i < count; ++i) {
        std::string name = r.str();
        auto blob        = r.blob();
        offered.emplace(std::move(name), std::move(blob));
    }

    if (impl_->registered_abi != Hash128{} && remote_abi != Hash128{} &&
        impl_->registered_abi != remote_abi) {
        throw std::runtime_error(
            "PdTransferHub::accept_peer: logical ABI mismatch between P and D");
    }

    const bool same_host = !impl_->host_id.boot_id.empty() &&
                           (remote_boot_id == impl_->host_id.boot_id) &&
                           (remote_ipc_ns == impl_->host_id.ipc_ns_ino);
    const auto& pref = same_host ? impl_->intra_order : impl_->inter_order;

    std::string errors;
    for (const auto& name : pref) {
        auto oit = offered.find(name);
        if (oit == offered.end()) { continue; }
        const std::size_t sidx = impl_->find_slot_by_name(name);
        if (sidx >= impl_->slots.size()) { continue; }
        auto& slot     = impl_->slots[sidx];
        const auto win = impl_->window_of(slot, tier);
        if (!win) { continue; }
        try {
            auto answer =
                slot.backend->accept_peer(local, for_tier(remote, tier), win, oit->second, qos);
            BinW w;
            w.u32(kHubAnswerMagic);
            w.u32(kHubWireVersion);
            w.str(name);
            w.blob(answer);
            log::info("pd_hub", "accepted PD peer instance=" + std::to_string(remote.instance_id) +
                                    " rank=" + std::to_string(remote.global_rank) + " same_host=" +
                                    (same_host ? "1" : "0") + " selected_backend=" + name);
            return std::move(w.buf);
        } catch (const std::exception& e) {
            if (!errors.empty()) { errors += "; "; }
            errors += name + ": " + e.what();
            log::warn("pd_hub", "accept_peer backend '" + name + "' rejected: " + e.what());
        }
    }

    std::string offered_list;
    for (const auto& [k, _] : offered) {
        if (!offered_list.empty()) { offered_list += ","; }
        offered_list += k;
    }
    throw std::runtime_error("PdTransferHub::accept_peer: no mutually compatible backend "
                             "(same_host=" +
                             std::string(same_host ? "1" : "0") + " offered=[" + offered_list +
                             "]" + (errors.empty() ? "" : (" errors=[" + errors + "]")) + ")");
}

std::string PdTransferHub::connect_peer(const TransferPeerKey& local, const TransferPeerKey& remote,
                                        context::StorageTier tier,
                                        std::span<const std::byte> server_answer, TransferQoS qos) {
    BinR r{server_answer};
    if (r.u32() != kHubAnswerMagic || r.u32() != kHubWireVersion) {
        throw std::invalid_argument("PdTransferHub::connect_peer: invalid answer magic/version");
    }
    const std::string chosen_name = r.str();
    const auto answer_blob        = r.blob();

    const std::size_t chosen_idx = impl_->find_slot_by_name(chosen_name);
    if (chosen_idx >= impl_->slots.size()) {
        throw std::runtime_error("PdTransferHub::connect_peer: server selected unknown backend '" +
                                 chosen_name + "'");
    }

    const Impl::PeerTierKey ptk{remote, tier};
    std::vector<std::size_t> pending;
    {
        std::lock_guard lock(impl_->mu);
        auto node = impl_->pending_offer_backends.extract(ptk);
        if (node) pending = std::move(node.mapped());
    }
    for (auto idx : pending) {
        if (idx != chosen_idx) {
            try {
                impl_->slots[idx].backend->abort_pending_offer(for_tier(remote, tier));
            } catch (...) {}
        }
    }
    try {
        impl_->slots[chosen_idx].backend->connect_peer(local, for_tier(remote, tier), answer_blob,
                                                       qos);
    } catch (...) {
        try {
            impl_->slots[chosen_idx].backend->abort_pending_offer(for_tier(remote, tier));
        } catch (...) {}
        throw;
    }
    {
        std::lock_guard lock(impl_->mu);
        impl_->peer_backend_idx[ptk] = chosen_idx;
    }
    log::info("pd_hub", "connected to PD peer instance=" + std::to_string(remote.instance_id) +
                            " rank=" + std::to_string(remote.global_rank) +
                            " backend=" + chosen_name);
    return chosen_name;
}

bool PdTransferHub::is_peer_connected(const TransferPeerKey& remote,
                                      context::StorageTier tier) const noexcept {
    std::unique_lock lock(impl_->mu);
    auto it = impl_->peer_backend_idx.find(Impl::PeerTierKey{remote, tier});
    if (it == impl_->peer_backend_idx.end()) { return false; }
    auto& slot = impl_->slots[it->second];
    lock.unlock();
    return !slot.backend->needs_reconnect(for_tier(remote, tier));
}

std::string PdTransferHub::peer_backend_name(const TransferPeerKey& remote,
                                             context::StorageTier tier) const {
    std::unique_lock lock(impl_->mu);
    auto it = impl_->peer_backend_idx.find(Impl::PeerTierKey{remote, tier});
    if (it == impl_->peer_backend_idx.end()) { return {}; }
    return impl_->slots[it->second].name;
}

TransferTicket PdTransferHub::submit_batch(const TransferPeerKey& remote, context::StorageTier tier,
                                           TransferDirection dir, std::span<const TransferOp> ops,
                                           TransferQoS qos, void* stream_handle) {
    std::unique_lock lock(impl_->mu);
    auto it = impl_->peer_backend_idx.find(Impl::PeerTierKey{remote, tier});
    if (it == impl_->peer_backend_idx.end()) {
        throw std::runtime_error("PdTransferHub::submit_batch: peer is not connected");
    }
    const std::size_t bidx = it->second;
    auto& slot             = impl_->slots[bidx];
    const auto win         = impl_->window_of(slot, tier);
    if (!win) {
        throw std::runtime_error("PdTransferHub::submit_batch: local arena window not registered");
    }
    lock.unlock();
    const TransferTicket raw =
        slot.backend->submit_batch(for_tier(remote, tier), win, dir, ops, qos, stream_handle);
    return pack_hub_ticket(bidx, raw);
}

void PdTransferHub::poll_completions(std::vector<CompletedTransfer>& out) {
    std::vector<CompletedTransfer> tmp;
    for (std::size_t i = 0; i < impl_->slots.size(); ++i) {
        tmp.clear();
        impl_->slots[i].backend->poll_completions(tmp);
        for (auto& c : tmp) {
            c.ticket = pack_hub_ticket(i, c.ticket);
            if (c.backend.empty()) { c.backend = impl_->slots[i].name; }
            out.push_back(std::move(c));
        }
    }
}

void PdTransferHub::abort_ticket(TransferTicket ticket) noexcept {
    const auto [bidx, raw] = unpack_hub_ticket(ticket);
    if (bidx < impl_->slots.size()) { impl_->slots[bidx].backend->abort_ticket(raw); }
}

void PdTransferHub::disconnect_peer(const TransferPeerKey& remote,
                                    std::chrono::steady_clock::time_point deadline) {
    std::unique_lock lock(impl_->mu);
    for (auto it = impl_->peer_backend_idx.begin(); it != impl_->peer_backend_idx.end();) {
        if (it->first.peer == remote) {
            it = impl_->peer_backend_idx.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = impl_->pending_offer_backends.begin();
         it != impl_->pending_offer_backends.end();) {
        if (it->first.peer == remote) {
            it = impl_->pending_offer_backends.erase(it);
        } else {
            ++it;
        }
    }
    lock.unlock();
    for (auto& s : impl_->slots) {
        try {
            s.backend->disconnect_peer(for_tier(remote, context::StorageTier::Device), deadline);
            s.backend->disconnect_peer(for_tier(remote, context::StorageTier::Host), deadline);
        } catch (...) {}
    }
}

model::InboundDrainStatus PdTransferHub::disconnect_inbound(std::uint64_t instance_id,
                                                            std::uint64_t incarnation_epoch) {
    auto status = model::InboundDrainStatus::Drained;
    for (auto& s : impl_->slots) {
        try {
            if (s.backend->disconnect_inbound(instance_id, incarnation_epoch) !=
                model::InboundDrainStatus::Drained) {
                status = model::InboundDrainStatus::Pending;
            }
        } catch (...) { status = model::InboundDrainStatus::Pending; }
    }
    return status;
}

namespace {
TransferPeerKey to_peer_key(const model::PdPeerHandle& h) noexcept {
    return TransferPeerKey{h.instance_id, h.incarnation_epoch, h.global_rank};
}
} // namespace

void PdTransferHub::port_abort_pending_offer(const model::PdPeerHandle& remote,
                                             context::StorageTier tier) {
    abort_pending_offer(to_peer_key(remote), tier);
}

std::vector<std::byte> PdTransferHub::port_prepare_offer(const model::PdPeerHandle& local,
                                                         const model::PdPeerHandle& remote,
                                                         context::StorageTier tier,
                                                         std::string_view filter) {
    return prepare_connect_offer(to_peer_key(local), to_peer_key(remote), tier, {}, filter);
}

std::vector<std::byte> PdTransferHub::port_accept_peer(const model::PdPeerHandle& local,
                                                       const model::PdPeerHandle& remote,
                                                       context::StorageTier tier,
                                                       std::span<const std::byte> client_offer) {
    return accept_peer(to_peer_key(local), to_peer_key(remote), tier, client_offer);
}

std::string PdTransferHub::port_connect_peer(const model::PdPeerHandle& local,
                                             const model::PdPeerHandle& remote,
                                             context::StorageTier tier,
                                             std::span<const std::byte> server_answer) {
    return connect_peer(to_peer_key(local), to_peer_key(remote), tier, server_answer);
}

bool PdTransferHub::port_is_peer_connected(const model::PdPeerHandle& remote,
                                           context::StorageTier tier) const noexcept {
    return is_peer_connected(to_peer_key(remote), tier);
}

std::uint64_t PdTransferHub::port_submit_pull(const model::PdPeerHandle& remote,
                                              context::StorageTier tier,
                                              std::span<const model::PdTransferOp> ops) {
    std::vector<TransferOp> tops;
    tops.reserve(ops.size());
    for (const auto& o : ops) {
        tops.push_back(
            TransferOp{o.src_offset, o.dst_offset, o.bytes, o.src_pitch, o.dst_pitch, o.height});
    }
    return submit_batch(to_peer_key(remote), tier, TransferDirection::ReadFromRemote, tops).id;
}

void PdTransferHub::port_poll_completions(std::vector<model::PdTransferResult>& out) {
    std::vector<CompletedTransfer> raw;
    poll_completions(raw);
    for (auto& c : raw) {
        out.push_back(model::PdTransferResult{c.ticket.id, c.ok, c.remote_retired, c.bytes,
                                              c.duration_ms, std::move(c.backend),
                                              std::move(c.error)});
    }
}

void PdTransferHub::port_disconnect_peer(const model::PdPeerHandle& remote,
                                         std::uint32_t deadline_ms) {
    disconnect_peer(to_peer_key(remote),
                    std::chrono::steady_clock::now() + std::chrono::milliseconds(deadline_ms));
}

model::InboundDrainStatus PdTransferHub::port_disconnect_inbound(std::uint64_t instance_id,
                                                                 std::uint64_t incarnation_epoch) {
    return disconnect_inbound(instance_id, incarnation_epoch);
}

} // namespace ninfer::comm
