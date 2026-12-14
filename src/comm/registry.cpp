#include "comm/internal_plugins.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/comm/transfer.h"

#if NINFER_HAS_GPU
#include "ninfer/core/device.h"
#endif

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::comm {

void close_collective_groups(std::span<const std::unique_ptr<CollectiveGroup>> groups,
                             std::atomic<bool>& stop, const DeviceContext& device,
                             std::chrono::steady_clock::time_point deadline) noexcept {
#if NINFER_HAS_GPU
    constexpr StreamDomain domains[] = {StreamDomain::Compute, StreamDomain::Pipeline,
                                        StreamDomain::Comm, StreamDomain::Transfer};
#else
    (void)device;
#endif
    try {
#if NINFER_HAS_GPU
        if (!groups.empty()) {
            device.bind_to_current_thread();
            CompletionEvent fence(device);
            for (auto domain : domains) {
                if (!device.has_stream(domain)) { continue; }
                fence.record(device.view(domain));
                while (!fence.ready()) {
                    for (const auto& group : groups) { group->check(); }
                    if (stop.load(std::memory_order_acquire) ||
                        std::chrono::steady_clock::now() >= deadline) {
                        throw std::runtime_error("Collective stream drain interrupted");
                    }
                    std::this_thread::yield();
                }
            }
        }
#endif
        for (const auto& group : groups) {
            group->check();
            group->close(deadline);
        }
    } catch (...) {
        stop.store(true, std::memory_order_release);
        for (const auto& group : groups) { group->abort(); }
#if NINFER_HAS_GPU
        for (auto domain : domains) {
            try { device.synchronize(domain); } catch (...) {}
        }
#endif
        return;
    }
    stop.store(true, std::memory_order_release);
}

void merge_group_requirements(std::vector<GroupRequirements>& target, GroupRequirements req) {
    auto it = std::find_if(target.begin(), target.end(),
                           [&](const GroupRequirements& g) { return g.group == req.group; });
    if (it == target.end()) {
        target.push_back(std::move(req));
        return;
    }
    for (const auto& c : req.collectives) {
        if (std::find(it->collectives.begin(), it->collectives.end(), c) == it->collectives.end()) {
            it->collectives.push_back(c);
        }
    }
    for (const auto& p : req.peers) {
        auto pit = std::find_if(it->peers.begin(), it->peers.end(),
                                [&](const PeerRequirement& e) { return e.peer == p.peer; });
        if (pit == it->peers.end()) {
            it->peers.push_back(p);
        } else {
            pit->send_bytes    = std::max(pit->send_bytes, p.send_bytes);
            pit->receive_bytes = std::max(pit->receive_bytes, p.receive_bytes);
        }
    }
    if (req.variable_all_to_all) {
        if (!it->variable_all_to_all) {
            it->variable_all_to_all = req.variable_all_to_all;
        } else {
            it->variable_all_to_all->max_peer_send_bytes =
                std::max(it->variable_all_to_all->max_peer_send_bytes,
                         req.variable_all_to_all->max_peer_send_bytes);
            it->variable_all_to_all->max_peer_receive_bytes =
                std::max(it->variable_all_to_all->max_peer_receive_bytes,
                         req.variable_all_to_all->max_peer_receive_bytes);
        }
    }
}

// --- CommBackendRegistry ---

struct CommBackendRegistry::Impl {
    mutable std::mutex mu;
    std::vector<std::shared_ptr<CommBackendPlugin>> plugins;
};

CommBackendRegistry::CommBackendRegistry() : impl_(std::make_unique<Impl>()) {}
CommBackendRegistry::~CommBackendRegistry() = default;

CommBackendRegistry& CommBackendRegistry::instance() {
    static CommBackendRegistry reg;
    static std::once_flag init_once;
    std::call_once(init_once, [] { detail::register_target_comm_plugins(reg); });
    return reg;
}

void CommBackendRegistry::register_plugin(std::shared_ptr<CommBackendPlugin> plugin) {
    if (!plugin) { throw std::invalid_argument("CommBackendPlugin must not be null"); }
    std::lock_guard<std::mutex> lock(impl_->mu);
    const auto pname = plugin->name();
    auto it = std::find_if(impl_->plugins.begin(), impl_->plugins.end(),
                           [&](const auto& p) { return p->name() == pname; });
    if (it != impl_->plugins.end()) {
        *it = std::move(plugin);
    } else {
        impl_->plugins.push_back(std::move(plugin));
    }
}

std::shared_ptr<CommBackendPlugin> CommBackendRegistry::find(std::string_view name) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    for (const auto& p : impl_->plugins) {
        if (p->name() == name) { return p; }
    }
    return {};
}

std::shared_ptr<CommBackendPlugin>
CommBackendRegistry::select(const CommGroupCreateParams& params) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (params.policy.mode == CommSelectionMode::Explicit) {
        for (const auto& p : impl_->plugins) {
            if (p->name() == params.policy.backend_name) {
                return p->priority(params) >= 0 ? p : nullptr;
            }
        }
        return {};
    }
    std::shared_ptr<CommBackendPlugin> best;
    int best_prio = -1;
    for (const auto& p : impl_->plugins) {
        const int prio = p->priority(params);
        if (prio >= 0 && (!best || prio > best_prio)) {
            best      = p;
            best_prio = prio;
        }
    }
    return best;
}

std::vector<std::string> CommBackendRegistry::list_names() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<std::string> out;
    out.reserve(impl_->plugins.size());
    for (const auto& p : impl_->plugins) { out.emplace_back(p->name()); }
    return out;
}

// --- MoeBackendRegistry ---

struct MoeBackendRegistry::Impl {
    mutable std::mutex mu;
    std::vector<std::shared_ptr<MoeBackendPlugin>> plugins;
};

MoeBackendRegistry::MoeBackendRegistry() : impl_(std::make_unique<Impl>()) {}
MoeBackendRegistry::~MoeBackendRegistry() = default;

MoeBackendRegistry& MoeBackendRegistry::instance() {
    static MoeBackendRegistry reg;
    static std::once_flag init_once;
    std::call_once(init_once, [] { detail::register_target_moe_plugins(reg); });
    return reg;
}

void MoeBackendRegistry::register_plugin(std::shared_ptr<MoeBackendPlugin> plugin) {
    if (!plugin) { throw std::invalid_argument("MoeBackendPlugin must not be null"); }
    std::lock_guard<std::mutex> lock(impl_->mu);
    const auto pname = plugin->name();
    auto it = std::find_if(impl_->plugins.begin(), impl_->plugins.end(),
                           [&](const auto& p) { return p->name() == pname; });
    if (it != impl_->plugins.end()) {
        *it = std::move(plugin);
    } else {
        impl_->plugins.push_back(std::move(plugin));
    }
}

std::shared_ptr<MoeBackendPlugin> MoeBackendRegistry::find(std::string_view name) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    for (const auto& p : impl_->plugins) {
        if (p->name() == name) { return p; }
    }
    return {};
}

std::shared_ptr<MoeBackendPlugin> MoeBackendRegistry::select(const MoeTopologySpec& spec) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::shared_ptr<MoeBackendPlugin> best;
    int best_prio = -1;
    for (const auto& p : impl_->plugins) {
        const int prio = p->priority(spec);
        if (prio >= 0 && (!best || prio > best_prio)) {
            best      = p;
            best_prio = prio;
        }
    }
    return best;
}

std::shared_ptr<MoeBackendPlugin>
MoeBackendRegistry::resolve(const MoeTopologySpec& spec, std::string_view preferred_name) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!preferred_name.empty()) {
        for (const auto& p : impl_->plugins) {
            if (p->name() == preferred_name) {
                if (p->priority(spec) < 0) {
                    throw std::invalid_argument("MoE backend '" + std::string(preferred_name) +
                                                "' is not compatible with the execution topology");
                }
                return p;
            }
        }
        throw std::invalid_argument("Unknown MoE backend plugin: '" + std::string(preferred_name) +
                                    "'");
    }
    std::shared_ptr<MoeBackendPlugin> best;
    int best_prio = -1;
    for (const auto& p : impl_->plugins) {
        const int prio = p->priority(spec);
        if (prio >= 0 && (!best || prio > best_prio)) {
            best      = p;
            best_prio = prio;
        }
    }
    if (!best) {
        throw std::runtime_error("No compatible MoE backend plugin available for execution topology");
    }
    return best;
}

std::vector<std::string> MoeBackendRegistry::list_names() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<std::string> out;
    out.reserve(impl_->plugins.size());
    for (const auto& p : impl_->plugins) { out.emplace_back(p->name()); }
    return out;
}

// --- TransferBackendRegistry ---

struct TransferBackendRegistry::Impl {
    mutable std::mutex mu;
    std::vector<std::shared_ptr<TransferBackendPlugin>> plugins;
};

TransferBackendRegistry::TransferBackendRegistry() : impl_(std::make_unique<Impl>()) {}
TransferBackendRegistry::~TransferBackendRegistry() = default;

TransferBackendRegistry& TransferBackendRegistry::instance() {
    static TransferBackendRegistry reg;
    static std::once_flag init_once;
    std::call_once(init_once, [] { detail::register_target_transfer_plugins(reg); });
    return reg;
}

void TransferBackendRegistry::register_plugin(std::shared_ptr<TransferBackendPlugin> plugin) {
    if (!plugin) { throw std::invalid_argument("TransferBackendPlugin must not be null"); }
    std::lock_guard<std::mutex> lock(impl_->mu);
    const auto pname = plugin->name();
    auto it = std::find_if(impl_->plugins.begin(), impl_->plugins.end(),
                           [&](const auto& p) { return p->name() == pname; });
    if (it != impl_->plugins.end()) {
        *it = std::move(plugin);
    } else {
        impl_->plugins.push_back(std::move(plugin));
    }
}

std::shared_ptr<TransferBackendPlugin> TransferBackendRegistry::find(std::string_view name) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    for (const auto& p : impl_->plugins) {
        if (p->name() == name) { return p; }
    }
    return {};
}

std::shared_ptr<TransferBackendPlugin>
TransferBackendRegistry::select(const RankWindowDescriptor& local,
                                const RankWindowDescriptor& remote) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::shared_ptr<TransferBackendPlugin> best;
    int best_prio = -1;
    for (const auto& p : impl_->plugins) {
        const int prio = p->priority_for(local, remote);
        if (prio >= 0 && (!best || prio > best_prio)) {
            best      = p;
            best_prio = prio;
        }
    }
    return best;
}

std::vector<std::string> TransferBackendRegistry::list_names() const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    std::vector<std::string> out;
    out.reserve(impl_->plugins.size());
    for (const auto& p : impl_->plugins) { out.emplace_back(p->name()); }
    return out;
}

} // namespace ninfer::comm
