#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/comm/transfer.h"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::comm {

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

namespace {

class NoopCommPlugin final : public CommBackendPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "noop"; }

    [[nodiscard]] int priority(const CommGroupCreateParams& params) const noexcept override {
        if (params.policy == CommunicationPolicy::Noop) { return 1000; }
        return params.description.members.size() <= 1 ? 100 : -1;
    }

    [[nodiscard]] bool supports(const CommGroupCreateParams& params) const noexcept override {
        return params.description.members.size() <= 1;
    }

    [[nodiscard]] std::unique_ptr<CollectiveGroup>
    create_group(const CommGroupCreateParams& params) const override {
        return make_noop_collective_group(params.description, params.locality);
    }
};

} // namespace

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
    std::call_once(init_once, [] {
        reg.register_plugin(std::make_shared<NoopCommPlugin>());
    });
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
    std::shared_ptr<CommBackendPlugin> best;
    int best_prio = -1;
    for (const auto& p : impl_->plugins) {
        if (!p->supports(params)) { continue; }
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
        if (!p->supports(spec)) { continue; }
        const int prio = p->priority(spec);
        if (prio >= 0 && (!best || prio > best_prio)) {
            best      = p;
            best_prio = prio;
        }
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
