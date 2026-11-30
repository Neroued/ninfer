#include "distributed/communication/selection.h"
#include "core/platform.h"

#if NINFER_TARGET_SPARK
#    include "distributed/communication/native/rdma.h"
#endif

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>

namespace ninfer::distributed {
namespace {

#if NINFER_TARGET_SPARK
struct NativeProgressSlot {
    std::shared_ptr<detail::NativeProgress> progress;

    std::unique_ptr<detail::Backend> make_backend(const DeviceContext& device,
                                                  const GroupDescription& description,
                                                  std::uint32_t rank, unsigned lane_budget,
                                                  std::shared_ptr<std::atomic<bool>> stop) {
        return detail::make_native_backend(device, description, rank, lane_budget, std::move(stop),
                                           progress);
    }

    void start() {
        if (progress) progress->start();
    }

    void set_active(bool active) noexcept {
        if (progress) progress->set_active(active);
    }

    void check() {
        if (progress) progress->check();
    }

    void stop() noexcept {
        if (progress) progress->stop();
    }
};
#else
struct NativeProgressSlot {
    std::unique_ptr<detail::Backend> make_backend(const DeviceContext&, const GroupDescription&,
                                                  std::uint32_t, unsigned,
                                                  std::shared_ptr<std::atomic<bool>>) {
        return {};
    }

    void start() noexcept {}
    void set_active(bool) noexcept {}
    void check() noexcept {}
    void stop() noexcept {}
};
#endif

void normalize(GroupRequirements& requirements, const GroupDescription& group, std::uint32_t rank) {
    for (const auto& c : requirements.collectives) {
        if (!c.min_count || !c.step || c.max_count < c.min_count ||
            (c.max_count - c.min_count) % c.step)
            throw std::invalid_argument("communication count range is invalid");
        const auto width = dtype_size(c.dtype);
        if (!width || c.max_count > SIZE_MAX / width)
            throw std::overflow_error("communication payload size overflow");
        switch (c.operation) {
        case Collective::AllReduce:
            break;
        case Collective::Broadcast:
            if (c.root >= group.members.size())
                throw std::invalid_argument("communication root is outside the group");
            break;
        case Collective::AllGather:
        case Collective::ReduceScatter:
            if (c.max_count * width > SIZE_MAX / group.members.size())
                throw std::overflow_error("communication aggregate size overflow");
            break;
        default:
            throw std::invalid_argument("invalid collective operation");
        }
        if (c.reduction != Reduction::Sum && c.reduction != Reduction::Max)
            throw std::invalid_argument("invalid collective reduction");
    }
    const auto key = [](const CollectiveRequirement& c) {
        return std::tie(c.operation, c.dtype, c.reduction, c.root, c.min_count, c.max_count,
                        c.step);
    };
    std::sort(requirements.collectives.begin(), requirements.collectives.end(),
              [&](const auto& a, const auto& b) { return key(a) < key(b); });
    std::erase_if(requirements.peers,
                  [](const auto& p) { return !p.send_bytes && !p.receive_bytes; });
    std::sort(requirements.peers.begin(), requirements.peers.end(),
              [](const auto& a, const auto& b) { return a.peer < b.peer; });
    std::uint32_t previous = UINT32_MAX;
    for (const auto& p : requirements.peers) {
        if (p.peer >= group.members.size() || p.peer == rank || p.peer == previous)
            throw std::invalid_argument("invalid or duplicate communication peer");
        previous = p.peer;
    }
    if (requirements.variable_all_to_all &&
        !requirements.variable_all_to_all->max_peer_send_bytes &&
        !requirements.variable_all_to_all->max_peer_receive_bytes) {
        requirements.variable_all_to_all.reset();
    }
}

const GroupPreparation& prepared_group(const CommunicationPreparation& rank, GroupId id) {
    const auto found = std::find_if(rank.groups.begin(), rank.groups.end(),
                                    [&](const auto& g) { return g.requirements.group == id; });
    if (found == rank.groups.end())
        throw std::invalid_argument("communication preparation omitted a group");
    return *found;
}

std::mutex& fabric_probe_mutex() {
    static std::mutex m;
    return m;
}

FabricProfileProbe& fabric_probe_slot() {
    static FabricProfileProbe probe;
    return probe;
}

GroupFabricProfile probe_initial_fabric_profile(const DeviceContext& device,
                                                const GroupDescription& description,
                                                CommunicationPolicy policy,
                                                GroupFabricProfile base) {
    base.supports_symmetric_window  = true;
    base.supports_device_varlen_a2a = true;
    if (const auto probe = current_fabric_profile_probe()) {
        base = probe(device, description, policy, base);
    }
    if (const char* env_ratio = std::getenv("NINFER_TEST_FABRIC_A2A_RATIO");
        env_ratio && *env_ratio) {
        const double ratio = std::stod(env_ratio);
        if (ratio > 0.0) {
            base.ag_rs_busbw_gbps    = 100.0;
            base.flat_a2a_busbw_gbps = 100.0 * ratio;
        }
    }
    if (const char* env_no_a2a = std::getenv("NINFER_TEST_FABRIC_NO_VARLEN_A2A");
        env_no_a2a && std::string_view(env_no_a2a) == "1") {
        base.supports_device_varlen_a2a = false;
    }
    return base;
}

} // namespace

void set_fabric_profile_probe(FabricProfileProbe probe) {
    std::lock_guard<std::mutex> lock(fabric_probe_mutex());
    fabric_probe_slot() = std::move(probe);
}

FabricProfileProbe current_fabric_profile_probe() {
    std::lock_guard<std::mutex> lock(fabric_probe_mutex());
    return fabric_probe_slot();
}

void merge_group_requirements(std::vector<GroupRequirements>& target, GroupRequirements req) {
    auto it = std::find_if(target.begin(), target.end(),
                           [&](const auto& existing) { return existing.group == req.group; });
    if (it == target.end()) {
        target.push_back(std::move(req));
        return;
    }
    it->collectives.insert(it->collectives.end(), req.collectives.begin(), req.collectives.end());
    for (const auto& p : req.peers) {
        auto pit = std::find_if(it->peers.begin(), it->peers.end(),
                                [&](const auto& ep) { return ep.peer == p.peer; });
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

std::vector<RankCommunicationBudgetReport>
validate_communication_budget(const ExecutionTopology& topology,
                              std::span<const GroupRequirements> all_group_requirements,
                              const CommunicationBudget& budget) {
    std::set<GroupId> active_groups;
    for (const auto& req : all_group_requirements) {
        const auto& desc = topology.group(req.group);
        if (desc.members.size() > 1 && !req.empty()) active_groups.insert(req.group);
    }

    std::vector<RankCommunicationBudgetReport> reports;
    reports.reserve(topology.ranks.size());
    for (const auto& r : topology.ranks) {
        RankCommunicationBudgetReport rep;
        rep.rank = r.rank;
        for (const auto gid : active_groups) {
            const auto& g = topology.group(gid);
            if (std::find(g.members.begin(), g.members.end(), r.rank) == g.members.end()) continue;
            ++rep.active_groups;
            switch (g.stream_domain) {
            case StreamDomain::Compute:
                ++rep.compute_groups;
                break;
            case StreamDomain::Transfer:
                ++rep.transfer_groups;
                break;
            case StreamDomain::Pipeline:
                ++rep.pipeline_groups;
                break;
            }
        }
        rep.estimated_bytes =
            static_cast<std::size_t>(rep.active_groups) * budget.estimated_bytes_per_nccl_group;
        if (budget.max_active_groups_per_rank &&
            rep.active_groups > budget.max_active_groups_per_rank) {
            throw std::invalid_argument(
                "rank " + std::to_string(r.rank) + " requires " +
                std::to_string(rep.active_groups) + " active communication groups; budget limit is " +
                std::to_string(budget.max_active_groups_per_rank));
        }
        if (budget.max_persistent_bytes_per_rank &&
            rep.estimated_bytes > budget.max_persistent_bytes_per_rank) {
            throw std::invalid_argument(
                "rank " + std::to_string(r.rank) + " estimated communication memory " +
                std::to_string(rep.estimated_bytes) + " exceeds budget " +
                std::to_string(budget.max_persistent_bytes_per_rank));
        }
        reports.push_back(rep);
    }
    return reports;
}

bool CollectiveRequirement::contains(const CollectiveCall& call) const noexcept {
    return operation == call.operation && dtype == call.dtype && reduction == call.reduction &&
           root == call.root && call.count >= min_count && call.count <= max_count &&
           (call.count - min_count) % step == 0;
}

void validate_communication_preparation(const ExecutionTopology& topology,
                                        std::span<const CommunicationPreparation> preparations) {
    if (preparations.size() != topology.ranks.size())
        throw std::invalid_argument("communication preparation rank count differs");
    std::vector<const CommunicationPreparation*> ranks(topology.ranks.size());
    for (const auto& p : preparations) {
        if (p.rank >= ranks.size() || ranks[p.rank])
            throw std::invalid_argument("invalid or duplicate communication preparation rank");
        ranks[p.rank] = &p;
        if (p.policy > CommunicationPolicy::Auto || p.policy != preparations.front().policy)
            throw std::invalid_argument("communication policies differ across ranks");
        std::set<GroupId> seen;
        for (const auto& g : p.groups) {
            const auto& description = topology.group(g.requirements.group);
            (void)description.index(p.rank);
            if (!seen.insert(description.id).second)
                throw std::invalid_argument("duplicate prepared communication group");
        }
    }
    for (const auto& group : topology.groups) {
        const auto& first = prepared_group(*ranks.at(group.members.front()), group.id);
        for (const auto rank : group.members) {
            const auto& current = prepared_group(*ranks.at(rank), group.id);
            if (current.requirements.collectives != first.requirements.collectives)
                throw std::invalid_argument("group " + std::to_string(group.id) +
                                            ": collective requirements differ across ranks");
            if (current.requirements.variable_all_to_all != first.requirements.variable_all_to_all)
                throw std::invalid_argument(
                    "group " + std::to_string(group.id) +
                    ": variable_all_to_all requirements differ across ranks");
            if (current.routing != first.routing)
                throw std::invalid_argument("group " + std::to_string(group.id) +
                                            ": communication routing differs across ranks");
            if (group.members.size() > 1 &&
                preparations.front().policy == CommunicationPolicy::Native &&
                !current.requirements.empty() &&
                std::none_of(
                    current.connections.begin(), current.connections.end(),
                    [](const auto& c) { return c.backend == CommunicationBackend::Native; }))
                throw std::invalid_argument("native communication is unavailable on rank " +
                                            std::to_string(rank));
            for (const auto& peer : current.requirements.peers) {
                const auto& remote =
                    prepared_group(*ranks.at(group.members.at(peer.peer)), group.id).requirements;
                const auto reciprocal =
                    std::find_if(remote.peers.begin(), remote.peers.end(),
                                 [&](const auto& p) { return p.peer == group.index(rank); });
                if (reciprocal == remote.peers.end() ||
                    bool(peer.send_bytes) != bool(reciprocal->receive_bytes) ||
                    bool(peer.receive_bytes) != bool(reciprocal->send_bytes))
                    throw std::invalid_argument("peer communication requirements are unmatched");
            }
        }
    }
}

struct Group::Impl {
    enum class State { Created, Prepared, Selected, Connected, Ready, Closed };

    struct BackendState {
        std::unique_ptr<detail::Backend> implementation;
        CommunicationBackendStatistics statistics;
    };

    void ready(CudaExecutionView execution) const {
        if (execution.device() != device)
            throw std::invalid_argument("communication execution device differs");
        if (stop->load(std::memory_order_acquire)) owner->check();
        if (state != State::Ready) throw std::logic_error("communication group is not ready");
    }

    void observe(BackendState& route, std::size_t kind, std::size_t bytes) {
        auto* work = &route.statistics.eager;
        if (capture)
            work = &std::find_if(capture->begin(), capture->end(), [&](const auto& value) {
                        return value.backend == route.statistics.backend;
                    })->work;
        ++work->calls[kind];
        work->payload_bytes[kind] += bytes;
    }

    BackendState& backend(CommunicationBackend kind) {
        for (auto& route : backends)
            if (route.statistics.backend == kind) return route;
        throw std::logic_error("communication route has no prepared backend");
    }

    BackendState& select(const CollectiveCall& call) {
        for (const auto& route : routing.collectives)
            if (route.counts.contains(call)) return backend(route.backend);
        throw std::invalid_argument("collective is outside the selected communication routes");
    }

    GroupDescription description;
    CommunicationContext* owner;
    std::uint32_t rank;
    Device device;
    GroupFabricProfile fabric_profile;
    std::shared_ptr<std::atomic<bool>> stop;
    State state = State::Created;
    GroupRequirements requirements;
    GroupRouting routing;
    bool graph_gating = false;
    std::vector<BackendState> backends;
    CommunicationGraphWork* capture = nullptr;
    std::uint64_t next_window_id    = 1;
    std::vector<SymmetricWindowHandle> windows;

    void clear_windows() noexcept {
        for (auto it = windows.rbegin(); it != windows.rend(); ++it) {
            for (auto& route : backends) route.implementation->unregister_window(*it);
        }
        windows.clear();
    }
};

Group::Group(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Group::~Group() {
    if (impl_) impl_->clear_windows();
}

GroupId Group::id() const noexcept { return impl_->description.id; }

std::uint32_t Group::rank() const noexcept { return impl_->rank; }

std::uint32_t Group::size() const noexcept { return impl_->description.members.size(); }

StreamDomain Group::stream_domain() const noexcept { return impl_->description.stream_domain; }

Device Group::device() const noexcept { return impl_->device; }

GroupFabricProfile Group::fabric_profile() const noexcept { return impl_->fabric_profile; }

SymmetricWindowHandle Group::register_window(MemorySpan local_span) const {
    auto& p = *impl_;
    if (p.state != Impl::State::Ready && p.state != Impl::State::Connected)
        throw std::logic_error("communication group must be connected before registering window");
    if (!local_span.data || !local_span.bytes || local_span.device != p.device)
        throw std::invalid_argument("symmetric window requires non-empty buffer on group device");
    const SymmetricWindowHandle handle{p.next_window_id++, local_span};
    std::size_t registered = 0;
    try {
        for (auto& route : p.backends) {
            route.implementation->register_window(handle);
            ++registered;
        }
    } catch (...) {
        while (registered > 0) p.backends[--registered].implementation->unregister_window(handle);
        throw;
    }
    p.windows.push_back(handle);
    return handle;
}

void Group::unregister_window(SymmetricWindowHandle handle) const noexcept {
    if (!handle || !impl_) return;
    auto& p  = *impl_;
    auto it  = std::find(p.windows.begin(), p.windows.end(), handle);
    if (it == p.windows.end()) return;
    for (auto& route : p.backends) route.implementation->unregister_window(handle);
    p.windows.erase(it);
}

CommunicationStatistics Group::statistics() const {
    CommunicationStatistics out{id(), size(), {}};
    for (const auto& route : impl_->backends) out.backends.push_back(route.statistics);
    return out;
}

void Group::enqueue(const CollectiveCall& call, const void* source, void* destination,
                    CudaExecutionView execution, CommExecutionHint hint) const {
    auto& p = *impl_;
    p.ready(execution);
    if (!source || !destination ||
        std::none_of(p.requirements.collectives.begin(), p.requirements.collectives.end(),
                     [&](const auto& r) { return r.contains(call); }))
        throw std::invalid_argument(
            "collective is outside the prepared communication requirements");
    if (size() == 1) {
        if (source != destination)
            CUDA_CHECK(cudaMemcpyAsync(destination, source, call.count * dtype_size(call.dtype),
                                       cudaMemcpyDeviceToDevice, execution.stream()));
        return;
    }
    auto& route = p.select(call);
    route.implementation->enqueue(call, source, destination, execution, hint);
    p.observe(route, static_cast<std::size_t>(call.operation), call.count * dtype_size(call.dtype));
}

void Group::exchange(std::span<const PeerTransfer> transfers, CudaExecutionView execution,
                     CommExecutionHint hint) const {
    auto& p = *impl_;
    p.ready(execution);
    if (transfers.empty()) return;
    for (const auto& item : transfers) {
        const auto allowed = std::find_if(p.requirements.peers.begin(), p.requirements.peers.end(),
                                          [&](const auto& r) { return r.peer == item.peer; });
        if (std::count_if(transfers.begin(), transfers.end(),
                          [&](const auto& other) { return other.peer == item.peer; }) != 1)
            throw std::invalid_argument("peer exchange requires one entry per peer");
        if (allowed == p.requirements.peers.end() || item.send.bytes > allowed->send_bytes ||
            item.receive.bytes > allowed->receive_bytes)
            throw std::invalid_argument("peer transfer exceeds prepared communication capacity");
        for (auto memory : {item.send, static_cast<ConstMemorySpan>(item.receive)})
            if (memory.bytes && (!memory.data || memory.device != p.device))
                throw std::invalid_argument("peer communication buffer is not on the group device");
    }
    const auto overlaps = [](ConstMemorySpan a, ConstMemorySpan b) {
        if (!a.bytes || !b.bytes) return false;
        const auto x = reinterpret_cast<std::uintptr_t>(a.data);
        const auto y = reinterpret_cast<std::uintptr_t>(b.data);
        return x <= y ? y - x < a.bytes : x - y < b.bytes;
    };
    for (const auto& receiver : transfers)
        for (const auto& other : transfers)
            if (overlaps(receiver.receive, other.send) ||
                (&receiver != &other && overlaps(receiver.receive, other.receive)))
                throw std::invalid_argument(
                    "peer receive buffers must be disjoint from sends and other receives");
    if (!p.routing.peers) throw std::logic_error("peer transfer has no prepared backend");
    auto& route = p.backend(*p.routing.peers);
    route.implementation->exchange(transfers, execution, hint);
    for (const auto& item : transfers) {
        if (item.send.bytes) p.observe(route, 4, item.send.bytes);
        if (item.receive.bytes) p.observe(route, 5, item.receive.bytes);
    }
}

void Group::variable_all_to_all(const DeviceVarlenAllToAll& desc, CudaExecutionView execution,
                                CommExecutionHint hint) const {
    auto& p = *impl_;
    p.ready(execution);
    if (size() <= 1) return;
    if (!p.requirements.variable_all_to_all || !p.routing.variable_all_to_all)
        throw std::logic_error("variable_all_to_all has no prepared communication backend");
    const auto& limit = *p.requirements.variable_all_to_all;
    if (!desc.send_bytes_dev || !desc.recv_bytes_dev)
        throw std::invalid_argument("variable_all_to_all requires device send/recv byte pointers");
    if (desc.max_peer_send_bytes > limit.max_peer_send_bytes ||
        desc.max_peer_receive_bytes > limit.max_peer_receive_bytes)
        throw std::invalid_argument("variable_all_to_all exceeds prepared peer capacity");
    if (desc.max_peer_send_bytes && !desc.send_base)
        throw std::invalid_argument("variable_all_to_all send_base is null for non-zero max_send");
    if (desc.max_peer_receive_bytes && !desc.recv_base)
        throw std::invalid_argument("variable_all_to_all recv_base is null for non-zero max_recv");
    auto& route = p.backend(*p.routing.variable_all_to_all);
    route.implementation->variable_all_to_all(desc, execution, hint);
    p.observe(route, 4, 0);
    p.observe(route, 5, 0);
}

bool Group::supports_graph_gating() const noexcept { return size() <= 1 || impl_->graph_gating; }

CommunicationGraphWork Group::captured_work() const {
    if (!impl_->capture) throw std::logic_error("no active communication graph capture");
    return *impl_->capture;
}

void Group::record_graph(CommunicationGraphWork& into, const std::function<void()>& body) const {
    if (impl_->capture) throw std::logic_error("communication capture is already active");
    into.clear();
    for (const auto& route : impl_->backends) into.push_back({route.statistics.backend, {}});

    struct Recording {
        Impl& owner;

        ~Recording() { owner.capture = nullptr; }
    } recording{*impl_};

    impl_->capture = &into;
    body();
}

void Group::replayed(const CommunicationGraphWork& work) const noexcept {
    for (auto& route : impl_->backends) {
        route.implementation->wake();
        for (const auto& value : work)
            if (value.backend == route.statistics.backend) route.statistics.graph.add(value.work);
    }
}

struct CommunicationContext::Impl {
    const DeviceContext& device;
    const ExecutionTopology& topology;
    RankId rank;
    std::shared_ptr<std::atomic<bool>> stop;
    NativeProgressSlot native_progress;
    CommunicationPolicy policy = CommunicationPolicy::Auto;
    std::vector<std::unique_ptr<Group>> groups;
    DeviceBuffer warmup;

    Impl(const DeviceContext& device, const ExecutionTopology& topology, RankId rank,
         std::shared_ptr<std::atomic<bool>> stop)
        : device(device), topology(topology), rank(rank),
          stop(stop ? std::move(stop) : std::make_shared<std::atomic<bool>>(false)) {}
};

CommunicationContext::CommunicationContext(const DeviceContext& device,
                                           const ExecutionTopology& topology, RankId rank,
                                           std::shared_ptr<std::atomic<bool>> stop,
                                           CommunicationPolicy policy)
    : impl_(std::make_unique<Impl>(device, topology, rank, std::move(stop))) {
    impl_->policy = policy;
    for (const auto& description : topology.groups) {
        if (std::find(description.members.begin(), description.members.end(), rank) ==
            description.members.end())
            continue;
        auto group_impl         = std::make_unique<Group::Impl>();
        group_impl->description = description;
        group_impl->owner       = this;
        group_impl->rank        = description.index(rank);
        group_impl->device      = device.device();
        group_impl->fabric_profile = probe_initial_fabric_profile(
            device, description, policy,
            topology.group_fabric_profile(
                description.id, static_cast<std::uint32_t>(device.multiprocessor_count())));
        group_impl->stop = impl_->stop;
        impl_->groups.push_back(std::unique_ptr<Group>(new Group(std::move(group_impl))));
    }
}

CommunicationContext::~CommunicationContext() { abort(); }

CommunicationPreparation CommunicationContext::prepare(std::span<const GroupRequirements> needs,
                                                       CommunicationPolicy policy) {
    check();
    auto& ctx  = *impl_;
    ctx.policy = policy;
    std::set<GroupId> seen;
    for (const auto& requirement : needs) {
        (void)group(requirement.group);
        if (!seen.insert(requirement.group).second)
            throw std::invalid_argument("duplicate communication group requirements");
    }
    const auto active_groups =
        std::count_if(needs.begin(), needs.end(), [](const auto& r) { return !r.empty(); });
    const auto lane_budget =
        ctx.device.multiprocessor_count() / std::max<std::size_t>(1, active_groups);
    CommunicationPreparation result{ctx.rank, {}, policy};
    for (auto& group : ctx.groups) {
        auto& p = *group->impl_;
        if (p.state != Group::Impl::State::Created)
            throw std::logic_error("communication resources were already prepared");
        const auto found = std::find_if(needs.begin(), needs.end(),
                                        [&](const auto& r) { return r.group == group->id(); });
        p.requirements   = found == needs.end() ? GroupRequirements{group->id(), {}, {}} : *found;
        normalize(p.requirements, p.description, p.rank);
        auto& prepared = result.groups.emplace_back(GroupPreparation{p.requirements, {}});
        // Lazy group creation: groups with no declared communication work create zero backends.
        if (group->size() > 1 && !p.requirements.empty()) {
            if (policy != CommunicationPolicy::Nccl) {
                auto backend = ctx.native_progress.make_backend(ctx.device, p.description, p.rank,
                                                                lane_budget, ctx.stop);
                if (backend) {
                    auto connection = backend->prepare(p.requirements);
                    if (!connection.data.empty()) {
                        prepared.connections.push_back(std::move(connection));
                        p.backends.push_back(
                            {std::move(backend), {.backend = CommunicationBackend::Native}});
                    }
                }
            }
            if (policy != CommunicationPolicy::Native) {
                auto backend = detail::make_nccl_backend(p.description, p.rank, ctx.stop);
                prepared.connections.push_back(backend->prepare(p.requirements));
                p.backends.push_back({std::move(backend), {.backend = CommunicationBackend::Nccl}});
            }
        }
        p.state = Group::Impl::State::Prepared;
    }
    return result;
}

CommunicationPreparation
CommunicationContext::select(std::span<const CommunicationPreparation> peers,
                             std::chrono::steady_clock::time_point deadline) {
    check();
    auto& ctx = *impl_;
    validate_communication_preparation(ctx.topology, peers);
    CommunicationPreparation selected{ctx.rank, {}, ctx.policy};
    for (auto& group : ctx.groups) {
        auto& p = *group->impl_;
        if (p.state != Group::Impl::State::Prepared)
            throw std::logic_error("communication connection precedes local preparation");
        std::erase_if(p.backends, [&](const auto& route) {
            return std::any_of(
                p.description.members.begin(), p.description.members.end(), [&](RankId rank) {
                    const auto peer         = std::find_if(peers.begin(), peers.end(),
                                                           [&](const auto& r) { return r.rank == rank; });
                    const auto& connections = prepared_group(*peer, group->id()).connections;
                    return std::none_of(connections.begin(), connections.end(), [&](const auto& c) {
                        return c.backend == route.statistics.backend;
                    });
                });
        });
        for (auto& route : p.backends) route.implementation->resolve(peers, deadline);
        std::erase_if(p.backends, [&](const auto& route) {
            if (route.statistics.backend != CommunicationBackend::Native) return false;
            if (!p.requirements.peers.empty() &&
                route.implementation->supports_peers(p.requirements.peers))
                return false;
            if (p.requirements.variable_all_to_all &&
                route.implementation->supports_variable_all_to_all(
                    *p.requirements.variable_all_to_all))
                return false;
            return std::none_of(p.requirements.collectives.begin(),
                                p.requirements.collectives.end(), [&](const auto& r) {
                                    return route.implementation->supports(
                                        {r.operation, r.dtype, r.min_count, r.reduction, r.root});
                                });
        });
        const bool peer_work = std::any_of(
            p.description.members.begin(), p.description.members.end(), [&](RankId rank) {
                const auto peer = std::find_if(peers.begin(), peers.end(),
                                               [&](const auto& v) { return v.rank == rank; });
                return !prepared_group(*peer, group->id()).requirements.peers.empty();
            });
        std::vector<detail::Backend*> candidates;
        for (const auto& route : p.backends) candidates.push_back(route.implementation.get());
        p.routing =
            detail::select_routing(p.requirements, p.description, ctx.policy, candidates, peer_work);
        p.graph_gating = detail::supports_graph_gating(p.routing, candidates);
        auto& description =
            selected.groups.emplace_back(GroupPreparation{p.requirements, {}, p.routing});
        std::vector<Group::Impl::BackendState> used;
        for (auto& route : p.backends) {
            const auto kind = route.statistics.backend;
            GroupRequirements work{group->id(), {}, {}};
            for (const auto& assigned : p.routing.collectives)
                if (assigned.backend == kind) work.collectives.push_back(assigned.counts);
            if (p.routing.peers == kind) work.peers = p.requirements.peers;
            if (p.routing.variable_all_to_all == kind)
                work.variable_all_to_all = p.requirements.variable_all_to_all;
            if (work.collectives.empty() && p.routing.peers != kind &&
                p.routing.variable_all_to_all != kind)
                continue;
            description.connections.push_back(route.implementation->configure(work));
            used.push_back(std::move(route));
        }
        p.backends = std::move(used);
        p.state    = Group::Impl::State::Selected;
    }
    return selected;
}

void CommunicationContext::connect(std::span<const CommunicationPreparation> peers,
                                   std::chrono::steady_clock::time_point deadline) {
    check();
    auto& ctx = *impl_;
    validate_communication_preparation(ctx.topology, peers);
    std::size_t warmup_bytes = 0;
    for (auto& group : ctx.groups) {
        auto& p = *group->impl_;
        if (p.state != Group::Impl::State::Selected)
            throw std::logic_error("communication connection precedes selection");
        for (const auto rank : p.description.members) {
            const auto peer      = std::find_if(peers.begin(), peers.end(),
                                                [&](const auto& v) { return v.rank == rank; });
            const auto& selected = prepared_group(*peer, group->id());
            if (selected.routing != p.routing)
                throw std::invalid_argument(
                    "selected communication routing differs from local plan");
            const auto& connections = selected.connections;
            if (connections.size() != p.backends.size() ||
                std::any_of(p.backends.begin(), p.backends.end(), [&](const auto& route) {
                    return std::none_of(connections.begin(), connections.end(), [&](const auto& c) {
                        return c.backend == route.statistics.backend;
                    });
                }))
                throw std::invalid_argument("selected communication backends differ across ranks");
        }
        for (auto& route : p.backends) {
            route.implementation->connect(peers, deadline);
            warmup_bytes = std::max(warmup_bytes, route.implementation->warmup_bytes());
        }
        const auto pre_connect_profile = p.fabric_profile;
        GroupFabricProfile post_profile = pre_connect_profile;
        for (const auto& route : p.backends)
            post_profile = route.implementation->fabric_profile_override(post_profile);
        // Post-connect backend overrides must never silently revoke capabilities or flip the
        // fabric decision that memory planning and GroupRequirements already committed to.
        if (p.requirements.variable_all_to_all.has_value() &&
            !post_profile.supports_device_varlen_a2a) {
            throw std::logic_error(
                "communication backend revoked supports_device_varlen_a2a after connect(); "
                "report static fabric capabilities via probe_fabric_profile() before prepare()");
        }
        p.fabric_profile = post_profile;
        p.state = Group::Impl::State::Connected;
    }
    ctx.warmup = DeviceBuffer(ctx.device.device(), warmup_bytes);
}

void CommunicationContext::warmup() {
    check();
    auto& ctx = *impl_;
    ctx.native_progress.start();
    set_active(true);
    for (auto& group : ctx.groups) {
        auto& p = *group->impl_;
        if (p.state != Group::Impl::State::Connected)
            throw std::logic_error("communication warmup precedes connection");
        for (auto& route : p.backends)
            route.implementation->warmup(ctx.warmup.span(), ctx.device.execution_view());
        p.state = Group::Impl::State::Ready;
    }
    ctx.warmup = {};
    sample_startup_memory();
    set_active(false);
}

void CommunicationContext::set_active(bool active) noexcept {
    impl_->native_progress.set_active(active);
}

const Group& CommunicationContext::group(GroupId id) const {
    for (const auto& group : impl_->groups)
        if (group->id() == id) return *group;
    throw std::invalid_argument("group is not present on this rank");
}

void CommunicationContext::request_stop() noexcept {
    impl_->stop->store(true, std::memory_order_release);
}

void CommunicationContext::check() {
    impl_->native_progress.check();
    if (impl_->stop->load(std::memory_order_acquire))
        throw std::runtime_error("communication stopped");
    for (const auto& group : impl_->groups)
        for (const auto& route : group->impl_->backends) route.implementation->check();
}

void CommunicationContext::abort() noexcept {
    request_stop();
    impl_->native_progress.stop();
    for (auto& group : impl_->groups) {
        group->impl_->clear_windows();
        for (auto& route : group->impl_->backends) route.implementation->abort();
        group->impl_->state = Group::Impl::State::Closed;
    }
}

void CommunicationContext::close(std::chrono::steady_clock::time_point deadline) {
    for (auto& group : impl_->groups) {
        group->impl_->clear_windows();
        for (auto& route : group->impl_->backends) route.implementation->close(deadline);
        group->impl_->state = Group::Impl::State::Closed;
    }
    impl_->native_progress.stop();
    request_stop();
}

void CommunicationContext::sample_startup_memory() {
    for (auto& group : impl_->groups)
        for (auto& route : group->impl_->backends)
            route.statistics.memory = route.implementation->memory();
}

std::vector<CommunicationStatistics> CommunicationContext::statistics() const {
    std::vector<CommunicationStatistics> result;
    for (const auto& group : impl_->groups) result.push_back(group->statistics());
    return result;
}

void CommunicationContext::reset_statistics() {
    for (auto& group : impl_->groups)
        for (auto& route : group->impl_->backends) {
            route.statistics.eager = {};
            route.statistics.graph = {};
        }
}

void CommunicationContext::observe_totals(CommunicationWork& eager,
                                          CommunicationWork& graph) const noexcept {
    eager = {};
    graph = {};
    for (const auto& group : impl_->groups)
        for (const auto& route : group->impl_->backends) {
            eager.add(route.statistics.eager);
            graph.add(route.statistics.graph);
        }
}

} // namespace ninfer::distributed
