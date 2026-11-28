#include "distributed/bootstrap.h"

#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <climits>
#include <deque>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>

namespace ninfer::distributed {
namespace {

std::uint64_t new_epoch() {
    std::random_device random;
    const auto value = (std::uint64_t(random()) << 32) | random();
    return value ? value : 1;
}

Deadline deadline(std::uint32_t ms) {
    return std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
}

template <class Sender>
void send_control(Sender& transport, std::uint64_t epoch, std::span<const RankId> ranks,
                  wire::Kind kind, wire::Bytes payload = {}) {
    auto message = std::make_shared<wire::Message>(wire::Message{kind, epoch, std::move(payload)});
    std::vector<OutgoingMessage> messages;
    messages.reserve(ranks.size());
    for (auto rank : ranks) messages.push_back({rank, message});
    if (!transport.try_send(messages, Traffic::Continuation))
        throw std::runtime_error("control continuation capacity exhausted");
}

struct PeerState {
    std::array<std::optional<StartupEvent>, kStartupPhaseCount> phases;
    std::optional<Deadline> failed_at;
    std::string error;
    bool joined = false, receive_closed = false, ready = false;
    std::uint32_t attempt = 0;
};

struct ReplicaChannel {
    ReplicaTopology replica;
    std::uint32_t failure_domain_id = 0;
    std::uint64_t epoch             = 0;
    std::uint32_t shutdown_timeout_ms = 30'000;
    ExecutionTopology topology;
    StartupObserver observer;
    std::shared_ptr<NodeProcessSupervisor> supervisor;
    std::unique_ptr<Transport> transport = std::make_unique<Transport>();
    std::vector<RankId> ranks;
    std::map<RankId, PeerState> peers;
    std::deque<IncomingMessage> inbox;
    std::string primary_error;
    bool device_allocation_failure = false;
    bool io_started = false, closing = false, closed = false;

    std::string context(RankId rank, std::optional<StartupEvent> event = {}) const {
        std::string result = "rank " + std::to_string(rank) + " (node " +
                             std::to_string(topology.rank(rank).node) + ")";
        if (!event) {
            const auto it = peers.find(rank);
            if (it != peers.end() && !it->second.ready)
                for (const auto& phase : it->second.phases)
                    if (phase && (!event || phase->invocation > event->invocation)) event = phase;
        }
        if (event)
            result += ", " + std::string(startup_phase_name(event->phase)) + ", attempt " +
                      std::to_string(event->attempt + 1);
        return result;
    }

    void publish(RankId rank, std::span<const std::byte> snapshot) {
        auto& peer = peers[rank];
        for (auto event : decode_startup(snapshot)) {
            if (event.attempt < peer.attempt) continue;
            if (event.attempt > peer.attempt) {
                peer.attempt = event.attempt;
                peer.phases  = {};
            }
            auto& previous = peer.phases[static_cast<std::size_t>(event.phase)];
            if (previous && !startup_event_follows(event, *previous)) continue;
            event.origin = StartupOrigin{rank, topology.rank(rank).node};
            previous     = event;
            publish_startup_event(observer, event);
        }
    }

    void drain() {
        while (auto event = transport->poll()) {
            if (auto* status = std::get_if<PeerStatus>(&*event)) {
                if (status->stopped && closing) continue;
                auto& peer = peers[status->peer];
                if (!peer.failed_at) peer.failed_at = std::chrono::steady_clock::now();
                peer.receive_closed |= status->receive_closed;
                peer.error = status->stopped ? "worker stopped unexpectedly" : status->error;
                continue;
            }
            auto incoming = std::move(std::get<IncomingMessage>(*event));
            if (!primary_error.empty()) continue;
            auto& message = incoming.message;
            if (message.epoch != epoch)
                throw std::runtime_error(context(incoming.peer) + ": stale execution epoch");
            if (message.kind == wire::Kind::Failed) {
                const auto report = decode_failure(message.payload);
                if (primary_error.empty()) {
                    primary_error = context(incoming.peer, report.startup) + ": " + report.reason;
                    device_allocation_failure = report.device_allocation;
                }
            } else if (message.kind == wire::Kind::StartupProgress) {
                publish(incoming.peer, message.payload);
            } else {
                if (startup_reply(message.kind)) {
                    wire::Decoder in(message.payload);
                    const auto snapshot = in.bytes();
                    publish(incoming.peer, snapshot);
                    message.payload.consume_prefix(sizeof(std::uint64_t) + snapshot.size());
                }
                if (message.kind == wire::Kind::Ready) peers[incoming.peer].ready = true;
                inbox.push_back(std::move(incoming));
            }
        }
    }

    [[noreturn]] void raise_failure() const {
        if (device_allocation_failure) throw RankDeviceAllocationError(primary_error);
        throw std::runtime_error(primary_error);
    }

    void progress() {
        if (!primary_error.empty()) raise_failure();
        drain();
        for (auto rank : ranks) {
            if (const auto exit = supervisor->exit_report(rank); exit && !closing) {
                auto& peer = peers[rank];
                if (!peer.failed_at) peer.failed_at = std::chrono::steady_clock::now();
                if (peer.error.empty()) {
                    peer.error = "worker exited with status " + std::to_string(exit->exit_status);
                    if (!exit->log_tail.empty()) peer.error += "\n" + exit->log_tail;
                }
            }
        }
        drain();
        if (primary_error.empty()) {
            const auto now = std::chrono::steady_clock::now();
            for (const auto& [rank, peer] : peers) {
                if (!peer.failed_at) continue;
                // A child exit or failed write does not finish the receive stream: its last
                // complete Failed frame takes precedence over the transport/process symptom.
                if ((!io_started || !peer.joined || peer.receive_closed) && !transport->receiving())
                    primary_error = context(rank) + ": " + peer.error;
                else if (now - *peer.failed_at >= std::chrono::milliseconds(shutdown_timeout_ms))
                    primary_error = context(rank) + ": " + peer.error +
                                    "; control receive did not finish before shutdown timeout";
                if (!primary_error.empty()) break;
            }
            if (primary_error.empty()) primary_error = transport->failure();
        }
        if (!primary_error.empty()) raise_failure();
    }

    std::optional<IncomingMessage> poll() {
        if (inbox.empty()) progress();
        if (inbox.empty()) return {};
        auto result = std::move(inbox.front());
        inbox.pop_front();
        return result;
    }

    bool try_send(std::span<const OutgoingMessage> messages, Traffic traffic) {
        try {
            return transport->try_send(messages, traffic);
        } catch (const std::runtime_error&) {
            if (!transport->failure_signal()->load(std::memory_order_acquire)) throw;
            const auto until = deadline(shutdown_timeout_ms);
            do {
                progress();
                wait(std::chrono::milliseconds(5));
            } while (std::chrono::steady_clock::now() < until);
            throw;
        }
    }

    void wait(std::chrono::milliseconds timeout) const {
        if (!inbox.empty()) return;
        std::array<pollfd, 2> pollers{
            {{transport->poll_fd(), POLLIN, 0}, {supervisor->exit_poll_fd(), POLLIN, 0}}};
        const int ms = timeout.count() < 0
                           ? -1
                           : static_cast<int>(std::min<std::int64_t>(timeout.count(), INT_MAX));
        while (::poll(pollers.data(), pollers.size(), ms) < 0 && errno == EINTR) {}
    }

    std::vector<IncomingMessage> await(wire::Kind kind, Deadline until) {
        std::set<RankId> pending(ranks.begin(), ranks.end());
        std::vector<IncomingMessage> result;
        while (!pending.empty()) {
            auto event = poll();
            if (!event) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= until) {
                    std::string error = "distributed control timed out waiting for";
                    for (auto rank : pending) error += " [" + context(rank) + "]";
                    throw std::runtime_error(error);
                }
                const auto rem =
                    std::chrono::duration_cast<std::chrono::milliseconds>(until - now);
                wait(std::min(rem + std::chrono::milliseconds(1), std::chrono::milliseconds(50)));
                continue;
            }
            if (closing && (event->message.kind == wire::Kind::Progress ||
                            event->message.kind == wire::Kind::Observation))
                continue;
            if (event->message.kind != kind || !pending.erase(event->peer))
                throw std::runtime_error(
                    "rank " + std::to_string(event->peer) + " returned message " +
                    std::to_string(static_cast<unsigned>(event->message.kind)) +
                    " while awaiting " + std::to_string(static_cast<unsigned>(kind)));
            result.push_back(std::move(*event));
        }
        return result;
    }

    void shutdown() {
        if (closed) return;
        closing = true;
        try {
            send_control(*this, epoch, ranks, wire::Kind::Shutdown);
            (void)await(wire::Kind::Stopped, deadline(shutdown_timeout_ms));
            transport->close();
            const auto until = deadline(shutdown_timeout_ms);
            for (auto rank : ranks) {
                while (!supervisor->exit_report(rank) && std::chrono::steady_clock::now() < until)
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                const auto exit = supervisor->exit_report(rank);
                if (!exit) throw std::runtime_error("worker did not exit after shutdown");
                if (exit->exit_status != 0)
                    throw std::runtime_error("worker failed during shutdown");
            }
            closed = true;
        } catch (const std::exception& e) {
            fail(e.what());
            throw;
        }
    }

    void fail(std::string_view message) noexcept {
        if (closed) return;
        closing = true;
        try {
            if (primary_error.empty()) primary_error = message;
            if (io_started) {
                for (auto rank : ranks) {
                    try {
                        const std::array target{rank};
                        send_control(*transport, epoch, target, wire::Kind::Failed,
                                     encode_failure({primary_error, {}}));
                    } catch (...) {}
                }
                const auto until = deadline(1000);
                while (transport->sending() && transport->failure().empty() &&
                       std::chrono::steady_clock::now() < until)
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        } catch (...) {}
        transport->close();
        const auto until = deadline(1000);
        for (auto rank : ranks) {
            while (!supervisor->exit_report(rank) && std::chrono::steady_clock::now() < until)
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        supervisor->terminate_domain(failure_domain_id);
        closed = true;
    }
};

} // namespace

struct ReplicaGroup::Impl {
    std::unique_ptr<ReplicaChannel> channel;

    ~Impl() {
        if (channel && !channel->closed) channel->fail("replica execution group released");
    }
};

ReplicaGroup::ReplicaGroup(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

ReplicaGroup::~ReplicaGroup() = default;

void ReplicaGroup::reserve_control_capacity(const TransportLimits& limits) {
    impl_->channel->transport->reserve_capacity(limits);
}

TransportLimits ReplicaGroup::limits() const { return impl_->channel->transport->limits(); }

bool ReplicaGroup::try_send(std::span<const OutgoingMessage> messages, Traffic traffic) {
    return impl_->channel->try_send(messages, traffic);
}

std::optional<IncomingMessage> ReplicaGroup::poll() { return impl_->channel->poll(); }

void ReplicaGroup::progress() { impl_->channel->progress(); }

int ReplicaGroup::poll_fd() const noexcept { return impl_->channel->transport->poll_fd(); }

int ReplicaGroup::process_exit_fd() const noexcept {
    return impl_->channel->supervisor->exit_poll_fd();
}

void ReplicaGroup::wait(std::chrono::milliseconds timeout) const { impl_->channel->wait(timeout); }

const ExecutionTopology& ReplicaGroup::topology() const noexcept {
    return impl_->channel->topology;
}

const ReplicaTopology& ReplicaGroup::replica() const noexcept { return impl_->channel->replica; }

std::span<const RankId> ReplicaGroup::controlled_ranks() const noexcept {
    return impl_->channel->ranks;
}

std::uint32_t ReplicaGroup::failure_domain_id() const noexcept {
    return impl_->channel->failure_domain_id;
}

std::uint64_t ReplicaGroup::epoch() const noexcept { return impl_->channel->epoch; }

std::chrono::milliseconds ReplicaGroup::shutdown_timeout() const noexcept {
    return std::chrono::milliseconds(impl_->channel->shutdown_timeout_ms);
}

Transport& ReplicaGroup::transport() noexcept { return *impl_->channel->transport; }

void ReplicaGroup::shutdown() { impl_->channel->shutdown(); }

void ReplicaGroup::fail(std::string_view message) noexcept { impl_->channel->fail(message); }

struct ExecutionGroup::Impl {
    Impl(DeploymentOptions options, ExecutionTopology topology, StartupObserver observer,
         WorkerProcess::LogSink sink)
        : options(std::move(options)), topology(std::move(topology)), observer(std::move(observer)),
          epoch(new_epoch()), supervisor(std::make_shared<NodeProcessSupervisor>(std::move(sink))) {
        this->topology.validate(this->options);
        const std::size_t replica_count =
            this->topology.replicas.empty() ? 1U : this->topology.replicas.size();
        channels.resize(replica_count);
        for (std::size_t r = 0; r < replica_count; ++r) {
            auto ch                 = std::make_unique<ReplicaChannel>();
            ch->epoch               = epoch;
            ch->shutdown_timeout_ms = this->options.shutdown_timeout_ms;
            ch->topology            = this->topology;
            ch->observer            = this->observer;
            ch->supervisor          = supervisor;
            if (!this->topology.replicas.empty()) {
                ch->replica           = this->topology.replicas[r];
                ch->failure_domain_id = ch->replica.failure_domain_id;
                ch->ranks             = ch->replica.ranks;
            } else {
                ch->replica.replica_id        = 0;
                ch->replica.failure_domain_id = 0;
                ch->replica.tp_size           = this->options.parallel.tp;
                ch->replica.pp_size           = this->options.parallel.pp;
                ch->replica.adp_size          = this->options.parallel.adp;
                ch->replica.ep_size           = this->options.parallel.ep;
                ch->replica.output_rank       = this->topology.output_rank;
                for (const auto& id : this->topology.ranks) ch->ranks.push_back(id.rank);
                ch->replica.ranks     = ch->ranks;
                ch->failure_domain_id = 0;
            }
            for (auto rank : ch->ranks) {
                rank_to_replica[rank] = static_cast<std::uint32_t>(r);
                all_ranks.push_back(rank);
            }
            channels[r] = std::move(ch);
        }
    }

    ~Impl() {
        if (!closed) fail("coordinator execution group released");
    }

    ReplicaChannel& channel_of(RankId rank) {
        const auto rep = rank_to_replica.at(rank);
        if (!channels[rep]) throw std::logic_error("replica control channel was already extracted");
        return *channels[rep];
    }

    void start(std::span<const std::string> arguments) {
        Endpoint tcp{Endpoint::Kind::Tcp, options.control_host, options.control_port};
        Endpoint unix_endpoint{
            Endpoint::Kind::Unix,
            "@ninfer-" + std::to_string(::getpid()) + "-" + std::to_string(epoch), 0};
        auto tcp_listener  = distributed::listen(tcp);
        auto unix_listener = distributed::listen(unix_endpoint);

        std::map<std::uint32_t, std::uint32_t> workers_per_node;
        for (const auto& rank : topology.ranks) ++workers_per_node[rank.node];

        std::vector<WorkerSpawnSpec> specs;
        specs.reserve(topology.ranks.size());
        for (const auto& rank : topology.ranks) {
            const auto node = std::find_if(options.nodes.begin(), options.nodes.end(),
                                           [&](const auto& n) { return n.id == rank.node; });
            const bool local = node->id == options.coordinator_node;
            WorkerBootstrap bootstrap{epoch,
                                      rank,
                                      local ? unix_endpoint : tcp,
                                      options.connect_timeout_ms,
                                      node->artifact,
                                      {},
                                      options.shutdown_timeout_ms,
                                      workers_per_node[rank.node],
                                      options.communication_policy};
            const auto dom = channels[rank_to_replica.at(rank.rank)]->failure_domain_id;
            specs.push_back({*node, std::move(bootstrap), dom, local});
        }
        try {
            supervisor->launch_all(std::move(specs), arguments);
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("worker process launch: ") + e.what());
        }

        const auto until = deadline(options.connect_timeout_ms);
        std::set<RankId> joined;
        while (joined.size() != all_ranks.size()) {
            progress();
            if (std::chrono::steady_clock::now() >= until) {
                std::string error = "worker registration timed out waiting for";
                for (auto rank : all_ranks)
                    if (!joined.contains(rank)) error += " [" + channel_of(rank).context(rank) + "]";
                throw std::runtime_error(error);
            }
            std::array<pollfd, 3> listeners{{{tcp_listener.fd(), POLLIN, 0},
                                             {unix_listener.fd(), POLLIN, 0},
                                             {supervisor->exit_poll_fd(), POLLIN, 0}}};
            const int status = ::poll(listeners.data(), listeners.size(), 50);
            if (status < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("worker listener poll failed");
            }
            for (std::size_t i = 0; i < 2; ++i) {
                if (!(listeners[i].revents & POLLIN)) continue;
                auto socket = distributed::accept(i ? unix_listener : tcp_listener, until);
                auto hello  = receive_message(socket, until, 1024);
                if (hello.kind != wire::Kind::Join || hello.epoch != epoch)
                    throw std::runtime_error("worker registration identity mismatch");
                wire::Decoder input(hello.payload);
                const auto rank   = input.u32();
                const auto node   = input.u32();
                const auto device = input.i32();
                const auto pid    = input.u64();
                input.finish();
                const auto& identity = topology.rank(rank);
                if (identity.node != node || identity.device != device || !pid ||
                    !joined.insert(rank).second)
                    throw std::runtime_error("worker joined with an unexpected identity");
                auto& ch = channel_of(rank);
                ch.transport->add(rank, std::move(socket));
                ch.peers[rank].joined = true;
            }
        }
        for (auto& ch : channels) {
            ch->transport->start();
            ch->io_started = true;
        }
        wire::Encoder encoded;
        wire::encode(encoded, topology);
        auto topo_bytes = std::move(encoded).take();
        auto topo_msg   = std::make_shared<wire::Message>(
            wire::Message{wire::Kind::Topology, epoch, std::move(topo_bytes)});
        std::vector<OutgoingMessage> topo_sends;
        topo_sends.reserve(all_ranks.size());
        for (auto rank : all_ranks) topo_sends.push_back({rank, topo_msg});
        if (!try_send(topo_sends, Traffic::Continuation))
            throw std::runtime_error("control continuation capacity exhausted during topology");
        (void)receive_all(wire::Kind::Prepared,
                          std::chrono::milliseconds(options.connect_timeout_ms));
        auto conn_msg =
            std::make_shared<wire::Message>(wire::Message{wire::Kind::Connected, epoch, {}});
        std::vector<OutgoingMessage> conn_sends;
        conn_sends.reserve(all_ranks.size());
        for (auto rank : all_ranks) conn_sends.push_back({rank, conn_msg});
        if (!try_send(conn_sends, Traffic::Continuation))
            throw std::runtime_error("control continuation capacity exhausted during connect");
    }

    void progress() {
        for (auto& ch : channels)
            if (ch && !ch->closed) ch->progress();
    }

    std::optional<IncomingMessage> poll() {
        const std::size_t n = channels.size();
        for (std::size_t offset = 0; offset < n; ++offset) {
            const std::size_t idx = (poll_cursor + offset) % n;
            if (!channels[idx] || channels[idx]->closed) continue;
            if (auto msg = channels[idx]->poll()) {
                poll_cursor = (idx + 1) % n;
                return msg;
            }
        }
        return std::nullopt;
    }

    bool try_send(std::span<const OutgoingMessage> messages, Traffic traffic) {
        if (messages.empty()) return true;
        if (channels.size() == 1 && channels[0]) return channels[0]->try_send(messages, traffic);
        std::map<std::uint32_t, std::vector<OutgoingMessage>> grouped;
        for (const auto& m : messages) grouped[rank_to_replica.at(m.peer)].push_back(m);
        std::vector<Transport::SendBatch> batches;
        batches.reserve(grouped.size());
        for (const auto& [rep, list] : grouped) {
            if (!channels[rep]) throw std::logic_error("replica transport was already extracted");
            batches.push_back({channels[rep]->transport.get(), list});
        }
        try {
            return Transport::try_send_all(batches, traffic);
        } catch (const std::runtime_error&) {
            progress();
            throw;
        }
    }

    void wait(std::chrono::milliseconds timeout) const {
        for (const auto& ch : channels)
            if (ch && !ch->inbox.empty()) return;
        std::vector<pollfd> pollers;
        pollers.reserve(channels.size() + 1);
        pollers.push_back({supervisor->exit_poll_fd(), POLLIN, 0});
        for (const auto& ch : channels)
            if (ch && !ch->closed) pollers.push_back({ch->transport->poll_fd(), POLLIN, 0});
        const int ms = timeout.count() < 0
                           ? -1
                           : static_cast<int>(std::min<std::int64_t>(timeout.count(), INT_MAX));
        while (::poll(pollers.data(), pollers.size(), ms) < 0 && errno == EINTR) {}
    }

    std::vector<IncomingMessage> receive_all(wire::Kind kind, std::chrono::milliseconds timeout) {
        const auto until = std::chrono::steady_clock::now() + timeout;
        std::set<RankId> pending;
        for (const auto& ch : channels)
            if (ch && !ch->closed)
                for (auto r : ch->ranks) pending.insert(r);
        std::vector<IncomingMessage> result;
        while (!pending.empty()) {
            auto event = poll();
            if (!event) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= until) {
                    std::string error = "distributed startup timed out waiting for";
                    for (auto rank : pending) error += " [" + channel_of(rank).context(rank) + "]";
                    throw std::runtime_error(error);
                }
                const auto rem =
                    std::chrono::duration_cast<std::chrono::milliseconds>(until - now);
                wait(std::min(rem + std::chrono::milliseconds(1), std::chrono::milliseconds(50)));
                continue;
            }
            if (event->message.kind != kind || !pending.erase(event->peer))
                throw std::runtime_error(
                    "rank " + std::to_string(event->peer) + " returned message " +
                    std::to_string(static_cast<unsigned>(event->message.kind)) +
                    " while awaiting " + std::to_string(static_cast<unsigned>(kind)));
            result.push_back(std::move(*event));
        }
        return result;
    }

    void shutdown() {
        if (closed) return;
        for (auto& ch : channels)
            if (ch && !ch->closed) ch->shutdown();
        closed = true;
    }

    void fail(std::string_view message) noexcept {
        if (closed) return;
        for (auto& ch : channels)
            if (ch && !ch->closed) ch->fail(message);
        closed = true;
    }

    DeploymentOptions options;
    ExecutionTopology topology;
    StartupObserver observer;
    std::uint64_t epoch;
    std::shared_ptr<NodeProcessSupervisor> supervisor;
    std::vector<std::unique_ptr<ReplicaChannel>> channels;
    std::map<RankId, std::uint32_t> rank_to_replica;
    std::vector<RankId> all_ranks;
    std::size_t poll_cursor = 0;
    bool closed             = false;
};

ExecutionGroup::ExecutionGroup(DeploymentOptions options, ExecutionTopology topology,
                               StartupObserver observer, WorkerProcess::LogSink sink,
                               std::span<const std::string> arguments)
    : impl_(std::make_unique<Impl>(std::move(options), std::move(topology), std::move(observer),
                                   std::move(sink))) {
    impl_->start(arguments);
}

ExecutionGroup::~ExecutionGroup() = default;

void ExecutionGroup::reserve_control_capacity(const TransportLimits& limits) {
    for (auto& ch : impl_->channels)
        if (ch) ch->transport->reserve_capacity(limits);
}

TransportLimits ExecutionGroup::limits() const {
    for (const auto& ch : impl_->channels)
        if (ch) return ch->transport->limits();
    return {};
}

bool ExecutionGroup::try_send(std::span<const OutgoingMessage> messages, Traffic traffic) {
    return impl_->try_send(messages, traffic);
}

std::optional<IncomingMessage> ExecutionGroup::poll() { return impl_->poll(); }

std::vector<IncomingMessage> ExecutionGroup::receive_all(wire::Kind kind,
                                                         std::chrono::milliseconds timeout) {
    return impl_->receive_all(kind, timeout);
}

void ExecutionGroup::progress() { impl_->progress(); }

int ExecutionGroup::poll_fd() const noexcept {
    if (impl_->channels.size() == 1 && impl_->channels[0])
        return impl_->channels[0]->transport->poll_fd();
    return -1;
}

int ExecutionGroup::process_exit_fd() const noexcept {
    return impl_->supervisor->exit_poll_fd();
}

void ExecutionGroup::wait(std::chrono::milliseconds timeout) const { impl_->wait(timeout); }

const ExecutionTopology& ExecutionGroup::topology() const noexcept { return impl_->topology; }

std::span<const RankId> ExecutionGroup::controlled_ranks() const noexcept {
    return impl_->all_ranks;
}

std::uint64_t ExecutionGroup::epoch() const noexcept { return impl_->epoch; }

std::chrono::milliseconds ExecutionGroup::shutdown_timeout() const noexcept {
    return std::chrono::milliseconds(impl_->options.shutdown_timeout_ms);
}

std::unique_ptr<ReplicaGroup> ExecutionGroup::extract_replica(std::uint32_t replica_id) {
    if (replica_id >= impl_->channels.size() || !impl_->channels[replica_id])
        throw std::logic_error("replica is invalid or was already extracted");
    auto replica_impl     = std::make_unique<ReplicaGroup::Impl>();
    replica_impl->channel = std::move(impl_->channels[replica_id]);
    if (std::all_of(impl_->channels.begin(), impl_->channels.end(),
                    [](const auto& ch) { return !ch; }))
        impl_->closed = true;
    return std::unique_ptr<ReplicaGroup>(new ReplicaGroup(std::move(replica_impl)));
}

void ExecutionGroup::fail(std::string_view message) noexcept { impl_->fail(message); }

void ExecutionGroup::shutdown() { impl_->shutdown(); }

WorkerConnection::WorkerConnection(WorkerBootstrap bootstrap)
    : bootstrap_(std::move(bootstrap)), transport_(std::make_unique<Transport>()),
      startup_([this](wire::Bytes payload) {
          const std::array messages{OutgoingMessage{
              0, std::make_shared<wire::Message>(wire::Message{
                     wire::Kind::StartupProgress, bootstrap_.epoch, std::move(payload)})}};
          return transport_->try_send(messages, Traffic::Diagnostic);
      }) {
    const auto until = deadline(bootstrap_.connect_timeout_ms);
    auto socket      = distributed::connect(bootstrap_.control, until);
    wire::Encoder hello;
    hello.u32(bootstrap_.identity.rank);
    hello.u32(bootstrap_.identity.node);
    hello.i32(bootstrap_.identity.device);
    hello.u64(::getpid());
    send_message(socket, {wire::Kind::Join, bootstrap_.epoch, std::move(hello).take()}, until);
    transport_->add(0, std::move(socket));
    transport_->start();
    const auto wait_msg = [&]() {
        const auto phase_deadline = deadline(bootstrap_.connect_timeout_ms);
        for (;;) {
            if (auto message = poll()) return std::move(*message);
            const auto now = std::chrono::steady_clock::now();
            if (now >= phase_deadline)
                throw std::runtime_error("worker communication preparation timed out");
            const auto rem =
                std::chrono::duration_cast<std::chrono::milliseconds>(phase_deadline - now);
            transport_->wait(
                std::min(rem + std::chrono::milliseconds(1), std::chrono::milliseconds(50)));
        }
    };
    try {
        auto topology = wait_msg();
        if (topology.kind != wire::Kind::Topology)
            throw std::runtime_error("expected topology installation");
        wire::Decoder input(topology.payload);
        topology_ = wire::decode_topology(input);
        input.finish();
        const auto& rank = topology_.rank(bootstrap_.identity.rank);
        if (rank.node != bootstrap_.identity.node || rank.device != bootstrap_.identity.device)
            throw std::runtime_error("installed topology changed worker placement");
        bootstrap_.identity = rank;
        const auto observer = startup_observer();
        {
            StartupPhaseScope phase(observer, StartupPhase::CudaInitialize);
            device_        = std::make_unique<DeviceContext>(rank.device);
            memory_origin_ = device_memory_snapshot(device_->device());
            phase.complete();
        }
        communication_ = std::make_unique<CommunicationContext>(*device_, topology_, rank.rank,
                                                                transport_->failure_signal());
        send(wire::Kind::Prepared);
        if (wait_msg().kind != wire::Kind::Connected)
            throw std::runtime_error("expected execution group connection completion");
    } catch (const std::exception& e) {
        fail(e.what());
        throw;
    }
}

WorkerConnection::~WorkerConnection() {
    if (!closed_) fail("worker execution owner released");
}

void WorkerConnection::reserve_control_capacity(const TransportLimits& limits) {
    transport_->reserve_capacity(limits);
}

void WorkerConnection::send(wire::Kind kind, wire::Bytes payload, bool continuation) {
    if (!try_send(kind, std::move(payload), continuation))
        throw std::runtime_error("worker continuation capacity exhausted");
}

bool WorkerConnection::try_send(wire::Kind kind, wire::Bytes payload, bool continuation) {
    if (startup_reply(kind)) {
        wire::Encoder out;
        out.bytes(startup_.snapshot());
        out.raw(payload);
        payload = std::move(out).take();
    }
    const std::array messages{OutgoingMessage{0, std::make_shared<wire::Message>(wire::Message{
                                                     kind, bootstrap_.epoch, std::move(payload)})}};
    const bool sent =
        transport_->try_send(messages, continuation ? Traffic::Continuation : Traffic::Work);
    if (sent && kind == wire::Kind::Ready) {
        startup_.close();
        starting_ = false;
    }
    return sent;
}

bool WorkerConnection::try_send_telemetry(wire::Kind kind, wire::Bytes payload) {
    const std::array messages{OutgoingMessage{0, std::make_shared<wire::Message>(wire::Message{
                                                     kind, bootstrap_.epoch, std::move(payload)})}};
    return transport_->try_send(messages, Traffic::Telemetry);
}

std::optional<wire::Message> WorkerConnection::poll() {
    if (starting_) startup_.flush();
    while (auto event = transport_->poll()) {
        if (auto* status = std::get_if<PeerStatus>(&*event)) {
            if (!peer_failure_) receive_deadline_ = deadline(bootstrap_.shutdown_timeout_ms);
            peer_failure_ = *status;
            continue;
        }
        auto message = std::move(std::get<IncomingMessage>(*event).message);
        if (message.epoch != bootstrap_.epoch) throw std::runtime_error("stale coordinator epoch");
        if (message.kind == wire::Kind::Failed)
            throw std::runtime_error("coordinator failed: " +
                                     decode_failure(message.payload).reason);
        return message;
    }
    if (peer_failure_ &&
        (peer_failure_->receive_closed || std::chrono::steady_clock::now() >= receive_deadline_))
        throw std::runtime_error("coordinator: " + peer_failure_->error);
    const auto failure = transport_->failure();
    if (!failure.empty()) throw std::runtime_error(failure);
    return {};
}

int WorkerConnection::poll_fd() const noexcept { return transport_->poll_fd(); }

void WorkerConnection::wait(std::chrono::milliseconds timeout) const { transport_->wait(timeout); }

void WorkerConnection::shutdown() {
    if (closed_) return;
    const auto until = deadline(bootstrap_.shutdown_timeout_ms);
    communication_->close(until);
    send(wire::Kind::Stopped);
    while (transport_->sending() && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    transport_->close();
    closed_ = true;
}

void WorkerConnection::fail(std::string_view message, bool device_allocation) noexcept {
    if (closed_) return;
    if (communication_) communication_->request_stop();
    try {
        send(wire::Kind::Failed,
             encode_failure({std::string(message), startup_.failure_context(), device_allocation}));
        const auto until = deadline(1000);
        while (transport_->sending() && transport_->failure().empty() &&
               std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    } catch (...) {}
    transport_->close();
    startup_.close();
    closed_ = true;
    if (communication_) communication_->abort();
}

} // namespace ninfer::distributed
