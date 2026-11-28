#include "distributed/transport.h"
#include "core/cpu/system.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace ninfer::distributed {
namespace {

[[noreturn]] void socket_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

void wait_socket(int fd, short events, Deadline deadline) {
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) throw std::runtime_error("distributed connection timed out");
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        pollfd poller{fd, events, 0};
        const int result =
            ::poll(&poller, 1, static_cast<int>(std::min<std::int64_t>(ms + 1, 1000)));
        if (result < 0 && errno != EINTR) socket_error("poll");
        if (result > 0) {
            if (poller.revents & POLLNVAL) throw std::runtime_error("closed control socket");
            return;
        }
    }
}

template <class Byte>
void transfer(int fd, std::span<Byte> bytes, Deadline deadline) {
    constexpr bool sending = std::is_const_v<Byte>;
    while (!bytes.empty()) {
        const auto n = [&] {
            if constexpr (sending)
                return ::send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL);
            else
                return ::recv(fd, bytes.data(), bytes.size(), 0);
        }();
        if (n > 0) {
            bytes = bytes.subspan(static_cast<std::size_t>(n));
            continue;
        }
        if (n == 0) throw std::runtime_error("control connection closed");
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) socket_error(sending ? "send" : "recv");
        wait_socket(fd, sending ? POLLOUT : POLLIN, deadline);
    }
}

struct Address {
    sockaddr_storage value{};
    socklen_t size = 0;
};

std::vector<Address> addresses(const Endpoint& endpoint, bool passive) {
    if (endpoint.kind == Endpoint::Kind::Unix) {
        Address out;
        auto& unix_address      = reinterpret_cast<sockaddr_un&>(out.value);
        unix_address.sun_family = AF_UNIX;
        if (endpoint.host.empty() || endpoint.host.size() >= sizeof(unix_address.sun_path))
            throw std::invalid_argument("invalid Unix control address");
        // Abstract Linux addresses have no filesystem entry to unlink.
        if (endpoint.host.front() != '@')
            throw std::invalid_argument("Unix control address must use the abstract namespace");
        std::memcpy(unix_address.sun_path + 1, endpoint.host.data() + 1, endpoint.host.size() - 1);
        out.size = offsetof(sockaddr_un, sun_path) + endpoint.host.size();
        return {out};
    }
    addrinfo hints{};
    hints.ai_family    = AF_UNSPEC;
    hints.ai_socktype  = SOCK_STREAM;
    hints.ai_flags     = passive ? AI_PASSIVE : 0;
    addrinfo* raw      = nullptr;
    const auto service = std::to_string(endpoint.port);
    const int status   = ::getaddrinfo(endpoint.host.empty() ? nullptr : endpoint.host.c_str(),
                                     service.c_str(), &hints, &raw);
    if (status) throw std::runtime_error(std::string("control address: ") + gai_strerror(status));
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> owner(raw, freeaddrinfo);
    std::vector<Address> result;
    for (auto* item = raw; item; item = item->ai_next) {
        Address out;
        if (item->ai_addrlen > sizeof(out.value)) continue;
        std::memcpy(&out.value, item->ai_addr, item->ai_addrlen);
        out.size = item->ai_addrlen;
        result.push_back(out);
    }
    return result;
}

Socket make_socket(const Address& address) {
    const int family = address.value.ss_family;
    Socket result(::socket(family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0));
    if (result.fd() < 0) socket_error("socket");
    if (family != AF_UNIX) {
        const int yes = 1;
        if (::setsockopt(result.fd(), IPPROTO_TCP, TCP_NODELAY, &yes, sizeof(yes)))
            socket_error("TCP_NODELAY");
    }
    return result;
}

Socket make_eventfd() {
    Socket fd(::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC));
    if (fd.fd() < 0) socket_error("eventfd");
    return fd;
}

void write_eventfd(int fd) noexcept {
    const std::uint64_t one = 1;
    while (::write(fd, &one, sizeof(one)) < 0 && errno == EINTR) {}
}

void drain_eventfd(int fd) noexcept {
    std::uint64_t value = 0;
    while (::read(fd, &value, sizeof(value)) < 0 && errno == EINTR) {}
}

struct ReceiveCredits {
    Socket wake{make_eventfd()};
    std::atomic<std::size_t> bytes{0}, count{0};
    std::atomic<std::size_t> diagnostic_bytes{0}, diagnostic_count{0};
    std::atomic<std::size_t> telemetry_bytes{0}, telemetry_count{0};

    void notify() noexcept { write_eventfd(wake.fd()); }
};

enum class ReceiveLane : std::uint8_t { Lossless, Diagnostic, Telemetry };

struct ReceiveReservation {
    std::shared_ptr<ReceiveCredits> owner;
    std::size_t bytes;
    ReceiveLane lane;

    ReceiveReservation(std::shared_ptr<ReceiveCredits> owner, std::size_t bytes, ReceiveLane lane)
        : owner(std::move(owner)), bytes(bytes), lane(lane) {
        counter_bytes().fetch_add(bytes, std::memory_order_relaxed);
        counter_count().fetch_add(1, std::memory_order_relaxed);
    }

    ~ReceiveReservation() {
        counter_bytes().fetch_sub(bytes, std::memory_order_relaxed);
        counter_count().fetch_sub(1, std::memory_order_relaxed);
        owner->notify();
    }

private:
    std::atomic<std::size_t>& counter_bytes() noexcept {
        return lane == ReceiveLane::Diagnostic ? owner->diagnostic_bytes
               : lane == ReceiveLane::Telemetry ? owner->telemetry_bytes
                                                : owner->bytes;
    }

    std::atomic<std::size_t>& counter_count() noexcept {
        return lane == ReceiveLane::Diagnostic ? owner->diagnostic_count
               : lane == ReceiveLane::Telemetry ? owner->telemetry_count
                                                : owner->count;
    }
};

} // namespace

Socket::~Socket() { close(); }

Socket::Socket(Socket&& other) noexcept : fd_(other.release()) {}

Socket& Socket::operator=(Socket&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.release();
    }
    return *this;
}

int Socket::release() noexcept { return std::exchange(fd_, -1); }

void Socket::close() noexcept {
    if (fd_ >= 0) ::close(std::exchange(fd_, -1));
}

Socket listen(Endpoint& endpoint) {
    int last_error = EADDRNOTAVAIL;
    for (const auto& address : addresses(endpoint, true)) {
        auto socket   = make_socket(address);
        const int yes = 1;
        if (::setsockopt(socket.fd(), SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes)))
            socket_error("SO_REUSEADDR");
        if (::bind(socket.fd(), reinterpret_cast<const sockaddr*>(&address.value), address.size)) {
            last_error = errno;
            continue;
        }
        if (::listen(socket.fd(), 64)) socket_error("listen");
        if (endpoint.kind == Endpoint::Kind::Tcp) {
            sockaddr_storage bound{};
            socklen_t size = sizeof(bound);
            if (::getsockname(socket.fd(), reinterpret_cast<sockaddr*>(&bound), &size))
                socket_error("getsockname");
            endpoint.port = bound.ss_family == AF_INET
                                ? ntohs(reinterpret_cast<sockaddr_in&>(bound).sin_port)
                                : ntohs(reinterpret_cast<sockaddr_in6&>(bound).sin6_port);
        }
        return socket;
    }
    throw std::system_error(last_error, std::generic_category(), "bind control listener");
}

Socket accept(const Socket& listener, Deadline deadline) {
    for (;;) {
        const int fd = ::accept4(listener.fd(), nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd >= 0) return Socket(fd);
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) socket_error("accept");
        wait_socket(listener.fd(), POLLIN, deadline);
    }
}

Socket connect(const Endpoint& endpoint, Deadline deadline) {
    int last_error = EHOSTUNREACH;
    for (const auto& address : addresses(endpoint, false)) {
        auto socket = make_socket(address);
        if (::connect(socket.fd(), reinterpret_cast<const sockaddr*>(&address.value),
                      address.size) == 0)
            return socket;
        if (errno != EINPROGRESS) {
            last_error = errno;
            continue;
        }
        wait_socket(socket.fd(), POLLOUT, deadline);
        socklen_t size = sizeof(last_error);
        if (::getsockopt(socket.fd(), SOL_SOCKET, SO_ERROR, &last_error, &size))
            socket_error("SO_ERROR");
        if (!last_error) return socket;
    }
    throw std::system_error(last_error, std::generic_category(), "connect control socket");
}

void send_message(const Socket& socket, const wire::Message& message, Deadline deadline) {
    auto header = wire::encode_header(message);
    transfer(socket.fd(), std::span<const std::byte>(header), deadline);
    transfer(socket.fd(), std::span<const std::byte>(message.payload), deadline);
}

wire::Message receive_message(const Socket& socket, Deadline deadline, std::size_t maximum) {
    std::array<std::byte, wire::kHeaderBytes> bytes;
    transfer(socket.fd(), std::span<std::byte>(bytes), deadline);
    const auto header = wire::decode_header(bytes);
    if (header.bytes > maximum) throw std::invalid_argument("control message exceeds its capacity");
    wire::Message result{header.kind, header.epoch,
                         wire::Bytes(static_cast<std::size_t>(header.bytes))};
    transfer(socket.fd(), std::span<std::byte>(result.payload), deadline);
    return result;
}

struct Transport::Impl {
    struct Write {
        std::shared_ptr<const wire::Message> message;
        wire::Bytes header;
        std::size_t position = 0;
        Traffic traffic      = Traffic::Work;
        bool internal        = false;
    };

    struct Peer {
        RankId rank;
        Socket socket;
        std::deque<Write> writes;
        std::array<std::byte, wire::kHeaderBytes> header{};
        std::size_t position = 0;
        std::optional<wire::Message> reading;
        bool blocked = false, stopped = false;
        bool receiving = false, discard = false, write_failed = false;
        Deadline last_recv{};
        Deadline last_heartbeat_sent{};
    };

    struct Pending {
        RankId peer;
        Write write;
    };

    explicit Impl(TransportLimits limits) : limits(limits) {
        if (!limits.message_bytes || !limits.queued_bytes || !limits.queued_messages)
            throw std::invalid_argument("empty transport capacity");
        const auto sum = [](std::size_t a, std::size_t b, std::size_t c) {
            if (a > SIZE_MAX - b || a + b > SIZE_MAX - c)
                throw std::overflow_error("control receive capacity overflow");
            return a + b + c;
        };
        if (!limits.received_bytes)
            this->limits.received_bytes =
                sum(limits.queued_bytes, limits.continuation_bytes, limits.input_bytes);
        if (!limits.received_messages)
            this->limits.received_messages =
                sum(limits.queued_messages, limits.continuation_messages, limits.input_messages);
    }

    ~Impl() { stop(); }

    void notify_io() noexcept { receive->notify(); }

    void signal_consumer_locked() noexcept {
        if (!consumer_signaled) {
            consumer_signaled = true;
            write_eventfd(consumer_wake.fd());
        }
    }

    void clear_consumer_if_idle_locked() noexcept {
        if (consumer_signaled && incoming.empty() && error.empty() && !closed) {
            drain_eventfd(consumer_wake.fd());
            consumer_signaled = false;
        }
    }

    void push_incoming_locked(TransportEvent event) {
        if (auto* msg = std::get_if<IncomingMessage>(&event);
            msg && msg->message.kind == wire::Kind::Observation) {
            // Coalesce unconsumed telemetry snapshots per peer so stale samples never accumulate.
            for (auto& existing : incoming) {
                if (auto* prev = std::get_if<IncomingMessage>(&existing);
                    prev && prev->peer == msg->peer &&
                    prev->message.kind == wire::Kind::Observation) {
                    prev->message = std::move(msg->message);
                    signal_consumer_locked();
                    return;
                }
            }
        }
        incoming.emplace_back(std::move(event));
        signal_consumer_locked();
    }

    void stop() noexcept {
        {
            std::lock_guard lock(mutex);
            closed = true;
            signal_consumer_locked();
        }
        notify_io();
        cpu_detail::join_workers(threads);
        threads.clear();
        std::lock_guard lock(mutex);
        for (auto& peer : peers) {
            peer.socket.close();
            peer.writes.clear();
            peer.reading.reset();
        }
        pending.clear();
        incoming.clear();
        queued_bytes = queued_count = continuation_bytes = continuation_count = 0;
        input_bytes = input_count = 0;
        diagnostic_bytes = diagnostic_count = 0;
        telemetry_bytes = telemetry_count = 0;
        receiving.store(0, std::memory_order_release);
    }

    void complete_locked(const Write& write) {
        if (write.internal) return;
        const auto n = write.header.size() + write.message->payload.size();
        if (write.traffic == Traffic::Diagnostic) {
            diagnostic_bytes -= n;
            --diagnostic_count;
        } else if (write.traffic == Traffic::Telemetry) {
            telemetry_bytes -= n;
            --telemetry_count;
        } else if (write.traffic == Traffic::Input) {
            input_bytes -= n;
            --input_count;
        } else if (write.traffic == Traffic::Continuation) {
            continuation_bytes -= n;
            --continuation_count;
        } else {
            queued_bytes -= n;
            --queued_count;
        }
    }

    void complete(const Write& write) {
        std::lock_guard lock(mutex);
        complete_locked(write);
    }

    void stop_writes(Peer& peer, const std::string& reason) {
        peer.write_failed = true;
        std::lock_guard lock(mutex);
        send_errors.try_emplace(peer.rank, reason);
        for (const auto& write : peer.writes) complete_locked(write);
        peer.writes.clear();
        std::erase_if(pending, [&](const auto& item) {
            if (item.peer != peer.rank) return false;
            complete_locked(item.write);
            return true;
        });
    }

    void end_peer(Peer& peer, std::string reason) {
        if (peer.socket.fd() < 0) return;
        if (!peer.stopped) failure_signal->store(true, std::memory_order_release);
        stop_writes(peer, reason.empty() ? "control peer stopped" : reason);
        peer.socket.close();
        peer.reading.reset();
        peer.position = 0;
        if (std::exchange(peer.receiving, false)) receiving.fetch_sub(1, std::memory_order_release);
        std::lock_guard lock(mutex);
        push_incoming_locked(PeerStatus{peer.rank, std::move(reason), true, peer.stopped});
    }

    void receive_peer(Peer& peer) {
        try {
            read_peer(peer);
        } catch (const std::exception& e) { end_peer(peer, e.what()); }
    }

    void write_peer(Peer& peer) {
        while (!peer.writes.empty()) {
            auto& w                = peer.writes.front();
            const auto header_size = w.header.size();
            std::span<const std::byte> data =
                w.position < header_size ? std::span<const std::byte>(w.header).subspan(w.position)
                                         : std::span<const std::byte>(w.message->payload)
                                               .subspan(w.position - header_size);
            if (data.empty()) {
                complete(w);
                peer.writes.pop_front();
                continue;
            }
            const auto n = ::send(peer.socket.fd(), data.data(), data.size(), MSG_NOSIGNAL);
            if (n > 0) {
                w.position += static_cast<std::size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
            socket_error("send control message");
        }
    }

    void read_peer(Peer& peer) {
        if (peer.socket.fd() < 0) return;
        peer.blocked = false;
        for (;;) {
            if (!peer.reading && peer.position == peer.header.size()) {
                const auto h     = wire::decode_header(peer.header);
                ReceiveLane lane = ReceiveLane::Lossless;
                if (h.kind == wire::Kind::StartupProgress)
                    lane = ReceiveLane::Diagnostic;
                else if (h.kind == wire::Kind::Observation)
                    lane = ReceiveLane::Telemetry;
                {
                    std::lock_guard lock(mutex);
                    if (h.bytes > limits.message_bytes)
                        throw std::runtime_error("rank " + std::to_string(peer.rank) + " message " +
                                                 std::to_string(static_cast<unsigned>(h.kind)) +
                                                 " has " + std::to_string(h.bytes) +
                                                 " bytes; transport limit is " +
                                                 std::to_string(limits.message_bytes));
                    if (h.kind == wire::Kind::Heartbeat) {
                        if (h.bytes != 0)
                            throw std::runtime_error("heartbeat frame must have empty payload");
                        peer.discard = true;
                    } else if (lane == ReceiveLane::Diagnostic) {
                        if (h.bytes > limits.diagnostic_bytes)
                            throw std::runtime_error(
                                "startup diagnostic exceeds its transport capacity");
                        peer.discard =
                            receive->diagnostic_count.load(std::memory_order_relaxed) >=
                                limits.diagnostic_messages ||
                            h.bytes > limits.diagnostic_bytes -
                                          receive->diagnostic_bytes.load(std::memory_order_relaxed);
                    } else if (lane == ReceiveLane::Telemetry) {
                        if (h.bytes > limits.telemetry_bytes) {
                            peer.discard = true;
                        } else {
                            peer.discard =
                                receive->telemetry_count.load(std::memory_order_relaxed) >=
                                    limits.telemetry_messages ||
                                h.bytes >
                                    limits.telemetry_bytes -
                                        receive->telemetry_bytes.load(std::memory_order_relaxed);
                        }
                    } else if (receive->count.load(std::memory_order_relaxed) >=
                                   limits.received_messages ||
                               h.bytes > limits.received_bytes -
                                             receive->bytes.load(std::memory_order_relaxed)) {
                        peer.blocked = true;
                        return;
                    }
                }
                auto reservation =
                    peer.discard ? nullptr
                                 : std::make_shared<ReceiveReservation>(receive, h.bytes, lane);
                peer.reading.emplace(
                    wire::Message{h.kind, h.epoch,
                                  wire::Payload(wire::Bytes(static_cast<std::size_t>(h.bytes)),
                                                std::move(reservation))});
                peer.position = 0;
            }
            if (peer.reading && peer.position == peer.reading->payload.size()) {
                peer.last_recv = std::chrono::steady_clock::now();
                if (peer.reading->kind != wire::Kind::Heartbeat) {
                    std::lock_guard lock(mutex);
                    if (peer.reading->kind == wire::Kind::Failed)
                        failure_signal->store(true, std::memory_order_release);
                    if (peer.reading->kind == wire::Kind::Stopped) peer.stopped = true;
                    if (!peer.discard)
                        push_incoming_locked(IncomingMessage{peer.rank, std::move(*peer.reading)});
                }
                peer.reading.reset();
                peer.position = 0;
                peer.discard  = false;
                if (std::exchange(peer.receiving, false))
                    receiving.fetch_sub(1, std::memory_order_release);
                return;
            }
            std::span<std::byte> data =
                peer.reading ? std::span<std::byte>(peer.reading->payload).subspan(peer.position)
                             : std::span<std::byte>(peer.header).subspan(peer.position);
            const auto n = ::recv(peer.socket.fd(), data.data(), data.size(), 0);
            if (n > 0) {
                peer.last_recv = std::chrono::steady_clock::now();
                if (!std::exchange(peer.receiving, true))
                    receiving.fetch_add(1, std::memory_order_release);
                peer.position += static_cast<std::size_t>(n);
                continue;
            }
            if (n == 0 && peer.stopped) {
                end_peer(peer, {});
                return;
            }
            if (n == 0)
                throw std::runtime_error(peer.reading || peer.position
                                             ? "control connection ended inside a message"
                                             : "control connection closed");
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            socket_error("receive control message");
        }
    }

    int compute_poll_timeout_ms(Deadline now, std::uint32_t hb_ms, std::uint32_t lease_ms) {
        if (!hb_ms && !lease_ms) return -1;
        std::int64_t next_ms = std::numeric_limits<std::int64_t>::max();
        for (const auto& peer : peers) {
            if (peer.socket.fd() < 0 || peer.stopped) continue;
            if (hb_ms && !peer.write_failed) {
                const auto due = peer.last_heartbeat_sent + std::chrono::milliseconds(hb_ms);
                const auto rem =
                    std::chrono::duration_cast<std::chrono::milliseconds>(due - now).count();
                next_ms = std::min<std::int64_t>(next_ms, std::max<std::int64_t>(0, rem));
            }
            if (lease_ms) {
                const auto due = peer.last_recv + std::chrono::milliseconds(lease_ms);
                const auto rem =
                    std::chrono::duration_cast<std::chrono::milliseconds>(due - now).count();
                next_ms = std::min<std::int64_t>(next_ms, std::max<std::int64_t>(0, rem));
            }
        }
        if (next_ms == std::numeric_limits<std::int64_t>::max()) return -1;
        return static_cast<int>(std::min<std::int64_t>(next_ms + 1, 60'000));
    }

    void maintain_heartbeats(Deadline now, std::uint32_t hb_ms, std::uint32_t lease_ms) {
        if (!hb_ms && !lease_ms) return;
        for (auto& peer : peers) {
            if (peer.socket.fd() < 0 || peer.stopped) continue;
            if (lease_ms && now - peer.last_recv >= std::chrono::milliseconds(lease_ms)) {
                end_peer(peer, "control heartbeat lease expired");
                continue;
            }
            if (hb_ms && !peer.write_failed &&
                now - peer.last_heartbeat_sent >= std::chrono::milliseconds(hb_ms)) {
                peer.last_heartbeat_sent = now;
                auto hb = std::make_shared<const wire::Message>(
                    wire::Message{wire::Kind::Heartbeat, 0, {}});
                auto header = wire::encode_header(*hb);
                auto pos    = peer.writes.begin();
                if (pos != peer.writes.end() && pos->position > 0) ++pos;
                peer.writes.insert(
                    pos, Write{std::move(hb), std::move(header), 0, Traffic::Continuation, true});
            }
        }
    }

    void loop() noexcept {
        try {
            const auto start_time = std::chrono::steady_clock::now();
            for (auto& peer : peers) {
                peer.last_recv           = start_time;
                peer.last_heartbeat_sent = start_time;
            }
            std::vector<pollfd> pollers(peers.size() + 1);
            for (;;) {
                std::uint32_t hb_ms    = 0;
                std::uint32_t lease_ms = 0;
                {
                    std::lock_guard lock(mutex);
                    if (closed) break;
                    hb_ms    = limits.heartbeat_interval_ms;
                    lease_ms = limits.lease_timeout_ms;
                    for (auto& p : pending) {
                        const auto it =
                            std::find_if(peers.begin(), peers.end(),
                                         [&](const auto& peer) { return peer.rank == p.peer; });
                        if (it == peers.end() || it->write_failed) {
                            complete_locked(p.write);
                            continue;
                        }
                        if (p.write.traffic == Traffic::Telemetry) {
                            // Coalesce with any unsent telemetry frame for this peer.
                            auto existing =
                                std::find_if(it->writes.begin(), it->writes.end(), [](const auto& w) {
                                    return w.position == 0 && w.traffic == Traffic::Telemetry;
                                });
                            if (existing != it->writes.end()) {
                                complete_locked(*existing);
                                *existing = std::move(p.write);
                                continue;
                            }
                        }
                        auto position = it->writes.end();
                        if (p.write.traffic != Traffic::Diagnostic &&
                            p.write.traffic != Traffic::Telemetry) {
                            position = std::find_if(
                                it->writes.begin(), it->writes.end(), [&](const auto& w) {
                                    return w.position == 0 &&
                                           (w.traffic == Traffic::Diagnostic ||
                                            w.traffic == Traffic::Telemetry ||
                                            (p.write.traffic != Traffic::Input &&
                                             w.traffic == Traffic::Input));
                                });
                        }
                        it->writes.insert(position, std::move(p.write));
                    }
                    pending.clear();
                }
                const auto now = std::chrono::steady_clock::now();
                maintain_heartbeats(now, hb_ms, lease_ms);
                pollers[0] = {receive->wake.fd(), POLLIN, 0};
                for (std::size_t i = 0; i < peers.size(); ++i) {
                    auto& peer = peers[i];
                    if (peer.socket.fd() >= 0 && !peer.write_failed && !peer.writes.empty()) {
                        try {
                            write_peer(peer);
                        } catch (const std::exception& e) {
                            failure_signal->store(true, std::memory_order_release);
                            stop_writes(peer, e.what());
                            std::lock_guard lock(mutex);
                            push_incoming_locked(PeerStatus{peer.rank, e.what(), false, false});
                        }
                    }
                    receive_peer(peer);
                    pollers[i + 1] = {peer.socket.fd(),
                                      static_cast<short>((peer.blocked ? 0 : POLLIN) |
                                                         (peer.writes.empty() ? 0 : POLLOUT)),
                                      0};
                }
                const int timeout = compute_poll_timeout_ms(std::chrono::steady_clock::now(), hb_ms,
                                                            lease_ms);
                const int status  = ::poll(pollers.data(), pollers.size(), timeout);
                if (status < 0) {
                    if (errno == EINTR) continue;
                    socket_error("control poll");
                }
                if (pollers[0].revents) drain_eventfd(receive->wake.fd());
                for (std::size_t i = 0; i < peers.size(); ++i) {
                    const auto events = pollers[i + 1].revents;
                    auto& peer        = peers[i];
                    if (events & (POLLIN | POLLHUP | POLLERR)) receive_peer(peer);
                    if ((events & POLLOUT) && peer.socket.fd() >= 0 && !peer.write_failed) {
                        try {
                            write_peer(peer);
                        } catch (const std::exception& e) {
                            failure_signal->store(true, std::memory_order_release);
                            stop_writes(peer, e.what());
                            std::lock_guard lock(mutex);
                            push_incoming_locked(PeerStatus{peer.rank, e.what(), false, false});
                        }
                    }
                    if (events & POLLNVAL) end_peer(peer, "invalid control socket");
                }
            }
        } catch (const std::exception& e) {
            failure_signal->store(true, std::memory_order_release);
            std::lock_guard lock(mutex);
            error  = e.what();
            closed = true;
            signal_consumer_locked();
        } catch (...) {
            failure_signal->store(true, std::memory_order_release);
            std::lock_guard lock(mutex);
            error  = "unknown control transport failure";
            closed = true;
            signal_consumer_locked();
        }
    }

    // Validates messages and returns required byte delta (accounting for telemetry coalescing).
    // Must be called with mutex held.
    struct QueueCheck {
        bool fits           = false;
        std::size_t bytes   = 0;
        std::size_t count   = 0;
    };

    QueueCheck check_send_locked(std::span<const OutgoingMessage> messages, Traffic traffic) const {
        if (closed)
            throw std::runtime_error(error.empty() ? "control transport is closed" : error);
        std::size_t bytes = 0;
        for (const auto& item : messages) {
            if (!item.message) throw std::invalid_argument("outgoing control message is empty");
            if ((traffic == Traffic::Diagnostic) !=
                (item.message->kind == wire::Kind::StartupProgress))
                throw std::invalid_argument("diagnostic traffic kind differs");
            if (traffic == Traffic::Telemetry && item.message->kind != wire::Kind::Observation)
                throw std::invalid_argument("telemetry traffic requires Observation messages");
            if (const auto err = send_errors.find(item.peer); err != send_errors.end())
                throw std::runtime_error("rank " + std::to_string(item.peer) + ": " + err->second);
            if (item.message->payload.size() > limits.message_bytes)
                throw std::invalid_argument("rank " + std::to_string(item.peer) + " message " +
                                            std::to_string(static_cast<unsigned>(item.message->kind)) +
                                            " has " + std::to_string(item.message->payload.size()) +
                                            " bytes; transport limit is " +
                                            std::to_string(limits.message_bytes));
            if (std::none_of(peers.begin(), peers.end(),
                             [&](const auto& peer) { return peer.rank == item.peer; }))
                throw std::invalid_argument("unknown control peer");
            const auto n = wire::kHeaderBytes + item.message->payload.size();
            if (n > SIZE_MAX - bytes) throw std::overflow_error("control batch size overflow");
            bytes += n;
        }
        const auto used_bytes = traffic == Traffic::Diagnostic     ? diagnostic_bytes
                                : traffic == Traffic::Telemetry    ? telemetry_bytes
                                : traffic == Traffic::Input        ? input_bytes
                                : traffic == Traffic::Continuation ? continuation_bytes
                                                                   : queued_bytes;
        const auto used_count = traffic == Traffic::Diagnostic     ? diagnostic_count
                                : traffic == Traffic::Telemetry    ? telemetry_count
                                : traffic == Traffic::Input        ? input_count
                                : traffic == Traffic::Continuation ? continuation_count
                                                                   : queued_count;
        const auto max_bytes  = traffic == Traffic::Diagnostic     ? limits.diagnostic_bytes
                                : traffic == Traffic::Telemetry    ? limits.telemetry_bytes
                                : traffic == Traffic::Input        ? limits.input_bytes
                                : traffic == Traffic::Continuation ? limits.continuation_bytes
                                                                   : limits.queued_bytes;
        const auto max_count  = traffic == Traffic::Diagnostic     ? limits.diagnostic_messages
                                : traffic == Traffic::Telemetry    ? limits.telemetry_messages
                                : traffic == Traffic::Input        ? limits.input_messages
                                : traffic == Traffic::Continuation ? limits.continuation_messages
                                                                   : limits.queued_messages;
        if (traffic == Traffic::Telemetry) {
            // Coalesce with pending unsent telemetry for the same peer.
            std::size_t reclaim_bytes = 0, reclaim_count = 0;
            for (const auto& item : messages) {
                for (const auto& p : pending) {
                    if (p.peer == item.peer && p.write.traffic == Traffic::Telemetry) {
                        reclaim_bytes += p.write.header.size() + p.write.message->payload.size();
                        ++reclaim_count;
                        break;
                    }
                }
            }
            const auto net_used_bytes = used_bytes - reclaim_bytes;
            const auto net_used_count = used_count - reclaim_count;
            const bool fits =
                bytes <= max_bytes && net_used_bytes <= max_bytes - bytes &&
                messages.size() <= max_count && net_used_count <= max_count - messages.size();
            return {fits, bytes, messages.size()};
        }
        const bool fits =
            bytes <= max_bytes - used_bytes && messages.size() <= max_count - used_count;
        return {fits, bytes, messages.size()};
    }

    void commit_send_locked(std::span<const OutgoingMessage> messages, Traffic traffic) {
        if (traffic == Traffic::Telemetry) {
            for (const auto& item : messages) {
                auto encoded = wire::encode_header(*item.message);
                const auto n = encoded.size() + item.message->payload.size();
                auto existing =
                    std::find_if(pending.begin(), pending.end(), [&](const auto& p) {
                        return p.peer == item.peer && p.write.traffic == Traffic::Telemetry;
                    });
                if (existing != pending.end()) {
                    complete_locked(existing->write);
                    existing->write = {item.message, std::move(encoded), 0, traffic, false};
                } else {
                    pending.push_back(
                        {item.peer, {item.message, std::move(encoded), 0, traffic, false}});
                }
                telemetry_bytes += n;
                ++telemetry_count;
            }
            return;
        }
        const auto original_size = pending.size();
        std::size_t bytes        = 0;
        try {
            for (const auto& item : messages) {
                auto encoded = wire::encode_header(*item.message);
                bytes += encoded.size() + item.message->payload.size();
                pending.push_back(
                    {item.peer, {item.message, std::move(encoded), 0, traffic, false}});
            }
        } catch (...) {
            while (pending.size() != original_size) pending.pop_back();
            throw;
        }
        auto& used_bytes = traffic == Traffic::Diagnostic     ? diagnostic_bytes
                           : traffic == Traffic::Input        ? input_bytes
                           : traffic == Traffic::Continuation ? continuation_bytes
                                                              : queued_bytes;
        auto& used_count = traffic == Traffic::Diagnostic     ? diagnostic_count
                           : traffic == Traffic::Input        ? input_count
                           : traffic == Traffic::Continuation ? continuation_count
                                                              : queued_count;
        used_bytes += bytes;
        used_count += messages.size();
    }

    TransportLimits limits;
    std::shared_ptr<std::atomic<bool>> failure_signal = std::make_shared<std::atomic<bool>>(false);
    std::shared_ptr<ReceiveCredits> receive           = std::make_shared<ReceiveCredits>();
    Socket consumer_wake{make_eventfd()};
    bool consumer_signaled = false;
    std::vector<Peer> peers;
    std::vector<std::thread> threads;
    mutable std::mutex mutex;
    std::deque<Pending> pending;
    std::deque<TransportEvent> incoming;
    std::map<RankId, std::string> send_errors;
    std::atomic<std::size_t> receiving{0};
    std::size_t queued_bytes = 0, queued_count = 0, continuation_bytes = 0, continuation_count = 0;
    std::size_t input_bytes = 0, input_count = 0;
    std::size_t diagnostic_bytes = 0, diagnostic_count = 0;
    std::size_t telemetry_bytes = 0, telemetry_count = 0;
    bool started = false, closed = false;
    std::string error;
};

Transport::Transport(TransportLimits limits) : impl_(std::make_unique<Impl>(limits)) {}

Transport::~Transport() = default;

void Transport::add(RankId rank, Socket socket) {
    if (impl_->started || socket.fd() < 0) throw std::logic_error("cannot attach control socket");
    for (const auto& peer : impl_->peers)
        if (peer.rank == rank) throw std::invalid_argument("duplicate control peer");
    impl_->peers.push_back({rank, std::move(socket)});
}

void Transport::start() {
    if (impl_->started || impl_->peers.empty()) throw std::logic_error("invalid transport start");
    impl_->started = true;
    impl_->threads = cpu_detail::start_workers(
        1, [](std::uint32_t) {},
        [](void* p, std::uint32_t) noexcept { static_cast<Impl*>(p)->loop(); }, impl_.get());
}

bool Transport::try_send(std::span<const OutgoingMessage> messages, Traffic traffic) {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    if (!p.check_send_locked(messages, traffic).fits) return false;
    p.commit_send_locked(messages, traffic);
    p.notify_io();
    return true;
}

bool Transport::try_send_all(std::span<const SendBatch> batches, Traffic traffic) {
    if (batches.empty()) return true;
    std::vector<Impl*> unique;
    unique.reserve(batches.size());
    for (const auto& batch : batches) {
        if (!batch.transport) throw std::invalid_argument("null transport in send batch");
        unique.push_back(batch.transport->impl_.get());
    }
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());

    std::vector<std::unique_lock<std::mutex>> locks;
    locks.reserve(unique.size());
    for (auto* impl : unique) locks.emplace_back(impl->mutex);

    // Group checks per unique transport so duplicate transport entries in batches account cleanly.
    std::map<Impl*, std::vector<OutgoingMessage>> combined;
    for (const auto& batch : batches) {
        auto& dst = combined[batch.transport->impl_.get()];
        dst.insert(dst.end(), batch.messages.begin(), batch.messages.end());
    }
    for (const auto& [impl, msgs] : combined)
        if (!impl->check_send_locked(msgs, traffic).fits) return false;
    for (const auto& [impl, msgs] : combined) {
        impl->commit_send_locked(msgs, traffic);
        impl->notify_io();
    }
    return true;
}

std::optional<TransportEvent> Transport::poll() {
    auto& p = *impl_;
    std::lock_guard lock(p.mutex);
    if (p.incoming.empty()) {
        p.clear_consumer_if_idle_locked();
        return {};
    }
    auto out = std::move(p.incoming.front());
    p.incoming.pop_front();
    p.clear_consumer_if_idle_locked();
    return out;
}

bool Transport::receiving() const noexcept {
    return impl_->receiving.load(std::memory_order_acquire) != 0;
}

std::string Transport::failure() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->error;
}

bool Transport::sending() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->queued_count || impl_->continuation_count || impl_->input_count;
}

void Transport::close() noexcept { impl_->stop(); }

void Transport::reserve_capacity(const TransportLimits& required) {
    std::lock_guard lock(impl_->mutex);
    auto& limits                 = impl_->limits;
    limits.message_bytes         = std::max(limits.message_bytes, required.message_bytes);
    limits.queued_bytes          = std::max(limits.queued_bytes, required.queued_bytes);
    limits.queued_messages       = std::max(limits.queued_messages, required.queued_messages);
    limits.continuation_bytes    = std::max(limits.continuation_bytes, required.continuation_bytes);
    limits.continuation_messages =
        std::max(limits.continuation_messages, required.continuation_messages);
    limits.input_bytes         = std::max(limits.input_bytes, required.input_bytes);
    limits.input_messages      = std::max(limits.input_messages, required.input_messages);
    limits.received_bytes      = std::max(limits.received_bytes, required.received_bytes);
    limits.received_messages   = std::max(limits.received_messages, required.received_messages);
    limits.diagnostic_bytes    = std::max(limits.diagnostic_bytes, required.diagnostic_bytes);
    limits.diagnostic_messages = std::max(limits.diagnostic_messages, required.diagnostic_messages);
    limits.telemetry_bytes     = std::max(limits.telemetry_bytes, required.telemetry_bytes);
    limits.telemetry_messages  = std::max(limits.telemetry_messages, required.telemetry_messages);
    if (required.heartbeat_interval_ms)
        limits.heartbeat_interval_ms = required.heartbeat_interval_ms;
    if (required.lease_timeout_ms) limits.lease_timeout_ms = required.lease_timeout_ms;
    impl_->notify_io();
}

TransportLimits Transport::limits() const {
    std::lock_guard lock(impl_->mutex);
    return impl_->limits;
}

int Transport::poll_fd() const noexcept { return impl_->consumer_wake.fd(); }

void Transport::wait(std::chrono::milliseconds timeout) const {
    const int ms = timeout.count() < 0
                       ? -1
                       : static_cast<int>(std::min<std::int64_t>(timeout.count(), INT_MAX));
    pollfd p{impl_->consumer_wake.fd(), POLLIN, 0};
    while (::poll(&p, 1, ms) < 0 && errno == EINTR) {}
}

std::shared_ptr<std::atomic<bool>> Transport::failure_signal() const {
    return impl_->failure_signal;
}

} // namespace ninfer::distributed
