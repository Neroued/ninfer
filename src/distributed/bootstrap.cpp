#include "ninfer/distributed/bootstrap.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace ninfer::distributed {
namespace {

enum class MsgType : std::uint32_t {
    Hello         = 1,
    HelloOk       = 2,
    ExchangeGroup = 3,
    GroupReply    = 4,
    BarrierReq    = 5,
    BarrierReply  = 6,
    Abort         = 7,
    Error         = 8,
};

struct FrameHdr {
    std::uint32_t type = 0;
    std::uint32_t len  = 0;
};

bool write_all_fd(int fd, const void* data, std::size_t n, int timeout_ms) {
    const auto* p    = static_cast<const std::byte*>(data);
    const auto end_t = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (n > 0) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                             end_t - std::chrono::steady_clock::now())
                             .count();
        if (rem <= 0) { return false; }
        pollfd pfd{fd, POLLOUT, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(rem));
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) { continue; }
            return false;
        }
        const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) { continue; }
            return false;
        }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
    return true;
}

bool read_all_fd(int fd, void* data, std::size_t n, int timeout_ms) {
    auto* p          = static_cast<std::byte*>(data);
    const auto end_t = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (n > 0) {
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(
                             end_t - std::chrono::steady_clock::now())
                             .count();
        if (rem <= 0) { return false; }
        pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(rem));
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) { continue; }
            return false;
        }
        const ssize_t r = ::recv(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) { continue; }
            return false;
        }
        p += r;
        n -= static_cast<std::size_t>(r);
    }
    return true;
}

bool send_frame(int fd, MsgType type, const void* payload, std::size_t len, int timeout_ms = 5000) {
    FrameHdr h{static_cast<std::uint32_t>(type), static_cast<std::uint32_t>(len)};
    if (!write_all_fd(fd, &h, sizeof(h), timeout_ms)) { return false; }
    if (len > 0 && !write_all_fd(fd, payload, len, timeout_ms)) { return false; }
    return true;
}

bool recv_frame(int fd, MsgType& out_type, std::vector<std::byte>& out_payload, int timeout_ms) {
    FrameHdr h{};
    if (!read_all_fd(fd, &h, sizeof(h), timeout_ms)) { return false; }
    if (h.len > 64U * 1024U * 1024U) { return false; }
    out_type = static_cast<MsgType>(h.type);
    out_payload.resize(h.len);
    if (h.len > 0 && !read_all_fd(fd, out_payload.data(), h.len, timeout_ms)) { return false; }
    return true;
}

void append_u32(std::vector<std::byte>& buf, std::uint32_t v) {
    const std::size_t pos = buf.size();
    buf.resize(pos + sizeof(v));
    std::memcpy(buf.data() + pos, &v, sizeof(v));
}

void append_u64(std::vector<std::byte>& buf, std::uint64_t v) {
    const std::size_t pos = buf.size();
    buf.resize(pos + sizeof(v));
    std::memcpy(buf.data() + pos, &v, sizeof(v));
}

std::uint32_t read_u32(const std::byte* p, std::size_t& off, std::size_t total) {
    if (off + sizeof(std::uint32_t) > total) { throw std::runtime_error("bootstrap truncated u32"); }
    std::uint32_t v = 0;
    std::memcpy(&v, p + off, sizeof(v));
    off += sizeof(v);
    return v;
}

std::uint64_t read_u64(const std::byte* p, std::size_t& off, std::size_t total) {
    if (off + sizeof(std::uint64_t) > total) { throw std::runtime_error("bootstrap truncated u64"); }
    std::uint64_t v = 0;
    std::memcpy(&v, p + off, sizeof(v));
    off += sizeof(v);
    return v;
}

} // namespace

// ============================================================================
// BootstrapCoordinator
// ============================================================================
struct BootstrapCoordinator::Impl {
    std::string bind_host;
    std::uint16_t port           = 0;
    std::uint16_t bound_port     = 0;
    std::uint32_t world_size     = 1;
    std::uint64_t expected_digest = 0;

    int listen_fd = -1;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> aborted_flag{false};
    mutable std::mutex mu;
    std::string reason;
    std::thread server_thread;

    struct Peer {
        int fd                 = -1;
        bool registered        = false;
        std::uint32_t rank     = UINT32_MAX;
    };

    struct GroupGather {
        std::uint32_t group_size = 0;
        std::vector<bool> present;
        std::vector<std::vector<std::byte>> blobs;
        std::vector<int> member_fds;
        std::uint32_t arrived = 0;
    };

    std::vector<Peer> peers;
    std::unordered_map<std::uint32_t, int> rank_to_fd;
    std::unordered_map<std::uint64_t, GroupGather> groups;
    std::unordered_map<std::uint64_t, std::vector<int>> barriers;

    void trigger_abort(const std::string& msg) {
        {
            std::lock_guard<std::mutex> lk(mu);
            if (reason.empty()) { reason = msg; }
        }
        aborted_flag.store(true, std::memory_order_release);
        for (auto& p : peers) {
            if (p.fd >= 0) {
                (void)send_frame(p.fd, MsgType::Error, msg.data(), msg.size(), 200);
                ::shutdown(p.fd, SHUT_RDWR);
                ::close(p.fd);
                p.fd = -1;
            }
        }
        peers.clear();
        rank_to_fd.clear();
        groups.clear();
        barriers.clear();
    }

    void handle_message(Peer& peer, MsgType type, const std::vector<std::byte>& payload) {
        std::size_t off = 0;
        const auto* p   = payload.data();
        const auto sz   = payload.size();

        if (type == MsgType::Hello) {
            const std::uint32_t rank   = read_u32(p, off, sz);
            const std::uint64_t digest = read_u64(p, off, sz);
            if (rank >= world_size) {
                trigger_abort("bootstrap rank out of range: " + std::to_string(rank));
                return;
            }
            if (digest != expected_digest) {
                trigger_abort("bootstrap topology digest mismatch from rank " + std::to_string(rank));
                return;
            }
            if (rank_to_fd.contains(rank)) {
                trigger_abort("bootstrap duplicate rank: " + std::to_string(rank));
                return;
            }
            peer.registered  = true;
            peer.rank        = rank;
            rank_to_fd[rank] = peer.fd;
            (void)send_frame(peer.fd, MsgType::HelloOk, nullptr, 0, 2000);
            return;
        }

        if (type == MsgType::ExchangeGroup) {
            const std::uint64_t gid        = read_u64(p, off, sz);
            const std::uint32_t gsize      = read_u32(p, off, sz);
            const std::uint32_t lrank      = read_u32(p, off, sz);
            const std::uint32_t blob_len   = read_u32(p, off, sz);
            if (gsize == 0 || lrank >= gsize || off + blob_len > sz) {
                trigger_abort("bootstrap invalid ExchangeGroup payload");
                return;
            }
            auto& g = groups[gid];
            if (g.group_size == 0) {
                g.group_size = gsize;
                g.present.assign(gsize, false);
                g.blobs.resize(gsize);
                g.member_fds.assign(gsize, -1);
            } else if (g.group_size != gsize) {
                trigger_abort("bootstrap ExchangeGroup size mismatch");
                return;
            }
            if (!g.present[lrank]) {
                g.present[lrank]    = true;
                g.member_fds[lrank] = peer.fd;
                g.blobs[lrank].assign(p + off, p + off + blob_len);
                ++g.arrived;
            }
            if (g.arrived == g.group_size) {
                std::vector<std::byte> reply;
                append_u32(reply, g.group_size);
                for (std::uint32_t r = 0; r < g.group_size; ++r) {
                    append_u32(reply, static_cast<std::uint32_t>(g.blobs[r].size()));
                    reply.insert(reply.end(), g.blobs[r].begin(), g.blobs[r].end());
                }
                for (int mfd : g.member_fds) {
                    (void)send_frame(mfd, MsgType::GroupReply, reply.data(), reply.size(), 5000);
                }
                groups.erase(gid);
            }
            return;
        }

        if (type == MsgType::BarrierReq) {
            const std::uint64_t tag = read_u64(p, off, sz);
            auto& fds               = barriers[tag];
            fds.push_back(peer.fd);
            if (fds.size() == world_size) {
                for (int mfd : fds) {
                    (void)send_frame(mfd, MsgType::BarrierReply, &tag, sizeof(tag), 5000);
                }
                barriers.erase(tag);
            }
            return;
        }

        if (type == MsgType::Abort) {
            trigger_abort("bootstrap abort requested by rank " + std::to_string(peer.rank));
        }
    }

    void run_loop() {
        while (!stop_flag.load(std::memory_order_acquire)) {
            std::vector<pollfd> pfds;
            pfds.reserve(1U + peers.size());
            if (listen_fd >= 0) { pfds.push_back(pollfd{listen_fd, POLLIN, 0}); }
            for (const auto& p : peers) {
                if (p.fd >= 0) { pfds.push_back(pollfd{p.fd, POLLIN, 0}); }
            }
            if (pfds.empty()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                continue;
            }
            const int pr = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 25);
            if (pr <= 0) { continue; }

            std::size_t idx = 0;
            if (listen_fd >= 0) {
                if (pfds[0].revents & POLLIN) {
                    const int cfd = ::accept(listen_fd, nullptr, nullptr);
                    if (cfd >= 0) {
                        int one = 1;
                        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                        if (aborted_flag.load(std::memory_order_acquire)) {
                            std::string msg;
                            {
                                std::lock_guard<std::mutex> lk(mu);
                                msg = reason.empty() ? "bootstrap aborted" : reason;
                            }
                            (void)send_frame(cfd, MsgType::Error, msg.data(), msg.size(), 200);
                            ::close(cfd);
                        } else {
                            peers.push_back(Peer{cfd, false, UINT32_MAX});
                        }
                    }
                }
                idx = 1;
            }

            for (std::size_t pi = 0; idx < pfds.size() && pi < peers.size(); ++idx, ++pi) {
                if (pfds[idx].revents == 0) { continue; }
                MsgType t{};
                std::vector<std::byte> buf;
                if (!recv_frame(peers[pi].fd, t, buf, 500)) {
                    const std::uint32_t dead_rank = peers[pi].rank;
                    ::close(peers[pi].fd);
                    peers[pi].fd = -1;
                    // Only treat unexpected disconnect as failure when we aren't stopping normally.
                    if (!stop_flag.load(std::memory_order_acquire) &&
                        !aborted_flag.load(std::memory_order_acquire) &&
                        (!groups.empty() || !barriers.empty() || rank_to_fd.size() < world_size)) {
                        trigger_abort("bootstrap peer disconnected unexpectedly (rank " +
                                      std::to_string(dead_rank) + ")");
                        break;
                    }
                    continue;
                }
                try {
                    handle_message(peers[pi], t, buf);
                } catch (const std::exception& ex) {
                    trigger_abort(std::string("bootstrap protocol error: ") + ex.what());
                    break;
                }
                if (aborted_flag.load(std::memory_order_acquire)) { break; }
            }
        }
        for (auto& p : peers) {
            if (p.fd >= 0) {
                ::close(p.fd);
                p.fd = -1;
            }
        }
        peers.clear();
    }
};

BootstrapCoordinator::BootstrapCoordinator(std::string bind_host, std::uint16_t port,
                                           std::uint32_t world_size,
                                           std::uint64_t expected_topology_digest)
    : impl_(std::make_unique<Impl>()) {
    impl_->bind_host       = std::move(bind_host);
    impl_->port            = port;
    impl_->world_size      = world_size;
    impl_->expected_digest = expected_topology_digest;
}

BootstrapCoordinator::~BootstrapCoordinator() { stop(); }

void BootstrapCoordinator::start() {
    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { throw std::runtime_error("BootstrapCoordinator: socket() failed"); }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(impl_->port);
    if (impl_->bind_host.empty() || impl_->bind_host == "0.0.0.0" ||
        ::inet_pton(AF_INET, impl_->bind_host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = INADDR_ANY;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(srv, 64) != 0) {
        ::close(srv);
        throw std::runtime_error("BootstrapCoordinator: bind/listen failed on " + impl_->bind_host +
                                 ":" + std::to_string(impl_->port));
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
        impl_->bound_port = ntohs(addr.sin_port);
    }
    impl_->listen_fd     = srv;
    impl_->server_thread = std::thread([this]() { impl_->run_loop(); });
}

std::uint16_t BootstrapCoordinator::bound_port() const noexcept { return impl_->bound_port; }

void BootstrapCoordinator::abort_all() noexcept {
    impl_->aborted_flag.store(true, std::memory_order_release);
    stop();
}

void BootstrapCoordinator::stop() noexcept {
    if (!impl_) { return; }
    impl_->stop_flag.store(true, std::memory_order_release);
    if (impl_->server_thread.joinable()) { impl_->server_thread.join(); }
    if (impl_->listen_fd >= 0) {
        ::shutdown(impl_->listen_fd, SHUT_RDWR);
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
    }
}

bool BootstrapCoordinator::aborted() const noexcept {
    return impl_->aborted_flag.load(std::memory_order_acquire);
}

std::string BootstrapCoordinator::failure_reason() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->reason;
}

// ============================================================================
// BootstrapClient
// ============================================================================
struct BootstrapClient::Impl {
    int fd = -1;
};

BootstrapClient::BootstrapClient() : impl_(std::make_unique<Impl>()) {}
BootstrapClient::~BootstrapClient() { close(); }
BootstrapClient::BootstrapClient(BootstrapClient&&) noexcept            = default;
BootstrapClient& BootstrapClient::operator=(BootstrapClient&&) noexcept = default;

void BootstrapClient::connect(const std::string& master_host, std::uint16_t port,
                              std::uint32_t global_rank, std::uint64_t topology_digest,
                              int timeout_ms) {
    close();
    const auto end_t = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    int fd           = -1;
    while (true) {
        fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { throw std::runtime_error("BootstrapClient: socket() failed"); }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        if (::inet_pton(AF_INET, master_host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            throw std::invalid_argument("BootstrapClient: invalid IPv4 master_host: " + master_host);
        }
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            int one = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            break;
        }
        ::close(fd);
        fd = -1;
        if (std::chrono::steady_clock::now() >= end_t) {
            throw std::runtime_error("BootstrapClient: connect timed out to " + master_host + ":" +
                                     std::to_string(port));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }

    std::vector<std::byte> hello;
    append_u32(hello, global_rank);
    append_u64(hello, topology_digest);
    if (!send_frame(fd, MsgType::Hello, hello.data(), hello.size(), timeout_ms)) {
        ::close(fd);
        throw std::runtime_error("BootstrapClient: failed to send Hello");
    }

    MsgType reply_t{};
    std::vector<std::byte> reply;
    if (!recv_frame(fd, reply_t, reply, timeout_ms)) {
        ::close(fd);
        throw std::runtime_error("BootstrapClient: failed to receive HelloOk");
    }
    if (reply_t == MsgType::Error) {
        ::close(fd);
        throw std::runtime_error(
            std::string(reinterpret_cast<const char*>(reply.data()), reply.size()));
    }
    if (reply_t != MsgType::HelloOk) {
        ::close(fd);
        throw std::runtime_error("BootstrapClient: unexpected Hello reply");
    }
    impl_->fd = fd;
}

std::vector<std::vector<std::byte>>
BootstrapClient::exchange_group_endpoints(model::GroupId group_id, std::uint32_t group_size,
                                          std::uint32_t local_group_rank,
                                          std::span<const std::byte> local_endpoint,
                                          int timeout_ms) {
    if (impl_->fd < 0) { throw std::logic_error("BootstrapClient not connected"); }
    std::vector<std::byte> req;
    append_u64(req, static_cast<std::uint64_t>(group_id));
    append_u32(req, group_size);
    append_u32(req, local_group_rank);
    append_u32(req, static_cast<std::uint32_t>(local_endpoint.size()));
    req.insert(req.end(), local_endpoint.begin(), local_endpoint.end());

    if (!send_frame(impl_->fd, MsgType::ExchangeGroup, req.data(), req.size(), timeout_ms)) {
        throw std::runtime_error("BootstrapClient::exchange_group_endpoints send failed");
    }

    MsgType rt{};
    std::vector<std::byte> rep;
    if (!recv_frame(impl_->fd, rt, rep, timeout_ms)) {
        throw std::runtime_error("BootstrapClient::exchange_group_endpoints recv failed / aborted");
    }
    if (rt == MsgType::Error) {
        throw std::runtime_error(
            std::string(reinterpret_cast<const char*>(rep.data()), rep.size()));
    }
    if (rt != MsgType::GroupReply) {
        throw std::runtime_error("BootstrapClient: unexpected reply to ExchangeGroup");
    }

    std::size_t off         = 0;
    const std::uint32_t cnt = read_u32(rep.data(), off, rep.size());
    if (cnt != group_size) {
        throw std::runtime_error("BootstrapClient: GroupReply count mismatch");
    }
    std::vector<std::vector<std::byte>> out(cnt);
    for (std::uint32_t r = 0; r < cnt; ++r) {
        const std::uint32_t len = read_u32(rep.data(), off, rep.size());
        if (off + len > rep.size()) {
            throw std::runtime_error("BootstrapClient: GroupReply truncated blob");
        }
        out[r].assign(rep.data() + off, rep.data() + off + len);
        off += len;
    }
    return out;
}

void BootstrapClient::barrier(std::uint64_t tag, int timeout_ms) {
    if (impl_->fd < 0) { throw std::logic_error("BootstrapClient not connected"); }
    if (!send_frame(impl_->fd, MsgType::BarrierReq, &tag, sizeof(tag), timeout_ms)) {
        throw std::runtime_error("BootstrapClient::barrier send failed");
    }
    MsgType rt{};
    std::vector<std::byte> rep;
    if (!recv_frame(impl_->fd, rt, rep, timeout_ms)) {
        throw std::runtime_error("BootstrapClient::barrier recv failed / peer aborted");
    }
    if (rt == MsgType::Error) {
        throw std::runtime_error(
            std::string(reinterpret_cast<const char*>(rep.data()), rep.size()));
    }
    if (rt != MsgType::BarrierReply) {
        throw std::runtime_error("BootstrapClient: unexpected Barrier reply");
    }
}

void BootstrapClient::send_abort() noexcept {
    if (impl_ && impl_->fd >= 0) { (void)send_frame(impl_->fd, MsgType::Abort, nullptr, 0, 200); }
}

void BootstrapClient::close() noexcept {
    if (impl_ && impl_->fd >= 0) {
        ::close(impl_->fd);
        impl_->fd = -1;
    }
}

bool BootstrapClient::connected() const noexcept { return impl_ && impl_->fd >= 0; }

} // namespace ninfer::distributed
