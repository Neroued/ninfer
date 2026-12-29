#include "ninfer/distributed/bootstrap.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <netdb.h>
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
    Hello             = 1,
    HelloOk           = 2,
    ExchangeGroup     = 3,
    GroupReply        = 4,
    BarrierReq        = 5,
    BarrierReply      = 6,
    Abort             = 7,
    Error             = 8,
    RegisterNodeProxy = 9,
    NodeProxyWelcome  = 10,
    FetchSpecReq      = 11,
    FetchSpecReply    = 12,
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

void append_str(std::vector<std::byte>& buf, std::string_view s) {
    append_u32(buf, static_cast<std::uint32_t>(s.size()));
    if (!s.empty()) {
        const auto* p = reinterpret_cast<const std::byte*>(s.data());
        buf.insert(buf.end(), p, p + s.size());
    }
}

void append_bytes(std::vector<std::byte>& buf, std::span<const std::byte> b) {
    append_u32(buf, static_cast<std::uint32_t>(b.size()));
    if (!b.empty()) { buf.insert(buf.end(), b.begin(), b.end()); }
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

std::string read_str(const std::byte* p, std::size_t& off, std::size_t total) {
    const std::uint32_t n = read_u32(p, off, total);
    if (off + n > total) { throw std::runtime_error("bootstrap truncated string"); }
    std::string s(reinterpret_cast<const char*>(p + off), n);
    off += n;
    return s;
}

std::vector<std::byte> read_bytes(const std::byte* p, std::size_t& off, std::size_t total) {
    const std::uint32_t n = read_u32(p, off, total);
    if (off + n > total) { throw std::runtime_error("bootstrap truncated bytes"); }
    std::vector<std::byte> out(p + off, p + off + n);
    off += n;
    return out;
}

std::string resolve_peer_ipv4(int fd) {
    sockaddr_in addr{};
    socklen_t alen = sizeof(addr);
    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) { return {}; }
    char ip_buf[INET_ADDRSTRLEN]{};
    if (::inet_ntop(AF_INET, &addr.sin_addr, ip_buf, sizeof(ip_buf)) == nullptr) { return {}; }
    return std::string(ip_buf);
}

int connect_tcp_with_retry(const std::string& host, std::uint16_t port, int timeout_ms,
                           const char* ctx_label) {
    const auto end_t = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    const std::string port_s = std::to_string(port);
    while (true) {
        addrinfo hints{};
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res     = nullptr;
        const int gai     = ::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res);
        if (gai != 0 || res == nullptr) {
            if (std::chrono::steady_clock::now() >= end_t) {
                throw std::runtime_error(std::string(ctx_label) + ": cannot resolve host '" + host +
                                         "': " + ::gai_strerror(gai));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        int fd = -1;
        for (addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
            fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
            if (fd < 0) { continue; }
            if (::connect(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
                int one = 1;
                ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
                ::freeaddrinfo(res);
                return fd;
            }
            ::close(fd);
            fd = -1;
        }
        ::freeaddrinfo(res);
        if (std::chrono::steady_clock::now() >= end_t) {
            throw std::runtime_error(std::string(ctx_label) + ": connect timed out to " + host +
                                     ":" + port_s);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }
}

} // namespace

// ============================================================================
// BootstrapCoordinator
// ============================================================================
struct BootstrapCoordinator::Impl {
    std::string bind_host;
    std::uint16_t req_port        = 0;
    std::uint16_t bound_port      = 0;
    std::uint32_t world_size      = 0;
    std::uint64_t expected_digest = 0;

    int listen_fd = -1;
    std::thread worker;
    std::atomic<bool> stop_flag{false};
    std::atomic<bool> aborted_flag{false};
    mutable std::mutex mu;
    std::string reason;

    std::vector<std::byte> runtime_spec_blob;
    std::unordered_map<std::uint32_t, NodeProxyPlan> node_plans;
    std::unordered_map<std::uint32_t, std::string> rank_artifacts;
    std::unordered_map<std::uint32_t, std::string> rank_ngram_artifacts;
    std::map<std::uint32_t, RegisteredNodeProxy> registered_proxies;

    struct Peer {
        int fd            = -1;
        bool registered   = false;
        bool is_aux_client = false;
        std::uint32_t rank = UINT32_MAX;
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

        if (type == MsgType::RegisterNodeProxy) {
            peer.is_aux_client        = true;
            const std::uint32_t nid   = read_u32(p, off, sz);
            std::string adv_host      = read_str(p, off, sz);
            const std::uint16_t mport = static_cast<std::uint16_t>(read_u32(p, off, sz));
            (void)read_u32(p, off, sz); // local_device_count

            NodeProxyPlan plan{};
            std::vector<std::byte> spec_copy;
            {
                std::lock_guard<std::mutex> lk(mu);
                const auto it = node_plans.find(nid);
                if (it == node_plans.end()) {
                    const std::string err = "bootstrap unknown node_id in RegisterNodeProxy: " +
                                            std::to_string(nid);
                    (void)send_frame(peer.fd, MsgType::Error, err.data(), err.size(), 1000);
                    return;
                }
                plan      = it->second;
                spec_copy = runtime_spec_blob;
                if (adv_host.empty()) { adv_host = resolve_peer_ipv4(peer.fd); }
                registered_proxies[nid] = RegisteredNodeProxy{
                    nid, adv_host, mport, plan.global_ranks, plan.device_ids};
            }

            std::vector<std::byte> rep;
            append_u32(rep, plan.node_id);
            append_u32(rep, static_cast<std::uint32_t>(plan.global_ranks.size()));
            for (auto r : plan.global_ranks) { append_u32(rep, r); }
            append_u32(rep, static_cast<std::uint32_t>(plan.device_ids.size()));
            for (auto d : plan.device_ids) { append_u32(rep, d); }
            append_str(rep, plan.artifact_override);
            append_str(rep, plan.ngram_artifact_override);
            append_bytes(rep, spec_copy);
            (void)send_frame(peer.fd, MsgType::NodeProxyWelcome, rep.data(), rep.size(), 5000);
            return;
        }

        if (type == MsgType::FetchSpecReq) {
            peer.is_aux_client      = true;
            const std::uint32_t rk  = read_u32(p, off, sz);
            std::vector<std::byte> spec_copy;
            std::string art_ovr;
            std::string ngram_ovr;
            {
                std::lock_guard<std::mutex> lk(mu);
                spec_copy = runtime_spec_blob;
                if (const auto it = rank_artifacts.find(rk); it != rank_artifacts.end()) {
                    art_ovr = it->second;
                }
                if (const auto it = rank_ngram_artifacts.find(rk);
                    it != rank_ngram_artifacts.end()) {
                    ngram_ovr = it->second;
                }
            }
            if (spec_copy.empty()) {
                const std::string err = "bootstrap coordinator has no runtime_spec configured";
                (void)send_frame(peer.fd, MsgType::Error, err.data(), err.size(), 1000);
                return;
            }
            std::vector<std::byte> rep;
            append_bytes(rep, spec_copy);
            append_str(rep, art_ovr);
            append_str(rep, ngram_ovr);
            (void)send_frame(peer.fd, MsgType::FetchSpecReply, rep.data(), rep.size(), 5000);
            return;
        }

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
            const std::uint64_t gid      = read_u64(p, off, sz);
            const std::uint32_t gsize    = read_u32(p, off, sz);
            const std::uint32_t lrank    = read_u32(p, off, sz);
            const std::uint32_t blob_len = read_u32(p, off, sz);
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
                            peers.push_back(Peer{cfd, false, false, UINT32_MAX});
                        }
                    }
                }
                idx = 1;
            }

            for (std::size_t pi = 0; idx < pfds.size() && pi < peers.size(); ++pi) {
                if (peers[pi].fd < 0) { continue; }
                const short rev = pfds[idx++].revents;
                if (rev == 0) { continue; }
                MsgType t{};
                std::vector<std::byte> buf;
                if (!recv_frame(peers[pi].fd, t, buf, 500)) {
                    const bool aux                = peers[pi].is_aux_client;
                    const std::uint32_t dead_rank = peers[pi].rank;
                    ::close(peers[pi].fd);
                    peers[pi].fd = -1;
                    // Aux clients (RegisterNodeProxy / FetchSpecReq) close immediately after reply.
                    if (!aux && !stop_flag.load(std::memory_order_acquire) &&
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
    impl_->req_port        = port;
    impl_->world_size      = world_size;
    impl_->expected_digest = expected_topology_digest;
}

BootstrapCoordinator::~BootstrapCoordinator() { stop(); }

void BootstrapCoordinator::set_runtime_spec(std::vector<std::byte> spec_blob) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->runtime_spec_blob = std::move(spec_blob);
}

void BootstrapCoordinator::set_node_proxy_plans(std::vector<NodeProxyPlan> plans) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->node_plans.clear();
    for (auto& pl : plans) {
        if (!pl.artifact_override.empty()) {
            for (const auto r : pl.global_ranks) { impl_->rank_artifacts[r] = pl.artifact_override; }
        }
        if (!pl.ngram_artifact_override.empty()) {
            for (const auto r : pl.global_ranks) {
                impl_->rank_ngram_artifacts[r] = pl.ngram_artifact_override;
            }
        }
        const std::uint32_t nid = pl.node_id;
        impl_->node_plans[nid]  = std::move(pl);
    }
}

void BootstrapCoordinator::set_rank_artifact_override(std::uint32_t global_rank,
                                                      std::string artifact_path) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->rank_artifacts[global_rank] = std::move(artifact_path);
}

void BootstrapCoordinator::set_rank_ngram_artifact_override(std::uint32_t global_rank,
                                                            std::string ngram_artifact_path) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->rank_ngram_artifacts[global_rank] = std::move(ngram_artifact_path);
}

void BootstrapCoordinator::start() {
    const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { throw std::runtime_error("BootstrapCoordinator: socket() failed"); }
    int one = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(impl_->req_port);
    if (impl_->bind_host.empty() || impl_->bind_host == "0.0.0.0") {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, impl_->bind_host.c_str(), &addr.sin_addr) != 1) {
        ::close(srv);
        throw std::invalid_argument("BootstrapCoordinator: invalid IPv4 bind_host: " +
                                    impl_->bind_host);
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(srv, SOMAXCONN) != 0) {
        const int err = errno;
        ::close(srv);
        throw std::runtime_error("BootstrapCoordinator: bind/listen failed on " + impl_->bind_host +
                                 ":" + std::to_string(impl_->req_port) +
                                 " (errno=" + std::to_string(err) + ")");
    }
    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    ::getsockname(srv, reinterpret_cast<sockaddr*>(&bound), &blen);
    impl_->bound_port = ntohs(bound.sin_port);
    impl_->listen_fd  = srv;
    impl_->stop_flag.store(false, std::memory_order_release);
    impl_->worker = std::thread([this]() { impl_->run_loop(); });
}

std::uint16_t BootstrapCoordinator::bound_port() const noexcept { return impl_->bound_port; }

std::vector<RegisteredNodeProxy> BootstrapCoordinator::registered_node_proxies() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    std::vector<RegisteredNodeProxy> out;
    out.reserve(impl_->registered_proxies.size());
    for (const auto& [_, rp] : impl_->registered_proxies) { out.push_back(rp); }
    return out;
}

void BootstrapCoordinator::abort_all() noexcept {
    if (!impl_) { return; }
    impl_->aborted_flag.store(true, std::memory_order_release);
    stop();
}

void BootstrapCoordinator::stop() noexcept {
    if (!impl_) { return; }
    impl_->stop_flag.store(true, std::memory_order_release);
    if (impl_->worker.joinable()) { impl_->worker.join(); }
    if (impl_->listen_fd >= 0) {
        ::close(impl_->listen_fd);
        impl_->listen_fd = -1;
    }
}

bool BootstrapCoordinator::aborted() const noexcept {
    return impl_ && impl_->aborted_flag.load(std::memory_order_acquire);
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

NodeProxyWelcome BootstrapClient::register_node_proxy(const std::string& master_host,
                                                      std::uint16_t port,
                                                      const NodeProxyRegistration& reg,
                                                      int timeout_ms) {
    const int fd =
        connect_tcp_with_retry(master_host, port, timeout_ms, "BootstrapClient::register_node_proxy");
    try {
        std::vector<std::byte> payload;
        append_u32(payload, reg.node_id);
        append_str(payload, reg.advertise_host);
        append_u32(payload, static_cast<std::uint32_t>(reg.mux_port));
        append_u32(payload, reg.local_device_count);
        if (!send_frame(fd, MsgType::RegisterNodeProxy, payload.data(), payload.size(),
                        timeout_ms)) {
            throw std::runtime_error("BootstrapClient::register_node_proxy send failed");
        }
        MsgType rt{};
        std::vector<std::byte> rep;
        if (!recv_frame(fd, rt, rep, timeout_ms)) {
            throw std::runtime_error("BootstrapClient::register_node_proxy recv failed");
        }
        ::close(fd);
        if (rt == MsgType::Error) {
            throw std::runtime_error(
                std::string(reinterpret_cast<const char*>(rep.data()), rep.size()));
        }
        if (rt != MsgType::NodeProxyWelcome) {
            throw std::runtime_error("BootstrapClient::register_node_proxy unexpected reply");
        }
        std::size_t off = 0;
        const auto* p   = rep.data();
        const auto sz   = rep.size();
        NodeProxyWelcome w{};
        w.node_id             = read_u32(p, off, sz);
        const std::uint32_t nr = read_u32(p, off, sz);
        w.global_ranks.resize(nr);
        for (std::uint32_t i = 0; i < nr; ++i) { w.global_ranks[i] = read_u32(p, off, sz); }
        const std::uint32_t nd = read_u32(p, off, sz);
        w.device_ids.resize(nd);
        for (std::uint32_t i = 0; i < nd; ++i) { w.device_ids[i] = read_u32(p, off, sz); }
        w.artifact_override       = read_str(p, off, sz);
        w.ngram_artifact_override = read_str(p, off, sz);
        w.runtime_spec_blob       = read_bytes(p, off, sz);
        return w;
    } catch (...) {
        ::close(fd);
        throw;
    }
}

FetchedRuntimeSpec BootstrapClient::fetch_runtime_spec(const std::string& master_host,
                                                       std::uint16_t port,
                                                       std::uint32_t global_rank, int timeout_ms) {
    const int fd =
        connect_tcp_with_retry(master_host, port, timeout_ms, "BootstrapClient::fetch_runtime_spec");
    try {
        std::vector<std::byte> payload;
        append_u32(payload, global_rank);
        if (!send_frame(fd, MsgType::FetchSpecReq, payload.data(), payload.size(), timeout_ms)) {
            throw std::runtime_error("BootstrapClient::fetch_runtime_spec send failed");
        }
        MsgType rt{};
        std::vector<std::byte> rep;
        if (!recv_frame(fd, rt, rep, timeout_ms)) {
            throw std::runtime_error("BootstrapClient::fetch_runtime_spec recv failed");
        }
        ::close(fd);
        if (rt == MsgType::Error) {
            throw std::runtime_error(
                std::string(reinterpret_cast<const char*>(rep.data()), rep.size()));
        }
        if (rt != MsgType::FetchSpecReply) {
            throw std::runtime_error("BootstrapClient::fetch_runtime_spec unexpected reply");
        }
        std::size_t off = 0;
        const auto* p   = rep.data();
        const auto sz   = rep.size();
        FetchedRuntimeSpec out{};
        out.runtime_spec_blob       = read_bytes(p, off, sz);
        out.artifact_override       = read_str(p, off, sz);
        out.ngram_artifact_override = read_str(p, off, sz);
        return out;
    } catch (...) {
        ::close(fd);
        throw;
    }
}

void BootstrapClient::connect(const std::string& master_host, std::uint16_t port,
                              std::uint32_t global_rank, std::uint64_t topology_digest,
                              int timeout_ms) {
    close();
    const int fd = connect_tcp_with_retry(master_host, port, timeout_ms, "BootstrapClient");
    impl_->fd    = fd;

    std::vector<std::byte> hello;
    append_u32(hello, global_rank);
    append_u64(hello, topology_digest);
    if (!send_frame(impl_->fd, MsgType::Hello, hello.data(), hello.size(), timeout_ms)) {
        close();
        throw std::runtime_error("BootstrapClient: failed to send Hello");
    }
    MsgType rt{};
    std::vector<std::byte> reply;
    if (!recv_frame(impl_->fd, rt, reply, timeout_ms)) {
        close();
        throw std::runtime_error("BootstrapClient: failed to receive HelloOk");
    }
    if (rt == MsgType::Error) {
        close();
        throw std::runtime_error(
            std::string(reinterpret_cast<const char*>(reply.data()), reply.size()));
    }
    if (rt != MsgType::HelloOk) {
        close();
        throw std::runtime_error("BootstrapClient: unexpected Hello reply");
    }
}

std::vector<std::vector<std::byte>> BootstrapClient::exchange_group_endpoints(
    model::GroupId group_id, std::uint32_t group_size, std::uint32_t local_group_rank,
    std::span<const std::byte> local_endpoint, int timeout_ms) {
    if (impl_->fd < 0) { throw std::logic_error("BootstrapClient not connected"); }
    std::vector<std::byte> req;
    append_u64(req, group_id);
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
        throw std::runtime_error("BootstrapClient: unexpected GroupReply type");
    }
    std::size_t off         = 0;
    const std::uint32_t cnt = read_u32(rep.data(), off, rep.size());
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
