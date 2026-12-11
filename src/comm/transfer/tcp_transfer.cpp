#include "comm/internal_plugins.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/log.h"

#if NINFER_HAS_GPU
#include <cuda_runtime_api.h>
#endif

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::comm {
namespace {

constexpr std::uint32_t kTcpEndpointMagic = 0x54435045U; // "TCPE"
constexpr std::uint32_t kTcpPullMagic     = 0x54435050U; // "TCPP"
constexpr std::uint32_t kTcpRespMagic     = 0x54435052U; // "TCPR"
constexpr std::uint32_t kTcpWireVersion   = 1U;
constexpr std::size_t kDefaultChunkBytes  = 4U << 20;    // 4 MiB staging chunks

struct StagingBuffer {
    std::byte* ptr    = nullptr;
    std::size_t bytes = 0;
    bool pinned       = false;

    StagingBuffer() = default;
    StagingBuffer(std::size_t n, bool want_pinned) : bytes(n) {
        if (n == 0U) { return; }
#if NINFER_HAS_GPU
        if (want_pinned) {
            void* p = nullptr;
            if (cudaHostAlloc(&p, n, cudaHostAllocDefault) == cudaSuccess && p != nullptr) {
                ptr    = static_cast<std::byte*>(p);
                pinned = true;
                return;
            }
        }
#else
        (void)want_pinned;
#endif
        ptr    = new std::byte[n];
        pinned = false;
    }

    ~StagingBuffer() { release(); }

    StagingBuffer(const StagingBuffer&)            = delete;
    StagingBuffer& operator=(const StagingBuffer&) = delete;
    StagingBuffer(StagingBuffer&& o) noexcept
        : ptr(o.ptr), bytes(o.bytes), pinned(o.pinned) {
        o.ptr    = nullptr;
        o.bytes  = 0;
        o.pinned = false;
    }
    StagingBuffer& operator=(StagingBuffer&& o) noexcept {
        if (this != &o) {
            release();
            ptr      = o.ptr;
            bytes    = o.bytes;
            pinned   = o.pinned;
            o.ptr    = nullptr;
            o.bytes  = 0;
            o.pinned = false;
        }
        return *this;
    }

    void release() noexcept {
        if (ptr == nullptr) { return; }
#if NINFER_HAS_GPU
        if (pinned) {
            (void)cudaFreeHost(ptr);
        } else {
            delete[] ptr;
        }
#else
        delete[] ptr;
#endif
        ptr    = nullptr;
        bytes  = 0;
        pinned = false;
    }
};

void tune_tcp_socket(int fd) noexcept {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    int buf = 4 << 20;
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
}

bool wait_fd_ready(int fd, short events, std::chrono::steady_clock::time_point deadline) {
    while (true) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) { return false; }
        const auto rem_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        const int poll_ms = static_cast<int>(std::min<long long>(rem_ms, 200LL));
        pollfd pfd{};
        pfd.fd     = fd;
        pfd.events = events;
        const int rc = ::poll(&pfd, 1, std::max(1, poll_ms));
        if (rc > 0) { return (pfd.revents & (events | POLLERR | POLLHUP | POLLNVAL)) != 0; }
        if (rc < 0 && errno != EINTR) { return false; }
    }
}

bool send_all_bounded(int fd, const void* data, std::size_t n,
                      std::chrono::steady_clock::time_point deadline,
                      const std::atomic<bool>& abort_flag) {
    const auto* p = static_cast<const std::byte*>(data);
    std::size_t sent = 0;
    while (sent < n) {
        if (abort_flag.load(std::memory_order_acquire)) { return false; }
        if (std::chrono::steady_clock::now() >= deadline) { return false; }
        const ssize_t rc = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (rc > 0) {
            sent += static_cast<std::size_t>(rc);
            continue;
        }
        if (rc < 0 && errno == EINTR) { continue; }
        if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            if (!wait_fd_ready(fd, POLLOUT, deadline)) { return false; }
            continue;
        }
        return false;
    }
    return true;
}

bool recv_all_bounded(int fd, void* data, std::size_t n,
                      std::chrono::steady_clock::time_point deadline,
                      const std::atomic<bool>& abort_flag) {
    auto* p = static_cast<std::byte*>(data);
    std::size_t got = 0;
    while (got < n) {
        if (abort_flag.load(std::memory_order_acquire)) { return false; }
        if (std::chrono::steady_clock::now() >= deadline) { return false; }
        const ssize_t rc = ::recv(fd, p + got, n - got, 0);
        if (rc > 0) {
            got += static_cast<std::size_t>(rc);
            continue;
        }
        if (rc == 0) { return false; }
        if (errno == EINTR) { continue; }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            if (!wait_fd_ready(fd, POLLIN, deadline)) { return false; }
            continue;
        }
        return false;
    }
    return true;
}

std::vector<std::string> discover_local_ipv4_addrs(const std::string& preferred_a,
                                                   const std::string& preferred_b) {
    std::vector<std::string> out;
    auto push_unique = [&](const std::string& s) {
        if (!s.empty() && s != "0.0.0.0" &&
            std::find(out.begin(), out.end(), s) == out.end()) {
            out.push_back(s);
        }
    };
    push_unique(preferred_a);
    push_unique(preferred_b);

    ifaddrs* ifa = nullptr;
    if (::getifaddrs(&ifa) == 0 && ifa != nullptr) {
        for (ifaddrs* cur = ifa; cur != nullptr; cur = cur->ifa_next) {
            if (cur->ifa_addr == nullptr || cur->ifa_addr->sa_family != AF_INET) { continue; }
            const auto* sin = reinterpret_cast<const sockaddr_in*>(cur->ifa_addr);
            char buf[INET_ADDRSTRLEN]{};
            if (::inet_ntop(AF_INET, &sin->sin_addr, buf, sizeof(buf)) != nullptr) {
                const std::string ip(buf);
                if (ip != "127.0.0.1") { push_unique(ip); }
            }
        }
        ::freeifaddrs(ifa);
    }
    push_unique("127.0.0.1");
    return out;
}

int connect_tcp_bounded(const std::string& host, std::uint16_t port, int timeout_ms) {
    addrinfo hints{};
    hints.ai_family   = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res     = nullptr;
    const std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || res == nullptr) {
        return -1;
    }
    int fd = -1;
    for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
        fd = ::socket(cur->ai_family, cur->ai_socktype | SOCK_NONBLOCK | SOCK_CLOEXEC,
                      cur->ai_protocol);
        if (fd < 0) { continue; }
        const int rc = ::connect(fd, cur->ai_addr, cur->ai_addrlen);
        if (rc == 0) {
            tune_tcp_socket(fd);
            break;
        }
        if (errno == EINPROGRESS) {
            pollfd pfd{};
            pfd.fd     = fd;
            pfd.events = POLLOUT;
            const int prc = ::poll(&pfd, 1, timeout_ms);
            int so_err    = 0;
            socklen_t len = sizeof(so_err);
            if (prc > 0 && ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 &&
                so_err == 0) {
                tune_tcp_socket(fd);
                break;
            }
        }
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    return fd;
}

struct WireOp {
    std::uint64_t src_offset;
    std::uint64_t bytes;
    std::uint64_t src_pitch;
    std::uint64_t height;
};

struct PullHeader {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint64_t client_instance_id;
    std::uint64_t client_incarnation_epoch;
    std::uint64_t window_id;
    std::uint64_t kv_abi_lo;
    std::uint64_t kv_abi_hi;
    std::uint32_t num_ops;
    std::uint32_t reserved;
};

struct RespHeader {
    std::uint32_t magic;
    std::uint32_t status; // 0 = OK, else error
    std::uint64_t total_bytes;
};

bool validate_op_bounds(const MemorySpan& arena, std::uint64_t offset, std::size_t row_bytes,
                        std::size_t pitch, std::size_t height) noexcept {
    if (row_bytes == 0U || height == 0U) { return true; }
    if (offset > arena.bytes) { return false; }
    if (height == 1U) { return row_bytes <= arena.bytes - offset; }
    const std::size_t eff_pitch = (pitch == 0U) ? row_bytes : pitch;
    if (eff_pitch < row_bytes) { return false; }
    const std::size_t span_bytes = (height - 1U) * eff_pitch + row_bytes;
    return span_bytes <= arena.bytes - offset;
}

class TcpTransferBackend final : public TransferBackend {
public:
    TcpTransferBackend() = default;

    ~TcpTransferBackend() override { shutdown(); }

    std::string_view name() const noexcept override { return "tcp"; }

    int priority_for(const RankWindowDescriptor& /*local*/,
                     const RankWindowDescriptor& /*remote*/) const noexcept override {
        return 10;
    }

    void configure(const PdTransferConfig& cfg) override {
        std::lock_guard<std::mutex> lock(mu_);
        cfg_ = cfg;
    }

    TransferWindowHandle register_arena(MemorySpan span, Hash128 kv_abi_fingerprint) override {
        validate_memory_span(span);
        std::lock_guard<std::mutex> lock(mu_);
        ensure_listener_locked();
        const std::uint64_t wid = next_window_id_++;
        windows_.emplace(wid, WindowRec{wid, span, kv_abi_fingerprint});
        return TransferWindowHandle{wid, span, kv_abi_fingerprint};
    }

    void unregister_arena(TransferWindowHandle handle) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        windows_.erase(handle.window_id);
    }

    std::vector<std::byte> export_endpoint(TransferWindowHandle handle) const override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = windows_.find(handle.window_id);
        if (it == windows_.end()) {
            throw std::invalid_argument("tcp_transfer::export_endpoint: unknown window");
        }
        const auto addrs = discover_local_ipv4_addrs(cfg_.advertised_host, cfg_.data_bind_host);
        std::vector<std::byte> out;
        auto push_u32 = [&](std::uint32_t v) {
            const std::size_t off = out.size();
            out.resize(off + 4U);
            std::memcpy(out.data() + off, &v, 4U);
        };
        auto push_u64 = [&](std::uint64_t v) {
            const std::size_t off = out.size();
            out.resize(off + 8U);
            std::memcpy(out.data() + off, &v, 8U);
        };
        push_u32(kTcpEndpointMagic);
        push_u32(kTcpWireVersion);
        push_u32(static_cast<std::uint32_t>(listen_port_));
        push_u64(handle.window_id);
        push_u64(it->second.kv_abi.lo);
        push_u64(it->second.kv_abi.hi);
        push_u32(static_cast<std::uint32_t>(addrs.size()));
        for (const auto& ip : addrs) {
            push_u32(static_cast<std::uint32_t>(ip.size()));
            const std::size_t off = out.size();
            out.resize(off + ip.size());
            std::memcpy(out.data() + off, ip.data(), ip.size());
        }
        return out;
    }

    std::vector<std::byte> prepare_connect_offer(const TransferPeerKey& /*local*/,
                                                 const TransferPeerKey& /*remote*/,
                                                 TransferWindowHandle /*local_window*/,
                                                 TransferQoS /*qos*/) override {
        // TCP pull client does not need to export a listener handle to connect to P.
        return {};
    }

    void connect_peer(const TransferPeerKey& local, const TransferPeerKey& remote,
                      std::span<const std::byte> remote_endpoint,
                      TransferQoS /*qos*/) override {
        std::size_t pos = 0;
        auto need = [&](std::size_t n) {
            if (n > remote_endpoint.size() - pos) {
                throw std::invalid_argument("tcp_transfer::connect_peer: endpoint truncated");
            }
        };
        auto read_u32 = [&]() {
            need(4U);
            std::uint32_t v = 0;
            std::memcpy(&v, remote_endpoint.data() + pos, 4U);
            pos += 4U;
            return v;
        };
        auto read_u64 = [&]() {
            need(8U);
            std::uint64_t v = 0;
            std::memcpy(&v, remote_endpoint.data() + pos, 8U);
            pos += 8U;
            return v;
        };
        if (read_u32() != kTcpEndpointMagic || read_u32() != kTcpWireVersion) {
            throw std::invalid_argument("tcp_transfer::connect_peer: invalid endpoint magic");
        }
        const auto port       = static_cast<std::uint16_t>(read_u32());
        const auto remote_wid = read_u64();
        const Hash128 rem_abi{read_u64(), read_u64()};
        const auto n_addrs = read_u32();
        std::vector<std::string> addrs;
        addrs.reserve(n_addrs);
        for (std::uint32_t i = 0; i < n_addrs; ++i) {
            const auto len = read_u32();
            need(len);
            addrs.emplace_back(reinterpret_cast<const char*>(remote_endpoint.data() + pos), len);
            pos += len;
        }
        if (addrs.empty() || port == 0U) {
            throw std::invalid_argument("tcp_transfer::connect_peer: empty remote address/port");
        }

        // Probe and choose first reachable IPv4 address.
        int test_fd = -1;
        std::string chosen_ip;
        for (const auto& ip : addrs) {
            test_fd = connect_tcp_bounded(ip, port, 2500);
            if (test_fd >= 0) {
                chosen_ip = ip;
                break;
            }
        }
        if (test_fd < 0) {
            throw std::runtime_error("tcp_transfer::connect_peer: unable to connect to peer port " +
                                     std::to_string(port));
        }

        auto state              = std::make_shared<ClientPeerState>();
        state->local_peer       = local;
        state->remote_peer      = remote;
        state->host             = chosen_ip;
        state->port             = port;
        state->remote_window_id = remote_wid;
        state->remote_abi       = rem_abi;
        state->sock_fd          = test_fd;
        state->worker           = std::thread([this, state] { client_worker_loop(state); });

        std::shared_ptr<ClientPeerState> old_state;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = peers_.find(remote);
            if (it != peers_.end()) { old_state = std::move(it->second); }
            peers_[remote] = std::move(state);
        }
        if (old_state) {
            stop_client_peer(old_state,
                             std::chrono::steady_clock::now() + std::chrono::milliseconds(500));
        }
    }

    void disconnect_inbound(std::uint64_t instance_id, std::uint64_t incarnation_epoch) override {
        std::vector<std::shared_ptr<InboundConn>> victims;
        {
            std::lock_guard<std::mutex> lock(inbound_mu_);
            for (auto& c : inbound_conns_) {
                if (c->client_instance_id.load(std::memory_order_acquire) == instance_id &&
                    c->client_incarnation_epoch.load(std::memory_order_acquire) ==
                        incarnation_epoch) {
                    c->abort.store(true, std::memory_order_release);
                    const int fd = c->fd.load(std::memory_order_acquire);
                    if (fd >= 0) { ::shutdown(fd, SHUT_RDWR); }
                    victims.push_back(c);
                }
            }
        }
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(cfg_.disconnect_deadline_ms);
        for (const auto& c : victims) {
            while (!c->exited.load(std::memory_order_acquire) &&
                   std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
    }

    void disconnect_peer(const TransferPeerKey& remote,
                         std::chrono::steady_clock::time_point deadline) override {
        std::shared_ptr<ClientPeerState> st;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = peers_.find(remote);
            if (it == peers_.end()) { return; }
            st = std::move(it->second);
            peers_.erase(it);
        }
        stop_client_peer(st, deadline);
    }

    bool needs_reconnect(const TransferPeerKey& remote) const noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = peers_.find(remote);
        return it == peers_.end() || it->second->dead.load(std::memory_order_acquire);
    }

    TransferTicket submit_batch(const TransferPeerKey& remote, TransferWindowHandle local_window,
                                TransferDirection dir, std::span<const TransferOp> ops,
                                TransferQoS /*qos*/, void* /*stream_handle*/) override {
        if (dir != TransferDirection::ReadFromRemote) {
            throw std::invalid_argument("tcp_transfer: only ReadFromRemote is supported");
        }
        std::shared_ptr<ClientPeerState> peer;
        MemorySpan local_span;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto wit = windows_.find(local_window.window_id);
            if (wit == windows_.end()) {
                throw std::invalid_argument("tcp_transfer::submit_batch: unknown local window");
            }
            local_span = wit->second.span;
            auto pit   = peers_.find(remote);
            if (pit == peers_.end()) {
                throw std::runtime_error("tcp_transfer::submit_batch: peer not connected");
            }
            peer = pit->second;
        }
        for (const auto& op : ops) {
            if (!validate_op_bounds(local_span, op.dst_offset, op.bytes, op.dst_pitch, op.height)) {
                throw std::out_of_range("tcp_transfer::submit_batch: dst op exceeds local arena");
            }
        }

        const TransferTicket ticket{next_ticket_id_.fetch_add(1U, std::memory_order_relaxed)};
        ClientJob job{};
        job.ticket     = ticket;
        job.local_span = local_span;
        job.ops.assign(ops.begin(), ops.end());
        {
            std::lock_guard<std::mutex> qlock(peer->q_mu);
            peer->queue.push_back(std::move(job));
        }
        peer->q_cv.notify_one();
        return ticket;
    }

    int poll_fd() const noexcept override { return -1; }

    void poll_completions(std::vector<CompletedTransfer>& out) override {
        std::lock_guard<std::mutex> lock(comp_mu_);
        for (auto& c : completed_) { out.push_back(std::move(c)); }
        completed_.clear();
    }

    void abort_ticket(TransferTicket ticket) noexcept override {
        std::lock_guard<std::mutex> lock(abort_mu_);
        aborted_tickets_.push_back(ticket.id);
    }

private:
    struct WindowRec {
        std::uint64_t id = 0;
        MemorySpan span{};
        Hash128 kv_abi{};
    };

    struct InboundConn {
        std::atomic<int> fd{-1};
        std::atomic<bool> abort{false};
        std::atomic<bool> exited{false};
        std::atomic<std::uint64_t> client_instance_id{0};
        std::atomic<std::uint64_t> client_incarnation_epoch{0};
        std::thread thread;
    };

    struct ClientJob {
        TransferTicket ticket{};
        MemorySpan local_span{};
        std::vector<TransferOp> ops;
    };

    struct ClientPeerState {
        TransferPeerKey local_peer{};
        TransferPeerKey remote_peer{};
        std::string host;
        std::uint16_t port             = 0;
        std::uint64_t remote_window_id = 0;
        Hash128 remote_abi{};
        int sock_fd                    = -1;
        std::atomic<bool> stop{false};
        std::atomic<bool> dead{false};
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<ClientJob> queue;
        std::thread worker;
    };

    void ensure_listener_locked() {
        if (listen_fd_ >= 0) { return; }
        const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        if (fd < 0) { throw std::runtime_error("tcp_transfer: socket() failed"); }
        int one = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(0);
        if (!cfg_.data_bind_host.empty() && cfg_.data_bind_host != "0.0.0.0") {
            if (::inet_pton(AF_INET, cfg_.data_bind_host.c_str(), &addr.sin_addr) != 1) {
                addr.sin_addr.s_addr = INADDR_ANY;
            }
        } else {
            addr.sin_addr.s_addr = INADDR_ANY;
        }
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(fd, 64) != 0) {
            const int e = errno;
            ::close(fd);
            throw std::runtime_error("tcp_transfer: bind/listen failed: " +
                                     std::string(std::strerror(e)));
        }
        sockaddr_in bound{};
        socklen_t blen = sizeof(bound);
        (void)::getsockname(fd, reinterpret_cast<sockaddr*>(&bound), &blen);
        listen_fd_   = fd;
        listen_port_ = ntohs(bound.sin_port);
        stop_accept_.store(false, std::memory_order_release);
        accept_thread_ = std::thread([this] { accept_loop(); });
    }

    void accept_loop() {
        while (!stop_accept_.load(std::memory_order_acquire)) {
            pollfd pfd{};
            pfd.fd     = listen_fd_;
            pfd.events = POLLIN;
            const int rc = ::poll(&pfd, 1, 50);
            if (rc <= 0) {
                reap_finished_inbound();
                continue;
            }
            while (!stop_accept_.load(std::memory_order_acquire)) {
                const int cfd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
                if (cfd < 0) { break; }
                tune_tcp_socket(cfd);
                auto conn = std::make_shared<InboundConn>();
                conn->fd.store(cfd, std::memory_order_release);
                conn->thread = std::thread([this, conn] { server_conn_loop(conn); });
                std::lock_guard<std::mutex> lock(inbound_mu_);
                inbound_conns_.push_back(std::move(conn));
            }
            reap_finished_inbound();
        }
    }

    void reap_finished_inbound() {
        std::vector<std::shared_ptr<InboundConn>> done;
        {
            std::lock_guard<std::mutex> lock(inbound_mu_);
            for (auto it = inbound_conns_.begin(); it != inbound_conns_.end();) {
                if ((*it)->exited.load(std::memory_order_acquire)) {
                    done.push_back(std::move(*it));
                    it = inbound_conns_.erase(it);
                } else {
                    ++it;
                }
            }
        }
        for (auto& c : done) {
            if (c->thread.joinable()) { c->thread.join(); }
        }
    }

    void server_conn_loop(const std::shared_ptr<InboundConn>& conn) {
        const int fd = conn->fd.load(std::memory_order_acquire);
        StagingBuffer stage;
        std::size_t stage_cap = kDefaultChunkBytes;
#if NINFER_HAS_GPU
        int cur_cuda_dev      = -1;
        cudaStream_t cstream  = nullptr;
        auto cleanup_cuda     = [&]() {
            if (cstream != nullptr) {
                (void)cudaStreamDestroy(cstream);
                cstream = nullptr;
            }
        };
#endif

        while (!stop_accept_.load(std::memory_order_acquire) &&
               !conn->abort.load(std::memory_order_acquire)) {
            pollfd pfd{};
            pfd.fd     = fd;
            pfd.events = POLLIN;
            const int prc = ::poll(&pfd, 1, 100);
            if (prc == 0) { continue; }
            if (prc < 0) {
                if (errno == EINTR) { continue; }
                break;
            }

            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(cfg_.transfer_timeout_ms);
            PullHeader hdr{};
            if (!recv_all_bounded(fd, &hdr, sizeof(hdr), deadline, conn->abort)) { break; }
            if (hdr.magic != kTcpPullMagic || hdr.version != kTcpWireVersion) { break; }
            conn->client_instance_id.store(hdr.client_instance_id, std::memory_order_release);
            conn->client_incarnation_epoch.store(hdr.client_incarnation_epoch,
                                                 std::memory_order_release);

            std::vector<WireOp> wops(hdr.num_ops);
            if (hdr.num_ops > 0U &&
                !recv_all_bounded(fd, wops.data(), wops.size() * sizeof(WireOp), deadline,
                                  conn->abort)) {
                break;
            }

            MemorySpan span{};
            bool found = false;
            {
                std::lock_guard<std::mutex> lock(mu_);
                auto it = windows_.find(hdr.window_id);
                if (it != windows_.end() && it->second.kv_abi.lo == hdr.kv_abi_lo &&
                    it->second.kv_abi.hi == hdr.kv_abi_hi) {
                    span  = it->second.span;
                    found = true;
                }
            }

            std::uint64_t total_bytes = 0;
            bool ok                   = found;
            if (ok) {
                for (const auto& op : wops) {
                    if (!validate_op_bounds(span, op.src_offset,
                                            static_cast<std::size_t>(op.bytes),
                                            static_cast<std::size_t>(op.src_pitch),
                                            static_cast<std::size_t>(op.height))) {
                        ok = false;
                        break;
                    }
                    total_bytes += op.bytes * op.height;
                }
            }

            RespHeader rh{kTcpRespMagic, ok ? 0U : 1U, ok ? total_bytes : 0U};
            if (!send_all_bounded(fd, &rh, sizeof(rh), deadline, conn->abort)) { break; }
            if (!ok) { continue; }

            const bool is_dev = is_device_memory(span.kind);
#if NINFER_HAS_GPU
            if (is_dev) {
                if (cur_cuda_dev != span.device_id) {
                    cleanup_cuda();
                    if (cudaSetDevice(span.device_id) != cudaSuccess ||
                        cudaStreamCreateWithFlags(&cstream, cudaStreamNonBlocking) != cudaSuccess) {
                        break;
                    }
                    cur_cuda_dev = span.device_id;
                }
            }
#endif
            if (is_dev && stage.ptr == nullptr) { stage = StagingBuffer(stage_cap, true); }

            bool send_ok = true;
            for (const auto& op : wops) {
                if (op.bytes == 0U || op.height == 0U) { continue; }
                const std::size_t row_b = static_cast<std::size_t>(op.bytes);
                const std::size_t h     = static_cast<std::size_t>(op.height);
                const std::size_t pitch =
                    (op.src_pitch == 0U) ? row_b : static_cast<std::size_t>(op.src_pitch);
                const std::byte* base = span.data + op.src_offset;

                if (!is_dev) {
                    if (h == 1U || pitch == row_b) {
                        send_ok = send_all_bounded(fd, base, row_b * h, deadline, conn->abort);
                    } else {
                        for (std::size_t r = 0; r < h && send_ok; ++r) {
                            send_ok = send_all_bounded(fd, base + r * pitch, row_b, deadline,
                                                       conn->abort);
                        }
                    }
                } else {
#if NINFER_HAS_GPU
                    if (h == 1U || pitch == row_b) {
                        std::size_t rem = row_b * h;
                        std::size_t off = 0;
                        while (rem > 0U && send_ok) {
                            const std::size_t chunk = std::min(rem, stage.bytes);
                            if (cudaMemcpyAsync(stage.ptr, base + off, chunk,
                                                cudaMemcpyDeviceToHost, cstream) != cudaSuccess ||
                                cudaStreamSynchronize(cstream) != cudaSuccess) {
                                send_ok = false;
                                break;
                            }
                            send_ok = send_all_bounded(fd, stage.ptr, chunk, deadline, conn->abort);
                            off += chunk;
                            rem -= chunk;
                        }
                    } else {
                        const std::size_t max_rows = std::max<std::size_t>(1U, stage.bytes / row_b);
                        if (row_b > stage.bytes) { stage = StagingBuffer(row_b, true); }
                        std::size_t row_done = 0;
                        while (row_done < h && send_ok) {
                            const std::size_t batch_rows = std::min(h - row_done, max_rows);
                            if (cudaMemcpy2DAsync(stage.ptr, row_b, base + row_done * pitch, pitch,
                                                  row_b, batch_rows, cudaMemcpyDeviceToHost,
                                                  cstream) != cudaSuccess ||
                                cudaStreamSynchronize(cstream) != cudaSuccess) {
                                send_ok = false;
                                break;
                            }
                            send_ok = send_all_bounded(fd, stage.ptr, batch_rows * row_b, deadline,
                                                       conn->abort);
                            row_done += batch_rows;
                        }
                    }
#else
                    send_ok = false;
#endif
                }
                if (!send_ok) { break; }
            }
            if (!send_ok) { break; }
        }

#if NINFER_HAS_GPU
        cleanup_cuda();
#endif
        const int cfd = conn->fd.exchange(-1, std::memory_order_acq_rel);
        if (cfd >= 0) { ::close(cfd); }
        conn->exited.store(true, std::memory_order_release);
    }

    void client_worker_loop(const std::shared_ptr<ClientPeerState>& st) {
        StagingBuffer stage;
#if NINFER_HAS_GPU
        int cur_cuda_dev     = -1;
        cudaStream_t cstream = nullptr;
        auto cleanup_cuda    = [&]() {
            if (cstream != nullptr) {
                (void)cudaStreamDestroy(cstream);
                cstream = nullptr;
            }
        };
#endif

        while (true) {
            ClientJob job;
            {
                std::unique_lock<std::mutex> lock(st->q_mu);
                st->q_cv.wait(lock, [&] {
                    return st->stop.load(std::memory_order_acquire) || !st->queue.empty();
                });
                if (st->queue.empty()) { break; }
                job = std::move(st->queue.front());
                st->queue.pop_front();
            }

            const auto t0       = std::chrono::steady_clock::now();
            const auto deadline = t0 + std::chrono::milliseconds(cfg_.transfer_timeout_ms);
            CompletedTransfer comp{};
            comp.ticket  = job.ticket;
            comp.backend = "tcp";

            if (st->stop.load(std::memory_order_acquire) ||
                st->dead.load(std::memory_order_acquire)) {
                comp.ok             = false;
                comp.remote_retired = true;
                comp.error          = "tcp_transfer: peer disconnected";
                push_completion(std::move(comp));
                continue;
            }

            if (st->sock_fd < 0) {
                st->sock_fd = connect_tcp_bounded(st->host, st->port, 2500);
                if (st->sock_fd < 0) {
                    st->dead.store(true, std::memory_order_release);
                    comp.ok             = false;
                    comp.remote_retired = true;
                    comp.error          = "tcp_transfer: reconnect failed";
                    push_completion(std::move(comp));
                    continue;
                }
            }

            PullHeader hdr{};
            hdr.magic                    = kTcpPullMagic;
            hdr.version                  = kTcpWireVersion;
            hdr.client_instance_id       = st->local_peer.instance_id;
            hdr.client_incarnation_epoch = st->local_peer.incarnation_epoch;
            hdr.window_id                = st->remote_window_id;
            hdr.kv_abi_lo                = st->remote_abi.lo;
            hdr.kv_abi_hi                = st->remote_abi.hi;
            hdr.num_ops                  = static_cast<std::uint32_t>(job.ops.size());

            std::vector<WireOp> wops;
            wops.reserve(job.ops.size());
            std::uint64_t expected_bytes = 0;
            for (const auto& op : job.ops) {
                wops.push_back(WireOp{op.src_offset, op.bytes, op.src_pitch, op.height});
                expected_bytes += op.bytes * op.height;
            }

            bool ok = send_all_bounded(st->sock_fd, &hdr, sizeof(hdr), deadline, st->stop);
            if (ok && !wops.empty()) {
                ok = send_all_bounded(st->sock_fd, wops.data(), wops.size() * sizeof(WireOp),
                                      deadline, st->stop);
            }
            RespHeader rh{};
            if (ok) { ok = recv_all_bounded(st->sock_fd, &rh, sizeof(rh), deadline, st->stop); }
            if (!ok || rh.magic != kTcpRespMagic || rh.status != 0U ||
                rh.total_bytes != expected_bytes) {
                if (st->sock_fd >= 0) {
                    ::close(st->sock_fd);
                    st->sock_fd = -1;
                }
                st->dead.store(true, std::memory_order_release);
                comp.ok             = false;
                comp.remote_retired = true;
                comp.error = !ok ? "tcp_transfer: socket I/O error or timeout"
                                 : "tcp_transfer: remote rejected pull request";
                push_completion(std::move(comp));
                continue;
            }

            const bool is_dev = is_device_memory(job.local_span.kind);
#if NINFER_HAS_GPU
            if (is_dev) {
                if (cur_cuda_dev != job.local_span.device_id) {
                    cleanup_cuda();
                    if (cudaSetDevice(job.local_span.device_id) != cudaSuccess ||
                        cudaStreamCreateWithFlags(&cstream, cudaStreamNonBlocking) != cudaSuccess) {
                        ok = false;
                    } else {
                        cur_cuda_dev = job.local_span.device_id;
                    }
                }
                if (ok && stage.ptr == nullptr) { stage = StagingBuffer(kDefaultChunkBytes, true); }
            }
#endif

            for (const auto& op : job.ops) {
                if (!ok) { break; }
                if (op.bytes == 0U || op.height == 0U) { continue; }
                const std::size_t row_b = op.bytes;
                const std::size_t h     = op.height;
                const std::size_t pitch = (op.dst_pitch == 0U) ? row_b : op.dst_pitch;
                std::byte* dst_base     = job.local_span.data + op.dst_offset;

                if (!is_dev) {
                    if (h == 1U || pitch == row_b) {
                        ok = recv_all_bounded(st->sock_fd, dst_base, row_b * h, deadline, st->stop);
                    } else {
                        for (std::size_t r = 0; r < h && ok; ++r) {
                            ok = recv_all_bounded(st->sock_fd, dst_base + r * pitch, row_b,
                                                  deadline, st->stop);
                        }
                    }
                } else {
#if NINFER_HAS_GPU
                    if (h == 1U || pitch == row_b) {
                        std::size_t rem = row_b * h;
                        std::size_t off = 0;
                        while (rem > 0U && ok) {
                            const std::size_t chunk = std::min(rem, stage.bytes);
                            ok = recv_all_bounded(st->sock_fd, stage.ptr, chunk, deadline,
                                                  st->stop);
                            if (ok) {
                                if (cudaMemcpyAsync(dst_base + off, stage.ptr, chunk,
                                                    cudaMemcpyHostToDevice, cstream) !=
                                        cudaSuccess ||
                                    cudaStreamSynchronize(cstream) != cudaSuccess) {
                                    ok = false;
                                }
                            }
                            off += chunk;
                            rem -= chunk;
                        }
                    } else {
                        if (row_b > stage.bytes) { stage = StagingBuffer(row_b, true); }
                        const std::size_t max_rows = std::max<std::size_t>(1U, stage.bytes / row_b);
                        std::size_t row_done       = 0;
                        while (row_done < h && ok) {
                            const std::size_t batch_rows = std::min(h - row_done, max_rows);
                            ok = recv_all_bounded(st->sock_fd, stage.ptr, batch_rows * row_b,
                                                  deadline, st->stop);
                            if (ok) {
                                if (cudaMemcpy2DAsync(dst_base + row_done * pitch, pitch,
                                                      stage.ptr, row_b, row_b, batch_rows,
                                                      cudaMemcpyHostToDevice, cstream) !=
                                        cudaSuccess ||
                                    cudaStreamSynchronize(cstream) != cudaSuccess) {
                                    ok = false;
                                }
                            }
                            row_done += batch_rows;
                        }
                    }
#else
                    ok = false;
#endif
                }
            }

            if (!ok) {
                if (st->sock_fd >= 0) {
                    ::close(st->sock_fd);
                    st->sock_fd = -1;
                }
                st->dead.store(true, std::memory_order_release);
                comp.ok             = false;
                comp.remote_retired = true;
                comp.error          = "tcp_transfer: payload receive or H2D copy failed";
            } else {
                comp.ok             = true;
                comp.remote_retired = true;
                comp.bytes          = static_cast<std::size_t>(expected_bytes);
                comp.duration_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
            }
            push_completion(std::move(comp));
        }

#if NINFER_HAS_GPU
        cleanup_cuda();
#endif
        if (st->sock_fd >= 0) {
            ::close(st->sock_fd);
            st->sock_fd = -1;
        }
    }

    void stop_client_peer(const std::shared_ptr<ClientPeerState>& st,
                          std::chrono::steady_clock::time_point /*deadline*/) {
        st->stop.store(true, std::memory_order_release);
        if (st->sock_fd >= 0) { ::shutdown(st->sock_fd, SHUT_RDWR); }
        st->q_cv.notify_all();
        if (st->worker.joinable()) { st->worker.join(); }
    }

    void push_completion(CompletedTransfer c) {
        std::lock_guard<std::mutex> lock(comp_mu_);
        completed_.push_back(std::move(c));
    }

    void shutdown() noexcept {
        stop_accept_.store(true, std::memory_order_release);
        if (listen_fd_ >= 0) {
            ::shutdown(listen_fd_, SHUT_RDWR);
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        if (accept_thread_.joinable()) { accept_thread_.join(); }

        std::vector<std::shared_ptr<ClientPeerState>> all_peers;
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (auto& [_, p] : peers_) { all_peers.push_back(std::move(p)); }
            peers_.clear();
        }
        for (auto& p : all_peers) {
            stop_client_peer(p, std::chrono::steady_clock::now() + std::chrono::seconds(1));
        }

        std::vector<std::shared_ptr<InboundConn>> all_in;
        {
            std::lock_guard<std::mutex> lock(inbound_mu_);
            all_in.swap(inbound_conns_);
        }
        for (auto& c : all_in) {
            c->abort.store(true, std::memory_order_release);
            const int fd = c->fd.load(std::memory_order_acquire);
            if (fd >= 0) { ::shutdown(fd, SHUT_RDWR); }
        }
        for (auto& c : all_in) {
            if (c->thread.joinable()) { c->thread.join(); }
        }
    }

    mutable std::mutex mu_;
    PdTransferConfig cfg_{};
    std::uint64_t next_window_id_ = 1;
    std::map<std::uint64_t, WindowRec> windows_;
    std::map<TransferPeerKey, std::shared_ptr<ClientPeerState>> peers_;

    int listen_fd_              = -1;
    std::uint16_t listen_port_  = 0;
    std::atomic<bool> stop_accept_{false};
    std::thread accept_thread_;

    std::mutex inbound_mu_;
    std::vector<std::shared_ptr<InboundConn>> inbound_conns_;

    std::atomic<std::uint64_t> next_ticket_id_{1};
    std::mutex comp_mu_;
    std::vector<CompletedTransfer> completed_;
    std::mutex abort_mu_;
    std::vector<std::uint64_t> aborted_tickets_;
};

class TcpTransferPlugin final : public TransferBackendPlugin {
public:
    std::string_view name() const noexcept override { return "tcp"; }
    int priority_for(const RankWindowDescriptor& /*local*/,
                     const RankWindowDescriptor& /*remote*/) const noexcept override {
        return 10;
    }
    std::unique_ptr<TransferBackend> create() const override {
        return std::make_unique<TcpTransferBackend>();
    }
};

} // namespace

std::shared_ptr<TransferBackendPlugin> detail::make_tcp_transfer_plugin() {
    return std::make_shared<TcpTransferPlugin>();
}

} // namespace ninfer::comm
