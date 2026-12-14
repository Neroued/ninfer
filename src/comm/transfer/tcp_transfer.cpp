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
#include <optional>
#include <set>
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
    int buf = 16 << 20;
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

// Pack [slice_begin, slice_begin + slice_len) from arbitrary 1D/2D WireOps into contiguous dst_flat.
// For GPU arenas, enqueues async D2H copies onto `stream` without synchronizing (caller records event).
bool pack_tcp_ops_slice(const MemorySpan& src_arena, std::span<const WireOp> ops,
                        const std::vector<std::uint64_t>& prefix, std::uint64_t slice_begin,
                        std::size_t slice_len, std::byte* dst_flat
#if NINFER_HAS_GPU
                        ,
                        cudaStream_t stream
#endif
) {
    const bool is_dev   = is_device_memory(src_arena.kind);
    std::size_t written = 0;
    auto it             = std::upper_bound(prefix.begin(), prefix.end(), slice_begin);
    std::size_t idx =
        (it == prefix.begin()) ? 0U : static_cast<std::size_t>((it - prefix.begin()) - 1);

    while (written < slice_len && idx < ops.size()) {
        const auto& op          = ops[idx];
        const std::uint64_t op0 = prefix[idx];
        const std::uint64_t op1 = prefix[idx + 1U];
        const std::uint64_t cur = slice_begin + written;
        if (cur >= op1) {
            ++idx;
            continue;
        }
        const std::uint64_t in_op_off = cur - op0;
        const std::size_t take =
            static_cast<std::size_t>(std::min<std::uint64_t>(slice_len - written, op1 - cur));
        const std::size_t row_b = static_cast<std::size_t>(op.bytes);
        const std::size_t pitch =
            (op.src_pitch == 0U) ? row_b : static_cast<std::size_t>(op.src_pitch);
        const std::byte* base = src_arena.data + op.src_offset;

        if (op.height == 1U || pitch == row_b) {
            if (is_dev) {
#if NINFER_HAS_GPU
                if (cudaMemcpyAsync(dst_flat + written, base + in_op_off, take,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    return false;
                }
#else
                return false;
#endif
            } else {
                std::memcpy(dst_flat + written, base + in_op_off, take);
            }
            written += take;
        } else {
            std::size_t rem = take;
            std::uint64_t p = in_op_off;
            while (rem > 0U) {
                const std::size_t row = static_cast<std::size_t>(p / row_b);
                const std::size_t col = static_cast<std::size_t>(p % row_b);
                if (col == 0U && rem >= row_b) {
                    const std::size_t full_rows = rem / row_b;
                    if (is_dev) {
#if NINFER_HAS_GPU
                        if (cudaMemcpy2DAsync(dst_flat + written, row_b, base + row * pitch, pitch,
                                              row_b, full_rows, cudaMemcpyDeviceToHost,
                                              stream) != cudaSuccess) {
                            return false;
                        }
#else
                        return false;
#endif
                    } else {
                        for (std::size_t r = 0; r < full_rows; ++r) {
                            std::memcpy(dst_flat + written + r * row_b, base + (row + r) * pitch,
                                        row_b);
                        }
                    }
                    const std::size_t done = full_rows * row_b;
                    written += done;
                    p += done;
                    rem -= done;
                } else {
                    const std::size_t seg = std::min(rem, row_b - col);
                    if (is_dev) {
#if NINFER_HAS_GPU
                        if (cudaMemcpyAsync(dst_flat + written, base + row * pitch + col, seg,
                                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                            return false;
                        }
#else
                        return false;
#endif
                    } else {
                        std::memcpy(dst_flat + written, base + row * pitch + col, seg);
                    }
                    written += seg;
                    p += seg;
                    rem -= seg;
                }
            }
        }
        ++idx;
    }
    return true;
}

// Unpack [slice_begin, slice_begin + slice_len) from contiguous src_flat into dst_arena.
// For GPU arenas, enqueues async H2D copies onto `stream` without synchronizing (caller records event).
bool unpack_tcp_ops_slice(const MemorySpan& dst_arena, std::span<const TransferOp> ops,
                          const std::vector<std::uint64_t>& prefix, std::uint64_t slice_begin,
                          std::size_t slice_len, const std::byte* src_flat
#if NINFER_HAS_GPU
                          ,
                          cudaStream_t stream
#endif
) {
    const bool is_dev    = is_device_memory(dst_arena.kind);
    std::size_t consumed = 0;
    auto it              = std::upper_bound(prefix.begin(), prefix.end(), slice_begin);
    std::size_t idx =
        (it == prefix.begin()) ? 0U : static_cast<std::size_t>((it - prefix.begin()) - 1);

    while (consumed < slice_len && idx < ops.size()) {
        const auto& op          = ops[idx];
        const std::uint64_t op0 = prefix[idx];
        const std::uint64_t op1 = prefix[idx + 1U];
        const std::uint64_t cur = slice_begin + consumed;
        if (cur >= op1) {
            ++idx;
            continue;
        }
        const std::uint64_t in_op_off = cur - op0;
        const std::size_t take =
            static_cast<std::size_t>(std::min<std::uint64_t>(slice_len - consumed, op1 - cur));
        const std::size_t row_b = op.bytes;
        const std::size_t pitch = (op.dst_pitch == 0U) ? row_b : op.dst_pitch;
        std::byte* base         = dst_arena.data + op.dst_offset;

        if (op.height == 1U || pitch == row_b) {
            if (is_dev) {
#if NINFER_HAS_GPU
                if (cudaMemcpyAsync(base + in_op_off, src_flat + consumed, take,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return false;
                }
#else
                return false;
#endif
            } else {
                std::memcpy(base + in_op_off, src_flat + consumed, take);
            }
            consumed += take;
        } else {
            std::size_t rem = take;
            std::uint64_t p = in_op_off;
            while (rem > 0U) {
                const std::size_t row = static_cast<std::size_t>(p / row_b);
                const std::size_t col = static_cast<std::size_t>(p % row_b);
                if (col == 0U && rem >= row_b) {
                    const std::size_t full_rows = rem / row_b;
                    if (is_dev) {
#if NINFER_HAS_GPU
                        if (cudaMemcpy2DAsync(base + row * pitch, pitch, src_flat + consumed, row_b,
                                              row_b, full_rows, cudaMemcpyHostToDevice,
                                              stream) != cudaSuccess) {
                            return false;
                        }
#else
                        return false;
#endif
                    } else {
                        for (std::size_t r = 0; r < full_rows; ++r) {
                            std::memcpy(base + (row + r) * pitch,
                                        src_flat + consumed + r * row_b, row_b);
                        }
                    }
                    const std::size_t done = full_rows * row_b;
                    consumed += done;
                    p += done;
                    rem -= done;
                } else {
                    const std::size_t seg = std::min(rem, row_b - col);
                    if (is_dev) {
#if NINFER_HAS_GPU
                        if (cudaMemcpyAsync(base + row * pitch + col, src_flat + consumed, seg,
                                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                            return false;
                        }
#else
                        return false;
#endif
                    } else {
                        std::memcpy(base + row * pitch + col, src_flat + consumed, seg);
                    }
                    consumed += seg;
                    p += seg;
                    rem -= seg;
                }
            }
        }
        ++idx;
    }
    return true;
}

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

    model::InboundDrainStatus disconnect_inbound(std::uint64_t instance_id,
                                                 std::uint64_t incarnation_epoch) override {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(cfg_.disconnect_deadline_ms);
        std::unique_lock lock(inbound_mu_);
        const ClientId peer{instance_id, incarnation_epoch};
        // Fence first pulls (including sockets still in the listen backlog) against
        // disconnect. No connection may begin reading this incarnation after the scan.
        disconnected_.insert(peer);
        for (const auto& c : inbound_conns_) {
            if (c->peer != peer) { continue; }
            c->abort.store(true, std::memory_order_release);
            const int fd = c->fd.load(std::memory_order_acquire);
            if (fd >= 0) { ::shutdown(fd, SHUT_RDWR); }
        }
        while (std::any_of(inbound_conns_.begin(), inbound_conns_.end(), [&](const auto& c) {
            return c->peer == peer && !c->exited;
        })) {
            if (std::chrono::steady_clock::now() >= deadline ||
                inbound_cv_.wait_until(lock, deadline) == std::cv_status::timeout) {
                return model::InboundDrainStatus::Pending;
            }
        }
        for (const auto& c : inbound_conns_) {
            if (c->peer == peer && !c->drained) { return model::InboundDrainStatus::Pending; }
        }
        return model::InboundDrainStatus::Drained;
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

    using ClientId = std::pair<std::uint64_t, std::uint64_t>;
    struct InboundConn {
        std::atomic<int> fd{-1};
        std::atomic<bool> abort{false};
        std::optional<ClientId> peer;
        // Published under inbound_mu_ after the last arena access. A failed stream
        // fence keeps this connection visible on every disconnect retry.
        bool exited  = false;
        bool drained = false;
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
                std::lock_guard<std::mutex> lock(inbound_mu_);
                conn->thread = std::thread([this, conn] {
                    bool drained = false;
                    try { drained = server_conn_loop(conn); } catch (...) {}
                    std::lock_guard guard(inbound_mu_);
                    const int fd = conn->fd.exchange(-1, std::memory_order_acq_rel);
                    if (fd >= 0) { ::close(fd); }
                    conn->drained = drained;
                    conn->exited = true;
                    inbound_cv_.notify_all();
                });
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
                if ((*it)->drained) {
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

    bool server_conn_loop(const std::shared_ptr<InboundConn>& conn) {
        const int fd = conn->fd.load(std::memory_order_acquire);
        StagingBuffer stage[2];
        const std::size_t stage_cap = kDefaultChunkBytes;
#if NINFER_HAS_GPU
        struct SourceStream {
            cudaStream_t stream = nullptr;
            cudaEvent_t events[2]{};
            bool reset() noexcept {
                if (!stream) { return true; }
                const auto status = cudaStreamSynchronize(stream);
                for (auto& event : events) {
                    if (event) { (void)cudaEventDestroy(event); }
                    event = nullptr;
                }
                (void)cudaStreamDestroy(stream);
                stream = nullptr;
                return status == cudaSuccess;
            }
            ~SourceStream() { reset(); }
        } source;
        int cur_cuda_dev = -1;
        auto& cstream = source.stream;
        auto& ev = source.events;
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
            const ClientId peer{hdr.client_instance_id, hdr.client_incarnation_epoch};
            if (!conn->peer) {
                std::lock_guard lock(inbound_mu_);
                if (disconnected_.contains(peer)) { break; }
                conn->peer = peer;
            } else if (conn->peer != peer) {
                break;
            }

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

            std::vector<std::uint64_t> prefix(wops.size() + 1U, 0U);
            bool ok = found;
            if (ok) {
                for (std::size_t i = 0; i < wops.size(); ++i) {
                    const auto& op = wops[i];
                    if (!validate_op_bounds(span, op.src_offset,
                                            static_cast<std::size_t>(op.bytes),
                                            static_cast<std::size_t>(op.src_pitch),
                                            static_cast<std::size_t>(op.height))) {
                        ok = false;
                        break;
                    }
                    prefix[i + 1U] = prefix[i] + op.bytes * op.height;
                }
            }
            const std::uint64_t total_bytes = ok ? prefix.back() : 0U;

            RespHeader rh{kTcpRespMagic, ok ? 0U : 1U, total_bytes};
            if (!send_all_bounded(fd, &rh, sizeof(rh), deadline, conn->abort)) { break; }
            if (!ok) { continue; }
            if (total_bytes == 0U) { continue; }

            const bool is_dev = is_device_memory(span.kind);
            bool send_ok      = true;

            if (!is_dev) {
                const bool single_flat =
                    (wops.size() == 1U) &&
                    (wops[0].height == 1U || wops[0].src_pitch == 0U ||
                     wops[0].src_pitch == wops[0].bytes);
                if (single_flat) {
                    send_ok = send_all_bounded(fd, span.data + wops[0].src_offset,
                                               static_cast<std::size_t>(total_bytes), deadline,
                                               conn->abort);
                } else {
                    if (stage[0].ptr == nullptr) { stage[0] = StagingBuffer(stage_cap, false); }
                    std::uint64_t off = 0;
                    while (off < total_bytes && send_ok) {
                        const std::size_t clen = static_cast<std::size_t>(
                            std::min<std::uint64_t>(total_bytes - off, stage[0].bytes));
                        send_ok = pack_tcp_ops_slice(span, wops, prefix, off, clen, stage[0].ptr
#if NINFER_HAS_GPU
                                                     ,
                                                     nullptr
#endif
                                  ) &&
                                  send_all_bounded(fd, stage[0].ptr, clen, deadline, conn->abort);
                        off += clen;
                    }
                }
            } else {
#if NINFER_HAS_GPU
                if (cur_cuda_dev != span.device_id) {
                    if (!source.reset()) { return false; }
                    if (cudaSetDevice(span.device_id) != cudaSuccess ||
                        cudaStreamCreateWithFlags(&cstream, cudaStreamNonBlocking) != cudaSuccess ||
                        cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
                        cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
                        send_ok = false;
                    } else {
                        cur_cuda_dev = span.device_id;
                    }
                }
                if (send_ok) {
                    if (stage[0].ptr == nullptr || !stage[0].pinned) {
                        stage[0] = StagingBuffer(stage_cap, true);
                    }
                    if (stage[1].ptr == nullptr || !stage[1].pinned) {
                        stage[1] = StagingBuffer(stage_cap, true);
                    }
                }
                if (send_ok) {
                    // Double-buffered GPU D2H <-> TCP send pipeline: overlap chunk k+1 D2H with chunk k send!
                    std::uint64_t cur_off  = 0;
                    std::size_t cur_len    = static_cast<std::size_t>(
                        std::min<std::uint64_t>(total_bytes, stage[0].bytes));
                    int cur_slot = 0;
                    if (!pack_tcp_ops_slice(span, wops, prefix, cur_off, cur_len,
                                            stage[cur_slot].ptr, cstream) ||
                        cudaEventRecord(ev[cur_slot], cstream) != cudaSuccess) {
                        send_ok = false;
                    }
                    while (send_ok && cur_len > 0U) {
                        if (cudaEventSynchronize(ev[cur_slot]) != cudaSuccess) {
                            send_ok = false;
                            break;
                        }
                        const std::uint64_t nxt_off = cur_off + cur_len;
                        const std::size_t nxt_len =
                            (nxt_off < total_bytes)
                                ? static_cast<std::size_t>(std::min<std::uint64_t>(
                                      total_bytes - nxt_off, stage[cur_slot ^ 1].bytes))
                                : 0U;
                        const int nxt_slot = cur_slot ^ 1;
                        if (nxt_len > 0U) {
                            if (!pack_tcp_ops_slice(span, wops, prefix, nxt_off, nxt_len,
                                                    stage[nxt_slot].ptr, cstream) ||
                                cudaEventRecord(ev[nxt_slot], cstream) != cudaSuccess) {
                                send_ok = false;
                                break;
                            }
                        }
                        if (!send_all_bounded(fd, stage[cur_slot].ptr, cur_len, deadline,
                                              conn->abort)) {
                            send_ok = false;
                            break;
                        }
                        cur_off  = nxt_off;
                        cur_len  = nxt_len;
                        cur_slot = nxt_slot;
                    }
                }
#else
                send_ok = false;
#endif
            }
            if (!send_ok) { break; }
        }

#if NINFER_HAS_GPU
        return source.reset();
#else
        return true;
#endif
    }

    void client_worker_loop(const std::shared_ptr<ClientPeerState>& st) {
        StagingBuffer stage[2];
#if NINFER_HAS_GPU
        int cur_cuda_dev     = -1;
        cudaStream_t cstream = nullptr;
        cudaEvent_t ev[2]{nullptr, nullptr};
        auto cleanup_cuda    = [&]() {
            if (cstream != nullptr) { (void)cudaStreamSynchronize(cstream); }
            for (auto& e : ev) {
                if (e != nullptr) {
                    (void)cudaEventDestroy(e);
                    e = nullptr;
                }
            }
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
            std::vector<std::uint64_t> prefix(job.ops.size() + 1U, 0U);
            for (std::size_t i = 0; i < job.ops.size(); ++i) {
                const auto& op = job.ops[i];
                wops.push_back(WireOp{op.src_offset, op.bytes, op.src_pitch, op.height});
                prefix[i + 1U] = prefix[i] + op.bytes * op.height;
            }
            const std::uint64_t expected_bytes = prefix.back();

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
                // Only an explicit rejection proves no source reader started. A lost
                // response can leave the server's D2H copy in flight.
                comp.remote_retired = ok && rh.magic == kTcpRespMagic && rh.status != 0U;
                comp.error = !ok ? "tcp_transfer: socket I/O error or timeout"
                                 : "tcp_transfer: remote rejected pull request";
                push_completion(std::move(comp));
                continue;
            }

            const bool is_dev = is_device_memory(job.local_span.kind);
            if (expected_bytes > 0U) {
                if (!is_dev) {
                    const bool single_flat =
                        (job.ops.size() == 1U) &&
                        (job.ops[0].height == 1U || job.ops[0].dst_pitch == 0U ||
                         job.ops[0].dst_pitch == job.ops[0].bytes);
                    if (single_flat) {
                        ok = recv_all_bounded(st->sock_fd, job.local_span.data + job.ops[0].dst_offset,
                                              static_cast<std::size_t>(expected_bytes), deadline,
                                              st->stop);
                    } else {
                        if (stage[0].ptr == nullptr) {
                            stage[0] = StagingBuffer(kDefaultChunkBytes, false);
                        }
                        std::uint64_t off = 0;
                        while (off < expected_bytes && ok) {
                            const std::size_t clen = static_cast<std::size_t>(
                                std::min<std::uint64_t>(expected_bytes - off, stage[0].bytes));
                            ok = recv_all_bounded(st->sock_fd, stage[0].ptr, clen, deadline,
                                                  st->stop) &&
                                 unpack_tcp_ops_slice(job.local_span, job.ops, prefix, off, clen,
                                                      stage[0].ptr
#if NINFER_HAS_GPU
                                                      ,
                                                      nullptr
#endif
                                 );
                            off += clen;
                        }
                    }
                } else {
#if NINFER_HAS_GPU
                    if (cur_cuda_dev != job.local_span.device_id) {
                        cleanup_cuda();
                        if (cudaSetDevice(job.local_span.device_id) != cudaSuccess ||
                            cudaStreamCreateWithFlags(&cstream, cudaStreamNonBlocking) != cudaSuccess ||
                            cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) != cudaSuccess ||
                            cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) != cudaSuccess) {
                            ok = false;
                        } else {
                            cur_cuda_dev = job.local_span.device_id;
                        }
                    }
                    if (ok) {
                        if (stage[0].ptr == nullptr || !stage[0].pinned) {
                            stage[0] = StagingBuffer(kDefaultChunkBytes, true);
                        }
                        if (stage[1].ptr == nullptr || !stage[1].pinned) {
                            stage[1] = StagingBuffer(kDefaultChunkBytes, true);
                        }
                    }
                    if (ok) {
                        // Double-buffered TCP recv <-> GPU H2D pipeline: overlap chunk k H2D with chunk k+1 recv!
                        bool slot_busy[2]{false, false};
                        std::uint64_t off  = 0;
                        std::size_t chunks = 0;
                        while (off < expected_bytes && ok) {
                            const int slot = static_cast<int>(chunks & 1U);
                            if (slot_busy[slot]) {
                                if (cudaEventSynchronize(ev[slot]) != cudaSuccess) {
                                    ok = false;
                                    break;
                                }
                                slot_busy[slot] = false;
                            }
                            const std::size_t clen = static_cast<std::size_t>(
                                std::min<std::uint64_t>(expected_bytes - off, stage[slot].bytes));
                            if (!recv_all_bounded(st->sock_fd, stage[slot].ptr, clen, deadline,
                                                  st->stop)) {
                                ok = false;
                                break;
                            }
                            if (!unpack_tcp_ops_slice(job.local_span, job.ops, prefix, off, clen,
                                                      stage[slot].ptr, cstream) ||
                                cudaEventRecord(ev[slot], cstream) != cudaSuccess) {
                                ok = false;
                                break;
                            }
                            slot_busy[slot] = true;
                            off += clen;
                            ++chunks;
                        }
                        if (cstream != nullptr) {
                            if (cudaStreamSynchronize(cstream) != cudaSuccess) { ok = false; }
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
                comp.remote_retired = false;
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
    std::condition_variable inbound_cv_;
    std::set<ClientId> disconnected_;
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
