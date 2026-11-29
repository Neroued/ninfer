#include "runtime/context/transfer_plane.h"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <deque>
#include <map>
#include <set>
#include <stdexcept>
#include <system_error>

namespace ninfer::runtime::context_plane {
namespace {

constexpr std::uint32_t kTcpFrameMagic = 0x4E4B5654U; // "NKVT"

[[noreturn]] void throw_sys(const char* op) {
    throw std::system_error(errno, std::generic_category(), op);
}

void set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) throw_sys("fcntl(F_GETFL)");
    if (::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) throw_sys("fcntl(F_SETFL O_NONBLOCK)");
}

void set_nodelay(int fd) {
    int one = 1;
    (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

struct WireTransferHeader {
    std::uint32_t magic                = kTcpFrameMagic;
    std::uint32_t object_id            = 0;
    std::uint64_t transfer_id          = 0;
    std::uint8_t kind                  = 0;
    std::uint8_t dtype                 = 0;
    std::uint16_t flags                = 0;
    std::uint32_t src_rank             = 0;
    std::uint32_t layer_begin          = 0;
    std::uint32_t layer_end            = 0;
    std::uint32_t head_begin           = 0;
    std::uint32_t head_end             = 0;
    std::uint32_t total_heads          = 0;
    std::uint32_t token_begin          = 0;
    std::uint32_t token_end            = 0;
    std::uint32_t page_size_tokens     = 1;
    std::uint32_t bytes_per_layer_head = 0;
    std::uint64_t payload_bytes        = 0;
    std::uint64_t checksum_fnv64       = 0;
    std::uint64_t src_window_id        = 0;
    std::uint64_t src_window_offset    = 0;
    std::uint64_t dst_window_id        = 0;
    std::uint64_t dst_window_offset    = 0;
};

void send_all_blocking_or_poll(int fd, const std::byte* data, std::size_t bytes) {
    std::size_t sent = 0;
    while (sent < bytes) {
        const ssize_t rc = ::send(fd, data + sent, bytes - sent, MSG_NOSIGNAL);
        if (rc > 0) {
            sent += static_cast<std::size_t>(rc);
            continue;
        }
        if (rc < 0 && errno == EINTR) continue;
        if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            pollfd pfd{};
            pfd.fd     = fd;
            pfd.events = POLLOUT;
            (void)::poll(&pfd, 1, 50);
            continue;
        }
        throw_sys("TcpKvTransferTransport::send");
    }
}

} // namespace

std::uint64_t compute_transfer_checksum(std::span<const std::byte> data) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    for (const auto b : data) {
        h ^= static_cast<std::uint64_t>(b);
        h *= 1099511628211ULL;
    }
    return h;
}

std::vector<HeterogeneousRemapSlice>
plan_heterogeneous_state_remap(std::span<const StateTransferObject> src_objects,
                               std::uint32_t dst_tp_size) {
    if (src_objects.empty())
        throw std::invalid_argument("plan_heterogeneous_state_remap: empty source objects");
    if (!dst_tp_size)
        throw std::invalid_argument("plan_heterogeneous_state_remap: dst_tp_size must be positive");

    const auto& ref = src_objects.front().layout;
    if (!ref.total_heads || ref.total_heads % dst_tp_size != 0U)
        throw std::invalid_argument(
            "plan_heterogeneous_state_remap: total_heads must be divisible by dst_tp_size");
    const std::uint32_t dst_heads_per_rank = ref.total_heads / dst_tp_size;

    // Validate uniform layer & stride geometry across all objects in this group and track
    // complete non-overlapping (layer, head) coverage.
    std::uint32_t min_layer = ref.layer_begin;
    std::uint32_t max_layer = ref.layer_end;
    for (const auto& obj : src_objects) {
        const auto& l = obj.layout;
        if (l.total_heads != ref.total_heads || l.bytes_per_layer_head != ref.bytes_per_layer_head ||
            l.dtype != ref.dtype)
            throw std::invalid_argument(
                "plan_heterogeneous_state_remap: mismatched layout metadata across objects");
        if (l.layer_end <= l.layer_begin || l.head_end <= l.head_begin ||
            l.head_end > l.total_heads || !l.bytes_per_layer_head)
            throw std::invalid_argument("plan_heterogeneous_state_remap: invalid layout bounds");
        if (obj.payload_bytes != l.expected_bytes())
            throw std::invalid_argument(
                "plan_heterogeneous_state_remap: object payload_bytes differs from layout");
        min_layer = std::min(min_layer, l.layer_begin);
        max_layer = std::max(max_layer, l.layer_end);
    }

    const std::uint32_t total_layers = max_layer - min_layer;
    std::vector<std::uint8_t> covered(std::size_t(total_layers) * ref.total_heads, 0U);
    std::vector<HeterogeneousRemapSlice> slices;

    for (const auto& obj : src_objects) {
        const auto& l = obj.layout;
        for (std::uint32_t layer = l.layer_begin; layer < l.layer_end; ++layer) {
            const std::uint32_t rel_layer = layer - l.layer_begin;
            const std::uint32_t dst_layer = layer - min_layer;
            // Partition [l.head_begin, l.head_end) across destination TP rank boundaries.
            std::uint32_t h = l.head_begin;
            while (h < l.head_end) {
                const std::uint32_t dst_rank   = h / dst_heads_per_rank;
                const std::uint32_t dst_h_end  = (dst_rank + 1U) * dst_heads_per_rank;
                const std::uint32_t seg_end    = std::min(l.head_end, dst_h_end);
                const std::uint32_t seg_heads  = seg_end - h;
                const std::uint32_t src_h_off  = h - l.head_begin;
                const std::uint32_t dst_h_off  = h - dst_rank * dst_heads_per_rank;

                for (std::uint32_t chk = h; chk < seg_end; ++chk) {
                    auto& mark = covered[std::size_t(dst_layer) * ref.total_heads + chk];
                    if (mark != 0U)
                        throw std::invalid_argument(
                            "plan_heterogeneous_state_remap: overlapping (layer, head) source slice");
                    mark = 1U;
                }

                const std::size_t src_byte_offset =
                    (std::size_t(rel_layer) * l.head_count() + src_h_off) * l.bytes_per_layer_head;
                const std::size_t dst_byte_offset =
                    (std::size_t(dst_layer) * dst_heads_per_rank + dst_h_off) *
                    l.bytes_per_layer_head;
                const std::size_t copy_bytes = std::size_t(seg_heads) * l.bytes_per_layer_head;

                slices.push_back({.src_object_id   = obj.object_id,
                                  .layer           = layer,
                                  .head_begin      = h,
                                  .head_count      = seg_heads,
                                  .dst_rank        = dst_rank,
                                  .src_byte_offset = src_byte_offset,
                                  .dst_byte_offset = dst_byte_offset,
                                  .copy_bytes      = copy_bytes});
                h = seg_end;
            }
        }
    }

    for (std::size_t i = 0; i < covered.size(); ++i) {
        if (covered[i] == 0U)
            throw std::invalid_argument(
                "plan_heterogeneous_state_remap: incomplete (layer, head) coverage");
    }
    return slices;
}

void apply_heterogeneous_state_remap(
    std::span<const HeterogeneousRemapSlice> plan,
    const std::unordered_map<std::uint32_t, std::span<const std::byte>>& src_buffers,
    std::span<std::span<std::byte>> dst_rank_buffers) {
    for (const auto& s : plan) {
        const auto it = src_buffers.find(s.src_object_id);
        if (it == src_buffers.end())
            throw std::invalid_argument("apply_heterogeneous_state_remap: missing source object");
        if (s.dst_rank >= dst_rank_buffers.size())
            throw std::out_of_range("apply_heterogeneous_state_remap: dst_rank out of range");
        const auto src = it->second;
        auto dst       = dst_rank_buffers[s.dst_rank];
        if (s.src_byte_offset + s.copy_bytes > src.size() ||
            s.dst_byte_offset + s.copy_bytes > dst.size())
            throw std::out_of_range("apply_heterogeneous_state_remap: slice exceeds buffer bounds");
        std::memcpy(dst.data() + s.dst_byte_offset, src.data() + s.src_byte_offset, s.copy_bytes);
    }
}

// === TcpKvTransferTransport ===

struct TcpKvTransferTransport::Impl {
    int listen_fd         = -1;
    int conn_fd           = -1;
    std::uint16_t port    = 0;
    bool is_receiver      = false;
    std::set<std::uint64_t> cancelled_ids;

    // Non-blocking partial-read framing accumulator on receiver side.
    WireTransferHeader current_hdr{};
    std::size_t hdr_read = 0;
    std::vector<std::byte> current_payload;
    std::size_t payload_read = 0;

    void try_accept() {
        if (!is_receiver || conn_fd >= 0 || listen_fd < 0) return;
        const int fd = ::accept4(listen_fd, nullptr, nullptr, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (fd >= 0) {
            set_nodelay(fd);
            conn_fd = fd;
        }
    }

    void cleanup() noexcept {
        if (conn_fd >= 0) {
            ::close(conn_fd);
            conn_fd = -1;
        }
        if (listen_fd >= 0) {
            ::close(listen_fd);
            listen_fd = -1;
        }
    }

    ~Impl() { cleanup(); }
};

TcpKvTransferTransport::TcpKvTransferTransport(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
TcpKvTransferTransport::~TcpKvTransferTransport() = default;

std::unique_ptr<TcpKvTransferTransport>
TcpKvTransferTransport::create_receiver(const std::string& bind_host, std::uint16_t port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
    if (fd < 0) throw_sys("socket(TcpKvTransfer receiver)");
    try {
        int reuse = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1)
            throw std::invalid_argument("TcpKvTransferTransport: invalid bind_host IPv4 address");
        if (::bind(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0)
            throw_sys("bind(TcpKvTransfer receiver)");
        if (::listen(fd, 16) < 0) throw_sys("listen(TcpKvTransfer receiver)");
        socklen_t len = sizeof(addr);
        if (::getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) < 0)
            throw_sys("getsockname(TcpKvTransfer receiver)");

        auto impl         = std::make_unique<Impl>();
        impl->listen_fd   = fd;
        impl->port        = ntohs(addr.sin_port);
        impl->is_receiver = true;
        return std::unique_ptr<TcpKvTransferTransport>(new TcpKvTransferTransport(std::move(impl)));
    } catch (...) {
        ::close(fd);
        throw;
    }
}

std::unique_ptr<TcpKvTransferTransport>
TcpKvTransferTransport::create_sender(const std::string& remote_host, std::uint16_t remote_port) {
    const int fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) throw_sys("socket(TcpKvTransfer sender)");
    try {
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(remote_port);
        if (::inet_pton(AF_INET, remote_host.c_str(), &addr.sin_addr) != 1)
            throw std::invalid_argument("TcpKvTransferTransport: invalid remote_host IPv4 address");
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) < 0)
            throw_sys("connect(TcpKvTransfer sender)");
        set_nodelay(fd);
        set_nonblocking(fd);

        auto impl         = std::make_unique<Impl>();
        impl->conn_fd     = fd;
        impl->port        = remote_port;
        impl->is_receiver = false;
        return std::unique_ptr<TcpKvTransferTransport>(new TcpKvTransferTransport(std::move(impl)));
    } catch (...) {
        ::close(fd);
        throw;
    }
}

std::uint16_t TcpKvTransferTransport::listen_port() const noexcept { return impl_->port; }
bool TcpKvTransferTransport::is_connected() const noexcept {
    impl_->try_accept();
    return impl_->conn_fd >= 0;
}

void TcpKvTransferTransport::push_object(std::uint64_t transfer_id, const StateTransferObject& meta,
                                         std::span<const std::byte> payload,
                                         TransferExecutionHint) {
    if (impl_->conn_fd < 0)
        throw std::logic_error("TcpKvTransferTransport::push_object: sender not connected");
    if (impl_->cancelled_ids.contains(transfer_id)) return;
    if (meta.payload_bytes != payload.size())
        throw std::invalid_argument("TcpKvTransferTransport: payload size differs from metadata");

    WireTransferHeader hdr{};
    hdr.magic                = kTcpFrameMagic;
    hdr.object_id            = meta.object_id;
    hdr.transfer_id          = transfer_id;
    hdr.kind                 = static_cast<std::uint8_t>(meta.kind);
    hdr.dtype                = static_cast<std::uint8_t>(meta.layout.dtype);
    hdr.src_rank             = meta.src_rank;
    hdr.layer_begin          = meta.layout.layer_begin;
    hdr.layer_end            = meta.layout.layer_end;
    hdr.head_begin           = meta.layout.head_begin;
    hdr.head_end             = meta.layout.head_end;
    hdr.total_heads          = meta.layout.total_heads;
    hdr.token_begin          = meta.layout.token_begin;
    hdr.token_end            = meta.layout.token_end;
    hdr.page_size_tokens     = meta.layout.page_size_tokens;
    hdr.bytes_per_layer_head = meta.layout.bytes_per_layer_head;
    hdr.payload_bytes        = payload.size();
    hdr.checksum_fnv64 =
        meta.checksum_fnv64 ? meta.checksum_fnv64 : compute_transfer_checksum(payload);
    hdr.src_window_id     = meta.src_window.window_id;
    hdr.src_window_offset = meta.src_window.offset_bytes;
    hdr.dst_window_id     = meta.dst_window.window_id;
    hdr.dst_window_offset = meta.dst_window.offset_bytes;

    send_all_blocking_or_poll(impl_->conn_fd, reinterpret_cast<const std::byte*>(&hdr), sizeof(hdr));
    if (!payload.empty())
        send_all_blocking_or_poll(impl_->conn_fd, payload.data(), payload.size());
}

std::optional<ReceivedTransferObject> TcpKvTransferTransport::poll_received() {
    impl_->try_accept();
    if (impl_->conn_fd < 0) return std::nullopt;

    for (;;) {
        if (impl_->hdr_read < sizeof(WireTransferHeader)) {
            const ssize_t rc =
                ::recv(impl_->conn_fd,
                       reinterpret_cast<std::byte*>(&impl_->current_hdr) + impl_->hdr_read,
                       sizeof(WireTransferHeader) - impl_->hdr_read, MSG_DONTWAIT);
            if (rc > 0) {
                impl_->hdr_read += static_cast<std::size_t>(rc);
                if (impl_->hdr_read < sizeof(WireTransferHeader)) return std::nullopt;
                if (impl_->current_hdr.magic != kTcpFrameMagic)
                    throw std::runtime_error("TcpKvTransferTransport: corrupt frame magic");
                impl_->current_payload.resize(
                    static_cast<std::size_t>(impl_->current_hdr.payload_bytes));
                impl_->payload_read = 0;
            } else if (rc == 0) {
                ::close(impl_->conn_fd);
                impl_->conn_fd = -1;
                return std::nullopt;
            } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                return std::nullopt;
            } else if (errno == EINTR) {
                continue;
            } else {
                throw_sys("TcpKvTransferTransport::recv(hdr)");
            }
        }

        while (impl_->payload_read < impl_->current_payload.size()) {
            const ssize_t rc =
                ::recv(impl_->conn_fd, impl_->current_payload.data() + impl_->payload_read,
                       impl_->current_payload.size() - impl_->payload_read, MSG_DONTWAIT);
            if (rc > 0) {
                impl_->payload_read += static_cast<std::size_t>(rc);
            } else if (rc == 0) {
                ::close(impl_->conn_fd);
                impl_->conn_fd = -1;
                return std::nullopt;
            } else if (errno == EAGAIN || errno == EWOULDBLOCK) {
                return std::nullopt;
            } else if (errno == EINTR) {
                continue;
            } else {
                throw_sys("TcpKvTransferTransport::recv(payload)");
            }
        }

        const auto hdr = impl_->current_hdr;
        auto payload   = std::move(impl_->current_payload);
        impl_->current_payload.clear();
        impl_->hdr_read     = 0;
        impl_->payload_read = 0;

        if (impl_->cancelled_ids.contains(hdr.transfer_id)) continue;

        ReceivedTransferObject out;
        out.transfer_id                     = hdr.transfer_id;
        out.meta.object_id                  = hdr.object_id;
        out.meta.kind                       = static_cast<ContextObjectKind>(hdr.kind);
        out.meta.src_rank                   = hdr.src_rank;
        out.meta.payload_bytes              = static_cast<std::size_t>(hdr.payload_bytes);
        out.meta.checksum_fnv64             = hdr.checksum_fnv64;
        out.meta.src_window                 = {hdr.src_window_id, hdr.src_window_offset};
        out.meta.dst_window                 = {hdr.dst_window_id, hdr.dst_window_offset};
        out.meta.layout.layer_begin         = hdr.layer_begin;
        out.meta.layout.layer_end           = hdr.layer_end;
        out.meta.layout.head_begin          = hdr.head_begin;
        out.meta.layout.head_end            = hdr.head_end;
        out.meta.layout.total_heads         = hdr.total_heads;
        out.meta.layout.token_begin         = hdr.token_begin;
        out.meta.layout.token_end           = hdr.token_end;
        out.meta.layout.page_size_tokens    = hdr.page_size_tokens;
        out.meta.layout.dtype               = static_cast<DType>(hdr.dtype);
        out.meta.layout.bytes_per_layer_head = hdr.bytes_per_layer_head;
        out.payload                         = std::move(payload);
        return out;
    }
}

int TcpKvTransferTransport::poll_fd() const noexcept {
    return impl_->conn_fd >= 0 ? impl_->conn_fd : impl_->listen_fd;
}

void TcpKvTransferTransport::cancel_transfer(std::uint64_t transfer_id) noexcept {
    impl_->cancelled_ids.insert(transfer_id);
}

void TcpKvTransferTransport::close() noexcept { impl_->cleanup(); }

// === KvTransferPlane ===

KvTransferPlane::KvTransferPlane(std::size_t decode_staging_budget_bytes, Callbacks callbacks)
    : budget_bytes_(decode_staging_budget_bytes), callbacks_(std::move(callbacks)) {
    if (!budget_bytes_)
        throw std::invalid_argument("KvTransferPlane requires positive decode staging budget");
}

bool KvTransferPlane::reserve_decode_slot(SequenceContextTransferRequest request) {
    if (!request.transfer_id || request.objects.empty())
        throw std::invalid_argument("KvTransferPlane::reserve_decode_slot invalid request");
    if (records_.contains(request.transfer_id))
        throw std::invalid_argument("KvTransferPlane duplicate transfer_id");
    const std::size_t need = request.total_payload_bytes();
    if (reserved_bytes_ + need > budget_bytes_) return false;

    reserved_bytes_ += need;
    TransferRecord rec;
    rec.request        = std::move(request);
    rec.state          = TransferState::Reserved;
    rec.reserved_bytes = need;
    records_.emplace(rec.request.transfer_id, std::move(rec));
    return true;
}

void KvTransferPlane::push_all(
    std::uint64_t transfer_id, KvTransferTransport& transport,
    const std::unordered_map<std::uint32_t, std::span<const std::byte>>& object_data,
    TransferExecutionHint hint) {
    auto it = records_.find(transfer_id);
    if (it == records_.end())
        throw std::invalid_argument("KvTransferPlane::push_all unknown transfer_id");
    auto& rec = it->second;
    if (rec.state != TransferState::Reserved)
        throw std::logic_error("KvTransferPlane::push_all requires Reserved state");
    rec.state = TransferState::Transferring;
    for (const auto& obj : rec.request.objects) {
        const auto dit = object_data.find(obj.object_id);
        if (dit == object_data.end())
            throw std::invalid_argument("KvTransferPlane::push_all missing object payload");
        transport.push_object(transfer_id, obj, dit->second, hint);
    }
}

std::vector<std::uint64_t> KvTransferPlane::poll_receive(KvTransferTransport& transport) {
    std::vector<std::uint64_t> newly_ready;
    while (auto chunk = transport.poll_received()) {
        auto it = records_.find(chunk->transfer_id);
        if (it == records_.end()) continue;
        auto& rec = it->second;
        if (rec.state != TransferState::Reserved && rec.state != TransferState::Transferring)
            continue;
        rec.state = TransferState::Transferring;

        // Verify FNV-64 integrity checksum if populated.
        if (chunk->meta.checksum_fnv64 != 0U) {
            const auto actual = compute_transfer_checksum(chunk->payload);
            if (actual != chunk->meta.checksum_fnv64) {
                fail_and_reclaim(rec, TransferState::Failed,
                                 "state transfer checksum mismatch on object " +
                                     std::to_string(chunk->meta.object_id),
                                 &transport);
                continue;
            }
        }
        auto [pos, inserted] =
            rec.received_payloads.emplace(chunk->meta.object_id, std::move(chunk->payload));
        if (inserted) ++rec.received_objects;
        if (rec.received_objects == rec.request.objects.size()) {
            rec.state = TransferState::Ready;
            newly_ready.push_back(rec.request.transfer_id);
        }
    }
    return newly_ready;
}

std::unordered_map<std::uint32_t, std::vector<std::byte>>
KvTransferPlane::commit_decode_handoff(std::uint64_t transfer_id) {
    auto it = records_.find(transfer_id);
    if (it == records_.end())
        throw std::invalid_argument("KvTransferPlane::commit_decode_handoff unknown transfer_id");
    auto& rec = it->second;
    if (rec.state != TransferState::Ready)
        throw std::logic_error("KvTransferPlane::commit_decode_handoff requires Ready state");
    rec.state = TransferState::Committed;
    auto payloads = std::move(rec.received_payloads);
    rec.received_payloads.clear();
    if (callbacks_.on_prefill_reclaim)
        callbacks_.on_prefill_reclaim(rec.request.transfer_id, rec.request.request_id);
    return payloads;
}

void KvTransferPlane::release_decode_staging(std::uint64_t transfer_id) {
    auto it = records_.find(transfer_id);
    if (it == records_.end()) return;
    auto& rec = it->second;
    if (rec.reserved_bytes > 0) {
        reserved_bytes_ -= rec.reserved_bytes;
        rec.reserved_bytes = 0;
        if (callbacks_.on_decode_release)
            callbacks_.on_decode_release(rec.request.transfer_id, rec.request.request_id);
    }
}

void KvTransferPlane::fail_and_reclaim(TransferRecord& rec, TransferState terminal,
                                       std::string reason, KvTransferTransport* transport) {
    if (rec.state == TransferState::Committed || rec.state == TransferState::Cancelled ||
        rec.state == TransferState::Failed)
        return;
    rec.state         = terminal;
    rec.error_message = std::move(reason);
    rec.received_payloads.clear();
    if (transport) transport->cancel_transfer(rec.request.transfer_id);
    if (rec.reserved_bytes > 0) {
        reserved_bytes_ -= rec.reserved_bytes;
        rec.reserved_bytes = 0;
        if (callbacks_.on_decode_release)
            callbacks_.on_decode_release(rec.request.transfer_id, rec.request.request_id);
    }
    if (callbacks_.on_prefill_reclaim)
        callbacks_.on_prefill_reclaim(rec.request.transfer_id, rec.request.request_id);
}

void KvTransferPlane::cancel(std::uint64_t transfer_id, KvTransferTransport* transport,
                             std::string reason) {
    auto it = records_.find(transfer_id);
    if (it == records_.end()) return;
    fail_and_reclaim(it->second, TransferState::Cancelled, std::move(reason), transport);
}

std::vector<std::uint64_t>
KvTransferPlane::on_replica_disconnected(std::uint32_t replica_id, KvTransferTransport* transport) {
    std::vector<std::uint64_t> impacted;
    for (auto& [tid, rec] : records_) {
        if (rec.state == TransferState::Committed || rec.state == TransferState::Cancelled ||
            rec.state == TransferState::Failed)
            continue;
        if (rec.request.src_replica_id == replica_id || rec.request.dst_replica_id == replica_id) {
            fail_and_reclaim(rec, TransferState::Failed,
                             "peer replica " + std::to_string(replica_id) + " disconnected",
                             transport);
            impacted.push_back(tid);
        }
    }
    return impacted;
}

std::optional<TransferState> KvTransferPlane::state_of(std::uint64_t transfer_id) const noexcept {
    const auto it = records_.find(transfer_id);
    return it == records_.end() ? std::nullopt : std::optional<TransferState>{it->second.state};
}

const TransferRecord* KvTransferPlane::find(std::uint64_t transfer_id) const noexcept {
    const auto it = records_.find(transfer_id);
    return it == records_.end() ? nullptr : &it->second;
}

std::size_t KvTransferPlane::active_transfers() const noexcept {
    std::size_t n = 0;
    for (const auto& [id, rec] : records_) {
        if (rec.state == TransferState::Reserved || rec.state == TransferState::Transferring ||
            rec.state == TransferState::Ready)
            ++n;
    }
    return n;
}

} // namespace ninfer::runtime::context_plane
