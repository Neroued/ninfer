#include "comm/internal_plugins.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/log.h"

#if NINFER_HAS_GPU
#include <cuda_runtime_api.h>
#endif

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninfer::comm {
namespace {

constexpr std::uint32_t kIpcMagic       = 0x44495043U; // "DIPC"
constexpr std::uint32_t kIpcOfferMagic  = 0x4449504FU; // "DIPO"
constexpr std::uint32_t kIpcWireVersion = 1U;
constexpr std::size_t kTransferStreams  = 4U;

struct HostIpcId {
    std::string boot_id;
    std::uint64_t ipc_ns_ino = 0;
};

HostIpcId query_host_ipc_id() {
    HostIpcId id{};
    {
        std::ifstream f("/proc/sys/kernel/random/boot_id");
        std::getline(f, id.boot_id);
        while (!id.boot_id.empty() &&
               (id.boot_id.back() == '\n' || id.boot_id.back() == '\r' ||
                id.boot_id.back() == ' ')) {
            id.boot_id.pop_back();
        }
    }
    struct stat st {};
    if (::stat("/proc/self/ns/ipc", &st) == 0) { id.ipc_ns_ino = static_cast<std::uint64_t>(st.st_ino); }
    return id;
}

#if NINFER_HAS_GPU
void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("direct_ipc ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

bool validate_op_bounds(std::size_t arena_bytes, std::uint64_t offset, std::size_t row_bytes,
                        std::size_t pitch, std::size_t height) noexcept {
    if (row_bytes == 0U || height == 0U) { return true; }
    if (offset > arena_bytes) { return false; }
    if (height == 1U) { return row_bytes <= arena_bytes - offset; }
    const std::size_t eff_pitch = (pitch == 0U) ? row_bytes : pitch;
    if (eff_pitch < row_bytes) { return false; }
    const std::size_t span_bytes = (height - 1U) * eff_pitch + row_bytes;
    return span_bytes <= arena_bytes - offset;
}

// 2D-safe copy helper: pre-checks pitch constraints and falls back to 1D row loop if needed.
void submit_2d_safe(std::byte* dst, std::size_t dst_pitch, const std::byte* src,
                    std::size_t src_pitch, std::size_t row_bytes, std::size_t height,
                    cudaMemcpyKind kind, cudaStream_t stream) {
    if (row_bytes == 0U || height == 0U) { return; }
    if (height == 1U) {
        check_cuda(cudaMemcpyAsync(dst, src, row_bytes, kind, stream), "cudaMemcpyAsync(1D)");
        return;
    }
    const std::size_t eff_dp = (dst_pitch == 0U) ? row_bytes : dst_pitch;
    const std::size_t eff_sp = (src_pitch == 0U) ? row_bytes : src_pitch;
    if (eff_dp == row_bytes && eff_sp == row_bytes) {
        check_cuda(cudaMemcpyAsync(dst, src, row_bytes * height, kind, stream),
                   "cudaMemcpyAsync(packed)");
        return;
    }
    if (eff_dp >= row_bytes && eff_sp >= row_bytes) {
        const cudaError_t err =
            cudaMemcpy2DAsync(dst, eff_dp, src, eff_sp, row_bytes, height, kind, stream);
        if (err == cudaSuccess) { return; }
        // Clear last error and fall back to explicit 1D row loop (CoreX / driver pitch edge cases).
        (void)cudaGetLastError();
    }
    for (std::size_t r = 0; r < height; ++r) {
        check_cuda(cudaMemcpyAsync(dst + r * eff_dp, src + r * eff_sp, row_bytes, kind, stream),
                   "cudaMemcpyAsync(2D-fallback-row)");
    }
}

class DirectIpcTransferBackend final : public TransferBackend {
public:
    DirectIpcTransferBackend() : host_id_(query_host_ipc_id()) {}

    ~DirectIpcTransferBackend() override { cleanup_all(); }

    std::string_view name() const noexcept override { return "direct_ipc"; }

    int priority_for(const RankWindowDescriptor& local,
                     const RankWindowDescriptor& remote) const noexcept override {
        if (is_device_memory(local.memory_kind) && is_device_memory(remote.memory_kind) &&
            local.locality.node_id == remote.locality.node_id) {
            return 100;
        }
        return -1;
    }

    TransferWindowHandle register_arena(MemorySpan span, Hash128 kv_abi_fingerprint) override {
        validate_memory_span(span);
        if (!is_device_memory(span.kind)) {
            throw ArenaUnsupported("direct_ipc supports Device arenas only");
        }
        if (::access("/dev/dxg", F_OK) == 0) {
            throw ArenaUnsupported("direct_ipc is unsupported under WSL2 WDDM (/dev/dxg)");
        }
        check_cuda(cudaSetDevice(span.device_id), "cudaSetDevice");
        cudaIpcMemHandle_t handle{};
        const cudaError_t err = cudaIpcGetMemHandle(&handle, span.data);
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            throw ArenaUnsupported(std::string("cudaIpcGetMemHandle failed: ") +
                                   cudaGetErrorString(err));
        }
        std::lock_guard<std::mutex> lock(mu_);
        ensure_streams_locked(span.device_id);
        const std::uint64_t wid = next_window_id_++;
        windows_.emplace(wid, LocalWindow{wid, span, kv_abi_fingerprint, handle});
        return TransferWindowHandle{wid, span, kv_abi_fingerprint};
    }

    void unregister_arena(TransferWindowHandle handle) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        windows_.erase(handle.window_id);
    }

    std::vector<std::byte> prepare_connect_offer(const TransferPeerKey& /*local*/,
                                                 const TransferPeerKey& /*remote*/,
                                                 TransferWindowHandle local_window,
                                                 TransferQoS /*qos*/) override {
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
        push_u32(kIpcOfferMagic);
        push_u32(kIpcWireVersion);
        push_u32(static_cast<std::uint32_t>(host_id_.boot_id.size()));
        const std::size_t off = out.size();
        out.resize(off + host_id_.boot_id.size());
        if (!host_id_.boot_id.empty()) {
            std::memcpy(out.data() + off, host_id_.boot_id.data(), host_id_.boot_id.size());
        }
        push_u64(host_id_.ipc_ns_ino);
        push_u32(static_cast<std::uint32_t>(local_window.span.device_id));
        return out;
    }

    std::vector<std::byte> accept_peer(const TransferPeerKey& /*local*/,
                                       const TransferPeerKey& /*remote*/,
                                       TransferWindowHandle local_window,
                                       std::span<const std::byte> client_offer,
                                       TransferQoS /*qos*/) override {
        std::size_t pos = 0;
        auto need = [&](std::size_t n) {
            if (n > client_offer.size() - pos) {
                throw std::invalid_argument("direct_ipc::accept_peer: offer truncated");
            }
        };
        auto read_u32 = [&]() {
            need(4U);
            std::uint32_t v = 0;
            std::memcpy(&v, client_offer.data() + pos, 4U);
            pos += 4U;
            return v;
        };
        auto read_u64 = [&]() {
            need(8U);
            std::uint64_t v = 0;
            std::memcpy(&v, client_offer.data() + pos, 8U);
            pos += 8U;
            return v;
        };
        if (read_u32() != kIpcOfferMagic || read_u32() != kIpcWireVersion) {
            throw std::invalid_argument("direct_ipc::accept_peer: invalid offer magic");
        }
        const auto blen = read_u32();
        need(blen);
        const std::string rem_boot(reinterpret_cast<const char*>(client_offer.data() + pos), blen);
        pos += blen;
        const std::uint64_t rem_ns = read_u64();
        (void)read_u32(); // remote device_id

        if (host_id_.boot_id.empty() || rem_boot != host_id_.boot_id ||
            rem_ns != host_id_.ipc_ns_ino) {
            throw std::runtime_error("direct_ipc: remote peer is not in same host/IPC namespace");
        }
        return export_endpoint(local_window);
    }

    std::vector<std::byte> export_endpoint(TransferWindowHandle handle) const override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = windows_.find(handle.window_id);
        if (it == windows_.end()) {
            throw std::invalid_argument("direct_ipc::export_endpoint: unknown window");
        }
        const auto& w = it->second;
        std::vector<std::byte> out;
        auto push_pod = [&](const auto& v) {
            const std::size_t off = out.size();
            out.resize(off + sizeof(v));
            std::memcpy(out.data() + off, &v, sizeof(v));
        };
        push_pod(kIpcMagic);
        push_pod(kIpcWireVersion);
        const std::uint64_t pid = static_cast<std::uint64_t>(::getpid());
        push_pod(pid);
        const std::int32_t dev = w.span.device_id;
        push_pod(dev);
        const std::uint64_t bytes = static_cast<std::uint64_t>(w.span.bytes);
        push_pod(bytes);
        const std::uint64_t raw_ptr = reinterpret_cast<std::uint64_t>(w.span.data);
        push_pod(raw_ptr);
        push_pod(w.kv_abi.lo);
        push_pod(w.kv_abi.hi);
        push_pod(w.ipc_handle);
        return out;
    }

    void connect_peer(const TransferPeerKey& /*local*/, const TransferPeerKey& remote,
                      std::span<const std::byte> remote_endpoint,
                      TransferQoS /*qos*/) override {
        std::size_t pos = 0;
        auto read_pod = [&](auto& v) {
            if (sizeof(v) > remote_endpoint.size() - pos) {
                throw std::invalid_argument("direct_ipc::connect_peer: endpoint truncated");
            }
            std::memcpy(&v, remote_endpoint.data() + pos, sizeof(v));
            pos += sizeof(v);
        };
        std::uint32_t magic = 0, ver = 0;
        std::uint64_t remote_pid = 0, remote_bytes = 0, raw_ptr = 0, abi_lo = 0, abi_hi = 0;
        std::int32_t remote_dev = 0;
        cudaIpcMemHandle_t handle{};
        read_pod(magic);
        read_pod(ver);
        if (magic != kIpcMagic || ver != kIpcWireVersion) {
            throw std::invalid_argument("direct_ipc::connect_peer: invalid endpoint magic");
        }
        read_pod(remote_pid);
        read_pod(remote_dev);
        read_pod(remote_bytes);
        read_pod(raw_ptr);
        read_pod(abi_lo);
        read_pod(abi_hi);
        read_pod(handle);

        std::lock_guard<std::mutex> lock(mu_);
        // Close existing mapping for this peer if reconnecting.
        auto old_it = peers_.find(remote);
        if (old_it != peers_.end()) {
            close_remote_mapping_locked(old_it->second);
            peers_.erase(old_it);
        }

        const int local_dev = (stream_device_ >= 0) ? stream_device_ : remote_dev;
        check_cuda(cudaSetDevice(local_dev), "cudaSetDevice(connect)");
        if (local_dev != remote_dev) {
            int can_p2p = 0;
            if (cudaDeviceCanAccessPeer(&can_p2p, local_dev, remote_dev) == cudaSuccess &&
                can_p2p != 0) {
                const cudaError_t pe = cudaDeviceEnablePeerAccess(remote_dev, 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                }
            }
        }

        RemotePeer rp{};
        rp.remote_device = remote_dev;
        rp.bytes         = static_cast<std::size_t>(remote_bytes);
        rp.kv_abi        = Hash128{abi_lo, abi_hi};
        if (remote_pid == static_cast<std::uint64_t>(::getpid())) {
            // Same-process fallback (cudaIpcOpenMemHandle disallows same-process open).
            rp.base_ptr     = reinterpret_cast<std::byte*>(raw_ptr);
            rp.opened_ipc   = false;
        } else {
            void* mapped = nullptr;
            check_cuda(cudaIpcOpenMemHandle(&mapped, handle, cudaIpcMemLazyEnablePeerAccess),
                       "cudaIpcOpenMemHandle");
            rp.base_ptr   = static_cast<std::byte*>(mapped);
            rp.opened_ipc = true;
        }
        peers_.emplace(remote, rp);
    }

    void disconnect_peer(const TransferPeerKey& remote,
                         std::chrono::steady_clock::time_point /*deadline*/) override {
        std::lock_guard<std::mutex> lock(mu_);
        // Wait for any in-flight IPC events targeting this peer before closing its handle.
        for (auto it = inflight_.begin(); it != inflight_.end();) {
            if (it->remote == remote) {
                (void)cudaEventSynchronize(it->event);
                free_events_.push_back(it->event);
                it = inflight_.erase(it);
            } else {
                ++it;
            }
        }
        auto pit = peers_.find(remote);
        if (pit != peers_.end()) {
            close_remote_mapping_locked(pit->second);
            peers_.erase(pit);
        }
    }

    TransferTicket submit_batch(const TransferPeerKey& remote, TransferWindowHandle local_window,
                                TransferDirection dir, std::span<const TransferOp> ops,
                                TransferQoS /*qos*/, void* stream_handle) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto wit = windows_.find(local_window.window_id);
        if (wit == windows_.end()) {
            throw std::invalid_argument("direct_ipc::submit_batch: unknown local window");
        }
        auto pit = peers_.find(remote);
        if (pit == peers_.end()) {
            throw std::runtime_error("direct_ipc::submit_batch: peer not connected");
        }
        const auto& local_w = wit->second;
        const auto& rem_p   = pit->second;
        if (local_w.kv_abi != rem_p.kv_abi) {
            throw std::runtime_error("direct_ipc::submit_batch: logical ABI mismatch");
        }

        check_cuda(cudaSetDevice(local_w.span.device_id), "cudaSetDevice(submit)");
        ensure_streams_locked(local_w.span.device_id);
        cudaStream_t stream =
            (stream_handle != nullptr)
                ? static_cast<cudaStream_t>(stream_handle)
                : streams_[(stream_rr_++) % kTransferStreams];

        const auto t0           = std::chrono::steady_clock::now();
        std::size_t total_bytes = 0;
        for (const auto& op : ops) {
            if (op.bytes == 0U || op.height == 0U) { continue; }
            if (dir == TransferDirection::ReadFromRemote) {
                if (!validate_op_bounds(rem_p.bytes, op.src_offset, op.bytes, op.src_pitch,
                                        op.height) ||
                    !validate_op_bounds(local_w.span.bytes, op.dst_offset, op.bytes, op.dst_pitch,
                                        op.height)) {
                    throw std::out_of_range("direct_ipc::submit_batch: op out of arena bounds");
                }
                submit_2d_safe(local_w.span.data + op.dst_offset, op.dst_pitch,
                               rem_p.base_ptr + op.src_offset, op.src_pitch, op.bytes, op.height,
                               cudaMemcpyDeviceToDevice, stream);
            } else {
                if (!validate_op_bounds(local_w.span.bytes, op.src_offset, op.bytes, op.src_pitch,
                                        op.height) ||
                    !validate_op_bounds(rem_p.bytes, op.dst_offset, op.bytes, op.dst_pitch,
                                        op.height)) {
                    throw std::out_of_range("direct_ipc::submit_batch: op out of arena bounds");
                }
                submit_2d_safe(rem_p.base_ptr + op.dst_offset, op.dst_pitch,
                               local_w.span.data + op.src_offset, op.src_pitch, op.bytes, op.height,
                               cudaMemcpyDeviceToDevice, stream);
            }
            total_bytes += op.bytes * op.height;
        }

        cudaEvent_t ev = acquire_event_locked();
        check_cuda(cudaEventRecord(ev, stream), "cudaEventRecord");
        const TransferTicket ticket{next_ticket_id_++};
        inflight_.push_back(InflightJob{ticket, remote, ev, total_bytes, t0});
        return ticket;
    }

    int poll_fd() const noexcept override { return -1; }

    void poll_completions(std::vector<CompletedTransfer>& out) override {
        std::lock_guard<std::mutex> lock(mu_);
        if (inflight_.empty()) { return; }
        if (stream_device_ >= 0) { (void)cudaSetDevice(stream_device_); }
        for (auto it = inflight_.begin(); it != inflight_.end();) {
            const cudaError_t err = cudaEventQuery(it->event);
            if (err == cudaErrorNotReady) {
                ++it;
                continue;
            }
            CompletedTransfer comp{};
            comp.ticket  = it->ticket;
            comp.backend = "direct_ipc";
            comp.bytes   = it->bytes;
            comp.duration_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          it->start)
                    .count();
            if (err == cudaSuccess) {
                comp.ok             = true;
                comp.remote_retired = true;
            } else {
                (void)cudaGetLastError();
                comp.ok             = false;
                comp.remote_retired = false;
                comp.error          = cudaGetErrorString(err);
            }
            out.push_back(std::move(comp));
            free_events_.push_back(it->event);
            it = inflight_.erase(it);
        }
    }

    void abort_ticket(TransferTicket /*ticket*/) noexcept override {}

private:
    struct LocalWindow {
        std::uint64_t id = 0;
        MemorySpan span{};
        Hash128 kv_abi{};
        cudaIpcMemHandle_t ipc_handle{};
    };

    struct RemotePeer {
        std::int32_t remote_device = -1;
        std::byte* base_ptr        = nullptr;
        std::size_t bytes          = 0;
        Hash128 kv_abi{};
        bool opened_ipc            = false;
    };

    struct InflightJob {
        TransferTicket ticket{};
        TransferPeerKey remote{};
        cudaEvent_t event = nullptr;
        std::size_t bytes = 0;
        std::chrono::steady_clock::time_point start{};
    };

    void ensure_streams_locked(int dev) {
        if (stream_device_ == dev && streams_[0] != nullptr) { return; }
        if (streams_[0] != nullptr) { return; }
        stream_device_ = dev;
        for (auto& s : streams_) {
            check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking),
                       "cudaStreamCreateWithFlags");
        }
    }

    cudaEvent_t acquire_event_locked() {
        if (!free_events_.empty()) {
            cudaEvent_t ev = free_events_.back();
            free_events_.pop_back();
            return ev;
        }
        cudaEvent_t ev = nullptr;
        check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags");
        return ev;
    }

    void close_remote_mapping_locked(RemotePeer& rp) noexcept {
        if (rp.opened_ipc && rp.base_ptr != nullptr) {
            if (stream_device_ >= 0) { (void)cudaSetDevice(stream_device_); }
            (void)cudaIpcCloseMemHandle(rp.base_ptr);
        }
        rp.base_ptr   = nullptr;
        rp.opened_ipc = false;
    }

    void cleanup_all() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        if (stream_device_ >= 0) { (void)cudaSetDevice(stream_device_); }
        for (auto& j : inflight_) {
            (void)cudaEventSynchronize(j.event);
            (void)cudaEventDestroy(j.event);
        }
        inflight_.clear();
        for (auto ev : free_events_) { (void)cudaEventDestroy(ev); }
        free_events_.clear();
        for (auto& [_, rp] : peers_) { close_remote_mapping_locked(rp); }
        peers_.clear();
        for (auto& s : streams_) {
            if (s != nullptr) {
                (void)cudaStreamDestroy(s);
                s = nullptr;
            }
        }
    }

    HostIpcId host_id_;
    mutable std::mutex mu_;
    int stream_device_ = -1;
    std::array<cudaStream_t, kTransferStreams> streams_{};
    std::size_t stream_rr_ = 0;
    std::vector<cudaEvent_t> free_events_;
    std::deque<InflightJob> inflight_;
    std::uint64_t next_window_id_ = 1;
    std::uint64_t next_ticket_id_ = 1;
    std::map<std::uint64_t, LocalWindow> windows_;
    std::map<TransferPeerKey, RemotePeer> peers_;
};

class DirectIpcTransferPlugin final : public TransferBackendPlugin {
public:
    std::string_view name() const noexcept override { return "direct_ipc"; }
    int priority_for(const RankWindowDescriptor& local,
                     const RankWindowDescriptor& remote) const noexcept override {
        if (is_device_memory(local.memory_kind) && is_device_memory(remote.memory_kind) &&
            local.locality.node_id == remote.locality.node_id) {
            return 100;
        }
        return -1;
    }
    std::unique_ptr<TransferBackend> create() const override {
        return std::make_unique<DirectIpcTransferBackend>();
    }
};
#endif

} // namespace

#if NINFER_HAS_GPU
std::shared_ptr<TransferBackendPlugin> detail::make_direct_ipc_transfer_plugin() {
    return std::make_shared<DirectIpcTransferPlugin>();
}
#endif

} // namespace ninfer::comm
