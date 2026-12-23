#include "comm/internal_plugins.h"
#include "comm/transfer/ipc_exports.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/device.h"
#include "ninfer/core/log.h"
#include "ninfer/model/pd_transfer.h"

#if NINFER_HAS_GPU
#    include <cuda_runtime_api.h>
#endif

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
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
constexpr std::uint32_t kIpcWireVersion = 2U;
constexpr std::size_t kTransferStreams  = 4U;

#if NINFER_HAS_GPU
void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("direct_ipc ") + what + ": " +
                                 cudaGetErrorString(err));
    }
}

int direct_ipc_priority(const RankWindowDescriptor& local,
                        const RankWindowDescriptor& remote) noexcept {
    if (!is_device_memory(local.memory_kind) || !is_device_memory(remote.memory_kind)) {
        return -1;
    }
    if (local.locality.node_id == 0U || local.locality.node_id != remote.locality.node_id) {
        return -1;
    }
    if (local.locality.clique_id != 0U && remote.locality.clique_id != 0U &&
        local.locality.clique_id != remote.locality.clique_id) {
        return -1;
    }
    return 100;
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
        // Clear last error and fall back to explicit 1D row loop on driver pitch limits.
        (void)cudaGetLastError();
    }
    for (std::size_t r = 0; r < height; ++r) {
        check_cuda(cudaMemcpyAsync(dst + r * eff_dp, src + r * eff_sp, row_bytes, kind, stream),
                   "cudaMemcpyAsync(2D-fallback-row)");
    }
}

struct PeerGpuResolution {
    bool same_physical_gpu = false;
    int peer_local_dev     = -1;
    bool bidirectional_p2p = false;
};

PeerGpuResolution resolve_peer_gpu_in_process(int local_dev, const std::string& remote_uuid,
                                              const std::string& remote_pci) {
    const auto& local_fabric = probe_device_fabric(local_dev);
    PeerGpuResolution res{};
    if (!remote_uuid.empty() && remote_uuid == local_fabric.gpu_uuid) {
        res.same_physical_gpu = true;
        res.peer_local_dev    = local_dev;
        res.bidirectional_p2p = true;
        return res;
    }
    if (remote_uuid.empty() && !remote_pci.empty() && remote_pci == local_fabric.pci_bus_id) {
        res.same_physical_gpu = true;
        res.peer_local_dev    = local_dev;
        res.bidirectional_p2p = true;
        return res;
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess) {
        (void)cudaGetLastError();
        return res;
    }
    for (int d = 0; d < dev_count; ++d) {
        const auto& cand = probe_device_fabric(d);
        const bool match = (!remote_uuid.empty() && cand.gpu_uuid == remote_uuid) ||
                           (!remote_pci.empty() && cand.pci_bus_id == remote_pci);
        if (match) {
            res.peer_local_dev = d;
            break;
        }
    }
    if (res.peer_local_dev < 0 && !remote_pci.empty()) {
        int by_pci = -1;
        if (cudaDeviceGetByPCIBusId(&by_pci, remote_pci.c_str()) == cudaSuccess && by_pci >= 0) {
            res.peer_local_dev = by_pci;
        } else {
            (void)cudaGetLastError();
        }
    }
    if (res.peer_local_dev == local_dev) {
        res.same_physical_gpu = true;
        res.bidirectional_p2p = true;
        return res;
    }
    if (res.peer_local_dev >= 0) {
        int fwd = 0;
        int rev = 0;
        if (cudaDeviceCanAccessPeer(&fwd, local_dev, res.peer_local_dev) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&rev, res.peer_local_dev, local_dev) == cudaSuccess &&
            fwd != 0 && rev != 0) {
            res.bidirectional_p2p = true;
        } else {
            (void)cudaGetLastError();
        }
    }
    return res;
}

class DirectIpcTransferBackend final : public TransferBackend {
public:
    DirectIpcTransferBackend() : host_id_(query_local_host_identity()) {}

    ~DirectIpcTransferBackend() override { cleanup_all(); }

    std::string_view name() const noexcept override { return "direct_ipc"; }

    int priority_for(const RankWindowDescriptor& local,
                     const RankWindowDescriptor& remote) const noexcept override {
        return direct_ipc_priority(local, remote);
    }

    void configure(const model::PdTransferConfig& cfg) override {
        capacity_ = cfg.max_inflight_ipc_transfers;
    }

    void prepare_pools(int device, PdStagingPool*) override {
        std::lock_guard lock(mu_);
        ensure_streams_locked(device);
    }

    TransferWindowHandle register_arena(MemorySpan span, Hash128 kv_abi_fingerprint) override {
        validate_memory_span(span);
        if (!is_device_memory(span.kind)) {
            throw ArenaUnsupported("direct_ipc supports Device arenas only");
        }
        const auto& fabric = probe_device_fabric(span.device_id);
        if (fabric.wsl2_wddm) {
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
        const auto& fabric = probe_device_fabric(local_window.span.device_id);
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
        auto push_str = [&](std::string_view s) {
            push_u32(static_cast<std::uint32_t>(s.size()));
            const std::size_t off = out.size();
            out.resize(off + s.size());
            if (!s.empty()) { std::memcpy(out.data() + off, s.data(), s.size()); }
        };
        push_u32(kIpcOfferMagic);
        push_u32(kIpcWireVersion);
        push_str(host_id_.boot_id);
        push_u64(host_id_.ipc_ns_ino);
        push_str(fabric.gpu_uuid);
        push_str(fabric.pci_bus_id);
        return out;
    }

    std::vector<std::byte> accept_peer(const TransferPeerKey& /*local*/,
                                       const TransferPeerKey& remote,
                                       TransferWindowHandle local_window,
                                       std::span<const std::byte> client_offer,
                                       TransferQoS /*qos*/) override {
        std::size_t pos = 0;
        auto need       = [&](std::size_t n) {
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
        auto read_str = [&]() {
            const auto len = read_u32();
            need(len);
            std::string s(reinterpret_cast<const char*>(client_offer.data() + pos), len);
            pos += len;
            return s;
        };
        if (read_u32() != kIpcOfferMagic || read_u32() != kIpcWireVersion) {
            throw std::invalid_argument("direct_ipc::accept_peer: invalid offer magic/version");
        }
        const std::string rem_boot = read_str();
        const std::uint64_t rem_ns = read_u64();
        const std::string rem_uuid = read_str();
        const std::string rem_pci  = read_str();

        if (host_id_.boot_id.empty() || rem_boot != host_id_.boot_id ||
            rem_ns != host_id_.ipc_ns_ino) {
            throw std::runtime_error("direct_ipc: remote peer is not in same host/IPC namespace");
        }

        // Verify physical GPU visibility and bidirectional P2P upfront so PdTransferHub can fall
        // back to RDMA/TCP inside this same handshake round-trip.
        const auto peer_res =
            resolve_peer_gpu_in_process(local_window.span.device_id, rem_uuid, rem_pci);
        if (!peer_res.same_physical_gpu) {
            if (peer_res.peer_local_dev < 0) {
                throw std::runtime_error(
                    "direct_ipc: remote GPU " + rem_uuid + " (" + rem_pci +
                    ") is not visible in this process (avoid mutually exclusive "
                    "CUDA_VISIBLE_DEVICES or fall back to RDMA)");
            }
            if (!peer_res.bidirectional_p2p) {
                throw std::runtime_error(
                    "direct_ipc: no bidirectional P2P access between local dev " +
                    std::to_string(local_window.span.device_id) + " and remote GPU " + rem_uuid +
                    " (" + rem_pci + ")");
            }
        }
        std::lock_guard lock(mu_);
        auto endpoint = endpoint_locked(local_window);
        exports_.record(remote);
        return endpoint;
    }

    model::InboundDrainStatus disconnect_inbound(std::uint64_t instance_id,
                                                 std::uint64_t incarnation_epoch) override {
        std::lock_guard lock(mu_);
        return exports_.disconnect_inbound(instance_id, incarnation_epoch);
    }

    std::vector<std::byte> export_endpoint(TransferWindowHandle handle) const override {
        std::lock_guard lock(mu_);
        auto endpoint = endpoint_locked(handle);
        exports_.record_unattributed();
        return endpoint;
    }

    std::vector<std::byte> endpoint_locked(TransferWindowHandle handle) const {
        auto it = windows_.find(handle.window_id);
        if (it == windows_.end()) {
            throw std::invalid_argument("direct_ipc::export_endpoint: unknown window");
        }
        const auto& w      = it->second;
        const auto& fabric = probe_device_fabric(w.span.device_id);
        std::vector<std::byte> out;
        auto push_pod = [&](const auto& v) {
            const std::size_t off = out.size();
            out.resize(off + sizeof(v));
            std::memcpy(out.data() + off, &v, sizeof(v));
        };
        auto push_str = [&](std::string_view s) {
            const auto len = static_cast<std::uint32_t>(s.size());
            push_pod(len);
            const std::size_t off = out.size();
            out.resize(off + s.size());
            if (!s.empty()) { std::memcpy(out.data() + off, s.data(), s.size()); }
        };
        push_pod(kIpcMagic);
        push_pod(kIpcWireVersion);
        const std::uint64_t pid = static_cast<std::uint64_t>(::getpid());
        push_pod(pid);
        push_str(fabric.gpu_uuid);
        push_str(fabric.pci_bus_id);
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
                      std::span<const std::byte> remote_endpoint, TransferQoS /*qos*/) override {
        std::size_t pos = 0;
        auto read_pod   = [&](auto& v) {
            if (sizeof(v) > remote_endpoint.size() - pos) {
                throw std::invalid_argument("direct_ipc::connect_peer: endpoint truncated");
            }
            std::memcpy(&v, remote_endpoint.data() + pos, sizeof(v));
            pos += sizeof(v);
        };
        auto read_str = [&]() {
            std::uint32_t len = 0;
            read_pod(len);
            if (len > remote_endpoint.size() - pos) {
                throw std::invalid_argument("direct_ipc::connect_peer: string truncated");
            }
            std::string s(reinterpret_cast<const char*>(remote_endpoint.data() + pos), len);
            pos += len;
            return s;
        };
        std::uint32_t magic = 0, ver = 0;
        std::uint64_t remote_pid = 0, remote_bytes = 0, raw_ptr = 0, abi_lo = 0, abi_hi = 0;
        cudaIpcMemHandle_t handle{};
        read_pod(magic);
        read_pod(ver);
        if (magic != kIpcMagic || ver != kIpcWireVersion) {
            throw std::invalid_argument("direct_ipc::connect_peer: invalid endpoint magic/version");
        }
        read_pod(remote_pid);
        const std::string remote_uuid = read_str();
        const std::string remote_pci  = read_str();
        read_pod(remote_bytes);
        read_pod(raw_ptr);
        read_pod(abi_lo);
        read_pod(abi_hi);
        read_pod(handle);

        std::lock_guard<std::mutex> lock(mu_);
        auto old_it = peers_.find(remote);
        if (old_it != peers_.end()) {
            if (busy(remote)) throw std::runtime_error("direct_ipc: previous mapping still in use");
            close_remote_mapping_locked(old_it->second);
            peers_.erase(old_it);
        }

        const int local_dev   = (stream_device_ >= 0) ? stream_device_ : 0;
        const bool same_proc  = (remote_pid == static_cast<std::uint64_t>(::getpid()));
        const auto peer_res   = resolve_peer_gpu_in_process(local_dev, remote_uuid, remote_pci);
        check_cuda(cudaSetDevice(local_dev), "cudaSetDevice(connect)");
        if (!peer_res.same_physical_gpu) {
            if (peer_res.peer_local_dev < 0) {
                throw std::runtime_error("direct_ipc::connect_peer: remote GPU " + remote_uuid +
                                         " (" + remote_pci + ") is not visible in this process");
            }
            if (!peer_res.bidirectional_p2p) {
                throw std::runtime_error(
                    "direct_ipc::connect_peer: no bidirectional P2P access between local dev " +
                    std::to_string(local_dev) + " and remote GPU " + remote_uuid);
            }
            // Cross-process IPC uses cudaIpcOpenMemHandle(..., cudaIpcMemLazyEnablePeerAccess).
            // Calling cudaDeviceEnablePeerAccess(peer_dev, 0) in a separate consumer process
            // creates a spurious primary CUDA context on the producer GPU (which in intra-node PD
            // is already filled near VRAM capacity by the prefill instance).
            if (same_proc) {
                const cudaError_t pe = cudaDeviceEnablePeerAccess(peer_res.peer_local_dev, 0);
                if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                    (void)cudaGetLastError();
                    throw std::runtime_error(
                        std::string("direct_ipc cudaDeviceEnablePeerAccess: ") +
                        cudaGetErrorString(pe));
                }
            }
        }

        RemotePeer rp{};
        rp.remote_device = peer_res.peer_local_dev;
        rp.bytes         = static_cast<std::size_t>(remote_bytes);
        rp.kv_abi        = Hash128{abi_lo, abi_hi};
        if (same_proc) {
            // Same-process fallback (cudaIpcOpenMemHandle disallows same-process open).
            rp.base_ptr   = reinterpret_cast<std::byte*>(raw_ptr);
            rp.opened_ipc = false;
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
                         std::chrono::steady_clock::time_point deadline) override {
        std::unique_lock lock(mu_);
        auto it = peers_.find(remote);
        if (it == peers_.end()) return;
        it->second.closing = true;
        while (busy(remote)) {
            for (auto job = inflight_.begin(); job != inflight_.end();) {
                if (job->remote != remote) {
                    ++job;
                    continue;
                }
                auto err = cudaEventQuery(job->event);
                if (err == cudaErrorNotReady) {
                    ++job;
                    continue;
                }
                complete(*job, err, completed_);
                job = inflight_.erase(job);
            }
            if (!busy(remote)) break;
            if (std::chrono::steady_clock::now() >= deadline) return;
            lock.unlock();
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            lock.lock();
            it = peers_.find(remote);
            if (it == peers_.end() || !it->second.closing) return;
        }
        close_remote_mapping_locked(it->second);
        peers_.erase(it);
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
        if (pit == peers_.end() || pit->second.closing) {
            throw std::runtime_error("direct_ipc::submit_batch: peer not connected");
        }
        const auto& local_w = wit->second;
        const auto& rem_p   = pit->second;
        if (local_w.kv_abi != rem_p.kv_abi) {
            throw std::runtime_error("direct_ipc::submit_batch: logical ABI mismatch");
        }

        check_cuda(cudaSetDevice(local_w.span.device_id), "cudaSetDevice(submit)");

        cudaStream_t stream = (stream_handle != nullptr)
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
        for (auto& c : completed_) out.push_back(std::move(c));
        completed_.clear();
        if (inflight_.empty()) { return; }
        if (stream_device_ >= 0) { (void)cudaSetDevice(stream_device_); }
        for (auto it = inflight_.begin(); it != inflight_.end();) {
            const cudaError_t err = cudaEventQuery(it->event);
            if (err == cudaErrorNotReady) {
                ++it;
                continue;
            }
            complete(*it, err, out);
            it = inflight_.erase(it);
        }
        for (auto it = peers_.begin(); it != peers_.end();) {
            if (it->second.closing && !busy(it->first)) {
                close_remote_mapping_locked(it->second);
                it = peers_.erase(it);
            } else
                ++it;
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
        bool opened_ipc = false;
        bool closing    = false;
    };

    struct InflightJob {
        TransferTicket ticket{};
        TransferPeerKey remote{};
        cudaEvent_t event = nullptr;
        std::size_t bytes = 0;
        std::chrono::steady_clock::time_point start{};
    };

    bool busy(const TransferPeerKey& remote) const {
        return std::any_of(inflight_.begin(), inflight_.end(),
                           [&](auto& job) { return job.remote == remote; });
    }

    void complete(const InflightJob& job, cudaError_t err, std::vector<CompletedTransfer>& out) {
        CompletedTransfer comp{};
        comp.ticket  = job.ticket;
        comp.backend = "direct_ipc";
        comp.bytes   = job.bytes;
        comp.duration_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - job.start)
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
        free_events_.push_back(job.event);
    }

    void ensure_streams_locked(int dev) {
        if (stream_device_ == dev && streams_[0] != nullptr) { return; }
        if (streams_[0] != nullptr) { return; }
        stream_device_ = dev;
        check_cuda(cudaSetDevice(dev), "cudaSetDevice");
        inflight_.reserve(capacity_);
        free_events_.reserve(capacity_);
        completed_.reserve(capacity_);
        for (std::size_t i = 0; i < capacity_; ++i) {
            cudaEvent_t ev{};
            check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming),
                       "cudaEventCreateWithFlags");
            free_events_.push_back(ev);
        }
        for (auto& s : streams_) {
            check_cuda(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking),
                       "cudaStreamCreateWithFlags");
        }
    }

    cudaEvent_t acquire_event_locked() {
        if (free_events_.empty()) {
            auto& oldest = inflight_.front();
            complete(oldest, cudaEventSynchronize(oldest.event), completed_);
            inflight_.erase(inflight_.begin());
        }
        auto ev = free_events_.back();
        free_events_.pop_back();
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

    LocalHostIdentity host_id_;
    mutable std::mutex mu_;
    mutable IpcExports exports_;
    int stream_device_ = -1;
    std::array<cudaStream_t, kTransferStreams> streams_{};
    std::size_t stream_rr_ = 0;
    std::vector<cudaEvent_t> free_events_;
    std::size_t capacity_ = 256;
    std::vector<CompletedTransfer> completed_;
    std::vector<InflightJob> inflight_;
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
        return direct_ipc_priority(local, remote);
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
