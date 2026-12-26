#include "comm/internal_plugins.h"
#include "comm/transfer/staging_pool.h"
#include "ninfer/core/device.h"
#include <unordered_map>
#include <set>
#include <unistd.h>
#include "comm/transfer/rdma_credits.h"
#include "comm/transports/roce_verbs/rdma.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/log.h"
#include "ninfer/model/pd_transfer.h"
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <infiniband/verbs.h>
#include <arpa/inet.h>

#include <algorithm>
#include <array>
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

constexpr std::uint32_t kRdmaGdrOfferMagic     = 0x5247444FU; // "RGDO"
constexpr std::uint32_t kRdmaGdrAnswerMagic    = 0x52474441U; // "RGDA"
constexpr std::uint32_t kRdmaStagedOfferMagic  = 0x5253544FU; // "RSTO"
constexpr std::uint32_t kRdmaStagedAnswerMagic = 0x52535441U; // "RSTA"
constexpr std::uint32_t kRdmaWireVersion       = 3U;
constexpr std::size_t kMaxRdmaRails            = 8U;
constexpr std::size_t kCtrlBufBytes            = 65536U;
constexpr std::size_t kChunkHdrBytes           = 64U;
constexpr std::uint32_t kChunkMagic            = 0x5243484BU; // "RCHK"
constexpr std::uint32_t kPullReqMagic          = 0x5250554CU; // "RPUL"
constexpr std::uint32_t kCreditMagic           = 0x52435244U; // "RCRD"

using RegDmabufMrFn = ibv_mr* (*)(ibv_pd*, std::uint64_t, std::size_t, std::uint64_t, int, int);
// Dynamic CUDA Driver API ABI for DMA-BUF export (avoids compile-time dependency on <cuda.h> /
// CUDA::cuda_driver, keeping compatibility with non-DMA-BUF drivers & peermem stacks).
using CuMemGetHandleForAddressRangeFn       = int (*)(void*, std::uint64_t, std::size_t, int,
                                                std::uint64_t);
using CuDeviceGetAttributeFn                = int (*)(int*, int, int);
constexpr int kCuDeviceAttrDmaBufSupported  = 124;
constexpr int kCuMemRangeHandleTypeDmaBufFd = 0x1;

std::vector<roce::Port> select_rdma_ports(const model::PdTransferConfig& cfg, int device_id) {
    roce::PortDiscoveryOptions opts{};
    opts.device_id                = device_id;
    opts.hcas                     = cfg.rdma_hcas;
    opts.forced_gid_index         = cfg.rdma_gid_index;
    opts.allow_infiniband         = true;
    opts.prefer_closest_pcie_tier = cfg.rdma_hcas.empty();
    auto ports                    = roce::discover_ports(opts);
    if (ports.size() > kMaxRdmaRails) { ports.resize(kMaxRdmaRails); }
    return ports;
}

ibv_context* open_hca_by_name(const std::string& name) {
    int num_dev       = 0;
    ibv_device** list = ibv_get_device_list(&num_dev);
    if (list == nullptr) { return nullptr; }
    ibv_context* ctx = nullptr;
    for (int i = 0; i < num_dev; ++i) {
        if (name == ibv_get_device_name(list[i])) {
            ctx = ibv_open_device(list[i]);
            break;
        }
    }
    ibv_free_device_list(list);
    return ctx;
}

void transition_qp_init(ibv_qp* qp, std::uint8_t port_num, int access_flags) {
    ibv_qp_attr attr{};
    attr.qp_state        = IBV_QPS_INIT;
    attr.port_num        = port_num;
    attr.pkey_index      = 0;
    attr.qp_access_flags = static_cast<unsigned int>(access_flags);
    const int rc         = ibv_modify_qp(
        qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(INIT) failed: " + std::string(std::strerror(rc)));
    }
}

void transition_qp_rtr_rts(ibv_qp* qp, std::uint8_t local_port, std::uint8_t link_layer,
                           std::uint32_t local_gid_idx, std::uint32_t local_psn, std::uint8_t mtu,
                           std::uint16_t remote_lid, const std::array<std::byte, 16>& remote_gid,
                           std::uint32_t remote_qpn, std::uint32_t remote_psn,
                           std::uint8_t traffic_class, std::uint8_t sl,
                           std::uint8_t max_dest_rd_atomic, std::uint8_t max_rd_atomic) {
    ibv_qp_attr rtr{};
    rtr.qp_state           = IBV_QPS_RTR;
    rtr.path_mtu           = static_cast<ibv_mtu>(mtu);
    rtr.dest_qp_num        = remote_qpn;
    rtr.rq_psn             = remote_psn;
    rtr.max_dest_rd_atomic = max_dest_rd_atomic;
    rtr.min_rnr_timer      = 12;
    rtr.ah_attr.port_num   = local_port;
    rtr.ah_attr.sl         = sl;
    if (link_layer == IBV_LINK_LAYER_INFINIBAND) {
        rtr.ah_attr.is_global = 0;
        rtr.ah_attr.dlid      = remote_lid;
    } else {
        rtr.ah_attr.is_global         = 1;
        rtr.ah_attr.grh.sgid_index    = static_cast<std::uint8_t>(local_gid_idx);
        rtr.ah_attr.grh.hop_limit     = 64;
        rtr.ah_attr.grh.traffic_class = traffic_class;
        std::memcpy(rtr.ah_attr.grh.dgid.raw, remote_gid.data(), 16U);
    }

    int rc = ibv_modify_qp(qp, &rtr,
                           IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                               IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(RTR) failed: " + std::string(std::strerror(rc)));
    }

    ibv_qp_attr rts{};
    rts.qp_state      = IBV_QPS_RTS;
    rts.timeout       = 14;
    rts.retry_cnt     = 7;
    rts.rnr_retry     = 7;
    rts.sq_psn        = local_psn;
    rts.max_rd_atomic = max_rd_atomic;
    rc                = ibv_modify_qp(qp, &rts,
                                      IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                          IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(RTS) failed: " + std::string(std::strerror(rc)));
    }
}

struct BinW {
    std::vector<std::byte> buf;

    template <class T>
    void pod(const T& v) {
        const std::size_t off = buf.size();
        buf.resize(off + sizeof(T));
        std::memcpy(buf.data() + off, &v, sizeof(T));
    }
};

struct BinR {
    std::span<const std::byte> data;
    std::size_t pos = 0;

    template <class T>
    T pod() {
        if (sizeof(T) > data.size() - pos) {
            throw std::invalid_argument("rdma_transfer handshake payload truncated");
        }
        T v{};
        std::memcpy(&v, data.data() + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }
};

struct RailDev {
    roce::Port port{};
    ibv_context* ctx              = nullptr;
    ibv_pd* pd                    = nullptr;
    std::uint8_t mtu              = IBV_MTU_4096;
    std::uint8_t max_init_rd_atom = 16;
    std::uint8_t max_dest_rd_atom = 16;
    std::size_t max_msg_bytes     = 16U << 20;

    bool srq = false;
    ibv_cq *client_cq{}, *passive_cq{};
    std::shared_ptr<RdmaReadCredits::Rail> budget;

    ~RailDev() {
        if (client_cq) ibv_destroy_cq(client_cq);
        if (passive_cq) ibv_destroy_cq(passive_cq);
        if (pd != nullptr) { ibv_dealloc_pd(pd); }
        if (ctx != nullptr) { ibv_close_device(ctx); }
    }
};

std::unique_ptr<RailDev> open_rail_dev(const roce::Port& p) {
    auto rd  = std::make_unique<RailDev>();
    rd->port = p;
    rd->ctx  = open_hca_by_name(p.device);
    if (rd->ctx == nullptr) { return nullptr; }
    rd->pd = ibv_alloc_pd(rd->ctx);
    if (rd->pd == nullptr) { return nullptr; }
    ibv_device_attr dattr{};
    if (ibv_query_device(rd->ctx, &dattr) == 0) {
        rd->srq = dattr.max_srq > 0;
        if (dattr.max_qp_init_rd_atom > 0) {
            rd->max_init_rd_atom =
                static_cast<std::uint8_t>(std::min(16, dattr.max_qp_init_rd_atom));
        }
        if (dattr.max_qp_rd_atom > 0) {
            rd->max_dest_rd_atom = static_cast<std::uint8_t>(std::min(16, dattr.max_qp_rd_atom));
        }
    }
    ibv_port_attr pattr{};
    if (ibv_query_port(rd->ctx, p.port, &pattr) == 0) {
        rd->mtu = pattr.active_mtu;
        if (pattr.max_msg_sz > 0U) {
            rd->max_msg_bytes = std::min<std::size_t>(16U << 20, pattr.max_msg_sz);
        }
    }
    return rd;
}

bool validate_op_bounds(std::size_t arena_bytes, std::uint64_t offset, std::size_t row_bytes,
                        std::size_t pitch, std::size_t height) noexcept {
    if (row_bytes == 0U || height == 0U) { return true; }
    if (offset > arena_bytes) { return false; }
    if (height == 1U) { return row_bytes <= arena_bytes - offset; }
    const std::size_t eff_pitch = (pitch == 0U) ? row_bytes : pitch;
    if (eff_pitch < row_bytes) { return false; }
    return (height - 1U) * eff_pitch + row_bytes <= arena_bytes - offset;
}

std::vector<std::pair<std::size_t, std::size_t>>
match_rails(const std::vector<std::size_t>& local_indices,
            const std::vector<std::unique_ptr<RailDev>>& rails,
            const std::vector<RdmaRailMatchEndpoint>& remote) {
    std::vector<RdmaRailMatchEndpoint> local_eps;
    local_eps.reserve(local_indices.size());
    for (std::size_t idx : local_indices) {
        local_eps.push_back(
            RdmaRailMatchEndpoint{rails[idx]->port.link_layer, rails[idx]->port.network});
    }
    const auto matched = match_rdma_rail_endpoints(local_eps, remote);
    std::vector<std::pair<std::size_t, std::size_t>> out;
    out.reserve(matched.size());
    for (const auto& [li, ri] : matched) { out.emplace_back(local_indices[li], ri); }
    return out;
}

// =================================================================================================
// 1. rdma_gdr: True One-Sided GPUDirect RDMA (peermem / dma-buf) + HostPinned RDMA READ
// =================================================================================================

std::vector<std::byte> rail_summary(const std::vector<std::unique_ptr<RailDev>>& rails) {
    BinW w;
    for (const auto& r : rails) {
        w.pod(static_cast<std::uint32_t>(r->port.link_layer));
        w.pod(r->port.network);
    }
    return std::move(w.buf);
}

class RdmaGdrTransferBackend final : public TransferBackend {
public:
    RdmaGdrTransferBackend() = default;

    ~RdmaGdrTransferBackend() override { cleanup_all(); }

    std::string_view name() const noexcept override { return "rdma_gdr"; }

    int priority_for(const RankWindowDescriptor& /*local*/,
                     const RankWindowDescriptor& /*remote*/) const noexcept override {
        return 80;
    }

    void configure(const model::PdTransferConfig& cfg) override {
        std::lock_guard<std::mutex> lock(mu_);
        cfg_ = cfg;
    }

    std::vector<std::byte> export_capability_summary() const override {
        return rail_summary(rails_);
    }

    void abort_pending_offer(const TransferPeerKey& remote) override {
        std::lock_guard lock(mu_);
        pending_client_peers_.erase(remote);
    }

    void prepare_pools(int device_id, PdStagingPool*) override {
        auto named = [](const auto& names) {
            return std::find(names.begin(), names.end(), "rdma_gdr") != names.end();
        };
        explicit_ = named(cfg_.transfer_backends) || named(cfg_.intra_node_backends) ||
                    named(cfg_.inter_node_backends);
        quiet_ = !explicit_ && device_memory_snapshot(device_id).shared_physical_memory;
        for (const auto& port : select_rdma_ports(cfg_, device_id)) {
            auto rd = open_rail_dev(port);
            if (!rd) continue;
            rd->client_cq  = ibv_create_cq(rd->ctx, static_cast<int>(cfg_.rdma_shared_cq_entries),
                                           nullptr, nullptr, 0);
            rd->passive_cq = ibv_create_cq(rd->ctx, 64, nullptr, nullptr, 0);
            if (!rd->client_cq || !rd->passive_cq)
                throw std::runtime_error("rdma_gdr: shared CQ allocation failed");
            rd->budget = std::make_shared<RdmaReadCredits::Rail>(cfg_.rdma_shared_cq_entries);
            rails_.push_back(std::move(rd));
        }
        routes_.resize(rails_.size());
        if (explicit_ && rails_.empty()) throw std::runtime_error("rdma_gdr: no active HCA");
    }

    TransferWindowHandle register_arena(MemorySpan span, Hash128 kv_abi_fingerprint) override {
        validate_memory_span(span);
        std::lock_guard<std::mutex> lock(mu_);
        if (rails_.empty()) { throw ArenaUnsupported("rdma_gdr: no active RDMA HCAs discovered"); }

        const int access =
            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
        WindowRec w{};
        w.id     = next_window_id_++;
        w.span   = span;
        w.kv_abi = kv_abi_fingerprint;
        w.mrs.resize(rails_.size(), nullptr);

        std::size_t ok_rails = 0;
        std::string last_failures;
        int dmabuf_fd_attempted = 0; // 0 = not tried, 1 = exported, -1 = unavailable
        auto* reg_dmabuf =
            reinterpret_cast<RegDmabufMrFn>(::dlsym(RTLD_DEFAULT, "ibv_reg_dmabuf_mr"));

        auto ensure_dmabuf_fd = [&]() -> int {
            if (dmabuf_fd_attempted != 0) { return w.dmabuf_fd; }
            dmabuf_fd_attempted = -1;
            if (!is_device_memory(span.kind) || reg_dmabuf == nullptr) { return -1; }
            // The driver symbol can exist on devices without DMA-BUF support.
            // Query the allocation's device once, on the first export attempt.
            void* libcuda    = nullptr;
            auto* get_handle = reinterpret_cast<CuMemGetHandleForAddressRangeFn>(
                ::dlsym(RTLD_DEFAULT, "cuMemGetHandleForAddressRange"));
            if (!get_handle) {
                libcuda = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (!libcuda) return -1;
                get_handle = reinterpret_cast<CuMemGetHandleForAddressRangeFn>(
                    ::dlsym(libcuda, "cuMemGetHandleForAddressRange"));
            }
            auto* attribute = reinterpret_cast<CuDeviceGetAttributeFn>(
                ::dlsym(libcuda ? libcuda : RTLD_DEFAULT, "cuDeviceGetAttribute"));
            int supported = 0, fd = -1;
            const bool exported =
                get_handle && attribute &&
                attribute(&supported, kCuDeviceAttrDmaBufSupported, span.device_id) == 0 &&
                supported &&
                get_handle(&fd, reinterpret_cast<std::uint64_t>(span.data), span.bytes,
                           kCuMemRangeHandleTypeDmaBufFd, 0ULL) == 0;
            if (libcuda) ::dlclose(libcuda);
            if (exported && fd >= 0) {
                w.dmabuf_fd         = fd;
                dmabuf_fd_attempted = 1;
                return fd;
            }
            return -1;
        };

        for (std::size_t r = 0; r < rails_.size(); ++r) {
            // 1) Try standard ibv_reg_mr (HostPinned, nvidia_peermem, peermem drivers).
            w.mrs[r] = ibv_reg_mr(rails_[r]->pd, span.data, span.bytes, access);
            if (w.mrs[r] != nullptr) {
                ++ok_rails;
                continue;
            }
            const int reg_err = errno;
            // 2) Try dynamic DMA-BUF MR for GPU Device memory if available.
            const int fd = ensure_dmabuf_fd();
            if (fd >= 0 && reg_dmabuf != nullptr) {
                w.mrs[r] = reg_dmabuf(rails_[r]->pd, 0ULL, span.bytes,
                                      reinterpret_cast<std::uint64_t>(span.data), fd, access);
                if (w.mrs[r] != nullptr) {
                    ++ok_rails;
                    continue;
                }
            }
            if (!last_failures.empty()) { last_failures += "; "; }
            last_failures += rails_[r]->port.device + " errno=" + std::to_string(reg_err);
            const auto message = "skipping HCA '" + rails_[r]->port.device +
                                 "': ibv_reg_mr failed (errno=" + std::to_string(reg_err) + ")";
            if (quiet_)
                log::debug("rdma_gdr", message);
            else
                log::warn("rdma_gdr", message);
        }

        if (ok_rails == 0U) {
            if (w.dmabuf_fd >= 0) {
                ::close(w.dmabuf_fd);
                w.dmabuf_fd = -1;
            }
            throw ArenaUnsupported("rdma_gdr: MR registration failed on all HCAs (" +
                                   last_failures + "); use rdma_staged on UMA/non-peermem hosts");
        }

        const auto id = w.id;
        windows_.emplace(id, std::move(w));
        return TransferWindowHandle{id, span, kv_abi_fingerprint};
    }

    void unregister_arena(TransferWindowHandle handle) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = windows_.find(handle.window_id);
        if (it == windows_.end()) { return; }
        // Deferred reads borrow the window record. Fence active DMA before dropping
        // the record, and leave cancellation completions to the next poll.
        for (auto& [_, peer] : client_peers_) {
            if (std::any_of(peer->pending.begin(), peer->pending.end(),
                            [&](const auto& entry) {
                                return entry.second.window_id == handle.window_id;
                            }) &&
                !cancel_peer(*peer, "rdma_gdr: arena unregistered")) {
                return;
            }
        }
        for (auto& [_, peer] : inbound_peers_) {
            if (peer->exported_window == handle.window_id && !peer->teardown()) { return; }
        }
        for (auto* mr : it->second.mrs) {
            if (mr != nullptr) { ibv_dereg_mr(mr); }
        }
        if (it->second.dmabuf_fd >= 0) { ::close(it->second.dmabuf_fd); }
        windows_.erase(it);
    }

    std::vector<std::byte> export_endpoint(TransferWindowHandle /*handle*/) const override {
        return {};
    }

    std::vector<std::byte> prepare_connect_offer(const TransferPeerKey& /*local*/,
                                                 const TransferPeerKey& remote,
                                                 TransferWindowHandle local_window,
                                                 TransferQoS /*qos*/) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto wit = windows_.find(local_window.window_id);
        if (wit == windows_.end()) {
            throw std::invalid_argument("rdma_gdr::prepare_connect_offer: unknown local window");
        }
        std::vector<std::size_t> usable_rails;
        for (std::size_t r = 0; r < rails_.size() && r < wit->second.mrs.size(); ++r) {
            if (wit->second.mrs[r] != nullptr) { usable_rails.push_back(r); }
        }
        if (usable_rails.empty()) {
            throw std::runtime_error("rdma_gdr::prepare_connect_offer: no registered rails");
        }

        auto peer               = std::make_unique<PeerConn>();
        auto quota              = std::make_shared<std::uint32_t>(cfg_.rdma_max_inflight_per_peer);
        const std::uint32_t qpr = std::clamp<std::uint32_t>(cfg_.rdma_qps_per_rail, 1U, 4U);

        BinW w;
        w.pod(kRdmaGdrOfferMagic);
        w.pod(kRdmaWireVersion);
        w.pod(static_cast<std::uint32_t>(usable_rails.size()));
        w.pod(qpr);

        for (std::size_t r : usable_rails) {
            auto& rd = *rails_[r];
            RailQps rq{};
            rq.local_rail = r;
            rq.cq         = rd.client_cq;
            rq.credits    = RdmaReadCredits(rd.budget, quota);
            w.pod(rd.port.link_layer);
            w.pod(rd.port.lid);
            w.pod(rd.port.network);
            w.pod(rd.port.gid);
            w.pod(rd.mtu);
            for (std::uint32_t q = 0; q < qpr; ++q) {
                ibv_qp_init_attr init{};
                init.send_cq          = rq.cq;
                init.recv_cq          = rq.cq;
                init.qp_type          = IBV_QPT_RC;
                init.sq_sig_all       = 0;
                init.cap.max_send_wr  = 1024;
                init.cap.max_recv_wr  = 16;
                init.cap.max_send_sge = 4;
                init.cap.max_recv_sge = 1;
                ibv_qp* qp            = ibv_create_qp(rd.pd, &init);
                if (qp == nullptr) { throw std::runtime_error("rdma_gdr: ibv_create_qp failed"); }
                rq.qps.push_back(qp);
                transition_qp_init(qp, rd.port.port,
                                   IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                                       IBV_ACCESS_REMOTE_WRITE);
                const std::uint32_t psn = (qp->qp_num * 0x9e3779b1U + q) & 0xFFFFFFU;
                rq.credits.add_qp(qp->qp_num, init.cap.max_send_wr);
                rq.psns.push_back(psn);
                w.pod(qp->qp_num);
                w.pod(psn);
            }
            peer->rail_qps.push_back(std::move(rq));
        }

        pending_client_peers_[remote] = std::move(peer);
        return std::move(w.buf);
    }

    std::vector<std::byte> accept_peer(const TransferPeerKey& /*local*/,
                                       const TransferPeerKey& remote,
                                       TransferWindowHandle local_window,
                                       std::span<const std::byte> client_offer,
                                       TransferQoS qos) override {
        BinR rd{client_offer};
        if (rd.pod<std::uint32_t>() != kRdmaGdrOfferMagic ||
            rd.pod<std::uint32_t>() != kRdmaWireVersion) {
            throw std::invalid_argument("rdma_gdr::accept_peer: invalid offer magic");
        }
        const std::uint32_t rem_rails = rd.pod<std::uint32_t>();
        const std::uint32_t qpr       = rd.pod<std::uint32_t>();

        struct RemRail {
            std::uint8_t link_layer = IBV_LINK_LAYER_ETHERNET;
            std::uint16_t lid       = 0;
            std::uint32_t network   = 0;
            std::array<std::byte, 16> gid{};
            std::uint8_t mtu = IBV_MTU_4096;
            std::vector<std::uint32_t> qpns;
            std::vector<std::uint32_t> psns;
        };

        std::vector<RemRail> rem(rem_rails);
        std::vector<RdmaRailMatchEndpoint> rem_eps;
        rem_eps.reserve(rem_rails);
        for (std::uint32_t i = 0; i < rem_rails; ++i) {
            rem[i].link_layer = rd.pod<std::uint8_t>();
            rem[i].lid        = rd.pod<std::uint16_t>();
            rem[i].network    = rd.pod<std::uint32_t>();
            rem[i].gid        = rd.pod<std::array<std::byte, 16>>();
            rem[i].mtu        = rd.pod<std::uint8_t>();
            rem[i].qpns.resize(qpr);
            rem[i].psns.resize(qpr);
            for (std::uint32_t q = 0; q < qpr; ++q) {
                rem[i].qpns[q] = rd.pod<std::uint32_t>();
                rem[i].psns[q] = rd.pod<std::uint32_t>();
            }
            rem_eps.push_back(RdmaRailMatchEndpoint{rem[i].link_layer, rem[i].network});
        }

        std::lock_guard<std::mutex> lock(mu_);
        auto wit = windows_.find(local_window.window_id);
        if (wit == windows_.end()) {
            throw std::invalid_argument("rdma_gdr::accept_peer: unknown local window");
        }
        std::vector<std::size_t> usable_local;
        for (std::size_t r = 0; r < rails_.size() && r < wit->second.mrs.size(); ++r) {
            if (wit->second.mrs[r] != nullptr) { usable_local.push_back(r); }
        }
        const auto pairs = match_rails(usable_local, rails_, rem_eps);
        if (pairs.empty()) { throw std::runtime_error("rdma_gdr::accept_peer: no matching rails"); }

        const std::uint8_t tc =
            (qos.traffic_class != 0U) ? qos.traffic_class : cfg_.rdma_traffic_class;
        auto srv             = std::make_unique<PeerConn>();
        srv->exported_window = local_window.window_id;

        BinW w;
        w.pod(kRdmaGdrAnswerMagic);
        w.pod(kRdmaWireVersion);
        w.pod(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(wit->second.span.data)));
        w.pod(static_cast<std::uint64_t>(wit->second.span.bytes));
        w.pod(wit->second.kv_abi.lo);
        w.pod(wit->second.kv_abi.hi);
        w.pod(static_cast<std::uint32_t>(pairs.size()));
        w.pod(qpr);

        for (const auto& [lidx, ridx] : pairs) {
            auto& ldev                 = *rails_[lidx];
            const auto& rr             = rem[ridx];
            const std::uint8_t eff_mtu = std::min(ldev.mtu, rr.mtu);
            RailQps rq{};
            rq.local_rail = lidx;
            rq.cq         = ldev.passive_cq;
            w.pod(static_cast<std::uint32_t>(ridx)); // Tells client which of its rails matched
            w.pod(ldev.port.lid);
            w.pod(ldev.port.gid);
            w.pod(eff_mtu);
            w.pod(wit->second.mrs[lidx]->rkey);
            for (std::uint32_t q = 0; q < qpr; ++q) {
                ibv_qp_init_attr init{};
                init.send_cq          = rq.cq;
                init.recv_cq          = rq.cq;
                init.qp_type          = IBV_QPT_RC;
                init.cap.max_send_wr  = 64;
                init.cap.max_recv_wr  = 16;
                init.cap.max_send_sge = 1;
                init.cap.max_recv_sge = 1;
                ibv_qp* qp            = ibv_create_qp(ldev.pd, &init);
                if (qp == nullptr) {
                    throw std::runtime_error("rdma_gdr: server ibv_create_qp failed");
                }
                rq.qps.push_back(qp);
                transition_qp_init(qp, ldev.port.port,
                                   IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                                       IBV_ACCESS_REMOTE_WRITE);
                const std::uint32_t psn = (qp->qp_num * 0x9e3779b1U + q + 7U) & 0xFFFFFFU;
                transition_qp_rtr_rts(qp, ldev.port.port, ldev.port.link_layer, ldev.port.gid_index,
                                      psn, eff_mtu, rr.lid, rr.gid, rr.qpns[q], rr.psns[q], tc,
                                      cfg_.rdma_sl, ldev.max_dest_rd_atom, ldev.max_init_rd_atom);
                rq.psns.push_back(psn);
                w.pod(qp->qp_num);
                w.pod(psn);
            }
            srv->rail_qps.push_back(std::move(rq));
        }

        auto& previous = inbound_peers_[remote];
        if (previous && !previous->teardown()) {
            throw std::runtime_error("rdma_gdr: previous inbound QP still live");
        }
        previous = std::move(srv);
        return std::move(w.buf);
    }

    void connect_peer(const TransferPeerKey& /*local*/, const TransferPeerKey& remote,
                      std::span<const std::byte> remote_endpoint, TransferQoS qos) override {
        BinR rd{remote_endpoint};
        if (rd.pod<std::uint32_t>() != kRdmaGdrAnswerMagic ||
            rd.pod<std::uint32_t>() != kRdmaWireVersion) {
            throw std::invalid_argument("rdma_gdr::connect_peer: invalid answer magic");
        }
        const std::uint64_t rem_addr  = rd.pod<std::uint64_t>();
        const std::uint64_t rem_bytes = rd.pod<std::uint64_t>();
        const Hash128 rem_abi{rd.pod<std::uint64_t>(), rd.pod<std::uint64_t>()};
        const std::uint32_t n_pairs = rd.pod<std::uint32_t>();
        const std::uint32_t qpr     = rd.pod<std::uint32_t>();

        std::lock_guard<std::mutex> lock(mu_);
        auto pit = pending_client_peers_.find(remote);
        if (pit == pending_client_peers_.end()) {
            throw std::runtime_error("rdma_gdr::connect_peer: missing pending client offer");
        }
        auto peer = std::move(pit->second);
        pending_client_peers_.erase(pit);

        peer->remote_addr  = rem_addr;
        peer->remote_bytes = static_cast<std::size_t>(rem_bytes);
        peer->remote_abi   = rem_abi;
        const std::uint8_t tc =
            (qos.traffic_class != 0U) ? qos.traffic_class : cfg_.rdma_traffic_class;

        std::vector<RailQps> active_rails;
        for (std::uint32_t i = 0; i < n_pairs; ++i) {
            const std::uint32_t c_rail_idx = rd.pod<std::uint32_t>();
            const std::uint16_t srv_lid    = rd.pod<std::uint16_t>();
            const auto srv_gid             = rd.pod<std::array<std::byte, 16>>();
            const std::uint8_t eff_mtu     = rd.pod<std::uint8_t>();
            const std::uint32_t rem_rkey   = rd.pod<std::uint32_t>();
            auto& rq                       = peer->rail_qps.at(c_rail_idx);
            auto& ldev                     = *rails_.at(rq.local_rail);
            rq.remote_rkey                 = rem_rkey;
            for (std::uint32_t q = 0; q < qpr; ++q) {
                const std::uint32_t srv_qpn = rd.pod<std::uint32_t>();
                const std::uint32_t srv_psn = rd.pod<std::uint32_t>();
                transition_qp_rtr_rts(rq.qps.at(q), ldev.port.port, ldev.port.link_layer,
                                      ldev.port.gid_index, rq.psns.at(q), eff_mtu, srv_lid, srv_gid,
                                      srv_qpn, srv_psn, tc, cfg_.rdma_sl, ldev.max_dest_rd_atom,
                                      ldev.max_init_rd_atom);
            }
            active_rails.push_back(std::move(rq));
        }
        // Destroy any unmatched tentative QPs.
        for (auto& rq : peer->rail_qps) { rq.close(); }
        peer->rail_qps = std::move(active_rails);
        std::unique_lock data(comp_mu_);
        auto& previous = client_peers_[remote];
        if (previous && !cancel_peer(*previous, "rdma_gdr: connection replaced", &data)) {
            throw std::runtime_error("rdma_gdr: previous client QP still live");
        }
        previous = std::move(peer);
        for (auto& rq : previous->rail_qps)
            for (auto* qp : rq.qps) routes_[rq.local_rail][qp->qp_num] = {previous.get(), &rq};
    }

    model::InboundDrainStatus disconnect_inbound(std::uint64_t instance_id,
                                                 std::uint64_t incarnation_epoch) override {
        std::lock_guard<std::mutex> lock(mu_);
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(cfg_.disconnect_deadline_ms);
        for (auto it = inbound_peers_.begin(); it != inbound_peers_.end();) {
            if (it->first.instance_id == instance_id &&
                it->first.incarnation_epoch == incarnation_epoch) {
                if (!it->second->teardown()) { return model::InboundDrainStatus::Pending; }
                it = inbound_peers_.erase(it);
                if (std::chrono::steady_clock::now() >= deadline) {
                    return model::InboundDrainStatus::Pending;
                }
            } else {
                ++it;
            }
        }
        return model::InboundDrainStatus::Drained;
    }

    void disconnect_peer(const TransferPeerKey& remote,
                         std::chrono::steady_clock::time_point /*deadline*/) override {
        std::lock_guard<std::mutex> lock(mu_);
        pending_client_peers_.erase(remote);
        std::unique_lock data(comp_mu_);
        if (auto cit = client_peers_.find(remote); cit != client_peers_.end()) {
            if (cancel_peer(*cit->second, "rdma_gdr: disconnected", &data)) {
                client_peers_.erase(cit);
            }
        }
    }

    bool needs_reconnect(const TransferPeerKey& remote) const noexcept override {
        std::lock_guard lock(comp_mu_);
        auto it = client_peers_.find(remote);
        return it == client_peers_.end() || it->second->failed();
    }

    TransferTicket submit_batch(const TransferPeerKey& remote, TransferWindowHandle local_window,
                                TransferDirection dir, std::span<const TransferOp> ops,
                                TransferQoS /*qos*/, void* /*stream_handle*/) override {
        if (dir != TransferDirection::ReadFromRemote) {
            throw std::invalid_argument("rdma_gdr: only ReadFromRemote is supported");
        }
        std::lock_guard lock(comp_mu_);
        auto wit = windows_.find(local_window.window_id);
        auto pit = client_peers_.find(remote);
        if (wit == windows_.end() || pit == client_peers_.end() || pit->second->failed()) {
            throw std::runtime_error("rdma_gdr::submit_batch: window or peer invalid");
        }
        auto& w    = wit->second;
        auto& peer = *pit->second;

        // Flatten 2D ops into 1D RDMA READ segments (each <= 16 MiB).
        std::vector<Seg> segs;
        std::size_t total_bytes = 0;
        for (const auto& op : ops) {
            if (op.bytes == 0U || op.height == 0U) { continue; }
            if (!validate_op_bounds(peer.remote_bytes, op.src_offset, op.bytes, op.src_pitch,
                                    op.height) ||
                !validate_op_bounds(w.span.bytes, op.dst_offset, op.bytes, op.dst_pitch,
                                    op.height)) {
                throw std::out_of_range("rdma_gdr::submit_batch: op out of arena bounds");
            }
            const std::size_t sp = (op.src_pitch == 0U) ? op.bytes : op.src_pitch;
            const std::size_t dp = (op.dst_pitch == 0U) ? op.bytes : op.dst_pitch;
            for (std::size_t r = 0; r < op.height; ++r) {
                std::size_t rem       = op.bytes;
                std::size_t off       = 0;
                std::size_t max_chunk = 16U << 20;
                for (const auto& rq : peer.rail_qps) {
                    max_chunk = std::min(max_chunk, rails_[rq.local_rail]->max_msg_bytes);
                }
                while (rem > 0U) {
                    const std::size_t chunk = std::min<std::size_t>(rem, max_chunk);
                    segs.push_back(
                        Seg{op.src_offset + r * sp + off, op.dst_offset + r * dp + off, chunk});
                    off += chunk;
                    rem -= chunk;
                }
            }
            total_bytes += op.bytes * op.height;
        }

        const TransferTicket ticket{next_ticket_id_++};
        if (segs.empty()) {
            completed_.push_back(CompletedTransfer{ticket, true, true, 0U, 0.0, "rdma_gdr", {}});
            return ticket;
        }

        // Allocate and register all ticket state before the first WR is visible to the HCA.
        auto& pt     = peer.pending.try_emplace(ticket.id).first->second;
        pt.window_id = w.id;
        pt.segments  = std::move(segs);
        pt.bytes     = total_bytes;
        pt.start     = std::chrono::steady_clock::now();
        pt.deadline  = pt.start + std::chrono::milliseconds(cfg_.transfer_timeout_ms);
        active_.insert(&peer);
        refill(peer, ticket.id, pt, w);
        return ticket;
    }

    int poll_fd() const noexcept override { return -1; }

    void poll_completions(std::vector<CompletedTransfer>& out) override {
        std::lock_guard lock(comp_mu_);
        const auto now = std::chrono::steady_clock::now();
        ibv_wc wcs[64];
        for (std::size_t r = 0; r < rails_.size(); ++r) {
            int n;
            do {
                n = ibv_poll_cq(rails_[r]->client_cq, 64, wcs);
                if (n < 0) {
                    for (auto& [_, route] : routes_[r])
                        route.first->error = "rdma_gdr: CQ poll failed";
                    break;
                }
                for (int i = 0; i < n; ++i) {
                    const auto& wc = wcs[i];
                    auto route     = routes_[r].find(wc.qp_num);
                    if (route == routes_[r].end()) continue;
                    auto [peer, rq] = route->second;
                    // Unsignaled WRs also generate error/flush CQEs. On the first
                    // failure retire the remaining reservations at the QP fence.
                    if (peer->failed()) continue;
                    if (wc.status != IBV_WC_SUCCESS) {
                        peer->error = ibv_wc_status_str(wc.status);
                        continue;
                    }
                    auto count = static_cast<std::uint32_t>(wc.wr_id & 31U);
                    rq->credits.release_batch(wc.qp_num, count, 1);
                    peer->pending.at(wc.wr_id >> 5).outstanding -= count;
                }
            } while (n == 64);
        }
        for (auto cursor = active_.begin(); cursor != active_.end();) {
            auto* peer = *cursor++;
            if (peer->failed() || peer->pending.begin()->second.deadline <= now) {
                cancel_peer(*peer, "rdma_gdr: transfer stall timeout");
                continue;
            }
            for (auto it = peer->pending.begin(); it != peer->pending.end();) {
                auto& pt = it->second;
                if (peer->error.empty() && pt.next < pt.segments.size()) {
                    refill(*peer, it->first, pt, windows_.at(pt.window_id));
                }
                if (!pt.outstanding && (!peer->error.empty() || pt.next == pt.segments.size())) {
                    complete(it->first, pt, peer->error);
                    it = peer->pending.erase(it);
                } else {
                    ++it;
                }
            }
            if (peer->pending.empty()) active_.erase(peer);
        }
        for (auto& c : completed_) { out.push_back(std::move(c)); }
        completed_.clear();
    }

    void abort_ticket(TransferTicket /*ticket*/) noexcept override {}

private:
    struct WindowRec {
        std::uint64_t id = 0;
        MemorySpan span{};
        Hash128 kv_abi{};
        std::vector<ibv_mr*> mrs;
        int dmabuf_fd = -1;
    };

    struct RailQps {
        std::size_t local_rail    = 0;
        ibv_cq* cq                = nullptr;
        std::uint32_t remote_rkey = 0;
        std::vector<ibv_qp*> qps;
        std::vector<std::uint32_t> psns;

        RdmaReadCredits credits;

        bool close() noexcept {
            // A successful QP destruction fences even inbound one-sided reads, which
            // produce no local CQE. Retain any failed handle for a later drain attempt.
            for (auto*& qp : qps) {
                if (!qp) { continue; }
                if (ibv_destroy_qp(qp) != 0) { return false; }
                qp = nullptr;
            }

            cq = nullptr;
            return true;
        }

        ~RailQps() { close(); }

        RailQps()                          = default;
        RailQps(const RailQps&)            = delete;
        RailQps& operator=(const RailQps&) = delete;

        RailQps(RailQps&& o) noexcept
            : local_rail(o.local_rail), cq(o.cq), remote_rkey(o.remote_rkey), qps(std::move(o.qps)),
              psns(std::move(o.psns)), credits(std::move(o.credits)) {
            o.cq = nullptr;
        }

        RailQps& operator=(RailQps&& o) noexcept {
            if (this != &o) {
                close();
                local_rail  = o.local_rail;
                cq          = o.cq;
                remote_rkey = o.remote_rkey;
                qps         = std::move(o.qps);
                psns        = std::move(o.psns);
                credits     = std::move(o.credits);
                o.cq        = nullptr;
            }
            return *this;
        }
    };

    struct Seg {
        std::uint64_t src_off;
        std::uint64_t dst_off;
        std::size_t bytes;
    };

    struct PendingTicket {
        std::uint64_t window_id = 0;
        std::vector<Seg> segments;
        std::size_t bytes       = 0;
        std::size_t next        = 0;
        std::size_t outstanding = 0;
        std::chrono::steady_clock::time_point start{};
        std::chrono::steady_clock::time_point deadline{};
    };

    struct PeerConn {
        std::uint64_t exported_window = 0;
        std::uint64_t remote_addr     = 0;
        std::size_t remote_bytes      = 0;
        Hash128 remote_abi{};
        std::vector<RailQps> rail_qps;
        std::size_t rr = 0;
        std::map<std::uint64_t, PendingTicket> pending;
        std::string error;
        bool closing = false;

        bool failed() const noexcept { return closing || !error.empty(); }

        bool teardown() noexcept {
            closing = true;
            for (auto& rq : rail_qps) {
                if (!rq.close()) { return false; }
            }

            return true;
        }
    };

    static void refill(PeerConn& peer, std::uint64_t id, PendingTicket& pt, const WindowRec& w) {
        std::size_t blocked = 0;
        while (pt.next < pt.segments.size() && blocked < peer.rail_qps.size()) {
            auto& rq = peer.rail_qps[peer.rr++ % peer.rail_qps.size()];
            const auto want =
                static_cast<std::uint32_t>(std::min<std::size_t>(32, pt.segments.size() - pt.next));
            auto batch = rq.credits.acquire_batch(want);
            if (!batch) {
                ++blocked;
                continue;
            }
            blocked = 0;
            ibv_send_wr wrs[32]{};
            ibv_sge sges[32]{};
            const auto count = batch->wr_count;
            for (std::uint32_t i = 0; i < count; ++i) {
                const auto& seg = pt.segments[pt.next + i];
                sges[i]         = {reinterpret_cast<std::uint64_t>(w.span.data + seg.dst_off),
                                   static_cast<std::uint32_t>(seg.bytes), w.mrs[rq.local_rail]->lkey};
                auto& wr        = wrs[i];
                wr.next         = i + 1 < count ? &wrs[i + 1] : nullptr;
                wr.wr_id        = (id << 5) | (i % 16 + 1);
                wr.sg_list      = &sges[i];
                wr.num_sge      = 1;
                wr.opcode       = IBV_WR_RDMA_READ;
                if (!wr.next || i % 16 == 15) wr.send_flags = IBV_SEND_SIGNALED;
                wr.wr.rdma.remote_addr = peer.remote_addr + seg.src_off;
                wr.wr.rdma.rkey        = rq.remote_rkey;
            }
            auto* qp         = rq.qps[batch->qp];
            ibv_send_wr* bad = nullptr;
            if (int rc = ibv_post_send(qp, wrs, &bad)) {
                const auto posted = static_cast<std::uint32_t>(bad - wrs);
                rq.credits.release_batch(qp->qp_num, count - posted,
                                         batch->cqe_count - posted / 16);
                pt.outstanding += posted;
                pt.next += posted;
                peer.error = "rdma_gdr: ibv_post_send failed: " + std::string(std::strerror(rc));
                return;
            }
            pt.outstanding += count;
            pt.next += count;
        }
    }

    void complete(std::uint64_t id, const PendingTicket& pt, const std::string& error) {
        const auto elapsed = std::chrono::steady_clock::now() - pt.start;
        const bool ok      = error.empty();
        completed_.push_back(
            CompletedTransfer{{id},
                              ok,
                              ok,
                              pt.bytes,
                              std::chrono::duration<double, std::milli>(elapsed).count(),
                              "rdma_gdr",
                              error});
    }

    bool cancel_peer(PeerConn& peer, const char* reason,
                     std::unique_lock<std::mutex>* control = nullptr) {
        if (peer.error.empty()) { peer.error = reason; }
        for (auto& rq : peer.rail_qps)
            for (auto* qp : rq.qps)
                if (qp) routes_[rq.local_rail].erase(qp->qp_num);
        active_.erase(&peer);
        // The control lock keeps this peer alive. Polling no longer sees it in
        // routes or active_, and submitters observe the failure before borrowing.
        peer.closing = true;
        if (control) control->unlock();
        bool fenced = true;
        for (auto& rq : peer.rail_qps) fenced &= rq.close();
        if (control) control->lock();
        if (!fenced) {
            if (!peer.pending.empty()) active_.insert(&peer);
            return false;
        }
        for (auto& rq : peer.rail_qps) rq.credits.release_fenced();
        for (const auto& [id, pt] : peer.pending) { complete(id, pt, peer.error); }
        peer.pending.clear();
        return true;
    }

    bool quiet_{}, explicit_{};
    mutable std::mutex comp_mu_;
    std::set<PeerConn*> active_;
    std::vector<std::unordered_map<std::uint32_t, std::pair<PeerConn*, RailQps*>>> routes_;

    void cleanup_all() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        pending_client_peers_.clear();
        client_peers_.clear();
        inbound_peers_.clear();
        for (auto& [_, w] : windows_) {
            for (auto* mr : w.mrs) {
                if (mr != nullptr) { ibv_dereg_mr(mr); }
            }
            if (w.dmabuf_fd >= 0) { ::close(w.dmabuf_fd); }
        }
        windows_.clear();
        rails_.clear();
    }

    mutable std::mutex mu_;
    model::PdTransferConfig cfg_{};
    std::vector<std::unique_ptr<RailDev>> rails_;
    std::uint64_t next_window_id_ = 1;
    std::uint64_t next_ticket_id_ = 1;
    std::map<std::uint64_t, WindowRec> windows_;
    std::map<TransferPeerKey, std::unique_ptr<PeerConn>> pending_client_peers_;
    std::map<TransferPeerKey, std::unique_ptr<PeerConn>> client_peers_;
    std::map<TransferPeerKey, std::unique_ptr<PeerConn>> inbound_peers_;
    std::vector<CompletedTransfer> completed_;
};

// =================================================================================================
// 2. rdma_staged: Multi-Rail Dual-200GbE Pipelined HostPinned Ring RDMA WRITE_WITH_IMM
//    Saturates DGX Spark dual-ConnectX-7 (400Gbps) without peermem/dma-buf or Arena mlock!
// =================================================================================================

struct StagedWireOp {
    std::uint64_t src_offset;
    std::uint64_t bytes;
    std::uint64_t src_pitch;
    std::uint64_t height;
};

struct alignas(8) StagedPullReqHdr {
    std::uint32_t magic;
    std::uint32_t num_ops;
    std::uint64_t req_id;
    std::uint64_t window_id;
    std::uint64_t kv_abi_lo;
    std::uint64_t kv_abi_hi;
    std::uint64_t total_bytes;
    std::uint16_t initial_slot_count;
    std::uint16_t initial_slots[16];
};

struct alignas(8) StagedCreditMsg {
    std::uint32_t magic;
    std::uint32_t slot_idx;
    std::uint64_t req_id;
};

struct alignas(64) StagedChunkHdr {
    std::uint32_t magic;
    std::uint32_t status; // 0 = OK, else error
    std::uint64_t req_id;
    std::uint64_t stream_offset;
    std::uint32_t payload_bytes;
    std::uint32_t is_last;
};

static_assert(sizeof(StagedChunkHdr) == kChunkHdrBytes);

struct PinnedRingBuf {
    std::byte* ptr    = nullptr;
    std::size_t bytes = 0;

    PinnedRingBuf() = default;

    explicit PinnedRingBuf(std::size_t n) : bytes(n) {
        if (n == 0U) { return; }
        void* p               = nullptr;
        const cudaError_t err = cudaHostAlloc(&p, n, cudaHostAllocMapped);
        if (err != cudaSuccess || p == nullptr) {
            throw std::runtime_error(std::string("rdma_staged: cudaHostAllocMapped failed: ") +
                                     cudaGetErrorString(err));
        }
        ptr = static_cast<std::byte*>(p);
    }

    ~PinnedRingBuf() { release(); }

    PinnedRingBuf(const PinnedRingBuf&)            = delete;
    PinnedRingBuf& operator=(const PinnedRingBuf&) = delete;

    PinnedRingBuf(PinnedRingBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr   = nullptr;
        o.bytes = 0;
    }

    PinnedRingBuf& operator=(PinnedRingBuf&& o) noexcept {
        if (this != &o) {
            release();
            ptr     = o.ptr;
            bytes   = o.bytes;
            o.ptr   = nullptr;
            o.bytes = 0;
        }
        return *this;
    }

    void release() noexcept {
        if (ptr != nullptr) {
            (void)cudaFreeHost(ptr);
            ptr   = nullptr;
            bytes = 0;
        }
    }
};

// Copies a contiguous slice [stream_off, stream_off + len) of ops from src Arena into flat dst buf.
bool pack_ops_slice(const MemorySpan& src_arena, std::span<const StagedWireOp> ops,
                    const std::vector<std::uint64_t>& prefix, std::uint64_t slice_begin,
                    std::size_t slice_len, std::byte* dst_flat, cudaStream_t stream) {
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
                if (cudaMemcpyAsync(dst_flat + written, base + in_op_off, take,
                                    cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    return false;
                }
            } else {
                std::memcpy(dst_flat + written, base + in_op_off, take);
            }
            written += take;
        } else {
            // 2D strided source: copy row-by-row (or full-row 2D batch when aligned).
            std::size_t rem = take;
            std::uint64_t p = in_op_off;
            while (rem > 0U) {
                const std::size_t row = static_cast<std::size_t>(p / row_b);
                const std::size_t col = static_cast<std::size_t>(p % row_b);
                if (col == 0U && rem >= row_b) {
                    const std::size_t full_rows = rem / row_b;
                    if (is_dev) {
                        if (cudaMemcpy2DAsync(dst_flat + written, row_b, base + row * pitch, pitch,
                                              row_b, full_rows, cudaMemcpyDeviceToHost,
                                              stream) != cudaSuccess) {
                            return false;
                        }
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
                        if (cudaMemcpyAsync(dst_flat + written, base + row * pitch + col, seg,
                                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                            return false;
                        }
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

// Order-independent unpack of a contiguous stream slice into destination Arena!
bool unpack_ops_slice(const MemorySpan& dst_arena, std::span<const TransferOp> ops,
                      const std::vector<std::uint64_t>& prefix, std::uint64_t slice_begin,
                      std::size_t slice_len, const std::byte* src_flat, cudaStream_t stream) {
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
                if (cudaMemcpyAsync(base + in_op_off, src_flat + consumed, take,
                                    cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    return false;
                }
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
                        if (cudaMemcpy2DAsync(base + row * pitch, pitch, src_flat + consumed, row_b,
                                              row_b, full_rows, cudaMemcpyHostToDevice,
                                              stream) != cudaSuccess) {
                            return false;
                        }
                    } else {
                        for (std::size_t r = 0; r < full_rows; ++r) {
                            std::memcpy(base + (row + r) * pitch, src_flat + consumed + r * row_b,
                                        row_b);
                        }
                    }
                    const std::size_t done = full_rows * row_b;
                    consumed += done;
                    p += done;
                    rem -= done;
                } else {
                    const std::size_t seg = std::min(rem, row_b - col);
                    if (is_dev) {
                        if (cudaMemcpyAsync(base + row * pitch + col, src_flat + consumed, seg,
                                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                            return false;
                        }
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

class RdmaStagedTransferBackend final : public TransferBackend {
    using Clock                          = std::chrono::steady_clock;
    using Slot                           = PdStagingPool::Slot;
    using Direction                      = PdStagingPool::Direction;
    static constexpr unsigned tx_count   = 32;
    static constexpr unsigned data_depth = 512;
    static constexpr auto max_ops =
        (kCtrlBufBytes - sizeof(StagedPullReqHdr)) / sizeof(StagedWireOp);
    struct Peer;
    using Handle = std::shared_ptr<Peer>;

    struct Rail {
        ibv_mr *pool{}, *tx{}, *rx{};
        ibv_cq *ctrl{}, *data{};
        ibv_srq *controls{}, *writes{};
        std::unordered_map<std::uint32_t, Peer*> routes;
        std::vector<unsigned> spare;

        ~Rail() {
            if (controls) ibv_destroy_srq(controls);
            if (writes) ibv_destroy_srq(writes);
            if (ctrl) ibv_destroy_cq(ctrl);
            if (data) ibv_destroy_cq(data);
            if (tx) ibv_dereg_mr(tx);
            if (rx) ibv_dereg_mr(rx);
            if (pool) ibv_dereg_mr(pool);
        }
    };

    struct Endpoint {
        std::uint32_t index{}, network{}, rkey{}, data{}, ctrl{};
        std::uint16_t lid{};
        std::uint8_t layer{}, mtu{};
        std::array<std::byte, 16> gid{};
    };

    struct Link {
        unsigned rail{};
        ibv_qp *data{}, *ctrl{};
        std::uint32_t rkey{};
        std::optional<unsigned> rx;

        ~Link() {
            if (data) ibv_destroy_qp(data);
            if (ctrl) ibv_destroy_qp(ctrl);
        }
    };

    struct Job {
        TransferTicket ticket{};
        MemorySpan span{};
        std::vector<TransferOp> ops;
        std::size_t pos{}, bytes{};
        Clock::time_point start = Clock::now();
    };

    struct Request {
        StagedPullReqHdr hdr{};
        std::vector<StagedWireOp> ops;
        std::vector<std::uint64_t> prefix;
        std::deque<Slot> slots;
        std::uint64_t offset{};
        std::size_t leased{};
        Clock::time_point deadline{};
    };

    struct Peer {
        TransferPeerKey key;
        bool server{}, busy{}, queued{}, closed{}, drained = true, failed{};
        TransferWindowHandle window{};
        std::uint64_t remote_addr{}, remote_window{};
        std::uint32_t remote_size{}, remote_bytes{};
        std::vector<std::unique_ptr<Link>> links;
        std::deque<Job> jobs;
        std::deque<std::vector<std::byte>> pulls;
        std::deque<StagedCreditMsg> credits;
        std::deque<Slot> received;
        std::set<Slot> posted;
        std::set<unsigned> messages;
        Request req;
        std::size_t rr{};
        std::uint64_t sequence{};
        std::string error;
    };

    static void require(bool ok, const char* msg) {
        if (!ok) throw std::runtime_error(std::string("rdma_staged: ") + msg);
    }

    static ibv_srq* make_srq(RailDev& dev, unsigned depth) {
        ibv_srq_init_attr init{};
        init.attr.max_wr  = depth;
        init.attr.max_sge = 1;
        auto* srq         = ibv_create_srq(dev.pd, &init);
        require(srq, "create SRQ failed");
        return srq;
    }

    bool post_recv(Rail& r, bool ctrl, ibv_qp* qp, unsigned index) {
        ibv_recv_wr wr{}, *bad = nullptr;
        ibv_sge sge{};
        if (ctrl) {
            sge        = {reinterpret_cast<std::uint64_t>(rx_.ptr + index * kCtrlBufBytes),
                          static_cast<std::uint32_t>(kCtrlBufBytes), r.rx->lkey};
            wr.sg_list = &sge;
            wr.num_sge = 1;
        }
        wr.wr_id  = index;
        auto* srq = ctrl ? r.controls : r.writes;
        return (srq ? ibv_post_srq_recv(srq, &wr, &bad) : ibv_post_recv(qp, &wr, &bad)) == 0;
    }

public:
    ~RdmaStagedTransferBackend() override {
        {
            std::lock_guard lock(mu_);
            stop_ = true;
            ready_.notify_all();
        }
        if (dispatcher_.joinable()) dispatcher_.join();
        for (auto& t : workers_) t.join();
        std::unique_lock lock(mu_);
        for (auto& [_, p] : clients_) close(*p, lock);
        for (auto& [_, p] : servers_) close(*p, lock);
        pending_.clear();
    }

    std::string_view name() const noexcept override { return "rdma_staged"; }

    int priority_for(const RankWindowDescriptor&,
                     const RankWindowDescriptor&) const noexcept override {
        return 70;
    }

    void configure(const model::PdTransferConfig& cfg) override { cfg_ = cfg; }

    std::size_t reserved_host_bytes() const noexcept override { return tx_.bytes + rx_.bytes; }

    std::vector<std::byte> export_capability_summary() const override {
        return rail_summary(devices_);
    }

    void abort_pending_offer(const TransferPeerKey& remote) override {
        std::lock_guard lock(mu_);
        pending_.erase(remote);
    }

    void prepare_pools(int device, PdStagingPool* pool) override {
        for (auto& port : select_rdma_ports(cfg_, device))
            if (auto dev = open_rail_dev(port)) devices_.push_back(std::move(dev));
        if (devices_.empty()) return;
        device_    = device;
        pool_      = pool;
        auto slots = cfg_.rdma_ctrl_srq_slots;
        if (!slots) slots = device_memory_snapshot(device).shared_physical_memory ? 128 : 256;
        if (cfg_.pool_role != model::PdPoolRole::PrefillOnly) {
            tx_ = PinnedRingBuf(tx_count * kCtrlBufBytes);
            for (unsigned i = 0; i < tx_count; ++i) free_tx_.push_back(i);
        }
        if (cfg_.pool_role != model::PdPoolRole::DecodeOnly) {
            require(slots >= devices_.size(), "need one receive buffer per rail");
            rx_ = PinnedRingBuf(slots * kCtrlBufBytes);
        }
        for (std::size_t i = 0; i < devices_.size(); ++i) {
            auto& d = *devices_[i];
            auto& r = *rails_.emplace_back(std::make_unique<Rail>());
            r.pool  = ibv_reg_mr(d.pd, pool->base(), pool->bytes(),
                                 IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            r.data  = ibv_create_cq(d.ctx, 4096, nullptr, nullptr, 0);
            r.ctrl  = ibv_create_cq(d.ctx, 4096, nullptr, nullptr, 0);
            require(r.pool && r.data && r.ctrl, "shared pool MR or CQ creation failed");
            if (tx_.ptr) {
                r.tx = ibv_reg_mr(d.pd, tx_.ptr, tx_.bytes, IBV_ACCESS_LOCAL_WRITE);
                require(r.tx, "TX control registration failed");
                if (d.srq) {
                    r.writes = make_srq(d, data_depth);
                    for (unsigned j = 0; j < data_depth; ++j)
                        require(post_recv(r, false, nullptr, j), "data SRQ post failed");
                }
            }
            if (rx_.ptr) {
                r.rx = ibv_reg_mr(d.pd, rx_.ptr, rx_.bytes, IBV_ACCESS_LOCAL_WRITE);
                require(r.rx, "RX control registration failed");
                if (d.srq) r.controls = make_srq(d, slots);
                // Each outstanding receive must have exclusive ownership of its buffer,
                // including across HCAs sharing the same pinned region.
                for (std::size_t j = i; j < slots; j += devices_.size()) {
                    if (d.srq)
                        require(post_recv(r, true, nullptr, static_cast<unsigned>(j)),
                                "control SRQ post failed");
                    else
                        r.spare.push_back(static_cast<unsigned>(j));
                }
            }
        }
        dispatcher_ = std::thread([this] { dispatch(); });
        for (std::size_t i = 0; i < pool_->lane_count(); ++i)
            workers_.emplace_back([this] { work(); });
    }

    TransferWindowHandle register_arena(MemorySpan span, Hash128 abi) override {
        validate_memory_span(span);
        if (rails_.empty()) throw ArenaUnsupported("rdma_staged: no active RDMA HCAs discovered");
        return {++window_, span, abi};
    }

    void unregister_arena(TransferWindowHandle) noexcept override {}

    std::vector<std::byte> export_endpoint(TransferWindowHandle) const override { return {}; }

private:
    static unsigned psn(unsigned qpn) { return (qpn * 0x9e3779b1U) & 0xffffffU; }

    Endpoint create_link(Peer& peer, unsigned i, unsigned index) {
        auto& d     = *devices_[i];
        auto& r     = *rails_[i];
        auto& l     = *peer.links.emplace_back(std::make_unique<Link>());
        l.rail      = i;
        auto create = [&](bool control, ibv_qp*& qp) {
            ibv_qp_init_attr init{};
            init.send_cq = init.recv_cq = control ? r.ctrl : r.data;
            if (control && peer.server) init.srq = r.controls;
            if (!control && !peer.server) init.srq = r.writes;
            init.qp_type          = IBV_QPT_RC;
            init.cap.max_send_wr  = 512;
            init.cap.max_recv_wr  = control ? 1 : 32;
            init.cap.max_send_sge = init.cap.max_recv_sge = 1;
            if (control) init.cap.max_inline_data = sizeof(StagedCreditMsg);
            qp = ibv_create_qp(d.pd, &init);
            require(qp, "create QP failed");
            transition_qp_init(qp, d.port.port, IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        };
        create(false, l.data);
        create(true, l.ctrl);
        if (!peer.server && !r.writes) {
            for (unsigned j = 0; j < 32; ++j)
                require(post_recv(r, false, l.data, j), "post immediate receive failed");
        }
        return {index,      d.port.network,    r.pool->rkey, l.data->qp_num, l.ctrl->qp_num,
                d.port.lid, d.port.link_layer, d.mtu,        d.port.gid};
    }

    void activate(Link& l, const Endpoint& ep, TransferQoS qos) {
        auto& d      = *devices_[l.rail];
        auto connect = [&](ibv_qp* qp, unsigned number) {
            transition_qp_rtr_rts(qp, d.port.port, d.port.link_layer, d.port.gid_index,
                                  psn(qp->qp_num), std::min(d.mtu, ep.mtu), ep.lid, ep.gid, number,
                                  psn(number),
                                  qos.traffic_class ? qos.traffic_class : cfg_.rdma_traffic_class,
                                  cfg_.rdma_sl, d.max_dest_rd_atom, d.max_init_rd_atom);
        };
        connect(l.data, ep.data);
        connect(l.ctrl, ep.ctrl);
        l.rkey = ep.rkey;
    }

    void publish(Peer& p) {
        for (auto& link : p.links) {
            auto& r                      = *rails_[link->rail];
            r.routes[link->data->qp_num] = &p;
            r.routes[link->ctrl->qp_num] = &p;
        }
    }

    void retire(std::unique_lock<std::mutex>& lock, Peer& p, Clock::time_point deadline) {
        p.failed = true;
        p.error  = "disconnected";
        if (!ready_.wait_until(lock, deadline, [&] { return !p.busy; })) return;
        close(p, lock);
    }
public:
    std::vector<std::byte> prepare_connect_offer(const TransferPeerKey&,
                                                 const TransferPeerKey& remote,
                                                 TransferWindowHandle win, TransferQoS) override {
        require(tx_.ptr, "prefill-only endpoint cannot initiate pulls");
        auto p    = std::make_shared<Peer>();
        p->key    = remote;
        p->window = win;
        BinW w;
        w.pod(kRdmaStagedOfferMagic);
        w.pod(kRdmaWireVersion);
        w.pod(reinterpret_cast<std::uint64_t>(pool_->base()));
        w.pod(static_cast<std::uint32_t>(pool_->size()));
        w.pod(static_cast<std::uint32_t>(pool_->slot_bytes()));
        w.pod(static_cast<std::uint32_t>(rails_.size()));
        for (unsigned i = 0; i < rails_.size(); ++i) w.pod(create_link(*p, i, i));
        std::lock_guard lock(mu_);
        pending_[remote] = std::move(p);
        return std::move(w.buf);
    }

    std::vector<std::byte> accept_peer(const TransferPeerKey&, const TransferPeerKey& remote,
                                       TransferWindowHandle win, std::span<const std::byte> offer,
                                       TransferQoS qos) override {
        require(rx_.ptr, "decode-only endpoint cannot serve pulls");
        BinR rd{offer};
        require(rd.pod<unsigned>() == kRdmaStagedOfferMagic &&
                    rd.pod<unsigned>() == kRdmaWireVersion,
                "invalid offer");
        auto p          = std::make_shared<Peer>();
        p->key          = remote;
        p->server       = true;
        p->window       = win;
        p->remote_addr  = rd.pod<std::uint64_t>();
        p->remote_size  = rd.pod<unsigned>();
        p->remote_bytes = rd.pod<unsigned>();
        auto n          = rd.pod<unsigned>();
        require(n <= kMaxRdmaRails && p->remote_bytes > kChunkHdrBytes, "invalid peer geometry");
        std::vector<Endpoint> endpoints;
        std::vector<RdmaRailMatchEndpoint> eps;
        std::vector<std::size_t> local;
        for (unsigned i = 0; i < n; ++i) {
            auto ep = rd.pod<Endpoint>();
            endpoints.push_back(ep);
            eps.push_back({ep.layer, ep.network});
        }
        for (std::size_t i = 0; i < rails_.size(); ++i) local.push_back(i);
        auto pairs = match_rails(local, devices_, eps);
        require(!pairs.empty(), "no matching rails");
        BinW w;
        w.pod(kRdmaStagedAnswerMagic);
        w.pod(kRdmaWireVersion);
        w.pod(win.window_id);
        w.pod(static_cast<unsigned>(pairs.size()));
        for (auto [i, j] : pairs) {
            w.pod(create_link(*p, static_cast<unsigned>(i), static_cast<unsigned>(j)));
            activate(*p->links.back(), endpoints[j], qos);
        }
        std::unique_lock lock(mu_);
        if (auto it = servers_.find(remote); it != servers_.end()) {
            auto old = it->second;
            retire(lock, *old, deadline());
            require(old->closed && old->drained, "previous reader still live");
        }
        // All requests and credits use the first matched control QP in RC order.
        auto& l = *p->links.front();
        auto& r = *rails_[l.rail];
        if (!r.controls) {
            require(!r.spare.empty(), "no free per-QP control receive");
            require(post_recv(r, true, l.ctrl, r.spare.back()), "post receive failed");
            l.rx = r.spare.back();
            r.spare.pop_back();
        }
        servers_[remote] = p;
        publish(*p);
        return std::move(w.buf);
    }

    void connect_peer(const TransferPeerKey&, const TransferPeerKey& remote,
                      std::span<const std::byte> answer, TransferQoS qos) override {
        Handle p;
        {
            std::lock_guard lock(mu_);
            auto node = pending_.extract(remote);
            require(!node.empty(), "missing offer");
            p = std::move(node.mapped());
        }
        BinR rd{answer};
        require(rd.pod<unsigned>() == kRdmaStagedAnswerMagic &&
                    rd.pod<unsigned>() == kRdmaWireVersion,
                "invalid answer");
        p->remote_window = rd.pod<std::uint64_t>();
        auto n           = rd.pod<unsigned>();
        require(n && n <= p->links.size(), "invalid matched rail count");
        std::vector<std::unique_ptr<Link>> links;
        for (unsigned i = 0; i < n; ++i) {
            auto ep = rd.pod<Endpoint>();
            auto& l = p->links.at(ep.index);
            require(l != nullptr, "duplicate rail");
            activate(*l, ep, qos);
            links.push_back(std::move(l));
        }
        p->links = std::move(links);
        std::unique_lock lock(mu_);
        if (auto it = clients_.find(remote); it != clients_.end()) {
            auto old = it->second;
            retire(lock, *old, deadline());
            require(old->closed, "previous transfer still live");
        }
        clients_[remote] = p;
        publish(*p);
    }

    model::InboundDrainStatus disconnect_inbound(std::uint64_t id, std::uint64_t epoch) override {
        std::unique_lock lock(mu_);
        auto end = deadline();
        std::vector<Handle> victims;
        for (auto& [k, p] : servers_)
            if (k.instance_id == id && k.incarnation_epoch == epoch) victims.push_back(p);
        for (auto& p : victims) {
            retire(lock, *p, end);
            if (!p->closed || !p->drained) return model::InboundDrainStatus::Pending;
            auto it = servers_.find(p->key);
            if (it != servers_.end() && it->second == p) servers_.erase(it);
        }
        return model::InboundDrainStatus::Drained;
    }

    void disconnect_peer(const TransferPeerKey& key, Clock::time_point end) override {
        std::unique_lock lock(mu_);
        pending_.erase(key);
        if (auto it = clients_.find(key); it != clients_.end()) {
            auto p = it->second;
            retire(lock, *p, end);
            it = clients_.find(key);
            if (p->closed && it != clients_.end() && it->second == p) clients_.erase(it);
        }
    }

    bool needs_reconnect(const TransferPeerKey& key) const noexcept override {
        std::lock_guard lock(mu_);
        auto it = clients_.find(key);
        return it == clients_.end() || it->second->failed;
    }

    TransferTicket submit_batch(const TransferPeerKey& key, TransferWindowHandle win,
                                TransferDirection dir, std::span<const TransferOp> ops, TransferQoS,
                                void*) override {
        require(dir == TransferDirection::ReadFromRemote, "only pulls supported");
        for (auto& op : ops)
            require(validate_op_bounds(win.span.bytes, op.dst_offset, op.bytes, op.dst_pitch,
                                       op.height),
                    "invalid destination");
        Job job;
        job.ops.assign(ops.begin(), ops.end());
        job.span = win.span;
        std::lock_guard lock(mu_);
        auto& p = *clients_.at(key);
        require(!p.failed, "peer disconnected");
        TransferTicket ticket{++tickets_};
        job.ticket = ticket;
        p.jobs.push_back(std::move(job));
        schedule(p);
        return ticket;
    }

    int poll_fd() const noexcept override { return -1; }

    void poll_completions(std::vector<CompletedTransfer>& out) override {
        std::lock_guard lock(comp_mu_);
        for (auto& c : completed_) out.push_back(std::move(c));
        completed_.clear();
    }

    void abort_ticket(TransferTicket) noexcept override {}
private:
    Clock::time_point deadline() const {
        return Clock::now() + std::chrono::milliseconds(cfg_.disconnect_deadline_ms);
    }

    void complete(Peer& p, bool ok, bool retired) {
        auto& job = p.jobs.front();
        CompletedTransfer done{
            job.ticket,
            ok,
            retired,
            job.bytes,
            std::chrono::duration<double, std::milli>(Clock::now() - job.start).count(),
            "rdma_staged",
            p.error};
        p.jobs.pop_front();
        std::lock_guard lock(comp_mu_);
        completed_.push_back(std::move(done));
    }

    static bool destroy(ibv_qp*& qp) {
        if (!qp) return true;
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_ERR;
        bool ok       = ibv_modify_qp(qp, &attr, IBV_QP_STATE) == 0;
        if (ibv_destroy_qp(qp) != 0) return false;
        qp = nullptr;
        return ok;
    }

    void close(Peer& p, std::unique_lock<std::mutex>& lock) {
        if (p.closed) return;
        p.busy = true;
        watch_.erase(&p);
        bool data_ok = true, ctrl_ok = true;
        for (auto& l : p.links) {
            auto& r = *rails_[l->rail];
            r.routes.erase(l->data->qp_num);
            r.routes.erase(l->ctrl->qp_num);
        }
        // Keep the peer busy but invisible to CQ dispatch during the hardware
        // fence. No other peer has to wait for destroy_qp to return.
        lock.unlock();
        for (auto& l : p.links) {
            data_ok &= destroy(l->data);
            if (!destroy(l->ctrl)) {
                l->rx.reset();
                ctrl_ok = false;
            }
        }
        lock.lock();
        p.closed = true;
        p.busy   = false;
        ready_.notify_all();
        for (auto& l : p.links)
            if (l->rx) rails_[l->rail]->spare.push_back(*l->rx);
        if (ctrl_ok)
            for (auto i : p.messages) free_tx_.push_back(i);
        if (!p.server) {
            if (data_ok && p.drained)
                pool_->release_remote_peer_slots(p.key);
            else
                pool_->quarantine_remote_peer_slots(p.key);
            bool submitted = p.req.hdr.req_id != 0;
            while (!p.jobs.empty()) {
                complete(p, false, !submitted);
                submitted = false;
            }
        }
        if (data_ok)
            for (auto s : p.posted) pool_->release_slot(s);
    }

    void schedule(Peer& p) {
        if (p.closed || p.busy || p.queued) return;
        p.queued = true;
        queue_.push_back((p.server ? servers_ : clients_).at(p.key));
        ready_.notify_one();
    }

    void fail(Peer& p, std::string error) {
        p.failed = true;
        p.error  = std::move(error);
        schedule(p);
    }

    void consume(Rail& r, bool control, const ibv_wc& wc) {
        auto it = r.routes.find(wc.qp_num);
        if (it == r.routes.end()) return;
        auto& p = *it->second;
        if (wc.status != IBV_WC_SUCCESS) {
            fail(p, ibv_wc_status_str(wc.status));
            return;
        }
        if (wc.opcode == IBV_WC_RECV) {
            auto slot = static_cast<unsigned>(wc.wr_id);
            auto* src = rx_.ptr + slot * kCtrlBufBytes;
            if (wc.byte_len == sizeof(StagedCreditMsg)) {
                StagedCreditMsg msg{};
                std::memcpy(&msg, src, sizeof(msg));
                p.credits.push_back(msg);
            } else
                p.pulls.emplace_back(src, src + wc.byte_len);
            if (!post_recv(r, true, p.links.front()->ctrl, slot)) fail(p, "control repost failed");
            schedule(p);
        } else if (wc.opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
            auto slot = ntohl(wc.imm_data);
            if (slot >= pool_->size())
                fail(p, "invalid immediate slot");
            else
                p.received.push_back(static_cast<Slot>(slot));
            ibv_qp* qp = nullptr;
            if (!r.writes)
                for (auto& l : p.links)
                    if (rails_[l->rail].get() == &r) qp = l->data;
            if (!post_recv(r, false, qp, static_cast<unsigned>(wc.wr_id)))
                fail(p, "data repost failed");
            schedule(p);
        } else if (control) {
            if (wc.wr_id) {
                auto slot = static_cast<unsigned>(wc.wr_id - 1);
                p.messages.erase(slot);
                free_tx_.push_back(slot);
            }
        } else {
            auto slot = static_cast<Slot>(wc.wr_id);
            p.posted.erase(slot);
            pool_->release_slot(slot);
        }
    }

    void dispatch() {
        unsigned delay = 50;
        while (true) {
            bool activity = false, active = false;
            {
                std::lock_guard lock(mu_);
                if (stop_) return;
                for (auto& r : rails_)
                    for (bool ctrl : {true, false}) {
                        ibv_wc wc[64];
                        int n = ibv_poll_cq(ctrl ? r->ctrl : r->data, 64, wc);
                        if (n < 0)
                            for (auto& [_, p] : r->routes) fail(*p, "shared CQ failed");
                        for (int j = 0; j < n; ++j) consume(*r, ctrl, wc[j]);
                        activity |= n > 0;
                    }
                auto now = Clock::now();
                for (auto* p : watch_)
                    if (now >= p->req.deadline) fail(*p, "transfer timeout");
                active = !watch_.empty();
            }
            if (activity || active) {
                delay = 50;
                if (!activity) std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(delay));
                delay = std::min(1000U, delay * 2);
            }
        }
    }

    void send_ctrl(Peer& p, void* ptr, std::size_t bytes, unsigned id) {
        auto& l = *p.links.front();
        ibv_sge sge{reinterpret_cast<std::uint64_t>(ptr), static_cast<unsigned>(bytes),
                    rails_[l.rail]->tx->lkey};
        ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id      = id;
        wr.sg_list    = &sge;
        wr.num_sge    = 1;
        wr.opcode     = IBV_WR_SEND;
        wr.send_flags = IBV_SEND_SIGNALED;
        if (!id) wr.send_flags |= IBV_SEND_INLINE;
        require(!ibv_post_send(l.ctrl, &wr, &bad), "control send failed");
    }

    void write_chunk(Peer& p, Slot local, Slot remote, unsigned len) {
        auto& l = *p.links[p.rr++ % p.links.size()];
        ibv_sge sge{reinterpret_cast<std::uint64_t>(pool_->address(local)), len,
                    rails_[l.rail]->pool->lkey};
        ibv_send_wr wr{}, *bad = nullptr;
        wr.wr_id               = local;
        wr.sg_list             = &sge;
        wr.num_sge             = 1;
        wr.opcode              = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags          = IBV_SEND_SIGNALED;
        wr.imm_data            = htonl(remote);
        wr.wr.rdma.remote_addr = p.remote_addr + std::uint64_t(remote) * p.remote_bytes;
        wr.wr.rdma.rkey        = l.rkey;
        p.posted.insert(local);
        require(!ibv_post_send(l.data, &wr, &bad), "RDMA write failed");
    }

    void start(Peer& p) {
        p.req.deadline = Clock::now() + std::chrono::milliseconds(cfg_.transfer_timeout_ms);
        watch_.insert(&p);
    }

    void parse_pull(Peer& p) {
        auto msg = std::move(p.pulls.front());
        p.pulls.pop_front();
        auto& req = p.req;
        auto& h   = req.hdr;
        require(msg.size() >= sizeof(h), "short pull");
        std::memcpy(&h, msg.data(), sizeof(h));
        require(h.magic == kPullReqMagic && h.initial_slot_count && h.initial_slot_count <= 16 &&
                    h.num_ops <= max_ops &&
                    msg.size() == sizeof(h) + h.num_ops * sizeof(StagedWireOp) &&
                    h.window_id == p.window.window_id &&
                    p.window.kv_abi_fingerprint == Hash128{h.kv_abi_lo, h.kv_abi_hi},
                "invalid pull");
        req.ops.resize(h.num_ops);
        std::memcpy(req.ops.data(), msg.data() + sizeof(h), h.num_ops * sizeof(StagedWireOp));
        req.prefix.push_back(0);
        for (auto& op : req.ops) {
            require(validate_op_bounds(p.window.span.bytes, op.src_offset, op.bytes, op.src_pitch,
                                       op.height),
                    "invalid source extent");
            req.prefix.push_back(req.prefix.back() + op.bytes * op.height);
        }
        require(h.total_bytes && req.prefix.back() == h.total_bytes, "invalid pull length");
        for (unsigned i = 0; i < h.initial_slot_count; ++i) {
            require(h.initial_slots[i] < p.remote_size, "invalid lease");
            req.slots.push_back(h.initial_slots[i]);
        }
        start(p);
    }

    // A worker owns one peer for one burst. Release the scheduler during slot waits
    // and DMA so neither the CQ thread nor a peer in the opposite direction stalls.
    struct Unlock {
        std::unique_lock<std::mutex>& lock;

        explicit Unlock(std::unique_lock<std::mutex>& l) : lock(l) { lock.unlock(); }

        ~Unlock() { lock.lock(); }
    };

    struct Burst {
        Slot slots[2]{};
        unsigned count{};
        PdStagingPool::Lane lane{nullptr, {nullptr}};
        std::size_t len[2]{};
        bool device{};
    };

    void transmit(Peer& p, std::unique_lock<std::mutex>& lock) {
        auto& q = p.req;
        if (!q.hdr.req_id) {
            if (p.pulls.empty()) {
                // Credits crossing the last write belong to an already completed request.
                p.credits.clear();
                return;
            }
            parse_pull(p);
        }
        while (!p.credits.empty()) {
            auto c = p.credits.front();
            p.credits.pop_front();
            if (c.req_id != q.hdr.req_id) continue;
            require(c.magic == kCreditMagic && c.slot_idx < p.remote_size, "invalid credit");
            q.slots.push_back(static_cast<Slot>(c.slot_idx));
        }
        if (q.slots.empty()) return;
        const auto cap =
            std::min<std::size_t>(pool_->slot_bytes(), p.remote_bytes) - kChunkHdrBytes;
        const auto left = q.hdr.total_bytes - q.offset;
        const auto want = std::min<std::size_t>(q.slots.size(), left > cap ? 2 : 1);
        Burst b;
        b.device = is_device_memory(p.window.span.kind);
        {
            Unlock unlock(lock);
            b.count = static_cast<unsigned>(pool_->acquire_slots(
                Direction::Tx, 1, {b.slots, want}, Clock::now() + std::chrono::microseconds(100)));
        }
        if (!b.count) return;
        unsigned sent = 0;
        try {
            {
                Unlock unlock(lock);
                if (b.device) {
                    b.lane = pool_->acquire_lane(q.deadline);
                    require(bool(b.lane), "TX lane timeout");
                }
                for (unsigned i = 0; i < b.count; ++i) {
                    auto* ptr = pool_->address(b.slots[i]);
                    b.len[i]  = std::min(cap, q.hdr.total_bytes - q.offset);
                    StagedChunkHdr h{kChunkMagic,
                                     0,
                                     q.hdr.req_id,
                                     q.offset,
                                     static_cast<unsigned>(b.len[i]),
                                     q.offset + b.len[i] == q.hdr.total_bytes};
                    std::memcpy(ptr, &h, sizeof(h));
                    auto* dma_stream =
                        b.device ? static_cast<cudaStream_t>(b.lane->stream) : nullptr;
                    require(pack_ops_slice(p.window.span, q.ops, q.prefix, q.offset, b.len[i],
                                           ptr + sizeof(h), dma_stream),
                            "D2H failed");
                    if (b.device)
                        require(cudaEventRecord(static_cast<cudaEvent_t>(b.lane->ev[i]),
                                                dma_stream) == cudaSuccess,
                                "TX event failed");
                    q.offset += b.len[i];
                }
            }
            for (; sent < b.count; ++sent) {
                if (b.device) {
                    Unlock unlock(lock);
                    require(cudaEventSynchronize(
                                static_cast<cudaEvent_t>(b.lane->ev[sent])) == cudaSuccess,
                            "TX fence failed");
                }
                write_chunk(p, b.slots[sent], q.slots.front(),
                            static_cast<unsigned>(b.len[sent] + kChunkHdrBytes));
                q.slots.pop_front();
            }
        } catch (...) {
            fence_failure(p, b);
            if (p.drained)
                for (unsigned i = sent; i < b.count; ++i)
                    if (!p.posted.contains(b.slots[i])) pool_->release_slot(b.slots[i]);
            throw;
        }
        if (q.offset == q.hdr.total_bytes) {
            watch_.erase(&p);
            q = {};
        }
    }

    static void fence_failure(Peer& p, Burst& b) {
        if (b.lane &&
            cudaStreamSynchronize(static_cast<cudaStream_t>(b.lane->stream)) != cudaSuccess) {
            p.drained = false;
            b.lane.release();
        }
    }

    void request(Peer& p, std::unique_lock<std::mutex>& lock) {
        auto& job = p.jobs.front();
        auto& q   = p.req;
        auto& h   = q.hdr;
        if (job.pos == job.ops.size()) {
            complete(p, true, true);
            return;
        }
        if (q.prefix.empty()) {
            start(p);
            h.magic     = kPullReqMagic;
            h.window_id = p.remote_window;
            h.kv_abi_lo = p.window.kv_abi_fingerprint.lo;
            h.kv_abi_hi = p.window.kv_abi_fingerprint.hi;
            h.num_ops   = static_cast<unsigned>(std::min(max_ops, job.ops.size() - job.pos));
            q.prefix.push_back(0);
            for (auto& o : std::span(job.ops).subspan(job.pos, h.num_ops)) {
                q.prefix.push_back(q.prefix.back() + o.bytes * o.height);
                q.ops.push_back({o.src_offset, o.bytes, o.src_pitch, o.height});
            }
            h.total_bytes = q.prefix.back();
            if (!h.total_bytes) {
                job.pos += h.num_ops;
                q = {};
                watch_.erase(&p);
                return;
            }
        }
        if (free_tx_.empty()) {
            ready_.wait_for(lock, std::chrono::microseconds(100));
            return;
        }
        {
            Unlock unlock(lock);
            q.leased = pool_->acquire_slots(Direction::Rx, 1, h.initial_slots,
                                            Clock::now() + std::chrono::microseconds(100), p.key);
        }
        if (!q.leased) return;
        if (free_tx_.empty()) {
            pool_->release_remote_peer_slots(p.key);
            return;
        }
        h.initial_slot_count = static_cast<std::uint16_t>(q.leased);
        h.req_id             = ++p.sequence;
        auto id              = free_tx_.back();
        free_tx_.pop_back();
        p.messages.insert(id);
        auto* dst = tx_.ptr + id * kCtrlBufBytes;
        auto len  = q.ops.size() * sizeof(StagedWireOp);
        std::memcpy(dst, &h, sizeof(h));
        std::memcpy(dst + sizeof(h), q.ops.data(), len);
        send_ctrl(p, dst, sizeof(h) + len, id + 1);
    }

    void receive(Peer& p, std::unique_lock<std::mutex>& lock) {
        if (p.jobs.empty()) return;
        auto& q = p.req;
        if (!q.hdr.req_id) {
            request(p, lock);
            return;
        }
        auto& job = p.jobs.front();
        if (p.received.empty()) return;
        Burst b;
        b.device = is_device_memory(job.span.kind);
        try {
            if (b.device) {
                Unlock unlock(lock);
                b.lane = pool_->acquire_lane(q.deadline);
                require(bool(b.lane), "RX lane timeout");
            }
            while (b.count < 2 && !p.received.empty()) {
                unsigned i = b.count++;
                b.slots[i] = p.received.front();
                p.received.pop_front();
                auto* src = pool_->address(b.slots[i]);
                StagedChunkHdr h{};
                std::memcpy(&h, src, sizeof(h));
                require(h.magic == kChunkMagic && !h.status && h.req_id == q.hdr.req_id &&
                            h.payload_bytes <= pool_->slot_bytes() - sizeof(h) &&
                            h.stream_offset <= q.hdr.total_bytes &&
                            h.payload_bytes <= q.hdr.total_bytes - h.stream_offset,
                        "invalid chunk");
                b.len[i] = h.payload_bytes;
                Unlock unlock(lock);
                auto* dma_stream =
                    b.device ? static_cast<cudaStream_t>(b.lane->stream) : nullptr;
                require(unpack_ops_slice(job.span,
                                         std::span(job.ops).subspan(job.pos, q.hdr.num_ops),
                                         q.prefix, h.stream_offset, h.payload_bytes,
                                         src + sizeof(h), dma_stream),
                        "H2D failed");
                if (b.device)
                    require(cudaEventRecord(static_cast<cudaEvent_t>(b.lane->ev[i]),
                                            dma_stream) == cudaSuccess,
                            "RX event failed");
            }
            for (unsigned i = 0; i < b.count; ++i) {
                if (b.device) {
                    Unlock unlock(lock);
                    require(cudaEventSynchronize(static_cast<cudaEvent_t>(b.lane->ev[i])) ==
                                cudaSuccess,
                            "RX fence failed");
                }
                q.offset += b.len[i];
                const auto active = std::max<std::size_t>(1, watch_.size());
                auto target       = std::max<std::size_t>(4, pool_->size() / active);
                if (q.offset == q.hdr.total_bytes ||
                    (q.leased > target && pool_->has_waiters(Direction::Rx))) {
                    --q.leased;
                    pool_->release_slot(b.slots[i]);
                } else {
                    StagedCreditMsg credit{kCreditMagic, b.slots[i], q.hdr.req_id};
                    send_ctrl(p, &credit, sizeof(credit), 0);
                }
            }
        } catch (...) {
            fence_failure(p, b);
            throw;
        }
        if (q.offset == q.hdr.total_bytes) {
            // All stripes have arrived, including out-of-order writes on other rails.
            pool_->release_remote_peer_slots(p.key);
            job.bytes += q.offset;
            job.pos += q.hdr.num_ops;
            watch_.erase(&p);
            q = {};
            if (job.pos == job.ops.size()) complete(p, true, true);
        }
    }

    void work() {
        (void)cudaSetDevice(device_);
        std::unique_lock lock(mu_);
        while (true) {
            ready_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            auto p = std::move(queue_.front());
            queue_.pop_front();
            p->queued = false;
            if (p->closed || p->busy) continue;
            p->busy = true;
            try {
                if (!p->failed) {
                    if (p->server)
                        transmit(*p, lock);
                    else
                        receive(*p, lock);
                }
            } catch (const std::exception& e) { fail(*p, e.what()); }
            p->busy = false;
            if (p->failed)
                close(*p, lock);
            else if (p->server ? (!p->pulls.empty() || !p->credits.empty() || !p->req.slots.empty())
                               : (!p->jobs.empty() && (!p->req.hdr.req_id || !p->received.empty())))
                schedule(*p);
            ready_.notify_all();
        }
    }

    model::PdTransferConfig cfg_{};
    int device_{};
    PdStagingPool* pool_{};
    PinnedRingBuf tx_, rx_;
    std::vector<unsigned> free_tx_;
    std::vector<std::unique_ptr<RailDev>> devices_;
    std::vector<std::unique_ptr<Rail>> rails_;
    std::map<TransferPeerKey, Handle> pending_, clients_, servers_;
    std::deque<Handle> queue_;
    std::set<Peer*> watch_;
    std::uint64_t window_{}, tickets_{};
    mutable std::mutex mu_;
    std::condition_variable ready_;
    bool stop_{};
    std::vector<std::thread> workers_;
    std::thread dispatcher_;
    std::mutex comp_mu_;
    std::vector<CompletedTransfer> completed_;
};

class RdmaGdrTransferPlugin final : public TransferBackendPlugin {
public:
    std::string_view name() const noexcept override { return "rdma_gdr"; }

    int priority_for(const RankWindowDescriptor& /*local*/,
                     const RankWindowDescriptor& /*remote*/) const noexcept override {
        return 80;
    }

    std::unique_ptr<TransferBackend> create() const override {
        return std::make_unique<RdmaGdrTransferBackend>();
    }
};

class RdmaStagedTransferPlugin final : public TransferBackendPlugin {
public:
    std::string_view name() const noexcept override { return "rdma_staged"; }

    int priority_for(const RankWindowDescriptor& /*local*/,
                     const RankWindowDescriptor& /*remote*/) const noexcept override {
        return 70;
    }

    std::unique_ptr<TransferBackend> create() const override {
        return std::make_unique<RdmaStagedTransferBackend>();
    }
};

} // namespace

std::shared_ptr<TransferBackendPlugin> detail::make_rdma_gdr_transfer_plugin() {
    return std::make_shared<RdmaGdrTransferPlugin>();
}

std::shared_ptr<TransferBackendPlugin> detail::make_rdma_staged_transfer_plugin() {
    return std::make_shared<RdmaStagedTransferPlugin>();
}

} // namespace ninfer::comm
