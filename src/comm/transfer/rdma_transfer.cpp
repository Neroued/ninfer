#include "comm/internal_plugins.h"
#include "comm/transfer/rdma_credits.h"
#include "comm/transports/roce_verbs/rdma.h"
#include "ninfer/comm/transfer.h"
#include "ninfer/core/cpu_topology.h"
#include "ninfer/core/log.h"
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
constexpr std::uint32_t kRdmaWireVersion       = 2U;
constexpr std::size_t kMaxRdmaRails            = 8U;
constexpr std::size_t kStagedSlots             = 8U;
constexpr std::size_t kCtrlSlots        = 64U;
constexpr std::size_t kCtrlBufBytes            = 65536U;
constexpr std::size_t kChunkHdrBytes           = 64U;
constexpr std::uint32_t kChunkMagic            = 0x5243484BU; // "RCHK"
constexpr std::uint32_t kPullReqMagic          = 0x5250554CU; // "RPUL"
constexpr std::uint32_t kCreditMagic           = 0x52435244U; // "RCRD"

using RegDmabufMrFn = ibv_mr* (*)(ibv_pd*, std::uint64_t, std::size_t, std::uint64_t, int, int);
// Dynamic CUDA Driver API ABI for DMA-BUF export (avoids compile-time dependency on <cuda.h> /
// CUDA::cuda_driver, keeping compatibility with non-DMA-BUF drivers & peermem stacks).
using CuMemGetHandleForAddressRangeFn = int (*)(void*, std::uint64_t, std::size_t, int,
                                                std::uint64_t);
constexpr int kCuMemRangeHandleTypeDmaBufFd = 0x1;

std::vector<roce::Port> select_rdma_ports(const PdTransferConfig& cfg, int device_id) {
    roce::PortDiscoveryOptions opts{};
    opts.device_id                 = device_id;
    opts.hcas                      = cfg.rdma_hcas;
    opts.forced_gid_index          = cfg.rdma_gid_index;
    opts.allow_infiniband          = true;
    opts.prefer_closest_pcie_tier  = cfg.rdma_hcas.empty();
    auto ports = roce::discover_ports(opts);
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
    rc = ibv_modify_qp(qp, &rts,
                       IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                           IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC);
    if (rc != 0) {
        throw std::runtime_error("ibv_modify_qp(RTS) failed: " + std::string(std::strerror(rc)));
    }
}

void transition_qp_err_and_drain(ibv_qp* qp, ibv_cq* scq, ibv_cq* rcq,
                                 std::chrono::steady_clock::time_point deadline) noexcept {
    if (qp == nullptr) { return; }
    ibv_qp_attr attr{};
    attr.qp_state = IBV_QPS_ERR;
    (void)ibv_modify_qp(qp, &attr, IBV_QP_STATE);
    ibv_wc wcs[32];
    while (std::chrono::steady_clock::now() < deadline) {
        int n1 = (scq != nullptr) ? ibv_poll_cq(scq, 32, wcs) : 0;
        int n2 = (rcq != nullptr) ? ibv_poll_cq(rcq, 32, wcs) : 0;
        if (n1 <= 0 && n2 <= 0) { break; }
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
    ibv_context* ctx               = nullptr;
    ibv_pd* pd                     = nullptr;
    std::uint8_t mtu               = IBV_MTU_4096;
    std::uint8_t max_init_rd_atom  = 16;
    std::uint8_t max_dest_rd_atom  = 16;
    std::size_t max_msg_bytes      = 16U << 20;

    ~RailDev() {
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
        if (dattr.max_qp_init_rd_atom > 0) {
            rd->max_init_rd_atom = static_cast<std::uint8_t>(std::min(16, dattr.max_qp_init_rd_atom));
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

class RdmaGdrTransferBackend final : public TransferBackend {
public:
    RdmaGdrTransferBackend() = default;
    ~RdmaGdrTransferBackend() override { cleanup_all(); }

    std::string_view name() const noexcept override { return "rdma_gdr"; }

    int priority_for(const RankWindowDescriptor& /*local*/,
                     const RankWindowDescriptor& /*remote*/) const noexcept override {
        return 80;
    }

    void configure(const PdTransferConfig& cfg) override {
        std::lock_guard<std::mutex> lock(mu_);
        cfg_ = cfg;
    }

    TransferWindowHandle register_arena(MemorySpan span, Hash128 kv_abi_fingerprint) override {
        validate_memory_span(span);
        std::lock_guard<std::mutex> lock(mu_);
        const int dev_id = is_device_memory(span.kind) ? span.device_id : -1;
        ensure_rails_locked(dev_id);
        if (rails_.empty()) { throw ArenaUnsupported("rdma_gdr: no active RDMA HCAs discovered"); }

        const int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_WRITE;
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
            auto* get_handle = reinterpret_cast<CuMemGetHandleForAddressRangeFn>(
                ::dlsym(RTLD_DEFAULT, "cuMemGetHandleForAddressRange"));
            if (get_handle == nullptr) {
                void* libcuda = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (libcuda != nullptr) {
                    get_handle = reinterpret_cast<CuMemGetHandleForAddressRangeFn>(
                        ::dlsym(libcuda, "cuMemGetHandleForAddressRange"));
                    ::dlclose(libcuda);
                }
            }
            if (get_handle == nullptr) { return -1; }
            int fd       = -1;
            const int rc = get_handle(&fd, reinterpret_cast<std::uint64_t>(span.data), span.bytes,
                                      kCuMemRangeHandleTypeDmaBufFd, 0ULL);
            if (rc == 0 && fd >= 0) {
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
            log::warn("rdma_gdr", "skipping HCA '" + rails_[r]->port.device +
                                      "': ibv_reg_mr failed (errno=" + std::to_string(reg_err) +
                                      ")");
        }

        if (ok_rails == 0U) {
            if (w.dmabuf_fd >= 0) {
                ::close(w.dmabuf_fd);
                w.dmabuf_fd = -1;
            }
            throw ArenaUnsupported(
                "rdma_gdr: MR registration failed on all HCAs (" + last_failures +
                "); use rdma_staged on UMA/non-peermem hosts");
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
            if (std::any_of(peer->pending.begin(), peer->pending.end(), [&](const auto& entry) {
                    return entry.second.window_id == handle.window_id;
                }) && !peer->teardown()) {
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

        auto peer = std::make_unique<PeerConn>();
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
            rq.cq         = ibv_create_cq(rd.ctx, 1024, nullptr, nullptr, 0);
            if (rq.cq == nullptr) { throw std::runtime_error("rdma_gdr: ibv_create_cq failed"); }
            rq.credits = RdmaReadCredits(rq.cq->cqe);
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
                init.cap.max_send_wr  = 512;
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
        auto srv = std::make_unique<PeerConn>();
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
            auto& ldev = *rails_[lidx];
            const auto& rr = rem[ridx];
            const std::uint8_t eff_mtu = std::min(ldev.mtu, rr.mtu);
            RailQps rq{};
            rq.local_rail = lidx;
            rq.cq         = ibv_create_cq(ldev.ctx, 256, nullptr, nullptr, 0);
            if (rq.cq == nullptr) { throw std::runtime_error("rdma_gdr: server ibv_create_cq failed"); }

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
                if (qp == nullptr) { throw std::runtime_error("rdma_gdr: server ibv_create_qp failed"); }
                rq.qps.push_back(qp);
                transition_qp_init(qp, ldev.port.port,
                                   IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_READ |
                                       IBV_ACCESS_REMOTE_WRITE);
                const std::uint32_t psn = (qp->qp_num * 0x9e3779b1U + q + 7U) & 0xFFFFFFU;
                transition_qp_rtr_rts(qp, ldev.port.port, ldev.port.link_layer,
                                      ldev.port.gid_index, psn, eff_mtu, rr.lid, rr.gid,
                                      rr.qpns[q], rr.psns[q], tc, cfg_.rdma_sl,
                                      ldev.max_dest_rd_atom, ldev.max_init_rd_atom);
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
        const std::uint32_t n_pairs   = rd.pod<std::uint32_t>();
        const std::uint32_t qpr       = rd.pod<std::uint32_t>();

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
                                      ldev.port.gid_index, rq.psns.at(q), eff_mtu, srv_lid,
                                      srv_gid, srv_qpn, srv_psn, tc, cfg_.rdma_sl,
                                      ldev.max_dest_rd_atom, ldev.max_init_rd_atom);
            }
            active_rails.push_back(std::move(rq));
        }
        // Destroy any unmatched tentative QPs.
        for (auto& rq : peer->rail_qps) { rq.close(); }
        peer->rail_qps       = std::move(active_rails);
        auto& previous = client_peers_[remote];
        if (previous && !cancel_peer(*previous, "rdma_gdr: connection replaced")) {
            throw std::runtime_error("rdma_gdr: previous client QP still live");
        }
        previous = std::move(peer);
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
        if (auto cit = client_peers_.find(remote); cit != client_peers_.end()) {
            if (cancel_peer(*cit->second, "rdma_gdr: disconnected")) {
                client_peers_.erase(cit);
            }
        }
    }

    bool needs_reconnect(const TransferPeerKey& remote) const noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = client_peers_.find(remote);
        return it == client_peers_.end() || it->second->failed();
    }

    TransferTicket submit_batch(const TransferPeerKey& remote, TransferWindowHandle local_window,
                                TransferDirection dir, std::span<const TransferOp> ops,
                                TransferQoS /*qos*/, void* /*stream_handle*/) override {
        if (dir != TransferDirection::ReadFromRemote) {
            throw std::invalid_argument("rdma_gdr: only ReadFromRemote is supported");
        }
        std::lock_guard<std::mutex> lock(mu_);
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
                std::size_t rem = op.bytes;
                std::size_t off = 0;
                std::size_t max_chunk = 16U << 20;
                for (const auto& rq : peer.rail_qps) {
                    max_chunk = std::min(max_chunk, rails_[rq.local_rail]->max_msg_bytes);
                }
                while (rem > 0U) {
                    const std::size_t chunk = std::min<std::size_t>(rem, max_chunk);
                    segs.push_back(Seg{op.src_offset + r * sp + off, op.dst_offset + r * dp + off,
                                       chunk});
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
        refill(peer, ticket.id, pt, w);
        return ticket;
    }

    int poll_fd() const noexcept override { return -1; }

    void poll_completions(std::vector<CompletedTransfer>& out) override {
        std::lock_guard<std::mutex> lock(mu_);
        const auto now = std::chrono::steady_clock::now();
        ibv_wc wcs[64];
        for (auto& [_, peer] : client_peers_) {
            if (peer->pending.empty()) { continue; }
            if (peer->closing || peer->pending.begin()->second.deadline <= now) {
                cancel_peer(*peer, peer->closing ? "rdma_gdr: connection closed"
                                                 : "rdma_gdr: transfer stall timeout");
                continue;
            }
            bool poll_failed = false;
            for (auto& rq : peer->rail_qps) {
                // Drain what is ready before refilling. This loop is bounded by the
                // reserved CQ credits and never waits for a completion.
                int n;
                do {
                    n = ibv_poll_cq(rq.cq, 64, wcs);
                    for (int i = 0; i < n; ++i) {
                        const auto& wc = wcs[i];
                        rq.credits.release(wc.qp_num);
                        --peer->pending.at(wc.wr_id).outstanding;
                        if (wc.status != IBV_WC_SUCCESS && peer->error.empty()) {
                            peer->error = ibv_wc_status_str(wc.status);
                        }
                    }
                } while (n == 64);
                if (n < 0) {
                    poll_failed = true;
                    break;
                }
            }
            if (poll_failed) {
                cancel_peer(*peer, "rdma_gdr: ibv_poll_cq failed");
                continue;
            }
            // A failed post stops new reads, but accepted work owns its buffers until
            // every completion arrives or the watchdog destroys the connection.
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
            if (cq && ibv_destroy_cq(cq) != 0) { return false; }
            cq = nullptr;
            return true;
        }
        ~RailQps() { close(); }
        RailQps()                          = default;
        RailQps(const RailQps&)            = delete;
        RailQps& operator=(const RailQps&) = delete;
        RailQps(RailQps&& o) noexcept
            : local_rail(o.local_rail),
              cq(o.cq),
              remote_rkey(o.remote_rkey),
              qps(std::move(o.qps)),
              psns(std::move(o.psns)),
              credits(std::move(o.credits)) {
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
        std::uint64_t remote_addr = 0;
        std::size_t remote_bytes  = 0;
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
            rail_qps.clear();
            return true;
        }
    };

    static void refill(PeerConn& peer, std::uint64_t id, PendingTicket& pt, const WindowRec& w) {
        std::size_t blocked = 0;
        while (pt.next < pt.segments.size() && blocked < peer.rail_qps.size()) {
            auto& rq = peer.rail_qps[peer.rr++ % peer.rail_qps.size()];
            const auto slot = rq.credits.acquire();
            if (!slot) {
                ++blocked;
                continue;
            }
            blocked = 0;
            const auto& seg = pt.segments[pt.next];
            ibv_sge sge{};
            sge.addr   = reinterpret_cast<std::uint64_t>(w.span.data + seg.dst_off);
            sge.length = static_cast<std::uint32_t>(seg.bytes);
            sge.lkey   = w.mrs[rq.local_rail]->lkey;

            ibv_send_wr wr{};
            wr.wr_id               = id;
            wr.sg_list             = &sge;
            wr.num_sge             = 1;
            wr.opcode              = IBV_WR_RDMA_READ;
            wr.send_flags          = IBV_SEND_SIGNALED;
            wr.wr.rdma.remote_addr = peer.remote_addr + seg.src_off;
            wr.wr.rdma.rkey        = rq.remote_rkey;
            auto* qp = rq.qps[*slot];
            ibv_send_wr* bad = nullptr;
            if (const int rc = ibv_post_send(qp, &wr, &bad)) {
                rq.credits.release(qp->qp_num);
                peer.error = "rdma_gdr: ibv_post_send failed: " + std::string(std::strerror(rc));
                return;
            }
            ++pt.next;
            ++pt.outstanding;
        }
    }

    void complete(std::uint64_t id, const PendingTicket& pt, const std::string& error) {
        const auto elapsed = std::chrono::steady_clock::now() - pt.start;
        const bool ok = error.empty();
        completed_.push_back(CompletedTransfer{
            {id}, ok, ok, pt.bytes, std::chrono::duration<double, std::milli>(elapsed).count(),
            "rdma_gdr", error});
    }

    bool cancel_peer(PeerConn& peer, const char* reason) {
        if (peer.error.empty()) { peer.error = reason; }
        if (!peer.teardown()) { return false; }
        for (const auto& [id, pt] : peer.pending) { complete(id, pt, peer.error); }
        peer.pending.clear();
        return true;
    }

    void ensure_rails_locked(int device_id) {
        if (!rails_.empty()) { return; }
        const auto ports = select_rdma_ports(cfg_, device_id);
        for (const auto& p : ports) {
            if (auto rd = open_rail_dev(p)) { rails_.push_back(std::move(rd)); }
        }
    }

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
    PdTransferConfig cfg_{};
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
};

struct alignas(8) StagedCreditMsg {
    std::uint32_t magic;
    std::uint32_t slot_idx;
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
        void* p = nullptr;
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
    const bool is_dev = is_device_memory(src_arena.kind);
    std::size_t written = 0;
    auto it = std::upper_bound(prefix.begin(), prefix.end(), slice_begin);
    std::size_t idx = (it == prefix.begin()) ? 0U : static_cast<std::size_t>((it - prefix.begin()) - 1);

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
                            std::memcpy(dst_flat + written + r * row_b,
                                        base + (row + r) * pitch, row_b);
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
    if (is_dev) { return cudaStreamSynchronize(stream) == cudaSuccess; }
    return true;
}

// Order-independent unpack of a contiguous stream slice into destination Arena!
bool unpack_ops_slice(const MemorySpan& dst_arena, std::span<const TransferOp> ops,
                      const std::vector<std::uint64_t>& prefix, std::uint64_t slice_begin,
                      std::size_t slice_len, const std::byte* src_flat, cudaStream_t stream) {
    const bool is_dev = is_device_memory(dst_arena.kind);
    std::size_t consumed = 0;
    auto it = std::upper_bound(prefix.begin(), prefix.end(), slice_begin);
    std::size_t idx = (it == prefix.begin()) ? 0U : static_cast<std::size_t>((it - prefix.begin()) - 1);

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
    if (is_dev) { return cudaStreamSynchronize(stream) == cudaSuccess; }
    return true;
}

class RdmaStagedTransferBackend final : public TransferBackend {
public:
    RdmaStagedTransferBackend() = default;
    ~RdmaStagedTransferBackend() override { cleanup_all(); }

    std::string_view name() const noexcept override { return "rdma_staged"; }

    int priority_for(const RankWindowDescriptor& /*local*/,
                     const RankWindowDescriptor& /*remote*/) const noexcept override {
        return 70;
    }

    void configure(const PdTransferConfig& cfg) override {
        std::lock_guard<std::mutex> lock(mu_);
        cfg_ = cfg;
    }

    TransferWindowHandle register_arena(MemorySpan span, Hash128 kv_abi_fingerprint) override {
        validate_memory_span(span);
        std::lock_guard<std::mutex> lock(mu_);
        ensure_rails_locked(is_device_memory(span.kind) ? span.device_id : -1);
        if (rails_.empty()) {
            throw ArenaUnsupported("rdma_staged: no active RDMA HCAs discovered");
        }
        const std::uint64_t wid = next_window_id_++;
        windows_.emplace(wid, LocalWin{wid, span, kv_abi_fingerprint});
        return TransferWindowHandle{wid, span, kv_abi_fingerprint};
    }

    void unregister_arena(TransferWindowHandle handle) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        windows_.erase(handle.window_id);
    }

    std::vector<std::byte> export_endpoint(TransferWindowHandle /*handle*/) const override {
        return {};
    }

    std::vector<std::byte> prepare_connect_offer(const TransferPeerKey& /*local*/,
                                                 const TransferPeerKey& remote,
                                                 TransferWindowHandle local_window,
                                                 TransferQoS /*qos*/) override {
        std::lock_guard<std::mutex> lock(mu_);
        ensure_rails_locked(is_device_memory(local_window.span.kind) ? local_window.span.device_id : -1);
        if (rails_.empty()) { throw std::runtime_error("rdma_staged: no active RDMA HCAs"); }

        const std::size_t slot_bytes =
            std::max<std::size_t>(1U << 20, (static_cast<std::size_t>(cfg_.staging_ring_mb) << 20) /
                                                kStagedSlots);
        auto st = std::make_shared<ClientPeer>();
        st->remote       = remote;
        st->device_id    = is_device_memory(local_window.span.kind) ? local_window.span.device_id : 0;
        st->slot_bytes   = slot_bytes;
        st->rx_ring      = PinnedRingBuf(slot_bytes * kStagedSlots);
        st->ctrl_send    = PinnedRingBuf(kCtrlBufBytes * kCtrlSlots);
        st->ctrl_recv    = PinnedRingBuf(kCtrlBufBytes * kCtrlSlots);

        BinW w;
        w.pod(kRdmaStagedOfferMagic);
        w.pod(kRdmaWireVersion);
        w.pod(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(st->rx_ring.ptr)));
        w.pod(static_cast<std::uint32_t>(kStagedSlots));
        w.pod(static_cast<std::uint32_t>(slot_bytes));
        w.pod(static_cast<std::uint32_t>(rails_.size()));

        for (std::size_t r = 0; r < rails_.size(); ++r) {
            auto& ldev = *rails_[r];
            StagedRail sr{};
            sr.local_rail = r;
            sr.ring_mr = ibv_reg_mr(ldev.pd, st->rx_ring.ptr, st->rx_ring.bytes,
                                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            if (sr.ring_mr == nullptr) {
                throw std::runtime_error("rdma_staged: ibv_reg_mr(rx_ring) failed");
            }
            sr.data_cq = ibv_create_cq(ldev.ctx, 256, nullptr, nullptr, 0);
            if (sr.data_cq == nullptr) { throw std::runtime_error("rdma_staged: create data_cq"); }
            ibv_qp_init_attr dinit{};
            dinit.send_cq          = sr.data_cq;
            dinit.recv_cq          = sr.data_cq;
            dinit.qp_type          = IBV_QPT_RC;
            dinit.cap.max_send_wr  = 64;
            dinit.cap.max_recv_wr  = 128;
            dinit.cap.max_send_sge = 1;
            dinit.cap.max_recv_sge = 1;
            sr.data_qp             = ibv_create_qp(ldev.pd, &dinit);
            if (sr.data_qp == nullptr) { throw std::runtime_error("rdma_staged: create data_qp"); }
            transition_qp_init(sr.data_qp, ldev.port.port,
                               IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            sr.data_psn = (sr.data_qp->qp_num * 0x9e3779b1U + static_cast<std::uint32_t>(r)) &
                          0xFFFFFFU;

            // Create a control QP on EVERY candidate rail so server can pick any matched rail 0.
            sr.ctrl_send_mr = ibv_reg_mr(ldev.pd, st->ctrl_send.ptr, st->ctrl_send.bytes,
                                         IBV_ACCESS_LOCAL_WRITE);
            sr.ctrl_recv_mr = ibv_reg_mr(ldev.pd, st->ctrl_recv.ptr, st->ctrl_recv.bytes,
                                         IBV_ACCESS_LOCAL_WRITE);
            sr.ctrl_cq      = ibv_create_cq(ldev.ctx, 256, nullptr, nullptr, 0);
            ibv_qp_init_attr cinit{};
            cinit.send_cq             = sr.ctrl_cq;
            cinit.recv_cq             = sr.ctrl_cq;
            cinit.qp_type             = IBV_QPT_RC;
            cinit.cap.max_send_wr     = 128;
            cinit.cap.max_recv_wr     = 128;
            cinit.cap.max_send_sge    = 1;
            cinit.cap.max_recv_sge    = 1;
            cinit.cap.max_inline_data = 64;
            sr.ctrl_qp                = ibv_create_qp(ldev.pd, &cinit);
            if (sr.ctrl_qp == nullptr) { throw std::runtime_error("rdma_staged: create ctrl_qp"); }
            transition_qp_init(sr.ctrl_qp, ldev.port.port, IBV_ACCESS_LOCAL_WRITE);
            sr.ctrl_psn = (sr.ctrl_qp->qp_num * 0x9e3779b1U + 13U) & 0xFFFFFFU;

            w.pod(ldev.port.link_layer);
            w.pod(ldev.port.lid);
            w.pod(ldev.port.network);
            w.pod(ldev.port.gid);
            w.pod(ldev.mtu);
            w.pod(sr.ring_mr->rkey);
            w.pod(sr.data_qp->qp_num);
            w.pod(sr.data_psn);
            w.pod(sr.ctrl_qp->qp_num);
            w.pod(sr.ctrl_psn);
            st->rails.push_back(std::move(sr));
        }

        pending_clients_[remote] = std::move(st);
        return std::move(w.buf);
    }

    std::vector<std::byte> accept_peer(const TransferPeerKey& /*local*/,
                                       const TransferPeerKey& remote,
                                       TransferWindowHandle local_window,
                                       std::span<const std::byte> client_offer,
                                       TransferQoS qos) override {
        BinR rd{client_offer};
        if (rd.pod<std::uint32_t>() != kRdmaStagedOfferMagic ||
            rd.pod<std::uint32_t>() != kRdmaWireVersion) {
            throw std::invalid_argument("rdma_staged::accept_peer: invalid offer magic");
        }
        const std::uint64_t cli_ring_addr  = rd.pod<std::uint64_t>();
        const std::uint32_t cli_slots      = rd.pod<std::uint32_t>();
        const std::uint32_t cli_slot_bytes = rd.pod<std::uint32_t>();
        const std::uint32_t cli_nrails     = rd.pod<std::uint32_t>();

        struct CliRail {
            std::uint8_t link_layer = IBV_LINK_LAYER_ETHERNET;
            std::uint16_t lid       = 0;
            std::uint32_t net       = 0;
            std::array<std::byte, 16> gid{};
            std::uint8_t mtu       = IBV_MTU_4096;
            std::uint32_t rkey     = 0;
            std::uint32_t data_qpn = 0;
            std::uint32_t data_psn = 0;
            std::uint32_t ctrl_qpn = 0;
            std::uint32_t ctrl_psn = 0;
        };
        std::vector<CliRail> cr(cli_nrails);
        std::vector<RdmaRailMatchEndpoint> rem_eps;
        rem_eps.reserve(cli_nrails);
        for (std::uint32_t i = 0; i < cli_nrails; ++i) {
            cr[i].link_layer = rd.pod<std::uint8_t>();
            cr[i].lid        = rd.pod<std::uint16_t>();
            cr[i].net        = rd.pod<std::uint32_t>();
            cr[i].gid        = rd.pod<std::array<std::byte, 16>>();
            cr[i].mtu        = rd.pod<std::uint8_t>();
            cr[i].rkey       = rd.pod<std::uint32_t>();
            cr[i].data_qpn   = rd.pod<std::uint32_t>();
            cr[i].data_psn   = rd.pod<std::uint32_t>();
            cr[i].ctrl_qpn   = rd.pod<std::uint32_t>();
            cr[i].ctrl_psn   = rd.pod<std::uint32_t>();
            rem_eps.push_back(RdmaRailMatchEndpoint{cr[i].link_layer, cr[i].net});
        }

        std::unique_lock lock(mu_);
        if (!drain_servers(lock, [&](const auto& key) { return key == remote; })) {
            throw std::runtime_error("rdma_staged: previous inbound reader still live");
        }
        auto wit = windows_.find(local_window.window_id);
        if (wit == windows_.end()) {
            throw std::invalid_argument("rdma_staged::accept_peer: unknown local window");
        }
        std::vector<std::size_t> all_local(rails_.size());
        for (std::size_t i = 0; i < rails_.size(); ++i) { all_local[i] = i; }
        const auto pairs = match_rails(all_local, rails_, rem_eps);
        if (pairs.empty()) { throw std::runtime_error("rdma_staged::accept_peer: no matching rails"); }

        auto srv             = std::make_shared<ServerPeer>();
        srv->remote          = remote;
        srv->remote_ring_addr = cli_ring_addr;
        srv->remote_slots    = cli_slots;
        srv->slot_bytes      = cli_slot_bytes;
        srv->tx_ring         = PinnedRingBuf(static_cast<std::size_t>(cli_slot_bytes) * kStagedSlots);
        srv->ctrl_recv       = PinnedRingBuf(kCtrlBufBytes * kCtrlSlots);

        const std::uint8_t tc =
            (qos.traffic_class != 0U) ? qos.traffic_class : cfg_.rdma_traffic_class;

        BinW w;
        w.pod(kRdmaStagedAnswerMagic);
        w.pod(kRdmaWireVersion);
        w.pod(wit->second.id);
        w.pod(wit->second.kv_abi.lo);
        w.pod(wit->second.kv_abi.hi);
        w.pod(static_cast<std::uint32_t>(pairs.size()));

        for (std::size_t pi = 0; pi < pairs.size(); ++pi) {
            const auto [lidx, ridx]    = pairs[pi];
            auto& ldev                 = *rails_[lidx];
            const auto& rr             = cr[ridx];
            const std::uint8_t eff_mtu = std::min(ldev.mtu, rr.mtu);

            StagedRail sr{};
            sr.local_rail  = lidx;
            sr.remote_rkey = rr.rkey;
            sr.ring_mr     = ibv_reg_mr(ldev.pd, srv->tx_ring.ptr, srv->tx_ring.bytes,
                                        IBV_ACCESS_LOCAL_WRITE);
            sr.data_cq     = ibv_create_cq(ldev.ctx, 256, nullptr, nullptr, 0);
            ibv_qp_init_attr dinit{};
            dinit.send_cq          = sr.data_cq;
            dinit.recv_cq          = sr.data_cq;
            dinit.qp_type          = IBV_QPT_RC;
            dinit.cap.max_send_wr  = 128;
            dinit.cap.max_recv_wr  = 16;
            dinit.cap.max_send_sge = 1;
            dinit.cap.max_recv_sge = 1;
            sr.data_qp             = ibv_create_qp(ldev.pd, &dinit);
            transition_qp_init(sr.data_qp, ldev.port.port, IBV_ACCESS_LOCAL_WRITE);
            sr.data_psn = (sr.data_qp->qp_num * 0x9e3779b1U + 29U) & 0xFFFFFFU;
            transition_qp_rtr_rts(sr.data_qp, ldev.port.port, ldev.port.link_layer,
                                  ldev.port.gid_index, sr.data_psn, eff_mtu, rr.lid, rr.gid,
                                  rr.data_qpn, rr.data_psn, tc, cfg_.rdma_sl,
                                  ldev.max_dest_rd_atom, ldev.max_init_rd_atom);

            std::uint32_t ctrl_qpn = 0;
            std::uint32_t ctrl_psn = 0;
            if (pi == 0U) {
                sr.ctrl_recv_mr = ibv_reg_mr(ldev.pd, srv->ctrl_recv.ptr, srv->ctrl_recv.bytes,
                                             IBV_ACCESS_LOCAL_WRITE);
                sr.ctrl_cq      = ibv_create_cq(ldev.ctx, 256, nullptr, nullptr, 0);
                ibv_qp_init_attr cinit{};
                cinit.send_cq          = sr.ctrl_cq;
                cinit.recv_cq          = sr.ctrl_cq;
                cinit.qp_type          = IBV_QPT_RC;
                cinit.cap.max_send_wr  = 32;
                cinit.cap.max_recv_wr  = 128;
                cinit.cap.max_send_sge = 1;
                cinit.cap.max_recv_sge = 1;
                sr.ctrl_qp             = ibv_create_qp(ldev.pd, &cinit);
                transition_qp_init(sr.ctrl_qp, ldev.port.port, IBV_ACCESS_LOCAL_WRITE);
                ctrl_qpn    = sr.ctrl_qp->qp_num;
                ctrl_psn    = (ctrl_qpn * 0x9e3779b1U + 41U) & 0xFFFFFFU;
                sr.ctrl_psn = ctrl_psn;
                // Pre-post control recvs BEFORE moving to RTR so first client SEND never hits RNR!
                for (std::size_t s = 0; s < kCtrlSlots; ++s) {
                    post_ctrl_recv(sr.ctrl_qp, sr.ctrl_recv_mr, srv->ctrl_recv.ptr, s);
                }
                transition_qp_rtr_rts(sr.ctrl_qp, ldev.port.port, ldev.port.link_layer,
                                      ldev.port.gid_index, sr.ctrl_psn, eff_mtu, rr.lid, rr.gid,
                                      rr.ctrl_qpn, rr.ctrl_psn, tc, cfg_.rdma_sl,
                                      ldev.max_dest_rd_atom, ldev.max_init_rd_atom);
            }

            w.pod(static_cast<std::uint32_t>(ridx));
            w.pod(ldev.port.lid);
            w.pod(ldev.port.gid);
            w.pod(eff_mtu);
            w.pod(sr.data_qp->qp_num);
            w.pod(sr.data_psn);
            w.pod(ctrl_qpn);
            w.pod(ctrl_psn);
            srv->rails.push_back(std::move(sr));
        }

        server_peers_.emplace(remote, srv);
        try {
            srv->worker = std::thread([this, srv] {
                cudaStream_t stream = nullptr;
                bool drained = true;
                try {
                    server_worker_loop(srv, stream);
                } catch (...) { drained = false; }
                if (stream) {
                    if (cudaStreamSynchronize(stream) != cudaSuccess) { drained = false; }
                    (void)cudaStreamDestroy(stream);
                }
                std::lock_guard guard(mu_);
                srv->drained = drained;
                srv->exited = true;
                server_cv_.notify_all();
            });
        } catch (...) {
            server_peers_.erase(remote);
            throw;
        }
        return std::move(w.buf);
    }

    void connect_peer(const TransferPeerKey& /*local*/, const TransferPeerKey& remote,
                      std::span<const std::byte> remote_endpoint, TransferQoS qos) override {
        BinR rd{remote_endpoint};
        if (rd.pod<std::uint32_t>() != kRdmaStagedAnswerMagic ||
            rd.pod<std::uint32_t>() != kRdmaWireVersion) {
            throw std::invalid_argument("rdma_staged::connect_peer: invalid answer magic");
        }
        const std::uint64_t rem_wid = rd.pod<std::uint64_t>();
        const Hash128 rem_abi{rd.pod<std::uint64_t>(), rd.pod<std::uint64_t>()};
        const std::uint32_t n_pairs = rd.pod<std::uint32_t>();

        std::lock_guard<std::mutex> lock(mu_);
        auto pit = pending_clients_.find(remote);
        if (pit == pending_clients_.end()) {
            throw std::runtime_error("rdma_staged::connect_peer: missing pending client offer");
        }
        auto cli = std::move(pit->second);
        pending_clients_.erase(pit);

        cli->remote_window_id = rem_wid;
        cli->remote_abi       = rem_abi;
        const std::uint8_t tc =
            (qos.traffic_class != 0U) ? qos.traffic_class : cfg_.rdma_traffic_class;

        std::vector<StagedRail> active;
        for (std::uint32_t i = 0; i < n_pairs; ++i) {
            const std::uint32_t c_rail   = rd.pod<std::uint32_t>();
            const std::uint16_t srv_lid  = rd.pod<std::uint16_t>();
            const auto srv_gid           = rd.pod<std::array<std::byte, 16>>();
            const std::uint8_t eff_mtu   = rd.pod<std::uint8_t>();
            const std::uint32_t srv_dqpn = rd.pod<std::uint32_t>();
            const std::uint32_t srv_dpsn = rd.pod<std::uint32_t>();
            const std::uint32_t srv_cqpn = rd.pod<std::uint32_t>();
            const std::uint32_t srv_cpsn = rd.pod<std::uint32_t>();

            auto& sr   = cli->rails.at(c_rail);
            auto& ldev = *rails_.at(sr.local_rail);
            // Pre-post 64 0-byte recv WRs on data QP for WRITE_WITH_IMM completions BEFORE RTR!
            for (std::size_t k = 0; k < 64U; ++k) { post_empty_data_recv(sr.data_qp, k); }
            transition_qp_rtr_rts(sr.data_qp, ldev.port.port, ldev.port.link_layer,
                                  ldev.port.gid_index, sr.data_psn, eff_mtu, srv_lid, srv_gid,
                                  srv_dqpn, srv_dpsn, tc, cfg_.rdma_sl, ldev.max_dest_rd_atom,
                                  ldev.max_init_rd_atom);
            if (i == 0U) {
                transition_qp_rtr_rts(sr.ctrl_qp, ldev.port.port, ldev.port.link_layer,
                                      ldev.port.gid_index, sr.ctrl_psn, eff_mtu, srv_lid, srv_gid,
                                      srv_cqpn, srv_cpsn, tc, cfg_.rdma_sl, ldev.max_dest_rd_atom,
                                      ldev.max_init_rd_atom);
            } else {
                sr.close_ctrl();
            }
            active.push_back(std::move(sr));
        }
        for (auto& sr : cli->rails) { sr.close(); }
        cli->rails           = std::move(active);
        cli->worker          = std::thread([this, cli] { client_worker_loop(cli); });
        client_peers_[remote] = std::move(cli);
    }

    model::InboundDrainStatus disconnect_inbound(std::uint64_t instance_id,
                                                 std::uint64_t incarnation_epoch) override {
        std::unique_lock lock(mu_);
        const bool drained = drain_servers(lock, [&](const auto& key) {
            return key.instance_id == instance_id && key.incarnation_epoch == incarnation_epoch;
        });
        return drained ? model::InboundDrainStatus::Drained : model::InboundDrainStatus::Pending;
    }

    void disconnect_peer(const TransferPeerKey& remote,
                         std::chrono::steady_clock::time_point deadline) override {
        std::shared_ptr<ClientPeer> pending;
        std::shared_ptr<ClientPeer> active;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (auto it = pending_clients_.find(remote); it != pending_clients_.end()) {
                pending = std::move(it->second);
                pending_clients_.erase(it);
            }
            if (auto it = client_peers_.find(remote); it != client_peers_.end()) {
                active = std::move(it->second);
                client_peers_.erase(it);
            }
        }
        if (pending) {
            for (auto& r : pending->rails) { r.close(); }
        }
        if (active) { stop_client_peer(active, deadline); }
    }

    bool needs_reconnect(const TransferPeerKey& remote) const noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = client_peers_.find(remote);
        return it == client_peers_.end() || it->second->dead.load(std::memory_order_acquire);
    }

    TransferTicket submit_batch(const TransferPeerKey& remote, TransferWindowHandle local_window,
                                TransferDirection dir, std::span<const TransferOp> ops,
                                TransferQoS /*qos*/, void* /*stream_handle*/) override {
        if (dir != TransferDirection::ReadFromRemote) {
            throw std::invalid_argument("rdma_staged: only ReadFromRemote is supported");
        }
        std::shared_ptr<ClientPeer> peer;
        MemorySpan local_span;
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto wit = windows_.find(local_window.window_id);
            auto pit = client_peers_.find(remote);
            if (wit == windows_.end() || pit == client_peers_.end()) {
                throw std::runtime_error("rdma_staged::submit_batch: window or peer not connected");
            }
            local_span = wit->second.span;
            peer       = pit->second;
        }
        for (const auto& op : ops) {
            if (!validate_op_bounds(local_span.bytes, op.dst_offset, op.bytes, op.dst_pitch,
                                    op.height)) {
                throw std::out_of_range("rdma_staged::submit_batch: dst op out of bounds");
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

    void abort_ticket(TransferTicket /*ticket*/) noexcept override {}

private:
    struct LocalWin {
        std::uint64_t id = 0;
        MemorySpan span{};
        Hash128 kv_abi{};
    };

    struct StagedRail {
        std::size_t local_rail    = 0;
        std::uint32_t remote_rkey = 0;
        ibv_mr* ring_mr           = nullptr;
        ibv_cq* data_cq           = nullptr;
        ibv_qp* data_qp           = nullptr;
        std::uint32_t data_psn    = 0;

        ibv_mr* ctrl_send_mr      = nullptr;
        ibv_mr* ctrl_recv_mr      = nullptr;
        ibv_cq* ctrl_cq           = nullptr;
        ibv_qp* ctrl_qp           = nullptr;
        std::uint32_t ctrl_psn    = 0;

        void close_ctrl() noexcept {
            if (ctrl_qp != nullptr) { ibv_destroy_qp(ctrl_qp); ctrl_qp = nullptr; }
            if (ctrl_cq != nullptr) { ibv_destroy_cq(ctrl_cq); ctrl_cq = nullptr; }
            if (ctrl_send_mr != nullptr) { ibv_dereg_mr(ctrl_send_mr); ctrl_send_mr = nullptr; }
            if (ctrl_recv_mr != nullptr) { ibv_dereg_mr(ctrl_recv_mr); ctrl_recv_mr = nullptr; }
        }
        void close() noexcept {
            close_ctrl();
            if (data_qp != nullptr) { ibv_destroy_qp(data_qp); data_qp = nullptr; }
            if (data_cq != nullptr) { ibv_destroy_cq(data_cq); data_cq = nullptr; }
            if (ring_mr != nullptr) { ibv_dereg_mr(ring_mr); ring_mr = nullptr; }
        }
        ~StagedRail() { close(); }
        StagedRail()                             = default;
        StagedRail(const StagedRail&)            = delete;
        StagedRail& operator=(const StagedRail&) = delete;
        StagedRail(StagedRail&& o) noexcept
            : local_rail(o.local_rail),
              remote_rkey(o.remote_rkey),
              ring_mr(o.ring_mr),
              data_cq(o.data_cq),
              data_qp(o.data_qp),
              data_psn(o.data_psn),
              ctrl_send_mr(o.ctrl_send_mr),
              ctrl_recv_mr(o.ctrl_recv_mr),
              ctrl_cq(o.ctrl_cq),
              ctrl_qp(o.ctrl_qp),
              ctrl_psn(o.ctrl_psn) {
            o.ring_mr = o.ctrl_send_mr = o.ctrl_recv_mr = nullptr;
            o.data_cq = o.ctrl_cq = nullptr;
            o.data_qp = o.ctrl_qp = nullptr;
        }
        StagedRail& operator=(StagedRail&& o) noexcept {
            if (this != &o) {
                close();
                local_rail   = o.local_rail;
                remote_rkey  = o.remote_rkey;
                ring_mr      = o.ring_mr;
                data_cq      = o.data_cq;
                data_qp      = o.data_qp;
                data_psn     = o.data_psn;
                ctrl_send_mr = o.ctrl_send_mr;
                ctrl_recv_mr = o.ctrl_recv_mr;
                ctrl_cq      = o.ctrl_cq;
                ctrl_qp      = o.ctrl_qp;
                ctrl_psn     = o.ctrl_psn;
                o.ring_mr = o.ctrl_send_mr = o.ctrl_recv_mr = nullptr;
                o.data_cq = o.ctrl_cq = nullptr;
                o.data_qp = o.ctrl_qp = nullptr;
            }
            return *this;
        }
    };

    struct ClientJob {
        TransferTicket ticket{};
        MemorySpan local_span{};
        std::vector<TransferOp> ops;
    };

    struct ClientPeer {
        TransferPeerKey remote{};
        int device_id                  = 0;
        std::uint64_t remote_window_id = 0;
        Hash128 remote_abi{};
        std::size_t slot_bytes         = 4U << 20;
        PinnedRingBuf rx_ring;
        PinnedRingBuf ctrl_send;
        PinnedRingBuf ctrl_recv;
        std::vector<StagedRail> rails;
        std::atomic<bool> stop{false};
        std::atomic<bool> dead{false};
        std::mutex q_mu;
        std::condition_variable q_cv;
        std::deque<ClientJob> queue;
        std::thread worker;
    };

    struct ServerPeer {
        TransferPeerKey remote{};
        std::uint64_t remote_ring_addr = 0;
        std::uint32_t remote_slots     = kStagedSlots;
        std::size_t slot_bytes         = 4U << 20;
        PinnedRingBuf tx_ring;
        PinnedRingBuf ctrl_recv;
        std::vector<StagedRail> rails;
        std::atomic<bool> stop{false};
        bool exited = false;
        bool drained = false;
        std::thread worker;
    };

    static void post_ctrl_recv(ibv_qp* qp, ibv_mr* mr, std::byte* base, std::size_t slot) {
        ibv_sge sge{};
        sge.addr   = reinterpret_cast<std::uint64_t>(base + slot * kCtrlBufBytes);
        sge.length = static_cast<std::uint32_t>(kCtrlBufBytes);
        sge.lkey   = mr->lkey;
        ibv_recv_wr wr{};
        wr.wr_id   = slot;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        ibv_recv_wr* bad = nullptr;
        (void)ibv_post_recv(qp, &wr, &bad);
    }

    static void post_empty_data_recv(ibv_qp* qp, std::uint64_t wr_id) {
        ibv_recv_wr wr{};
        wr.wr_id   = wr_id;
        wr.sg_list = nullptr;
        wr.num_sge = 0;
        ibv_recv_wr* bad = nullptr;
        (void)ibv_post_recv(qp, &wr, &bad);
    }

    void server_worker_loop(const std::shared_ptr<ServerPeer>& srv, cudaStream_t& st) {
        auto& ctrl_rail = srv->rails[0];
        int cur_dev     = -1;

        std::deque<std::uint32_t> free_remote_slots;
        for (std::uint32_t s = 0; s < srv->remote_slots; ++s) { free_remote_slots.push_back(s); }

        std::array<bool, kStagedSlots> local_slot_busy{};
        std::size_t local_rr = 0;

        auto poll_data_send_cqs = [&]() -> bool {
            ibv_wc wcs[32];
            for (auto& r : srv->rails) {
                const int n = ibv_poll_cq(r.data_cq, 32, wcs);
                if (n < 0) {
                    log::warn("rdma_staged", "server ibv_poll_cq(data_cq) returned < 0");
                    return false;
                }
                for (int i = 0; i < n; ++i) {
                    if (wcs[i].status != IBV_WC_SUCCESS) {
                        log::warn("rdma_staged", std::string("server data WC error: ") +
                                                     ibv_wc_status_str(wcs[i].status));
                        return false;
                    }
                    const std::size_t done_slot = static_cast<std::size_t>(wcs[i].wr_id);
                    if (done_slot < kStagedSlots) { local_slot_busy[done_slot] = false; }
                }
            }
            return true;
        };

        auto drain_ctrl_credits = [&](std::vector<std::vector<std::byte>>& deferred_pulls) -> bool {
            ibv_wc wcs[32];
            const int n = ibv_poll_cq(ctrl_rail.ctrl_cq, 32, wcs);
            if (n < 0) {
                log::warn("rdma_staged", "server ibv_poll_cq(ctrl_cq) returned < 0");
                return false;
            }
            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    log::warn("rdma_staged", std::string("server ctrl WC error: ") +
                                                 ibv_wc_status_str(wcs[i].status));
                    return false;
                }
                const std::size_t slot = static_cast<std::size_t>(wcs[i].wr_id);
                const std::byte* buf   = srv->ctrl_recv.ptr + slot * kCtrlBufBytes;
                std::uint32_t magic    = 0;
                if (wcs[i].byte_len >= 4U) { std::memcpy(&magic, buf, 4U); }
                if (magic == kCreditMagic && wcs[i].byte_len >= sizeof(StagedCreditMsg)) {
                    StagedCreditMsg cm{};
                    std::memcpy(&cm, buf, sizeof(cm));
                    free_remote_slots.push_back(cm.slot_idx);
                } else if (magic == kPullReqMagic) {
                    deferred_pulls.emplace_back(buf, buf + wcs[i].byte_len);
                }
                post_ctrl_recv(ctrl_rail.ctrl_qp, ctrl_rail.ctrl_recv_mr, srv->ctrl_recv.ptr, slot);
            }
            return true;
        };

        std::vector<std::vector<std::byte>> pending_pulls;
        const std::size_t payload_cap = srv->slot_bytes - kChunkHdrBytes;

        while (!srv->stop.load(std::memory_order_acquire)) {
            if (pending_pulls.empty()) {
                if (!drain_ctrl_credits(pending_pulls)) { break; }
                if (pending_pulls.empty()) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                    continue;
                }
            }

            auto raw = std::move(pending_pulls.front());
            pending_pulls.erase(pending_pulls.begin());
            if (raw.size() < sizeof(StagedPullReqHdr)) { continue; }
            StagedPullReqHdr hdr{};
            std::memcpy(&hdr, raw.data(), sizeof(hdr));
            if (hdr.magic != kPullReqMagic ||
                raw.size() < sizeof(hdr) + hdr.num_ops * sizeof(StagedWireOp)) {
                continue;
            }
            std::vector<StagedWireOp> ops(hdr.num_ops);
            if (hdr.num_ops > 0U) {
                std::memcpy(ops.data(), raw.data() + sizeof(hdr),
                            hdr.num_ops * sizeof(StagedWireOp));
            }

            MemorySpan span{};
            bool valid = false;
            {
                std::lock_guard<std::mutex> lock(mu_);
                auto it = windows_.find(hdr.window_id);
                if (it != windows_.end() && it->second.kv_abi.lo == hdr.kv_abi_lo &&
                    it->second.kv_abi.hi == hdr.kv_abi_hi) {
                    span  = it->second.span;
                    valid = true;
                }
            }

            std::vector<std::uint64_t> prefix(ops.size() + 1U, 0U);
            if (valid) {
                for (std::size_t i = 0; i < ops.size(); ++i) {
                    if (!validate_op_bounds(span.bytes, ops[i].src_offset,
                                            static_cast<std::size_t>(ops[i].bytes),
                                            static_cast<std::size_t>(ops[i].src_pitch),
                                            static_cast<std::size_t>(ops[i].height))) {
                        valid = false;
                        break;
                    }
                    prefix[i + 1U] = prefix[i] + ops[i].bytes * ops[i].height;
                }
            }
            if (valid && prefix.back() != hdr.total_bytes) { valid = false; }

            if (valid && is_device_memory(span.kind) && cur_dev != span.device_id) {
                if (st) {
                    if (cudaStreamSynchronize(st) != cudaSuccess) {
                        throw std::runtime_error("rdma_staged: source stream drain failed");
                    }
                    (void)cudaStreamDestroy(st);
                    st = nullptr;
                }
                if (cudaSetDevice(span.device_id) != cudaSuccess ||
                    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
                    valid = false;
                } else {
                    cur_dev = span.device_id;
                }
            }

            const auto deadline = std::chrono::steady_clock::now() +
                                  std::chrono::milliseconds(cfg_.transfer_timeout_ms);
            std::uint64_t stream_off = 0;
            std::size_t chunk_idx    = 0;
            const std::uint64_t tot  = valid ? hdr.total_bytes : 0U;

            bool ok = true;
            do {
                if (srv->stop.load(std::memory_order_acquire)) { break; }
                const std::size_t clen =
                    valid ? static_cast<std::size_t>(std::min<std::uint64_t>(tot - stream_off,
                                                                             payload_cap))
                          : 0U;
                const bool is_last = (!valid) || (stream_off + clen >= tot);

                // Always keep ctrl RQ topped up & harvest completed TX slots on every chunk!
                if (!drain_ctrl_credits(pending_pulls) || !poll_data_send_cqs()) {
                    ok = false;
                    break;
                }
                // Acquire local TX slot (wait until previous RDMA WRITE from this exact slot completed).
                const std::size_t lslot = (local_rr++) % kStagedSlots;
                while (local_slot_busy[lslot]) {
                    if (srv->stop.load(std::memory_order_acquire) ||
                        std::chrono::steady_clock::now() >= deadline ||
                        !drain_ctrl_credits(pending_pulls) || !poll_data_send_cqs()) {
                        ok = false;
                        break;
                    }
                    std::this_thread::yield();
                }
                if (!ok) { break; }

                // Wait for remote RX slot credit from client.
                while (free_remote_slots.empty()) {
                    if (srv->stop.load(std::memory_order_acquire) ||
                        std::chrono::steady_clock::now() >= deadline ||
                        !drain_ctrl_credits(pending_pulls) || !poll_data_send_cqs()) {
                        ok = false;
                        break;
                    }
                    std::this_thread::yield();
                }
                if (!ok) { break; }
                const std::uint32_t rslot = free_remote_slots.front();
                free_remote_slots.pop_front();

                std::byte* slot_ptr = srv->tx_ring.ptr + lslot * srv->slot_bytes;
                if (valid && clen > 0U) {
                    if (!pack_ops_slice(span, ops, prefix, stream_off, clen,
                                        slot_ptr + kChunkHdrBytes, st)) {
                        valid = false;
                    }
                }
                StagedChunkHdr ch{};
                ch.magic         = kChunkMagic;
                ch.status        = valid ? 0U : 1U;
                ch.req_id        = hdr.req_id;
                ch.stream_offset = stream_off;
                ch.payload_bytes = valid ? static_cast<std::uint32_t>(clen) : 0U;
                ch.is_last       = is_last ? 1U : 0U;
                std::memcpy(slot_ptr, &ch, sizeof(ch));

                // Dual-rail round-robin chunk striping via IBV_WR_RDMA_WRITE_WITH_IMM!
                auto& d_rail           = srv->rails[(chunk_idx++) % srv->rails.size()];
                local_slot_busy[lslot] = true;

                ibv_sge sge{};
                sge.addr   = reinterpret_cast<std::uint64_t>(slot_ptr);
                sge.length = static_cast<std::uint32_t>(kChunkHdrBytes + ch.payload_bytes);
                sge.lkey   = d_rail.ring_mr->lkey;

                ibv_send_wr wr{};
                wr.wr_id               = static_cast<std::uint64_t>(lslot);
                wr.sg_list             = &sge;
                wr.num_sge             = 1;
                wr.opcode              = IBV_WR_RDMA_WRITE_WITH_IMM;
                wr.send_flags          = IBV_SEND_SIGNALED;
                wr.imm_data            = htonl(rslot);
                wr.wr.rdma.remote_addr =
                    srv->remote_ring_addr + static_cast<std::uint64_t>(rslot) * srv->slot_bytes;
                wr.wr.rdma.rkey = d_rail.remote_rkey;

                ibv_send_wr* bad = nullptr;
                if (ibv_post_send(d_rail.data_qp, &wr, &bad) != 0) {
                    ok = false;
                    break;
                }
                (void)poll_data_send_cqs();
                stream_off += clen;
                if (is_last) { break; }
            } while (ok);
            if (!ok) { break; }
        }
    }

    void client_worker_loop(const std::shared_ptr<ClientPeer>& cli) {
        auto& ctrl_rail  = cli->rails[0];
        int cur_dev      = -1;
        cudaStream_t st  = nullptr;
        auto cleanup_cuda = [&]() {
            if (st != nullptr) {
                (void)cudaStreamDestroy(st);
                st = nullptr;
            }
        };

        std::size_t ctrl_tx_slot = 0;
        std::uint64_t next_req   = 1;

        auto post_ctrl_send_sync = [&](const void* data, std::size_t len,
                                       std::chrono::steady_clock::time_point deadline) -> bool {
            const std::size_t s = (ctrl_tx_slot++) % kCtrlSlots;
            std::byte* dst      = cli->ctrl_send.ptr + s * kCtrlBufBytes;
            std::memcpy(dst, data, len);

            ibv_sge sge{};
            sge.addr   = reinterpret_cast<std::uint64_t>(dst);
            sge.length = static_cast<std::uint32_t>(len);
            sge.lkey   = ctrl_rail.ctrl_send_mr->lkey;

            ibv_send_wr wr{};
            wr.wr_id      = s + 1U;
            wr.sg_list    = &sge;
            wr.num_sge    = 1;
            wr.opcode     = IBV_WR_SEND;
            wr.send_flags = static_cast<unsigned int>(IBV_SEND_SIGNALED) | ((len <= 64U) ? static_cast<unsigned int>(IBV_SEND_INLINE) : 0U);
            ibv_send_wr* bad = nullptr;
            if (ibv_post_send(ctrl_rail.ctrl_qp, &wr, &bad) != 0) { return false; }

            ibv_wc wc{};
            while (std::chrono::steady_clock::now() < deadline &&
                   !cli->stop.load(std::memory_order_acquire)) {
                const int n = ibv_poll_cq(ctrl_rail.ctrl_cq, 1, &wc);
                if (n > 0) { return wc.status == IBV_WC_SUCCESS; }
                if (n < 0) { return false; }
            }
            return false;
        };

        while (true) {
            ClientJob job;
            {
                std::unique_lock<std::mutex> lock(cli->q_mu);
                cli->q_cv.wait(lock, [&] {
                    return cli->stop.load(std::memory_order_acquire) || !cli->queue.empty();
                });
                if (cli->queue.empty()) { break; }
                job = std::move(cli->queue.front());
                cli->queue.pop_front();
            }

            const auto t0       = std::chrono::steady_clock::now();
            const auto deadline = t0 + std::chrono::milliseconds(cfg_.transfer_timeout_ms);
            CompletedTransfer comp{};
            comp.ticket  = job.ticket;
            comp.backend = "rdma_staged";

            if (cli->stop.load(std::memory_order_acquire) ||
                cli->dead.load(std::memory_order_acquire)) {
                comp.ok             = false;
                comp.remote_retired = true;
                comp.error          = "rdma_staged: peer disconnected";
                push_completion(std::move(comp));
                continue;
            }

            if (is_device_memory(job.local_span.kind) && cur_dev != job.local_span.device_id) {
                cleanup_cuda();
                if (cudaSetDevice(job.local_span.device_id) != cudaSuccess ||
                    cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
                    cli->dead.store(true, std::memory_order_release);
                    comp.ok             = false;
                    comp.remote_retired = true;
                    comp.error          = "rdma_staged: cudaStreamCreate failed";
                    push_completion(std::move(comp));
                    continue;
                }
                cur_dev = job.local_span.device_id;
            }

            // Split into sub-batches fitting inside kCtrlBufBytes (holds ~2000 ops per sub-batch).
            const std::size_t max_ops_per_msg =
                (kCtrlBufBytes - sizeof(StagedPullReqHdr)) / sizeof(StagedWireOp);
            bool ok                 = true;
            std::size_t total_bytes = 0;

            std::size_t op_pos = 0;
            while (op_pos < job.ops.size() && ok) {
                const std::size_t cnt = std::min(job.ops.size() - op_pos, max_ops_per_msg);
                const std::span<const TransferOp> sub(job.ops.data() + op_pos, cnt);
                std::vector<std::uint64_t> prefix(cnt + 1U, 0U);
                for (std::size_t i = 0; i < cnt; ++i) {
                    prefix[i + 1U] = prefix[i] + sub[i].bytes * sub[i].height;
                }
                const std::uint64_t sub_bytes = prefix.back();
                const std::uint64_t req_id    = next_req++;

                std::vector<std::byte> msg(sizeof(StagedPullReqHdr) + cnt * sizeof(StagedWireOp));
                StagedPullReqHdr hdr{};
                hdr.magic       = kPullReqMagic;
                hdr.num_ops     = static_cast<std::uint32_t>(cnt);
                hdr.req_id      = req_id;
                hdr.window_id   = cli->remote_window_id;
                hdr.kv_abi_lo   = cli->remote_abi.lo;
                hdr.kv_abi_hi   = cli->remote_abi.hi;
                hdr.total_bytes = sub_bytes;
                std::memcpy(msg.data(), &hdr, sizeof(hdr));
                for (std::size_t i = 0; i < cnt; ++i) {
                    StagedWireOp wo{sub[i].src_offset, sub[i].bytes, sub[i].src_pitch,
                                    sub[i].height};
                    std::memcpy(msg.data() + sizeof(hdr) + i * sizeof(wo), &wo, sizeof(wo));
                }

                if (!post_ctrl_send_sync(msg.data(), msg.size(), deadline)) {
                    ok = false;
                    break;
                }

                // Receive chunks across ALL rails in any order until sub_bytes received!
                std::uint64_t got_bytes = 0;
                bool saw_empty_last     = false;
                ibv_wc wcs[32];
                while (ok && ((sub_bytes > 0U && got_bytes < sub_bytes) ||
                              (sub_bytes == 0U && !saw_empty_last))) {
                    if (cli->stop.load(std::memory_order_acquire) ||
                        std::chrono::steady_clock::now() >= deadline) {
                        ok = false;
                        break;
                    }
                    bool any = false;
                    for (auto& r : cli->rails) {
                        const int n = ibv_poll_cq(r.data_cq, 32, wcs);
                        if (n < 0) {
                            ok = false;
                            break;
                        }
                        for (int i = 0; i < n; ++i) {
                            any = true;
                            if (wcs[i].status != IBV_WC_SUCCESS ||
                                wcs[i].opcode != IBV_WC_RECV_RDMA_WITH_IMM) {
                                log::warn("rdma_staged", std::string("client data WC error: ") +
                                                             ibv_wc_status_str(wcs[i].status));
                                ok = false;
                                break;
                            }
                            post_empty_data_recv(r.data_qp, wcs[i].wr_id);
                            const std::uint32_t rslot = ntohl(wcs[i].imm_data);
                            if (rslot >= kStagedSlots) {
                                ok = false;
                                break;
                            }
                            const std::byte* sptr = cli->rx_ring.ptr + rslot * cli->slot_bytes;
                            StagedChunkHdr ch{};
                            std::memcpy(&ch, sptr, sizeof(ch));
                            if (ch.magic != kChunkMagic || ch.req_id != req_id ||
                                ch.status != 0U) {
                                ok = false;
                                break;
                            }
                            if (ch.payload_bytes > 0U) {
                                if (!unpack_ops_slice(job.local_span, sub, prefix,
                                                      ch.stream_offset, ch.payload_bytes,
                                                      sptr + kChunkHdrBytes, st)) {
                                    ok = false;
                                    break;
                                }
                                got_bytes += ch.payload_bytes;
                            }
                            if (ch.is_last != 0U && sub_bytes == 0U) { saw_empty_last = true; }
                            // Immediately return slot credit to server!
                            StagedCreditMsg cm{kCreditMagic, rslot};
                            if (!post_ctrl_send_sync(&cm, sizeof(cm), deadline)) {
                                ok = false;
                                break;
                            }
                        }
                        if (!ok) { break; }
                    }
                    if (!any) { std::this_thread::yield(); }
                }
                total_bytes += static_cast<std::size_t>(sub_bytes);
                op_pos += cnt;
            }

            if (!ok) {
                cli->dead.store(true, std::memory_order_release);
                comp.ok             = false;
                comp.remote_retired = false;
                comp.error          = "rdma_staged: transfer error or timeout";
            } else {
                comp.ok             = true;
                comp.remote_retired = true;
                comp.bytes          = total_bytes;
                comp.duration_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
            }
            push_completion(std::move(comp));
        }
        cleanup_cuda();
    }

    void stop_client_peer(const std::shared_ptr<ClientPeer>& cli,
                          std::chrono::steady_clock::time_point deadline) noexcept {
        cli->stop.store(true, std::memory_order_release);
        cli->q_cv.notify_all();
        for (auto& r : cli->rails) {
            transition_qp_err_and_drain(r.data_qp, r.data_cq, r.data_cq, deadline);
            transition_qp_err_and_drain(r.ctrl_qp, r.ctrl_cq, r.ctrl_cq, deadline);
        }
        if (cli->worker.joinable()) { cli->worker.join(); }
        for (auto& r : cli->rails) { r.close(); }
    }

    // Keep timed-out readers discoverable on every retry. Waiting releases mu_ so a
    // worker in the middle of looking up a source window can finish and publish exit.
    template <class Matches>
    bool drain_servers(std::unique_lock<std::mutex>& lock, Matches matches) {
        const auto deadline = std::chrono::steady_clock::now() +
                              std::chrono::milliseconds(cfg_.disconnect_deadline_ms);
        for (const auto& [key, srv] : server_peers_) {
            if (matches(key)) { srv->stop.store(true, std::memory_order_release); }
        }
        if (!server_cv_.wait_until(lock, deadline, [&] {
                for (const auto& [key, srv] : server_peers_) {
                    if (matches(key) && !srv->exited) { return false; }
                }
                return true;
            })) {
            return false;
        }
        for (auto it = server_peers_.begin(); it != server_peers_.end();) {
            if (!matches(it->first)) {
                ++it;
                continue;
            }
            auto& srv = *it->second;
            if (srv.worker.joinable()) { srv.worker.join(); }
            if (!srv.drained) { return false; }
            it = server_peers_.erase(it);
            if (std::chrono::steady_clock::now() >= deadline) { return false; }
        }
        return true;
    }

    void ensure_rails_locked(int device_id) {
        if (!rails_.empty()) { return; }
        const auto ports = select_rdma_ports(cfg_, device_id);
        for (const auto& p : ports) {
            if (auto rd = open_rail_dev(p)) { rails_.push_back(std::move(rd)); }
        }
    }

    void push_completion(CompletedTransfer c) {
        std::lock_guard<std::mutex> lock(comp_mu_);
        completed_.push_back(std::move(c));
    }

    void cleanup_all() noexcept {
        std::vector<std::shared_ptr<ClientPeer>> clis;
        std::vector<std::shared_ptr<ServerPeer>> srvs;
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (auto& [_, p] : pending_clients_) {
                for (auto& r : p->rails) { r.close(); }
            }
            pending_clients_.clear();
            for (auto& [_, p] : client_peers_) { clis.push_back(std::move(p)); }
            client_peers_.clear();
            for (auto& [_, p] : server_peers_) { srvs.push_back(std::move(p)); }
            server_peers_.clear();
        }
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        for (auto& c : clis) { stop_client_peer(c, dl); }
        for (auto& s : srvs) {
            s->stop.store(true, std::memory_order_release);
            if (s->worker.joinable()) { s->worker.join(); }
            for (auto& r : s->rails) { r.close(); }
        }
        std::lock_guard<std::mutex> lock(mu_);
        windows_.clear();
        rails_.clear();
    }

    mutable std::mutex mu_;
    PdTransferConfig cfg_{};
    std::vector<std::unique_ptr<RailDev>> rails_;
    std::uint64_t next_window_id_ = 1;
    std::atomic<std::uint64_t> next_ticket_id_{1};
    std::map<std::uint64_t, LocalWin> windows_;
    std::map<TransferPeerKey, std::shared_ptr<ClientPeer>> pending_clients_;
    std::map<TransferPeerKey, std::shared_ptr<ClientPeer>> client_peers_;
    std::condition_variable server_cv_;
    std::map<TransferPeerKey, std::shared_ptr<ServerPeer>> server_peers_;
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
