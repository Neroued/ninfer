#include "comm/transports/roce_verbs/rdma.h"
#include "comm/transports/window_table.h"

#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <infiniband/verbs.h>
#include <net/if.h>
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <deque>
#include <unordered_map>
#include <vector>

namespace ninfer::comm::roce {
namespace {

std::uint64_t acquire(const Signal& value) noexcept {
    return std::atomic_ref(const_cast<std::uint64_t&>(value.value))
        .load(std::memory_order_acquire);
}

void release(Signal& value, std::uint64_t next) noexcept {
    std::atomic_ref(value.value).store(next, std::memory_order_release);
}

void check_err(int error, const char* op) {
    if (error != 0) {
        throw std::runtime_error(std::string("roce_verbs ") + op + ": " + std::strerror(error));
    }
}

void require_ptr(const void* resource, const char* op) {
    if (resource == nullptr) { check_err(errno ? errno : ENOMEM, op); }
}

struct DeviceList {
    ibv_device** value = nullptr;
    int count          = 0;

    DeviceList() {
        value = ibv_get_device_list(&count);
        require_ptr(value, "ibv_get_device_list");
    }
    ~DeviceList() {
        if (value != nullptr) { ibv_free_device_list(value); }
    }
};

std::vector<std::string> parse_env_hca_allowlist() {
    const char* env = std::getenv("NINFER_ROCE_HCAS");
    if (env == nullptr || *env == '\0') { env = std::getenv("NINFER_COMM_HCA"); }
    if (env == nullptr || *env == '\0') { return {}; }
    std::string_view list(env);
    if (list.starts_with('=')) { list.remove_prefix(1); }
    std::vector<std::string> out;
    while (!list.empty()) {
        const auto comma = list.find(',');
        const auto item  = list.substr(0, comma);
        if (!item.empty()) { out.emplace_back(item); }
        if (comma == std::string_view::npos) { break; }
        list.remove_prefix(comma + 1);
    }
    return out;
}

int resolve_forced_gid_index(int explicit_gid) noexcept {
    if (explicit_gid >= 0) { return explicit_gid; }
    const char* env = std::getenv("NINFER_ROCE_GID_INDEX");
    if (env == nullptr || *env == '\0') { return -1; }
    char* end     = nullptr;
    const long v  = std::strtol(env, &end, 10);
    if (end == env || *end != '\0' || v < 0 || v > 255) { return -1; }
    return static_cast<int>(v);
}

bool is_zero_gid(const ibv_gid& g) noexcept {
    for (std::uint8_t b : g.raw) {
        if (b != 0U) { return false; }
    }
    return true;
}

bool is_ipv4_mapped_gid(const ibv_gid& g) noexcept {
    static constexpr std::array<std::uint8_t, 12> kV4Mapped{
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff};
    return std::memcmp(g.raw, kV4Mapped.data(), 12U) == 0;
}

bool query_roce_v2_gid(ibv_context* ctx, const std::string& dev_name, std::uint8_t port_num,
                       int gid_idx, ibv_gid& out_gid) {
    ibv_gid_entry entry{};
    if (ibv_query_gid_ex(ctx, port_num, static_cast<std::uint32_t>(gid_idx), &entry, 0) == 0) {
        if (entry.gid_type != IBV_GID_TYPE_ROCE_V2 || is_zero_gid(entry.gid)) { return false; }
        out_gid = entry.gid;
        return true;
    }
    if (ibv_query_gid(ctx, port_num, gid_idx, &out_gid) != 0 || is_zero_gid(out_gid)) {
        return false;
    }
    std::ifstream gt("/sys/class/infiniband/" + dev_name + "/ports/" + std::to_string(port_num) +
                     "/gid_attrs/types/" + std::to_string(gid_idx));
    std::string line;
    if (std::getline(gt, line) && line.find("RoCE v2") == std::string::npos) { return false; }
    return true;
}

// Immediate-data tag classes (top 3 bits of 32-bit imm_data in host byte order):
//   0x00000000: Data packet       (bits 24..27 = lane, bits 20..23 = slot)
//   0x20000000: Credit ACK        (bits 24..27 = lane, bits 20..23 = slot)
//   0x40000000: Direct RTS ctrl   (bits 0..23  = seq & 0xFFFFFF)
//   0x60000000: Direct Data Done  (bits 24..27 = rail, bits 0..23 = seq & 0xFFFFFF)
//   0x80000000: Window-Reg ctrl   (bits 0..23  = win_id & 0xFFFFFF)
constexpr std::uint32_t kTagMask       = 0xE0000000U;
constexpr std::uint32_t kTagData       = 0x00000000U;
constexpr std::uint32_t kTagAck        = 0x20000000U;
constexpr std::uint32_t kTagDirectRts  = 0x40000000U;
constexpr std::uint32_t kTagDirectDone = 0x60000000U;
constexpr std::uint32_t kTagWinReg     = 0x80000000U;

struct alignas(64) DirectRtsPacket {
    std::uint64_t sequence    = 0;
    std::uint64_t recv_offset = 0;
    std::uint64_t recv_bytes  = 0;
    std::uint32_t dst_win_id  = 0;
    std::uint32_t pad         = 0;
};
static_assert(sizeof(DirectRtsPacket) == 64);

struct alignas(64) WinRegPacket {
    std::uint32_t win_id       = 0;
    std::uint32_t rail_count   = 0;
    std::uint64_t remote_addr  = 0;
    std::uint64_t bytes        = 0;
    std::uint32_t rkey[kMaxRails]{};
    std::uint32_t zero_copy    = 0;
    std::uint32_t pad          = 0;
};
static_assert(sizeof(WinRegPacket) == 64);

// Dedicated fixed-offset auxiliary control block inside send/receive pinned slabs:
//   [0 .. kMaxSlots * kMaxLanes * 64): standalone ACK packets
//   [ack_end + 0 .. + kDirectSlots * 64): DirectRtsPacket slots
//   [rts_end + 0 .. + 64): WinRegPacket slot
constexpr std::size_t kAckSlotBytes = kHeaderBytes;

struct RemoteQpInfo {
    std::uint32_t qpn = 0;
    std::uint32_t psn = 0;
};

struct RemoteRailInfo {
    std::uint32_t network = 0;
    std::uint32_t mask    = 0;
    std::uint32_t rkey    = 0;
    std::uint8_t mtu      = 0;
    std::uint64_t address = 0;
    std::array<std::byte, 16> gid{};
    std::array<RemoteQpInfo, 2> queues{};
};

struct QueuePair {
    ibv_qp* qp                = nullptr;
    std::uint32_t psn         = 0;
    unsigned inline_bytes     = 0;
    std::uint64_t next_ticket = 0;
    std::atomic<std::uint64_t> completed{0};
    std::atomic<std::uint64_t> queued{0};

    void close() noexcept {
        if (qp != nullptr) {
            ibv_destroy_qp(qp);
            qp = nullptr;
        }
    }

    void post_receives(unsigned count) {
        std::array<ibv_recv_wr, 64> wrs{};
        while (count > 0U) {
            const unsigned n = std::min<unsigned>(count, static_cast<unsigned>(wrs.size()));
            for (unsigned i = 0; i < n; ++i) {
                wrs[i].wr_id = 0;
                wrs[i].next  = (i + 1U < n) ? &wrs[i + 1U] : nullptr;
            }
            ibv_recv_wr* bad = nullptr;
            check_err(ibv_post_recv(qp, wrs.data(), &bad), "ibv_post_recv");
            count -= n;
        }
    }
};

struct Rail {
    Port port;
    ibv_context* context = nullptr;
    ibv_pd* pd           = nullptr;
    ibv_cq* send_cq      = nullptr;
    ibv_cq* receive_cq   = nullptr;
    std::array<QueuePair, 2> queues{}; // queues[0] = data, queues[1] = low-latency control (ACK/RTS/WinReg)
    ibv_mr* send_mr      = nullptr;
    ibv_mr* receive_mr   = nullptr;
    std::uint8_t mtu     = 0;
    RemoteRailInfo remote{};

    ~Rail() { close(); }

    void close() noexcept {
        for (auto& q : queues) { q.close(); }
        if (send_mr != nullptr) { ibv_dereg_mr(send_mr); send_mr = nullptr; }
        if (receive_mr != nullptr) { ibv_dereg_mr(receive_mr); receive_mr = nullptr; }
        if (send_cq != nullptr) { ibv_destroy_cq(send_cq); send_cq = nullptr; }
        if (receive_cq != nullptr) { ibv_destroy_cq(receive_cq); receive_cq = nullptr; }
        if (pd != nullptr) { ibv_dealloc_pd(pd); pd = nullptr; }
        if (context != nullptr) { ibv_close_device(context); context = nullptr; }
    }
};

struct UserWindow {
    std::uint32_t id             = 0;
    const std::byte* host_begin  = nullptr;
    const std::byte* gpu_begin   = nullptr;
    std::size_t bytes            = 0;
    bool zero_copy               = false;
    std::array<ibv_mr*, kMaxRails> mrs{};
    std::uint64_t remote_addr    = 0;
    std::array<std::uint32_t, kMaxRails> remote_rkey{};
};

void deregister_memory(UserWindow& window) noexcept {
    for (auto* mr : window.mrs) {
        if (mr != nullptr) ibv_dereg_mr(mr);
    }
}

// Simple POD serializer/deserializer for endpoint handshake bytes.
class ByteWriter {
public:
    template <class T>
    void write(const T& v) {
        const auto* p = reinterpret_cast<const std::byte*>(&v);
        buf_.insert(buf_.end(), p, p + sizeof(T));
    }
    [[nodiscard]] std::vector<std::byte> take() { return std::move(buf_); }

private:
    std::vector<std::byte> buf_;
};

class ByteReader {
public:
    explicit ByteReader(std::span<const std::byte> data) : data_(data) {}
    template <class T>
    T read() {
        if (pos_ + sizeof(T) > data_.size()) {
            throw std::invalid_argument("roce_verbs endpoint truncated");
        }
        T v{};
        std::memcpy(&v, data_.data() + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    void finish() const {
        if (pos_ != data_.size()) {
            throw std::invalid_argument("roce_verbs endpoint has trailing bytes");
        }
    }

private:
    std::span<const std::byte> data_;
    std::size_t pos_ = 0;
};

struct TxReq {
    ibv_send_wr wr{};
    ibv_sge sge{};
};

} // namespace

std::vector<Port> discover_ports(const PortDiscoveryOptions& opts) {
    DeviceList devices;
    ifaddrs* addresses = nullptr;
    const bool have_ifaddrs = (getifaddrs(&addresses) == 0);
    const std::unique_ptr<ifaddrs, decltype(&freeifaddrs)> addr_guard(
        have_ifaddrs ? addresses : nullptr, freeifaddrs);

    const std::vector<std::string> allowlist =
        !opts.hcas.empty() ? opts.hcas : parse_env_hca_allowlist();
    const int forced_gid = resolve_forced_gid_index(opts.forced_gid_index);

    // Build affinity metadata per discovered ibv device (using L1 GPU fabric probe when available).
    std::vector<RdmaHcaAffinity> fabric_hcas;
    if (opts.device_id >= 0) {
        try {
            fabric_hcas = probe_device_fabric(opts.device_id).rdma_hcas;
        } catch (...) {}
    }

    auto find_affinity = [&](const std::string& dev_name) -> RdmaHcaAffinity {
        for (const auto& h : fabric_hcas) {
            if (h.device_name == dev_name) { return h; }
        }
        RdmaHcaAffinity fallback{};
        fallback.device_name = dev_name;
        fallback.is_bonded   = (dev_name.find("_bond_") != std::string::npos);
        return fallback;
    };

    // First discover all active, GID-valid ports on every HCA (filtering only explicit allowlist
    // and default bonded exclusion), then narrow to the closest active PCIe/NUMA tier!
    // Narrowing AFTER verifying active ports avoids selecting a DOWN local NIC over an ACTIVE one.
    std::vector<Port> candidates;
    for (int d = 0; d < devices.count; ++d) {
        const std::string name = ibv_get_device_name(devices.value[d]);
        const RdmaHcaAffinity aff = find_affinity(name);
        if (!allowlist.empty()) {
            if (std::find(allowlist.begin(), allowlist.end(), name) == allowlist.end()) {
                continue;
            }
        } else if (aff.is_bonded) {
            continue;
        }

        ibv_context* ctx = ibv_open_device(devices.value[d]);
        if (ctx == nullptr) { continue; }
        const std::unique_ptr<ibv_context, decltype(&ibv_close_device)> ctx_guard(ctx,
                                                                                  ibv_close_device);
        ibv_device_attr dev_attr{};
        if (ibv_query_device(ctx, &dev_attr) != 0) { continue; }

        for (std::uint8_t p = 1; p <= dev_attr.phys_port_cnt; ++p) {
            ibv_port_attr pattr{};
            if (ibv_query_port(ctx, p, &pattr) != 0 || pattr.state != IBV_PORT_ACTIVE) {
                continue;
            }

            if (pattr.link_layer == IBV_LINK_LAYER_INFINIBAND) {
                if (!opts.allow_infiniband || pattr.lid == 0U) { continue; }
                const int gidx = (forced_gid >= 0) ? forced_gid : 0;
                ibv_gid gid{};
                if (gidx >= pattr.gid_tbl_len || ibv_query_gid(ctx, p, gidx, &gid) != 0) {
                    continue;
                }
                Port entry{};
                entry.device            = name;
                entry.port              = p;
                entry.link_layer        = IBV_LINK_LAYER_INFINIBAND;
                entry.lid               = pattr.lid;
                entry.gid_index         = static_cast<std::uint32_t>(gidx);
                entry.pcie_common_depth = aff.pcie_common_depth;
                entry.numa_node         = aff.numa_node;
                entry.same_numa         = aff.same_numa;
                entry.is_bonded         = aff.is_bonded;
                std::memcpy(entry.gid.data(), gid.raw, 16U);
                candidates.push_back(std::move(entry));
                continue;
            }

            if (pattr.link_layer != IBV_LINK_LAYER_ETHERNET) { continue; }

            int chosen_gid_idx = -1;
            ibv_gid chosen_gid{};
            if (forced_gid >= 0) {
                if (forced_gid < pattr.gid_tbl_len &&
                    query_roce_v2_gid(ctx, name, p, forced_gid, chosen_gid)) {
                    chosen_gid_idx = forced_gid;
                }
            } else {
                for (int g = 0; g < pattr.gid_tbl_len && g <= 255; ++g) {
                    ibv_gid cand{};
                    if (!query_roce_v2_gid(ctx, name, p, g, cand)) { continue; }
                    if (chosen_gid_idx < 0 || is_ipv4_mapped_gid(cand)) {
                        chosen_gid_idx = g;
                        chosen_gid     = cand;
                    }
                    if (is_ipv4_mapped_gid(cand)) { break; }
                }
            }
            if (chosen_gid_idx < 0) { continue; }

            Port entry{};
            entry.device            = name;
            entry.port              = p;
            entry.link_layer        = IBV_LINK_LAYER_ETHERNET;
            entry.gid_index         = static_cast<std::uint32_t>(chosen_gid_idx);
            entry.pcie_common_depth = aff.pcie_common_depth;
            entry.numa_node         = aff.numa_node;
            entry.same_numa         = aff.same_numa;
            entry.is_bonded         = aff.is_bonded;
            std::memcpy(entry.gid.data(), chosen_gid.raw, 16U);

            if (is_ipv4_mapped_gid(chosen_gid)) {
                std::uint32_t ip_be = 0;
                std::memcpy(&ip_be, chosen_gid.raw + 12, 4U);
                entry.ipv4    = ntohl(ip_be);
                entry.mask    = 0xFFFFFF00U; // Container-safe /24 default when netdev is hidden.
                entry.network = entry.ipv4 & entry.mask;
                if (have_ifaddrs) {
                    for (ifaddrs* cur = addresses; cur != nullptr; cur = cur->ifa_next) {
                        if (cur->ifa_addr == nullptr || cur->ifa_netmask == nullptr ||
                            cur->ifa_addr->sa_family != AF_INET) {
                            continue;
                        }
                        const auto* sin  = reinterpret_cast<const sockaddr_in*>(cur->ifa_addr);
                        const auto* mask = reinterpret_cast<const sockaddr_in*>(cur->ifa_netmask);
                        if (sin->sin_addr.s_addr == ip_be) {
                            entry.mask    = ntohl(mask->sin_addr.s_addr);
                            entry.network = entry.ipv4 & entry.mask;
                            break;
                        }
                    }
                }
            }
            candidates.push_back(std::move(entry));
        }
    }

    if (candidates.empty()) { return candidates; }

    // Apply PCIe/NUMA closest-tier narrowing across ACTIVE ports when no explicit HCA list was given.
    if (allowlist.empty() && opts.prefer_closest_pcie_tier && opts.device_id >= 0) {
        std::vector<RdmaHcaAffinity> active_aff;
        active_aff.reserve(candidates.size());
        for (const auto& c : candidates) {
            active_aff.push_back(RdmaHcaAffinity{c.device, {}, c.numa_node, c.pcie_common_depth,
                                                 c.same_numa, c.is_bonded});
        }
        const auto kept = select_preferred_hca_tier(active_aff, {}, /*prefer_closest_tier=*/true);
        std::vector<Port> narrowed;
        for (const auto& c : candidates) {
            const bool ok = std::any_of(kept.begin(), kept.end(), [&](const RdmaHcaAffinity& h) {
                return h.device_name == c.device;
            });
            if (ok) { narrowed.push_back(c); }
        }
        candidates = std::move(narrowed);
    }

    std::sort(candidates.begin(), candidates.end(), [](const Port& a, const Port& b) {
        return std::tuple(!a.same_numa, -a.pcie_common_depth, a.network, a.device, a.port) <
               std::tuple(!b.same_numa, -b.pcie_common_depth, b.network, b.device, b.port);
    });
    return candidates;
}

struct Link::Impl {
    std::int32_t device_id       = 0;
    model::GroupId group         = 0;
    unsigned rank                = 0;
    unsigned capacity            = 0;
    unsigned slot_count          = 0;
    unsigned allocated_lanes     = 0;
    unsigned lanes               = 0;
    unsigned remote_lanes        = 0;
    unsigned remote_slots        = 0;
    bool direct_enabled          = false;
    bool connected               = false;
    std::size_t packet_bytes     = 0;
    std::size_t slot_stride      = 0;
    std::size_t ack_base_off     = 0;
    std::size_t rts_base_off     = 0;
    std::size_t win_reg_off      = 0;

    PinnedHostBuffer send_buf;
    PinnedHostBuffer recv_buf;
    PinnedHostBuffer ctrl_buf;
    DeviceBuffer state_buf;
    Control* control = nullptr;
    DeviceView view{};

    std::vector<std::unique_ptr<Rail>> rails;

    // Ring TX/RX state (owned strictly by RoceProgressEngine thread once connected).
    std::array<std::uint64_t, kMaxLanes> tx_posted_seq{};
    std::array<std::uint64_t, kMaxLanes> tx_acked_seq{};
    std::array<std::uint64_t, kMaxLanes> rx_acked_sent{};
    std::array<std::chrono::steady_clock::time_point, kMaxLanes> rx_unacked_since{};
    std::array<bool, kMaxLanes> rx_has_unacked{};
    std::array<TxReq, kMaxSlots * kMaxLanes> data_reqs{};
    std::array<TxReq, kMaxLanes> ack_reqs{};
    std::atomic<bool> pending{false};

    // C3 Direct Zero-Copy state (owned strictly by RoceProgressEngine thread).
    std::uint64_t direct_next_seq       = 1;
    bool direct_active                  = false;
    DirectRequest active_direct_req{};
    bool direct_tx_posted               = false;
    bool direct_tx_done                 = false;
    bool direct_rx_done                 = false;
    unsigned direct_rx_rails_mask       = 0;
    std::array<std::uint64_t, kMaxRails> direct_tx_tickets{};
    std::array<DirectRtsPacket, kDirectSlots> remote_rts{};
    std::array<bool, kDirectSlots> remote_rts_valid{};
    TxReq rts_tx_req{};
    std::array<TxReq, kMaxRails * 4> direct_tx_reqs{};

    // C3 Symmetric window registry & control handshake.
    mutable std::mutex win_mu;
    detail::WindowTable<UserWindow> windows;
    std::atomic<std::uint32_t> next_win_id{1};
    // 64-slot ring for race-free back-to-back symmetric register_window() handshakes.
    static constexpr std::uint32_t kWinRegSlots = 64U;
    std::deque<WinRegPacket> win_reg_tx_queue;
    std::atomic<bool> win_reg_tx_pending{false};
    std::array<TxReq, kWinRegSlots> win_reg_tx_reqs{};
    std::unordered_map<std::uint32_t, WinRegPacket> remote_win_regs;

    Impl(std::int32_t dev, model::GroupId gid, unsigned local_rank, unsigned cap_bytes,
         unsigned n_slots, unsigned n_lanes, bool enable_direct, std::span<const Port> ports)
        : device_id(dev), group(gid), rank(local_rank), capacity(cap_bytes), slot_count(n_slots),
          allocated_lanes(n_lanes), lanes(n_lanes), direct_enabled(enable_direct),
          packet_bytes(packet_stride(cap_bytes)), slot_stride(packet_bytes * n_lanes),
          ack_base_off(align_up(std::size_t(n_slots) * slot_stride, 256U)),
          rts_base_off(align_up(ack_base_off + std::size_t(n_lanes) * kAckSlotBytes, 256U)),
          win_reg_off(align_up(rts_base_off + std::size_t(kDirectSlots) * sizeof(DirectRtsPacket), 256U)),
          send_buf(align_up(win_reg_off + std::size_t(kWinRegSlots) * sizeof(WinRegPacket), 4096U)),
          recv_buf(send_buf.size()),
          ctrl_buf(align_up(sizeof(Control), 4096U)),
          state_buf(dev, sizeof(DeviceState)) {
        std::memset(send_buf.data(), 0, send_buf.size());
        std::memset(recv_buf.data(), 0, recv_buf.size());
        std::memset(ctrl_buf.data(), 0, ctrl_buf.size());
        control = new (ctrl_buf.data()) Control{};
        state_buf.fill(0);

        const auto sv = send_buf.mapped_view(dev);
        const auto rv = recv_buf.mapped_view(dev);
        const auto cv = ctrl_buf.mapped_view(dev);
        view = DeviceView{
            static_cast<std::byte*>(const_cast<void*>(sv.device_address)),
            static_cast<const std::byte*>(rv.device_address),
            static_cast<Control*>(const_cast<void*>(cv.device_address)),
            reinterpret_cast<DeviceState*>(state_buf.data()),
            capacity,
            slot_count,
            lanes,
            0,
            packet_bytes,
            slot_stride,
        };

        DeviceList dev_list;
        for (const auto& port : ports) {
            if (rails.size() >= kMaxRails) { break; }
            auto rail  = std::make_unique<Rail>();
            rail->port = port;
            for (int i = 0; i < dev_list.count; ++i) {
                if (port.device == ibv_get_device_name(dev_list.value[i])) {
                    rail->context = ibv_open_device(dev_list.value[i]);
                    break;
                }
            }
            require_ptr(rail->context, "ibv_open_device");
            rail->pd = ibv_alloc_pd(rail->context);
            require_ptr(rail->pd, "ibv_alloc_pd");
            rail->send_cq    = ibv_create_cq(rail->context, 1024, nullptr, nullptr, 0);
            rail->receive_cq = ibv_create_cq(rail->context, 1024, nullptr, nullptr, 0);
            require_ptr(rail->send_cq, "ibv_create_cq(send)");
            require_ptr(rail->receive_cq, "ibv_create_cq(recv)");
            rail->send_mr = ibv_reg_mr(rail->pd, send_buf.data(), send_buf.size(),
                                       IBV_ACCESS_LOCAL_WRITE);
            rail->receive_mr = ibv_reg_mr(rail->pd, recv_buf.data(), recv_buf.size(),
                                          IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            require_ptr(rail->send_mr, "ibv_reg_mr(send)");
            require_ptr(rail->receive_mr, "ibv_reg_mr(recv)");

            ibv_port_attr pattr{};
            check_err(ibv_query_port(rail->context, port.port, &pattr), "ibv_query_port");
            rail->mtu = pattr.active_mtu;

            // Create 2 RC QPs per rail: QP 0 for data, QP 1 for low-latency control (ACK/RTS/WinReg).
            // C4: Request up to 768B inline data (ConnectX-7 grants 828B!) with safe fallback.
            for (unsigned q = 0; q < 2U; ++q) {
                auto& qp = rail->queues[q];
                for (unsigned req_inline : {768U, 512U, 256U, 128U}) {
                    ibv_qp_init_attr init{};
                    init.send_cq             = rail->send_cq;
                    init.recv_cq             = rail->receive_cq;
                    init.qp_type             = IBV_QPT_RC;
                    init.sq_sig_all          = 0;
                    init.cap.max_send_wr     = 512;
                    init.cap.max_recv_wr     = 512;
                    init.cap.max_send_sge    = 1;
                    init.cap.max_recv_sge    = 1;
                    init.cap.max_inline_data = req_inline;
                    qp.qp                    = ibv_create_qp(rail->pd, &init);
                    if (qp.qp != nullptr) {
                        qp.inline_bytes = init.cap.max_inline_data;
                        break;
                    }
                }
                require_ptr(qp.qp, "ibv_create_qp");
                qp.psn = (qp.qp->qp_num * 0x9e3779b1U + rank * 17U + q) & 0xffffffU;

                ibv_qp_attr attr{};
                attr.qp_state        = IBV_QPS_INIT;
                attr.port_num        = port.port;
                attr.pkey_index      = 0;
                attr.qp_access_flags = IBV_ACCESS_REMOTE_WRITE;
                check_err(ibv_modify_qp(qp.qp, &attr,
                                        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT |
                                            IBV_QP_ACCESS_FLAGS),
                          "ibv_modify_qp(INIT)");
            }
            rails.push_back(std::move(rail));
        }

        for (auto& r : data_reqs) {
            r.wr.sg_list = &r.sge;
            r.wr.num_sge = 1;
            r.wr.opcode  = IBV_WR_RDMA_WRITE_WITH_IMM;
        }
        for (auto& r : ack_reqs) {
            r.wr.sg_list = &r.sge;
            r.wr.num_sge = 1;
            r.wr.opcode  = IBV_WR_RDMA_WRITE_WITH_IMM;
        }
        rts_tx_req.wr.sg_list     = &rts_tx_req.sge;
        rts_tx_req.wr.num_sge     = 1;
        rts_tx_req.wr.opcode      = IBV_WR_RDMA_WRITE_WITH_IMM;
        for (auto& r : win_reg_tx_reqs) {
            r.wr.sg_list = &r.sge;
            r.wr.num_sge = 1;
            r.wr.opcode  = IBV_WR_RDMA_WRITE_WITH_IMM;
        }
        for (auto& r : direct_tx_reqs) {
            r.wr.sg_list = &r.sge;
            r.wr.num_sge = 1;
            r.wr.opcode  = IBV_WR_RDMA_WRITE;
        }
    }

    ~Impl() {
        close_all();
    }

    void close_all() noexcept {
        for (auto& rail : rails) {
            for (auto& queue : rail->queues) { queue.close(); }
        }
        windows.clear(deregister_memory);
        rails.clear();
        connected = false;
    }

    std::size_t data_offset(unsigned slot, unsigned lane, bool remote = false) const noexcept {
        const unsigned n = remote ? remote_lanes : allocated_lanes;
        return std::size_t(slot) * (packet_bytes * n) + std::size_t(lane) * packet_bytes;
    }

    std::size_t ack_offset(unsigned lane, bool remote = false) const noexcept {
        const std::size_t base = remote
                                     ? align_up(std::size_t(remote_slots) * packet_bytes * remote_lanes, 256U)
                                     : ack_base_off;
        return base + std::size_t(lane) * kAckSlotBytes;
    }

    std::size_t rts_offset(unsigned slot, bool remote = false) const noexcept {
        const std::size_t base =
            remote ? align_up(ack_offset(remote_lanes, true), 256U) : rts_base_off;
        return base + std::size_t(slot) * sizeof(DirectRtsPacket);
    }

    std::size_t win_reg_offset(std::uint32_t win_id, bool remote = false) const noexcept {
        const std::size_t base = remote ? align_up(rts_offset(kDirectSlots, true), 256U) : win_reg_off;
        return base + std::size_t(win_id & (kWinRegSlots - 1U)) * sizeof(WinRegPacket);
    }

    std::vector<std::byte> serialize_endpoint() const {
        ByteWriter w;
        w.write<std::uint32_t>(capacity);
        w.write<std::uint32_t>(slot_count);
        w.write<std::uint32_t>(allocated_lanes);
        w.write<std::uint32_t>(static_cast<std::uint32_t>(rails.size()));
        for (const auto& r : rails) {
            w.write<std::uint32_t>(r->port.network);
            w.write<std::uint32_t>(r->port.mask);
            w.write<std::uint32_t>(r->receive_mr->rkey);
            w.write<std::uint8_t>(r->mtu);
            w.write<std::uint64_t>(reinterpret_cast<std::uintptr_t>(recv_buf.data()));
            w.write(r->port.gid);
            for (unsigned q = 0; q < 2U; ++q) {
                w.write<std::uint32_t>(r->queues[q].qp->qp_num);
                w.write<std::uint32_t>(r->queues[q].psn);
            }
        }
        return w.take();
    }

    void connect_endpoint(std::span<const std::byte> data) {
        ByteReader rd(data);
        const auto rem_cap   = rd.read<std::uint32_t>();
        const auto rem_slots = rd.read<std::uint32_t>();
        const auto rem_lanes = rd.read<std::uint32_t>();
        const auto rem_rails = rd.read<std::uint32_t>();
        if (rem_cap != capacity || rem_slots != slot_count) {
            throw std::invalid_argument("roce_verbs remote capacity/slot mismatch");
        }
        std::vector<RemoteRailInfo> remotes(rem_rails);
        for (unsigned i = 0; i < rem_rails; ++i) {
            remotes[i].network = rd.read<std::uint32_t>();
            remotes[i].mask    = rd.read<std::uint32_t>();
            remotes[i].rkey    = rd.read<std::uint32_t>();
            remotes[i].mtu     = rd.read<std::uint8_t>();
            remotes[i].address = rd.read<std::uint64_t>();
            remotes[i].gid     = rd.read<std::array<std::byte, 16>>();
            for (unsigned q = 0; q < 2U; ++q) {
                remotes[i].queues[q].qpn = rd.read<std::uint32_t>();
                remotes[i].queues[q].psn = rd.read<std::uint32_t>();
            }
        }
        rd.finish();

        remote_lanes = rem_lanes;
        remote_slots = rem_slots;
        lanes        = std::min(allocated_lanes, rem_lanes);
        view.lanes   = lanes;

        // Match local rails to remote rails on the same IPv4 subnet.
        std::vector<std::unique_ptr<Rail>> matched;
        std::vector<bool> used(remotes.size(), false);
        for (auto& rail : rails) {
            for (std::size_t j = 0; j < remotes.size(); ++j) {
                if (used[j]) { continue; }
                if (rail->port.network == remotes[j].network &&
                    rail->port.mask == remotes[j].mask) {
                    rail->remote = remotes[j];
                    used[j]      = true;
                    matched.push_back(std::move(rail));
                    break;
                }
            }
        }
        rails      = std::move(matched);
        view.rails = static_cast<unsigned>(rails.size());
        if (rails.empty()) {
            throw std::runtime_error("roce_verbs: no matching RoCE v2 subnet rails between peers");
        }

        // Transition all RC QPs INIT -> RTR -> RTS and pre-post receive credits.
        for (auto& rail : rails) {
            const auto eff_mtu = static_cast<ibv_mtu>(std::min(rail->mtu, rail->remote.mtu));
            for (unsigned q = 0; q < 2U; ++q) {
                auto& qp = rail->queues[q];
                ibv_qp_attr rtr{};
                rtr.qp_state              = IBV_QPS_RTR;
                rtr.path_mtu              = eff_mtu;
                rtr.dest_qp_num           = rail->remote.queues[q].qpn;
                rtr.rq_psn                = rail->remote.queues[q].psn;
                rtr.max_dest_rd_atomic    = 1;
                rtr.min_rnr_timer         = 12;
                rtr.ah_attr.is_global     = 1;
                rtr.ah_attr.port_num      = rail->port.port;
                rtr.ah_attr.grh.sgid_index = static_cast<std::uint8_t>(rail->port.gid_index);
                rtr.ah_attr.grh.hop_limit = 64;
                std::memcpy(rtr.ah_attr.grh.dgid.raw, rail->remote.gid.data(), 16);
                check_err(ibv_modify_qp(qp.qp, &rtr,
                                        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU |
                                            IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                            IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
                          "ibv_modify_qp(RTR)");

                ibv_qp_attr rts{};
                rts.qp_state      = IBV_QPS_RTS;
                rts.sq_psn        = qp.psn;
                rts.timeout       = 14;
                rts.retry_cnt     = 7;
                rts.rnr_retry     = 7;
                rts.max_rd_atomic = 1;
                check_err(ibv_modify_qp(qp.qp, &rts,
                                        IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT |
                                            IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                                            IBV_QP_MAX_QP_RD_ATOMIC),
                          "ibv_modify_qp(RTS)");

                qp.post_receives(256);
            }
        }
        connected = true;
    }

    void check_wc(const ibv_wc& wc, const Rail& rail) const {
        if (wc.status != IBV_WC_SUCCESS) {
            throw std::runtime_error("roce_verbs group=" + std::to_string(group) +
                                     " rank=" + std::to_string(rank) +
                                     " rail=" + rail.port.device + ": " +
                                     ibv_wc_status_str(wc.status) + " (vendor=" +
                                     std::to_string(wc.vendor_err) + ")");
        }
    }

    void poll_cqs() {
        std::array<ibv_wc, 32> wcs{};
        for (unsigned r_idx = 0; r_idx < rails.size(); ++r_idx) {
            auto& rail = *rails[r_idx];
            // 1. Poll Receive CQ.
            int n = ibv_poll_cq(rail.receive_cq, static_cast<int>(wcs.size()), wcs.data());
            if (n < 0) { throw std::runtime_error("roce_verbs ibv_poll_cq(recv) failed"); }
            unsigned rx_refill[2]{0, 0};
            for (int i = 0; i < n; ++i) {
                const auto& wc = wcs[i];
                check_wc(wc, rail);
                if ((wc.wc_flags & IBV_WC_WITH_IMM) == 0U) {
                    throw std::runtime_error("roce_verbs RX completion missing imm_data");
                }
                const std::uint32_t imm = ntohl(wc.imm_data);
                const std::uint32_t tag = imm & kTagMask;

                if (tag == kTagData) {
                    ++rx_refill[0];
                    const unsigned lane = (imm >> 24) & 0xFU;
                    const unsigned slot = (imm >> 20) & 0xFU;
                    if (lane >= lanes || slot >= slot_count) {
                        throw std::runtime_error("roce_verbs invalid data imm tag");
                    }
                    const auto* pkt = reinterpret_cast<const Packet*>(
                        recv_buf.data() + data_offset(slot, lane));
                    if (pkt->sequence == 0 || (pkt->sequence % slot_count) != slot ||
                        pkt->bytes > capacity) {
                        throw std::runtime_error("roce_verbs invalid received data packet");
                    }
                    // C2: Process piggybacked reverse-direction credit FIRST!
                    if (pkt->piggyback_consumed > tx_acked_seq[lane]) {
                        tx_acked_seq[lane] = pkt->piggyback_consumed;
                        release(control->tx_reusable[lane], tx_acked_seq[lane]);
                    }
                    release(control->received[slot][lane], pkt->sequence);
                } else if (tag == kTagAck) {
                    ++rx_refill[1];
                    const unsigned lane = (imm >> 24) & 0xFU;
                    if (lane >= lanes) {
                        throw std::runtime_error("roce_verbs invalid ack imm tag");
                    }
                    const auto* pkt = reinterpret_cast<const Packet*>(
                        recv_buf.data() + ack_offset(lane));
                    if (pkt->piggyback_consumed > tx_acked_seq[lane]) {
                        tx_acked_seq[lane] = pkt->piggyback_consumed;
                        release(control->tx_reusable[lane], tx_acked_seq[lane]);
                    }
                } else if (tag == kTagDirectRts) {
                    ++rx_refill[1];
                    const std::uint32_t slot = imm & (kDirectSlots - 1U);
                    const auto* rts = reinterpret_cast<const DirectRtsPacket*>(
                        recv_buf.data() + rts_offset(slot));
                    remote_rts[slot]       = *rts;
                    remote_rts_valid[slot] = true;
                } else if (tag == kTagDirectDone) {
                    ++rx_refill[0];
                    const unsigned rail_bit = (imm >> 24) & 0xFU;
                    direct_rx_rails_mask |= (1U << rail_bit);
                } else if (tag == kTagWinReg) {
                    ++rx_refill[1];
                    const std::uint32_t rx_wid = imm & 0xFFFFFFU;
                    const auto* wrp = reinterpret_cast<const WinRegPacket*>(
                        recv_buf.data() + win_reg_offset(rx_wid, false));
                    const WinRegPacket copy = *wrp;
                    std::lock_guard<std::mutex> lock(win_mu);
                    remote_win_regs[copy.win_id] = copy;
                } else {
                    throw std::runtime_error("roce_verbs unknown imm tag");
                }
            }
            for (unsigned q = 0; q < 2U; ++q) {
                if (rx_refill[q] > 0U) { rail.queues[q].post_receives(rx_refill[q]); }
            }

            // 2. Poll Send CQ.
            n = ibv_poll_cq(rail.send_cq, static_cast<int>(wcs.size()), wcs.data());
            if (n < 0) { throw std::runtime_error("roce_verbs ibv_poll_cq(send) failed"); }
            for (int i = 0; i < n; ++i) {
                const auto& wc = wcs[i];
                check_wc(wc, rail);
                const unsigned q_idx   = static_cast<unsigned>(wc.wr_id & 1ULL);
                const std::uint64_t tk = wc.wr_id >> 1;
                auto& qp               = rail.queues[q_idx];
                if (tk > qp.completed.load(std::memory_order_relaxed)) {
                    qp.completed.store(tk, std::memory_order_release);
                }
            }
        }
    }

    void post_pending_win_reg() {
        if (!win_reg_tx_pending.load(std::memory_order_acquire)) { return; }
        auto& rail = *rails[0];
        auto& qp   = rail.queues[1];
        while (true) {
            WinRegPacket pkt{};
            {
                std::lock_guard<std::mutex> lock(win_mu);
                if (win_reg_tx_queue.empty()) {
                    win_reg_tx_pending.store(false, std::memory_order_release);
                    return;
                }
                pkt = win_reg_tx_queue.front();
                win_reg_tx_queue.pop_front();
                if (win_reg_tx_queue.empty()) {
                    win_reg_tx_pending.store(false, std::memory_order_release);
                }
            }
            const std::uint32_t slot = pkt.win_id & (kWinRegSlots - 1U);
            auto* dst = reinterpret_cast<WinRegPacket*>(send_buf.data() + win_reg_offset(pkt.win_id, false));
            *dst      = pkt;
            auto& req = win_reg_tx_reqs[slot];
            req.sge.addr   = reinterpret_cast<std::uintptr_t>(dst);
            req.sge.length = sizeof(WinRegPacket);
            req.sge.lkey   = rail.send_mr->lkey;
            req.wr.wr_id   = (++qp.next_ticket << 1) | 1ULL;
            req.wr.imm_data = htonl(kTagWinReg | (pkt.win_id & 0xFFFFFFU));
            req.wr.send_flags =
                IBV_SEND_SIGNALED |
                (sizeof(WinRegPacket) <= qp.inline_bytes ? static_cast<unsigned>(IBV_SEND_INLINE) : 0U);
            req.wr.wr.rdma.remote_addr = rail.remote.address + win_reg_offset(pkt.win_id, true);
            req.wr.wr.rdma.rkey        = rail.remote.rkey;
            req.wr.next                = nullptr;

            ibv_send_wr* bad = nullptr;
            check_err(ibv_post_send(qp.qp, &req.wr, &bad), "ibv_post_send(win_reg)");
            qp.queued.store(qp.next_ticket, std::memory_order_release);
        }
    }

    void progress_ring() {
        const unsigned n_rails = static_cast<unsigned>(rails.size());
        std::array<ibv_send_wr*, kMaxRails> data_heads{};
        std::array<ibv_send_wr*, kMaxRails> data_tails{};
        std::array<ibv_send_wr*, kMaxRails> ack_heads{};
        std::array<ibv_send_wr*, kMaxRails> ack_tails{};
        const auto now = std::chrono::steady_clock::now();

        for (unsigned lane = 0; lane < lanes; ++lane) {
            const unsigned r_idx = lane % n_rails;
            auto& rail           = *rails[r_idx];
            auto& data_qp        = rail.queues[0];
            auto& ctrl_qp        = rail.queues[1];

            // 1. Check for ready outgoing data packets on this lane (strictly FIFO by sequence).
            bool sent_data_on_lane = false;
            while (true) {
                const std::uint64_t next_seq = tx_posted_seq[lane] + 1ULL;
                const unsigned slot          = static_cast<unsigned>(next_seq % slot_count);
                if (acquire(control->ready[slot][lane]) != next_seq) { break; }
                // Bounded in-flight WRs per QP.
                if (data_qp.next_ticket - data_qp.completed.load(std::memory_order_acquire) >= 256U) {
                    break;
                }
                auto* pkt = reinterpret_cast<Packet*>(send_buf.data() + data_offset(slot, lane));
                if (pkt->sequence != next_seq || pkt->bytes > capacity) {
                    throw std::logic_error("roce_verbs corrupted GPU TX packet");
                }
                // C2: Piggyback latest reverse-direction RX consumed sequence inside packet header!
                const std::uint64_t latest_rx = acquire(control->rx_consumed[lane]);
                pkt->piggyback_consumed       = latest_rx;
                if (latest_rx > rx_acked_sent[lane]) {
                    rx_acked_sent[lane]  = latest_rx;
                    rx_has_unacked[lane] = false;
                }

                auto& req            = data_reqs[slot * lanes + lane];
                const std::uint32_t total_len = kHeaderBytes + pkt->bytes;
                req.sge.addr         = reinterpret_cast<std::uintptr_t>(pkt);
                req.sge.length       = total_len;
                req.sge.lkey         = rail.send_mr->lkey;
                req.wr.wr_id         = (++data_qp.next_ticket << 1) | 0ULL;
                req.wr.imm_data      = htonl(kTagData | (lane << 24) | (slot << 20));
                // C4: Use IBV_SEND_INLINE up to full hardware inline_bytes (828B on ConnectX-7)!
                req.wr.send_flags    = IBV_SEND_SIGNALED |
                                       (total_len <= data_qp.inline_bytes ? static_cast<unsigned>(IBV_SEND_INLINE) : 0U);
                req.wr.wr.rdma.remote_addr = rail.remote.address + data_offset(slot, lane, true);
                req.wr.wr.rdma.rkey        = rail.remote.rkey;
                req.wr.next                = nullptr;

                if (data_tails[r_idx] != nullptr) {
                    data_tails[r_idx]->next = &req.wr;
                } else {
                    data_heads[r_idx] = &req.wr;
                }
                data_tails[r_idx] = &req.wr;
                data_qp.queued.store(data_qp.next_ticket, std::memory_order_release);
                tx_posted_seq[lane] = next_seq;
                sent_data_on_lane   = true;
            }

            // 2. C2 Fallback standalone inline ACK (only for unidirectional traffic or idle drain!).
            const std::uint64_t latest_rx = acquire(control->rx_consumed[lane]);
            if (latest_rx > rx_acked_sent[lane]) {
                const std::uint64_t unacked = latest_rx - rx_acked_sent[lane];
                if (!rx_has_unacked[lane]) {
                    rx_has_unacked[lane]   = true;
                    rx_unacked_since[lane] = now;
                }
                // Fire immediately when half the ring is consumed (unidirectional Send/Broadcast
                // never stalls!) OR after a tiny 4 us grace window when no reverse data arrived.
                const bool need_ack =
                    (unacked >= std::max<unsigned>(1U, slot_count / 2U)) ||
                    (!sent_data_on_lane &&
                     (now - rx_unacked_since[lane]) >= std::chrono::microseconds(4));
                if (need_ack &&
                    ctrl_qp.next_ticket - ctrl_qp.completed.load(std::memory_order_acquire) < 128U) {
                    auto* ack_pkt = reinterpret_cast<Packet*>(send_buf.data() + ack_offset(lane));
                    ack_pkt->sequence           = latest_rx;
                    ack_pkt->piggyback_consumed = latest_rx;
                    ack_pkt->bytes              = 0;

                    auto& req            = ack_reqs[lane];
                    req.sge.addr         = reinterpret_cast<std::uintptr_t>(ack_pkt);
                    req.sge.length       = kHeaderBytes;
                    req.sge.lkey         = rail.send_mr->lkey;
                    req.wr.wr_id         = (++ctrl_qp.next_ticket << 1) | 1ULL;
                    req.wr.imm_data      = htonl(kTagAck | (lane << 24));
                    req.wr.send_flags    = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
                    req.wr.wr.rdma.remote_addr = rail.remote.address + ack_offset(lane, true);
                    req.wr.wr.rdma.rkey        = rail.remote.rkey;
                    req.wr.next                = nullptr;

                    if (ack_tails[r_idx] != nullptr) {
                        ack_tails[r_idx]->next = &req.wr;
                    } else {
                        ack_heads[r_idx] = &req.wr;
                    }
                    ack_tails[r_idx] = &req.wr;
                    ctrl_qp.queued.store(ctrl_qp.next_ticket, std::memory_order_release);
                    rx_acked_sent[lane]  = latest_rx;
                    rx_has_unacked[lane] = false;
                }
            }
        }

        for (unsigned r_idx = 0; r_idx < n_rails; ++r_idx) {
            if (data_heads[r_idx] != nullptr) {
                ibv_send_wr* bad = nullptr;
                check_err(ibv_post_send(rails[r_idx]->queues[0].qp, data_heads[r_idx], &bad),
                          "ibv_post_send(data)");
            }
            if (ack_heads[r_idx] != nullptr) {
                ibv_send_wr* bad = nullptr;
                check_err(ibv_post_send(rails[r_idx]->queues[1].qp, ack_heads[r_idx], &bad),
                          "ibv_post_send(ack)");
            }
        }
    }

    void progress_direct() {
        if (!direct_enabled) { return; }
        const unsigned n_rails = static_cast<unsigned>(rails.size());
        const unsigned slot    = static_cast<unsigned>(direct_next_seq & (kDirectSlots - 1U));

        // 1. Check if GPU posted the next direct transfer request.
        if (!direct_active) {
            if (acquire(control->direct_ready[slot]) != direct_next_seq) { return; }
            active_direct_req    = control->direct_req[slot];
            direct_active        = true;
            direct_tx_posted     = false;
            direct_tx_done       = (active_direct_req.send_bytes == 0ULL);
            direct_rx_done       = (active_direct_req.recv_bytes == 0ULL);
            direct_rx_rails_mask = 0U;
            direct_tx_tickets.fill(0ULL);

            // If we expect incoming zero-copy data, immediately send 32B inline RTS on Rail 0 QP 1!
            if (!direct_rx_done) {
                auto& rail = *rails[0];
                auto& qp   = rail.queues[1];
                auto* rts  = reinterpret_cast<DirectRtsPacket*>(send_buf.data() + rts_offset(slot));
                rts->sequence    = active_direct_req.sequence;
                rts->recv_offset = active_direct_req.recv_offset;
                rts->recv_bytes  = active_direct_req.recv_bytes;
                rts->dst_win_id  = active_direct_req.dst_win_id;
                rts->pad         = 0U;

                rts_tx_req.sge.addr   = reinterpret_cast<std::uintptr_t>(rts);
                rts_tx_req.sge.length = sizeof(DirectRtsPacket);
                rts_tx_req.sge.lkey   = rail.send_mr->lkey;
                rts_tx_req.wr.wr_id   = (++qp.next_ticket << 1) | 1ULL;
                rts_tx_req.wr.imm_data =
                    htonl(kTagDirectRts | static_cast<std::uint32_t>(slot));
                rts_tx_req.wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
                rts_tx_req.wr.wr.rdma.remote_addr = rail.remote.address + rts_offset(slot, true);
                rts_tx_req.wr.wr.rdma.rkey        = rail.remote.rkey;
                rts_tx_req.wr.next                = nullptr;

                ibv_send_wr* bad = nullptr;
                check_err(ibv_post_send(qp.qp, &rts_tx_req.wr, &bad), "ibv_post_send(direct_rts)");
                qp.queued.store(qp.next_ticket, std::memory_order_release);
            }
        }

        // 2. If TX is pending and remote RTS for this sequence has arrived, blast zero-copy dual-rail RDMA!
        if (!direct_tx_done && !direct_tx_posted && remote_rts_valid[slot] &&
            remote_rts[slot].sequence == direct_next_seq) {
            const DirectRtsPacket rts = remote_rts[slot];
            remote_rts_valid[slot]    = false;

            windows.read([&](auto registered) {
                const UserWindow* src_win = nullptr;
                const UserWindow* dst_win = nullptr;
                for (const auto& w : registered) {
                    if (w.id == active_direct_req.src_win_id) { src_win = &w; }
                    if (w.id == rts.dst_win_id) { dst_win = &w; }
                    if (src_win && dst_win) break;
                }
                if (src_win == nullptr || dst_win == nullptr || !src_win->zero_copy || !dst_win->zero_copy) {
                    throw std::runtime_error("roce_verbs direct transfer references unregistered window");
                }
                const std::uint64_t total = active_direct_req.send_bytes;
                const std::uint64_t per_rail = align_up(total / n_rails, 64U);
                for (unsigned r_idx = 0; r_idx < n_rails; ++r_idx) {
                    const std::uint64_t begin = std::min<std::uint64_t>(total, per_rail * r_idx);
                    const std::uint64_t end =
                        (r_idx + 1U == n_rails) ? total : std::min<std::uint64_t>(total, begin + per_rail);
                    const std::uint64_t len = end - begin;

                    auto& rail = *rails[r_idx];
                    auto& qp   = rail.queues[0];
                    auto& req  = direct_tx_reqs[r_idx];
                    req.sge.addr   = reinterpret_cast<std::uintptr_t>(src_win->host_begin) +
                                     active_direct_req.send_offset + begin;
                    req.sge.length = static_cast<std::uint32_t>(len);
                    req.sge.lkey   = src_win->mrs[r_idx]->lkey;
                    req.wr.opcode  = IBV_WR_RDMA_WRITE_WITH_IMM;
                    req.wr.wr_id   = (++qp.next_ticket << 1) | 0ULL;
                    req.wr.imm_data =
                        htonl(kTagDirectDone | (r_idx << 24) |
                              static_cast<std::uint32_t>(direct_next_seq & 0xFFFFFFU));
                    req.wr.send_flags        = IBV_SEND_SIGNALED;
                    req.wr.wr.rdma.remote_addr = dst_win->remote_addr + rts.recv_offset + begin;
                    req.wr.wr.rdma.rkey        = dst_win->remote_rkey[r_idx];
                    req.wr.next                = nullptr;

                    ibv_send_wr* bad = nullptr;
                    check_err(ibv_post_send(qp.qp, &req.wr, &bad), "ibv_post_send(direct_data)");
                    qp.queued.store(qp.next_ticket, std::memory_order_release);
                    direct_tx_tickets[r_idx] = qp.next_ticket;
                }
            });
            direct_tx_posted = true;
        }

        // 3. Check TX and RX completion across all rails.
        if (!direct_tx_done && direct_tx_posted) {
            bool all_tx = true;
            for (unsigned r_idx = 0; r_idx < n_rails; ++r_idx) {
                if (rails[r_idx]->queues[0].completed.load(std::memory_order_acquire) <
                    direct_tx_tickets[r_idx]) {
                    all_tx = false;
                    break;
                }
            }
            if (all_tx) { direct_tx_done = true; }
        }
        if (!direct_rx_done) {
            const unsigned want_mask = (1U << n_rails) - 1U;
            if ((direct_rx_rails_mask & want_mask) == want_mask) { direct_rx_done = true; }
        }

        if (direct_tx_done && direct_rx_done) {
            const std::uint64_t done_seq = direct_next_seq;
            ++direct_next_seq;
            direct_active = false;
            release(control->direct_done[slot], done_seq);
            std::atomic_ref(control->direct_done_flag.value).store(1U, std::memory_order_release);
        }
    }

    bool is_idle() const noexcept {
        if (!connected) { return true; }
        if (direct_active || win_reg_tx_pending.load(std::memory_order_acquire)) { return false; }
        for (unsigned lane = 0; lane < lanes; ++lane) {
            const std::uint64_t next_seq = tx_posted_seq[lane] + 1ULL;
            const unsigned slot          = static_cast<unsigned>(next_seq % slot_count);
            if (acquire(control->ready[slot][lane]) == next_seq) { return false; }
            if (tx_posted_seq[lane] > tx_acked_seq[lane]) { return false; }
            if (acquire(control->rx_consumed[lane]) > rx_acked_sent[lane]) { return false; }
        }
        for (const auto& r : rails) {
            for (unsigned q = 0; q < 2U; ++q) {
                if (r->queues[q].completed.load(std::memory_order_acquire) <
                    r->queues[q].queued.load(std::memory_order_acquire)) {
                    return false;
                }
            }
        }
        return true;
    }
};

Link::Link(std::int32_t device_id, model::GroupId group_id, unsigned rank, unsigned capacity,
           unsigned slots, unsigned lanes, bool enable_direct_windows, std::span<const Port> ports)
    : impl_(std::make_unique<Impl>(device_id, group_id, rank, capacity, slots, lanes,
                                   enable_direct_windows, ports)) {}

Link::~Link() = default;

std::vector<std::byte> Link::local_endpoint() const { return impl_->serialize_endpoint(); }
void Link::connect(std::span<const std::byte> remote_endpoint) {
    impl_->connect_endpoint(remote_endpoint);
}

SymmetricWindowHandle Link::register_window(MemorySpan local_span) {
    validate_memory_span(local_span);
    auto& p                 = *impl_;
    const std::uint32_t wid = p.next_win_id.fetch_add(1U, std::memory_order_relaxed);
    void* dev_alias         = nullptr;
    const std::byte* host_p = nullptr;
    if (local_span.kind == MemoryKind::HostPinned && local_span.data != nullptr) {
        host_p = local_span.data;
        CUDA_CHECK(cudaHostGetDevicePointer(&dev_alias, local_span.data, 0));
    } else if (is_device_memory(local_span.kind)) {
        dev_alias = local_span.data;
    }

    UserWindow win{};
    win.id         = wid;
    win.host_begin = host_p;
    win.gpu_begin  = static_cast<const std::byte*>(dev_alias);
    win.bytes      = local_span.bytes;
    win.zero_copy  = false;

    if (p.connected && p.direct_enabled && host_p != nullptr && local_span.bytes > 0) {
        bool all_ok = true;
        for (unsigned r = 0; r < p.rails.size(); ++r) {
            win.mrs[r] = ibv_reg_mr(p.rails[r]->pd, const_cast<std::byte*>(host_p), local_span.bytes,
                                    IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            if (win.mrs[r] == nullptr) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) {
            for (auto*& mr : win.mrs) {
                if (mr != nullptr) { ibv_dereg_mr(mr); mr = nullptr; }
            }
        } else {
            win.zero_copy = true;
        }
    }

    // Symmetrically exchange window metadata with remote peer via progress thread when connected.
    if (p.connected && p.direct_enabled) {
        WinRegPacket pkt{};
        pkt.win_id      = wid;
        pkt.rail_count  = static_cast<std::uint32_t>(p.rails.size());
        pkt.remote_addr = win.zero_copy ? reinterpret_cast<std::uintptr_t>(host_p) : 0ULL;
        pkt.bytes       = local_span.bytes;
        pkt.zero_copy   = win.zero_copy ? 1U : 0U;
        for (unsigned r = 0; r < p.rails.size(); ++r) {
            pkt.rkey[r] = win.zero_copy ? win.mrs[r]->rkey : 0U;
        }
        {
            std::lock_guard<std::mutex> lock(p.win_mu);
            p.win_reg_tx_queue.push_back(pkt);
            p.win_reg_tx_pending.store(true, std::memory_order_release);
        }
        shared_progress_engine().wake();

        WinRegPacket rem{};
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (true) {
            shared_progress_engine().check();
            {
                std::lock_guard<std::mutex> lock(p.win_mu);
                auto it = p.remote_win_regs.find(wid);
                if (it != p.remote_win_regs.end()) {
                    rem = it->second;
                    p.remote_win_regs.erase(it);
                    break;
                }
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("roce_verbs register_window handshake timed out");
            }
            std::this_thread::yield();
        }
        if (win.zero_copy && rem.zero_copy != 0U && rem.remote_addr != 0ULL) {
            win.remote_addr = rem.remote_addr;
            for (unsigned r = 0; r < p.rails.size(); ++r) { win.remote_rkey[r] = rem.rkey[r]; }
        } else {
            win.zero_copy = false;
        }
    }

    try {
        p.windows.add(win);
    } catch (...) {
        deregister_memory(win);
        throw;
    }
    return SymmetricWindowHandle{wid, local_span, dev_alias};
}

void Link::unregister_window(SymmetricWindowHandle handle) noexcept {
    if (handle) impl_->windows.remove(handle.id, deregister_memory);
}

WindowLocation Link::lookup_window(const void* ptr, std::size_t bytes) const {
    if (ptr == nullptr || bytes == 0) return {};
    return impl_->windows.read([&](auto windows) {
        WindowLocation mapped{};
        const auto address = reinterpret_cast<std::uintptr_t>(ptr);
        for (const auto& w : windows) {
            if (!w.gpu_begin || bytes > w.bytes) continue;
            for (const auto* base : {w.host_begin, w.gpu_begin}) {
                if (!base) continue;
                const auto offset = address - reinterpret_cast<std::uintptr_t>(base);
                if (offset > w.bytes - bytes) continue;
                mapped = {w.gpu_begin + offset, w.zero_copy ? w.id : 0U, offset};
                if (w.zero_copy) return mapped;
                break;
            }
        }
        return mapped;
    });
}

DeviceView Link::device_view() const noexcept { return impl_->view; }
unsigned Link::rails() const noexcept { return static_cast<unsigned>(impl_->rails.size()); }
bool Link::is_connected() const noexcept { return impl_->connected; }

void Link::progress() {
    auto& p = *impl_;
    if (!p.connected) { return; }
    p.poll_cqs();
    p.post_pending_win_reg();
    p.progress_ring();
    p.progress_direct();
    p.pending.store(!p.is_idle(), std::memory_order_release);
}

bool Link::pending() const noexcept { return impl_->pending.load(std::memory_order_acquire); }

void Link::signal_abort() noexcept {
    std::uint64_t expected = 0;
    std::atomic_ref(impl_->control->abort.value)
        .compare_exchange_strong(expected, 1ULL, std::memory_order_seq_cst);
    std::atomic_ref(impl_->control->direct_done_flag.value).store(1U, std::memory_order_release);
}

void Link::close() noexcept { impl_->close_all(); }

// ============================================================================
// C5: Dedicated High-Frequency Pinned RoceProgressEngine
// ============================================================================
struct RoceProgressEngine::Impl {
    explicit Impl(std::shared_ptr<std::atomic<bool>> stop_sig)
        : shared_stop(stop_sig ? std::move(stop_sig) : std::make_shared<std::atomic<bool>>(false)) {}

    void pin_high_freq_cpu() noexcept {
        cpu_set_t allowed{};
        CPU_ZERO(&allowed);
        if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) { return; }

        int selected = -1;
        if (const char* req = std::getenv("NINFER_COMM_CPU")) {
            int parsed = -1;
            const std::string_view sv(req);
            auto r = std::from_chars(sv.data(), sv.data() + sv.size(), parsed);
            if (r.ec == std::errc{} && r.ptr == sv.data() + sv.size() && parsed >= 0 &&
                CPU_ISSET(parsed, &allowed)) {
                selected = parsed;
            }
        }
        if (selected < 0) {
            unsigned best_freq = 0;
            for (int c = 0; c < CPU_SETSIZE; ++c) {
                if (!CPU_ISSET(c, &allowed)) { continue; }
                unsigned freq = 1;
                std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(c) +
                                 "/cpufreq/cpuinfo_max_freq");
                in >> freq;
                // Prefer highest-frequency core; tie-break to highest OS index (isolated from worker 0).
                if (freq >= best_freq) {
                    best_freq = freq;
                    selected  = c;
                }
            }
        }
        if (selected >= 0) {
            cpu_set_t set{};
            CPU_ZERO(&set);
            CPU_SET(selected, &set);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
        }
    }

    void fail(std::exception_ptr cause) noexcept {
        std::lock_guard<std::mutex> lock(mu);
        error = std::move(cause);
        // GPU waits released below can make an entire cached graph ready immediately.
        failed.store(true, std::memory_order_release);
        shared_stop->store(true, std::memory_order_release);
        for (auto* link : links) { link->signal_abort(); }
    }

    void run() noexcept {
        pin_high_freq_cpu();
        auto last_busy = std::chrono::steady_clock::now();
        std::vector<Link*> snapshot;
        std::uint64_t cached_version = 0;
        try {
            while (!stopping.load(std::memory_order_acquire) &&
                   !shared_stop->load(std::memory_order_acquire)) {
                if (links_version.load(std::memory_order_acquire) != cached_version) {
                    std::lock_guard<std::mutex> lock(mu);
                    snapshot       = links;
                    cached_version = links_version.load(std::memory_order_relaxed);
                }
                bool any_pending = false;
                for (auto* link : snapshot) {
                    link->progress();
                    if (link->pending()) { any_pending = true; }
                }
                // Only the worker writes observed_version. Acknowledge after the first
                // pass over a replacement snapshot, including its pending-state stores.
                if (observed_version != cached_version) {
                    std::lock_guard<std::mutex> lock(mu);
                    observed_version = cached_version;
                    cv.notify_all();
                }
                if (any_pending || active.load(std::memory_order_relaxed)) {
                    last_busy = std::chrono::steady_clock::now();
                    continue;
                }
                // C5: Spin hot for 2 ms after last activity to eliminate wake jitter across decode chains!
                const auto idle_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                         std::chrono::steady_clock::now() - last_busy)
                                         .count();
                if (idle_us < 2000) { continue; }
                std::unique_lock<std::mutex> lock(mu);
                cv.wait_for(lock, std::chrono::milliseconds(1), [&] {
                    return active.load(std::memory_order_acquire) ||
                           stopping.load(std::memory_order_acquire) ||
                           links_version.load(std::memory_order_acquire) != cached_version;
                });
            }
            std::lock_guard<std::mutex> lock(mu);
            for (auto* link : links) { link->signal_abort(); }
        } catch (...) { fail(std::current_exception()); }
        std::lock_guard<std::mutex> lock(mu);
        running = false;
        cv.notify_all();
    }

    std::shared_ptr<std::atomic<bool>> shared_stop;
    std::atomic<bool> active{true};
    std::atomic<bool> stopping{false};
    std::atomic<bool> failed{false};
    std::atomic<std::uint64_t> links_version{0};
    std::uint64_t observed_version = 0;
    bool running = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<Link*> links;
    std::thread worker;
    std::exception_ptr error;
};

RoceProgressEngine::RoceProgressEngine(std::shared_ptr<std::atomic<bool>> stop)
    : impl_(std::make_unique<Impl>(std::move(stop))) {}

RoceProgressEngine::~RoceProgressEngine() { stop(); }

void RoceProgressEngine::attach(Link& link) {
    {
        std::lock_guard<std::mutex> lock(impl_->mu);
        impl_->links.push_back(&link);
        impl_->links_version.fetch_add(1U, std::memory_order_release);
    }
    impl_->cv.notify_all();
}

void RoceProgressEngine::detach(Link& link) noexcept {
    std::unique_lock lock(impl_->mu);
    if (!std::erase(impl_->links, &link)) { return; }
    const auto version = impl_->links_version.fetch_add(1, std::memory_order_release) + 1;
    impl_->cv.notify_all();
    impl_->cv.wait(lock, [&] { return !impl_->running || impl_->observed_version >= version; });
}

void RoceProgressEngine::drain(Link& small, Link& bulk,
                               std::chrono::steady_clock::time_point deadline) {
    // The last GPU store can follow a previously published idle sample. Request a fresh
    // pass over both links after the caller has fenced the streams.
    std::unique_lock lock(impl_->mu);
    const auto version = impl_->links_version.fetch_add(1, std::memory_order_release) + 1;
    impl_->cv.notify_all();
    impl_->cv.wait_until(lock, deadline, [&] {
        return !impl_->running || impl_->observed_version >= version;
    });
    check();
    if (!impl_->running || impl_->observed_version < version) {
        throw std::runtime_error("roce_verbs: progress stopped or timed out during close");
    }
    lock.unlock();
    while (small.pending() || bulk.pending()) {
        check();
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("roce_verbs: pending operations at close deadline");
        }
        std::this_thread::yield();
    }
}

void RoceProgressEngine::ensure_started() {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->worker.joinable()) { return; }
    impl_->stopping.store(false, std::memory_order_release);
    impl_->worker = std::thread([this] { impl_->run(); });
    impl_->running = true;
}

void RoceProgressEngine::set_active(bool active) noexcept {
    impl_->active.store(active, std::memory_order_release);
    if (active) { impl_->cv.notify_all(); }
}

void RoceProgressEngine::wake() noexcept {
    impl_->active.store(true, std::memory_order_release);
    impl_->cv.notify_all();
}

std::exception_ptr RoceProgressEngine::async_error() const noexcept {
    if (!impl_->failed.load(std::memory_order_acquire)) { return {}; }
    return impl_->error;
}

void RoceProgressEngine::check() {
    if (auto error = async_error()) { std::rethrow_exception(error); }
}

void RoceProgressEngine::stop() noexcept {
    impl_->stopping.store(true, std::memory_order_release);
    impl_->cv.notify_all();
    if (impl_->worker.joinable()) { impl_->worker.join(); }
}

RoceProgressEngine& shared_progress_engine() {
    static RoceProgressEngine engine(std::make_shared<std::atomic<bool>>(false));
    return engine;
}

} // namespace ninfer::comm::roce
