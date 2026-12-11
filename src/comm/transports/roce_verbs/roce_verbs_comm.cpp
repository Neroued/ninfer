#include "comm/internal_plugins.h"
#include "comm/transports/roce_verbs/rdma.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/transfer.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ninfer::comm {
namespace {

using namespace ninfer::comm::roce;

StreamPlan plan_small_stream(std::size_t bytes, unsigned lanes_avail, unsigned rails,
                             unsigned capacity, std::size_t elem_align) {
    if (bytes == 0U) { return {0U, 0U, 0U}; }
    if (bytes <= kSmallSingleRailBytes || rails <= 1U || lanes_avail <= 1U) {
        if (bytes > capacity) {
            throw std::logic_error("roce_verbs::plan_small_stream: payload exceeds single-lane capacity");
        }
        return {1U, static_cast<unsigned>(bytes), 1U};
    }
    const unsigned lanes = std::min<unsigned>(std::min(rails, lanes_avail), kSmallLanes);
    const std::size_t unit = std::max<std::size_t>(16U, elem_align);
    const std::size_t half = align_up((bytes + lanes - 1U) / lanes, unit);
    const unsigned tile    = static_cast<unsigned>(std::min<std::size_t>(capacity, half));
    const unsigned tiles   = static_cast<unsigned>((bytes + tile - 1U) / tile);
    if (tiles > lanes) {
        throw std::logic_error("roce_verbs::plan_small_stream: payload exceeds small link capacity");
    }
    return {std::min(lanes, tiles), tile, tiles};
}

StreamPlan plan_bulk_stream(std::size_t bytes, unsigned max_lanes, unsigned capacity,
                            std::size_t elem_align) {
    if (bytes == 0U) { return {0U, 0U, 0U}; }
    const unsigned limit = bytes <= (256U << 10)  ? std::min(max_lanes, 4U)
                         : bytes <= (2U << 20)    ? std::min(max_lanes, 8U)
                                                  : max_lanes;
    const unsigned lanes =
        static_cast<unsigned>(std::min<std::size_t>(limit, (bytes + 16383U) / 16384U));
    const std::size_t unit = std::max<std::size_t>(16U, elem_align);
    const std::size_t raw  = align_up((bytes + lanes - 1U) / lanes, unit);
    const unsigned tile =
        static_cast<unsigned>(std::min<std::size_t>(capacity, raw));
    const unsigned tiles = static_cast<unsigned>((bytes + tile - 1U) / tile);
    return {std::min(lanes, tiles), tile, tiles};
}

class RoceVerbsCollectiveGroup final : public CollectiveGroup {
public:
    explicit RoceVerbsCollectiveGroup(const CommGroupCreateParams& params)
        : description_(params.description), rank_(params.local_group_rank),
          device_id_(params.device_id), locality_(params.locality) {
        if (description_.members.size() != 2) {
            throw std::invalid_argument("roce_verbs currently requires 2-rank groups");
        }
        if (rank_ >= 2) {
            throw std::invalid_argument("roce_verbs local_group_rank out of range");
        }
        PortDiscoveryOptions port_opts{};
        port_opts.device_id                 = device_id_;
        port_opts.allow_infiniband          = false;
        port_opts.prefer_closest_pcie_tier  = true;
        ports_ = discover_ports(port_opts);
        if (ports_.empty()) {
            throw std::runtime_error("roce_verbs: no active RoCE v2 ports discovered");
        }
        // Create BOTH the C1 ultra-low-latency small link (<=64KiB, 8 slots, 2 lanes) AND the
        // bulk + C3 direct zero-copy + VarlenA2A link (4 slots, 16 lanes, 128KiB tile).
        const unsigned small_lanes = std::min<unsigned>(kSmallLanes, static_cast<unsigned>(ports_.size()));
        const unsigned bulk_lanes = kMaxLanes;
        small_link_ = std::make_unique<Link>(device_id_, description_.id, rank_, kSmallRailCapacity,
                                             kSmallSlots, std::max(1U, small_lanes), false, ports_);
        bulk_link_  = std::make_unique<Link>(device_id_, description_.id, rank_, kBulkTileBytes,
                                             kBulkSlots, bulk_lanes, true, ports_);
    }

    ~RoceVerbsCollectiveGroup() override { abort(); }

    [[nodiscard]] std::string_view backend_name() const noexcept override { return "roce_verbs"; }
    [[nodiscard]] model::GroupId group_id() const noexcept override { return description_.id; }
    [[nodiscard]] std::uint32_t rank() const noexcept override { return rank_; }
    [[nodiscard]] std::uint32_t size() const noexcept override { return 2; }
    [[nodiscard]] StreamDomain stream_domain() const noexcept override {
        return description_.stream_domain;
    }
    [[nodiscard]] Locality locality() const noexcept override { return locality_; }
    [[nodiscard]] model::GroupFabricProfile fabric_profile() const noexcept override {
        return description_.fabric;
    }

    [[nodiscard]] std::vector<std::byte> local_endpoint() override {
        const auto s = small_link_->local_endpoint();
        const auto b = bulk_link_->local_endpoint();
        std::vector<std::byte> out(8U + s.size() + b.size());
        const auto s_sz = static_cast<std::uint32_t>(s.size());
        const auto b_sz = static_cast<std::uint32_t>(b.size());
        std::memcpy(out.data(), &s_sz, 4U);
        std::memcpy(out.data() + 4U, &b_sz, 4U);
        std::memcpy(out.data() + 8U, s.data(), s.size());
        std::memcpy(out.data() + 8U + s.size(), b.data(), b.size());
        return out;
    }

    void connect(std::span<const std::vector<std::byte>> peer_endpoints,
                 std::chrono::steady_clock::time_point /*deadline*/) override {
        if (peer_endpoints.size() != 2) {
            throw std::invalid_argument("roce_verbs::connect requires 2 peer endpoints");
        }
        const auto& rem = peer_endpoints[1U - rank_];
        if (rem.size() < 8U) {
            throw std::invalid_argument("roce_verbs::connect remote endpoint too small");
        }
        std::uint32_t s_sz = 0, b_sz = 0;
        std::memcpy(&s_sz, rem.data(), 4U);
        std::memcpy(&b_sz, rem.data() + 4U, 4U);
        if (rem.size() != 8U + s_sz + b_sz) {
            throw std::invalid_argument("roce_verbs::connect remote endpoint framing mismatch");
        }
        small_link_->connect(std::span<const std::byte>(rem.data() + 8U, s_sz));
        bulk_link_->connect(std::span<const std::byte>(rem.data() + 8U + s_sz, b_sz));

        auto& eng = shared_progress_engine();
        eng.attach(*small_link_);
        eng.attach(*bulk_link_);
        attached_ = true;
        eng.ensure_started();
    }

    void warmup(const ExecutionView* exec) override {
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("roce_verbs::warmup requires valid ExecutionView");
        }
        DeviceScope scope(device_id_);
        DeviceBuffer src(device_id_, 256U << 10);
        DeviceBuffer dst(device_id_, 256U << 10);
        src.fill(0);
        dst.fill(0);
        // Prime small (single-rail + dual-rail), 32..64 KiB boundary, and bulk paths cleanly.
        for (std::size_t bytes :
             {std::size_t(256), std::size_t(10240), std::size_t(40960), std::size_t(131072)}) {
            CollectiveCall call{Collective::AllReduce, DType::BF16, bytes / 2U, Reduction::Sum, 0};
            enqueue(call, src.span().subspan(0, bytes), dst.span().subspan(0, bytes), exec,
                    CommExecutionHint{0, false, false});
        }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(*exec)));
        check();
    }

    void set_active(bool active) noexcept override { shared_progress_engine().set_active(active); }
    void check() override { shared_progress_engine().check(); }

    void abort() noexcept override {
        if (small_link_) { small_link_->signal_abort(); }
        if (bulk_link_) { bulk_link_->signal_abort(); }
        if (attached_) {
            auto& eng = shared_progress_engine();
            if (small_link_) { eng.detach(*small_link_); }
            if (bulk_link_) { eng.detach(*bulk_link_); }
            attached_ = false;
        }
        {
            std::lock_guard<std::mutex> lock(win_mu_);
            if (bulk_link_) {
                for (auto& [id, buf] : owned_windows_) {
                    (void)buf;
                    bulk_link_->unregister_window(SymmetricWindowHandle{id, {}, nullptr});
                }
            }
            owned_windows_.clear();
        }
        if (small_link_) { small_link_->close(); }
        if (bulk_link_) { bulk_link_->close(); }
    }

    void close(std::chrono::steady_clock::time_point deadline) override {
        while ((small_link_ && small_link_->pending()) || (bulk_link_ && bulk_link_->pending())) {
            if (std::chrono::steady_clock::now() >= deadline) { break; }
            std::this_thread::yield();
        }
        abort();
    }

    [[nodiscard]] bool accepts_requirement(const GroupRequirements& /*req*/) const noexcept override {
        return true;
    }

    [[nodiscard]] SymmetricWindowHandle register_window(MemorySpan local_span) override {
        return bulk_link_->register_window(local_span);
    }

    void unregister_window(SymmetricWindowHandle handle) noexcept override {
        if (bulk_link_) { bulk_link_->unregister_window(handle); }
    }

    [[nodiscard]] SymmetricWindowHandle alloc_symmetric_window(std::size_t bytes,
                                                               std::int32_t device_id) override {
        DeviceBuffer buf(device_id, std::max<std::size_t>(bytes, 256U));
        buf.fill(0);
        MemorySpan span{buf.data(), bytes, MemoryKind::Device, device_id};
        auto handle = bulk_link_->register_window(span);
        std::lock_guard<std::mutex> lock(win_mu_);
        owned_windows_.emplace(handle.id, std::move(buf));
        return handle;
    }

    void free_symmetric_window(SymmetricWindowHandle handle) noexcept override {
        if (!handle) { return; }
        unregister_window(handle);
        std::lock_guard<std::mutex> lock(win_mu_);
        owned_windows_.erase(handle.id);
    }

    void enqueue(const CollectiveCall& call, ConstMemorySpan source, MemorySpan destination,
                 const ExecutionView* exec, CommExecutionHint hint) override {
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("roce_verbs::enqueue requires valid ExecutionView");
        }
        shared_progress_engine().check();
        if (call.count == 0) { return; }
        const std::size_t elem_bytes = dtype_size(call.dtype);
        if (elem_bytes == 0) {
            throw std::invalid_argument("roce_verbs: byte-addressable DType required");
        }
        const std::size_t payload_bytes = call.count * elem_bytes;
        const auto* src_gpu             = resolve_gpu_ptr(source);
        auto* dst_gpu                   = resolve_gpu_ptr_mut(destination);

        // Compute TX/RX/local-copy slices for 2-rank collectives.
        const std::byte* tx_src     = nullptr;
        const std::byte* local_src  = nullptr;
        std::byte* rx_dst           = nullptr;
        std::byte* local_copy_dst   = nullptr;
        std::size_t tx_bytes        = 0;
        std::size_t rx_bytes        = 0;
        std::size_t local_copy_len  = 0;
        const std::byte* raw_tx_ptr = nullptr;
        const std::byte* raw_rx_ptr = nullptr;

        switch (call.operation) {
        case Collective::AllReduce:
            tx_src = src_gpu; local_src = src_gpu; rx_dst = dst_gpu;
            tx_bytes = payload_bytes; rx_bytes = payload_bytes;
            raw_tx_ptr = source.data; raw_rx_ptr = destination.data;
            break;
        case Collective::Broadcast:
            if (rank_ == call.root) {
                tx_src = src_gpu; tx_bytes = payload_bytes;
                raw_tx_ptr = source.data;
                if (src_gpu != dst_gpu) {
                    local_src = src_gpu; local_copy_dst = dst_gpu; local_copy_len = payload_bytes;
                }
            } else {
                rx_dst = dst_gpu; rx_bytes = payload_bytes;
                raw_rx_ptr = destination.data;
            }
            break;
        case Collective::AllGather: {
            const std::size_t remote_off = std::size_t(1U - rank_) * payload_bytes;
            const std::size_t self_off   = std::size_t(rank_) * payload_bytes;
            tx_src = src_gpu; tx_bytes = payload_bytes;
            rx_dst = dst_gpu + remote_off; rx_bytes = payload_bytes;
            raw_tx_ptr = source.data;
            raw_rx_ptr = destination.data + remote_off;
            if (src_gpu != dst_gpu + self_off) {
                local_src = src_gpu; local_copy_dst = dst_gpu + self_off;
                local_copy_len = payload_bytes;
            }
            break;
        }
        case Collective::ReduceScatter: {
            const std::size_t remote_off = std::size_t(1U - rank_) * payload_bytes;
            const std::size_t self_off   = std::size_t(rank_) * payload_bytes;
            tx_src = src_gpu + remote_off; tx_bytes = payload_bytes;
            local_src = src_gpu + self_off;
            rx_dst = dst_gpu; rx_bytes = payload_bytes;
            raw_tx_ptr = source.data + remote_off;
            raw_rx_ptr = destination.data;
            break;
        }
        case Collective::AllToAll: {
            const std::size_t remote_off = std::size_t(1U - rank_) * payload_bytes;
            const std::size_t self_off   = std::size_t(rank_) * payload_bytes;
            tx_src = src_gpu + remote_off; tx_bytes = payload_bytes;
            rx_dst = dst_gpu + remote_off; rx_bytes = payload_bytes;
            raw_tx_ptr = source.data + remote_off;
            raw_rx_ptr = destination.data + remote_off;
            if (src_gpu + self_off != dst_gpu + self_off) {
                local_src = src_gpu + self_off; local_copy_dst = dst_gpu + self_off;
                local_copy_len = payload_bytes;
            }
            break;
        }
        }

        // C3: Direct zero-copy RDMA path for non-reducing bulk ops on registered HostPinned windows!
        const bool is_non_reducing =
            (call.operation == Collective::AllGather || call.operation == Collective::AllToAll);
        const std::size_t max_bytes = std::max(tx_bytes, rx_bytes);
        if (is_non_reducing && max_bytes >= kZeroCopyMinBytes) {
            std::uint32_t src_wid = 0, dst_wid = 0;
            std::uint64_t src_off = 0, dst_off = 0;
            const bool tx_ok =
                (tx_bytes == 0U) || bulk_link_->lookup_window(raw_tx_ptr, tx_bytes, src_wid, src_off);
            const bool rx_ok =
                (rx_bytes == 0U) || bulk_link_->lookup_window(raw_rx_ptr, rx_bytes, dst_wid, dst_off);
            if (tx_ok && rx_ok) {
                const auto dv = bulk_link_->device_view();
                DirectOperation dop{};
                dop.control          = dv.control;
                dop.state            = dv.state;
                dop.local_src        = local_src;
                dop.local_dst        = local_copy_dst;
                dop.local_copy_bytes = local_copy_len;
                dop.send_offset      = src_off;
                dop.recv_offset      = dst_off;
                dop.send_bytes       = tx_bytes;
                dop.recv_bytes       = rx_bytes;
                dop.src_win_id       = src_wid;
                dop.dst_win_id       = dst_wid;
                dop.flags            = (tx_bytes ? kDirectFlagSend : 0U) |
                                       (rx_bytes ? kDirectFlagRecv : 0U);
                dop.pdl_dependent    = hint.pdl_dependent;
                launch_direct(dop, *exec);
                return;
            }
        }

        const bool use_small = (max_bytes <= small_max_bytes());
        auto& link           = use_small ? *small_link_ : *bulk_link_;
        const auto dv        = link.device_view();

        Operation op{};
        op.send             = dv;
        op.receive          = dv;
        op.input            = tx_src;
        op.local            = local_src;
        op.output           = rx_dst;
        op.local_copy       = local_copy_dst;
        op.send_bytes       = tx_bytes;
        op.receive_bytes    = rx_bytes;
        op.local_copy_bytes = local_copy_len;
        op.kind             = static_cast<unsigned>(call.operation);
        op.dtype            = static_cast<unsigned>(call.dtype);
        op.reduction        = static_cast<unsigned>(call.reduction);
        op.root             = call.root;
        op.rank             = rank_;
        op.pdl_dependent    = hint.pdl_dependent;

        if (use_small) {
            op.tx = plan_small_stream(tx_bytes, dv.lanes, dv.rails, dv.capacity, elem_bytes);
            op.rx = plan_small_stream(rx_bytes, dv.lanes, dv.rails, dv.capacity, elem_bytes);
            launch_small(op, *exec);
        } else {
            op.tx = plan_bulk_stream(tx_bytes, dv.lanes, dv.capacity, elem_bytes);
            op.rx = plan_bulk_stream(rx_bytes, dv.lanes, dv.capacity, elem_bytes);
            launch_bulk(op, *exec);
        }
    }

    void exchange(std::span<const PeerTransfer> transfers, const ExecutionView* exec,
                  CommExecutionHint hint) override {
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("roce_verbs::exchange requires valid ExecutionView");
        }
        shared_progress_engine().check();
        if (transfers.empty()) { return; }
        const std::uint32_t remote = 1U - rank_;
        ConstMemorySpan send_span{};
        MemorySpan recv_span{};
        for (const auto& t : transfers) {
            if (t.peer != remote) {
                throw std::invalid_argument("roce_verbs::exchange peer must be remote rank");
            }
            if (t.send.bytes > 0) { send_span = t.send; }
            if (t.receive.bytes > 0) { recv_span = t.receive; }
        }
        const std::size_t tx_bytes  = send_span.bytes;
        const std::size_t rx_bytes  = recv_span.bytes;
        const std::size_t max_bytes = std::max(tx_bytes, rx_bytes);
        if (max_bytes == 0U) { return; }

        // C3: Zero-copy direct symmetric window RDMA.
        // One-sided transfers (e.g., PpStageLink send/recv) activate for any payload above
        // small_max_bytes() so they never fall back to multi-CTA spinning bulk_transfer_kernel.
        const bool is_one_sided       = (tx_bytes == 0U) || (rx_bytes == 0U);
        const std::size_t zc_min      = is_one_sided ? (small_max_bytes() + 1U) : kZeroCopyMinBytes;
        if (max_bytes >= zc_min) {
            std::uint32_t src_wid = 0, dst_wid = 0;
            std::uint64_t src_off = 0, dst_off = 0;
            const bool tx_ok =
                (tx_bytes == 0U) || bulk_link_->lookup_window(send_span.data, tx_bytes, src_wid, src_off);
            const bool rx_ok =
                (rx_bytes == 0U) || bulk_link_->lookup_window(recv_span.data, rx_bytes, dst_wid, dst_off);
            if (tx_ok && rx_ok) {
                const auto dv = bulk_link_->device_view();
                DirectOperation dop{};
                dop.control       = dv.control;
                dop.state         = dv.state;
                dop.send_offset   = src_off;
                dop.recv_offset   = dst_off;
                dop.send_bytes    = tx_bytes;
                dop.recv_bytes    = rx_bytes;
                dop.src_win_id    = src_wid;
                dop.dst_win_id    = dst_wid;
                dop.flags         = (tx_bytes ? kDirectFlagSend : 0U) |
                                    (rx_bytes ? kDirectFlagRecv : 0U);
                dop.pdl_dependent = hint.pdl_dependent;
                launch_direct(dop, *exec);
                return;
            }
        }

        const bool use_small = (max_bytes <= small_max_bytes());
        auto& link           = use_small ? *small_link_ : *bulk_link_;
        const auto dv        = link.device_view();

        Operation op{};
        op.send          = dv;
        op.receive       = dv;
        op.input         = tx_bytes ? resolve_gpu_ptr(send_span) : nullptr;
        op.output        = rx_bytes ? resolve_gpu_ptr_mut(recv_span) : nullptr;
        op.send_bytes    = tx_bytes;
        op.receive_bytes = rx_bytes;
        op.kind          = kPeerOperation;
        op.rank          = rank_;
        op.pdl_dependent = hint.pdl_dependent;

        if (use_small) {
            op.tx = plan_small_stream(tx_bytes, dv.lanes, dv.rails, dv.capacity, 1U);
            op.rx = plan_small_stream(rx_bytes, dv.lanes, dv.rails, dv.capacity, 1U);
            launch_small(op, *exec);
        } else {
            op.tx = plan_bulk_stream(tx_bytes, dv.lanes, dv.capacity, 1U);
            op.rx = plan_bulk_stream(rx_bytes, dv.lanes, dv.capacity, 1U);
            launch_bulk(op, *exec);
        }
    }

    void variable_all_to_all(const DeviceVarlenAllToAll& desc, const ExecutionView* exec,
                             CommExecutionHint /*hint*/) override {
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("roce_verbs::variable_all_to_all requires ExecutionView");
        }
        shared_progress_engine().check();
        const auto dv = bulk_link_->device_view();
        // When send_offsets_dev is null, caller uses fixed peer stride: offset = remote * stride.
        const std::uint32_t remote = 1U - rank_;
        VarlenOperation vop{};
        vop.view              = dv;
        vop.send_base         = static_cast<const std::byte*>(desc.send_base) +
                                (desc.send_offsets_dev == nullptr
                                     ? std::size_t(remote) * desc.send_peer_stride
                                     : 0U);
        vop.recv_base         = static_cast<std::byte*>(desc.recv_base) +
                                (desc.recv_offsets_dev == nullptr
                                     ? std::size_t(remote) * desc.recv_peer_stride
                                     : 0U);
        vop.send_offset_dev   = desc.send_offsets_dev;
        vop.recv_offset_dev   = desc.recv_offsets_dev;
        vop.send_bytes_dev    = desc.send_bytes_dev;
        vop.recv_bytes_dev    = desc.recv_bytes_dev;
        vop.max_send_bytes    = desc.max_peer_send_bytes;
        vop.max_receive_bytes = desc.max_peer_receive_bytes;
        vop.rank              = rank_;
        launch_varlen(vop, *exec);
    }

private:
    [[nodiscard]] std::size_t small_max_bytes() const noexcept {
        const auto dv = small_link_->device_view();
        if (dv.rails >= 2U && dv.lanes >= 2U) {
            return std::min<std::size_t>(kSmallBytes, std::size_t(dv.lanes) * dv.capacity);
        }
        return static_cast<std::size_t>(dv.capacity);
    }

    const std::byte* resolve_gpu_ptr(ConstMemorySpan span) const {
        if (span.kind == MemoryKind::HostPinned) {
            void* dev = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev, const_cast<std::byte*>(span.data), 0));
            return static_cast<const std::byte*>(dev);
        }
        return span.data;
    }

    std::byte* resolve_gpu_ptr_mut(MemorySpan span) const {
        if (span.kind == MemoryKind::HostPinned) {
            void* dev = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev, span.data, 0));
            return static_cast<std::byte*>(dev);
        }
        return span.data;
    }

    model::GroupDescription description_;
    std::uint32_t rank_     = 0;
    std::int32_t device_id_ = 0;
    Locality locality_{};
    std::vector<Port> ports_;
    std::unique_ptr<Link> small_link_;
    std::unique_ptr<Link> bulk_link_;
    bool attached_ = false;
    std::mutex win_mu_;
    std::unordered_map<std::uint64_t, DeviceBuffer> owned_windows_;
};

class RoceVerbsCommPlugin final : public CommBackendPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "roce_verbs"; }

    [[nodiscard]] int priority(const CommGroupCreateParams& params) const noexcept override {
        if (params.description.members.size() != 2) { return -1; }
        // Probe once whether active RoCE v2 ports exist on this host.
        static const bool has_ports = []() noexcept {
            try { return !discover_ports().empty(); } catch (...) { return false; }
        }();
        if (!has_ports) { return -1; }
        // Beat generic NCCL (priority 100) on dual-host RoCE links!
        return 200;
    }

    [[nodiscard]] std::unique_ptr<CollectiveGroup>
    create_group(const CommGroupCreateParams& params) const override {
        return std::make_unique<RoceVerbsCollectiveGroup>(params);
    }
};

} // namespace

namespace detail {
std::shared_ptr<CommBackendPlugin> make_roce_verbs_comm_plugin() {
    return std::make_shared<RoceVerbsCommPlugin>();
}
} // namespace detail

} // namespace ninfer::comm
