#include "comm/internal_plugins.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"

#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ninfer::comm {
namespace {

void check_nccl(ncclResult_t status, const char* context) {
    if (status != ncclSuccess && status != ncclInProgress) {
        throw std::runtime_error(std::string(context) + ": " + ncclGetErrorString(status));
    }
}

ncclDataType_t to_nccl_dtype(DType dtype) {
    switch (dtype) {
    case DType::I8:   return ncclInt8;
    case DType::U8:   return ncclUint8;
    case DType::I32:  return ncclInt32;
    case DType::U32:  return ncclUint32;
    case DType::I64:  return ncclInt64;
    case DType::U64:  return ncclUint64;
    case DType::FP16: return ncclFloat16;
    case DType::BF16: return ncclBfloat16;
    case DType::FP32: return ncclFloat32;
    default: throw std::invalid_argument("NCCL collective dtype is not supported");
    }
}

ncclRedOp_t to_nccl_redop(Reduction red) {
    switch (red) {
    case Reduction::Sum: return ncclSum;
    case Reduction::Max: return ncclMax;
    default: throw std::invalid_argument("NCCL reduction op is not supported");
    }
}

class NcclCollectiveGroup final : public CollectiveGroup {
public:
    explicit NcclCollectiveGroup(const CommGroupCreateParams& params)
        : description_(params.description), rank_(params.local_group_rank),
          device_id_(params.device_id), locality_(params.locality),
          stop_(params.stop ? params.stop : std::make_shared<std::atomic<bool>>(false)) {
        if (description_.members.size() < 2) {
            throw std::invalid_argument("NcclCollectiveGroup requires at least 2 members");
        }
        if (rank_ >= description_.members.size()) {
            throw std::invalid_argument("NcclCollectiveGroup local_group_rank out of range");
        }
        if (params.requirements != nullptr) {
            requirements_ = *params.requirements;
        }
        if (rank_ == 0) {
            check_nccl(ncclGetUniqueId(&unique_id_), "ncclGetUniqueId");
            has_unique_id_ = true;
        }
    }

    ~NcclCollectiveGroup() override { abort(); }

    [[nodiscard]] std::string_view backend_name() const noexcept override { return "nccl"; }
    [[nodiscard]] model::GroupId group_id() const noexcept override { return description_.id; }
    [[nodiscard]] std::uint32_t rank() const noexcept override { return rank_; }
    [[nodiscard]] std::uint32_t size() const noexcept override {
        return static_cast<std::uint32_t>(description_.members.size());
    }
    [[nodiscard]] StreamDomain stream_domain() const noexcept override {
        return description_.stream_domain;
    }
    [[nodiscard]] Locality locality() const noexcept override { return locality_; }
    [[nodiscard]] model::GroupFabricProfile fabric_profile() const noexcept override {
        return description_.fabric;
    }

    [[nodiscard]] std::vector<std::byte> local_endpoint() override {
        if (rank_ != 0 || !has_unique_id_) { return {}; }
        std::vector<std::byte> out(sizeof(ncclUniqueId));
        std::memcpy(out.data(), &unique_id_, sizeof(ncclUniqueId));
        return out;
    }

    void connect(std::span<const std::vector<std::byte>> peer_endpoints,
                 std::chrono::steady_clock::time_point deadline) override {
        if (peer_endpoints.size() != description_.members.size()) {
            throw std::invalid_argument("NcclCollectiveGroup::connect peer_endpoints size mismatch");
        }
        if (peer_endpoints[0].size() != sizeof(ncclUniqueId)) {
            throw std::invalid_argument("NcclCollectiveGroup::connect invalid root ncclUniqueId");
        }
        std::memcpy(&unique_id_, peer_endpoints[0].data(), sizeof(ncclUniqueId));

        DeviceScope scope(device_id_);
        ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
        config.blocking     = 0;
        if (description_.usage == model::GroupUsage::PeerExchange &&
            description_.members.size() == 2) {
            config.maxCTAs = 2;
        }
        const auto world    = static_cast<int>(description_.members.size());
        const auto status   = ncclCommInitRankConfig(&comm_, world, unique_id_,
                                                     static_cast<int>(rank_), &config);
        wait_ready(status, deadline, "ncclCommInitRankConfig");

        // Allocate lightweight device/pinned scratch for variable_all_to_all byte-count exchange.
        const std::size_t world_u = description_.members.size();
        varlen_all_counts_ = DeviceBuffer(device_id_, world_u * world_u * sizeof(std::uint64_t));
        varlen_host_       = PinnedHostBuffer((world_u * world_u + 3U * world_u) * sizeof(std::uint64_t));
    }

    void warmup(const ExecutionView* exec) override {
        if (comm_ == nullptr) { throw std::logic_error("NcclCollectiveGroup::warmup before connect"); }
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("NcclCollectiveGroup::warmup requires valid ExecutionView");
        }
        DeviceScope scope(device_id_);
        const std::size_t world = description_.members.size();
        const std::size_t bytes = std::max<std::size_t>(4096, world * 256);
        DeviceBuffer src(device_id_, bytes);
        DeviceBuffer dst(device_id_, bytes);
        src.fill(0);
        dst.fill(0);
        auto stream = cuda_stream_of(*exec);
        // Prime collective and P2P paths so subsequent CUDA Graph capture has zero lazy allocs.
        if (description_.usage == model::GroupUsage::PeerExchange) {
            const std::uint32_t peer = (rank_ + 1U) % static_cast<std::uint32_t>(world);
            check_nccl(ncclGroupStart(), "NCCL warmup group start");
            check_nccl(ncclSend(src.data(), 256, ncclUint8, static_cast<int>(peer), comm_, stream),
                       "NCCL warmup send");
            check_nccl(ncclRecv(dst.data(), 256, ncclUint8, static_cast<int>(peer), comm_, stream),
                       "NCCL warmup recv");
            wait_op(ncclGroupEnd(), "NCCL warmup group end");
        } else {
            wait_op(ncclAllReduce(src.data(), dst.data(), 256, ncclBfloat16, ncclSum, comm_, stream),
                       "NCCL warmup allreduce");
            wait_op(ncclAllGather(src.data(), dst.data(), 128, ncclUint8, comm_, stream),
                       "NCCL warmup allgather");
            wait_op(ncclReduceScatter(src.data(), dst.data(), 128, ncclBfloat16, ncclSum, comm_, stream),
                       "NCCL warmup reducescatter");
            wait_op(ncclBroadcast(src.data(), dst.data(), 256, ncclUint8, 0, comm_, stream),
                       "NCCL warmup broadcast");
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        check();
    }

    void check() override {
        if (comm_ == nullptr) { return; }
        ncclResult_t async_err = ncclSuccess;
        check_nccl(ncclCommGetAsyncError(comm_, &async_err), "ncclCommGetAsyncError");
        check_nccl(async_err, "NCCL asynchronous error");
    }

    void abort() noexcept override {
        if (comm_ != nullptr) {
            ncclCommAbort(comm_);
            comm_ = nullptr;
        }
    }

    void close(std::chrono::steady_clock::time_point deadline) override {
        if (comm_ == nullptr) { return; }
        wait_ready(ncclCommFinalize(comm_), deadline, "ncclCommFinalize");
        check_nccl(ncclCommDestroy(comm_), "ncclCommDestroy");
        comm_ = nullptr;
    }

    [[nodiscard]] SymmetricWindowHandle register_window(MemorySpan local_span) override {
        validate_memory_span(local_span);
        const auto id = next_window_id_.fetch_add(1, std::memory_order_relaxed);
        void* dev_alias = nullptr;
        if (local_span.kind == MemoryKind::HostPinned && local_span.data != nullptr) {
            CUDA_CHECK(cudaHostGetDevicePointer(&dev_alias, local_span.data, 0));
        } else if (is_device_memory(local_span.kind)) {
            dev_alias = local_span.data;
        }
        return SymmetricWindowHandle{id, local_span, dev_alias};
    }

    void unregister_window(SymmetricWindowHandle /*handle*/) noexcept override {}

    void enqueue(const CollectiveCall& call, ConstMemorySpan source, MemorySpan destination,
                 const ExecutionView* exec, CommExecutionHint /*hint*/) override {
        if (comm_ == nullptr) { throw std::logic_error("NcclCollectiveGroup not connected"); }
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("NcclCollectiveGroup::enqueue requires ExecutionView");
        }
        if (call.count == 0) { return; }
        const void* src_ptr = resolve_gpu_ptr(source);
        void* dst_ptr       = resolve_gpu_ptr_mut(destination);
        const auto nccl_dt  = to_nccl_dtype(call.dtype);
        auto stream         = cuda_stream_of(*exec);
        const auto world    = description_.members.size();

        switch (call.operation) {
        case Collective::AllReduce:
            wait_op(ncclAllReduce(src_ptr, dst_ptr, call.count, nccl_dt,
                                     to_nccl_redop(call.reduction), comm_, stream),
                       "ncclAllReduce");
            return;
        case Collective::Broadcast:
            wait_op(ncclBroadcast(src_ptr, dst_ptr, call.count, nccl_dt,
                                     static_cast<int>(call.root), comm_, stream),
                       "ncclBroadcast");
            return;
        case Collective::AllGather:
            wait_op(ncclAllGather(src_ptr, dst_ptr, call.count, nccl_dt, comm_, stream),
                       "ncclAllGather");
            return;
        case Collective::ReduceScatter:
            wait_op(ncclReduceScatter(src_ptr, dst_ptr, call.count, nccl_dt,
                                         to_nccl_redop(call.reduction), comm_, stream),
                       "ncclReduceScatter");
            return;
        case Collective::AllToAll: {
            const std::size_t elem_bytes = dtype_size(call.dtype);
            const std::size_t slice_bytes = call.count * elem_bytes;
            check_nccl(ncclGroupStart(), "ncclAllToAll group start");
            for (std::size_t p = 0; p < world; ++p) {
                check_nccl(ncclSend(static_cast<const std::byte*>(src_ptr) + p * slice_bytes,
                                    call.count, nccl_dt, static_cast<int>(p), comm_, stream),
                           "ncclAllToAll send");
                check_nccl(ncclRecv(static_cast<std::byte*>(dst_ptr) + p * slice_bytes,
                                    call.count, nccl_dt, static_cast<int>(p), comm_, stream),
                           "ncclAllToAll recv");
            }
            wait_op(ncclGroupEnd(), "ncclAllToAll group end");
            return;
        }
        }
        throw std::invalid_argument("Unsupported Collective operation in NcclCollectiveGroup");
    }

    void exchange(std::span<const PeerTransfer> transfers, const ExecutionView* exec,
                  CommExecutionHint /*hint*/) override {
        if (comm_ == nullptr) { throw std::logic_error("NcclCollectiveGroup not connected"); }
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("NcclCollectiveGroup::exchange requires ExecutionView");
        }
        if (transfers.empty()) { return; }
        auto stream = cuda_stream_of(*exec);
        check_nccl(ncclGroupStart(), "NCCL exchange group start");
        for (const auto& xfer : transfers) {
            if (xfer.peer >= description_.members.size()) {
                ncclGroupEnd();
                throw std::invalid_argument("NCCL exchange peer out of range");
            }
            if (xfer.send.bytes > 0) {
                check_nccl(ncclSend(resolve_gpu_ptr(xfer.send), xfer.send.bytes, ncclUint8,
                                    static_cast<int>(xfer.peer), comm_, stream),
                           "ncclSend");
            }
            if (xfer.receive.bytes > 0) {
                check_nccl(ncclRecv(resolve_gpu_ptr_mut(xfer.receive), xfer.receive.bytes,
                                    ncclUint8, static_cast<int>(xfer.peer), comm_, stream),
                           "ncclRecv");
            }
        }
        wait_op(ncclGroupEnd(), "NCCL exchange group end");
    }

    void variable_all_to_all(const DeviceVarlenAllToAll& desc, const ExecutionView* exec,
                             CommExecutionHint /*hint*/) override {
        if (comm_ == nullptr) { throw std::logic_error("NcclCollectiveGroup not connected"); }
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("NcclCollectiveGroup::variable_all_to_all requires ExecutionView");
        }
        auto stream             = cuda_stream_of(*exec);
        const std::size_t world = description_.members.size();
        // 1. Exchange send_bytes_dev[0..world-1] across all ranks via NCCL AllGather.
        wait_op(ncclAllGather(desc.send_bytes_dev, varlen_all_counts_.data(), world, ncclUint64,
                                 comm_, stream),
                   "NCCL varlen count allgather");
        auto* host_base = reinterpret_cast<std::uint64_t*>(varlen_host_.data());
        auto* all_h     = host_base;
        auto* send_off  = all_h + world * world;
        auto* recv_off  = send_off + world;
        auto* recv_cnt  = recv_off + world;

        CUDA_CHECK(cudaMemcpyAsync(all_h, varlen_all_counts_.data(),
                                   world * world * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                                   stream));
        if (desc.send_offsets_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(send_off, desc.send_offsets_dev,
                                       world * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                                       stream));
        }
        if (desc.recv_offsets_dev != nullptr) {
            CUDA_CHECK(cudaMemcpyAsync(recv_off, desc.recv_offsets_dev,
                                       world * sizeof(std::uint64_t), cudaMemcpyDeviceToHost,
                                       stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<PeerTransfer> transfers;
        transfers.reserve(world);
        for (std::uint32_t peer = 0; peer < world; ++peer) {
            if (peer == rank_) { continue; }
            const std::uint64_t sb = all_h[std::size_t(rank_) * world + peer];
            const std::uint64_t rb = all_h[std::size_t(peer) * world + rank_];
            if ((desc.max_peer_send_bytes > 0 && sb > desc.max_peer_send_bytes) ||
                (desc.max_peer_receive_bytes > 0 && rb > desc.max_peer_receive_bytes)) {
                throw std::runtime_error("NCCL variable_all_to_all exceeded max peer bytes");
            }
            recv_cnt[peer] = rb;
            if (sb == 0 && rb == 0) { continue; }
            PeerTransfer xfer{};
            xfer.peer = peer;
            if (sb > 0) {
                const auto off = desc.send_offsets_dev != nullptr
                                     ? send_off[peer]
                                     : std::size_t(peer) * desc.send_peer_stride;
                xfer.send = ConstMemorySpan{static_cast<const std::byte*>(desc.send_base) + off,
                                            static_cast<std::size_t>(sb), MemoryKind::Device,
                                            device_id_};
            }
            if (rb > 0) {
                const auto off = desc.recv_offsets_dev != nullptr
                                     ? recv_off[peer]
                                     : std::size_t(peer) * desc.recv_peer_stride;
                xfer.receive = MemorySpan{static_cast<std::byte*>(desc.recv_base) + off,
                                          static_cast<std::size_t>(rb), MemoryKind::Device,
                                          device_id_};
            }
            transfers.push_back(xfer);
        }

        if (desc.recv_bytes_dev != nullptr) {
            if (rank_ > 0) {
                CUDA_CHECK(cudaMemcpyAsync(desc.recv_bytes_dev, recv_cnt,
                                           std::size_t(rank_) * sizeof(std::uint64_t),
                                           cudaMemcpyHostToDevice, stream));
            }
            if (rank_ + 1U < world) {
                CUDA_CHECK(cudaMemcpyAsync(desc.recv_bytes_dev + rank_ + 1U,
                                           recv_cnt + rank_ + 1U,
                                           (world - rank_ - 1U) * sizeof(std::uint64_t),
                                           cudaMemcpyHostToDevice, stream));
            }
        }
        if (!transfers.empty()) { exchange(transfers, exec, {}); }
    }

private:
    const void* resolve_gpu_ptr(ConstMemorySpan span) const {
        if (span.kind == MemoryKind::HostPinned) {
            void* dev = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev, const_cast<std::byte*>(span.data), 0));
            return dev;
        }
        return span.data;
    }

    void* resolve_gpu_ptr_mut(MemorySpan span) const {
        if (span.kind == MemoryKind::HostPinned) {
            void* dev = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dev, span.data, 0));
            return dev;
        }
        return span.data;
    }

    void wait_op(ncclResult_t status, const char* op) const {
        wait_ready(status, std::chrono::steady_clock::now() + std::chrono::seconds(60), op);
    }

    void wait_ready(ncclResult_t status, std::chrono::steady_clock::time_point deadline,
                    const char* op) const {
        check_nccl(status, op);
        while (status == ncclInProgress) {
            if (stop_->load(std::memory_order_acquire)) {
                throw std::runtime_error("NcclCollectiveGroup stopped during " + std::string(op));
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("NcclCollectiveGroup timed out during " + std::string(op));
            }
            check_nccl(ncclCommGetAsyncError(comm_, &status), op);
            if (status == ncclInProgress) { std::this_thread::yield(); }
        }
    }

    model::GroupDescription description_;
    std::uint32_t rank_     = 0;
    std::int32_t device_id_ = 0;
    Locality locality_{};
    GroupRequirements requirements_{};
    std::shared_ptr<std::atomic<bool>> stop_;
    ncclUniqueId unique_id_{};
    bool has_unique_id_ = false;
    ncclComm_t comm_    = nullptr;
    DeviceBuffer varlen_all_counts_;
    PinnedHostBuffer varlen_host_;
    std::atomic<std::uint64_t> next_window_id_{1};
};

class NcclCommPlugin final : public CommBackendPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "nccl"; }

    [[nodiscard]] int priority(const CommGroupCreateParams& params) const noexcept override {
        if (params.description.members.size() < 2) { return -1; }
        return 100;
    }

    [[nodiscard]] std::unique_ptr<CollectiveGroup>
    create_group(const CommGroupCreateParams& params) const override {
        return std::make_unique<NcclCollectiveGroup>(params);
    }
};

} // namespace

namespace detail {
std::shared_ptr<CommBackendPlugin> make_nccl_comm_plugin() {
    return std::make_shared<NcclCommPlugin>();
}
} // namespace detail

} // namespace ninfer::comm
