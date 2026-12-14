#include "comm/internal_plugins.h"
#include "comm/transports/warmup.h"
#include "comm/transports/nccl/varlen_a2a.h"
#include "comm/transports/window_table.h"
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

ncclDataType_t to_nccl_dtype(DType dtype, bool allow_byte_fp8 = false) {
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
    case DType::FP8_E4M3FN:
        if (allow_byte_fp8) { return ncclUint8; }
        throw std::invalid_argument("NCCL reduction on FP8_E4M3FN is not supported");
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
    NcclCollectiveGroup(const CommGroupCreateParams& params, std::string backend_label)
        : backend_label_(std::move(backend_label)), description_(params.description),
          rank_(params.local_group_rank), device_id_(params.device_id), locality_(params.locality),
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

    ~NcclCollectiveGroup() override {
        abort();
        release_device_resources();
    }

    [[nodiscard]] std::string_view backend_name() const noexcept override { return backend_label_; }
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

        // Probe NCCL/ixCCL Device API (intra-node LSA / inter-node GIN) for zero-host-sync A2A.
        device_varlen_ = nccl_detail::try_init_device_varlen(
            comm_, rank_, static_cast<std::uint32_t>(description_.members.size()), device_id_);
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
        detail::warmup_collectives(*this, stream, stop_, [&] {
            // Prime collective and P2P paths so subsequent CUDA Graph capture has zero lazy allocs.
            if (description_.usage == model::GroupUsage::PeerExchange) {
                const std::uint32_t send_peer = (rank_ + 1U) % static_cast<std::uint32_t>(world);
                const std::uint32_t recv_peer =
                    (rank_ + static_cast<std::uint32_t>(world) - 1U) % static_cast<std::uint32_t>(world);
                check_nccl(ncclGroupStart(), "NCCL warmup group start");
                check_nccl(
                    ncclSend(src.data(), 256, ncclUint8, static_cast<int>(send_peer), comm_, stream),
                    "NCCL warmup send");
                check_nccl(
                    ncclRecv(dst.data(), 256, ncclUint8, static_cast<int>(recv_peer), comm_, stream),
                    "NCCL warmup recv");
                wait_op(ncclGroupEnd(), "NCCL warmup group end");
            } else {
                wait_op(ncclAllReduce(src.data(), dst.data(), 256, ncclBfloat16, ncclSum, comm_, stream),
                        "NCCL warmup allreduce");
                wait_op(ncclAllGather(src.data(), dst.data(), 128, ncclUint8, comm_, stream),
                        "NCCL warmup allgather");
                wait_op(ncclReduceScatter(src.data(), dst.data(), 128, ncclBfloat16, ncclSum, comm_,
                                          stream),
                        "NCCL warmup reducescatter");
                wait_op(ncclBroadcast(src.data(), dst.data(), 256, ncclUint8, 0, comm_, stream),
                        "NCCL warmup broadcast");
#ifdef ncclAlltoAll
                wait_op(ncclAlltoAll(src.data(), dst.data(), 128, ncclUint8, comm_, stream),
                        "NCCL warmup alltoall");
#endif
            }
        });
    }

    [[nodiscard]] std::exception_ptr async_error() const noexcept override {
        if (comm_ == nullptr) { return {}; }
        try {
            ncclResult_t async_err = ncclSuccess;
            check_nccl(ncclCommGetAsyncError(comm_, &async_err), "ncclCommGetAsyncError");
            check_nccl(async_err, "NCCL asynchronous error");
            return {};
        } catch (...) {
            return std::current_exception();
        }
    }

    void release_device_resources() noexcept {
        sym_windows_.clear([this](auto& entry) {
            nccl_detail::free_nccl_window(comm_, entry.reg);
        });
        nccl_detail::destroy_device_varlen(comm_, device_varlen_);
    }

    void abort() noexcept override {
        // Device API cleanup can synchronize. Defer it until all groups have been
        // aborted and the owner has retired the streams that reference the windows.
        if (comm_ != nullptr) {
            ncclCommAbort(comm_);
            comm_ = nullptr;
        }
    }

    void close(std::chrono::steady_clock::time_point deadline) override {
        if (comm_ == nullptr) { return; }
        release_device_resources();
        wait_ready(ncclCommFinalize(comm_), deadline, "ncclCommFinalize");
        check_nccl(ncclCommDestroy(comm_), "ncclCommDestroy");
        comm_ = nullptr;
    }

    [[nodiscard]] bool accepts_requirement(const GroupRequirements& req) const noexcept override {
        return !req.variable_all_to_all.has_value() || (device_varlen_ != nullptr);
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

    [[nodiscard]] SymmetricWindowHandle alloc_symmetric_window(std::size_t bytes,
                                                               std::int32_t device_id) override {
        if (comm_ == nullptr || !device_varlen_) {
            throw std::logic_error(
                "NcclCollectiveGroup: device-native symmetric window is unavailable on this fabric "
                "(ncclCommQueryProperties.deviceApiSupport=0; e.g. no GDR/LSA). Use ep_dense_agrs "
                "or a native device-varlen transport.");
        }
        auto reg = nccl_detail::alloc_nccl_window(comm_, bytes, device_id);
        const auto id = next_window_id_.fetch_add(1, std::memory_order_relaxed);
        MemorySpan span{static_cast<std::byte*>(reg.ptr), bytes, MemoryKind::Device, device_id};
        try {
            sym_windows_.add({id, reg});
        } catch (...) {
            nccl_detail::free_nccl_window(comm_, reg);
            throw;
        }
        return SymmetricWindowHandle{id, span, reg.ptr};
    }

    void free_symmetric_window(SymmetricWindowHandle handle) noexcept override {
        if (!handle) { return; }
        sym_windows_.remove(handle.id, [this](auto& entry) {
            nccl_detail::free_nccl_window(comm_, entry.reg);
        });
    }

    void enqueue(const CollectiveCall& call, ConstMemorySpan source, MemorySpan destination,
                 const ExecutionView* exec, CommExecutionHint /*hint*/) override {
        if (comm_ == nullptr) { throw std::logic_error("NcclCollectiveGroup not connected"); }
        if (exec == nullptr || !exec->valid()) {
            throw std::invalid_argument("NcclCollectiveGroup::enqueue requires ExecutionView");
        }
        if (call.count == 0) { return; }
        const void* src_ptr = resolve_gpu_ptr(source);
        void* dst_ptr       = resolve_gpu_ptr_mut(destination);
        const bool is_non_reducing =
            (call.operation == Collective::AllGather || call.operation == Collective::Broadcast ||
             call.operation == Collective::AllToAll);
        const auto nccl_dt  = to_nccl_dtype(call.dtype, is_non_reducing);
        auto stream         = cuda_stream_of(*exec);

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
#ifdef ncclAlltoAll
            wait_op(ncclAlltoAll(src_ptr, dst_ptr, call.count, nccl_dt, comm_, stream),
                    "ncclAlltoAll");
#else
            const std::size_t world       = description_.members.size();
            const std::size_t elem_bytes  = dtype_size(call.dtype);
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
#endif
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
        if (!device_varlen_) {
            throw std::logic_error(
                "NcclCollectiveGroup::variable_all_to_all requires NCCL/ixCCL Device API "
                "(LSA or GIN); host-synced fallbacks are prohibited. Use ep_dense_agrs or a "
                "native device-varlen transport.");
        }
        void* send_win = nullptr;
        void* recv_win = nullptr;
        sym_windows_.read([&](auto windows) {
            for (const auto& entry : windows) {
                if (entry.reg.ptr == desc.send_base) send_win = entry.reg.window_opaque;
                if (entry.reg.ptr == desc.recv_base) recv_win = entry.reg.window_opaque;
                if (send_win && recv_win) break;
            }
        });
        if (send_win == nullptr || recv_win == nullptr) {
            throw std::invalid_argument(
                "NcclCollectiveGroup::variable_all_to_all requires buffers allocated via "
                "alloc_symmetric_window()");
        }
        nccl_detail::launch_device_varlen_a2a(*device_varlen_, send_win, recv_win, desc,
                                              cuda_stream_of(*exec));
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
        check_nccl(status, op);
    }

    std::string backend_label_;
    model::GroupDescription description_;
    std::uint32_t rank_     = 0;
    std::int32_t device_id_ = 0;
    Locality locality_{};
    GroupRequirements requirements_{};
    std::shared_ptr<std::atomic<bool>> stop_;
    ncclUniqueId unique_id_{};
    bool has_unique_id_ = false;
    ncclComm_t comm_    = nullptr;
    struct OwnedWinEntry {
        std::uint64_t id = 0;
        nccl_detail::NcclRegisteredWindow reg{};
    };
    nccl_detail::DeviceVarlenPtr device_varlen_;
    detail::WindowTable<OwnedWinEntry> sym_windows_;
    std::atomic<std::uint64_t> next_window_id_{1};
};

class NcclCommPlugin final : public CommBackendPlugin {
public:
    explicit NcclCommPlugin(std::string plugin_name) : name_(std::move(plugin_name)) {}

    [[nodiscard]] std::string_view name() const noexcept override { return name_; }

    [[nodiscard]] int priority(const CommGroupCreateParams& params) const noexcept override {
        if (params.description.members.size() < 2) { return -1; }
        return 100;
    }

    [[nodiscard]] std::unique_ptr<CollectiveGroup>
    create_group(const CommGroupCreateParams& params) const override {
        return std::make_unique<NcclCollectiveGroup>(params, name_);
    }

private:
    std::string name_;
};

} // namespace

namespace detail {
std::shared_ptr<CommBackendPlugin> make_nccl_comm_plugin(std::string_view label) {
    return std::make_shared<NcclCommPlugin>(std::string(label));
}
} // namespace detail

} // namespace ninfer::comm
