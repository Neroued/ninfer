#include "comm/internal_plugins.h"
#include "ninfer/core/buffer.h"
#include "ninfer/comm/collective.h"
#include "ninfer/core/transfer.h"

#if NINFER_HAS_GPU
#include "ninfer/core/device.h"
#endif

#include <atomic>
#include <stdexcept>

namespace ninfer::comm {
namespace {

class NoopCollectiveGroup final : public CollectiveGroup {
public:
    NoopCollectiveGroup(const model::GroupDescription& description, Locality locality)
        : description_(description), locality_(locality) {
        if (description.members.size() > 1) {
            throw std::invalid_argument("NoopCollectiveGroup only supports single-rank groups");
        }
    }

    [[nodiscard]] std::string_view backend_name() const noexcept override { return "noop"; }
    [[nodiscard]] model::GroupId group_id() const noexcept override { return description_.id; }
    [[nodiscard]] std::uint32_t rank() const noexcept override { return 0; }
    [[nodiscard]] std::uint32_t size() const noexcept override { return 1; }
    [[nodiscard]] StreamDomain stream_domain() const noexcept override {
        return description_.stream_domain;
    }
    [[nodiscard]] Locality locality() const noexcept override { return locality_; }
    [[nodiscard]] model::GroupFabricProfile fabric_profile() const noexcept override {
        return description_.fabric;
    }

    [[nodiscard]] bool accepts_requirement(const GroupRequirements& /*req*/) const noexcept override {
        return true;
    }

    [[nodiscard]] SymmetricWindowHandle alloc_symmetric_window(std::size_t bytes,
                                                               std::int32_t device_id) override {
        const std::size_t alloc_b = std::max<std::size_t>(bytes, 256U);
        const auto id             = next_window_id_.fetch_add(1, std::memory_order_relaxed);
#if NINFER_HAS_GPU
        if (device_id >= 0) {
            DeviceBuffer buf(device_id, alloc_b);
            buf.fill(0);
            MemorySpan span{buf.data(), bytes, MemoryKind::Device, device_id};
            std::lock_guard<std::mutex> lock(win_mu_);
            gpu_windows_.emplace(id, std::move(buf));
            return SymmetricWindowHandle{id, span, span.data};
        }
#else
        (void)device_id;
#endif
        std::vector<std::byte> cpu_buf(alloc_b, std::byte{0});
        MemorySpan span{cpu_buf.data(), bytes, MemoryKind::Cpu, -1};
        std::lock_guard<std::mutex> lock(win_mu_);
        cpu_windows_.emplace(id, std::move(cpu_buf));
        return SymmetricWindowHandle{id, span, nullptr};
    }

    void free_symmetric_window(SymmetricWindowHandle handle) noexcept override {
        if (!handle) { return; }
        std::lock_guard<std::mutex> lock(win_mu_);
#if NINFER_HAS_GPU
        gpu_windows_.erase(handle.id);
#endif
        cpu_windows_.erase(handle.id);
    }

    [[nodiscard]] SymmetricWindowHandle register_window(MemorySpan local_span) override {
        validate_memory_span(local_span);
        const auto id = next_window_id_.fetch_add(1, std::memory_order_relaxed);
        return SymmetricWindowHandle{id, local_span, nullptr};
    }

    void unregister_window(SymmetricWindowHandle /*handle*/) noexcept override {}

    void enqueue(const CollectiveCall& call, ConstMemorySpan source, MemorySpan destination,
                 const ExecutionView* exec, CommExecutionHint /*hint*/) override {
        validate_memory_span(source);
        validate_memory_span(destination);
        const std::size_t elem_bytes = dtype_size(call.dtype);
        if (elem_bytes == 0) {
            throw std::invalid_argument("CollectiveCall requires byte-addressable DType");
        }
        const std::size_t bytes = call.count * elem_bytes;
        if (bytes == 0) { return; }
        if (source.bytes < bytes || destination.bytes < bytes) {
            throw std::out_of_range("CollectiveCall span smaller than requested byte count");
        }
        if (source.data == destination.data && source.kind == destination.kind &&
            source.device_id == destination.device_id) {
            return;
        }
        const auto src_slice = source.subspan(0, bytes);
        const auto dst_slice = destination.subspan(0, bytes);
        if (!is_device_memory(src_slice.kind) && !is_device_memory(dst_slice.kind)) {
            copy_bytes(dst_slice, src_slice);
            return;
        }
#if NINFER_HAS_GPU
        if (exec == nullptr) {
            throw std::invalid_argument("device NoopCollectiveGroup copy requires ExecutionView");
        }
        copy_bytes_async(dst_slice, src_slice, *exec);
#else
        (void)exec;
        throw std::logic_error("device collective copy unavailable in cpu-only builds");
#endif
    }

    void exchange(std::span<const PeerTransfer> transfers, const ExecutionView* /*exec*/,
                  CommExecutionHint /*hint*/) override {
        for (const auto& t : transfers) {
            if (t.peer != 0) {
                throw std::invalid_argument("NoopCollectiveGroup cannot exchange with remote peer");
            }
        }
    }

    void variable_all_to_all(const DeviceVarlenAllToAll& /*desc*/, const ExecutionView* /*exec*/,
                             CommExecutionHint /*hint*/) override {}

private:
    model::GroupDescription description_;
    Locality locality_;
    std::atomic<std::uint64_t> next_window_id_{1};
    std::mutex win_mu_;
#if NINFER_HAS_GPU
    std::unordered_map<std::uint64_t, DeviceBuffer> gpu_windows_;
#endif
    std::unordered_map<std::uint64_t, std::vector<std::byte>> cpu_windows_;
};

class NoopCommPlugin final : public CommBackendPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "noop"; }

    [[nodiscard]] int priority(const CommGroupCreateParams& params) const noexcept override {
        if (params.description.members.size() > 1) { return -1; }
        return 1000;
    }

    [[nodiscard]] std::unique_ptr<CollectiveGroup>
    create_group(const CommGroupCreateParams& params) const override {
        return make_noop_collective_group(params.description, params.locality);
    }
};

} // namespace

std::unique_ptr<CollectiveGroup>
make_noop_collective_group(const model::GroupDescription& description, Locality locality) {
    return std::make_unique<NoopCollectiveGroup>(description, locality);
}

namespace detail {
std::shared_ptr<CommBackendPlugin> make_noop_comm_plugin() {
    return std::make_shared<NoopCommPlugin>();
}
} // namespace detail

} // namespace ninfer::comm
