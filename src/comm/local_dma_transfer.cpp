#include "ninfer/comm/transfer.h"
#include "ninfer/core/transfer.h"

#if NINFER_HAS_GPU
#include "ninfer/core/device.h"
#endif

#include <atomic>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::comm {

struct LocalDmaTransferEngine::Impl {
    MemorySpan device_arena;
    MemorySpan host_arena;
    std::mutex mu;
    std::atomic<std::size_t> in_flight{0};
    std::atomic<std::uint64_t> completed_jobs{0};
    std::atomic<std::uint64_t> completed_bytes{0};

#if NINFER_HAS_GPU
    struct PendingJob {
        std::uint64_t transfer_id = 0;
        CompletionEvent event;
        std::size_t bytes = 0;
    };

    DeviceContext& device_ctx;
    CopyBatch batch;
    std::deque<PendingJob> pending;
    std::vector<CompletionEvent> free_events;
    std::vector<std::uint64_t> immediate_completed;

    Impl(DeviceContext& ctx, MemorySpan dev, MemorySpan host, std::size_t cap)
        : device_arena(dev), host_arena(host), device_ctx(ctx), batch(ctx.device_id(), cap) {
        validate_memory_span(device_arena);
        if (!is_device_memory(device_arena.kind) || device_arena.device_id != ctx.device_id()) {
            throw std::invalid_argument(
                "LocalDmaTransferEngine requires a Device Arena matching DeviceContext");
        }
        if (!host_arena.empty()) {
            validate_memory_span(host_arena);
            if (host_arena.kind != MemoryKind::HostPinned) {
                throw std::invalid_argument(
                    "LocalDmaTransferEngine requires HostPinned memory for async Host Arena");
            }
        }
        free_events.reserve(kMaxInFlightTransferEvents);
        immediate_completed.reserve(kMaxInFlightTransferEvents);
        for (std::size_t i = 0; i < kMaxInFlightTransferEvents; ++i) {
            free_events.emplace_back(ctx);
        }
    }

    ~Impl() {
        std::lock_guard<std::mutex> lock(mu);
        for (auto& job : pending) {
            try {
                job.event.synchronize();
            } catch (...) {}
        }
        pending.clear();
        in_flight.store(0, std::memory_order_relaxed);
    }

    bool resolve_span(context::StorageTier tier, std::uint64_t offset, std::size_t bytes,
                      MemorySpan& out) const noexcept {
        const MemorySpan& base = (tier == context::StorageTier::Device) ? device_arena : host_arena;
        if (offset > base.bytes || bytes > base.bytes - offset) { return false; }
        out = MemorySpan{bytes ? base.data + offset : base.data, bytes, base.kind, base.device_id};
        return true;
    }

    bool submit(std::uint64_t transfer_id, std::span<const context::TransferCopy> copies) {
        std::lock_guard<std::mutex> lock(mu);
        batch.clear();
        std::size_t total_bytes  = 0;
        bool has_gpu_transfers   = false;
        const auto transfer_view = device_ctx.transfer_view();

        for (const auto& cp : copies) {
            if (cp.bytes == 0) { continue; }
            MemorySpan src_span;
            MemorySpan dst_span;
            if (!resolve_span(cp.src_tier, cp.src_offset, cp.bytes, src_span) ||
                !resolve_span(cp.dst_tier, cp.dst_offset, cp.bytes, dst_span)) {
                return false;
            }
            total_bytes += cp.bytes;
            if (!is_device_memory(src_span.kind) && !is_device_memory(dst_span.kind)) {
                copy_bytes(dst_span, src_span);
                continue;
            }
            has_gpu_transfers = true;
            if (!batch.try_append(dst_span, src_span)) {
                batch.submit(transfer_view);
                batch.clear();
                if (!batch.try_append(dst_span, src_span)) { return false; }
            }
        }

        if (!has_gpu_transfers && pending.empty()) {
            immediate_completed.push_back(transfer_id);
            completed_jobs.fetch_add(1, std::memory_order_relaxed);
            completed_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
            return true;
        }

        if (has_gpu_transfers) { batch.submit(transfer_view); }
        batch.clear();

        if (free_events.empty()) { reclaim(immediate_completed, true); }
        auto ev = std::move(free_events.back());
        free_events.pop_back();
        ev.record(transfer_view);
        pending.push_back(PendingJob{transfer_id, std::move(ev), total_bytes});
        in_flight.store(pending.size(), std::memory_order_relaxed);
        return true;
    }

    void reclaim(std::vector<std::uint64_t>& done, bool need_event) {
        while (!pending.empty()) {
            auto& job = pending.front();
            if (!job.event.ready()) {
                if (!need_event || !free_events.empty()) { break; }
                job.event.synchronize();
            }
            done.push_back(job.transfer_id);
            completed_jobs.fetch_add(1, std::memory_order_relaxed);
            completed_bytes.fetch_add(job.bytes, std::memory_order_relaxed);
            free_events.push_back(std::move(job.event));
            pending.pop_front();
        }
    }

    std::vector<std::uint64_t> poll() {
        std::lock_guard<std::mutex> lock(mu);
        auto done = immediate_completed;
        immediate_completed.clear();
        reclaim(done, false);
        in_flight.store(pending.size(), std::memory_order_relaxed);
        return done;
    }

    void sync() {
        std::lock_guard<std::mutex> lock(mu);
        for (auto& job : pending) { job.event.synchronize(); }
    }
#else
    Impl(DeviceContext&, MemorySpan, MemorySpan, std::size_t) {
        throw std::logic_error("LocalDmaTransferEngine is unavailable in cpu-only builds");
    }
    bool submit(std::uint64_t, std::span<const context::TransferCopy>) { return false; }
    std::vector<std::uint64_t> poll() { return {}; }
    void sync() {}
#endif
};

LocalDmaTransferEngine::LocalDmaTransferEngine(DeviceContext& device_ctx, MemorySpan device_arena,
                                               MemorySpan host_arena, std::size_t batch_capacity)
    : impl_(std::make_unique<Impl>(device_ctx, device_arena, host_arena, batch_capacity)) {}

LocalDmaTransferEngine::~LocalDmaTransferEngine() = default;

bool LocalDmaTransferEngine::submit_copies(std::uint64_t transfer_id,
                                           std::span<const context::TransferCopy> copies) {
    return impl_->submit(transfer_id, copies);
}

std::vector<std::uint64_t> LocalDmaTransferEngine::poll_completed() { return impl_->poll(); }

void LocalDmaTransferEngine::synchronize() { impl_->sync(); }

std::size_t LocalDmaTransferEngine::in_flight_count() const noexcept {
    return impl_->in_flight.load(std::memory_order_relaxed);
}

std::uint64_t LocalDmaTransferEngine::completed_jobs() const noexcept {
    return impl_->completed_jobs.load(std::memory_order_relaxed);
}

std::uint64_t LocalDmaTransferEngine::completed_bytes() const noexcept {
    return impl_->completed_bytes.load(std::memory_order_relaxed);
}

} // namespace ninfer::comm
