#include "ninfer/comm/pipeline_link.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/transfer.h"

#if NINFER_HAS_GPU
#include "ninfer/core/device.h"
#endif

#include <stdexcept>
#include <vector>

namespace ninfer::comm {

namespace {
std::size_t align256(std::size_t n) noexcept { return (n + 255U) & ~std::size_t(255U); }
} // namespace

struct PpStageLink::Impl {
    CollectiveGroup& group;
    std::uint32_t peer       = 0;
    std::uint32_t slots      = 0;
    std::size_t stride_bytes = 0;
    std::size_t raw_slot_bytes = 0;
    std::int32_t device_id   = -1;
    bool use_host_pinned     = false;

    HostBuffer cpu_send_buf;
    HostBuffer cpu_recv_buf;
#if NINFER_HAS_GPU
    PinnedHostBuffer pinned_send_buf;
    PinnedHostBuffer pinned_recv_buf;
    DeviceBuffer dev_send_buf;
    DeviceBuffer dev_recv_buf;
    std::vector<CompletionEvent> send_ready_events;
    std::vector<CompletionEvent> recv_done_events;
    std::vector<CompletionEvent> send_done_events;
    std::vector<CompletionEvent> consumer_done_events;
    std::uint32_t frame = UINT32_MAX;
#endif
    MemorySpan send_base{};
    MemorySpan recv_base{};
    MemorySpan send_device_base{};
    MemorySpan recv_device_base{};
    ScopedSymmetricWindow send_window;
    ScopedSymmetricWindow recv_window;

    Impl(CollectiveGroup& g, std::uint32_t peer_rank, std::size_t slot_bytes,
         std::uint32_t num_slots, const DeviceContext* device)
        : group(g), peer(peer_rank), slots(num_slots), stride_bytes(align256(slot_bytes)),
          raw_slot_bytes(slot_bytes) {
        if (slots == 0 || slot_bytes == 0) {
            throw std::invalid_argument("PpStageLink requires positive slot_bytes and num_slots");
        }
        if (peer >= group.size()) {
            throw std::invalid_argument("PpStageLink peer_rank out of range");
        }
        const std::size_t total = static_cast<std::size_t>(slots) * stride_bytes;
#if NINFER_HAS_GPU
        if (device != nullptr) {
            device_id = device->device_id();
            // On unified-memory targets (e.g. DGX Spark GB10), HostPinned mapped buffers reside in
            // coherent LPDDR5X at full GPU bandwidth AND support zero-bounce direct ibv_reg_mr!
            use_host_pinned = device->properties().memory_profile.shared_physical_memory;
            if (use_host_pinned) {
                pinned_send_buf = PinnedHostBuffer(total);
                pinned_recv_buf = PinnedHostBuffer(total);
                send_base       = pinned_send_buf.span();
                recv_base       = pinned_recv_buf.span();
                const auto sv   = pinned_send_buf.mapped_view(device_id);
                const auto rv   = pinned_recv_buf.mapped_view(device_id);
                send_device_base = {static_cast<std::byte*>(const_cast<void*>(sv.device_address)),
                                    total, MemoryKind::Device, device_id};
                recv_device_base = {static_cast<std::byte*>(const_cast<void*>(rv.device_address)),
                                    total, MemoryKind::Device, device_id};
            } else {
                dev_send_buf     = DeviceBuffer(device_id, total);
                dev_recv_buf     = DeviceBuffer(device_id, total);
                send_base        = dev_send_buf.span();
                recv_base        = dev_recv_buf.span();
                send_device_base = send_base;
                recv_device_base = recv_base;
            }
            send_ready_events.reserve(slots);
            recv_done_events.reserve(slots);
            send_done_events.reserve(slots);
            consumer_done_events.reserve(slots);
            for (std::uint32_t i = 0; i < slots; ++i) {
                send_ready_events.emplace_back(*device);
                recv_done_events.emplace_back(*device);
                send_done_events.emplace_back(*device);
                consumer_done_events.emplace_back(*device);
            }
        } else {
            cpu_send_buf     = HostBuffer(total);
            cpu_recv_buf     = HostBuffer(total);
            send_base        = cpu_send_buf.span();
            recv_base        = cpu_recv_buf.span();
            send_device_base = send_base;
            recv_device_base = recv_base;
        }
#else
        (void)device;
        cpu_send_buf     = HostBuffer(total);
        cpu_recv_buf     = HostBuffer(total);
        send_base        = cpu_send_buf.span();
        recv_base        = cpu_recv_buf.span();
        send_device_base = send_base;
        recv_device_base = recv_base;
#endif
        send_window = ScopedSymmetricWindow(group, send_base);
        recv_window = ScopedSymmetricWindow(group, recv_base);
    }

    MemorySpan send_slot(std::uint32_t slot) const {
        if (slot >= slots) { throw std::out_of_range("PpStageLink send slot out of range"); }
        return send_device_base.subspan(static_cast<std::size_t>(slot) * stride_bytes, raw_slot_bytes);
    }

    MemorySpan recv_slot(std::uint32_t slot) const {
        if (slot >= slots) { throw std::out_of_range("PpStageLink recv slot out of range"); }
        return recv_device_base.subspan(static_cast<std::size_t>(slot) * stride_bytes, raw_slot_bytes);
    }
};

PpStageLink::PpStageLink(CollectiveGroup& group, std::uint32_t peer_rank, std::size_t slot_bytes,
                         std::uint32_t num_slots, const DeviceContext* device)
    : impl_(std::make_unique<Impl>(group, peer_rank, slot_bytes, num_slots, device)) {}

PpStageLink::~PpStageLink() = default;
PpStageLink::PpStageLink(PpStageLink&&) noexcept = default;
PpStageLink& PpStageLink::operator=(PpStageLink&&) noexcept = default;

std::uint32_t PpStageLink::peer_rank() const noexcept { return impl_->peer; }
std::uint32_t PpStageLink::num_slots() const noexcept { return impl_->slots; }
std::size_t PpStageLink::slot_bytes() const noexcept { return impl_->raw_slot_bytes; }

MemorySpan PpStageLink::send_slot_span(std::uint32_t slot) const { return impl_->send_slot(slot); }
MemorySpan PpStageLink::recv_slot_span(std::uint32_t slot) const { return impl_->recv_slot(slot); }

void PpStageLink::send_direct(std::uint32_t slot, ConstMemorySpan payload,
                              const ExecutionView& compute_exec, const ExecutionView& pipeline_exec,
                              CommExecutionHint hint) {
    if (slot >= impl_->slots) { throw std::out_of_range("PpStageLink::send_direct slot"); }
    if (payload.bytes == 0) { return; }
#if NINFER_HAS_GPU
    if (impl_->device_id >= 0 && compute_exec.native_stream() != pipeline_exec.native_stream()) {
        impl_->send_ready_events[slot].record(compute_exec);
        impl_->send_ready_events[slot].wait(pipeline_exec);
    }
#else
    (void)compute_exec;
#endif
    const PeerTransfer xfer{impl_->peer, payload, {}};
    impl_->group.exchange(std::span<const PeerTransfer>{&xfer, 1}, &pipeline_exec, hint);
}

void PpStageLink::receive_direct(std::uint32_t slot, MemorySpan payload,
                                 const ExecutionView& pipeline_exec,
                                 const ExecutionView& compute_exec, CommExecutionHint hint) {
    if (slot >= impl_->slots) { throw std::out_of_range("PpStageLink::receive_direct slot"); }
    if (payload.bytes == 0) { return; }
    const PeerTransfer xfer{impl_->peer, {}, payload};
    impl_->group.exchange(std::span<const PeerTransfer>{&xfer, 1}, &pipeline_exec, hint);
#if NINFER_HAS_GPU
    if (impl_->device_id >= 0 && compute_exec.native_stream() != pipeline_exec.native_stream()) {
        impl_->recv_done_events[slot].record(pipeline_exec);
        impl_->recv_done_events[slot].wait(compute_exec);
    }
#else
    (void)compute_exec;
#endif
}

void PpStageLink::wait_send(std::uint32_t slot, const ExecutionView& compute_exec) {
#if NINFER_HAS_GPU
    impl_->send_done_events[slot].wait(compute_exec);
#else
    (void)slot;
    (void)compute_exec;
#endif
}

void PpStageLink::release_receive(std::uint32_t slot, const ExecutionView& compute_exec) {
#if NINFER_HAS_GPU
    impl_->consumer_done_events[slot].record(compute_exec);
#else
    (void)slot;
    (void)compute_exec;
#endif
}

void PpStageLink::begin_frame(std::uint32_t slot, const ExecutionView& compute_exec,
                              const ExecutionView& pipeline_exec) {
#if NINFER_HAS_GPU
    impl_->frame = slot;
    if (impl_->peer == 1U) {
        wait_send(slot, compute_exec);
    } else {
        impl_->consumer_done_events[slot].wait(pipeline_exec);
    }
#else
    (void)slot;
    (void)compute_exec;
    (void)pipeline_exec;
#endif
}

void PpStageLink::end_frame(const ExecutionView& compute_exec) {
#if NINFER_HAS_GPU
    if (impl_->peer == 0U) release_receive(impl_->frame, compute_exec);
    impl_->frame = UINT32_MAX;
#else
    (void)compute_exec;
#endif
}

void PpStageLink::send_packed(std::uint32_t slot, std::span<const ConstMemorySpan> fields,
                              const ExecutionView& compute_exec, const ExecutionView& pipeline_exec,
                              CommExecutionHint hint) {
    if (slot >= impl_->slots) { throw std::out_of_range("PpStageLink::send_packed slot"); }
#if NINFER_HAS_GPU
    if (impl_->frame != UINT32_MAX) {
        send_direct(impl_->frame, fields.front(), compute_exec, pipeline_exec, hint);
        impl_->send_done_events[impl_->frame].record(pipeline_exec);
        return;
    }
#endif
    std::size_t off = 0;
    auto dst_slot   = impl_->send_slot(slot);
    for (const auto& f : fields) {
        if (off + f.bytes > impl_->raw_slot_bytes) {
            throw std::out_of_range("PpStageLink::send_packed exceeds slot_bytes");
        }
        if (f.bytes > 0) {
#if NINFER_HAS_GPU
            if (impl_->device_id >= 0) {
                copy_bytes_async(dst_slot.subspan(off, f.bytes), f, compute_exec);
            } else {
                copy_bytes(dst_slot.subspan(off, f.bytes), f);
            }
#else
            copy_bytes(dst_slot.subspan(off, f.bytes), f);
#endif
            off += f.bytes;
        }
    }
    if (off == 0) { return; }
    // The registered host window and this GPU alias share the same slot offset.
    send_direct(slot, dst_slot.subspan(0, off), compute_exec, pipeline_exec, hint);
}

void PpStageLink::receive_packed(std::uint32_t slot, std::span<const MemorySpan> fields,
                                 const ExecutionView& pipeline_exec,
                                 const ExecutionView& compute_exec, CommExecutionHint hint) {
    if (slot >= impl_->slots) { throw std::out_of_range("PpStageLink::receive_packed slot"); }
#if NINFER_HAS_GPU
    if (impl_->frame != UINT32_MAX) {
        receive_direct(impl_->frame, fields.front(), pipeline_exec, compute_exec, hint);
        return;
    }
#endif
    std::size_t total = 0;
    for (const auto& f : fields) { total += f.bytes; }
    if (total > impl_->raw_slot_bytes) {
        throw std::out_of_range("PpStageLink::receive_packed exceeds slot_bytes");
    }
    if (total == 0) { return; }
    auto src_slot = impl_->recv_slot(slot);
    receive_direct(slot, src_slot.subspan(0, total), pipeline_exec, compute_exec, hint);
    std::size_t off = 0;
    for (const auto& f : fields) {
        if (f.bytes > 0) {
#if NINFER_HAS_GPU
            if (impl_->device_id >= 0) {
                copy_bytes_async(f, src_slot.subspan(off, f.bytes), compute_exec);
            } else {
                copy_bytes(f, src_slot.subspan(off, f.bytes));
            }
#else
            copy_bytes(f, src_slot.subspan(off, f.bytes));
#endif
            off += f.bytes;
        }
    }
}

} // namespace ninfer::comm
