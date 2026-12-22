#include "common/engram/staging.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::models::common::engram {

Staging::Staging(PinnedSlots buffers, Upload& upload) : buffers_(buffers), upload_(upload) {
    for (const auto b : buffers)
        if (b.kind != MemoryKind::HostPinned || b.empty() || !b.data)
            throw std::invalid_argument("Engram staging requires two pinned host buffers");
    if (buffers[0].bytes != buffers[1].bytes)
        throw std::invalid_argument("unequal Engram slot capacities");
    const auto a = reinterpret_cast<std::uintptr_t>(buffers[0].data);
    const auto b = reinterpret_cast<std::uintptr_t>(buffers[1].data);
    if (std::max(a, b) - std::min(a, b) < buffers[0].bytes)
        throw std::invalid_argument("overlapping Engram upload slots");
}

Staging::~Staging() {
    for (std::size_t i = 0; i < buffers_.size(); ++i) wait(i);
}

std::span<std::byte> Staging::writable(std::size_t slot, std::size_t bytes) {
    if (pending_.at(slot)) throw std::logic_error("Engram upload still pending");
    const auto b = buffers_[slot].subspan(0, bytes);
    return {b.data, b.bytes};
}

void Staging::upload(std::size_t slot, std::size_t bytes) {
    if (pending_.at(slot)) throw std::logic_error("Engram duplicate upload");
    const auto b   = buffers_[slot].subspan(0, bytes);
    pending_[slot] = true;
    upload_.copy_async(slot, b);
}

void Staging::wait(std::size_t slot) {
    if (!pending_.at(slot)) return;
    upload_.synchronize(slot);
    pending_[slot] = false;
}

} // namespace ninfer::models::common::engram
