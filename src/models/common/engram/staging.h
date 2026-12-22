#pragma once

#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <span>

namespace ninfer::models::common::engram {

// Implemented by the execution owner. Bind per-slot device destinations and
// stream/event handles there. All callbacks run on the submitting thread.
class Upload {
public:
    virtual ~Upload()                                                 = default;
    virtual void copy_async(std::size_t slot, ConstMemorySpan source) = 0;
    // Fence readers of the slot, including a partially submitted transfer
    // if copy_async threw. Device consumers are owned by the execution layer.
    virtual void synchronize(std::size_t slot) = 0;
};

using PinnedSlots = std::array<MemorySpan, 2>;

// Borrow two disjoint PinnedHostBuffer spans for the lifetime of the stage.
class Staging {
public:
    Staging(PinnedSlots buffers, Upload& upload);
    ~Staging();
    Staging(const Staging&)            = delete;
    Staging& operator=(const Staging&) = delete;

    [[nodiscard]] std::span<std::byte> writable(std::size_t slot, std::size_t bytes);
    void upload(std::size_t slot, std::size_t bytes);
    void wait(std::size_t slot);

private:
    PinnedSlots buffers_;
    Upload& upload_;
    std::array<bool, 2> pending_{};
};

} // namespace ninfer::models::common::engram
