#pragma once

#include "common/ngram/placement.h"
#include "ninfer/core/device.h"

namespace ninfer::models::common::ngram {

// Event and buffer identities stay stable through drain. The execution owner
// supplies a staging backend so the flight state machine needs no GPU runtime.
struct Event {
    virtual ~Event()                         = default;
    virtual void wait(ExecutionView) const   = 0;
    [[nodiscard]] virtual bool ready() const = 0;
    virtual void synchronize() const         = 0;
};

struct FlightBuffers {
    MemorySpan inputs;  // Pinned TokenId[max_tokens]
    MemorySpan staging; // Pinned prepared bytes for all layers
    MemorySpan output;  // Device U8 rows for all layers
    const Event* copied;
    const Event* consumed;
    std::span<const Event* const> ready_event;
};

class Staging {
public:
    virtual ~Staging()                                              = default;
    [[nodiscard]] virtual FlightBuffers buffers(std::uint32_t slot) = 0;
    // Program-thread submissions record copied, ready_event[layer] and consumed,
    // respectively. Each append stream must include all previous writes.
    virtual void append(std::uint32_t slot, MemorySpan dst, std::size_t dst_pitch,
                        ConstMemorySpan src, std::size_t src_pitch, std::size_t width,
                        std::uint32_t rows, ExecutionView compute) = 0;
    virtual void upload(std::uint32_t slot, std::size_t layer, ConstMemorySpan prepared,
                        const DeviceShard*, Tensor output)         = 0;
    // An empty stream selects the normal compute stream on cancellation.
    virtual void mark_consumed(std::uint32_t slot, ExecutionView compute) = 0;
    // Error path only. Fence potentially submitted operations with no event.
    virtual void synchronize() = 0;
};

struct LayerView {
    Tensor rows; // U8 [row_bytes, column_shard_count, T], borrowed until mark_consumed
    const Event* ready_event;
    std::uint32_t column_shard_begin;
    std::uint32_t columns;
    const DeviceShard* device_shard;
};

} // namespace ninfer::models::common::ngram
