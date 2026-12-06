#pragma once

#include "core/memory.h"

#include <array>
#include <span>

namespace ninfer::models::qwen4::ple {

// One producer issues monotonically increasing, nonzero generations per physical slot.
// A ticket identifies preparation resources, not a committed model prefix.
struct Ticket {
    std::uint32_t slot;
    std::uint64_t generation;
    bool operator==(const Ticket&) const = default;
};

struct SequenceIdentity {
    std::uint64_t sequence = 0, epoch = 0, frontier = 0;
    std::array<std::int32_t, 2> raw_tail{};
    bool operator==(const SequenceIdentity&) const = default;
};

struct InputRow {
    SequenceIdentity identity;
    std::span<const std::int32_t> ids;
};

struct Append {
    std::uint32_t batch_row;
    std::span<const std::int32_t> ids;
};

// Metadata is borrowed from a sealed producer window until its ticket is released.
// batch and valid_columns cover physical rows; identities covers only logical rows.
struct InputWindow {
    std::uint32_t tokens, batch;
    std::span<const std::uint32_t> valid_columns;
    std::span<const SequenceIdentity> identities;
    // For a packed window, one starting column per logical segment in the single physical row.
    std::span<const std::uint32_t> segment_offsets{};
};

// Ready BF16 [H,T,P] words, dimension zero fastest; inactive columns are exact +0.
// Borrows a sealed producer window. No writer may alter it through its last consumer.
// This view does not own a readiness event or extend the producer's lifetime.
struct HostEmbedding {
    Ticket ticket;
    ConstMemorySpan values;
    InputWindow window;
};

} // namespace ninfer::models::qwen4::ple
