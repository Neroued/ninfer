#pragma once

#include "common/engram/hash.h"
#include "common/engram/staging.h"

#include <memory>
#include <optional>

namespace ninfer::models::common::engram {

struct Ticket {
    std::size_t slot;
    std::uint64_t generation;
};

// Single program-thread owner. Table, pinned storage and upload adapter are
// borrowed through destruction. One persistent worker owns the CPU gathers.
class Pipeline {
public:
    Pipeline(RowTable&, PinnedSlots, Upload&);
    ~Pipeline();

    // Empty if both slots are busy. Only successful admission consumes batch.
    [[nodiscard]] std::optional<Ticket> try_submit(LookupBatch&& batch);
    // Snapshots hashes before return. The caller owns prediction matching and
    // cancels superseded tickets. The mask includes the three history tokens.
    [[nodiscard]] std::optional<Ticket> prefetch(const HashPlan&, const model::NgramLookaheadRange&,
                                                 std::span<const std::uint8_t> active_mask = {});
    // Optional poll before upload. Upload waits for CPU preparation, enqueues
    // H2D and returns without synchronizing the transfer.
    [[nodiscard]] bool prepared(Ticket) const;
    void upload(Ticket);
    // Wait also submits the upload if necessary, then releases the slot.
    // Cancel discards unsubmitted results and fences any outstanding readers.
    void wait(Ticket);
    void cancel(Ticket);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::common::engram
