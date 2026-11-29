#pragma once

#include "core/device.h"
#include "distributed/communication.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninfer::distributed {

// Stream-isolated, multi-buffered one-way pipeline boundary link between matching TP lanes
// of adjacent PP stages (group rank 0 = producer, rank 1 = consumer, StreamDomain::Pipeline).
// Copying into/out of link-owned staging slots decouples producer/consumer compute streams
// from asynchronous P2P network transfers without requiring Host round-trip waits per micro-batch.
class PpStageLink {
public:
    class Transfer {
        friend class PpStageLink;

        Transfer(const PpStageLink& link, std::size_t slot, std::uint64_t sequence) noexcept
            : link_(&link), slot_(slot), sequence_(sequence) {}

        const PpStageLink* link_ = nullptr;
        std::size_t slot_        = 0;
        std::uint64_t sequence_  = 0;
    };

    static constexpr std::size_t kDefaultSlots = 2;

    PpStageLink(const Group&, DeviceContext&, MemorySpan backing,
                std::size_t slot_count = kDefaultSlots);
    PpStageLink(const PpStageLink&)            = delete;
    PpStageLink& operator=(const PpStageLink&) = delete;

    [[nodiscard]] static GroupRequirements requirements(const GroupDescription&, RankId,
                                                        std::size_t max_bytes);

    [[nodiscard]] std::size_t slot_count() const noexcept { return slots_.size(); }
    [[nodiscard]] std::size_t slot_bytes() const noexcept { return backing_.bytes / slots_.size(); }

    // Enqueues GPU-to-GPU boundary send on dedicated transfer stream. Returns nullopt only
    // when every staging slot still has an unretired in-flight network send.
    [[nodiscard]] std::optional<Transfer> try_send(std::uint64_t sequence,
                                                   std::span<const ConstMemorySpan> fields,
                                                   CudaExecutionView producer);

    // Enqueues GPU-to-GPU boundary receive on dedicated transfer stream and stream-waits on
    // consumer stream before unpacking into fields (zero Host sync bubble).
    [[nodiscard]] std::optional<Transfer> try_receive(std::uint64_t sequence,
                                                      std::span<const MemorySpan> fields,
                                                      CudaExecutionView consumer);

    // Zero-copy direct send/receive hooks for contiguous payloads (skips link staging copies;
    // hints Copy Engine / Direct-IPC when supported by the underlying Group backend).
    // Caller must keep `payload` immutable/live until `retired(transfer)` returns true.
    [[nodiscard]] std::optional<Transfer> try_send_direct(std::uint64_t sequence,
                                                          ConstMemorySpan payload,
                                                          CudaExecutionView producer);
    [[nodiscard]] std::optional<Transfer> try_receive_direct(std::uint64_t sequence,
                                                             MemorySpan payload,
                                                             CudaExecutionView consumer);

    [[nodiscard]] bool available() const;
    [[nodiscard]] bool retired(Transfer) const;
    void drain() const;

private:
    struct Slot {
        explicit Slot(DeviceContext& device) : copied(device), transferred(device) {}

        CudaCompletionEvent copied;
        CudaCompletionEvent transferred;
        std::uint64_t sequence = 0;
    };

    [[nodiscard]] const CudaCompletionEvent& completion(const Slot&) const noexcept;
    [[nodiscard]] MemorySpan slot_span(std::size_t index) const noexcept;
    [[nodiscard]] Slot* reserve(std::uint64_t sequence, std::size_t bytes);
    [[nodiscard]] Transfer submitted(std::uint64_t sequence) noexcept;

    const Group& group_;
    CudaStream stream_;
    CudaExecutionView transfer_;
    MemorySpan backing_;
    std::vector<Slot> slots_;
    std::uint64_t last_sequence_ = 0;
    std::size_t next_slot_       = 0;
};

} // namespace ninfer::distributed
