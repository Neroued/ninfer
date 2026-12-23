#pragma once

#include "ninfer/comm/collective.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace ninfer {
struct DeviceContext;
class ExecutionView;
} // namespace ninfer

namespace ninfer::comm {

// Multi-slot transport-agnostic Pipeline-Parallelism stage link operating on StreamDomain::Pipeline.
// Uses CompletionEvent cross-stream synchronization (zero cudaStreamSynchronize) and pre-registered
// ScopedSymmetricWindow slots (HostPinned GPU-mapped on unified-memory targets for zero-bounce RDMA).
class PpStageLink {
public:
    static constexpr std::uint32_t kDefaultSlots = 4;

    PpStageLink(CollectiveGroup& group, std::uint32_t peer_rank, std::size_t slot_bytes,
                std::uint32_t num_slots = kDefaultSlots,
                const DeviceContext* device = nullptr);
    ~PpStageLink();

    PpStageLink(const PpStageLink&)            = delete;
    PpStageLink& operator=(const PpStageLink&) = delete;
    PpStageLink(PpStageLink&&) noexcept;
    PpStageLink& operator=(PpStageLink&&) noexcept;

    [[nodiscard]] std::uint32_t peer_rank() const noexcept;
    [[nodiscard]] std::uint32_t num_slots() const noexcept;
    [[nodiscard]] std::size_t slot_bytes() const noexcept;

    // Pre-registered symmetric slot buffers (GPU-addressable when created with DeviceContext).
    [[nodiscard]] MemorySpan send_slot_span(std::uint32_t slot) const;
    [[nodiscard]] MemorySpan recv_slot_span(std::uint32_t slot) const;

    // Zero-copy direct send/receive using caller-supplied (or slot_span) buffers.
    // Synchronizes compute_exec <-> pipeline_exec purely via CompletionEvent (0 host sync).
    void send_direct(std::uint32_t slot, ConstMemorySpan payload,
                     const ExecutionView& compute_exec, const ExecutionView& pipeline_exec,
                     CommExecutionHint hint = {});
    void receive_direct(std::uint32_t slot, MemorySpan payload,
                        const ExecutionView& pipeline_exec, const ExecutionView& compute_exec,
                        CommExecutionHint hint = {});

    // A single-field frame can borrow the producer and consumer workspaces
    // until the transport and compute streams, respectively, release the slot.
    void begin_frame(std::uint32_t slot, const ExecutionView& compute_exec,
                     const ExecutionView& pipeline_exec);
    void end_frame(const ExecutionView& compute_exec);
    void wait_send(std::uint32_t slot, const ExecutionView& compute_exec);
    void release_receive(std::uint32_t slot, const ExecutionView& compute_exec);

    // Multi-field packed send/receive through the pre-registered symmetric slot buffer.
    void send_packed(std::uint32_t slot, std::span<const ConstMemorySpan> fields,
                     const ExecutionView& compute_exec, const ExecutionView& pipeline_exec,
                     CommExecutionHint hint = {});
    void receive_packed(std::uint32_t slot, std::span<const MemorySpan> fields,
                        const ExecutionView& pipeline_exec, const ExecutionView& compute_exec,
                        CommExecutionHint hint = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::comm
