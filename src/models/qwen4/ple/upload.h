#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "qwen4/ple/parameters.h"

namespace ninfer::models::qwen4::ple {

struct DeviceEmbeddingView {
    Tensor embedding;
    std::uint32_t upload_slot;
    const CompletionEvent* ready_event;
    CompletionEvent* consumed_event;
};

// Each stable slot has one CPU producer and one compute stream consumer per use.
// The caller retires CPU writers before upload or release, and submits a ready
// wait before the first device reader. Both events outlive the borrowed view.
class UploadSlots {
public:
    UploadSlots(const DeviceContext&, std::uint32_t max_step_tokens, const LookupParameters&);
    ~UploadSlots();

    [[nodiscard]] std::span<std::uint16_t> host_output(std::uint32_t slot, std::size_t count);
    [[nodiscard]] DeviceEmbeddingView upload(std::uint32_t slot, std::uint32_t tokens,
                                             std::uint32_t rows);
    void mark_consumed(std::uint32_t slot, ExecutionView compute);
    // Also retires an abandoned upload with no consumer, once its H2D completes.
    [[nodiscard]] bool try_release(std::uint32_t slot);
    // Blocking retirement after an error or at shutdown. The caller must fence
    // any borrowed reader for which no consumption event was recorded.
    void release_after_sync(std::uint32_t slot);
    void drain() noexcept;

private:
    struct Slot {
        PinnedHostBuffer host;
        DeviceBuffer device;
        CompletionEvent ready, consumed;
        bool uploaded = false, consumed_recorded = false;
        bool unfenced = false;
    };

    const DeviceContext& context_;
    std::size_t width_;
    std::array<Slot, kUploadSlotCount> slots_;
};

} // namespace ninfer::models::qwen4::ple
