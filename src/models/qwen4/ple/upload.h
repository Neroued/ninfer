#pragma once

#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "qwen4/ple/parameters.h"

#include <optional>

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
// The driver fences outstanding operations before destroying this storage.
class UploadSlots {
public:
    UploadSlots(const DeviceContext&, std::uint32_t max_step_tokens, const LookupParameters&);

    [[nodiscard]] std::span<std::uint16_t> host_output(std::uint32_t slot, std::size_t count);
    [[nodiscard]] DeviceEmbeddingView upload(std::uint32_t slot, std::uint32_t tokens,
                                             std::uint32_t rows);
    void mark_consumed(std::uint32_t slot, ExecutionView compute);
    // False only while a recorded transfer/reader is in progress. Failed
    // queries throw. The driver owns recovery and quarantine through teardown.
    [[nodiscard]] bool try_release(std::uint32_t slot);
    // Fence even a transfer or reader whose event could not be recorded.
    // On failure the slot stays occupied and must not be destroyed or reused.
    void release_after_sync(std::uint32_t slot);

private:
    struct Slot {
        PinnedHostBuffer host;
        DeviceBuffer device;
        CompletionEvent ready, consumed;
        bool uploaded = false, consumed_recorded = false;
        bool unfenced = false;
        std::optional<ExecutionView> unfenced_reader;
    };

    const DeviceContext& context_;
    std::size_t width_;
    std::array<Slot, kUploadSlotCount> slots_;
};

} // namespace ninfer::models::qwen4::ple
