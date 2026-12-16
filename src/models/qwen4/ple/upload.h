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
// The driver fences outstanding operations before destroying this storage.
class UploadSlots {
public:
    UploadSlots(const DeviceContext&, std::uint32_t max_step_tokens, const LookupParameters&);

    [[nodiscard]] std::span<std::uint16_t> host_output(std::uint32_t slot, std::size_t count);
    [[nodiscard]] DeviceEmbeddingView upload(std::uint32_t slot, std::uint32_t tokens,
                                             std::uint32_t rows);
    [[nodiscard]] DeviceEmbeddingView upload_on_stream(std::uint32_t slot, std::uint32_t tokens,
                                                       std::uint32_t rows, ExecutionView stream);
    void mark_consumed(std::uint32_t slot, ExecutionView compute);
    // Stage asynchronous uploads at the same address as inline compute-stream uploads.
    [[nodiscard]] Tensor stage_for_compute(const DeviceEmbeddingView&, ExecutionView);
    // Poll during normal retirement, wait only during teardown.
    [[nodiscard]] bool release(std::uint32_t slot, bool blocking);

private:
    struct Slot {
        PinnedHostBuffer host;
        DeviceBuffer device;
        CompletionEvent ready, consumed;
        bool uploaded = false, ready_recorded = false, consumed_recorded = false;
    };

    const DeviceContext& context_;
    std::size_t width_;
    std::array<Slot, kUploadSlotCount> slots_;
    DeviceBuffer compute_device_;
};

} // namespace ninfer::models::qwen4::ple
