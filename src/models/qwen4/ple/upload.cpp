#include "qwen4/ple/upload.h"

#include "ninfer/core/transfer.h"

#include <limits>
#include <stdexcept>

namespace ninfer::models::qwen4::ple {

UploadSlots::UploadSlots(const DeviceContext& ctx, std::uint32_t max_step_tokens,
                         const LookupParameters& params)
    : context_(ctx), width_(std::size_t{params.row_width} * kHeads) {
    constexpr auto max_dim = std::numeric_limits<std::int32_t>::max();
    if (width_ == 0 || width_ > max_dim || !max_step_tokens || max_step_tokens > max_dim)
        throw std::invalid_argument("invalid PLE upload geometry");
    const auto bytes = max_step_tokens * width_ * sizeof(std::uint16_t);
    compute_device_  = DeviceBuffer(ctx.device_id(), bytes);
    for (auto& slot : slots_) {
        slot.host     = PinnedHostBuffer(bytes);
        slot.device   = DeviceBuffer(ctx.device_id(), bytes);
        slot.ready    = CompletionEvent(ctx);
        slot.consumed = CompletionEvent(ctx);
    }
}

std::span<std::uint16_t> UploadSlots::host_output(std::uint32_t index, std::size_t count) {
    auto& slot = slots_.at(index);
    if (slot.uploaded) throw std::logic_error("PLE upload slot still in use");
    if (!count || count > slot.host.size() / sizeof(std::uint16_t) / width_)
        throw std::out_of_range("PLE upload exceeds capacity");
    return {reinterpret_cast<std::uint16_t*>(slot.host.data()), count * width_};
}

DeviceEmbeddingView UploadSlots::upload(std::uint32_t index, std::uint32_t tokens,
                                        std::uint32_t rows) {
    const auto bytes = host_output(index, std::size_t{tokens} * rows).size_bytes();
    auto& slot       = slots_[index];
    Tensor tensor(slot.device.span(), DType::BF16,
                  {static_cast<int>(width_), static_cast<int>(tokens), static_cast<int>(rows)});
    const auto transfer = context_.transfer_view();
    copy_bytes_async(tensor.memory_span(), slot.host.span().subspan(0, bytes), transfer);
    slot.ready.record(transfer);
    slot.uploaded       = true;
    slot.ready_recorded = true;
    return {tensor, index, &slot.ready, &slot.consumed};
}

DeviceEmbeddingView UploadSlots::upload_on_stream(std::uint32_t index, std::uint32_t tokens,
                                                  std::uint32_t rows, ExecutionView stream) {
    const auto bytes = host_output(index, std::size_t{tokens} * rows).size_bytes();
    auto& slot       = slots_[index];
    Tensor tensor(compute_device_.span(), DType::BF16,
                  {static_cast<int>(width_), static_cast<int>(tokens), static_cast<int>(rows)});
    copy_bytes_async(tensor.memory_span(), slot.host.span().subspan(0, bytes), stream);
    slot.uploaded       = true;
    slot.ready_recorded = false;
    return {tensor, 0U, nullptr, &slot.consumed};
}

void UploadSlots::mark_consumed(std::uint32_t index, ExecutionView compute) {
    auto& slot = slots_.at(index);
    if (!slot.uploaded || slot.consumed_recorded)
        throw std::logic_error("PLE embedding has no outstanding consumer");
    slot.consumed.record(compute);
    slot.consumed_recorded = true;
}

Tensor UploadSlots::stage_for_compute(const DeviceEmbeddingView& view, ExecutionView compute) {
    if (!view.ready_event) return view.embedding;
    view.ready_event->wait(compute);
    const auto& src = view.embedding;
    Tensor dst(compute_device_.span(), DType::BF16, {src.ne[0], src.ne[1], src.ne[2]});
    copy_bytes_async(dst.memory_span(), src.const_memory_span(), compute);
    return dst;
}

bool UploadSlots::release(std::uint32_t index, bool blocking) {
    auto& slot = slots_.at(index);
    if (!slot.uploaded) return true;
    if (blocking) {
        if (slot.ready_recorded) slot.ready.synchronize();
        if (slot.consumed_recorded) slot.consumed.synchronize();
    } else if ((slot.ready_recorded && !slot.ready.ready()) ||
               (slot.consumed_recorded && !slot.consumed.ready())) {
        return false;
    }
    slot.uploaded = slot.ready_recorded = slot.consumed_recorded = false;
    return true;
}

} // namespace ninfer::models::qwen4::ple
