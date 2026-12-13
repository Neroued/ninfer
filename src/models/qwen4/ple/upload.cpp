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
    for (auto& slot : slots_) {
        slot.host     = PinnedHostBuffer(bytes);
        slot.device   = DeviceBuffer(ctx.device_id(), bytes);
        slot.ready    = CompletionEvent(ctx);
        slot.consumed = CompletionEvent(ctx);
    }
}

std::span<std::uint16_t> UploadSlots::host_output(std::uint32_t index, std::size_t count) {
    auto& slot = slots_.at(index);
    if (slot.uploaded || slot.unfenced) throw std::logic_error("PLE upload slot still in use");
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
    if (!transfer.valid()) throw std::invalid_argument("invalid PLE transfer stream");
    slot.unfenced = true;
    copy_bytes_async(tensor.memory_span(), slot.host.span().subspan(0, bytes), transfer);
    slot.ready.record(transfer);
    slot.unfenced = false;
    slot.uploaded = true;
    return {tensor, index, &slot.ready, &slot.consumed};
}

void UploadSlots::mark_consumed(std::uint32_t index, ExecutionView compute) {
    auto& slot = slots_.at(index);
    if (!slot.uploaded || slot.consumed_recorded)
        throw std::logic_error("PLE embedding has no outstanding consumer");
    slot.unfenced_reader = compute;
    if (!compute.valid() || compute.device_id() != context_.device_id())
        throw std::invalid_argument("invalid PLE compute stream");
    slot.consumed.record(compute);
    slot.unfenced_reader.reset();
    slot.consumed_recorded = true;
}

bool UploadSlots::try_release(std::uint32_t index) {
    auto& slot = slots_.at(index);
    if (slot.unfenced || slot.unfenced_reader)
        throw std::logic_error("PLE slot needs synchronous retirement");
    if ((slot.uploaded && !slot.ready.ready()) ||
        (slot.consumed_recorded && !slot.consumed.ready()))
        return false;
    slot.uploaded = slot.consumed_recorded = false;
    return true;
}

void UploadSlots::release_after_sync(std::uint32_t index) {
    auto& slot = slots_.at(index);
    if (slot.unfenced || slot.uploaded) {
        if (!context_.has_stream(StreamDomain::Transfer))
            throw std::runtime_error("PLE transfer stream unavailable during retirement");
        context_.synchronize(StreamDomain::Transfer);
    }
    if (slot.consumed_recorded) slot.consumed.synchronize();
    if (slot.unfenced_reader) {
        const auto reader = *slot.unfenced_reader;
        if (reader.valid() && reader.native_stream() == context_.compute_view().native_stream()) {
            context_.synchronize(StreamDomain::Compute);
        } else {
            // A borrowed stream is not covered by the context's compute fence.
            CompletionEvent fence(context_);
            fence.record(reader);
            fence.synchronize();
        }
    }
    slot.unfenced_reader.reset();
    slot.uploaded = slot.consumed_recorded = slot.unfenced = false;
}

} // namespace ninfer::models::qwen4::ple
