#include "distributed/pipeline_link.h"
#include "core/transfer.h"

#include <limits>
#include <stdexcept>

namespace ninfer::distributed {
namespace {

template <class Span>
std::size_t payload_bytes(std::span<const Span> fields, Device device) {
    std::size_t bytes = 0;
    for (const auto& field : fields) {
        if (field.device != device || !field.data || !field.bytes ||
            field.bytes > std::numeric_limits<std::size_t>::max() - bytes)
            throw std::invalid_argument("invalid pipeline boundary field");
        bytes += field.bytes;
    }
    return bytes;
}

} // namespace

PpStageLink::PpStageLink(const Group& group, DeviceContext& device, MemorySpan backing,
                         std::size_t slot_count)
    : group_(group), stream_(device), transfer_(device.execution_view(stream_.stream())),
      backing_(backing) {
    if (group.size() != 2 || group.device() != device.device() ||
        group.stream_domain() != StreamDomain::Pipeline || slot_count < 2 ||
        backing.device != group.device() || !backing.data || !backing.bytes ||
        backing.bytes % slot_count != 0)
        throw std::invalid_argument(
            "pipeline link requires 2-rank Pipeline-domain group and >=2 equal device slots");
    slots_.reserve(slot_count);
    for (std::size_t i = 0; i < slot_count; ++i) slots_.emplace_back(device);
}

GroupRequirements PpStageLink::requirements(const GroupDescription& group, RankId rank,
                                            std::size_t bytes) {
    if (group.usage != GroupUsage::PeerExchange ||
        group.stream_domain != StreamDomain::Pipeline || group.members.size() != 2 || !bytes)
        throw std::invalid_argument("invalid directed pipeline edge");
    const auto own = group.index(rank);
    return {group.id, {}, {{1U - own, own == 0 ? bytes : 0, own == 1 ? bytes : 0}}};
}

const CudaCompletionEvent& PpStageLink::completion(const Slot& slot) const noexcept {
    // Producer reuses slot once network transfer finishes; consumer reuses once unpack copy finishes.
    return group_.rank() == 0 ? slot.transferred : slot.copied;
}

MemorySpan PpStageLink::slot_span(std::size_t index) const noexcept {
    const auto per_slot = slot_bytes();
    return backing_.subspan(index * per_slot, per_slot);
}

bool PpStageLink::available() const {
    const auto& slot = slots_[next_slot_];
    return !slot.sequence || completion(slot).ready();
}

PpStageLink::Slot* PpStageLink::reserve(std::uint64_t sequence, std::size_t bytes) {
    if (sequence <= last_sequence_) throw std::logic_error("stale pipeline transfer sequence");
    if (!bytes || bytes > slot_bytes())
        throw std::out_of_range("pipeline payload exceeds prepared staging slot");
    return available() ? &slots_[next_slot_] : nullptr;
}

PpStageLink::Transfer PpStageLink::submitted(std::uint64_t sequence) noexcept {
    const Transfer receipt(*this, next_slot_, sequence);
    slots_[next_slot_].sequence = last_sequence_ = sequence;
    next_slot_                                   = (next_slot_ + 1) % slots_.size();
    return receipt;
}

std::optional<PpStageLink::Transfer>
PpStageLink::try_send(std::uint64_t sequence, std::span<const ConstMemorySpan> fields,
                      CudaExecutionView producer) {
    if (group_.rank() != 0 || producer.device() != group_.device())
        throw std::invalid_argument("invalid pipeline send endpoint");
    const auto bytes = payload_bytes(fields, group_.device());
    auto* slot       = reserve(sequence, bytes);
    if (!slot) return std::nullopt;

    const auto buffer   = slot_span(next_slot_);
    std::size_t offset  = 0;
    for (const auto& field : fields) {
        copy_bytes_async(buffer.subspan(offset, field.bytes), field, producer);
        offset += field.bytes;
    }
    slot->copied.record(producer.stream());
    slot->copied.wait(transfer_.stream());
    const PeerTransfer tx{1U, buffer.subspan(0, bytes), {}};
    group_.exchange({&tx, 1}, transfer_);
    slot->transferred.record(transfer_.stream());
    return submitted(sequence);
}

std::optional<PpStageLink::Transfer>
PpStageLink::try_receive(std::uint64_t sequence, std::span<const MemorySpan> fields,
                         CudaExecutionView consumer) {
    if (group_.rank() != 1 || consumer.device() != group_.device())
        throw std::invalid_argument("invalid pipeline receive endpoint");
    const auto bytes = payload_bytes(fields, group_.device());
    auto* slot       = reserve(sequence, bytes);
    if (!slot) return std::nullopt;

    const auto buffer = slot_span(next_slot_);
    const PeerTransfer rx{0U, {}, buffer.subspan(0, bytes)};
    group_.exchange({&rx, 1}, transfer_);
    slot->transferred.record(transfer_.stream());
    slot->transferred.wait(consumer.stream());
    std::size_t offset = 0;
    for (const auto& field : fields) {
        copy_bytes_async(field, buffer.subspan(offset, field.bytes), consumer);
        offset += field.bytes;
    }
    slot->copied.record(consumer.stream());
    return submitted(sequence);
}

std::optional<PpStageLink::Transfer>
PpStageLink::try_send_direct(std::uint64_t sequence, ConstMemorySpan payload,
                             CudaExecutionView producer) {
    if (group_.rank() != 0 || producer.device() != group_.device())
        throw std::invalid_argument("invalid direct pipeline send endpoint");
    if (!payload.data || !payload.bytes || payload.device != group_.device())
        throw std::invalid_argument("invalid direct pipeline send payload");
    auto* slot = reserve(sequence, payload.bytes);
    if (!slot) return std::nullopt;
    slot->copied.record(producer.stream());
    slot->copied.wait(transfer_.stream());
    const PeerTransfer tx{1U, payload, {}};
    group_.exchange({&tx, 1}, transfer_, CommExecutionHint{.prefer_copy_engine = true});
    slot->transferred.record(transfer_.stream());
    return submitted(sequence);
}

std::optional<PpStageLink::Transfer>
PpStageLink::try_receive_direct(std::uint64_t sequence, MemorySpan payload,
                                CudaExecutionView consumer) {
    if (group_.rank() != 1 || consumer.device() != group_.device())
        throw std::invalid_argument("invalid direct pipeline receive endpoint");
    if (!payload.data || !payload.bytes || payload.device != group_.device())
        throw std::invalid_argument("invalid direct pipeline receive payload");
    auto* slot = reserve(sequence, payload.bytes);
    if (!slot) return std::nullopt;
    const PeerTransfer rx{0U, {}, payload};
    group_.exchange({&rx, 1}, transfer_, CommExecutionHint{.prefer_copy_engine = true});
    slot->transferred.record(transfer_.stream());
    slot->transferred.wait(consumer.stream());
    slot->copied.record(consumer.stream());
    return submitted(sequence);
}

bool PpStageLink::retired(Transfer transfer) const {
    if (transfer.link_ != this || transfer.slot_ >= slots_.size())
        throw std::invalid_argument("pipeline transfer receipt belongs to another link");
    const auto& slot = slots_[transfer.slot_];
    if (slot.sequence != transfer.sequence_) return true;
    return completion(slot).ready();
}

void PpStageLink::drain() const { CUDA_CHECK(cudaStreamSynchronize(stream_.stream())); }

} // namespace ninfer::distributed
