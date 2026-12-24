#pragma once

#include "ninfer/eplb/types.h"

namespace ninfer {
class ExecutionView;
}

namespace ninfer::eplb {

// Each packet is the exact concatenation of the planes, with no inter-plane padding.
// Payloads and slot bounds are admitted by the channel before submission.
void warmup_slot_pack_kernels(const ExecutionView& transfer_exec);
void pack_expert_slot_async(const ExpertSlotPayload& payload, std::uint32_t src_slot,
                            std::byte* dst_packet, const ExecutionView& transfer_exec);
void unpack_expert_slot_async(const std::byte* src_packet, const ExpertSlotPayload& payload,
                              std::uint32_t dst_slot, const ExecutionView& transfer_exec);
} // namespace ninfer::eplb
